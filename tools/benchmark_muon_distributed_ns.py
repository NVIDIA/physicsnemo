# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Benchmark Muon's step on sharded DTensor parameters, with and without
``distributed_ns``.

The parameters are the 2-D weights of a stack of transformer blocks of width
``d``: per block, ``(3d, d)`` (QKV), ``(d, d)`` (output projection), ``(4d, d)``
and ``(d, 4d)`` (MLP), so each shape group has one matrix per block. They are
created already sharded, as FSDP2 shards them (``Shard(0)``; on a 2-D mesh,
``(Replicate(), Shard(0))`` as HSDP does), so no rank holds the full model.

Run with ``torchrun``, for example on one node of 8 GPUs::

    torchrun --nproc-per-node 8 tools/benchmark_muon_distributed_ns.py \
        --width 1024 2048 4096 --blocks 24

    # HSDP layout: replicate over 2, shard over 4
    torchrun --nproc-per-node 8 tools/benchmark_muon_distributed_ns.py \
        --width 2048 --blocks 24 --mesh 2 4

For each width it prints the median step time (the slowest rank's), the peak
memory the step allocates above the parameters, gradients and momentum, and
the relative difference between the two modes' parameters after the timed
steps (it should be about 1e-6 or below: the updates are the same up to the
order of floating-point operations).
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor import empty as dtensor_empty

from physicsnemo.optim import Muon


def _shapes(width: int, blocks: int) -> list[tuple[int, int]]:
    d = width
    return [(3 * d, d), (d, d), (4 * d, d), (d, 4 * d)] * blocks


def _make(shapes, mesh, placements, dtype, seed):
    """Sharded parameters with gradients, created shard by shard.

    Each shard is seeded by its position along the sharded mesh dims, so
    replicas (the Replicate dims) hold the same values, as they must.
    """
    coord = mesh.get_coordinate()
    shard_coord = [c for c, pl in zip(coord, placements) if isinstance(pl, Shard)]
    gen = torch.Generator(device=mesh.device_type)
    gen.manual_seed(
        seed * 1_000_003 + sum(c * 1009**i for i, c in enumerate(shard_coord))
    )
    params = []
    for s in shapes:
        p = dtensor_empty(*s, device_mesh=mesh, placements=placements, dtype=dtype)
        g = dtensor_empty(*s, device_mesh=mesh, placements=placements, dtype=dtype)
        p.to_local().normal_(generator=gen)
        g.to_local().normal_(generator=gen)
        p = torch.nn.Parameter(p)
        p.grad = g
        params.append(p)
    return params


def _run(shapes, mesh, placements, args, distributed_ns: bool):
    params = _make(shapes, mesh, placements, args.dtype, seed=0)
    opt = Muon(
        params, lr=0.02, adjust_lr_fn="match_rms_adamw", distributed_ns=distributed_ns
    )
    cuda = args.device == "cuda"
    for _ in range(args.warmup):
        opt.step()
    if cuda:
        torch.cuda.synchronize()
    dist.barrier()

    if cuda:
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.steps):
        dist.barrier()
        if cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            opt.step()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            opt.step()
            times.append(1e3 * (time.perf_counter() - t0))
    peak = torch.cuda.max_memory_allocated() - base if cuda else 0

    # The slowest rank sets the step time; report the largest peak too.
    stats = torch.tensor([statistics.median(times), peak / 2**20], device=args.device)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    locals_ = [p.to_local().float() for p in params]
    del opt, params
    if cuda:
        torch.cuda.empty_cache()
    return stats[0].item(), stats[1].item(), locals_


def main() -> None:
    """Parse the arguments and print the benchmark table on rank 0."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--width", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument(
        "--mesh",
        type=int,
        nargs="+",
        default=None,
        help="mesh shape: one size (FSDP) or two (replicate, shard) for HSDP; "
        "default: all ranks, FSDP",
    )
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="cpu (gloo) only smoke-tests the script; its timings mean little",
    )
    args = parser.parse_args()
    args.dtype = getattr(torch, args.dtype)

    if args.device == "cuda":
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        dist.init_process_group("gloo")
    world = dist.get_world_size()
    mesh_shape = tuple(args.mesh or [world])
    mesh = init_device_mesh(args.device, mesh_shape)
    placements = [Shard(0)] if len(mesh_shape) == 1 else [Replicate(), Shard(0)]
    rank0 = dist.get_rank() == 0

    if rank0:
        print(
            f"world={world} mesh={mesh_shape} placements={placements} "
            f"blocks={args.blocks} dtype={args.dtype} torch={torch.__version__}"
        )
        print(
            f"{'width':>6} {'mode':>12} {'step ms':>9} {'peak MiB':>9} {'speedup':>8} "
            f"{'rel diff':>9}"
        )
    for width in args.width:
        shapes = _shapes(width, args.blocks)
        t_red, m_red, p_red = _run(shapes, mesh, placements, args, distributed_ns=False)
        t_dis, m_dis, p_dis = _run(shapes, mesh, placements, args, distributed_ns=True)
        num = sum((a - b).square().sum() for a, b in zip(p_red, p_dis))
        den = sum(a.square().sum() for a in p_red)
        both = torch.stack([num, den])
        dist.all_reduce(both)
        rel = (both[0] / both[1]).sqrt().item()
        del p_red, p_dis
        if rank0:
            print(f"{width:>6} {'redundant':>12} {t_red:>9.2f} {m_red:>9.0f}")
            print(
                f"{width:>6} {'distributed':>12} {t_dis:>9.2f} {m_dis:>9.0f} "
                f"{t_red / t_dis:>7.2f}x {rel:>9.1e}"
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
