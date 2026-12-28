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

r"""Tests of Muon on DTensor and FSDP2 parameters, against unsharded Muon.

Each check runs two ways. The default tests spawn gloo/CPU processes. The
``multigpu_static`` tests run the same checks on the GPUs with NCCL, under::

    torchrun --nproc-per-node 4 -m pytest --multigpu-static \
        test/optim/test_muon_distributed.py
"""

from __future__ import annotations

import contextlib
import glob
import os
import shutil
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

needs_gloo = pytest.mark.skipif(
    not dist.is_gloo_available(), reason="gloo backend required"
)

# Square, wide, tall, a repeated shape (a batched group), and shapes that do
# not divide evenly over 2 or 4 ranks (10 = 3+3+3+1 rows over 4 ranks; 2 rows
# leave two of 4 ranks with an empty shard).
_SHAPES = [(8, 8), (8, 8), (8, 16), (16, 8), (10, 6), (10, 6), (2, 12)]


# Parameter layouts. "partial_grad" and "shardtensor_partial_grad": replicated
# DTensor and ShardTensor weights with Partial gradients, which Muon must
# combine across ranks before using.
# "hsdp": a 2-D mesh replicated over its first dim and sharded over its second.
# "strided": a real _StridedShard (as FSDP2 + tensor parallelism makes), which
# takes the one-gather-per-parameter path.
_LAYOUTS = [
    "shard0",
    "shard1",
    "replicate",
    "2d",
    "hsdp",
    "strided",
    "partial_grad",
    "shardtensor_partial_grad",
]


# "stacked": one gather per shape group (distributed_ns=False); "per_param":
# one gather per parameter (placements such as _StridedShard); "distributed":
# distributed_ns=True, each rank orthogonalizing its share of a group (groups
# of 1 and 2 matrices leave ranks idle on 4 ranks).
_MODES = ("stacked", "per_param", "distributed")


def _dtensor_cases(
    world_size: int, *, include_shardtensor: bool = True
) -> list[tuple[str, str]]:
    """Non-redundant ``(layout, mode)`` pairs for *world_size* ranks.

    ``shardtensor_partial_grad`` stays last so a spawned worker defers the
    heavy :mod:`physicsnemo.domain_parallel` import until the end (and skips it
    entirely when *include_shardtensor* is False).
    """
    cases = []
    for layout in _LAYOUTS:
        if layout in ("2d", "hsdp") and (world_size < 4 or world_size % 2):
            continue
        if layout == "shardtensor_partial_grad":
            if include_shardtensor:
                # Replicated ShardTensor always takes the plain path, so all
                # modes execute identically.
                cases.append((layout, "distributed"))
            continue
        for mode in _MODES:
            # _StridedShard already makes _stack_placements return None, so
            # "per_param" is identical to "stacked".
            if layout == "strided" and mode == "per_param":
                continue
            cases.append((layout, mode))
    return cases


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank: int, world_size: int, port: int, manager: bool = False) -> None:
    # Hide the GPUs before anything queries them, so that DistributedManager
    # picks gloo and CPU devices on a GPU host too (these workers run on CPU).
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    # Keep concurrent CPU workers from oversubscribing OpenMP threads on tiny
    # test matrices.
    torch.set_num_threads(1)
    if manager:
        # The checkpoint utilities read the rank from DistributedManager,
        # which then creates the (gloo, on CPU) process group itself.
        from physicsnemo.distributed import DistributedManager

        DistributedManager.initialize()
    else:
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)


def _tensors(shapes, seed, device="cpu"):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(*s, generator=gen).to(device) for s in shapes]


def _tolerances(device):
    """(rtol, atol) for parameters after the steps.

    On GPUs the bfloat16 batched matmuls of Newton-Schulz may pick different
    kernels for batches of different sizes (the sharded runs orthogonalize
    other subsets than the reference), so the updates agree only to bfloat16
    precision, scaled by the learning rate.
    """
    return (1e-3, 5e-4) if torch.device(device).type == "cuda" else (0.0, 1e-6)


@contextlib.contextmanager
def _patched(obj, name, value):
    """Set ``obj.name`` for the block; the static tests share one process."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _check_dtensor(
    device: str,
    layout: str,
    mode: str,
    *,
    mesh_1d=None,
    mesh_2d=None,
) -> None:
    """DTensor Muon equals unsharded Muon on every rank, for several layouts.

    Assumes the default process group exists, on *device*'s backend.
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import (
        DTensor,
        Partial,
        Replicate,
        Shard,
        distribute_tensor,
    )
    from torch.distributed.tensor.placement_types import _StridedShard

    import physicsnemo.optim.muon as muon_mod
    from physicsnemo.optim import Muon

    shard_tensor_cls = None
    if layout == "shardtensor_partial_grad":
        # Lazy import: physicsnemo.domain_parallel registers every op wrapper
        # at import time, which is slow in freshly spawned workers.
        from physicsnemo.domain_parallel import ShardTensor

        shard_tensor_cls = ShardTensor

    world_size = dist.get_world_size()
    device_type = torch.device(device).type

    # Count the matrices this rank orthogonalizes.
    ns_count = [0]
    batched_ns = muon_mod._batched_newton_schulz

    def counting_ns(updates, *args):
        ns_count[0] += updates.shape[0]
        return batched_ns(updates, *args)

    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(muon_mod, "_batched_newton_schulz", counting_ns))
        if mode == "per_param":
            # Exercise the one-gather-per-parameter path that placements
            # other than Shard/Replicate (e.g. _StridedShard) take.
            stack.enter_context(
                _patched(muon_mod, "_stack_placements", lambda placements: None)
            )

        if layout in ("2d", "hsdp"):
            mesh = (
                mesh_2d
                if mesh_2d is not None
                else init_device_mesh(device_type, (2, world_size // 2))
            )
            placements = {"2d": [Shard(0), Shard(1)], "hsdp": [Replicate(), Shard(0)]}[
                layout
            ]
        else:
            mesh = (
                mesh_1d
                if mesh_1d is not None
                else init_device_mesh(device_type, (world_size,))
            )
            placements = {
                "shard0": [Shard(0)],
                "shard1": [Shard(1)],
                "replicate": [Replicate()],
                "strided": [_StridedShard(0, split_factor=2)],
                "partial_grad": [Replicate()],
                "shardtensor_partial_grad": [Replicate()],
            }[layout]

        def make_param(t):
            if shard_tensor_cls is not None:
                return shard_tensor_cls.from_local(t, mesh, placements)
            return distribute_tensor(t, mesh, placements)

        def make_grad(g):
            if not layout.endswith("partial_grad"):
                return distribute_tensor(g, mesh, placements)
            # Replicated weights whose gradient is a per-rank partial sum, as
            # domain-parallel ops leave it: rank 0 holds the whole gradient.
            local = g if dist.get_rank() == 0 else torch.zeros_like(g)
            cls = shard_tensor_cls if shard_tensor_cls is not None else DTensor
            return cls.from_local(local, mesh, [Partial()])

        # _StridedShard(0, split_factor=2) needs rows divisible by 2 * ranks.
        shapes = [
            sh for sh in _SHAPES if layout != "strided" or sh[0] % (2 * world_size) == 0
        ]
        init = _tensors(shapes, seed=0, device=device)
        ref = [torch.nn.Parameter(t.clone()) for t in init]
        sharded = [torch.nn.Parameter(make_param(t.clone())) for t in init]
        kwargs = dict(lr=0.02, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
        ref_opt = Muon(ref, **kwargs)
        assert Muon(sharded, **kwargs).distributed_ns  # on by default
        opt = Muon(sharded, distributed_ns=(mode == "distributed"), **kwargs)
        with pytest.raises(ValueError, match="does not support DTensor"):
            Muon(sharded, cuda_graph=True, **kwargs)

        def step_with(o, amp):
            # As GradScaler.step does: set the attributes, step, delete them.
            if amp is None:
                return o.step()
            o.grad_scale, o.found_inf = amp
            try:
                o.step()
            finally:
                del o.grad_scale, o.found_inf

        # Step 1 has gradients scaled by GradScaler; step 3 found an inf, so
        # it must change nothing.
        scale = 1024.0
        amp_of_step = {
            1: (torch.tensor(scale, device=device), torch.zeros((), device=device)),
            3: (None, torch.ones((), device=device)),
        }
        for step in range(4):
            amp = amp_of_step.get(step)
            grads = _tensors(shapes, seed=100 + step, device=device)
            if step == 1:
                grads = [g * scale for g in grads]
            for p, g in zip(ref, grads):
                p.grad = g.clone()
            for p, g in zip(sharded, grads):
                p.grad = make_grad(g.clone())
            step_with(ref_opt, amp)
            ns_count[0] = 0
            step_with(opt, amp)
            # Redundant modes orthogonalize every matrix on every rank;
            # distributed_ns orthogonalizes each on exactly one rank. Replicated
            # ShardTensors take the plain path, which needs no collectives, and
            # _StridedShard the redundant one.
            total = torch.tensor(ns_count[0], device=device)
            dist.all_reduce(total)
            split = mode == "distributed" and layout not in (
                "shardtensor_partial_grad",
                "strided",
            )
            expected = len(shapes) * (1 if split else world_size)
            assert total.item() == expected, (total.item(), expected)

        rtol, atol = _tolerances(device)
        for i, (p, r) in enumerate(zip(sharded, ref)):
            torch.testing.assert_close(
                p.full_tensor(), r.detach(), rtol=rtol, atol=atol, msg=f"param {i}"
            )
            # The momentum buffer involves no Newton-Schulz: exact up to rounding.
            buf = opt.state[p]["momentum_buffer"].full_tensor()
            torch.testing.assert_close(
                buf, ref_opt.state[r]["momentum_buffer"], rtol=0, atol=1e-6
            )


def _worker_dtensor(rank: int, world_size: int, port: int) -> None:
    _init(rank, world_size, port)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        mesh_1d = init_device_mesh("cpu", (world_size,))
        mesh_2d = (
            init_device_mesh("cpu", (2, world_size // 2))
            if world_size >= 4 and world_size % 2 == 0
            else None
        )
        # Only run shardtensor_partial_grad on 4 ranks (strictly stronger than
        # 2 ranks, and multigpu_static covers 2-rank NCCL) so the 2-rank worker
        # avoids importing physicsnemo.domain_parallel altogether.
        for layout, mode in _dtensor_cases(
            world_size, include_shardtensor=(world_size == 4)
        ):
            try:
                _check_dtensor("cpu", layout, mode, mesh_1d=mesh_1d, mesh_2d=mesh_2d)
            except Exception as exc:
                exc.add_note(
                    f"case: world_size={world_size}, layout={layout!r}, mode={mode!r}"
                )
                raise
    finally:
        dist.destroy_process_group()


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = torch.nn.Linear(6, 16)
        self.blocks = torch.nn.Sequential(
            torch.nn.Linear(16, 16), torch.nn.GELU(), torch.nn.Linear(16, 10)
        )
        self.out = torch.nn.Linear(10, 3)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


def _muon_adamw(net, distributed_ns=False):
    from physicsnemo.optim import CombinedOptimizer, Muon

    muon = [
        p for n, p in net.named_parameters() if n.startswith("blocks.") and p.ndim == 2
    ]
    ids = {id(p) for p in muon}
    rest = [p for p in net.parameters() if id(p) not in ids]
    return CombinedOptimizer(
        [
            Muon(
                muon,
                lr=0.02,
                adjust_lr_fn="match_rms_adamw",
                distributed_ns=distributed_ns,
            ),
            torch.optim.AdamW(rest, lr=1e-3),
        ]
    )


def _train(net, opt, steps, seed, device="cpu"):
    for step in range(steps):
        x = _tensors([(4, 6)], seed=seed + step, device=device)[0]
        net(x).square().mean().backward()
        opt.step()
        opt.zero_grad()


def _check_fsdp2(device: str, ckpt_dir: str, distributed_ns: bool) -> None:
    """FSDP2 with Muon + AdamW equals the unsharded model, and its checkpoint
    loads into both an FSDP2 model and an unsharded one.

    Assumes the process group exists and is set up for the checkpoint
    utilities (``DistributedManager``).
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from physicsnemo.utils import load_checkpoint, save_checkpoint

    rank, world_size = dist.get_rank(), dist.get_world_size()
    mesh = init_device_mesh(torch.device(device).type, (world_size,))
    rtol, atol = _tolerances(device)

    def build(sharded: bool):
        torch.manual_seed(0)
        net = _Net().to(device)
        if sharded:
            for block in net.blocks:
                if isinstance(block, torch.nn.Linear):
                    fully_shard(block, mesh=mesh)
            fully_shard(net, mesh=mesh)
        return net, _muon_adamw(net, distributed_ns and sharded)

    def full_params(net):
        return {
            n: (p.full_tensor() if hasattr(p, "full_tensor") else p).detach().clone()
            for n, p in net.named_parameters()
        }

    ref_net, ref_opt = build(sharded=False)
    net, opt = build(sharded=True)
    _train(ref_net, ref_opt, steps=3, seed=10, device=device)
    _train(net, opt, steps=3, seed=10, device=device)
    ref, got = full_params(ref_net), full_params(net)
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], rtol=rtol, atol=atol, msg=n)

    save_checkpoint(ckpt_dir, models=net, optimizer=opt, epoch=1, optimizer_model=net)
    dist.barrier()
    ckpt_weights = full_params(net)

    # Reference continuation: three more steps of the unsharded model.
    _train(ref_net, ref_opt, steps=3, seed=20, device=device)
    expected = full_params(ref_net)

    # Into a fresh FSDP2 model ...
    net2, opt2 = build(sharded=True)
    assert (
        load_checkpoint(ckpt_dir, models=net2, optimizer=opt2, optimizer_model=net2)
        == 1
    )
    _train(net2, opt2, steps=3, seed=20, device=device)
    got = full_params(net2)
    for n in expected:
        torch.testing.assert_close(got[n], expected[n], rtol=rtol, atol=atol, msg=n)

    # ... and into an unsharded one: the format is the same.
    if rank == 0:
        (path,) = glob.glob(os.path.join(ckpt_dir, "checkpoint.*.pt"))
        sd = torch.load(path, weights_only=False, map_location=device)[
            "optimizer_state_dict"
        ]
        assert sorted(sd) == ["param_groups", "state"]
        net3, opt3 = build(sharded=False)
        net3.load_state_dict(ckpt_weights)
        opt3.load_state_dict(sd)
        _train(net3, opt3, steps=3, seed=20, device=device)
        got = full_params(net3)
        for n in expected:
            torch.testing.assert_close(got[n], expected[n], rtol=rtol, atol=atol, msg=n)
    dist.barrier()


def _worker_fsdp2(rank: int, world_size: int, port: int, ckpt_dir: str) -> None:
    # The checkpoint utilities read the rank from DistributedManager, which
    # creates the (gloo, on CPU) process group itself.
    _init(rank, world_size, port, manager=True)
    try:
        for distributed_ns in (False, True):
            subdir = os.path.join(ckpt_dir, f"distributed_ns_{distributed_ns}")
            if rank == 0:
                os.makedirs(subdir, exist_ok=True)
            dist.barrier()
            try:
                _check_fsdp2("cpu", subdir, distributed_ns)
            except Exception as exc:
                exc.add_note(
                    f"case: world_size={world_size}, distributed_ns={distributed_ns}"
                )
                raise
    finally:
        dist.destroy_process_group()


# Run all layouts and modes ("stacked", "per_param", "distributed") inside one
# spawned worker group per world_size to avoid paying cold Python/PyTorch/
# PhysicsNeMo startup on every (layout, mode) combination.
@needs_gloo
@pytest.mark.parametrize("world_size", [2, 4])
def test_muon_dtensor_matches_unsharded(world_size):
    mp.spawn(
        _worker_dtensor,
        args=(world_size, _free_port()),
        nprocs=world_size,
    )


# 1 rank: a degenerate mesh, so loading pre-fills the optimizer state with
# checkpoint._materialize_optimizer_state_for_dcp. 2 ranks: DCP's
# broadcast_from_rank0 path. Both distributed_ns settings share one spawn per
# world_size.
@needs_gloo
@pytest.mark.parametrize("world_size", [1, 2])
def test_fsdp2_muon_adamw_checkpoint(world_size):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(
            _worker_fsdp2,
            args=(world_size, _free_port(), d),
            nprocs=world_size,
        )


# ---------------------------------------------------------------------------
# The same checks on GPUs with NCCL (``--multigpu-static``): every rank runs
# the test, so a failure on one rank only can hang the others.
# ---------------------------------------------------------------------------


@pytest.fixture()
def shared_tmp_dir():
    """A temporary directory that rank 0 creates and all ranks share."""
    obj = [tempfile.mkdtemp() if dist.get_rank() == 0 else ""]
    dist.broadcast_object_list(obj, src=0)
    yield obj[0]
    dist.barrier()
    if dist.get_rank() == 0:
        shutil.rmtree(obj[0], ignore_errors=True)


def _static_device() -> str:
    from physicsnemo.distributed import DistributedManager

    return str(DistributedManager().device)


_NCCL_DTENSOR_CASES = [
    pytest.param(layout, mode, id=f"{mode}-{layout}")
    for layout, mode in _dtensor_cases(4)
]


@pytest.mark.timeout(120)
@pytest.mark.multigpu_static
@pytest.mark.parametrize(("layout", "mode"), _NCCL_DTENSOR_CASES)
def test_muon_dtensor_matches_unsharded_nccl(layout, mode):
    if layout in ("2d", "hsdp") and (
        dist.get_world_size() < 4 or dist.get_world_size() % 2
    ):
        pytest.skip("2-D mesh needs an even number of at least 4 ranks")
    if dist.get_world_size() < 2:
        pytest.skip("Need at least 2 ranks")
    _check_dtensor(_static_device(), layout, mode)


@pytest.mark.timeout(120)
@pytest.mark.multigpu_static
@pytest.mark.parametrize("distributed_ns", [False, True])
def test_fsdp2_muon_adamw_checkpoint_nccl(shared_tmp_dir, distributed_ns):
    if dist.get_world_size() < 2:
        pytest.skip("Need at least 2 ranks")
    _check_fsdp2(_static_device(), shared_tmp_dir, distributed_ns)
