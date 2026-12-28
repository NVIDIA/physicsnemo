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

"""Single-node process groups and ownership of shared training artifacts."""

import hashlib
import json
import os
import socket
import sys
from contextlib import contextmanager, redirect_stdout

import torch
import torch.distributed as dist


def world_size():
    """Return the number of processes participating in this forecast."""
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def rank():
    """Return the global index of this process."""
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


@contextmanager
def forecast_device(requested):
    """Adopt the default process group or initialize one for a torchrun launch."""
    active = dist.is_available() and dist.is_initialized()
    count = world_size() if active else int(os.environ.get("WORLD_SIZE", "1"))
    if count > 1 and not dist.is_available():
        raise ValueError(
            "Multiple workers require a PyTorch build with distributed support"
        )
    local_count = int(os.environ.get("LOCAL_WORLD_SIZE", count))
    if count > 1 and local_count != count:
        raise ValueError("Distributed forecasts require all workers on one machine")
    if requested == "auto":
        if active and count > 1:
            requested = "cuda" if dist.get_backend() == "nccl" else "cpu"
        else:
            use_cuda = torch.cuda.is_available() and (
                count == 1
                or (
                    dist.is_nccl_available()
                    and torch.cuda.device_count() >= local_count
                )
            )
            requested = "cuda" if use_cuda else "cpu"
    device = torch.device(requested)
    if count == 1:
        yield device
        return
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Distributed training and evaluation require CPU or CUDA")
    backend = "nccl" if device.type == "cuda" else "gloo"
    if device.type == "cpu" and not dist.is_gloo_available():
        raise ValueError("Distributed CPU requires the Gloo backend")
    if device.type == "cuda":
        local = os.environ.get("LOCAL_RANK")
        if local is None and not active:
            raise ValueError("A distributed CUDA launch requires LOCAL_RANK")
        index = int(local) if local is not None else torch.cuda.current_device()
        if device.index is not None and device.index != index:
            raise ValueError("The CUDA device must match the assigned local rank")
        if not dist.is_nccl_available():
            raise ValueError("Distributed CUDA requires the NCCL backend")
        visible = torch.cuda.device_count()
        if not 0 <= index < visible or local_count > visible:
            raise ValueError(
                "Distributed CUDA requires one visible GPU per local worker"
            )
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    if active:
        if dist.get_backend() != backend:
            raise ValueError(f"The process group must use {backend} for {device.type}")
    else:
        dist.init_process_group(backend=backend)
    try:
        # A caller-owned group or a manual launch has no guaranteed local topology.
        if active or "LOCAL_WORLD_SIZE" not in os.environ:
            hosts = [None] * count
            dist.all_gather_object(hosts, socket.gethostname())
            if len(set(hosts)) != 1:
                raise ValueError(
                    "Distributed forecasts require all workers on one machine"
                )
        yield device
    finally:
        if not active:
            dist.destroy_process_group()


@contextmanager
def matching_workers(stage):
    """Verify all ranks can open the same stage before entering tensor collectives."""
    identity = {}
    if world_size() == 1:
        yield identity
        return
    failure = None
    try:
        yield identity
        encoded = json.dumps(
            [stage, identity], sort_keys=True, allow_nan=False
        ).encode()
        local = (hashlib.sha256(encoded).hexdigest(), None)
    except Exception as exc:
        failure = exc
        local = (None, f"{type(exc).__name__}: {exc}")
    results = [None] * world_size()
    dist.all_gather_object(results, local)
    if failure is not None:
        raise failure
    for worker, (_, error) in enumerate(results):
        if error is not None:
            raise ValueError(f"Rank {worker} failed during {stage}: {error}")
    if any(digest != local[0] for digest, _ in results):
        raise ValueError(f"Distributed workers disagree on {stage}")


@torch.no_grad()
def initialize_replicas(field, head, seed):
    """Start replicas from identical parameters and buffers with rank-local RNGs."""
    if world_size() == 1:
        return
    for module in (field, head):
        if module is None:
            continue
        for tensor in (*module.parameters(), *module.buffers()):
            if tensor.numel():
                value = torch.view_as_real(tensor) if tensor.is_complex() else tensor
                packed = value.contiguous()
                dist.broadcast(packed, src=0)
                if not value.is_contiguous():
                    value.copy_(packed)
    if rank():
        torch.manual_seed((seed + rank()) % (2**64))


def checkpoint_rng(order, device):
    """Capture the shared shuffle and each worker's next random draws."""
    local = {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device)
        if device.type == "cuda"
        else None,
    }
    if world_size() == 1:
        return {**local, "order_generator": order.get_state()}
    local["rank"] = rank()
    states = [None] * world_size()
    dist.all_gather_object(states, local)
    if rank() == 0:
        return {"order_generator": order.get_state(), "by_rank": states}
    return None


@contextmanager
def primary_io():
    """Run a write on rank zero and report a publication failure to all peers."""
    primary = rank() == 0
    if world_size() == 1:
        yield True
        return
    error = [None]
    try:
        yield primary
    except Exception as exc:
        if primary:
            error[0] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(f"Rank zero could not publish the run: {error[0]}")


def launch_cli(main):
    """Keep shared Hydra outputs and the stage's stdout owned by the primary rank."""
    if int(os.environ.get("RANK", "0")) == 0:
        main()
        return
    args = sys.argv[:]
    sys.argv.extend(("hydra.output_subdir=null", "hydra/job_logging=disabled"))
    try:
        with open(os.devnull, "w") as silent, redirect_stdout(silent):
            main()
    finally:
        sys.argv[:] = args
