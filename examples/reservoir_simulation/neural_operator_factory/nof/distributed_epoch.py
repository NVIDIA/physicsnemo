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
"""Synchronous case batches and error reductions for distributed reservoir rollouts."""

from collections import Counter, defaultdict

import torch
import torch.distributed as dist


def _sum_gradient(tensor, cases):
    # Real views also work on distributed backends without complex reductions.
    packed = torch.view_as_real(tensor) if tensor.is_complex() else tensor
    dist.all_reduce(packed)
    packed.div_(cases)


def _average_bucket(parameters, cases):
    if len(parameters) == 1:
        p = parameters[0]
        p.grad = (
            torch.zeros_like(p, memory_format=torch.contiguous_format)
            if p.grad is None
            else p.grad.resolve_conj().contiguous()
        )
        _sum_gradient(p.grad, cases)
        return
    sizes = [p.numel() for p in parameters]
    flat = parameters[0].new_empty(sum(sizes))
    slices = flat.split(sizes)
    for p, chunk in zip(parameters, slices, strict=True):
        if p.grad is None:
            chunk.zero_()
        else:
            chunk.view_as(p).copy_(p.grad)
    _sum_gradient(flat, cases)
    for p, chunk in zip(parameters, slices, strict=True):
        if p.grad is None:
            p.grad = chunk.view_as(p)
        else:
            p.grad.copy_(chunk.view_as(p))


@torch.no_grad()
def _average_gradients(parameters, cases):
    """Average used gradients over actual cases and retain globally absent gradients."""
    present = torch.tensor(
        [p.grad is not None for p in parameters],
        dtype=torch.uint8,
        device=parameters[0].device,
    )
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    by_type = defaultdict(list)
    for p, used in zip(parameters, present.tolist(), strict=True):
        if used:
            by_type[p.device, p.dtype].append(p)
    for group in by_type.values():
        bucket, nbytes = [], 0
        for p in group:
            if bucket and nbytes + p.nbytes > 25 * 1024**2:
                _average_bucket(bucket, cases)
                bucket, nbytes = [], 0
            bucket.append(p)
            nbytes += p.nbytes
        _average_bucket(bucket, cases)


def epoch_cases(order, rank, world_size, optimizer, grad_clip_norm):
    """Yield local cases and take one optimizer step per unpadded global case batch."""
    parameters = (
        [p for group in optimizer.param_groups for p in group["params"]]
        if optimizer is not None
        else []
    )
    for start in range(0, len(order), world_size):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        if start + rank < len(order):
            yield order[start + rank]
        if optimizer is not None:
            if world_size > 1:
                _average_gradients(parameters, min(world_size, len(order) - start))
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    parameters, grad_clip_norm, error_if_nonfinite=True
                )
            optimizer.step()


def sync_running_statistics(*models):
    """Use rank zero's running normalization statistics for held-out forecasts."""
    for model in models:
        if model is not None:
            for module in model.modules():
                if getattr(module, "track_running_stats", False):
                    for buffer in module.buffers(recurse=False):
                        dist.broadcast(buffer, src=0)


def gather_case_reports(global_ids, local_ids, per_case, feedback_counts):
    """Verify exact ownership and join well reports and analytic solver counts."""
    shards = [None] * dist.get_world_size()
    dist.all_gather_object(shards, (local_ids, per_case, feedback_counts))
    wells = {}
    counts = Counter()
    for owner, (names, case_wells, case_counts) in enumerate(shards):
        if names != global_ids[owner :: len(shards)]:
            raise ValueError("Distributed case ownership differs from the split order")
        wells.update(case_wells)
        counts.update(case_counts)
    return {name: wells[name] for name in global_ids if name in wells}, counts
