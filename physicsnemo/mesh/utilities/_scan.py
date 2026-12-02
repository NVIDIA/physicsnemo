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

"""Prefix sums whose bits repeat run to run."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from jaxtyping import Float


@torch.library.custom_op("physicsnemo::mesh_cumsum", mutates_args=())
def _cumsum(x: torch.Tensor, place: torch.Tensor | None = None) -> torch.Tensor:
    r"""``x.cumsum(0)``, run under torch.compile as in eager: ATen's for integers, a
    doubling (Kogge-Stone) scan of elementwise adds for floats.

    For a long axis (the systematic cell draw's sums run over every cell of a mesh)
    Inductor emits a split scan; under ``mode="max-autotune-no-cudagraphs"`` that
    kernel failed on GB300 (an illegal memory access, or "operation not supported
    on global/shared address space"; torch 2.12 and 2.14.1). As an opaque op the
    scan runs eagerly, so a compiled caller gets the eager scan, bitwise. Integer
    sums are exact in any order. A float sum depends on its order, and ATen's CUDA
    float scan is not run-to-run deterministic; in the doubling scan every partial
    sum is a fixed binary tree of correctly rounded adds, so its bits are the same
    run to run and on every device, within about :math:`\log_2 n` roundings of the
    exact sum for nonnegative ``x``.

    With ``place``, each element's index in its own group of a concatenation of
    groups along axis 0, the float scan restarts at every group: each group's sums
    are bit for bit those of the group scanned alone.
    """
    if not x.is_floating_point():
        if place is not None:
            raise ValueError("_cumsum restarts at groups (place) for float x only")
        return x.cumsum(0)
    n = x.shape[0]
    y, z = x.clone(), torch.empty_like(x)
    if place is not None:
        ### Every step's mask in one launch: row k holds the elements with an
        ### element of their own group 2**k places before them, shaped to broadcast
        ### over the trailing axes.
        n_steps = max(n - 1, 0).bit_length()
        steps = torch.arange(n_steps, device=x.device)
        reach = (place >= (1 << steps)[:, None]).view(n_steps, n, *[1] * (x.ndim - 1))
    s = 1
    while s < n:
        z[:s] = y[:s]
        if place is None:
            torch.add(y[s:], y[: n - s], out=z[s:])
        else:
            k = s.bit_length() - 1
            torch.where(reach[k, s:], y[s:] + y[: n - s], y[s:], out=z[s:])
        y, z = z, y
        s *= 2
    return y


@_cumsum.register_fake
def _(x, place=None):
    return torch.empty_like(x)


def group_prefix_sums(
    x: Float[torch.Tensor, " n"], sizes: Sequence[int] | None = None
) -> Float[torch.Tensor, " n_plus_groups"]:
    r"""The prefix sums of each group of the 1-D float ``x`` (groups of ``sizes``
    elements laid end to end; by default one group), each after a leading zero, so
    a range of a group sums to a difference of two entries.

    The bits repeat run to run. On CPU ATen's scan is serial, and each group takes
    its own. ATen's CUDA scan of a 1-D float tensor is not repeatable unless
    ``torch.use_deterministic_algorithms(True)`` is set (pytorch/pytorch#75240;
    float64 too: 80 to 100 distinct results in 100 scans of 200,000 values on a
    GB300), and a range sum cast to float32 then differs in a few nodes per
    million. So on CUDA the groups take the doubling scan
    (:func:`_cumsum`), where each group's sums are those of the group scanned
    alone. That scan has no backward: an ``x`` that requires a gradient keeps
    ATen's scan on CUDA too.

    On CUDA the prefix sums are not monotone for nonnegative ``x`` (neighbouring
    entries come from different trees of adds; ATen's CUDA scan is the same), so
    a range of zeros can sum to a few ulp of the group's total, of either sign
    (9.3e-10 at a total of 7e6), where the CPU's serial scan gives exactly 0.

    On CUDA the host does not wait for the device: the sizes go over in a
    non-blocking copy from pinned memory, and their sum, ``x.shape[0]``, sizes
    the groups' index.
    """
    if sizes is None:
        sizes = [x.shape[0]]
    if not sizes or min(sizes) < 0 or sum(sizes) != x.shape[0]:
        raise ValueError(
            f"group_prefix_sums: the sizes must be nonempty, nonnegative and sum "
            f"to the {x.shape[0]} elements of x; got {list(sizes)}"
        )
    if x.is_cuda and not x.requires_grad:
        if len(sizes) == 1:
            return F.pad(_cumsum(x), (1, 0))
        counts = torch.tensor(sizes, pin_memory=True).to(x.device, non_blocking=True)
        group = torch.repeat_interleave(
            torch.arange(len(sizes), device=x.device), counts, output_size=x.shape[0]
        )
        index = torch.arange(x.shape[0], device=x.device)
        out = x.new_zeros(x.shape[0] + len(sizes))
        out[index + group + 1] = _cumsum(x, index - (counts.cumsum(0) - counts)[group])
        return out
    return torch.cat([F.pad(part.cumsum(0), (1, 0)) for part in x.split(list(sizes))])
