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

"""Tests for the prefix sums whose bits repeat run to run (``_scan.py``)."""

import pytest
import torch
import torch.nn.functional as F

from physicsnemo.mesh.utilities._scan import _cumsum, group_prefix_sums

D = torch.float64


def test_the_float_scan_is_the_doubling_scan_bitwise(device):
    """The float scan is the doubling (Kogge-Stone) scan, bitwise, which the
    sequential ``cumsum`` is not on 100 copies of 0.1; its integer scan is ``cumsum``."""

    def doubling(x):
        y, n, s = x.clone(), x.shape[0], 1
        while s < n:
            y = torch.cat([y[:s], y[s:] + y[: n - s]])
            s *= 2
        return y

    tenths = torch.full((100,), 0.1, dtype=D)
    assert not torch.equal(tenths.cumsum(0), doubling(tenths))  # on the CPU
    g = torch.Generator().manual_seed(0)
    for x in (tenths, torch.rand(1000, generator=g, dtype=D) ** 3):
        x = x.to(device)
        assert torch.equal(_cumsum(x), doubling(x))
    k = torch.randint(0, 2**40, (1000,), generator=g).to(device)
    assert torch.equal(_cumsum(k), k.cumsum(0))


@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
def test_the_cumsum_op_passes_opcheck(device, dtype):
    """The opaque scan (``physicsnemo::mesh_cumsum``) is a well-formed custom
    op, for the float64 and int64 scans."""
    x = torch.arange(1000, device=device).to(dtype) * 3 + 1
    torch.library.opcheck(_cumsum, (x,))


@pytest.mark.parametrize(
    "sizes", [[1], [2], [1, 1, 1], [3, 1, 5], [64, 1, 63], [500, 40, 3000, 1]]
)
def test_the_grouped_float_scan_is_each_group_s_scan_bitwise(sizes, device):
    """With ``place``, each element's index in its own group, the float scan restarts
    at every group: each group's sums are bitwise those of the group scanned alone."""
    g = torch.Generator().manual_seed(sum(sizes))
    xs = [(torch.rand(n, generator=g, dtype=D) ** 3).to(device) for n in sizes]
    place = torch.cat([torch.arange(n, device=device) for n in sizes])
    grouped = _cumsum(torch.cat(xs), place)
    assert torch.equal(grouped, torch.cat([_cumsum(x) for x in xs]))


def test_the_grouped_float_scan_restarts_along_the_first_axis(device):
    """``place`` indexes axis 0, so a scan of rows restarts each group's rows and
    leaves the columns apart: each column is its own grouped scan."""
    sizes = [3, 1, 6]
    g = torch.Generator().manual_seed(1)
    x = torch.rand(sum(sizes), 3, generator=g, dtype=D).to(device)
    place = torch.cat([torch.arange(n, device=device) for n in sizes])
    grouped = _cumsum(x, place)
    columns = torch.stack([_cumsum(x[:, j], place) for j in range(3)], dim=1)
    assert torch.equal(grouped, columns)
    rows = torch.cat([_cumsum(part) for part in x.split(sizes)])
    assert torch.equal(grouped, rows)


def test_the_grouped_scan_is_for_floats_only():
    """The integer scan is ``cumsum``, which has no grouped form."""
    with pytest.raises(ValueError, match="float x only"):
        _cumsum(torch.arange(4), torch.arange(4))


def test_the_grouped_cumsum_op_passes_opcheck(device):
    """The grouped float scan is a well-formed custom op as well."""
    x = torch.arange(1000, device=device, dtype=D) * 3 + 1
    place = torch.cat([torch.arange(n, device=device) for n in (400, 1, 599)])
    torch.library.opcheck(_cumsum, (x, place))


def test_group_prefix_sums_are_each_group_s_own_scan(device):
    """Each group's prefix sums follow a leading zero. On CPU they are the group's
    own ``cumsum`` in every bit; on CUDA the doubling scan of the group alone,
    within float64 rounding of it, an empty group included. No sizes means one
    group. An input that requires a gradient gets one."""
    g = torch.Generator().manual_seed(70)
    x = (torch.rand(1000, generator=g, dtype=torch.float64) + 0.5).to(device)
    assert torch.equal(group_prefix_sums(x), group_prefix_sums(x, [1000]))
    for sizes in ([1000], [300, 1, 699], [300, 0, 700]):
        scan = _cumsum if device == "cuda" else lambda part: part.cumsum(0)
        parts = torch.cat([F.pad(scan(part), (1, 0)) for part in x.split(sizes)])
        assert torch.equal(group_prefix_sums(x, sizes), parts)
        serial = torch.cat([F.pad(part.cumsum(0), (1, 0)) for part in x.split(sizes)])
        assert torch.allclose(parts, serial, rtol=1e-13, atol=0)
        leaf = x.clone().requires_grad_()
        group_prefix_sums(leaf, sizes)[-1].backward()
        assert torch.equal(leaf.grad[-sizes[-1] :], torch.ones_like(x[-sizes[-1] :]))
    for sizes in ([300, 699], [-1, 1001]):
        with pytest.raises(ValueError, match="nonnegative and sum"):
            group_prefix_sums(x, sizes)
    with pytest.raises(ValueError, match="nonempty"):
        group_prefix_sums(x[:0], [])


@pytest.mark.cuda
def test_group_prefix_sums_does_not_wait_for_the_device():
    """Several groups on CUDA: no host sync (the sizes' copy and the groups'
    index need none)."""
    x = torch.rand(1000, dtype=torch.float64, device="cuda")
    expected = group_prefix_sums(x, [300, 1, 699])
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = group_prefix_sums(x, [300, 1, 699])
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(out, expected)
