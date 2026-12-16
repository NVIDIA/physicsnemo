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

import pytest
import torch

from physicsnemo.domain_parallel.shard_utils.index_ops import _owner_of

OFFSETS = [
    [0, 10],  # single rank
    [0, 5, 10],  # even
    [0, 3, 4, 10],  # uneven
    [0, 0, 5, 5, 10],  # empty shards
    [0, 0, 0, 10, 10],  # leading/trailing empties
]


@pytest.mark.parametrize("offsets", OFFSETS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_owner_of_matches_bucketize(offsets, dtype):
    # Every position, including each boundary value, plus repeats.
    idx = torch.arange(0, offsets[-1], dtype=dtype)
    idx = torch.cat([idx, idx.flip(0), torch.tensor(offsets[:-1], dtype=dtype)])
    bounds = torch.tensor(offsets[1:-1], dtype=idx.dtype)
    expected = torch.bucketize(idx, bounds, right=True)
    out = _owner_of(idx, offsets)
    assert out.dtype == expected.dtype
    assert out.shape == idx.shape
    assert torch.equal(out, expected)


def test_owner_of_single_rank_all_zeros():
    idx = torch.tensor([0, 3, 9], dtype=torch.int32)
    assert torch.equal(_owner_of(idx, [0, 10]), torch.zeros(3, dtype=torch.int64))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_owner_of_no_host_sync():
    idx = torch.randint(0, 10, (64,), device="cuda")
    _owner_of(idx, [0, 3, 3, 7, 10])  # warm up
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = _owner_of(idx, [0, 3, 3, 7, 10])
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    bounds = torch.tensor([3, 3, 7], device="cuda")
    assert torch.equal(out, torch.bucketize(idx, bounds, right=True))
