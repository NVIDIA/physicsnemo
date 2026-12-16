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

"""Tests for the exact k-nearest-neighbor search used inside physicsnemo.mesh."""

import torch

import physicsnemo.mesh.utilities._knn as knn_module
from physicsnemo.mesh.utilities._knn import knn


def test_knn_float64_keeps_small_distances_far_from_the_origin(device):
    """Pairs about 1e-8 apart, a thousand units from the origin, keep their distances."""
    generator = torch.Generator().manual_seed(0)
    points = torch.rand(1000, 3, dtype=torch.float64, generator=generator) * 10 + 1e3
    queries = points + 1e-8 * torch.randn(
        1000, 3, dtype=torch.float64, generator=generator
    )
    points, queries = points.to(device), queries.to(device)

    indices, distances = knn(points, queries, k=1)

    torch.testing.assert_close(indices[:, 0], torch.arange(1000, device=device))
    # Coordinates within a factor of 2 of each other subtract exactly.
    torch.testing.assert_close(
        distances[:, 0], (queries - points).norm(dim=-1), rtol=1e-12, atol=0.0
    )


def test_knn_float64_chunks_match_one_pass(device, monkeypatch):
    """Splitting the float64 queries into chunks leaves the result unchanged."""
    generator = torch.Generator().manual_seed(0)
    points = torch.rand(500, 3, dtype=torch.float64, generator=generator).to(device)
    queries = torch.rand(300, 3, dtype=torch.float64, generator=generator).to(device)

    one_pass = knn(points, queries, k=3)
    monkeypatch.setattr(knn_module, "_FALLBACK_ELEMENTS", 7 * len(points))
    chunked = knn(points, queries, k=3)

    for expected, actual in zip(one_pass, chunked, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
