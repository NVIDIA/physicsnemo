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

from physicsnemo.core.warnings import LegacyFeatureWarning
from physicsnemo.nn.functional import farthest_point_sampling


def _assert_fps_output(indices, num_samples, num_points, batch_size=None):
    if batch_size is None:
        assert indices.shape == (num_samples,)
    else:
        assert indices.shape == (batch_size, num_samples)
    assert indices.dtype == torch.int64
    assert (indices >= 0).all()
    assert (indices < num_points).all()
    flat = indices.reshape(-1, num_samples)
    for row in flat:
        assert row.unique().numel() == num_samples


def _assert_greedy_fps_optimal(points, selected, rtol=1e-4):
    """Verify the greedy FPS invariant in float64."""
    sel = [int(i) for i in selected.tolist()]
    pts = points.to(torch.float64)
    min_d = ((pts - pts[sel[0]]) ** 2).sum(-1)
    for step in range(1, len(sel)):
        max_val = float(min_d.max())
        chosen = float(min_d[sel[step]])
        assert chosen >= max_val * (1.0 - rtol) - 1e-12
        min_d = torch.minimum(min_d, ((pts - pts[sel[step]]) ** 2).sum(-1))


def test_fps_known_answer_collinear(device: str):
    m = 9
    xs = torch.arange(m, dtype=torch.float32, device=device).reshape(m, 1)
    points = torch.cat([xs, torch.zeros(m, 2, device=device)], dim=1)
    idx = farthest_point_sampling(points, 3)
    assert idx.tolist() == [0, m - 1, (m - 1) // 2]


def test_fps_known_answer_outlier(device: str):
    torch.manual_seed(0)
    cluster = 0.01 * torch.rand(16, 3, device=device, dtype=torch.float32)
    outlier = torch.tensor([[100.0, 0.0, 0.0]], device=device, dtype=torch.float32)
    points = torch.cat([cluster, outlier], dim=0)
    idx = farthest_point_sampling(points, 2)
    assert idx[0].item() == 0
    assert idx[1].item() == 16


@pytest.mark.parametrize("d", [1, 2, 3, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_fps_dims_and_dtypes(device: str, d: int, dtype: torch.dtype):
    torch.manual_seed(d)
    points = torch.rand(64, d, device=device, dtype=dtype)
    selected = farthest_point_sampling(points, 12)
    _assert_fps_output(selected, 12, 64)
    if dtype == torch.float32:
        _assert_greedy_fps_optimal(points, selected)


def test_fps_batched_and_random_start(device: str):
    torch.manual_seed(1)
    points = torch.rand(4, 64, 3, device=device, dtype=torch.float32)
    idx = farthest_point_sampling(points, 16, random_start=True)
    _assert_fps_output(idx, 16, 64, batch_size=4)
    for b in range(4):
        _assert_greedy_fps_optimal(points[b], idx[b])


def test_fps_deterministic(device: str):
    torch.manual_seed(2)
    points = torch.rand(128, 3, device=device, dtype=torch.float32)
    a = farthest_point_sampling(points, 20)
    b = farthest_point_sampling(points, 20)
    assert torch.equal(a, b)


def test_fps_torch_compile_no_graph_break(device: str):
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile not available")
    if "cpu" in device:
        pytest.skip("CUDA only")
    torch.manual_seed(3)
    points = torch.rand(128, 3, device=device, dtype=torch.float32)

    def fn(p: torch.Tensor):
        return farthest_point_sampling(p, 16)

    eager = fn(points)
    compiled = torch.compile(fn, fullgraph=True)(points)
    assert torch.equal(eager, compiled)


def test_fps_deprecated_warns(device: str):
    points = torch.rand(16, 3, device=device, dtype=torch.float32)
    with pytest.warns(
        LegacyFeatureWarning, match="physicsnemo_ops.torch.farthest_point_sampling"
    ):
        idx = farthest_point_sampling(points, 4)
    _assert_fps_output(idx, 4, 16)

    with pytest.warns(LegacyFeatureWarning, match="deprecated and ignored"):
        farthest_point_sampling(points, 4, implementation="warp")


def test_fps_error_handling(device: str):
    points = torch.rand(16, 3, device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="in \\[1, 16\\]"):
        farthest_point_sampling(points, 32)
    with pytest.raises(ValueError, match="in \\[1, 16\\]"):
        farthest_point_sampling(points, 0)
    with pytest.raises(ValueError, match="rank 2 or 3"):
        farthest_point_sampling(torch.rand(16, device=device), 4)
    with pytest.raises(ValueError, match="must be an int"):
        farthest_point_sampling(points, 4.0)  # type: ignore[arg-type]
