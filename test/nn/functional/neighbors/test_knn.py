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
from physicsnemo.nn.functional import knn
from physicsnemo.nn.functional.neighbors.knn._torch_impl import knn_impl as knn_torch


def _build_problem(device: str, dtype: torch.dtype):
    """Build a deterministic KNN problem with predictable neighborhood structure."""
    base = torch.linspace(0, 10, 11, device=device)
    x, y, z = torch.meshgrid(base, base, base, indexing="ij")
    queries = torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=1)

    offsets = torch.tensor(
        [
            [0.1, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.3, 0.0],
            [0.0, 0.4, 0.0],
            [0.0, 0.0, 0.5],
        ],
        device=device,
    )
    points = (queries[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
    return points.to(dtype), queries.to(dtype)


def _assert_knn_outputs(
    points: torch.Tensor,
    queries: torch.Tensor,
    indices: torch.Tensor,
    distances: torch.Tensor,
    k: int,
) -> None:
    assert indices.shape == (queries.shape[0], k)
    assert distances.shape == (queries.shape[0], k)
    assert indices.dtype == torch.int64
    assert distances.dtype == points.dtype
    assert (indices >= 0).all()
    assert (indices < points.shape[0]).all()
    assert (distances >= 0).all()
    assert torch.all(distances[:, 1:] >= distances[:, :-1])


@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_knn_dtypes(device: str, k: int, dtype: torch.dtype):
    points, queries = _build_problem(device, dtype)
    indices, distances = knn(points, queries, k=k)
    _assert_knn_outputs(points, queries, indices, distances, k)


@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_knn_empty_queries(device: str, k: int, dtype: torch.dtype):
    points, _ = _build_problem(device, dtype)
    queries = torch.empty(0, 3, device=device, dtype=dtype)
    indices, distances = knn(points, queries, k=k)
    ref_indices, ref_distances = knn_torch(points, queries, k)
    for actual, expected in ((indices, ref_indices), (distances, ref_distances)):
        assert actual.shape == expected.shape == (0, k)
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device


def test_knn_parity_with_torch_reference(device: str):
    points = torch.randn(53, 3, device=device)
    queries = torch.randn(21, 3, device=device)
    k = 5

    _, distances = knn(points, queries, k)
    _, ref_distances = knn_torch(points, queries, k)
    torch.testing.assert_close(
        torch.sort(distances, dim=1)[0],
        torch.sort(ref_distances, dim=1)[0],
        atol=1e-5,
        rtol=1e-5,
    )


def test_knn_non_default_cuda_stream(device: str):
    if "cuda" not in device:
        pytest.skip("CUDA stream test requires CUDA")

    k = 5
    cuda_device = torch.device(device)
    caller_stream = torch.cuda.current_stream(cuda_device)
    knn_stream = torch.cuda.Stream(device=cuda_device)

    points_baseline, queries_baseline = _build_problem(device, torch.float32)
    _, distances_baseline = knn(points_baseline, queries_baseline, k=k)
    torch.cuda.synchronize(cuda_device)

    with torch.cuda.stream(knn_stream):
        torch.cuda._sleep(int(1e8))
        points, queries = _build_problem(device, torch.float32)
        indices, distances = knn(points, queries, k=k)
        stream_indices = indices.clone()
        stream_distances = distances.clone()

    caller_stream.wait_stream(knn_stream)

    _assert_knn_outputs(points, queries, stream_indices, stream_distances, k)
    torch.testing.assert_close(
        torch.sort(stream_distances, dim=1)[0],
        torch.sort(distances_baseline, dim=1)[0],
        atol=1e-5,
        rtol=1e-5,
    )


def test_knn_torch_compile_no_graph_break(device: str):
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile not available")
    if "cpu" in device:
        pytest.skip("CUDA only")

    points = torch.randn(207, 3, device=device)
    queries = torch.randn(13, 3, device=device)
    k = 5

    def search_fn(pts: torch.Tensor, qry: torch.Tensor):
        return knn(pts, qry, k=k)

    eager = search_fn(points, queries)
    compiled = torch.compile(search_fn, fullgraph=True)(points, queries)
    for eager_tensor, compiled_tensor in zip(eager, compiled):
        torch.testing.assert_close(eager_tensor, compiled_tensor, atol=1e-6, rtol=1e-6)


def test_knn_opcheck(device: str):
    points = torch.randn(100, 3, device=device)
    queries = torch.randn(10, 3, device=device)
    torch.library.opcheck(
        torch.ops.physicsnemo_ops.knn.default, args=(points, queries, 5)
    )


def test_knn_deprecated_warns(device: str):
    points, queries = _build_problem(device, torch.float32)
    with pytest.warns(LegacyFeatureWarning, match="physicsnemo_ops.torch.knn"):
        indices, distances = knn(points, queries, k=3)
    _assert_knn_outputs(points, queries, indices, distances, 3)


def test_knn_deprecated_implementation_warns(device: str):
    points, queries = _build_problem(device, torch.float32)
    with pytest.warns(LegacyFeatureWarning, match="deprecated and ignored"):
        indices, distances = knn(points, queries, k=3, implementation="scipy")
    _assert_knn_outputs(points, queries, indices, distances, 3)


def test_knn_error_handling(device: str):
    points, queries = _build_problem(device, torch.float32)
    with pytest.raises(ValueError, match="must have the same dtype"):
        knn(points.to(torch.float32), queries.to(torch.float64), k=3)
