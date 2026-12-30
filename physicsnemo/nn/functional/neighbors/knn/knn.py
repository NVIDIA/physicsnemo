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

import warnings

import torch
from jaxtyping import Float, Int
from physicsnemo_ops.torch import knn as _ops_knn

from physicsnemo.core.warnings import LegacyFeatureWarning

from ._torch_impl import knn_impl as _knn_torch


def knn(
    points: Float[torch.Tensor, "num_points dim"],
    queries: Float[torch.Tensor, "num_queries dim"],
    k: int,
    implementation: str | None = None,
) -> tuple[Int[torch.Tensor, "num_queries k"], Float[torch.Tensor, "num_queries k"]]:
    """Perform exact k-nearest neighbor search via ``physicsnemo_ops.torch.knn``.

    Parameters
    ----------
    points : torch.Tensor
        Tensor of shape ``(N, D)`` containing the reference points.
    queries : torch.Tensor
        Tensor of shape ``(M, D)`` containing the query points.
    k : int
        Number of nearest neighbors to return for each query point.
    implementation : str or None, optional
        Deprecated. Backend dispatch is handled by ``physicsnemo_ops``.

    Returns
    -------
    indices : torch.Tensor
        Int64 tensor of shape ``(M, k)`` with nearest-neighbor indices.
    distances : torch.Tensor
        Tensor of shape ``(M, k)`` with Euclidean (L2) distances in ``points.dtype``.
    """
    if not torch.compiler.is_compiling():
        warnings.warn(
            "`physicsnemo.nn.functional.knn` is deprecated and will be removed in a "
            "future release. Use `physicsnemo_ops.torch.knn` instead (note: it "
            "returns int32 indices and squared distances).",
            LegacyFeatureWarning,
            stacklevel=2,
        )
        if implementation is not None:
            warnings.warn(
                "The `implementation` argument to `physicsnemo.nn.functional.knn` is "
                "deprecated and ignored; backend dispatch is handled by `physicsnemo_ops`.",
                LegacyFeatureWarning,
                stacklevel=2,
            )

    if points.dtype != queries.dtype:
        raise ValueError(
            f"points and queries must have the same dtype, got {points.dtype} and {queries.dtype}"
        )
    if points.device != queries.device:
        raise ValueError(
            f"points and queries must be on the same device, got {points.device} and {queries.device}"
        )

    if queries.shape[0] == 0:
        return (
            torch.empty((0, k), dtype=torch.int64, device=queries.device),
            torch.empty((0, k), dtype=points.dtype, device=queries.device),
        )

    if points.dtype == torch.float64:
        return _knn_torch(points, queries, k)

    indices, dists_sq = _ops_knn(points.to(torch.float32), queries.to(torch.float32), k)
    return indices.to(torch.int64), dists_sq.clamp_min(0.0).sqrt().to(points.dtype)


__all__ = ["knn"]
