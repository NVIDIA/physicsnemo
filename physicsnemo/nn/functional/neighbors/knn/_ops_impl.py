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

import torch
import torch.nn.functional as F
from physicsnemo_ops.torch import knn as _ops_knn

from ._torch_impl import knn_impl as _knn_torch


@torch.library.custom_op("physicsnemo::knn_ops", mutates_args=())
def knn_impl(
    points: torch.Tensor, queries: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform exact k-nearest neighbor search via ``physicsnemo_ops.torch.knn``."""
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

    dim = points.shape[-1]
    if dim > 3 or points.dtype == torch.float64:
        return _knn_torch(points, queries, k)

    pts = points.to(torch.float32)
    qry = queries.to(torch.float32)
    if dim < 3:
        pts = F.pad(pts, (0, 3 - dim))
        qry = F.pad(qry, (0, 3 - dim))

    indices, dists_sq = _ops_knn(pts, qry, k)
    return indices.to(torch.int64), dists_sq.clamp_min(0.0).sqrt().to(points.dtype)


@knn_impl.register_fake
def _(
    points: torch.Tensor, queries: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((queries.shape[0], k), dtype=torch.int64, device=queries.device),
        torch.empty((queries.shape[0], k), dtype=points.dtype, device=queries.device),
    )
