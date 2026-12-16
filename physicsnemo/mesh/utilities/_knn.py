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

"""Exact k-nearest-neighbor search backed by ``physicsnemo_ops.torch.knn``."""

from __future__ import annotations

import torch
from physicsnemo_ops.torch import knn as _ops_knn

# Distances per chunk of the float64 torch.cdist fallback (keeps peak memory bounded).
_FALLBACK_ELEMENTS = 1 << 24


def knn(
    points: torch.Tensor,
    queries: torch.Tensor,
    k: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the ``k`` nearest reference points to every query point.

    Dispatches to :func:`physicsnemo_ops.torch.knn` for float32/float16/bfloat16
    inputs of any spatial dimension ``D >= 1``, and falls back to exact chunked
    :func:`torch.cdist` for ``float64``.

    Returns ``(indices, distances)`` where ``indices`` has dtype ``int64`` and
    ``distances`` are Euclidean (L2) distances in ``points.dtype``.
    """
    out_dtype = points.dtype
    if points.dtype != torch.float64 and queries.dtype != torch.float64:
        indices, dists_sq = _ops_knn(
            points.to(torch.float32), queries.to(torch.float32), k
        )
        return indices.to(torch.long), dists_sq.clamp_min(0.0).sqrt().to(out_dtype)

    n_queries = queries.shape[0]
    if n_queries == 0:
        return (
            torch.empty((0, k), dtype=torch.long, device=queries.device),
            torch.empty((0, k), dtype=out_dtype, device=queries.device),
        )
    chunk = max(1, _FALLBACK_ELEMENTS // max(1, points.shape[0]))
    idx_chunks = []
    dist_chunks = []
    for start in range(0, n_queries, chunk):
        # The matrix-multiply form cancels for nearby points far from the origin.
        d = torch.cdist(
            queries[start : start + chunk],
            points,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        dists, idxs = torch.topk(d, k=k, dim=-1, largest=False, sorted=True)
        idx_chunks.append(idxs)
        dist_chunks.append(dists)
    return torch.cat(idx_chunks, dim=0), torch.cat(dist_chunks, dim=0)
