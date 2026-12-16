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
from physicsnemo_ops.torch import signed_distance_field as _ops_signed_distance_field

from physicsnemo.core.warnings import LegacyFeatureWarning


def _closest_point_weights(
    query: Float[torch.Tensor, "n_queries 3"],
    tri: Float[torch.Tensor, "n_queries 3 3"],
) -> Float[torch.Tensor, "n_queries 3"]:
    """Barycentric weights of the point of each triangle closest to its query.

    Follows Ericson, *Real-Time Collision Detection* (2005), Sec. 5.1.5: the
    Voronoi region of the query (a corner, an edge, or the face) sets which
    weights are zero, so a query nearest a corner or an edge gets exact
    zeros. The face-region weights are ratios of Gram determinants, which
    cancel on thin faces, so call this in float64.
    """
    a, b, c = tri.unbind(dim=1)
    ab = b - a
    ac = c - a
    d1 = (ab * (query - a)).sum(-1)
    d2 = (ac * (query - a)).sum(-1)
    d3 = (ab * (query - b)).sum(-1)
    d4 = (ac * (query - b)).sum(-1)
    d5 = (ab * (query - c)).sum(-1)
    d6 = (ac * (query - c)).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    tiny = torch.finfo(query.dtype).tiny
    zero = torch.zeros_like(d1)
    one = torch.ones_like(d1)

    denom = (va + vb + vc).clamp(min=tiny)
    t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp(min=tiny)
    t_ac = d2 / (d2 - d6).clamp(min=tiny)
    t_ab = d1 / (d1 - d3).clamp(min=tiny)

    weights = torch.stack([va / denom, vb / denom, vc / denom], dim=-1)
    regions = (
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), (zero, 1.0 - t_bc, t_bc)),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), (1.0 - t_ac, zero, t_ac)),
        ((d6 >= 0) & (d5 <= d6), (zero, zero, one)),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), (1.0 - t_ab, t_ab, zero)),
        ((d3 >= 0) & (d4 <= d3), (zero, one, zero)),
        ((d1 <= 0) & (d2 <= 0), (one, zero, zero)),
    )
    for in_region, region_weights in regions:
        weights = torch.where(
            in_region.unsqueeze(-1), torch.stack(region_weights, dim=-1), weights
        )
    return weights


def _attach_backward(
    sdf: torch.Tensor,
    hit_faces: torch.Tensor,
    mesh_vertices: torch.Tensor,
    faces: torch.Tensor,
    input_points: torch.Tensor,
) -> torch.Tensor:
    """Attach exact float64 envelope-theorem gradients for vertices and queries."""
    q_shape = input_points.shape[:-1]
    query64 = input_points.reshape(-1, 3).to(torch.float64)
    valid = hit_faces.reshape(-1) >= 0
    safe_faces = hit_faces.reshape(-1).clamp_min(0)
    tri = mesh_vertices[faces[safe_faces]]  # (Q, 3, 3)

    with torch.no_grad():
        tri64 = tri.to(torch.float64)
        weights = _closest_point_weights(query64, tri64)
        closest64 = (weights.unsqueeze(-1) * tri64).sum(dim=1)
        diff = query64 - closest64
        tiny = torch.finfo(torch.float64).tiny
        dist = diff.norm(dim=-1, keepdim=True)
        e1 = tri64[:, 1] - tri64[:, 0]
        e2 = tri64[:, 2] - tri64[:, 0]
        normal = torch.linalg.cross(e1, e2, dim=-1)
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(tiny)
        sgn = torch.where(sdf.reshape(-1, 1) < 0, -1.0, 1.0).to(torch.float64)
        # Reliable float32 sign threshold: ~8 ULPs of the coordinate magnitude.
        coord_scale = torch.maximum(
            query64.abs().amax(dim=-1, keepdim=True), torch.ones_like(dist)
        )
        on_surface = dist <= 8.0 * torch.finfo(torch.float32).eps * coord_scale
        grad_q = torch.where(on_surface, normal, sgn * diff / dist.clamp_min(tiny))
        grad_q = torch.where(valid.unsqueeze(-1), grad_q, torch.zeros_like(grad_q))

    sdf_detached = sdf.detach()
    extra = torch.zeros(query64.shape[0], dtype=torch.float64, device=sdf.device)
    if input_points.requires_grad:
        q_flat = input_points.reshape(-1, 3).to(torch.float64)
        extra = extra + ((q_flat - q_flat.detach()) * grad_q).sum(dim=-1)
    if mesh_vertices.requires_grad:
        c_diff = (weights.unsqueeze(-1) * tri.to(torch.float64)).sum(dim=1)
        extra = extra + ((c_diff - c_diff.detach()) * (-grad_q)).sum(dim=-1)
    extra = torch.where(valid, extra, torch.zeros_like(extra))
    return sdf_detached + extra.reshape(q_shape).to(sdf.dtype)


def signed_distance_field(
    mesh_vertices: Float[torch.Tensor, "num_vertices 3"],
    mesh_indices: Int[torch.Tensor, "..."],
    input_points: Float[torch.Tensor, "... 3"],
    max_dist: float = 1e8,
    use_sign_winding_number: bool = False,
    implementation: str | None = None,
) -> tuple[
    Float[torch.Tensor, "..."],
    Float[torch.Tensor, "... 3"],
    Int[torch.Tensor, "..."],
]:
    """Compute signed distance field via ``physicsnemo_ops.torch.signed_distance_field``.

    Deprecated: use ``physicsnemo_ops.torch.signed_distance_field`` directly.
    """
    if not torch.compiler.is_compiling():
        warnings.warn(
            "`physicsnemo.nn.functional.signed_distance_field` is deprecated and "
            "will be removed in a future release. Use "
            "`physicsnemo_ops.torch.signed_distance_field` instead.",
            LegacyFeatureWarning,
            stacklevel=2,
        )
        if implementation is not None:
            warnings.warn(
                "The `implementation` argument to "
                "`physicsnemo.nn.functional.signed_distance_field` is deprecated "
                "and ignored; backend dispatch is handled by `physicsnemo_ops`.",
                LegacyFeatureWarning,
                stacklevel=2,
            )

    if mesh_vertices.ndim != 2 or mesh_vertices.shape[1] != 3:
        raise ValueError(
            f"mesh_vertices must have shape (V, 3), got {tuple(mesh_vertices.shape)}"
        )
    if input_points.shape[-1] != 3:
        raise ValueError(
            f"input_points must have last dimension of size 3, got {tuple(input_points.shape)}"
        )
    if mesh_indices.ndim == 1:
        if mesh_indices.numel() % 3 != 0:
            raise ValueError(
                f"1D mesh_indices length must be a multiple of 3, got {mesh_indices.numel()}"
            )
        faces = mesh_indices.reshape(-1, 3)
    elif mesh_indices.ndim == 2:
        if mesh_indices.shape[1] != 3:
            raise ValueError(
                f"2D mesh_indices must have shape (n_faces, 3), got {tuple(mesh_indices.shape)}"
            )
        faces = mesh_indices
    else:
        raise ValueError(
            f"mesh_indices must be 1D flattened indices or 2D (n_faces, 3), got shape {tuple(mesh_indices.shape)}"
        )

    sign = "winding_number" if use_sign_winding_number else "pseudo_normal"
    sdf, hit_points, hit_faces = _ops_signed_distance_field(
        mesh_vertices.detach(),
        faces,
        input_points.detach(),
        max_dist=float(max_dist),
        sign=sign,
    )

    if (
        mesh_vertices.requires_grad or input_points.requires_grad
    ) and torch.is_grad_enabled():
        sdf = _attach_backward(
            sdf, hit_faces, mesh_vertices, faces.to(torch.long), input_points
        )

    return sdf, hit_points.detach(), hit_faces


__all__ = ["signed_distance_field"]
