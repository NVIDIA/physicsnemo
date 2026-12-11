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

r"""Gradient operators using both DEC and LSQ methods.

Provides gradient computation via:

1. DEC (Discrete Exterior Calculus):
   :math:`\operatorname{grad}(f) = \sharp(df)`, rigorous differential geometry.
2. LSQ (Least-Squares): weighted reconstruction, the standard CFD approach.

Both methods support intrinsic (tangent space) and extrinsic (ambient space)
gradients for manifolds embedded in higher-dimensional spaces.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch
from jaxtyping import Float

if TYPE_CHECKING:
    from physicsnemo.mesh.mesh import Mesh
    from physicsnemo.mesh.neighbors import Adjacency


def compute_gradient_points_dec(
    mesh: "Mesh",
    point_values: Float[torch.Tensor, "n_points ..."],
) -> Float[torch.Tensor, "n_points n_spatial_dims ..."]:
    r"""Compute gradient at vertices using DEC: :math:`\operatorname{grad}(f) = \sharp(df)`.

    Steps:

    1. Apply the exterior derivative :math:`d_0` to get a 1-form on edges.
    2. Apply the sharp operator :math:`\sharp` to convert the 1-form to a
       vector field.

    Parameters
    ----------
    mesh : Mesh
        Simplicial mesh.
    point_values : Float[torch.Tensor, "n_points ..."]
        Values at vertices.

    Returns
    -------
    Float[torch.Tensor, "n_points n_spatial_dims ..."]
        Gradient vectors at vertices, shape
        ``(n_points, n_spatial_dims, ...)``.
    """
    from physicsnemo.mesh.calculus._exterior_derivative import exterior_derivative_0
    from physicsnemo.mesh.calculus._sharp_flat import sharp

    ### Step 1: Compute df (exterior derivative)
    edge_1form, edges = exterior_derivative_0(mesh, point_values)

    ### Step 2: Apply sharp to convert 1-form to vector field
    gradient_vectors = sharp(mesh, edge_1form, edges)

    return gradient_vectors


def compute_gradient_points_lsq(
    mesh: "Mesh",
    point_values: Float[torch.Tensor, "n_points ..."],
    weight_power: float = 2.0,
    intrinsic: bool = False,
    *,
    adjacency: "Adjacency | None" = None,
    implementation: Literal["torch", "warp"] | None = None,
) -> Float[torch.Tensor, "n_points n_spatial_dims ..."]:
    r"""Compute gradient at vertices using weighted least-squares.

    Parameters
    ----------
    mesh : Mesh
        Simplicial mesh.
    point_values : Float[torch.Tensor, "n_points ..."]
        Values at vertices.
    weight_power : float
        Exponent for inverse-distance weighting.
    intrinsic : bool
        If ``True`` and mesh is a manifold, solve LSQ in tangent space.
    adjacency : Adjacency, optional
        Neighbor lists to use instead of the mesh's point-to-point adjacency.
        Pass one to differentiate on a point cloud, ``Mesh(points=...)``, with
        your own neighbor graph, such as a k-nearest-neighbor graph. The lists
        may be directed.
    implementation : {"torch", "warp"} or None, optional
        Backend for the ambient-space solve. ``None`` picks Warp, which is
        faster, for data that is not ``float64`` on a mesh whose cells fill a
        space of at most three dimensions, with the mesh's own neighbors and
        the default ``weight_power``; and PyTorch otherwise, including inside
        ``torch.func`` transforms. Curves and surfaces in a higher-dimensional
        space and a custom ``adjacency`` keep PyTorch because their neighbors
        need not span the space: there PyTorch returns the minimum-norm
        solution, and Warp, with its small fixed regularization, about the same
        or zero. For speed, pass ``"warp"`` with an ``adjacency`` whose
        neighborhoods span the space, such as a k-nearest-neighbor graph.
        Intrinsic gradients always use PyTorch.

    Returns
    -------
    Float[torch.Tensor, "n_points n_spatial_dims ..."]
        Gradient vectors at vertices, shape
        ``(n_points, n_spatial_dims, ...)``.
    """
    return _compute_gradients_points_lsq(
        mesh,
        [point_values],
        weight_power,
        intrinsic,
        adjacency=adjacency,
        implementation=implementation,
    )[0]


def _compute_gradients_points_lsq(
    mesh: "Mesh",
    point_values: Sequence[Float[torch.Tensor, "n_points ..."]],
    weight_power: float = 2.0,
    intrinsic: bool = False,
    *,
    adjacency: "Adjacency | None" = None,
    implementation: Literal["torch", "warp"] | None = None,
) -> list[Float[torch.Tensor, "n_points n_spatial_dims ..."]]:
    """Gradients of several fields of one dtype at vertices, by
    :func:`compute_gradient_points_lsq`, sharing their LSQ systems."""
    if implementation not in (None, "torch", "warp"):
        raise ValueError(
            f"Invalid {implementation=!r}. Must be 'torch', 'warp', or None."
        )
    if intrinsic and mesh.codimension > 0:
        if implementation == "warp":
            raise ValueError("implementation='warp' supports only intrinsic=False")
        # Use intrinsic LSQ (solves in tangent space)
        from physicsnemo.mesh.calculus._lsq_intrinsic import (
            _compute_point_gradients_lsq_intrinsic,
        )

        return _compute_point_gradients_lsq_intrinsic(
            mesh, point_values, weight_power, adjacency=adjacency
        )
    else:
        # Use standard ambient-space LSQ
        from physicsnemo.mesh.calculus._lsq_reconstruction import (
            _compute_point_gradients_lsq,
        )

        return _compute_point_gradients_lsq(
            mesh,
            point_values,
            weight_power,
            adjacency=adjacency,
            implementation=implementation,
        )


def compute_gradient_cells_lsq(
    mesh: "Mesh",
    cell_values: Float[torch.Tensor, "n_cells ..."],
    weight_power: float = 2.0,
    *,
    implementation: Literal["torch", "warp"] | None = None,
) -> Float[torch.Tensor, "n_cells n_spatial_dims ..."]:
    r"""Compute gradient at cells using weighted least-squares.

    Parameters
    ----------
    mesh : Mesh
        Simplicial mesh.
    cell_values : Float[torch.Tensor, "n_cells ..."]
        Values at cells.
    weight_power : float
        Exponent for inverse-distance weighting.
    implementation : {"torch", "warp"} or None, optional
        Backend for the solve. ``None`` picks PyTorch, because a cell near the
        boundary may have too few neighbors to determine the gradient: PyTorch
        then returns the minimum-norm solution, and Warp, with its small fixed
        regularization, about the same or zero. Warp is faster and computes in
        ``float32``.

    Returns
    -------
    Float[torch.Tensor, "n_cells n_spatial_dims ..."]
        Gradient vectors at cells, shape
        ``(n_cells, n_spatial_dims, ...)``.
    """
    return _compute_gradients_cells_lsq(
        mesh, [cell_values], weight_power, implementation=implementation
    )[0]


def _compute_gradients_cells_lsq(
    mesh: "Mesh",
    cell_values: Sequence[Float[torch.Tensor, "n_cells ..."]],
    weight_power: float = 2.0,
    *,
    implementation: Literal["torch", "warp"] | None = None,
) -> list[Float[torch.Tensor, "n_cells n_spatial_dims ..."]]:
    """Gradients of several fields of one dtype at cells, by
    :func:`compute_gradient_cells_lsq`, sharing their LSQ systems."""
    from physicsnemo.mesh.calculus._lsq_reconstruction import (
        _compute_cell_gradients_lsq,
    )

    return _compute_cell_gradients_lsq(
        mesh, cell_values, weight_power, implementation=implementation
    )


def _unoriented_point_normals(
    mesh: "Mesh",
) -> Float[torch.Tensor, "n_points n_spatial_dims"]:
    """Unit normals at the points of a codimension-1 mesh, for tangent planes.

    Those of :attr:`~physicsnemo.mesh.Mesh.point_normals`, from the cells
    around each point oriented consistently first, as
    :func:`~physicsnemo.mesh.repair.fix_orientation` orients a mesh, but around
    that point alone. Where neighboring cells are wound oppositely (as in
    ``get_boundary_mesh`` output or on a Möbius strip), their normals would
    otherwise cancel in the sum. The orientation follows from connectivity, so
    the tangent planes do not depend on the winding at any angle between the
    cells, and consistently wound meshes get ``point_normals`` itself. Cached,
    as point normals are.
    """

    def compute() -> torch.Tensor:
        from physicsnemo.mesh.repair.orientation import _flips_around_points

        # Cached with the topology, as adjacencies are, also when the points
        # require gradients: the flips depend on the connectivity alone
        flip = mesh._cache.get(("topology", "flips_around_points"), None)
        if flip is None:
            flip = _flips_around_points(mesh.cells, mesh.n_points)
            mesh._cache["topology", "flips_around_points"] = flip
        if flip.numel() == 0:  # no cell flips
            return mesh.point_normals
        return mesh._compute_point_normals(mesh._point_normal_weighting, flip=flip)

    return mesh._cached(("point", "unoriented_normals"), compute)


def project_to_tangent_space(
    mesh: "Mesh",
    gradients: Float[torch.Tensor, "n n_spatial_dims ..."],
    location: Literal["points", "cells"],
) -> Float[torch.Tensor, "n n_spatial_dims ..."]:
    r"""Project gradients onto manifold tangent space for intrinsic derivatives.

    For manifolds where ``n_manifold_dims < n_spatial_dims`` (e.g. surfaces in
    3D), the intrinsic gradient lies in the tangent space of the manifold.

    Parameters
    ----------
    mesh : Mesh
        Simplicial mesh.
    gradients : Float[torch.Tensor, "n n_spatial_dims ..."]
        Extrinsic gradients.
    location : {"points", "cells"}
        Whether gradients are at points or cells.

    Returns
    -------
    Float[torch.Tensor, "n n_spatial_dims ..."]
        Intrinsic gradients (projected onto tangent space), same shape as input.

    Notes
    -----
    For codimension-1 manifolds:

    1. get the normal vector at each point/cell,
    2. project the gradient,
       :math:`\nabla_\text{int} f = \nabla f - (\nabla f \cdot \hat{n}) \, \hat{n}`.

    For higher codimension, each cell's gradient is projected onto the span of
    that cell's edges (for a segment, its direction); at points, PCA on a local
    neighborhood is used to estimate the tangent space.
    """
    if mesh.codimension == 0:
        # Manifold fills the space: intrinsic = extrinsic
        return gradients

    elif mesh.codimension == 1:
        ### Codimension-1: use normals for projection
        if location == "cells":
            # Use cell normals
            normals = mesh.cell_normals  # (n_cells, n_spatial_dims)
        else:
            # For points, use weighted averages of the normals of adjacent cells
            normals = _unoriented_point_normals(mesh)  # (n_points, n_spatial_dims)

        ### Project: grad_intrinsic = grad - (grad·n)n
        # grad·n contracts along the spatial dimension (dim=1 for gradients)
        if gradients.ndim == 2:
            # Scalar gradient: (n, n_spatial_dims)
            grad_dot_n = (gradients * normals).sum(dim=-1, keepdim=True)  # (n, 1)
            grad_intrinsic = gradients - grad_dot_n * normals  # (n, n_spatial_dims)
        else:
            # Tensor gradient: (n, n_spatial_dims, ...)
            # Contract along spatial dimension (dim=1)
            # normals is (n, n_spatial_dims), need to broadcast to match gradient shape

            # Expand normals to (n, n_spatial_dims, 1, 1, ...)
            normals_expanded = normals.view(
                normals.shape[0],  # n
                normals.shape[1],  # n_spatial_dims
                *([1] * (gradients.ndim - 2)),  # broadcast dimensions
            )

            # Dot product: sum over spatial dimension
            grad_dot_n = (gradients * normals_expanded).sum(
                dim=1, keepdim=True
            )  # (n, 1, ...)

            # Project out normal component
            grad_intrinsic = (
                gradients - grad_dot_n * normals_expanded
            )  # (n, n_spatial_dims, ...)

        return grad_intrinsic

    elif location == "cells":
        ### Higher codimension at cells: project onto each cell's own span
        cell_vertices = mesh.points[mesh.cells]  # (n_cells, n_verts, n_spatial_dims)
        edge_vectors = cell_vertices[:, 1:] - cell_vertices[:, :1]
        # Orthonormal tangent basis: (n_cells, n_spatial_dims, n_manifold_dims)
        tangents, _ = torch.linalg.qr(edge_vectors.transpose(1, 2))
        projector = tangents @ tangents.transpose(1, 2)  # (n_cells, n_s, n_s)
        dtype = torch.promote_types(gradients.dtype, projector.dtype)
        return torch.einsum(
            "nij,nj...->ni...", projector.to(dtype), gradients.to(dtype)
        )

    else:
        ### Higher codimension at points: use PCA to estimate tangent space
        from physicsnemo.mesh.calculus._pca_tangent import (
            project_gradient_to_tangent_space_pca,
        )

        return project_gradient_to_tangent_space_pca(mesh, gradients)
