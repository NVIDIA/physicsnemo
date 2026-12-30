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

"""Tests for the mesh signed distance field.

:func:`physicsnemo.mesh.spatial.signed_distance_field` delegates to the
Warp-backed :func:`physicsnemo.nn.functional.signed_distance_field` op
(``wp.mesh_query_point_sign_normal`` / ``wp.mesh_query_point_sign_winding_number``),
so correctness here is validated against analytic ground truth (sphere,
tetrahedron, L-prism) rather than an internal reference implementation.
"""

import math

import pytest
import torch

from physicsnemo.mesh import Mesh
from physicsnemo.mesh.spatial.sdf import sdf_normals, signed_distance_field


# Build a simple tetrahedron surface mesh as four triangles (a deterministic
# fixture with known SDF values).
def _tetrahedron_mesh() -> Mesh:
    """A tetrahedron surface mesh: 12 vertices, 4 triangles, known SDF values."""
    vertices = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    cells = torch.arange(12, dtype=torch.int64).reshape(-1, 3)
    return Mesh(points=vertices, cells=cells)


def _uv_sphere_mesh(n_rings: int = 40, n_segments: int = 80) -> Mesh:
    """Build a UV-sphere triangle mesh (unit radius) for analytic SDF checks."""
    phi = torch.linspace(0, math.pi, n_rings + 2)[1:-1]
    theta = torch.linspace(0, 2 * math.pi, n_segments + 1)[:-1]
    phi_g, theta_g = torch.meshgrid(phi, theta, indexing="ij")
    sin_phi = phi_g.sin()
    ring = torch.stack(
        [sin_phi * theta_g.cos(), sin_phi * theta_g.sin(), phi_g.cos()], dim=-1
    ).reshape(-1, 3)
    vertices = torch.cat(
        [torch.tensor([[0.0, 0.0, 1.0]]), ring, torch.tensor([[0.0, 0.0, -1.0]])]
    ).float()

    south = n_rings * n_segments + 1
    j = torch.arange(n_segments)
    j_next = (j + 1) % n_segments
    north = torch.stack([torch.zeros_like(j), 1 + j, 1 + j_next], dim=1)
    r = torch.arange(n_rings - 1).unsqueeze(1)
    base = 1 + r * n_segments
    p00, p01 = base + j, base + j_next
    p10, p11 = base + n_segments + j, base + n_segments + j_next
    body = torch.stack(
        [torch.stack([p00, p10, p11], -1), torch.stack([p00, p11, p01], -1)], dim=2
    ).reshape(-1, 3)
    last = south - n_segments
    south_fan = torch.stack([last + j, torch.full_like(j, south), last + j_next], dim=1)
    faces = torch.cat([north, body, south_fan]).to(torch.int32)
    return Mesh(points=vertices, cells=faces)


# ---------------------------------------------------------------------------
# L-prism: a non-convex, sharp-edged watertight surface for sign-correctness
# checks. The single nearest-face pseudo-normal is unreliable at sharp edges,
# whereas the winding number is robust; these helpers expose that difference.
# ---------------------------------------------------------------------------

_L_PRISM_HEIGHT = 0.6  # z-extent of the extruded L cross-section


def _l_prism_inside(points: torch.Tensor) -> torch.Tensor:
    r"""Exact inside test for the L-prism (strict interior).

    The L cross-section is the union of a bottom rectangle
    :math:`(0, 1) \times (0, 0.5)` and a top-left rectangle
    :math:`(0, 0.5) \times (0, 1)`, extruded over :math:`(0, H)` in ``z``; the
    notch (``x > 0.5`` and ``y > 0.5``) is outside. Used both as ground truth and
    to orient the mesh outward.

    Parameters
    ----------
    points : torch.Tensor
        Query points, shape :math:`(\dots, 3)`.

    Returns
    -------
    torch.Tensor
        Boolean tensor of shape :math:`(\dots,)`; ``True`` strictly inside.
    """
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    in_z = (z > 0) & (z < _L_PRISM_HEIGHT)
    bottom = (x > 0) & (x < 1.0) & (y > 0) & (y < 0.5)
    top_left = (x > 0) & (x < 0.5) & (y > 0) & (y < 1.0)
    return in_z & (bottom | top_left)


def _l_prism_mesh() -> Mesh:
    r"""Build a watertight, outward-oriented L-prism surface mesh.

    A non-convex L-shaped polygon (one reflex corner) extruded in ``z`` into a
    closed triangular surface with both convex and reflex sharp edges. Small and
    fully self-contained (12 vertices, 20 triangles).

    Returns
    -------
    Mesh
        Triangle surface mesh (12 vertices, 20 triangles); triangles are wound so
        normals point outward.
    """
    # L-polygon corners in CCW order; index 3 is the reflex corner. The polygon
    # is star-shaped from corner 0, so each cap is a simple fan from that corner.
    corners = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]],
        dtype=torch.float32,
    )
    bottom = torch.cat([corners, torch.zeros(6, 1)], dim=1)
    top = torch.cat([corners, torch.full((6, 1), _L_PRISM_HEIGHT)], dim=1)
    vertices = torch.cat([bottom, top], dim=0)  # top vertex i lives at index i + 6

    # Two caps (fans from corner 0 / 6) plus one quad -> two triangles per wall.
    faces = [
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 5],
        [6, 7, 8],
        [6, 8, 9],
        [6, 9, 10],
        [6, 10, 11],
    ]
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]:
        faces += [[a, b, b + 6], [a, b + 6, a + 6]]
    faces = torch.tensor(faces, dtype=torch.int64)

    # Orient every face outward: reverse the winding of any triangle whose raw
    # normal points into the solid (tested by nudging the centroid along it).
    tri = vertices[faces]  # (n_faces, 3, 3)
    normals = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centroids = tri.mean(dim=1)
    points_inward = _l_prism_inside(centroids + 1e-4 * normals)
    faces[points_inward] = faces[points_inward][:, [0, 2, 1]]
    return Mesh(points=vertices, cells=faces)


def _open_uv_sphere_mesh(n_rings: int = 40, n_segments: int = 80) -> Mesh:
    """A UV sphere with the south polar cap removed (non-watertight surface)."""
    phi = torch.linspace(0, math.pi, n_rings + 2)[1:-1]
    theta = torch.linspace(0, 2 * math.pi, n_segments + 1)[:-1]
    phi_g, theta_g = torch.meshgrid(phi, theta, indexing="ij")
    sin_phi = phi_g.sin()
    ring = torch.stack(
        [sin_phi * theta_g.cos(), sin_phi * theta_g.sin(), phi_g.cos()], dim=-1
    ).reshape(-1, 3)
    vertices = torch.cat(
        [torch.tensor([[0.0, 0.0, 1.0]]), ring, torch.tensor([[0.0, 0.0, -1.0]])]
    ).float()

    j = torch.arange(n_segments)
    j_next = (j + 1) % n_segments
    # North fan + body, but drop the south fan so the surface has a hole.
    north = torch.stack([torch.zeros_like(j), 1 + j, 1 + j_next], dim=1)
    r = torch.arange(n_rings - 1).unsqueeze(1)
    base = 1 + r * n_segments
    p00, p01 = base + j, base + j_next
    p10, p11 = base + n_segments + j, base + n_segments + j_next
    body = torch.stack(
        [torch.stack([p00, p10, p11], -1), torch.stack([p00, p11, p01], -1)], dim=2
    ).reshape(-1, 3)
    faces = torch.cat([north, body]).to(torch.int32)
    return Mesh(points=vertices, cells=faces)


def _l_prism_thick_mesh(thickness: float = 1.0) -> Mesh:
    """Watertight, outward-wound L-shaped triangular prism (non-convex solid).

    The cross-section (in the xy-plane) is the hexagon ``(0,0) -> (2,0) ->
    (2,1) -> (1,1) -> (1,2) -> (0,2)`` with a *reflex* (concave) corner at
    ``(1, 1)``, extruded along ``z`` to ``thickness``. Caps are simple fans from
    a single vertex (the polygon is star-shaped from ``(0, 0)``), walls are one
    quad per boundary edge, and every triangle is wound so its normal points
    outward. The reflex edge at ``x = y = 1`` is the sharp feature where a single
    face normal is insufficient to sign the field.
    """
    boundary = torch.tensor(
        [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]]
    )
    n = boundary.shape[0]
    bottom = torch.cat([boundary, torch.zeros(n, 1)], dim=1)
    top = torch.cat([boundary, torch.full((n, 1), thickness)], dim=1)
    vertices = torch.cat([bottom, top], dim=0).float()  # (2n, 3); top vertex = n + i

    # Bottom cap, outward normal -z: reversed fan from vertex 0.
    bottom_cap = [[0, i + 1, i] for i in range(1, n - 1)]
    # Top cap, outward normal +z: fan from vertex n.
    top_cap = [[n, n + i, n + i + 1] for i in range(1, n - 1)]
    # Side walls, outward in-plane normal: a quad (two triangles) per edge.
    walls = [
        tri
        for i in range(n)
        for tri in ([i, (i + 1) % n, n + (i + 1) % n], [i, n + (i + 1) % n, n + i])
    ]
    faces = bottom_cap + top_cap + walls

    return Mesh(points=vertices, cells=torch.tensor(faces, dtype=torch.int32))


def _inside_l(points: torch.Tensor, thickness: float = 1.0) -> torch.Tensor:
    """Exact inside/outside test for the :func:`_l_prism_thick` solid (the oracle)."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    in_z = (z >= 0.0) & (z <= thickness)
    in_xy = ((x >= 0.0) & (x <= 2.0) & (y >= 0.0) & (y <= 1.0)) | (
        (x >= 0.0) & (x <= 1.0) & (y >= 1.0) & (y <= 2.0)
    )
    return in_z & in_xy


def _closest_point_on_triangles(query: torch.Tensor, tri: torch.Tensor) -> torch.Tensor:
    """Closest point on each (non-degenerate) triangle to its paired query point.

    Test-local oracle: vectorized Voronoi-region classification (Ericson,
    *Real-Time Collision Detection*, section 5.1.5), independent of the
    implementation under test.

    Parameters
    ----------
    query : torch.Tensor
        Query points, shape ``(n, 3)``.
    tri : torch.Tensor
        Triangle vertices, shape ``(n, 3, 3)`` (vertex axis is dim 1).
    """
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a

    ap = query - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = query - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = query - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Start from the face-interior projection, then override with each Voronoi
    # region. Applying the cascade's tests in reverse order reproduces its
    # priority; masked-out lanes may divide by zero, which ``torch.where``
    # discards.
    denom = va + vb + vc
    v = (vb / denom).unsqueeze(-1)
    w = (vc / denom).unsqueeze(-1)
    closest = a + ab * v + ac * w

    t_bc = ((d4 - d3) / ((d4 - d3) + (d5 - d6))).unsqueeze(-1)
    on_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    closest = torch.where(on_bc.unsqueeze(-1), b + (c - b) * t_bc, closest)

    t_ac = (d2 / (d2 - d6)).unsqueeze(-1)
    on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    closest = torch.where(on_ac.unsqueeze(-1), a + ac * t_ac, closest)

    t_ab = (d1 / (d1 - d3)).unsqueeze(-1)
    on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    closest = torch.where(on_ab.unsqueeze(-1), a + ab * t_ab, closest)

    at_c = (d6 >= 0) & (d5 <= d6)
    closest = torch.where(at_c.unsqueeze(-1), c, closest)
    at_b = (d3 >= 0) & (d4 <= d3)
    closest = torch.where(at_b.unsqueeze(-1), b, closest)
    at_a = (d1 <= 0) & (d2 <= 0)
    closest = torch.where(at_a.unsqueeze(-1), a, closest)

    return closest


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("use_winding", [False, True])
def test_sdf_tetrahedron_reference(dtype, use_winding, device):
    """Match the known deterministic tetrahedron SDF values."""
    device = torch.device(device)
    mesh = _tetrahedron_mesh().to(device=device, dtype=dtype)
    query_points = torch.tensor(
        [[1.0, 1.0, 1.0], [0.05, 0.1, 0.1]], device=device, dtype=dtype
    )

    sdf_out, hit_points, _ = signed_distance_field(
        mesh,
        query_points,
        use_sign_winding_number=use_winding,
    )

    torch.testing.assert_close(
        sdf_out,
        torch.tensor([1.1547, -0.05], device=device, dtype=dtype),
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        hit_points,
        torch.tensor(
            [[0.33333322, 0.33333334, 0.3333334], [0.0, 0.10, 0.10]],
            device=device,
            dtype=dtype,
        ),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("use_winding", [False, True])
def test_sdf_sphere_analytic(use_winding, device):
    """SDF of a tessellated unit sphere matches the analytic ``|r| - 1``."""
    device = torch.device(device)
    mesh = _uv_sphere_mesh().to(device)

    torch.manual_seed(0)
    query = (torch.rand(4096, 3, device=device) * 3.0 - 1.5).float()
    radius = query.norm(dim=-1)
    gt = radius - 1.0

    sdf_out, hit, _ = signed_distance_field(
        mesh, query, use_sign_winding_number=use_winding
    )

    # The error is dominated by the polygonal approximation of the sphere, not
    # the algorithm; a coarse tolerance captures that the magnitude is correct.
    torch.testing.assert_close(sdf_out, gt, atol=5e-3, rtol=0.0)

    # Sign must agree with the analytic field away from the surface.
    far = gt.abs() > 0.05
    assert torch.all(sdf_out[far].sign() == gt[far].sign())

    # Hit points lie (approximately) on the unit sphere.
    torch.testing.assert_close(
        hit.norm(dim=-1), torch.ones_like(radius), atol=5e-3, rtol=0.0
    )


def test_sdf_preserves_input_shape(device):
    """Output SDF/hit-point shapes follow the (possibly batched) query shape."""
    device = torch.device(device)
    mesh = _tetrahedron_mesh().to(device)
    query = torch.rand(4, 5, 3, device=device)

    sdf_out, hit, hit_faces = signed_distance_field(mesh, query)
    assert sdf_out.shape == (4, 5)
    assert hit.shape == (4, 5, 3)
    assert hit_faces.shape == (4, 5)
    assert hit_faces.dtype == torch.long


def test_sdf_error_handling(device):
    """Input validation for the public (Mesh) SDF interface."""
    device = torch.device(device)
    mesh = _tetrahedron_mesh().to(device)
    query = torch.tensor([[0.1, 0.2, 0.3]], device=device, dtype=torch.float32)

    bad_queries = torch.randn(4, 2, device=device)
    with pytest.raises(ValueError, match="last dimension of size 3"):
        signed_distance_field(mesh, bad_queries)

    # Non-triangle connectivity (cells wider than 3) is rejected up front.
    quad_cells = torch.zeros(2, 4, device=device, dtype=torch.int64)
    with pytest.raises(ValueError, match="triangle mesh"):
        signed_distance_field(Mesh(points=mesh.points, cells=quad_cells), query)

    # A mesh embedded in 2D has no well-defined 3D signed distance.
    flat_points = mesh.points[:, :2].contiguous()
    with pytest.raises(ValueError, match="3D mesh"):
        signed_distance_field(Mesh(points=flat_points, cells=mesh.cells), query)

    # A negative search radius is rejected rather than silently behaving
    # like its absolute value.
    with pytest.raises(ValueError, match="max_dist"):
        signed_distance_field(mesh, query, max_dist=-1.0)


def test_sdf_hit_faces_identify_nearest_face(device):
    """``hit_faces`` indexes the face that realizes the reported distance.

    Recomputing the closest point on the returned face (with the test-local
    Ericson oracle) must reproduce both the hit point and the unsigned
    distance.
    """
    device = torch.device(device)
    mesh = _uv_sphere_mesh().to(device)

    torch.manual_seed(0)
    query = (torch.rand(2048, 3, device=device) * 3.0 - 1.5).float()

    sdf_out, hit, hit_faces = signed_distance_field(mesh, query)

    assert hit_faces.dtype == torch.long
    assert hit_faces.min() >= 0
    assert hit_faces.max() < mesh.n_cells
    tri = mesh.points.float()[mesh.cells.long()[hit_faces]]
    closest = _closest_point_on_triangles(query, tri)
    torch.testing.assert_close(
        (query - closest).norm(dim=-1), sdf_out.abs(), atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(closest, hit, atol=1e-6, rtol=1e-5)


def test_sdf_empty_mesh_raises(device):
    """A mesh with no faces has no surface, so the query must raise."""
    device = torch.device(device)
    points = _tetrahedron_mesh().to(device).points
    empty_mesh = Mesh(
        points=points, cells=torch.zeros(0, 3, device=device, dtype=torch.int64)
    )
    query = torch.tensor([[0.1, 0.2, 0.3]], device=device, dtype=torch.float32)

    with pytest.raises(ValueError, match="no faces"):
        signed_distance_field(empty_mesh, query)


def test_repair_degenerate_faces(device):
    """Degenerate faces are repaired into valid thin triangles; others untouched.

    Warp's mesh closest-point query skips (near-)zero-area faces, silently
    reporting the distance to some farther valid face instead. The call-time
    repair must therefore replace every repeated-vertex or collinear face with
    a valid thin triangle spanning the same longest edge, moving the surface by
    no more than the documented offset ``h``, while leaving valid faces
    bit-identical and point-like faces alone.
    """
    from physicsnemo.mesh.spatial.sdf import (
        _DEGENERATE_TRI_REL_HEIGHT,
        _repair_degenerate_faces,
    )

    device = torch.device(device)
    torch.manual_seed(0)
    n = 10_000
    a = torch.randn(n, 3, device=device)
    b = torch.randn(n, 3, device=device)
    t_mid = torch.rand(n, 1, device=device) * 2 - 0.5
    mid = a + (b - a) * t_mid  # collinear, inside and beyond the a-b span

    def seg_dist(p, s0, s1):
        d = s1 - s0
        denom = (d * d).sum(-1)
        t = ((p - s0) * d).sum(-1) / denom.clamp(min=1e-30)
        t = torch.where(denom > 0, t.clamp(0.0, 1.0), torch.zeros_like(t))
        return (p - (s0 + d * t.unsqueeze(-1))).norm(dim=-1)

    degenerate_tris = [
        torch.stack([a, a, b], dim=1),
        torch.stack([a, b, a], dim=1),
        torch.stack([b, a, a], dim=1),
        torch.stack([a, mid, b], dim=1),
    ]
    for tri in degenerate_tris:
        repaired = _repair_degenerate_faces(tri)
        ra, rb, rc = repaired[:, 0], repaired[:, 1], repaired[:, 2]
        # Valid now: relative height comfortably above the float32 danger zone.
        area2 = torch.linalg.cross(rb - ra, rc - ra, dim=-1).norm(dim=-1)
        edge_max = torch.stack(
            [(rb - ra).norm(dim=-1), (rc - ra).norm(dim=-1), (rc - rb).norm(dim=-1)],
            dim=-1,
        ).amax(dim=-1)
        rel_height = area2 / edge_max.clamp(min=1e-30) ** 2
        assert torch.all(rel_height > 0.5 * _DEGENERATE_TRI_REL_HEIGHT)
        # The repaired surface stays within h of the original geometry: every
        # repaired vertex lies within h of the union of the original edges.
        # (Individual vertices may travel far -- a repeated vertex moves to
        # the edge midpoint -- but never off the original segment by more
        # than h.)
        h = (_DEGENERATE_TRI_REL_HEIGHT * edge_max + 1e-5).unsqueeze(-1)
        dist_to_orig = torch.stack(
            [
                torch.minimum(
                    torch.minimum(
                        seg_dist(repaired[:, k], tri[:, 0], tri[:, 1]),
                        seg_dist(repaired[:, k], tri[:, 1], tri[:, 2]),
                    ),
                    seg_dist(repaired[:, k], tri[:, 2], tri[:, 0]),
                )
                for k in range(3)
            ],
            dim=-1,
        )
        assert torch.all(dist_to_orig <= h)

    # Point-like faces are left untouched (there is no edge to span).
    point_tri = torch.stack([a, a, a], dim=1)
    assert torch.equal(_repair_degenerate_faces(point_tri), point_tri)

    # Valid faces come back bit-identical.
    c = torch.randn(n, 3, device=device)
    valid = torch.stack([a, b, c], dim=1)
    area2 = torch.linalg.cross(b - a, c - a, dim=-1).norm(dim=-1)
    edge_max = torch.stack(
        [(b - a).norm(dim=-1), (c - a).norm(dim=-1), (c - b).norm(dim=-1)], dim=-1
    ).amax(dim=-1)
    valid = valid[area2 / edge_max**2 > 10 * _DEGENERATE_TRI_REL_HEIGHT]
    assert torch.equal(_repair_degenerate_faces(valid), valid)


def test_repair_degenerate_faces_keeps_orientation(device):
    """A thin face with a nonzero height keeps its plane and orientation.

    Moving the off-edge vertex to the far side of its edge, or out of the
    face's plane, turns the face's normal and so the pseudo-normal sign.
    """
    from physicsnemo.mesh.spatial.sdf import _repair_degenerate_faces

    device = torch.device(device)
    torch.manual_seed(0)
    n = 10_000
    f64 = {"device": device, "dtype": torch.float64}
    a = torch.randn(n, 3, **f64)
    edge = torch.randn(n, 3, **f64)
    edge = edge / edge.norm(dim=-1, keepdim=True) * (1 + torch.rand(n, 1, **f64))
    b = a + edge
    w = torch.randn(n, 3, **f64)
    w = w - ((w * edge).sum(-1) / (edge * edge).sum(-1)).unsqueeze(-1) * edge
    w = w / w.norm(dim=-1, keepdim=True)
    t = torch.rand(n, 1, **f64)
    # Relative height 5e-5: below the repair threshold, far above float32 noise.
    c = a + t * edge + 5e-5 * edge.norm(dim=-1, keepdim=True) * w

    def unit_normal(tri):
        tri = tri.to(torch.float64)
        nrm = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        return nrm / nrm.norm(dim=-1, keepdim=True)

    for tri in (torch.stack([a, b, c], 1), torch.stack([c, a, b], 1)):
        tri = tri.to(torch.float32)
        repaired = _repair_degenerate_faces(tri)
        assert not torch.equal(repaired, tri)
        cos = (unit_normal(repaired) * unit_normal(tri)).sum(-1)
        assert torch.all(cos > 0.99)


def test_sdf_sliver_face_keeps_sign(device):
    """A repaired sliver on an outward closed surface keeps exterior points
    positive.

    The boundary of [0, 100]^3, with the y = 0 wall split at (50, 0, 99.999)
    into a valid sliver below its top edge. The query projects onto that wall,
    so its signed distance is +100.
    """
    device = torch.device(device)
    points = torch.tensor(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
            [0.5, 0, 0.99999],
        ],
        dtype=torch.float64,
        device=device,
    )
    cells = torch.tensor(
        [
            [0, 2, 1],
            [0, 3, 2],
            [1, 2, 6],
            [1, 6, 5],
            [0, 4, 7],
            [0, 7, 3],
            [3, 7, 6],
            [3, 6, 2],
            [4, 8, 5],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 8],
            [0, 8, 4],
        ],
        device=device,
    )
    mesh = Mesh(points=points * 100, cells=cells)
    query = torch.tensor(
        [[25.0, -100.0, 99.99], [25.0, -1.0, 99.99], [50.0, 50.0, 50.0]],
        dtype=torch.float64,
        device=device,
    )
    sdf_out, _, _ = signed_distance_field(mesh, query)
    torch.testing.assert_close(
        sdf_out,
        torch.tensor([100.0, 1.0, -50.0], dtype=torch.float64, device=device),
        atol=1e-3,
        rtol=0.0,
    )


def test_sdf_degenerate_face_mesh(device):
    """An isolated degenerate face reports the distance to its segment.

    End-to-end regression: a repeated-vertex face spanning the segment
    (0,0,0)-(4,0,0) must report the distance to that segment (nearest point
    (4,0,0) here) -- not the distance to one of its vertices (an error of ~4
    here if the degenerate face were mishandled).
    """
    device = torch.device(device)
    # One repeated-vertex face spanning a segment, plus a far valid triangle so
    # the mesh also contains non-degenerate geometry.
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [101.0, 0.0, 0.0],
            [100.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    cells = torch.tensor([[0, 1, 1], [2, 3, 4]], dtype=torch.int64, device=device)
    mesh = Mesh(points=points, cells=cells)

    query = torch.tensor([[4.5, 0.2, 0.0]], dtype=torch.float32, device=device)
    sdf_out, hit, _ = signed_distance_field(mesh, query, use_sign_winding_number=True)

    true_dist = math.hypot(0.5, 0.2)
    torch.testing.assert_close(
        sdf_out.abs(),
        torch.tensor([true_dist], device=device),
        atol=1e-3,
        rtol=0.0,
    )
    torch.testing.assert_close(
        hit,
        torch.tensor([[4.0, 0.0, 0.0]], device=device),
        atol=1e-3,
        rtol=0.0,
    )


def test_sdf_max_dist_unbounded_and_narrow_band(device):
    """Default is exact/unbounded; a finite ``max_dist`` is a narrow band.

    The unbounded default must resolve a far query to its true nearest triangle
    (never the silent ``sdf == 0`` / ``hit == query`` on-surface result), while a
    finite ``max_dist`` smaller than the true distance reports the query as
    ``NaN`` and leaves in-band queries identical to the unbounded result.
    """
    device = torch.device(device)
    mesh = _tetrahedron_mesh().to(device)

    far = torch.tensor([[100.0, 100.0, 100.0]], device=device, dtype=torch.float32)
    near = torch.tensor([[0.05, 0.1, 0.1]], device=device, dtype=torch.float32)

    # Unbounded default: the far query finds its true nearest triangle.
    sdf_far, hit_far, _ = signed_distance_field(mesh, far)
    assert torch.isfinite(sdf_far).all()
    assert sdf_far.abs().item() > 1.0
    assert not torch.allclose(hit_far, far)

    # Finite band below the true distance: the far query is out of band ->
    # NaN results and a -1 face index (int64 has no NaN).
    sdf_band, hit_band, faces_band = signed_distance_field(mesh, far, max_dist=1.0)
    assert torch.isnan(sdf_band).all()
    assert torch.isnan(hit_band).all()
    assert (faces_band == -1).all()

    # An in-band query with a finite max_dist matches the unbounded result.
    sdf_unbounded, _, faces_unbounded = signed_distance_field(mesh, near)
    sdf_in_band, _, faces_in_band = signed_distance_field(mesh, near, max_dist=10.0)
    assert torch.isfinite(sdf_in_band).all()
    torch.testing.assert_close(sdf_in_band, sdf_unbounded, atol=1e-5, rtol=1e-5)
    assert (faces_in_band == faces_unbounded).all()
    assert (faces_in_band >= 0).all()


def test_sdf_pseudo_normal_sign_correct_at_sharp_edges_l_prism(device):
    r"""The default sign is robust at sharp convex and reflex edges.

    Near a sharp edge the nearest feature is shared by two faces with very
    different normals, so a naive single-face normal flips the sign. Warp's
    ``mesh_query_point_sign_normal`` uses an angle-weighted pseudo-normal at
    the closest feature, which must classify the L-prism's interior correctly
    away from the surface.
    """
    device = torch.device(device)
    mesh = _l_prism_mesh().to(device)

    # Build the query set on CPU (device-independent point set), then move it.
    # The expanded box reaches into the exterior wedges of the convex edges; the
    # cluster densely probes the reflex edge at (x, y) = (0.5, 0.5).
    torch.manual_seed(0)
    lo = torch.tensor([-0.25, -0.25, -0.25])
    hi = torch.tensor([1.25, 1.25, _L_PRISM_HEIGHT + 0.25])
    box = lo + (hi - lo) * torch.rand(200_000, 3)
    reflex = torch.rand(100_000, 3)
    reflex[:, 0] = 0.35 + 0.30 * reflex[:, 0]
    reflex[:, 1] = 0.35 + 0.30 * reflex[:, 1]
    reflex[:, 2] = _L_PRISM_HEIGHT * reflex[:, 2]
    query = torch.cat([box, reflex], dim=0).to(device)

    sdf_out, _, _ = signed_distance_field(mesh, query, use_sign_winding_number=False)

    # The distance magnitude is correct; only the sign is in question. Compare to
    # the analytic interior away from the surface, where the sign is unambiguous.
    inside = _l_prism_inside(query)
    away = sdf_out.abs() > 1e-3
    wrong = ((sdf_out < 0) != inside) & away

    n_wrong = int(wrong.sum())
    assert n_wrong == 0, (
        f"Pseudo-normal sign misclassified {n_wrong} of "
        f"{int(away.sum())} points near the L-prism's sharp edges."
    )


def test_sdf_winding_sign_correct_at_sharp_edges(device):
    r"""Control: the winding-number sign is correct on the same L-prism.

    Identical sharp-edged mesh as
    ``test_sdf_pseudo_normal_sign_correct_at_sharp_edges_l_prism`` but with
    ``use_sign_winding_number=True``. The generalized winding number is robust at
    sharp edges, so the sign matches the analytic interior.
    """
    device = torch.device(device)
    mesh = _l_prism_mesh().to(device)

    torch.manual_seed(1)
    lo = torch.tensor([-0.2, -0.2, -0.2])
    hi = torch.tensor([1.2, 1.2, _L_PRISM_HEIGHT + 0.2])
    query = (lo + (hi - lo) * torch.rand(40_000, 3)).to(device)

    sdf_out, _, _ = signed_distance_field(mesh, query, use_sign_winding_number=True)

    # Exclude a near-surface band: Warp's winding-number query is an
    # approximation (Barnes-Hut-style far-field expansion) that is only loose
    # right at the surface.
    inside = _l_prism_inside(query)
    away = sdf_out.abs() > 0.05
    wrong = ((sdf_out < 0) != inside) & away
    assert int(wrong.sum()) == 0


def test_sdf_winding_sign_non_watertight(device):
    """On a holed (non-watertight) surface the winding-number sign is robust.

    The generalized winding number degrades gracefully on open meshes: away
    from the surface and from the hole's rim, the sign must still match the
    analytic sphere interior. (The pseudo-normal sign has no such guarantee on
    open meshes, which is exactly why ``use_sign_winding_number=True`` exists.)
    """
    device = torch.device(device)
    mesh = _open_uv_sphere_mesh().to(device)

    torch.manual_seed(1)
    query = (torch.rand(4096, 3, device=device) * 3.0 - 1.5).float()
    radius = query.norm(dim=-1)
    # Exclude the near-surface shell and a cone around the missing south cap,
    # where the winding number legitimately transitions through 0.5.
    near_hole = (query[:, 2] < -0.7) | (
        (query - torch.tensor([[0.0, 0.0, -1.0]], device=device)).norm(dim=-1) < 0.5
    )
    away = ((radius - 1.0).abs() > 0.1) & ~near_hole

    sdf_out, _, _ = signed_distance_field(mesh, query, use_sign_winding_number=True)

    inside = radius < 1.0
    wrong = ((sdf_out < 0) != inside) & away
    assert int(wrong.sum()) == 0


# ---------------------------------------------------------------------------
# Sharp / non-convex sign correctness. On an L-prism the closest surface point
# frequently lands on an edge or vertex shared by several faces. A single
# nearest-face normal is then insufficient: the query can sit behind that one
# face's half-plane while still being outside the solid, flipping the sign. The
# angle-weighted pseudo-normal (face/edge/vertex feature) and the winding number
# both stay correct -- here checked against the exact analytic inside/outside.
# ---------------------------------------------------------------------------


def _l_prism_probe_grid(device: torch.device, thickness: float = 1.0):
    """A dense grid of probes straddling the L-prism's surface and reflex edge.

    The grid is shifted off the mesh's round coordinates: an unshifted grid
    contains points *exactly* equidistant to several surface features (e.g.
    ``(0.5, 1.0, 0.5)`` ties the ``x = 0`` wall, both caps, and the reflex
    corner), where the nearest feature -- and hence the pseudo-normal sign --
    is legitimately ambiguous and implementation-defined.
    """
    g = torch.linspace(-0.5, 2.5, 31) + 0.0137
    z = torch.linspace(-0.4, thickness + 0.4, 13) + 0.0071
    gx, gy, gz = torch.meshgrid(g, g, z, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).to(device)


def test_sdf_winding_sign_correct_at_sharp_edges_grid(device):
    """Winding-number sign matches the analytic L-prism field (companion check)."""
    device = torch.device(device)
    thickness = 1.0
    mesh = _l_prism_thick_mesh(thickness).to(device)

    query = _l_prism_probe_grid(device, thickness)
    gt_inside = _inside_l(query, thickness)

    sdf_out, _, _ = signed_distance_field(mesh, query, use_sign_winding_number=True)

    # Compare signs away from the surface. Warp's winding-number query is an
    # approximation that is only unreliable in a thin band hugging the (sharp)
    # surface, so exclude points within 0.1 of it.
    away = sdf_out.abs() > 0.1
    expected = torch.where(
        gt_inside, -torch.ones_like(sdf_out), torch.ones_like(sdf_out)
    )
    assert torch.all(sdf_out[away].sign() == expected[away])


def test_sdf_pseudo_normal_sign_correct_at_sharp_edges(device):
    """Angle-weighted pseudo-normal sign matches the analytic L-prism field.

    Regression for the default (``use_sign_winding_number=False``) sign path:
    using only the nearest face normal misclassifies points whose closest point
    lies on the reflex edge / its vertices, whereas the feature pseudo-normal
    agrees with the exact field (and with the winding-number companion above).
    """
    device = torch.device(device)
    thickness = 1.0
    mesh = _l_prism_thick_mesh(thickness).to(device)

    query = _l_prism_probe_grid(device, thickness)
    gt_inside = _inside_l(query, thickness)

    sdf_out, _, _ = signed_distance_field(mesh, query, use_sign_winding_number=False)

    away = sdf_out.abs() > 0.05
    expected = torch.where(
        gt_inside, -torch.ones_like(sdf_out), torch.ones_like(sdf_out)
    )
    assert torch.all(sdf_out[away].sign() == expected[away])


# ---------------------------------------------------------------------------
# Stream-overlap safety (CUDA-only).
# ---------------------------------------------------------------------------

_CUDA = torch.cuda.is_available()


@pytest.mark.skipif(not _CUDA, reason="CUDA required to check stream-sync-free SDF")
def test_sdf_no_winding_path_is_sync_free():
    """The default (pseudo-normal) SDF path and ``sdf_normals`` issue no host<->device syncs.

    The SDF transform runs on the dataloader's preprocessing stream; any host
    sync blocks the main thread mid-enqueue and prevents the prep-stream SDF
    kernels from overlapping the compute-stream model.
    ``set_sync_debug_mode("error")`` turns any synchronizing CUDA call into a
    ``RuntimeError``, so a clean second run proves the path is overlap-safe.
    (Mesh-index range validation on CUDA is a device-side ``_assert_async``
    for exactly this reason.)
    """
    device = torch.device("cuda")
    mesh = _uv_sphere_mesh().to(device)

    torch.manual_seed(0)
    query = (torch.rand(8192, 3, device=device) * 3.0 - 1.5).float()

    # Warm up OUTSIDE the guard: first-call costs (Warp module compilation and
    # loading, ``wp.init()``, caching-allocator growth) legitimately
    # synchronize. The guarded run below reuses the same query shape so no new
    # allocation is triggered.
    def run(mesh):
        _, hit, faces = signed_distance_field(
            mesh, query, use_sign_winding_number=False
        )
        sdf_normals(mesh, query, hit, faces)

    run(mesh)
    torch.cuda.synchronize()
    # A fresh mesh, so the guarded run computes the face normals of
    # ``sdf_normals`` rather than reading the warm-up's cache.
    mesh = Mesh(points=mesh.points, cells=mesh.cells)

    # ``error`` mode raises on *implicit* synchronizing ops (``.item()``,
    # ``.cpu()``, ``torch.unique``, ``nonzero`` ...) at enqueue time, so the
    # detection does not need a trailing ``torch.cuda.synchronize()`` inside the
    # guard -- and keeping the explicit sync outside avoids any version-specific
    # ambiguity about whether an intentional device sync is itself flagged.
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        run(mesh)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    torch.cuda.synchronize()


def test_sdf_backward_to_mesh_points(device):
    """Gradients reach ``mesh.points`` and ``query_points`` and match finite differences."""
    device = torch.device(device)
    points = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device=device,
    )
    cells = torch.tensor(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=torch.int64, device=device
    )
    query = torch.tensor(
        [[1.0, 1.0, 1.0], [0.1, 0.15, 0.2], [0.3, 0.3, -0.4], [1.2, -0.3, 0.1]],
        dtype=torch.float64,
        device=device,
    )

    def total_sdf(mesh_points: torch.Tensor, query_points: torch.Tensor):
        sdf_out, _, _ = signed_distance_field(
            Mesh(points=mesh_points, cells=cells), query_points
        )
        return sdf_out.sum()

    mesh_points = points.clone().requires_grad_(True)
    query_points = query.clone().requires_grad_(True)
    grad_points, grad_query = torch.autograd.grad(
        total_sdf(mesh_points, query_points), (mesh_points, query_points)
    )
    assert grad_points.dtype == torch.float64

    step = 1e-3
    for x, other_is_mesh, grad in (
        (points, False, grad_points),
        (query, True, grad_query),
    ):
        fd = torch.zeros_like(x)
        for i in range(x.numel()):
            offset = torch.zeros_like(x)
            offset.view(-1)[i] = step
            if other_is_mesh:
                plus = total_sdf(points, x + offset)
                minus = total_sdf(points, x - offset)
            else:
                plus = total_sdf(x + offset, query)
                minus = total_sdf(x - offset, query)
            fd.view(-1)[i] = (plus - minus) / (2.0 * step)
        torch.testing.assert_close(grad, fd, atol=1e-3, rtol=0.0)


def test_sdf_backward_through_degenerate_face_repair(device):
    """Gradients flow through the degenerate-face repair to the original points."""
    device = torch.device(device)
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [101.0, 0.0, 0.0],
            [100.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    cells = torch.tensor([[0, 1, 1], [2, 3, 4]], dtype=torch.int64, device=device)
    query = torch.tensor([[4.5, 0.2, 0.0]], dtype=torch.float32, device=device)

    sdf_out, _, _ = signed_distance_field(
        Mesh(points=points, cells=cells), query, use_sign_winding_number=True
    )
    (grad_points,) = torch.autograd.grad(sdf_out.abs().sum(), (points,))

    # The nearest point is the segment end (4, 0, 0), so moving that vertex
    # toward the query shortens the distance and nothing else moves it.
    direction = torch.tensor([0.5, 0.2, 0.0], device=device)
    direction = direction / direction.norm()
    torch.testing.assert_close(grad_points[1], -direction, atol=1e-3, rtol=0.0)
    torch.testing.assert_close(
        grad_points[[0, 2, 3, 4]],
        torch.zeros(4, 3, device=device),
        atol=1e-3,
        rtol=0.0,
    )


@pytest.mark.skipif(not _CUDA, reason="CUDA required to check stream-sync-free SDF")
def test_sdf_backward_is_sync_free():
    """The SDF backward pass issues no host<->device syncs."""
    device = torch.device("cuda")
    mesh = _uv_sphere_mesh().to(device)
    mesh_points = mesh.points.clone().requires_grad_(True)
    mesh = Mesh(points=mesh_points, cells=mesh.cells)

    torch.manual_seed(0)
    query = (torch.rand(8192, 3, device=device) * 3.0 - 1.5).requires_grad_(True)

    def run():
        sdf_out, _, _ = signed_distance_field(mesh, query)
        return torch.autograd.grad(sdf_out.sum(), (mesh_points, query))

    # Warm up outside the guard, as in the forward test above.
    run()
    torch.cuda.synchronize()

    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        run()
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    torch.cuda.synchronize()


def test_sdf_backward_ignores_misses(device):
    """A query beyond ``max_dist`` leaves the vertex gradients finite and unchanged."""
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 5.0, 0.0],
            [6.0, 5.0, 0.0],
            [5.0, 6.0, 0.0],
        ],
        device=device,
        requires_grad=True,
    )
    cells = torch.tensor([[0, 1, 2], [3, 4, 5]], device=device)
    query = torch.tensor([[5.2, 5.2, 0.5], [100.0, 100.0, 100.0]], device=device)

    sdf_out, _, faces = signed_distance_field(
        Mesh(points=points, cells=cells), query, max_dist=1.0
    )
    assert faces.tolist() == [1, -1]
    (grad_points,) = torch.autograd.grad(sdf_out[0], (points,))

    assert torch.isfinite(grad_points).all()
    torch.testing.assert_close(grad_points[:3], torch.zeros(3, 3, device=device))


def test_sdf_backward_does_not_depend_on_the_unit_of_length(device):
    """Shrinking the mesh and the query together leaves the gradients unchanged."""
    grads = []
    # Powers of two, so the scaled coordinates are exact in float32.
    for scale in (1.0, 2.0**-10):
        mesh = _box_mesh(scale).to(device)
        points = mesh.points.clone().requires_grad_(True)
        # Just outside the corner (10, 0.5, 1), along its diagonal.
        query = (torch.tensor([[10.0, 0.5, 1.0]], device=device) + 2.0**-8) * scale
        query.requires_grad_(True)
        sdf_out, _, _ = signed_distance_field(
            Mesh(points=points, cells=mesh.cells), query
        )
        grads.append(torch.autograd.grad(sdf_out.sum(), (points, query)))

    (grad_points, grad_query), milli_scale_grads = grads
    direction = torch.ones(3, device=device) / math.sqrt(3.0)
    torch.testing.assert_close(grad_query[0], direction)
    torch.testing.assert_close(grad_points[6], -direction)
    for at_unit_scale, at_milli_scale in zip(grads[0], milli_scale_grads, strict=True):
        torch.testing.assert_close(at_milli_scale, at_unit_scale)


def test_sdf_backward_half_precision_queries(device):
    """Rounding the hit point to a float16 query dtype does not turn the gradient."""
    points = torch.tensor(
        [[0.0, -1.0, 0.0], [2.0, -1.0, 2.0], [0.0, 3.0, 0.0]],
        device=device,
        requires_grad=True,
    )
    cells = torch.tensor([[0, 1, 2]], device=device)
    query = torch.tensor(
        [[1.0, 0.0, 1.0009765625]],
        device=device,
        dtype=torch.float16,
        requires_grad=True,
    )

    sdf_out, _, _ = signed_distance_field(Mesh(points=points, cells=cells), query)
    grad_points, grad_query = torch.autograd.grad(sdf_out.sum(), (points, query))

    # The closest point (1.00048828125, 0, 1.00048828125) lies between two
    # float16 values; the query sits on the side its face normal points to.
    direction = torch.tensor([-1.0, 0.0, 1.0], device=device) / math.sqrt(2.0)
    torch.testing.assert_close(grad_query[0].float(), direction, atol=1e-3, rtol=0.0)
    weights = torch.tensor([0.249755859375, 0.500244140625, 0.25], device=device)
    torch.testing.assert_close(
        grad_points, -weights[:, None] * direction, atol=1e-6, rtol=0.0
    )


def test_sdf_backward_on_the_surface_is_the_face_normal(device):
    """On a face, the gradient is the face normal, times -lambda_k for vertex k."""
    mesh = _flat_triangle_mesh().to(device)
    points = mesh.points.clone().requires_grad_(True)
    weights = torch.tensor([[0.2, 0.3, 0.5], [0.6, 0.2, 0.2]], device=device)
    query = (weights @ mesh.points).requires_grad_(True)

    sdf_out, _, _ = signed_distance_field(Mesh(points=points, cells=mesh.cells), query)
    grad_points, grad_query = torch.autograd.grad(sdf_out.sum(), (points, query))

    normal = torch.tensor([0.0, 0.0, 1.0], device=device)
    torch.testing.assert_close(grad_query, normal.expand(2, 3))
    torch.testing.assert_close(
        grad_points, -weights.sum(dim=0)[:, None] * normal, atol=1e-6, rtol=0.0
    )


def test_sdf_hit_points_carry_no_gradient(device):
    """Only the distance is differentiable, as the docstring says."""
    mesh = _box_mesh().to(device)
    points = mesh.points.clone().requires_grad_(True)
    query = torch.tensor([[11.0, 0.2, 0.5]], device=device, requires_grad=True)

    _, hit_points, _ = signed_distance_field(
        Mesh(points=points, cells=mesh.cells), query
    )

    assert not hit_points.requires_grad


def _flat_triangle_mesh() -> Mesh:
    """One triangle in the plane z = 0 with normal +z and largest coordinate 10."""
    points = torch.tensor([[8.0, -1.0, 0.0], [10.0, -1.0, 0.0], [9.0, 1.0, 0.0]])
    return Mesh(points=points, cells=torch.tensor([[0, 1, 2]]))


def _box_mesh(scale: float = 1.0) -> Mesh:
    """A closed box, x in (0, 10), y in (-0.5, 0.5), z in (0, 1), times ``scale``."""
    points = torch.tensor(
        [
            [0.0, -0.5, 0.0],
            [10.0, -0.5, 0.0],
            [10.0, 0.5, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 1.0],
            [10.0, -0.5, 1.0],
            [10.0, 0.5, 1.0],
            [0.0, 0.5, 1.0],
        ]
    )
    cells = torch.tensor(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom, -z
            [4, 5, 6],
            [4, 6, 7],  # top, +z
            [0, 1, 5],
            [0, 5, 4],  # -y side
            [3, 7, 6],
            [3, 6, 2],  # +y side
            [0, 4, 7],
            [0, 7, 3],  # -x side
            [1, 2, 6],
            [1, 6, 5],  # +x side
        ]
    )
    return Mesh(points=points * scale, cells=cells)


def test_sdf_normals_far_points_are_the_closest_point_direction(device):
    """Away from the surface the normal is the unit vector from hit to query."""
    mesh = _flat_triangle_mesh().to(device)
    hit = torch.tensor([[9.0, 0.0, 0.0]], device=device).expand(2, 3)
    query = hit + torch.tensor([[0.0, 0.0, 2.0], [3.0, 4.0, 0.0]], device=device)
    faces = torch.zeros(2, dtype=torch.int64, device=device)
    expected = torch.tensor([[0.0, 0.0, 1.0], [0.6, 0.8, 0.0]], device=device)
    torch.testing.assert_close(sdf_normals(mesh, query, hit, faces), expected)


def test_sdf_normals_on_the_surface_are_the_face_normal(device):
    """On the surface the direction is roundoff, so the face normal is used.

    The side comes from the offset along the face normal: a query a few ulps
    off keeps the face normal on either side, and a query resolved as inside
    but still within the on-surface band gets the reversed normal.
    """
    eps = torch.finfo(torch.float32).eps
    mesh = _flat_triangle_mesh().to(device)
    face = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand(4, 3)
    hit = torch.tensor([[9.0, 0.0, 0.0]], device=device).expand(4, 3)
    # The band scales with the largest coordinate of the query and its hit
    # face, here the face's 10.
    offsets = torch.tensor([0.0, 2.0, -2.0, -50.0], device=device) * eps * 10.0
    query = hit.clone()
    query[:, 2] = offsets
    # A tangential offset of the same size must not tilt the normal.
    query[:, 1] = 3.0 * eps * 10.0
    faces = torch.zeros(4, dtype=torch.int64, device=device)
    normals = sdf_normals(mesh, query, hit, faces)
    expected = face.clone()
    expected[3] = -face[3]
    torch.testing.assert_close(normals, expected, rtol=0.0, atol=0.0)


def test_sdf_normals_degenerate_hit_face_keeps_the_raw_direction(device):
    """A degenerate hit face has no normal, so it is never substituted.

    A query that coincides with its hit point there gets a zero vector.
    """
    eps = torch.finfo(torch.float32).eps
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mesh = Mesh(points=points, cells=torch.tensor([[0, 1, 1]])).to(device)
    hit = torch.tensor([[0.5, 0.0, 0.0]], device=device).expand(2, 3)
    query = hit + torch.tensor([[0.0, 0.0, 4.0 * eps], [0.0, 0.0, 0.0]], device=device)
    faces = torch.zeros(2, dtype=torch.int64, device=device)
    normals = sdf_normals(mesh, query, hit, faces)
    expected = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], device=device)
    torch.testing.assert_close(normals, expected, rtol=0.0, atol=0.0)


def test_sdf_normals_match_the_mesh_query(device):
    """With ``signed_distance_field`` outputs, sphere normals are radial.

    The tolerance is the faceting of the 40-ring sphere, seen from 1.5 radii.
    """
    mesh = _uv_sphere_mesh().to(device)
    points = torch.nn.functional.normalize(
        torch.randn(64, 3, generator=torch.Generator().manual_seed(0)), dim=-1
    ).to(device=device, dtype=mesh.points.dtype)
    query = points * 1.5
    _, hit, faces = signed_distance_field(mesh, query)
    normals = sdf_normals(mesh, query, hit, faces)
    torch.testing.assert_close(normals, points, atol=5e-2, rtol=0.0)


def test_sdf_normals_keep_the_leading_shape_and_the_query_dtype(device):
    """Any leading shape gives the flattened result, in the dtype of the queries."""
    mesh = _uv_sphere_mesh().to(device)
    query = torch.randn(2, 3, 16, 3, generator=torch.Generator().manual_seed(0)).to(
        device
    )
    _, hit, faces = signed_distance_field(mesh, query)
    normals = sdf_normals(mesh, query, hit.double(), faces)
    flat = sdf_normals(mesh, query.reshape(-1, 3), hit.reshape(-1, 3), faces.flatten())
    assert normals.dtype == query.dtype
    torch.testing.assert_close(normals, flat.reshape(2, 3, 16, 3), rtol=0.0, atol=0.0)


def test_sdf_normals_are_nan_beyond_max_dist(device):
    """A query the banded search does not reach has no closest point."""
    mesh = _uv_sphere_mesh().to(device)
    query = torch.tensor([[0.0, 0.0, 1.05], [0.0, 0.0, 3.0]], device=device)
    _, hit, faces = signed_distance_field(mesh, query, max_dist=0.5)
    normals = sdf_normals(mesh, query, hit, faces)
    assert torch.isfinite(normals[0]).all()
    assert torch.isnan(normals[1]).all()


@pytest.mark.parametrize("use_sign_winding_number", [False, True])
@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (1e4, 0.0, 0.0), (1e4, 1e4, 1e4)])
def test_sdf_normals_preserve_resolved_sides_after_translation(
    device, use_sign_winding_number, offset
):
    """Resolved interior normals stay inward inside the on-surface band."""
    # At coordinate scale 1e4 the on-surface band is ~0.153 and the side band
    # ~0.0095. Depths 0.1 and 0.01 use the face normal; 0.01 is just past the
    # side band, so raising its 8 eps factor above ~8.2 fails here. Depth 0.2
    # takes the closest-point direction.
    offset = torch.tensor(offset)
    box = _box_mesh()
    mesh = Mesh(points=box.points + offset, cells=box.cells).to(device)
    heights = [0.8, 0.9, 0.99, 1.0, 1.01, 1.1]
    query = (torch.tensor([[5.0, 0.0, z] for z in heights]) + offset).to(device)

    sdf, hit, faces = signed_distance_field(
        mesh, query, use_sign_winding_number=use_sign_winding_number
    )
    normals = sdf_normals(mesh, query, hit, faces)

    expected = torch.tensor(
        [[0.0, 0.0, z] for z in [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]], device=device
    )
    torch.testing.assert_close(normals, expected)
    # The SDF matches the translated float32 geometry.
    torch.testing.assert_close(sdf, query[:, 2] - mesh.points[4, 2])


def test_sdf_normals_band_does_not_depend_on_the_unit_of_length(device):
    """A query resolved off a small body keeps its closest-point direction.

    On a box 0.1 long, a query 1e-5 off the edge between the top and the +y
    side is hundreds of ulps of its coordinates away, so the normal is the
    diagonal between the two faces, not the normal of either.
    """
    mesh = _box_mesh(scale=0.01).to(device)
    step = 1e-5 / math.sqrt(2.0)
    query = torch.tensor([[0.05, 0.005 + step, 0.01 + step]], device=device)
    _, hit, faces = signed_distance_field(mesh, query)
    normals = sdf_normals(mesh, query, hit, faces)
    expected = torch.tensor([[0.0, 1.0, 1.0]], device=device) / math.sqrt(2.0)
    torch.testing.assert_close(normals, expected, atol=1e-2, rtol=0.0)
