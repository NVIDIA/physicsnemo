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

"""The smooth prediction-point direction, the interior task's one direction.

The smooth direction (``_blend_pieces``) blends each connected piece's term within
3 times a point's distance by its share of the largest empty ball around the point
(the ball share), so the direction is continuous across the
medial surfaces between pieces (between two bodies, between a body and the box),
where the exact direction flips. The model's terms are the pieces' interpolated
normals (test_isla_facet_normals); here the blend as such is held with the pieces'
closest-point directions as its terms (the helper ``smooth_boundary_geometry``):
its continuity there, its bitwise agreement with the exact direction where one
piece is near (so near a flat wall, and across one piece's own medial surfaces: the
known limit), its zero normal component at a symmetric tie, its covariance, scale
invariance and invariance to splitting the cells, its gradients, and the pieces,
found the same with the BVH's slabs as without and whatever other points are
measured with a point;
that the interior model always reads the blend, never blends on a boundary of one
piece, and that the surface task never computes it. The ball share's own tests pin
it to an independent numpy float64 implementation of it
(``ball_share_opposed``), fed each piece's distance and term (closest-point
directions, and the interpolated normals) on two to four pieces in two and three
dimensions; its weight at the edge of its support
(3 d) and its smoothness there; the query's own term where one piece is near; its
covariance; and a search that finds every piece within the support. The last tests
hold the model with the output gain, the carried vectors and the anchor distance
awake: continuous across the medial plane, covariant, scale invariant, compiled and
on the fast kernels as eager and on the reference kernels.
"""

import copy

import pytest
import torch

from physicsnemo.experimental.models.isla import _facet_normals as facet
from physicsnemo.experimental.models.isla import _geometry as isla_geometry
from physicsnemo.experimental.models.isla import model as isla_model
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.primitives.surfaces import cube_surface
from test.experimental.models.isla import _facet_reference as reference
from test.experimental.models.isla._geometry_cases import (
    PV,
    WALL,
    _interior_wall,
    _no_slabs,
    ball_share_opposed,
    cap_share,
    exact_boundary_geometry,
    smooth_boundary_geometry,
    surface_pieces,
)
from test.experimental.models.isla._marks import requires_cuda_triton
from test.experimental.models.isla._meshes import (
    live,
    orthogonal,
    outputs,
    same,
    step_grads,
    transform,
    wake_gain_and_carried,
)

D = torch.float64
#: The relative band of the ball share's support: a piece weighs while its distance
#: is below ``(1 + BAND)`` times the point's, 3 d, where an opposed tie enters the
#: empty ball. Written out, not imported, as an independent pin of the support the
#: model derives (``_geometry._BALL_SHARE_BAND``).
BAND = 2.0


def _merge(*meshes) -> Mesh:
    points, cells, offset = [], [], 0
    for m in meshes:
        points.append(m.points)
        cells.append(m.cells + offset)
        offset += m.points.shape[0]
    return Mesh(points=torch.cat(points), cells=torch.cat(cells))


def _two_cubes(levels: int = 1, symmetric: bool = True) -> Mesh:
    """Two unit cubes, outward, whose facing sides lie at ``x = -1/2`` and ``x = 1/2``
    (the medial plane between them is ``x = 0``), in a box of side 6, inward. The
    right cube is the left one's mirror image (``symmetric``), or a cube of side 1.4
    (the case is then not symmetric about the plane). Every cell split ``levels``
    times into four."""
    cube = cube_surface.load()
    c = Mesh(points=cube.points.double(), cells=cube.cells)
    if levels:
        c = c.subdivide(levels=levels, filter="linear")
    left = Mesh(
        points=c.points + torch.tensor([-1.0, 0.0, 0.0], dtype=D), cells=c.cells
    )
    if symmetric:
        ### the mirror image, re-oriented outward
        right = Mesh(
            points=left.points * torch.tensor([-1.0, 1.0, 1.0], dtype=D),
            cells=left.cells[:, [0, 2, 1]],
        )
    else:
        right = Mesh(
            points=c.points * 1.4 + torch.tensor([1.2, 0.0, 0.0], dtype=D),
            cells=c.cells,
        )
    box = Mesh(points=c.points * 6.0, cells=c.cells[:, [0, 2, 1]])
    return _merge(left, right, box)


def _two_squares() -> Mesh:
    """Two unit squares, outward, whose facing sides lie at ``x = -1/2`` and ``x =
    1/2``, in a square of side 4, inward."""
    sq = torch.tensor([[-1.5, -0.5], [-0.5, -0.5], [-0.5, 0.5], [-1.5, 0.5]], dtype=D)
    n = sq.shape[0]
    ring = torch.stack([torch.arange(n), torch.arange(1, n + 1) % n], -1)
    return _merge(
        Mesh(points=sq, cells=ring),
        Mesh(points=sq * torch.tensor([-1.0, 1.0], dtype=D), cells=ring.flip(-1)),
        Mesh(points=sq * 4.0 + torch.tensor([4.0, 0.0], dtype=D), cells=ring.flip(-1)),
    )


def _line(n: int) -> torch.Tensor:
    """``n`` points across the medial plane, off every edge of the facing sides (for
    an even ``n``, none on the plane)."""
    x = torch.linspace(-0.3, 0.3, n, dtype=D)
    return torch.stack([x, torch.full_like(x, 0.2), torch.full_like(x, 0.1)], -1)


def _smooth(q, mesh):
    d, u = exact_boundary_geometry(q, mesh.points, mesh.cells)
    d_s, u_s = smooth_boundary_geometry(q, mesh.points, mesh.cells)
    assert torch.equal(d_s, d)
    return u_s, u


def _max_step(f: torch.Tensor) -> float:
    return float((f[1:] - f[:-1]).reshape(f.shape[0] - 1, -1).norm(dim=-1).max())


def _exact_direction(monkeypatch):
    """Make the model read the exact direction: the reference that the smooth
    direction's model is held against."""

    def exact(q, points, cells, kernel="reference", prepared=None):
        return exact_boundary_geometry(q, points, cells, kernel=kernel)

    monkeypatch.setattr(isla_model, "interpolated_normal_geometry", exact)


def test_the_smooth_direction_is_continuous_across_the_medial_plane():
    """Along a line across the plane between the two cubes, the exact direction jumps
    by 2 (its step does not shrink as the line is sampled twice as densely), while
    the smooth direction's largest step is a smooth function's: small, and halved by
    halving the spacing."""
    mesh = _two_cubes(symmetric=False)
    steps = {}
    for n in (240, 480):
        u_s, u = _smooth(_line(n), mesh)
        steps[n] = _max_step(u_s), _max_step(u)
    (s1, e1), (s2, e2) = steps[240], steps[480]
    assert e1 > 1.9 and e2 > 0.9 * e1
    assert s1 < 0.1 and s2 < 0.6 * s1


def test_the_model_is_continuous_across_the_medial_plane(monkeypatch):
    """At random initialization, with the exact read (theta 0, so the read adds no
    step of its own), the scalar and vector outputs along the line are continuous with
    the smooth direction (their largest step halves with the spacing) and jump with
    the exact one (the vector's largest step does not shrink)."""
    mesh = _two_cubes(symmetric=False)
    drv = {"g": torch.tensor([1.0, 0.2, 0.1], dtype=D)}
    ratios = {}
    for smooth in (True, False):
        if not smooth:
            _exact_direction(monkeypatch)
        m = live(_interior_wall(tree_read_theta=0.0))
        steps = []
        for n in (240, 480):
            with torch.no_grad():
                out = outputs(
                    m(
                        boundary_meshes={"wall": mesh},
                        prediction_points=_line(n),
                        global_data=drv,
                    )
                )
            steps.append({k: _max_step(v) for k, v in out.items()})
        ratios[smooth] = {k: steps[1][k] / steps[0][k] for k in steps[0]}
    assert ratios[True]["p"] < 0.6 and ratios[True]["v"] < 0.6, ratios
    assert ratios[False]["v"] > 0.9 and ratios[False]["p"] > 0.9, ratios


def test_the_smooth_direction_is_the_exact_one_near_a_single_piece():
    """Points near a cube's sides, edges and corners, every other piece beyond the
    band: bitwise the exact direction, whatever the cells around the closest point."""
    mesh = _two_cubes()
    g = torch.Generator().manual_seed(0)
    q = (torch.rand(400, 3, dtype=D, generator=g) - 0.5) * 1.3
    q = q + torch.tensor([-1.0, 0.0, 0.0], dtype=D)
    d, _ = exact_boundary_geometry(q, mesh.points, mesh.cells)
    q = q[(d > 0) & (d < 0.12)]
    assert q.shape[0] > 50
    u_s, u = _smooth(q, mesh)
    assert torch.equal(u_s, u)


def test_a_piece_beyond_the_band_is_not_searched(monkeypatch):
    """Points near a cube, inside the box's bounding box but far from its walls: the
    seed traversal looks for the box only within the band, where it has no cell, so
    no (query, piece) pair is made and no masked search runs (not even for the
    box's nearest cells), and the direction is the exact one, bitwise."""
    mesh = _two_cubes()
    g = torch.Generator().manual_seed(1)
    q = (torch.rand(400, 3, dtype=D, generator=g) - 0.5) * 1.3
    q = q + torch.tensor([-1.0, 0.0, 0.0], dtype=D)
    d, _ = exact_boundary_geometry(q, mesh.points, mesh.cells)
    q = q[(d > 0) & (d < 0.12)]
    masked = []
    ball = isla_geometry._ball_candidates

    def counted(query, *args, piece=None, **kwargs):
        li, pk = ball(query, *args, piece=piece, **kwargs)
        if piece is not None:
            masked.append((query.shape[0], li.numel()))
        return li, pk

    monkeypatch.setattr(isla_geometry, "_ball_candidates", counted)
    u_s, u = _smooth(q, mesh)
    assert torch.equal(u_s, u)
    assert masked == [] and q.shape[0] > 50, masked


def test_a_piece_beyond_the_band_is_not_searched_in_two_dimensions(monkeypatch):
    """Points near a square, inside the enclosing square's bounding box but far from
    its walls and from the other square: the global brute force gives each piece's
    least distance, which puts no other piece within the band, so no (query, piece)
    pair is made and no per-piece brute force runs (a box test would take the
    enclosing square for every point), and the direction is the exact one, bitwise."""
    mesh = _two_squares()
    g = torch.Generator().manual_seed(1)
    q = (torch.rand(400, 2, dtype=D, generator=g) - 0.5) * 1.3
    q = q + torch.tensor([-1.0, 0.0], dtype=D)
    d, _ = exact_boundary_geometry(q, mesh.points, mesh.cells)
    q = q[(d > 0) & (d < 0.12)]
    _, u = exact_boundary_geometry(q, mesh.points, mesh.cells)
    per_piece = []
    brute = isla_geometry._segment_candidates

    def counted(query, points, cells, margin, ends=None):
        if ends is None:
            per_piece.append(query.shape[0])
        return brute(query, points, cells, margin, ends)

    monkeypatch.setattr(isla_geometry, "_segment_candidates", counted)
    _, u_s = smooth_boundary_geometry(q, mesh.points, mesh.cells)
    assert torch.equal(u_s, u)
    assert per_piece == [] and q.shape[0] > 50, per_piece


def _plates_at_the_band_s_edge(n: int = 3000):
    """Two parallel square plates (two pieces) 2.5e-3 apart, turned off the axes, and
    ``n`` points between them where the far plate is at ``(1 + BAND)`` times the near
    one's distance, to a relative 1e-4: the band's edge (the support's, 3 d), where
    the float32 seed traversal's rounding decides whether the far plate is found."""
    g = torch.Generator().manual_seed(0)
    t = torch.linspace(-1.0, 1.0, 33, dtype=D)
    x, y = torch.meshgrid(t, t, indexing="ij")
    i = torch.arange(32)
    a = (i[:, None] * 33 + i[None, :]).reshape(-1)
    cells = torch.cat(
        [torch.stack([a, a + 33, a + 1], -1), torch.stack([a + 1, a + 33, a + 34], -1)]
    )
    gap = 2.5e-3
    plates = [
        Mesh(
            points=torch.stack(
                [x.reshape(-1), y.reshape(-1), torch.full((x.numel(),), z, dtype=D)], -1
            ),
            cells=c,
        )
        for z, c in ((0.0, cells), (gap, cells[:, [0, 2, 1]]))
    ]
    mesh = _merge(*plates)
    h = gap / (2 + BAND) * (1 + 1e-4 * (2 * torch.rand(n, dtype=D, generator=g) - 1))
    q = torch.cat(
        [(2 * torch.rand(n, 2, dtype=D, generator=g) - 1) * 0.9, h[:, None]], -1
    )
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=D, generator=g))[0]
    return Mesh(points=mesh.points @ rot.T, cells=mesh.cells), q @ rot.T


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_pieces_found_do_not_depend_on_the_slabs(monkeypatch, dtype):
    """The search builds the BVH's slabs (``_node_slabs``). At the band's edge a
    slab's float32 rounding would decide whether a piece is found, so the seed
    traversal's exact run pads each node's distance by the float32 error bound: with
    the slabs and with slabs that hold every point (``_no_slabs``) the distance and
    the direction are the same, bitwise."""
    mesh, q = _plates_at_the_band_s_edge()
    q, points = q.to(dtype), mesh.points.to(dtype)
    out = {"on": smooth_boundary_geometry(q, points, mesh.cells)}
    monkeypatch.setattr(
        isla_geometry,
        "_node_slabs",
        lambda s, p, tree: _no_slabs(tree, s),
    )
    out["off"] = smooth_boundary_geometry(q, points, mesh.cells)
    assert torch.equal(out["on"][0], out["off"][0])
    assert torch.equal(out["on"][1], out["off"][1])


def test_a_point_s_smooth_geometry_does_not_depend_on_the_others_measured_with_it():
    """Every point's distance and direction are the same, bitwise, measured all at
    once or in halves, thirds and sevenths, each part on its own or on the surface's
    side prepared once for them all (``prepared_surface``): a prediction at a point
    depends on that point and the boundary alone."""
    mesh, q = _plates_at_the_band_s_edge()
    q, points = q.float(), mesh.points.float()
    d, u = smooth_boundary_geometry(q, points, mesh.cells)
    prepared = facet.prepared_surface(points, mesh.cells, q.dtype)
    for k in (2, 3, 7):
        for kw in ({}, {"prepared": prepared}):
            parts = [
                smooth_boundary_geometry(c, points, mesh.cells, **kw)
                for c in q.chunk(k)
            ]
            assert torch.equal(torch.cat([p[0] for p in parts]), d), k
            assert torch.equal(torch.cat([p[1] for p in parts]), u), k


def test_the_smooth_direction_is_continuous_across_the_body_to_wall_sheet():
    """A line from a cube toward the box, across the sheet where the two are equally
    far: the exact direction jumps by 2, the smooth one is continuous."""
    mesh = _two_cubes(symmetric=False)
    steps = []
    for n in (240, 480):
        x = torch.linspace(-2.5, -2.0, n, dtype=D)  # the sheet: x = -2.25
        q = torch.stack([x, torch.full_like(x, 0.1), torch.full_like(x, 0.2)], -1)
        u_s, u = _smooth(q, mesh)
        steps.append((_max_step(u_s), _max_step(u)))
    (s1, e1), (s2, e2) = steps
    assert e1 > 1.9 and e2 > 0.9 * e1
    assert s1 < 0.1 and s2 < 0.6 * s1


def test_medial_surfaces_within_one_piece_keep_the_exact_flip():
    """The known limit: across the bisector of one of the box's corners (one piece,
    no other piece within the support) the direction is the exact one, which flips."""
    mesh = _two_cubes()
    t = torch.linspace(-0.1, 0.1, 40, dtype=D)
    q = torch.stack([2.7 + t, 2.7 - t, torch.zeros_like(t)], -1)
    u_s, u = _smooth(q, mesh)
    assert torch.equal(u_s, u)
    assert _max_step(u_s) > 1.0


def _piece_by_piece(q, mesh):
    """The blend by its definition: the independent reference
    (:func:`ball_share_opposed`) fed each piece's exact geometry on its own cells."""
    dist, dirs = _per_piece(q, mesh)
    return torch.from_numpy(ball_share_opposed(dist.numpy(), dirs.numpy()))


@pytest.mark.parametrize("dim", [2, 3])
def test_the_smooth_direction_is_the_blend_of_each_pieces_own_geometry(dim):
    """The nearest piece from the search of the whole surface, the others from
    searches masked to each piece on the same tree: the blend of each piece's exact
    geometry searched on its own cells, to rounding, at random points in the box and
    on the mirror plane between two mirror images."""
    g = torch.Generator().manual_seed(4)
    if dim == 3:
        mesh = _two_cubes()
        x = (torch.rand(3000, 3, dtype=D, generator=g) - 0.5) * 5.8
        q = torch.cat([x, _line(41)])
    else:
        mesh = _two_squares()
        x = (torch.rand(3000, 2, dtype=D, generator=g) - 0.5) * 3.9
        plane = torch.linspace(-1.0, 1.0, 41, dtype=D)
        q = torch.cat([x, torch.stack([torch.zeros_like(plane), plane], -1)])
    u_s, _ = _smooth(q, mesh)
    torch.testing.assert_close(u_s, _piece_by_piece(q, mesh), atol=1e-12, rtol=0.0)


def test_more_pieces_than_mask_bits_blend_each_piece_s_own_geometry():
    """70 small cubes on a grid: more pieces than the 64 bits of the traversals'
    piece masks, which then stand for several pieces each. Still the blend of each
    piece's exact geometry searched on its own cells, to rounding."""
    c = cube_surface.load()
    c = Mesh(points=c.points.double() * 0.4, cells=c.cells)
    grid = [(i, j, k) for i in range(5) for j in range(7) for k in range(2)]
    mesh = _merge(
        *(Mesh(points=c.points + torch.tensor(t, dtype=D), cells=c.cells) for t in grid)
    )
    assert int(surface_pieces(mesh.points, mesh.cells).max()) + 1 == 70
    g = torch.Generator().manual_seed(5)
    q = torch.rand(1500, 3, dtype=D, generator=g) * torch.tensor(
        [4.0, 6.0, 1.0], dtype=D
    )
    u_s, u = _smooth(q, mesh)
    assert int((u_s != u).any(-1).sum()) > 300
    torch.testing.assert_close(u_s, _piece_by_piece(q, mesh), atol=1e-12, rtol=0.0)


def test_the_pieces_are_welded_components_not_conditions():
    """Two cubes in a box are three pieces; a cube stored as two meshes of its own
    (two conditions with their own copies of the shared vertices) is one."""
    mesh = _two_cubes()
    assert int(surface_pieces(mesh.points, mesh.cells).max()) == 2
    c = cube_surface.load()
    halves = _merge(
        Mesh(points=c.points.double(), cells=c.cells[:6]),
        Mesh(points=c.points.double(), cells=c.cells[6:]),
    )
    assert int(surface_pieces(halves.points, halves.cells).max()) == 0


def test_the_normal_component_vanishes_at_a_symmetric_tie():
    """On the mirror plane of two mirror-image cubes the component of the direction
    normal to it is zero (to rounding), and its length below one; off the plane it is
    odd in the distance from it."""
    mesh = _two_cubes()
    g = torch.Generator().manual_seed(1)
    yz = (torch.rand(20, 2, dtype=D, generator=g) - 0.5) * 1.6
    q = torch.cat([torch.zeros(20, 1, dtype=D), yz], -1)
    u_s, _ = _smooth(q, mesh)
    assert float(u_s[:, 0].abs().max()) < 1e-14
    assert float(u_s.norm(dim=-1).max()) < 1.0
    off = q + torch.tensor([0.05, 0.0, 0.0], dtype=D)
    a, _ = _smooth(off, mesh)
    b, _ = _smooth(off * torch.tensor([-1.0, 1.0, 1.0], dtype=D), mesh)
    torch.testing.assert_close(
        b, a * torch.tensor([-1.0, 1.0, 1.0], dtype=D), atol=1e-14, rtol=0.0
    )


def test_the_smooth_direction_is_covariant_and_scale_invariant():
    """Under a rotation or a reflection with a translation, and a uniform scaling, of
    the points and the surface together, the direction rotates and is unscaled."""
    mesh = _two_cubes(symmetric=False)
    g = torch.Generator().manual_seed(2)
    q = (torch.rand(300, 3, dtype=D, generator=g) - 0.5) * 5.0
    base, _ = _smooth(q, mesh)
    t, k = torch.tensor([2.0, -5.0, 1.0], dtype=D), 2.5
    for improper in (False, True):
        R = orthogonal(3, 4, improper)
        posed = Mesh(points=k * mesh.points @ R.T + t, cells=mesh.cells)
        out, _ = _smooth(k * q @ R.T + t, posed)
        torch.testing.assert_close(out, base @ R.T, atol=1e-12, rtol=0.0)


def test_splitting_every_cell_leaves_the_direction():
    """Every cell split into four, then into sixteen: the pieces' exact distances and
    directions are those of the same surface, so the direction moves by rounding."""
    g = torch.Generator().manual_seed(3)
    q = (torch.rand(200, 3, dtype=D, generator=g) - 0.5) * torch.tensor(
        [1.0, 2.0, 2.0], dtype=D
    )
    u = [_smooth(q, _two_cubes(levels, symmetric=False))[0] for levels in (0, 1, 2)]
    torch.testing.assert_close(u[1], u[0], atol=1e-12, rtol=0.0)
    torch.testing.assert_close(u[2], u[0], atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("dim", [2, 3])
def test_the_smooth_direction_has_finite_gradients(dim):
    """Gradients in the queries and the vertices are finite, at points in the gap,
    on the medial plane, near edges and in the far field; a gradcheck in the queries
    off the plane."""
    if dim == 3:
        mesh = _two_cubes()
        q = torch.cat(
            [
                _line(9),
                torch.tensor(
                    [[0.0, 0.6, 0.6], [-0.4, 0.55, 0.0], [2.0, 2.0, 2.0]], dtype=D
                ),
            ]
        )
    else:
        mesh = _two_squares()
        x = torch.linspace(-0.3, 0.3, 9, dtype=D)
        q = torch.cat(
            [
                torch.stack([x, torch.full_like(x, 0.2)], -1),
                torch.tensor([[0.0, 0.6], [1.5, 1.5]], dtype=D),
            ]
        )
    q = q.clone().requires_grad_(True)
    pts = mesh.points.clone().requires_grad_(True)
    _, u_s = smooth_boundary_geometry(q, pts, mesh.cells)
    (
        u_s
        * torch.randn(u_s.shape, dtype=D, generator=torch.Generator().manual_seed(0))
    ).sum().backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(pts.grad).all()
    assert q.grad.abs().sum() > 0 and pts.grad.abs().sum() > 0

    def f(x):
        return smooth_boundary_geometry(x, mesh.points, mesh.cells)[1]

    gap = q.detach()[[1, 2, 6, 7]].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(f, (gap,), eps=1e-7, atol=1e-6)


# ------------------------------------------------------------- the ball share
def _per_piece(q, mesh, terms="closest"):
    """Each piece's exact unsigned distance ``(N, K)`` and term ``(N, K, d)``,
    searched on its own cells: its closest-point direction, or with
    ``terms="facet"`` its interpolated normal (the model's term)."""
    piece = surface_pieces(mesh.points, mesh.cells)
    geometry = {
        "closest": exact_boundary_geometry,
        "facet": facet.interpolated_normal_geometry,
    }[terms]
    dist, dirs = [], []
    for k in range(int(piece.max()) + 1):
        verts, local = torch.unique(mesh.cells[piece == k], return_inverse=True)
        d_k, u_k = geometry(q, mesh.points[verts], local)
        dist.append(d_k.abs())
        dirs.append(u_k)
    return torch.stack(dist, 1), torch.stack(dirs, 1)


def _plates(gap: float, dim: int) -> Mesh:
    """Two parallel plates (two pieces) facing each other across the last axis, at 0
    and ``gap``: squares of side 2 split into 8 by 8 squares in three dimensions,
    segments of length 2 in two."""
    if dim == 2:
        x = torch.tensor([-1.0, 1.0], dtype=D)
        return Mesh(
            points=torch.cat(
                [torch.stack([x, torch.full_like(x, z)], -1) for z in (0.0, gap)]
            ),
            cells=torch.tensor([[0, 1], [3, 2]]),
        )
    t = torch.linspace(-1.0, 1.0, 9, dtype=D)
    x, y = torch.meshgrid(t, t, indexing="ij")
    i = torch.arange(8)
    a = (i[:, None] * 9 + i[None, :]).reshape(-1)
    cells = torch.cat(
        [torch.stack([a, a + 9, a + 1], -1), torch.stack([a + 1, a + 9, a + 10], -1)]
    )
    plate = [x.reshape(-1), y.reshape(-1)]
    return _merge(
        *(
            Mesh(
                points=torch.stack([*plate, torch.full((81,), z, dtype=D)], -1), cells=c
            )
            for z, c in ((0.0, cells), (gap, cells[:, [0, 2, 1]]))
        )
    )


def _body(dim: int, center, side: float, inward: bool = False) -> Mesh:
    """A cube (three dimensions) or a square (two) of side ``side`` at ``center``,
    outward, or ``inward`` (a box)."""
    c = torch.tensor(center, dtype=D)
    if dim == 3:
        cube = cube_surface.load()
        cells = cube.cells[:, [0, 2, 1]] if inward else cube.cells
        return Mesh(points=cube.points.double() * side + c, cells=cells)
    sq = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=D)
    ring = torch.stack([torch.arange(4), (torch.arange(4) + 1) % 4], -1)
    return Mesh(points=sq * side / 2 + c, cells=ring.flip(-1) if inward else ring)


#: The ball share's fixtures (:func:`_ball_case`) and their numbers of pieces.
BALL_CASES = {
    "two_plates": 2,
    "two_bodies_in_a_box": 3,
    "three_bodies_in_a_box": 4,
    "thin_gap": 2,
    "curved_bodies_in_a_box": 3,
}


def _ball_case(name: str, dim: int, n: int = 1500):
    """A fixture of :data:`BALL_CASES` and random points around its pieces: two
    plates 0.5 apart; two unequal bodies in a box (``_two_cubes``, ``_two_squares``);
    three unequal bodies in a box; a body 0.05 above its box's floor; two curved
    bodies in a curved box (``test_isla_facet_normals._pieces``, whose interpolated
    normals are not their closest-point directions)."""
    g = torch.Generator().manual_seed(7)

    def uniform(lo, hi):
        lo, hi = torch.tensor(lo, dtype=D), torch.tensor(hi, dtype=D)
        return lo + (hi - lo) * torch.rand(n, dim, dtype=D, generator=g)

    rest = dim - 2
    if name == "two_plates":
        mesh = _plates(0.5, dim)
        q = uniform([-0.8] * (dim - 1) + [0.0], [0.8] * (dim - 1) + [0.5])
    elif name == "two_bodies_in_a_box":
        mesh = _two_cubes(symmetric=False) if dim == 3 else _two_squares()
        half = 2.9 if dim == 3 else 1.95
        q = uniform([-half] * dim, [half] * dim)
    elif name == "three_bodies_in_a_box":
        mesh = _merge(
            _body(dim, [0.0, 0.9] + [0.05] * rest, 0.8),
            _body(dim, [-0.8, -0.5] + [0.1] * rest, 0.6),
            _body(dim, [0.85, -0.45] + [-0.1] * rest, 0.7),
            _body(dim, [0.3, 0.1] + [0.0] * rest, 6.0, inward=True),
        )
        q = torch.cat(
            [uniform([-1.6] * dim, [1.6] * dim), uniform([-2.6] * dim, [3.2] * dim)]
        )
    elif name == "thin_gap":
        mesh = _merge(
            _body(dim, [0.0, -2.45] + [0.0] * rest, 1.0),
            _body(dim, [0.0] * dim, 6.0, inward=True),
        )
        q = uniform([-0.9, -3.0] + [-0.9] * rest, [0.9, -2.0] + [0.9] * rest)
    else:
        from test.experimental.models.isla.test_isla_facet_normals import _pieces_case

        mesh, q = _pieces_case(dim, n=n)
    assert int(surface_pieces(mesh.points, mesh.cells).max()) + 1 == BALL_CASES[name]
    return mesh, q


@pytest.mark.parametrize("terms", ["closest", "facet"])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("case", list(BALL_CASES))
def test_the_ball_share_is_the_reference_s(case, dim, terms):
    """The smooth direction is the independent reference (:func:`ball_share_opposed`)
    fed with each piece's exact distance and term searched on its own cells, to
    float64 rounding, on two, three and four pieces (and on 70 pieces, in
    ``test_more_pieces_than_mask_bits_blend_each_piece_s_own_geometry``): with the
    closest-point directions as the terms (the blend as such), and with the
    interpolated normals (the model's direction). The blend moves a share of the
    points off the nearest piece's term."""
    mesh, q = _ball_case(case, dim)
    if terms == "closest":
        u_s, _ = _smooth(q, mesh)
    else:
        u_s = facet.interpolated_normal_geometry(q, mesh.points, mesh.cells)[1]
    dist, dirs = _per_piece(q, mesh, terms)
    ref = torch.from_numpy(ball_share_opposed(dist.numpy(), dirs.numpy()))
    own = dirs[torch.arange(q.shape[0]), dist.argmin(1)]
    assert int(((ref - own).norm(dim=-1) > 1e-9).sum()) > q.shape[0] // 20
    torch.testing.assert_close(u_s, ref, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("dim", [2, 3])
def test_the_ball_share_s_weight_at_the_edge_of_its_support(dim):
    """Between two plates a gap ``g`` apart, at height ``h`` above one, the other is at
    ``g - h``, the edge of the support (3 d) at ``h = g / 4``. Just inside the edge
    (by a relative 1e-4 to 1e-2 in h) the far plate weighs the reference's weight,
    read back from the direction's normal component ``u_n = (1 - w) / (1 + w)``, to a
    relative 1e-6; just outside it weighs nothing: the exact direction, bitwise."""
    gap = 0.5
    mesh = _plates(gap, dim)
    eps = torch.tensor([1e-4, 1e-3, 1e-2], dtype=D)
    h = gap / 4 * torch.cat([1 + eps, 1 - eps])
    g = torch.Generator().manual_seed(9)
    lateral = (torch.rand(6, dim - 1, dtype=D, generator=g) - 0.5) * 0.8
    q = torch.cat([lateral.repeat(h.shape[0], 1), h.repeat_interleave(6)[:, None]], -1)
    u_s, u = _smooth(q, mesh)
    inside = q[:, -1] > gap / 4
    assert torch.equal(u_s[~inside], u[~inside])
    d = q[inside, -1]
    t = ((gap - d) - d) / (2 * d)
    w_ref = torch.from_numpy(cap_share(t.numpy(), dim) / cap_share(-t.numpy(), dim))
    u_n = u_s[inside, -1]
    w = (1 - u_n) / (1 + u_n)
    assert float(w.min()) > 0
    torch.testing.assert_close(w, w_ref, atol=0.0, rtol=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_the_ball_share_is_the_query_s_own_term_where_one_piece_is_near(dim):
    """On a surface of one piece (a body, inside and outside it), and on two bodies in
    a box wherever every other piece is beyond the support (3 d, by each piece's own
    exact distance, with a relative margin of 1e-3 for the float32 traversal), the
    direction is the query's own term, bitwise: the exact direction for the blend as
    such, the unblended interpolated normal (the frozen reference's) for the model's;
    where another piece is within it, in another direction, not."""
    g = torch.Generator().manual_seed(8)
    one = _body(dim, [0.1] * dim, 1.5)
    q = (torch.rand(400, dim, dtype=D, generator=g) - 0.5) * 4.0
    u_s, u = _smooth(q, one)
    assert torch.equal(u_s, u)
    n = facet.interpolated_normal_geometry(q, one.points, one.cells)[1]
    assert torch.equal(
        n, reference.interpolated_normal_geometry(q, one.points, one.cells)[1]
    )
    mesh, q = _ball_case("two_bodies_in_a_box", dim, n=3000)
    dist, dirs = _per_piece(q, mesh)
    d = dist.min(1, keepdim=True).values
    alone = ((dist == d) | (dist > 3 * d * (1 + 1e-3))).all(1)
    u_s, u = _smooth(q, mesh)
    ### (another piece within the support, in another direction)
    other = (dirs != u[:, None]).any(-1)
    near = ((dist != d) & other & (dist < 3 * d * (1 - 1e-3))).any(1)
    assert int(alone.sum()) > 300 and int(near.sum()) > 300
    assert torch.equal(u_s[alone], u[alone])
    assert bool((u_s[near] != u[near]).any(-1).all())
    n = facet.interpolated_normal_geometry(q, mesh.points, mesh.cells)[1]
    n0 = reference.interpolated_normal_geometry(q, mesh.points, mesh.cells)[1]
    assert torch.equal(n[alone], n0[alone])
    assert bool((n[near] != n0[near]).any(-1).all())


def _kink_ratio(f, a, b, n):
    """The largest second difference of ``f`` over the spacing, at ``n`` points on
    ``[a, b]`` against ``2 n - 1``: about 1 at a kink, 2 where ``f`` is
    :math:`C^{1,1}`."""
    dd = []
    for m in (n, 2 * n - 1):
        x = torch.linspace(a, b, m, dtype=D)
        v = f(x)
        dd.append(
            float((v[2:] - 2 * v[1:-1] + v[:-2]).norm(dim=-1).max())
            / float(x[1] - x[0])
        )
    return dd[0] / dd[1]


@pytest.mark.parametrize("dim", [2, 3])
def test_the_ball_share_is_smooth_at_the_edge_of_its_support(dim):
    """Along the normal between two plates, across the support's edge (a grid point):
    the ratio of the largest second differences at h and h / 2 is 2 in three
    dimensions (:math:`C^{1,1}`) and :math:`\\sqrt 2` in two (:math:`C^{1,1/2}`),
    where a kink, as :math:`|h - h_e|` has, reads 1."""
    gap = 0.5
    mesh = _plates(gap, dim)
    lateral = torch.full((dim - 1,), 0.13, dtype=D)

    def f(h):
        q = torch.cat([lateral.expand(h.shape[0], dim - 1), h[:, None]], -1)
        return _smooth(q, mesh)[0]

    edge = gap / (2 + BAND)
    window = (edge - gap / 32, edge + gap / 32, 201)
    kink = _kink_ratio(lambda h: (h - edge).abs()[:, None], *window)
    ratio = _kink_ratio(f, *window)
    assert abs(kink - 1) < 0.05, kink
    lo, hi = (1.9, 2.1) if dim == 3 else (1.35, 1.5)
    assert lo < ratio < hi, ratio


@pytest.mark.parametrize("dim", [2, 3])
def test_the_ball_share_is_covariant_and_scale_invariant(dim):
    """Three bodies in a box (four pieces) under a rotation or a reflection with a
    translation and a uniform scaling of the points and the surface together: the
    ball share rotates and is unscaled, to float64 rounding, as the blend as such and
    with the interpolated normals."""
    mesh, q = _ball_case("three_bodies_in_a_box", dim, n=400)
    base, _ = _smooth(q, mesh)
    n_base = facet.interpolated_normal_geometry(q, mesh.points, mesh.cells)[1]
    t, k = torch.tensor([2.0, -5.0, 1.0][:dim], dtype=D), 2.5
    for improper in (False, True):
        R = orthogonal(dim, 4, improper)
        posed = transform(mesh, R, t, scale=k)
        x = k * q @ R.T + t
        out, _ = _smooth(x, posed)
        torch.testing.assert_close(out, base @ R.T, atol=1e-12, rtol=0.0)
        n = facet.interpolated_normal_geometry(x, posed.points, posed.cells)[1]
        torch.testing.assert_close(n, n_base @ R.T, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("case", list(BALL_CASES))
def test_the_ball_share_s_search_finds_every_piece_within_its_support(case, dim):
    """The (query, piece) pairs the search makes for the ball share hold every piece
    within 3 d of a point that has two or more (by each piece's own exact distance,
    against a brute force per piece; a relative 1e-4 inside, past the float32
    traversal's rounding), and none beyond 3 d by more than that."""
    mesh, q = _ball_case(case, dim)
    _, (_, pq, pp, _), _, _, _ = isla_geometry._closest_features(
        q, mesh.points, mesh.cells, "reference"
    )
    dist, _ = _per_piece(q, mesh)
    d = dist.min(1, keepdim=True).values
    found = torch.zeros_like(dist, dtype=torch.bool)
    found[pq, pp] = True
    within = dist < 3 * d * (1 - 1e-4)
    need = within & (within.sum(1, keepdim=True) > 1)
    assert int(need.sum()) > q.shape[0] // 20
    assert bool((found | ~need).all())
    assert bool((~found | (dist < 3 * d * (1 + 1e-4))).all())


def test_the_interior_model_always_blends(monkeypatch):
    """The interior model reads the blend: on the two cubes, whose flat pieces meet at
    90 degrees (where the interpolated normals are the closest-point directions), the
    blend of the closest-point directions to rounding, which differs from the exact
    direction near the medial plane and changes the outputs there against the exact
    direction's model."""
    mesh = _two_cubes(symmetric=False)
    kw = dict(
        boundary_meshes={"wall": mesh},
        prediction_points=_line(21),
        global_data={"g": torch.tensor([1.0, 0.2, 0.1], dtype=D)},
    )
    calls = []

    def spy(q, points, cells, kernel="reference", prepared=None):
        out = facet.interpolated_normal_geometry(
            q, points, cells, kernel=kernel, prepared=prepared
        )
        calls.append(((q, points, cells), out[1]))
        return out

    monkeypatch.setattr(isla_model, "interpolated_normal_geometry", spy)
    with torch.no_grad():
        smooth = outputs(live(_interior_wall())(**kw))
    assert calls
    for args, u in calls:
        _, u_s = smooth_boundary_geometry(*args)
        torch.testing.assert_close(u, u_s, atol=1e-12, rtol=0.0)
        assert not torch.equal(u_s, exact_boundary_geometry(*args)[1])
    _exact_direction(monkeypatch)
    with torch.no_grad():
        exact = outputs(live(_interior_wall())(**kw))
    assert not torch.allclose(smooth["v"], exact["v"])


def test_the_model_on_one_piece_is_the_unblended_direction_s(monkeypatch):
    """On a boundary of one connected piece (a cube, inside and outside it, across
    its own medial surfaces) the interior model never blends: each query reads the
    interpolated normal of its own closest point, so its outputs are those of the
    unblended direction bitwise (one thread)."""
    cube = cube_surface.load()
    mesh = Mesh(points=cube.points.double() * 2.0, cells=cube.cells)
    g = torch.Generator().manual_seed(4)
    q = (torch.rand(80, 3, dtype=D, generator=g) - 0.5) * 4.0
    kw = dict(
        boundary_meshes={"wall": mesh},
        prediction_points=q,
        global_data={"g": torch.tensor([1.0, 0.2, 0.1], dtype=D)},
    )

    def refuse(*args):
        raise AssertionError("one piece was blended")

    monkeypatch.setattr(facet, "_blend_pieces", refuse)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            out = outputs(live(_interior_wall())(**kw))
    finally:
        torch.set_num_threads(threads)
    assert all(torch.isfinite(t).all() for t in out.values())


def test_the_surface_task_never_blends(monkeypatch):
    """The surface task has no prediction points: its forward never computes the
    smooth direction (it reads the cells' own normals)."""

    def refuse(*args, **kwargs):
        raise AssertionError(
            "the surface task measured the prediction points' geometry"
        )

    monkeypatch.setattr(isla_model, "interpolated_normal_geometry", refuse)
    monkeypatch.setattr(facet, "interpolated_normal_geometry", refuse)
    torch.manual_seed(0)
    m = isla_model.ISLA(
        output_schema=PV,
        boundary_schemas=WALL,
        global_schema={"g": {"rank": 1}},
        hidden=32,
        n_layers=2,
        n_slices=8,
    ).double()
    with torch.no_grad():
        out = m(
            boundary_meshes={"wall": _two_cubes(symmetric=False)},
            prediction_boundaries=["wall"],
            global_data={"g": torch.tensor([1.0, 0.2, 0.1], dtype=D)},
        )
    assert torch.isfinite(out.point_data["p"]).all()


# ------------------------------------- with the gain, the carried vectors and the anchor distance awake
#: The two cubes' global direction.
G_DIR = torch.tensor([1.0, 0.2, 0.1], dtype=D)


def _awake(**kw):
    """The float64 interior model with its boundary read live and the gain's and the
    carried vectors' matrices awake."""
    return wake_gain_and_carried(live(_interior_wall(**kw)))


def _forward(m, mesh, q, drv=G_DIR):
    with torch.no_grad():
        return outputs(
            m(
                boundary_meshes={"wall": mesh},
                prediction_points=q,
                global_data={"g": drv},
            )
        )


def test_the_awake_model_is_continuous_across_the_medial_plane(monkeypatch):
    """With the gain, the carried vectors and the anchor distance awake, and the exact
    read: along the line across the plane between the two cubes the scalar and vector
    outputs are continuous (their largest step halves with the spacing) and the vector
    jumps with the exact direction (its largest step does not shrink)."""
    mesh = _two_cubes(symmetric=False)
    ratios = {}
    for smooth in (True, False):
        if not smooth:
            _exact_direction(monkeypatch)
        m = _awake(tree_read_theta=0.0)
        steps = [
            {k: _max_step(v) for k, v in _forward(m, mesh, _line(n)).items()}
            for n in (240, 480)
        ]
        ratios[smooth] = {k: steps[1][k] / steps[0][k] for k in steps[0]}
    assert ratios[True]["p"] < 0.6 and ratios[True]["v"] < 0.6, ratios
    assert ratios[False]["v"] > 0.9, ratios


def test_the_awake_model_is_covariant_and_scale_invariant():
    """With the gain, the carried vectors and the anchor distance awake, under a
    rotation or a reflection with a translation and a scaling of the surface, the points
    and the global direction together, the scalar output is unchanged and the vector
    output rotates (with the exact read), and query_chunks gives forward's outputs over
    its ranges."""
    mesh = _two_cubes(symmetric=False)
    g = torch.Generator().manual_seed(6)
    q = (torch.rand(60, 3, dtype=D, generator=g) - 0.5) * torch.tensor(
        [1.0, 2.0, 2.0], dtype=D
    )
    q = torch.cat([q, _line(20)])
    m = _awake(tree_read_theta=0.0)
    base = _forward(m, mesh, q)
    for improper in (False, True):
        R, t, k = (
            orthogonal(3, 4, improper),
            torch.tensor([2.0, -5.0, 1.0], dtype=D),
            2.5,
        )
        out = _forward(m, transform(mesh, R, t, scale=k), k * q @ R.T + t, G_DIR @ R.T)
        assert torch.allclose(out["p"], base["p"], atol=1e-11, rtol=0.0), improper
        assert torch.allclose(out["v"], base["v"] @ R.T, atol=1e-11, rtol=0.0), improper
    chunks = m.query_chunks(
        boundary_meshes={"wall": mesh}, prediction_points=q, global_data={"g": G_DIR}
    )
    with torch.no_grad():
        parts = [outputs(chunks(a, b)) for a, b in ((0, 33), (33, 80))]
    for k in base:
        torch.testing.assert_close(
            torch.cat([p[k] for p in parts]), base[k], atol=1e-12, rtol=0.0
        )


@pytest.mark.slow  # Inductor compiles two blocks' forwards and their reads
def test_the_awake_model_s_compiled_blocks_match_eager():
    """``compile_blocks`` with the gain, the carried vectors and the anchor distance
    awake: the blocks' forwards and passive reads compile without a graph break, and the
    outputs are the eager model's up to the order of floating-point sums."""
    from torch._dynamo.utils import counters

    mesh = _two_cubes(symmetric=False)
    q = torch.cat([_line(40), _line(7) * 3.0])
    models = [_awake(compile_blocks=c) for c in (False, True)]
    torch._dynamo.reset()
    counters.clear()
    eager, compiled = (_forward(m, mesh, q) for m in models)
    assert not counters["graph_break"], dict(counters["graph_break"])
    assert counters["stats"]["unique_graphs"] > 0
    assert len(models[1]._block_forwards) == len(models[1].blocks)
    assert models[1]._block_reads is not None
    assert same(compiled, eager, atol=1e-10)


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16_autocast"])
def test_the_fast_kernels_match_the_reference_kernels(autocast):
    """On CUDA, with the gain, the carried vectors and the anchor distance awake, the
    model resolves to the fast geometry search, the fused geometry kernel and the fused
    read by default; one training step's outputs and every parameter's gradient are as
    close to the CPU float64 model's as the reference kernels' are (float32, and
    bfloat16 autocast; through the forest; the floors of test_isla_gain_carried_anchor's fast-kernel test)."""
    mesh = _two_cubes(levels=2, symmetric=False)
    g = torch.Generator().manual_seed(9)
    q = torch.cat([_line(60), (torch.rand(140, 3, dtype=D, generator=g) - 0.5) * 5.0])
    m = _awake().float()
    exact = step_grads(copy.deepcopy(m).double(), mesh, G_DIR, q)
    m = m.to("cuda")
    args = (
        mesh.to("cuda").apply(lambda t: t.float() if t.is_floating_point() else t),
        G_DIR.to("cuda").float(),
        q.to("cuda").float(),
    )
    assert m._resolve_geometry_kernel(args[2]) == "fast"
    assert m._resolve_tree_read_kernel(args[2]) == "fused"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        assert m._resolve_geo_kernel(args[2][None]) == "fused"
    fast = step_grads(m, *args, autocast=autocast)
    m.reference_kernels = True
    ref = step_grads(m, *args, autocast=autocast)
    floor = 1e-3 if autocast else 1e-6
    for a, b, e in zip(fast, ref, exact):
        for group in {k.split(".")[0] for k in e}:
            keys = [k for k in e if k.split(".")[0] == group]
            scale = max(float(e[k].abs().max()) for k in keys)
            d_fast = max(float((a[k] - e[k]).abs().max()) for k in keys) / scale
            d_ref = max(float((b[k] - e[k]).abs().max()) for k in keys) / scale
            assert d_fast <= 2 * d_ref + floor, (group, d_fast, d_ref)
