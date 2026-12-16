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

"""ISLA's interpolated-normal prediction-point direction (``_facet_normals``), on one
piece and in the smooth direction's blend over the boundary's pieces.

The direction is pinned, in three dimensions and in two, by its continuity across
the closest point's feature boundaries (pairs of points bisected to 1e-12 apart
across them), its limits (the closest-point direction at 90-degree edges and
corners, the face normal on flat cells), the edge rule's derivative over a sweep of
dihedral angles, its covariance, its derivative in the queries and the vertices,
and its agreement with a plain reference and across devices; the model by its
forward against the blend of the closest-point directions."""

import math
from fractions import Fraction

import pytest
import torch

from physicsnemo.experimental.models.isla import ISLA
from physicsnemo.experimental.models.isla import _facet_normals as facet
from physicsnemo.experimental.models.isla import _geometry as geometry
from physicsnemo.experimental.models.isla import _geometry_fast as geometry_fast
from physicsnemo.experimental.models.isla._geometry import _closest_features
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.primitives.surfaces import sphere_icosahedral, sphere_uv, torus
from test.experimental.models.isla import _facet_reference as reference
from test.experimental.models.isla._geometry_cases import (
    _fan as _hub_fan,
)
from test.experimental.models.isla._geometry_cases import (
    _naca,
    _polygon,
    cap_share,
    exact_boundary_geometry,
    smooth_boundary_geometry,
    surface_pieces,
)
from test.experimental.models.isla._marks import (
    DEVICES,
    requires_cuda,
    requires_cuda_triton,
)
from test.experimental.models.isla._meshes import live, orthogonal, outputs
from test.experimental.models.isla._model_cases import randn

D = torch.float64
AXES = torch.tensor([2.0, 1.0, 0.5], dtype=D)


def _oriented(points, cells, outward):
    """``cells`` with the winding that makes their normals face ``outward(centroid)``."""
    m = Mesh(points=points, cells=cells)
    cells = cells.clone()
    flip = (m.cell_normals * outward(m.cell_centroids)).sum(-1) < 0
    cells[flip, -2:] = cells[flip, -2:].flip(-1)
    return Mesh(points=points, cells=cells)


def _ellipsoid(subdivisions=2):
    """The icosphere stretched to semi-axes (2, 1, 0.5): smooth, with sharper edges
    at its tips."""
    s = sphere_icosahedral.load(subdivisions=subdivisions)
    return _oriented(s.points.to(D) * AXES, s.cells, lambda x: x)


def _dimpled():
    """The stretched icosphere with a dimple pushed into its +z face: concave edges."""
    s = sphere_icosahedral.load(subdivisions=2)
    p = s.points.to(D)
    cells = _oriented(p, s.cells, lambda x: x).cells
    r = 1.0 - 0.5 * torch.exp(-((torch.arccos(p[:, 2].clamp(-1, 1)) / 0.45) ** 2))
    return Mesh(points=p * r[:, None] * AXES, cells=cells)


def _cube(k=4, half=0.5):
    """The cube with every face a k x k grid of squares split into two triangles:
    90-degree edges and corners, flat faces."""
    pts, cells = [], []
    g = torch.linspace(-half, half, k + 1, dtype=D)
    for axis in range(3):
        for sgn in (-1.0, 1.0):
            a, b = [i for i in range(3) if i != axis]
            base = len(pts)
            for i in range(k + 1):
                for j in range(k + 1):
                    p = [0.0, 0.0, 0.0]
                    p[axis], p[a], p[b] = sgn * half, float(g[i]), float(g[j])
                    pts.append(p)
            for i in range(k):
                for j in range(k):
                    v00, v10 = base + i * (k + 1) + j, base + (i + 1) * (k + 1) + j
                    cells += [[v00, v10, v10 + 1], [v00, v10 + 1, v00 + 1]]
    pts, cells = torch.tensor(pts, dtype=D), torch.tensor(cells)
    key, inv = torch.unique((pts * 1e9).round().long(), dim=0, return_inverse=True)
    welded = torch.zeros(key.shape[0], 3, dtype=D).index_copy(0, inv, pts)
    return _oriented(welded, inv[cells], lambda x: x)


def _ellipse(k=48):
    """A polygon of ``k`` vertices on the ellipse of semi-axes (2, 1): convex, smooth."""
    t = torch.arange(k, dtype=D) * 2 * math.pi / k
    return _polygon(torch.stack([2 * t.cos(), t.sin()], -1))


def _wobbly(k=60, seed=0):
    """A polygon of ``k`` vertices at radii 1 + 0.1 N(0, 1): convex and concave
    vertices."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(k, dtype=D) * 2 * math.pi / k
    r = 1 + 0.1 * torch.randn(k, generator=g, dtype=D)
    return _polygon(torch.stack([r * t.cos(), r * t.sin()], -1))


def _square(k=4, half=0.5):
    """The square with ``k`` segments per side: 90-degree corners, straight sides."""
    s = torch.linspace(-half, half, k + 1, dtype=D)[:-1]
    one = torch.full_like(s, half)
    sides = [
        torch.stack([s, -one], -1),
        torch.stack([one, s], -1),
        torch.stack([-s, one], -1),
        torch.stack([-one, -s], -1),
    ]
    return _polygon(torch.cat(sides))


def _airfoil():
    """A NACA 0012 section: smooth, with a sharp trailing edge."""
    return _polygon(_naca(40))


MESHES = {"ellipsoid": _ellipsoid, "cube": _cube, "dimpled": _dimpled}
MESHES_2D = {
    "ellipse": _ellipse,
    "wobbly": _wobbly,
    "square": _square,
    "airfoil": _airfoil,
}


def _shell(mesh, n, seed, dmin=1e-3, dmax=0.3, spread=0.7):
    """Points off the surface on its normal side: a random point of a random cell
    (by area), pushed along its normal tilted at random by a log-uniform length."""
    g = torch.Generator().manual_seed(seed)
    tri = mesh.points[mesh.cells]
    area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=-1)
    f = torch.multinomial(area, n, replacement=True, generator=g)
    s, r2 = (
        torch.rand(n, generator=g, dtype=D).sqrt(),
        torch.rand(n, generator=g, dtype=D),
    )
    y = (torch.stack([1 - s, s * (1 - r2), s * r2], -1)[..., None] * tri[f]).sum(1)
    nf = mesh.cell_normals[f].to(D)
    dirn = nf + spread * torch.randn(n, 3, generator=g, dtype=D)
    dirn = torch.where(
        ((dirn * nf).sum(-1) < 0)[:, None],
        dirn - 2 * (dirn * nf).sum(-1, keepdim=True) * nf,
        dirn,
    )
    length = torch.exp(
        math.log(dmin)
        + (math.log(dmax) - math.log(dmin)) * torch.rand(n, generator=g, dtype=D)
    )
    return y + length[:, None] * torch.nn.functional.normalize(dirn, dim=-1)


def _shell_2d(mesh, n, seed, dmin=1e-3, dmax=0.05, spread=0.7):
    """Points off a polygon on its normal side, as :func:`_shell`."""
    g = torch.Generator().manual_seed(seed)
    seg = mesh.points[mesh.cells]
    length = (seg[:, 1] - seg[:, 0]).norm(dim=-1)
    f = torch.multinomial(length, n, replacement=True, generator=g)
    t = torch.rand(n, generator=g, dtype=D)[:, None]
    y = (1 - t) * seg[f, 0] + t * seg[f, 1]
    nf = mesh.cell_normals[f].to(D)
    dirn = nf + spread * torch.randn(n, 2, generator=g, dtype=D)
    dirn = torch.where(
        ((dirn * nf).sum(-1) < 0)[:, None],
        dirn - 2 * (dirn * nf).sum(-1, keepdim=True) * nf,
        dirn,
    )
    d = torch.exp(
        math.log(dmin)
        + (math.log(dmax) - math.log(dmin)) * torch.rand(n, generator=g, dtype=D)
    )
    return y + d[:, None] * torch.nn.functional.normalize(dirn, dim=-1)


def _searched(x, points, cells, kernel="reference"):
    """``_closest_features``' features of the queries ``x`` and the search's own
    outputs (the canonical cells, their parities and float64 normals, each query's
    closest cell and weights), from the model's call."""
    features, _, searched, _, _ = _closest_features(x, points, cells, kernel)
    return features, searched


def _feature(mesh, x):
    """Each query's closest cell and feature (which of its weights are nonzero), as one
    key; and whether it is tied."""
    features, (_, _, _, idx, w) = _searched(x, mesh.points, mesh.cells)
    bits = torch.tensor([1, 2, 4][: w.shape[1]])
    return idx * 8 + ((w > 0).long() * bits).sum(-1), features[3]


def _direction(mesh, x, device="cpu"):
    """The direction at ``x``; on ``"cuda"`` by the fast kernel, returned to the CPU."""
    if device == "cuda":
        args = (x.cuda(), mesh.points.cuda(), mesh.cells.cuda())
        return facet.interpolated_normal_geometry(*args, kernel="fast")[1].cpu()
    return facet.interpolated_normal_geometry(x, mesh.points, mesh.cells)[1]


def _body(points, cells, scale, shift, outward=True):
    """A closed surface scaled and shifted, its cells wound so their normals face
    away from its centre (``outward``) or toward it."""
    p = points * torch.tensor(scale, dtype=D) + torch.tensor(shift, dtype=D)
    c = torch.tensor(shift, dtype=D)
    sign = 1.0 if outward else -1.0
    return _oriented(p, cells, lambda x: sign * (x - c))


def _pieces(dim):
    """Three pieces: two curved bodies of different shapes, outward, inside a larger
    curved body, inward (as a domain's walls); in three dimensions stretched
    icospheres, in two wobbly polygons in an ellipse."""
    if dim == 3:
        s = sphere_icosahedral.load(subdivisions=2)
        p = s.points.to(D)
        parts = [
            _body(p, s.cells, (0.5, 0.4, 0.3), (-0.7, 0.0, 0.0)),
            _body(p, s.cells, (0.3, 0.4, 0.5), (0.6, 0.1, 0.05)),
            _body(p, s.cells, (2.2, 1.6, 1.4), (0.0, 0.0, 0.0), outward=False),
        ]
    else:
        w = _wobbly(40, seed=1)
        e = _ellipse(64)
        parts = [
            _body(w.points, w.cells, (0.5, 0.4), (-0.7, 0.0)),
            _body(w.points, w.cells, (0.3, 0.45), (0.6, 0.1)),
            _body(e.points, e.cells, (1.1, 1.6), (0.0, 0.0), outward=False),
        ]
    points, cells, offset = [], [], 0
    for m in parts:
        points.append(m.points)
        cells.append(m.cells + offset)
        offset += m.points.shape[0]
    return Mesh(points=torch.cat(points), cells=torch.cat(cells))


def _pieces_case(dim, n=3000, seed=21):
    """:func:`_pieces` and queries in the domain between them (and some inside the
    bodies), many of them near two or more pieces."""
    mesh = _pieces(dim)
    g = torch.Generator().manual_seed(seed)
    half = torch.tensor([1.5, 0.6, 0.5][:dim], dtype=D)
    x = (2 * torch.rand(n, dim, generator=g, dtype=D) - 1) * half
    return mesh, x


def _piece_terms(mesh, x, **kw):
    """Each piece's distance and interpolated normal on its own cells, and its blend
    weight against the whole surface's distance, the ball share by the independent
    reference's cap share: ``(K, Q)``, ``(K, Q, d)``, ``(K, Q)``."""
    d = exact_boundary_geometry(x, mesh.points, mesh.cells)[0].abs()
    piece = surface_pieces(mesh.points, mesh.cells)
    dks, nks, ws = [], [], []
    for k in range(int(piece.max()) + 1):
        verts, local = torch.unique(mesh.cells[piece == k], return_inverse=True)
        d_k, n_k = facet.interpolated_normal_geometry(
            x, mesh.points[verts], local, **kw
        )
        t = ((d_k.abs() - d) / (2 * torch.where(d > 0, d, 1.0))).numpy()
        share = torch.from_numpy(cap_share(t, x.shape[-1]) / cap_share(-t, x.shape[-1]))
        w = torch.where((d > 0) & torch.from_numpy(t < 1), share, 0.0)
        dks.append(d_k)
        nks.append(n_k)
        ws.append(w)
    return torch.stack(dks), torch.stack(nks), torch.stack(ws)


def _near_vertices(mesh, copies=4, seed=6, length=0.05):
    """Points near the vertices, on their normal side (their regions are small)."""
    g = torch.Generator().manual_seed(seed)
    near = mesh.points.repeat(copies, 1)
    tilt = mesh.point_normals.to(D).repeat(copies, 1) + 0.5 * torch.randn(
        near.shape, generator=g, dtype=D
    )
    return near + length * torch.nn.functional.normalize(tilt, dim=-1)


def _bisected(mesh, x, y, rounds=34):
    """The pairs of ``x`` and ``y`` whose closest features differ, bisected toward
    their boundary for ``rounds`` rounds: the two ends, each one's feature key and
    whether it is tied."""
    ka, kb = _feature(mesh, x)[0], _feature(mesh, y)[0]
    sel = (ka != kb).nonzero()[:, 0]
    a, b, key = x[sel], y[sel], ka[sel]
    for _ in range(rounds):
        m = 0.5 * (a + b)
        same = (_feature(mesh, m)[0] == key)[:, None]
        a, b = torch.where(same, m, a), torch.where(same, b, m)
    assert float((a - b).norm(dim=-1).max()) < 1e-11
    return a, b, _feature(mesh, a), _feature(mesh, b)


def _spike_mesh():
    return _spike()[0]


@pytest.mark.slow  # a property check of several seconds
@pytest.mark.parametrize("name", ["ellipsoid", "cube", "dimpled", "spike"])
def test_continuous_across_feature_boundaries(name):
    """Pairs of points 2e-3 apart whose closest feature differs, bisected to 1e-12
    apart: off the ties (which keep the tie's direction), the direction's step there
    is at the bisection's scale, at face/edge and edge/vertex boundaries alike, on
    smooth, concave, sharp and 90-degree surfaces."""
    mesh = dict(MESHES, spike=_spike_mesh)[name]()
    x = torch.cat([_shell(mesh, 6000, seed=7), _near_vertices(mesh)])
    y = x + 2e-3 * torch.nn.functional.normalize(
        torch.randn(x.shape, generator=torch.Generator().manual_seed(8), dtype=D),
        dim=-1,
    )
    a, b, (fa, ta), (fb, tb) = _bisected(mesh, x, y)
    regions = {(int(p), int(q)) for p, q in zip((fa % 8).tolist(), (fb % 8).tolist())}
    step = (_direction(mesh, a) - _direction(mesh, b)).norm(dim=-1)
    off_ties = ~ta & ~tb
    assert int(off_ties.sum()) > 50
    assert float(step[off_ties].max()) < 1e-6, name
    ### the crossings cover face/edge and edge/vertex boundaries
    edge, vertex = {3, 5, 6}, {1, 2, 4}
    assert any(p == 7 and q in edge or q == 7 and p in edge for p, q in regions)
    assert any(
        p in edge and q in vertex or q in edge and p in vertex for p, q in regions
    )


def _tables(mesh):
    """The live tables of a triangle surface."""
    _, (canon, _, n64, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
    return facet._facet_tables(mesh.points.double(), canon, n64)


def _crossings(mesh, seed=7, copies=4):
    """Feature-boundary crossings near the surface and its vertices (as in the
    continuity test): the ends, their keys, and whether neither is tied."""
    x = torch.cat([_shell(mesh, 6000, seed=seed), _near_vertices(mesh, copies)])
    y = x + 2e-3 * torch.nn.functional.normalize(
        torch.randn(
            x.shape, generator=torch.Generator().manual_seed(seed + 1), dtype=D
        ),
        dim=-1,
    )
    a, b, (fa, ta), (fb, tb) = _bisected(mesh, x, y)
    return a, b, fa, fb, ~ta & ~tb


def _bumpy(subdivisions=3, noise=0.1, seed=3):
    """The stretched icosphere with its radii moved by ``noise`` N(0, 1): a rough
    surface of convex, concave and saddle vertices."""
    s = sphere_icosahedral.load(subdivisions=subdivisions)
    p = s.points.to(D)
    cells = _oriented(p, s.cells, lambda x: x).cells
    g = torch.Generator().manual_seed(seed)
    r = 1 + noise * torch.randn(p.shape[0], generator=g, dtype=D)
    return Mesh(points=p * r[:, None] * AXES, cells=cells)


def _cap():
    """The part of a fine stretched icosphere above ``z = 0.1``: a curved open sheet
    whose rim vertices lie on border edges."""
    m = _ellipsoid(3)
    keep = m.points[m.cells].mean(1)[:, 2] > 0.1
    verts, local = torch.unique(m.cells[keep], return_inverse=True)
    return Mesh(points=m.points[verts], cells=local)


def _pinch():
    """Two sharp apexes (:func:`_spike`) welded at their tips, their axes 100 degrees
    apart: a vertex whose cells form two closed cones; and its index."""
    a, apex = _spike()
    p = a.points - a.points[apex]
    t = math.radians(100)
    turn = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(t), -math.sin(t)],
            [0.0, math.sin(t), math.cos(t)],
        ],
        dtype=D,
    )
    n = p.shape[0]
    cells = torch.cat([a.cells, torch.where(a.cells == apex, apex, a.cells + n)])
    return Mesh(points=torch.cat([p, p @ turn.T]), cells=cells), apex


#: Surfaces whose vertices span the classes of cone: convex, saddle and fold vertices
#: (a rough body), vertices on a border (a cap's rim) and a vertex where two cones
#: meet (a pinch).
VERTEX_MESHES = {
    "rough": lambda: _bumpy(3, 0.3, 5),
    "cap": _cap,
    "pinch": lambda: _pinch()[0],
}


def _vertex_of(mesh, x):
    """The vertex whose region holds each query (``-1`` off every vertex region and
    at ties)."""
    features, (canon, _, _, idx, w) = _searched(x, mesh.points, mesh.cells)
    return facet._vertex_of(canon, idx, w, features[3])


def _angle_weighted_sums(mesh):
    """Per vertex the angle-weighted sum of its cells' normals, and the sum of its
    corner angles."""
    angles = facet._corner_angles(mesh.points[mesh.cells])
    n = mesh.cell_normals.to(D)
    flat = mesh.cells.reshape(-1)
    m = torch.zeros_like(mesh.points).index_add_(
        0, flat, (angles[..., None] * n[:, None]).reshape(-1, 3)
    )
    total = torch.zeros_like(mesh.points[:, 0]).index_add_(0, flat, angles.reshape(-1))
    return m, total


def _fold_vertices(mesh):
    """The vertices with a cell normal 90 degrees or more from the angle-weighted sum
    of their cells' normals."""
    m, _ = _angle_weighted_sums(mesh)
    n = mesh.cell_normals.to(D)
    below = ((m[mesh.cells] * n[:, None]).sum(-1) <= 0).reshape(-1)
    return torch.unique(mesh.cells.reshape(-1)[below])


@pytest.mark.slow  # a property check of several seconds
@pytest.mark.parametrize("name", list(VERTEX_MESHES))
def test_continuous_across_vertex_boundaries_at_every_class_of_vertex(name):
    """Pairs of points 2e-3 apart near the surface and 0.02 apart around every vertex
    (on both sides), whose closest feature differs, bisected to 1e-12 apart: off ties, where
    the closest-point direction is continuous (not across a medial surface), the
    direction's step is at the bisection's scale across every boundary of a vertex's
    region, at convex, saddle and fold vertices, at the vertices of a border and at a
    vertex where two cones meet."""
    mesh = VERTEX_MESHES[name]()
    ### the vertices of the class the surface stands for
    if name == "rough":
        special = _fold_vertices(mesh)
    elif name == "cap":
        _, (canon, _, _, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
        special = torch.unique(canon[(~_tables(mesh).manifold).view(-1, 3).any(-1)])
    else:
        special = torch.tensor([_pinch()[1]])
    g = torch.Generator().manual_seed(11)
    centres = torch.cat([mesh.points, mesh.points[special]]).repeat_interleave(
        torch.tensor(
            [10] * mesh.points.shape[0] + [1000 // special.numel()] * special.numel()
        ),
        0,
    )
    around = centres + 0.05 * torch.nn.functional.normalize(
        torch.randn(centres.shape, generator=g, dtype=D), dim=-1
    )
    x = torch.cat([_shell(mesh, 2000, seed=7), _near_vertices(mesh), around])
    step = torch.full((x.shape[0], 1), 2e-3, dtype=D)
    step[-around.shape[0] :] = 0.02
    y = x + step * torch.nn.functional.normalize(
        torch.randn(x.shape, generator=g, dtype=D), dim=-1
    )
    a, b, (fa, ta), (fb, tb) = _bisected(mesh, x, y, 40)
    u_step = (
        exact_boundary_geometry(a, mesh.points, mesh.cells)[1]
        - exact_boundary_geometry(b, mesh.points, mesh.cells)[1]
    ).norm(dim=-1)
    va, vb = _vertex_of(mesh, a), _vertex_of(mesh, b)
    at_vertex = ~ta & ~tb & (u_step < 1e-6) & ((va >= 0) | (vb >= 0))
    step = (_direction(mesh, a) - _direction(mesh, b)).norm(dim=-1)
    assert int(at_vertex.sum()) > 50
    assert float(step[at_vertex].max()) < 1e-6, name
    hit = at_vertex & (torch.isin(va, special) | torch.isin(vb, special))
    assert int(hit.sum()) > 20, name


def test_the_vertex_rule_is_nearly_constant_inside_a_smooth_vertex():
    """Inside a smooth vertex's region the closest-point direction turns at the rate
    sqrt(2) / d, and inside an edge's region at 1 / d; the vertex rule, which
    interpolates the edges' tilts over the cone, and the edge rule, which interpolates
    the cells' tilts along the edge's arc, are close to the vertex's or the edge's
    Phong normal there: their turn rates d |dN/dx| have medians below 0.1 (a rule that
    reproduces only constants keeps about a third of the closest-point turn)."""
    mesh = _ellipsoid(3)
    g = torch.Generator().manual_seed(0)
    v = torch.randint(0, mesh.points.shape[0], (3000,), generator=g)
    tilt = mesh.point_normals.to(D)[v] + 0.15 * torch.randn(
        3000, 3, generator=g, dtype=D
    )
    x0 = mesh.points[v] + 1e-3 * torch.nn.functional.normalize(tilt, dim=-1)
    key, tied = _feature(mesh, x0)
    for region in ([1, 2, 4], [3, 5, 6]):
        x = x0[torch.isin(key % 8, torch.tensor(region)) & ~tied]
        assert x.shape[0] > 200
        q = x.clone().requires_grad_()
        n = _direction(mesh, q)
        jac = torch.stack(
            [
                torch.autograd.grad(n[:, i].sum(), q, retain_graph=True)[0]
                for i in range(3)
            ],
            1,
        )
        assert float((1e-3 * jac.norm(dim=(1, 2))).median()) < 0.1, region


def _flip_edges(cells, flips, seed):
    """``cells`` (a closed, consistently wound triangle surface) with up to ``flips``
    random edges flipped to the other diagonal of their two cells, where that diagonal
    is not an edge already and both ends of the edge keep four cells or more: vertices
    of 4 to 12 cells instead of an icosphere's 5 and 6."""
    cells = cells.clone()
    g = torch.Generator().manual_seed(seed)
    for _ in range(flips):
        f, k = (int(torch.randint(n, (1,), generator=g)) for n in (cells.shape[0], 3))
        a, b, c = (int(cells[f, (k + i) % 3]) for i in range(3))
        f2 = int(((cells == b) & (cells.roll(-1, 1) == a)).any(-1).nonzero()[0, 0])
        d = int(cells[f2][(cells[f2] != a) & (cells[f2] != b)][0])
        valence = torch.bincount(cells.reshape(-1))
        edge = bool(((cells == c).any(-1) & (cells == d).any(-1)).any())
        if valence[a] > 4 and valence[b] > 4 and not edge:
            cells[f] = torch.tensor([a, d, c])
            cells[f2] = torch.tensor([d, b, c])
    return cells


def _fold_rings():
    """2-ring submeshes around 40 fold vertices of five rough bodies: icospheres with
    random edge flips (vertices of 4 to 12 cells), their radii moved by 0.4 N(0, 1)
    and their axes scaled (round, stretched, flattened to a twentieth, drawn out 20
    times), so that their cells are anisotropic and some fold nearly flat onto their
    neighbours. Per body the eight fold vertices (closed, with a cell normal 90
    degrees or more from their angle-weighted pseudo-normal) whose cones have an
    interior and whose cells' normals cancel most in that sum (its length over the
    vertex's angle sum, under 0.15; sharp folds, cones of 3 to 5 sides): the submesh
    of the cells that touch their rings, and the fold vertices."""
    s = sphere_icosahedral.load(subdivisions=2)
    p = s.points.to(D)
    cells = _oriented(p, s.cells, lambda x: x).cells
    out = []
    for seed, scale in enumerate(
        [
            (2.0, 1.0, 0.5),
            (2.0, 1.0, 0.05),
            (20.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
            (3.0, 1.0, 0.2),
        ]
    ):
        g = torch.Generator().manual_seed(seed + 1)
        r = 1 + 0.4 * randn(p.shape[0], generator=g, dtype=D)
        mesh = Mesh(
            points=p * r[:, None] * torch.tensor(scale, dtype=D),
            cells=_flip_edges(cells, 200, seed + 1),
        )
        _, (canon, _, n64, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
        cones = facet._facet_tables(mesh.points, canon, n64, _fold_vertices(mesh)).cones
        m, total = _angle_weighted_sums(mesh)
        folds = cones.vertices[cones.interior]
        folds = folds[(m.norm(dim=-1) / total)[folds].argsort()[:8]]
        ring = torch.unique(mesh.cells[torch.isin(mesh.cells, folds).any(-1)])
        verts, local = torch.unique(
            mesh.cells[torch.isin(mesh.cells, ring).any(-1)], return_inverse=True
        )
        out.append(
            (
                Mesh(points=mesh.points[verts], cells=local),
                torch.searchsorted(verts, folds),
            )
        )
    return out


@pytest.mark.slow  # a property check of several seconds
def test_continuous_at_the_fold_vertices_of_rough_surfaces():
    """At 40 fold vertices (closed, with a cell normal 90 degrees or more from their
    angle-weighted pseudo-normal) of five rough bodies, whose cones have an interior
    (:func:`_fold_rings`: their 2-ring submeshes):
    pairs from directions inside each cone at 0.05 of the vertex's shortest edge and
    0.03 of it apart, bisected to 1e-12 across their feature boundary, step at the
    bisection's scale off ties where the closest-point direction is continuous."""
    g = torch.Generator().manual_seed(5)
    for mesh, folds in _fold_rings():
        _, (canon, _, n64, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
        cones = facet._facet_tables(mesh.points, canon, n64, folds.sort().values).cones
        assert bool(cones.interior.all())
        xs, ys = [], []
        for r, v in enumerate(cones.vertices.tolist()):
            corners = cones.corners[r, :, 0][cones.side[r]]
            ring = mesh.points[canon[(canon == v).any(-1)].reshape(-1)] - mesh.points[v]
            h = float(ring.norm(dim=-1)[ring.norm(dim=-1) > 0].min())
            mix = -torch.rand(24, corners.shape[0], generator=g, dtype=D).log()
            w = torch.nn.functional.normalize(mix @ corners, dim=-1)
            x = mesh.points[v] + 0.05 * h * w
            xs.append(x)
            ys.append(
                x
                + 0.03
                * h
                * torch.nn.functional.normalize(
                    torch.randn(x.shape, generator=g, dtype=D), dim=-1
                )
            )
        a, b, (fa, ta), (fb, tb) = _bisected(mesh, torch.cat(xs), torch.cat(ys), 40)
        u_step = (
            exact_boundary_geometry(a, mesh.points, mesh.cells)[1]
            - exact_boundary_geometry(b, mesh.points, mesh.cells)[1]
        ).norm(dim=-1)
        va, vb = _vertex_of(mesh, a), _vertex_of(mesh, b)
        at_fold = (
            ~ta
            & ~tb
            & (u_step < 1e-6)
            & (torch.isin(va, folds) | torch.isin(vb, folds))
        )
        assert int(at_fold.sum()) > 10
        step = (_direction(mesh, a) - _direction(mesh, b)).norm(dim=-1)
        assert float(step[at_fold].max()) < 1e-6


def _lens(h=1e-4, rings=6, sectors=60, twist=0.02, freq=5, seed=0):
    """A closed lens: two caps ``z = +-(1 - r^2) (h + twist (1 + sin(freq theta +
    phase)))`` over a disc of ``rings`` rings and ``sectors`` jittered sectors, meeting
    at a sharp rim of radius ``1 + 0.05 N(0, 1)``, so that the cells of its rim edges
    are nearly opposite (a near-knife) and their corner normals tilt along the rim and
    differently on its two sides (a twisted lens); and its rim vertices."""
    g = torch.Generator().manual_seed(seed)
    theta = (
        2
        * math.pi
        * (
            torch.arange(sectors, dtype=D)
            + 0.3 * torch.rand(sectors, generator=g, dtype=D)
        )
        / sectors
    )
    rim = 1 + 0.05 * torch.randn(sectors, generator=g, dtype=D)
    points = []
    index = {}
    for side, phase in ((1.0, 0.0), (-1.0, 1.3)):
        index[side, 0, 0] = len(points)
        points.append(torch.tensor([0.0, 0.0, side * (h + twist)], dtype=D))
        for i in range(1, rings):
            r = i / rings * rim
            z = (
                side
                * (1 - (i / rings) ** 2)
                * (h + twist * (1 + torch.sin(freq * theta + phase)))
            )
            for j in range(sectors):
                index[side, i, j] = len(points)
                points.append(
                    torch.stack([r[j] * theta[j].cos(), r[j] * theta[j].sin(), z[j]])
                )
    first = len(points)
    ring = torch.stack([rim * theta.cos(), rim * theta.sin(), 0 * rim], -1)
    points.extend(ring.unbind(0))

    def key(side, i, j):
        if i == rings:
            return first + j % sectors
        return index[side, 0, 0] if i == 0 else index[side, i, j % sectors]

    cells = []
    for side in (1.0, -1.0):
        for j in range(sectors):
            cells.append([key(side, 0, 0), key(side, 1, j), key(side, 1, j + 1)])
            for i in range(1, rings):
                a, b = key(side, i, j), key(side, i, j + 1)
                c, d = key(side, i + 1, j), key(side, i + 1, j + 1)
                cells += [[a, c, d], [a, d, b]]
    scale = torch.tensor([1.0, 1.0, 1.0 / h], dtype=D)
    mesh = _oriented(torch.stack(points), torch.tensor(cells), lambda x: x * scale)
    return mesh, torch.arange(first, first + sectors)


def _border_vertices(mesh):
    """The vertices of a surface's border edges."""
    _, (canon, _, _, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
    return torch.unique(canon[_tables(mesh).border.view(-1, 3).any(-1)])


def _on_rim(mesh, x, rim):
    """Whether each query's closest point is a vertex of ``rim`` or inside an edge
    of two of them."""
    _, (canon, _, _, idx, w) = _searched(x, mesh.points, mesh.cells)
    at = torch.isin(canon[idx], rim) | (w == 0)
    return at.all(-1) & ((w > 0).sum(-1) < 3)


def _rims():
    """A cap (a curved open sheet, its rim on border edges) and a twisted lens (its rim
    on near-knife edges), each with its rim vertices."""
    cap = _cap()
    return [(cap, _border_vertices(cap)), _lens()]


def _around(mesh, rim, seed, per=40, length=0.05):
    """Points around a rim (its vertices and its edges' midpoints) in every direction,
    on both sides of the surface."""
    g = torch.Generator().manual_seed(seed)
    _, (canon, _, _, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
    pairs = torch.cat([canon[:, [0, 1]], canon[:, [1, 2]], canon[:, [2, 0]]])
    pairs = pairs[torch.isin(pairs, rim).all(-1)]
    centres = torch.cat([mesh.points[rim], mesh.points[pairs].mean(1)]).repeat(per, 1)
    return centres + length * torch.nn.functional.normalize(
        torch.randn(centres.shape, generator=g, dtype=D), dim=-1
    )


@pytest.mark.slow  # a property check of several seconds
def test_continuous_around_borders_and_near_knife_rims_from_both_sides():
    """Around a cap's rim (border edges, whose region is the half turn from a cell's
    front to its back) and a twisted lens's rim (near-knife edges, their cells nearly
    opposite, their corner normals tilting along the rim), from both sides of the
    surface: pairs 0.01 apart whose closest feature differs, bisected to 1e-12 apart,
    step at the bisection's scale off ties where the closest-point direction is
    continuous, at the boundaries of the rims' edges and vertices with each other and
    with the cells, on either side."""
    for mesh, rim in _rims():
        x = _around(mesh, rim, seed=3)
        y = x + 0.01 * torch.nn.functional.normalize(
            torch.randn(x.shape, generator=torch.Generator().manual_seed(4), dtype=D),
            dim=-1,
        )
        a, b, (fa, ta), (fb, tb) = _bisected(mesh, x, y, 40)
        u_step = (
            exact_boundary_geometry(a, mesh.points, mesh.cells)[1]
            - exact_boundary_geometry(b, mesh.points, mesh.cells)[1]
        ).norm(dim=-1)
        keep = ~ta & ~tb & (u_step < 1e-6)
        at_rim = keep & (_on_rim(mesh, a, rim) | _on_rim(mesh, b, rim))
        step = (_direction(mesh, a) - _direction(mesh, b)).norm(dim=-1)
        assert int(at_rim.sum()) > 200
        assert float(step[keep].max()) < 1e-6
        ### (both sides of the surface)
        _, u = exact_boundary_geometry(a[at_rim], mesh.points, mesh.cells)
        side = (u * mesh.point_normals.to(D)[rim].mean(0)).sum(-1)
        assert int((side > 0).sum()) > 20 and int((side < 0).sum()) > 20


@pytest.mark.slow  # a property check of several seconds
def test_the_direction_stays_within_the_largest_corner_tilt():
    """The edge and vertex rules turn the closest-point direction by a tilt no longer
    than the largest of their corner normals' tilts from the cells' normals, which is
    under 90 degrees, so the direction never points away from the query: off ties,
    where the blend weighs one piece, ``N . u >= cos(the largest tilt)`` at points
    near the surface and around its vertices and rims, on a rough body, a cap, a
    twisted lens, a thin knife and the fold rings of :func:`_fold_rings`, in
    cells', edges' and vertices' regions."""
    cases = [(_bumpy(3, 0.3, 5), None), (_knife(), torch.tensor([0]))] + _rims()
    cases += _fold_rings()
    regions = []
    for mesh, rim in cases:
        x = _near_vertices(mesh, 2, length=0.02)
        if mesh.cells.shape[0] > 20:
            x = torch.cat([x, _shell(mesh, 3000, seed=5)])
        if rim is not None:
            x = torch.cat([x, _around(mesh, rim, seed=6, per=10, length=0.02)])
        key, tied = _feature(mesh, x)
        one = ~tied & ((_piece_terms(mesh, x)[2] > 0).sum(0) == 1)
        _, u = exact_boundary_geometry(x, mesh.points, mesh.cells)
        cos = (_direction(mesh, x) * u).sum(-1)[one]
        assert float(cos.min()) >= math.cos(_largest_tilt(mesh)) - 1e-12
        regions.append((key % 8)[one])
    regions = torch.cat(regions)
    assert all(
        int(torch.isin(regions, torch.tensor(r)).sum()) > 500
        for r in ([3, 5, 6], [1, 2, 4])
    )


def test_the_vertex_rule_s_guards_stay_within_the_largest_corner_tilt():
    """The vertex rule's guards (a direction outside the cone, which the search
    reaches only by rounding, and cones with no interior) carry the tilt of an edge
    read on its arc to the direction, so they too stay within the largest corner tilt:
    at 2,000 random directions on the sphere per cone, most of them outside it, on
    the 40 fold vertices of :func:`_fold_rings`, a thin knife, a cap's border and a
    rough body, the direction is finite and ``N . w >= cos(the largest tilt)``."""
    g = torch.Generator().manual_seed(1)
    cap = _cap()
    cases = _fold_rings() + [
        (_knife(), torch.tensor([0])),
        (cap, _border_vertices(cap)),
        (_bumpy(3, 0.3, 5), torch.arange(0, 600, 7)),
    ]
    outside = 0
    for mesh, vertices in cases:
        _, (canon, _, n64, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
        cones = facet._facet_tables(
            mesh.points, canon, n64, vertices.sort().values
        ).cones
        rows = torch.arange(cones.vertices.numel()).repeat_interleave(2000)
        w = torch.nn.functional.normalize(
            torch.randn(rows.numel(), 3, generator=g, dtype=D), dim=-1
        )
        n = facet._cone_direction(w, rows, cones)
        assert bool(torch.isfinite(n).all())
        assert float((n * w).sum(-1).min()) >= math.cos(_largest_tilt(mesh)) - 1e-12
        reach = (
            (cones.edges[rows] * w[:, None])
            .sum(-1)
            .masked_fill(~cones.present[rows], -1.0)
        )
        outside += int((reach > 0).any(-1).sum())
    assert outside > 100_000


@pytest.mark.slow  # full gradchecks at many queries
def test_differentiable_at_borders_and_near_knife_rims():
    """gradcheck of the direction (float64) in the queries and in the vertex
    positions at queries in the regions of a cap's border edges and vertices and of a
    twisted lens's rim edges and vertices, from both sides, away from ties and the
    regions' boundaries."""
    for mesh, rim in _rims():
        x = _around(mesh, rim, seed=8, per=4, length=0.02)
        stable, region = _stable(mesh, x)
        on = stable & _on_rim(mesh, x, rim)
        pick = torch.cat([(on & (region == r)).nonzero()[:3, 0] for r in range(1, 7)])
        assert pick.numel() >= 8
        q = x[pick]
        torch.autograd.gradcheck(
            lambda p: _direction(mesh, p), (q.clone().requires_grad_(),), atol=1e-6
        )
        torch.autograd.gradcheck(
            lambda p: facet.interpolated_normal_geometry(q, p, mesh.cells)[1],
            (mesh.points.clone().requires_grad_(),),
            atol=1e-6,
        )


def _open_polyline(k=24):
    """An open polyline of ``k`` segments along a wobbly arc: two free ends."""
    t = torch.linspace(0.2, 2.6, k + 1, dtype=D)
    r = 1 + 0.05 * torch.sin(5 * t)
    points = torch.stack([r * t.cos(), r * t.sin()], -1)
    return Mesh(
        points=points, cells=torch.stack([torch.arange(k), torch.arange(1, k + 1)], -1)
    )


def test_a_free_end_in_two_dimensions_is_a_half_turn():
    """At a free end of a polyline the vertex's region is the half turn from the
    segment's front to its back through the direction out of the end, and the
    direction there is the direction from the end (whose end normal is its segment's
    own), to rounding; pairs around the end in every direction,
    bisected to 1e-12 across the boundaries of its region and the segment's, step at
    the bisection's scale, on both sides."""
    mesh = _open_polyline()
    g = torch.Generator().manual_seed(2)
    ends = mesh.points[[0, -1]].repeat(400, 1)
    x = ends + 0.03 * torch.nn.functional.normalize(
        torch.randn(ends.shape, generator=g, dtype=D), dim=-1
    )
    key, tied = _feature(mesh, x)
    _, (canon, _, n64, idx, w) = _searched(x, mesh.points, mesh.cells)
    t = facet._segment_tables(mesh.points, canon, n64)
    at = ~tied & ((w > 0).sum(-1) == 1)
    j = (w > 0).to(torch.int8).argmax(-1)
    assert bool(t.border[2 * idx[at] + j[at]].all()) and int(at.sum()) > 300
    omega = torch.nn.functional.normalize(
        x[at] - mesh.points[canon[idx[at], j[at]]], dim=-1
    )
    assert float((_direction(mesh, x[at]) - omega).norm(dim=-1).max()) < 1e-12
    y = x + 0.01 * torch.nn.functional.normalize(
        torch.randn(x.shape, generator=g, dtype=D), dim=-1
    )
    a, b, (fa, ta), (fb, tb) = _bisected(mesh, x, y)
    across = ~ta & ~tb & ((fa % 8 == 3) != (fb % 8 == 3))
    _, u = exact_boundary_geometry(a[across], mesh.points, mesh.cells)
    side = (u * t.normals[torch.div(fa[across], 8, rounding_mode="floor")]).sum(-1)
    assert int((side > 0).sum()) > 10 and int((side < 0).sum()) > 10
    step = (_direction(mesh, a) - _direction(mesh, b)).norm(dim=-1)
    assert float(step[across].max()) < 1e-6


def _knife(angle=0.1):
    """Five cells around a vertex at the origin: two of them, on its edge along
    ``+x``, make a knife ``angle`` degrees thin (their normals that far from
    opposite), and the upper one's neighbour turns 27 degrees from it, so its corner
    normal at the vertex tilts by more than the knife's angle."""
    t = math.radians(angle)
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, math.cos(t), -math.sin(t)],
            [-1.0, 0.3, 0.5],
            [-1.0, 0.3, -0.5],
        ],
        dtype=D,
    )
    cells = torch.tensor([[0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 3], [0, 3, 1]])
    return Mesh(points=points, cells=cells)


def _largest_tilt(mesh):
    """The largest angle between a cell's normal and one of its corner normals."""
    t = _tables(mesh)
    c = (t.normals[:, None] * t.corner_normals).sum(-1)[t.valid]
    return float(torch.acos(c.clamp(-1, 1)).max())


def _cone_paths(mesh, vertices, seed=1, paths=3, steps=1000):
    """For each vertex of ``vertices`` whose cone has an interior, ``paths`` great-circle
    arcs between random pairs of directions inside its cone (convex, so the arcs stay
    in it), at ``steps`` points each, taken at 0.05 of the vertex's shortest edge from
    it: the queries ``(n, steps, 3)``, their directions from the vertex and the
    vertices ``(n,)``."""
    _, (canon, _, n64, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
    cones = facet._facet_tables(mesh.points, canon, n64, vertices.sort().values).cones
    g = torch.Generator().manual_seed(seed)
    s = torch.linspace(0, 1, steps, dtype=D)[:, None]
    xs, ws, vs = [], [], []
    for r, v in enumerate(cones.vertices.tolist()):
        if not bool(cones.interior[r]):
            continue
        corners = cones.corners[r, :, 0][cones.side[r]]
        ends = []
        for _ in range(2):
            mix = -torch.rand(paths, corners.shape[0], generator=g, dtype=D).log()
            ends.append(torch.nn.functional.normalize(mix @ corners, dim=-1))
        a, b = ends
        ang = torch.acos((a * b).sum(-1).clamp(-1, 1))[:, None, None]
        tangent = torch.nn.functional.normalize(
            b - (a * b).sum(-1, keepdim=True) * a, dim=-1
        )
        w = torch.cos(s * ang) * a[:, None] + torch.sin(s * ang) * tangent[:, None]
        ring = mesh.points[canon[(canon == v).any(-1)].reshape(-1)] - mesh.points[v]
        h = float(ring.norm(dim=-1)[ring.norm(dim=-1) > 0].min())
        xs.append(mesh.points[v] + 0.05 * h * w)
        ws.append(w)
        vs.append(torch.full((paths,), v))
    return torch.cat(xs), torch.cat(ws), torch.cat(vs)


@pytest.mark.slow  # a property check of several seconds
def test_the_direction_never_turns_away_from_the_query_inside_a_cone():
    """Inside a vertex's cone the direction stays within the largest corner tilt of
    the direction from the vertex (so it never points away from the query), and
    turns continuously, on three geodesic arcs of 1,000 points through each cone of a
    knife 0.1 degrees thin (the cells of its edge nearly opposite, where a rule that
    orients an interpolated value toward the query steps from N to -N inside the edge's
    region and the vertex's cone) and of the 40 fold vertices of :func:`_fold_rings`:
    N . omega >= cos(the largest tilt), and between
    neighbouring points of an arc, both in the vertex's region, the direction moves by
    at most 100 times their spacing (a step from N to -N moves it by about 2, some
    thousands of times the spacing)."""
    cases = [(_knife(), torch.tensor([0]))] + _fold_rings()
    for mesh, vertices in cases:
        x, w, v = _cone_paths(mesh, vertices)
        n = _direction(mesh, x.reshape(-1, 3)).view(x.shape)
        inside = _vertex_of(mesh, x.reshape(-1, 3)).view(x.shape[:2]) == v[:, None]
        assert float(inside.double().mean()) > 0.5
        cos = (n * w).sum(-1)[inside]
        assert float(cos.min()) >= math.cos(_largest_tilt(mesh)) - 1e-12
        spacing = (w[:, 1:] - w[:, :-1]).norm(dim=-1)
        step = (n[:, 1:] - n[:, :-1]).norm(dim=-1)
        both = inside[:, 1:] & inside[:, :-1]
        assert float((step / spacing)[both].max()) < 100


def _rational_orientation(q):
    """The sign of ``det(a - d, b - d, c - d)`` of one row ``(a, b, c, d)`` ``(4, 3)``
    in exact rational arithmetic."""
    a, b, c, d = ([Fraction(float(t)) for t in p.tolist()] for p in q)
    u, v, w = ([x - y for x, y in zip(p, d)] for p in (a, b, c))
    det = (
        u[0] * (v[1] * w[2] - v[2] * w[1])
        - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
    )
    return (det > 0) - (det < 0)


def _orientation_quads():
    """Random quadruples and ones the float64 orientation filter cannot decide: four
    points on a grid plane (exactly coplanar), on a rotated plane (which rounding takes
    off it, by tiny exact amounts either way), the same nudged by one ulp, collinear
    and repeated points, float32 coordinates and coordinates far from the origin,
    ``(1600, 4, 3)``; the first 200 random."""
    g = torch.Generator().manual_seed(0)
    rows = [torch.randn(200, 4, 3, generator=g, dtype=D)]
    flat = torch.randint(-8, 8, (200, 4, 3), generator=g).to(D) / 4
    flat[..., 2] = 0.75
    rows.append(flat)
    rotated = flat @ orthogonal(3, 3).T
    rows.append(rotated)
    rows.append(torch.nextafter(rotated, torch.full_like(rotated, 2.0)))
    nudged = rotated.clone()
    nudged[:, 3, 0] = torch.nextafter(
        nudged[:, 3, 0], torch.full_like(nudged[:, 3, 0], -2.0)
    )
    rows.append(nudged)
    t = torch.rand(200, 4, 1, generator=g, dtype=D)
    p0, p1 = torch.randn(2, 200, 1, 3, generator=g, dtype=D)
    rows.append(p0 + t * (p1 - p0))
    rows.append(rotated[:, [0, 0, 1, 2]])
    rows.append(rotated.float().double() * 1e-3 + 1e3)
    return torch.cat(rows)


def test_orientation_signs_are_exact():
    """The orientation predicate gives exact rational arithmetic's sign on the rows of
    :func:`_orientation_quads`, and zero on the rows it skips."""
    quad = _orientation_quads()
    want = torch.tensor([_rational_orientation(q) for q in quad])
    at = torch.arange(4 * quad.shape[0]).view(-1, 4).T
    got = facet._orientations(quad.reshape(-1, 3), at)
    assert torch.equal(got, want)
    assert int((want == 0).sum()) > 200 and int((want != 0).sum()) > 600
    ### most rows of the near-coplanar sets go to the exact evaluation
    assert torch.equal(facet._exact_orientations(quad[200:]), want[200:])
    skip = torch.arange(quad.shape[0]) % 3 == 0
    got = facet._orientations(quad.reshape(-1, 3), at, skip)
    assert torch.equal(got, torch.where(skip, 0, want))


@pytest.mark.cuda
@requires_cuda
def test_fast_orientation_filter_gives_the_references_bits_on_cuda(monkeypatch):
    """The fast orientation filter, one Triton kernel that gathers its own rows, gives
    the torch filter's signs and proofs bit for bit, on the rows of
    :func:`_orientation_quads` and on rows with infinite and NaN coordinates, and the
    exact signs through it."""
    if geometry_fast.torch_libdevice() is None:
        pytest.skip(
            "no libdevice of torch's CUDA release: the filter takes the reference"
        )
    quad = _orientation_quads()
    odd = quad[:24].clone()
    odd[:8, 1, 0], odd[8:16, 2, 1], odd[16:, 3, 2] = math.inf, -math.inf, math.nan
    quad = torch.cat([quad, odd]).cuda()
    pts = quad.reshape(-1, 3)
    ### (each row's points in a shuffled order, as the cones gather them)
    perm = torch.randperm(
        pts.shape[0], generator=torch.Generator().manual_seed(1)
    ).cuda()
    pts = pts[perm]
    at = torch.argsort(perm).view(-1, 4).T
    runs = []

    def counted(*args, _fn=geometry_fast._orientation_filter):
        runs.append(1)
        return _fn(*args)

    monkeypatch.setattr(geometry_fast, "_orientation_filter", counted)
    fast = facet._filtered(pts, at, "fast")
    ref = facet._orientation_filter(quad)
    assert runs and all(torch.equal(a, b) for a, b in zip(fast, ref))
    want = facet._orientations(
        quad.reshape(-1, 3),
        torch.arange(4 * quad.shape[0], device="cuda").view(-1, 4).T,
    )
    assert torch.equal(facet._orientations(pts, at, kernel="fast"), want)


def _vertex_cone(mesh, v):
    """The cone tables of vertex ``v`` of ``mesh``, row 0."""
    _, (canon, _, n64, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
    return facet._facet_tables(
        mesh.points.double(), canon, n64, torch.tensor([v])
    ).cones


def test_vertex_cones_from_exact_signs():
    """The cone of a vertex has an interior exactly where the vertex is the closest
    point from a solid set of directions: at a cube's corner (three sides, whose
    corners are the faces' normals) and at a sharp apex, not at a cube's face vertex
    (flat: the cone is a line), at its edge vertex (a straight crease, of exactly
    collinear neighbours: a wedge in a plane), at a vertex of two cells (two
    triangles on the same three vertices), or on the border of a flat sheet (a lune,
    not pointed); a query there takes the rule of the edge it is nearest, which on a
    flat sheet's border is the closest-point direction."""
    cube = _cube()
    p = cube.points
    corner = int(((p - 0.5).abs().sum(-1)).argmin())
    face = int(((p - torch.tensor([0.0, 0.0, 0.5], dtype=D)).norm(dim=-1)).argmin())
    edge = int(((p - torch.tensor([0.0, 0.5, 0.5], dtype=D)).norm(dim=-1)).argmin())
    c = _vertex_cone(cube, corner)
    assert bool(c.interior[0]) and int(c.side[0].sum()) == 3
    normals = c.corners[0][c.side[0]].reshape(-1, 3)
    assert torch.allclose(
        normals.abs().sum(0), torch.full((3,), 2.0, dtype=D), atol=1e-15
    )
    for v in (face, edge):
        assert not bool(_vertex_cone(cube, v).interior[0])
    spike, apex = _spike()
    assert bool(_vertex_cone(spike, apex).interior[0])
    pillow = Mesh(
        points=torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]], dtype=D
        ),
        cells=torch.tensor([[0, 1, 2], [0, 2, 1]]),
    )
    assert not bool(_vertex_cone(pillow, 0).interior[0])
    ### a flat fan of four cells over a quarter turn and a bit: its apex's region is a lune
    t = torch.linspace(0.0, 0.6 * math.pi, 5, dtype=D)
    fan = Mesh(
        points=torch.cat(
            [torch.zeros(1, 3, dtype=D), torch.stack([t.cos(), t.sin(), 0 * t], -1)]
        ),
        cells=torch.stack(
            [torch.zeros(4, dtype=torch.long), torch.arange(1, 5), torch.arange(2, 6)],
            -1,
        ),
    )
    assert not bool(_vertex_cone(fan, 0).interior[0])
    g = torch.Generator().manual_seed(2)
    w = torch.nn.functional.normalize(torch.randn(400, 3, generator=g, dtype=D), dim=-1)
    x = (
        0.1
        * w[
            (
                w[:, :2]
                @ torch.tensor(
                    [math.cos(1.3 * math.pi), math.sin(1.3 * math.pi)], dtype=D
                )
            )
            > 0.7
        ]
    )
    assert int((_vertex_of(fan, x) == 0).sum()) > 20
    _, u = exact_boundary_geometry(x, fan.points, fan.cells)
    assert float((_direction(fan, x) - u).norm(dim=-1).max()) < 1e-15


def _blade(n=6, half_angle=1.0, camber=0.1, twist=0.1):
    """A thin lens in float64: an upper and a lower strip of ``n`` squares (two
    triangles each) from a straight sharp leading edge ``x = 0`` to a straight sharp
    trailing edge ``x = 1``, ``half_angle`` degrees thick at the trailing edge,
    cambered and twisted; and its trailing edge's inner vertices. Along each straight
    edge two of a vertex's edges are antiparallel to the coordinates' rounding."""
    y = torch.linspace(-1, 1, n + 1, dtype=D)
    thick = math.tan(math.radians(half_angle))
    points = [
        [x, v, z0 + twist * v * x]
        for x, z0 in ((0.0, thick), (1.0, 0.0))
        for v in y.tolist()
    ]
    points += [
        [0.5, v, sgn * 0.5 * thick + camber * 0.25 + twist * v * 0.5]
        for sgn in (1.0, -1.0)
        for v in y.tolist()
    ]
    lead, trail, upper, lower = (torch.arange(n + 1) + k * (n + 1) for k in range(4))
    cells = []
    for mid, flip in ((upper, False), (lower, True)):
        for a, b in ((lead, mid), (mid, trail)):
            quad = torch.stack([a[:-1], b[:-1], b[1:], a[1:]], -1)
            tris = torch.cat([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
            cells.append(tris.flip(-1) if flip else tris)
    mesh = Mesh(points=torch.tensor(points, dtype=D), cells=torch.cat(cells))
    return _oriented(
        mesh.points, mesh.cells, lambda c: c - torch.tensor([0.5, 0.0, 0.0], dtype=D)
    ), trail[1:-1]


def test_cone_corners_of_nearly_antiparallel_edges_lie_in_the_cone():
    """At a vertex of a straight edge given in float64, two of its edges are
    antiparallel only to the rounding of the coordinates, and their cross product's
    float64 value can take the wrong sign: each component whose sign the float64
    bound cannot prove is taken from its exact expansion, so every corner of every
    side lies in the cone (``c . e <= 0`` for every edge, to rounding)."""
    mesh, trail = _blade()
    _, (canon, _, n64, _, _) = _searched(mesh.points[:1], mesh.points, mesh.cells)
    cones = facet._facet_tables(mesh.points, canon, n64, trail).cones
    assert bool(cones.interior.any())
    reach = torch.einsum("uksd,uwd->uksw", cones.corners, cones.edges)
    reach = reach.masked_fill(~cones.present[:, None, None, :], -1.0).amax((-1, -2))
    assert float(reach[cones.side].max()) < 1e-15


def _fan(n, height):
    """A fan of ``n`` cells around an apex at ``height`` above a unit circle (flat at
    0), closed by a second fan below: an apex of ``n`` edges; and a query on its axis
    above it."""
    t = torch.arange(n, dtype=D) * 2 * math.pi / n
    rim = torch.stack([t.cos(), t.sin(), torch.zeros_like(t)], -1)
    points = torch.cat(
        [
            torch.tensor([[0.0, 0.0, height]], dtype=D),
            rim,
            torch.tensor([[0.0, 0.0, -0.5]], dtype=D),
        ]
    )
    i = torch.arange(n)
    cells = torch.cat(
        [
            torch.stack([torch.zeros(n, dtype=torch.long), 1 + i, 1 + (i + 1) % n], -1),
            torch.stack([torch.full((n,), n + 1), 1 + (i + 1) % n, 1 + i], -1),
        ]
    )
    return Mesh(points=points, cells=cells), torch.tensor(
        [[0.0, 0.0, height + 0.3]], dtype=D
    )


@pytest.mark.parametrize("height", [0.0, 0.2], ids=["flat", "raised"])
def test_a_vertex_of_many_edges_keeps_its_cost_bounded(height, monkeypatch):
    """At an apex of 128 edges the direction above it is the axis, and the cone's
    cost stays bounded: a flat apex (every edge in one plane, every orientation of
    its edges exactly zero) is decided by one exact test per edge, with no pair of
    edges read, and a raised one (whose pairs of edges and edges number over a
    million) reads its orientations in chunks of the search's block."""
    mesh, x = _fan(128, height)
    rows, exact = [], []
    orientations, exact_orientations = facet._orientations, facet._exact_orientations

    def spy(pts, at, *args):
        rows.append(at.shape[1])
        return orientations(pts, at, *args)

    def spy_exact(quad):
        exact.append(quad.shape[0])
        return exact_orientations(quad)

    monkeypatch.setattr(facet, "_orientations", spy)
    monkeypatch.setattr(facet, "_exact_orientations", spy_exact)
    assert int(_vertex_of(mesh, x)[0]) == 0
    n = _direction(mesh, x)
    assert float((n - torch.tensor([0.0, 0.0, 1.0], dtype=D)).norm()) < 1e-12
    assert max(rows) <= geometry._SEARCH_PAIRS // 12
    assert max(exact, default=0) <= geometry._SEARCH_PAIRS // 96
    if height == 0.0:
        assert sum(rows) <= 128 and sum(exact) <= 128
    else:
        assert len(rows) >= 2 and sum(rows) >= 128 * 127 // 2 * 128


def test_the_vertex_rule_on_an_arc_is_the_two_dimensional_edge_rule():
    """In two dimensions a vertex's cone is the arc between its two segments'
    normals, and the vertex rule there is the edge rule of the 2-D direction: on a
    cone whose side lies on that arc (in the plane ``z = 0``, with the segments'
    normals as its corners and the tilts toward their end normals as the side's
    tilts), the rule at directions on the side (its exact guard) and 1e-9 inside it
    (the mean-value weights) is the 2-D edge rule's to 1e-8 and to rounding."""
    g = torch.Generator().manual_seed(1)
    n = 50
    phi = 0.2 + 2.5 * torch.rand(n, generator=g, dtype=D)
    zero = torch.zeros(n, dtype=D)
    n_f = torch.stack([zero + 1, zero], -1)
    n_g = torch.stack([phi.cos(), phi.sin()], -1)
    tilt = 0.3 * torch.rand(n, 2, generator=g, dtype=D) - 0.15
    v_f, v_g = _rotated(n_f, tilt[:, 0]), _rotated(n_g, tilt[:, 1])
    s = torch.rand(n, generator=g, dtype=D)
    omega2 = _rotated(n_f, s * phi)
    want = facet._vertex_turn(omega2, n_f, n_g, v_f, v_g, phi)

    def lift(v, z=0.0):
        return torch.cat([v, torch.full((v.shape[0], 1), z, dtype=D)], -1)

    below = torch.tensor([[0.0, 0.0, -1.0]], dtype=D).expand(n, 3)
    ### the cone: sides AB (on z = 0, outward normal +z), B-below and below-A
    a, b = lift(n_f), lift(n_g)
    corners = torch.stack(
        [
            torch.stack([a, b], 1),
            torch.stack([b, below], 1),
            torch.stack([below, a], 1),
        ],
        1,
    )
    values = torch.zeros_like(corners)
    values[:, 0, 0], values[:, 0, 1] = (
        facet._log(a, lift(v_f)),
        facet._log(b, lift(v_g)),
    )
    edges = torch.stack(
        [
            below.neg(),
            torch.nn.functional.normalize(torch.linalg.cross(b, below), dim=-1),
            torch.nn.functional.normalize(torch.linalg.cross(below, a), dim=-1),
        ],
        1,
    )
    yes = torch.ones(n, 3, dtype=torch.bool)
    cones = facet._VertexCones(
        torch.arange(n),
        edges,
        yes,
        torch.zeros(n, 3, 5, 3, dtype=D),
        yes,
        ~yes,
        yes,
        corners,
        values,
        yes[:, 0],
    )
    for z, tol in ((0.0, 1e-15), (-1e-9, 1e-8)):
        omega = torch.nn.functional.normalize(lift(omega2, z), dim=-1)
        got = facet._cone_direction(omega, torch.arange(n), cones)
        assert float((got - lift(want)).norm(dim=-1).max()) < tol, z


def _rotated(v, angle):
    """The 2-D vectors ``v`` ``(n, 2)`` turned by ``angle`` ``(n,)``."""
    c, s = angle.cos(), angle.sin()
    return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], -1)


@pytest.mark.parametrize("name", list(MESHES_2D))
def test_continuous_across_feature_boundaries_in_two_dimensions(name):
    """As in three dimensions, on polygons: across the boundaries between a segment's
    region and a vertex's (bisected to 1e-12) the direction steps at the bisection's
    scale. (Where the closest point itself jumps, across the bisector of a concave
    vertex, both directions step.)"""
    mesh = MESHES_2D[name]()
    x = _shell_2d(mesh, 6000, seed=7)
    y = x + 2e-3 * torch.nn.functional.normalize(
        torch.randn(x.shape, generator=torch.Generator().manual_seed(8), dtype=D),
        dim=-1,
    )
    a, b, (fa, ta), (fb, tb) = _bisected(mesh, x, y)
    ra, rb = fa % 8, fb % 8
    across = ~ta & ~tb & ((ra == 3) != (rb == 3))  # a segment's region and a vertex's
    assert int(across.sum()) > 20
    step = (_direction(mesh, a) - _direction(mesh, b)).norm(dim=-1)
    assert float(step[across].max()) < 1e-6, name


def test_closest_point_direction_at_90_degree_edges_and_corners():
    """On a cube every edge and corner turns by 90 degrees or more, so the corner
    normals are the faces' own and the direction is the closest-point one in its
    faces, edge wedges and corner cones (outside and inside), and the distance is
    bitwise the closest-point geometry's; likewise on a square in two dimensions."""
    mesh = _cube()
    g = torch.Generator().manual_seed(3)
    corners = torch.tensor(
        [
            [sx, sy, sz]
            for sx in (-0.5, 0.5)
            for sy in (-0.5, 0.5)
            for sz in (-0.5, 0.5)
        ],
        dtype=D,
    )
    x = torch.cat(
        [
            _shell(mesh, 3000, seed=1, spread=2.0),
            corners.repeat(40, 1)
            * (1 + 0.4 * torch.rand(320, 3, generator=g, dtype=D)),
            0.9 * (torch.rand(300, 3, generator=g, dtype=D) - 0.5),
        ]
    )
    square = _square()
    x2 = torch.cat(
        [
            _shell_2d(square, 2000, seed=1, dmax=0.5, spread=2.0),
            0.9 * (torch.rand(300, 2, generator=g, dtype=D) - 0.5),
        ]
    )
    for m, q, regions in ((mesh, x, (1, 2, 3)), (square, x2, (1, 2))):
        d, n = facet.interpolated_normal_geometry(q, m.points, m.cells)
        d0, u = exact_boundary_geometry(q, m.points, m.cells)
        assert torch.equal(d, d0)
        assert float((n - u).norm(dim=-1).max()) < 1e-12
        ### every feature is represented: cells, edges and corners
        _, (_, _, _, idx, w) = _searched(q, m.points, m.cells)
        region = (w > 0).sum(-1)
        assert all(int((region == r).sum()) > 20 for r in regions)


def test_ties_of_three_or_more_cells_take_the_least_norm_point_of_their_values(
    monkeypatch, device
):
    """At a tie off the surface the direction is the least-norm point of the tied
    cells' own values: on the axis of an upright torus faceted 192 times around (a
    tie with the whole ring of its inner equator's edges, solved by the active-set
    method, for the closest-point directions and again for the cells' values) and 12
    times, in float32 (the torus's own precision, where the ring ties), it lies on
    the axis, as the ring's symmetry asks, and is odd in the height."""
    calls = []
    solver = geometry._wolfe_min_norm
    monkeypatch.setattr(
        geometry, "_wolfe_min_norm", lambda c, v: calls.append(c.shape) or solver(c, v)
    )
    z = torch.linspace(-0.2, 0.2, 5)
    x = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], -1)
    for n_major in (192, 12):
        mesh = torus.load(n_major=n_major, n_minor=8)
        calls.clear()
        n = _direction(mesh, x, device)
        assert calls[0] == (5, n_major, 3) and calls[1][:1] == (5,), calls
        assert calls[1][1] >= n_major and calls[1][2] == 3, calls
        assert _feature(mesh, x)[1].all()
        assert float(n[:, :2].abs().max()) < 1e-8, n_major
        assert torch.allclose(n[:, 2], -n.flip(0)[:, 2], atol=1e-6, rtol=0)
        assert float(n[[0, 1, 3, 4], 2].abs().min()) > 1e-2


def _duplicated(mesh, seed=0):
    """``mesh`` with a third of its cells given a coincident copy (the same vertices
    and orientation; a triangle's in a rotated vertex order), appended."""
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(mesh.cells.shape[0], generator=g)[: mesh.cells.shape[0] // 3]
    copies = mesh.cells[pick]
    if copies.shape[1] == 3:
        copies = copies.roll(1, -1)
    return Mesh(points=mesh.points, cells=torch.cat([mesh.cells, copies]))


@pytest.mark.parametrize("name", ["ellipsoid", "cube", "dimpled", "wobbly", "airfoil"])
def test_coincident_copies_of_cells_change_nothing(name):
    """The direction reads the union surface: coincident copies of cells (the same
    vertices and orientation) leave it unchanged to rounding, in three dimensions and
    in two;
    while a copy of opposite orientation (a zero-thickness sheet on the cell) is a
    second cell, which opens its edges. A remesh into other cells does change the
    direction, which depends on the triangulation by design."""
    if name in MESHES:
        mesh = MESHES[name]()
        x = torch.cat([_shell(mesh, 2000, seed=4), _near_vertices(mesh, 1)])
    else:
        mesh = MESHES_2D[name]()
        x = _shell_2d(mesh, 2000, seed=4)
    base = _direction(mesh, x)
    assert float((_direction(_duplicated(mesh), x) - base).norm(dim=-1).max()) < 1e-12
    flipped = Mesh(
        points=mesh.points, cells=torch.cat([mesh.cells, mesh.cells[:1].flip(-1)])
    )
    if name in MESHES:
        assert not bool(_tables(flipped).manifold[:3].any())
    else:
        _, (canon, _, n64, _, _) = _searched(x[:1], flipped.points, flipped.cells)
        t = facet._segment_tables(flipped.points, canon, n64)
        assert not bool(t.manifold[-2:].any())


@pytest.mark.parametrize("dim", [3, 2])
def test_with_the_smooth_direction_each_piece_reads_its_own_interpolated_normal(dim):
    """The direction is the blend of each piece's interpolated normal from that
    piece's own closest point, by the smooth direction's weights: equal to rounding
    to the blend of each piece's interpolated normal computed on its own cells alone;
    and where one piece is weighted, the interpolated normal without the blend (the
    reference's: bitwise off the vertex rows, to rounding at them), while the
    distance is unchanged."""
    mesh, x = _pieces_case(dim)
    d, n = facet.interpolated_normal_geometry(x, mesh.points, mesh.cells)
    d0, n0 = reference.interpolated_normal_geometry(x, mesh.points, mesh.cells)
    assert torch.equal(d, d0)
    _, nks, ws = _piece_terms(mesh, x)
    count = (ws > 0).sum(0)
    many = count > 1
    assert int(many.sum()) > 100 and int((~many).sum()) > 100
    at_vertex = _vertex_queries(mesh.points, mesh.cells, x)
    assert _bits(n[~many & ~at_vertex], n0[~many & ~at_vertex])
    torch.testing.assert_close(n[~many], n0[~many], atol=1e-14, rtol=0.0)
    blend = (ws[..., None] * nks).sum(0) / ws.sum(0).clamp_min(1e-300)[:, None]
    torch.testing.assert_close(n[many], blend[many], atol=1e-12, rtol=0.0)


def test_with_the_smooth_direction_flat_pieces_give_the_smooth_direction():
    """Where every piece's corner normals are its cells' own (cubes, whose edges and
    corners turn by 90 degrees between flat faces), each piece's interpolated normal
    is its closest-point direction, so the composed direction is the smooth
    direction, to rounding, in the blend and out of it."""
    from test.experimental.models.isla.test_isla_smooth_direction import _two_cubes

    mesh = _two_cubes()
    g = torch.Generator().manual_seed(4)
    x = (torch.rand(3000, 3, dtype=D, generator=g) - 0.5) * 5.8
    _, n = facet.interpolated_normal_geometry(x, mesh.points, mesh.cells)
    _, u_s = smooth_boundary_geometry(x, mesh.points, mesh.cells)
    _, u = exact_boundary_geometry(x, mesh.points, mesh.cells)
    assert int((u_s != u).any(-1).sum()) > 100  # the blend acts
    torch.testing.assert_close(n, u_s, atol=1e-12, rtol=0.0)


def _blend_key(mesh, x):
    """Each query's closest feature (:func:`_feature`) and the bit mask of the pieces
    the blend weighs, as one key; and whether it is tied."""
    key, tied = _feature(mesh, x)
    ws = _piece_terms(mesh, x)[2]
    mask = ((ws > 0).long() << torch.arange(ws.shape[0])[:, None]).sum(0)
    return key * 64 + mask, tied


@pytest.mark.slow  # a property check of several seconds
@pytest.mark.parametrize("dim", [3, 2])
def test_with_the_smooth_direction_continuous_across_piece_ties_and_the_band_edge(dim):
    """Pairs of points 0.05 apart whose closest feature or set of weighted pieces
    differs, bisected to 1e-12 apart (onto one boundary between them): wherever the
    smooth direction itself is continuous there (everywhere but across a medial
    surface within one piece) and off ties within one piece, the composed direction
    steps at the bisection's scale. The crossings include medial
    surfaces between pieces (the closest piece changes) and the band's edge (a piece
    enters the blend)."""
    mesh, x = _pieces_case(dim, n=3000)
    y = x + 0.05 * torch.nn.functional.normalize(
        torch.randn(x.shape, generator=torch.Generator().manual_seed(8), dtype=D),
        dim=-1,
    )
    ka, kb = _blend_key(mesh, x)[0], _blend_key(mesh, y)[0]
    sel = (ka != kb).nonzero()[:, 0]
    a, b, key = x[sel], y[sel], ka[sel]
    for _ in range(42):
        m = 0.5 * (a + b)
        same = (_blend_key(mesh, m)[0] == key)[:, None]
        a, b = torch.where(same, m, a), torch.where(same, b, m)
    assert float((a - b).norm(dim=-1).max()) < 1e-11
    (fa, ta), (fb, tb) = _blend_key(mesh, a), _blend_key(mesh, b)
    smooth_step = (
        smooth_boundary_geometry(a, mesh.points, mesh.cells)[1]
        - smooth_boundary_geometry(b, mesh.points, mesh.cells)[1]
    ).norm(dim=-1)
    step = (_direction(mesh, a) - _direction(mesh, b)).norm(dim=-1)
    piece = surface_pieces(mesh.points, mesh.cells)
    cell_a, cell_b = fa // 64 // 8, fb // 64 // 8
    across = piece[cell_a] != piece[cell_b]
    ### (a tie between pieces, on their medial surface, is the blend's to resolve:
    ### each piece takes its own closest point; ties within a piece keep their
    ### direction, which steps there)
    ok = (smooth_step < 1e-6) & ((~ta & ~tb) | across)
    assert float(step[ok].max()) < 1e-6
    tie = ok & across
    band = ok & ~across & (fa % 64 != fb % 64)
    assert int(tie.sum()) > 5 and int(band.sum()) > 5


def _small_pieces(dim):
    """:func:`_pieces` on coarse bodies (gradcheck's cost goes with the vertices)."""
    if dim == 3:
        s = sphere_icosahedral.load(subdivisions=1)
        p = s.points.to(D)
        parts = [
            _body(p, s.cells, (0.5, 0.4, 0.3), (-0.7, 0.0, 0.0)),
            _body(p, s.cells, (0.3, 0.4, 0.5), (0.6, 0.1, 0.05)),
            _body(p, s.cells, (2.2, 1.6, 1.4), (0.0, 0.0, 0.0), outward=False),
        ]
    else:
        w, e = _wobbly(12, seed=1), _ellipse(16)
        parts = [
            _body(w.points, w.cells, (0.5, 0.4), (-0.7, 0.0)),
            _body(w.points, w.cells, (0.3, 0.45), (0.6, 0.1)),
            _body(e.points, e.cells, (1.1, 1.6), (0.0, 0.0), outward=False),
        ]
    points, cells, offset = [], [], 0
    for m in parts:
        points.append(m.points)
        cells.append(m.cells + offset)
        offset += m.points.shape[0]
    return Mesh(points=torch.cat(points), cells=torch.cat(cells))


@pytest.mark.slow  # a property check of several seconds
@pytest.mark.parametrize("dim", [3, 2])
def test_with_the_smooth_direction_differentiable_in_the_queries_and_the_vertices(dim):
    """gradcheck of the composed direction (float64) in the queries and in the vertex
    positions, at points where the blend weighs two or more pieces and at points of
    one piece, away from ties and from the features' and the band's boundaries: the
    weights carry the distances' derivatives, each piece's term its interpolated
    normal's."""
    mesh = _small_pieces(dim)
    g = torch.Generator().manual_seed(5)
    half = torch.tensor([1.5, 0.6, 0.5][:dim], dtype=D)
    x = (2 * torch.rand(1500, dim, generator=g, dtype=D) - 1) * half
    key, tied = _blend_key(mesh, x)
    stable = ~tied
    for e in torch.eye(dim, dtype=D):
        for sgn in (1e-4, -1e-4):
            stable &= _blend_key(mesh, x + sgn * e)[0] == key
    many = (key % 64).bitwise_and((key % 64) - 1) != 0  # two or more bits
    sel = torch.cat(
        [(stable & many).nonzero()[:8, 0], (stable & ~many).nonzero()[:4, 0]]
    )
    assert int((stable & many).sum()) >= 8
    q = x[sel]
    torch.autograd.gradcheck(
        lambda p: _direction(mesh, p),
        (q.clone().requires_grad_(),),
        atol=1e-6,
    )
    torch.autograd.gradcheck(
        lambda v: facet.interpolated_normal_geometry(q, v, mesh.cells)[1],
        (mesh.points.clone().requires_grad_(),),
        atol=1e-6,
    )


@pytest.mark.parametrize("dim", [3, 2])
def test_with_the_smooth_direction_covariant_under_rotation_reflection_translation_and_scale(
    dim,
):
    """The composed direction of the moved pieces at the moved queries is the moved
    direction, under rotations and reflections, translations and scales over seven
    decades."""
    mesh, x = _pieces_case(dim, n=1500)
    base = _direction(mesh, x)
    shift = torch.tensor([3.0, -1.0, 2.0][:dim], dtype=D)
    for improper, k in ((False, 2.5), (True, 2.5), (False, 1e-4), (True, 1e3)):
        R = orthogonal(dim, 5, improper)
        cells = mesh.cells.flip(-1) if improper else mesh.cells
        n = _direction(
            Mesh(points=k * mesh.points @ R.T + k * shift, cells=cells),
            k * x @ R.T + k * shift,
        )
        assert float((n - base @ R.T).norm(dim=-1).max()) < 1e-10, (improper, k)


def test_flat_cells_give_the_face_normal_and_a_smooth_surface_differs():
    """Over a flat sheet of jittered triangles (in a generic pose, so its cells'
    normals differ by rounding) the direction is the sheet's normal at its cells,
    edges and vertices, and over a straight run of segments the line's normal; on a
    curved surface it differs from the closest-point direction by the facets' angle."""
    g = torch.Generator().manual_seed(0)
    k = 8
    s = torch.linspace(-1, 1, k + 1, dtype=D)
    grid = torch.stack(torch.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2)
    grid = grid + 0.05 * torch.randn(grid.shape, generator=g, dtype=D)
    i, j = torch.meshgrid(torch.arange(k), torch.arange(k), indexing="ij")
    v00 = (i * (k + 1) + j).reshape(-1)
    cells = torch.cat(
        [
            torch.stack([v00, v00 + k + 1, v00 + k + 2], -1),
            torch.stack([v00, v00 + k + 2, v00 + 1], -1),
        ]
    )
    R = orthogonal(3, 2)
    shift = torch.tensor([0.3, -0.2, 0.7], dtype=D)
    points = torch.cat([grid, torch.zeros(grid.shape[0], 1, dtype=D)], -1) @ R.T + shift
    sheet = Mesh(points=points, cells=cells)
    normal = sheet.cell_normals[0].to(D)
    ### queries over the sheet's middle: its cells, edges and vertices
    mid = (grid.abs() < 0.6).all(-1)
    w = torch.rand(400, 2, generator=g, dtype=D) * 1.2 - 0.6
    top = torch.cat([w, torch.zeros(400, 1, dtype=D)], -1) @ R.T + shift
    x = torch.cat([top, points[mid]]) + 0.1 * normal
    region = _feature(sheet, x)[0] % 8
    assert all(
        bool(torch.isin(region, torch.tensor(r)).any())
        for r in ([7], [3, 5, 6], [1, 2, 4])
    )
    assert float((_direction(sheet, x) - normal).norm(dim=-1).max()) < 1e-12
    line = _polygon(
        torch.cat(
            [
                torch.stack(
                    [torch.linspace(-1, 1, 9, dtype=D), torch.zeros(9, dtype=D)], -1
                ),
                torch.tensor([[1.0, 1.0], [-1.0, 1.0]], dtype=D),
            ]
        )
    )
    x2 = torch.stack(
        [torch.linspace(-0.7, 0.7, 101, dtype=D), torch.full((101,), -0.1, dtype=D)], -1
    )
    assert torch.allclose(
        _direction(line, x2),
        torch.tensor([0.0, -1.0], dtype=D).expand(101, 2),
        atol=1e-15,
    )
    mesh = _ellipsoid(3)
    x = _shell(mesh, 2000, seed=2)
    _, u = exact_boundary_geometry(x, mesh.points, mesh.cells)
    angle = torch.rad2deg(torch.acos((_direction(mesh, x) * u).sum(-1).clamp(-1, 1)))
    assert 0.5 < float(angle.median()) < 3.0


def _edge_rate(dim, turn):
    """On two flat strips (two straight runs of segments) meeting at an edge (a
    vertex) that turns by ``turn`` degrees: the rate of turn of the direction where
    the edge's region meets a cell's, times the distance, against the closest-point
    direction's rate there (1), and the prediction from the corner normals,
    ``phi_N / phi`` with ``phi_N`` their angle."""
    phi = math.radians(turn)
    n_f = torch.tensor([0.0] * (dim - 1) + [1.0], dtype=D)
    n_g = n_f.clone()
    n_g[0], n_g[-1] = math.sin(phi), math.cos(phi)
    s = torch.linspace(-1, 1, 5, dtype=D)
    if dim == 2:
        left = torch.stack([s.clamp(max=0), torch.zeros(5, dtype=D)], -1)[:3]
        right = s[3:, None] * torch.tensor([math.cos(phi), -math.sin(phi)], dtype=D)
        pts = torch.cat([left, right])
        cells = torch.stack([torch.arange(4), torch.arange(1, 5)], -1)
        cells = (
            cells.flip(-1)
            if float(Mesh(points=pts, cells=cells).cell_normals[0, 1]) < 0
            else cells
        )
        x0 = torch.zeros(2, dtype=D)
    else:
        y = torch.linspace(-1, 1, 9, dtype=D)
        u = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=D)
        xs = torch.where(u <= 0, u, u * math.cos(phi))
        zs = torch.where(u <= 0, 0.0, -u * math.sin(phi))
        pts = torch.stack(
            [xs[:, None].expand(5, 9), y[None].expand(5, 9), zs[:, None].expand(5, 9)],
            -1,
        ).reshape(-1, 3)
        i, j = torch.meshgrid(torch.arange(4), torch.arange(8), indexing="ij")
        v = (i * 9 + j).reshape(-1)
        cells = torch.cat(
            [torch.stack([v, v + 9, v + 10], -1), torch.stack([v, v + 10, v + 1], -1)]
        )
        if float(Mesh(points=pts, cells=cells).cell_normals[0, 2]) < 0:
            cells = cells[:, [0, 2, 1]]
        x0 = torch.tensor([0.0, 0.0625, 0.0], dtype=D)  # inside an edge of the run
    d, psi = 1e-2, 1e-7 * phi
    omega = math.cos(psi) * n_f + math.sin(psi) * (
        n_g - math.cos(phi) * n_f
    ) / math.sin(phi)
    x = (x0 + d * omega)[None].clone().requires_grad_()
    n = facet.interpolated_normal_geometry(x, pts, cells)[1][0]
    tangent = (n_g - math.cos(phi) * n_f) / math.sin(phi)
    e = math.cos(psi) * tangent - math.sin(psi) * n_f  # d omega / d psi
    jac = torch.stack(
        [torch.autograd.grad(n[i], x, retain_graph=True)[0][0] for i in range(dim)]
    )
    rate = float((jac @ e).norm()) * d
    w = math.cos(phi) ** 2 if turn < 90 else 0.0
    corner = math.atan2(
        w * math.sin(phi), 1 + w * math.cos(phi)
    )  # N_f's angle from n_f
    return rate, (phi - 2 * corner) / phi


@pytest.mark.parametrize("dim", [2, 3])
def test_the_edge_kink_falls_with_the_dihedral_angle_as_the_weight_predicts(dim):
    """Where an edge's region meets a cell's, the closest-point direction turns at
    the rate 1 / d (a kink in the distance field's direction); the interpolated
    direction at ``phi_N / phi`` of it, with ``phi_N`` the angle between the two
    cells' corner normals, which the weight sets (the edge rule turns the direction
    by their tilts, blended by arc length): 1 at 90 degrees, falling smoothly to 0
    with the angle (as ``(1 - w) / 2`` for small ones)."""
    rates = []
    for turn in (1.0, 10.0, 30.0, 45.0, 60.0, 90.0):
        rate, predicted = _edge_rate(dim, turn)
        assert abs(rate - predicted) < 1e-6, (turn, rate, predicted)
        rates.append(rate)
    assert all(a < b for a, b in zip(rates, rates[1:]))
    assert rates[0] < 1e-3 and abs(rates[-1] - 1) < 1e-6


@pytest.mark.parametrize(
    "name", ["ellipsoid", "dimpled", "ellipse", "wobbly", "airfoil"]
)
def test_covariant_under_rotation_reflection_translation_and_scale(name):
    """The direction of the moved surface at the moved queries is the moved direction,
    under rotations and reflections, translations and scales over seven decades, in
    three dimensions and in two."""
    if name in MESHES:
        mesh = MESHES[name]()
        x = torch.cat([_shell(mesh, 2000, seed=4), _near_vertices(mesh, 1)])
    else:
        mesh = MESHES_2D[name]()
        x = _shell_2d(mesh, 2000, seed=4)
    dim = x.shape[1]
    base = _direction(mesh, x)
    shift = torch.tensor([3.0, -1.0, 2.0][:dim], dtype=D)
    for improper, k in ((False, 2.5), (True, 2.5), (False, 1e-4), (True, 1e3)):
        R = orthogonal(dim, 5, improper)
        cells = mesh.cells.flip(-1) if improper else mesh.cells
        n = _direction(
            Mesh(points=k * mesh.points @ R.T + k * shift, cells=cells),
            k * x @ R.T + k * shift,
        )
        assert float((n - base @ R.T).norm(dim=-1).max()) < 1e-10, (improper, k)


def _stable(mesh, x, eps=1e-4):
    """The queries whose closest feature is untied and unchanged under shifts of
    ``eps`` along every axis."""
    key, tied = _feature(mesh, x)
    stable = ~tied
    for e in torch.eye(x.shape[1], dtype=D):
        for s in (eps, -eps):
            stable &= _feature(mesh, x + s * e)[0] == key
    return stable, key % 8


def test_differentiable_in_the_queries():
    """gradcheck of the direction in the queries (float64), at points inside cells,
    edges and vertices away from ties and from the features' boundaries (a point of
    each class of region found, two in two dimensions), in three dimensions and in
    two."""
    picked = []
    for mesh in (_ellipsoid(), _cube(), _dimpled()):
        x = torch.cat(
            [
                _shell(mesh, 4000, seed=9, spread=1.5),
                _near_vertices(mesh, 1, length=0.02),
            ]
        )
        stable, region = _stable(mesh, x)
        sel = torch.cat(
            [(stable & (region == r)).nonzero()[:1, 0] for r in range(1, 8)]
        )
        assert sel.numel() >= 5
        picked.append((mesh, x[sel]))
    for mesh in (_wobbly(), _airfoil()):
        x = _shell_2d(mesh, 2000, seed=9, spread=1.5)
        stable, region = _stable(mesh, x)
        sel = torch.cat(
            [(stable & (region == r)).nonzero()[:2, 0] for r in range(1, 4)]
        )
        assert sel.numel() >= 4
        picked.append((mesh, x[sel]))
    for mesh, x in picked:
        torch.autograd.gradcheck(
            lambda q: _direction(mesh, q), (x.clone().requires_grad_(),), atol=1e-6
        )


def test_second_derivative_in_the_queries_at_vertices_of_different_valence():
    """The direction's second derivative in the queries along a seeded direction, at
    points out of a cube's vertices of the fewest and the most edges measured in one
    call (each vertex's cone is padded to the most edges in the call), is finite and
    the central difference of the autograd gradient (float64, ``h = 1e-6``)."""
    mesh = _cube(1)
    valence = torch.bincount(mesh.cells.reshape(-1))
    ends = torch.stack([valence.argmin(), valence.argmax()])
    assert valence[ends[0]] < valence[ends[1]]
    x = 1.6 * mesh.points[ends]
    assert torch.equal(_vertex_of(mesh, x), ends)
    g = torch.Generator().manual_seed(0)
    v, w = torch.randn(2, *x.shape, generator=g, dtype=D)

    def grad(x, create_graph=False):
        x = x.clone().requires_grad_(True)
        n = _direction(mesh, x)
        return x, torch.autograd.grad((n * w).sum(), x, create_graph=create_graph)[0]

    q, gq = grad(x, create_graph=True)
    (hv,) = torch.autograd.grad((gq * v).sum(), q)
    h = 1e-6
    fd = (grad(x + h * v)[1] - grad(x - h * v)[1]) / (2 * h)
    assert torch.isfinite(hv).all()
    assert torch.allclose(hv, fd, atol=1e-7, rtol=0)


@pytest.mark.slow  # full gradchecks
def test_differentiable_in_the_vertices():
    """gradcheck of the direction in the vertex positions (float64) at fixed queries
    inside cells, edges and vertices away from ties and from the features'
    boundaries: the cells' normals, their angles, the corner normals, the edge rule's
    arcs and tilts, the cones' corners and the mean-value weights carry their
    derivative, in three dimensions and in two. (A jittered cube: where cells are
    exactly coplanar the direction is Lipschitz in the vertices but not
    differentiable, since an edge of zero angle, or a cone's corner on three or more
    edges' planes, splits its weight by the direction of the motion.)"""
    cases = []
    cube = _cube(2)
    g = torch.Generator().manual_seed(4)
    cube = Mesh(
        points=cube.points
        + 0.02 * torch.randn(cube.points.shape, generator=g, dtype=D),
        cells=cube.cells,
    )
    for mesh in (_ellipsoid(1), _dimpled_small(), cube):
        x = torch.cat(
            [
                _shell(mesh, 3000, seed=9, spread=1.5),
                _near_vertices(mesh, 1, length=0.05),
            ]
        )
        stable, region = _stable(mesh, x, 1e-3)
        sel = torch.cat(
            [(stable & (region == r)).nonzero()[:4, 0] for r in range(1, 8)]
        )
        assert sel.numel() >= 12
        cases.append((mesh, x[sel]))
    for mesh in (_wobbly(16), _ellipse(12)):
        x = _shell_2d(mesh, 2000, seed=9, dmax=0.1, spread=1.5)
        stable, region = _stable(mesh, x, 1e-3)
        sel = torch.cat(
            [(stable & (region == r)).nonzero()[:6, 0] for r in range(1, 4)]
        )
        assert sel.numel() >= 12
        cases.append((mesh, x[sel]))
    for mesh, x in cases:
        torch.autograd.gradcheck(
            lambda p: facet.interpolated_normal_geometry(x, p, mesh.cells)[1],
            (mesh.points.clone().requires_grad_(),),
            atol=1e-6,
        )


@pytest.mark.slow  # full gradchecks
def test_differentiable_at_fold_vertices():
    """gradcheck of the direction (float64) in the queries and in the vertex
    positions at queries in the regions of a rough body's fold vertices (a cell
    normal 90 degrees or more from the vertex's angle-weighted pseudo-normal), away
    from ties and the regions' boundaries: the cones' corners, their sides' values and
    the mean-value weights carry the derivative there too."""
    mesh = _bumpy(2, 0.3, 5)
    folds = _fold_vertices(mesh)
    g = torch.Generator().manual_seed(3)
    centres = mesh.points[folds].repeat(40, 1)
    x = centres + 0.05 * torch.nn.functional.normalize(
        torch.randn(centres.shape, generator=g, dtype=D), dim=-1
    )
    stable, _ = _stable(mesh, x)
    pick = (stable & torch.isin(_vertex_of(mesh, x), folds)).nonzero()[:12, 0]
    assert pick.numel() >= 8
    q = x[pick]
    torch.autograd.gradcheck(
        lambda p: _direction(mesh, p), (q.clone().requires_grad_(),), atol=1e-6
    )
    torch.autograd.gradcheck(
        lambda p: facet.interpolated_normal_geometry(q, p, mesh.cells)[1],
        (mesh.points.clone().requires_grad_(),),
        atol=1e-6,
    )


def test_finite_gradients_above_the_flat_vertices_of_axis_aligned_faces():
    """Finite gradients, in the queries and the vertices, at queries straight out of
    every vertex of a cube along the outward axes of its faces (float64 and float32):
    there the direction from a flat vertex (a cone with no interior, whose corners are
    the face's normal and its antipode) is exactly a corner's antipode, where no
    parallel transport is unique, on rows the vertex rule discards."""
    mesh = _cube(2)
    p = mesh.points
    out = (p.abs() == 0.5).to(D) * p.sign()
    for dtype in (D, torch.float32):
        q = (p + 0.1 * out).to(dtype).clone().requires_grad_()
        pp = p.to(dtype).clone().requires_grad_()
        d, n = facet.interpolated_normal_geometry(q, pp, mesh.cells)
        assert int((_vertex_of(mesh, q.detach().to(D)) >= 0).sum()) == p.shape[0]
        (n.sum() + d.sum()).backward()
        assert torch.isfinite(n).all()
        assert torch.isfinite(q.grad).all() and torch.isfinite(pp.grad).all(), dtype


def _dimpled_small():
    """:func:`_dimpled` on the icosphere of one subdivision."""
    s = sphere_icosahedral.load(subdivisions=1)
    p = s.points.to(D)
    cells = _oriented(p, s.cells, lambda x: x).cells
    r = 1.0 - 0.3 * torch.exp(-((torch.arccos(p[:, 2].clamp(-1, 1)) / 0.6) ** 2))
    return Mesh(points=p * r[:, None] * AXES, cells=cells)


def _spike(half_angle=8.0, per_side=6, bulge=0.25):
    """A sharp pyramid of four curved sides (an apex of four patches, half-angle
    ``half_angle`` degrees, whose cone of normals is nearly a half-space) closed by a
    fan below; and its apex's index."""
    ring = []
    for q in range(4):
        c0 = torch.tensor(
            [math.cos(q * math.pi / 2), math.sin(q * math.pi / 2)], dtype=D
        )
        c1 = torch.tensor(
            [math.cos((q + 1) * math.pi / 2), math.sin((q + 1) * math.pi / 2)], dtype=D
        )
        for i in range(per_side):
            t = i / per_side
            ring.append(((1 - t) * c0 + t * c1) * (1 + bulge * math.sin(math.pi * t)))
    ring = torch.stack(ring)
    n = ring.shape[0]
    ring = ring * math.tan(math.radians(half_angle)) / ring.norm(dim=-1).max()
    pts = torch.cat(
        [
            torch.cat([ring, torch.zeros(n, 1, dtype=D)], -1),
            torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -0.2]], dtype=D),
        ]
    )
    i = torch.arange(n)
    j = (i + 1) % n
    cells = torch.cat(
        [
            torch.stack([i, j, torch.full_like(i, n)], -1),
            torch.stack([j, i, torch.full_like(i, n + 1)], -1),
        ]
    )
    return Mesh(points=pts, cells=cells), n


def test_continuous_inside_a_sharp_apex():
    """Inside the vertex region of a sharp apex of curved patches, where directions
    lie up to 90 degrees from the cells' normals, the direction steps by
    the sampling's scale along circles about the axis (no jump)."""
    mesh, apex = _spike()
    phi = torch.linspace(0, 2 * math.pi, 4001, dtype=D)
    for theta in (0.3, 0.7, 1.2):
        om = torch.stack(
            [
                math.sin(theta) * phi.cos(),
                math.sin(theta) * phi.sin(),
                torch.full_like(phi, math.cos(theta)),
            ],
            -1,
        )
        x = mesh.points[apex] + 0.05 * om
        key, tied = _feature(mesh, x)
        assert not tied.any() and ((key % 8) == 4).all()  # the apex's region
        step = (_direction(mesh, x)[1:] - _direction(mesh, x)[:-1]).norm(dim=-1)
        spacing = float((om[1] - om[0]).norm())
        assert float(step.max()) < 10 * spacing, theta


def test_constant_along_rays_from_vertices_down_to_the_wall():
    """At a vertex the direction depends only on the unit offset, so along a ray from
    the vertex it is the same at 1e-3 and at 1e-7 to 1e-6 (off the wall: the
    float64 queries' wall band is far below); likewise its rule is unchanged along a
    ray from an edge's midpoint."""
    mesh = _ellipsoid()
    g = torch.Generator().manual_seed(13)
    tilt = mesh.point_normals.to(D) + 0.3 * torch.randn(
        mesh.points.shape, generator=g, dtype=D
    )
    ray = torch.nn.functional.normalize(tilt, dim=-1)
    far = _direction(mesh, mesh.points + 1e-3 * ray)
    key = _feature(mesh, mesh.points + 1e-3 * ray)[0]
    for r in (1e-6, 5e-7, 1e-7):
        x = mesh.points + r * ray
        same = (_feature(mesh, x)[0] == key) & torch.isin(
            key % 8, torch.tensor([1, 2, 4])
        )
        assert int(same.sum()) > 10
        assert float((_direction(mesh, x) - far).norm(dim=-1)[same].max()) < 1e-8, r
    tri = mesh.points[mesh.cells]
    mid = 0.5 * (tri[:, 0] + tri[:, 1])
    out = torch.nn.functional.normalize(
        mesh.cell_normals.to(D) + 0.3 * torch.randn(mid.shape, generator=g, dtype=D),
        dim=-1,
    )
    ref = _direction(mesh, mid + 1e-3 * out)
    near = _direction(mesh, mid + 5e-7 * out)
    edge = torch.isin(_feature(mesh, mid + 5e-7 * out)[0] % 8, torch.tensor([3, 5, 6]))
    assert int(edge.sum()) > 10
    ### (the edge parameter moves along a tilted ray by O(1e-3))
    assert float((near - ref).norm(dim=-1)[edge].max()) < 1e-2


def _bits(a, b):
    """Whether two tensors (or ints) are equal bit for bit (``-0.0`` is not ``+0.0``)."""
    if not isinstance(a, torch.Tensor):
        return a == b
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.is_floating_point:
        a, b = a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    return torch.equal(a, b)


def _degenerate():
    """A cube with a border, a fold, coincident cells and cells of zero area (a
    repeated vertex, three collinear ones) attached: ``(points, cells)``."""
    cube = _cube(2)
    sheet = torch.tensor(
        [[0.5, 0.0, -0.25], [1.5, 0.0, -0.25], [1.5, 0.0, 0.25], [0.5, 0.0, 0.25]],
        dtype=D,
    )
    n0 = cube.points.shape[0]
    flap = torch.tensor([[0, 1, 2], [0, 2, 3]]) + n0
    spike = torch.tensor([[2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [2.5, 2.5, 2.5]], dtype=D)
    points = torch.cat([cube.points, sheet, spike])
    flat = torch.tensor([[n0 + 4, n0 + 5, n0 + 6], [n0 + 4, n0 + 4, n0 + 5]])
    cells = torch.cat([cube.cells, flap, flap[:, [0, 2, 1]], cube.cells[:3], flat])
    return points, cells


def test_finite_with_a_gradient_on_every_rule():
    """Finite outputs and finite gradients, in the queries and the vertices, on a
    surface with a border, a fold, coincident cells and cells of zero area (a
    repeated vertex, three collinear ones), in float64, float32 and half precision;
    and no queries give empty outputs."""
    points, cells = _degenerate()
    g = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(500, 3, generator=g, dtype=D) * 1.5, points + 1e-3])
    d, n = facet.interpolated_normal_geometry(x[:0], points, cells)
    assert d.shape == (0,) and n.shape == (0, 3)
    for dtype in (D, torch.float32, torch.bfloat16):
        q = x.to(dtype).clone().requires_grad_()
        p = points.to(dtype).clone().requires_grad_()
        d, n = facet.interpolated_normal_geometry(q, p, cells)
        assert torch.isfinite(d).all() and torch.isfinite(n).all()
        (n * torch.randn(n.shape, generator=g, dtype=D).to(dtype)).sum().backward()
        assert torch.isfinite(q.grad).all() and torch.isfinite(p.grad).all()


def _bitwise_case(name):
    """A surface and its queries for the comparison with the reference: a mesh of
    :data:`MESHES` or :data:`MESHES_2D`, the degenerate surface, a sharp apex of 48
    corners (more than the other surfaces' 6 to 9), with points off its cells, near
    its vertices and around its apex, or a cap with points around its border on both
    sides."""
    if name == "degenerate":
        points, cells = _degenerate()
        g = torch.Generator().manual_seed(1)
        x = torch.cat([torch.randn(800, 3, generator=g, dtype=D) * 1.5, points + 1e-3])
        return points, cells, x
    if name == "spike":
        mesh, apex = _spike(per_side=12)
        g = torch.Generator().manual_seed(2)
        around = mesh.points[apex] + 0.05 * torch.nn.functional.normalize(
            torch.randn(1000, 3, generator=g, dtype=D), dim=-1
        )
        x = torch.cat([_shell(mesh, 1500, seed=4), _near_vertices(mesh), around])
        return mesh.points, mesh.cells, x
    if name == "cap":
        mesh = _cap()
        x = torch.cat(
            [
                _shell(mesh, 1500, seed=4),
                _around(mesh, _border_vertices(mesh), seed=5, per=4, length=0.03),
            ]
        )
        return mesh.points, mesh.cells, x
    if name in MESHES_2D:
        mesh = MESHES_2D[name]()
        return mesh.points, mesh.cells, _shell_2d(mesh, 2000, seed=3, dmax=0.3)
    if name in ("pieces", "pieces_2d"):
        mesh, x = _pieces_case(3 if name == "pieces" else 2)
        return mesh.points, mesh.cells, x
    if name == "duplicated":
        mesh = _duplicated(_ellipsoid())
        return (
            mesh.points,
            mesh.cells,
            torch.cat([_shell(mesh, 2000, seed=3), _near_vertices(mesh)]),
        )
    mesh = MESHES[name]()
    return (
        mesh.points,
        mesh.cells,
        torch.cat([_shell(mesh, 2000, seed=3), _near_vertices(mesh)]),
    )


def _vertex_queries(points, cells, x, kernel="reference"):
    """Whether each query's direction reads a vertex row: its closest point, or the
    closest point of a piece in its blend, is a vertex of its closest cell."""
    features, pairs, (canon, _, _, idx, w), pair_search, _ = _closest_features(
        x, points, cells, kernel
    )
    hit = facet._vertex_of(canon, idx, w, features[3]) >= 0
    if pairs is not None:
        at = facet._vertex_of(canon, pair_search[0], pair_search[1], pairs[0][3]) >= 0
        hit = hit | (
            torch.zeros_like(x[:, 0]).index_add_(0, pairs[1], at.to(x.dtype)) > 0
        )
    return hit


def _against_reference(points, cells, x, device, kernel, vertex_grad=True):
    """Assert the live direction and the reference's agree on one surface (blended
    over its pieces): the distance bit for bit; the direction and its gradient in the
    queries bit for bit at the queries that read no vertex row, and to rounding at
    those that do (the reference builds each vertex's cone on its own, with exact
    rational signs); the tables bit for bit, in float64 and float32; and the
    gradients in the vertices to rounding (the two graphs add them in different
    orders)."""
    cot = torch.randn(x.shape, generator=torch.Generator().manual_seed(9), dtype=D)
    points, cells, x, cot = (
        points.to(device),
        cells.to(device),
        x.to(device),
        cot.to(device),
    )
    for dtype in (D, torch.float32):
        runs = []
        for impl, kw in ((facet, {}), (reference, dict(blend=True))):
            q = x.to(dtype).clone().requires_grad_()
            p = points.to(dtype).clone().requires_grad_()
            d, n = impl.interpolated_normal_geometry(q, p, cells, kernel=kernel, **kw)
            ((n * cot.to(dtype)).sum() + d.sum()).backward()
            runs.append((d, n, q.grad, p.grad))
        vertex = _vertex_queries(points.to(dtype), cells, x.to(dtype), kernel)
        eps = torch.finfo(dtype).eps
        for k, (a, b) in enumerate(zip(runs[0][:3], runs[1][:3])):
            part = (dtype, ("distance", "direction", "query grad")[k])
            if k == 0:
                assert _bits(a, b), part
                continue
            assert _bits(a[~vertex], b[~vertex]), part
            tol = (
                (8 if k == 1 else 1e5 if dtype == D else 1e3)
                * eps
                * max(float(b.abs().max()), 1.0)
            )
            assert float((a - b).abs().max()) <= tol, part
        if vertex_grad:
            a, b = runs[0][3], runs[1][3]
            tol = (1e5 if dtype == D else 1e3) * eps * float(b.abs().max())
            assert float((a - b).abs().max()) <= tol, dtype
        with torch.no_grad():
            pts = points.to(dtype)
            _, (canon, _, n64, _, _) = _searched(x.to(dtype), pts, cells, kernel)
            build = "_facet_tables" if x.shape[1] == 3 else "_segment_tables"
            live, frozen = (
                getattr(facet, build)(pts.double(), canon, n64),
                getattr(reference, build)(pts.double(), canon, n64),
            )
        for field in frozen._fields:
            assert _bits(getattr(live, field), getattr(frozen, field)), (dtype, field)


def test_corner_angles_give_the_references_bits_at_every_size():
    """The corner angles are the reference's bit for bit at every cell count from 1 to
    64 (on CPU ``atan2`` splits its input into vectorized blocks and a scalar tail,
    which can differ by an ulp, so the layout of its input matters)."""
    g = torch.Generator().manual_seed(0)
    for nf in range(1, 65):
        tri = torch.randn(nf, 3, 3, generator=g, dtype=D)
        assert _bits(facet._corner_angles(tri), reference._corner_angles(tri)), nf


def _small_surfaces(seed):
    """Three small surfaces of a seed: a star (an apex of alternating ridges), a wobbly
    bicone (two apexes of many corners) and a soup of random triangles (borders,
    non-manifold edges, high valence)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for n, wobble, ridge in ((5 + seed % 9, 0.0, 0.6), (9 + seed, 0.1, 0.0)):
        t = torch.arange(n, dtype=D) * 2 * math.pi / n
        r = 1 + wobble * torch.randn(n, generator=g, dtype=D)
        z = torch.where(torch.arange(n) % 2 == 0, 0.0, ridge).to(D)
        ring = torch.stack([r * t.cos(), r * t.sin(), z], -1)
        apexes = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=D)
        i = torch.arange(n)
        cells = torch.cat(
            [
                torch.stack([torch.full_like(i, n), i, (i + 1) % n], -1),
                torch.stack([torch.full_like(i, n + 1), (i + 1) % n, i], -1),
            ]
        )
        out.append((torch.cat([ring, apexes]), cells))
    nv, nf = 10 + seed, 50 + 3 * seed
    pts = torch.randn(nv, 3, generator=g, dtype=D)
    out.append(
        (pts, torch.stack([torch.randperm(nv, generator=g)[:3] for _ in range(nf)]))
    )
    return out


def _small_surface_queries(points, cells, seed):
    """Queries near a small surface's cells and around its vertices."""
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(300, 3, generator=g, dtype=D)
    f = torch.randint(0, cells.shape[0], (300,), generator=g)
    near = ((w / w.sum(-1, keepdim=True))[..., None] * points[cells][f]).sum(1)
    return torch.cat(
        [
            near + 0.05 * torch.randn(300, 3, generator=g, dtype=D),
            points.repeat(4, 1)
            + 1e-3 * torch.randn(4 * points.shape[0], 3, generator=g, dtype=D),
        ]
    )


@pytest.mark.slow  # a sweep of 30 surfaces
def test_bounded_rounds_give_the_reference_bitwise_on_small_surfaces():
    """As the reference comparison below, on 30 small surfaces of many sizes (one
    thread): a difference that depends on where a row falls shows on some of them."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for seed in range(10):
            for k, (points, cells) in enumerate(_small_surfaces(seed)):
                x = _small_surface_queries(points, cells, seed)
                ### (a soup's near-folds sum vertex gradients that cancel over many
                ### orders of magnitude, so there the two graphs' orders of addition
                ### differ beyond rounding of the result)
                _against_reference(
                    points, cells, x, "cpu", "reference", vertex_grad=k < 2
                )
    finally:
        torch.set_num_threads(threads)


#: The surfaces of the comparison with the reference.
BITWISE = [
    *MESHES,
    "degenerate",
    "spike",
    "cap",
    "duplicated",
    "pieces",
    "pieces_2d",
    *MESHES_2D,
]


@pytest.mark.parametrize(
    "name",
    [
        # the degenerate surface: the routine case
        n if n == "degenerate" else pytest.param(n, marks=pytest.mark.slow)
        for n in BITWISE
    ],
)
def test_bounded_rounds_give_the_reference_bitwise(name):
    """The direction with its corner sums one slot offset per round and its cones
    built at once for the call's vertices is the reference's (a padded table per
    vertex, each cone on its own) as :func:`_against_reference` states, on CPU (one
    thread); on several pieces, blended with the smooth direction's weights too. (On
    the cube's exactly coplanar cells the direction is not differentiable in the
    vertices: there three or more edges' planes meet at a corner, and its one-sided
    derivatives follow which two of them the construction reads, so the vertices'
    gradients are not compared there.)"""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        coplanar = name in ("cube", "degenerate")
        _against_reference(
            *_bitwise_case(name), "cpu", "reference", vertex_grad=not coplanar
        )
    finally:
        torch.set_num_threads(threads)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("kernel", ["reference", "fast"])
@pytest.mark.parametrize(
    "name",
    [
        # the cap (a border): the routine case
        n if n == "cap" else pytest.param(n, marks=pytest.mark.slow)
        for n in BITWISE
    ],
)
def test_bounded_rounds_give_the_reference_bitwise_on_cuda(name, kernel):
    """As on CPU, on CUDA with both searches (the vertices' gradient, which CUDA adds
    atomically in a varying order, is left out)."""
    _against_reference(*_bitwise_case(name), "cuda", kernel, vertex_grad=False)


@pytest.mark.cuda
@requires_cuda
def test_fast_tables_and_direction_give_the_references_bits_on_cuda(monkeypatch):
    """Where autograd records nothing, the fast kernel's corner normals, cones'
    orientation filter and tilts and direction (Triton) are the reference's bit for bit, in float64 and float32: on
    every surface of the comparison, on 30 small ones (apexes of many corners,
    borders, non-manifold edges, cones without an interior) and on the conditioning
    tests' (edge rows off their arcs, ties off the surface). Each kernel runs."""
    if geometry_fast.torch_libdevice() is None:
        pytest.skip(
            "no libdevice of torch's CUDA release: the direction takes the reference"
        )
    runs = dict.fromkeys(
        (
            "_interpolated_direction",
            "_corner_normals",
            "_cone_values",
            "_orientation_filter",
        ),
        0,
    )
    for name in runs:

        def counted(*args, _name=name, _fn=getattr(geometry_fast, name)):
            runs[_name] += 1
            return _fn(*args)

        monkeypatch.setattr(geometry_fast, name, counted)
    cases = [_bitwise_case(name) for name in BITWISE]
    for seed in range(10):
        for points, cells in _small_surfaces(seed):
            cases.append((points, cells, _small_surface_queries(points, cells, seed)))
    ### (the conditioning tests' surfaces: edge rows off their arcs, and ties off the
    ### surface at the queries' terms and at the pieces')
    p, c, normal = _tilted_grid()
    cases.append((p, c, _over_edges(p, c, normal)))
    pb, cb = _bowl(0.1)
    x = _across_medial_plane(pb, cb, 64 + 3 * 8 + 4, 2 * 8 + 4, span=1e-12)
    pp, cp = _plate(float(x[:, 2].mean()) + 0.048)
    cases += [(pb, cb, x), (torch.cat([pb, pp]), torch.cat([cb, cp + pb.shape[0]]), x)]
    with torch.no_grad():
        for points, cells, x in cases:
            pts, cells, x = points.cuda(), cells.cuda(), x.cuda()
            for dtype in (D, torch.float32):
                q, p = x.to(dtype), pts.to(dtype)
                ref = facet.interpolated_normal_geometry(
                    q, p, cells, kernel="reference"
                )
                fast = facet.interpolated_normal_geometry(q, p, cells, kernel="fast")
                assert _bits(ref[0], fast[0]) and _bits(ref[1], fast[1]), dtype
                if x.shape[1] == 3:
                    _, (canon, _, n64, _, _) = _searched(q, p, cells)
                    live, frozen = (
                        facet._facet_tables(
                            p.double(), canon, n64, torch.unique(canon), kernel=k
                        )
                        for k in ("fast", "reference")
                    )
                    for name, part in zip(frozen._fields, frozen):
                        if name == "cones":
                            for k, (a, b) in enumerate(zip(live.cones, part)):
                                assert _bits(a, b), (name, k)
                        else:
                            assert _bits(getattr(live, name), part), name
    assert all(runs.values()), runs


def _full_build(query_points, points, cells, kernel="reference"):
    """``interpolated_normal_geometry`` with every cell of the surface reached: its
    own steps, with the tables built over all the cells and all the vertices
    (gathered as the reached ones are, so autograd sums the vertices' gradient
    contributions in the same grouping)."""
    features, pairs, (canon, parity, n64, idx, weights), pair_search, ties = (
        _closest_features(query_points, points, cells, kernel)
    )
    d, u = geometry._signed_geometry(*features)
    tied, on_wall = features[3], features[7]
    n_q = idx.shape[0]
    of_row, wall = torch.arange(n_q, device=idx.device), on_wall
    if pairs is not None:
        of_row, wall = torch.cat([of_row, pairs[1]]), torch.cat([wall, pairs[0][7]])
    tie_row, tie_cell, tie_w = (t[~wall[ties[0]]] for t in ties)
    tie_x = query_points[of_row[tie_row]]
    no = torch.zeros_like(tie_row, dtype=torch.bool)
    tie_u = geometry._signed_geometry(
        *geometry._rebuilt_features(
            tie_x, points.to(tie_x.dtype), canon, parity, n64, tie_cell, no,
            torch.zeros_like(tie_x), torch.ones_like(tie_x[:, 0]), no, tie_w,
        )
    )[1]  # fmt: skip
    closest = torch.cat([idx, *([] if pairs is None else [pair_search[0]]), tie_cell])
    every = torch.arange(points.shape[0])
    n64, closest = facet._first_copies(canon, parity, n64, closest)
    n_rows = of_row.shape[0]
    idx, pair_idx, tie_idx = closest[:n_q], closest[n_q:n_rows], closest[n_rows:]
    pts = points.to(query_points.dtype).double()[every]
    if query_points.shape[-1] == 3:
        rows = [(idx, weights, tied), (tie_idx, tie_w, no)]
        if pairs is not None:
            rows.append((pair_idx, pair_search[1], pairs[0][3]))
        at = torch.cat([facet._vertex_of(canon, *r) for r in rows])
        tables, direction = (
            facet._facet_tables(pts, canon, n64, torch.unique(at[at >= 0])),
            facet._interpolated_direction,
        )
    else:
        tables, direction = (
            facet._segment_tables(pts, canon, n64),
            facet._segment_direction,
        )
    x = query_points.double()
    n = direction(
        torch.cat([x, x[of_row[tie_row]]]), pts, canon, torch.cat([idx, tie_idx]),
        torch.cat([weights, tie_w]), torch.cat([tied, no]), torch.cat([on_wall, no]),
        torch.cat([u.double(), tie_u.double()]), tables,
    )  # fmt: skip
    at_tie = geometry._grouped_min_norm(tie_row, n[n_q:].detach(), n_rows)
    n = torch.where((tied & ~on_wall)[:, None], at_tie[:n_q], n[:n_q])
    if pairs is not None:
        pair_features, pq, pp, nearest = pairs
        d_k, u_k = geometry._signed_geometry(*pair_features)
        n_k = direction(
            x[pq], pts, canon, pair_idx, pair_search[1], pair_features[3], pair_features[7], u_k.double(), tables
        )  # fmt: skip
        n_k = torch.where(
            (pair_features[3] & ~pair_features[7])[:, None], at_tie[n_q:], n_k
        )
        n = geometry._blend_pieces(d, n, tied, d_k, n_k, pq, pp, nearest)
    return d, n.to(query_points.dtype)


def _patch_case():
    """A fine ellipsoid (5,120 cells) and queries near a small patch of it, whose
    reached cells are a small part of the surface."""
    mesh = _ellipsoid(4)
    x = _shell(mesh, 3000, seed=3)
    x = x[(x - torch.tensor([2.0, 0.0, 0.0], dtype=D)).norm(dim=-1) < 0.5]
    return mesh.points, mesh.cells, x


#: The surfaces of the comparison with the full build: closed and open (the
#: degenerate surface's flap, a cap's border), a cube, coincident copies, several
#: pieces, polylines (one and several pieces) and a small reached part of a fine
#: surface.
REACHED = [
    "ellipsoid",
    "cube",
    "dimpled",
    "degenerate",
    "duplicated",
    "spike",
    "cap",
    "pieces",
    "pieces_2d",
    "wobbly",
    "airfoil",
    "patch",
]


def _vector_angles(monkeypatch):
    """Put every corner angle on torch's vectorized CPU ``atan2``: each call's cells
    padded by 64 unit triangles, so the scalar loop that takes a call's last few
    elements (an ulp off the vectorized one on some inputs) takes only the padding
    (one thread, fewer than 32,768 cells: one chunk)."""
    angles = facet._corner_angles

    def padded(tri):
        pad = torch.eye(3, dtype=tri.dtype, device=tri.device).expand(64, 3, 3)
        return angles(torch.cat([tri, pad]))[: tri.shape[0]]

    monkeypatch.setattr(facet, "_corner_angles", padded)


def _reached_runs(name, rows, dtype, device="cpu", kernel="reference"):
    """The distance, direction and their gradients in the queries and the vertices
    of the live build and of :func:`_full_build`, for the queries ``rows`` of a
    surface of :data:`REACHED` (in three dimensions some of all its queries read
    vertex rows)."""
    points, cells, x = _patch_case() if name == "patch" else _bitwise_case(name)
    if x.shape[1] == 3 and rows == slice(None):
        assert bool(_vertex_queries(points, cells, x).any())  # (vertex rows among them)
    cot = torch.randn(x.shape, generator=torch.Generator().manual_seed(9), dtype=D)
    points, cells, x, cot = (t.to(device) for t in (points, cells, x[rows], cot[rows]))
    runs = []
    for build in (facet.interpolated_normal_geometry, _full_build):
        q = x.to(dtype).clone().requires_grad_()
        p = points.to(dtype).clone().requires_grad_()
        d, n = build(q, p, cells, kernel=kernel)
        ((n * cot.to(dtype)).sum() + d.sum()).backward()
        runs.append((d, n, q.grad, p.grad))
    return runs


#: The parts of :func:`_reached_runs`' runs.
_PARTS = ("distance", "direction", "query grad", "vertex grad")


@pytest.mark.parametrize(
    "name",
    [
        # the patch (a small reached part of a fine surface): the routine case
        n if n == "patch" else pytest.param(n, marks=pytest.mark.slow)
        for n in REACHED
    ],
)
def test_the_reached_cells_tables_give_the_full_builds_bits(name, monkeypatch):
    """The tables built on the cells the queries reach (the cells at each closest
    cell's vertices) give the distance, the direction and their gradients in the
    queries and in the vertices of the tables built on every cell, bit for bit
    (``-0.0`` is not ``+0.0``), for all the queries and for a few of them (a smaller
    reached part), in float64 and float32, on CPU (one thread), with every corner
    angle on the vectorized ``atan2`` (:func:`_vector_angles`); and as shipped, where
    an angle's last bit can follow its place in the call, within 8 ulps of the
    largest value of each part."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for rows in (slice(None), slice(0, 40)):
            for dtype in (D, torch.float32):
                runs = _reached_runs(name, rows, dtype)
                for part, a, b in zip(_PARTS, *runs):
                    a, b = a.detach(), b.detach()
                    tol = 8 * torch.finfo(dtype).eps * float(b.abs().max())
                    assert float((a - b).abs().max()) <= tol, (rows, dtype, part)
                with monkeypatch.context() as m:
                    _vector_angles(m)
                    runs = _reached_runs(name, rows, dtype)
                for part, a, b in zip(_PARTS, *runs):
                    assert _bits(a, b), (rows, dtype, part)
    finally:
        torch.set_num_threads(threads)
    if name == "patch":
        points, cells, x = _patch_case()
        _, (canon, _, _, idx, _) = _searched(x, points, cells)
        reached = facet._reached_cells(canon, idx, points.shape[0])
        assert 4 * reached.numel() < canon.shape[0]


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("kernel", ["reference", "fast"])
@pytest.mark.parametrize(
    "name",
    [
        # the patch: the routine case
        n if n == "patch" else pytest.param(n, marks=pytest.mark.slow)
        for n in REACHED
    ],
)
def test_the_reached_cells_tables_give_the_full_builds_bits_on_cuda(name, kernel):
    """As on CPU, on CUDA with both searches and the angles as shipped (CUDA's
    elementwise kernels give every element the same arithmetic wherever it falls):
    the distance, the direction and their gradients in the queries bit for bit (the
    vertices' gradient, which CUDA adds atomically in a varying order, is left
    out)."""
    for rows in (slice(None), slice(0, 40)):
        for dtype in (D, torch.float32):
            runs = _reached_runs(name, rows, dtype, "cuda", kernel)
            for part, a, b in list(zip(_PARTS, *runs))[:3]:
                assert _bits(a, b), (rows, dtype, part)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("name", ["ellipsoid", "wobbly", "pieces", "pieces_2d"])
def test_fast_search_matches_the_reference_on_cuda(name):
    """On CUDA the reference gives the same bits run to run, the fast search gives
    the reference's direction bitwise, and both agree with the CPU's, in three
    dimensions and in two; on several pieces, blended with the smooth direction."""
    if name == "ellipsoid":
        mesh = _ellipsoid(3)
        x = _shell(mesh, 4000, seed=11)
    elif name == "wobbly":
        mesh = _wobbly()
        x = _shell_2d(mesh, 4000, seed=11)
    else:
        mesh, x = _pieces_case(3 if name == "pieces" else 2)
    pts, cells = mesh.points.cuda(), mesh.cells.cuda()
    for dtype in (D, torch.float32):
        q = x.to(dtype).cuda()
        ref = facet.interpolated_normal_geometry(
            q, pts.to(dtype), cells, kernel="reference"
        )
        fast = facet.interpolated_normal_geometry(
            q, pts.to(dtype), cells, kernel="fast"
        )
        again = facet.interpolated_normal_geometry(
            q, pts.to(dtype), cells, kernel="reference"
        )
        assert torch.equal(ref[1], again[1]), dtype  # the same bits run to run
        assert torch.equal(ref[0], fast[0]) and torch.equal(ref[1], fast[1]), dtype
    cpu = _direction(mesh, x)
    gpu = facet.interpolated_normal_geometry(x.cuda(), pts, cells)[1].cpu()
    assert float((cpu - gpu).norm(dim=-1).max()) < 1e-12


def _model(dim=3, **kw):
    torch.manual_seed(0)
    return (
        ISLA(
            output_schema={
                "p": {"rank": 0},
                "v": {"rank": 1},
                "a": {"rank": 1, "parity": "odd"},
            },
            boundary_schemas={"wall": {}},
            global_schema={"g": {"rank": 1}},
            hidden=32,
            n_layers=2,
            n_slices=8,
            interior=True,
            n_spatial_dims=dim,
            **kw,
        )
        .double()
        .eval()
    )


def _model_case(dim):
    """A boundary, queries and a global direction in ``dim`` dimensions."""
    if dim == 3:
        mesh = _ellipsoid()
        return mesh, _shell(mesh, 300, seed=5), torch.tensor([1.0, 0.2, -0.1], dtype=D)
    mesh = _wobbly()
    return (
        mesh,
        _shell_2d(mesh, 300, seed=5, dmax=0.3),
        torch.tensor([1.0, 0.2], dtype=D),
    )


def _closest_point_blend(monkeypatch):
    """Make the model read the blend of the pieces' closest-point directions (the
    helper ``smooth_boundary_geometry``) in place of their interpolated normals."""
    from physicsnemo.experimental.models.isla import model as isla_model

    def blend(q, points, cells, kernel="reference", prepared=None):
        return smooth_boundary_geometry(
            q, points, cells, kernel=kernel, prepared=prepared
        )

    monkeypatch.setattr(isla_model, "interpolated_normal_geometry", blend)


def _forward_backward(m, x, inputs):
    """``m``'s training forward and backward at the points ``x``: finite outputs and
    gradients."""
    q = x.clone().requires_grad_()
    m.train()
    res = outputs(m(prediction_points=q, **inputs))
    sum(t.square().sum() for t in res.values()).backward()
    assert all(torch.isfinite(t).all() for t in res.values())
    assert torch.isfinite(q.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize("dim", [3, 2])
def test_model_reads_the_interpolated_normals(dim, monkeypatch):
    """On one piece the model's direction is the interpolated normals': the
    closest-point direction in their place changes the forward; and the model runs
    forward and backward, finite."""
    mesh, x, drv = _model_case(dim)
    inputs = dict(boundary_meshes={"wall": mesh}, global_data={"g": drv})

    def run(m):
        with torch.no_grad():
            return outputs(m(prediction_points=x, **inputs))

    base = run(_model(dim))
    with monkeypatch.context() as mp:
        _closest_point_blend(mp)
        closest = run(_model(dim))
    assert any(not torch.equal(closest[k], base[k]) for k in base)
    _forward_backward(_model(dim), x, inputs)


@pytest.mark.parametrize("dim", [3, 2])
def test_model_reads_the_interpolated_normals_in_the_smooth_blend(dim, monkeypatch):
    """On several pieces the model reads the composed direction once per forward
    (each piece's interpolated normal, the smooth weights), which differs from the
    blend of the closest-point directions in the forward; finite."""
    from physicsnemo.experimental.models.isla import model as isla_model

    mesh, x = _pieces_case(dim, n=200)
    drv = torch.tensor([1.0, 0.2, -0.1][:dim], dtype=D)
    inputs = dict(
        boundary_meshes={"wall": mesh}, global_data={"g": drv}, prediction_points=x
    )
    calls = []
    inner = isla_model.interpolated_normal_geometry

    def spy(*a, **kw):
        calls.append(kw)
        return inner(*a, **kw)

    monkeypatch.setattr(isla_model, "interpolated_normal_geometry", spy)
    with torch.no_grad():
        b = outputs(_model(dim)(**inputs))
    assert len(calls) == 1
    _closest_point_blend(monkeypatch)
    with torch.no_grad():
        a = outputs(_model(dim)(**inputs))
    assert any(not torch.equal(a[k], b[k]) for k in a)
    assert all(torch.isfinite(t).all() for t in b.values())


def test_model_interpolated_normals_with_the_gain_and_the_carried_vectors_acting(
    monkeypatch,
):
    """With the zero-initialized maps of the output gain and the carried vectors
    perturbed (so that both act), the closest-point direction in place of the
    interpolated normals changes the forward; the model runs forward and backward,
    finite."""
    mesh, x, drv = _model_case(3)
    inputs = dict(boundary_meshes={"wall": mesh}, global_data={"g": drv})
    m = _model()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g, dtype=p.dtype))

    def run():
        with torch.no_grad():
            return outputs(m(prediction_points=x, **inputs))

    base = run()
    with monkeypatch.context() as mp:
        _closest_point_blend(mp)
        closest = run()
    assert any(not _bits(closest[k], base[k]) for k in base)
    _forward_backward(m, x, inputs)


@pytest.mark.parametrize("pieces", [False, True], ids=["one_piece", "pieces"])
def test_model_covariance_with_the_interpolated_normals(pieces):
    """With the interpolated normals the interior model keeps its contracts: rotation and
    reflection covariance (odd outputs with the extra sign), translation and
    geometric-scale invariance (with the direct read, theta 0: the forest's clusters
    are covariant only approximately on a curved body), on one piece and on three
    (in the smooth direction's blend)."""
    if not pieces:
        mesh = _ellipsoid()
        x = _shell(mesh, 200, seed=12)
    else:
        mesh, x = _pieces_case(3, n=200)
    drv = torch.tensor([1.0, 0.2, -0.1], dtype=D)
    m = live(_model(tree_read_theta=0.0))

    def call(R, t, k):
        cells = mesh.cells[:, [0, 2, 1]] if torch.det(R) < 0 else mesh.cells
        moved = Mesh(points=k * mesh.points @ R.T + t, cells=cells)
        with torch.no_grad():
            return outputs(
                m(
                    boundary_meshes={"wall": moved},
                    prediction_points=k * x @ R.T + t,
                    global_data={"g": drv @ R.T},
                )
            )

    eye = torch.eye(3, dtype=D)
    base = call(eye, torch.zeros(3, dtype=D), 1.0)
    for improper in (False, True):
        R = orthogonal(3, 4, improper)
        out = call(R, torch.tensor([2.0, -5.0, 1.0], dtype=D), 2.5)
        sign = -1.0 if improper else 1.0
        assert torch.allclose(out["p"], base["p"], atol=1e-9, rtol=0.0), improper
        assert torch.allclose(out["v"], base["v"] @ R.T, atol=1e-9, rtol=0.0), improper
        assert torch.allclose(out["a"], sign * base["a"] @ R.T, atol=1e-9, rtol=0.0)


### Conditioning: a renumbering of the same surface, a one-ulp move of one vertex and a
### rotation mapped back move the direction by rounding only, where rounding decides
### which rule a query takes (the search certifies the distance, not the feature).


@pytest.fixture(params=DEVICES)
def device(request, monkeypatch):
    """The device of a conditioning test: the CPU, or CUDA, where :func:`_direction`
    takes the fast kernel and its Triton direction must run."""
    runs = []
    if request.param == "cuda":
        if geometry_fast.torch_libdevice() is None:
            pytest.skip(
                "no libdevice of torch's CUDA release: the direction takes the reference"
            )
        fast = geometry_fast._interpolated_direction

        def counted(*a):
            ### (counted once it returns: a kernel that raises falls back and warns)
            out = fast(*a)
            runs.append(1)
            return out

        monkeypatch.setattr(geometry_fast, "_interpolated_direction", counted)
    yield request.param
    assert runs or request.param == "cpu", "the fast direction did not run"


def _renumbered(p, c, seed):
    """The same surface with its points and cells permuted and each cell's vertex
    list turned."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p.shape[0], generator=g)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel())
    c2 = inv[c][torch.randperm(c.shape[0], generator=g)]
    turn = torch.randint(0, c.shape[1], (c.shape[0],), generator=g)
    return p[perm], c2.gather(
        1, (torch.arange(c.shape[1])[None] + turn[:, None]) % c.shape[1]
    )


def _rotation(axis=(0.3, 0.5, 0.81), degrees=37.0):
    a = torch.nn.functional.normalize(torch.tensor(axis, dtype=D), dim=0)
    k = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=D)
    return torch.linalg.matrix_exp(k * math.radians(degrees))


def _moves(x, p, c, vertex, axis, device="cpu"):
    """The largest change of the direction under 8 renumberings, a one-ulp move of
    ``vertex``'s coordinate ``axis`` (same numbering) and a 37-degree rotation mapped
    back."""

    def n(x, p, c):
        return _direction(Mesh(points=p, cells=c), x, device)

    n0 = n(x, p, c)
    renumber = max(
        float((n(x, *_renumbered(p, c, s)) - n0).norm(dim=-1).max())
        for s in range(1, 9)
    )
    p2 = p.clone()
    p2[vertex, axis] = torch.nextafter(
        p2[vertex, axis], torch.tensor(math.inf, dtype=D)
    )
    ulp = float((n(x, p2, c) - n0).norm(dim=-1).max())
    r = _rotation()
    rotated = float((n(x @ r.T, p @ r.T, c) @ r - n0).norm(dim=-1).max())
    return renumber, ulp, rotated


def _folded_vertex(seed=1):
    """Vertex 0 on the fold line of a sheet folded flat, its layers about 1e-6
    apart."""
    g = torch.Generator().manual_seed(seed)
    p = torch.tensor(
        [[0, 0, 0], [-1, 0.3, 0], [1, 0.3, 0], [0.2, 1, 0], [-0.3, 0.8, 0]], dtype=D
    )
    p[:, 2] += 1e-6 * torch.rand(5, generator=g, dtype=D)
    return p, torch.tensor([[0, 1, 3], [0, 3, 2], [0, 2, 4], [0, 4, 1]])


def _tilted_grid(n=12, seed=0):
    """A flat grid in a random plane, and its plane's normal."""
    g = torch.Generator().manual_seed(seed)
    xs = torch.linspace(-1, 1, n + 1, dtype=D)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    q = torch.stack([gx, gy, torch.zeros_like(gx)], -1).reshape(-1, 3)
    r = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=D))[0]
    i = torch.arange(n)
    ii, jj = torch.meshgrid(i, i, indexing="ij")
    a = (ii * (n + 1) + jj).reshape(-1)
    b, cc = a + 1, a + n + 1
    c = torch.cat([torch.stack([a, cc, cc + 1], 1), torch.stack([a, cc + 1, b], 1)])
    return q @ r.T, c, r[:, 2]


def _over_edges(p, c, normal, height=3.0, lateral=1e-7, seed=6):
    """Queries at ``height`` over random points of the grid's edges, moved off them in
    the plane by up to ``lateral``: over a cell, but within the search's band of its
    edge."""
    g = torch.Generator().manual_seed(seed)
    e = torch.cat([c[:, [0, 1]], c[:, [1, 2]], c[:, [2, 0]]]).repeat(4, 1)
    a, b = p[e[:, 0]], p[e[:, 1]]
    t = torch.rand(e.shape[0], 1, generator=g, dtype=D)
    side = torch.nn.functional.normalize(
        torch.linalg.cross(b - a, normal.expand_as(a)), dim=-1
    )
    off = (torch.rand(e.shape[0], 1, generator=g, dtype=D) - 0.5) * 2 * lateral
    return a + t * (b - a) + off * side + height * normal


def test_a_fold_vertex_is_independent_of_the_numbering_and_the_pose(device):
    """At a vertex of fold edges (a sheet folded flat) the vertex rule over the cone,
    decided by exact orientations, moves the direction by rounding only."""
    p, c = _folded_vertex()
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4000, 3, generator=g, dtype=D) * 0.3 + torch.tensor(
        [0, -1.0, 0], dtype=D
    )
    assert max(_moves(x, p, c, vertex=3, axis=2, device=device)) < 1e-12


def test_the_edge_rule_off_its_arc_is_independent_of_the_pose(device):
    """Over a flat grid, within the search's band of an edge (it certifies the
    distance, not the feature), a query's closest feature is a cell or the edge by
    rounding. On the edge omega lies off the edge's arc (of length zero), and the
    rule's value is the arc end's, the cell's own, so the direction does not follow
    the feature (omega turned by the end's tilt moved it by 2.4e-8)."""
    p, c, normal = _tilted_grid()
    x = _over_edges(p, c, normal)
    assert max(_moves(x, p, c, vertex=30, axis=2, device=device)) < 1e-12


def test_the_two_dimensional_rule_off_its_arc_is_independent_of_the_pose():
    """The two-dimensional form: over a straight polyline, within the search's band of
    a vertex, a query takes the vertex or a segment by rounding; at the vertex omega
    is off the arc (of length zero) and the value is the arc end's, the segment's own
    normal (omega turned by the end's tilt moved it by 2.4e-8)."""
    g = torch.Generator().manual_seed(2)
    th = 0.7123
    d = torch.tensor([math.cos(th), math.sin(th)], dtype=D)
    normal = torch.stack([-d[1], d[0]])
    p = torch.linspace(-1, 1, 13, dtype=D)[:, None] * d
    c = torch.stack([torch.arange(12), torch.arange(1, 13)], 1)
    k = torch.randint(1, 12, (4000,), generator=g)
    t = (torch.rand(4000, generator=g, dtype=D) - 0.5)[:, None]
    x = p[k] + t * 2e-7 * d + 3.0 * normal
    a = math.radians(37)
    r = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=D)
    n0 = _direction(Mesh(points=p, cells=c), x)
    n1 = _direction(Mesh(points=p @ r.T, cells=c), x @ r.T) @ r
    assert float((n1 - n0).norm(dim=-1).max()) < 1e-12


def test_a_flat_sheet_s_border_keeps_the_closest_point_direction(device):
    """At a flat open sheet every tilt is zero: on its border edges and at its border
    vertices (cones that are lunes, with no point) the direction is omega, the
    closest-point direction, as inside it (the edge rule reads omega at the arc's end
    only off the arc, so it never projects a border vertex's omega there)."""
    p, c, _ = _tilted_grid(n=6, seed=3)
    g = torch.Generator().manual_seed(4)
    x = torch.rand(5000, 3, generator=g, dtype=D) * 3 - 1.5
    n = _direction(Mesh(points=p, cells=c), x, device)
    _, u = geometry._signed_geometry(*_closest_features(x, p, c)[0])
    assert float((n - u).norm(dim=-1).max()) < 1e-12


def _bowl(k, n=8):
    """A grid over the unit square lifted to ``z = k |(x, y) - (0.43, 0.57)|^2``: from
    above, its axis edges are concave, between cells whose normals differ by about
    ``k / n``."""
    xs = torch.linspace(0, 1, n + 1, dtype=D)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    p = torch.stack([gx, gy, k * ((gx - 0.43) ** 2 + (gy - 0.57) ** 2)], -1)
    i = torch.arange(n)
    ii, jj = torch.meshgrid(i, i, indexing="ij")
    a = (ii * (n + 1) + jj).reshape(-1)
    b, cc = a + 1, a + n + 1
    c = torch.cat([torch.stack([a, cc, cc + 1], 1), torch.stack([a, cc + 1, b], 1)])
    return p.reshape(-1, 3), c


def _across_medial_plane(p, c, f, g, height=0.05, s=0.37, span=1e-8, n=4001):
    """Queries on a line across the medial plane of the concave edge of cells ``f``
    and ``g``, at ``height`` over the point at ``s`` along it, moved along ``n_f -
    n_g`` by up to ``+-span``."""
    shared = [v for v in c[f].tolist() if v in c[g].tolist()]
    a, b = p[shared[0]], p[shared[1]]

    def normal(k):
        t = p[c[k]]
        return torch.nn.functional.normalize(
            torch.linalg.cross(t[1] - t[0], t[2] - t[0]), dim=0
        )

    bis = torch.nn.functional.normalize(normal(f) + normal(g), dim=0)
    across = torch.nn.functional.normalize(normal(f) - normal(g), dim=0)
    t = torch.linspace(-span, span, n, dtype=D)
    return a + s * (b - a) + height * bis + t[:, None] * across


@pytest.mark.parametrize("k", [1e-1, 1e-2, 1e-3])
def test_the_direction_is_continuous_across_the_tie_band_s_edge(k, device):
    """On a line across the medial plane of a concave edge between nearly coplanar
    cells the search ties within its band. The tie takes the least-norm point of the
    tied cells' own interpolated normals at their closest points, so the direction
    steps at the band's edge by at most their spread, the difference of the values
    beside the band on its two sides, O(k^2) (the least-norm point of their face
    normals stepped by O(k): 3.3e-3 at k = 0.1, against a spread of 2.6e-4)."""
    p, c = _bowl(k)
    f, g = 64 + 3 * 8 + 4, 2 * 8 + 4  # the axis edge between squares (3, 4) and (2, 4)
    x = _across_medial_plane(p, c, f, g, span=1e-10 if k < 1e-1 else 1e-12)
    tied = _closest_features(x, p, c)[0][3]
    ### (the line crosses the band's edges)
    assert bool(tied.any()) and not bool(tied.all())
    n = _direction(Mesh(points=p, cells=c), x, device)
    step = float((n[1:] - n[:-1]).norm(dim=-1).max())
    assert step <= float((n[0] - n[-1]).norm())


def _plate(z, lo=-1.0, hi=2.0):
    """A square at height ``z`` over ``[lo, hi]^2``, facing down."""
    p = torch.tensor([[lo, lo, z], [hi, lo, z], [hi, hi, z], [lo, hi, z]], dtype=D)
    return p, torch.tensor([[0, 2, 1], [0, 3, 2]])


@pytest.mark.parametrize("gap", [0.048, 0.0499])
def test_the_direction_is_continuous_across_a_piece_s_tie_band_s_edge(gap, device):
    """The tie band of the test above as a piece's term: the queries' nearest piece
    is a flat plate ``gap`` above them, so the bowl's tie is its pair's, not theirs.
    The pair's term takes the same least-norm point, so the direction steps by at
    most the spread (the least-norm point of the face normals stepped by 1.3e-3 at a
    gap of 0.048, against a spread of 1.0e-4)."""
    pb, cb = _bowl(0.1)
    x = _across_medial_plane(pb, cb, 64 + 3 * 8 + 4, 2 * 8 + 4, span=1e-12)
    pp, cp = _plate(float(x[:, 2].mean()) + gap)
    p, c = torch.cat([pb, pp]), torch.cat([cb, cp + pb.shape[0]])
    features, pairs = _closest_features(x, p, c)[:2]
    ### (only the pairs' terms tie, and the line crosses their band's edges)
    assert not bool(features[3].any())
    pair_tied = pairs[0][3]
    assert bool(pair_tied.any()) and not bool(pair_tied.all())
    n = _direction(Mesh(points=p, cells=c), x, device)
    step = float((n[1:] - n[:-1]).norm(dim=-1).max())
    assert step <= float((n[0] - n[-1]).norm())


#: (dyadic: the crease below stays exactly straight when moved by it)
_ORIGIN = torch.tensor([0.375, 0.25, 0.125], dtype=D)


def _crease(open_degrees, bend=0.0):
    """A vertex (0) on a straight crease along y (neighbours 1 and 4 exactly
    opposite), between side A (z = 0, toward +x) and side B, ``open_degrees`` from A
    about y; ``bend`` moves one neighbour of each side off its side's plane."""
    t = math.radians(180 - open_degrees)
    out = torch.tensor([-math.cos(t), 0, -math.sin(t)], dtype=D)
    y = torch.tensor([0, 1.0, 0], dtype=D)
    p = torch.stack([
        torch.zeros(3, dtype=D), y, torch.tensor([1, 0.6, bend], dtype=D), torch.tensor([1, -0.4, 0], dtype=D), -y,
        out - 0.5 * y, out + 0.5 * y - 0.7 * bend * torch.linalg.cross(out, y),
    ])  # fmt: skip
    c = torch.tensor([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 6], [0, 6, 1]])
    return p + _ORIGIN, c


def _crease_queries(open_degrees, n=200, seed=0):
    """Queries outside the crease, between its sides' outward normals, in its
    vertex's normal plane."""
    g = torch.Generator().manual_seed(seed)
    span = math.radians(180 - open_degrees)
    ph = 0.02 + (span - 0.04) * torch.rand(n, generator=g, dtype=D)
    r = 0.2 + 0.3 * torch.rand(n, generator=g, dtype=D)
    zero = torch.zeros(n, dtype=D)
    return _ORIGIN + torch.stack([-r * torch.sin(ph), zero, r * torch.cos(ph)], 1)


@pytest.mark.xfail(
    reason="stated limit: a vertex on a straight crease whose sides are not flat has a "
    "cone with no interior, whose two crease edges' limits differ and tie in its plane",
    strict=True,
)
def test_a_straight_crease_with_bent_sides_steps_across_its_vertex_s_normal_plane(
    device,
):
    """A vertex on an exactly straight crease whose sides are not flat has a cone with
    no interior, the crease's normal plane. Queries exactly in that plane have the
    vertex as their one closest point (no tie); the rule takes the crease edge with
    the largest omega . e, where the two tie at exactly 0, so the edges' order (the
    numbering) picks one, and their limits differ by the sides' bend (1.8e-3 at 120
    degrees with a bend of 0.05): a stated limit of the vertex rule."""
    p, c = _crease(120.0, bend=0.05)
    x = _crease_queries(120.0)
    renumber, _, _ = _moves(x, p, c, vertex=1, axis=0, device=device)
    assert renumber < 1e-12


def _prepared_case(name):
    """A surface, its queries and their dtype for the prepared-surface test: an
    icosphere (float32, float64, float16), with repeated cells, with opposite-parity
    copies (a sheet), with zero-area cells (one covered by the surface and left out,
    one off it; the covered one alone, also with repeated cells), two spheres (two pieces, also with repeated cells), unwelded
    duplicate vertices with rotated cells, one cell, a torus, a fan of 96 cells around
    one vertex (each query above it has 96 candidates, more than the search's 64
    slots), a sphere whose poles join 96 cells each, with its queries in three bands
    of latitude, so that the middle chunk reaches no pole (its own tables take rounds
    of 6 cells where the whole surface's take 96), a circle, two circles, and a circle
    with repeated segments (bfloat16)."""
    g = torch.Generator().manual_seed(0)
    s = sphere_icosahedral.load(radius=1.0, subdivisions=2)
    p3, c3 = s.points.double(), s.cells
    n = p3.shape[0]
    q3 = torch.cat(
        [0.7 * randn(400, 3, generator=g), p3[:50], p3[c3[:50]].mean(1) * 1.0001]
    )
    p2 = torch.cat([p3, 0.4 * p3 + 0.1])
    c2 = torch.cat([c3, c3.flip(-1) + n])
    far = torch.tensor([[3.0, 0.0, 0.0], [3.5, 0.2, 0.1]], dtype=D)
    flat = torch.tensor([[c3[0, 0], c3[0, 1], c3[0, 1]], [n, n + 1, n + 1]])
    pd, cd = torch.cat([p3, p3]), c3.clone()
    cd[::2] += n
    t = torus.load(n_major=24, n_minor=12)
    ring = torch.stack(
        [torch.cos(a := torch.arange(64, dtype=D) * (2 * math.pi / 64)), torch.sin(a)],
        -1,
    )
    seg = torch.stack([torch.arange(64), (torch.arange(64) + 1) % 64], -1)
    q2 = 1.5 * randn(300, 2, generator=g)
    qf, pf, cf = _hub_fan()
    uv = sphere_uv.load(radius=1.0, theta_resolution=96, phi_resolution=13)
    gp = torch.Generator().manual_seed(1)
    lat = torch.cat(
        [b + 30 * torch.rand(150, dtype=D, generator=gp) for b in (-90, -15, 60)]
    )
    lat = lat * (math.pi / 180)
    lon = 2 * math.pi * torch.rand(450, dtype=D, generator=gp)
    r = 0.6 + 0.8 * torch.rand(450, dtype=D, generator=gp)
    qp = r[:, None] * torch.stack(
        [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], -1
    )
    cases = {
        "sphere": (p3, c3, q3, torch.float32),
        "sphere f64": (p3, c3, q3, D),
        "sphere f16": (p3, c3, q3, torch.float16),
        "repeated": (p3, torch.cat([c3, c3[:30]]), q3, torch.float32),
        "sheet": (p3, torch.cat([c3, c3[:30].flip(-1)]), q3, torch.float32),
        "zero area": (
            torch.cat([p3, far]),
            torch.cat([c3, flat]),
            torch.cat([q3, far + 0.05]),
            torch.float32,
        ),
        "covered": (p3, torch.cat([flat[:1], c3]), q3, torch.float32),
        "covered repeated": (p3, torch.cat([flat[:1], c3, c3[:30]]), q3, D),
        "two pieces": (p2, c2, q3, torch.float32),
        "two pieces repeated": (p2, torch.cat([c2, c2[::7]]), q3, D),
        "unwelded": (pd, cd.roll(1, 1), q3, torch.float32),
        "one cell": (p3, c3[:1], q3, torch.float32),
        "torus": (
            t.points.double(),
            t.cells,
            1.2 * randn(300, 3, generator=g),
            torch.float32,
        ),
        "fan": (pf, cf, qf, torch.float32),
        "poles": (uv.points.double(), uv.cells, qp, torch.float32),
        "circle": (ring, seg, q2, torch.float32),
        "two circles": (
            torch.cat([ring, 0.3 * ring]),
            torch.cat([seg, seg.flip(-1) + 64]),
            q2,
            torch.float32,
        ),
        "circle repeated": (ring, torch.cat([seg, seg[:5]]), q2, torch.bfloat16),
    }
    return cases[name]


@pytest.mark.parametrize(
    ("device", "kernel"),
    [
        ("cpu", "reference"),
        pytest.param("cuda", "reference", marks=[pytest.mark.cuda, requires_cuda]),
        pytest.param("cuda", "fast", marks=[pytest.mark.cuda, requires_cuda_triton]),
    ],
)
@pytest.mark.parametrize(
    "name",
    # the torus takes the sphere's paths, float64 those of "covered repeated" and "two
    # pieces repeated", and float16 the half-precision cast of "circle repeated": slow
    [n if n not in ("torus", "sphere f64", "sphere f16") else pytest.param(n, marks=pytest.mark.slow)
     for n in ("sphere", "sphere f64", "sphere f16", "repeated", "sheet", "zero area", "covered",
               "covered repeated", "two pieces", "two pieces repeated", "unwelded", "one cell", "torus",
               "fan", "poles", "circle", "two circles", "circle repeated")],
)  # fmt: skip
def test_a_prepared_surface_gives_every_chunk_s_geometry_bitwise(name, device, kernel):
    """The surface's side made once (``prepared_surface``: the search's trees and the
    tables of the whole surface) gives each chunk of the queries the distance and
    direction of the call that makes its own, bitwise, by either kernel (on CUDA,
    prediction's ``"fast"`` and the ``"reference"``); with the vertices requiring a
    gradient (float64, on CPU), each chunk's gradients in the queries and the vertices too.
    On CUDA the chunks together give one call's over every query, bitwise (on CPU a
    call's own tables round with the points measured together: the module
    docstring's *Cost*)."""
    if kernel == "fast" and geometry_fast.torch_libdevice() is None:
        pytest.skip(
            "no libdevice of torch's CUDA release: the tables take the reference"
        )
    p, c, q, dtype = _prepared_case(name)
    p, c, q = p.to(device, dtype), c.to(device), q.to(device, dtype)
    prepared = facet.prepared_surface(p, c, dtype, kernel=kernel)
    chunks = q.tensor_split(3)
    parts = [
        facet.interpolated_normal_geometry(x, p, c, kernel=kernel, prepared=prepared)
        for x in chunks
    ]
    for x, part in zip(chunks, parts):
        for a, b in zip(
            facet.interpolated_normal_geometry(x, p, c, kernel=kernel), part
        ):
            assert torch.equal(a, b) and torch.equal(a.signbit(), b.signbit())
    if device == "cuda":
        whole = facet.interpolated_normal_geometry(q, p, c, kernel=kernel)
        for k in range(2):
            assert torch.equal(whole[k], torch.cat([x[k] for x in parts]))
    if (
        dtype != D or device == "cuda"
    ):  # (CUDA's scatter-adds into the vertices sum in no fixed order)
        return
    for x in chunks:
        grads = []
        for kw in ({}, {"prepared": prepared}):
            xg, pg = x.clone().requires_grad_(), p.clone().requires_grad_()
            d, u = facet.interpolated_normal_geometry(xg, pg, c, **kw)
            ramp = torch.linspace(0, 1, u.numel(), dtype=D, device=device).reshape(
                u.shape
            )
            grads.append(torch.autograd.grad(d.sum() + (u * ramp).sum(), [xg, pg]))
        for a, b in zip(*grads):
            assert torch.equal(a, b)


@pytest.mark.parametrize(
    "name",
    [
        "sphere",
        "repeated",
        "zero area",
        "covered repeated",
        "two pieces repeated",
        "one cell",
        "two circles",
    ],
)
def test_prepared_bytes_bounds_a_prepared_surface(name):
    """``prepared_bytes`` from the surface's counts alone is at least the bytes of a
    prepared surface's arrays (the host's two small ones aside), and within a few
    tens of percent of them on a plain sphere."""
    p, c, q, dtype = _prepared_case(name)
    p = p.to(torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype)
    held = sum(
        t.numel() * t.element_size() for t in facet.prepared_surface(p, c, p.dtype)[2:]
    )
    bound = facet.prepared_bytes(c.shape[0], p.shape[0], p.shape[1])
    assert held <= bound
    if name == "sphere":
        assert bound < 1.5 * held
