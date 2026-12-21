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

"""The fast search of the prediction points' boundary geometry against the reference.

``exact_boundary_geometry(kernel="fast")`` runs the Triton weld, canonical-cell and
weight kernels where the reference runs their torch code; every output of the search,
the winding number, the distance, the direction and their gradients must equal the
reference's bitwise, on closed, open, folded and repeated surfaces, at ties, on the
wall and in float32 and float64.
"""

import pytest
import torch
import warp as wp

from physicsnemo.experimental.models.isla import _geometry as geometry
from physicsnemo.experimental.models.isla import _geometry_fast as geometry_fast
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.geometry import compute_cell_normals
from physicsnemo.mesh.primitives.surfaces import cube_surface
from physicsnemo.mesh.spatial._lbvh import build_lbvh_topology
from test.experimental.models.isla._forced import ran, reaches
from test.experimental.models.isla._geometry_cases import (
    FAST_DEVICES,
    KERNEL_DEVICES,
    _bitwise,
    _box_ties,
    _box_wall,
    _capped_cube,
    _circle,
    _face_queries,
    _fan,
    _finned_cube,
    _interior,
    _naca,
    _near_wall,
    _no_slabs,
    _polygon,
    _rotation,
    _soup,
    _sphere,
    _torus,
    exact_boundary_geometry,
    smooth_boundary_geometry,
)
from test.experimental.models.isla._marks import requires_cuda, requires_cuda_triton
from test.experimental.models.isla._meshes import orthogonal, outputs, transform
from test.experimental.models.isla._model_cases import _exact_sphere_cells

D = torch.float64

_DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])]


def _cases():
    """(name, surface, queries), float64: closed, open, folded, repeated surfaces and
    a soup, with on-wall, tied and far queries; in 3-D, then in 2-D (a NACA section
    with its sharp trailing edge, a square's ties and walls in a generic pose, a
    circle's vertices and edge midpoints on the wall, a square with a folded fin)."""
    g = torch.Generator().manual_seed(0)
    sphere = _sphere(3)
    edge_mid = sphere.points[sphere.cells[:, :2]].mean(1)
    yield (
        "sphere",
        sphere,
        torch.cat(
            [
                _near_wall(3, 1500, 1, band=0.5),
                sphere.points,
                edge_mid,
                sphere.cell_centroids,
            ]
        ),
    )
    tor = _torus(24, 12)
    t = torch.linspace(0, 6.28, 64, dtype=D)
    core = torch.stack([torch.cos(t), torch.sin(t), 0 * t], -1)
    yield "torus", tor, torch.cat([torch.randn(1500, 3, dtype=D, generator=g), core])
    yield (
        "torus repeated",
        Mesh(points=tor.points, cells=torch.cat([tor.cells, tor.cells[:40]])),
        core,
    )
    R, t = orthogonal(3, 7), torch.tensor([1.0, 2.0, 3.0], dtype=D) / 3
    for name, (mesh, q) in (
        ("box ties", _box_ties(3)[:2]),
        ("box wall", _box_wall(3)[:2]),
    ):
        yield name, transform(mesh, R, t), q @ R.T + t
    yield (
        "finned cube",
        _finned_cube(),
        torch.rand(1500, 3, dtype=D, generator=g) * 2.4 - 0.7,
    )
    cube = cube_surface.load().subdivide(levels=2, filter="linear")
    open_cube = Mesh(
        points=cube.points.double(), cells=cube.cells[cube.cell_centroids[:, 2] < 0.49]
    )
    yield "open cube", open_cube, torch.randn(1500, 3, dtype=D, generator=g) * 2
    tri = torch.rand(60, 3, 3, dtype=D, generator=g)
    soup = Mesh(points=tri.reshape(-1, 3), cells=torch.arange(180).reshape(60, 3))
    yield "soup", soup, torch.rand(1500, 3, dtype=D, generator=g) * 1.4 - 0.2
    flat = Mesh(
        points=cube.points.double(), cells=cube.cells[cube.cell_centroids[:, 2] < -0.49]
    )
    bumped = flat.points.clone()
    bumped[:, 2] += 1e-9 * torch.randn(bumped.shape[0], dtype=D, generator=g)
    q = torch.cat([flat.points, flat.cell_centroids]) + torch.tensor(
        [0.0, 0.0, 1e-3], dtype=D
    )
    yield "near-duplicate normals", Mesh(points=bumped, cells=flat.cells), q
    naca = _polygon(_naca(65))
    yield (
        "2d naca",
        naca,
        torch.cat(
            [
                torch.rand(1500, 2, dtype=D, generator=g)
                * torch.tensor([1.6, 0.6], dtype=D)
                - torch.tensor([0.3, 0.3], dtype=D),
                naca.points,
                naca.cell_centroids,
            ]
        ),
    )
    R2, t2 = orthogonal(2, 7), torch.tensor([1.0, 2.0], dtype=D) / 3
    for name, (mesh, q) in (
        ("2d box ties", _box_ties(2)[:2]),
        ("2d box wall", _box_wall(2)[:2]),
    ):
        yield name, transform(mesh, R2, t2), q @ R2.T + t2
    circle = _circle(48)
    yield (
        "2d circle on the wall",
        circle,
        torch.cat(
            [circle.points, circle.cell_centroids, _near_wall(2, 500, 5, band=0.3)]
        ),
    )
    square = _polygon(
        torch.tensor([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=D)
    )
    fin = torch.tensor([[0.5, 0.0], [1.5, 0.0]], dtype=D)
    sheet = torch.tensor([[4, 5]])
    folded = Mesh(
        points=torch.cat([square.points, fin]),
        cells=torch.cat([square.cells, sheet, sheet.flip(-1)]),
    )
    off = torch.tensor([1e-4, 1e-2, 0.1], dtype=D)[
        torch.randint(3, (600,), generator=g)
    ]
    side = torch.where(torch.rand(600, dtype=D, generator=g) < 0.5, 1.0, -1.0)
    along = 0.6 + 0.8 * torch.rand(600, dtype=D, generator=g)
    yield (
        "2d folded fin",
        folded,
        torch.cat(
            [
                torch.stack([along, side * off], -1),
                torch.rand(600, 2, dtype=D, generator=g) * 2.4 - 0.9,
            ]
        ),
    )


def _run(kernel, q, points, cells, monkeypatch):
    """d, u, their gradients in the queries and the vertices, every output of the
    search and the winding number, under ``kernel``."""
    seen = {}
    for name in ("_closest_candidates", "_closest_candidates_fast"):
        op = getattr(geometry, name)

        def spy(*args, _op=op):
            seen["search"] = _op(*args)
            return seen["search"]

        monkeypatch.setattr(geometry, name, spy)
    sign = geometry._winding_sign

    def spy_sign(sigma, w):
        seen["w"] = w
        return sign(sigma, w)

    monkeypatch.setattr(geometry, "_winding_sign", spy_sign)
    q, points = q.clone().requires_grad_(), points.clone().requires_grad_()
    d, u = exact_boundary_geometry(q, points, cells, kernel=kernel)
    (
        d.sum()
        + (
            u
            * torch.linspace(0, 1, u.numel(), dtype=u.dtype, device=u.device).reshape(
                u.shape
            )
        ).sum()
    ).backward()
    monkeypatch.undo()
    return [d, u, q.grad, points.grad, *seen["search"], seen["w"]]


@pytest.mark.parametrize("device", FAST_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case", [c[0] for c in _cases()])
def test_fast_search_equals_the_reference_bitwise(case, dtype, device, monkeypatch):
    """On every case, every output of the fast search (d, u, their gradients, the
    search's outputs and the winding number) is the reference's bitwise."""
    _, mesh, q = next(c for c in _cases() if c[0] == case)
    args = (q.to(device, dtype), mesh.points.to(device, dtype), mesh.cells.to(device))
    ### (one thread: the vertex gradient sums over the cells in a thread-dependent order)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = _run("reference", *args, monkeypatch)
        fast = _run("fast", *args, monkeypatch)
    finally:
        torch.set_num_threads(threads)
    names = [
        "d",
        "u",
        "dq",
        "dp",
        "cell",
        "tied",
        "tie direction",
        "sign",
        "on wall",
        "weights",
        "w",
    ]
    for name, a, b in zip(names, ref, fast):
        assert _bitwise(a, b), name


@pytest.mark.parametrize("f", [1, 2, 3, 5, 17, 100, 1000])
def test_the_preorder_tree_is_the_library_lbvh_renumbered(f):
    """The search's tree (one kernel, nodes in depth-first preorder) is
    ``build_lbvh_topology``'s midpoint-split tree with one cell per leaf, its nodes
    renumbered in preorder: the same children, the node after each subtree, the same
    sorted cell at each leaf and the same inner nodes at each level."""
    g = torch.Generator().manual_seed(f)
    simplex = torch.rand(f, 3, 3, dtype=D, generator=g)
    (left, right, escape, levels, leaf_cell, _, _), _, _ = geometry._preorder_cell_tree(
        simplex
    )
    topo = build_lbvh_topology(f, 1, torch.device("cpu"))
    lib_left, lib_right = topo.left_child.tolist(), topo.right_child.tolist()
    pre, size, stack = {}, {}, [0]
    while stack:
        n = stack.pop()
        pre[n] = len(pre)
        if lib_left[n] >= 0:
            stack += [lib_right[n], lib_left[n]]
    for n in sorted(pre, key=pre.get, reverse=True):
        size[n] = 1 + (
            size[lib_left[n]] + size[lib_right[n]] if lib_left[n] >= 0 else 0
        )
    total = 2 * f - 1
    assert len(pre) == total == left.shape[0]
    for n, p in pre.items():
        inner = lib_left[n] >= 0
        assert int(left[p]) == (pre[lib_left[n]] if inner else -1)
        assert int(right[p]) == (pre[lib_right[n]] if inner else -1)
        assert int(escape[p]) == (p + size[n] if p + size[n] < total else -1)
        assert int(leaf_cell[p]) == (-1 if inner else int(topo.leaf_start[n]))
    assert [sorted(level.tolist()) for level in levels] == [
        sorted(pre[n] for n in level.tolist())
        for level in topo.internal_nodes_per_level
    ]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("built", [True, False], ids=["slabs", "no slabs"])
@pytest.mark.parametrize("f", [5120, 1], ids=["sphere", "one cell"])
def test_the_seed_is_a_nearest_cell_to_float32_roundoff(f, built, device):
    """The seed search reads float32 copies of the coordinates and skips nodes by
    their boxes and, without a pad, by their slabs: the float64 distance to the cell
    it returns is within ``8 eps32 (|x| + reach)`` of the least over all cells (a
    brute force). The copies move a query by at most ``|x| eps32 / 2`` and a vertex
    by ``reach eps32 / 2``, so the seed's distance and the least one by their sum
    each, 1 ``eps32 (|x| + reach)`` together; the float32 distance's arithmetic and
    the slabs' rounding take a few more. On a sphere of 5,120 cells and on one cell
    (the root is its leaf), for queries near the centre, near the wall and outside,
    with the tree and the slabs built as the search builds them, or with slabs that
    hold every point (``_no_slabs``)."""
    mesh = _sphere(4)
    tree, _, s = geometry._preorder_cell_tree(mesh.points[mesh.cells][:f].to(device))
    if built:
        slabs = geometry._node_slabs(s, torch.ones_like(s[:, 0, 0]), tree)
    else:
        slabs = _no_slabs(tree, s)
    q = torch.cat(
        [
            _near_wall(3, 100, 1, band=0.2, radius=0.2),
            _near_wall(3, 100, 2, band=1e-3),
            _near_wall(3, 100, 3, band=0.3, radius=1.6),
        ]
    ).to(device)
    seed = geometry._nearest_cells(
        q.float(), s, tree, geometry._child_records(tree, slabs)
    )
    n = q.shape[0]
    a = q[:, None].expand(n, f, 3).reshape(-1, 3)
    b = s[None].expand(n, f, 3, 3).reshape(-1, 3, 3)
    w = geometry._closest_weights(a, b)
    dist = (a - (w[..., None] * b).sum(1)).norm(dim=-1).reshape(n, f)
    slack = (
        8 * torch.finfo(torch.float32).eps * (q.norm(dim=-1) + s.norm(dim=-1).amax())
    )
    assert bool((dist.gather(1, seed[:, None])[:, 0] <= dist.amin(1) + slack).all())


@wp.kernel
def _float32_distances(
    corners: wp.array(dtype=wp.vec3f),
    query32: wp.array(dtype=wp.vec3f),
    unit: wp.array(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
):
    """Every (query, cell) float32 squared distance as the nearest-piece search
    computes it: in the length unit ``unit[0]``, scaled back by ``unit[1]``."""
    i, c = wp.tid()
    inv = unit[0]
    k = c * 3
    out[i, c] = unit[1] * geometry._triangle_distance2(
        query32[i] * inv, corners[k] * inv, corners[k + 1] * inv, corners[k + 2] * inv
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("built", [True, False], ids=["slabs", "no slabs"])
def test_the_piece_search_keeps_each_piece_s_least_float32_distance(built, device):
    """The nearest-piece search (``_nearest_piece_cells``) against a brute force of
    the float32 distances it computes, on three cubes of unequal sides and a sphere
    (four pieces; one cube with its sides split finely, so that a node's box reaches
    past its cells), all in a generic pose, and queries around them, at their vertices
    and on their walls: its nearest cell is at the least distance ``m`` of all cells, bitwise, and
    each piece's cell at the piece's own least where that is below ``(1 + band)^2 m``
    in float32, as the search compares; elsewhere -1. Which of equally near cells it
    keeps is not part of the result. With the slabs built as the search builds them,
    and with the slabs that hold every point."""
    cube = cube_surface.load()
    cubes = [
        (1.0, (0.0, 0.0, 0.0), 0),
        (0.6, (1.3, 0.2, 0.1), 0),
        (1.4, (0.1, 1.9, -0.3), 3),
    ]
    points, cells, piece = [], [], []
    for k, (side, shift, levels) in enumerate(cubes):
        c = cube.subdivide(levels, "linear") if levels else cube
        cells.append(c.cells + sum(p.shape[0] for p in points))
        points.append(
            c.points.double() * side + torch.tensor(shift, dtype=torch.float64)
        )
        piece.append(torch.full((c.cells.shape[0],), k))
    ball = _sphere(3)
    cells.append(ball.cells + sum(p.shape[0] for p in points))
    points.append(
        ball.points.double() * 0.5 + torch.tensor((1.6, 1.4, 1.2), dtype=torch.float64)
    )
    piece.append(torch.full((ball.cells.shape[0],), 3))
    points, cells, piece = torch.cat(points), torch.cat(cells), torch.cat(piece)
    points = points @ orthogonal(3, 11).T
    lo, hi = points.amin(0), points.amax(0)
    g = torch.Generator().manual_seed(3)
    q = torch.cat(
        [
            lo
            - 0.5
            + torch.rand(2000, 3, dtype=torch.float64, generator=g) * (hi - lo + 1),
            points[torch.randint(points.shape[0], (100,), generator=g)],
            points[cells[:100]].mean(1),
        ]
    )
    q32, simplex = q.float().to(device), points[cells].to(device)
    tree, leaf_order, s_leaf = geometry._preorder_cell_tree(simplex)
    if built:
        slabs = geometry._node_slabs(s_leaf, torch.ones_like(s_leaf[:, 0, 0]), tree)
    else:
        slabs = _no_slabs(tree, s_leaf)
    leaf_piece = piece.to(device)[leaf_order]
    bits = geometry._piece_masks(tree, leaf_piece)
    band = geometry._BALL_SHARE_BAND
    near, piece_cell = geometry._nearest_piece_cells(
        q32,
        s_leaf,
        tree,
        geometry._child_records(tree, slabs),
        bits,
        leaf_piece,
        len(cubes) + 1,
        band,
        geometry._query_order(q32),
        s_leaf.norm(dim=-1).amax(),
    )
    e = torch.frexp(s_leaf.abs().amax().float()).exponent
    unit = torch.ldexp(torch.ones(2, device=device), torch.stack([-e, 2 * e]))
    d2 = torch.empty(q.shape[0], s_leaf.shape[0], device=device)
    wp.launch(
        _float32_distances,
        dim=d2.shape,
        inputs=[
            wp.from_torch(s_leaf.reshape(-1, 3).float().contiguous(), dtype=wp.vec3f),
            wp.from_torch(q32, dtype=wp.vec3f),
            wp.from_torch(unit),
            wp.from_torch(d2),
        ],
        device=str(device),
    )
    m = d2.amin(1)
    assert torch.equal(d2.gather(1, near[:, None])[:, 0], m)
    own = torch.stack(
        [d2[:, leaf_piece == k].amin(1) for k in range(len(cubes) + 1)], 1
    )
    in_band = own < m[:, None] * torch.tensor((1 + band) ** 2, dtype=torch.float32)
    ### (a query at a vertex is at m = 0, with no piece below the band)
    assert int((m == 0).sum()) >= 100 and int(in_band.sum(1).gt(1).sum()) > 100
    assert torch.equal(piece_cell >= 0, in_band)
    kept = d2.gather(1, piece_cell.clamp_min(0))
    assert torch.equal(kept[in_band], own[in_band])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("seed", ["first leaf", "random"])
def test_the_search_does_not_depend_on_its_seed_cell(seed, dtype, device, monkeypatch):
    """The seed cell only sets the radius of the ball search, so with any cell in its
    place (the first leaf's for every query, or a random one for each) every output
    is bitwise the default's. The cube with its sides split and a zero-area cell
    beside it (a segment); queries at ties inside the cube, on its wall (vertices,
    edge midpoints, centroids), the same moved outward, where the closest point is a
    vertex or on an edge that cells share, and on and beside the segment."""
    mesh, on_wall, _ = _box_wall(3)
    seg = torch.tensor([[1.0, 1, 1], [1, 1, 1], [1.5, 1, 1]], dtype=D)
    points = torch.cat([mesh.points, seg])
    cells = torch.cat([mesh.cells, mesh.n_points + torch.arange(3)[None]])
    q = torch.cat(
        [
            _box_ties(3)[1],
            on_wall,
            1.5 * on_wall,
            seg,
            seg[1:].mean(0)[None],
            seg + 0.25,
        ]
    )
    args = (q.to(device, dtype), points.to(device, dtype), cells.to(device))
    default = _run("reference", *args, monkeypatch)
    calls = []

    def fake(query, simplex, tree, children, rows=None):
        """As ``_nearest_cells``: a row of ``simplex`` (the leaves' order) per query."""
        calls.append(seed)
        if seed == "first leaf":
            return query.new_zeros(query.shape[0], dtype=torch.int64)
        g = torch.Generator().manual_seed(0)
        return torch.randint(simplex.shape[0], query.shape[:1], generator=g).to(
            query.device
        )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(geometry, "_nearest_cells", fake)
        patched = _run("reference", *args, monkeypatch)
    assert calls
    for a, b in zip(default, patched):
        assert _bitwise(a, b)


_WindingNode, _vec3f, _solid_angle = (
    geometry._WindingNode,
    geometry._vec3f,
    geometry._solid_angle,
)


@wp.kernel
def _plain_winding_kernel(
    nodes: wp.array(dtype=_WindingNode),
    centre: wp.array(dtype=wp.vec3d),
    corners: wp.array(dtype=wp.vec3d),
    parity: wp.array(dtype=wp.float64),
    query: wp.array(dtype=wp.vec3d),
    rows: wp.array(dtype=wp.int64),
    out: wp.array(dtype=wp.float64),
):
    """The winding sum that ``geometry._packed_winding_kernel`` must give, bit for
    bit: one thread per query walks the tree depth-first and adds each node's term to
    the query's sum as it meets it."""
    q = rows[wp.tid()]
    x = query[q]
    total = wp.float64(0.0)
    node = wp.int32(0)
    while node >= 0:
        nd = nodes[node]
        r = _vec3f(centre[node] - x)
        r2 = wp.dot(r, r)
        if r2 > nd.far2:
            inv2 = wp.float32(1.0) / r2
            s = nd.spread
            near = wp.dot(nd.dipole, r) + s[0, 0] + s[1, 1] + s[2, 2]
            total += wp.float64(
                (near - wp.float32(3.0) * wp.dot(r, wp.mul(s, r)) * inv2)
                * inv2
                * wp.sqrt(inv2)
            )
            node = nd.escape
        else:
            c = nd.cell
            if c >= wp.int32(0):
                i = wp.int64(c) * wp.int64(3)
                total += parity[c] * _solid_angle(
                    x, corners[i], corners[i + wp.int64(1)], corners[i + wp.int64(2)]
                )
                node = nd.escape
            else:
                node = node + wp.int32(1)
    out[q] = total


def _winding_case():
    """A closed body of 1,280 cells and 3,997 queries (not a multiple of a warp's 32):
    every cell's centroid, on the wall, where the traversal reaches the most near
    leaves; the centroids moved a thousandth towards the body's middle and away from
    it; and 157 points of the box around it. Float64 from correctly rounded
    operations only (seeded uniform draws, ``+ - * /``, numpy's square root), so the
    same bits everywhere."""
    points, cells = _exact_sphere_cells(3)
    tri = points[cells]
    centroid = (tri[:, 0] + tri[:, 1] + tri[:, 2]) / 3
    middle = torch.tensor([0.3, -0.2, 0.1], dtype=D)
    g = torch.Generator().manual_seed(0)
    q = torch.cat(
        [
            centroid,
            middle + (centroid - middle) * 0.999,
            middle + (centroid - middle) * 1.001,
            torch.rand(157, 3, dtype=D, generator=g) * 6 - 3,
        ]
    )
    return points, cells, q


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("n_cells", [1024, 1280])
def test_each_node_radius_is_its_farthest_vertex(n_cells, device):
    """``geometry._node_radii``: each node's radius about its centre is the largest
    distance to a vertex of the cells of its subtree (nodes ``i`` to its escape
    pointer, in preorder), bitwise the brute force over those cells' vertices; with
    a power of two of cells every leaf lies at the greatest depth, below every
    level."""
    points, cells, _ = _winding_case()
    pts = points.to(device)
    canon, _ = geometry._canonical_cells(
        pts, geometry._weld(pts)[cells[:n_cells].to(device)]
    )
    tree, _, s_leaf = geometry._preorder_cell_tree(pts[canon], boxes=False)
    left, _, escape, _, leaf_cell, _, _ = tree
    g = torch.Generator().manual_seed(4)
    centre = torch.randn(left.shape[0], 3, dtype=D, generator=g).to(device)
    radius = geometry._node_radii(s_leaf, centre, tree)
    end = torch.where(escape >= 0, escape, left.shape[0]).tolist()
    for i in range(left.shape[0]):
        sub = leaf_cell[i : end[i]]
        far = (s_leaf[sub[sub >= 0]] - centre[i]).norm(dim=-1).amax()
        assert torch.equal(radius[i], far)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_each_winding_sum_is_the_plain_traversals_in_any_warp(dtype, device):
    """``_packed_winding_kernel`` walks in rounds, and the threads of a warp that wait
    at a near leaf take their solid angles together. Each query's sum must still be
    its own: bitwise the plain one-thread-per-query traversal's
    (:func:`_plain_winding_kernel`, on the launch's own records), the same in any
    launch order (the queries of a warp change), and the same among any subset of the
    queries, down to one alone and at counts on both sides of a warp's 32."""
    points, cells, q = _winding_case()
    ### (float32 queries reach the sum as float64, as the search passes them)
    q, pts = q.to(dtype).to(device=device, dtype=D), points.to(device)
    canon, parity = geometry._canonical_cells(
        pts, geometry._weld(pts)[cells.to(device)]
    )
    simplex, par = pts[canon], parity.to(D)
    area, _ = geometry._oriented_areas(simplex, par)
    tree, order, s_leaf = geometry._preorder_cell_tree(simplex)
    surface = (s_leaf, par[order], area[order], tree)
    n = q.shape[0]
    assert n % 32
    whole = geometry._packed_winding_sum(q, *surface)
    launch = geometry.wp.launch
    plain_launches = []

    def plain(k, dim, inputs, **kwargs):
        if k is geometry._packed_winding_kernel:
            *records, count, _, out, _ = inputs
            plain_launches.append(count)
            return launch(
                _plain_winding_kernel, dim=count, inputs=[*records, out], **kwargs
            )
        return launch(k, dim=dim, inputs=inputs, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(geometry.wp, "launch", plain)
        assert _bitwise(geometry._packed_winding_sum(q, *surface), whole)
    assert plain_launches == [n]
    g = torch.Generator().manual_seed(1)
    for rows in (
        torch.arange(n),
        torch.arange(n).flip(0),
        *(torch.randperm(n, generator=g) for _ in range(3)),
    ):
        rows = rows.to(device)
        assert _bitwise(geometry._packed_winding_sum(q, *surface, rows), whole)
    for count in (1, 1, 1, 5, 31, 33, 1000):
        sel = torch.randperm(n, generator=g)[:count].to(device)
        assert _bitwise(geometry._packed_winding_sum(q[sel], *surface), whole[sel])


@pytest.mark.parametrize("device", _DEVICES)
def test_the_certified_winding_sums_keep_every_sign_of_the_exact_sums(device):
    """With ``sigma``, each winding sum is the float32-offset traversal's where its
    certificate keeps the sign against ``sigma / 2``, and the exact traversal's
    elsewhere: every sign is the exact sums' bitwise. A cube without its top face in a
    generic pose, far from the origin (so the float32 offsets move the sums), with
    queries around it, across the hole, and on the exact sums' level set 1/2 (bisected
    on lines through the hole): each float32-offset sum is within its bound of the
    exact one; the exact traversal takes the queries the bound cannot decide and those
    whose far tests the float32 offsets cannot decide; and with every query sent to it
    (a spy on the launch) every sum is the exact one bitwise."""
    cube = cube_surface.load().subdivide(levels=3, filter="linear")
    keep = cube.cell_centroids[:, 2] < 0.49
    shift = torch.tensor([300.0, -200.0, 100.0], dtype=D)
    points = cube.points.double() @ orthogonal(3, 5).T + shift
    cells = cube.cells[keep]
    g = torch.Generator().manual_seed(6)
    hole = torch.cat(
        [
            torch.rand(1500, 2, dtype=D, generator=g) - 0.5,
            0.5 + 0.01 * torch.randn(1500, 1, dtype=D, generator=g),
        ],
        1,
    )
    around = 2.0 * torch.randn(1500, 3, dtype=D, generator=g)
    pts = points.to(device)
    canon, parity = geometry._canonical_cells(
        pts, geometry._weld(pts)[cells.to(device)]
    )
    simplex, par = pts[canon], parity.to(D)
    area, sigma = geometry._oriented_areas(simplex, par)
    tree, order, s_leaf = geometry._preorder_cell_tree(simplex)
    surface = (s_leaf, par[order], area[order], tree)

    def side(z):
        x = (z @ orthogonal(3, 5).T + shift).to(device)
        return (
            0.5 * sigma - geometry._packed_winding_sum(x, *surface) / (4 * torch.pi)
            >= 0
        )

    ### (queries on 64 lines through the hole, bisected onto the exact sum's level set)
    lo, hi = hole[:64].clone(), hole[:64].clone()
    lo[:, 2], hi[:, 2] = 0.3, 0.7
    flip = side(lo) != side(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        low = (side(mid) == side(lo)).cpu()[:, None]
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
    q = (
        torch.cat([hole, around, lo[flip.cpu()], hi[flip.cpu()]]) @ orthogonal(3, 5).T
        + shift
    ).to(device)
    exact = geometry._packed_winding_sum(q, *surface)
    launch, todo, first = geometry.wp.launch, [], []

    def spy(k, dim, inputs, **kwargs):
        if k is geometry._packed_winding_kernel:
            taken = torch.zeros(q.shape[0], dtype=torch.bool, device=device)
            taken[wp.to_torch(inputs[5])[: int(wp.to_torch(inputs[7])[0])]] = True
            todo.append(taken)
        out = launch(k, dim=dim, inputs=inputs, **kwargs)
        if k is geometry._certified_winding_kernel:
            ### (the first traversal's sums and bounds, before the second overwrites any)
            first.append([wp.to_torch(inputs[i]).clone() for i in (8, 9)])
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(geometry.wp, "launch", spy)
        certified = geometry._packed_winding_sum(q, *surface, sigma=sigma)
    sign = geometry._winding_sign
    assert torch.equal(
        sign(sigma, certified / (4 * torch.pi)), sign(sigma, exact / (4 * torch.pi))
    )
    (sent,) = todo
    ((sums, bound),) = first
    held = torch.isfinite(bound)
    assert bool(held.any()) and bool(((sums - exact).abs() <= bound)[held].all())
    ### (the queries at the level set go to the exact traversal, the float32 sums
    ### stand at most others)
    margin = (0.5 * sigma - exact / (4 * torch.pi)).abs()
    assert int((margin < 1e-9).sum()) >= 32 and bool(sent[margin < 1e-9].all())
    assert int(sent.sum()) < q.shape[0] // 2
    assert torch.equal(certified[sent], exact[sent]) and bool(
        (certified[~sent] != exact[~sent]).any()
    )

    def every(k, dim, inputs, **kwargs):
        if k is geometry._packed_winding_kernel:
            whole = torch.full((1,), q.shape[0], dtype=torch.int32, device=device)
            inputs = [*inputs[:7], wp.from_torch(whole), *inputs[8:]]
        return launch(k, dim=dim, inputs=inputs, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(geometry.wp, "launch", every)
        assert _bitwise(geometry._packed_winding_sum(q, *surface, sigma=sigma), exact)


def _winding_numbers(kernel, q, points, cells):
    """The winding number the search evaluates at each query, under ``kernel``."""
    seen = {}
    sign = geometry._winding_sign

    def spy(sigma, w):
        seen["w"] = w
        return sign(sigma, w)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(geometry, "_winding_sign", spy)
        exact_boundary_geometry(q, points, cells, kernel=kernel)
    return seen["w"]


@pytest.mark.parametrize("kernel, device", KERNEL_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_winding_number_of_a_query_does_not_depend_on_the_other_queries(
    kernel, device, dtype
):
    """Through the search, where the traversal's threads take the queries in their
    Morton order: the winding number of each query of a subset (one, fewer than a
    warp's 32, just over it, a thousand) and of the queries in another order is
    bitwise its winding number among all 3,997, and the fast kernel's is the
    reference's at each of these counts."""
    points, cells, q = _winding_case()
    q, points, cells = q.to(device, dtype), points.to(device, dtype), cells.to(device)
    n = q.shape[0]
    whole = _winding_numbers(kernel, q, points, cells)
    g = torch.Generator().manual_seed(2)
    for count in (1, 5, 31, 33, 1000, n):
        sel = torch.randperm(n, generator=g)[:count].to(device)
        w = _winding_numbers(kernel, q[sel], points, cells)
        assert _bitwise(w, whole[sel])
        if kernel == "fast":
            assert _bitwise(w, _winding_numbers("reference", q[sel], points, cells))


@pytest.mark.parametrize("device", _DEVICES)
def test_the_search_builds_slabs_for_any_query_count_with_the_outputs_as_without(
    device, monkeypatch
):
    """The search builds a slab per node from the boundary alone, whatever the
    number of queries (one, or 160 on a sphere of 5,120 cells), and every output is
    bitwise the same with them as with slabs that hold every point
    (``_no_slabs``): on queries near the wall and outside, with one surface piece
    and with two (the smooth direction's per-piece seed search)."""
    mesh = _sphere(4)
    points, cells = mesh.points.to(device, D), mesh.cells.to(device)
    inner = 0.5 * points + 0.1
    two = (
        torch.cat([points, inner]),
        torch.cat([cells, cells.flip(-1) + points.shape[0]]),
    )
    q = torch.cat(
        [_near_wall(3, 80, 2, band=1e-3), _near_wall(3, 80, 3, band=0.3, radius=1.6)]
    ).to(device, D)
    built, node_slabs = [], geometry._node_slabs

    def spy(*args):
        built.append(args[0].shape[0])
        return node_slabs(*args)

    def no_slabs(simplex, parity, tree):
        return _no_slabs(tree, simplex)

    for p, c in ((points, cells), two):
        ### (a context of its own: ``_run`` undoes the fixture's patches when it returns)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(geometry, "_node_slabs", spy)
            for n in (1, 160):
                built.clear()
                smooth_boundary_geometry(q[:n], p, c, kernel="reference")
                assert built == [c.shape[0]]
            with_slabs = _run("reference", q, p, c, monkeypatch)
            smooth = smooth_boundary_geometry(q, p, c, kernel="reference")
            mp.setattr(geometry, "_node_slabs", no_slabs)
            without = _run("reference", q, p, c, monkeypatch)
            smooth_without = smooth_boundary_geometry(q, p, c, kernel="reference")
        for a, b in zip(without, with_slabs):
            assert _bitwise(a, b)
        for a, b in zip(smooth_without, smooth):
            assert _bitwise(a, b)


@pytest.mark.parametrize("device", _DEVICES)
def test_the_seed_search_opens_nan_bounds_with_slabs_as_without(device):
    """A cell with a NaN vertex gives its leaf a NaN box and every node above it a NaN
    slab direction. Warp's ``max`` and ``min`` skip a NaN, so the distance to a NaN
    bound counts as 0 and is never NaN: the seed traversal opens such a node, with the
    slabs as without them, and a NaN cell (a NaN distance) is never the nearest. So
    every finite query's seed is a finite cell at the least distance of the finite
    cells (the brute force's, within the float32 search's rounding), also with the
    slabs replaced by ones that bound nothing; a NaN query keeps cell 0."""
    mesh = _sphere(3)
    tree, _, s = geometry._preorder_cell_tree(mesh.points[mesh.cells].to(device))
    bad = torch.zeros(s.shape[0], dtype=torch.bool, device=device)
    bad[::97] = True
    s[bad, 1, 2] = torch.nan
    tree = (*tree[:5], *geometry._tree_boxes(s, tree[0], tree[1], tree[3], tree[4]))
    assert bool(tree[5].isnan().any()) and not bool(tree[5][0].isnan().any())
    q = _near_wall(3, 500, 3, band=0.6).to(device)
    q[::50, 0] = torch.nan
    finite = torch.isfinite(q).all(-1)
    slabs = geometry._node_slabs(s, torch.ones_like(s[:, 0, 0]), tree)
    assert bool(slabs[0].isnan().any()) and bool(slabs[0].isfinite().all(-1).any())

    def pairs(a, b):
        w = geometry._closest_weights(a, b)
        return (a - (w[..., None] * b).sum(1)).norm(dim=-1)

    n, f = q.shape[0], s.shape[0]
    brute = pairs(
        q[:, None].expand(n, f, 3).reshape(-1, 3),
        s[None].expand(n, f, 3, 3).reshape(-1, 3, 3),
    )
    brute = brute.reshape(n, f).nan_to_num(nan=torch.inf).amin(1)
    for bounds in (slabs, tuple(torch.zeros_like(t) for t in slabs)):
        seed = geometry._nearest_cells(
            q.float(), s, tree, geometry._child_records(tree, bounds)
        )
        assert not bool(bad[seed[finite]].any())
        assert bool((seed[~finite] == 0).all())
        torch.testing.assert_close(
            pairs(q, s[seed])[finite], brute[finite], rtol=1e-5, atol=2e-6
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_the_ball_search_returns_every_cell_within_its_radius(device):
    """The ball search skips the inner nodes whose boxes and slabs together lie beyond
    the padded radius, besides the nodes whose boxes do: its pairs still hold every cell whose float64
    distance (a brute force) is within the query's radius. A sphere, where a query far
    inside sees every patch at nearly its nearest distance and the patches' slabs
    decide, with thin cells (no certified plane) and zero-area cells (no float64
    distance in the kernel) beside it; queries near the centre, near the wall and
    outside, each with a radius just above its nearest distance."""
    mesh = _sphere(3)
    g = torch.Generator().manual_seed(0)
    a = 1.2 * torch.nn.functional.normalize(
        torch.randn(40, 3, dtype=D, generator=g), dim=-1
    )
    u, v = 0.1 * torch.randn(2, 40, 3, dtype=D, generator=g)
    thin = torch.stack([a, a + u, a + 0.5 * u + 1e-10 * v], 1)
    segments = torch.stack([a + v, a + v, a + v + u], 1)
    s = torch.cat([mesh.points[mesh.cells], thin, segments]).to(device)
    tree, order, s = geometry._preorder_cell_tree(s)
    flat = (order >= order.shape[0] - 40).to(device)
    assert (
        int((geometry._thin_bounds(s)[0] > torch.finfo(torch.float32).eps / 2).sum())
        >= 40
    )
    q = torch.cat(
        [
            _near_wall(3, 150, 1, band=0.2, radius=0.2),
            _near_wall(3, 150, 2, band=0.3),
            _near_wall(3, 100, 3, band=0.3, radius=1.6),
        ]
    ).to(device)
    n, f = q.shape[0], s.shape[0]
    w = geometry._closest_weights(
        q[:, None].expand(n, f, 3).reshape(-1, 3),
        s[None].expand(n, f, 3, 3).reshape(-1, 3, 3),
        flat[None].expand(n, f).reshape(-1),
    )
    dist = (q[:, None] - (w.reshape(n, f, 3, 1) * s[None]).sum(2)).norm(dim=-1)
    radius = dist.amin(1) * (1 + 1e-3) + 1e-9
    children = geometry._child_records(
        tree, geometry._node_slabs(s, torch.ones_like(s[:, 0, 0]), tree)
    )
    li, pk = geometry._ball_candidates(
        q, radius, s, tree, children, reach=s.norm(dim=-1).amax(), flat=flat
    )
    found = torch.zeros(n, f, dtype=torch.bool, device=device)
    found[li, pk] = True
    within = dist <= radius[:, None] * (1 - 1e-9)
    assert bool(within.any(1).all()) and bool((found | ~within).all())
    ### (a search: a small part of the pairs)
    assert int(found.sum()) < n * f // 20


@pytest.mark.parametrize("device", _DEVICES)
def test_the_ball_search_returns_every_cell_within_its_radius_beside_tilted_sides(
    device,
):
    """The same on a cube with its sides split finely, in a generic pose: beside a
    tilted side a node's box reaches the query's foot on the side's plane while its
    cells lie away from it, so the box and the slab together prune it where neither
    alone does (``_joint_gap2``). Queries around the cube and just off its sides."""
    cube = cube_surface.load().subdivide(3, "linear")
    points = cube.points.double() @ orthogonal(3, 11).T
    tree, _, s = geometry._preorder_cell_tree(points[cube.cells].to(device))
    g = torch.Generator().manual_seed(4)
    lo, hi = points.amin(0), points.amax(0)
    tri = points[cube.cells[:200]]
    centre = tri.mean(1)
    normal = torch.nn.functional.normalize(
        compute_cell_normals(tri[:, 1:] - tri[:, :1]), dim=-1
    )
    offset = 10.0 ** -torch.randint(1, 6, (200, 1), generator=g).double()
    q = torch.cat(
        [
            lo
            - 0.5
            + torch.rand(1000, 3, dtype=torch.float64, generator=g) * (hi - lo + 1),
            centre + offset * normal,
        ]
    ).to(device)
    n, f = q.shape[0], s.shape[0]
    w = geometry._closest_weights(
        q[:, None].expand(n, f, 3).reshape(-1, 3),
        s[None].expand(n, f, 3, 3).reshape(-1, 3, 3),
    )
    dist = (q[:, None] - (w.reshape(n, f, 3, 1) * s[None]).sum(2)).norm(dim=-1)
    radius = dist.amin(1) * (1 + 1e-3) + 1e-9
    children = geometry._child_records(
        tree, geometry._node_slabs(s, torch.ones_like(s[:, 0, 0]), tree)
    )
    li, pk = geometry._ball_candidates(
        q, radius, s, tree, children, reach=s.norm(dim=-1).amax()
    )
    found = torch.zeros(n, f, dtype=torch.bool, device=device)
    found[li, pk] = True
    within = dist <= radius[:, None] * (1 - 1e-9)
    assert bool(within.any(1).all()) and bool((found | ~within).all())
    assert int(found.sum()) < n * f // 20


def test_ball_search_in_blocks_of_rows_equals_one_launch(monkeypatch):
    """The ball search launched over blocks of a few query rows, as it is from 2**25 =
    33,554,432 queries on (Warp refuses 2**31 candidate slots), gives every output of
    one launch bitwise, its second pass included: a fan of 96 cells, 50 queries above
    its hub (96 candidates each, more than the 64 slots; 1,600 extra candidates fill
    the overflow list of 450) and 400 elsewhere."""
    q, points, cells = _fan()
    one = _run("reference", q, points, cells, monkeypatch)
    caps, launch = [], geometry.wp.launch

    def spy(k, dim, *args, **kwargs):
        if k is geometry._ball_candidates_kernel:
            inputs = kwargs["inputs"]
            ### (slots per row, rows; the rows on whole warps)
            caps.append((inputs[13], inputs[-1]))
            assert dim == -(-inputs[-1] // 32) * 32
        return launch(k, dim, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        ### Blocks of 64 rows in the first pass, of 42 in the second.
        mp.setattr(geometry, "WARP_MAX_ELEMENTS", 2**12 + 1)
        mp.setattr(geometry.wp, "launch", spy)
        blocks = _run("reference", q, points, cells, monkeypatch)
    assert caps == [(64, 64)] * 7 + [(64, 2), (96, 42), (96, 8)]
    for a, b in zip(one, blocks):
        assert torch.equal(a, b)


@pytest.mark.parametrize("kernel, device", KERNEL_DEVICES)
@pytest.mark.parametrize("case", ["list", "fallback"])
def test_ball_search_overflow_list_and_its_fallback_equal_the_default_slots(
    case, kernel, device, monkeypatch
):
    """With two candidate slots per query, the candidates past them go to the
    overflow list (``list``: a sphere's queries, whose few extra candidates fit in
    it, so one launch) or, when it is full, to a second pass (``fallback``: a fan's
    hub queries, 94 extra candidates each, against a list of 450 entries); every
    output is bitwise that of the default 64 slots."""
    if case == "list":
        q, sphere = _near_wall(3, 400, 15, band=0.5), _sphere(2)
        points, cells = sphere.points, sphere.cells
    else:
        q, points, cells = _fan()
    q, points, cells = q.to(device), points.to(device), cells.to(device)
    default = _run(kernel, q, points, cells, monkeypatch)
    caps, pairs = [], []
    launch, ball = geometry.wp.launch, geometry._ball_candidates

    def spy(k, dim, *args, **kwargs):
        if k is geometry._ball_candidates_kernel:
            caps.append(kwargs["inputs"][13])
        return launch(k, dim, *args, **kwargs)

    def spy_ball(*args, **kwargs):
        pairs.append(ball(*args, **kwargs))
        return pairs[-1]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(geometry, "_BALL_SLOTS", 2)
        mp.setattr(geometry.wp, "launch", spy)
        mp.setattr(geometry, "_ball_candidates", spy_ball)
        two = _run(kernel, q, points, cells, monkeypatch)
    per_query = torch.bincount(pairs[0][0], minlength=q.shape[0])
    extra = int((per_query - 2).clamp_min(0).sum())
    assert extra > 0
    if case == "list":
        assert extra <= q.shape[0] and caps == [2]
    else:
        assert extra > q.shape[0] and caps == [2, int(per_query.max())]
    for a, b in zip(default, two):
        assert _bitwise(a, b)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.slow
@pytest.mark.parametrize("kernel", ["reference", "fast"])
def test_ball_search_past_2_31_slots(kernel):
    """2**25 + 64 queries, whose 64 candidate slots each pass Warp's 2**31-entry
    arrays: the last 64 queries' distances and directions equal those of the same
    queries alone, bitwise (each query's search, closest point and winding number are
    its own). Needs about 60 GiB of device memory (1.6-1.8 kB per query, measured on
    CPU at 2**20 queries): the 17.2 GB of slots, their masks and the candidates'
    closest points."""
    tail = 64
    ### A previous variant's cached blocks would count as used memory.
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 96 * 2**30:
        pytest.skip("needs 96 GiB of free device memory (it uses about 60 GiB)")
    sphere = _sphere(2)
    points, cells = sphere.points.cuda(), sphere.cells.cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.rand(2**25 + tail, 3, generator=g, device="cuda", dtype=D) * 3 - 1.5
    whole = [t[-tail:] for t in exact_boundary_geometry(q, points, cells, kernel)]
    alone = exact_boundary_geometry(q[-tail:].clone(), points, cells, kernel)
    for a, b in zip(whole, alone):
        assert torch.equal(a, b)


def test_geometry_kernel_auto_resolves_to_the_reference_off_cuda_and_honors_explicit_choices():
    """_geometry_kernel "auto" picks the fast search on CUDA only; on CPU it resolves
    to the reference, caches it, and a model forced to the fast search gives the same
    outputs bitwise."""
    sphere = _sphere(2)
    q = _near_wall(3, 200, 3, band=0.5)
    gd = {"g": torch.tensor([1.0, 0.0, 0.0], dtype=D)}
    auto = _interior(3)
    assert (
        auto._geometry_kernel == "auto"
        and auto._resolve_geometry_kernel(q) == "reference"
    )
    fast = _interior(3)
    fast._geometry_kernel = "fast"
    assert fast._resolve_geometry_kernel(q) == "fast"
    with torch.no_grad():
        ya = outputs(
            auto(boundary_meshes={"wall": sphere}, prediction_points=q, global_data=gd)
        )
        yf = outputs(
            fast(boundary_meshes={"wall": sphere}, prediction_points=q, global_data=gd)
        )
    assert all(torch.equal(ya[k], yf[k]) for k in ya)
    assert auto._geometry_kernel_cache[1] == "reference"
    if torch.cuda.is_available():
        assert auto._resolve_geometry_kernel(q.cuda()) == (
            "fast" if geometry_fast.HAS_TRITON else "reference"
        )


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("n", [1, 5, 1023, 1024, 1025, 70000])
def test_run_start_kernel_equals_the_torch_scan(n):
    """The run-start kernel gives each entry the index of the first entry of its run
    (a running maximum of the run starts), as the torch scan does, on one block and
    across block edges."""
    g = torch.Generator().manual_seed(n)
    new = torch.rand(n, generator=g) < torch.rand(1, generator=g)
    new[0] = True
    ref = torch.cummax(torch.where(new, torch.arange(n), 0), 0).values
    assert torch.equal(geometry_fast.run_start(new.cuda()).cpu(), ref)


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("d, k", [(2, 2), (3, 3), (3, 2), (2, 3)])
def test_canonical_cells_kernel_equals_the_torch_sort(d, k, dtype):
    """Ties, signed zeros, NaN and repeated vertices: the same order and parity."""
    g = torch.Generator().manual_seed(d * 10 + k)
    v = 700
    pts = torch.randint(0, 4, (v, d), generator=g).to(dtype) * 0.5
    pts[torch.rand(v, d, generator=g) < 0.03] = float("nan")
    pts[torch.rand(v, d, generator=g) < 0.05] = -0.0
    cells = torch.randint(0, v, (5000, k), generator=g)
    cells[:50, 1] = cells[:50, 0]
    ref = geometry._canonical_cells(pts, cells)
    out = geometry_fast.canonical_cells(
        pts.cuda(), cells.cuda(), geometry._canonical_cells
    )
    assert all(torch.equal(a.cpu(), b) and a.dtype == b.dtype for a, b in zip(out, ref))


def _guard_meshes():
    """(name, queries, points, cells) for the thin-cell guard, float64: caps
    and needles in a rotated, shifted cube (float32-derived and float64) and sliver
    soups at h = 1e-16 and 1e-13, random ordinary triangles with queries on their
    faces, edges and vertices, near and far, and cells of zero area (coincident and
    collinear vertices) beside others."""
    for kind in ("cap", "needle"):
        for rho in (1e-3, 1e-6):
            p, c, _ = _capped_cube(rho, kind)
            g = torch.Generator().manual_seed(int(rho * 1e7) + len(kind))
            q = torch.cat(
                [
                    _face_queries(g, p[c[0]], rho, 40),
                    torch.rand(80, 3, dtype=D, generator=g) * 1.4 - 0.2,
                ]
            )
            rot, shift = _rotation(7), torch.tensor([0.3, -0.2, 0.7], dtype=D)
            q, p = q @ rot.T + shift, p @ rot.T + shift
            yield f"{kind} {rho} float32", q.float().double(), p.float().double(), c
            yield f"{kind} {rho} float64", q, p, c
    for seed in (0, 1):
        for h in (1e-16, 1e-13):
            p, c, q = _soup(seed, h)
            yield f"soup {seed} {h}", q, p, c
    g = torch.Generator().manual_seed(5)
    tri = torch.randn(64, 3, 3, dtype=D, generator=g)
    b = torch.rand(64, 3, dtype=D, generator=g)
    t = torch.rand(64, 1, dtype=D, generator=g)
    q = torch.cat(
        [
            ((b / b.sum(1, keepdim=True))[:, :, None] * tri).sum(1),
            tri[:, 0] + t * (tri[:, 1] - tri[:, 0]),
            tri.reshape(-1, 3),
            torch.randn(64, 3, dtype=D, generator=g),
            1e3 * torch.randn(64, 3, dtype=D, generator=g),
        ]
    )
    cells = torch.arange(192).reshape(-1, 3)
    yield (
        "ordinary float32",
        q.float().double(),
        tri.reshape(-1, 3).float().double(),
        cells,
    )
    yield "ordinary float64", q, tri.reshape(-1, 3), cells
    p = torch.randn(12, 3, dtype=D, generator=g)
    p[3] = p[2]
    p[5] = 0.25 * p[4] + 0.75 * p[6]
    p[8] = 0.5 * (p[7] + p[9])
    c = torch.tensor(
        [[0, 1, 2], [2, 3, 1], [4, 5, 6], [7, 8, 9], [9, 10, 11], [1, 1, 1], [0, 4, 8]]
    )
    yield "zero area", torch.cat([p, torch.randn(60, 3, dtype=D, generator=g)]), p, c


def _guard_pairs(q, p, c, device):
    """Every query against every canonical cell: queries, cells, zero-area flags."""
    cells, _ = geometry._canonical_cells(p, geometry._weld(p)[c])
    s = p[cells]
    flat, any_flat = geometry._zero_area(s, cells)
    qi = torch.arange(q.shape[0]).repeat_interleave(cells.shape[0])
    ki = torch.arange(cells.shape[0]).repeat(q.shape[0])
    return q[qi].to(device), s[ki].to(device), flat[ki].to(device) if any_flat else None


def _pairs_of(case, device="cuda"):
    """:func:`_guard_pairs` of the set ``case`` of :func:`_guard_meshes`."""
    return _guard_pairs(*next(m for m in _guard_meshes() if m[0] == case)[1:], device)


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("switch", [1, float("inf")])
@pytest.mark.parametrize("case", [c[0] for c in _guard_meshes()] + ["empty"])
def test_guard_kernel_equals_the_torch_weights_bitwise(case, switch, monkeypatch):
    """The fused weights (Ericson's, the guard and the accurate point, the zero-area
    cells' segments) are the torch code's bitwise, with the switch as set and with it
    never taken; on the caps and needles the switch fires. A column-major ``q`` takes
    the torch code."""
    if case == "empty":
        q, s, flat = torch.zeros(0, 3, dtype=D), torch.zeros(0, 3, 3, dtype=D), None
        q, s = q.cuda(), s.cuda()
    else:
        q, s, flat = _pairs_of(case)
    monkeypatch.setattr(geometry, "_SWITCH_UNITS", switch)
    ref = geometry._closest_weights(q, s, flat)
    fast = geometry._closest_weights(q, s, flat, fast=True)
    assert torch.equal(ref.view(torch.int64), fast.view(torch.int64))
    q = q.T.contiguous().T
    ref = geometry._closest_weights(q, s, flat)
    fast = geometry._closest_weights(q, s, flat, fast=True)
    assert torch.equal(ref.view(torch.int64), fast.view(torch.int64))
    if switch == 1 and case.startswith(("cap", "needle")):
        monkeypatch.setattr(geometry, "_SWITCH_UNITS", float("inf"))
        assert bool((geometry._closest_weights(q, s, flat) != ref).any())


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("n", [1, 7, 255])
def test_guard_kernel_on_a_partial_block(n, monkeypatch):
    """A single partial block of pairs, the switched ones first, gives the torch
    weights bitwise."""
    q, s, flat = _pairs_of("cap 0.001 float64")
    ref = geometry._closest_weights(q, s, flat)
    monkeypatch.setattr(geometry, "_SWITCH_UNITS", float("inf"))
    switched = (geometry._closest_weights(q, s, flat) != ref).any(-1)
    monkeypatch.undo()
    rows = torch.cat([switched.nonzero()[:, 0], (~switched).nonzero()[:, 0]])[:n]
    q, s, flat = q[rows], s[rows], None if flat is None else flat[rows]
    ref = geometry._closest_weights(q, s, flat)
    fast = geometry._closest_weights(q, s, flat, fast=True)
    assert bool(switched[rows[0]])
    assert torch.equal(ref.view(torch.int64), fast.view(torch.int64))


@pytest.mark.cuda
@requires_cuda_triton
def test_guard_kernel_without_guarded_pairs(monkeypatch):
    """Pairs of which none is guarded (far queries of a well-shaped triangle) give the
    torch weights bitwise."""
    g = torch.Generator().manual_seed(3)
    q = (1e2 * torch.randn(300, 3, dtype=D, generator=g)).cuda()
    s = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=D).expand(300, 3, 3)
    s = s.contiguous().cuda()
    ### (the premise, read where the torch code runs: no pair takes the accurate point)
    with ran(geometry._accurate_weights) as r:
        ref = geometry._closest_weights(q, s)
    assert r.count(geometry._accurate_weights) == 0

    def unguarded(*args):
        raise AssertionError("a guarded pair")

    monkeypatch.setattr(geometry, "_accurate_weights", unguarded)
    fast = geometry._closest_weights(q, s, fast=True)
    assert torch.equal(ref.view(torch.int64), fast.view(torch.int64))


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("case", ["ordinary float64", "zero area"])
def test_guard_kernel_with_nan_coordinates(case):
    """NaN coordinates in queries and cells give the torch weights bitwise, NaN
    payloads included."""
    q, s, flat = _pairs_of(case)
    q[::97, 1] = float("nan")
    s[::89, 2, 0] = float("nan")
    ref = geometry._closest_weights(q, s, flat)
    fast = geometry._closest_weights(q, s, flat, fast=True)
    assert bool(ref.isnan().any())
    assert torch.equal(ref.view(torch.int64), fast.view(torch.int64))


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("columns", [False, True], ids=["rows", "columns"])
@pytest.mark.parametrize("case", [c[0] for c in _guard_meshes()])
def test_fast_search_equals_the_reference_on_thin_cells(case, columns):
    """The fast op's outputs are the reference op's, bitwise, on the guard's sets,
    with the queries row-major and column-major."""
    _, q, p, c = next(m for m in _guard_meshes() if m[0] == case)
    q, p = q.cuda(), p.cuda()
    if columns:
        q = q.T.contiguous().T
    cells, parity = geometry._canonical_cells(p, geometry._weld(p)[c.cuda()])
    s = p[cells]
    n64 = parity[:, None].double() * compute_cell_normals(s[:, 1:] - s[:, :1])
    ref = geometry._closest_candidates(q, p, cells, parity, n64)
    fast = geometry._closest_candidates_fast(q, p, cells, parity, n64)
    for a, b in zip(ref, fast):
        assert _bitwise(a, b)


def test_guard_kernel_falls_back_to_the_torch_code_off_cuda(monkeypatch):
    """Off CUDA the fast weights are the torch code's, from the torch code itself."""
    q, s, flat = _pairs_of("zero area", "cpu")
    calls = []
    closest = geometry._closest_weights

    def spy(*args):
        calls.append(args)
        return closest(*args)

    monkeypatch.setattr(geometry, "_closest_weights", spy)
    fast = closest(q, s, flat, fast=True)
    assert len(calls) == 1
    assert torch.equal(fast.view(torch.int64), closest(q, s, flat).view(torch.int64))


@pytest.mark.parametrize("dim", [2, 3])
def test_the_tie_certificate_reads_every_pair_in_3d_and_the_tie_rows_in_2d(
    dim, monkeypatch
):
    """``_certified_tied`` takes every candidate pair of the 3-D search (the ball
    search keeps one or two per query, most of them tie rows), so the host need not
    learn which are tie rows before the winding traversal is launched. The 2-D brute
    force keeps every segment within its rounding of the least distance, tens to
    hundreds per query beside a fine body inside a far field: there the certificate
    takes the tie rows alone, where every pair of rows would be much slower."""
    if dim == 2:
        body, far = _circle(512), _circle(64)
        points = torch.cat([body.points, 1000 * far.points])
        cells = torch.cat([body.cells, far.cells + body.points.shape[0]])
        search = geometry._segment_candidates
    else:
        mesh = _sphere(2)
        points, cells = mesh.points, mesh.cells
        search = geometry._ball_candidates
    q = _near_wall(dim, 200, 0, band=0.2)
    certified = reaches(monkeypatch, geometry, "_certified_tied")
    with ran(search) as r:
        exact_boundary_geometry(q.float(), points.float(), cells)
    (_, li, tie, *_), _ = certified[0]
    candidates = r.returns(search)[0][0].shape[0]
    if dim == 2:
        assert bool(tie.all()) and li.shape[0] < candidates
    else:
        assert li.shape[0] == candidates
