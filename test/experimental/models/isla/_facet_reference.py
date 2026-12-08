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

"""A plain copy of the interpolated-normal direction (``_facet_normals``): each
corner normal sums a padded table of its vertex's corners, and each vertex's cone
is built on its own, its corners, their order and its sides found in exact
rational arithmetic, not from the live module's batched signs. The live direction
must equal it bitwise in the distance and the tables, and in the direction and its
gradient in the queries wherever no vertex row is read; at the queries that read a
vertex row they agree to rounding (the comparison allows 8 ulps of the largest
direction, and 1e5 float64 or 1e3 float32 ulps of the largest gradient, which the
cones' different operation orders spread), as do the gradients in the vertices
where they are compared. It shares the live module's edge rule and helpers."""

import functools
import math
from fractions import Fraction
from typing import NamedTuple

import torch
from jaxtyping import Float, Int

from physicsnemo.experimental.models.isla._facet_normals import (
    _cross,
    _direction,
    _edge_tilt,
    _exp,
    _first_copies,
    _log,
    _safe_div,
    _transport,
    _unit,
    _vertex_turn,
    _winding,
)
from physicsnemo.experimental.models.isla._geometry import (
    _blend_pieces,
    _closest_features,
    _grouped_min_norm,
    _rebuilt_features,
    _signed_geometry,
    _zero_area,
)


class _FacetTables(NamedTuple):
    """The per-cell, per-edge and per-vertex tables of the interpolated normals of a
    triangle surface (:func:`_facet_tables`). Half-edge ``3 f + k`` is cell ``f``'s
    edge opposite its corner ``k``."""

    normals: torch.Tensor  # (F, 3) unit normals (zero on a cell without one)
    valid: torch.Tensor  # (F,) the cell has nonzero area and a normal
    corner_normals: torch.Tensor  # (F, 3, 3)
    #: (3F,) the other half-edge of a manifold edge (itself otherwise)
    partner: torch.Tensor
    #: (3F, 2) the partner cell's corners of the edge's two vertices
    partner_slots: torch.Tensor
    manifold: torch.Tensor  # (3F,) an edge of exactly two cells
    border: torch.Tensor  # (3F,) an edge of one cell


class _SegmentTables(NamedTuple):
    """The tables of the interpolated normals of a polyline (:func:`_segment_tables`).
    Corner ``2 f + j`` is segment ``f``'s end ``j``."""

    normals: torch.Tensor  # (F, 2)
    valid: torch.Tensor  # (F,)
    end_normals: torch.Tensor  # (F, 2, 2)
    partner: torch.Tensor  # (2F,)
    manifold: torch.Tensor  # (2F,)
    border: torch.Tensor  # (2F,)


def _corner_angles(tri: torch.Tensor) -> torch.Tensor:
    """The interior angle of each triangle ``(F, 3, 3)`` at each corner ``(F, 3)``."""
    out = []
    for j in range(3):
        a, b = tri[:, (j + 1) % 3] - tri[:, j], tri[:, (j + 2) % 3] - tri[:, j]
        out.append(torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1)))
    return torch.stack(out, 1)


def _corner_normals(
    normals: torch.Tensor, weights: torch.Tensor, cells: torch.Tensor
) -> torch.Tensor:
    """The corner normals ``(F, k, d)``: each corner's sum over a padded table of the
    corners at its vertex (in their stable order by vertex), column by column."""
    nf, k = cells.shape
    dev = cells.device
    flat_v = cells.reshape(-1)
    order = torch.sort(flat_v, stable=True)[1]
    _, inv, counts = torch.unique_consecutive(
        flat_v[order], return_inverse=True, return_counts=True
    )
    slot = (
        torch.arange(order.numel(), device=dev)
        - (torch.cumsum(counts, 0) - counts)[inv]
    )
    table = torch.full(
        (counts.numel(), int(counts.max())), -1, dtype=torch.long, device=dev
    )
    table[inv, slot] = order
    group = torch.empty_like(order).index_copy_(0, order, inv)
    cell = torch.arange(nf * k, device=dev) // k
    own = normals[cell]
    acc = torch.zeros_like(own)
    for o in range(table.shape[1]):
        other = table[group, o]
        present = other >= 0
        other = other.clamp_min(0)
        n_g = normals[cell[other]]
        c = (own * n_g).sum(-1)
        w = (
            torch.where(present, weights.reshape(-1)[other], 0.0)
            * c.clamp_min(0).square()
        )
        acc = acc + w[:, None] * n_g
    length = acc.norm(dim=-1, keepdim=True)
    good = length > 0
    return torch.where(good, acc / torch.where(good, length, 1.0), own).view(nf, k, -1)


def _facet_tables(
    points: torch.Tensor, cells: torch.Tensor, normals: torch.Tensor
) -> _FacetTables:
    """The tables of the interpolated normals of the surface ``points`` ``(V, 3)``
    (float64), ``cells`` ``(F, 3)`` (welded, canonical) with their unit ``normals``
    ``(F, 3)`` (float64, oriented)."""
    nf, nv, dev = cells.shape[0], points.shape[0], cells.device
    tri = points[cells]
    flat, _ = _zero_area(tri.detach(), cells)
    valid = ~flat & ((normals.detach() * normals.detach()).sum(-1) > 0.5)
    stand_in = torch.eye(3, dtype=tri.dtype, device=dev)
    ang = torch.where(
        valid[:, None],
        _corner_angles(torch.where(valid[:, None, None], tri, stand_in)),
        0.0,
    )
    corner_normals = _corner_normals(normals, ang, cells)
    ### The half-edges, grouped by their (unordered) vertex pair; a cell without a
    ### normal takes no part (a key of its own).
    he = torch.arange(3 * nf, device=dev)
    va, vb = cells[:, [1, 2, 0]].reshape(-1), cells[:, [2, 0, 1]].reshape(-1)
    key = torch.where(
        valid.repeat_interleave(3),
        torch.minimum(va, vb) * nv + torch.maximum(va, vb),
        -1 - he,
    )
    s, order = torch.sort(key, stable=True)
    _, inv, counts = torch.unique_consecutive(
        s, return_inverse=True, return_counts=True
    )
    count = torch.empty_like(he).index_copy_(0, order, counts[inv])
    same_next = torch.cat([s[1:] == s[:-1], s.new_zeros(1, dtype=torch.bool)])
    other = torch.where(same_next, order.roll(-1), order.roll(1))
    partner = torch.empty_like(he).index_copy_(0, order, other)
    manifold = count == 2
    partner = torch.where(manifold, partner, he)
    g_he = partner // 3
    ### The partner cell's corners at the edge's vertices va, vb.
    kp = partner % 3
    first = (kp + 1) % 3
    at_first = cells[g_he, first] == va
    partner_slots = torch.stack(
        [
            torch.where(at_first, first, (kp + 2) % 3),
            torch.where(at_first, (kp + 2) % 3, first),
        ],
        -1,
    )
    return _FacetTables(
        normals, valid, corner_normals, partner, partner_slots, manifold, count == 1
    )


def _segment_tables(
    points: torch.Tensor, cells: torch.Tensor, normals: torch.Tensor
) -> _SegmentTables:
    """The tables of the interpolated normals of the polyline ``points`` ``(V, 2)``,
    ``cells`` ``(F, 2)`` (welded, canonical) with their unit ``normals`` ``(F, 2)``."""
    nf, nv, dev = cells.shape[0], points.shape[0], cells.device
    valid = (cells[:, 0] != cells[:, 1]) & (
        (normals.detach() * normals.detach()).sum(-1) > 0.5
    )
    weights = valid[:, None].to(normals.dtype).expand(nf, 2)
    end_normals = _corner_normals(normals, weights, cells)
    corner = torch.arange(2 * nf, device=dev)
    key = torch.where(valid.repeat_interleave(2), cells.reshape(-1), nv + corner)
    s, order = torch.sort(key, stable=True)
    _, inv, counts = torch.unique_consecutive(
        s, return_inverse=True, return_counts=True
    )
    count = torch.empty_like(corner).index_copy_(0, order, counts[inv])
    manifold = count == 2
    partner = corner.clone()
    pairs = order[counts[inv] == 2].view(-1, 2)  # the two corners of each vertex of two
    partner[pairs[:, 0]], partner[pairs[:, 1]] = pairs[:, 1], pairs[:, 0]
    return _SegmentTables(normals, valid, end_normals, partner, manifold, count == 1)


def _rational(p: torch.Tensor) -> list:
    """The coordinates ``(3,)`` of a point as exact fractions."""
    return [Fraction(float(c)) for c in p.tolist()]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _crossq(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _sign(x) -> int:
    return (x > 0) - (x < 0)


def _rule(w, edge):
    """An edge's tilt at the unit ``w`` ``(3,)``: the edge rule's, read on its arc and
    carried to ``w``, or none at a non-manifold edge."""
    if not edge["arc"]:
        return torch.zeros_like(w)
    n_f, n_g, c_f, c_g, e = (x[None] for x in edge["rule"])
    read, tilt = _edge_tilt(
        w[None], e, n_f, n_g, c_f, c_g, torch.tensor([edge["border"]], device=w.device)
    )
    return _transport(tilt, read, w[None])[0]


def _cone(points: torch.Tensor, cells: torch.Tensor, t: _FacetTables, v: int) -> dict:
    """The cone ``K = {w : w . e <= 0}`` of vertex ``v`` over its edges, built per
    vertex as the VERTEX prototype builds it: its edges (sorted by neighbour, each
    with its cells' rule), and where ``K`` is pointed with an interior its corners in
    cyclic order with each side's edge and the edge's values at the side's ends. The
    combinatorics in exact rational arithmetic: the candidate corners ``s (e_a x
    e_b)`` of every pair of edges, kept where ``s (e_a x e_b) . e_i <= 0`` for every
    ``i``, merged where they are the same ray, ordered by angle about their sum; a
    side's edge is the one whose plane holds both its corners."""
    at = ((cells == v).any(1) & t.valid).nonzero()[:, 0].tolist()
    nbr_cells: dict[int, list[int]] = {}
    for f in at:
        for w in cells[f].tolist():
            if w != v:
                nbr_cells.setdefault(w, []).append(f)
    nbrs = sorted(nbr_cells)

    def slot(f):
        return int((cells[f] == v).nonzero()[0, 0])

    edges = []
    for w in nbrs:
        own = nbr_cells[w]
        edge = {"offset": points[w] - points[v], "cells": own, "arc": len(own) <= 2}
        if len(own) <= 2:
            f, g = own[0], own[-1]
            n_f = t.normals[f]
            ### f's directed edge: v to w where w is f's next corner after v
            forward = int((cells[f] == w).nonzero()[0, 0]) == (slot(f) + 1) % 3
            wind = float(_winding(points[cells[f]][None].detach(), n_f[None])[0])
            edge["rule"] = (
                t.normals[f],
                t.normals[g],
                t.corner_normals[f, slot(f)],
                t.corner_normals[g, slot(g)],
                (wind if forward else -wind) * edge["offset"],
            )
            edge["border"] = len(own) == 1
        edge["unit"] = edge["offset"] / edge["offset"].norm()
        edges.append(edge)
    cone = {"edges": edges, "interior": False}
    q = [_sub(_rational(points[w]), _rational(points[v])) for w in nbrs]
    n = len(nbrs)
    if not any(
        _dot(_crossq(q[a], q[b]), q[i]) != 0
        for a in range(n)
        for b in range(n)
        for i in range(n)
    ):
        return cone  # (every edge in one plane: K is not pointed)
    corners = []  # [rational ray, generating pairs (a, b, s)]
    for a in range(n):
        for b in range(a + 1, n):
            x = _crossq(q[a], q[b])
            if not any(x):
                continue
            for s in (1, -1):
                if all(s * _dot(x, q[i]) <= 0 for i in range(n)):
                    ray = [s * c for c in x]
                    for c in corners:
                        if not any(_crossq(c[0], ray)) and _dot(c[0], ray) > 0:
                            c[1].append((a, b, s))
                            break
                    else:
                        corners.append([ray, [(a, b, s)]])
    if len(corners) < 3:
        return cone  # (K is a ray, a wedge in a plane or the origin)
    z = [sum(c[0][i] for c in corners) for i in range(3)]
    zz = _dot(z, z)
    proj = [[c[0][i] - _dot(c[0], z) / zz * z[i] for i in range(3)] for c in corners]
    u1 = proj[0]
    u2 = _crossq(z, u1)

    def turn(p):
        x, y = _dot(p, u1), _dot(p, u2)
        return (0 if y > 0 or (y == 0 and x > 0) else 1), x, y

    def before(i, j):
        hi, xi, yi = turn(proj[i])
        hj, xj, yj = turn(proj[j])
        if hi != hj:
            return hi - hj
        return -_sign(xi * yj - yi * xj)

    order = sorted(range(len(corners)), key=functools.cmp_to_key(before))
    corners = [corners[i] for i in order]
    sides = []
    for i, (ray, gen) in enumerate(corners):
        nxt = corners[(i + 1) % len(corners)]
        common = [
            k for k in range(n) if _dot(ray, q[k]) == 0 and _dot(nxt[0], q[k]) == 0
        ]
        assert len(common) == 1, (v, common)
        sides.append((i, (i + 1) % len(corners), common[0]))
    vectors = []
    for ray, gen in corners:
        a, b, s = gen[0]
        vectors.append(
            s
            * torch.nn.functional.normalize(
                torch.linalg.cross(edges[a]["offset"], edges[b]["offset"]), dim=0
            )
        )

    def value(i, k):
        """Edge k's tilt at corner i: exactly toward +-N_g at a corner that is a
        normal of one of the edge's cells (two of that cell's edges span it)."""
        ray, gen = corners[i]
        edge = edges[k]
        if edge["arc"]:
            for a, b, s in gen:
                for g, cn in zip(edge["cells"], edge["rule"][2:4]):
                    if g in nbr_cells[nbrs[a]] and g in nbr_cells[nbrs[b]]:
                        sg = _sign(_dot(ray, _rational(t.normals[g])))
                        return _log(vectors[i], sg * cn)
        return _rule(vectors[i], edge)

    cone["sides"] = [
        (vectors[i], vectors[j], value(i, k), value(j, k), k) for i, j, k in sides
    ]
    cone["interior"] = True
    return cone


def _cone_value(cone: dict, omega: torch.Tensor) -> torch.Tensor:
    """The vertex rule's tilt at unit ``omega`` ``(3,)`` over ``cone``: mean-value
    coordinates in omega's exponential chart on the corners' tilts carried to omega,
    the at-corner, on-side and outside-by-rounding guards, and on a cone with no
    interior the tilt of the edge with the largest ``omega . e``."""
    edges = cone["edges"]
    if not cone["interior"]:
        k = int(torch.stack([(e["unit"] * omega).sum() for e in edges]).argmax())
        return _rule(omega, edges[k])
    side_dot = torch.stack(
        [(edges[k]["unit"] * omega).sum() for *_, k in cone["sides"]]
    )
    if bool((side_dot > 0).any()):
        return _rule(omega, edges[cone["sides"][int(side_dot.argmax())][4]])
    num, total = torch.zeros_like(omega), torch.zeros_like(omega[0])
    for s, (ca, cb, xa, xb, _) in enumerate(cone["sides"]):
        da, db = ca - (ca * omega).sum() * omega, cb - (cb * omega).sum() * omega
        sa, sb = da.norm(), db.norm()
        ra, rb = (
            torch.atan2(sa, (ca * omega).sum()),
            torch.atan2(sb, (cb * omega).sum()),
        )
        ta, tb = _transport(xa, ca, omega), _transport(xb, cb, omega)
        if sa == 0:
            return ta
        if sb == 0:
            continue
        cross = (torch.linalg.cross(da, db) * omega).sum().abs()
        dot = (da * db).sum()
        if dot < 0 and (side_dot[s] == 0 or cross == 0):
            return (rb * ta + ra * tb) / (ra + rb)
        tan = cross / (sa * sb + dot) if dot >= 0 else (sa * sb - dot) / cross
        num = num + tan * (ta / ra + tb / rb)
        total = total + tan * (1 / ra + 1 / rb)
    return num / total


def _interpolated_direction(
    x, points, cells, idx, weights, tied, on_wall, u, t: _FacetTables
):
    """The direction :math:`N` ``(Q, 3)`` (float64) of the queries ``x`` (float64)."""
    corners = cells[idx]
    tri = points[corners]
    pos = weights > 0
    region = pos.sum(-1)
    n_c, nc_c = t.normals[idx], t.corner_normals[idx]
    use = t.valid[idx] & ~tied
    ### Inside a cell.
    e1, e2, r = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], x - tri[:, 0]
    g11, g12, g22 = (e1 * e1).sum(-1), (e1 * e2).sum(-1), (e2 * e2).sum(-1)
    r1, r2 = (r * e1).sum(-1), (r * e2).sum(-1)
    det = g11 * g22 - g12 * g12
    ok = det > 0
    b1, b2 = (
        _safe_div(g22 * r1 - g12 * r2, det, ok),
        _safe_div(g11 * r2 - g12 * r1, det, ok),
    )
    b = torch.where(ok[:, None], torch.stack([1 - b1 - b2, b1, b2], -1), weights)
    b = weights + (b - b.detach())
    out, good = _unit((b[..., None] * nc_c).sum(1))
    out = torch.where(((u * n_c).sum(-1) >= 0)[:, None], out, -out)
    use = use & torch.where(region == 3, good, True)
    ### Inside an edge.
    rows = ((region == 2) & use).nonzero()[:, 0]
    if rows.numel():
        k = (~pos[rows]).to(torch.int8).argmax(-1)
        f = idx[rows]
        ia, ib = (k + 1) % 3, (k + 2) % 3
        a, ab = tri[rows, ia], tri[rows, ib] - tri[rows, ia]
        ab2 = (ab * ab).sum(-1)
        s = _safe_div(((x[rows] - a) * ab).sum(-1), ab2, ab2 > 0)
        s = weights[rows, ib] + (s - s.detach())
        omega = _direction(x[rows] - (a + s[:, None] * ab))
        omega = torch.where(on_wall[rows, None], u[rows], omega)
        h = 3 * f + k
        g = t.partner[h] // 3
        ga, gb = t.partner_slots[h].unbind(-1)
        n_f = t.corner_normals[f, ia] + s[:, None] * (
            t.corner_normals[f, ib] - t.corner_normals[f, ia]
        )
        n_g = t.corner_normals[g, ga] + s[:, None] * (
            t.corner_normals[g, gb] - t.corner_normals[g, ga]
        )
        e = ab * _winding(tri[rows].detach(), n_c[rows])[:, None]
        read, tilt = _edge_tilt(
            omega, e, n_c[rows], t.normals[g], n_f, n_g, t.border[h]
        )
        out = out.index_put((rows,), _exp(read, tilt))
        use = use.index_put((rows,), t.manifold[h] | t.border[h])
    ### At a vertex: the vertex rule over its cone, one vertex at a time.
    rows = ((region == 1) & use).nonzero()[:, 0]
    cones = {}
    for r in rows.tolist():
        v = int(corners[r, int(pos[r].to(torch.int8).argmax())])
        if v not in cones:
            cones[v] = _cone(points, cells, t, v)
        omega = _direction(x[r] - points[v])
        omega = torch.where(on_wall[r], u[r], omega)
        n_v = _exp(omega, _cone_value(cones[v], omega))
        out = out.index_put((torch.tensor([r]),), n_v[None])
    return torch.where(use[:, None], out, u)


def _segment_direction(
    x, points, cells, idx, weights, tied, on_wall, u, t: _SegmentTables
):
    """The direction :math:`N` ``(Q, 2)`` (float64) of the queries ``x`` (float64)."""
    corners = cells[idx]
    seg = points[corners]
    pos = weights > 0
    region = pos.sum(-1)
    n_c, e_c = t.normals[idx], t.end_normals[idx]
    use = t.valid[idx] & ~tied
    a, ab = seg[:, 0], seg[:, 1] - seg[:, 0]
    ab2 = (ab * ab).sum(-1)
    s = _safe_div(((x - a) * ab).sum(-1), ab2, ab2 > 0)
    s = weights[:, 1] + (s - s.detach())
    out, good = _unit(e_c[:, 0] + s[:, None] * (e_c[:, 1] - e_c[:, 0]))
    out = torch.where(((u * n_c).sum(-1) >= 0)[:, None], out, -out)
    use = use & torch.where(region == 2, good, True)
    rows = ((region == 1) & use).nonzero()[:, 0]
    if rows.numel():
        j = pos[rows].to(torch.int8).argmax(-1)
        omega = _direction(x[rows] - points[corners[rows, j]])
        omega = torch.where(on_wall[rows, None], u[rows], omega)
        c = 2 * idx[rows] + j
        g = t.partner[c] // 2
        free = t.border[c]
        n_f, v_f = n_c[rows], e_c[rows, j]
        n_g = torch.where(free[:, None], -n_f, t.normals[g])
        v_g = torch.where(free[:, None], -v_f, t.end_normals[g, t.partner[c] % 2])
        out_of_end = (seg[rows, 0] - seg[rows, 1]) * torch.where(j == 0, 1.0, -1.0)[
            :, None
        ]
        half = torch.where(
            _cross(n_f, out_of_end.detach())[:, 0] >= 0, math.pi, -math.pi
        )
        phi = torch.where(
            free, half, torch.atan2(_cross(n_f, n_g)[:, 0], (n_f * n_g).sum(-1))
        )
        out = out.index_put((rows,), _vertex_turn(omega, n_f, n_g, v_f, v_g, phi))
        use = use.index_put((rows,), t.manifold[c] | free)
    return torch.where(use[:, None], out, u)


def interpolated_normal_geometry(
    query_points: Float[torch.Tensor, "queries dim"],
    points: Float[torch.Tensor, "vertices dim"],
    cells: Int[torch.Tensor, "cells dim"],
    kernel: str = "reference",
    blend: bool = False,
) -> tuple[Float[torch.Tensor, " queries"], Float[torch.Tensor, "queries dim"]]:
    r"""Signed distance and interpolated-normal direction from a boundary surface to
    each query, as the live module's (with ``blend``, blended over the pieces by
    the smooth direction's weights)."""
    features, pairs, (canon, parity, n64, idx, weights), pair_search, ties = (
        _closest_features(query_points, points, cells, kernel)
    )
    n_q = idx.shape[0]
    if not blend:
        pairs = None
        ties = tuple(t[ties[0] < n_q] for t in ties)
    d, u = _signed_geometry(*features)
    tied, on_wall = features[3], features[7]
    pts = points.to(query_points.dtype).double()
    x = query_points.double()
    ### The tie rows off the surface, each with its own closest-point direction.
    of_row, wall = torch.arange(n_q, device=idx.device), on_wall
    if pairs is not None:
        of_row, wall = torch.cat([of_row, pairs[1]]), torch.cat([wall, pairs[0][7]])
    tie_row, tie_cell, tie_w = (t[~wall[ties[0]]] for t in ties)
    no = torch.zeros_like(tie_row, dtype=torch.bool)
    tie_x = query_points[of_row[tie_row]]
    tie_u = _signed_geometry(
        *_rebuilt_features(
            tie_x,
            points.to(tie_x.dtype),
            canon,
            parity,
            n64,
            tie_cell,
            no,
            torch.zeros_like(tie_x),
            torch.ones_like(tie_x[:, 0]),
            no,
            tie_w,
        )
    )[1]
    closest = [idx, tie_cell, idx[:0] if pairs is None else pair_search[0]]
    n64, both = _first_copies(canon, parity, n64, torch.cat(closest))
    idx, tie_idx, pair_idx = both.split([c.shape[0] for c in closest])
    if query_points.shape[-1] == 3:
        tables, direction = _facet_tables(pts, canon, n64), _interpolated_direction
    else:
        tables, direction = _segment_tables(pts, canon, n64), _segment_direction
    ### The queries' rows and the tie rows in one call, as the live module's; at a tie
    ### off the surface, the least-norm point of the tied cells' own directions.
    n = direction(
        torch.cat([x, x[of_row[tie_row]]]),
        pts,
        canon,
        torch.cat([idx, tie_idx]),
        torch.cat([weights, tie_w]),
        torch.cat([tied, no]),
        torch.cat([on_wall, no]),
        torch.cat([u.double(), tie_u.double()]),
        tables,
    )
    at_tie = _grouped_min_norm(tie_row, n[n_q:].detach(), of_row.shape[0])
    n = torch.where((tied & ~on_wall)[:, None], at_tie[:n_q], n[:n_q])
    if pairs is not None:
        pair_features, pq, pp, nearest = pairs
        d_k, u_k = _signed_geometry(*pair_features)
        n_k = direction(
            x[pq],
            pts,
            canon,
            pair_idx,
            pair_search[1],
            pair_features[3],
            pair_features[7],
            u_k.double(),
            tables,
        )
        n_k = torch.where(
            (pair_features[3] & ~pair_features[7])[:, None], at_tie[n_q:], n_k
        )
        n = _blend_pieces(d, n, tied, d_k, n_k, pq, pp, nearest)
    return d, n.to(query_points.dtype)
