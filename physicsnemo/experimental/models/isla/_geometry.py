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

r"""ISLA's geometric statistics of the boundary.

:func:`rms_pairwise_distance` is the model's one length unit, a quadrature over
the boundary tokens; :func:`_closest_features` and :func:`_signed_geometry` give
the prediction points' built-in signed distance and direction to the boundary
*surface*, from the exact closest point on its cells. Both are built from
differences of positions only, so they refer to no frame origin."""

import bisect
import functools
import math
from typing import Any

import torch
import warp as wp
from jaxtyping import Float, Int

from physicsnemo.core.function_spec import FunctionSpec
from physicsnemo.experimental.models.isla import _geometry_fast as geometry_fast
from physicsnemo.experimental.models.isla._second_stream import SideStream, run_set_aside
from physicsnemo.mesh.geometry import compute_cell_normals
from physicsnemo.mesh.spatial import canonical_frame, frame_coordinates
from physicsnemo.mesh.spatial.bvh import _compute_morton_codes
from physicsnemo.mesh.spatial.cluster_tree import _WARP_MAX_ELEMENTS as WARP_MAX_ELEMENTS
from physicsnemo.mesh.utilities._duplicate_detection import vectorized_connected_components
from physicsnemo.nn.functional.geometry.sdf import _closest_point_weights
from physicsnemo.utils._index_tuple_ops import unique_rows

### The (query, cell) pairs per chunk of the two-dimensional search, and the (point,
### direction) pairs per chunk of the least-norm solver: a bound on their blocks.
### Both run in a custom op, so their loops over chunks do not specialize a dynamic
### query count under torch.compile.
_SEARCH_PAIRS = 2**23

#: The softening of the logarithmic length channels, in the frame's length unit
#: (:func:`soft_log_length` gives its reason).
LENGTH_SOFTENING = 1e-6

#: The far-field criterion of the winding number that signs the distance
#: (:func:`_packed_winding_sum`; Barill et al. 2018's ``beta``): a BVH node's
#: expansion stands in for its cells when the query lies farther than this many node
#: radii from its centre. A performance setting, like the tree read's
#: ``TREE_READ_THETA``: the error falls to zero as it grows. At 3 its error against
#: the exact sum (float64, 3,000 queries in the box twice the shape's, centred on it)
#: is at most 2.5e-2 (median 4.5e-4) on an icosphere of 5,120 triangles, 1.2e-2 on a
#: torus, and 3.7e-3 on a cube with a face removed. Off a closed or double-sided
#: surface the exact ``w`` is an integer, half away from the threshold, so the sign
#: is the surface's. The sign can depend on the tree only where the exact ``|w -
#: sigma / 2|`` is below that error (behind an isolated sheet, across a hole).
WINDING_NUMBER_BETA = 3.0


def soft_log_length(s: torch.Tensor) -> torch.Tensor:
    r"""The logarithmic channel of a signed length ``s`` in the frame's length unit:
    :math:`\operatorname{asinh}(s / \varepsilon)`.

    For :math:`\lvert s \rvert \gg \varepsilon` it is
    :math:`\operatorname{sign}(s) \log(2 \lvert s \rvert / \varepsilon)` up to
    :math:`O((\varepsilon / s)^2)`, so it resolves the distances to a wall over many
    decades, as a logarithm does. Near zero it is linear, :math:`s / \varepsilon`:
    odd, smooth and continuous through :math:`s = 0`, with slope at most
    :math:`1 / \varepsilon`. Lupton, Gunn and Szalay (1999, "asinh magnitudes")
    soften a logarithm the same way at the noise level of what it measures. A signed
    logarithm :math:`\operatorname{sign}(s) \log(\lvert s \rvert + \epsilon)` instead
    jumps by :math:`2 \lvert \log \epsilon \rvert` at :math:`s = 0`. A point on a
    wall, whose distance is zero or a rounding error of either sign, then gets a code
    that rounding or a rigid motion can change by tens.

    The softening :math:`\varepsilon = 10^{-6}` is a numerical resolution, not a
    model parameter. It is in the frame's length unit, so the channel is invariant to
    a uniform scaling of the geometry. It is about 17 times float32's unit roundoff
    :math:`2^{-24}`, the resolution of a distance relative to the frame's length
    wherever the geometry sits in its domain. The channel is linear for
    :math:`\lvert s \rvert` below :math:`\varepsilon`. For the whole boundary of an
    external flow the length unit is the domain's size, so that range can reach into
    the boundary layer.
    """
    return torch.asinh(s / LENGTH_SOFTENING)


def rms_pairwise_distance(
    points: torch.Tensor,
    measure_weights: torch.Tensor | None,
    second_moments: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Measure-weighted RMS pairwise distance of a sampled boundary, shape (B, 1, 1).

    ``L^2 = sum_ij w~_i w~_j |x_i - x_j|^2`` with ``w~ = w / sum(w)`` (uniform
    weights when ``measure_weights`` is ``None``). It is evaluated in O(N) through the
    variance identity ``L^2 = 2 sum_i w~_i (|x_i - c|^2 + J_i)``, with ``c`` the
    weighted mean and ``J_i`` each point's own second moment about itself, per unit
    measure (``second_moments`` ``(B, N)``, :func:`cell_second_moments`; ``None`` for
    points). With the cells' centroids, measures and second moments it is the exact
    RMS distance between two points of the piecewise-flat surface, the same for every
    subdivision of its cells.

    As a normalized two-point statistic, it converges under refinement of any
    boundary whose normalized measure converges (fractal boundaries of divergent
    total measure included). It is invariant to a uniform rescale of the weights and
    covariant under a geometric rescale. The mean ``c`` is an intermediate of this
    scalar only; no centre is exposed. Its two floors, on the total weight and on the
    result, are the dtype's smallest normal number. They guard only a boundary of no
    measure, and bind at no length scale the dtype represents.
    """
    b, n = points.shape[0], points.shape[1]
    if measure_weights is None:
        w = points.new_ones(b, n, 1)
    else:
        w = measure_weights.reshape(b, n, 1).to(points.dtype)
    tiny = torch.finfo(points.dtype).tiny
    w_n = w / w.sum(dim=1, keepdim=True).clamp_min(tiny)
    c = (w_n * points).sum(dim=1, keepdim=True)
    sq = (points - c).square().sum(-1, keepdim=True)
    if second_moments is not None:
        sq = sq + second_moments.reshape(b, n, 1).to(points.dtype)
    var = (w_n * sq).sum(dim=1, keepdim=True)
    return (2.0 * var).sqrt().clamp_min(tiny)


def cell_second_moments(mesh) -> torch.Tensor:
    r"""Each simplex cell's second moment about its centroid per unit measure,
    :math:`\frac{1}{|K|}\int_K |x - g|^2 = \frac{1}{(n+1)(n+2)} \sum_k |v_k - g|^2` for an
    :math:`n`-simplex with vertices :math:`v_k` and centroid :math:`g` (a segment's
    :math:`\ell^2 / 12`), shape ``(n_cells,)``: the parallel-axis term that makes
    :func:`rms_pairwise_distance` exact for the piecewise-flat surface."""
    verts = mesh.points[mesh.cells]  # (C, n + 1, d)
    k = verts.shape[1]
    g = verts.mean(1, keepdim=True)
    return (verts - g).square().sum((1, 2)) / (k * (k + 1))


def _weld(
    points: Float[torch.Tensor, "vertices dim"],
    run_start=None,
) -> Int[torch.Tensor, " vertices"]:
    r"""For every vertex, the index of one representative of the vertices at
    bitwise the same position (a stable lexicographic sort; static shapes), so
    that a surface split into pieces, or stored as a triangle soup, has the
    connectivity of the surface it describes."""
    n = points.shape[0]
    order = torch.arange(n, device=points.device)
    for k in reversed(range(points.shape[1])):
        order = order[torch.argsort(points[order, k], stable=True)]
    s = points[order]
    new = torch.cat([s.new_ones(1, dtype=torch.bool), (s[1:] != s[:-1]).any(-1)])
    if run_start is None:
        first = torch.cummax(
            torch.where(new, torch.arange(n, device=points.device), 0), 0
        ).values
    else:
        first = run_start(new)
    return torch.zeros_like(order).index_copy(0, order, order[first])


def _segment_distance2(q, a, b):
    r"""Squared distance from points ``q`` to segments ``[a, b]`` (broadcast)."""
    r = q - a - _segment_t(q, a, b)[..., None] * (b - a)
    return (r * r).sum(-1)


def _segment_t(q, a, b):
    r"""The parameter ``t`` in [0, 1] of the point ``a + t (b - a)`` of each
    segment closest to ``q`` (broadcast); exactly 0 or 1 in a vertex's region."""
    ab = b - a
    len2 = (ab * ab).sum(-1)
    t = ((q - a) * ab).sum(-1) / len2.clamp_min(torch.finfo(len2.dtype).tiny)
    return torch.where(len2 > 0, t, 0).clamp(0, 1)


def _canonical_cells(points, cells):
    r"""Each cell's vertices in the lexicographic order of their positions ``(F,
    d)``, and the parity of that permutation ``(F,)`` (+1 or -1). Both are functions
    of the positions alone, the same for every numbering of the vertices and every
    rotation of a cell's vertex list, so the closest points computed on them are too.
    A winding flip changes only the parity, which carries the orientation."""
    k = cells.shape[1]
    vert, slot = list(cells.unbind(1)), [torch.full_like(cells[:, 0], i) for i in range(k)]
    ### A stable sort per coordinate, as argsort's (NaN last), by adjacent swaps of
    ### strictly smaller keys: elementwise, where a sort along rows of length k is not.
    for j in reversed(range(points.shape[1])):
        key = [points[v, j] for v in vert]
        for a in (a for p in range(k - 1) for a in range(k - 1 - p)):
            x, y = key[a], key[a + 1]
            swap = (y < x) | (x.isnan() & ~y.isnan())
            for col in (vert, slot, key):
                col[a], col[a + 1] = torch.where(swap, col[a + 1], col[a]), torch.where(swap, col[a], col[a + 1])
    inversions = sum((slot[a] > slot[b]).long() for a in range(k) for b in range(a + 1, k))
    return torch.stack(vert, 1), 1 - 2 * (inversions % 2)


def _closest_weights(q, simplex, flat=None, fast=False):
    r"""The barycentric weights ``(P, d)`` of the point of each simplex closest to
    its query (Ericson 2005, Sec. 5.1.5), with exact zeros outside the face region.
    Call it in float64: the face-region weights are ratios of Gram determinants that
    cancel on thin cells. An edge-region point of a triangle is recomputed on the
    edge alone, so every triangle sharing the edge gives it bitwise. A zero-area
    triangle (``flat`` ``(P,)``, :func:`_zero_area`; canonical vertices) is the union
    of its two edges between consecutive vertices, since on a line the lexicographic
    order is the order along it. Its closest point is the nearer of theirs (the first
    at equal distances), computed as a triangle sharing that edge computes it.

    On a thin triangle Ericson's face-region weights move the point along the face
    by up to :func:`_ericson_error`. A pair where that bound reaches one unit of the
    arithmetic, ``u64 (|x| + R_k)`` (``R_k`` the cell's greatest vertex norm), is
    guarded. It keeps Ericson's weights only where its distance is within one unit
    (``_SWITCH_UNITS``) of the accurate point's (:func:`_accurate_weights`), which is
    within 87 units of the exact one (``_FOOT_UNITS``). So Ericson's is within the
    tie bound's arithmetic share, 91 units (``_BAND_UNITS``). Otherwise it takes the
    accurate point. Every pair below the guard keeps Ericson's weights, bitwise. Both
    branches are certified, each by a worst case: the guard by ``K``
    (:data:`_ERICSON_K`), the switch by a band of at least ``_SWITCH_UNITS +
    _FOOT_UNITS``. ``unit`` is measured in the frame of ``q`` and ``simplex``. ``fast`` computes
    the weights of triangles by two Triton kernels on CUDA, bitwise these
    (:func:`~physicsnemo.experimental.models.isla._geometry_fast.closest_weights`)."""
    if q.shape[-1] == 2:
        t = _segment_t(q, simplex[:, 0], simplex[:, 1])
        return torch.stack([1 - t, t], -1)
    if fast:
        constants = (_ERICSON_K, _SWITCH_UNITS, _ORIENT_ERRBOUND)
        return geometry_fast.closest_weights(q, simplex, flat, _closest_weights, *constants)
    w = _closest_point_weights(q, simplex)
    edge = (w > 0).sum(-1) == 2
    ends = torch.tensor([[1, 2], [0, 2], [0, 1]], device=q.device)[(w[edge] == 0).to(torch.int8).argmax(-1)]
    s = simplex[edge]
    a, b = s.gather(1, ends[:, :1, None].expand(-1, 1, 3))[:, 0], s.gather(1, ends[:, 1:, None].expand(-1, 1, 3))[:, 0]
    t = _segment_t(q[edge], a, b)
    w[edge] = torch.zeros_like(s[..., 0]).scatter(1, ends, torch.stack([1 - t, t], -1))
    _, kappa, longest = _thin_bounds(simplex)
    dist = (q - (w[..., None] * simplex).sum(1)).norm(dim=-1)
    unit = 2.0**-53 * (q.norm(dim=-1) + simplex.norm(dim=-1).amax(-1))
    l2 = (q[:, None] - simplex).square().sum(-1).amax(-1)
    guard = ~(_ericson_error(dist, kappa * l2, longest) < unit)
    if flat is not None:
        guard &= ~flat
    rows = guard.nonzero()[:, 0]
    if rows.numel():
        acc, d_acc = _accurate_weights(q[rows], simplex[rows])
        switch = (d_acc - dist[rows]).abs() > _SWITCH_UNITS * unit[rows]
        w[rows] = torch.where(switch[:, None], acc, w[rows])
    if flat is not None:
        v0, v1, v2 = simplex.unbind(1)
        t1, t2 = _segment_t(q, v0, v1), _segment_t(q, v1, v2)
        zero = torch.zeros_like(t1)
        second = _segment_distance2(q, v1, v2) < _segment_distance2(q, v0, v1)
        seg = torch.where(second[:, None], torch.stack([zero, 1 - t2, t2], -1), torch.stack([1 - t1, t1, zero], -1))
        w = torch.where(flat[:, None], seg, w)
    return w


#: Shewchuk's (1997) bound on the rounding of a two-dimensional orientation
#: determinant evaluated in float64 from rounded coordinate differences, ``(3 + 16
#: e) e`` with ``e = 2^-53`` times the sum of its two products' magnitudes.
_ORIENT_ERRBOUND = (3 + 16 * 2.0**-53) * 2.0**-53


def _two_sum(a, b):
    r"""``a + b`` exactly, as ``x + y`` (Knuth)."""
    x = a + b
    bv = x - a
    return x, (a - (x - bv)) + (b - bv)


def _two_product(a, b):
    r"""``a b`` exactly, as ``x + y`` (Dekker 1971, by splitting; no fused
    multiply-add)."""
    x = a * b
    ca, cb = 134217729.0 * a, 134217729.0 * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    al, bl = a - ah, b - bh
    return x, al * bl - (((x - ah * bh) - al * bh) - ah * bl)


def _sum_signs(terms: torch.Tensor) -> torch.Tensor:
    r"""The sign (``(n,)`` int64) of the exact sum of each row of ``terms`` ``(n, m)``
    (float64), by Rump, Ogita and Oishi's (2008) error-free extraction: with
    ``sigma = 2^(E + 8)`` above the row's largest magnitude ``2^E`` (``m`` + the
    passes below ``2^8 - 2``), ``q = (sigma + x) - sigma`` and ``x - q`` split every
    term exactly, the ``q`` sum exactly to ``tau``, and the rest sums to at most
    ``m 2^-53 sigma`` in magnitude; so ``tau``'s sign is the sum's once ``|tau|``
    exceeds that (or the rest is zero), and otherwise ``tau`` joins the rest, whose
    largest magnitude is at least 37 binades lower. Every term stays a multiple of
    the least unit among the inputs' last bits, so the rest is zero after a number of
    passes that the inputs' exponent range bounds (one count read from the device)."""
    n, m = terms.shape
    nonzero = terms != 0
    exponent = torch.frexp(terms)[1]
    top = torch.where(nonzero, exponent, -(2**20)).amax(1)
    least = torch.where(nonzero, exponent - 53, 2**20).amin(1)
    span = torch.where(nonzero.any(1), top - least, 0)
    passes = int(span.max()) // 37 + 2 if n else 0
    x = torch.cat([terms, terms.new_zeros(n, passes)], 1)
    sign = torch.zeros(n, dtype=torch.long, device=terms.device)
    done = torch.zeros(n, dtype=torch.bool, device=terms.device)
    for p in range(passes):
        biggest = x.abs().amax(1)
        sigma = torch.ldexp(torch.ones_like(biggest), torch.frexp(biggest)[1] + 8)[:, None]
        q = (sigma + x) - sigma
        x = x - q
        tau = q.sum(1)
        certain = (tau.abs() > (m + passes) * 2.0**-53 * sigma[:, 0]) | (x == 0).all(1)
        sign = torch.where(done, sign, torch.sign(tau).long())
        done = done | certain
        x[:, m + p] = tau
    return sign


def _area_proven(tri: torch.Tensor) -> torch.Tensor:
    r"""Whether the float64 filter of :func:`_zero_area` proves each triangle ``(F, 3,
    3)`` (float64) of nonzero area ``(F,)``: some component of its cross product
    beyond Shewchuk's (1997) error bound (:data:`_ORIENT_ERRBOUND`), the three
    components at once."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    left, right = e1.roll(-1, 1) * e2.roll(-2, 1), e1.roll(-2, 1) * e2.roll(-1, 1)
    return ((left - right).abs() > _ORIENT_ERRBOUND * (left.abs() + right.abs())).any(-1)


def _zero_area(simplex: torch.Tensor, cells: torch.Tensor):
    r"""Whether each cell ``simplex`` ``(F, d, d)`` (float64, the coordinates as the
    search reads them) has exactly zero measure ``(F,)``, and whether any has. A
    segment has zero length when its two vertices coincide (welded, one index). A
    triangle has zero area when its cross product is exactly zero (two or three
    vertices coincide, or three distinct ones are collinear). Each component of the
    cross product is first evaluated in float64 with Shewchuk's (1997) error bound
    (:func:`_area_proven`), which proves it nonzero for every cell of nonzero area but
    the very thinnest.
    Those left are evaluated exactly: ``a x b + b x c + c x a`` as six exact products
    (:func:`_two_product`, twelve terms) whose exact sum's sign :func:`_sum_signs`
    gives. The test is exact unless an
    intermediate overflows or underflows: always for float32 coordinates (in float64
    their products lie on a grid of ``2^-298``), and for float64 ones when every
    nonzero magnitude lies in ``[2^-485, 2^507]``; a cell with a non-finite coordinate
    reads as zero. Torch evaluates each operation by
    itself, without a fused multiply-add, and the caller runs in a custom op, which
    torch.compile does not trace."""
    if simplex.shape[-1] == 2:
        flat = cells[:, 0] == cells[:, 1]
        return flat, bool(flat.any())
    certain = _area_proven(simplex)
    rows = (~certain).nonzero()[:, 0]
    flat = torch.zeros_like(certain)
    if rows.numel() == 0:
        return flat, False
    v = simplex[rows].unbind(1)
    terms = torch.stack(_cross_terms(*v, [1, 2, 0], [2, 0, 1]), -1)
    zero = (_sum_signs(terms.reshape(-1, terms.shape[-1])) == 0).view(-1, 3).all(-1)
    flat[rows] = zero
    return flat, bool(zero.any())


def _cross_terms(v0, v1, v2, i, j):
    r"""The component ``(i, j)`` of ``(v1 - v0) x (v2 - v0)`` of each row as twelve
    float64 terms whose exact sum it is, ``v0 x v1 + v1 x v2 + v2 x v0`` as six exact
    products (:func:`_two_product`), each ``(n,)``; or of several components at once,
    ``i`` and ``j`` lists of axes, each term ``(n, len(i))``."""
    ### (the six products in one: the three pairs' x_i y_j and x_j y_i, the latter
    ### negated, exactly)
    a = torch.stack([v0[:, i], v0[:, j], v1[:, i], v1[:, j], v2[:, i], v2[:, j]])
    b = torch.stack([v1[:, j], v1[:, i], v2[:, j], v2[:, i], v0[:, j], v0[:, i]])
    high, low = _two_product(a, b)
    terms = []
    for k in range(6):
        terms += [high[k], low[k]] if k % 2 == 0 else [-high[k], -low[k]]
    return terms


def _cross_expansion(v0, v1, v2, i, j):
    r"""The component ``(i, j)`` of ``(v1 - v0) x (v2 - v0)`` of each row, exactly: its
    twelve terms (:func:`_cross_terms`) summed as a nonoverlapping expansion
    (Shewchuk's Grow-Expansion), a list of terms of increasing magnitude (zeros
    anywhere), each ``(n,)``; or of several components at once, ``i`` and ``j`` lists
    of axes, each term ``(n, len(i))``."""
    terms = _cross_terms(v0, v1, v2, i, j)
    ### Grow-Expansion: term m (1 to 11) runs through slots 0 to m - 1, (t, slot i) =
    ### two_sum(t, slot i), and lands in slot m. Term m meets slot i at step m + i, one
    ### step after term m - 1 left it, so each step's meetings are independent: they run
    ### as one two_sum, the same operations on the same operands as one at a time.
    carry, slot = terms, terms[:1] + [None] * (len(terms) - 1)
    last = len(terms) - 1
    for step in range(1, 2 * last):
        meet = [m for m in range((step + 2) // 2, min(step, last) + 1)]
        t, h = _two_sum(torch.stack([carry[m] for m in meet]), torch.stack([slot[step - m] for m in meet]))
        for k, m in enumerate(meet):
            carry[m], slot[step - m] = t[k], h[k]
        for m in meet:
            if step - m == m - 1:
                slot[m] = carry[m]
    return slot


#: Ericson's float64 closest point on a triangle of nonzero area is misplaced by at
#: most ``Delta = K u l^2 / (rho^2 L)`` (``u = 2^-53``, ``L`` the longest edge, ``rho =
#: 2 A / L^2``, ``l`` the greatest distance from the query to a vertex) wherever
#: ``Delta <= L``. Rounding analysis of :func:`_triangle_distance2` and
#: :func:`_closest_point_weights` as coded, each operation ``(1 + delta)``, ``|delta|
#: <= u``. A term rounded ``n`` times carries a factor ``1 + theta_n``, ``|theta_n| <=
#: n u / (1 - n u)`` exactly (Higham 2002, Lemma 3.1), so each count below is a worst
#: case, with no dropped term:
#:
#: 1. ``d1 .. d6``: an edge vector ``s`` (``ab``, ``ac``, ``|s| <= L``) dotted with a
#:    query offset ``t`` (``ap``, ``bp``, ``cp``, ``|t| <= l``): two differences, a
#:    product and two sums, at most five roundings per term, so ``|d~ - d| <= 5 u |s|
#:    |t| <= 5 u L l``.
#: 2. ``va = d3 d6 - d5 d4`` (``vb``, ``vc`` alike): each of the four factors' error
#:    times its partner (``|d| <= L l``), ``20 u L^2 l^2``, the two products'
#:    roundings, ``2 u L^2 l^2``, and the difference's, ``u |va|``: ``|Dva| = |va~ -
#:    va| <= 22 u L^2 l^2 + u |va|``.
#: 3. In the face region the exact ``va, vb, vc >= 0`` sum to ``D = (2 A)^2 = rho^2
#:    L^4`` and the closest point is ``P = a + (vb ab + vc ac) / D``. The computed one
#:    before the last roundings, ``P' = a + (vb~ ab + vc~ ac) / denom~``, satisfies
#:    exactly ``P' - P = -[(P - a) Dva + (P - b) Dvb + (P - c) Dvc + (P - a) r] /
#:    denom~`` (``r`` the rounding of the two sums of ``denom``, ``|r| <= 2 u D``): it
#:    moves along the face. With ``|P - v| <= L``, ``|P' - P| <= (66 u L^3 l^2 + 5 u L
#:    D) / denom~``, and ``denom~ >= (1 - theta) D``, ``theta = 66 u l^2 / (rho^2 L^2)
#:    + 3 u``.
#: 4. The rest moves the distance by at most ``4 u L + 5.5 u l``: the weights'
#:    divisions ``u L``, ``ap`` ``u l``, ``ab`` and ``ac`` ``u L``, their products with
#:    the weights ``u L``, the two differences ``u (l + L) + u l``, the squared norm
#:    and its root ``2.5 u l``. With step 3's ``5 u L``: ``9 u L + 5.5 u l <= 23.5 u
#:    l``, as ``L <= 2 l``.
#: 5. ``u l <= 1.5 u l^2 / (rho^2 L)``, as ``rho^2 <= 3 / 4`` and ``L <= 2 l``; so
#:    ``|d~ - d| <= (66 + 1.5 * 23.5) / (1 - theta) u l^2 / (rho^2 L) = 101.25 / (1 -
#:    theta) u l^2 / (rho^2 L)``. Where ``Delta <= L``, ``theta <= 66 / K + 3 u``, and
#:    ``K = 101.25 / (1 - 66 / K)`` gives ``K = 167.25`` (the ``5 u L D`` of step 3 is
#:    ``3 u L D`` on the face, where ``sum |v_i| = D``; harmlessly over-counted). The
#:    one denominator that cancels, ``denom~``, is kept as ``(1 - theta) D``, so its
#:    amplification is in the bound; the products of two error terms (``(5 u L l)^2`` against ``20 u L^2
#:    l^2``) add at most ``3e-15`` relative: 168 is a worst case.
#: 6. A region decided wrongly by rounding: an exact face point taken on the edge
#:    ``ab`` has ``vc <= |Dvc|``, so it lies within ``(vc / D) L <= 22 u l^2 / (rho^2
#:    L) + u L`` of that edge; an exact edge point taken on the face is beyond the
#:    plane's foot, which step 3 bounds; vertex and edge regions confused with each
#:    other cost ``O(u l)`` (``sqrt(75) u l`` at most); each within ``Delta``.
#:
#: The misplacement (steps 3 and 6) is along the face, so for a face-region point
#: ``d(P')^2 = d^2 + |P' - P|^2`` and ``d(P') - d <= min(Delta, Delta^2 / (2 (d(P') -
#: Delta)))`` (:func:`_ericson_error`): that form bounds the in-plane part only. Step
#: 4's roundings are linear in ``u l`` and do not shrink with the height; they are the
#: arithmetic share of the tie bound (``_BAND_UNITS``), as are the weights' sum and the
#: point's assembly from the vertices. :func:`_ericson_error` reads the computed
#: distance, up to ``a`` units above ``d(P')`` (9.5 on the face, 17.5 on an edge), so
#: its value below one unit certifies the in-plane error to ``(1 + sqrt(1 + 8 a)) /
#: 2`` units, at most 4.9 (6.4 on an edge), which the share counts. ``rho`` is
#: replaced by its certified lower bound (:func:`_thin_bounds`), which only raises
#: ``Delta``; the relative rounding of ``kappa``, ``Delta`` and ``eps`` themselves (a
#: few ``u``) is within the margin of ``K`` over 167.25.
_ERICSON_K = 168.0

#: The bound on the accurate point's distance error (:func:`_accurate_weights`), in
#: units of ``u64 (|x| + R_k)``. Rounding analysis as coded (``y = x - A``, ``l`` the
#: greatest distance from ``x`` to a vertex, ``|y| <= l``, ``L = |B - A|`` the longest
#: edge, ``F`` the exact foot):
#:
#: 1. The cross product, rounded once from its exact expansion (the partial sums of
#:    its smaller terms lie below an ulp of the largest): ``u`` per component. Its
#:    norm (three squares, two sums, a root) ``2.5 u`` more, the division ``u``:
#:    ``|n~ - n| <= 5.5 u``.
#: 2. ``B - A`` ``u`` per component, its norm ``3.5 u`` relative, the division ``u``:
#:    ``|e~ - e| <= 5.5 u``; ``m~ = n~ x e~``, ``11 u`` from its factors and ``4 u``
#:    of its own: ``|m~ - m| <= 15 u``.
#: 3. ``y`` ``u l``, each dot product ``3 u l``: ``s1`` and ``h`` err by ``9.5 u l``,
#:    ``s2`` by ``19 u l``.
#: 4. ``hc`` (``8 u`` relative) and the division: the point's offset along ``m``,
#:    ``lambda_C hc``, errs by ``19 u l + 9 lambda_C u L``. ``tc`` errs by ``9.5 u L``;
#:    the offset along ``e``, ``lambda_B |B - A| + lambda_C tc``, by ``9.5 u l + (10.5
#:    lambda_C + 5.5 lambda_B) u L``: ``tc``'s error and the product's rounding times
#:    ``lambda_C``, and the difference, the division and ``|B - A|``'s rounding, which
#:    scale with ``lambda_B |B - A| = s1 - lambda_C tc``; the error of ``lambda_C``
#:    along ``e`` cancels in ``lambda_B``. On an admitted face ``lambda_B + lambda_C <=
#:    1 + u``, so ``A + lambda_B (B - A) + lambda_C (C - A)`` lies in the plane within
#:    ``delta = 28.5 u l + 19.5 u L`` of ``F``; ``lambda_A >= 0`` is decided from
#:    rounded weights, so the point may lie ``u L`` beyond ``BC``; and the sum of the
#:    weights (``2 u``) and the assembly from the vertices (``3 u``) move it by ``5 u
#:    R_k`` more.
#: 5. An admitted face: ``|h|`` errs by ``9.5 u l``, and a foot admitted just outside
#:    the face lies within ``delta + u L`` of it: ``38 u l + 20.5 u L``, 79 units. A
#:    face whose exact foot ``F`` lies inside but which rounding rejects (some weight
#:    below 0): the exact distance is ``|h|``, the computed one the least edge
#:    candidate, at most ``sqrt(h^2 + s^2)`` plus an edge point's error (``14.5 u l + 3
#:    u R_k``, ``_BAND_UNITS``), ``s <= delta + u L`` the distance from ``F`` to the
#:    face's boundary: ``43 u l + 20.5 u L + 3 u R_k``. In this branch the weights are
#:    not bounded, but their error across ``AC`` is damped by ``hc / |AC|`` and across
#:    ``BC`` it stays within the same linear bound (``s <= hc``). An edge candidate
#:    alone errs as an edge point.
#: 6. With ``l <= |x| + R_k`` and ``L <= 2 R_k`` (both in the frame the arithmetic
#:    runs in): at most ``87 u64 (|x| + R_k)``, the rejected face's.
#:
#: Each count is a worst case, as ``_ERICSON_K``'s: on an admitted face no term is
#: divided by a quantity that rounding can make small (``lambda_C`` multiplies only
#: ``tc``'s error), so the products of two error terms add at most ``1.1e-14``
#: relative. The largest error observed against exact rational arithmetic is 2.03
#: units (600,000 pairs of slivers, caps and needles).
_FOOT_UNITS = 87

#: The switch threshold of a guarded pair (:func:`_closest_weights`), in units of
#: ``u64 (|x| + R_k)``: the pair keeps Ericson's point where its distance is within
#: this of the accurate point's, so within ``_SWITCH_UNITS + _FOOT_UNITS`` of the
#: exact one. Any threshold is certified by a band that covers both branches
#: (``_BAND_UNITS``); a larger one keeps Ericson's point on more pairs and widens the
#: band.
_SWITCH_UNITS = 1

#: The tie bound's arithmetic share, ``C u64 (|x'| + R'_k)``, by dimension
#: (:func:`_closest_candidates_impl`; primes the boundary's centred frame, in which
#: the arithmetic runs): a worst case of the float64 pair distance ``|x - sum_i w_i
#: v_i|``, in units of ``u64 (|x'| + R'_k)``, over every path the weights of
#: :func:`_closest_weights` take (each count as ``_FOOT_UNITS``'):
#:
#: - Ericson's point on a pair below the guard: its in-plane misplacement (at most
#:   4.9 units, ``_ERICSON_K``), the weights' divisions and their sum's rounding (3),
#:   the assembly from the vertices (3), the difference and the norm (3.5), and
#:   Ericson's linear roundings: at most 18.4 units.
#: - An edge point (:func:`_segment_t`): ``|t~ - t| |s| <= 11 u l`` along the edge
#:   (``s = b - a``, ``t |s| <= l``), the assembly ``3 u R_k``, the difference and the
#:   norm ``3.5 u l``: ``14.5 u l + 3 u R_k``, 17.5 units, plus Ericson's region test
#:   on the guard (6.4): 24. In two dimensions, with two-term dot products, ``12 u l +
#:   3 u R_k``: 15 units, the only path there.
#: - A vertex: the difference and the norm and the guard, 10 units.
#: - A zero-area triangle: an edge point, and the choice between its two edges
#:   (``_segment_distance2``, ``16.5 u l`` each): 51 units.
#: - A guarded pair switched to the accurate point, its distance recomputed from the
#:   weights: ``32 u l + 19.5 u L + 5 u R_k`` on an admitted face (76 units), and as
#:   ``_FOOT_UNITS`` after a rejected face (87).
#: - A guarded pair that keeps Ericson's point: ``_SWITCH_UNITS + _FOOT_UNITS``, 88.
#:
#: The kept guarded pair's is the greatest, so the band covers the switch by
#: construction (``fl(|d_acc - d~|) <= 1`` unit implies the exact difference is within
#: ``1 + 2 u`` units). The centring adds the rounding of ``x - c`` and ``v - c``, one
#: unit (none for float32 inputs whose exponents lie within 29 bits of ``c``'s), and
#: the second-order terms and the band's own float64 evaluation two more (rounding is
#: monotone, so ``fl(D - E) <= fl(D + E)`` needs no margin): 91 in three dimensions.
#: In two, an edge point's 15 units, the centring's 1 and one more: 17. Torch evaluates
#: each operation by itself (no fused multiply-add, which would only remove roundings in
#: the bounds; :func:`_two_product` and :func:`_two_sum` need it absent). Float64 inputs
#: are covered where every product stays normal, about ``|v| < 1e76`` with nonzero
#: differences above ``1e-76``.
_BAND_UNITS = {2: 17, 3: _SWITCH_UNITS + _FOOT_UNITS + 3}
#: (the fast search's pair kernels' constants: 4 u64, sqrt(2) and the least normal
#: float64, as the torch code's Python floats)
_FOUR_U64 = wp.constant(wp.float64(4 * torch.finfo(torch.float64).eps / 2))
_SQRT2 = wp.constant(wp.float64(2.0**0.5))
_FLOAT64_TINY = wp.constant(wp.float64(torch.finfo(torch.float64).tiny))


def _thin_bounds(simplex: torch.Tensor):
    r"""Per triangle ``abc`` of ``simplex`` ``(F, 3, 3)`` (float64): ``delta``, a bound
    on the angle between its computed float64 normal and the exact one, ``|E| /
    |X|`` with ``X`` the cross product ``(b - a) x (c - a)`` and ``E`` its components'
    a-priori error bounds, Shewchuk's ``_ORIENT_ERRBOUND (|l| + |r|)`` (as
    :func:`_zero_area`'s filter); ``kappa = K u64 / (rho_low^2 L)`` (``_ERICSON_K``),
    with ``rho_low = (|X| - |E|) / L^2`` a certified lower bound of ``2 A / L^2``,
    ``inf`` where it is not positive; and ``L``, the longest edge."""
    a, b, c = simplex.unbind(1)
    e1, e2, e3 = b - a, c - a, c - b
    cross2, bound2 = torch.zeros_like(a[:, 0]), torch.zeros_like(a[:, 0])
    for i, j in ((1, 2), (2, 0), (0, 1)):
        left, right = e1[:, i] * e2[:, j], e1[:, j] * e2[:, i]
        cross2 = cross2 + (left - right).square()
        bound2 = bound2 + (_ORIENT_ERRBOUND * (left.abs() + right.abs())).square()
    cross, bound = cross2.sqrt(), bound2.sqrt()
    longest2 = torch.stack([(e * e).sum(-1) for e in (e1, e2, e3)]).amax(0)
    longest = longest2.sqrt()
    rho_low = (cross - bound) / longest2
    kappa = torch.where(rho_low > 0, _ERICSON_K * 2.0**-53 / (rho_low * rho_low * longest), torch.inf)
    return bound / cross, kappa, longest


def _ericson_error(dist, delta, longest):
    r"""The bound on the error of Ericson's distance ``dist`` to a cell whose point
    is misplaced by at most ``delta`` (``kappa l^2``, :func:`_thin_bounds`) along the
    face: ``min(delta, delta^2 / (2 (dist - delta)))``, ``delta`` where ``dist <=
    delta``, and ``inf`` where ``delta`` exceeds the cell's longest edge (the bound's
    analysis then does not hold), as :func:`_ericson_error_wp`."""
    eps = torch.where(dist > delta, torch.minimum(delta, delta * delta / (2 * (dist - delta))), delta)
    return torch.where(delta <= longest, eps, torch.inf)


@wp.func
def _ericson_error_wp(dist: wp.float64, delta: wp.float64, longest: wp.float64) -> wp.float64:
    """:func:`_ericson_error` in Warp."""
    if not (delta <= longest):
        return wp.float64(wp.inf)
    if dist <= delta:
        return delta
    return wp.min(delta, delta * delta / (wp.float64(2.0) * (dist - delta)))


def _accurate_weights(q: torch.Tensor, simplex: torch.Tensor):
    r"""The barycentric weights ``(P, 3)`` of the point of each triangle ``simplex``
    ``(P, 3, 3)`` (canonical, nonzero area) closest to its query ``q`` ``(P, 3)``,
    float64, accurate whatever its shape, and that point's distance ``(P,)``: the
    nearest (the first at equal distances) of the three edge points, computed as
    :func:`_closest_weights` computes an edge point (on the canonical pairs (0, 1),
    (0, 2), (1, 2), so bitwise every neighbour's), and of the face foot where it lies
    on the face, at distance ``|h|``. The foot is found in the frame of the longest
    edge ``AB`` (C the third vertex): ``n = X / |X|``, ``X`` the cross product ``(B -
    A) x (C - A)`` rounded once from its exact value (:func:`_cross_expansion`,
    summed smallest term first), ``e = (B - A) / |B - A|``, ``m = n x e`` (towards
    ``C``), ``s1 = (x - A) . e``, ``s2 = (x - A) . m``, ``h = (x - A) . n``; with ``hc =
    |X| / |B - A|`` and ``tc = (C - A) . e``, ``lambda_C = s2 / hc``, ``lambda_B = (s1 -
    lambda_C tc) / |B - A|``, ``lambda_A = 1 - lambda_B - lambda_C``, the foot lying on
    the face when all three are ``>= 0``. Along ``e`` the error of ``lambda_C``
    cancels in ``lambda_B``'s, so the point is accurate to rounding of the
    coordinates whatever ``rho``."""
    pairs = ((0, 1), (0, 2), (1, 2))
    weights, dists = [], []
    for i, j in pairs:
        t = _segment_t(q, simplex[:, i], simplex[:, j])
        w = torch.zeros_like(q)
        w[:, i], w[:, j] = 1 - t, t
        weights.append(w)
        dists.append((q - (w[..., None] * simplex).sum(1)).norm(dim=-1))
    length2 = torch.stack([((simplex[:, j] - simplex[:, i]) ** 2).sum(-1) for i, j in pairs], 1)
    slots = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 2, 0]], device=q.device)[length2.argmax(1)]
    a, b, c = (simplex.gather(1, slots[:, k, None, None].expand(-1, 1, 3))[:, 0] for k in range(3))
    expansion = _cross_expansion(a, b, c, [1, 2, 0], [2, 0, 1])
    cross = expansion[0]
    for term in expansion[1:]:
        cross = cross + term
    size = cross.norm(dim=-1)
    n = cross / size[:, None]
    ab = b - a
    lab = ab.norm(dim=-1)
    e = ab / lab[:, None]
    m = torch.linalg.cross(n, e, dim=-1)
    y = q - a
    s1, s2, h = (y * e).sum(-1), (y * m).sum(-1), (y * n).sum(-1)
    lam_c = s2 / (size / lab)
    lam_b = (s1 - lam_c * ((c - a) * e).sum(-1)) / lab
    lam = torch.stack([1 - lam_b - lam_c, lam_b, lam_c], -1)
    weights.append(torch.zeros_like(q).scatter(1, slots, lam))
    dists.append(torch.where((lam >= 0).all(-1), h.abs(), torch.inf))
    dists = torch.stack(dists, 1)
    best = dists.argmin(1)
    return torch.stack(weights, 1).gather(1, best[:, None, None].expand(-1, 1, 3))[:, 0], dists.gather(1, best[:, None])[:, 0]


def _covered(cells: torch.Tensor, flat: torch.Tensor, n_vertices: int) -> torch.Tensor:
    r"""Whether each zero-area cell (``flat``, :func:`_zero_area`; canonical, welded
    ``cells``) lies in the cells of nonzero measure, ``(F,)``: a point when it is one
    of their vertices; in three dimensions a segment when its edges between
    consecutive distinct vertices are edges of theirs, or its edge from first to last
    vertex is (on a line the canonical order is the order along it, so that edge
    holds the middle vertex)."""
    regular = cells[~flat]
    vertex = torch.zeros(n_vertices, dtype=torch.bool, device=cells.device)
    vertex[regular.reshape(-1)] = True
    if cells.shape[1] == 2:
        return flat & vertex[cells[:, 0]]
    keys = torch.unique(
        torch.minimum(regular[:, [0, 0, 1]], regular[:, [1, 2, 2]]) * n_vertices
        + torch.maximum(regular[:, [0, 0, 1]], regular[:, [1, 2, 2]])
    )

    def edge(a, b):
        k = torch.minimum(a, b) * n_vertices + torch.maximum(a, b)
        return keys[torch.searchsorted(keys, k).clamp_max(max(keys.shape[0] - 1, 0))] == k if keys.numel() else torch.zeros_like(flat)

    v0, v1, v2 = cells.unbind(1)
    segment = ((v0 == v1) | edge(v0, v1)) & ((v1 == v2) | edge(v1, v2)) | edge(v0, v2)
    return flat & torch.where(v0 == v2, vertex[v0], segment)


def _min_norm_points(c: torch.Tensor) -> torch.Tensor:
    r"""For each row of ``c`` ``(n, K, d)`` (``K`` distinct unit vectors), the point
    of their convex hull closest to the origin ``(n, d)``. One direction is its own
    point, and a pair's is its midpoint, since the vectors have equal norms: the
    midpoint where it meets the optimality condition ``c_k . x >= |x|^2`` to the
    rounding slack of :func:`_wolfe_min_norm`'s certificate or separates the origin
    (``c_k . x`` above the slack for both), and 0 otherwise (a pair antipodal to
    rounding). Rows of 3 or more directions take :func:`_wolfe_min_norm`, certified
    and with the same fallbacks, in chunks of the rows."""
    n, k, d = c.shape
    if k == 1:
        return c[:, 0]
    if k > 2:
        rows = c.split(max(1, _SEARCH_PAIRS // 8 // k))
        return torch.cat([_wolfe_min_norm(r, r.new_ones(r.shape[:2], dtype=torch.bool)) for r in rows])
    x = 0.5 * (c[:, 0] + c[:, 1])
    low, sq = (c * x[:, None]).sum(-1).amin(-1), (x * x).sum(-1)
    slack = 2 * d * torch.finfo(c.dtype).eps
    return torch.where(((low >= sq - slack) | (low > slack))[:, None], x, 0.0)


_mat43d = wp.types.matrix(shape=(4, 3), dtype=wp.float64)


### (no FMA contraction, so the steps round as torch's do, on CPU and CUDA alike)
@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def _wolfe_kernel(
    c: wp.array3d(dtype=wp.float64),
    valid: wp.array2d(dtype=wp.bool),
    d: int,
    slack: wp.float64,
    out: wp.array2d(dtype=wp.float64),
    steps: wp.array(dtype=wp.int32),
):
    """Row ``tid`` of :func:`_wolfe_min_norm`: its whole active-set loop, sums in index
    order; ``steps`` gets the number of steps it began."""
    r = wp.tid()
    k = c.shape[1]
    m = d + 1
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    inf = wp.float64(wp.inf)
    tiny = wp.float64(2.2250738585072014e-308)
    first = int(0)
    active = bool(False)
    for i in range(k):
        if valid[r, i]:
            first = i
            active = True
            break
    corral = wp.vec4i(first, first, first, first)
    used = wp.vec4i(1, 0, 0, 0)
    w = wp.vec4d(one, zero, zero, zero)
    x = wp.vec3d()
    for i in range(d):
        x[i] = c[r, first, i]
    x_major = wp.vec3d(wp.float64(wp.nan))
    best = wp.vec3d()
    best_x = wp.vec3d()
    last = inf
    best_sq = inf
    best_gap = inf
    major = bool(True)
    n = int(0)
    for _ in range(64 * m):
        if not active:
            break
        n += 1
        if major:
            low = inf
            j = int(0)
            for kk in range(k):
                if valid[r, kk]:
                    dot = zero
                    for i in range(d):
                        dot += c[r, kk, i] * x[i]
                    if dot < low:
                        low = dot
                        j = kk
            sq = zero
            for i in range(d):
                sq += x[i] * x[i]
            ok = low >= sq - slack
            if ok and sq < best_sq:
                best_sq = sq
                best = x
            if not ok and low > slack and sq - low < best_gap:
                best_gap = sq - low
                best_x = x
            repeat = bool(True)
            for i in range(d):
                if x[i] != x_major[i]:
                    repeat = False
            stuck = sq > last + slack or (ok and sq >= last) or repeat or low >= sq
            n_used = int(0)
            slot = int(-1)
            for s in range(m):
                if used[s] != 0:
                    n_used += 1
                    if corral[s] == j:
                        stuck = True
                elif slot < 0:
                    slot = s
            last = sq
            x_major = x
            if stuck or n_used == m:
                active = False
                break
            corral[slot] = j
            used[slot] = 1
        anchor = int(0)
        for s in range(1, m):
            if w[s] > w[anchor]:
                anchor = s
        a = wp.vec3d()
        for i in range(d):
            a[i] = c[r, corral[anchor], i]
        y = a
        ### The corral's least-norm affine point y = a + sum_s v_s (c_s - a), from its
        ### heaviest direction a, by modified Gram-Schmidt on the differences and a (as
        ### stable for least squares as Householder QR, Bjorck 1967; the normal equations
        ### would square the condition number). y is the residual of a, projected once
        ### more, so it is orthogonal to the corral to the rounding of |y|, not of |a|:
        ### near the origin the next major step's c_k . y keep their accuracy.
        e = _mat43d()
        rr = wp.mat44d()
        coef = wp.vec4d()
        v = wp.vec4d()
        all_used = bool(True)
        for s in range(m):
            free = used[s] != 0 and s != anchor
            all_used = all_used and used[s] != 0
            u = wp.vec3d()
            if free:
                for i in range(d):
                    u[i] = c[r, corral[s], i] - a[i]
            for t in range(s):
                col = zero
                for i in range(d):
                    col += e[t, i] * u[i]
                for i in range(d):
                    u[i] = u[i] - col * e[t, i]
                rr[s, t] = col
            norm = zero
            for i in range(d):
                norm += u[i] * u[i]
            norm = wp.sqrt(norm)
            rr[s, s] = one
            if free:
                rr[s, s] = norm
                for i in range(d):
                    e[s, i] = u[i] / norm
            cs = zero
            for i in range(d):
                cs += e[s, i] * y[i]
            for i in range(d):
                y[i] = y[i] - cs * e[s, i]
            coef[s] = cs
        for t in range(m):
            dt = zero
            for i in range(d):
                dt += e[t, i] * y[i]
            for i in range(d):
                y[i] = y[i] - dt * e[t, i]
        for tt in range(m):
            t = m - 1 - tt
            acc = zero
            for s in range(t + 1, m):
                acc += rr[s, t] * v[s]
            v[t] = (-coef[t] - acc) / rr[t, t]
        total = zero
        for s in range(m):
            total += v[s]
        v[anchor] = v[anchor] + (one - total)
        if all_used:
            y = wp.vec3d()
        positive = bool(True)
        for s in range(m):
            if not wp.isfinite(v[s]):
                active = False
            if used[s] != 0 and not (v[s] > zero):
                positive = False
        if not active:
            break
        if positive:
            x = y
            for s in range(m):
                w[s] = zero
                if used[s] != 0:
                    w[s] = v[s]
        else:
            ### The last point from w to v with non-negative weights, less a zero weight.
            theta = inf
            drop = int(0)
            for s in range(m):
                if used[s] != 0 and v[s] <= zero:
                    ratio = w[s] / wp.max(w[s] - v[s], tiny)
                    if ratio < theta:
                        theta = ratio
                        drop = s
            theta = wp.min(theta, one)
            total = zero
            for s in range(m):
                us = theta * v[s] + (one - theta) * w[s]
                if used[s] != 0 and us > zero and s != drop:
                    w[s] = us
                else:
                    w[s] = zero
                    used[s] = 0
                total += w[s]
            x = wp.vec3d()
            for s in range(m):
                f = w[s] / total
                for i in range(d):
                    x[i] += f * c[r, corral[s], i]
        major = positive
    result = wp.vec3d()
    if best_sq < inf:
        result = best
    elif best_gap < inf:
        result = best_x
    for i in range(d):
        out[r, i] = result[i]
    steps[r] = wp.int32(n)


def _wolfe_steps(c: torch.Tensor, valid: torch.Tensor):
    r""":func:`_wolfe_min_norm`'s points ``(n, d)`` and each row's number of steps
    ``(n,)`` (int32)."""
    n, k, d = c.shape
    if c.dtype != torch.float64 or d not in (2, 3):
        raise ValueError(f"the active-set solver takes float64 directions in 2 or 3 dimensions, not {c.dtype} in {d}")
    x = c.new_empty(n, d)
    steps = torch.empty(n, dtype=torch.int32, device=c.device)
    device, stream = FunctionSpec.warp_launch_context(c)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _wolfe_kernel,
            dim=n,
            inputs=[wp.from_torch(c.contiguous()), wp.from_torch(valid.contiguous()), d, 2 * d * torch.finfo(c.dtype).eps],
            outputs=[wp.from_torch(x), wp.from_torch(steps)],
            device=device,
            stream=stream,
        )
    return x, steps


def _wolfe_min_norm(c: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    r"""The least-norm point of the hull of each row's directions ``c`` ``(n, K, d)``
    (float64, ``d`` 2 or 3) where ``valid`` ``(n, K)`` (padding elsewhere), ``(n,
    d)``, by Wolfe's active-set method (1976), one Warp kernel with a thread per row.
    Each row keeps a corral of at most ``d + 1`` directions and their weights. A
    major step keeps the row's least-norm point ``x`` that meets the certificate
    ``min_k c_k . x >= |x|^2`` to a rounding slack of ``2 d eps``, and adds the
    direction of least ``c_k . x`` while that is below ``|x|^2``. A minor step moves
    ``x`` to the corral's least-norm affine point (by Gram-Schmidt in differences from
    its heaviest direction, so nearly coincident directions keep their accuracy), or,
    where a weight there is not positive, as far towards it as the weights stay
    non-negative, and drops the directions whose weight reaches 0. The norm falls at
    every major step in exact arithmetic. A row stops when the step would not
    progress: no direction is below ``|x|^2``, the added direction is in the corral,
    the corral is full, its system is singular, its norm rises beyond rounding, ``x``
    repeats (were rounding to give an added direction a weight of at most 0, the row
    would drop it and add it again), or, once certified, its norm stops falling. The
    certificate's slack is absolute, so near the origin it also holds at points up to
    ``slack / |x|`` farther from the origin than the least-norm one: the result's
    error is bounded in absolute terms, not relative to ``|x|``. A row with no
    certified point returns its iterate of least duality gap ``|x|^2 - min_k c_k .
    x`` among those that separate the origin (``|x - x*| <= sqrt(2 gap)``), and 0
    when none does. A full corral of positive weights holds the origin in its
    simplex, which gives exactly 0. Wolfe's steps number a few times ``d`` in
    practice; their cap of ``64 (d + 1)`` only guards rounding cycles. The kernel is
    compiled without FMA contraction and sums in index order, so a row's result does
    not depend on its batch, and CPU and CUDA give the same bits."""
    return _wolfe_steps(c, valid)[0]


def _grouped_min_norm(group: torch.Tensor, c: torch.Tensor, n_groups: int) -> torch.Tensor:
    r"""The least-norm point of the hull of each group's distinct directions
    (:func:`_min_norm_points`), ``(n_groups, d)``, zero for an empty group; the rows
    ``c`` ``(P, d)`` belong to the groups ``group`` ``(P,)``. The directions are
    de-duplicated and sorted per group, so each result is a function of its set.
    Groups of one or two directions are solved together in closed form. The larger
    groups take :func:`_wolfe_min_norm` together, largest first, in chunks within the
    budget, each padded to its largest group and holding only groups of more than
    half that size, so a few large ties do not pad many small ones."""
    out = c.new_zeros(n_groups, c.shape[1])
    if group.numel() == 0:
        return out
    rows = unique_rows(torch.cat([group[:, None].to(c.dtype), c], 1))
    group, c = rows[:, 0].long(), rows[:, 1:]
    ids, counts = torch.unique_consecutive(group, return_counts=True)
    start = torch.cumsum(counts, 0) - counts
    for k in (1, 2):
        here = (counts == k).nonzero()[:, 0]
        if here.numel():
            out[ids[here]] = _min_norm_points(c[start[here, None] + torch.arange(k, device=c.device)])
    here = (counts > 2).nonzero()[:, 0]
    here = here[torch.argsort(counts[here], descending=True, stable=True)]
    sizes, s = counts[here].tolist(), 0
    smaller = [-size for size in sizes]
    while s < len(sizes):
        half = bisect.bisect_left(smaller, -(sizes[s] // 2), lo=s + 1)
        e = min(s + max(1, _SEARCH_PAIRS // 8 // sizes[s]), half)
        h, j = here[s:e], torch.arange(sizes[s], device=c.device)
        k = counts[h, None]
        out[ids[h]] = _wolfe_min_norm(c[start[h, None] + torch.minimum(j, k - 1)], j < k)
        s = e
    return out


@wp.func
def _triangle_distance2(p: Any, a: Any, b: Any, c: Any):
    """The squared distance from ``p`` to the triangle ``abc`` (Ericson 2005, Sec.
    5.1.5), in the precision of the vectors (float64 or float32); NaN on a degenerate
    triangle, which the caller keeps."""
    zero = type(p[0])(0.0)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= zero and d2 <= zero:
        return wp.dot(ap, ap)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= zero and d4 <= d3:
        return wp.dot(bp, bp)
    vc = d1 * d4 - d3 * d2
    if vc <= zero and d1 >= zero and d3 <= zero:
        r = ap - ab * (d1 / (d1 - d3))
        return wp.dot(r, r)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= zero and d5 <= d6:
        return wp.dot(cp, cp)
    vb = d5 * d2 - d1 * d6
    if vb <= zero and d2 >= zero and d6 <= zero:
        r = ap - ac * (d2 / (d2 - d6))
        return wp.dot(r, r)
    va = d3 * d6 - d5 * d4
    if va <= zero and d4 - d3 >= zero and d5 - d6 >= zero:
        r = bp - (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        return wp.dot(r, r)
    denom = va + vb + vc
    r = ap - ab * (vb / denom) - ac * (vc / denom)
    return wp.dot(r, r)


@wp.func
def _beyond(x: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, thin: wp.vec2d, r: wp.float64, r2: wp.float64) -> bool:
    """Whether the triangle ``abc`` lies provably farther than ``r`` (``r2`` its
    square) from ``x``: Ericson's float64 distance less the bound on its error
    (:func:`_ericson_error_wp`, ``thin`` the cell's ``kappa`` and longest edge,
    :func:`_thin_bounds`) exceeds it; never on a degenerate triangle (NaN)."""
    d2 = _triangle_distance2(x, a, b, c)
    far = d2 > r2
    if far:
        l2 = wp.max(wp.max(wp.length_sq(x - a), wp.length_sq(x - b)), wp.length_sq(x - c))
        dt = wp.sqrt(d2)
        far = dt - _ericson_error_wp(dt, thin[0] * l2, thin[1]) > r
    return far


@wp.struct
class _NodeChildren:
    """What the seed and ball traversals read of an inner node, in one record: its two
    children's boxes, slabs (:func:`_node_slabs`) and references (a node, or ``-1 -
    cell`` at a leaf)."""

    lo_l: wp.vec3f
    hi_l: wp.vec3f
    lo_r: wp.vec3f
    hi_r: wp.vec3f
    slab_l: wp.vec3f
    slab_r: wp.vec3f
    slab_lo_l: wp.float32
    slab_hi_l: wp.float32
    slab_lo_r: wp.float32
    slab_hi_r: wp.float32
    ref_l: wp.int32
    ref_r: wp.int32


#: The node visits of a round of :func:`_packed_winding_kernel` and of
#: :func:`_ball_candidates_kernel`. A performance setting: no query's result depends
#: on it.
_WARP_ROUND = 16


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __popc(__ballot_sync(0xffffffffu, flag != 0));
#else
    return flag != 0;
#endif
"""
)
def _warp_count(flag: wp.int32) -> wp.int32:
    """How many threads of the calling warp have ``flag`` set; all 32 of them must
    call it together. On the CPU a thread is its own warp."""
    ...


@wp.kernel
def _ball_candidates_kernel(
    node_lo: wp.array(dtype=wp.vec3f),
    node_hi: wp.array(dtype=wp.vec3f),
    root: wp.int32,
    children: wp.array(dtype=_NodeChildren),
    corners: wp.array(dtype=wp.vec3d),
    thin: wp.array(dtype=wp.vec2d),
    planes: wp.array(dtype=wp.vec4f),
    query: wp.array(dtype=wp.vec3d),
    query32: wp.array(dtype=wp.vec3f),
    radius: wp.array(dtype=wp.float64),
    radius32: wp.array(dtype=wp.float32),
    reach32: wp.array(dtype=wp.float32),
    rows: wp.array(dtype=wp.int64),
    cap: wp.int64,
    count: wp.array(dtype=wp.int64),
    cells_out: wp.array(dtype=wp.int64),
    overflow_query: wp.array(dtype=wp.int64),
    overflow_cell: wp.array(dtype=wp.int64),
    overflow_count: wp.array(dtype=wp.int64),
    masked: wp.int32,
    node_bits: wp.array(dtype=wp.int64),
    leaf_piece: wp.array(dtype=wp.int64),
    query_piece: wp.array(dtype=wp.int64),
    n: wp.int32,
):
    """Every cell within ``radius`` of the query ``rows[tid]`` (``masked``: of its
    piece ``query_piece``, or every cell where that is -1, skipping the nodes without it, :func:`_piece_masks`). A depth-first
    traversal of the BVH from ``root``, left child first, reads one record per inner
    node (``children``): both children are tested where their parent is read, and the
    right one waits on a stack. It prunes the nodes whose boxes lie farther than
    ``radius32`` (float32 boxes rounded outward, a radius padded over float32
    rounding) and the inner nodes whose boxes and slabs together lie farther than
    ``reach32`` (:func:`_joint_gap2`). At a leaf,
    a float32 lower bound on the cell's distance first rejects the far cells: the
    distance to the cell's plane and beyond its farthest edge, from the unit normals
    in ``planes`` (the plane's, then each edge's outward one in the plane, with their
    offsets), against ``reach32``. Then it prunes the cells farther than ``radius``
    (float64, :func:`_beyond`; ``corners`` holds each cell's three vertices, ``thin``
    its ``kappa`` and longest edge). It writes the first ``cap`` cells from ``tid *
    cap`` on, and the others as (query, cell) pairs to the overflow list while it has
    room (its counter, shared by every thread, counts them all). ``count`` gets the
    query's total.

    The ``n`` rows run on whole warps (the launch is padded to a multiple of 32
    threads, the spare ones idle), and the float64 test of a cell (some 100 float64
    operations) is gathered as :func:`_packed_winding_kernel` gathers its solid angles:
    a thread walks in rounds of at most ``_WARP_ROUND`` visits and stops a round early
    at a cell that passes the float32 bound, and after each round the threads of a warp
    that stopped so take their tests together. A thread meets its cells in the same
    order as without the rounds, so its slots are the same."""
    tid = wp.tid()
    idle = tid >= n
    q = rows[wp.min(tid, n - wp.int32(1))]
    x = query[q]
    x32 = query32[q]
    r2 = radius[q] * radius[q]
    r2_32 = radius32[q] * radius32[q]
    reach2 = reach32[q] * reach32[q]
    piece = wp.int64(-1)
    if masked != 0:
        piece = query_piece[q]
    zero = wp.float32(0.0)
    k = wp.int64(0)
    stack = _nearest_stack()
    top = int(0)
    ref = root
    go = (not idle) and _box_gap2(node_lo[0], node_hi[0], x32) <= r2_32
    ### The cell that waits for its float64 test (-1: none).
    pending = wp.int64(-1)
    live = wp.int32(1)
    while live > 0:
        visits = wp.int32(0)
        while visits < _WARP_ROUND and pending < wp.int64(0) and (go or top > 0):
            visits += 1
            if not go:
                top -= 1
                ref = stack[top]
            go = False
            if ref < wp.int32(0):
                c = wp.int64(-1) - wp.int64(ref)
                j = c * wp.int64(4)
                h = planes[j]
                s = h[0] * x32[0] + h[1] * x32[1] + h[2] * x32[2] - h[3]
                o = zero
                for e in range(1, 4):
                    h = planes[j + wp.int64(e)]
                    o = wp.max(o, h[0] * x32[0] + h[1] * x32[1] + h[2] * x32[2] - h[3])
                ### (not ``<=``: a NaN, from a degenerate cell, keeps it)
                near = not (s * s + o * o > reach2)
                if piece >= wp.int64(0):
                    near = near and leaf_piece[c] == piece
                if near:
                    pending = c
            else:
                ch = children[ref]
                ### (a slab's distance is never NaN: a NaN direction or offset counts as 0)
                hit_l = _box_gap2(ch.lo_l, ch.hi_l, x32) <= r2_32
                if hit_l and ch.ref_l >= wp.int32(0):
                    hit_l = _joint_gap2(ch.lo_l, ch.hi_l, ch.slab_l, ch.slab_lo_l, ch.slab_hi_l, x32) <= reach2
                hit_r = _box_gap2(ch.lo_r, ch.hi_r, x32) <= r2_32
                if hit_r and ch.ref_r >= wp.int32(0):
                    hit_r = _joint_gap2(ch.lo_r, ch.hi_r, ch.slab_r, ch.slab_lo_r, ch.slab_hi_r, x32) <= reach2
                if piece >= wp.int64(0):
                    bit = wp.int64(1) << (piece % wp.int64(64))
                    if hit_l and ch.ref_l >= wp.int32(0):
                        hit_l = (node_bits[ch.ref_l] & bit) != wp.int64(0)
                    if hit_r and ch.ref_r >= wp.int32(0):
                        hit_r = (node_bits[ch.ref_r] & bit) != wp.int64(0)
                if hit_l:
                    if hit_r:
                        stack[top] = ch.ref_r
                        top += 1
                    ref = ch.ref_l
                    go = True
                elif hit_r:
                    ref = ch.ref_r
                    go = True
        waiting = wp.int32(0)
        if pending >= wp.int64(0):
            waiting = wp.int32(1)
        ### (as in _packed_winding_kernel: the vote gathers the warp, and changes no slot)
        if _warp_count(waiting) > 0:
            if pending >= wp.int64(0):
                c = pending
                i = c * wp.int64(3)
                if not _beyond(x, corners[i], corners[i + wp.int64(1)], corners[i + wp.int64(2)], thin[c], radius[q], r2):
                    if k < cap:
                        cells_out[wp.int64(tid) * cap + k] = c
                    else:
                        slot = wp.atomic_add(overflow_count, 0, wp.int64(1))
                        if slot < overflow_query.shape[0]:
                            overflow_query[slot] = q
                            overflow_cell[slot] = c
                    k += wp.int64(1)
                pending = wp.int64(-1)
        walking = wp.int32(0)
        if go or top > 0:
            walking = wp.int32(1)
        live = _warp_count(walking)
    if not idle:
        count[tid] = k


#: Candidate slots per query of :func:`_ball_candidates`, before its overflow list.
#: Its second pass, which runs only when that list is full, takes about a whole
#: traversal's time however few queries it holds.
#: A performance setting: the outputs do not depend on it; re-tune it when the search
#: changes.
_BALL_SLOTS = 64


@wp.kernel
def _node_boxes_kernel(
    inner: wp.array(dtype=wp.int64),
    left: wp.array(dtype=wp.int64),
    right: wp.array(dtype=wp.int64),
    lo: wp.array(dtype=wp.vec3d),
    hi: wp.array(dtype=wp.vec3d),
):
    """The box of each node ``inner[tid]`` from its two children's."""
    i = inner[wp.tid()]
    lo[i] = wp.min(lo[left[i]], lo[right[i]])
    hi[i] = wp.max(hi[left[i]], hi[right[i]])


def _bottom_up(kernel, levels, arrays, ref: torch.Tensor):
    r"""``kernel`` over the inner nodes of each level of a BVH, deepest first, one
    launch per level (``arrays`` follow the node ids): recorded for the deepest level
    and replayed for the others with their nodes."""
    device, stream = FunctionSpec.warp_launch_context(ref)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        launch = None
        for inner in reversed(levels):
            nodes = wp.from_torch(inner, dtype=wp.int64)
            if launch is None:
                launch = wp.launch(kernel, dim=inner.shape[0], inputs=[nodes, *arrays], device=device, stream=stream, record_cmd=True)
            else:
                launch.set_dim(inner.shape[0])
                launch.set_param_at_index(0, nodes)
            launch.launch(stream)


def _morton_order(simplex: torch.Tensor) -> torch.Tensor:
    r"""The cells ``simplex`` ``(F, 3, 3)`` in the Morton order of their centroids in the
    boundary's canonical frame (:func:`~physicsnemo.mesh.spatial._frame.canonical_frame`),
    stable at equal codes."""
    f = simplex.shape[0]
    e = simplex[:, 1:] - simplex[:, :1]
    frame = canonical_frame(simplex.mean(1), torch.linalg.cross(e[:, 0], e[:, 1], dim=-1).norm(dim=-1))
    ### Column products, not a GEMM (see frame_coordinates).
    return _compute_morton_codes(frame_coordinates(simplex.reshape(-1, 3), frame).reshape(f, 3, 3).mean(1)).argsort(stable=True)


def _tree_boxes(simplex, left, right, levels, leaf_cell):
    r"""Each node's box ``(N, 3)`` twice (least and greatest corner): its cell's at a
    leaf, its children's above (one launch per level), in float32 rounded outward."""
    ### Each cell's leaf (leaf i holds row i).
    leaf = _leaf_nodes(leaf_cell, simplex.shape[0])
    lo, hi = simplex.new_full((left.shape[0], 3), torch.inf), simplex.new_full((left.shape[0], 3), -torch.inf)
    lo[leaf], hi[leaf] = simplex.amin(1), simplex.amax(1)
    children = [wp.from_torch(c.contiguous(), dtype=wp.int64) for c in (left, right)]
    _bottom_up(_node_boxes_kernel, levels, [*children, wp.from_torch(lo, dtype=wp.vec3d), wp.from_torch(hi, dtype=wp.vec3d)], simplex)
    lo32, hi32 = lo.float(), hi.float()
    lo32 = torch.where(lo32.double() > lo, lo32.nextafter(lo32.new_full((), -torch.inf)), lo32)
    hi32 = torch.where(hi32.double() < hi, hi32.nextafter(hi32.new_full((), torch.inf)), hi32)
    return lo32, hi32


@wp.kernel
def _preorder_kernel(
    f: wp.int64,
    left: wp.array(dtype=wp.int64),
    right: wp.array(dtype=wp.int64),
    escape: wp.array(dtype=wp.int64),
    leaf_cell: wp.array(dtype=wp.int64),
    depth: wp.array(dtype=wp.int32),
):
    """The midpoint-split tree over ``f`` sorted cells, its nodes in depth-first
    preorder: the thread of sorted position ``i`` descends from the root and writes
    every node whose range starts at ``i`` (a node at ``p`` over ``[s, s + n)`` has its
    left child at ``p + 1`` over ``[s, s + n // 2)``, its right child at ``p + 2 (n //
    2)``, and the node after its subtree at ``p + 2 n - 1``); leaf ``i`` holds the
    cell of sorted position ``i``."""
    i = wp.int64(wp.tid())
    total = wp.int64(2) * f - wp.int64(1)
    p = wp.int64(0)
    s = wp.int64(0)
    n = f
    d = wp.int32(0)
    while n > wp.int64(1):
        h = n // wp.int64(2)
        if i == s:
            left[p] = p + wp.int64(1)
            right[p] = p + wp.int64(2) * h
            e = p + wp.int64(2) * n - wp.int64(1)
            if e >= total:
                e = wp.int64(-1)
            escape[p] = e
            leaf_cell[p] = wp.int64(-1)
            depth[p] = d
        if i < s + h:
            p = p + wp.int64(1)
            n = h
        else:
            p = p + wp.int64(2) * h
            s = s + h
            n = n - h
        d += wp.int32(1)
    left[p] = wp.int64(-1)
    right[p] = wp.int64(-1)
    e = p + wp.int64(1)
    if e >= total:
        e = wp.int64(-1)
    escape[p] = e
    leaf_cell[p] = i
    depth[p] = d


def _query_order(query: torch.Tensor) -> torch.Tensor:
    r"""The order in which the traversals' threads take the queries ``(Q, 3)``, their
    Morton order: neighbours in one warp open the same nodes. It sets only the speed;
    each query's result is its own."""
    return _compute_morton_codes(query).argsort()


def _leaf_nodes(leaf_cell: torch.Tensor, f: int) -> torch.Tensor:
    r"""The leaves of a tree of :func:`_preorder_cell_tree` over ``f`` cells (the
    nodes with a cell, ``leaf_cell >= 0``), ascending: it has exactly ``f``, so they
    are found without the host learning how many."""
    return torch.nonzero_static(leaf_cell >= 0, size=f)[:, 0]


def _parents(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    r"""Each node's parent ``(N,)``, -1 at the root, from the nodes' children ``left``
    and ``right`` (-1 at a leaf)."""
    n = left.shape[0]
    node = torch.arange(n, device=left.device)
    ### (a leaf's -1 lands in a spare slot of its own: no index repeats, which
    ### deterministic mode would write one after another)
    parent = torch.full((2 * n,), -1, dtype=torch.int64, device=left.device)
    parent[torch.where(left >= 0, left, n + node)] = node
    parent[torch.where(right >= 0, right, n + node)] = node
    return parent[:n]


def _inner_per_level(f: int) -> list[int]:
    r"""The inner nodes at each depth, root first, of the midpoint-split tree over
    ``f`` items with one per leaf (``build_lbvh_topology``'s host recurrence)."""
    sizes, counts = {f: 1}, []
    while any(s > 1 for s in sizes):
        counts.append(sum(c for s, c in sizes.items() if s > 1))
        nxt = {}
        for s, c in sizes.items():
            if s > 1:
                for t in (s // 2, s - s // 2):
                    nxt[t] = nxt.get(t, 0) + c
        sizes = nxt
    return counts


def _preorder_cell_tree(simplex: torch.Tensor, boxes: bool = True):
    r"""A BVH over the cells ``simplex`` ``(F, 3, 3)``, one cell per leaf: the
    midpoint-split LBVH of :class:`physicsnemo.mesh.spatial.BVH`, built by one kernel,
    its nodes in depth-first preorder, so a node's left child is the next node. It
    holds what a stackless traversal needs: each node's two children; its escape
    pointer (the node after its subtree, -1 at the end); the inner nodes of each
    level, root first; each node's cell (-1 inside); and each node's box ``(N, 3)``
    twice (least and greatest corner), in float32 rounded outward for the traversals'
    pruning. The cells are put in Morton order in the boundary's canonical frame
    (:func:`~physicsnemo.mesh.spatial._frame.canonical_frame`), so the tree, and the
    far field of :func:`_packed_winding_sum` on it, is the same in every pose of the
    case. The boxes are in the queries' frame (``None`` without ``boxes``: the winding
    number reads none). Leaf ``i`` holds row ``i`` of ``simplex[order]``, returned
    with ``order`` ``(F,)``."""
    f, dev = simplex.shape[0], simplex.device
    order = _morton_order(simplex)
    n = 2 * f - 1
    left, right, escape, leaf_cell = (torch.empty(n, dtype=torch.int64, device=dev) for _ in range(4))
    depth = torch.empty(n, dtype=torch.int32, device=dev)
    device, stream = FunctionSpec.warp_launch_context(simplex)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _preorder_kernel,
            dim=f,
            inputs=[f, *(wp.from_torch(t, dtype=wp.int64) for t in (left, right, escape, leaf_cell)), wp.from_torch(depth, dtype=wp.int32)],
            device=device,
            stream=stream,
        )
    counts = _inner_per_level(f)
    inner = torch.argsort(torch.where(left >= 0, depth, torch.iinfo(torch.int32).max), stable=True)[: sum(counts)]
    levels = list(inner.split(counts))
    s_sorted = simplex[order]
    box = _tree_boxes(s_sorted, left, right, levels, leaf_cell) if boxes else (None, None)
    return (left, right, escape, levels, leaf_cell, *box), order, s_sorted


def _ball_cells(simplex: torch.Tensor, flat=None):
    r"""The cells' side of :func:`_ball_candidates` (its ``simplex`` and ``flat``), as
    its kernel reads them: the corners ``(3 F, 3)`` (NaN on a zero-area cell), each
    cell's Ericson ``kappa`` and longest edge ``(F, 2)`` (:func:`_thin_bounds`), and
    its planes ``(4 F, 4)``, float32 (NaN where the cell is not certified)."""
    ### Each cell's unit normal and its edges' outward unit normals in its plane
    ### (outward by the vertex order alone, the edges taken cyclically), with their
    ### offsets: a point's distance to the cell is at least the root sum of squares
    ### of its height over the plane and of its largest edge offset.
    a, b, c = simplex.unbind(1)
    n = torch.nn.functional.normalize(torch.linalg.cross(b - a, c - a, dim=-1), dim=-1, eps=0.0)
    rows_ = [torch.cat([n, (n * a).sum(-1, keepdim=True)], -1)]
    for p0, p1 in ((a, b), (b, c), (c, a)):
        m = torch.nn.functional.normalize(torch.linalg.cross(p1 - p0, n, dim=-1), dim=-1, eps=0.0)
        rows_.append(torch.cat([m, (m * p0).sum(-1, keepdim=True)], -1))
    planes = torch.stack([r.float() for r in rows_], 1).reshape(-1, 4)
    del rows_, n
    delta, kappa, longest = _thin_bounds(simplex)
    ### (NaN fails every rejection test of the kernel)
    unsure = delta > torch.finfo(torch.float32).eps / 2
    corners = simplex
    if flat is not None:
        unsure = unsure | flat
        corners = torch.where(flat[:, None, None], torch.nan, simplex)
    planes = torch.where(unsure.repeat_interleave(4)[:, None], torch.nan, planes)
    return corners.reshape(-1, 3).contiguous(), torch.stack([kappa, longest], -1).contiguous(), planes.contiguous()


def _ball_candidates(query: torch.Tensor, radius: torch.Tensor, simplex: torch.Tensor, tree, children, reach, flat=None, rows=None, piece=None, cells=None):
    r"""The (query, cell) pairs ``(P,)``, ``(P,)`` of every cell of ``simplex`` ``(F,
    3, 3)`` within ``radius`` ``(Q,)`` of its query ``(Q, 3)``, all float64. A Warp
    traversal of the BVH ``tree`` over the cells (:func:`_preorder_cell_tree`, its
    nodes' ``children`` from :func:`_child_records`) prunes with its boxes and the
    queries in float32 (rounded outward and padded), and takes the distances to the
    cells in float64.

    An inner node is also skipped where its box and its slab (:func:`_node_slabs`)
    together lie farther than the padded radius of the cells' float32 lower bound
    (:func:`_joint_gap2`). With the slab's direction ``n`` as stored (``|n| <= 1 +
    2^-23``) and offsets ``lo <= n . y <= hi`` over the node's cells (float64, rounded
    outward), a point ``y`` of a cell is at least ``(n . x - hi) / |n|`` from ``x``,
    and at least ``sqrt(t^2 + |x' - box|^2)`` with ``t = n . x - hi`` and ``x' = x - t
    n``, up to the term ``t^2 (|n|^2 - 1)`` (:func:`_joint_gap2`): beside a
    tilted patch the box alone reaches the query's foot on the patch's plane, and the
    slab alone the plane. The float32 products, the moved query's rounding, the
    direction's length and the float64 offsets' rounding stay far inside that pad
    (``32 u32`` of the magnitudes and ``1e-5`` of the radius), so every cell within
    ``radius`` is still found. A cell the search keeps only for lack of a certificate
    (a zero-area or thin one) can go with a node it lies beyond. It is then farther
    than ``radius``, and no output of the caller depends on such a pair, wherever the
    pairs' distances are numbers (the magnitudes ``_BAND_UNITS`` covers): it is not
    the least, it fails the tie test, and a pair that ties on a vertex or an edge of
    its cell would put the cell within ``radius``.

    One pass fills ``_BALL_SLOTS`` slots per query and an overflow list of ``Q``
    pairs. When that list is full, the queries that overflow their slots are searched
    again with as many slots as they need, so no candidate is dropped. The pairs come
    in no particular order (the caller sorts them). The queries are traversed in
    Morton order, so neighbouring threads visit neighbouring nodes. ``reach`` is the
    greatest norm of a vertex.

    The zero-area cells ``flat`` ``(F,)`` (:func:`_zero_area`) have no plane, and the
    float64 distance is not defined on them: they are kept wherever their boxes and
    the slabs above them are reached. Nor are the planes used for a cell whose float64
    normal is not certified to its float32 rounding (``delta > u32``,
    :func:`_thin_bounds`): its float64 distance rejects it only beyond the bound on
    its error (:func:`_beyond`). With ``piece`` (the node bits, the cells' pieces in
    leaf order and the queries' pieces, -1 for every cell, :func:`_piece_masks`), only
    the cells of each query's piece. ``cells`` is :func:`_ball_cells` of ``simplex``
    and ``flat``, made once for any number of searches (``None``: made here)."""
    dev = query.device
    lo, hi = tree[5:]
    corners, thin, planes = _ball_cells(simplex, flat) if cells is None else cells
    q32 = query.float()
    ### (the query's own rounding, then a relative pad far above float32's on the
    ### box test's few operations)
    r32 = ((radius + (query - q32.double()).norm(dim=-1)) * (1 + 1e-5)).float()
    r32 = r32.nextafter(r32.new_full((), torch.inf))
    ### (the lower bound's float32 rounding: the products and offsets, against the
    ### coordinates' magnitude)
    reach32 = ((r32.double() + 16 * torch.finfo(torch.float32).eps * (query.norm(dim=-1) + reach)) * (1 + 1e-5)).float()
    device, stream = FunctionSpec.warp_launch_context(query)
    fixed = [
        wp.from_torch(lo.contiguous(), dtype=wp.vec3f),
        wp.from_torch(hi.contiguous(), dtype=wp.vec3f),
        ### (one cell: the root is its leaf)
        0 if simplex.shape[0] > 1 else -1,
        children[0],
        wp.from_torch(corners, dtype=wp.vec3d),
        wp.from_torch(thin, dtype=wp.vec2d),
        wp.from_torch(planes, dtype=wp.vec4f),
        wp.from_torch(query.contiguous(), dtype=wp.vec3d),
        wp.from_torch(q32.contiguous(), dtype=wp.vec3f),
        wp.from_torch(radius.contiguous(), dtype=wp.float64),
        wp.from_torch(r32.contiguous(), dtype=wp.float32),
        wp.from_torch(reach32.contiguous(), dtype=wp.float32),
    ]
    ### One overflow list for every launch, its counter atomic (int64: an int32 one
    ### would wrap past 2**31 candidates to a negative slot).
    overflow_query, overflow_cell = (torch.empty(query.shape[0], dtype=torch.int64, device=dev) for _ in range(2))
    overflow_count = torch.zeros(1, dtype=torch.int64, device=dev)
    overflow = [wp.from_torch(t, dtype=wp.int64) for t in (overflow_query, overflow_cell, overflow_count)]
    if piece is None:
        none = wp.from_torch(torch.zeros(1, dtype=torch.int64, device=dev), dtype=wp.int64)
        masks = [0, none, none, none]
    else:
        masks = [1, *(wp.from_torch(t.contiguous(), dtype=wp.int64) for t in piece)]

    def search(rows, cap):
        count = torch.zeros(rows.shape[0], dtype=torch.int64, device=dev)
        out = torch.empty(rows.shape[0] * cap, dtype=torch.int64, device=dev)
        ### Blocks of rows whose slots Warp takes as one array (under 2**31 entries:
        ### 33,554,431 rows of 64); one block below that.
        block = (WARP_MAX_ELEMENTS - 1) // cap
        with FunctionSpec.warp_stream_scope(stream):
            wp.init()
            for s in range(0, rows.shape[0], block):
                e = min(s + block, rows.shape[0])
                wp.launch(
                    _ball_candidates_kernel,
                    dim=-(-(e - s) // 32) * 32,
                    inputs=[*fixed, wp.from_torch(rows[s:e], dtype=wp.int64), cap,
                            wp.from_torch(count[s:e], dtype=wp.int64),
                            wp.from_torch(out[s * cap : e * cap], dtype=wp.int64), *overflow, *masks, e - s],
                    device=device,
                    stream=stream,
                )
        return count, out.reshape(-1, cap)

    rows = _query_order(query) if rows is None else rows
    count, out = search(rows, _BALL_SLOTS)
    ### (the host waits for the search here: the work set aside first)
    run_set_aside()
    n_overflow = int(overflow_count[0])
    if n_overflow <= overflow_query.shape[0]:
        keep = torch.arange(_BALL_SLOTS, device=dev) < count[:, None]
        li, pk = rows[:, None].expand_as(out)[keep], out[keep]
        return torch.cat([li, overflow_query[:n_overflow]]), torch.cat([pk, overflow_cell[:n_overflow]])
    over = count > _BALL_SLOTS
    keep = (torch.arange(_BALL_SLOTS, device=dev) < count[:, None]) & ~over[:, None]
    li, pk = rows[:, None].expand_as(out)[keep], out[keep]
    ### (the list is full, so some query overflowed its slots)
    rows = rows[over]
    count, out = search(rows, int(count.max()))
    keep = torch.arange(out.shape[1], device=dev) < count[:, None]
    return torch.cat([li, rows[:, None].expand_as(out)[keep]]), torch.cat([pk, out[keep]])


#: Threads per block of the seed searches' launches (:func:`_nearest_cells`,
#: :func:`_nearest_piece_cells`): two warps, the least block with which an SM's 32
#: resident blocks fill its 2,048 thread slots. A block keeps its slots until its
#: slowest query ends, and the seed searches' traversals vary the most from query
#: to query (on a large interior case a warp's slowest query walks about 1.4 times
#: its mean), so the smallest blocks free the slots soonest. The other traversals
#: keep Warp's default block, which is as fast for them. A performance
#: setting: no query's result depends on it; re-tune it when the searches change.
_SEED_BLOCK = 64

#: Entries of the traversal stacks of :func:`_nearest_cells` and
#: :func:`_ball_candidates`; a midpoint-split tree of
#: ``F`` cells is ``ceil(log2 F)`` deep and needs one more. The kernels take int32 node
#: ids, so ``2 F - 1 < 2^31`` and the tree is at most 30 deep.
_NEAREST_STACK = 64
_nearest_stack = wp.types.vector(length=_NEAREST_STACK, dtype=wp.int32)
_nearest_gaps = wp.types.vector(length=_NEAREST_STACK, dtype=wp.float32)

#: The first run of :func:`_nearest_cell_kernel` skips a node whose box's squared
#: distance times this (1.05 squared) reaches the nearest cell's so far. A performance
#: setting: the second run is exact whatever its value. Inside a finely meshed far
#: field most cells are nearly as far as the nearest one, so a single exact run opens
#: nearly every box that holds the query before it meets a near cell, and a kernel
#: takes as long as its slowest thread. Re-tune it when the search changes.
_NEAREST_FIRST_PASS = 1.05**2

@wp.func
def _vec3f(v: wp.vec3d) -> wp.vec3f:
    return wp.vec3f(wp.float32(v[0]), wp.float32(v[1]), wp.float32(v[2]))


@wp.func
def _box_gap2(lo: wp.vec3f, hi: wp.vec3f, x: wp.vec3f) -> wp.float32:
    """The squared distance from ``x`` to the box ``[lo, hi]``."""
    zero = wp.float32(0.0)
    g0 = wp.max(wp.max(lo[0] - x[0], x[0] - hi[0]), zero)
    g1 = wp.max(wp.max(lo[1] - x[1], x[1] - hi[1]), zero)
    g2 = wp.max(wp.max(lo[2] - x[2], x[2] - hi[2]), zero)
    return g0 * g0 + g1 * g1 + g2 * g2


@wp.func
def _slab_gap2(n: wp.vec3f, lo: wp.float32, hi: wp.float32, x: wp.vec3f) -> wp.float32:
    """The squared distance from ``x`` to the slab ``lo <= n . y <= hi``."""
    s = wp.dot(n, x)
    g = wp.max(wp.max(lo - s, s - hi), wp.float32(0.0))
    return g * g


@wp.kernel
def _node_sum_kernel(
    inner: wp.array(dtype=wp.int64),
    left: wp.array(dtype=wp.int64),
    right: wp.array(dtype=wp.int64),
    value: wp.array(dtype=wp.vec3d),
):
    """The sum of each node ``inner[tid]``'s two children's vectors."""
    i = inner[wp.tid()]
    value[i] = value[left[i]] + value[right[i]]


@wp.kernel
def _node_slab_kernel(
    leaf_cell: wp.array(dtype=wp.int64),
    parent: wp.array(dtype=wp.int64),
    corners: wp.array(dtype=wp.vec3d),
    direction: wp.array(dtype=wp.vec3d),
    lo: wp.array(dtype=wp.float64),
    hi: wp.array(dtype=wp.float64),
):
    """The extent of each node's cells along the node's direction. The thread of each
    leaf walks up from it; a minimum and a maximum are exact, so the result does not
    depend on the threads' order."""
    node = wp.tid()
    c = leaf_cell[node]
    if c < wp.int64(0):
        return
    i = c * wp.int64(3)
    a = corners[i]
    b = corners[i + wp.int64(1)]
    c2 = corners[i + wp.int64(2)]
    p = wp.int64(node)
    while p >= wp.int64(0):
        n = direction[p]
        sa = wp.dot(n, a)
        sb = wp.dot(n, b)
        sc = wp.dot(n, c2)
        wp.atomic_min(lo, p, wp.min(wp.min(sa, sb), sc))
        wp.atomic_max(hi, p, wp.max(wp.max(sa, sb), sc))
        p = parent[p]


def _node_slabs(simplex: torch.Tensor, parity: torch.Tensor, tree):
    r"""Per node of ``tree`` (:func:`_preorder_cell_tree`, its leaves holding the rows of
    ``simplex`` ``(F, 3, 3)`` with orientations ``parity`` ``(F,)``), a slab that holds
    the node's cells: a direction ``(N, 3)`` and the least and the greatest offset of
    their vertices along it ``(N,)`` twice, in float32. The direction is the mean
    normal of the node's cells (their summed area vectors, normalized; zero where they
    cancel). A point's distance to the node's cells is at least its distance to the
    slab. Where the cells form a patch of a smooth surface the slab is as thin as the
    patch is curved, while the patch's box, unless it lies along the axes, is as thick
    as the patch is wide. :func:`_nearest_cells` uses the slab to skip nodes without a
    pad. The offsets' rounding (outward; the query's own product is not padded) can
    then cost it only a cell nearer by float32's roundoff of the coordinates, the
    accuracy of its float32 distances themselves. :func:`_ball_candidates`, which must
    not miss a cell, tests the slab against a padded radius."""
    left, right, _, levels, leaf_cell, _, _ = tree
    n, leaf = left.shape[0], _leaf_nodes(leaf_cell, simplex.shape[0])
    cell = leaf_cell[leaf]
    e = simplex[cell, 1:] - simplex[cell, :1]
    total = simplex.new_zeros(n, 3)
    total[leaf] = parity[cell, None] * torch.linalg.cross(e[:, 0], e[:, 1], dim=-1)
    children = [wp.from_torch(c.contiguous(), dtype=wp.int64) for c in (left, right)]
    _bottom_up(_node_sum_kernel, levels, [*children, wp.from_torch(total, dtype=wp.vec3d)], simplex)
    direction = torch.nn.functional.normalize(total, dim=-1).float()
    parent = _parents(left, right)
    lo, hi = simplex.new_full((n,), torch.inf), simplex.new_full((n,), -torch.inf)
    device, stream = FunctionSpec.warp_launch_context(simplex)
    with FunctionSpec.warp_stream_scope(stream):
        wp.launch(
            _node_slab_kernel,
            dim=n,
            inputs=[
                wp.from_torch(leaf_cell.contiguous(), dtype=wp.int64),
                wp.from_torch(parent, dtype=wp.int64),
                wp.from_torch(simplex.reshape(-1, 3).contiguous(), dtype=wp.vec3d),
                wp.from_torch(direction.double(), dtype=wp.vec3d),
                wp.from_torch(lo, dtype=wp.float64),
                wp.from_torch(hi, dtype=wp.float64),
            ],
            device=device,
            stream=stream,
        )
    lo32, hi32 = lo.float(), hi.float()
    lo32 = torch.where(lo32.double() > lo, lo32.nextafter(lo32.new_full((), -torch.inf)), lo32)
    hi32 = torch.where(hi32.double() < hi, hi32.nextafter(hi32.new_full((), torch.inf)), hi32)
    return direction.contiguous(), lo32, hi32


@wp.kernel
def _pack_children_kernel(
    node_lo: wp.array(dtype=wp.vec3f),
    node_hi: wp.array(dtype=wp.vec3f),
    left: wp.array(dtype=wp.int64),
    right: wp.array(dtype=wp.int64),
    leaf_cell: wp.array(dtype=wp.int64),
    slab_n: wp.array(dtype=wp.vec3f),
    slab_lo: wp.array(dtype=wp.float32),
    slab_hi: wp.array(dtype=wp.float32),
    children: wp.array(dtype=_NodeChildren),
):
    """One :class:`_NodeChildren` record per internal node ``i``: its two children's
    boxes and slabs, and each child as a node id or, for a leaf, ``-1 - cell``."""
    i = wp.tid()
    a = left[i]
    if a < wp.int64(0):
        return
    b = right[i]
    ch = _NodeChildren()
    ch.lo_l = node_lo[a]
    ch.hi_l = node_hi[a]
    ch.lo_r = node_lo[b]
    ch.hi_r = node_hi[b]
    ch.slab_l = slab_n[a]
    ch.slab_r = slab_n[b]
    ch.slab_lo_l = slab_lo[a]
    ch.slab_hi_l = slab_hi[a]
    ch.slab_lo_r = slab_lo[b]
    ch.slab_hi_r = slab_hi[b]
    ch.ref_l = wp.int32(a)
    if leaf_cell[a] >= wp.int64(0):
        ch.ref_l = wp.int32(-1) - wp.int32(leaf_cell[a])
    ch.ref_r = wp.int32(b)
    if leaf_cell[b] >= wp.int64(0):
        ch.ref_r = wp.int32(-1) - wp.int32(leaf_cell[b])
    children[i] = ch


def _child_records(tree, slabs):
    r"""One :class:`_NodeChildren` per node of ``tree`` (:func:`_preorder_cell_tree`;
    unset at the leaves) from the nodes' boxes and ``slabs`` (:func:`_node_slabs`), as
    the Warp array the seed and ball traversals read, with the buffer that holds it. A
    traversal takes as long as its slowest query's chain of loads. With both children
    in their parent's record, that is one load per opened node, not one per node
    tested (the ball search) or two per opened node (the seed) from the nodes' own
    arrays."""
    left, right, _, _, leaf_cell, lo, hi = tree
    device, stream = FunctionSpec.warp_launch_context(left)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        ### (zeroed: the leaves' records and the records' padding are never written, and
        ### a prepared surface's arrays are the same in every run, bit for bit)
        buffer = torch.zeros(left.shape[0] * wp.types.type_size_in_bytes(_NodeChildren), dtype=torch.uint8, device=left.device)
        children = wp.array(ptr=buffer.data_ptr(), dtype=_NodeChildren, shape=(left.shape[0],), device=device)
        wp.launch(
            _pack_children_kernel,
            dim=left.shape[0],
            inputs=[
                wp.from_torch(lo.contiguous(), dtype=wp.vec3f),
                wp.from_torch(hi.contiguous(), dtype=wp.vec3f),
                *(wp.from_torch(t.contiguous(), dtype=wp.int64) for t in (left, right, leaf_cell)),
                wp.from_torch(slabs[0], dtype=wp.vec3f),
                wp.from_torch(slabs[1], dtype=wp.float32),
                wp.from_torch(slabs[2], dtype=wp.float32),
                children,
            ],
            device=device,
            stream=stream,
        )
    return children, buffer


@wp.kernel
def _nearest_cell_kernel(
    node_lo: wp.array(dtype=wp.vec3f),
    node_hi: wp.array(dtype=wp.vec3f),
    root: wp.int32,
    children: wp.array(dtype=_NodeChildren),
    corners: wp.array(dtype=wp.vec3f),
    query32: wp.array(dtype=wp.vec3f),
    rows: wp.array(dtype=wp.int64),
    nearest: wp.array(dtype=wp.int64),
):
    """A cell nearest to the query ``rows[tid]`` in float32. A depth-first traversal
    of the BVH from ``root`` reads one record per inner node (``children``), nearer
    child first. It skips the nodes no nearer than the nearest cell so far, each
    stacked with its distance: the larger of its box's and its slab's
    (:func:`_node_slabs`). It runs twice. The first run also skips the nodes within
    the factor ``_NEAREST_FIRST_PASS`` of the nearest so far, so it ends early at a
    cell within that factor of the nearest; the second, exact, starts from that
    cell's distance. A NaN distance
    (a degenerate cell) is never the nearest; with no other cell, ``nearest`` keeps
    its value."""
    q = rows[wp.tid()]
    x = query32[q]
    best = wp.float32(wp.inf)
    found = wp.int64(-1)
    nodes = _nearest_stack()
    gaps = _nearest_gaps()
    run = int(0)
    while run < 2:
        scale = wp.float32(1.0)
        if run == 0:
            scale = wp.float32(_NEAREST_FIRST_PASS)
        nodes[0] = root
        gaps[0] = _box_gap2(node_lo[0], node_hi[0], x)
        top = int(1)
        while top > 0:
            top -= 1
            if gaps[top] * scale < best:
                ref = nodes[top]
                if ref < wp.int32(0):
                    c = wp.int64(-1) - wp.int64(ref)
                    i = c * wp.int64(3)
                    d2 = _triangle_distance2(x, corners[i], corners[i + wp.int64(1)], corners[i + wp.int64(2)])
                    if d2 < best:
                        best = d2
                        found = c
                else:
                    ch = children[ref]
                    near = ch.ref_l
                    far = ch.ref_r
                    ### (neither distance is ever NaN: Warp's ``max`` skips a NaN, so a NaN
                    ### bound counts as 0 and its node is opened, with the slabs as without)
                    g_near = wp.max(_box_gap2(ch.lo_l, ch.hi_l, x), _slab_gap2(ch.slab_l, ch.slab_lo_l, ch.slab_hi_l, x))
                    g_far = wp.max(_box_gap2(ch.lo_r, ch.hi_r, x), _slab_gap2(ch.slab_r, ch.slab_lo_r, ch.slab_hi_r, x))
                    ### (at equal distances, as inside both boxes, the nearer centre first)
                    swap = g_far < g_near
                    if g_far == g_near:
                        e_near = wp.float32(0.5) * (ch.lo_l + ch.hi_l) - x
                        e_far = wp.float32(0.5) * (ch.lo_r + ch.hi_r) - x
                        swap = wp.dot(e_far, e_far) < wp.dot(e_near, e_near)
                    if swap:
                        near = ch.ref_r
                        far = ch.ref_l
                        g = g_near
                        g_near = g_far
                        g_far = g
                    if g_far * scale < best:
                        nodes[top] = far
                        gaps[top] = g_far
                        top += 1
                    if g_near * scale < best:
                        nodes[top] = near
                        gaps[top] = g_near
                        top += 1
        run += 1
    if found >= wp.int64(0):
        nearest[q] = found


def _nearest_cells(query: torch.Tensor, simplex: torch.Tensor, tree, children, rows=None) -> torch.Tensor:
    r"""For each query ``(Q, 3)``, the index of a cell of ``simplex`` ``(F, 3, 3)``
    nearest to it in float32 ``(Q,)``, up to the rounding of the slab test, by a Warp
    traversal of the BVH ``tree`` over the cells (:func:`_preorder_cell_tree`) on its
    nodes' ``children`` (:func:`_child_records`); which of the cells at equal distances
    is unspecified, and it is cell 0 when every distance is NaN. Its exact distance
    bounds the closest one, so any cell would do for the search radius; a near one
    keeps the radius, and so the candidate pairs, few. The queries are traversed in
    Morton order."""
    lo, hi = tree[5:]
    nearest = torch.zeros(query.shape[0], dtype=torch.int64, device=query.device)
    device, stream = FunctionSpec.warp_launch_context(query)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _nearest_cell_kernel,
            dim=query.shape[0],
            inputs=[
                wp.from_torch(lo.contiguous(), dtype=wp.vec3f),
                wp.from_torch(hi.contiguous(), dtype=wp.vec3f),
                ### (one cell: the root is its leaf)
                0 if simplex.shape[0] > 1 else -1,
                children[0],
                wp.from_torch(simplex.reshape(-1, 3).float().contiguous(), dtype=wp.vec3f),
                wp.from_torch(query.float().contiguous(), dtype=wp.vec3f),
                wp.from_torch(_query_order(query) if rows is None else rows, dtype=wp.int64),
                wp.from_torch(nearest, dtype=wp.int64),
            ],
            device=device,
            stream=stream,
            block_dim=_SEED_BLOCK,
        )
    return nearest


@wp.func
def _padded_gap2(g: wp.float32, pad: wp.float32) -> wp.float32:
    """The squared distance ``g`` of a node's box or slab less the length ``pad``."""
    r = wp.max(wp.sqrt(g) - pad, wp.float32(0.0))
    return r * r


@wp.func
def _joint_gap2(lo: wp.vec3f, hi: wp.vec3f, n: wp.vec3f, slo: wp.float32, shi: wp.float32, x: wp.vec3f) -> wp.float32:
    """A lower bound on the squared distance from ``x`` to the points of the box ``[lo,
    hi]`` that lie in the slab ``slo <= n . y <= shi`` (:func:`_node_slabs`): the larger
    of the box's squared distance and ``t^2 + |x' - box|^2``, where ``t = n . x - shi``
    (or ``n . x - slo``) is the query's offset beyond the slab and ``x' = x - t n``. For
    every ``y`` in the slab, ``|x - y|^2 >= |x - y|^2 + 2 t (n . y - shi) = |y - x'|^2 + 2
    t^2 - t^2 |n|^2``, at least ``|x' - box|^2 + t^2`` less ``t^2 (|n|^2 - 1)`` (the
    slab's constraint by its Lagrange multiplier ``t``). ``n`` is a unit vector to
    float32's rounding, so that term is rounding, which the callers' pad covers with the
    rest (:func:`_nearest_piece_cells`). Where a patch of a smooth surface lies beside
    the query, its box can reach as near as the query's own foot on the patch's plane
    while its cells lie away from that foot; this bound is then the distance to the
    patch's nearest part of the plane, not to the plane. Without slabs (a zero direction between infinite offsets) it is the box's."""
    s = wp.dot(n, x)
    t = wp.float32(0.0)
    if s > shi:
        t = s - shi
    elif s < slo:
        t = s - slo
    g = _box_gap2(lo, hi, x)
    if t != wp.float32(0.0):
        g = wp.max(g, t * t + _box_gap2(lo, hi, x - t * n))
    return g


@wp.func
def _ordered_children(ch: _NodeChildren, x: wp.vec3f):
    """The two children of the record ``ch``, the nearer to ``x`` first, each with its
    distance (:func:`_joint_gap2`), as ``near, g_near, far, g_far``; at equal distances,
    as inside both boxes, the one with the nearer centre first. Neither distance is
    ever NaN: Warp's ``max`` skips a NaN, so a NaN bound counts as 0 and its node is
    opened, with the slabs as without."""
    near = ch.ref_l
    far = ch.ref_r
    g_near = _joint_gap2(ch.lo_l, ch.hi_l, ch.slab_l, ch.slab_lo_l, ch.slab_hi_l, x)
    g_far = _joint_gap2(ch.lo_r, ch.hi_r, ch.slab_r, ch.slab_lo_r, ch.slab_hi_r, x)
    swap = g_far < g_near
    if g_far == g_near:
        e_near = wp.float32(0.5) * (ch.lo_l + ch.hi_l) - x
        e_far = wp.float32(0.5) * (ch.lo_r + ch.hi_r) - x
        swap = wp.dot(e_far, e_far) < wp.dot(e_near, e_near)
    if swap:
        near = ch.ref_r
        far = ch.ref_l
        g = g_near
        g_near = g_far
        g_far = g
    return near, g_near, far, g_far


@wp.func
def _cell_d2(c: wp.int64, x_u: wp.vec3f, inv: wp.float32, unit: wp.array(dtype=wp.float32), corners: wp.array(dtype=wp.vec3f)):
    """The float32 squared distance from the query ``x_u`` (in the length unit
    ``1 / inv``) to the cell ``c``, scaled back by ``unit[1]``."""
    i = c * wp.int64(3)
    return unit[1] * _triangle_distance2(x_u, corners[i] * inv, corners[i + wp.int64(1)] * inv, corners[i + wp.int64(2)] * inv)


@wp.func
def _nearest_search(
    bound: wp.float32,
    cell: wp.int64,
    scale: wp.float32,
    padded: bool,
    x: wp.vec3f,
    pad: wp.float32,
    root: wp.int32,
    g_root: wp.float32,
    children: wp.array(dtype=_NodeChildren),
    corners: wp.array(dtype=wp.vec3f),
    unit: wp.array(dtype=wp.float32),
):
    """One run of :func:`_nearest_piece_cells_kernel`'s search for the nearest cell:
    from the bound ``bound`` and its cell ``cell``, the least float32 squared distance
    from ``x`` below it and a cell at it, by a depth-first traversal from ``root``,
    nearer child first (:func:`_ordered_children`), that opens a node whose distance
    times ``scale`` is below the bound so far; with ``padded``, each node's distance is
    taken less ``pad`` (:func:`_padded_gap2`)."""
    inv = unit[0]
    x_u = x * inv
    nodes = _nearest_stack()
    gaps = _nearest_gaps()
    nodes[0] = root
    gaps[0] = g_root
    if padded:
        gaps[0] = _padded_gap2(g_root, pad)
    top = int(1)
    while top > 0:
        top -= 1
        g = gaps[top]
        if g * scale < bound:
            ref = nodes[top]
            if ref < wp.int32(0):
                c = wp.int64(-1) - wp.int64(ref)
                d2 = _cell_d2(c, x_u, inv, unit, corners)
                if d2 < bound:
                    bound = d2
                    cell = c
            else:
                near, g_near, far, g_far = _ordered_children(children[ref], x)
                if padded:
                    g_near = _padded_gap2(g_near, pad)
                    g_far = _padded_gap2(g_far, pad)
                if g_far * scale < bound:
                    nodes[top] = far
                    gaps[top] = g_far
                    top += 1
                if g_near * scale < bound:
                    nodes[top] = near
                    gaps[top] = g_near
                    top += 1
    return bound, cell


@wp.func
def _piece_open(
    ref: wp.int32,
    g: wp.float32,
    limit: wp.float32,
    node_bits: wp.array(dtype=wp.int64),
    leaf_piece: wp.array(dtype=wp.int64),
    piece_best: wp.array(dtype=wp.float32),
    base: wp.int64,
    n_pieces: wp.int64,
) -> bool:
    """Whether :func:`_nearest_piece_cells_kernel` opens the node or leaf ``ref`` at
    squared distance ``g``: within ``limit`` and nearer than the nearest cell so far
    of some piece among its cells (every piece whose bit it holds)."""
    go = bool(False)
    if g < limit:
        if ref < wp.int32(0):
            go = g < piece_best[base + leaf_piece[wp.int64(-1) - wp.int64(ref)]]
        else:
            bits = node_bits[ref]
            p = wp.int64(0)
            while p < n_pieces and not go:
                if (bits & (wp.int64(1) << (p % wp.int64(64)))) != wp.int64(0):
                    go = g < piece_best[base + p]
                p += wp.int64(1)
    return go


@wp.kernel
def _nearest_piece_cells_kernel(
    node_lo: wp.array(dtype=wp.vec3f),
    node_hi: wp.array(dtype=wp.vec3f),
    root: wp.int32,
    children: wp.array(dtype=_NodeChildren),
    corners: wp.array(dtype=wp.vec3f),
    query32: wp.array(dtype=wp.vec3f),
    rows: wp.array(dtype=wp.int64),
    node_bits: wp.array(dtype=wp.int64),
    leaf_piece: wp.array(dtype=wp.int64),
    n_pieces: wp.int64,
    band2: wp.float32,
    unit: wp.array(dtype=wp.float32),
    pad: wp.array(dtype=wp.float32),
    nearest: wp.array(dtype=wp.int64),
    piece_best: wp.array(dtype=wp.float32),
    piece_cell: wp.array(dtype=wp.int64),
):
    """For the query ``rows[tid]``, the cell nearest to it in float32 (``nearest``) at
    squared distance ``m``, and for each piece of the surface (``leaf_piece``, the
    cells' pieces in leaf order; ``node_bits``, :func:`_piece_masks`) that piece's cell
    nearest to it among those nearer than ``band2 m`` (``piece_cell``, row ``q`` of
    ``(Q, n_pieces)``; -1 where it has none), with each piece's squared distance so far
    in ``piece_best``. First two runs as :func:`_nearest_cell_kernel`'s, on this
    kernel's bounds and distances (:func:`_nearest_search`): the plain search within
    the factor ``_NEAREST_FIRST_PASS``, which ends early at a cell within that factor
    of the nearest, then the exact one from its distance. The nearest cell's own piece
    takes that cell (if ``m`` is below ``band2 m``). Then one traversal for every other
    piece: from the bound ``band2 m`` on, it opens a node while it lies within the band
    and nearer than the nearest cell so far of some other piece among its cells
    (:func:`_piece_open`; the own piece's bound is -inf), so it opens no node beyond
    the band and each piece's search stops at its own nearest cell in it. The cells'
    distances are computed in the length unit ``unit[0]`` (its inverse and its square,
    powers of two) and scaled back, which is exact, so that their products of four
    lengths do not overflow at any scale: the pieces in the band are the same at every
    scale (while the squared lengths are normal float32 numbers). The exact searches
    take each node's distance (:func:`_joint_gap2`) less the query's ``pad`` (a length;
    :func:`_padded_gap2`), which covers the float32 rounding of the corners, of the
    nodes' distances and of the cells' float32 distances: a node they skip holds no
    cell whose float32 distance passes their tests. Each bound only falls, so ``m`` is
    the least of all the cells' (a NaN one aside) and each piece within the band has
    the least of its cells'. The pieces in the band and these distances, though not
    which of equally near cells is kept, are then the same with the slabs as without,
    which the search builds or not by the number of queries
    (:data:`_SLAB_CELLS_PER_QUERY`), and in any order of the traversal."""
    q = rows[wp.tid()]
    x = query32[q]
    pq = pad[q]
    g_root = _box_gap2(node_lo[0], node_hi[0], x)
    first = wp.float32(_NEAREST_FIRST_PASS)
    best, found = _nearest_search(
        wp.float32(wp.inf), wp.int64(-1), first, False, x, pq, root, g_root, children, corners, unit
    )
    best, found = _nearest_search(best, found, wp.float32(1.0), True, x, pq, root, g_root, children, corners, unit)
    base = q * n_pieces
    limit = best * band2
    p = wp.int64(0)
    while p < n_pieces:
        piece_best[base + p] = limit
        p += wp.int64(1)
    if found >= wp.int64(0):
        nearest[q] = found
        own = base + leaf_piece[found]
        piece_best[own] = -wp.float32(wp.inf)
        if best < limit:
            piece_cell[own] = found
    ### (every other piece in one traversal)
    inv = unit[0]
    x_u = x * inv
    nodes = _nearest_stack()
    gaps = _nearest_gaps()
    nodes[0] = root
    gaps[0] = _padded_gap2(g_root, pq)
    top = int(1)
    while top > 0:
        top -= 1
        g = gaps[top]
        ref = nodes[top]
        if _piece_open(ref, g, limit, node_bits, leaf_piece, piece_best, base, n_pieces):
            if ref < wp.int32(0):
                c = wp.int64(-1) - wp.int64(ref)
                d2 = _cell_d2(c, x_u, inv, unit, corners)
                slot = base + leaf_piece[c]
                if d2 < piece_best[slot]:
                    piece_best[slot] = d2
                    piece_cell[slot] = c
            else:
                near, g_near, far, g_far = _ordered_children(children[ref], x)
                g_near = _padded_gap2(g_near, pq)
                g_far = _padded_gap2(g_far, pq)
                if g_far < limit:
                    nodes[top] = far
                    gaps[top] = g_far
                    top += 1
                if g_near < limit:
                    nodes[top] = near
                    gaps[top] = g_near
                    top += 1


def _piece_masks(tree, leaf_piece: torch.Tensor) -> torch.Tensor:
    r"""Per node of ``tree`` (:func:`_preorder_cell_tree`), the bit ``piece % 64`` of
    every piece among its cells (``leaf_piece`` ``(F,)``, in leaf order), so that a
    traversal for one piece skips the nodes without it; at a leaf the kernels read
    ``leaf_piece`` itself."""
    left, right, _, levels, leaf_cell, _, _ = tree
    bits = torch.where(leaf_cell >= 0, 1 << (leaf_piece[leaf_cell.clamp_min(0)] % 64), 0)
    for inner in reversed(levels):
        bits[inner] = bits[left[inner]] | bits[right[inner]]
    return bits


def _nearest_piece_cells(query, simplex, tree, children, bits, leaf_piece, n_pieces: int, band: float, rows, reach):
    r""":func:`_nearest_cells` in one kernel with, for each query ``(Q, 3)`` and
    piece, the index of a cell of that piece nearest to it in float32 ``(Q,
    n_pieces)``, or -1 where that piece has no cell within ``(1 + band)`` times the
    nearest cell's distance (:func:`_nearest_piece_cells_kernel`); which of equally
    near cells is unspecified. ``reach`` is the
    greatest norm of a vertex. The nodes' distances are padded by the bound
    :func:`_ball_candidates` pads its float32 lower bounds by, 16 float32 epsilons of
    the query's and the vertices' magnitudes. It holds the float32 rounding of the
    cells' corners (the boxes and slabs are of the float64 cells) and of the nodes'
    joint bounds (:func:`_joint_gap2`: the query's offset beyond the slab, the moved
    query and ``|n| - 1`` besides the box's distance), about 5 of its epsilons to first
    order and at most 1.8 in a probe over thin tilted patches and far queries, and the
    error of the cells' own float32 distances below the exact ones, at most 1.4 in a
    probe over slivers, needles and far queries (Ericson's method errs high on slivers,
    which is safe here), so no cell nearer than a test is skipped. (The kernel's
    docstring names a cap on the slabs that the search does not have: it builds them
    whatever its number of queries, :func:`_search_setup`. That text stays as it is,
    since a Warp kernel's text names its compiled symbol, and under another symbol
    this kernel can round its float32 distances otherwise, by an ulp.)"""
    lo, hi = tree[5:]
    dev = query.device
    nearest = torch.zeros(query.shape[0], dtype=torch.int64, device=dev)
    piece_best = torch.empty(query.shape[0] * n_pieces, dtype=torch.float32, device=dev)
    piece_cell = torch.full((query.shape[0] * n_pieces,), -1, dtype=torch.int64, device=dev)
    ### (the power of two nearest above the cells' extent: its inverse and its square)
    e = torch.frexp(simplex.abs().amax().float()).exponent
    unit = torch.ldexp(torch.ones(2, dtype=torch.float32, device=dev), torch.stack([-e, 2 * e]))
    pad = (16 * torch.finfo(torch.float32).eps * (query.double().norm(dim=-1) + reach)).float()
    device, stream = FunctionSpec.warp_launch_context(query)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _nearest_piece_cells_kernel,
            dim=query.shape[0],
            inputs=[
                wp.from_torch(lo.contiguous(), dtype=wp.vec3f),
                wp.from_torch(hi.contiguous(), dtype=wp.vec3f),
                0 if simplex.shape[0] > 1 else -1,
                children[0],
                wp.from_torch(simplex.reshape(-1, 3).float().contiguous(), dtype=wp.vec3f),
                wp.from_torch(query.float().contiguous(), dtype=wp.vec3f),
                wp.from_torch(rows, dtype=wp.int64),
                wp.from_torch(bits.contiguous(), dtype=wp.int64),
                wp.from_torch(leaf_piece.contiguous(), dtype=wp.int64),
                n_pieces,
                float((1 + band) ** 2),
                wp.from_torch(unit, dtype=wp.float32),
                wp.from_torch(pad, dtype=wp.float32),
                wp.from_torch(nearest, dtype=wp.int64),
                wp.from_torch(piece_best, dtype=wp.float32),
                wp.from_torch(piece_cell, dtype=wp.int64),
            ],
            device=device,
            stream=stream,
            block_dim=_SEED_BLOCK,
        )
    return nearest, piece_cell.reshape(-1, n_pieces)


def piece_table_bytes(dim: int, dtype: torch.dtype) -> int:
    r"""The most bytes per (query, piece) that the search's dense tables over the
    surface's connected pieces hold at once (:func:`_search_query`, on a surface of
    two or more pieces), from the dtypes of their allocations. In three dimensions:
    each piece's float32 squared distance and int64 nearest cell
    (:func:`_nearest_piece_cells`), then that cell with the flag of whether the piece
    has one and the flags' int64 cast, where they are counted per query. In two: each
    piece's least squared distance in the queries' ``dtype``
    (:func:`_segment_candidates`), at its join with the chunks', then with its flags,
    and with the flags and their count's cast."""
    e, i64, b = dtype.itemsize, torch.int64.itemsize, torch.bool.itemsize
    if dim == 3:
        return max(torch.float32.itemsize + i64, i64 + b + i64)
    return max(2 * e + b, e + b + i64)


def _segment_candidates(query: torch.Tensor, points: torch.Tensor, cells: torch.Tensor, margin: torch.Tensor, ends=None):
    r"""The (query, segment) pairs whose distance, computed in the queries'
    precision, is within ``margin`` ``(Q,)`` of the query's least: a brute force
    over the segments, chunked over the queries. With ``ends``, the ends of runs of
    the segments (the pieces, :func:`_closest_candidates_impl`), also each query's
    least squared distance to each run ``(Q, runs)``, in the same precision."""
    a, b = points[cells[:, 0]][None], points[cells[:, 1]][None]
    chunk = max(1, _SEARCH_PAIRS // cells.shape[0])
    ### (seeded empty, so that zero queries give zero pairs)
    li = [torch.empty(0, dtype=torch.long, device=query.device)]
    pk = [torch.empty(0, dtype=torch.long, device=query.device)]
    least = [query.new_empty(0, 0 if ends is None else len(ends))]
    for s in range(0, query.shape[0], chunk):
        d2 = _segment_distance2(query[s : s + chunk, None], a, b)
        reach = (d2.amin(-1, keepdim=True).sqrt() + margin[s : s + chunk, None]).square()
        i, k = (d2 <= reach).nonzero(as_tuple=True)
        li.append(s + i)
        pk.append(k)
        if ends is not None:
            least.append(torch.stack([d2[:, a_:b_].amin(-1) for a_, b_ in zip([0, *ends[:-1]], ends)], -1))
    if ends is None:
        return torch.cat(li), torch.cat(pk)
    return torch.cat(li), torch.cat(pk), torch.cat(least)


@wp.func
def _solid_angle(x: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d) -> wp.float64:
    """The signed solid angle of the triangle ``abc`` seen from ``x`` (Van Oosterom
    and Strackee 1983), positive when ``x`` lies on the side opposite to ``(b - a) x
    (c - a)``."""
    p = a - x
    q = b - x
    r = c - x
    lp = wp.length(p)
    lq = wp.length(q)
    lr = wp.length(r)
    den = lp * lq * lr + wp.dot(p, q) * lr + wp.dot(p, r) * lq + wp.dot(q, r) * lp
    return wp.float64(2.0) * wp.atan2(wp.dot(p, wp.cross(q, r)), den)


@wp.kernel
def _node_moments_kernel(
    inner: wp.array(dtype=wp.int64),
    left: wp.array(dtype=wp.int64),
    right: wp.array(dtype=wp.int64),
    weight: wp.array(dtype=wp.float64),
    centre: wp.array(dtype=wp.vec3d),
    dipole: wp.array(dtype=wp.vec3d),
    spread: wp.array(dtype=wp.mat33d),
):
    """The far-field moments of each node ``inner[tid]`` from its two children's
    (:func:`_packed_winding_sum`)."""
    i = inner[wp.tid()]
    a = left[i]
    b = right[i]
    s = weight[a] + weight[b]
    p = wp.float64(0.5) * (centre[a] + centre[b])
    if s > wp.float64(0.0):
        p = (weight[a] * centre[a] + weight[b] * centre[b]) / s
    weight[i] = s
    centre[i] = p
    dipole[i] = dipole[a] + dipole[b]
    ea = centre[a] - p
    eb = centre[b] - p
    spread[i] = spread[a] + wp.outer(dipole[a], ea) + spread[b] + wp.outer(dipole[b], eb)


def _node_radii(simplex: torch.Tensor, centre: torch.Tensor, tree) -> torch.Tensor:
    r"""The radius of each node of ``tree`` about its centre ``centre`` ``(N, 3)``:
    the distance to the farthest vertex of its cells (``simplex``, in leaf order).
    Each cell is measured from its leaf, then from each ancestor in turn, one level a
    step, and each node keeps the greatest distance (a maximum, the same in any order
    of the writes)."""
    left, right, _, levels, leaf_cell, _, _ = tree
    ### (the root, node 0, its own parent: a cell measured from it again changes
    ### nothing)
    parent = _parents(left, right).clamp_min(0)
    ### (leaf i holds cell i, :func:`_preorder_cell_tree`)
    node = _leaf_nodes(leaf_cell, simplex.shape[0])
    radius = centre.new_zeros(centre.shape[0])
    for _ in range(len(levels) + 1):
        c = centre[node]
        ### (one vertex at a time: no (F, 3, 3) temporary)
        far = (simplex[:, 0] - c).norm(dim=-1)
        for k in range(1, simplex.shape[1]):
            far = torch.maximum(far, (simplex[:, k] - c).norm(dim=-1))
        radius.scatter_reduce_(0, node, far, "amax")
        node = parent[node]
    return radius


def _winding_moments(simplex: torch.Tensor, parity: torch.Tensor, area: torch.Tensor, tree):
    r"""The far-field data of :func:`_packed_winding_sum` per node of ``tree``: the
    centre, the squared far-field radius, the dipole and its spread, then the cells'
    corners and parities, contiguous, as its records and traversal read them."""
    left, right, escape, levels, leaf_cell, _, _ = tree
    n, leaf = left.shape[0], _leaf_nodes(leaf_cell, simplex.shape[0])
    cell = leaf_cell[leaf]
    centroid = simplex.mean(1)
    weight, centre, dipole = simplex.new_zeros(n), simplex.new_zeros(n, 3), simplex.new_zeros(n, 3)
    spread = simplex.new_zeros(n, 3, 3)
    weight[leaf], centre[leaf], dipole[leaf] = area[cell].norm(dim=-1), centroid[cell], area[cell]
    _bottom_up(
        _node_moments_kernel,
        levels,
        [
            *(wp.from_torch(c.contiguous(), dtype=wp.int64) for c in (left, right)),
            wp.from_torch(weight, dtype=wp.float64),
            wp.from_torch(centre, dtype=wp.vec3d),
            wp.from_torch(dipole, dtype=wp.vec3d),
            wp.from_torch(spread, dtype=wp.mat33d),
        ],
        simplex,
    )
    ### (each float64 moment freed as it is rounded, before the radii's temporaries)
    del weight, centroid
    dipole = dipole.float().contiguous()
    spread = spread.float().contiguous()
    far2 = (WINDING_NUMBER_BETA * _node_radii(simplex, centre, tree)).square().float().contiguous()
    return centre.contiguous(), far2, dipole, spread, simplex.reshape(-1, 3).contiguous(), parity.contiguous()


@wp.struct
class _WindingNode:
    """What :func:`_packed_winding_kernel` reads of a node, in one record: the dipole and
    its spread, the squared far-field radius, the node after its subtree, its cell (-1
    inside) and the centre rounded to float32 (the exact pass reads the float64 centres
    from their own array)."""

    dipole: wp.vec3f
    spread: wp.mat33f
    far2: wp.float32
    escape: wp.int32
    cell: wp.int32
    centre: wp.vec3f


@wp.kernel
def _pack_winding_kernel(
    centre: wp.array(dtype=wp.vec3d),
    far2: wp.array(dtype=wp.float32),
    dipole: wp.array(dtype=wp.vec3f),
    spread: wp.array(dtype=wp.mat33f),
    escape: wp.array(dtype=wp.int64),
    leaf_cell: wp.array(dtype=wp.int64),
    nodes: wp.array(dtype=_WindingNode),
):
    """One :class:`_WindingNode` record per node ``i`` from the far-field arrays, its
    centre rounded to float32."""
    i = wp.tid()
    node = _WindingNode()
    node.centre = _vec3f(centre[i])
    node.far2 = far2[i]
    node.dipole = dipole[i]
    node.spread = spread[i]
    node.escape = wp.int32(escape[i])
    node.cell = wp.int32(leaf_cell[i])
    nodes[i] = node


#: The unit roundoffs of float32 and float64, which the winding number's certificate
#: (:func:`_certified_winding_kernel`) counts its bounds in, and the relative pad over
#: the bounds' second-order terms and their own float32 rounding (each a few float32
#: roundoffs, against the pad's 256).
_ROUND32 = wp.constant(2.0**-24)
_ROUND64 = wp.constant(2.0**-53)
_BOUND_PAD = wp.constant(2.0**-16)


def _winding_kernel(certify: bool):
    r"""The winding number's traversal, :func:`_packed_winding_kernel` (``certify``
    False) or :func:`_certified_winding_kernel` (True): one code, two kernels."""

    @wp.kernel
    def winding(
        nodes: wp.array(dtype=_WindingNode),
        centre: wp.array(dtype=wp.vec3d),
        corners: wp.array(dtype=wp.vec3d),
        parity: wp.array(dtype=wp.float64),
        query: wp.array(dtype=wp.vec3d),
        rows: wp.array(dtype=wp.int64),
        n: wp.int32,
        count: wp.array(dtype=wp.int32),
        out: wp.array(dtype=wp.float64),
        bound: wp.array(dtype=wp.float64),
    ):
        t = wp.tid()
        active = t < wp.min(n, count[0])
        q = rows[wp.min(t, n - 1)]
        x = query[q]
        x32 = _vec3f(x)
        xn = wp.length(x32)
        total = wp.float64(0.0)
        ### (the certificate's float32 sum of bounds, the terms' magnitudes and count)
        err = wp.float32(0.0)
        size = wp.float32(0.0)
        terms = wp.int32(0)
        node = wp.int32(0)
        if not active:
            node = wp.int32(-1)
        ### The cell of the near leaf the thread waits at (-1: none) and the node after it.
        cell = wp.int32(-1)
        after = wp.int32(-1)
        live = wp.int32(1)
        while live > 0:
            visits = wp.int32(0)
            while visits < _WARP_ROUND and cell < 0 and node >= 0:
                nd = nodes[node]
                r = wp.vec3f()
                if wp.static(certify):
                    r = nd.centre - x32
                else:
                    r = _vec3f(centre[node] - x)
                r2 = wp.dot(r, r)
                rho = wp.float32(0.0)
                dr = wp.float32(0.0)
                if wp.static(certify):
                    rho = wp.sqrt(r2)
                    pad = wp.float32(1.0) + wp.float32(_BOUND_PAD)
                    dr = wp.float32(_ROUND32) * (wp.float32(2.0) * xn + wp.float32(3.0) * rho) * pad
                    ### (not ``>``: a NaN offset stops the query too)
                    if not (wp.abs(r2 - nd.far2) > ((wp.float32(2.0) * rho + dr) * dr + wp.float32(8.0) * wp.float32(_ROUND32) * r2) * pad):
                        err = wp.float32(wp.inf)
                        node = wp.int32(-1)
                if node >= 0 and r2 > nd.far2:
                    inv2 = wp.float32(1.0) / r2
                    s = nd.spread
                    near = wp.dot(nd.dipole, r) + s[0, 0] + s[1, 1] + s[2, 2]
                    term = (near - wp.float32(3.0) * wp.dot(r, wp.mul(s, r)) * inv2) * inv2 * wp.sqrt(inv2)
                    total += wp.float64(term)
                    if wp.static(certify):
                        if not (rho - dr > wp.float32(0.5) * rho):
                            err = wp.float32(wp.inf)
                        m = wp.length(nd.dipole)
                        tr = wp.abs(s[0, 0]) + wp.abs(s[1, 1]) + wp.abs(s[2, 2])
                        frob = wp.sqrt(wp.ddot(s, s))
                        im = wp.float32(1.0) / (rho - dr)
                        im3 = im * im * im
                        grad = wp.float32(4.0) * m + (wp.float32(3.0) * tr + wp.float32(21.0) * frob) * im
                        err += (grad * dr + wp.float32(64.0) * wp.float32(_ROUND32) * (m * (rho + dr) + tr + wp.float32(3.0) * frob)) * im3
                        size += wp.abs(term)
                        terms += wp.int32(1)
                    node = nd.escape
                elif node >= 0:
                    if nd.cell >= wp.int32(0):
                        cell = nd.cell
                        after = nd.escape
                    else:
                        node = node + wp.int32(1)
                visits += 1
            waiting = wp.int32(0)
            if cell >= 0:
                waiting = wp.int32(1)
            ### The vote changes no sum (no thread waits when it is 0): it gathers the warp
            ### here, so that the waiting threads take their solid angles together.
            if _warp_count(waiting) > 0:
                if cell >= 0:
                    i = wp.int64(cell) * wp.int64(3)
                    angle = parity[cell] * _solid_angle(x, corners[i], corners[i + wp.int64(1)], corners[i + wp.int64(2)])
                    total += angle
                    if wp.static(certify):
                        size += wp.float32(wp.abs(angle))
                        terms += wp.int32(1)
                    node = after
                    cell = wp.int32(-1)
            walking = wp.int32(0)
            if node >= 0:
                walking = wp.int32(1)
            live = _warp_count(walking)
        if active:
            out[q] = total
            if wp.static(certify):
                ### (the float32 sums' rounding: at most K u of each, while K u < 1 / 4)
                k = wp.float64(terms) * wp.float64(_ROUND32)
                grow = wp.float64(1.0) + wp.float64(2.0) * k
                b = wp.float64(err) * grow * (wp.float64(1.0) + wp.float64(_BOUND_PAD)) + wp.float64(2.0) * wp.float64(terms) * wp.float64(_ROUND64) * (wp.float64(size) + wp.float64(err)) * grow
                if not (k < wp.float64(0.25)):
                    b = wp.float64(wp.inf)
                bound[q] = b

    return winding


_packed_winding_kernel = _winding_kernel(False)
_packed_winding_kernel.__doc__ = """The sum of the signed solid angles of the cells seen from each query: a
    stackless depth-first traversal of the BVH (:func:`_preorder_cell_tree`, an inner
    node's left child is the next node; its nodes packed) that takes a node's expansion
    (in float32, from the float64 offset of its centre ``centre``) where the query is
    farther than ``far2`` (squared) from it, and the exact solid angle (float64, the
    canonical vertices ``corners`` times the cell's ``parity``) at the near leaves.
    Only the first ``count[0]`` of the ``n`` rows are taken (the others' ``out`` stays).
    ``bound`` is not read.

    The ``n`` queries ``rows`` run on whole warps (the launch is padded to a multiple
    of 32 threads, the spare ones idle). A thread walks its own nodes in rounds of at
    most ``_WARP_ROUND`` visits and stops a round early at a near leaf; after each
    round the threads of a warp that wait at a leaf take their solid angles together.
    A solid angle is some 130 float64 operations, which would otherwise run for one
    thread of the warp at a time while the other 31 wait. A thread reads its warp only
    to learn when to go on: it meets its own nodes and adds their terms to its own sum
    in depth-first order, the leaf's before any later node's, so each query's sum is
    the same bit for bit whichever queries share its warp, and in a launch of its
    own."""

_certified_winding_kernel = _winding_kernel(True)
_certified_winding_kernel.__doc__ = """:func:`_packed_winding_kernel` with each far node's offset in float32,
    from the record's float32 centre and the query rounded once (no float64 work per
    far node), and at each query a bound on its sum's distance from
    :func:`_packed_winding_kernel`'s (``bound``; infinite where it gives none):

    - the offsets differ by at most ``dr = u (2 |x| + 3 |r|)`` (``u`` float32's unit
      roundoff; ``|c| <= |x| + |r|``), so the squared distances by at most ``(2 |r| +
      dr) dr`` plus their dot products' rounding, ``3 u |r|^2`` each, padded to ``8 u
      |r|^2`` for both. Where a node's lies
      within that of ``far2``, the two traversals can open different nodes: the query
      stops there, with no bound (and where a far node's ``|r| - dr`` is below half of
      ``|r|``, it has none either);
    - otherwise they open the same nodes and add the same terms in the same order. A
      far node's expansion moves by at most its gradient's bound over the offsets,
      ``(4 |m| + (3 s + 21 |N|) / |r|) / |r|^3`` times ``dr``, plus both float32
      evaluations' rounding (each within ``22 u`` of the term's magnitude ``(|m| |r| +
      s + 3 |N|) / |r|^3``: at most ``13 u`` in the numerator, ``9 u`` in ``|r|^-3``),
      padded to ``64 u`` of it for both (``|r|`` at least ``|r| - dr``, ``s`` the sum
      of the ``|N_ii|``, which ``near`` adds one by one and which bounds ``|tr N|``,
      ``|N|`` the spread's Frobenius norm); the near leaves' solid angles are the same.
      The bound sums these, with the float32 sum's rounding, and adds both float64
      sums' rounding, ``2 K u_64`` of the terms' magnitudes (``K`` terms).

    ``dr``, the squared distances' margin and the bound carry the relative pad
    ``_BOUND_PAD`` over their second-order terms and their own float32 rounding."""


def _packed_winding_sum(query: torch.Tensor, simplex: torch.Tensor, parity: torch.Tensor, area: torch.Tensor, tree, rows=None, sigma=None):
    r"""The generalized winding number times ``4 pi`` of the oriented triangles
    ``simplex`` ``(F, 3, 3)`` (canonical, orientation ``parity`` ``(F,)``, area vectors
    ``area`` ``(F, 3)``) at each query ``(Q, 3)``, all float64. It follows Barill,
    Dickson, Schmidt, Levin and Jacobson (2018) on the BVH ``tree`` from
    :func:`_preorder_cell_tree`, whose leaves hold the rows of ``simplex``. Every node
    carries the area-weighted centre ``p`` of its cells, their dipole moment ``m =
    sum a_f n_f`` and its spread ``N = sum a_f n_f (c_f - p)^T`` (one bottom-up pass
    over the levels), and its radius, the distance from ``p`` to its farthest vertex
    (:func:`_node_radii`). A node farther than ``WINDING_NUMBER_BETA`` radii takes the
    expansion of the solid angle about ``p`` to first order, ``m . r /
    |r|^3 + tr(N) / |r|^3 - 3 r . N r / |r|^5`` with ``r = p - x``; the near leaves
    take the exact solid angle. The moments come first, then one record per node, then
    one traversal with the queries in Morton order. The lengths are first divided by
    the power of two nearest above the cells' extent. That is exact, so the sum is the
    same at every power-of-two scale, and the float32 moments (the spread grows as a
    length cubed, its product with ``r`` as the fifth power) neither overflow nor
    underflow at any scale.

    With ``sigma`` (the sign of the enclosed volume, :func:`_winding_sign`), each sum is
    this one only where its sign against ``2 pi sigma`` needs it: a first traversal
    takes the far nodes' offsets in float32, whose sum is certified to lie within its
    bound of this one (:func:`_certified_winding_kernel`). Where that bound keeps
    ``sigma / 2 - w`` on one side of 0, with the rounding of ``w = sum / (4 pi)`` and of
    the difference, the first sum stands, and its sign is this one's; the other
    queries take a second traversal, which gives this sum, on threads of their own. So
    the sign at each query is this sum's bit for bit, without the float64 offsets at
    most far nodes."""
    return _winding_traverse(query, _winding_tree(simplex, parity, area, tree), rows, sigma)


def _winding_tree(simplex: torch.Tensor, parity: torch.Tensor, area: torch.Tensor, tree):
    r"""The boundary side of :func:`_packed_winding_sum` (its arguments as there): the
    power of two ``unit`` nearest above the cells' extent, the node records
    (:class:`_WindingNode`, a byte buffer), the float64 centres and the scaled cells'
    corners and parities, which every traversal of queries reads
    (:func:`_winding_traverse`)."""
    unit = torch.ldexp(torch.ones_like(simplex[0, 0, 0]), torch.frexp(simplex.abs().amax()).exponent)
    simplex, area = simplex / unit, area / unit.square()
    left, _, escape, _, leaf_cell, _, _ = tree
    centre, far2, dipole, spread, corners, par = _winding_moments(simplex, parity, area, tree)
    device, stream = FunctionSpec.warp_launch_context(simplex)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        size = wp.types.type_size_in_bytes(_WindingNode)
        buffer = torch.zeros(left.shape[0] * size, dtype=torch.uint8, device=simplex.device)  # (padding, as _child_records)
        nodes = wp.array(ptr=buffer.data_ptr(), dtype=_WindingNode, shape=(left.shape[0],), device=device)
        wp.launch(
            _pack_winding_kernel,
            dim=left.shape[0],
            inputs=[
                wp.from_torch(centre, dtype=wp.vec3d),
                wp.from_torch(far2, dtype=wp.float32),
                wp.from_torch(dipole, dtype=wp.vec3f),
                wp.from_torch(spread, dtype=wp.mat33f),
                wp.from_torch(escape, dtype=wp.int64),
                wp.from_torch(leaf_cell, dtype=wp.int64),
                nodes,
            ],
            device=device,
            stream=stream,
        )
    return unit, buffer, centre, corners, par


def _winding_traverse(query: torch.Tensor, built, rows=None, sigma=None):
    r""":func:`_packed_winding_sum` at the queries ``(Q, 3)`` on its boundary side
    ``built`` (:func:`_winding_tree`): the traversals alone."""
    unit, buffer, centre, corners, par = built
    query = query / unit
    out = torch.empty(query.shape[0], dtype=torch.float64, device=query.device)
    bound = torch.empty(query.shape[0] if sigma is not None else 1, dtype=torch.float64, device=query.device)
    device, stream = FunctionSpec.warp_launch_context(query)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        nodes = wp.array(ptr=buffer.data_ptr(), dtype=_WindingNode, shape=(centre.shape[0],), device=device)
        fixed = [
            nodes,
            wp.from_torch(centre, dtype=wp.vec3d),
            wp.from_torch(corners, dtype=wp.vec3d),
            wp.from_torch(par, dtype=wp.float64),
        ]
        rows = _query_order(query) if rows is None else rows

        def traverse(kernel, rows, count):
            wp.launch(
                kernel,
                dim=-(-query.shape[0] // 32) * 32,
                inputs=[
                    *fixed,
                    wp.from_torch(query.contiguous(), dtype=wp.vec3d),
                    wp.from_torch(rows, dtype=wp.int64),
                    query.shape[0],
                    wp.from_torch(count, dtype=wp.int32),
                    wp.from_torch(out, dtype=wp.float64),
                    wp.from_torch(bound, dtype=wp.float64),
                ],
                device=device,
                stream=stream,
            )

        every = torch.full((1,), query.shape[0], dtype=torch.int32, device=query.device)
        if sigma is None:
            traverse(_packed_winding_kernel, rows, every)
            return out
        traverse(_certified_winding_kernel, rows, every)
        ### (``not >``: a NaN sum or an infinite bound takes the second traversal)
        w = out / (4 * torch.pi)
        u64 = torch.finfo(torch.float64).eps / 2
        tol = bound / (4 * torch.pi) * (1 + u64) + 4 * u64 * (0.5 * abs(sigma) + w.abs())
        again = ~((0.5 * sigma - w).abs() > tol)[rows]
        ### (those queries first, in the threads' order, so that they fill whole warps,
        ### and their count on the device: the host does not wait for it)
        traverse(_packed_winding_kernel, rows[torch.argsort((~again).to(torch.uint8), stable=True)], again.sum(dtype=torch.int32)[None])
    return out


def _tree_winding_traverse(query, built, sigma, rows):
    r""":func:`_tree_winding_sign` on the far field ``built`` (:func:`_winding_tree`)."""
    return _winding_sign(sigma, _winding_traverse(query, built, rows, sigma) / (4 * torch.pi))


def _tree_winding_sign(query, s_rep, p_rep, area, sigma, rows, built=None):
    r""":func:`_winding_sign` at the queries ``(Q, 3)`` of the winding number of the
    distinct cells ``s_rep`` (orientations ``p_rep``, area vectors ``area``) by
    :func:`_packed_winding_sum` on their own tree (threads in the order ``rows``), or on
    ``built``, the search's tree with its leaf order and its cells in leaf order, where
    that tree holds them alone."""
    tree, leaf_order, s_leaf = _preorder_cell_tree(s_rep, boxes=False) if built is None else built
    return _winding_sign(sigma, _packed_winding_sum(query, s_leaf, p_rep[leaf_order], area[leaf_order], tree, rows, sigma) / (4 * torch.pi))


@wp.kernel
def _segment_winding_kernel(
    ends: wp.array(dtype=wp.vec2d),
    parity: wp.array(dtype=wp.float64),
    query: wp.array(dtype=wp.vec2d),
    out: wp.array(dtype=wp.float64),
):
    """The sum of the signed angles the segments (``ends`` two by two, times their
    ``parity``) subtend at each query, in the cells' order."""
    tid = wp.tid()
    x = query[tid]
    total = wp.float64(0.0)
    for c in range(parity.shape[0]):
        p = ends[2 * c] - x
        q = ends[2 * c + 1] - x
        total -= parity[c] * wp.atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1])
    out[tid] = total


def _segment_winding_numbers(query: torch.Tensor, simplex: torch.Tensor, parity: torch.Tensor):
    r"""The winding number of the oriented segments ``simplex`` ``(F, 2, 2)``
    (canonical, orientation ``parity`` ``(F,)``) at each query ``(Q, 2)``, float64:
    the sum of the signed angles they subtend, over ``2 pi``, positive for a query on
    the side opposite to the normals; a brute force over the segments, one Warp
    thread per query."""
    out = torch.empty(query.shape[0], dtype=torch.float64, device=query.device)
    device, stream = FunctionSpec.warp_launch_context(query)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _segment_winding_kernel,
            dim=query.shape[0],
            inputs=[
                wp.from_torch(simplex.reshape(-1, 2).contiguous(), dtype=wp.vec2d),
                wp.from_torch(parity.contiguous(), dtype=wp.float64),
                wp.from_torch(query.contiguous(), dtype=wp.vec2d),
                wp.from_torch(out, dtype=wp.float64),
            ],
            device=device,
            stream=stream,
        )
    return out / (2 * torch.pi)


def _winding_sign(sigma: torch.Tensor, w: torch.Tensor):
    r"""The sign of the distance at each query, float64: ``sign(sigma / 2 - w)``.
    ``w`` ``(Q,)`` is the generalized winding number of the oriented cells at the
    queries (Jacobson, Kavan and Sorkine-Hornung 2013; :func:`_packed_winding_sum` in
    three dimensions, :func:`_segment_winding_numbers` in two). ``sigma`` is the sign
    of the volume they enclose (:func:`_oriented_areas`), ``V = sum_f a_f n_f . (c_f -
    g) / d`` about their area-weighted centroid ``g`` (+1 at ``V = 0`` and at ``w =
    sigma / 2``). For a closed surface ``w`` is ``(sigma - 1) / 2`` on the side the
    normals point to and ``(sigma + 1) / 2`` on the other (0 and 1 for outward
    normals, -1 and 0 for normals into the region they bound). So ``sigma / 2 - w`` is
    +1/2 or -1/2, positive on the side the normals point to. Coincident cells of
    opposite orientation (a zero-thickness fold) cancel in ``w``, so both of its sides
    take the sign of the region around it."""
    return torch.where(0.5 * sigma - w >= 0, 1.0, -1.0).to(w)


def _oriented_areas(simplex: torch.Tensor, parity: torch.Tensor):
    r"""The oriented area vectors ``a_f n_f`` of the cells ``(F, d)`` and the sign
    ``sigma`` of the volume they enclose (:func:`_winding_sign`)."""
    e = simplex[:, 1:] - simplex[:, :1]
    if simplex.shape[-1] == 2:
        area = torch.stack([-e[:, 0, 1], e[:, 0, 0]], -1)
    else:
        area = 0.5 * torch.linalg.cross(e[:, 0], e[:, 1], dim=-1)
    area = parity[:, None] * area
    centroid, measure = simplex.mean(1), area.norm(dim=-1)
    g = (measure[:, None] * centroid).sum(0) / measure.sum().clamp_min(torch.finfo(measure.dtype).tiny)
    return area, torch.where((area * (centroid - g)).sum() >= 0, 1.0, -1.0)


def _centroid(simplex: torch.Tensor, flat=None) -> torch.Tensor:
    r"""The measure-weighted centroid ``(d,)`` of the cells ``simplex`` ``(F, d, d)``
    (float64; the zero-area ones ``flat`` weigh 0), a function of the set of cells,
    bitwise, whatever their order: each cell's measure and measure-weighted midpoint
    in float64, summed exactly in int64 fixed point (each column scaled so that ``F``
    times its greatest magnitude stays below ``2^62``, then truncated). The origin
    when every measure is 0."""
    if simplex.shape[-1] == 3:
        m = torch.linalg.cross(simplex[:, 1] - simplex[:, 0], simplex[:, 2] - simplex[:, 0], dim=-1).norm(dim=-1)
    else:
        m = (simplex[:, 1] - simplex[:, 0]).norm(dim=-1)
    if flat is not None:
        m = torch.where(flat, 0.0, m)
    vals = torch.cat([m[:, None], m[:, None] * simplex.mean(1)], 1)
    scale = vals.abs().amax(0) * vals.shape[0]
    e = torch.frexp(scale.clamp_min(torch.finfo(torch.float64).tiny)).exponent
    tot = torch.ldexp(torch.ldexp(vals, 62 - e).trunc().long().sum(0).double(), e - 62)
    return torch.where(tot[0] > 0, tot[1:] / tot[0], 0.0)


def _pair_count(start: torch.Tensor) -> int:
    r"""The number of two-element subsets of each query's pairs (``start[q]`` to
    ``start[q + 1]``), summed over the queries."""
    held = start[1:] - start[:-1]
    return int((held * (held - 1) // 2).sum())


def _certified_tied(start, li, tie, c, tau, fast: bool = False) -> torch.Tensor:
    r"""Per query, whether its tie rows (the pairs ``tie`` ``(P,)``; the pairs are
    sorted by their queries ``li``, a query's are ``start[q]`` to ``start[q + 1]``)
    hold two directions ``c`` ``(P, d)`` farther apart than the sum of their bounds
    ``tau`` ``(P,)`` (with zero bounds, two that differ): every two pairs of one
    query once, each with the later pairs of its query (:func:`_pair_count` in all),
    those of two tie rows kept. Chunked. ``fast`` on CUDA takes one Warp thread per query
    (:func:`_certified_tied_kernel`), bitwise this."""
    if fast and c.is_cuda:
        tied = torch.empty(start.shape[0] - 1, dtype=torch.bool, device=c.device)
        device, stream = FunctionSpec.warp_launch_context(c)
        with FunctionSpec.warp_stream_scope(stream):
            wp.init()
            wp.launch(
                _certified_tied_kernel,
                dim=tied.shape[0],
                inputs=[
                    wp.from_torch(start, dtype=wp.int64),
                    wp.from_torch(tie, dtype=wp.bool),
                    wp.from_torch(c.contiguous(), dtype=wp.float64),
                    wp.from_torch(tau, dtype=wp.float64),
                    wp.from_torch(tied, dtype=wp.bool),
                ],
                device=device,
                stream=stream,
            )
        return tied
    n_pairs = _pair_count(start)
    tied = torch.zeros(start.shape[0] - 1, dtype=torch.bool, device=c.device)
    ### (a pair's partners are numbered from end - later on)
    later = start[li + 1] - 1 - torch.arange(li.shape[0], device=c.device)
    end = torch.cumsum(later, 0)
    for s in range(0, n_pairs, _SEARCH_PAIRS):
        number = torch.arange(s, min(s + _SEARCH_PAIRS, n_pairs), device=c.device)
        i = torch.searchsorted(end, number, right=True)
        j = i + 1 + number - (end[i] - later[i])
        apart = tie[i] & tie[j] & ((c[i] - c[j]).norm(dim=-1) > tau[i] + tau[j])
        tied |= torch.zeros_like(tied, dtype=torch.int32).index_add_(0, li[i], apart.int()) > 0
    return tied


### (no FMA contraction, and the norm's sum in the order of torch's CUDA reduction over
### the last axis, ((x0^2 + x2^2) + x1^2) for three and x0^2 + x1^2 for two, so the
### distances round as :func:`_certified_tied`'s torch code's on CUDA)
@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def _certified_tied_kernel(
    start: wp.array(dtype=wp.int64),
    tie: wp.array(dtype=wp.bool),
    c: wp.array2d(dtype=wp.float64),
    tau: wp.array(dtype=wp.float64),
    tied: wp.array(dtype=wp.bool),
):
    """:func:`_certified_tied` of the query ``tid``: each two of its tie rows in turn,
    until two are farther apart than the sum of their bounds."""
    tid = wp.tid()
    stop = start[tid + 1]
    found = bool(False)
    i = start[tid]
    while i < stop:
        if tie[i]:
            j = i + wp.int64(1)
            while j < stop:
                if tie[j]:
                    d0 = c[i, 0] - c[j, 0]
                    d1 = c[i, 1] - c[j, 1]
                    s2 = d0 * d0
                    if c.shape[1] == 3:
                        d2 = c[i, 2] - c[j, 2]
                        s2 = (s2 + d2 * d2) + d1 * d1
                    else:
                        s2 = s2 + d1 * d1
                    if wp.sqrt(s2) > tau[i] + tau[j]:
                        found = True
                        j = stop
                j += wp.int64(1)
            if found:
                i = stop
        i += wp.int64(1)
    tied[tid] = found


@wp.kernel
def _closest_pair_kernel(
    start: wp.array(dtype=wp.int64),
    dist: wp.array(dtype=wp.float64),
    err: wp.array(dtype=wp.float64),
    pk: wp.array(dtype=wp.int64),
    cells: wp.array2d(dtype=wp.int64),
    points: wp.array2d(dtype=wp.float64),
    parity: wp.array(dtype=wp.float64),
    first: wp.array(dtype=wp.int64),
    d_min: wp.array(dtype=wp.float64),
    upper: wp.array(dtype=wp.float64),
):
    """:func:`_closest_pair` of the query ``tid``, whose pairs are ``start[tid]`` to
    ``start[tid + 1]``: comparisons only, and the sum ``dist + err``. A pair's key is
    read where two distances are equal: its cell's canonical vertices' coordinates
    (``points[cells[pk]]``, vertex by vertex), then its ``parity``."""
    tid = wp.tid()
    none = wp.int64(dist.shape[0])
    best = none
    least = wp.float64(wp.inf)
    bound = wp.float64(wp.inf)
    n_key = cells.shape[1] * points.shape[1]
    p = start[tid]
    while p < start[tid + 1]:
        d = dist[p]
        bound = wp.min(bound, d + err[p])
        if d < least or (d == least and best == none):
            least = d
            best = p
        elif d == least:
            ### (the first column that differs decides; equal keys keep the first pair)
            a = pk[p]
            b = pk[best]
            k = int(0)
            while k <= n_key:
                x = parity[a]
                y = parity[b]
                if k < n_key:
                    x = points[cells[a, k // points.shape[1]], k % points.shape[1]]
                    y = points[cells[b, k // points.shape[1]], k % points.shape[1]]
                if x < y:
                    best = p
                    k = n_key
                elif x > y:
                    k = n_key
                k += 1
        p += wp.int64(1)
    first[tid] = best
    d_min[tid] = least
    upper[tid] = bound


def _closest_pair(start, pk, dist, err, points, cells, parity):
    r"""Per query: the pair of its closest point (an index into the pairs, cells
    ``pk`` with distances ``dist`` and error bounds ``err``; the query's are
    ``start[q]`` to ``start[q + 1]``), the least distance, and the least upper bound
    ``dist + err``. Cells at exactly the least distance (cells sharing the closest
    point compute it bitwise) are ordered by their positions, the lexicographic order
    of their canonical vertices as given (``points[cells[pk]]``) and then their
    ``parity``, not by their indices, so the closest cell, its bound and its weights
    do not depend on the cells' order; identical keys are the same cell, so the least
    pair among them is the cell. One Warp thread per query."""
    nq = start.shape[0] - 1
    first = torch.empty(nq, dtype=torch.int64, device=dist.device)
    d_min, upper = dist.new_empty(nq), dist.new_empty(nq)
    device, stream = FunctionSpec.warp_launch_context(dist)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _closest_pair_kernel,
            dim=nq,
            inputs=[
                wp.from_torch(start, dtype=wp.int64),
                wp.from_torch(dist, dtype=wp.float64),
                wp.from_torch(err, dtype=wp.float64),
                wp.from_torch(pk, dtype=wp.int64),
                wp.from_torch(cells, dtype=wp.int64),
                wp.from_torch(points.detach().double().contiguous(), dtype=wp.float64),
                wp.from_torch(parity.double(), dtype=wp.float64),
                wp.from_torch(first, dtype=wp.int64),
                wp.from_torch(d_min, dtype=wp.float64),
                wp.from_torch(upper, dtype=wp.float64),
            ],
            device=device,
            stream=stream,
        )
    return first, d_min, upper


@wp.func
def _lower_bound(keys: wp.array(dtype=wp.int64), x: wp.int64) -> wp.int64:
    """The first index of the sorted ``keys`` whose key is not below ``x``."""
    lo = wp.int64(0)
    hi = wp.int64(keys.shape[0])
    while lo < hi:
        mid = (lo + hi) // wp.int64(2)
        if keys[mid] < x:
            lo = mid + wp.int64(1)
        else:
            hi = mid
    return lo


@wp.func
def _upper_bound(keys: wp.array(dtype=wp.int64), x: wp.int64) -> wp.int64:
    """The first index of the sorted ``keys`` whose key is above ``x``."""
    lo = wp.int64(0)
    hi = wp.int64(keys.shape[0])
    while lo < hi:
        mid = (lo + hi) // wp.int64(2)
        if keys[mid] <= x:
            lo = mid + wp.int64(1)
        else:
            hi = mid
    return lo


@wp.kernel
def _pair_feature_kernel(
    w: wp.array2d(dtype=wp.float64),
    pk: wp.array(dtype=wp.int64),
    cells: wp.array2d(dtype=wp.int64),
    valence: wp.array(dtype=wp.int64),
    edge_keys: wp.array(dtype=wp.int64),
    n_vertices: wp.int64,
    key: wp.array(dtype=wp.int64),
    n_nonzero: wp.array(dtype=wp.int64),
    count: wp.array(dtype=wp.int64),
):
    """The feature of pair ``tid``'s closest point, as :func:`_feature_reached`'s: its
    count of nonzero weights ``w``; the vertex of the largest weight (the first, NaN
    first) where one is nonzero, the edge key of the two corners whose weights are
    nonzero (triangles), else -1; and the cells sharing it (``valence`` of the vertex,
    the run of the edge's key in the sorted ``edge_keys``, or of the next key)."""
    tid = wp.tid()
    cell = pk[tid]
    n = wp.int64(0)
    best = int(0)
    most = w[tid, 0]
    for k in range(w.shape[1]):
        x = w[tid, k]
        if x > wp.float64(0.0):
            n += wp.int64(1)
        if k > 0 and (x > most or (wp.isnan(x) and not wp.isnan(most))):
            best = k
            most = x
    feature = wp.int64(-1)
    if n == wp.int64(1):
        feature = cells[cell, best]
    shared = valence[wp.max(feature, wp.int64(0))]
    if cells.shape[1] == 3 and n == wp.int64(2):
        ### (the corners of zero weight count as n_vertices, after every vertex)
        e0 = n_vertices
        e1 = n_vertices
        for k in range(3):
            if w[tid, k] > wp.float64(0.0):
                v = cells[cell, k]
                if v < e0:
                    e1 = e0
                    e0 = v
                elif v < e1:
                    e1 = v
        feature = n_vertices + e0 * n_vertices + e1
        at = wp.min(_lower_bound(edge_keys, feature), wp.int64(edge_keys.shape[0] - 1))
        found = edge_keys[at]
        shared = _upper_bound(edge_keys, found) - _lower_bound(edge_keys, found)
    key[tid] = feature
    n_nonzero[tid] = n
    count[tid] = shared


@wp.kernel
def _shared_feature_kernel(
    start: wp.array(dtype=wp.int64),
    li: wp.array(dtype=wp.int64),
    key: wp.array(dtype=wp.int64),
    count: wp.array(dtype=wp.int64),
    reached: wp.array(dtype=wp.bool),
):
    """Whether pair ``tid`` has no feature (its key negative) or every cell sharing it
    (``count``) is a pair of its query (``start[q]`` to ``start[q + 1]``)."""
    tid = wp.tid()
    n = wp.int64(0)
    if key[tid] >= wp.int64(0):
        p = start[li[tid]]
        while p < start[li[tid] + wp.int64(1)]:
            if key[p] == key[tid]:
                n += wp.int64(1)
            p += wp.int64(1)
    reached[tid] = key[tid] < wp.int64(0) or n == count[tid]


def _feature_tables(cells, flat, n_vertices):
    r"""The cells' side of :func:`_feature_reached` (its ``cells``, ``flat`` and
    ``n_vertices``): every vertex's valence and the sorted keys of every cell's edges."""
    vertices = cells
    if flat is not None:
        ### A zero-area cell's features are its distinct vertices and the edges between
        ### consecutive distinct ones, each counted once (n_vertices: none).
        consecutive = cells[:, 1:] != cells[:, :-1]
        vertices = torch.where(flat[:, None] & ~torch.cat([torch.ones_like(consecutive[:, :1]), consecutive], 1), n_vertices, cells)
    vertices = vertices.reshape(-1)
    valence = torch.zeros(n_vertices + 1, dtype=torch.int64, device=cells.device).index_add_(0, vertices, torch.ones_like(vertices))
    edge_keys = valence[:0]
    if cells.shape[1] == 3:
        v0, v1, v2 = cells.unbind(1)
        a, b = torch.stack([v0, v0, v1], 1), torch.stack([v1, v2, v2], 1)
        if flat is not None:
            edges = torch.stack([consecutive[:, 0], torch.zeros_like(flat), consecutive[:, 1]], 1)
            a, b = (torch.where(flat[:, None] & ~edges, n_vertices, x) for x in (a, b))
        ### An edge's valence is its run in the sorted keys of every cell's edges
        ### (an edge of no cell takes the run of the next key, or of the last).
        edge_keys = (n_vertices + torch.minimum(a, b) * n_vertices + torch.maximum(a, b)).reshape(-1).sort().values
    return valence, edge_keys


def _feature_reached(start, li, pk, w, cells, flat, n_vertices, tables=None):
    r"""Per pair, whether every cell sharing the feature of its closest point (a vertex
    or an edge by the weights ``w``; a cell's interior is reached) is among the
    query's pairs ``li``, ``pk`` (the query's are ``start[q]`` to ``start[q + 1]``): a
    vertex or an edge point is a local minimum of the distance on the surface only
    where every cell sharing that feature reaches the same point. The zero-area cells
    ``flat`` (or ``None``) count their distinct vertices and the edges between
    consecutive distinct ones once. Also each pair's count of nonzero weights. The
    cells' vertex valences and sorted edge keys come from torch; each pair's feature
    (:func:`_pair_feature_kernel`) and its query's share of it
    (:func:`_shared_feature_kernel`) from Warp. ``tables`` is :func:`_feature_tables`
    of the cells, made once for any number of calls (``None``: made here)."""
    valence, edge_keys = _feature_tables(cells, flat, n_vertices) if tables is None else tables
    key, n_nonzero, count = (torch.empty_like(pk) for _ in range(3))
    reached = torch.empty(pk.shape, dtype=torch.bool, device=pk.device)
    device, stream = FunctionSpec.warp_launch_context(key)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _pair_feature_kernel,
            dim=key.shape[0],
            inputs=[
                wp.from_torch(w.contiguous(), dtype=wp.float64),
                *(wp.from_torch(t, dtype=wp.int64) for t in (pk, cells, valence, edge_keys)),
                wp.int64(n_vertices),
                *(wp.from_torch(t, dtype=wp.int64) for t in (key, n_nonzero, count)),
            ],
            device=device,
            stream=stream,
        )
        wp.launch(
            _shared_feature_kernel,
            dim=key.shape[0],
            inputs=[
                *(wp.from_torch(t, dtype=wp.int64) for t in (start, li, key, count)),
                wp.from_torch(reached, dtype=wp.bool),
            ],
            device=device,
            stream=stream,
        )
    return reached, n_nonzero


def _normal_bound(simplex, eta):
    r"""Per cell of ``simplex`` ``(F, k, d)`` (float64) whose vertices are each within
    ``eta`` ``(F,)`` of the exact ones (their storage rounding): ``s_n``, a bound on
    the sine of the angle between its float64 unit normal and the exact one (``inf``
    where none holds), and Ericson's ``kappa`` (:func:`_thin_bounds`; ``None`` for
    segments). :func:`_tie_uncertainty` takes them per pair."""
    ### |dX| <= 4 eta L + 4 eta^2 against the certified |X| - |E| (Shewchuk), with the
    ### float64 normal's own bound (delta) and its normalization.
    u64 = torch.finfo(torch.float64).eps / 2
    kappa = None
    if simplex.shape[-1] == 3:
        delta, kappa, longest = _thin_bounds(simplex)
        size = torch.linalg.cross(simplex[:, 1] - simplex[:, 0], simplex[:, 2] - simplex[:, 0], dim=-1).norm(dim=-1)
        s_n = (4 * eta * longest + 4 * eta * eta) / (size * (1 - delta)) + delta + 4 * u64
    else:
        length = (simplex[:, 1] - simplex[:, 0]).norm(dim=-1)
        s_n = 2 * eta / (length - 2 * eta) + 4 * u64
    return torch.where(s_n >= 0, s_n, torch.inf), kappa


def _tie_uncertainty(s_n, kappa, st, q, e_t, d_t, wall, on_cell):
    r"""The certified uncertainty ``tau`` of each row's direction as a tie row (every
    pair: the caller keeps the tie rows; cells ``st`` with their normals' bounds
    ``s_n`` and Ericson's ``kappa`` or ``None`` (:func:`_normal_bound`), queries
    ``q``, bands ``e_t``, distances ``d_t``): ``sqrt(2) s`` (2 where ``s >= 1``),
    ``s`` a bound on the sine of the angle between the computed direction and the
    exact one of the inputs as given; 0 on the surface (``wall``), where normals that
    differ tie. ``on_cell`` rows take the cell's normal with Ericson's misplacement,
    the others the direction from the point. The fast search's triangles take it in
    :func:`_pair_direction_kernel`."""
    ### Off the surface, a tie is two certified-distinct directions, |c_i - c_j| >
    ### tau_i + tau_j; tau = sqrt(2) s is the chord of a sine error s < 1. A cell's
    ### normal: within s_n. A direction from a point: the point within the band E_k
    ### (and Ericson's misplacement on a face), over D_k.
    u64 = torch.finfo(torch.float64).eps / 2
    if kappa is not None:
        mis = kappa * (q[:, None] - st).square().sum(-1).amax(-1)
    else:
        mis = torch.zeros_like(d_t)
    s_p = torch.where(d_t > 0, (e_t + 4 * u64 * d_t) / d_t, torch.inf)
    s_c = s_n + torch.where(d_t > 0, (mis + e_t) / d_t, torch.inf)
    s = torch.where(wall, s_n, torch.where(on_cell, s_c, s_p))
    ### On the surface the bound is 0 (normals that differ tie). The least-norm point of
    ### their hull lies within tau_k + max_j tau_j of each member k, the group's
    ### certified uncertainty, so it needs no certificate. It is also the certified
    ### case's own value, so u does not depend on the queries' precision.
    return torch.where(wall, 0.0, torch.where(s < 1, 2.0**0.5 * s, 2.0))


### The fast search's pairs (triangles on CUDA): each operation of resolve's torch code
### on one pair, in its order, without FMA contraction. A sum over the vertex axis is
### ((x0 + x1) + x2) + 0, over the last axis of three ((x0 + x2) + x1) + 0, and a norm
### the root of ((x0^2 + x2^2) + x1^2), as torch's CUDA reductions evaluate them.
@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def _pair_distance_kernel(
    x: wp.array2d(dtype=wp.float64),
    li: wp.array(dtype=wp.int64),
    qi: wp.array(dtype=wp.int64),
    simplex: wp.array3d(dtype=wp.float64),
    pk: wp.array(dtype=wp.int64),
    w: wp.array2d(dtype=wp.float64),
    given_q: wp.array(dtype=wp.float64),
    given_reach: wp.array(dtype=wp.float64),
    q_norm: wp.array(dtype=wp.float64),
    reach: wp.array(dtype=wp.float64),
    u_in: wp.float64,
    share: wp.float64,
    diff: wp.array2d(dtype=wp.float64),
    dist: wp.array(dtype=wp.float64),
    err: wp.array(dtype=wp.float64),
):
    """Pair ``tid``'s difference from its closest point (weights ``w`` on its cell
    ``simplex[pk]``) to its query ``x[li]``, its length, and its band ``u_in (|x| +
    R_k) + share (|x'| + R'_k)`` (query ``qi`` for the bounds), as resolve's torch code."""
    tid = wp.tid()
    q = li[tid]
    k = pk[tid]
    zero = wp.float64(0.0)
    d = wp.vec3d()
    for c in range(3):
        foot = ((w[tid, 0] * simplex[k, 0, c] + w[tid, 1] * simplex[k, 1, c]) + w[tid, 2] * simplex[k, 2, c]) + zero
        d[c] = x[q, c] - foot
        diff[tid, c] = d[c]
    dist[tid] = wp.sqrt((d[0] * d[0] + d[2] * d[2]) + d[1] * d[1])
    r = qi[tid]
    err[tid] = u_in * (given_q[r] + given_reach[k]) + share * (q_norm[r] + reach[k])


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def _pair_direction_kernel(
    x: wp.array2d(dtype=wp.float64),
    li: wp.array(dtype=wp.int64),
    simplex: wp.array3d(dtype=wp.float64),
    pk: wp.array(dtype=wp.int64),
    diff: wp.array2d(dtype=wp.float64),
    dist: wp.array(dtype=wp.float64),
    err: wp.array(dtype=wp.float64),
    upper: wp.array(dtype=wp.float64),
    on_wall: wp.array(dtype=wp.bool),
    has_n: wp.array(dtype=wp.bool),
    reached: wp.array(dtype=wp.bool),
    n_nonzero: wp.array(dtype=wp.int64),
    unit_n: wp.array2d(dtype=wp.float64),
    wall_n: wp.array2d(dtype=wp.float64),
    s_n: wp.array(dtype=wp.float64),
    kappa: wp.array(dtype=wp.float64),
    tie: wp.array(dtype=wp.bool),
    tc: wp.array2d(dtype=wp.float64),
    tau: wp.array(dtype=wp.float64),
):
    """Pair ``tid``'s tie flag, direction and certified bound, as resolve's torch code and
    :func:`_tie_uncertainty`."""
    tid = wp.tid()
    q = li[tid]
    k = pk[tid]
    zero = wp.float64(0.0)
    d_t = dist[tid]
    e_t = err[tid]
    wall = on_wall[q]
    local = reached[tid]
    if wall:
        local = has_n[k]
    tie[tid] = d_t - e_t <= upper[q] and local
    on_cell = n_nonzero[tid] == wp.int64(3)
    plane = ((diff[tid, 0] * unit_n[k, 0] + diff[tid, 2] * unit_n[k, 2]) + diff[tid, 1] * unit_n[k, 1]) + zero
    length = d_t
    if d_t < _FLOAT64_TINY:
        length = _FLOAT64_TINY
    for c in range(3):
        v = diff[tid, c] / length
        if on_cell:
            v = unit_n[k, c]
            if not (plane >= zero):
                v = -v
        if wall:
            v = wall_n[k, c]
        tc[tid, c] = v
    ### the misplacement on the cell, kappa max_v |x - v|^2 (NaN first)
    most = zero
    for vertex in range(3):
        a0 = x[q, 0] - simplex[k, vertex, 0]
        a1 = x[q, 1] - simplex[k, vertex, 1]
        a2 = x[q, 2] - simplex[k, vertex, 2]
        l2 = ((a0 * a0 + a2 * a2) + a1 * a1) + zero
        if vertex == 0 or l2 > most or (wp.isnan(l2) and not wp.isnan(most)):
            most = l2
    mis = kappa[k] * most
    inf = wp.float64(wp.inf)
    s_p = inf
    s_c = inf
    if d_t > zero:
        s_p = (e_t + _FOUR_U64 * d_t) / d_t
        s_c = (mis + e_t) / d_t
    s_c = s_n[k] + s_c
    bound = s_p
    if on_cell:
        bound = s_c
    if wall:
        bound = s_n[k]
    out = wp.float64(2.0)
    if bound < wp.float64(1.0):
        out = _SQRT2 * bound
    if wall:
        out = zero
    tau[tid] = out


def _pair_distances(x, li, qi, simplex, pk, w, band_terms):
    r"""Per pair (cells ``simplex[pk]`` with closest weights ``w``, queries ``x[li]``,
    bounds of the queries ``qi``): the difference from its closest point to its query,
    its length and its band (``band_terms``: ``|x|``, ``R``, ``|x'|``, ``R'``, ``u_in``
    and ``share``), by :func:`_pair_distance_kernel`."""
    given_q, given_reach, q_norm, reach, u_in, share = band_terms
    diff = w.new_empty(w.shape[0], x.shape[1])
    dist, err = w.new_empty(w.shape[0]), w.new_empty(w.shape[0])
    device, stream = FunctionSpec.warp_launch_context(w)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _pair_distance_kernel,
            dim=w.shape[0],
            inputs=[
                wp.from_torch(x, dtype=wp.float64),
                *(wp.from_torch(t, dtype=wp.int64) for t in (li, qi)),
                wp.from_torch(simplex, dtype=wp.float64),
                wp.from_torch(pk, dtype=wp.int64),
                wp.from_torch(w, dtype=wp.float64),
                *(wp.from_torch(t, dtype=wp.float64) for t in (given_q, given_reach, q_norm, reach)),
                wp.float64(u_in),
                wp.float64(share),
                *(wp.from_torch(t, dtype=wp.float64) for t in (diff, dist, err)),
            ],
            device=device,
            stream=stream,
        )
    return diff, dist, err


def _pair_directions(x, li, simplex, pk, diff, dist, err, upper, on_wall, has_n, reached, n_nonzero, unit_n, wall_n, s_n, kappa):
    r"""Per pair: whether it is a tie row, its direction and its certified bound (as
    resolve's torch code and :func:`_tie_uncertainty`), by :func:`_pair_direction_kernel`."""
    tie = torch.empty(dist.shape, dtype=torch.bool, device=dist.device)
    tc, tau = torch.empty_like(diff), torch.empty_like(dist)
    device, stream = FunctionSpec.warp_launch_context(dist)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        wp.launch(
            _pair_direction_kernel,
            dim=dist.shape[0],
            inputs=[
                wp.from_torch(x, dtype=wp.float64),
                wp.from_torch(li, dtype=wp.int64),
                wp.from_torch(simplex, dtype=wp.float64),
                wp.from_torch(pk, dtype=wp.int64),
                *(wp.from_torch(t, dtype=wp.float64) for t in (diff, dist, err, upper)),
                *(wp.from_torch(t, dtype=wp.bool) for t in (on_wall, has_n, reached)),
                wp.from_torch(n_nonzero, dtype=wp.int64),
                *(wp.from_torch(t, dtype=wp.float64) for t in (unit_n, wall_n, s_n, kappa)),
                wp.from_torch(tie, dtype=wp.bool),
                *(wp.from_torch(t, dtype=wp.float64) for t in (tc, tau)),
            ],
            device=device,
            stream=stream,
        )
    return tie, tc, tau


def _closest_candidates_impl(query_points, points, cells, parity, face_normals, fast: bool, piece=None):
    r"""The closest-feature search (no gradient); see :func:`_signed_geometry`.
    For every query it gives the cell of its closest point ``(Q,)``; whether several
    features tie for it ``(Q,)``; at a tie, the least-norm point of the hull of their
    directions ``(Q, d)``; the sign of the distance from the winding number of the
    cells (:func:`_winding_sign`) ``(Q,)``; whether the query is on the surface
    (below) ``(Q,)``; and the barycentric weights of its closest point on its cell
    (:func:`_closest_weights`, float64) ``(Q, d)``; and the tie rows of the tied
    queries, each tied feature's cell and the weights of its closest point there, as
    rows of their query ``(T,)``, cell ``(T,)`` and weights ``(T, d)`` (float64, in the
    order of (query, cell)). ``cells`` come in canonical order
    with their orientations ``parity`` (:func:`_canonical_cells`), the normals in
    float64.

    The search runs in the boundary's centred frame: every float64 coordinate less
    ``c``, the measure-weighted centroid of its distinct cells (:func:`_centroid`),
    rounded to the queries' precision (so float32 inputs centre exactly). Its
    arithmetic then scales with the boundary's size, not with its distance from the
    origin. The exact predicates (:func:`_zero_area`) and the normals stay on the
    coordinates as given.

    Every candidate distance is computed in float64 on the canonical cell. The error
    bound of the distance to cell ``k`` is ``E_k = u (|x| + R_k) + C u_64 (|x'| +
    R'_k)``, with ``R_k = max_{v in k} |v|`` and primes in the centred frame. Its first
    term is the rounding of the coordinates as they were given, ``u`` the unit
    roundoff of the queries' precision. So it is measured in the frame they were
    given in: a case posed far from the origin is rounded more coarsely, and a term
    measured about ``c`` would not bound it. Its second term is float64's arithmetic
    in the frame it runs in, ``C`` a worst case (``_BAND_UNITS``: 91 in three
    dimensions, 17 in two). It is 1.7e-7 of the bound for float32 queries, and
    matters only for float64 ones.

    Cell ``k`` ties when it may be the closest one, ``D_k - E_k <= min_j (D_j +
    E_j)``, and its closest point is a local minimum of the distance on the surface.
    On a vertex or an edge, that needs every cell sharing that feature to reach the
    same point; otherwise a neighbouring cell holds a closer point of the same patch,
    as beside the foot of the perpendicular on a cell next to the vertex. On the
    surface the second condition is dropped, since every cell within the bound holds
    the query. The query is on the surface when its closest cell's distance interval
    reaches 0, ``D_min - E_min <= 0``: its coordinates cannot tell it from a point of
    the surface. Cells at exactly the least distance are ordered by their positions,
    not by their indices (:func:`_closest_pair`).

    A tie's directions are the unit vectors from the surface to the query. On the
    surface they are the unit normals of the tied cells that have one; with none, the
    query keeps its closest cell's normal. On the surface the query is tied when two
    of these normals differ, certified distinct or not. Their least-norm point lies in
    their hull, so within ``tau_k + max_j tau_j`` of each member ``k`` (the group's
    certified uncertainty) where none is certified distinct. It is also a function of
    the set, where one of the normals would depend on the cells' order and the
    certificate on the queries' precision. Off the surface the query is tied when two
    of its directions are certified distinct: farther apart than the sum of their
    bounds ``tau`` (:func:`_tie_uncertainty`). The least-norm point is then taken over
    all of the tie's directions. On the surface it is odd in them (half its value at
    the normals less its value at their negations), so a winding flip negates it
    bitwise.

    The exact search runs on candidate pairs that contain every cell with ``D_k -
    max_j E_j`` within that bound. In three dimensions a Warp traversal of a BVH over
    the cells finds a cell nearest in float32 (:func:`_nearest_cells`). Its exact
    distance plus its error bound bounds the closest distance, and a second traversal
    of the same BVH returns the cells within that radius. In two dimensions a brute
    force in the queries' precision, on the centred coordinates, keeps the segments
    within its own rounding and the error bounds of the least. That rounding is ``40
    u (|x'| + max |v'|)`` on each side, with room over a first-order count of 33.5
    units: the brute-force distance 14, the centred copies' rounding 1, the
    comparison's square and root 2.5, and the arithmetic share of the least's bound
    16. The BVH is built in depth-first preorder with its cells in leaf order
    (:func:`_preorder_cell_tree`). In three dimensions the winding number takes the
    same BVH, on packed node records (:func:`_packed_winding_sum`), unless cells
    repeat.

    ``fast`` computes the closest weights (:func:`_closest_weights`: Ericson's, the
    thin-cell guard and the accurate point) by two Triton kernels on CUDA, and in three
    dimensions each pair's distance, band, tie flag, direction and bound by two Warp
    kernels (:func:`_pair_distances`, :func:`_pair_directions`) and each query's
    certified tie by one (:func:`_certified_tied`), bitwise the torch code's.

    With ``piece``, the cells' connected pieces ``(F,)`` (:func:`_welded_pieces`), the
    search also returns, for the queries near two or more pieces, each such piece's own
    search, the smooth direction's (query, piece) pairs (:func:`_blend_pieces`): their
    queries and pieces ``(R,)``, sorted, and the outputs above but the sign, per pair;
    or ``None`` without pairs. In three dimensions the seed traversal is
    :func:`_nearest_piece_cells`, the same tree's one kernel that also finds each
    piece's nearest cell in float32 within ``(1 + band)`` times the nearest one's
    distance, the smooth direction's support (:data:`_BALL_SHARE_BAND`); a query with two or more
    such pieces takes a pair for each, whose ball
    search (:func:`_ball_candidates`, masked to the piece) runs at that cell's exact
    distance plus its bound, and whose closest cell is the least of those candidates
    (:func:`_closest_pair`). The pairs are more rows of the queries' own ball search
    and resolution, which run once over both, as no row's result depends on the other
    rows. In two dimensions the global brute force,
    over the segments in the order of their pieces, also gives each query's least
    distance to each piece; the pairs are the pieces within the band of the exact
    distance by that distance and the brute force's margin, each a brute force of its
    own segments. A pair's candidates then take the query's own steps (the closest cell, the
    tie and its least-norm direction, signed +1, without a winding number): the search
    of the piece's cells alone, in the whole surface's centred frame and with its
    bounds. The global outputs are those without ``piece``: the seed only bounds the
    search."""
    return _search_query(query_points, points, _search_setup(points, cells, parity, face_normals, query_points.dtype, piece), fast, True)


def _search_setup(points, cells, parity, face_normals, dtype, piece=None, prepared: bool = False) -> dict:
    r"""The boundary side of :func:`_closest_candidates_impl`'s search (its ``points``,
    ``cells``, ``parity``, ``face_normals`` and ``piece`` as there), for queries of
    ``dtype``: the zero-area filter, the distinct cells and their order, the centred
    frame, the cell tree with its slabs and child records, the piece masks, the
    normals and their bounds. :func:`_search_query` gives the search of any queries
    on it, bitwise :func:`_closest_candidates_impl`'s, so one setup serves every chunk
    of a case. ``prepared`` also makes, once, what each search would otherwise make
    of the boundary for itself: the winding number's far field and records, the ball
    search's cell arrays and the feature tables; and, where no cell has zero area,
    holds the cells' corners once, in leaf order, from which each search makes its
    other copies (:func:`_search_query`).

    Every tree holds its slabs (:func:`_node_slabs`): building them costs one more
    pass over the cells, and they can only shorten the searches, while no output
    depends on them (:func:`_nearest_cells`, :func:`_nearest_piece_cells`,
    :func:`_ball_candidates`)."""
    dim, dev = points.shape[1], points.device
    simplex = points.double()[cells]
    ### A zero-area cell is the segment or the point its vertices span. Where that set
    ### lies in the other cells' it adds nothing to the surface and is left out, so the
    ### outputs are those without it.
    flat, any_flat = _zero_area(simplex, cells)
    kept = None
    if any_flat:
        covered = _covered(cells, flat, points.shape[0])
        if bool(covered.any()):
            kept = (~covered).nonzero()[:, 0]
            cells, parity, face_normals, simplex, flat = (x[kept] for x in (cells, parity, face_normals, simplex, flat))
            piece = None if piece is None else piece[kept]
            any_flat = bool(flat.any())
    face_n = face_normals.double()
    once = None
    ### The winding number is the surface's, not the cell list's: identical oriented
    ### cells count once. The cells go in the sorted order of their keys, so a surface
    ### stored with repeated cells has the same BVH, and the same far field, as the
    ### surface stored once: the stable lexicographic order of (cells, parity), as in
    ### _weld, by two stable sorts of keys that pack adjacent columns.
    low = cells[:, -1] * 2 + (parity > 0)
    high = cells[:, 0] * points.shape[0] + cells[:, 1] if dim == 3 else cells[:, 0]
    order = torch.argsort(low, stable=True)
    order = order[torch.argsort(high[order], stable=True)]
    low, high = low[order], high[order]
    new = (low[1:] != low[:-1]) | (high[1:] != high[:-1])
    del low, high
    rep = order[torch.cat([new.new_ones(1), new])]
    del new
    ### The band: the storage term on the magnitudes as given, the arithmetic's on
    ### the centred ones. The float32 copies the BVH and the 2-D brute force read are
    ### the centred coordinates cast once.
    u_in = torch.finfo(dtype).eps / 2
    given_reach = simplex.norm(dim=-1).amax(-1)
    origin = _centroid(simplex[rep], flat[rep] if any_flat else None).to(dtype).double()
    simplex = simplex - origin
    reach = simplex.norm(dim=-1).amax(-1)
    s_rep, p_rep = simplex[rep], parity[rep].to(simplex)
    ### (no normal, no area, no solid angle: its parity 0 in the winding number)
    if any_flat:
        p_rep = torch.where(flat[rep], 0.0, p_rep)
    area, sigma = _oriented_areas(s_rep, p_rep)
    setup = {
        "dim": dim, "kept": kept, "cells": cells, "parity": parity, "flat": flat if any_flat else None,
        "simplex": simplex, "given_reach": given_reach, "reach": reach, "origin": origin, "sigma": sigma,
        "piece": piece, "n_pieces": 0 if piece is None else int(piece.max()) + 1,
    }  # fmt: skip
    if dim == 3:
        ### Without repeated cells the two trees are one: the ball search and the
        ### winding number traverse the same tree.
        once = rep.shape[0] == cells.shape[0]
        s_ord = s_rep if once else simplex[order]
        tree, leaf_order, s_leaf = _preorder_cell_tree(s_ord)
        del s_ord
        slabs = _node_slabs(s_leaf, parity[order][leaf_order].to(simplex), tree)
        f_leaf = flat[order][leaf_order] if any_flat else None
        ### (each leaf's cell among the cells)
        setup.update(leaf_cells=order[leaf_order], children=_child_records(tree, slabs))
        del slabs
        if piece is not None:
            setup["leaf_piece"] = piece[setup["leaf_cells"]]
            setup["bits"] = _piece_masks(tree, setup["leaf_piece"])
        ### (the winding number's tree: the search's where it holds the distinct cells
        ### alone, their own otherwise)
        built = ((*tree[:5], None, None), leaf_order, s_leaf) if once else None
        if prepared:
            w_tree, w_order, w_leaf = _preorder_cell_tree(s_rep, boxes=False) if built is None else built
            setup["winding"] = _winding_tree(w_leaf, p_rep[w_order], area[w_order], w_tree)
            del w_tree, w_order, w_leaf, built
            ### (the searches then read the root's box, the tree's child records and
            ### these arrays of its cells alone)
            root_box = tuple(box[:1].clone() for box in tree[5:])
            setup.update(ball=_ball_cells(s_leaf, f_leaf), s32=s_leaf.float(), tree=(None,) * 5 + root_box)
        else:
            setup.update(s_leaf=s_leaf, f_leaf=f_leaf, tree=tree, s_rep=None if once else s_rep, p_rep=p_rep, area=area, built=built)
        del tree, leaf_order, s_leaf, f_leaf
    else:
        setup.update(s_rep=s_rep, p_rep=p_rep, points_c=(points.double() - origin).to(points.dtype))
        if piece is not None:
            ### (the segments in the order of their pieces, so that the brute force
            ### also gives each query's least distance to each piece)
            setup["by_piece"] = torch.argsort(piece, stable=True)
            setup["ends"] = torch.bincount(piece, minlength=setup["n_pieces"]).cumsum(0).tolist()
    s_n, kappa = _normal_bound(simplex, u_in * given_reach)
    setup.update(face_n=face_n, s_n=s_n, kappa=kappa)
    if prepared:
        setup["features"] = _feature_tables(cells, setup["flat"], points.shape[0])
        if dim == 3 and not any_flat:
            ### The cells' corners are then the ball search's alone (its leaves'): each
            ### search makes the seed searches' float32 copy, the cells in their own
            ### order and, on the search's tree, the winding number's scaled corners
            ### from them, so the setup holds one copy.
            leaf_cells = setup["leaf_cells"]
            setup["leaf_inverse"] = torch.empty_like(leaf_cells).index_copy_(0, leaf_cells, torch.arange(cells.shape[0], device=dev))
            setup["simplex"] = setup["s32"] = None
            if once:
                setup["winding"] = (*setup["winding"][:3], None, setup["winding"][4])
    return setup


def _cell_directions(face_n: torch.Tensor, flat):
    r"""The cells' directions the search's resolution reads, from their float64 normals
    ``face_n`` ``(F, d)`` and zero-area cells ``flat`` (or ``None``): on the surface,
    the normals renormalized in float64 (the least-norm step needs unit vectors),
    with whether a cell has one; off it, the unit normal (the normal as it is where
    it has no length)."""
    wall_n = face_n / face_n.norm(dim=-1, keepdim=True)
    has_n = torch.isfinite(wall_n).all(-1)
    if flat is not None:
        ### (a zero-area cell's computed normal can be a unit vector of rounding)
        has_n = has_n & ~flat
    norm = face_n.norm(dim=-1, keepdim=True)
    unit_n = torch.where(norm > 0, face_n / norm.clamp_min(torch.finfo(norm.dtype).tiny), face_n)
    return wall_n, has_n, unit_n


def _search_query(query_points, points, setup: dict, fast: bool, consume: bool = False):
    r"""The search of the queries ``query_points`` ``(Q, d)`` on the boundary side
    ``setup`` (:func:`_search_setup` of ``points`` and the cells, for queries of their
    dtype): :func:`_closest_candidates_impl`'s outputs, bitwise. ``consume`` lets go
    of each of the setup's arrays as the search finishes with it, as a search that
    built its own does."""
    nq, dim = query_points.shape
    dev = query_points.device
    cells, parity, flat, simplex, piece, kept = (setup[k] for k in ("cells", "parity", "flat", "simplex", "piece", "kept"))
    given_reach, reach, origin, sigma = (setup[k] for k in ("given_reach", "reach", "origin", "sigma"))
    any_flat = flat is not None
    ### (the corners in leaf order, where the setup holds them alone: the cells in
    ### their own order from them)
    leaf_corners = setup["ball"][0].view(-1, dim, dim) if "ball" in setup else None
    if simplex is None:
        simplex = leaf_corners[setup["leaf_inverse"]]
    q64 = query_points.double()
    given_q = q64.norm(dim=-1)
    q64 = q64 - origin
    query_c, q_norm = q64.to(query_points.dtype), q64.norm(dim=-1)
    u_in, u64 = torch.finfo(query_points.dtype).eps / 2, torch.finfo(torch.float64).eps / 2
    share = _BAND_UNITS[dim] * u64

    def band(qi, ki):
        return u_in * (given_q[qi] + given_reach[ki]) + share * (q_norm[qi] + reach[ki])

    err_max = u_in * (given_q + given_reach.max()) + share * (q_norm + reach.max())
    ### (the rows of the search: the queries, then any (query, piece) pairs)
    x, n_rows, of_row = q64, nq, None
    if dim == 3:
        leaf_cells, tree, children = setup["leaf_cells"], setup["tree"], setup["children"]
        if consume:
            del setup["children"]
        ### (the seed searches read the cells in float32: on a prepared setup its copy,
        ### or one of the leaves' corners, and the ball search its own arrays of them)
        if leaf_corners is None:
            s_leaf, f_leaf = setup["s_leaf"], setup["f_leaf"]
            s32 = s_leaf
        else:
            s32 = setup["s32"] if setup["s32"] is not None else leaf_corners.float()
            s_leaf, f_leaf = s32, None
        ### (one order of the queries for the three traversals)
        rows = _query_order(query_c)
        if piece is not None:
            n_pieces, leaf_piece, bits = setup["n_pieces"], setup["leaf_piece"], setup["bits"]
        ### The winding number's traversal, the search's longest kernel, reads the tree
        ### and the queries alone. On CUDA it runs on the side stream, from after the
        ### seed search's launch to the end, beside the searches and the host's waits
        ### for them (:class:`SideStream`). Everything it reads of this function's is
        ### in its arguments below, all made before ``ready``; the far field's moments
        ### and node radii are made inside it, on the side stream, unless the setup
        ### holds them.
        if "winding" in setup:
            built = setup["winding"]
            if built[3] is None:
                ### (on the search's tree: its leaves' corners in the far field's unit,
                ### made before ``ready``)
                built = (*built[:3], leaf_corners.reshape(-1, 3) / built[0], built[4])
        side = SideStream(dev) if query_points.is_cuda else None
        ready = None if side is None else torch.cuda.current_stream(dev).record_event()
        if piece is None:
            seed = leaf_cells[_nearest_cells(query_c, s32, tree, children, rows)]
        else:
            near, piece_cell = _nearest_piece_cells(
                query_c, s32, tree, children, bits, leaf_piece, n_pieces, _BALL_SHARE_BAND, rows, reach.max()
            )
            seed = leaf_cells[near]
        if "winding" in setup:
            winding = functools.partial(_tree_winding_traverse, q64, built, sigma, rows)
        else:
            winding = functools.partial(
                _tree_winding_sign, q64, setup["s_rep"], setup["p_rep"], setup["area"], sigma, rows, setup["built"]
            )
            if consume:
                for k in ("s_rep", "p_rep", "area", "built"):
                    del setup[k]
        sign = winding() if side is None else side.run(ready, winding, winding.args)
        w0 = _closest_weights(q64, simplex[seed], flat[seed] if any_flat else None, fast)
        bound = (q64 - (w0[..., None] * simplex[seed]).sum(1)).norm(dim=-1) + band(torch.arange(nq, device=dev), seed)
        def padded(bound, qi):
            ### (padded by twice the bound, the kernel's float64 distances against
            ### these, and by the rounding of its box test)
            return (bound + 3 * err_max[qi]) * (1 + 1e-12)

        radius = padded(bound, slice(None))
        ball_rows, masks = rows, None
        if piece is not None:
            ### Each piece within the band of a query near two or more, from its
            ### nearest cell's exact distance, as the query's own search: one more
            ### row of the queries' ball search (row nq + i of pair i), masked to its
            ### piece, and of their resolution below.
            has = piece_cell >= 0
            ### (the host waits for the seed search here: the work set aside first)
            run_set_aside()
            pq, pp = (has & (has.sum(1) > 1)[:, None]).nonzero().unbind(1)
            if pq.shape[0]:
                ps = leaf_cells[piece_cell[pq, pp]]
                wk = _closest_weights(q64[pq], simplex[ps], flat[ps] if any_flat else None, fast)
                bound = (q64[pq] - (wk[..., None] * simplex[ps]).sum(1)).norm(dim=-1) + band(pq, ps)
                x, n_rows, of_row = torch.cat([q64, q64[pq]]), nq + pq.shape[0], torch.cat([torch.arange(nq, device=dev), pq])
                radius = torch.cat([radius, padded(bound, pq)])
                ball_rows = torch.cat([rows, nq + _query_order(query_c[pq])])
                masks = (bits, leaf_piece, torch.cat([pq.new_full((nq,), -1), pp]))
        li, pk = _ball_candidates(
            x, radius, s_leaf, tree, children, reach=reach.max(),
            flat=f_leaf, rows=ball_rows, piece=masks, cells=setup.get("ball"),
        )
        del children
        pk = leaf_cells[pk]
        if consume:
            ### (the winding number reads the tree's links and leaves, not its boxes)
            del setup["tree"], tree, s_leaf, s32
    else:
        points_c = setup["points_c"]
        rounding = 40 * torch.finfo(query_points.dtype).eps / 2 * (q_norm + reach.max())
        margin = (2 * (rounding + err_max)).to(query_points.dtype)
        if piece is None:
            li, pk = _segment_candidates(query_c, points_c, cells, margin)
        else:
            ### (the segments in the order of their pieces, so that the brute force
            ### also gives each query's least distance to each piece)
            by_piece, ends = setup["by_piece"], setup["ends"]
            li, pk, piece_d2 = _segment_candidates(query_c, points_c, cells[by_piece], margin, ends)
            pk = by_piece[pk]
    ### On the surface the directions are the cells' normals, a degenerate cell's none;
    ### off it, an on-cell row's direction is its cell's unit normal, within the bound
    ### s_n (per cell, read per pair in resolve).
    wall_n, has_n, unit_n = _cell_directions(setup["face_n"], flat)
    s_n, kappa = setup["s_n"], setup["kappa"]
    features = setup.get("features")

    def resolve(li, pk, x, n_rows, of_row=None):
        r"""The closest cell, tie, tie direction, on-surface flag and closest weights of
        each row of the queries ``x`` ``(n_rows, d)`` (``of_row``: the query of each row
        for the bounds) from its candidate cells (``li``, ``pk``), and the tie rows of
        the tied rows (row, cell, weights)."""
        f = cells.shape[0]
        ### In the order of (query, cell).
        key = (li * f + pk).sort().values
        li, pk = key // f, key % f
        start = torch.searchsorted(li, torch.arange(n_rows + 1, device=dev))
        qi = li if of_row is None else of_row[li]
        tri, xl = simplex[pk], x[li]
        w = _closest_weights(xl, tri, flat[pk] if any_flat else None, fast)
        ### (the fast search's triangles take each pair's steps in two Warp kernels,
        ### bitwise the torch code)
        fused = fast and dim == 3 and x.is_cuda
        if fused:
            del tri, xl
            diff, dist, err = _pair_distances(x, li, qi, simplex, pk, w, (given_q, given_reach, q_norm, reach, u_in, share))
        else:
            ### (as _pair_distance_kernel)
            diff = xl - (w[..., None] * tri).sum(1)
            dist = diff.norm(dim=-1)
            err = band(qi, pk)
        first, d_min, upper = _closest_pair(start, pk, dist, err, points, cells, parity)
        idx, on_wall = pk[first], d_min - err[first] <= 0
        reached, n_nonzero = _feature_reached(start, li, pk, w, cells, flat, points.shape[0], features)
        w_first = w[first]
        if fused:
            tie, tc, tau = _pair_directions(
                x, li, simplex, pk, diff, dist, err, upper, on_wall, has_n, reached, n_nonzero, unit_n, wall_n, s_n, kappa
            )
            wall = on_wall[li]
        else:
            ### (as _pair_direction_kernel) In three dimensions every pair takes a tie
            ### row's direction and bound, without the host learning which are tie rows
            ### (most are).
            tie = (dist - err <= upper[li]) & torch.where(on_wall[li], has_n[pk], reached)
            if dim == 2:
                ### The 2-D brute force keeps tens to hundreds of segments per query, few
                ### of them tie rows: the tie logic takes the tie rows alone, where every
                ### pair of rows would be a thousand times as many.
                t = tie.nonzero()[:, 0]
                li, pk, w, tri, xl, diff, dist, err, n_nonzero, tie = (
                    x_[t] for x_ in (li, pk, w, tri, xl, diff, dist, err, n_nonzero, tie)
                )
                start = torch.searchsorted(li, torch.arange(n_rows + 1, device=dev))
            fn, on_cell = unit_n[pk], n_nonzero == dim
            plane = (diff * fn).sum(-1)
            tc = torch.where(
                on_cell[:, None],
                torch.where((plane >= 0)[:, None], fn, -fn),
                diff / dist.clamp_min(torch.finfo(dist.dtype).tiny)[:, None],
            )
            wall = on_wall[li]
            tc = torch.where(wall[:, None], wall_n[pk], tc)
            tau = _tie_uncertainty(s_n[pk], None if kappa is None else kappa[pk], tri, xl, err, dist, wall, on_cell)
        tied = _certified_tied(start, li, tie, tc, tau, fused)
        if any_flat:
            ### On a zero-area closest cell the direction is the tie's over the cells
            ### that hold the query and have a normal: theirs, or 0 with none (the
            ### least-norm element of the distance's gradient on a segment or a point).
            tied = tied | (on_wall & flat[idx])
        sel = (tie & tied[li]).nonzero()[:, 0]
        g, c = li[sel], tc[sel]
        wall = wall[sel].nonzero()[:, 0]
        m = _grouped_min_norm(torch.cat([g, g[wall] + n_rows]), torch.cat([c, -c[wall]]), 2 * n_rows)
        tie_u = torch.where(on_wall[:, None], 0.5 * (m[:n_rows] - m[n_rows:]), m[:n_rows])
        return idx, tied, tie_u, on_wall, w_first, d_min, (g, pk[sel], w[sel])

    def tie_rows(ties, first, stop):
        ### (the tie rows of rows first to stop, renumbered from first, their cells
        ### those of the cells given)
        g, k, w = (t[(ties[0] >= first) & (ties[0] < stop)] for t in ties)
        return g - first, k if kept is None else kept[k], w

    *resolved, ties = resolve(li, pk, x, n_rows, of_row)
    idx, tied, tie_u, on_wall, w_first, d_min = (t[:nq] for t in resolved)
    found = [idx if kept is None else kept[idx], tied, tie_u.to(query_points.dtype), None, on_wall, w_first, *tie_rows(ties, 0, nq)]

    def signed():
        ### (the sign last, after the host's waits: they would wait for the side stream)
        nonlocal sign
        if dim == 2:
            sign = _winding_sign(sigma, _segment_winding_numbers(q64, setup["s_rep"], setup["p_rep"]))
        elif side is not None:
            side.join(sign)
        found[3] = sign.to(query_points.dtype)
        return tuple(found)

    if piece is None:
        return signed()
    if dim == 2:
        ### (the pieces within the band of the exact distance by their least distance
        ### from the brute force, within its margin, for the queries it reaches two or
        ### more; none on the surface), each a brute force of its own segments
        near = (piece_d2.sqrt() < (1 + _BALL_SHARE_BAND) * d_min[:, None] + margin[:, None]) & ~on_wall[:, None]
        pq, pp = (near & (near.sum(1) > 1)[:, None]).nonzero().unbind(1)
        pair_li, pair_pk = [pq[:0]], [pq[:0]]
        for k, (first_k, end_k) in enumerate(zip([0, *ends[:-1]], ends) if pq.shape[0] else ()):
            rows = (pp == k).nonzero()[:, 0]
            own = by_piece[first_k:end_k]
            l_k, c_k = _segment_candidates(query_c[pq[rows]], points_c, cells[own], margin[pq[rows]])
            pair_li.append(rows[l_k])
            pair_pk.append(own[c_k])
        pair_li, pair_pk = torch.cat(pair_li), torch.cat(pair_pk)
    if pq.shape[0] == 0:
        return signed(), None
    ### (each pair has a candidate: its piece's nearest cell in three dimensions, the
    ### piece's least segment in two)
    if dim == 2:
        *resolved, ties = resolve(pair_li, pair_pk, q64[pq], pq.shape[0], pq)
    pair_idx, pair_tied, pair_u, pair_wall, pair_w, _ = (t[-pq.shape[0]:] for t in resolved)
    if kept is not None:
        pair_idx = kept[pair_idx]
    pair_ties = tie_rows(ties, resolved[0].shape[0] - pq.shape[0], resolved[0].shape[0])
    return signed(), (pq, pp, pair_idx, pair_tied, pair_u.to(query_points.dtype), pair_wall, pair_w, *pair_ties)


_SearchOutputs = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]


@torch.library.custom_op("physicsnemo::isla_closest_candidates", mutates_args=())
def _closest_candidates(
    query_points: torch.Tensor, points: torch.Tensor, cells: torch.Tensor, parity: torch.Tensor, face_normals: torch.Tensor
) -> _SearchOutputs:
    r"""The closest-feature search, :func:`_closest_candidates_impl`: the reference,
    which defines it."""
    return _closest_candidates_impl(query_points, points, cells, parity, face_normals, fast=False)


@torch.library.custom_op("physicsnemo::isla_closest_candidates_fast", mutates_args=())
def _closest_candidates_fast(
    query_points: torch.Tensor, points: torch.Tensor, cells: torch.Tensor, parity: torch.Tensor, face_normals: torch.Tensor
) -> _SearchOutputs:
    r"""The closest-feature search, :func:`_closest_candidates_impl` with ``fast``: the
    reference's outputs bitwise, from Triton kernels on CUDA."""
    return _closest_candidates_impl(query_points, points, cells, parity, face_normals, fast=True)


@_closest_candidates.register_fake
@_closest_candidates_fast.register_fake
def _(query_points, points, cells, parity, face_normals):
    nq, dim = query_points.shape
    ### (the tie rows' count depends on the data)
    nt = torch.library.get_ctx().new_dynamic_size()
    return (
        query_points.new_empty(nq, dtype=torch.long),
        query_points.new_empty(nq, dtype=torch.bool),
        query_points.new_empty(query_points.shape),
        query_points.new_empty(nq),
        query_points.new_empty(nq, dtype=torch.bool),
        query_points.new_empty(query_points.shape, dtype=torch.float64),
        query_points.new_empty(nt, dtype=torch.long),
        query_points.new_empty(nt, dtype=torch.long),
        query_points.new_empty(nt, dim, dtype=torch.float64),
    )


#: The boundary side of the search as its custom ops pass it (:func:`_packed_setup`):
#: each array's name in :func:`_search_setup`'s record, its dimensions and its dtype
#: (``"points"``: the points'; ``"cpu"``: int64 on the host). An array the surface does
#: not have (the tree in two dimensions, the pieces of a surface of one) is empty.
_SETUP_ARRAYS = (
    ("meta", 1, "cpu"), ("ends", 1, "cpu"),
    ("cells", 2, torch.int64), ("parity", 1, torch.int64), ("kept", 1, torch.int64), ("flat", 1, torch.bool),
    ("simplex", 3, torch.float64), ("given_reach", 1, torch.float64), ("reach", 1, torch.float64),
    ("origin", 1, torch.float64), ("sigma", 0, torch.float64), ("piece", 1, torch.int64),
    ("leaf_cells", 1, torch.int64), ("lo", 2, torch.float32), ("hi", 2, torch.float32), ("children", 1, torch.uint8),
    ("leaf_piece", 1, torch.int64), ("bits", 1, torch.int64),
    ("w_unit", 0, torch.float64), ("w_nodes", 1, torch.uint8), ("w_centre", 2, torch.float64),
    ("w_corners", 2, torch.float64), ("w_parity", 1, torch.float64),
    ("ball_corners", 2, torch.float64), ("ball_thin", 2, torch.float64), ("ball_planes", 2, torch.float32),
    ("s32", 3, torch.float32), ("s_rep", 3, torch.float64), ("p_rep", 1, torch.float64), ("points_c", 2, "points"),
    ("by_piece", 1, torch.int64), ("face_n", 2, torch.float64),
    ("s_n", 1, torch.float64), ("kappa", 1, torch.float64), ("valence", 1, torch.int64), ("edge_keys", 1, torch.int64),
    ("leaf_inverse", 1, torch.int64),
)  # fmt: skip


def _packed_setup(setup: dict, like: torch.Tensor) -> list[torch.Tensor]:
    r"""A prepared :func:`_search_setup` record as the list of :data:`_SETUP_ARRAYS`,
    for the custom ops (``like``: the points). Where no cell was left out, the cells,
    their parities, normals and pieces are the canonical surface's, which follow the
    list (``isla_geometry_setup``), and are empty here."""
    flat = dict(setup)
    if setup["kept"] is None:
        flat["cells"] = flat["parity"] = flat["face_n"] = flat["piece"] = None
    flat["meta"] = torch.tensor([setup["dim"], setup["n_pieces"], setup["kept"] is not None, setup["flat"] is not None], device="cpu")
    flat["ends"] = torch.tensor(setup.get("ends", []), dtype=torch.int64, device="cpu")
    if setup["dim"] == 3:
        flat["lo"], flat["hi"] = setup["tree"][5:]
        flat["children"] = setup["children"][1]
        flat["w_unit"], flat["w_nodes"], flat["w_centre"], flat["w_corners"], flat["w_parity"] = setup["winding"]
        flat["ball_corners"], flat["ball_thin"], flat["ball_planes"] = setup["ball"]
    flat["valence"], flat["edge_keys"] = setup["features"]
    ### (sigma, +1 or -1, in float64 whatever the default dtype)
    flat["sigma"] = setup["sigma"].double()
    out = []
    for name, ndim, dtype in _SETUP_ARRAYS:
        t = flat.get(name)
        if t is None:
            dtype = like.dtype if dtype == "points" else dtype
            t = like.new_zeros((0,) * ndim, dtype=dtype) if ndim else like.new_zeros((), dtype=dtype)
        out.append(t)
    return out


def _unpacked_setup(arrays: list[torch.Tensor]) -> dict:
    r""":func:`_packed_setup`'s record back from a prepared surface's arrays (the list
    ``isla_geometry_setup`` returns), for :func:`_search_query`."""
    a = dict(zip((name for name, _, _ in _SETUP_ARRAYS), arrays))
    dim, n_pieces, has_kept, has_flat = a["meta"].tolist()
    if not has_kept:
        a["cells"], a["parity"], a["face_n"], a["piece"] = arrays[_N_SETUP : _N_SETUP + 4]
    setup = {k: a[k] for k in ("cells", "parity", "given_reach", "reach", "origin", "sigma", "face_n", "s_n")}
    setup.update(
        dim=dim, n_pieces=n_pieces, kept=a["kept"] if has_kept else None, flat=a["flat"] if has_flat else None,
        piece=a["piece"] if n_pieces else None, kappa=a["kappa"] if dim == 3 else None,
        features=(a["valence"], a["edge_keys"]),
    )  # fmt: skip
    ### (an array made from the leaves' corners per search is empty here: :func:`_search_setup`)
    derived = {k: a[k] if a[k].numel() else None for k in ("simplex", "s32", "w_corners")}
    setup.update(simplex=derived["simplex"], leaf_inverse=a["leaf_inverse"])
    if dim == 3:
        lo, hi, buffer = a["lo"], a["hi"], a["children"]
        device, _ = FunctionSpec.warp_launch_context(lo)
        wp.init()
        size = wp.types.type_size_in_bytes(_NodeChildren)
        view = wp.array(ptr=buffer.data_ptr(), dtype=_NodeChildren, shape=(buffer.shape[0] // size,), device=device)
        setup.update(
            leaf_cells=a["leaf_cells"], tree=(None,) * 5 + (lo, hi), children=(view, buffer), s32=derived["s32"],
            winding=(a["w_unit"], a["w_nodes"], a["w_centre"], derived["w_corners"], a["w_parity"]),
            ball=(a["ball_corners"], a["ball_thin"], a["ball_planes"]),
        )  # fmt: skip
        if n_pieces:
            setup.update(leaf_piece=a["leaf_piece"], bits=a["bits"])
    else:
        setup.update(s_rep=a["s_rep"], p_rep=a["p_rep"], points_c=a["points_c"])
        if n_pieces:
            setup.update(by_piece=a["by_piece"], ends=a["ends"].tolist())
    return setup


def _fake_setup(points: torch.Tensor) -> list[torch.Tensor]:
    r"""Fake arrays of :data:`_SETUP_ARRAYS` for ``points``: every size is the
    surface's, dynamic (the search reads them in its op alone)."""
    ctx = torch.library.get_ctx()
    out = []
    for _, ndim, dtype in _SETUP_ARRAYS:
        shape = [ctx.new_dynamic_size() for _ in range(ndim)]
        if dtype == "cpu":
            out.append(torch.empty(shape, dtype=torch.int64, device="cpu"))
        else:
            out.append(points.new_empty(shape, dtype=points.dtype if dtype == "points" else dtype))
    return out


def _unaliased(outputs: list[torch.Tensor], inputs) -> list[torch.Tensor]:
    r"""``outputs`` as a custom op returns them: none shares memory with ``inputs`` or
    with another output (a shared one is copied)."""
    out, seen = [], {t.untyped_storage()._cdata for t in inputs}
    for t in outputs:
        key = t.untyped_storage()._cdata
        out.append(t.clone() if key in seen else t)
        seen.add(key)
    return out


def _search_outputs(found, pairs, query_points: torch.Tensor) -> list[torch.Tensor]:
    r""":func:`_closest_candidates_impl`'s outputs with ``piece`` (``found``, ``pairs``
    or ``None``) as one list, the pairs empty where there are none."""
    if pairs is None:
        q, dim = query_points, query_points.shape[1]
        none = q.new_zeros(0, dtype=torch.int64)
        pairs = (none, none, none, none.bool(), q.new_zeros(0, dim), none.bool(), q.new_zeros(0, dim, dtype=torch.float64),
                 none, none, q.new_zeros(0, dim, dtype=torch.float64))  # fmt: skip
    return [*found, *pairs]


#: The number of arrays of the search's boundary side in a prepared surface (the
#: list ``isla_geometry_setup`` returns): the canonical cells, their parities, their
#: float64 normals and their pieces follow.
_N_SETUP = len(_SETUP_ARRAYS)


@torch.library.custom_op("physicsnemo::isla_closest_query", mutates_args=())
def _closest_query(query_points: torch.Tensor, points: torch.Tensor, setup: list[torch.Tensor], fast: bool) -> list[torch.Tensor]:
    r"""The closest-feature search of the queries on a boundary side built once
    (:func:`_search_query` on a prepared surface's arrays, the list
    ``isla_geometry_setup`` makes): :func:`_closest_candidates_impl`'s outputs for the
    queries, bitwise, and then its (query, piece) pairs' (empty without them), as one
    list."""
    found = _search_query(query_points, points, _unpacked_setup(setup), fast)
    found = _search_outputs(*(found if isinstance(found[0], tuple) else (found, None)), query_points)
    return _unaliased(found, (query_points, points, *setup))


@_closest_query.register_fake
def _(query_points, points, setup, fast):
    nq, dim = query_points.shape
    ctx = torch.library.get_ctx()
    ### (the tie rows' and the pairs' counts depend on the data)
    nt, n_pairs, n_pair_ties = (ctx.new_dynamic_size() for _ in range(3))
    q = query_points
    return [
        q.new_empty(nq, dtype=torch.long), q.new_empty(nq, dtype=torch.bool), q.new_empty(q.shape), q.new_empty(nq),
        q.new_empty(nq, dtype=torch.bool), q.new_empty(q.shape, dtype=torch.float64),
        q.new_empty(nt, dtype=torch.long), q.new_empty(nt, dtype=torch.long), q.new_empty(nt, dim, dtype=torch.float64),
        *(q.new_empty(n_pairs, dtype=torch.long) for _ in range(3)), q.new_empty(n_pairs, dtype=torch.bool),
        q.new_empty(n_pairs, dim), q.new_empty(n_pairs, dtype=torch.bool), q.new_empty(n_pairs, dim, dtype=torch.float64),
        q.new_empty(n_pair_ties, dtype=torch.long), q.new_empty(n_pair_ties, dtype=torch.long),
        q.new_empty(n_pair_ties, dim, dtype=torch.float64),
    ]  # fmt: skip


class _StraightThrough(torch.autograd.Function):
    r"""``value`` in the forward pass, bitwise; the backward pass sends the whole
    gradient to ``surrogate``, and none to ``value``."""

    @staticmethod
    def forward(ctx, value, surrogate):
        return value.clone()

    @staticmethod
    def backward(ctx, grad):
        return None, grad


def _canonical_surface(points: torch.Tensor, cells: torch.Tensor, kernel: str):
    r"""The welded cells (:func:`_weld`), the canonical cells and their parities
    (:func:`_canonical_cells`), by ``kernel``'s implementation (:func:`_closest_features`)."""
    if kernel == "fast":
        welded = _weld(points, geometry_fast.run_start)[cells]
        return (welded, *geometry_fast.canonical_cells(points, welded, _canonical_cells))
    welded = _weld(points)[cells]
    return (welded, *_canonical_cells(points, welded))


def _surface_normals(points: torch.Tensor, cells: torch.Tensor, parity: torch.Tensor) -> torch.Tensor:
    r"""The float64 unit normals ``(F, d)`` of the canonical ``cells`` with their
    ``parity``, from the coordinates as given: the on-wall rule and the tie directions
    read them, and the least-norm point of near-duplicate normals amplifies their
    rounding, so they must not depend on the queries' precision."""
    cell64 = points[cells].double()
    return parity[:, None].double() * compute_cell_normals(cell64[:, 1:] - cell64[:, :1])


def _closest_features(
    query_points: Float[torch.Tensor, "queries dim"],
    points: Float[torch.Tensor, "vertices dim"],
    cells: Int[torch.Tensor, "cells dim"],
    kernel: str = "reference",
    prepared: list[torch.Tensor] | None = None,
):
    r"""The closest surface point of each query and its feature, and those of each of
    the surface's connected pieces near it, within the support of the smooth
    direction's weights (:func:`_blend_pieces`); see :func:`_signed_geometry`. Returns, in
    order, first the features of the queries: the offset ``x - p`` from the
    point ``(Q, d)``, evaluated in float64 as ``(x - v_0) - sum_{i > 0} w_i (v_i -
    v_0)`` from the coordinates as given and rounded once to the queries' precision;
    whether the point is interior to its cell ``(Q,)``; the cell's unit normal ``(Q,
    d)``; whether there is a closest-feature tie (:func:`_closest_candidates`)
    ``(Q,)`` and its direction ``(Q, d)``; the sign of the distance ``(Q,)``; the
    distance at a tie ``(Q,)``; whether the query is on the surface ``(Q,)``; whether
    the point lies inside an edge of a triangle (off the surface, untied) ``(Q,)``;
    and there the direction from the edge's closest point ``(Q, d)`` and the distance
    to it ``(Q,)``, in float64 from the query and the edge's vertices.

    The last three serve the gradient. The offset is rebuilt from frozen weights, which
    hold the point fixed, while on an edge the point slides with the query and the
    vertices, so the direction and the distance take their gradients from the sliding
    ones (:class:`_StraightThrough`).

    On a surface of one piece the search is the op that ``kernel`` names; with
    several it is :func:`_closest_candidates_impl`'s with the connected pieces of the
    welded cells (:func:`_welded_pieces`). Then follow the features of its (query,
    piece) pairs, with the pairs' queries and pieces and the piece of each query's
    closest cell (``None`` without pairs: on a surface of one piece, or with no query
    near two pieces); the search's own outputs: the canonical cells and their
    parities, their float64 normals, and each query's closest cell and the barycentric
    weights of its closest point there (float64); each pair's closest cell and
    weights (``None`` without pairs); and the tie rows of the tied queries and pairs,
    each tied feature's cell and its closest point's weights there, as rows of their
    query (``Q + i`` for pair ``i``) ``(T,)``, canonical cell ``(T,)`` and weights
    ``(T, d)`` (float64).

    ``kernel`` names the implementation of the search, not what it computes.
    ``"reference"`` defines it, and ``"fast"`` gives the same outputs bitwise from
    Triton kernels on CUDA for the weld, the canonical cells and the closest points'
    weights (``_geometry_fast``).

    ``prepared`` is the surface's side of every step that depends on the surface alone,
    built once for its calls (``isla_geometry_setup`` of these ``points`` and
    ``cells``, by ``kernel``'s implementation, for queries of this dtype): the search
    then runs on it (``isla_closest_query``), with the same outputs in every bit."""
    if kernel not in ("reference", "fast"):
        raise ValueError(f"kernel must be 'reference' or 'fast', got {kernel!r}")
    search = {"reference": _closest_candidates, "fast": _closest_candidates_fast}[kernel]
    points = points.to(query_points.dtype)
    if prepared is None:
        welded, cells, parity = _canonical_surface(points, cells, kernel)
        n64 = _surface_normals(points, cells, parity)
        piece = _welded_pieces(welded, points.shape[0])
        several = bool(piece.any())
    else:
        cells, parity, n64, piece = prepared[_N_SETUP : _N_SETUP + 4]
        if torch.is_grad_enabled() and points.requires_grad:
            ### (the normals take the vertices' gradient)
            n64 = _surface_normals(points, cells, parity)
        several = int(prepared[0][1]) > 0
    with torch.no_grad():
        q, y = query_points, points
        if q.dtype in (torch.float16, torch.bfloat16):
            q, y = q.float(), y.float()
        if prepared is not None:
            out = _closest_query(q, y, prepared, kernel == "fast")
            found, pairs = out[:9], (out[9:] if several and out[9].shape[0] else None)
        elif not several:
            found = search(q, y, cells, parity, n64)
            pairs = None
        else:
            found, pairs = _closest_candidates_impl(q, y, cells, parity, n64, kernel == "fast", piece)
    features = _rebuilt_features(query_points, points, cells, parity, n64, *found[:6])
    searched = (cells, parity, n64, found[0], found[5])
    if pairs is None:
        return features, None, searched, None, found[6:]
    pq, pp, pair_idx, pair_tied, pair_u, pair_wall, pair_w, *pair_ties = pairs
    pair_features = _rebuilt_features(
        query_points[pq], points, cells, parity, n64, pair_idx, pair_tied, pair_u, query_points.new_ones(pq.shape[0]), pair_wall, pair_w
    )
    ### (the pairs' tie rows follow the queries', as rows Q + i of pair i)
    pair_ties[0] = pair_ties[0] + query_points.shape[0]
    ties = tuple(torch.cat([a, b]) for a, b in zip(found[6:], pair_ties))
    return features, (pair_features, pq, pp, piece[found[0]]), searched, (pair_idx, pair_w), ties


def _rebuilt_features(query_points, points, cells, parity, n64, idx, tied, tie_u, sign, on_wall, weights):
    r""":func:`_closest_features`' outputs from the search's ``idx``, ``tied``,
    ``tie_u``, ``sign``, ``on_wall`` and ``weights`` on the canonical ``cells``
    with their ``parity`` and float64 normals ``n64``: the offsets rebuilt from the
    queries and the vertices, differentiable in both."""
    corners = cells[idx]  # (Q, d)
    simplex = points[corners]  # (Q, d, d)
    s64 = simplex.double()
    diff = ((query_points.double() - s64[:, 0]) - (weights[:, 1:, None] * (s64[:, 1:] - s64[:, :1])).sum(1)).to(query_points.dtype)
    on_cell = (weights > 0).all(-1)
    dtype = query_points.dtype
    ### (in float64: off the surface a lower precision can round it to 0, losing the sign)
    tie_dist = (query_points.double() - (weights[..., None] * simplex.double()).sum(1)).norm(dim=-1).to(dtype)
    ### (in half precision a small cell's cross product underflows to 0, so off the
    ### surface too the normal comes from float64; else from the closest cells' own
    ### coordinates)
    if dtype in (torch.float16, torch.bfloat16):
        off_n = n64[idx]
    else:
        off_n = parity[idx, None].to(dtype) * compute_cell_normals(simplex[:, 1:] - simplex[:, :1])
    face_n = torch.where(on_wall[:, None], n64[idx].to(dtype), off_n.to(dtype))
    slide = (weights > 0).sum(-1) == 2
    slide = slide & ~on_wall & ~tied & (query_points.shape[-1] == 3)
    ### (on every row, finite with a finite gradient: the rows torch.where leaves out
    ### still receive a zero gradient)
    k = (~(weights > 0)).to(torch.int8).argmax(-1)  # the vertex off the edge
    a, b = (
        s64.gather(
            1, ((k + i) % s64.shape[1])[:, None, None].expand(-1, 1, s64.shape[2])
        )[:, 0]
        for i in (1, 2)
    )
    x, ab = query_points.double(), b - a
    ab2 = (ab * ab).sum(-1)
    t = ((x - a) * ab).sum(-1) / torch.where(ab2 > 0, ab2, 1.0)
    off = x - (a + t[:, None] * ab)
    r = off.norm(dim=-1, keepdim=True)
    slide_u = (off / torch.where(r > 0, r, 1.0)).to(dtype)
    return diff, on_cell, face_n, tied, tie_u.to(dtype), sign.to(dtype), tie_dist, on_wall, slide, slide_u, r[:, 0].to(dtype)


def _signed_geometry(diff, on_cell, face_n, tied, tie_u, sign, tie_dist, on_wall, slide, slide_u, slide_r):
    r"""The signed distance :math:`d` ``(Q,)`` and the closest-point direction :math:`u`
    ``(Q, d)`` from a boundary surface to each query, from the features of
    :func:`_closest_features`.

    The surface is the union of the cells given to :func:`_closest_features`
    (``(F, dim)`` vertex indices, at least one): segments in two dimensions,
    triangles in three.
    For every query :math:`x` the closest point :math:`p` on the surface is
    found exactly (a Warp BVH in three dimensions, a brute force over the
    segments in two), and

    .. math::

        d = \operatorname{sign}\bigl(\tfrac{\sigma}{2} - w(x)\bigr)\,\lvert x - p \rvert,
        \qquad
        u = \begin{cases}
            \operatorname{sign}\bigl((x - p) \cdot \hat n_f\bigr)\, \hat n_f & p \text{ interior to the cell } f, \\
            (x - p) / \lvert x - p \rvert & \text{otherwise,}
        \end{cases}

    the distance to the surface signed by the generalized winding number
    :math:`w` of the oriented cells (Jacobson, Kavan and Sorkine-Hornung, 2013;
    evaluated as Barill et al., 2018, :func:`_winding_sign`) against half the sign
    :math:`\sigma` of the volume they enclose. For a closed surface
    :math:`\sigma / 2 - w` is :math:`+1/2` on the side the normals point to and
    :math:`-1/2` on the other, whichever way the normals point, so :math:`d` is
    **positive on the side the normals point to**. The two sheets of a
    zero-thickness fold (coincident cells of opposite orientation) cancel in
    :math:`w`, so both of its sides take the sign of the region around it. An open
    surface is signed by the standard threshold :math:`w = 1/2` (on the side of
    :math:`\sigma`). Its :math:`\sigma` depends on its shape, so close the boundary
    (give its far field) for a reliable sign. :math:`u` is the direction from the
    surface to the query (``sign(0) = +1``).

    A query is on the surface when its float64 distance is within the error bound of
    that distance (:func:`_closest_candidates`): its coordinates cannot tell it from
    a point of the surface. It takes :math:`d = 0`, and :math:`u` follows the same
    rule with the unit normals of the cells that hold it in place of the directions
    (below): the cell's normal inside a cell, and the least-norm point of the hull of
    the normals of the cells sharing an edge or a vertex. Its :math:`d` has the
    gradient of the distance along :math:`u`: :math:`u` in the query, as beside the
    surface inside a cell.

    Coincident vertices are welded first, so a surface stored as pieces or as a
    triangle soup has the connectivity of the surface it describes. A cell of zero
    area (two or three coincident vertices, or three collinear ones, by an exact
    test, :func:`_zero_area`) is the segment or the point its vertices span. If it
    lies along the edges of other cells or at one of their vertices, it adds nothing
    to the surface and is left out. Otherwise its closest point lies on that set; it
    has no normal and no solid angle, and a query on it takes the normals of the
    cells there that have one, or :math:`u = 0` with none.

    Where several features tie for the closest point within the error bound of the
    distance (:func:`_closest_candidates`), as on the medial surface (a plate's
    mid-plane, a corner's bisector), :math:`u` is the point of the convex hull of
    their directions :math:`u_k` closest to the origin. So
    :math:`\operatorname{sign}(d)\, u` is the least-norm element of the Clarke
    generalized gradient of :math:`d`: the midpoint of two directions, and zero when
    they cancel (no preferred direction). It is a function of the tie set, not of
    the order of the vertices, the cells or the search. Where cells lie at exactly
    the least distance and their directions do not tie, the closest cell is chosen by
    their positions, not their indices. A winding flip negates :math:`d` and
    :math:`\operatorname{sign}(d)\, u` bitwise, since every closest point is computed
    on its cell's vertices in the lexicographic order of their positions.

    :math:`d` and :math:`u` are functions of the surface alone, not of how a sample
    of it was drawn. They are invariant to splitting a cell and converge as
    :math:`O(h^2)` under refinement of a smooth surface. Under every rigid motion and
    reflection (with the cells re-oriented so their normals follow the map),
    :math:`d` is invariant and :math:`u` covariant; :math:`d` scales with the
    geometry.

    Every decision (a tie off the surface, the query on the surface, and the cells
    that hold it) is certified against the inputs' own rounding. The error bound is
    the rounding of the coordinates as given, in the queries' precision, plus a worst
    case of the float64 arithmetic. That arithmetic runs in the boundary's centred
    frame (its measure-weighted centroid as the origin), so a boundary far from the
    origin costs it nothing. Off the surface, directions tie only where they are
    certified distinct. On the surface the cells that hold the query are certified,
    and :math:`u` is the least-norm point of their normals wherever they differ.

    The search runs without gradient. The offset :math:`x - p` is then rebuilt in
    float64 from the query and its cell's vertices, with the barycentric weights of
    its Voronoi region (computed in float64; Ericson 2005, Sec. 5.1.5), and rounded
    once to the queries' precision. So :math:`d` and :math:`u` are differentiable in
    the query and the vertex positions. :math:`d` and :math:`u` have the derivatives,
    to every order, of the distance and the direction to the closest point as it
    moves: fixed at a vertex, sliding along a triangle's edge, the plane distance and
    the normal inside a cell. So inside an edge the Hessian of :math:`\lvert d \rvert`
    in the query is :math:`(I - u u^\top - e e^\top) / \lvert x - p \rvert`
    (:math:`e` the edge's direction). Their second derivatives jump where the closest
    point passes from one feature's region to another's. Where features tie and on
    the surface, :math:`d` and :math:`u` are not differentiable: at a tie :math:`u`
    carries no gradient, and on the surface :math:`d` carries the gradient stated
    above.
    """
    dist = diff.norm(dim=-1)
    plane = (diff * face_n).sum(-1)  # the distance on a cell's interior, signed by its normal
    u = torch.where(
        on_cell[:, None],
        torch.where((plane >= 0)[:, None], face_n, -face_n),
        diff / dist.clamp_min(torch.finfo(dist.dtype).tiny)[:, None],
    )
    ### (inside an edge the point slides: u keeps its value, with the sliding
    ### point's gradient)
    u = torch.where(slide[:, None], _StraightThrough.apply(u, slide_u), u)
    u = torch.where(on_wall[:, None], face_n, u)
    u = torch.where(tied[:, None], tie_u, u)
    ### (on the wall the distance along u, exactly zero, keeps its gradient: u)
    along = (diff * u).sum(-1)
    ### (inside an edge the distance keeps its value, with the sliding point's
    ### gradient)
    dist = torch.where(slide, _StraightThrough.apply(dist, slide_r), dist)
    d = torch.where(
        on_wall,
        along - along.detach(),
        sign * torch.where(tied, tie_dist, torch.where(on_cell, plane.abs(), dist)),
    )
    return d, u


#: The relative band of the smooth direction's support (:func:`_blend_pieces`): a
#: piece of the surface weighs in a query's direction while its distance is below
#: :math:`(1 + 2) = 3` times the query's distance to the surface. Two opposed planes
#: at distances :math:`d` and :math:`d_k` from a query tie halfway between them,
#: :math:`(d_k - d) / 2` from the query, and that tie lies inside the largest empty
#: ball around the query, of radius :math:`d`, while :math:`d_k < 3 d`. The 2 follows
#: from the ball share; it is not a setting.
_BALL_SHARE_BAND = 2.0


def _welded_pieces(welded: torch.Tensor, n_vertices: int) -> torch.Tensor:
    r"""The connected piece of each cell of the welded cells ``welded`` ``(F, d)``
    (vertex indices after :func:`_weld`), numbered from 0 in the order of their least
    welded vertex."""
    with torch.no_grad():
        pairs = torch.cat([torch.stack([welded[:, 0], welded[:, k]], 1) for k in range(1, welded.shape[1])])
        label = vectorized_connected_components(pairs, n_vertices)
        return torch.unique(label[welded[:, 0]], return_inverse=True)[1]


def _ball_cap(t: torch.Tensor, n: int) -> torch.Tensor:
    r"""The share of the unit ball in ``n`` (2 or 3) dimensions beyond a plane at
    distance ``t`` from its centre, for ``|t| < 1``."""
    if n == 3:
        x = (1 - t) / 2
        return x * x * (3 - 2 * x)
    return (torch.acos(t) - t * (1 - t * t).sqrt()) / math.pi


def _blend_pieces(distance, direction, tied, d_k, u_k, pq, pp, nearest):
    r"""The smooth direction: a blend over the connected pieces of the surface near
    each query's distance, so that it is continuous across the medial surfaces between
    pieces (between two separate surfaces, as two bodies or a body and an enclosing
    wall), where the nearest piece changes. The terms are ``direction`` ``(Q, d)``, each query's own from its
    closest point (``tied`` at a closest-feature tie, ``(Q,)``), and ``u_k`` ``(P,
    d)``, each (query ``pq``, piece ``pp``) pair's from that piece's closest point;
    ``nearest`` is the piece of each query's closest cell. The blended direction
    ``(Q, d)``, in ``direction``'s dtype.

    The pieces are the connected components of the surface after coincident vertices
    are welded (:func:`_weld`, :func:`_welded_pieces`), so two cells sharing a vertex
    position are in one piece whatever mesh or boundary condition they come from.
    With :math:`d = |\text{distance}|` the exact unsigned distance, and for each piece
    :math:`k` its exact distance :math:`d_k`, weight :math:`w_k` and term :math:`u_k`,

    .. math::

        u_s = \frac{\sum_k w_k u_k}{\sum_k w_k}.

    A piece weighs its share of the largest empty ball around the query, of radius
    :math:`d`, against the nearest piece, as if the two were opposed planes. That
    ball is the one length the geometry gives the query, so the share needs no
    constant. Two opposed planes at distances :math:`d` and :math:`d_k` tie halfway
    between them, at :math:`t_k d` from the query with :math:`t_k = (d_k - d) / (2
    d)`, and split the ball there. With :math:`c_n(t)` the share of the unit ball in
    the queries' :math:`n` dimensions beyond a plane at distance :math:`t` from its
    centre (:math:`c_3(t) = 3 x^2 - 2 x^3` with :math:`x = (1 - t) / 2`, and
    :math:`c_2(t) = (\arccos t - t \sqrt{1 - t^2}) / \pi`),

    .. math::

        w_k = \frac{c_n(t_k)}{c_n(-t_k)},

    the odds of the piece's share, so that two pieces split the ball as the two planes
    do. The nearest piece weighs 1, and a piece weighs while its tie enters the ball,
    :math:`d_k < 3 d` (:data:`_BALL_SHARE_BAND`): the support follows from the ball.
    With three or more pieces the weights are the two-piece odds normalized together
    (Luce's choice rule), an assumption rather than a three-piece share of the ball.
    The weights are :math:`C^1` at the edge of the support (:math:`C^{1,1}` in three
    dimensions), so the direction has no kink there.

    Each weight is continuous in :math:`x` and zero beyond the support, so
    :math:`u_s` is continuous wherever :math:`d > 0` and the terms are, except across
    the medial surfaces of a single piece (a connected box's corner bisectors, a
    symmetric body's own mid-plane, a concave crease), where it is that piece's term and
    jumps as that does: a known limit. Each weight reads :math:`d`, the least of the
    :math:`d_k`, so :math:`u_s` has a kink where the nearest piece switches while a
    third piece weighs. It is left unnormalized: :math:`|u_s| \le 1`, zero at a
    symmetric tie between pieces. Where only one piece lies within the support it is
    the query's own term, bitwise; so it is on the surface (:math:`d = 0`). It is
    differentiable through each piece's distance and term and through :math:`d`.

    The nearest piece's :math:`d_k` and :math:`u_k` are the query's own, except at a
    tie between pieces, where each piece takes its own closest point. The pairs are
    those of :func:`_closest_features` (:func:`_closest_candidates_impl`: each
    piece's nearest cell within the support, from the queries' one search). The sums
    run in a fixed order (the nearest piece's term, then the pieces in order), so the
    result does not depend on the device's scheduling. A piece within the rounding of
    the float32 traversal of the support's edge may be left out, where its weight is
    below that rounding's order."""
    d = distance.abs().to(torch.float64)
    d_q = d[pq]
    t = (d_k.abs().to(d.dtype) - d_q) / (_BALL_SHARE_BAND * torch.where(d_q > 0, d_q, 1.0))
    ### (t is 1, the ball's edge, at the support's edge, and is held inside the ball
    ### where the weight is 0, so that its gradient is finite)
    inside = t < 1
    t = torch.where(inside, t, 0.0)
    n = u_k.shape[-1]
    w = torch.where(inside, _ball_cap(t, n) / _ball_cap(-t, n), 0.0)
    ### (the nearest piece untied takes the query's own term, at excess 0; none on the
    ### surface)
    alone = (d > 0) & ~tied
    keep = (d_q > 0) & ((pp != nearest[pq]) | tied[pq])
    w = torch.where(keep, w, 0.0)
    ### A fixed-order sum per query: its terms in the columns of a dense table, the
    ### nearest piece's first, then the pairs in the order of their pieces.
    rows, inverse, counts = torch.unique_consecutive(pq, return_inverse=True, return_counts=True)
    start = torch.cumsum(counts, 0) - counts
    column = 1 + torch.arange(pq.shape[0], device=pq.device) - start[inverse]
    width = 1 + int(counts.max())
    w_near = alone[rows].to(d.dtype)
    num = torch.zeros(rows.shape[0], width, u_k.shape[1], dtype=d.dtype, device=d.device)
    num = num.index_put((inverse, column), w[:, None] * u_k.to(d.dtype))
    num = num.index_put((torch.arange(rows.shape[0], device=d.device), torch.zeros_like(rows)), w_near[:, None] * direction[rows].to(d.dtype))
    den = torch.zeros(rows.shape[0], width, dtype=d.dtype, device=d.device).index_put((inverse, column), w)
    den = den.index_put((torch.arange(rows.shape[0], device=d.device), torch.zeros_like(rows)), w_near)
    count = alone[rows].long() + torch.zeros(rows.shape[0], width, dtype=torch.long, device=d.device).index_put(
        (inverse, column), (w > 0).long()
    ).sum(1)
    num, den = num.sum(1), den.sum(1)
    u_s = (num / torch.where(den > 0, den, 1.0)[:, None]).to(direction.dtype)
    blended = torch.where((count > 1)[:, None], u_s, direction[rows])
    return direction.index_put((rows,), blended)
