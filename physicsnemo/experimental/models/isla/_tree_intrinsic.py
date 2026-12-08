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

r"""The boundary read's forest (:meth:`~._tree_read.BoundaryForest.build`): one tree
per declared group, split by the cells' own moments, with no frame.

The rule, at every node with more than ``leaf_size`` cells, in float64 about the
group's measure-weighted centroid: with the node's measure :math:`W`, centroid
:math:`\mu`, mean normal :math:`\bar n` and RMS radius :math:`\rho = \sqrt{\operatorname{tr}
C_{xx}}`, the cells go right when :math:`y \cdot v > 0`, else left, where :math:`y = (x -
\mu, \rho (n - \bar n))` and :math:`v` is the top eigenvector of the
measure-weighted covariance :math:`C_{yy}` of :math:`y`: a unit chord of the normals
weighs as much as the node's RMS radius, whatever the read's angle :math:`\theta`,
which only admits (below), so one tree serves every angle. The weight
:math:`\rho` is the one the read's admission asks of the split at :math:`\theta = 1`
(:math:`\rho / \theta` there, to first order about a coherent node); at other angles
the trees stay valid, at more pairs than that angle's weight would read. Each side
keeps its cells' order, and a node whose split leaves a side empty is a leaf.

Every node is bounded by two shapes of its own: the sphere about :math:`\mu` through
its farthest cell (radius :math:`R`), and the box of its cells in its own frame
:math:`\hat a_0 = \bar n / |\bar n|`, :math:`\hat a_1` the position part of its split
rule's axis (at a leaf too) off :math:`\hat a_0`, :math:`\hat a_2 = \hat a_0 \times \hat
a_1`, each zero where its vector is exactly zero (its slab is then all of space, so
the box has no finite diagonal). A point at distance :math:`r` from the node, the
larger of its distances to the sphere and to the box, may read it as one cell when
:math:`(D / r)^2 + c^2 < \theta^2` with :math:`c^2 = 2 (1 - |\bar n|)` and :math:`D =
\min(\text{the box's diagonal}, 2 R)`: the walk's test :math:`\theta r > D_\mathrm{eff}
= \theta D / \sqrt{\theta^2 - c^2}` (infinite where :math:`c \ge \theta`, so at
:math:`\theta = 0` no node is read as one and the read is exact), in float32 with
a certified margin (:func:`_box_far`). Any orthonormal frame gives a valid box, so the
certificate does not depend on the frame; the node's own frame makes it equivariant.

The rule commutes with rotations, reflections and translations of the cells and with
a rescale of their measures, away from its limits: a tied top eigenvalue, or cells on
a split plane, which rounding then decides. A node of zero measure has no centroid:
its virtual cell's centre and mean normal are zero, as :func:`intrinsic_structure`
makes them, it does not split, and no point reads it as one cell (its table's centre is
NaN, so no admission test holds).

The build is level-synchronous in Warp, with one host read per level. The level's
cells stay in their nodes' order, so each node's cells are contiguous. A node's sums
come from threads that each add up to ``_CHUNK`` consecutive cells, in order, and from
rounds that add up to ``_CHUNK`` consecutive partial sums, in order, until one is
left: a fixed order, with no atomic addition and no prefix sum of floating-point
values, so a build is bitwise reproducible on a device and its sums do not cancel
(the counts of the partition are exact integer prefix sums and atomics). CPU and CUDA
round some sums otherwise, so at a tie (cells exactly on a split plane, a tied top
eigenvalue) their trees can differ. Two passes give a node's
moments: the first moments, then the centred second moments :math:`C_{xx}`,
:math:`C_{xn}`, :math:`C_{nn}` (and the radius), from which :math:`C_{yy}` is
assembled. Cyclic Jacobi in float32 gives the span of its top two eigenvectors, a
float64 Rayleigh-Ritz step on it the top one, and two steps of Rayleigh-quotient
inverse iteration in float64 refine it (:func:`_top_eigenvector`).
The launches are recorded once per build and replayed level by level, on buffers
that seldom grow. Where Warp cannot build the module or replay its launches, the
build, the walk and the launches fall back to their references with one warning
(:mod:`._fallback`): the torch build (:func:`_build_reference`), the torch walk
(:func:`_box_pairs_reference`) and plain launches. A tree deeper than the walk's stack
has the torch walk walk it, with one warning on CUDA. In two dimensions the cells are
embedded in three, with a zero third coordinate, which changes no split.

A node's moments, axis and frame are a function of its cells in their order alone,
whatever the leaf size, and the stop is a count: so the tree at one leaf size is the
tree at a smaller one truncated at its nodes of at most that many cells.
"""

from typing import Any

import torch
import torch.nn.functional as F
import warp as wp

from physicsnemo.core.function_spec import FunctionSpec
from physicsnemo.experimental.models.isla import _fallback
from physicsnemo.mesh.spatial._point_walk_warp import _target_ranges  # an in-repo helper of the mesh walk
from physicsnemo.mesh.utilities._scan import group_prefix_sums

#: A Warp array holds fewer than this many entries.
WARP_MAX_ELEMENTS = 2**31
#: torch's CUDA sort refuses this many elements or more.
CUDA_SORT_MAX_ELEMENTS = 2**31

#: Cells (or partial sums) one thread adds up, in order. It sets the sums' order, and
#: so their rounding, never what they sum.
_CHUNK = 32
#: A bound on the Jacobi sweeps of the float32 seed. Cyclic Jacobi converges
#: quadratically: a 6 x 6 matrix takes a few sweeps to float32 precision, far below
#: the bound.
_JACOBI_SWEEPS = 32
#: The relative size below which an off-diagonal entry is zero to working precision
#: in the float32 Jacobi seed (Demmel and Veselic's test, ``|a_pq| <= eps sqrt(|a_pp
#: a_qq|)``).
_EPS32 = 2.0**-23
#: Float64's machine epsilon: an exact zero pivot of inverse iteration on the trace-one
#: matrix becomes this (Wilkinson's rule).
_EPS64 = 2.0**-52

_mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
_mat66f = wp.types.matrix(shape=(6, 6), dtype=wp.float32)
_vec6 = wp.types.vector(length=6, dtype=wp.float64)
_vec21 = wp.types.vector(length=21, dtype=wp.float64)
_N1 = 7  # first moments: W, sum w x, sum w n
_N2 = 22  # centred second moments: C_xx (6), C_xn (9), C_nn (6), and the largest |x - mu|^2
### (the walk's certified margin (_box_far) assumes IEEE square roots in this module's
### kernels: Warp's default, pinned)
wp.set_module_options({"fast_math": False})


@wp.func
def _owner(first: wp.array(dtype=wp.int32), n: int, c: int):
    """The segment ``s`` with ``first[s] <= c < first[s + 1]`` of the ``n + 1``
    non-decreasing offsets ``first`` (empty segments never own)."""
    lo = int(0)
    hi = n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if first[mid] <= c:
            lo = mid
        else:
            hi = mid
    return lo


@wp.func
def _chunks(count: int):
    """The chunks of a node of ``count`` cells: none for one cell."""
    k = int(0)
    if count > 1:
        k = (count + _CHUNK - 1) // _CHUNK
    return k


@wp.func
def _rotation(app: Any, aqq: Any, apq: Any):
    """The tangent of the Jacobi rotation that zeroes the nonzero ``apq`` of the
    symmetric 2 x 2 ``[[app, apq], [apq, aqq]]`` (Rutishauser's form, without overflow
    in theta^2)."""
    one = type(apq)(1.0)
    th = type(apq)(0.5) * (aqq - app) / apq
    at = wp.abs(th)
    root = wp.sqrt(one + th * th)
    if at > one:
        ith = one / th
        root = at * wp.sqrt(one + ith * ith)
    t = one / (at + root)
    if th < type(apq)(0.0):
        t = -t
    return t


@wp.func
def _jacobi(a: Any, v: Any, eps: Any):
    """Cyclic Jacobi sweeps on the symmetric 6 x 6 ``a``, the rotations applied to the
    columns of ``v`` too, until a sweep finds every off-diagonal entry zero to the
    relative precision ``eps`` (Demmel and Veselic's test, ``a_pq^2 <= eps^2 |a_pp
    a_qq|``). Returns the diagonalized ``a`` and the rotated ``v``."""
    zero = type(eps)(0.0)
    one = type(eps)(1.0)
    for _sweep in range(_JACOBI_SWEEPS):
        rotated = int(0)
        ### Constant loops, unrolled, so the matrices stay in registers.
        for p in range(6):
            for q in range(6):
                if q > p:
                    apq = a[p, q]
                    app = a[p, p]
                    aqq = a[q, q]
                    if apq * apq > eps * eps * wp.abs(app * aqq):
                        rotated = 1
                        t = _rotation(app, aqq, apq)
                        c = one / wp.sqrt(one + t * t)
                        s = t * c
                        tau = s / (one + c)
                        a[p, p] = app - t * apq
                        a[q, q] = aqq + t * apq
                        a[p, q] = zero
                        a[q, p] = zero
                        for r in range(6):
                            if r != p and r != q:
                                g = a[r, p]
                                h = a[r, q]
                                a[r, p] = g - s * (h + g * tau)
                                a[r, q] = h + s * (g - h * tau)
                                a[p, r] = a[r, p]
                                a[q, r] = a[r, q]
                        for r in range(6):
                            g = v[r, p]
                            h = v[r, q]
                            v[r, p] = g - s * (h + g * tau)
                            v[r, q] = h + s * (g - h * tau)
        if rotated == 0:
            break
    return a, v


@wp.func
def _top_eigenvector(a: _mat66):
    """The eigenvector of the largest eigenvalue of the symmetric positive semidefinite
    ``a``. Cyclic Jacobi in float32 on ``a`` scaled by its trace gives a basis that
    nearly diagonalizes it; its columns of the two largest diagonal entries (the lowest
    index first among equal ones), orthonormalized in float64, span the top eigenvector
    to float32 precision even where the top two eigenvalues are closer than float32
    resolves. A float64 Rayleigh-Ritz step (the Jacobi rotation of the 2 x 2) picks the
    top one in that span, and two
    steps of Rayleigh-quotient inverse iteration in float64 on ``a / tr(a)`` (scale-free)
    refine it, ``u <- (a - lambda I)^{-1} u / |.|`` with ``lambda = u^T a u``, by
    Gaussian elimination with partial pivoting; then the Ritz vector's sign. Each step's
    error is about the cube of the last one's over the eigengap, so the seed's ends at
    float64 rounding. An exact zero pivot (``lambda`` an eigenvalue to rounding) is
    replaced by ``eps``, the trace-one matrix's ``eps tr``, as inverse iteration needs
    (Wilkinson): the step then returns that eigenvector.
    The limit: where the third eigenvalue too lies within float32's resolution of the
    top (a relative gap below about 1e-5), the result is a unit vector of the three's
    eigenspace that float32 rounding picks."""
    tr = wp.trace(a)
    scale = wp.float64(1.0)
    if tr > wp.float64(0.0):
        scale = wp.float64(1.0) / tr
    af = _mat66f()
    for p in range(6):
        for q in range(6):
            af[p, q] = wp.float32(a[p, q] * scale)
    af, vf = _jacobi(af, wp.identity(n=6, dtype=wp.float32), wp.float32(_EPS32))
    k = int(0)
    for i in range(1, 6):
        if af[i, i] > af[k, k]:
            k = i
    k2 = int(0)
    if k == 0:
        k2 = 1
    for i in range(6):
        if i != k and af[i, i] > af[k2, k2]:
            k2 = i
    v1 = _vec6()
    v2 = _vec6()
    for r in range(6):
        v1[r] = wp.float64(vf[r, k])
        v2[r] = wp.float64(vf[r, k2])
    v1 = v1 / wp.sqrt(wp.dot(v1, v1))
    v2 = v2 - wp.dot(v1, v2) * v1
    v2 = v2 / wp.sqrt(wp.dot(v2, v2))
    ### The top eigenvector of a's 2 x 2 Rayleigh quotient on the span, by the Jacobi
    ### rotation that diagonalizes it (as in _jacobi: no transcendental function, whose
    ### last bit differs between libms).
    av2 = a @ v2
    b11 = wp.dot(v1, a @ v1)
    b22 = wp.dot(v2, av2)
    b12 = wp.dot(v1, av2)
    tn = wp.float64(0.0)
    if b12 != wp.float64(0.0):
        tn = _rotation(b11, b22, b12)
    cs = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + tn * tn)
    sn = tn * cs
    u = cs * v1 - sn * v2
    if b22 + tn * b12 > b11 - tn * b12:
        u = sn * v1 + cs * v2
    seed = u
    a1 = a * scale
    for _it in range(2):
        lam = wp.dot(u, a1 @ u)
        m = a1
        for r in range(6):
            m[r, r] = m[r, r] - lam
        b = u
        for c in range(6):
            ### Partial pivoting over rows c..5 (unrolled: constant bounds).
            piv = c
            big = wp.abs(m[c, c])
            for r in range(6):
                if r > c and wp.abs(m[r, c]) > big:
                    big = wp.abs(m[r, c])
                    piv = r
            if piv != c:
                for j in range(6):
                    t = m[c, j]
                    m[c, j] = m[piv, j]
                    m[piv, j] = t
                t = b[c]
                b[c] = b[piv]
                b[piv] = t
            if big == wp.float64(0.0):
                m[c, c] = wp.float64(_EPS64)
            for r in range(6):
                if r > c:
                    f = m[r, c] / m[c, c]
                    for j in range(6):
                        if j >= c:
                            m[r, j] = m[r, j] - f * m[c, j]
                    b[r] = b[r] - f * b[c]
        w = _vec6()
        for ii in range(6):
            i = 5 - ii
            acc = b[i]
            for j in range(6):
                if j > i:
                    acc = acc - m[i, j] * w[j]
            w[i] = acc / m[i, i]
        u = w / wp.sqrt(wp.dot(w, w))
    ### The Ritz vector's sign: once u is exact to rounding, lambda may pass the top
    ### eigenvalue by an ulp and a step flip its sign.
    if wp.dot(u, seed) < wp.float64(0.0):
        u = -u
    return u


@wp.kernel(enable_backward=False)
def _first_moments(
    x: wp.array(dtype=wp.vec3d),
    nrm: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.float64),
    node: wp.array2d(dtype=wp.int32),
    cf: wp.array(dtype=wp.int32),
    n_nodes: int,
    out: wp.array2d(dtype=wp.float64),
):
    """Chunk ``c``'s partial sums of ``w``, ``w x`` and ``w n``."""
    c = wp.tid()
    s = _owner(cf, n_nodes, c)
    a = node[2, s] + (c - cf[s]) * _CHUNK
    b = wp.min(a + _CHUNK, node[2, s] + node[1, s])
    sw = wp.float64(0.0)
    sx = wp.vec3d()
    sn = wp.vec3d()
    for i in range(a, b):
        wi = w[i]
        sw += wi
        sx += wi * x[i]
        sn += wi * nrm[i]
    out[c, 0] = sw
    for k in range(3):
        out[c, 1 + k] = sx[k]
        out[c, 4 + k] = sn[k]


@wp.kernel(enable_backward=False)
def _second_moments(
    x: wp.array(dtype=wp.vec3d),
    nrm: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.float64),
    node: wp.array2d(dtype=wp.int32),
    cf: wp.array(dtype=wp.int32),
    n_nodes: int,
    sum1: wp.array2d(dtype=wp.float64),
    fin1: wp.array(dtype=wp.int32),
    out: wp.array2d(dtype=wp.float64),
):
    """Chunk ``c``'s partial sums of the centred ``w (x - mu)(x - mu)^T``, ``w (x -
    mu)(n - nbar)^T``, ``w (n - nbar)(n - nbar)^T`` and largest ``|x - mu|^2``."""
    c = wp.tid()
    s = _owner(cf, n_nodes, c)
    a = node[2, s] + (c - cf[s]) * _CHUNK
    b = wp.min(a + _CHUNK, node[2, s] + node[1, s])
    r = fin1[s]
    big_w = sum1[r, 0]
    mu = wp.vec3d(sum1[r, 1], sum1[r, 2], sum1[r, 3]) / big_w
    nb = wp.vec3d(sum1[r, 4], sum1[r, 5], sum1[r, 6]) / big_w
    m = _vec21()
    r2 = wp.float64(0.0)
    for i in range(a, b):
        wi = w[i]
        xc = x[i] - mu
        nc = nrm[i] - nb
        wx = wi * xc
        wn = wi * nc
        j = int(0)
        for p in range(3):
            for q in range(3):
                if q >= p:
                    m[j] += wx[p] * xc[q]
                    m[15 + j] += wn[p] * nc[q]
                    j += 1
                m[6 + 3 * p + q] += wx[p] * nc[q]
        r2 = wp.max(r2, wp.dot(xc, xc))
    for j in range(21):
        out[c, j] = m[j]
    out[c, 21] = r2


@wp.kernel(enable_backward=False)
def _round_chunks(cf: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    """Node ``s``'s chunks in the next round: one per ``_CHUNK`` of its rows."""
    s = wp.tid()
    out[s] = (cf[s + 1] - cf[s] + _CHUNK - 1) // _CHUNK


@wp.kernel(enable_backward=False)
def _combine(
    src: wp.array2d(dtype=wp.float64),
    cf_in: wp.array(dtype=wp.int32),
    cf_out: wp.array(dtype=wp.int32),
    n_nodes: int,
    n_sum: int,
    n_cols: int,
    dst: wp.array2d(dtype=wp.float64),
):
    """Row ``c`` of the next round: the sums (the first ``n_sum`` columns) and maxima
    (the rest) of up to ``_CHUNK`` consecutive rows of one node."""
    c = wp.tid()
    if c >= cf_out[n_nodes]:
        return
    s = _owner(cf_out, n_nodes, c)
    a = cf_in[s] + (c - cf_out[s]) * _CHUNK
    b = wp.min(a + _CHUNK, cf_in[s + 1])
    for j in range(n_cols):
        acc = src[a, j]
        for i in range(a + 1, b):
            if j < n_sum:
                acc += src[i, j]
            else:
                acc = wp.max(acc, src[i, j])
        dst[c, j] = acc


@wp.kernel(enable_backward=False)
def _nodes(
    x: wp.array(dtype=wp.vec3d),
    nrm: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.float64),
    node: wp.array2d(dtype=wp.int32),
    sum1: wp.array2d(dtype=wp.float64),
    fin1: wp.array(dtype=wp.int32),
    sum2: wp.array2d(dtype=wp.float64),
    fin2: wp.array(dtype=wp.int32),
    base: int,
    stats: wp.array2d(dtype=wp.float64),
    rows: wp.array2d(dtype=wp.int32),
    left: wp.array(dtype=wp.int32),
    axis: wp.array2d(dtype=wp.float64),
):
    """Node ``s`` (``base + s`` in the tables): its first position and count
    (``rows``), measure, centroid, mean normal and sphere radius (``stats``, here at a
    node of one cell) and, at a node of more than one cell, its axis ``v`` and normal
    scale ``rho`` (``axis``): each a function of the node's cells in their
    order alone, whatever the leaf size, so a tree built at one leaf size is the tree
    of a smaller one truncated."""
    s = wp.tid()
    count = node[1, s]
    g = base + s
    rows[0, g] = node[0, s]
    rows[1, g] = count
    left[g] = -1
    big_w = wp.float64(0.0)
    mu = wp.vec3d()
    nb = wp.vec3d()
    r2 = wp.float64(0.0)
    if count <= 1:
        a = node[2, s]
        sx = wp.vec3d()
        sn = wp.vec3d()
        for i in range(a, a + count):
            wi = w[i]
            big_w += wi
            sx += wi * x[i]
            sn += wi * nrm[i]
        mu = sx / big_w
        nb = sn / big_w
        for i in range(a, a + count):
            xc = x[i] - mu
            r2 = wp.max(r2, wp.dot(xc, xc))
    else:
        r = fin1[s]
        big_w = sum1[r, 0]
        mu = wp.vec3d(sum1[r, 1], sum1[r, 2], sum1[r, 3]) / big_w
        nb = wp.vec3d(sum1[r, 4], sum1[r, 5], sum1[r, 6]) / big_w
        q = fin2[s]
        r2 = sum2[q, 21]
        sc = wp.sqrt((sum2[q, 0] + sum2[q, 3] + sum2[q, 5]) / big_w)
        m = _mat66()
        j = int(0)
        for p in range(3):
            for k in range(3):
                if k >= p:
                    m[p, k] = sum2[q, j] / big_w
                    m[k, p] = m[p, k]
                    m[3 + p, 3 + k] = sc * sc * (sum2[q, 15 + j] / big_w)
                    m[3 + k, 3 + p] = m[3 + p, 3 + k]
                    j += 1
        for p in range(3):
            for k in range(3):
                m[p, 3 + k] = sc * (sum2[q, 6 + 3 * p + k] / big_w)
                m[3 + k, p] = m[p, 3 + k]
        v = _top_eigenvector(m)
        for k in range(6):
            axis[s, k] = v[k]
        axis[s, 6] = sc
    stats[g, 0] = big_w
    for k in range(3):
        stats[g, 1 + k] = mu[k]
        stats[g, 4 + k] = nb[k]
    stats[g, 7] = wp.sqrt(r2)


@wp.kernel(enable_backward=False)
def _node_frames(
    node: wp.array2d(dtype=wp.int32),
    base: int,
    stats: wp.array2d(dtype=wp.float64),
    axis: wp.array2d(dtype=wp.float64),
    frames: wp.array2d(dtype=wp.float64),
    blo: wp.array2d(dtype=wp.float64),
    bhi: wp.array2d(dtype=wp.float64),
):
    """Node ``s``'s own frame (``frames[base + s]``, rows ``e0``, ``e1``, ``e2``): ``e0``
    its mean normal's direction, ``e1`` the position part of its split axis off ``e0``
    (by two Gram-Schmidt passes, so the rows are orthonormal to rounding however close
    the axis lies to ``e0``), ``e2 = e0 x e1``, each zero where its vector is exactly
    zero (a node of one cell has no axis); and its box set empty for
    :func:`_box_extent`."""
    s = wp.tid()
    g = base + s
    nb = wp.vec3d(stats[g, 4], stats[g, 5], stats[g, 6])
    ln = wp.length(nb)
    e0 = wp.vec3d()
    if ln > wp.float64(0.0):
        e0 = nb / ln
    e1 = wp.vec3d()
    if node[1, s] > 1:
        e1 = wp.vec3d(axis[s, 0], axis[s, 1], axis[s, 2])
    for _pass in range(2):
        e1 = e1 - wp.dot(e1, e0) * e0
        l1 = wp.length(e1)
        if l1 > wp.float64(0.0):
            e1 = e1 / l1
    e2 = wp.cross(e0, e1)
    for k in range(3):
        frames[g, k] = e0[k]
        frames[g, 3 + k] = e1[k]
        frames[g, 6 + k] = e2[k]
        blo[g, k] = wp.float64(wp.inf)
        bhi[g, k] = -wp.float64(wp.inf)


@wp.kernel(enable_backward=False)
def _box_extent(
    x: wp.array(dtype=wp.vec3d),
    seg: wp.array(dtype=wp.int32),
    base: int,
    stats: wp.array2d(dtype=wp.float64),
    frames: wp.array2d(dtype=wp.float64),
    blo: wp.array2d(dtype=wp.float64),
    bhi: wp.array2d(dtype=wp.float64),
):
    """Cell ``i`` into its node's box, its offset from the node's centroid projected on
    the node's frame (atomic minima and maxima, whose result does not depend on their
    order, so the build stays deterministic)."""
    i = wp.tid()
    g = base + seg[i]
    d = x[i] - wp.vec3d(stats[g, 1], stats[g, 2], stats[g, 3])
    for k in range(3):
        e = wp.vec3d(frames[g, 3 * k], frames[g, 3 * k + 1], frames[g, 3 * k + 2])
        p = wp.dot(d, e)
        wp.atomic_min(blo, g, k, p)
        wp.atomic_max(bhi, g, k, p)


@wp.kernel(enable_backward=False)
def _sides(
    x: wp.array(dtype=wp.vec3d),
    nrm: wp.array(dtype=wp.vec3d),
    seg: wp.array(dtype=wp.int32),
    node: wp.array2d(dtype=wp.int32),
    leaf: int,
    base: int,
    stats: wp.array2d(dtype=wp.float64),
    axis: wp.array2d(dtype=wp.float64),
    side: wp.array(dtype=wp.int32),
):
    """Cell ``i``'s side: 1 when ``y . v > 0`` at a node to split, else 0."""
    i = wp.tid()
    s = seg[i]
    k = int(0)
    if node[1, s] > leaf:
        g = base + s
        mu = wp.vec3d(stats[g, 1], stats[g, 2], stats[g, 3])
        nb = wp.vec3d(stats[g, 4], stats[g, 5], stats[g, 6])
        vx = wp.vec3d(axis[s, 0], axis[s, 1], axis[s, 2])
        vn = wp.vec3d(axis[s, 3], axis[s, 4], axis[s, 5])
        p = wp.dot(x[i] - mu, vx) + wp.dot(axis[s, 6] * (nrm[i] - nb), vn)
        if p > wp.float64(0.0):
            k = 1
    side[i] = k


@wp.kernel(enable_backward=False)
def _children(
    node: wp.array2d(dtype=wp.int32),
    cs: wp.array(dtype=wp.int32),
    leaf: int,
    flags: wp.array2d(dtype=wp.int32),
    totals: wp.array(dtype=wp.int32),
):
    """Node ``s``'s split, from the prefix sums ``cs`` of the sides: ``flags[:, s]``
    holds whether it splits, its children's cells in the next level (zero when it
    does not) and its left side's count; ``totals`` gathers (integer atomics) the
    splits, the children's cells and chunks, and the largest child."""
    s = wp.tid()
    count = node[1, s]
    first = node[2, s]
    n_right = cs[first + count] - cs[first]
    n_left = count - n_right
    split = int(0)
    if count > leaf and n_left > 0 and n_right > 0:
        split = 1
        wp.atomic_add(totals, 0, 1)
        wp.atomic_add(totals, 1, count)
        wp.atomic_add(totals, 2, _chunks(n_left) + _chunks(n_right))
        wp.atomic_max(totals, 3, wp.max(n_left, n_right))
        flags[1, s] = count
    else:
        flags[1, s] = 0
    flags[0, s] = split
    flags[2, s] = n_left


@wp.kernel(enable_backward=False)
def _scatter(
    x: wp.array(dtype=wp.vec3d),
    nrm: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.float64),
    cell: wp.array(dtype=wp.int32),
    seg: wp.array(dtype=wp.int32),
    side: wp.array(dtype=wp.int32),
    cs: wp.array(dtype=wp.int32),
    node: wp.array2d(dtype=wp.int32),
    flags: wp.array2d(dtype=wp.int32),
    csum: wp.array2d(dtype=wp.int32),
    base: int,
    next_base: int,
    x2: wp.array(dtype=wp.vec3d),
    nrm2: wp.array(dtype=wp.vec3d),
    w2: wp.array(dtype=wp.float64),
    cell2: wp.array(dtype=wp.int32),
    seg2: wp.array(dtype=wp.int32),
    perm: wp.array(dtype=wp.int32),
    child: wp.array2d(dtype=wp.int32),
    left: wp.array(dtype=wp.int32),
):
    """Cell ``i`` to its side's place in the next level (left cells first, each side
    in order) or, when its node does not split, to its final place; a node's first
    cell writes its children (start, count, first place, chunks), the left child
    first."""
    i = wp.tid()
    s = seg[i]
    first = node[2, s]
    off = i - first
    if flags[0, s] == 1:
        n_left = flags[2, s]
        n_right = node[1, s] - n_left
        place = csum[1, s]
        k = 2 * csum[0, s]
        rr = cs[i] - cs[first]
        d = place + off - rr
        if side[i] == 1:
            d = place + n_left + rr
        x2[d] = x[i]
        nrm2[d] = nrm[i]
        w2[d] = w[i]
        cell2[d] = cell[i]
        seg2[d] = k + side[i]
        if off == 0:
            child[0, k] = node[0, s]
            child[1, k] = n_left
            child[2, k] = place
            child[3, k] = _chunks(n_left)
            child[0, k + 1] = node[0, s] + n_left
            child[1, k + 1] = n_right
            child[2, k + 1] = place + n_left
            child[3, k + 1] = _chunks(n_right)
            left[base + s] = next_base + k
    else:
        perm[node[0, s] + off] = cell[i]


class _Buffers:
    r"""Device buffers that only grow (to at least twice their size), each with its
    Warp view, made again only when it grows: so a level makes no new view and
    replays its recorded launches. A buffer starts at its ``reserve``, so it seldom
    grows."""

    def __init__(self, device):
        self.device = device
        self.t, self.w = {}, {}

    def __call__(self, name, size, shape, dtype, wtype, zero=False, keep=False, reserve=0):
        r"""Buffer ``name`` of ``shape`` with ``-1`` for an extent of at least ``size``;
        ``zero`` fills a new buffer with zeros, ``keep`` copies the old one in."""
        old = self.t.get(name)
        axis = shape.index(-1)
        if old is None or old.shape[axis] < size:
            n = max(size, 2 * old.shape[axis] if old is not None else reserve, 1)
            full = tuple(n if e == -1 else e for e in shape)
            t = (torch.zeros if zero else torch.empty)(full, dtype=dtype, device=self.device)
            if keep and old is not None:
                t.narrow(axis, 0, old.shape[axis]).copy_(old)
            self.t[name], self.w[name] = t, wp.from_torch(t, dtype=wtype)
        return self.t[name], self.w[name]


def _offsets(counts: torch.Tensor, out: torch.Tensor) -> None:
    r"""The exclusive prefix sums of int32 ``counts`` ``(S,)`` into ``out[: S + 1]``,
    whose first entry is zero."""
    torch.cumsum(counts, 0, dtype=counts.dtype, out=out[1 : counts.shape[0] + 1])


def _build(x, n, w, cell, seg, bounds, leaf_size):
    r""":func:`_build_warp`, or :func:`_build_reference` where Warp cannot build it
    (:mod:`._fallback`)."""
    return _fallback.run(
        "intrinsic tree build",
        lambda: _build_warp(x, n, w, cell, seg, bounds, leaf_size),
        lambda: _build_reference(x, n, w, cell, seg, bounds, leaf_size),
    )


def _build_warp(x, n, w, cell, seg, bounds, leaf_size):
    r"""The level-synchronous build over the working cells ``x``, ``n`` ``(N, 3)``,
    ``w`` ``(N,)`` float64, ``cell`` ``(N,)`` int32 (each cell's index) and ``seg``
    ``(N,)`` int32 (each cell's group), the groups laid end to end at the host offsets
    ``bounds``. Returns the cells in forest order and the nodes, level by level (each
    level's nodes in position order): their first positions and counts ``(2, M)`` int32,
    stats ``(M, 8)`` float64 (measure, centroid, mean normal, radius), left children
    (-1 at a leaf) ``(M,)`` int32, and the internal nodes per level.

    The positions put each node's left child first.

    Also each node's own frame ``(M, 9)`` (rows ``e0``, ``e1``, ``e2``:
    :func:`_node_frames`) and the extents ``(M, 3)`` twice (least and greatest) of its
    cells' offsets from its centroid along them (:func:`_box_extent`), level by level
    as the stats. The inputs are the build's first work buffers: it writes over them."""
    device = x.device
    n_cells = x.shape[0]
    i32, f64 = torch.int32, torch.float64
    wp_device, stream = FunctionSpec.warp_launch_context(x)
    work = [(x, n, w, cell, seg), tuple(torch.empty_like(t) for t in (x, n, w, cell, seg))]
    side = torch.empty(n_cells, dtype=i32, device=device)
    cs = torch.zeros(n_cells + 1, dtype=i32, device=device)
    perm = torch.empty(n_cells, dtype=i32, device=device)
    totals = torch.empty(4, dtype=i32, device=device)
    buf = _Buffers(device)
    recorded = {}
    ### Reserves: a level holds at most a node per cell, but seldom a quarter that
    ### many; the forest fewer than two nodes per cell (binary trees over the cells),
    ### so its tables never grow (a growth copies them); a level's chunks one per
    ### _CHUNK cells and per node of more than one cell, its rounds' rows fewer.
    per_level, per_forest = n_cells // 4 + len(bounds), 2 * n_cells
    per_chunk = n_cells // _CHUNK + n_cells // 2 + len(bounds)
    ### The roots: one per group, with their chunks.
    sizes = [b - a for a, b in zip(bounds, bounds[1:])]
    chunk = lambda c: (c + _CHUNK - 1) // _CHUNK if c > 1 else 0  # noqa: E731
    roots = torch.tensor([bounds[:-1], sizes, bounds[:-1], [chunk(c) for c in sizes]], dtype=i32, device=device)
    n_nodes, n_live, n_chunks, largest = len(sizes), n_cells, sum(chunk(c) for c in sizes), max(sizes)
    internal = []
    base = 0
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()

        def launch(kernel, dim, *inputs):
            r"""``kernel`` over ``dim`` threads, from its launch recorded with these
            arrays, its scalars set again where they changed; a plain launch where
            Warp's launch record cannot be made or replayed (:mod:`._fallback`)."""
            if not dim:
                return

            def replayed():
                key = (kernel, *(id(a) for a in inputs if isinstance(a, wp.array)))
                cmd, args = recorded.get(key, (None, None))
                if cmd is None:
                    cmd = wp.launch(
                        kernel, dim=dim, inputs=list(inputs), device=wp_device, stream=stream, record_cmd=True
                    )
                    recorded[key] = cmd, list(inputs)
                else:
                    for k, a in enumerate(inputs):
                        if not isinstance(a, wp.array) and a != args[k]:
                            cmd.set_param_at_index(k, a)
                            args[k] = a
                    cmd.set_dim(dim)
                cmd.launch(stream)

            _fallback.replay(
                replayed, lambda: wp.launch(kernel, dim=dim, inputs=list(inputs), device=wp_device, stream=stream)
            )

        wtypes = (wp.vec3d, wp.vec3d, wp.float64, wp.int32, wp.int32)
        bufs = [tuple(wp.from_torch(t, dtype=k) for t, k in zip(b, wtypes)) for b in work]
        side_w, cs_w, perm_w, totals_w = (wp.from_torch(t) for t in (side, cs, perm, totals))
        node_t, node_w = buf("node0", n_nodes, (4, -1), i32, wp.int32, reserve=per_level)
        node_t[:, :n_nodes] = roots
        level = 0
        while n_nodes:
            x_w, n_w, w_w, c_w, s_w = bufs[level % 2]
            stats_w = buf("stats", base + n_nodes, (-1, 8), f64, wp.float64, keep=True, reserve=per_forest)[1]
            rows_w = buf("rows", base + n_nodes, (2, -1), i32, wp.int32, keep=True, reserve=per_forest)[1]
            left_w = buf("left", base + n_nodes, (-1,), i32, wp.int32, keep=True, reserve=per_forest)[1]
            ### Each node's sums: chunks of its cells, then rounds of chunks of chunks
            ### until one is left. A round's rows are at most its launch's bound; the
            ### threads past them stop.
            cf_t, cf_w = buf("cf0", n_nodes + 1, (-1,), i32, wp.int32, zero=True, reserve=per_level)
            _offsets(node_t[3, :n_nodes], cf_t)
            cfs, dims, m = [cf_w], [n_chunks], (largest + _CHUNK - 1) // _CHUNK
            while m > 1:
                r = len(cfs)
                k_t, k_w = buf("rk", n_nodes, (-1,), i32, wp.int32, reserve=per_level)
                launch(_round_chunks, n_nodes, cfs[-1], k_w)
                cf_t, cf_w = buf(f"cf{r}", n_nodes + 1, (-1,), i32, wp.int32, zero=True, reserve=per_level)
                _offsets(k_t[:n_nodes], cf_t)
                cfs.append(cf_w)
                dims.append(dims[-1] // _CHUNK + n_nodes + 1)
                m = (m + _CHUNK - 1) // _CHUNK
            sums = []
            for kernel, cols, n_sum in ((_first_moments, _N1, _N1), (_second_moments, _N2, _N2 - 1)):
                part = [
                    buf(f"m{cols}_{h}", d, (-1, cols), f64, wp.float64, reserve=per_level if h else per_chunk)[1]
                    for h, d in enumerate(dims[:2])
                ]
                launch(kernel, n_chunks, x_w, n_w, w_w, node_w, cfs[0], n_nodes, *(sums[0] if sums else ()), part[0])
                for r in range(1, len(cfs)):
                    launch(_combine, dims[r], part[(r - 1) % 2], cfs[r - 1], cfs[r], n_nodes, n_sum, cols, part[r % 2])
                sums.append((part[(len(cfs) - 1) % 2], cfs[-1]))
            axis_w = buf("axis", n_nodes, (-1, 7), f64, wp.float64, reserve=per_level)[1]
            (s1, f1), (s2, f2) = sums
            launch(
                _nodes, n_nodes, x_w, n_w, w_w, node_w, s1, f1, s2, f2, base,
                stats_w, rows_w, left_w, axis_w,
            )  # fmt: skip
            frames_w = buf("frames", base + n_nodes, (-1, 9), f64, wp.float64, keep=True, reserve=per_forest)[1]
            blo_w = buf("blo", base + n_nodes, (-1, 3), f64, wp.float64, keep=True, reserve=per_forest)[1]
            bhi_w = buf("bhi", base + n_nodes, (-1, 3), f64, wp.float64, keep=True, reserve=per_forest)[1]
            launch(_node_frames, n_nodes, node_w, base, stats_w, axis_w, frames_w, blo_w, bhi_w)
            launch(_box_extent, n_live, x_w, s_w, base, stats_w, frames_w, blo_w, bhi_w)
            ### The sides, their prefix sums (exact integers), and each node's split.
            launch(_sides, n_live, x_w, n_w, s_w, node_w, leaf_size, base, stats_w, axis_w, side_w)
            torch.cumsum(side[:n_live], 0, dtype=i32, out=cs[1 : n_live + 1])
            flags_t, flags_w = buf("flags", n_nodes, (3, -1), i32, wp.int32, reserve=per_level)
            totals.zero_()
            launch(_children, n_nodes, node_w, cs_w, leaf_size, flags_w, totals_w)
            csum_t, csum_w = buf("csum", n_nodes + 1, (2, -1), i32, wp.int32, zero=True, reserve=per_level)
            _offsets(flags_t[0, :n_nodes], csum_t[0])
            _offsets(flags_t[1, :n_nodes], csum_t[1])
            ### The level's one host read: the next level's nodes, cells and chunks, and
            ### its largest node.
            n_split, n_next, n_next_chunks, largest = totals.tolist()
            child_t, child_w = buf(f"node{(level + 1) % 2}", 2 * n_split, (4, -1), i32, wp.int32, reserve=per_level)
            launch(
                _scatter, n_live, x_w, n_w, w_w, c_w, s_w, side_w, cs_w, node_w, flags_w, csum_w,
                base, base + n_nodes, *bufs[(level + 1) % 2], perm_w, child_w, left_w,
            )  # fmt: skip
            internal.append(n_split)
            base += n_nodes
            node_t, node_w = child_t, child_w
            n_nodes, n_live, n_chunks = 2 * n_split, n_next, n_next_chunks
            level += 1
    boxes = (buf.t["frames"][:base], buf.t["blo"][:base], buf.t["bhi"][:base])
    return perm, buf.t["rows"][:, :base], buf.t["stats"][:base], buf.t["left"][:base], internal, boxes


def _build_reference(x, n, w, cell, seg, bounds, leaf_size):
    r""":func:`_build_warp`'s rule and outputs in torch, a level at a time: each node's
    moments by scatter sums, its axis the top eigenvector of :math:`C_{yy}` by
    :func:`torch.linalg.eigh`, its frame by two Gram-Schmidt passes, the sides, the
    children and the cells' places as there; the eigensolves on the host. The same tree up to the rounding of the sums and the eigensolve
    (other bits, so other sides at a near-tie)."""
    device, f64, i32 = x.device, torch.float64, torch.int32
    sizes = [b - a for a, b in zip(bounds, bounds[1:])]
    perm = torch.empty(x.shape[0], dtype=i32, device=device)
    start = torch.tensor(bounds[:-1], dtype=torch.long, device=device)
    count = torch.tensor(sizes, dtype=torch.long, device=device)
    xs, ns, ws, cs = x, n, w, cell.long()
    rows, stats_l, left_l, frames_l, lo_l, hi_l, internal = [], [], [], [], [], [], []
    base = 0
    while count.numel():
        m = count.numel()
        node = torch.repeat_interleave(torch.arange(m, device=device), count, output_size=xs.shape[0])
        first = F.pad(torch.cumsum(count, 0), (1, 0))[:-1]
        big_w = torch.zeros(m, dtype=f64, device=device).index_add_(0, node, ws)
        mu = torch.zeros(m, 3, dtype=f64, device=device).index_add_(0, node, ws[:, None] * xs) / big_w[:, None]
        nb = torch.zeros(m, 3, dtype=f64, device=device).index_add_(0, node, ws[:, None] * ns) / big_w[:, None]
        xc, nc = xs - mu[node], ns - nb[node]
        outer = lambda a, b: torch.zeros(m, 3, 3, dtype=f64, device=device).index_add_(  # noqa: E731
            0, node, ws[:, None, None] * a[:, :, None] * b[:, None, :]
        ) / big_w[:, None, None]
        cxx, cxn, cnn = outer(xc, xc), outer(xc, nc), outer(nc, nc)
        r2 = torch.zeros(m, dtype=f64, device=device).scatter_reduce_(0, node, (xc * xc).sum(1), "amax")
        sc = cxx.diagonal(dim1=1, dim2=2).sum(1).sqrt()
        cyy = torch.cat(
            [torch.cat([cxx, sc[:, None, None] * cxn], 2), torch.cat([sc[:, None, None] * cxn.mT, sc[:, None, None] ** 2 * cnn], 2)], 1
        )
        axis = torch.zeros(m, 6, dtype=f64, device=device)
        solve = (count > 1) & torch.isfinite(cyy).flatten(1).all(1)
        if bool(solve.any()):
            ### (on the host: a batch of 6 x 6 eigensolves, the same bits on every device)
            axis[solve] = torch.linalg.eigh(cyy[solve].cpu()).eigenvectors[..., -1].to(device)
        stats_l.append(torch.cat([big_w[:, None], mu, nb, r2.sqrt()[:, None]], 1))
        rows.append(torch.stack([start, count]))
        ln = nb.norm(dim=1, keepdim=True)
        e0 = torch.where(ln > 0, nb / ln.where(ln > 0, 1.0), 0.0)
        e1 = torch.where((count > 1)[:, None], axis[:, :3], 0.0)
        for _pass in range(2):
            e1 = e1 - (e1 * e0).sum(1, keepdim=True) * e0
            l1 = e1.norm(dim=1, keepdim=True)
            e1 = torch.where(l1 > 0, e1 / l1.where(l1 > 0, 1.0), e1)
        frame = torch.stack([e0, e1, torch.linalg.cross(e0, e1, dim=1)], 1)
        proj = torch.einsum("cd,ckd->ck", xc, frame[node])
        frames_l.append(frame.flatten(1))
        at = node[:, None].expand(-1, 3)
        lo_l.append(torch.full((m, 3), torch.inf, dtype=f64, device=device).scatter_reduce_(0, at, proj, "amin"))
        hi_l.append(torch.full((m, 3), -torch.inf, dtype=f64, device=device).scatter_reduce_(0, at, proj, "amax"))
        p = (xc * axis[node, :3]).sum(1) + ((sc[node, None] * nc) * axis[node, 3:]).sum(1)
        side = ((count[node] > leaf_size) & (p > 0)).long()
        n_right = torch.zeros(m, dtype=torch.long, device=device).index_add_(0, node, side)
        n_left = count - n_right
        split = (count > leaf_size) & (n_left > 0) & (n_right > 0)
        rank = torch.cumsum(split.long(), 0) - 1
        n_split = int(split.sum())
        left = torch.where(split, base + m + 2 * rank, -1)
        left_l.append(left.to(i32))
        internal.append(n_split)
        ### The cells of the nodes that do not split go to their final places.
        off = torch.arange(xs.shape[0], device=device) - first[node]
        final = ~split[node]
        perm[(start[node] + off)[final]] = cs[final].to(i32)
        ### The children: left cells first, each side in order; the left child first.
        s_l, s_r = start, start + n_left
        keep = split[node]
        order = torch.argsort((2 * rank[node] + side)[keep], stable=True)
        xs, ns, ws, cs = (t[keep][order] for t in (xs, ns, ws, cs))
        start = torch.stack([s_l[split], s_r[split]], 1).flatten()
        count = torch.stack([n_left[split], n_right[split]], 1).flatten()
        base += m
    boxes = (torch.cat(frames_l), torch.cat(lo_l), torch.cat(hi_l))
    return perm, torch.cat(rows, 1).to(i32), torch.cat(stats_l), torch.cat(left_l), internal, boxes


def _round_up(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    r"""``t`` in ``dtype``, rounded toward ``+inf``."""
    r = t.to(dtype)
    return torch.where(r.double() < t, torch.nextafter(r, r.new_full((), float("inf"))), r)


def box_table(frames, lo, hi, stats, theta: float) -> torch.Tensor:
    r"""The box walk's node table ``(M, 20)`` float32 from the build's frames, box
    extents (:func:`_build`'s ``box``) and stats: per node its centre :math:`\tilde\mu`
    (3), its frame :math:`\tilde e_0, \tilde e_1, \tilde e_2` (9, rows), the lows (3,
    rounded down) and highs (3, rounded up) of its cells' offsets along them, its
    sphere radius :math:`\tilde R` (rounded up) and :math:`\tilde D_\mathrm{eff}`
    (rounded up): :math:`D_\mathrm{eff} = \theta D / \sqrt{\theta^2 - c^2}` with :math:`c^2 = 2
    (1 - |\bar n|)` and :math:`D = \min(|hi - lo|, 2 R)`, the smaller of the box's
    diagonal and the sphere's diameter (each bounds every distance between two of the
    node's cells), infinite where :math:`c \ge \theta` (an incoherent node, or every
    node at :math:`\theta = 0`, never read as one) and at a node of zero measure, whose
    centre is NaN (never read). A zero row of the frame
    leaves its slab all of space, so the box is unbounded across it and its diagonal
    infinite: there :math:`D = 2 R`."""
    mu, nbar, radius = stats[:, 1:4], stats[:, 4:7], stats[:, 7]
    bounded = (frames.view(-1, 3, 3) != 0).any(-1).all(-1)
    diagonal = torch.where(bounded, (hi - lo).norm(dim=-1), torch.inf)
    d = torch.minimum(diagonal, 2 * radius)
    fac = theta**2 - 2 * (1 - nbar.norm(dim=-1))
    d_eff = torch.where(fac > 0, theta * d / fac.clamp_min(0).sqrt(), torch.full_like(fac, float("inf")))
    f32 = torch.float32
    lo32 = lo.to(f32)
    lo32 = torch.where(lo32.double() > lo, torch.nextafter(lo32, lo32.new_full((), -float("inf"))), lo32)
    return torch.cat(
        [mu.to(f32), frames.to(f32), lo32, _round_up(hi, f32), _round_up(radius, f32)[:, None],
         _round_up(d_eff, f32)[:, None]], 1,
    ).contiguous()  # fmt: skip


#: The walk's stack per point and tree: a depth-first walk holds at most one pending
#: node per level, plus two.
_BOX_STACK = 96
_box_stack = wp.types.vector(length=_BOX_STACK, dtype=wp.int32)
#: The message of a tree deeper than the walk's stack, once told (once per process).
_DEEP_TREE_TOLD: set[str] = set()


@wp.struct
class _BoxNode:
    """What the box walk reads of a node, in one record: its children (the left in the
    high half, the right in the low half, -1 at a leaf) and its row of
    :func:`box_table`. The 8-byte word aligns the record to 8 bytes, so its float32
    pairs load two at a time."""

    links: wp.int64
    centre: wp.vec3f
    frame: wp.mat33f
    lo: wp.vec3f
    hi: wp.vec3f
    radius: wp.float32
    d_eff: wp.float32


@wp.func
def _box_left(nd: _BoxNode) -> int:
    """The left child of the node ``nd``, -1 at a leaf."""
    return int(nd.links >> wp.int64(32))


@wp.func
def _box_right(nd: _BoxNode) -> int:
    """The right child of the node ``nd``, -1 at a leaf."""
    return int(wp.int32(nd.links & wp.int64(0xFFFFFFFF)))


@wp.kernel(enable_backward=False)
def _pack_box_nodes(
    nb: wp.array2d(dtype=wp.float32),
    left: wp.array(dtype=wp.int64),
    right: wp.array(dtype=wp.int64),
    nodes: wp.array(dtype=_BoxNode),
):
    """Node ``m``'s :class:`_BoxNode` from its row of the table and its children."""
    m = wp.tid()
    nd = _BoxNode()
    nd.links = (left[m] << wp.int64(32)) | (right[m] & wp.int64(0xFFFFFFFF))
    nd.centre = wp.vec3f(nb[m, 0], nb[m, 1], nb[m, 2])
    nd.frame = wp.mat33f(
        nb[m, 3], nb[m, 4], nb[m, 5], nb[m, 6], nb[m, 7], nb[m, 8], nb[m, 9], nb[m, 10], nb[m, 11],
    )  # fmt: skip
    nd.lo = wp.vec3f(nb[m, 12], nb[m, 13], nb[m, 14])
    nd.hi = wp.vec3f(nb[m, 15], nb[m, 16], nb[m, 17])
    nd.radius = nb[m, 18]
    nd.d_eff = nb[m, 19]
    nodes[m] = nd


@wp.func
def _box_far(p: wp.vec3f, nd: _BoxNode, theta: wp.float32):
    r"""Whether the point ``p`` (float32, in the trees' coordinates) may read the node
    ``nd`` (its row of :func:`box_table`) as one cell: :math:`\mathrm{fl}(\theta\,
    \mathrm{fl}(\tilde r - \mu_m)) > \tilde D_\mathrm{eff} (1 + 4 u)`, with :math:`\tilde
    r` the larger of the computed distances to the node's box and to its sphere and
    the margin :math:`\mu_m = u (24 |\tilde d| + 4 |p| + 4 |\tilde\mu| + 2 \tilde R)`.
    Admission then certifies the exact test :math:`\theta L > D_\mathrm{eff}` for the
    exact point, :math:`L` a lower bound on its distance to every cell of the node.

    The derivation, with :math:`u = 2^{-24}` and :math:`\gamma_n = n u / (1 - n u)`.
    The exact point :math:`p^*` is the float64 point before its one rounding,
    :math:`p = \mathrm{fl}_{32}(p^*)`; the table holds :math:`\tilde\mu =
    \mathrm{fl}_{32}(\mu)`, :math:`\tilde e_k = \mathrm{fl}_{32}(\hat a_k)`, and the
    extents, :math:`\tilde R` and :math:`\tilde D_\mathrm{eff}` rounded outward; the float64
    build's own roundings (relative :math:`2^{-50}` at most) are taken as exact and
    covered by the slack below.

    1. Every cell :math:`x` of the node has :math:`|x - \mu| \le R` and :math:`(x - \mu)
       \cdot \hat a_k \in [lo_k, hi_k]`, so :math:`(x - \mu) \cdot \tilde e_k \in [lo_k
       - u R, hi_k + u R]`. With :math:`d = p^* - \mu` and :math:`G_k = \max(d \cdot
       \tilde e_k - hi_k - u R, lo_k - u R - d \cdot \tilde e_k, 0)`, :math:`|(p^* - x)
       \cdot \tilde e_k| \ge G_k`; as :math:`\|\tilde E\|_2 \le 1 + \sqrt 3 u` (the
       frame's rows orthonormal to float64 rounding, by the build's two Gram-Schmidt
       passes, or exactly zero, where :math:`G_k = 0`), :math:`|G| \le (1 + 2 u) |p^* -
       x|`. With the sphere's :math:`|p^* - x| \ge |d| - R`, every cell is at least
       :math:`L = \max(|G| / (1 + 2 u), |d| - R)` from :math:`p^*`; and every two cells
       of the node are within :math:`D` (the box's diagonal only where no row is zero,
       :func:`box_table`).
    2. The walk's :math:`\tilde d = \mathrm{fl}(p - \tilde\mu)` is within
       :math:`\delta_d = u (1 + u)(|p^*| + |\mu|) + u |d|` of :math:`d`; each projection
       :math:`\tilde s_k = \mathrm{fl}(\tilde d \cdot \tilde e_k)` within
       :math:`\delta_s = (1 + u)(\delta_d + \gamma_3 |\tilde d|)` of :math:`d \cdot
       \tilde e_k`; each gap, with the extents rounded outward, at most :math:`(1 + u)
       (G_k + \delta_s + u R)`; the box distance :math:`\mathrm{fl}(\sqrt{\sum \tilde
       g_k^2}) \le (1 + 2.6 u) |\tilde g| \le (1 + 6.2 u) L + 1.8 (\delta_s + u R)`;
       the sphere's :math:`\mathrm{fl}(|\tilde d| - \tilde R) \le |d| - R + 4.2 u |d| +
       1.1 \delta_d`. With :math:`L \le |d|`, :math:`\tilde r \le L + E` with :math:`E \le
       18.8 u |d| + 2.91 u (|p^*| + |\mu|) + 1.8 u R`.
    3. :math:`\mu_m \ge E` (with :math:`|d| \le |\tilde d| + \delta_d`, :math:`|p^*| \le
       |p| / (1 - u)` and :math:`|\mu| \le |\tilde\mu| / (1 - u)`, with slack), and the
       two final roundings cost at most :math:`(1 + u)^2`, which :math:`1 + 4 u` covers,
       so admission implies :math:`\theta L > D_\mathrm{eff}`, at any :math:`\theta`. It
       needs IEEE square roots; contracting a product and a sum into one rounding only
       lowers an error."""
    mu = nd.centre
    d = p - mu
    g2 = wp.float32(0.0)
    for k in range(3):
        e = nd.frame[k]
        s = wp.dot(d, e)
        g = wp.max(wp.max(s - nd.hi[k], nd.lo[k] - s), wp.float32(0.0))
        g2 += g * g
    dl = wp.length(d)
    r = wp.max(wp.sqrt(g2), dl - nd.radius)
    u = wp.float32(5.9604645e-08)
    margin = u * (wp.float32(24.0) * dl + wp.float32(4.0) * (wp.length(p) + wp.length(mu)) + wp.float32(2.0) * nd.radius)
    return theta * (r - margin) > nd.d_eff * (wp.float32(1.0) + wp.float32(4.0) * u)


@wp.kernel(enable_backward=False)
def _box_count(
    pts: wp.array(dtype=wp.float32),
    nodes: wp.array(dtype=_BoxNode),
    count: wp.array(dtype=wp.int64),
    roots: wp.array(dtype=wp.int64),
    rows: wp.array(dtype=wp.int64),
    theta: wp.float32,
    n_q: int,
    n_t: int,
    n_near: wp.array(dtype=wp.int64),
    n_far: wp.array(dtype=wp.int64),
    n_visit: wp.array(dtype=wp.int64),
    overflow: wp.array(dtype=wp.int64),
):
    """Thread ``t * n_q + q``: point ``q``'s near cells, far nodes and visited nodes in
    tree ``t`` (depth first), at ``q * n_t + t``."""
    tid = wp.tid()
    t = tid // n_q
    q = tid - t * n_q
    row = int(rows[t]) * n_q + q
    p = wp.vec3f(pts[row * 3], pts[row * 3 + 1], pts[row * 3 + 2])
    stack = _box_stack()
    stack[0] = wp.int32(roots[t])
    top = int(1)
    near = wp.int64(0)
    far = wp.int64(0)
    visit = wp.int64(0)
    while top > 0:
        top -= 1
        m = int(stack[top])
        nd = nodes[m]
        visit += wp.int64(1)
        if _box_far(p, nd, theta):
            far += wp.int64(1)
        elif _box_left(nd) < 0:
            near += count[m]
        elif top + 2 > _BOX_STACK:
            overflow[0] = wp.int64(1)
            top = 0
        else:
            stack[top] = wp.int32(_box_right(nd))
            stack[top + 1] = wp.int32(_box_left(nd))
            top += 2
    i = q * n_t + t
    n_near[i] = near
    n_far[i] = far
    n_visit[i] = visit


@wp.kernel(enable_backward=False)
def _box_fill(
    pts: wp.array(dtype=wp.float32),
    nodes: wp.array(dtype=_BoxNode),
    count: wp.array(dtype=wp.int64),
    roots: wp.array(dtype=wp.int64),
    rows: wp.array(dtype=wp.int64),
    theta: wp.float32,
    n_q: int,
    n_t: int,
    start: wp.array(dtype=wp.int64),
    order: wp.array(dtype=wp.int64),
    near_start: wp.array(dtype=wp.int64),
    far_start: wp.array(dtype=wp.int64),
    visit_start: wp.array(dtype=wp.int64),
    n_visit: wp.array(dtype=wp.int64),
    scratch: wp.array(dtype=wp.int32),
    near_target: wp.array(dtype=wp.int64),
    near_source: wp.array(dtype=wp.int64),
    far_target: wp.array(dtype=wp.int64),
    far_node: wp.array(dtype=wp.int64),
    q0: wp.int64,
):
    """Thread ``t * n_q + q``: point ``q``'s entries in tree ``t``, as point ``q0 + q``,
    level by level, the nodes of a level alternately from either end of its share of
    ``scratch`` (as the library's walk orders them): its near cells (``order[start +
    c]`` of each opened leaf) and its far nodes."""
    tid = wp.tid()
    t = tid // n_q
    q = tid - t * n_q
    row = int(rows[t]) * n_q + q
    p = wp.vec3f(pts[row * 3], pts[row * 3 + 1], pts[row * 3 + 2])
    i = q * n_t + t
    near_at = near_start[i]
    far_at = far_start[i]
    base = visit_start[i]
    last = base + n_visit[i] - wp.int64(1)
    scratch[base] = wp.int32(roots[t])
    width = int(1)
    front = bool(True)
    q64 = wp.int64(q) + q0
    while width > 0:
        opened = int(0)
        for parity in range(2):
            j = int(parity)
            while j < width:
                m = int(0)
                if front:
                    m = int(scratch[base + wp.int64(j)])
                else:
                    m = int(scratch[last - wp.int64(j)])
                nd = nodes[m]
                if _box_far(p, nd, theta):
                    far_target[far_at] = q64
                    far_node[far_at] = wp.int64(m)
                    far_at += wp.int64(1)
                elif _box_left(nd) < 0:
                    s = start[m]
                    for c in range(int(count[m])):
                        near_target[near_at] = q64
                        near_source[near_at] = order[s + wp.int64(c)]
                        near_at += wp.int64(1)
                else:
                    if front:
                        scratch[last - wp.int64(opened)] = wp.int32(_box_left(nd))
                        scratch[last - wp.int64(opened + 1)] = wp.int32(_box_right(nd))
                    else:
                        scratch[base + wp.int64(opened)] = wp.int32(_box_left(nd))
                        scratch[base + wp.int64(opened + 1)] = wp.int32(_box_right(nd))
                    opened += 2
                j += 2
        width = opened
        front = not front


def box_pairs(walk: dict, points_f: torch.Tensor, theta: float, count_only: bool, n_cells: int):
    r""":func:`_box_pairs_warp`, or :func:`_box_pairs_reference` where Warp cannot build
    it (:mod:`._fallback`)."""
    return _fallback.run(
        "intrinsic box walk",
        lambda: _box_pairs_warp(walk, points_f, theta, count_only, n_cells),
        lambda: _box_pairs_reference(walk, points_f, theta, count_only, n_cells),
    )


def _axis_sum(a: torch.Tensor) -> torch.Tensor:
    r"""``a``'s three entries along its last axis summed ``(a0 + a1) + a2``, as the Warp
    walk sums them: a torch reduction's order of the axes changes with the number of
    entries on CUDA, and a tie rounded the other way changes the lists."""
    return (a[..., 0] + a[..., 1]) + a[..., 2]


def _box_far_t(p: torch.Tensor, nb: torch.Tensor, theta: float) -> torch.Tensor:
    r""":func:`_box_far` of the float32 points ``p`` ``(K, 3)`` and their nodes' table
    rows ``nb`` ``(K, 20)``, in torch's float32 arithmetic (products and sums, not a
    matrix product, which TF32 could round to 10 bits), each sum over the three axes
    in the Warp walk's order (:func:`_axis_sum`)."""
    mu = nb[:, 0:3]
    d = p - mu
    s = _axis_sum(d[:, None, :] * nb[:, 3:12].view(-1, 3, 3))
    g = torch.maximum(torch.maximum(s - nb[:, 15:18], nb[:, 12:15] - s), torch.zeros_like(s))
    dl = _axis_sum(d * d).sqrt()
    r = torch.maximum(_axis_sum(g * g).sqrt(), dl - nb[:, 18])
    u = 5.9604645e-08
    margin = u * (24.0 * dl + 4.0 * (_axis_sum(p * p).sqrt() + _axis_sum(mu * mu).sqrt()) + 2.0 * nb[:, 18])
    return theta * (r - margin) > nb[:, 19] * (1.0 + 4.0 * u)


def _box_pairs_reference(walk: dict, points_f: torch.Tensor, theta: float, count_only: bool, n_cells: int):
    r""":func:`_box_pairs_warp` in torch: every (point, tree) walked a level at a time,
    each level's nodes in the order the Warp walk takes them (its even places, then its
    odd ones), the opened nodes' children next; the same test (:func:`_box_far_t`), so
    the same lists in the same order, up to how the two round the test's float32 sums."""
    device = points_f.device
    if points_f.shape[-2] == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty if count_only else (empty, empty.clone(), 0)
    pts = points_f.detach().float()
    if pts.shape[-1] < 3:
        pts = F.pad(pts, (0, 3 - pts.shape[-1]))
    pts = pts.reshape(-1, pts.shape[-2], 3)
    n_q, roots, table = pts.shape[1], walk["roots"], walk["table"]
    n_t = roots.shape[0]
    rows = walk["rows"] if points_f.dim() == 3 else torch.zeros_like(roots)
    left, right, count, start, order = walk["left"], walk["right"], walk["leaf_count"], walk["leaf_start"], walk["cells"]
    pair = torch.arange(n_q * n_t, device=device)  # i = q * n_t + t
    node, place = roots[pair % n_t], torch.zeros_like(pair)
    near, far = [], []  # (pair, level, rank, cell or node) per level
    level = 0

    def sortable(n: int):
        if device.type == "cuda" and n >= CUDA_SORT_MAX_ELEMENTS:
            raise ValueError(
                f"the torch intrinsic box walk of {n_q} points has {n} entries to sort, which torch "
                "cannot sort on CUDA from 2**31 entries: walk fewer points at a time"
            )

    while pair.numel():
        sortable(pair.numel())
        ### The level's nodes as Warp takes them: by pair, even places, then odd ones.
        by = torch.argsort(pair * 2 * (place.max() + 2) + (place % 2) * (place.max() + 1) + place, stable=True)
        pair, node, place = pair[by], node[by], place[by]
        q, t = pair // n_t, pair % n_t
        admit = _box_far_t(pts[rows[t], q], table[node], theta)
        leaf = ~admit & (left[node] < 0)
        opened = ~admit & ~leaf
        rank = torch.arange(pair.numel(), device=device)
        far.append((pair[admit], rank[admit], node[admit], level))
        cells_of = count[node[leaf]]
        c_pair = torch.repeat_interleave(pair[leaf], cells_of)
        c_rank = torch.repeat_interleave(rank[leaf], cells_of)
        c_off = torch.arange(c_pair.numel(), device=device) - torch.repeat_interleave(
            F.pad(torch.cumsum(cells_of, 0), (1, 0))[:-1], cells_of
        )
        near.append((c_pair, c_rank, order[torch.repeat_interleave(start[node[leaf]], cells_of) + c_off], level))
        ### The opened nodes' children, left then right, in the order they were opened.
        o_pair = pair[opened]
        o_first = torch.searchsorted(o_pair, o_pair, right=False)
        o_rank = torch.arange(o_pair.numel(), device=device) - o_first
        pair = torch.stack([o_pair, o_pair], 1).flatten()
        node = torch.stack([left[node[opened]], right[node[opened]]], 1).flatten()
        place = torch.stack([2 * o_rank, 2 * o_rank + 1], 1).flatten()
        level += 1

    def joined(parts):
        p = torch.cat([a for a, _, _, _ in parts])
        lev = torch.cat([torch.full_like(a, lv) for a, _, _, lv in parts])
        rk = torch.cat([r for _, r, _, _ in parts])
        v = torch.cat([b for _, _, b, _ in parts])
        ### (by pair, then level, then the level's order; a leaf's cells stay in order)
        o = torch.argsort(rk, stable=True)
        o = o[torch.argsort(lev[o], stable=True)]
        o = o[torch.argsort(p[o], stable=True)]
        return p[o], v[o]

    sortable(max(sum(a.numel() for a, _, _, _ in parts) for parts in (near, far)))
    near_p, near_s = joined(near)
    far_p, far_n = joined(far)
    if count_only:
        return torch.bincount(near_p // n_t, minlength=n_q) + torch.bincount(far_p // n_t, minlength=n_q)
    ### Each point's cells, then its nodes.
    qi, si = merge_by_point(near_p // n_t, near_s, far_p // n_t, n_cells + far_n, n_q)
    return qi, si, int(far_p.numel())


def _box_nodes(walk: dict):
    r"""The walk's node records (:class:`_BoxNode`) from its ``table``, ``left`` and
    ``right``, as a Warp array, with the buffer that holds it."""
    table = walk["table"]
    device, stream = FunctionSpec.warp_launch_context(table)
    buffer = torch.empty(table.shape[0] * wp.types.type_size_in_bytes(_BoxNode), dtype=torch.uint8, device=table.device)
    nodes = wp.array(ptr=buffer.data_ptr(), dtype=_BoxNode, shape=(table.shape[0],), device=device)
    wp.launch(
        _pack_box_nodes, dim=table.shape[0],
        inputs=[wp.from_torch(table, dtype=wp.float32), *(wp.from_torch(walk[k].contiguous(), dtype=wp.int64) for k in ("left", "right"))],
        outputs=[nodes], device=device, stream=stream,
    )  # fmt: skip
    return buffer, nodes


def _box_pairs_warp(walk: dict, points_f: torch.Tensor, theta: float, count_only: bool, n_cells: int):
    r"""Every point's list ``(qi, si, n_node)`` for the points ``points_f`` ``(G, Q, d)``
    or ``(Q, d)`` in the trees' coordinates, as
    :meth:`~._tree_read.BoundaryForest.frame_pairs` returns it, by the box walk of
    every tree of ``walk`` (its ``table`` of :func:`box_table`, ``left``, ``right``,
    ``leaf_start`` and ``leaf_count`` into ``cells``, the trees' ``roots`` and ``rows``
    (each tree's row of the points); or with ``count_only`` each point's number of pairs ``(Q,)``. In float32 whatever
    the points' dtype (:func:`_box_far`'s certificate), in Warp on the points' device:
    each point's cells first, tree by tree, then its nodes, tree by tree, each tree's in
    its walk's order. A tree deeper than the walk's stack has
    :func:`_box_pairs_reference` walk it, the first time with one
    :class:`~._fallback.ISLAReferencePathWarning` on CUDA (logged elsewhere)."""
    device = points_f.device
    n_q = points_f.shape[-2]
    if n_q == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty if count_only else (empty, empty.clone(), 0)
    pts = points_f.detach().float()
    if pts.shape[-1] < 3:
        pts = F.pad(pts, (0, 3 - pts.shape[-1]))
    roots = walk["roots"]
    n_t = roots.shape[0]
    rows = walk["rows"] if points_f.dim() == 3 else torch.zeros_like(roots)
    L = lambda t: wp.from_torch(t.contiguous(), dtype=wp.int64)  # noqa: E731

    def args(p):
        r"""The walks' first inputs, for the points ``p``."""
        return [
            wp.from_torch(p.contiguous().reshape(-1), dtype=wp.float32), nodes, L(walk["leaf_count"]), L(roots), L(rows),
            float(theta), p.shape[-2], n_t,
        ]  # fmt: skip

    ### (near, far, visit) x (point, tree)
    counts = torch.empty(3, n_q * n_t, dtype=torch.long, device=device)
    n_near, n_far, n_visit = counts
    overflow = torch.zeros(1, dtype=torch.long, device=device)
    wp_device, stream = FunctionSpec.warp_launch_context(points_f)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        ### (``buffer`` holds the records until the walk's last launch)
        buffer, nodes = _box_nodes(walk)
        wp.launch(
            _box_count, dim=n_q * n_t, inputs=[*args(pts), L(n_near), L(n_far), L(n_visit), L(overflow)],
            device=wp_device, stream=stream,
        )  # fmt: skip
    ends = [] if count_only else [c.cumsum(0) for c in counts]
    ### The walk's one host read: the lists' and the scratch's sizes (the overflow alone with count_only, whose
    ### counts stop at the stack).
    *totals, overflowed = torch.cat([*(e[-1:] for e in ends), overflow]).tolist()
    if overflowed:
        message = (
            f"ISLA: a tree of the read is deeper than the intrinsic box walk's stack of {_BOX_STACK} nodes; "
            "running the torch walk for the calls that walk one."
        )
        if message not in _DEEP_TREE_TOLD:
            _DEEP_TREE_TOLD.add(message)
            if points_f.is_cuda:
                _fallback.not_taken(message)
            else:
                _fallback.logger.info(message)
        return _box_pairs_reference(walk, points_f, theta, count_only, n_cells)
    if count_only:
        return n_near.view(n_q, n_t).sum(1) + n_far.view(n_q, n_t).sum(1)
    ### A Warp array holds fewer than WARP_MAX_ELEMENTS entries: the fill takes the points
    ### in as few consecutive ranges as keep each of its arrays under it (one range where
    ### they fit; a host read per range where they do not). A point's entries are its own
    ### walk's, so the ranges' entries are the lists.
    spans = [(0, n_q, [0] * 3, totals)]
    if max(totals) >= WARP_MAX_ELEMENTS:
        spans = _target_ranges(torch.stack([e.view(n_q, n_t)[:, -1] for e in ends]), WARP_MAX_ELEMENTS)
        if spans is None:
            raise ValueError(f"the intrinsic box walk of one point holds {WARP_MAX_ELEMENTS} entries or more in an array")
    near_t, near_s = (torch.empty(totals[0], dtype=torch.long, device=device) for _ in range(2))
    far_t, far_n = (torch.empty(totals[1], dtype=torch.long, device=device) for _ in range(2))
    scratch = torch.empty(max(end[2] - first[2] for *_, first, end in spans), dtype=torch.int32, device=device)
    starts = [e - c for e, c in zip(ends, counts)]
    for a, b, first, end in spans:
        i, j = a * n_t, b * n_t
        ### Each array's segments of the range, from its first entry.
        near_at, far_at, visit_at = (s[i:j] if f == 0 else s[i:j] - f for s, f in zip(starts, first))
        outputs = (near_t[first[0] : end[0]], near_s[first[0] : end[0]], far_t[first[1] : end[1]], far_n[first[1] : end[1]])
        with FunctionSpec.warp_stream_scope(stream):
            wp.launch(
                _box_fill, dim=(b - a) * n_t,
                inputs=[*args(pts[..., a:b, :]), L(walk["leaf_start"]), L(walk["cells"]),
                        L(near_at), L(far_at), L(visit_at), L(n_visit[i:j]),
                        wp.from_torch(scratch[: end[2] - first[2]], dtype=wp.int32), *(L(o) for o in outputs), wp.int64(a)],
                device=wp_device, stream=stream,
            )  # fmt: skip
    ### Each point's cells, then its nodes (both streams grouped by point).
    qi, si = merge_by_point(near_t, near_s, far_t, n_cells + far_n, n_q)
    return qi, si, totals[1]


def merge_by_point(
    near_t: torch.Tensor, near_v: torch.Tensor, far_t: torch.Tensor, far_v: torch.Tensor, n_points: int
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Two lists grouped by point, their points ``near_t`` and ``far_t`` ascending
    and their values ``near_v`` and ``far_v``, as one list ``(qi, v)`` over
    ``n_points`` points (every point in ``[0, n_points)``): each point's near
    entries, then its far ones, each in its list's order. No index is written (each
    list fills its places in order by a prefix sum), so deterministic mode has
    nothing to sort."""
    ends = torch.arange(n_points + 1, device=near_t.device)
    ### (each point's near and far entries, (P, 2))
    counts = torch.stack([torch.searchsorted(near_t, ends).diff(), torch.searchsorted(far_t, ends).diff()], 1)
    n = near_t.shape[0] + far_t.shape[0]
    far = (torch.arange(2 * n_points, device=near_t.device) % 2).bool().repeat_interleave(counts.view(-1), output_size=n)
    v = near_v.new_empty(n).masked_scatter_(far, far_v).masked_scatter_(far.logical_not_(), near_v)
    return torch.repeat_interleave(counts.sum(1), output_size=n), v


def forest_means(
    structure: dict, points: torch.Tensor, measure: torch.Tensor, normals: torch.Tensor, vecs: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    r"""The nodes' measure-weighted centroid ``(M, d)`` and mean normal ``(M, d)`` (the
    build's, as summed, not renormalized) and mean rank-1 inputs ``(M, P, d)``
    (``None`` without ``vecs``) of an :func:`intrinsic_structure` ``structure`` over
    the cells at ``points`` ``(N, d)`` with ``measure``, ``normals`` and rank-1 inputs
    ``vecs``. The rank-1 means come from each tree's prefix sums of the measure and of
    the weighted points, normals and rank-1 inputs over its cells in forest order. The
    points' and normals' columns are not read back: on CUDA the scan's blocks, and with
    them the rank-1 means' rounding, follow the table's width."""
    starts, ends, c_bounds, center, mean_n = structure["sums"]
    if vecs is None:
        return center, mean_n, None
    cells = structure["cells"]
    n, d = points.shape
    n_scans = len(c_bounds) - 1
    sorted_w = measure[cells]
    weighted = (torch.cat([points[cells], normals[cells], vecs[cells].flatten(1)], dim=1) * sorted_w.unsqueeze(-1)).double()
    ### Each tree's scans after its leading zero, the table's written in place.
    area_prefix = group_prefix_sums(sorted_w.double(), [b - a for a, b in zip(c_bounds, c_bounds[1:])])
    prefix = weighted.new_zeros(weighted.shape[1], n + n_scans)
    for t in range(n_scans):
        a, b = c_bounds[t], c_bounds[t + 1]
        torch.cumsum(weighted[a:b].t(), dim=1, out=prefix[:, a + t + 1 : b + t + 1])
    total_64 = area_prefix[ends] - area_prefix[starts]
    nonzero_total = total_64 != 0
    safe_64 = total_64.where(nonzero_total, 1)
    means = ((prefix[2 * d :, ends] - prefix[2 * d :, starts]) / safe_64).where(nonzero_total, 0).t()
    node_vecs = means.to(normals.dtype).reshape(starts.shape[0], *vecs.shape[1:]).contiguous()
    return center, mean_n, node_vecs


def intrinsic_structure(points, measure, normals, theta: float, leaf_size: int, groups) -> dict:
    r""":meth:`~._tree_read.BoundaryForest.structure`'s fields (the module docstring):
    one tree per group, in ascending group order, the trees' coordinates each group's
    about its measure-weighted centroid. Each node is bounded by its sphere and its box
    in its own frame, and read through the box walk (``box_walk``: :func:`box_table`,
    :func:`box_pairs`)."""
    points, measure, normals = points.detach(), measure.detach(), normals.detach()
    n, d = points.shape
    if d not in (2, 3):
        raise ValueError(f"the intrinsic tree takes 2-D or 3-D cells, got {d}-D")
    if leaf_size < 1:
        raise ValueError(f"leaf_size must be at least 1, got {leaf_size}")
    device = points.device
    tiny = torch.finfo(torch.float64).tiny
    w_raw = measure.double().clamp_min(0)
    p64 = points.double()
    origin = ((w_raw / w_raw.sum().clamp_min(tiny))[:, None] * p64).sum(0)
    ### The groups (one sort and one readback), each about its own centroid.
    if groups is None:
        order = torch.arange(n, device=device)
        rank = torch.zeros(n, dtype=torch.long, device=device)
        sizes = [n]
    else:
        order = torch.argsort(groups, stable=True)
        present, counts = torch.unique_consecutive(groups[order], return_counts=True)
        rank = torch.searchsorted(present, groups)
        sizes = counts.tolist()
    if len(sizes) == 1:
        group_origin = origin[None]
    else:
        totals = torch.stack([v.sum() for v in w_raw[order].split(sizes)]).clamp_min(tiny)
        weighted = (w_raw / totals[rank])[:, None] * p64
        group_origin = torch.stack([v.sum(0) for v in weighted[order].split(sizes)])
    bounds = [0]
    for c in sizes:
        bounds.append(bounds[-1] + c)
    pad = (0, 3 - d)
    x = F.pad((p64 - group_origin[rank])[order], pad).contiguous()
    nrm = F.pad(normals.double()[order], pad).contiguous()
    perm, rows, stats, left_lm, internal, boxes = _build(
        x, nrm, measure.double()[order].contiguous(), order.int(), rank[order].int(), bounds, leaf_size
    )
    ### The nodes tree by tree, each tree by depth, a depth by first position: the
    ### levels' nodes (by depth, a depth by first position) sorted by tree.
    rows = rows.t()
    left_lm = left_lm.long()
    m_total = rows.shape[0]
    n_internal = sum(internal)
    g = len(sizes)
    is_internal = left_lm >= 0
    if g > 1:
        tree = torch.searchsorted(torch.tensor(bounds[1:-1], dtype=torch.int32, device=device), rows[:, 0].contiguous(), right=True)
        order_m = torch.argsort(tree, stable=True)
        inv = torch.empty_like(order_m)
        inv[order_m] = torch.arange(m_total, device=device)
        left = torch.where(is_internal, inv[left_lm.clamp_min(0)], -1)[order_m]
        rows, stats, tree, is_internal = rows[order_m], stats[order_m], tree[order_m].long(), is_internal[order_m]
        boxes = tuple(t[order_m] for t in boxes)
    else:
        tree = torch.zeros(m_total, dtype=torch.long, device=device)
        left = left_lm
    right = torch.where(is_internal, left + 1, -1)
    ### Internal nodes by depth, deepest first, each depth in ascending id: the
    ### level-major order restricted to a depth keeps the order of the ids.
    internal_ids = torch.nonzero_static(left_lm >= 0, size=n_internal)[:, 0]
    if g > 1:
        internal_ids = inv[internal_ids]
    sizes_l = [c for c in internal if c]
    levels = [(ids, left[ids], right[ids]) for ids in reversed(torch.split(internal_ids, sizes_l))]
    leaf_ids = torch.nonzero_static(~is_internal, size=m_total - n_internal)[:, 0]
    leaf_ids = leaf_ids[torch.argsort(rows[leaf_ids, 0])]
    start, count = rows[:, 0].long(), rows[:, 1].long()
    position_leaf = torch.repeat_interleave(
        torch.arange(leaf_ids.shape[0], device=device), count[leaf_ids], output_size=n
    )
    nodes_per = torch.bincount(tree, minlength=g)
    node_offset = F.pad(torch.cumsum(nodes_per, 0), (1, 0))
    ### The virtual cells and the bounds.
    big_w, mu, nbar = stats[:, 0], stats[:, 1 : 1 + d], stats[:, 4 : 4 + d]
    table = box_table(*boxes, stats, float(theta))
    cells = perm.long()
    ordinal_starts = start + tree

    node_measure = big_w.to(measure.dtype)
    return {
        "n_cells": n,
        "theta": float(theta),
        "origin": origin,
        "group_origin": group_origin,
        "node_offset": node_offset,
        "cells": cells,
        "range_start": start,
        "range_count": count,
        "left": left,
        "right": right,
        "leaf_ids": leaf_ids,
        "position_leaf": position_leaf,
        "levels": levels,
        "measure": node_measure,
        "box_walk": {
            "table": table, "left": left, "right": right, "leaf_start": start,
            "leaf_count": torch.where(left < 0, count, 0), "cells": cells, "roots": node_offset[:-1],
            "rows": torch.arange(g, device=device),
        },
        "sums": (
            ordinal_starts,
            ordinal_starts + count,
            bounds,
            ### A node of zero measure's virtual cell is zero (the module docstring).
            torch.where(big_w[:, None] != 0, group_origin[tree] + mu, 0.0).to(points.dtype),
            torch.where(big_w[:, None] != 0, nbar, 0.0).to(normals.dtype),
        ),
    }
