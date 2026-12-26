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

r"""Triton kernels of the fast boundary geometry (``kernel="fast"`` of
:func:`~physicsnemo.experimental.models.isla._geometry._closest_features` and of
:func:`~physicsnemo.experimental.models.isla._facet_normals.interpolated_normal_geometry`).

The mesh-only steps before the search compute integers from comparisons of the
vertex coordinates: the representative of each welded vertex, and each cell's
vertices in the lexicographic order of their positions with the parity of that
permutation. The kernels here compute the same integers as the reference's torch
code in one pass each. The torch code launches tens of kernels (the canonical order)
or a slow scan (the weld's running maximum).

Two kernels (:func:`closest_weights`) compute the closest points' weights on
triangles: Ericson's, the edge points recomputed on their edges, the thin-cell guard,
the accurate point and the switch to it on the guarded pairs, and the zero-area
cells' segments. The first runs over the pairs and lists the guarded ones; the second
runs over that list alone. The torch code launches about two hundred small kernels
for the same work. The float64 arithmetic is the torch code's operation by operation,
in the order torch's CUDA kernels evaluate the sums, norms and cross products, without
contraction, so the weights are the reference's bitwise.

Four kernels compute the interpolated normals of
:mod:`~physicsnemo.experimental.models.isla._facet_normals` on a triangle surface:
the facet tables' corner normals (:func:`corner_normals`), the cones' float64
orientation filter (:func:`orientation_filter`) and their tilts at their corners
(:func:`cone_values`), and the direction at each row from the search's
closest cell and weights (:func:`interpolated_direction`: the cell's interpolated
corner normals, the edge rule and the vertex rule over the vertex's cone). The torch
code launches several hundred small kernels for each, and reads the device to gather
the edge and vertex rows. The kernels compute the same operations in the same order,
with the device math library of torch's own kernels (:func:`torch_libdevice`), so the
tables and the direction are the reference's bitwise. They compute values only: where
autograd records, where that library is not installed, or in a traced region, the
torch code runs.

Off CUDA or without Triton, each function falls back to the reference's torch code,
so its result never depends on the path taken.
"""

from __future__ import annotations

import functools
import importlib.metadata
import inspect
import json
import logging
import math
import os
from pathlib import Path

import torch

from physicsnemo.experimental.models.isla import _fallback
from physicsnemo.experimental.models.isla._triton import (
    HAS_TRITON,
    libdevice,
    tl,
    triton,
)
from physicsnemo.utils._tracing import is_tracing

logger = logging.getLogger(__name__)

_SCAN_BLOCK = 1024
_CELL_BLOCK = 256
_ACCURATE_BLOCK = 64
#: The rows of a program of the facet normals' row kernels, one per thread.
_DIRECTION_BLOCK = 64
_DIRECTION_WARPS = _DIRECTION_BLOCK // 32


def _usable(t: torch.Tensor) -> bool:
    return HAS_TRITON and t.is_cuda and _fallback.enabled("fast geometry search")


@functools.cache
def torch_libdevice() -> str | None:
    r"""The path of the device math library (libdevice) of the CUDA release that torch
    is built for (``torch.version.cuda``, major and minor): the ``nvidia-nvvm``
    distribution's or the CUDA toolkit's at ``CUDA_HOME`` (default
    ``/usr/local/cuda``), where its version is that release; ``None`` where neither
    is. Torch's CUDA kernels evaluate ``atan2`` with it, and the libdevice that Triton
    ships rounds the last bit of some ``atan2`` values differently, so the
    interpolated normals' kernels link this one, and run only where it is found."""
    release = torch.version.cuda
    if release is None:
        return None
    found = []
    try:
        dist = importlib.metadata.distribution("nvidia-nvvm")
        found += [(dist.version, f.locate()) for f in dist.files or () if f.name == "libdevice.10.bc"]
    except importlib.metadata.PackageNotFoundError:
        pass
    home = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
    try:
        version = json.loads((home / "version.json").read_text())["cuda"]["version"]
        found.append((version, home / "nvvm" / "libdevice" / "libdevice.10.bc"))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for version, path in found:
        if version.split(".")[:2] == release.split(".")[:2] and Path(path).is_file():
            return str(path)
    logger.info(
        "ISLA: no libdevice of CUDA %s is installed (nvidia-nvvm, or CUDA_HOME); the interpolated normals' "
        "tables and direction run their torch code",
        release,
    )
    return None


def _facet_usable(*tensors) -> bool:
    r"""Whether the interpolated normals' kernels take ``tensors`` (the float ones; CUDA,
    float64): Triton and torch's libdevice are found, the kernels have not fallen
    back, the call is not traced, and autograd records nothing on them."""
    return (
        HAS_TRITON
        and all(t.is_cuda and t.dtype == torch.float64 for t in tensors)
        and _fallback.enabled("fast facet normals")
        and not is_tracing()
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        and torch_libdevice() is not None
    )


def _facet(fast, reference):
    r"""``fast()``, or ``reference()`` once the interpolated normals' kernels fall back
    (:mod:`._fallback`)."""
    return _fallback.run("fast facet normals", fast, reference)


def _search(fast, reference):
    r"""``fast()``, or ``reference()`` once the search's kernels fall back (:mod:`._fallback`)."""
    return _fallback.run("fast geometry search", fast, reference)


if HAS_TRITON:

    @triton.jit
    def _max_combine(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _block_last_start_kernel(new, out, n, BLOCK: tl.constexpr):
        """The last position ``i`` with ``new[i]`` in each block (0 if none)."""
        b = tl.program_id(0)
        i = b * BLOCK + tl.arange(0, BLOCK)
        flag = tl.load(new + i, mask=i < n, other=0)
        tl.store(out + b, tl.max(tl.where(flag != 0, i, 0).to(tl.int64), 0))

    @triton.jit
    def _run_start_kernel(new, before, out, n, BLOCK: tl.constexpr):
        """The running maximum of ``where(new, i, 0)``: the block's own scan, against the
        greatest start of the blocks before it."""
        b = tl.program_id(0)
        i = b * BLOCK + tl.arange(0, BLOCK)
        flag = tl.load(new + i, mask=i < n, other=0)
        scan = tl.associative_scan(tl.where(flag != 0, i, 0).to(tl.int64), 0, _max_combine)
        tl.store(out + i, tl.maximum(scan, tl.load(before + b)), mask=i < n)

    @triton.jit
    def _canonical_kernel(points, cells, vert_out, parity_out, n, K: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        """Each cell's vertices sorted stably by their coordinates, the last first, by
        adjacent swaps of strictly smaller keys (NaN last), as
        :func:`~physicsnemo.experimental.models.isla._geometry._canonical_cells`; and the
        parity of the permutation."""
        c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = c < n
        v0 = tl.load(cells + K * c, mask=m, other=0)
        v1 = tl.load(cells + K * c + 1, mask=m, other=0)
        s0 = tl.zeros([BLOCK], dtype=tl.int32)
        s1 = s0 + 1
        if K == 3:
            v2 = tl.load(cells + K * c + 2, mask=m, other=0)
            s2 = s0 + 2
        for jj in tl.static_range(D):
            j = D - 1 - jj
            k0 = tl.load(points + D * v0 + j, mask=m, other=0.0).to(tl.float64)
            k1 = tl.load(points + D * v1 + j, mask=m, other=0.0).to(tl.float64)
            ### the pairs (0, 1), then for three vertices (1, 2) and (0, 1) again
            swap = (k1 < k0) | ((k0 != k0) & (k1 == k1))
            v0, v1 = tl.where(swap, v1, v0), tl.where(swap, v0, v1)
            s0, s1 = tl.where(swap, s1, s0), tl.where(swap, s0, s1)
            k0, k1 = tl.where(swap, k1, k0), tl.where(swap, k0, k1)
            if K == 3:
                k2 = tl.load(points + D * v2 + j, mask=m, other=0.0).to(tl.float64)
                swap = (k2 < k1) | ((k1 != k1) & (k2 == k2))
                v1, v2 = tl.where(swap, v2, v1), tl.where(swap, v1, v2)
                s1, s2 = tl.where(swap, s2, s1), tl.where(swap, s1, s2)
                k1, k2 = tl.where(swap, k2, k1), tl.where(swap, k1, k2)
                swap = (k1 < k0) | ((k0 != k0) & (k1 == k1))
                v0, v1 = tl.where(swap, v1, v0), tl.where(swap, v0, v1)
                s0, s1 = tl.where(swap, s1, s0), tl.where(swap, s0, s1)
        inv = (s0 > s1).to(tl.int64)
        tl.store(vert_out + K * c, v0, mask=m)
        tl.store(vert_out + K * c + 1, v1, mask=m)
        if K == 3:
            inv += (s0 > s2).to(tl.int64) + (s1 > s2).to(tl.int64)
            tl.store(vert_out + K * c + 2, v2, mask=m)
        tl.store(parity_out + c, 1 - 2 * (inv % 2), mask=m)
    ### The float64 arithmetic of the closest weights, each operation as torch's CUDA
    ### kernels evaluate it, launched without contraction (enable_fp_fusion=False). A
    ### sum over the last axis of three is ((x0 + x2) + x1) + 0, one over the vertex
    ### axis ((x0 + x1) + x2) + 0 (identity 0: never -0), a norm the root of ((x0^2 +
    ### x2^2) + x1^2), and a cross product's component an fma. 3-vectors are tuples.
    _TINY = tl.constexpr(torch.finfo(torch.float64).tiny)
    _U64 = tl.constexpr(2.0**-53)
    _INF = tl.constexpr(float("inf"))

    @triton.jit
    def _neg(x):
        """``-x`` as torch's, sign flipped (Triton's ``-x`` is ``0 - x``: +0 at +0)."""
        return x * -1.0

    @triton.jit
    def _sub(x, y):
        return x[0] - y[0], x[1] - y[1], x[2] - y[2]

    @triton.jit
    def _dot(x, y):
        return ((x[0] * y[0] + x[2] * y[2]) + x[1] * y[1]) + 0.0

    @triton.jit
    def _norm(x):
        return tl.sqrt((x[0] * x[0] + x[2] * x[2]) + x[1] * x[1])

    @triton.jit
    def _cross(x, y):
        """``torch.linalg.cross(x, y)``."""
        return (
            tl.fma(x[1], y[2], _neg(x[2] * y[1])),
            tl.fma(x[2], y[0], _neg(x[0] * y[2])),
            tl.fma(x[0], y[1], _neg(x[1] * y[0])),
        )

    @triton.jit
    def _amax(x, y):
        """``torch.amax`` of two values (NaN propagates)."""
        return tl.where((x != x) | (x > y), x, y)

    @triton.jit
    def _select(c, x, y):
        return tl.where(c, x[0], y[0]), tl.where(c, x[1], y[1]), tl.where(c, x[2], y[2])

    @triton.jit
    def _distance(q, w, s):
        """``(q - (w[..., None] * s).sum(1)).norm(dim=-1)``."""
        p0 = ((w[0] * s[0][0] + w[1] * s[1][0]) + w[2] * s[2][0]) + 0.0
        p1 = ((w[0] * s[0][1] + w[1] * s[1][1]) + w[2] * s[2][1]) + 0.0
        p2 = ((w[0] * s[0][2] + w[1] * s[1][2]) + w[2] * s[2][2]) + 0.0
        return _norm((q[0] - p0, q[1] - p1, q[2] - p2))

    @triton.jit
    def _segment_t(q, a, b):
        """:func:`~physicsnemo.experimental.models.isla._geometry._segment_t` (its
        clamps return NaN as it is)."""
        ab = _sub(b, a)
        len2 = _dot(ab, ab)
        t = _dot(_sub(q, a), ab) / tl.where(len2 != len2, len2, tl.maximum(len2, _TINY))
        t = tl.where(len2 > 0, t, 0.0)
        return tl.where(t != t, t, tl.minimum(tl.maximum(t, 0.0), 1.0))

    @triton.jit
    def _segment_distance2(q, a, b, t):
        """:func:`~physicsnemo.experimental.models.isla._geometry._segment_distance2`,
        ``t`` its :func:`_segment_t`."""
        ab = _sub(b, a)
        r = ((q[0] - a[0]) - t * ab[0], (q[1] - a[1]) - t * ab[1], (q[2] - a[2]) - t * ab[2])
        return _dot(r, r)

    @triton.jit
    def _clamp_min(x, low):
        return tl.where(x != x, x, tl.maximum(x, low))

    @triton.jit
    def _ericson(q, s):
        """Ericson's weights, as :func:`~physicsnemo.nn.functional.geometry.sdf._closest_point_weights`."""
        ab, ac = _sub(s[1], s[0]), _sub(s[2], s[0])
        qa, qb, qc = _sub(q, s[0]), _sub(q, s[1]), _sub(q, s[2])
        d1, d2, d3, d4, d5, d6 = _dot(ab, qa), _dot(ac, qa), _dot(ab, qb), _dot(ac, qb), _dot(ab, qc), _dot(ac, qc)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        denom = _clamp_min(va + vb + vc, _TINY)
        t_bc = (d4 - d3) / _clamp_min((d4 - d3) + (d5 - d6), _TINY)
        t_ac = d2 / _clamp_min(d2 - d6, _TINY)
        t_ab = d1 / _clamp_min(d1 - d3, _TINY)
        zero = tl.zeros_like(d1)
        w = (va / denom, vb / denom, vc / denom)
        w = _select((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), (zero, 1.0 - t_bc, t_bc), w)
        w = _select((vb <= 0) & (d2 >= 0) & (d6 <= 0), (1.0 - t_ac, zero, t_ac), w)
        w = _select((d6 >= 0) & (d5 <= d6), (zero, zero, zero + 1.0), w)
        w = _select((vc <= 0) & (d1 >= 0) & (d3 <= 0), (1.0 - t_ab, t_ab, zero), w)
        w = _select((d3 >= 0) & (d4 <= d3), (zero, zero + 1.0, zero), w)
        return _select((d1 <= 0) & (d2 <= 0), (zero + 1.0, zero, zero), w)

    @triton.jit
    def _nearer(d, w, d_best, w_best):
        """The running ``argmin`` of the distances: the first minimum, NaN first."""
        take = (d < d_best) | ((d != d) & (d_best == d_best))
        return tl.where(take, d, d_best), _select(take, w, w_best)

    @triton.jit
    def _two_sum(a, b):
        x = a + b
        bv = x - a
        return x, (a - (x - bv)) + (b - bv)

    @triton.jit
    def _two_product(a, b):
        x = a * b
        ca, cb = 134217729.0 * a, 134217729.0 * b
        ah, bh = ca - (ca - a), cb - (cb - b)
        al, bl = a - ah, b - bh
        return x, al * bl - (((x - ah * bh) - al * bh) - ah * bl)

    @triton.jit
    def _exact_cross(v0, v1, v2, i: tl.constexpr, j: tl.constexpr):
        """The component ``(i, j)`` of ``(v1 - v0) x (v2 - v0)``: the expansion of
        :func:`~physicsnemo.experimental.models.isla._geometry._cross_expansion`,
        summed smallest term first."""
        terms = ()
        for k in tl.static_range(3):
            x, y = (v0, v1, v2)[k], (v1, v2, v0)[k]
            p, pe = _two_product(x[i], y[j])
            r, re = _two_product(x[j], y[i])
            terms = terms + (p, pe, _neg(r), _neg(re))
        expansion = (terms[0],)
        for k in tl.static_range(1, 12):
            t = terms[k]
            grown = ()
            for e in tl.static_range(k):
                t, h = _two_sum(t, expansion[e])
                grown = grown + (h,)
            expansion = grown + (t,)
        total = expansion[0]
        for k in tl.static_range(1, 12):
            total = total + expansion[k]
        return total

    @triton.jit
    def _load_rows(q_ptr, s_ptr, r, m):
        """The queries ``(x, y, z)`` and the triangles ``((x, y, z),) * 3`` of rows ``r``."""
        q = (
            tl.load(q_ptr + 3 * r, mask=m, other=0.0),
            tl.load(q_ptr + 3 * r + 1, mask=m, other=0.0),
            tl.load(q_ptr + 3 * r + 2, mask=m, other=0.0),
        )
        s = ()
        for k in tl.static_range(3):
            v = s_ptr + 9 * r + 3 * k
            x = tl.load(v, mask=m, other=0.0), tl.load(v + 1, mask=m, other=0.0), tl.load(v + 2, mask=m, other=0.0)
            s = s + (x,)
        return q, s

    @triton.jit
    def _unit(q, s):
        return (_norm(q) + _amax(_amax(_norm(s[0]), _norm(s[1])), _norm(s[2]))) * _U64

    @triton.jit
    def _closest_weights_kernel(
        q_ptr, s_ptr, flat_ptr, out, guarded, count, n, HAS_FLAT: tl.constexpr, KAPPA: tl.constexpr,
        ERRBOUND: tl.constexpr, BLOCK: tl.constexpr,
    ):
        """The closest weights of each row, as
        :func:`~physicsnemo.experimental.models.isla._geometry._closest_weights` in three
        dimensions (``KAPPA`` is ``_ERICSON_K u64``), except Ericson's on the guarded
        rows. It appends those to ``guarded`` (``count`` of them) for
        :func:`_accurate_kernel`. A block with no zero-area row skips the segments."""
        r = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        m = r < n
        q, s = _load_rows(q_ptr, s_ptr, r, m)
        zero = tl.zeros([BLOCK], dtype=tl.float64)
        ### Ericson's weights, an edge point recomputed on its edge (ends after the zero)
        w = _ericson(q, s)
        edge = ((w[0] > 0).to(tl.int32) + (w[1] > 0).to(tl.int32) + (w[2] > 0).to(tl.int32)) == 2
        gone = tl.where(w[0] == 0, 0, tl.where(w[1] == 0, 1, tl.where(w[2] == 0, 2, 0)))
        t = _segment_t(q, _select(gone == 0, s[1], s[0]), _select(gone == 2, s[1], s[2]))
        on_edge = (
            tl.where(gone == 0, zero, 1 - t),
            tl.where(gone == 0, 1 - t, tl.where(gone == 1, zero, t)),
            tl.where(gone == 2, zero, t),
        )
        w = _select(edge, on_edge, w)
        ### _thin_bounds' kappa and longest edge
        e1, e2, e3 = _sub(s[1], s[0]), _sub(s[2], s[0]), _sub(s[2], s[1])
        cross2 = tl.zeros([BLOCK], dtype=tl.float64)
        bound2 = tl.zeros([BLOCK], dtype=tl.float64)
        for k in tl.static_range(3):
            left, right = e1[(k + 1) % 3] * e2[(k + 2) % 3], e1[(k + 2) % 3] * e2[(k + 1) % 3]
            x = left - right
            cross2 = cross2 + x * x
            x = ERRBOUND * (tl.abs(left) + tl.abs(right))
            bound2 = bound2 + x * x
        longest2 = _amax(_amax(_dot(e1, e1), _dot(e2, e2)), _dot(e3, e3))
        longest = tl.sqrt(longest2)
        rho_low = (tl.sqrt(cross2) - tl.sqrt(bound2)) / longest2
        kappa = tl.where(rho_low > 0, (1.0 / (rho_low * rho_low * longest)) * KAPPA, _INF)
        ### the guard: _ericson_error not below one unit, except on a zero-area row
        dist = _distance(q, w, s)
        y = (_sub(q, s[0]), _sub(q, s[1]), _sub(q, s[2]))
        l2 = _amax(_amax(_dot(y[0], y[0]), _dot(y[1], y[1])), _dot(y[2], y[2]))
        delta = kappa * l2
        far = tl.minimum(delta, delta * delta / (2 * (dist - delta)), propagate_nan=tl.PropagateNan.ALL)
        eps = tl.where(dist > delta, far, delta)
        eps = tl.where(delta <= longest, eps, _INF)
        guard = ~(eps < _unit(q, s)) & m
        if HAS_FLAT:
            flat = tl.load(flat_ptr + r, mask=m, other=0) != 0
            guard = guard & ~flat
        g = guard.to(tl.int32)
        start = tl.atomic_add(count, tl.sum(g, 0))
        tl.store(guarded + start + tl.cumsum(g, 0) - 1, r, mask=guard)
        if HAS_FLAT:
            if tl.max(flat.to(tl.int32), 0) > 0:
                ### a zero-area cell: the nearer of its edges (0, 1) and (1, 2)
                t1, t2 = _segment_t(q, s[0], s[1]), _segment_t(q, s[1], s[2])
                second = _segment_distance2(q, s[1], s[2], t2) < _segment_distance2(q, s[0], s[1], t1)
                w = _select(flat, _select(second, (zero, 1 - t2, t2), (1 - t1, t1, zero)), w)
        for k in tl.static_range(3):
            tl.store(out + 3 * r + k, w[k], mask=m)

    @triton.jit
    def _accurate_kernel(q_ptr, s_ptr, out, guarded, count, SWITCH: tl.constexpr, BLOCK: tl.constexpr):
        """The guarded rows' weights (``guarded``, ``count`` of them; Ericson's in
        ``out``) switched to the accurate point's where their distances differ by more
        than ``SWITCH`` units, as
        :func:`~physicsnemo.experimental.models.isla._geometry._accurate_weights` and
        :func:`~physicsnemo.experimental.models.isla._geometry._closest_weights`."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        total = tl.load(count)
        if tl.program_id(0) * BLOCK < total:
            m = i < total
            r = tl.load(guarded + i, mask=m, other=0).to(tl.int64)
            q, s = _load_rows(q_ptr, s_ptr, r, m)
            w = (
                tl.load(out + 3 * r, mask=m, other=0.0),
                tl.load(out + 3 * r + 1, mask=m, other=0.0),
                tl.load(out + 3 * r + 2, mask=m, other=0.0),
            )
            zero = tl.zeros([BLOCK], dtype=tl.float64)
            ### the edge points on (0, 1), (0, 2), (1, 2) ...
            t = _segment_t(q, s[0], s[1])
            acc = (1 - t, t, zero)
            d_acc = _distance(q, acc, s)
            t = _segment_t(q, s[0], s[2])
            d_acc, acc = _nearer(_distance(q, (1 - t, zero, t), s), (1 - t, zero, t), d_acc, acc)
            t = _segment_t(q, s[1], s[2])
            d_acc, acc = _nearer(_distance(q, (zero, 1 - t, t), s), (zero, 1 - t, t), d_acc, acc)
            ### ... and the face's foot in the frame of its longest edge AB (the first)
            e1, e2, e3 = _sub(s[1], s[0]), _sub(s[2], s[0]), _sub(s[2], s[1])
            length2 = (_dot(e1, e1), _dot(e2, e2), _dot(e3, e3))
            take = (length2[1] > length2[0]) | ((length2[1] != length2[1]) & (length2[0] == length2[0]))
            best = tl.where(take, 1, 0)
            most = tl.where(take, length2[1], length2[0])
            best = tl.where((length2[2] > most) | ((length2[2] != length2[2]) & (most == most)), 2, best)
            a = _select(best == 2, s[1], s[0])
            b = _select(best == 0, s[1], s[2])
            c = _select(best == 0, s[2], _select(best == 1, s[1], s[0]))
            cross = (_exact_cross(a, b, c, 1, 2), _exact_cross(a, b, c, 2, 0), _exact_cross(a, b, c, 0, 1))
            size = _norm(cross)
            nrm = (cross[0] / size, cross[1] / size, cross[2] / size)
            ab = _sub(b, a)
            lab = _norm(ab)
            e = (ab[0] / lab, ab[1] / lab, ab[2] / lab)
            y = _sub(q, a)
            lam_c = _dot(y, _cross(nrm, e)) / (size / lab)
            lam_b = (_dot(y, e) - lam_c * _dot(_sub(c, a), e)) / lab
            lam_a = 1 - lam_b - lam_c
            face = (
                tl.where(best == 2, lam_c, lam_a),
                tl.where(best == 0, lam_b, tl.where(best == 1, lam_c, lam_a)),
                tl.where(best == 0, lam_c, lam_b),
            )
            on_face = (lam_a >= 0) & (lam_b >= 0) & (lam_c >= 0)
            d_acc, acc = _nearer(tl.where(on_face, tl.abs(_dot(y, nrm)), _INF), face, d_acc, acc)
            ### the switch
            switch = m & (tl.abs(d_acc - _distance(q, w, s)) > SWITCH * _unit(q, s))
            for k in tl.static_range(3):
                tl.store(out + 3 * r + k, acc[k], mask=switch)


if HAS_TRITON:
    def _unspecialized(fn):
        r"""``triton.jit`` of ``fn`` with none of its arguments specialized: Triton
        would compile a variant of an interpolated normals' kernel, a few seconds each,
        for each size that is 1 or a multiple of 16 and each pointer's alignment (the
        pieces' rows are views at an offset), as the cases come."""
        names = [name for name, p in inspect.signature(fn).parameters.items() if p.annotation is inspect.Parameter.empty]
        return triton.jit(fn, do_not_specialize=names, do_not_specialize_on_alignment=names)

    ### The interpolated direction (_facet_normals._interpolated_direction and its
    ### helpers), each operation as the torch code evaluates it, on rows of 3-vectors
    ### (tuples). Sums over a 3-vector's components and over a cell's three corners take
    ### the orders above; the vertex rule's sums over its cone's slots run in slot order
    ### from zero, as there.
    _PI = tl.constexpr(math.pi)
    _NEG_INF = tl.constexpr(float("-inf"))

    @triton.jit
    def _load3(ptr, i, m):
        return tl.load(ptr + i, mask=m, other=0.0), tl.load(ptr + i + 1, mask=m, other=0.0), tl.load(ptr + i + 2, mask=m, other=0.0)

    @triton.jit
    def _flag(ptr, i, m):
        return tl.load(ptr + i, mask=m, other=0) != 0

    @triton.jit
    def _add(x, y):
        return x[0] + y[0], x[1] + y[1], x[2] + y[2]

    @triton.jit
    def _scale(c, x):
        return c * x[0], c * x[1], c * x[2]

    @triton.jit
    def _over(x, c):
        return x[0] / c, x[1] / c, x[2] / c

    @triton.jit
    def _negate(x):
        return _neg(x[0]), _neg(x[1]), _neg(x[2])

    @triton.jit
    def _pick(j, x0, x1, x2):
        """``(x0, x1, x2)[j]`` per row, for scalars or 3-vectors alike."""
        return tl.where(j == 0, x0, tl.where(j == 1, x1, x2))

    @triton.jit
    def _pick3(j, x0, x1, x2):
        return _pick(j, x0[0], x1[0], x2[0]), _pick(j, x0[1], x1[1], x2[1]), _pick(j, x0[2], x1[2], x2[2])

    @triton.jit
    def _safe_div(num, den, ok):
        return num / tl.where(ok, den, 1.0)

    @triton.jit
    def _toward(off):
        """``_facet_normals._direction``."""
        r = _norm(off)
        return _over(off, tl.where(r > 0, r, 1.0))

    @triton.jit
    def _length(v):
        """``_facet_normals._norm``."""
        s2 = _dot(v, v)
        nz = s2 > 0
        return tl.sqrt(tl.where(nz, s2, 1.0)), nz

    @triton.jit
    def _log(p, v):
        c = _dot(p, v)
        w = _sub(v, _scale(c, p))
        s, nz = _length(w)
        return _scale(tl.where(nz, libdevice.atan2(s, c) / s, 1.0 / tl.where(nz, 1.0, c)), w)

    @triton.jit
    def _exp(w, tilt):
        a, nz = _length(tilt)
        return _add(_scale(tl.where(nz, libdevice.cos(a), 1.0), w), _scale(tl.where(nz, libdevice.sin(a) / a, 1.0), tilt))

    @triton.jit
    def _transport(tilt, c, w):
        num, den = _dot(tilt, w), 1 + _dot(c, w)
        return _sub(tilt, _scale(_safe_div(num, den, den != 0), _add(c, w)))

    @triton.jit
    def _winding(t0, t1, t2, normal):
        return tl.where(_dot(normal, _cross(_sub(t1, t0), _sub(t2, t0))) >= 0, 1.0, -1.0)

    @triton.jit
    def _edge_tilt(w, e, n_f, n_g, v_f, v_g, border):
        """``_facet_normals._edge_tilt``: the direction ``read`` on the edge's arc and the tilt there."""
        n_g = _select(border, _negate(n_f), n_g)
        v_g = _select(border, _negate(v_f), v_g)
        e = _toward(e)
        phi = tl.where(border, _PI, libdevice.atan2(_dot(e, _cross(n_f, n_g)), _dot(n_f, n_g)))
        half = 0.5 * phi
        m = _add(_scale(libdevice.cos(half), n_f), _scale(libdevice.sin(half), _cross(e, n_f)))
        s = tl.where(_dot(w, m) >= 0, 1.0, -1.0)
        p_f, p_g, m = _scale(s, n_f), _scale(s, n_g), _scale(s, m)
        read = _toward(_sub(w, _scale(_dot(w, e), e)))
        turn = libdevice.atan2(_dot(e, _cross(m, read)), _dot(m, read))
        tau = 0.5 + tl.where(phi != 0, turn / tl.where(phi != 0, phi, 1.0), 0.0)
        read = _select(tau < 0, p_f, _select(tau > 1, p_g, read))
        tau = tl.where(tau != tau, tau, tl.minimum(tl.maximum(tau, 0.0), 1.0))
        t_f, t_g = _log(p_f, _scale(s, v_f)), _log(p_g, _scale(s, v_g))
        a = (1 - tau) * _dot(t_f, e) + tau * _dot(t_g, e)
        b = (1 - tau) * _dot(t_f, _cross(e, p_f)) + tau * _dot(t_g, _cross(e, p_g))
        return read, _add(_scale(a, e), _scale(b, _cross(e, read)))

    @triton.jit
    def _first_max(v, k, best, best_k):
        """The running ``argmax``: the first maximum, NaN first."""
        take = (v > best) | ((v != v) & (best == best))
        return tl.where(take, v, best), tl.where(take, k, best_k)

    @triton.jit
    def _cone_direction(omega, cone, m, edges, present, count, rules, arc, border, side, corners, values, interior, width):
        """``_facet_normals._cone_direction`` at the unit ``omega`` of rows ``m`` from the
        vertices of cone rows ``cone``, the cones' slots ``width``, their vertices'
        edges ``count``: the slots run to the most edges of the block's vertices (each
        vertex's edges fill its first slots, and an empty slot adds exact zeros there)."""
        zero = tl.zeros_like(omega[0])
        none = (zero, zero, zero)
        num, total, at_value, n_at, on_value, n_on = none, zero, none, zero, none, zero
        side_max, side_k = zero + _NEG_INF, cone * 0
        edge_max, edge_k = zero + _NEG_INF, cone * 0
        outside = cone < 0
        for k in range(tl.max(tl.load(count + cone, mask=m, other=0), 0)):
            slot = cone * width + k
            e = _load3(edges, 3 * slot, m)
            sd = _flag(side, slot, m)
            ca, cb = _load3(corners, 6 * slot, m), _load3(corners, 6 * slot + 3, m)
            xa, xb = _load3(values, 6 * slot, m), _load3(values, 6 * slot + 3, m)
            ca_w, cb_w = _dot(ca, omega), _dot(cb, omega)
            da, db = _sub(ca, _scale(ca_w, omega)), _sub(cb, _scale(cb_w, omega))
            sa, sb = _norm(da), _norm(db)
            ra, rb = libdevice.atan2(sa, ca_w), libdevice.atan2(sb, cb_w)
            cross = tl.abs(_dot(_cross(da, db), omega))
            dot = _dot(da, db)
            e_dot = _dot(e, omega)
            at = sd & (sa == 0)
            ends = (sa == 0) | (sb == 0)
            on = sd & ~ends & (dot < 0) & ((e_dot == 0) | (cross == 0))
            generic = sd & ~ends & ~on
            acute = dot >= 0
            tan = tl.where(
                acute, _safe_div(cross, sa * sb + dot, generic & acute), _safe_div(sa * sb - dot, cross, generic & ~acute)
            )
            wa, wb = _safe_div(tan, ra, generic), _safe_div(tan, rb, generic)
            ta, tb = _transport(xa, ca, omega), _transport(xb, cb, omega)
            lerp = _over(_add(_scale(rb, ta), _scale(ra, tb)), tl.where(on, ra + rb, 1.0))
            num = _add(num, _select(generic, _add(_scale(wa, ta), _scale(wb, tb)), none))
            total = total + tl.where(generic, wa + wb, 0.0)
            at_value = _add(at_value, _select(at, ta, none))
            n_at = n_at + at.to(tl.float64)
            on_value = _add(on_value, _select(on, lerp, none))
            n_on = n_on + on.to(tl.float64)
            by_side = tl.where(sd, e_dot, _NEG_INF)
            outside = outside | (by_side > 0)
            side_max, side_k = _first_max(by_side, k, side_max, side_k)
            edge_max, edge_k = _first_max(tl.where(_flag(present, slot, m), e_dot, _NEG_INF), k, edge_max, edge_k)
        tilt = _select(
            n_at > 0,
            _over(at_value, tl.where(n_at > 0, n_at, 1.0)),
            _select(n_on > 0, _over(on_value, tl.where(n_on > 0, n_on, 1.0)), _over(num, tl.where(total > 0, total, 1.0))),
        )
        solid = _flag(interior, cone, m)
        guard = (outside | ~solid) & m
        if tl.max(guard.to(tl.int32), 0) > 0:
            ### outside K by rounding, or a cone with no interior: the tilt of one edge's
            ### rule, read where omega meets its arc and carried to omega
            slot = cone * width + tl.where(solid, side_k, edge_k)
            rule = 15 * slot
            n_f, n_g = _load3(rules, rule, m), _load3(rules, rule + 3, m)
            v_f, v_g, e_f = _load3(rules, rule + 6, m), _load3(rules, rule + 9, m), _load3(rules, rule + 12, m)
            read, edge = _edge_tilt(omega, e_f, n_f, n_g, v_f, v_g, _flag(border, slot, m))
            edge = _select(_flag(arc, slot, m), _transport(edge, read, omega), none)
            tilt = _select(guard, edge, tilt)
        return _exp(omega, tilt)

    @_unspecialized
    def _corner_normals_kernel(normals, weights, order, first, count, out, n, longest, BLOCK: tl.constexpr):
        """``_facet_normals._corner_normals`` of triangles: each corner's sum over the
        corners at its vertex (``order``, from its ``first`` slot, ``count`` of them),
        ``longest`` rounds."""
        i = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        m = i < n
        own = _load3(normals, 3 * (i // 3), m)
        start, size = tl.load(first + i, mask=m, other=0), tl.load(count + i, mask=m, other=0)
        zero = tl.zeros([BLOCK], dtype=tl.float64)
        acc = (zero, zero, zero)
        for o in range(longest):
            other = tl.load(order + tl.minimum(start + o, n - 1), mask=m, other=0)
            n_g = _load3(normals, 3 * (other // 3), m)
            c = _dot(own, n_g)
            c = tl.where(c != c, c, tl.maximum(c, 0.0))
            w = tl.where(o < size, tl.load(weights + other, mask=m, other=0.0), 0.0) * (c * c)
            acc = _add(acc, _scale(w, n_g))
        length = _norm(acc)
        good = length > 0
        res = _select(good, _over(acc, tl.where(good, length, 1.0)), own)
        for c in tl.static_range(3):
            tl.store(out + 3 * i + c, res[c], mask=m)

    @_unspecialized
    def _cone_values_kernel(
        corners, e_f, n_f, n_g, c_f, c_g, border, arc, neighbours, ends, third_f, third_g, out, n, BLOCK: tl.constexpr
    ):
        """The edge rule's tilts at each edge's two side corners, as
        ``_facet_normals._vertex_cones`` gives them: toward a cell's corner normal at a
        corner that is that cell's normal (the corner's neighbour, ``ends``, is the
        cell's third vertex, ``neighbours[ends]``), else the edge rule's carried to the
        corner."""
        r = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        m = r < n
        ef, nf, ng = _load3(e_f, 3 * r, m), _load3(n_f, 3 * r, m), _load3(n_g, 3 * r, m)
        cf, cg = _load3(c_f, 3 * r, m), _load3(c_g, 3 * r, m)
        bd, on_arc = _flag(border, r, m), _flag(arc, r, m)
        tf, tg = tl.load(third_f + r, mask=m, other=0), tl.load(third_g + r, mask=m, other=0)
        zero = tl.zeros([BLOCK], dtype=tl.float64)
        for j in tl.static_range(2):
            c = _load3(corners, 6 * r + 3 * j, m)
            end = tl.load(neighbours + tl.load(ends + j * n + r, mask=m, other=0), mask=m, other=0)
            read, tilt = _edge_tilt(c, ef, nf, ng, cf, cg, bd)
            value = _select(on_arc, _transport(tilt, read, c), (zero, zero, zero))
            hit_f, hit_g = on_arc & (end == tf), on_arc & (end == tg)
            cn = _select(hit_g, cg, cf)
            target = _select(_dot(c, _select(hit_g, ng, nf)) >= 0, cn, _negate(cn))
            res = _select(hit_f | hit_g, _log(c, target), value)
            for k in tl.static_range(3):
                tl.store(out + 6 * r + 3 * j + k, res[k], mask=m)

    @_unspecialized
    def _orientation_filter_kernel(points, at, sign, proven, n, ERRBOUND: tl.constexpr, BLOCK: tl.constexpr):
        """``_facet_normals._orientation_filter`` of the rows ``(a, b, c, d)`` of
        ``points`` at the indices ``at`` ``(4, n)``: Shewchuk's float64 orientation
        determinant, its permanent and the axis-plane test, each operation as the
        torch code's; the sign as ``torch.sign(det).long()`` (0 at NaN)."""
        r = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        m = r < n
        a = _load3(points, 3 * tl.load(at + r, mask=m, other=0), m)
        b = _load3(points, 3 * tl.load(at + n + r, mask=m, other=0), m)
        c = _load3(points, 3 * tl.load(at + 2 * n + r, mask=m, other=0), m)
        d = _load3(points, 3 * tl.load(at + 3 * n + r, mask=m, other=0), m)
        ad, bd, cd = _sub(a, d), _sub(b, d), _sub(c, d)
        adx, ady, adz = ad[0], ad[1], ad[2]
        bdx, bdy, bdz = bd[0], bd[1], bd[2]
        cdx, cdy, cdz = cd[0], cd[1], cd[2]
        bdxcdy, cdxbdy = bdx * cdy, cdx * bdy
        cdxady, adxcdy = cdx * ady, adx * cdy
        adxbdy, bdxady = adx * bdy, bdx * ady
        det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady)
        permanent = (
            (tl.abs(bdxcdy) + tl.abs(cdxbdy)) * tl.abs(adz)
            + (tl.abs(cdxady) + tl.abs(adxcdy)) * tl.abs(bdz)
            + (tl.abs(adxbdy) + tl.abs(bdxady)) * tl.abs(cdz)
        )
        plane = (
            ((adx == 0) & (bdx == 0) & (cdx == 0))
            | ((ady == 0) & (bdy == 0) & (cdy == 0))
            | ((adz == 0) & (bdz == 0) & (cdz == 0))
        )
        tl.store(sign + r, (det > 0).to(tl.int64) - (det < 0).to(tl.int64), mask=m)
        tl.store(proven + r, ((tl.abs(det) > ERRBOUND * permanent) | plane).to(tl.uint8), mask=m)

    @_unspecialized
    def _interpolated_direction_kernel(
        x, points, cells, idx, weights, tied, on_wall, u,
        normals, valid, corner_normals, partner, partner_slots, manifold, edge_border,
        vertices, n_vertices, steps, edges, present, count, rules, arc, border, side, corners, values, interior, width,
        rows, out, n, BLOCK: tl.constexpr,
    ):  # fmt: skip
        """``_facet_normals._interpolated_direction`` of the ``n`` rows ``rows``: inside
        the closest cell, the edge rule and the vertex rule (``steps`` the bisection
        steps of a cone's row among ``n_vertices``), each row where it applies."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        r = tl.load(rows + i, mask=m, other=0)
        q = _load3(x, 3 * r, m)
        f = tl.load(idx + r, mask=m, other=0)
        v0 = tl.load(cells + 3 * f, mask=m, other=0)
        v1 = tl.load(cells + 3 * f + 1, mask=m, other=0)
        v2 = tl.load(cells + 3 * f + 2, mask=m, other=0)
        t0, t1, t2 = _load3(points, 3 * v0, m), _load3(points, 3 * v1, m), _load3(points, 3 * v2, m)
        w = _load3(weights, 3 * r, m)
        uu = _load3(u, 3 * r, m)
        wall = _flag(on_wall, r, m)
        pos0, pos1, pos2 = w[0] > 0, w[1] > 0, w[2] > 0
        region = pos0.to(tl.int32) + pos1.to(tl.int32) + pos2.to(tl.int32)
        n_c = _load3(normals, 3 * f, m)
        nc0, nc1, nc2 = _load3(corner_normals, 9 * f, m), _load3(corner_normals, 9 * f + 3, m), _load3(corner_normals, 9 * f + 6, m)
        use = _flag(valid, f, m) & ~_flag(tied, r, m)
        ### Inside a cell: the projection's weights (their values: the search's, where finite).
        e1, e2, rr = _sub(t1, t0), _sub(t2, t0), _sub(q, t0)
        g11, g12, g22 = _dot(e1, e1), _dot(e1, e2), _dot(e2, e2)
        r1, r2 = _dot(rr, e1), _dot(rr, e2)
        det = g11 * g22 - g12 * g12
        ok = det > 0
        b1, b2 = _safe_div(g22 * r1 - g12 * r2, det, ok), _safe_div(g11 * r2 - g12 * r1, det, ok)
        b = _select(ok, ((1 - b1) - b2, b1, b2), w)
        b = (w[0] + (b[0] - b[0]), w[1] + (b[1] - b[1]), w[2] + (b[2] - b[2]))
        mix = (
            ((b[0] * nc0[0] + b[1] * nc1[0]) + b[2] * nc2[0]) + 0.0,
            ((b[0] * nc0[1] + b[1] * nc1[1]) + b[2] * nc2[1]) + 0.0,
            ((b[0] * nc0[2] + b[1] * nc1[2]) + b[2] * nc2[2]) + 0.0,
        )
        size = _norm(mix)
        good = size > 0
        res = _over(mix, tl.where(good, size, 1.0))
        res = _select(_dot(uu, n_c) >= 0, res, _negate(res))
        use = use & tl.where(region == 3, good, True)
        ### Inside an edge: the edge rule between the two cells' interpolated corner normals.
        on_edge = (region == 2) & use & m
        if tl.max(on_edge.to(tl.int32), 0) > 0:
            k = tl.where(~pos0, 0, tl.where(~pos1, 1, 2))
            ia, ib = (k + 1) % 3, (k + 2) % 3
            a = _pick3(ia, t0, t1, t2)
            ab = _sub(_pick3(ib, t0, t1, t2), a)
            ab2 = _dot(ab, ab)
            s = _safe_div(_dot(_sub(q, a), ab), ab2, ab2 > 0)
            s = _pick(ib, w[0], w[1], w[2]) + (s - s)
            omega = _select(wall, uu, _toward(_sub(q, _add(a, _scale(s, ab)))))
            h = 3 * f + k
            g = tl.load(partner + h, mask=m, other=0) // 3
            ga, gb = tl.load(partner_slots + 2 * h, mask=m, other=0), tl.load(partner_slots + 2 * h + 1, mask=m, other=0)
            cfa, cga = _load3(corner_normals, 9 * f + 3 * ia, m), _load3(corner_normals, 9 * g + 3 * ga, m)
            n_f = _add(cfa, _scale(s, _sub(_load3(corner_normals, 9 * f + 3 * ib, m), cfa)))
            n_g = _add(cga, _scale(s, _sub(_load3(corner_normals, 9 * g + 3 * gb, m), cga)))
            e = _scale(_winding(t0, t1, t2, n_c), ab)
            at_border = _flag(edge_border, h, m)
            read, tilt = _edge_tilt(omega, e, n_c, _load3(normals, 3 * g, m), n_f, n_g, at_border)
            res = _select(on_edge, _exp(read, tilt), res)
            use = tl.where(on_edge, _flag(manifold, h, m) | at_border, use)
        ### At a vertex: the vertex rule over its cone (its row by bisection: the vertices
        ### are sorted).
        at_vertex = (region == 1) & use & m
        if tl.max(at_vertex.to(tl.int32), 0) > 0:
            vertex = _pick(tl.where(pos0, 0, tl.where(pos1, 1, 2)), v0, v1, v2)
            omega = _select(wall, uu, _toward(_sub(q, _load3(points, 3 * vertex, m))))
            low, high = vertex * 0, vertex * 0 + n_vertices
            for _ in range(steps):
                open_ = low < high
                mid = (low + high) // 2
                right = open_ & (tl.load(vertices + mid, mask=open_ & at_vertex, other=0) < vertex)
                low, high = tl.where(right, mid + 1, low), tl.where(open_ & ~right, mid, high)
            cone = tl.where(at_vertex, low, 0)
            turned = _cone_direction(
                omega, cone, at_vertex, edges, present, count, rules, arc, border, side, corners, values, interior, width
            )
            res = _select(at_vertex, turned, res)
        res = _select(use, res, uu)
        for c in tl.static_range(3):
            tl.store(out + 3 * r + c, res[c], mask=m)


def run_start(new: torch.Tensor) -> torch.Tensor:
    r"""``torch.cummax(torch.where(new, arange, 0), 0).values`` for a boolean ``(N,)``:
    for each position, the last position at or before it where ``new`` holds."""
    n = new.shape[0]

    def reference():
        return torch.cummax(torch.where(new, torch.arange(n, device=new.device), 0), 0).values

    if not _usable(new) or n == 0:
        return reference()
    return _search(lambda: _run_start(new, n), reference)


def _run_start(new: torch.Tensor, n: int) -> torch.Tensor:
    flags = new.to(torch.int8).contiguous()
    blocks = triton.cdiv(n, _SCAN_BLOCK)
    last = torch.empty(blocks, dtype=torch.int64, device=new.device)
    _block_last_start_kernel[(blocks,)](flags, last, n, BLOCK=_SCAN_BLOCK)
    before = torch.cat([last.new_zeros(1), torch.cummax(last, 0).values[:-1]])
    out = torch.empty(n, dtype=torch.int64, device=new.device)
    _run_start_kernel[(blocks,)](flags, before, out, n, BLOCK=_SCAN_BLOCK)
    return out


def canonical_cells(points: torch.Tensor, cells: torch.Tensor, reference):
    r"""``reference(points, cells)`` (the reference's
    :func:`~physicsnemo.experimental.models.isla._geometry._canonical_cells`) by one
    Triton kernel on CUDA, for segments and triangles in two and three dimensions."""
    k, d = cells.shape[1], points.shape[1]
    if not _usable(points) or k not in (2, 3) or d not in (2, 3) or cells.shape[0] == 0:
        return reference(points, cells)
    return _search(lambda: _canonical_cells(points, cells, k, d), lambda: reference(points, cells))


def _canonical_cells(points, cells, k: int, d: int):
    n = cells.shape[0]
    vert = torch.empty_like(cells)
    parity = torch.empty(n, dtype=torch.int64, device=cells.device)
    _canonical_kernel[(triton.cdiv(n, _CELL_BLOCK),)](
        points.contiguous(), cells.contiguous(), vert, parity, n, K=k, D=d, BLOCK=_CELL_BLOCK
    )
    return vert, parity


def closest_weights(q, simplex, flat, reference, ericson_k, switch_units, orient_errbound):
    r"""``reference(q, simplex, flat)`` (the reference's
    :func:`~physicsnemo.experimental.models.isla._geometry._closest_weights` of
    triangles: Ericson's weights, the edge points recomputed, the thin-cell guard and
    the accurate point of each guarded pair, the zero-area cells' segments) by two
    Triton kernels on CUDA, the second on the guarded pairs alone. ``ericson_k``,
    ``switch_units`` and ``orient_errbound`` are the reference's constants
    ``_ERICSON_K``, ``_SWITCH_UNITS`` and ``_ORIENT_ERRBOUND``. The reference itself
    runs where an input is not contiguous, since its sums over a strided axis may take
    another order."""
    n = q.shape[0]
    contiguous = q.is_contiguous() and simplex.is_contiguous() and (flat is None or flat.is_contiguous())
    if not _usable(q) or n == 0 or not contiguous:
        return reference(q, simplex, flat)
    return _search(
        lambda: _closest_weights(q, simplex, flat, ericson_k, switch_units, orient_errbound), lambda: reference(q, simplex, flat)
    )


def _closest_weights(q, simplex, flat, ericson_k, switch_units, orient_errbound):
    n = q.shape[0]
    out = torch.empty_like(q)
    guarded = torch.empty(n, dtype=torch.int32, device=q.device)
    count = torch.zeros(1, dtype=torch.int32, device=q.device)
    _closest_weights_kernel[(triton.cdiv(n, _CELL_BLOCK),)](
        q, simplex, q if flat is None else flat, out, guarded, count, n, HAS_FLAT=flat is not None,
        KAPPA=ericson_k * 2.0**-53, ERRBOUND=orient_errbound, BLOCK=_CELL_BLOCK, enable_fp_fusion=False,
    )
    ### One program per block of rows that may be guarded; those past the count return.
    _accurate_kernel[(triton.cdiv(n, _ACCURATE_BLOCK),)](
        q, simplex, out, guarded, count, SWITCH=switch_units, BLOCK=_ACCURATE_BLOCK, num_warps=2, enable_fp_fusion=False
    )
    return out


def interpolated_direction(x, points, cells, idx, weights, tied, on_wall, u, tables, reference):
    r"""``reference(x, points, cells, idx, weights, tied, on_wall, u, tables)`` (the
    reference's :func:`~physicsnemo.experimental.models.isla._facet_normals._interpolated_direction`
    on a triangle surface's facet tables) by one Triton kernel (:func:`_facet_usable`)."""
    cones = tables.cones
    floats = (x, points, weights, u, tables.normals, tables.corner_normals, cones.edges, cones.rules, cones.corners, cones.values)
    if not _facet_usable(*floats) or x.shape[0] == 0:
        return reference(x, points, cells, idx, weights, tied, on_wall, u, tables)
    return _facet(
        lambda: _interpolated_direction(x, points, cells, idx, weights, tied, on_wall, u, tables),
        lambda: reference(x, points, cells, idx, weights, tied, on_wall, u, tables),
    )


def _flags(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _interpolated_direction(x, points, cells, idx, weights, tied, on_wall, u, tables):
    cones = tables.cones
    n, n_u = x.shape[0], cones.vertices.shape[0]
    ### The rows in the order of their rule (vertex, edge, then the cell's), so that
    ### each block of rows runs one rule: a block computes a rule for all its rows
    ### where any of them takes it.
    rule = torch.where(tables.valid[idx] & ~tied, (weights > 0).sum(-1), 3)
    rows = torch.argsort(rule)
    out = torch.empty_like(x)
    _interpolated_direction_kernel[(triton.cdiv(n, _DIRECTION_BLOCK),)](
        x.contiguous(), points.contiguous(), cells.contiguous(), idx.contiguous(), weights.contiguous(),
        _flags(tied), _flags(on_wall), u.contiguous(), tables.normals.contiguous(), _flags(tables.valid),
        tables.corner_normals.contiguous(), tables.partner.contiguous(), tables.partner_slots.contiguous(),
        _flags(tables.manifold), _flags(tables.border), cones.vertices.contiguous(), n_u, n_u.bit_length(),
        cones.edges.contiguous(), _flags(cones.present), cones.present.sum(1), cones.rules.contiguous(),
        _flags(cones.arc), _flags(cones.border), _flags(cones.side), cones.corners.contiguous(),
        cones.values.contiguous(), _flags(cones.interior), cones.edges.shape[1], rows, out, n,
        BLOCK=_DIRECTION_BLOCK, num_warps=_DIRECTION_WARPS, enable_fp_fusion=False,
        extern_libs={"libdevice": torch_libdevice()},
    )  # fmt: skip
    return out


def corner_normals(normals, weights, order, first, count, longest: int, reference):
    r"""``reference()`` (the reference's
    :func:`~physicsnemo.experimental.models.isla._facet_normals._corner_normals` of
    triangles, its corners ``order``ed by vertex with each one's ``first`` slot and
    ``count``) by one Triton kernel (:func:`_facet_usable`): ``(F, 3, 3)``."""
    if not _facet_usable(normals, weights) or order.numel() == 0:
        return reference()
    return _facet(lambda: _corner_normals(normals, weights, order, first, count, longest), reference)


def _corner_normals(normals, weights, order, first, count, longest: int):
    n = order.shape[0]
    out = torch.empty(n, 3, dtype=normals.dtype, device=normals.device)
    _corner_normals_kernel[(triton.cdiv(n, _CELL_BLOCK),)](
        normals.contiguous(), weights.contiguous(), order.contiguous(), first.contiguous(), count.contiguous(), out, n,
        longest, BLOCK=_CELL_BLOCK, enable_fp_fusion=False,
    )  # fmt: skip
    return out.view(-1, 3, 3)


def cone_values(corners, e_f, n_f, n_g, c_f, c_g, border, arc, neighbours, ends, third_f, third_g, reference):
    r"""``reference()`` (the edge rule's tilts at the side corners ``corners`` ``(E, 2,
    3)`` of :func:`~physicsnemo.experimental.models.isla._facet_normals._vertex_cones`,
    ``neighbours[ends]`` the corners' neighbours, ``ends`` ``(2, E)``) by one Triton
    kernel (:func:`_facet_usable`): ``(E, 2, 3)``."""
    if not _facet_usable(corners, e_f, n_f, n_g, c_f, c_g) or corners.shape[0] == 0:
        return reference()
    return _facet(
        lambda: _cone_values(corners, e_f, n_f, n_g, c_f, c_g, border, arc, neighbours, ends, third_f, third_g), reference
    )


def _cone_values(corners, e_f, n_f, n_g, c_f, c_g, border, arc, neighbours, ends, third_f, third_g):
    n = corners.shape[0]
    out = torch.empty(n, 2, 3, dtype=corners.dtype, device=corners.device)
    _cone_values_kernel[(triton.cdiv(n, _DIRECTION_BLOCK),)](
        corners.contiguous(), e_f.contiguous(), n_f.contiguous(), n_g.contiguous(), c_f.contiguous(), c_g.contiguous(),
        _flags(border), _flags(arc), neighbours.contiguous(), ends.contiguous(), third_f.contiguous(),
        third_g.contiguous(), out, n, BLOCK=_DIRECTION_BLOCK, num_warps=_DIRECTION_WARPS, enable_fp_fusion=False,
        extern_libs={"libdevice": torch_libdevice()},
    )  # fmt: skip
    return out


def orientation_filter(points, at, errbound, reference):
    r"""``reference()`` (the reference's
    :func:`~physicsnemo.experimental.models.isla._facet_normals._orientation_filter` of
    the rows ``(a, b, c, d)`` of ``points`` ``(V, 3)`` at the indices ``at`` ``(4, n)``,
    ``errbound`` its ``_ORIENT3D_ERRBOUND``) by one Triton kernel, which gathers the
    rows itself (:func:`_facet_usable`): the sign ``(n,)`` int64 and whether it is
    proven ``(n,)``."""
    if not _facet_usable(points) or at.shape[1] == 0:
        return reference()
    return _facet(lambda: _orientation_filter(points, at, errbound), reference)


def _orientation_filter(points, at, errbound):
    n = at.shape[1]
    sign = torch.empty(n, dtype=torch.int64, device=points.device)
    proven = torch.empty(n, dtype=torch.bool, device=points.device)
    _orientation_filter_kernel[(triton.cdiv(n, _CELL_BLOCK),)](
        points.contiguous(), at.contiguous(), sign, _flags(proven), n, ERRBOUND=errbound, BLOCK=_CELL_BLOCK,
        enable_fp_fusion=False,
    )  # fmt: skip
    return sign, proven
