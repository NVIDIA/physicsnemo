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

r"""The kernel basis with its pair invariants fused in (Triton). Between forward and
backward it keeps nothing per pair but the basis that the fused read consumes.

The reference (:func:`~physicsnemo.experimental.models.isla._tree_read._chunked_basis_from_plan`)
builds each chunk's pair invariants (:func:`~physicsnemo.experimental.models.isla._tree_read.tree_pair_invariants`)
and runs the basis MLP (:class:`~physicsnemo.experimental.models.isla._tree_read._KernelBasis`)
on them under a checkpoint: a dozen tensor ops per chunk and per layer, each a pass
over every pair. Here one kernel computes, per tile of pairs, the invariants (from the
plan's indices and the points' and sources' geometry), the three layers, and the
basis. The backward kernel rebuilds them per tile and sums the MLP's weight and bias
gradients.

The arithmetic is the reference's but for summation order:

- The invariants are float32, with IEEE division and square root and libdevice's
  logarithm, and each sum of two or three products in the order of PyTorch's
  reductions.
- Each linear layer is a dot product of operands in the MLP's dtype, accumulated in
  float32, plus its bias, rounded to that dtype. Under autocast the invariants, the
  weights and biases, and every layer's output are rounded to bfloat16 (or float16),
  as autocast's GEMMs do. In float32 the dots are IEEE (no TF32). In a process that
  opts into float32 emulation (:func:`~._triton.float32_dot_precision`), each float32
  dot instead splits its operands into three bfloat16 terms and sums six of their
  nine products on the tensor cores (``input_precision="bf16x6"``): float32 accuracy
  (its error against float64 is the IEEE dot's), not its bits; where the installed
  Triton cannot build that, the dots stay IEEE (:mod:`._fallback`).
- Under autocast, GELU (the erf form) is PyTorch's own. Its 16-bit input indexes a
  table of PyTorch's float32 GELU and of its gradient factor at every 16-bit value
  (:func:`_gelu_tables`). That is bitwise what PyTorch's bfloat16 and float16 kernels
  compute: they run the float32 kernel on the upcast input and round. (Triton's
  libdevice ``erf`` differs from CUDA's ``erff`` in the last bit at a few hundred
  inputs.) The tables are read in the layout of the activations (:func:`_gather`).
- In float32, GELU is computed from the erf form, to float32 roundoff of PyTorch's.
- The backward rounds every layer's input gradient to the MLP's dtype, as the
  reference GEMMs' outputs are. Each chunk's weight and bias gradients are float32
  sums over its pairs, rounded once to that dtype. Autograd sums the chunks' through
  one cast of the weights per forward pass (:func:`mlp_weights`), as it sums the
  reference's through autocast's cached cast.

On Blackwell GPUs and a Triton they are tested on, the 16-bit MLP's kernels and the
float32 MLP's IEEE forward (not under float32 emulation) are the Gluon kernels of :mod:`._fused_basis_gluon`
(:func:`gluon_kernels`): the same function, the basis bit for bit, the 16-bit gradients
in another summation order.
"""

from __future__ import annotations

import functools
import importlib

import torch
from torch.autograd.function import once_differentiable

from physicsnemo.experimental.models.isla import _fallback, _triton
from physicsnemo.experimental.models.isla._triton import (
    HAS_TRITON,
    libdevice,
    tl,
    triton,
)

#: Pairs per tile and warps per program of the forward and backward basis kernels, and
#: the backward's programs per multiprocessor (each sums the weight gradients of its
#: tiles). Launch constants tuned on Blackwell-class GPUs; re-tune them when the kernels
#: or Triton change. The outputs depend on the tile sizes at most through summation
#: order. The backward's program count follows the GPU's multiprocessor count, so its
#: float32 weight-gradient sums group by GPU model: deterministic on one model, not
#: bitwise across models. 12 programs per multiprocessor is a multiple of the 2 or 3
#: that one holds at once (by the kernel's registers), so no last wave runs part-empty.
BASIS_BLOCK = 128
BASIS_WARPS = 8
#: Pairs per tile and warps per program of the forward kernel in float32 (its IEEE dots
#: run on the CUDA cores; under float32 emulation, on the tensor cores), launch constants
#: like the above. A tile of 128 pairs at 4 warps spills registers to local memory, and
#: the spilled kernel's time then varies with where its code and its operands sit in
#: memory; at 64 pairs it spills a few bytes at most, and its time does not move.
BASIS_BLOCK_FLOAT32 = 64
BASIS_WARPS_FLOAT32 = 4
BACKWARD_BLOCK = 32
BACKWARD_WARPS = 4
BACKWARD_PROGRAMS_PER_SM = 12

#: The Triton versions and the GPUs (CUDA compute capabilities 10.0 and 10.3,
#: Blackwell) on which the Gluon kernels (:mod:`._fused_basis_gluon`) are tested. Gluon (``triton.experimental.gluon``) is
#: experimental and can change in any Triton release, so the Gluon kernels run only
#: where they are tested (:func:`gluon_kernels`); elsewhere the Triton kernels below run.
GLUON_TRITON_VERSIONS = ("3.7.1",)
GLUON_CAPABILITIES = ((10, 0), (10, 3))
_GLUON = "Gluon kernel basis"
#: The message of a Triton the Gluon kernels are not tested on, once told (once per process).
_UNTESTED_TOLD: set[str] = set()


def _pow2_at_least_16(n: int) -> bool:
    r"""Whether ``n`` is a power of two of at least 16."""
    return n >= 16 and n & (n - 1) == 0


def unsupported_reason(basis: torch.nn.Module, geometry: dict) -> str | None:
    r"""Why the fused basis does not apply to ``basis`` (a ``_KernelBasis``) on one case's
    ``geometry`` (the keyword arguments of ``tree_pair_invariants``), or ``None`` when
    it does. It needs Triton importable, CUDA float32 geometry and parameters, two or
    three dimensions, power-of-two hidden and basis widths of at least 16, and either no
    autocast or a bfloat16 or float16 autocast with its weight cache on (the reference
    then casts the weights once per forward pass)."""
    if not HAS_TRITON:
        return "Triton with libdevice is not importable"
    if not _fallback.enabled("fused kernel basis"):
        return "its kernels cannot be built on this torch and Triton (it fell back)"
    lin = (basis.net[0], basis.net[2], basis.net[4])
    params = [t for m in lin for t in (m.weight, m.bias) if t is not None]
    geo = [geometry[k] for k in ("query_r", "query_n", "query_wall", "src_r", "src_n", "g_unit")]
    if geometry["src_vecs"] is not None:
        geo.append(geometry["src_vecs"])
    if not all(t.is_cuda and t.dtype == torch.float32 for t in geo + params):
        return "the geometry or the basis MLP's parameters are not CUDA float32"
    if torch.is_autocast_enabled("cuda") and not (
        torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16) and torch.is_autocast_cache_enabled()
    ):
        return "autocast is not bfloat16 or float16 with its weight cache on"
    if geometry["query_r"].shape[1] not in (2, 3):
        return "the geometry is not two- or three-dimensional"
    if not (_pow2_at_least_16(lin[0].out_features) and _pow2_at_least_16(lin[2].out_features)):
        return "the basis MLP's hidden or basis width is not a power of two of at least 16"
    return None


def mlp_weights(basis: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    r"""The basis MLP's weights and biases ``(W1, b1, W2, b2, W3, b3)`` as its layers
    read them. Under autocast on their device, each is cast to the autocast dtype once
    per forward pass, as autocast caches one cast of each for every chunk; otherwise they
    are the parameters themselves. A layer without a bias (the last one of
    ``_KernelBasis``) gets exact zeros."""
    params = [
        t if t is not None else m.weight.new_zeros(m.out_features)
        for m in (basis.net[0], basis.net[2], basis.net[4])
        for t in (m.weight, m.bias)
    ]
    dev = params[0].device.type
    if torch.is_autocast_enabled(dev):
        dt = torch.get_autocast_dtype(dev)
        params = [t.to(dt) for t in params]
    return tuple(params)


#: Whether the kernels compile to PTX (CUDA, not ROCm), which :func:`_gather` reads with
#: (its ``PTX``, unless the "PTX table load" fell back: :mod:`._fallback`).
_PTX = torch.version.hip is None

if HAS_TRITON:
    @triton.jit
    def _sum3(a, b, c, D: tl.constexpr):
        """A sum over a last axis of D = 2 or 3 rounded terms in the order of PyTorch's
        CUDA reduction (two threads: the first takes terms 0 and 2)."""
        if D == 3:
            return (a + c) + b
        else:
            return a + b

    @triton.jit
    def _mm3(ax, ay, az, bx, by, bz, D: tl.constexpr, K: tl.constexpr):
        """A row of a float32 ``(P, D) @ (D, K)`` matmul with D = 2 or 3, in cuBLAS's
        order: for K = 1 the first and last terms fused, then the middle one added; else
        a chain of fused multiply-adds from the first term."""
        if K == 1:
            if D == 3:
                return tl.fma(az, bz, ax * bx) + ay * by
            else:
                return ax * bx + ay * by
        acc = tl.fma(ay, by, ax * bx)
        if D == 3:
            acc = tl.fma(az, bz, acc)
        return acc

    @triton.jit
    def _load3(ptr, row, stride, msk, D: tl.constexpr):
        """The D components of rows ``row`` of a float32 ``(.., D)`` table (the third
        zero when D = 2)."""
        x = tl.load(ptr + row * stride, mask=msk, other=0.0)
        y = tl.load(ptr + row * stride + 1, mask=msk, other=0.0)
        z = tl.zeros_like(x)
        if D == 3:
            z = tl.load(ptr + row * stride + 2, mask=msk, other=0.0)
        return x, y, z

    @triton.jit
    def _invariants(
        qi, si, msk, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, sv_ptr, g_ptr, eps,
        D: tl.constexpr, K: tl.constexpr, PB: tl.constexpr, GP: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        """The pairs' invariants ``(BLOCK, GP)`` float32, ``tree_pair_invariants``'s
        columns then zeros (and zero rows where ``msk`` is off)."""
        qx, qy, qz = _load3(qr_ptr, qi, D, msk, D)
        sx, sy, sz = _load3(sr_ptr, si, D, msk, D)
        rx, ry, rz = qx - sx, qy - sy, qz - sz
        dist = tl.sqrt_rn(_sum3(rx * rx, ry * ry, rz * rz, D))
        dist_g = tl.maximum(dist, eps)
        hx, hy, hz = tl.div_rn(rx, dist_g), tl.div_rn(ry, dist_g), tl.div_rn(rz, dist_g)
        ax, ay, az = _load3(qn_ptr, qi, D, msk, D)
        jx, jy, jz = _load3(sn_ptr, si, D, msk, D)
        log_r = libdevice.log(dist_g)
        log_w = libdevice.log(tl.maximum(tl.load(qw_ptr + qi, mask=msk, other=1.0), eps))
        cols = tl.arange(0, GP)[None, :]
        inv = tl.zeros([BLOCK, GP], tl.float32)
        inv = tl.where(cols == 0, dist[:, None], inv)
        inv = tl.where(cols == 1, log_r[:, None], inv)
        inv = tl.where(cols == 2, (log_r - log_w)[:, None], inv)
        inv = tl.where(cols == 3, _sum3(hx * jx, hy * jy, hz * jz, D)[:, None], inv)
        inv = tl.where(cols == 4, _sum3(hx * ax, hy * ay, hz * az, D)[:, None], inv)
        inv = tl.where(cols == 5, _sum3(ax * jx, ay * jy, az * jz, D)[:, None], inv)
        for k in tl.static_range(K):
            gx = tl.load(g_ptr + k * D)
            gy = tl.load(g_ptr + k * D + 1)
            gz = 0.0
            if D == 3:
                gz = tl.load(g_ptr + k * D + 2)
            inv = tl.where(cols == 6 + k, _mm3(hx, hy, hz, gx, gy, gz, D, K)[:, None], inv)
            inv = tl.where(cols == 6 + K + k, _mm3(jx, jy, jz, gx, gy, gz, D, K)[:, None], inv)
        for u in tl.static_range(PB):
            ux, uy, uz = _load3(sv_ptr + u * D, si, PB * D, msk, D)
            inv = tl.where(cols == 6 + 2 * K + u, _sum3(hx * ux, hy * uy, hz * uz, D)[:, None], inv)
            inv = tl.where(cols == 6 + 2 * K + PB + u, _sum3(ax * ux, ay * uy, az * uz, D)[:, None], inv)
        return tl.where(msk[:, None], inv, 0.0)

    @triton.jit
    def _dot(a, b, acc, NARROW: tl.constexpr, F32_DOT: tl.constexpr):
        """``acc + a @ b`` in float32: exact products of narrow operands on the tensor
        cores, float32 operands at input precision F32_DOT (``"bf16x6"`` or ``"ieee"``)."""
        if NARROW:
            return tl.dot(a, b, acc)
        else:
            return tl.dot(a, b, acc, input_precision=F32_DOT)

    @triton.jit
    def _linear(
        x, w_ptr, b_ptr, N_IN: tl.constexpr, IN: tl.constexpr, OUT: tl.constexpr, NARROW: tl.constexpr,
        F32_DOT: tl.constexpr,
    ):  # fmt: skip
        """``x @ W.T + b`` in float32 for ``x`` ``(BLOCK, IN)`` and ``W`` ``(OUT, N_IN)``
        (``N_IN <= IN``, the rest zero), both in the MLP's dtype."""
        ii = tl.arange(0, IN)
        oo = tl.arange(0, OUT)
        wt = tl.load(w_ptr + oo[None, :] * N_IN + ii[:, None], mask=(ii < N_IN)[:, None], other=0.0)
        acc = _dot(x, wt, tl.zeros([x.shape[0], OUT], tl.float32), NARROW, F32_DOT)
        return acc + tl.load(b_ptr + oo).to(tl.float32)[None, :]

    @triton.jit
    def _bits(x):
        """The bit patterns of 16-bit ``x`` as int32 indices 0..65535."""
        return x.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF

    @triton.jit
    def _gather(ptr, i, PTX: tl.constexpr):
        """``ptr[i]`` for an int16 or int64 table ``ptr``, read in the layout of ``i``.
        A ``tl.load`` of a gather gets the layout that Triton's coalescing pass gives a
        load of no contiguity, in which one warp reads 32 hidden units of one pair, and
        two layout conversions to reach it. In the layout of the activations a warp reads
        one hidden unit of up to 32 pairs, whose values are close, so it touches few
        lines of the table. It is a plain read-only global load (PTX ``ld.global.nc``,
        on any NVIDIA architecture), of a table that no kernel writes; without ``PTX`` (ROCm,
        or a Triton that refuses the inline assembly), ``tl.load``: the same entries."""
        if not PTX:
            return tl.load(ptr + i)
        elif ptr.dtype.element_ty == tl.int16:
            return tl.inline_asm_elementwise(
                "ld.global.nc.b16 $0, [$1];", "=h,l", [ptr + i], dtype=tl.int16, is_pure=True, pack=1
            )
        else:
            return tl.inline_asm_elementwise(
                "ld.global.nc.b64 $0, [$1];", "=l,l", [ptr + i], dtype=tl.int64, is_pure=True, pack=1
            )

    @triton.jit
    def _gelu(x, ftab_ptr, NARROW: tl.constexpr, PTX: tl.constexpr):
        """GELU (erf form) of ``x`` in the MLP's dtype: PyTorch's, from its table, for a
        16-bit ``x``; else computed in float32."""
        if NARROW:
            return _gather(ftab_ptr.to(tl.pointer_type(tl.int16)), _bits(x), PTX).to(x.dtype, bitcast=True)
        else:
            return x * 0.5 * (1.0 + libdevice.erf(x * 0.7071067690849304))

    @triton.jit
    def _gelu_and_grad(x, fgtab_ptr, NARROW: tl.constexpr, PTX: tl.constexpr):
        """GELU of ``x`` (in the MLP's dtype) and its gradient factor, both float32. For
        a 16-bit ``x`` they are PyTorch's, read from one 64-bit table entry (the GELU in
        the low half). For a float32 ``x``, computed in float32 as in :func:`_gelu`."""
        if NARROW:
            v = _gather(fgtab_ptr, _bits(x), PTX)
            a = (v & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
            g = (v >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        else:
            xf = x.to(tl.float32)
            e = libdevice.erf(xf * 0.7071067690849304)
            a = xf * 0.5 * (1.0 + e)
            pdf = libdevice.exp(-0.5 * xf * xf) * 0.3989422917366028
            g = 0.5 * (1.0 + e) + xf * pdf
        return a, g

    @triton.jit
    def _hidden(inv, w1_ptr, b1_ptr, w2_ptr, b2_ptr, ftab_ptr, G: tl.constexpr, GP: tl.constexpr, HID: tl.constexpr,
                NARROW: tl.constexpr, PTX: tl.constexpr, F32_DOT: tl.constexpr):  # fmt: skip
        """The MLP's input and hidden activations in its dtype: the rounded invariants,
        the first layer's output and GELU, the second's and GELU."""
        dt = w1_ptr.dtype.element_ty
        x0 = inv.to(dt)
        h1 = _linear(x0, w1_ptr, b1_ptr, G, GP, HID, NARROW, F32_DOT).to(dt)
        a1 = _gelu(h1, ftab_ptr, NARROW, PTX).to(dt)
        h2 = _linear(a1, w2_ptr, b2_ptr, HID, HID, HID, NARROW, F32_DOT).to(dt)
        a2 = _gelu(h2, ftab_ptr, NARROW, PTX).to(dt)
        return x0, h1, a1, h2, a2

    @triton.jit
    def _pair_rows(qi_ptr, si_ptr, tile, n, q_off, s_off, BLOCK: tl.constexpr):
        """The pair rows of tile ``tile`` (int64), their mask, and the case's point and
        source of each."""
        p = tile * BLOCK + tl.arange(0, BLOCK)
        msk = p < n
        qi = tl.where(msk, tl.load(qi_ptr + p, mask=msk, other=0).to(tl.int64) - q_off, 0)
        si = tl.where(msk, tl.load(si_ptr + p, mask=msk, other=0).to(tl.int64) - s_off, 0)
        return p, msk, qi, si

    @triton.jit
    def _basis_fwd_kernel(
        qi_ptr, si_ptr, n, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, sv_ptr, g_ptr,
        w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, ftab_ptr, out_ptr, eps,
        D: tl.constexpr, K: tl.constexpr, PB: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
        HID: tl.constexpr, F: tl.constexpr, BLOCK: tl.constexpr, NARROW: tl.constexpr, PTX: tl.constexpr,
        F32_DOT: tl.constexpr,
    ):  # fmt: skip
        """One tile of pairs: invariants, MLP, basis ``(BLOCK, F)`` in the MLP's dtype."""
        p, msk, qi, si = _pair_rows(qi_ptr, si_ptr, tl.program_id(0).to(tl.int64), n, q_off, s_off, BLOCK)
        inv = _invariants(qi, si, msk, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, sv_ptr, g_ptr, eps, D, K, PB, GP, BLOCK)
        _, _, _, _, a2 = _hidden(inv, w1_ptr, b1_ptr, w2_ptr, b2_ptr, ftab_ptr, G, GP, HID, NARROW, PTX, F32_DOT)
        out = _linear(a2, w3_ptr, b3_ptr, HID, HID, F, NARROW, F32_DOT).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + p[:, None] * F + tl.arange(0, F)[None, :], out, mask=msk[:, None])

    @triton.jit
    def _basis_bwd_kernel(
        qi_ptr, si_ptr, n, n_tiles, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, sv_ptr, g_ptr,
        w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, fgtab_ptr, dout_ptr, part_ptr, eps,
        D: tl.constexpr, K: tl.constexpr, PB: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
        HID: tl.constexpr, F: tl.constexpr, BLOCK: tl.constexpr, NARROW: tl.constexpr, PTX: tl.constexpr,
        F32_DOT: tl.constexpr,
    ):  # fmt: skip
        """Tiles ``pid, pid + programs, ...``: the MLP rebuilt, its backward from the
        basis gradient, and the program's float32 sums of the weight and bias gradients,
        written to ``part_ptr[pid]`` (W1 ``(HID, GP)``, b1, W2, b2, W3 ``(F, HID)``, b3). The
        weights are loaded once per program; each bias gradient is summed per row of the
        tile over the program's tiles, then over the rows once."""
        pid = tl.program_id(0).to(tl.int64)
        dt = w1_ptr.dtype.element_ty
        hh = tl.arange(0, HID)
        ff = tl.arange(0, F)
        ii = tl.arange(0, GP)
        dw1 = tl.zeros([HID, GP], tl.float32)
        dw2 = tl.zeros([HID, HID], tl.float32)
        dw3 = tl.zeros([F, HID], tl.float32)
        db1 = tl.zeros([BLOCK, HID], tl.float32)
        db2 = tl.zeros([BLOCK, HID], tl.float32)
        db3 = tl.zeros([BLOCK, F], tl.float32)
        w1t = tl.load(w1_ptr + hh[None, :] * G + ii[:, None], mask=(ii < G)[:, None], other=0.0)
        w2t = tl.load(w2_ptr + hh[None, :] * HID + hh[:, None])
        w2 = tl.load(w2_ptr + hh[:, None] * HID + hh[None, :])
        w3 = tl.load(w3_ptr + ff[:, None] * HID + hh[None, :])
        b1 = tl.load(b1_ptr + hh).to(tl.float32)
        b2 = tl.load(b2_ptr + hh).to(tl.float32)
        for tile in range(pid, n_tiles, tl.num_programs(0)):
            p, msk, qi, si = _pair_rows(qi_ptr, si_ptr, tile, n, q_off, s_off, BLOCK)
            inv = _invariants(
                qi, si, msk, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, sv_ptr, g_ptr, eps, D, K, PB, GP, BLOCK
            )
            x0 = inv.to(dt)
            h1 = (_dot(x0, w1t, tl.zeros([BLOCK, HID], tl.float32), NARROW, F32_DOT) + b1[None, :]).to(dt)
            a1, g1 = _gelu_and_grad(h1, fgtab_ptr, NARROW, PTX)
            a1 = a1.to(dt)
            h2 = (_dot(a1, w2t, tl.zeros([BLOCK, HID], tl.float32), NARROW, F32_DOT) + b2[None, :]).to(dt)
            a2, g2 = _gelu_and_grad(h2, fgtab_ptr, NARROW, PTX)
            a2 = a2.to(dt)
            dy = tl.load(dout_ptr + p[:, None] * F + ff[None, :], mask=msk[:, None], other=0.0)
            dw3 = _dot(tl.trans(dy), a2, dw3, NARROW, F32_DOT)
            db3 += dy.to(tl.float32)
            da2 = _dot(dy, w3, tl.zeros([BLOCK, HID], tl.float32), NARROW, F32_DOT).to(dt)
            dh2 = (da2.to(tl.float32) * g2).to(dt)
            dw2 = _dot(tl.trans(dh2), a1, dw2, NARROW, F32_DOT)
            db2 += dh2.to(tl.float32)
            da1 = _dot(dh2, w2, tl.zeros([BLOCK, HID], tl.float32), NARROW, F32_DOT).to(dt)
            dh1 = (da1.to(tl.float32) * g1).to(dt)
            dw1 = _dot(tl.trans(dh1), x0, dw1, NARROW, F32_DOT)
            db1 += dh1.to(tl.float32)
        part = part_ptr + pid * (HID * GP + 2 * HID + HID * HID + F * HID + F)
        tl.store(part + hh[:, None] * GP + ii[None, :], dw1)
        part += HID * GP
        tl.store(part + hh, tl.sum(db1, axis=0))
        part += HID
        tl.store(part + hh[:, None] * HID + hh[None, :], dw2)
        part += HID * HID
        tl.store(part + hh, tl.sum(db2, axis=0))
        part += HID
        tl.store(part + ff[:, None] * HID + hh[None, :], dw3)
        part += F * HID
        tl.store(part + ff, tl.sum(db3, axis=0))

_SM_COUNT: dict = {}
_CAPABILITY: dict = {}
_GELU_TABLES: dict = {}


def _gelu_tables(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    r"""PyTorch's GELU at every value of the 16-bit ``dtype``, indexed by bit pattern.
    The forward's table holds ``gelu(x)`` rounded to ``dtype``. The backward's holds that
    value as float32 beside the float32 factor, GELU's gradient at ``x``, in one 64-bit
    entry. Both come from PyTorch's float32 kernels on the upcast values, built once per
    device and dtype."""
    key = (device, dtype)
    if key not in _GELU_TABLES:
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            x = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.int16).view(dtype).float()
            f = torch.nn.functional.gelu(x).to(dtype)
            ### GELU's gradient by autograd: its backward node runs aten's gelu_backward.
            with torch.enable_grad():
                xg = x.requires_grad_()
                (g,) = torch.autograd.grad(torch.nn.functional.gelu(xg), xg, torch.ones_like(x))
        _GELU_TABLES[key] = (f, torch.stack([f.float(), g], -1).view(torch.int64).reshape(-1))
    return _GELU_TABLES[key]


def _sm_count(device: torch.device) -> int:
    r"""The multiprocessor count of ``device``, cached per device."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    if key not in _SM_COUNT:
        _SM_COUNT[key] = torch.cuda.get_device_properties(key).multi_processor_count
    return _SM_COUNT[key]


def _capability(device: torch.device) -> tuple[int, int]:
    r"""The compute capability of ``device``, cached per device."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    if key not in _CAPABILITY:
        _CAPABILITY[key] = torch.cuda.get_device_capability(key)
    return _CAPABILITY[key]


def gluon_kernels(device: torch.device, meta: dict, backward: bool = False):
    r"""The Gluon kernels (the module :mod:`._fused_basis_gluon`) where they apply to the
    MLP of ``meta`` on ``device``, in its forward or (``backward``) its backward, else
    ``None`` (the Triton kernels run). They apply to a 16-bit MLP with 64 or 128 hidden
    units (the M of a ``tcgen05`` MMA) whose backward fits a multiprocessor's tensor
    memory, and to a float32 MLP's IEEE forward (not under float32 emulation) where one
    program of it fits a multiprocessor's shared memory, on a CUDA GPU of :data:`GLUON_CAPABILITIES`
    (checked per device), and to nothing else, silently:
    elsewhere the Triton kernels are the design, not a fallback. So they are on such a
    GPU under a Triton whose version string is not one of :data:`GLUON_TRITON_VERSIONS`
    (exactly), with one :class:`~._fallback.ISLAReferencePathWarning` per process. Under
    a tested Triton, Gluon kernels that cannot be imported (checked only then) switch
    the "Gluon kernel basis" to the Triton kernels for the rest of the process, on
    every device, with one :class:`~._fallback.ISLAFallbackWarning`; so does a Gluon
    kernel that cannot be built (:func:`_on_gluon`)."""
    ### A float32 forward under float32 emulation takes the Triton kernel's bf16x6 dots.
    shape = (
        meta["HID"] in (64, 128) if meta["NARROW"] else not backward and _triton.float32_dot_precision(device) == "ieee"
    )
    if not (shape and _fallback.enabled(_GLUON)):
        return None
    if torch.version.hip is not None or _capability(device) not in GLUON_CAPABILITIES:
        return None
    if triton.__version__ not in GLUON_TRITON_VERSIONS:
        message = (
            f"ISLA: the Gluon kernel basis runs only on the Triton versions it is tested on "
            f"({', '.join(GLUON_TRITON_VERSIONS)}), not on Triton {triton.__version__}; running its Triton kernels."
        )
        if message not in _UNTESTED_TOLD:
            _UNTESTED_TOLD.add(message)
            _fallback.not_taken(message)
        return None
    try:
        kernels = importlib.import_module("physicsnemo.experimental.models.isla._fused_basis_gluon")
    except Exception as error:  # noqa: BLE001
        ### Any error: defining the kernels runs no model arithmetic, only an experimental API (Gluon's
        ### modules, names, decorators and layouts) that a Triton release can move.
        _fallback.disable(_GLUON, error)
        return None
    ### Widths whose backward does not fit a multiprocessor's tensor memory are not the kernels' (silently).
    if meta["NARROW"]:
        return kernels if kernels.tmem_columns(meta, True) <= kernels.TMEM_COLUMNS else None
    return kernels if kernels.float32_occupancy(meta, device)[0] else None


def _on_gluon(device: torch.device, meta: dict, gluon, triton_path, backward: bool = False):
    r"""``gluon(kernels)`` on the Gluon kernels where they apply (:func:`gluon_kernels`),
    falling back to ``triton_path()`` where they cannot be built; else ``triton_path()``."""
    kernels = gluon_kernels(device, meta, backward)
    if kernels is None:
        return triton_path()
    return _fallback.run(_GLUON, lambda: gluon(kernels), triton_path)


def _meta(qr, gu, pb, w1, w3) -> dict:
    r"""The kernels' compile-time sizes (D, K, PB, G, GP, HID, F) of the geometry and the MLP."""
    hid, g = w1.shape
    return dict(
        D=int(qr.shape[1]), K=int(gu.shape[0]), PB=int(pb), G=int(g), GP=max(16, triton.next_power_of_2(int(g))),
        HID=int(hid), F=int(w3.shape[0]),
    )  # fmt: skip


def _geometry_args(geometry: dict) -> tuple[tuple[torch.Tensor, ...], int]:
    r"""The case's geometry tensors in the kernels' order, contiguous and detached, and the
    number of rank-1 inputs per source (``src_vecs`` a placeholder when there are none).
    The rank-1 inputs take no gradient here; in the reference basis they take one only
    through the clusters' weights
    (:func:`~physicsnemo.experimental.models.isla._tree_read.tree_pair_invariants`)."""
    sv = geometry["src_vecs"]
    pb = 0 if sv is None else int(sv.shape[1])
    keys = ("query_r", "query_n", "query_wall", "src_r", "src_n")
    geo = tuple(geometry[k].detach().contiguous() for k in keys)
    return geo + ((sv if pb else geometry["src_r"]).detach().contiguous(), geometry["g_unit"].detach().contiguous()), pb


def _with_kernel_options(launch, narrow: bool, device: torch.device):
    r"""``launch(PTX, F32_DOT)``: a basis kernel whose 16-bit GELU tables (``narrow``) are
    read by PTX's non-coherent load where the installed Triton builds it, else by
    ``tl.load`` of the same entries (the "PTX table load" falls back; the same bits);
    whose float32 dots (not ``narrow``) are IEEE float32 or, in a process that opts into
    float32 emulation (:func:`~._triton.float32_dot_precision` of ``device``), bf16x6 where it builds
    those (else the "float32 basis dots by bfloat16 products" fall back to IEEE)."""
    if not narrow:
        if _triton.float32_dot_precision(device) != "bf16x6":
            return launch(False, "ieee")
        return _fallback.run(
            "float32 basis dots by bfloat16 products", lambda: launch(False, "bf16x6"), lambda: launch(False, "ieee")
        )
    if not _PTX:
        return launch(False, "ieee")
    return _fallback.run("PTX table load", lambda: launch(True, "ieee"), lambda: launch(False, "ieee"))


def _reference_basis(w1, b1, w2, b2, w3, b3, *, qi, si, q_off: int, s_off: int, eps: float, pb: int, geo):
    r"""The basis of the pairs ``qi``, ``si`` by the reference: the pair invariants of
    the kernels' geometry tensors ``geo`` (:func:`_geometry_args`), then ``_KernelBasis``'s
    MLP with the weights ``w1`` to ``b3`` (:func:`mlp_weights`)."""
    from physicsnemo.experimental.models.isla._tree_read import tree_pair_invariants

    qr, qn, qw, sr, sn, sv, gu = geo
    inv = tree_pair_invariants(
        qi.long() - q_off, si.long() - s_off, query_r=qr, query_n=qn, query_wall=qw, src_r=sr, src_n=sn,
        src_vecs=sv if pb else None, g_unit=gu, eps=eps,
    )  # fmt: skip
    h = torch.nn.functional.gelu(torch.nn.functional.linear(inv, w1, b1))
    h = torch.nn.functional.gelu(torch.nn.functional.linear(h, w2, b2))
    return torch.nn.functional.linear(h, w3, b3)


class _FusedBasis(torch.autograd.Function):
    r"""The fused kernel basis (:func:`fused_kernel_basis`): its forward kernel, and its
    backward kernel or the reference's gradients (:mod:`._fallback`)."""

    @staticmethod
    def forward(ctx, qi, si, q_off, s_off, eps, pb, qr, qn, qw, sr, sn, sv, gu, w1, b1, w2, b2, w3, b3):
        meta = _meta(qr, gu, pb, w1, w3)
        if meta["G"] != 6 + 2 * meta["K"] + 2 * pb:
            raise ValueError(f"the basis MLP takes {meta['G']} invariants; the geometry gives {6 + 2 * meta['K'] + 2 * pb}")
        meta["NARROW"] = w1.dtype in (torch.bfloat16, torch.float16)
        ftab, fgtab = _gelu_tables(qi.device, w1.dtype) if meta["NARROW"] else (b1, b1)
        n = int(qi.shape[0])
        out = torch.empty(n, meta["F"], device=qi.device, dtype=w1.dtype)
        if n:
            block = BASIS_BLOCK if meta["NARROW"] else BASIS_BLOCK_FLOAT32
            _on_gluon(
                qi.device, meta,
                lambda kernels: kernels.forward(
                    qi, si, n, q_off, s_off, (qr, qn, qw, sr, sn, sv, gu), (w1, b1, w2, b2, w3, b3), ftab, out, eps,
                    meta, _sm_count(qi.device),
                ),
                lambda: _with_kernel_options(
                    lambda ptx, f32_dot: _basis_fwd_kernel[(triton.cdiv(n, block),)](
                        qi, si, n, q_off, s_off, qr, qn, qw, sr, sn, sv, gu, w1, b1, w2, b2, w3, b3, ftab, out, eps,
                        BLOCK=block, num_warps=BASIS_WARPS if meta["NARROW"] else BASIS_WARPS_FLOAT32,
                        enable_fp_fusion=False, PTX=ptx, F32_DOT=f32_dot, **meta,
                    ),
                    meta["NARROW"], qi.device,
                ),
            )  # fmt: skip
        ctx.save_for_backward(qi, si, qr, qn, qw, sr, sn, sv, gu, w1, b1, w2, b2, w3, b3)
        ctx.args = (q_off, s_off, eps, meta, fgtab)
        ctx.autocast = _fallback.autocast_state(qi.device.type)
        return out

    @staticmethod
    @_fallback.first_order
    @once_differentiable
    def backward(ctx, dout):
        return _fallback.run(
            "fused kernel basis", lambda: _FusedBasis.fused_backward(ctx, dout), lambda: _FusedBasis.reference_backward(ctx, dout)
        )

    @staticmethod
    def reference_backward(ctx, dout):
        r"""The reference basis MLP's weight gradients (:func:`_reference_basis`)."""
        qi, si, *geo = ctx.saved_tensors[:9]
        q_off, s_off, eps, meta, _ = ctx.args
        mlp = functools.partial(_reference_basis, qi=qi, si=si, q_off=q_off, s_off=s_off, eps=eps, pb=meta["PB"], geo=geo)
        grads = _fallback.reference_grads(mlp, ctx.saved_tensors[9:], ctx.needs_input_grad[13:], [dout], ctx.autocast)
        return (None,) * 13 + grads

    @staticmethod
    def fused_backward(ctx, dout):
        qi, si, qr, qn, qw, sr, sn, sv, gu, w1, b1, w2, b2, w3, b3 = ctx.saved_tensors
        q_off, s_off, eps, meta, fgtab = ctx.args
        hid, g, gp, f = meta["HID"], meta["G"], meta["GP"], meta["F"]
        sizes = (hid * gp, hid, hid * hid, hid, f * hid, f)
        n = int(qi.shape[0])
        dout = dout.contiguous()

        def triton_parts():
            n_tiles = triton.cdiv(n, BACKWARD_BLOCK)
            progs = max(1, min(n_tiles, BACKWARD_PROGRAMS_PER_SM * _sm_count(qi.device)))
            parts = torch.zeros(progs, sum(sizes), device=qi.device, dtype=torch.float32)
            if n:
                _with_kernel_options(
                    lambda ptx, f32_dot: _basis_bwd_kernel[(progs,)](
                        qi, si, n, n_tiles, q_off, s_off, qr, qn, qw, sr, sn, sv, gu, w1, b1, w2, b2, w3, b3, fgtab,
                        dout, parts, eps, BLOCK=BACKWARD_BLOCK, num_warps=BACKWARD_WARPS, enable_fp_fusion=False,
                        PTX=ptx, F32_DOT=f32_dot, **meta,
                    ),
                    meta["NARROW"], qi.device,
                )  # fmt: skip
            return parts

        parts = (
            _on_gluon(
                qi.device, meta,
                lambda kernels: kernels.backward_parts(
                    qi, si, n, q_off, s_off, (qr, qn, qw, sr, sn, sv, gu), (w1, b1, w2, b2, w3, b3), fgtab, dout, eps,
                    meta, _sm_count(qi.device),
                ),
                triton_parts,
                backward=True,
            )
            if n
            else triton_parts()
        )  # fmt: skip
        dw1, db1, dw2, db2, dw3, db3 = parts.sum(0).split(sizes)
        ### Each a float32 sum over the chunk's pairs, rounded once, as the reference GEMMs' are.
        grads = (dw1.view(hid, gp)[:, :g], db1, dw2.view(hid, hid), db2, dw3.view(f, hid), db3)
        return (None,) * 13 + tuple(t.to(w1.dtype) for t in grads)


def fused_kernel_basis(
    weights: tuple[torch.Tensor, ...], qi: torch.Tensor, si: torch.Tensor, q_off: int, s_off: int, geometry: dict
) -> torch.Tensor:
    r"""``_KernelBasis`` of ``tree_pair_invariants(qi - q_off, si - s_off, **geometry)``,
    ``(P, F)`` in the MLP's dtype, with the invariants and the MLP in one kernel.
    ``weights`` come from :func:`mlp_weights`; ``qi`` and ``si`` are the pairs' points and
    sources in the plan's numbering (int32 or int64); ``q_off`` and ``s_off`` are the
    case's first point and source. Differentiable in ``weights`` (the geometry gets no
    gradient: the tree read takes the reference basis when it requires one); requires
    :func:`unsupported_reason` to return ``None``."""
    geo, pb = _geometry_args(geometry)
    return _FusedBasis.apply(qi, si, int(q_off), int(s_off), float(geometry["eps"]), pb, *geo, *weights)
