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

r"""The tree read with its kernel term fused in (Triton). Between forward and backward
it keeps nothing per pair but the kernel basis and the plan.

The reference read (:mod:`._segment_softmax` behind
:class:`~physicsnemo.experimental.models.isla._tree_read._TreeKernelRead`) takes each
block's kernel term :math:`\kappa_{ph} = \sum_f \phi_{pf} W_{hf}` as a ``(P, H)``
tensor: a matmul of the shared basis :math:`\phi` ``(P, F)`` with the block's kernel
weights. Autograd keeps that tensor for backward in every block (hundreds of millions
of pairs on a large case). Here the read's kernels compute :math:`\kappa` per tile from the
basis and the weights, in forward and again in backward (as flash attention
recomputes its logits), so a block keeps only its per-point output and log-sum-exp.

The by-point backward kernel recomputes each pair's softmax weight and logit gradient
once, and writes them (float32) in the plan's by-source order. The by-source kernel
sums them against the points' queries and output gradients into the keys' and values'
gradients, one chunk of a source's pairs at a time, and a source's chunks are then
summed in order. It uses no atomics, so the backward is deterministic. (Recomputing
the weights in the by-source kernel instead would read each pair's basis row out of
order, which costs more than the hand-off.)

A program is one warp, given one point (or one chunk of a source's pairs). Its tiles
are TILE_ROWS rows of S pairs, S the warp's lanes per head, and a lane holds one head
of one slot (column) for every row: the per-head products and the sum over a tile's
pairs stay within the lane, with no exchange between lanes. Each slot keeps its own
online-softmax state (in the backward, its own partial sums), and the slots are merged
once, at the end. Bfloat16 keys, values, queries and output gradients are read as
32-bit words of two channels and widened with one integer operation each (a bfloat16
is the high half of its float32), exactly.

The arithmetic is the reference's but for summation order, and for a float32 basis's
kernel terms:

- :math:`\kappa` of a bfloat16 or float16 basis is a sum of exact products in float32,
  rounded to the basis's dtype (as the reference matmul's output is under autocast). Of
  a float32 basis it is a float32 broadcast sum; in a process that opts into float32
  emulation (:func:`~._triton.float32_dot_precision`), one ``tl.dot`` at
  ``input_precision="bf16x6"`` on the tensor cores: float32 accuracy, not the
  reference's bits (where Triton cannot build that, the broadcast sum, :mod:`._fallback`);
- its gradient is rounded to that dtype before it reaches the basis and the weights,
  as the reference read's kernel-term gradient is;
- each block's basis gradient is rounded to that dtype, as in the reference matmul's
  backward;
- the weights' gradient is a float32 sum over every pair, rounded once.

The blocks' basis gradients are summed in place in one buffer, in the order and at the
rounding points of autograd's own sum over the basis's uses: each block's contribution
is rounded, added to the running sum, and rounded again. The sum reaches the basis
once, after the last read's backward (:func:`basis_sink`), and no block's gradient is
materialized beside it. A backward pass that will not reach the basis
(``torch.autograd.grad`` of other inputs, ``backward(inputs=...)``) adds nothing to it.

The small products are float32 broadcast sums. Triton turns a sum over the middle
axis, ``(M, K, 1) * (1, K, N)`` summed over ``K``, into a ``tl.dot``. With bfloat16 or
float16 operands its products are exact and it accumulates in float32 on the tensor
cores, as the reference's bfloat16 GEMM does; the basis gradient under autocast takes
that form, the fastest. With float32 operands the dot is TF32, 1e-3 off, so there the
basis gradient is summed head by head instead.
"""

from __future__ import annotations

import functools

import torch
from torch.autograd.function import once_differentiable

from physicsnemo.experimental.models.isla import _fallback, _triton
from physicsnemo.experimental.models.isla._segment_softmax import (
    PairPlan,
    kernel_read,
)
from physicsnemo.experimental.models.isla._triton import HAS_TRITON, tl, triton

#: Warps per program, pair rows per slot of a tile (a tile is TILE_ROWS x the slots,
#: :func:`_slots`), and pairs per program of the by-source backward. Launch constants
#: tuned on Blackwell-class GPUs: the outputs depend on them at most through summation
#: order. Re-tune them when the kernels or Triton change. One warp per program: with
#: more, Triton spreads a tile's pairs over the warps and sums them across warps.
NUM_WARPS = 1
TILE_ROWS = 8
SOURCE_CHUNK = 512

#: Registers per thread of the forward (under a narrow basis with a narrow value tile,
#: and under a float32 basis or a wide value tile) and of the by-point and by-source
#: backward kernels (under a narrow basis; a float32 one runs them uncapped). Launch
#: constants tuned on Blackwell-class GPUs: these one-warp kernels are latency-bound,
#: and a cap lets more programs reside per multiprocessor. The outputs do not depend on
#: them. Re-tune them when the kernels or Triton change. CUDA only (ROCm's Triton has
#: no maxnreg). A narrow tile holds at most CAPPED_TILE values per pair (heads times
#: value channels, the carried values' power-of-two width among them). A wider tile
#: (every read with carried values) takes the wide cap in the forward. Under a narrow
#: basis it needs just over it uncapped (130 registers on Blackwell): 128 lets 16
#: one-warp programs reside per multiprocessor (65,536 registers / 32 lanes / 128)
#: instead of 15, 1.11 to 1.2 times faster at 0.4M to 1.6M points. Under a float32 basis
#: (184 uncapped) it spills, and is still 1.07 times faster. The backward kernels run a
#: wide tile uncapped, since under their caps they spill registers.
FORWARD_MAXNREG = 80
FORWARD_MAXNREG_WIDE = 128
POINT_MAXNREG = 128
SOURCE_MAXNREG = 96
CAPPED_TILE = 64


#: Rows of the by-point kernel's weight-gradient parts summed first, then the blocks'
#: sums (a launch constant: the result depends on it through summation order only).
WEIGHT_GRAD_ROWS = 1024


def _slots(h: int) -> int:
    r"""The slots of a tile: a warp's lanes per head."""
    return max(1, 32 // h)


def _pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def supported(
    basis: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, carried: torch.Tensor | None = None
) -> bool:
    r"""Whether the fused read applies (:func:`unsupported_reason` finds no reason
    against it) and its kernels have not fallen back (:mod:`._fallback`)."""
    return _fallback.enabled("fused tree read") and unsupported_reason(basis, q, k, v, carried) is None


def unsupported_reason(
    basis: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, carried: torch.Tensor | None = None
) -> str | None:
    r"""Why the fused read does not apply, ``None`` when it does. It needs CUDA tensors,
    Triton importable, no float64 (the reference read runs float64 eagerly),
    power-of-two widths of at least two channels per head (the kernels read channels in
    even and odd halves), a tile of at least 16 pairs (the kernel term's ``tl.dot`` sums
    over 16 or more), and point and source tables whose element offsets fit in int32
    (the kernels' row offsets; pair offsets are int64). ``carried`` (the read's carried
    values, of any width) must be on CUDA and not float64 either."""
    h, kc, c, f = q.shape[1], q.shape[2], v.shape[2], basis.shape[1]
    ts = (basis, q, k, v) + (() if carried is None else (carried,))
    m = 0 if carried is None else carried.shape[1]
    mp = 1 << max(m - 1, 0).bit_length()
    src_row = max(k.stride(0), v.stride(0), h * kc, h * c, m)
    reasons = (
        (not HAS_TRITON, "Triton is not importable"),
        (not all(t.is_cuda for t in ts), "a tensor is not on CUDA"),
        (torch.float64 in tuple(t.dtype for t in ts), "float64 tensors"),
        (
            not all(_pow2(n) for n in (h, kc, c, f, h * kc, h * c)) or min(kc, c) < 2,
            f"widths (heads {h}, keys {kc}, values {c}, basis {f}) not powers of two of at least two per head",
        ),
        (TILE_ROWS * _slots(h) < 16, f"{h} heads leave a tile of fewer than 16 pairs"),
        (k.shape[0] * src_row >= 2**31, "too many sources for int32 element offsets"),
        (q.shape[0] * h * max(kc, c, mp) >= 2**31, "too many points for int32 element offsets"),
    )
    return next((why for unsupported, why in reasons if unsupported), None)


if HAS_TRITON:

    @triton.jit
    def _weights(w_ptr, H: tl.constexpr, F: tl.constexpr):
        """The kernel weights ``(H, F)`` in float32."""
        return tl.load(w_ptr + tl.arange(0, H)[:, None] * F + tl.arange(0, F)[None, :]).to(tl.float32)

    @triton.jit
    def _weights_padded(w_ptr, H: tl.constexpr, F: tl.constexpr):
        """The kernel weights in their own dtype as a ``(2H, F)`` matrix, row ``2h`` the
        head ``h`` and every odd row zero (``tl.dot`` takes no dimension below 16)."""
        rr = tl.arange(0, 2 * H)
        ff = tl.arange(0, F)
        return tl.load(w_ptr + (rr // 2)[:, None] * F + ff[None, :], mask=(rr % 2 == 0)[:, None], other=0.0)

    @triton.jit
    def _kernel_term(
        basis_ptr, p, msk, w, wp, H: tl.constexpr, F: tl.constexpr, BLOCK: tl.constexpr, NARROW: tl.constexpr,
        F32_DOT: tl.constexpr,
    ):
        """The pairs' basis rows ``(BLOCK, F)`` (in the basis's dtype when NARROW, else
        float32) and kernel terms ``(BLOCK, H)``, rounded to the basis's dtype and held
        in float32."""
        return _kernel_of(_basis_rows(basis_ptr, p, msk, F), basis_ptr, w, wp, H, BLOCK, NARROW, F32_DOT)

    @triton.jit
    def _basis_rows(basis_ptr, p, msk, F: tl.constexpr):
        """The pairs' basis rows ``(BLOCK, F)`` in the basis's dtype."""
        ff = tl.arange(0, F)
        return tl.load(basis_ptr + p[:, None] * F + ff[None, :], mask=msk[:, None], other=0.0)

    @triton.jit
    def _kernel_of(
        bas, basis_ptr, w, wp, H: tl.constexpr, BLOCK: tl.constexpr, NARROW: tl.constexpr, F32_DOT: tl.constexpr
    ):
        """The basis rows (as :func:`_kernel_term` returns them) and the pairs' kernel
        terms ``(BLOCK, H)``, rounded to the basis's dtype and held in float32. A float32
        basis's terms are a dot at input precision F32_DOT, or with F32_DOT ``""`` a
        float32 broadcast sum."""
        if NARROW:
            ker2 = tl.dot(bas, tl.trans(wp))  # (BLOCK, 2H), the heads at the even columns
            ker, _ = tl.split(tl.reshape(ker2, [BLOCK, H, 2]))
        elif F32_DOT != "":
            bas = bas.to(tl.float32)
            ker2 = tl.dot(bas, tl.trans(wp.to(tl.float32)), input_precision=F32_DOT)
            ker, _ = tl.split(tl.reshape(ker2, [BLOCK, H, 2]))
        else:
            bas = bas.to(tl.float32)
            ker = tl.sum(bas[:, None, :] * w[None, :, :], axis=2)
        return bas, ker.to(basis_ptr.dtype.element_ty).to(tl.float32)

    @triton.jit
    def _halves(
        base, rows, msk, stride, H: tl.constexpr, W: tl.constexpr, BF16: tl.constexpr, ZERO: tl.constexpr = True
    ):
        """The rows ``(T, S)`` (int32) of an ``(n, H, W)`` table with row stride ``stride``
        as its even and odd channels, two ``(T, S, H, W // 2)`` float32 tiles; with ZERO,
        zeros where msk is false, else undefined there. BF16: the table is bfloat16 and
        4-byte aligned with an even stride, read as 32-bit words of two channels (a
        bfloat16 is the high half of its float32)."""
        hh = tl.arange(0, H)
        ww = tl.arange(0, W // 2)
        if BF16:
            words = base.to(tl.pointer_type(tl.int32), bitcast=True)
            offs = rows[:, :, None, None] * (stride // 2) + hh[None, None, :, None] * (W // 2) + ww[None, None, None, :]
            if ZERO:
                x = tl.load(words + offs, mask=msk[:, :, None, None], other=0)
            else:
                x = tl.load(words + offs, mask=msk[:, :, None, None])
            even = (x << 16).to(tl.float32, bitcast=True)
            odd = (x & -65536).to(tl.float32, bitcast=True)
        else:
            ee = tl.arange(0, 2)
            offs = (
                rows[:, :, None, None, None] * stride + hh[None, None, :, None, None] * W
                + ww[None, None, None, :, None] * 2 + ee[None, None, None, None, :]
            )  # fmt: skip
            x = tl.load(base + offs, mask=msk[:, :, None, None, None], other=0.0).to(tl.float32)
            even, odd = tl.split(x)
        return even, odd

    @triton.jit
    def _point_halves(base, s, H: tl.constexpr, W: tl.constexpr):
        """Row s of a ``(n, H, W)`` table as its even and odd channels, ``(H, W // 2)``
        float32 each."""
        hh = tl.arange(0, H)
        ww = tl.arange(0, W // 2)
        ee = tl.arange(0, 2)
        x = tl.load(base + s * (H * W) + hh[:, None, None] * W + ww[None, :, None] * 2 + ee[None, None, :])
        return tl.split(x.to(tl.float32))

    @triton.jit
    def _fkr_fwd_kernel(
        off_ptr, bj_ptr, basis_ptr, w_ptr, logm_ptr, q_ptr, k_ptr, v_ptr, c_ptr, out_ptr, outc_ptr, lse_ptr,
        k_stride, v_stride, scale, H: tl.constexpr, C: tl.constexpr, KC: tl.constexpr, F: tl.constexpr, T: tl.constexpr,
        S: tl.constexpr, NARROW: tl.constexpr, BF16: tl.constexpr, CARRIED: tl.constexpr, M: tl.constexpr,
        MP: tl.constexpr, F32_DOT: tl.constexpr,
    ):  # fmt: skip
        """One point: online softmax over its pairs; out[s] (H, C), lse[s] (H). With
        CARRIED, also every head's mean of the sources' M carried values (c_ptr (n_b, M),
        the same for every head) in outc[s] (H, MP), the channels past M zero. The keys
        ``(n_b, H, KC)`` and values ``(n_b, H, C)`` have contiguous rows of strides
        k_stride and v_stride (the model's are views of one table). BF16: both are
        bfloat16, read as words (:func:`_halves`).

        A tile is T x S pairs, pair t * S + s of the tile in slot s. Each slot keeps its
        own running maximum, sum and weighted values (the T axis is summed within a
        thread), and the S slots are merged once, at the end."""
        s_ = tl.program_id(0).to(tl.int64)
        ### int64 pair offsets whatever the plan's dtype: p * F passes 2**31 at
        ### P > 2**27 pairs (F = 16), and PairPlan.build gives int32 offsets for int32 indices.
        ### Each tile's pairs are int32 offsets from its first.
        start = tl.load(off_ptr + s_).to(tl.int64)
        n = (tl.load(off_ptr + s_ + 1).to(tl.int64) - start).to(tl.int32)
        hh = tl.arange(0, H)
        mm = tl.arange(0, MP)
        loc = tl.arange(0, T)[:, None] * S + tl.arange(0, S)[None, :]  # (T, S)
        w = _weights(w_ptr, H, F)
        wp = _weights_padded(w_ptr, H, F)
        q_e, q_o = _point_halves(q_ptr, s_, H, KC)
        m_run = tl.full([S, H], float("-inf"), tl.float32)
        den = tl.zeros([S, H], tl.float32)
        acc_e = tl.zeros([S, H, C // 2], tl.float32)
        acc_o = tl.zeros([S, H, C // 2], tl.float32)
        acc_c = tl.zeros([S, H, MP], tl.float32)
        for i0 in range(0, n, T * S):
            msk = loc < n - i0
            pf = tl.arange(0, T * S)
            mf = pf < n - i0
            bjf = tl.load(bj_ptr + (start + i0) + pf, mask=mf, other=0).to(tl.int32)
            _, ker = _kernel_term(basis_ptr + (start + i0) * F, pf, mf, w, wp, H, F, T * S, NARROW, F32_DOT)
            bj = tl.reshape(bjf, [T, S])
            ### The masked pairs' keys and log measures are not read: their logits are -inf.
            k_e, k_o = _halves(k_ptr, bj, msk, k_stride, H, KC, BF16, ZERO=False)
            score = tl.sum(k_e * q_e[None, None, :, :] + k_o * q_o[None, None, :, :], axis=3)  # (T, S, H)
            logm = tl.load(logm_ptr + bj, mask=msk).to(tl.float32)
            z = tl.reshape(ker, [T, S, H]) + score * scale + logm[:, :, None]
            z = tl.where(msk[:, :, None], z, float("-inf"))
            m_new = tl.maximum(m_run, tl.max(z, axis=0))
            ### A slot with no pair yet keeps -inf: its weights are zeros, not exp(nan).
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_run - m_safe)
            pe = tl.exp(z - m_safe[None, :, :])
            den = den * alpha + tl.sum(pe, axis=0)
            v_e, v_o = _halves(v_ptr, bj, msk, v_stride, H, C, BF16)
            acc_e = acc_e * alpha[:, :, None] + tl.sum(pe[:, :, :, None] * v_e, axis=0)
            acc_o = acc_o * alpha[:, :, None] + tl.sum(pe[:, :, :, None] * v_o, axis=0)
            if CARRIED:
                vc = tl.load(
                    c_ptr + bj[:, :, None] * M + mm[None, None, :], mask=msk[:, :, None] & (mm < M)[None, None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_c = acc_c * alpha[:, :, None] + tl.sum(pe[:, :, :, None] * vc[:, :, None, :], axis=0)
            m_run = m_new
        ### The slots merged: each rescaled to the point's maximum.
        m_pt = tl.max(m_run, axis=0)  # (H,)
        sc = tl.exp(m_run - tl.where(m_pt == float("-inf"), 0.0, m_pt)[None, :])  # (S, H)
        den_pt = tl.sum(den * sc, axis=0)
        safe = tl.where(den_pt > 0, den_pt, 1.0)
        out_e = tl.sum(acc_e * sc[:, :, None], axis=0) / safe[:, None]
        out_o = tl.sum(acc_o * sc[:, :, None], axis=0) / safe[:, None]
        out = tl.reshape(tl.join(out_e, out_o), [H * C])
        tl.store(out_ptr + s_ * (H * C) + tl.arange(0, H * C), out)
        if CARRIED:
            outc = tl.sum(acc_c * sc[:, :, None], axis=0) / safe[:, None]
            tl.store(outc_ptr + s_ * (H * MP) + hh[:, None] * MP + mm[None, :], outc)
        tl.store(lse_ptr + s_ * H + hh, m_pt + tl.log(safe))

    @triton.jit
    def _fkr_bwd_point_kernel(
        off_ptr, bj_ptr, basis_ptr, w_ptr, logm_ptr, q_ptr, k_ptr, v_ptr, c_ptr, out_ptr, outc_ptr, lse_ptr,
        dout_ptr, doutc_ptr, inv_ptr, dq_ptr, dbasis_ptr, dw_ptr, prdz_ptr, k_stride, v_stride,
        scale, H: tl.constexpr, C: tl.constexpr, KC: tl.constexpr, F: tl.constexpr, T: tl.constexpr,
        S: tl.constexpr, BASIS_GRAD: tl.constexpr, NARROW: tl.constexpr, BF16: tl.constexpr, FIRST: tl.constexpr,
        CARRIED: tl.constexpr, M: tl.constexpr, MP: tl.constexpr, F32_DOT: tl.constexpr,
    ):  # fmt: skip
        """One point: dq[s]; its part of the weights' gradient, dw[s] (H, F) float32;
        and each pair's softmax weight and logit gradient per head (float32,
        interleaved: (pr_h, dz_h) at 2h, 2h + 1) in the pair's row of prdz, in the
        plan's by-source order (inv: each pair's position there). The softmax's
        backward term sum(dout * out) is the point's own, from its float32 output.
        Keys and values as in the forward. With BASIS_GRAD, the basis gradient of its
        pairs through this block's weights is added to dbasis (with FIRST, written: the
        sum's first term).
        NARROW: the basis is bfloat16 or float16; BF16: so are the keys and values.
        CARRIED: the carried values (c_ptr, as in the forward) and their means' output
        gradient (doutc (n_q, H, MP)) add their term to each pair's value gradient.
        Tiles and slots as in the forward; dq is summed per slot, then over the slots."""
        s_ = tl.program_id(0).to(tl.int64)
        start = tl.load(off_ptr + s_).to(tl.int64)  # int64 pair offsets, as in the forward
        n = (tl.load(off_ptr + s_ + 1).to(tl.int64) - start).to(tl.int32)
        hh = tl.arange(0, H)
        ff = tl.arange(0, F)
        rr = tl.arange(0, 2 * H)
        mm = tl.arange(0, MP)
        loc = tl.arange(0, T)[:, None] * S + tl.arange(0, S)[None, :]  # (T, S)
        w = _weights(w_ptr, H, F)
        wp = _weights_padded(w_ptr, H, F)
        q_e, q_o = _point_halves(q_ptr, s_, H, KC)
        lse = tl.load(lse_ptr + s_ * H + hh)
        dout_e, dout_o = _point_halves(dout_ptr, s_, H, C)
        out_e, out_o = _point_halves(out_ptr, s_, H, C)
        ### The softmax's backward term sum_c dout * out per head (with the carried means' part).
        dsum = tl.sum(dout_e * out_e + dout_o * out_o, axis=1)
        if CARRIED:
            doutc = tl.load(doutc_ptr + s_ * (H * MP) + hh[:, None] * MP + mm[None, :])
            dsum += tl.sum(doutc * tl.load(outc_ptr + s_ * (H * MP) + hh[:, None] * MP + mm[None, :]), axis=1)
        dq_e = tl.zeros([S, H, KC // 2], tl.float32)
        dq_o = tl.zeros([S, H, KC // 2], tl.float32)
        dw = tl.zeros([H, F], tl.float32)
        dw2 = tl.zeros([2 * H, F], tl.float32)
        ### Each tile's streamed pair data (sources, basis rows and by-source positions)
        ### is loaded one tile ahead.
        pf = tl.arange(0, T * S)
        bjf_next = tl.load(bj_ptr + start + pf, mask=pf < n, other=0).to(tl.int32)
        bas_next = _basis_rows(basis_ptr + start * F, pf, pf < n, F)
        inv_next = tl.load(inv_ptr + start + loc, mask=loc < n, other=0)
        for i0 in tl.range(0, n, T * S, num_stages=1):
            msk = loc < n - i0
            mf = pf < n - i0
            bjf, bas0, inv = bjf_next, bas_next, inv_next
            mn = pf < n - (i0 + T * S)
            bjf_next = tl.load(bj_ptr + (start + i0 + T * S) + pf, mask=mn, other=0).to(tl.int32)
            bas_next = _basis_rows(basis_ptr + (start + i0 + T * S) * F, pf, mn, F)
            inv_next = tl.load(inv_ptr + (start + i0 + T * S) + loc, mask=loc < n - (i0 + T * S), other=0)
            bas, ker = _kernel_of(bas0, basis_ptr, w, wp, H, T * S, NARROW, F32_DOT)
            bj = tl.reshape(bjf, [T, S])
            k_e, k_o = _halves(k_ptr, bj, msk, k_stride, H, KC, BF16)
            score = tl.sum(k_e * q_e[None, None, :, :] + k_o * q_o[None, None, :, :], axis=3)  # (T, S, H)
            logm = tl.load(logm_ptr + bj, mask=msk).to(tl.float32)  # masked: weight 0 below
            z = tl.reshape(ker, [T, S, H]) + score * scale + logm[:, :, None]
            pr = tl.exp(z - lse[None, None, :])
            pr = tl.where(msk[:, :, None], pr, 0.0)  # (T, S, H)
            v_e, v_o = _halves(v_ptr, bj, msk, v_stride, H, C, BF16)
            dp = tl.sum(v_e * dout_e[None, None, :, :] + v_o * dout_o[None, None, :, :], axis=3)  # (T, S, H)
            if CARRIED:
                vc = tl.load(
                    c_ptr + bj[:, :, None] * M + mm[None, None, :], mask=msk[:, :, None] & (mm < M)[None, None, :],
                    other=0.0,
                ).to(tl.float32)
                dp += tl.sum(vc[:, :, None, :] * doutc[None, None, :, :], axis=3)
            dz = pr * (dp - dsum[None, None, :])  # (T, S, H)
            dq_e += tl.sum(dz[:, :, :, None] * k_e, axis=0)
            dq_o += tl.sum(dz[:, :, :, None] * k_o, axis=0)
            row = inv.to(tl.int64)
            tl.store(
                prdz_ptr + row[:, :, None, None] * (2 * H) + hh[None, None, :, None] * 2
                + tl.arange(0, 2)[None, None, None, :],
                tl.join(pr, dz), mask=msk[:, :, None, None],
            )  # fmt: skip
            ### The kernel-term gradient in the basis's dtype; NARROW: as a (T * S, 2H)
            ### matrix with the heads at the even columns, for tl.dot.
            dker_lp = tl.reshape(dz, [T * S, H]).to(basis_ptr.dtype.element_ty)
            if NARROW:
                dker2 = tl.reshape(tl.join(dker_lp, tl.zeros_like(dker_lp)), [T * S, 2 * H])
            else:
                dker = dker_lp.to(tl.float32)
            if BASIS_GRAD:
                dt = dbasis_ptr.dtype.element_ty
                if NARROW:
                    dbas = tl.dot(dker2, wp)  # (T * S, F)
                else:
                    dbas = tl.zeros([T * S, F], tl.float32)
                    for h in tl.static_range(H):
                        col = tl.sum(tl.where(hh[None, :] == h, dker, 0.0), axis=1)
                        dbas += col[:, None] * tl.sum(tl.where(hh[:, None] == h, w, 0.0), axis=0)[None, :]
                dbas = dbas.to(dt).to(tl.float32)
                rows = dbasis_ptr + (start + i0) * F + pf[:, None] * F + ff[None, :]
                if FIRST:
                    tl.store(rows, dbas.to(dt), mask=mf[:, None])
                else:
                    run = tl.load(rows, mask=mf[:, None], other=0.0).to(tl.float32)
                    tl.store(rows, (run + dbas).to(dt), mask=mf[:, None])
            if NARROW:
                dw2 += tl.dot(tl.trans(dker2), bas)
            else:
                dw += tl.sum(dker[:, :, None] * bas[:, None, :], axis=0)
        dq = tl.reshape(tl.join(tl.sum(dq_e, axis=0), tl.sum(dq_o, axis=0)), [H * KC]) * scale
        tl.store(dq_ptr + s_ * (H * KC) + tl.arange(0, H * KC), dq)
        if NARROW:
            tl.store(dw_ptr + s_ * (H * F) + (rr // 2)[:, None] * F + ff[None, :], dw2, mask=(rr % 2 == 0)[:, None])
        else:
            tl.store(dw_ptr + s_ * (H * F) + hh[:, None] * F + ff[None, :], dw)

    @triton.jit
    def _fkr_bwd_source_kernel(
        boff_ptr, item_src_ptr, item_chunk_ptr, qib_ptr, prdz_ptr, q_ptr, dout_ptr, doutc_ptr, part_ptr, lpart_ptr,
        cpart_ptr, scale, CHUNK, H: tl.constexpr, C: tl.constexpr, KC: tl.constexpr, T: tl.constexpr,
        S: tl.constexpr, BF16: tl.constexpr, CARRIED: tl.constexpr, MP: tl.constexpr,
    ):  # fmt: skip
        """One chunk of source j's pairs, in the plan's by-source order: its part of dk[j]
        and dv[j], in its row of part, from the pairs' softmax weights and logit gradients
        (prdz, from the point kernel); and its part of dlogm[j], the pairs' logit
        gradients summed over the heads, in its entry of lpart. With CARRIED,
        also its part of the carried values' gradient per head, (H, MP), from the means'
        output gradient (doutc), in its row of cpart. BF16: the queries and output
        gradients are bfloat16. Tiles and slots as in the forward: each slot's sums,
        then their sum over the slots."""
        item = tl.program_id(0).to(tl.int64)
        j = tl.load(item_src_ptr + item).to(tl.int64)
        chunk = tl.load(item_chunk_ptr + item).to(tl.int64)
        start = tl.load(boff_ptr + j) + chunk * CHUNK
        n = (tl.minimum(tl.load(boff_ptr + j + 1), start + CHUNK) - start).to(tl.int32)
        hh = tl.arange(0, H)
        mm = tl.arange(0, MP)
        loc = tl.arange(0, T)[:, None] * S + tl.arange(0, S)[None, :]  # (T, S)
        dk_e = tl.zeros([S, H, KC // 2], tl.float32)
        dk_o = tl.zeros([S, H, KC // 2], tl.float32)
        dv_e = tl.zeros([S, H, C // 2], tl.float32)
        dv_o = tl.zeros([S, H, C // 2], tl.float32)
        dvc = tl.zeros([S, H, MP], tl.float32)
        dl = tl.zeros([S, H], tl.float32)
        for i0 in range(0, n, T * S):
            msk = loc < n - i0
            ### Streamed once: evicted first, so the gathered point rows stay in cache.
            qi = tl.load(qib_ptr + (start + i0) + loc, mask=msk, other=0, eviction_policy="evict_first").to(tl.int32)
            prdz = tl.load(
                prdz_ptr + ((start + i0) + loc)[:, :, None, None] * (2 * H) + hh[None, None, :, None] * 2
                + tl.arange(0, 2)[None, None, None, :],
                mask=msk[:, :, None, None], other=0.0, eviction_policy="evict_first",
            )  # fmt: skip
            pr, dz = tl.split(prdz)  # (T, S, H) each
            q_e, q_o = _halves(q_ptr, qi, msk, H * KC, H, KC, BF16)
            d_e, d_o = _halves(dout_ptr, qi, msk, H * C, H, C, BF16)
            dv_e += tl.sum(pr[:, :, :, None] * d_e, axis=0)
            dv_o += tl.sum(pr[:, :, :, None] * d_o, axis=0)
            if CARRIED:
                dc = tl.load(
                    doutc_ptr + qi[:, :, None, None] * (H * MP) + hh[None, None, :, None] * MP
                    + mm[None, None, None, :],
                    mask=msk[:, :, None, None], other=0.0,
                )  # fmt: skip
                dvc += tl.sum(pr[:, :, :, None] * dc, axis=0)
            dk_e += tl.sum(dz[:, :, :, None] * q_e, axis=0)
            dk_o += tl.sum(dz[:, :, :, None] * q_o, axis=0)
            dl += tl.sum(dz, axis=0)
        row = part_ptr + item * (H * (KC + C))
        dk = tl.reshape(tl.join(tl.sum(dk_e, axis=0), tl.sum(dk_o, axis=0)), [H * KC]) * scale
        dv = tl.reshape(tl.join(tl.sum(dv_e, axis=0), tl.sum(dv_o, axis=0)), [H * C])
        tl.store(row + tl.arange(0, H * KC), dk)
        tl.store(row + H * KC + tl.arange(0, H * C), dv)
        tl.store(lpart_ptr + item, tl.sum(tl.sum(dl, axis=1), axis=0))
        if CARRIED:
            tl.store(cpart_ptr + item * (H * MP) + hh[:, None] * MP + mm[None, :], tl.sum(dvc, axis=0))

    @triton.jit
    def _fkr_source_sum_kernel(
        item_off_ptr, part_ptr, lpart_ptr, cpart_ptr, dk_ptr, dv_ptr, dlogm_ptr, dvc_ptr, H: tl.constexpr,
        C: tl.constexpr, KC: tl.constexpr, LOGM_GRAD: tl.constexpr, CARRIED: tl.constexpr, MP: tl.constexpr,
    ):  # fmt: skip
        """One source: dk[j] and dv[j] (and with LOGM_GRAD dlogm[j], with CARRIED its
        carried values' gradient per head), the sum of its items' parts in item order."""
        j = tl.program_id(0).to(tl.int64)
        a = tl.load(item_off_ptr + j).to(tl.int64)
        b = tl.load(item_off_ptr + j + 1).to(tl.int64)
        dk = tl.zeros([H * KC], tl.float32)
        dv = tl.zeros([H * C], tl.float32)
        dl = tl.zeros([1], tl.float32)
        dvc = tl.zeros([H * MP], tl.float32)
        for t in range(a, b):
            row = part_ptr + t * (H * (KC + C))
            dk += tl.load(row + tl.arange(0, H * KC))
            dv += tl.load(row + H * KC + tl.arange(0, H * C))
            if LOGM_GRAD:
                dl += tl.load(lpart_ptr + t + tl.arange(0, 1))
            if CARRIED:
                dvc += tl.load(cpart_ptr + t * (H * MP) + tl.arange(0, H * MP))
        tl.store(dk_ptr + j * (H * KC) + tl.arange(0, H * KC), dk)
        tl.store(dv_ptr + j * (H * C) + tl.arange(0, H * C), dv)
        if LOGM_GRAD:
            tl.store(dlogm_ptr + j + tl.arange(0, 1), dl)
        if CARRIED:
            tl.store(dvc_ptr + j * (H * MP) + tl.arange(0, H * MP), dvc)


if HAS_TRITON:

    @triton.jit
    def _nm_leaf_kernel(
        x_ptr, om_ptr, cells_ptr, leaf_ptr, rs_ptr, rc_ptr, sums_ptr, n_leaves, D,
        BLOCK_D: tl.constexpr, NB: tl.constexpr,
    ):  # fmt: skip
        """NB leaves: each the sum of its cells' rows times their measure, in position order."""
        ll = tl.program_id(0).to(tl.int64) * NB + tl.arange(0, NB)
        lm = ll < n_leaves
        node = tl.load(leaf_ptr + ll, mask=lm, other=0).to(tl.int64)
        st = tl.load(rs_ptr + node, mask=lm, other=0).to(tl.int64)
        cnt = tl.load(rc_ptr + node, mask=lm, other=0).to(tl.int64)
        dd = tl.arange(0, BLOCK_D)
        dm = dd < D
        acc = tl.zeros([NB, BLOCK_D], tl.float32)
        for t in range(0, tl.max(cnt, axis=0)):
            tm = lm & (t < cnt)
            cell = tl.load(cells_ptr + st + t, mask=tm, other=0).to(tl.int64)
            xv = tl.load(x_ptr + cell[:, None] * D + dd[None, :], mask=tm[:, None] & dm[None, :], other=0.0)
            om = tl.load(om_ptr + cell, mask=tm, other=0.0).to(tl.float32)
            acc = tl.where(tm[:, None], acc + xv.to(tl.float32) * om[:, None], acc)
        tl.store(sums_ptr + node[:, None] * D + dd[None, :], acc, mask=lm[:, None] & dm[None, :])

    @triton.jit
    def _nm_up_kernel(sums_ptr, nodes_ptr, left_ptr, right_ptr, n, D, BLOCK_D: tl.constexpr, NB: tl.constexpr):
        """One depth's internal nodes: each the sum of its two children."""
        ii = tl.program_id(0).to(tl.int64) * NB + tl.arange(0, NB)
        m = ii < n
        node = tl.load(nodes_ptr + ii, mask=m, other=0).to(tl.int64)
        lc = tl.load(left_ptr + ii, mask=m, other=0).to(tl.int64)
        rc = tl.load(right_ptr + ii, mask=m, other=0).to(tl.int64)
        dd = tl.arange(0, BLOCK_D)
        mm = m[:, None] & (dd < D)[None, :]
        a = tl.load(sums_ptr + lc[:, None] * D + dd[None, :], mask=mm, other=0.0)
        b = tl.load(sums_ptr + rc[:, None] * D + dd[None, :], mask=mm, other=0.0)
        tl.store(sums_ptr + node[:, None] * D + dd[None, :], a + b, mask=mm)

    @triton.jit
    def _nm_down_kernel(g_ptr, nodes_ptr, left_ptr, right_ptr, n, D, BLOCK_D: tl.constexpr, NB: tl.constexpr):
        """One depth's internal nodes: each adds its gradient to its two children's."""
        ii = tl.program_id(0).to(tl.int64) * NB + tl.arange(0, NB)
        m = ii < n
        node = tl.load(nodes_ptr + ii, mask=m, other=0).to(tl.int64)
        lc = tl.load(left_ptr + ii, mask=m, other=0).to(tl.int64)
        rc = tl.load(right_ptr + ii, mask=m, other=0).to(tl.int64)
        dd = tl.arange(0, BLOCK_D)
        mm = m[:, None] & (dd < D)[None, :]
        g = tl.load(g_ptr + node[:, None] * D + dd[None, :], mask=mm, other=0.0)
        gl = tl.load(g_ptr + lc[:, None] * D + dd[None, :], mask=mm, other=0.0)
        gr = tl.load(g_ptr + rc[:, None] * D + dd[None, :], mask=mm, other=0.0)
        tl.store(g_ptr + lc[:, None] * D + dd[None, :], gl + g, mask=mm)
        tl.store(g_ptr + rc[:, None] * D + dd[None, :], gr + g, mask=mm)

    @triton.jit
    def _nm_cells_kernel(
        g_ptr, om_ptr, cells_ptr, pos_leaf_ptr, leaf_ptr, gx_ptr, n, D, BLOCK_D: tl.constexpr, NB: tl.constexpr,
    ):  # fmt: skip
        """NB positions: each cell's gradient, its leaf's times its measure."""
        pos = tl.program_id(0).to(tl.int64) * NB + tl.arange(0, NB)
        m = pos < n
        cell = tl.load(cells_ptr + pos, mask=m, other=0).to(tl.int64)
        leaf = tl.load(pos_leaf_ptr + pos, mask=m, other=0).to(tl.int64)
        node = tl.load(leaf_ptr + leaf, mask=m, other=0).to(tl.int64)
        om = tl.load(om_ptr + cell, mask=m, other=0.0).to(tl.float32)
        dd = tl.arange(0, BLOCK_D)
        mm = m[:, None] & (dd < D)[None, :]
        g = tl.load(g_ptr + node[:, None] * D + dd[None, :], mask=mm, other=0.0)
        tl.store(gx_ptr + cell[:, None] * D + dd[None, :], (g * om[:, None]).to(gx_ptr.dtype.element_ty), mask=mm)


#: Nodes (or cells) per program of the node-means kernels (a launch constant).
NODE_BLOCK = 8


class _NodeMeans(torch.autograd.Function):
    r"""The fused node means (:func:`fused_node_means`): a leaf kernel and one launch per
    depth up; the backward one launch per depth down, then the cells (or the reference's
    gradient, :mod:`._fallback`)."""

    @staticmethod
    def forward(ctx, x, forest, omega):
        n, d = x.shape
        x, omega = x.contiguous(), omega.contiguous()
        bd = triton.next_power_of_2(d)
        sums = torch.empty(forest.n_nodes, d, device=x.device, dtype=torch.float32)
        n_leaves = int(forest.leaf_ids.shape[0])
        if n_leaves:
            _nm_leaf_kernel[(triton.cdiv(n_leaves, NODE_BLOCK),)](
                x, omega, forest.cells, forest.leaf_ids, forest.range_start, forest.range_count, sums, n_leaves, d,
                BLOCK_D=bd, NB=NODE_BLOCK, enable_fp_fusion=False,
            )  # fmt: skip
        for nodes, left, right in forest.levels:
            _nm_up_kernel[(triton.cdiv(int(nodes.shape[0]), NODE_BLOCK),)](
                sums, nodes, left, right, int(nodes.shape[0]), d, BLOCK_D=bd, NB=NODE_BLOCK
            )
        measure = forest.measure.to(torch.float32).clamp_min(torch.finfo(torch.float32).tiny)
        ctx.save_for_backward(omega, measure)
        ctx.forest, ctx.x_dtype, ctx.n = forest, x.dtype, n
        return (sums / measure[:, None]).to(x.dtype)

    @staticmethod
    @_fallback.first_order
    @once_differentiable
    def backward(ctx, g):
        return _fallback.run("fused node means", lambda: _NodeMeans.fused_backward(ctx, g), lambda: _NodeMeans.reference_backward(ctx, g))

    @staticmethod
    def reference_backward(ctx, g):
        r"""The reference node means' gradient. They are linear in ``x``, so it does not
        depend on ``x``, which the forward does not keep: zeros stand in for it."""
        from physicsnemo.experimental.models.isla._tree_read import node_means

        omega, _ = ctx.saved_tensors
        x = torch.zeros(ctx.n, g.shape[1], device=g.device, dtype=ctx.x_dtype)
        (gx,) = _fallback.reference_grads(lambda x: node_means(x, ctx.forest, omega), [x], [True], [g])
        return gx, None, None

    @staticmethod
    def fused_backward(ctx, g):
        omega, measure = ctx.saved_tensors
        forest = ctx.forest
        d = g.shape[1]
        bd = triton.next_power_of_2(d)
        gs = (g.to(torch.float32) / measure[:, None]).contiguous()
        for nodes, left, right in reversed(forest.levels):
            _nm_down_kernel[(triton.cdiv(int(nodes.shape[0]), NODE_BLOCK),)](
                gs, nodes, left, right, int(nodes.shape[0]), d, BLOCK_D=bd, NB=NODE_BLOCK
            )
        gx = torch.empty(ctx.n, d, device=g.device, dtype=ctx.x_dtype)
        if ctx.n:
            _nm_cells_kernel[(triton.cdiv(ctx.n, NODE_BLOCK),)](
                gs, omega, forest.cells, forest.position_leaf, forest.leaf_ids, gx, ctx.n, d, BLOCK_D=bd, NB=NODE_BLOCK
            )
        return gx, None, None


def node_means_supported(x: torch.Tensor) -> bool:
    r"""The fused node means apply: a CUDA tensor, Triton importable, not float64, and
    their kernels not fallen back (:mod:`._fallback`)."""
    return HAS_TRITON and _fallback.enabled("fused node means") and x.is_cuda and x.dtype != torch.float64


def fused_node_means(x: torch.Tensor, forest, omega: torch.Tensor) -> torch.Tensor:
    r""":func:`~physicsnemo.experimental.models.isla._tree_read.node_means` of ``x``
    ``(N, D)`` in a few kernels. ``forest`` is the case's
    :class:`~physicsnemo.experimental.models.isla._tree_read.BoundaryForest` and
    ``omega`` ``(N,)`` the cells' measure fractions; requires
    :func:`node_means_supported`.

    The forward sums each leaf's cells in position order, then makes one launch per
    depth, every internal node the float32 sum of its two children. The backward adds
    each node's gradient to its children's, depth by depth from the roots. The float32
    operations are the reference's tensor ops but for the order of each leaf's sum (an
    atomic ``index_add`` there). So the backward is bitwise the reference's, and the
    forward is bitwise wherever no leaf holds three or more cells."""
    return _NodeMeans.apply(x, forest, omega)


class _BasisGrad:
    r"""The running sum of the blocks' basis gradients of one forward pass."""

    acc: torch.Tensor | None = None


class _BasisSink(torch.autograd.Function):
    r"""The basis's only consumer in the autograd graph: every fused read takes its empty
    token, so its backward runs after every read's and passes the summed gradient to the
    basis."""

    @staticmethod
    def forward(ctx, basis, grad: _BasisGrad):
        ctx.grad = grad
        return basis.new_empty(0)

    @staticmethod
    @_fallback.first_order
    @once_differentiable
    def backward(ctx, _):
        acc, ctx.grad.acc = ctx.grad.acc, None
        return acc, None


def basis_sink(basis: torch.Tensor) -> tuple[torch.Tensor, _BasisGrad] | None:
    r"""The token and running sum through which every fused read of one forward pass
    passes its gradient to ``basis``, or ``None`` when ``basis`` needs no gradient.
    Give it to each :func:`fused_kernel_read` of that basis. ``None`` too where torch
    lacks the internal :func:`torch._C._will_engine_execute_node` that the sum needs
    (the "shared basis gradient" falls back): each read then passes its own gradient.
    Only the name is checked here; the call runs in backward, where a changed signature
    raises."""
    if not (torch.is_grad_enabled() and basis.requires_grad):
        return None
    if _fallback.run("shared basis gradient", lambda: torch._C._will_engine_execute_node, lambda: None) is None:
        return None
    grad = _BasisGrad()
    return _BasisSink.apply(basis, grad), grad


def _basis_grad_target(ctx, basis: torch.Tensor, zeroed: bool = True) -> torch.Tensor | None:
    r"""The running sum that a read's backward adds its basis gradient to. ``None`` when
    this backward pass will not run the basis's sink (a pass of other inputs only): the
    read's part would otherwise stay in the sum and be added to a later pass's.
    ``ctx.grad`` and ``ctx.sink_node`` are the read's sink, set in its forward. A new
    sum is zeros, or uninitialized with ``zeroed=False`` for a first read that writes it."""
    grad = ctx.grad
    if grad is None or not torch._C._will_engine_execute_node(ctx.sink_node):
        return None
    if grad.acc is None:
        grad.acc = torch.zeros_like(basis) if zeroed else torch.empty_like(basis)
    return grad.acc


def _bf16(*ts: torch.Tensor) -> bool:
    r"""Bfloat16 tables that the kernels may read as 32-bit words: 4-byte aligned, even
    row strides."""
    return all(t.dtype == torch.bfloat16 and t.data_ptr() % 4 == 0 and t.stride(0) % 2 == 0 for t in ts)


def _by_rows(t: torch.Tensor) -> torch.Tensor:
    r"""``t`` ``(n, H, W)`` with contiguous rows (any row stride, as the model's views of
    one keys-and-values table have), copied only if a row is not contiguous."""
    return t if t.stride(2) == 1 and t.stride(1) == t.shape[2] else t.contiguous()


def _narrow(basis: torch.Tensor) -> bool:
    return basis.dtype in (torch.bfloat16, torch.float16)


def _plan_source_items(plan: PairPlan):
    r"""The by-source work items of ``plan`` (source and chunk index: a chunk of
    SOURCE_CHUNK of the source's pairs), each source's first item, and each pair's
    position in the by-source order. Built once and kept on the plan for every block's
    backward, with no host sync: there are as many items as the host's bound
    n_b + P // SOURCE_CHUNK, and those past the last are empty (their chunk starts past
    their source's pairs), so no sum reads their parts."""
    items = getattr(plan, "_fused_source_items", None)
    if items is None:
        counts = plan.b_offsets[1:] - plan.b_offsets[:-1]
        item_off = torch.zeros_like(plan.b_offsets)
        torch.cumsum((counts + (SOURCE_CHUNK - 1)) // SOURCE_CHUNK, 0, out=item_off[1:])
        n_pairs = plan.bj.shape[0]
        t = torch.arange(plan.n_b + n_pairs // SOURCE_CHUNK, device=item_off.device, dtype=item_off.dtype)
        src = (torch.searchsorted(item_off, t, right=True) - 1).clamp_(0, max(plan.n_b - 1, 0))
        chunk_idx = torch.where(t < item_off[-1], t - item_off[src], n_pairs // SOURCE_CHUNK + 1)
        n = plan.perm.shape[0]
        inv = plan.perm.new_empty(n, dtype=torch.int32 if n < 2**31 else torch.int64)
        inv[plan.perm.long()] = torch.arange(n, device=inv.device, dtype=inv.dtype)
        items = src, chunk_idx, item_off, inv
        plan._fused_source_items = items
    return items


def _with_f32_dot(launch, narrow: bool, device: torch.device):
    r"""``launch(F32_DOT)``: a read kernel whose float32 kernel terms (not ``narrow``) are
    IEEE float32 broadcast sums, or, in a process that opts into float32 emulation
    (:func:`~._triton.float32_dot_precision` of ``device``), a bf16x6 dot where the installed Triton
    builds it (else the "float32 kernel terms by bfloat16 products" component falls
    back to the sums)."""
    if narrow or _triton.float32_dot_precision(device) != "bf16x6":
        return launch("")
    return _fallback.run(
        "float32 kernel terms by bfloat16 products", lambda: launch("bf16x6"), lambda: launch("")
    )


class _FusedKernelRead(torch.autograd.Function):
    r"""The fused read (:func:`fused_kernel_read`): the forward kernel; the by-point,
    by-source and sum kernels in backward, or the reference's gradients
    (:mod:`._fallback`)."""

    @staticmethod
    def forward(
        ctx, basis, token, grad: _BasisGrad | None, w, logm, q, k, v, carried, plan: PairPlan, scale: float, out_dtype
    ):
        n_q, h, kc = q.shape
        c, f = v.shape[2], basis.shape[1]
        ### The carried values' means: a (n_q, H, MP) float32 tile, MP the next power of two of their count.
        m = 0 if carried is None else carried.shape[1]
        mp = triton.next_power_of_2(max(m, 1))
        basis, w, logm, q = (t.contiguous() for t in (basis, w, logm, q))
        k, v = _by_rows(k), _by_rows(v)
        carried = None if carried is None else carried.contiguous()
        out = torch.empty(n_q, h, c, device=q.device, dtype=torch.float32)
        outc = torch.empty(n_q, h, mp, device=q.device, dtype=torch.float32) if m else None
        lse = torch.empty(n_q, h, device=q.device, dtype=torch.float32)
        ### A wide tile: a float32 basis, or more values per pair than CAPPED_TILE (carried values).
        wide = not _narrow(basis) or h * (c + (mp if m else 0)) > CAPPED_TILE
        if n_q:
            _with_f32_dot(lambda f32_dot: _fkr_fwd_kernel[(n_q,)](
                plan.q_offsets, plan.bj, basis, w, logm, q, k, v, v if carried is None else carried, out,
                out if outc is None else outc, lse, k.stride(0), v.stride(0), scale, H=h, C=c, KC=kc, F=f,
                T=TILE_ROWS, S=_slots(h), NARROW=_narrow(basis), BF16=_bf16(k, v), CARRIED=bool(m), M=max(m, 1),
                MP=mp, F32_DOT=f32_dot, num_warps=NUM_WARPS,
                **({} if torch.version.hip else {"maxnreg": FORWARD_MAXNREG_WIDE if wide else FORWARD_MAXNREG}),
            ), _narrow(basis), q.device)  # fmt: skip
        ctx.save_for_backward(basis, w, logm, q, k, v, carried, out, outc, lse)
        ctx.plan, ctx.scale, ctx.grad, ctx.m, ctx.out_dtype = plan, scale, grad, m, out_dtype
        ctx.autocast = _fallback.autocast_state(q.device.type)
        ctx.sink_node = None if token is None else token.grad_fn
        if not m:
            return out.to(out_dtype)
        return out.to(out_dtype), outc[..., :m]

    @staticmethod
    @_fallback.first_order
    @once_differentiable
    def backward(ctx, dout, dmeans=None):
        basis = ctx.saved_tensors[0]
        ### The basis gradient goes to the shared sum (the first read of a pass writes it,
        ### the others add to it), or, with no sink, back to the basis itself (own).
        first = ctx.grad is not None and ctx.grad.acc is None
        own = ctx.needs_input_grad[0]
        acc = torch.empty_like(basis) if own else _basis_grad_target(ctx, basis, zeroed=False)
        first = first or own
        ctx.basis_done = False  # set by the fused backward once its by-point kernel has written acc
        return _fallback.run(
            "fused tree read",
            lambda: _FusedKernelRead.fused_backward(ctx, dout, dmeans, acc, first, own),
            lambda: _FusedKernelRead.reference_backward(ctx, dout, dmeans, acc, first, own),
        )

    @staticmethod
    def reference_backward(ctx, dout, dmeans, acc, first, own):
        r"""The reference read's gradients (:func:`_reference_read`), the basis's into
        ``acc`` as the fused backward's, unless its by-point kernel ran before the build
        error and put it there already."""
        basis, w, logm, q, k, v, carried, *_ = ctx.saved_tensors
        nd = ctx.needs_input_grad
        basis_done = getattr(ctx, "basis_done", False)
        needs = (acc is not None and not basis_done, nd[3], nd[4], nd[5], nd[6], nd[7], carried is not None and nd[8])
        grads = (dout,) if not ctx.m else (dout, dmeans)
        read = functools.partial(_reference_read, plan=ctx.plan, scale=ctx.scale, out_dtype=ctx.out_dtype)
        db, dw, dlogm, dq, dk, dv, dc = _fallback.reference_grads(
            read, (basis, w, logm, q, k, v, carried), needs, grads, ctx.autocast
        )
        if acc is not None and not basis_done:
            db = torch.zeros_like(basis) if db is None else db.to(basis.dtype)
            acc.copy_(db) if first else acc.add_(db)
        dtoken = None if acc is None or own else basis.new_empty(0)
        return (acc if own else None, dtoken, None, dw, dlogm, dq, dk, dv, dc, None, None, None)

    @staticmethod
    def fused_backward(ctx, dout, dmeans, acc, first, own):
        basis, w, logm, q, k, v, carried, out, outc, lse = ctx.saved_tensors
        plan, scale, m = ctx.plan, ctx.scale, ctx.m
        n_q, h, kc = q.shape
        c, f = v.shape[2], basis.shape[1]
        mp = 1 if outc is None else outc.shape[2]
        ### dout arrives in the output's dtype (bfloat16 under autocast) and is read so.
        dout = dout.contiguous()
        doutc = None
        if m:
            doutc = torch.nn.functional.pad(dmeans, (0, mp - m)).contiguous()
        carried_grad = bool(m) and ctx.needs_input_grad[8]
        dq = torch.empty(n_q, h, kc, device=q.device, dtype=torch.float32)
        dbasis = acc if acc is not None else basis
        ### The weights' gradient: every point's part, then their sum in blocks of rows (a
        ### tall sum over one dimension is slow), the last block's missing rows zeros.
        n_rows = triton.cdiv(n_q, WEIGHT_GRAD_ROWS) * WEIGHT_GRAD_ROWS
        dw_parts = torch.empty(n_rows, h * f, device=q.device, dtype=torch.float32)
        dw_parts[n_q:].zero_()
        dk = torch.empty(plan.n_b, h, kc, device=q.device, dtype=torch.float32)
        dv = torch.empty(plan.n_b, h, c, device=q.device, dtype=torch.float32)
        dvc = torch.empty(plan.n_b, h, mp, device=q.device, dtype=torch.float32) if carried_grad else dv
        src, chunk_idx, item_off, inv = _plan_source_items(plan)
        prdz = torch.empty(inv.shape[0], 2 * h, device=q.device, dtype=torch.float32)
        ### d logit[p, h] / d logm[bj[p]] = 1: each source's log-measure gradient is the
        ### logit gradients of its pairs summed over the heads, by the source kernels.
        logm_grad = ctx.needs_input_grad[4]
        dlogm = torch.zeros(plan.n_b, device=q.device, dtype=torch.float32) if logm_grad else None
        narrow = _narrow(basis)
        cap = narrow and torch.version.hip is None and h * (c + (mp if m else 0)) <= CAPPED_TILE
        if n_q:
            _with_f32_dot(lambda f32_dot: _fkr_bwd_point_kernel[(n_q,)](
                plan.q_offsets, plan.bj, basis, w, logm, q, k, v, v if carried is None else carried, out,
                out if outc is None else outc, lse, dout, dout if doutc is None else doutc, inv, dq, dbasis, dw_parts,
                prdz, k.stride(0), v.stride(0), scale, H=h, C=c, KC=kc, F=f, T=TILE_ROWS, S=_slots(h),
                BASIS_GRAD=acc is not None, FIRST=first, NARROW=narrow, BF16=_bf16(k, v), CARRIED=bool(m),
                M=max(m, 1), MP=mp, F32_DOT=f32_dot, num_warps=NUM_WARPS,
                **({"maxnreg": POINT_MAXNREG} if cap else {}),
            ), narrow, q.device)  # fmt: skip
            ctx.basis_done = acc is not None  # the basis gradient is in acc, whatever fails after
        if plan.n_b:
            ### Each source's dk and dv: every item's part, then their sum in item order.
            parts = torch.empty(src.shape[0], h * (kc + c), device=q.device, dtype=torch.float32)
            ### Every item's log-measure part, asked for or not: the same kernel either way, so
            ### asking for the log measure's gradient leaves every other gradient bitwise.
            lparts = torch.empty(src.shape[0], device=q.device, dtype=torch.float32)
            cparts = torch.empty(src.shape[0], h * mp, device=q.device, dtype=torch.float32) if carried_grad else parts
            if src.shape[0]:
                _fkr_bwd_source_kernel[(src.shape[0],)](
                    plan.b_offsets, src, chunk_idx, plan.qi_by_b, prdz, q, dout, dout if doutc is None else doutc,
                    parts, lparts, cparts, scale, SOURCE_CHUNK, H=h, C=c, KC=kc, T=TILE_ROWS, S=_slots(h),
                    BF16=_bf16(q, dout), CARRIED=carried_grad, MP=mp, num_warps=NUM_WARPS,
                    **({"maxnreg": SOURCE_MAXNREG} if cap else {}),
                )  # fmt: skip
            del prdz
            _fkr_source_sum_kernel[(plan.n_b,)](
                item_off, parts, lparts, cparts, dk, dv, dlogm if logm_grad else dk, dvc, H=h, C=c, KC=kc,
                LOGM_GRAD=logm_grad, CARRIED=carried_grad, MP=mp, num_warps=1,
            )  # fmt: skip
        dw = dw_parts.view(-1, WEIGHT_GRAD_ROWS, h * f).sum(1).sum(0).view(h, f).to(w.dtype)
        dtoken = None if acc is None or own else basis.new_empty(0)
        dlogm = None if dlogm is None else dlogm.to(logm.dtype)
        ### The carried values are the same for every head: their gradient is the heads' sum.
        dcarried = dvc.sum(1)[:, :m].to(carried.dtype) if carried_grad else None
        return (
            acc if own else None, dtoken, None, dw, dlogm, dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dcarried,
            None, None, None,
        )  # fmt: skip


def fused_kernel_read(
    basis: torch.Tensor,
    w: torch.Tensor,
    logm: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: PairPlan,
    scale: float,
    sink: tuple[torch.Tensor, _BasisGrad] | None = None,
    out_dtype: torch.dtype = torch.float32,
    carried: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    r"""``segment_softmax_read(basis @ w.T, logm[plan.bj], q, k, v, plan, scale)`` with the
    kernel term computed inside the read. ``basis`` ``(P, F)`` is the pairs' kernel basis,
    ``w`` ``(H, F)`` the block's kernel weights in the basis's dtype, and ``logm``
    ``(n_b,)`` the sources' log measures (per source, not per pair); the rest are as in
    :func:`~physicsnemo.experimental.models.isla._segment_softmax.segment_softmax_read`.
    Requires :func:`supported`.

    Differentiable in ``basis``, ``w``, ``logm``, ``q``, ``k``, ``v`` and ``carried``.
    ``logm``'s gradient is each source's pairs' logit gradients summed over the heads
    (the by-source kernel always sums them per chunk; only their sum per source waits
    for the gradient to be asked for). Reads of one basis share its :func:`basis_sink`
    (``sink``); without one, the read's basis gradient is its own. The output is rounded
    to ``out_dtype``. Under autocast that is the dtype the next matmul rounds it to
    anyway, so its gradient arrives in that dtype, as the reference's (cast back to
    float32) does.

    With ``carried`` ``(n_b, m)`` (float32), further values the same for every head, it
    also returns every head's mean of them under its softmax weights, ``(n_q, H, m)`` in
    float32: the read of ``v`` with ``carried`` appended to every head's channels, with
    the carried channels gathered once per pair and summed apart from the learned ones
    (the same function; another summation order)."""
    if w.dtype != basis.dtype:
        raise TypeError(f"the kernel weights ({w.dtype}) must be in the basis's dtype ({basis.dtype})")
    if sink is None:
        sink = basis_sink(basis)
    token, grad = sink if sink is not None else (None, None)
    ### Without a sink a basis that needs a gradient takes this read's own (the shared basis gradient fell back).
    own = token is None and torch.is_grad_enabled() and basis.requires_grad
    return _FusedKernelRead.apply(
        basis if own else basis.detach(), token, grad, w, logm, q, k, v, carried, plan, float(scale), out_dtype
    )


def _reference_read(basis, w, logm, q, k, v, carried, plan: PairPlan, scale: float, out_dtype: torch.dtype):
    r""":func:`fused_kernel_read`'s outputs by the reference read, as
    :class:`~physicsnemo.experimental.models.isla._tree_read._TreeKernelRead` computes it:
    the kernel term a matmul, the carried values further value channels of every head."""
    h, c = v.shape[1], v.shape[2]
    if carried is not None:
        v = torch.cat([v, carried[:, None].expand(-1, h, -1)], dim=-1)
    from physicsnemo.experimental.models.isla._tree_read import TREE_READ_PAIR_CHUNK

    read = kernel_read(basis, w, logm, q, k, v, plan, scale, TREE_READ_PAIR_CHUNK)
    if carried is None:
        return read.to(out_dtype)
    return read[..., :c].to(out_dtype), read[..., c : c + carried.shape[1]]
