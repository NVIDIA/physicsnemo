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

r"""The fused kernel basis's 16-bit kernels and float32 forward on Blackwell, in Gluon
(``triton.experimental.gluon``): the function of :mod:`._fused_basis`'s Triton kernels,
with explicit layouts and tensor memory.

One thread holds one pair. A tile of 128 pairs runs on 4 warps in tensor memory's
32x32b layout, in which thread ``t`` of warp ``w`` holds row ``32 w + t`` of every
accumulator. So each pair's invariants are computed once, by its own thread, and each
GELU table read takes one hidden unit of 32 neighbouring pairs per warp. The layers are
``tcgen05`` MMAs of shared-memory operands into tensor-memory accumulators, issued and
awaited in program order. Each accumulator starts from its layer's bias, as Triton
folds the Triton kernels' ``dot(a, b, 0) + bias`` into ``dot(a, b, bias)``, so the
basis is theirs bit for bit. The backward rebuilds the forward per tile and sums the
weight gradients of its tiles in tensor memory, and the hidden layers' bias gradients
(each tile's ``dh^T @ 1``) in float32 registers, in a fixed order: its gradients differ
from the Triton kernels' in summation order only.

The float32 forward (:func:`_basis_fwd32_kernel`) keeps one pair per thread and runs its
layers on the CUDA cores in IEEE float32: each output is a chain of fused multiply-adds
from its bias over the inputs in order, which is how the Triton kernels' float32
``tl.dot`` sums, so its basis is theirs bit for bit too. Each input of a layer is read
back from shared memory by the thread that wrote it, and each input's row of weights
by every thread at once. Its speed is its occupancy: as many programs per
multiprocessor as shared memory holds (:func:`float32_occupancy`), so that one program's
dependent chains (each GELU's) overlap the other programs' work. A float32 backward runs
on the Triton kernel.

This module imports Gluon at the top: :mod:`._fused_basis` imports it only where its
guard allows (:func:`~physicsnemo.experimental.models.isla._fused_basis.gluon_kernels`),
and falls back to its Triton kernels where Gluon or these kernels cannot be built.
"""

from __future__ import annotations

import importlib

import torch

### Gluon is loaded as _triton.py loads Triton (by name: the optional import's one loader rule).
gluon = importlib.import_module("triton.experimental.gluon")
gl = importlib.import_module("triton.experimental.gluon.language")
libdevice = importlib.import_module("triton.experimental.gluon.language.extra").libdevice
_blackwell = importlib.import_module("triton.experimental.gluon.language.nvidia.blackwell")
TensorMemoryLayout = _blackwell.TensorMemoryLayout
allocate_tensor_memory = _blackwell.allocate_tensor_memory
fence_async_shared = _blackwell.fence_async_shared
get_tmem_reg_layout = _blackwell.get_tmem_reg_layout
mbarrier = _blackwell.mbarrier
tcgen05_commit = _blackwell.tcgen05_commit
tcgen05_mma = _blackwell.tcgen05_mma

#: Pairs per tile (one per thread of 4 warps: the 128 rows of tensor memory) and warps
#: per program.
BLOCK = 128
WARPS = 4
#: Columns of the ``ones`` operand and of the hidden biases' ``dh^T @ 1`` accumulators: the
#: smallest N of a ``tcgen05`` MMA.
ONES = gl.constexpr(16)
#: Tensor-memory columns of a Blackwell multiprocessor. A kernel's programs per
#: multiprocessor are as many as its tensor memory fits (:func:`programs`).
TMEM_COLUMNS = 512


def tmem_columns(meta: dict, backward: bool) -> int:
    r"""The tensor-memory columns of one program of the forward or backward kernel: its
    accumulators below, rounded up to a power of two as the allocator rounds them (more
    than :data:`TMEM_COLUMNS` does not fit a multiprocessor)."""
    hid, f, gp = meta["HID"], meta["F"], meta["GP"]
    cols = 2 * hid + hid + gp + 2 * ONES.value + f if backward else hid + f
    return 1 << (cols - 1).bit_length()


def programs(meta: dict, backward: bool, n_tiles: int, sm_count: int) -> int:
    r"""Programs to launch: as many per multiprocessor as its tensor memory holds, times
    the multiprocessors, at most one per tile; each takes every ``programs``-th tile."""
    return _grid(TMEM_COLUMNS // tmem_columns(meta, backward), n_tiles, sm_count)


def _grid(per_sm: int, n_tiles: int, sm_count: int) -> int:
    r"""``per_sm`` programs on each of ``sm_count`` multiprocessors, at most one per tile."""
    return max(1, min(n_tiles, per_sm * sm_count))


@gluon.jit
def _sum3(a, b, c, D: gl.constexpr):
    """A sum over a last axis of D = 2 or 3 rounded terms in the order of PyTorch's
    CUDA reduction (two threads: the first takes terms 0 and 2)."""
    if D == 3:
        return (a + c) + b
    else:
        return a + b


@gluon.jit
def _mm3(ax, ay, az, bx, by, bz, D: gl.constexpr, K: gl.constexpr):
    """A row of a float32 ``(P, D) @ (D, K)`` matmul in cuBLAS's order (as the Triton
    kernels' ``_mm3``)."""
    if K == 1:
        if D == 3:
            return gl.fma(az, bz, ax * bx) + ay * by
        else:
            return ax * bx + ay * by
    acc = gl.fma(ay, by, ax * bx)
    if D == 3:
        acc = gl.fma(az, bz, acc)
    return acc


@gluon.jit
def _load3(ptr, row, stride, msk, D: gl.constexpr):
    """The D components of rows ``row`` of a float32 ``(.., D)`` table (the third zero
    when D = 2)."""
    x = gl.load(ptr + row * stride, mask=msk, other=0.0)
    y = gl.load(ptr + row * stride + 1, mask=msk, other=0.0)
    z = gl.zeros_like(x)
    if D == 3:
        z = gl.load(ptr + row * stride + 2, mask=msk, other=0.0)
    return x, y, z


@gluon.jit
def _geometry(qi_ptr, si_ptr, tile, n, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr,
              D: gl.constexpr, BLOCK: gl.constexpr, R: gl.constexpr):  # fmt: skip
    """The loads of a tile's invariants, issued one tile ahead of their use: the pairs'
    mask and sources, and their points' and sources' positions, directions and the
    points' wall distances (zeros on masked rows)."""
    p = tile.to(gl.int64) * BLOCK + gl.arange(0, BLOCK, layout=R)  # int64: p * F passes 2^31 in a large case
    msk = p < n
    qi = gl.where(msk, gl.load(qi_ptr + p, mask=msk, other=0).to(gl.int64) - q_off, 0)
    si = gl.where(msk, gl.load(si_ptr + p, mask=msk, other=0).to(gl.int64) - s_off, 0)
    qx, qy, qz = _load3(qr_ptr, qi, D, msk, D)
    sx, sy, sz = _load3(sr_ptr, si, D, msk, D)
    ax, ay, az = _load3(qn_ptr, qi, D, msk, D)
    jx, jy, jz = _load3(sn_ptr, si, D, msk, D)
    w = gl.load(qw_ptr + qi, mask=msk, other=1.0)
    return msk, si, qx, qy, qz, sx, sy, sz, ax, ay, az, jx, jy, jz, w


@gluon.jit
def _invariants(msk, si, qx, qy, qz, sx, sy, sz, ax, ay, az, jx, jy, jz, w, sv_ptr, g_ptr, eps,
                D: gl.constexpr, K: gl.constexpr, PB: gl.constexpr, GP: gl.constexpr, BLOCK: gl.constexpr,
                L: gl.constexpr):  # fmt: skip
    """The pairs' invariants ``(BLOCK, GP)`` float32 in layout ``L`` (one row per
    thread), from :func:`_geometry`'s loads: the Triton kernels' ``_invariants``, op for
    op."""
    rx, ry, rz = qx - sx, qy - sy, qz - sz
    dist = gl.sqrt_rn(_sum3(rx * rx, ry * ry, rz * rz, D))
    dist_g = gl.maximum(dist, eps)
    hx, hy, hz = gl.div_rn(rx, dist_g), gl.div_rn(ry, dist_g), gl.div_rn(rz, dist_g)
    log_r = libdevice.log(dist_g)
    log_w = libdevice.log(gl.maximum(w, eps))
    cols = gl.arange(0, GP, layout=gl.SliceLayout(0, L))[None, :]
    inv = gl.zeros([BLOCK, GP], gl.float32, L)
    inv = gl.where(cols == 0, dist[:, None], inv)
    inv = gl.where(cols == 1, log_r[:, None], inv)
    inv = gl.where(cols == 2, (log_r - log_w)[:, None], inv)
    inv = gl.where(cols == 3, _sum3(hx * jx, hy * jy, hz * jz, D)[:, None], inv)
    inv = gl.where(cols == 4, _sum3(hx * ax, hy * ay, hz * az, D)[:, None], inv)
    inv = gl.where(cols == 5, _sum3(ax * jx, ay * jy, az * jz, D)[:, None], inv)
    for k in gl.static_range(K):
        gx = gl.load(g_ptr + k * D)
        gy = gl.load(g_ptr + k * D + 1)
        gz = 0.0
        if D == 3:
            gz = gl.load(g_ptr + k * D + 2)
        inv = gl.where(cols == 6 + k, _mm3(hx, hy, hz, gx, gy, gz, D, K)[:, None], inv)
        inv = gl.where(cols == 6 + K + k, _mm3(jx, jy, jz, gx, gy, gz, D, K)[:, None], inv)
    for u in gl.static_range(PB):
        ux, uy, uz = _load3(sv_ptr + u * D, si, PB * D, msk, D)
        inv = gl.where(cols == 6 + 2 * K + u, _sum3(hx * ux, hy * uy, hz * uz, D)[:, None], inv)
        inv = gl.where(
            cols == 6 + 2 * K + PB + u,
            _sum3(ax * ux, ay * uy, az * uz, D)[:, None],
            inv,
        )
    return gl.where(msk[:, None], inv, 0.0)


@gluon.jit
def _bits(x):
    """The bit patterns of 16-bit ``x`` as int32 indices 0..65535."""
    return x.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF


@gluon.jit
def _matrix_smem(ptr, R0: gl.constexpr, C0: gl.constexpr, R1: gl.constexpr, C1: gl.constexpr, dt: gl.constexpr,
                 num_warps: gl.constexpr):  # fmt: skip
    """A ``(R1, C1)`` shared-memory MMA operand holding a row-major ``(R0, C0)`` global
    matrix (zeros past it)."""
    LW: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [num_warps, 1], [1, 0])
    rr = gl.arange(0, R1, layout=gl.SliceLayout(1, LW))[:, None]
    cc = gl.arange(0, C1, layout=gl.SliceLayout(0, LW))[None, :]
    s = gl.allocate_shared_memory(dt, [R1, C1], gl.NVMMASharedLayout.get_default_for([R1, C1], dt))
    s.store(gl.load(ptr + rr * C0 + cc, mask=(rr < R0) & (cc < C0), other=0.0))
    return s


@gluon.jit
def _vector_smem(ptr, N: gl.constexpr, num_warps: gl.constexpr):
    """A float32 shared-memory copy of a length-N vector (a bias), read at each use
    (:func:`_bias_tile`) rather than kept in N registers of every thread."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    s = gl.allocate_shared_memory(gl.float32, [N], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    s.store(gl.load(ptr + gl.arange(0, N, layout=LV)).to(gl.float32))
    return s


@gluon.jit
def _bias_tile(b_s, BLOCK: gl.constexpr, N: gl.constexpr, L: gl.constexpr):
    """The bias ``b_s`` broadcast over a tile in layout ``L``: an accumulator's start."""
    b, _ = gl.broadcast(b_s.load(gl.SliceLayout(0, L))[None, :], gl.zeros([BLOCK, N], gl.float32, L))
    return b


@gluon.jit
def _mma_wait(bar, phase):
    """Wait for every MMA issued so far; the barrier's next phase."""
    tcgen05_commit(bar)
    mbarrier.wait(bar, phase)
    return phase ^ 1


@gluon.jit
def _basis_fwd_kernel(
    qi_ptr, si_ptr, n, n_tiles, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, sv_ptr, g_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, ftab_ptr, out_ptr, eps,
    D: gl.constexpr, K: gl.constexpr, PB: gl.constexpr, G: gl.constexpr, GP: gl.constexpr,
    HID: gl.constexpr, F: gl.constexpr, BLOCK: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """Tiles ``pid, pid + programs, ...``: invariants, MLP and basis ``(BLOCK, F)`` in the
    MLP's dtype. ``ftab_ptr`` is the 16-bit GELU table as int16."""
    dt: gl.constexpr = w1_ptr.dtype.element_ty
    LI: gl.constexpr = gl.BlockedLayout([1, GP], [32, 1], [num_warps, 1], [1, 0])
    TH: gl.constexpr = TensorMemoryLayout((BLOCK, HID), col_stride=1)
    TF: gl.constexpr = TensorMemoryLayout((BLOCK, F), col_stride=1)
    LH: gl.constexpr = get_tmem_reg_layout(gl.float32, (BLOCK, HID), TH, num_warps)
    LF: gl.constexpr = get_tmem_reg_layout(gl.float32, (BLOCK, F), TF, num_warps)

    w1_s = _matrix_smem(w1_ptr, HID, G, HID, GP, dt, num_warps)
    w2_s = _matrix_smem(w2_ptr, HID, HID, HID, HID, dt, num_warps)
    w3_s = _matrix_smem(w3_ptr, F, HID, F, HID, dt, num_warps)
    b1_s = _vector_smem(b1_ptr, HID, num_warps)
    b2_s = _vector_smem(b2_ptr, HID, num_warps)
    b3_s = _vector_smem(b3_ptr, F, num_warps)
    x_s = gl.allocate_shared_memory(dt, [BLOCK, GP], gl.NVMMASharedLayout.get_default_for([BLOCK, GP], dt))
    a_s = gl.allocate_shared_memory(dt, [BLOCK, HID], gl.NVMMASharedLayout.get_default_for([BLOCK, HID], dt))
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    t_h = allocate_tensor_memory(gl.float32, [BLOCK, HID], TH)
    t_o = allocate_tensor_memory(gl.float32, [BLOCK, F], TF)
    ff = gl.arange(0, F, layout=gl.SliceLayout(0, LF))
    pid = gl.program_id(0)
    geo = _geometry(qi_ptr, si_ptr, pid, n, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, D, BLOCK,
                    gl.SliceLayout(1, LI))  # fmt: skip
    phase = 0
    for tile in range(pid, n_tiles, gl.num_programs(0)):
        inv = _invariants(*geo, sv_ptr, g_ptr, eps, D, K, PB, GP, BLOCK, LI)
        geo = _geometry(qi_ptr, si_ptr, tile + gl.num_programs(0), n, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr,
                        sn_ptr, D, BLOCK, gl.SliceLayout(1, LI))  # fmt: skip
        x_s.store(inv.to(dt))
        fence_async_shared()
        t_h.store(_bias_tile(b1_s, BLOCK, HID, LH))
        tcgen05_mma(x_s, w1_s.permute((1, 0)), t_h)
        phase = _mma_wait(bar, phase)
        a_s.store(gl.load(ftab_ptr + _bits(t_h.load(LH).to(dt))).to(dt, bitcast=True))
        fence_async_shared()
        t_h.store(_bias_tile(b2_s, BLOCK, HID, LH))
        tcgen05_mma(a_s, w2_s.permute((1, 0)), t_h)
        phase = _mma_wait(bar, phase)
        a_s.store(gl.load(ftab_ptr + _bits(t_h.load(LH).to(dt))).to(dt, bitcast=True))
        fence_async_shared()
        t_o.store(_bias_tile(b3_s, BLOCK, F, LF))
        tcgen05_mma(a_s, w3_s.permute((1, 0)), t_o)
        phase = _mma_wait(bar, phase)
        p = tile.to(gl.int64) * BLOCK + gl.arange(0, BLOCK, layout=gl.SliceLayout(1, LF))
        gl.store(
            out_ptr + p[:, None] * F + ff[None, :],
            t_o.load(LF).to(dt),
            mask=(p < n)[:, None],
        )
    mbarrier.invalidate(bar)


@gluon.jit
def _weights_t_smem(ptr, N_IN: gl.constexpr, P_IN: gl.constexpr, N_OUT: gl.constexpr, num_warps: gl.constexpr):
    """A float32 ``(P_IN, N_OUT)`` shared-memory copy of ``W.T`` for a row-major
    ``(N_OUT, N_IN)`` global ``W`` (zero rows past ``N_IN``): row ``k`` holds input
    ``k``'s weight of every output."""
    LW: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [1, num_warps], [0, 1])
    ii = gl.arange(0, P_IN, layout=gl.SliceLayout(1, LW))[:, None]
    oo = gl.arange(0, N_OUT, layout=gl.SliceLayout(0, LW))[None, :]
    s = gl.allocate_shared_memory(gl.float32, [P_IN, N_OUT], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    s.store(gl.load(ptr + oo * N_IN + ii, mask=ii < N_IN, other=0.0))
    return s


@gluon.jit
def _gelu32(x):
    """GELU (the erf form) in float32, as the Triton kernels compute it."""
    return x * 0.5 * (1.0 + libdevice.erf(x * 0.7071067690849304))


@gluon.jit
def _layer32(x_s, w_s, b_ptr, IN: gl.constexpr, N: gl.constexpr, BLOCK: gl.constexpr, L: gl.constexpr):
    """``x @ W.T + b`` ``(BLOCK, N)`` in float32 in layout ``L`` (one row per thread),
    for ``x.T`` ``(>= IN, BLOCK)`` in ``x_s`` and ``W.T`` ``(>= IN, N)`` in ``w_s``: from
    the bias, one fused multiply-add per input ``k = 0, 1, ..., IN - 1`` in that order, as
    the Triton kernels' float32 ``tl.dot`` (into which Triton folds the bias) sums them.
    Each thread reads input ``k`` of its own row and row ``k`` of ``W.T`` whole (one
    address for every thread: a broadcast)."""
    LX: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, L.warps_per_cta[0]], [0, 1])
    LW: gl.constexpr = gl.BlockedLayout([1, N], [32, 1], [L.warps_per_cta[0], 1], [1, 0])
    b = gl.load(b_ptr + gl.arange(0, N, layout=gl.SliceLayout(0, L)))
    acc, _ = gl.broadcast(b[None, :], gl.zeros([BLOCK, N], gl.float32, L))
    for k in gl.static_range(IN):
        xk = gl.convert_layout(gl.permute(x_s.slice(k, 1, dim=0).load(LX), [1, 0]), L)
        acc = gl.fma(xk, gl.convert_layout(w_s.slice(k, 1, dim=0).load(LW), L), acc)
    return acc


@gluon.jit
def _basis_fwd32_kernel(
    qi_ptr, si_ptr, n, n_tiles, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, sv_ptr, g_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, out_ptr, eps,
    D: gl.constexpr, K: gl.constexpr, PB: gl.constexpr, G: gl.constexpr, GP: gl.constexpr,
    HID: gl.constexpr, F: gl.constexpr, BLOCK: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """Tiles ``pid, pid + programs, ...`` of a float32 MLP: invariants, MLP and basis
    ``(BLOCK, F)``, one pair per thread, on the CUDA cores. Each layer's inputs (the
    invariants, then each hidden layer's activations) go to ``x_s`` transposed, and the
    layer reads them back input by input (:func:`_layer32`). Each thread reads back only
    the rows it wrote itself, so the layers need no barrier between them for their
    values; the compiler still puts one around each store to ``x_s``, so a program's
    warps run each layer together."""
    LI: gl.constexpr = gl.BlockedLayout([1, GP], [32, 1], [num_warps, 1], [1, 0])
    LH: gl.constexpr = gl.BlockedLayout([1, HID], [32, 1], [num_warps, 1], [1, 0])
    LF: gl.constexpr = gl.BlockedLayout([1, F], [32, 1], [num_warps, 1], [1, 0])
    XR: gl.constexpr = GP if GP > HID else HID
    w1_s = _weights_t_smem(w1_ptr, G, GP, HID, num_warps)
    w2_s = _weights_t_smem(w2_ptr, HID, HID, HID, num_warps)
    w3_s = _weights_t_smem(w3_ptr, HID, HID, F, num_warps)
    x_s = gl.allocate_shared_memory(gl.float32, [XR, BLOCK], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    ### Every thread reads every row of the weights.
    gl.barrier()
    ff = gl.arange(0, F, layout=gl.SliceLayout(0, LF))
    pid = gl.program_id(0)
    geo = _geometry(qi_ptr, si_ptr, pid, n, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, D, BLOCK,
                    gl.SliceLayout(1, LI))  # fmt: skip
    for tile in range(pid, n_tiles, gl.num_programs(0)):
        inv = _invariants(*geo, sv_ptr, g_ptr, eps, D, K, PB, GP, BLOCK, LI)
        geo = _geometry(qi_ptr, si_ptr, tile + gl.num_programs(0), n, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr,
                        sn_ptr, D, BLOCK, gl.SliceLayout(1, LI))  # fmt: skip
        x_s.slice(0, GP, dim=0).store(gl.permute(inv, [1, 0]))
        h1 = _layer32(x_s, w1_s, b1_ptr, G, HID, BLOCK, LH)
        if G < GP:
            ### The Triton kernels' dot also adds the GP - G zero inputs' products, +0, which turns a sum of -0 into +0.
            h1 = h1 + 0.0
        x_s.slice(0, HID, dim=0).store(gl.permute(_gelu32(h1), [1, 0]))
        x_s.slice(0, HID, dim=0).store(gl.permute(_gelu32(_layer32(x_s, w2_s, b2_ptr, HID, HID, BLOCK, LH)), [1, 0]))
        out = _layer32(x_s, w3_s, b3_ptr, HID, F, BLOCK, LF)
        p = tile.to(gl.int64) * BLOCK + gl.arange(0, BLOCK, layout=gl.SliceLayout(1, LF))
        gl.store(out_ptr + p[:, None] * F + ff[None, :], out, mask=(p < n)[:, None])


@gluon.jit
def _zero(t, M: gl.constexpr, N: gl.constexpr, num_warps: gl.constexpr):
    """Zero a float32 ``(M, N)`` tensor-memory accumulator."""
    L: gl.constexpr = get_tmem_reg_layout(gl.float32, (M, N), TensorMemoryLayout((M, N), col_stride=1), num_warps)
    t.store(gl.zeros([M, N], gl.float32, L))


@gluon.jit
def _store_rows(
    ptr,
    t,
    M: gl.constexpr,
    N: gl.constexpr,
    num_warps: gl.constexpr,
    TRANSPOSE: gl.constexpr = False,
):
    """Store a float32 ``(M, N)`` tensor-memory accumulator to a row-major ``(M, N)`` (or,
    with ``TRANSPOSE``, ``(N, M)``) global block."""
    L: gl.constexpr = get_tmem_reg_layout(gl.float32, (M, N), TensorMemoryLayout((M, N), col_stride=1), num_warps)
    r = gl.arange(0, M, layout=gl.SliceLayout(1, L))[:, None]
    c = gl.arange(0, N, layout=gl.SliceLayout(0, L))[None, :]
    if TRANSPOSE:
        gl.store(ptr + c * M + r, t.load(L))
    else:
        gl.store(ptr + r * N + c, t.load(L))


@gluon.jit
def _store_column0(ptr, x, M: gl.constexpr, L: gl.constexpr):
    """Store column 0 of a float32 ``(M, ONES)`` sum of ``dh^T @ 1`` tiles (a bias
    gradient, whose columns are equal) in layout ``L`` to a length-M global vector."""
    r = gl.arange(0, M, layout=gl.SliceLayout(1, L))[:, None]
    c = gl.arange(0, ONES, layout=gl.SliceLayout(0, L))[None, :]
    gl.store(ptr + r + c * 0, x, mask=c == 0)


@gluon.jit
def _basis_bwd_kernel(
    qi_ptr, si_ptr, n, n_tiles, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, sv_ptr, g_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, fgtab_ptr, dout_ptr, part_ptr, eps,
    D: gl.constexpr, K: gl.constexpr, PB: gl.constexpr, G: gl.constexpr, GP: gl.constexpr,
    HID: gl.constexpr, F: gl.constexpr, BLOCK: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """Tiles ``pid, pid + programs, ...``: the MLP rebuilt, its backward from the basis
    gradient, and the program's float32 sums of the weight and bias gradients, written
    to ``part_ptr[pid]`` in the Triton backward's layout (W1 ``(HID, GP)``, b1, W2, b2, W3
    ``(F, HID)``, b3). The weight gradients accumulate in tensor memory over the
    program's tiles; b1's and b2's per tile, then over the tiles in registers; b3's per
    row of the tile, then over the rows once."""
    dt: gl.constexpr = w1_ptr.dtype.element_ty
    LI: gl.constexpr = gl.BlockedLayout([1, GP], [32, 1], [num_warps, 1], [1, 0])
    LY: gl.constexpr = gl.BlockedLayout([1, F], [32, 1], [num_warps, 1], [1, 0])
    LO: gl.constexpr = gl.BlockedLayout([1, ONES], [32, 1], [num_warps, 1], [1, 0])
    TH: gl.constexpr = TensorMemoryLayout((BLOCK, HID), col_stride=1)
    LH: gl.constexpr = get_tmem_reg_layout(gl.float32, (BLOCK, HID), TH, num_warps)

    w1_s = _matrix_smem(w1_ptr, HID, G, HID, GP, dt, num_warps)
    w2_s = _matrix_smem(w2_ptr, HID, HID, HID, HID, dt, num_warps)
    w3_s = _matrix_smem(w3_ptr, F, HID, F, HID, dt, num_warps)
    b1_s = _vector_smem(b1_ptr, HID, num_warps)
    b2_s = _vector_smem(b2_ptr, HID, num_warps)
    ones_s = gl.allocate_shared_memory(dt, [BLOCK, ONES], gl.NVMMASharedLayout.get_default_for([BLOCK, ONES], dt))
    ones_s.store(gl.full([BLOCK, ONES], 1.0, dt, LO))
    x_s = gl.allocate_shared_memory(dt, [BLOCK, GP], gl.NVMMASharedLayout.get_default_for([BLOCK, GP], dt))
    ### a1, then dh1; a2, then dh2: each buffer is written again once the MMAs that read it are done.
    a1_s = gl.allocate_shared_memory(dt, [BLOCK, HID], gl.NVMMASharedLayout.get_default_for([BLOCK, HID], dt))
    a2_s = gl.allocate_shared_memory(dt, [BLOCK, HID], gl.NVMMASharedLayout.get_default_for([BLOCK, HID], dt))
    dy_s = gl.allocate_shared_memory(dt, [BLOCK, F], gl.NVMMASharedLayout.get_default_for([BLOCK, F], dt))
    g2_s = gl.allocate_shared_memory(
        gl.float32,
        [BLOCK, HID],
        gl.NVMMASharedLayout.get_default_for([BLOCK, HID], gl.float32),
    )
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    ### Tensor memory (tmem_columns): h1, then GELU's factor at h1; h2, then da2, then da1; the sums.
    t_a = allocate_tensor_memory(gl.float32, [BLOCK, HID], TH)
    t_b = allocate_tensor_memory(gl.float32, [BLOCK, HID], TH)
    t_w2 = allocate_tensor_memory(gl.float32, [HID, HID], TensorMemoryLayout((HID, HID), col_stride=1))
    t_w1 = allocate_tensor_memory(gl.float32, [HID, GP], TensorMemoryLayout((HID, GP), col_stride=1))
    t_b1 = allocate_tensor_memory(gl.float32, [HID, ONES], TensorMemoryLayout((HID, ONES), col_stride=1))
    t_b2 = allocate_tensor_memory(gl.float32, [HID, ONES], TensorMemoryLayout((HID, ONES), col_stride=1))
    t_w3 = allocate_tensor_memory(gl.float32, [HID, F], TensorMemoryLayout((HID, F), col_stride=1))
    _zero(t_w2, HID, HID, num_warps)
    _zero(t_w1, HID, GP, num_warps)
    ### The hidden layers' bias gradients: each tile's dh^T @ 1 (a fresh accumulator), summed over the tiles in
    ### float32 registers, IEEE adds as the Triton kernels' (a tensor-core sum over all tiles rounds less closely).
    L1: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (HID, ONES), TensorMemoryLayout((HID, ONES), col_stride=1), num_warps
    )
    db1 = gl.zeros([HID, ONES], gl.float32, L1)
    db2 = gl.zeros([HID, ONES], gl.float32, L1)
    _zero(t_w3, HID, F, num_warps)
    fy = gl.arange(0, F, layout=gl.SliceLayout(0, LY))
    db3 = gl.zeros([BLOCK, F], gl.float32, LY)
    pid = gl.program_id(0)
    geo = _geometry(qi_ptr, si_ptr, pid, n, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr, sn_ptr, D, BLOCK,
                    gl.SliceLayout(1, LI))  # fmt: skip
    phase = 0
    for tile in range(pid, n_tiles, gl.num_programs(0)):
        inv = _invariants(*geo, sv_ptr, g_ptr, eps, D, K, PB, GP, BLOCK, LI)
        geo = _geometry(qi_ptr, si_ptr, tile + gl.num_programs(0), n, q_off, s_off, qr_ptr, qn_ptr, qw_ptr, sr_ptr,
                        sn_ptr, D, BLOCK, gl.SliceLayout(1, LI))  # fmt: skip
        x_s.store(inv.to(dt))
        fence_async_shared()
        t_a.store(_bias_tile(b1_s, BLOCK, HID, LH))
        tcgen05_mma(x_s, w1_s.permute((1, 0)), t_a)
        phase = _mma_wait(bar, phase)
        ### GELU (the low half of the 64-bit entry) and its factor (the high half) at h1.
        v = gl.load(fgtab_ptr + _bits(t_a.load(LH).to(dt)))
        a1_s.store((v & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True).to(dt))
        t_a.store((v >> 32).to(gl.int32).to(gl.float32, bitcast=True))
        fence_async_shared()
        t_b.store(_bias_tile(b2_s, BLOCK, HID, LH))
        tcgen05_mma(a1_s, w2_s.permute((1, 0)), t_b)
        tcgen05_commit(bar)
        ### The tile's basis gradient, while the MMA runs.
        p = tile.to(gl.int64) * BLOCK + gl.arange(0, BLOCK, layout=gl.SliceLayout(1, LY))
        dy = gl.load(dout_ptr + p[:, None] * F + fy[None, :], mask=(p < n)[:, None], other=0.0)
        db3 += dy.to(gl.float32)
        dy_s.store(dy)
        ### Each writer fences its stores to the async proxy before the barrier that precedes the MMAs reading them:
        ### the first of them (dy @ W3) reads no buffer written later, so no later barrier stands before it.
        fence_async_shared()
        mbarrier.wait(bar, phase)
        phase ^= 1
        v = gl.load(fgtab_ptr + _bits(t_b.load(LH).to(dt)))
        g2_s.store((v >> 32).to(gl.int32).to(gl.float32, bitcast=True))
        a2_s.store((v & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True).to(dt))
        fence_async_shared()
        ### An MMA that overwrites an accumulator waits at a barrier for every warp's loads of it (here h2's).
        gl.barrier()
        tcgen05_mma(dy_s, w3_s, t_b, use_acc=False)
        tcgen05_mma(a2_s.permute((1, 0)), dy_s, t_w3)
        phase = _mma_wait(bar, phase)
        a2_s.store((t_b.load(LH).to(dt).to(gl.float32) * g2_s.load(LH)).to(dt))
        fence_async_shared()
        gl.barrier()  # every warp's loads of da2
        tcgen05_mma(a2_s, w2_s, t_b, use_acc=False)
        tcgen05_mma(a2_s.permute((1, 0)), a1_s, t_w2)
        tcgen05_mma(a2_s.permute((1, 0)), ones_s, t_b2, use_acc=False)
        phase = _mma_wait(bar, phase)
        db2 += t_b2.load(L1)
        a1_s.store((t_b.load(LH).to(dt).to(gl.float32) * t_a.load(LH)).to(dt))
        fence_async_shared()
        tcgen05_mma(a1_s.permute((1, 0)), x_s, t_w1)
        tcgen05_mma(a1_s.permute((1, 0)), ones_s, t_b1, use_acc=False)
        phase = _mma_wait(bar, phase)
        db1 += t_b1.load(L1)
    mbarrier.invalidate(bar)
    part = part_ptr + pid.to(gl.int64) * (HID * GP + 2 * HID + HID * HID + F * HID + F)
    _store_rows(part, t_w1, HID, GP, num_warps)
    part += HID * GP
    _store_column0(part, db1, HID, L1)
    part += HID
    _store_rows(part, t_w2, HID, HID, num_warps)
    part += HID * HID
    _store_column0(part, db2, HID, L1)
    part += HID
    _store_rows(part, t_w3, HID, F, num_warps, TRANSPOSE=True)
    part += F * HID
    gl.store(part + fy, gl.sum(db3, axis=0))


def float32_shared_bytes(meta: dict) -> int:
    r"""The shared memory of one program of the float32 forward: the three transposed
    weights and the tile's transposed layer inputs, float32."""
    hid, f, gp = meta["HID"], meta["F"], meta["GP"]
    return 4 * (gp * hid + hid * hid + hid * f + max(gp, hid) * BLOCK)


def float32_occupancy(meta: dict, device: torch.device) -> tuple[int, int]:
    r"""The float32 forward's programs per multiprocessor and registers per thread: as many
    programs as the multiprocessor's shared memory holds (each with the per-block share
    the driver reserves) and its threads allow, and its register file split evenly among
    their threads (in the allocation unit of 8 registers, at most 255). At 64 hidden
    units that is 4 programs of 128 registers on Blackwell, where the kernel spills a few
    hundred bytes per thread and still runs fastest. A multiprocessor that holds no
    program gives ``(0, 0)``."""
    props = torch.cuda.get_device_properties(device)
    threads = props.warp_size * WARPS
    reserved = props.shared_memory_per_multiprocessor - props.shared_memory_per_block_optin
    per_sm = min(
        props.shared_memory_per_multiprocessor // (float32_shared_bytes(meta) + reserved),
        props.max_threads_per_multi_processor // threads,
    )
    if per_sm == 0:
        return 0, 0
    return per_sm, min(255, props.regs_per_multiprocessor // (per_sm * threads) // 8 * 8)


def forward(qi, si, n, q_off, s_off, geo, weights, ftab, out, eps, meta, sm_count) -> None:
    r"""The basis of ``n`` pairs into ``out`` (the Triton forward's arguments)."""
    n_tiles = -(-n // BLOCK)
    if meta["NARROW"]:
        _basis_fwd_kernel[(programs(meta, False, n_tiles, sm_count),)](
            qi, si, n, n_tiles, q_off, s_off, *geo, *weights, ftab.view(torch.int16), out, eps,
            BLOCK=BLOCK, num_warps=WARPS, enable_fp_fusion=False, **_kernel_meta(meta),
        )  # fmt: skip
    else:
        per_sm, regs = float32_occupancy(meta, qi.device)
        _basis_fwd32_kernel[(_grid(per_sm, n_tiles, sm_count),)](
            qi, si, n, n_tiles, q_off, s_off, *geo, *weights, out, eps,
            BLOCK=BLOCK, num_warps=WARPS, maxnreg=regs, enable_fp_fusion=False, **_kernel_meta(meta),
        )  # fmt: skip


def backward_parts(qi, si, n, q_off, s_off, geo, weights, fgtab, dout, eps, meta, sm_count) -> torch.Tensor:
    r"""The per-program float32 sums of the weight and bias gradients ``(programs, ...)``
    (the Triton backward's ``parts``)."""
    hid, gp, f = meta["HID"], meta["GP"], meta["F"]
    n_tiles = -(-n // BLOCK)
    progs = programs(meta, True, n_tiles, sm_count)
    parts = torch.empty(
        progs,
        hid * gp + 2 * hid + hid * hid + f * hid + f,
        device=qi.device,
        dtype=torch.float32,
    )
    _basis_bwd_kernel[(progs,)](
        qi, si, n, n_tiles, q_off, s_off, *geo, *weights, fgtab, dout, parts, eps,
        BLOCK=BLOCK, num_warps=WARPS, enable_fp_fusion=False, **_kernel_meta(meta),
    )  # fmt: skip
    return parts


def _kernel_meta(meta: dict) -> dict:
    return {k: meta[k] for k in ("D", "K", "PB", "G", "GP", "HID", "F")}
