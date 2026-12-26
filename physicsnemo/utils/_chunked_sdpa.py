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

r"""Chunked scaled dot-product attention for very asymmetric sequence lengths.

When one side of an attention has :math:`N` tokens and the other only
:math:`M \ll N`, fused attention kernels launch about ``B * H`` thread blocks
for the pass that loops over the long side, and most of the GPU sits idle.
The helpers here split the long side into chunks that run as extra heads:

- :func:`_chunked_encode_sdpa`: few queries over many keys/values. The chunks
  are merged with their log-sum-exp, and backward runs unchunked.
- :func:`_chunked_decode_sdpa`: many queries over few keys/values. Each query
  row has its own softmax, so the chunks are simply concatenated.

Everything here is private. The FLARE attention layer and the domain-parallel
attention patches are the callers.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F
from torch.fx.experimental.symbolic_shapes import (
    has_static_value as _has_static_value,
)
from torch.nn.attention import SDPBackend
from torch.utils._python_dispatch import _disable_current_modes

aten = torch.ops.aten

# Minimum tokens per chunk of the long sequence.
_MIN_CHUNK_SIZE = 2048
# Longest short sequence (latent queries) for which chunking is used.
_MAX_SHORT_SEQ_LEN = 256


def _any_sharded(*tensors: torch.Tensor) -> bool:
    r"""Return whether any tensor is something other than a plain tensor.

    True for ``ShardTensor``, ``DTensor`` and any other tensor subclass. The
    exact-type test gives the same answer in eager mode and under
    ``torch.compile``, and needs no import of ``physicsnemo.domain_parallel``.
    """
    return any(type(t) not in (torch.Tensor, torch.nn.Parameter) for t in tensors)


def _is_static_int(val: object) -> bool:
    r"""Return whether ``val`` is an integer with a value known at trace time.

    Under ``torch.compile`` a symbolic size also passes ``isinstance(val,
    int)``; ``has_static_value`` is what tells the two apart.
    """
    return isinstance(val, int) and _has_static_value(val)


def _is_static_scale(scale: object) -> bool:
    r"""Return whether ``scale`` is ``None`` or a number known at trace time."""
    return scale is None or (
        isinstance(scale, (int, float)) and _has_static_value(scale)
    )


@functools.lru_cache(maxsize=None)
def _sm_count_cached(device_index: int) -> int:
    r"""Return the cached streaming multiprocessor count for a CUDA device."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@torch.compiler.assume_constant_result
def _get_sm_count(device_index: int | None) -> int:
    r"""Return the SM count for ``device_index`` as a compile-time constant."""
    index = torch.cuda.current_device() if device_index is None else device_index
    return _sm_count_cached(index)


def _num_chunks(
    batch_size: int,
    num_heads: int,
    long_seq_len: int,
    short_seq_len: int,
    device: torch.device,
) -> int:
    r"""Choose how many chunks to split the long sequence of an SDPA into.

    Splitting the long side into chunks folded into the head dimension gives
    the kernel ``B * H * K`` independent blocks in place of ``B * H``. Shared
    by encode (chunks of keys/values) and decode (chunks of queries).

    The chunk count targets ``ceil(num_sms / (B * H))`` chunks, is capped so
    each chunk holds at least ``_MIN_CHUNK_SIZE`` tokens, and is snapped to the
    closest exact divisor of ``long_seq_len`` within a factor of two when one
    exists, so the reshape needs no tail.

    Parameters
    ----------
    batch_size : int
        Batch size :math:`B`.
    num_heads : int
        Number of attention heads :math:`H`.
    long_seq_len : int
        Length :math:`N` of the long (chunked) sequence.
    short_seq_len : int
        Length :math:`M` of the short sequence.
    device : torch.device
        Device on which attention runs.
    Returns
    -------
    int
        Number of chunks (``1`` when chunking is disabled).

    Notes
    -----
    Chunking is disabled (``1`` is returned) for non-CUDA devices, for
    ``short_seq_len > _MAX_SHORT_SEQ_LEN``, for ``long_seq_len < max(4 * short_seq_len,
    2 * _MIN_CHUNK_SIZE)``, and when any size is symbolic (for example under
    ``torch.compile`` with ``dynamic=True``, or once the default compile has
    seen a second sequence length), because the chunk count must be a
    concrete integer.
    """
    if device.type != "cuda" or not (
        _is_static_int(batch_size)
        and _is_static_int(num_heads)
        and _is_static_int(long_seq_len)
        and _is_static_int(short_seq_len)
    ):
        return 1
    if short_seq_len > _MAX_SHORT_SEQ_LEN or long_seq_len < max(
        4 * short_seq_len, 2 * _MIN_CHUNK_SIZE
    ):
        return 1
    target_chunks = math.ceil(
        _get_sm_count(device.index) / max(batch_size * num_heads, 1)
    )
    max_chunks = max(1, long_seq_len // _MIN_CHUNK_SIZE)
    k_raw = max(1, min(target_chunks, max_chunks))
    if k_raw <= 1 or long_seq_len % k_raw == 0:
        return k_raw
    # Closest exact divisor within a factor of two (the smaller one on a tie).
    # A plain loop: ``min(..., key=...)`` graph-breaks under torch.compile.
    best_d = 0
    best_dist = 0
    for d in range(max(2, k_raw // 2), min(max_chunks, k_raw * 2) + 1):
        if long_seq_len % d == 0:
            dist = abs(d - k_raw)
            if best_d == 0 or dist < best_dist:
                best_d = d
                best_dist = dist
    return best_d if best_d > 0 else k_raw


@functools.lru_cache(maxsize=None)
def _probe_encode_backend(
    device_index: int,
    dtype: torch.dtype,
    head_dim: int,
    head_dim_v: int,
    cudnn_enabled: bool,
    flash_enabled: bool,
    efficient_enabled: bool,
    math_enabled: bool,
    deterministic: bool,
    priority_order: tuple[int, ...],
) -> str:
    r"""Ask PyTorch which SDPA backend it would run for this configuration.

    Calls PyTorch's own dispatcher (``torch._fused_sdp_choice``) once per key
    on tiny real tensors of the same device, dtype and head dims (requiring
    grad, as the backward kernel runs too), for the case the chunked encode
    handles: no mask, no dropout, not causal. The answer therefore follows
    PyTorch's backend priority order, its cuDNN version and hardware checks,
    and deterministic mode.

    The enabled flags, deterministic mode and priority order are not used
    directly; they are the global state the dispatcher reads, and are part of
    the cache key so that each state gets its own answer.

    Returns
    -------
    str
        ``"cudnn"``, ``"flash"``, ``"efficient"``, or ``"none"`` when PyTorch
        would run the math backend (or no backend at all).
    """
    device = torch.device("cuda", device_index)

    def _mk(seq_len: int, dim: int = head_dim) -> torch.Tensor:
        return torch.zeros(
            1, 1, seq_len, dim, device=device, dtype=dtype, requires_grad=True
        )

    # Real tensors even if reached while a fake / proxy dispatch mode is active.
    with _disable_current_modes():
        q, k, v = _mk(8), _mk(16), _mk(16, head_dim_v)
        choice = int(torch._fused_sdp_choice(q, k, v, None, 0.0, False))
    if choice == int(SDPBackend.CUDNN_ATTENTION):
        return "cudnn"
    if choice == int(SDPBackend.FLASH_ATTENTION):
        return "flash"
    if choice == int(SDPBackend.EFFICIENT_ATTENTION):
        return "efficient"
    return "none"


@torch.compiler.assume_constant_result
def _select_encode_backend(
    device_type: str,
    device_index: int | None,
    dtypes: tuple[torch.dtype, torch.dtype, torch.dtype],
    head_dims: tuple[int, int, int],
    autocast_dtype: torch.dtype | None = None,
    *,
    allow_fallback_none: bool = False,
) -> str:
    r"""Choose the SDPA backend for the chunked encode: the one PyTorch would run.

    The chunked encode needs the kernel's log-sum-exp, so it calls the fused
    kernels directly rather than through
    :func:`torch.nn.functional.scaled_dot_product_attention`. To stay in line
    with plain SDPA, the backend is the one PyTorch's dispatcher picks
    (:func:`_probe_encode_backend`). That honors an enclosing
    :func:`torch.nn.attention.sdpa_kernel` context (with or without
    ``set_priority``), deterministic mode, and PyTorch's rules for when cuDNN
    is preferred over flash attention.

    The direct cuDNN and flash calls need fp16/bf16 inputs with equal head
    dims (``<= 256``, a multiple of 8). When PyTorch picks one of them for
    inputs outside that, memory-efficient attention is used if it is enabled.

    Marked :func:`torch.compiler.assume_constant_result`: under
    ``torch.compile`` it runs once at trace time on Python metadata and the
    resulting string is baked into the graph, so a later change of the
    ``sdpa_kernel`` context does not change an already compiled graph.

    Returns
    -------
    str
        ``"cudnn"``, ``"flash"`` or ``"efficient"``. With
        ``allow_fallback_none``, ``"none"`` when no fused kernel applies (CPU,
        float64, mixed dtypes, or fused backends disabled); the caller then
        falls back to plain SDPA. Without it, ``"efficient"`` in those cases.
    """
    fallback = "none" if allow_fallback_none else "efficient"
    if device_type != "cuda":
        return fallback
    eff_dtypes = (
        tuple(autocast_dtype if d == torch.float32 else d for d in dtypes)
        if autocast_dtype is not None
        else dtypes
    )
    if not (
        eff_dtypes[0] == eff_dtypes[1] == eff_dtypes[2]
        and eff_dtypes[0] in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return fallback
    index = torch.cuda.current_device() if device_index is None else device_index
    cudnn_enabled = (
        bool(torch.backends.cuda.cudnn_sdp_enabled())
        if hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
        else False
    )
    flash_enabled = bool(torch.backends.cuda.flash_sdp_enabled())
    efficient_enabled = bool(torch.backends.cuda.mem_efficient_sdp_enabled())
    math_enabled = bool(torch.backends.cuda.math_sdp_enabled())
    # In warn-only mode PyTorch still runs the nondeterministic kernels.
    deterministic = bool(
        torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
    )
    priority_order = (
        tuple(int(b) for b in torch._C._get_sdp_priority_order())
        if hasattr(torch._C, "_get_sdp_priority_order")
        else ()
    )
    backend = _probe_encode_backend(
        index,
        eff_dtypes[0],
        head_dims[0],
        head_dims[2],
        cudnn_enabled,
        flash_enabled,
        efficient_enabled,
        math_enabled,
        deterministic,
        priority_order,
    )
    if backend in ("cudnn", "flash") and not (
        eff_dtypes[0] in (torch.float16, torch.bfloat16)
        and head_dims[0] <= 256
        and head_dims[0] % 8 == 0
        and len(set(head_dims)) == 1
    ):
        # The direct cuDNN / flash calls do not take these inputs (the public
        # SDPA pads the head dim; the raw flash op does not).
        backend = (
            "efficient"
            if efficient_enabled and not deterministic and head_dims[0] == head_dims[1]
            else "none"
        )
    if backend == "none":
        return fallback
    return backend


def _aten_sdpa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    backend: str,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Run one SDPA forward kernel that also returns its log-sum-exp.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ``(output, log_sumexp, philox_seed, philox_offset)`` in the kernel's
        native layouts (cuDNN log-sum-exp may be 4D; efficient attention pads
        the log-sum-exp sequence dim to an alignment multiple).
    """
    if backend == "cudnn":
        out = aten._scaled_dot_product_cudnn_attention(
            q, k, v, None, True, 0.0, False, False, scale=scale
        )
        return out[0], out[1], out[6], out[7]
    if backend == "flash":
        out = aten._scaled_dot_product_flash_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=False,
            return_debug_mask=False,
            scale=scale,
        )
        return out[0], out[1], out[6], out[7]
    if backend == "efficient":
        out = aten._scaled_dot_product_efficient_attention(
            q,
            k,
            v,
            None,
            compute_log_sumexp=True,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
        return out[0], out[1], out[2], out[3]
    raise ValueError(f"Unsupported encode SDPA backend: {backend!r}")


def _kernel_output_layout(
    t: torch.Tensor, like: torch.Tensor | None = None
) -> torch.Tensor:
    r"""Return ``t`` in a fused attention kernel's output memory layout.

    The efficient-attention kernels write their ``(B, H, S, D)`` output with
    ``(B, S, H, D)``-contiguous memory. In half precision the backward kernel
    computes ``delta = rowsum(dO * O)`` itself and reads ``O`` assuming that
    layout, so a saved output in plain ``(B, H, S, D)``-contiguous order gives
    garbage dQ/dK (dV is unaffected); fp32 computes ``delta`` with strided ops
    and does not care. Other kernels write ``(B, H, S, D)``-contiguous
    outputs and expect that layout back. Elementwise products of the kernel
    output keep the layout, but reductions and collectives return contiguous
    tensors. No copy if ``t`` is already in the requested layout.

    Parameters
    ----------
    t : torch.Tensor
        ``(B, H, S, D)`` attention output.
    like : torch.Tensor | None, optional
        Output of the forward kernel whose layout to match. ``None`` selects
        the efficient-attention ``(B, S, H, D)``-contiguous layout.

    Returns
    -------
    torch.Tensor
        Same values viewed as ``(B, H, S, D)``: ``(B, H, S, D)``-contiguous
        when ``like`` is, ``(B, S, H, D)``-contiguous memory otherwise.
    """
    if like is not None and like.is_contiguous():
        return t.contiguous()
    return t.transpose(1, 2).contiguous().transpose(1, 2)


def _split_kernel_lse(
    kernel_lse: torch.Tensor, seq_len_q: int
) -> tuple[torch.Tensor, tuple[int, int]]:
    r"""Take a forward kernel's log-sum-exp apart into values and layout.

    Each fused kernel returns its log-sum-exp in its own layout: cuDNN may
    return ``(..., S_q, 1)``, and efficient attention pads the sequence dim to
    an alignment multiple. This function and :func:`_lse_kernel_layout` are
    the only places that know about those layouts.

    Parameters
    ----------
    kernel_lse : torch.Tensor
        Log-sum-exp as returned by the forward kernel.
    seq_len_q : int
        Query sequence length :math:`S_q`.

    Returns
    -------
    tuple[torch.Tensor, tuple[int, int]]
        The plain fp32 ``(..., S_q)`` log-sum-exp, and the kernel layout as
        ``(ndim, padded_len)`` for :func:`_lse_kernel_layout`.
    """
    flat = kernel_lse.squeeze(-1) if kernel_lse.ndim == 4 else kernel_lse
    return flat[..., :seq_len_q].float(), (kernel_lse.ndim, flat.shape[-1])


def _lse_kernel_layout(lse: torch.Tensor, layout: tuple[int, int]) -> torch.Tensor:
    r"""Rebuild the layout a backward kernel expects from a plain log-sum-exp.

    Inverse of :func:`_split_kernel_lse`: a backward kernel reads the
    log-sum-exp in the layout its forward kernel produced.

    Parameters
    ----------
    lse : torch.Tensor
        Plain fp32 log-sum-exp of shape :math:`(B, H, S_q)`.
    layout : tuple[int, int]
        ``(ndim, padded_len)`` of the forward kernel's log-sum-exp, from
        :func:`_split_kernel_lse`.

    Returns
    -------
    torch.Tensor
        ``(B, H, S_q, 1)`` for a 4D kernel layout, ``(B, H, padded_len)`` with
        ``lse`` in the valid region and zeros in the padding for a padded
        one, and contiguous ``(B, H, S_q)`` otherwise.
    """
    ndim, padded_len = layout
    if ndim == 4:
        return lse.unsqueeze(-1).contiguous()
    seq_len_q = lse.shape[-1]
    if padded_len != seq_len_q:
        out = torch.zeros(
            lse.shape[0], lse.shape[1], padded_len, device=lse.device, dtype=lse.dtype
        )
        out[..., :seq_len_q] = lse
        return out
    return lse.contiguous()


def _encode_local_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    backend: str,
    num_chunks: int,
    *,
    scale: float | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]:
    r"""Encode SDPA forward with keys/values chunked along the sequence.

    Splits ``k``/``v`` (length :math:`N`) into ``num_chunks`` slices folded
    into the head dimension, repeats the short ``q`` (length :math:`M`) across
    them, runs one ``backend`` kernel, and merges the per-chunk outputs with
    the standard log-sum-exp reduction in fp32. Tokens left over when
    :math:`N` is not divisible by ``num_chunks`` run in one extra unchunked
    call on the tail and join the same reduction, so no padding or mask is
    needed.

    The returned output and log-sum-exp equal those of one unchunked kernel
    call on the full ``k``/``v`` (up to rounding), so backward can run
    unchunked on the full tensors (:func:`_encode_local_bwd`). The output is
    in the kernel's memory layout. The log-sum-exp is the plain fp32
    :math:`(B, H, M)` one, which the caller puts back into the kernel's
    layout with :func:`_lse_kernel_layout` once any further merging is done.
    Shared by the single-GPU encode and the domain-parallel replicated-query
    SDPA.

    ``out_dtype`` is the dtype of the returned output and defaults to the
    kernel's output dtype. A caller that merges the result further (across
    ranks) passes ``torch.float32`` so that a half-precision output is rounded
    only once, after its own merge.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]
        ``(output, log_sumexp, philox_seed, philox_offset, lse_layout)``.
    """
    seq_len_q = q.shape[2]
    if num_chunks <= 1:
        out, kernel_lse, philox_seed, philox_offset = _aten_sdpa_fwd(
            q, k, v, backend, scale=scale
        )
        lse, lse_layout = _split_kernel_lse(kernel_lse, seq_len_q)
        if out_dtype is not None and out_dtype != out.dtype:
            out = _kernel_output_layout(out.to(out_dtype), like=out)
        return out, lse, philox_seed, philox_offset, lse_layout

    batch_size, num_heads, _, dim_qk = q.shape
    seq_len_kv = k.shape[2]
    dim_v = v.shape[3]
    chunk_len = seq_len_kv // num_chunks
    main_len = chunk_len * num_chunks

    q_c = (
        q.unsqueeze(2)
        .expand(batch_size, num_heads, num_chunks, seq_len_q, dim_qk)
        .reshape(batch_size, num_heads * num_chunks, seq_len_q, dim_qk)
        .contiguous()
    )
    k_main = k if main_len == seq_len_kv else k[:, :, :main_len, :]
    v_main = v if main_len == seq_len_kv else v[:, :, :main_len, :]
    k_c = k_main.reshape(batch_size, num_heads * num_chunks, chunk_len, dim_qk)
    v_c = v_main.reshape(batch_size, num_heads * num_chunks, chunk_len, dim_v)

    out_c, lse_c, philox_seed, philox_offset = _aten_sdpa_fwd(
        q_c, k_c, v_c, backend, scale=scale
    )
    valid_lse_c, lse_layout = _split_kernel_lse(lse_c, seq_len_q)
    valid_lse_c = valid_lse_c.reshape(batch_size, num_heads, num_chunks, seq_len_q)
    out_view = out_c.reshape(batch_size, num_heads, num_chunks, seq_len_q, dim_v)

    if main_len < seq_len_kv:
        out_t, lse_t, _, _ = _aten_sdpa_fwd(
            q,
            k[:, :, main_len:, :].contiguous(),
            v[:, :, main_len:, :].contiguous(),
            backend,
            scale=scale,
        )
        valid_lse_t, _ = _split_kernel_lse(lse_t, seq_len_q)
        all_lse = torch.cat([valid_lse_c, valid_lse_t.unsqueeze(2)], dim=2)
        all_out = torch.cat([out_view, out_t.unsqueeze(2)], dim=2)
    else:
        all_lse = valid_lse_c
        all_out = out_view

    global_lse = torch.logsumexp(all_lse, dim=2)  # (B, H, M), fp32
    weights = torch.exp(all_lse - global_lse.unsqueeze(2))
    merged_out = (all_out.float() * weights.unsqueeze(-1)).sum(dim=2)
    merged_out = merged_out.to(out_c.dtype if out_dtype is None else out_dtype)
    merged_out = _kernel_output_layout(merged_out, like=out_c)
    return merged_out, global_lse, philox_seed, philox_offset, lse_layout


def _encode_local_bwd(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    log_sumexp: torch.Tensor,
    philox_seed: torch.Tensor,
    philox_offset: torch.Tensor,
    backend: str,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Unchunked encode SDPA backward on the full ``q``/``k``/``v``.

    Backward kernels already parallelize over key/value blocks, so the long
    sequence keeps the GPU busy without chunking. ``output`` and
    ``log_sumexp`` come from :func:`_encode_local_fwd` (or, under domain
    parallelism, its cross-rank merge), in the kernel's layouts
    (:func:`_kernel_output_layout`, :func:`_lse_kernel_layout`).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(grad_q, grad_k, grad_v)``.
    """
    grad_output = grad_output.contiguous()
    if backend == "cudnn":
        lse_arg = log_sumexp.unsqueeze(-1) if log_sumexp.ndim == 3 else log_sumexp
        grad_q, grad_k, grad_v = aten._scaled_dot_product_cudnn_attention_backward(
            grad_output,
            q,
            k,
            v,
            output,
            lse_arg,
            philox_seed,
            philox_offset,
            None,
            None,
            None,
            q.shape[2],
            k.shape[2],
            0.0,
            False,
            scale=scale,
        )
    elif backend == "flash":
        grad_q, grad_k, grad_v = aten._scaled_dot_product_flash_attention_backward(
            grad_output,
            q,
            k,
            v,
            output,
            log_sumexp,
            None,
            None,
            q.shape[2],
            k.shape[2],
            0.0,
            False,
            philox_seed,
            philox_offset,
            scale=scale,
        )
    elif backend == "efficient":
        (
            grad_q,
            grad_k,
            grad_v,
            _grad_bias,
        ) = aten._scaled_dot_product_efficient_attention_backward(
            grad_output,
            q,
            k,
            v,
            None,
            output,
            log_sumexp,
            philox_seed,
            philox_offset,
            grad_input_mask=(True, True, True, False),
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
    else:
        raise ValueError(f"Unsupported encode SDPA backend: {backend!r}")
    return grad_q, grad_k, grad_v


class _ChunkedEncodeSDPA(torch.autograd.Function):
    r"""Encode SDPA: chunked forward with log-sum-exp merge, unchunked backward.

    All tensors are plain local tensors of shape :math:`(B, H, S, D)`.
    """

    @staticmethod
    def forward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        backend: str,
        num_chunks: int,
        scale: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Return ``(output, log_sumexp, philox_seed, philox_offset)``."""
        out, lse, philox_seed, philox_offset, lse_layout = _encode_local_fwd(
            q, k, v, backend, num_chunks, scale=scale
        )
        return out, _lse_kernel_layout(lse, lse_layout), philox_seed, philox_offset

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        r"""Save inputs and merged statistics for backward."""
        q, k, v, backend, _num_chunks, scale = inputs
        out, lse, philox_seed, philox_offset = output
        ctx.save_for_backward(q, k, v, out, lse, philox_seed, philox_offset)
        ctx.backend = backend
        ctx.scale = scale
        ctx.mark_non_differentiable(lse, philox_seed, philox_offset)

    @staticmethod
    def backward(
        ctx,
        grad_output: torch.Tensor,
        _grad_lse: torch.Tensor | None = None,
        _grad_seed: torch.Tensor | None = None,
        _grad_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        r"""Return the gradients of ``q``, ``k`` and ``v``."""
        q, k, v, out, lse, philox_seed, philox_offset = ctx.saved_tensors
        grad_q, grad_k, grad_v = _encode_local_bwd(
            grad_output,
            q,
            k,
            v,
            out,
            lse,
            philox_seed,
            philox_offset,
            ctx.backend,
            scale=ctx.scale,
        )
        return grad_q, grad_k.contiguous(), grad_v.contiguous(), None, None, None


def _chunked_encode_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    r"""Scaled dot-product attention for few queries over many keys (:math:`M \ll N`).

    Fused attention forward kernels parallelize over query blocks, so with
    few queries (:math:`M \le 256`) they launch only about ``B * H`` thread
    blocks and each loops over all :math:`N` keys, leaving most SMs idle.
    Whether a kernel splits the keys/values internally depends on the
    backend: PyTorch's bundled FlashAttention-2 does, cuDNN and
    FlashAttention-3/4 do not.

    To be fast on any backend, this splits ``k``/``v`` along :math:`N` into
    chunks folded into the head dimension, runs one forward kernel, and merges
    the per-chunk results with the log-sum-exp reduction (a non-divisible
    tail runs as one extra call; no padding or mask). Backward runs unchunked
    on the full tensors, since backward kernels already parallelize over the
    keys/values. The kernel is the one PyTorch would run for plain SDPA
    (:func:`_select_encode_backend`), so an enclosing
    :func:`torch.nn.attention.sdpa_kernel` context is respected;
    :func:`torch.nn.attention.activate_flash_attention_impl` (for example
    ``"FA3"`` / ``"FA4"``) changes the flash kernel used.

    Small or unsupported problems (CPU, float64, :math:`M > 256`, short
    :math:`N`, broadcast shapes, symbolic shapes or scale, fused backends
    disabled) fall back to
    :func:`torch.nn.functional.scaled_dot_product_attention`. Sharded tensors
    (``ShardTensor`` / ``DTensor``) also go straight to it, where the
    replicated-query patch applies the same chunked local kernel.

    Under ``torch.compile`` the backend and chunk count are chosen when the
    graph is traced, so a later change of an enclosing ``sdpa_kernel``
    context does not change an already compiled graph.

    Parameters
    ----------
    q : torch.Tensor
        Query tensor of shape :math:`(B, H, M, D)`.
    k : torch.Tensor
        Key tensor of shape :math:`(B, H, N, D)`.
    v : torch.Tensor
        Value tensor of shape :math:`(B, H, N, D_v)`.
    scale : float | None, optional
        Attention scale factor passed to SDPA.

    Returns
    -------
    torch.Tensor
        Attention output of shape :math:`(B, H, M, D_v)`.
    """
    if _any_sharded(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    if not (
        q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and q.device.type == "cuda"
        and q.shape[0] == k.shape[0] == v.shape[0]
        and q.shape[1] == k.shape[1] == v.shape[1]
        and k.shape[2] == v.shape[2] > 0
        and q.shape[3] == k.shape[3]
    ):
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    num_chunks = _num_chunks(
        q.shape[0],
        q.shape[1],
        k.shape[2],
        q.shape[2],
        q.device,
    )
    # ``scale`` is baked into the autograd function, so it must be static too.
    if num_chunks <= 1 or not _is_static_scale(scale):
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    autocast_dtype = (
        torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    )
    backend = _select_encode_backend(
        q.device.type,
        q.device.index,
        (q.dtype, k.dtype, v.dtype),
        (int(q.shape[-1]), int(k.shape[-1]), int(v.shape[-1])),
        autocast_dtype,
        allow_fallback_none=True,
    )
    if backend == "none":
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    if autocast_dtype is not None:
        q, k, v = (
            t.to(autocast_dtype) if t.dtype == torch.float32 else t for t in (q, k, v)
        )
    out, _lse, _seed, _offset = _ChunkedEncodeSDPA.apply(
        q.contiguous(), k.contiguous(), v.contiguous(), backend, num_chunks, scale
    )
    return out


def _chunked_decode_local(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    **kwargs,
) -> torch.Tensor:
    r"""Chunked decode SDPA on local tensors (:func:`_chunked_decode_sdpa`).

    Same computation and arguments as :func:`_chunked_decode_sdpa`, without
    its check for sharded inputs. The domain-parallel attention patch calls
    this on each rank's local tensors, which are ``FakeTensor`` /
    ``FunctionalTensor`` stand-ins while ``torch.compile`` traces and would
    otherwise be taken for sharded ones.
    """
    if not (
        q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and kwargs.get("attn_mask") is None
        and not kwargs.get("is_causal", False)
        and kwargs.get("dropout_p", 0.0) == 0.0
        and not kwargs.get("enable_gqa", False)
        and q.shape[0] == k.shape[0] == v.shape[0]
        and q.shape[1] == k.shape[1] == v.shape[1]
        and k.shape[2] == v.shape[2] > 0
    ):
        return F.scaled_dot_product_attention(q, k, v, scale=scale, **kwargs)

    batch_size, num_heads, seq_len_q, dim_qk = q.shape
    seq_len_kv = k.shape[2]
    dim_v = v.shape[3]
    num_chunks = _num_chunks(
        batch_size,
        num_heads,
        seq_len_q,
        seq_len_kv,
        q.device,
    )
    # ``_num_chunks`` returns 1 off CUDA, so CPU inputs take this fallback.
    if num_chunks <= 1:
        return F.scaled_dot_product_attention(q, k, v, scale=scale, **kwargs)

    chunk_len = seq_len_q // num_chunks
    main_len = chunk_len * num_chunks
    q_main_src = q if main_len == seq_len_q else q[:, :, :main_len, :]
    q_chunked = q_main_src.reshape(
        batch_size, num_heads * num_chunks, chunk_len, dim_qk
    )
    k_chunked = (
        k.unsqueeze(2)
        .expand(batch_size, num_heads, num_chunks, seq_len_kv, dim_qk)
        .reshape(batch_size, num_heads * num_chunks, seq_len_kv, dim_qk)
        .contiguous()
    )
    v_chunked = (
        v.unsqueeze(2)
        .expand(batch_size, num_heads, num_chunks, seq_len_kv, dim_v)
        .reshape(batch_size, num_heads * num_chunks, seq_len_kv, dim_v)
        .contiguous()
    )
    y_main = F.scaled_dot_product_attention(
        q_chunked, k_chunked, v_chunked, scale=scale, **kwargs
    ).reshape(batch_size, num_heads, main_len, dim_v)
    if main_len == seq_len_q:
        return y_main
    # Compute the small remainder (< num_chunks rows, <= 256 keys) directly
    # rather than through fused SDPA: avoids a PyTorch 2.13 cuDNN SDPA
    # backward plan-cache bug when a cached plan at the tail shape is reused
    # with different grad_output strides, and costs negligible compute.
    eff_scale = (dim_qk**-0.5) if scale is None else scale
    tail_dtype = (
        torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    )
    # Autocast would cast the matmul inputs back to fp16/bf16.
    with torch.autocast(q.device.type, enabled=False):
        q_tail = q[:, :, main_len:, :].to(tail_dtype)
        attn_weights = (
            torch.matmul(q_tail, k.to(tail_dtype).transpose(-2, -1)) * eff_scale
        )
        attn_weights = torch.softmax(attn_weights, dim=-1)
        y_tail = torch.matmul(attn_weights, v.to(tail_dtype)).to(y_main.dtype)
    return torch.cat([y_main, y_tail], dim=2)


def _chunked_decode_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    **kwargs,
) -> torch.Tensor:
    r"""Scaled dot-product attention for many queries over few keys (:math:`N \gg M`).

    Fused attention backward kernels parallelize over key/value blocks, so
    with few keys (:math:`M \le 256`) they launch only about ``B * H`` thread
    blocks and each loops over all :math:`N` queries. This reshapes the long
    query sequence into chunks folded into the head dimension (repeating the
    small ``k`` and ``v`` across chunks) and calls plain
    :func:`torch.nn.functional.scaled_dot_product_attention`. Each query row
    has its own softmax, so no merge is needed and autograd handles backward.
    Any non-divisible tail is computed directly (in fp32 for fp16/bf16
    inputs) and concatenated back along the sequence dimension.

    Small or unsupported problems (CPU, :math:`M > 256`, short :math:`N`, a
    mask, dropout, causal attention, broadcast shapes, symbolic shapes) and
    sharded tensors (``ShardTensor`` / ``DTensor``) fall back to one plain
    SDPA call.

    Parameters
    ----------
    q : torch.Tensor
        Query tensor of shape :math:`(B, H, N, D)`.
    k : torch.Tensor
        Key tensor of shape :math:`(B, H, M, D)`.
    v : torch.Tensor
        Value tensor of shape :math:`(B, H, M, D_v)`.
    scale : float | None, optional
        Attention scale factor passed to SDPA.
    **kwargs
        Additional keyword arguments forwarded to
        :func:`torch.nn.functional.scaled_dot_product_attention`.

    Returns
    -------
    torch.Tensor
        Attention output of shape :math:`(B, H, N, D_v)`.
    """
    if _any_sharded(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, scale=scale, **kwargs)
    return _chunked_decode_local(q, k, v, scale=scale, **kwargs)
