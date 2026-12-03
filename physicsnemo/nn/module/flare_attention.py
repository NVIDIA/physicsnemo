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

"""FLARE (Fast Low-rank Attention Routing Engine) attention layer.

This module provides the FLARE attention mechanism,
an alternative to the PhysicsAttention attention mechanism of the Transolver.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch.utils._python_dispatch import _disable_current_modes

from physicsnemo.core.version_check import OptionalImport

from .physics_attention import _project_input

te = OptionalImport("transformer_engine.pytorch")


aten = torch.ops.aten


def _flare_any_sharded(*tensors: torch.Tensor) -> bool:
    r"""Return whether any tensor defines custom ``__torch_function__`` dispatch.

    Matches ``ShardTensor``, ``DTensor``, and other tensor subclasses without
    importing ``physicsnemo.domain_parallel`` (preserving the module layer
    hierarchy) or probing for a ``_spec`` attribute that Dynamo cannot wrap
    under ``torch.compile(fullgraph=True)``.
    """
    return torch.overrides.has_torch_function(tensors)


@functools.lru_cache(maxsize=None)
def _flare_sm_count_cached(device_index: int) -> int:
    r"""Return the cached streaming multiprocessor count for a CUDA device."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@torch.compiler.assume_constant_result
def _flare_get_sm_count(device_index: int | None) -> int:
    r"""Return the SM count for ``device_index`` as a compile-time constant."""
    index = torch.cuda.current_device() if device_index is None else device_index
    return _flare_sm_count_cached(index)


def _flare_num_chunks(
    batch_size: int,
    num_heads: int,
    long_seq_len: int,
    short_seq_len: int,
    device: torch.device,
    *,
    min_chunk_size: int = 2048,
) -> int:
    r"""Choose how many chunks to split the long sequence of a FLARE SDPA into.

    FLARE attention is highly asymmetric: one side has ``N`` tokens and the
    other ``M \ll N`` latents. Fused attention kernels then launch only about
    ``B * H`` thread blocks for the pass that loops over the long side, leaving
    most SMs idle. Splitting the long side into chunks folded into the head
    dimension gives ``B * H * K`` independent blocks. Shared by encode (chunks
    of keys/values) and decode (chunks of queries).

    The chunk count targets ``ceil(num_sms / (B * H))`` chunks, is capped so
    each chunk holds at least ``min_chunk_size`` tokens, and is snapped to the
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
        Length :math:`M` of the short (latent) sequence.
    device : torch.device
        Device on which attention runs.
    min_chunk_size : int, optional
        Minimum tokens per chunk. Default is ``2048``.

    Returns
    -------
    int
        Number of chunks (``1`` when chunking is disabled).

    Notes
    -----
    Chunking is disabled (``1`` is returned) for non-CUDA devices, for
    ``short_seq_len > 256``, for ``long_seq_len < max(4 * short_seq_len,
    2 * min_chunk_size)``, and for symbolic shapes (``SymInt``, for example
    under ``torch.compile`` with ``dynamic=True``), because the chunk count
    must be a concrete integer.
    """
    if (
        device.type != "cuda"
        or not isinstance(long_seq_len, int)
        or not isinstance(short_seq_len, int)
        or not isinstance(batch_size, int)
        or not isinstance(num_heads, int)
    ):
        return 1
    if short_seq_len > 256 or long_seq_len < max(4 * short_seq_len, 2 * min_chunk_size):
        return 1
    target_ctas = _flare_get_sm_count(device.index)
    target_chunks = math.ceil(target_ctas / max(batch_size * num_heads, 1))
    max_chunks = max(1, long_seq_len // min_chunk_size)
    k_raw = max(1, min(target_chunks, max_chunks))
    if k_raw <= 1 or long_seq_len % k_raw == 0:
        return k_raw
    divisors = [
        d
        for d in range(max(2, k_raw // 2), min(max_chunks, k_raw * 2) + 1)
        if long_seq_len % d == 0
    ]
    if divisors:
        return min(divisors, key=lambda d: abs(d - k_raw))
    return k_raw


def _flare_decode_num_chunks(
    batch_size: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    device: torch.device,
    *,
    min_chunk_size: int = 2048,
) -> int:
    r"""Number of query chunks for FLARE decode SDPA.

    Thin wrapper over :func:`_flare_num_chunks` with the long side being the
    queries (``seq_len_q``) and the short side the keys/values
    (``seq_len_kv``).
    """
    return _flare_num_chunks(
        batch_size,
        num_heads,
        seq_len_q,
        seq_len_kv,
        device,
        min_chunk_size=min_chunk_size,
    )


@functools.lru_cache(maxsize=None)
def _flare_sdpa_backend_supported(
    backend: str,
    device_index: int,
    dtype: torch.dtype,
    head_dim: int,
    enabled: bool,
) -> bool:
    r"""Probe whether PyTorch's ``backend`` SDPA kernel runs for this configuration.

    Probes :func:`torch.backends.cuda.can_use_cudnn_attention` or
    :func:`torch.backends.cuda.can_use_flash_attention` once per key with tiny
    real tensors of the same device, dtype and head dim (requiring grad so
    backward eligibility is checked too), for the case FLARE encode uses: no
    mask, no dropout, not causal. ``enabled`` (the matching
    ``torch.backends.cuda.*_sdp_enabled()`` flag) is part of the cache key so
    an enclosing ``sdpa_kernel`` context gets its own entry.
    """
    if not enabled:
        return False
    if backend == "cudnn":
        probe = getattr(torch.backends.cuda, "can_use_cudnn_attention", None)
    elif backend == "flash":
        probe = getattr(torch.backends.cuda, "can_use_flash_attention", None)
    elif backend == "efficient":
        probe = getattr(torch.backends.cuda, "can_use_efficient_attention", None)
    else:
        return False
    if probe is None:
        return False
    device = torch.device("cuda", device_index)

    def _mk(seq_len: int) -> torch.Tensor:
        return torch.zeros(
            1, 1, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True
        )

    # Real tensors even if reached while a fake / proxy dispatch mode is active.
    with _disable_current_modes():
        q, k, v = _mk(8), _mk(16), _mk(16)
        params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, False)
        return bool(probe(params, False))


@torch.compiler.assume_constant_result
def _flare_select_encode_backend(
    device_type: str,
    device_index: int | None,
    dtypes: tuple[torch.dtype, torch.dtype, torch.dtype],
    head_dims: tuple[int, int, int],
    autocast_dtype: torch.dtype | None = None,
    *,
    allow_fallback_none: bool = False,
) -> str:
    r"""Choose the SDPA backend for FLARE's chunked encode, in priority order.

    Tries cuDNN, then flash attention, then memory-efficient attention,
    honoring the ``torch.backends.cuda.*_sdp_enabled()`` flags (so an
    enclosing :func:`torch.nn.attention.sdpa_kernel` context is respected) and
    PyTorch's own capability checks. cuDNN and flash need CUDA fp16/bf16 inputs
    with equal head dims (``<= 256``, a multiple of 8).

    Marked :func:`torch.compiler.assume_constant_result`: under
    ``torch.compile`` it runs once at trace time on Python metadata and the
    resulting string is baked into the graph.

    Returns
    -------
    str
        ``"cudnn"``, ``"flash"``, ``"efficient"``, or ``"none"`` (only when
        ``allow_fallback_none`` and no backend with log-sum-exp output is
        enabled; the caller then falls back to plain SDPA).
    """
    if device_type != "cuda":
        return "none" if allow_fallback_none else "efficient"
    eff_dtypes = (
        tuple(autocast_dtype if d.is_floating_point else d for d in dtypes)
        if autocast_dtype is not None
        else dtypes
    )
    index = torch.cuda.current_device() if device_index is None else device_index
    half_eligible = (
        eff_dtypes[0] == eff_dtypes[1] == eff_dtypes[2]
        and eff_dtypes[0] in (torch.float16, torch.bfloat16)
        and head_dims[0] <= 256
        and head_dims[0] % 8 == 0
        and len(set(head_dims)) == 1
    )
    if half_eligible:
        if hasattr(
            torch.backends.cuda, "cudnn_sdp_enabled"
        ) and _flare_sdpa_backend_supported(
            "cudnn",
            index,
            eff_dtypes[0],
            head_dims[0],
            torch.backends.cuda.cudnn_sdp_enabled(),
        ):
            return "cudnn"
        if _flare_sdpa_backend_supported(
            "flash",
            index,
            eff_dtypes[0],
            head_dims[0],
            torch.backends.cuda.flash_sdp_enabled(),
        ):
            return "flash"
    if allow_fallback_none:
        efficient_eligible = (
            eff_dtypes[0] == eff_dtypes[1] == eff_dtypes[2]
            and eff_dtypes[0] in (torch.float16, torch.bfloat16, torch.float32)
            and _flare_sdpa_backend_supported(
                "efficient",
                index,
                eff_dtypes[0],
                head_dims[0],
                torch.backends.cuda.mem_efficient_sdp_enabled(),
            )
        )
        if not efficient_eligible:
            return "none"
    return "efficient"


def _flare_aten_sdpa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    backend: str,
    *,
    scale: float | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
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
            q, k, v, None, True, dropout_p, is_causal, False, scale=scale
        )
        return out[0], out[1], out[6], out[7]
    if backend == "flash":
        out = aten._scaled_dot_product_flash_attention(
            q,
            k,
            v,
            dropout_p=dropout_p,
            is_causal=is_causal,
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
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )
        return out[0], out[1], out[2], out[3]
    raise ValueError(f"Unsupported encode SDPA backend: {backend!r}")


def _flare_encode_local_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    backend: str,
    num_chunks: int,
    *,
    scale: float | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Encode SDPA forward with keys/values chunked along the sequence.

    Splits ``k``/``v`` (length :math:`N`) into ``num_chunks`` slices folded
    into the head dimension, repeats the short ``q`` (length :math:`M`) across
    them, runs one ``backend`` kernel, and merges the per-chunk outputs with
    the standard log-sum-exp reduction in fp32. Tokens left over when
    :math:`N` is not divisible by ``num_chunks`` run in one extra unchunked
    call on the tail and join the same reduction, so no padding or mask is
    needed.

    The returned output and log-sum-exp equal those of one unchunked kernel
    call on the full ``k``/``v`` (up to rounding) and are laid out as that
    backend's backward kernel expects, so backward can run unchunked on the
    full tensors (:func:`_flare_encode_local_bwd`). Shared by FLARE's
    single-GPU encode and the domain-parallel replicated-query SDPA.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ``(output, log_sumexp, philox_seed, philox_offset)``.
    """
    if num_chunks <= 1:
        return _flare_aten_sdpa_fwd(
            q, k, v, backend, scale=scale, dropout_p=dropout_p, is_causal=is_causal
        )

    batch_size, num_heads, seq_len_q, dim_qk = q.shape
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

    out_c, lse_c, philox_seed, philox_offset = _flare_aten_sdpa_fwd(
        q_c, k_c, v_c, backend, scale=scale, dropout_p=dropout_p, is_causal=is_causal
    )
    lse_4d = lse_c.ndim == 4
    lse_flat = lse_c.squeeze(-1) if lse_4d else lse_c
    valid_lse_c = lse_flat[..., :seq_len_q].reshape(
        batch_size, num_heads, num_chunks, seq_len_q
    )
    out_view = out_c.reshape(batch_size, num_heads, num_chunks, seq_len_q, dim_v)

    if main_len < seq_len_kv:
        out_t, lse_t, _, _ = _flare_aten_sdpa_fwd(
            q,
            k[:, :, main_len:, :].contiguous(),
            v[:, :, main_len:, :].contiguous(),
            backend,
            scale=scale,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )
        lse_t_flat = lse_t.squeeze(-1) if lse_t.ndim == 4 else lse_t
        valid_lse_t = lse_t_flat[..., :seq_len_q].unsqueeze(2)
        all_lse = torch.cat([valid_lse_c.float(), valid_lse_t.float()], dim=2)
        all_out = torch.cat([out_view, out_t.unsqueeze(2)], dim=2)
    else:
        all_lse = valid_lse_c.float()
        all_out = out_view

    global_lse = torch.logsumexp(all_lse, dim=2)  # (B, H, M), fp32
    weights = torch.exp(all_lse - global_lse.unsqueeze(2))
    merged_out = (all_out.float() * weights.unsqueeze(-1)).sum(dim=2).to(out_c.dtype)
    # Match the forward kernel's output memory layout: some kernels (e.g.
    # efficient attention in half precision) write (B, S, H, D)-contiguous
    # outputs and read the saved output assuming that layout in backward,
    # whereas others write (B, H, S, D)-contiguous outputs and expect that
    # layout in backward.
    if out_c.is_contiguous():
        merged_out = merged_out.contiguous()
    else:
        merged_out = merged_out.transpose(1, 2).contiguous().transpose(1, 2)

    if lse_4d:
        lse_out = global_lse.unsqueeze(-1).contiguous()
    elif lse_flat.shape[-1] != seq_len_q:
        # Efficient attention pads the log-sum-exp sequence dim.
        lse_out = torch.zeros(
            batch_size,
            num_heads,
            lse_flat.shape[-1],
            device=global_lse.device,
            dtype=global_lse.dtype,
        )
        lse_out[..., :seq_len_q] = global_lse
    else:
        lse_out = global_lse.contiguous()
    return merged_out, lse_out, philox_seed, philox_offset


def _flare_encode_local_bwd(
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
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Unchunked encode SDPA backward on the full ``q``/``k``/``v``.

    Backward kernels already parallelize over key/value blocks, so the long
    sequence keeps the GPU busy without chunking. ``output`` and
    ``log_sumexp`` come from :func:`_flare_encode_local_fwd` (or, under domain
    parallelism, its cross-rank merge).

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
            dropout_p,
            is_causal,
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
            dropout_p,
            is_causal,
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
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )
    else:
        raise ValueError(f"Unsupported encode SDPA backend: {backend!r}")
    return grad_q, grad_k, grad_v


class _FlareEncodeSDPA(torch.autograd.Function):
    r"""FLARE encode SDPA: chunked forward with log-sum-exp merge, unchunked backward.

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
        return _flare_encode_local_fwd(q, k, v, backend, num_chunks, scale=scale)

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
        q, k, v, out, lse, philox_seed, philox_offset = ctx.saved_tensors
        grad_q, grad_k, grad_v = _flare_encode_local_bwd(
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


def _flare_encode_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    min_chunk_size: int = 2048,
) -> torch.Tensor:
    r"""Scaled dot-product attention for FLARE encode passes (:math:`M \ll N`).

    In FLARE encode, a few latent queries (:math:`M \le 256`) attend over a
    long token sequence (:math:`N`). Fused attention forward kernels
    parallelize over query blocks, so with small :math:`M` they launch only
    about ``B * H`` thread blocks and each loops over all :math:`N` keys,
    leaving most SMs idle. Whether a kernel splits the keys/values internally
    depends on the backend: PyTorch's bundled FlashAttention-2 does, cuDNN and
    FlashAttention-4 do not.

    To be fast on any backend, this splits ``k``/``v`` along :math:`N` into
    chunks folded into the head dimension, runs one forward kernel, and merges
    the per-chunk results with the log-sum-exp reduction (a non-divisible
    tail runs as one extra call; no padding or mask). Backward runs unchunked
    on the full tensors, since backward kernels already parallelize over the
    keys/values. The kernel is chosen in the order cuDNN, flash attention,
    memory-efficient attention, honoring the ``torch.backends.cuda`` SDPA
    flags, so an enclosing :func:`torch.nn.attention.sdpa_kernel` context is
    respected; :func:`torch.nn.attention.activate_flash_attention_impl`
    (for example ``"FA3"`` / ``"FA4"``) changes the flash kernel used.

    Small or unsupported problems (CPU, :math:`M > 256`, short :math:`N`,
    broadcast shapes, symbolic shapes) fall back to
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
    min_chunk_size : int, optional
        Minimum key/value tokens per chunk. Default is ``2048``.

    Returns
    -------
    torch.Tensor
        Attention output of shape :math:`(B, H, M, D_v)`.
    """
    if _flare_any_sharded(q, k, v):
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
    num_chunks = _flare_num_chunks(
        q.shape[0],
        q.shape[1],
        k.shape[2],
        q.shape[2],
        q.device,
        min_chunk_size=min_chunk_size,
    )
    if num_chunks <= 1:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    autocast_dtype = (
        torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    )
    backend = _flare_select_encode_backend(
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
            t.to(autocast_dtype) if t.is_floating_point() else t for t in (q, k, v)
        )
    out, _lse, _seed, _offset = _FlareEncodeSDPA.apply(
        q.contiguous(), k.contiguous(), v.contiguous(), backend, num_chunks, scale
    )
    return out


def _flare_decode_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    min_chunk_size: int = 2048,
    **kwargs,
) -> torch.Tensor:
    r"""Scaled dot-product attention for FLARE decode passes (:math:`N \gg M`).

    Reshapes the long query sequence into ``num_chunks`` slices folded into the
    head dimension (repeating the small ``k`` and ``v`` tensors across chunks)
    so backward reductions over the short KV dimension launch enough CTAs to
    saturate the GPU. Any non-divisible tail tokens are processed in a second
    SDPA call and concatenated back along the sequence dimension.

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
    min_chunk_size : int, optional
        Minimum query tokens per chunk. Default is ``2048``.
    **kwargs
        Additional keyword arguments forwarded to
        :func:`torch.nn.functional.scaled_dot_product_attention`.

    Returns
    -------
    torch.Tensor
        Attention output of shape :math:`(B, H, N, D_v)`.
    """
    if _flare_any_sharded(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, scale=scale, **kwargs)
    if not (
        q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and q.device.type == "cuda"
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
    num_chunks = _flare_decode_num_chunks(
        batch_size,
        num_heads,
        seq_len_q,
        seq_len_kv,
        q.device,
        min_chunk_size=min_chunk_size,
    )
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
    y_tail = F.scaled_dot_product_attention(
        q[:, :, main_len:, :], k, v, scale=scale, **kwargs
    )
    return torch.cat([y_main, y_tail], dim=2)


def _flare_self_attention(
    x_mid: Float[torch.Tensor, "B H N D"],
    q_global: nn.Parameter,
    self_k: nn.Module,
    self_v: nn.Module,
    scale: float,
) -> Float[torch.Tensor, "B H N D"]:
    r"""FLARE two-pass self-attention kernel.

    Computes low-rank attention via learned global queries: first aggregate
    token values into global slots, then distribute back to tokens.

    Parameters
    ----------
    x_mid : torch.Tensor
        Projected input of shape :math:`(B, H, N, D)`.
    q_global : nn.Parameter
        Learned global queries of shape :math:`(1, H, S, D)`.
    self_k : nn.Module
        Key projection applied to ``x_mid``.
    self_v : nn.Module
        Value projection applied to ``x_mid``.
    scale : float
        Attention scale factor.

    Returns
    -------
    torch.Tensor
        Self-attended output of shape :math:`(B, H, N, D)`.
    """
    G = q_global.to(dtype=x_mid.dtype).expand(x_mid.shape[0], -1, -1, -1)
    k = self_k(x_mid)
    v = self_v(x_mid)
    z = _flare_encode_sdpa(G, k, v, scale=scale)
    return _flare_decode_sdpa(k, G, z, scale=scale)


def _flare_self_attention_te(
    x_mid: Float[torch.Tensor, "B H N D"],
    q_global: nn.Parameter,
    self_k: nn.Module,
    self_v: nn.Module,
    attn_fn: nn.Module,
    heads: int,
) -> Float[torch.Tensor, "B H N D"]:
    r"""FLARE two-pass self-attention kernel on the Transformer Engine backend.

    Same computation as :func:`_flare_self_attention`, but the two attention
    passes run through a Transformer Engine ``DotProductAttention`` module.  Both
    passes are treated as cross-attention because the global-query and token
    sequences have different lengths.  ``DotProductAttention`` consumes ``bshd``
    inputs and returns the head dimensions flattened, so each pass is reshaped
    back to ``bshd``/``bhnd`` around the call.

    Parameters
    ----------
    x_mid : torch.Tensor
        Projected input of shape :math:`(B, H, N, D)`.
    q_global : nn.Parameter
        Learned global queries of shape :math:`(1, H, S, D)`.
    self_k : nn.Module
        Key projection applied to ``x_mid``.
    self_v : nn.Module
        Value projection applied to ``x_mid``.
    attn_fn : nn.Module
        Transformer Engine ``DotProductAttention`` module configured with
        ``qkv_format="bshd"`` and ``attention_type="cross"``.
    heads : int
        Number of attention heads :math:`H`, used to un-flatten the attention
        output.

    Returns
    -------
    torch.Tensor
        Self-attended output of shape :math:`(B, H, N, D)`.
    """
    G = q_global.to(dtype=x_mid.dtype).expand(x_mid.shape[0], -1, -1, -1)
    G = rearrange(G, "b h s d -> b s h d")
    k = rearrange(self_k(x_mid), "b h n d -> b n h d")
    v = rearrange(self_v(x_mid), "b h n d -> b n h d")
    z = attn_fn(G, k, v)
    z = rearrange(z, "b s (h d) -> b s h d", h=heads)
    y = attn_fn(k, G, z)
    return rearrange(y, "b n (h d) -> b h n d", h=heads)


class FLARE(nn.Module):
    r"""FLARE: Fast Low-rank Attention Routing Engine attention layer.
    Adopted:
    - FLARE attention: Fast Low-rank Attention Routing Engine
        paper: https://arxiv.org/abs/2508.12594

    Parameters
    ----------
    dim : int
        Input dimension of the features.
    heads : int, optional
        Number of attention heads. Default is 8.
    dim_head : int, optional
        Dimension of each attention head. Default is 64.
    dropout : float, optional
        Dropout rate. Default is 0.0.
    n_global_queries : int, optional
        Number of learned global queries. Default is 64.
    use_te : bool, optional, default=False
        Whether to use Transformer Engine backend when available.

    Forward
    -------
    x : torch.Tensor[Batch, N_points, N_Channels] ([B, N, C])
    Outputs
    -------
    torch.Tensor[Batch, N_points, N_Channels] ([B, N, C])

    Examples
    --------
    >>> import torch
    >>> flare = FLARE(dim=256, heads=8, dim_head=32)
    >>> x = torch.randn(2, 100, 256)
    >>> outputs = flare(x)
    >>> outputs.shape
    torch.Size([2, 100, 256])
    """

    def __init__(
        self,
        dim,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        n_global_queries: int = 64,
        use_te: bool = False,
    ):
        super().__init__()
        self.use_te = use_te
        self.heads = heads
        self.dim_head = dim_head
        self.scale = 1.0
        # It is recommended by the FLARE authors to use self.scale = 1 if self.dim_head <= 8 else (self.dim_head ** -0.5)
        # but we use self.scale = 1.0 because the recommended scaling is not tested yet.
        inner_dim = dim_head * heads

        linear_layer = te.Linear if self.use_te else nn.Linear

        # Global queries for FLARE self-attention
        self.q_global = nn.Parameter(torch.randn(1, heads, n_global_queries, dim_head))

        # Linear projections for self-attention
        self.in_project_x = linear_layer(dim, inner_dim)
        self.self_k = linear_layer(dim_head, dim_head)
        self.self_v = linear_layer(dim_head, dim_head)

        # Transformer Engine cross-attention supports the unequal global and
        # token sequence lengths used by both FLARE attention passes. Keep
        # dropout in out_dropout so TE and PyTorch use the same dropout site.
        if self.use_te:
            self.attn_fn = te.DotProductAttention(
                num_attention_heads=self.heads,
                kv_channels=self.dim_head,
                attention_dropout=0.0,
                attn_mask_type="no_mask",
                attention_type="cross",
                qkv_format="bshd",
                softmax_scale=self.scale,
            )

        # Linear projection for output
        self.out_linear = linear_layer(inner_dim, dim)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x: Float[torch.Tensor, "B N C"]) -> Float[torch.Tensor, "B N C"]:
        r"""Forward pass of the FLARE module.

        Applies FLARE attention to the input features.

        Parameters
        ----------
        x : torch.Tensor[Batch, N_points, N_Channels] ([B, N, C])
            Input tensor of shape :math:`(B, N, C)` where :math:`B` is batch size,
            :math:`N` is number of points, and :math:`C` is number of channels.

        Returns
        -------
        torch.Tensor[Batch, N_points, N_Channels] ([B, N, C])
            Output tensor of shape :math:`(B, N, C)`, same shape as inputs.
        """

        x_mid = _project_input(
            x,
            self.in_project_x,
            self.heads,
            self.dim_head,
            "B N (H D) -> B N H D",
        )
        x_mid = x_mid.permute(0, 2, 1, 3)  # (B, N, H, D) -> (B, H, N, D)

        if self.use_te:
            y = _flare_self_attention_te(
                x_mid,
                self.q_global,
                self.self_k,
                self.self_v,
                self.attn_fn,
                self.heads,
            )
        else:
            y = _flare_self_attention(
                x_mid,
                self.q_global,
                self.self_k,
                self.self_v,
                self.scale,
            )

        out_x = y.permute(0, 2, 1, 3)  # (B, H, N, D) -> (B, N, H, D)
        out_x = rearrange(out_x, "b n h d -> b n (h d)")
        out_x = self.out_linear(out_x)
        return self.out_dropout(out_x)


class FLAREPlusPlus(nn.Module):
    r"""FLARE++ attention with input-conditioned routing queries.

    FLARE++ first uses learned seeds to summarize the current input into a set
    of routing queries. Those queries then gather values from the input and
    scatter the gathered information back to the input tokens. All three steps
    use scaled dot-product attention, so the cost is linear in the number of
    input tokens when the number of routing queries is fixed.

    For architecture details, see the `FLARE++ paper
    <https://arxiv.org/abs/2608.11519>`_.

    Parameters
    ----------
    dim : int
        Number of input and output channels.
    heads : int, optional
        Number of attention heads. Default is 8.
    dim_head : int, optional
        Number of channels per attention head. Default is 64.
    dropout : float, optional
        Dropout applied after the output projection. Default is 0.0.
    n_global_queries : int, optional
        Number of learned seeds and synthesized routing queries. Default is 64.
    use_te : bool, optional
        Transformer Engine is not currently supported for FLARE++. Default is
        ``False``.
    attn_scale : float | None, optional
        Scale applied to attention scores. ``None`` uses the standard
        ``1 / sqrt(dim_head)`` scale. Default is ``None``.

    Forward
    -------
    x : torch.Tensor
        Input of shape :math:`(B, N, C)`.

    Outputs
    -------
    torch.Tensor
        Output of shape :math:`(B, N, C)`.

    Examples
    --------
    >>> import torch
    >>> attention = FLAREPlusPlus(dim=256, heads=8, dim_head=32)
    >>> output = attention(torch.randn(2, 100, 256))
    >>> output.shape
    torch.Size([2, 100, 256])
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        n_global_queries: int = 64,
        use_te: bool = False,
        attn_scale: float | None = None,
    ) -> None:
        super().__init__()
        if use_te:
            raise ValueError(
                "FLAREPlusPlus does not support Transformer Engine; set use_te=False."
            )
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if heads <= 0:
            raise ValueError(f"heads must be positive, got {heads}")
        if dim_head <= 0:
            raise ValueError(f"dim_head must be positive, got {dim_head}")
        if n_global_queries <= 0:
            raise ValueError(
                f"n_global_queries must be positive, got {n_global_queries}"
            )
        if attn_scale is None:
            attn_scale = dim_head**-0.5
        if not math.isfinite(attn_scale) or attn_scale <= 0.0:
            raise ValueError(
                f"attn_scale must be a positive finite value, got {attn_scale}"
            )

        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.n_global_queries = n_global_queries
        self.use_te = False
        self.scale = float(attn_scale)
        inner_dim = heads * dim_head

        self.q_seed = nn.Parameter(torch.randn(1, heads, n_global_queries, dim_head))
        # A fused projection is mathematically identical to four independent
        # projections and executes them in one matrix multiplication. The
        # chunks are query-synthesis K/V followed by physical K/V.
        self.in_projection = nn.Linear(dim, 4 * inner_dim)
        self.out_linear = nn.Linear(inner_dim, dim)
        self.out_dropout = nn.Dropout(dropout)

    def _compute_attention(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> tuple[
        Float[torch.Tensor, "B H N D"],
        Float[torch.Tensor, "B H N D"],
    ]:
        """Return FLARE++ head outputs and physical keys for backend reuse."""
        query_k, query_v, physical_k, physical_v = self.in_projection(x).chunk(
            4, dim=-1
        )
        query_k, query_v, physical_k, physical_v = (
            rearrange(tensor, "b n (h d) -> b h n d", h=self.heads, d=self.dim_head)
            for tensor in (query_k, query_v, physical_k, physical_v)
        )

        seeds = self.q_seed.to(dtype=x.dtype).expand(x.shape[0], -1, -1, -1)
        queries = F.scaled_dot_product_attention(
            seeds, query_k, query_v, scale=self.scale
        )
        routed_values = F.scaled_dot_product_attention(
            queries, physical_k, physical_v, scale=self.scale
        )
        output = F.scaled_dot_product_attention(
            physical_k, queries, routed_values, scale=self.scale
        )
        return output, physical_k

    def _project_output(
        self, output: Float[torch.Tensor, "B H N D"]
    ) -> Float[torch.Tensor, "B N C"]:
        """Merge attention heads and apply the output projection."""
        output = rearrange(output, "b h n d -> b n (h d)")
        return self.out_dropout(self.out_linear(output))

    def forward(self, x: Float[torch.Tensor, "B N C"]) -> Float[torch.Tensor, "B N C"]:
        r"""Apply FLARE++ dynamic routing to ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, N, C)`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape :math:`(B, N, C)`.
        """
        if not torch.compiler.is_compiling():
            if x.ndim != 3:
                raise ValueError(
                    f"Expected a 3D input tensor (B, N, C), got shape {tuple(x.shape)}"
                )
            # Exact token-sharded FLARE++ needs globally normalized encoders.
            # Ordinary DDP tensors do not expose ``redistribute`` and remain
            # fully supported.
            if hasattr(x, "redistribute"):
                raise NotImplementedError(
                    "FLAREPlusPlus does not yet support token-sharded inputs; "
                    "use replicated inputs with data parallelism."
                )

        output, _ = self._compute_attention(x)
        return self._project_output(output)
