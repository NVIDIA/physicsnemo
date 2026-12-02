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
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import _disable_current_modes

from physicsnemo.core.version_check import OptionalImport

from .physics_attention import _project_input

te = OptionalImport("transformer_engine.pytorch")


@functools.lru_cache(maxsize=None)
def _flare_flash_attention_supported(
    device_index: int,
    dtype: torch.dtype,
    head_dim: int,
    flash_enabled: bool,
) -> bool:
    r"""Probe whether PyTorch's flash SDPA kernel runs for this configuration.

    Probes :func:`torch.backends.cuda.can_use_flash_attention` once per key
    with tiny real tensors of the same device, dtype, and head dim (requiring
    grad so backward eligibility is checked as well). ``flash_enabled`` is
    included in the cache key so an enclosing ``sdpa_kernel`` context that
    toggles flash gets its own entry.
    """
    if not flash_enabled:
        return False
    if not hasattr(torch.backends.cuda, "can_use_flash_attention"):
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
        return bool(torch.backends.cuda.can_use_flash_attention(params, False))


def _flare_any_sharded(*tensors: torch.Tensor) -> bool:
    r"""Return whether any tensor is a ``ShardTensor`` or ``DTensor``.

    Uses ``isinstance`` rather than probing for a ``_spec`` attribute: under
    ``torch.compile(fullgraph=True)`` Dynamo cannot wrap a ``ShardTensorSpec``
    that an attribute probe would surface.
    """
    if all(type(t) is torch.Tensor for t in tensors):
        return False
    from torch.distributed.tensor import DTensor

    from physicsnemo.domain_parallel import ShardTensor

    return any(isinstance(t, (ShardTensor, DTensor)) for t in tensors)


@torch.compiler.assume_constant_result
def _flare_use_flash_encode(
    device_type: str,
    device_index: int | None,
    dtypes: tuple[torch.dtype, torch.dtype, torch.dtype],
    head_dims: tuple[int, int, int],
    autocast_dtype: torch.dtype | None = None,
) -> bool:
    r"""Return whether FLARE encode SDPA should force the flash backend.

    Marked :func:`torch.compiler.assume_constant_result` so under
    ``torch.compile`` the flag query and capability probe run once at trace
    time on Python metadata and the boolean result is baked into the graph
    (matching :func:`physicsnemo.domain_parallel.shard_utils.attention_patches._select_replicated_q_backend`).
    """
    if device_type != "cuda":
        return False
    eff_dtypes = (
        tuple(autocast_dtype if d.is_floating_point else d for d in dtypes)
        if autocast_dtype is not None
        else dtypes
    )
    if not (
        eff_dtypes[0] == eff_dtypes[1] == eff_dtypes[2]
        and eff_dtypes[0] in (torch.float16, torch.bfloat16)
    ):
        return False
    if head_dims[0] > 256 or len(set(head_dims)) != 1:
        return False
    index = torch.cuda.current_device() if device_index is None else device_index
    return _flare_flash_attention_supported(
        index, eff_dtypes[0], head_dims[0], torch.backends.cuda.flash_sdp_enabled()
    )


def _flare_encode_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    r"""Scaled dot-product attention for FLARE encode passes (:math:`M \ll N`).

    In FLARE encode passes, a small number of global or routing queries
    (:math:`M \le 256`) attend over a much longer token sequence (:math:`N \ge 4M`).
    On Hopper and Blackwell GPUs, PyTorch's default cuDNN SDPA forward kernel
    launches only ``B * H`` CTAs for small ``M``, leaving most SMs idle, whereas
    ``SDPBackend.FLASH_ATTENTION`` uses PyTorch's bundled FA2 implementation by
    default, which internally splits K/V across SMs.

    Users can switch the underlying flash implementation via
    :func:`torch.nn.attention.activate_flash_attention_impl` (for example
    ``"FA3"`` or ``"FA4"`` when installed); note that implementations without
    internal split-KV may be slower for :math:`M \ll N` encode passes.

    Sharded tensors (``ShardTensor`` / ``DTensor``) bypass this wrapper and
    dispatch directly to :func:`torch.nn.functional.scaled_dot_product_attention`
    so sharded attention patches (such as ``ReplicatedQSDPA``) handle backend
    selection.

    Under ``torch.compile`` the backend is chosen when the graph is traced, so
    a later change of an enclosing :func:`torch.nn.attention.sdpa_kernel`
    context does not change an already compiled graph. In eager mode the
    context is honored on every call.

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
    if _flare_any_sharded(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    autocast_dtype = (
        torch.get_autocast_dtype("cuda")
        if (q.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
        else None
    )
    if (
        q.ndim == 4
        and k.ndim == 4
        and q.shape[2] <= 256
        and k.shape[2] >= 4 * q.shape[2]
        and _flare_use_flash_encode(
            q.device.type,
            q.device.index,
            (q.dtype, k.dtype, v.dtype),
            (int(q.shape[-1]), int(k.shape[-1]), int(v.shape[-1])),
            autocast_dtype,
        )
    ):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


@functools.lru_cache(maxsize=None)
def _flare_sm_count_cached(device_index: int) -> int:
    r"""Return the cached streaming multiprocessor count for a CUDA device."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@torch.compiler.assume_constant_result
def _flare_get_sm_count(device_index: int | None) -> int:
    r"""Return the SM count for ``device_index`` as a compile-time constant."""
    index = torch.cuda.current_device() if device_index is None else device_index
    return _flare_sm_count_cached(index)


def _flare_decode_num_chunks(
    batch_size: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    device: torch.device,
    *,
    min_chunk_size: int = 2048,
) -> int:
    r"""Choose the number of query chunks for FLARE decode SDPA.

    Splitting a long query sequence across the head dimension increases the
    effective ``B * H`` parallelism for short-KV backward kernels so CUDA SMs
    stay saturated without changing the mathematical attention result.

    Parameters
    ----------
    batch_size : int
        Batch size :math:`B`.
    num_heads : int
        Number of attention heads :math:`H`.
    seq_len_q : int
        Query sequence length :math:`N`.
    seq_len_kv : int
        Key/value sequence length :math:`M`.
    device : torch.device
        Device on which attention runs.
    min_chunk_size : int, optional
        Minimum query tokens per chunk. Default is ``2048``.

    Returns
    -------
    int
        Number of query chunks (``1`` when chunking is disabled).

    Notes
    -----
    Chunking is disabled (``1`` is returned) for non-CUDA devices and for
    symbolic shapes (``SymInt``, for example under ``torch.compile`` with
    ``dynamic=True``), because the chunk count must be a concrete integer.
    """
    if (
        device.type != "cuda"
        or not isinstance(seq_len_q, int)
        or not isinstance(seq_len_kv, int)
        or not isinstance(batch_size, int)
        or not isinstance(num_heads, int)
    ):
        return 1
    if seq_len_kv > 256 or seq_len_q < max(4 * seq_len_kv, 2 * min_chunk_size):
        return 1
    target_ctas = _flare_get_sm_count(device.index)
    target_chunks = math.ceil(target_ctas / max(batch_size * num_heads, 1))
    max_chunks = max(1, seq_len_q // min_chunk_size)
    k_raw = max(1, min(target_chunks, max_chunks))
    if k_raw <= 1 or seq_len_q % k_raw == 0:
        return k_raw
    divisors = [
        d
        for d in range(max(2, k_raw // 2), min(max_chunks, k_raw * 2) + 1)
        if seq_len_q % d == 0
    ]
    if divisors:
        return min(divisors, key=lambda d: abs(d - k_raw))
    return k_raw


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
