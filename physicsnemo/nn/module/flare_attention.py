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

"""FLARE (Fast Low-rank Attention Routing Engine) and FLARE++ attention layers.

This module provides the FLARE and FLARE++ attention mechanisms, linear-cost
alternatives to the PhysicsAttention attention mechanism of the Transolver.
:class:`FLARE` and :class:`FLAREPlusPlus` take keyword-only ``v2`` (default
``False``): the Transolver-based layers by default, or ``v2=True`` for the v2
layers. The attention passes run on ``F.scaled_dot_product_attention`` on
``(B, H, S, D)`` tensors, which also dispatches to
:class:`~physicsnemo.domain_parallel.ShardTensor` for token-sharded inputs, or
a Transformer Engine ``DotProductAttention`` module on ``(B, S, H, D)`` tensors
when ``use_te=True``.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float

from physicsnemo.core.version_check import OptionalImport
from physicsnemo.utils._chunked_sdpa import (
    _chunked_decode_sdpa,
    _chunked_encode_sdpa,
)

from .physics_attention import _project_input

te = OptionalImport("transformer_engine.pytorch")


# FLARE attention kernels, shared by both FLARE layer variants and GALE_FA.
# The SDPA kernels take ``(B, H, S, D)`` tensors; the
# Transformer Engine kernels take ``(B, S, H, D)`` (``bshd``) tensors.


def _flare_attention_te(
    q: Float[torch.Tensor, "B S_q H D"],
    k: Float[torch.Tensor, "B S_kv H D"],
    v: Float[torch.Tensor, "B S_kv H D"],
    attn_fn: nn.Module,
    heads: int,
) -> Float[torch.Tensor, "B S_q H D"]:
    r"""One attention pass through a Transformer Engine ``DotProductAttention``.

    ``attn_fn`` must be configured with ``qkv_format="bshd"`` and
    ``attention_type="cross"`` (query and key sequence lengths differ), as
    built by :func:`_make_flare_attn_fn`. It returns the heads flattened, so
    the output is reshaped back to ``bshd``.

    The inputs are made contiguous first: TE's fused (bf16/fp16) backends
    assume dense ``bshd`` memory and silently read the wrong elements from
    strided views such as the batch-expanded, head-transposed latent queries.
    """
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    return rearrange(attn_fn(q, k, v), "b s (h d) -> b s h d", h=heads)


def _flare_gather_scatter(
    q: Float[torch.Tensor, "B H M D"],
    k: Float[torch.Tensor, "B H N D"],
    v: Float[torch.Tensor, "B H N D"],
    scale: float,
) -> Float[torch.Tensor, "B H N D"]:
    r"""FLARE two-pass kernel: ``M`` queries gather from ``N`` tokens, then scatter back.

    .. math::

        Z = \mathrm{softmax}(Q K^\top s) V, \qquad
        Y = \mathrm{softmax}(K Q^\top s) Z.
    """
    z = _chunked_encode_sdpa(q, k, v, scale=scale)
    return _chunked_decode_sdpa(k, q, z, scale=scale)


def _flare_gather_scatter_te(
    q: Float[torch.Tensor, "B M H D"],
    k: Float[torch.Tensor, "B N H D"],
    v: Float[torch.Tensor, "B N H D"],
    attn_fn: nn.Module,
    heads: int,
) -> Float[torch.Tensor, "B N H D"]:
    r"""Same as :func:`_flare_gather_scatter` on the Transformer Engine backend."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    z = _flare_attention_te(q, k, v, attn_fn, heads)
    return _flare_attention_te(k, q, z, attn_fn, heads)


def _make_flare_attn_fn(heads: int, dim_head: int, scale: float) -> nn.Module:
    r"""Transformer Engine ``DotProductAttention`` for the FLARE TE kernels.

    Both FLARE passes are cross-attention (query and token sequence lengths
    differ). Attention dropout is off; FLARE layers apply dropout after the
    output projection, so TE and PyTorch use the same dropout site.
    """
    return te.DotProductAttention(
        num_attention_heads=heads,
        kv_channels=dim_head,
        attention_dropout=0.0,
        attn_mask_type="no_mask",
        attention_type="cross",
        qkv_format="bshd",
        softmax_scale=scale,
    )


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
    return _flare_gather_scatter(G, k, v, scale)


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
    passes run through a Transformer Engine ``DotProductAttention`` module
    (:func:`_flare_gather_scatter_te`).  Both passes are treated as
    cross-attention because the global-query and token sequences have different
    lengths.  ``DotProductAttention`` consumes contiguous ``bshd`` inputs, so the
    inputs are reshaped to ``bshd`` and the output back to ``bhnd``.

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
    # Transpose to bshd before projecting so k and v are already contiguous in
    # bshd layout (zero-copy when x_mid came from (B, N, H, D) via permute).
    x_bshd = rearrange(x_mid, "b h n d -> b n h d").contiguous()
    k = self_k(x_bshd)
    v = self_v(x_bshd)
    y = _flare_gather_scatter_te(G, k, v, attn_fn, heads)
    return rearrange(y, "b n h d -> b h n d")


# ---------------------------------------------------------------------------
# Building blocks of the v2 layers (``v2=True``)
# ---------------------------------------------------------------------------


def _reject_variant_options(owner: type, v2: bool, options: dict[str, Any]) -> None:
    r"""Raise if an option of the other variant is set to a non-default value.

    Parameters
    ----------
    owner : type
        Class whose ``__init__`` signature holds the option defaults.
    v2 : bool
        Variant being built.
    options : dict[str, Any]
        Options that only apply to the other variant, by argument name.

    Raises
    ------
    ValueError
        If any option differs from its default in ``owner.__init__``.
    """
    params = inspect.signature(owner.__init__).parameters
    changed = [f"{n}={v!r}" for n, v in options.items() if v != params[n].default]
    if changed:
        raise ValueError(
            f"{owner.__name__}(v2={v2}) got {', '.join(changed)}; "
            f"these options only apply with v2={not v2}."
        )


def _check_dims(dim: int, heads: int, dim_head: int | None) -> int:
    """Validate the v2 layer sizes and return the per-head width."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    if heads <= 0:
        raise ValueError(f"heads must be positive, got {heads}")
    if dim_head is None:
        if dim % heads != 0:
            raise ValueError(
                f"dim must be divisible by heads, got dim={dim}, heads={heads}"
            )
        dim_head = dim // heads
    if heads * dim_head != dim:
        raise ValueError(
            "FLARE / FLAREPlusPlus with v2=True project dim -> dim, so "
            "heads * dim_head must equal dim; "
            f"got heads={heads}, dim_head={dim_head}, dim={dim}"
        )
    return dim_head


def _check_te(use_te: bool, name: str) -> None:
    if use_te and not te.available:
        raise ImportError(
            f"{name}(use_te=True) requires Transformer Engine. Install it with "
            "`pip install transformer-engine`, or set use_te=False."
        )


def _head_norm(
    dim_head: int,
    *,
    enabled: bool,
    use_rmsnorm: bool,
    elementwise_affine: bool,
    use_te: bool = False,
) -> nn.Module:
    r"""Per-head normalization: RMSNorm (``eps=1e-6``), LayerNorm, or identity.

    With ``use_te=True`` affine norms are Transformer Engine ``RMSNorm`` /
    ``LayerNorm``. Transformer Engine norms always carry a learnable weight, so
    non-affine norms stay PyTorch modules (they have no parameters).
    """
    if not enabled:
        return nn.Identity()
    if use_te and elementwise_affine:
        if use_rmsnorm:
            return te.RMSNorm(dim_head, eps=1e-6)
        return te.LayerNorm(dim_head)
    if use_rmsnorm:
        return nn.RMSNorm(dim_head, eps=1e-6, elementwise_affine=elementwise_affine)
    return nn.LayerNorm(dim_head, elementwise_affine=elementwise_affine)


def _linear(dim: int, use_te: bool = False) -> nn.Module:
    r"""``Linear(dim, dim)``: ``nn.Linear``, or Transformer Engine ``Linear``."""
    return te.Linear(dim, dim) if use_te else nn.Linear(dim, dim)


def _init_identity_noise(proj: nn.Module) -> None:
    r"""Initialize a square linear layer to identity plus small noise, zero bias.

    The weight is :math:`I + \epsilon` with :math:`\epsilon \sim
    \mathcal{N}_{[-2, 2]}(0, 0.02^2)` (truncated normal), so the projection
    starts close to the identity map.
    """
    with torch.no_grad():
        nn.init.trunc_normal_(proj.weight, mean=0.0, std=0.02, a=-2.0, b=2.0)
        proj.weight.add_(
            torch.eye(
                proj.weight.shape[0],
                dtype=proj.weight.dtype,
                device=proj.weight.device,
            )
        )
        proj.bias.zero_()


def _init_latents(latents: nn.Parameter) -> None:
    r"""Initialize latent query tokens from :math:`\mathcal{N}(0, 0.02^2)`."""
    nn.init.normal_(latents, mean=0.0, std=0.02)


class _FLARELayerBase(nn.Module):
    r"""Backend plumbing of the v2 layers of :class:`FLARE` and :class:`FLAREPlusPlus`.

    Activations are kept in ``(B, H, S, D)`` layout for the SDPA kernels and
    in ``(B, S, H, D)`` layout (``bshd``) for the Transformer Engine kernels.
    """

    heads: int
    dim_head: int
    scale: float
    use_te: bool

    # Instances pickled before the ``v2`` option existed are Transolver-based
    # (``v2=False``) layers.
    v2: bool = False

    def _tokens(self, x: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        r"""Project ``(B, N, C)`` tokens and split heads into the backend layout."""
        x = _project_input(x, proj, self.heads, self.dim_head, "B N (H D) -> B N H D")
        return x if self.use_te else x.permute(0, 2, 1, 3)

    def _project_tokens(
        self, x: torch.Tensor, *projs: nn.Module
    ) -> tuple[torch.Tensor, ...]:
        r"""Project ``(B, N, C)`` tokens through ``projs`` into the backend layout.

        For plain ``nn.Linear`` layers (``use_te=False``), concatenates the
        weights and biases into one ``F.linear`` call while preserving each
        projection's separate ``state_dict`` parameters.
        """
        if not self.use_te and len(projs) > 1:
            weight = torch.cat([p.weight for p in projs], dim=0)
            bias = (
                torch.cat([p.bias for p in projs], dim=0)
                if projs[0].bias is not None
                else None
            )
            chunks = F.linear(x, weight, bias).chunk(len(projs), dim=-1)
            return tuple(
                rearrange(
                    c, "b n (h d) -> b n h d", h=self.heads, d=self.dim_head
                ).permute(0, 2, 1, 3)
                for c in chunks
            )
        return tuple(self._tokens(x, p) for p in projs)

    def _latents(self, q: torch.Tensor, batch: int) -> torch.Tensor:
        r"""Broadcast ``(H, M, D)`` latent queries over the batch in the backend layout."""
        if self.use_te:
            q = rearrange(q, "h m d -> m h d")
        return q.unsqueeze(0).expand(batch, -1, -1, -1)

    def _per_head(self, t: torch.Tensor) -> torch.Tensor:
        r"""View a per-head vector ``(H,)`` so it broadcasts over the backend layout."""
        return t.view(1, 1, -1, 1) if self.use_te else t.view(1, -1, 1, 1)

    def _encode(self, q, k, v) -> torch.Tensor:
        if self.use_te:
            return _flare_attention_te(q, k, v, self.attn_fn, self.heads)
        return _chunked_encode_sdpa(q, k, v, scale=self.scale)

    def _gather_scatter(self, q, k, v) -> torch.Tensor:
        if self.use_te:
            return _flare_gather_scatter_te(q, k, v, self.attn_fn, self.heads)
        return _flare_gather_scatter(q, k, v, self.scale)

    def _merge_heads(self, y: torch.Tensor) -> torch.Tensor:
        if not self.use_te:
            y = y.permute(0, 2, 1, 3)  # (B, H, N, D) -> (B, N, H, D)
        return rearrange(y, "b n h d -> b n (h d)")

    def _check_input(self, x: torch.Tensor) -> None:
        r"""Input checks of the v2 layers; they also run under ``torch.compile``."""
        if x.ndim != 3:
            raise ValueError(
                f"Expected a 3D input tensor (B, N, C), got shape {tuple(x.shape)}"
            )
        # Token-sharded inputs are supported through the SDPA kernels'
        # ShardTensor dispatch; Transformer Engine attention is not
        # ShardTensor aware and would attend over the local shard only.
        if self.use_te and hasattr(x, "redistribute"):
            raise NotImplementedError(
                f"{type(self).__name__}(use_te=True) does not support "
                "token-sharded inputs; use use_te=False for domain parallelism."
            )


class FLARE(_FLARELayerBase):
    r"""FLARE: Fast Low-rank Attention Routing Engine attention layer.

    Learned latent queries gather information from all tokens and scatter it
    back, so the cost is linear in the number of tokens:

    .. math::

        Z = \mathrm{softmax}(Q K^\top s) V, \qquad
        Y = \mathrm{softmax}(K Q^\top s) Z.

    ``v2`` selects one of two layers:

    - ``v2=False`` (default): the Transolver-based FLARE layer. The input is
      projected to ``heads * dim_head`` channels, keys and values come from
      ``dim_head x dim_head`` projections shared by all heads, the global
      queries are drawn from :math:`\mathcal{N}(0, 1)` and :math:`s = 1`.
    - ``v2=True``: per-head latent queries
      :math:`Q \in \mathbb{R}^{H \times M \times D}`, keys/values
      :math:`K = x W_K`, :math:`V = x W_V` from ``dim x dim`` linear maps
      initialized to identity plus small noise, scale :math:`s = D^{-1/2}`,
      and with ``qk_norm=True`` per-head normalization of queries and keys.
      Requires ``heads * dim_head == dim``.

    See the `FLARE paper <https://arxiv.org/abs/2508.12594>`_.

    Parameters
    ----------
    dim : int
        Number of input and output channels :math:`C`.
    heads : int, optional, default=8
        Number of attention heads :math:`H`.
    dim_head : int | None, optional, default=None
        Channels per head :math:`D`. ``None`` uses ``dim // heads`` with
        ``v2=True`` and 64 with ``v2=False``.
    dropout : float, optional, default=0.0
        Dropout after the output projection.
    n_global_queries : int, optional, default=64
        Number of latent (global) queries :math:`M` per head.
    use_te : bool, optional, default=False
        Use Transformer Engine layers and ``DotProductAttention`` (CUDA only).
        With ``v2=True`` the per-head norms are Transformer Engine norms too.
    v2 : bool, optional, default=False
        Keyword-only. Build the v2 layer; ``False`` builds the
        Transolver-based FLARE layer.
    qk_norm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Normalize latent queries and keys per
        head (affine). ``None`` resolves to ``True`` with ``v2=True``.
    use_rmsnorm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Use RMSNorm (``eps=1e-6``) for the
        per-head norms; ``False`` uses LayerNorm. ``None`` resolves to
        ``True`` with ``v2=True``.

    Forward
    -------
    x : torch.Tensor
        Input of shape :math:`(B, N, C)`.

    Outputs
    -------
    torch.Tensor
        Output of shape :math:`(B, N, C)`.

    Raises
    ------
    ValueError
        If ``qk_norm`` or ``use_rmsnorm`` is set to a non-default value with
        ``v2=False``.

    Notes
    -----
    :meth:`no_weight_decay` returns the names of this module's parameters that
    should be optimized without weight decay (the latent queries with
    ``v2=True``; none with ``v2=False``). Training code should use it to build
    optimizer parameter groups.

    With ``use_te=False``, token-sharded
    :class:`~physicsnemo.domain_parallel.ShardTensor` inputs are supported and
    the output keeps the token sharding. ``use_te=True`` does not support
    token-sharded inputs.

    Examples
    --------
    >>> import torch
    >>> flare = FLARE(dim=256, heads=8, dim_head=32)
    >>> flare(torch.randn(2, 100, 256)).shape
    torch.Size([2, 100, 256])
    >>> flare_v2 = FLARE(dim=256, heads=8, v2=True)
    >>> flare_v2(torch.randn(2, 100, 256)).shape
    torch.Size([2, 100, 256])
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int | None = None,
        dropout: float = 0.0,
        n_global_queries: int = 64,
        use_te: bool = False,
        *,
        v2: bool = False,
        qk_norm: bool | None = None,
        use_rmsnorm: bool | None = None,
    ) -> None:
        super().__init__()
        self.v2 = v2
        if v2:
            self._init_v2(
                dim=dim,
                heads=heads,
                dim_head=dim_head,
                dropout=dropout,
                n_global_queries=n_global_queries,
                use_te=use_te,
                qk_norm=qk_norm,
                use_rmsnorm=use_rmsnorm,
            )
        else:
            _reject_variant_options(
                FLARE, v2, {"qk_norm": qk_norm, "use_rmsnorm": use_rmsnorm}
            )
            self._init_v1(
                dim=dim,
                heads=heads,
                dim_head=64 if dim_head is None else dim_head,
                dropout=dropout,
                n_global_queries=n_global_queries,
                use_te=use_te,
            )

    def _init_v1(
        self,
        *,
        dim: int,
        heads: int,
        dim_head: int,
        dropout: float,
        n_global_queries: int,
        use_te: bool,
    ) -> None:
        r"""Build the Transolver-based FLARE layer (``v2=False``)."""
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
            self.attn_fn = _make_flare_attn_fn(self.heads, self.dim_head, self.scale)

        # Linear projection for output
        self.out_linear = linear_layer(inner_dim, dim)
        self.out_dropout = nn.Dropout(dropout)

    def _init_v2(
        self,
        *,
        dim: int,
        heads: int,
        dim_head: int | None,
        dropout: float,
        n_global_queries: int,
        use_te: bool,
        qk_norm: bool | None,
        use_rmsnorm: bool | None,
    ) -> None:
        r"""Build the v2 FLARE layer (``v2=True``)."""
        _check_te(use_te, "FLARE")
        dim_head = _check_dims(dim, heads, dim_head)
        if n_global_queries <= 0:
            raise ValueError(
                f"n_global_queries must be positive, got {n_global_queries}"
            )
        qk_norm = True if qk_norm is None else qk_norm
        use_rmsnorm = True if use_rmsnorm is None else use_rmsnorm
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.n_global_queries = n_global_queries
        self.scale = dim_head**-0.5
        self.use_te = use_te

        self.latent_q = nn.Parameter(torch.empty(heads, n_global_queries, dim_head))

        def norm() -> nn.Module:
            return _head_norm(
                dim_head,
                enabled=qk_norm,
                use_rmsnorm=use_rmsnorm,
                elementwise_affine=True,
                use_te=use_te,
            )

        self.q_norm = norm()
        self.k_norm = norm()
        self.k_proj = _linear(dim, use_te)
        self.v_proj = _linear(dim, use_te)
        self.out_proj = _linear(dim, use_te)
        self.out_dropout = nn.Dropout(dropout)
        if use_te:
            self.attn_fn = _make_flare_attn_fn(heads, dim_head, self.scale)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Initialize the latent queries and, with ``v2=True``, the K/V projections.

        With ``v2=True``, the latent queries are drawn from
        :math:`\mathcal{N}(0, 0.02^2)` and the K/V projections are set to
        identity plus small truncated-normal noise (std 0.02) with zero bias.
        With ``v2=False``, the global queries are redrawn from
        :math:`\mathcal{N}(0, 1)`, as at construction. Linear layers keep
        their own initialization otherwise. Model-level initializers call this
        after their generic weight initialization.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if not self.v2:
            nn.init.normal_(self.q_global)
            return
        _init_latents(self.latent_q)
        _init_identity_noise(self.k_proj)
        _init_identity_noise(self.v_proj)

    def no_weight_decay(self) -> set[str]:
        r"""Names of this module's parameters to train without weight decay.

        Parameters
        ----------
        None

        Returns
        -------
        set[str]
            Parameter names relative to this module: the latent queries with
            ``v2=True``, none with ``v2=False``.
        """
        return {"latent_q"} if self.v2 else set()

    def forward(self, x: Float[torch.Tensor, "B N C"]) -> Float[torch.Tensor, "B N C"]:
        r"""Apply FLARE attention to ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, N, C)`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape :math:`(B, N, C)`.
        """
        if self.v2:
            return self._forward_v2(x)
        return self._forward_v1(x)

    def _forward_v1(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> Float[torch.Tensor, "B N C"]:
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

    def _forward_v2(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> Float[torch.Tensor, "B N C"]:
        self._check_input(x)
        k, v = self._project_tokens(x, self.k_proj, self.v_proj)
        k = self.k_norm(k).to(k.dtype)
        q = self._latents(self.q_norm(self.latent_q).to(dtype=k.dtype), x.shape[0])

        y = self._merge_heads(self._gather_scatter(q, k, v))
        return self.out_dropout(self.out_proj(y))


class FLAREPlusPlus(_FLARELayerBase):
    r"""FLARE++ attention with input-conditioned routing queries.

    FLARE++ first summarizes the current input into a set of routing queries
    with one attention pass from learned seeds. Those queries then gather
    values from the input and scatter the gathered information back to the
    input tokens, as in :class:`FLARE`. The cost is linear in the number of
    input tokens for a fixed number of routing queries.

    ``v2`` selects one of two layers:

    - ``v2=False`` (default): the Transolver-based FLARE++ layer. One fused
      projection gives the query-synthesis and routing keys and values, the
      seeds are drawn from :math:`\mathcal{N}(0, 1)`, and the synthesized
      queries are used directly.
    - ``v2=True``:

      1. Dynamic queries: learned seeds :math:`Q_0` attend over the tokens,
         :math:`Q_{dyn} = \mathrm{softmax}(\bar Q_0 \bar K_0^\top s) V_0`, with
         :math:`K_0 = x W_{K_0}` and :math:`V_0 = x W_{V_0}` (shared with
         :math:`K_0` when ``share_k0_v0=True``). :math:`Q_0` is normalized
         (affine), :math:`K_0` and :math:`V_0` are normalized without affine.
      2. Gated anchor: :math:`Q = Q_{fix} + \sigma(g_h) Q_{dyn}` with learned
         fixed queries :math:`Q_{fix}` (normalized without affine when
         ``q_fixed_norm=True``) and one gate logit :math:`g_h` per head.
      3. Gather/scatter as in :class:`FLARE`, with keys :math:`K = x W_K`
         (normalized when ``k_norm=True``) and values :math:`V = x W_V`.

      All K/V projections are ``dim x dim`` linear maps initialized to
      identity plus small noise; the attention scale is
      :math:`s = D^{-1/2}`. Requires ``heads * dim_head == dim``.

    See the `FLARE++ paper <https://arxiv.org/abs/2608.11519>`_.

    Parameters
    ----------
    dim : int
        Number of input and output channels :math:`C`.
    heads : int, optional, default=8
        Number of attention heads :math:`H`.
    dim_head : int | None, optional, default=None
        Channels per head :math:`D`. ``None`` uses ``dim // heads`` with
        ``v2=True`` and 64 with ``v2=False``.
    dropout : float, optional, default=0.0
        Dropout after the output projection.
    n_global_queries : int, optional, default=64
        Number of routing queries :math:`M` per head.
    use_te : bool, optional, default=False
        ``v2=True``: use Transformer Engine linear layers, norms and
        ``DotProductAttention`` (CUDA only). ``v2=False`` does not support
        Transformer Engine.
    attn_scale : float | None, optional, default=None
        ``v2=False`` only. Scale applied to attention scores; ``None`` uses
        ``1 / sqrt(dim_head)``.
    v2 : bool, optional, default=False
        Keyword-only. Build the v2 layer; ``False`` builds the
        Transolver-based FLARE++ layer.
    k_norm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Normalize routing keys :math:`K` per
        head (affine). ``None`` resolves to ``True`` with ``v2=True``.
    share_k0_v0 : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Use the query-synthesis keys as its
        values. ``None`` resolves to ``True`` with ``v2=True``.
    q_fixed_norm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Normalize the fixed queries (no
        affine). ``None`` resolves to ``True`` with ``v2=True``.
    gate_logit_init : float | None, optional, default=None
        Keyword-only, ``v2=True`` only. Initial gate logit for every head.
        ``None`` resolves to ``0.25`` with ``v2=True``.
    use_rmsnorm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Use RMSNorm (``eps=1e-6``) for the
        per-head norms; ``False`` uses LayerNorm. ``None`` resolves to
        ``True`` with ``v2=True``.

    Forward
    -------
    x : torch.Tensor
        Input of shape :math:`(B, N, C)`.

    Outputs
    -------
    torch.Tensor
        Output of shape :math:`(B, N, C)`.

    Raises
    ------
    ValueError
        If an option of the other variant is set to a non-default value, or
        if ``use_te=True`` with ``v2=False``.

    Notes
    -----
    :meth:`no_weight_decay` returns the names of this module's parameters that
    should be optimized without weight decay (with ``v2=True``: seeds, fixed
    queries and gate logits; none with ``v2=False``).

    With ``v2=True`` and ``use_te=False``, token-sharded
    :class:`~physicsnemo.domain_parallel.ShardTensor` inputs are supported: the
    query-synthesis pass attends replicated seeds over the sharded tokens, the
    gated mix stays replicated, and the output keeps the token sharding.
    ``use_te=True`` and ``v2=False`` do not support token-sharded inputs.

    Examples
    --------
    >>> import torch
    >>> attention = FLAREPlusPlus(dim=256, heads=8, dim_head=32)
    >>> attention(torch.randn(2, 100, 256)).shape
    torch.Size([2, 100, 256])
    >>> attention_v2 = FLAREPlusPlus(dim=256, heads=8, v2=True)
    >>> attention_v2(torch.randn(2, 100, 256)).shape
    torch.Size([2, 100, 256])
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int | None = None,
        dropout: float = 0.0,
        n_global_queries: int = 64,
        use_te: bool = False,
        attn_scale: float | None = None,
        *,
        v2: bool = False,
        k_norm: bool | None = None,
        share_k0_v0: bool | None = None,
        q_fixed_norm: bool | None = None,
        gate_logit_init: float | None = None,
        use_rmsnorm: bool | None = None,
    ) -> None:
        super().__init__()
        self.v2 = v2
        if v2:
            _reject_variant_options(FLAREPlusPlus, v2, {"attn_scale": attn_scale})
            self._init_v2(
                dim=dim,
                heads=heads,
                dim_head=dim_head,
                dropout=dropout,
                n_global_queries=n_global_queries,
                use_te=use_te,
                k_norm=k_norm,
                share_k0_v0=share_k0_v0,
                q_fixed_norm=q_fixed_norm,
                gate_logit_init=gate_logit_init,
                use_rmsnorm=use_rmsnorm,
            )
        else:
            _reject_variant_options(
                FLAREPlusPlus,
                v2,
                {
                    "k_norm": k_norm,
                    "share_k0_v0": share_k0_v0,
                    "q_fixed_norm": q_fixed_norm,
                    "gate_logit_init": gate_logit_init,
                    "use_rmsnorm": use_rmsnorm,
                },
            )
            self._init_v1(
                dim=dim,
                heads=heads,
                dim_head=64 if dim_head is None else dim_head,
                dropout=dropout,
                n_global_queries=n_global_queries,
                use_te=use_te,
                attn_scale=attn_scale,
            )

    def _init_v1(
        self,
        *,
        dim: int,
        heads: int,
        dim_head: int,
        dropout: float,
        n_global_queries: int,
        use_te: bool,
        attn_scale: float | None,
    ) -> None:
        r"""Build the Transolver-based FLARE++ layer (``v2=False``)."""
        if use_te:
            raise ValueError(
                "FLAREPlusPlus(v2=False) does not support Transformer Engine; "
                "set use_te=False."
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

    def _init_v2(
        self,
        *,
        dim: int,
        heads: int,
        dim_head: int | None,
        dropout: float,
        n_global_queries: int,
        use_te: bool,
        k_norm: bool | None,
        share_k0_v0: bool | None,
        q_fixed_norm: bool | None,
        gate_logit_init: float | None,
        use_rmsnorm: bool | None,
    ) -> None:
        r"""Build the v2 FLARE++ layer (``v2=True``)."""
        _check_te(use_te, "FLAREPlusPlus")
        dim_head = _check_dims(dim, heads, dim_head)
        if n_global_queries <= 0:
            raise ValueError(
                f"n_global_queries must be positive, got {n_global_queries}"
            )
        k_norm = True if k_norm is None else k_norm
        share_k0_v0 = True if share_k0_v0 is None else share_k0_v0
        q_fixed_norm = True if q_fixed_norm is None else q_fixed_norm
        gate_logit_init = 0.25 if gate_logit_init is None else gate_logit_init
        use_rmsnorm = True if use_rmsnorm is None else use_rmsnorm
        if not math.isfinite(gate_logit_init):
            raise ValueError(f"gate_logit_init must be finite, got {gate_logit_init}")
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.n_global_queries = n_global_queries
        self.share_k0_v0 = bool(share_k0_v0)
        self.gate_logit_init = float(gate_logit_init)
        self.scale = dim_head**-0.5
        self.use_te = use_te

        shape = (heads, n_global_queries, dim_head)
        self.latent_q0 = nn.Parameter(torch.empty(shape))
        self.latent_q_fixed = nn.Parameter(torch.empty(shape))
        self.gate_logit = nn.Parameter(torch.empty(heads))

        def norm(enabled: bool, affine: bool) -> nn.Module:
            return _head_norm(
                dim_head,
                enabled=enabled,
                use_rmsnorm=use_rmsnorm,
                elementwise_affine=affine,
                use_te=use_te,
            )

        self.q0_norm = norm(True, True)
        self.k0_norm = norm(True, False)
        self.k_norm = norm(k_norm, True)
        self.q_fixed_norm = norm(q_fixed_norm, False)

        self.k0_proj = _linear(dim, use_te)
        # Unshared synthesis values need their own projection and norm; when
        # shared, the (already normalized) k0 doubles as v0.
        self.v0_proj = None if self.share_k0_v0 else _linear(dim, use_te)
        self.v0_norm = None if self.share_k0_v0 else norm(True, False)
        self.k_proj = _linear(dim, use_te)
        self.v_proj = _linear(dim, use_te)
        self.out_proj = _linear(dim, use_te)
        self.out_dropout = nn.Dropout(dropout)
        if use_te:
            self.attn_fn = _make_flare_attn_fn(heads, dim_head, self.scale)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Initialize the latent queries and, with ``v2=True``, gates and K/V projections.

        With ``v2=True``, the seeds and fixed queries are drawn from
        :math:`\mathcal{N}(0, 0.02^2)`, every gate logit is set to
        ``gate_logit_init``, and the :math:`K_0`, :math:`V_0` (if unshared),
        :math:`K` and :math:`V` projections are set to identity plus small
        truncated-normal noise (std 0.02) with zero bias. With ``v2=False``,
        the seeds are redrawn from :math:`\mathcal{N}(0, 1)`, as at
        construction. Linear layers keep their own initialization otherwise.
        Model-level initializers call this after their generic weight
        initialization.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if not self.v2:
            nn.init.normal_(self.q_seed)
            return
        _init_latents(self.latent_q0)
        _init_latents(self.latent_q_fixed)
        with torch.no_grad():
            self.gate_logit.fill_(self.gate_logit_init)
        for proj in (self.k0_proj, self.v0_proj, self.k_proj, self.v_proj):
            if proj is not None:
                _init_identity_noise(proj)

    def no_weight_decay(self) -> set[str]:
        r"""Names of this module's parameters to train without weight decay.

        Parameters
        ----------
        None

        Returns
        -------
        set[str]
            Parameter names relative to this module: the latent queries and
            gate logits with ``v2=True``, none with ``v2=False``.
        """
        if not self.v2:
            return set()
        return {"latent_q0", "latent_q_fixed", "gate_logit"}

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
        if self.v2:
            return self._forward_v2(x)
        return self._forward_v1(x)

    def _compute_attention(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> tuple[
        Float[torch.Tensor, "B H N D"],
        Float[torch.Tensor, "B H N D"],
    ]:
        """Return ``v2=False`` head outputs and physical keys for backend reuse."""
        query_k, query_v, physical_k, physical_v = self.in_projection(x).chunk(
            4, dim=-1
        )
        query_k, query_v, physical_k, physical_v = (
            rearrange(tensor, "b n (h d) -> b h n d", h=self.heads, d=self.dim_head)
            for tensor in (query_k, query_v, physical_k, physical_v)
        )

        seeds = self.q_seed.to(dtype=x.dtype).expand(x.shape[0], -1, -1, -1)
        # Two encodes (M queries over N keys/values), then one decode (N
        # queries over M keys/values), as in :func:`_flare_self_attention`.
        queries = _chunked_encode_sdpa(seeds, query_k, query_v, scale=self.scale)
        routed_values = _chunked_encode_sdpa(
            queries, physical_k, physical_v, scale=self.scale
        )
        output = _chunked_decode_sdpa(
            physical_k, queries, routed_values, scale=self.scale
        )
        return output, physical_k

    def _project_output(
        self, output: Float[torch.Tensor, "B H N D"]
    ) -> Float[torch.Tensor, "B N C"]:
        """Merge ``v2=False`` attention heads and apply the output projection."""
        output = rearrange(output, "b h n d -> b n (h d)")
        return self.out_dropout(self.out_linear(output))

    def _forward_v1(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> Float[torch.Tensor, "B N C"]:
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
                    "FLAREPlusPlus(v2=False) does not yet support token-sharded "
                    "inputs; use replicated inputs with data parallelism, or "
                    "v2=True."
                )

        output, _ = self._compute_attention(x)
        return self._project_output(output)

    def _forward_v2(
        self, x: Float[torch.Tensor, "B N C"]
    ) -> Float[torch.Tensor, "B N C"]:
        self._check_input(x)
        batch = x.shape[0]

        if self.v0_proj is None:
            k0, k, v = self._project_tokens(x, self.k0_proj, self.k_proj, self.v_proj)
            k0 = self.k0_norm(k0).to(k0.dtype)
            v0 = k0
        else:
            k0, v0, k, v = self._project_tokens(
                x, self.k0_proj, self.v0_proj, self.k_proj, self.v_proj
            )
            k0 = self.k0_norm(k0).to(k0.dtype)
            v0 = self.v0_norm(v0).to(v0.dtype)
        k = self.k_norm(k).to(k.dtype)

        # Query synthesis: normalized seeds attend over the tokens.
        q0 = self._latents(self.q0_norm(self.latent_q0).to(dtype=k0.dtype), batch)
        q_dynamic = self._encode(q0, k0, v0)

        # Anchored mix in fp32: fixed queries plus the gated dynamic queries.
        q_fixed = self._latents(self.q_fixed_norm(self.latent_q_fixed).float(), 1)
        gate = self._per_head(torch.sigmoid(self.gate_logit.float()))
        q = (q_fixed + gate * q_dynamic.float()).to(dtype=k.dtype)

        y = self._merge_heads(self._gather_scatter(q, k, v))
        return self.out_dropout(self.out_proj(y))
