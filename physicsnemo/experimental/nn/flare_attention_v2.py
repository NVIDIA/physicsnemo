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

"""FLAREv2 and FLAREPlusPlusv2 (FLARE++) attention layers.

:class:`FLAREv2` and :class:`FLAREPlusPlusv2` are token mixers with cost linear
in the number of tokens. Their attention passes run on the FLARE kernels of
:mod:`physicsnemo.nn.module.flare_attention`: ``F.scaled_dot_product_attention``
on ``(B, H, S, D)`` tensors, which also dispatches to
:class:`~physicsnemo.domain_parallel.ShardTensor` for token-sharded inputs, or a
Transformer Engine ``DotProductAttention`` module on ``(B, S, H, D)`` tensors
when ``use_te=True``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from einops import rearrange
from jaxtyping import Float

from physicsnemo.core.version_check import OptionalImport
from physicsnemo.nn.module.flare_attention import (
    _flare_attention,
    _flare_attention_te,
    _flare_gather_scatter,
    _flare_gather_scatter_te,
    _make_flare_attn_fn,
)
from physicsnemo.nn.module.physics_attention import _project_input

te = OptionalImport("transformer_engine.pytorch")


# ---------------------------------------------------------------------------
# FLAREv2 / FLARE++ mixers
# ---------------------------------------------------------------------------


def _check_dims(dim: int, heads: int, dim_head: int | None) -> int:
    """Validate the mixer sizes and return the per-head width."""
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
            "FLAREv2 / FLARE++ mixers project dim -> dim, so heads * dim_head "
            "must equal dim; "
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


class _FLAREMixerBase(nn.Module):
    r"""Backend plumbing shared by :class:`FLAREv2` and :class:`FLAREPlusPlusv2`.

    Activations are kept in ``(B, H, S, D)`` layout for the SDPA kernels and
    in ``(B, S, H, D)`` layout (``bshd``) for the Transformer Engine kernels.
    """

    heads: int
    dim_head: int
    scale: float
    use_te: bool

    def _tokens(self, x: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        r"""Project ``(B, N, C)`` tokens and split heads into the backend layout."""
        x = _project_input(x, proj, self.heads, self.dim_head, "B N (H D) -> B N H D")
        return x if self.use_te else x.permute(0, 2, 1, 3)

    def _latents(self, q: torch.Tensor, batch: int) -> torch.Tensor:
        r"""Broadcast ``(H, M, D)`` latent queries over the batch in the backend layout."""
        if self.use_te:
            q = rearrange(q, "h m d -> m h d")
        return q.unsqueeze(0).expand(batch, -1, -1, -1)

    def _per_head(self, t: torch.Tensor) -> torch.Tensor:
        r"""View a per-head vector ``(H,)`` so it broadcasts over the backend layout."""
        return t.view(1, 1, -1, 1) if self.use_te else t.view(1, -1, 1, 1)

    def _attend(self, q, k, v) -> torch.Tensor:
        if self.use_te:
            return _flare_attention_te(q, k, v, self.attn_fn, self.heads)
        return _flare_attention(q, k, v, self.scale)

    def _gather_scatter(self, q, k, v) -> torch.Tensor:
        if self.use_te:
            return _flare_gather_scatter_te(q, k, v, self.attn_fn, self.heads)
        return _flare_gather_scatter(q, k, v, self.scale)

    def _merge_heads(self, y: torch.Tensor) -> torch.Tensor:
        if not self.use_te:
            y = y.permute(0, 2, 1, 3)  # (B, H, N, D) -> (B, N, H, D)
        return rearrange(y, "b n h d -> b n (h d)")


class FLAREv2(_FLAREMixerBase):
    r"""FLAREv2: Fast Low-rank Attention Routing Engine attention layer.

    Learned latent queries gather information from all tokens and scatter it
    back, so the cost is linear in the number of tokens:

    .. math::

        Z = \mathrm{softmax}(Q K^\top s) V, \qquad
        Y = \mathrm{softmax}(K Q^\top s) Z,

    with per-head latent queries :math:`Q \in \mathbb{R}^{H \times M \times D}`,
    keys/values :math:`K = x W_K`, :math:`V = x W_V` and scale
    :math:`s = D^{-1/2}`. :math:`W_K`, :math:`W_V` are ``dim x dim`` linear
    maps initialized to identity plus small noise. With ``qk_norm=True`` the
    queries and keys are normalized per head before attention.

    See the `FLARE paper <https://arxiv.org/abs/2508.12594>`_.

    Parameters
    ----------
    dim : int
        Number of input and output channels :math:`C`.
    heads : int, optional, default=8
        Number of attention heads :math:`H`.
    dim_head : int | None, optional, default=None
        Channels per head :math:`D`. Must satisfy ``heads * dim_head == dim``.
        ``None`` uses ``dim // heads``.
    dropout : float, optional, default=0.0
        Dropout after the output projection.
    n_global_queries : int, optional, default=64
        Number of latent queries :math:`M` per head.
    qk_norm : bool, optional, default=True
        Normalize latent queries and keys per head (affine). Enabled by
        default: on DrivAerML, FLAREv2 with QK-norm beat the original FLARE in
        all 4 tested settings, and FLAREv2 without it was worse in 3 of 4.
    use_rmsnorm : bool, optional, default=True
        Use RMSNorm (``eps=1e-6``) for the per-head norms; ``False`` uses
        LayerNorm.
    use_te : bool, optional, default=False
        Use Transformer Engine linear layers, norms and ``DotProductAttention``
        (CUDA only).

    Forward
    -------
    x : torch.Tensor
        Input of shape :math:`(B, N, C)`.

    Outputs
    -------
    torch.Tensor
        Output of shape :math:`(B, N, C)`.

    Notes
    -----
    :meth:`no_weight_decay` returns the names of this module's parameters that
    should be optimized without weight decay (the latent queries). Training
    code should use it to build optimizer parameter groups.

    With ``use_te=False``, token-sharded
    :class:`~physicsnemo.domain_parallel.ShardTensor` inputs are supported and
    the output keeps the token sharding. ``use_te=True`` does not support
    token-sharded inputs.

    Examples
    --------
    >>> import torch
    >>> flare = FLAREv2(dim=256, heads=8)
    >>> flare(torch.randn(2, 100, 256)).shape
    torch.Size([2, 100, 256])
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int | None = None,
        dropout: float = 0.0,
        n_global_queries: int = 64,
        qk_norm: bool = True,
        use_rmsnorm: bool = True,
        use_te: bool = False,
    ) -> None:
        super().__init__()
        _check_te(use_te, "FLAREv2")
        dim_head = _check_dims(dim, heads, dim_head)
        if n_global_queries <= 0:
            raise ValueError(
                f"n_global_queries must be positive, got {n_global_queries}"
            )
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
        r"""Initialize the latent queries and the K/V projections.

        Latent queries are drawn from :math:`\mathcal{N}(0, 0.02^2)`; the K/V
        projections are set to identity plus small truncated-normal noise
        (std 0.02) with zero bias. The output projection and norms are left
        unchanged. Model-level initializers call this after their generic
        weight initialization.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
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
            Parameter names relative to this module (the latent queries).
        """
        return {"latent_q"}

    def forward(self, x: Float[torch.Tensor, "B N C"]) -> Float[torch.Tensor, "B N C"]:
        r"""Apply FLAREv2 attention to ``x`` of shape :math:`(B, N, C)`."""
        if x.ndim != 3:
            raise ValueError(
                f"Expected a 3D input tensor (B, N, C), got shape {tuple(x.shape)}"
            )
        # Token-sharded inputs are supported through the SDPA kernels'
        # ShardTensor dispatch; Transformer Engine attention is not
        # ShardTensor aware and would attend over the local shard only.
        if self.use_te and hasattr(x, "redistribute"):
            raise NotImplementedError(
                "FLAREv2(use_te=True) does not support token-sharded inputs; "
                "use use_te=False for domain parallelism."
            )
        k = self.k_norm(self._tokens(x, self.k_proj))
        v = self._tokens(x, self.v_proj)
        q = self._latents(self.q_norm(self.latent_q).to(dtype=k.dtype), x.shape[0])

        y = self._merge_heads(self._gather_scatter(q, k, v))
        return self.out_dropout(self.out_proj(y))


class FLAREPlusPlusv2(_FLAREMixerBase):
    r"""FLAREPlusPlusv2: FLARE++ attention with input-conditioned routing queries.

    FLARE++ builds its routing queries from the input, then routes like
    :class:`FLAREv2`:

    1. Dynamic queries: learned seeds :math:`Q_0` attend over the tokens,
       :math:`Q_{dyn} = \mathrm{softmax}(\bar Q_0 \bar K_0^\top s) V_0`, with
       :math:`K_0 = x W_{K_0}` and :math:`V_0 = x W_{V_0}` (shared with
       :math:`K_0` when ``share_k0_v0=True``). :math:`Q_0` is normalized
       (affine), :math:`K_0` and :math:`V_0` are normalized without affine.
    2. Gated anchor: :math:`Q = Q_{fix} + \sigma(g_h) Q_{dyn}` with learned
       fixed queries :math:`Q_{fix}` (normalized without affine when
       ``q_fixed_norm=True``) and one gate logit :math:`g_h` per head.
    3. Gather/scatter as in FLAREv2, with keys :math:`K = x W_K` (normalized when
       ``k_norm=True``) and values :math:`V = x W_V`.

    All K/V projections are ``dim x dim`` linear maps initialized to identity
    plus small noise; the attention scale is :math:`s = D^{-1/2}`.

    See the `FLARE++ paper <https://arxiv.org/abs/2608.11519>`_.

    Parameters
    ----------
    dim : int
        Number of input and output channels :math:`C`.
    heads : int, optional, default=8
        Number of attention heads :math:`H`.
    dim_head : int | None, optional, default=None
        Channels per head :math:`D`. Must satisfy ``heads * dim_head == dim``.
        ``None`` uses ``dim // heads``.
    dropout : float, optional, default=0.0
        Dropout after the output projection.
    n_global_queries : int, optional, default=64
        Number of routing queries :math:`M` per head.
    k_norm : bool, optional, default=True
        Normalize routing keys :math:`K` per head (affine).
    share_k0_v0 : bool, optional, default=True
        Use the query-synthesis keys as its values.
    q_fixed_norm : bool, optional, default=True
        Normalize the fixed queries (no affine).
    gate_logit_init : float, optional, default=0.25
        Initial gate logit for every head.
    use_rmsnorm : bool, optional, default=True
        Use RMSNorm (``eps=1e-6``) for the per-head norms; ``False`` uses
        LayerNorm.
    use_te : bool, optional, default=False
        Use Transformer Engine linear layers, norms and ``DotProductAttention``
        (CUDA only).

    Forward
    -------
    x : torch.Tensor
        Input of shape :math:`(B, N, C)`.

    Outputs
    -------
    torch.Tensor
        Output of shape :math:`(B, N, C)`.

    Notes
    -----
    :meth:`no_weight_decay` returns the names of this module's parameters that
    should be optimized without weight decay (seeds, fixed queries and gate
    logits).

    With ``use_te=False``, token-sharded
    :class:`~physicsnemo.domain_parallel.ShardTensor` inputs are supported: the
    query-synthesis pass attends replicated seeds over the sharded tokens, the
    gated mix stays replicated, and the output keeps the token sharding.
    ``use_te=True`` does not support token-sharded inputs.

    Examples
    --------
    >>> import torch
    >>> attention = FLAREPlusPlusv2(dim=256, heads=8)
    >>> attention(torch.randn(2, 100, 256)).shape
    torch.Size([2, 100, 256])
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int | None = None,
        dropout: float = 0.0,
        n_global_queries: int = 64,
        k_norm: bool = True,
        share_k0_v0: bool = True,
        q_fixed_norm: bool = True,
        gate_logit_init: float = 0.25,
        use_rmsnorm: bool = True,
        use_te: bool = False,
    ) -> None:
        super().__init__()
        _check_te(use_te, "FLAREPlusPlusv2")
        dim_head = _check_dims(dim, heads, dim_head)
        if n_global_queries <= 0:
            raise ValueError(
                f"n_global_queries must be positive, got {n_global_queries}"
            )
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
        r"""Initialize the latent queries, gate logits and K/V projections.

        The seeds and fixed queries are drawn from :math:`\mathcal{N}(0,
        0.02^2)`, every gate logit is set to ``gate_logit_init``, and the
        :math:`K_0`, :math:`V_0` (if unshared), :math:`K` and :math:`V`
        projections are set to identity plus small truncated-normal noise
        (std 0.02) with zero bias. The output projection and norms are left
        unchanged. Model-level initializers call this after their generic
        weight initialization.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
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
            Parameter names relative to this module (the latent queries and
            gate logits).
        """
        return {"latent_q0", "latent_q_fixed", "gate_logit"}

    def forward(self, x: Float[torch.Tensor, "B N C"]) -> Float[torch.Tensor, "B N C"]:
        r"""Apply FLARE++ attention to ``x`` of shape :math:`(B, N, C)`."""
        if x.ndim != 3:
            raise ValueError(
                f"Expected a 3D input tensor (B, N, C), got shape {tuple(x.shape)}"
            )
        # Token-sharded inputs are supported through the SDPA kernels'
        # ShardTensor dispatch; Transformer Engine attention is not
        # ShardTensor aware and would attend over the local shard only.
        if self.use_te and hasattr(x, "redistribute"):
            raise NotImplementedError(
                "FLAREPlusPlusv2(use_te=True) does not support token-sharded "
                "inputs; use use_te=False for domain parallelism."
            )
        batch = x.shape[0]

        k0 = self.k0_norm(self._tokens(x, self.k0_proj))
        if self.v0_proj is None:
            v0 = k0
        else:
            v0 = self.v0_norm(self._tokens(x, self.v0_proj))
        k = self.k_norm(self._tokens(x, self.k_proj))
        v = self._tokens(x, self.v_proj)

        # Query synthesis: normalized seeds attend over the tokens.
        q0 = self._latents(self.q0_norm(self.latent_q0).to(dtype=k0.dtype), batch)
        q_dynamic = self._attend(q0, k0, v0)

        # Anchored mix in fp32: fixed queries plus the gated dynamic queries.
        q_fixed = self._latents(self.q_fixed_norm(self.latent_q_fixed).float(), 1)
        gate = self._per_head(torch.sigmoid(self.gate_logit.float()))
        q = (q_fixed + gate * q_dynamic.float()).to(dtype=k.dtype)

        y = self._merge_heads(self._gather_scatter(q, k, v))
        return self.out_dropout(self.out_proj(y))
