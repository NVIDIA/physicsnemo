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

r"""FLARE and FLARE++ models.

``v2`` (keyword-only, default ``False``) selects the architecture:

- ``v2=False``: the Transolver-based models, a Transolver whose
  physics-attention blocks are replaced with ``v2=False`` FLARE or FLARE++
  attention blocks.
- ``v2=True``: a standalone pre-norm transformer whose token mixers are the
  v2 :class:`~physicsnemo.nn.FLARE` or :class:`~physicsnemo.nn.FLAREPlusPlus`
  attention layers:

  .. code-block:: text

      x = Mlp(cat(embedding, fx))                       # C_in -> 2C -> C
      for each block:
          x = x + Mixer(Norm(x))                        # FLARE / FLARE++
          x = x + Mlp(Norm(x))                          # C -> mlp_ratio * C -> C
      y = Linear(Norm(x))                               # C -> C_out

  With ``use_te=True`` the linear layers, norms and attention run on
  Transformer Engine, mirroring
  :class:`~physicsnemo.models.transolver.Transolver`'s TE blocks:
  ``Norm + Mlp`` is one ``te.LayerNormMLP`` and the head is one
  ``te.LayerNormLinear``.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import torch
import torch.nn as nn
from jaxtyping import Float

from physicsnemo.core.module import Module
from physicsnemo.core.version_check import OptionalImport
from physicsnemo.models.transolver import Transolver as CoreTransolver
from physicsnemo.models.transolver.transolver import MetaData, _TransolverMlp
from physicsnemo.models.utils.activation_checkpointing import (
    resolve_checkpointing_ratio,
)
from physicsnemo.nn import FLARE as FLAREAttention
from physicsnemo.nn import FLAREPlusPlus as FLAREPlusPlusAttention
from physicsnemo.nn import Mlp
from physicsnemo.nn.module.flare_attention import _reject_variant_options

te = OptionalImport("transformer_engine.pytorch")

# Transformer Engine LayerNormMLP activation names (v2 backbone); TE's "gelu"
# is the tanh approximation (as in TransolverBlock, whose TE MLP always uses
# it).
_TE_ACTIVATIONS = {"gelu_tanh": "gelu", "gelu": "gelu", "relu": "relu", "silu": "silu"}

_CHECKPOINT_UPGRADE_WARNING = (
    "Loading a FLARE / FLAREPlusPlus checkpoint saved before the v2 option "
    "existed: building the model with v2=False, the architecture it was "
    "trained with."
)


class _FLAREBlock(nn.Module):
    r"""Transformer block with FLARE attention instead of physics attention.

    Mirrors TransolverBlock structure but uses FLARE for the attention layer.
    """

    def __init__(
        self,
        num_heads: int,
        hidden_dim: int,
        dropout: float,
        act: str = "gelu",
        mlp_ratio: int = 4,
        last_layer: bool = False,
        out_dim: int = 1,
        n_global_queries: int = 32,
        use_te: bool = False,
        attention_type: Literal["FLARE", "FLARE++"] = "FLARE",
        attn_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.last_layer = last_layer
        dim_head = hidden_dim // num_heads

        self.ln_1 = te.LayerNorm(hidden_dim) if use_te else nn.LayerNorm(hidden_dim)
        match attention_type:
            case "FLARE":
                self.Attn = FLAREAttention(
                    dim=hidden_dim,
                    heads=num_heads,
                    dim_head=dim_head,
                    dropout=dropout,
                    n_global_queries=n_global_queries,
                    use_te=use_te,
                    v2=False,
                )
            case "FLARE++":
                self.Attn = FLAREPlusPlusAttention(
                    dim=hidden_dim,
                    heads=num_heads,
                    dim_head=dim_head,
                    dropout=dropout,
                    n_global_queries=n_global_queries,
                    use_te=use_te,
                    attn_scale=attn_scale,
                    v2=False,
                )
            case _:
                raise ValueError(
                    f"Invalid attention type: {attention_type!r}. "
                    "Expected 'FLARE' or 'FLARE++'."
                )
        if use_te:
            self.ln_mlp1 = te.LayerNormMLP(
                hidden_size=hidden_dim,
                ffn_hidden_size=hidden_dim * mlp_ratio,
            )
        else:
            self.ln_mlp1 = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                _TransolverMlp(
                    in_features=hidden_dim,
                    hidden_features=hidden_dim * mlp_ratio,
                    out_features=hidden_dim,
                    act_layer=act,
                    use_te=False,
                ),
            )
        if last_layer:
            if use_te:
                self.ln_mlp2 = te.LayerNormLinear(
                    in_features=hidden_dim, out_features=out_dim
                )
            else:
                self.ln_mlp2 = nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, out_dim),
                )

    def forward(
        self, fx: Float[torch.Tensor, "B N C"]
    ) -> Float[torch.Tensor, "B N C_out"]:
        fx = self.Attn(self.ln_1(fx)) + fx
        fx = self.ln_mlp1(fx) + fx
        if self.last_layer:
            return self.ln_mlp2(fx)
        return fx


def _norm(dim: int, use_rmsnorm: bool, use_te: bool = False) -> nn.Module:
    if use_te:
        return te.RMSNorm(dim, eps=1e-6) if use_rmsnorm else te.LayerNorm(dim)
    return nn.RMSNorm(dim, eps=1e-6) if use_rmsnorm else nn.LayerNorm(dim)


def _te_norm_kwargs(use_rmsnorm: bool) -> dict:
    r"""``normalization`` / ``eps`` for Transformer Engine fused norm modules."""
    if use_rmsnorm:
        return {"normalization": "RMSNorm", "eps": 1e-6}
    return {"normalization": "LayerNorm", "eps": 1e-5}


def _te_activation(act: str) -> str:
    if act not in _TE_ACTIVATIONS:
        raise ValueError(
            f"act={act!r} is not supported with use_te=True; choose one of "
            f"{sorted(_TE_ACTIVATIONS)}"
        )
    return _TE_ACTIVATIONS[act]


class _PreNormFLAREBlock(nn.Module):
    r"""``v2=True`` block: ``x + mixer(norm1(x))``, then ``x + mlp(norm2(x))``.

    With ``use_te=True`` the MLP branch is one fused ``te.LayerNormMLP``
    (``ln_mlp``) instead of ``norm2`` + ``mlp``.
    """

    def __init__(
        self,
        mixer: nn.Module,
        hidden_dim: int,
        mlp_ratio: int,
        act: str,
        use_rmsnorm: bool,
        use_te: bool = False,
    ) -> None:
        super().__init__()
        self.use_te = use_te
        self.norm1 = _norm(hidden_dim, use_rmsnorm, use_te)
        self.mixer = mixer
        if use_te:
            self.ln_mlp = te.LayerNormMLP(
                hidden_size=hidden_dim,
                ffn_hidden_size=hidden_dim * mlp_ratio,
                activation=_te_activation(act),
                **_te_norm_kwargs(use_rmsnorm),
            )
        else:
            self.norm2 = _norm(hidden_dim, use_rmsnorm)
            self.mlp = Mlp(
                in_features=hidden_dim,
                hidden_features=hidden_dim * mlp_ratio,
                out_features=hidden_dim,
                act_layer=act,
            )

    def forward(self, x: Float[torch.Tensor, "B N C"]) -> Float[torch.Tensor, "B N C"]:
        r"""Apply the mixer and MLP residual branches."""
        x = x + self.mixer(self.norm1(x))
        if self.use_te:
            return x + self.ln_mlp(x)
        return x + self.mlp(self.norm2(x))


class FLARE(CoreTransolver):
    r"""FLARE model: a transformer with FLARE attention token mixers.

    ``v2`` selects the architecture:

    - ``v2=False`` (default): the Transolver-based FLARE model, a Transolver
      whose physics attention blocks are replaced with ``v2=False`` FLARE
      attention blocks. It supports structured inputs, unified position
      embeddings and time inputs. Checkpoints saved before the ``v2`` option
      existed load with ``v2=False``.
    - ``v2=True``: a standalone pre-norm transformer. Each block applies v2
      :class:`~physicsnemo.nn.FLARE` attention and an MLP, both as pre-norm
      residual branches. The input projection is a two-layer MLP (width
      :math:`2C`) and the output head is a norm plus a linear layer. Inputs
      are flattened to :math:`(B, N, C)`.

    .. deprecated:: 2.4.0
        ``v2=False`` (the Transolver-based architecture) is deprecated and will
        be removed in a future release. Pass ``v2=True`` instead.

    See the `FLARE paper <https://arxiv.org/abs/2508.12594>`_.

    Parameters
    ----------
    functional_dim : int
        Number of functional input channels :math:`C_{fx}`, not including
        embeddings.
    out_dim : int
        Number of output channels :math:`C_{out}`.
    embedding_dim : int | None, optional, default=None
        Number of embedding channels :math:`C_{emb}` (e.g. coordinates),
        concatenated in front of ``fx``. With ``v2=True``, ``None`` means no
        embedding input. With ``v2=False`` it is required unless
        ``unified_pos=True``.
    n_layers : int, optional, default=4
        Number of blocks.
    n_hidden : int | None, optional, default=None
        Hidden width :math:`C`. ``None`` uses 128 with ``v2=True`` and 256
        with ``v2=False``.
    dropout : float, optional, default=0.0
        Dropout rate.
    n_head : int, optional, default=8
        Number of attention heads; with ``v2=True``, ``n_hidden`` must be
        divisible by it.
    act : str | None, optional, default=None
        Activation of the input projection and block MLPs (any
        :func:`~physicsnemo.nn.get_activation` name). ``None`` uses
        ``"gelu_tanh"`` (tanh-approximate GELU) with ``v2=True`` and
        ``"gelu"`` with ``v2=False``.
    mlp_ratio : int, optional, default=4
        Block MLP hidden width is ``mlp_ratio * n_hidden``.
    slice_num : int | None, optional, default=None
        Number of latent (global) queries per head. ``None`` uses 128 with
        ``v2=True`` and 32 with ``v2=False``.
    unified_pos : bool, optional, default=False
        ``v2=False`` only. Use unified positional embeddings.
    ref : int, optional, default=8
        ``v2=False`` only. Reference grid size for unified positions.
    structured_shape : None | tuple[int, ...], optional, default=None
        ``v2=False`` only. Shape of structured data; ``None`` for
        unstructured data.
    time_input : bool, optional, default=False
        ``v2=False`` only. Include time embeddings.
    use_te : bool, optional, default=False
        Use Transformer Engine layers and attention (CUDA only). With
        ``v2=True``, ``act`` must be one of ``"gelu_tanh"``, ``"gelu"``
        (both tanh-approximate GELU in Transformer Engine), ``"relu"`` or
        ``"silu"``.
    activation_checkpointing : bool, optional, default=False
        Checkpoint blocks during training.
    checkpointing_ratio : float, optional, default=1.0
        Fraction of blocks to checkpoint, spread evenly across the stack, when
        ``activation_checkpointing=True``.
    v2 : bool, optional, default=False
        Keyword-only. Build the v2 architecture; ``False`` builds the
        Transolver-based architecture (deprecated).
    use_rmsnorm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Use RMSNorm (``eps=1e-6``) for every
        norm (block, output and the mixers' per-head norms); ``False`` uses
        LayerNorm. ``None`` resolves to ``True`` with ``v2=True``.
    qk_norm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Normalize latent queries and keys per
        head in each mixer (see :class:`~physicsnemo.nn.FLARE`). ``None``
        resolves to ``True`` with ``v2=True``.

    Forward
    -------
    fx : torch.Tensor
        Functional input of shape :math:`(B, N, C_{fx})`. With ``v2=False``
        and ``structured_shape`` set, also :math:`(B, H_s, W_s, C_{fx})`.
    embedding : torch.Tensor | None, optional
        Embedding of shape :math:`(B, N, C_{emb})`. With ``v2=True`` it is
        required iff ``embedding_dim`` is set.
    time : torch.Tensor | None, optional
        ``v2=False`` only. Time tensor of shape :math:`(B,)`.

    Outputs
    -------
    torch.Tensor
        Output of shape :math:`(B, N, C_{out})` (with ``v2=False``, the
        spatial layout of ``fx``).

    Raises
    ------
    ValueError
        If an option of the other variant is set to a non-default value.

    Notes
    -----
    :meth:`no_weight_decay` returns the fully qualified names of the
    parameters to train without weight decay (with ``v2=True``, the latent
    queries; none with ``v2=False``).

    With ``v2=True`` and ``use_te=False``, token-sharded
    :class:`~physicsnemo.domain_parallel.ShardTensor` inputs are supported
    and the output keeps the token sharding.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.models.flare import FLARE
    >>> model = FLARE(functional_dim=3, embedding_dim=3, out_dim=4, n_hidden=64)
    >>> fx, emb = torch.randn(2, 100, 3), torch.randn(2, 100, 3)
    >>> model(fx, embedding=emb).shape
    torch.Size([2, 100, 4])
    >>> v2_model = FLARE(functional_dim=3, embedding_dim=3, out_dim=4, n_hidden=64, v2=True)
    >>> v2_model(fx, embedding=emb).shape
    torch.Size([2, 100, 4])

    See Also
    --------
    :class:`~physicsnemo.models.transolver.Transolver` : Core Transolver model.
    :class:`~physicsnemo.nn.module.flare_attention.FLARE` : FLARE attention layer.
    """

    # 0.2.0 added ``v2``; 0.1.0 checkpoints are the Transolver-based architecture.
    __model_checkpoint_version__ = "0.2.0"
    __supported_model_checkpoint_version__ = {"0.1.0": _CHECKPOINT_UPGRADE_WARNING}

    _attention_type: Literal["FLARE", "FLARE++"] = "FLARE"

    # Instances pickled before the ``v2`` option existed are Transolver-based
    # (``v2=False``) models; ``_init_v1`` / ``_init_v2`` set the instance attribute.
    v2: bool = False

    @classmethod
    def _backward_compat_arg_mapper(
        cls, version: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        r"""Build checkpoints saved before the ``v2`` option with ``v2=False``.

        Parameters
        ----------
        version : str
            Version of the checkpoint being loaded.
        args : dict[str, Any]
            Constructor arguments stored in the checkpoint.

        Returns
        -------
        dict[str, Any]
            Constructor arguments for the current version.
        """
        args = super()._backward_compat_arg_mapper(version, args)
        if version == "0.1.0":
            args = {**args, "v2": False}
        return args

    def __init__(
        self,
        functional_dim: int,
        out_dim: int,
        embedding_dim: int | None = None,
        n_layers: int = 4,
        n_hidden: int | None = None,
        dropout: float = 0.0,
        n_head: int = 8,
        act: str | None = None,
        mlp_ratio: int = 4,
        slice_num: int | None = None,
        unified_pos: bool = False,
        ref: int = 8,
        structured_shape: None | tuple[int, ...] = None,
        time_input: bool = False,
        use_te: bool = False,
        activation_checkpointing: bool = False,
        checkpointing_ratio: float = 1.0,
        *,
        v2: bool = False,
        use_rmsnorm: bool | None = None,
        qk_norm: bool | None = None,
    ) -> None:
        common = dict(
            functional_dim=functional_dim,
            out_dim=out_dim,
            embedding_dim=embedding_dim,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout=dropout,
            n_head=n_head,
            act=act,
            mlp_ratio=mlp_ratio,
            slice_num=slice_num,
            use_te=use_te,
            activation_checkpointing=activation_checkpointing,
            checkpointing_ratio=checkpointing_ratio,
        )
        v1_options = dict(
            unified_pos=unified_pos,
            ref=ref,
            structured_shape=structured_shape,
            time_input=time_input,
        )
        if v2:
            _reject_variant_options(FLARE, v2, v1_options)
            self._init_v2(
                **common, use_rmsnorm=use_rmsnorm, mixer_kwargs={"qk_norm": qk_norm}
            )
        else:
            _reject_variant_options(
                FLARE, v2, {"use_rmsnorm": use_rmsnorm, "qk_norm": qk_norm}
            )
            warnings.warn(
                f"{type(self).__name__}(v2=False) is deprecated and will be "
                "removed in a future release; pass v2=True for the pre-norm "
                "architecture.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._init_v1(**common, **v1_options, attn_scale=None)

    def _init_v1(
        self,
        *,
        functional_dim: int,
        out_dim: int,
        embedding_dim: int | None,
        n_layers: int,
        n_hidden: int | None,
        dropout: float,
        n_head: int,
        act: str | None,
        mlp_ratio: int,
        slice_num: int | None,
        unified_pos: bool,
        ref: int,
        structured_shape: None | tuple[int, ...],
        time_input: bool,
        use_te: bool,
        activation_checkpointing: bool,
        checkpointing_ratio: float,
        attn_scale: float | None,
    ) -> None:
        r"""Build the Transolver-based architecture (``v2=False``)."""
        n_hidden = 256 if n_hidden is None else n_hidden
        slice_num = 32 if slice_num is None else slice_num
        act = "gelu" if act is None else act
        CoreTransolver.__init__(
            self,
            functional_dim=functional_dim,
            out_dim=out_dim,
            embedding_dim=embedding_dim,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout=dropout,
            n_head=n_head,
            act=act,
            mlp_ratio=mlp_ratio,
            slice_num=slice_num,
            unified_pos=unified_pos,
            ref=ref,
            structured_shape=structured_shape,
            use_te=use_te,
            time_input=time_input,
            plus=False,
            activation_checkpointing=activation_checkpointing,
            checkpointing_ratio=checkpointing_ratio,
        )
        self.v2 = False

        # Replace physics attention blocks with FLARE blocks
        self.blocks = nn.ModuleList(
            [
                _FLAREBlock(
                    num_heads=n_head,
                    hidden_dim=n_hidden,
                    dropout=dropout,
                    act=act,
                    mlp_ratio=mlp_ratio,
                    last_layer=(i == n_layers - 1),
                    out_dim=out_dim,
                    n_global_queries=slice_num,
                    use_te=use_te,
                    attention_type=self._attention_type,
                    attn_scale=attn_scale,
                )
                for i in range(n_layers)
            ]
        )
        self.initialize_weights()

    def _init_v2(
        self,
        *,
        functional_dim: int,
        out_dim: int,
        embedding_dim: int | None,
        n_layers: int,
        n_hidden: int | None,
        dropout: float,
        n_head: int,
        act: str | None,
        mlp_ratio: int,
        slice_num: int | None,
        use_te: bool,
        activation_checkpointing: bool,
        checkpointing_ratio: float,
        use_rmsnorm: bool | None,
        mixer_kwargs: dict[str, Any],
    ) -> None:
        r"""Build the v2 pre-norm backbone (``v2=True``).

        Builds the modules on ``self`` directly (no Transolver modules), so the
        ``state_dict`` holds only ``preprocess``, ``blocks`` and ``head``.
        """
        Module.__init__(self, meta=MetaData())
        self.v2 = True
        n_hidden = 128 if n_hidden is None else n_hidden
        slice_num = 128 if slice_num is None else slice_num
        act = "gelu_tanh" if act is None else act
        use_rmsnorm = True if use_rmsnorm is None else use_rmsnorm
        if use_te and not te.available:
            raise ImportError(
                f"{type(self).__name__}(use_te=True) requires Transformer Engine. "
                "Install it with `pip install transformer-engine`, or set use_te=False."
            )
        if use_te:
            _te_activation(act)
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")
        if n_hidden % n_head != 0:
            raise ValueError(
                f"n_hidden must be divisible by n_head, got n_hidden={n_hidden}, "
                f"n_head={n_head}"
            )
        self.functional_dim = functional_dim
        self.embedding_dim = embedding_dim
        self.out_dim = out_dim
        self.n_hidden = n_hidden
        self.use_te = use_te
        # Transolver options the v2 backbone does not support.
        self.unified_pos = False
        self.structured_shape = None
        self.time_input = False
        self._activation_checkpointing_ratio = resolve_checkpointing_ratio(
            activation_checkpointing, checkpointing_ratio
        )

        mixer_cls = (
            FLAREAttention
            if self._attention_type == "FLARE"
            else FLAREPlusPlusAttention
        )
        in_dim = functional_dim + (embedding_dim or 0)
        self.preprocess = Mlp(
            in_features=in_dim,
            hidden_features=2 * n_hidden,
            out_features=n_hidden,
            act_layer=act,
            use_te=use_te,
        )
        self.blocks = nn.ModuleList(
            [
                _PreNormFLAREBlock(
                    mixer_cls(
                        dim=n_hidden,
                        heads=n_head,
                        dropout=dropout,
                        n_global_queries=slice_num,
                        use_rmsnorm=use_rmsnorm,
                        use_te=use_te,
                        v2=True,
                        **mixer_kwargs,
                    ),
                    hidden_dim=n_hidden,
                    mlp_ratio=mlp_ratio,
                    act=act,
                    use_rmsnorm=use_rmsnorm,
                    use_te=use_te,
                )
                for _ in range(n_layers)
            ]
        )
        if use_te:
            self.head = te.LayerNormLinear(
                in_features=n_hidden,
                out_features=out_dim,
                **_te_norm_kwargs(use_rmsnorm),
            )
        else:
            self.head = nn.Sequential(
                _norm(n_hidden, use_rmsnorm), nn.Linear(n_hidden, out_dim)
            )
        self.initialize_weights()

    def initialize_weights(self) -> None:
        r"""Initialize the model weights.

        ``v2=False``: Transolver's initialization. ``v2=True``:
        truncated-normal (std 0.02) linear weights, zero biases and unit
        norms, after which each block's mixer re-initializes its own
        parameters (latent queries, gate logits and identity-plus-noise K/V
        projections) with its ``reset_parameters()``.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if not self.v2:
            super().initialize_weights()
            return
        self.apply(self._init_weights_v2)
        for block in self.blocks:
            block.mixer.reset_parameters()

    def _init_weights_v2(self, m: nn.Module) -> None:
        r"""Initialize one module's parameters in place (``v2=True``).

        Parameters
        ----------
        m : nn.Module
            Module to initialize. Linear weights get truncated-normal
            (std 0.02) values and zero biases; norm weights get ones and zero
            biases.

        Returns
        -------
        None
        """
        linear_layers: tuple[type, ...] = (nn.Linear,)
        norm_layers: tuple[type, ...] = (nn.LayerNorm, nn.RMSNorm)
        if self.use_te:
            linear_layers += (te.Linear,)
            norm_layers += (te.LayerNorm, te.RMSNorm)
        if isinstance(m, linear_layers):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, norm_layers):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif self.use_te and isinstance(m, (te.LayerNormMLP, te.LayerNormLinear)):
            # Fused TE modules hold their parameters directly (no Linear
            # children): same trunc_normal / zero-bias / unit-norm init.
            if isinstance(m, te.LayerNormMLP):
                weights, biases = ("fc1_weight", "fc2_weight"), ("fc1_bias", "fc2_bias")
            else:
                weights, biases = ("weight",), ("bias",)
            for name in weights:
                nn.init.trunc_normal_(getattr(m, name), std=0.02)
            for name in (*biases, "layer_norm_bias"):
                param = getattr(m, name, None)
                if isinstance(param, nn.Parameter) and param.numel():
                    nn.init.zeros_(param)
            nn.init.ones_(m.layer_norm_weight)

    def no_weight_decay(self) -> set[str]:
        r"""Fully qualified names of parameters to train without weight decay.

        Collected from every submodule that defines ``no_weight_decay()``:
        with ``v2=True``, the mixers' latent queries (and FLARE++ gate
        logits); empty with ``v2=False``.

        Parameters
        ----------
        None

        Returns
        -------
        set[str]
            Fully qualified parameter names, e.g.
            ``"blocks.0.mixer.latent_q"``.
        """
        names = set()
        for prefix, module in self.named_modules():
            if module is self or not callable(getattr(module, "no_weight_decay", None)):
                continue
            names.update(f"{prefix}.{name}" for name in module.no_weight_decay())
        return names

    def forward(
        self,
        fx: Float[torch.Tensor, "B *spatial C_fx"],
        embedding: Float[torch.Tensor, "B *spatial C_emb"] | None = None,
        time: Float[torch.Tensor, " B"] | None = None,
    ) -> Float[torch.Tensor, "B *spatial C_out"]:
        r"""Run the model.

        Parameters
        ----------
        fx : torch.Tensor
            Functional input of shape :math:`(B, N, C_{fx})` (with
            ``v2=False`` and ``structured_shape`` set, also
            :math:`(B, H_s, W_s, C_{fx})`).
        embedding : torch.Tensor | None, optional
            Embedding (e.g. coordinates) of shape :math:`(B, N, C_{emb})`,
            concatenated in front of ``fx``. With ``v2=True`` it is required
            iff the model was built with a nonzero ``embedding_dim``.
        time : torch.Tensor | None, optional
            ``v2=False`` only. Time tensor of shape :math:`(B,)`.

        Returns
        -------
        torch.Tensor
            Output of shape :math:`(B, N, C_{out})` (with ``v2=False``, the
            spatial layout of ``fx``).
        """
        if not self.v2:
            return super().forward(fx, embedding=embedding, time=time)
        if time is not None:
            raise ValueError(
                f"{type(self).__name__}(v2=True) takes no time input; use "
                "v2=False with time_input=True."
            )
        if not torch.compiler.is_compiling():
            if fx.ndim != 3:
                raise ValueError(
                    f"Expected fx of shape (B, N, C), got shape {tuple(fx.shape)}"
                )
            width = 0 if embedding is None else embedding.shape[-1]
            if width != (self.embedding_dim or 0):
                raise ValueError(
                    f"Expected an embedding with {self.embedding_dim or 0} channels "
                    f"(embedding_dim={self.embedding_dim}), got "
                    f"{'none' if embedding is None else width}"
                )
        if embedding is not None:
            fx = torch.cat((embedding, fx), dim=-1)

        x = self.preprocess(fx)
        for idx, block in enumerate(self.blocks):
            if self._should_checkpoint_block(idx):
                x = self._checkpoint_block(block, x)
            else:
                x = block(x)
        return self.head(x)


class FLAREPlusPlus(FLARE):
    r"""FLARE++ model: a transformer with FLARE++ dynamic-routing attention.

    Same architectures as :class:`FLARE`, with FLARE++ token mixers, whose
    routing queries are synthesized from each block's input:

    - ``v2=False`` (default): the Transolver-based FLARE++ model, a Transolver
      backbone with ``v2=False`` FLARE++ attention blocks. Checkpoints saved
      before the ``v2`` option existed load with ``v2=False``.
    - ``v2=True``: the pre-norm backbone of :class:`FLARE` with v2
      :class:`~physicsnemo.nn.FLAREPlusPlus` mixers (seeds, gated fixed
      queries, identity-initialized K/V projections).

    .. deprecated:: 2.4.0
        ``v2=False`` (the Transolver-based architecture) is deprecated and will
        be removed in a future release. Pass ``v2=True`` instead.

    See the `FLARE++ paper <https://arxiv.org/abs/2608.11519>`_.

    Parameters
    ----------
    functional_dim : int
        Number of functional input channels :math:`C_{fx}`, not including
        embeddings.
    out_dim : int
        Number of output channels :math:`C_{out}`.
    embedding_dim : int | None, optional, default=None
        Number of embedding channels :math:`C_{emb}`. With ``v2=True``,
        ``None`` means no embedding input. With ``v2=False`` it is required
        unless ``unified_pos=True``.
    n_layers : int, optional, default=4
        Number of blocks.
    n_hidden : int | None, optional, default=None
        Hidden width :math:`C`. ``None`` uses 128 with ``v2=True`` and 256
        with ``v2=False``.
    dropout : float, optional, default=0.0
        Dropout rate.
    n_head : int, optional, default=8
        Number of attention heads; with ``v2=True``, ``n_hidden`` must be
        divisible by it.
    act : str | None, optional, default=None
        Activation of the input projection and block MLPs. ``None`` uses
        ``"gelu_tanh"`` with ``v2=True`` and ``"gelu"`` with ``v2=False``.
    mlp_ratio : int, optional, default=4
        Block MLP hidden width is ``mlp_ratio * n_hidden``.
    slice_num : int | None, optional, default=None
        Number of routing queries per head. ``None`` uses 128 with ``v2=True``
        and 32 with ``v2=False``.
    unified_pos : bool, optional, default=False
        ``v2=False`` only. Use unified positional embeddings.
    ref : int, optional, default=8
        ``v2=False`` only. Reference grid size for unified positions.
    structured_shape : tuple[int, ...] | None, optional, default=None
        ``v2=False`` only. Structured input shape, or ``None`` for
        unstructured inputs.
    time_input : bool, optional, default=False
        ``v2=False`` only. Include time embeddings.
    use_te : bool, optional, default=False
        ``v2=True``: use Transformer Engine layers and attention (CUDA only;
        same ``act`` restriction as :class:`FLARE`). ``v2=False`` does not
        support Transformer Engine.
    activation_checkpointing : bool, optional, default=False
        Checkpoint blocks during training.
    checkpointing_ratio : float, optional, default=1.0
        Fraction of blocks to checkpoint when
        ``activation_checkpointing=True``.
    attn_scale : float | None, optional, default=None
        ``v2=False`` only. Scale applied to attention scores; ``None`` uses
        ``1 / sqrt(head dimension)``.
    v2 : bool, optional, default=False
        Keyword-only. Build the v2 architecture; ``False`` builds the
        Transolver-based architecture (deprecated).
    use_rmsnorm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Use RMSNorm (``eps=1e-6``) for every
        norm; ``False`` uses LayerNorm. ``None`` resolves to ``True`` with
        ``v2=True``.
    k_norm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Normalize routing keys per head.
        ``None`` resolves to ``True`` with ``v2=True``.
    share_k0_v0 : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Share keys and values of the
        query-synthesis pass. ``None`` resolves to ``True`` with ``v2=True``.
    q_fixed_norm : bool | None, optional, default=None
        Keyword-only, ``v2=True`` only. Normalize the fixed anchor queries.
        ``None`` resolves to ``True`` with ``v2=True``.
    gate_logit_init : float | None, optional, default=None
        Keyword-only, ``v2=True`` only. Initial per-head gate logit of the
        dynamic queries. ``None`` resolves to ``0.25`` with ``v2=True``.

    Forward
    -------
    Same as :class:`FLARE`.

    Outputs
    -------
    Same as :class:`FLARE`.

    Raises
    ------
    ValueError
        If an option of the other variant is set to a non-default value, or
        if ``use_te=True`` with ``v2=False``.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.models.flare import FLAREPlusPlus
    >>> model = FLAREPlusPlus(functional_dim=3, embedding_dim=3, out_dim=4, n_hidden=64)
    >>> model(torch.randn(2, 100, 3), embedding=torch.randn(2, 100, 3)).shape
    torch.Size([2, 100, 4])
    >>> v2_model = FLAREPlusPlus(functional_dim=3, out_dim=4, n_hidden=64, v2=True)
    >>> v2_model(torch.randn(2, 100, 3)).shape
    torch.Size([2, 100, 4])

    See Also
    --------
    :class:`FLARE` : FLARE model.
    :class:`~physicsnemo.nn.module.flare_attention.FLAREPlusPlus` : FLARE++
        attention layer.
    """

    _attention_type: Literal["FLARE", "FLARE++"] = "FLARE++"

    def __init__(
        self,
        functional_dim: int,
        out_dim: int,
        embedding_dim: int | None = None,
        n_layers: int = 4,
        n_hidden: int | None = None,
        dropout: float = 0.0,
        n_head: int = 8,
        act: str | None = None,
        mlp_ratio: int = 4,
        slice_num: int | None = None,
        unified_pos: bool = False,
        ref: int = 8,
        structured_shape: None | tuple[int, ...] = None,
        time_input: bool = False,
        use_te: bool = False,
        activation_checkpointing: bool = False,
        checkpointing_ratio: float = 1.0,
        attn_scale: float | None = None,
        *,
        v2: bool = False,
        use_rmsnorm: bool | None = None,
        k_norm: bool | None = None,
        share_k0_v0: bool | None = None,
        q_fixed_norm: bool | None = None,
        gate_logit_init: float | None = None,
    ) -> None:
        common = dict(
            functional_dim=functional_dim,
            out_dim=out_dim,
            embedding_dim=embedding_dim,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout=dropout,
            n_head=n_head,
            act=act,
            mlp_ratio=mlp_ratio,
            slice_num=slice_num,
            use_te=use_te,
            activation_checkpointing=activation_checkpointing,
            checkpointing_ratio=checkpointing_ratio,
        )
        v1_options = dict(
            unified_pos=unified_pos,
            ref=ref,
            structured_shape=structured_shape,
            time_input=time_input,
            attn_scale=attn_scale,
        )
        mixer_kwargs = dict(
            k_norm=k_norm,
            share_k0_v0=share_k0_v0,
            q_fixed_norm=q_fixed_norm,
            gate_logit_init=gate_logit_init,
        )
        if v2:
            _reject_variant_options(FLAREPlusPlus, v2, v1_options)
            self._init_v2(**common, use_rmsnorm=use_rmsnorm, mixer_kwargs=mixer_kwargs)
        else:
            _reject_variant_options(
                FLAREPlusPlus, v2, {"use_rmsnorm": use_rmsnorm, **mixer_kwargs}
            )
            if use_te:
                raise ValueError(
                    "FLAREPlusPlus(v2=False) does not support Transformer Engine; "
                    "set use_te=False."
                )
            warnings.warn(
                f"{type(self).__name__}(v2=False) is deprecated and will be "
                "removed in a future release; pass v2=True for the pre-norm "
                "architecture.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._init_v1(**common, **v1_options)
