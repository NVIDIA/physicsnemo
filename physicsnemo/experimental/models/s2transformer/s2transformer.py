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
r"""Spherical transformer (S2Transformer) for gridded geophysical fields.

This module provides :class:`S2Transformer`, a fully attention-based
encoder / processor / decoder backbone that operates directly on the sphere.
Every internal mixer is a spherical transformer block built around
torch-harmonics' :class:`~torch_harmonics.AttentionS2` /
:class:`~torch_harmonics.NeighborhoodAttentionS2` (Bonev et al., NeurIPS 2025,
https://arxiv.org/abs/2505.11157):

.. code-block:: text

    _S2AttEncoder (in_channels -> embed_dim,  H_in,W_in -> h,w)
        + optional positional embedding on the (h, w) internal grid
        -> [_SphericalTransformerBlock] x num_layers
    _S2AttDecoder (embed_dim -> out_channels, h,w -> H_out,W_out)
        + optional big-skip residual from the input

Each :class:`_SphericalTransformerBlock` is the canonical pre-norm transformer:
``x = x + drop_path(self_attn(norm0(x)))`` followed by
``x = x + drop_path(mlp(norm1(x)))``. The attention is quadrature-aware on the
sphere (softmax weights include the geodesic Jacobian), so the layer remains
SO(3)-equivariant in expectation and is well-behaved at the poles. The building
blocks live in :mod:`physicsnemo.experimental.models.s2transformer.layers`.

``torch_harmonics`` is an optional dependency; it is only imported when a model
from this module is instantiated (see :mod:`physicsnemo.core.version_check`).
"""

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.amp as amp
import torch.nn as nn
from jaxtyping import Float
from torch.utils.checkpoint import checkpoint

from physicsnemo.core.meta import ModelMetaData
from physicsnemo.core.module import Module
from physicsnemo.core.version_check import check_version_spec

from .layers import (
    _build_pos_embedding,
    _check_bchw,
    _neighborhood_radius_rad,
    _S2AttDecoder,
    _S2AttEncoder,
    _SphericalTransformerBlock,
    th,
)

_ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}


@dataclass
class MetaData(ModelMetaData):
    r"""Metadata for :class:`S2Transformer`."""

    jit: bool = False
    cuda_graphs: bool = True
    amp: bool = True
    onnx_cpu: bool = False
    onnx_gpu: bool = True
    onnx_runtime: bool = True
    var_dim: int = 1
    func_torch: bool = False
    auto_grad: bool = False


class S2Transformer(Module):
    r"""Fully attention-based spherical transformer (S2Transformer) backbone.

    An encoder / processor / decoder network for gridded geophysical fields
    (developed for precipitation diagnostics). The internal (processor) grid is
    either derived from ``scale_factor`` (``h, w = inp_shape // scale_factor``)
    or set explicitly via ``latent_shape=(h, w)``, which takes precedence. The
    latent longitude ``w`` MUST divide the input longitude (a hard constraint of
    the spherical-attention p-shift); latitude ``h`` is free.

    The spherical-attention encoder / decoder are activated automatically only
    when the grid shape or the channel count changes between the input/output
    grids and the processor grid. When the input grid already equals the processor
    grid (``scale_factor=1`` or ``latent_shape=inp_shape``) and
    ``in_channels == embed_dim`` (and likewise ``embed_dim == out_channels`` for
    the output side), the encoder/decoder collapse to ``nn.Identity()`` and the
    processor runs directly on the input at full resolution. This holds whatever
    the grid types are, unless ``convert_grid_types=True`` (a warning is emitted
    when the grid types differ and the shapes match). Note that whenever
    the encoder is active, spherical attention requires ``num_heads | in_channels``.

    Parameters
    ----------
    model_grid_type : str, optional, default="equiangular"
        Default quadrature grid type, used for the input, output and processor
        grids when the corresponding argument below is ``None``. Valid values
        are the ``torch_harmonics`` grid names, e.g. ``"equiangular"`` and
        ``"legendre-gauss"``.
    sht_grid_type : str, optional, default=None
        Quadrature grid type of the internal (processor) grid. ``None`` uses
        ``model_grid_type``.
    inp_shape : tuple of int, optional, default=(721, 1440)
        Input grid shape :math:`(H_{in}, W_{in})`.
    out_shape : tuple of int, optional, default=(721, 1440)
        Output grid shape :math:`(H_{out}, W_{out})`.
    in_channels : int, optional, default=27
        Number of input channels.
    out_channels : int, optional, default=1
        Number of output channels.
    scale_factor : int, optional, default=8
        Spatial downsampling factor for the processor grid (ignored when
        ``latent_shape`` is given).
    latent_shape : tuple of int, optional, default=None
        Explicit processor grid shape :math:`(h, w)` (takes precedence over
        ``scale_factor``).
    channel_names : list of str, optional, default=None
        Channel names. Stored with the checkpoint arguments for downstream use
        only; the model itself does not read them.
    big_skip : bool, optional, default=False
        Whether to add a learned 1x1 residual from the input to the output. When
        the output grid shape differs from the input grid shape (or, with
        ``convert_grid_types=True``, the grid types differ), the residual is
        resampled onto the output grid before it is added.
    bias : bool, optional, default=True
        Whether the linear projections use a bias.
    checkpointing_level : int, optional, default=0
        Activation-checkpointing aggressiveness: ``>= 1`` checkpoints the
        encoder and decoder, ``>= 2`` also each block's MLP, ``>= 3`` each whole
        processor block.
    embed_dim : int, optional, default=128
        Channel width :math:`D` of the processor. Must be divisible by
        ``num_heads``.
    num_layers : int, optional, default=4
        Number of processor blocks (at least 1).
    num_heads : int, optional, default=4
        Number of attention heads, in the processor and in the encoder/decoder.
    attention_mode : {"neighborhood", "global"} or list of these, optional, default="neighborhood"
        Processor attention type for every block, or one entry per block (the
        list length must equal ``num_layers``).
    attn_theta_cutoff_factor : float, optional, default=2.0
        Processor neighborhood radius, in latitude rings of the processor grid
        (``"neighborhood"`` attention only).
    attn_drop_rate : float, optional, default=0.0
        Dropout rate inside the global-attention softmax (no-op for
        ``"neighborhood"``).
    attn_optimized_kernel : bool, optional, default=True
        Whether to use the optimized CUDA neighborhood-attention kernel.
    qk_norm : bool, optional, default=False
        Whether to apply RMSNorm to the query/key projections.
    mlp_ratio : float, optional, default=2.0
        Ratio of the MLP hidden width to the block width.
    activation : {"relu", "gelu", "silu"}, optional, default="gelu"
        MLP activation.
    normalization : {"none", "layer_norm", "instance_norm"}, optional, default="layer_norm"
        Pre-norm layer type of the processor blocks.
    use_mlp : bool, optional, default=True
        Whether each processor block has an MLP sublayer.
    path_drop_rate : float, optional, default=0.0
        Maximum stochastic-depth rate, increased linearly over the blocks.
    mlp_drop_rate : float, optional, default=0.0
        Dropout rate inside the MLP.
    encoder_theta_cutoff_factor : float, optional, default=1.0
        Neighborhood radius of the encoder's cross-resolution attention, in
        latitude rings of the input grid. Only used when the encoder is active.
    decoder_theta_cutoff_factor : float, optional, default=None
        Neighborhood radius of the decoder's cross-resolution attention, in
        latitude rings of the output grid. ``None`` uses the decoder's upsampling
        ratio :math:`(H_{out} - 1) / (h - 1)` (at least 1), the smallest
        neighborhood that reaches a latent point from every output point. Only
        used when the decoder is active.
    upsample_sht : bool, optional, default=False
        Whether the decoder upsamples with a spherical-harmonic round-trip
        instead of a bilinear resample.
    pos_embed_kind : {"none", "spectral"}, optional, default="spectral"
        Type of positional embedding on the processor grid.
    pos_embed_application : {"input", "qk"}, optional, default="input"
        ``"input"`` adds the embedding to the tokens once before the processor
        stack; ``"qk"`` adds it to the attention queries and keys of every
        block.
    pos_embed_max_degree : int, optional, default=None
        Maximum spherical-harmonic degree the embedding channels are spread
        over. ``None`` uses the lowest-degree harmonics only.
    pos_embed_drop_rate : float, optional, default=0.0
        Dropout rate applied to the tokens before the embedding is added
        (``"input"`` application only).
    inp_grid_type : str, optional, default=None
        Quadrature grid type of the input grid. ``None`` preserves legacy
        behavior by using ``model_grid_type``.
    out_grid_type : str, optional, default=None
        Quadrature grid type of the output grid. ``None`` preserves legacy
        behavior by using ``model_grid_type``.
    convert_grid_types : bool, optional, default=False
        Whether the encoder and decoder convert between grid types when the grid
        shapes are equal. By default (legacy behavior) equal shapes mean no
        spatial conversion, so data on ``inp_grid_type`` are passed to a
        processor that assumes ``sht_grid_type`` (and likewise on the output
        side). Set to ``True`` to resample between the grid types instead; this
        activates the encoder and/or decoder, adds parameters, and therefore
        changes the state dict. A warning is emitted when the grid types differ,
        the shapes match, and this flag is ``False``.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C_{in}, H_{in}, W_{in})`.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C_{out}, H_{out}, W_{out})`.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.experimental.models.s2transformer import S2Transformer
    >>> model = S2Transformer(
    ...     inp_shape=(16, 32),
    ...     out_shape=(16, 32),
    ...     in_channels=4,
    ...     out_channels=1,
    ...     scale_factor=1,
    ...     embed_dim=16,
    ...     num_layers=2,
    ...     num_heads=4,
    ...     attention_mode="global",
    ...     attn_optimized_kernel=False,
    ... )
    >>> model(torch.randn(2, 4, 16, 32)).shape
    torch.Size([2, 1, 16, 32])
    """

    __model_checkpoint_version__ = "0.3.0"
    __supported_model_checkpoint_version__ = {
        "0.1.0": (
            "Converting an S2Transformer 0.1.0 checkpoint: dropping the unused "
            "'noise' argument and flattening the nested 'processor', "
            "'resampling' and 'pos_embed' arguments."
        ),
        "0.2.0": (
            "Converting an S2Transformer 0.2.0 checkpoint: flattening the nested "
            "'processor', 'resampling' and 'pos_embed' arguments."
        ),
    }

    @classmethod
    def _backward_compat_arg_mapper(
        cls, version: str, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        r"""Map constructor arguments of older checkpoints to the current format.

        Checkpoints with version ``0.1.0`` and ``0.2.0`` group most
        hyper-parameters into nested ``processor``, ``resampling`` and
        ``pos_embed`` dictionaries; these are flattened into keyword arguments
        (the ``pos_embed`` keys gain a ``pos_embed_`` prefix, e.g. ``kind`` ->
        ``pos_embed_kind``). Version ``0.1.0`` also carries a ``noise`` argument
        for a conditioning mode that this model no longer provides.
        Deterministic checkpoints (``noise["mode"] is None``) are converted by
        dropping it.

        Parameters
        ----------
        version : str
            Version of the checkpoint being loaded.
        args : Dict[str, Any]
            Constructor arguments stored in the checkpoint.

        Returns
        -------
        Dict[str, Any]
            Constructor arguments accepted by the current version.

        Raises
        ------
        ValueError
            If the checkpoint was trained with noise conditioning enabled.
        """
        args = super()._backward_compat_arg_mapper(version, args)
        if version == "0.1.0" and "noise" in args:
            noise = args.pop("noise") or {}
            if noise.get("mode") is not None:
                raise ValueError(
                    "S2Transformer checkpoint uses noise.mode="
                    f"{noise['mode']!r}, which is not supported."
                )
        if version in ("0.1.0", "0.2.0"):
            for group in ("processor", "resampling"):
                args.update(args.pop(group, None) or {})
            pos_embed = args.pop("pos_embed", None) or {}
            args.update({f"pos_embed_{key}": val for key, val in pos_embed.items()})
        return args

    def __init__(
        self,
        model_grid_type: str = "equiangular",
        sht_grid_type: Optional[str] = None,
        inp_shape: Tuple[int, int] = (721, 1440),
        out_shape: Tuple[int, int] = (721, 1440),
        in_channels: int = 27,
        out_channels: int = 1,
        scale_factor: int = 8,
        latent_shape: Optional[Tuple[int, int]] = None,
        channel_names: Optional[List[str]] = None,
        big_skip: bool = False,
        bias: bool = True,
        checkpointing_level: int = 0,
        embed_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        attention_mode: Union[
            Literal["neighborhood", "global"], List[str]
        ] = "neighborhood",
        attn_theta_cutoff_factor: float = 2.0,
        attn_drop_rate: float = 0.0,
        attn_optimized_kernel: bool = True,
        qk_norm: bool = False,
        mlp_ratio: float = 2.0,
        activation: Literal["relu", "gelu", "silu"] = "gelu",
        normalization: Literal["none", "layer_norm", "instance_norm"] = "layer_norm",
        use_mlp: bool = True,
        path_drop_rate: float = 0.0,
        mlp_drop_rate: float = 0.0,
        encoder_theta_cutoff_factor: float = 1.0,
        decoder_theta_cutoff_factor: Optional[float] = None,
        upsample_sht: bool = False,
        pos_embed_kind: Literal["none", "spectral"] = "spectral",
        pos_embed_application: Literal["input", "qk"] = "input",
        pos_embed_max_degree: Optional[int] = None,
        pos_embed_drop_rate: float = 0.0,
        inp_grid_type: Optional[str] = None,
        out_grid_type: Optional[str] = None,
        convert_grid_types: bool = False,
    ):
        super().__init__(meta=MetaData())

        # Raises ImportError with the registered install hint when missing.
        check_version_spec("torch_harmonics", "0.9.3", hard_fail=True)

        if int(num_layers) < 1:
            raise ValueError(f"num_layers must be at least 1; got {num_layers}.")
        self.pos_embed_application = pos_embed_application.lower()
        if self.pos_embed_application not in {"input", "qk"}:
            raise ValueError(
                "pos_embed_application must be 'input' or 'qk'; "
                f"got {pos_embed_application!r}."
            )
        if self.pos_embed_application == "qk" and pos_embed_drop_rate != 0.0:
            raise ValueError("Q/K positional embedding does not support dropout.")
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown activation {activation!r}. Supported: "
                + ", ".join(repr(name) for name in _ACTIVATIONS)
                + "."
            )
        act_layer = _ACTIVATIONS[activation]

        # Convenience scalar attributes used throughout the model / forward.
        self.inp_shape = tuple(inp_shape)
        self.out_shape = tuple(out_shape)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.big_skip = bool(big_skip)
        self.checkpointing_level = int(checkpointing_level)
        # Keep model_grid_type as the single legacy default while allowing the
        # encoder and decoder boundary grids to differ. These arguments are
        # explicit in the signature so PhysicsNeMo's Module constructor capture
        # serializes them into checkpoints.
        self.model_grid_type = model_grid_type
        self.sht_grid_type = model_grid_type if sht_grid_type is None else sht_grid_type
        self.inp_grid_type = model_grid_type if inp_grid_type is None else inp_grid_type
        self.out_grid_type = model_grid_type if out_grid_type is None else out_grid_type

        # Internal (processor) spatial shape. Two ways to specify it:
        #   1. latent_shape=(h, w) - explicit, takes precedence.
        #   2. scale_factor - h,w = inp_shape // scale_factor.
        # The latent longitude (w) MUST divide the input longitude (a hard
        # constraint of the spherical-attention p-shift kernel); latitude (h)
        # is free.
        if latent_shape is not None:
            self.h = int(latent_shape[0])
            self.w = int(latent_shape[1])
        else:
            self.h = int(self.inp_shape[0] // scale_factor)
            self.w = int(self.inp_shape[1] // scale_factor)

        # The encoder/decoder are needed only when the grid shape OR the channel
        # count changes between the input/output grids and the processor (latent)
        # grid. When both match, they collapse to nn.Identity() and the processor
        # runs directly on the input.
        # With ``convert_grid_types`` a difference between the boundary grid type
        # and the processor grid type also activates them, so equal-shape data
        # are resampled between the grid types.
        self.convert_grid_types = bool(convert_grid_types)
        enc_grid_mismatch = self.inp_grid_type != self.sht_grid_type
        dec_grid_mismatch = self.sht_grid_type != self.out_grid_type
        self.use_encoder = (
            (tuple(self.inp_shape) != (self.h, self.w))
            or (self.in_channels != self.embed_dim)
            or (self.convert_grid_types and enc_grid_mismatch)
        )
        self.use_decoder = (
            (tuple(self.out_shape) != (self.h, self.w))
            or (self.embed_dim != self.out_channels)
            or (self.convert_grid_types and dec_grid_mismatch)
        )
        if not self.convert_grid_types:
            mismatches = []
            if enc_grid_mismatch and tuple(self.inp_shape) == (self.h, self.w):
                mismatches.append(
                    f"input grid type '{self.inp_grid_type}' vs processor grid "
                    f"type '{self.sht_grid_type}'"
                )
            if dec_grid_mismatch and tuple(self.out_shape) == (self.h, self.w):
                mismatches.append(
                    f"processor grid type '{self.sht_grid_type}' vs output grid "
                    f"type '{self.out_grid_type}'"
                )
            if mismatches:
                warnings.warn(
                    "S2Transformer: grid types differ while the grid shapes match ("
                    + "; ".join(mismatches)
                    + "). The data are passed through without conversion (legacy "
                    "behavior). Set convert_grid_types=True to resample between "
                    "the grid types.",
                    UserWarning,
                    stacklevel=2,
                )
        if self.use_encoder and self.inp_shape[1] % self.w != 0:
            raise ValueError(
                f"S2Transformer: latent longitude w={self.w} must divide "
                f"input longitude W={self.inp_shape[1]} (spherical-attention "
                f"p-shift). Pick a w that divides {self.inp_shape[1]}."
            )

        # Encoder/decoder: when off they are pure nn.Identity() and the channel
        # routing in_channels -> embed_dim -> out_channels is pushed into the
        # first/last processor block (the block's MLP changes channels). The
        # spatial shape cannot change without the attention encoder/decoder, so
        # use_encoder=False / use_decoder=False require the processor grid to
        # equal the input grid.
        if self.use_encoder:
            self.encoder = _S2AttEncoder(
                inp_shape=self.inp_shape,
                out_shape=(self.h, self.w),
                in_chans=self.in_channels,
                out_chans=self.embed_dim,
                grid_in=self.inp_grid_type,
                grid_out=self.sht_grid_type,
                num_heads=int(num_heads),
                theta_cutoff_factor=encoder_theta_cutoff_factor,
                qk_norm=qk_norm,
                bias=bias,
                attn_optimized_kernel=attn_optimized_kernel,
                convert_grid_types=self.convert_grid_types,
            )
        else:
            self.encoder = nn.Identity()

        if self.use_decoder:
            if decoder_theta_cutoff_factor is None:
                decoder_theta_cutoff_factor = max(
                    1.0, (self.out_shape[0] - 1) / max(self.h - 1, 1)
                )
            self.decoder = _S2AttDecoder(
                inp_shape=(self.h, self.w),
                out_shape=self.out_shape,
                in_chans=self.embed_dim,
                out_chans=self.out_channels,
                grid_in=self.sht_grid_type,
                grid_out=self.out_grid_type,
                num_heads=int(num_heads),
                theta_cutoff_factor=decoder_theta_cutoff_factor,
                qk_norm=qk_norm,
                bias=bias,
                attn_optimized_kernel=attn_optimized_kernel,
                upsample_sht=upsample_sht,
                convert_grid_types=self.convert_grid_types,
            )
        else:
            self.decoder = nn.Identity()

        # Resolve per-block attention modes (allow list-of-strings for mix-and-match).
        if isinstance(attention_mode, str):
            modes = [attention_mode] * self.num_layers
        else:
            modes = list(attention_mode)
            if len(modes) != self.num_layers:
                raise ValueError(
                    f"attention_mode list length ({len(modes)}) must "
                    f"equal num_layers ({self.num_layers})."
                )

        attn_theta_cutoff = _neighborhood_radius_rad(self.h, attn_theta_cutoff_factor)

        # Per-block channel routing:
        #   first block:  in_ch = in_channels   if use_encoder=False else embed_dim
        #   last block:   out_ch = out_channels if use_decoder=False else embed_dim
        #   middle blocks always operate at embed_dim. The channel change happens
        #   inside _SphericalTransformerBlock's MLP.
        def _block_in_ch(i: int) -> int:
            if i == 0 and not self.use_encoder:
                return self.in_channels
            return self.embed_dim

        def _block_out_ch(i: int) -> int:
            if i == self.num_layers - 1 and not self.use_decoder:
                return self.out_channels
            return self.embed_dim

        # Legacy "input" PE is added once before the processor stack. "qk" PE
        # is instead reused by every block immediately before attention.
        first_in_ch = _block_in_ch(0)
        if self.pos_embed_application == "qk" and any(
            _block_in_ch(i) != first_in_ch for i in range(self.num_layers)
        ):
            raise ValueError("Q/K positional embedding requires one processor width.")
        self.pos_drop = (
            nn.Dropout(p=pos_embed_drop_rate)
            if pos_embed_drop_rate > 0.0
            else nn.Identity()
        )
        self.pos_embed = _build_pos_embedding(
            pos_embed_kind,
            (self.h, self.w),
            first_in_ch,
            self.sht_grid_type,
            max_degree=pos_embed_max_degree,
        )

        dpr = [
            float(x) for x in torch.linspace(0, path_drop_rate, max(1, self.num_layers))
        ]
        self.blocks = nn.ModuleList(
            [
                _SphericalTransformerBlock(
                    in_shape=(self.h, self.w),
                    grid=self.sht_grid_type,
                    in_chans=_block_in_ch(i),
                    out_chans=_block_out_ch(i),
                    num_heads=int(num_heads),
                    attention_mode=modes[i],
                    attn_theta_cutoff=attn_theta_cutoff,
                    mlp_ratio=mlp_ratio,
                    mlp_drop_rate=mlp_drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    path_drop_rate=dpr[i],
                    act_layer=act_layer,
                    normalization_layer=normalization,
                    bias=bias,
                    use_mlp=use_mlp,
                    qk_norm=qk_norm,
                    attn_optimized_kernel=attn_optimized_kernel,
                    checkpointing_level=self.checkpointing_level,
                )
                for i in range(self.num_layers)
            ]
        )

        if self.big_skip:
            self.residual_transform = nn.Conv2d(
                self.in_channels, self.out_channels, 1, bias=False
            )
            scale = math.sqrt(0.5 / max(1, self.in_channels))
            nn.init.normal_(self.residual_transform.weight, mean=0.0, std=scale)
            # The skip branch lives on the input grid; resample it onto the output
            # grid when the shape differs (otherwise the final addition fails), or
            # when only the grid type differs and convert_grid_types is set
            # (same rule as the encoder and decoder, so default state dicts and
            # behavior are unchanged).
            self._skip_needs_resample = tuple(self.inp_shape) != tuple(
                self.out_shape
            ) or (self.convert_grid_types and self.inp_grid_type != self.out_grid_type)
            if self._skip_needs_resample:
                self.residual_resample = th.ResampleS2(
                    *self.inp_shape,
                    *self.out_shape,
                    grid_in=self.inp_grid_type,
                    grid_out=self.out_grid_type,
                )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _encode(
        self, x: Float[torch.Tensor, "batch in_channels in_lat in_lon"]
    ) -> Float[torch.Tensor, "batch embed_dim lat lon"]:
        r"""Encode the input onto the processor grid.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape :math:`(B, C_{in}, H_{in}, W_{in})`.

        Returns
        -------
        torch.Tensor
            Latent tensor of shape :math:`(B, D, h, w)`, where :math:`D` is
            ``embed_dim`` when the encoder is active.
        """
        if not torch.compiler.is_compiling():
            _check_bchw(x, self.in_channels, self.inp_shape)
        return self.encoder(x.contiguous())

    def _decode(
        self, x: Float[torch.Tensor, "batch embed_dim lat lon"]
    ) -> Float[torch.Tensor, "batch out_channels out_lat out_lon"]:
        r"""Decode the processor output onto the output grid.

        Parameters
        ----------
        x : torch.Tensor
            Latent tensor of shape :math:`(B, D, h, w)`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape :math:`(B, C_{out}, H_{out}, W_{out})`.
        """
        if not torch.compiler.is_compiling():
            _check_bchw(x, self.blocks[-1].out_chans, (self.h, self.w))
        return self.decoder(x)

    def _processor_blocks(
        self, x: Float[torch.Tensor, "batch embed_dim lat lon"]
    ) -> Float[torch.Tensor, "batch embed_dim lat lon"]:
        r"""Apply the positional embedding and the stack of processor blocks.

        Parameters
        ----------
        x : torch.Tensor
            Latent tensor of shape :math:`(B, D, h, w)`.

        Returns
        -------
        torch.Tensor
            Processed latent tensor of shape :math:`(B, D', h, w)`.
        """
        if not torch.compiler.is_compiling():
            _check_bchw(x, self.blocks[0].in_chans, (self.h, self.w))
        if self.pos_embed_application == "input":
            x = self.pos_embed(self.pos_drop(x))
        qk_pos_embed = (
            getattr(self.pos_embed, "position_embeddings", None)
            if self.pos_embed_application == "qk"
            else None
        )
        for blk in self.blocks:
            if self.checkpointing_level >= 3:
                x = checkpoint(blk, x, qk_pos_embed, use_reentrant=False)
            else:
                x = blk(x, qk_pos_embed=qk_pos_embed)
        return x

    def forward(
        self, x: Float[torch.Tensor, "batch in_channels in_lat in_lon"]
    ) -> Float[torch.Tensor, "batch out_channels out_lat out_lon"]:
        r"""Run the encoder, processor and decoder."""
        if not torch.compiler.is_compiling():
            _check_bchw(x, self.in_channels, self.inp_shape)
        residual = x.contiguous() if self.big_skip else None

        if self.checkpointing_level >= 1:
            x = checkpoint(self._encode, x, use_reentrant=False)
        else:
            x = self._encode(x)

        x = self._processor_blocks(x)

        if self.checkpointing_level >= 1:
            x = checkpoint(self._decode, x, use_reentrant=False)
        else:
            x = self._decode(x)

        if self.big_skip:
            # Project channels first (cheaper), then move the skip onto the output
            # grid; both steps are linear so the order does not change the result.
            skip = self.residual_transform(residual)
            if self._skip_needs_resample:
                with amp.autocast(device_type=skip.device.type, enabled=False):
                    skip = self.residual_resample(skip.float()).to(x.dtype)
            x = x + skip
        return x
