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
r"""Building blocks of the spherical transformer (S2Transformer).

The spherical-attention encoder and decoder, the processor transformer block,
the spherical-harmonic positional embedding and the channel MLP used by
:class:`~physicsnemo.experimental.models.s2transformer.S2Transformer`. All
classes here are private to the model.

``torch_harmonics`` is an optional dependency; it is only imported when one of
these layers is instantiated (see :mod:`physicsnemo.core.version_check`).
"""

import math
from typing import Callable, Literal, Optional, Tuple, Union

import torch
import torch.amp as amp
import torch.nn as nn
from jaxtyping import Float
from torch.utils.checkpoint import checkpoint

from physicsnemo.core.version_check import OptionalImport, register_package_hint
from physicsnemo.nn import DropPath

# torch_harmonics provides the spherical attention / resampling / SHT kernels.
# It is optional: the imports below are lazy (``th.<Attr>`` triggers the import
# on first access), so ``import physicsnemo`` never fails for users who do not
# need this model. A clear, actionable error is raised at model construction
# time when the package is missing (see ``S2Transformer.__init__``).
register_package_hint(
    "torch_harmonics",
    "torch_harmonics is required for the spherical transformer (S2Transformer) "
    "models. Prebuilt wheels are pinned to one PyTorch minor version, and the\n"
    "PyPI wheel is CPU-only. If a CUDA build on https://pypi.nvidia.com matches\n"
    "your PyTorch, install it, e.g. for PyTorch 2.14:\n"
    "  pip install torch-harmonics-cuda-latest --extra-index-url https://pypi.nvidia.com\n"
    "Otherwise build from source against your installed PyTorch:\n"
    "  TORCH_HARMONICS_BUILD_CUDA_EXTENSION=1 pip install --no-build-isolation --no-deps \\\n"
    "    \"torch_harmonics @ git+https://github.com/NVIDIA/torch-harmonics.git@v0.9.4\"\n"
    "See https://github.com/NVIDIA/torch-harmonics#installation",
)
th = OptionalImport("torch_harmonics")


def _neighborhood_radius_rad(nlat: int, factor: float) -> float:
    r"""Geodesic-cap radius (radians) for neighborhood attention.

    Expressed in units of latitude spacing on an equiangular-style grid:
    ``radius = factor * pi / (nlat - 1)``. ``factor = 1.0`` therefore covers
    one latitude ring, ``factor = 4.0`` four rings, etc. Attention has no kernel
    basis (unlike a DISCO convolution), so the radius is just a geodesic angle.

    Parameters
    ----------
    nlat : int
        Number of latitude points of the grid the attention runs on.
    factor : float
        Neighborhood radius in units of latitude rings.

    Returns
    -------
    float
        Cutoff radius in radians.
    """
    return float(factor) * math.pi / float(max(int(nlat) - 1, 1))


def _check_bchw(
    x: torch.Tensor, channels: int, shape: Tuple[int, int], name: str = "x"
) -> None:
    r"""Raise if ``x`` is not a :math:`(B, C, H, W)` tensor with the given ``C, H, W``.

    Parameters
    ----------
    x : torch.Tensor
        Tensor to check.
    channels : int
        Expected channel count :math:`C`.
    shape : tuple of int
        Expected grid shape :math:`(H, W)`.
    name : str, optional, default="x"
        Argument name used in the error message.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``x`` does not have shape :math:`(B, C, H, W)`.
    """
    if x.ndim != 4 or x.shape[1] != channels or tuple(x.shape[-2:]) != tuple(shape):
        raise ValueError(
            f"Expected tensor {name} of shape (B, {channels}, {shape[0]}, {shape[1]}) "
            f"but got tensor of shape {tuple(x.shape)}"
        )


# -----------------------------------------------------------------------------
# Channel MLP
# -----------------------------------------------------------------------------


class _ChannelMLP(nn.Module):
    r"""Two-layer channel-first (NCHW) or ``traditional`` linear MLP.

    The ``act_layer`` argument is a constructor that is called with no arguments
    and must return the activation module:

    .. code-block:: python

        def act_layer() -> torch.nn.Module:
            '''Activation constructor signature (``nn.GELU`` is the default).'''
            ...
            return activation_module

    Parameters
    ----------
    in_features : int
        Number of input channels/features.
    hidden_features : int, optional, default=None
        Number of hidden channels/features. Defaults to ``in_features``.
    out_features : int, optional, default=None
        Number of output channels/features. Defaults to ``in_features``.
    act_layer : Callable[[], nn.Module], optional, default=nn.GELU
        Activation layer constructor taking no arguments; see the code block above.
    output_bias : bool, optional, default=True
        Whether the output projection uses a bias.
    input_format : str, optional, default="nchw"
        Either ``"nchw"`` (uses 1x1 convolutions) or ``"traditional"`` (uses
        linear layers).
    drop_rate : float, optional, default=0.0
        Dropout rate applied after the activation and after the output.
    drop_type : str, optional, default="iid"
        Either ``"iid"`` (elementwise ``Dropout``) or ``"features"``
        (channel-wise ``Dropout2d``, ``nchw`` only).
    checkpointing : bool, optional, default=False
        Whether to apply activation checkpointing to the forward pass.
    gain : float, optional, default=1.0
        Gain used to scale the variance of the output-projection weights.

    Forward
    -------
    x : torch.Tensor
        Input tensor. For ``input_format="nchw"`` of shape
        :math:`(B, C_{in}, H, W)`; for ``input_format="traditional"`` of shape
        :math:`(..., C_{in})` with at least two dimensions, where
        :math:`C_{in}` is ``in_features``.

    Outputs
    -------
    torch.Tensor
        Tensor with the same layout as the input and ``out_features`` channels:
        :math:`(B, C_{out}, H, W)` for ``"nchw"`` or :math:`(..., C_{out})` for
        ``"traditional"``.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        output_bias: bool = True,
        input_format: str = "nchw",
        drop_rate: float = 0.0,
        drop_type: str = "iid",
        checkpointing: bool = False,
        gain: float = 1.0,
    ):
        super().__init__()
        self.checkpointing = checkpointing
        self.in_features = in_features
        self.input_format = input_format
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        if input_format == "nchw":
            fc1 = nn.Conv2d(in_features, hidden_features, 1, bias=True)
        elif input_format == "traditional":
            fc1 = nn.Linear(in_features, hidden_features, bias=True)
        else:
            raise NotImplementedError(f"Unsupported input_format='{input_format}'")

        nn.init.normal_(fc1.weight, mean=0.0, std=math.sqrt(2.0 / in_features))
        nn.init.constant_(fc1.bias, 0.0)

        act = act_layer()

        if input_format == "traditional" and drop_type == "features":
            raise NotImplementedError(
                "input_format='traditional' is incompatible with drop_type='features'"
            )

        if input_format == "nchw":
            fc2 = nn.Conv2d(hidden_features, out_features, 1, bias=output_bias)
        else:
            fc2 = nn.Linear(hidden_features, out_features, bias=output_bias)

        nn.init.normal_(fc2.weight, mean=0.0, std=math.sqrt(gain / hidden_features))
        if fc2.bias is not None:
            nn.init.constant_(fc2.bias, 0.0)

        if drop_rate > 0.0:
            if drop_type == "iid":
                drop = nn.Dropout(drop_rate)
            elif drop_type == "features":
                drop = nn.Dropout2d(drop_rate)
            else:
                raise NotImplementedError(f"Unsupported drop_type='{drop_type}'")
        else:
            drop = nn.Identity()

        # NOTE: the attribute name ``fwd`` (and the Sequential layout) is part of
        # the state-dict keys of released checkpoints (``mlp.fwd.N.*``); do not rename.
        self.fwd = nn.Sequential(fc1, act, drop, fc2, drop)

    @torch.compiler.disable(recursive=False)
    def _checkpoint_forward(
        self,
        x: Union[
            Float[torch.Tensor, "batch in_features height width"],
            Float[torch.Tensor, "... in_features"],
        ],
    ) -> Union[
        Float[torch.Tensor, "batch out_features height width"],
        Float[torch.Tensor, "... out_features"],
    ]:
        return checkpoint(self.fwd, x, use_reentrant=False)

    def forward(
        self,
        x: Union[
            Float[torch.Tensor, "batch in_features height width"],
            Float[torch.Tensor, "... in_features"],
        ],
    ) -> Union[
        Float[torch.Tensor, "batch out_features height width"],
        Float[torch.Tensor, "... out_features"],
    ]:
        if not torch.compiler.is_compiling():
            if self.input_format == "nchw":
                if x.ndim != 4 or x.shape[1] != self.in_features:
                    raise ValueError(
                        f"Expected tensor of shape (B, {self.in_features}, H, W) "
                        f"but got tensor of shape {tuple(x.shape)}"
                    )
            elif x.ndim < 2 or x.shape[-1] != self.in_features:
                raise ValueError(
                    f"Expected tensor of shape (..., {self.in_features}) "
                    f"but got tensor of shape {tuple(x.shape)}"
                )
        return self._checkpoint_forward(x) if self.checkpointing else self.fwd(x)


# -----------------------------------------------------------------------------
# Attention encoder / decoder
# -----------------------------------------------------------------------------


class _S2AttEncoder(nn.Module):
    r"""Spherical-attention encoder: ``(in_chans, H_in, W_in) -> (out_chans, h, w)``.

    Pipeline:

    1. Pointwise 1x1 lift ``in_chans -> out_chans`` on the input grid.
    2. :class:`~torch_harmonics.NeighborhoodAttentionS2` **cross-resolution
       downsampling**: the attention itself aggregates from the full-resolution
       K/V tokens to the coarse Q positions, so no explicit resampling module is
       needed. Q must be at ``out_shape`` and K/V at ``inp_shape``. Q is seeded
       by a spherically-correct bilinear downsample (:class:`~torch_harmonics.ResampleS2`)
       which also serves as the residual base; an optional positional embedding
       is added to Q before the attention.

    When ``inp_shape == out_shape`` there is no downsampling to do, so the
    resampling and the cross-resolution attention are skipped entirely (not even
    constructed) and the encoder degenerates to the pointwise 1x1 lift.

    Requires ``nlon_in % nlon_out == 0`` (a hard constraint of the underlying
    spherical attention kernel).

    Parameters
    ----------
    inp_shape : tuple of int
        Input grid shape :math:`(H_{in}, W_{in})`.
    out_shape : tuple of int
        Output (latent) grid shape :math:`(h, w)`.
    in_chans : int
        Number of input channels.
    out_chans : int
        Number of output channels.
    grid_in : str
        Quadrature grid type of the input grid.
    grid_out : str
        Quadrature grid type of the latent grid.
    num_heads : int
        Number of attention heads.
    theta_cutoff_factor : float
        Neighborhood radius (in latitude rings) for the cross-resolution attention.
    qk_norm : bool
        Whether to apply RMSNorm to the query/key projections.
    bias : bool
        Whether the linear projections use a bias.
    attn_optimized_kernel : bool
        Whether to use the optimized CUDA neighborhood-attention kernel.
    attn_dim : int, optional, default=None
        Channel width at which the (expensive, full-resolution) cross-attention
        runs. ``None`` means no bottleneck (``out_chans``).
    pos_embed_max_degree : int, optional, default=None
        Maximum spherical-harmonic degree of the owned positional embedding
        (only used when the encoder bottlenecks).
    convert_grid_types : bool, optional, default=False
        If ``True`` the encoder also resamples when ``grid_in != grid_out`` even
        though the grid shapes are equal. If ``False`` (legacy behavior) equal
        shapes mean a pointwise lift only, whatever the grid types.

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C_{in}, H_{in}, W_{in})`.

    Outputs
    -------
    torch.Tensor
        Encoded tensor of shape :math:`(B, C_{out}, h, w)`.
    """

    def __init__(
        self,
        inp_shape: Tuple[int, int],
        out_shape: Tuple[int, int],
        in_chans: int,
        out_chans: int,
        grid_in: str,
        grid_out: str,
        num_heads: int,
        theta_cutoff_factor: float,
        qk_norm: bool,
        bias: bool,
        attn_optimized_kernel: bool,
        attn_dim: Optional[int] = None,
        pos_embed_max_degree: Optional[int] = None,
        convert_grid_types: bool = False,
    ):
        super().__init__()
        self.inp_shape = tuple(inp_shape)
        self.out_shape = tuple(out_shape)
        self.in_chans = int(in_chans)
        self.out_chans = int(out_chans)
        # The cross-resolution attention (and its bilinear-downsample residual
        # base) only exist when the encoder actually changes resolution. When
        # inp_shape == out_shape there is nothing to downsample, so the encoder
        # degenerates to the pointwise lift, unless convert_grid_types is set
        # and the grid types differ (then the data are resampled between them).
        self._needs_resample = tuple(inp_shape) != tuple(out_shape) or (
            bool(convert_grid_types) and grid_in != grid_out
        )

        # Channel width at which the (expensive, full-resolution) cross-attention
        # runs. ``None`` -> out_chans (no bottleneck). When set smaller, the lift
        # maps straight to attn_dim, the attention runs narrow against the
        # full-resolution K/V, and a cheap 1x1 conv at the LATENT grid expands
        # attn_dim -> out_chans, slashing full-res attention memory by
        # ~ (out_chans / attn_dim)x.
        self.attn_dim = (
            int(attn_dim) if (attn_dim and self._needs_resample) else self.out_chans
        )
        if self._needs_resample and self.attn_dim % num_heads != 0:
            raise ValueError(
                f"_S2AttEncoder: attn_dim ({self.attn_dim}) must be divisible "
                f"by num_heads ({num_heads})."
            )

        # When bottlenecking, lift straight to the narrow attn_dim; otherwise the
        # lift already produces the full out_chans.
        lift_out = self.attn_dim if self._needs_resample else self.out_chans
        self.lift = nn.Conv2d(in_chans, lift_out, kernel_size=1, bias=bias)
        nn.init.normal_(self.lift.weight, std=math.sqrt(2.0 / max(1, in_chans)))
        if bias:
            nn.init.zeros_(self.lift.bias)

        # Spatial PE applied to Q only. When bottlenecking, the shared embed_dim
        # PE no longer matches the narrow attention width, so the encoder owns a
        # PE at attn_dim; otherwise it is assigned externally by the parent model.
        self._owns_pe = self._needs_resample and (self.attn_dim != self.out_chans)
        if self._owns_pe:
            self.pos_embed: Optional[nn.Module] = _SpectralPositionEmbedding(
                out_shape,
                self.attn_dim,
                grid_out,
                max_degree=pos_embed_max_degree,
            )
        else:
            self.pos_embed = None

        if self._needs_resample:
            # Spherically-correct bilinear downsample to the latent grid.
            # Used both as the residual base and as Q seed for the cross-attention.
            self.resample = th.ResampleS2(
                inp_shape[0],
                inp_shape[1],
                out_shape[0],
                out_shape[1],
                grid_in=grid_in,
                grid_out=grid_out,
            )
            # Cross-resolution attention: K/V at inp_shape, Q at out_shape.
            # Output is added as a residual on top of the bilinear downsample.
            theta_cutoff = _neighborhood_radius_rad(inp_shape[0], theta_cutoff_factor)
            self.attn = th.NeighborhoodAttentionS2(
                in_channels=self.attn_dim,
                in_shape=inp_shape,
                out_shape=out_shape,
                grid_in=grid_in,
                grid_out=grid_out,
                num_heads=num_heads,
                theta_cutoff=theta_cutoff,
                use_qknorm=qk_norm,
                bias=bias,
                out_channels=self.attn_dim,
                optimized_kernel=attn_optimized_kernel,
            )

        # Expand attn_dim -> out_chans at the latent grid (cheap, low-res). When
        # not bottlenecking this is an Identity.
        if self._needs_resample and self.attn_dim != self.out_chans:
            self.expand = nn.Conv2d(
                self.attn_dim, self.out_chans, kernel_size=1, bias=bias
            )
            nn.init.normal_(
                self.expand.weight, std=math.sqrt(2.0 / max(1, self.attn_dim))
            )
            if bias:
                nn.init.zeros_(self.expand.bias)
        else:
            self.expand = nn.Identity()

    def forward(
        self, x: Float[torch.Tensor, "batch in_chans in_lat in_lon"]
    ) -> Float[torch.Tensor, "batch out_chans lat lon"]:
        r"""Encode the input onto the latent grid."""
        if not torch.compiler.is_compiling():
            _check_bchw(x, self.in_chans, self.inp_shape)
        x = self.lift(x)  # (B, attn_dim | out_chans, H, W)
        if not self._needs_resample:
            # Same shape: pointwise lift only, no resampling/attention.
            return x
        dtype = x.dtype
        with amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            # Residual base: spherically-correct bilinear downsample.
            q_base = self.resample(x_f)  # (B, attn_dim, h, w)
            # Q for attention: add spatial PE so attention is position-aware.
            q_attn = self.pos_embed(q_base) if self.pos_embed is not None else q_base
            # Cross-attention correction: what the full-resolution input adds
            # beyond the bilinear base.
            delta = self.attn(q_attn, key=x_f, value=x_f)  # (B, attn_dim, h, w)
            x = (q_base + delta).to(dtype)  # residual
        x = self.expand(x)  # (B, out_chans, h, w)
        return x


class _S2AttDecoder(nn.Module):
    r"""Spherical-attention decoder: ``(in_chans, h, w) -> (out_chans, H_out, W_out)``.

    Mirror of :class:`_S2AttEncoder`. When the latent and output grids differ,
    the decoder upsamples with a spherically-correct bilinear
    :class:`~torch_harmonics.ResampleS2` (or an SHT round-trip when
    ``upsample_sht=True``) and adds a learned cross-resolution "attnup"
    correction on top of that base:

    .. code-block:: text

        kv   = reduce(z)                          # optional attn_dim bottleneck (latent grid)
        base = upsample(kv)                       # -> output grid (residual base)
        q    = base + pos_embed                   # position-aware query on the output grid
        x    = base + attn(q, key=kv, value=kv)   # cross-resolution upsampling attention
        out  = project(x)                         # attn_dim -> out_chans

    Only the query is at the output resolution; K/V stay on the cheap latent grid.
    When the latent grid already equals the output grid (no resolution change) the
    upsample, positional embedding and attention are skipped entirely and the
    decoder degenerates to the pointwise channel projection (``reduce`` ->
    ``project``) -- exactly mirroring the encoder, whose attention only runs when
    resampling.

    The cross-resolution upsampling attention requires ``nlon_out % nlon_in == 0``.
    ``theta_cutoff_factor`` is a geodesic cap on the OUTPUT grid; the latent K/V
    spacing is ~``H_out / h`` output rings, so pick a factor at least as large as
    the up-sampling ratio (~``scale_factor``) so every fine query reaches >= 1
    coarse point.

    Parameters
    ----------
    inp_shape : tuple of int
        Input (latent) grid shape :math:`(h, w)`.
    out_shape : tuple of int
        Output grid shape :math:`(H_{out}, W_{out})`.
    in_chans : int
        Number of input channels.
    out_chans : int
        Number of output channels.
    grid_in : str
        Quadrature grid type of the latent grid.
    grid_out : str
        Quadrature grid type of the output grid.
    num_heads : int
        Number of attention heads.
    theta_cutoff_factor : float
        Neighborhood radius (in output-grid latitude rings) for the upsampling
        attention. Use a value at least as large as the up-sampling ratio.
    qk_norm : bool
        Whether to apply RMSNorm to the query/key projections.
    bias : bool
        Whether the linear projections use a bias.
    attn_optimized_kernel : bool
        Whether to use the optimized CUDA neighborhood-attention kernel.
    upsample_sht : bool, optional, default=False
        Whether to upsample with an SHT round-trip instead of :class:`~torch_harmonics.ResampleS2`.
    attn_dim : int, optional, default=None
        Channel width at which the (full-resolution) attention query runs.
        ``None`` means no bottleneck (``in_chans``).
    pos_embed_max_degree : int, optional, default=None
        Maximum spherical-harmonic degree for the query positional embedding.
    convert_grid_types : bool, optional, default=False
        If ``True`` the decoder also resamples when ``grid_in != grid_out`` even
        though the grid shapes are equal. If ``False`` (legacy behavior) equal
        shapes mean a pointwise projection only, whatever the grid types.

    Forward
    -------
    x : torch.Tensor
        Latent tensor of shape :math:`(B, C_{in}, h, w)`.

    Outputs
    -------
    torch.Tensor
        Decoded tensor of shape :math:`(B, C_{out}, H_{out}, W_{out})`.
    """

    def __init__(
        self,
        inp_shape: Tuple[int, int],
        out_shape: Tuple[int, int],
        in_chans: int,
        out_chans: int,
        grid_in: str,
        grid_out: str,
        num_heads: int,
        theta_cutoff_factor: float,
        qk_norm: bool,
        bias: bool,
        attn_optimized_kernel: bool,
        upsample_sht: bool = False,
        attn_dim: Optional[int] = None,
        pos_embed_max_degree: Optional[int] = None,
        convert_grid_types: bool = False,
    ):
        super().__init__()
        self.inp_shape = tuple(inp_shape)
        self.out_shape = tuple(out_shape)
        self.in_chans = int(in_chans)
        self.out_chans = int(out_chans)
        self._needs_resample = tuple(inp_shape) != tuple(out_shape) or (
            bool(convert_grid_types) and grid_in != grid_out
        )
        # Channel width at which the (full-resolution) attention query runs.
        # ``None`` -> in_chans (no bottleneck). When set smaller, a cheap 1x1 conv
        # at the LATENT grid reduces in_chans -> attn_dim before the attnup, and
        # the final projection maps attn_dim -> out_chans.
        self.attn_dim = int(attn_dim) if attn_dim else self.in_chans
        if self._needs_resample and self.attn_dim % num_heads != 0:
            raise ValueError(
                f"_S2AttDecoder: attn_dim ({self.attn_dim}) must be divisible by "
                f"num_heads ({num_heads})."
            )

        # Optional channel bottleneck at the cheap latent grid (Identity when off).
        if self.attn_dim != self.in_chans:
            self.reduce = nn.Conv2d(
                self.in_chans, self.attn_dim, kernel_size=1, bias=bias
            )
            nn.init.normal_(
                self.reduce.weight, std=math.sqrt(2.0 / max(1, self.in_chans))
            )
            if bias:
                nn.init.zeros_(self.reduce.bias)
        else:
            self.reduce = nn.Identity()

        # The upsample, positional-embedding query and cross-resolution attention
        # only exist when the decoder actually changes resolution. When
        # inp_shape == out_shape the decoder degenerates to the pointwise
        # projection (mirrors the encoder).
        if self._needs_resample:
            # Bilinear-spherical (or SHT) upsample latent -> output grid: both the
            # residual base and the source of the attention query.
            if upsample_sht:
                sht = th.RealSHT(*inp_shape, grid=grid_in).float()
                isht = th.InverseRealSHT(
                    *out_shape,
                    lmax=sht.lmax,
                    mmax=sht.mmax,
                    grid=grid_out,
                ).float()
                self.upsample = nn.Sequential(sht, isht)
            else:
                self.upsample = th.ResampleS2(
                    *inp_shape, *out_shape, grid_in=grid_in, grid_out=grid_out
                )

            # Position-aware query on the OUTPUT grid (non-persistent buffer, not
            # in the state dict; recomputed for whatever grid is requested).
            self.pos_embed: Optional[nn.Module] = _SpectralPositionEmbedding(
                out_shape,
                self.attn_dim,
                grid_out,
                max_degree=pos_embed_max_degree,
            )

            # Cross-resolution UPSAMPLING attention: K/V at the latent (inp_shape),
            # Q at the output (out_shape). Requires nlon_out % nlon_in == 0.
            theta_cutoff = _neighborhood_radius_rad(out_shape[0], theta_cutoff_factor)
            self.attn: Optional[nn.Module] = th.NeighborhoodAttentionS2(
                in_channels=self.attn_dim,
                in_shape=inp_shape,
                out_shape=out_shape,
                grid_in=grid_in,
                grid_out=grid_out,
                num_heads=num_heads,
                theta_cutoff=theta_cutoff,
                use_qknorm=qk_norm,
                bias=bias,
                out_channels=self.attn_dim,
                optimized_kernel=attn_optimized_kernel,
            )
        else:
            self.upsample = nn.Identity()
            self.pos_embed = None
            self.attn = None

        self.project = nn.Conv2d(self.attn_dim, out_chans, kernel_size=1, bias=bias)
        nn.init.normal_(self.project.weight, std=math.sqrt(2.0 / max(1, self.attn_dim)))
        if bias:
            nn.init.zeros_(self.project.bias)

    def forward(
        self, x: Float[torch.Tensor, "batch in_chans lat lon"]
    ) -> Float[torch.Tensor, "batch out_chans out_lat out_lon"]:
        r"""Decode the latent tensor onto the output grid."""
        if not torch.compiler.is_compiling():
            _check_bchw(x, self.in_chans, self.inp_shape)
        x = self.reduce(x)  # (B, attn_dim, h, w)
        if not self._needs_resample:
            # No resolution change: pointwise channel projection only.
            return self.project(x)
        dtype = x.dtype
        with amp.autocast(device_type=x.device.type, enabled=False):
            kv = x.float()  # (B, attn_dim, h, w)
            base = self.upsample(kv)  # (B, attn_dim, H, W)
            q = self.pos_embed(base)  # base + PE (position-aware query)
            delta = self.attn(q, key=kv, value=kv)  # (B, attn_dim, H, W)
            x = (base + delta).to(dtype)  # residual on the bilinear base
        return self.project(x)  # (B, out_chans, H, W)


# -----------------------------------------------------------------------------
# Positional embeddings
# -----------------------------------------------------------------------------


class _SpectralPositionEmbedding(nn.Module):
    r"""Spherical-harmonic positional embedding (channel-wise basis function).

    Each channel is one real spherical harmonic on the ``(h, w)`` grid,
    normalised to unit max amplitude. Cheap, deterministic, and well-suited to
    spherical transformer pretraining.

    Degree coverage (``max_degree``):

    - ``None`` (default): channel ``i`` is the ``i``-th harmonic in the standard
      ``(l, m)`` enumeration, so for ``num_chans`` channels the degree only
      reaches ``l ~ floor(sqrt(num_chans))`` (low-frequency only).
    - integer: spread ``num_chans`` harmonics evenly (in enumeration index) over
      degrees ``0 .. max_degree`` (clamped to the grid bandlimit), so the
      embedding carries high-frequency components able to resolve fine position
      differences while still including the smooth low-degree modes.

    Parameters
    ----------
    grid_shape : tuple of int
        Grid shape :math:`(h, w)` the embedding is defined on.
    num_chans : int
        Number of channels (one harmonic per channel).
    grid : str
        Quadrature grid type.
    max_degree : int, optional, default=None
        Maximum spherical-harmonic degree to spread the channels over.

    Forward
    -------
    x : torch.Tensor
        Tensor of shape :math:`(B, C, h, w)` where ``C`` is ``num_chans`` and
        :math:`(h, w)` is ``grid_shape``.

    Outputs
    -------
    torch.Tensor
        ``x`` plus the positional embedding, of shape :math:`(B, C, h, w)`.
    """

    def __init__(
        self,
        grid_shape: Tuple[int, int],
        num_chans: int,
        grid: str,
        max_degree: Optional[int] = None,
    ):
        super().__init__()
        H, W = int(grid_shape[0]), int(grid_shape[1])
        self.grid_shape = (H, W)
        self.num_chans = int(num_chans)
        isht = th.InverseRealSHT(nlat=H, nlon=W, grid=grid)

        # Build the list of (l, m) harmonics assigned to each channel.
        if max_degree is None:
            # The first ``num_chans`` harmonics (all low-degree).
            pairs = []
            for i in range(num_chans):
                ell = math.floor(math.sqrt(i))
                m = i - ell * ell - ell
                pairs.append((ell, m))
        else:
            # Spread across degrees 0..L (clamped to the grid bandlimit), so
            # high-frequency harmonics are included for sharp localisation.
            L = max(0, min(int(max_degree), int(isht.lmax) - 1))
            all_pairs = [
                (ell, m)
                for ell in range(L + 1)
                for m in range(-ell, ell + 1)
                if abs(m) < int(isht.mmax)
            ]
            if len(all_pairs) >= num_chans:
                idx = (
                    torch.linspace(0, len(all_pairs) - 1, num_chans)
                    .round()
                    .long()
                    .tolist()
                )
                pairs = [all_pairs[j] for j in idx]
            else:
                # Fewer harmonics than channels (tiny grids): cycle through.
                pairs = [all_pairs[j % len(all_pairs)] for j in range(num_chans)]

        with torch.no_grad():
            pos_freq = torch.zeros(
                1, num_chans, isht.lmax, isht.mmax, dtype=torch.complex64
            )
            for i, (ell, m) in enumerate(pairs):
                # Guard against out-of-range indices on small grids.
                if ell >= isht.lmax or abs(m) >= isht.mmax:
                    continue
                if m < 0:
                    pos_freq[0, i, ell, -m] = 1.0j
                else:
                    pos_freq[0, i, ell, m] = 1.0
            pos_embed = isht(pos_freq)
            pos_embed = pos_embed / (
                pos_embed.abs().amax(dim=(-1, -2), keepdim=True) + 1.0e-8
            )
        self.register_buffer("position_embeddings", pos_embed.float(), persistent=False)

    def forward(
        self, x: Float[torch.Tensor, "batch channels lat lon"]
    ) -> Float[torch.Tensor, "batch channels lat lon"]:
        r"""Add the (broadcast) positional embedding to ``x``."""
        if not torch.compiler.is_compiling():
            _check_bchw(x, self.num_chans, self.grid_shape)
        return x + self.position_embeddings


def _build_pos_embedding(
    kind: str,
    grid_shape: Tuple[int, int],
    num_chans: int,
    grid: str,
    max_degree: Optional[int] = None,
) -> nn.Module:
    r"""Build the positional-embedding module selected by ``kind``.

    Parameters
    ----------
    kind : str
        One of ``"none"`` or ``"spectral"``.
    grid_shape : tuple of int
        Grid shape :math:`(h, w)`.
    num_chans : int
        Number of channels.
    grid : str
        Quadrature grid type (used by the spectral embedding).
    max_degree : int, optional, default=None
        Maximum spherical-harmonic degree for the spectral embedding.

    Returns
    -------
    nn.Module
        The positional-embedding module (or ``nn.Identity`` for ``"none"``).
    """
    kind = (kind or "none").lower()
    if kind == "none":
        return nn.Identity()
    if kind == "spectral":
        return _SpectralPositionEmbedding(
            grid_shape, num_chans, grid, max_degree=max_degree
        )
    raise ValueError(f"Unknown pos_embed='{kind}'. Supported: 'none', 'spectral'.")


# -----------------------------------------------------------------------------
# Spherical transformer block
# -----------------------------------------------------------------------------


def _make_norm(kind: str, num_chans: int) -> nn.Module:
    r"""Build the normalization module selected by ``kind``.

    Parameters
    ----------
    kind : str
        One of ``"none"``, ``"layer_norm"``, ``"instance_norm"``.
    num_chans : int
        Number of channels to normalize over.

    Returns
    -------
    nn.Module
        The normalization module (or ``nn.Identity`` for ``"none"``).
    """
    kind = (kind or "none").lower()
    if kind == "none":
        return nn.Identity()
    if kind == "layer_norm":
        # GroupNorm with one group, i.e. normalization over channels AND space
        # jointly, per sample. NOT the same as a LayerNorm applied over channels at
        # each location, which would rescale every pixel to the same magnitude and
        # erase the field's spatial contrast; here a quiet region stays quiet in the
        # hidden state.
        return nn.GroupNorm(num_groups=1, num_channels=num_chans, eps=1e-6, affine=True)
    if kind == "instance_norm":
        return nn.InstanceNorm2d(
            num_features=num_chans, eps=1e-6, affine=True, track_running_stats=False
        )
    raise ValueError(
        f"Unknown normalization_layer='{kind}'. Supported: 'none', 'layer_norm', 'instance_norm'."
    )


class _SphericalTransformerBlock(nn.Module):
    r"""Pre-norm spherical transformer block.

    The spatial mixer (attention) keeps the channel count constant at
    ``in_chans``, and the MLP is the component that changes channels
    (``in_chans -> out_chans``). When ``in_chans != out_chans`` the MLP residual
    is disabled (there is no channel-matching identity path).

    Order of operations:

    .. code-block:: text

        residual = x
        x = norm0(x)
        x = self_attn(x)               # in_chans -> in_chans
        x = residual + drop_path(x)
        residual = x
        x = norm1(x)
        x = mlp(x)                     # in_chans -> out_chans
        x = residual + drop_path(x)    # only if in_chans == out_chans

    Parameters
    ----------
    in_shape : tuple of int
        Grid shape :math:`(h, w)` the block operates on.
    grid : str
        Quadrature grid type.
    in_chans : int
        Number of input channels (must be divisible by ``num_heads``).
    out_chans : int
        Number of output channels.
    num_heads : int
        Number of attention heads.
    attention_mode : {"neighborhood", "global"}, optional, default="neighborhood"
        Either ``"neighborhood"`` (local geodesic-cap attention) or ``"global"``
        (full quadrature-weighted attention).
    attn_theta_cutoff : float, optional, default=None
        Neighborhood radius in radians (only used for ``"neighborhood"``).
    mlp_ratio : float, optional, default=2.0
        Ratio of the MLP hidden dimension to ``in_chans``.
    mlp_drop_rate : float, optional, default=0.0
        Dropout rate inside the MLP.
    attn_drop_rate : float, optional, default=0.0
        Dropout rate inside the global-attention softmax (no-op for neighborhood).
    path_drop_rate : float, optional, default=0.0
        Stochastic-depth (drop-path) rate.
    act_layer : Callable[[], nn.Module], optional, default=nn.GELU
        Activation layer constructor taking no arguments and returning the
        activation module; see :class:`~physicsnemo.experimental.models.s2transformer.layers._ChannelMLP`
        for the callback signature.
    normalization_layer : {"none", "layer_norm", "instance_norm"}, optional, default="layer_norm"
        One of ``"none"``, ``"layer_norm"``, ``"instance_norm"``.
    bias : bool, optional, default=True
        Whether the linear projections use a bias.
    use_mlp : bool, optional, default=True
        Whether to include the MLP sublayer. If ``False``, ``in_chans`` must
        equal ``out_chans``.
    qk_norm : bool, optional, default=False
        Whether to apply RMSNorm to the query/key projections.
    attn_optimized_kernel : bool, optional, default=True
        Whether to use the optimized CUDA neighborhood-attention kernel.
    checkpointing_level : int, optional, default=0
        Activation-checkpointing aggressiveness (``>= 2`` checkpoints the MLP).

    Forward
    -------
    x : torch.Tensor
        Input tensor of shape :math:`(B, C_{in}, h, w)`.
    qk_pos_embed : torch.Tensor, optional, default=None
        Positional embedding of shape :math:`(1, C_{in}, h, w)` added to the
        attention queries and keys only. ``None`` attends on ``x`` directly.

    Outputs
    -------
    torch.Tensor
        Output tensor of shape :math:`(B, C_{out}, h, w)`.
    """

    def __init__(
        self,
        in_shape: Tuple[int, int],
        grid: str,
        in_chans: int,
        out_chans: int,
        num_heads: int,
        attention_mode: Literal["neighborhood", "global"] = "neighborhood",
        attn_theta_cutoff: Optional[float] = None,
        mlp_ratio: float = 2.0,
        mlp_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        path_drop_rate: float = 0.0,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        normalization_layer: Literal[
            "none", "layer_norm", "instance_norm"
        ] = "layer_norm",
        bias: bool = True,
        use_mlp: bool = True,
        qk_norm: bool = False,
        attn_optimized_kernel: bool = True,
        checkpointing_level: int = 0,
    ):
        super().__init__()

        if in_chans % num_heads != 0:
            raise ValueError(
                f"_SphericalTransformerBlock: in_chans ({in_chans}) must be "
                f"divisible by num_heads ({num_heads})."
            )

        self.in_shape = tuple(in_shape)
        self.in_chans = int(in_chans)
        self.out_chans = int(out_chans)
        self.attention_mode = attention_mode
        self.checkpointing_level = int(checkpointing_level)

        self.norm0 = _make_norm(normalization_layer, in_chans)
        if attention_mode == "neighborhood":
            self.self_attn = th.NeighborhoodAttentionS2(
                in_channels=in_chans,
                in_shape=in_shape,
                out_shape=in_shape,
                grid_in=grid,
                grid_out=grid,
                num_heads=num_heads,
                theta_cutoff=attn_theta_cutoff,
                use_qknorm=qk_norm,
                bias=bias,
                out_channels=in_chans,
                optimized_kernel=attn_optimized_kernel,
            )
        elif attention_mode == "global":
            self.self_attn = th.AttentionS2(
                in_channels=in_chans,
                num_heads=num_heads,
                in_shape=in_shape,
                out_shape=in_shape,
                grid_in=grid,
                grid_out=grid,
                use_qknorm=qk_norm,
                bias=bias,
                out_channels=in_chans,
                drop_rate=attn_drop_rate,
            )
        else:
            raise ValueError(
                f"Unknown attention_mode='{attention_mode}'. Supported: 'neighborhood', 'global'."
            )
        self.drop_path0 = (
            DropPath(path_drop_rate) if path_drop_rate > 0.0 else nn.Identity()
        )

        self.norm1 = _make_norm(normalization_layer, in_chans)
        if use_mlp:
            self.mlp = _ChannelMLP(
                in_features=in_chans,
                out_features=out_chans,
                hidden_features=int(in_chans * mlp_ratio),
                act_layer=act_layer,
                drop_rate=mlp_drop_rate,
                drop_type="features",
                checkpointing=(self.checkpointing_level >= 2),
            )
        else:
            self.mlp = None
            if in_chans != out_chans:
                raise ValueError(
                    f"_SphericalTransformerBlock: use_mlp=False requires "
                    f"in_chans ({in_chans}) == out_chans ({out_chans}); "
                    f"with no MLP there is no channel-changing path."
                )
        self.drop_path1 = (
            DropPath(path_drop_rate) if path_drop_rate > 0.0 else nn.Identity()
        )

        # A channel-changing MLP cannot share the residual stream, so the MLP
        # residual is only applied when in_chans == out_chans.
        self._mlp_residual = self.in_chans == self.out_chans

    def _attn_forward(
        self,
        x: torch.Tensor,
        qk_pos_embed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Both AttentionS2 and NeighborhoodAttentionS2 manage mixed precision
        # internally: the optimized neighborhood kernel registers an AutocastCUDA
        # dispatch that follows the active autocast dtype (and the torch fallback
        # upcasts q/k/v to fp32), so no manual autocast guard is needed here.
        if qk_pos_embed is None:
            return self.self_attn(x)

        # Position enters each layer through Q/K only. Values and the residual
        # stream remain pure content. The attention module applies its learned
        # Q/K/V projections and optional QK normalization afterward.
        qk = x + qk_pos_embed.to(device=x.device, dtype=x.dtype)
        return self.self_attn(qk, qk, x)

    def forward(
        self,
        x: Float[torch.Tensor, "batch in_chans lat lon"],
        qk_pos_embed: Optional[Float[torch.Tensor, "1 in_chans lat lon"]] = None,
    ) -> Float[torch.Tensor, "batch out_chans lat lon"]:
        r"""Apply the pre-norm attention and MLP sublayers."""
        if not torch.compiler.is_compiling():
            _check_bchw(x, self.in_chans, self.in_shape)
            if qk_pos_embed is not None:
                _check_bchw(qk_pos_embed, self.in_chans, self.in_shape, "qk_pos_embed")
        residual = x
        h = self.norm0(x)
        h = self._attn_forward(h, qk_pos_embed)
        x = residual + self.drop_path0(h)

        if self.mlp is not None:
            residual = x
            h = self.norm1(x)
            h = self.mlp(h)
            h = self.drop_path1(h)
            x = residual + h if self._mlp_residual else h
        return x
