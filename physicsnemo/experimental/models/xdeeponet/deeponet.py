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

"""Core xDeepONet architectures for 2D and 3D operator learning.

The xDeepONet family extends the original DeepONet with eight variants
that cover both single-input and multi-input operator learning, including
the Temporal Neural Operator (TNO) for autoregressive temporal bundling:

- ``deeponet``           — basic DeepONet (MLP branch).
- ``u_deeponet``         — UNet-enhanced spatial branch.
- ``fourier_deeponet``   — spectral (Fourier) spatial branch.
- ``conv_deeponet``      — plain convolutional spatial branch.
- ``hybrid_deeponet``    — Fourier + UNet + Conv spatial branch.
- ``mionet``             — two-branch multi-input operator network.
- ``fourier_mionet``     — MIONet with a Fourier spatial branch.
- ``tno``                — Temporal Neural Operator (branch2 = previous
  solution, autoregressive only).

The core :class:`DeepONet` class is dimension-generic: pass
``dimension=2`` for 2D spatial inputs ``(B, H, W, C)`` and ``dimension=3``
for 3D volumetric inputs ``(B, X, Y, Z, C)``.  Construction is the same
in both cases — a primary branch (``branch1``), an optional secondary
branch (``branch2`` for MIONet/TNO), a coordinate trunk, and a decoder —
with per-dimension primitives dispatched internally through a small
lookup table (see :data:`SpatialBranch._DIM_LAYERS` and ``_DIM_DEFAULTS``
in this module).

References
----------
- Lu, L. et al. (2021). "Learning nonlinear operators via DeepONet."
  *Nature Machine Intelligence*, 3, 218-229.
- Jin, P., Meng, S. & Lu, L. (2022). "MIONet: Learning multiple-input
  operators via tensor product." *SIAM J. Sci. Comp.*, 44(6), A3490-A3514.
- Diab, W. & Al Kobaisi, M. (2024). "U-DeepONet: U-Net enhanced deep
  operator network for geologic carbon sequestration."
  *Scientific Reports*, 14, 21298.
- Zhu, M. et al. (2023). "Fourier-DeepONet: Fourier-enhanced deep operator
  networks for full waveform inversion." arXiv:2305.17289.
- Diab, W. & Al Kobaisi, M. (2025). "Temporal neural operator for modeling
  time-dependent physical phenomena." *Scientific Reports*, 15.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Literal, get_args

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from physicsnemo.core.meta import ModelMetaData
from physicsnemo.core.module import Module
from physicsnemo.experimental.models.xdeeponet._padding import (
    compute_minimum_right_padding,
    compute_right_pad_to_multiple,
    pad_spatial_right,
)
from physicsnemo.experimental.models.xdeeponet.branches import SpatialBranch
from physicsnemo.models.mlp import FullyConnected
from physicsnemo.nn import Conv2dFCLayer, Conv3dFCLayer, get_activation

# Type alias for the enumerated ``decoder_type`` parameter.  Annotating
# with ``Literal`` rather than bare ``str`` lets static type checkers
# and IDEs flag unknown values at the call site; the runtime
# ``.lower()`` normalization and ``ValueError`` guard below remain in
# place so mixed-case strings still flow through (Python does not
# enforce ``Literal`` at runtime).
_DecoderTypeStr = Literal["mlp", "conv", "temporal_projection"]

# Supported decoder types -- runtime view of the ``_DecoderTypeStr``
# alias.  Used by ``DeepONet.__init__`` to reject unknown decoder
# types at the API boundary instead of deferring to ``_build_decoder``
# and raising cryptically from deep inside construction.
_VALID_DECODER_TYPES = frozenset(get_args(_DecoderTypeStr))


@dataclass
class _DeepONetMetaData(ModelMetaData):
    """PhysicsNeMo model metadata for :class:`DeepONet`."""


# Per-dimension defaults referenced by the class docstring (input
# channels / modes defaults that users can copy into their own branch
# construction).  See ``branches._DIM_LAYERS`` for the matching
# per-dimension layer-class lookup table.
_DIM_DEFAULTS: dict[int, dict] = {
    2: {
        "default_in_channels": 12,
        "default_modes": (12, 12),
        "ConvNdFC": "Conv2dFCLayer",
    },
    3: {
        "default_in_channels": 11,
        "default_modes": (10, 10, 8),
        "ConvNdFC": "Conv3dFCLayer",
    },
}


# ---------------------------------------------------------------------------
# 2D DeepONet
# ---------------------------------------------------------------------------


class DeepONet(Module):
    r"""Dimension-generic xDeepONet core architecture for operator learning.

    Combines a primary spatial/MLP branch, an optional secondary branch
    (for MIONet/TNO variants), a coordinate trunk, and a decoder.  The
    branch outputs and trunk are combined via Hadamard product and then
    projected to the output by the decoder.

    The same class handles 2D inputs ``(B, H, W, C)`` and 3D inputs
    ``(B, X, Y, Z, C)``; the spatial dimensionality is selected through
    the :attr:`dimension` constructor argument and the per-dimension
    primitives (``SpectralConv*d``, ``Conv*dFCLayer``, ``Adaptive*Pool*d``,
    UNet adapters) are dispatched internally.

    Parameters
    ----------
    branch1 : torch.nn.Module
        Primary branch.  Spatial branches must be a :class:`SpatialBranch`
        instance (or subclass) and produce a channels-last output of shape
        :math:`(B, *spatial, \text{width})`.  Any other module is treated
        as an MLP branch and must consume a 2D input :math:`(B, D_{in})`
        and produce a 2D output :math:`(B, \text{width})`.
    trunk : torch.nn.Module, optional
        Trunk MLP.  Takes coordinate queries of shape :math:`(T, D_{in})`
        and produces :math:`(T, \text{width})`.  Set to ``None`` to build
        a trunkless operator (the branch output is fed directly to the
        decoder, skipping the branch-trunk Hadamard product).  This is
        the xFNO operator shape and is the recommended entry point for
        Fourier-only operators that don't need coordinate queries.
    branch2 : torch.nn.Module, optional
        Secondary branch for trunked MIONet / TNO variants. A spatial primary branch
        accepts a matching grid or a global vector per batch member. A global
        primary branch requires a global secondary branch.
    dimension : Literal[2, 3], optional
        Spatial dimensionality of the inputs.  Must be ``2`` (default) or
        ``3``.
    width : int, optional
        Latent width.  Must match the output channel dim of ``branch1``,
        ``branch2`` (if any), and (when present) ``trunk``.
    out_channels : int, optional, default=1
        Number of output channels. The decoder maps the latent width to this
        size along the trailing axis.
    squeeze_unit_channel : bool, optional, default=False
        Omit the trailing channel axis when predicting a single field. Batch,
        spatial and query axes retain their dimensions.
    decoder_type : Literal["mlp", "conv", "temporal_projection"], optional
        Decoder choice: ``"mlp"`` queries the trunk at each target
        timestep and applies an MLP decoder; ``"conv"`` uses a
        convolutional decoder; ``"temporal_projection"`` queries the
        trunk once and projects the combined latent to K timesteps via a
        learned linear head for fast autoregressive bundling.
        ``"temporal_projection"`` requires a trunk.
        Mixed-case strings are accepted at runtime and lowercased.
    decoder_width : int, optional
        Decoder hidden width.
    decoder_layers : int, optional
        Decoder layer count.
    decoder_activation_fn : str, optional
        Activation function name for the decoder.  Resolved at decoder
        construction time via
        :func:`physicsnemo.nn.module.activations.get_activation`; see
        :data:`physicsnemo.nn.module.activations.ACT2FN` for the full
        set of supported names (e.g. ``"relu"``, ``"gelu"``, ``"silu"``,
        ``"tanh"``, ``"sin"``).  Default ``"relu"``.
    output_window : int, optional
        Output window length K for the ``"temporal_projection"`` decoder.
        When supplied the temporal head is constructed at ``__init__``, which
        produces a deterministic ``state_dict`` and makes checkpoint
        round-tripping straightforward.  When omitted,
        :meth:`set_output_window` must be called before the first forward
        pass.
    auto_pad : bool, optional, default=False
        Use the packed-input forward path and crop its predictions to the
        original spatial extent. Default ``False``.
    padding : int or {"auto"}, optional, default=8
        With ``auto_pad=True``, a positive integer sets a right-padding floor
        rounded up to a multiple of eight. Each padded axis also aligns to
        eight. Zero disables spatial padding. Default ``8``.
        Use ``"auto"`` with built-in grid branches for the smallest spatial
        extent supporting their Fourier modes and U-Net pooling stages.
        An axis already meeting those requirements receives zero padding.
        Added cells replicate the boundary values. Fourier transforms then use
        the extended axis as their period. A global secondary branch consumes
        its original vector. In trunkless time-bundling mode the
        spatial rule applies after the time extension described below.
        In training, BatchNorm additionally needs at least two values per
        channel across batch and space wherever it is applied.
    trunk_input : Literal["time", "grid"], optional
        Used by trunked packed-input mode to decide how trunk coordinates
        are extracted from the channel dimension of the packed input.
        ``"time"`` (default) treats the last channel as time;
        ``"grid"`` treats the last :math:`d+1` channels as
        ``(x, y, [z,] t)``.  Ignored in trunkless mode.
    time_modes : int, optional
        Enables xFNO-style time-axis autoregressive bundling.  Only
        meaningful in **trunkless packed-input mode** (``trunk=None``
        and ``auto_pad=True``). When ``target_times`` has length
        :math:`K \ne T_{in}`, the last spatial axis is treated as the time
        axis and replicate-padded to
        :math:`\max(T_{in} + K, 2 \cdot \texttt{time\_modes})` before the
        branch runs, then cropped to the K future steps.  Must equal
        the Fourier-modes count along the time axis of the branch.

    query_layout : Literal["aligned_grid", "independent"], optional, default=None
        Select batch-specific space-time queries for a grid-input trunk.
        Use ``"aligned_grid"`` with a spatial branch or ``"independent"``
        with an MLP branch. The default uses shared queries.

    Forward
    -------
    *args : torch.Tensor
        With shared queries and a trunk, call ``model(x_branch1, x_time)`` for
        separate inputs. With an explicit layout, call
        ``model(x, query_coordinates=coords)`` with one primary branch input.
        In packed mode (``auto_pad=True``), call ``model(x)`` with shape
        :math:`(B, S_1, \ldots, S_d, T, C)` with a trunk or
        :math:`(B, S_1, \ldots, S_d, C)` without one. In trunkless core
        mode (``auto_pad=False``), ``model(x)`` accepts a spatial field or a
        feature vector of shape :math:`(B, D)`.
    x_branch2 : torch.Tensor, optional
        Required when a second branch is configured. Pass it by keyword with
        an explicit layout. For shared queries with a trunk, it may also be
        the final positional argument.
    target_times : torch.Tensor, optional
        Available only in packed mode with ``query_layout=None``. With a trunk,
        supplies shared query times.
        Without a trunk, requires ``time_modes``. Only its length :math:`K`
        is used. When :math:`K = T_{in}`, the output covers the original time
        axis. Otherwise it covers the next :math:`K` steps.

    query_coordinates : torch.Tensor, optional
        Required for an explicit layout. Supply finite coordinates on the
        primary input's device and with its floating-point dtype, in caller-defined
        units with the spatial axes first and time last. For ``"aligned_grid"``,
        use :math:`(B, S_1, \ldots, S_d, Q, d+1)` on the original unpadded
        grid. Each cell uses its own branch features. In packed mode its
        first input time slice supplies those features. For ``"independent"``,
        use :math:`(B, Q, d+1)`. Both layouts require :math:`Q > 0`.

    Outputs
    -------
    torch.Tensor
        For shared queries with a trunk, a spatial branch returns a tensor of shape
        :math:`(B, S_1, \ldots, S_d, T, C_{out})` and a vector branch returns
        :math:`(B, T, C_{out})`. For spatial temporal projection, :math:`T` is
        the configured output window. Without a trunk, a spatial branch returns
        :math:`(B, S_1, \ldots, S_d, C_{out})` and a core MLP branch returns
        :math:`(B, C_{out})`. In packed time-extension mode the last spatial
        axis holds the requested steps.

        With explicit queries, the MLP decoder retains the query axes and
        appends :math:`C_{out}`. The spatial convolutional decoder does the
        same for an aligned grid. For temporal projection on an aligned grid,
        supply one reference query per cell (:math:`Q=1`) to get shape
        :math:`(B, S_1, \ldots, S_d, K, C_{out})`. Independent temporal
        projection returns :math:`(B, Q, K, C_{out})`. In both cases,
        :math:`K` is the output window.

        With ``squeeze_unit_channel=True`` and :math:`C_{out}=1`, every layout
        omits only the final channel axis.

    Notes
    -----
    The :class:`SpatialBranch` ``in_channels`` defaults to ``12`` for
    ``dimension=2`` and ``11`` for ``dimension=3``; default Fourier modes
    are ``(12, 12)`` and ``(10, 10, 8)`` respectively.

    Examples
    --------
    2D U-DeepONet (trunked):

    >>> import torch
    >>> from physicsnemo.experimental.models.xdeeponet import DeepONet, SpatialBranch
    >>> from physicsnemo.models.mlp import FullyConnected
    >>> branch1 = SpatialBranch(
    ...     dimension=2, in_channels=5, width=64,
    ...     num_unet_layers=1, kernel_size=3, activation_fn="tanh",
    ... )
    >>> trunk = FullyConnected(
    ...     in_features=1, layer_size=64, out_features=64,
    ...     num_layers=4, activation_fn="sin",
    ... )
    >>> model = DeepONet(
    ...     branch1=branch1, trunk=trunk,
    ...     dimension=2, width=64, out_channels=1,
    ...     decoder_type="mlp", decoder_width=64, decoder_layers=2,
    ... )
    >>> x_branch = torch.randn(2, 32, 32, 5)
    >>> x_time = torch.linspace(0, 1, 3).unsqueeze(-1)
    >>> out = model(x_branch, x_time)                  # (2, 32, 32, 3, 1)

    3D U-FNO (trunkless, packed input with auto_pad + time-axis-extend):

    >>> branch1 = SpatialBranch(
    ...     dimension=3, in_channels=2, width=32,
    ...     num_fourier_layers=4, num_unet_layers=0,
    ...     modes1=12, modes2=12, modes3=8,
    ...     coord_features=True,
    ... )
    >>> model = DeepONet(
    ...     branch1=branch1, trunk=None,
    ...     dimension=3, width=32, out_channels=1,
    ...     decoder_type="mlp", decoder_width=32, decoder_layers=2,
    ...     auto_pad=True, padding=8,
    ...     time_modes=8,                              # enables time-extend
    ... )
    >>> x = torch.randn(1, 32, 32, 4, 2)               # (B, H, W, T_in=4, C)
    >>> y = model(x)                                    # (1, 32, 32, 4, 1) -- predict same length
    >>> t_future = torch.linspace(0.5, 1.0, 6)         # K=6 future steps
    >>> y_future = model(x, target_times=t_future)     # (1, 32, 32, 6, 1)
    """

    def __init__(
        self,
        branch1: nn.Module,
        *,
        trunk: nn.Module | None = None,
        branch2: nn.Module | None = None,
        dimension: Literal[2, 3] = 2,
        width: int = 64,
        out_channels: int = 1,
        squeeze_unit_channel: bool = False,
        decoder_type: _DecoderTypeStr = "mlp",
        decoder_width: int = 128,
        decoder_layers: int = 2,
        decoder_activation_fn: str = "relu",
        output_window: int | None = None,
        auto_pad: bool = False,
        padding: int | Literal["auto"] = 8,
        trunk_input: Literal["time", "grid"] = "time",
        time_modes: int | None = None,
        query_layout: Literal["aligned_grid", "independent"] | None = None,
    ):
        super().__init__(meta=_DeepONetMetaData())

        if dimension not in _DIM_DEFAULTS:
            raise ValueError(
                f"DeepONet only supports dimension=2 or dimension=3, "
                f"got dimension={dimension!r}."
            )
        self.dimension = dimension

        if out_channels < 1:
            raise ValueError(f"out_channels must be >= 1, got {out_channels}.")
        self.out_channels = out_channels
        self.squeeze_unit_channel = squeeze_unit_channel

        decoder_type_lc = decoder_type.lower()
        if decoder_type_lc not in _VALID_DECODER_TYPES:
            raise ValueError(
                f"Unknown decoder_type: {decoder_type!r}. Valid: "
                f"{sorted(_VALID_DECODER_TYPES)}."
            )
        self.decoder_type = decoder_type_lc
        self.decoder_activation_fn = decoder_activation_fn

        if trunk_input not in ("time", "grid"):
            raise ValueError(
                f"trunk_input must be 'time' or 'grid', got {trunk_input!r}."
            )
        self.trunk_input = trunk_input

        self.auto_pad = auto_pad
        self._automatic_padding_contract = None
        if padding == "auto":
            if not auto_pad:
                raise ValueError("padding='auto' requires a packed spatial grid path")
            requirements = []
            for name, branch in (("branch1", branch1), ("branch2", branch2)):
                if name == "branch2" and not isinstance(branch, SpatialBranch):
                    # A global vector places no constraints on the spatial grid.
                    continue
                if type(branch) is not SpatialBranch:
                    raise ValueError(
                        "padding='auto' requires built-in grid SpatialBranch modules"
                    )
                if branch.dimension != dimension:
                    raise ValueError(
                        "automatic padding branch dimension must match the model"
                    )
                requirements.append(
                    {"name": name, **branch.automatic_padding_requirements()}
                )
            self._automatic_padding_contract = {
                "version": 1,
                "policy": "minimum_grid_v1",
                "branches": requirements,
                "alignment": [
                    math.lcm(*(r["alignment"][axis] for r in requirements))
                    for axis in range(dimension)
                ],
                "minimum_shape": [
                    max(r["minimum_shape"][axis] for r in requirements)
                    for axis in range(dimension)
                ],
            }
            self.padding = "auto"
        else:
            if isinstance(padding, str):
                raise ValueError("padding must be a non-negative integer or 'auto'")
            if padding < 0:
                raise ValueError(f"padding must be non-negative, got {padding}.")
            # Preserve historical numeric rounding and packed-input behavior.
            self.padding = ((padding + 7) // 8) * 8 if padding % 8 != 0 else padding

        # Time-axis-extend: when set together with ``trunk=None`` and
        # ``auto_pad=True``, the packed-input forward path interprets the
        # last spatial axis as the time axis.  Given ``target_times`` of
        # length ``K`` it right-replicate-pads that axis to at least
        # ``max(T_in + K, 2 * time_modes)`` before running the branch,
        # then crops the output to the predicted ``K`` future steps.
        # Only meaningful in trunkless packed mode.
        if time_modes is not None and trunk is not None:
            raise ValueError(
                "time_modes is only meaningful when trunk is None "
                "(xFNO-style trunkless operators).  Drop time_modes, or "
                "set trunk=None."
            )
        if time_modes is not None and not auto_pad:
            raise ValueError(
                "time_modes requires auto_pad=True; the time-axis-extend "
                "feature is part of the packed-input forward path."
            )
        if time_modes is not None and time_modes < 1:
            raise ValueError(f"time_modes must be >= 1, got {time_modes}.")
        self.time_modes = time_modes

        self.width = width

        # Cached forward-time permute / ndim values; computed once at
        # construction so the forward path can stay dimension-agnostic
        # without rebuilding tuples on every call (and so torch.compile
        # sees them as Python constants per model instance).
        self._spatial_branch_ndim = dimension + 2
        self._spatial_axes = tuple(range(2, dimension + 2))
        # Trunked-mode permutes: ``combined`` has rank ``dimension + 3``
        # ``(B, T, *spatial, channels)``.
        self._mlp_decoder_permute = (0, *self._spatial_axes, 1, dimension + 2)
        self._conv_decoder_in_permute = (0, 1, dimension + 2, *self._spatial_axes)
        self._conv_decoder_out_permute = (
            0,
            *tuple(range(3, dimension + 3)),
            1,
            2,
        )
        # Trunkless-mode permutes: branch output has rank ``dimension + 2``
        # ``(B, *spatial, channels)``; the channel axis is moved to /
        # from position 1 for conv-decoder dispatch.
        self._trunkless_channel_first_permute = (
            0,
            dimension + 1,
            *range(1, dimension + 1),
        )
        self._trunkless_channel_last_permute = (
            0,
            *range(2, dimension + 2),
            1,
        )

        # Detect MLP vs spatial branches via instance check.  This drives
        # both the runtime forward dispatch (different unsqueeze / permute
        # paths for spatial-vs-MLP branch outputs) and the fail-fast
        # validation below.  A non-:class:`SpatialBranch` module is
        # assumed to produce a flat ``(B, width)`` output, matching the
        # MLP-branch shape contract.
        self._branch1_is_mlp = not isinstance(branch1, SpatialBranch)
        self.has_branch2 = branch2 is not None
        self._branch2_is_mlp = self.has_branch2 and not isinstance(
            branch2, SpatialBranch
        )

        self.query_layout = query_layout
        if query_layout is not None:
            if trunk is None or trunk_input != "grid":
                raise ValueError(
                    "An explicit query_layout requires a grid-input trunk."
                )
            expected = "independent" if self._branch1_is_mlp else "aligned_grid"
            if query_layout != expected:
                raise ValueError(
                    f"Expected query_layout={expected!r} for this primary branch."
                )

        # ``temporal_projection`` decoder only makes sense with a trunk
        # (it projects the trunk-queried combined latent to ``K`` output
        # timesteps via a learned linear head).  Without a trunk there is
        # no temporal-query axis to project from.
        if trunk is None and self.decoder_type == "temporal_projection":
            raise ValueError(
                "decoder_type='temporal_projection' requires a trunk; "
                "use decoder_type='mlp' or 'conv' for trunkless operators."
            )

        # A global branch supports temporal projection for independent queries,
        # where each point has its own reference time and predicted window.
        if self._branch1_is_mlp and (
            self.decoder_type == "conv"
            or (self.decoder_type == "temporal_projection" and query_layout is None)
        ):
            raise ValueError(
                f"decoder_type={self.decoder_type!r} is not supported with "
                "MLP branches.  Use decoder_type='mlp', or pass a "
                "SpatialBranch as branch1."
            )

        # Reject mixed (MLP branch1, spatial branch2): forward assumes
        # branch2's output has the same rank as branch1's, otherwise the
        # Hadamard product broadcasts nonsensically or raises a cryptic
        # dim-mismatch error.
        if self.has_branch2 and self._branch1_is_mlp and not self._branch2_is_mlp:
            raise ValueError(
                "When branch1 is an MLP branch, branch2 must also be an "
                "MLP branch (i.e. produce a 2D (B, width) output).  "
                "Swap branch1 and branch2, or pass a SpatialBranch as "
                "branch1."
            )

        # Reject MLP branch + auto_pad: packed-input mode assumes the
        # input has spatial axes to pad and (in trunked mode) a time
        # axis to strip.  MLP branches consume flat ``(B, D_in)`` input
        # and have neither.
        if self._branch1_is_mlp and auto_pad:
            raise ValueError(
                "auto_pad=True requires a SpatialBranch branch1 (the "
                "packed-input forward path operates on spatial dims).  "
                "Use auto_pad=False with an MLP branch."
            )

        # Register submodules.
        self.branch1 = branch1
        if self.has_branch2:
            self.branch2 = branch2
        # ``self.trunk`` is registered unconditionally (None or a module);
        # PyTorch handles None submodule attributes fine.
        self.trunk = trunk

        if self.decoder_type == "temporal_projection":
            self._temporal_projection = True
            self.decoder = self._build_decoder(
                width,
                width,
                decoder_layers,
                decoder_width,
                "mlp",
                decoder_activation_fn,
            )
            # Preferred path: construct the temporal head at __init__ so
            # state_dict keys are deterministic and checkpointing just works.
            # When ``output_window`` is not provided the user must call
            # :meth:`set_output_window` before the first forward pass.
            # The head projects to ``output_window * out_channels`` so a
            # multi-channel output is reshaped at the end.
            if output_window is not None:
                if output_window < 1:
                    raise ValueError(
                        f"output_window must be a positive integer, got {output_window}"
                    )
                self.temporal_head = nn.Linear(self.width, output_window * out_channels)
            else:
                self.temporal_head = None
        else:
            self._temporal_projection = False
            self.decoder = self._build_decoder(
                width,
                out_channels,
                decoder_layers,
                decoder_width,
                self.decoder_type,
                decoder_activation_fn,
            )

    @property
    def padding_contract(self) -> dict | None:
        r"""Get a copy of the spatial requirements recorded at construction.

        Returns
        -------
        dict or None
            Per-branch constraints and their common alignment and minimum size.
            Numeric padding has no automatically derived constraints.
        """
        return copy.deepcopy(self._automatic_padding_contract)

    @property
    def _has_spatial_padding(self) -> bool:
        r"""Check whether to resolve spatial padding for a packed input.

        Returns
        -------
        bool
            True for automatic padding or a positive numeric padding floor.
        """
        return self.auto_pad and (self.padding == "auto" or self.padding > 0)

    def _spatial_right_padding(self, spatial_shape: tuple[int, ...]) -> tuple[int, ...]:
        r"""Resolve one shared extension for every participating grid branch.

        Parameters
        ----------
        spatial_shape : tuple[int, ...]
            Unpadded extent of each spatial axis.

        Returns
        -------
        tuple[int, ...]
            Number of cells to append to each axis.
        """
        if self.padding == "auto":
            contract = self._automatic_padding_contract
            return compute_minimum_right_padding(
                spatial_shape,
                alignment=contract["alignment"],
                minimum_shape=contract["minimum_shape"],
            )
        if not self._has_spatial_padding:
            return (0,) * len(spatial_shape)
        return compute_right_pad_to_multiple(
            spatial_shape,
            multiple=8,
            min_right_pad=self.padding,
        )

    @property
    def has_temporal_projection(self) -> bool:
        """Whether the model was constructed with the temporal-projection
        decoder (``decoder_type="temporal_projection"``).

        Public read-only view of the internal flag; preferred over reaching
        into the private attribute from outside the class.
        """
        return self._temporal_projection

    def set_output_window(self, K: int):
        r"""Create the temporal-projection head for the forecast window.

        Parameters
        ----------
        K : int
            Number of forecast steps produced by a temporal projection.

        Returns
        -------
        None
            For a temporal-projection decoder, sets the output head in place.
        """
        if self._temporal_projection:
            device = next(self.parameters()).device
            self.temporal_head = nn.Linear(self.width, K * self.out_channels).to(device)

    def _build_decoder(
        self,
        width: int,
        out_channels: int,
        num_layers: int,
        hidden_width: int,
        decoder_type: str,
        activation_fn: str,
    ) -> nn.Module:
        # Per-dimension dispatch for the spatial decoder.
        ConvNdFC = Conv2dFCLayer if self.dimension == 2 else Conv3dFCLayer

        if decoder_type == "mlp":
            if num_layers == 0:
                return nn.Linear(width, out_channels)
            return FullyConnected(
                width, hidden_width, out_channels, num_layers, activation_fn
            )

        elif decoder_type == "conv":
            if num_layers == 0:
                return ConvNdFC(width, out_channels)

            layers = []
            in_ch = width
            for _ in range(num_layers):
                layers.extend(
                    [ConvNdFC(in_ch, hidden_width), get_activation(activation_fn)]
                )
                in_ch = hidden_width
            layers.append(ConvNdFC(hidden_width, out_channels))
            return nn.Sequential(*layers)

        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")

    def forward(
        self,
        *args: Float[Tensor, "..."],
        x_branch2: Float[Tensor, "..."] | None = None,
        target_times: Float[Tensor, "..."] | None = None,
        query_coordinates: Float[Tensor, "batch *spatial queries coordinates"]
        | None = None,
    ) -> Float[Tensor, "..."]:
        r"""Evaluate the operator using the layouts documented on :class:`DeepONet`."""
        output = self._dispatch_forward(
            *args,
            x_branch2=x_branch2,
            target_times=target_times,
            query_coordinates=query_coordinates,
        )
        if self.squeeze_unit_channel and self.out_channels == 1:
            return output.squeeze(-1)
        return output

    def _dispatch_forward(
        self,
        *args: Float[Tensor, "..."],
        x_branch2: Float[Tensor, "..."] | None,
        target_times: Float[Tensor, "..."] | None,
        query_coordinates: Float[Tensor, "..."] | None,
    ) -> Float[Tensor, "..."]:
        r"""Evaluate one input convention before applying the output layout.

        Parameters
        ----------
        *args : torch.Tensor
            Positional tensors for the packed or separate inputs described
            in the class's Forward section.
        x_branch2 : torch.Tensor or None
            Secondary branch input when supplied by keyword.
        target_times : torch.Tensor or None
            Shared query times for a packed input with a trunk. In packed trunkless
            mode, the length selects the number of steps when ``time_modes`` is set.
        query_coordinates : torch.Tensor or None
            Batch-specific space-time coordinates for an explicit layout.

        Returns
        -------
        torch.Tensor
            Prediction in the applicable shape from the class's Outputs
            section, including the final :math:`C_{out}` axis.
        """
        if self.query_layout is not None:
            if len(args) != 1 or query_coordinates is None or target_times is not None:
                raise ValueError(
                    "Explicit queries require one branch input and query_coordinates; "
                    "pass x_branch2 by keyword and omit target_times."
                )
            x = args[0]
            if self.has_branch2 != (x_branch2 is not None):
                raise ValueError(
                    "Supply x_branch2 exactly when a secondary branch is configured."
                )
            if not torch.compiler.is_compiling():
                self._validate_query_inputs(x, query_coordinates, x_branch2)
            if self.auto_pad:
                return self._forward_packed(
                    x, x_branch2=x_branch2, query_coordinates=query_coordinates
                )
            return self._forward_core(x, query_coordinates, x_branch2=x_branch2)
        if query_coordinates is not None:
            raise ValueError("query_coordinates requires an explicit query_layout.")

        # Branch on the four (auto_pad, trunk-is-None) combinations.
        if self.auto_pad:
            if self.trunk is None:
                # Trunkless packed mode: ``model(x)`` only.
                if len(args) != 1:
                    raise TypeError(
                        f"In trunkless packed-input mode (auto_pad=True, "
                        f"trunk=None), forward expects exactly 1 positional "
                        f"tensor, got {len(args)}."
                    )
                if x_branch2 is not None:
                    raise TypeError("x_branch2 is not supported in trunkless mode.")
                return self._forward_packed_trunkless(
                    args[0], target_times=target_times
                )

            # Trunked packed mode.
            if len(args) == 1:
                return self._forward_packed(
                    args[0],
                    x_branch2=x_branch2,
                    target_times=target_times,
                )
            if len(args) == 2:
                if x_branch2 is not None:
                    raise TypeError(
                        "x_branch2 supplied both positionally and as a "
                        "keyword argument."
                    )
                return self._forward_packed(
                    args[0],
                    x_branch2=args[1],
                    target_times=target_times,
                )
            raise TypeError(
                f"In trunked packed-input mode (auto_pad=True, trunk!=None), "
                f"forward expects 1 or 2 positional tensors ((x,) or "
                f"(x, x_branch2)), got {len(args)}."
            )

        # Core mode (auto_pad=False).
        if target_times is not None:
            raise TypeError(
                "target_times is only valid in packed-input mode "
                "(construct DeepONet with auto_pad=True)."
            )
        if self.trunk is None:
            # Trunkless core mode: ``model(x)`` only.
            if len(args) != 1:
                raise TypeError(
                    f"In trunkless core mode (auto_pad=False, trunk=None), "
                    f"forward expects exactly 1 positional tensor, got "
                    f"{len(args)}."
                )
            if x_branch2 is not None:
                raise TypeError("x_branch2 is not supported in trunkless mode.")
            return self._forward_core(args[0], None, x_branch2=None)

        # Trunked core mode.
        if len(args) == 2:
            x_branch1, x_time = args
            b2 = x_branch2
        elif len(args) == 3:
            if x_branch2 is not None:
                raise TypeError(
                    "x_branch2 supplied both positionally and as a keyword argument."
                )
            x_branch1, x_time, b2 = args
        else:
            raise TypeError(
                f"In trunked core mode (auto_pad=False, trunk!=None), "
                f"forward expects 2 ((x_branch1, x_time)) or 3 "
                f"((x_branch1, x_time, x_branch2)) positional tensors, "
                f"got {len(args)}."
            )
        return self._forward_core(x_branch1, x_time, x_branch2=b2)

    def _validate_query_inputs(
        self, x: Tensor, coords: Tensor, x_branch2: Tensor | None
    ) -> None:
        r"""Check the original coordinate lattice before packing or broadcasting.

        Parameters
        ----------
        x : torch.Tensor
            Primary branch input, with batch size :math:`B` and spatial axes
            :math:`S_1, \ldots, S_d` for a spatial branch.
        coords : torch.Tensor
            Coordinates of shape :math:`(B, Q, d+1)` or
            :math:`(B, S_1, \ldots, S_d, Q, d+1)`.
        x_branch2 : torch.Tensor or None
            Optional second branch input on the same batch or spatial grid.

        Returns
        -------
        None
            Raises a value error if the inputs violate the query contract.
        """
        independent = self.query_layout == "independent"
        rank = 2 if independent else self._spatial_branch_ndim + int(self.auto_pad)
        if x.ndim != rank or (self.auto_pad and x.shape[-2] == 0):
            layout = "(B, C)" if independent else "(B, *spatial, C)"
            if self.auto_pad:
                layout = "(B, *spatial, T, C) with nonempty history T"
            raise ValueError(
                f"Primary branch: Expected tensor of shape {layout} "
                f"but got tensor of shape {tuple(x.shape)}. Expected rank {rank}."
            )
        prefix = x.shape[:1] if independent else x.shape[: 1 + self.dimension]
        if (
            coords.ndim != len(prefix) + 2
            or coords.shape[:-2] != prefix
            or coords.shape[-1] != self.dimension + 1
            or coords.shape[-2] == 0
        ):
            axes = ", ".join(str(size) for size in prefix)
            raise ValueError(
                f"query_coordinates: Expected tensor of shape ({axes}, Q, {self.dimension + 1}) "
                f"but got tensor of shape {tuple(coords.shape)}. Q must be positive."
            )
        if self._temporal_projection and not independent and coords.shape[-2] != 1:
            raise ValueError(
                f"query_coordinates: Expected tensor of shape {(*prefix, 1, self.dimension + 1)} "
                f"but got tensor of shape {tuple(coords.shape)}. "
                "Temporal projection requires one reference time per cell."
            )
        if (
            coords.device != x.device
            or coords.dtype != x.dtype
            or not coords.is_floating_point()
        ):
            raise ValueError(
                "Expected query_coordinates to match the floating-point branch input "
                f"({x.dtype}, {x.device}), got ({coords.dtype}, {coords.device})."
            )
        finite = torch.isfinite(coords).all()
        message = "query_coordinates must be finite."
        if coords.is_cuda and torch.cuda.is_current_stream_capturing():
            torch._assert_async(finite, message)
        elif not bool(finite):
            raise ValueError(message)

        if x_branch2 is not None:
            self._validate_secondary_input(x, x_branch2)

    def _validate_secondary_input(self, x: Tensor, x_branch2: Tensor) -> None:
        r"""Check the batch and spatial axes before joint evaluation.

        Parameters
        ----------
        x : torch.Tensor
            Vector of shape :math:`(B, C_1)`, spatial field of shape
            :math:`(B, S_1, \ldots, S_d, C_1)` or packed field of shape
            :math:`(B, S_1, \ldots, S_d, T_1, C_1)`.
        x_branch2 : torch.Tensor
            Global vector of shape :math:`(B, C_2)` or a field on the primary
            grid of shape :math:`(B, S_1, \ldots, S_d, C_2)`. Packed mode
            also accepts :math:`(B, S_1, \ldots, S_d, T_2, C_2)` with
            :math:`T_2 > 0`.

        Returns
        -------
        None
            The two inputs can be paired.

        Raises
        ------
        ValueError
            If the batch, spatial axes or packed history are incompatible.
        """
        prefix = x.shape[: self.dimension + 1]
        rank = self._spatial_branch_ndim + int(self.auto_pad)
        if self._branch2_is_mlp:
            if x_branch2.ndim != 2 or x_branch2.shape[0] != x.shape[0]:
                raise ValueError(
                    f"global x_branch2: Expected tensor of shape ({x.shape[0]}, C) "
                    f"but got tensor of shape {tuple(x_branch2.shape)}."
                )
        elif (
            x_branch2.ndim not in (self._spatial_branch_ndim, rank)
            or x_branch2.shape[: len(prefix)] != prefix
            or (
                x_branch2.ndim == self._spatial_branch_ndim + 1
                and x_branch2.shape[-2] == 0
            )
        ):
            axes = ", ".join(str(size) for size in prefix)
            layout = f"({axes}, C)"
            if self.auto_pad:
                layout += f" or ({axes}, T, C) with nonempty history T"
            raise ValueError(
                f"spatial x_branch2: Expected tensor of shape {layout} "
                f"but got tensor of shape {tuple(x_branch2.shape)}."
            )

    def _decode_queries(
        self, coords: Tensor, branch: Tensor, second: Tensor | None
    ) -> Tensor:
        r"""Pair each trunk query with its batch member and, for grids, its cell.

        Parameters
        ----------
        coords : torch.Tensor
            Coordinates with shape :math:`(B, \ldots, Q, d+1)`.
        branch : torch.Tensor
            Primary branch features with shape :math:`(B, \ldots, W)`.
        second : torch.Tensor or None
            Optional features of shape :math:`(B, W)` or the primary branch shape.

        Returns
        -------
        torch.Tensor
            Channel-last predictions at the requested points or forecast windows.
        """
        if not torch.compiler.is_compiling() and branch.shape != (
            *coords.shape[:-2],
            self.width,
        ):
            raise ValueError(
                f"primary branch output: Expected tensor of shape {(*coords.shape[:-2], self.width)} "
                f"but got tensor of shape {tuple(branch.shape)}."
            )
        if second is not None:
            if self._branch2_is_mlp:
                if not torch.compiler.is_compiling() and second.shape != (
                    branch.shape[0],
                    self.width,
                ):
                    raise ValueError(
                        f"secondary vector output: Expected tensor of shape {(branch.shape[0], self.width)} "
                        f"but got tensor of shape {tuple(second.shape)}."
                    )
                second = second.reshape(
                    branch.shape[0], *([1] * (branch.ndim - 2)), self.width
                )
            elif not torch.compiler.is_compiling() and second.shape != branch.shape:
                raise ValueError(
                    f"secondary spatial output: Expected tensor of shape {tuple(branch.shape)} "
                    f"but got tensor of shape {tuple(second.shape)}."
                )
            branch = branch * second
        flat = coords.reshape(-1, self.dimension + 1)
        features = self.trunk(flat)
        if not torch.compiler.is_compiling() and features.shape != (
            flat.shape[0],
            self.width,
        ):
            raise ValueError(
                f"trunk output: Expected tensor of shape {(flat.shape[0], self.width)} "
                f"but got tensor of shape {tuple(features.shape)}."
            )
        # Broadcast each branch vector over its own queries only. Restore the
        # branch lattice so a singleton batch or spatial axis cannot be shared.
        query_features = features.reshape(*coords.shape[:-1], self.width)
        combined = branch.unsqueeze(-2).expand_as(query_features) * query_features
        if self._temporal_projection and self.query_layout == "aligned_grid":
            return self._project_window(combined.reshape_as(branch))
        combined = combined.reshape(*branch.shape[:-1], coords.shape[-2], self.width)
        if self._temporal_projection:
            return self._project_window(combined)
        if self.decoder_type == "conv":
            return self._decode_spatial_conv(combined.movedim(-2, 1))
        return self.decoder(combined)

    def _forward_packed(
        self,
        x: Float[Tensor, "..."],
        *,
        x_branch2: Float[Tensor, "..."] | None = None,
        target_times: Float[Tensor, "..."] | None = None,
        query_coordinates: Tensor | None = None,
    ) -> Float[Tensor, "..."]:
        r"""Evaluate a packed spatial branch at shared or explicit coordinates.

        Parameters
        ----------
        x : torch.Tensor
            Packed input of shape :math:`(B, S_1, \ldots, S_d, T, C)` with
            :math:`T > 0`. Its first time slice supplies the spatial branch.
        x_branch2 : torch.Tensor or None
            Optional vector :math:`(B, C_2)` or field
            :math:`(B, S_1, \ldots, S_d, C_2)`. A packed secondary field
            :math:`(B, S_1, \ldots, S_d, T_2, C_2)` supplies its first slice.
        target_times : torch.Tensor or None
            Optional shared target times of shape :math:`(Q,)` or :math:`(Q, 1)`.
        query_coordinates : torch.Tensor or None
            Optional explicit coordinates :math:`(B, S_1, \ldots, S_d, Q, d+1)`
            on the original cells, padded with the inputs.

        Returns
        -------
        torch.Tensor
            Channel-last predictions of shape
            :math:`(B, S_1, \ldots, S_d, N, C_{out})` on the original cells.
            :math:`N` counts output query times or the projected time window.
        """
        dim = self.dimension
        expected_ndim = dim + 3  # batch + spatial + time + channels

        if not torch.compiler.is_compiling():
            if x.ndim != expected_ndim or x.shape[-2] == 0:
                spatial_doc = "H, W" if dim == 2 else "X, Y, Z"
                raise ValueError(
                    f"Packed trunked input: Expected tensor of shape "
                    f"(B, {spatial_doc}, T, C) but got tensor of shape {tuple(x.shape)}. "
                    f"Expected rank {expected_ndim} with nonempty history T."
                )
            if target_times is not None and target_times.ndim not in (1, 2):
                raise ValueError(
                    f"Expected target_times to be 1D (K,) or 2D (K, 1), "
                    f"got {target_times.ndim}D tensor with shape "
                    f"{tuple(target_times.shape)}."
                )
            if (
                self.padding == "auto"
                and query_coordinates is None
                and x_branch2 is not None
            ):
                self._validate_secondary_input(x, x_branch2)

        spatial_shape = x.shape[1 : 1 + dim]

        # Apply the same spatial extension to both grid inputs.
        if self._has_spatial_padding:
            pads = self._spatial_right_padding(spatial_shape)
            x = pad_spatial_right(x, spatial_ndim=dim, right_pad=pads, mode="replicate")
            if query_coordinates is not None:
                query_coordinates = pad_spatial_right(
                    query_coordinates,
                    spatial_ndim=dim,
                    right_pad=pads,
                    mode="replicate",
                )
            if x_branch2 is not None and x_branch2.dim() > 2:
                x_branch2 = pad_spatial_right(
                    x_branch2,
                    spatial_ndim=dim,
                    right_pad=pads,
                    mode="replicate",
                )

        # Strip the time axis -- spatial branch sees only the T=0 slice.
        # Index = (slice(None),) * (1 + dim) + (0, slice(None))
        idx_strip_T = (slice(None),) * (1 + dim) + (0, slice(None))
        x_spatial = x[idx_strip_T]
        # Symmetric handling for branch2: when it's also a packed
        # (B, *spatial, T, C) tensor, strip its time axis the same way so
        # the second spatial branch sees a 4D (B, *spatial, C) tensor.
        # 2D (B, D_in) and already-stripped (B, *spatial, C) inputs are
        # left untouched so MLP/spatial-branch consumers stay valid.
        if x_branch2 is not None and x_branch2.ndim == expected_ndim:
            x_branch2 = x_branch2[idx_strip_T]

        # Explicit coordinates retain their batch and spatial axes.
        if query_coordinates is not None:
            x_trunk = query_coordinates
        elif target_times is not None:
            if self.trunk_input == "grid":
                t_vals = (
                    target_times
                    if target_times.dim() == 1
                    else target_times.squeeze(-1)
                )
                # Spatial coords of point [0, 0, ..., 0, t=0]: the
                # ``dim`` channels preceding the time channel.
                idx_spatial = (0,) * (2 + dim) + (slice(-(dim + 1), -1),)
                spatial = x[idx_spatial]
                spatial_exp = spatial.unsqueeze(0).expand(t_vals.shape[0], -1)
                x_trunk = torch.cat([spatial_exp, t_vals.unsqueeze(-1)], dim=-1)
            else:
                x_trunk = (
                    target_times
                    if target_times.dim() == 2
                    else target_times.unsqueeze(-1)
                )
        elif self.trunk_input == "grid":
            # Sweep all T values at the first spatial point; keep last
            # ``dim+1`` channels.
            idx_grid_over_time = (
                (0,) * (1 + dim) + (slice(None),) + (slice(-(dim + 1), None),)
            )
            x_trunk = x[idx_grid_over_time]
        else:
            # Time-only coords at the first spatial point.
            idx_time_over_time = (0,) * (1 + dim) + (slice(None), -1)
            x_trunk = x[idx_time_over_time].unsqueeze(-1)

        out = self._forward_core(x_spatial, x_trunk, x_branch2=x_branch2)
        # out: (B, *padded_spatial, T_out, out_channels)

        # Crop back to original spatial extent when auto-padding shifted
        # the padded dims out beyond ``spatial_shape``.  Trailing two
        # axes (T_out, out_channels) are preserved in full.
        if self._has_spatial_padding:
            crop_idx = (
                (slice(None),)
                + tuple(slice(0, s) for s in spatial_shape)
                + (slice(None), slice(None))
            )
            out = out[crop_idx]
        return out

    def _forward_packed_trunkless(
        self,
        x: Float[Tensor, "..."],
        *,
        target_times: Float[Tensor, "..."] | None = None,
    ) -> Float[Tensor, "..."]:
        r"""Trunkless packed-input forward (xFNO-style operator).

        Parameters
        ----------
        x : torch.Tensor
            Channel-last branch input of shape :math:`(B, S_1, \ldots, S_d, C)`.
        target_times : torch.Tensor or None
            When supplied, requires ``time_modes``. Only the leading length :math:`K`
            of a tensor with shape :math:`(K,)` or :math:`(K, L)` is used.

        Returns
        -------
        torch.Tensor
            Channel-last fields of shape :math:`(B, S_1, \ldots, S_d, C_{out})`
            when ``target_times`` is omitted or :math:`K = T_{in} = S_d`.
            Otherwise the future window has shape
            :math:`(B, S_1, \ldots, S_{d-1}, K, C_{out})`.

        Notes
        -----
        The packed trunkless path applies the following operations.

        1. **Time-axis extension** (only when ``self.time_modes is not
           None`` and ``target_times`` is provided with length
           :math:`K \neq T_{in}`): replicate-pad the last spatial axis
           to :math:`\max(T_{in} + K, 2 \cdot \texttt{time\_modes})`.
        2. **Spatial padding**: apply the configured spatial extension.
        3. Run the trunkless core forward (branch + decoder).
        4. **Crop** the output back to the original spatial shape.  In
           the time-axis-extend case, the last spatial axis is sliced to
           :math:`[T_{in} : T_{in} + K]` (the predicted future steps);
           otherwise it's sliced to :math:`[:T_{in}]`.

        """
        dim = self.dimension
        expected_ndim = dim + 2  # batch + spatial + channels

        if not torch.compiler.is_compiling():
            if x.ndim != expected_ndim:
                spatial_doc = "H, W" if dim == 2 else "X, Y, Z"
                raise ValueError(
                    f"Packed-input mode (trunkless) expects {expected_ndim}D "
                    f"input (B, {spatial_doc}, C), got {x.ndim}D tensor "
                    f"with shape {tuple(x.shape)}."
                )
            if target_times is not None:
                if self.time_modes is None:
                    raise ValueError(
                        "target_times provided but the model was constructed "
                        "without time_modes; nothing to extend.  Either pass "
                        "time_modes=N at construction (xFNO-style autoregressive "
                        "bundling) or omit target_times."
                    )
                if target_times.ndim not in (1, 2):
                    raise ValueError(
                        f"Expected target_times to be 1D (K,) or 2D (K, 1), "
                        f"got {target_times.ndim}D tensor with shape "
                        f"{tuple(target_times.shape)}."
                    )

        original_spatial = x.shape[1 : 1 + dim]

        # Time-axis extension (xFNO autoregressive bundling).  The last
        # spatial axis is the time axis by convention.  ``K`` is the
        # number of future steps to predict; when ``K == T_in`` (or
        # ``target_times`` is absent) no extension happens and the
        # output covers the original time axis.
        k_future: int | None = None
        if self.time_modes is not None and target_times is not None:
            k_candidate = target_times.shape[0]
            t_in = original_spatial[-1]
            if k_candidate != t_in:
                k_future = k_candidate
                desired_t = t_in + k_future
                min_t = max(desired_t, 2 * self.time_modes)
                extra = min_t - t_in
                time_pad = (0,) * (dim - 1) + (extra,)
                x = pad_spatial_right(
                    x, spatial_ndim=dim, right_pad=time_pad, mode="replicate"
                )

        # Apply spatial padding after extending the time axis.
        if self._has_spatial_padding:
            current_spatial = x.shape[1 : 1 + dim]
            pads = self._spatial_right_padding(current_spatial)
            x = pad_spatial_right(x, spatial_ndim=dim, right_pad=pads, mode="replicate")

        # Trunkless core forward.
        out = self._forward_core(x, None, x_branch2=None)
        # out: (B, *padded_spatial, out_channels)

        # Crop back.  When time-extending: the last spatial axis is
        # sliced to the K future steps; other spatial axes to original.
        if k_future is not None:
            t_in = original_spatial[-1]
            crop = (
                (slice(None),)
                + tuple(slice(0, s) for s in original_spatial[:-1])
                + (slice(t_in, t_in + k_future),)
                + (slice(None),)  # out_channels axis
            )
        else:
            crop = (
                (slice(None),)
                + tuple(slice(0, s) for s in original_spatial)
                + (slice(None),)  # out_channels axis
            )
        return out[crop]

    def _forward_core(
        self,
        x_branch1: Float[Tensor, "..."],
        x_time: Float[Tensor, "..."] | None,
        x_branch2: Float[Tensor, "..."] | None = None,
    ) -> Float[Tensor, "..."]:
        r"""Combine branch features with optional trunk features and decode.

        Parameters
        ----------
        x_branch1 : torch.Tensor
            Global input of shape :math:`(B, D_{in})` or channel-last spatial input.
        x_time : torch.Tensor or None
            Shared coordinates of shape :math:`(T,)` or :math:`(T, D_{trunk})`,
            batch-specific coordinates for the selected layout, or ``None``
            for a trunkless operator.
        x_branch2 : torch.Tensor or None
            Optional global or spatial secondary input.

        Returns
        -------
        torch.Tensor
            Predictions with the output channel last. A trunk retains the query
            axes, and temporal projection returns a forecast window per reference.
        """
        spatial_ndim = self._spatial_branch_ndim

        if not torch.compiler.is_compiling():
            if x_branch1.ndim not in (2, spatial_ndim):
                spatial_shape_doc = (
                    "(B, H, W, C)" if self.dimension == 2 else "(B, X, Y, Z, C)"
                )
                raise ValueError(
                    f"Expected x_branch1 to be 2D (B, D_in) for MLP branches "
                    f"or {spatial_ndim}D {spatial_shape_doc} for spatial "
                    f"branches, got {x_branch1.ndim}D tensor with shape "
                    f"{tuple(x_branch1.shape)}"
                )
            if (
                self.query_layout is None
                and x_time is not None
                and x_time.ndim not in (1, 2)
            ):
                raise ValueError(
                    f"Expected x_time to be 1D (T,) or 2D (T, D), got "
                    f"{x_time.ndim}D tensor with shape {tuple(x_time.shape)}"
                )
            if self.has_branch2 and x_branch2 is None:
                raise ValueError(
                    "branch2 is configured but x_branch2 was not provided to forward()."
                )

        b1_out = self.branch1(x_branch1)

        if self.has_branch2:
            if x_branch2 is None:
                raise ValueError("x_branch2 required for mionet/tno variants")
            b2_out = self.branch2(x_branch2)

        if self.query_layout is not None:
            return self._decode_queries(
                x_time, b1_out, b2_out if self.has_branch2 else None
            )

        # ---- Trunkless path (xFNO-style operator) ----------------------
        if self.trunk is None:
            if b1_out.dim() == spatial_ndim:
                # Spatial branch: combine with optional branch2 directly.
                combined = b1_out
                if self.has_branch2:
                    combined = combined * b2_out
                return self._apply_decoder_trunkless(combined)
            # MLP branch: flat ``(B, width)`` -> ``(B, out_channels)``.
            combined = b1_out
            if self.has_branch2:
                combined = combined * b2_out
            return self.decoder(combined)

        # ---- Trunked path ----------------------------------------------
        if x_time.dim() == 1:
            x_time = x_time.unsqueeze(-1)
        trunk_out = self.trunk(x_time)

        if b1_out.dim() == spatial_ndim:  # Spatial branch path
            if self._temporal_projection:
                # Broadcast a single trunk value across every spatial point:
                # trunk_single: (1, width) -> (1, 1, ..., 1, width) with
                # ``dimension`` spatial singleton axes inserted at position 1.
                trunk_single = trunk_out[0:1]
                trunk_exp = trunk_single
                for _ in range(self.dimension):
                    trunk_exp = trunk_exp.unsqueeze(1)
                combined = b1_out * trunk_exp
                if self.has_branch2:
                    if b2_out.dim() == spatial_ndim:
                        combined = combined * b2_out
                    else:
                        b2_exp = b2_out
                        for _ in range(self.dimension):
                            b2_exp = b2_exp.unsqueeze(1)
                        combined = combined * b2_exp
                return self._project_window(combined)

            # Insert a time axis at position 1 in the branch output:
            # (B, *spatial, width) -> (B, 1, *spatial, width)
            b1_out = b1_out.unsqueeze(1)
            # Insert a batch axis at position 0 and ``dimension`` spatial
            # singleton axes at position 2, giving (1, T, *1..*1, width).
            trunk_out = trunk_out.unsqueeze(0)
            for _ in range(self.dimension):
                trunk_out = trunk_out.unsqueeze(2)

            if self.has_branch2:
                if b2_out.dim() == spatial_ndim:
                    b2_out = b2_out.unsqueeze(1)
                else:
                    b2_out = b2_out.unsqueeze(1)
                    for _ in range(self.dimension):
                        b2_out = b2_out.unsqueeze(2)
                combined = b1_out * b2_out * trunk_out
            else:
                combined = b1_out * trunk_out

            # ``combined`` is now (B, T, *spatial, width).
            if self.decoder_type == "mlp":
                # Decoder maps width -> out_channels:
                # (B, T, *spatial, out_channels).  Move T from position 1
                # to the second-to-last so result is
                # (B, *spatial, T, out_channels).
                return self.decoder(combined).permute(*self._mlp_decoder_permute)

            return self._decode_spatial_conv(combined)

        # MLP branch + trunk path (no spatial axes).
        b1_out = b1_out.unsqueeze(1)
        trunk_out = trunk_out.unsqueeze(0)
        if self.has_branch2:
            combined = b1_out * b2_out.unsqueeze(1) * trunk_out
        else:
            combined = b1_out * trunk_out
        return self.decoder(combined)

    def _project_window(self, combined: Tensor) -> Tensor:
        r"""Project each reference latent to a window of predictions.

        Parameters
        ----------
        combined : torch.Tensor
            Combined branch and trunk features of shape :math:`(B, \ldots, W)`.

        Returns
        -------
        torch.Tensor
            Forecasts of shape :math:`(B, \ldots, K, C_{out})`.
        """
        if self.temporal_head is None:
            raise RuntimeError(
                "decoder_type='temporal_projection' requires either "
                "output_window to be provided at construction time, "
                "or set_output_window(K) to be called before forward."
            )
        head = self.temporal_head(self.decoder(combined))
        return head.unflatten(-1, (-1, self.out_channels))

    def _decode_spatial_conv(self, combined: Tensor) -> Tensor:
        r"""Apply the spatial decoder independently to each batch and time slice.

        Parameters
        ----------
        combined : torch.Tensor
            Features of shape :math:`(B, T, S_1, \ldots, S_d, W)`.

        Returns
        -------
        torch.Tensor
            Predictions of shape :math:`(B, S_1, \ldots, S_d, T, C_{out})`.
        """
        batch, times = combined.shape[:2]
        spatial_shape = combined.shape[2:-1]
        channel_first = combined.permute(*self._conv_decoder_in_permute).reshape(
            batch * times, self.width, *spatial_shape
        )
        decoded = self.decoder(channel_first).reshape(
            batch, times, self.out_channels, *spatial_shape
        )
        return decoded.permute(*self._conv_decoder_out_permute)

    def _apply_decoder_trunkless(
        self,
        branch_out: Float[Tensor, "..."],
    ) -> Float[Tensor, "..."]:
        """Apply the decoder to a trunkless spatial branch output.

        ``branch_out`` is channels-last ``(B, *spatial, width)``; the
        returned tensor is channels-last ``(B, *spatial, out_channels)``.
        """
        if self.decoder_type == "mlp":
            # MLP decoder acts pointwise on the last axis; no permute needed.
            return self.decoder(branch_out)
        # ``conv`` decoder operates channels-first.
        cf = branch_out.permute(*self._trunkless_channel_first_permute)
        cf = self.decoder(cf)
        return cf.permute(*self._trunkless_channel_last_permute)


__all__ = [
    "DeepONet",
]
