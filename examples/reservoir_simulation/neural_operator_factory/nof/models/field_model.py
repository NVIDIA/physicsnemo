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

"""Build the recipe's grid field model from a Hydra architecture block."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from physicsnemo.experimental.models.xdeeponet import FNO4DWrapper, SpatialBranch
from physicsnemo.models.mlp import FullyConnected
from physicsnemo.nn import Stan, get_activation

from .unet_operator import FieldOperator, RecipeSpatialBranch, RecipeUNetOperator


class TrunkMLP(FullyConnected):
    r"""Fully connected query trunk with an optional activation on its last layer."""

    def __init__(
        self,
        *,
        in_features: int,
        layer_size: int,
        out_features: int,
        num_layers: int,
        activation_fn: str,
        output_activation: bool | str,
    ) -> None:
        super().__init__(
            in_features=in_features,
            layer_size=layer_size,
            out_features=out_features,
            num_layers=num_layers,
            activation_fn=activation_fn,
        )
        # Stan needs one coefficient per feature. The registry default is scalar.
        for layer in self.layers:
            if isinstance(layer.activation_fn, Stan):
                layer.activation_fn = Stan(out_features=layer_size)
        if output_activation is False:
            return
        name = activation_fn if output_activation is True else output_activation
        if not isinstance(name, str):
            raise ValueError(
                "trunk.output_activation must be a boolean or activation name."
            )
        self.final_layer.activation_fn = (
            Stan(out_features=out_features)
            if name.lower() == "stan"
            else get_activation(name)
        )


def _check_keys(config: Mapping, allowed: str, where: str) -> None:
    """Report unrecognized options in the block where they were specified."""
    unknown = config.keys() - set(allowed.split())
    if unknown:
        raise ValueError(f"Unknown {where} options: {sorted(unknown)}")


def _positive_int(value: Any, name: str, minimum: int = 1) -> int:
    """Validate an integer setting while rejecting booleans and fractional counts."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _build_branch(
    config: Mapping, name: str, dimension: int, width: int
) -> SpatialBranch:
    """Build one configured grid branch, including its independent U-Net choice."""
    allowed = "encoder layers internal_resolution"
    _check_keys(config, allowed + (" source" if name == "branch2" else ""), name)
    encoder = config.get("encoder", {})
    layers = config["layers"]
    _check_keys(
        encoder, "type activation_fn lift_layers lift_hidden_width", f"{name}.encoder"
    )
    _check_keys(
        layers,
        "num_fourier_layers num_conv_layers num_unet_layers unet_type unet_dropout modes kernel_size activation_fn",
        f"{name}.layers",
    )
    counts = {
        key: _positive_int(layers.get(key, 0), f"{name}.layers.{key}", minimum=0)
        for key in ("num_fourier_layers", "num_conv_layers", "num_unet_layers")
    }

    modes = layers.get("modes", (12, 12) if dimension == 2 else (10, 10, 8))
    if len(modes) != dimension or any(
        type(mode) is not int or mode < 1 for mode in modes
    ):
        raise ValueError(
            f"{name}.layers.modes must give one positive integer per spatial axis."
        )
    encoder_type = encoder.get("type", "linear")
    if encoder_type not in ("linear", "conv"):
        raise ValueError(
            f"{name}.encoder.type must be linear or conv for a grid branch."
        )
    lift_layers = _positive_int(
        encoder.get("lift_layers", 1), f"{name}.encoder.lift_layers"
    )
    lift_hidden_width = encoder.get("lift_hidden_width")
    if lift_hidden_width is not None:
        _positive_int(lift_hidden_width, f"{name}.encoder.lift_hidden_width")
    if encoder_type == "linear" and (lift_layers != 1 or lift_hidden_width is not None):
        raise ValueError(f"A {name} multilayer lift requires encoder.type=conv.")
    if lift_layers == 1 and lift_hidden_width is not None:
        raise ValueError(
            f"{name}.encoder.lift_hidden_width requires a multilayer lift."
        )

    unet_type = layers.get("unet_type", "physicsnemo")
    if unet_type not in ("physicsnemo", "custom_unet", "custoem_unet"):
        raise ValueError(f"{name}.layers.unet_type must be physicsnemo or custom_unet.")
    custom = unet_type != "physicsnemo"
    dropout = layers.get("unet_dropout", 0.0)
    if type(dropout) not in (int, float) or not 0 <= dropout < 1:
        raise ValueError(f"{name}.layers.unet_dropout must be in [0, 1).")
    if dropout and not custom:
        raise ValueError(f"{name}.layers.unet_dropout requires custom_unet.")
    if custom and counts["num_unet_layers"] == 0:
        raise ValueError(
            f"{name}.layers.unet_type=custom_unet requires num_unet_layers > 0."
        )

    branch = RecipeSpatialBranch if custom else SpatialBranch
    return branch(
        dimension=dimension,
        width=width,
        **counts,
        modes1=modes[0],
        modes2=modes[1],
        modes3=modes[2] if dimension == 3 else None,
        kernel_size=layers.get("kernel_size", 3),
        activation_fn=layers.get("activation_fn", encoder.get("activation_fn", "sin")),
        internal_resolution=config.get("internal_resolution"),
        lift_layers=lift_layers,
        lift_hidden_width=lift_hidden_width,
        **({"unet_dropout": dropout} if custom else {}),
    )


class SpatialFNO3D(FieldOperator):
    """Forecast the next report from known forcing and the previous field values.

    Input is channel-last on a 3D grid, with a single report immediately before
    the channel axis. The last channels are the previous state in target order.
    Fourier layers act on the three grid axes. The output retains its report
    and field axes even for a scalar forecast.
    """

    previous_state_in_primary = True
    consumes_previous_state = True

    def forward(
        self,
        x: Tensor,
        *,
        target_times: Tensor | None = None,
        x_branch2: Tensor | None = None,
        query_coordinates: Tensor | None = None,
    ) -> Tensor:
        """Evaluate one scheduled lead using the packed spatial core."""
        if x_branch2 is not None or query_coordinates is not None:
            raise ValueError("FNO3D takes one packed input on its spatial grid")
        if x.ndim != 6 or x.shape[-2] != 1 or x.shape[-1] <= self.out_channels:
            raise ValueError("FNO3D expects (B, I, J, K, 1, forcing + state) input")
        if target_times is not None and target_times.shape not in ((1,), (1, 1)):
            raise ValueError("FNO3D predicts one scheduled report per call")
        return super().forward(x.squeeze(-2)).unsqueeze(-2)


def _build_fno3d(arch: Mapping[str, Any]) -> SpatialFNO3D:
    """Build a one-report trunkless FNO from a single Fourier branch."""
    _check_keys(
        arch,
        "kind dimension width padding out_channels input_window output_window branch1 branch2 trunk decoder",
        "arch",
    )
    if arch["dimension"] != 3 or type(arch["dimension"]) is not int:
        raise ValueError("FNO3D requires three spatial dimensions")
    if arch.get("branch2") is not None or arch.get("trunk") is not None:
        raise ValueError("FNO3D requires a single spatial branch and no trunk")
    for key in ("input_window", "output_window"):
        if _positive_int(arch.get(key, 1), f"arch.{key}") != 1:
            raise ValueError(f"FNO3D requires arch.{key}=1")
    branch = arch["branch1"]
    layers = branch["layers"]
    if (
        not layers.get("num_fourier_layers")
        or layers.get("num_conv_layers", 0)
        or layers.get("num_unet_layers", 0)
    ):
        raise ValueError("FNO3D requires a spatial branch with only Fourier layers")
    width = _positive_int(arch.get("width", 64), "arch.width")
    decoder = _decoder_options(arch)
    if decoder["decoder_type"] == "temporal_projection":
        raise ValueError("FNO3D requires a spatial decoder")
    return SpatialFNO3D(
        branch1=_build_branch(branch, "branch1", 3, width),
        trunk=None,
        dimension=3,
        width=width,
        out_channels=_positive_int(arch.get("out_channels", 1), "arch.out_channels"),
        auto_pad=True,
        padding=_padding(arch),
        **decoder,
    )


class SpaceTimeFNO4D(FNO4DWrapper):
    """Forecast one report with Fourier layers on I, J, K and causal report history."""

    previous_state_in_primary = True
    consumes_previous_state = True

    def __init__(
        self,
        *,
        input_window: int,
        spatial_padding: int | str,
        num_fno_modes: list[int],
        out_channels: int,
        **kwargs,
    ):
        super().__init__(
            num_fno_modes=num_fno_modes,
            out_channels=out_channels,
            padding=0 if spatial_padding == "auto" else spatial_padding,
            **kwargs,
        )
        self.input_window = input_window
        self.out_channels = out_channels
        self.spatial_modes = tuple(num_fno_modes[:3])
        self.spatial_padding = spatial_padding

    def forward(
        self,
        x: Tensor,
        *,
        target_times: Tensor | None = None,
        x_branch2: Tensor | None = None,
        query_coordinates: Tensor | None = None,
    ) -> Tensor:
        """Extend the history by one lead and retain the report and field axes."""
        if x_branch2 is not None or query_coordinates is not None:
            raise ValueError("FNO4D takes one packed input on its spatial grid")
        if x.ndim != 6 or x.shape[-2] != self.input_window:
            raise ValueError(
                "FNO4D expects (B, I, J, K, input_window, forcing + state) input"
            )
        if target_times is None or target_times.shape not in ((1,), (1, 1)):
            raise ValueError(
                "FNO4D requires one explicit scheduled target time per call"
            )
        # Condition on the next report in the same clock units as the history.
        # The clock is constant on the unpadded grid. FFT padding appends zeros.
        clock = target_times.to(x).reshape(()).expand_as(x[..., :1])
        x = torch.cat((x, clock), dim=-1)
        ni, nj, nk = x.shape[1:4]
        if self.spatial_padding == "auto":
            # The three full FFT axes each have positive and negative mode blocks.
            # The native wrapper extends the fourth (real FFT) axis itself.
            di, dj, dk = (
                max(0, 2 * mode - size)
                for mode, size in zip(self.spatial_modes, (ni, nj, nk), strict=True)
            )
            if di or dj or dk:
                x = F.pad(x, (0, 0, 0, 0, 0, dk, 0, dj, 0, di))
        elif any(
            size + self.spatial_padding < 2 * mode
            for size, mode in zip((ni, nj, nk), self.spatial_modes, strict=True)
        ):
            raise ValueError(
                "FNO4D needs at least twice the spatial mode count per padded axis"
            )
        prediction = super().forward(x, target_times)[:, :ni, :nj, :nk]
        return prediction.unsqueeze(-1) if self.out_channels == 1 else prediction


def _build_fno4d(arch: Mapping, in_channels: int | None) -> SpaceTimeFNO4D:
    """Translate the recipe's architecture settings into native FNO4D options."""
    _check_keys(
        arch,
        "kind dimension width padding out_channels input_window output_window branch1 decoder",
        "FNO4D arch",
    )
    if _positive_int(arch["dimension"], "arch.dimension") != 3:
        raise ValueError("FNO4D requires three spatial dimensions and a report axis")
    if _positive_int(arch.get("output_window", 1), "arch.output_window") != 1:
        raise ValueError("FNO4D requires arch.output_window=1")
    out_channels = _positive_int(arch.get("out_channels", 1), "arch.out_channels")
    in_channels = _positive_int(
        in_channels, "FNO4D packed input channel count", out_channels + 1
    )
    branch = arch["branch1"]
    _check_keys(branch, "layers", "FNO4D branch1")
    layers = branch["layers"]
    _check_keys(
        layers, "num_fourier_layers modes activation_fn", "FNO4D branch1.layers"
    )
    modes = layers["modes"]
    if (
        not isinstance(modes, Sequence)
        or len(modes) != 4
        or any(type(m) is not int or m < 1 for m in modes)
    ):
        raise ValueError(
            "FNO4D branch1.layers.modes requires positive I, J, K and time modes"
        )
    decoder = _decoder_options(arch)
    if decoder["decoder_type"] != "mlp":
        raise ValueError("FNO4D requires an MLP decoder")
    return SpaceTimeFNO4D(
        in_channels=in_channels + 1,
        out_channels=out_channels,
        input_window=_positive_int(arch.get("input_window", 2), "arch.input_window", 2),
        spatial_padding=_padding(arch),
        latent_channels=_positive_int(arch.get("width", 16), "arch.width", 2),
        num_fno_layers=_positive_int(
            layers["num_fourier_layers"], "arch.branch1.layers.num_fourier_layers"
        ),
        num_fno_modes=list(modes),
        activation_fn=layers.get("activation_fn", "gelu"),
        decoder_layers=_positive_int(decoder["decoder_layers"], "arch.decoder.layers"),
        decoder_layer_size=_positive_int(
            decoder["decoder_width"], "arch.decoder.width"
        ),
        decoder_activation_fn=decoder["decoder_activation_fn"],
    )


def _decoder_options(arch: Mapping) -> dict:
    decoder = arch.get("decoder", {})
    _check_keys(decoder, "type width layers activation_fn", "decoder")
    return {
        "decoder_type": decoder.get("type", "mlp"),
        "decoder_width": decoder.get("width", 128),
        "decoder_layers": decoder.get("layers", 2),
        "decoder_activation_fn": decoder.get("activation_fn", "relu"),
    }


def _padding(arch: Mapping) -> int | str:
    padding = arch.get("padding", 8)
    if padding != "auto":
        _positive_int(padding, "arch.padding", minimum=0)
    return padding


def build_field_model(
    arch: Mapping[str, Any], *, in_channels: int | None = None
) -> FieldOperator | SpaceTimeFNO4D:
    """Configure an FNO, spatial DeepONet or temporal two-branch operator.

    Parameters
    ----------
    arch : Mapping
        Architecture block from the recipe configuration. Each grid branch
        independently selects Fourier, convolution and U-Net layers. A missing
        secondary branch gives a single-branch operator. A secondary branch
        uses either previous state or a separate user-supplied field. For
        ``kind=mionet``, the caller supplies the two resolved branches in
        declared channel order plus one explicit scheduled target time.

    in_channels : int, optional
        FNO4D input width, including known forcing and prior field channels.

    Returns
    -------
    FieldOperator or SpaceTimeFNO4D
        An operator taking primary inputs of shape ``(B, *grid, T, C)``.
        The spatial branch uses the first primary slice. Pass the complete
        secondary history via ``x_branch2`` for a two-branch operator. FNO3D and
        FNO4D pack previous state after forcing in the primary channels. FNO4D
        consumes ``input_window`` causal slices along the time axis and returns
        one scheduled report conditioned on its known target time. Supply target times via
        ``target_times``. An aligned-grid trunk accepts explicit space-time
        coordinates via ``query_coordinates``. The output is
        ``(B, *grid, K, out_channels)``.
    """
    if arch.get("kind") in {"deeponet_sensors", "mionet_sensors"}:
        raise ValueError(
            "Use build_field_operator to bind ordered sensors to a prepared grid "
            "before constructing vector branches"
        )
    mionet = arch.get("kind") == "mionet"
    if mionet:
        # Field preparation resolves the channel selectors against its manifest.
        # The native two-branch operator receives the resulting grid tensors.
        arch = dict(arch)
        arch.pop("kind")
        for name in ("branch1", "branch2"):
            branch = dict(arch.get(name) or {})
            if "inputs" not in branch:
                raise ValueError(f"{name}.inputs is required for MIONet")
            branch.pop("inputs")
            arch[name] = branch
        if arch["branch2"].setdefault("source", "second_input") != "second_input":
            raise ValueError("MIONet requires branch2.source=second_input")
        trunk = arch.get("trunk")
        if not isinstance(trunk, Mapping) or (
            trunk.get("input_type", "time") != "time"
            or trunk.get("query_layout") is not None
        ):
            raise ValueError(
                "MIONet grid forecasts require an explicit scheduled time and a time trunk"
            )
        if _positive_int(arch.get("output_window", 1), "arch.output_window") != 1:
            raise ValueError("MIONet grid forecasts require arch.output_window=1")
    if arch.get("kind") == "fno4d":
        return _build_fno4d(arch, in_channels)
    if arch.get("kind") == "fno3d":
        return _build_fno3d(arch)
    _check_keys(
        arch,
        "dimension width padding out_channels output_window branch1 branch2 trunk decoder",
        "arch",
    )
    dimension = arch["dimension"]
    if type(dimension) is not int or dimension not in (2, 3):
        raise ValueError("arch.dimension must be 2 or 3 for a grid field model.")
    width = _positive_int(arch.get("width", 64), "arch.width")
    fields = _positive_int(arch.get("out_channels", 1), "arch.out_channels")
    trunk_config = arch.get("trunk")
    if not isinstance(trunk_config, Mapping):
        raise ValueError("A grid field model requires a trunk configuration.")
    _check_keys(
        trunk_config,
        "input_type hidden_width num_layers activation_fn output_activation query_layout",
        "trunk",
    )
    trunk_input = trunk_config.get("input_type", "time")
    query_layout = trunk_config.get("query_layout")
    if query_layout not in (None, "aligned_grid"):
        raise ValueError("Grid field models support aligned_grid or shared queries.")
    trunk_activation = trunk_config.get("activation_fn", "sin")
    secondary = arch.get("branch2")
    source = None if secondary is None else secondary.get("source")
    if secondary is not None and source not in ("previous_state", "second_input"):
        raise ValueError("branch2.source must be previous_state or second_input.")
    # Keep module initialization order consistent with construction from the
    # native branch, trunk and secondary branch in that order.
    primary = _build_branch(arch["branch1"], "branch1", dimension, width)
    trunk = TrunkMLP(
        in_features=dimension + 1 if trunk_input == "grid" else 1,
        out_features=width,
        layer_size=trunk_config.get("hidden_width", 128),
        num_layers=trunk_config.get("num_layers", 6),
        activation_fn=trunk_activation,
        output_activation=trunk_config.get("output_activation", True),
    )
    second = (
        None
        if secondary is None
        else _build_branch(secondary, "branch2", dimension, width)
    )
    decoder = _decoder_options(arch)
    padding = _padding(arch)
    operator = FieldOperator
    if padding == "auto" and any(
        isinstance(branch, RecipeSpatialBranch) for branch in (primary, second)
    ):
        operator = RecipeUNetOperator
    query_options = {} if query_layout is None else {"query_layout": query_layout}
    model = operator(
        branch1=primary,
        trunk=trunk,
        branch2=second,
        dimension=dimension,
        width=width,
        out_channels=fields,
        **decoder,
        output_window=arch.get("output_window"),
        auto_pad=True,
        padding=padding,
        trunk_input=trunk_input,
        **query_options,
    )
    model.branch2_source = source
    model.consumes_previous_state = mionet or source == "previous_state"
    model.requires_target_times = mionet
    if mionet:
        model.mionet_inputs = None  # The prepared dataset binds these before rollout.
    return model
