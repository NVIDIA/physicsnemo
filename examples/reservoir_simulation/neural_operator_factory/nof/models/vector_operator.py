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

"""Build native vector-branch operators and query every cell for one report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from jaxtyping import Float
from torch import Tensor

from physicsnemo.experimental.models.xdeeponet import DeepONet

from .field_model import TrunkMLP, _check_keys, _decoder_options, _positive_int


def build_vector_operator(
    arch: Mapping[str, Any], branch_widths: Sequence[int]
) -> DeepONet:
    r"""Construct native MLP branches with resolved ordered-sensor widths.

    Parameters
    ----------
    arch : Mapping[str, Any]
        DeepONet or MIONet sensor configuration, including query and decoder options.
    branch_widths : Sequence[int]
        Sensor count times history length times channel count for each branch.

    Returns
    -------
    physicsnemo.experimental.models.xdeeponet.DeepONet
        Native operator with independent space-time queries and one report per call.
    """
    _check_keys(
        arch,
        "kind dimension width out_channels input_window output_window branch1 branch2 trunk decoder",
        "sensor model",
    )
    kind = arch.get("kind")
    if kind not in {"deeponet_sensors", "mionet_sensors"}:
        raise ValueError("Select deeponet_sensors or mionet_sensors for vector inputs")
    branch_count = 1 if kind == "deeponet_sensors" else 2
    if len(branch_widths) != branch_count or (
        (arch.get("branch2") is None) != (branch_count == 1)
    ):
        raise ValueError(f"{kind} requires {branch_count} bound sensor branches")
    if _positive_int(arch.get("dimension"), "arch.dimension") != 3:
        raise ValueError("Sensor forecasts require three logical spatial dimensions")
    if _positive_int(arch.get("output_window", 1), "arch.output_window") != 1:
        raise ValueError("Sensor forecasts require one scheduled report per call")
    _positive_int(arch.get("input_window", 1), "arch.input_window")
    width = _positive_int(arch.get("width", 32), "arch.width")
    fields = _positive_int(arch.get("out_channels", 1), "arch.out_channels")
    branches = []
    for i, size in enumerate(branch_widths, 1):
        name = f"branch{i}"
        size = _positive_int(size, f"{name} resolved sensor width")
        branch = arch.get(name)
        if not isinstance(branch, Mapping):
            raise ValueError(f"{name} requires a sensor branch configuration")
        _check_keys(
            branch, "inputs sensors hidden_width num_layers activation_fn", name
        )
        # Branch depth counts its final activated projection. The library MLP
        # takes the number of hidden layers before that projection.
        layers = _positive_int(branch.get("num_layers", 2), f"{name}.num_layers", 2)
        branches.append(
            TrunkMLP(
                in_features=size,
                out_features=width,
                layer_size=_positive_int(
                    branch.get("hidden_width", width), f"{name}.hidden_width"
                ),
                num_layers=layers - 1,
                activation_fn=branch.get("activation_fn", "gelu"),
                output_activation=True,
            )
        )

    trunk = arch.get("trunk", {})
    if not isinstance(trunk, Mapping):
        raise ValueError("Sensor forecasts require a space-time query trunk")
    _check_keys(
        trunk,
        "input_type query_layout hidden_width num_layers activation_fn output_activation",
        "trunk",
    )
    if (
        trunk.get("input_type", "grid") != "grid"
        or trunk.get("query_layout", "independent") != "independent"
    ):
        raise ValueError(
            "A sensor model uses a grid trunk with independent space-time queries"
        )
    decoder = _decoder_options(arch)
    if decoder["decoder_type"] not in {"mlp", "temporal_projection"}:
        raise ValueError(
            "Sensor forecasts require an MLP or temporal_projection decoder"
        )
    return DeepONet(
        branches[0],
        branch2=branches[1] if branch_count == 2 else None,
        trunk=TrunkMLP(
            in_features=4,
            out_features=width,
            layer_size=_positive_int(
                trunk.get("hidden_width", width), "trunk.hidden_width"
            ),
            num_layers=_positive_int(trunk.get("num_layers", 2), "trunk.num_layers"),
            activation_fn=trunk.get("activation_fn", "tanh"),
            output_activation=trunk.get("output_activation", False),
        ),
        dimension=3,
        width=width,
        padding=0,
        out_channels=fields,
        trunk_input="grid",
        query_layout="independent",
        output_window=1,
        **decoder,
    )


def logical_query_lattice(
    shape: Sequence[int], *, device: torch.device | str | None = None
) -> Float[Tensor, "cells 3"]:
    r"""Return normalized IJK coordinates in row-major tensor order.

    Parameters
    ----------
    shape : Sequence[int]
        Three positive logical extents. Singleton axes have coordinate zero.
    device : torch.device or str or None, optional
        Device on which to create the coordinate lattice.

    Returns
    -------
    torch.Tensor
        Float32 coordinates with shape ``(I * J * K, 3)`` in ``[0, 1]``.
    """
    if len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("Sensor queries require three positive integer grid extents")
    axes = [
        torch.arange(n, device=device, dtype=torch.float32) / max(n - 1, 1)
        for n in shape
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def predict_sensor_field(
    core: DeepONet,
    primary: Float[Tensor, "batch primary_features"],
    secondary: Float[Tensor, "batch secondary_features"] | None,
    spatial: Float[Tensor, "cells 3"] | Float[Tensor, "batch cells 3"],
    target_times: Float[Tensor, "..."],
) -> Float[Tensor, "batch cells 1 fields"]:
    r"""Evaluate spatial queries at each realization's scheduled report time.

    Parameters
    ----------
    core : physicsnemo.experimental.models.xdeeponet.DeepONet
        Native vector-input operator created by :func:`build_vector_operator`.
    primary : torch.Tensor
        ``(B, W1)`` branch-one values in sensor, history, channel order.
    secondary : torch.Tensor or None
        ``(B, W2)`` branch-two values, required exactly for MIONet.
    spatial : torch.Tensor
        Normalized logical coordinates, shared ``(N, 3)`` or per-case ``(B, N, 3)``.
    target_times : torch.Tensor
        One prepared scheduled time per case, shaped ``(B,)`` or ``(B, 1)``.

    Returns
    -------
    torch.Tensor
        ``(B, N, 1, F)`` predictions, preserving spatial and target-channel order.

    Raises
    ------
    ValueError
        If eager inputs have incompatible vector, coordinate or clock layouts.
    """
    if not torch.compiler.is_compiling():
        if (
            not isinstance(primary, Tensor)
            or primary.ndim != 2
            or primary.shape[0] == 0
        ):
            actual = (
                tuple(primary.shape)
                if isinstance(primary, Tensor)
                else type(primary).__name__
            )
            raise ValueError(
                f"primary: Expected tensor of shape (B, features) with B > 0 but got {actual}."
            )
        batch = primary.shape[0]
        if core.has_branch2 != (secondary is not None):
            raise ValueError(
                "Supply a second sensor vector exactly when branch2 is configured"
            )
        if secondary is not None and (
            not isinstance(secondary, Tensor)
            or secondary.ndim != 2
            or secondary.shape[0] != batch
        ):
            actual = (
                tuple(secondary.shape)
                if isinstance(secondary, Tensor)
                else type(secondary).__name__
            )
            raise ValueError(
                f"secondary: Expected tensor of shape ({batch}, features) but got {actual}."
            )
        if not isinstance(spatial, Tensor) or not (
            (spatial.ndim == 2 and spatial.shape[-1] == 3)
            or (
                spatial.ndim == 3
                and spatial.shape[0] == batch
                and spatial.shape[-1] == 3
            )
        ):
            actual = (
                tuple(spatial.shape)
                if isinstance(spatial, Tensor)
                else type(spatial).__name__
            )
            raise ValueError(
                f"spatial: Expected tensor of shape (cells, 3) or ({batch}, cells, 3) but got {actual}."
            )
        if not isinstance(target_times, Tensor) or target_times.shape not in (
            (batch,),
            (batch, 1),
        ):
            actual = (
                tuple(target_times.shape)
                if isinstance(target_times, Tensor)
                else type(target_times).__name__
            )
            raise ValueError(
                f"target_times: Expected one scheduled target time per realization "
                f"with shape ({batch},) or ({batch}, 1) but got {actual}."
            )
    batch = primary.shape[0]
    if spatial.ndim == 2:
        spatial = spatial.unsqueeze(0).expand(batch, -1, -1)
    time = (
        target_times.to(primary).reshape(batch, 1, 1).expand(-1, spatial.shape[1], -1)
    )
    coordinates = torch.cat((spatial.to(primary), time), dim=-1)
    values = core(primary, x_branch2=secondary, query_coordinates=coordinates)
    return values if core.has_temporal_projection else values.unsqueeze(-2)
