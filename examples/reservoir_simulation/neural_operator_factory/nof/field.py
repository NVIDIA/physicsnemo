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
"""Compose a field operator with the representation of a prepared reservoir."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from torch import nn

from nof.data.prepared_artifact import (
    load_prepared_manifest,
    verify_prepared_case_artifacts,
)
from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.distributed import rank
from nof.geometry import build_field_map, compose_field_mapping
from nof.geometry.field_mapping import CaseFieldOperator
from nof.models import build_field_model
from nof.models.mionet_inputs import resolve_mionet_inputs


def _layout(mode: str) -> str:
    if mode == "dense":
        return "dense"
    if mode in {"direct_points", "fixed_native", "fixed_geometric", "fixed_hydraulic"}:
        return "points"
    raise ValueError(
        f"Unknown field mapping {mode!r}; use dense, direct_points, fixed_native, fixed_geometric, or fixed_hydraulic"
    )


def open_field_dataset(
    root: str | Path,
    mode: str,
    *,
    split: str = "train",
    target_fields: Sequence[str] | None = None,
    verify_split_only: bool = False,
    shared_verification: bool = False,
) -> PreparedReservoirDataset:
    """Open one split as a dense grid or point rows.

    A target selection uses the same prepared cases and their training statistics.
    In a coordinated single-node stage, shared verification checks trajectory
    hashes on rank zero. Callers must collectively admit the manifest identity,
    shared root, and startup outcome before forecasting. All processes still
    validate their local metadata, normalization, and grid.
    """
    root = Path(root)
    manifest = load_prepared_manifest(root / "manifest.json")
    layout = _layout(mode)
    if shared_verification and not verify_split_only:
        raise ValueError("Shared verification requires an explicit split check")
    if verify_split_only:
        verify_prepared_case_artifacts(
            root,
            manifest,
            split=split,
            verify_hashes=not shared_verification or rank() == 0,
        )
    dataset = PreparedReservoirDataset(
        root,
        manifest,
        split=split,
        target_fields=target_fields,
        verify_artifacts=not verify_split_only,
        layout=layout,
        logical_dense_projection=(
            manifest.representation == "points" and layout == "dense"
        ),
        active_point_view=(manifest.representation == "dense" and layout == "points"),
    )
    if mode == "fixed_hydraulic":
        # Check coverage separately for every opened split before taking an update.
        for name in dataset.case_names:
            dataset.hydraulic_key(name)
    return dataset


def forecast_query_locations(value, arch, dataset, mapping):
    """Validate readouts in the training coordinate frame before a forecast starts."""
    if value is None:
        return None
    if arch.get("kind") not in {"deeponet_sensors", "mionet_sensors"}:
        raise ValueError(
            "Independent query locations require a vector-input DeepONet or MIONet"
        )
    from nof.data.query_locations import (
        normalize_query_locations,
        validate_query_bounds,
    )

    locations = normalize_query_locations(value)
    shape = mapping.get("logical_shape") or dataset.training_grid_shape
    # The envelope is shared; reference eligibility is resolved on each case's grid.
    validate_query_bounds(locations, shape)
    return locations


def build_field_operator(
    arch: Mapping[str, Any],
    dataset: PreparedReservoirDataset,
    *,
    mode: str,
    feedback_channels: int | Sequence[str] = (),
    latent_shape: Sequence[int] | None = None,
    transmissibility_cutoff: float = 0.0,
    logical_shape: Sequence[int] | None = None,
) -> nn.Module:
    """Build the field operator with the prepared field order and geometry policy.

    An FNO packs forcing, feedback and previous state at each input report.
    The default two-branch operator receives the previous state on branch two.
    MIONet selects each branch's inputs by name. Dense outputs use logical IJK
    order and fixed-map outputs use prepared active-cell order.
    """
    if dataset.layout != _layout(mode):
        raise ValueError(
            f"Field mapping {mode!r} cannot consume dataset layout {dataset.layout!r}"
        )
    if arch.get("dimension") != 3:
        raise ValueError(
            "arch.dimension must match the spatial rank of the prepared grid"
        )
    if type(feedback_channels) is int and feedback_channels >= 0:
        feedback_width, feedback_names = feedback_channels, ()
    elif isinstance(feedback_channels, (tuple, list)) and all(
        isinstance(name, str) and name for name in feedback_channels
    ):
        feedback_width, feedback_names = (
            len(feedback_channels),
            tuple(feedback_channels),
        )
    else:
        raise ValueError(
            "feedback_channels requires an ordered list of names or a nonnegative width"
        )
    fields = dataset.num_output_channels
    if "out_channels" in arch and arch["out_channels"] != fields:
        raise ValueError("arch.out_channels differs from the prepared target fields")
    if (
        type(transmissibility_cutoff) not in (int, float)
        or not math.isfinite(transmissibility_cutoff)
        or transmissibility_cutoff < 0
    ):
        raise ValueError("transmissibility_cutoff must be finite and nonnegative")
    if mode != "fixed_hydraulic" and transmissibility_cutoff != 0:
        raise ValueError("transmissibility_cutoff applies only to fixed_hydraulic")
    variable = dataset.manifest.geometry_policy == "per_realization"
    if logical_shape is not None and not variable:
        raise ValueError(
            "mapping.logical_shape applies only to per-realization geometry"
        )
    if mode in {"dense", "direct_points"} and latent_shape is not None:
        raise ValueError(f"{mode} input uses its native grid shape")
    settings = {**arch, "out_channels": fields}
    sensor_model = arch.get("kind") in {"deeponet_sensors", "mionet_sensors"}
    if sensor_model:
        from nof.models.sensor_field import SensorField

        if len(feedback_names) != feedback_width:
            raise ValueError("Sensor branches require named feedback channels")
        core = SensorField(settings, dataset, feedback_names, mode)
    else:
        if mode == "direct_points":
            raise ValueError("direct_points requires an ordered-sensor vector model")
        core = build_field_model(
            settings, in_channels=dataset.num_channels + feedback_width + fields
        )
    if arch.get("kind") == "mionet":
        if len(feedback_names) != feedback_width:
            raise ValueError(
                "MIONet needs named feedback channels to bind its branch inputs"
            )
        binding = resolve_mionet_inputs(
            arch,
            (*dataset.input_channel_names, *feedback_names),
            dataset.output_channel_names,
        )
        used = set(binding.channels[0]) | set(binding.channels[1])
        for name in feedback_names:
            if f"forcing:{name}" not in used:
                raise ValueError(
                    f"Enabled well feedback channel {name!r} is missing from both MIONet branches"
                )
        core.mionet_inputs = binding
    if mode == "fixed_hydraulic" or variable:
        if variable and logical_shape is None:
            logical_shape = dataset.training_grid_shape
        field = CaseFieldOperator(
            core,
            mode,
            None if variable else dataset.records[0].geometry_fingerprint,
            logical_shape,
            latent_shape,
            transmissibility_cutoff,
        )
        if sensor_model:
            field.verify_sensor_support(dataset)
        return field
    mapper = build_field_map(mode, dataset.grid, latent_shape=latent_shape)
    if sensor_model:
        return core.bind_grid(dataset.grid, mapper, mode, None)
    return compose_field_mapping(core, mapper)
