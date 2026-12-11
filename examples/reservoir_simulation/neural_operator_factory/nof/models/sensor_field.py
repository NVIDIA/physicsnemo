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
"""Bind vector branch inputs and full-field queries to a prepared reservoir grid."""

from __future__ import annotations

import torch
from torch import nn

from nof.geometry.field_mapping import logical_frame

from .ordered_sensors import gather_sensor_vector, resolve_sensor_branches
from .vector_operator import (
    build_vector_operator,
    logical_query_lattice,
    predict_sensor_field,
)


class SensorField(nn.Module):
    """Share one xDeepONet across the geometry bindings of a forecast."""

    consumes_previous_state = True
    previous_state_in_primary = True

    def __init__(self, arch, dataset, feedback_names, mode):
        super().__init__()
        self.branches = resolve_sensor_branches(
            arch,
            (*dataset.input_channel_names, *feedback_names),
            dataset.output_channel_names,
        )
        self.input_width = (
            dataset.num_channels + len(feedback_names) + dataset.num_output_channels
        )
        self.input_window = arch.get("input_window", 1)
        self.domain = (
            "active_cells" if mode in {"dense", "direct_points"} else "latent_grid"
        )
        if any(branch.locations.domain != self.domain for branch in self.branches):
            raise ValueError(f"{mode} requires sensor domain {self.domain}")
        channels = {channel for branch in self.branches for channel in branch.channels}
        if any(f"forcing:{name}" not in channels for name in feedback_names):
            raise ValueError(
                "Enabled well feedback channels must be included among the sensor inputs"
            )
        self.sensor_contract = {
            "version": 1,
            "input_window": self.input_window,
            "ordering": "sensor_history_channel",
            "queries": "normalized_logical_ijk_v1",
            "geometry_fingerprints": list(dataset.manifest.geometry_fingerprints),
            "branches": [
                {
                    **b.locations.contract(),
                    "channels": list(b.channels),
                    "width": b.width,
                }
                for b in self.branches
            ],
        }
        self.model = build_vector_operator(arch, [b.width for b in self.branches])

    def bind_grid(self, grid, mapping, mode, logical_shape):
        """Prepare exact gather indices and the query population for one geometry."""
        return BoundSensorField(self, grid, mapping, mode, logical_shape)


class BoundSensorField(nn.Module):
    """Forecast on native cells or encode, sample, query and decode a fixed grid."""

    consumes_previous_state = True
    previous_state_in_primary = True

    def __init__(self, core, grid, mapping, mode, logical_shape):
        super().__init__()
        self.core = core
        self.input_window = core.input_window
        self.sensor_contract = core.sensor_contract
        self.mapping = mapping
        device = next(core.parameters()).device
        shape = grid.grid_shape if mapping is None else mapping.shape
        rows = grid.logical_indices if mode == "direct_points" else None
        support = grid.active_mask if mapping is None else mapping.support
        self.query_logical_shape = tuple(logical_shape or grid.grid_shape)
        self.input_shape = grid.grid_shape if mode == "dense" else (grid.num_active,)
        self.query_shape = self.input_shape if mapping is None else shape
        if rows is not None:
            # Logical coordinates use the common training envelope for variable grids.
            coords, _, _ = logical_frame(rows, shape, None, logical_shape)
        else:
            coords = logical_query_lattice(shape)
            if mode in {"fixed_geometric", "fixed_hydraulic"}:
                _, bounds, _ = logical_frame(
                    grid.logical_indices, grid.grid_shape, shape, logical_shape
                )
                lo, hi = coords.new_tensor(bounds).T
                coords = lo + coords * (hi - lo)
        self.register_buffer("query_points", coords.to(device), persistent=False)
        self.selectors = nn.ModuleList()
        for branch in core.branches:
            indices = branch.locations.bind(shape, support, rows)
            selector = nn.Module()
            selector.register_buffer("indices", indices.to(device), persistent=False)
            selector.register_buffer(
                "channels",
                torch.tensor(branch.indices, device=device),
                persistent=False,
            )
            self.selectors.append(selector)

    def forward(self, history, *, target_times, query_points=None):
        """Forecast the full native field and optionally read the trunk at extra points."""
        if history.shape[1:] != (
            *self.input_shape,
            self.input_window,
            self.core.input_width,
        ):
            raise ValueError(
                "Sensor history differs from the bound grid, report window or channel count"
            )
        values = history if self.mapping is None else self.mapping.encode(history)
        vectors = [
            gather_sensor_vector(values, s.indices, s.channels) for s in self.selectors
        ]
        output = predict_sensor_field(
            self.core.model,
            vectors[0],
            vectors[1] if len(vectors) == 2 else None,
            self.query_points,
            target_times,
        )
        output = output.reshape(
            history.shape[0], *self.query_shape, 1, output.shape[-1]
        )
        field = output if self.mapping is None else self.mapping.decode(output)
        if query_points is None:
            return field
        # A separate native call keeps the full-field query batch identical. The
        # sensor vectors and their optional fixed encoding are shared by both.
        readout = predict_sensor_field(
            self.core.model,
            vectors[0],
            vectors[1] if len(vectors) == 2 else None,
            query_points,
            target_times,
        )
        return field, readout
