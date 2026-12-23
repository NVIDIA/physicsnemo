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

"""Runtime dense and point views of canonical prepared reservoir cases."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset

from nof.data.causal_inputs import field_only_input_issues
from nof.data.normalization import build_normalize_transform, sparse_input_indices
from nof.data.prepared_artifact import (
    PreparedDatasetManifest,
    load_normalization_artifact,
    verify_prepared_case_artifacts,
)
from nof.data.prepared_case import (
    PreparedReservoirCase,
    load_hydraulic_properties,
    load_prepared_case,
    load_reservoir_grid,
)
from nof.data.reservoir_grid import select_grid_representation

__all__ = ["PreparedReservoirDataset"]


def _target_names(requested, available: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve the ordered forecast targets against the complete stored schema."""
    if requested is None:
        return available
    if isinstance(requested, (str, bytes)) or not isinstance(requested, Sequence):
        raise ValueError(
            "target_fields must be an ordered list of prepared field names"
        )
    names = tuple(requested)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("target_fields must contain at least one nonempty field name")
    if len(set(names)) != len(names):
        raise ValueError("target_fields must contain distinct field names")
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown target_fields {unknown}; prepared fields are {available}"
        )
    return names


class PreparedReservoirDataset(Dataset):
    """Lazy dense or point view of canonical active-cell case tensors."""

    def __init__(
        self,
        root: Path,
        manifest: PreparedDatasetManifest,
        *,
        split: str,
        layout: Optional[str] = None,
        logical_dense_projection: bool = False,
        active_point_view: bool = False,
        normalize: bool = True,
        mask_enabled: bool = True,
        verify_artifacts: bool = True,
        target_fields: Optional[Sequence[str]] = None,
    ) -> None:
        self.root = Path(root)
        self.manifest = manifest
        self.mode = str(split).strip().lower()
        if self.mode not in manifest.splits:
            raise ValueError("split must be train, val, or test")
        if not manifest.splits[self.mode]:
            raise ValueError(f"prepared {self.mode} split is empty")
        if verify_artifacts:
            verify_prepared_case_artifacts(self.root, manifest)
        self.source_layout = manifest.representation
        self.layout = (
            self.source_layout if layout is None else str(layout).strip().lower()
        )
        if self.layout not in {"dense", "points"}:
            raise ValueError(
                f"prepared dataset layout must be 'dense' or 'points', got "
                f"{self.layout!r}"
            )
        self.logical_dense_projection = bool(logical_dense_projection)
        projects_points_to_dense = (
            self.source_layout == "points" and self.layout == "dense"
        )
        # Both views read the same stored active rows. Require an explicit
        # conversion so that a mismatched stage config still fails early.
        projects_dense_to_points = (
            self.source_layout == "dense" and self.layout == "points"
        )
        if active_point_view and not projects_dense_to_points:
            raise ValueError(
                "active_point_view requires a dense manifest and a points layout"
            )
        if self.layout != self.source_layout and not (
            (projects_points_to_dense and self.logical_dense_projection)
            or (projects_dense_to_points and active_point_view)
        ):
            raise ValueError(
                f"configured layout {self.layout!r} differs from prepared manifest "
                f"representation {self.source_layout!r}; point-to-dense conversion "
                "requires logical_dense_projection=true and dense-to-points conversion "
                "requires active_point_view=true"
            )
        if self.logical_dense_projection and not projects_points_to_dense:
            raise ValueError(
                "logical_dense_projection=true is valid only for a 'points' "
                "prepared manifest requested as layout='dense'"
            )
        self.dimensions = "points" if self.layout == "points" else "4d"
        self.use_mask = bool(mask_enabled)
        self.mask_channel = None
        self.mask_per_sample = (
            manifest.geometry_policy == "per_realization" and self.layout == "dense"
        )
        self._check_dense = self.layout == "dense" and not projects_points_to_dense
        self._last_geometry = (None, None)
        self._grid = (
            self._load_grid(manifest.require_shared_geometry())
            if manifest.geometry_policy == "shared"
            else None
        )
        by_id = {record.case_id: record for record in manifest.cases}
        self.records = tuple(by_id[case_id] for case_id in manifest.splits[self.mode])
        self.case_names = tuple(record.case_id for record in self.records)
        self._case_records = {record.case_id: record for record in self.records}
        self.timestep_ids = manifest.timestep_ids
        self.time_steps = len(self.timestep_ids)
        self.channel_names = self.input_channel_names = manifest.input_channel_names
        available = manifest.target_channel_names
        self.output_channel_names = _target_names(target_fields, available)
        self._target_columns = (
            None
            if self.output_channel_names == available
            else tuple(available.index(name) for name in self.output_channel_names)
        )
        self.variables = self.output_channel_names
        self.num_channels = len(self.channel_names)
        self.num_output_channels = len(self.output_channel_names)
        self.num_fields = self.num_output_channels
        self.num_samples = len(self.records)
        prototype = load_prepared_case(
            self.root / self.records[0].artifact, record=self.records[0]
        )
        self.input_channel_specs = prototype.input_channels
        self._stored_target_specs = prototype.target_channels
        if tuple(channel.name for channel in self.input_channel_specs) != (
            self.channel_names
        ):
            raise ValueError(
                "prepared manifest input channels differ from case payload"
            )
        if tuple(channel.name for channel in self._stored_target_specs) != available:
            raise ValueError(
                "prepared manifest target channels differ from case payload"
            )
        self.target_channel_specs = (
            self._stored_target_specs
            if self._target_columns is None
            else tuple(self._stored_target_specs[i] for i in self._target_columns)
        )
        self.normalize = bool(normalize)
        self.normalize_target = bool(normalize)
        self._normalizer = None
        self._completion_features = []
        self._dense_input_fill = None
        if self.normalize:
            artifact = load_normalization_artifact(self.root, manifest=manifest)
            if artifact.output_population != "active_cells":
                raise ValueError(
                    "prepared reservoir normalization must use active_cells output "
                    f"population, got {artifact.output_population!r}"
                )
            if artifact.input_population == "grid_and_completions":
                self._completion_features = sparse_input_indices(
                    self.input_channel_specs
                )
                if self.layout == "dense":
                    # Non-clock dense fields have physical zero outside active rock.
                    fill = (
                        -artifact.stats.input_mean / artifact.stats.input_std
                    ).reshape(-1)
                    fill[self._completion_features] = 0
                    self._dense_input_fill = fill
            self._stats = artifact.stats
            if self._target_columns is not None:
                self._stats = replace(
                    self._stats,
                    output_mean=self._stats.output_mean[..., self._target_columns],
                    output_std=self._stats.output_std[..., self._target_columns],
                )
            self._normalizer = build_normalize_transform(self._stats)
            self.normalization_population_status = "declared_train_split"
            self.normalization_source_case_names = artifact.source_case_ids
            self.normalization_source_timestep_ids = artifact.source_timestep_ids
        else:
            self._stats = None
            self.normalization_population_status = "not_applied"
            self.normalization_source_case_names = None
            self.normalization_source_timestep_ids = None

    def _load_grid(self, key):
        previous_key, previous_grid = self._last_geometry
        if key == previous_key:
            return previous_grid
        grid = load_reservoir_grid(
            self.root / "geometry" / f"{key}.pt", expected_fingerprint=key
        )
        if self._check_dense:
            select_grid_representation(
                grid,
                requested="dense",
                atol=self.manifest.geometry_atol,
                rtol=self.manifest.geometry_rtol,
            )
        if self.layout == "points":
            grid.point_cloud_geometry()
        self._last_geometry = (key, grid)
        return grid

    @property
    def grid(self):
        """Return the shared or explicitly bound realization's grid."""
        if self._grid is None:
            raise ValueError("Bind per-realization geometry with for_case(case_id)")
        return self._grid

    @property
    def training_grid_shape(self):
        """Return the common logical extent determined from training realizations."""
        return self.manifest.training_grid_shape or self.grid.grid_shape

    def grid_for_case(self, case_id: str):
        """Load and verify this realization's grid within the selected split."""
        if case_id not in self._case_records:
            raise ValueError(
                f"Geometry case {case_id!r} is outside the {self.mode} split or bound case"
            )
        if self._grid is not None:
            return self._grid
        return self._load_grid(self._case_records[case_id].geometry_fingerprint)

    def for_case(self, case_id: str) -> "PreparedReservoirDataset":
        """Bind geometry-dependent operations and row zero to one named realization."""
        grid = self.grid_for_case(case_id)
        if self._grid is grid and self.case_names == (case_id,):
            return self
        view = copy(self)
        record = self._case_records[case_id]
        view.records = (record,)
        view.case_names = (case_id,)
        view._case_records = {case_id: record}
        view.num_samples = 1
        view.mask_per_sample = False
        view._grid = grid
        return view

    def hydraulic_key(self, case_id: str) -> str:
        """Return this split's verified preparation identity for shared support, PV and T."""
        if case_id not in self._case_records:
            raise ValueError(
                f"Hydraulic case {case_id!r} is outside the {self.mode} split"
            )
        key = self._case_records[case_id].hydraulic_fingerprint
        if key is None:
            raise ValueError(
                "Hydraulic sources were not verified. Prepare this corpus with "
                "representation.mapping.property_policy=per_realization"
            )
        return key

    def hydraulic_properties(self, case_id: str) -> tuple[Tensor, Tensor]:
        """Load linear METRIC pore volume and transmissibility in active-cell and edge order."""
        return load_hydraulic_properties(
            self.root,
            self.grid_for_case(case_id),
            self.hydraulic_key(case_id),
            self._case_records[case_id].geometry_fingerprint,
        )

    def __len__(self) -> int:
        return len(self.records)

    def _dense(self, values: Tensor, *, input_fields: bool = False) -> Tensor:
        shape = self.grid.grid_shape + tuple(values.shape[1:])
        dense = values.new_empty(shape)
        if input_fields and self._dense_input_fill is not None:
            dense[...] = self._dense_input_fill
            for channel, spec in enumerate(self.input_channel_specs):
                if spec.source in {"time", "report"}:
                    dense[..., channel] = values[0, :, channel]
        else:
            dense.zero_()
        i, j, k = self.grid.logical_indices.unbind(dim=1)
        dense[i, j, k] = values
        return dense

    def project_to_active_cells(
        self, values: Tensor, *, batched: bool = True
    ) -> Tensor:
        """Return values in canonical active-cell row order.

        Dense values are gathered at ``ACTNUM``-active logical indices in
        ECLIPSE/Fortran order. Point-layout values already use that order and
        therefore pass through unchanged after validation. Any trailing axes
        (for example time and output channels) are preserved.

        This is a discrete cell-centered projection, not interpolation to
        arbitrary physical coordinates. Use :meth:`active_cell_metadata` to
        associate every returned row with its physical cell center.
        """
        if not isinstance(values, Tensor):
            raise TypeError("values must be a torch.Tensor")
        cell_axis = 1 if batched else 0
        if values.ndim <= cell_axis:
            raise ValueError(
                f"{'batched' if batched else 'unbatched'} values must have at "
                f"least {cell_axis + 1} dimensions, got shape {tuple(values.shape)}"
            )

        if self.layout == "points":
            if values.shape[cell_axis] != self.grid.num_active:
                raise ValueError(
                    f"point values have {values.shape[cell_axis]} cells on axis "
                    f"{cell_axis}, expected {self.grid.num_active} active cells"
                )
            return values

        spatial_start = 1 if batched else 0
        spatial_end = spatial_start + 3
        if values.ndim < spatial_end:
            raise ValueError(
                f"dense {'batched' if batched else 'unbatched'} values must have "
                f"three spatial axes, got shape {tuple(values.shape)}"
            )
        spatial_shape = tuple(values.shape[spatial_start:spatial_end])
        if spatial_shape != self.grid.grid_shape:
            raise ValueError(
                f"dense values have spatial shape {spatial_shape}, expected "
                f"reservoir grid shape {self.grid.grid_shape}"
            )
        logical = self.grid.logical_indices.to(device=values.device)
        i, j, k = logical.unbind(dim=1)
        if batched:
            return values[:, i, j, k, ...]
        return values[i, j, k, ...]

    def denormalize_targets(self, values: Tensor) -> Tensor:
        """Undo z-score normalization and restore the prepared target scale.

        The operation is intentionally independent of spatial representation,
        so callers may denormalize either before or after active-cell
        projection. Configured channel transformations such as ``log10`` remain
        applied; use :meth:`restore_target_units` when simulator-output units
        are required. Datasets constructed with ``normalize=False`` pass
        through unchanged.
        """
        if not isinstance(values, Tensor):
            raise TypeError("values must be a torch.Tensor")
        if self._stats is None:
            return values
        mean = self._stats.output_mean.to(values)
        std = self._stats.output_std.to(values)
        if self.num_output_channels == 1:
            if mean.numel() != 1 or std.numel() != 1:
                raise ValueError(
                    "single-output normalization statistics must be scalar"
                )
            return values * std.reshape(()) + mean.reshape(())
        if values.ndim < 1 or values.shape[-1] != self.num_output_channels:
            raise ValueError(
                f"joint target values must end with {self.num_output_channels} "
                f"channels, got shape {tuple(values.shape)}"
            )
        shape = (1,) * (values.ndim - 1) + (self.num_output_channels,)
        return values * std.reshape(shape) + mean.reshape(shape)

    def restore_target_units(
        self, values: Tensor, *, normalized: bool = True
    ) -> Tensor:
        """Restore target values to their original simulator-output scale."""
        restored = self.denormalize_targets(values) if normalized else values
        if self.num_output_channels == 1:
            transform = self.target_channel_specs[0].transform
            return torch.pow(10.0, restored) if transform == "log10" else restored
        if restored.ndim < 1 or restored.shape[-1] != self.num_output_channels:
            raise ValueError(
                f"joint target values must end with {self.num_output_channels} "
                f"channels, got shape {tuple(restored.shape)}"
            )
        channels = []
        for index, spec in enumerate(self.target_channel_specs):
            channel = restored[..., index]
            channels.append(
                torch.pow(10.0, channel) if spec.transform == "log10" else channel
            )
        return torch.stack(channels, dim=-1)

    def active_cell_metadata(self) -> Dict[str, Any]:
        """Describe the physical support of active-cell projected values."""
        return {
            "logical_indices": self.grid.logical_indices,
            "cell_centers": self.grid.cell_centers,
            "cell_measure": self.grid.cell_measure,
            "active_cell_ordering": "eclipse_fortran_active",
            "population_semantics": "actnum_active_cells_only",
            "axis_order": ("i", "j", "k"),
            "physical_axis_order": ("x", "y", "z"),
            "coordinate_units": self.grid.coordinate_units,
            "cell_measure_semantics": self.grid.cell_measure_semantics,
            "grid_shape": self.grid.grid_shape,
            "support_fingerprint": self.grid.support_fingerprint,
            "geometry_fingerprint": self.grid.fingerprint,
            "source_fingerprint": self.grid.source_fingerprint,
        }

    def _format_case(
        self, case: PreparedReservoirCase, *, require_causal_inputs: bool = False
    ) -> Tuple[Tensor, Tensor]:
        """Validate, normalize and lay out an already verified realization."""
        if case.inputs.shape[0] != self.grid.num_active:
            raise ValueError(
                f"prepared case {case.case_id} has {case.inputs.shape[0]} cells; "
                f"geometry has {self.grid.num_active}"
            )
        if case.timestep_ids != self.timestep_ids:
            raise ValueError(f"prepared case {case.case_id} timestep identity differs")
        if case.input_channels != self.input_channel_specs:
            raise ValueError(
                f"prepared case {case.case_id} input channel specifications differ"
            )
        if case.target_channels != self._stored_target_specs:
            raise ValueError(
                f"prepared case {case.case_id} target channel specifications differ"
            )
        inputs, targets = case.inputs, case.targets
        if require_causal_inputs:
            issues = field_only_input_issues(case)
            if issues:
                raise ValueError(
                    f"prepared case {case.case_id} cannot serve a field-only "
                    f"forecast: {'; '.join(issues)}"
                )
        support = case.schedule_support if self._completion_features else None
        if self._completion_features and support is None:
            raise ValueError(
                "Sparse normalization requires declared completion support"
            )
        if self._target_columns is not None:
            targets = targets[..., self._target_columns]
        if self._normalizer is not None:
            from tensordict import TensorDict

            result = self._normalizer(
                TensorDict({"input": inputs, "output": targets}, batch_size=[])
            )
            inputs, targets = result["input"], result["output"]
            if support is not None:
                values = inputs[..., self._completion_features]
                inputs[..., self._completion_features] = values.masked_fill(
                    ~support[..., None], 0.0
                )
        if self.layout == "dense":
            inputs, targets = (
                self._dense(inputs, input_fields=True),
                self._dense(targets),
            )
        if self.num_output_channels == 1:
            targets = targets.squeeze(-1)
        return inputs, targets

    def load_forecast_case(
        self, index: int, *, region_columns: tuple[int, ...] = ()
    ) -> tuple[Tensor, ...]:
        """Read forcing, targets and clock, optionally retaining raw active region columns."""
        record = self.records[index]
        case = load_prepared_case(self.root / record.artifact, record=record)
        view = self if self._grid is not None else self.for_case(record.case_id)
        # Copy only the initial active rows before any normalization or dense filling.
        if region_columns:
            regions = case.inputs[:, 0, region_columns]
        inputs, targets = view._format_case(case, require_causal_inputs=True)
        if region_columns:
            return inputs, targets, case.time_values, regions
        return inputs, targets, case.time_values

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        record = self.records[index]
        case = load_prepared_case(self.root / record.artifact, record=record)
        view = self if self._grid is not None else self.for_case(record.case_id)
        return view._format_case(case)

    @property
    def input_mean(self) -> Optional[Tensor]:
        """Return the fitted input-channel means, if available."""
        return None if self._stats is None else self._stats.input_mean

    @property
    def input_std(self) -> Optional[Tensor]:
        """Return the fitted input-channel standard deviations, if available."""
        return None if self._stats is None else self._stats.input_std

    @property
    def output_mean(self) -> Optional[Tensor]:
        """Return the fitted target-channel means, if available."""
        return None if self._stats is None else self._stats.output_mean

    @property
    def output_std(self) -> Optional[Tensor]:
        """Return the fitted target-channel standard deviations, if available."""
        return None if self._stats is None else self._stats.output_std

    def get_static_mask(self) -> Optional[Tensor]:
        """Return the dense active-cell mask when masking is enabled."""
        if not self.use_mask or self.layout != "dense":
            return None
        return self.grid.active_mask
