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

"""Optional training losses on decoded fields in simulator units."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from nof.data.prepared_dataset import PreparedReservoirDataset


def valid_field_weight(value):
    """Check that the configured weight stays positive and finite on prepared fields."""
    if (
        type(value) not in (int, float)
        or not 0 < value <= torch.finfo(torch.float32).max
    ):
        return False
    return torch.tensor(float(value), dtype=torch.float32, device="cpu").item() > 0


def resolve_spatial_losses(terms: list, keywords: Sequence[str]) -> list[dict]:
    """Validate coefficients and resolve simulator fields before training starts."""
    if not isinstance(terms, list):
        raise ValueError("training.spatial_losses must be a list")
    resolved = []
    seen = set()
    for item in terms:
        if not isinstance(item, dict):
            raise ValueError("Each spatial loss must specify field, kind and weight")
        kind, field, weight = (item.get(k) for k in ("kind", "field", "weight"))
        if kind not in ("slope", "jump", "integral"):
            raise ValueError(f"Unknown spatial loss kind {kind!r}")
        if not isinstance(field, str) or field.upper() not in keywords:
            raise ValueError(
                f"Spatial loss requires a selected target field: {field!r}"
            )
        field = field.upper()
        if (kind, field) in seen:
            raise ValueError(f"Duplicate spatial loss {kind} for {field}")
        seen.add((kind, field))
        if not valid_field_weight(weight):
            raise ValueError("Spatial loss weight must be finite and positive")
        term = dict(kind=kind, field=field, weight=float(weight))
        if kind == "integral":
            measure = item.get("measure", "uniform")
            if measure not in ("uniform", "pore_volume"):
                raise ValueError("Integral measure must be uniform or pore_volume")
            term["measure"] = measure
        else:
            axes = item.get("axes", ["i", "j", "k"])
            if (
                not isinstance(axes, list)
                or not axes
                or any(axis not in ("i", "j", "k") for axis in axes)
                or len(set(axes)) != len(axes)
            ):
                raise ValueError(
                    "Spatial axes must be a nonempty list of distinct i, j, k"
                )
            term["axes"] = sorted(axes)
        if extra := item.keys() - term.keys():
            raise ValueError(f"Unexpected {kind} settings: {sorted(extra)}")
        resolved.append(term)
    return resolved


def _links(grid, axes, device):
    """Map logical faces and complete centered stencils to original active rows."""
    ijk = grid.logical_indices.cpu().long()
    rows = torch.full(grid.grid_shape, -1, dtype=torch.long, device="cpu")
    rows[tuple(ijk.T)] = torch.arange(len(ijk), device="cpu")
    links = {}
    for kind, axis in axes:
        line = rows.movedim("ijk".index(axis), 0)
        if kind == "jump":
            left, right = line[:-1], line[1:]
            valid = (left >= 0) & (right >= 0)
        else:
            left, right = line[:-2], line[2:]
            valid = (left >= 0) & (line[1:-1] >= 0) & (right >= 0)
        if valid.any():
            links[kind, axis] = torch.stack((left[valid], right[valid])).to(device)
    return links


def _normalized_measure(volume, count, device):
    """Require one finite nonnegative pore volume per active row with positive total."""
    volume = volume.double()
    total = volume.sum()
    if (
        volume.shape != (count,)
        or not torch.isfinite(total)
        or total <= 0
        or (volume < 0).any()
    ):
        raise ValueError(
            "Expected aligned nonnegative pore volumes with finite positive total"
        )
    return (volume / total).to(device)


class SpatialLoss:
    """Bind training terms to one geometry at a time, refreshing measures per case."""

    def __init__(self, terms: list[dict], dataset: PreparedReservoirDataset):
        """Use resolved keyword settings and check availability across the train split."""
        keywords = [c.keyword.upper() for c in dataset.target_channel_specs]
        self.terms = [(keywords.index(t["field"]), t) for t in terms]
        self.axes = {(t["kind"], axis) for t in terms for axis in t.get("axes", [])}
        self.use_volume = any(t.get("measure") == "pore_volume" for t in terms)
        if self.use_volume:
            for name in dataset.case_names:
                dataset.hydraulic_key(name)
        self._grid = None
        self._links = {}
        self._volume = None

    def bind(self, dataset: PreparedReservoirDataset, name: str, device: torch.device):
        """Prepare the current case before iterating its report steps."""
        grid = dataset.grid
        if self.axes and grid is not self._grid:
            self._links = _links(grid, self.axes, device)
            self._grid = grid
        if self.use_volume:
            if grid.cell_measure_semantics != "pore_volume":
                raise ValueError("Integral requires a declared pore_volume measure")
            volume, _ = dataset.hydraulic_properties(name)
            self._volume = _normalized_measure(volume, grid.num_active, device)

    def __call__(self, error: Tensor) -> Tensor:
        """Sum weighted penalties for one lead's active-cell physical errors."""
        # An isolated cell can have no valid pairs. Retain a zero gradient.
        total = error[:0].sum()
        for column, term in self.terms:
            values = error[:, column]
            kind = term["kind"]
            if kind == "integral":
                mean = (
                    values.mean()
                    if term["measure"] == "uniform"
                    else values.double().dot(self._volume)
                )
                penalty = mean.square()
            else:
                pairs = [
                    self._links[kind, axis]
                    for axis in term["axes"]
                    if (kind, axis) in self._links
                ]
                if not pairs:
                    continue
                if kind == "slope":
                    penalty = torch.stack(
                        [
                            ((values[b] - values[a]) * 0.5).square().mean()
                            for a, b in pairs
                        ]
                    ).mean()
                else:
                    penalty = sum(
                        (values[b] - values[a]).abs().sum() for a, b in pairs
                    ) / sum(p.shape[1] for p in pairs)
            total = total + term["weight"] * penalty
        return total
