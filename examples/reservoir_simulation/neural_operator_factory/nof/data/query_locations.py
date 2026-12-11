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
"""Named, ordered logical coordinates for independent reservoir field queries."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from .reservoir_grid import ReservoirGridData


def normalize_query_locations(value) -> list[dict] | None:
    """Return a JSON-safe ordered table of names and zero-based logical IJK values."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("case.query_locations must be null or a nonempty ordered list")

    locations = []
    names, positions = set(), set()
    for entry in value:
        if not isinstance(entry, Mapping) or set(entry) != {"name", "ijk"}:
            raise ValueError("Each query location requires exactly name and ijk")
        name, ijk = entry["name"], entry["ijk"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each query requires a nonempty name")
        name = name.strip()
        if not isinstance(ijk, (list, tuple)) or len(ijk) != 3:
            raise ValueError("Each query IJK requires three logical coordinates")
        if any(
            type(x) not in (int, float)
            or x < 0
            or (type(x) is float and not math.isfinite(x))
            for x in ijk
        ):
            raise ValueError("Query IJK coordinates must be finite nonnegative numbers")
        # Decide exact cell identity before converting to the field's float32 query frame.
        point = tuple(int(x) if type(x) is float and x.is_integer() else x for x in ijk)
        if name in names or point in positions:
            raise ValueError("Query names and IJK locations must each be unique")
        names.add(name)
        positions.add(point)
        locations.append({"name": name, "ijk": list(point)})
    return locations


def validate_query_bounds(
    locations: Sequence[Mapping], logical_shape: Sequence[int]
) -> None:
    """Check normalized requests against the corresponding training frame's extents."""
    if len(logical_shape) != 3 or any(
        type(n) is not int or n < 1 for n in logical_shape
    ):
        raise ValueError(
            "The logical query envelope must have three positive integer extents"
        )
    for entry in locations:
        if any(x > n - 1 for x, n in zip(entry["ijk"], logical_shape, strict=True)):
            raise ValueError(
                f"Query {entry['name']!r} lies outside the logical training envelope {tuple(logical_shape)}"
            )


def bind_query_locations(
    locations: Sequence[Mapping],
    grid: ReservoirGridData,
    logical_shape: Sequence[int] | None = None,
) -> tuple[Tensor, tuple[int | None, ...]]:
    """Bind logical queries to a common coordinate frame and available active rows.

    The frame uses zero for a singleton axis. Fractional locations, inactive cells
    and locations outside this realization but inside the common envelope receive
    predictions without a simulator reference.
    """
    locations = normalize_query_locations(locations)
    if locations is None:
        raise ValueError("Supply query locations before binding them to a realization")
    shape = grid.grid_shape if logical_shape is None else logical_shape
    validate_query_bounds(locations, shape)
    points = [entry["ijk"] for entry in locations]
    active = grid.logical_indices.long()
    coords = torch.tensor(points, dtype=torch.float32, device=active.device)
    coords = coords / coords.new_tensor([max(n - 1, 1) for n in shape])

    slots = [
        slot
        for slot, p in enumerate(points)
        if all(
            type(x) is int and x < n for x, n in zip(p, grid.grid_shape, strict=True)
        )
    ]
    rows = [None] * len(locations)
    if slots:
        # ReservoirGridData validates that active rows are in ECLIPSE (I-fastest) order.
        ni, nj, _ = grid.grid_shape
        stride = active.new_tensor((1, ni, ni * nj))
        cell_ids = (active * stride).sum(dim=-1)
        requested = (active.new_tensor([points[s] for s in slots]) * stride).sum(dim=-1)
        found = torch.searchsorted(cell_ids, requested).clamp_max(len(cell_ids) - 1)
        matched = torch.where(cell_ids[found] == requested, found, -1).tolist()
        for slot, row in zip(slots, matched, strict=True):
            if row >= 0:
                rows[slot] = row
    return coords, tuple(rows)
