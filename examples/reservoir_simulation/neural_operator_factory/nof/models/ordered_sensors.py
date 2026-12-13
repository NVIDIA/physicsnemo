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

"""Bind named field channels and exact logical or latent sensor locations."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from jaxtyping import Float, Int
from torch import Tensor

from .mionet_inputs import resolve_branch_channels


def _flat_ijk(ijk: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Convert I, J, K to the spatial flattening order of channel-last grids."""
    return (ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2]


@dataclass(frozen=True)
class SensorLocations:
    r"""Explicit, ordered zero-based addresses in one sensor domain.

    Parameters
    ----------
    domain : str
        ``active_cells`` for native geometry or ``latent_grid`` for encoded values.
    locations : tuple[tuple[int, int, int], ...]
        Nonempty unique IJK addresses, retained in their declared order.
    """

    domain: str
    locations: tuple[tuple[int, int, int], ...]

    def __post_init__(self) -> None:
        """Freeze valid IJK locations in their declared order."""
        if self.domain not in ("active_cells", "latent_grid"):
            raise ValueError("Sensor domain must be active_cells or latent_grid")
        if not isinstance(self.locations, (list, tuple)) or not self.locations:
            raise ValueError(
                "Sensor locations must be a nonempty ordered list of IJK addresses"
            )
        rows = []
        for ijk in self.locations:
            if (
                not isinstance(ijk, (list, tuple))
                or len(ijk) != 3
                or any(type(i) is not int or i < 0 for i in ijk)
            ):
                raise ValueError(
                    "Each sensor location needs three nonnegative integer IJK indices"
                )
            rows.append(tuple(ijk))
        if len(set(rows)) != len(rows):
            raise ValueError("Duplicate sensor locations in one branch")
        object.__setattr__(self, "locations", tuple(rows))

    def contract(self) -> dict[str, Any]:
        r"""Serialize the sensor identity for NoF checkpoint admission.

        Returns
        -------
        dict[str, Any]
            Domain and ordered IJK locations as JSON-compatible values.
        """
        return {
            "domain": self.domain,
            "locations": [list(ijk) for ijk in self.locations],
        }

    def bind(
        self,
        grid_shape: Sequence[int],
        support: Tensor,
        logical_indices: Int[Tensor, "points 3"] | None = None,
    ) -> Int[Tensor, "..."]:
        r"""Resolve supported grid positions or corresponding active-point rows.

        Parameters
        ----------
        grid_shape : Sequence[int]
            Three positive IJK extents of the sensor domain.
        support : torch.Tensor
            Boolean support mask, shaped like the grid or its flattened values.
        logical_indices : torch.Tensor or None, optional
            Long ``(N, 3)`` IJK addresses in active-point row order. When omitted,
            indices address the flattened I, J, K axes of dense or latent values.

        Returns
        -------
        torch.Tensor
            Long gather indices on the support device in declared sensor order.

        Raises
        ------
        ValueError
            If locations are unsupported or point rows do not cover the active
            grid exactly once.
        """
        shape = tuple(grid_shape)
        if len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("Sensor grid shape must have three positive extents")
        if support.dtype != torch.bool or tuple(support.shape) not in (
            shape,
            (math.prod(shape),),
        ):
            raise ValueError("Sensor support must describe the entire declared grid")

        if any(any(i >= n for i, n in zip(ijk, shape)) for ijk in self.locations):
            raise ValueError(f"{self.domain} sensor outside grid shape {shape}")
        ijk = torch.tensor(self.locations, dtype=torch.long, device=support.device)
        selected = _flat_ijk(ijk, shape)
        mask = support.reshape(-1)
        if not bool(mask.index_select(0, selected).all()):
            raise ValueError(
                f"{self.domain} sensor is inactive or has zero encoding support"
            )
        if logical_indices is None:
            return selected
        if self.domain != "active_cells":
            raise ValueError("Only active-cell sensors can resolve direct point rows")
        if (
            logical_indices.ndim != 2
            or logical_indices.shape[1] != 3
            or logical_indices.dtype != torch.long
            or not logical_indices.shape[0]
        ):
            raise ValueError(
                "Sensor point geometry requires integer (N,3) logical addresses"
            )
        rows = logical_indices.to(device=support.device)
        if bool(((rows < 0) | (rows >= rows.new_tensor(shape))).any()):
            raise ValueError(
                "Sensor point geometry contains an out-of-range logical address"
            )
        flat_rows = _flat_ijk(rows, shape)
        ids, order = flat_rows.sort()
        if (
            bool((ids[1:] == ids[:-1]).any())
            or len(ids) != int(mask.count_nonzero())
            or not bool(mask.index_select(0, ids).all())
        ):
            raise ValueError(
                "Sensor point rows must cover the active grid exactly once"
            )
        return order.index_select(0, torch.searchsorted(ids, selected))


def parse_sensor_locations(branch: Mapping[str, Any]) -> SensorLocations:
    r"""Read ordered three-dimensional sensor addresses from one branch.

    Parameters
    ----------
    branch : Mapping[str, Any]
        Branch configuration containing ``sensors.domain`` and ``sensors.locations``.

    Returns
    -------
    SensorLocations
        Validated, immutable sensor locations in the configured order.
    """
    spec = branch.get("sensors")
    if not isinstance(spec, Mapping) or set(spec) != {"domain", "locations"}:
        raise ValueError("Branch sensors must declare domain and locations")
    return SensorLocations(spec["domain"], spec["locations"])


@dataclass(frozen=True)
class SensorBranch:
    r"""Resolved channel and sensor identity for one native vector branch.

    Parameters
    ----------
    locations : SensorLocations
        Ordered addresses in the branch's declared domain.
    channels : tuple[str, ...]
        Qualified channel names in branch order.
    indices : tuple[int, ...]
        Positions in forcing, feedback, then previous-state channel order.
    width : int
        Sensor count times history length times selected channel count.
    """

    locations: SensorLocations
    channels: tuple[str, ...]
    indices: tuple[int, ...]
    width: int


def resolve_sensor_branches(
    arch: Mapping[str, Any], forcing_names: Sequence[str], target_names: Sequence[str]
) -> tuple[SensorBranch, ...]:
    r"""Bind vector branches to prepared forcing and prior-state channel order.

    Parameters
    ----------
    arch : Mapping[str, Any]
        Sensor branches and positive ``input_window`` report count.
    forcing_names : Sequence[str]
        Prepared forcing names followed by enabled feedback names.
    target_names : Sequence[str]
        Previous-state fields in prepared target order.

    Returns
    -------
    tuple[SensorBranch, ...]
        One DeepONet branch or two independently ordered MIONet branches.
    """
    window = arch.get("input_window", 1)
    if type(window) is not int or window < 1:
        raise ValueError("Sensor input_window must be a positive integer")
    names = ("branch1", "branch2") if arch.get("branch2") is not None else ("branch1",)
    channels = resolve_branch_channels(arch, names, forcing_names, target_names)
    branches = []
    for name, (ordered, indices) in zip(names, channels, strict=True):
        locations = parse_sensor_locations(arch[name])
        width = len(locations.locations) * window * len(ordered)
        branches.append(SensorBranch(locations, ordered, indices, width))
    return tuple(branches)


def gather_sensor_vector(
    values: Float[Tensor, "batch *spatial history channels"],
    indices: Int[Tensor, "..."],
    channel_indices: Int[Tensor, "..."] | None = None,
) -> Float[Tensor, "batch features"]:
    r"""Gather sensor-major, oldest-report-major, channel-major branch vectors.

    Parameters
    ----------
    values : torch.Tensor
        Dense/latent ``(B, I, J, K, L, C)`` or active-point ``(B, N, L, C)`` values.
    indices : torch.Tensor
        Long, one-dimensional location indices bound for the current geometry.
    channel_indices : torch.Tensor or None, optional
        Long channel indices in branch order, or all channels when omitted.

    Returns
    -------
    torch.Tensor
        ``(B, sensors * L * selected_channels)`` vectors. Differentiation scatters
        input gradients back to the selected locations, reports and channels.
    """
    if values.ndim == 6:
        values = values.flatten(1, 3)
    if values.ndim != 4 or indices.dtype != torch.long or indices.ndim != 1:
        raise ValueError(
            "Ordered sensors need spatial history and bound one-dimensional indices"
        )
    if indices.device != values.device:
        raise ValueError("Sensor indices and field values must share a device")
    selected = values.index_select(1, indices)
    if channel_indices is not None:
        selected = selected.index_select(-1, channel_indices)
    return selected.flatten(1)
