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

"""Simulator-neutral reservoir-grid handoff for preparation.

The PhysicsNeMo reservoir examples already read OPM/ECLIPSE output through
``sim_utils.EclReader`` and construct geometry through ``sim_utils.Grid``.  This
module adapts that existing grid object into a small validated value instead of
reimplementing the binary reader or corner-point geometry calculations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from nof.data.runtime_contracts import PointCloudGeometryData

__all__ = [
    "DEFAULT_GEOMETRY_TOLERANCE",
    "GridRepresentationDecision",
    "ReservoirGridData",
    "reservoir_grid_from_sim_utils",
    "select_grid_representation",
]

DEFAULT_GEOMETRY_TOLERANCE = 1.0e-6


def _native_contiguous_array(values: Any, *, dtype: Any = None) -> np.ndarray:
    """Return a writable, C-contiguous array in the host's native byte order.

    OPM/ECLIPSE output commonly stores numeric keywords in big-endian order.
    ``sim_utils`` preserves that dtype metadata, while PyTorch deliberately
    refuses non-native NumPy arrays.  Normalize once at this simulator boundary
    before constructing tensors.  This stays on the CPU because the reader
    already materializes host arrays; GPU transfer belongs after this handoff.
    """
    array = np.asarray(values, dtype=dtype)
    if not array.dtype.isnative:
        array = array.byteswap().view(array.dtype.newbyteorder("="))
    array = np.ascontiguousarray(array)
    if not array.flags.writeable:
        array = array.copy()
    return array


def _logical_indices(mask: Tensor) -> Tensor:
    """Return active logical cells in ECLIPSE/Fortran linear order."""
    nx, ny, _ = mask.shape
    flat = torch.nonzero(mask.permute(2, 1, 0).reshape(-1), as_tuple=False).flatten()
    return torch.stack((flat % nx, (flat // nx) % ny, flat // (nx * ny)), dim=-1).to(
        torch.long
    )


def _tensor_digest(digest: Any, name: str, value: Optional[Tensor]) -> None:
    digest.update(name.encode())
    if value is None:
        digest.update(b"<none>")
        return
    tensor = value.detach().cpu().contiguous()
    digest.update(str(tensor.dtype).encode())
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(tensor.view(torch.uint8).numpy().tobytes())


@dataclass(frozen=True)
class ReservoirGridData:
    """One realization's static reservoir geometry in active-cell row order."""

    grid_shape: Tuple[int, int, int]
    active_mask: Tensor
    logical_indices: Tensor
    cell_centers: Tensor
    cell_measure: Tensor
    edges: Optional[Tensor] = None
    edge_weights: Optional[Tensor] = None
    cell_measure_semantics: str = "pore_volume"
    connectivity_semantics: str = "sim_utils_grid_connections"
    edge_weight_semantics: str = "transmissibility"
    has_non_neighbor_connections: bool = False
    coordinate_units: Tuple[str, str, str] = (
        "simulator_length_unit",
        "simulator_length_unit",
        "simulator_length_unit",
    )
    source: str = "sim_utils.Grid"
    source_fingerprint: Optional[str] = None

    def __post_init__(self) -> None:
        shape = tuple(int(value) for value in self.grid_shape)
        if len(shape) != 3 or any(value < 1 for value in shape):
            raise ValueError(
                f"grid_shape must contain three positive extents, got {shape}"
            )
        object.__setattr__(self, "grid_shape", shape)
        if (
            self.active_mask.dtype != torch.bool
            or tuple(self.active_mask.shape) != shape
        ):
            raise ValueError(
                f"active_mask must be boolean with shape {shape}, got "
                f"{tuple(self.active_mask.shape)} and {self.active_mask.dtype}"
            )
        expected = _logical_indices(self.active_mask)
        if not torch.equal(self.logical_indices.to(torch.long), expected):
            raise ValueError(
                "logical_indices must enumerate active_mask exactly once in "
                "ECLIPSE/Fortran order"
            )
        count = int(expected.shape[0])
        if count < 1:
            raise ValueError("reservoir grid must contain at least one active cell")
        if (
            self.cell_centers.ndim != 2
            or tuple(self.cell_centers.shape) != (count, 3)
            or not torch.is_floating_point(self.cell_centers)
            or not bool(torch.isfinite(self.cell_centers).all())
        ):
            raise ValueError(
                f"cell_centers must be a finite floating ({count}, 3) tensor"
            )
        if (
            self.cell_measure.ndim != 1
            or self.cell_measure.shape[0] != count
            or not torch.is_floating_point(self.cell_measure)
            or not bool(torch.isfinite(self.cell_measure).all())
            or bool((self.cell_measure <= 0).any())
        ):
            raise ValueError(
                f"cell_measure must be a finite positive ({count},) tensor"
            )
        for name in (
            "cell_measure_semantics",
            "connectivity_semantics",
            "edge_weight_semantics",
            "source",
        ):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be nonempty")
        units = tuple(str(value) for value in self.coordinate_units)
        if len(units) != 3 or any(not value for value in units):
            raise ValueError("coordinate_units must contain three nonempty values")
        object.__setattr__(self, "coordinate_units", units)

        if self.edges is None:
            if self.edge_weights is not None:
                raise ValueError("edge_weights requires edges")
            object.__setattr__(self, "connectivity_semantics", "absent")
            object.__setattr__(self, "edge_weight_semantics", "absent")
        else:
            edges = self.edges
            if (
                edges.ndim != 2
                or edges.shape[0] != 2
                or edges.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("edges must be an integer tensor with shape (2, E)")
            if edges.shape[1] < 1:
                raise ValueError("edges must be None rather than empty")
            if bool((edges < 0).any()) or bool((edges >= count).any()):
                raise ValueError("edges contains an active-cell index outside the grid")
            if bool((edges[0] == edges[1]).any()):
                raise ValueError("edges contains a self-loop")
            if self.edge_weights is not None:
                weights = self.edge_weights
                if (
                    weights.ndim != 1
                    or weights.shape[0] != edges.shape[1]
                    or not torch.is_floating_point(weights)
                    or not bool(torch.isfinite(weights).all())
                    or bool((weights < 0).any())
                ):
                    raise ValueError(
                        "edge_weights must be finite, non-negative, and match edges"
                    )
            else:
                object.__setattr__(self, "edge_weight_semantics", "absent")

    @property
    def num_active(self) -> int:
        """Number of active reservoir cells."""
        return int(self.logical_indices.shape[0])

    @property
    def support_fingerprint(self) -> str:
        """Identity of the grid support, excluding realization properties.

        Pore volume and transmissibility can vary across realizations. This
        identity covers the shared active cells, coordinates and connections.
        """
        digest = hashlib.sha256()
        metadata = {
            "connectivity_semantics": self.connectivity_semantics,
            "coordinate_units": self.coordinate_units,
            "grid_shape": self.grid_shape,
            "has_non_neighbor_connections": self.has_non_neighbor_connections,
            "source": self.source,
        }
        digest.update(json.dumps(metadata, sort_keys=True).encode())
        for name in (
            "active_mask",
            "logical_indices",
            "cell_centers",
            "edges",
        ):
            _tensor_digest(digest, name, getattr(self, name))
        return digest.hexdigest()

    @property
    def fingerprint(self) -> str:
        """Full mapping identity, including realization-dependent properties."""
        digest = hashlib.sha256()
        metadata = {
            "cell_measure_semantics": self.cell_measure_semantics,
            "connectivity_semantics": self.connectivity_semantics,
            "coordinate_units": self.coordinate_units,
            "edge_weight_semantics": self.edge_weight_semantics,
            "grid_shape": self.grid_shape,
            "has_non_neighbor_connections": self.has_non_neighbor_connections,
            "source": self.source,
            "source_fingerprint": self.source_fingerprint,
        }
        digest.update(json.dumps(metadata, sort_keys=True).encode())
        for name in (
            "active_mask",
            "logical_indices",
            "cell_centers",
            "cell_measure",
            "edges",
            "edge_weights",
        ):
            _tensor_digest(digest, name, getattr(self, name))
        return digest.hexdigest()

    def point_cloud_geometry(
        self,
        *,
        coordinate_frame: str = "normalized_logical_index",
        edge_weight_transform: str = "log10",
    ) -> PointCloudGeometryData:
        """Build the existing model geometry contract without losing topology.

        Select normalized logical indices or physical cell centers. Both use
        the same active-cell ordering and connection endpoints.
        """
        coordinate_frame = str(coordinate_frame).strip().lower()
        if coordinate_frame == "normalized_logical_index":
            extent = self.logical_indices.new_tensor(
                [max(value - 1, 1) for value in self.grid_shape]
            )
            points = self.logical_indices.to(torch.float32) / extent
            transform = "ijk / max(grid_shape - 1, 1)"
            axis_order = ("i", "j", "k")
            units = ("dimensionless",) * 3
        elif coordinate_frame == "physical_cell_center":
            points = self.cell_centers.to(torch.float32)
            transform = "identity"
            axis_order = ("x", "y", "z")
            units = self.coordinate_units
        else:
            raise ValueError(
                "coordinate_frame must be 'normalized_logical_index' or "
                "'physical_cell_center'"
            )
        edge_weight_transform = str(edge_weight_transform).strip().lower()
        if edge_weight_transform not in {"identity", "log10"}:
            raise ValueError("edge_weight_transform must be 'identity' or 'log10'")
        edge_weights = self.edge_weights
        edge_semantics = self.edge_weight_semantics
        if edge_weights is not None and edge_weight_transform == "log10":
            edge_weights = torch.log10(edge_weights.clamp_min(1.0e-10))
            edge_semantics = "log10_transmissibility_floor_1e-10"
        weights = self.cell_measure / self.cell_measure.max()
        return PointCloudGeometryData(
            points=points,
            weights=weights.to(torch.float32),
            edges=None if self.edges is None else self.edges.to(torch.long),
            edge_weights=(
                None if edge_weights is None else edge_weights.to(torch.float32)
            ),
            logical_indices=self.logical_indices.to(torch.long),
            coordinate_frame=coordinate_frame,
            coordinate_transform=transform,
            axis_order=axis_order,
            coordinate_units=units,
            point_ordering="fortran_active",
            population_semantics="actnum_active_cells_only",
            weight_semantics=f"{self.cell_measure_semantics}_divided_by_active_max",
            connectivity_semantics=(
                "absent" if self.edges is None else self.connectivity_semantics
            ),
            edge_weight_semantics=(
                "absent" if edge_weights is None else edge_semantics
            ),
            grid_shape=self.grid_shape,
            source_fingerprint=self.fingerprint,
        )


def reservoir_grid_from_sim_utils(
    grid: Any,
    *,
    coordinate_units: Tuple[str, str, str] = (
        "simulator_length_unit",
        "simulator_length_unit",
        "simulator_length_unit",
    ),
    source_fingerprint: Optional[str] = None,
) -> ReservoirGridData:
    """Adapt the existing PhysicsNeMo ``sim_utils.Grid`` public surface."""
    shape = tuple(int(getattr(grid, name)) for name in ("nx", "ny", "nz"))
    total = int(np.prod(shape))
    active_flat = _native_contiguous_array(grid.actnum_bool, dtype=bool).reshape(-1)
    if active_flat.size != total:
        raise ValueError(
            f"sim_utils.Grid actnum has {active_flat.size} cells, expected {total}"
        )
    active_mask = torch.from_numpy(
        _native_contiguous_array(active_flat.reshape(shape, order="F"))
    )
    logical = _logical_indices(active_mask)
    count = int(logical.shape[0])

    center_columns = [np.asarray(getattr(grid, name)).reshape(-1) for name in "XYZ"]
    if any(column.size != count for column in center_columns):
        sizes = tuple(int(column.size) for column in center_columns)
        raise ValueError(
            f"sim_utils.Grid active cell centers have sizes {sizes}, expected {count}"
        )
    centers = torch.from_numpy(
        _native_contiguous_array(np.column_stack(center_columns))
    ).to(torch.float64)

    porv = np.asarray(grid.porv).reshape(-1)
    if porv.size == total:
        porv = porv[active_flat]
    elif porv.size != count:
        raise ValueError(
            f"sim_utils.Grid PORV has {porv.size} entries, expected {total} or {count}"
        )
    measure = torch.from_numpy(_native_contiguous_array(porv)).to(torch.float64)

    connections, transmissibility = grid.get_conx_tran()
    connection_array = np.asarray(connections)
    edges = edge_weights = None
    if connection_array.size:
        if connection_array.ndim != 2 or connection_array.shape[1] != 2:
            raise ValueError("sim_utils.Grid connections must have shape (E, 2)")
        edges = torch.from_numpy(_native_contiguous_array(connection_array.T)).to(
            torch.long
        )
        if transmissibility is not None:
            values = np.asarray(transmissibility).reshape(-1)
            if values.size != connection_array.shape[0]:
                raise ValueError(
                    "sim_utils.Grid transmissibility count does not match connections"
                )
            edge_weights = torch.from_numpy(_native_contiguous_array(values)).to(
                torch.float64
            )

    has_nnc = (
        bool(getattr(grid, "NNC", False)) and int(getattr(grid, "num_NNCs", 0)) > 0
    )
    return ReservoirGridData(
        grid_shape=shape,
        active_mask=active_mask,
        logical_indices=logical,
        cell_centers=centers,
        cell_measure=measure,
        edges=edges,
        edge_weights=edge_weights,
        has_non_neighbor_connections=has_nnc,
        coordinate_units=coordinate_units,
        source_fingerprint=source_fingerprint,
    )


@dataclass(frozen=True)
class GridRepresentationDecision:
    """Conservative choice between native convolution and point mapping."""

    layout: str
    reason: str
    coordinate_axes: Optional[Tuple[Tensor, Tensor, Tensor]] = None
    max_axis_residual: Optional[float] = None


def _rectilinear_axes(
    grid: ReservoirGridData, *, atol: float, rtol: float
) -> Tuple[Optional[Tuple[Tensor, Tensor, Tensor]], float, str]:
    axes = []
    maximum = 0.0
    for dimension, extent in enumerate(grid.grid_shape):
        indices = grid.logical_indices[:, dimension]
        present = torch.unique(indices, sorted=True)
        expected = torch.arange(extent, device=indices.device)
        if not torch.equal(present, expected):
            return (
                None,
                maximum,
                f"axis {dimension} has no active witness for every index",
            )
        coordinate = grid.cell_centers[:, dimension]
        axis = torch.stack([coordinate[indices == index].mean() for index in expected])
        residual = float((coordinate - axis.index_select(0, indices)).abs().max())
        maximum = max(maximum, residual)
        scale = max(
            float(coordinate.abs().max()),
            float(axis.max() - axis.min()),
            1.0,
        )
        tolerance = float(atol) + float(rtol) * scale
        if residual > tolerance:
            return (
                None,
                maximum,
                f"coordinate {dimension} depends on another logical axis "
                f"(residual {residual:.6g} > {tolerance:.6g})",
            )
        if extent > 1:
            delta = torch.diff(axis)
            monotone = bool((delta > tolerance).all()) or bool(
                (delta < -tolerance).all()
            )
            if not monotone:
                return (
                    None,
                    maximum,
                    f"coordinate axis {dimension} is not monotone",
                )
        axes.append(axis)
    return tuple(axes), maximum, "axis-aligned rectilinear cell centers"


def select_grid_representation(
    grid: ReservoirGridData,
    *,
    requested: str = "auto",
    atol: float = DEFAULT_GEOMETRY_TOLERANCE,
    rtol: float = DEFAULT_GEOMETRY_TOLERANCE,
) -> GridRepresentationDecision:
    """Select dense only when native convolution is geometrically justified."""
    requested = str(requested).strip().lower()
    if requested not in {"auto", "dense", "points"}:
        raise ValueError(
            "requested representation must be 'auto', 'dense', or 'points'"
        )
    if requested == "points":
        return GridRepresentationDecision(
            "points", "point mapping explicitly requested"
        )

    axes, residual, reason = _rectilinear_axes(grid, atol=atol, rtol=rtol)
    if grid.has_non_neighbor_connections:
        reason = (
            "non-neighbor connections are not representable by native dense topology"
        )
        axes = None
    if axes is None:
        if requested == "dense":
            raise ValueError(
                f"dense representation is incompatible with this grid: {reason}"
            )
        return GridRepresentationDecision("points", reason, max_axis_residual=residual)
    return GridRepresentationDecision(
        "dense",
        reason,
        coordinate_axes=axes,
        max_axis_residual=residual,
    )
