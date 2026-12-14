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

"""Validated point-cloud geometry for prepared reservoir grids."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Optional, Tuple

import torch
from torch import Tensor

__all__ = ["PointCloudGeometryData"]

_GEOMETRY_SCHEMA_VERSION = 1


def _tensor_digest(digest: Any, name: str, value: Optional[Tensor]) -> None:
    """Add one optional tensor to a device-independent SHA-256 digest."""
    digest.update(name.encode())
    if value is None:
        digest.update(b"<none>")
        return
    tensor = value.detach().cpu().contiguous()
    digest.update(str(tensor.dtype).encode())
    digest.update(str(tuple(tensor.shape)).encode())
    # hashlib consumes the contiguous buffer directly; avoid allocating another
    # full CPU byte string on every live geometry/hydraulic content check.
    digest.update(tensor.view(torch.uint8).numpy())


@dataclass(frozen=True)
class PointCloudGeometryData:
    """Validated, fingerprinted geometry for one fixed point-cloud support.

    Prepared reservoir grids supply the coordinate frame, active-cell ordering,
    cell measures, and connection semantics.
    """

    points: Tensor
    weights: Tensor
    edges: Optional[Tensor] = None
    edge_weights: Optional[Tensor] = None
    logical_indices: Optional[Tensor] = None
    coordinate_frame: str = "unspecified"
    coordinate_transform: str = "unspecified"
    axis_order: Tuple[str, ...] = ()
    coordinate_units: Tuple[str, ...] = ()
    point_ordering: str = "dataset_row_order"
    population_semantics: str = "unspecified"
    weight_semantics: str = "unspecified"
    connectivity_semantics: str = ""
    edge_weight_semantics: str = ""
    grid_shape: Optional[Tuple[int, ...]] = None
    source_fingerprint: Optional[str] = None
    schema_version: int = _GEOMETRY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Normalize immutable metadata and refuse inconsistent geometry."""
        if self.schema_version != _GEOMETRY_SCHEMA_VERSION:
            raise ValueError(
                f"Point-cloud geometry schema_version={self.schema_version}; "
                f"expected {_GEOMETRY_SCHEMA_VERSION}."
            )
        if not torch.is_tensor(self.points) or not torch.is_tensor(self.weights):
            raise ValueError("Point coordinates and weights must be tensors.")
        if (
            self.points.ndim != 2
            or self.points.shape[0] < 1
            or self.points.shape[1] < 1
        ):
            raise ValueError(
                f"Point coordinates must have shape (N, D), got "
                f"{tuple(self.points.shape)}."
            )
        count, dimension = self.points.shape
        if self.weights.ndim != 1 or self.weights.shape[0] != count:
            raise ValueError(
                f"Point weights must have shape ({count},), got "
                f"{tuple(self.weights.shape)}."
            )
        if not torch.is_floating_point(self.points) or not torch.is_floating_point(
            self.weights
        ):
            raise ValueError("Point coordinates and weights must be floating tensors.")
        if not bool(torch.isfinite(self.points).all()) or not bool(
            torch.isfinite(self.weights).all()
        ):
            raise ValueError("Point coordinates and weights must be finite.")
        if bool((self.weights < 0).any()) or not bool((self.weights > 0).any()):
            raise ValueError(
                "Point weights must be non-negative with at least one positive."
            )

        if isinstance(self.axis_order, str) or any(
            not isinstance(value, str) for value in self.axis_order
        ):
            raise ValueError("axis_order must be a sequence of strings.")
        if isinstance(self.coordinate_units, str) or any(
            not isinstance(value, str) for value in self.coordinate_units
        ):
            raise ValueError("coordinate_units must be a sequence of strings.")
        axis_order = tuple(self.axis_order) or tuple(
            f"axis_{index}" for index in range(dimension)
        )
        coordinate_units = tuple(self.coordinate_units) or (
            ("unspecified",) * dimension
        )
        if len(axis_order) != dimension or len(set(axis_order)) != dimension:
            raise ValueError(
                f"axis_order must name {dimension} unique axes, got {axis_order}."
            )
        if len(coordinate_units) != dimension or any(
            not value for value in coordinate_units
        ):
            raise ValueError(
                f"coordinate_units must name {dimension} nonempty units, got "
                f"{coordinate_units}."
            )
        object.__setattr__(self, "axis_order", axis_order)
        object.__setattr__(self, "coordinate_units", coordinate_units)

        for name in (
            "coordinate_frame",
            "coordinate_transform",
            "point_ordering",
            "population_semantics",
            "weight_semantics",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string.")

        grid_shape = None
        if self.grid_shape is not None:
            if any(
                isinstance(value, bool) or not isinstance(value, Integral)
                for value in self.grid_shape
            ):
                raise ValueError("grid_shape extents must be integers.")
            grid_shape = tuple(int(value) for value in self.grid_shape)
            if len(grid_shape) != dimension or any(value < 1 for value in grid_shape):
                raise ValueError(
                    f"grid_shape must contain {dimension} positive extents, got "
                    f"{grid_shape}."
                )
        object.__setattr__(self, "grid_shape", grid_shape)

        if self.logical_indices is not None:
            logical = self.logical_indices
            if (
                not torch.is_tensor(logical)
                or logical.ndim != 2
                or tuple(logical.shape) != (count, dimension)
                or logical.dtype not in (torch.int32, torch.int64)
            ):
                shape = tuple(logical.shape) if torch.is_tensor(logical) else None
                raise ValueError(
                    f"logical_indices must be an integer ({count}, {dimension}) "
                    f"tensor, got {shape}."
                )
            if torch.unique(logical, dim=0).shape[0] != count:
                raise ValueError("logical_indices repeats a point identity.")
            if grid_shape is not None:
                extent = torch.tensor(grid_shape, device=logical.device)
                if bool((logical < 0).any()) or bool((logical >= extent).any()):
                    raise ValueError(
                        "logical_indices contains a cell outside grid_shape."
                    )
        elif torch.unique(self.points, dim=0).shape[0] != count:
            raise ValueError("Point coordinates repeat without stable cell identities.")

        if not isinstance(self.connectivity_semantics, str) or not isinstance(
            self.edge_weight_semantics, str
        ):
            raise ValueError(
                "connectivity_semantics and edge_weight_semantics must be strings."
            )
        connectivity = self.connectivity_semantics.strip() or (
            "absent" if self.edges is None else "unspecified"
        )
        edge_semantics = self.edge_weight_semantics.strip() or (
            "absent" if self.edge_weights is None else "unspecified"
        )
        object.__setattr__(self, "connectivity_semantics", connectivity)
        object.__setattr__(self, "edge_weight_semantics", edge_semantics)

        if self.edges is None:
            if self.edge_weights is not None:
                raise ValueError("edge_weights requires connectivity edges.")
            if connectivity != "absent" or edge_semantics != "absent":
                raise ValueError(
                    "Geometry without edges must declare connectivity and edge "
                    "weight semantics as 'absent'."
                )
        else:
            edges = self.edges
            if not torch.is_tensor(edges) or edges.ndim != 2 or edges.shape[0] != 2:
                shape = tuple(edges.shape) if torch.is_tensor(edges) else None
                raise ValueError(
                    f"Connectivity edges must have shape (2, E), got {shape}."
                )
            if edges.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    f"Connectivity edges must be integer, got {edges.dtype}."
                )
            if edges.shape[1] < 1:
                raise ValueError("Connectivity edges must not be empty.")
            if int(edges.min()) < 0 or int(edges.max()) >= count:
                raise ValueError(
                    f"Connectivity indexes outside the point range 0..{count - 1}."
                )
            if bool((edges[0] == edges[1]).any()):
                raise ValueError("Connectivity contains a self-loop.")
            if connectivity == "absent":
                raise ValueError(
                    "Connectivity edges cannot declare semantics='absent'."
                )

            if self.edge_weights is not None:
                edge_weights = self.edge_weights
                if not torch.is_tensor(edge_weights) or edge_weights.ndim != 1:
                    shape = (
                        tuple(edge_weights.shape)
                        if torch.is_tensor(edge_weights)
                        else None
                    )
                    raise ValueError(f"Edge weights must have shape (E,), got {shape}.")
                if edge_weights.shape[0] != edges.shape[1]:
                    raise ValueError(
                        f"Edge weights have {edge_weights.shape[0]} entries for "
                        f"{edges.shape[1]} edges."
                    )
                if not torch.is_floating_point(edge_weights):
                    raise ValueError("Edge weights must be a floating tensor.")
                if not bool(torch.isfinite(edge_weights).all()):
                    raise ValueError("Edge weights must be finite.")
                if edge_semantics == "absent":
                    raise ValueError("Edge weights cannot declare semantics='absent'.")
            elif edge_semantics != "absent":
                raise ValueError(
                    "Connectivity without edge weights must declare edge weight "
                    "semantics as 'absent'."
                )

        if self.source_fingerprint is not None:
            if not isinstance(self.source_fingerprint, str) or not (
                self.source_fingerprint.strip()
            ):
                raise ValueError("source_fingerprint must be nonempty when provided.")

    @property
    def fingerprint(self) -> str:
        """Return a stable identity over tensor content and declared semantics."""
        digest = hashlib.sha256()
        metadata = {
            "axis_order": self.axis_order,
            "connectivity_semantics": self.connectivity_semantics,
            "coordinate_frame": self.coordinate_frame,
            "coordinate_transform": self.coordinate_transform,
            "coordinate_units": self.coordinate_units,
            "edge_weight_semantics": self.edge_weight_semantics,
            "grid_shape": self.grid_shape,
            "point_ordering": self.point_ordering,
            "population_semantics": self.population_semantics,
            "schema_version": self.schema_version,
            "source_fingerprint": self.source_fingerprint,
            "weight_semantics": self.weight_semantics,
        }
        digest.update(json.dumps(metadata, sort_keys=True).encode())
        _tensor_digest(digest, "points", self.points)
        _tensor_digest(digest, "weights", self.weights)
        _tensor_digest(digest, "edges", self.edges)
        _tensor_digest(digest, "edge_weights", self.edge_weights)
        _tensor_digest(digest, "logical_indices", self.logical_indices)
        return digest.hexdigest()

    def to(self, device: Any) -> "PointCloudGeometryData":
        """Move geometry tensors without changing metadata or identity."""
        moved = PointCloudGeometryData(
            points=self.points.to(device),
            weights=self.weights.to(device),
            edges=None if self.edges is None else self.edges.to(device),
            edge_weights=(
                None if self.edge_weights is None else self.edge_weights.to(device)
            ),
            logical_indices=(
                None
                if self.logical_indices is None
                else self.logical_indices.to(device)
            ),
            coordinate_frame=self.coordinate_frame,
            coordinate_transform=self.coordinate_transform,
            axis_order=self.axis_order,
            coordinate_units=self.coordinate_units,
            point_ordering=self.point_ordering,
            population_semantics=self.population_semantics,
            weight_semantics=self.weight_semantics,
            connectivity_semantics=self.connectivity_semantics,
            edge_weight_semantics=self.edge_weight_semantics,
            grid_shape=self.grid_shape,
            source_fingerprint=self.source_fingerprint,
            schema_version=self.schema_version,
        )
        if moved.fingerprint != self.fingerprint:
            raise RuntimeError("Moving point-cloud geometry changed its fingerprint.")
        return moved
