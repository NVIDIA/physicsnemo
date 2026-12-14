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

"""reservoir-grid contract and representation selection tests."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from nof.data.reservoir_grid import (
    ReservoirGridData,
    reservoir_grid_from_sim_utils,
    select_grid_representation,
)
from sim_utils import Grid


def _grid(*, warped=False, nnc=False, inactive=False):
    shape = (3, 2, 2)
    mask = np.ones(np.prod(shape), dtype=bool)
    if inactive:
        mask[[1, 8]] = False
    logical = np.array(
        [
            (flat % shape[0], (flat // shape[0]) % shape[1], flat // 6)
            for flat in np.flatnonzero(mask)
        ]
    )
    x = np.array([10.0, 20.0, 40.0])[logical[:, 0]]
    y = np.array([100.0, 130.0])[logical[:, 1]]
    z = np.array([1000.0, 900.0])[logical[:, 2]]
    if warped:
        x = x + 0.25 * logical[:, 1]
    connections = np.column_stack(
        (np.arange(len(logical) - 1), np.arange(1, len(logical)))
    )
    return SimpleNamespace(
        nx=shape[0],
        ny=shape[1],
        nz=shape[2],
        actnum_bool=mask,
        X=x,
        Y=y,
        Z=z,
        porv=np.where(mask, np.arange(mask.size) + 1.0, 0.0),
        NNC=nnc,
        num_NNCs=1 if nnc else 0,
        get_conx_tran=lambda: (
            connections,
            np.linspace(1.0, 2.0, connections.shape[0]),
        ),
    )


def _sim_utils_grid(*, pillar_shift=0.0, pillar_xy=None):
    """Construct a tiny corner-point deck through PhysicsNeMo's real Grid."""
    nx, ny, nz = 3, 2, 2
    intehead = np.zeros(11, dtype=np.int32)
    intehead[8:11] = (nx, ny, nz)
    dtype = np.float64 if pillar_xy is None else pillar_xy.dtype
    coord = np.zeros((6, nx + 1, ny + 1), dtype=dtype)
    for i in range(nx + 1):
        for j in range(ny + 1):
            x, y = (i, j) if pillar_xy is None else pillar_xy[i, j]
            coord[:, i, j] = (
                x,
                y,
                0.0,
                x + pillar_shift,
                y,
                float(nz),
            )
    zcorn = np.zeros((2 * nx, 2 * ny, 2 * nz), dtype=np.float64)
    for doubled_k in range(2 * nz):
        zcorn[:, :, doubled_k] = (doubled_k + 1) // 2
    active = nx * ny * nz
    init = {
        "INTEHEAD": intehead,
        "PORV": np.arange(1, active + 1, dtype=np.float64),
        "TRANX": np.ones(active),
        "TRANY": np.ones(active),
        "TRANZ": np.ones(active),
        "TRANNNC": np.array([]),
    }
    egrid = {
        "COORD": coord.reshape(-1, order="F"),
        "ZCORN": zcorn.reshape(-1, order="F"),
        "FILEHEAD": np.zeros(6, dtype=np.int32),
        "NNC1": np.array([], dtype=np.int32),
        "NNC2": np.array([], dtype=np.int32),
    }
    return Grid(init, egrid)


def test_sim_utils_adapter_preserves_active_order_geometry_and_topology():
    """Keep active-cell ordering consistent with cell measures and edge indices."""
    snapshot = reservoir_grid_from_sim_utils(_grid(inactive=True))

    assert snapshot.grid_shape == (3, 2, 2)
    assert snapshot.num_active == 10
    assert snapshot.logical_indices.tolist()[:3] == [[0, 0, 0], [2, 0, 0], [0, 1, 0]]
    assert snapshot.edges.shape == (2, 9)
    assert snapshot.edge_weights.shape == (9,)
    assert snapshot.cell_measure_semantics == "pore_volume"
    assert len(snapshot.fingerprint) == 64


def test_sim_utils_adapter_normalizes_non_native_simulator_arrays():
    """Read grids and transmissibilities independently of simulator byte order."""
    native_grid = _grid(inactive=True)
    native_connections, native_transmissibility = native_grid.get_conx_tran()
    byte_order = ">" if np.little_endian else "<"

    def non_native(values):
        array = np.asarray(values)
        return array.astype(array.dtype.newbyteorder(byte_order))

    payload = vars(native_grid).copy()
    for name in ("X", "Y", "Z", "porv"):
        payload[name] = non_native(payload[name])
    payload["get_conx_tran"] = lambda: (
        non_native(native_connections),
        non_native(native_transmissibility),
    )

    expected = reservoir_grid_from_sim_utils(native_grid)
    actual = reservoir_grid_from_sim_utils(SimpleNamespace(**payload))

    assert actual.fingerprint == expected.fingerprint
    torch.testing.assert_close(actual.cell_centers, expected.cell_centers)
    torch.testing.assert_close(actual.cell_measure, expected.cell_measure)
    assert torch.equal(actual.edges, expected.edges)
    torch.testing.assert_close(actual.edge_weights, expected.edge_weights)


def test_support_identity_excludes_realization_mapping_properties():
    """Distinguish changes in mapping properties from changes in grid support."""
    first = reservoir_grid_from_sim_utils(_grid())
    payload = vars(_grid()).copy()
    payload["porv"] = np.asarray(payload["porv"]) * 2.0
    edges, weights = payload["get_conx_tran"]()
    payload["get_conx_tran"] = lambda: (edges, weights * 3.0)
    second = reservoir_grid_from_sim_utils(SimpleNamespace(**payload))

    assert first.support_fingerprint == second.support_fingerprint
    assert first.fingerprint != second.fingerprint


def test_adapter_consumes_the_real_physicsnemo_sim_utils_grid():
    """Build a prepared grid from the shared simulator grid reader."""
    snapshot = reservoir_grid_from_sim_utils(_sim_utils_grid())
    decision = select_grid_representation(snapshot)

    assert snapshot.grid_shape == (3, 2, 2)
    assert snapshot.num_active == 12
    assert snapshot.edges.shape == (2, 20)
    assert decision.layout == "dense"
    assert tuple(axis.tolist() for axis in decision.coordinate_axes) == (
        [0.5, 1.5, 2.5],
        [0.5, 1.5],
        [0.5, 1.5],
    )


def test_vertical_pillars_preserve_centers_at_map_scale():
    """Keep the original four-pillar reduction for single-precision map coordinates."""
    i, j = np.indices((4, 3))
    xy = np.stack((578200 + 65 * i, 6910700 + 80 * j), axis=-1)
    xy = (xy + np.random.default_rng(42).uniform(-4, 4, xy.shape)).astype(np.float32)
    grid = _sim_utils_grid(pillar_xy=xy)
    expected = []
    for j in range(2):
        for i in range(3):
            corners = [xy[i, j], xy[i + 1, j], xy[i, j + 1], xy[i + 1, j + 1]]
            expected.append(
                [
                    np.mean([0.5 * (p[axis] + p[axis]) for p in corners])
                    for axis in (0, 1)
                ]
            )
    np.testing.assert_array_equal(
        np.column_stack((grid.X, grid.Y)), np.tile(expected, (2, 1))
    )


def test_sim_utils_interpolates_slanted_pillars_at_each_corner_depth():
    """Interpolate slanted pillars at each corner's depth before computing centers."""
    snapshot = reservoir_grid_from_sim_utils(_sim_utils_grid(pillar_shift=2.0))
    top = snapshot.cell_centers[snapshot.logical_indices[:, 2] == 0]
    bottom = snapshot.cell_centers[snapshot.logical_indices[:, 2] == 1]

    torch.testing.assert_close(
        top[:, 0], torch.tensor([1.0, 2.0, 3.0] * 2, dtype=top.dtype)
    )
    torch.testing.assert_close(
        bottom[:, 0], torch.tensor([2.0, 3.0, 4.0] * 2, dtype=bottom.dtype)
    )
    assert select_grid_representation(snapshot).layout == "points"


def test_rectilinear_grid_uses_native_dense_representation():
    """Select a dense layout for an axis-aligned rectilinear grid."""
    decision = select_grid_representation(reservoir_grid_from_sim_utils(_grid()))

    assert decision.layout == "dense"
    assert decision.coordinate_axes is not None
    assert tuple(axis.tolist() for axis in decision.coordinate_axes) == (
        [10.0, 20.0, 40.0],
        [100.0, 130.0],
        [1000.0, 900.0],
    )


def test_warped_corner_point_grid_uses_point_mapping():
    """Select point mapping for a warped grid and reject an explicit dense layout."""
    snapshot = reservoir_grid_from_sim_utils(_grid(warped=True))
    decision = select_grid_representation(snapshot)

    assert decision.layout == "points"
    assert "depends on another logical axis" in decision.reason
    with pytest.raises(ValueError, match="dense representation is incompatible"):
        select_grid_representation(snapshot, requested="dense")


def test_nnc_forces_topology_aware_point_mapping():
    """Select point mapping when non-neighbor connections change grid topology."""
    snapshot = reservoir_grid_from_sim_utils(_grid(nnc=True))
    decision = select_grid_representation(snapshot)

    assert decision.layout == "points"
    assert "non-neighbor connections" in decision.reason


def test_point_geometry_keeps_physical_centers_cell_identity_and_connections():
    """Keep centers, cell identities, weights and connections aligned."""
    snapshot = reservoir_grid_from_sim_utils(_grid(warped=True, inactive=True))
    geometry = snapshot.point_cloud_geometry(
        coordinate_frame="physical_cell_center",
        edge_weight_transform="identity",
    )

    assert geometry.coordinate_frame == "physical_cell_center"
    assert geometry.coordinate_transform == "identity"
    assert geometry.point_ordering == "fortran_active"
    assert geometry.source_fingerprint == snapshot.fingerprint
    torch.testing.assert_close(geometry.points, snapshot.cell_centers.float())
    assert torch.equal(geometry.logical_indices, snapshot.logical_indices)
    assert torch.equal(geometry.edges, snapshot.edges)
    assert float(geometry.weights.max()) == pytest.approx(1.0)


def test_point_geometry_uses_log10_transmissibility_weights():
    """Use the shared reservoir graph convention for log-transmissibility weights."""
    snapshot = reservoir_grid_from_sim_utils(_grid())
    geometry = snapshot.point_cloud_geometry()

    torch.testing.assert_close(
        geometry.edge_weights,
        torch.log10(snapshot.edge_weights).to(torch.float32),
    )
    assert geometry.edge_weight_semantics == "log10_transmissibility_floor_1e-10"


def test_point_geometry_defaults_to_the_verified_logical_coordinate_frame():
    """Use logical cell coordinates by default when constructing the point view."""
    snapshot = reservoir_grid_from_sim_utils(_grid(warped=True))
    geometry = snapshot.point_cloud_geometry()

    assert geometry.coordinate_frame == "normalized_logical_index"
    assert geometry.coordinate_transform == "ijk / max(grid_shape - 1, 1)"
    extent = torch.tensor([2.0, 1.0, 1.0])
    torch.testing.assert_close(
        geometry.points,
        snapshot.logical_indices.to(torch.float32) / extent,
    )


def test_contract_refuses_edges_outside_active_population():
    """Reject an edge that refers to a cell outside the active-cell population."""
    snapshot = reservoir_grid_from_sim_utils(_grid())
    with pytest.raises(ValueError, match="outside the grid"):
        ReservoirGridData(
            grid_shape=snapshot.grid_shape,
            active_mask=snapshot.active_mask,
            logical_indices=snapshot.logical_indices,
            cell_centers=snapshot.cell_centers,
            cell_measure=snapshot.cell_measure,
            edges=torch.tensor([[0], [snapshot.num_active]]),
        )
