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

"""Conservative shared-topology transfers on original active cells and latent nodes."""

import pytest
import torch
from nof.data.reservoir_grid import ReservoirGridData
from nof.geometry.hydraulic import HydraulicGridMap


def _grid(size, pairs=(), active=None):
    """Create a thin logical grid in original simulator row order."""
    active = list(range(size)) if active is None else active
    mask = torch.zeros((size, 1, 1), dtype=torch.bool)
    mask[active] = True
    ijk = torch.where(mask)
    ijk = torch.stack(ijk, dim=-1)
    return ReservoirGridData(
        grid_shape=mask.shape,
        active_mask=mask,
        logical_indices=ijk,
        cell_centers=ijk.float(),
        cell_measure=torch.arange(1, len(active) + 1, dtype=torch.float64),
        edges=torch.tensor(pairs, dtype=torch.long).T.contiguous() if pairs else None,
    )


def _map(grid, values, **kwargs):
    return HydraulicGridMap(
        grid,
        grid.cell_measure,
        torch.tensor(values, dtype=torch.float64),
        dtype=torch.float64,
        **kwargs,
    )


def test_hydraulic_one_hop_allocation():
    """Relative conductance and logical distance determine each anchor's contributors."""
    grid = _grid(3, [(0, 1), (1, 2)])
    mapping = _map(grid, [1, 3])
    # Distances to adjacent nodes are 0.5, and anchor 1 chooses neighbors in a 1:3 ratio.
    raw = torch.tensor(
        [[1.0, 0.4, 0.0], [0.1, 1.0, 0.3], [0.0, 0.4, 1.0]], dtype=torch.float64
    )
    expected = raw / raw.sum(0)
    basis = torch.eye(3, dtype=torch.float64).reshape(1, 3, 1, 1, 1, 3)
    torch.testing.assert_close(mapping.decode(basis)[0, :, 0], expected.T)
    torch.testing.assert_close(mapping.mass, expected @ grid.cell_measure)
    torch.testing.assert_close(
        mapping.encode(basis.reshape(1, 3, 1, 3)).reshape(3, 3),
        expected * grid.cell_measure / mapping.mass[:, None],
    )
    torch.testing.assert_close(mapping.decode(basis), _map(grid, [7, 21]).decode(basis))
    assert not torch.equal(mapping.decode(basis), _map(grid, [3, 1]).decode(basis))


def test_closed_faces_parallel_nnc_and_isolated_cells():
    """Closed edges never carry a value; an open non-neighbor connection does."""
    grid = _grid(5, [(0, 1), (1, 2), (0, 3), (3, 0)])
    mapping = _map(grid, [1.0, 0.0, 2.0, 3.0])
    # 0--3 represents two distinct physical connections stored in either orientation.
    simple = _map(_grid(5, [(0, 1), (0, 3)]), [1.0, 5.0])
    impulse = torch.eye(5, dtype=torch.float64).reshape(1, 5, 1, 5)
    enc = mapping.encode(impulse)
    dec = mapping.decode(impulse.reshape(1, 5, 1, 1, 1, 5))
    torch.testing.assert_close(enc, simple.encode(impulse))
    torch.testing.assert_close(dec, simple.decode(impulse.reshape_as(enc)))
    for mat in (enc.reshape(5, 5), dec.reshape(5, 5)):
        assert mat[0, 3] > 0 and mat[3, 0] > 0
        assert mat[1, 2] == 0 and mat[2, 1] == 0
        torch.testing.assert_close(mat[[2, 4]], torch.eye(5, dtype=mat.dtype)[[2, 4]])

    # Apply the cutoff to each physical connection before combining parallel paths.
    cutoff = _map(grid, [1.0, 0.0, 2.0, 3.0], transmissibility_cutoff=3.0)
    torch.testing.assert_close(cutoff.encode(impulse).reshape_as(impulse), impulse)
    torch.testing.assert_close(cutoff.decode(impulse.reshape_as(enc)), impulse)


def test_conserves_phase_volumes_bounds_constants_and_gradients():
    """Nonuniform pore volume induces the exact latent measure for both transfers."""
    grid = _grid(5, [(0, 1), (1, 2), (2, 3)], active=[0, 1, 3, 4])
    mapping = _map(grid, [1.0, 0.0, 3.0], latent_shape=(9, 1, 1))
    assert not mapping.support.all()
    gen = torch.Generator().manual_seed(9)
    phase = torch.rand((2, 4, 3, 3), generator=gen, dtype=torch.float64)
    phase = (phase / phase.sum(-1, keepdim=True))[..., :2]
    latent = mapping.encode(phase)
    active_total = torch.einsum("n,bntc->btc", mapping.measures, phase)
    torch.testing.assert_close(
        torch.einsum("n,bntc->btc", mapping.mass, latent.flatten(1, 3)), active_total
    )
    assert torch.all((latent >= 0) & (latent <= 1))
    assert torch.all(latent.sum(-1) <= 1 + 1e-12)
    # An independently selected latent state also conserves pore-volume totals on decode.
    other = torch.rand((2, 9, 1, 1, 3, 3), generator=gen, dtype=torch.float64)
    other = (other / other.sum(-1, keepdim=True))[..., :2]
    decoded = mapping.decode(other)
    torch.testing.assert_close(
        torch.einsum("n,bntc->btc", mapping.measures, decoded),
        torch.einsum("n,bntc->btc", mapping.mass, other.flatten(1, 3)),
    )
    assert torch.all((decoded >= 0) & (decoded <= 1))
    assert torch.all(decoded.sum(-1) <= 1 + 1e-12)
    pressure = mapping.encode(torch.full_like(phase, 183.5))
    values = pressure.flatten(1, 3)
    torch.testing.assert_close(
        values[:, mapping.support], torch.full_like(values[:, mapping.support], 183.5)
    )
    assert values[:, ~mapping.support].count_nonzero() == 0
    torch.testing.assert_close(mapping.decode(pressure), torch.full_like(phase, 183.5))
    # The two directions have adjoint pore-volume-weighted sums for arbitrary fields.
    var = phase.detach().requires_grad_()
    totals = torch.einsum("n,bntc->", mapping.mass, mapping.encode(var).flatten(1, 3))
    (gradient,) = torch.autograd.grad(totals, var)
    torch.testing.assert_close(
        gradient, mapping.measures[None, :, None, None].expand_as(var)
    )
    var = other.detach().requires_grad_()
    totals = torch.einsum("n,bntc->", mapping.measures, mapping.decode(var))
    (gradient,) = torch.autograd.grad(totals, var)
    torch.testing.assert_close(
        gradient.flatten(1, 3),
        mapping.mass[None, :, None, None].expand_as(var.flatten(1, 3)),
    )


def test_empty_topology_closure_and_uncovered_coarse_grid():
    """Explicit empty or all-closed topologies are usable if every cell has a latent anchor."""
    grid = _grid(3)
    mapping = _map(grid, [])
    field = torch.randn(1, 3, 1, 1, dtype=torch.float64)
    torch.testing.assert_close(mapping.decode(mapping.encode(field)), field)
    # A single isolated interior cell cannot be represented by either coarse endpoint.
    with pytest.raises(ValueError, match="uncovered"):
        _map(grid, [], latent_shape=(2, 1, 1))
    with pytest.raises(ValueError, match="measured linear"):
        HydraulicGridMap(grid, grid.cell_measure, None)
    with pytest.raises(ValueError, match="pore volume"):
        HydraulicGridMap(grid, grid.cell_measure * 0, torch.empty(0))
    assert not mapping.state_dict()
    mapping.half()
    assert mapping.encoder_weights.dtype == torch.float64
