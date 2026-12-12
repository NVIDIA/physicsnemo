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

"""Fixed projections on ordered active cells and their dense field operator."""

import io
import itertools

import pytest
import torch
from nof.data.reservoir_grid import ReservoirGridData
from nof.geometry import (
    FixedGridMap,
    NativeGridMap,
    build_field_map,
    compose_field_mapping,
)
from torch import nn


def _prepared_grid():
    """Build sparse simulator-ordered rows whose first dense corner is inactive."""
    shape = (4, 3, 2)
    # Simulator order is I-fastest. Dense PyTorch flattening is K-fastest.
    ijk = torch.tensor([[2, 0, 0], [1, 1, 0], [0, 2, 0], [3, 2, 1]])
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[tuple(ijk.T)] = True
    return ReservoirGridData(
        grid_shape=shape,
        logical_indices=ijk,
        active_mask=mask,
        cell_centers=ijk.float(),
        cell_measure=torch.tensor([1.0, 2.0, 3.0, 4.0]),
    )


def test_native_scatter_and_gather_preserve_order_and_gradients():
    """Scatter and gather a multichannel history without reordering cells."""
    geometry = _prepared_grid()
    projection = build_field_map("fixed_native", geometry)
    values = torch.arange(2 * 4 * 3 * 2.0).reshape(2, 4, 3, 2).requires_grad_()
    grid = projection.encode(values)
    torch.testing.assert_close(
        grid[:, ~geometry.active_mask], 0 * grid[:, ~geometry.active_mask]
    )
    for row, (i, j, k) in enumerate(geometry.logical_indices):
        torch.testing.assert_close(grid[:, i, j, k], values[:, row], rtol=0, atol=0)
    returned = projection.decode(grid)
    torch.testing.assert_close(values, returned, rtol=0, atol=0)
    returned.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))


def test_geometric_scatter_gather_use_measures_and_eight_neighbors():
    """Check the interpolation matrix and its transpose against an analytic center point."""
    vertices = torch.tensor(list(itertools.product((0.0, 1.0), repeat=3)))
    points = torch.cat((vertices, torch.full((1, 3), 0.5)))
    measures = torch.tensor([1.0] * 8 + [8.0])
    mapping = FixedGridMap(points, measures, (2, 2, 2), [(0.0, 1.0)] * 3)
    values = torch.arange(9.0).reshape(1, 9, 1, 1).requires_grad_()
    encoded = mapping.encode(values)
    expected_nodes = (torch.arange(8.0) + 8.0) / 2
    torch.testing.assert_close(encoded.flatten(), expected_nodes)
    decoded = mapping.decode(encoded)
    torch.testing.assert_close(decoded.flatten()[:8], expected_nodes)
    torch.testing.assert_close(decoded.flatten()[-1], expected_nodes.mean())
    decoded[0, -1].sum().backward()
    torch.testing.assert_close(
        values.grad.flatten(), torch.tensor([1 / 16] * 8 + [0.5])
    )
    grid = torch.arange(8.0).reshape(1, 2, 2, 2, 1, 1).requires_grad_()
    mapping.decode(grid)[0, -1].sum().backward()
    torch.testing.assert_close(grid.grad, torch.full_like(grid, 1 / 8))


def test_geometric_projection_accepts_large_axis_endpoints():
    """Keep the exact upper endpoint when float32 division rounds past it."""
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    bounds = [(0.0, 1.0), (0.0, 0.0), (0.0, 0.0)]
    mapping = FixedGridMap(points, torch.ones(2), (398, 1, 1), bounds)
    values = torch.tensor([2.0, 3.0]).reshape(1, 2, 1, 1)
    torch.testing.assert_close(mapping.decode(mapping.encode(values)), values)


@pytest.mark.parametrize("point", [[1.0001, 0.0, 0.0], [1.0, -0.001, 0.0]])
def test_geometric_projection_rejects_points_outside_axis(point):
    """Reject points outside both varying and constant coordinate intervals."""
    with pytest.raises(ValueError, match="outside"):
        FixedGridMap(
            torch.tensor([point]),
            torch.ones(1),
            (398, 1, 1),
            [(0.0, 1.0), (0.0, 0.0), (0.0, 0.0)],
        )


def test_geometric_factory_support_and_feature_order():
    """Verify unsupported latent nodes and constant histories channel by channel."""
    mapping = build_field_map(
        "fixed_geometric", _prepared_grid(), latent_shape=(3, 3, 2)
    )
    values = torch.arange(12.0).reshape(1, 1, 3, 4).expand(2, 4, 3, 4)
    grid = mapping.encode(values)
    mask = mapping.support.reshape(mapping.shape)
    assert (~mask).any()
    assert torch.count_nonzero(grid[:, ~mask]) == 0
    torch.testing.assert_close(mapping.decode(grid), values)


class _GridCore(nn.Module):
    """Add the two spatial branches at each requested time."""

    def forward(self, x, target_times=None, x_branch2=None, *, query_coordinates=None):
        assert query_coordinates is None
        return x[..., :1] + x_branch2 * target_times.reshape(1, 1, 1, 1, -1, 1)


def test_composition_passes_time_and_both_branches_through_the_same_geometry():
    """Use both input populations and keep gradients to each history."""
    geometry = _prepared_grid()
    core = _GridCore()
    assert compose_field_mapping(core, build_field_map("dense", geometry)) is core
    mapping = build_field_map("fixed_native", geometry)
    model = compose_field_mapping(core, mapping)
    x = torch.arange(2 * 4 * 2 * 3.0).reshape(2, 4, 2, 3).requires_grad_()
    history = torch.flip(x[..., :2].detach(), [1]).requires_grad_()
    times = torch.tensor([2.0, 3.0])
    pred = model(x, target_times=times, x_branch2=history)
    torch.testing.assert_close(pred, x[..., :1] + history * times.reshape(1, 1, -1, 1))
    pred.sum().backward()
    torch.testing.assert_close(x.grad[..., 0], torch.full_like(x.grad[..., 0], 2.0))
    torch.testing.assert_close(
        history.grad, times.reshape(1, 1, -1, 1).expand_as(history.grad)
    )


@pytest.mark.parametrize("mode", ["fixed_native", "fixed_geometric"])
def test_mapping_buffers_checkpoint_roundtrip_and_refuse_changed_geometry(mode):
    """Restore matching map buffers and reject reordered active cells."""
    geom = _prepared_grid()
    mapping = build_field_map(mode, geom)
    data = io.BytesIO()
    torch.save(mapping.state_dict(), data)
    data.seek(0)
    state = torch.load(data, weights_only=True)
    restored = build_field_map(mode, geom)
    restored.load_state_dict(state)
    values = torch.arange(8.0).reshape(1, 4, 1, 2)
    torch.testing.assert_close(restored.encode(values), mapping.encode(values))
    assert not list(restored.parameters())
    if mode == "fixed_native":
        other = NativeGridMap(geom.logical_indices.flip(0), geom.grid_shape)
    else:
        geometry = geom.point_cloud_geometry()
        other = FixedGridMap(
            geometry.points.flip(0),
            geometry.weights.flip(0),
            geom.grid_shape,
            [(0, 1)] * 3,
        )
    with pytest.raises(RuntimeError, match="geometry"):
        other.load_state_dict(state)


def test_invalid_native_geometry_and_incompatible_latent_shape():
    """Reject ambiguous indices and non-native resolution in native mode."""
    with pytest.raises(ValueError, match="repeat"):
        NativeGridMap(torch.tensor([[0, 0, 0], [0, 0, 0]]), (2, 2, 2))
    with pytest.raises(ValueError, match="outside"):
        NativeGridMap(torch.tensor([[0, 0, 2]]), (2, 2, 2))
    with pytest.raises(ValueError, match="native"):
        build_field_map("fixed_native", _prepared_grid(), latent_shape=(3, 3, 2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_geometric_projection_accepts_field_dtype_with_float_geometry(dtype):
    """Keep input precision on return and accumulate interpolation at map precision."""
    mapping = build_field_map("fixed_geometric", _prepared_grid())
    values = torch.ones(1, 4, 2, 1, dtype=dtype, requires_grad=True)
    forecast = mapping.decode(mapping.encode(values))
    torch.testing.assert_close(forecast, values)
    forecast.sum().backward()
    assert values.grad.dtype == dtype and torch.isfinite(values.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_model_cast_preserves_fixed_geometry(dtype):
    """Casting the field model must preserve small positive cell measures."""
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    measures = torch.tensor([1.0, 1.0e-8])
    bounds = [(0.0, 1.0), (0.0, 0.0), (0.0, 0.0)]
    mapping = FixedGridMap(points, measures, (2, 1, 1), bounds)
    model = compose_field_mapping(nn.Linear(1, 1), mapping).to(dtype=dtype)

    assert model.model.weight.dtype == dtype
    values = torch.ones(1, 2, 1, 1, dtype=dtype, requires_grad=True)
    decoded = mapping.decode(mapping.encode(values))
    torch.testing.assert_close(decoded, values, rtol=0, atol=0)
    decoded.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))
    torch.testing.assert_close(mapping.measures, measures, rtol=0, atol=0)
    restored = FixedGridMap(points, measures, (2, 1, 1), bounds)
    restored.load_state_dict(mapping.state_dict(), strict=True)


def test_legacy_native_buffers_restore_and_new_shape_mismatches_fail():
    """Read earlier maps and protect the shape declared in new checkpoints."""
    mapping = build_field_map("fixed_native", _prepared_grid())
    # Older checkpoints saved shape in the configuration and these two buffers.
    legacy = {
        key: value for key, value in mapping.state_dict().items() if key != "grid_shape"
    }
    assert set(legacy) == {"indices", "support"}
    mapping.load_state_dict(legacy, strict=True)
    altered = mapping.state_dict()
    altered["grid_shape"] = torch.tensor([3, 4, 2])
    with pytest.raises(RuntimeError, match="geometry"):
        mapping.load_state_dict(altered, strict=True)


def test_aligned_queries_and_global_second_branch_bypass_projection():
    """Leave explicit dense-grid queries and per-case control vectors intact."""
    mapping = build_field_map("fixed_native", _prepared_grid())
    x = torch.zeros(2, 4, 2, 1)
    queries = torch.rand(2, *mapping.shape, 3, 4)
    vector = torch.randn(2, 5)

    class GridQuery(nn.Module):
        """Expose the actual query and vector arguments sent to the dense field core."""

        def forward(self, x, *, query_coordinates, x_branch2):
            assert query_coordinates is queries
            assert x_branch2 is vector
            return query_coordinates[..., :1]

    model = compose_field_mapping(GridQuery(), mapping)
    result = model(x, query_coordinates=queries, x_branch2=vector)
    torch.testing.assert_close(result, mapping.decode(queries[..., :1]))
    with pytest.raises(ValueError, match="target_times"):
        model(x, query_coordinates=queries, target_times=torch.ones(3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_mapping_moves_buffers_and_propagates_active_gradients():
    """Exercise map buffers and active gradients on the accelerator."""
    cpu = build_field_map("fixed_geometric", _prepared_grid(), latent_shape=(3, 3, 2))
    inputs = torch.arange(24.0).reshape(1, 4, 3, 2)
    reference = cpu.decode(cpu.encode(inputs))
    mapping = cpu.to("cuda")
    assert all(value.device.type == "cuda" for value in mapping.buffers())
    values = inputs.cuda().requires_grad_()
    result = mapping.decode(mapping.encode(values))
    torch.testing.assert_close(result.cpu(), reference)
    result.square().sum().backward()
    assert torch.isfinite(values.grad).all() and values.grad.abs().sum() > 0


@pytest.mark.parametrize("layers", [1, 3])
def test_constant_active_layer_uses_one_latent_node(layers):
    """Interpolate across varying coordinates while preserving a single active layer."""
    rows = torch.tensor([[0, 0, layers - 1], [1, 1, layers - 1], [2, 2, layers - 1]])
    mask = torch.zeros(3, 3, layers, dtype=torch.bool)
    mask[tuple(rows.T)] = True
    geometry = ReservoirGridData(
        grid_shape=tuple(mask.shape),
        logical_indices=rows,
        active_mask=mask,
        cell_centers=rows.float(),
        cell_measure=torch.ones(3),
    )
    projection = build_field_map("fixed_geometric", geometry)
    assert projection.shape == (3, 3, 1)
    values = torch.arange(3.0).reshape(1, 3, 1, 1).requires_grad_()
    torch.testing.assert_close(projection.decode(projection.encode(values)), values)
    coarse = build_field_map("fixed_geometric", geometry, latent_shape=(2, 2, 1))
    result = coarse.decode(coarse.encode(values))
    assert result[0, 0, 0, 0] > 0
    result.sum().backward()
    assert (values.grad > 0).all()
    with pytest.raises(ValueError, match="singleton"):
        build_field_map("fixed_geometric", geometry, latent_shape=(2, 2, 2))
    with pytest.raises(ValueError, match="singleton"):
        build_field_map("fixed_geometric", geometry, latent_shape=(1, 2, 1))


def test_implicit_time_uses_active_row_when_grid_corner_is_empty():
    """Use a nonempty active cell as the source of implicit shared times."""
    mapping = build_field_map("fixed_native", _prepared_grid())
    x = torch.zeros(1, 4, 2, 1)
    x[..., 0] = torch.tensor([2.0, 3.0])

    class TimeCore(nn.Module):
        """Inspect the implicit query times received at an empty dense corner."""

        def forward(self, x, *, target_times=None, x_branch2=None):
            assert torch.count_nonzero(x[:, 0, 0, 0]) == 0
            torch.testing.assert_close(target_times, torch.tensor([2.0, 3.0]))
            return x

    torch.testing.assert_close(compose_field_mapping(TimeCore(), mapping)(x), x)


def test_autocast_spatial_operator_reaches_both_point_branches_and_linear_weights():
    """Exercise mixed-precision decoding after a trainable dense operation."""

    class LinearCore(nn.Module):
        """Apply a learned projection to the two encoded spatial branches."""

        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(3, 2)

        def forward(self, x, *, target_times, x_branch2):
            return self.layer(torch.cat((x, x_branch2), dim=-1))

    core = LinearCore()
    model = compose_field_mapping(
        core, build_field_map("fixed_geometric", _prepared_grid())
    )
    x = torch.ones(1, 4, 2, 1, requires_grad=True)
    history = torch.ones(1, 4, 2, 2, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        prediction = model(x, target_times=torch.ones(2), x_branch2=history)
    assert prediction.dtype == torch.bfloat16
    prediction.float().square().sum().backward()
    for cell_gradient in (x.grad, history.grad, core.layer.weight.grad):
        assert torch.isfinite(cell_gradient).all()
        assert torch.count_nonzero(cell_gradient) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_geometric_checkpoint_restores_across_scatter_reduction_orders(dtype):
    """Resume a many-to-one point projection on a different device."""
    generator = torch.Generator().manual_seed(7)
    points = torch.rand(10000, 3, generator=generator)
    measures = torch.rand(10000, generator=generator)
    shape = (3, 4, 5)
    bounds = [(0.0, 1.0)] * 3
    cpu = FixedGridMap(points, measures, shape, bounds).to(dtype)
    cuda = FixedGridMap(points.cuda(), measures.cuda(), shape, bounds).to(dtype)
    cuda.load_state_dict(cpu.state_dict(), strict=True)
    torch.testing.assert_close(cuda.mass.cpu(), cpu.mass, atol=0, rtol=0)
    bad = cpu.state_dict()
    bad["mass"] = bad["mass"] * 1.5
    with pytest.raises(RuntimeError, match="geometry"):
        cuda.load_state_dict(bad)


def test_double_map_restores_mass_accumulated_in_float32():
    """Accept an alternate float32 summation order after converting buffers."""
    points = torch.zeros(3, 3)
    measures = torch.tensor([1e8, 4.0, 4.0])
    mapping = FixedGridMap(points, measures, (1, 1, 1), [(0.0, 0.0)] * 3).double()
    state = mapping.state_dict()
    alternate = (measures[0] + (measures[1] + measures[2])).double().reshape(1)
    assert not torch.equal(mapping.mass, alternate)
    state["mass"] = alternate
    mapping.load_state_dict(state, strict=True)
    torch.testing.assert_close(mapping.mass, alternate, rtol=0, atol=0)


def test_composition_exposes_history_and_window_and_has_one_copy_of_the_core():
    """Forward the history contract and forecast-window changes to the field model."""

    class HistoryCore(nn.Module):
        """Expose the minimal field-model history and forecast-window contract."""

        branch2_source = "previous_state"
        consumes_previous_state = True
        has_branch2 = True
        has_temporal_projection = True

        def __init__(self):
            super().__init__()
            self.temporal_head = nn.Linear(2, 1)

        def set_output_window(self, size):
            """Replace the projection to produce the requested forecast window."""
            self.temporal_head = nn.Linear(2, size)

    core = HistoryCore()
    geometry = _prepared_grid()
    dense = compose_field_mapping(core, build_field_map("dense", geometry))
    point = compose_field_mapping(core, build_field_map("fixed_native", geometry))
    assert point.branch2_source == dense.branch2_source == "previous_state"
    assert (
        point.has_branch2
        and point.consumes_previous_state
        and point.has_temporal_projection
    )
    point.set_output_window(3)
    assert (
        point.temporal_head is dense.temporal_head
        and dense.temporal_head.out_features == 3
    )
    assert list(point.named_parameters()) == [
        ("model." + name, value) for name, value in dense.named_parameters()
    ]


def test_legacy_native_buffers_refuse_malformed_types_and_missing_indices():
    """Reject invalid row identifiers and incomplete older projection states."""
    mapping = build_field_map("fixed_native", _prepared_grid())
    with pytest.raises(RuntimeError, match="geometry"):
        mapping.load_state_dict(
            {"support": mapping.support, "indices": mapping.indices.float()}
        )
    with pytest.raises(RuntimeError, match="Missing key"):
        mapping.load_state_dict({"support": mapping.support})
