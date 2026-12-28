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
"""Check the public normalized query boundary and exact scoring layout."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from nof import forecast
from nof.data.query_locations import bind_query_locations
from nof.field import build_field_operator, open_field_dataset
from nof.models.sensor_field import BoundSensorField

from .test_fno3d import _prepare
from .test_sensor_forecast import MODELS, _cfg


@pytest.fixture(scope="module")
def query_corpus(tmp_path_factory):
    """Reuse a prepared simulator fixture for public adapter checks."""
    return _prepare(tmp_path_factory.mktemp("query_adapter"), ("pressure", "swat"))


@pytest.fixture(params=MODELS)
def query_model(query_corpus, tmp_path, request):
    """Bind both native vector models to the prepared active-point geometry."""
    cfg = _cfg(query_corpus, tmp_path / "run", request.param, "direct_points")
    data = open_field_dataset(query_corpus, "direct_points", split="test")
    return build_field_operator(cfg["arch"], data, **cfg["mapping"]).eval()


def _arguments(model):
    return (
        torch.randn(2, *model.input_shape, model.input_window, model.core.input_width),
        torch.tensor([0.75, 2.25]),
    )


@pytest.mark.parametrize(
    "points",
    [
        [[0.0, 0.0, 0.0]],
        torch.tensor(0.0),
        torch.zeros(2, 2),
        torch.zeros(3, 2, 3),
        torch.zeros(2, 1, 1, 3),
        torch.zeros(0, 3),
        torch.zeros(2, 0, 3),
        torch.zeros(1, 3, dtype=torch.int64),
        torch.zeros(1, 3, dtype=torch.bool),
        torch.zeros(1, 3, dtype=torch.complex64),
        torch.tensor([[float("nan"), 0.0, 0.0]]),
        torch.tensor([[0.0, float("inf"), 0.0]]),
        torch.tensor([[0.0, 0.0, -float("inf")]]),
        torch.tensor([[-0.001, 0.0, 0.0]]),
        torch.tensor([[0.0, 1.001, 0.0]]),
    ],
    ids=[
        "list",
        "scalar",
        "coordinates",
        "batch",
        "rank",
        "empty-shared",
        "empty-batched",
        "integer",
        "boolean",
        "complex",
        "nan",
        "inf",
        "negative-inf",
        "below-envelope",
        "above-envelope",
    ],
)
def test_query_points_reject_malformed_normalized_input(query_model, points):
    """Reject invalid public queries with a named diagnostic before native evaluation."""
    history, times = _arguments(query_model)
    with pytest.raises(ValueError, match="query_points: Expected.*got"):
        query_model(history, target_times=times, query_points=points)


def test_singleton_query_axis_matches_resolver(query_model):
    """Accept only coordinate zero on singleton axes, as the location binder does."""
    core = copy.deepcopy(query_model.core)
    # Bind the same learned vector core to a small, valid all-active grid.
    core.branches = tuple(
        replace(
            branch,
            locations=replace(
                branch.locations,
                locations=tuple((i, j, 0) for i, j, _ in branch.locations.locations),
            ),
        )
        for branch in core.branches
    )
    grid = SimpleNamespace(
        grid_shape=(2, 2, 1),
        num_active=4,
        active_mask=torch.ones(2, 2, 1, dtype=torch.bool),
        logical_indices=torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]),
    )
    bound = BoundSensorField(core, grid, None, "direct_points", None)
    points, rows = bind_query_locations(
        [{"name": "middle", "ijk": [0.5, 0.5, 0]}], grid
    )
    assert rows == (None,) and points[0, 2] == 0
    history, times = _arguments(bound)
    full, readout = bound(history, target_times=times, query_points=points)
    assert full.shape == (2, 4, 1, 2) and readout.shape == (2, 1, 1, 2)
    points[0, 2] = 0.5
    with pytest.raises(ValueError, match="query_points: Expected.*singleton.*got"):
        bound(history, target_times=times, query_points=points)


@pytest.mark.parametrize("batched", [False, True])
def test_query_points_preserve_field_values_gradients_and_keys(query_model, batched):
    """Extra query evaluation preserves full-field output and its complete derivative."""
    history, times = _arguments(query_model)
    points = torch.tensor([[0.25, 0.75, 0.5], [1.0, 0.0, 1.0]])
    if batched:
        points = torch.stack((points, points.flip(0)))
    points.requires_grad_()
    keys = tuple(query_model.state_dict())
    h0, t0 = history.requires_grad_(), times.requires_grad_()
    baseline = query_model(h0, target_times=t0)
    variables = (h0, t0, *query_model.parameters())
    expected_grads = torch.autograd.grad(baseline.square().sum(), variables)
    h1, t1 = h0.detach().requires_grad_(), t0.detach().requires_grad_()
    field, readouts = query_model(h1, target_times=t1, query_points=points)
    actual_grads = torch.autograd.grad(
        field.square().sum(), (h1, t1, *query_model.parameters()), retain_graph=True
    )
    torch.testing.assert_close(field, baseline, rtol=0, atol=0)
    assert readouts.shape == (2, 2, 1, 2)
    assert tuple(query_model.state_dict()) == keys
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    query_grad = torch.autograd.grad(readouts.square().sum(), points)[0]
    assert query_grad.isfinite().all() and query_grad.abs().sum() > 0


@pytest.mark.parametrize(
    "values",
    [
        None,
        [[0.0, 0.0]],
        torch.zeros(2, 2, 1, 2),
        torch.zeros(1, 3, 1, 2),
        torch.zeros(1, 2, 2, 2),
        torch.zeros(1, 2, 1, 1),
        torch.zeros(1, 2, 2),
    ],
    ids=["none", "list", "batch", "queries", "reports", "fields", "rank"],
)
def test_query_scoring_requires_exact_output_shape(values):
    """Do not discard extra batches/reports or broadcast a missing field."""
    observer = forecast._CaseQueryReadout.__new__(forecast._CaseQueryReadout)
    observer.points = torch.zeros(2, 3)
    observer.sums = torch.zeros(3, 2)
    observer.query_indices = torch.tensor([0])
    observer.active_rows = torch.tensor([0])
    observer.report = None
    data = SimpleNamespace(restore_target_units=lambda x: x)
    with pytest.raises(ValueError, match="query readout: Expected.*got"):
        observer.observe(data, values, torch.zeros(1, 2), 1, torch.tensor(1.0))
