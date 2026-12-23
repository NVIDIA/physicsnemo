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

"""Check physical errors, case binding and training-only spatial objectives."""

from types import SimpleNamespace

import pytest
import torch
from nof.experiment import evaluate, train
from nof.forecast import run_forecast_epoch
from nof.spatial_losses import SpatialLoss, resolve_spatial_losses

from .distributed_fixture import prepare_training
from .test_fno3d import _config, _prepare
from .test_forecast import _Dataset, _Operator
from .test_prepared_field import _compose
from .test_resume import assert_exact


def _data(points):
    """Use the supplied active row order, even when it differs from IJK order."""
    ijk = torch.tensor(points)
    grid = SimpleNamespace(
        logical_indices=ijk,
        cell_measure_semantics="pore_volume",
        grid_shape=tuple((ijk.amax(0) + 1).tolist()),
        num_active=len(ijk),
    )
    return SimpleNamespace(
        target_channel_specs=[
            SimpleNamespace(keyword="SWAT"),
            SimpleNamespace(keyword="PRESSURE"),
        ],
        grid=grid,
        case_names=("a", "b"),
        hydraulic_key=lambda name: name,
    )


def _objective(data, kind, **kwargs):
    """Bind a spatial term independently of the field operator."""
    terms = resolve_spatial_losses(
        [dict(field="swat", kind=kind, weight=1, **kwargs)], ["SWAT", "PRESSURE"]
    )
    loss = SpatialLoss(terms, data)
    loss.bind(data, "a", torch.device("cpu"))
    return loss


@pytest.mark.parametrize("ordering", [[0, 1, 2, 3, 4, 5, 6], [5, 0, 3, 6, 2, 4, 1]])
def test_logical_differences(ordering):
    """Average slopes by populated axis and jumps by pair, without crossing gaps."""
    # Four cells along I, three along J including their shared origin.
    # A missing I=4 disconnects the final row.
    cells = [(i, 0, 0) for i in (0, 1, 2, 3, 5)] + [(0, 1, 0), (0, 2, 0)]
    data = _data([cells[i] for i in ordering])
    errors = torch.tensor(
        [[float(2 * i - 4 * j), 8 * i] for i, j, _ in cells], dtype=torch.float64
    )[ordering].requires_grad_()
    slope = _objective(data, "slope")(errors)
    jump = _objective(data, "jump")(errors)
    torch.testing.assert_close(slope, errors.new_tensor((4 + 16) / 2))
    torch.testing.assert_close(jump, errors.new_tensor((3 * 2 + 2 * 4) / 5))
    assert _objective(data, "jump", axes=["i"])(errors).item() == 2
    for term in (slope, jump):
        (grad,) = torch.autograd.grad(term, errors)
        assert grad[:, 0].abs().sum() > 0
        assert not grad[:, 1].any() and not grad[ordering.index(4)].any()


def test_changing_active_support():
    """Refresh adjacency for equal-sized active sets and handle isolated rows."""
    data = _data([(0, 0, 0), (0, 0, 1), (0, 0, 2)])
    loss = _objective(data, "slope")
    error = torch.arange(3.0).view(-1, 1).requires_grad_()
    assert loss(error).item() == 1
    for cells in ([(0, 0, 0), (0, 0, 1), (0, 0, 3)], [(0, 0, 0), (0, 0, 2), (0, 0, 4)]):
        loss.bind(_data(cells), "b", torch.device("cpu"))
        value = loss(error)
        assert value.item() == 0
        value.backward()
        assert not error.grad.any()
    assert _objective(_data(cells), "jump")(error).item() == 0


def test_case_specific_volume():
    """A shared geometry must not freeze the first realization's integration weights."""
    data = _data([(0, 0, 0), (1, 0, 0)])
    volumes = {"a": torch.tensor([1.0, 3.0]), "b": torch.tensor([0.0, 1.0])}
    data.hydraulic_properties = lambda name: (volumes[name], None)
    error = torch.tensor([[3.0], [-1.0]], dtype=torch.double, requires_grad=True)
    assert _objective(data, "integral")(error).item() == 1
    loss = _objective(data, "integral", measure="pore_volume")
    assert loss(error).item() == 0
    loss.bind(data, "b", torch.device("cpu"))
    loss(error).backward()
    torch.testing.assert_close(error.grad, error.new_tensor([[0.0], [-2.0]]))


@pytest.mark.parametrize(
    "weights", [[0, 0], [1, -0.1], [1, float("inf")], [float("nan"), 1], [1], [1, 2, 3]]
)
def test_invalid_measure(weights):
    """Refuse misaligned, invalid or empty volume measures."""
    data = _data([(0, 0, 0), (1, 0, 0)])
    data.hydraulic_properties = lambda name: (torch.tensor(weights), None)
    with pytest.raises(ValueError, match="pore volumes"):
        _objective(data, "integral", measure="pore_volume")


@pytest.mark.parametrize(
    "change",
    [
        {"field": "SGAS"},
        {"kind": "unknown"},
        {"axes": []},
        {"axes": ["i", "i"]},
        {"axes": ["x"]},
        {"axes": "i"},
        {"weight": True},
        {"weight": 0},
        {"weight": 1e-80},
        {"weight": float("nan")},
        {"weight": float("inf")},
        {"measure": "uniform"},
        {"kind": "integral", "measure": "missing"},
        {"kind": "integral", "axes": ["i"]},
    ],
)
def test_invalid_terms(change):
    """Fail closed on unknown fields, measures, axes and incompatible options."""
    term = dict(field="SWAT", kind="slope", weight=1)
    with pytest.raises(ValueError):
        resolve_spatial_losses([term | change], ["SWAT"])


def test_configured_terms():
    """Compose Hydra settings and reject duplicated terms irrespective of capitalization."""
    terms = _compose(
        "train",
        ["training.spatial_losses=[{field:swat,kind:slope,weight:0.1,axes:[i,j]}]"],
    )["training"]["spatial_losses"]
    assert resolve_spatial_losses(terms, ["SWAT"])[0]["axes"] == ["i", "j"]
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_spatial_losses([*terms, terms[0] | {"field": "SWAT"}], ["SWAT"])


@pytest.mark.parametrize("layout", ["dense", "points"])
def test_step_gradients_in_simulator_units(layout):
    """Physical errors are 3 and 6. Both detached autoregressive steps must contribute."""
    data = _Dataset(layout=layout, split="train")
    data.grid = _data([(0, 0, 0), (2, 0, 0)]).grid
    model = _Operator()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    args = dict(device="cpu", optimizer=optimizer)
    original = run_forecast_epoch(model, data, **args)
    grad = model.increment.grad.clone()
    terms = resolve_spatial_losses(
        [dict(field="SWAT", kind="integral", weight=2)], ["PRESSURE", "SWAT"]
    )
    report = run_forecast_epoch(
        model, data, spatial_loss=SpatialLoss(terms, data), **args
    )
    assert report.pop("spatial_loss") == pytest.approx(45)
    assert report == original
    assert (model.increment.grad - grad).item() == pytest.approx(54)


def test_selected_targets_and_unverified_volume(tmp_path):
    """Use a reordered single target, rejecting implicit shared-grid volume reuse."""
    root = _prepare(tmp_path, ("pressure", "swat", "sgas"))
    run = tmp_path / "run"
    cfg = _config(root, run, "fixed_geometric")
    cfg["case"]["target_fields"] = ["swat"]
    term = dict(field="SWAT", kind="integral", weight=1, measure="pore_volume")
    cfg["training"]["spatial_losses"] = [term]
    with pytest.raises(ValueError, match="property_policy"):
        train(cfg)
    assert not run.exists()
    term["measure"] = "uniform"
    train(cfg)
    state = torch.load(run / "latest.pt", weights_only=True)
    assert state["history"][0]["train"]["spatial_loss"] > 0
    assert list(
        evaluate({"case": cfg["case"], "split": "test", "device": "cpu"})["field"]
    ) == ["swat"]


@pytest.mark.parametrize("gas", [False, True])
def test_spatial_resume(tmp_path, gas):
    """Preserve both heads and histories on case-local grids, refusing policy drift."""
    cfg = prepare_training(tmp_path, gas, mapping="fixed_hydraulic")
    terms = [
        dict(field="SWAT", kind="jump", weight=0.1),
        dict(field="PRESSURE", kind="integral", measure="pore_volume", weight=0.001),
    ]
    opts = cfg["training"]
    opts.update(epochs=2, spatial_losses=terms)
    train(cfg)
    run = tmp_path / "split"
    cfg["case"]["run_root"] = str(run)
    opts.update(stop_after_epoch=1)
    train(cfg)
    opts.update(stop_after_epoch=2, resume=True, spatial_losses=[])
    with pytest.raises(ValueError, match="Resume training"):
        train(cfg)
    opts["spatial_losses"] = terms
    train(cfg)
    full, split = [
        torch.load(path / "latest.pt", weights_only=True)
        for path in (tmp_path / "run", run)
    ]
    for key in (
        "field_state",
        "well_state",
        "optimizer_state",
        "scheduler_state",
        "history",
    ):
        assert_exact(full[key], split[key])
    for epoch in split["history"]:
        assert epoch["train"]["spatial_loss"] > 0
        assert "spatial_loss" not in epoch["validation"]
    assert "spatial_loss" not in evaluate(
        {"case": cfg["case"], "split": "test", "device": "cpu"}
    )
