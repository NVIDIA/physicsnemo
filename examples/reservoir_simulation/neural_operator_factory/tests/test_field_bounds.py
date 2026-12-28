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

"""Exercise physical limits independently of wells, losses and observed fields."""

from types import SimpleNamespace

import pytest
import torch
from nof.data.prepared_case import FieldChannel
from nof.experiment import evaluate, train
from nof.field import build_field_operator, open_field_dataset
from nof.field_bounds import build_field_bounds
from nof.forecast import run_forecast_epoch
from nof.spatial_losses import SpatialLoss, resolve_spatial_losses
from wells.pressure_feedback import LearnedFeedback

from .distributed_fixture import prepare_training
from .test_fno3d import _prepare
from .test_fno4d import _config
from .test_forecast import _Dataset, _Operator
from .test_learned_feedback import _free_case, _PressureHead
from .test_prepared_field import _compose
from .test_pressure_feedback import _dataset, _feedback, _Field, _solver, _stats
from .test_query_forecast import LOCATIONS
from .test_resume import assert_exact
from .test_resume_recovery import _published
from .test_sensor_forecast import _cfg


def _scaled(phases, layout):
    """Match the test dataset's affine transformation in prediction order."""
    data = _Dataset(phases, layout=layout)
    data.output_mean = torch.full((phases,), 100.0)
    data.output_std = torch.full((phases,), 3.0)
    for spec in data.target_channel_specs:
        spec.transform = "identity"
    return data


@pytest.mark.parametrize("phases", [2, 3])
@pytest.mark.parametrize("layout", ["dense", "points"])
@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("output", [False, True])
def test_independent_field_clipping(phases, layout, feedback, output):
    """Only feedback changes the second prediction. Both reports use physical units."""
    data = _scaled(phases, layout)
    options = [
        dict(
            field="swat",
            lower=104.0,
            upper=104.5,
            clip_feedback=feedback,
            clip_output=output,
        )
    ]
    model = _Operator()
    bounds = build_field_bounds(options, data, training=False)
    result = run_forecast_epoch(model, data, device="cpu", field_bounds=bounds)
    seed, second = [t[0][0, ..., 0, :] for t in model.seen]
    if layout == "dense":
        assert not second[1].any()
    seed = data.project_to_active_cells(seed, batched=False)
    second = data.project_to_active_cells(second, batched=False)
    assert seed.eq(1).all()
    assert second[:, 1].eq(1.5 if feedback else 2.0).all()
    assert second[:, 0].eq(2).all()
    expected = [1.5, 1.5] if output else [3.0, 4.5 if feedback else 6.0]
    assert [row["field"]["water"]["mae"] for row in result["by_report"]] == expected
    assert result["field"]["pressure"]["mae"] == 4.5
    assert ("field_bounds" in result) == (feedback or output)
    if phases == 3:
        assert result["field"]["gas"] == result["field"]["pressure"]


def test_penalty_order_and_output_precision():
    """Reordering the same contract must preserve its floating-point reduction."""
    data = _scaled(3, "points")
    terms = [
        dict(field=name, upper=0, penalty_weight=1)
        for name in ("PRESSURE", "SWAT", "SGAS")
    ]
    first = build_field_bounds(terms, data, training=True)
    second = build_field_bounds(terms[::-1], data, training=True)
    assert first.settings == second.settings
    values = torch.tensor([[1e8, 1.0, 1.0]])
    assert first.penalty(values) == second.penalty(values)
    narrow = dict(field="SWAT", lower=1, upper=1 + 1e-9, clip_output=True)
    with pytest.raises(ValueError, match="collapses"):
        build_field_bounds([narrow], data, training=False)


def test_penalty_and_raw_training_gradients():
    """Output limits cannot mask spatial or base loss or their gradients."""
    data = _scaled(2, "points")
    data.mode = "train"
    data.grid = _dataset().grid
    model = _Operator()
    spatial = SpatialLoss(
        resolve_spatial_losses(
            [dict(field="SWAT", kind="integral", weight=0.25)], ["PRESSURE", "SWAT"]
        ),
        data,
    )

    def fit(weight, clip):
        settings = [
            dict(field="SWAT", upper=104.5, penalty_weight=weight, clip_output=clip)
        ]
        return run_forecast_epoch(
            model,
            data,
            device="cpu",
            optimizer=torch.optim.SGD(model.parameters(), lr=0),
            spatial_loss=spatial,
            field_bounds=build_field_bounds(settings, data, training=True),
        )

    original = fit(0, False)
    grad = model.increment.grad.clone()
    report = fit(2, True)
    assert report["field_loss"] == original["field_loss"]
    assert report["spatial_loss"] == original["spatial_loss"]
    assert report["field"]["water"]["mae"] == 1.5
    # Violations 1.5 and 4.5. The derivative of each detached step is 3.
    assert report["bounds_loss"] == 22.5
    assert (model.increment.grad - grad).item() == pytest.approx(36)
    feasible = build_field_bounds(
        [dict(field="SWAT", lower=0, upper=1, penalty_weight=1)], data, training=True
    )
    exact = torch.tensor([[0.0, 0.0], [1.0, 1.0]], requires_grad=True)
    feasible.penalty(exact).backward()
    assert exact.grad.eq(0).all()


def _log_data():
    """One target with nontrivial transform, shift and scale."""
    return SimpleNamespace(
        target_channel_specs=[
            FieldChannel("concentration", "restart", "C", transform="log10", floor=1e-4)
        ],
        output_mean=torch.tensor(1.0),
        output_std=torch.tensor(2.0),
    )


def test_log_limits_and_nonfinite_output():
    """Log feedback uses normalized limits. Nonfinite inputs cannot be hidden by a clamp."""
    data = _log_data()
    opts = [
        dict(field="C", lower=0.1, upper=1000.0, clip_feedback=True, clip_output=True)
    ]
    bounds = build_field_bounds(opts, data, training=False)
    raw = torch.tensor([[-2.0], [0.0], [2.0]])
    physical = 10 ** (raw * 2 + 1)
    assert bounds.next_state(raw).flatten().tolist() == [-1.0, 0.0, 1.0]
    torch.testing.assert_close(
        bounds.reported(raw, physical).flatten(), torch.tensor([0.1, 10.0, 1000.0])
    )
    assert raw.flatten().tolist() == [-2.0, 0.0, 2.0]
    for values in (
        torch.tensor([[-torch.inf]]),
        torch.tensor([[30.0]]),
        torch.tensor([[torch.nan]]),
    ):
        with pytest.raises(ValueError, match="Nonfinite"):
            bounds.reported(values, 10 ** (values * 2 + 1))
    data.output_std = None
    data.output_mean = None
    plain = build_field_bounds(opts, data, training=False)
    assert plain.next_state(raw).flatten().tolist() == [-1.0, 0.0, 2.0]


@pytest.mark.parametrize(
    "change",
    [
        {"field": "missing"},
        {"upper": None},
        {"lower": 3.0},
        {"upper": float("inf")},
        {"upper": False},
        {"upper": float("nan")},
        {"clip_output": 1},
        {"clip_feedback": "true"},
        {"lower": 0},
        {"lower": 1e-8},
        {"penalty_weight": -1},
        {"penalty_weight": True},
        {"penalty_weight": float("nan")},
        {"clip": True},
    ],
)
def test_invalid_field_bounds(change):
    """Reject invalid limits and unsupported projection policies eagerly."""
    item = dict(field="C", upper=1, clip_feedback=True)
    with pytest.raises(ValueError):
        build_field_bounds([item | change], _log_data(), training=True)


def test_bound_settings_and_checkpoint_statistics():
    """Reject ambiguous policies, training-only penalties and incompatible scalers."""
    data = _log_data()
    item = dict(field="C", upper=1, clip_feedback=True)
    with pytest.raises(ValueError, match="Duplicate"):
        build_field_bounds([item, item | {"field": "c"}], data, training=False)
    with pytest.raises(ValueError, match="field_bounds"):
        build_field_bounds([item | {"penalty_weight": 1}], data, training=False)
    for std in (
        None,
        torch.tensor([1.0, 1.0]),
        torch.tensor(0.0),
        torch.tensor(torch.nan),
    ):
        data.output_std = std
        with pytest.raises(ValueError, match="Feedback bounds"):
            build_field_bounds([item], data, training=True)


@pytest.mark.parametrize("phases", [2, 3])
@pytest.mark.parametrize("source", ["analytic", "learned"])
def test_report_clipping_does_not_change_wells(phases, source):
    """Check the raw pressure at the completion, reported BHP and next forcing."""
    phase = "oil_water_v1" if phases == 2 else "three_phase_v1"
    data = _dataset(phases)

    def forecast(clip):
        bounds = build_field_bounds(
            [dict(field="PRESSURE", upper=1.0, clip_output=clip)], data, training=False
        )
        field = _Field()
        pressure = _PressureHead(phase)
        case = _free_case(phase)
        report = run_forecast_epoch(
            field,
            data,
            device="cpu",
            field_bounds=bounds,
            well_cases=lambda _: case,
            well_model=pressure,
            feedback=LearnedFeedback(_stats())
            if source == "learned"
            else _feedback(_solver()),
        )
        return report, field.forcing

    raw, before = forecast(False)
    clipped, after = forecast(True)
    assert clipped["field"]["pressure"]["mae"] == 102
    for key in ("field_loss", "wells", "bhp_feedback", "by_case_well"):
        assert_exact(clipped[key], raw[key])
    assert_exact(before, after)


def test_direct_query_output_and_scores(tmp_path):
    """Use the same physical clipping policy for active scores and all readouts."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _cfg(root, tmp_path / "run", "deeponet_sensors", mode="direct_points")
    data = open_field_dataset(root, "direct_points", split="test")
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    bounds = build_field_bounds(
        [dict(field="PRESSURE", upper=-1, clip_output=True)], data, training=False
    )
    result = run_forecast_epoch(
        model,
        data,
        device="cpu",
        field_bounds=bounds,
        query_locations=LOCATIONS,
        export_queries=True,
    )
    case = data.case_names[0]
    rows = result["queries"]["by_case"][case]
    assert all(p[0] == -1 for row in rows["reports"] for p in row["predictions"])
    _, targets, _ = data.load_forecast_case(0)
    truth = data.restore_target_units(targets[rows["reference_rows"][1], 1:])[:, 0]
    assert result["queries"]["field"]["pressure"]["mae"] == pytest.approx(
        (truth + 1).abs().mean().item()
    )


def test_history_keeps_observations(tmp_path):
    """Check a single output with a rolling three-report input history and lower bound."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _config(root, tmp_path / "run", "fixed_native")
    cfg["arch"]["input_window"] = 3
    data = open_field_dataset(
        root, "fixed_native", split="test", target_fields=["swat"]
    )
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    bounds = build_field_bounds(
        [dict(field="SWAT", lower=2.0, clip_feedback=True)], data, training=False
    )
    packed = []

    def capture(_model, args, result):
        packed.append(args[0].clone())

    with model.register_forward_hook(capture):
        run_forecast_epoch(model, data, device="cpu", field_bounds=bounds)
    _, truth, _ = data.load_forecast_case(0)
    assert len(packed) == 5
    torch.testing.assert_close(packed[1][0, ..., :2, -1], truth[:, :1].expand(-1, 2))
    assert (data.restore_target_units(packed[1][0, ..., -1, -1]) >= 1.99999).all()


@pytest.mark.parametrize("gas", [False, True])
def test_bounded_training_resume_and_evaluation(tmp_path, gas):
    """Keep training policies out of validation and honor only explicit test settings."""
    cfg = prepare_training(tmp_path, gas, mapping="fixed_hydraulic")
    opts = cfg["training"]
    settings = _compose(
        "train",
        [
            "training.field_bounds=[{field:SWAT,lower:0.95,clip_feedback:true,penalty_weight:1}]"
        ],
    )["training"]["field_bounds"]
    opts.update(epochs=2, field_bounds=settings)
    train(cfg)
    opts.update(stop_after_epoch=1)
    run = tmp_path / "split"
    cfg["case"]["run_root"] = str(run)
    train(cfg)
    saved = _published(run)
    opts.update(resume=True, stop_after_epoch=2)
    for changed in (
        [],
        [settings[0] | {"clip_feedback": False}],
        [settings[0] | {"penalty_weight": 2}],
    ):
        with pytest.raises(ValueError, match="Resume training"):
            train(cfg | {"training": opts | {"field_bounds": changed}})
        assert _published(run) == saved
    train(cfg)
    full, split = [
        torch.load(folder / "latest.pt", weights_only=True)
        for folder in (tmp_path / "run", run)
    ]
    for key in (
        "history",
        "field_state",
        "well_state",
        "optimizer_state",
        "scheduler_state",
        "rng_state",
    ):
        assert_exact(full[key], split[key])
    for row in split["history"]:
        assert row["train"]["bounds_loss"] > 0
        assert "field_bounds" not in row["validation"]
    ev = dict(case=cfg["case"], split="test", device="cpu")
    raw = evaluate(ev)
    assert "field_bounds" not in raw
    policy = _compose(
        "evaluate", ["field_bounds=[{field:SWAT,lower:1.0,clip_output:true}]"]
    )["field_bounds"]
    clipped = evaluate(ev | {"field_bounds": policy})
    assert clipped["field"]["swat"] != raw["field"]["swat"]
    assert clipped["field_bounds"][0]["clip_output"]
    for key in ("field_loss", "wells", "well_loss", "well_ratios"):
        assert_exact(raw[key], clipped[key])
