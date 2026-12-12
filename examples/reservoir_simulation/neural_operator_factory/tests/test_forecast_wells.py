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

"""Verify the causal response head on case-local reports in physical units."""

import copy
import json
from zipfile import ZipFile

import pytest
import torch
from nof.data.well_scalers import well_response_eligibility
from wells.forecast import TemporalWellModel, WellForecast, measure_well_responses

from physicsnemo import Module

from .test_well_scalers import _fit, _well


def _model(phase):
    """Fit training-only scalers and build a small temporal FNO."""
    step = {"time_days": 0.0, "wells": [_well()]}
    bundle = _fit([("a", [step]), ("b", [])], phase=phase)
    return TemporalWellModel(bundle, width=4, decoder_width=4, history=4, modes=2)


def _fields(phase):
    """Supply positive pressure and differentiable active-cell fields."""
    values = {"pressure": [240.0, 265.0], "swat": [0.2, 0.35]}
    if phase == "three_phase_v1":
        values["sgas"] = [0.1, 0.2]
    return {k: torch.tensor(v, requires_grad=True) for k, v in values.items()}


def _step(phase, t, *wells):
    """Attach the verified prepared scoring mask to a forecast report."""
    for well in wells:
        well["response_eligible"] = well_response_eligibility(well, phase)
    return {"time_days": float(t), "wells": list(wells)}


@pytest.mark.parametrize("phase", ["oil_water_v1", "three_phase_v1"])
def test_forecast_constraints_and_masked_gradient(phase):
    """Score only free responses and backpropagate through predicted completions."""
    model = _model(phase)
    controls = ["ORAT", "WRAT", "BHP", "LRAT"]
    if phase == "three_phase_v1":
        controls += ["GRAT"]
    wells = []
    for mode in controls:
        well = _well(mode=mode)
        well["name"] = mode
        well["control"].update(lrat=26.0, grat=18.0)
        wells.append(well)
    inj = _well(mode="RATE", phase="WATER")
    inj["name"] = "injector"
    step = _step(phase, 1, *wells, inj)
    fields = _fields(phase)
    frame = model(step, fields, history={}, delta_time_days=1)
    y = frame.predictions
    assert y[0, 1].item() == 12 and y[1, 2].item() == 4 and y[2, 0].item() == 270
    torch.testing.assert_close(y[3, 1:3].sum(), y.new_tensor(26.0))
    if phase == "three_phase_v1":
        assert y[4, 3].item() == 18
    assert (y >= 0).all() and (y[-1, 1:] == 0).all()
    measured = measure_well_responses(frame, step)
    expected_count = [
        sum(w["response_eligible"][k] for w in step["wells"]) for k in model.target_keys
    ]
    assert measured.count.tolist() == expected_count
    torch.testing.assert_close(measured.mask_by_row.sum(0), measured.count)
    torch.testing.assert_close(measured.absolute_by_row.sum(0), measured.absolute_sum)
    torch.testing.assert_close(
        measured.absolute_by_row.square().sum(0), measured.squared_sum
    )
    assert not measured.absolute_by_row.requires_grad
    measured.loss.backward()
    assert fields["pressure"].grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
    bad = copy.deepcopy(step)
    bad["wells"][0]["response_eligible"]["wopr"] = True
    with pytest.raises(ValueError, match="eligibility"):
        measure_well_responses(frame, bad)


def test_forecast_is_blind_to_observations_and_history_is_causal():
    """Only current predicted fields and detached earlier scheduled rows enter the FNO."""
    phase = "oil_water_v1"
    model = _model(phase)
    fields = _fields(phase)
    w1, w2 = _well(), _well(mode="BHP")
    w2.update(name="other")
    w2["completions"][0]["cell"] = 0
    h1, h2 = {}, {}
    seed = _step(phase, 0, w1, w2)
    model(seed, fields, history=h1, delta_time_days=0)
    model(_step(phase, 0, w2, w1), fields, history=h2, delta_time_days=0)
    end = _step(phase, 1, w2, w1)
    blind = copy.deepcopy(end)
    for well in blind["wells"]:
        for key in (
            "responses",
            "response_eligible",
            "role",
            "inj_phase",
            "observed_status",
            "active_control",
        ):
            del well[key]
        for c in well["completions"]:
            del c["open"], c["fields"]
    later = _fields(phase)
    frame = model(end, later, history=h1, delta_time_days=1)
    reversed_seed = model(blind, later, history=h2, delta_time_days=1)
    torch.testing.assert_close(frame.predictions, reversed_seed.predictions)
    frame.predictions.sum().backward()
    assert fields["pressure"].grad is None
    assert later["pressure"].grad.abs().sum() > 0
    with pytest.raises(ValueError, match="increasing"):
        model(end, later, history=h1, delta_time_days=1)
    empty = _step(phase, 2)
    frame = model(empty, later, history=h1, delta_time_days=1)
    assert frame.predictions.shape == (0, 3)
    stats = measure_well_responses(frame, empty)
    assert stats.count.tolist() == [0, 0, 0] and stats.loss.item() == 0
    # After an absence a returning well has only the current feature window.
    back = _step(phase, 3, w1)
    fresh = model(back, later, history={}, delta_time_days=1)
    returning = model(back, later, history=h1, delta_time_days=1)
    torch.testing.assert_close(fresh.predictions, returning.predictions)


def test_relocated_completion_and_changed_control():
    """A shared head follows each report's declared role, cell and scheduled control."""
    phase = "oil_water_v1"
    model = _model(phase)
    # Zero residual gives the independently known physical pressure at the completion.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    fields = _fields(phase)
    history = {}
    producer = _well(mode="ORAT")
    start = _step(phase, 0, producer)
    forecast = model(start, fields, history=history, delta_time_days=0)
    torch.testing.assert_close(forecast.predictions[0, 0], fields["pressure"][1])
    injector = _well(mode="RATE", phase="WATER")
    injector["completions"][0]["cell"] = 0
    injector["active_control"] = "BHP"
    late = _step(phase, 5, injector)
    forecast = model(late, fields, history=history, delta_time_days=5)
    torch.testing.assert_close(forecast.predictions[0, 0], fields["pressure"][0])
    assert (forecast.predictions[0, 1:] == 0).all()
    # Actual limit responses belong to the reference mask, never the predictor.
    assert measure_well_responses(forecast, late).count.tolist() == [0, 0, 0]
    injector["control"].update(mode="BHP", bhp_limit=320.0)
    end = _step(phase, 7, injector)
    assert (
        model(end, fields, history=history, delta_time_days=2).predictions[0, 0]
        == 320.0
    )


def test_well_metrics_preserve_double_precision_restart_targets():
    """Measure physical errors at simulator precision even when training uses FP32."""
    phase = "oil_water_v1"
    well = _well(mode="ORAT")
    well["responses"].update(wbhp=None, wwpr=1_000_000.0 + 1 / 64)
    step = _step(phase, 1, well)
    prediction = torch.tensor([[100.0, 12.0, 1_000_000.0]], requires_grad=True)
    frame = WellForecast(
        ("W",),
        prediction,
        torch.tensor([True]),
        step["time_days"],
        phase,
        ("BHP", "WOPR", "WWPR"),
        ("wbhp", "wopr", "wwpr"),
        torch.ones(3),
    )
    measured = measure_well_responses(frame, step)
    assert measured.count.tolist() == [0, 0, 1]
    assert measured.absolute_sum.tolist() == [0, 0, 1 / 64]
    assert measured.squared_sum.tolist() == [0, 0, (1 / 64) ** 2]
    assert measured.loss_sum.dtype == prediction.dtype


@pytest.mark.parametrize("phase", ["oil_water_v1", "three_phase_v1"])
def test_temporal_well_native_checkpoint(tmp_path, phase):
    """Round-trip an independently usable head without saving case identities."""
    head = _model(phase)
    assert isinstance(head, Module)
    assert "device_buffer" not in head.state_dict()
    path = tmp_path / "response.mdlus"
    head.save(path)
    with ZipFile(path) as archive:
        arguments = json.loads(archive.read("args.json"))["__args__"]["scaler_bundle"]
    assert set(arguments) == {"version", "schema", "scaling"}
    restored = TemporalWellModel.from_checkpoint(path)
    assert tuple(head.state_dict()) == tuple(restored.state_dict())
    for name, value in head.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    report = _step(phase, 1, _well())
    inputs = _fields(phase)
    expected = head(report, inputs, delta_time_days=1.0, history={})
    actual = restored(report, inputs, delta_time_days=1.0, history={})
    torch.testing.assert_close(actual.predictions, expected.predictions, atol=0, rtol=0)


@pytest.mark.parametrize("phase", ["oil_water_v1", "three_phase_v1"])
def test_temporal_well_deepcopy_is_independent_and_checkpointable(tmp_path, phase):
    """Clone a configured head and preserve native saving and causal predictions."""
    head = _model(phase)
    clone = copy.deepcopy(head)
    original = head.state_dict()
    for name, value in clone.state_dict().items():
        torch.testing.assert_close(value, original[name], atol=0, rtol=0)
        if value.numel():
            assert value.data_ptr() != original[name].data_ptr()
    report = _step(phase, 1, _well())
    fields = _fields(phase)
    expected = head(report, fields, delta_time_days=1.0, history={}).predictions
    cloned = clone(report, fields, delta_time_days=1.0, history={}).predictions
    torch.testing.assert_close(cloned, expected, atol=0, rtol=0)
    path = tmp_path / "copy.mdlus"
    clone.save(path)
    restored = TemporalWellModel.from_checkpoint(path)
    actual = restored(report, fields, delta_time_days=1.0, history={}).predictions
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("bad", "explanation"),
    [
        (torch.ones(2, 1), r"Expected tensor of shape \(N,\).*\(2, 1\)"),
        (torch.ones(3), r"Expected tensor of shape \(2,\).*\(3,\)"),
    ],
)
def test_temporal_well_rejects_mismatched_native_fields(bad, explanation):
    """Report the expected and observed active-cell shape at the model boundary."""
    phase = "oil_water_v1"
    head = _model(phase)
    fields = _fields(phase)
    fields["swat"] = bad
    with pytest.raises(ValueError, match=explanation):
        head(_step(phase, 1, _well()), fields, delta_time_days=1.0, history={})
