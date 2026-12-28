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


"""Verify the training trajectory through an epoch-boundary restart."""

import json
from copy import deepcopy

import pytest
import torch
from nof import experiment, forecast
from wells import forecast as well_forecast

from . import test_case_geometry_forecast as geometry_fixtures
from .distributed_fixture import prepare_training
from .test_experiment import _small
from .test_feedback_preparation import _well_training_options
from .test_resume_recovery import _published

case_geometry_corpus = geometry_fixtures.case_geometry_corpus


def assert_exact(actual, expected):
    """Compare nested checkpoint state, retaining tensor dtype and shape checks."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        for item, reference in zip(actual, expected, strict=True):
            assert_exact(item, reference)
    else:
        assert actual == expected


def _test_forecast(cfg, monkeypatch):
    """Record the deployed evaluator's field predictions and scored well responses."""
    fields, wells = [], []
    predict = forecast.predict_from_state
    score = well_forecast.measure_well_responses

    def capture_fields(*args, **kwargs):
        predicted = predict(*args, **kwargs)
        fields.append(predicted.detach().clone())
        return predicted

    def capture_wells(frame, step):
        sums = score(frame, step)
        wells.append(
            (frame.names, frame.predictions.detach().clone(), sums.mask_by_row)
        )
        return sums

    with monkeypatch.context() as hooks:
        hooks.setattr(forecast, "predict_from_state", capture_fields)
        hooks.setattr(well_forecast, "measure_well_responses", capture_wells)
        report = experiment.evaluate(
            {"case": cfg["case"], "device": "cpu", "split": "test"}
        )
    assert len(fields) == len(report["case_ids"]) * len(report["forecast_report_ids"])
    assert wells and all(torch.isfinite(t).all() for t in fields)
    return report, fields, wells


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_resume_matches_uninterrupted_training(gas, tmp_path, monkeypatch):
    """Compare three dense training epochs with a one-epoch interruption."""
    full = prepare_training(tmp_path, gas, mapping="dense")
    full_run, split_run = tmp_path / "full", tmp_path / "split"
    full["case"]["run_root"] = str(full_run)
    full["training"]["epochs"] = 3
    split = deepcopy(full)
    split["case"]["run_root"] = str(split_run)
    _check_resume(
        full,
        split,
        gas,
        tmp_path,
        monkeypatch,
        "analytic",
        3,
        ["case2", "case3", "case5"],
        84,
    )


def test_resume_variable_geometry(case_geometry_corpus, tmp_path, monkeypatch):
    """Compare three training epochs with a one-epoch interruption and the same budget."""
    _check_feedback_resume(case_geometry_corpus, tmp_path, monkeypatch, "analytic")


def test_resume_learned_bhp_feedback(case_geometry_corpus, tmp_path, monkeypatch):
    """Continue the same learned pressure source across different realization grids."""
    _check_feedback_resume(case_geometry_corpus, tmp_path, monkeypatch, "learned")


def _check_feedback_resume(case_geometry_corpus, tmp_path, monkeypatch, feedback):
    fields, wells, gas = case_geometry_corpus
    full_run, split_run = tmp_path / "full", tmp_path / "split"

    def config(run):
        cfg = _well_training_options(
            fields, wells, run, "fixed_hydraulic", feedback, model_options=_small
        )
        cfg["training"]["epochs"] = 3
        return cfg

    full, split = config(full_run), config(split_run)
    _check_resume(
        full, split, gas, tmp_path, monkeypatch, feedback, 2, ["case2", "case4"], 40
    )


def _check_resume(
    full, split, gas, tmp_path, monkeypatch, feedback, updates, cases, count
):
    full_run, split_run = tmp_path / "full", tmp_path / "split"
    draws = []
    run_epoch = experiment.run_forecast_epoch

    def observe_rng(*args, **kwargs):
        # Advance the global RNG even when the selected architecture has no dropout.
        if kwargs.get("optimizer") is not None:
            draws.append(torch.rand(()).item())
        return run_epoch(*args, **kwargs)

    monkeypatch.setattr(experiment, "run_forecast_epoch", observe_rng)
    result = experiment.train(full)
    full_draws = draws.copy()
    draws.clear()
    split["training"]["stop_after_epoch"] = 1
    experiment.train(split)
    first = torch.load(split_run / "latest.pt", map_location="cpu", weights_only=True)
    assert first["epoch"] == 1 and first["scheduler_state"]["T_max"] == 3
    torch.manual_seed(98765)
    split["training"].update(resume=True, stop_after_epoch=None)
    switched = {
        **split,
        "well": {
            **split["well"],
            "feedback": "analytic" if feedback == "learned" else "learned",
        },
    }
    published = _published(split_run)
    with pytest.raises(ValueError, match="Resume spec differs"):
        experiment.train(switched)
    assert _published(split_run) == published
    resumed = experiment.train(split)
    assert draws == full_draws and len(draws) == 3
    assert resumed["best_epoch"] == result["best_epoch"]

    actual = torch.load(split_run / "latest.pt", weights_only=True)
    expected = torch.load(full_run / "latest.pt", weights_only=True)
    assert actual["epoch"] == expected["epoch"] == 3
    for key in (
        "field_state",
        "well_state",
        "optimizer_state",
        "scheduler_state",
        "rng_state",
        "epoch",
        "best_epoch",
        "best_loss",
        "training",
        "identity",
        "spec",
    ):
        assert_exact(actual[key], expected[key])
    assert actual["optimizer_state"]["state"]
    assert (
        max(s["step"].item() for s in actual["optimizer_state"]["state"].values())
        == 3 * updates
    )
    for key in ("field_state", "well_state"):
        assert any(not torch.equal(t, first[key][k]) for k, t in actual[key].items())
    assert_exact(
        torch.load(split_run / "best.pt", weights_only=True),
        torch.load(full_run / "best.pt", weights_only=True),
    )

    history = (split_run / "epochs.jsonl").read_text()
    assert history == (full_run / "epochs.jsonl").read_text()
    entries = [json.loads(line) for line in history.splitlines()]
    assert [row["epoch"] for row in entries] == [1, 2, 3]
    assert all(row["train"]["optimizer_updates"] == updates for row in entries)
    assert len({tuple(row["train"]["case_ids"]) for row in entries}) > 1

    restored = _test_forecast(split, monkeypatch)
    assert_exact(restored, _test_forecast(full, monkeypatch))
    report, _, _ = restored
    assert report["case_ids"] == cases
    assert report["forecast_report_ids"] == [2, 3, 4, 5]
    assert report["reported_bhp_source"] == "learned"
    assert (
        report["bhp_feedback_source"] == feedback
        and report["bhp_feedback"]["accepted"] > 0
    )
    assert list(report["field"]) == ["pressure", "swat"] + (["sgas"] if gas else [])
    assert all(m["count"] == count for m in report["field"].values())
    assert all(m["count"] > 0 for m in report["wells"].values())
    assert report["by_case_well"][cases[-1]] == {}
