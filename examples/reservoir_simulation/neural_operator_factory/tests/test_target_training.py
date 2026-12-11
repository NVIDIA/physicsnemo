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

"""Verify model target order, checkpoint admission and phase-specific well inputs."""

import pytest
import torch
from nof.data.prepare_wells import prepare_well_corpus
from nof.experiment import evaluate, train

from . import test_case_geometry_forecast as geometry_fixtures
from .test_feedback_preparation import _well_training_options
from .test_fno3d import _config, _prepare, _small_fno
from .test_prepare_wells import _fields, _sources

case_geometry_corpus = geometry_fixtures.case_geometry_corpus


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_subset_checkpoint_target_order(tmp_path, gas):
    """Restore the selected fields by default and refuse a different training or scoring population."""
    names = ("pressure", "swat", "sgas") if gas else ("pressure", "swat")
    root = _prepare(tmp_path, names)
    run = tmp_path / "run"
    cfg = _config(root, run, "fixed_native")
    selected = ["sgas", "pressure"] if gas else ["swat"]
    cfg["case"]["target_fields"] = selected
    cfg["training"].update(epochs=2, stop_after_epoch=1)
    train(cfg)
    latest = run / "latest.pt"
    before = latest.read_bytes()
    ev = {"case": dict(cfg["case"]), "split": "test", "device": "cpu"}
    del ev["case"]["target_fields"]
    measured = evaluate(ev)
    assert list(measured["field"]) == measured["identity"]["target_order"] == selected
    assert all(v["count"] == 35 for v in measured["field"].values())
    ev["case"]["target_fields"] = selected
    assert evaluate(ev) == measured

    other = list(reversed(selected)) if gas else ["pressure"]
    ev["case"]["target_fields"] = cfg["case"]["target_fields"] = other
    with pytest.raises(ValueError, match="target order"):
        evaluate(ev)
    cfg["training"].update(resume=True, stop_after_epoch=2)
    with pytest.raises(ValueError, match=r"Resume (spec|identity)"):
        train(cfg)
    assert latest.read_bytes() == before
    cfg["case"]["target_fields"] = selected
    assert train(cfg)["epochs"] == 2


@pytest.mark.parametrize("feedback", ["off", "analytic"])
def test_wells_require_predicted_phase_fields(case_geometry_corpus, tmp_path, feedback):
    """Allow reordered complete states and reject partial states before training."""
    root, wells, gas = case_geometry_corpus
    run = tmp_path / "run"
    cfg = _well_training_options(
        root, wells, run, "fixed_hydraulic", feedback, model_options=_small_fno
    )
    selected = ["swat", "pressure"]
    if gas:
        selected.insert(0, "sgas")
    for missing in selected:
        cfg["case"]["target_fields"] = [s for s in selected if s != missing]
        with pytest.raises(ValueError, match=rf"(?=.*{missing})(?=.*well=off)"):
            train(cfg)
        assert not run.exists()
    cfg["case"]["target_fields"] = selected
    train(cfg)
    ev = {"case": dict(cfg["case"]), "split": "test", "device": "cpu"}
    del ev["case"]["target_fields"]
    result = evaluate(ev)
    assert list(result["field"]) == selected
    assert result["reported_bhp_source"] == "learned"
    assert result["bhp_feedback_source"] == feedback
    assert result["wells"]["BHP"]["count"] > 0
    assert ("WGPR" in result["wells"]) == gas


@pytest.mark.parametrize("fields", [("pressure", "swat"), ("pressure", "swat", "sgas")])
def test_shared_corpus_matches_separate_single_field_training(tmp_path, fields):
    """Match the separately prepared scalar workflow from initialization through scoring."""
    target = fields[-1]
    states, reports = [], []
    for label, stored in (("joint", fields), ("scalar", (target,))):
        (tmp_path / label).mkdir()
        root = _prepare(tmp_path / label, stored)
        run = tmp_path / label / "run"
        cfg = _config(root, run, "fixed_native")
        if label == "joint":
            cfg["case"]["target_fields"] = [target]
        train(cfg)
        state = torch.load(run / "latest.pt", weights_only=True)
        states.append(state["field_state"])
        report = evaluate({"case": cfg["case"], "device": "cpu", "split": "test"})
        reports.append((state["history"], report["field"]))
    assert states[0].keys() == states[1].keys()
    for name in states[0]:
        torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)
    assert reports[0] == reports[1]


@pytest.mark.parametrize(
    "selection", [None, ["swat", "sgas"]], ids=["legacy", "subset"]
)
def test_checkpoint_target_identity_cannot_relabel_weights(tmp_path, selection):
    """Check target order against an independent source when restoring same-width weights."""
    fields = ("pressure", "swat", "sgas")
    root = _prepare(tmp_path, fields)
    run = tmp_path / "run"
    cfg = _config(root, run, "fixed_native")
    cfg["case"]["target_fields"] = selection
    train(cfg)
    best = run / "best.pt"
    state = torch.load(best, weights_only=True)
    assert state["spec"].get("target_fields") == selection
    state["identity"]["target_order"].reverse()
    torch.save(state, best)
    ev = {"case": dict(cfg["case"]), "split": "test", "device": "cpu"}
    del ev["case"]["target_fields"]
    with pytest.raises(ValueError, match="differ from the selected checkpoint"):
        evaluate(ev)
    ev["case"]["target_fields"] = state["identity"]["target_order"]
    with pytest.raises(ValueError, match="target order"):
        evaluate(ev)


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_empty_wells_allow_single_field(tmp_path, gas):
    """Empty wells follow the same scalar training path as an explicit well-off run."""
    raw, fields, wells = (tmp_path / d for d in ("raw", "fields", "wells"))
    _sources(raw, gas, empty=True)
    _fields(raw, fields, gas, "[0,1,2,3,4,5]")
    prepare_well_corpus(raw, fields, wells)
    reports = []
    for mode in ("temporal", "off"):
        run = tmp_path / mode
        cfg = _well_training_options(
            fields, wells, run, "fixed_native", "analytic", model_options=_small_fno
        )
        if mode == "off":
            cfg["well"] = {"mode": "off"}
        cfg["case"]["target_fields"] = ["swat"]
        assert train(cfg)["well_mode"] == "off"
        report = evaluate({"case": cfg["case"], "split": "test", "device": "cpu"})
        assert list(report["field"]) == ["swat"] and not report["wells"]
        reports.append(report["field"])
    assert reports[0] == reports[1]
