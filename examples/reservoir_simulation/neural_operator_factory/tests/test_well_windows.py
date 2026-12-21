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

"""Exercise two-branch temporal forecasts with case-local well histories."""

from contextlib import ExitStack

import pytest
import torch
from nof import forecast
from nof.data.prepare_wells import load_well_case
from nof.data.prepared_artifact import load_prepared_manifest
from nof.experiment import evaluate, train
from wells.pressure_feedback import AnalyticFeedback, LearnedFeedback

from . import test_case_geometry_forecast as geometry_fixtures
from .test_experiment import _small
from .test_feedback_preparation import _well_training_options
from .test_resume import assert_exact
from .test_resume_recovery import _published

case_geometry_corpus = geometry_fixtures.case_geometry_corpus


def _windows():
    return [*_small(), "arch.input_window=2", "arch.output_window=3"]


def _trace(cfg, monkeypatch):
    """Observe both branches before mapping and the decoded active predictions."""
    bind = forecast.field_for_case
    calls = {}

    def capture(model, data, name):
        field = bind(model, data, name)
        calls[name] = []

        def observe(_module, args, kwargs, output):
            calls[name].append(
                tuple(
                    data.project_to_active_cells(v).clone()
                    for v in (args[0], kwargs["x_branch2"], output)
                )
            )

        # Dense cases share a module. Bind only the current case's active rows.
        hooks.close()
        hooks.enter_context(field.register_forward_hook(observe, with_kwargs=True))
        return field

    with ExitStack() as hooks, monkeypatch.context() as patch:
        patch.setattr(forecast, "field_for_case", capture)
        report = evaluate(dict(case=cfg["case"], split="test", device="cpu"))
    return report, calls


def _check_interior_gauge(cfg, monkeypatch, report, calls):
    """Change only the accepted report-3 injector gauge after the first field call."""
    source = cfg["well"]["feedback"]
    feedback = AnalyticFeedback if source == "analytic" else LearnedFeedback
    bind = feedback.bind
    probes = []

    def intervene(self, dataset, case_id, seed_step, device):
        case = bind(self, dataset, case_id, seed_step, device)
        propose = case.propose

        def shift(step, prediction):
            pressure, accepted = propose(step, prediction)
            if case_id == "case2" and step["timestep_id"] == 3:
                index = next(i for i, w in enumerate(step["wells"]) if w["name"] == "I")
                well = step["wells"][index]
                assert accepted[index] and well["role"] == "injector"
                probes.append(well["completions"][0]["cell"])
                # Leave the learned responses used for scoring untouched.
                pressure = pressure.clone()
                pressure[index] += 32 * case.scaling[1][1]
            return pressure, accepted

        case.propose = shift
        return case

    with monkeypatch.context() as patch:
        patch.setattr(feedback, "bind", intervene)
        changed, traced = _trace(cfg, monkeypatch)
    (cell,) = probes
    assert_exact(traced["case4"], calls["case4"])
    assert_exact(traced["case2"][0], calls["case2"][0])
    assert_exact(changed["by_report"][:3], report["by_report"][:3])
    # Reports 3 and 4 supply the next field call. Only the older injector
    # plane changes, and only report 5 of the final block is a real forecast.
    forcing, history, tail = calls["case2"][1]
    altered, states, output = traced["case2"][1]
    assert_exact(states, history)
    expected = torch.zeros_like(forcing)
    expected[0, cell, 0, -1] = 32
    torch.testing.assert_close(altered - forcing, expected, rtol=1e-5, atol=0)
    assert not torch.equal(output[..., 0, :], tail[..., 0, :])


@pytest.mark.parametrize("mode", ["dense", "fixed_hydraulic"])
@pytest.mark.parametrize("feedback", ["analytic", "learned", "off"])
def test_well_windows(case_geometry_corpus, tmp_path, monkeypatch, mode, feedback):
    """Consume two historical reports, forecast three, then score one final lead."""
    fields, wells, gas = case_geometry_corpus
    cfg = _well_training_options(
        fields, wells, tmp_path / "full", mode, feedback, model_options=_windows
    )
    resume = mode == "fixed_hydraulic" and feedback != "off"
    cfg["training"]["epochs"] = 2 if resume else 1
    train(cfg)
    report, calls = _trace(cfg, monkeypatch)
    assert report["case_ids"] == ["case2", "case4"]
    assert report["forecast_report_ids"] == [2, 3, 4, 5]
    assert report["reported_bhp_source"] == "learned"
    assert report["bhp_feedback_source"] == feedback
    if feedback != "off":
        assert report["bhp_feedback"]["accepted"] > 0
        _check_interior_gauge(cfg, monkeypatch, report, calls)
    assert report["by_case_well"]["case4"] == {}
    assert list(report["field"]) == ["pressure", "swat"] + (["sgas"] if gas else [])
    assert list(report["wells"]) == ["BHP", "WOPR", "WWPR"] + (["WGPR"] if gas else [])
    assert report["wells"]["BHP"]["count"] > 0
    assert all(score["count"] == 40 for score in report["field"].values())
    for name in report["case_ids"]:
        (forcing, seed, first), (later, history, tail) = calls[name]
        for branch in (forcing, seed):
            assert branch.shape[-2] == 2
            assert_exact(branch[..., 0, :], branch[..., 1, :])
        assert first.shape[-2:] == tail.shape[-2:] == (3, 3 if gas else 2)
        assert_exact(history, first[..., -2:, :])
        if feedback != "off":
            assert bool(later[..., -2:].any()) == (name == "case2")

    manifest = load_prepared_manifest(fields / "manifest.json")
    steps = load_well_case(wells, manifest, "case2")["steps"][1:]
    for lead, step in zip(report["by_report"], steps, strict=True):
        for field, scores in lead["wells"].items():
            key = "wbhp" if field == "BHP" else field.lower()
            expected = sum(w["response_eligible"][key] for w in step["wells"])
            assert scores["count"] == expected

    if not resume:
        return
    split = tmp_path / "split"
    cfg["case"]["run_root"] = str(split)
    cfg["training"]["stop_after_epoch"] = 1
    train(cfg)
    cfg["training"].update(resume=True, stop_after_epoch=None)
    saved = _published(split)
    for key in ("input_window", "output_window"):
        with pytest.raises(ValueError, match="Resume spec differs"):
            train(cfg | {"arch": cfg["arch"] | {key: 1}})
        assert _published(split) == saved
    train(cfg)
    full, resumed = [
        torch.load(folder / "latest.pt", weights_only=True)
        for folder in (tmp_path / "full", split)
    ]
    for key in (
        "history",
        "field_state",
        "well_state",
        "optimizer_state",
        "scheduler_state",
    ):
        assert_exact(resumed[key], full[key])
    assert_exact(_trace(cfg, monkeypatch), (report, calls))


@pytest.mark.parametrize("feedback", ["analytic", "learned"])
@pytest.mark.parametrize(
    "mode,history,horizon",
    [("fixed_native", 2, 1), ("fixed_geometric", 1, 3)],
)
def test_independent_well_windows(
    case_geometry_corpus, tmp_path, monkeypatch, feedback, mode, history, horizon
):
    """Use a grid MIONet with just one of the two windows extended."""
    fields, wells, _ = case_geometry_corpus

    def options():
        return [
            "model=mionet",
            *_small(),
            f"arch.input_window={history}",
            f"arch.output_window={horizon}",
        ]

    cfg = _well_training_options(
        fields, wells, tmp_path / "run", mode, feedback, model_options=options
    )
    train(cfg)
    report, calls = _trace(cfg, monkeypatch)
    assert report["bhp_feedback_source"] == feedback
    assert report["bhp_feedback"]["accepted"] > 0
    assert report["wells"]["BHP"]["count"] > 0
    for blocks in calls.values():
        assert [out.shape[-2] for _, _, out in blocks] == (
            [1, 1, 1, 1] if horizon == 1 else [3, 1]
        )
        for forcing, state, _ in blocks:
            assert forcing.shape[-2] == state.shape[-2] == history
        assert_exact(blocks[1][1][..., -1, :], blocks[0][2][..., -1, :])
