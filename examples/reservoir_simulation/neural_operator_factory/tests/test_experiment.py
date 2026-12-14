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

"""Exercise the public train and evaluate stages on prepared simulator outputs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from nof.data.prepare_wells import prepare_well_corpus
from nof.experiment import evaluate, train

from .test_fno3d import _small_fno
from .test_prepare_wells import _fields, _sources
from .test_prepared_field import _compose

_RECIPE = Path(__file__).resolve().parents[1]


def _cli(stage, overrides, working):
    """Run a stage in a fresh process, including Hydra composition and restoration."""
    result = subprocess.run(  # noqa: S603 - fixed recipe script, generated test directories
        [
            sys.executable,
            str(_RECIPE / f"{stage}.py"),
            *overrides,
            f"hydra.run.dir={working}",
        ],
        cwd=working.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def _small():
    """Exercise the recipe architecture at a local smoke-test size."""
    return [
        "training.epochs=1",
        "arch.width=4",
        "arch.trunk.hidden_width=4",
        "arch.trunk.num_layers=2",
        "arch.decoder.width=4",
        "arch.padding=auto",
        "arch.branch1.layers.num_fourier_layers=1",
        "arch.branch2.layers.num_fourier_layers=1",
        "arch.branch1.layers.modes=[1,1,1]",
        "arch.branch2.layers.modes=[1,1,1]",
    ]


@pytest.fixture(
    scope="module", params=[False, True], ids=["oil-water", "oil-water-gas"]
)
def prepared(tmp_path_factory, request):
    """Prepare a separate simulator ensemble for each phase configuration."""
    root = tmp_path_factory.mktemp("simulator")
    raw, fields, wells = root / "raw", root / "fields", root / "wells"
    _sources(raw, request.param, populated_test=True)
    _fields(raw, fields, request.param, "[0,1,2,3,4,5]")
    prepare_well_corpus(raw, fields, wells)
    return fields, wells, request.param


@pytest.mark.parametrize("enabled", [False, True], ids=["wells-off", "wells-on"])
def test_train_evaluate_cli(tmp_path, prepared, enabled):
    """Score only forecast active cells and free, observed responses on the held-out split."""
    fields, wells, gas = prepared
    run = tmp_path / "run"
    common = [f"case.corpus_root={fields}", f"case.run_root={run}", "device=cpu"]
    prepare_well = [f"case.well_root={wells}"] if enabled else []
    mapping = "fixed_native" if gas == enabled else "dense"
    well = (
        [
            "well=temporal",
            "well.feedback=off",
            "well.head.width=4",
            "well.head.modes=2",
            "well.head.history=4",
            "well.head.decoder_width=4",
        ]
        if enabled
        else ["well=off"]
    )
    result = _cli(
        "train",
        [*common, *prepare_well, *_small(), *well, f"mapping.mode={mapping}"],
        tmp_path / "train-log",
    )
    assert result["best_epoch"] == 1
    entry = json.loads((run / "epochs.jsonl").read_text())
    assert entry["train"]["case_ids"] == ["case1"]
    assert entry["train"]["optimizer_updates"] == 1
    assert entry["validation"]["case_ids"] == ["case0"]
    assert entry["validation"]["optimizer_updates"] == 0
    metrics = _cli("evaluate", [*common, *prepare_well], tmp_path / "evaluate-log")
    assert metrics == json.loads((run / "test_metrics.json").read_text())
    for report in (result, entry["train"], entry["validation"], metrics):
        assert report["reported_bhp_source"] == ("learned" if enabled else None)
        assert report["bhp_feedback_source"] == "off"
    assert "well_ratios" not in entry["train"]
    assert "well_ratios" not in entry["validation"]
    if enabled:
        assert set(metrics["well_ratios"]) == ({"WWCT", "WGOR"} if gas else {"WWCT"})
        for ratio in metrics["well_ratios"].values():
            assert ratio["eligible_count"] > 0
            assert (
                ratio["count"] + ratio["invalid_prediction_count"]
                == ratio["eligible_count"]
            )
            if ratio["count"]:
                assert ratio["mae"] >= 0 and ratio["rmse"] >= 0
    else:
        assert metrics["well_ratios"] == {}
    assert metrics["case_ids"] == ["case2"]
    assert metrics["seed_report_id"] == 0 and metrics["forecast_report_ids"] == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert set(metrics["field"]) == (
        {"pressure", "swat", "sgas"} if gas else {"pressure", "swat"}
    )
    assert all(
        value["count"] == 35 and value["rmse"] >= 0
        for value in metrics["field"].values()
    )
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if enabled:
        assert set(metrics["wells"]) == (
            {"BHP", "WOPR", "WWPR", "WGPR"} if gas else {"BHP", "WOPR", "WWPR"}
        )
        assert all(
            value["count"] > 0 and value["mae"] >= 0
            for value in metrics["wells"].values()
        )
        assert metrics["well_coverage"]["eligible_responses"] == sum(
            x["count"] for x in metrics["wells"].values()
        )
        assert entry["train"]["wells"]["BHP"]["count"] > 0
        assert entry["validation"]["wells"]["BHP"]["count"] > 0
        assert checkpoint["well_state"]
        if not gas:
            # Checkpoints from before optional pressure feedback use the off path.
            checkpoint["spec"]["well"].pop("feedback")
            checkpoint["spec"]["well"].pop("feedback_control_policy")
            torch.save(checkpoint, run / "best.pt")
            previous = _cli("evaluate", [*common, *prepare_well], tmp_path / "old-log")
            assert previous["field"] == metrics["field"]
            assert previous["wells"] == metrics["wells"]
            assert previous["bhp_feedback_source"] == "off"
            other_wells = tmp_path / "other-wells"
            shutil.copytree(wells, other_wells)
            index_path = other_wells / "manifest.json"
            index = json.loads(index_path.read_text())
            index["response_source"] = "restart"
            index_path.write_text(json.dumps(index))
            with pytest.raises(ValueError, match="differ from the selected checkpoint"):
                evaluate(
                    _compose("evaluate", [*common, f"case.well_root={other_wells}"])
                )
            checkpoint["well_state"]["scale"][0] += 1.0
            torch.save(checkpoint, run / "best.pt")
            with pytest.raises(
                ValueError, match="differs from the prepared training scaler"
            ):
                evaluate(_compose("evaluate", [*common, *prepare_well]))
    else:
        assert not metrics["wells"] and metrics["well_mode"] == "off"
        assert checkpoint["well_state"] is None
        assert "well_manifest_sha256" not in metrics["identity"]


def test_selects_first_lowest_validation_field_loss(tmp_path, prepared, monkeypatch):
    """Keep the earlier minimum even when a later epoch improves the well loss."""
    from nof import experiment

    fields, wells, _ = prepared
    run = tmp_path / "run"
    options = [
        *_small(),
        "well.feedback=off",
        f"case.corpus_root={fields}",
        f"case.well_root={wells}",
        f"case.run_root={run}",
        "device=cpu",
        "well.head.width=4",
        "well.head.modes=2",
        "well.head.history=4",
        "well.head.decoder_width=4",
    ]
    run_epoch = experiment.run_forecast_epoch
    scores = iter([(2.0, 3.0), (1.0, 2.0), (1.0, 1.0)])

    def controlled_validation(model, dataset, **kwargs):
        report = run_epoch(model, dataset, **kwargs)
        if dataset.mode == "val":
            report["field_loss"], report["well_loss"] = next(scores)
        return report

    monkeypatch.setattr(experiment, "run_forecast_epoch", controlled_validation)
    cfg = _compose("train", options)
    cfg["training"]["epochs"] = 3
    result = train(cfg)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    assert result["best_epoch"] == checkpoint["epoch"] == 2
    assert result["validation_field_loss"] == checkpoint["validation_field_loss"] == 1.0


@pytest.mark.parametrize("model_options", [_small, _small_fno], ids=["tno", "fno3d"])
def test_empty_training_uses_field_only_path(tmp_path, model_options):
    """Automatic fallback produces the same field parameters and forecasts as well=off."""
    raw, fields, wells = tmp_path / "raw", tmp_path / "fields", tmp_path / "wells"
    _sources(raw, False, empty=True)
    _fields(raw, fields, False, "[0,1,2,3,4,5]")
    prepare_well_corpus(raw, fields, wells)
    reports, states = [], []
    for mode in ("temporal", "off"):
        run = tmp_path / mode
        common = [f"case.corpus_root={fields}", f"case.run_root={run}", "device=cpu"]
        if mode == "temporal":
            common.append(f"case.well_root={wells}")
        train(_compose("train", [*common, *model_options(), f"well={mode}"]))
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        assert checkpoint["well_state"] is None
        states.append(checkpoint["field_state"])
        reports.append(evaluate(_compose("evaluate", common)))
    assert reports[0]["field"] == reports[1]["field"]
    assert reports[0]["well_mode"] == reports[1]["well_mode"] == "off"
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(value, states[1][name]) for name, value in states[0].items())


def test_test_only_completions_are_inspected_at_evaluation(tmp_path):
    """The test population cannot change training admission or supply missing scalers."""
    raw, fields, wells = tmp_path / "raw", tmp_path / "fields", tmp_path / "wells"
    run = tmp_path / "run"
    _sources(raw, False, populated_test=True, empty_cases=(0, 1))
    _fields(raw, fields, False, "[0,1,2,3,4,5]")
    prepare_well_corpus(raw, fields, wells)
    common = [
        f"case.corpus_root={fields}",
        f"case.well_root={wells}",
        f"case.run_root={run}",
        "device=cpu",
    ]
    result = train(_compose("train", [*common, *_small()]))
    assert result["requested_well_mode"] == "temporal" and result["well_mode"] == "off"
    with pytest.raises(ValueError, match="test case case2 has completions"):
        evaluate(_compose("evaluate", common))
