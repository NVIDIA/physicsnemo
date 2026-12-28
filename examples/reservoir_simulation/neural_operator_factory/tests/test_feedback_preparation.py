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

"""Verify analytic material and gauge joins through both phase workflows."""

import json
import shutil

import pytest
import torch
from nof.data.analytic_inputs import load_feedback_inputs, prepare_case_static
from nof.data.prepare import discover_simulator_cases
from nof.data.prepare_wells import load_well_case
from nof.data.prepared_artifact import file_sha256, load_prepared_manifest
from nof.data.prepared_case import load_reservoir_grid
from nof.experiment import _models, _pressure_feedback, evaluate, train
from nof.field import open_field_dataset
from nof.forecast import run_forecast_epoch

from .analytic_fixture import fluid_spec
from .test_experiment import _cli, _small
from .test_fno3d import _small_fno
from .test_prepare_wells import _fields, _run, _sources
from .test_prepared_field import _compose


@pytest.fixture(
    scope="module", params=[False, True], ids=["oil-water", "oil-water-gas"]
)
def material_corpus(tmp_path_factory, request):
    """Prepare actual simulator binary records with a nonzero forecast origin."""
    gas = request.param
    root = tmp_path_factory.mktemp("feedback")
    raw, fields, wells = root / "raw", root / "fields", root / "wells"
    _sources(raw, gas, extreme=10000, populated_test=True, feedback_inputs=True)
    _fields(raw, fields, gas, "[1,2,3,4,5]")
    fluid = root / "rock-fluid.json"
    fluid.write_text(
        json.dumps(fluid_spec("three_phase_v1" if gas else "oil_water_v1"))
    )
    _run(
        "prepare_wells.py",
        [
            f"case.simulation_root={raw}",
            f"case.corpus_root={fields}",
            f"case.well_root={wells}",
            f"case.feedback_fluid={fluid}",
            "case.feedback_scaling=observed_role",
        ],
        root / "well-log",
    )
    return raw, fields, wells, gas


def test_material_and_gauge_populations(material_corpus):
    """Resolve inactive cells, seed composition, table regions and training-only stats."""
    _, fields, wells, gas = material_corpus
    manifest = load_prepared_manifest(fields / "manifest.json")
    fluid, stats, read = load_feedback_inputs(wells, manifest)
    case = read("case2")
    assert set(case) == (
        {"PVTNUM", "SATNUM", "RS_INIT"} if gas else {"PVTNUM", "SATNUM"}
    )
    assert torch.equal(case["SATNUM"], torch.ones(7, dtype=torch.long))
    if gas:
        torch.testing.assert_close(
            case["RS_INIT"], torch.arange(21, 28, dtype=torch.float64)
        )
    assert fluid["phase_profile"] == ("three_phase_v1" if gas else "oil_water_v1")
    train = load_well_case(wells, manifest, "case1")
    assert train["steps"][0]["delta_time_days"] == pytest.approx(1.0)
    for role, name in (("injector", "WBHP_INJ"), ("producer", "WBHP_PRD")):
        values = [
            well["responses"]["wbhp"]
            for step in train["steps"]
            for well in step["wells"]
            if well["role"] == role and (well["responses"].get("wbhp") or 0) > 0
            for _ in {c["cell"] for c in well["completions"]}
        ]
        assert stats[name]["count"] == len(values)
        assert stats[name]["mean"] == pytest.approx(sum(values) / len(values))


def test_analytic_solver_uses_field_device(material_corpus):
    """Move the analytic material tables together with a field model on any device."""
    _, fields, wells, gas = material_corpus
    manifest = load_prepared_manifest(fields / "manifest.json")
    feedback, _ = _pressure_feedback(
        {"feedback": "analytic", "feedback_control_policy": "declared"},
        wells,
        manifest,
        "three_phase_v1" if gas else "oil_water_v1",
        "meta",
    )
    buffers = list(feedback.solver.buffers())
    assert buffers and all(buffer.device.type == "meta" for buffer in buffers)


@pytest.mark.parametrize("feedback", ["off", "analytic"])
def test_learned_reports_with_feedback_cli(material_corpus, tmp_path, feedback):
    """Train and evaluate the learned reporting head with optional analytic feedback."""
    _, fields, wells, gas = material_corpus
    common = [
        f"case.corpus_root={fields}",
        f"case.well_root={wells}",
        f"case.run_root={tmp_path / 'run'}",
        "device=cpu",
    ]
    args = [
        *common,
        *_small(),
        f"well.feedback={feedback}",
        "well.feedback_control_policy=declared",
        "case.feedback_scaling=observed_role",
        "well.head.width=4",
        "well.head.modes=2",
        "well.head.history=4",
        "well.head.decoder_width=4",
        f"mapping.mode={'fixed_native' if gas else 'dense'}",
    ]
    trained = _cli("train", args, tmp_path / "train-log")
    measured = _cli("evaluate", common, tmp_path / "test-log")
    assert (
        trained["reported_bhp_source"] == measured["reported_bhp_source"] == "learned"
    )
    assert trained["bhp_feedback_source"] == measured["bhp_feedback_source"] == feedback
    assert measured["well_mode"] == "temporal" and measured["case_ids"] == ["case2"]
    assert measured["wells"]["BHP"]["count"] > 0
    assert measured["seed_report_id"] == 1 and measured["forecast_report_ids"] == [
        2,
        3,
        4,
        5,
    ]
    assert ("WGPR" in measured["wells"]) == gas
    assert (measured["bhp_feedback"] is None) == (feedback == "off")
    if feedback == "analytic":
        assert (
            measured["identity"]["bhp_feedback"]["connection_policy"]
            == "declared_ijk_v1"
        )


def _well_training_options(
    fields, wells, run, mode, feedback, *, model_options=_small_fno
):
    options = [
        *model_options(),
        "well=temporal",
        f"well.feedback={feedback}",
        "well.feedback_control_policy=declared",
        "case.feedback_scaling=observed_role",
        "well.head.width=4",
        "well.head.modes=2",
        "well.head.history=4",
        "well.head.decoder_width=4",
        f"case.corpus_root={fields}",
        f"case.well_root={wells}",
        f"case.run_root={run}",
        f"mapping.mode={mode}",
    ]
    if mode == "fixed_geometric":
        options.append("mapping.latent_shape=[3,3,3]")
    cfg = _compose("train", options)
    cfg["device"] = "cpu"
    return cfg


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_train_learned_feedback_without_fluid(tmp_path, gas):
    """Use one case setting in preparation and training, then restore it for scoring."""
    raw, fields, wells, run = [
        tmp_path / name for name in ("raw", "fields", "wells", "run")
    ]
    _sources(raw, gas, populated_test=True)
    _fields(raw, fields, gas, "[1,2,3,4,5]")
    options = [
        f"case.simulation_root={raw}",
        f"case.corpus_root={fields}",
        f"case.well_root={wells}",
        "case.well_feedback=learned",
        "case.feedback_control_policy=declared",
        "case.feedback_scaling=observed_role",
    ]
    _run("prepare_wells.py", options, tmp_path / "well-log")
    assert not (wells / "analytic_fluid.json").exists()
    cfg = _compose(
        "train",
        [
            *_small(),
            *options,
            f"case.run_root={run}",
            "well=temporal",
            "well.head.width=4",
            "well.head.modes=2",
            "well.head.history=4",
            "well.head.decoder_width=4",
            f"mapping.mode={'fixed_native' if gas else 'dense'}",
        ],
    )
    assert cfg["well"]["feedback"] == "learned"
    cfg["device"] = "cpu"
    train(cfg)
    report = evaluate({"case": cfg["case"], "device": "cpu", "split": "test"})
    assert report["bhp_feedback_source"] == report["reported_bhp_source"] == "learned"
    assert report["bhp_feedback"]["accepted"] > 0
    assert (
        report["field"]["pressure"]["count"] == 28
        and report["wells"]["BHP"]["count"] > 0
    )
    assert ("WGPR" in report["wells"]) == gas


@pytest.mark.parametrize("feedback", ["off", "analytic"])
@pytest.mark.parametrize("mode", ["dense", "fixed_native", "fixed_geometric"])
def test_fno3d_learned_wells(material_corpus, tmp_path, mode, feedback):
    """Fit and restore joint fields and learned free responses on the original cells."""
    _, fields, wells, gas = material_corpus
    _check_learned_well_training(fields, wells, gas, tmp_path / "run", mode, feedback)


def _check_learned_well_training(
    fields, wells, gas, run, mode, feedback, model_options=_small_fno
):
    cfg = _well_training_options(
        fields, wells, run, mode, feedback, model_options=model_options
    )
    trained = train(cfg)
    epoch = json.loads((run / "epochs.jsonl").read_text())
    report = evaluate({"case": cfg["case"], "device": "cpu", "split": "test"})
    assert trained["best_epoch"] == report["epoch"] == 1
    assert report["forecast_report_ids"] == [2, 3, 4, 5]
    assert report["seed_report_id"] == 1
    targets = ["pressure", "swat", "sgas"] if gas else ["pressure", "swat"]
    assert report["identity"]["target_order"] == targets
    forcing = ["log_permx", "time"]
    if feedback == "analytic":
        forcing += ["WBHP_PRD", "WBHP_INJ"]
    if model_options is _small_fno:
        assert report["identity"]["forcing_order"] == forcing
    manifest = load_prepared_manifest(fields / "manifest.json")
    for result, case_id in (
        (epoch["train"], "case1"),
        (epoch["validation"], "case0"),
        (report, "case2"),
    ):
        assert result["case_ids"] == [case_id]
        assert result["optimizer_updates"] == int(result is epoch["train"])
        assert result["reported_bhp_source"] == "learned"
        assert result["bhp_feedback_source"] == feedback
        assert list(result["field"]) == targets
        assert all(v["count"] == 28 for v in result["field"].values())
        responses = ["BHP", "WOPR", "WWPR"] + (["WGPR"] if gas else [])
        assert list(result["wells"]) == responses
        steps = load_well_case(wells, manifest, case_id)["steps"][1:]
        for name in responses:
            key = "wbhp" if name == "BHP" else name.lower()
            count = sum(
                w["response_eligible"][key] for step in steps for w in step["wells"]
            )
            metric = result["wells"][name]
            assert metric["count"] == count
            if count:
                assert 0 <= metric["mae"] <= metric["rmse"] + 1e-8
            else:
                assert metric["mae"] is None and metric["rmse"] is None
        if feedback == "analytic":
            assert result["bhp_feedback"]["accepted"] > 0
        else:
            assert result["bhp_feedback"] is None
    assert report["wells"]["BHP"]["count"] > 0
    assert report["wells"]["WWPR"]["count"] > 0
    return report


def test_well_loss_reaches_spatial_fno(material_corpus, tmp_path):
    """Adding well loss changes field Fourier gradients through the decoded completion fields."""
    _, fields, wells, _ = material_corpus
    _check_well_loss_gradients(fields, wells, tmp_path / "run", "fixed_geometric")


def _check_well_loss_gradients(fields, wells, run, mode):
    cfg = _well_training_options(fields, wells, run, mode, "analytic")
    data = open_field_dataset(fields, mode)
    torch.manual_seed(cfg["training"]["seed"])
    field, head, read_case, feedback, _ = _models(cfg["case"], cfg, data, "cpu")
    # Keep parameters fixed and compare gradients on exactly the same case.
    optimizer = torch.optim.SGD([*field.parameters(), *head.parameters()], lr=0.0)
    spectral = next(field.model.branch1.spectral_convs.parameters())
    gradients = []
    for weight in (0.0, 1.0):
        run_forecast_epoch(
            field,
            data,
            device="cpu",
            optimizer=optimizer,
            well_model=head,
            well_cases=read_case,
            feedback=feedback,
            well_loss_weight=weight,
        )
        gradients.append(spectral.grad.detach().clone())
        if weight:
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()
            )
    assert torch.isfinite(gradients[1]).all()
    assert not torch.equal(*gradients)


def test_missing_material_input_is_explicit(tmp_path):
    """Absent region IDs or dissolved gas cannot silently become three-phase defaults."""
    raw, fields = tmp_path / "raw", tmp_path / "fields"
    _sources(raw, True)
    _fields(raw, fields, True, "[0,1,2,3,4,5]")
    fluid = fluid_spec("three_phase_v1")
    src = discover_simulator_cases(raw)[0]
    manifest = load_prepared_manifest(fields / "manifest.json")
    grid = load_reservoir_grid(
        fields / "geometry" / f"{manifest.cases[0].geometry_fingerprint}.pt"
    )
    with pytest.raises(ValueError, match="Missing PVTNUM"):
        prepare_case_static(src, grid, 0, fluid, {})
    with pytest.raises(ValueError, match="missing dissolved gas RS"):
        prepare_case_static(src, grid, 0, fluid, {"PVTNUM": 1, "SATNUM": 1})


def test_case_static_bound_to_field_geometry(material_corpus, tmp_path):
    """Reject internally consistent well artifacts paired with a different field grid."""
    _, fields, wells, _ = material_corpus
    copied = shutil.copytree(wells, tmp_path / "wells")
    index_path = copied / "manifest.json"
    index = json.loads(index_path.read_text())
    record = index["cases"]["case2"]
    record["geometry_fingerprint"] = "0" * 64
    receipt = record["analytic_static"]
    path = copied / receipt["path"]
    payload = torch.load(path, weights_only=True)
    payload["geometry"] = record["geometry_fingerprint"]
    torch.save(payload, path)
    receipt["sha256"] = file_sha256(path)
    index_path.write_text(json.dumps(index))
    _, _, read = load_feedback_inputs(
        copied, load_prepared_manifest(fields / "manifest.json")
    )
    with pytest.raises(ValueError, match="geometry"):
        read("case2")


def test_legacy_case_binds_retained_selective_schedule_only_for_feedback(
    material_corpus, tmp_path
):
    """Verify old case files on load without changing field-only or learned inputs."""
    _, fields, wells, _ = material_corpus
    copied = shutil.copytree(wells, tmp_path / "wells")
    manifest = load_prepared_manifest(fields / "manifest.json")
    index_path = copied / "manifest.json"
    index = json.loads(index_path.read_text())
    receipt = index["cases"]["case2"]
    case_path = copied / receipt["path"]
    case = json.loads(case_path.read_text())
    case.pop("analytic_connection_policy")
    case["schedule_context"].insert(
        0,
        {
            "time_days": 0,
            "keyword": "WELOPEN",
            "records": [["I", "SHUT", "1", "1", "1"]],
        },
    )
    case_path.write_text(json.dumps(case))
    receipt["sha256"] = file_sha256(case_path)
    index_path.write_text(json.dumps(index))
    baseline = load_well_case(copied, manifest, "case2")
    analytic = load_well_case(copied, manifest, "case2", analytic_completions=True)
    baseline_conn = baseline["steps"][0]["wells"][0]["completions"][0]
    analytic_conn = analytic["steps"][0]["wells"][0]["completions"][0]
    assert "declared_open" not in baseline_conn
    assert analytic_conn["declared_open"] is False
    assert analytic_conn["open"] == baseline_conn["open"]
