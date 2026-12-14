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

from .analytic_fixture import fluid_spec
from .test_experiment import _cli, _small
from .test_prepare_wells import _fields, _run, _sources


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
