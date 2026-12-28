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
"""Exercise train-only pressure scaling and well support independently of material tables."""

import json
import statistics

import pytest
import torch
from nof.data.analytic_inputs import load_feedback_inputs, load_learned_feedback_inputs
from nof.data.prepare_wells import load_well_case, prepare_well_corpus
from nof.data.prepared_artifact import file_sha256, load_prepared_manifest

from .analytic_fixture import fluid_spec
from .test_prepare_wells import _fields, _sources


@pytest.fixture(params=[False, True], ids=["oil-water", "oil-water-gas"])
def gauge_corpus(tmp_path, request):
    """Build raw simulator cases without material regions or initial dissolved gas."""
    gas = request.param
    raw, fields = tmp_path / "source", tmp_path / "fields"
    _sources(raw, gas, extreme=10000, empty_cases=(2,))
    for n in (0, 1):
        schedule = raw / f"case{n}.inc"
        producer = "'P' 1 1 1 1 OPEN /\n 'P' 2 1 1 1 OPEN /\n" if n == 1 else ""
        schedule.write_text(
            f"COMPDAT\n 'I' 1 {n + 1} 1 1 OPEN /\n "
            + producer
            + "/\n"
            + schedule.read_text()
        )
    _fields(raw, fields, gas, "[1,2,3,4,5]")
    return raw, fields, load_prepared_manifest(fields / "manifest.json")


@pytest.mark.parametrize("policy", ["observed_role", "completion_raster"])
def test_learned_preparation_without_material(gauge_corpus, tmp_path, policy):
    """Learned preparation ignores material inputs and the held-out BHP extremes."""
    raw, fields, manifest = gauge_corpus
    wells = tmp_path / "wells"
    prepare_well_corpus(
        raw,
        fields,
        wells,
        feedback_source="learned",
        feedback_fluid=tmp_path / "unused.json",
        feedback_scaling=policy,
    )
    metadata = json.loads((wells / "manifest.json").read_text())
    assert metadata["pressure_feedback"]["pressure_unit"] == "bar"
    assert metadata["pressure_feedback"]["fit_case_ids"] == ["case1"]
    assert (
        "analytic_feedback" not in metadata
        and not (wells / "analytic_fluid.json").exists()
    )
    stats, support = load_learned_feedback_inputs(
        wells, manifest, scaling_policy=policy
    )
    train_rows = support("case1")
    assert support("case2") == {}
    if policy == "completion_raster":
        assert set(train_rows) == {"I", "P"} and set(support("case0")) == {"I"}
        assert all(row["count"] == 15 for row in stats.values())
    else:
        assert train_rows == {}
        assert all(row["count"] > 0 for row in stats.values())
    training = load_well_case(wells, manifest, "case1")["steps"]
    for role, channel in (("injector", "WBHP_INJ"), ("producer", "WBHP_PRD")):
        values = []
        for step in training:
            gauges = {
                w["name"]: w["responses"].get("wbhp")
                for w in step["wells"]
                if w["role"] == role
            }
            if policy == "completion_raster":
                values.extend(
                    (gauges.get(name) or 0)
                    for name, rows in train_rows.items()
                    for _ in rows
                )
            else:
                values.extend(
                    gauges[w["name"]]
                    for w in step["wells"]
                    if (gauges.get(w["name"]) or 0) > 0
                    for _ in {c["cell"] for c in w["completions"]}
                )
        std = (
            statistics.stdev(values)
            if policy == "completion_raster"
            else statistics.pstdev(values)
        )
        assert stats[channel] == pytest.approx(
            {"count": len(values), "std": std, "mean": statistics.mean(values)}
        )
    with pytest.raises(ValueError, match="analytic feedback"):
        load_feedback_inputs(wells, manifest, scaling_policy=policy)
    with pytest.raises(ValueError, match="scaling policy"):
        load_learned_feedback_inputs(
            wells,
            manifest,
            scaling_policy=(
                "completion_raster" if policy == "observed_role" else "observed_role"
            ),
        )
    metadata["pressure_feedback"]["pressure_unit"] = "psi"
    (wells / "manifest.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="bar"):
        load_learned_feedback_inputs(wells, manifest, scaling_policy=policy)
    metadata["pressure_feedback"]["pressure_unit"] = "bar"
    metadata["pressure_feedback"]["fit_case_ids"] = ["case0"]
    (wells / "manifest.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="population or seed"):
        load_learned_feedback_inputs(wells, manifest, scaling_policy=policy)


def test_learned_support_checks_case_identity(gauge_corpus, tmp_path):
    """Reject a wrong realization's completion support even if its file hash matches."""
    raw, fields, manifest = gauge_corpus
    wells = tmp_path / "wells"
    prepare_well_corpus(
        raw,
        fields,
        wells,
        feedback_source="learned",
        feedback_scaling="completion_raster",
    )
    metadata = json.loads((wells / "manifest.json").read_text())
    receipt = metadata["cases"]["case1"]["pressure_static"]
    path = wells / receipt["path"]
    payload = torch.load(path, weights_only=True)
    assert set(payload["static"]) == {"completion_rows"}
    payload["case_id"] = "case2"
    torch.save(payload, path)
    receipt["sha256"] = file_sha256(path)
    (wells / "manifest.json").write_text(json.dumps(metadata))
    _, support = load_learned_feedback_inputs(
        wells, manifest, scaling_policy="completion_raster"
    )
    with pytest.raises(ValueError, match="case, geometry or seed"):
        support("case1")


def test_gauge_metadata_can_be_reused_from_analytic(tmp_path):
    """A learned model can reuse an existing analytic corpus without opening fluid tables."""
    raw, fields, wells = (tmp_path / label for label in ("raw", "fields", "wells"))
    _sources(raw, False, empty_cases=(0, 2), feedback_inputs=True)
    schedule = raw / "case1.inc"
    schedule.write_text(
        "COMPDAT\n 'I' 1 2 1 1 OPEN /\n 'P' 1 1 1 1 OPEN /\n 'P' 2 1 1 1 OPEN /\n/\n"
        + schedule.read_text()
    )
    _fields(raw, fields, False, "[1,2,3,4,5]")
    fluid = tmp_path / "fluid.json"
    fluid.write_text(json.dumps(fluid_spec("oil_water_v1")))
    prepare_well_corpus(
        raw, fields, wells, feedback_fluid=fluid, feedback_scaling="completion_raster"
    )
    manifest = load_prepared_manifest(fields / "manifest.json")
    _, expected, read = load_feedback_inputs(
        wells, manifest, scaling_policy="completion_raster"
    )
    (wells / "analytic_fluid.json").unlink()
    actual, support = load_learned_feedback_inputs(
        wells, manifest, scaling_policy="completion_raster"
    )
    assert actual == expected
    assert support("case1") == read("case1")["completion_rows"]


def test_reprepare_missing_feedback_metadata(gauge_corpus, tmp_path):
    """Historical corpora built with feedback off must be explicitly prepared for feedback."""
    raw, fields, manifest = gauge_corpus
    wells = tmp_path / "wells"
    prepare_well_corpus(raw, fields, wells)
    with pytest.raises(ValueError, match="learned feedback"):
        load_learned_feedback_inputs(wells, manifest)
