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

"""End-to-end field and learned-well checks on realization-specific reservoir grids."""

import json

import pytest
import torch
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepare_wells import (
    load_well_case,
    load_well_scalers,
    prepare_well_corpus,
)
from nof.data.prepared_artifact import load_prepared_manifest
from nof.experiment import evaluate, train
from nof.field import build_field_operator, open_field_dataset

from .analytic_fixture import fluid_spec
from .reservoir_cli_fixture import FIELD_OVERRIDES
from .test_experiment import _small
from .test_feedback_preparation import _well_training_options
from .test_fno3d import _small_fno
from .test_prepare_wells import _sources
from .test_prepared_field import _compose

# ACTNUM uses simulator (I-fastest) order and NNC endpoints are one-based.
_GRIDS = (
    {"active": [1, 0, 1, 1, 1, 1, 1, 1], "nnc": [(3, 8, 8)]},
    {"active": [1] * 8, "nnc": [(2, 7, 0)]},
    {"active": [0, 0, 1, 1, 1, 1, 1, 1], "nnc": [(3, 8, 5), (4, 7, 9)]},
    {"active": [1, 0, 1, 1, 1, 1, 1, 1], "nnc": [(4, 7, 4)]},
    {"active": [0, 1, 0, 1, 0, 1, 0, 1]},
)


def _completion(case_index, step, well):
    if well == "I":
        return [0, 1, 0]
    if step == 2 and case_index == 2:
        return [1, 1, 1]
    return [1, 0, 1] if step < 2 else [1, 1, 0]


def _make_sources(raw, gas):
    _sources(
        raw,
        gas,
        populated_test=True,
        empty_cases=(4,),
        feedback_inputs=True,
        case_grids=_GRIDS,
        completion_ijk=_completion,
    )


@pytest.fixture(
    scope="module", params=[False, True], ids=["oil-water", "oil-water-gas"]
)
def case_geometry_corpus(tmp_path_factory, request):
    """Prepare two unlike training grids plus held-out grids with populated and empty wells."""
    gas = request.param
    root = tmp_path_factory.mktemp("case-geometry")
    raw, fields, wells = (root / key for key in ("simulations", "fields", "wells"))
    _make_sources(raw, gas)
    overrides = [
        *FIELD_OVERRIDES,
        f"case.simulation_root={raw}",
        f"case.corpus_root={fields}",
        "case.report_steps=[1,2,3,4,5]",
        "case.split_sizes=[2,1,2]",
        "split.held_out_cases=[case2,case4]",
        "representation.geometry_policy=per_realization",
        "representation.mapping.property_policy=per_realization",
    ]
    prepare_reservoir_corpus(
        _compose("prepare" if gas else "prepare_oil_water", overrides)
    )
    fluid = root / "fluid.json"
    fluid.write_text(
        json.dumps(fluid_spec("three_phase_v1" if gas else "oil_water_v1"))
    )
    prepare_well_corpus(raw, fields, wells, feedback_fluid=fluid)
    return fields, wells, gas


def test_case_completion_identity(case_geometry_corpus):
    """Check stored completion rows and sampled values against source IJK and simulator fields."""
    fields, wells, gas = case_geometry_corpus
    manifest = load_prepared_manifest(fields / "manifest.json")
    assert load_well_scalers(wells, fields / "manifest.json")["fit_case_ids"] == [
        "case0",
        "case1",
    ]
    seen = {}
    producer_location = {}
    for n, spec in enumerate(_GRIDS):
        name = f"case{n}"
        steps = load_well_case(wells, manifest, name)["steps"]
        active = [cell for cell, enabled in enumerate(spec["active"]) if enabled]
        for step in steps:
            for well in step["wells"]:
                for comp in well["completions"]:
                    i, j, k = comp["ijk"]
                    global_cell = i + 2 * j + 4 * k
                    assert comp["cell"] == active.index(global_cell)
                    assert comp["fields"]["pressure"] == pytest.approx(
                        220 + global_cell + step["timestep_id"] + n
                    )
                    assert ("sgas" in comp["fields"]) == gas
                    if well["name"] == "I":
                        seen[name] = comp["cell"]
                    if well["name"] == "P" and step["timestep_id"] == 2:
                        producer_location[name] = tuple(comp["ijk"])
        if n == 4:
            assert all(step["wells"] == [] for step in steps)
    assert seen == {"case0": 1, "case1": 2, "case2": 0, "case3": 1}
    assert producer_location == {"case1": (1, 1, 0), "case2": (1, 1, 1)}


def test_connectivity_only_changes_local_transfer(case_geometry_corpus):
    """An NNC opened to a different cell changes the map even when the active set is identical."""
    fields, _, _ = case_geometry_corpus
    train_data = open_field_dataset(fields, "fixed_hydraulic")
    val_data = open_field_dataset(fields, "fixed_hydraulic", split="val")
    arch = _compose("field", ["model=fno3d"])["arch"]
    model = build_field_operator(arch, train_data, mode="fixed_hydraulic")

    def encoded_at_destination(dataset, case_id):
        active = dataset.grid_for_case(case_id).logical_indices
        source = (active == torch.tensor([0, 1, 0])).all(dim=1).float()
        bound = model.for_case(dataset, case_id)
        return bound.mapping.encode(source.reshape(1, -1, 1, 1))[
            0, 1, 1, 1, 0, 0
        ].item()

    # case0 connects global cells 3 and 8 directly; case3 connects 4 and 7.
    # The impulse cannot reach node (1,1,1) by a single ordinary face.
    assert encoded_at_destination(train_data, "case0") > 0
    assert encoded_at_destination(val_data, "case3") == 0
    assert encoded_at_destination(train_data, "case0") > 0


@pytest.mark.parametrize(
    "mode,model_options",
    [
        ("dense", _small),
        ("fixed_native", _small),
        ("fixed_geometric", _small),
        ("fixed_hydraulic", _small),
        ("fixed_hydraulic", _small_fno),
    ],
    ids=["dense", "native", "geometric", "hydraulic", "hydraulic-fno"],
)
@pytest.mark.parametrize("feedback", ["off", "analytic"])
def test_case_geometry_learned_forecast(
    case_geometry_corpus, tmp_path, mode, model_options, feedback
):
    """Train and restore with different active rows, connections and well populations by case."""
    fields, wells, gas = case_geometry_corpus
    cfg = _well_training_options(
        fields, wells, tmp_path / "run", mode, feedback, model_options=model_options
    )
    trained = train(cfg)
    epoch = json.loads((tmp_path / "run" / "epochs.jsonl").read_text())
    test = evaluate({"case": cfg["case"], "device": "cpu", "split": "test"})
    assert trained["best_epoch"] == test["epoch"] == 1
    manifest = load_prepared_manifest(fields / "manifest.json")
    for split, result in (
        ("train", epoch["train"]),
        ("val", epoch["validation"]),
        ("test", test),
    ):
        cases = manifest.splits[split]
        assert sorted(result["case_ids"]) == sorted(cases)
        assert result["optimizer_updates"] == (len(cases) if split == "train" else 0)
        assert result["reported_bhp_source"] == "learned"
        assert result["bhp_feedback_source"] == feedback
        assert list(result["field"]) == (
            ["pressure", "swat", "sgas"] if gas else ["pressure", "swat"]
        )
        rows = sum(sum(_GRIDS[int(case[-1])]["active"]) for case in cases)
        assert all(metric["count"] == 4 * rows for metric in result["field"].values())
        assert list(result["wells"]) == ["BHP", "WOPR", "WWPR"] + (
            ["WGPR"] if gas else []
        )
        refs = [
            well["response_eligible"]
            for case in cases
            for step in load_well_case(wells, manifest, case)["steps"][1:]
            for well in step["wells"]
        ]
        for name, metric in result["wells"].items():
            key = "wbhp" if name == "BHP" else name.lower()
            assert metric["count"] == sum(mask[key] for mask in refs)
            if metric["count"]:
                assert 0 <= metric["mae"] <= metric["rmse"] + 1.0e-8
        if feedback == "analytic":
            assert result["bhp_feedback"]["accepted"] > 0
    assert test["wells"]["BHP"]["count"] > 0 and test["wells"]["WWPR"]["count"] > 0


def test_foreign_well_geometry_refused(case_geometry_corpus, tmp_path):
    """Reject a plausible row on the wrong active set and a rehashed foreign well payload."""
    from nof.data.prepare_wells import validate_well_completion_rows
    from nof.data.prepared_artifact import file_sha256

    fields, wells, _ = case_geometry_corpus
    manifest = load_prepared_manifest(fields / "manifest.json")
    case_id = "case2"
    steps = load_well_case(wells, manifest, case_id)["steps"]
    foreign = open_field_dataset(
        fields, "fixed_hydraulic", split="train"
    ).grid_for_case("case1")
    with pytest.raises(ValueError, match="completion IJK"):
        validate_well_completion_rows(steps, foreign.logical_indices)

    index = json.loads((wells / "manifest.json").read_text())
    receipt = index["cases"][case_id]
    case = json.loads((wells / receipt["path"]).read_text())
    receipt["path"] = "foreign.json"
    path = tmp_path / receipt["path"]
    case["geometry_fingerprint"] = index["cases"]["case1"]["geometry_fingerprint"]
    path.write_text(json.dumps(case))
    receipt["sha256"] = file_sha256(path)
    (tmp_path / "manifest.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="different field geometry"):
        load_well_case(tmp_path, manifest, case_id)
