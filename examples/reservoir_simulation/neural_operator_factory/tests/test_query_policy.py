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
"""Check external query requests across training, evaluation and restart."""

import copy

import pytest
import torch
from nof.experiment import evaluate, train

from . import test_case_geometry_forecast as geometry_fixtures
from .test_fno3d import _prepare
from .test_sensor_forecast import _cfg

case_geometry_corpus = geometry_fixtures.case_geometry_corpus

SITES = [
    {"name": "active", "ijk": [1, 0, 1]},
    {"name": "between", "ijk": [0.5, 0, 1]},
    {"name": "inactive", "ijk": [1, 1, 1]},
]


@pytest.mark.parametrize(
    "model,fields",
    [
        ("deeponet_sensors", ("pressure", "swat")),
        ("mionet_sensors", ("pressure", "swat", "sgas")),
    ],
)
def test_query_policy_and_checkpoint(tmp_path, model, fields):
    """Reuse a field checkpoint with different readouts and enforce continuity on resume."""
    corpus = _prepare(tmp_path, fields)
    run = tmp_path / "with_sites"
    cfg = _cfg(corpus, run, model, "direct_points")
    cfg["training"].update(epochs=2, stop_after_epoch=1)
    cfg["case"]["query_locations"] = copy.deepcopy(SITES)
    train(cfg)
    latest = run / "latest.pt"
    before = latest.read_bytes()
    saved = torch.load(latest, weights_only=True)
    validation = saved["history"][0]["validation"]
    assert "queries" not in saved["history"][0]["train"]
    assert "by_case" not in validation["queries"]
    assert all(v["count"] == 5 for v in validation["queries"]["field"].values())
    eval_cfg = {"case": dict(cfg["case"]), "device": "cpu", "split": "test"}
    eval_cfg["case"].pop("query_locations")
    original = evaluate(eval_cfg)
    assert original["queries"]["locations"] == SITES
    assert tuple(original["queries"]["fields"]) == fields
    assert all(v["count"] == 35 for v in original["field"].values())
    eval_cfg["case"]["query_locations"] = SITES[::-1]
    flipped = evaluate(eval_cfg)
    assert (
        flipped["field"] == original["field"] and flipped["wells"] == original["wells"]
    )
    assert flipped["queries"]["locations"] == SITES[::-1]
    for name in original["case_ids"]:
        a = original["queries"]["by_case"][name]
        b = flipped["queries"]["by_case"][name]
        assert a["reference_rows"][0] is not None and a["reference_rows"][1:] == [
            None,
            None,
        ]
        assert b["reference_rows"] == a["reference_rows"][::-1]
        for x, y in zip(a["reports"], b["reports"], strict=True):
            assert y["report_id"] == x["report_id"] and y["time_days"] == x["time_days"]
            torch.testing.assert_close(
                torch.tensor(y["predictions"]), torch.tensor(x["predictions"][::-1])
            )
    cfg["training"].update(resume=True, stop_after_epoch=2)
    cfg["case"]["query_locations"] = SITES[::-1]
    with pytest.raises(ValueError, match=r"(?i)resume|query"):
        train(cfg)
    assert latest.read_bytes() == before
    cfg["case"]["query_locations"] = SITES
    assert train(cfg)["epochs"] == 2

    # A model trained without readouts admits a new request at evaluation.
    bare_run = tmp_path / "without_sites"
    cfg["case"].pop("query_locations")
    cfg["case"]["run_root"] = str(bare_run)
    cfg["training"].update(resume=False, stop_after_epoch=1)
    train(cfg)
    bare = torch.load(bare_run / "latest.pt", weights_only=True)
    for k in saved["field_state"]:
        torch.testing.assert_close(
            saved["field_state"][k], bare["field_state"][k], rtol=0, atol=0
        )
    assert {k: v for k, v in validation.items() if k != "queries"} == bare["history"][
        0
    ]["validation"]
    report = evaluate(
        {
            "case": dict(cfg["case"], query_locations=[SITES[1]]),
            "device": "cpu",
            "split": "test",
        }
    )
    assert all(
        m == {"count": 0, "mae": None, "rmse": None}
        for m in report["queries"]["field"].values()
    )


def test_unsupported_model_rejects_readout_before_training(tmp_path):
    """Protect the native, fixed-grid operator's forecast semantics."""
    from .test_prepared_field import _compose

    corpus = _prepare(tmp_path, ("pressure", "swat"))
    run = tmp_path / "unsupported"
    cfg = _compose(
        "train",
        [
            "model=fno3d",
            "well=off",
            "device=cpu",
            f"case.corpus_root={corpus}",
            f"case.run_root={run}",
        ],
    )
    cfg["case"]["query_locations"] = SITES
    with pytest.raises(ValueError, match=r"(?i)quer|vector"):
        train(cfg)
    assert not (run / "latest.pt").exists()


@pytest.mark.parametrize("model", ["deeponet_sensors", "mionet_sensors"])
def test_query_coverage_keeps_case_local_well_forecasts(
    case_geometry_corpus, tmp_path, model
):
    """Match the full report on changing grids with analytic feedback and learned wells."""
    from .test_feedback_preparation import _well_training_options
    from .test_sensor_forecast import _options

    fields, wells, _ = case_geometry_corpus
    cfg = _well_training_options(
        fields,
        wells,
        tmp_path / "run",
        "fixed_hydraulic",
        "analytic",
        model_options=lambda: _options(model, "fixed_hydraulic"),
    )
    cfg["arch"]["branch1"]["sensors"]["locations"] = [[1, 1, 0], [1, 1, 1]]
    cfg["arch"]["branch1"]["inputs"] = ["forcing:*", "state:*"]
    if model == "mionet_sensors":
        cfg["arch"]["branch2"]["sensors"]["locations"] = [[1, 0, 1]]
    train(cfg)
    request = {"case": cfg["case"], "device": "cpu", "split": "test"}
    baseline = evaluate(request)
    request["case"]["query_locations"] = [
        {"name": "some_cases", "ijk": [0, 1, 0]},
        {"name": "both_cases", "ijk": [1, 1, 1]},
        {"name": "between", "ijk": [0.5, 1, 0]},
    ]
    report = evaluate(request)
    queries = report.pop("queries")
    assert report == baseline
    assert (
        report["bhp_feedback"]["accepted"] > 0 and report["by_case_well"]["case4"] == {}
    )
    assert queries["by_case"]["case2"]["reference_rows"][0] is not None
    assert queries["by_case"]["case4"]["reference_rows"][0] is None
    assert all(len(case["reports"]) == 4 for case in queries["by_case"].values())
    assert all(m["count"] == 12 for m in queries["field"].values())
