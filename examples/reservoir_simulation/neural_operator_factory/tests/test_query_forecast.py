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
"""Verify independent trunk readouts alongside free-running reservoir forecasts."""

import pytest
import torch
from nof import forecast
from nof.experiment import _models
from nof.field import build_field_operator, open_field_dataset

from . import test_case_geometry_forecast as geometry_fixtures
from .test_feedback_preparation import _well_training_options
from .test_fno3d import _prepare
from .test_sensor_forecast import MODELS, _cfg, _options

case_geometry_corpus = geometry_fixtures.case_geometry_corpus


LOCATIONS = [
    {"name": "between", "ijk": [0.25, 0.75, 0.5]},
    {"name": "active", "ijk": [1, 0, 1]},
    {"name": "inactive", "ijk": [1, 1, 1]},
]


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("fields", [("pressure", "swat"), ("pressure", "swat", "sgas")])
def test_query_order_scores_and_causality(tmp_path, monkeypatch, kind, fields):
    """Match native calls and exact references while keeping off-cell readouts prediction-only."""
    root = _prepare(tmp_path, fields)
    cfg = _cfg(root, tmp_path / "run", kind, mode="direct_points")
    data = open_field_dataset(root, "direct_points", split="test")
    torch.manual_seed(42)
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])

    def run(locations=None, export=True):
        return forecast.run_forecast_epoch(
            model,
            data,
            device="cpu",
            query_locations=locations,
            export_queries=export and locations is not None,
        )

    baseline = run()
    case = data.case_names[0]
    forcing, truth, days = data.load_forecast_case(0)
    active_row = data.grid.logical_indices.tolist().index(LOCATIONS[1]["ijk"])
    time_channel = next(
        i for i, spec in enumerate(data.input_channel_specs) if spec.source == "time"
    )
    calls = []

    def capture(_m, inputs, kwargs, output):
        calls.append(
            (kwargs["query_coordinates"].detach().clone(), output.detach().clone())
        )

    with model.core.model.register_forward_hook(capture, with_kwargs=True):
        report = run(LOCATIONS)
    extra = report.pop("queries")
    assert report == baseline
    assert extra["locations"] == LOCATIONS and extra["fields"] == list(fields)
    rows = extra["by_case"][case]
    assert rows["reference_rows"] == [None, active_row, None]
    assert len(rows["reports"]) == len(days) - 1
    errors = []
    for lead, entry in enumerate(rows["reports"], 1):
        assert entry["time_days"] == pytest.approx(days[lead].item())
        assert entry["report_id"] == data.timestep_ids[lead]
        coords, native = calls[2 * lead - 1]
        torch.testing.assert_close(
            coords[0, :, :3], torch.tensor([q["ijk"] for q in LOCATIONS])
        )
        torch.testing.assert_close(
            coords[0, :, 3], forcing[0, lead, time_channel].expand(3)
        )
        physical = data.restore_target_units(native.reshape(3, len(fields)))
        pred = torch.tensor(entry["predictions"])
        torch.testing.assert_close(pred, physical, rtol=0, atol=0)
        ref = data.restore_target_units(truth[active_row, lead])
        errors.append((pred[1].double() - ref.double()))
    err = torch.stack(errors)
    for i, field in enumerate(fields):
        metric = extra["field"][field]
        assert metric["count"] == len(days) - 1
        assert metric["mae"] == pytest.approx(err[:, i].abs().mean().item())
        assert metric["rmse"] == pytest.approx(err[:, i].square().mean().sqrt().item())
    rev = run(LOCATIONS[::-1])["queries"]
    assert rev["locations"] == LOCATIONS[::-1]
    for fwd, back in zip(rows["reports"], rev["by_case"][case]["reports"], strict=True):
        torch.testing.assert_close(
            torch.tensor(fwd["predictions"][::-1]), torch.tensor(back["predictions"])
        )
    compact = run(LOCATIONS, False)["queries"]
    assert "by_case" not in compact and compact["field"] == extra["field"]
    only_unmatched = run([LOCATIONS[0], LOCATIONS[2]])["queries"]
    assert all(
        v == {"count": 0, "mae": None, "rmse": None}
        for v in only_unmatched["field"].values()
    )
    original = data.load_forecast_case

    def changed_truth(index):
        x, y, t = original(index)
        y = y.clone()
        y[..., 1:, :] += 50.0
        return x, y, t

    monkeypatch.setattr(data, "load_forecast_case", changed_truth)
    poisoned = run(LOCATIONS)["queries"]
    assert poisoned["by_case"] == extra["by_case"]
    assert poisoned["field"] != extra["field"]


def test_hydraulic_readouts_preserve_well_feedback(case_geometry_corpus, tmp_path):
    """Keep canonical fields and well scores while honoring each realization's active rows."""
    fields, wells, gas = case_geometry_corpus
    cfg = _well_training_options(
        fields,
        wells,
        tmp_path / "run",
        "fixed_hydraulic",
        "analytic",
        model_options=lambda: _options("mionet_sensors", "fixed_hydraulic"),
    )
    cfg["arch"]["branch1"]["sensors"]["locations"] = [[1, 1, 0], [1, 1, 1]]
    cfg["arch"]["branch1"]["inputs"] = ["forcing:*", "state:*"]
    cfg["arch"]["branch2"]["sensors"]["locations"] = [[1, 0, 1]]
    data = open_field_dataset(fields, "fixed_hydraulic", split="test")
    spec = {key: cfg[key] for key in ("arch", "mapping", "well")}
    field, head, read_case, feedback, _ = _models(
        cfg["case"], spec, data, torch.device("cpu")
    )

    def run(locations):
        return forecast.run_forecast_epoch(
            field,
            data,
            device="cpu",
            well_model=head,
            well_cases=read_case,
            feedback=feedback,
            query_locations=locations,
            export_queries=locations is not None,
        )

    baseline = run(None)
    locations = [
        {"name": "completion_cell", "ijk": [0, 1, 0]},
        {"name": "mid", "ijk": [0.5, 0.5, 0.5]},
    ]
    report = run(locations)
    queries = report.pop("queries")
    assert report == baseline and report["bhp_feedback"]["accepted"] > 0
    assert queries["prediction_source"] == "direct_trunk"
    assert queries["by_case"]["case2"]["reference_rows"] == [0, None]
    assert queries["by_case"]["case4"]["reference_rows"] == [None, None]
    assert all(v["count"] == 4 for v in queries["field"].values())
    assert all(v["count"] == 40 for v in report["field"].values())
    assert report["by_case_well"]["case4"] == {} and ("WGPR" in report["wells"]) == gas


def test_observation_locations_require_validation_and_vector_branches(tmp_path):
    """The ordinary training objective accepts no observational query requests."""
    fields = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _cfg(fields, tmp_path / "run", "deeponet_sensors")
    data = open_field_dataset(fields, "dense")
    field = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    with pytest.raises(ValueError, match="validation or test"):
        forecast.run_forecast_epoch(
            field, data, device="cpu", query_locations=LOCATIONS
        )
    with pytest.raises(ValueError, match="ordered-sensor vector"):
        forecast.run_forecast_epoch(
            torch.nn.Identity(),
            open_field_dataset(fields, "dense", split="test"),
            device="cpu",
            query_locations=LOCATIONS,
        )
