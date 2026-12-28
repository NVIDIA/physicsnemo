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

"""Prepare declared arrays and exercise the normal field forecast workflow."""

import json

import numpy as np
import pytest
import torch
from nof.data.causal_inputs import field_only_input_issues
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepared_artifact import load_prepared_manifest
from nof.data.prepared_case import load_prepared_case
from nof.experiment import evaluate, train
from nof.field import open_field_dataset

from .reservoir_cli_fixture import write_simulation_cases
from .test_fno3d import _config
from .test_prepared_field import _compose

_SHAPE = (2, 3, 4)
_STEPS = [0, 2, 4, 7, 11]
_DAYS = np.array([0, 1, 4, 6, 10], dtype=np.float32)


def _values(index, gas):
    """Make the test realization an outlier in both static inputs and pressure."""
    cells = np.arange(24, dtype=np.float32).reshape(_SHAPE)
    perm = cells + (1, 10, 1000)[index]
    state = cells[..., None] + _DAYS
    targets = [state + (100, 110, 500)[index], 0.2 + state / 100]
    if gas:
        targets.append(0.1 + state / 200)
    return perm[..., None], np.stack(targets, axis=-1)


def _arrays(root, *, gas=False, masked=False, unit="days"):
    raw = root / "raw"
    raw.mkdir()
    names = ["PRESSURE", "SWAT"] + (["SGAS"] if gas else [])
    meta = {
        "input_axes": "CKJI" if masked else "IJKC",
        "target_axes": "CKTIJ" if masked else "IJKTC",
        "inputs": [{"keyword": "PERMX", "unit": "mD"}],
        "targets": [
            {"keyword": name, "unit": "bar" if name == "PRESSURE" else "1"}
            for name in reversed(names)
        ],
        "timestep_ids": _STEPS.copy(),
        "time_unit": unit,
        "cases": [],
    }
    mask = np.ones(_SHAPE, dtype=bool)
    if masked:
        mask[0, 1, 2] = mask[1, 2, 0] = False
        np.save(raw / "mask.npy", mask)
        xyz = np.moveaxis(np.indices(_SHAPE), 0, -1) * [10, 20, 30]
        np.save(raw / "xyz.npy", xyz)
        meta["coordinate_unit"] = "m"
    factor = {"days": 1, "hours": 24, "seconds": 86400}[unit]
    for i in range(3):
        x, y = _values(i, gas)
        case = {"id": f"case{i}", "times": (_DAYS * factor).tolist()}
        # Store the target columns in the opposite order to the model.
        y = y[..., ::-1].copy()
        if masked:
            case.update(mask="mask.npy", centers="xyz.npy")
            case.update(inputs=f"x{i}.pt", targets=f"y{i}.pt")
            torch.save(torch.from_numpy(x).permute(3, 2, 1, 0), raw / case["inputs"])
            torch.save(
                torch.from_numpy(y).permute(4, 2, 3, 0, 1), raw / case["targets"]
            )
        else:
            case.update(inputs=f"x{i}.npy", targets=f"y{i}.npy")
            np.save(raw / case["inputs"], x)
            np.save(raw / case["targets"], y)
        meta["cases"].append(case)
    cfg = _compose("prepare" if gas else "prepare_oil_water", [])
    cfg["source"].update(root=str(raw), array_manifest="arrays.json")
    cfg["artifact"]["root"] = str(root / "fields")
    cfg["normalization"]["input_population"] = "active_cells"
    cfg["split"]["sizes"] = [1, 1, 1]
    cfg["timestep_ids"] = _STEPS.copy()
    clock = {"name": "time", "source": "time"}
    if masked:
        clock.update(transform="scale", divisor=10)
    cfg["channels"]["inputs"] = [
        {"name": "permx", "source": "init", "keyword": "PERMX"},
        clock,
        {"name": "index", "source": "report", "keyword": "INDEX"},
        {"name": "fraction", "source": "report", "keyword": "FRACTION"},
        {"name": "next_dt", "source": "report", "keyword": "NEXT_DT"},
    ]
    return cfg, meta, mask


def _prepare(root, cfg, meta):
    (root / "raw/arrays.json").write_text(json.dumps(meta), encoding="utf8")
    prepare_reservoir_corpus(cfg)
    return root / "fields"


@pytest.mark.parametrize("gas", [False, True])
@pytest.mark.parametrize("masked,unit", [(False, "days"), (True, "hours")])
def test_array_forecast(tmp_path, gas, masked, unit):
    """Check active ordering, clocks, training moments and held-out predictions."""
    cfg, meta, mask = _arrays(tmp_path, gas=gas, masked=masked, unit=unit)
    root = _prepare(tmp_path, cfg, meta)
    manifest = load_prepared_manifest(root / "manifest.json")
    names = ("pressure", "swat", "sgas") if gas else ("pressure", "swat")
    assert manifest.target_channel_names == names
    assert tuple(manifest.splits["train"]) == ("case1",)
    assert tuple(manifest.splits["test"]) == ("case2",)
    rows = np.nonzero(mask.T)[::-1]  # I varies fastest in the active-cell corpus.
    dataset = open_field_dataset(root, "dense", split="test")
    np.testing.assert_array_equal(dataset.grid.logical_indices, np.stack(rows, axis=1))
    if masked:
        np.testing.assert_allclose(
            dataset.grid.cell_centers, np.stack(rows, axis=1) * [10, 20, 30]
        )
    for record in manifest.cases:
        case = load_prepared_case(root / record.artifact, record=record)
        x, y = _values(int(record.case_id[-1]), gas)
        assert list(case.timestep_ids) == _STEPS
        np.testing.assert_array_equal(case.time_values, _DAYS)
        np.testing.assert_array_equal(case.targets, y[rows])
        expected = np.column_stack(
            (
                _DAYS / (10 if masked else 1),
                np.arange(5),
                np.linspace(0, 1, 5),
                [1, 3, 2, 4, 0],
            )
        )
        np.testing.assert_allclose(case.inputs[..., 0], x[rows].repeat(5, axis=1))
        np.testing.assert_allclose(
            case.inputs[..., 1:], np.broadcast_to(expected, (mask.sum(), 5, 4))
        )
        if record.case_id == "case1":
            for values, mean, std in (
                (case.inputs, dataset.input_mean, dataset.input_std),
                (case.targets, dataset.output_mean, dataset.output_std),
            ):
                fit = values.flatten(0, 1).double()
                torch.testing.assert_close(mean.flatten(), fit.mean(0).float())
                torch.testing.assert_close(std.flatten(), fit.std(0).float())

    run = tmp_path / "run"
    assert train(_config(root, run, "dense"))["best_epoch"] == 1
    options = [f"case.corpus_root={root}", f"case.run_root={run}", "device=cpu"]
    report = evaluate(_compose("evaluate", options))
    assert report["case_ids"] == ["case2"]
    assert report["forecast_report_ids"] == _STEPS[1:]
    assert tuple(report["field"]) == names
    for scores in report["field"].values():
        assert scores["count"] == mask.sum() * 4
        assert np.isfinite(scores["rmse"])


def test_seconds_without_optional_report_features(tmp_path):
    """Use elapsed days even when no ordinal or interval channel is requested."""
    cfg, meta, _ = _arrays(tmp_path, unit="seconds")
    del cfg["channels"]["inputs"][2:]
    root = _prepare(tmp_path, cfg, meta)
    record = load_prepared_manifest(root / "manifest.json").cases[0]
    case = load_prepared_case(root / record.artifact, record=record)
    np.testing.assert_array_equal(case.inputs[0, :, 1], _DAYS)


@pytest.mark.parametrize(
    "problem,match",
    [
        ("axes", "axes"),
        ("shape", "grid"),
        ("units", "unit"),
        ("clock", "(?i)time.*increase"),
        ("precision", "field precision"),
        ("steps", "timestep"),
        ("duplicate", "Duplicate"),
        ("alias", "Duplicate"),
        ("hardlink", "Duplicate"),
        ("misplaced_mask", "top-level"),
        ("outside", "inside"),
        ("dictionary", "single dense tensor"),
        ("schedule", "static inputs"),
        ("hydraulic", "metadata"),
    ],
)
def test_invalid_array_contract(tmp_path, problem, match):
    """Reject ambiguous or unsupported sources before publishing a corpus."""
    cfg, meta, _ = _arrays(tmp_path)
    first, other = meta["cases"][:2]
    if problem == "axes":
        meta["input_axes"] = "IIKC"
    elif problem == "shape":
        np.save(tmp_path / "raw/y0.npy", np.zeros((2, 3, 5, 5, 2)))
    elif problem == "units":
        del meta["targets"][0]["unit"]
    elif problem == "clock":
        first["times"][2] = first["times"][1]
    elif problem == "precision":
        first["times"] = [100000000 + i for i in range(5)]
    elif problem == "steps":
        meta["timestep_ids"][-1] += 1
    elif problem == "duplicate":
        other["id"] = first["id"]
    elif problem == "alias":
        other["targets"] = "./y0.npy"
    elif problem == "hardlink":
        alias = tmp_path / "raw/alias.npy"
        alias.hardlink_to(tmp_path / "raw/y0.npy")
        other["targets"] = alias.name
    elif problem == "misplaced_mask":
        meta["mask"] = "mask.npy"
    elif problem == "outside":
        np.save(tmp_path / "outside.npy", _values(0, False)[0])
        first["inputs"] = "../outside.npy"
    elif problem == "dictionary":
        torch.save({"data": torch.ones(1)}, tmp_path / "raw/object.pt")
        first["inputs"] = "object.pt"
    elif problem == "schedule":
        cfg["channels"]["inputs"].append(
            {"name": "oil", "source": "schedule", "keyword": "ORAT"}
        )
    else:
        first["transmissibility"] = "tran.npy"
    with pytest.raises(ValueError, match=match):
        _prepare(tmp_path, cfg, meta)
    assert not (tmp_path / "fields").exists()


def test_short_report_intervals(tmp_path):
    """Preserve one minute after several thousand days of elapsed time."""
    cfg, meta, _ = _arrays(tmp_path, unit="seconds")
    for item in meta["cases"]:
        item["times"] = [4096 * 86400 + step * 60 for step in range(5)]
    root = _prepare(tmp_path, cfg, meta)
    record = load_prepared_manifest(root / "manifest.json").cases[0]
    case = load_prepared_case(root / record.artifact, record=record)
    np.testing.assert_allclose(case.inputs[0, :, -1], [1 / 1440] * 4 + [0])


def test_case_local_array_support(tmp_path):
    """Select active support for each realization before statistics and mapping."""
    cfg, meta, mask = _arrays(tmp_path)
    mask[0, 0, 0] = False
    np.save(tmp_path / "raw/active.npy", mask)
    meta["cases"][0]["mask"] = "active.npy"
    cfg["representation"]["geometry_policy"] = "per_realization"
    root = _prepare(tmp_path, cfg, meta)
    records = load_prepared_manifest(root / "manifest.json").cases
    assert [
        load_prepared_case(root / r.artifact, record=r).inputs.shape[0] for r in records
    ] == [23, 24, 24]


def test_simulator_report_features(tmp_path):
    """Match intervals on selected simulator reports and detect changed clocks."""
    raw, root = tmp_path / "raw", tmp_path / "corpus"
    write_simulation_cases(raw, gas=False)
    cfg = _compose("prepare_oil_water", [])
    cfg["source"]["root"] = str(raw)
    cfg["artifact"]["root"] = str(root)
    cfg["timestep_ids"] = [0, 2, 5]
    cfg["split"]["sizes"] = [1, 1, 1]
    cfg["channels"]["inputs"] = [
        dict(name="time", source="time"),
        dict(name="next", source="report", keyword="NEXT_DT"),
    ]
    prepare_reservoir_corpus(cfg)
    record = load_prepared_manifest(root / "manifest.json").cases[0]
    case = load_prepared_case(root / record.artifact, record=record)
    torch.testing.assert_close(case.inputs[0, :-1, 1], case.time_values.diff().float())
    assert case.inputs[0, -1, 1] == 0
    assert not field_only_input_issues(case)
    case.inputs[0, 1, 1] += 1
    assert field_only_input_issues(case)
