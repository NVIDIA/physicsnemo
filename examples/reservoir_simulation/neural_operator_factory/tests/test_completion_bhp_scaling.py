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


"""Verify the two BHP normalization populations on declared completion support."""

from types import SimpleNamespace

import pytest
import torch
from nof.data.analytic_inputs import GaugeStatistics
from wells.pressure_feedback import AnalyticFeedback


def _well(name, role, cells, pressure):
    return {
        "name": name,
        "role": role,
        "control": {"kind": {"producer": "PRD", "injector": "INJ"}[role]},
        "completions": [{"cell": row} for row in cells],
        "responses": {"wbhp": pressure},
    }


def test_completion_raster_statistics_include_zero_and_future_declared_slots():
    """Physical zeros, absent wells and later workovers count on declared support."""
    support = {"A": (0, 2), "B": (1,)}
    steps = [
        {"wells": [_well("A", "producer", [0], 60.0)]},
        {
            "wells": [
                _well("A", "injector", [0, 2], None),
                _well("B", "injector", [1], 20.0),
            ]
        },
    ]
    stats = GaugeStatistics("completion_raster")
    stats.update(steps, support)
    got = stats.finish()
    for channel, values in (
        ("WBHP_PRD", [60, 60, 0, 0, 0, 0]),
        ("WBHP_INJ", [0, 0, 0, 0, 0, 20]),
    ):
        x = torch.tensor(values, dtype=torch.float64)
        assert got[channel] == {
            "count": 6,
            "mean": float(x.mean().float()),
            "std": float(x.std().float()),
        }


@pytest.mark.parametrize("layout", ["points", "dense"])
def test_completion_raster_seed_both_channels_only_at_origin(layout):
    """Only the origin standardizes physical zeros for the other role at each slot."""
    schema = {
        "WBHP_PRD": {"count": 6, "mean": 10.0, "std": 5.0},
        "WBHP_INJ": {"count": 6, "mean": 4.0, "std": 2.0},
    }
    support = {"A": [0, 2], "B": [1]}

    class Solver:
        """Return a fixed pressure to distinguish the analytic update from its seed."""

        def bind_case(self, data, active, device):
            """Verify this manufactured well needs no static solver inputs."""
            assert data == {}
            return data

        def __call__(self, step, fields, static):
            return torch.tensor([40.0]), torch.tensor([True])

    seed = {
        "timestep_id": 1,
        "time_days": 1.0,
        "wells": [_well("A", "producer", [0], 60.0)],
    }
    grid = SimpleNamespace(
        num_active=4, logical_indices=torch.tensor([[i, 0, 0] for i in range(4)])
    )
    ds = SimpleNamespace(grid=grid, layout=layout)
    engine = AnalyticFeedback(
        Solver(),
        schema,
        lambda _: {"completion_rows": support},
        scaling_policy="completion_raster",
    )
    bound = engine.bind(ds, "r", seed, torch.device("cpu"))
    shape = (4, 1, 2) if layout == "points" else (4, 1, 1, 1, 2)
    x = torch.zeros(shape)
    actual = bound.augment(x, seed)[..., -2:].reshape(4, 2)
    assert torch.equal(
        actual, torch.tensor([[10.0, -2.0], [-2.0, -2.0], [10.0, -2.0], [0.0, 0.0]])
    )
    report = {
        "timestep_id": 2,
        "time_days": 2.0,
        "wells": [_well("A", "producer", [0], 9999.0)],
    }
    report["wells"][0].update(inj_phase=None, datum_depth=0)
    report["wells"][0]["completions"][0].update(cf=1.0, depth=0.0)
    bound.advance(report, {"pressure": torch.ones(4)})
    actual = bound.augment(x, report)[..., -2:].reshape(4, 2)
    assert torch.equal(
        actual, torch.tensor([[6.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    )


def test_completion_raster_well_artifact(tmp_path):
    """Prepare a real binary well corpus and reject incompatible scaling on load."""
    import json

    from nof.data.analytic_inputs import load_feedback_inputs
    from nof.data.prepare_wells import prepare_well_corpus
    from nof.data.prepared_artifact import load_prepared_manifest

    from .analytic_fixture import fluid_spec
    from .test_prepare_wells import _fields, _sources

    raw, fields, wells = (tmp_path / folder for folder in ("raw", "fields", "wells"))
    _sources(raw, False, empty_cases=(0, 2), feedback_inputs=True)
    schedule = raw / "case1.inc"
    schedule.write_text(
        "COMPDAT\n 'I' 1 2 1 1 OPEN /\n 'P' 1 1 1 1 OPEN /\n 'P' 2 1 1 1 OPEN /\n/\n"
        + schedule.read_text()
    )
    _fields(raw, fields, False, "[1,2,3,4,5]")
    material = tmp_path / "fluid.json"
    material.write_text(json.dumps(fluid_spec("oil_water_v1")))
    prepare_well_corpus(
        raw,
        fields,
        wells,
        feedback_fluid=material,
        feedback_scaling="completion_raster",
    )
    manifest = load_prepared_manifest(fields / "manifest.json")
    with pytest.raises(ValueError, match="scaling policy"):
        load_feedback_inputs(wells, manifest)
    _, stats, read = load_feedback_inputs(
        wells, manifest, scaling_policy="completion_raster"
    )
    assert set(read("case1")["completion_rows"]) == {"I", "P"}
    assert read("case2")["completion_rows"] == {}
    assert all(item["count"] == 15 for item in stats.values())
