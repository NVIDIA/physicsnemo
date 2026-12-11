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

"""Verify derived field channels from simulator output through persisted case data."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from nof.data.causal_inputs import field_only_input_issues
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepare_wells import prepare_well_corpus
from nof.data.prepared_case import (
    FieldChannel,
    case_from_ecl_reader,
    load_prepared_case,
    reservoir_grid_from_ecl_reader,
    write_prepared_case,
)
from sim_utils import EclReader

from .reservoir_cli_fixture import write_simulation_cases
from .test_prepare_wells import _sources
from .test_prepared_field import _compose
from .well_restart_fixture import keyword


def test_physical_centers_and_elapsed_time_round_trip(tmp_path):
    """Read a sheared grid and offset simulator clock in declared channel order."""
    raw = tmp_path / "source"
    write_simulation_cases(raw, False, shear=0.5)
    deck = raw / "case0.DATA"
    restart = deck.with_suffix(".UNRST")
    with restart.open("wb") as stream:
        for i in range(6):
            header = np.zeros(100, dtype=np.int32)
            header[64:67] = [i + 1, 1, 2020]
            stream.write(keyword("SEQNUM", [i], ">i4"))
            stream.write(keyword("INTEHEAD", header, ">i4"))
            stream.write(keyword("DOUBHEAD", [10.5 + i], ">f8"))
            stream.write(keyword("PRESSURE", [210] * 7, ">f4"))

    reader = EclReader(str(deck))
    grid = reservoir_grid_from_ecl_reader(reader)
    inputs = [
        FieldChannel("clock", "time", transform="scale", divisor=2),
        FieldChannel("x", "grid", "X", "minmax"),
        FieldChannel("y", "grid", "Y", "minmax"),
        FieldChannel("z", "grid", "Z", "minmax"),
        FieldChannel("active", "grid", "ACTNUM"),
        FieldChannel("volume", "init", "PORV", "active_max"),
    ]
    case = case_from_ecl_reader(
        reader,
        grid,
        case_id="case",
        timestep_ids=[2, 4],
        input_channels=inputs,
        target_channels=[FieldChannel("p", "restart", "PRESSURE")],
        source_fingerprint="1" * 64,
    )
    assert [c.name for c in case.input_channels] == [c.name for c in inputs]
    torch.testing.assert_close(
        case.time_values, torch.tensor([12.5, 14.5], dtype=torch.float64)
    )
    torch.testing.assert_close(case.inputs[0, :, 0], case.time_values.float() / 2)
    torch.testing.assert_close(
        case.inputs[:, 0, 1], torch.tensor([0, 2 / 3, 1 / 3, 1, 0, 2 / 3, 1 / 3])
    )
    torch.testing.assert_close(
        case.inputs[:, 0, 2], torch.tensor([0, 0, 1, 1, 0, 0, 1.0])
    )
    torch.testing.assert_close(
        case.inputs[:, 0, 3], torch.tensor([0, 0, 0, 0, 1, 1, 1.0])
    )
    assert torch.all(case.inputs[:, :, 4:] == 1)
    artifact = write_prepared_case(tmp_path, "case.pt", case, grid)
    saved = load_prepared_case(tmp_path / "case.pt", record=artifact)
    assert saved.input_channels == case.input_channels
    assert field_only_input_issues(saved) == []
    corrupted = saved.inputs.clone()
    corrupted[0, 1, 0] += 1
    assert field_only_input_issues(replace(saved, inputs=corrupted))


def test_scaled_clock_requires_physical_elapsed_time(tmp_path):
    """The first saved calendar day may already be after the simulation origin."""
    raw = tmp_path / "source"
    write_simulation_cases(raw, False)
    reader = EclReader(str(raw / "case0.DATA"))
    grid = reservoir_grid_from_ecl_reader(reader)
    with pytest.raises(ValueError, match="DOUBHEAD"):
        case_from_ecl_reader(
            reader,
            grid,
            case_id="case",
            timestep_ids=[0, 1],
            input_channels=[FieldChannel("t", "time", transform="scale", divisor=10)],
            target_channels=[FieldChannel("p", "restart", "PRESSURE")],
        )


@pytest.mark.parametrize(
    "spec",
    [
        {"source": "time", "transform": "scale", "divisor": 0},
        {"source": "time", "transform": "scale", "divisor": float("nan")},
        {"source": "time", "divisor": 3},
        {"source": "grid", "keyword": "I", "transform": "minmax"},
        {"source": "schedule", "keyword": "WWPR"},
        {"source": "init", "keyword": "PORV", "transform": "scale", "divisor": 1},
    ],
)
def test_reject_invalid_derived_specs(spec):
    """Reject ambiguous, noncausal, or undefined channel declarations."""
    with pytest.raises(ValueError):
        FieldChannel("invalid", **spec)


def test_persisted_schedule_evidence_binds_later_well_preparation(tmp_path):
    """A changed INCLUDE must invalidate the controls seen by the field operator."""
    raw, fields = tmp_path / "raw", tmp_path / "fields"
    _sources(raw, False)
    for i, connections in enumerate(
        ((" I 1 1 1 1 OPEN /",), (" I 1 2 1 1 OPEN /", " P 1 1 1 1 OPEN /"))
    ):
        path = raw / f"case{i}.inc"
        path.write_text(
            "COMPDAT\n" + "\n".join(connections) + "\n/\n" + path.read_text()
        )
    cfg = {
        "source": {"root": raw},
        "artifact": {"root": fields, "dataset_id": "example"},
        "channels": {
            "inputs": [
                {"name": "clock", "source": "time"},
                {"name": "water_injection", "source": "schedule", "keyword": "WWIR"},
            ],
            "targets": [
                {"name": "pressure", "source": "restart", "keyword": "PRESSURE"},
                {"name": "swat", "source": "restart", "keyword": "SWAT"},
            ],
        },
        "timestep_ids": [0, 1, 2, 3, 4, 5],
        "split": {"sizes": [1, 1, 1]},
    }
    manifest = prepare_reservoir_corpus(cfg).manifest
    record = next(item for item in manifest.cases if item.case_id == "case0")
    case = load_prepared_case(fields / record.artifact, record=record)
    assert case.schedule_support.sum() == 6
    torch.testing.assert_close(
        case.inputs[..., 1][case.schedule_support], torch.full((6,), 30.0)
    )
    assert case.inputs[..., 1][~case.schedule_support].count_nonzero() == 0
    report = json.loads((fields / "preparation_report.json").read_text())
    entry = next(item for item in report["cases"] if item["case_id"] == "case0")
    assert entry["schedule_fingerprint"] == case.schedule_fingerprint
    assert set(entry["schedule_files"]) == {"case0.DATA", "case0.inc"}
    changed = raw / "case0.inc"
    changed.write_text(changed.read_text().replace("RATE 30", "RATE 90"))
    with pytest.raises(ValueError, match="schedule differs"):
        prepare_well_corpus(raw, fields, tmp_path / "wells", response_source="restart")


def test_gas_injection_forcing_with_pressure_water_targets(tmp_path):
    """Field targets can omit SGAS while retaining a known gas injection schedule."""
    raw, fields = tmp_path / "raw", tmp_path / "fields"
    _sources(raw, True, empty=True)
    (raw / "case0.inc").write_text(
        "COMPDAT\n I 1 1 1 1 OPEN /\n/\nWCONINJE\n I GAS OPEN RATE 30 /\n/\n"
    )
    cfg = _compose(
        "prepare_oil_water",
        [
            f"case.simulation_root={raw}",
            f"case.corpus_root={fields}",
            "case.report_steps=[0,1]",
            "case.split_sizes=[1,1,1]",
        ],
    )
    cfg["channels"]["inputs"] = [
        {"name": "gas_injection", "source": "schedule", "keyword": "WGIR"}
    ]
    manifest = prepare_reservoir_corpus(cfg).manifest
    record = next(item for item in manifest.cases if item.case_id == "case0")
    case = load_prepared_case(fields / record.artifact, record=record)
    assert [target.keyword for target in case.target_channels] == ["PRESSURE", "SWAT"]
    rates = case.inputs[..., 0]
    torch.testing.assert_close(rates[0], torch.tensor([30.0, 30.0]))
    assert rates[1:].count_nonzero() == 0
    with pytest.raises(ValueError, match="Unsupported injection phase"):
        prepare_well_corpus(raw, fields, tmp_path / "wells", response_source="restart")
