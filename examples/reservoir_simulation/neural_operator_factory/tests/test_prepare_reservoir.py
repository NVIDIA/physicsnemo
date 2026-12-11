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

"""Exercise both preparation presets through the public Hydra entry point."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from nof.data.prepare import resolve_case_source_files
from nof.data.prepared_artifact import (
    load_normalization_artifact,
    load_prepared_manifest,
)
from nof.data.prepared_case import (
    FieldChannel,
    _restart_steps,
    case_from_ecl_reader,
    load_prepared_case,
    reservoir_grid_from_ecl_reader,
)
from sim_utils import EclReader

from .reservoir_cli_fixture import FIELD_OVERRIDES, _record, write_simulation_cases


@pytest.mark.parametrize(
    "preset,gas,layout",
    [("prepare_oil_water", False, "dense"), ("prepare", True, "points")],
)
def test_prepare_phase_fields(tmp_path, preset, gas, layout):
    """Check prepared field order, split assignment and training normalization."""
    raw, corpus = tmp_path / "raw", tmp_path / "prepared"
    write_simulation_cases(raw, gas)
    script = Path(__file__).resolve().parents[1] / "preprocessing/prepare_reservoir.py"
    subprocess.run(  # noqa: S603 - fixed local script and generated fixture paths
        [
            sys.executable,
            str(script),
            "--config-name",
            preset,
            *FIELD_OVERRIDES,
            f"case.simulation_root={raw}",
            f"case.corpus_root={corpus}",
            "case.dataset_id=example",
            "case.report_steps=[0,1,2,3,4,5]",
            "case.split_sizes=[1,1,1]",
            f"representation.requested={layout}",
            f"hydra.run.dir={tmp_path / 'hydra'}",
        ],
        cwd=tmp_path,
        check=True,
    )
    manifest = load_prepared_manifest(corpus / "manifest.json")
    fields = ("pressure", "swat", "sgas") if gas else ("pressure", "swat")
    assert manifest.target_channel_names == fields
    assert manifest.input_channel_names == ("log_permx", "time")
    assert manifest.representation == layout
    cases = [
        case for split in ("train", "val", "test") for case in manifest.splits[split]
    ]
    assert len(cases) == len(set(cases)) == 3
    normalization = load_normalization_artifact(corpus, manifest=manifest)
    assert normalization.source_case_ids == manifest.splits["train"]
    training_targets = []
    for case in manifest.cases:
        values = load_prepared_case(corpus / case.artifact, record=case)
        assert values.targets.shape == (7, 6, len(fields))
        if case.case_id in normalization.source_case_ids:
            training_targets.append(values.targets.reshape(-1, len(fields)))
    torch.testing.assert_close(
        torch.cat(training_targets).mean(dim=0),
        normalization.stats.output_mean.reshape(-1),
    )


@pytest.mark.parametrize("numbered", [False, True], ids=["unified", "numbered"])
def test_dotted_case_preserves_report_times(tmp_path, numbered):
    """Preserve report times when a realization's filename stem contains a dot."""
    raw = tmp_path / "raw"
    write_simulation_cases(raw, False)
    deck = raw / "case0.v1.DATA"
    for suffix in (".DATA", ".INIT", ".EGRID"):
        deck.with_suffix(suffix).write_bytes((raw / f"case0{suffix}").read_bytes())
    records = []
    for step, day in enumerate([1, 3, 10]):
        header = np.zeros(100, dtype=np.int32)
        header[64:67] = (day, 1, 2020)
        record = _record("SEQNUM", [step], ">i4") + _record("INTEHEAD", header, ">i4")
        record += _record("PRESSURE", np.arange(7) + step, ">f4")
        records.append(record)
    if numbered:
        restarts = [deck.with_suffix(f".X{step:04d}") for step in range(len(records))]
        for f, record in zip(restarts, records):
            f.write_bytes(record)
    else:
        restarts = [deck.with_suffix(".UNRST")]
        restarts[0].write_bytes(b"".join(records))
    # The undotted case exists alongside this one. The source inventory must
    # name exactly the same companion files as the simulator reader.
    assert resolve_case_source_files(deck) == (
        deck,
        deck.with_suffix(".INIT"),
        deck.with_suffix(".EGRID"),
        *restarts,
    )
    reader = EclReader(str(deck))
    case = case_from_ecl_reader(
        reader,
        reservoir_grid_from_ecl_reader(reader),
        case_id=deck.stem,
        timestep_ids=[0, 1, 2],
        input_channels=[FieldChannel("time", "time")],
        target_channels=[FieldChannel("pressure", "restart", "PRESSURE")],
    )
    expected = torch.tensor([0.0, 2.0, 9.0])
    torch.testing.assert_close(case.time_values, expected)
    torch.testing.assert_close(case.inputs[..., 0], expected.expand(7, -1))


@pytest.mark.parametrize(
    "times", [None, [0.0], [0.0, float("nan")], [0.0, 0.0], [0.0, "invalid"]]
)
@pytest.mark.parametrize("columns", [False, True])
def test_time_input_requires_valid_simulation_times(times, columns):
    """Reject missing or invalid physical report times when time is an input."""
    if columns:
        raw = {"PRESSURE": [1.0, 2.0]}
        if times is not None:
            raw["TIME"] = times
    else:
        raw = {i: {"PRESSURE": i} for i in range(2)}
        for i, time in enumerate(times or []):
            raw[i]["TIME"] = time
    with pytest.raises(ValueError, match="TIME"):
        _restart_steps(raw, ["PRESSURE"], [0, 1], require_time=True)


def test_report_indices_remain_available_without_time_input():
    """Select restart records by index when no physical-time channel is requested."""
    _, values = _restart_steps(
        {1: {"PRESSURE": 8}, 3: {"PRESSURE": 9}},
        ["PRESSURE"],
        [1, 3],
        require_time=False,
    )
    np.testing.assert_array_equal(values, [1, 3])
