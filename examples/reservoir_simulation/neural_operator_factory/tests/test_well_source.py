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

"""Behavioral checks using binary ECLIPSE well and connection records."""

import numpy as np
import pytest
from nof.data.well_source import read_well_steps

from .well_restart_fixture import keyword, well_report, write_well_restart

_GRID = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], dtype=int)


@pytest.mark.parametrize("gas", [False, True])
def test_report_local_names_geometry_controls_and_signed_responses(tmp_path, gas):
    """Align well identity and geometry afresh even when slot order/role changes."""
    p = {"name": "W1", "ijk": [[1, 0, 0]], "responses": {"wwpr": 143, "wgpr": 27}}
    inj = {
        "name": "I",
        "role": "injector",
        "inj_phase": "WATER",
        "ijk": [[0, 2, 0]],
        "responses": {"wwir": 82},
        "observed_status": "AUTO",
    }
    moved = {
        **p,
        "ijk": [[0, 0, 0], [0, 2, 0]],
        "completion_open": [False, True],
        "active_control": "BHP",
    }
    changed = {**inj, "name": "W1", "observed_status": "SHUT"}
    path = write_well_restart(
        tmp_path / "main",
        [[], [p, inj], [inj, moved], [changed]],
        gas=gas,
        report_steps=[1, 2, 4, 8],
    )
    steps = read_well_steps([path], [0, 1, 2, 3], _GRID, gas=gas)
    assert [s["report_step"] for s in steps] == [1, 2, 4, 8]
    assert steps[0]["wells"] == []
    first, second = steps[1]["wells"]
    assert first["responses"]["wwpr"] == 143
    assert ("wgpr" in first["responses"]) == gas
    assert second["responses"]["wwir"] == 82
    assert second["observed_status"] == "AUTO" and second["active_control"] == "RATE"
    later = steps[2]["wells"][1]
    assert later["name"] == "W1" and later["active_control"] == "BHP"
    assert later["datum_depth"] == 1100
    assert [c["cell"] for c in later["completions"]] == [0, 2]
    assert [c["open"] for c in later["completions"]] == [False, True]
    assert [c["cf"] for c in later["completions"]] == [4.0, 5.0]
    assert steps[3]["wells"][0]["role"] == "injector"
    assert steps[3]["wells"][0]["observed_status"] == "SHUT"


@pytest.mark.parametrize("gas", [False, True])
def test_split_reports_preserve_filename_identity(tmp_path, gas):
    """Join sparse split files by report ID whether or not they include SEQNUM."""
    a, b = tmp_path / "a.X0002", tmp_path / "a.X0011"
    a.write_bytes(well_report(2, [], gas=gas))
    b.write_bytes(
        keyword("SEQNUM", [11], ">i4")
        + well_report(11, [{"name": "P", "ijk": []}], gas=gas)
    )
    rows = read_well_steps([b, a], [2, 11], _GRID, gas=gas)
    assert [s["timestep_id"] for s in rows] == [2, 11]
    assert rows[-1]["wells"][0]["completions"] == []
    with pytest.raises(ValueError, match="missing prepared timesteps"):
        read_well_steps([a, b], [0], _GRID, gas=gas)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("units", "METRIC"),
        ("phase", "phase"),
        ("duplicate", "duplicate well"),
        ("inactive", "inactive completion"),
        ("sequence", "strictly increase"),
        ("time", "strictly increase"),
        ("truncated", "chunk footer"),
        ("refined", "refined"),
        ("role", "gas injector"),
        ("steps", "missing prepared"),
    ],
)
def test_reject_ambiguous_source_data(tmp_path, fault, reason):
    """Reject unsupported inputs before treating observations as training labels."""
    well = {"name": "A", "ijk": [[0, 0, 0]]}
    if fault == "inactive":
        well["ijk"] = [[2, 2, 2]]
    if fault == "role":
        well.update(role="injector", inj_phase="GAS")
    path = tmp_path / "A.UNRST"
    raw = keyword("SEQNUM", [3], ">i4") + well_report(
        0,
        [well, well] if fault == "duplicate" else [well],
        gas=fault == "phase",
        units=2 if fault == "units" else 1,
    )
    if fault in ("time", "sequence"):
        raw += keyword(
            "SEQNUM", [3 if fault == "sequence" else 5], ">i4"
        ) + well_report(1, [], gas=False, time_days=0)
    if fault == "refined":
        raw += keyword("LGR", [b"child"], "S8")
    path.write_bytes(raw[:-2] if fault == "truncated" else raw)
    with pytest.raises(ValueError, match=reason):
        read_well_steps(
            [path], [0, 1] if fault in ("time", "steps") else [0], _GRID, gas=False
        )


def test_missing_sentinel_is_not_a_zero_target(tmp_path):
    """Keep unknown BHP distinct from a measured zero production rate."""
    path = write_well_restart(
        tmp_path / "M",
        [[{"name": "P", "responses": {"wbhp": 1e20, "wwpr": 0}}]],
        gas=True,
    )
    targets = read_well_steps([path], [0], _GRID, gas=True)[0]["wells"][0]["responses"]
    assert targets["wbhp"] is None and targets["wwpr"] == 0


@pytest.mark.parametrize(
    "wells, key, dtype, reason",
    [
        ([], "SWEL", ">f4", "NWELLS is zero"),
        ([], "SCON", ">f4", "NWELLS is zero"),
        ([{"name": "P"}], "ICON", ">i4", "connection capacity is zero"),
        ([{"name": "P"}], "SCON", ">f4", "connection capacity is zero"),
    ],
)
def test_empty_dimensions_reject_populated_arrays(tmp_path, wells, key, dtype, reason):
    """Distinguish a valid empty restart table from inconsistent header dimensions."""
    path = tmp_path / "W.X0001"
    report = well_report(1, wells, gas=False)
    path.write_bytes(report + keyword(key, [], dtype))
    rows = read_well_steps([path], [1], _GRID, gas=False)
    assert [w["completions"] for w in rows[0]["wells"]] == [[] for _ in wells]
    path.write_bytes(report + keyword(key, [1], dtype))
    with pytest.raises(ValueError, match=reason):
        read_well_steps([path], [1], _GRID, gas=False)
