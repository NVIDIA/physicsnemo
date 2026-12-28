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

"""Enforce report time, vector identity, units and response-source selection."""

import copy

import numpy as np
import pytest
from nof.data.well_source import read_well_steps
from nof.data.well_summary import apply_summary_responses

from .well_restart_fixture import write_well_restart
from .well_summary_fixture import write_summary_tables, write_well_summary


@pytest.mark.parametrize("gas", [False, True])
def test_summary_supplies_targets_without_changing_inputs(tmp_path, gas):
    """Use independent summary truth for a variable producer/injector population."""
    base = tmp_path / "CASE"
    restart = [
        [{"name": "A", "ijk": [[0, 0, 0]], "responses": {"wbhp": 100, "wwpr": 17}}],
        [
            {
                "name": "I",
                "role": "injector",
                "inj_phase": "WATER",
                "ijk": [[0, 0, 1]],
                "responses": {"wwir": 11},
            }
        ],
    ]
    path = write_well_restart(base, restart, gas=gas, times=[1, 4])
    grid = np.array([[0, 0, 0], [0, 0, 1]], dtype=int)
    raw = read_well_steps([path], [0, 1], grid, gas=gas)
    assert raw[0]["wells"][0]["responses"]["wwpr"] == 17
    # A user can request SUMMARY as the sole label source even without XWEL.
    path.write_bytes(path.read_bytes().replace(b"XWEL    ", b"UNUSED  "))
    steps = read_well_steps([path], [0, 1], grid, gas=gas, read_responses=False)
    geometry = copy.deepcopy([s["wells"][0]["completions"] for s in steps])
    truth = copy.deepcopy(restart)
    truth[0][0]["responses"]["wwpr"] = 29
    truth[1][0]["responses"]["wwir"] = 46
    files = write_well_summary(base, truth, gas=gas, times=[1.0002, 4.0])
    consumed, metadata = apply_summary_responses(
        base, steps, gas=gas, source_root=tmp_path
    )
    assert consumed == files and metadata["matched_reports"] == 2
    assert metadata["maximum_residual_days"] == pytest.approx(0.0002, abs=1e-7)
    assert steps[0]["wells"][0]["responses"]["wwpr"] == 29
    assert steps[1]["wells"][0]["responses"]["wwir"] == 46
    assert ("wgpr" in steps[0]["wells"][0]["responses"]) == gas
    assert [s["wells"][0]["completions"] for s in steps] == geometry


def _step(name="P", time=1.0, idx=7):
    """Construct one well-bearing report with an intentionally stale label."""
    return {
        "time_days": time,
        "report_step": idx,
        "wells": [{"name": name, "role": "producer", "responses": {"wwpr": 2200}}],
    }


def test_named_missing_vectors_and_sentinels_remain_unobserved(tmp_path):
    """Skip intermediate ministeps; missing labels never fall back to restart."""
    base = tmp_path / "S"
    cols = [("P", "wbhp"), ("", "time"), ("OTHER", "wwpr"), ("P", "wopr")]
    files = write_summary_tables(
        base,
        cols,
        ["BARSA", "DAYS", "SM3/DAY", "SM3/DAY"],
        [[2, 0, 11, 0], [1e20, 1, 13, 0], [22, 2, 15, 2]],
        split=True,
    )
    steps = [_step()]
    consumed, info = apply_summary_responses(base, steps, gas=True)
    assert consumed == files and info["matched_reports"] == 1
    assert steps[0]["wells"][0]["responses"] == {
        "wbhp": None,
        "wwpr": None,
        "wgpr": None,
        "wopr": 0,
    }


@pytest.mark.parametrize(
    "fault,msg",
    [
        ("overlap", "Ambiguous"),
        ("duplicate_time", "Ambiguous"),
        ("missing_time", "matching SUMMARY"),
        ("duplicate_channel", "duplicate SMSPEC"),
        ("missing_well", "well entities"),
        ("pressure_units", "metric"),
        ("time_units", "DAYS"),
        ("rate_units", "metric"),
        ("width", "PARAMS"),
        ("negative", "rate magnitude"),
        ("unsorted", "Nonmonotonic"),
        ("no_time", "unique TIME"),
        ("no_files", "require SMSPEC"),
    ],
)
def test_refuse_unusable_summaries_before_replacing_labels(tmp_path, fault, msg):
    """Detect ambiguous matches, unit/shape errors and missing well entities."""
    base = tmp_path / "A"
    cols, units = (
        [("P", "wbhp"), ("", "time"), ("P", "wwpr")],
        ["BARSA", "DAYS", "SM3/DAY"],
    )
    days = {"duplicate_time": [1, 1.0001], "unsorted": [2, 1], "missing_time": [2]}.get(
        fault, [1]
    )
    steps = [_step()]
    if fault == "overlap":
        steps.append(_step(time=1.0005, idx=8))
    if fault == "duplicate_channel":
        cols[2], units[2] = cols[0], "BARSA"
    if fault == "missing_well":
        steps = [_step("Q")]
    if fault == "pressure_units":
        units[0] = "PSIA"
    if fault == "time_units":
        units[1] = "HOURS"
    if fault == "rate_units":
        units[2] = "STB/DAY"
    if fault == "no_time":
        cols[1] = ("", "YEARS")
    if fault != "no_files":
        rows = [[25, t, -1 if fault == "negative" else 8] for t in days]
        if fault == "width":
            rows[0].pop()
        write_summary_tables(base, cols, units, rows)
    original = copy.deepcopy(steps)
    with pytest.raises((ValueError, FileNotFoundError), match=msg):
        apply_summary_responses(base, steps, gas=False)
    assert steps == original


def test_empty_case_needs_no_summary_file(tmp_path):
    """Keep legitimate zero-well reports without inventing time matches or labels."""
    steps = [{"wells": [], "time_days": 0.0, "report_step": 4}]
    files, info = apply_summary_responses(tmp_path / "E", steps, gas=False)
    assert files == () and info["matched_reports"] == 0
    assert info["maximum_residual_days"] is None and "summary_time_days" not in steps[0]


@pytest.mark.parametrize("gas", [False, True])
def test_summary_row_cannot_label_a_different_well_population(tmp_path, gas):
    """Reject a row matching both an empty report and a newly populated report."""
    base = tmp_path / "CASE"
    steps = [
        {"report_step": 0, "time_days": 1.0, "wells": []},
        _step(time=1.0005, idx=1),
    ]
    write_summary_tables(
        base, [("", "time"), ("P", "wwpr")], ["DAYS", "SM3/DAY"], [[1.0, 0.0]]
    )
    before = copy.deepcopy(steps)
    with pytest.raises(ValueError, match="Ambiguous"):
        apply_summary_responses(base, steps, gas=gas)
    assert steps == before


@pytest.mark.parametrize("gas", [False, True])
def test_empty_reports_do_not_need_summary_matches(tmp_path, gas):
    """Score only the populated report when the SUMMARY skips an empty report."""
    base = tmp_path / "CASE"
    empty = {"report_step": 0, "time_days": 1.0, "wells": []}
    steps = [copy.deepcopy(empty), _step(time=2.0, idx=1)]
    write_summary_tables(
        base, [("", "time"), ("P", "wwpr")], ["DAYS", "SM3/DAY"], [[2.0, 7.0]]
    )
    _, info = apply_summary_responses(base, steps, gas=gas)
    assert info["matched_reports"] == 1
    assert info["maximum_residual_days"] == 0.0
    assert steps[0] == empty
    assert steps[1]["wells"][0]["responses"]["wwpr"] == 7.0
