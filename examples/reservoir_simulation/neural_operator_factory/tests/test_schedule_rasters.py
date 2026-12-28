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

"""Declared completion and control rasters on variable reservoir grids."""

import numpy as np
import pytest
from nof.data.schedule_rasters import schedule_rasters
from nof.data.well_schedule import read_well_schedule


def read_deck(tmp_path, text):
    """Read a minimal METRIC deck containing the supplied schedule records."""
    deck = tmp_path / "model.DATA"
    deck.write_text("RUNSPEC\nMETRIC\nSCHEDULE\n" + text + "\nEND\n")
    return read_well_schedule(deck, tmp_path, gas=True)


def test_scheduled_completion_channels_at_report_boundaries(tmp_path):
    """Distinguish declared connection state, well status, and prescribed rate."""
    schedule = read_deck(
        tmp_path,
        """
WELSPECS
 P G 1 1 /
/
COMPDAT
 P 2* 1 1 OPEN /
 I 2 1 1 1 OPEN /
/
WCONPROD
 P OPEN ORAT 120 /
/
WCONINJE
 I WATER OPEN RATE 5 /
/
TSTEP
 1 /
COMPDAT
 P 1 1 2 2 OPEN /
/
WELOPEN
 P SHUT 1 1 1 /
/
WCONINJE
 I GAS SHUT RATE 7 /
/
TSTEP
 1 /
WCONINJE
 P GAS OPEN RATE 9 /
/
""",
    )
    grid = np.array([[1, 0, 0], [0, 0, 1], [0, 0, 0], [2, 0, 0]])
    names = ("WCID", "ORAT", "WWIR", "WGIR", "WELL_OPEN", "IS_PRODUCER", "IS_INJECTOR")
    values, support = schedule_rasters(schedule, grid, [1, 2, 3], names)
    assert tuple(values) == names
    assert all(v.dtype == np.float32 for v in values.values())
    np.testing.assert_array_equal(support[:, 1], [True, True, True, False])
    np.testing.assert_array_equal(
        values["WCID"], [[1, 0, 0], [0, -1, 1], [-1, 0, 0], [0, 0, 0]]
    )
    np.testing.assert_array_equal(values["ORAT"][1:3], [[120, 120, 0], [120, 120, 0]])
    np.testing.assert_array_equal(values["WWIR"][0], [5, 0, 0])
    np.testing.assert_array_equal(values["WGIR"][0], [0, 7, 7])
    np.testing.assert_array_equal(values["IS_INJECTOR"][2], [0, 0, 1])
    np.testing.assert_array_equal(values["IS_PRODUCER"][1], [1, 1, 0])
    np.testing.assert_array_equal(values["WELL_OPEN"][0], [1, 0, 0])
    assert not any(v[-1].any() for v in values.values())


def test_empty_wells_and_inactive_completions(tmp_path):
    """Only active grid cells can contribute to a raster."""
    grid = np.array([[0, 0, 1]])
    for text in ("", "COMPDAT\n P 1 1 1 1 OPEN /\n/\nWCONPROD\n P OPEN ORAT 10 /\n/"):
        data, support = schedule_rasters(read_deck(tmp_path, text), grid, [0], ["WCID"])
        assert not data["WCID"].any()
        assert not support.any()


def test_reject_ambiguous_or_missing_completion_topology(tmp_path):
    """A scalar completion raster must have a known unique well owner."""
    grid = np.array([[0, 0, 0]])
    with pytest.raises(ValueError, match="share"):
        schedule_rasters(
            read_deck(tmp_path, "COMPDAT\n A 1 1 1 1 OPEN /\n B 1 1 1 1 OPEN /\n/"),
            grid,
            [0],
            ["ORAT"],
        )
    with pytest.raises(ValueError, match="COMPDAT"):
        schedule_rasters(
            read_deck(tmp_path, "WCONPROD\n P OPEN ORAT 1 /\n/"), grid, [0], ["ORAT"]
        )
