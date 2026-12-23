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

"""Rasterize declared well controls onto active simulation grid cells."""

from __future__ import annotations

import numpy as np

from nof.data.well_schedule import completion_selector, controls_for_report

SCHEDULE_KEYWORDS = (
    "WCID",
    "ORAT",
    "WWIR",
    "WGIR",
    "WELL_OPEN",
    "IS_PRODUCER",
    "IS_INJECTOR",
)


def _completion_plan(context, logical_indices):
    """Map one-based deck intervals to zero-based active rows and dated status changes."""
    ijk = np.asarray(logical_indices)
    if (
        ijk.ndim != 2
        or ijk.shape[1] != 3
        or ijk.dtype.kind not in "iu"
        or np.any(ijk < 0)
    ):
        raise ValueError("Expected nonnegative, integer active-cell IJK triples")
    rows = {tuple(cell): n for n, cell in enumerate(ijk.tolist())}
    if len(rows) != len(ijk):
        raise ValueError("Duplicate active-cell IJK coordinates")
    heads = {}
    owners = {}
    cells = {}
    events = []
    for event in context:
        keyword = event["keyword"]
        if keyword not in {"WELSPECS", "COMPDAT", "WELOPEN"}:
            continue
        for record in event["records"]:
            if keyword == "WELSPECS":
                name = record[0]
                heads[name] = (*record[2:4], None, None)[:2]
                continue
            name, (x, y, lo, hi, opened) = completion_selector(keyword, record, heads)
            if keyword == "COMPDAT":
                owned = cells.setdefault(name, set())
                selected = []
                for k in range(lo, hi + 1):
                    row = rows.get((x - 1, y - 1, k - 1))
                    if row is None:
                        continue
                    if owners.setdefault(row, name) != name:
                        raise ValueError(
                            "Wells share an active cell in the declared completion union"
                        )
                    owned.add(row)
                    selected.append(row)
            else:
                selected = [
                    row
                    for row in cells.get(name, ())
                    if (not x or ijk[row, 0] == x - 1)
                    and (not y or ijk[row, 1] == y - 1)
                    and (not lo or lo - 1 <= ijk[row, 2] < hi)
                ]
            events.append((event["time_days"], name, selected, opened))
    return {name: tuple(sorted(owned)) for name, owned in cells.items()}, events


def declared_completion_rows(context, logical_indices):
    """Return the active-cell union for each well in the supplied completion plan."""
    return _completion_plan(context, logical_indices)[0]


def schedule_rasters(schedule, logical_indices, time_days, keywords):
    """Build requested raw channels and the structural support for their scalers.

    Times are elapsed simulator days since START. A report at a control change
    uses the interval ending there. Targets and role flags are assigned to the
    declared completion union; WELL_OPEN records the well-level scheduled status.
    WCID is +1/-1 only on currently scheduled-open injector/producer connections.
    """
    names = tuple(keywords)
    if len(names) != len(set(names)) or not set(names) <= set(SCHEDULE_KEYWORDS):
        raise ValueError("Unknown or duplicate schedule raster keywords")
    times = np.asarray(time_days, dtype=np.float64)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected finite, strictly increasing report times")
    days, states, _, context = schedule
    cells, events = _completion_plan(context, logical_indices)
    shape = (len(logical_indices), len(times))
    outputs = {key: np.zeros(shape, dtype=np.float32) for key in names}
    support = np.zeros(shape, dtype=bool)
    for owned in cells.values():
        support[list(owned), :] = True
    opened = {name: set() for name in cells}
    cursor = 0
    for t, time in enumerate(times):
        edge = controls_for_report(days, days, time)
        while cursor < len(events) and events[cursor][0] <= edge:
            _, name, selected, active = events[cursor]
            if selected:
                if active:
                    opened[name].update(selected)
                else:
                    opened[name].difference_update(selected)
            cursor += 1
        for well, control in controls_for_report(days, states, time).items():
            if well not in cells:
                raise ValueError(
                    f"Provide explicit COMPDAT locations for well {well!r}"
                )
            producer = control["kind"] == "PRD"
            injector = control["kind"] == "INJ"
            is_open = control["status"] == "OPEN"
            rate = control["inj_rate"] or 0.0
            values = {
                "ORAT": (control["orat"] or 0.0) if producer else 0.0,
                "WWIR": rate if injector and control["inj_phase"] == "WATER" else 0.0,
                "WGIR": rate if injector and control["inj_phase"] == "GAS" else 0.0,
                "WELL_OPEN": is_open,
                "IS_PRODUCER": producer,
                "IS_INJECTOR": injector,
            }
            for key in names:
                if key == "WCID":
                    if is_open:
                        outputs[key][list(opened[well]), t] = int(injector) - int(
                            producer
                        )
                else:
                    outputs[key][list(cells[well]), t] = values[key]
    return outputs, support
