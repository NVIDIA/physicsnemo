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

"""Read the prescribed controls for each simulator report from its input deck."""

from __future__ import annotations

import math
from bisect import bisect_left
from datetime import datetime
from pathlib import Path

from nof.data.deck_records import _is_keyword_line, _strip_line_comment, parse_records

ANALYTIC_CONNECTION_POLICY = "declared_ijk_v1"

# These sections describe output requests or quantities recovered from restart.
_PASSIVE = {
    "RPTRST",
    "RPTSCHED",
    "RPTSOL",
    "WRFT",
    "WRFTPLT",
    "TUNING",
    "MESSAGES",
}
# Retain model-external events, including group constraints and well test settings.
_CONTEXT = {
    "WELSPECS",
    "COMPDAT",
    "GRUPTREE",
    "WLIST",
    "GCONINJE",
    "WTEST",
    "WTRACER",
    "WPAVE",
    "VAPPARS",
    "NETBALAN",
}
_RATE_KEY = {
    "ORAT": "orat",
    "WRAT": "wrat",
    "GRAT": "grat",
    "LRAT": "lrat",
    "RESV": "resv",
    "BHP": "bhp_limit",
    "RATE": "inj_rate",
}


def _date(record):
    """Parse an ECLIPSE calendar date, including its optional time."""
    if len(record) not in (3, 4):
        raise ValueError(f"Invalid simulator date {record}")
    clock = record[3] if len(record) == 4 else "00:00:00"
    months = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
    month = record[1].upper()
    index = months.index("JUL" if month == "JLY" else month) + 1
    day = datetime(int(record[2]), index, int(record[0]))
    return datetime.combine(day, datetime.fromisoformat("2000-01-01T" + clock).time())


def _item(row, index):
    return row[index] if index < len(row) else None


def _number(value):
    if value is None:
        return None
    result = float(value.replace("D", "E").replace("d", "e"))
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid scheduled target {value!r}")
    return result


def _control(keyword, row, gas):
    """Decode declared surface targets and limits in METRIC units."""
    injector = keyword == "WCONINJE"
    history = keyword == "WCONHIST"
    name = _item(row, 0)
    if not name or "*" in name or "?" in name:
        raise ValueError(f"{keyword} needs an explicit well name")
    status = (_item(row, 2 if injector else 1) or "OPEN").upper()
    mode = (_item(row, 3 if injector else 2) or "").upper()
    if status not in {"OPEN", "STOP", "SHUT"}:
        raise ValueError(f"Unsupported scheduled status {status!r} for {name}")
    phase = (_item(row, 1) or "").upper() if injector else None
    if injector and (
        phase not in {"WATER", "OIL", "GAS"} or (phase == "GAS" and gas is False)
    ):
        raise ValueError(f"Unsupported injection phase {phase} for {name}")
    control = dict.fromkeys(_RATE_KEY.values())
    if injector:
        fields = {"inj_rate": 4, "bhp_limit": 6}
    else:
        fields = {"orat": 3, "wrat": 4, "grat": 5}
        if history and mode == "BHP":
            fields["bhp_limit"] = 9
        if not history:
            fields.update(lrat=6, resv=7, bhp_limit=8)
    control.update({k: _number(_item(row, i)) for k, i in fields.items()})
    if gas is False and (mode == "GRAT" or (control["grat"] or 0) > 0):
        raise ValueError(f"Gas control conflicts with oil/water fields for {name}")
    if history and mode == "LRAT" and None not in (control["orat"], control["wrat"]):
        control["lrat"] = control["orat"] + control["wrat"]
    supported = (
        {"RATE", "BHP"} if injector else {"ORAT", "WRAT", "GRAT", "LRAT", "RESV", "BHP"}
    )
    if mode and mode not in supported:
        raise ValueError(f"Unsupported {keyword} mode {mode!r} for {name}")
    declared = dict(
        control,
        kind="INJ" if injector else "PRD",
        status=status,
        mode=mode or "SHUT",
        inj_phase=phase,
        source=keyword,
    )
    _require_open_target(name, declared, gas)
    return name, declared


def _require_open_target(name, control, gas):
    """Check that an open well has a usable target after any status transition."""
    if control["status"] != "OPEN":
        return
    mode = control["mode"]
    if mode == "RESV" and control["source"] == "WCONHIST":
        required = ["orat", "wrat"] + (["grat"] if gas else [])
        if all(control[key] is not None for key in required):
            return
    if mode not in _RATE_KEY or control[_RATE_KEY[mode]] is None:
        raise ValueError(f"Missing declared {mode!r} target for {name}")
    if mode == "BHP" and control["bhp_limit"] <= 0:
        raise ValueError(f"Missing positive BHP target for {name}")


def _events(path, root, sources, ancestors=()):
    """Expand only schedule includes, confined to the supplied source root."""
    path = path.resolve()
    if not path.is_relative_to(root) or path in ancestors:
        raise ValueError(f"Schedule INCLUDE outside source root or cyclic: {path.name}")
    sources.add(path)
    text = path.read_text(encoding="latin-1")
    if not ancestors:
        # Field preparation already reads grid/rock inputs. Skip those sections,
        # including potentially large repeat-counted arrays in the main deck.
        lines = []
        in_schedule = keep = False
        for line in text.splitlines():
            is_key, key, _ = _is_keyword_line(_strip_line_comment(line))
            if is_key:
                in_schedule |= key == "SCHEDULE"
                keep = in_schedule or key in {
                    "METRIC",
                    "FIELD",
                    "LAB",
                    "PVT-M",
                    "START",
                }
            if keep:
                lines.append(line)
        if not in_schedule:
            raise ValueError("Expected an explicit SCHEDULE section in the source deck")
        text = "\n".join(lines)
    for key, records in parse_records(text):
        if key == "ENDINC":
            return
        if key == "INCLUDE":
            if len(records) != 1 or len(records[0]) != 1 or not records[0][0]:
                raise ValueError("Expected one literal schedule INCLUDE filename")
            relative = Path(records[0][0])
            if relative.is_absolute():
                raise ValueError("Schedule INCLUDE filenames must be relative")
            yield from _events(
                (ancestors[0] if ancestors else path).parent / relative,
                root,
                sources,
                (*ancestors, path),
            )
        else:
            yield key, records


def read_well_schedule(deck, source_root, *, gas: bool | None = None):
    """Read interval-start controls and their source files.

    Pass the well model's gas-phase flag to validate controls for its physics.
    Field-only input preparation accepts declared controls for any supported phase.
    """
    sources = set()
    days = [0.0]
    states = [{}]
    context = []
    start = None
    units = []
    for key, records in _events(Path(deck), Path(source_root).resolve(), sources):
        if key == "END":
            break
        if key in {"METRIC", "FIELD", "LAB", "PVT-M"}:
            units.append(key)
        elif key == "START":
            if len(records) != 1 or start is not None:
                raise ValueError("Expected one simulation START date")
            start = _date(records[0])
        elif key in _CONTEXT:
            context.append({"time_days": days[-1], "keyword": key, "records": records})
        elif key == "SCHEDULE" or key in _PASSIVE:
            continue
        elif key in {"DATES", "TSTEP"}:
            if key == "DATES" and start is None:
                raise ValueError("Absolute schedule DATES require a START date")
            times = (
                [(_date(row) - start).total_seconds() / 86400 for row in records]
                if key == "DATES"
                else [_number(v) for row in records for v in row]
            )
            for value in times:
                if value is None:
                    raise ValueError("Missing timestep duration")
                day = value if key == "DATES" else days[-1] + value
                if day <= days[-1]:
                    raise ValueError("Schedule time must advance strictly")
                days.append(day)
                states.append(states[-1].copy())
        elif key in {"WCONPROD", "WCONHIST", "WCONINJE"}:
            for row in records:
                name, ctrl = _control(key, row, gas)
                states[-1][name] = ctrl
        elif key == "WELOPEN":
            for row in records:
                name = _item(row, 0)
                status = (_item(row, 1) or "OPEN").upper()
                if status not in {"OPEN", "SHUT", "STOP"} or name not in states[-1]:
                    raise ValueError(f"Unsupported WELOPEN declaration for {name!r}")
                # Explicit zero selects all matching connections. Only defaulted
                # selectors change the declared status of the whole well.
                selectors = [int(value) for value in row[2:] if value is not None]
                if selectors:
                    context.append(
                        {"time_days": days[-1], "keyword": key, "records": [row]}
                    )
                    continue
                ctrl = dict(states[-1][name], status=status)
                _require_open_target(name, ctrl, gas)
                states[-1][name] = ctrl
        else:
            raise ValueError(f"Unsupported well schedule keyword {key!r}")
    if units != ["METRIC"]:
        raise ValueError("Well preparation requires an explicit METRIC deck")
    return days, states, sources, context


def controls_for_report(days, states, time_days):
    """Use the interval ending at an exact report edge (the producing interval)."""
    if not math.isfinite(time_days) or time_days < 0:
        raise ValueError("Invalid elapsed simulator time")
    edge = bisect_left(days, time_days)
    if edge and time_days - days[edge - 1] <= 8 * math.ulp(time_days):
        edge -= 1
    return states[max(0, edge - 1)]


def apply_completion_schedule(steps, context):
    """Bind explicit connection states to structural IJK cells for analytic feedback.

    Deck coordinates are one-based. The same interval rule as well controls
    keeps changes on a report edge out of the interval that just ended.
    """
    events = [e for e in context if e["keyword"] in {"WELSPECS", "COMPDAT", "WELOPEN"}]
    if not events or not steps:
        return
    days = sorted({0.0, *(e["time_days"] for e in events)})
    rules = {}
    heads = {}
    cursor = 0
    for step in steps:
        edge = controls_for_report(days, days, step["time_days"])
        while cursor < len(events) and events[cursor]["time_days"] <= edge:
            event = events[cursor]
            for row in event["records"]:
                if event["keyword"] == "WELSPECS":
                    heads[_item(row, 0)] = (_item(row, 2), _item(row, 3))
                else:
                    _connection_rule(rules, event["keyword"], row, heads)
            cursor += 1
        for well in step["wells"]:
            changes = rules.get(well["name"], ())
            if not changes:
                continue
            for conn in well["completions"]:
                i, j, k = (v + 1 for v in conn["ijk"])
                for x, y, lo, hi, opened in reversed(changes):
                    if (
                        (not x or i == x)
                        and (not y or j == y)
                        and (not lo or lo <= k <= hi)
                    ):
                        conn["declared_open"] = opened
                        break


def _connection_rule(rules, keyword, row, heads):
    """Record an explicit COMPDAT interval or selective WELOPEN grid selector."""
    name = _item(row, 0)
    compdat = keyword == "COMPDAT"
    status = (_item(row, 5 if compdat else 1) or "OPEN").upper()
    # A connection is structurally open until an applicable declaration changes
    # it. Open-only decks need neither selectors nor extra per-report storage.
    wildcard = not name or "*" in name or "?" in name
    if status == "OPEN" and (not rules if wildcard else name not in rules):
        return
    _, selector = completion_selector(keyword, row, heads)
    rules.setdefault(name, []).append(selector)


def completion_selector(keyword, row, heads):
    """Resolve one declared IJK interval; zeros in WELOPEN select all matches."""
    name = _item(row, 0)
    compdat = keyword == "COMPDAT"
    status = (_item(row, 5 if compdat else 1) or "OPEN").upper()
    if not name or "*" in name or "?" in name or status not in {"OPEN", "SHUT", "STOP"}:
        raise ValueError(
            f"Unsupported analytic {keyword} completion name or status: {row}"
        )
    selected = tuple(
        int(_item(row, n) or 0) for n in (range(1, 5) if compdat else range(2, 7))
    )
    if compdat:
        x, y, lo, hi = selected
        head_i, head_j = heads.get(name, (None, None))
        x = x or int(head_i or 0)
        y = y or int(head_j or 0)
        if min(x, y, lo) <= 0 or hi < lo:
            raise ValueError(
                f"Specify explicit analytic COMPDAT completion I/J/K range: {row}"
            )
    else:
        x, y, lo, first, last = selected
        hi = lo
        if min(selected) < 0 or first or last:
            raise ValueError(
                f"Use IJK for analytic WELOPEN completion selectors: {row}"
            )
    return name, (x, y, lo, hi, status == "OPEN")
