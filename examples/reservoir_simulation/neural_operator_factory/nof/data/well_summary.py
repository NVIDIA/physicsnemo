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

"""Join metric well SUMMARY targets to case-local restart reports by elapsed time."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from pathlib import Path

from nof.data.ecl_records import read_ecl_records

_TIME_TOLERANCE_DAYS = 1e-3
_SPEC = {
    "KEYWORDS": "text",
    "WGNAMES": "text",
    "NAMES": "text",
    "UNITS": "text",
    "DIMENS": "INTE",
    "INTEHEAD": "INTE",
}
_SERIES = {"MINISTEP": "INTE", "SEQHDR": "INTE", "PARAMS": "REAL"}


def _files(deck, root):
    """Use one unified series when supplied, otherwise the ordered split files."""
    base = Path(deck)
    spec = base.with_suffix(".SMSPEC")
    unified = base.with_suffix(".UNSMRY")
    series = (
        [unified]
        if unified.is_file()
        else sorted(
            p
            for p in base.parent.glob("*.S[0-9][0-9][0-9][0-9]")
            if p.stem == base.stem
        )
    )
    if not spec.is_file() or not series:
        raise FileNotFoundError(
            f"{base.name}: well responses require SMSPEC and UNSMRY or S####"
        )
    files = tuple(path.resolve(strict=True) for path in (spec, *series))
    if root is not None and any(
        not p.is_relative_to(Path(root).resolve()) for p in files
    ):
        raise ValueError("Well summary resolves outside the simulator source directory")
    return files


def _text(array):
    """Decode fixed-width ECLIPSE character values."""
    return [value.decode("ascii").strip() for value in array]


def _channels(well, gas):
    """Identify physical responses for the role at this selected report."""
    if well["role"] == "producer":
        return ("wbhp", "wopr", "wwpr", "wgpr") if gas else ("wbhp", "wopr", "wwpr")
    if well["role"] != "injector" or (not gas and well["inj_phase"] == "GAS"):
        raise ValueError(
            "Summary well role or injection phase contradicts phase profile"
        )
    return ("wbhp", {"OIL": "woir", "WATER": "wwir", "GAS": "wgir"}[well["inj_phase"]])


def _columns(path, needed):
    """Find named well columns in SMSPEC and verify units of every selected vector."""
    spec = {}
    for key, array in read_ecl_records(path, _SPEC):
        if key in spec:
            raise ValueError(f"{path.name}: duplicate {key}")
        spec[key] = array
    if "INTEHEAD" in spec and (not len(spec["INTEHEAD"]) or spec["INTEHEAD"][0] != 1):
        raise ValueError("Well SUMMARY requires METRIC units")
    names = [key for key in ("WGNAMES", "NAMES") if key in spec]
    if len(names) != 1 or not {"KEYWORDS", "UNITS", "DIMENS"} <= spec.keys():
        raise ValueError(
            "SMSPEC needs KEYWORDS, UNITS, DIMENS and one of WGNAMES or NAMES"
        )
    keywords, entities, units = (
        _text(spec[k]) for k in ("KEYWORDS", names[0], "UNITS")
    )
    width = len(keywords)
    if (
        len(entities) != width
        or len(units) != width
        or not len(spec["DIMENS"])
        or spec["DIMENS"][0] != width
    ):
        raise ValueError("Inconsistent SMSPEC column dimensions")
    time = [i for i, k in enumerate(keywords) if k == "TIME"]
    if len(time) != 1 or units[time[0]].upper() != "DAYS":
        raise ValueError("SMSPEC requires a unique TIME column in DAYS")
    observed = {name for name, key in zip(entities, keywords) if key.startswith("W")}
    absent = set(needed) - observed
    if absent:
        raise ValueError(f"SMSPEC lacks requested well entities: {sorted(absent)}")
    selected = {}
    for i, (name, key, unit) in enumerate(zip(entities, keywords, units)):
        field = key.lower()
        if name in needed and field in needed[name]:
            if (name, field) in selected:
                raise ValueError(f"Ambiguous duplicate SMSPEC vector for {name}/{key}")
            expected = "BARSA" if field == "wbhp" else "SM3/DAY"
            if unit.upper() != expected:
                raise ValueError(
                    f"Expected metric {expected} for {name}/{key}, found {unit!r}"
                )
            selected[name, field] = i
    return width, time[0], selected


def _rows(paths, width):
    """Yield PARAMS in simulator file order, validating each MINISTEP/PARAMS pair."""
    for path in paths:
        pending, count = False, 0
        for key, value in read_ecl_records(path, _SERIES):
            if key == "MINISTEP":
                if pending or value.size != 1:
                    raise ValueError(f"{path.name}: malformed MINISTEP")
                pending = True
            elif key == "SEQHDR":
                if pending:
                    raise ValueError(f"{path.name}: missing PARAMS before SEQHDR")
            else:
                if not pending or len(value) != width:
                    raise ValueError(
                        f"{path.name}: unexpected PARAMS or invalid column count"
                    )
                pending = False
                count += 1
                yield value
        if pending or not count:
            raise ValueError(f"{path.name}: incomplete summary series")


def _reference(row, index, field):
    """Keep unknown references explicit and detect invalid signed summary rates."""
    if index is None:
        return None
    value = float(row[index])
    if not math.isfinite(value) or abs(value) >= 1e19:
        return None
    if field != "wbhp" and value < 0:
        raise ValueError(f"Negative {field} SUMMARY rate magnitude")
    return value


def apply_summary_responses(deck, steps, *, gas, source_root=None):
    """Replace well labels in place after an unambiguous join to simulator SUMMARY.

    Report times use DOUBHEAD elapsed days, including fractional days. A report
    with wells must match exactly one summary row within 0.001 day. Missing
    requested channels remain null. Empty reports need no match, but their times
    count when checking for ambiguous labels. Returns source files and join counts.
    """
    needed = {}
    steps = tuple(steps)
    focus = {i: step for i, step in enumerate(steps) if step["wells"]}
    info = {
        "source": "summary",
        "matched_reports": 0,
        "time_tolerance_days": _TIME_TOLERANCE_DAYS,
        "maximum_residual_days": None,
    }
    if not focus:
        return (), info
    times = [float(step["time_days"]) for step in steps]
    if any(not math.isfinite(t) or t < 0 for t in times) or any(
        b <= a for a, b in zip(times, times[1:])
    ):
        raise ValueError("Well report times must be finite, increasing elapsed days")
    for step in focus.values():
        for well in step["wells"]:
            needed.setdefault(well["name"], set()).update(_channels(well, gas))
    files = _files(deck, source_root)
    width, time_index, columns = _columns(files[0], needed)
    matches = {}
    last = -math.inf
    for row in _rows(files[1:], width):
        day = float(row[time_index])
        if not math.isfinite(day) or day < 0 or day < last:
            raise ValueError("Nonmonotonic or invalid simulator SUMMARY time")
        last = day
        begin = bisect_left(times, day - _TIME_TOLERANCE_DAYS)
        end = bisect_right(times, day + _TIME_TOLERANCE_DAYS)
        if not any(i in focus for i in range(begin, end)):
            continue
        if end != begin + 1 or begin in matches:
            raise ValueError("Ambiguous well report to SUMMARY time join")
        values = [
            {
                field: _reference(row, columns.get((well["name"], field)), field)
                for field in _channels(well, gas)
            }
            for well in focus[begin]["wells"]
        ]
        matches[begin] = (day, values)
    if len(matches) != len(focus):
        missing = [step["report_step"] for i, step in focus.items() if i not in matches]
        raise ValueError(f"No matching SUMMARY time for well reports {missing}")
    for i, step in focus.items():
        day, values = matches[i]
        step["summary_time_days"] = day
        step["summary_time_residual_days"] = abs(times[i] - day)
        for well, observations in zip(step["wells"], values):
            well["responses"] = observations
    info["matched_reports"] = len(focus)
    info["maximum_residual_days"] = max(
        s["summary_time_residual_days"] for s in focus.values()
    )
    return files, info
