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

"""Manufacture binary SMSPEC/UNSMRY with independently named and timed vectors."""

from pathlib import Path

from .well_restart_fixture import keyword


def write_well_summary(case, steps, *, gas, times=None):
    """Write all named phase responses, leaving an empty realization without sidecars."""
    case = Path(case)
    pairs = set()
    for wells in steps:
        for well in wells:
            fields = ["wbhp"]
            if well.get("role", "producer") == "producer":
                fields.extend(["wopr", "wwpr"] + (["wgpr"] if gas else []))
            else:
                fields.append(
                    {"WATER": "wwir", "OIL": "woir", "GAS": "wgir"}[well["inj_phase"]]
                )
            pairs.update((well["name"], field) for field in fields)
    if not pairs:
        return ()
    # Deliberately put TIME after the first response and do not order by restart row.
    columns = sorted(pairs, reverse=True)
    columns.insert(1, ("", "time"))
    units = [
        "DAYS" if f == "time" else "BARSA" if f == "wbhp" else "SM3/DAY"
        for _, f in columns
    ]
    rows = []
    for i, wells in enumerate(steps):
        by_name = {w["name"]: w for w in wells}
        row = []
        for j, (name, field) in enumerate(columns):
            if field == "time":
                val = i if times is None else times[i]
            else:
                well = by_name.get(name)
                val = (
                    0
                    if well is None
                    else well.get("responses", {}).get(field, 500 + i + j)
                )
            row.append(val)
        rows.append(row)
    return write_summary_tables(case, columns, units, rows)


def write_summary_tables(case, columns, units, rows, *, split=False):
    """Serialize physical vectors, including intermediate simulator ministeps."""
    spec = case.with_suffix(".SMSPEC")
    spec.write_bytes(
        keyword("INTEHEAD", [1, 100], ">i4")
        + keyword("DIMENS", [len(columns), 3, 3, 2, 0, -1], ">i4")
        + keyword("KEYWORDS", [k.upper().encode().ljust(8) for _, k in columns], "S8")
        + keyword(
            "WGNAMES", [(n or ":+:+:+:+").encode().ljust(8) for n, _ in columns], "S8"
        )
        + keyword("UNITS", [u.encode().ljust(8) for u in units], "S8")
    )
    paths = [spec]
    series = []
    for i, row in enumerate(rows):
        series.append(keyword("MINISTEP", [i], ">i4") + keyword("PARAMS", row, ">f4"))
    groups = [[item] for item in series] if split else [series]
    for i, group in enumerate(groups):
        path = case.with_suffix(f".S{i + 1:04d}" if split else ".UNSMRY")
        path.write_bytes(keyword("SEQHDR", [0], ">i4") + b"".join(group))
        paths.append(path)
    return tuple(paths)
