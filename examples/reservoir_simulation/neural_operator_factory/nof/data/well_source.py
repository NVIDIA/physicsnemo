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

"""Read report-local well observations and connection geometry from binary restarts."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from nof.data.ecl_records import read_ecl_records

# ECLIPSE restart VectorItems slots, in on-disk units.
_ARRAYS = {
    "SEQNUM": "INTE",
    "INTEHEAD": "INTE",
    "DOUBHEAD": "DOUB",
    "IWEL": "INTE",
    "ZWEL": "CHAR",
    "SWEL": "REAL",
    "XWEL": "DOUB",
    "ICON": "INTE",
    "SCON": "REAL",
}
_PHASE = {1: None, 2: "OIL", 3: "WATER", 4: "GAS"}
_STATUS = {-1000: "SHUT", 0: "STOP", 1: "OPEN", 3: "AUTO"}
_CONTROL = {
    -10: "UNKNOWN",
    -1: "GRUP",
    0: "UNKNOWN",
    1: "ORAT",
    2: "WRAT",
    3: "GRAT",
    4: "LRAT",
    5: "RESV",
    6: "THP",
    7: "BHP",
    9: "CRAT",
}


def _reports(path, split_id, read_responses=True):
    """Yield each report exactly once with its simulator sequence number."""
    records = None
    seqnum = split_id
    wanted = (
        _ARRAYS if read_responses else {k: v for k, v in _ARRAYS.items() if k != "XWEL"}
    )
    for key, array in read_ecl_records(path, wanted, reject={"LGR", "LGRHEADI"}):
        if key == "SEQNUM":
            if array.size != 1 or (split_id is not None and array[0] != split_id):
                raise ValueError(f"{path.name}: inconsistent SEQNUM")
            if records is not None:
                if split_id is not None:
                    raise ValueError(f"{path.name}: multiple reports in split restart")
                yield seqnum, records
            seqnum, records = int(array[0]), {}
        else:
            if records is None:
                if split_id is None:
                    raise ValueError(f"{path.name}: missing unified restart SEQNUM")
                records = {}
            if key in records:
                raise ValueError(f"{path.name}: duplicate {key} in one report")
            records[key] = array
    if records is None:
        raise ValueError(f"{path.name}: no restart reports")
    yield seqnum, records


def _value(value):
    """Return a finite physical value or None for a simulator missing sentinel."""
    value = float(value)
    return value if np.isfinite(value) and abs(value) < 1e19 else None


def _required(value, label):
    """Refuse absent geometry or time values before joining to a case."""
    value = _value(value)
    if value is None:
        raise ValueError(f"missing restart {label}")
    return value


def _matrix(records, keyword, rows, width, minimum):
    """Check declared per-row size before reshaping one restart keyword."""
    array = records.get(keyword)
    if width < minimum or array is None or array.size != rows * width:
        raise ValueError(f"{keyword} missing or inconsistent with INTEHEAD dimensions")
    return array.reshape(rows, width)


def _well_geometry(icons, scons, nconn, active_rows):
    """Join each present connection to the reference active-cell ordering."""
    rows = []
    if nconn < 0 or nconn > len(icons):
        raise ValueError("IWEL connection count exceeds its allocated slots")
    for icon, scon in zip(icons[:nconn], scons[:nconn]):
        number = int(icon[0])
        ijk = tuple(int(index) - 1 for index in icon[1:4])
        if number <= 0 or ijk not in active_rows:
            raise ValueError(f"invalid connection number or inactive completion {ijk}")
        # ConnTrans (slot 11) excludes rock-compaction response. EffConnTrans
        # (slot 0) may depend on the predicted reservoir state.
        cf = _required(scon[11], "base connection factor")
        if cf < 0:
            raise ValueError("base connection factor must be nonnegative")
        rows.append(
            {
                "number": number,
                "ijk": list(ijk),
                "cell": active_rows[ijk],
                "open": bool(icon[5] > 0),
                "direction": int(icon[13]) if len(icon) > 13 and icon[13] > 0 else None,
                "skin": _value(scon[4]),
                "cf": cf,
                "depth": _required(scon[1], "depth"),
                "diameter": _value(scon[2]),
                "kh": _value(scon[3]),
                "peaceman_denominator": _value(scon[6]),
            }
        )
    if len({row["number"] for row in rows}) != nconn or np.any(icons[nconn:, 0] != 0):
        raise ValueError("duplicate or inconsistent restart connection entries")
    return rows


def _observations(xwel, phase, gas):
    """Decode measured BHP and positive phase-rate magnitudes in metric units."""
    result = {"wbhp": _value(xwel[6])}
    if phase is None:
        values = {"wopr": xwel[0], "wwpr": xwel[1]}
        if gas:
            values["wgpr"] = xwel[2]
    else:
        key, slot = {"OIL": ("woir", 0), "WATER": ("wwir", 1), "GAS": ("wgir", 2)}[
            phase
        ]
        values = {key: -xwel[slot]}
    for key, number in values.items():
        value = _value(number)
        if value is not None and value < 0:
            raise ValueError(f"{key}: signed restart rate has the wrong direction")
        result[key] = value
    return result


def _decode(records, timestep, report, active_rows, gas, read_responses):
    """Decode well-aligned arrays for one metric, main-grid report."""
    head = records.get("INTEHEAD", ())
    if len(head) < 34 or head[2] != 1:
        raise ValueError("well preparation requires a METRIC restart INTEHEAD")
    if head[14] != (7 if gas else 3):
        raise ValueError(
            "restart phase indicator does not match the case phase configuration"
        )
    times = records.get("DOUBHEAD", ())
    if not len(times):
        raise ValueError("well preparation requires DOUBHEAD elapsed days")
    result = {
        "timestep_id": timestep,
        "report_step": report,
        "time_days": _required(times[0], "elapsed time"),
        "wells": [],
    }
    count, capacity = map(int, head[16:18])
    if count < 0 or capacity < 0:
        raise ValueError("negative well or connection dimensions")
    if not count:
        if any(
            key in records and records[key].size
            for key in ("IWEL", "ZWEL", "SWEL", "XWEL", "ICON", "SCON")
        ):
            raise ValueError("NWELLS is zero but well arrays are populated")
        return result
    ni, ns, nx, nz = map(int, head[24:28])
    ni_c, ns_c = map(int, head[32:34])
    names = _matrix(records, "ZWEL", count, nz, 1)
    integers = _matrix(records, "IWEL", count, ni, 11)
    props = _matrix(records, "SWEL", count, ns, 10)
    outputs = _matrix(records, "XWEL", count, nx, 7) if read_responses else None
    if capacity:
        icons = _matrix(records, "ICON", count * capacity, ni_c, 6).reshape(
            count, capacity, ni_c
        )
        scons = _matrix(records, "SCON", count * capacity, ns_c, 12).reshape(
            count, capacity, ns_c
        )
    elif any(key in records and records[key].size for key in ("ICON", "SCON")):
        raise ValueError("connection capacity is zero with populated ICON or SCON")
    seen = set()
    for pos, (entry, iwel, swel) in enumerate(zip(names, integers, props)):
        name = entry[0].decode("ascii").strip()
        if not name or name in seen:
            raise ValueError(f"empty or duplicate well name: {name!r}")
        seen.add(name)
        try:
            phase = _PHASE[int(iwel[6])]
            status, control = _STATUS[int(iwel[10])], _CONTROL[int(iwel[7])]
        except KeyError as exc:
            raise ValueError(
                f"{name}: unsupported restart type/status/control {exc}"
            ) from exc
        if not gas and phase == "GAS":
            raise ValueError("gas injector in oil/water configuration")
        if phase and control in ("ORAT", "WRAT", "GRAT"):
            if control != {"OIL": "ORAT", "WATER": "WRAT", "GAS": "GRAT"}[phase]:
                raise ValueError(f"{name}: injector control and injected phase differ")
            control = "RATE"
        nconn = int(iwel[4])
        if not capacity and nconn:
            raise ValueError(
                "IWEL declares connections but connection capacity is zero"
            )
        completions = (
            _well_geometry(icons[pos], scons[pos], nconn, active_rows)
            if capacity
            else []
        )
        datum = _value(swel[9])
        if datum is None and completions:
            raise ValueError(f"{name}: missing SWEL reference depth")
        result["wells"].append(
            {
                "name": name,
                "role": "producer" if phase is None else "injector",
                "inj_phase": phase,
                "observed_status": status,
                "active_control": control,
                "datum_depth": datum,
                "head_ij": (iwel[:2] - 1).tolist() if np.all(iwel[:2] > 0) else None,
                "completions": completions,
                "responses": _observations(outputs[pos], phase, gas)
                if read_responses
                else {},
            }
        )
    return result


def read_well_steps(
    restart_paths, timestep_ids, logical_indices, *, gas, read_responses=True
):
    """Read selected field reports from UNRST (positions) or X#### (file IDs).

    Each report retains its simulator sequence number and elapsed days. Locations
    and active row indices are zero-based. The reported active control, status
    and responses are observations; declared causal controls come from the deck.
    Set read_responses=False to build geometry when SUMMARY supplies the targets.
    """
    paths = [Path(p) for p in restart_paths]
    ids = list(timestep_ids)
    if not ids or any(i < 0 for i in ids) or sorted(set(ids)) != ids:
        raise ValueError("timestep IDs must be increasing, distinct and nonnegative")
    if not paths:
        raise ValueError("no restart files")
    unified = len(paths) == 1 and paths[0].suffix.upper() == ".UNRST"
    grid = np.asarray(logical_indices)
    if (
        grid.ndim != 2
        or grid.shape[1] != 3
        or grid.dtype.kind not in "iu"
        or np.any(grid < 0)
    ):
        raise ValueError("logical_indices must be nonnegative integer IJK triples")
    active_rows = {tuple(cell): row for row, cell in enumerate(grid.tolist())}
    if len(active_rows) != len(grid):
        raise ValueError("duplicate active-cell IJK coordinates")
    selected = {}
    wanted = set(ids)
    previous = -1
    for path in sorted(paths):
        split_id = None
        if not unified:
            suffix = re.fullmatch(r"\.X(\d{4})", path.suffix, re.IGNORECASE)
            if not suffix:
                raise ValueError("expected one UNRST or a sequence of X#### files")
            split_id = int(suffix[1])
            if split_id not in wanted:
                continue
        for position, (report, records) in enumerate(
            _reports(path, split_id, read_responses)
        ):
            if report <= previous:
                raise ValueError("simulator report numbers must strictly increase")
            previous = report
            timestep = position if unified else split_id
            if timestep in wanted:
                selected[timestep] = _decode(
                    records, timestep, report, active_rows, gas, read_responses
                )
    if missing := wanted - selected.keys():
        raise ValueError(f"well source missing prepared timesteps {sorted(missing)}")
    output = [selected[i] for i in ids]
    if any(b["time_days"] <= a["time_days"] for a, b in zip(output, output[1:])):
        raise ValueError("simulator well report times must strictly increase")
    return output
