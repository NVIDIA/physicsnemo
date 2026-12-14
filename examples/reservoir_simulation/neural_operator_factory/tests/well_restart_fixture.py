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

"""Manufacture binary restart well reports and enrich the field CLI fixture."""

import struct
from pathlib import Path

import numpy as np


def keyword(name, values, dtype):
    """Emit an unformatted keyword with deliberately split Fortran data records."""
    array = np.asarray(values, dtype=dtype).ravel()
    kind = {">i4": b"INTE", ">f4": b"REAL", ">f8": b"DOUB", "S8": b"CHAR"}[dtype]
    data = struct.pack(">i8si4si", 16, name.encode().ljust(8), len(array), kind, 16)
    chunk_width = 1000 if name == "INTEHEAD" else 11
    for begin in range(0, len(array), chunk_width):
        chunk = array[begin : begin + chunk_width].tobytes()
        data += struct.pack(">i", len(chunk)) + chunk + struct.pack(">i", len(chunk))
    return data


def well_report(step, wells, *, gas, time_days=None, head=None, units=1):
    """Encode a report using documented restart well, connection and response slots."""
    head = np.zeros(100, dtype=">i4") if head is None else head.copy()
    count = len(wells)
    capacity = max((len(well.get("ijk", [])) for well in wells), default=0)
    head[2], head[14], head[16], head[17] = units, 7 if gas else 3, count, capacity
    head[24:28], head[32:34] = [11, 10, 7, 2], [14, 12]
    body = keyword("INTEHEAD", head, ">i4") + keyword(
        "DOUBHEAD", [step if time_days is None else time_days], ">f8"
    )
    if not wells:
        return body
    names = []
    ints, props, observations = (
        np.zeros((count, 11), int),
        np.zeros((count, 10)),
        np.zeros((count, 7)),
    )
    icons = np.zeros((count, capacity, 14), int)
    scons = np.zeros((count, capacity, 12))
    for pos, well in enumerate(wells):
        names.extend([well["name"].encode().ljust(8), b"FIELD   "])
        ijk = well.get("ijk", [])
        phase = (
            well.get("inj_phase")
            if well.get("role", "producer") == "injector"
            else None
        )
        if well.get("role") == "injector" and not phase:
            raise ValueError("the fixture requires an explicit injected phase")
        ints[pos, 4], ints[pos, 6] = (
            len(ijk),
            {None: 1, "OIL": 2, "WATER": 3, "GAS": 4}[phase],
        )
        status = well.get("observed_status", "OPEN")
        ints[pos, 10] = {"OPEN": 1, "AUTO": 3, "SHUT": -1000, "STOP": 0}[status]
        control = well.get("active_control", "ORAT" if phase is None else "RATE")
        if control == "RATE":
            control = {"OIL": "ORAT", "WATER": "WRAT", "GAS": "GRAT"}[phase]
        ints[pos, 7] = {
            "ORAT": 1,
            "WRAT": 2,
            "GRAT": 3,
            "LRAT": 4,
            "RESV": 5,
            "THP": 6,
            "BHP": 7,
            "GRUP": -1,
            "UNKNOWN": -10,
        }[control]
        props[pos, 9] = well.get("datum_depth", 1100)
        obs = well.get("responses", {})
        observations[pos, 6] = obs.get("wbhp", 200 + pos + step)
        for column, (prd, inj) in enumerate(
            (("wopr", "woir"), ("wwpr", "wwir"), ("wgpr", "wgir"))
        ):
            observations[pos, column] = (
                obs.get(prd, step + pos + column + 1)
                if phase is None
                else -obs.get(inj, column + step + 1)
            )
        for c, cell in enumerate(ijk):
            icons[pos, c, 0] = c + 1
            icons[pos, c, 1:4] = np.asarray(cell) + 1
            icons[pos, c, 5] = int(well.get("completion_open", [True] * len(ijk))[c])
            scons[pos, c, :4] = [1000 + step, 1110 + c, 0.3, 10]
            scons[pos, c, 6] = 2.5
            scons[pos, c, 11] = 4 + c
    for name, array, dtype in (
        ("ZWEL", names, "S8"),
        ("IWEL", ints, ">i4"),
        ("SWEL", props, ">f4"),
        ("XWEL", observations, ">f8"),
    ):
        body += keyword(name, array, dtype)
    if capacity:
        body += keyword("ICON", icons, ">i4") + keyword("SCON", scons, ">f4")
    return body


def write_well_restart(case, steps, *, gas, times=None, report_steps=None):
    """Add well tables to a case from write_simulation_cases, preserving the field data."""
    path = Path(case).with_suffix(".UNRST")
    reports = []
    if path.exists():
        data = path.read_bytes()
        offset = 0
        while offset < len(data):
            size, key, size_values, _, end = struct.unpack_from(
                ">i8si4si", data, offset
            )
            if size != 16 or end != 16:
                raise ValueError("invalid manufactured field keyword")
            key = key.strip()
            chunk = struct.unpack_from(">i", data, offset + 24)[0]
            block = data[offset : offset + 32 + chunk]
            if len(block) != 32 + chunk or chunk != size_values * 4:
                raise ValueError("invalid manufactured field chunk")
            if key == b"SEQNUM":
                reports.append([None, b""])
            elif key == b"INTEHEAD":
                reports[-1][0] = np.frombuffer(block[28:-4], dtype=">i4")
            else:
                reports[-1][1] += block
            offset += len(block)
    else:
        reports = [(None, b"") for _ in steps]
    if len(reports) != len(steps):
        raise ValueError("expected one well description per field timestep")
    with path.open("wb") as stream:
        for i, (wells, (head, fields)) in enumerate(zip(steps, reports)):
            report = i if report_steps is None else report_steps[i]
            stream.write(keyword("SEQNUM", [report], ">i4"))
            stream.write(
                well_report(
                    i,
                    wells,
                    gas=gas,
                    time_days=i if times is None else times[i],
                    head=head,
                )
            )
            stream.write(fields)
    return path
