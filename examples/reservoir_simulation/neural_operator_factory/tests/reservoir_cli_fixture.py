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

"""Manufactured binary ECLIPSE files for the recipe workflow tests."""

import struct

import numpy as np

# Use the two forcing channels supplied by the minimal field fixture.
FIELD_OVERRIDES = (
    "case.inputs=[{name:log_permx,source:init,keyword:PERMX,transform:log10,floor:1.0e-30},"
    "{name:time,source:time}]",
    "normalization.input_population=active_cells",
)


def _record(key, values, dtype):
    """One unformatted ECLIPSE keyword with a single Fortran data record."""
    data = np.asarray(values, dtype=dtype).tobytes()
    kind = b"INTE" if dtype == ">i4" else b"REAL"
    header = struct.pack(
        ">i8si4si", 16, key.encode().ljust(8), len(data) // 4, kind, 16
    )
    size = struct.pack(">i", len(data))
    return header + size + data + size


def write_simulation_cases(
    root,
    gas,
    *,
    shear=0.0,
    feedback_inputs=False,
    count=3,
    shape=(2, 2, 2),
    active_mask=None,
    transmissibility=None,
    nnc=None,
):
    """Write synthetic simulator files for multiple realizations and report steps."""
    root.mkdir()
    nx, ny, nz = shape
    if active_mask is None:
        active_mask = [1] * (nx * ny * nz - 1) + [0]
    active = sum(active_mask)
    default_faces = {key: np.ones(active) for key in ("TRANX", "TRANY", "TRANZ")}
    if transmissibility is None:
        transmissibility = default_faces
    pillars = [
        (i + j * shear, j, 0, i + j * shear, j, nz)
        for j in range(ny + 1)
        for i in range(nx + 1)
    ]
    grid = _record("FILEHEAD", [0] * 100, ">i4") + _record("COORD", pillars, ">f4")
    depths = [(k + 1) // 2 for k in range(2 * nz)]
    grid += _record("ZCORN", np.repeat(depths, 4 * nx * ny), ">f4")
    if nnc is not None:
        grid += _record("NNC1", [nnc[0]], ">i4") + _record("NNC2", [nnc[1]], ">i4")
    for realization in range(count):
        case = root / f"case{realization}"
        case.with_suffix(".DATA").write_text("-- manufactured binary output fixture\n")
        case.with_suffix(".EGRID").write_bytes(grid)
        head = np.zeros(100, dtype=np.int32)
        head[2] = 1  # METRIC simulator output.
        head[8:12] = (*shape, active)
        init = _record("INTEHEAD", head, ">i4") + _record("PORV", active_mask, ">f4")
        init += _record("PERMX", np.arange(1, active + 1), ">f4")
        conductance = transmissibility
        if isinstance(conductance, (list, tuple)):
            # Per-realization overrides keep unspecified directions open.
            conductance = {**default_faces, **conductance[realization]}
        for key, values in conductance.items():
            init += _record(key, values, ">f4")
        if feedback_inputs:
            init += _record("PVTNUM", np.ones(active), ">i4")
            init += _record("SATNUM", active_mask, ">i4")
        case.with_suffix(".INIT").write_bytes(init)
        with case.with_suffix(".UNRST").open("wb") as stream:
            for step in range(6):
                head[64:67] = (step + 1, 1, 2020)
                stream.write(_record("SEQNUM", [step], ">i4"))
                stream.write(_record("INTEHEAD", head, ">i4"))
                space = np.arange(active)
                stream.write(
                    _record("PRESSURE", 220 + space + step + realization, ">f4")
                )
                stream.write(_record("SWAT", 0.2 + 0.01 * step + 0.001 * space, ">f4"))
                if gas and feedback_inputs:
                    stream.write(_record("RS", 20 + space + step, ">f4"))
                if gas:
                    stream.write(
                        _record("SGAS", 0.05 + 0.005 * step + 0.001 * space, ">f4")
                    )
