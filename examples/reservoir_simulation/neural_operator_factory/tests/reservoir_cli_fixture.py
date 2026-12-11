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


def _record(key, values, dtype):
    """One unformatted ECLIPSE keyword with a single Fortran data record."""
    data = np.asarray(values, dtype=dtype).tobytes()
    kind = b"INTE" if dtype == ">i4" else b"REAL"
    header = struct.pack(
        ">i8si4si", 16, key.encode().ljust(8), len(data) // 4, kind, 16
    )
    size = struct.pack(">i", len(data))
    return header + size + data + size


def write_simulation_cases(root, gas, *, shear=0.0):
    """Write synthetic simulator files for multiple realizations and report steps."""
    root.mkdir()
    pillars = [
        (i + j * shear, j, 0, i + j * shear, j, 2) for j in range(3) for i in range(3)
    ]
    grid = _record("FILEHEAD", [0] * 100, ">i4") + _record("COORD", pillars, ">f4")
    grid += _record("ZCORN", np.repeat([0, 1, 1, 2], 16), ">f4")
    for realization in range(3):
        case = root / f"case{realization}"
        case.with_suffix(".DATA").write_text("-- manufactured binary output fixture\n")
        case.with_suffix(".EGRID").write_bytes(grid)
        head = np.zeros(100, dtype=np.int32)
        head[8:11] = (2, 2, 2)
        init = _record("INTEHEAD", head, ">i4") + _record("PORV", [1] * 7 + [0], ">f4")
        init += _record("PERMX", np.arange(1, 8), ">f4")
        for key in ("TRANX", "TRANY", "TRANZ"):
            init += _record(key, np.ones(7), ">f4")
        case.with_suffix(".INIT").write_bytes(init)
        with case.with_suffix(".UNRST").open("wb") as stream:
            for step in range(6):
                head[64:67] = (step + 1, 1, 2020)
                stream.write(_record("SEQNUM", [step], ">i4"))
                stream.write(_record("INTEHEAD", head, ">i4"))
                space = np.arange(7)
                stream.write(
                    _record("PRESSURE", 220 + space + step + realization, ">f4")
                )
                stream.write(_record("SWAT", 0.2 + 0.01 * step + 0.001 * space, ">f4"))
                if gas:
                    stream.write(
                        _record("SGAS", 0.05 + 0.005 * step + 0.001 * space, ">f4")
                    )
