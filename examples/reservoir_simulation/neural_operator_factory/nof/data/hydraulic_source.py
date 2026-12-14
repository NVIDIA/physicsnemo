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

"""Read the physical connection properties of one ECLIPSE global grid."""

from pathlib import Path

import numpy as np

from nof.data.ecl_records import read_ecl_records


def _unique_records(path, wanted):
    records = {}
    for key, values in read_ecl_records(
        Path(path), wanted, reject={"LGR", "LGRHEADI", "NNCG", "NNCL", "NNCGL"}
    ):
        if key in records:
            raise ValueError(f"{Path(path).name}: repeated hydraulic keyword {key}")
        records[key] = values
    return records


def read_hydraulic_grid_inputs(reader):
    """Return validated raw METRIC inputs for sim_utils.Grid in its native order."""
    init = _unique_records(
        reader.init_file_path,
        {
            "INTEHEAD": "INTE",
            "PORV": "float",
            "TRANX": "float",
            "TRANY": "float",
            "TRANZ": "float",
            "TRANNNC": "float",
        },
    )
    egrid = _unique_records(
        reader.egrid_file_path,
        {
            "FILEHEAD": "INTE",
            "GRIDHEAD": "INTE",
            "NNCHEAD": "INTE",
            "COORD": "float",
            "ZCORN": "float",
            "ACTNUM": "INTE",
            "NNC1": "INTE",
            "NNC2": "INTE",
        },
    )
    head = init.get("INTEHEAD", np.empty(0))
    if head.size < 12 or head[2] != 1:
        raise ValueError("Hydraulic preparation requires METRIC INIT:INTEHEAD")
    filehead = egrid.get("FILEHEAD", np.empty(0))
    if filehead.size < 6 or filehead[5] != 0:
        raise ValueError(
            "Hydraulic preparation requires single-porosity EGRID:FILEHEAD"
        )
    shape = tuple(map(int, head[8:11]))
    gridhead = egrid.get("GRIDHEAD")
    if gridhead is not None and tuple(gridhead[1:4]) != shape:
        raise ValueError(
            "Hydraulic EGRID:GRIDHEAD dimensions differ from INIT:INTEHEAD"
        )
    nx, ny, nz = shape
    for key, length in (
        ("COORD", 6 * (nx + 1) * (ny + 1)),
        ("ZCORN", 8 * nx * ny * nz),
    ):
        values = egrid.get(key, np.empty(0))
        if values.size != length or not np.isfinite(values).all():
            raise ValueError(
                f"Hydraulic EGRID:{key} is inconsistent with the global grid"
            )
    pv = init.get("PORV", np.empty(0))
    if (
        min(shape) <= 0
        or pv.size != np.prod(shape)
        or not np.isfinite(pv).all()
        or (pv < 0).any()
    ):
        raise ValueError(
            "Hydraulic preparation requires finite nonnegative full-grid PORV"
        )
    active = pv > 0
    count = int(active.sum())
    if not count or head[11] != count:
        raise ValueError("Hydraulic positive PORV count differs from INIT:INTEHEAD")
    if "ACTNUM" in egrid and not np.array_equal(egrid["ACTNUM"], active):
        raise ValueError("Hydraulic ACTNUM and positive PORV cell identities differ")
    mask = active.reshape(shape, order="F")
    for axis, key in enumerate(("TRANX", "TRANY", "TRANZ")):
        planes = np.moveaxis(mask, axis, 0)
        if key not in init:
            if np.any(planes[1:] & planes[:-1]):
                raise ValueError(
                    f"Hydraulic source is missing INIT:{key} for active faces"
                )
            continue
        values = init[key]
        if values.size == pv.size:
            values = values[active]
        if values.size != count or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(
                f"Invalid linear active-cell transmissibility in INIT:{key}"
            )
        init[key] = values
    first, second = egrid.get("NNC1"), egrid.get("NNC2")
    tr = init.get("TRANNNC", np.empty(0))
    if (first is None) != (second is None):
        raise ValueError("Hydraulic connections require paired EGRID:NNC1/NNC2")
    size = 0 if first is None else first.size
    nnchead = egrid.get("NNCHEAD")
    if nnchead is not None and (
        nnchead.size < 2 or nnchead[0] != size or nnchead[1] != 0
    ):
        raise ValueError(
            "Hydraulic EGRID:NNCHEAD must identify the matching global NNC group"
        )
    if (second is not None and second.size != size) or tr.size != size:
        raise ValueError(
            "Hydraulic NNC endpoints require one measured INIT:TRANNNC per pair"
        )
    if size:
        for endpoints in (first, second):
            if (
                np.any((endpoints < 1) | (endpoints > pv.size))
                or not active[endpoints - 1].all()
            ):
                raise ValueError(
                    "Hydraulic NNC endpoint is outside active global cells"
                )
        if np.any(first == second) or not np.isfinite(tr).all() or (tr < 0).any():
            raise ValueError("Invalid hydraulic NNC endpoints or linear INIT:TRANNNC")
        # Undirected records may be emitted in different orders across realizations.
        # Preserve parallel links independently, including their measured closed values.
        low, high = np.minimum(first, second), np.maximum(first, second)
        order = np.lexsort((tr, high, low))
        egrid["NNC1"], egrid["NNC2"] = low[order], high[order]
        init["TRANNNC"] = tr[order]
    return init, egrid
