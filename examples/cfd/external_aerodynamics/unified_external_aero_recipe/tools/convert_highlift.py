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

"""Convert a HiLiftAeroML download into the recipe's surface case files.

HiLiftAeroML (Ashton et al., 2026) holds 1,800 wall-modeled LES solutions
around 180 variants of the NASA CRM-HL high-lift aircraft, each at 10 angles
of attack. Its data is licensed under the Creative Commons Attribution 4.0
International license (CC BY 4.0). This script reads the user's own download
of the Hugging Face dataset ``nvidia/HiLiftAeroML`` and ships no data.

The input is the download's root: one ``geo_LHC<geometry>_AoA_<angle>/``
folder per case, with ``boundary_<case>.vtu.tgz`` (or the ``.vtu`` it holds)
and ``ref_values_<case>.csv``, and the split file ``splits/manifest.json``.
For each case this writes ``<out>/<case>/<case>.pdmsh``, a ``DomainMesh``:

- ``boundaries``: ``vehicle``, the half model's wall as triangles, with the
  cell fields ``PROJ(AVG(P))``, ``PROJ(AVG(T))``, ``PROJ(AVG(RHO))``,
  ``PROJ(RMS(P))``, ``PROJ(RMS(T))``, ``PROJ(AVG(U))`` ``(N, 3)`` and
  ``AVG(TAU_WALL)`` ``(N, 3)``. Each value is the mean of the field at the
  triangle's vertices. The cells are stored in a random order, since the
  recipe's reader draws a contiguous block of them.
- ``interior``: empty. The volume solution is not converted.
- ``global_data``: ``U_inf`` ``(3,)``, ``rho_inf``, ``p_inf``, ``T_inf`` and
  ``L_ref``, in slug-inch-second-Rankine units.

``physicsnemo.mesh.io.from_pyvista`` splits the release's polygons into
triangles. Where VTK's ear cut cannot split a polygon, it fans the polygon
around a new point at its vertex mean, so the surface stays closed except at
the symmetry plane ``y = 0``. The source winding is kept: the cell normals
point into the aircraft, and the wall shear stress is the stress on the body.

``manifest.json`` is written beside the cases, so the recipe's
``train_split`` / ``val_split`` select its splits (``full_*``, ``geometry_*``,
``aoa_*``, ...). Each split keeps only the cases this run converts.

Usage::

    python tools/convert_highlift.py <download> <out_dir> [--limit N] [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tarfile
from pathlib import Path

import pyvista as pv
import torch

from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.io import from_pyvista

### The freestream is the standard sea-level atmosphere, in slug-inch-second-
### Rankine units: 14.696 psi and 518.67 R. ``ref_values_<case>.csv`` gives the
### speed, the dynamic pressure, the angle of attack and the chord.
P_INF = 176.352  # [slug / (in s^2)]
T_INF = 518.67  # [R]
SCALARS = (
    "PROJ(AVG(P))",
    "PROJ(AVG(T))",
    "PROJ(AVG(RHO))",
    "PROJ(RMS(P))",
    "PROJ(RMS(T))",
)
VELOCITY, TAU_WALL = "PROJ(AVG(U))", "AVG(TAU_WALL)"


def read_vehicle(vtu: Path) -> Mesh:
    """The release's wall polygons as triangles with the vertex-mean cell fields."""
    surface = from_pyvista(pv.read(vtu), manifold_dim=2, warn_on_lost_data=False)
    pd = surface.point_data
    fields = {name: pd[name] for name in (*SCALARS, VELOCITY)}
    ### The release stores the wall shear stress as three scalar components.
    fields[TAU_WALL] = torch.stack([pd[f"AVG(TAU_WALL({i}))"] for i in range(3)], 1)
    cell_data = (
        Mesh(points=surface.points, cells=surface.cells, point_data=fields)
        .point_data_to_cell_data()
        .cell_data
    )
    order = torch.randperm(surface.n_cells, generator=torch.Generator().manual_seed(0))
    return Mesh(
        points=surface.points, cells=surface.cells[order], cell_data=cell_data[order]
    )


def read_global_data(path: Path) -> dict[str, torch.Tensor]:
    """The freestream of one case, from its ``ref_values_<case>.csv``."""
    with path.open(newline="") as f:
        ref = next(csv.DictReader(f))
    speed, q = float(ref["uRef"]), float(ref["qRef"])
    ### A positive angle of attack turns the freestream upward, toward +z.
    angle = math.radians(float(ref["alphaRef"]))
    values = {
        "U_inf": [speed * math.cos(angle), 0.0, speed * math.sin(angle)],
        "rho_inf": 2.0 * q / speed**2,
        "p_inf": P_INF,
        "T_inf": T_INF,
        "L_ref": float(ref["chordRef"]),
    }
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in values.items()}


def convert_case(case_dir: Path, unpack: Path) -> DomainMesh:
    """Read one case into a ``DomainMesh``, unpacking its VTU into ``unpack``."""
    case = case_dir.name
    ### Read the CSV first, so that a case without one fails before its surface.
    global_data = read_global_data(case_dir / f"ref_values_{case}.csv")
    vtu = case_dir / f"boundary_{case}.vtu"
    if not vtu.is_file():
        ### Stream the archive in one pass: a lookup by name would decompress
        ### it to its end first.
        with tarfile.open(case_dir / f"{vtu.name}.tgz", "r|gz") as tar:
            member = next((m for m in tar if m.name == vtu.name), None)
            if member is None:
                raise FileNotFoundError(f"{vtu.name} is not in {tar.name}")
            vtu = unpack / vtu.name
            with vtu.open("wb") as dst:
                shutil.copyfileobj(tar.extractfile(member), dst, 1 << 24)
    vehicle = read_vehicle(vtu)
    return DomainMesh(
        interior=Mesh(points=vehicle.points[:0]),
        boundaries={"vehicle": vehicle},
        global_data=global_data,
    )


def main(argv: list[str] | None = None) -> None:
    """Convert every case of a HiLiftAeroML download."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("download", type=Path, help="the download's root folder")
    parser.add_argument("out", type=Path, help="output folder for the case files")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="convert the first N cases; the manifest lists only these",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest_path = args.download / "splits" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} not found: pass the download's root folder"
        )
    manifest = json.loads(manifest_path.read_text())

    ### A case is a folder with its source surface, so an output folder inside
    ### the download is not taken for one on a rerun.
    cases = sorted(
        p
        for p in args.download.glob("geo_LHC*_AoA_*")
        if any(p.glob(f"boundary_{p.name}.vtu*"))
    )[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    for i, case_dir in enumerate(cases, 1):
        dst = args.out / case_dir.name / f"{case_dir.name}.pdmsh"
        ### Unpack and save beside dst, then rename, so that a stopped run
        ### leaves no case that a later run would take as finished. These
        ### folders have fixed names, so the next run clears what a stopped one
        ### left, also beside a case it skips.
        partial = dst.with_name(dst.name + ".partial")
        unpack = dst.with_name("unpack.partial")
        backup = dst.with_name(dst.name + ".old")
        for folder in (partial, unpack, backup):
            shutil.rmtree(folder, ignore_errors=True)
        if dst.exists() and not args.overwrite:
            continue
        dst.parent.mkdir(exist_ok=True)
        unpack.mkdir()
        try:
            convert_case(case_dir, unpack).save(partial)
        finally:
            shutil.rmtree(unpack, ignore_errors=True)
        ### Move an old case aside before deleting it, so that a stop during the
        ### deletion leaves the new case in place, or no case to skip.
        if dst.exists():
            dst.rename(backup)
        partial.rename(dst)
        shutil.rmtree(backup, ignore_errors=True)
        print(f"[{i}/{len(cases)}] {dst}", flush=True)
    names = {case_dir.name for case_dir in cases}
    manifest = {k: [c for c in v if c in names] for k, v in manifest.items()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
