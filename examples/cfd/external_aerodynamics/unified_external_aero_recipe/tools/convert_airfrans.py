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

"""Convert an AirfRANS download into the recipe's ``DomainMesh`` case files.

AirfRANS (Bonnet et al., NeurIPS 2022 Datasets and Benchmarks) holds 1,000
two-dimensional incompressible RANS solutions around NACA airfoils. Its data
is licensed under the Open Database License (ODbL). This script reads the
user's own download (https://airfrans.readthedocs.io) and ships no data.

The input is the download's ``Dataset`` folder: one ``<case>/`` folder per
case, named ``airFoil2D_SST_<speed>_<angle of attack>_<NACA digits>``, with
``<case>_internal.vtu``, ``<case>_aerofoil.vtp`` and ``<case>_freestream.vtp``,
and the split file ``manifest.json``. For each case this writes
``<out>/<case>/<case>.pdmsh``, a ``DomainMesh`` in the plane ``z = 0``:

- ``interior``: the solution points as a point cloud, with ``velocity``
  ``(N, 3)``, ``pressure`` ``(N,)`` (kinematic, ``p / rho``), ``nut`` ``(N,)``,
  ``sdf`` ``(N,)`` (the distance to the airfoil, positive in the fluid) and
  ``sdf_normals`` ``(N, 3)`` (the unit direction from the closest airfoil
  point).
- ``boundaries``: ``airfoil`` and ``freestream`` (the far field), as line
  cells without fields. They are wound so that, in the plane, the library's
  cell normals point into the fluid.
- ``global_data``: ``U_inf`` from the case name, its direction ``U_inf_dir``
  and speed ``U_inf_mag``, ``rho_inf = 1`` and ``p_inf = 0`` (the pressure is
  kinematic), ``nu`` and the chord ``L_ref``, and ``Re = U_inf_mag * L_ref / nu``.

``manifest.json`` is written beside the cases, so the recipe's
``train_split`` / ``val_split`` select its splits (``full_train``,
``full_test``, ``scarce_train``, ``reynolds_*`` and ``aoa_*``). Each split
keeps only the cases this run converts, so after ``--limit`` the manifest
names just those.

Usage::

    python tools/convert_airfrans.py <download>/Dataset <out_dir> [--limit N] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import pyvista as pv
import torch

from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.io import from_pyvista
from physicsnemo.mesh.projections import embed, project
from physicsnemo.mesh.spatial.sdf import sdf_normals, signed_distance_field

NU = 1.56e-5  # kinematic viscosity of air in the AirfRANS solutions [m^2/s]
CHORD = 1.0  # airfoil chord [m]


def read_plane(path: Path, manifold_dim: int) -> Mesh:
    """A ``.vtu`` or ``.vtp`` file as a float32 mesh of its ``(x, y)`` coordinates.

    The release's solutions lie in the plane ``z = 0.5``. This reads them as the
    GLOBE AirfRANS reader (``examples/cfd/external_aerodynamics/globe``) does.
    """
    ### The recipe reads point values, so the release's cell data is dropped.
    mesh = from_pyvista(
        pv.read(path), manifold_dim=manifold_dim, warn_on_lost_data=False
    )
    return project(mesh.to(torch.float32), keep_dims=[0, 1])


def read_curve(path: Path, normals_outward: bool) -> Mesh:
    """A ``.vtp`` polyline as line cells in the plane ``z = 0``, without fields.

    The cells are wound so that the library's 2-D cell normals point into the
    fluid: outward from the airfoil and inward from the far field.
    """
    curve = read_plane(path, manifold_dim=1)
    ### Divergence theorem: the integral of x . n along a closed curve is twice
    ### its enclosed area, which is positive if the normals point outward.
    outward = bool(
        (curve.cell_centroids * curve.cell_normals).sum(-1) @ curve.cell_areas > 0
    )
    cells = curve.cells if outward == normals_outward else curve.cells.flip(1)
    return embed(Mesh(points=curve.points, cells=cells), 3)


def distance_to(curve: Mesh, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance from a closed curve in ``z = 0`` and its direction.

    The curve is extruded along ``z`` into a band of triangles that faces the
    fluid. For a query in the plane, the band's closest point lies on the curve.
    Each vertex is extruded by the length of its segment, which keeps the
    band's float32 roundoff at the scale of the curve's own resolution.
    """
    n = curve.n_points
    a, b = curve.cells.unbind(1)
    height = torch.zeros(n).index_put(
        (a,), (curve.points[b] - curve.points[a]).norm(dim=1)
    )
    dz = height[:, None] * torch.tensor([0.0, 0.0, 1.0])
    band = Mesh(
        points=torch.cat([curve.points - dz, curve.points + dz]),
        cells=torch.cat(
            [torch.stack([a, a + n, b + n], 1), torch.stack([a, b + n, b], 1)]
        ),
    )
    sdf, hit_points, hit_faces = signed_distance_field(band, points)
    ### Every solution point lies in the fluid, so the distance is positive
    ### whatever sign the band's pseudo-normals give at the trailing-edge cusp.
    ### The closest point goes back into the plane, which float32 roundoff leaves.
    hit_points = hit_points * torch.tensor([1.0, 1.0, 0.0])
    return sdf.abs(), sdf_normals(band, points, hit_points, hit_faces)


def convert_case(case_dir: Path) -> DomainMesh:
    """Read one AirfRANS case folder into a ``DomainMesh``."""
    case = case_dir.name
    speed, aoa = (float(v) for v in case.split("_")[2:4])
    volume = embed(read_plane(case_dir / f"{case}_internal.vtu", manifold_dim=0), 3)
    airfoil = read_curve(case_dir / f"{case}_aerofoil.vtp", normals_outward=True)
    freestream = read_curve(case_dir / f"{case}_freestream.vtp", normals_outward=False)

    sdf, normals = distance_to(airfoil, volume.points)
    stored = volume.point_data
    interior = Mesh(
        points=volume.points,
        point_data={
            "velocity": stored["U"],
            "pressure": stored["p"],
            "nut": stored["nut"],
            "sdf": sdf,
            "sdf_normals": normals,
        },
    )

    angle = math.radians(aoa)
    direction = torch.tensor([math.cos(angle), math.sin(angle), 0.0])
    global_data = {
        "U_inf": speed * direction,
        "U_inf_dir": direction,
        "U_inf_mag": torch.tensor(speed),
        "rho_inf": torch.tensor(1.0),
        "p_inf": torch.tensor(0.0),
        "nu": torch.tensor(NU),
        "L_ref": torch.tensor(CHORD),
        "Re": torch.tensor(speed * CHORD / NU),
    }
    return DomainMesh(
        interior=interior,
        boundaries={"airfoil": airfoil, "freestream": freestream},
        global_data=global_data,
    )


def main(argv: list[str] | None = None) -> None:
    """Convert every case of an AirfRANS ``Dataset`` folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="the download's Dataset folder")
    parser.add_argument("out", type=Path, help="output folder for the case files")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="convert the first N cases; the manifest lists only these",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest_path = args.dataset / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} not found: pass the download's Dataset folder"
        )
    manifest = json.loads(manifest_path.read_text())

    ### A case is a folder with its source files, so an output folder inside the
    ### download is not taken for one on a rerun.
    cases = sorted(
        p for p in args.dataset.iterdir() if (p / f"{p.name}_internal.vtu").is_file()
    )[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    for i, case_dir in enumerate(cases, 1):
        dst = args.out / case_dir.name / f"{case_dir.name}.pdmsh"
        if dst.exists() and not args.overwrite:
            continue
        dst.parent.mkdir(exist_ok=True)
        ### Save beside dst, then rename, so that a run stopped mid-save leaves
        ### no case that a later run would take as finished.
        partial = dst.with_name(dst.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        convert_case(case_dir).save(partial)
        shutil.rmtree(dst, ignore_errors=True)
        partial.rename(dst)
        print(f"[{i}/{len(cases)}] {dst}", flush=True)
    names = {case_dir.name for case_dir in cases}
    manifest = {k: [c for c in v if c in names] for k, v in manifest.items()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
