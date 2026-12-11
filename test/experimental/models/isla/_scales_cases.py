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

"""The external-flow case of the scales tests (``test_isla_scales.py``): an inlet that
defines the velocity scale, an outlet's pressure and a wall, the model of their
declaration, its similarity transform and its forward pass, also read by the output
gain's similarity test."""

import math

import torch

from physicsnemo.experimental.models.isla import ISLA
from test.experimental.models.isla._meshes import cloud, live, outputs, soup, transform

D = torch.float64

#: A declaration of an external flow: the inlet's velocity is the source.
SCHEMAS = {
    "inlet": {
        "bc_velocity": {"rank": 1, "units": {"U": 1}, "defines": "U"},
        "bc_tke": {"rank": 0, "units": {"U": 2}},
        "bc_omega": {"rank": 0, "units": {"U": 1, "L": -1}},
        "bc_gamma": {"rank": 0},
    },
    "outlet": {"bc_pressure": {"rank": 0, "units": {"U": 2, "rho": 1}}},
    "wall": {},
}
GLOBALS = {
    "physics.density": {"rank": 0, "defines": "rho"},
    "re_z": {"rank": 0},  # a dimensionless global (a standardized log10 Re, say)
}
OUTPUTS = {
    "velocity": {"rank": 1, "units": {"U": 1}},
    "pressure": {"rank": 0, "units": {"U": 2, "rho": 1}},
    "nut": {"rank": 0, "units": {"U": 1, "L": 1}},
    "omega": {"rank": 0, "units": {"U": 1, "L": -1}},
}
SIZES = {"inlet": 40, "outlet": 30, "wall": 120}
OFFSETS = {
    "inlet": (-6.0, 0.0, 0.0),
    "outlet": (6.0, 0.0, 0.0),
    "wall": (0.0, 0.0, 0.0),
}
RHO, RE_Z = 1.2, 0.3


def _units(declared: dict) -> dict:
    return {name: f.get("units", {}) for name, f in declared.items()}


def _factor(units: dict, s: float, c: float, r: float) -> float:
    """The similarity's factor on a field of these units: L -> s L, U -> c U, rho -> r rho."""
    base = {"L": s, "U": c, "rho": r}
    return math.prod(base[k] ** e for k, e in units.items())


def _model(
    interior=True,
    schemas=SCHEMAS,
    globals_=GLOBALS,
    outputs_=OUTPUTS,
    **kw,
):
    torch.manual_seed(0)
    m = ISLA(
        output_schema=outputs_,
        boundary_schemas=schemas,
        global_schema=globals_,
        interior=interior,
        hidden=32,
        n_layers=2,
        n_slices=8,
        **kw,
    )
    m._geo_kernel = "eager"
    if interior:
        m.tree_read_theta = 0.0  # the exact boundary read (a surface task has none)
    return live(m.double().eval())


def _case(schemas=SCHEMAS, sizes=SIZES, seed=0):
    """The boundary meshes (the inlet's velocity about 10 m/s along a direction, its k
    and omega positive, the outlet's pressure in Pa) and the globals."""
    g = torch.Generator().manual_seed(seed + 50)
    meshes = {}
    for k, (name, n) in enumerate(sizes.items()):
        pts, nrm, w, _ = cloud(n, seed=seed + k)
        data = {}
        for f, spec in schemas[name].items():
            shape = (n, 3) if spec["rank"] == 1 else (n,)
            data[f] = torch.rand(shape, dtype=D, generator=g) + 0.5
        if "bc_velocity" in data:
            data["bc_velocity"] = (
                10.0 * torch.tensor([0.6, 0.8, 0.0], dtype=D) + data["bc_velocity"]
            )
        meshes[name] = soup(
            pts + torch.tensor(OFFSETS.get(name, (0.0, 0.0, 0.0)), dtype=D),
            nrm,
            w,
            cell_data=data,
        )
    gd = {
        "physics.density": torch.tensor(RHO, dtype=D),
        "re_z": torch.tensor(RE_Z, dtype=D),
    }
    q = torch.randn(25, 3, dtype=D, generator=g) * 3
    return meshes, gd, q


def _similar(m, meshes, gd, q, schemas, s, c, r, R=None):
    """The case under the similarity x -> s R x, every field times its units' factor
    (a vector rotated with the geometry), rho -> r rho and the dimensionless re_z
    unchanged."""
    out = {}
    for name, mesh in meshes.items():
        moved = transform(mesh, R=R, scale=s, specs=m.boundary_schemas[name])
        data = moved.cell_data.clone()
        for f, u in _units(schemas[name]).items():
            data[f] = data[f] * _factor(u, s, c, r)
        out[name] = moved.with_data(cell_data=data)
    gd = {
        "physics.density": gd["physics.density"] * r,
        "re_z": gd["re_z"],
    }
    R = torch.eye(3, dtype=D) if R is None else R
    return out, gd, None if q is None else s * q @ R.T


def _run(m, meshes, gd, q=None):
    with torch.no_grad():
        return outputs(
            m(
                boundary_meshes=meshes,
                prediction_points=q,
                prediction_boundaries=None if q is not None else list(meshes),
                global_data=gd,
            )
        )
