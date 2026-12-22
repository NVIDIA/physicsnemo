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

"""Unit tests for `src/forces.py` (integrated force / moment coefficients).

The integrals and sign conventions themselves are pinned in
`test/metrics/test_surface_forces.py`. These tests pin the recipe's glue: the
dataset YAML conventions and their mapping to signs, `surface_force_fields`,
`ForceContext` and `ForceAccumulator`.
"""

from __future__ import annotations

from pathlib import Path

import forces
import pytest
import torch
from conftest import make_surface_domain_mesh, make_volume_domain_mesh
from datasets import apply_model_config, load_dataset_config
from omegaconf import OmegaConf
from tensordict import TensorDict

from physicsnemo.datapipes.transforms.mesh import FlipBoundaryOrientation
from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.metrics.cae.surface_forces import surface_force_moment_coefficients


def _closed_tetrahedron() -> Mesh:
    """A regular tetrahedron centered at the origin, all faces wound outward."""
    verts = torch.tensor(
        [[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float32
    )
    faces = torch.tensor([[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]])
    mesh = Mesh(points=verts, cells=faces)
    ### Guard the winding convention: every normal must point away from the
    ### origin-centered body, or the orientation tests are invalid.
    assert ((mesh.cell_normals * mesh.cell_centroids).sum(-1) > 0).all()
    return mesh


_COMMON = dict(
    flow_direction=torch.tensor([1.0, 0.0, 0.0]),
    up_direction=torch.tensor([0.0, 0.0, 1.0]),
    moment_center=torch.zeros(3),
    reference_area=1.0,
    reference_length=1.0,
)


### ---------------------------------------------------------------------------
### Conventions
### ---------------------------------------------------------------------------


def test_conventions_must_be_spelled_right():
    """A misspelled value fails loudly, in the function and at context setup."""
    vehicle = _closed_tetrahedron()
    n = vehicle.n_cells
    ft = {"pressure": "pressure", "wss": "stress"}
    for key, bad in (("wall_shear_acts_on", "wall"), ("surface_normals_point", "in")):
        with pytest.raises(ValueError, match=key):
            forces.force_moment_coefficients(
                vehicle, torch.zeros(n), torch.zeros(n, 3), **_COMMON, **{key: bad}
            )
        with pytest.raises(ValueError, match=key):
            forces.ForceContext.from_config(
                _force_cfg(), ft, "cpu", dataset_cfg=OmegaConf.create({key: bad})
            )


@pytest.mark.parametrize("normals", ["outward", "inward"])
@pytest.mark.parametrize("wall_shear", ["body", "fluid"])
def test_conventions_and_length_scale_reach_the_library(normals, wall_shear):
    """The YAML conventions reach the library function, and ``length_scale``
    scales the vehicle before the integral."""
    torch.manual_seed(0)
    vehicle = _closed_tetrahedron()
    cp, cf = torch.randn(vehicle.n_cells), torch.randn(vehicle.n_cells, 3)
    ours = forces.force_moment_coefficients(
        vehicle,
        cp,
        cf,
        **_COMMON,
        length_scale=3.0,
        surface_normals_point=normals,
        wall_shear_acts_on=wall_shear,
    )
    expected = surface_force_moment_coefficients(
        vehicle.scale(3.0),
        cp,
        cf,
        **_COMMON,
        surface_normals_point=normals,
        wall_shear_acts_on=wall_shear,
    )
    assert ours == {name: expected[name].item() for name in forces.COEFFICIENT_NAMES}


### ---------------------------------------------------------------------------
### Field identification / config
### ---------------------------------------------------------------------------


def test_surface_force_fields_identifies_cp_cf():
    """A surface field map (pressure + stress) resolves to its (pressure, shear) keys."""
    assert forces.surface_force_fields({"pressure": "pressure", "wss": "stress"}) == (
        "pressure",
        "wss",
    )


def test_surface_force_fields_missing_shear_returns_none():
    """No stress field (the volume contract) returns None: forces need a shear field."""
    # volume contract: pressure present, no stress field
    assert (
        forces.surface_force_fields(
            {"velocity": "velocity", "pressure": "pressure", "nut": "identity"}
        )
        is None
    )


def _force_cfg(**overrides):
    base = {
        "enabled": True,
        "reference_area": 1.0,
        "reference_length": None,
        "moment_center": [0.0, 0.0, 0.0],
        "up_direction": [0.0, 0.0, 1.0],
    }
    base.update(overrides)
    return OmegaConf.create(base)


def test_force_context_from_config_variants():
    """from_config builds for surface fields; disabled/None/non-surface all give None."""
    ft = {"pressure": "pressure", "wss": "stress"}
    ctx = forces.ForceContext.from_config(_force_cfg(), ft, "cpu")
    assert ctx is not None
    assert ctx.pressure_field == "pressure" and ctx.shear_field == "wss"
    # outward normals and wall shear on the body unless the dataset says otherwise
    assert ctx.surface_normals_point == "outward"
    assert ctx.wall_shear_acts_on == "body"
    declared = forces.ForceContext.from_config(
        _force_cfg(),
        ft,
        "cpu",
        dataset_cfg=OmegaConf.create(
            {"surface_normals_point": "inward", "wall_shear_acts_on": "fluid"}
        ),
    )
    assert declared.surface_normals_point == "inward"
    assert declared.wall_shear_acts_on == "fluid"
    # a dataset config without the keys keeps the defaults
    plain = forces.ForceContext.from_config(
        _force_cfg(), ft, "cpu", dataset_cfg=OmegaConf.create({"targets": {}})
    )
    assert (plain.surface_normals_point, plain.wall_shear_acts_on) == (
        "outward",
        "body",
    )
    # disabled / absent / no-surface-fields all yield None
    assert forces.ForceContext.from_config(_force_cfg(enabled=False), ft, "cpu") is None
    assert forces.ForceContext.from_config(None, ft, "cpu") is None
    assert (
        forces.ForceContext.from_config(_force_cfg(), {"velocity": "velocity"}, "cpu")
        is None
    )


def test_force_context_coefficients_surface_and_volume():
    """coefficients() integrates on a surface mesh and skips (None) a volume mesh."""
    torch.manual_seed(0)
    ft = {"pressure": "pressure", "wss": "stress"}
    ctx = forces.ForceContext.from_config(_force_cfg(), ft, "cpu")

    surf = make_surface_domain_mesh({"pressure": "scalar", "wss": "vector"}, n_cells=32)
    coeff = surf.interior.point_data.select("pressure", "wss")
    out = ctx.coefficients(surf, coeff, coeff, normalizer=None)
    assert out is not None
    pred, true = out
    assert set(pred) == set(forces.COEFFICIENT_NAMES)
    # pred == true here (same input), so MAE-relevant diffs are zero
    for name in forces.COEFFICIENT_NAMES:
        assert pred[name] == true[name]

    # The context passes the dataset's conventions on: wall shear on the fluid
    # changes the sign of the friction part, inward normals that of the
    # pressure part, and both together that of every coefficient. A sign
    # change is exact in floating point, so these compare without a tolerance.
    only_pressure = coeff.clone()
    only_pressure["wss"] = torch.zeros_like(coeff["wss"])
    only_friction = coeff.clone()
    only_friction["pressure"] = torch.zeros_like(coeff["pressure"])

    def integrated(fields, **conventions):
        declared = forces.ForceContext.from_config(
            _force_cfg(), ft, "cpu", dataset_cfg=OmegaConf.create(conventions)
        )
        return declared.coefficients(surf, fields, fields, normalizer=None)[0]

    def negated(coefficients):
        return {name: -value for name, value in coefficients.items()}

    pressure_part = integrated(only_pressure)
    friction_part = integrated(only_friction)
    assert integrated(only_pressure, wall_shear_acts_on="fluid") == pressure_part
    assert integrated(only_friction, wall_shear_acts_on="fluid") == negated(
        friction_part
    )
    assert integrated(only_pressure, surface_normals_point="inward") == negated(
        pressure_part
    )
    assert integrated(only_friction, surface_normals_point="inward") == friction_part
    assert integrated(
        coeff, surface_normals_point="inward", wall_shear_acts_on="fluid"
    ) == negated(pred)

    # A volume DomainMesh (interior points != vehicle cells) is skipped.
    vol = make_volume_domain_mesh(n_pts=120)
    vcoeff = vol.interior.point_data.select("velocity", "pressure", "nut")
    assert ctx.coefficients(vol, vcoeff, vcoeff, normalizer=None) is None


def test_explicit_moment_center_is_in_the_case_files_frame():
    """An explicit ``moment_center`` is a point in the case files' coordinates.

    The pipelines center the surface on ``global_data.center`` and divide it by
    ``L_ref``. The default keeps the origin of that centered frame.
    """
    torch.manual_seed(0)
    L_ref, offset = 2.5, torch.tensor([3.0, -1.0, 2.0])
    in_files = _closed_tetrahedron().translate(offset)
    center = in_files.points.mean(0)
    vehicle = in_files.translate(-center).scale(1.0 / L_ref)
    n = vehicle.n_cells
    coeff = TensorDict(
        {"pressure": torch.randn(n), "wss": torch.randn(n, 3)}, batch_size=[n]
    )
    flow = torch.tensor([1.0, 0.2, 0.1])

    def domain(**global_data):
        return DomainMesh(
            interior=Mesh(points=vehicle.cell_centroids),
            boundaries={"vehicle": vehicle},
            global_data={"U_inf": flow, "L_ref": torch.tensor(L_ref), **global_data},
        )

    def integrated(sample, cfg):
        ft = {"pressure": "pressure", "wss": "stress"}
        ctx = forces.ForceContext.from_config(cfg, ft, "cpu")
        return ctx.coefficients(sample, coeff, coeff, normalizer=None)[0]

    def about(mesh, point, length_scale=1.0):
        common = {**_COMMON, "flow_direction": flow, "moment_center": point}
        common["reference_length"] = L_ref
        return forces.force_moment_coefficients(
            mesh, coeff["pressure"], coeff["wss"], **common, length_scale=length_scale
        )

    centered = domain(center=center)
    default = about(vehicle, torch.zeros(3), length_scale=L_ref)
    no_key = _force_cfg()
    del no_key["moment_center"]
    assert integrated(centered, no_key) == default
    assert integrated(centered, _force_cfg(moment_center=None)) == default

    point = [1.0, 0.5, -2.0]
    explicit = integrated(centered, _force_cfg(moment_center=point))
    expected = about(in_files, torch.tensor(point))
    assert explicit == pytest.approx(expected, rel=1e-5, abs=1e-6)
    assert explicit["CMP"] != pytest.approx(default["CMP"], abs=1e-3)

    uncentered = integrated(domain(), _force_cfg(moment_center=point))
    assert uncentered == about(vehicle, torch.tensor(point), length_scale=L_ref)
    for name in ("CD", "CL", "CS"):
        assert explicit[name] == uncentered[name] == default[name]


def test_flip_with_dataset_override_keeps_the_coefficients():
    """A model config that reverses the vehicle and overrides the dataset's declared
    orientation (isla_surface.yaml) integrates the same CD and CL as the stored one."""
    root = Path(__file__).resolve().parents[1]
    stored_cfg = load_dataset_config(root / "datasets" / "drivaer_ml_surface.yaml")
    model_cfg = OmegaConf.load(root / "conf" / "model" / "isla_surface.yaml")
    flipped_cfg = apply_model_config(stored_cfg, model_cfg)
    flip = OmegaConf.to_container(model_cfg.dataset_append_transforms[0])
    flip.pop("_target_")

    ### The tetrahedron wound inward, as DrivAerML stores its vehicle.
    outward = _closed_tetrahedron()
    stored = make_surface_domain_mesh(n_cells=outward.n_cells)
    stored = DomainMesh(
        interior=stored.interior,
        boundaries={
            "vehicle": Mesh(points=outward.points, cells=outward.cells[:, [0, 2, 1]])
        },
        global_data=stored.global_data,
    )
    flipped = FlipBoundaryOrientation(**flip).apply_to_domain(stored)
    ft = {"pressure": "pressure", "wss": "stress"}
    coeff = stored.interior.point_data.select("pressure", "wss")

    def integrated(dataset_cfg, domain):
        ctx = forces.ForceContext.from_config(
            _force_cfg(), ft, "cpu", dataset_cfg=dataset_cfg
        )
        return ctx.coefficients(domain, coeff, coeff, normalizer=None)[0]

    reference = integrated(stored_cfg, stored)
    ours = integrated(flipped_cfg, flipped)
    undeclared = integrated(stored_cfg, flipped)
    for name in ("CD", "CL"):
        assert ours[name] == pytest.approx(reference[name], abs=1e-5)
    ### Without the override the pressure part, and so CD, would change.
    assert undeclared["CD"] != pytest.approx(reference["CD"], abs=1e-3)


### ---------------------------------------------------------------------------
### Accumulator
### ---------------------------------------------------------------------------


def test_force_accumulator_means_and_mae():
    """Accumulator reports per-coefficient pred/true means and MAE over samples."""
    acc = forces.ForceAccumulator()
    pred_a = dict.fromkeys(forces.COEFFICIENT_NAMES, 1.0)
    true_a = dict.fromkeys(forces.COEFFICIENT_NAMES, 0.0)
    pred_b = dict.fromkeys(forces.COEFFICIENT_NAMES, 3.0)
    true_b = dict.fromkeys(forces.COEFFICIENT_NAMES, 4.0)
    acc.update(pred_a, true_a)
    acc.update(pred_b, true_b)

    assert acc.count == 2
    rows, summary = acc.summary()
    assert len(rows) == len(forces.COEFFICIENT_NAMES)
    cd = summary["CD"]
    assert cd["pred_mean"] == pytest.approx(2.0)  # (1 + 3) / 2
    assert cd["true_mean"] == pytest.approx(2.0)  # (0 + 4) / 2
    assert cd["mae"] == pytest.approx(1.0)  # (|1-0| + |3-4|) / 2


def test_force_accumulator_skips_and_counts_non_finite_samples():
    """A NaN target cell makes that sample's coefficients NaN, not the run's means.

    ``training.mask_nonfinite_targets`` lets NaN targets reach the integral. The
    sample is left out, as the field metrics leave out NaN, and counted.
    """
    surface = _closed_tetrahedron()
    n = surface.n_cells
    torch.manual_seed(0)
    cp, cf = torch.rand(n), torch.rand(n, 3)
    cp_true = cp.clone()
    cp_true[0] = float("nan")
    acc = forces.ForceAccumulator()
    pred = forces.force_moment_coefficients(surface, cp, cf, **_COMMON)
    for true in (cp, cp_true):
        acc.update(pred, forces.force_moment_coefficients(surface, true, cf, **_COMMON))

    cd = acc.summary()[1]["CD"]
    assert cd == {"pred_mean": pred["CD"], "true_mean": pred["CD"], "mae": 0.0}
    assert (acc.count, acc.skipped) == (1, 1)


def test_force_accumulator_keys_are_rank_invariant():
    """A never-updated accumulator carries the same `totals` keys as an updated one.

    ``infer._allreduce_sums`` folds ``totals`` into one fixed-length tensor
    for the cross-rank all-reduce, so the key set must not depend on whether
    a given rank's shard happened to contain a surface sample. A rank that
    never calls ``update`` (e.g. an empty or all-volume shard) must still
    expose every coefficient key, else the collective would mismatch and
    hang/abort.
    """
    fresh = forces.ForceAccumulator()
    updated = forces.ForceAccumulator()
    updated.update(
        dict.fromkeys(forces.COEFFICIENT_NAMES, 1.0),
        dict.fromkeys(forces.COEFFICIENT_NAMES, 0.5),
    )
    assert fresh.totals.keys() == updated.totals.keys()
    assert len(fresh.totals) == 3 * len(forces.COEFFICIENT_NAMES)
    ### A fresh accumulator contributes only zeros (and count 0), so it is a
    ### no-op in the all-reduced sums.
    assert set(fresh.totals.values()) == {0.0}
    assert fresh.count == 0


@pytest.mark.parametrize(
    ("dataset", "normals", "wall_shear"),
    [
        ("drivaer_ml_surface", "inward", "fluid"),  # OpenFOAM
        ("highlift_surface", "inward", "body"),
        ("shift_suv_estate_surface", "outward", "body"),
        ("shift_suv_fastback_surface", "outward", "body"),
    ],
)
def test_shipped_dataset_yamls_declare_their_conventions(dataset, normals, wall_shear):
    """The surface datasets declare the conventions measured on their data."""
    from pathlib import Path

    datasets_dir = Path(__file__).resolve().parent.parent / "datasets"
    ds_yaml = OmegaConf.load(datasets_dir / f"{dataset}.yaml")
    ### Build the context from the YAML the way infer.py does, so a misspelled
    ### key or value in a shipped YAML fails here.
    ctx = forces.ForceContext.from_config(
        _force_cfg(), {"pressure": "pressure", "wss": "stress"}, "cpu", ds_yaml
    )
    assert ctx.surface_normals_point == normals
    assert ctx.wall_shear_acts_on == wall_shear
