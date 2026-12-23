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

"""Boundaries of the flow domain that the case files do not store.

SHIFT-SUV's CFD box: ``AddBoxBoundaries`` builds it from the dataset files'
``domain_box`` constants, and ``isla_surface_shift_suv.yaml`` adds it to the
samples as their first transform. HiLift's far field: ``AddHemisphereBoundaries``
builds it from ``domain_hemisphere`` and each case's freestream, and
``isla_surface_highlift.yaml`` adds it the same way."""

import math
from pathlib import Path

import hydra
import pytest
import torch
from collate import build_collate_fn
from datasets import apply_model_config, build_dataset, load_dataset_config
from domain_transforms import (
    AddBoxBoundaries,
    AddHemisphereBoundaries,
    far_field_hemisphere,
    root_outline,
    symmetry_plane,
)
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from output_normalize import normalize_output_to_tensordict, resolve_output_layout

from physicsnemo.datapipes.protocols import DatasetBase
from physicsnemo.mesh import DomainMesh, Mesh

_RECIPE_ROOT = Path(__file__).resolve().parents[1]

#: SHIFT-SUV's CFD box and its pieces, as the dataset files store them.
SUV_BOX = [[-40.0, 80.0], [-20.0, 20.0], [-0.024, 19.976]]
SUV_FACES = {
    "inlet": ["x_min"],
    "outlet": ["x_max"],
    "floor": ["z_min"],
    "side_walls": ["y_min", "y_max"],
    "roof": ["z_max"],
}


def _suv_vehicle(n_cells: int = 30) -> Mesh:
    """A random vehicle surface with SHIFT-SUV's raw field names, inside the box."""
    g = torch.Generator().manual_seed(0)
    return Mesh(
        points=torch.rand(3 * n_cells, 3, generator=g) * torch.tensor([4.6, 2.0, 1.6])
        + torch.tensor([-0.8, -1.0, -0.0228]),
        cells=torch.arange(3 * n_cells).reshape(n_cells, 3),
        cell_data={
            "pressure_average": torch.randn(n_cells, generator=g) + 101325.0,
            "wall_shear_stress_average": torch.randn(n_cells, 3, generator=g),
        },
        global_data={"TimeValue": torch.tensor(0.0)},
    )


def test_add_box_boundaries_builds_the_closed_box_into_the_fluid():
    """On a bare surface the transform returns a DomainMesh with the surface as
    its interior and the six faces as the named boundaries: each a 20 x 20 grid
    (722 triangles) on its plane, every normal into the box, together covering
    the box's surface once."""
    vehicle = _suv_vehicle()
    out = AddBoxBoundaries(bounds=SUV_BOX, faces=SUV_FACES)(vehicle)
    assert isinstance(out, DomainMesh)
    assert torch.equal(out.interior.points, vehicle.points)
    assert torch.equal(out.global_data["TimeValue"], torch.tensor(0.0))
    assert set(out.boundary_names) == set(SUV_FACES)
    box = torch.tensor(SUV_BOX)
    centre = box.mean(dim=1)
    area = 0.0
    for name, faces in SUV_FACES.items():
        b = out.boundaries[name]
        assert b.n_cells == 722 * len(faces) and b.n_points == 400 * len(faces)
        for f in faces:
            axis, side = "xyz".index(f[0]), 0 if f.endswith("min") else 1
            assert int((b.points[:, axis] == box[axis, side]).sum()) == 400
        ### Into the box: each normal is its face's axis, signed toward the centre.
        inward = ((centre - b.cell_centroids) * b.cell_normals).sum(dim=1)
        assert bool((inward > 0).all())
        torch.testing.assert_close(
            b.cell_normals.abs().max(dim=1).values, torch.ones(b.n_cells)
        )
        assert bool((b.points >= box[:, 0]).all() and (b.points <= box[:, 1]).all())
        area += float(b.cell_areas.double().sum())
    ext = (box[:, 1] - box[:, 0]).double()
    total = 2 * float(ext[0] * ext[1] + ext[1] * ext[2] + ext[0] * ext[2])
    assert area == pytest.approx(total, rel=1e-6)
    inlet = out.boundaries["inlet"].points
    assert torch.equal(torch.unique(inlet[:, 1]), torch.linspace(-20.0, 20.0, 20))
    assert torch.equal(torch.unique(inlet[:, 2]), torch.linspace(-0.024, 19.976, 20))


def test_add_box_boundaries_on_a_domain_and_what_it_refuses():
    """On a DomainMesh the faces join its boundaries, built once and given the
    sample's dtype. A name it has, a face missing or held twice, and an empty
    box are refused."""
    t = AddBoxBoundaries(bounds=SUV_BOX, faces=SUV_FACES, n_per_side=(3, 4))
    vehicle = _suv_vehicle()
    domain = DomainMesh(
        interior=Mesh(points=vehicle.points[:0]), boundaries={"vehicle": vehicle}
    )
    both = t.apply_to_domain(domain)
    assert set(both.boundary_names) == {"vehicle", *SUV_FACES}
    assert both.boundaries["roof"].n_cells == 2 * 2 * 3
    assert torch.equal(both.boundaries["vehicle"].points, vehicle.points)
    roof = both.boundaries["roof"].points
    assert t(vehicle).boundaries["roof"].points.data_ptr() == roof.data_ptr()
    wide = t(vehicle.to(torch.float64)).boundaries["roof"]
    assert wide.points.dtype == torch.float64 and wide.cells.dtype == torch.long
    assert torch.equal(wide.points, roof.double())
    ### Each device and dtype gets its copy once, not one per sample.
    again = t(vehicle.to(torch.float64)).boundaries["roof"]
    assert again.points.data_ptr() == wide.points.data_ptr()
    ### ...but each sample's face meshes are its own: a field written into one
    ### sample's face does not reach the next sample.
    again.cell_data["tag"] = torch.ones(again.n_cells)
    assert "tag" not in t(vehicle.to(torch.float64)).boundaries["roof"].cell_data.keys()
    with pytest.raises(ValueError, match="exist already"):
        t.apply_to_domain(both)
    with pytest.raises(ValueError, match="exactly once"):
        AddBoxBoundaries(bounds=SUV_BOX, faces={**SUV_FACES, "roof": ["z_min"]})
    with pytest.raises(ValueError, match="exactly once"):
        AddBoxBoundaries(
            bounds=SUV_BOX, faces={k: v for k, v in SUV_FACES.items() if k != "roof"}
        )
    with pytest.raises(ValueError, match="min < max"):
        AddBoxBoundaries(bounds=[[0.0, 0.0], [0.0, 1.0], [0.0, 1.0]], faces=SUV_FACES)
    with pytest.raises(ValueError, match="must define domain_box"):
        AddBoxBoundaries(bounds=None, faces=None)


def _sample(ds_cfg, augment: bool = True) -> DomainMesh:
    dataset = build_dataset(ds_cfg, augment=augment, device=None, num_workers=1)
    try:
        dataset.set_generator(torch.Generator().manual_seed(0))
        domain, _ = dataset[0]
    finally:
        DatasetBase.close(dataset)
    return domain


@pytest.mark.parametrize("variant", ["estate", "fastback"])
def test_isla_shift_suv_config_moves_the_box_with_the_vehicle(tmp_path, variant):
    """isla_surface_shift_suv.yaml adds the dataset file's box as the first
    transform, before the dataset's own. Through the whole chain, augmentations
    included, the box undergoes the vehicle's rigid motion and scaling, and one
    ISLA forward reads it. Without the model config, the sample holds the same
    vehicle and nothing else (compared without the random draws, whose
    generators MeshDataset forks one per transform)."""
    vehicle = _suv_vehicle(n_cells=2000)
    source = DomainMesh(
        interior=Mesh(points=torch.zeros(0, 3)),
        boundaries={"vehicle": vehicle},
        global_data={
            "U_inf": torch.tensor([30.0, 0.0, 0.0]),
            "rho_inf": torch.tensor(1.225),
            "p_inf": torch.tensor(101325.0),
            "L_ref": torch.tensor(4.6),
        },
    )
    path = tmp_path / variant / "run_00001" / "domain.pdmsh"
    path.parent.mkdir(parents=True)
    source.save(path)
    dataset_name = f"shift_suv_{variant}_surface"
    plain = OmegaConf.merge(
        load_dataset_config(_RECIPE_ROOT / "datasets" / f"{dataset_name}.yaml"),
        {"dataset_paths": {"shift_suv": str(tmp_path)}, "sampling_resolution": 1500},
    )
    assert OmegaConf.to_container(plain.domain_box) == {
        "bounds": SUV_BOX,
        "faces": SUV_FACES,
    }
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        cfg = compose(
            config_name="train",
            overrides=["model=isla_surface_shift_suv", f"dataset={dataset_name}"],
        )
    ### The recipe config holds no box, so it resolves to null there.
    first = OmegaConf.to_container(cfg.dataset_prepend_transforms, resolve=True)
    assert first[0]["bounds"] is None

    adapted = apply_model_config(plain, cfg)
    box_cfg, *rest = OmegaConf.to_container(adapted.pipeline.transforms, resolve=True)
    assert box_cfg.pop("_target_").endswith(".AddBoxBoundaries")
    assert box_cfg == {"bounds": SUV_BOX, "faces": SUV_FACES}
    assert rest == OmegaConf.to_container(plain.pipeline.transforms, resolve=True)
    whole = {"sampling_resolution": 2000}  # no subsampling
    theirs = _sample(OmegaConf.merge(plain, whole), augment=False)
    ours = _sample(OmegaConf.merge(adapted, whole), augment=False)
    assert theirs.boundary_names == ["vehicle"]
    assert set(ours.boundary_names) == {"vehicle", *SUV_FACES}
    for a, b in (
        (ours.interior, theirs.interior),
        (ours.boundaries["vehicle"], theirs.boundaries["vehicle"]),
    ):
        assert torch.equal(a.points, b.points) and torch.equal(a.cells, b.cells)
        for data in ("point_data", "cell_data", "global_data"):
            ref = getattr(b, data)
            if data == "global_data":
                ### CenterMesh stores the center on what it centers: the vehicle
                ### Mesh, which keeps a copy, or here the DomainMesh the box made.
                ref = ref.exclude("center")
            assert set(getattr(a, data).keys()) == set(ref.keys())
            for k, v in ref.items():
                assert torch.equal(getattr(a, data)[k], v), (data, k)
    assert set(ours.global_data.keys()) == set(theirs.global_data.keys())
    for k, v in theirs.global_data.items():
        assert torch.equal(ours.global_data[k], v), k

    domain = _sample(adapted)
    assert set(domain.boundary_names) == {"vehicle", *SUV_FACES}
    out_vehicle = domain.boundaries["vehicle"]
    torch.testing.assert_close(domain.interior.points, out_vehicle.cell_centroids)

    box = AddBoxBoundaries(bounds=SUV_BOX, faces=SUV_FACES)(vehicle)
    names = sorted(SUV_FACES)
    for n in names:
        assert domain.boundaries[n].n_cells == box.boundaries[n].n_cells
    raw = torch.cat([box.boundaries[n].points for n in names]).double()
    out = torch.cat([domain.boundaries[n].points for n in names]).double()
    ### The similarity out = s R raw + t, fitted on the box (Kabsch with scale).
    rc, oc = raw - raw.mean(0), out - out.mean(0)
    u, sv, vt = torch.linalg.svd(rc.T @ oc)
    rot = (u @ vt).T
    scale = sv.sum() / rc.square().sum()
    shift = out.mean(0) - scale * raw.mean(0) @ rot.T
    torch.testing.assert_close(scale * raw @ rot.T + shift, out, atol=1e-4, rtol=0)
    torch.testing.assert_close(
        scale, torch.tensor(1 / 4.6, dtype=scale.dtype), atol=1e-6, rtol=0
    )  # 1 / L_ref
    mapped = scale * vehicle.points.double() @ rot.T + shift
    nearest = torch.cdist(out_vehicle.points.double(), mapped).min(dim=1).values
    assert nearest.max() < 1e-5

    targets = OmegaConf.to_container(plain.targets)
    collate = build_collate_fn(
        input_type="mesh",
        forward_kwargs_spec=OmegaConf.to_container(cfg.forward_kwargs, resolve=True),
        target_config=targets,
    )
    batch = collate([(domain, {})])
    small = OmegaConf.merge(
        cfg.model, {"hidden": 16, "n_layers": 1, "n_slices": 4, "compile_blocks": False}
    )
    model = hydra.utils.instantiate(small, _convert_="partial")
    with torch.no_grad():
        output = model(**batch["forward_kwargs"])
    pred = normalize_output_to_tensordict(
        output, targets, "mesh", targets=batch["targets"], **resolve_output_layout(cfg)
    )
    for name in targets:
        assert pred[name].shape == batch["targets"][name].shape
        assert bool(torch.isfinite(pred[name]).all())


#: HiLift's far-field radius, in inches, and a freestream at 10 degrees angle of attack.
HL_RADIUS = 24533.41796875
HL_U_INF = torch.tensor([2638.797, 0.0, 465.291])


def _hl_wing(n_cells: int = 30) -> Mesh:
    """A random wing surface with HiLift's raw field names, on the y >= 0 side."""
    g = torch.Generator().manual_seed(0)
    return Mesh(
        points=torch.rand(3 * n_cells, 3, generator=g)
        * torch.tensor([1500.0, 1160.0, 200.0]),
        cells=torch.arange(3 * n_cells).reshape(n_cells, 3),
        cell_data={
            "PROJ(AVG(P))": torch.rand(n_cells, generator=g) * 10.0 + 5.0,
            "PROJ(AVG(T))": torch.rand(n_cells, generator=g) + 518.0,
            "PROJ(AVG(RHO))": torch.rand(n_cells, generator=g) * 1e-4 + 2e-3,
            "PROJ(AVG(U))": torch.randn(n_cells, 3, generator=g),
            "AVG(TAU_WALL)": torch.randn(n_cells, 3, generator=g) * 1e-3,
        },
        global_data={
            "U_inf": HL_U_INF,
            "p_inf": torch.tensor(14.7),
            "rho_inf": torch.tensor(2.3e-3),
            "T_inf": torch.tensor(518.67),
            "L_ref": torch.tensor(275.8),
        },
    )


def test_add_hemisphere_boundaries_builds_the_far_field_into_the_fluid():
    """On a bare surface the transform returns a DomainMesh with the surface as
    its interior and the far field as `inlet` and `outlet`: together the
    hemisphere's cells once each, on the half-sphere y >= 0 of the radius with
    its equator on y = 0, every normal toward the centre (into the fluid). The
    inlet is the half upstream of the case's freestream."""
    wing = _hl_wing()
    out = AddHemisphereBoundaries(radius=HL_RADIUS)(wing)
    assert isinstance(out, DomainMesh)
    assert torch.equal(out.interior.points, wing.points)
    assert set(out.boundary_names) == {"inlet", "outlet"}
    inlet, outlet = out.boundaries["inlet"], out.boundaries["outlet"]
    assert torch.equal(inlet.points, outlet.points)
    points = inlet.points.double()
    assert points.shape == (1 + 31 * 64, 3)
    torch.testing.assert_close(
        points.norm(dim=1),
        torch.full((points.shape[0],), HL_RADIUS).double(),
        rtol=1e-6,
        atol=0.0,
    )
    assert bool((points[:, 1] >= 0).all())
    assert int((points[:, 1] == 0).sum()) == 64  # the equator
    cells = torch.cat([inlet.cells, outlet.cells])
    assert cells.shape == (64 + 2 * 64 * 30, 3)
    assert torch.unique(cells.sort(dim=1).values, dim=0).shape == cells.shape
    ### The cells close the hemisphere: every edge is shared by two cells but
    ### the equator's 64, which lie on y = 0.
    edges = torch.cat([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]])
    edges, counts = torch.unique(edges.sort(dim=1).values, dim=0, return_counts=True)
    assert set(counts.tolist()) == {1, 2}
    assert bool((points[edges[counts == 1]][..., 1] == 0).all())
    assert int((counts == 1).sum()) == 64
    area = sum(float(b.cell_areas.double().sum()) for b in (inlet, outlet))
    assert area == pytest.approx(2 * math.pi * HL_RADIUS**2, rel=2e-3)
    for b in (inlet, outlet):
        into_fluid = -(b.cell_centroids * b.cell_normals).sum(dim=1)
        assert bool((into_fluid > 0).all())
    along = HL_U_INF / HL_U_INF.norm()
    assert bool((inlet.cell_centroids @ along <= 0).all())
    assert bool((outlet.cell_centroids @ along > 0).all())
    ### Rotated with the freestream, the split follows it.
    flipped = AddHemisphereBoundaries(radius=HL_RADIUS)(
        wing.with_data(global_data={"U_inf": -HL_U_INF})
    )
    assert torch.equal(flipped.boundaries["inlet"].cells, outlet.cells)


def test_add_hemisphere_boundaries_on_a_domain_and_what_it_refuses():
    """On a DomainMesh the far field joins its boundaries, read from the
    domain's U_inf, on the sample's dtype and built once per dtype. A name it
    has, an unset, non-positive or infinite radius, an odd theta_resolution, and a
    missing, misshapen, zero, non-finite or sideslipping U_inf are refused."""
    t = AddHemisphereBoundaries(radius=10.0, theta_resolution=8, phi_resolution=4)
    wing = _hl_wing().to(torch.float64)
    domain = DomainMesh(
        interior=Mesh(points=wing.points[:0]),
        boundaries={"vehicle": wing},
        global_data={"U_inf": HL_U_INF.double()},
    )
    both = t.apply_to_domain(domain)
    assert set(both.boundary_names) == {"vehicle", "inlet", "outlet"}
    assert both.boundaries["inlet"].points.dtype == torch.float64
    assert both.boundaries["inlet"].n_cells + both.boundaries["outlet"].n_cells == 8 * 5
    assert torch.equal(both.boundaries["vehicle"].points, wing.points)
    again = t.apply_to_domain(domain).boundaries["inlet"].points
    assert again.data_ptr() == both.boundaries["inlet"].points.data_ptr()
    with pytest.raises(ValueError, match="exist already"):
        t.apply_to_domain(both)
    with pytest.raises(ValueError, match="must define domain_hemisphere"):
        AddHemisphereBoundaries(radius=None)
    for radius in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must be finite and > 0"):
            AddHemisphereBoundaries(radius=radius)
    with pytest.raises(ValueError, match="must be even"):
        AddHemisphereBoundaries(radius=10.0, theta_resolution=9)
    with pytest.raises(ValueError, match="needs global_data"):
        t(Mesh(points=wing.points, cells=wing.cells))
    with pytest.raises(ValueError, match="needs global_data"):
        t(wing.with_data(global_data={"U_inf": torch.ones(2)}))
    ### Checked on the device without a host sync: on CPU the assert raises.
    for bad in ([0.0, 0.0, 0.0], [float("nan"), 0.0, 1.0], [1.0, 1e-3, 0.0]):
        with pytest.raises(RuntimeError, match="finite, nonzero and in y = 0"):
            t(wing.with_data(global_data={"U_inf": torch.tensor(bad)}))


@pytest.mark.parametrize(("theta", "phi"), [(64, 32), (8, 4), (16, 9)])
def test_add_hemisphere_boundaries_splits_in_halves_upstream(theta, phi):
    """For every freestream in the plane y = 0, the inlet holds half of the
    cells, all upstream (dot(centroid, U_inf) <= 0), and the outlet the other
    half: the split has fixed shapes."""
    t = AddHemisphereBoundaries(
        radius=HL_RADIUS, theta_resolution=theta, phi_resolution=phi
    )
    wing = _hl_wing()
    n_cells = theta + 2 * theta * (phi - 2)
    for k in range(72):
        angle = 2 * math.pi * k / 72
        u_inf = torch.tensor([math.cos(angle), 0.0, math.sin(angle)]) * 2680.0
        out = t(wing.with_data(global_data={"U_inf": u_inf}))
        inlet, outlet = out.boundaries["inlet"], out.boundaries["outlet"]
        assert inlet.n_cells == outlet.n_cells == n_cells // 2
        cells = torch.cat([inlet.cells, outlet.cells]).sort(dim=1).values
        assert torch.unique(cells, dim=0).shape == (n_cells, 3)
        assert bool((inlet.cell_centroids @ u_inf <= 0).all()), k


def test_isla_highlift_config_moves_the_far_field_with_the_wing(tmp_path):
    """isla_surface_highlift.yaml adds the dataset file's far field as the first
    transform, before the dataset's own, and reads the stored symmetry plane.
    Through the whole chain, augmentations included, both undergo the wing's
    rigid motion and scaling, the plane's rim stays on the far field's equator,
    the inlet stays upstream of the rotated freestream, and one ISLA forward
    reads them. Without the model config, the sample holds the same wing and
    nothing else (compared without the random draws)."""
    wing = _hl_wing(n_cells=2000)
    source = DomainMesh(
        interior=Mesh(points=torch.zeros(0, 3)),
        boundaries={
            "vehicle": Mesh(
                points=wing.points, cells=wing.cells, cell_data=wing.cell_data
            )
        },
        global_data=wing.global_data,
    )
    path = tmp_path / "geo_LHC001_AoA_10" / "domain_LHC001_AoA_10.pdmsh"
    path.parent.mkdir(parents=True)
    source.save(path)
    ### The plane as tools/build_symmetry_plane.py writes it, here around a
    ### dome's root, since the random wing has none.
    plane = symmetry_plane(
        far_field_hemisphere(HL_RADIUS), root_outline(far_field_hemisphere(300.0))
    )
    plane.save(path / "_tensordict" / "boundaries" / "symmetry")
    plain = OmegaConf.merge(
        load_dataset_config(_RECIPE_ROOT / "datasets" / "highlift_surface.yaml"),
        {
            "dataset_paths": {"highlift_aero_ml": str(tmp_path)},
            "sampling_resolution": 2000,
        },
    )
    assert OmegaConf.to_container(plain.domain_hemisphere) == {
        "radius": HL_RADIUS,
        "theta_resolution": 64,
        "phi_resolution": 32,
    }
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        cfg = compose(
            config_name="train",
            overrides=["model=isla_surface_highlift", "dataset=highlift_surface"],
        )
    ### The recipe config holds no hemisphere, so it resolves to null there.
    first = OmegaConf.to_container(cfg.dataset_prepend_transforms, resolve=True)
    assert first[0]["radius"] is None

    adapted = apply_model_config(plain, cfg)
    far_cfg, *rest = OmegaConf.to_container(adapted.pipeline.transforms, resolve=True)
    assert far_cfg.pop("_target_").endswith(".AddHemisphereBoundaries")
    assert far_cfg == OmegaConf.to_container(plain.domain_hemisphere)
    *own, flip = rest
    assert own == OmegaConf.to_container(plain.pipeline.transforms, resolve=True)
    assert flip["_target_"].endswith(".FlipBoundaryOrientation")
    assert adapted.surface_normals_point == "outward"
    ### The other models' samples hold the wing alone, as before; this model's
    ### hold the same wing, reversed, beside the far field.
    theirs = _sample(plain, augment=False)
    ours = _sample(adapted, augment=False)
    assert theirs.boundary_names == ["vehicle"]
    assert set(ours.boundary_names) == {"vehicle", "inlet", "outlet", "symmetry"}
    assert torch.equal(ours.interior.points, theirs.interior.points)
    for k, v in theirs.interior.point_data.items():
        assert torch.equal(ours.interior.point_data[k], v), k
    a, b = ours.boundaries["vehicle"], theirs.boundaries["vehicle"]
    assert torch.equal(a.points, b.points)
    assert torch.equal(a.cells, b.cells[:, [0, 2, 1]])
    assert torch.equal(a.cell_data["normals"], -b.cell_data["normals"])
    for k, v in b.cell_data.exclude("normals").items():
        assert torch.equal(a.cell_data[k], v), k
    for k, v in theirs.global_data.items():
        assert torch.equal(ours.global_data[k], v), k

    domain = _sample(adapted)
    out_wing = domain.boundaries["vehicle"]
    raw = AddHemisphereBoundaries(radius=HL_RADIUS)(wing)
    names = ["inlet", "outlet"]
    for n in names:
        assert domain.boundaries[n].n_cells == raw.boundaries[n].n_cells
    out_plane = domain.boundaries["symmetry"]
    assert torch.equal(out_plane.cells, plane.cells)
    src = torch.cat([*(raw.boundaries[n].points for n in names), plane.points])
    out = torch.cat([*(domain.boundaries[n].points for n in names), out_plane.points])
    src, out = src.double(), out.double()
    ### The similarity out = s R src + t, fitted on the far field (Kabsch with scale).
    rc, oc = src - src.mean(0), out - out.mean(0)
    u, sv, vt = torch.linalg.svd(rc.T @ oc)
    rot = (u @ vt).T
    scale = sv.sum() / rc.square().sum()
    shift = out.mean(0) - scale * src.mean(0) @ rot.T
    torch.testing.assert_close(scale * src @ rot.T + shift, out, atol=1e-3, rtol=0)
    torch.testing.assert_close(
        scale, torch.tensor(1 / 275.8, dtype=scale.dtype), rtol=1e-5, atol=0
    )  # 1 / L_ref
    mapped = scale * wing.points.double() @ rot.T + shift
    nearest = torch.cdist(out_wing.points.double(), mapped).min(dim=1).values
    assert nearest.max() < 1e-4
    ### The plane's rim is the far field's equator, point for point.
    equator = domain.boundaries["inlet"].points[
        raw.boundaries["inlet"].points[:, 1] == 0
    ]
    rim = out_plane.points[: equator.shape[0]]
    assert torch.equal(rim, equator)
    ### The freestream turned with the far field, so the inlet is still upstream.
    centre = shift.to(out.dtype)
    along = domain.global_data["U_inf"].double()
    upstream = (domain.boundaries["inlet"].cell_centroids.double() - centre) @ along
    assert bool((upstream <= 0).all())
    torch.testing.assert_close(along, rot @ HL_U_INF.double(), rtol=1e-5, atol=0)

    targets = OmegaConf.to_container(plain.targets)
    collate = build_collate_fn(
        input_type="mesh",
        forward_kwargs_spec=OmegaConf.to_container(cfg.forward_kwargs, resolve=True),
        target_config=targets,
    )
    batch = collate([(domain, {})])
    ### Rotation, translation and scaling keep each triangle's vertex order, so
    ### ISLA reads each far-field half's own cells, under its own name.
    for name in names:
        mesh = batch["forward_kwargs"]["boundary_meshes"][name]
        assert torch.equal(mesh.cells, raw.boundaries[name].cells), name
    small = OmegaConf.merge(
        cfg.model, {"hidden": 16, "n_layers": 1, "n_slices": 4, "compile_blocks": False}
    )
    model = hydra.utils.instantiate(small, _convert_="partial")
    with torch.no_grad():
        output = model(**batch["forward_kwargs"])
    pred = normalize_output_to_tensordict(
        output, targets, "mesh", targets=batch["targets"], **resolve_output_layout(cfg)
    )
    for name in targets:
        assert pred[name].shape == batch["targets"][name].shape
        assert bool(torch.isfinite(pred[name]).all())
