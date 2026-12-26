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

"""The posed evaluation of the README: ``FixedRandomPose`` turns each case by a
rotation keyed by the case's name, which the readers store on request."""

import shlex
from pathlib import Path
from types import SimpleNamespace

import hydra
import pytest
import torch
from collate import build_collate_fn
from datasets import apply_model_config, build_dataset, load_dataset_config
from domain_transforms import FixedRandomPose
from hydra import compose, initialize_config_dir
from infer import resolve_checkpoint_path
from merge_global_data import (
    CASE_NAME,
    CaseNameDomainMeshReader,
    MeshReaderWithGlobalData,
)
from omegaconf import OmegaConf
from output_normalize import normalize_output_to_tensordict, resolve_output_layout
from tensordict import TensorDict
from torch.utils.data.distributed import DistributedSampler

from physicsnemo.datapipes.protocols import DatasetBase
from physicsnemo.mesh import DomainMesh, Mesh

_RECIPE_ROOT = Path(__file__).resolve().parents[1]
CASES = ("run_1", "run_2", "run_3", "run_4")
FREESTREAM = {"rho_inf": 1.2, "p_inf": 0.0, "L_ref": 4.0}


def _readme_overrides(model: str | None = None, dataset: str | None = None):
    """The overrides of the README's posed `infer.py` command, with another
    model and dataset when given."""
    text = (_RECIPE_ROOT / "README.md").read_text()
    block = text.split("### Posed evaluation", 1)[1].split("```bash\n", 1)[1]
    command = block.split("```", 1)[0].replace("<the trained run_id>", "posed")
    args = shlex.split(command.replace("\\\n", " "))
    assert args[:2] == ["python", "src/infer.py"]
    swap = {"model": model, "dataset": dataset}
    return [
        f"{a.split('=')[0]}={swap[a.split('=')[0]]}"
        if a.split("=")[0] in swap and swap[a.split("=")[0]]
        else a
        for a in args[2:]
    ]


def _compose(overrides: list[str]):
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        return compose(config_name="infer", overrides=overrides)


def _write_surface_case(path: Path, seed: int, names=("pMeanTrim", "wss")) -> None:
    """One case file with a vehicle of random triangles, DrivAerML's tunnel
    boundaries as squares, and a freestream."""
    g = torch.Generator().manual_seed(seed)
    n = 40
    vehicle = Mesh(
        points=torch.randn(3 * n, 3, generator=g),
        cells=torch.arange(3 * n).reshape(n, 3),
        cell_data={
            names[0]: torch.randn(n, generator=g),
            names[1]: torch.randn(n, 3, generator=g),
        },
        global_data={"TimeValue": torch.tensor(0.0)},
    )
    case = DomainMesh(
        interior=Mesh(points=torch.zeros(0, 3)),
        boundaries={
            "vehicle": vehicle,
            **{
                name: Mesh(
                    points=torch.randn(4, 3, generator=g) * 5.0,
                    cells=torch.tensor([[0, 1, 2], [0, 2, 3]]),
                )
                for name in ("inlet", "no_slip", "outlet", "slip")
            },
        },
        global_data={
            "U_inf": torch.randn(3, generator=g) + torch.tensor([30.0, 0.0, 0.0]),
            **{k: torch.tensor(v) for k, v in FREESTREAM.items()},
        },
    )
    path.parent.mkdir(parents=True)
    case.save(path)


@pytest.fixture(scope="module")
def drivaer_root(tmp_path_factory) -> Path:
    """Four DrivAerML-shaped surface cases."""
    root = tmp_path_factory.mktemp("drivaer_ml")
    for seed, name in enumerate(CASES):
        _write_surface_case(
            root / name / "domain.pdmsh",
            seed,
            names=("pMeanTrim", "wallShearStressMeanTrim"),
        )
    return root


def _surface_config(root: Path, recipe_cfg=None):
    ds = load_dataset_config(_RECIPE_ROOT / "datasets" / "drivaer_ml_surface.yaml")
    if recipe_cfg is not None:
        ds = apply_model_config(ds, recipe_cfg)
    return OmegaConf.merge(
        ds, {"dataset_paths": {"drivaer_ml": str(root)}, "sampling_resolution": 10**6}
    )


def _read(ds_cfg, indices=None, seed: int = 0, epoch: int = 0) -> dict[str, DomainMesh]:
    """The samples at ``indices`` (every one by default), by case name."""
    dataset = build_dataset(ds_cfg, augment=False, device=None, num_workers=1)
    try:
        dataset.set_generator(torch.Generator().manual_seed(seed))
        dataset.set_epoch(epoch)
        root = Path(str(ds_cfg.train_datadir))
        out = {}
        for i in range(len(dataset)) if indices is None else indices:
            sample, metadata = dataset[i]
            out[Path(metadata["source_path"]).relative_to(root).parts[0]] = sample
        return out
    finally:
        DatasetBase.close(dataset)


def _fit_rotation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The matrix R with ``b = a @ R.T``, fitted by least squares."""
    return torch.linalg.lstsq(a.double(), b.double()).solution.T


def test_each_case_keeps_its_pose_across_reads_epochs_shuffles_and_ranks(
    drivaer_root,
):
    """A case's posed sample is bit for bit the same whatever the order it is
    read in, the generator seed, the epoch, and the rank that reads it."""
    posed = _surface_config(drivaer_root, _compose(_readme_overrides()))
    first = _read(posed)
    assert sorted(first) == list(CASES)
    again = _read(posed, indices=[3, 1, 0, 2], seed=7, epoch=5)
    by_rank = {}
    for rank in range(2):
        sampler = DistributedSampler(
            range(len(CASES)), num_replicas=2, rank=rank, shuffle=True, seed=3
        )
        by_rank.update(_read(posed, indices=list(sampler), seed=rank, epoch=1))
    plain = _read(_surface_config(drivaer_root))
    salted = [o.replace("{_target_", "{salt: 1, _target_") for o in _readme_overrides()]
    resalted = _read(_surface_config(drivaer_root, _compose(salted)))
    rotations = []
    for name in CASES:
        for other in (again[name], by_rank[name]):
            assert torch.equal(other.interior.points, first[name].interior.points)
            assert torch.equal(
                other.boundaries["vehicle"].cell_data["normals"],
                first[name].boundaries["vehicle"].cell_data["normals"],
            )
        rotations.append(
            _fit_rotation(plain[name].interior.points, first[name].interior.points)
        )
        ### Another salt draws another pose for every case.
        assert not torch.allclose(
            _fit_rotation(plain[name].interior.points, resalted[name].interior.points),
            rotations[-1],
            atol=1e-2,
        )
    ### Each case has a pose of its own, and none is the stored one.
    for i, r in enumerate(rotations):
        assert not torch.allclose(r, torch.eye(3, dtype=r.dtype), atol=1e-2)
        for s in rotations[i + 1 :]:
            assert not torch.allclose(r, s, atol=1e-2)


def test_vectors_turn_with_the_points_and_scalars_do_not(drivaer_root):
    """Against the unposed sample: positions, normals, the wall shear and
    ``U_inf`` turn by one rotation, the pressure and the freestream scalars
    stay, and the case name does not reach the sample."""
    plain = _read(_surface_config(drivaer_root))["run_2"]
    posed = _read(_surface_config(drivaer_root, _compose(_readme_overrides())))
    posed = posed["run_2"]
    rot = _fit_rotation(plain.interior.points, posed.interior.points)
    torch.testing.assert_close(
        rot @ rot.T, torch.eye(3, dtype=rot.dtype), atol=1e-5, rtol=0
    )
    assert float(torch.linalg.det(rot)) == pytest.approx(1.0)
    rot = rot.float()

    def turned(a, b):
        torch.testing.assert_close(b, a @ rot.T, atol=1e-5, rtol=1e-5)

    turned(plain.interior.points, posed.interior.points)
    turned(plain.interior.point_data["wss"], posed.interior.point_data["wss"])
    vp, vq = plain.boundaries["vehicle"], posed.boundaries["vehicle"]
    turned(vp.points, vq.points)
    turned(vp.cell_data["normals"], vq.cell_data["normals"])
    turned(plain.global_data["U_inf"], posed.global_data["U_inf"])
    turned(plain.global_data["center"], posed.global_data["center"])
    torch.testing.assert_close(
        posed.interior.point_data["pressure"], plain.interior.point_data["pressure"]
    )
    for key in FREESTREAM:
        assert torch.equal(posed.global_data[key], plain.global_data[key])
    for gd in (posed.global_data, posed.interior.global_data, vq.global_data):
        assert CASE_NAME not in gd.keys()


def test_the_two_readers_give_a_case_one_pose(drivaer_root):
    """The surface reader reads a path below the case file, and the domain reader
    the file itself: both store the same name, so the vehicle takes one pose."""
    surface, _ = MeshReaderWithGlobalData(
        drivaer_root,
        pattern="run_*/*.pdmsh/_tensordict/boundaries/vehicle",
        store_case_name=True,
    )[0]
    domain, _ = CaseNameDomainMeshReader(drivaer_root, pattern="run_*/*.pdmsh")[0]
    assert surface.global_data[CASE_NAME] == domain.global_data[CASE_NAME] == "run_1"
    pose = FixedRandomPose()
    vehicle = pose.apply_to_domain(domain).boundaries["vehicle"]
    assert torch.equal(pose(surface).points, vehicle.points)


def test_a_sample_without_its_case_name_is_refused(drivaer_root):
    """Without the reader's case name there is no pose to draw: the transform
    refuses the sample, as a Mesh, as a DomainMesh, and through a dataset."""
    mesh = Mesh(points=torch.randn(4, 3))
    with pytest.raises(KeyError, match="store_case_name"):
        FixedRandomPose()(mesh)
    with pytest.raises(KeyError, match="CaseNameDomainMeshReader"):
        FixedRandomPose().apply_to_domain(DomainMesh(interior=mesh))
    overrides = [o for o in _readme_overrides() if "store_case_name" not in o]
    unnamed = _surface_config(drivaer_root, _compose(overrides))
    with pytest.raises(KeyError, match="holds no 'case_name'"):
        _read(unnamed, indices=[0])


def test_the_readers_refuse_the_case_name_with_domain_parallelism(drivaer_root):
    """A sharded read keeps only tensors, so it would drop the case name: both
    readers refuse that pairing when they are built, not at the first sample."""
    sharded = dict(domain_parallel={}, device_mesh=SimpleNamespace(ndim=1))
    surface = dict(pattern="run_*/*.pdmsh/_tensordict/boundaries/vehicle", **sharded)
    MeshReaderWithGlobalData(drivaer_root, **surface)  # allowed without the name
    with pytest.raises(ValueError, match="store_case_name is not supported"):
        MeshReaderWithGlobalData(drivaer_root, store_case_name=True, **surface)
    CaseNameDomainMeshReader(drivaer_root)  # allowed without domain parallelism
    with pytest.raises(ValueError, match="not supported with domain parallelism"):
        CaseNameDomainMeshReader(drivaer_root, **sharded)


def test_the_pose_reads_no_value_off_the_device():
    """The pose comes from the host string alone: on the ``meta`` device, whose
    tensors hold no values to read, the transform runs as on the CPU. With
    ``meta`` as the default device, it still draws the CPU pose."""
    gd = {"U_inf": torch.tensor([30.0, 1.0, 0.0])}
    mesh = Mesh(points=torch.randn(9, 3), cells=torch.arange(9).reshape(3, 3))
    mesh = mesh.with_data(global_data=TensorDict(gd, batch_size=[]))
    mesh.global_data.set_non_tensor(CASE_NAME, "run_1")
    t = FixedRandomPose(transform_global_data=True)
    for sample in (mesh, DomainMesh(interior=mesh, global_data=mesh.global_data)):
        out = (t if isinstance(sample, Mesh) else t.apply_to_domain)(sample.to("meta"))
        assert out.global_data["U_inf"].device.type == "meta"
        assert CASE_NAME not in out.global_data.keys()
    ### Nor do the draws follow the default device: with ``meta`` as the
    ### default, a CPU mesh takes its CPU pose in both rotation modes.
    for axis in (None, "z"):
        t = FixedRandomPose(axis=axis)
        expected = t(mesh).points
        with torch.device("meta"):
            assert torch.equal(t(mesh).points, expected)


def test_the_domain_mesh_reader_path_turns_an_airfrans_case_in_its_plane(tmp_path):
    """airfrans_volume.yaml, read by CaseNameDomainMeshReader and posed about
    ``z``: the interior, both curves, the velocity, the SDF normals and the
    freestream directions turn in the plane z = 0, the scalars stay, and the
    pose is the same on another read."""
    g = torch.Generator().manual_seed(0)
    n = 50
    curve = Mesh(
        points=torch.cat([torch.randn(8, 2, generator=g), torch.zeros(8, 1)], 1),
        cells=torch.stack([torch.arange(8), (torch.arange(8) + 1) % 8], 1),
    )
    u = torch.tensor([29.0, 3.0, 0.0])

    def planar(*shape):
        return torch.cat([torch.randn(*shape, 2, generator=g), torch.zeros(n, 1)], 1)

    case = DomainMesh(
        interior=Mesh(
            points=planar(n),
            point_data={
                "velocity": planar(n),
                "pressure": torch.randn(n, generator=g),
                "nut": torch.rand(n, generator=g),
                "sdf": torch.rand(n, generator=g),
                "sdf_normals": planar(n),
            },
        ),
        boundaries={"airfoil": curve, "freestream": curve.scale(20.0)},
        global_data={
            "U_inf": u,
            "U_inf_dir": u / u.norm(),
            "U_inf_mag": u.norm(),
            "rho_inf": torch.tensor(1.0),
            "p_inf": torch.tensor(0.0),
            "nu": torch.tensor(1.56e-5),
            "L_ref": torch.tensor(1.0),
            "Re": u.norm() / 1.56e-5,
        },
    )
    (tmp_path / "airFoil2D_SST_1").mkdir()
    case.save(tmp_path / "airFoil2D_SST_1" / "airFoil2D_SST_1.pdmsh")
    recipe = OmegaConf.create(
        {
            "dataset_reader_overrides": {"_target_": "${dp:CaseNameDomainMeshReader}"},
            "dataset_protocol_transforms": [
                {
                    "_target_": "${dp:FixedRandomPose}",
                    "axis": "z",
                    "transform_point_data": True,
                    "transform_global_data": True,
                }
            ],
        }
    )
    ds = load_dataset_config(_RECIPE_ROOT / "datasets" / "airfrans_volume.yaml")
    ds = OmegaConf.merge(
        ds, {"train_datadir": str(tmp_path), "sampling_resolution": 10**6}
    )
    plain = _read(ds)["airFoil2D_SST_1"]
    posed = _read(apply_model_config(ds, recipe))["airFoil2D_SST_1"]
    again = _read(apply_model_config(ds, recipe), seed=4)["airFoil2D_SST_1"]
    assert torch.equal(again.interior.points, posed.interior.points)
    rot = _fit_rotation(plain.interior.points[:, :2], posed.interior.points[:, :2])
    torch.testing.assert_close(
        rot @ rot.T, torch.eye(2, dtype=rot.dtype), atol=1e-5, rtol=0
    )
    full = torch.eye(3)
    full[:2, :2] = rot.float()
    assert not torch.allclose(full, torch.eye(3), atol=1e-2)

    def turned(a, b):
        torch.testing.assert_close(b, a @ full.T, atol=1e-5, rtol=1e-5)

    for mesh_p, mesh_q in [
        (plain.interior, posed.interior),
        *((plain.boundaries[k], posed.boundaries[k]) for k in plain.boundary_names),
    ]:
        turned(mesh_p.points, mesh_q.points)
    for key in ("velocity", "sdf_normals"):
        turned(plain.interior.point_data[key], posed.interior.point_data[key])
    for key in ("U_inf", "U_inf_dir"):
        turned(plain.global_data[key], posed.global_data[key])
    ### Equal up to rounding: the pressure scale |U_inf| is the rotated vector's.
    for key in ("pressure", "nut", "sdf"):
        torch.testing.assert_close(
            posed.interior.point_data[key], plain.interior.point_data[key]
        )
    for key in ("U_inf_mag", "rho_inf", "nu", "Re"):
        assert torch.equal(posed.global_data[key], plain.global_data[key])
    assert CASE_NAME not in posed.global_data.keys()


def test_the_readme_command_writes_apart_from_the_baseline():
    """The posed command writes its predictions and metrics.jsonl under an
    output_dir of its own, so the unposed run's stay, and it loads the same
    checkpoint."""
    posed = _readme_overrides()
    baseline = [o for o in posed if not o.startswith(("+", "output_dir="))]
    posed, baseline = _compose(posed), _compose(baseline)
    assert posed.output_dir != baseline.output_dir
    assert resolve_checkpoint_path(posed) == resolve_checkpoint_path(baseline)


#: Sizes at which each model's forward runs in seconds on CPU.
_SMALL = {
    "geotransolver_surface": {
        "n_layers": 1,
        "n_hidden": 16,
        "slice_num": 4,
        "n_head": 2,
        "include_local_features": False,
    },
}
_SMALL["isla_surface"] = _SMALL["isla_surface_shift_suv"] = {
    "hidden": 16,
    "n_layers": 1,
    "n_slices": 4,
    "compile_blocks": False,
}


@pytest.mark.parametrize(
    "model,dataset",
    [
        (None, None),
        ("isla_surface_shift_suv", "shift_suv_estate_surface"),
        ("isla_surface", "drivaer_ml_surface"),
    ],
    ids=["readme", "shift_suv_box", "drivaer_ml_tunnel"],
)
def test_the_readme_command_composes_and_runs_one_forward(tmp_path, model, dataset):
    """The README's command, and the same with models whose configs prepend a
    step of their own (SHIFT-SUV's box) or override the reader (DrivAerML's
    tunnel): the model's steps and reader settings stay, the pose follows the
    prepended steps, the boundaries turn with the vehicle, and one forward
    runs."""
    overrides = _readme_overrides(model, dataset)
    cfg = _compose([*overrides, "+out_dim=4"])
    model, dataset = (
        next(a.split("=")[1] for a in overrides if a.startswith(f"{k}="))
        for k in ("model", "dataset")
    )
    plain = load_dataset_config(_RECIPE_ROOT / "datasets" / f"{dataset}.yaml")
    if dataset == "drivaer_ml_surface":
        _write_surface_case(
            tmp_path / "run_1" / "domain.pdmsh",
            0,
            names=("pMeanTrim", "wallShearStressMeanTrim"),
        )
    else:
        _write_surface_case(
            tmp_path / "estate" / "run_1" / "domain.pdmsh",
            0,
            names=("pressure_average", "wall_shear_stress_average"),
        )
    paths = {
        "dataset_paths": {"drivaer_ml": str(tmp_path), "shift_suv": str(tmp_path)},
        "sampling_resolution": 10**6,
    }
    posed = ("store_case_name", "dataset_protocol_transforms")
    unposed_cfg = _compose(
        [o for o in overrides if not any(k in o for k in posed)] + ["+out_dim=4"]
    )
    adapted = OmegaConf.merge(apply_model_config(plain, cfg), paths)
    unposed = OmegaConf.merge(apply_model_config(plain, unposed_cfg), paths)
    steps = [t["_target_"] for t in adapted.pipeline.transforms]
    theirs = [t["_target_"] for t in unposed.pipeline.transforms]
    n = len(OmegaConf.select(cfg, "dataset_prepend_transforms") or [])
    assert n == (model == "isla_surface_shift_suv")
    assert steps == [*theirs[:n], "domain_transforms.FixedRandomPose", *theirs[n:]]
    reader = OmegaConf.to_container(adapted.pipeline.reader)
    assert reader.pop("store_case_name") is True
    assert reader == OmegaConf.to_container(unposed.pipeline.reader)
    domain = _read(adapted)["run_1"]
    reference = _read(unposed)["run_1"]
    rot = _fit_rotation(reference.interior.points, domain.interior.points).float()
    for name in reference.boundary_names:
        torch.testing.assert_close(
            domain.boundaries[name].points,
            reference.boundaries[name].points @ rot.T,
            atol=1e-4,
            rtol=1e-4,
        )

    targets = OmegaConf.to_container(plain.targets)
    collate = build_collate_fn(
        input_type=cfg.input_type,
        forward_kwargs_spec=OmegaConf.to_container(cfg.forward_kwargs, resolve=True),
        target_config=targets,
    )
    batch = collate([(domain, {})])
    small = OmegaConf.merge(cfg.model, _SMALL[model])
    net = hydra.utils.instantiate(small, _convert_="partial")
    with torch.no_grad():
        output = net(**batch["forward_kwargs"])
    pred = normalize_output_to_tensordict(
        output,
        targets,
        cfg.output_type,
        targets=batch["targets"],
        **resolve_output_layout(cfg),
    )
    for name in targets:
        assert pred[name].shape == batch["targets"][name].shape
        assert bool(torch.isfinite(pred[name]).all())
