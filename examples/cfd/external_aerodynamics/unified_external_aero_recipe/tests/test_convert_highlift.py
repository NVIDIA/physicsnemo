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

"""Round trip of ``tools/convert_highlift.py`` on a synthetic HiLiftAeroML download.

Each case's wall is a prism open at the symmetry plane ``y = 0``, made of
triangles, quads and a polygon that VTK cannot split, all wound with their
normals into the body, as the release's half model is.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tarfile
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
from collate import build_collate_fn
from datasets import apply_model_config, build_dataset, load_dataset_config
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from physicsnemo.datapipes.protocols import DatasetBase
from physicsnemo.mesh import DomainMesh

pv = pytest.importorskip("pyvista")

_RECIPE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_RECIPE_ROOT / "tools"))
import convert_highlift  # noqa: E402

### One case ships the archive, as the download does; the other the unpacked VTU.
CASES = {"geo_LHC001_AoA_8": True, "geo_LHC002_AoA_12": False}
FACE = np.array(
    [
        [0.0, 0.0, 0.0003],
        [0.25, -0.0001, -0.0013],
        [0.5, 0.0001, 0.0009],
        [0.75, 0.0001, 0.0004],
        [1.0, 0.0, -0.0005],
        [1.0, 1.0, 0.0006],
        [0.0, 1.0, 0.0004],
    ]
)
CENTER = np.array([0.5, 0.5, 0.5])
K = 10  # cells drawn per sample, of 21
REF = {"uRef": 2679.5, "qRef": 4.9, "chordRef": 275.8}

### The release's scalar surface fields, which the converter must keep.
SCALARS = (
    "PROJ(AVG(P))",
    "PROJ(AVG(T))",
    "PROJ(AVG(RHO))",
    "PROJ(RMS(P))",
    "PROJ(RMS(T))",
)
### Linear fields, so that each triangle's vertex mean is the field at its centroid.
G = np.random.default_rng(0).normal(size=(11, 4))
COMPONENTS = {
    **{name: G[i : i + 1] for i, name in enumerate(SCALARS)},
    "PROJ(AVG(U))": G[5:8],
    **{f"AVG(TAU_WALL({i}))": G[8 + i : 9 + i] for i in range(3)},
}


def _linear(name: str, x: np.ndarray) -> np.ndarray:
    """The field ``name`` at the points ``x``: ``(N,)``, or ``(N, 3)`` for the velocity."""
    values = x @ COMPONENTS[name][:, 1:].T + COMPONENTS[name][:, 0]
    return values if values.shape[1] > 1 else values[:, 0]


def _wall() -> tuple[np.ndarray, list[list[int]]]:
    """A prism standing on ``y = 0``, open there, wound into the body.

    Its far cap is one 7-sided polygon with 3 hanging nodes on an edge, snapped
    with a 1e-4 zigzag and about 1e-3 out of plane: VTK's ear cutting stops
    after 2 of its 5 triangles. Its sides are 6 quads and a quad split in two.
    """
    root = np.c_[FACE[:, 0], np.zeros(7), FACE[:, 1]]
    cap = np.c_[FACE[:, 0], 1.0 + FACE[:, 2], FACE[:, 1]]
    points = np.concatenate([root, cap]).astype(np.float32)
    polygons = [list(range(7, 14))]
    for i in range(7):
        j = (i + 1) % 7
        quad = [i, j, j + 7, i + 7]
        polygons += [quad[:3], [quad[0], *quad[2:]]] if i == 0 else [quad]
    wound = []
    for poly in polygons:
        x = points[poly].astype(np.float64)
        normal = np.cross(x - x.mean(0), np.roll(x, -1, 0) - x.mean(0)).sum(0)
        wound.append(poly if normal @ (x.mean(0) - CENTER) < 0 else poly[::-1])
    return points, wound


def _write_case(root: Path, case: str, archive: bool) -> None:
    points, polygons = _wall()
    cells = np.concatenate([[len(p), *p] for p in polygons])
    types = [
        {3: pv.CellType.TRIANGLE, 4: pv.CellType.QUAD}.get(len(p), 7) for p in polygons
    ]
    grid = pv.UnstructuredGrid(cells, np.array(types, np.uint8), points)
    for name in COMPONENTS:
        grid.point_data[name] = _linear(name, points).astype(np.float32)
    grid.point_data["PROJ(AVG(MU))"] = np.ones(len(points), np.float32)  # not kept
    folder = root / case
    folder.mkdir()
    vtu = folder / f"boundary_{case}.vtu"
    grid.save(vtu)
    if archive:
        with tarfile.open(f"{vtu}.tgz", "w:gz") as tar:
            tar.add(vtu, arcname=vtu.name)
        vtu.unlink()
    alpha = case.split("_")[-1]
    header, values = zip(
        ("alphaRef", f"{alpha}.0"), *((k, str(v)) for k, v in REF.items())
    )
    (folder / f"ref_values_{case}.csv").write_text(
        f"{','.join(header)}\n{','.join(values)}\n"
    )


@pytest.fixture(scope="module")
def download(tmp_path_factory) -> Path:
    """A download with the two cases and a manifest that also names a third."""
    root = tmp_path_factory.mktemp("hiliftaeroml")
    for case, archive in CASES.items():
        _write_case(root, case, archive)
    (root / "splits").mkdir()
    manifest = {
        "full_train": [next(iter(CASES)), "geo_LHC003_AoA_4"],
        "full_val": [list(CASES)[1]],
    }
    (root / "splits" / "manifest.json").write_text(json.dumps(manifest))
    return root


@pytest.fixture(scope="module")
def converted(download) -> Path:
    """The download, converted once."""
    out = download.parent / "converted"
    convert_highlift.main([str(download), str(out)])
    return out


@pytest.mark.parametrize("case", CASES)
def test_case_round_trip(converted, case):
    """The wall converts closed except at y = 0, wound into the body, with the
    vertex-mean fields and the case's freestream."""
    d = DomainMesh.load(converted / case / f"{case}.pdmsh")
    assert d.interior.n_points == 0 and set(d.boundaries.keys()) == {"vehicle"}
    vehicle = d.boundaries["vehicle"]
    assert vehicle.n_manifold_dims == 2 and not list(vehicle.point_data.keys())

    edges = vehicle.cells[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).sort(1).values
    edges, counts = edges.unique(dim=0, return_counts=True)
    assert set(counts.tolist()) == {1, 2}
    assert (vehicle.points[edges[counts == 1]][..., 1] == 0).all()
    assert torch.unique(vehicle.cells).numel() == vehicle.n_points == 14 + 1
    area = 1.0 + 4.0  # the cap and the sides
    assert float(vehicle.cell_areas.sum()) == pytest.approx(area, rel=1e-3)
    inward = torch.as_tensor(CENTER, dtype=torch.float32) - vehicle.cell_centroids
    assert ((vehicle.cell_normals * inward).sum(1) > 0).all()

    x = vehicle.cell_centroids.double().numpy()
    cd = vehicle.cell_data
    assert set(cd.keys()) == {*SCALARS, "PROJ(AVG(U))", "AVG(TAU_WALL)"}
    for name in (*SCALARS, "PROJ(AVG(U))"):
        np.testing.assert_allclose(cd[name].numpy(), _linear(name, x), atol=1e-5)
    tau = np.stack([_linear(f"AVG(TAU_WALL({i}))", x) for i in range(3)], 1)
    np.testing.assert_allclose(cd["AVG(TAU_WALL)"].numpy(), tau, atol=1e-5)

    angle = math.radians(float(case.split("_")[-1]))
    expected = {
        "U_inf": REF["uRef"] * torch.tensor([math.cos(angle), 0.0, math.sin(angle)]),
        "rho_inf": torch.tensor(2 * REF["qRef"] / REF["uRef"] ** 2),
        "p_inf": torch.tensor(176.352),
        "T_inf": torch.tensor(518.67),
        "L_ref": torch.tensor(REF["chordRef"]),
    }
    assert set(d.global_data.keys()) == set(expected)
    for name, value in expected.items():
        torch.testing.assert_close(d.global_data[name], value)


def test_the_cells_are_stored_in_a_random_order(converted, download):
    """The reader draws a contiguous block of cells, so the converter stores
    them shuffled rather than polygon by polygon."""
    unpacked = next(c for c, archive in CASES.items() if not archive)
    vtu = download / unpacked / f"boundary_{unpacked}.vtu"
    ordered = convert_highlift.from_pyvista(pv.read(vtu), manifold_dim=2)
    stored = DomainMesh.load(converted / unpacked / f"{unpacked}.pdmsh")
    stored = stored.boundaries["vehicle"]
    assert stored.n_cells == ordered.n_cells
    assert not torch.equal(stored.cells, ordered.cells)


def test_the_manifest_lists_only_the_converted_cases(converted, download, tmp_path):
    """Each split keeps only the cases converted, also after ``--limit``."""
    manifest = json.loads((converted / "manifest.json").read_text())
    assert manifest == {"full_train": [next(iter(CASES))], "full_val": [list(CASES)[1]]}
    convert_highlift.main([str(download), str(tmp_path), "--limit", "1"])
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest == {"full_train": [next(iter(CASES))], "full_val": []}


def test_a_killed_run_leaves_nothing_a_rerun_does_not_clear(download, tmp_path):
    """A run killed mid-save, as by a time limit or the OOM killer, leaves only
    the fixed-name ``.partial`` and unpack folders, and the next run clears both."""
    case = next(c for c, archive in CASES.items() if archive)
    argv = [str(download), str(tmp_path), "--limit", "1"]
    killed = (
        "import os, signal, sys, convert_highlift\n"
        "def save(self, path):\n"
        "    os.mkdir(path)\n"
        "    os.kill(os.getpid(), signal.SIGKILL)\n"
        "convert_highlift.DomainMesh.save = save\n"
        "convert_highlift.main(sys.argv[1:])\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    run = subprocess.run(  # noqa: S603 - interpreter and snippet are test constants
        [sys.executable, "-c", killed, *argv], env=env
    )
    assert run.returncode == -signal.SIGKILL
    assert {p.name for p in tmp_path.iterdir()} == {case}
    unpack = tmp_path / case / "unpack.partial"
    assert {p.name for p in unpack.parent.iterdir()} == {
        f"{case}.pdmsh.partial",
        unpack.name,
    }
    assert [p.name for p in unpack.iterdir()] == [f"boundary_{case}.vtu"]
    convert_highlift.main(argv)
    assert {p.name for p in tmp_path.iterdir()} == {case, "manifest.json"}
    assert {p.name for p in unpack.parent.iterdir()} == {f"{case}.pdmsh"}


def test_an_overwrite_stopped_while_removing_the_old_case_leaves_a_whole_case(
    download, tmp_path, monkeypatch
):
    """``--overwrite`` stopped while it deletes the old case leaves a complete
    case, and a rerun without the flag removes what the stop left."""
    case = next(c for c, archive in CASES.items() if archive)
    argv = [str(download), str(tmp_path), "--limit", "1"]
    convert_highlift.main(argv)
    unlink = os.unlink

    def interrupt(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        if Path(path).name == "cells.memmap":
            raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(os, "unlink", interrupt)
        convert_highlift.main([*argv, "--overwrite"])
    convert_highlift.main(argv)
    vehicle = DomainMesh.load(tmp_path / case / f"{case}.pdmsh").boundaries["vehicle"]
    assert vehicle.n_cells == 21
    assert {p.name for p in (tmp_path / case).iterdir()} == {f"{case}.pdmsh"}


def test_an_error_removes_the_unpacked_surface(download, tmp_path, monkeypatch):
    """A conversion that raises, as on a corrupt surface, removes the surface
    it unpacked."""
    case = next(c for c, archive in CASES.items() if archive)

    def corrupt(vtu: Path):
        assert vtu.parent.name == "unpack.partial" and vtu.is_file()
        raise RuntimeError("corrupt surface")

    monkeypatch.setattr(convert_highlift, "read_vehicle", corrupt)
    with pytest.raises(RuntimeError, match="corrupt surface"):
        convert_highlift.main([str(download), str(tmp_path), "--limit", "1"])
    assert not (tmp_path / case / "unpack.partial").exists()


def test_an_archive_without_the_surface_is_refused(tmp_path):
    """An archive that lacks the case's VTU fails with an error that names it."""
    case = next(c for c, archive in CASES.items() if archive)
    _write_case(tmp_path, case, archive=True)
    tarfile.open(tmp_path / case / f"boundary_{case}.vtu.tgz", "w:gz").close()
    with pytest.raises(FileNotFoundError, match=f"boundary_{case}.vtu is not in"):
        convert_highlift.convert_case(tmp_path / case, tmp_path)


def test_a_missing_csv_fails_before_the_surface(tmp_path, monkeypatch):
    """A case without its ``ref_values_<case>.csv`` fails before its surface
    is read."""
    case = next(iter(CASES))
    _write_case(tmp_path, case, archive=False)
    (tmp_path / case / f"ref_values_{case}.csv").unlink()
    monkeypatch.setattr(
        convert_highlift, "read_vehicle", lambda vtu: pytest.fail("surface read")
    )
    with pytest.raises(FileNotFoundError, match="ref_values"):
        convert_highlift.convert_case(tmp_path / case, tmp_path)


def test_a_missing_manifest_fails_before_any_case(tmp_path):
    """A download without ``splits/manifest.json`` fails before it converts a case."""
    _write_case(tmp_path, next(iter(CASES)), archive=False)
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        convert_highlift.main([str(tmp_path), str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_the_surface_dataset_reads_a_converted_case_into_a_model(converted):
    """``datasets/highlift_surface.yaml`` reads the converted cases through
    ``build_dataset``, and one GeoTransolver forward runs on the sample."""
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        cfg = compose(
            config_name="train",
            overrides=[
                "model=geotransolver_surface",
                "dataset=highlift_surface",
                "+out_dim=9",
            ],
        )
    ds_cfg = load_dataset_config(_RECIPE_ROOT / "datasets" / "highlift_surface.yaml")
    ds_cfg = OmegaConf.merge(
        ds_cfg, {"train_datadir": str(converted), "sampling_resolution": K}
    )
    ds = build_dataset(apply_model_config(ds_cfg, cfg), device=None, num_workers=1)
    try:
        assert len(ds) == len(CASES)
        sample = ds[0][0]
    finally:
        DatasetBase.close(ds)
    targets = OmegaConf.to_container(ds_cfg.targets)
    pd = sample.interior.point_data
    assert sample.interior.n_points == K
    assert all(bool(torch.isfinite(pd[name]).all()) for name in targets)
    assert torch.isfinite(sample.boundaries["vehicle"].cell_data["normals"]).all()

    spec = OmegaConf.to_container(cfg.forward_kwargs, resolve=True)
    collate = build_collate_fn(
        input_type="tensors", forward_kwargs_spec=spec, target_config=targets
    )
    u_inf = sample.global_data["U_inf"].clone()
    batch = collate([(sample, {})])
    torch.testing.assert_close(
        batch["forward_kwargs"]["global_embedding"], (u_inf / REF["uRef"]).view(1, 1, 3)
    )
    torch.testing.assert_close(sample.global_data["U_inf"], u_inf)
    small = {"n_layers": 1, "n_hidden": 16, "n_head": 2, "slice_num": 4}
    net = hydra.utils.instantiate(
        OmegaConf.merge(cfg.model, small, {"include_local_features": False})
    )
    with torch.no_grad():
        out = net(**batch["forward_kwargs"])
    assert out.shape == (1, K, 9) and torch.isfinite(out).all()
