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

"""``datasets/airfrans_volume.yaml`` and its baseline configs on a synthetic case.

The case is laid out as ``tools/convert_airfrans.py`` writes it, with its
points stored in a spatial order (sorted by x), as the solver's order is. The
tests run the real reader and transforms, the recipe collate and the models.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import infer
import pytest
import torch
from collate import build_collate_fn
from datasets import (
    apply_model_config,
    build_dataset,
    find_normalizer,
    load_dataset_config,
)
from hydra import compose, initialize_config_dir
from nondim import NonDimensionalizeByMetadata
from omegaconf import OmegaConf

from physicsnemo.datapipes.protocols import DatasetBase
from physicsnemo.mesh import DomainMesh, Mesh

_RECIPE_ROOT = Path(__file__).resolve().parents[1]
CASE = "airFoil2D_SST_29.2_5.9_2.0_4.0_12.0"
N_INTERIOR, N_FOIL, K = 400, 24, 100
TARGETS = {"velocity": "vector", "pressure": "scalar", "nut": "scalar"}


def _curve(n: int, radius: float, clockwise: bool) -> Mesh:
    """A closed polygon in z = 0, wound as the converter winds the curve."""
    t = torch.arange(n) * (2 * torch.pi / n)
    points = torch.stack(
        [0.5 + radius * torch.cos(t), 0.1 * radius * torch.sin(t), torch.zeros(n)], 1
    )
    i = torch.arange(n)
    pairs = [(i + 1) % n, i] if clockwise else [i, (i + 1) % n]
    return Mesh(points=points, cells=torch.stack(pairs, 1))


@pytest.fixture(scope="module")
def case_root(tmp_path_factory) -> Path:
    """A converted dataset root with one case; its stored row index rides in ``sdf``."""
    g = torch.Generator().manual_seed(0)
    xy = torch.rand(N_INTERIOR, 2, generator=g) * 4.0 - torch.tensor([1.5, 2.0])
    xy = xy[xy[:, 0].argsort()]
    u = torch.tensor([29.0, 3.0, 0.0])
    interior = Mesh(
        points=torch.cat([xy, torch.zeros(N_INTERIOR, 1)], 1),
        point_data={
            "velocity": u + torch.randn(N_INTERIOR, 3, generator=g),
            "pressure": 100.0 * torch.randn(N_INTERIOR, generator=g),
            "nut": 1e-3 * torch.rand(N_INTERIOR, generator=g),
            "sdf": torch.arange(N_INTERIOR, dtype=torch.float32),
            "sdf_normals": torch.nn.functional.normalize(
                torch.randn(N_INTERIOR, 3, generator=g), dim=1
            ),
        },
    )
    speed = u.norm()
    case = DomainMesh(
        interior=interior,
        boundaries={
            "airfoil": _curve(N_FOIL, 0.5, clockwise=True),
            "freestream": _curve(16, 20.0, clockwise=False),
        },
        global_data={
            "U_inf": u,
            "U_inf_dir": u / speed,
            "U_inf_mag": speed,
            "rho_inf": torch.tensor(1.0),
            "p_inf": torch.tensor(0.0),
            "nu": torch.tensor(1.56e-5),
            "L_ref": torch.tensor(1.0),
            "Re": speed / 1.56e-5,
        },
    )
    root = tmp_path_factory.mktemp("airfrans")
    (root / CASE).mkdir()
    case.save(root / CASE / f"{CASE}.pdmsh")
    return root


def _dataset(root: Path, k: int, recipe_cfg=None):
    cfg = load_dataset_config(_RECIPE_ROOT / "datasets" / "airfrans_volume.yaml")
    cfg = OmegaConf.merge(cfg, {"train_datadir": str(root), "sampling_resolution": k})
    if recipe_cfg is not None:
        cfg = apply_model_config(cfg, recipe_cfg)
    ds = build_dataset(cfg, device=None, num_workers=1)
    ds.set_generator(torch.Generator().manual_seed(42))
    return ds


def _rows(mesh: DomainMesh) -> torch.Tensor:
    """The stored row index of every interior point (carried by ``sdf``)."""
    return mesh.interior.point_data["sdf"].round().long()


def test_the_interior_draw_is_uniform_and_the_curves_stay_whole(case_root):
    """Each epoch draws a new uniform subset of K stored rows, not a contiguous
    block, and each drawn row carries the values the whole case gets."""
    draw, whole = _dataset(case_root, K), _dataset(case_root, 10**6)
    try:
        ref = whole[0][0]
        position = torch.empty(N_INTERIOR, dtype=torch.long)
        position[_rows(ref)] = torch.arange(N_INTERIOR)
        draws = set()
        for epoch in range(4):
            draw.set_epoch(epoch)
            d = draw[0][0]
            rows = _rows(d)
            assert rows.unique().numel() == K
            assert (rows.sort().values.diff() > 1).sum() > 10  # many runs, no window
            draws.add(frozenset(rows.tolist()))
            assert d.boundaries["airfoil"].n_cells == N_FOIL
            for name in ("velocity", "pressure", "nut", "sdf_normals"):
                torch.testing.assert_close(
                    d.interior.point_data[name],
                    ref.interior.point_data[name][position[rows]],
                )
        assert len(draws) == 4
    finally:
        DatasetBase.close(draw)
        DatasetBase.close(whole)
    ### The velocity and pressure are scaled by the freestream, which stays in
    ### physical units. The domain-level speed is standardized in place.
    u = ref.global_data["U_inf"]
    torch.testing.assert_close(u, torch.tensor([29.0, 3.0, 0.0]))
    assert ref.interior.point_data["velocity"].norm(dim=1).mean() == pytest.approx(
        1.0, abs=0.1
    )
    torch.testing.assert_close(
        ref.global_data["U_inf_mag"].reshape(()), (u.norm() - 62.116) / 17.914
    )
    ### Each field takes its own scale: velocity |U_inf|, pressure
    ### 0.5 |U_inf|^2 (rho_inf = 1, p_inf = 0), and nut the file's statistics.
    stored = DomainMesh.load(case_root / CASE / f"{CASE}.pdmsh").interior.point_data
    rows = _rows(ref)
    scaled = ref.interior.point_data
    torch.testing.assert_close(scaled["velocity"], stored["velocity"][rows] / u.norm())
    torch.testing.assert_close(
        scaled["pressure"], stored["pressure"][rows] / (0.5 * u.norm() ** 2)
    )
    torch.testing.assert_close(scaled["nut"], (stored["nut"][rows] - 8.0e-4) / 2.9e-3)


@pytest.mark.parametrize(
    "model", ["geotransolver_volume_airfrans", "transolver_volume_airfrans"]
)
def test_baselines_read_the_direction_and_the_standardized_speed(model, case_root):
    """Through the reader, the collate and a small model: the global input is
    ``[U_inf_dir, (|U_inf| - 62.116) / 17.914]``, never the raw ``U_inf``."""
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        cfg = compose(
            config_name="train",
            overrides=[f"model={model}", "dataset=airfrans_volume", "+out_dim=5"],
        )
    ds = _dataset(case_root, K, recipe_cfg=cfg)
    try:
        sample = ds[0][0]
    finally:
        DatasetBase.close(ds)
    assert not sample.boundaries.keys()  # the model drops them at read time
    spec = OmegaConf.to_container(cfg.forward_kwargs, resolve=True)
    collate = build_collate_fn(
        input_type="tensors", forward_kwargs_spec=spec, target_config=TARGETS
    )
    batch = collate([(sample, {})])
    x = batch["forward_kwargs"]["global_embedding" if "geo" in model else "fx"]
    u = sample.global_data["U_inf"]
    expected = torch.cat([u / u.norm(), ((u.norm() - 62.116) / 17.914).reshape(1)])
    rows = x.reshape(-1, x.shape[-1])
    torch.testing.assert_close(rows, expected.expand_as(rows))

    small = {"n_layers": 1, "n_hidden": 16, "n_head": 2, "slice_num": 4}
    net = hydra.utils.instantiate(OmegaConf.merge(cfg.model, small))
    with torch.no_grad():
        out = net(**batch["forward_kwargs"])
    assert out.shape == (1, K, 5)


def test_inference_returns_the_targets_to_physical_units(case_root):
    """The speed is standardized in place, and inference's redimensionalization,
    which takes the freestream scales from ``U_inf``, recovers the stored targets."""
    ds = _dataset(case_root, 10**6)
    try:
        sample = ds[0][0]
        normalizer = find_normalizer([ds])
    finally:
        DatasetBase.close(ds)
    cfg = load_dataset_config(_RECIPE_ROOT / "datasets" / "airfrans_volume.yaml")
    field_types = infer.build_redim_field_types(cfg)
    out = infer.redimensionalize(
        sample.interior.point_data.select(*TARGETS),
        normalizer=normalizer,
        nondim=NonDimensionalizeByMetadata(fields=field_types),
        field_types=field_types,
        global_data=sample.global_data,
    )
    stored = DomainMesh.load(case_root / CASE / f"{CASE}.pdmsh").interior.point_data
    for name in TARGETS:
        torch.testing.assert_close(out[name], stored[name][_rows(sample)])


def test_training_and_inference_report_no_out_of_plane_metrics(case_root, tmp_path):
    """The velocity has a z component on the plane z = 0, so ``train.py``'s
    validation and ``infer.py`` report per-axis velocity metrics for x and y
    only, beside the joint velocity metric, in every record of all four phases."""
    import json
    import shutil

    pytest.importorskip("tensorboard")
    import train

    root = tmp_path / "data"
    shutil.copytree(case_root, root)
    (root / "manifest.json").write_text(json.dumps({"full_train": [CASE]}))
    small = [f"model.{k}={v}" for k, v in (("n_layers", 1), ("n_hidden", 16))]
    small += ["model.n_head=2", "model.slice_num=4", f"sampling_resolution={K}"]
    common = [
        "model=transolver_volume_airfrans",
        "dataset=airfrans_volume",
        f"+dataset_overrides.train_datadir={root}",
        "train_split=full_train",
        "run_id=run",
        "precision=float32",
        "dataloader.pin_memory=false",
        *small,
    ]
    conf = str(_RECIPE_ROOT / "conf")
    with initialize_config_dir(config_dir=conf, version_base=None):
        train_cfg = compose(
            config_name="train",
            overrides=[
                *common,
                "val_split=full_train",
                "compile=false",
                "training.num_epochs=1",
                f"output_dir={tmp_path / 'runs'}",
            ],
        )
        infer_cfg = compose(
            config_name="infer",
            overrides=[
                *common,
                "infer_split=full_train",
                f"checkpoint_dir={tmp_path / 'runs'}",
                f"output_dir={tmp_path / 'inference'}",
            ],
        )
    train.main(train_cfg)
    infer.main(infer_cfg)

    records = [
        json.loads(line)
        for log in sorted(tmp_path.glob("*/run/*.jsonl"))
        for line in log.read_text().splitlines()
    ]
    phases = ("val_step", "val_summary", "infer_step", "infer_summary")
    by_phase = {
        phase: [set(r.get("metrics", r)) for r in records if r["phase"] == phase]
        for phase in phases
    }
    assert all(by_phase.values()), {p: len(keys) for p, keys in by_phase.items()}
    for phase, records_keys in by_phase.items():
        for keys in records_keys:
            expected = {"velocity_x_l2", "velocity_y_l2", "velocity_l2", "pressure_l2"}
            assert expected <= keys, (phase, sorted(keys))
            assert not any(k.startswith("velocity_z") for k in keys), phase
