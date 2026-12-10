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

"""Unit tests for `src/infer.py`'s pure helpers.

`infer.py` is tensorboard-free (it imports nothing from `train.py`), so it
imports directly with no skip guard. These pin the pure helpers -- field-type
resolution, re-dimensionalization, point-wise squeezing, sample-id derivation,
checkpoint-path resolution, weight loading, aggregation, and the DomainMesh
write/round-trip. Only the case loader test writes a tiny on-disk dataset.
"""

from __future__ import annotations

import os
from pathlib import Path

import hydra
import infer
import pytest
import torch
from conftest import make_surface_domain_mesh, make_volume_domain_mesh
from datasets import _maybe_inject_targets, _resolve_transform_paths
from nondim import NonDimensionalizeByMetadata, freestream_scales
from omegaconf import OmegaConf
from tensordict import TensorDict

from physicsnemo.datapipes import DataLoader, MeshDataset, MultiDataset
from physicsnemo.datapipes.readers import DomainMeshReader
from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.calculus.measure import point_measures, set_point_measures
from physicsnemo.mesh.primitives.surfaces import sphere_icosahedral
from physicsnemo.utils import save_checkpoint

_RECIPE = Path(__file__).resolve().parent.parent
_DATASETS = _RECIPE / "datasets"


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "cuda:1"])
def test_norm_stats_match_across_devices(device):
    """Checkpoint statistics compare by value regardless of their saved device."""
    if device.startswith("cuda") and torch.cuda.device_count() <= int(device[-1]):
        pytest.skip(f"{device} is unavailable")
    saved = {"pressure": {"type": "scalar", "mean": [1.0], "std": [2.0]}}
    live = {
        "pressure": {
            "type": "scalar",
            "mean": torch.tensor([1.0], device=device),
            "std": torch.tensor([2.0], device=device),
        }
    }
    assert infer._norm_stats_match(live, saved)
    live["pressure"]["std"].add_(1.0)
    assert not infer._norm_stats_match(live, saved)


### ---------------------------------------------------------------------------
### build_redim_field_types
### ---------------------------------------------------------------------------


def test_build_redim_field_types_surface():
    """Surface dataset config -> {pressure, wss} mapped to their nondim field types."""
    ds_yaml = infer.load_dataset_config(_DATASETS / "drivaer_ml_surface.yaml")
    assert infer.build_redim_field_types(ds_yaml) == {
        "pressure": "pressure",
        "wss": "stress",
    }


def _off_origin_raw_case(ds_yaml) -> tuple[Mesh | DomainMesh, torch.Tensor]:
    """A raw case for *ds_yaml*'s transforms, away from the origin.

    Returns the case and its vehicle points in metres.
    """
    nondim = next(
        t
        for t in ds_yaml.pipeline.transforms
        if str(t._target_).endswith(".NonDimensionalizeByMetadata")
    )
    sphere = sphere_icosahedral.load(subdivisions=2)
    vehicle_points = sphere.points * 2.0 + torch.tensor([1.5, -0.3, 0.7])
    n = sphere.n_cells if nondim.association == "cell_data" else sphere.n_points
    fields = {
        name: torch.randn(n, 3) if ftype in ("stress", "velocity") else torch.randn(n)
        for name, ftype in nondim.fields.items()
    }
    global_data = {
        "U_inf": torch.tensor([38.89, 0.0, 0.0]),
        "rho_inf": torch.tensor(1.205),
        "p_inf": torch.tensor(0.0),
        "T_inf": torch.tensor(288.0),
        "nu": torch.tensor(1.5e-5),
        "L_ref": torch.tensor(5.0),
        "TimeValue": torch.tensor(0.0),
    }
    if nondim.association == "cell_data":
        mesh = Mesh(
            points=vehicle_points,
            cells=sphere.cells,
            cell_data=fields,
            global_data=global_data,
        )
        return mesh, vehicle_points
    vehicle = Mesh(points=vehicle_points, cells=sphere.cells)
    domain = DomainMesh(
        interior=Mesh(points=vehicle_points * 1.5, point_data=fields),
        boundaries={"vehicle": vehicle, "stl_geometry": vehicle},
        global_data=global_data,
    )
    return domain, vehicle_points


@pytest.mark.parametrize(
    "dataset",
    [
        "drivaer_ml_surface",
        "drivaer_ml_volume",
        "highlift_surface",
        "shift_suv_estate_surface",
        "shift_suv_fastback_surface",
    ],
)
def test_rescale_geometry_restores_the_input_position(tmp_path, dataset):
    """A case run through its dataset's transforms saves at its input position."""
    ds_yaml = infer.load_dataset_config(_DATASETS / f"{dataset}.yaml")
    targets = OmegaConf.to_container(ds_yaml.targets)
    transforms = [
        hydra.utils.instantiate(
            _maybe_inject_targets(_resolve_transform_paths(t, _RECIPE), list(targets))
        )
        for t in OmegaConf.merge(
            ds_yaml, {"sampling_resolution": 10**8}
        ).pipeline.transforms
    ]
    torch.manual_seed(0)
    sample, vehicle_points = _off_origin_raw_case(ds_yaml)
    for transform in transforms:  # as MeshDataset applies them
        if isinstance(sample, DomainMesh):
            sample = transform.apply_to_domain(sample)
        else:
            sample = transform(sample)
    phys = sample.interior.point_data.select(*targets)
    out_path = tmp_path / "sample.pdmsh"

    infer.attach_and_save(sample, phys, phys, targets, out_path, rescale_geometry=True)

    saved = DomainMesh.load(str(out_path)).boundaries["vehicle"].points
    torch.testing.assert_close(saved, vehicle_points, atol=1e-5, rtol=0.0)


def test_build_redim_field_types_volume():
    """Volume dataset config -> {velocity, pressure, nut} nondim field types."""
    ds_yaml = infer.load_dataset_config(_DATASETS / "drivaer_ml_volume.yaml")
    assert infer.build_redim_field_types(ds_yaml) == {
        "velocity": "velocity",
        "pressure": "pressure",
        "nut": "identity",
    }


def test_build_redim_field_types_merges_every_nondim_instance():
    """Two instances (interior point_data, boundary cell_data) both contribute."""
    ds_yaml = OmegaConf.create(
        {
            "pipeline": {
                "transforms": [
                    {
                        "_target_": "${dp:NonDimensionalizeByMetadata}",
                        "fields": {"UMeanTrim": "velocity", "pMeanTrim": "pressure"},
                        "association": "point_data",
                    },
                    {
                        "_target_": "${dp:NonDimensionalizeByMetadata}",
                        "fields": {"prescribed.velocity": "velocity"},
                        "association": "cell_data",
                        "scale_geometry": False,
                    },
                    {
                        "_target_": "${dp:RenameMeshFields}",
                        "point_data": {
                            "UMeanTrim": "velocity",
                            "pMeanTrim": "pressure",
                        },
                    },
                ]
            }
        }
    )
    assert infer.build_redim_field_types(ds_yaml) == {
        "velocity": "velocity",
        "pressure": "pressure",
        "prescribed.velocity": "velocity",
    }


def test_build_redim_field_types_no_nondim_is_empty():
    """No NonDimensionalizeByMetadata transform (or no pipeline at all) -> {}.

    This is the contract that makes re-dimensionalization a no-op for
    datasets whose fields are already physical.
    """
    ds_yaml = OmegaConf.create({"pipeline": {"transforms": []}})
    assert infer.build_redim_field_types(ds_yaml) == {}
    assert infer.build_redim_field_types(OmegaConf.create({})) == {}


### ---------------------------------------------------------------------------
### redimensionalize
### ---------------------------------------------------------------------------


def _freestream_td() -> TensorDict:
    return TensorDict(
        {
            "U_inf": torch.tensor([30.0, 0.0, 0.0]),
            "rho_inf": torch.tensor(1.225),
            "p_inf": torch.tensor(101325.0),
        },
    )


def test_redimensionalize_noop_without_transforms():
    """No normalizer and no nondim transform -> fields returned unchanged (float-cast)."""
    td = TensorDict({"pressure": torch.randn(8)}, batch_size=[8])
    out = infer.redimensionalize(
        td, normalizer=None, nondim=None, field_types={}, global_data=_freestream_td()
    )
    assert torch.allclose(out["pressure"], td["pressure"].float())


def test_redimensionalize_inverts_nondim():
    """redimensionalize inverts the nondim transform: Cp -> p = Cp * q_inf + p_inf."""
    gd = _freestream_td()
    q_inf, p_inf, _u, _rho, _t = freestream_scales(gd)
    cp = torch.tensor([0.0, 1.0, -2.0])
    td = TensorDict({"pressure": cp.clone()}, batch_size=[3])
    nondim = NonDimensionalizeByMetadata(fields={"pressure": "pressure"})
    out = infer.redimensionalize(
        td,
        normalizer=None,
        nondim=nondim,
        field_types={"pressure": "pressure"},
        global_data=gd,
    )
    # Cp -> p = Cp * q_inf + p_inf
    expected = cp * q_inf + p_inf
    assert torch.allclose(out["pressure"], expected, atol=1e-3)


### ---------------------------------------------------------------------------
### _to_pointwise
### ---------------------------------------------------------------------------


def test_to_pointwise_tensors_squeezes_batch():
    """'tensors' output: the leading batch-of-1 dim is squeezed to per-point shape."""
    td = TensorDict(
        {"pressure": torch.randn(1, 5), "wss": torch.randn(1, 5, 3)}, batch_size=[1, 5]
    )
    out = infer._to_pointwise(td, "tensors")
    assert list(out.batch_size) == [5]
    assert out["wss"].shape == (5, 3)


def test_to_pointwise_mesh_passthrough():
    """'mesh' output: an already point-wise TensorDict passes through unchanged."""
    td = TensorDict({"pressure": torch.randn(5)}, batch_size=[5])
    out = infer._to_pointwise(td, "mesh")
    assert list(out.batch_size) == [5]


### ---------------------------------------------------------------------------
### _sample_id
### ---------------------------------------------------------------------------


def test_sample_id_from_pdmsh_path():
    """A .pdmsh path -> zero-padded index + parent case dir + file stem."""
    md = {"source_path": "/data/case/geo_LHC001_AoA_4/domain_0.pdmsh"}
    assert infer._sample_id(md, 7) == "00007_geo_LHC001_AoA_4_domain_0"


def test_sample_id_surface_boundary_path():
    """A boundary path inside a .pdmsh tree resolves back to the mesh's id."""
    md = {"source_path": "/d/geo_X/run.pdmsh/_tensordict/boundaries/vehicle"}
    assert infer._sample_id(md, 0) == "00000_geo_X_run"


def test_sample_id_sanitizes_and_falls_back():
    """Non-mesh path -> sanitized stem; missing source_path -> index-only fallback."""
    # non-mesh path -> stem; spaces / specials sanitized to underscores
    assert infer._sample_id({"source_path": "/d/a b*c.txt"}, 3) == "00003_a_b_c"
    # no source_path -> index-only fallback
    assert infer._sample_id({}, 12) == "sample_00012"


### ---------------------------------------------------------------------------
### resolve_checkpoint_path
### ---------------------------------------------------------------------------


def test_resolve_checkpoint_path_explicit_wins():
    """An explicit checkpoint_path takes precedence over run_id-derived paths."""
    cfg = OmegaConf.create(
        {"checkpoint_path": "/abs/ckpts", "run_id": "r", "output_dir": "inference"}
    )
    assert infer.resolve_checkpoint_path(cfg) == "/abs/ckpts"


def test_resolve_checkpoint_path_from_run_id():
    """No explicit path -> <checkpoint_dir>/<run_id>/checkpoints."""
    cfg = OmegaConf.create(
        {
            "checkpoint_path": None,
            "run_id": "myrun",
            "checkpoint_dir": "runs",
            "output_dir": "inference",
        }
    )
    assert infer.resolve_checkpoint_path(cfg) == os.path.join(
        "runs", "myrun", "checkpoints"
    )


@pytest.mark.parametrize("key", ["ema_decay", "ema_relative_std"])
def test_load_weights_reads_the_averages_with_either_ema_key(tmp_path, key):
    """From a run saved with an EMA of the weights, ``load_weights`` loads the
    averages with ``ema_decay`` or ``ema_relative_std`` set and the trained
    weights with neither."""
    value = {"ema_decay": 0.5, "ema_relative_std": 0.1}[key]
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    ema = infer.ExponentialMovingAverage(model, **{key.removeprefix("ema_"): value})
    ema.update()
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update()
    weights = [p.detach().clone() for p in model.parameters()]
    averages = [a.clone() for a in ema.buffers()]
    assert not torch.equal(weights[0], averages[0])
    save_checkpoint(tmp_path, models=[model, ema], epoch=3)
    for kwargs, want in (({key: value}, averages), ({}, weights)):
        fresh = torch.nn.Linear(2, 1)
        ema_decay = kwargs.pop("ema_decay", None)
        assert infer.load_weights(fresh, str(tmp_path), ema_decay, "cpu", **kwargs) == 3
        assert all(torch.equal(p, w) for p, w in zip(fresh.parameters(), want))


### ---------------------------------------------------------------------------
### _inference_cases
### ---------------------------------------------------------------------------


@pytest.mark.parametrize("multi", [False, True], ids=["MeshDataset", "MultiDataset"])
def test_inference_cases_match_plain_reads(tmp_path, multi):
    """Cases follow the sampler, match plain reads, and leave no read in flight."""
    for k in range(3):
        torch.manual_seed(k)
        make_surface_domain_mesh({"pressure": "scalar"}).save(
            str(tmp_path / f"case{k}.pdmsh")
        )

    def build():
        parts = [MeshDataset(DomainMeshReader(tmp_path), num_workers=2)]
        if multi:
            parts.append(MeshDataset(DomainMeshReader(tmp_path), num_workers=2))
            return MultiDataset(*parts, output_strict=False), parts
        return parts[0], parts

    dataset, parts = build()
    plain, _ = build()
    ### A repeated index, as a DistributedSampler pads a shard.
    indices = [2, 0, 1, 0] + ([5, 3] if multi else [])
    val_loader = DataLoader(
        dataset,
        sampler=indices,
        collate_fn=lambda samples: [metadata for _, metadata in samples],
    )

    cases = list(infer._inference_cases(val_loader))

    assert [idx for idx, _, _ in cases] == indices
    for idx, batch, (domain, metadata) in cases:
        expected_domain, expected_metadata = plain[idx]
        assert batch == [metadata]
        assert metadata == expected_metadata
        torch.testing.assert_close(
            domain.interior.points, expected_domain.interior.points
        )
        torch.testing.assert_close(
            domain.interior.point_data["pressure"],
            expected_domain.interior.point_data["pressure"],
        )
    assert not any(part._inflight for part in parts)
    ### An empty shard (world size above the split size) yields nothing.
    assert list(infer._inference_cases(DataLoader(dataset, sampler=[]))) == []


### ---------------------------------------------------------------------------
### _allreduce_sums
### ---------------------------------------------------------------------------


def test_allreduce_sums_single_process_is_copy():
    """Non-distributed: returns an equal-but-distinct dict and unchanged counts.

    This is the branch every single-GPU inference run takes for both the
    metric totals and the ForceAccumulator totals and counts.
    """
    totals = {"b": 2.0, "a": 1.0}
    out, counts = infer._allreduce_sums(totals, (3, 1), "cpu")
    assert out == totals
    assert out is not totals
    assert counts == (3, 1) and all(type(n) is int for n in counts)
    assert infer._allreduce_sums(totals, (), "cpu") == (totals, ())


### ---------------------------------------------------------------------------
### attach_and_save (round-trip)
### ---------------------------------------------------------------------------


def test_attach_and_save_surface_roundtrip(tmp_path):
    """Surface save writes pred_/true_ fields and drops the training-space targets."""
    targets = {"pressure": "scalar", "wss": "vector"}
    domain = make_surface_domain_mesh(targets, n_cells=16)
    phys = domain.interior.point_data.select("pressure", "wss")
    out_path = tmp_path / "s.pdmsh"
    infer.attach_and_save(domain, phys, phys, targets, out_path, rescale_geometry=False)

    keys = set(DomainMesh.load(str(out_path)).interior.point_data.keys())
    assert {"pred_pressure", "pred_wss", "true_pressure", "true_wss"} <= keys
    # training-space targets dropped (replaced by physical true_<name>)
    assert "pressure" not in keys and "wss" not in keys


def test_attach_and_save_keeps_non_target_inputs(tmp_path):
    """Non-target geometry inputs (sdf, sdf_normals) survive alongside pred_/true_ fields."""
    targets = {"velocity": "vector", "pressure": "scalar", "nut": "scalar"}
    domain = make_volume_domain_mesh(targets, n_pts=64)
    phys = domain.interior.point_data.select(*targets)
    out_path = tmp_path / "v.pdmsh"
    infer.attach_and_save(domain, phys, phys, targets, out_path, rescale_geometry=False)

    keys = set(DomainMesh.load(str(out_path)).interior.point_data.keys())
    # non-target geometry inputs are preserved
    assert {"sdf", "sdf_normals"} <= keys
    assert {"pred_velocity", "true_nut"} <= keys


def test_attach_and_save_rescale_geometry_scales_points(tmp_path):
    """rescale_geometry=True scales saved interior points back to physical (x * L_ref)."""
    targets = {"pressure": "scalar", "wss": "vector"}
    domain = make_surface_domain_mesh(targets, n_cells=16)  # global_data L_ref = 5.0
    l_ref = float(domain.global_data["L_ref"])
    orig_points = domain.interior.points.clone()
    phys = domain.interior.point_data.select("pressure", "wss")
    out_path = tmp_path / "r.pdmsh"
    infer.attach_and_save(domain, phys, phys, targets, out_path, rescale_geometry=True)

    reloaded = DomainMesh.load(str(out_path))
    assert torch.allclose(reloaded.interior.points, orig_points * l_ref, atol=1e-4)


def test_attach_and_save_restores_center_after_geometry_scale(tmp_path):
    """Invert x*=(x-center)/L_ref without multiplying the physical center."""
    targets = {"pressure": "scalar", "wss": "vector"}
    domain = make_surface_domain_mesh(targets, n_cells=16)
    center = torch.tensor([10.0, -4.0, 2.0])
    domain.global_data["center"] = center
    l_ref = float(domain.global_data["L_ref"])
    interior_points = domain.interior.points.clone()
    vehicle_points = domain.boundaries["vehicle"].points.clone()
    phys = domain.interior.point_data.select("pressure", "wss")
    out_path = tmp_path / "translated.pdmsh"

    infer.attach_and_save(
        domain,
        phys,
        phys,
        targets,
        out_path,
        rescale_geometry=True,
    )

    reloaded = DomainMesh.load(str(out_path))
    torch.testing.assert_close(
        reloaded.interior.points,
        interior_points * l_ref + center,
    )
    torch.testing.assert_close(
        reloaded.boundaries["vehicle"].points,
        vehicle_points * l_ref + center,
    )
    torch.testing.assert_close(reloaded.global_data["center"], center)


@pytest.mark.parametrize("rescale_geometry", [False, True])
def test_attach_and_save_preserves_physical_point_measures(tmp_path, rescale_geometry):
    """Saved measures remain integrable and follow geometry through a round trip."""
    targets = {"pressure": "scalar", "wss": "vector"}
    domain = make_surface_domain_mesh(targets, n_cells=16)
    measures = torch.linspace(0.5, 2.0, domain.interior.n_points)
    set_point_measures(domain.interior, measures, dimension=2)
    phys = domain.interior.point_data.select("pressure", "wss")
    out_path = tmp_path / "m.pdmsh"
    infer.attach_and_save(
        domain, phys, phys, targets, out_path, rescale_geometry=rescale_geometry
    )

    reloaded = DomainMesh.load(str(out_path))
    factor = domain.global_data["L_ref"] ** 2 if rescale_geometry else 1.0
    torch.testing.assert_close(point_measures(reloaded.interior), measures * factor)
    torch.testing.assert_close(
        reloaded.interior.integrate_samples("pred_pressure"),
        (phys["pressure"] * measures * factor).sum(),
    )
    torch.testing.assert_close(
        point_measures(reloaded.interior.scale(2.0)), measures * factor * 4
    )
    torch.testing.assert_close(point_measures(domain.interior), measures)
