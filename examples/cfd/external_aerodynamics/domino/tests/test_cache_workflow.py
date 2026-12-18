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

"""Exercise the documented cache workflow with real, small CPU datasets."""

import importlib
import os
import socket
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from physicsnemo.datapipes.cae.domino_datapipe import create_domino_dataset
from physicsnemo.distributed import DistributedManager

SRC = Path(__file__).parents[1] / "src"


@pytest.fixture
def cache_config(tmp_path, monkeypatch):
    """Create a tetrahedral CFD sample and its structured scaling factors."""
    monkeypatch.syspath_prepend(str(SRC))
    # CPU-only PyTorch builds omit NVTX; only profiling annotations are stubbed.
    if torch.version.cuda is None:
        monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *args: None)
        monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)

    with initialize_config_dir(version_base="1.3", config_dir=str(SRC / "conf")):
        config = compose(config_name="config")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    vertices = np.array(
        [[-0.4, -0.4, -0.4], [0.4, -0.4, -0.4], [0.0, 0.4, -0.4], [0.0, 0.0, 0.4]],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    triangles = vertices[faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    areas = np.linalg.norm(cross, axis=1)
    data = {
        "stl_coordinates": vertices,
        "stl_faces": faces.flatten(),
        "stl_centers": triangles.mean(axis=1),
        "stl_areas": areas / 2,
        "surface_mesh_centers": triangles.mean(axis=1),
        "surface_normals": cross / areas[:, None],
        "surface_areas": areas / 2,
        "surface_fields": np.arange(16, dtype=np.float32).reshape(4, 4) / 10,
        "volume_mesh_centers": np.array(
            [[0, 0, 0], [0.1, 0.1, 0.1], [-0.1, -0.1, -0.1], [0.1, -0.1, 0]],
            dtype=np.float32,
        ),
        "volume_fields": np.arange(20, dtype=np.float32).reshape(4, 5) / 10,
    }
    np.save(raw_dir / "tetra.npy", data)
    config.project_dir = str(tmp_path)
    config.data_processor.output_dir = str(raw_dir)
    config.data_processor.cached_dir = str(tmp_path / "cache")
    config.data_processor.use_cache = True
    config.data.input_dir = str(raw_dir)
    config.data.input_dir_val = str(raw_dir)
    config.data.gpu_preprocessing = False
    config.data.gpu_output = False
    config.data.volume_sample_from_disk = False
    config.data.bounding_box.min = [-1.0, -1.0, -1.0]
    config.data.bounding_box.max = [1.0, 1.0, 1.0]
    config.data.bounding_box_surface.min = [-1.0, -1.0, -1.0]
    config.data.bounding_box_surface.max = [1.0, 1.0, 1.0]
    config.model.interp_res = [3, 3, 3]
    config.model.volume_points_sample = 3
    config.model.surface_points_sample = 3
    config.model.geom_points_sample = 3
    config.model.num_neighbors_surface = 3

    ScalingFactors = importlib.import_module("utils").ScalingFactors
    fields = {key: data[key] for key in ["volume_fields", "surface_fields"]}
    factors = ScalingFactors(
        mean={key: value.mean(axis=0) for key, value in fields.items()},
        std={key: value.std(axis=0) for key, value in fields.items()},
        min_val={key: value.min(axis=0) for key, value in fields.items()},
        max_val={key: value.max(axis=0) for key, value in fields.items()},
        field_keys=list(fields),
    )
    factors.save(config.data.scaling_factors)
    return config


@pytest.mark.parametrize("model_type", ["volume", "surface", "combined"])
def test_cache_round_trip(cache_config, model_type):
    """Cache and validate actual preprocessing, then sample through the factory."""
    cache_config.model.model_type = model_type
    utils = importlib.import_module("utils")
    importlib.import_module("cache_data").main.__wrapped__(cache_config)
    cached_files = list(Path(cache_config.data_processor.cached_dir).glob("*.npy"))
    assert len(cached_files) == 1
    importlib.import_module("validate_cache").main.__wrapped__(cache_config)

    with initialize_config_dir(version_base="1.3", config_dir=str(SRC / "conf")):
        cached_cfg = compose(config_name="cached")
    assert "num_workers" not in cached_cfg.train.dataloader
    assert "num_workers" not in cached_cfg.val.dataloader

    cache_config.data.input_dir = cache_config.data_processor.cached_dir
    volume_factors, surface_factors = utils.load_scaling_factors(cache_config)
    dataset = create_domino_dataset(
        cache_config,
        phase="train",
        keys_to_read=[],
        keys_to_read_if_available={},
        vol_factors=volume_factors,
        surf_factors=surface_factors,
    )
    sample = dataset[0]
    assert sample["geometry_coordinates"].shape == (1, 3, 3)
    assert all(isinstance(value, torch.Tensor) for value in sample.values())
    assert all(value.device == torch.device("cpu") for value in sample.values())
    volume, surface = dataset.unscale_model_outputs(
        sample.get("volume_fields"), sample.get("surface_fields")
    )
    original = np.load(
        Path(cache_config.data_processor.output_dir, "tetra.npy"), allow_pickle=True
    ).item()
    if model_type in ["volume", "combined"]:
        assert sample["volume_fields"].shape == (1, 3, 5)
        assert torch.all(volume >= original["volume_fields"].min())
        assert torch.all(volume <= original["volume_fields"].max() + 1e-6)
    if model_type in ["surface", "combined"]:
        assert sample["surface_fields"].shape == (1, 3, 4)
        assert sample["surface_mesh_neighbors"].shape == (1, 3, 2, 3)
        assert "neighbor_indices" not in sample
        assert torch.all(surface >= original["surface_fields"].min())
        assert torch.all(surface <= original["surface_fields"].max() + 1e-6)


@pytest.mark.parametrize("corruption", ["missing", "shape", "values"])
def test_validation_rejects_corrupt_cache(cache_config, corruption):
    """Validation must fail on missing fields, incorrect shapes, or values."""
    importlib.import_module("cache_data").main.__wrapped__(cache_config)
    cache_file = next(Path(cache_config.data_processor.cached_dir).glob("*.npy"))
    data = np.load(cache_file, allow_pickle=True).item()
    if corruption == "missing":
        del data["volume_fields"]
    elif corruption == "shape":
        data["volume_fields"] = data["volume_fields"][:1]
    else:
        data["volume_fields"] += 1
    np.save(cache_file, data)
    with pytest.raises(ValueError, match="volume_fields"):
        importlib.import_module("validate_cache").main.__wrapped__(cache_config)


def test_validation_matches_source_filenames(cache_config):
    """Validation compares each cache file by source filename and detects missing files."""
    raw_dir = Path(cache_config.data_processor.output_dir)
    data = np.load(raw_dir / "tetra.npy", allow_pickle=True).item()
    data["volume_fields"] *= 2
    np.save(raw_dir / "second.npy", data)
    importlib.import_module("cache_data").main.__wrapped__(cache_config)
    importlib.import_module("validate_cache").main.__wrapped__(cache_config)
    Path(cache_config.data_processor.cached_dir, "second.npy_cached.npy").unlink()
    with pytest.raises(FileNotFoundError, match="second.npy"):
        importlib.import_module("validate_cache").main.__wrapped__(cache_config)


@pytest.mark.parametrize("normalization", ["min_max_scaling", "mean_std_scaling"])
@pytest.mark.parametrize("model_type", ["volume", "surface", "combined"])
def test_nim_data_setup(cache_config, monkeypatch, model_type, normalization):
    """Build NIM training/validation data using its real example configuration."""
    nim_src = SRC.parents[1] / "domino_nim_finetuning" / "src"
    monkeypatch.syspath_prepend(str(nim_src))
    with initialize_config_dir(version_base="1.3", config_dir=str(nim_src / "conf")):
        config = compose(config_name="config")
    config.project_dir = cache_config.project_dir
    config.data.input_dir = cache_config.data.input_dir
    config.data.input_dir_val = cache_config.data.input_dir_val
    config.data.gpu_preprocessing = False
    config.data.gpu_output = False
    config.data.bounding_box = cache_config.data.bounding_box
    config.data.bounding_box_surface = cache_config.data.bounding_box_surface
    config.model.model_type = model_type
    config.model.normalization = normalization
    for key in [
        "interp_res",
        "volume_points_sample",
        "surface_points_sample",
        "geom_points_sample",
        "num_neighbors_surface",
    ]:
        config.model[key] = cache_config.model[key]
    module = importlib.import_module("domino_data")
    train, validation, volume_factors, surface_factors = module.prepare_datasets(config)
    assert len(train) == len(validation) == 1
    loader_options = {
        key: value
        for key, value in config.train.dataloader.items()
        if key != "preload_depth"
    }
    loader_options["batch_size"] = 2
    loader = torch.utils.data.DataLoader(
        train,
        sampler=[0, 0],
        collate_fn=module.collate_domino_samples,
        **loader_options,
    )
    batch = next(iter(loader))
    assert batch["geometry_coordinates"].shape == (2, 3, 3)
    if model_type in ["volume", "combined"]:
        assert volume_factors.shape == (2, 5)
        assert batch["volume_fields"].shape == (2, 3, 5)
        assert Path(config.project_dir, "volume_scaling_factors.npy").exists()
    else:
        assert volume_factors is None
    if model_type in ["surface", "combined"]:
        assert surface_factors.shape == (2, 4)
        assert batch["surface_fields"].shape == (2, 3, 4)
        assert Path(config.project_dir, "surface_scaling_factors.npy").exists()
    else:
        assert surface_factors is None


def _nim_distributed_worker(rank, config_values, port, mode):
    """Run real CPU collectives with independent rank-local scaling directories."""
    nim_src = SRC.parents[1] / "domino_nim_finetuning" / "src"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(nim_src))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
        if torch.version.cuda is None:
            monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *args: None)
            monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
        if os.name == "nt":
            # PyTorch's Windows wheels do not include the libuv TCPStore backend.
            monkeypatch.setenv("USE_LIBUV", "0")
        DistributedManager.setup(
            rank=rank,
            world_size=2,
            local_rank=0,
            addr="127.0.0.1",
            port=port,
            backend="gloo",
            timeout=30,
        )
        try:
            np.random.seed(rank)
            config = OmegaConf.create(config_values)
            root_dir = Path(config.project_dir) / "rank0"
            config.project_dir = str(Path(config.project_dir) / f"rank{rank}")
            module = importlib.import_module("domino_data")
            if mode == "missing_cached":
                with pytest.raises(FileNotFoundError, match="scaling factors"):
                    module.prepare_datasets(config)
                return
            _, _, volume_factors, surface_factors = module.prepare_datasets(config)
            gathered = [None, None]
            torch.distributed.all_gather_object(
                gathered, (volume_factors, surface_factors)
            )
            for index, key in enumerate(["volume", "surface"]):
                np.testing.assert_array_equal(gathered[0][index], gathered[1][index])
                if mode == "existing":
                    width = 5 if key == "volume" else 4
                    np.testing.assert_array_equal(
                        gathered[rank][index], [[10.0] * width, [0.0] * width]
                    )
                np.testing.assert_array_equal(
                    gathered[rank][index],
                    np.load(root_dir / f"{key}_scaling_factors.npy"),
                )
            if rank == 1:
                assert not Path(config.project_dir).exists()
        finally:
            DistributedManager.cleanup()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo collectives are required"
)
@pytest.mark.parametrize("mode", ["fresh", "existing", "missing_cached"])
def test_nim_scaling_factors_shared_across_ranks(cache_config, mode):
    """All ranks use rank-zero factors without reading or writing scaling files."""
    config = cache_config
    config.data_processor.use_cache = mode == "missing_cached"
    config.data.max_samples_for_statistics = 1
    raw_dir = Path(config.data.input_dir)
    data = np.load(raw_dir / "tetra.npy", allow_pickle=True).item()
    for index, multiplier in enumerate([100, 1000]):
        sample = dict(data)
        for key in ["volume_fields", "surface_fields"]:
            sample[key] = data[key] * multiplier
        np.save(raw_dir / f"sample{index}.npy", sample)
    if mode in ["existing", "missing_cached"]:
        # In the error case, rank one could start successfully on its own.
        # It must still receive rank zero's missing-factor failure.
        factor_dir = Path(config.project_dir) / (
            "rank0" if mode == "existing" else "rank1"
        )
        factor_dir.mkdir()
        for key, width in [("volume", 5), ("surface", 4)]:
            np.save(
                factor_dir / f"{key}_scaling_factors.npy",
                np.array([[10.0] * width, [0.0] * width]),
            )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    torch.multiprocessing.spawn(
        _nim_distributed_worker,
        args=(OmegaConf.to_container(config, resolve=True), port, mode),
        nprocs=2,
    )


@pytest.mark.parametrize("config_name", ["config", "config_baseline"])
def test_nim_train_epoch_smoke(cache_config, monkeypatch, config_name):
    """NIM fine-tuning train.main completes one training, validation, and checkpoint epoch."""
    nim_src = SRC.parents[1] / "domino_nim_finetuning" / "src"
    monkeypatch.syspath_prepend(str(nim_src))
    if "torchinfo" not in sys.modules:
        torchinfo_stub = types.ModuleType("torchinfo")
        torchinfo_stub.summary = lambda *args, **kwargs: "stub"
        monkeypatch.setitem(sys.modules, "torchinfo", torchinfo_stub)
    if "pynvml" not in sys.modules:
        pynvml_stub = types.ModuleType("pynvml")

        class _NVMLError(Exception):
            pass

        pynvml_stub.NVMLError_NotSupported = _NVMLError
        pynvml_stub.nvmlInit = lambda: None
        pynvml_stub.nvmlDeviceGetHandleByIndex = lambda idx: None
        pynvml_stub.nvmlDeviceGetMemoryInfo = lambda handle: types.SimpleNamespace(
            used=0
        )
        monkeypatch.setitem(sys.modules, "pynvml", pynvml_stub)
    if "torch.utils.tensorboard" not in sys.modules:
        try:
            import torch.utils.tensorboard  # noqa: F401
        except Exception:
            tb_stub = types.ModuleType("torch.utils.tensorboard")

            class _SummaryWriter:
                def __init__(self, *args, **kwargs):
                    pass

                def add_scalars(self, *args, **kwargs):
                    pass

                def add_scalar(self, *args, **kwargs):
                    pass

                def flush(self):
                    pass

            tb_stub.SummaryWriter = _SummaryWriter
            monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", tb_stub)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")

    with initialize_config_dir(version_base="1.3", config_dir=str(nim_src / "conf")):
        config = compose(config_name=config_name)

    config.project_dir = str(Path(cache_config.project_dir) / config_name)
    config.output = str(Path(config.project_dir) / "out")
    config.resume_dir = str(Path(config.output) / "models")
    config.data.input_dir = cache_config.data.input_dir
    config.data.input_dir_val = cache_config.data.input_dir_val
    config.data.gpu_preprocessing = False
    config.data.gpu_output = False
    config.data.max_samples_for_statistics = 1
    config.data.bounding_box = cache_config.data.bounding_box
    config.data.bounding_box_surface = cache_config.data.bounding_box_surface
    config.train.epochs = 1
    config.train.checkpoint_interval = 1
    config.model.interp_res = [8, 8, 8]
    config.model.volume_points_sample = 3
    config.model.surface_points_sample = 3
    config.model.geom_points_sample = 3
    config.model.num_neighbors_surface = 3
    config.model.num_neighbors_volume = 3
    config.model.geometry_rep.geo_conv.base_neurons = 4
    config.model.geometry_rep.geo_processor.base_filters = 4
    config.model.nn_basis_functions.base_layer = 8
    config.model.aggregation_model.base_layer = 8
    config.model.position_encoder.base_neurons = 8
    config.model.geometry_local.base_layer = 8
    config.model.parameter_model.base_layer = 8

    train_mod = importlib.import_module("train")
    monkeypatch.setattr(train_mod, "nvmlInit", lambda: None)
    monkeypatch.setattr(train_mod, "nvmlDeviceGetHandleByIndex", lambda idx: None)
    monkeypatch.setattr(
        train_mod,
        "nvmlDeviceGetMemoryInfo",
        lambda handle: types.SimpleNamespace(used=0),
    )

    DistributedManager.cleanup()
    try:
        train_mod.main.__wrapped__(config)
    finally:
        DistributedManager.cleanup()

    assert any(Path(config.output, "models").glob("*.pt"))
