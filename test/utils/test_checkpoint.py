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
# ruff: noqa: F401

import os
import shutil
from pathlib import Path
from typing import Callable

import fsspec
import pytest
import torch
import torch.nn as nn

from physicsnemo.distributed import DistributedManager
from physicsnemo.models.mlp import FullyConnected
from physicsnemo.optim import CombinedOptimizer
from physicsnemo.testing.pytest_plugin import requires_module
from physicsnemo.utils import load_checkpoint, save_checkpoint
from physicsnemo.utils.checkpoint import _extract_mdlus_state_dict


@pytest.fixture(params=["./checkpoints", "msc://checkpoint-test/checkpoints"])
def checkpoint_folder(request) -> str:
    return request.param


@pytest.fixture(params=["physicsnemo", "pytorch"])
def model_generator(request) -> Callable:
    # Create fully-connected NN generator function
    if request.param == "physicsnemo":

        def model(x):
            return FullyConnected(
                in_features=x,
                out_features=x,
                num_layers=2,
                layer_size=8,
            )

    else:

        def model(x):
            return nn.Sequential(
                nn.Linear(x, 8),
                nn.ReLU(),
                nn.Linear(8, x),
            )

    return model


@requires_module(["wandb", "mlflow", "boto3"])
@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_model_checkpointing(
    device,
    model_generator,
    checkpoint_folder,
    pytestconfig,
    rtol: float = 1e-3,
    atol: float = 1e-3,
):
    """Test checkpointing util for model"""

    import boto3

    pytest.importorskip("moto")
    from moto import mock_aws

    with mock_aws():
        from physicsnemo.utils import load_checkpoint, save_checkpoint

        # Set up the mock with IAM credentials for access. These should match those in
        # the MSC Config file (./msc_config_checkpoint.yaml).
        os.environ["AWS_ACCESS_KEY_ID"] = "access-key-id"
        # Credentials for testing only
        os.environ["AWS_SECRET_ACCESS_KEY"] = "secret-access-key"  # noqa: S105

        # Ensure default region is set to match the MSC Config file.
        os.environ["AWS_DEFAULT_REGION"] = "us-east-1"

        current_file = Path(__file__).resolve()
        current_dir = current_file.parent
        os.environ["MSC_CONFIG"] = f"{current_dir}/msc_config_checkpoint.yaml"

        # Create a bucket using the mock directly to ensure that MSC accesses the correct location.
        conn = boto3.resource("s3", region_name="us-east-1")
        conn.create_bucket(Bucket="checkpoint-test-bucket")

        # Initialize DistributedManager first since save_checkpoint instantiates it
        if not DistributedManager.is_initialized():
            DistributedManager.initialize()

        mlp_model_1 = model_generator(8).to(device)
        mlp_model_2 = model_generator(4).to(device)

        input_1 = torch.randn(4, 8).to(device)
        input_2 = torch.randn(4, 4).to(device)

        output_1 = mlp_model_1(input_1)
        output_2 = mlp_model_2(input_2)
        # Save model weights to checkpoint
        save_checkpoint(
            checkpoint_folder,
            models=[mlp_model_1, mlp_model_2],
            metadata={"model_type": "MLP"},
        )

        # Load twin set of models for importing weights
        mlp_model_1 = model_generator(8).to(device)
        mlp_model_2 = model_generator(4).to(device)

        new_output_1 = mlp_model_1(input_1)
        new_output_2 = mlp_model_2(input_2)
        # Assert models are now different
        assert not torch.allclose(output_1, new_output_1, rtol, atol)
        assert not torch.allclose(output_2, new_output_2, rtol, atol)

        # Load model weights from checkpoint
        load_checkpoint(
            checkpoint_folder, models=[mlp_model_1, mlp_model_2], device=device
        )

        loaded_output_1 = mlp_model_1(input_1)
        loaded_output_2 = mlp_model_2(input_2)

        assert torch.allclose(output_1, loaded_output_1, rtol, atol)
        assert torch.allclose(output_2, loaded_output_2, rtol, atol)

        # Also load the model with metadata
        metadata_dict = {}
        epoch = load_checkpoint(
            checkpoint_folder,
            models=[mlp_model_1, mlp_model_2],
            metadata_dict=metadata_dict,
            device=device,
        )

        assert epoch == 0
        assert metadata_dict["model_type"] == "MLP"

        # Clean up if writing to local file system (no need with object storage - files will disappear along with the mock).
        if fsspec.utils.get_protocol(checkpoint_folder) == "file":
            shutil.rmtree(checkpoint_folder)
        else:
            # if writing to object, the local cache must be cleared to allow multiple test runs
            local_cache = os.environ["HOME"] + "/.cache/physicsnemo"
            shutil.rmtree(local_cache)


def test_save_checkpoint_filename_format(tmp_path):
    """Custom filename_format controls model checkpoint basename layout."""
    from physicsnemo.utils import save_checkpoint

    if not DistributedManager.is_initialized():
        DistributedManager.initialize()

    model = FullyConnected(in_features=4, out_features=4, num_layers=1, layer_size=4)
    save_checkpoint(
        tmp_path,
        models=model,
        epoch=42,
        filename_format="{name}.{epoch:06d}",
    )
    assert (tmp_path / "FullyConnected.000042.mdlus").exists()


def test_save_checkpoint_filename_format_auto_index(tmp_path):
    """Custom filename_format auto-increments epoch when epoch is omitted."""
    from physicsnemo.utils import save_checkpoint

    if not DistributedManager.is_initialized():
        DistributedManager.initialize()

    model = FullyConnected(in_features=4, out_features=4, num_layers=1, layer_size=4)
    fmt = "{name}.{epoch:06d}"
    save_checkpoint(tmp_path, models=model, filename_format=fmt)
    save_checkpoint(tmp_path, models=model, filename_format=fmt)
    assert (tmp_path / "FullyConnected.000000.mdlus").exists()
    assert (tmp_path / "FullyConnected.000001.mdlus").exists()


def test_save_checkpoint_filename_format_invalid_placeholder(tmp_path):
    """Unsupported filename_format placeholders raise a clear error."""
    from physicsnemo.utils import save_checkpoint

    if not DistributedManager.is_initialized():
        DistributedManager.initialize()

    model = FullyConnected(in_features=4, out_features=4, num_layers=1, layer_size=4)
    with pytest.raises(ValueError, match="unsupported placeholders"):
        save_checkpoint(
            tmp_path,
            models=model,
            epoch=1,
            filename_format="{name}.{step:06d}",
        )


def test_get_checkpoint_dir():
    from physicsnemo.utils import get_checkpoint_dir

    assert get_checkpoint_dir(".", "model") == "./checkpoints_model"
    assert get_checkpoint_dir("./", "model") == "./checkpoints_model"
    assert (
        get_checkpoint_dir("/Users/auser", "model") == "/Users/auser/checkpoints_model"
    )
    assert (
        get_checkpoint_dir("/Users/auser/", "model") == "/Users/auser/checkpoints_model"
    )
    assert (
        get_checkpoint_dir("msc://test_profile/bucket", "model")
        == "msc://test_profile/bucket/checkpoints_model"
    )
    assert (
        get_checkpoint_dir("msc://test_profile/bucket/", "model")
        == "msc://test_profile/bucket/checkpoints_model"
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("model_type", ["physicsnemo", "pytorch"])
def test_load_model_weights(
    tmp_path, device, model_type, rtol: float = 1e-3, atol: float = 1e-3
):
    """load_model_weights restores weights from a single file for non-distributed models."""

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA not available in the test environment")

    from physicsnemo.utils import load_model_weights

    if not DistributedManager.is_initialized():
        DistributedManager.initialize()

    in_feats = 8

    if model_type == "physicsnemo":
        model = FullyConnected(
            in_features=in_feats, out_features=in_feats, num_layers=2, layer_size=8
        ).to(device)
        weights_file = str(tmp_path / "model.mdlus")
        model.save(weights_file)
    else:
        model = nn.Sequential(
            nn.Linear(in_feats, 8), nn.ReLU(), nn.Linear(8, in_feats)
        ).to(device)
        weights_file = str(tmp_path / "model.pt")
        torch.save(model.state_dict(), weights_file)

    x = torch.randn(4, in_feats, device=device)
    with torch.no_grad():
        ref_output = model(x).clone()

    # Build a fresh model with different weights
    if model_type == "physicsnemo":
        model2 = FullyConnected(
            in_features=in_feats, out_features=in_feats, num_layers=2, layer_size=8
        ).to(device)
    else:
        model2 = nn.Sequential(
            nn.Linear(in_feats, 8), nn.ReLU(), nn.Linear(8, in_feats)
        ).to(device)

    with torch.no_grad():
        assert not torch.allclose(ref_output, model2(x), rtol=rtol, atol=atol)

    load_model_weights(model2, weights_file, device=device)

    with torch.no_grad():
        loaded_output = model2(x)
    assert torch.allclose(ref_output, loaded_output, rtol=rtol, atol=atol)


@pytest.mark.parametrize("epoch", [None, 3])
@pytest.mark.parametrize("missing_weights", ["deleted", "renamed"])
def test_load_checkpoint_refuses_missing_model_weights(
    tmp_path, model_generator, epoch, missing_weights
):
    """Missing weights cannot restore training state around a fresh model."""
    from physicsnemo.utils import load_checkpoint, save_checkpoint

    model = model_generator(8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    save_checkpoint(tmp_path, models=model, optimizer=optimizer, epoch=3)
    weights = next(
        p for p in tmp_path.iterdir() if not p.name.startswith("checkpoint.")
    )
    if missing_weights == "deleted":
        weights.unlink()
    else:
        weights.rename(weights.with_name("FormerName.0.3" + weights.suffix))

    fresh = model_generator(8)
    fresh_optimizer = torch.optim.Adam(fresh.parameters(), lr=0.5)
    metadata = {}
    with pytest.raises(FileNotFoundError, match="uninitialized") as exc:
        load_checkpoint(
            tmp_path,
            models=fresh,
            optimizer=fresh_optimizer,
            epoch=epoch,
            metadata_dict=metadata,
        )
    assert type(fresh).__name__ in str(exc.value)
    assert "checkpoint.0.3.pt" in str(exc.value)
    assert fresh_optimizer.param_groups[0]["lr"] == 0.5
    assert metadata == {}


def test_load_checkpoint_without_training_state(tmp_path, model_generator):
    """Fresh runs, absent epochs, and weights-only exports remain loadable."""
    from physicsnemo.utils import load_checkpoint, save_checkpoint

    fresh = model_generator(8)
    assert load_checkpoint(tmp_path / "nonexistent", models=fresh) == 0
    assert load_checkpoint(tmp_path, models=fresh) == 0

    source = model_generator(8)
    save_checkpoint(tmp_path, models=source, epoch=3)
    assert load_checkpoint(tmp_path, models=fresh, epoch=4) == 0
    (tmp_path / "checkpoint.0.3.pt").unlink()
    assert load_checkpoint(tmp_path, models=fresh) == 0
    for name, value in source.state_dict().items():
        torch.testing.assert_close(fresh.state_dict()[name], value)


@pytest.mark.parametrize("automatic_index", [False, True])
@pytest.mark.parametrize("latest_weights", ["complete", "deleted", "newer"])
def test_load_checkpoint_uses_training_checkpoint_index(
    tmp_path, model_generator, automatic_index, latest_weights
):
    """All weights come from the selected training checkpoint's filename index."""
    from physicsnemo.utils import load_checkpoint, save_checkpoint

    source = model_generator(8)
    optimizer = torch.optim.Adam(source.parameters(), lr=0.01)
    for epoch in (1, 2):
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.fill_(epoch)
        optimizer.param_groups[0]["lr"] = epoch * 0.01
        save_checkpoint(
            tmp_path,
            models=source,
            optimizer=optimizer,
            epoch=None if automatic_index else epoch,
            metadata={"generation": epoch},
        )
    index = 1 if automatic_index else 2
    if latest_weights == "deleted":
        next(
            p
            for p in tmp_path.glob(f"*.0.{index}.*")
            if not p.name.startswith("checkpoint.")
        ).unlink()
    elif latest_weights == "newer":
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.fill_(3)
        # Simulate a newer weights file without a matching training-state file.
        save_checkpoint(tmp_path, models=source)

    fresh = model_generator(8)
    before = {name: value.clone() for name, value in fresh.state_dict().items()}
    fresh_optimizer = torch.optim.Adam(fresh.parameters(), lr=0.5)
    metadata = {}
    if latest_weights == "deleted":
        with pytest.raises(FileNotFoundError, match=rf"checkpoint\.0\.{index}\.pt"):
            load_checkpoint(
                tmp_path,
                models=fresh,
                optimizer=fresh_optimizer,
                metadata_dict=metadata,
            )
        for name, value in fresh.state_dict().items():
            torch.testing.assert_close(value, before[name])
        assert fresh_optimizer.param_groups[0]["lr"] == 0.5
        assert metadata == {}
    else:
        restored_epoch = load_checkpoint(
            tmp_path, models=fresh, optimizer=fresh_optimizer, metadata_dict=metadata
        )
        assert restored_epoch == (0 if automatic_index else 2)
        for parameter in fresh.parameters():
            torch.testing.assert_close(parameter, torch.full_like(parameter, 2))
        assert fresh_optimizer.param_groups[0]["lr"] == 0.02
        assert metadata == {"generation": 2}


@pytest.mark.parametrize("epoch", [None, 3])
def test_load_checkpoint_checks_all_models_before_restoring(
    tmp_path, model_generator, epoch
):
    """A missing second model cannot leave the first model partially restored."""
    from physicsnemo.utils import load_checkpoint, save_checkpoint

    sources = [model_generator(8), model_generator(8)]
    save_checkpoint(tmp_path, models=sources, epoch=3)
    next(tmp_path.glob(f"{type(sources[1]).__name__}1.0.3.*")).unlink()
    fresh = [model_generator(8), model_generator(8)]
    before = [{k: v.clone() for k, v in m.state_dict().items()} for m in fresh]
    optimizer = torch.optim.Adam(fresh[0].parameters(), lr=0.5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scheduler_before = scheduler.state_dict().copy()
    metadata = {}
    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            tmp_path,
            models=fresh,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metadata_dict=metadata,
        )
    for model, original in zip(fresh, before):
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, original[name])
    assert optimizer.param_groups[0]["lr"] == 0.5
    assert scheduler.state_dict() == scheduler_before
    assert metadata == {}


@pytest.mark.parametrize("automatic_index", [False, True])
@pytest.mark.parametrize("failing_file", ["weights", "training_state"])
def test_save_checkpoint_killed_mid_write_keeps_previous_epoch(
    tmp_path, monkeypatch, model_generator, failing_file, automatic_index
):
    """A save that dies part-way through a file leaves no partial checkpoint
    file, resuming restores the previous complete save, and the next save's
    weights and training state pair up again."""
    from fsspec.implementations.local import LocalFileSystem

    from physicsnemo.utils import load_checkpoint, save_checkpoint

    model = model_generator(8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def save(generation, epoch):
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(generation)
        optimizer.param_groups[0]["lr"] = generation * 0.01
        save_checkpoint(
            tmp_path,
            models=model,
            optimizer=optimizer,
            epoch=None if automatic_index else epoch,
        )

    def assert_resumes(generation, epoch):
        fresh = model_generator(8)
        fresh_optimizer = torch.optim.Adam(fresh.parameters(), lr=0.5)
        loaded_epoch = load_checkpoint(
            tmp_path, models=fresh, optimizer=fresh_optimizer
        )
        assert loaded_epoch == (0 if automatic_index else epoch)
        for parameter in fresh.parameters():
            torch.testing.assert_close(
                parameter, torch.full_like(parameter, generation)
            )
        assert fresh_optimizer.param_groups[0]["lr"] == generation * 0.01

    save(1, epoch=1)
    files_before = sorted(p.name for p in tmp_path.iterdir())
    first, failed = (0, 1) if automatic_index else (1, 2)

    # Simulate the process dying part-way through writing one file of the
    # second save: some bytes reach the filesystem, then an error.
    real_open = LocalFileSystem.open

    def dying_open(self, path, mode="rb", *args, **kwargs):
        f = real_open(self, path, mode, *args, **kwargs)
        is_training_state = Path(path).name.startswith("checkpoint.")
        if "w" in mode and is_training_state == (failing_file == "training_state"):
            f.write(b"partial")
            f.close()
            raise RuntimeError("killed mid-write")
        return f

    monkeypatch.setattr(LocalFileSystem, "open", dying_open)
    with pytest.raises(RuntimeError, match="killed mid-write"):
        save(2, epoch=2)
    monkeypatch.undo()

    files_after = sorted(p.name for p in tmp_path.iterdir())
    if failing_file == "training_state":
        # The weights were complete before the training state failed.
        assert [n for n in files_after if n not in files_before] == [
            n.replace(f".0.{first}.", f".0.{failed}.")
            for n in files_before
            if not n.startswith("checkpoint.")
        ]
    else:
        assert files_after == files_before
    # A hard kill skips the cleanup and leaves the temporary file behind.
    (tmp_path / f"checkpoint.0.{failed}.pt.tmp-0123abcd").write_bytes(b"partial")
    assert_resumes(1, epoch=1)

    # The resumed run saves new weights (generation 3) for the same epoch; they
    # must come back with their own training state, not the leftover weights.
    save(3, epoch=2)
    assert_resumes(3, epoch=2)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_compiled_model_checkpointing(
    tmp_path, device, rtol: float = 1e-3, atol: float = 1e-3
):
    """Ensure save/load utilities strip torch.compile wrappers correctly."""

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA not available in the test environment")

    from physicsnemo.utils import load_checkpoint, save_checkpoint

    # Create and compile a simple model
    in_feats = 4
    base_model = FullyConnected(
        in_features=in_feats,
        out_features=in_feats,
        num_layers=2,
        layer_size=8,
    ).to(device)

    compiled_model = torch.compile(base_model, backend="eager")

    # Prime the compiled model (compilation happens on first run)
    sample_input = torch.randn(2, in_feats, device=device)
    original_output = compiled_model(sample_input).detach().cpu()

    # Save the compiled model; the utility should unwrap the wrapper
    ckpt_dir = tmp_path / "compiled_ckpt"
    save_checkpoint(ckpt_dir.as_posix(), models=[compiled_model])

    # Build a fresh, *uncompiled* model and load the checkpoint
    uncompiled_model = FullyConnected(
        in_features=in_feats,
        out_features=in_feats,
        num_layers=2,
        layer_size=8,
    ).to(device)

    load_checkpoint(ckpt_dir.as_posix(), models=[uncompiled_model], device=device)

    new_output = uncompiled_model(sample_input).detach().cpu()

    assert torch.allclose(original_output, new_output, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "model_generator",
    [lambda: FullyConnected(4, 8, 4, num_layers=2), lambda: nn.Linear(4, 4)],
    ids=["physicsnemo", "pytorch"],
)
@pytest.mark.parametrize(
    "wrap", [lambda m: m, nn.DataParallel], ids=["module", "dataparallel"]
)
def test_checkpoint_single_compiled_model(tmp_path, model_generator, wrap):
    """A compiled model passed on its own saves and loads like the plain model."""

    def saved_state_dicts(path):
        return {
            file_name: _extract_mdlus_state_dict(str(path / file_name), "cpu")
            if file_name.endswith(".mdlus")
            else torch.load(path / file_name, weights_only=False)
            for file_name in sorted(os.listdir(path))
        }

    model = model_generator()
    compiled = torch.compile(wrap(model), backend="eager")
    restored = torch.compile(wrap(model_generator()), backend="eager")
    save_checkpoint(str(tmp_path / "plain"), models=model, epoch=1)
    save_checkpoint(str(tmp_path / "compiled"), models=compiled, epoch=1)

    plain = saved_state_dicts(tmp_path / "plain")
    saved = saved_state_dicts(tmp_path / "compiled")
    assert plain.keys() == saved.keys()
    for name, state_dict in saved.items():
        assert state_dict.keys() == plain[name].keys()

    load_checkpoint(str(tmp_path / "compiled"), models=restored, epoch=1)
    for original_parameter, restored_parameter in zip(
        model.parameters(), restored.parameters()
    ):
        torch.testing.assert_close(original_parameter, restored_parameter)


def test_checkpoint_empty_container(tmp_path):
    """An empty container module is saved and loaded, not skipped."""
    save_checkpoint(str(tmp_path), models=nn.ModuleList(), epoch=1)
    assert "ModuleList.0.1.pt" in os.listdir(tmp_path)
    load_checkpoint(str(tmp_path), models=nn.ModuleList(), epoch=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "kwargs, step_device",
    [({}, "cpu"), ({"fused": True}, "cuda"), ({"capturable": True}, "cuda")],
    ids=("default", "fused", "capturable"),
)
def test_load_checkpoint_keeps_adam_step_on_cpu(tmp_path, kwargs, step_device):
    """A resumed AdamW keeps its step counts where a fresh one keeps them.

    A default AdamW keeps them on the CPU: on the GPU, every later optimizer step
    would read each count back with a host sync. The rest of the state is restored
    bitwise on the parameters' device.
    """
    source = nn.Linear(8, 8).cuda()
    optimizer = torch.optim.AdamW(source.parameters(), **kwargs)
    source(torch.randn(4, 8, device="cuda")).sum().backward()
    optimizer.step()
    save_checkpoint(tmp_path, models=source, optimizer=optimizer, epoch=1)

    fresh = nn.Linear(8, 8).cuda()
    fresh_optimizer = torch.optim.AdamW(fresh.parameters(), **kwargs)
    restored_epoch = load_checkpoint(
        tmp_path, models=fresh, optimizer=fresh_optimizer, device="cuda"
    )
    assert restored_epoch == 1
    for p, q in zip(source.parameters(), fresh.parameters()):
        saved, restored = optimizer.state[p], fresh_optimizer.state[q]
        assert restored["step"].device.type == step_device
        for key in ("exp_avg", "exp_avg_sq"):
            assert restored[key].device == q.device
            assert torch.equal(restored[key], saved[key])
        assert torch.equal(restored["step"].cpu(), saved["step"].cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_load_checkpoint_combined_optimizer_placement(tmp_path):
    """In a CombinedOptimizer, the default AdamW's step counts stay on the CPU.

    Other tensors still land on ``device``, such as the tensor ``lr`` that a
    capturable AdamW keeps in its ``param_groups``.
    """

    def make():
        model = nn.Linear(8, 8).cuda()
        lr = torch.tensor(1e-3, device="cuda")
        optimizer = CombinedOptimizer(
            [
                torch.optim.AdamW([model.weight]),
                torch.optim.AdamW([model.bias], lr=lr, capturable=True),
            ]
        )
        return model, optimizer

    source, optimizer = make()
    source(torch.randn(4, 8, device="cuda")).sum().backward()
    optimizer.step()
    save_checkpoint(tmp_path, models=source, optimizer=optimizer, epoch=1)

    fresh, fresh_optimizer = make()
    load_checkpoint(tmp_path, models=fresh, optimizer=fresh_optimizer, device="cuda")
    default, capturable = fresh_optimizer.optimizers
    assert default.state[fresh.weight]["step"].device.type == "cpu"
    assert capturable.state[fresh.bias]["step"].device.type == "cuda"
    assert capturable.param_groups[0]["lr"].device.type == "cuda"
