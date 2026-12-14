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

"""Startup and single-writer checks for distributed reservoir training."""

import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from nof import distributed
from nof.distributed import forecast_device, launch_cli, matching_workers, primary_io


def _publication_failure(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        # A caller-owned group can span machines without torchrun metadata.
        with (
            patch("socket.gethostname", return_value=f"host-{rank}"),
            pytest.raises(ValueError, match="one machine"),
            forecast_device("cpu"),
        ):
            pytest.fail("A process group on different hosts was admitted")
        with forecast_device("cpu") as device:
            assert device == torch.device("cpu")
            with matching_workers("matching") as identity:
                identity["field"] = "pressure"
            with pytest.raises(ValueError, match="workers disagree"):
                with matching_workers("divergent") as identity:
                    identity["seed"] = rank
            with pytest.raises((ValueError, OSError), match="missing local corpus"):
                with matching_workers("data"):
                    if rank:
                        raise OSError("missing local corpus")
            expected = OSError if rank == 0 else RuntimeError
            with pytest.raises(expected, match="test publication error"):
                with primary_io() as owner:
                    assert owner == (rank == 0)
                    if owner:
                        raise OSError("test publication error")
        # The original group remains usable after the nested context exits.
        seen = torch.ones(1)
        dist.all_reduce(seen)
        assert seen.item() == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="requires the Gloo backend",
)
def test_primary_publication_failure_reaches_peers(tmp_path):
    """A failed writer raises on both ranks before either can enter the next epoch."""
    mp.spawn(_publication_failure, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_worker_cli_metadata_is_private(tmp_path, monkeypatch, capsys):
    """Keep the requested run directory while disabling duplicate logs and metadata."""
    shared = tmp_path / "hydra-run"
    original = ["train.py", f"hydra.run.dir={shared.as_posix()}"]
    monkeypatch.setattr(sys, "argv", original.copy())
    visited = []

    def main():
        visited.append(sys.argv.copy())
        print("training result")

    monkeypatch.setenv("RANK", "0")
    launch_cli(main)
    assert capsys.readouterr().out == "training result\n"
    monkeypatch.setenv("RANK", "1")
    launch_cli(main)
    assert capsys.readouterr().out == ""
    assert sys.argv == original
    assert visited == [
        original,
        [*original, "hydra.output_subdir=null", "hydra/job_logging=disabled"],
    ]


@pytest.mark.parametrize("packed", [False, True], ids=["two-branch", "fno3d"])
def test_spatial_lifts_match_serial_first_forecast(packed):
    """Each model's channel widths and initial values agree with its native forward."""
    from nof.experiment import _initialize_lifts
    from nof.forecast import predict_from_state
    from nof.models import build_field_model

    from .test_experiment import _small
    from .test_fno3d import _small_fno
    from .test_prepared_field import _compose

    overrides = _small_fno() if packed else _small()
    arch = _compose("train", overrides)["arch"]
    arch["out_channels"] = 2
    arch["branch1"]["encoder"] = {"type": "conv", "lift_layers": 2}
    forcing = torch.ones(1, 3, 3, 3, 1, 5)
    state = torch.ones(1, 3, 3, 3, 1, 2)
    predictions = []
    for upfront in (False, True):
        torch.manual_seed(93)
        model = build_field_model(arch).eval()
        if upfront:
            _initialize_lifts(model, forcing.shape[-1], state.shape[-1])
            assert all(not torch.nn.parameter.is_lazy(p) for p in model.parameters())
        with torch.no_grad():
            predictions.append(predict_from_state(model, forcing, state, torch.ones(1)))
    torch.testing.assert_close(*predictions, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("requested", "visible", "nccl"),
    [("auto", 1, True), ("auto", 2, False), ("cpu", 2, True)],
)
def test_two_local_workers_select_cpu(monkeypatch, requested, visible, nccl):
    """A two-process laptop launch should use Gloo when CUDA is unsuitable."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    started = []
    stopped = []
    backend = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: False,
        is_gloo_available=lambda: True,
        is_nccl_available=lambda: nccl,
        init_process_group=lambda backend: started.append(backend),
        destroy_process_group=lambda: stopped.append(True),
    )
    monkeypatch.setattr(distributed, "dist", backend)
    with forecast_device(requested) as device:
        assert device.type == "cpu"
        assert started == ["gloo"]
    assert stopped == [True]


@pytest.mark.parametrize("has_cuda", [False, True])
def test_serial_auto_without_distributed_bindings(monkeypatch, has_cuda):
    """Ordinary Python accepts the locally available device with a serial build."""
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_cuda)
    # A serial-only PyTorch build exposes availability without the group APIs.
    monkeypatch.setattr(
        distributed, "dist", SimpleNamespace(is_available=lambda: False)
    )
    with forecast_device("auto") as device:
        assert device.type == ("cuda" if has_cuda else "cpu")
        assert distributed.rank() == 0 and distributed.world_size() == 1


def test_multiple_workers_require_distributed_support(monkeypatch):
    """Refuse the launch before touching an absent process-group API."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(
        distributed, "dist", SimpleNamespace(is_available=lambda: False)
    )
    with (
        pytest.raises(ValueError, match="distributed support"),
        forecast_device("auto"),
    ):
        pytest.fail("unavailable workers were admitted")


def test_cpu_workers_require_gloo(monkeypatch):
    """An explicit CPU launch identifies the missing backend before rendezvous."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    backend = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: False,
        is_gloo_available=lambda: False,
    )
    monkeypatch.setattr(distributed, "dist", backend)
    with pytest.raises(ValueError, match="Gloo"), forecast_device("cpu"):
        pytest.fail("CPU workers were admitted without Gloo")


def test_torchrun_requires_one_machine_before_rendezvous(monkeypatch):
    """Local trajectory checks are valid only when both workers share a host."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    backend = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: False,
        is_gloo_available=lambda: True,
        init_process_group=lambda **kw: pytest.fail(
            "A multi-node launch reached rendezvous"
        ),
    )
    monkeypatch.setattr(distributed, "dist", backend)
    with pytest.raises(ValueError, match="one machine"), forecast_device("cpu"):
        pytest.fail("A multi-node launch was admitted")
