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

"""Unit tests for `src/train.py`'s private TensorDict-aware helpers and for `src/output_normalize.py`.

``TensorDict`` is not a ``dict`` subclass, so the bare
``isinstance(obj, dict)`` branches in the recipe's recursive helpers
must be paired with explicit ``isinstance(obj, TensorDict)`` branches
for TD inputs to be walked at all. These tests pin that explicit
handling for:

- :func:`train._walk_batch_for_logging`: must yield ``(name, tensor)``
  pairs from TensorDict leaves -- including correctly producing dotted
  paths for nested TDs via ``TD.flatten_keys('.')``.
- :func:`output_normalize.normalize_output_to_tensordict`: routes a
  model output (``Mesh`` or ``(B, N, C)`` tensor) to a per-target
  TensorDict, with clear error messages on shape / channel-count
  mismatches.
- :func:`train._reduce_and_average`: averages rank-local loss / metric
  sums over the global sample count (used per epoch); its
  single-process path must equal plain ``total_loss / n`` + per-leaf
  ``sum / n`` averaging.
- :func:`train._run_epoch`: each step's values are logged without a host
  sync (:class:`~physicsnemo.utils.logging.NonBlockingLogger`), and every
  step is logged once, in order, with the values the blocking per-step
  readback gave.

(The analogous tests for the shared, tensorboard-free
:func:`utils.recursive_to_device` live in ``test_utils.py``, outside
this module's tensorboard skip guard.)
"""

from __future__ import annotations

import os
import socket
import time
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from tensordict import TensorDict

from physicsnemo.utils.logging import NonBlockingLogger

### `train.py` imports `torch.utils.tensorboard.SummaryWriter` at module
### load, which transitively requires the `tensorboard` package. That
### dep is not declared in pyproject.toml; CI / training environments
### have it installed, but bare dev sandboxes might not. Skip cleanly.
### `output_normalize` itself is tensorboard-free, so we import it
### directly (no skip).
pytest.importorskip("tensorboard")

import train  # noqa: E402  -- monkeypatch module globals in focused tests
from loss import LossCalculator  # noqa: E402
from metrics import MetricCalculator  # noqa: E402
from output_normalize import normalize_output_to_tensordict  # noqa: E402
from train import (  # noqa: E402  -- after the skip guard
    _reduce_and_average,
    _run_epoch,
    _skip_nan,
    _walk_batch_for_logging,
    forward_pass,
)

from physicsnemo.mesh import Mesh  # noqa: E402  -- after the importorskip guard

### ---------------------------------------------------------------------------
### forward_pass: the batch's target_measure reaches the loss and the metrics
### ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "measure_weighted,expected_mse,expected_mae", [(True, 1.0, 0.5), (False, 2.0, 1.0)]
)
def test_forward_pass_weights_loss_and_metrics_by_target_measure(
    measure_weighted, expected_mse, expected_mae
):
    """The erroneous point holds a quarter of the measure: weighted MSE is 1 and
    MAE 0.5, against 2 and 1 per point."""
    predictions = torch.tensor([[[1.0], [3.0]]], requires_grad=True)
    target_config = {"pressure": "scalar"}
    batch = {
        "forward_kwargs": {"input": predictions},
        "targets": TensorDict({"pressure": torch.ones(1, 2)}, batch_size=[1, 2]),
        "target_measure": torch.tensor([[3.0, 1.0]]),
    }
    loss, _, metrics = forward_pass(
        batch,
        torch.nn.Identity(),
        "float32",
        LossCalculator(target_config, "mse", measure_weighted=measure_weighted),
        MetricCalculator(
            target_config, metrics=["mae"], measure_weighted=measure_weighted
        ),
        output_type="tensors",
        target_config=target_config,
    )
    assert loss.item() == pytest.approx(expected_mse)
    assert metrics["pressure_mae"].item() == pytest.approx(expected_mae)


### ---------------------------------------------------------------------------
### _walk_batch_for_logging
### ---------------------------------------------------------------------------


class TestWalkBatchForLogging:
    """Tests for `_walk_batch_for_logging`."""

    def test_yields_from_tensordict_leaves(self):
        """Bare TD input yields one entry per leaf with the leaf path."""
        td = TensorDict(
            {"pressure": torch.zeros(5), "wss": torch.zeros(5, 3)},
            batch_size=[5],
        )

        items = dict(_walk_batch_for_logging(td))
        assert set(items) == {"pressure", "wss"}
        assert items["pressure"].shape == torch.Size([5])
        assert items["wss"].shape == torch.Size([5, 3])

    def test_dict_containing_tensordict_yields_dotted_keys(self):
        """Nested dict -> TD -> leaves: keys come back dot-joined."""
        batch = {
            "targets": TensorDict(
                {"pressure": torch.zeros(5), "wss": torch.zeros(5, 3)},
                batch_size=[5],
            ),
        }

        items = dict(_walk_batch_for_logging(batch))
        ### Without the TD branch in the walker, neither `targets.pressure`
        ### nor `targets.wss` would appear in the output.
        assert set(items) == {"targets.pressure", "targets.wss"}
        assert items["targets.pressure"].shape == torch.Size([5])

    def test_walk_handles_nested_tensordict_via_flatten_keys(self):
        """A TD nested under another TD: ``flatten_keys`` produces dotted paths.

        This exercises the idiomatic-TD path: ``flatten_keys('.')`` on a
        nested TD returns a flat TD whose keys are dotted leaf paths.
        Without that delegation, a manual ``.items()`` walk would still
        work for flat TDs but would silently mishandle nested ones.
        """
        td = TensorDict(
            {
                "scalar": torch.zeros(3),
                "nested": TensorDict({"x": torch.zeros(3)}, batch_size=[3]),
            },
            batch_size=[3],
        )
        items = dict(_walk_batch_for_logging(td))
        assert set(items) == {"scalar", "nested.x"}
        ### And under a plain dict prefix, paths cascade correctly:
        items_with_prefix = dict(_walk_batch_for_logging({"targets": td}))
        assert set(items_with_prefix) == {"targets.scalar", "targets.nested.x"}


### ---------------------------------------------------------------------------
### normalize_output_to_tensordict
### ---------------------------------------------------------------------------


class TestNormalizeOutputToTensordict:
    """Tests for `normalize_output_to_tensordict`."""

    def test_tensors_output_three_dim_splits_correctly(self):
        """Standard (B, N, total_C) output splits into per-field leaves."""
        target_config = {"pressure": "scalar", "wss": "vector"}
        out = torch.randn(1, 50, 4)  # 1 scalar + 1 vector(3) = 4 channels
        td = normalize_output_to_tensordict(out, target_config, "tensors")
        assert tuple(td["pressure"].shape) == (1, 50)  # squeezed scalar
        assert tuple(td["wss"].shape) == (1, 50, 3)
        assert td.batch_size == torch.Size([1, 50])

    def test_tensors_output_two_dim_raises_clearly(self):
        """Two-D output (missing channel dim) raises a clear shape error.

        A ``(B, N)`` output for a single-scalar target is a config bug:
        without the explicit ``ndim < 3`` guard the per-element axis ``N``
        gets compared to the expected channel count ``C``, yielding a
        confusing "channel dim ``N`` does not match expected ``1``" error.
        The guard surfaces the actual problem (missing trailing channel
        dimension) directly.
        """
        target_config = {"pressure": "scalar"}
        out = torch.randn(1, 50)
        with pytest.raises(ValueError, match=r"expects a \(B, N, C\) tensor"):
            normalize_output_to_tensordict(out, target_config, "tensors")

    def test_tensors_output_channel_mismatch_still_raises(self):
        """Three-D output with wrong channel count still raises the channel error."""
        target_config = {"pressure": "scalar"}
        out = torch.randn(1, 50, 3)  # expected 1 channel
        with pytest.raises(ValueError, match="does not match the expected"):
            normalize_output_to_tensordict(out, target_config, "tensors")

    def test_mesh_output_extracts_target_fields(self):
        """Mesh output: ``point_data.select(*target_config)`` keeps batch_size [N]."""
        target_config = {"pressure": "scalar", "wss": "vector"}
        mesh = Mesh(
            points=torch.randn(7, 3),
            point_data={
                "pressure": torch.randn(7),
                "wss": torch.randn(7, 3),
                ### A non-target field that must NOT appear in the result.
                "extra": torch.randn(7),
            },
        )
        td = normalize_output_to_tensordict(mesh, target_config, "mesh")
        assert set(td.keys()) == {"pressure", "wss"}
        assert td.batch_size == torch.Size([7])

    def test_mesh_output_missing_target_raises(self):
        """Missing target field on a Mesh output is reported clearly."""
        target_config = {"pressure": "scalar"}
        mesh = Mesh(points=torch.randn(7, 3), point_data={"other": torch.randn(7)})
        with pytest.raises(KeyError, match="missing target fields"):
            normalize_output_to_tensordict(mesh, target_config, "mesh")


### ---------------------------------------------------------------------------
### _reduce_and_average
### ---------------------------------------------------------------------------


class TestReduceAndAverage:
    """Tests for `_reduce_and_average` (single-process path).

    The distributed branch is gated on an initialized process group with
    ``world_size > 1``; with no group initialized these tests exercise the
    pure-local path, which must stay equivalent to the previous
    ``total_loss / n`` + per-leaf ``sum / n`` averaging it replaced. The
    collective branch mirrors the already-shipped ``infer._allreduce_sums``
    and is validated by inspection.
    """

    @staticmethod
    def _epoch_sums() -> tuple[TensorDict, TensorDict]:
        """A representative pair of 0-D (epoch-accumulated) sum TensorDicts."""
        losses_td = TensorDict(
            {"pressure": torch.tensor(6.0), "wss": torch.tensor(9.0)},
        )
        metrics_td = TensorDict(
            {"pressure_l2": torch.tensor(3.0), "wss_mae": torch.tensor(12.0)},
        )
        return losses_td, metrics_td

    def test_single_process_divides_sums_by_local_count(self):
        """No process group: global average == local sum / n_local.

        ``loss_sum`` is passed as a 0-D tensor (matching the on-device epoch
        accumulator); the reducer returns Python floats.
        """
        losses_td, metrics_td = self._epoch_sums()
        avg_loss, avg_losses, avg_metrics = _reduce_and_average(
            torch.tensor(15.0), losses_td, metrics_td, 3
        )
        assert avg_loss == pytest.approx(5.0)
        assert avg_losses == pytest.approx({"pressure": 2.0, "wss": 3.0})
        assert avg_metrics == pytest.approx({"pressure_l2": 1.0, "wss_mae": 4.0})

    def test_none_sentinel_returns_loss_only(self):
        """The "no steps seeded" sentinel (either TD ``None``) yields (loss / n, {}, {})."""
        loss, losses, metrics = _reduce_and_average(torch.tensor(8.0), None, None, 2)
        assert loss == pytest.approx(4.0)
        assert losses == {} and metrics == {}
        ### A single ``None`` is enough to trip the sentinel.
        losses_td, _ = self._epoch_sums()
        loss, losses, metrics = _reduce_and_average(
            torch.tensor(8.0), losses_td, None, 2
        )
        assert loss == pytest.approx(4.0)
        assert losses == {} and metrics == {}

    def test_metric_counts_skip_nan_metrics(self):
        """With counts, a NaN metric (no finite target) is left out of its mean."""
        steps = [
            TensorDict({"a_l2": torch.tensor(1.0), "b_l2": torch.tensor(b)})
            for b in (2.0, float("nan"), 4.0)
        ]
        parts = [_skip_nan(m) for m in steps]
        sums = parts[0][0] + parts[1][0] + parts[2][0]
        counts = parts[0][1] + parts[1][1] + parts[2][1]
        _, _, means = _reduce_and_average(
            torch.tensor(0.0), TensorDict(), sums, 3, metric_counts=counts
        )
        assert means == pytest.approx({"a_l2": 1.0, "b_l2": 3.0})
        ### One step whose field has no finite target: NaN, not 0.
        _, _, step = _reduce_and_average(
            torch.tensor(0.0),
            TensorDict(),
            parts[1][0],
            1,
            metric_counts=parts[1][1],
        )
        assert step["a_l2"] == 1.0 and step["b_l2"] != step["b_l2"]

    def test_zero_local_count_avoids_zero_division(self):
        """``n_local == 0`` (a step-less epoch) divides by 1, not 0."""
        loss, losses, metrics = _reduce_and_average(torch.tensor(7.0), None, None, 0)
        assert loss == pytest.approx(7.0)
        assert losses == {} and metrics == {}

    def test_val_epoch_skips_a_field_without_finite_targets(self):
        """A batch whose field is all NaN leaves that field's epoch metric alone."""
        targets = {"a": "scalar", "b": "scalar"}

        def batch(b: float) -> dict:
            values = {"a": torch.ones(1, 4), "b": torch.full((1, 4), b)}
            return {
                "forward_kwargs": {"input": torch.zeros(1, 4, 2)},
                "targets": TensorDict(values, batch_size=[1, 4]),
            }

        _, averages = _run_epoch(
            [batch(2.0), batch(float("nan"))],
            torch.nn.Identity(),
            LossCalculator(targets, mask_nonfinite_targets=True),
            MetricCalculator(targets, metrics=["mae"], mask_nonfinite_targets=True),
            SimpleNamespace(info=lambda *_: None),
            0,
            OmegaConf.create({"precision": "float32", "profile": False}),
            SimpleNamespace(rank=0, device="cpu"),
            mode="val",
            output_type="tensors",
            target_config=targets,
        )
        assert averages["b_mae"] == pytest.approx(2.0)
        assert averages["a_mae"] == pytest.approx(1.0)


### ---------------------------------------------------------------------------
### _run_epoch: per-step readback
### ---------------------------------------------------------------------------

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA not available"
        ),
    ),
]


class _HeldLogger(NonBlockingLogger):
    """A :class:`NonBlockingLogger` whose copies land only when it is flushed
    with a wait, as if the GPU ran behind for the whole epoch."""

    def flush(self, *, wait=True):
        if wait:
            super().flush(wait=True)


def _hold_records(monkeypatch):
    """Make :func:`train._run_epoch` log through :class:`_HeldLogger`."""
    monkeypatch.setattr(train, "NonBlockingLogger", _HeldLogger)


def _run_test_epoch(
    monkeypatch,
    loader,
    device,
    *,
    mode,
    profile=False,
    reference=True,
    writer=None,
    mask=False,
    real_forward=False,
    ema_decay=None,
):
    """Run one :func:`train._run_epoch` with a one-weight model and SGD (and an EMA
    of its weight at ``ema_decay``).

    ``train.forward_pass`` is patched to return step-dependent loss and
    metric values; returns ``(jsonl records, expected per-step records)``,
    where the expected values are each step's own values, read with
    ``.item()``: on one process they are the all-rank means, so the reference
    shares no code with the logged path. ``reference=False`` skips that read,
    which syncs. ``mask=True`` turns
    on ``mask_nonfinite_targets`` and adds a metric that is NaN on odd steps.
    ``real_forward=True`` runs the real ``forward_pass``, ``LossCalculator`` and
    ``MetricCalculator`` on the loader's collated batches instead.
    """
    model = torch.nn.Linear(1, 1, bias=False).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    expected = []

    def forward(batch, *args, **kwargs):
        loss = (model.weight.sum() - batch["k"]) ** 2 / 3
        values = TensorDict({"loss/test": loss.detach() * 7})
        metrics = TensorDict({"test_l2": loss.detach().sqrt()})
        if mask:
            odd = batch["k"] % 2
            metrics["odd_l2"] = loss.detach() + (float("nan") if odd else 0.0)
        if reference:
            ### On one process each step's all-rank means are its own values
            ### (NaN for a metric with no finite target), read here directly.
            expected.append(
                (
                    loss.detach().item(),
                    {k: v.item() for k, v in values.items()},
                    {k: v.item() for k, v in metrics.items()},
                )
            )
        return loss, values, metrics

    targets = {"pressure": "scalar"}
    if real_forward:
        loss_calculator = LossCalculator(targets, mask_nonfinite_targets=mask)
        metric_calculator = MetricCalculator(targets, mask_nonfinite_targets=mask)
    else:
        monkeypatch.setattr(train, "forward_pass", forward)
        loss_calculator = None
        metric_calculator = SimpleNamespace(mask_nonfinite_targets=mask)
    records = []
    cfg = OmegaConf.create(
        {
            "precision": "float32",
            "profile": profile,
            "training": {"scheduler_update_mode": "step"},
        }
    )
    _run_epoch(
        loader,
        model,
        loss_calculator,
        metric_calculator,
        SimpleNamespace(info=lambda *args, **kwargs: None),
        0,
        cfg,
        SimpleNamespace(rank=0, world_size=1, device=torch.device(device)),
        mode=mode,
        output_type="tensors",
        target_config=targets,
        optimizer=optimizer,
        scheduler=scheduler,
        writer=writer,
        log_jsonl=records.append,
        ema=None
        if ema_decay is None
        else train.ExponentialMovingAverage(model, ema_decay),
    )
    return records, expected


def _check_steps(records, expected, mode, n_steps):
    """Every step is logged once, in order, bitwise equal to ``expected``."""
    steps = [r for r in records if r["phase"] == f"{mode}_step"]
    key = "global_step" if mode == "train" else "val_step"
    assert [r[key] for r in steps] == list(range(n_steps))
    for r, (loss, losses, metrics) in zip(steps, expected, strict=True):
        assert r["loss"] == loss
        assert {k: r[k] for k in losses} == losses
        assert {k: r[k] for k in metrics} == pytest.approx(
            metrics, rel=0, abs=0, nan_ok=True
        )
    assert records[-1]["phase"] == f"{mode}_summary"


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mode", ["train", "val"])
def test_every_step_logged_once_in_order_with_blocking_values(
    monkeypatch, device, mode, mask
):
    """Each of 10 steps is logged once, in order, with its own loss, losses
    and metrics read with ``.item()``, bitwise (on one process those are the
    all-rank means). On CUDA the records log as
    their copies land, and the epoch's end drains the rest. With masked
    targets, a step whose field has no finite target logs NaN for it."""
    loader = [{"k": float(k)} for k in range(10)]
    records, expected = _run_test_epoch(
        monkeypatch, loader, device, mode=mode, mask=mask
    )
    _check_steps(records, expected, mode, 10)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mode", ["train", "val"])
def test_epoch_end_drains_records_still_in_flight(monkeypatch, device, mode):
    """With no copy landed before the loop ends, the epoch's end waits for
    and logs every record, in order, before the epoch summary."""
    _hold_records(monkeypatch)
    loader = [{"k": float(k)} for k in range(7)]
    records, expected = _run_test_epoch(monkeypatch, loader, device, mode=mode)
    _check_steps(records, expected, mode, 7)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mode", ["train", "val"])
def test_iter_time_is_the_whole_iteration(monkeypatch, device, mode):
    """Every per-step record carries ``iter_time_s``, the whole iteration: on
    CUDA it includes device work the host does not wait for (a 50M-cycle GPU
    sleep queued by the loader, which ``step_time_s`` misses), off CUDA the
    loader's host time. The iteration times add up to the loop's time."""

    class Loader:
        """Five batches, each after a GPU sleep (CUDA) or a host sleep."""

        def __len__(self):
            return 5

        def __iter__(self):
            for k in range(5):
                if device == "cuda":
                    torch.cuda._sleep(50_000_000)
                else:
                    time.sleep(0.02)
                yield {"k": float(k)}

    records, _ = _run_test_epoch(
        monkeypatch, Loader(), device, mode=mode, reference=False
    )
    steps = [r for r in records if r["phase"] == f"{mode}_step"]
    (summary,) = [r for r in records if r["phase"] == f"{mode}_summary"]
    assert len(steps) == 5
    assert all(r["iter_time_s"] > 0.005 for r in steps), steps
    if device == "cuda":
        assert all(r["step_time_s"] < r["iter_time_s"] for r in steps[1:]), steps
    total = sum(r["iter_time_s"] for r in steps)
    assert 0.5 * summary["epoch_seconds"] < total <= summary["epoch_seconds"]


@pytest.mark.parametrize("device", _DEVICES)
def test_iter_time_survives_the_epoch_end_drain(monkeypatch, device):
    """Records logged by the epoch-end drain carry ``iter_time_s`` too."""
    _hold_records(monkeypatch)
    loader = [{"k": float(k)} for k in range(4)]
    records, _ = _run_test_epoch(monkeypatch, loader, device, mode="train")
    steps = [r for r in records if r["phase"] == "train_step"]
    assert len(steps) == 4 and all(r["iter_time_s"] > 0 for r in steps)


@pytest.mark.parametrize("device", _DEVICES)
def test_summary_records_epoch_cost(monkeypatch, device):
    """The epoch summary carries ``epoch_seconds``, and ``peak_memory_gib``
    on CUDA only, measured from the start of the epoch."""
    if device == "cuda":
        ### A 256 MiB tensor, freed at once, before the epoch must not count.
        torch.empty(2**28, dtype=torch.uint8, device=device)
    loader = [{"k": float(k)} for k in range(2)]
    records, _ = _run_test_epoch(monkeypatch, loader, device, mode="train")
    (summary,) = [r for r in records if r["phase"] == "train_summary"]
    assert summary["epoch_seconds"] > 0
    assert ("peak_memory_gib" in summary) == (device == "cuda")
    if device == "cuda":
        assert 0 < summary["peak_memory_gib"] < 0.25


@pytest.mark.parametrize("start", [0, 3])
def test_gc_survivors_are_frozen_once_after_the_first_epoch(
    monkeypatch, tmp_path, start
):
    """Over two epochs, :func:`train.main` runs one full collection and freezes
    the survivors, after the first epoch's validation, whether it starts at
    epoch 0 or resumes later."""
    from hydra import compose, initialize_config_dir

    events = []

    class Dist:
        """One CPU process."""

        rank, world_size, device = 0, 1, torch.device("cpu")
        initialize = staticmethod(lambda: None)

    class Loader:
        """A loader of one batch."""

        sampler, dataset = [0], [0]
        set_epoch = staticmethod(lambda epoch: None)

        def __len__(self) -> int:
            return 1

    loader = Loader()
    info = {"targets": {"pressure": "scalar"}, "metric_spatial_dims": 3}
    data = (loader, loader, None, info)
    for name, value in {
        "DistributedManager": Dist,
        "build_dataloaders": lambda cfg, **kwargs: data,
        "load_checkpoint": lambda **kwargs: start,
        "save_checkpoint": lambda **kwargs: None,
        "Profiler": nullcontext,  # its first use rebinds the epoch functions
        "train_epoch": lambda *args, **kwargs: events.append("train") or (0.0, {}),
        "val_epoch": lambda *args, **kwargs: events.append("val") or (0.0, {}),
        "gc": SimpleNamespace(
            collect=lambda: events.append("collect"),
            freeze=lambda: events.append("freeze"),
        ),
    }.items():
        monkeypatch.setattr(train, name, value)

    conf = os.path.join(os.path.dirname(train.__file__), "..", "conf")
    with initialize_config_dir(config_dir=os.path.abspath(conf), version_base=None):
        cfg = compose(
            config_name="train",
            overrides=[
                "model=transolver_surface",
                "dataset=drivaer_ml_surface",
                "+out_dim=1",
                "compile=false",
                "run_id=gc",
                f"training.num_epochs={start + 2}",
                f"output_dir={tmp_path}",
            ],
        )
    cfg.model = {"_target_": "torch.nn.Linear", "in_features": 1, "out_features": 1}
    train.main(cfg)
    assert events == ["train", "val", "collect", "freeze", "train", "val"]


def test_profile_stop_drains_its_records(monkeypatch):
    """Under ``cfg.profile`` the loop stops after step ``_PROFILE_MAX_STEPS``
    and the epoch's end still logs every step it ran."""
    _hold_records(monkeypatch)
    loader = [{"k": float(k)} for k in range(train._PROFILE_MAX_STEPS + 5)]
    records, _ = _run_test_epoch(monkeypatch, loader, "cpu", mode="train", profile=True)
    steps = [r["global_step"] for r in records if r["phase"] == "train_step"]
    assert steps == list(range(train._PROFILE_MAX_STEPS + 1))


def _scalar_recorder(monkeypatch) -> tuple[SimpleNamespace, list]:
    """A stand-in TensorBoard writer and the list of ``(tag, value, global_step)``
    it is given: a step's record (``train._log_step_to_tensorboard``) and the
    epoch's scalars (``add_scalar``)."""
    scalars = []
    monkeypatch.setattr(
        train,
        "_log_step_to_tensorboard",
        lambda writer, values, global_step: scalars.extend(
            (tag, value, global_step) for tag, value in values.items()
        ),
    )
    writer = SimpleNamespace(
        add_scalar=lambda tag, value, global_step: scalars.append(
            (tag, value, global_step)
        )
    )
    return writer, scalars


def test_step_record_is_written_by_write_tensorboard_scalars(monkeypatch):
    """A step's scalars go to TensorBoard in one
    :func:`~physicsnemo.utils.logging.write_tensorboard_scalars` call, and nowhere without
    a writer."""
    calls = []
    monkeypatch.setattr(
        train, "write_tensorboard_scalars", lambda *args: calls.append(args)
    )
    writer, values = object(), {"iteration/loss/total": 0.5, "iteration/lr": 1e-3}
    train._log_step_to_tensorboard(writer, values, 7)
    train._log_step_to_tensorboard(None, values, 8)
    assert calls == [(writer, values, 7)]


def test_error_does_not_wait_for_records_in_flight(monkeypatch):
    """When a step raises, the error propagates, and the epoch does not wait
    for the records still in flight (here, all of them) to log them."""
    _hold_records(monkeypatch)
    writer, scalars = _scalar_recorder(monkeypatch)

    class Loader:
        """Five batches, then an error."""

        def __len__(self):
            return 7

        def __iter__(self):
            yield from ({"k": float(k)} for k in range(5))
            raise RuntimeError("step failed")

    with pytest.raises(RuntimeError, match="step failed"):
        _run_test_epoch(monkeypatch, Loader(), "cpu", mode="train", writer=writer)
    assert scalars == []


def test_lr_is_read_at_its_own_step(monkeypatch):
    """A record logged late carries the lr right after its own step's
    scheduler step, not the lr when it is logged, in TensorBoard and in the
    JSONL step records; the epoch summary carries the last step's."""
    _hold_records(monkeypatch)
    writer, scalars = _scalar_recorder(monkeypatch)
    loader = [{"k": float(k)} for k in range(7)]
    records, _ = _run_test_epoch(
        monkeypatch, loader, "cpu", mode="train", writer=writer
    )
    lrs = [(step, value) for tag, value, step in scalars if tag == "iteration/lr"]
    assert lrs == [(i, 0.1 * 0.5 ** (i + 1)) for i in range(7)]
    steps = [(r["global_step"], r["lr"]) for r in records if r["phase"] == "train_step"]
    assert steps == lrs
    (summary,) = [r for r in records if r["phase"] == "train_summary"]
    assert summary["lr"] == lrs[-1][1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("ema_decay", [None, 0.9])
def test_train_steps_do_not_sync_with_the_device(monkeypatch, ema_decay):
    """From the first batch to the loader's end, no step syncs the host with
    the device, with or without an EMA of the weights: torch's sync debug
    mode raises on any flagged sync, and explicit event, stream and device
    waits (which it does not flag) are counted. Only the epoch-end drain may
    wait. The steps run the real ``forward_pass``, loss and metrics, weighted
    by area, with masked targets."""
    waits = []
    in_steps = False
    for owner, name in (
        (torch.cuda.Event, "synchronize"),
        (torch.cuda.Stream, "synchronize"),
        (torch.cuda, "synchronize"),
    ):
        original = getattr(owner, name)

        def counted(*args, _original=original, _name=f"{owner}.{name}", **kwargs):
            if in_steps:
                waits.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    class Loader:
        """Twelve batches, with the sync checks on while the loop runs."""

        def __len__(self):
            return 12

        def __iter__(self):
            nonlocal in_steps
            in_steps = True
            previous = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                for k in range(12):
                    pressure = torch.randn(1, 64, device="cuda")
                    pressure[:, : k % 3 * 32] = float("nan")  # all NaN when k % 3 == 2
                    yield {
                        "forward_kwargs": {
                            "input": torch.randn(1, 64, 1, device="cuda")
                        },
                        "targets": TensorDict(
                            {"pressure": pressure}, batch_size=[1, 64]
                        ),
                        "target_measure": torch.rand(1, 64, device="cuda"),
                    }
            finally:
                torch.cuda.set_sync_debug_mode(previous)
                in_steps = False

    records, _ = _run_test_epoch(
        monkeypatch,
        Loader(),
        "cuda",
        mode="train",
        reference=False,
        mask=True,
        real_forward=True,
        ema_decay=ema_decay,
    )
    assert waits == []
    steps = [r["global_step"] for r in records if r["phase"] == "train_step"]
    assert steps == list(range(12))


def _step_log_rank(rank, port):
    """One rank of :func:`test_step_log_is_the_all_rank_mean`."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        loss = torch.tensor(1.37 * (rank + 1))
        losses = TensorDict({"loss/test": loss * 7})
        ### rank0_l2 has a finite target on rank 0 only, so its mean is rank 0's.
        nan = torch.tensor(float("nan"))
        metrics, counts = _skip_nan(
            TensorDict({"test_l2": loss.sqrt(), "rank0_l2": loss if rank == 0 else nan})
        )
        logged = []
        values = {
            "loss": loss,
            "losses": losses,
            "metrics": metrics,
            "metric_counts": counts,
        }
        with NonBlockingLogger(logged.append, reduce_op=dist.ReduceOp.AVG) as logger:
            logger.log(values)
        ### Each rank computes both ranks' values, so the all-rank means are
        ### known without the logger: the float32 sum of the two, halved.
        both = [torch.tensor(1.37 * (r + 1)) for r in range(2)]

        def mean(f):
            return ((f(both[0]) + f(both[1])) / 2).item()

        assert train._step_means(logged[0]) == (
            mean(lambda t: t),
            {"loss/test": mean(lambda t: t * 7)},
            {"test_l2": mean(torch.sqrt), "rank0_l2": torch.tensor(1.37).item()},
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available()
    or not dist.is_gloo_available()
    or "spawn" not in mp.get_all_start_methods(),
    reason="needs gloo and the spawn start method",
)
def test_step_log_is_the_all_rank_mean():
    """Across two CPU ranks with different values, each step's logged values
    are the all-rank means, computed without the logger. A metric whose
    target is finite on one rank only averages over that rank."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_step_log_rank, args=(port,), nprocs=2)


### ---------------------------------------------------------------------------
### The EMA of the weights (training.ema_decay)
### ---------------------------------------------------------------------------


def _ema_setup(seed: int = 0):
    """A two-weight linear model, SGD with momentum and a per-step StepLR; each
    optimizer step's weights are recorded in the returned list."""
    torch.manual_seed(seed)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    after = []
    optimizer.register_step_post_hook(
        lambda *_: after.append([p.detach().clone() for p in model.parameters()])
    )
    return model, optimizer, scheduler, after


def _ema_epoch(monkeypatch, model, mode, ks, ema, optimizer=None, scheduler=None):
    """One :func:`train._run_epoch` (through ``val_epoch`` in val mode) over the
    batches ``{"k": k}`` with a squared-error loss of the model at ``[k, 1]``;
    returns the model's weight at each forward."""
    seen = []

    def forward(batch, *args, **kwargs):
        seen.append(model.weight.detach().clone())
        loss = (model(torch.tensor([[batch["k"], 1.0]])).sum() - 1.0) ** 2
        return loss, TensorDict({"loss/test": loss.detach()}), TensorDict({})

    monkeypatch.setattr(train, "forward_pass", forward)
    cfg = OmegaConf.create(
        {
            "precision": "float32",
            "profile": False,
            "training": {"scheduler_update_mode": "step"},
        }
    )
    args = (
        [{"k": float(k)} for k in ks],
        model,
        None,
        SimpleNamespace(mask_nonfinite_targets=False),
        SimpleNamespace(info=lambda *args, **kwargs: None),
        0,
        cfg,
        SimpleNamespace(rank=0, world_size=1, device=torch.device("cpu")),
    )
    kw = dict(output_type="tensors", target_config={"pressure": "scalar"}, ema=ema)
    if mode == "val":
        train.val_epoch(*args, **kw)
    else:
        train.train_epoch(*args[:2], optimizer, scheduler, *args[2:], **kw)
    return seen


def test_an_ema_of_the_weights_leaves_the_training_bitwise(monkeypatch):
    """Training with an EMA of the weights trains the weights it trains without one
    (``ema=None``, the path of ``ema_decay: null``), bitwise at every step, and its
    averages are the bias-corrected EMA of the weights after each optimizer step:
    after ``t`` steps, the weights after step ``s`` weigh
    ``(1 - decay) * decay**(t - s)``, normalized to sum to one."""
    weights = []
    for decay in (None, 0.9):
        model, optimizer, scheduler, after = _ema_setup()
        ema = None if decay is None else train.ExponentialMovingAverage(model, decay)
        _ema_epoch(monkeypatch, model, "train", range(5), ema, optimizer, scheduler)
        weights.append(after)
    assert all(
        torch.equal(a, b)
        for x, y in zip(*weights, strict=True)
        for a, b in zip(x, y, strict=True)
    )
    w = [0.1 * 0.9 ** (len(after) - s) for s in range(1, len(after) + 1)]
    hand = [
        sum(ws * step[i].double() for ws, step in zip(w, after)) / sum(w)
        for i in range(len(after[0]))
    ]
    for got, want in zip(ema.buffers(), hand, strict=True):
        torch.testing.assert_close(got.double(), want, rtol=1e-6, atol=1e-7)


def test_validation_reads_the_averages_and_leaves_the_weights(monkeypatch):
    """``val_epoch`` with an EMA runs every forward on the averages, and the model
    holds its own weights again after it, bitwise."""
    model, optimizer, scheduler, _ = _ema_setup()
    ema = train.ExponentialMovingAverage(model, 0.5)
    _ema_epoch(monkeypatch, model, "train", range(3), ema, optimizer, scheduler)
    weight, average = model.weight.detach().clone(), ema.average_0.clone()
    assert not torch.equal(weight, average)
    seen = _ema_epoch(monkeypatch, model, "val", range(2), ema)
    assert all(torch.equal(w, average) for w in seen) and len(seen) == 2
    assert torch.equal(model.weight, weight)
    assert torch.equal(ema.average_0, average)


def test_a_resume_continues_the_ema_exactly(monkeypatch, tmp_path):
    """Three steps, a checkpoint, a resume into a fresh model and three more steps
    are six steps straight, bitwise: the weights, the averages and the optimizer.
    The model's file holds the trained weights, the EMA's file the averages. A
    resume without ``ema_decay`` continues the trained weights, and one with
    ``ema_decay`` from a run saved without an EMA raises."""
    model, optimizer, scheduler, _ = _ema_setup()
    ema = train.ExponentialMovingAverage(model, 0.9)
    _ema_epoch(monkeypatch, model, "train", range(6), ema, optimizer, scheduler)

    first, opt1, sch1, _ = _ema_setup()
    ema1 = train.ExponentialMovingAverage(first, 0.9)
    _ema_epoch(monkeypatch, first, "train", range(3), ema1, opt1, sch1)
    path = tmp_path / "checkpoints"
    args = dict(path=path, optimizer=opt1, scheduler=sch1, scaler=None)
    train.save_checkpoint(**args, models=[first, ema1], epoch=1)
    saved = torch.load(path / "Linear.0.1.pt")
    assert all(torch.equal(saved[n], p) for n, p in first.named_parameters())

    resumed, opt2, sch2, _ = _ema_setup(seed=1)
    ema2 = train.ExponentialMovingAverage(resumed, 0.9)
    args = dict(path=path, optimizer=opt2, scheduler=sch2, scaler=None)
    assert train.load_checkpoint(**args, models=[resumed, ema2]) == 1
    _ema_epoch(monkeypatch, resumed, "train", range(3, 6), ema2, opt2, sch2)
    for a, b in zip(model.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b)
    for a, b in zip(ema.buffers(), ema2.buffers(), strict=True):
        assert torch.equal(a, b)
    s, r = optimizer.state_dict()["state"], opt2.state_dict()["state"]
    assert all(torch.equal(s[i]["momentum_buffer"], r[i]["momentum_buffer"]) for i in s)

    plain = _ema_setup(seed=1)[0]
    train.load_checkpoint(path=path, models=plain)
    assert all(
        torch.equal(a, b) for a, b in zip(plain.parameters(), first.parameters())
    )
    train.save_checkpoint(path=path, models=plain, optimizer=opt2, epoch=2)
    with pytest.raises(FileNotFoundError, match="ExponentialMovingAverage"):
        train.load_checkpoint(path=path, models=[plain, ema2])


# =============================================================================
# _resolve_val_epochs
# =============================================================================


def test_resolve_val_epochs_defaults_and_interval():
    """Defaults validate every epoch; interval + start_fraction defer validation
    and always include the final epoch."""
    assert train._resolve_val_epochs(5) == {0, 1, 2, 3, 4}
    assert train._resolve_val_epochs(10, val_interval=2, val_start_fraction=0.5) == {
        5,
        7,
        9,
    }
    assert train._resolve_val_epochs(10, val_interval=3, val_start_fraction=0.5) == {
        5,
        8,
        9,
    }
    assert train._resolve_val_epochs(5, val_interval=10, val_start_fraction=1.0) == {4}
    assert train._resolve_val_epochs(0) == set()


def test_resolve_val_epochs_start_fraction_float_rounding():
    """Floating-point representation error (e.g. ``0.14 * 100 == 14.000000000000002``)
    must not push ``ceil`` up to the next epoch."""
    assert 13 in train._resolve_val_epochs(100, val_interval=7, val_start_fraction=0.14)


def test_resolve_val_epochs_fractions():
    """``val_fractions`` picks exact 1-indexed percentage checkpoints."""
    fracs = [0.6, 0.7, 0.8, 0.9, 1.0]
    assert sorted(train._resolve_val_epochs(500, val_fractions=fracs)) == [
        299,
        349,
        399,
        449,
        499,
    ]
    assert sorted(train._resolve_val_epochs(100, val_fractions=fracs)) == [
        59,
        69,
        79,
        89,
        99,
    ]
    assert train._resolve_val_epochs(2, val_fractions=fracs) == {0, 1}


def test_resolve_val_epochs_invalid_inputs():
    """Invalid cadence values raise ``ValueError``."""
    for bad_interval in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="val_interval"):
            train._resolve_val_epochs(10, val_interval=bad_interval)
    for bad_start in (-0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="val_start_fraction"):
            train._resolve_val_epochs(10, val_start_fraction=bad_start)
    for bad_fracs in ([], "0.5", [0.0], [1.2], [True], [float("nan")]):
        with pytest.raises(ValueError, match="val_fractions"):
            train._resolve_val_epochs(10, val_fractions=bad_fracs)


# =============================================================================
# _build_grad_scaler
# =============================================================================


def test_build_grad_scaler_defaults_and_overrides():
    """``grad_scaler=None`` enables GradScaler iff ``precision == 'float16'``;
    explicit bools override; non-bools raise ``ValueError``."""
    assert isinstance(train._build_grad_scaler("float16", None), train.GradScaler)
    assert train._build_grad_scaler("bfloat16", None) is None
    assert train._build_grad_scaler("float32", None) is None

    assert isinstance(train._build_grad_scaler("bfloat16", True), train.GradScaler)
    assert train._build_grad_scaler("float16", False) is None

    with pytest.raises(ValueError, match="training.grad_scaler"):
        train._build_grad_scaler("float16", "yes")  # type: ignore[arg-type]


def test_run_epoch_fp16_with_grad_scaler_and_combined_optimizer(monkeypatch):
    """``_run_epoch`` steps a ``CombinedOptimizer`` (Muon + AdamW) cleanly under
    ``precision='float16'`` with ``GradScaler``."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fp16 GradScaler test")

    from physicsnemo.optim import CombinedOptimizer, Muon

    device = torch.device("cuda")
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 4, device=device)
    muon = Muon([model.weight], lr=1e-2, weight_decay=0.0)
    adamw = torch.optim.AdamW([model.bias], lr=1e-2, weight_decay=0.0)
    optimizer = CombinedOptimizer([muon, adamw])
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    scaler = train._build_grad_scaler("float16", None)
    assert scaler is not None

    x = 0.1 * torch.randn(2, 8, device=device)
    target = 0.1 * torch.randn(2, 4, device=device)
    w_before = model.weight.detach().clone()

    def _fake_forward(batch, m, prec, lc, mc, **_):
        with train.get_autocast_context(prec):
            out = m(batch["x"])
        loss = (out.float() - batch["y"]).pow(2).mean()
        return (
            loss,
            TensorDict({"total": loss.detach()}, batch_size=[]),
            TensorDict({}, batch_size=[]),
        )

    monkeypatch.setattr(train, "forward_pass", _fake_forward)
    cfg = OmegaConf.create(
        {
            "precision": "float16",
            "profile": False,
            "logging": {"log_every_n_steps": 100},
            "training": {"scheduler_update_mode": "epoch"},
        }
    )
    dm = SimpleNamespace(rank=0, world_size=1, device=device, distributed=False)
    lc = SimpleNamespace(mask_nonfinite_targets=False)
    mc = SimpleNamespace(mask_nonfinite_targets=False)
    logger = SimpleNamespace(info=lambda *a, **k: None)

    avg_loss, _ = train._run_epoch(
        [{"x": x, "y": target}],
        model,
        lc,
        mc,
        logger,
        0,
        cfg,
        dm,
        mode="train",
        output_type="tensors",
        target_config={},
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )
    assert avg_loss > 0.0
    assert torch.isfinite(model.weight).all()
    assert not torch.equal(model.weight, w_before)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_run_epoch_uses_explicit_scaler_regardless_of_precision(monkeypatch, precision):
    """``_run_epoch`` calls ``scale``, ``step``, and ``update`` whenever an
    explicit ``scaler`` is provided, even when ``precision != 'float16'``."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    calls: list[str] = []

    class _RecordingScaler:
        def scale(self, loss):
            calls.append("scale")
            return loss

        def step(self, opt):
            calls.append("step")
            opt.step()

        def update(self):
            calls.append("update")

    def _fake_forward(batch, m, prec, lc, mc, **_):
        loss = m(batch["x"]).pow(2).mean()
        return (
            loss,
            TensorDict({"total": loss.detach()}, batch_size=[]),
            TensorDict({}, batch_size=[]),
        )

    monkeypatch.setattr(train, "forward_pass", _fake_forward)
    cfg = OmegaConf.create(
        {
            "precision": precision,
            "profile": False,
            "logging": {"log_every_n_steps": 100},
            "training": {"scheduler_update_mode": "epoch"},
        }
    )
    dm = SimpleNamespace(
        rank=0, world_size=1, device=torch.device("cpu"), distributed=False
    )
    lc = SimpleNamespace(mask_nonfinite_targets=False)
    mc = SimpleNamespace(mask_nonfinite_targets=False)
    logger = SimpleNamespace(info=lambda *a, **k: None)

    train._run_epoch(
        [{"x": torch.randn(2, 4)}],
        model,
        lc,
        mc,
        logger,
        0,
        cfg,
        dm,
        mode="train",
        output_type="tensors",
        target_config={},
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=_RecordingScaler(),  # type: ignore[arg-type]
    )
    assert calls == ["scale", "step", "update"]


# =============================================================================
# _resolve_grad_clip_norm & gradient clipping in _run_epoch
# =============================================================================


def test_resolve_grad_clip_norm():
    """Validates ``training.grad_clip_norm``."""
    assert train._resolve_grad_clip_norm(None) is None
    assert train._resolve_grad_clip_norm(1) == 1.0
    assert train._resolve_grad_clip_norm(0.5) == 0.5
    for bad in (0, -1.0, float("inf"), float("nan"), True, "1.0"):
        with pytest.raises(ValueError, match="training.grad_clip_norm"):
            train._resolve_grad_clip_norm(bad)


def test_run_epoch_grad_clip_norm_fp32(monkeypatch):
    """``grad_clip_norm`` caps the global gradient L2 norm before stepping."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)

    seen_norms: list[float] = []
    orig_step = optimizer.step

    def _recording_step(*args, **kwargs):
        grads = [
            p.grad.detach().reshape(-1)
            for p in model.parameters()
            if p.grad is not None
        ]
        seen_norms.append(torch.cat(grads).norm().item())
        return orig_step(*args, **kwargs)

    optimizer.step = _recording_step

    def _fake_forward(batch, m, prec, lc, mc, **_):
        out = m(batch["x"]) * 100.0
        loss = out.pow(2).mean()
        return (
            loss,
            TensorDict({"total": loss.detach()}, batch_size=[]),
            TensorDict({}, batch_size=[]),
        )

    monkeypatch.setattr(train, "forward_pass", _fake_forward)
    cfg = OmegaConf.create(
        {
            "precision": "float32",
            "profile": False,
            "logging": {"log_every_n_steps": 100},
            "training": {"scheduler_update_mode": "epoch"},
        }
    )
    dm = SimpleNamespace(
        rank=0, world_size=1, device=torch.device("cpu"), distributed=False
    )
    lc = SimpleNamespace(mask_nonfinite_targets=False)
    mc = SimpleNamespace(mask_nonfinite_targets=False)
    logger = SimpleNamespace(info=lambda *a, **k: None)

    train._run_epoch(
        [{"x": torch.ones(2, 4)}],
        model,
        lc,
        mc,
        logger,
        0,
        cfg,
        dm,
        mode="train",
        output_type="tensors",
        target_config={},
        optimizer=optimizer,
        scheduler=scheduler,
        grad_clip_norm=0.25,
    )
    assert len(seen_norms) == 1
    assert seen_norms[0] <= 0.25 + 1e-5


def test_run_epoch_grad_clip_norm_fp16_grad_scaler_and_combined_optimizer(monkeypatch):
    """With ``GradScaler`` + ``CombinedOptimizer``, ``scaler.unscale_`` runs before
    clipping, norms are capped, and non-finite grads still skip the step."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fp16 GradScaler + grad_clip_norm test")

    from physicsnemo.optim import CombinedOptimizer, Muon

    device = torch.device("cuda")
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 4, device=device)
    optimizer = CombinedOptimizer(
        [
            Muon([model.weight], lr=1e-2, weight_decay=0.0),
            torch.optim.AdamW([model.bias], lr=1e-2, weight_decay=0.0),
        ]
    )
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    scaler = train.GradScaler(init_scale=256.0)

    def _fake_forward(batch, m, prec, lc, mc, **_):
        with train.get_autocast_context(prec):
            out = m(batch["x"]) * batch["gain"]
        loss = (out.float() - batch["y"]).pow(2).mean()
        return (
            loss,
            TensorDict({"total": loss.detach()}, batch_size=[]),
            TensorDict({}, batch_size=[]),
        )

    monkeypatch.setattr(train, "forward_pass", _fake_forward)
    cfg = OmegaConf.create(
        {
            "precision": "float16",
            "profile": False,
            "logging": {"log_every_n_steps": 100},
            "training": {"scheduler_update_mode": "epoch"},
        }
    )
    dm = SimpleNamespace(rank=0, world_size=1, device=device, distributed=False)
    lc = SimpleNamespace(mask_nonfinite_targets=False)
    mc = SimpleNamespace(mask_nonfinite_targets=False)
    logger = SimpleNamespace(info=lambda *a, **k: None)

    w_before = model.weight.detach().clone()
    train._run_epoch(
        [
            {
                "x": torch.randn(2, 8, device=device),
                "y": torch.randn(2, 4, device=device),
                "gain": 10.0,
            }
        ],
        model,
        lc,
        mc,
        logger,
        0,
        cfg,
        dm,
        mode="train",
        output_type="tensors",
        target_config={},
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        grad_clip_norm=0.5,
    )
    grad_norm = (
        torch.cat(
            [
                p.grad.detach().reshape(-1)
                for p in model.parameters()
                if p.grad is not None
            ]
        )
        .norm()
        .item()
    )
    # Unscaling must run before clipping: clipping scaled grads (scale=256) to
    # 0.5 and then unscaling would leave norm ~0.5 / 256 instead of 0.5.
    assert grad_norm == pytest.approx(0.5, rel=1e-2)
    assert torch.isfinite(model.weight).all()
    assert not torch.equal(model.weight, w_before)

    # Overflow batch: GradScaler must skip the step and leave weights and
    # optimizer state bitwise unchanged.
    w_snap = model.weight.detach().clone()
    b_snap = model.bias.detach().clone()
    muon_buf = optimizer.optimizers[0].state[model.weight]["momentum_buffer"].clone()
    adam_exp = optimizer.optimizers[1].state[model.bias]["exp_avg"].clone()
    train._run_epoch(
        [
            {
                "x": torch.randn(2, 8, device=device),
                "y": torch.randn(2, 4, device=device),
                "gain": 1e6,
            }
        ],
        model,
        lc,
        mc,
        logger,
        1,
        cfg,
        dm,
        mode="train",
        output_type="tensors",
        target_config={},
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        grad_clip_norm=0.5,
    )
    assert torch.equal(model.weight, w_snap)
    assert torch.equal(model.bias, b_snap)
    assert torch.equal(
        optimizer.optimizers[0].state[model.weight]["momentum_buffer"], muon_buf
    )
    assert torch.equal(optimizer.optimizers[1].state[model.bias]["exp_avg"], adam_exp)
