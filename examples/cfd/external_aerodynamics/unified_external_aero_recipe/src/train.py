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

"""
Unified External Aerodynamics Training Script

Trains a point-cloud model (GeoTransolver, Transolver, etc.) on surface
or volume fields using the mesh datapipe infrastructure.

Usage::

    # Single-GPU
    python src/train.py

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=N src/train.py

    # I/O benchmark: iterate dataloaders without model logic
    python src/train.py benchmark_io=true profile=true
    python src/train.py benchmark_io=true +training.benchmark_max_steps=20
"""

import gc
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import nullcontext
from typing import Any, Literal

import hydra
import torch
import torch.distributed as dist
from datasets import build_dataloaders
from jaxtyping import Float
from loss import LossCalculator
from metrics import MetricCalculator, resolve_metrics
from omegaconf import DictConfig, OmegaConf
from output_normalize import (
    IOType,
    normalize_output_to_tensordict,
    require_output_type,
    resolve_output_layout,
)
from tabulate import tabulate
from tensordict import TensorDict
from torch.amp import GradScaler
from torch.utils.tensorboard import SummaryWriter
from utils import (
    FieldType,
    Phase,
    Precision,
    build_distributed_meshes,
    build_muon_optimizer,
    get_autocast_context,
    make_jsonl_logger,
    recursive_to_device,
    resolve_field_weights,
    resolve_scheduler,
    set_seed,
)

from physicsnemo import datapipes  # noqa: F401 - registers ${dp:...} resolver
from physicsnemo.datapipes import DataLoader
from physicsnemo.distributed import DistributedManager, fused_all_reduce
from physicsnemo.domain_parallel import sync_module_over_mesh
from physicsnemo.mesh import MESH_FIELD_ASSOCIATIONS, DomainMesh, Mesh
from physicsnemo.optim import ExponentialMovingAverage
from physicsnemo.utils import load_checkpoint, save_checkpoint
from physicsnemo.utils.logging import (
    NonBlockingLogger,
    PythonLogger,
    RankZeroLoggingWrapper,
    write_tensorboard_scalars,
)
from physicsnemo.utils.profiling import Profiler, profile

### When `cfg.profile` is set, every train / val epoch breaks out of its
### batch loop after this many steps. Keeps profiling traces short enough
### to be useful without changing the rest of the training contract.
_PROFILE_MAX_STEPS = 10


### ---------------------------------------------------------------------------
### Config
### ---------------------------------------------------------------------------


def _flatten_config(
    d: dict[str, Any], parent: str = "", sep: str = "."
) -> dict[str, str]:
    """Recursively flatten a nested dict into dot-separated key/value pairs."""
    items: dict[str, str] = {}
    for k, v in d.items():
        key = f"{parent}{sep}{k}" if parent else k
        if isinstance(v, dict):
            items.update(_flatten_config(v, key, sep))
        else:
            items[key] = str(v)
    return items


### ---------------------------------------------------------------------------
### Aggregation
### ---------------------------------------------------------------------------


def materialize(t: torch.Tensor | TensorDict) -> torch.Tensor | TensorDict:
    """Resolve sharded 0-D results to plain tensors, recursing into TensorDicts.

    ShardTensor leaves are gathered with ``full_tensor()``; plain tensors pass
    through.
    """
    if isinstance(t, TensorDict):
        return TensorDict({key: materialize(value) for key, value in t.items()})
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def _reduce_and_average(
    loss_sum: Float[torch.Tensor, ""],
    losses_td: TensorDict | None,
    metrics_td: TensorDict | None,
    n_samples: int,
    *,
    metric_counts: TensorDict | None = None,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Collapse rank-local loss/metric *sums* into a global mean-of-means.

    Under DDP each rank only sees its own shard, so the numbers we log are
    meaningless until reduced across ranks. This divides the rank-local sums
    (``loss_sum`` plus the 0-D ``losses_td`` / ``metrics_td`` leaves) by the
    local sample count, then averages those per-rank means across ranks in
    one ``AVG`` all-reduce. Under even shards (train ``drop_last=True``, val
    pads) that equals the true global mean and keeps the integer count out of
    the float reduction buffer. It is granularity-neutral, mirrors the
    inference-side ``infer._allreduce_sums``, and is called once per epoch,
    with ``n_samples == n_local`` and the running epoch sums, for the
    dataset-wide summary. It reduces through the same
    :class:`~physicsnemo.utils.logging.NonBlockingLogger` and
    :func:`_step_means` as each step's log in :func:`_run_epoch`, and waits for
    the result.

    Args:
        loss_sum: Rank-local sum of scalar losses over the ``n_samples`` being
            collapsed, as a 0-D on-device tensor (the running epoch loss),
            not a mean.
        losses_td: Rank-local per-field loss sum: a 0-D (``batch_size=[]``)
            ``TensorDict`` whose leaves are summed scalar losses, one per loss
            term. ``None`` is the "zero samples" sentinel (see Returns).
        metrics_td: The matching per-field metric-sum accumulator, with the
            same ``None`` sentinel. Seeded in lock-step with ``losses_td``, so
            the two are ``None`` together or populated together.
        n_samples: Number of samples this rank contributed to ``loss_sum`` and
            the accumulators (``n_local``, equal to the step count because
            the recipe runs ``batch_size == 1``).
        metric_counts: Optional per-leaf count of the samples behind
            ``metrics_td`` (see :func:`_skip_nan`), to average over instead.

    Returns:
        A ``(avg_loss, avg_losses, avg_metrics)`` tuple of Python floats:
        ``avg_loss`` is the global mean loss, ``avg_losses`` is
        ``{loss_name: mean}``, and ``avg_metrics`` is ``{metric_name: mean}``.
        The dict keys and their order are taken from ``losses_td`` /
        ``metrics_td``. On the ``None`` sentinel it returns
        ``(loss_sum.item() / max(n_samples, 1), {}, {})`` without entering the
        collective.

    Notes:
        Every rank packs the same leaves in the same order (all ranks share
        one ``target_config``), so the collective matches up across ranks.
        Single-process skips the reduction, leaving single-GPU logs unchanged.
    """
    ### Inputs are plain tensors even under domain parallelism: ``forward_pass``
    ### materializes the logging TensorDicts and ``_run_epoch`` the detached
    ### loss, so values are identical across each domain group and the
    ### world-wide AVG below equals the ddp-axis mean.
    if losses_td is None or metrics_td is None:
        return loss_sum.item() / max(n_samples, 1), {}, {}
    ### Divide by the local sample count first, then AVG across ranks: a
    ### mean-of-means equal to the global mean under even shards, with no
    ### integer count entering the float reduction buffer.
    n = max(n_samples, 1)
    values = {"loss": loss_sum / n, "losses": losses_td / n, "metrics": metrics_td / n}
    if metric_counts is not None:
        values["metric_counts"] = metric_counts / n
    logged = []
    with NonBlockingLogger(logged.append, reduce_op=dist.ReduceOp.AVG) as logger:
        logger.log(values)
    return _step_means(logged[0])


def _skip_nan(metrics: TensorDict) -> tuple[TensorDict, TensorDict]:
    """Split *metrics* into NaN-free values and per-leaf counts of non-NaN ones."""
    return (
        metrics.apply(lambda v: torch.where(v.isnan(), 0.0, v)),
        metrics.apply(lambda v: (~v.isnan()).float()),
    )


def _step_means(
    values: dict[str, Any],
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Split logged all-rank means into their loss, losses and metrics.

    With ``metric_counts`` (masked targets), each metric is divided by its
    count, and is NaN where no rank had a finite target. Each step's log and
    :func:`_reduce_and_average` both use it.
    """
    metrics = values["metrics"]
    if "metric_counts" in values:
        counts = values["metric_counts"]
        metrics = {
            k: v / counts[k] if counts[k] else math.nan for k, v in metrics.items()
        }
    return values["loss"], values["losses"], metrics


### ---------------------------------------------------------------------------
### Logging
### ---------------------------------------------------------------------------


def _log_to_tensorboard(
    writer: SummaryWriter | None,
    values: Mapping[str, float | Float[torch.Tensor, ""]],
    tag_prefix: str,
    global_step: int,
) -> None:
    """Write a flat ``{name: scalar}`` mapping to TensorBoard under ``tag_prefix/<name>``.

    No-op when *writer* is ``None``. The caller chooses *tag_prefix* to
    namespace the entries (e.g. ``"epoch"`` vs ``"iteration/metrics"``).
    """
    if writer is None:
        return
    for k, v in values.items():
        writer.add_scalar(f"{tag_prefix}/{k}", v, global_step=global_step)


def _log_step_to_tensorboard(
    writer: SummaryWriter | None,
    values: Mapping[str, float],
    global_step: int,
) -> None:
    """Write one step's ``{tag: scalar}`` mapping to TensorBoard as one event
    (:func:`~physicsnemo.utils.logging.write_tensorboard_scalars`), not one per tag, so the
    training loop waits less for the file system. No-op when *writer* is
    ``None``.
    """
    if writer is None:
        return
    write_tensorboard_scalars(writer, values, global_step)


### ---------------------------------------------------------------------------
### Forward pass
### ---------------------------------------------------------------------------


def forward_pass(
    batch: dict[str, Any],
    model: torch.nn.Module,
    precision: Precision,
    loss_calculator: LossCalculator,
    metric_calculator: MetricCalculator,
    *,
    output_type: IOType,
    target_config: dict[str, FieldType],
    output_layout: dict[str, Any] | None = None,
) -> tuple[Float[torch.Tensor, ""], TensorDict, TensorDict]:
    """Run a forward pass + loss + metrics on one collated batch.

    Args:
        batch: ``{"forward_kwargs": ..., "targets": TensorDict}`` produced
            by the collate function, plus ``"target_measure"`` when the
            dataset provides one. ``"targets"`` is a TensorDict with
            batch_size ``[N]`` (mesh-input mode) or ``[1, N]``
            (tensor-input mode).
        model: Model whose ``forward`` accepts the resolved
            ``forward_kwargs`` as keyword arguments.
        precision: One of ``"float32"``, ``"float16"``, or ``"bfloat16"``.
            Wraps the forward call in the matching ``torch.autocast``
            context; inputs keep their native dtype.
        loss_calculator: Returns ``(loss, loss_td)`` from
            ``(pred, target)`` TensorDicts.
        metric_calculator: Returns a per-field metrics ``TensorDict``.
        output_type: ``"mesh"`` or ``"tensors"``; controls how the model
            output is unpacked into a TensorDict.
        target_config: ``{name: "scalar"|"vector"}``; used to split tensor
            outputs and validate Mesh outputs.
        output_layout: The model's ``output_groups`` or ``output_sets``
            (:func:`output_normalize.resolve_output_layout`), if any.

    Returns:
        ``(loss, loss_td, metric_td)``. The two TensorDicts are kept
        separate so callers can route them to different log namespaces
        without textual key inspection. Per-field values are returned
        as **detached, on-device 0-D tensors** (no ``.item()`` sync
        here): the caller decides when to sync, so the loss kernels can
        overlap with backward instead of being serialised by an
        in-line D2H transfer.
    """
    forward_kwargs = batch["forward_kwargs"]
    targets: TensorDict = batch["targets"]

    ### Inputs keep their native dtype; autocast handles model-internal precision.
    with get_autocast_context(precision):
        output = model(**forward_kwargs)

    pred_td = normalize_output_to_tensordict(
        output, target_config, output_type, targets=targets, **(output_layout or {})
    )

    ### Loss runs in float32 to avoid bf16 precision loss in the reduction.
    pred_f32 = pred_td.float()
    target_f32 = targets.float()
    target_measure = batch.get("target_measure")
    if target_measure is not None:
        target_measure = target_measure.float()

    loss, loss_td = loss_calculator(pred_f32, target_f32, target_measure)
    with torch.no_grad():
        metric_td = metric_calculator(pred_f32, target_f32, target_measure)
    ### Detach (don't sync) the per-field TDs so the caller controls when
    ### a D2H copy happens; running ``.item()`` here would serialise the
    ### forward kernels against the host. ``TensorDict.detach()`` walks
    ### every leaf in one fast-apply pass. Under domain parallelism the
    ### leaves are ShardTensors; the detached LOGGING copies are materialized
    ### to plain tensors while the live ``loss`` stays untouched for
    ### ``backward()``.
    return (
        loss,
        materialize(loss_td.detach()),
        materialize(metric_td.detach()),
    )


### ---------------------------------------------------------------------------
### Epoch loops
### ---------------------------------------------------------------------------


def _run_epoch(
    dataloader: DataLoader,
    model: torch.nn.Module,
    loss_calculator: LossCalculator,
    metric_calculator: MetricCalculator,
    logger: Any,
    epoch: int,
    cfg: DictConfig,
    dist_manager: DistributedManager,
    *,
    mode: Literal["train", "val"],
    output_type: IOType,
    target_config: dict[str, FieldType],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: GradScaler | None = None,
    writer: SummaryWriter | None = None,
    log_jsonl: Callable[[dict[str, Any]], None] | None = None,
    ema: ExponentialMovingAverage | None = None,
    grad_clip_norm: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Run one training-or-validation epoch.

    Train and val share the same per-batch loop (``forward_pass`` +
    metric accumulation + per-step console log + per-epoch summary).
    Train mode additionally runs the backward / optimizer / scheduler
    step and emits per-step TensorBoard + JSONL entries (``phase:
    "train_step"``); val mode wraps the loop in ``torch.no_grad()``, skips
    TensorBoard per-step logging, and emits a JSONL record per step (``phase:
    "val_step"``) carrying ``epoch``, ``val_step``, ``loss``, ``step_time_s``,
    ``iter_time_s`` and the per-field losses and metrics (no ``mem_gb``).
    Each step's records are logged once its values reach the host
    (:class:`~physicsnemo.utils.logging.NonBlockingLogger`), so logging never
    makes a step wait for the GPU. Epoch summaries carry ``epoch_seconds``
    and, on GPU, ``peak_memory_gib``: the epoch's peak allocated memory, the
    maximum over ranks.

    The two per-step times (console ``Step:`` and ``Iter:``):

    - ``step_time_s``: host time from the end of the previous step, the
      loader's fetch included, to just before this step's log; it misses the
      device work still queued.
    - ``iter_time_s``: the time per iteration on the device's stream, between
      consecutive steps' logs (the first from the start of the loop), read
      once the step's values have landed, so it adds no host sync
      (``NonBlockingLogger(device_time=True)``). The iteration times sum to
      the loop's time. Off CUDA it is ``step_time_s``.

    Args:
        mode: ``"train"`` or ``"val"``. ``"train"`` requires *optimizer*
            and *scheduler*; ``"val"`` ignores them.
        scaler: Optional ``GradScaler`` for loss scaling (train mode only).
        writer: TensorBoard writer for the matching split. Per-epoch
            metrics are written to it on rank 0; per-step metrics are
            written only in train mode.
        log_jsonl: Optional ``record -> None`` callback for JSONL logs.
            See ``forward_pass`` and ``main`` docstrings for the rest of
            the parameters.
        ema: The EMA of the weights (``training.ema_decay``), updated after
            each optimizer step (train mode only).
    """
    is_train = mode == "train"
    if is_train and (optimizer is None or scheduler is None):
        raise ValueError("train mode requires both optimizer and scheduler")
    if is_train:
        model.train()
    else:
        model.eval()

    grad_ctx = nullcontext() if is_train else torch.no_grad()
    log_prefix = "Epoch" if is_train else "Val Epoch"
    is_rank0 = dist_manager.rank == 0

    ### All three accumulators live on-device, so epoch sums build up with no
    ### per-step host sync (per-step values are read back without waiting, below).
    ### total_loss is float64 for accumulation precision, downcast to float32 at
    ### the epoch reduce. None = not yet seeded; n_local is this rank's local
    ### sample count.
    total_loss = torch.zeros((), dtype=torch.float64, device=dist_manager.device)
    total_losses_td: TensorDict | None = None
    total_metrics_td: TensorDict | None = None
    total_counts: TensorDict | None = None
    precision = getattr(cfg, "precision", "float32")
    n_local = 0
    num_steps = len(dataloader)
    output_layout = resolve_output_layout(cfg)

    def log_step(
        values: dict[str, Any],
        i: int,
        step_dt: float,
        mem_gb: float,
        lr: float | None,
        device_seconds: float | None = None,
    ) -> None:
        """Log one step once its values, global all-rank means, reach the host.
        ``device_seconds`` is the step's time on the device's stream, or
        ``None`` off CUDA, where the host's step time is the iteration's."""
        iter_dt = step_dt if device_seconds is None else device_seconds
        step_loss, step_losses, step_metrics = _step_means(values)
        ### Train mode includes Mem in the per-step line; val drops it
        ### because the no_grad path is the lowest-noise place to look.
        mem_str = f" Mem: {mem_gb:.2f}GB" if is_train else ""
        logger.info(
            f"{log_prefix} {epoch} [{i + 1}/{num_steps}] "
            f"Loss: {step_loss:.6f} "
            f"Step: {step_dt:.3f}s "
            f"Iter: {iter_dt:.3f}s"
            f"{mem_str}"
        )

        ### Per-step TensorBoard is train-only (val_writer is epoch-only);
        ### per-step JSONL is written in both modes so downstream tooling gets
        ### val step-times directly. The logged values are global all-rank
        ### means (rank 0 is only the writer).
        if is_rank0:
            if is_train:
                global_step = epoch * num_steps + i
                ### Tags: iteration/loss/... and iteration/metrics/...
                _log_step_to_tensorboard(
                    writer,
                    {
                        **{f"iteration/{k}": v for k, v in step_losses.items()},
                        **{
                            f"iteration/metrics/{k}": v for k, v in step_metrics.items()
                        },
                        "iteration/lr": lr,
                        "iteration/performance/mem_gb": mem_gb,
                        "iteration/performance/step_time_s": step_dt,
                        "iteration/performance/iter_time_s": iter_dt,
                    },
                    global_step,
                )
                if log_jsonl is not None:
                    log_jsonl(
                        {
                            "phase": "train_step",
                            "global_step": global_step,
                            "loss": step_loss,
                            "lr": lr,
                            "mem_gb": mem_gb,
                            "step_time_s": step_dt,
                            "iter_time_s": iter_dt,
                            **step_losses,
                            **step_metrics,
                        }
                    )
            elif log_jsonl is not None:
                ### Val records name their epoch and omit mem_gb (lowest-noise path).
                log_jsonl(
                    {
                        "phase": "val_step",
                        "epoch": epoch,
                        "val_step": i,
                        "loss": step_loss,
                        "step_time_s": step_dt,
                        "iter_time_s": iter_dt,
                        **step_losses,
                        **step_metrics,
                    }
                )

    ### Each summary's peak memory measures only its own epoch.
    on_cuda = torch.device(dist_manager.device).type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(dist_manager.device)

    epoch_t0 = time.perf_counter()
    ### Each step logs once its values reach the host, usually a step later;
    ### the block's end waits for the rest.
    step_logger = NonBlockingLogger(
        log_step, reduce_op=dist.ReduceOp.AVG, device_time=on_cuda
    )
    with grad_ctx, step_logger:
        step_t0 = time.perf_counter()
        for i, batch in enumerate(dataloader):
            batch = recursive_to_device(batch, dist_manager.device)

            loss, losses, metrics = forward_pass(
                batch,
                model,
                precision,
                loss_calculator,
                metric_calculator,
                output_type=output_type,
                target_config=target_config,
                output_layout=output_layout,
            )

            if is_train:
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip_norm is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), grad_clip_norm
                        )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), grad_clip_norm
                        )
                    optimizer.step()
                if ema is not None:
                    ema.update()
                if cfg.training.get("scheduler_update_mode", "epoch") == "step":
                    scheduler.step()

            ### Accumulate on-device with no sync. First iteration clones
            ### so subsequent in-place ``add_`` calls don't alias the
            ### per-step TDs; both accumulators are seeded in lock-step
            ### (the joint ``is None`` check exists to satisfy the type
            ### checker, which can't see the invariant from per-variable
            ### narrowing).
            ### Masked targets: skip a field's NaN metrics (no finite target).
            counts = None
            if metric_calculator.mask_nonfinite_targets:
                metrics, counts = _skip_nan(metrics)
            if total_losses_td is None or total_metrics_td is None:
                total_losses_td = losses.clone()
                total_metrics_td = metrics.clone()
                total_counts = counts
            else:
                total_losses_td.add_(losses)
                total_metrics_td.add_(metrics)
                if counts is not None:
                    total_counts = total_counts + counts
            n_local += 1

            ### Detached scalar loss: accumulate the epoch sum on-device (no
            ### host sync) and keep it for this step's log below.
            ### Materialized so the plain accumulator never sees a ShardTensor.
            loss_det = materialize(loss.detach())
            total_loss += loss_det

            step_dt = time.perf_counter() - step_t0
            mem_gb = (
                torch.cuda.memory_reserved() / 1024**3
                if torch.cuda.is_available()
                else 0
            )

            ### Averaging across ranks is a collective, so every rank logs,
            ### outside the rank-0 logging gate; equal per-rank step counts
            ### keep it deadlock-free.
            lr = scheduler.get_last_lr()[0] if is_train else None
            values = {"loss": loss_det, "losses": losses, "metrics": metrics}
            if counts is not None:
                values["metric_counts"] = counts
            step_logger.log(values, i, step_dt, mem_gb, lr)

            if cfg.profile and i >= _PROFILE_MAX_STEPS:
                break
            step_t0 = time.perf_counter()

    epoch_dt = time.perf_counter() - epoch_t0
    n = max(n_local, 1)
    ### Reduce the epoch sums + sample count across ranks once so logged
    ### loss/metrics are global averages (not rank-0's shard) under DDP; `n`
    ### above stays local for the per-rank step-rate line. Downcast the float64
    ### loss accumulator to float32 so every reduced leaf shares one dtype.
    avg_loss, avg_losses, avg_metrics = _reduce_and_average(
        total_loss.float(),
        total_losses_td,
        total_metrics_td,
        n_local,
        metric_counts=total_counts,
    )

    logger.info(
        f"Epoch {epoch} {mode} done in {epoch_dt:.1f}s "
        f"({n_local} steps, {epoch_dt / n:.3f}s/step avg)"
    )

    ### Peak device memory of the epoch, the maximum over ranks: one
    ### all_reduce and one host read per epoch.
    peak_gib = None
    if on_cuda:
        peak = torch.tensor(
            torch.cuda.max_memory_allocated(dist_manager.device) / 2**30,
            device=dist_manager.device,
        )
        peak_gib = fused_all_reduce(peak, op=dist.ReduceOp.MAX).item()

    if is_rank0:
        _log_to_tensorboard(writer, avg_losses, "epoch", epoch)
        _log_to_tensorboard(writer, avg_metrics, "epoch/metrics", epoch)
        if log_jsonl is not None:
            summary_phase: Phase = "train_summary" if is_train else "val_summary"
            log_jsonl(
                {
                    "phase": summary_phase,
                    "epoch": epoch,
                    "loss": avg_loss,
                    ### group 0's lr, as the last train_step's (under per-epoch
                    ### stepping, the lr the epoch trained at)
                    **({"lr": scheduler.get_last_lr()[0]} if is_train else {}),
                    **avg_losses,
                    **avg_metrics,
                    "epoch_seconds": epoch_dt,
                    **({"peak_memory_gib": peak_gib} if peak_gib is not None else {}),
                }
            )

    return avg_loss, {**avg_losses, **avg_metrics}


def _resolve_val_epochs(
    num_epochs: int,
    *,
    val_interval: Any = 1,
    val_start_fraction: Any = 0.0,
    val_fractions: Any = None,
) -> set[int]:
    """Return the 0-indexed set of epochs on which validation should run.

    Either ``val_fractions`` (e.g. ``[0.6, 0.7, 0.8, 0.9, 1.0]``) picks exact
    fractions of ``num_epochs``, or ``val_interval`` + ``val_start_fraction``
    runs validation every ``val_interval`` epochs once ``epoch + 1`` reaches
    ``ceil(val_start_fraction * num_epochs)`` (plus always on the final epoch).
    """
    if num_epochs <= 0:
        return set()

    if val_fractions is not None:
        if isinstance(val_fractions, (str, bytes)) or not hasattr(
            val_fractions, "__iter__"
        ):
            raise ValueError(
                f"training.val_fractions must be a sequence of floats in (0, 1], "
                f"got {val_fractions!r}"
            )
        fracs = list(val_fractions)
        if not fracs:
            raise ValueError("training.val_fractions must not be empty")
        epochs: set[int] = set()
        for f in fracs:
            if (
                isinstance(f, bool)
                or not isinstance(f, (int, float))
                or not math.isfinite(float(f))
                or not (0.0 < float(f) <= 1.0)
            ):
                raise ValueError(
                    f"training.val_fractions entries must be in (0, 1], got {f!r}"
                )
            epochs.add(min(num_epochs - 1, max(0, round(float(f) * num_epochs) - 1)))
        return epochs

    if (
        isinstance(val_interval, bool)
        or not isinstance(val_interval, int)
        or val_interval < 1
    ):
        raise ValueError(
            f"training.val_interval must be an int >= 1, got {val_interval!r}"
        )
    if (
        isinstance(val_start_fraction, bool)
        or not isinstance(val_start_fraction, (int, float))
        or not math.isfinite(float(val_start_fraction))
        or not (0.0 <= float(val_start_fraction) <= 1.0)
    ):
        raise ValueError(
            f"training.val_start_fraction must be in [0, 1], got {val_start_fraction!r}"
        )

    start_ep = math.ceil(round(float(val_start_fraction) * num_epochs, 12))
    return {
        e
        for e in range(num_epochs)
        if (e == num_epochs - 1)
        or ((e + 1) >= start_ep and (e + 1) % val_interval == 0)
    }


def _build_grad_scaler(
    precision: Precision,
    grad_scaler: bool | None = None,
) -> GradScaler | None:
    """Return a :class:`torch.amp.GradScaler` or ``None``.

    ``grad_scaler=None`` enables scaling for ``"float16"`` and disables it
    for ``"bfloat16"`` and ``"float32"``. Explicit ``True`` / ``False``
    overrides that default.
    """
    if grad_scaler is not None and not isinstance(grad_scaler, bool):
        raise ValueError(
            f"training.grad_scaler must be null or bool, got {grad_scaler!r} "
            f"({type(grad_scaler).__name__})"
        )
    use_scaler = precision == "float16" if grad_scaler is None else grad_scaler
    return GradScaler() if use_scaler else None


def _resolve_grad_clip_norm(value: Any) -> float | None:
    """Validate ``training.grad_clip_norm`` (``None`` or positive finite float)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"training.grad_clip_norm must be null or a positive number, "
            f"got {value!r} ({type(value).__name__})"
        )
    max_norm = float(value)
    if not math.isfinite(max_norm) or max_norm <= 0.0:
        raise ValueError(
            f"training.grad_clip_norm must be finite and > 0, got {value!r}"
        )
    return max_norm


@profile
def train_epoch(
    dataloader: DataLoader,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    loss_calculator: LossCalculator,
    metric_calculator: MetricCalculator,
    logger: Any,
    epoch: int,
    cfg: DictConfig,
    dist_manager: DistributedManager,
    scaler: GradScaler | None = None,
    *,
    output_type: IOType,
    target_config: dict[str, FieldType],
    train_writer: SummaryWriter | None = None,
    log_jsonl: Callable[[dict[str, Any]], None] | None = None,
    ema: ExponentialMovingAverage | None = None,
    grad_clip_norm: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Run one training epoch (delegates to :func:`_run_epoch` in train mode)."""
    return _run_epoch(
        dataloader,
        model,
        loss_calculator,
        metric_calculator,
        logger,
        epoch,
        cfg,
        dist_manager,
        mode="train",
        output_type=output_type,
        target_config=target_config,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        writer=train_writer,
        log_jsonl=log_jsonl,
        ema=ema,
        grad_clip_norm=grad_clip_norm,
    )


@profile
def val_epoch(
    dataloader: DataLoader,
    model: torch.nn.Module,
    loss_calculator: LossCalculator,
    metric_calculator: MetricCalculator,
    logger: Any,
    epoch: int,
    cfg: DictConfig,
    dist_manager: DistributedManager,
    *,
    output_type: IOType,
    target_config: dict[str, FieldType],
    val_writer: SummaryWriter | None = None,
    log_jsonl: Callable[[dict[str, Any]], None] | None = None,
    ema: ExponentialMovingAverage | None = None,
) -> tuple[float, dict[str, float]]:
    """Run one validation epoch (delegates to :func:`_run_epoch` in val mode),
    with the model holding the EMA of its weights when ``ema`` is given."""
    with nullcontext() if ema is None else ema.swapped():
        return _run_epoch(
            dataloader,
            model,
            loss_calculator,
            metric_calculator,
            logger,
            epoch,
            cfg,
            dist_manager,
            mode="val",
            output_type=output_type,
            target_config=target_config,
            writer=val_writer,
            log_jsonl=log_jsonl,
        )


### ---------------------------------------------------------------------------
### I/O benchmarking
### ---------------------------------------------------------------------------


def _walk_batch_for_logging(
    value: Any, prefix: str = ""
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(dotted_name, Tensor)`` pairs from a batch (nested dicts / TensorDicts of tensors / Mesh).

    The TensorDict branch delegates the recursion to ``TD.flatten_keys('.')``
    rather than driving it from Python via ``.items()`` -- a TD's own
    flattening produces dotted leaf paths in one call. The plain ``dict``
    branch keeps the manual visitor because dicts may contain mixed
    Tensor / Mesh / nested-dict values that need the full recursion.
    """
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, TensorDict):
        for key, leaf in value.flatten_keys(".").items():
            sub = f"{prefix}.{key}" if prefix else key
            yield sub, leaf
    elif isinstance(value, dict):
        for k, v in value.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            yield from _walk_batch_for_logging(v, sub)
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            sub = f"{prefix}[{i}]" if prefix else f"[{i}]"
            yield from _walk_batch_for_logging(v, sub)
    elif isinstance(value, DomainMesh):
        ### Recurse into interior, boundaries, and domain-level global_data
        ### so I/O benchmarks see every leaf the model would actually
        ### consume (point_data targets, boundary cell_data inputs, etc).
        yield from _walk_batch_for_logging(value.interior, f"{prefix}.interior")
        for bname in value.boundary_names:
            yield from _walk_batch_for_logging(
                value.boundaries[bname], f"{prefix}.boundaries.{bname}"
            )
        if value.global_data.keys():
            yield from _walk_batch_for_logging(
                value.global_data, f"{prefix}.global_data"
            )
    elif isinstance(value, Mesh):
        ### Mesh-level inputs: emit geometry tensors + every per-element /
        ### per-vertex / per-sample field. Each *_data attribute is itself
        ### a TensorDict, so the TD branch above handles dotted leaf paths.
        yield (f"{prefix}.points", value.points)
        if value.n_cells > 0:
            yield (f"{prefix}.cells", value.cells)
        for section in MESH_FIELD_ASSOCIATIONS:
            td = getattr(value, section)
            if td.keys():
                yield from _walk_batch_for_logging(td, f"{prefix}.{section}")


@profile
def benchmark_io_epoch(
    dataloader: DataLoader,
    label: str,
    logger: Any,
    max_steps: int | None = None,
) -> None:
    """Iterate a dataloader without any model logic and report I/O timing.

    Args:
        dataloader: Dataloader to benchmark.
        label: Human-readable label for logging (e.g. ``"train"`` or
            ``"val"``).
        logger: Logger for console output.
        max_steps: Stop after this many batches. ``None`` means exhaust
            the loader.
    """
    import statistics

    num_steps = len(dataloader)
    times: list[float] = []

    step_t0 = time.perf_counter()
    for i, batch in enumerate(dataloader):
        dt = time.perf_counter() - step_t0
        times.append(dt)

        mem_gb = (
            torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0
        )

        named_tensors = list(_walk_batch_for_logging(batch))
        shapes = "  ".join(f"{name}:{tuple(t.shape)}" for name, t in named_tensors)
        logger.info(
            f"  [{label}] [{i + 1}/{num_steps}] "
            f"dt={dt:.4f}s  Mem={mem_gb:.2f}GB  {shapes}"
        )
        for name, t in named_tensors:
            t = materialize(t)  # sharded leaves: stats over the full tensor
            v_flat = t.float() if t.is_floating_point() else t.to(torch.float32)
            logger.info(
                f"    {name:30s}  "
                f"min={v_flat.min().item(): .6e}  "
                f"mean={v_flat.mean().item(): .6e}  "
                f"std={v_flat.std().item(): .6e}  "
                f"max={v_flat.max().item(): .6e}"
            )

        if max_steps is not None and i + 1 >= max_steps:
            break
        step_t0 = time.perf_counter()

    if not times:
        logger.info(f"  [{label}] empty dataloader")
        return

    total = sum(times)
    mean = statistics.mean(times)
    med = statistics.median(times)
    std = statistics.stdev(times) if len(times) > 1 else 0.0
    p95 = sorted(times)[int(len(times) * 0.95)] if len(times) > 1 else times[0]

    logger.info(
        f"  [{label}] {len(times)} batches in {total:.2f}s  "
        f"mean={mean:.4f}s  median={med:.4f}s  std={std:.4f}s  p95={p95:.4f}s  "
        f"throughput={len(times) / total:.2f} batches/sec"
    )


### ---------------------------------------------------------------------------
### Driver
### ---------------------------------------------------------------------------


@profile
def main(cfg: DictConfig) -> None:
    """Run the full training loop, or I/O-only benchmark when ``benchmark_io=true``.

    Orchestrates the complete training workflow:

    1. Initialise distributed training and TensorBoard/JSONL logging.
    2. Build train/val dataloaders and extract pipeline transforms.
    3. If ``cfg.benchmark_io`` is true, iterate dataloaders to measure
       I/O throughput and return early (no model, no optimizer).
    4. Otherwise, instantiate the model, optimizer, and run the normal
       train/val epoch loop with checkpointing.

    Args:
        cfg: Hydra config containing ``model``, ``training``, ``dataset``,
            ``data``, ``output_dir``, ``run_id``, ``precision``,
            ``compile``, ``profile``, ``benchmark_io``, ``logging``, and
            related keys.
    """

    DistributedManager.initialize()
    dist_manager = DistributedManager()
    device = dist_manager.device
    is_rank0 = dist_manager.rank == 0
    logger = RankZeroLoggingWrapper(PythonLogger(name="training"), dist_manager)

    domain_parallel_mesh, data_parallel_mesh = build_distributed_meshes(
        cfg, dist_manager, logger
    )

    ### Seed per data-parallel replica: every rank of a domain group works on
    ### the same sample and must draw identical dropout / augmentation RNG.
    seed = cfg.training.get("seed", None)
    seed_rank = (
        data_parallel_mesh.get_local_rank()
        if data_parallel_mesh is not None
        else dist_manager.rank
    )
    set_seed(seed, rank=seed_rank)
    logger.info(f"Random seed: {seed} (rank offset: {seed_rank})")

    checkpoint_dir = getattr(cfg, "checkpoint_dir", None) or cfg.output_dir

    # -- Logging setup (rank 0 only) ----------------------------------------------
    train_writer = None
    val_writer = None
    log_jsonl = None
    run_dir = os.path.join(cfg.output_dir, cfg.run_id)
    if is_rank0:
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        train_writer = SummaryWriter(log_dir=os.path.join(run_dir, "tb", "train"))
        val_writer = SummaryWriter(log_dir=os.path.join(run_dir, "tb", "val"))
        log_jsonl = make_jsonl_logger(os.path.join(run_dir, "metrics.jsonl"))

    train_loader, val_loader, normalizer, dataset_info = build_dataloaders(
        cfg,
        domain_parallel_mesh=domain_parallel_mesh,
        data_parallel_mesh=data_parallel_mesh,
    )
    target_config: dict[str, FieldType] = dataset_info["targets"]
    resolve_scheduler(cfg, updates_per_epoch=len(train_loader))
    ### `metrics_list` is derived later from cfg.metrics (recipe-side);
    ### build_dataloaders no longer ships a "metrics" key in dataset_info.

    ### Log the resolved config AFTER build_dataloaders() because that's
    ### where `cfg.out_dim` is auto-derived from the chosen dataset's
    ### `targets:` block; resolving earlier would fail on the model
    ### template's `out_dim: ${out_dim}` interpolation.
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg, resolve=True)}")

    logger.info(f"Train samples: {len(train_loader.sampler)}")
    logger.info(f"Val samples: {len(val_loader.sampler)}")
    logger.info(f"Targets (from dataset YAML): {target_config}")

    # -- Log dataset metadata (rank 0) --------------------------------------------
    if is_rank0 and log_jsonl is not None:
        ### Use len(sampler) so manifest mode (where train and val share
        ### one underlying dataset) reports the actual per-split count,
        ### not the always-identical len(dataset). PyTorch always assigns
        ### a sampler (a default SequentialSampler when none is passed),
        ### so len(loader.sampler) is always defined.
        log_jsonl(
            {
                "phase": "dataset",
                "train_samples": len(train_loader.sampler),
                "val_samples": len(val_loader.sampler),
                "dataset_size": len(train_loader.dataset),
                "targets": target_config,
            }
        )

    # -- I/O benchmark mode: iterate dataloaders, skip model entirely -----------
    if cfg.get("benchmark_io", False):
        num_epochs = cfg.training.num_epochs
        max_steps = cfg.training.get("benchmark_max_steps", None)
        logger.info(
            f"benchmark_io=True  — benchmarking dataloader I/O only "
            f"({num_epochs} epoch(s), max_steps={max_steps})"
        )
        with torch.no_grad(), Profiler():
            for epoch in range(num_epochs):
                logger.info(f"--- Epoch {epoch + 1}/{num_epochs} ---")
                train_loader.set_epoch(epoch)
                benchmark_io_epoch(train_loader, "train", logger, max_steps=max_steps)
                benchmark_io_epoch(val_loader, "val", logger, max_steps=max_steps)
        logger.info("benchmark_io complete!")
        if is_rank0:
            if train_writer is not None:
                train_writer.close()
            if val_writer is not None:
                val_writer.close()
        return

    # -- Normal training path ---------------------------------------------------
    model = hydra.utils.instantiate(cfg.model, _convert_="partial")
    logger.info(f"Model: {model.__class__.__name__}")
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {num_params:,}")

    model.to(device)

    if domain_parallel_mesh is not None:
        # All ranks in a domain group process the same sample and must hold
        # identical weights; DDP below all-reduces gradients over the flat
        # world, which covers both the ddp and domain axes.
        sync_module_over_mesh(model, domain_parallel_mesh)

    if dist_manager.world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[dist_manager.local_rank],
            output_device=device,
        )

    if normalizer is not None:
        norm_summary = ", ".join(
            f"{k}({v['type']})" for k, v in normalizer.stats.items()
        )
        logger.info(f"Normalization: {norm_summary}")

    optimizer = build_muon_optimizer(model, cfg, compile_optimizer=cfg.compile)
    logger.info(f"Optimizer: {optimizer}")
    scheduler = hydra.utils.instantiate(cfg.training.scheduler, optimizer=optimizer)

    precision = cfg.precision
    scaler = _build_grad_scaler(precision, cfg.training.get("grad_scaler", None))
    grad_clip_norm = _resolve_grad_clip_norm(cfg.training.get("grad_clip_norm", None))

    # -- Log full config + model params (rank 0) ---------------------------------
    if is_rank0:
        flat_cfg = _flatten_config(
            OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)
        )
        if log_jsonl is not None:
            log_jsonl(
                {
                    "phase": "config",
                    "model": model.__class__.__name__,
                    "num_parameters": num_params,
                    "params": flat_cfg,
                }
            )

        # Save the full resolved config
        resolved_yaml = OmegaConf.to_yaml(cfg, resolve=True)
        config_artifact_path = os.path.join(run_dir, "resolved_config.yaml")
        with open(config_artifact_path, "w") as f:
            f.write(resolved_yaml)

    ### `target_config` was loaded from the chosen dataset YAML's
    ### `targets:` block by `build_dataloaders`.  The metrics list is
    ### now recipe-side: train.yaml's `cfg.metrics` is the canonical
    ### source. Falls back to the recipe's default set when unset.
    metrics_list = resolve_metrics(cfg)

    field_weights = resolve_field_weights(cfg)
    measure_weighted = bool(cfg.get("measure_weighted", True))
    mask_nonfinite_targets = bool(cfg.training.get("mask_nonfinite_targets", False))

    metric_calculator = MetricCalculator(
        target_config=target_config,
        n_spatial_dims=dataset_info["metric_spatial_dims"],
        metrics=metrics_list,
        measure_weighted=measure_weighted,
        mask_nonfinite_targets=mask_nonfinite_targets,
    )
    loss_calculator = LossCalculator(
        target_config=target_config,
        loss_type=cfg.training.get("loss_type", "huber"),
        field_weights=field_weights,
        measure_weighted=measure_weighted,
        mask_nonfinite_targets=mask_nonfinite_targets,
    )
    output_type = require_output_type(cfg)
    resolve_output_layout(cfg)  # fail fast on a bad layout, before epoch 1
    logger.info(f"Loss: {loss_calculator}")
    logger.info(f"Metrics: {metric_calculator}")
    logger.info(
        f"Model contract: input_type={cfg.input_type}, output_type={output_type}"
    )

    ### The EMA of the weights (`training.ema_decay` or
    ### `training.ema_relative_std`) is checkpointed as a file of its own; the
    ### model's file keeps the trained weights.
    ema_decay = cfg.training.get("ema_decay", None)
    ema_relative_std = cfg.training.get("ema_relative_std", None)
    ema = (
        None
        if ema_decay is None and ema_relative_std is None
        else ExponentialMovingAverage(model, ema_decay, relative_std=ema_relative_std)
    )
    ckpt_args = {
        "path": os.path.join(checkpoint_dir, cfg.run_id, "checkpoints"),
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "models": model if ema is None else [model, ema],
    }
    loaded_epoch = load_checkpoint(device=device, **ckpt_args)

    if cfg.compile:
        if domain_parallel_mesh is not None:
            # DDPOptimizer splits the compiled graph into gradient buckets and
            # re-fakeifies tensors at each split; it does not understand
            # ShardTensor and fails with "expected size <global>==<local>".
            # DDP itself is unaffected.
            torch._dynamo.config.optimize_ddp = False
        model = torch.compile(model)

    num_epochs = cfg.training.num_epochs
    val_epochs = _resolve_val_epochs(
        num_epochs,
        val_interval=cfg.training.get("val_interval", 1),
        val_start_fraction=cfg.training.get("val_start_fraction", 0.0),
        val_fractions=cfg.training.get("val_fractions", None),
    )
    logger.info(f"Starting training for {num_epochs} epochs...")

    # Unless profiling is enabled, this is a null context:
    with Profiler():
        for epoch in range(loaded_epoch, num_epochs):
            logger.info(f"--- Epoch {epoch + 1}/{num_epochs} ---")
            train_loader.set_epoch(epoch)

            train_loss, train_metrics = train_epoch(
                train_loader,
                model,
                optimizer,
                scheduler,
                loss_calculator,
                metric_calculator,
                logger,
                epoch,
                cfg,
                dist_manager,
                scaler,
                output_type=output_type,
                target_config=target_config,
                train_writer=train_writer,
                log_jsonl=log_jsonl,
                ema=ema,
                grad_clip_norm=grad_clip_norm,
            )

            if epoch in val_epochs:
                val_loss, val_metrics = val_epoch(
                    val_loader,
                    model,
                    loss_calculator,
                    metric_calculator,
                    logger,
                    epoch,
                    cfg,
                    dist_manager,
                    output_type=output_type,
                    target_config=target_config,
                    val_writer=val_writer,
                    log_jsonl=log_jsonl,
                    ema=ema,
                )
            else:
                val_loss, val_metrics = None, {}

            ### A training process can hold over a million long-lived Python
            ### objects, and every full collection scans them all, stalling
            ### every DDP rank. After the first epoch, collect once and freeze
            ### the survivors, so later collections skip them. A reference
            ### cycle through a frozen object is never collected.
            if epoch == loaded_epoch:
                gc.collect()
                gc.freeze()

            if is_rank0:
                if val_loss is not None:
                    all_keys = list(
                        dict.fromkeys(list(train_metrics) + list(val_metrics))
                    )
                    rows = [
                        [
                            k,
                            f"{train_metrics.get(k, float('nan')):.6f}",
                            f"{val_metrics.get(k, float('nan')):.6f}",
                        ]
                        for k in all_keys
                    ]
                    table = tabulate(
                        rows, headers=["Metric", "Train", "Val"], tablefmt="pretty"
                    )
                    logger.info(
                        f"\nEpoch [{epoch}/{cfg.training.num_epochs}] "
                        f"Train Loss: {train_loss:.6f}  Val Loss: {val_loss:.6f}\n"
                        f"{table}\n"
                    )
                else:
                    rows = [
                        [k, f"{train_metrics.get(k, float('nan')):.6f}"]
                        for k in train_metrics
                    ]
                    table = tabulate(
                        rows, headers=["Metric", "Train"], tablefmt="pretty"
                    )
                    logger.info(
                        f"\nEpoch [{epoch}/{cfg.training.num_epochs}] "
                        f"Train Loss: {train_loss:.6f}\n"
                        f"{table}\n"
                    )

            ### Step first so a checkpoint holds the schedule its resume uses.
            if cfg.training.get("scheduler_update_mode", "epoch") == "epoch":
                scheduler.step()

            is_last_epoch = epoch + 1 == num_epochs
            if (epoch % cfg.training.save_interval == 0 or is_last_epoch) and is_rank0:
                save_checkpoint(**ckpt_args, epoch=epoch + 1)
                if normalizer is not None:
                    norm_path = os.path.join(ckpt_args["path"], "norm_stats.pt")
                    torch.save(normalizer.stats, norm_path)

    if is_rank0:
        if train_writer is not None:
            train_writer.close()
        if val_writer is not None:
            val_writer.close()

    logger.info("Training completed!")


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="train",
)
def launch(cfg: DictConfig) -> None:
    """Hydra entry point: configure profiling and delegate to :func:`main`.

    Args:
        cfg: Hydra-composed config (override with ``--config-name``).
            When ``cfg.profile`` is truthy, torch profiling is enabled.
    """
    profiler = Profiler()
    if cfg.profile:
        profiler.enable("torch")
    profiler.initialize()
    main(cfg)
    profiler.finalize()


if __name__ == "__main__":
    launch()
