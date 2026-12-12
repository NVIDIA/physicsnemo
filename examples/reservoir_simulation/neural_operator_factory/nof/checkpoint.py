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

"""Commit training state at epoch boundaries and restore its derived outputs."""

import json
import math
import mmap
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from filelock import FileLock, Timeout

from nof.data.prepared_artifact import file_sha256
from nof.distributed import matching_workers, primary_io, rank, world_size


@contextmanager
def training_directory(run, resume):
    """Allow one writer and require an explicit restart in an existing run."""
    if resume:
        if not (run / "latest.pt").is_file():
            raise ValueError("Resume requires a completed training epoch in latest.pt")
    else:
        run.mkdir(parents=True, exist_ok=False)
    lock = FileLock(run / ".train.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as error:
        raise ValueError("The run directory is in use by another trainer") from error
    try:
        yield
    finally:
        lock.release()


@contextmanager
def _atomic_file(path):
    """Publish a completed file with a single same-directory rename."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def _restore_history(run, history):
    data = "".join(
        json.dumps(entry, allow_nan=False) + "\n" for entry in history
    ).encode()
    path = run / "epochs.jsonl"
    if path.is_file() and path.read_bytes() == data:
        return
    with _atomic_file(path) as stream:
        stream.write(data)


def _restore_best(run, digest):
    """Finish a selected checkpoint publication interrupted after its epoch committed."""
    for path in (run / "best.pt", run / ".best.pending.pt"):
        if path.is_file() and file_sha256(path) == digest:
            if path.name != "best.pt":
                os.replace(path, run / "best.pt")
            return
    raise ValueError("The selected best checkpoint does not match latest.pt")


def save_epoch(run, checkpoint, improved, record):
    """Commit latest first, then publish the selected best weights and epoch history."""
    pending = run / ".best.pending.pt"
    if improved:
        best = {
            k: checkpoint[k]
            for k in (
                "epoch",
                "spec",
                "identity",
                "training",
                "field_state",
                "well_state",
            )
        }
        best.update(schema_version=1, validation_field_loss=checkpoint["best_loss"])
        with _atomic_file(pending) as stream:
            torch.save(best, stream)
        checkpoint["best_sha256"] = file_sha256(pending)
    with _atomic_file(run / "latest.pt") as stream:
        torch.save(checkpoint, stream)
    if improved:
        os.replace(pending, run / "best.pt")
    with (run / "epochs.jsonl").open("ab") as log:
        log.write(record)
    return checkpoint["best_sha256"]


def restore_weights(checkpoint, field, head):
    """Strictly restore field and optional well weights with their fitted scaler buffers."""
    field.load_state_dict(checkpoint["field_state"], strict=True)
    if head is None:
        return
    saved = checkpoint["well_state"]
    for name in ("center", "scale", "response_scale"):
        fitted = getattr(head, name).detach().cpu()
        if (
            name not in saved
            or saved[name].dtype != fitted.dtype
            or not torch.equal(saved[name], fitted)
        ):
            raise ValueError(
                f"Checkpoint scaler {name} differs from the prepared training scaler"
            )
    head.load_state_dict(saved, strict=True)


def _worker_rng(state):
    """Admit the checkpoint format and select the calling rank's random state."""
    size = world_size()
    kind = state.get("kind")
    if size == 1:
        if kind == "distributed_training":
            raise ValueError(
                "A distributed checkpoint cannot resume single-device training"
            )
        if state.get("schema_version") != 1 or kind != "single_device_training":
            raise ValueError("Unsupported training checkpoint in latest.pt")
        return state["rng_state"]
    if kind != "distributed_training":
        raise ValueError(
            "Distributed resume requires a distributed training checkpoint"
        )
    if state.get("schema_version") != 2:
        raise ValueError(
            "Distributed resume requires a checkpoint with per-rank RNG state"
        )
    if type(state.get("world_size")) is not int or state["world_size"] != size:
        raise ValueError("Resume world size differs from the saved training checkpoint")
    rng = state.get("rng_state")
    workers = rng.get("by_rank") if isinstance(rng, dict) else None
    if (
        not isinstance(workers, list)
        or len(workers) != size
        or any(
            not isinstance(entry, dict)
            or type(entry.get("rank")) is not int
            or entry["rank"] != index
            for index, entry in enumerate(workers)
        )
    ):
        raise ValueError("Distributed resume requires exactly one RNG state per rank")
    return workers[rank()]


def _load_epoch(
    state, contract, field, head, optimizer, scheduler, order, device, stop
):
    """Restore one worker independently before any files are repaired."""
    rng = _worker_rng(state)
    for key, expected in contract.items():
        if state.get(key) != expected:
            raise ValueError(f"Resume {key} differs from the saved training checkpoint")
    if (state["well_state"] is None) != (head is None):
        raise ValueError("Resume well model differs from the saved training checkpoint")
    epoch, history = state["epoch"], state["history"]
    schedule = state["scheduler_state"]
    groups = state["optimizer_state"]["param_groups"]
    if (
        type(epoch) is not int
        or not 1 <= epoch <= stop
        or [row["epoch"] for row in history] != list(range(1, epoch + 1))
        or schedule["last_epoch"] != epoch
        or schedule["T_max"] != contract["training"]["epochs"]
        or schedule["_last_lr"] != [g["lr"] for g in groups]
        or schedule["base_lrs"] != [g["initial_lr"] for g in groups]
    ):
        raise ValueError("Resume epoch, scheduler or training history is inconsistent")
    losses = [row["validation"]["field_loss"] for row in history]
    if (
        not all(math.isfinite(value) for value in losses)
        or state["best_loss"] != min(losses)
        or state["best_epoch"] != losses.index(min(losses)) + 1
    ):
        raise ValueError("Resume validation history and best epoch are inconsistent")
    restore_weights(state, field, head)
    optimizer.load_state_dict(state["optimizer_state"])
    scheduler.load_state_dict(state["scheduler_state"])
    try:
        order.set_state(state["rng_state"]["order_generator"])
        torch.set_rng_state(rng["torch_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["torch_cuda"], device)
        elif rng["torch_cuda"] is not None:
            raise ValueError("CPU checkpoint contains CUDA RNG state")
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"Invalid checkpoint RNG state on rank {rank()}") from error


def restore_epoch(
    run, contract, field, head, optimizer, scheduler, order, device, stop
):
    """Admit every worker before the writer recovers the best weights and epoch log."""
    with matching_workers("checkpoint resume") as receipt:
        # Let workers share the checkpoint's file-backed pages during restore.
        # A private mapping keeps in-place Adam updates off the committed file.
        use_mmap = (
            world_size() > 1
            and os.name == "posix"
            and torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE
        )
        state = torch.load(
            run / "latest.pt", map_location="cpu", weights_only=True, mmap=use_mmap
        )
        _load_epoch(
            state, contract, field, head, optimizer, scheduler, order, device, stop
        )
        epoch, best_epoch, best_loss, digest = (
            state[k] for k in ("epoch", "best_epoch", "best_loss", "best_sha256")
        )
        receipt.update(epoch=epoch, best_epoch=best_epoch, best_sha256=digest)
        history = state["history"] if rank() == 0 else []
        del state
    with primary_io() as primary:
        if primary:
            _restore_best(run, digest)
            _restore_history(run, history)
    return epoch, history, best_epoch, best_loss, digest
