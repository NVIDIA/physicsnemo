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

"""Tests for :class:`physicsnemo.utils.logging.NonBlockingLogger`."""

import os
import re
import socket
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from physicsnemo.utils.logging import NonBlockingLogger

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)

### GPU clock cycles for torch.cuda._sleep: long enough (0.1 s or more) that
### copies queued behind it are still in flight when the test checks.
_BUSY_CYCLES = 500_000_000


def _recorder():
    """A ``log_fn`` that appends ``(values, args, kwargs)`` to a list."""
    calls = []
    return calls, lambda values, *args, **kwargs: calls.append((values, args, kwargs))


def _count_waits(monkeypatch):
    """Count explicit event, stream and device waits; returns the list."""
    waits = []
    for owner, name in (
        (torch.cuda.Event, "synchronize"),
        (torch.cuda.Stream, "synchronize"),
        (torch.cuda, "synchronize"),
    ):
        original = getattr(owner, name)

        def counted(*args, _original=original, _name=f"{owner}.{name}", **kwargs):
            waits.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)
    return waits


def test_logs_nested_values_in_order_as_python_numbers(device):
    """Each call reaches ``log_fn`` once, in order, with its args, and with its
    values as nested dicts of Python numbers in the order they were given
    (packing sorts the keys), bitwise equal to ``.item()``."""
    calls, log_fn = _recorder()
    expected = []
    with NonBlockingLogger(log_fn) as logger:
        for step in range(4):
            loss = torch.tensor(1.37, device=device) / (step + 1)
            metrics = TensorDict({"z_l2": loss.sqrt(), "a_l2": loss * 3})
            logger.log({"loss": loss, "metrics": metrics}, step, phase="train")
            expected.append(
                (
                    {
                        "loss": loss.item(),
                        "metrics": {
                            "z_l2": metrics["z_l2"].item(),
                            "a_l2": metrics["a_l2"].item(),
                        },
                    },
                    (step,),
                    {"phase": "train"},
                )
            )
    assert calls == expected
    assert list(calls[0][0]["metrics"]) == ["z_l2", "a_l2"]
    assert all(type(values["loss"]) is float for values, _, _ in calls)


def test_integers_and_float64_values_stay_exact(device):
    """Next to float32 and 16-bit values, integers (here above 2**24, past
    float32's exact range), bools and float64 values are logged exactly."""
    calls, log_fn = _recorder()
    fine = 1 + 2.0**-40  # not representable in float32
    with NonBlockingLogger(log_fn) as logger:
        logger.log(
            {
                "f32": torch.tensor(0.5, device=device),
                "count": torch.tensor(2**24 + 1, device=device),
                "bool": torch.tensor(True, device=device),
            }
        )
        logger.log(
            {
                "bf16": torch.tensor(1.0078125, dtype=torch.bfloat16, device=device),
                "f64": torch.tensor(fine, dtype=torch.float64, device=device),
            }
        )
    assert [values for values, _, _ in calls] == [
        {"f32": 0.5, "count": 2.0**24 + 1, "bool": 1.0},
        {"bf16": 1.0078125, "f64": fine},
    ]


def test_values_are_read_when_logged(device):
    """A value changed in place after :meth:`log` is logged as it was."""
    calls, log_fn = _recorder()
    total = torch.zeros((), device=device)
    with NonBlockingLogger(log_fn) as logger:
        for step in range(3):
            total += step + 1
            logger.log({"total": total})
    assert [values["total"] for values, _, _ in calls] == [1.0, 3.0, 6.0]


def test_empty_values_still_call_log_fn():
    calls, log_fn = _recorder()
    with NonBlockingLogger(log_fn) as logger:
        logger.log({}, 3)
    assert calls == [({}, (3,), {})]


def test_empty_nested_mappings_come_back_empty():
    """An empty nested ``dict`` or ``TensorDict`` reaches ``log_fn`` as ``{}``."""
    calls, log_fn = _recorder()
    with NonBlockingLogger(log_fn) as logger:
        logger.log({"losses": {}, "loss": torch.tensor(0.5), "metrics": TensorDict()})
    assert calls[0][0] == {"losses": {}, "loss": 0.5, "metrics": {}}
    assert list(calls[0][0]) == ["losses", "loss", "metrics"]


def test_landed_records_are_logged_during_log():
    """Each :meth:`log` call logs the records whose copies have landed (on the
    CPU, its own) before it returns, so records do not wait for the end."""
    calls = []
    logger = NonBlockingLogger(lambda values, step: calls.append(step))
    for step in range(3):
        logger.log({"loss": torch.tensor(float(step))}, step)
        assert calls == list(range(step + 1))


class _Subclass(torch.Tensor):
    """Stands in for tensor subclasses such as ``DTensor``."""


@pytest.mark.parametrize(
    "value, kind",
    [
        (torch.zeros(3), "Tensor of shape (3,)"),
        (torch.zeros(2, 2), "Tensor of shape (2, 2)"),
        (torch.zeros(()).as_subclass(_Subclass), "_Subclass of shape ()"),
        (0.5, "float of shape ()"),
    ],
)
def test_rejects_values_other_than_plain_scalar_tensors(value, kind):
    """:meth:`log` raises at once, naming the value, rather than when the
    record is logged."""
    with pytest.raises(ValueError, match=rf"'metrics/u' is a {re.escape(kind)}"):
        NonBlockingLogger(print).log({"metrics": {"u": value}})


@requires_cuda
def test_copies_in_flight_wait_without_syncing_the_host(monkeypatch):
    """With the GPU busy, :meth:`log` returns before its copy lands, without
    a host-device sync; ``flush(wait=False)`` logs nothing yet, and ``flush()``
    waits and logs every call, in order."""
    calls, log_fn = _recorder()
    logger = NonBlockingLogger(log_fn)
    torch.cuda.synchronize()
    waits = _count_waits(monkeypatch)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        torch.cuda._sleep(_BUSY_CYCLES)
        for step in range(3):
            logger.log({"loss": torch.full((), step + 0.5, device="cuda")}, step)
        logger.flush(wait=False)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert calls == [] and waits == []
    logger.flush()
    assert calls == [({"loss": step + 0.5}, (step,), {}) for step in range(3)]


@requires_cuda
def test_error_exit_logs_only_landed_records_without_waiting(monkeypatch):
    """When the ``with`` block raises, the records whose copies have landed
    are logged, in order, and the ones still in flight are dropped without a
    wait; the error propagates."""
    calls, log_fn = _recorder()
    with pytest.raises(RuntimeError, match="step failed"):
        with NonBlockingLogger(log_fn) as logger:
            logger.log({"loss": torch.ones((), device="cuda")}, 0)
            torch.cuda.synchronize()  # step 0's copy has landed
            waits = _count_waits(monkeypatch)
            torch.cuda._sleep(_BUSY_CYCLES)
            logger.log({"loss": torch.zeros((), device="cuda")}, 1)
            raise RuntimeError("step failed")
    assert calls == [({"loss": 1.0}, (0,), {})]
    del logger  # the record still in flight was dropped, not left to the deletion
    assert calls == [({"loss": 1.0}, (0,), {})]
    assert waits == []
    torch.cuda.synchronize()


@requires_cuda
def test_deleting_the_logger_logs_the_records_still_in_flight():
    """Without a ``with`` block or a final :meth:`flush`, deleting the logger
    waits for the copies still in flight and logs them, as a buffered file
    flushes when it is closed."""
    calls, log_fn = _recorder()
    logger = NonBlockingLogger(log_fn)
    torch.cuda._sleep(_BUSY_CYCLES)
    for step in range(2):
        logger.log({"loss": torch.full((), step + 0.5, device="cuda")}, step)
    assert calls == []
    del logger
    assert calls == [({"loss": step + 0.5}, (step,), {}) for step in range(2)]


def test_device_time_is_none_without_a_cuda_event():
    """With ``device_time``, a call without a CUDA copy gets
    ``device_seconds=None``. By default, ``log_fn`` gets no ``device_seconds``."""
    calls, log_fn = _recorder()
    with NonBlockingLogger(log_fn, device_time=True) as logger:
        logger.log({"loss": torch.tensor(0.5)}, 0)
        logger.log({}, 1)
    assert calls == [
        ({"loss": 0.5}, (0,), {"device_seconds": None}),
        ({}, (1,), {"device_seconds": None}),
    ]
    calls, log_fn = _recorder()
    with NonBlockingLogger(log_fn) as logger:
        logger.log({"loss": torch.tensor(0.5)}, 0)
    assert calls == [({"loss": 0.5}, (0,), {})]


def test_device_time_rejects_a_callers_device_seconds():
    """With ``device_time``, :meth:`log` raises rather than overwrite a
    caller's ``device_seconds``. By default, it passes one on as it is."""
    calls, log_fn = _recorder()
    with NonBlockingLogger(log_fn, device_time=True) as logger:
        with pytest.raises(ValueError, match="device_seconds"):
            logger.log({"loss": torch.tensor(0.5)}, 0, device_seconds=1.0)
    assert calls == []
    with NonBlockingLogger(log_fn) as logger:
        logger.log({"loss": torch.tensor(0.5)}, 0, device_seconds=1.0)
    assert calls == [({"loss": 0.5}, (0,), {"device_seconds": 1.0})]


@requires_cuda
def test_device_time_times_the_stream_between_calls(monkeypatch):
    """With ``device_time``, each call's ``device_seconds`` is the stream's
    time since the previous call, the first since entering the ``with``
    block: GPU sleeps of 1, 2 and 3 units take times in that ratio, summing to
    the host's wall time. The steps add no host-device sync. Outside a ``with``
    block, the first call has no start, so its time is ``None``."""
    calls, log_fn = _recorder()
    cycles = _BUSY_CYCLES // 5
    torch.cuda._sleep(cycles)  # warm up the sleep kernel
    torch.cuda.synchronize()
    waits = _count_waits(monkeypatch)
    previous = torch.cuda.get_sync_debug_mode()
    wall = time.perf_counter()
    with NonBlockingLogger(log_fn, device_time=True) as logger:
        torch.cuda.set_sync_debug_mode("error")
        try:
            for step in range(3):
                torch.cuda._sleep(cycles * (step + 1))
                logger.log({"loss": torch.full((), 0.5, device="cuda")}, step)
            while len(calls) < 3:  # each time is read without a wait
                logger.flush(wait=False)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        assert waits == []
    wall = time.perf_counter() - wall
    seconds = [kwargs["device_seconds"] for _, _, kwargs in calls]
    assert 0.8 * wall < sum(seconds) <= wall
    for step in range(3):
        assert seconds[step] == pytest.approx(seconds[0] * (step + 1), rel=0.1)

    calls, log_fn = _recorder()
    logger = NonBlockingLogger(log_fn, device_time=True)
    for step in range(2):
        torch.cuda._sleep(cycles)
        logger.log({"loss": torch.full((), 0.5, device="cuda")}, step)
    logger.flush()
    assert calls[0][2] == {"device_seconds": None}
    assert calls[1][2]["device_seconds"] == pytest.approx(seconds[0], rel=0.1)


@requires_cuda
def test_device_time_restarts_on_another_stream():
    """Times on two streams are not ordered: a copy on a side stream can land
    before an entry event queued behind work on the current stream. So a call
    on another stream than the previous one gets ``device_seconds=None``, and
    the next call on that stream is timed from it."""
    calls, log_fn = _recorder()
    side = torch.cuda.Stream()
    torch.cuda._sleep(_BUSY_CYCLES)  # the entry event waits behind this
    with NonBlockingLogger(log_fn, device_time=True) as logger:
        with torch.cuda.stream(side):
            for step in range(2):
                logger.log({"loss": torch.full((), 0.5, device="cuda")}, step)
        logger.log({"loss": torch.full((), 0.5, device="cuda")}, 2)
    seconds = [kwargs["device_seconds"] for _, _, kwargs in calls]
    assert seconds[0] is None and seconds[2] is None
    assert seconds[1] >= 0


def _reduce_rank(rank, port):
    """One rank of :func:`test_reduce_op_logs_all_rank_means`."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        loss = torch.tensor(1.0 + rank)
        ### The ranks give the same keys in different orders.
        values = (
            {"loss": loss, "metrics": {"l2": loss * 10}}
            if rank == 0
            else {"metrics": {"l2": loss * 10}, "loss": loss}
        )
        calls, log_fn = _recorder()
        with NonBlockingLogger(log_fn, reduce_op=dist.ReduceOp.AVG) as logger:
            logger.log(values)
            ### Averaged in float32: the mean, 1 + 2**-8, is not a bfloat16.
            logger.log({"bf16": torch.tensor(1 + rank / 128, dtype=torch.bfloat16)})
        own_calls, own_log_fn = _recorder()
        with NonBlockingLogger(own_log_fn) as logger:
            logger.log(values)
        assert calls[0][0] == {"loss": 1.5, "metrics": {"l2": 15.0}}
        assert list(calls[0][0]) == list(values)  # each rank's own key order
        assert calls[1][0] == {"bf16": 1 + 2**-8}
        assert own_calls[0][0] == {
            "loss": 1.0 + rank,
            "metrics": {"l2": 10.0 + 10 * rank},
        }
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available()
    or not dist.is_gloo_available()
    or "spawn" not in mp.get_all_start_methods(),
    reason="needs gloo and the spawn start method",
)
def test_reduce_op_logs_all_rank_means():
    """With ``reduce_op=AVG`` on two CPU ranks, each rank logs the all-rank
    means, even when the ranks give the keys in different orders, and 16-bit
    values are averaged in float32; without it, each rank logs its own
    values."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_reduce_rank, args=(port,), nprocs=2)
