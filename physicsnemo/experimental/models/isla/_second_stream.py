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

r"""A device's second CUDA stream, for the part of ``ISLA.query_chunks`` that reads
no parameter, and the keeper of what that part makes.

A training step's start is bound by the host: the case's inputs, the forest's
structure and the points' geometry launch thousands of small kernels and wait for
the device a dozen times. On the caller's stream each of those waits is also a
wait for everything queued there before, which in a training loop is the tail of
the step before. On a second stream they wait for that stream alone, so the host
gets through them while the device still works on the caller's queue
(:meth:`SecondStream.run`).

What the second stream makes lives in that stream's pool of the caching allocator,
and the caller's stream reads it. That is the one hazard. Memory that the host
frees goes back to its pool at once, and the next allocation on its stream may
take and write it, whatever another stream still has queued that reads it. So a
:class:`SecondStream` keeps what each call's work returned, as one object and
whatever that object holds, and lets go of it by a fixed rule that rests on the
streams' order and on no timing. The work therefore returns everything it makes
that outlives it, and the caller names whatever the work stores in an object of
the caller's (a mesh caches its cells' measures and normals where they are first
computed):

- it keeps what call :math:`k` made until call :math:`k + 2`;
- at call :math:`k + 2`, before it lets go, its stream waits for an event that the
  caller's stream recorded at call :math:`k + 1`.

The caller's side of the rule: everything that reads what call :math:`k` made is
issued before call :math:`k + 1`, on the one stream that every call is made from
(:attr:`SecondStream.calls` tells a reader whether a later call was made). Then
every such read lies before that event on the caller's stream, and every later
write of the freed memory lies after it on the second stream. The wait is over
before it starts unless the device is more than a whole call behind the host.
Because the rule counts calls, the memory the keeper holds at any point of a call
is the same in every run; what the last two calls made stays allocated while the
process lives.

Work whose result is tensors alone, read by the caller as long as it holds them
(each chunk's part of a prediction, shared by its blocks), is handed over instead
(:meth:`SecondStream.hand_over`): each tensor is marked as in use on the caller's
stream, so the allocator reuses its memory only once the caller's stream has passed
every read queued before it was freed. Nothing is kept then, and the caller has no
rule to follow.

A long kernel inside one function, whose result the function reads only at its end,
can run beside the function's other work on the device's side stream
(:class:`SideStream`): the host's waits for that other work then no longer wait for
the long kernel too. Its memory rule is the hand-over's, both ways: what the work
reads is marked as in use on the side stream, and what the caller reads of its
result as in use on the caller's.

Host work that another part's long waits do not need can fill them
(:func:`set_aside`): it is set aside at the start of that part and issued, on a
stream of its own, at the part's first long wait for the device
(:func:`run_set_aside`), so the host does it while the device runs what the part
waits for.
"""

import contextlib
import contextvars
from collections import deque
from collections.abc import Callable
from functools import cache
from typing import TypeVar

import torch

from physicsnemo.core.function_spec import FunctionSpec

T = TypeVar("T")


class SecondStream:
    r"""The second CUDA stream of ``device`` (module docstring): a stream of high
    priority, so that its short kernels are not queued behind the long ones of
    the caller's stream, and the keeper of what its last two calls made.

    Parameters
    ----------
    device : torch.device
        The CUDA device.
    """

    def __init__(self, device: torch.device) -> None:
        self.stream = torch.cuda.Stream(device, priority=-1)
        #: The number of :meth:`run` calls made. What a call made may be read
        #: until the next call.
        self.calls = 0
        self._kept: deque = deque()
        self._caller_at_last_call: torch.cuda.Event | None = None

    def run(self, ready: torch.cuda.Event, work: Callable[[], T], stored: object = None) -> T:
        r"""Run ``work`` on this stream once ``ready`` has completed, and return what
        it made, complete: the host waits for this stream (and no other) at the end,
        so the caller's stream needs no wait to read the result, and the caller may
        free what ``work`` read once this returns. A call in which ``work`` raises is
        a call like any other to the rule.

        Parameters
        ----------
        ready : torch.cuda.Event
            An event after which everything ``work`` reads is complete. Nothing
            may write what ``work`` reads between that event and this call's return.
        work : Callable[[], T]
            The work. Torch's, Triton's and Warp's kernels inside it launch on this
            stream, but for work it runs beside it (on the side stream, or set
            aside: :class:`SideStream`, :func:`set_aside`), which this stream waits
            for before the call returns. It must read nothing that the caller's stream writes after
            ``ready`` (a parameter, for one, which an optimizer step still queued
            there may write), build no autograd graph (a backward pass would run
            its part of the graph on this stream, unkept), and return everything it
            makes that outlives it (module docstring).
        stored : object, optional, default=None
            Where ``work`` stores what it makes in the caller's objects: containers
            that hold it, such as the meshes' caches. Kept like what ``work``
            returns, also when ``work`` raises.

        Returns
        -------
        T
            What ``work`` returned, kept by this object with ``stored`` until the
            second call after this one (module docstring).
        """
        caller_now = torch.cuda.current_stream(self.stream.device).record_event()
        with self._on_stream(ready):
            if len(self._kept) == 2:
                ### The rule (module docstring): the caller's stream has passed the
                ### call before this one, so it has read all that the call before
                ### that one made, before this stream may write that memory again.
                self.stream.wait_event(self._caller_at_last_call)
                self._kept.popleft()
            kept = [stored]
            self._kept.append(kept)
            self._caller_at_last_call = caller_now
            self.calls += 1
            made = work()
        kept.append(made)
        return made

    def hand_over(self, ready: torch.cuda.Event, work: Callable[[], T]) -> T:
        r"""Run ``work`` on this stream once ``ready`` has completed, as :meth:`run`
        does, and hand what it made to the caller's stream instead of keeping it
        (module docstring): every tensor of the result is marked as in use on the
        caller's stream (:meth:`torch.Tensor.record_stream`). The caller may read the
        result for as long as it holds it. Nothing is kept, and the call is not
        counted in :attr:`calls`.

        Parameters
        ----------
        ready : torch.cuda.Event
            As in :meth:`run`.
        work : Callable[[], T]
            As in :meth:`run`, and it stores nothing in the caller's objects: all it
            makes that outlives it is in what it returns, a tensor or tuples and
            lists of tensors and other values.

        Returns
        -------
        T
            What ``work`` returned.
        """
        caller = torch.cuda.current_stream(self.stream.device)
        with self._on_stream(ready):
            made = work()
        for t in _tensors(made):
            t.record_stream(caller)
        return made

    @contextlib.contextmanager
    def _on_stream(self, ready: torch.cuda.Event):
        r"""This stream as the current one, waiting for ``ready``; the host waits for
        it at the end."""
        with torch.cuda.stream(self.stream):
            ### Warp launches on its own current stream, which is ordered after the
            ### caller's whole queue: give it this one, without the wait for the other
            ### that its scope would start with.
            _, warp_stream = FunctionSpec.warp_launch_context(torch.empty(0, device=self.stream.device))
            with FunctionSpec.warp_stream_scope(warp_stream, sync_enter=False):
                self.stream.wait_event(ready)
                try:
                    yield
                finally:
                    self.stream.synchronize()

    def idle_bytes(self, private_pools: bool = False) -> int:
        r"""The memory that this stream's pool of the caching allocator holds and
        does not use now, with the side stream's (:func:`side_stream`), which the
        work's geometry runs a part on, and that of work set aside
        (:func:`aside_stream`), which the work's forest runs on: what the work's
        temporaries took and gave back, which stays in the pools for the next call.

        Another stream's allocation cannot take it: the allocator gives one stream's
        idle memory to another only when the device has none left, by releasing
        every pool's, which the pools then take again. So a caller that sizes its own
        work on another stream to the device's memory counts this as unavailable.
        The allocator's books are the host's, so the number is the same in every run
        of the same calls, whatever the device's timing; it grows with the largest
        work so far, until the allocator releases what it holds idle (when the
        device has no memory left, or ``torch.cuda.empty_cache()``). With
        ``private_pools``, every private pool's too (:func:`idle_bytes`).

        Parameters
        ----------
        private_pools : bool, optional, default=False
            Count every private pool's memory too.

        Returns
        -------
        int
            Bytes reserved for these streams and not allocated.
        """
        device = self.stream.device
        return idle_bytes(self.stream, side_stream(device), aside_stream(device), private_pools=private_pools)


def idle_bytes(*streams: torch.cuda.Stream, private_pools: bool = False) -> int:
    r"""The memory that the caching allocator's pools of ``streams``, of one device,
    hold and do not use now (:meth:`SecondStream.idle_bytes`), and with
    ``private_pools`` that of every private pool of the device: a CUDA graph's (the
    compiled blocks' in a training step, ``ISLA.compile_blocks``, or an optimizer's).
    An allocation of the default pool takes none of it. A graph's replays leave
    what they make out of the allocator's books, so ``torch.cuda.memory_allocated``
    does not count it, and here it counts as held. One snapshot of the allocator.

    Parameters
    ----------
    *streams : torch.cuda.Stream
        Streams of one device.
    private_pools : bool, optional, default=False
        Count every private pool's memory too.

    Returns
    -------
    int
        Bytes reserved for these streams (and the private pools) and not allocated.
    """
    device, ids = streams[0].device.index, {s.cuda_stream for s in streams}
    ### Allocator-internal fields of the snapshot; a missing one counts as the default pool.
    return sum(
        segment["total_size"] - segment["allocated_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device
        and (
            segment.get("stream") in ids
            or (private_pools and tuple(segment.get("segment_pool_id", (0, 0))) != (0, 0))
        )
    )


class SideStream:
    r"""Work beside the current stream, inside one function: :meth:`run` issues it on
    the device's side stream (:func:`side_stream`, or another stream given) once an
    event of the current stream has completed, and :meth:`join` makes the current stream wait for it. Until then
    the host's waits on the current stream do not wait for it, where that stream is
    one of its own (the second stream, :class:`SecondStream`). The legacy default
    stream also waits for the blocking streams that guard Warp's launches
    (:meth:`~physicsnemo.core.function_spec.FunctionSpec.warp_stream_scope`), and so
    for the side stream's work before them: there the work runs beside nothing, in
    the same order.

    The work's inputs are marked as in use on the side stream, so the caller's stream
    reuses none of their memory before the work has read them, whenever the caller
    lets go of them. What the work makes lives in the side stream's pool;
    :meth:`join` marks what the caller reads of it afterwards as in use on the
    current stream.

    Parameters
    ----------
    device : torch.device
        The CUDA device.
    stream : torch.cuda.Stream, optional, default=None
        The stream to run the work on (``None``: the device's side stream).
    """

    def __init__(self, device: torch.device, stream: torch.cuda.Stream | None = None) -> None:
        self._caller = torch.cuda.current_stream(device)
        self._stream = side_stream(device) if stream is None else stream

    def run(self, ready: torch.cuda.Event, work: Callable[[], T], reads: object) -> T:
        r"""Issue ``work`` on the side stream once ``ready`` has completed; its torch,
        Triton and Warp kernels launch there.

        Parameters
        ----------
        ready : torch.cuda.Event
            An event of the current stream after which everything ``work`` reads is
            complete.
        work : Callable[[], T]
            The work. It builds no autograd graph.
        reads : object
            Every tensor of the caller's that ``work`` reads: a tensor, or tuples and
            lists of tensors and other values.

        Returns
        -------
        T
            What ``work`` returned, which the caller reads only after :meth:`join`.
        """
        with torch.cuda.stream(self._stream):
            _, warp_stream = FunctionSpec.warp_launch_context(torch.empty(0, device=self._stream.device))
            with FunctionSpec.warp_stream_scope(warp_stream, sync_enter=False):
                self._stream.wait_event(ready)
                for t in _tensors(reads):
                    t.record_stream(self._stream)
                return work()

    def join(self, *made: torch.Tensor) -> None:
        r"""Make the current stream wait for the work, and mark ``made``, the tensors
        of the work that the caller reads afterwards, as in use on it.

        Parameters
        ----------
        *made : torch.Tensor
            What the caller reads of the work's result.
        """
        self._caller.wait_stream(self._stream)
        for t in made:
            t.record_stream(self._caller)


@cache
def side_stream(device: torch.device) -> torch.cuda.Stream:
    r"""The process's side stream of ``device`` (:class:`SideStream`), made at the first
    call: one per device, so that its allocator pool is reused from call to call. Its
    priority is the second stream's, above the compute stream's: the work beside which
    it runs waits for it at the end, so it does not queue behind the compute stream's
    long kernels either."""
    return torch.cuda.Stream(device, priority=-1)


@cache
def aside_stream(device: torch.device) -> torch.cuda.Stream:
    r"""The process's stream of ``device`` for work set aside (:func:`set_aside`),
    made at the first call, at the side stream's priority: a stream of its own, so
    that the work's waits for its kernels wait neither for the part's nor for the
    side stream's."""
    return torch.cuda.Stream(device, priority=-1)


#: The work set aside for the next long wait of the part that runs in the block of
#: :func:`set_aside` (``None`` outside one).
_SET_ASIDE: contextvars.ContextVar = contextvars.ContextVar("isla_set_aside", default=None)


class _Aside:
    r"""Work set aside (:func:`set_aside`): issued once, at its first call."""

    def __init__(self, issue: Callable[[], object]) -> None:
        self._issue, self.issued, self.result = issue, False, None

    def __call__(self) -> None:
        if not self.issued:
            self.issued = True
            self.result = self._issue()


@contextlib.contextmanager
def set_aside(work: Callable[[], T], reads: object, device: torch.device):
    r"""Set ``work`` aside for the host's first long wait for the device inside the
    block (:func:`run_set_aside`), or for the block's end if none comes, and yield a
    list that holds what it returned after the block.

    On CUDA the work runs on its own stream (:func:`aside_stream`, as
    :class:`SideStream` runs it) once the current stream has completed what was
    queued on it before the block, and the current stream waits for it at the
    block's end, also when the block raises. So the work's waits for the device wait
    for its own kernels alone, and the block's for the work only after its end. What
    the work makes lives in that stream's pool, and only work set aside later writes
    that memory again once the caller lets go of it: that work starts after what the
    current stream had queued at the start of its own block. So a caller reads the
    result on the current stream before that, or keeps it by the rule of
    :class:`SecondStream`, whose work holds the block.

    Parameters
    ----------
    work : Callable[[], T]
        The work. It reads only what was made before the block, builds no autograd
        graph, and sets its own grad and autocast modes: it runs in those of the
        wait.
    reads : object
        Every tensor of the caller's that ``work`` reads (as in
        :meth:`SideStream.run`).
    device : torch.device
        The device of the work.

    Yields
    ------
    list
        Empty in the block; after it, the one result of ``work``.
    """
    side = SideStream(device, aside_stream(device)) if device.type == "cuda" else None
    if side is None:
        aside = _Aside(work)
    else:
        ready = torch.cuda.current_stream(device).record_event()
        aside = _Aside(lambda: side.run(ready, work, reads))
    out: list = []
    token = _SET_ASIDE.set(aside)
    try:
        yield out
        aside()
    finally:
        _SET_ASIDE.reset(token)
        if side is not None:
            side.join()
    out.append(aside.result)


def run_set_aside() -> None:
    r"""Issue the work set aside for this wait (:func:`set_aside`), if any is still
    waiting: a part calls this just before a wait for the device that its own
    kernels make long."""
    aside = _SET_ASIDE.get()
    if aside is not None:
        aside()


def _tensors(made):
    r"""The tensors of ``made``: a tensor, or tuples and lists of them and other values."""
    if isinstance(made, torch.Tensor):
        yield made
    elif isinstance(made, (tuple, list)):
        for part in made:
            yield from _tensors(part)


@cache
def second_stream(device: torch.device) -> SecondStream:
    r"""The process's :class:`SecondStream` of ``device`` (with its index, as a
    tensor reports it), made at the first call: one per device, so that its
    allocator pool is reused from call to call."""
    return SecondStream(device)
