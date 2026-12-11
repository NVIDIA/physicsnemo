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

"""``ISLA.query_chunks`` with ``ready``: the part of the call that reads no parameter,
on the device's second CUDA stream (``_second_stream.py``).

Two things make that safe, and each has its test here.

- **The part reads no parameter** (CPU): an optimizer step that the caller's stream
  still has queued may write the parameters while the second stream runs.
- **What the second stream makes is kept** while the caller's stream may still read
  it (CUDA): the allocator alone would hand that memory to the stream's next call.
  ``SecondStream`` keeps it by a fixed rule; a result used too late raises.

A test of the second kind proves something only when the caller's stream really is
behind: a comparison that reads values to the host after each step drains that
stream, and any mistake passes it. So these tests hold the caller's stream back with
``torch.cuda._sleep``, read nothing in between, and check for each step that the
stream had not caught up when the next call's part was done. Each has a null arm, the
same run with the keeping switched off by the test, which must fail. The training
loop's arms run in subprocesses: a failing arm may kill its CUDA context, and the
launch queue's length is read once, when CUDA starts.
"""

import functools
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from tensordict import is_tensor_collection

import physicsnemo.experimental.models.isla._geometry as isla_geometry
import physicsnemo.experimental.models.isla.model as isla_model
from physicsnemo.core.function_spec import FunctionSpec
from physicsnemo.experimental.models.isla import ISLA
from physicsnemo.experimental.models.isla._facet_normals import (
    interpolated_normal_geometry,
)
from physicsnemo.experimental.models.isla._second_stream import (
    SecondStream,
    SideStream,
    run_set_aside,
    second_stream,
    set_aside,
)
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.primitives.surfaces import cube_surface
from test.experimental.models.isla._marks import requires_cuda
from test.experimental.models.isla._meshes import (
    cloud,
    live,
    outputs,
    points_mesh,
    soup,
)

CUDA = [pytest.mark.cuda, requires_cuda]


def _model(dtype=torch.float32, seed=0):
    """An interior model in training mode whose draw is live (128 tokens of each
    case's cells, from the global RNG) and whose read contributes."""
    torch.manual_seed(seed)
    m = ISLA(
        output_schema={"p": {"rank": 0}, "v": {"rank": 1}},
        global_schema={"g": {"rank": 1}},
        boundary_schemas={"wall": {}},
        interior=True,
        n_spatial_dims=3,
        hidden=32,
        n_layers=2,
        n_slices=8,
        n_boundary_tokens=128,
    )
    return live(m.to(dtype).train())


def _case(seed, dtype=torch.float32, device="cpu"):
    """Case ``seed``, as ``query_chunks``' keyword arguments: a boundary soup of
    ``300 + 40 seed`` cells and ``120 + 16 seed`` prediction points near it."""
    n, nq = 300 + 40 * seed, 120 + 16 * seed
    pts, nrm, w, drv = cloud(n, seed=seed, dtype=dtype)
    g = torch.Generator().manual_seed(seed + 1)
    q = pts[:nq] + 0.15 * torch.randn(nq, 3, generator=g, dtype=dtype)
    return {
        "boundary_meshes": {"wall": soup(pts, nrm, w).to(device)},
        "prediction_points": points_mesh(q).to(device),
        "global_data": {"g": drv.to(device)},
    }


def _tensors(x, out=None):
    """Every tensor that ``x`` holds, in a fixed order: through tuples, lists,
    mappings, tensor collections and objects' attributes (functions hold none
    that their mapping does not list beside them)."""
    out = [] if out is None else out
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif is_tensor_collection(x):
        for k in sorted(x.keys(True, True), key=str):
            _tensors(x.get(k), out)
    elif isinstance(x, Mapping):
        for k in sorted(x, key=str):
            _tensors(x[k], out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _tensors(v, out)
    elif hasattr(x, "__dict__") and not callable(x):
        _tensors(vars(x), out)
    return out


def _sha(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


### ---- the part reads no parameter (CPU) --------------------------------------------


def test_the_second_stream_s_part_reads_no_parameter():
    """Seeded noise on every parameter (and every floating-point buffer) leaves
    every tensor that ``ISLA._second_stream_part`` makes equal bit for bit, at the
    same state of the global RNG: the case's inputs with the draw, the forest's
    structure, the points' geometry. The control is the next thing the call
    computes, the boundary channels, which read the input layers and do change.
    Whoever moves another piece of the call into that part runs into this test if
    the piece reads a parameter."""
    m, case = _model(torch.float64), _case(1, torch.float64)

    def part():
        torch.manual_seed(7)
        made = m._second_stream_part(**case)
        with torch.no_grad():
            control = _tensors(m._boundary_channels(made[0].boundary))
        return made, _tensors(made), control

    (inputs, structures, geometry), before, control_before = part()
    ### The walk over the result sees each of its three pieces.
    assert geometry is not None
    for piece in (inputs.boundary["points"], structures[0]["cells"], geometry[0]):
        assert any(piece.data_ptr() == t.data_ptr() for t in before)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for t in [*m.parameters(), *m.buffers()]:
            if t.is_floating_point():
                t.add_(0.1 * torch.randn(t.shape, generator=gen, dtype=t.dtype))
    _, after, control_after = part()
    assert len(after) == len(before)
    for a, b in zip(before, after, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    assert any(
        not torch.equal(a, b)
        for a, b in zip(control_before, control_after, strict=True)
    )


### ---- the keeper against the allocator (CUDA) ---------------------------------------


def _sleep_cycles(ms: float) -> int:
    """``torch.cuda._sleep``'s argument for ``ms`` milliseconds on this device. The
    kernel runs once before it is timed: its first launch in a process loads it, which
    can take longer than the timed sleep, and the hold would be short."""
    torch.cuda._sleep(1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda._sleep(50_000_000)
    torch.cuda.synchronize()
    return int(ms * 50_000_000 / ((time.perf_counter() - t0) * 1e3))


@pytest.mark.parametrize("kept", [True, False], ids=["kept", "not_kept"])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_second_stream_keeps_what_the_caller_s_stream_still_reads(device, kept):
    """Each call's work fills a tensor on the second stream with the call's number;
    the caller's stream then sleeps, and a sum of the tensor is queued behind the
    sleep; the host drops the tensor. Kept (``SecondStream`` as it is), every sum is
    its own call's, though the memory does come back two calls later: the stream
    waits for the caller's stream before it writes there. Not kept (the test empties
    the keeper after each call), the next call takes the memory at once and fills it
    while the sum still waits, and the sums are not their own calls'."""
    n, calls = 1 << 20, 12
    second = SecondStream(torch.device(device, torch.cuda.current_device()))
    main = torch.cuda.current_stream()
    hold = _sleep_cycles(20.0)
    sums, addresses = [], []
    ready = main.record_event()
    for k in range(calls):
        made = second.run(ready, lambda: torch.full((n,), float(k), device=device))
        if not kept:
            second._kept.clear()
        addresses.append(made.data_ptr())
        ready = main.record_event()  # the next call's, before the hold
        torch.cuda._sleep(hold)
        sums.append(made.sum())
        del made
    sums = [float(s) / n for s in sums]
    if kept:
        assert sums == [float(k) for k in range(calls)]
        assert all(a == b for a, b in zip(addresses, addresses[2:]))  # reused, in order
    else:
        assert all(a == b for a, b in zip(addresses, addresses[1:]))
        assert all(s != float(k) for k, s in enumerate(sums[:-1]))


### ---- the side stream (CUDA) ---------------------------------------------------------


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "not_marked"])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_side_stream_marks_what_the_caller_reads_as_in_use(device, marked):
    """Each call's work fills a tensor on the side stream with the call's number; the
    caller joins, sleeps, and queues a sum of the tensor behind the sleep; the host
    drops the tensor. Marked (``join`` given the tensor), every sum is its own call's.
    Not marked, the next call's work takes the memory at once and fills it while the
    sum still waits, and the sums are not their own calls'."""
    n, calls = 1 << 20, 8
    dev = torch.device(device, torch.cuda.current_device())
    main = torch.cuda.current_stream()
    hold = _sleep_cycles(20.0)
    sums, addresses = [], []
    ready = main.record_event()
    for k in range(calls):
        side = SideStream(dev)
        made = side.run(ready, lambda: torch.full((n,), float(k), device=device), ())
        side.join(*([made] if marked else []))
        addresses.append(made.data_ptr())
        ready = main.record_event()  # the next call's, before the hold
        torch.cuda._sleep(hold)
        sums.append(made.sum())
        del made
    sums = [float(s) / n for s in sums]
    if marked:
        assert sums == [float(k) for k in range(calls)]
    else:
        assert all(a == b for a, b in zip(addresses, addresses[1:]))
        assert all(s != float(k) for k, s in enumerate(sums[:-1]))


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "not_marked"])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_side_stream_marks_what_its_work_reads_as_in_use(device, marked):
    """The work sleeps, then copies a tensor of the caller's; the caller drops the
    tensor at once and fills new memory of the same size. Marked (``run`` given the
    tensor), the copy is the tensor's; not marked, the caller's stream takes the
    memory and fills it before the copy runs."""
    n = 1 << 20
    dev = torch.device(device, torch.cuda.current_device())
    main = torch.cuda.Stream(dev)
    hold = _sleep_cycles(20.0)
    with torch.cuda.stream(main):
        held = {"given": torch.full((n,), 1.0, device=device)}
        side = SideStream(dev)

        def work():
            torch.cuda._sleep(hold)
            return held["given"].clone()

        made = side.run(main.record_event(), work, held["given"] if marked else ())
        address = held.pop("given").data_ptr()
        other = torch.full((n,), 2.0, device=device)
        side.join(made)
        assert (other.data_ptr() != address) == marked
        assert float(made.sum()) / n == (1.0 if marked else 2.0)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_host_waits_for_the_side_stream_only_after_the_join(device):
    """Work on the side stream that sleeps 400 ms inside a scope of Warp's: a wait for
    the caller's stream before the join, after a kernel there, returns at once, and
    one after it waits for the sleep. The caller is a stream of its own, as the
    geometry's is in prediction and training (the second stream): the legacy default
    stream also waits for Warp's guard streams, which are blocking, and so for the
    side stream's work before them. The caller's kernel has run once before, and
    writes memory it holds already: a kernel's first launch (its module loaded
    lazily) and a new allocation (``cudaMalloc``) may wait for the whole device."""
    dev = torch.device(device, torch.cuda.current_device())
    hold = _sleep_cycles(400.0)
    main = torch.cuda.Stream(dev)

    def work():
        _, stream = FunctionSpec.warp_launch_context(torch.empty(0, device=dev))
        with FunctionSpec.warp_stream_scope(stream):
            torch.cuda._sleep(hold)

    with torch.cuda.stream(main):
        held = torch.zeros(1, device=dev).add_(1.0)
        main.synchronize()
        side = SideStream(dev)
        side.run(main.record_event(), work, ())
        t0 = time.perf_counter()
        held.add_(1.0)
        main.synchronize()
        before = time.perf_counter() - t0
        side.join()
        main.synchronize()
        after = time.perf_counter() - t0
    assert before < 0.05 and after > 0.2


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_second_stream_counts_its_side_stream_s_idle_memory(device):
    """Memory that the side stream's work took and gave back is idle in the side
    stream's pool, which ``SecondStream.idle_bytes`` counts with its own."""
    dev = torch.device(device, torch.cuda.current_device())
    second = SecondStream(dev)
    ### (what earlier tests left idle in the side stream's pool released first)
    torch.cuda.empty_cache()
    before = second.idle_bytes()
    side = SideStream(dev)
    side.run(
        torch.cuda.current_stream().record_event(),
        lambda: torch.empty(64 << 20, dtype=torch.uint8, device=dev),
        (),
    )
    side.join()
    assert second.idle_bytes() - before >= 64 << 20


### ---- work set aside for a wait (CPU and CUDA) ---------------------------------------


@pytest.mark.parametrize("wait", [True, False], ids=["at_the_wait", "at_the_end"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_work_set_aside_runs_once_at_the_first_wait_or_at_the_block_s_end(device, wait):
    """``set_aside``'s work runs at the block's first ``run_set_aside``, once, and
    not again at a later one; without one it runs at the block's end. Its result is
    in the yielded list after the block, and ``run_set_aside`` outside a block does
    nothing. A block that raises before its first ``run_set_aside`` never runs the
    work."""
    dev = torch.device(device)
    calls = []

    def work():
        calls.append(len(calls))
        return torch.ones(3, device=dev)

    run_set_aside()
    with set_aside(work, (), dev) as result:
        assert calls == [] and result == []
        if wait:
            run_set_aside()
            assert calls == [0]
            run_set_aside()
    run_set_aside()
    assert calls == [0] and len(result) == 1
    assert torch.equal(result[0], torch.ones(3, device=dev))
    ### A block that raises before its wait issues nothing, then or later.
    with pytest.raises(ValueError, match="before the wait"):
        with set_aside(work, (), dev) as result:
            raise ValueError("before the wait")
    run_set_aside()
    assert calls == [0] and result == []


@pytest.mark.parametrize("pieces", [1, 2])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_the_forest_is_made_at_the_geometry_s_first_wait_for_its_searches(
    device, pieces, monkeypatch
):
    """In the second stream's part the forest's structures are made inside the
    points' geometry: just before the host first waits for the seed search, on a
    surface of two pieces (the smooth direction's pairs); inside the ball search, on
    one piece, whose seed the host first waits for there."""
    cube = cube_surface.load(size=1.0, device=device)
    shift = torch.tensor([1.5, 0.0, 0.0], device=device)
    points = torch.cat([cube.points + k * shift for k in range(pieces)])
    cells = torch.cat([cube.cells + k * cube.points.shape[0] for k in range(pieces)])
    g = torch.Generator().manual_seed(0)
    q = torch.rand(300, 3, generator=g) * torch.tensor([1.5 * pieces + 1.0, 2.0, 2.0])
    case = {
        "boundary_meshes": {"wall": Mesh(points=points, cells=cells)},
        "prediction_points": points_mesh((q - 1.0).to(device)),
        "global_data": {"g": torch.tensor([1.0, 0.0, 0.0], device=device)},
    }
    events = []

    def logged(name, fn):
        def wrapped(*a, **k):
            events.append(f"{name} in")
            try:
                return fn(*a, **k)
            finally:
                events.append(f"{name} out")

        return wrapped

    for name in ("_nearest_cells", "_nearest_piece_cells", "_ball_candidates"):
        monkeypatch.setattr(
            isla_geometry, name, logged(name, getattr(isla_geometry, name))
        )
    monkeypatch.setattr(
        isla_model,
        "tree_read_structures",
        logged("forest", isla_model.tree_read_structures),
    )
    m = _model().to(device)
    if device == "cuda":
        second_stream(m.head.weight.device).run(
            torch.cuda.current_stream().record_event(),
            lambda: m._second_stream_part(**case),
        )
    else:
        m._second_stream_part(**case)
    forest = events.index("forest in")
    if pieces == 1:
        assert events[forest - 3 : forest] == [
            "_nearest_cells in",
            "_nearest_cells out",
            "_ball_candidates in",
        ]
    else:
        assert events[forest - 2 : forest] == [
            "_nearest_piece_cells in",
            "_nearest_piece_cells out",
        ]
        assert events[forest + 2] == "_ball_candidates in"
    assert events.count("forest in") == 1


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_work_set_aside_waits_for_its_own_kernels_alone(device):
    """The current stream fills a tensor behind a 100 ms sleep, then, inside the
    block, sleeps 400 ms (the search the host is to wait for). The work set aside
    reads the tensor to the host: it reads it filled, and its wait ends with the
    100 ms, not the 400. The work then sleeps 800 ms on its own stream, and after
    the block the current stream waits for that too. The caller is a stream of its
    own, as the second stream is."""
    dev = torch.device(device, torch.cuda.current_device())
    main = torch.cuda.Stream(dev)
    pre, long, work_s = (_sleep_cycles(ms) for ms in (100.0, 400.0, 800.0))
    timing = {}
    with torch.cuda.stream(main):
        given = torch.zeros(1 << 20, device=dev)
        main.synchronize()

        def work():
            t0 = time.perf_counter()
            value = float(given.sum())
            timing["wait"] = time.perf_counter() - t0
            torch.cuda._sleep(work_s)
            return value

        torch.cuda._sleep(pre)
        given.fill_(2.0)
        with set_aside(work, given, dev) as result:
            torch.cuda._sleep(long)
            run_set_aside()
        t0 = time.perf_counter()
        main.synchronize()
        after = time.perf_counter() - t0
    assert result == [float(2 << 20)]
    assert timing["wait"] < 0.3 and after > 0.5


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_second_stream_counts_the_idle_memory_of_work_set_aside(device):
    """Memory that work set aside took and gave back is idle in its stream's pool,
    which ``SecondStream.idle_bytes`` counts with its own."""
    dev = torch.device(device, torch.cuda.current_device())
    second = SecondStream(dev)
    torch.cuda.empty_cache()
    before = second.idle_bytes()

    def work():
        torch.empty(64 << 20, dtype=torch.uint8, device=dev)

    with set_aside(work, (), dev):
        pass
    assert second.idle_bytes() - before >= 64 << 20


@pytest.mark.parametrize("repeated", [False, True], ids=["distinct", "repeated"])
@pytest.mark.parametrize("pieces", [1, 2])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_winding_number_on_the_side_stream_is_bitwise_the_current_stream_s(
    device, pieces, repeated, monkeypatch
):
    """The geometry with the winding number's traversal on the side stream equals it
    on the caller's stream (``SideStream`` replaced by one that runs the work there),
    in every bit, on a surface of one cube and of two (the smooth direction's pairs),
    with a cell stored twice or not (the winding number's own tree, or the search's);
    its signed distance is negative inside each cube."""
    cube = cube_surface.load(size=1.0, device=device)
    shift = torch.tensor([1.5, 0.0, 0.0], device=device, dtype=torch.float64)
    points = torch.cat([cube.points.double() + k * shift for k in range(pieces)])
    cells = torch.cat([cube.cells + k * cube.points.shape[0] for k in range(pieces)])
    if repeated:
        cells = torch.cat([cells, cells[:1]])
    g = torch.Generator(device=device).manual_seed(0)
    box = torch.tensor(
        [1.5 * pieces + 1.0, 2.0, 2.0], device=device, dtype=torch.float64
    )
    q = torch.rand(4000, 3, generator=g, device=device, dtype=torch.float64) * box - 1.0
    got = interpolated_normal_geometry(q, points, cells, kernel="fast")

    class Inline:
        def __init__(self, device):
            pass

        def run(self, ready, work, reads):
            return work()

        def join(self, *made):
            pass

    monkeypatch.setattr(isla_geometry, "SideStream", Inline)
    want = interpolated_normal_geometry(q, points, cells, kernel="fast")
    for a, b in zip(got, want):
        assert torch.equal(a.view(torch.int64), b.view(torch.int64))
    for k in range(pieces):
        inside = ((q - k * shift).abs() < 0.4).all(-1)
        assert inside.any() and (got[0][inside] < 0).all()


@pytest.mark.parametrize("inputs", ["before_ready", "after_ready"])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_winding_number_reads_only_what_is_made_before_its_ready_event(
    device, inputs, monkeypatch
):
    """The caller's stream sleeps 100 ms after every event it records, so that what
    it makes after the side stream's ``ready`` is still unwritten when the side
    stream starts; the memory the allocator hands out is filled with NaN first. The
    geometry is then its bits without the sleeps: everything the winding number
    reads of the search was made before ``ready``, and what it makes itself (the far
    field's moments and node radii) is made on the side stream. The null arm hands
    the work copies of its floating-point inputs (the queries, the cells' parities,
    areas and volume sign; copies of the index arrays could send the traversal out
    of bounds) made on the caller's stream at the fork, after ``ready``, and the
    geometry changes. The queries are many, so that their copy takes memory of the
    NaN-filled block."""
    cube = cube_surface.load(size=1.0, device=device)
    shift = torch.tensor([1.5, 0.0, 0.0], device=device, dtype=torch.float64)
    points = torch.cat([cube.points.double() + k * shift for k in range(2)])
    cells = torch.cat([cube.cells + k * cube.points.shape[0] for k in range(2)])
    g = torch.Generator(device=device).manual_seed(0)
    box = torch.tensor([4.0, 2.0, 2.0], device=device, dtype=torch.float64)
    q = (
        torch.rand(200000, 3, generator=g, device=device, dtype=torch.float64) * box
        - 1.0
    )
    caller = torch.cuda.Stream(device)
    with torch.cuda.stream(caller):
        want = interpolated_normal_geometry(q, points, cells, kernel="fast")
    torch.cuda.synchronize()
    hold = _sleep_cycles(100.0)
    record = torch.cuda.Stream.record_event

    def record_then_sleep(stream, event=None):
        event = record(stream, event)
        if stream == caller:
            with torch.cuda.stream(stream):
                torch.cuda._sleep(hold)
        return event

    monkeypatch.setattr(torch.cuda.Stream, "record_event", record_then_sleep)
    if inputs == "after_ready":

        def copied(x):
            if isinstance(x, torch.Tensor):
                return x.clone() if x.is_floating_point() else x
            return type(x)(copied(v) for v in x) if isinstance(x, (tuple, list)) else x

        class Late(SideStream):
            def run(self, ready, work, reads):
                late = functools.partial(work.func, *copied(work.args))
                return super().run(ready, late, late.args)

        monkeypatch.setattr(isla_geometry, "SideStream", Late)
    with torch.cuda.stream(caller):
        ### (what the allocator hands out next holds NaN, not an earlier call's values)
        torch.full((1 << 26,), torch.nan, dtype=torch.float64, device=device)
        got = interpolated_normal_geometry(q, points, cells, kernel="fast")
    torch.cuda.synchronize()
    same = all(
        torch.equal(a.view(torch.int64), b.view(torch.int64)) for a, b in zip(got, want)
    )
    assert same == (inputs == "before_ready")


### ---- a result of a call with ready, in time and late (CUDA) -------------------------


def _step(m, case, ready=None):
    """One step's outputs and parameter gradients, from the global RNG's state."""
    m.zero_grad(set_to_none=True)
    chunks = m.query_chunks(**case, ready=ready)
    parts = []
    for a in range(0, chunks.n_points, 50):
        out = outputs(chunks(a, min(a + 50, chunks.n_points)))
        sum(v.square().sum() for v in out.values()).backward()
        parts += [v.detach() for v in out.values()]
    chunks.backward()
    return parts + [p.grad.clone() for p in m.parameters()]


@pytest.mark.parametrize("geometry_at_once", [True, False])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_query_chunks_with_ready_equal_query_chunks_without(
    device, geometry_at_once, monkeypatch
):
    """With ``ready``, every chunk's outputs and every parameter's gradient equal
    those of the call without it bit for bit, from the same state of the global
    RNG (the draw is made at the call either way); also where the points are more
    than the second stream measures at once, so that each chunk measures its own."""
    if not geometry_at_once:
        monkeypatch.setattr(isla_model, "_SECOND_STREAM_GEOMETRY_POINTS", 0)
    m, case = _model().to(device), _case(1, device=device)
    torch.manual_seed(3)
    without = _step(m, case)
    torch.manual_seed(3)
    with_ready = _step(m, case, torch.cuda.current_stream().record_event())
    assert float(without[-1].abs().max()) > 0
    for a, b in zip(without, with_ready, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_query_chunks_with_ready_equal_query_chunks_without_at_the_band_edge(device):
    """With ``ready`` the second stream measures every point's geometry at once;
    without it each chunk measures its own. On points at the smooth direction's band
    edge between two plates, the outputs and gradients are equal bit for bit: a
    point's geometry depends on that point and the boundary alone."""
    from test.experimental.models.isla.test_isla_smooth_direction import (
        _plates_at_the_band_s_edge,
    )

    mesh, q = _plates_at_the_band_s_edge()
    case = {
        "boundary_meshes": {
            "wall": Mesh(points=mesh.points.float(), cells=mesh.cells).to(device)
        },
        "prediction_points": points_mesh(q.float()).to(device),
        "global_data": {"g": torch.tensor([1.0, 0.0, 0.0], device=device)},
    }
    m = _model().to(device)
    torch.manual_seed(3)
    without = _step(m, case)
    torch.manual_seed(3)
    with_ready = _step(m, case, torch.cuda.current_stream().record_event())
    for a, b in zip(without, with_ready, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_second_stream_counts_the_memory_it_holds_idle(device):
    """Memory that the second stream's work took and gave back is idle in its
    pool; what the work returned is not, until the keeper lets go of it; and what
    the caller's stream takes and gives back is not the second stream's."""
    second = SecondStream(torch.device(device, torch.cuda.current_device()))
    mib = 1 << 20
    before = (
        second.idle_bytes()
    )  # what earlier calls left idle in this and the side stream's pools

    def work():
        temporary = torch.empty(64 * mib, dtype=torch.uint8, device=device)
        made = torch.empty(8 * mib, dtype=torch.uint8, device=device)
        del temporary
        return made

    made = second.run(torch.cuda.current_stream().record_event(), work)
    idle = second.idle_bytes()
    assert idle - before >= 64 * mib
    ### On the caller's stream: its own pool.
    del made
    torch.empty(128 * mib, dtype=torch.uint8, device=device)
    assert second.idle_bytes() == idle
    ### The keeper lets go of the 8 MiB two calls later: idle then.
    for _ in range(2):
        second.run(torch.cuda.current_stream().record_event(), lambda: None)
    assert second.idle_bytes() == idle + 8 * mib


def _private_pools_idle() -> int:
    """What the current device's private pools (CUDA graphs') hold and do not use."""
    return sum(
        s["total_size"] - s["allocated_size"]
        for s in torch.cuda.memory_snapshot()
        if s["device"] == torch.cuda.current_device()
        and tuple(s["segment_pool_id"]) != (0, 0)
    )


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_a_result_with_ready_leaves_the_second_stream_s_idle_memory_out_of_its_free_memory(
    device,
):
    """``QueryChunks._free_bytes`` of a call with ``ready``, the memory its chunks are
    planned against, leaves out its device's second stream's idle memory and what the
    device's private pools hold idle (CUDA graphs that earlier tests on the device
    may have left)."""
    m, case = _model().to(device), _case(1, device=device)
    chunks = m.query_chunks(**case, ready=torch.cuda.current_stream().record_event())
    dev = m.head.weight.device
    idle = second_stream(dev).idle_bytes()
    free, total = torch.cuda.mem_get_info(dev)
    reserved = torch.cuda.memory_reserved(dev)
    fraction = torch.cuda.get_per_process_memory_fraction(dev)
    room = max(min(free, int(fraction * total) - reserved), 0)
    unallocated = reserved - torch.cuda.memory_allocated(dev)
    assert idle > 0
    assert chunks._free_bytes() == room + unallocated - idle - _private_pools_idle()


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_a_call_whose_work_raises_keeps_what_the_work_stored(device):
    """What the work stores in the caller's objects before it raises is the second
    stream's memory all the same: the keeper holds it, and the call counts."""
    second = SecondStream(torch.device(device, torch.cuda.current_device()))
    stored = []

    def work():
        stored.append(torch.zeros(8, device=device))
        raise ValueError("after storing")

    with pytest.raises(ValueError, match="after storing"):
        second.run(torch.cuda.current_stream().record_event(), work, stored)
    assert second.calls == 1
    assert [t.data_ptr() for t in _tensors(list(second._kept))] == [
        stored[0].data_ptr()
    ]


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_keeper_holds_what_the_part_stores_in_the_caller_s_inputs(device):
    """A mesh caches its cells' centroids and normals (and their measures, where
    none are given) where they are first computed, which with ``ready`` is on the
    second stream: that memory belongs to the caller's mesh, not to what the part
    returns. So every tensor that the inputs hold after the call and did not hold
    before it (whatever field holds it) is among what the keeper keeps for the
    call."""
    m, case = _model().to(device), _case(1, device=device)
    before = {t.data_ptr() for t in _tensors(case)}
    m.query_chunks(**case, ready=torch.cuda.current_stream().record_event())
    stored = [t for t in _tensors(case) if t.data_ptr() not in before]
    kept = {
        t.data_ptr() for t in _tensors(second_stream(m.head.weight.device)._kept[-1])
    }
    assert stored and all(t.data_ptr() in kept for t in stored)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_query_chunks_with_ready_validates_its_inputs_as_without(device):
    """An argument that validation refuses raises the same error with ``ready``."""
    m, case = _model().to(device), _case(1, device=device)
    case["prediction_points"] = None
    with pytest.raises(ValueError) as plain:
        m.query_chunks(**case)
    with pytest.raises(ValueError) as with_ready:
        m.query_chunks(**case, ready=torch.cuda.current_stream().record_event())
    assert str(with_ready.value) == str(plain.value)


@pytest.mark.parametrize("which", ["boundary", "points", "global"])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_query_chunks_with_ready_refuses_inputs_that_require_a_gradient(device, which):
    """With ``ready``, an input that requires a gradient raises: its part of the
    graph would run its backward on the second stream, where nothing keeps what it
    makes. Without ``ready`` the same call works."""
    m, case = _model().to(device), _case(1, device=device)
    mesh = case["boundary_meshes"]["wall"]
    if which == "boundary":
        points = mesh.points.clone().requires_grad_()
        mesh = type(mesh)(points=points, cells=mesh.cells, cell_data=mesh.cell_data)
        case["boundary_meshes"] = {"wall": mesh}
    elif which == "points":
        case["prediction_points"] = case["prediction_points"].points.requires_grad_()
    else:
        case["global_data"] = {"g": case["global_data"]["g"].requires_grad_()}
    with pytest.raises(ValueError, match="require no gradient"):
        m.query_chunks(**case, ready=torch.cuda.current_stream().record_event())
    assert m.query_chunks(**case).n_points == 136


def test_query_chunks_with_ready_refuses_a_model_off_cuda():
    """``ready`` runs a part of the call on a CUDA stream: a model off CUDA raises
    ISLA's error, before any event is read."""
    m, case = _model(), _case(1)
    with pytest.raises(ValueError, match="needs a model on CUDA"):
        m.query_chunks(**case, ready=object())


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_query_chunks_with_ready_refuses_an_event_never_recorded(device):
    """An event never recorded completes at once, so the second stream would read
    the inputs unfinished: it raises. A generic ``torch.Event``, which does not say
    whether it was recorded, is taken as given."""
    m, case = _model().to(device), _case(1, device=device)
    with pytest.raises(ValueError, match="never recorded"):
        m.query_chunks(**case, ready=torch.cuda.Event())
    ready = torch.Event(device=device)
    ready.record()
    m.query_chunks(**case, ready=ready)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_query_chunks_with_ready_takes_what_the_case_does_not_read_as_it_is(device):
    """With ``ready``, the check for inputs that require a gradient reads only what
    the case reads: a field no condition declares may require one, and a global may
    be a plain number, as without ``ready``; the outputs are those without it."""
    m, case = _model().to(device).eval(), _case(1, device=device)
    mesh = case["boundary_meshes"]["wall"]
    extra = torch.ones(mesh.n_cells, device=device, requires_grad=True)
    mesh.cell_data["undeclared"] = extra
    case["global_data"]["unused"] = 2.0
    with torch.no_grad():
        want = outputs(m.query_chunks(**case)(0, 136))
        ready = torch.cuda.current_stream().record_event()
        got = outputs(m.query_chunks(**case, ready=ready)(0, 136))
    assert all(torch.equal(got[k], want[k]) for k in want)


def test_a_result_used_after_a_later_graphed_boundary_side_raises(monkeypatch):
    """Where a result's blocks replayed CUDA graphs, a later boundary side of its model
    replays them over the state its chunks read: a chunk of the earlier result then
    raises, and the later one runs. (The graphs stand in for the eager blocks here.)"""
    m, case = _model(), _case(1)
    m._block_graphs = list(m.blocks)
    monkeypatch.setattr(
        type(m), "_block_callables", lambda self, graphs=False: self._block_graphs
    )
    first = m.query_chunks(**case)
    second = m.query_chunks(**case)
    with pytest.raises(RuntimeError, match="CUDA graphs"):
        first(0, 10)
    assert second(0, 10).n_points == 10


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_a_result_used_after_a_later_call_with_ready_raises(device):
    """The second stream keeps what it made for a call until the next call with
    ``ready`` on its device: a chunk, the pair counts or the boundary side's
    backward of the earlier result then raise, and say what to do. The later
    result works, and so does a result of a call without ``ready``, at any time."""
    m = _model().to(device)
    main = torch.cuda.current_stream()
    plain = m.query_chunks(**_case(0, device=device))
    first = m.query_chunks(**_case(1, device=device), ready=main.record_event())
    assert first(0, 10).n_points == 10
    second = m.query_chunks(**_case(2, device=device), ready=main.record_event())
    for late in (lambda: first(0, 10), lambda: first.pair_counts, first.backward):
        with pytest.raises(RuntimeError, match="before the next query_chunks"):
            late()
    for chunks in (second, plain):
        out = outputs(chunks(0, chunks.n_points))
        sum(v.square().sum() for v in out.values()).backward()
        chunks.backward()
        assert int(chunks.pair_counts.sum()) > 0


### ---- the training loop under a hold (CUDA, subprocesses) ----------------------------

#: Steps of the loop, the first of them without a hold (kernels load and compile
#: there, which waits for every stream), and the hold's length.
_STEPS, _WARM, _HOLD_MS = 16, 4, 250.0


def _loop(arm: str) -> dict:
    """``_STEPS`` SGD steps over three cases in turn, on CUDA. ``arm``: ``"plain"``
    (no ``ready``), ``"ready"``, or ``"not_kept"`` (``ready``, with the keeper
    emptied after each call: the null arm).

    Each step records the next step's ``ready`` where its inputs are complete, then
    (from step ``_WARM``) holds the caller's stream with a sleep before the boundary
    side's backward, so that this backward, the update and the copy of the
    parameters queue behind the hold while the host goes on to the next step.
    Nothing is read to the host until the loop ends. Returns each step's sha256 of
    the parameters and, for each held step, whether the caller's stream had not yet
    passed the hold when the next call's second-stream part was done (the window).
    """
    device = torch.device("cuda", torch.cuda.current_device())
    m = _model().to(device)
    cases = [_case(seed, device=device) for seed in range(3)]
    ### (a rate at which the loop descends: at 1e-3 the summed squares grow tenfold a
    ### step and, depending on the model's numbers, the parameters can overflow)
    optimizer = torch.optim.SGD(m.parameters(), lr=1e-5)
    main = torch.cuda.current_stream(device)
    hold = _sleep_cycles(_HOLD_MS)
    after_hold, window, copies = None, [], []
    run = SecondStream.run

    def watched(self, ready, work, stored=None):
        made = run(
            self, ready, work, stored
        )  # the host has waited for this stream alone
        if after_hold is not None:
            window.append(not after_hold.query())
        if arm == "not_kept":
            self._kept.clear()
        return made

    SecondStream.run = watched
    torch.manual_seed(5)
    ready = main.record_event()
    for k in range(_STEPS):
        chunks = m.query_chunks(**cases[k % 3], ready=None if arm == "plain" else ready)
        out = outputs(chunks(0, chunks.n_points))
        optimizer.zero_grad(set_to_none=True)
        sum(v.square().sum() for v in out.values()).backward()
        ready = main.record_event()
        if k >= _WARM:
            torch.cuda._sleep(hold)
            after_hold = main.record_event()
        chunks.backward()
        optimizer.step()
        copies.append([p.detach().clone() for p in m.parameters()])
        del chunks, out
    torch.cuda.synchronize()
    return {"hashes": [_sha(c) for c in copies], "window": window}


def _arm(arm: str) -> subprocess.CompletedProcess:
    """``_loop(arm)`` in a fresh process, with a launch queue long enough that the
    host is not stopped by the work queued behind a hold."""
    root = str(Path(__file__).resolve().parents[4])
    env = dict(os.environ, CUDA_SCALE_LAUNCH_QUEUES="4x")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    return subprocess.run(  # noqa: S603 - this file, with a fixed argument
        [sys.executable, __file__, arm],
        env=env,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=900,
    )


def _result(done: subprocess.CompletedProcess) -> dict:
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.slow  # training loops in subprocesses
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_a_training_loop_with_ready_equals_one_without_under_a_hold(device):
    """The loop with ``ready`` gives the parameters of the loop without it bit for
    bit after every step, with the caller's stream held back in each step so that
    the next call's second-stream part ends first: the window is open at three
    quarters of the held steps at least (a kernel's first load waits for every
    stream, and closes it). The null arm, the same loop with the keeper emptied
    after each call, dies of a device-side error or gives other parameters: the
    second stream writes the memory that the held backward still reads."""
    plain, with_ready = _result(_arm("plain")), _result(_arm("ready"))
    assert len(plain["hashes"]) == _STEPS and len(set(plain["hashes"])) == _STEPS
    assert with_ready["hashes"] == plain["hashes"]
    held = _STEPS - _WARM - 1
    assert len(with_ready["window"]) >= held
    assert sum(with_ready["window"][-held:]) >= 0.75 * held, with_ready["window"]
    null = _arm("not_kept")
    if null.returncode == 0:
        null = json.loads(null.stdout.splitlines()[-1])
        assert null["hashes"] != plain["hashes"]
        assert sum(null["window"][-held:]) >= 0.75 * held, null["window"]
    else:
        assert "CUDA error" in null.stderr or "illegal memory access" in null.stderr


if __name__ == "__main__":
    print(json.dumps(_loop(sys.argv[1])))
