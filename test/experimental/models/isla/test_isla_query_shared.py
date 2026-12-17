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

"""A chunk's part that reads no parameter (``QueryChunks._shared``, an internal
hand-over between ensemble members: the points' geometry and pair lists), and what uses it.

- Each chunk computes it itself, or takes it given: the outputs are the same in every
  bit, and on CUDA without a graph it runs on the second stream
  (``SecondStream.hand_over``) beside the chunks before, again in every bit.
- Models of one configuration that differ in their weights (an ensemble's members)
  share one case's: ``QueryChunks.for_model`` makes each member's chunks from one's
  case inputs and forest structures, and each member's output is its own
  ``query_chunks`` output bit for bit. Models that differ in more are refused.
- Handed-over tensors are safe while the caller's stream is behind (CUDA, with a
  null arm).
"""

import time

import pytest
import torch

import physicsnemo.experimental.models.isla._second_stream as isla_second_stream
from physicsnemo.experimental.models.isla import ISLA
from physicsnemo.experimental.models.isla._second_stream import SecondStream
from physicsnemo.mesh import Mesh
from test.experimental.models.isla._marks import DEVICES, requires_cuda
from test.experimental.models.isla._meshes import cloud, live, outputs, soup

CUDA = [pytest.mark.cuda, requires_cuda]

#: Two conditions (the inlet's velocity gives the read rank-1 inputs), a global
#: direction, and priors with the residual and the per-case affine.
KW = dict(
    output_schema={
        "p": {"rank": 0, "units": {"U": 2}},
        "v": {"rank": 1, "units": {"U": 1}},
    },
    boundary_schemas={
        "inlet": {"u": {"rank": 1, "units": {"U": 1}, "defines": "U"}},
        "wall": {},
    },
    global_schema={"g": {"rank": 1}},
    prior_schema={
        "prior.velocity": {"rank": 1, "units": {"U": 1}},
        "prior.pressure": {"rank": 0, "units": {"U": 2}},
    },
    prior_residual={"v": "prior.velocity", "p": "prior.pressure"},
    prior_affine=["p", "v"],
    hidden=32,
    n_layers=2,
    n_slices=8,
    interior=True,
    n_boundary_tokens=96,
)


def _member(seed: int, **kw) -> ISLA:
    """A model in eval mode whose every parameter is its own seeded draw."""
    m = live(ISLA(**{**KW, **kw}).eval())
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    return m


def _priors(n: int, g: torch.Generator) -> dict:
    return {
        ("prior", "velocity"): torch.randn(n, 3, generator=g),
        ("prior", "pressure"): torch.randn(n, generator=g),
    }


def _case(device="cpu", nq=150, seed=7) -> dict:
    """``query_chunks``' arguments: an inlet of 80 cells and a wall of 60 (more than the
    draw's 96 tokens), and ``nq`` prediction points with their priors."""
    g = torch.Generator().manual_seed(seed)
    meshes = {}
    for k, (name, n) in enumerate((("inlet", 80), ("wall", 60))):
        pts, nrm, w, drv = cloud(n, seed=k, dtype=torch.float32)
        data = _priors(n, g)
        if name == "inlet":
            data["u"] = torch.randn(n, 3, generator=g) + 2.0
        pts[:, 0] += 4.0 * k
        meshes[name] = soup(pts, nrm, w, cell_data=data).to(device)
    q = Mesh(points=torch.randn(nq, 3, generator=g) * 3, point_data=_priors(nq, g))
    return {
        "boundary_meshes": meshes,
        "prediction_points": q.to(device),
        "global_data": {"g": drv.to(device)},
    }


def _spans(n: int, step: int) -> list[tuple[int, int]]:
    return [(a, min(a + step, n)) for a in range(0, n, step)]


def _equal(a: Mesh, b: Mesh) -> None:
    assert torch.equal(a.points, b.points)
    want = outputs(b)
    got = outputs(a)
    assert got.keys() == want.keys()
    for name, t in got.items():
        assert torch.equal(t, want[name]), name


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("step", [150, 40], ids=["one_chunk", "four_chunks"])
def test_a_chunk_given_its_shared_part_equals_the_chunk_alone(
    step, device, monkeypatch
):
    """``chunks(a, b, _shared=chunks._shared(a, b))`` equals ``chunks(a, b)`` bit for bit, chunk
    by chunk, with conditions, vectors and priors (on CUDA the shared part runs on
    the second stream), and so do the chunks with the shared part on the caller's
    stream (the test runs the second stream's work in place)."""
    m = _member(1).to(device)
    kw = _case(device)

    def run():
        chunks = m.query_chunks(**kw)
        alone = [chunks(a, b) for a, b in _spans(chunks.n_points, step)]
        return alone, [
            chunks(a, b, _shared=chunks._shared(a, b))
            for a, b in _spans(chunks.n_points, step)
        ]

    with torch.no_grad():
        alone, given = run()
        monkeypatch.setattr(SecondStream, "hand_over", lambda self, ready, work: work())
        in_place, _ = run()
    for x, y, z in zip(alone, given, in_place, strict=True):
        _equal(x, y)
        _equal(x, z)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("step", [150, 40], ids=["one_chunk", "four_chunks"])
def test_each_member_over_one_shared_part_is_its_own_query_chunks_bitwise(step, device):
    """Three members with different weights, made by ``for_model`` from the first
    one's chunks: each member's output of every chunk, given the first one's
    ``_shared`` of that chunk, equals its own ``query_chunks`` output of that chunk bit
    for bit; and the first one's ``_shared`` equals each member's own (it reads no
    parameter)."""
    models = [_member(s).to(device) for s in (1, 2, 3)]
    kw = _case(device)
    with torch.no_grad():
        lead = models[0].query_chunks(**kw)
        members = [lead] + [lead.for_model(m) for m in models[1:]]
        own = [m.query_chunks(**kw) for m in models]
        for a, b in _spans(lead.n_points, step):
            shared = lead._shared(a, b)
            got = [chunks(a, b, _shared=shared) for chunks in members]
            want = [chunks(a, b) for chunks in own]
            assert not torch.equal(outputs(want[0])["p"], outputs(want[1])["p"])
            for g, w in zip(got, want, strict=True):
                _equal(g, w)
            for chunks in own:
                theirs = chunks._shared(a, b)
                for x, y in zip(shared.geometry, theirs.geometry, strict=True):
                    assert torch.equal(x, y)
                for x, y in zip(shared.lists, theirs.lists, strict=True):
                    assert (
                        torch.equal(x[0], y[0])
                        and torch.equal(x[1], y[1])
                        and x[2] == y[2]
                    )


def test_a_shared_part_of_another_range_case_or_grad_mode_is_refused():
    """A chunk refuses ``_shared`` of another range, of another case's chunks (another
    ``query_chunks`` call, even of the same inputs), and one made in the other grad
    mode (without a graph, the geometry would carry no gradient into the points)."""
    m = _member(1)
    kw = _case()
    with torch.no_grad():
        chunks, other = m.query_chunks(**kw), m.query_chunks(**kw)
        with pytest.raises(ValueError, match="of this case"):
            chunks(0, 40, _shared=chunks._shared(40, 80))
        with pytest.raises(ValueError, match="of another case"):
            chunks(0, 40, _shared=other._shared(0, 40))
        shared = chunks._shared(0, 40)
    with pytest.raises(ValueError, match="grad off"):
        chunks(0, 40, _shared=shared)


def test_a_chunk_with_a_graph_given_its_shared_part_equals_the_chunk_alone(request):
    """In training (train mode, with a graph), ``chunks(a, b, _shared=chunks._shared(a, b))``
    gives the outputs and every parameter's gradient of ``chunks(a, b)`` bit for bit,
    from the same state of the global RNG (the draw). On one CPU thread: with more,
    the backward's CPU reductions differ run to run whatever the path."""
    m = _member(1).train()
    kw = _case()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    request.addfinalizer(lambda: torch.set_num_threads(threads))

    def step(given: bool) -> list[torch.Tensor]:
        m.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        chunks = m.query_chunks(**kw)
        outs = []
        for a, b in _spans(chunks.n_points, 40):
            out = outputs(chunks(a, b, _shared=chunks._shared(a, b) if given else None))
            sum(v.square().sum() for v in out.values()).backward()
            outs += [v.detach() for v in out.values()]
        chunks.backward()
        return outs + [p.grad.clone() for p in m.parameters() if p.grad is not None]

    alone, given = step(False), step(True)
    assert len(alone) == len(given) and float(alone[-1].abs().max()) > 0
    for x, y in zip(alone, given, strict=True):
        assert torch.equal(x, y)


def test_models_that_differ_beyond_their_weights_are_refused():
    """``for_model`` refuses a model of another width, one in training mode (or a
    first model in training mode), one with another knob that its chunks read set
    after construction, and one with another execution choice; it takes one with
    another ``query_chunk_pairs``, which only ``forward`` reads."""
    kw = _case()
    with torch.no_grad():
        chunks = _member(1).query_chunks(**kw)
        for other, match in (
            (_member(2, hidden=16), "constructor arguments"),
            (_member(2).train(), "eval mode"),
        ):
            with pytest.raises(ValueError, match=match):
                chunks.for_model(other)
        other = _member(2)
        other.tree_read_theta = 0.5 * other.tree_read_theta
        with pytest.raises(ValueError, match="knobs"):
            chunks.for_model(other)
        ### (query_chunk_pairs is forward's alone: no QueryChunks reads it)
        other = _member(2)
        other.query_chunk_pairs = "auto"
        assert chunks.for_model(other).n_points == chunks.n_points
        other = _member(2)
        other.reference_kernels = True
        with pytest.raises(ValueError, match="execution choices"):
            chunks.for_model(other)
        with pytest.raises(ValueError, match="parameter dtype or device"):
            chunks.for_model(_member(2).double())
        training = _member(1).train()
        with pytest.raises(ValueError, match="eval mode"):
            training.query_chunks(**kw).for_model(_member(2))


### ---- on CUDA: the second stream ------------------------------------------------------


def _sleep_cycles(ms: float) -> int:
    """``torch.cuda._sleep``'s argument for ``ms`` milliseconds on this device."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda._sleep(50_000_000)
    torch.cuda.synchronize()
    return int(ms * 50_000_000 / ((time.perf_counter() - t0) * 1e3))


@pytest.mark.parametrize("recorded", [True, False], ids=["handed_over", "not_recorded"])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_handed_over_tensors_are_safe_while_the_caller_s_stream_is_behind(
    device, recorded, monkeypatch
):
    """Each call's work fills a tensor on the second stream with the call's number;
    the caller's stream then sleeps, a sum of the tensor is queued behind the sleep,
    and the host drops the tensor. Handed over, every sum is its own call's, and the
    memory comes back only once the caller's stream has passed the sum. Not recorded
    on the caller's stream (the test's null arm), the next call takes the memory at
    once and fills it while the sum still waits, and the sums are not their own
    calls'."""
    if not recorded:
        monkeypatch.setattr(isla_second_stream, "_tensors", lambda made: ())
    n, calls = 1 << 20, 8
    second = SecondStream(torch.device(device, torch.cuda.current_device()))
    main = torch.cuda.current_stream()
    hold = _sleep_cycles(20.0)
    ready = main.record_event()
    sums, addresses = [], []
    for k in range(calls):
        made = second.hand_over(
            ready, lambda: (torch.full((n,), float(k), device=device),)
        )[0]
        addresses.append(made.data_ptr())
        torch.cuda._sleep(hold)
        sums.append(made.sum())
        del made
    assert second.calls == 0 and not second._kept
    sums = [float(s) / n for s in sums]
    if recorded:
        assert sums == [float(k) for k in range(calls)]
    else:
        assert all(a == b for a, b in zip(addresses, addresses[1:]))
        assert all(s != float(k) for k, s in enumerate(sums[:-1]))


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_the_shared_part_runs_beside_the_chunks_before_without_a_graph(
    device, monkeypatch
):
    """In prediction (eval mode, no graph), every chunk's shared part runs on the
    second stream; with the caller's stream held back by a sleep after each chunk, the
    next chunk's shared part is done while the caller's stream is still in the hold,
    and the outputs equal those made with no hold bit for bit. With a graph, or in
    training mode, it runs on the caller's stream."""
    m = _member(1).to(device)
    kw = _case(device, nq=400)
    hand_over, window, after_hold = SecondStream.hand_over, [], [None]
    ### Not called with a graph, nor in training mode (the two-pass step's first pass).
    monkeypatch.setattr(SecondStream, "hand_over", None)
    with torch.enable_grad():
        chunks = m.query_chunks(**kw)
        for a, b in _spans(chunks.n_points, 100):
            chunks(a, b)
    m.train()
    with torch.no_grad():
        chunks = m.query_chunks(**kw)
        for a, b in _spans(chunks.n_points, 100):
            chunks(a, b)
    m.eval()
    monkeypatch.setattr(SecondStream, "hand_over", hand_over)
    with torch.no_grad():
        chunks = m.query_chunks(**kw)
        want = [outputs(chunks(a, b)) for a, b in _spans(chunks.n_points, 100)]
    hold = _sleep_cycles(100.0)

    def watched(self, ready, work):
        made = hand_over(self, ready, work)
        window.append(after_hold[0] is not None and not after_hold[0].query())
        return made

    monkeypatch.setattr(SecondStream, "hand_over", watched)
    main = torch.cuda.current_stream()
    with torch.no_grad():
        chunks = m.query_chunks(**kw)
        got = []
        for a, b in _spans(chunks.n_points, 100):
            got.append(outputs(chunks(a, b)))
            torch.cuda._sleep(hold)
            after_hold[0] = main.record_event()
    torch.cuda.synchronize()
    assert len(window) == 4 and all(window[1:]), window
    for g, w in zip(got, want, strict=True):
        assert g.keys() == w.keys()
        for name in g:
            assert torch.equal(g[name], w[name]), name


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=CUDA)])
def test_members_of_a_lead_made_with_ready_are_their_own_and_end_with_it(device):
    """A lead from ``query_chunks(ready=...)``, whose points' geometry the second
    stream measured at once and keeps: its members (``for_model``) given its
    ``_shared`` equal their own ``query_chunks`` outputs bit for bit, and after the
    next call with ``ready`` the members' chunks raise, as the lead's do."""
    models = [_member(s).to(device) for s in (1, 2)]
    kw = _case(device)
    main = torch.cuda.current_stream()
    with torch.no_grad():
        lead = models[0].query_chunks(**kw, ready=main.record_event())
        members = [lead, lead.for_model(models[1])]
        own = [m.query_chunks(**kw) for m in models]
        for a, b in _spans(lead.n_points, 40):
            shared = lead._shared(a, b)
            for chunks, theirs in zip(members, own, strict=True):
                _equal(chunks(a, b, _shared=shared), theirs(a, b))
        models[0].query_chunks(**kw, ready=main.record_event())
        for chunks in members:
            with pytest.raises(RuntimeError, match="before the next query_chunks"):
                chunks(0, 40)
