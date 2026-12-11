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

"""Model-level contracts of ISLA's interior task (``interior=True``), with the
boundary read live.

Every model here goes through ``live`` (``_meshes.py``), which seeds the boundary
read's zero-initialized output projection, so each contract holds for a read that
contributes. The read walks a forest of intrinsic trees (one per condition, split by
the cells' own moments) at the opening angle ``TREE_READ_THETA``; the tests set the model's
``tree_read_theta`` to 0 for the exact read (every cell pair read). The in-model
draw keeps ``n_boundary_tokens`` of the cells when the boundary has more. Each test
states its property and the reason for its tolerance; every tolerance is absolute
(``rtol=0``) unless a relative term is the point.
"""

import logging
from types import SimpleNamespace

import pytest
import torch

import physicsnemo.experimental.models.isla.model as isla_model
from physicsnemo.experimental.models.isla import ISLA, _geometry
from physicsnemo.experimental.models.isla._tree_read import TREE_READ_THETA
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.calculus.measure import EFFECTIVE_MEASURE_KEY
from physicsnemo.mesh.primitives.surfaces import sphere_icosahedral
from test.experimental.models.isla._marks import requires_cuda, requires_cuda_triton
from test.experimental.models.isla._meshes import (
    cloud,
    law,
    live,
    orthogonal,
    outputs,
    points_mesh,
    same,
    soup,
    transform,
)

PV = {"p": {"rank": 0}, "v": {"rank": 1}}
G = {"g": {"rank": 1}}
D = torch.float64
#: Every rank and parity the heads declare (as test_isla_heads.py's ``OUTPUTS``).
EVERY_RANK = {
    "s": {"rank": 0},
    "v": {"rank": 1},
    "pv": {"rank": 1, "parity": "odd"},
    "t": {"rank": 2},
    "ts": {"rank": 2, "symmetric": True},
    "pt": {"rank": 2, "parity": "odd"},
    "t3": {"rank": 3},
    "t3o": {"rank": 3, "parity": "odd"},
    "t3s": {"rank": 3, "symmetric": True},
    "t4s": {"rank": 4, "symmetric": True},
}
THETAS = pytest.mark.parametrize(
    "theta", [0.0, TREE_READ_THETA], ids=["exact_read", "default_theta"]
)


def _model(dim=3, theta=TREE_READ_THETA, output_schema=PV, seed=0, **kw):
    """A float64 interior model in eval mode, its read live at ``theta``."""
    torch.manual_seed(seed)
    kw = {
        "hidden": 32,
        "n_layers": 2,
        "n_slices": 8,
        "boundary_schemas": {"wall": {}},
        **kw,
    }
    m = ISLA(
        output_schema=output_schema,
        global_schema=G,
        interior=True,
        n_spatial_dims=dim,
        tree_read_theta=theta,
        **kw,
    )
    return live(m.double().eval())


def _case(dim=3, n=300, nq=120, seed=0):
    """A generic anisotropic boundary soup of ``n`` cells, its global direction, and
    ``nq`` prediction points: near the cells, and ten far away."""
    pts, nrm, w, drv = cloud(n, d=dim, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    near = pts[: nq - 10] + 0.15 * torch.randn(nq - 10, dim, generator=g, dtype=D)
    far = 40.0 + torch.randn(10, dim, generator=g, dtype=D)
    return soup(pts, nrm, w), drv, torch.cat([near, far])


def _run(m, mesh, drv, q):
    with torch.no_grad():
        return outputs(
            m(
                boundary_meshes={"wall": mesh},
                prediction_points=points_mesh(q),
                global_data={"g": drv},
            )
        )


def _spy(m, monkeypatch):
    """Record, for every forward pass of ``m``, the draw's kept cells and the boundary
    read's walk (its forest and the points' lists, of one chunk of points)."""
    seen = {"kept": [], "walks": []}
    draw, walk = isla_model.sample_boundary_cells, isla_model.walk_points_range

    def spy_draw(*a, **k):
        kept, weights = draw(*a, **k)
        seen["kept"].append(kept)
        return kept, weights

    def spy_walk(*a, **k):
        out = walk(*a, **k)
        seen["walks"].append(out)
        return out

    monkeypatch.setattr(isla_model, "sample_boundary_cells", spy_draw)
    monkeypatch.setattr(isla_model, "walk_points_range", spy_walk)
    return seen


def _renumbered(mesh: Mesh, seed: int):
    """``mesh`` with its cells and its vertices renumbered: new cell j is old cell
    ``c[j]`` (each cell's vertices in their order), new vertex j old vertex ``p[j]``."""
    g = torch.Generator().manual_seed(seed)
    p = torch.randperm(mesh.n_points, generator=g)
    c = torch.randperm(mesh.n_cells, generator=g)
    new_id = torch.empty_like(p).scatter_(0, p, torch.arange(mesh.n_points))
    return Mesh(
        points=mesh.points[p], cells=new_id[mesh.cells[c]], cell_data=mesh.cell_data[c]
    ), c


@THETAS
@pytest.mark.parametrize("budget", [None, 150], ids=["every_cell", "drawn"])
def test_renumbering_the_boundary_cells_changes_no_interior_prediction(
    theta, budget, monkeypatch
):
    """Renumbering the boundary's cells and vertices changes no interior prediction:
    the draw keeps the same physical cells, the forest has the same nodes (as sets of
    cells: a leaf holds its cells in token order, which follows the numbering), every
    point reads the same cells and nodes, and the outputs agree to 1e-12 (the only
    difference is the summation order). With ``budget`` below the cell count the draw
    subsamples."""
    kw = {} if budget is None else {"n_boundary_tokens": budget}
    m = _model(theta=theta, **kw)
    seen = _spy(m, monkeypatch)
    mesh, drv, q = _case()
    renumbered, c = _renumbered(mesh, seed=7)
    base = _run(m, mesh, drv, q)
    out = _run(m, renumbered, drv, q)
    assert same(out, base, atol=1e-12)
    ### the same physical cells drawn: run 0's tokens are old cells, run 1's new ones
    old0, old1 = seen["kept"][0], c[seen["kept"][1]]
    k = old0.shape[0]
    assert k == (mesh.n_cells if budget is None else budget)
    assert torch.equal(old1.sort().values, old0.sort().values)
    ### run 1's token t is run 0's token map10[t]
    pos0 = torch.full((mesh.n_cells,), -1, dtype=torch.long)
    pos0[old0] = torch.arange(k)
    map10 = pos0[old1]
    (f0,), (f1,) = (w.forests for w in seen["walks"])

    def node_sets(f, to):
        return [
            frozenset(to[f.cells[a : a + n]].tolist())
            for a, n in zip(f.range_start.tolist(), f.range_count.tolist())
        ]

    s0, s1 = node_sets(f0, torch.arange(k)), node_sets(f1, map10)
    assert sorted(map(sorted, s0)) == sorted(map(sorted, s1))
    index0 = {v: i for i, v in enumerate(s0)}
    node10 = torch.tensor([index0[v] for v in s1])
    (qi0, si0, n0), (qi1, si1, n1) = (w.lists[0] for w in seen["walks"])
    si1 = torch.where(
        si1 < k, map10[si1.clamp(max=k - 1)], k + node10[(si1 - k).clamp(min=0)]
    )
    assert n0 == n1

    def pairs(qi, si):
        return (qi * (k + f0.n_nodes) + si).sort().values

    assert torch.equal(pairs(qi1, si1), pairs(qi0, si0))


@THETAS
def test_query_chunks_with_the_draw_active_equal_the_forward_pass(theta, monkeypatch):
    """ISLA.query_chunks when the draw subsamples (128 tokens of 300 cells), in
    training mode from the same seed: the same cells are drawn as by forward, the
    chunks' outputs equal forward's to 1e-11 absolute (other summation order), and
    every parameter's gradient of a loss summed over the chunks equals the unchunked
    step's to 1e-9 relative (a gradient's size varies over the parameters by
    decades; a gradient that vanishes analytically is roundoff on both sides, hence
    the floor of 1e-12 of the largest)."""
    m = _model(theta=theta, n_boundary_tokens=128).train()
    with torch.no_grad():
        for p in m.blocks.parameters():
            p.add_(0.05 * torch.randn_like(p))
    seen = _spy(m, monkeypatch)
    mesh, drv, q = _case()
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    target = torch.randn(
        q.shape[0], 4, generator=torch.Generator().manual_seed(9), dtype=D
    )

    def loss_of(out, rows):
        return (out["p"] - target[rows, 0]).square().sum() + (
            out["v"] - target[rows, 1:]
        ).square().sum()

    torch.manual_seed(3)
    full = outputs(m(**kw))
    loss_of(full, slice(None)).backward()
    ref = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    chunks = m.query_chunks(**kw)
    parts = []
    for a in range(0, chunks.n_points, 37):
        rows = slice(a, min(a + 37, chunks.n_points))
        out = outputs(chunks(rows.start, rows.stop))
        loss_of(out, rows).backward()
        parts.append({k: v.detach() for k, v in out.items()})
    chunks.backward()
    chunked = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    assert [kept.shape[0] for kept in seen["kept"]] == [128, 128]
    assert torch.equal(seen["kept"][0], seen["kept"][1])
    assert same(chunked, {k: v.detach() for k, v in full.items()}, atol=1e-11)
    scale = max(float(g.abs().max()) for g in ref.values())
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.allclose(p.grad, ref[name], rtol=1e-9, atol=1e-12 * scale), name


@pytest.mark.parametrize(
    "measures, vectors",
    [
        ("effective", False),
        ("geometric", False),
        ("given_with_grad", True),
        # each measure and each field set once above: the slow cases
        *(
            pytest.param(m, v, marks=pytest.mark.slow)
            for m, v in [
                ("given_with_grad", False),
                ("effective", True),
                ("geometric", True),
            ]
        ),
    ],
    ids=lambda v: {False: "plain", True: "boundary_vectors"}.get(v, v),
)
def test_query_chunks_carry_the_gradients_of_the_boundary_points_and_global_data(
    measures, vectors
):
    """With the boundary points and the global direction requiring gradients, three
    chunks' backward passes and QueryChunks.backward give both inputs the gradients of
    one forward pass, to 1e-12 of the largest (float64, another summation order): every
    tensor the chunks share is a leaf, so no chunk's backward frees another's graph.
    With ``geometric`` measures (no ``_effective_measure``) the cells' measures are
    their areas, so the read's sources' log measures depend on the points too. With
    ``given_with_grad`` the given ``_effective_measure`` requires a gradient as well,
    and gets the one of one forward pass. With ``boundary_vectors`` (a rank-1 field)
    the clusters' means of the read's rank-1 inputs take the cells' weights' gradient
    too, through a leaf of their own."""
    extra = {"boundary_schemas": {"wall": {"u": {"rank": 1}}}} if vectors else {}
    m = _model(**extra)
    mesh, drv, q = _case()
    cell_data = mesh.cell_data
    if vectors:
        u = torch.randn(
            mesh.n_cells, 3, generator=torch.Generator().manual_seed(5), dtype=D
        )
        cell_data = cell_data.clone()
        cell_data["u"] = u
    if measures == "geometric":
        cell_data = cell_data.exclude(EFFECTIVE_MEASURE_KEY)

    def grads(chunked):
        pts = mesh.points.detach().clone().requires_grad_()
        g = drv.detach().clone().requires_grad_()
        leaves = [pts, g]
        data = cell_data
        if measures == "given_with_grad":
            eff = cell_data[EFFECTIVE_MEASURE_KEY].detach().clone().requires_grad_()
            data = cell_data.exclude(EFFECTIVE_MEASURE_KEY)
            data[EFFECTIVE_MEASURE_KEY] = eff
            leaves.append(eff)
        kw = {
            "boundary_meshes": {
                "wall": Mesh(points=pts, cells=mesh.cells, cell_data=data)
            },
            "prediction_points": points_mesh(q),
            "global_data": {"g": g},
        }
        if chunked:
            chunks = m.query_chunks(**kw)
            for a, b in ((0, 40), (40, 80), (80, chunks.n_points)):
                out = outputs(chunks(a, b))
                sum(v.square().sum() for v in out.values()).backward()
            chunks.backward()
        else:
            out = outputs(m(**kw))
            sum(v.square().sum() for v in out.values()).backward()
        return [t.grad for t in leaves]

    for got, ref in zip(grads(chunked=True), grads(chunked=False), strict=True):
        assert got is not None and float(ref.abs().max()) > 0
        assert torch.allclose(got, ref, rtol=0, atol=1e-12 * float(ref.abs().max()))


@pytest.mark.parametrize("theta", [0.0, 1.0])
def test_the_parameters_gradients_do_not_depend_on_the_points_requiring_one(theta):
    """With a boundary vector field (rank-1 sources of the read, from a learned map):
    every parameter's gradient is the same whether or not the prediction points require
    a gradient, to 1e-12 of the largest (float64). The read's pair invariants take the
    rank-1 inputs detached in both cases, so their map learns through the read's values
    only."""
    m = _model(theta=theta, boundary_schemas={"wall": {"u": {"rank": 1}}})
    pts, nrm, w, drv = cloud(200, seed=4)
    u = torch.randn(200, 3, generator=torch.Generator().manual_seed(5), dtype=D)
    mesh = soup(pts, nrm, w, cell_data={"u": u})
    q = pts[:60] + 0.3 * nrm[:60]

    def grads(points_grad):
        m.zero_grad()
        x = q.clone().requires_grad_(points_grad)
        out = m(
            boundary_meshes={"wall": mesh},
            prediction_points=points_mesh(x),
            global_data={"g": drv},
        )
        sum(v.square().sum() for v in outputs(out).values()).backward()
        return [p.grad for p in m.parameters()]

    for got, want in zip(grads(True), grads(False)):
        assert (got is None) == (want is None)
        if want is not None:
            assert torch.allclose(
                got, want, rtol=0, atol=1e-12 * float(want.abs().max())
            )


def test_query_chunks_carry_the_prediction_points_gradient_through_the_read():
    """At ``theta=0``, with a boundary vector field (rank-1 sources of the read, from a
    learned map) and prediction points requiring gradients: three chunks' backward
    passes and QueryChunks.backward give the points and every parameter the gradients
    of one forward pass, to 1e-12 of the largest (float64), and the points' gradient
    is the central difference's (``h = 1e-5``) to 1e-7 of the largest. The read's pair
    invariants carry the points' gradient, and their sources are leaves, so no
    chunk's backward frees another's graph."""
    m = _model(theta=0.0, boundary_schemas={"wall": {"u": {"rank": 1}}})
    pts, nrm, w, drv = cloud(200, seed=4)
    u = torch.randn(200, 3, generator=torch.Generator().manual_seed(5), dtype=D)
    mesh = soup(pts, nrm, w, cell_data={"u": u})
    q = pts[:60] + 0.3 * nrm[:60]
    kw = {"boundary_meshes": {"wall": mesh}, "global_data": {"g": drv}}

    def loss(out):
        return sum(v.square().sum() for v in outputs(out).values())

    def grads(chunked):
        m.zero_grad()
        x = q.clone().requires_grad_()
        if chunked:
            chunks = m.query_chunks(prediction_points=points_mesh(x), **kw)
            for a, b in ((0, 20), (20, 40), (40, chunks.n_points)):
                loss(chunks(a, b)).backward()
            chunks.backward()
        else:
            loss(m(prediction_points=points_mesh(x), **kw)).backward()
        return [x.grad] + [p.grad for p in m.parameters()]

    ref = grads(chunked=False)
    for got, want in zip(grads(chunked=True), ref):
        assert (got is None) == (want is None)
        if want is not None:
            assert torch.allclose(
                got, want, rtol=0, atol=1e-12 * float(want.abs().max())
            )
    h, fd = 1e-5, torch.zeros(2, 3, dtype=D)
    with torch.no_grad():
        for i in range(2):
            for j in range(3):
                e = torch.zeros_like(q)
                e[i, j] = h
                hi = loss(m(prediction_points=points_mesh(q + e), **kw))
                lo = loss(m(prediction_points=points_mesh(q - e), **kw))
                fd[i, j] = (hi - lo) / (2 * h)
    assert torch.allclose(ref[0][:2], fd, rtol=0, atol=1e-7 * float(fd.abs().max()))


def test_query_chunks_outputs_differentiate_in_space():
    """A chunk's outputs stay in the graph of the caller's prediction points: their
    derivative in the points (as a PDE-residual loss takes it) is that of one forward
    pass at the same rows, to 1e-12 of the largest (float64), for every chunk."""
    m = _model()
    mesh, drv, q = _case()
    kw = {"boundary_meshes": {"wall": mesh}, "global_data": {"g": drv}}

    def space_grad(out, pts):
        s = sum(v.square().sum() for v in outputs(out).values())
        return torch.autograd.grad(s, pts)[0]

    pts = q.detach().clone().requires_grad_()
    ref = space_grad(m(prediction_points=points_mesh(pts), **kw), pts)
    pts = q.detach().clone().requires_grad_()
    chunks = m.query_chunks(prediction_points=points_mesh(pts), **kw)
    for a, b in ((0, 40), (40, chunks.n_points)):
        got = space_grad(chunks(a, b), pts)
        assert (
            float(got[a:b].abs().max()) > 0 and not got[:a].any() and not got[b:].any()
        )
        assert torch.allclose(
            got[a:b], ref[a:b], rtol=0, atol=1e-12 * float(ref.abs().max())
        )


def test_forward_runs_its_points_in_chunks_of_at_most_query_chunk_pairs(
    monkeypatch, caplog
):
    """Above ``query_chunk_pairs`` walk pairs the interior forward runs its prediction
    points in consecutive chunks of at most that many pairs each (a point with more
    alone), the fewest from the start, and logs the choice once; its outputs and every
    parameter's gradient are those of the forward in one chunk (float64, another
    summation order: outputs to 1e-11 absolute, gradients to 1e-9 relative with a
    floor of 1e-12 of the largest)."""
    m = _model()
    mesh, drv, q = _case()
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }

    def run():
        m.zero_grad(set_to_none=True)
        out = outputs(m(**kw))
        sum(v.square().sum() for v in out.values()).backward()
        grads = {n: p.grad.clone() for n, p in m.named_parameters()}
        return {k: v.detach() for k, v in out.items()}, grads

    whole, ref = run()
    with torch.no_grad():
        counts = m.query_chunks(**kw).pair_counts
    budget = int(counts.sum()) // 5
    spans = []
    fields = isla_model.QueryChunks._fields

    def spy(self, start, stop):
        spans.append((start, stop))
        return fields(self, start, stop)

    monkeypatch.setattr(m, "query_chunk_pairs", budget)
    monkeypatch.setattr(isla_model.QueryChunks, "_fields", spy)
    with caplog.at_level(logging.INFO, logger=isla_model.__name__):
        chunked, grads = run()
        run()
    assert (
        len(spans) >= 2 * 5
        and spans[0][0] == 0
        and spans[len(spans) // 2 - 1][1] == q.shape[0]
    )
    first = spans[: len(spans) // 2]
    assert all(a == b for (_, b), (a, _) in zip(first, first[1:]))
    sizes = [int(counts[a:b].sum()) for a, b in first]
    assert all(n <= budget or b - a == 1 for n, (a, b) in zip(sizes, first))
    assert all(n + int(counts[b]) > budget for n, (_, b) in zip(sizes, first[:-1]))
    assert sum("chunks of at most" in r.getMessage() for r in caplog.records) == 1
    assert same(chunked, whole, atol=1e-11)
    scale = max(float(g.abs().max()) for g in ref.values())
    for name, g in grads.items():
        assert torch.allclose(g, ref[name], rtol=1e-9, atol=1e-12 * scale), name


def test_spans_by_memory_respect_the_budget_and_fall_with_it():
    """``QueryChunks.spans(max_bytes=...)``: consecutive ranges from the start, each
    predicted (``_chunk_bytes``) within the budget, the fewest so filled (one more
    point would not fit), and never more ranges for more memory, in prediction and
    in a training step's grad mode; a budget below one point raises
    ``torch.OutOfMemoryError``. A chunk's predicted memory grows with its pairs and points, and is larger with a
    gradient than without. A bound that is not a positive integer of pairs, or an
    integer of bytes or ``"free"``, raises ``ValueError``."""
    m = _model()
    mesh, drv, q = _case()
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    chunks = m.query_chunks(**kw)
    counts = chunks.pair_counts
    cum = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).tolist()
    n = chunks.n_points
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            whole, fixed = chunks._chunk_bytes(cum[-1], n), chunks._chunk_bytes(0, 0)
            assert chunks._chunk_bytes(cum[-1] + 1, n) > whole
            assert chunks._chunk_bytes(cum[-1], n + 1) > whole
            with pytest.raises(torch.OutOfMemoryError, match="alone"):
                chunks.spans(max_bytes=fixed)
            sizes = []
            for f in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 2.0):
                budget = fixed + int(f * (whole - fixed))
                spans = chunks.spans(max_bytes=budget)
                assert spans[0][0] == 0 and spans[-1][1] == n
                assert all(b == a for (_, b), (a, _) in zip(spans, spans[1:]))
                cost = [chunks._chunk_bytes(cum[b] - cum[a], b - a) for a, b in spans]
                assert all(c <= budget for c in cost)
                assert all(
                    chunks._chunk_bytes(cum[b + 1] - cum[a], b + 1 - a) > budget
                    for a, b in spans[:-1]
                )
                assert 1 < len(spans) < n if f < 1 else len(spans) == 1
                sizes.append(len(spans))
            assert sizes == sorted(sizes, reverse=True)
    with torch.no_grad():
        prediction = chunks._chunk_bytes(cum[-1], n)
    assert chunks._chunk_bytes(cum[-1], n) > prediction
    ### Both bounds: each range within both, the fewest so filled.
    with torch.no_grad():
        budget = (
            chunks._chunk_bytes(0, 0)
            + (chunks._chunk_bytes(cum[-1], n) - chunks._chunk_bytes(0, 0)) // 2
        )
        for max_pairs in (cum[-1] // 5, cum[-1]):
            both = chunks.spans(max_pairs, max_bytes=budget)
            assert all(
                cum[b] - cum[a] <= max_pairs
                and chunks._chunk_bytes(cum[b] - cum[a], b - a) <= budget
                for a, b in both
            )
            ### The fewest so filled: one more point would break a bound.
            assert all(
                cum[b + 1] - cum[a] > max_pairs
                or chunks._chunk_bytes(cum[b + 1] - cum[a], b + 1 - a) > budget
                for a, b in both[:-1]
            )
            assert len(both) > 1
    with pytest.raises(ValueError, match="a bound"):
        chunks.spans()
    for bad in (0, -5, True, 2.5):
        with pytest.raises(ValueError, match="max_pairs must be a positive integer"):
            chunks.spans(bad)
    for bad in (True, 2.5, "all"):
        with pytest.raises(ValueError, match="max_bytes is a number of bytes"):
            chunks.spans(max_bytes=bad)


def test_planned_bytes_grow_with_the_pieces_as_the_search_s_table(monkeypatch):
    """A chunk's predicted memory counts the geometry search's table of every point
    and connected piece, a stage of its own: the points times the pieces times
    ``piece_table_bytes``, on the table the search allocates (one row per point, one
    column per piece of a soup, each cell its own piece), and nothing on a surface of
    one piece. With ``ready``, the points' geometry is measured at once only where
    the bytes of it that grow with the points, the table included, are within the
    bound's (``_SECOND_STREAM_GEOMETRY_POINTS`` points on a surface of one piece)."""
    real, tables = _geometry._nearest_piece_cells, []

    def spy(*args, **kw):
        out = real(*args, **kw)
        tables.append(tuple(out[1].shape))
        return out

    monkeypatch.setattr(_geometry, "_nearest_piece_cells", spy)
    ### (40 points of float64 geometry, results and working memory 1,952 bytes each, against a bound of
    ### 64 such points: at once with 40 pieces' tables, 17 bytes per point and piece, not with 120)
    monkeypatch.setattr(isla_model, "_SECOND_STREAM_GEOMETRY_POINTS", 64)
    m = _model()
    rates = []
    for n in (40, 120):
        mesh, drv, q = _case(n=n, nq=40)
        given = ({"wall": mesh}, points_mesh(q), {"g": drv})
        chunks = m.query_chunks(
            boundary_meshes=given[0], prediction_points=given[1], global_data=given[2]
        )
        with torch.no_grad():
            chunks(0, chunks.n_points)
            assert tables[-1] == (chunks.n_points, n)
            assert chunks._piece_bytes == n * _geometry.piece_table_bytes(3, D)
            for grad in (False, True):
                with torch.set_grad_enabled(grad):
                    stage = chunks._chunk_cost(False)[-1]
                    assert stage[:2] == (0, chunks._piece_bytes)
                    assert chunks._chunk_bytes(0, 40) >= 40 * stage[1] + stage[2]
            rates.append(chunks._piece_bytes)
            assert (m._second_stream_part(*given)[2] is None) == (n == 120)
    assert rates[1] - rates[0] == (120 - 40) * _geometry.piece_table_bytes(3, D)
    sphere = sphere_icosahedral.load(radius=1.0, subdivisions=1)
    mesh = Mesh(points=sphere.points.to(D), cells=sphere.cells)
    one = m.query_chunks(
        boundary_meshes={"wall": mesh},
        prediction_points=points_mesh(1.5 * mesh.points),
        global_data={"g": drv},
    )
    assert one._piece_bytes == 0


def test_spans_by_memory_take_the_wide_rate_only_past_2_31_pairs():
    """A range of ``2**31`` pairs or more takes 64-bit pair indices, so its rate per
    pair is the wide one: each range is within the budget at its own rate, and the
    narrow rate holds a range up to the last stop below ``2**31`` pairs."""
    stub = type(
        "Stub", (), {"n_points": 10, "pair_counts": torch.full((10,), 5 * 10**8)}
    )()
    stub._chunk_cost = lambda wide: [(20 if wide else 10, 0, 0)]
    stub._chunk_bytes = lambda pairs, points: (20 if pairs >= 2**31 else 10) * pairs
    assert isla_model.QueryChunks.spans(stub, max_bytes=25 * 10**9) == [
        (0, 4),
        (4, 8),
        (8, 10),
    ]
    ### Below 2**31 pairs the narrow rate alone: chunks of 2 points (10**9 pairs).
    assert isla_model.QueryChunks.spans(stub, max_bytes=10**10) == [
        (a, a + 2) for a in range(0, 10, 2)
    ]


def test_spans_in_free_memory_read_the_allocator_only_where_needed(monkeypatch):
    """``spans(max_bytes="free")``: first within the device's free memory (within the
    memory fraction), with no allocator snapshot; where that splits the points, within
    the model's figure of free memory (``_free_bytes``); the default chunks (``2**28``
    pairs, or ``max_pairs``) off CUDA, where ``torch.cuda.mem_get_info`` fails, or
    where the figure is ``None``. (A stand-in for the chunks, one GiB per pair, and
    for the device, in GiB.)"""
    gib, state = 2**30, {"free": 0.0, "reserved": 0.0, "figure": 0.0, "reads": 0}

    def figure(self):
        state["reads"] += 1
        return None if state["figure"] is None else int(state["figure"] * gib)

    stub = type(
        "Stub",
        (),
        {
            "n_points": 50,
            "pair_counts": torch.full((50,), 20),
            "_query": {"points": torch.empty(0, device="meta")},
            "_chunk_cost": lambda self, wide: [(gib, 0, 0)],
            "_chunk_bytes": lambda self, pairs, points: gib * pairs,
            "_free_bytes": figure,
            "spans": isla_model.QueryChunks.spans,
            "_spans_in_free_memory": isla_model.QueryChunks._spans_in_free_memory,
        },
    )()
    plan = isla_model.QueryChunks.spans
    assert plan(stub, max_bytes="free") == plan(stub, 2**28) == [(0, 50)]
    assert plan(stub, 300, max_bytes="free") == plan(stub, 300)
    with pytest.raises(ValueError, match="'free'"):
        plan(stub, max_bytes="all")
    stub._query = {"points": SimpleNamespace(device=torch.device("cuda", 0))}
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda d: (int(state["free"] * gib), 10**6 * gib)
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda d: int(state["reserved"] * gib)
    )
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1.0)

    def free(free, reserved, figure):
        state.update(free=free, reserved=reserved, figure=figure, reads=0)
        return plan(stub, max_bytes="free"), state["reads"]

    whole = [(0, 50)]
    assert free(1000.0, 40.0, 0.0) == (whole, 0)
    assert free(500.0, 40.0, 1000.0) == (whole, 1)
    assert free(500.0, 40.0, 600.0) == (plan(stub, max_bytes=600 * gib), 1)
    assert free(500.0, 40.0, 500.0) == (plan(stub, max_bytes=500 * gib), 1)
    assert free(0.0, 40.0, 700.0) == (plan(stub, max_bytes=700 * gib), 1)
    assert free(500.0, 40.0, None) == (plan(stub, 2**28), 1)

    def fails(device=None):
        raise RuntimeError("no figure")

    monkeypatch.setattr(torch.cuda, "mem_get_info", fails)
    assert plan(stub, max_bytes="free") == plan(stub, 2**28)


def test_auto_query_chunk_pairs_reads_the_free_memory_and_falls_back(monkeypatch):
    """With ``query_chunk_pairs="auto"`` the interior forward without a gradient runs
    its points in the default's chunks (``2**28`` pairs), made smaller where the free
    memory the chunks may take (``QueryChunks._free_bytes``), less what the outputs
    hold, would not take them: ``spans(2**28, max_bytes=...)``, with outputs equal to
    one chunk's up to summation order (float64: 1e-11 absolute), and bitwise the
    default's where the memory takes its chunks. It takes the default alone where the
    device gives no free memory (``_free_bytes`` is ``None``: off CUDA, or where
    ``torch.cuda.mem_get_info`` is missing or fails), where not even a chunk of one
    point is predicted to fit, and under a gradient."""
    m = _model()
    mesh, drv, q = _case()
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    with torch.no_grad():
        whole = outputs(m(**kw))
        chunks = m.query_chunks(**kw)
    assert chunks._free_bytes() is None
    bounds, calls = [], []
    spans = isla_model.QueryChunks.spans

    def spy(self, max_pairs=None, *, max_bytes=None):
        bounds.append((max_pairs, max_bytes))
        out = spans(self, max_pairs, max_bytes=max_bytes)
        calls.append(out)
        return out

    monkeypatch.setattr(isla_model.QueryChunks, "spans", spy)
    m.query_chunk_pairs = "auto"
    with torch.no_grad():
        assert same(outputs(m(**kw)), whole, atol=0)
    m.zero_grad(set_to_none=True)
    sum(v.square().sum() for v in outputs(m(**kw)).values()).backward()
    assert bounds == [(2**28, None)] * 2 and calls == [[(0, q.shape[0])]] * 2
    ### A free memory that holds about a third of the points' predicted memory beyond the
    ### fixed part, and one that holds no point.
    with torch.no_grad():
        total = chunks._chunk_bytes(int(chunks.pair_counts.sum()), chunks.n_points)
        fixed, one = chunks._chunk_bytes(0, 0), chunks._chunk_bytes(0, 1)
    held = 2 * q.shape[0] * chunks._output_bytes()
    third = fixed + (total - fixed) // 3
    for free, bound in ((third, third), (one - 1, None), (100 * total, 100 * total)):
        monkeypatch.setattr(
            isla_model.QueryChunks, "_free_bytes", lambda self, free=free: free + held
        )
        bounds.clear()
        calls.clear()
        with torch.no_grad():
            got = outputs(m(**kw))
        ### Where no point fits, the planner refuses the budget and the default's chunks run.
        tried = (
            [(2**28, bound)] if bound is not None else [(2**28, free), (2**28, None)]
        )
        assert bounds == tried
        assert len(calls[0]) in ((3, 4) if bound == third else (1,))
        assert same(got, whole, atol=1e-11 if bound == third else 0)
        ### Under a gradient the default alone, whatever the free memory.
        bounds.clear()
        outputs(m(**kw))
        assert bounds == [(2**28, None)]
    ### Where the memory takes the default's chunks, they are the default's, bit for bit.
    counts = chunks.pair_counts
    monkeypatch.setattr(isla_model, "_QUERY_CHUNK_PAIRS", int(counts.sum()) // 5)
    calls.clear()
    with torch.no_grad():
        auto = outputs(m(**kw))
        m.query_chunk_pairs = int(counts.sum()) // 5
        fixed_chunks = outputs(m(**kw))
    assert (
        calls[0] == calls[1] and len(calls[0]) >= 5 and same(auto, fixed_chunks, atol=0)
    )


def test_free_bytes_is_the_allocators_room_within_the_memory_fraction(monkeypatch):
    """``_free_bytes(device)`` (the model's one figure of free memory, which
    ``QueryChunks._free_bytes`` reads): the device's free memory, capped by the
    process's memory fraction, plus the allocator's reserved and unallocated memory,
    less what the second stream's pools and the private pools hold idle; ``None`` off
    CUDA and where ``torch.cuda.mem_get_info`` fails. (A stand-in for the device, in
    GiB: 100 total, 60 free, 30 reserved of which 10 allocated, 4 held idle.)"""
    gib, cuda = 2**30, torch.device("cuda", 0)
    state = {"fraction": 1.0}
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (60 * gib, 100 * gib)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 30 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 10 * gib)
    monkeypatch.setattr(
        torch.cuda,
        "get_per_process_memory_fraction",
        lambda device=None: state["fraction"],
    )
    held = type(
        "Held",
        (),
        {"idle_bytes": lambda self, private_pools=False: 4 * gib * private_pools},
    )()
    monkeypatch.setattr(isla_model, "second_stream", lambda device: held)
    assert isla_model._free_bytes(cuda) == (60 + 30 - 10 - 4) * gib
    ### A fraction of 0.5 lets the allocator reserve 50 GiB, 20 more than it holds.
    state["fraction"] = 0.5
    assert isla_model._free_bytes(cuda) == (20 + 30 - 10 - 4) * gib
    ### Below what it holds: none of the device's free memory.
    state["fraction"] = 0.2
    assert isla_model._free_bytes(cuda) == (30 - 10 - 4) * gib
    assert isla_model._free_bytes(torch.device("cpu")) is None

    def fails(device=None):
        raise RuntimeError("no figure")

    monkeypatch.setattr(torch.cuda, "mem_get_info", fails)
    assert isla_model._free_bytes(cuda) is None


@requires_cuda
def test_free_bytes_reads_the_device_under_a_memory_fraction():
    """``QueryChunks._free_bytes`` on CUDA, under a real per-process memory fraction:
    within the device's free and the allocator's idle memory, and within what the
    fraction lets the allocator reserve beyond what it holds."""
    m = _model().float().cuda()
    mesh, drv, q = _case()
    kw = {
        "boundary_meshes": {"wall": mesh.to("cuda").to(torch.float32)},
        "prediction_points": points_mesh(q.float().cuda()),
        "global_data": {"g": drv.float().cuda()},
    }
    with torch.no_grad():
        chunks = m.query_chunks(**kw)
    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    idle = reserved - torch.cuda.memory_allocated()
    assert 0 <= chunks._free_bytes() <= free + idle
    fraction = torch.cuda.get_per_process_memory_fraction()
    try:
        torch.cuda.set_per_process_memory_fraction((reserved + 2**30) / total)
        assert chunks._free_bytes() <= 2**30 + idle
    finally:
        torch.cuda.set_per_process_memory_fraction(fraction)


@THETAS
@pytest.mark.parametrize("improper", [False, True], ids=["rotation", "reflection"])
@pytest.mark.parametrize("dim", [3, 2])
def test_every_rank_and_parity_is_covariant_in_the_interior_task(dim, improper, theta):
    """Under a random orthogonal map R (proper or improper) with a translation, moving
    the boundary, the global direction and the prediction points together, every
    output of the interior task maps by its rank (R applied on each axis) and an
    odd-parity one also by det R, ranks 0 to 4, in two and three dimensions. The read
    is exact at theta 0, and at the default theta the same approximation in every
    pose (its trees read no frame). Float64 roundoff of outputs of order one: 1e-11
    absolute."""
    m = _model(dim, theta, output_schema=EVERY_RANK)
    mesh, drv, q = _case(dim)
    base = _run(m, mesh, drv, q)
    R = orthogonal(dim, 4, improper)
    t = torch.arange(1.0, dim + 1.0, dtype=D)
    out = _run(m, transform(mesh, R, t), drv @ R.T, q @ R.T + t)
    for name, spec in m.output_schema.items():
        sign = torch.det(R) if spec.parity == "odd" else 1.0
        want = law(base[name], R, spec.rank) * sign
        assert torch.allclose(out[name], want, atol=1e-11, rtol=0.0), name
    ### not vacuous: every output is nonzero, the odd ones included
    assert all(base[name].abs().max() > 1e-3 for name in EVERY_RANK)


def _ellipsoid(perturb=0.0, axes=(2.0, 1.0, 0.5)):
    """An icosphere of 320 cells scaled to the semi-axes ``axes``. At (2, 1, 0.5):
    distinct principal spreads and three mirror planes, so every axis of the
    boundary's canonical frame has a vanishing third moment and takes its sign from
    the lab axes. At (1, 1, 1), a sphere: equal spreads as well, so the axes' very
    directions come from the lab axes. With ``perturb`` each vertex moves radially by
    a seeded relative amount below ``perturb / 2``, which breaks the mirrors: the
    frame is unique."""
    sphere = sphere_icosahedral.load(radius=1.0, subdivisions=2)
    pts = sphere.points.to(D)
    g = torch.Generator().manual_seed(5)
    pts = pts * (
        1 + perturb * (torch.rand(pts.shape[0], 1, generator=g, dtype=D) - 0.5)
    )
    return Mesh(points=pts * torch.tensor(axes, dtype=D), cells=sphere.cells)


@pytest.mark.parametrize("case", ["mirror_planes", "sphere", "perturbed"])
def test_a_boundary_with_mirror_planes_is_covariant_where_documented(case, monkeypatch):
    """Under three random rotations and a reflection, each with a translation, the
    float64 interior model's outputs map by their ranks to 1e-12 (roundoff of outputs
    of order one) on a boundary whose canonical frame ties (an ellipsoid with three
    mirror planes, or a sphere) when every cell is a token and the read is exact,
    and on a perturbed ellipsoid, whose frame is unique, with 100 of its 320 cells
    drawn at the default theta (the same cells in every pose).

    A tied frame with fewer tokens than cells or a finite theta, and an open
    boundary, are the documented exceptions (module docstring, *Where the covariance
    is exact*): there the outputs agree only approximately, and are not asserted."""
    tied = case != "perturbed"
    if case == "mirror_planes":
        m, mesh = _model(theta=0.0), _ellipsoid()
    elif case == "sphere":
        m, mesh = _model(theta=0.0), _ellipsoid(axes=(1.0, 1.0, 1.0))
    else:
        m, mesh = _model(n_boundary_tokens=100), _ellipsoid(perturb=0.1)
    seen = _spy(m, monkeypatch)
    g = torch.Generator().manual_seed(1)
    q = 1.5 * torch.randn(60, 3, generator=g, dtype=D)
    drv = torch.nn.functional.normalize(torch.tensor([1.0, 0.3, 0.2], dtype=D), dim=0)
    base = _run(m, mesh, drv, q)
    t = torch.tensor([1.0, -2.0, 3.0], dtype=D)
    for seed, improper in ((10, False), (11, False), (12, False), (13, True)):
        R = orthogonal(3, seed, improper)
        out = _run(m, transform(mesh, R, t), drv @ R.T, q @ R.T + t)
        assert torch.allclose(out["p"], base["p"], atol=1e-12, rtol=0.0), seed
        assert torch.allclose(out["v"], base["v"] @ R.T, atol=1e-12, rtol=0.0), seed
    assert all(k.shape[0] == (320 if tied else 100) for k in seen["kept"])
    assert all(torch.equal(k, seen["kept"][0]) for k in seen["kept"])
    assert base["p"].abs().max() > 0.1


def _float32_interior_case(device):
    """A float32 interior model on ``device`` (its read live) and a case of 500 cells
    with 150 prediction points, as float32 tensors on ``device``."""
    m = _model().float().to(device)
    mesh, drv, q = _case(n=500, nq=150)
    mesh = Mesh(
        points=mesh.points.float(),
        cells=mesh.cells,
        cell_data=mesh.cell_data.apply(lambda t: t.float()),
    )
    return m, mesh.to(device), drv.float().to(device), q.float().to(device)


@pytest.mark.parametrize(
    "device",
    [
        ### on CPU the padding tokens' zero states once gave 0/0 in the routing
        ### logits' float16 normalize
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                ### with triton: auto must not pick the fused region, which refuses
                ### float16 autocast
                requires_cuda_triton,
            ],
        ),
    ],
)
def test_a_float16_autocast_forward_is_finite(device):
    """Under float16 autocast, a forward pass of the interior model with every kernel
    at ``auto`` gives finite outputs, as it does under bfloat16 (and as the eager
    kernels do on CUDA)."""
    m, mesh, drv, q = _float32_interior_case(device)
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16):
        out = outputs(
            m(
                boundary_meshes={"wall": mesh},
                prediction_points=q,
                global_data={"g": drv},
            )
        )
    assert all(torch.isfinite(o).all() for o in out.values())


@pytest.mark.cuda
@requires_cuda_triton  # the bitwise comparison needs the Triton kernels' fixed order
def test_mixed_devices_are_refused_and_global_data_follows_the_boundary():
    """Documented behaviour, as it is: inputs on another device than the model are
    refused, by torch's own device check deep in the forward pass (ISLA's validation
    does not name the argument), and ``global_data`` is moved to the boundary's
    device."""
    m, mesh, drv, q = _float32_interior_case("cuda")
    gd = {"g": drv}
    for kw in (
        dict(
            boundary_meshes={"wall": mesh.to("cpu")},
            prediction_points=q,
            global_data=gd,
        ),
        dict(boundary_meshes={"wall": mesh}, prediction_points=q.cpu(), global_data=gd),
    ):
        with torch.no_grad(), pytest.raises(RuntimeError, match="same device"):
            m(**kw)
    with torch.no_grad():
        out = outputs(
            m(
                boundary_meshes={"wall": mesh},
                prediction_points=q,
                global_data={"g": drv.cpu()},
            )
        )
        ref = outputs(
            m(boundary_meshes={"wall": mesh}, prediction_points=q, global_data=gd)
        )
    assert all(torch.equal(out[k], ref[k]) for k in ref)
