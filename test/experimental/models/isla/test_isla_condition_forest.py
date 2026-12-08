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

"""The interior task's boundary forest builds one tree per declared condition, each in
coordinates about its condition's own measure-weighted centroid, so a node summarises
one condition.

On one condition the forest is bitwise the ungrouped one; with two, no tree or node
mixes conditions, every point's list still covers every cell once, and each
condition's tree lives about its own centroid.
"""

import math

import pytest
import torch

from physicsnemo.experimental.models.isla import ISLA
from physicsnemo.experimental.models.isla import _tree_read as tree_read
from physicsnemo.experimental.models.isla._tree_read import BoundaryForest
from test.experimental.models.isla._kernel_cases import node_cells, point_pairs
from test.experimental.models.isla._meshes import cloud, points_mesh, soup

F = torch.float32
D = torch.float64


def _equal(a, b) -> bool:
    """Bitwise equality of two forest fields (tensors, trees, lists, scalars)."""
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if hasattr(a, "to_dict"):
        da, db = a.to_dict(), b.to_dict()
        return da.keys() == db.keys() and all(_equal(da[k], db[k]) for k in da)
    return a == b


def _differing(a: BoundaryForest, b: BoundaryForest) -> list[str]:
    return [
        k for k in a.__dataclass_fields__ if not _equal(getattr(a, k), getattr(b, k))
    ]


def _tree_cells(f: BoundaryForest) -> list[torch.Tensor]:
    """Per tree, the cells it holds (its root's)."""
    roots = f.node_offset[:-1]
    return [
        f.cells[a : a + c]
        for a, c in zip(f.range_start[roots].tolist(), f.range_count[roots].tolist())
    ]


def _two_conditions(seed=0, n_body=120, n_far=200):
    """A 2D boundary of two conditions, as an airfoil case: a small closed body (an
    ellipse of chord 1 at the origin, condition 0) inside a large far field (a
    half-disc of radius 200 joined to a box to x = 200, sheared so that the whole
    boundary has no mirror symmetry, condition 1), whose centroid lies tens of chords
    from the body. Cells as (centroid, unit outward normal of the fluid side,
    length), float64."""
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 2 * math.pi, n_body + 1, dtype=D)[:-1] + 0.01 * torch.rand(
        n_body, generator=g, dtype=D
    )
    body = torch.stack(
        [0.5 * torch.cos(t), 0.06 * torch.sin(t) + 0.02 * torch.sin(2 * t)], -1
    )
    s = torch.linspace(math.pi / 2, 3 * math.pi / 2, n_far // 2 + 1, dtype=D)
    q = n_far // 4
    far = torch.cat(
        [
            torch.stack([200 * torch.cos(s), 200 * torch.sin(s)], -1),  # the inlet arc, x <= 0
            torch.stack([torch.linspace(0, 200, q + 1, dtype=D)[1:], torch.full((q,), -200.0, dtype=D)], -1),
            torch.stack([torch.full((q,), 200.0, dtype=D), torch.linspace(-200, 200, q + 1, dtype=D)[1:]], -1),
            torch.stack([torch.linspace(200, 0, q + 1, dtype=D)[1:-1], torch.full((q - 1,), 200.0, dtype=D)], -1),
        ]
    )  # fmt: skip
    far = far + torch.stack([torch.zeros_like(far[:, 0]), 0.15 * far[:, 0]], -1)

    def cells(v, outward):
        e = torch.roll(v, -1, 0) - v
        length = e.norm(dim=-1)
        n = torch.stack([e[:, 1], -e[:, 0]], -1) / length[:, None]
        mid = v + 0.5 * e
        flip = ((n * mid).sum(-1) < 0) != outward
        return mid, torch.where(flip[:, None], -n, n), length

    pb, nb, wb = cells(body, True)  # the fluid lies outside the body
    pf, nf, wf = cells(far, False)  # and inside the far field
    groups = torch.cat(
        [torch.zeros(len(pb), dtype=torch.long), torch.ones(len(pf), dtype=torch.long)]
    )
    return torch.cat([pb, pf]), torch.cat([nb, nf]), torch.cat([wb, wf]), groups


def _three_conditions_3d(seed=0):
    """A 3D boundary of three conditions: a small body (condition 0)
    above a floor (condition 2) inside a large box (condition 1, the condition
    numbers out of the cells' order)."""
    body, nb, wb, _ = cloud(300, d=3, seed=seed, scale=(0.4, 0.2, 0.1))
    box, nx, wx, _ = cloud(200, d=3, seed=seed + 1, scale=(40.0, 25.0, 15.0))
    g = torch.Generator().manual_seed(seed + 2)
    floor = torch.cat(
        [
            (torch.rand(150, 2, generator=g, dtype=D) - 0.5) * 30,
            torch.full((150, 1), -1.5, dtype=D),
        ],
        -1,
    )
    nf = torch.tensor([0.0, 0.0, 1.0], dtype=D).expand(150, 3)
    wf = torch.rand(150, generator=g, dtype=D) + 0.5
    groups = torch.cat(
        [
            torch.zeros(300, dtype=torch.long),
            torch.ones(200, dtype=torch.long),
            torch.full((150,), 2, dtype=torch.long),
        ]
    )
    return (
        torch.cat([body, box + 3.0, floor]),
        torch.cat([nb, -nx, nf]),
        torch.cat([0.01 * wb, 50 * wx, wf]),
        groups,
    )


def _f32(pts, nrm, w):
    return pts.to(F), nrm.to(F), (w / w.sum()).to(F)


@pytest.mark.parametrize("dim", [2, 3])
def test_one_group_is_the_ungrouped_forest_bitwise(dim):
    """groups of one condition and groups=None build the same forest bit for bit
    (every field, every tree's tensors) and the same pair lists and counts."""
    pts, nrm, w = _f32(*cloud(400, d=dim, seed=3)[:3])
    q = (
        torch.randn(150, dim, generator=torch.Generator().manual_seed(4), dtype=D) * 3
    ).to(F)
    for theta in (0.5, 1.0):
        kw = dict(theta=theta)
        a = BoundaryForest.build(pts, w, nrm, None, **kw)
        b = BoundaryForest.build(pts, w, nrm, None, groups=torch.full((400,), 3), **kw)
        assert _differing(a, b) == []
        assert a.node_offset.shape[0] == 2
        assert torch.equal(a.group_origin, a.origin[None])
        assert a.frame_points(q).shape == (150, dim)
        for x, y in zip(point_pairs(a, q), point_pairs(b, q)):
            assert _equal(x, y)


@pytest.mark.parametrize("case", ["two_conditions_2d", "three_conditions_3d"])
def test_each_tree_holds_one_condition_about_its_centroid_and_lists_cover_every_cell_once(
    case,
):
    """The trees come in the conditions' order, one per condition, and each holds the
    cells of its condition, every point's list covers every cell once, and each
    condition's tree lives about its own centroid."""
    pts, nrm, w, groups = (
        _two_conditions() if case == "two_conditions_2d" else _three_conditions_3d()
    )
    n, d = pts.shape
    pts32, nrm32, w32 = _f32(pts, nrm, w)
    f = BoundaryForest.build(pts32, w32, nrm32, None, theta=1.0, groups=groups)
    ### One tree per condition, in the conditions' order.
    present = torch.unique(groups).tolist()
    tg = [int(groups[c[0]]) for c in _tree_cells(f)]
    assert tg == present
    for c, k in zip(_tree_cells(f), present):
        assert torch.equal(torch.sort(c).values, (groups == k).nonzero()[:, 0])
    for m in range(f.n_nodes):
        cells = f.cells[f.range_start[m] : f.range_start[m] + f.range_count[m]]
        assert groups[cells].unique().numel() == 1
    ### Every point's list covers every cell exactly once, as itself or in one node.
    g = torch.Generator().manual_seed(1)
    span = pts.abs().amax(0)
    q = torch.cat(
        [
            torch.randn(60, d, generator=g, dtype=D) * 0.6,  # near the body
            (torch.rand(60, d, generator=g, dtype=D) - 0.5)
            * 1.9
            * span,  # in the far field
        ]
    ).to(F)
    assert f.frame_points(q).shape == (len(present), 120, d)
    qi, si, _ = point_pairs(f, q)
    for p in range(q.shape[0]):
        s = si[qi == p]
        in_nodes, _ = node_cells(f, s[s >= n] - n)
        count = torch.bincount(torch.cat([s[s < n], in_nodes]), minlength=n)
        assert torch.equal(count, torch.ones(n, dtype=count.dtype))
    ### Each condition's tree lives about its own measure-weighted centroid.
    for i, k in enumerate(present):
        sel = (groups == k).nonzero().squeeze(-1)
        wk = w32[sel].double() / w32[sel].double().sum()
        assert torch.allclose(
            f.group_origin[i],
            (wk[:, None] * pts32[sel].double()).sum(0),
            rtol=1e-12,
            atol=1e-12,
        )
    ### The body's tree sit about the body, not about the whole boundary's centroid
    ### (several body sizes away).
    assert float((f.origin - f.group_origin[0]).norm()) > 4 * float(
        pts[groups == 0].abs().amax()
    )


def test_a_range_of_points_walks_as_among_all_of_them_with_groups():
    """walk_points_range and walk_pair_counts slice each group's coordinates of the
    points alike (query_chunks' walk)."""
    pts, nrm, w, groups = _two_conditions()
    pts32, nrm32, w32 = _f32(pts, nrm, w)
    q = (
        torch.randn(90, 2, generator=torch.Generator().manual_seed(2), dtype=D) * 3
    ).to(F)
    kw = dict(
        query_r=q[None],
        query_n=torch.nn.functional.normalize(q, dim=-1)[None],
        query_wall=q.norm(dim=-1)[None],
        boundary_r=pts32[None],
        boundary_n=nrm32[None],
        boundary_vecs=None,
        log_frac=torch.log(w32)[None],
        g_unit=torch.tensor([[[1.0, 0.0]]]),
        theta=1.0,
        eps=1e-12,
        conditions=groups[None],
    )
    whole = tree_read.tree_read_walk(**kw)
    lazy = tree_read.tree_read_walk(walk_points=False, **kw)
    qi, si, _ = whole.lists[0]
    assert torch.equal(
        tree_read.walk_pair_counts(lazy), torch.bincount(qi, minlength=90)
    )
    part = tree_read.walk_points_range(lazy, 30, 70)
    pq, ps, _ = part.lists[0]
    sel = (qi >= 30) & (qi < 70)
    assert torch.equal(pq + 30, qi[sel]) and torch.equal(ps, si[sel])


def _airfoil_model():
    torch.manual_seed(0)
    return ISLA(
        output_schema={"p": {"rank": 0}},
        boundary_schemas={"airfoil": {}, "freestream": {}},
        global_schema={"g": {"rank": 1}},
        interior=True,
        n_spatial_dims=2,
        hidden=32,
        n_layers=2,
        n_slices=8,
        n_boundary_tokens=150,
    ).eval()


def _airfoil_meshes(seed=0):
    pts, nrm, w, groups = _two_conditions(seed=seed)
    return {
        "airfoil": soup(pts[groups == 0], nrm[groups == 0], w[groups == 0]).to(F),
        "freestream": soup(pts[groups == 1], nrm[groups == 1], w[groups == 1]).to(F),
    }


def _queries():
    return points_mesh(
        (
            torch.randn(40, 2, generator=torch.Generator().manual_seed(3), dtype=D) * 2
        ).to(F)
    )


def test_the_model_reads_one_tree_per_condition(monkeypatch):
    """forward passes each kept token's declared condition to the forest, which builds
    one tree per condition."""
    m = _airfoil_model()
    seen = {}
    build = BoundaryForest.build

    def spy(*args, **kw):
        seen.update(kw)
        seen["forest"] = build(*args, **kw)
        return seen["forest"]

    monkeypatch.setattr(BoundaryForest, "build", spy)
    with torch.no_grad():
        m(
            boundary_meshes=_airfoil_meshes(),
            prediction_points=_queries(),
            global_data={"g": torch.tensor([1.0, 0.0])},
        )
    groups, forest = seen["groups"], seen["forest"]
    assert set(groups.tolist()) == {0, 1}
    assert forest.group_origin.shape[0] == 2
    for t, c in enumerate(_tree_cells(forest)):
        assert groups[c].unique().tolist() == [t]


def test_one_given_condition_of_two_builds_the_ungrouped_forest(monkeypatch):
    """A model of two conditions given one builds the forest of that boundary alone,
    bitwise the ungrouped one (an absent condition keeps its number)."""
    m = _airfoil_model()
    seen = []
    build = BoundaryForest.build

    def spy(*args, **kw):
        seen.append((args, kw, build(*args, **kw)))
        return seen[-1][2]

    monkeypatch.setattr(BoundaryForest, "build", spy)
    with torch.no_grad():
        m(
            boundary_meshes={"freestream": _airfoil_meshes()["freestream"]},
            prediction_points=_queries(),
            global_data={"g": torch.tensor([1.0, 0.0])},
        )
    args, kw, forest = seen[0]
    assert set(kw["groups"].tolist()) == {1}
    ### Rebuilt from the cells, not from the structure the model made with the groups.
    kw = {k: v for k, v in kw.items() if k not in ("groups", "structure")}
    assert _differing(forest, build(*args, **kw)) == []


def test_forward_is_finite_and_differentiable_with_two_conditions():
    """A float32 training step of the two-condition airfoil model is finite and gives
    every parameter a gradient."""
    m = _airfoil_model().train()
    out = m(
        boundary_meshes=_airfoil_meshes(),
        prediction_points=_queries(),
        global_data={"g": torch.tensor([1.0, 0.0])},
    )
    p = out.point_data["p"]
    assert torch.isfinite(p).all()
    p.square().mean().backward()
    assert not [n for n, x in m.named_parameters() if x.grad is None]
