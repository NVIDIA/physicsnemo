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

"""The boundary read's intrinsic forest (``BoundaryForest.build``): the forest's nodes
are the rule's, computed here in torch; its leaves and every point's list are the same
in every pose; it is reproducible and well formed; its walk is the box walk, certified
against float64 arithmetic; its splits do not depend on the read's angle."""

import ctypes
import itertools
import warnings

import pytest
import torch
import warp as wp

import physicsnemo.experimental.models.isla._tree_intrinsic as tree_intrinsic
from physicsnemo.experimental.models.isla import ISLA, _fallback
from physicsnemo.experimental.models.isla._tree_read import BoundaryForest
from physicsnemo.mesh.spatial._point_walk_warp import point_walk
from test.experimental.models.isla._forced import ran
from test.experimental.models.isla._kernel_cases import node_cells, point_pairs
from test.experimental.models.isla._marks import DEVICES, requires_cuda
from test.experimental.models.isla._meshes import (
    cloud,
    orthogonal,
    outputs,
    points_mesh,
    soup,
)

D = torch.float64
THETA = 1.0
LEAF = 4


def _case(n=1500, d=3, seed=3, device="cpu"):
    """A generic grouped boundary: an anisotropic cloud whose normals lean one way, in
    three groups."""
    pts, nrm, w, _ = cloud(n, d=d, seed=seed)
    lean = torch.zeros(d, dtype=D)
    lean[-1] = 1.5
    nrm = torch.nn.functional.normalize(nrm + lean, dim=-1)
    groups = torch.arange(n) % 3
    return [t.to(device) for t in (pts, nrm, w, groups)]


def _build(pts, nrm, w, groups, vecs=None, theta=THETA):
    return BoundaryForest.build(
        pts,
        w,
        nrm,
        vecs,
        theta=theta,
        leaf_size=LEAF,
        groups=groups,
    )


def _rule(pts, nrm, w, groups):
    """The rule in float64, node by node: every node's cells (a frozenset) with its
    measure, centroid, mean normal and sphere radius."""
    x, n, w = pts.double().cpu(), nrm.double().cpu(), w.double().cpu()
    stack = [torch.nonzero(groups.cpu() == k)[:, 0] for k in groups.unique().tolist()]
    nodes = {}
    while stack:
        c = stack.pop()
        ww = w[c]
        big_w = ww.sum()
        mu = (ww[:, None] * x[c]).sum(0) / big_w
        nb = (ww[:, None] * n[c]).sum(0) / big_w
        xc, nc = x[c] - mu, n[c] - nb
        nodes[frozenset(c.tolist())] = (big_w, mu, nb, xc.norm(dim=-1).max())
        if c.numel() <= LEAF:
            continue
        rho = ((ww * (xc * xc).sum(-1)).sum() / big_w).sqrt()
        y = torch.cat([xc, rho * nc], 1)
        cyy = (ww[:, None, None] * y[:, :, None] * y[:, None, :]).sum(0) / big_w
        right = y @ torch.linalg.eigh(cyy).eigenvectors[:, -1] > 0
        if bool(right.any()) and not bool(right.all()):
            stack += [c[~right], c[right]]
    return nodes


def _node_sets(f):
    cells, which = node_cells(f, torch.arange(f.n_nodes, device=f.cells.device))
    order = torch.argsort(which, stable=True)
    return [
        frozenset(c.tolist())
        for c in torch.split(cells[order].cpu(), f.range_count.cpu().tolist())
    ]


def _leaf_sets(f):
    return {
        frozenset(c.tolist())
        for c in torch.split(f.cells.cpu(), f.range_count[f.leaf_ids].cpu().tolist())
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("d", [2, 3])
def test_intrinsic_nodes_are_the_rules(device, d):
    """Every node holds the cells of a node of the rule (computed here in torch), and
    its measure, centroid, mean normal, sphere radius and diameter are that node's."""
    pts, nrm, w, groups = _case(1500, d=d, device=device)
    f = _build(pts, nrm, w, groups)
    rule = _rule(pts, nrm, w, groups)
    sets = _node_sets(f)
    assert len(sets) == len(rule) and set(sets) == set(rule)
    big_w, mu, nb, radius = (
        torch.stack(v).to(device) for v in zip(*(rule[s] for s in sets))
    )
    assert torch.allclose(f.measure, big_w, rtol=1e-12)
    assert torch.allclose(f.center, mu, rtol=0, atol=1e-12)
    assert torch.allclose(f.normal * f.normal_length[:, None], nb, rtol=0, atol=1e-12)
    ### The walk's table: each node's frame, its mean normal's direction first, and the
    ### box of its cells along it with its sphere, rounded outward to float32.
    bounds = _exact_bounds(f, pts, w)
    mu_t, frame, lo, hi, radius_t, d_eff = bounds
    table = f.box_walk["table"]
    tree = torch.repeat_interleave(torch.arange(3, device=device), f.node_offset.diff())
    mu3 = torch.nn.functional.pad(mu - f.group_origin[tree], (0, 3 - d))
    assert torch.allclose(mu_t, mu3, rtol=0, atol=1e-6)
    e0 = torch.nn.functional.normalize(torch.nn.functional.pad(nb, (0, 3 - d)), dim=-1)
    assert torch.allclose(frame[:, 0], e0, rtol=0, atol=1e-6)
    gram = frame @ frame.transpose(1, 2)
    nonzero = frame.norm(dim=-1) > 0
    eye = torch.diag_embed(nonzero.double())
    assert torch.allclose(gram, eye, rtol=0, atol=1e-6)
    assert bool((table[:, 18].double() >= radius * (1 - 1e-12) - 1e-12).all())
    assert torch.allclose(table[:, 12:15].double(), lo, rtol=0, atol=1e-5)
    assert torch.allclose(table[:, 15:18].double(), hi, rtol=0, atol=1e-5)
    fin = torch.isfinite(d_eff)
    assert torch.equal(fin, torch.isfinite(table[:, 19]))
    assert torch.allclose(table[fin, 19].double(), d_eff[fin], rtol=1e-6, atol=1e-12)


def test_the_torch_build_gives_the_warp_build_s_trees(monkeypatch):
    """The torch build (:func:`_build_reference`, the Warp build's fallback) on CPU: the
    Warp build's nodes (the rule's), each of the same cells with the same measure,
    centroid and mean normal to rounding."""
    pts, nrm, w, groups = _case(1500)
    want = _build(pts, nrm, w, groups)
    monkeypatch.setitem(_fallback._DISABLED, "intrinsic tree build", "forced")
    monkeypatch.setattr(tree_intrinsic, "_build_warp", None)  # never called
    got = _build(pts, nrm, w, groups)
    place = {s: i for i, s in enumerate(_node_sets(got))}
    assert len(place) == len(_node_sets(want))
    assert set(place) == set(_rule(pts, nrm, w, groups))
    same = torch.tensor([place[s] for s in _node_sets(want)])
    for a, b in ((got.measure, want.measure), (got.center, want.center)):
        assert torch.allclose(a[same], b, rtol=1e-12, atol=1e-12)
    assert torch.allclose(got.normal[same], want.normal, rtol=0, atol=1e-12)


def test_the_split_axes_are_float64_eigenvectors():
    """Every node's frame (float64, from the build) has e1 the position part, off e0,
    of the top eigenvector of the node's C_yy (computed here by eigh) to 1e-10 where
    the top two eigenvalues are apart and the position part is not small: a float32
    eigenvector would be good to about 1e-7 only."""
    pts, nrm, w, groups = _grouped(_case(900))
    perm, sizes, origin, (rows, stats, left, internal, (frames, lo, hi)) = _leaf1_build(
        pts, nrm, w, groups
    )
    rank = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes))
    x = pts[perm] - origin[rank]
    n, ww = nrm[perm], w[perm]
    checked, worst = 0, 0.0
    for m in range(rows.shape[1]):
        a, c = int(rows[0, m]), int(rows[1, m])
        if c < 3:
            continue
        wm = ww[a : a + c] / ww[a : a + c].sum()
        mu, nb = (
            (wm[:, None] * x[a : a + c]).sum(0),
            (wm[:, None] * n[a : a + c]).sum(0),
        )
        xc, nc = x[a : a + c] - mu, n[a : a + c] - nb
        rho = (wm * (xc * xc).sum(-1)).sum().sqrt()
        y = torch.cat([xc, rho * nc], 1)
        val, vec = torch.linalg.eigh(
            (wm[:, None, None] * y[:, :, None] * y[:, None, :]).sum(0)
        )
        e0 = nb / nb.norm()
        vx = vec[:3, -1]
        e1 = vx - (vx @ e0) * e0
        if (val[-1] - val[-2]) < 1e-2 * val[-1] or e1.norm() < 1e-2:
            continue
        e1 = e1 / e1.norm()
        got = frames[m, 3:6]
        worst = max(worst, float(torch.minimum((got - e1).norm(), (got + e1).norm())))
        checked += 1
    assert checked > 100 and worst < 1e-10


#: In a Warp module of its own: the 6 x 6 eigensolver is slow to compile, and the
#: other kernel of this file need not wait for it.
@wp.kernel(module="unique")
def _top_eigenvectors(
    a: wp.array(dtype=tree_intrinsic._mat66), u: wp.array(dtype=tree_intrinsic._vec6)
):
    i = wp.tid()
    u[i] = tree_intrinsic._top_eigenvector(a[i])


def _top(a, device):
    """The build's split axis (``_top_eigenvector``) of each 6 x 6 ``a``."""
    a = a.to(device).contiguous()
    u = torch.zeros(a.shape[0], 6, dtype=D, device=device)
    wp.launch(
        _top_eigenvectors,
        dim=a.shape[0],
        inputs=[wp.from_torch(a, dtype=tree_intrinsic._mat66)],
        outputs=[wp.from_torch(u, dtype=tree_intrinsic._vec6)],
        device=str(a.device),
    )
    return u.cpu()


@pytest.mark.slow  # compiles the eigensolver kernel above on each device
@pytest.mark.parametrize("device", DEVICES)
def test_a_node_of_one_normal_takes_its_float64_split_axis(device):
    """Four cells of one normal at integer places, about an integer mean: C_yy is
    their C_xx (the same bits on every host), its normal block zero. The Ritz vector
    of it has a Rayleigh quotient equal to the top eigenvalue to float64 rounding, so
    an inverse-iteration step from it meets an exact zero pivot (without Wilkinson's
    rule the axis is NaN, on the CPU and on CUDA); the axis is still eigh's to
    1e-14."""
    x = torch.tensor([[1, 4, 0], [2, 3, 0], [-3, 5, 0], [-4, -4, 0]], dtype=D)
    xc = x - x.mean(0)
    a = torch.zeros(1, 6, 6, dtype=D)
    a[0, :3, :3] = xc.T @ xc / 4
    ref = torch.linalg.eigh(a[0]).eigenvectors[:, -1]
    u = _top(a, device)[0]
    assert float(torch.minimum((u - ref).norm(), (u + ref).norm())) < 1e-14


@pytest.mark.slow  # compiles the eigensolver kernel above on each device
@pytest.mark.parametrize("device", DEVICES)
def test_near_tied_top_eigenvalues_are_told_apart_in_float64(device):
    """A C_yy whose top two eigenvalues, 1 and 1 - 2^-27, are a float64 apart but one
    float32: its split axis is the top eigenvector (cos 60 deg, sin 60 deg) in their
    plane, not the second, which a float32 eigenvector (here e_0, nearer the second)
    would lead to."""
    g, c, s = 2.0**-27, 0.5, 0.75**0.5
    a = torch.diag(
        torch.tensor([1 - g * s * s, 1 - g * c * c, 0.5, 0.25, 0.125, 0.0625], dtype=D)
    )
    a[0, 1] = a[1, 0] = g * c * s
    top = torch.tensor([c, s, 0, 0, 0, 0], dtype=D)
    u = _top(a[None], device)[0]
    assert float(torch.minimum((u - top).norm(), (u + top).norm())) < 1e-6


@pytest.mark.slow  # compiles the eigensolver kernel above on each device
@pytest.mark.parametrize("device", DEVICES)
def test_three_near_tied_top_eigenvalues_give_an_axis_in_their_eigenspace(device):
    """The limit: where the third eigenvalue too lies within float32's resolution of
    the top (all three within 2^-26 here), the split axis is a unit vector of the
    three's eigenspace, which float32 rounding picks, not their top eigenvector."""
    g = 2.0**-27
    a = torch.diag(torch.tensor([1.0, 1.0, 1.0, 0.25, 0.125, 0.0625], dtype=D))
    a[:3, :3] -= g * torch.tensor(
        [[1.0, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 1.0]], dtype=D
    )
    u = _top(a[None], device)[0]
    assert abs(float(u.norm()) - 1) < 1e-15 and float(u[3:].norm()) < 1e-12


@pytest.mark.slow  # compiles the eigensolver kernel above on each device
@pytest.mark.parametrize("device", DEVICES)
def test_the_split_axis_is_scale_free(device):
    """A rotated C_yy times 10^k has the same split axis to float64 rounding for
    every k in [-300, 300] (below a trace of about 6e-309, 1 / tr overflows)."""
    q = torch.linalg.qr(
        torch.randn(6, 6, generator=torch.Generator().manual_seed(1), dtype=D)
    )[0]
    a = q @ torch.diag(torch.tensor([3.0, 2.0, 1.0, 0.5, 0.2, 0.1], dtype=D)) @ q.T
    k = torch.arange(-300, 301, 20, dtype=D)
    u = _top(a * (10.0**k)[:, None, None], device)
    top = q[:, 0]
    assert (
        float(torch.minimum((u - top).norm(dim=1), (u + top).norm(dim=1)).max()) < 1e-14
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("improper", [False, True], ids=["rotation", "reflection"])
def test_intrinsic_leaves_are_the_same_in_every_pose(device, improper):
    """A rotated or reflected, translated and rescaled copy of the case (in float64, and
    its measures rescaled) has the same leaves: the rule reads no frame."""
    pts, nrm, w, groups = _case(device=device)
    f0 = _build(pts, nrm, w, groups)
    for seed in range(2):
        r = orthogonal(3, seed, improper).to(device)
        t = torch.tensor([3.0, -1.0, 7.0], dtype=D, device=device)
        f1 = _build(2.5 * pts @ r.T + t, nrm @ r.T, 6.25 * w, groups)
        assert _leaf_sets(f1) == _leaf_sets(f0)


@pytest.mark.parametrize("device", DEVICES)
def test_intrinsic_build_is_reproducible(device):
    """Two builds are bitwise the same, every field and level."""
    pts, nrm, w, groups = _case(device=device)
    a, b = (
        _build(pts.float(), nrm.float(), w.float(), groups),
        _build(pts.float(), nrm.float(), w.float(), groups),
    )
    for k, v in vars(a).items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(v, getattr(b, k)), k
    assert len(a.levels) == len(b.levels)
    assert all(
        torch.equal(u, v) for la, lb in zip(a.levels, b.levels) for u, v in zip(la, lb)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_intrinsic_forest_is_well_formed(device):
    """Every cell is in exactly one leaf, children tile their parents, each tree is a
    contiguous run of nodes from its root, the levels list the internal nodes deepest
    first, and the rank-1 means are the cells' measure-weighted means."""
    pts, nrm, w, groups = _case(900, device=device)
    vecs = torch.randn(
        pts.shape[0], 2, 3, dtype=D, generator=torch.Generator().manual_seed(1)
    ).to(device)
    f = _build(pts.float(), nrm.float(), w.float(), groups, vecs=vecs.float())
    n = f.n_cells
    assert torch.equal(torch.sort(f.cells).values, torch.arange(n, device=device))
    counts = f.range_count[f.leaf_ids]
    assert torch.equal(f.range_start[f.leaf_ids], torch.cumsum(counts, 0) - counts)
    assert torch.equal(
        f.position_leaf,
        torch.repeat_interleave(
            torch.arange(f.leaf_ids.shape[0], device=device), counts
        ),
    )
    inner = f.left >= 0
    left, right = f.left[inner], f.right[inner]
    assert torch.equal(f.range_start[left], f.range_start[inner])
    assert torch.equal(f.range_start[right], f.range_start[inner] + f.range_count[left])
    assert torch.equal(f.range_count[left] + f.range_count[right], f.range_count[inner])
    ### Trees: one per group, its root first, its nodes in a run.
    roots = f.node_offset[:-1]
    assert torch.equal(f.range_start[roots], torch.tensor([0, 300, 600], device=device))
    assert torch.equal(
        groups[f.cells[f.range_start[roots]]], torch.arange(3, device=device)
    )
    tree = torch.repeat_interleave(torch.arange(3, device=device), f.node_offset.diff())
    assert torch.equal(tree[left], tree[inner]) and bool(
        (left > torch.nonzero(inner)[:, 0]).all()
    )
    seen = torch.cat([lv[0] for lv in f.levels])
    assert torch.equal(torch.sort(seen).values, torch.nonzero(inner)[:, 0])
    for deeper, shallower in zip(f.levels, f.levels[1:]):
        assert bool(
            torch.isin(deeper[0], torch.cat([shallower[1], shallower[2]])).all()
        )
    ### The rank-1 means.
    cells, which = node_cells(f, torch.arange(f.n_nodes, device=device))
    wc = w.float().double()[cells]
    big_w = torch.zeros(f.n_nodes, dtype=D, device=device).index_add_(0, which, wc)
    means = torch.zeros(f.n_nodes, 6, dtype=D, device=device).index_add_(
        0, which, wc[:, None] * vecs.float().double()[cells].flatten(1)
    )
    assert torch.allclose(f.vecs.double().flatten(1), means / big_w[:, None], atol=1e-5)


def _queries(n=60, d=3, seed=7, device="cpu"):
    return cloud(n, d=d, seed=seed, scale=(4.0,) * d)[0].to(device)


def _exact_bounds(f, pts, w):
    """Per node, in float64 from its cells (in the trees' coordinates): the box of their
    offsets from the table's centre along the table's frame (cast to float64), the
    sphere radius about that centre, and D_eff = min(box diagonal, 2 R) / sqrt(1 - c^2 /
    theta^2) with the node's chord, R about the cells' measure-weighted centroid (the
    rule's): the exact bound the walk's certificate is for."""
    table = f.box_walk["table"].double()
    m = table.shape[0]
    mu, frame = table[:, :3], table[:, 3:12].view(m, 3, 3)
    tree = torch.repeat_interleave(
        torch.arange(f.node_offset.shape[0] - 1, device=pts.device),
        f.node_offset.diff(),
    )
    cells, which = node_cells(f, torch.arange(m, device=pts.device))
    x = pts.double()[cells] - f.group_origin[tree[which]]
    x = torch.nn.functional.pad(x, (0, 3 - x.shape[1]))
    off = x - mu[which]
    proj = torch.einsum("cd,ckd->ck", off, frame[which])
    lo = torch.full((m, 3), torch.inf, dtype=D, device=pts.device).index_reduce_(
        0, which, proj, "amin"
    )
    hi = torch.full((m, 3), -torch.inf, dtype=D, device=pts.device).index_reduce_(
        0, which, proj, "amax"
    )
    radius = torch.zeros(m, dtype=D, device=pts.device).index_reduce_(
        0, which, off.norm(dim=-1), "amax"
    )
    wc = w.double()[cells]
    big_w = torch.zeros(m, dtype=D, device=pts.device).index_add_(0, which, wc)
    mean = (
        torch.zeros(m, 3, dtype=D, device=pts.device).index_add_(
            0, which, wc[:, None] * x
        )
        / big_w[:, None]
    )
    rule_radius = torch.zeros(m, dtype=D, device=pts.device).index_reduce_(
        0, which, (x - mean[which]).norm(dim=-1), "amax"
    )
    fac = 1 - 2 * (1 - f.normal_length.double()) / THETA**2
    ### (a zero row of the frame leaves the box unbounded: its diagonal is infinite)
    diagonal = (hi - lo).norm(dim=-1)
    diagonal = torch.where((frame != 0).any(-1).all(-1), diagonal, torch.inf)
    diam = torch.minimum(diagonal, 2 * rule_radius)
    d_eff = torch.where(fac > 0, diam / fac.clamp_min(0).sqrt(), torch.inf)
    return mu, frame, lo, hi, radius, d_eff


def _diameters(f, pts):
    """Each node's true diameter, the largest distance between two of its cells."""
    cells, which = node_cells(f, torch.arange(f.n_nodes, device=pts.device))
    order = torch.argsort(which, stable=True)
    held = torch.split(cells[order], f.range_count.tolist())
    x = pts.double()
    return torch.stack([torch.cdist(x[h], x[h]).max() for h in held])


def _d_eff_bounds_the_diameter(f, pts):
    """Every node's table D_eff is at least its true diameter over sqrt(1 - c^2 /
    theta^2) (its chord's factor), up to float64 rounding."""
    fac = 1 - 2 * (1 - f.normal_length.double()) / THETA**2
    coherent = fac > 0
    d_eff = f.box_walk["table"][:, 19].double()
    want = _diameters(f, pts) / fac.clamp_min(0).sqrt()
    assert bool((d_eff[coherent] >= want[coherent] * (1 - 1e-12)).all())


def _exact_distance(p, nodes, bounds):
    """The exact lower bound on the distance from each point ``p`` (float64, trees'
    coordinates, padded to 3-D) to every cell of its node: the larger of the box's and
    the sphere's."""
    mu, frame, lo, hi, radius, _ = bounds
    d = p - mu[nodes]
    s = torch.einsum("pd,pkd->pk", d, frame[nodes])
    gap = torch.clamp(torch.maximum(s - hi[nodes], lo[nodes] - s), min=0).norm(dim=-1)
    return torch.maximum(gap, d.norm(dim=-1) - radius[nodes])


def _unmargined(p, nodes, table):
    """The walk's float32 test without its margin and its (1 + 4 u): the negative
    control of the certificate."""
    t = table[nodes]
    d = p.float() - t[:, :3]
    s = torch.einsum("pd,pkd->pk", d, t[:, 3:12].view(-1, 3, 3))
    g = torch.clamp(torch.maximum(s - t[:, 15:18], t[:, 12:15] - s), min=0)
    r = torch.maximum(g.square().sum(-1).sqrt(), d.norm(dim=-1) - t[:, 18])
    return THETA * r > t[:, 19]


def _lists(f, q):
    """Per point, the sorted cells and the sorted nodes of the forest's walk."""
    qi, si, _ = point_pairs(f, q)
    out = []
    for k in range(q.shape[0]):
        s = si[qi == k]
        out.append(
            (
                sorted(s[s < f.n_cells].tolist()),
                sorted((s[s >= f.n_cells] - f.n_cells).tolist()),
            )
        )
    return out


def test_a_node_whose_axis_has_no_position_part_takes_its_sphere_s_diameter():
    """Sixteen cells on a cube's corners, each corner with two normals tilted either way
    off z: the position and normal offsets are uncorrelated exactly, and the normals
    spread most (0.64 rho^2 against rho^2 / 3), so the root's split axis has no
    position part. Its frame then has zero rows
    (the slabs across them all of space) and its box no finite diagonal: its D is its
    sphere's 2 R, so D_eff bounds its cells' diameter over the chord's factor, as at
    every node of the tree (not the box's extent along its mean normal alone, zero)."""
    corners = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=D)
    pts = corners.repeat_interleave(2, 0)
    ny = torch.tensor([0.8, -0.8], dtype=D).repeat(8)
    nrm = torch.stack(
        [torch.zeros(16, dtype=D), ny, torch.full((16,), 0.6, dtype=D)], 1
    )
    w, groups = torch.ones(16, dtype=D), torch.zeros(16, dtype=torch.long)
    f = _build(pts, nrm, w, groups)
    frame = f.box_walk["table"][:, 3:12].view(-1, 3, 3)
    assert f.range_count[0] == 16 and f.left[0] >= 0
    assert bool((frame[0, 1:] == 0).all()) and bool(
        torch.isfinite(f.box_walk["table"][0, 19])
    )
    _d_eff_bounds_the_diameter(f, pts)


@pytest.mark.parametrize("device", DEVICES)
def test_a_node_frame_is_orthonormal_to_rounding_when_its_axis_nearly_lies_along_its_normal(
    device,
):
    """64 cells on a line at 1e-6 rad from their common normal (jittered off it by
    1e-9, in a generic pose): every node's split axis has its position part along the
    line, so ``e1`` is that part off ``e0``, a cancellation to a residual of sine
    ``s`` about 1e-6. Every multi-cell node's float64 frame ``E`` (rows ``e0``,
    ``e1``, ``e2``) then has ``|E E^T - I| <= 28 u`` entrywise, ``u = 2^-53``.

    The bound, to first order in ``u``: a normalization ``fl(v / fl(|v|))`` (a 3-term
    dot, a square root, a division) gives a norm ``1 + d``, ``|d| <= 3.5u``. A pass
    ``w = fl(e - fl(e.e0) e0)`` leaves ``|e0.w| <= 3u + 8u|e.e0| + u|w|``, so after
    the first pass and its normalization ``|e0.e1| <= 11u / s + u`` (about 1e-9), and
    after the second ``|e0.e1| <= 4u``. ``e2 = fl(e0 x e1)`` is off the exact cross
    product (orthogonal to both) by ``r`` with ``|r|_1 <= 3u + sqrt(3) u``, so
    ``|e0.e2|, |e1.e2| <= 5u`` and ``||e2|^2 - 1| <= 7u + 7u + 2|r|_1 <= 24u``. The
    test's own float64 products add ``3u``: every entry within ``27u``, and one ``u``
    for the second-order terms. One pass alone leaves ``|e0.e1|`` near ``u / s``,
    about 1e-10."""
    u = 2.0**-53
    g = torch.Generator().manual_seed(0)
    t = torch.arange(64, dtype=D)
    line = torch.stack([1e-6 * t, torch.zeros(64, dtype=D), t], 1)
    jitter = 1e-9 * torch.randn(64, 2, generator=g, dtype=D)
    r = orthogonal(3, 5)
    pts = (line + torch.cat([jitter, torch.zeros(64, 1, dtype=D)], 1)) @ r.T
    nrm = torch.tensor([[0.0, 0.0, 1.0]], dtype=D).expand(64, 3) @ r.T
    *_, (rows, *_, (frames, lo, hi)) = _leaf1_build(
        *(x.to(device) for x in (pts, nrm, torch.ones(64, dtype=D))),
        torch.zeros(64, dtype=torch.long, device=device),
    )
    e = frames[rows[1] > 1].view(-1, 3, 3).cpu()
    err = (e @ e.transpose(1, 2) - torch.eye(3, dtype=D)).abs().amax()
    assert e.shape[0] >= 32 and float(err) <= 28 * u, float(err)


def test_the_trees_do_not_depend_on_the_read_s_angle():
    """The forest at angles 0, 0.5, 1 and 2 has the same trees: the same cells in the
    same order, nodes, levels and walk tables bitwise but for each node's D_eff
    (column 19, the angle's admission), since the split weighs the normals by rho at
    every angle."""
    pts, nrm, w, groups = _grouped(_case(900))
    ref = _build(pts, nrm, w, groups, theta=THETA)
    for theta in (0.0, 0.5, 2.0):
        f = _build(pts, nrm, w, groups, theta=theta)
        for name in (
            "cells",
            "range_start",
            "range_count",
            "left",
            "node_offset",
            "measure",
            "center",
        ):
            assert torch.equal(getattr(f, name), getattr(ref, name)), name
        assert len(f.levels) == len(ref.levels)
        assert all(
            torch.equal(a, b)
            for la, lb in zip(f.levels, ref.levels)
            for a, b in zip(la, lb)
        )
        assert torch.equal(f.box_walk["table"][:, :19], ref.box_walk["table"][:, :19])


def test_at_angle_zero_every_point_reads_every_cell_exactly():
    """At theta 0 (the exact read) the walk admits no node: every point's list is
    every cell once, as itself, so every read over it is the brute-force sum over the
    cells."""
    pts, nrm, w, groups = _grouped(_case(900))
    q = _queries()
    qi, si, n_node = point_pairs(_build(pts, nrm, w, groups, theta=0.0), q)
    assert n_node == 0 and qi.shape[0] == q.shape[0] * 900
    assert torch.equal(torch.sort(qi * 900 + si).values, torch.arange(q.shape[0] * 900))


def test_every_node_s_d_eff_bounds_its_cells_diameter():
    """On the generic case's trees every coherent node's D_eff is at least its cells'
    diameter over the chord's factor."""
    pts, nrm, w, groups = _grouped(_case(900))
    _d_eff_bounds_the_diameter(_build(pts, nrm, w, groups), pts)


def test_a_node_of_zero_measure_is_zero_and_never_read():
    """A group whose cells all have zero measure: its root has a zero centre and mean
    normal (as the forest's means make them), does not split, and no point reads it
    as a cluster; the other groups' trees are those of the forest without it."""
    pts, nrm, w, groups = _case(900)
    f = _build(pts, nrm, torch.where(groups == 2, 0.0, w), groups)
    root = f.node_offset[2]
    assert f.measure[root] == 0 and f.left[root] < 0 and f.range_count[root] == 300
    assert bool((f.center[root] == 0).all() and f.normal_length[root] == 0)
    assert bool(torch.isfinite(f.center).all() and torch.isfinite(f.normal).all())
    qi, si, _ = point_pairs(f, _queries())
    assert not bool((si == f.n_cells + root).any())
    keep = groups != 2
    g = _build(pts[keep], nrm[keep], w[keep], groups[keep])
    assert torch.equal(f.range_count[: f.node_offset[2]], g.range_count)


@pytest.mark.parametrize(
    "device, walk",
    [
        ("cpu", "warp"),
        # the torch walk on CPU: the slow case (on CUDA it runs the same torch code)
        pytest.param("cpu", "reference", marks=pytest.mark.slow),
        *(
            pytest.param("cuda", w, marks=[pytest.mark.cuda, requires_cuda])
            for w in ("warp", "reference")
        ),
    ],
    ids=["cpu-warp", "cpu-reference", "cuda-warp", "cuda-reference"],
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("d", [3, 2])
def test_intrinsic_walk_is_the_box_walk_certified(
    device, dtype, d, walk, monkeypatch, request
):
    """Each point's list holds every cell exactly once, and every node it reads meets
    the exact test ``theta L > D_eff`` in float64, ``L`` the larger of the exact
    distances to the node's box (its cells along the table's frame) and its sphere:
    the float32 walk's margin certifies it, also at points placed within 2e-6 and 1e-7
    (relative) of nodes' thresholds along random directions, where the same test
    without the margin (computed here) reads nodes that fail it. The same for the
    torch walk (the fallback's reference), with TF32 matrix products allowed."""
    if walk == "reference":
        monkeypatch.setitem(_fallback._DISABLED, "intrinsic box walk", "the test")
        request.getfixturevalue("tf32_matmul")
    pts, nrm, w, groups = _case(900, d=d, device=device)
    pts, nrm, w = pts.to(dtype), nrm.to(dtype), w.to(dtype)
    q = _queries(d=d, device=device).to(dtype)
    f = _build(pts, nrm, w, groups)
    bounds = _exact_bounds(f, pts, w)
    d_eff = bounds[-1]
    tree = torch.repeat_interleave(torch.arange(3, device=device), f.node_offset.diff())

    def check(points):
        pf = f.frame_points(points)
        qi, si, _ = f.frame_pairs(pf)
        far = si >= f.n_cells
        nodes, at = si[far] - f.n_cells, qi[far]
        ### The exact point: the points' float64 coordinates less their tree's origin.
        p = points.double()[at] - f.group_origin[tree[nodes]]
        p = torch.nn.functional.pad(p, (0, 3 - p.shape[1]))
        assert nodes.numel() > 0
        assert bool((THETA * _exact_distance(p, nodes, bounds) > d_eff[nodes]).all())
        return qi, si

    qi, si = check(q)
    for k in range(q.shape[0]):
        s = si[qi == k]
        held, _ = node_cells(f, s[s >= f.n_cells] - f.n_cells)
        assert sorted(s[s < f.n_cells].tolist() + held.tolist()) == list(
            range(f.n_cells)
        ), k
    ### Points at the threshold of the exact test along random directions from nodes'
    ### centres, by bisection, then moved by 2e-6 and 1e-7 relative either way.
    g = torch.Generator().manual_seed(0)
    ok = torch.nonzero(torch.isfinite(d_eff))[:, 0]
    nodes = ok[torch.randint(len(ok), (3000,), generator=g).to(device)]
    unit = torch.nn.functional.normalize(
        torch.randn(3000, d, generator=g, dtype=D), dim=-1
    ).to(device)
    unit3 = torch.nn.functional.pad(unit, (0, 3 - d))
    mu = bounds[0]
    a, b = (
        torch.zeros(3000, dtype=D, device=device),
        torch.full((3000,), 1e3, dtype=D, device=device),
    )
    for _ in range(80):
        mid = (a + b) / 2
        far = (
            THETA * _exact_distance(mu[nodes] + mid[:, None] * unit3, nodes, bounds)
            > d_eff[nodes]
        )
        a, b = torch.where(far, a, mid), torch.where(far, mid, b)
    edge = torch.cat(
        [
            mu[nodes] + (b * f_)[:, None] * unit3
            for f_ in (1 - 2e-6, 1 - 1e-7, 1 + 1e-7, 1 + 2e-6)
        ]
    )
    at_nodes = nodes.repeat(4)
    world = (edge[:, :d] + f.group_origin[tree[at_nodes]]).float()
    check(world)
    ### The negative control: the unmargined float32 test at the same points reads nodes
    ### the exact test refuses.
    p32 = f.frame_points(world)
    p32 = p32[tree[at_nodes], torch.arange(at_nodes.shape[0], device=device)]
    p32 = torch.nn.functional.pad(p32.float(), (0, 3 - d))
    exact = world.double() - f.group_origin[tree[at_nodes]]
    exact = torch.nn.functional.pad(exact, (0, 3 - d))
    loose = _unmargined(p32, at_nodes, f.box_walk["table"])
    wrong = loose & ~(
        THETA * _exact_distance(exact, at_nodes, bounds) > d_eff[at_nodes]
    )
    assert int(wrong.sum()) > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("groups", [1, 3])
def test_the_walk_fills_its_lists_in_ranges_of_points_past_warp_s_array_limit(
    device, groups, monkeypatch
):
    """Where a list or the visit scratch would reach Warp's array limit (forced here to
    a fraction of the walk), the fill takes the points in consecutive ranges, each
    under it: the same lists, in the same order, as one range; a single point past the
    limit alone is refused."""
    pts, nrm, w, g = _case(900, device=device)
    f = _build(pts, nrm, w, g if groups > 1 else None)
    pf = f.frame_points(_queries(device=device))
    qi, si, n_node = f.frame_pairs(pf)
    per_point = torch.bincount(qi).max().item()
    limit = qi.numel() // 5
    assert per_point < limit and n_node > 0
    monkeypatch.setattr(tree_intrinsic, "WARP_MAX_ELEMENTS", limit)
    ranged = f.frame_pairs(pf)
    assert torch.equal(ranged[0], qi) and torch.equal(ranged[1], si)
    assert ranged[2] == n_node
    monkeypatch.setattr(tree_intrinsic, "WARP_MAX_ELEMENTS", 2)
    with pytest.raises(ValueError, match="of one point"):
        f.frame_pairs(pf)


def test_the_array_and_sort_limits_are_the_mesh_library_s():
    """ISLA's own Warp array and CUDA sort limits (the intrinsic trees' and the
    geometry's) equal those of the mesh library's cluster tree."""
    from physicsnemo.experimental.models.isla import _geometry
    from physicsnemo.mesh.spatial import cluster_tree

    assert tree_intrinsic.WARP_MAX_ELEMENTS == cluster_tree._WARP_MAX_ELEMENTS
    assert _geometry.WARP_MAX_ELEMENTS == cluster_tree._WARP_MAX_ELEMENTS
    assert tree_intrinsic.CUDA_SORT_MAX_ELEMENTS == cluster_tree._CUDA_SORT_MAX_ELEMENTS


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("theta", [0.0, 1.0])
def test_a_tree_deeper_than_the_walk_s_stack_takes_the_torch_walk(
    device, theta, monkeypatch
):
    """The Warp box walk holds a stack of ``_BOX_STACK`` nodes per point. A tree deeper
    than it (a line of cells whose measures grow by a fifth one by one) has the torch
    walk walk it: its lists and counts are the torch walk's, with one
    ISLAReferencePathWarning on CUDA."""
    n = 1000
    x = torch.arange(n, dtype=D, device=device)
    pts = torch.stack([x, torch.zeros_like(x)], 1)
    nrm = torch.tensor([[0.0, 1.0]], dtype=D, device=device).expand(n, 2).contiguous()
    f = BoundaryForest.build(
        pts, 1.2 ** (x - x.max()), nrm, None, theta=theta, leaf_size=LEAF
    )
    pf = f.frame_points(pts[::25] + torch.tensor([0.0, 0.1], dtype=D, device=device))
    monkeypatch.setattr(tree_intrinsic, "_DEEP_TREE_TOLD", set())
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", _fallback.ISLAReferencePathWarning)
        pairs, counts = f.frame_pairs(pf), f.frame_pairs(pf, count_only=True)
    told = [w for w in record if w.category is _fallback.ISLAReferencePathWarning]
    assert len(told) == (device == "cuda") and _fallback.enabled("intrinsic box walk")
    qi, si, n_node = tree_intrinsic._box_pairs_reference(
        f.box_walk, pf, theta, False, f.n_cells
    )
    assert (
        torch.equal(pairs[0], qi) and torch.equal(pairs[1], si) and pairs[2] == n_node
    )
    ref_counts = tree_intrinsic._box_pairs_reference(
        f.box_walk, pf, theta, True, f.n_cells
    )
    assert torch.equal(counts, ref_counts)
    assert torch.equal(counts, pairs[0].bincount(minlength=pf.shape[-2]))


@requires_cuda
def test_the_torch_walk_refuses_a_sort_past_torch_s_cuda_limit(monkeypatch):
    """The torch walk (the fallback's reference) raises a clear error on CUDA before a
    sort of as many entries as torch's CUDA sort refuses (forced here to a fraction of
    the walk's lists)."""
    pts, nrm, w, g = _case(900, device="cuda")
    f = _build(pts, nrm, w, g)
    pf = f.frame_points(_queries(device="cuda"))
    args = (f.box_walk, pf, f.theta, False, f.n_cells)
    qi, _, _ = tree_intrinsic._box_pairs_reference(*args)
    monkeypatch.setattr(tree_intrinsic, "CUDA_SORT_MAX_ELEMENTS", qi.numel() // 5)
    with pytest.raises(ValueError, match="cannot sort on CUDA"):
        tree_intrinsic._box_pairs_reference(*args)


@wp.kernel
def _box_children(
    nodes: wp.array(dtype=tree_intrinsic._BoxNode), out: wp.array2d(dtype=wp.int64)
):
    m = wp.tid()
    out[m, 0] = wp.int64(tree_intrinsic._box_left(nodes[m]))
    out[m, 1] = wp.int64(tree_intrinsic._box_right(nodes[m]))


@pytest.mark.parametrize("device", DEVICES)
def test_the_walk_reads_each_node_from_one_8_byte_aligned_record(device):
    """The box walk's node record is 88 bytes and 8-byte aligned, so its float32
    pairs load two at a time, and holds the node's row of the table and its
    children, from -1 to the largest int32."""
    rec = tree_intrinsic._BoxNode
    assert wp.types.type_size_in_bytes(rec) == 88
    # Warp's ctypes layout is internal: its alignment is checked where it exists.
    ctype = getattr(rec, "ctype", None)
    assert ctype is None or ctypes.alignment(ctype) == 8
    g = torch.Generator().manual_seed(0)
    walk = {
        "table": torch.randn(3, 20, generator=g).to(device),
        "left": torch.tensor([-1, 0, 2**31 - 2], device=device),
        "right": torch.tensor([-1, 1, 2**31 - 1], device=device),
    }
    buffer, nodes = tree_intrinsic._box_nodes(walk)
    assert torch.equal(buffer.view(torch.float32).view(3, 22)[:, 2:], walk["table"])
    out = torch.empty(3, 2, dtype=torch.int64, device=device)
    wp.launch(
        _box_children,
        dim=3,
        inputs=[nodes],
        outputs=[wp.from_torch(out)],
        device=str(device),
    )
    assert torch.equal(out, torch.stack([walk["left"], walk["right"]], 1))


@pytest.mark.parametrize("improper", [False, True], ids=["rotation", "reflection"])
def test_intrinsic_lists_are_the_same_in_every_pose(improper):
    """A rotated or reflected, translated and rescaled copy of the boundary and its
    points (float64, measures rescaled) gives every point the same cells and the same
    clusters (as sets of cells): the tree part of the read's equivariance. A node's
    number may change, since a split's sides follow its axis' sign."""
    pts, nrm, w, groups = _case(900)
    q = _queries()
    r = orthogonal(3, 5, improper)
    t = torch.tensor([3.0, -1.0, 7.0], dtype=D)

    def lists(f, q):
        sets = _node_sets(f)
        return [
            (near, sorted(sorted(sets[k]) for k in far)) for near, far in _lists(f, q)
        ]

    a = lists(_build(pts, nrm, w, groups), q)
    b = lists(
        _build(2.5 * pts @ r.T + t, nrm @ r.T, 6.25 * w, groups), 2.5 * q @ r.T + t
    )
    assert a == b and sum(len(far) for _, far in a) > 0


### The model's knob.
SPEC = dict(
    output_schema={"p": {"rank": 0}, "v": {"rank": 1}},
    boundary_schemas={"wall": {}},
    global_schema={"g": {"rank": 1}},
    interior=True,
    hidden=32,
    n_layers=2,
    n_slices=8,
)


def _model_case(device="cpu", dtype=torch.float32, n=600, nq=200):
    pts, nrm, w, drv = cloud(n, 3, seed=0)
    q = _queries(nq, seed=5)
    kw = dict(
        boundary_meshes={"wall": soup(pts, nrm, w).to(device, dtype)},
        prediction_points=points_mesh(q.to(device, dtype)),
        global_data={"g": drv.to(device, dtype)},
    )
    return kw


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("theta", [THETA, 0.0])
def test_model_reads_intrinsic_trees_forward_and_backward(device, theta):
    """The model builds the intrinsic forest over its tokens, and a training step's
    outputs and every parameter's gradient are finite, at the default angle and at
    the exact read's."""
    torch.manual_seed(0)
    m = ISLA(**SPEC, tree_read_theta=theta).to(device)
    built = tree_intrinsic.intrinsic_structure
    with ran(built) as r:
        out = outputs(m(**_model_case(device)))
    assert r.count(built) > 0
    sum(o.square().mean() for o in out.values()).backward()
    assert all(torch.isfinite(o).all() for o in out.values())
    grads = {k: p.grad for k, p in m.named_parameters()}
    assert not [k for k, g in grads.items() if g is None]
    assert all(torch.isfinite(g).all() for g in grads.values())


@pytest.mark.cuda
@requires_cuda
def test_auto_reads_intrinsic_trees_through_the_box_walk_and_the_fused_read():
    """On CUDA the read resolves to the fused read,
    and its forest is walked by the box walk on the device, never by the library's
    point walk."""
    m = ISLA(**SPEC).cuda()
    kw = _model_case("cuda")
    assert m._resolve_tree_read_kernel(kw["prediction_points"].points[None]) == "fused"
    with ran(tree_intrinsic.box_pairs, point_walk) as r, torch.no_grad():
        m(**kw)
    assert r.count(tree_intrinsic.box_pairs) > 0 and r.count(point_walk) == 0


# --------------------------------------------------------------------------- helpers
def _leaf1_build(pts, nrm, w, groups):
    """The read's build at leaf size 1 with its boxes (``_build``) over the cells in
    group order, each group about its measure-weighted centroid: the cells in build
    order, the groups' sizes and origins, and the build's tables."""
    sizes = torch.bincount(groups).tolist()
    bounds = [0, *torch.tensor(sizes).cumsum(0).tolist()]
    w64 = w.double()
    total = torch.zeros(len(sizes), dtype=D, device=pts.device).index_add(
        0, groups, w64
    )
    origin = (
        torch.zeros(len(sizes), pts.shape[1], dtype=D, device=pts.device).index_add(
            0, groups, w64[:, None] * pts.double()
        )
        / total[:, None]
    )
    pad = (0, 3 - pts.shape[1])
    x = torch.nn.functional.pad(pts.double() - origin[groups], pad).contiguous()
    n = torch.nn.functional.pad(nrm.double(), pad).contiguous()
    cell = torch.arange(pts.shape[0], dtype=torch.int32, device=pts.device)
    ### (the build works in its inputs' buffers: copies of the cells)
    perm, *build = tree_intrinsic._build(
        x, n, w64.clone(), cell, groups.int(), bounds, 1
    )
    return perm.long(), sizes, origin, build


def _grouped(case):
    """The case's cells in the order of their groups, as the model concatenates its
    conditions' cells."""
    order = torch.argsort(case[3], stable=True)
    return [t[order] for t in case]


def test_a_condition_kept_whole_with_cells_of_zero_measure_is_read():
    """A condition kept whole (every cell a token) with cells of zero measure is read,
    and a training step's outputs and gradients are finite."""
    torch.manual_seed(0)
    m = ISLA(**SPEC)
    pts, nrm, w, drv = cloud(600, 3, seed=0)
    w = torch.where(torch.arange(600) % 50 == 0, 0.0, w)
    kw = dict(
        boundary_meshes={"wall": soup(pts, nrm, w).to(torch.float32)},
        prediction_points=points_mesh(_queries(200, seed=5).float()),
        global_data={"g": drv.float()},
    )
    out = outputs(m(**kw))
    sum(o.square().mean() for o in out.values()).backward()
    assert all(torch.isfinite(o).all() for o in out.values())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
