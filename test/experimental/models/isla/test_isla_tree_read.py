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

"""Contract tests of the interior task's boundary read (``interior=True``).

Prediction points read every boundary cell after every block: a softmax over the
cells with the log measure fraction as bias, a learned kernel of the pair invariants
and a query-key match. The read walks a forest of Barnes-Hut trees over the boundary
cells (the intrinsic trees, one per condition: test_isla_tree_intrinsic.py tests
their rule and walk) once per prediction point, at the opening angle
``TREE_READ_THETA``.

At ``theta = 0`` (the model's ``tree_read_theta``, which these tests set) the read
takes every cell pair, so it must equal the brute-force all-pairs read kept in this
file, be invariant under similarity, refinement and a rescale of the measures, and
give the same outputs on CUDA as on CPU. Query independence holds exactly at every ``theta``: a point's
walk depends on the forest and the point alone. At a finite ``theta`` the read is an
approximation: the tests measure its error, and check that each point's pairs cover
the boundary measure exactly once. The forest is bitwise the same under bf16
autocast. Covariance under rigid motions is tested with the other model contracts,
in test_isla_dtt_contracts.py and test_isla_frame_free.py.

The read's output projection starts at zero, so most tests give every read parameter
a random value first.
"""

import copy
import logging
import math
import types
import warnings

import pytest
import torch

import physicsnemo.experimental.models.isla._tree_read as tree_read
import physicsnemo.experimental.models.isla.model as model_mod
from physicsnemo.experimental.models.isla import ISLA
from physicsnemo.experimental.models.isla._blocks import _cosine_logits
from physicsnemo.experimental.models.isla._tree_read import (
    KERNEL_READ_HEADS,
    KERNEL_READ_KEY,
    KERNEL_READ_WIDTH,
    TREE_READ_LEAF_SIZE,
    TREE_READ_THETA,
    BoundaryForest,
    _KernelBasis,
    _TreeKernelRead,
    kernel_geo_width,
    tree_pair_invariants,
)
from physicsnemo.experimental.models.isla._triton import HAS_TRITON
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.calculus.measure import EFFECTIVE_MEASURE_KEY
from test.experimental.models.isla._forced import ran
from test.experimental.models.isla._kernel_cases import (
    _basis_case,
    _basis_step,
    _read_case,
    _SinkRead,
    _to,
    _two_x,
    kernel_gelu,
    node_cells,
    pair_invariants,
    point_pairs,
    tree_read_pairs,
)
from test.experimental.models.isla._marks import (
    DEVICES,
    requires_cuda,
    requires_cuda_triton,
    requires_gluon,
)
from test.experimental.models.isla._meshes import (
    cloud,
    orthogonal,
    outputs,
    points_mesh,
    refine,
    same,
    soup,
    step_grads,
    transform,
)

PV = {"p": {"rank": 0}, "v": {"rank": 1}}
G = {"g": {"rank": 1}}
D = torch.float64


def _model(dim=3, theta=TREE_READ_THETA, randomize=True, seed=0, **kw):
    torch.manual_seed(seed)
    kw = {
        "hidden": 32,
        "n_layers": 2,
        "n_slices": 8,
        "boundary_schemas": {"wall": {}},
        **kw,
    }
    m = ISLA(
        output_schema=PV,
        global_schema=G,
        interior=True,
        n_spatial_dims=dim,
        tree_read_theta=theta,
        **kw,
    )
    if randomize:
        with torch.no_grad():
            for p in [*m.kernel_reads.parameters(), *m.kernel_basis.parameters()]:
                p.normal_(0.0, 0.3)
    return m


def _tree(dim=3, theta=0.0, **kw):
    """A float64 model in eval mode, its read at ``theta``."""
    return _model(dim, theta, **kw).double().eval()


def _exact_pairs(bnd, qry, q_wall, g_unit, conditions=None, shifts=None):
    """What the brute-force read needs of the tokens (one case), with the cells' log
    share shift of the per-condition quadrature (``None``: none)."""
    return {
        "bnd": bnd,
        "qry": qry,
        "q_wall": q_wall,
        "g_unit": g_unit,
        "log_shift": None if shifts is None else shifts[0],
    }


def _exact_read(model, read, h_b, h_q, tok, carried=False):
    r"""The boundary read of one block over every (point, cell) pair, written out
    densely: the invariants :math:`[r, \log r, \log(r / |d_q|), \hat\rho\cdot n_j,
    \hat\rho\cdot n_q, n_q\cdot n_j, \hat\rho\cdot g_k, n_j\cdot g_k, \hat\rho\cdot u,
    n_q\cdot u]`, the kernel basis, and a softmax over the
    cells of the kernel term, the query-key match and the log measure fraction. With
    ``carried`` (the last block's read) also each head's means, under the same
    weights, of the cells' positions, normals and vector channels:
    ``(update, means)``."""
    bnd, qry, wall, g = tok["bnd"], tok["qry"], tok["q_wall"][0], tok["g_unit"][0]
    nb = model._n_boundary_vecs
    y, n_j = bnd["r"][0], bnd["n_hat"][0]
    x, n_q = qry["r"][0], qry["n_hat"][0]
    rel = x[:, None] - y[None]
    dist = rel.norm(dim=-1)
    rho = rel / dist.clamp_min(1e-12)[..., None]
    nq_, nb_ = x.shape[0], y.shape[0]
    log_r = dist.clamp_min(1e-12).log()
    cols = [
        torch.stack(
            [
                dist,
                log_r,
                log_r - wall.clamp_min(1e-12).log()[:, None],
                (rho * n_j[None]).sum(-1),
                (rho * n_q[:, None]).sum(-1),
                (n_q[:, None] * n_j[None]).sum(-1),
            ],
            -1,
        ),
        torch.einsum("qnd,kd->qnk", rho, g),
        (n_j @ g.t())[None].expand(nq_, nb_, -1),
    ]
    if "vecs" in bnd.keys() and nb:
        u = bnd["vecs"][0][:, :nb]
        cols += [
            torch.einsum("qnd,npd->qnp", rho, u),
            torch.einsum("qd,npd->qnp", n_q, u),
        ]
    phi = model.kernel_basis(torch.cat(cols, -1))  # (Q, N, BASIS)
    nh, c, kc = (
        KERNEL_READ_HEADS,
        KERNEL_READ_WIDTH // KERNEL_READ_HEADS,
        KERNEL_READ_KEY,
    )
    hb = read.norm_b(h_b)
    v = read.value(hb).view(nb_, nh, c)
    k = read.key(hb).view(nb_, nh, kc)
    q = read.query(read.norm_q(h_q)).view(nq_, nh, kc)
    log_w = bnd["log_w"][0, :, 0]
    log_frac = log_w - torch.logsumexp(log_w, 0)
    if tok.get("log_shift") is not None:
        log_frac = log_frac + tok["log_shift"][0].to(log_frac.dtype)
    logit = phi @ read.kernel.weight.t() + torch.einsum(
        "qhc,nhc->qnh", q, k
    ) / math.sqrt(kc)
    att = torch.softmax(logit + log_frac[None, :, None], dim=1)
    delta = read.out(torch.einsum("qnh,nhc->qhc", att, v).reshape(nq_, nh * c))
    if not carried:
        return delta
    fixed = [y, n_j] + ([bnd["vecs"][0].flatten(1)] if "vecs" in bnd.keys() else [])
    return delta, torch.einsum("qnh,nm->qhm", att, torch.cat(fixed, -1))


def _with_exact_read(model):
    """A copy of ``model`` whose boundary read is :func:`_exact_read` (the reference),
    for a forward pass whose points run in one chunk: each block's sources are the
    boundary states, read with the tokens its forest is built from."""
    ref = copy.deepcopy(model)
    walk, query_tokens, tok = ref._tree_read_walk, ref._query_tokens, {}

    def spy(bnd, q_r, g_unit, conditions=None, structures=None, **kw):
        tok.update(bnd=bnd, g_unit=g_unit)
        return walk(
            bnd,
            q_r,
            g_unit,
            conditions=conditions,
            structures=structures,
            **kw,
        )

    def spy_tokens(*args):
        ### (the chunk's points with their geometry, as the read's walk takes them)
        q_tokens, q_wall = query_tokens(*args)
        tok.update(_exact_pairs(tok["bnd"], q_tokens, q_wall, tok["g_unit"]))
        return q_tokens, q_wall

    ref._tree_read_walk = spy
    ref._query_tokens = spy_tokens
    for read in ref.kernel_reads:
        read.sources = types.MethodType(
            lambda self, h_b, walk, compiled=False: h_b, read
        )
        read.read = types.MethodType(
            lambda self, h_b, h_q, pairs, compiled=False, carried=None: _exact_read(
                ref, self, h_b, h_q, tok, carried is not None
            ),
            read,
        )
    return ref


def _case(dim=3, n=300, nq=120, seed=0):
    pts, nrm, w, drv = cloud(n, d=dim, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    near = pts[: nq - 10] + 0.15 * torch.randn(nq - 10, dim, generator=g, dtype=D)
    far = 40.0 + torch.randn(10, dim, generator=g, dtype=D)
    q = torch.cat([near, far])
    return soup(pts, nrm, w), drv, q


def _sphere_case(n=4000, nq=200, seed=0):
    """A smooth boundary: a sphere of radius 2 with outward normals and areas, and
    points at radii 2.05 to 6 plus a few far away."""
    g = torch.Generator().manual_seed(seed)
    dirs = torch.nn.functional.normalize(
        torch.randn(n, 3, dtype=D, generator=g), dim=-1
    )
    pts, nrm = 2.0 * dirs, dirs
    w = torch.full((n,), 4 * math.pi * 4.0 / n, dtype=D)
    drv = torch.tensor([0.3, 1.0, 0.2], dtype=D)
    q_dirs = torch.nn.functional.normalize(
        torch.randn(nq, 3, dtype=D, generator=g), dim=-1
    )
    radii = torch.cat(
        [
            2.05 + 3.95 * torch.rand(nq - 10, dtype=D, generator=g),
            torch.full((10,), 40.0, dtype=D),
        ]
    )
    q = q_dirs * radii[:, None]
    return soup(pts, nrm, w), drv, q


def _run(m, mesh, drv, q):
    with torch.no_grad():
        return m(
            boundary_meshes={"wall": mesh},
            prediction_points=points_mesh(q),
            global_data={"g": drv},
        )


def _rows(out, idx):
    """Rows ``idx`` of an outputs mapping."""
    return {k: v[idx] for k, v in out.items()}


def _rel(a, b):
    return max(float((a[k] - b[k]).norm() / b[k].norm().clamp_min(1e-30)) for k in b)


@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "boundary_vectors"])
@pytest.mark.parametrize("dim", [3, 2])
def test_tree_read_at_theta_zero_is_the_exact_read(dim, vectors):
    """At theta 0 the forest read is the all-pairs read (the brute-force reference
    above), the vectors the last read carries to the head included (their
    coefficients given values), with and without rank-1 boundary inputs; at the
    model's angle it is not."""
    extra = {"boundary_schemas": {"wall": {"tr": {"rank": 1}}}} if vectors else {}
    tree = _tree(dim, 0.0, **extra)
    torch.nn.init.normal_(tree.head_read_carried.weight, 0.0, 0.1)
    assert (
        isinstance(tree.kernel_reads[0], _TreeKernelRead)
        and len(tree.kernel_reads) == 2
    )
    mesh, drv, q = _case(dim)
    if vectors:
        tr = torch.randn(
            mesh.n_cells, dim, generator=torch.Generator().manual_seed(5), dtype=D
        )
        mesh = mesh.with_data(
            cell_data={
                EFFECTIVE_MEASURE_KEY: mesh.cell_data[EFFECTIVE_MEASURE_KEY],
                "tr": tr,
            }
        )
    ref = outputs(_run(_with_exact_read(tree), mesh, drv, q))
    assert _rel(outputs(_run(tree, mesh, drv, q)), ref) < 1e-10
    tree.tree_read_theta = TREE_READ_THETA
    assert _rel(outputs(_run(tree, mesh, drv, q)), ref) > 1e-6


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0])
def test_tree_read_pairs_cover_the_boundary_measure_once(theta):
    """Every point's pair list (cells and nodes) represents the whole boundary measure
    exactly once, whatever theta; at theta = 0 there are no node pairs."""
    torch.manual_seed(0)
    pts, nrm, w, drv = cloud(500, d=3, seed=3)
    q, _, _, _ = cloud(150, d=3, seed=4, scale=(4.0, 4.0, 4.0))
    log_frac = torch.log(w / w.sum())[None]
    basis = _KernelBasis(kernel_geo_width(1, 0)).double()
    pairs = tree_read_pairs(
        basis,
        query_r=q[None],
        query_n=torch.nn.functional.normalize(q, dim=-1)[None],
        query_wall=torch.rand(1, 150, dtype=D) + 0.1,
        boundary_r=pts[None],
        boundary_n=nrm[None],
        boundary_vecs=None,
        log_frac=log_frac,
        g_unit=torch.nn.functional.normalize(drv, dim=-1)[None, None],
        theta=theta,
        eps=1e-12,
    )
    plan = pairs.plan
    mass = torch.zeros(plan.n_q, dtype=D).index_add(
        0, plan.qi, torch.exp(pairs.src_log_m[plan.bj.long()])
    )
    assert torch.allclose(mass, torch.ones(plan.n_q, dtype=D), atol=1e-12)
    assert pairs.basis.shape == (pairs.n_pairs, tree_read.KERNEL_READ_BASIS)
    assert pairs.basis.isfinite().all()
    if theta == 0.0:
        assert pairs.n_pairs_node == 0 and pairs.n_pairs == 150 * 500
    else:
        assert pairs.n_pairs_node > 0 and pairs.n_pairs < 150 * 500


def _node_cells(f, i):
    cells, _ = node_cells(f, torch.tensor([i]))
    return cells


def test_node_means_are_the_measure_weighted_means_of_every_node():
    """The scatter-and-sum-up node means equal the explicit weighted mean of each node's
    cells, and carry a gradient to the cells' rows but none to their weights, which they
    hold fixed as the nodes' measures are (and as the fused kernel does)."""
    pts, nrm, w, _ = cloud(300, d=3, seed=9)
    f = BoundaryForest.build(pts, w, nrm, None, theta=0.5, leaf_size=8, eps=1e-12)
    x = torch.randn(300, 4, 5, dtype=D, requires_grad=True)
    w = w.clone().requires_grad_(True)
    means = tree_read.node_means(x, f, w)
    assert means.shape == (f.n_nodes, 4, 5)
    for i in range(f.n_nodes):
        cells = _node_cells(f, i)
        ref = (x[cells] * w[cells, None, None]).sum(0) / w[cells].sum()
        assert torch.allclose(means[i], ref, atol=1e-5), i
    means.sum().backward()
    ### d(sum of all node means)/dx_j = w_j * sum over the nodes holding j of 1 / measure.
    ref = torch.zeros(300, dtype=D)
    for i in range(f.n_nodes):
        cells = _node_cells(f, i)
        ref[cells] += w[cells] / w[cells].sum()
    assert torch.allclose(x.grad, ref[:, None, None].expand_as(x), atol=1e-5)
    assert w.grad is None


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0])
def test_point_pairs_cover_every_cell_once(theta):
    """Each point's cells and nodes together hold every cell exactly once (the walk's
    admission test is test_isla_tree_intrinsic.py's); a point's list is the same
    whether it walks alone or with the others."""
    pts, nrm, w, _ = cloud(700, d=3, seed=6)
    q, _, _, _ = cloud(90, d=3, seed=7, scale=(3.0, 3.0, 3.0))
    f = BoundaryForest.build(pts, w, nrm, None, theta=theta)
    qi, si, n_node = point_pairs(f, q)
    n = f.n_cells
    assert torch.equal(qi, qi.sort().values)
    is_node = si >= n
    assert int(is_node.sum()) == n_node
    node = si[is_node] - n
    ### Coverage: a cell is counted through itself or through exactly one node.
    counts = torch.zeros(q.shape[0], n, dtype=torch.long)
    counts.index_put_(
        (qi[~is_node], si[~is_node]), torch.ones_like(qi[~is_node]), accumulate=True
    )
    cells, which = node_cells(f, node)
    counts.index_put_(
        (qi[is_node][which], cells), torch.ones_like(cells), accumulate=True
    )
    assert torch.equal(counts, torch.ones_like(counts))
    if theta == 0.0:
        assert n_node == 0
    ### Query independence of the list itself.
    qi_one, si_one, _ = point_pairs(f, q[17:18])
    assert torch.equal(torch.sort(si_one).values, torch.sort(si[qi == 17]).values)
    assert bool((qi_one == 0).all())


def _lattice_cells():
    """Cells on a product lattice with unit measures, ``(points, normals)`` in float64:
    the coordinates take uneven values per axis, and the normals are the six axis
    directions and the twelve directions at exactly 45 degrees between two axes, so a
    posed float32 copy has many near-ties for rounding to decide."""
    axes = [
        torch.tensor(v, dtype=D)
        for v in (
            [0.0, 0.29, 0.61, 1.07, 1.73, 2.03],
            [0.0, 0.37, 0.83, 1.01, 1.39],
            [0.0, 0.53, 0.79, 1.61],
        )
    ]
    pts = torch.cartesian_prod(*axes)
    eye = torch.eye(3, dtype=D)
    dirs = [s * eye[i] for i in range(3) for s in (1.0, -1.0)]
    dirs += [
        (s * eye[i] + t * eye[j]) / math.sqrt(2.0)
        for i, j in ((0, 1), (0, 2), (1, 2))
        for s in (1.0, -1.0)
        for t in (1.0, -1.0)
    ]
    nrm = torch.stack(dirs)[torch.arange(pts.shape[0]) % len(dirs)]
    return pts, nrm


def _lattice_queries():
    g = [
        torch.arange(-4, 13, dtype=D),
        torch.arange(-4, 10, dtype=D),
        torch.arange(-4, 11, dtype=D),
    ]
    return torch.cartesian_prod(*g) * 0.2713 + 0.0917


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])]
)
def test_forest_is_bitwise_the_same_under_bf16_autocast(device):
    """The forest is built and walked outside autocast in the inputs' precision: under
    bf16 autocast its lists, walk table, measures and virtual cells are bitwise those
    of the float32 build (a training forward reads the forest a float32 score
    reads)."""
    pts, nrm = _lattice_cells()
    R, t = orthogonal(3, 7, False), torch.tensor([1.5, -0.5, 3.0], dtype=D)
    pts, nrm = (pts @ R.T + t).float().to(device), (nrm @ R.T).float().to(device)
    q32, w = (
        (_lattice_queries() @ R.T + t).float().to(device),
        torch.ones(pts.shape[0], device=device),
    )

    def forest():
        f = BoundaryForest.build(pts, w, nrm, None, theta=TREE_READ_THETA)
        return f, point_pairs(f, q32)

    f0, l0 = forest()
    with torch.autocast(device, dtype=torch.bfloat16):
        f1, l1 = forest()
    assert l0[2] == l1[2] and torch.equal(l0[0], l1[0]) and torch.equal(l0[1], l1[1])
    for name in ("cells", "measure", "center", "normal"):
        a, b = getattr(f0, name), getattr(f1, name)
        assert a.dtype == b.dtype and torch.equal(a, b), name
    assert torch.equal(f0.box_walk["table"], f1.box_walk["table"])
    assert f1.center.dtype == torch.float32 and f1.measure.dtype == torch.float32


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0])
def test_tree_read_is_exactly_query_independent_at_every_theta(theta):
    """A prediction depends on its own point and the boundary only, whatever theta (a
    point's walk of the tree does not see the other points): alone, a prefix, permuted,
    the same rows to 1e-11."""
    tree = _tree(3, theta)
    mesh, drv, q = _case()
    full = outputs(_run(tree, mesh, drv, q))
    idx = torch.tensor([3, 50, 117])
    alone = outputs(_run(tree, mesh, drv, q[idx]))
    assert same(alone, _rows(full, idx), atol=1e-11)
    perm = torch.randperm(q.shape[0], generator=torch.Generator().manual_seed(5))
    permuted = outputs(_run(tree, mesh, drv, q[perm]))
    assert same(permuted, _rows(full, perm), atol=1e-11)
    half = q.shape[0] // 2
    prefix = outputs(_run(tree, mesh, drv, q[:half]))
    assert same(prefix, _rows(full, torch.arange(half)), atol=1e-11)


def test_tree_read_similarity_refinement_and_measure_scale_at_theta_zero():
    """At theta 0 the read is the exact read, so the outputs stay the same (to 1e-10)
    when the case is scaled by 2.5, refined (each cell as two half-measure copies) or
    given three times every cell's measure."""
    tree = _tree(3, 0.0)
    mesh, drv, q = _case()
    base = outputs(_run(tree, mesh, drv, q))
    k = 2.5
    scaled = outputs(_run(tree, transform(mesh, scale=k), drv, k * q))
    assert same(scaled, base, atol=1e-10)
    refined = outputs(_run(tree, refine(mesh), drv, q))
    assert same(refined, base, atol=1e-10)
    data = dict(mesh.cell_data.items())
    data[EFFECTIVE_MEASURE_KEY] = data[EFFECTIVE_MEASURE_KEY] * 3.0
    rescaled = outputs(_run(tree, mesh.with_data(cell_data=data), drv, q))
    assert same(rescaled, base, atol=1e-10)


#: The default read's deviation from the exact read (theta = 0), measured on CPU in
#: float64: the cloud case 1.67e-2 and refined 1.84e-2, the sphere 7.0e-2 both. The
#: bounds are about 1.4 times the larger of each pair.
@pytest.mark.parametrize(
    "case, seed, bound",
    [
        ("cloud", 0, 0.026),
        # sphere: the longest case
        pytest.param("sphere", 1, 0.098, marks=pytest.mark.slow),
    ],
)
def test_tree_read_at_the_default_theta_under_refinement_and_similarity(
    case, seed, bound
):
    """At the default opening angle the read is within a measured bound of the exact
    read, for the case and for its refinement (each cell as two half-measure copies,
    which the forest sees and the exact read does not). On the sphere, whose smooth
    normals make the nodes good far-field surrogates, the error at theta 0.25 is
    below the default's. Similar copies (lengths times 1e-6 and 1e6) give the same
    approximation to roundoff: the forest and the opening test use frame units only."""
    mesh, drv, q = (_case if case == "cloud" else _sphere_case)()
    exact = outputs(_run(_tree(3, 0.0, seed=seed), mesh, drv, q))
    tree = _tree(3, TREE_READ_THETA, seed=seed)
    base = outputs(_run(tree, mesh, drv, q))
    refined = outputs(_run(tree, refine(mesh), drv, q))
    assert _rel(base, exact) < bound, _rel(base, exact)
    assert _rel(refined, exact) < bound, _rel(refined, exact)
    if case == "sphere":
        tree.tree_read_theta = 0.25
        finer = outputs(_run(tree, mesh, drv, q))
        tree.tree_read_theta = TREE_READ_THETA
        assert _rel(finer, exact) < _rel(base, exact)
    for k in (1e-6, 1e6):
        scaled = outputs(_run(tree, transform(mesh, scale=k), drv, k * q))
        assert _rel(scaled, base) < 1e-12, (k, _rel(scaled, base))


@pytest.mark.parametrize("randomize", [False, True], ids=["initial", "random"])
def test_tree_read_every_parameter_receives_a_gradient(randomize):
    """Every parameter gets a finite gradient (as DDP needs), from the read's
    zero-initialized output projection too; with random read weights every read and
    basis parameter's gradient is nonzero."""
    m = _model(3, 0.5, randomize=randomize).double()
    mesh, drv, q = _case()
    out = m(
        boundary_meshes={"wall": mesh},
        prediction_points=points_mesh(q),
        global_data={"g": drv},
    )
    loss = sum(v.square().sum() for v in outputs(out).values())
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    if randomize:
        assert all(
            p.grad.abs().sum() > 0
            for n_, p in m.named_parameters()
            if n_.startswith("kernel_reads") or n_.startswith("kernel_basis")
        )


def _vertex_grad_forward(m, mesh, drv, q, autocast=False):
    """The outputs of a forward pass whose boundary vertices require a gradient, and
    that gradient of their sum."""
    pts = mesh.points.clone().requires_grad_(True)
    wall = Mesh(points=pts, cells=mesh.cells, cell_data=mesh.cell_data)
    with torch.autocast(q.device.type, dtype=torch.bfloat16, enabled=autocast):
        out = outputs(
            m(
                boundary_meshes={"wall": wall},
                prediction_points=points_mesh(q),
                global_data={"g": drv},
            )
        )
    (grad,) = torch.autograd.grad(sum(o.float().sum() for o in out.values()), pts)
    return {k: v.detach() for k, v in out.items()}, grad


def _within_rerun(a, b, b_again) -> bool:
    """``a`` equals ``b`` as a rerun of ``b`` does: bitwise where ``b`` repeats bitwise
    (``b_again`` is its rerun), else within rounding: four times the rerun's largest
    difference, and at least a thousand units in the last place of ``b``'s largest
    entry, since two reruns alone do not bound the spread of a third."""
    spread = (b - b_again).abs().max()
    if spread == 0:
        return torch.equal(a, b)
    ulp = torch.finfo(b.dtype).eps * b.abs().max()
    return bool((a - b).abs().max() <= torch.maximum(4 * spread, 1000 * ulp))


def _spies(calls):
    """Spies of ``_ClusterGeometry.apply`` and ``_NodeMeanWeights.apply`` that record
    each call's Function in ``calls``, by Function."""
    real = {
        f: f.apply for f in (tree_read._ClusterGeometry, tree_read._NodeMeanWeights)
    }

    def spy(fn):
        def apply(*args):
            calls.append(fn)
            return real[fn](*args)

        return apply

    return {f: spy(f) for f in real}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype, autocast, compiled",
    [
        (torch.float32, False, False),
        pytest.param(torch.float64, False, False, marks=pytest.mark.slow),
        (torch.float32, True, False),
        pytest.param(torch.float32, False, True, marks=pytest.mark.slow),
    ],
    ids=["float32", "float64", "bf16_autocast", "compiled_blocks"],
)
@pytest.mark.parametrize(
    "measures, theta",
    [
        (m, t)
        if (m, t) != ("geometric", 0.0) and t < 1
        # theta 1, and theta 0 with geometric measures (at theta 0 neither runs,
        # whatever the measures): the slow cases
        else pytest.param(m, t, marks=pytest.mark.slow)
        for t in (0.0, 0.5, 1.0)
        for m in ("effective", "geometric")
    ],
    ids=lambda v: str(v),
)
def test_virtual_cells_gradient_leaves_the_forward_bitwise_unchanged(
    measures, theta, dtype, autocast, compiled, device, monkeypatch
):
    """When the boundary's vertices require a gradient at ``theta > 0``, the read's
    virtual cells take their cells' gradient (``_ClusterGeometry``, called once per
    case), and so do the nodes' means of the cells' keys, values and carried vectors
    in the cells' weights (``_NodeMeanWeights``, once per block and once for the
    carried vectors). Both give the values as they are: the outputs are those of the
    read whose virtual cells and means take no such gradient, at ``theta`` 0.5 and 1,
    in float32, float64, bf16 autocast and with compiled blocks, and the vertex
    gradient changes. At ``theta = 0`` no cluster is read and neither runs: outputs
    and vertex gradient are the same. The cells' measures are either given
    (``EFFECTIVE_MEASURE_KEY``, so the weights take no gradient and the means' weights
    gradient never runs) or the cells' own, from the vertices. "The same" is measured against a rerun of the read without
    the gradient: bitwise where that rerun repeats bitwise (every CPU case, and float32
    and bf16 on CUDA), else within rounding as ``_within_rerun`` defines it (float64 on
    CUDA, whose forward does not repeat bitwise run to run, at ``theta = 0`` too)."""
    m = _model(3, theta, compile_blocks=compiled).to(device, dtype).eval()
    mesh, drv, q = _case()
    if measures == "geometric":
        mesh = Mesh(points=mesh.points, cells=mesh.cells)
    mesh, drv, q = mesh.to(device).to(dtype), drv.to(device, dtype), q.to(device, dtype)
    calls = []
    cells, means = tree_read._ClusterGeometry, tree_read._NodeMeanWeights
    spies = _spies(calls)

    def without_gradient(r, n, omega, forest, eps):
        return forest.center, forest.normal, forest.measure

    runs = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # the vertex gradient's CPU sums repeat on one thread
    try:
        for gradient in (True, False, False):
            with monkeypatch.context() as mp:
                mp.setattr(
                    cells, "apply", spies[cells] if gradient else without_gradient
                )
                mp.setattr(
                    means, "apply", spies[means] if gradient else lambda x, *_: x
                )
                runs.append(_vertex_grad_forward(m, mesh, drv, q, autocast))
    finally:
        torch.set_num_threads(threads)
    (out, grad), (out_base, grad_base), (out_again, grad_again) = runs
    assert m._n_carried > 0
    assert calls.count(cells) == (1 if theta > 0 else 0)
    live = theta > 0 and measures == "geometric"
    assert calls.count(means) == (len(m.blocks) + 1 if live else 0)
    assert out.keys() == out_base.keys() == out_again.keys()
    assert all(_within_rerun(out[k], out_base[k], out_again[k]) for k in out)
    assert torch.isfinite(grad).all()
    assert _within_rerun(grad, grad_base, grad_again) == (theta == 0.0)


@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "boundary_vectors"])
def test_virtual_cells_take_no_gradient_work_in_training(vectors, monkeypatch):
    """A training step (parameters requiring gradients, no boundary input requiring
    one) never builds the virtual cells' gradient nor the means' gradient in the
    cells' weights: neither ``_ClusterGeometry`` nor ``_NodeMeanWeights`` is called,
    and the walk reads the forest's own tensors, as the read did before, with and
    without a rank-1 boundary input (whose values require a gradient in training). A
    vertex-gradient call runs each: once per case, and once per block and for the
    carried vectors, plus once per case for the means of the rank-1 inputs."""
    calls = []
    cells, means = tree_read._ClusterGeometry, tree_read._NodeMeanWeights
    for fn, spy in _spies(calls).items():
        monkeypatch.setattr(fn, "apply", spy)
    extra = {"boundary_schemas": {"wall": {"tr": {"rank": 1}}}} if vectors else {}
    m = _model(3, TREE_READ_THETA, **extra).train()
    mesh, drv, q = _case()
    tr = torch.randn(
        mesh.n_cells, 3, generator=torch.Generator().manual_seed(5), dtype=D
    )
    ### The measures from the vertices.
    mesh = Mesh(
        points=mesh.points, cells=mesh.cells, cell_data={"tr": tr} if vectors else {}
    )
    mesh, drv, q = mesh.to(torch.float32), drv.float(), q.float()
    out = m(
        boundary_meshes={"wall": mesh},
        prediction_points=points_mesh(q),
        global_data={"g": drv},
    )
    sum(v.square().sum() for v in outputs(out).values()).backward()
    assert not calls
    assert all(p.grad is not None for p in m.parameters())
    _vertex_grad_forward(m, mesh, drv, q)
    assert calls.count(cells) == 1
    assert calls.count(means) == len(m.blocks) + 1 + int(vectors)


def test_tree_read_starts_as_no_update_and_is_live_everywhere():
    """With the zero-initialized output projection the read adds nothing (the model
    equals itself without the read); with trained-like weights it changes every
    point, the far ones included (there is no radius)."""
    mesh, drv, q = _case()
    for randomize in (False, True):
        m = _model(randomize=randomize).double().eval()
        no_read = copy.deepcopy(m)

        def nothing(self, kv, h_q, pairs, compiled=False, carried=None):
            """No update (and, of the last read, vectors of zeros)."""
            zero = torch.zeros_like(h_q)
            if carried is None:
                return zero
            return zero, h_q.new_zeros(len(h_q), KERNEL_READ_HEADS, carried.shape[1])

        for read in no_read.kernel_reads:
            read.read = types.MethodType(nothing, read)
        a, b = _run(m, mesh, drv, q), _run(no_read, mesh, drv, q)
        if not randomize:
            assert same(a, outputs(b), atol=1e-12, rtol=0)
        else:
            far = slice(q.shape[0] - 10, None)
            diff = (a.point_data["p"] - b.point_data["p"]).abs()
            assert bool((diff[far] > 1e-8).all()), diff[far]
            assert bool((diff > 1e-8).all())


def test_tree_pair_invariants_are_scale_free_and_the_near_wall_invariant():
    """The invariants: r / L, log(r / L) and log(r / |d_q|), which is zero at the
    point's nearest cell and positive elsewhere; a point on a cell centroid
    (d_q = 0) stays finite (the numerical floor)."""
    g = torch.Generator().manual_seed(0)
    y = torch.randn(50, 3, generator=g, dtype=D)
    n = torch.nn.functional.normalize(torch.randn(50, 3, generator=g, dtype=D), dim=-1)
    x = torch.cat([y[:1], torch.randn(20, 3, generator=g, dtype=D)])
    d = torch.cdist(x, y).min(-1).values
    nq = torch.nn.functional.normalize(x - y[torch.cdist(x, y).argmin(-1)], dim=-1)
    gu = torch.nn.functional.normalize(torch.randn(1, 3, generator=g, dtype=D), dim=-1)
    qi, si = (
        t.reshape(-1)
        for t in torch.meshgrid(torch.arange(21), torch.arange(50), indexing="ij")
    )

    def inv_at(k):
        geo = dict(
            query_r=k * x,
            query_n=nq,
            query_wall=k * d,
            src_r=k * y,
            src_n=n,
            src_vecs=None,
            g_unit=gu,
            eps=1e-12,
        )
        return tree_pair_invariants(qi, si, **geo).reshape(21, 50, -1)

    inv = inv_at(1.0)
    assert inv.shape == (21, 50, kernel_geo_width(1, 0)) and torch.isfinite(inv).all()
    r = torch.cdist(x, y)
    assert torch.allclose(inv[..., 0], r) and torch.allclose(inv[1:, :, 1], r[1:].log())
    near = inv[1:, :, 2]
    assert near.min() > -1e-12 and torch.allclose(
        near.min(-1).values, torch.zeros(20, dtype=D), atol=1e-12
    )
    assert torch.allclose(inv_at(3.1)[1:, :, 2:], inv[1:, :, 2:], atol=1e-12)


def test_tree_read_bf16_autocast_is_finite():
    """Under bf16 autocast the outputs and every gradient are finite, at points on a
    cell centroid (d_q = 0) too."""
    m = _model()
    mesh, drv, q = _case()
    q = torch.cat([q, mesh.cell_centroids[:2]])  # points on a cell centroid: d_q = 0
    f = lambda t: t.float()  # noqa: E731
    bm = {
        "wall": soup(
            f(mesh.cell_centroids),
            f(mesh.cell_normals),
            f(mesh.cell_data[EFFECTIVE_MEASURE_KEY]),
        )
    }
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(
            boundary_meshes=bm,
            prediction_points=points_mesh(f(q)),
            global_data={"g": f(drv)},
        )
    sum(o.float().sum() for o in outputs(out).values()).backward()
    assert all(torch.isfinite(o.float()).all() for o in outputs(out).values())
    assert all(
        torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
    )


@pytest.mark.slow  # 15 s on H100, 2 s with warm caches: compiled blocks
@pytest.mark.cuda
@requires_cuda_triton
def test_tree_read_cuda_fused_and_compiled_training_path():
    """The protocol's training path on CUDA: fused geometry kernel, compiled blocks,
    bf16 autocast. One training step is finite with every
    parameter's gradient present, the compiled forward matches the eager one to bf16
    roundoff, and the prediction stays query-independent (float32 roundoff)."""
    dev = "cuda"
    m_e = _model().to(dev)
    m_c = _model(compile_blocks=True).to(dev)
    m_c.load_state_dict(m_e.state_dict())
    mesh, drv, q = _case(n=600, nq=400)
    f = lambda t: t.float().to(dev)  # noqa: E731
    bm = {
        "wall": soup(
            mesh.cell_centroids.float(),
            mesh.cell_normals.float(),
            mesh.cell_data[EFFECTIVE_MEASURE_KEY].float(),
        ).to(dev)
    }
    pp = points_mesh(f(q))
    outs = []
    for m in (m_e, m_c):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = outputs(
                m(boundary_meshes=bm, prediction_points=pp, global_data={"g": f(drv)})
            )
        sum(o.float().square().mean() for o in out.values()).backward()
        assert all(torch.isfinite(o.float()).all() for o in out.values())
        missing = [n for n, p in m.named_parameters() if p.grad is None]
        assert not missing, missing
        outs.append(out)
    assert m_e._resolve_geo_kernel(bm["wall"].points[None]) == "fused"
    for k in outs[0]:
        a, b = outs[0][k].float(), outs[1][k].float()
        assert (a - b).norm() <= 3e-2 * a.norm() + 1e-6, k
    with torch.no_grad():
        full = outputs(
            m_e(boundary_meshes=bm, prediction_points=pp, global_data={"g": f(drv)})
        )
        part = outputs(
            m_e(
                boundary_meshes=bm,
                prediction_points=points_mesh(f(q[:50])),
                global_data={"g": f(drv)},
            )
        )
    assert all(
        torch.allclose(part[k], full[k][:50], atol=1e-4, rtol=1e-4) for k in part
    )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])],
)
def test_pair_plan_is_the_histogram_plan_and_builds_without_a_host_sync(device):
    """The plan's offsets and stable permutation equal a histogram of each index and a
    stable sort of the source indices, field by field and in dtype, for 64- and 32-bit
    indices, with points and sources that have no pairs (the last ones among them); on
    CUDA it builds without a host sync."""
    from physicsnemo.experimental.models.isla._segment_softmax import PairPlan

    g = torch.Generator().manual_seed(4)
    n_q, n_b = 300, 5000
    counts = torch.randint(0, 900, (n_q,), generator=g)
    counts[::7] = 0
    counts[-3:] = 0
    qi = torch.repeat_interleave(torch.arange(n_q), counts).to(device)
    bj = torch.randint(0, n_b - 40, (qi.shape[0],), generator=g).to(device)
    bj[: qi.shape[0] // 3] = 17  # one source read by a third of the pairs

    def offsets(idx, n):
        o = idx.new_zeros(n + 1)
        o[1:] = torch.cumsum(torch.bincount(idx, minlength=n), 0)
        return o

    for qi, bj in ((qi, bj), (qi.int(), bj.int())):
        perm = torch.argsort(bj, stable=True)
        ref = (offsets(qi, n_q), perm, offsets(bj, n_b), qi[perm])
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                plan = PairPlan.build(qi, bj, n_q, n_b)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        else:
            plan = PairPlan.build(qi, bj, n_q, n_b)
        got = (plan.q_offsets, plan.perm, plan.b_offsets, plan.qi_by_b)
        for name, a, b in zip(("q_offsets", "perm", "b_offsets", "qi_by_b"), got, ref):
            assert a.dtype == b.dtype and torch.equal(a, b), (name, qi.dtype)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_tree_read_cuda_matches_cpu_float64(theta, monkeypatch):
    """The float64 model on CUDA against CPU: both walk the forest to the same pair
    lists (every opening decision agrees), and the outputs agree to 1e-9, at
    theta = 0 (cells only) and at theta > 0, whose virtual cells' means are float64
    in a float64 model (node_means)."""
    import physicsnemo.experimental.models.isla.model as isla_model

    plans = []

    def capture(*args, **kwargs):
        pairs = tree_read.walk_range_pairs(*args, **kwargs)
        plans.append(set(zip(pairs.plan.qi.tolist(), pairs.plan.bj.tolist())))
        return pairs

    monkeypatch.setattr(isla_model, "walk_range_pairs", capture)
    tree = _tree(3, theta)
    mesh, drv, q = _sphere_case(n=1500, nq=120)
    cpu = outputs(_run(tree, mesh, drv, q))
    dev = torch.device("cuda")
    tree_c = tree.to(dev)
    gpu = outputs(_run(tree_c, mesh.to(dev), drv.to(dev), q.to(dev)))
    assert len(plans) == 2 and plans[0] == plans[1]  # the same opening decisions
    gpu = {k: v.cpu() for k, v in gpu.items()}
    assert same(gpu, cpu, atol=1e-9)


def test_tree_read_kernel_is_the_tree_reads_one_execution_attribute():
    """``_tree_read_kernel`` is an execution choice, not in the state dict: "auto" by
    default and "reference" both run the reference read on CPU, and any other name is
    refused."""
    m = _tree(3, 1.0)
    keys = list(m.state_dict())
    mesh, drv, q = _case(n=400, nq=60)
    assert m._tree_read_kernel == "auto"
    for mode in ("auto", "reference"):
        m._tree_read_kernel = mode
        _run(m, mesh, drv, q)
        assert m._resolve_tree_read_kernel(q) == "reference"
    assert list(m.state_dict()) == keys
    for bad in ("fused", "fast"):
        m._tree_read_kernel = bad
        with pytest.raises(ValueError, match="tree_read_kernel must be"):
            _run(m, mesh, drv, q)


def test_tree_read_kernel_resolves_to_the_reference_on_cpu(monkeypatch):
    """On CPU ``_tree_read_kernel="auto"`` resolves to the reference read. Forcing
    ``"fused"`` there (the resolver patched) keeps the reference read (the fused
    kernels need CUDA): outputs and every gradient bitwise equal to the reference's."""
    m = _model(3, 0.5).double()
    mesh, drv, q = _case()
    assert (
        m._tree_read_kernel == "auto" and m._resolve_tree_read_kernel(q) == "reference"
    )
    threads = torch.get_num_threads()
    ### Some CPU reductions are not run-to-run bitwise across threads.
    torch.set_num_threads(1)
    try:
        ref = step_grads(m, mesh, drv, q)
        monkeypatch.setattr(ISLA, "_resolve_tree_read_kernel", lambda self, p: "fused")
        with ran(tree_read.tree_read_walk, tree_read._chunked_basis_from_plan) as r:
            fused = step_grads(m, mesh, drv, q)
    finally:
        torch.set_num_threads(threads)
    ### The forced name reached the read (else the reference is compared with itself),
    ### and the pairs' basis still came from the plan.
    assert [c["kernel"] for c in r.calls(tree_read.tree_read_walk)] == ["fused"]
    assert r.count(tree_read._chunked_basis_from_plan) > 0
    for a, b in zip(ref, fused):
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
    ids=["fp32", "bf16", "fp16"],
)
def test_fused_kernel_read_matches_the_reference_read(dtype):
    """The fused read (kernel term inside the kernels) against the reference read fed
    ``basis @ W.T``, values and every gradient, on a ragged random plan with a point
    without pairs and one source read by half the pairs: in float32, bfloat16 and
    float16 (``_narrow``, as under float16 autocast) each is as close to the float64
    eager read as the reference is (the same rounding points, another summation
    order)."""
    from physicsnemo.experimental.models.isla._fused_read import (
        _narrow,
        fused_kernel_read,
        supported,
    )
    from physicsnemo.experimental.models.isla._segment_softmax import (
        PairPlan,
        _eager_segment_softmax_read,
        segment_softmax_read,
    )

    dev = torch.device("cuda")
    case = _read_case(4)

    def run(kind, device, dt):
        plan = PairPlan.build(
            case.qi.to(device), case.bj.to(device), case.n_q, case.n_b
        )
        b, w, q, k, v = ins = [
            t.detach().clone().to(device, dt).requires_grad_(True) for t in case.leaves
        ]
        lm = case.logm.to(device, torch.float32 if dt != D else D)
        if kind == "fused":
            assert supported(b, q, k, v) and _narrow(b) == (dt != torch.float32)
            out = fused_kernel_read(b, w, lm, q, k, v, plan, 0.5)
        elif kind == "reference":
            out = segment_softmax_read(
                b @ w.t(), lm[plan.bj.long()], q, k, v, plan, 0.5
            )
        else:
            out = _eager_segment_softmax_read(
                b @ w.t(), lm[plan.bj.long()], q, k, v, plan, 0.5
            )
        (out.double() * case.out_grad.to(device)).sum().backward()
        return [out.detach().double().cpu()] + [t.grad.double().cpu() for t in ins]

    exact = run("eager", "cpu", D)
    fused, ref = run("fused", dev, dtype), run("reference", dev, dtype)
    rows = case.counts > 0
    floor = 1e-6 if dtype == torch.float32 else 1e-3
    for name, a, b, e in zip(("out", "basis", "w", "q", "k", "v"), fused, ref, exact):
        if name == "out":
            a, b, e = a[rows], b[rows], e[rows]
        scale = e.abs().max()
        d_fused, d_ref = (a - e).abs().max() / scale, (b - e).abs().max() / scale
        assert d_fused <= 2 * d_ref + floor, name


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize(
    "autocast",
    # bf16 autocast: the slow case (the fused basis and read meet their bounds in
    # bf16 in their own tests below)
    [False, pytest.param(True, marks=pytest.mark.slow)],
    ids=["fp32", "bf16_autocast"],
)
def test_tree_read_fused_matches_the_reference_on_cuda(autocast):
    """The model on CUDA reads through the fused read by default; one training step's
    outputs and every parameter's gradient are as close to the CPU float64 model's as
    the reference read's are (float32, and bf16 autocast)."""
    m = _model(3, 0.5)
    mesh, drv, q = _sphere_case(n=1500, nq=200)
    exact = step_grads(copy.deepcopy(m).double(), mesh, drv, q)
    dev = torch.device("cuda")
    m = m.to(dev).float()
    mesh_c = mesh.to(dev).apply(lambda t: t.float() if t.is_floating_point() else t)
    args = (mesh_c, drv.to(dev).float(), q.to(dev).float())
    assert m._resolve_tree_read_kernel(args[2]) == "fused"
    fused = step_grads(m, *args, autocast=autocast)
    m._tree_read_kernel = "reference"
    ref = step_grads(m, *args, autocast=autocast)
    floor = 1e-6 if not autocast else 1e-3
    for a, b, e in zip(fused, ref, exact):
        groups = {k.split(".")[0] for k in e}
        for grp in groups:
            keys = [k for k in e if k.split(".")[0] == grp]
            scale = max(float(e[k].abs().max()) for k in keys)
            d_fused = max(float((a[k] - e[k]).abs().max()) for k in keys) / scale
            d_ref = max(float((b[k] - e[k]).abs().max()) for k in keys) / scale
            assert d_fused <= 2 * d_ref + floor, grp
            if a is fused[0] and not autocast:
                assert d_fused < 1e-3, grp  # the outputs, against float64


@pytest.mark.cuda
@requires_cuda_triton
def test_fused_reads_sum_their_basis_gradients_as_autograd_does():
    """Fused reads of one basis that share its sink sum their basis gradients in place
    bitwise as autograd sums them when each read passes its own (bfloat16, the
    running sum rounded after every read), and the step leaves no memory behind."""
    from physicsnemo.experimental.models.isla._fused_read import (
        _plan_source_items,
        basis_sink,
        fused_kernel_read,
    )
    from physicsnemo.experimental.models.isla._segment_softmax import PairPlan

    dev, bf = torch.device("cuda"), torch.bfloat16
    g = torch.Generator(device=dev).manual_seed(5)
    n_q, n_b, h, kc, c, f = 300, 400, 8, 4, 8, 16
    counts = torch.randint(1, 600, (n_q,), generator=g, device=dev)
    qi = torch.repeat_interleave(torch.arange(n_q, device=dev), counts)
    bj = torch.randint(0, n_b, (qi.shape[0],), generator=g, device=dev)
    plan = PairPlan.build(qi, bj, n_q, n_b)
    logm = -8 * torch.rand(n_b, generator=g, device=dev)
    reads = [
        [
            torch.randn(*s, generator=g, device=dev).to(bf)
            for s in ((h, f), (n_q, h, kc), (n_b, h, kc), (n_b, h, c))
        ]
        for _ in range(3)
    ]
    basis0 = torch.randn(qi.shape[0], f, generator=g, device=dev).to(bf)
    _plan_source_items(plan)  # the plan keeps its by-source work items for every block
    base = torch.cuda.memory_allocated()
    grads = []
    for shared in (True, False):
        basis = basis0.clone().requires_grad_(True)
        sink = basis_sink(basis) if shared else None
        out = sum(
            fused_kernel_read(basis, *r[:1], logm, *r[1:], plan, 0.5, sink=sink)
            for r in reads
        )
        out.square().sum().backward()
        grads.append(basis.grad)
        del basis, sink, out
    assert torch.equal(grads[0], grads[1])
    del grads
    assert torch.cuda.memory_allocated() == base


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize(
    "dtype, m, carried_grad",
    [
        (torch.float32, 9, True),
        pytest.param(torch.bfloat16, 9, True, marks=pytest.mark.slow),
        pytest.param(torch.float32, 6, False, marks=pytest.mark.slow),
        (torch.bfloat16, 6, False),
        (torch.float32, 4, False),
        pytest.param(torch.bfloat16, 4, False, marks=pytest.mark.slow),
    ],
    # each m in one dtype: the routine cases
    ids=["fp32-m9", "bf16-m9", "fp32-m6", "bf16-m6", "fp32-m4", "bf16-m4"],
)
def test_fused_kernel_read_with_carried_values_matches_the_wide_read(
    m, carried_grad, dtype
):
    """The fused read with ``carried`` against the read of one table of values (the
    learned values, then the carried ones for every head, in float32, with zeros to the
    power of two that the fused read takes without ``carried``): its learned output
    (rounded to the learned values' dtype, as the model's output projection rounds it),
    the carried means and every gradient. The two are the same function in another
    summation order, so they agree to a tolerance, not bit for bit: each tensor within
    1e-5 of the wide read's largest magnitude in float32 and within 2e-2 in bfloat16 (a
    few values round to the neighbouring bfloat16), and no farther from the float64
    eager read than twice the wide read's error plus a floor (1e-6, bfloat16 1e-3).
    ``m`` 9 (r, n and one vector channel, which takes a gradient), 6 (geometry only, no
    gradient) and 4 (two dimensions: a power of two, so no carried channel is
    masked)."""
    from physicsnemo.experimental.models.isla._fused_read import (
        fused_kernel_read,
        supported,
    )
    from physicsnemo.experimental.models.isla._segment_softmax import (
        PairPlan,
        _eager_segment_softmax_read,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(7)
    n_q, n_b, h, kc, cl, f = 300, 400, 8, 4, 8, 16
    counts = torch.randint(1, 600, (n_q,), generator=g, device=dev)
    counts[5] = 0  # a point without pairs
    qi = torch.repeat_interleave(torch.arange(n_q, device=dev), counts)
    bj = torch.randint(0, n_b, (qi.shape[0],), generator=g, device=dev)
    bj[::2] = 3  # one source read by half the pairs: several by-source chunks
    leaves0 = [
        torch.randn(*s, generator=g, device=dev)
        for s in ((qi.shape[0], f), (h, f), (n_q, h, kc), (n_b, h * (kc + cl)))
    ]
    leaves0 += [-8 * torch.rand(n_b, generator=g, device=dev)]
    leaves0 += [torch.randn(n_b, m, generator=g, device=dev)]
    grad_out = torch.randn(n_q, h, cl, generator=g, device=dev)
    grad_means = torch.randn(n_q, h, m, generator=g, device=dev)

    def run(kind, device, dt):
        plan = PairPlan.build(qi.to(device), bj.to(device), n_q, n_b)
        basis, w, q, kv, logm, carried = leaves = [
            t.to(device, D if dt == D else (torch.float32 if i >= 4 else dt)).clone()
            for i, t in enumerate(leaves0)
        ]
        for t in leaves[:-1] + ([carried] if carried_grad else []):
            t.requires_grad_(True)
        k = kv[:, : h * kc].reshape(-1, h, kc)
        v = kv[:, h * kc :].reshape(-1, h, cl)
        if kind == "split":
            assert supported(basis, q, k, v, carried)
            out, means = fused_kernel_read(
                basis, w, logm, q, k, v, plan, 0.5, out_dtype=dt, carried=carried
            )
        else:
            pad = carried.new_zeros(n_b, (1 << (cl + m - 1).bit_length()) - cl - m)
            wide = torch.cat(
                [v, torch.cat([carried, pad], dim=1)[:, None].expand(-1, h, -1)], dim=-1
            )
            if kind == "wide":
                read = fused_kernel_read(basis, w, logm, q, k, wide, plan, 0.5)
            else:
                read = _eager_segment_softmax_read(
                    basis @ w.t(), logm[plan.bj.long()], q, k, wide, plan, 0.5
                )
            out, means = read[..., :cl].to(dt), read[..., cl : cl + m]
        loss = (out.double() * grad_out.to(device)).sum()
        (loss + (means.double() * grad_means.to(device)).sum()).backward()
        return [out.detach().double().cpu(), means.detach().double().cpu()] + [
            t.grad.double().cpu() for t in leaves if t.requires_grad
        ]

    exact = run("eager", "cpu", D)
    split, wide = run("split", dev, dtype), run("wide", dev, dtype)
    assert len(split) == len(wide) == len(exact) == 7 + carried_grad
    rows = counts.cpu() > 0
    floor, bound = (1e-6, 1e-5) if dtype == torch.float32 else (1e-3, 2e-2)
    for i, (a, b, e) in enumerate(zip(split, wide, exact)):
        if i < 2:
            a, b, e = a[rows], b[rows], e[rows]
        scale = e.abs().max()
        d_split, d_wide = (a - e).abs().max() / scale, (b - e).abs().max() / scale
        assert d_split <= 2 * d_wide + floor, i
        apart = float((a - b).abs().max() / b.abs().max())
        assert apart <= bound, (i, apart)


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("m", [0, 9], ids=["plain", "carried"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_kernel_read_on_short_and_ragged_points(dtype, m):
    """Points of 0 to 70 pairs (fewer pairs than a tile has slots, partial tiles,
    lengths that are no multiple of a tile) and a source of log measure -inf (read
    beside finite ones): the fused read, with and without carried values, is as close
    to the float64 eager read as the reference read is, every output and gradient
    (the log measures' included: zero at the -inf source); and with the keys and
    values as views of one table (the model's layout) it is bitwise the read of their
    copies."""
    from physicsnemo.experimental.models.isla._fused_read import fused_kernel_read
    from physicsnemo.experimental.models.isla._segment_softmax import (
        PairPlan,
        _eager_segment_softmax_read,
        segment_softmax_read,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(11)
    n_b, h, kc, cl, f = 50, 8, 4, 8, 16
    counts = torch.arange(71, device=dev)
    n_q = counts.shape[0]
    qi = torch.repeat_interleave(torch.arange(n_q, device=dev), counts)
    bj = torch.randint(0, n_b - 1, (qi.shape[0],), generator=g, device=dev)
    bj = bj + (bj >= 7).long()  # no pair reads source 7 ...
    first = torch.cumsum(counts, 0) - counts
    bj[(first + 1)[counts >= 2]] = 7  # ... but the second of every longer point
    logm = -4 * torch.rand(n_b, generator=g, device=dev)
    logm[7] = float("-inf")
    leaves0 = [
        torch.randn(*s, generator=g, device=dev)
        for s in ((qi.shape[0], f), (h, f), (n_q, h, kc), (n_b, h * (kc + cl)))
    ]
    carried = torch.randn(n_b, m, generator=g, device=dev) if m else None
    grad_out = torch.randn(n_q, h, cl, generator=g, device=dev)
    grad_means = torch.randn(n_q, h, max(m, 1), generator=g, device=dev)[..., :m]

    def run(kind, device, dt):
        plan = PairPlan.build(qi.to(device), bj.to(device), n_q, n_b)
        basis, w, q, kv = leaves = [
            t.to(device, dt).clone().requires_grad_(True) for t in leaves0
        ]
        lm = logm.to(device, D if dt == D else torch.float32, copy=True)
        lm.requires_grad_(True)
        car = (
            None
            if carried is None
            else carried.to(device, D if dt == D else torch.float32)
        )
        k = kv[:, : h * kc].reshape(-1, h, kc)
        v = kv[:, h * kc :].reshape(-1, h, cl)
        if kind in ("fused", "copies"):
            if kind == "copies":
                k, v = k.contiguous(), v.contiguous()
            read = fused_kernel_read(basis, w, lm, q, k, v, plan, 0.5, carried=car)
            out, means = read if m else (read, None)
        else:
            vv = (
                v
                if not m
                else torch.cat([v.to(car.dtype), car[:, None].expand(-1, h, -1)], -1)
            )
            fn = (
                segment_softmax_read
                if kind == "reference"
                else _eager_segment_softmax_read
            )
            read = fn(basis @ w.t(), lm[plan.bj.long()], q, k, vv, plan, 0.5)
            out, means = read[..., :cl], (read[..., cl:] if m else None)
        loss = (out.double() * grad_out.to(device)).sum()
        if m:
            loss = loss + (means.double() * grad_means.to(device)).sum()
        loss.backward()
        res = [out.detach().double().cpu()] + (
            [means.detach().double().cpu()] if m else []
        )
        return res + [t.grad.double().cpu() for t in leaves + [lm]]

    exact = run("eager", "cpu", D)
    assert exact[-1][7] == 0  # the -inf source's log-measure gradient
    fused, ref = run("fused", dev, dtype), run("reference", dev, dtype)
    rows = counts.cpu() > 0
    floor = 1e-6 if dtype == torch.float32 else 1e-3
    for i, (a, b, e) in enumerate(zip(fused, ref, exact)):
        assert torch.isfinite(a).all(), i
        if i < 1 + bool(m):
            a, b, e = a[rows], b[rows], e[rows]
        scale = e.abs().max()
        d_fused, d_ref = (a - e).abs().max() / scale, (b - e).abs().max() / scale
        assert d_fused <= 2 * d_ref + floor, i
    for a, b in zip(fused, run("copies", dev, dtype)):
        assert torch.equal(a, b)


def _int32_plan_past(limit, tail, per=1024, n_b=4096):
    """A plan of int32 indices (so int32 offsets, as ``PairPlan.build`` gives) over
    ``n_b`` sources, ``per`` pairs per point, whose last ``tail`` points' pairs start at
    ``limit``: their indices, the point count and the plan's maker."""
    from physicsnemo.experimental.models.isla._segment_softmax import PairPlan

    n_q = limit // per + tail
    g = torch.Generator(device="cuda").manual_seed(0)
    qi = torch.arange(n_q, device="cuda", dtype=torch.int32).repeat_interleave(per)
    bj = torch.randint(0, n_b, qi.shape, generator=g, device="cuda", dtype=torch.int32)

    def plan(first):
        """The plan of the points from ``first`` on, indexed from zero."""
        p = PairPlan.build(
            qi[first * per :] - first, bj[first * per :], n_q - first, n_b
        )
        assert p.q_offsets.dtype == torch.int32
        return p

    return n_q, g, plan


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.slow
def test_fused_kernel_read_with_int32_offsets_past_2_27_pairs():
    """An int32-offset plan of 2**27 + 65,536 pairs (F = 16): the last 64 points, whose
    pairs' basis offsets p * F pass 2**31, get the outputs, query gradients and pair
    basis gradients of the same points read alone (each point's program reads only its
    own pairs), bitwise. Needs about 21 GiB of device memory: the bfloat16 basis and its
    gradient (4.3 GB each), the backward's (P, 2H) float32 softmax weights and logit
    gradients (8.6 GB) and the plan."""
    from physicsnemo.experimental.models.isla._fused_read import fused_kernel_read

    per, tail, n_b, h, kc, c, f = 1024, 64, 4096, 8, 4, 8, 16
    if torch.cuda.mem_get_info()[0] < 32 * 2**30:
        pytest.skip("needs about 21 GiB of free device memory")
    n_q, g, plan = _int32_plan_past(2**27, tail, per, n_b)
    bf = torch.bfloat16
    basis = torch.randn(n_q * per, f, generator=g, device="cuda", dtype=bf)
    w, q, k, v = (
        torch.randn(*s, generator=g, device="cuda", dtype=bf)
        for s in ((h, f), (n_q, h, kc), (n_b, h, kc), (n_b, h, c))
    )
    logm = -8 * torch.rand(n_b, generator=g, device="cuda")
    seed = torch.randn(tail, h, c, generator=g, device="cuda")

    def run(first):
        b, qq = basis[first * per :].requires_grad_(), q[first:].requires_grad_()
        out = fused_kernel_read(b, w, logm, qq, k, v, plan(first), 0.5)
        (out[-tail:] * seed).sum().backward()
        return [
            t[-tail * n :].detach().clone()
            for t, n in ((out, 1), (qq.grad, 1), (b.grad, per))
        ]

    whole = run(0)
    alone = run(n_q - tail)
    for a, b in zip(whole, alone):
        assert torch.equal(a, b)


@pytest.mark.parametrize("dim", [3, 2])
def test_tree_read_pairs_basis_from_the_plan_is_exact_for_a_batch(
    dim, caplog, monkeypatch
):
    """Two cases in one batch: the basis built from the plan (the fused path's) has the
    reference's plan, values and basis-MLP gradients, bitwise, so each case's point,
    source and pair offsets are right. The fallback to the reference basis (here, on
    CPU) is logged once."""
    monkeypatch.setattr(tree_read, "_FALLBACKS_LOGGED", set())
    caplog.set_level(logging.INFO, logger=tree_read.__name__)
    torch.manual_seed(0)
    cases = [cloud(400 + 60 * i, d=dim, seed=3 + i) for i in range(2)]
    n = min(c[0].shape[0] for c in cases)
    pts = torch.stack([c[0][:n] for c in cases])
    nrm = torch.stack([c[1][:n] for c in cases])
    w = torch.stack([c[2][:n] for c in cases])
    q = torch.stack(
        [cloud(90, d=dim, seed=7 + i, scale=(4.0,) * dim)[0] for i in range(2)]
    )
    g = torch.stack([torch.nn.functional.normalize(c[3], dim=-1)[None] for c in cases])
    basis = _KernelBasis(kernel_geo_width(1, 0)).double()
    kw = dict(
        query_r=q,
        query_n=torch.nn.functional.normalize(q, dim=-1),
        query_wall=torch.rand(
            2, 90, dtype=D, generator=torch.Generator().manual_seed(1)
        )
        + 0.1,
        boundary_r=pts,
        boundary_n=nrm,
        boundary_vecs=None,
        log_frac=torch.log(w / w.sum(1, keepdim=True)),
        g_unit=g,
        theta=0.5,
        eps=1e-12,
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        res = []
        for kernel in ("reference", "fused"):
            basis.zero_grad()
            pairs = tree_read_pairs(basis, kernel=kernel, **kw)
            seed = torch.randn(
                pairs.basis.shape, dtype=D, generator=torch.Generator().manual_seed(2)
            )
            (pairs.basis * seed).sum().backward()
            res.append((pairs, [p.grad.clone() for p in basis.parameters()]))
    finally:
        torch.set_num_threads(threads)
    (ref, g_ref), (fus, g_fus) = res
    assert (
        ref.plan.n_q == 180
        and torch.equal(ref.plan.qi, fus.plan.qi)
        and torch.equal(ref.plan.bj, fus.plan.bj)
    )
    assert (
        len({int(x) for x in ref.plan.qi[ref.plan.qi >= 90]}) > 0
    )  # the second case has pairs
    assert torch.equal(ref.basis, fus.basis)
    assert all(torch.equal(a, b) for a, b in zip(g_ref, g_fus))
    tree_read_pairs(basis, kernel="fused", **kw)
    logged = [r.getMessage() for r in caplog.records]
    assert sum("reference kernel basis" in m for m in logged) == 1, logged


def _partial_backward_sequences(read, theta, ws, x, loss_of):
    """theta.grad after each partial-backward sequence, ``read(basis, w)`` the read."""
    out = []
    for seq in ("grad_then_backward", "inputs_w_then_theta"):
        theta.grad = None
        loss = loss_of(read, theta, ws, x)
        if seq == "grad_then_backward":
            torch.autograd.grad(loss, [x], retain_graph=True)
            loss.backward(inputs=[theta])
        else:
            loss.backward(inputs=[ws[0]], retain_graph=True)
            loss.backward(inputs=[theta])
        out.append(theta.grad.clone())
    return out


def test_fused_read_sink_ignores_backward_passes_that_skip_the_basis():
    """A backward pass that runs the reads but not the basis (autograd.grad of another
    input, backward(inputs=[a read weight])) leaves nothing in the sink's sum: the
    next pass's basis gradient equals plain autograd's, with the fused read's sink and
    its backward's choice of target (a stand-in read, CPU)."""
    from physicsnemo.experimental.models.isla._fused_read import basis_sink

    g = torch.Generator().manual_seed(8)
    inv = torch.randn(50, 16, generator=g, dtype=D)
    assert basis_sink(inv) is None  # a basis that needs no gradient has no sink
    theta = torch.randn(16, generator=g, dtype=D).requires_grad_(True)
    ws = [
        torch.randn(8, 16, generator=g, dtype=D).requires_grad_(True) for _ in range(3)
    ]
    x = torch.randn(50, 8, generator=g, dtype=D).requires_grad_(True)
    sinks = []

    def loss_of(read, theta, ws, x):
        basis = inv * theta
        sinks.append(basis_sink(basis) if read is not None else None)
        outs = [
            basis @ w.t()
            if read is None
            else _SinkRead.apply(basis.detach(), *sinks[-1], w)
            for w in ws
        ]
        return (sum(outs) * x).square().sum()

    ref = _partial_backward_sequences(None, theta, ws, x, loss_of)
    fused = _partial_backward_sequences(_SinkRead, theta, ws, x, loss_of)
    for a, b in zip(fused, ref):
        assert torch.allclose(a, b, rtol=1e-12, atol=0)
    assert all(s[1].acc is None for s in sinks[2:])


@pytest.mark.cuda
@requires_cuda_triton
def test_fused_read_partial_backward_matches_the_reference_read():
    """The same partial-backward sequences through the fused reads (float32) against the
    reference read fed ``basis @ W.T``."""
    from physicsnemo.experimental.models.isla._fused_read import (
        basis_sink,
        fused_kernel_read,
    )
    from physicsnemo.experimental.models.isla._segment_softmax import (
        PairPlan,
        segment_softmax_read,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9)
    n_q, n_b, h, kc, c, f = 200, 300, 8, 4, 8, 16
    counts = torch.randint(1, 400, (n_q,), generator=g, device=dev)
    qi = torch.repeat_interleave(torch.arange(n_q, device=dev), counts)
    bj = torch.randint(0, n_b, (qi.shape[0],), generator=g, device=dev)
    plan = PairPlan.build(qi, bj, n_q, n_b)
    logm = -8 * torch.rand(n_b, generator=g, device=dev)
    inv = torch.randn(qi.shape[0], f, generator=g, device=dev)
    theta = torch.randn(f, generator=g, device=dev).requires_grad_(True)
    ws = [
        (0.3 * torch.randn(h, f, generator=g, device=dev)).requires_grad_(True)
        for _ in range(3)
    ]
    qkv = [
        torch.randn(*s, generator=g, device=dev)
        for s in ((n_q, h, kc), (n_b, h, kc), (n_b, h, c))
    ]
    x = torch.randn(n_q, h, c, generator=g, device=dev).requires_grad_(True)

    def loss_of(fused, theta, ws, x):
        basis = inv * theta
        sink = basis_sink(basis) if fused else None
        if fused:
            outs = [
                fused_kernel_read(basis, w, logm, *qkv, plan, 0.5, sink=sink)
                for w in ws
            ]
        else:
            outs = [
                segment_softmax_read(basis @ w.t(), logm[plan.bj], *qkv, plan, 0.5)
                for w in ws
            ]
        return (sum(outs) * x).square().sum()

    ref = _partial_backward_sequences(False, theta, ws, x, loss_of)
    fused = _partial_backward_sequences(True, theta, ws, x, loss_of)
    for a, b in zip(fused, ref):
        assert (a - b).abs().max() <= 1e-4 * b.abs().max(), (
            (a - b).abs().max(),
            b.abs().max(),
        )


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_node_means_match_the_reference(dtype):
    """The fused node means against ``node_means`` on a forest of a sphere: the
    backward bitwise (the same float32 additions, one per node), the forward to
    float32 roundoff before the cast (the reference sums each leaf's cells by atomics,
    in no fixed order) and within the 2x-error rule of the float64 means. Neither
    gives the cells' weights a gradient."""
    from physicsnemo.experimental.models.isla._fused_read import fused_node_means

    mesh, _, _ = _sphere_case(n=3000, nq=10)
    dev = torch.device("cuda")
    pts = mesh.cell_centroids.float().to(dev)
    nrm = mesh.cell_normals.float().to(dev)
    w = mesh.cell_data[EFFECTIVE_MEASURE_KEY].float().to(dev)
    omega = w / w.sum()
    forest = BoundaryForest.build(pts, omega, nrm, None, theta=1.0)
    g = torch.Generator(device=dev).manual_seed(6)
    x0 = torch.randn(pts.shape[0], 96, generator=g, device=dev).to(dtype)
    gout = torch.randn(forest.n_nodes, 96, generator=g, device=dev).to(dtype)
    res = []
    for fn in (tree_read.node_means, fused_node_means):
        x = x0.clone().requires_grad_(True)
        weights = omega.clone().requires_grad_(True)
        y = fn(x, forest, weights)
        y.backward(gout)
        assert weights.grad is None
        res.append((y.detach().float(), x.grad))
    tol = 1e-6 if dtype == torch.float32 else 8e-3
    assert torch.allclose(
        res[1][0], res[0][0], rtol=tol, atol=tol * res[0][0].abs().max()
    )
    assert torch.equal(res[1][1], res[0][1])
    exact = tree_read.node_means(x0.double(), forest, omega.double())
    _two_x(
        "means", res[1][0], res[0][0], exact, 1e-6 if dtype == torch.float32 else 1e-3
    )


@pytest.mark.cuda
@requires_cuda_triton
def test_fused_node_means_take_the_weights_gradient_as_the_reference():
    """``read_node_means`` through the fused kernels, float32 on CUDA, on a forest of a
    sphere: the means' gradient in the cells' weights repeats bitwise, and is the
    reference node means' to float32 rounding (their forwards differ in the order of
    each leaf's sum) and the float64 reference's to 1e-5 of the largest."""
    from physicsnemo.experimental.models.isla import _fused_read as fused_read

    mesh, _, _ = _sphere_case(n=3000, nq=10)
    dev = torch.device("cuda")
    pts = mesh.cell_centroids.float().to(dev)
    nrm = mesh.cell_normals.float().to(dev)
    w = mesh.cell_data[EFFECTIVE_MEASURE_KEY].float().to(dev)
    omega = w / w.sum()
    forest = BoundaryForest.build(pts, omega, nrm, None, theta=1.0)
    g = torch.Generator(device=dev).manual_seed(6)
    x0 = torch.randn(pts.shape[0], 96, generator=g, device=dev)
    gout = torch.randn(forest.n_nodes, 96, generator=g, device=dev)

    def weights_grad(kernel, dtype=torch.float32):
        weights = omega.to(dtype, copy=True).requires_grad_(True)
        x = x0.to(dtype, copy=True).requires_grad_(True)
        tree_read.read_node_means(x, forest, weights, kernel).backward(gout.to(dtype))
        return weights.grad

    with ran(fused_read.fused_node_means, tree_read._NodeMeanWeights) as r:
        fused, again = weights_grad("fused"), weights_grad("fused")
    assert r.count(fused_read.fused_node_means) == 2
    assert r.count(tree_read._NodeMeanWeights) == 2
    assert torch.equal(fused, again)
    ref = weights_grad("reference")
    exact = weights_grad("reference", torch.float64)
    assert (fused - ref).abs().max() <= 1e-5 * ref.abs().max()
    assert (fused.double() - exact).abs().max() <= 1e-5 * exact.abs().max()


@pytest.mark.cuda
@requires_cuda_triton
def test_fused_node_means_refuse_a_second_derivative():
    """The fused node means' backward is one Triton pass, not differentiable: a
    backward pass that would record a graph for a second derivative
    (``create_graph=True``) raises instead of leaving out its term."""
    from physicsnemo.experimental.models.isla._fused_read import fused_node_means

    mesh, _, _ = _sphere_case(n=300, nq=10)
    dev = torch.device("cuda")
    pts = mesh.cell_centroids.float().to(dev)
    w = mesh.cell_data[EFFECTIVE_MEASURE_KEY].float().to(dev)
    omega = w / w.sum()
    forest = BoundaryForest.build(
        pts, omega, mesh.cell_normals.float().to(dev), None, theta=1.0
    )
    x = torch.randn(pts.shape[0], 8, device=dev, requires_grad=True)
    loss = fused_node_means(x, forest, omega).square().sum()
    with pytest.raises(RuntimeError, match="reference_kernels = True"):
        torch.autograd.grad(loss, x, create_graph=True)


def _chunked_step(m, kw, loss_of, size):
    """One step through :meth:`ISLA.query_chunks` in chunks of ``size`` points: the
    chunks' outputs, concatenated."""
    chunks = m.query_chunks(**kw)
    parts = []
    for a in range(0, chunks.n_points, size):
        rows = slice(a, min(a + size, chunks.n_points))
        out = outputs(chunks(rows.start, rows.stop))
        loss_of(out, rows).backward()
        parts.append({k: v.detach() for k, v in out.items()})
    chunks.backward()
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def _far_sphere_case():
    """A closed icosphere of radius 1 about 1e3 of its size from the origin, with
    prediction points at its centre (a tie of several faces), on 12 of its cells'
    centroids (on the wall) and near its cells, so that the exact geometry's tie and
    on-wall bands and its centred frame all decide something."""
    from physicsnemo.mesh.primitives.surfaces import sphere_icosahedral

    t = torch.tensor([1000.0, -700.0, 400.0], dtype=D)
    mesh = sphere_icosahedral.load(radius=1.0, subdivisions=1)
    mesh = Mesh(points=mesh.points.double() + t, cells=mesh.cells)
    cent = mesh.points[mesh.cells].mean(1)
    g = torch.Generator().manual_seed(0)
    near = cent[:30] + 0.2 * torch.randn(30, 3, generator=g, dtype=D)
    return (
        mesh,
        torch.tensor([0.3, 1.0, 0.2], dtype=D),
        torch.cat([t[None], cent[:12], near]),
    )


@pytest.mark.parametrize("case", ["cloud", "far_sphere"])
@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "boundary_vectors"])
@pytest.mark.parametrize("theta", [0.0, TREE_READ_THETA])
def test_query_chunks_equal_the_forward_pass_and_its_gradients(theta, vectors, case):
    """ISLA.query_chunks (the boundary side once, the points chunk by chunk, then the
    boundary side's backward with the leaves' gradients): in training mode, from the
    same token draw, the outputs of forward and every parameter's gradient of a loss
    summed over the points, to float64 roundoff. The forward pads its token axis, the
    chunks' boundary side pads its own (both unaligned here) and the points run
    unpadded. ``far_sphere`` has points whose geometry is a tie or on the wall."""
    import physicsnemo.experimental.models.isla.model as isla_model
    from physicsnemo.experimental.models.isla._geometry import _closest_features

    extra = {"boundary_schemas": {"wall": {"tr": {"rank": 1}}}} if vectors else {}
    m = _model(3, theta, **extra).double()
    with torch.no_grad():
        for p in m.blocks.parameters():
            p.add_(0.05 * torch.randn_like(p))
    mesh, drv, q = _case() if case == "cloud" else _far_sphere_case()
    if case == "far_sphere":
        _, _, _, tied, _, _, _, on_wall, _, _, _ = _closest_features(
            q, mesh.points, mesh.cells
        )[0]
        assert bool(tied[0]) and bool(on_wall[1:13].all())
    assert (mesh.n_cells + q.shape[0]) % isla_model._TOKEN_ALIGNMENT
    assert mesh.n_cells % isla_model._TOKEN_ALIGNMENT
    if vectors:
        g = torch.Generator().manual_seed(4)
        data = dict(mesh.cell_data.items())
        data["tr"] = torch.randn(mesh.n_cells, 3, generator=g, dtype=D)
        mesh = mesh.with_data(cell_data=data)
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
    chunked = _chunked_step(m, kw, loss_of, 37)
    ### absolute (rtol 0): the chunks sum in another order, and far_sphere's tie and
    ### on-wall points amplify that roundoff (measured 2e-12 to 1.03e-11 at 1-4 threads
    ### on x86, with the BLAS reduction order; 5e-14 on Arm; cloud 1.6e-15)
    assert same(chunked, {k: v.detach() for k, v in full.items()}, atol=1e-10)
    ### gradients that vanish analytically (a bias every slice logit shares) are roundoff on both sides
    scale = max(float(g.abs().max()) for g in ref.values())
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.allclose(p.grad, ref[name], rtol=1e-9, atol=1e-12 * scale), name


def _recorded_geometry(monkeypatch, peaks=False):
    """Record every call of the model's :func:`interpolated_normal_geometry`: its points
    and outputs, or with ``peaks`` its point count and the CUDA memory it allocated
    above what was allocated before it."""
    calls = []
    inner = model_mod.interpolated_normal_geometry

    def recording(q, *args, **kwargs):
        if peaks:
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        d, u = inner(q, *args, **kwargs)
        if peaks:
            calls.append((q.shape[0], torch.cuda.max_memory_allocated() - base))
        else:
            calls.append((q, d, u))
        return d, u

    monkeypatch.setattr(model_mod, "interpolated_normal_geometry", recording)
    return calls


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])]
)
def test_query_chunks_measure_each_chunk_s_geometry_when_it_runs(device, monkeypatch):
    """ISLA.query_chunks measures the prediction points' geometry chunk by chunk, as
    each chunk runs: each call of the model's geometry takes one chunk's points
    alone, their distances and directions are bitwise those the forward pass measures
    for every point at once (in one chunk here), and the outputs are the forward
    pass's to the roundoff of test_query_chunks_equal_the_forward_pass_and_its_gradients
    (the chunks' products sum in another order). ``far_sphere`` has points whose
    geometry is a tie or on the wall."""
    calls = _recorded_geometry(monkeypatch)
    m = _tree(3, TREE_READ_THETA).to(device)
    mesh, drv, q = _far_sphere_case()
    mesh, drv, q = mesh.to(device), drv.to(device), q.to(device)
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    size = 7
    with torch.no_grad():
        full = outputs(m(**kw))
        chunks = m.query_chunks(**kw)
        assert len(calls) == 1
        parts = [
            outputs(chunks(a, min(a + size, chunks.n_points)))
            for a in range(0, chunks.n_points, size)
        ]
    (q_f, d_f, u_f), *per_chunk = calls
    assert torch.equal(q_f, q)
    assert [c[0].shape[0] for c in per_chunk] == [
        min(size, q.shape[0] - a) for a in range(0, q.shape[0], size)
    ]
    assert torch.equal(torch.cat([c[0] for c in per_chunk]), q)
    assert torch.equal(torch.cat([c[1] for c in per_chunk]), d_f)
    assert torch.equal(torch.cat([c[2] for c in per_chunk]), u_f)
    chunked = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    assert same(chunked, full, atol=1e-10)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])]
)
def test_a_case_s_chunks_make_the_surface_s_side_once(device, monkeypatch):
    """The surface's side of the prediction points' geometry (the weld, the search's
    trees, the normals' tables: ``prepared_surface``) is made once per case, by the
    first chunk of some of the points, and every later chunk reuses it until the
    chunk of the last points lets it go; a ``for_model`` copy shares the case's
    holder, and so makes none either. The forward pass's chunks of walk pairs make
    their own once; a chunk of every point makes none, nor does a chunk with
    gradient. Each chunk's geometry is bitwise the one-chunk call's."""
    calls, made = _recorded_geometry(monkeypatch), []
    inner = model_mod.prepared_surface

    def counting(*args, **kwargs):
        made.append(args[0].shape[0])
        return inner(*args, **kwargs)

    monkeypatch.setattr(model_mod, "prepared_surface", counting)
    ### (the device's free memory known, and ample: off CUDA it is unknown, and nothing is held)
    monkeypatch.setattr(model_mod, "_free_bytes", lambda device: 2**62)
    m = _tree(3, TREE_READ_THETA).to(device).eval()
    mesh, drv, q = _far_sphere_case()
    mesh, drv, q = mesh.to(device), drv.to(device), q.to(device)
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    size = 7
    with torch.no_grad():
        m(**kw)
        assert made == []
        chunks = m.query_chunks(**kw)
        copy = chunks.for_model(m)
        for c in (chunks, copy):
            for a in range(0, c.n_points, size):
                c(a, min(a + size, c.n_points))
        assert made == [mesh.n_points]
        m.query_chunk_pairs = int(chunks.pair_counts.sum()) // 3
        m(**kw)
        assert made == [mesh.n_points] * 2
    m.query_chunks(**kw)(0, size)
    assert made == [mesh.n_points] * 2
    (_, d_f, u_f), *rest = calls
    rest = rest[:-1]
    n_chunks = -(-q.shape[0] // size)
    for part in (rest[:n_chunks], rest[n_chunks : 2 * n_chunks], rest[2 * n_chunks :]):
        assert torch.equal(torch.cat([c[1] for c in part]), d_f)
        assert torch.equal(torch.cat([c[2] for c in part]), u_f)


def test_a_training_mode_model_s_chunks_make_their_own_surface_side(monkeypatch):
    """A training-mode model's chunks make their own geometry's surface side, in a
    pass without gradient too (a two-pass training step's first pass), so the step's
    chunks keep to the memory they were planned with; its gradient pass then makes
    its own as well."""
    made = []
    inner = model_mod.prepared_surface

    def counting(*args, **kwargs):
        made.append(args[0].shape[0])
        return inner(*args, **kwargs)

    monkeypatch.setattr(model_mod, "prepared_surface", counting)
    m = _tree(3, TREE_READ_THETA).train()
    mesh, drv, q = _far_sphere_case()
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    chunks, size = m.query_chunks(**kw), 7
    with torch.no_grad():
        for a in range(0, chunks.n_points, size):
            chunks(a, min(a + size, chunks.n_points))
    for a in range(0, chunks.n_points, size):
        chunks(a, min(a + size, chunks.n_points))
    assert made == []


def test_a_chunk_that_runs_out_of_memory_lets_the_held_surface_side_go(monkeypatch):
    """A chunk that runs out of memory while the chunks hold the surface's side of
    their geometry lets it go and runs again without it, and every later chunk makes
    its own: the outputs are those of the chunks run without it, bitwise."""
    m = _tree(3, TREE_READ_THETA).eval()
    mesh, drv, q = _far_sphere_case()
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    size = 7

    def run():
        chunks = m.query_chunks(**kw)
        with torch.no_grad():
            parts = [
                outputs(chunks(a, min(a + size, chunks.n_points)))
                for a in range(0, chunks.n_points, size)
            ]
        return chunks, {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    _, ref = run()
    monkeypatch.setattr(model_mod, "_free_bytes", lambda device: 2**62)
    inner, raised = model_mod.ISLA._points_geometry, []

    def failing(self, q_points, surface, prepared=None):
        if prepared is not None and not raised:
            raised.append(True)
            raise torch.OutOfMemoryError("test")
        return inner(self, q_points, surface, prepared)

    monkeypatch.setattr(model_mod.ISLA, "_points_geometry", failing)
    chunks, out = run()
    assert (
        raised and chunks._prepared["surface"] is None and chunks._prepared["decided"]
    )
    for k in ref:
        assert torch.equal(out[k], ref[k])


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("fits", ["fits", "does not fit", "out of memory"])
def test_a_case_s_chunks_hold_the_surface_s_side_only_where_it_fits(fits, monkeypatch):
    """On CUDA the chunks keep the surface's side of their geometry only where the
    memory the device can still give them (``model._free_bytes``) covers the working set
    predicted for the first chunk of some of the points (``QueryChunks._chunk_bytes``)
    and its own size (``prepared_bytes``): it is made there and kept, or not made
    when it would not fit, or let go when making it runs out of memory, and then
    every chunk makes its own; the chunk of the last points lets it go. The geometry
    of every chunk is the one-chunk call's, bitwise, either way."""
    calls, made = _recorded_geometry(monkeypatch), []
    inner = model_mod.prepared_surface

    def counting(*args, **kwargs):
        made.append(args[0].shape[0])
        if fits == "out of memory":
            raise torch.OutOfMemoryError("test")
        return inner(*args, **kwargs)

    monkeypatch.setattr(model_mod, "prepared_surface", counting)
    if fits == "does not fit":
        monkeypatch.setattr(model_mod, "_free_bytes", lambda device: 0)
    held, geometry = [], model_mod.ISLA._points_geometry

    def recording(self, q_points, surface, prepared=None):
        held.append(prepared is not None)
        return geometry(self, q_points, surface, prepared)

    monkeypatch.setattr(model_mod.ISLA, "_points_geometry", recording)
    m = _tree(3, TREE_READ_THETA).cuda().eval()
    mesh, drv, q = _far_sphere_case()
    mesh, drv, q = mesh.cuda(), drv.cuda(), q.cuda()
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    size = 7
    with torch.no_grad():
        m(**kw)
        chunks = m.query_chunks(**kw)
        for a in range(0, chunks.n_points, size):
            chunks(a, min(a + size, chunks.n_points))
    assert made == ([] if fits == "does not fit" else [mesh.n_points])
    assert chunks._prepared["surface"] is None  # (the last chunk let it go)
    ### (the forward pass's one chunk measures with its own)
    assert held[0] is False and held[1:] == [fits == "fits"] * (len(held) - 1)
    (_, d_f, u_f), *rest = calls
    assert torch.equal(torch.cat([c[1] for c in rest]), d_f)
    assert torch.equal(torch.cat([c[2] for c in rest]), u_f)


@pytest.mark.cuda
@requires_cuda
def test_query_chunks_bound_the_geometry_s_memory_by_the_chunk(monkeypatch):
    """The geometry stage's peak memory follows the chunk, not the point count: one
    million prediction points against a 5,120-face sphere in sixteen chunks, through
    ISLA.query_chunks and through the forward pass in chunks of walk pairs
    (``query_chunk_pairs``), each allocate under a quarter of what
    the model's geometry allocates for all of them at once."""
    from physicsnemo.mesh.primitives.surfaces import sphere_icosahedral

    calls = _recorded_geometry(monkeypatch, peaks=True)
    sphere = sphere_icosahedral.load(radius=1.0, subdivisions=4)
    mesh = Mesh(points=sphere.points.float().cuda(), cells=sphere.cells.cuda())
    g = torch.Generator(device="cuda").manual_seed(0)
    n, n_chunks = 1_000_000, 16
    q = 6 * torch.rand(n, 3, generator=g, device="cuda") - 3
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": torch.tensor([0.3, 1.0, 0.2], device="cuda")},
    }
    m = _model(3, TREE_READ_THETA).cuda().eval()
    with torch.no_grad():
        model_mod.interpolated_normal_geometry(q, mesh.points, mesh.cells)
        ((_, whole),) = calls
        chunks = m.query_chunks(**kw)
        size = -(-n // n_chunks)
        for a in range(0, n, size):
            chunks._fields(a, min(a + size, n))
        del chunks
        m.query_chunk_pairs = int(m.query_chunks(**kw).pair_counts.sum()) // n_chunks
        m(**kw)
    by_chunk, by_pairs = calls[1 : n_chunks + 1], calls[n_chunks + 1 :]
    assert [c[0] for c in by_chunk] == [min(size, n - a) for a in range(0, n, size)]
    assert len(by_pairs) >= n_chunks and sum(c[0] for c in by_pairs) == n
    for _, peak in by_chunk + by_pairs:
        assert peak < whole / 4, (peak, whole)


def test_query_chunks_pad_the_boundary_side_to_the_token_alignment():
    """The boundary side of :meth:`ISLA.query_chunks` runs the slice blocks on its
    tokens completed to a multiple of _TOKEN_ALIGNMENT, as forward runs its own."""
    import physicsnemo.experimental.models.isla.model as isla_model

    m = _model(3, TREE_READ_THETA).double()
    mesh, drv, q = _case(n=300, nq=40)
    seen = []
    hook = m.blocks[0].register_forward_pre_hook(
        lambda mod, args, kwargs: seen.append(args[0].shape[1]), with_kwargs=True
    )
    try:
        m.query_chunks(
            boundary_meshes={"wall": mesh},
            prediction_points=points_mesh(q),
            global_data={"g": drv},
        )
    finally:
        hook.remove()
    align = isla_model._TOKEN_ALIGNMENT
    assert mesh.n_cells % align
    assert seen == [mesh.n_cells + (-mesh.n_cells) % align]


def test_query_chunks_of_an_empty_range_are_empty_fields():
    """An empty range of prediction points (a caller's own chunking can make one) has
    empty output fields of every rank, as a scalar output does."""
    m = _tree(3, TREE_READ_THETA)
    mesh, drv, q = _case(n=50, nq=20)
    with torch.no_grad():
        chunks = m.query_chunks(
            boundary_meshes={"wall": mesh},
            prediction_points=points_mesh(q),
            global_data={"g": drv},
        )
        empty = chunks(5, 5)
    assert empty.n_points == 0
    assert empty.point_data["p"].shape == (0,)
    assert empty.point_data["v"].shape == (0, 3)


def test_query_chunks_need_an_interior_model():
    """A surface model has no prediction points to chunk."""
    m = ISLA(
        output_schema=PV,
        global_schema=G,
        boundary_schemas={"wall": {}},
        hidden=16,
        n_layers=1,
    )
    mesh, drv, q = _case(n=50, nq=20)
    with pytest.raises(ValueError, match="interior=True"):
        m.query_chunks(
            boundary_meshes={"wall": mesh}, prediction_points=q, global_data={"g": drv}
        )


@pytest.mark.slow  # 23 s on CPU, 3 s with warm caches: compiled blocks
def test_compile_blocks_compiles_the_reads_projections_as_eager_computes_them():
    """Under ``compile_blocks`` the boundary read's LayerNorms and projections run
    compiled, as do the head frame's logits, in the forward and in
    :meth:`ISLA.query_chunks`: outputs and every parameter's gradient equal the eager
    model's to float64 roundoff."""
    m_e = _model(3, TREE_READ_THETA).double()
    m_c = _model(3, TREE_READ_THETA, compile_blocks=True).double()
    m_c.load_state_dict(m_e.state_dict())
    mesh, drv, q = _case()
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    w = torch.linspace(-1, 1, q.shape[0], dtype=D)

    def loss_of(out, rows):
        return (out["p"] * w[rows]).sum() + out["v"].square().sum()

    def grads(m):
        g = {n: p.grad.clone() for n, p in m.named_parameters()}
        m.zero_grad(set_to_none=True)
        return g

    tree_read._COMPILED.clear()
    runs = []
    for m in (m_e, m_c):
        torch.manual_seed(3)
        out = outputs(m(**kw))
        loss_of(out, slice(None)).backward()
        runs.append(({k: v.detach() for k, v in out.items()}, grads(m)))
    torch.manual_seed(3)
    runs.append((_chunked_step(m_c, kw, loss_of, 37), grads(m_c)))
    assert set(tree_read._COMPILED) == {
        tree_read._source_states,
        tree_read._query_states,
        _cosine_logits,
    }
    (out_e, grad_e), *compiled = runs
    scale = max(float(g.abs().max()) for g in grad_e.values())
    for out, grad in compiled:
        assert same(out, out_e, atol=1e-12)
        for name, g in grad_e.items():
            assert torch.allclose(grad[name], g, rtol=1e-9, atol=1e-12 * scale), name


class _Walked(Exception):
    """Raised by a spy on the walk to stop a forward pass once the walk is recorded."""


def test_tree_read_theta_and_leaf_size_reach_every_path(monkeypatch):
    """The constructor's ``tree_read_theta`` and ``tree_read_leaf_size`` build the
    forest of every path that reads the boundary: the forward pass in evaluation and in
    training, the forward pass in many chunks of points (``query_chunk_pairs``),
    ``query_chunks``, and a model with ``compile_blocks`` (stopped at the walk, before
    anything compiles: the walk runs eager ahead of the blocks)."""
    seen = []
    inner = model_mod.tree_read_walk

    def recording(**kw):
        out = inner(**kw)
        seen.append((kw["theta"], kw["leaf_size"], out.forests[0]))
        return out

    def stop(**kw):
        recording(**kw)
        raise _Walked

    knobs = dict(tree_read_leaf_size=8, query_chunk_pairs=1)
    mesh, drv, q = _case(nq=12)
    kw = {
        "boundary_meshes": {"wall": mesh},
        "prediction_points": points_mesh(q),
        "global_data": {"g": drv},
    }
    m = _tree(3, 0.5, **knobs)
    monkeypatch.setattr(model_mod, "tree_read_walk", recording)
    with torch.no_grad():
        m(**kw)
        m.query_chunks(**kw)(0, q.shape[0])
        m.train()(**kw)
    monkeypatch.setattr(model_mod, "tree_read_walk", stop)
    compiled = _tree(3, 0.5, compile_blocks=True, **knobs)
    with torch.no_grad(), pytest.raises(_Walked):
        compiled(**kw)
    assert len(seen) == 4
    for theta, leaf_size, forest in seen:
        assert theta == forest.theta == 0.5 and leaf_size == 8
        leaves = forest.range_count[forest.leaf_ids]
        assert int(leaves.max()) <= 8 and int(leaves.max()) > TREE_READ_LEAF_SIZE


def test_tree_read_knobs_change_the_outputs_only_where_they_should():
    """With the same parameters, an opening angle other than the default changes the
    predictions, and the leaf size changes them at a finite angle only: at theta 0
    (the exact read, every cell pair) it changes nothing."""
    mesh, drv, q = _case()
    run = lambda theta, **kw: outputs(_run(_tree(3, theta, **kw), mesh, drv, q))  # noqa: E731
    default = run(TREE_READ_THETA)
    assert _rel(run(0.5), default) > 1e-6
    assert _rel(run(TREE_READ_THETA, tree_read_leaf_size=8), default) > 1e-6
    exact = run(0.0)
    assert _rel(exact, default) > 1e-6
    assert _rel(run(0.0, tree_read_leaf_size=8), exact) < 1e-12


@pytest.mark.parametrize(
    "device,autocast",
    [
        ("cpu", False),
        pytest.param("cuda", False, marks=[pytest.mark.cuda, requires_cuda]),
        pytest.param("cuda", True, marks=[pytest.mark.cuda, requires_cuda]),
    ],
    ids=["cpu", "cuda", "cuda-bf16_autocast"],
)
def test_walk_of_a_range_of_points_is_those_rows_of_the_walk_of_every_point(
    device, autocast
):
    """A walk made without its lists (``walk_points=False``, as ISLA.query_chunks makes
    it) walks a range of points on demand (``walk_points_range``, here outside the
    autocast it was made in): its lists are those points' rows of the walk of every
    point, raw and in order (numbered from the range's start), with their node counts
    and geometry rows; ``walk_pair_counts`` counts each point's pairs without the
    lists."""
    dt = torch.float32 if device == "cuda" else D
    pts, nrm, w, g = (t.to(device, dt) for t in cloud(500, seed=3))
    q = cloud(150, seed=7, scale=(4.0,) * 3)[0].to(device, dt)
    kw = dict(
        query_r=q[None],
        query_n=torch.nn.functional.normalize(q, dim=-1)[None],
        query_wall=0.1
        + torch.rand(1, 150, generator=torch.Generator().manual_seed(1)).to(device, dt),
        boundary_r=pts[None],
        boundary_n=nrm[None],
        boundary_vecs=None,
        log_frac=torch.log(w / w.sum())[None],
        g_unit=torch.nn.functional.normalize(g, dim=-1)[None, None],
        theta=0.5,
        eps=1e-12,
    )
    with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
        full = tree_read.tree_read_walk(**kw)
        lazy = tree_read.tree_read_walk(walk_points=False, **kw)
    assert lazy.lists == [None]
    qi, si, n_node = full.lists[0]
    with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
        ref = point_pairs(full.forests[0], q)  # the forest's own walk
    assert torch.equal(ref[0], qi) and torch.equal(ref[1], si) and ref[2] == n_node
    assert 0 < n_node < qi.numel()
    counts = tree_read.walk_pair_counts(lazy)
    assert torch.equal(counts, tree_read.walk_pair_counts(full))
    assert torch.equal(counts, torch.bincount(qi, minlength=150))
    for start, stop in ((0, 150), (40, 110), (149, 150)):
        part = tree_read.walk_points_range(lazy, start, stop)
        a, b = torch.searchsorted(qi, qi.new_tensor([start, stop])).tolist()
        pq, ps, pn = part.lists[0]
        assert torch.equal(pq, qi[a:b] - start) and torch.equal(ps, si[a:b])
        assert pn == int((si[a:b] >= full.n_cells).sum())
        assert part.n_queries == stop - start
        for k in ("query_r", "query_n", "query_wall"):
            assert torch.equal(part.geometry[0][k], full.geometry[0][k][start:stop])


class _MlpProbe(torch.autograd.Function):
    """The basis MLP of one chunk's invariants with given weights, its backward the
    reference's ops (a CPU stand-in for the fused basis kernels)."""

    @staticmethod
    def mlp(inv, w1, b1, w2, b2, w3, b3):
        lin, gelu = torch.nn.functional.linear, torch.nn.functional.gelu
        h = gelu(lin(gelu(lin(inv.to(w1.dtype), w1, b1)), w2, b2))
        return lin(h, w3, b3)

    @staticmethod
    def forward(ctx, inv, *ws):
        ctx.save_for_backward(inv, *ws)
        return _MlpProbe.mlp(inv, *ws)

    @staticmethod
    def backward(ctx, dout):
        inv, *ws = ctx.saved_tensors
        with torch.enable_grad():
            ws = [w.detach().requires_grad_(True) for w in ws]
            grads = torch.autograd.grad(_MlpProbe.mlp(inv, *ws), ws, dout)
        return (None, *grads)


def test_fused_basis_chunks_sum_their_weight_gradients_as_the_reference(monkeypatch):
    """Under bf16 autocast the reference rounds each chunk's weight and bias gradients
    to bfloat16 and sums the chunks' in bfloat16, through autocast's one cached cast
    of each weight. One autograd node per chunk fed one cast per forward pass
    (``mlp_weights``), as the fused basis is, gives the reference's basis and
    gradients bitwise (a stand-in node, CPU)."""

    calls = []

    def stand_in(weights, qi, si, q_off, s_off, geometry):
        calls.append(1)
        with torch.no_grad():
            inv = tree_pair_invariants(qi.long() - q_off, si.long() - s_off, **geometry)
        return _MlpProbe.apply(inv, *weights)

    monkeypatch.setattr(tree_read, "TREE_READ_PAIR_CHUNK", 3000)
    monkeypatch.setattr(tree_read.fused_basis, "fused_kernel_basis", stand_in)
    geometry, plan, basis = _basis_case(3, 1, n_pairs=10000)
    geometry, basis = _to(geometry, "cpu", torch.float32), basis.float()
    seed = 1e-3 * torch.randn(10000, 16, generator=torch.Generator().manual_seed(1))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = _basis_step(basis, plan, geometry, seed, autocast=True)
        fused = _basis_step(basis, plan, geometry, seed, autocast=True, weights=True)
    finally:
        torch.set_num_threads(threads)
    ### 10000 pairs in chunks of 3000 (else both steps run the reference basis).
    assert len(calls) == math.ceil(10000 / tree_read.TREE_READ_PAIR_CHUNK)
    assert ref[0].dtype == torch.bfloat16
    assert all(torch.equal(a, b) for a, b in zip(fused, ref))


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize(
    "autocast, dim, n_vecs",
    [
        (False, 3, 1),
        pytest.param(False, 2, 0, marks=pytest.mark.slow),
        pytest.param(True, 3, 1, marks=pytest.mark.slow),
        (True, 2, 0),
    ],
    # each dimension in one precision: the routine cases
    ids=["fp32-3-1", "fp32-2-0", "bf16_autocast-3-1", "bf16_autocast-2-0"],
)
def test_fused_kernel_basis_matches_the_reference_basis(
    autocast, dim, n_vecs, monkeypatch
):
    """The fused basis (invariants and MLP in one kernel per chunk) against the
    reference's chunked basis on CUDA, the basis and every MLP gradient for a given
    basis gradient: each as close to the CPU float64 reference as the reference is
    (float32, and bf16 autocast with GELU from the tables); the fused invariants
    equal ``tree_pair_invariants``'s to float32 roundoff."""
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis

    monkeypatch.setattr(tree_read, "TREE_READ_PAIR_CHUNK", 4096)
    geometry, plan, basis = _basis_case(dim, n_vecs)
    seed = 1e-3 * torch.randn(20000, 16, generator=torch.Generator().manual_seed(1))
    seed = seed.bfloat16().double()
    exact = _basis_step(basis, plan, geometry, seed)
    dev = torch.device("cuda")
    geo_c, plan_c = _to(geometry, dev, torch.float32), _to(plan, dev, torch.float32)
    basis_c = copy.deepcopy(basis).float().to(dev)
    assert fused_basis.unsupported_reason(basis_c, geo_c) is None
    inv = pair_invariants(plan_c.qi, plan_c.bj, 0, 0, geo_c)
    inv_ref = tree_pair_invariants(plan_c.qi.long(), plan_c.bj.long(), **geo_c)
    assert torch.allclose(inv, inv_ref, rtol=1e-6, atol=1e-6)
    seed_c = seed.float().to(dev)
    ref = _basis_step(basis_c, plan_c, geo_c, seed_c, autocast=autocast)
    fused = _basis_step(basis_c, plan_c, geo_c, seed_c, autocast=autocast, weights=True)
    floor = 1e-6 if not autocast else 1e-3
    names = ["basis"] + [n for n, _ in basis.named_parameters()]
    for name, a, b, e in zip(names, fused, ref, exact):
        assert a.dtype == b.dtype, name
        scale = e.abs().max()
        d_fused = (a.double().cpu() - e).abs().max() / scale
        d_ref = (b.double().cpu() - e).abs().max() / scale
        assert d_fused <= 2 * d_ref + floor, name
    if autocast:
        ### The reference's rounding points, which a lost rounding would pass above: the
        ### basis bitwise but where summation order flips a last bit, and the gradients
        ### within a few bf16 ulps (at each tensor's largest value) of the reference's.
        same = (fused[0] == ref[0]).double().mean()
        ulps = [
            float((a - b).abs().max() / 2.0 ** (b.abs().max().log2().floor() - 7))
            for a, b in zip(fused[1:], ref[1:])
        ]
        assert same >= 0.99
        assert max(ulps) <= 4, dict(zip(names[1:], ulps))


@pytest.mark.cuda
@requires_cuda_triton
def test_fused_basis_leaves_the_geometrys_graph_alone():
    """The fused basis gives its geometry no gradient and keeps no edge into the
    geometry's graph: rank-1 inputs from a learned map (as ISLA's are) survive one
    backward per range of points, as :meth:`ISLA.query_chunks` takes, and get no
    gradient."""
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis

    dev = torch.device("cuda")
    geometry, plan, basis = _basis_case(3, 1)
    geo, plan = _to(geometry, dev, torch.float32), _to(plan, dev, torch.float32)
    basis = basis.float().to(dev)
    raw = geo["src_vecs"].clone().requires_grad_(True)
    geo["src_vecs"] = raw.exp()
    for a, b in ((0, 7000), (7000, 20000)):
        weights = fused_basis.mlp_weights(basis)
        fused_basis.fused_kernel_basis(
            weights, plan.qi[a:b], plan.bj[a:b], 0, 0, geo
        ).sum().backward()
    assert raw.grad is None
    assert all(p.grad is not None for p in basis.parameters())


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_fused_basis_gelu_tables_are_pytorchs_gelu_on_every_input(dtype):
    """The fused basis's GELU tables give PyTorch's 16-bit GELU and its backward
    bitwise at every input value (the backward for random gradients)."""
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis

    dev = torch.device("cuda")
    f, fg = fused_basis._gelu_tables(dev, dtype)
    f_bwd, g = fg.view(torch.float32).view(-1, 2).unbind(1)
    bits = torch.arange(1 << 16, dtype=torch.int32, device=dev)
    x = bits.to(torch.int16).view(dtype)
    ok = torch.isfinite(x)
    gen = torch.Generator(device=dev).manual_seed(0)
    assert torch.equal(f[ok], torch.nn.functional.gelu(x)[ok])
    assert torch.equal(f_bwd[ok], f.float()[ok])
    for _ in range(8):
        dy = torch.randn(x.shape, generator=gen, device=dev).mul(4).to(dtype)
        ref = torch.ops.aten.gelu_backward(dy, x)
        assert torch.equal((dy.float() * g).to(dtype)[ok], ref[ok])


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_fused_basis_kernels_read_pytorchs_gelu_on_every_input(dtype):
    """Inside a kernel, as the fused basis reads its tables, the GELU is PyTorch's 16-bit
    GELU and its factor PyTorch's float32 ``gelu_backward(1, x)``, bitwise at every
    finite input."""
    x, f, a, g = kernel_gelu(dtype)
    ok, xf = torch.isfinite(x), x.float()
    gelu = torch.nn.functional.gelu(x).float()
    factor = torch.ops.aten.gelu_backward(torch.ones_like(xf), xf)
    assert torch.equal(f[ok], gelu[ok])
    assert torch.equal(a[ok], gelu[ok])
    assert torch.equal(g[ok], factor[ok])


def _gluon_basis_case(dim, n_vecs, hidden=64, f=16, n_pairs=20000, exact=True):
    """A fused-basis case on CUDA (float32 geometry and MLP) with ``hidden`` hidden units
    and a basis of width ``f``, its basis gradient ``seed``, and (with ``exact``) its
    float64 step on CPU (the basis and the MLP's gradients on the reference)."""
    geometry, plan, basis = _basis_case(dim, n_vecs, n_pairs=n_pairs)
    if (hidden, f) != (basis.net[0].out_features, basis.net[4].out_features):
        torch.manual_seed(0)
        lin, n_geo = torch.nn.Linear, basis.net[0].in_features
        basis.net = torch.nn.Sequential(
            lin(n_geo, hidden),
            torch.nn.GELU(),
            lin(hidden, hidden),
            torch.nn.GELU(),
            lin(hidden, f, bias=False),
        ).double()
    seed = 1e-3 * torch.randn(n_pairs, f, generator=torch.Generator().manual_seed(1))
    ref = _basis_step(basis, plan, geometry, seed.double()) if exact else None
    dev = torch.device("cuda")
    case = (
        copy.deepcopy(basis).float().to(dev),
        _to(plan, dev, torch.float32),
        _to(geometry, dev, torch.float32),
    )
    return case, seed.to(dev), ref


def _on_triton_kernels(monkeypatch):
    """The fused basis on its Triton kernels only (the Gluon kernels never apply)."""
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis

    monkeypatch.setattr(
        fused_basis, "gluon_kernels", lambda device, meta, backward=False: None
    )


def _gluon_warnings(record, kind=None) -> list[str]:
    """The messages of ``record``'s warnings of ``kind``, by default an
    ISLAFallbackWarning."""
    from physicsnemo.experimental.models.isla._fallback import ISLAFallbackWarning

    kind = kind or ISLAFallbackWarning
    return [str(w.message) for w in record if issubclass(w.category, kind)]


@pytest.mark.cuda
@requires_gluon
@pytest.mark.parametrize(
    "dim,n_vecs,hidden,f",
    [(3, 1, 64, 16), (2, 0, 64, 16), (3, 4, 64, 16), (3, 1, 64, 32), (3, 0, 128, 16)],
    ids=["3d", "2d", "gp32", "f32", "hidden128"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_the_gluon_basis_matches_the_triton_kernels(
    dim, n_vecs, hidden, f, dtype, monkeypatch
):
    """On a GPU and a Triton the Gluon kernels are tested on, the 16-bit fused basis runs
    on them, forward and backward: its basis is the Triton kernels' bit for bit; its MLP
    gradients differ from theirs in summation order only (as close to the float64
    reference as theirs, and within a few ulps of theirs at each tensor's largest
    value); two runs agree bit for bit. 20000 pairs in chunks of 4096: ragged tiles. The
    widths cover 32 invariant columns (four rank-1 inputs), a basis of 32 and 128 hidden
    units, each with its own tensor-memory budget (one program per multiprocessor)."""
    from physicsnemo.experimental.models.isla import _fused_basis_gluon as gluon

    monkeypatch.setattr(tree_read, "TREE_READ_PAIR_CHUNK", 4096)
    case, seed, exact = _gluon_basis_case(dim, n_vecs, hidden, f)
    calls = []
    for name in ("forward", "backward_parts"):
        real = getattr(gluon, name)
        monkeypatch.setattr(
            gluon, name, lambda *a, real=real, name=name: calls.append(name) or real(*a)
        )
    got = _basis_step(*case, seed, autocast=True, weights=True, dtype=dtype)
    again = _basis_step(*case, seed, autocast=True, weights=True, dtype=dtype)
    assert set(calls) == {"forward", "backward_parts"}
    _on_triton_kernels(monkeypatch)
    want = _basis_step(*case, seed, autocast=True, weights=True, dtype=dtype)
    assert all(torch.equal(a, b) for a, b in zip(got, again))
    assert got[0].dtype == dtype and torch.equal(got[0], want[0])
    eps = torch.finfo(dtype).eps
    names = [n for n, _ in case[0].named_parameters()]
    for name, a, b, e in zip(names, got[1:], want[1:], exact[1:]):
        _two_x(name, a, b, e, floor=1e-3)
        ulps = float((a - b).abs().max() / (eps * 2.0 ** b.abs().max().log2().floor()))
        assert ulps <= 4, (name, ulps)


@pytest.mark.cuda
@requires_gluon
def test_the_gluon_basis_matches_the_triton_kernels_over_many_tiles_per_program():
    """One chunk of 150,000 pairs (1,172 tiles, the last ragged): each program of the
    persistent Gluon kernels takes several tiles (the next tile's loads in flight, the
    weight gradients summed over its tiles in tensor memory, the barrier's phases
    turning over), and the basis is still the Triton kernels' bit for bit, the gradients
    theirs to a few ulps, two runs bitwise equal."""
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis
    from physicsnemo.experimental.models.isla import _fused_basis_gluon as gluon

    case, seed, _ = _gluon_basis_case(3, 1, n_pairs=150_000, exact=False)
    meta = dict(HID=64, F=16, GP=16)
    n_sm = fused_basis._sm_count(torch.device("cuda"))
    assert -(-150_000 // gluon.BLOCK) >= 3 * gluon.programs(meta, True, 1 << 30, n_sm)
    got = _basis_step(*case, seed, autocast=True, weights=True)
    again = _basis_step(*case, seed, autocast=True, weights=True)
    with pytest.MonkeyPatch.context() as m:
        _on_triton_kernels(m)
        want = _basis_step(*case, seed, autocast=True, weights=True)
    assert all(torch.equal(a, b) for a, b in zip(got, again))
    assert torch.equal(got[0], want[0])
    eps = torch.finfo(torch.bfloat16).eps
    for a, b in zip(got[1:], want[1:]):
        assert (
            float((a - b).abs().max() / (eps * 2.0 ** b.abs().max().log2().floor()))
            <= 4
        )


@pytest.mark.cuda
@requires_gluon
@pytest.mark.parametrize(
    "dim,n_vecs,hidden,f,n_pairs",
    [
        (3, 1, 64, 16, 20000),
        (2, 0, 64, 16, 20000),
        (3, 4, 64, 16, 20000),
        (3, 1, 64, 32, 20000),
        (3, 0, 128, 16, 20000),
        (3, 1, 64, 16, 300_000),
    ],
    ids=["3d", "2d", "gp32", "f32", "hidden128", "many-tiles"],
)
def test_the_gluon_float32_basis_is_the_triton_kernels_bit_for_bit(
    dim, n_vecs, hidden, f, n_pairs, monkeypatch
):
    """On a GPU and a Triton the Gluon kernels are tested on, a float32 fused basis runs
    its forward on the Gluon float32 kernel (IEEE float32 on the CUDA cores) and its
    backward on the Triton kernel. Its basis is the Triton kernel's bit for bit, without
    gradient (one launch per case) and under gradient (chunks of 4096 pairs: ragged
    tiles), and so are the MLP's gradients; two runs agree bit for bit. The widths cover
    32 invariant columns (four rank-1 inputs), a basis of 32 and 128 hidden units; at
    300,000 pairs each program of the persistent kernel takes several tiles."""
    from physicsnemo.experimental.models.isla import _fused_basis_gluon as gluon

    monkeypatch.setattr(tree_read, "TREE_READ_PAIR_CHUNK", 4096)
    (basis, plan, geo), seed, _ = _gluon_basis_case(
        dim, n_vecs, hidden, f, n_pairs=n_pairs, exact=False
    )
    calls = []
    for name in ("forward", "backward_parts"):
        real = getattr(gluon, name)
        monkeypatch.setattr(
            gluon, name, lambda *a, real=real, name=name: calls.append(name) or real(*a)
        )

    def without_grad():
        with torch.no_grad():
            w = tree_read.fused_basis.mlp_weights(basis)
            return tree_read._chunked_basis_from_plan(
                basis, plan, 0, n_pairs, 0, 0, geo, w
            )

    got = (without_grad(), *_basis_step(basis, plan, geo, seed, weights=True))
    again = (without_grad(), *_basis_step(basis, plan, geo, seed, weights=True))
    assert set(calls) == {"forward"}
    _on_triton_kernels(monkeypatch)
    want = (without_grad(), *_basis_step(basis, plan, geo, seed, weights=True))
    assert got[0].dtype == torch.float32
    bits = lambda t: t.view(torch.int32)  # noqa: E731  (torch.equal takes -0 for +0)
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(got, again))
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(got, want))


@pytest.mark.cuda
@requires_cuda_triton
def test_the_float32_basis_under_float32_emulation_keeps_float32_accuracy(monkeypatch):
    """In a process that opts into float32 emulation, the float32 fused basis runs the
    Triton kernels' bf16x6 dots (not the IEEE forward, Gluon's or Triton's): another
    rounding than IEEE's, and its basis and MLP gradients as close to the float64
    reference as the IEEE kernels' (the 2x-error rule)."""
    from physicsnemo.experimental.models.isla import _triton as isla_triton

    monkeypatch.setattr(tree_read, "TREE_READ_PAIR_CHUNK", 4096)
    case, seed, exact = _gluon_basis_case(3, 1)
    ieee = _basis_step(*case, seed, weights=True)
    monkeypatch.setattr(isla_triton, "float32_dot_precision", lambda device: "bf16x6")
    emulated = _basis_step(*case, seed, weights=True)
    ### Both passes take bf16x6 dots: the basis and the MLP's gradients round otherwise.
    assert not torch.equal(emulated[0], ieee[0])
    assert any(not torch.equal(a, b) for a, b in zip(emulated[1:], ieee[1:]))
    names = ["basis"] + [n for n, _ in case[0].named_parameters()]
    for name, a, b, e in zip(names, emulated, ieee, exact):
        _two_x(name, a, b, e, floor=1e-6)


@pytest.mark.cuda
@requires_gluon
@pytest.mark.slow
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_the_gluon_basis_without_gradient_past_2_31_basis_offsets(dtype):
    """Without gradient a case's pairs go to the forward kernel in one launch: 140
    million pairs, whose basis offsets p * F pass 2**31, get the Triton kernels' basis
    bit for bit at the start and the end of the range. Needs about 12 GiB of device
    memory in bfloat16 (the two bases and the plan), 22 GiB in float32."""
    need = 16 if dtype == torch.bfloat16 else 26
    if torch.cuda.mem_get_info()[0] < need * 2**30:
        pytest.skip(f"needs {need} GiB of free device memory")
    (basis, plan, geo), _, _ = _gluon_basis_case(3, 1, n_pairs=1000, exact=False)
    n = 140_000_000
    g = torch.Generator(device="cuda").manual_seed(3)
    plan.qi = torch.randint(0, 300, (n,), generator=g, device="cuda", dtype=torch.int32)
    plan.bj = torch.randint(0, 500, (n,), generator=g, device="cuda", dtype=torch.int32)

    def basis_of_every_pair():
        with (
            torch.no_grad(),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
            ),
        ):
            w = tree_read.fused_basis.mlp_weights(basis)
            out = tree_read._chunked_basis_from_plan(basis, plan, 0, n, 0, 0, geo, w)
        return torch.cat([out[: 1 << 20], out[-(1 << 20) :]])

    got = basis_of_every_pair()
    with pytest.MonkeyPatch.context() as m:
        _on_triton_kernels(m)
        want = basis_of_every_pair()
    assert torch.equal(
        got.view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
        want.view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
    )


def _gluon_fallback_case(monkeypatch, dtype=torch.bfloat16):
    """A fused-basis step (under bfloat16 autocast, or in float32), its Triton kernels'
    result, and a clean fallback state."""
    from physicsnemo.experimental.models.isla import _fallback
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis

    monkeypatch.setattr(tree_read, "TREE_READ_PAIR_CHUNK", 4096)
    case, seed, _ = _gluon_basis_case(3, 1)

    def step():
        return _basis_step(
            *case, seed, autocast=dtype != torch.float32, weights=True, dtype=dtype
        )

    with monkeypatch.context() as m:
        _on_triton_kernels(m)
        want = step()
    monkeypatch.setattr(_fallback, "_DISABLED", {})
    monkeypatch.setattr(fused_basis, "_UNTESTED_TOLD", set())
    return step, want


@pytest.mark.cuda
@requires_gluon
@pytest.mark.parametrize(
    "fails,dtype",
    [
        ("version", torch.bfloat16),
        ("import", torch.bfloat16),
        ("forward build", torch.bfloat16),
        ("backward build", torch.bfloat16),
        ("version", torch.float32),
        ("import", torch.float32),
        ("forward build", torch.float32),
    ],
    ids=[
        "version",
        "import",
        "forward-build",
        "backward-build",
        "fp32-version",
        "fp32-import",
        "fp32-forward-build",
    ],
)
def test_the_gluon_basis_where_it_cannot_run_warns_once_and_runs_the_triton_kernels(
    fails, dtype, monkeypatch
):
    """On a tested GPU, a Gluon that cannot be imported, or a Gluon kernel that cannot
    be built (its forward, or its backward after a Gluon forward) gives one
    ISLAFallbackWarning naming the Gluon kernel basis and the versions, and an untested
    Triton one ISLAReferencePathWarning naming the tested ones (a path by design, not a
    fallback), and the Triton kernels' basis and gradients bit for bit, from then on:
    for a 16-bit MLP and for a float32 one (whose backward is the Triton kernel's
    anyway)."""
    import sys

    from physicsnemo.experimental.models.isla import _fallback
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis
    from physicsnemo.experimental.models.isla import _fused_basis_gluon as gluon
    from physicsnemo.experimental.models.isla._triton import triton

    step, want = _gluon_fallback_case(monkeypatch, dtype)

    class _Refused:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise triton.runtime.errors.OutOfResources(
                    1 << 20, 1 << 16, "shared memory"
                )

            return launch

    if fails == "version":
        monkeypatch.setattr(fused_basis, "GLUON_TRITON_VERSIONS", ("0.0.0",))
    elif fails == "import":
        monkeypatch.setitem(sys.modules, "triton.experimental.gluon", None)
        monkeypatch.delitem(sys.modules, gluon.__name__)
    else:
        kernel = (
            "_basis_bwd_kernel"
            if fails == "backward build"
            else "_basis_fwd32_kernel"
            if dtype == torch.float32
            else "_basis_fwd_kernel"
        )
        monkeypatch.setattr(gluon, kernel, _Refused())
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = step()
        again = step()
    fallbacks = _gluon_warnings(record)
    paths = [
        m
        for m in _gluon_warnings(record, _fallback.ISLAReferencePathWarning)
        if "Gluon" in m
    ]
    if fails == "version":
        assert not fallbacks and len(paths) == 1, (fallbacks, paths)
        assert (
            "the Gluon kernel basis runs only on the Triton versions it is tested on "
            f"(0.0.0), not on Triton {triton.__version__}"
        ) in paths[0]
    else:
        assert len(fallbacks) == 1 and not paths, (fallbacks, paths)
        assert "the Gluon kernel basis cannot be built" in fallbacks[0]
        assert (
            f"Triton {triton.__version__}" in fallbacks[0]
            and f"torch {torch.__version__}" in fallbacks[0]
        )
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert all(torch.equal(a, b) for a, b in zip(again, want))


@pytest.mark.cuda
@requires_gluon
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_the_gluon_basis_on_an_untested_gpu_runs_the_triton_kernels_silently(
    dtype, monkeypatch
):
    """On a GPU the Gluon kernels are not tested on (by design, not a degradation) the
    16-bit and the float32 fused basis run on the Triton kernels, with no warning."""
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis
    from physicsnemo.experimental.models.isla import _fused_basis_gluon as gluon

    step, want = _gluon_fallback_case(monkeypatch, dtype)
    monkeypatch.setattr(fused_basis, "_capability", lambda device: (9, 0))
    monkeypatch.setattr(gluon, "forward", None)
    monkeypatch.setattr(gluon, "backward_parts", None)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = step()
    assert not _gluon_warnings(record)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


@pytest.mark.skipif(not HAS_TRITON, reason="needs Triton")
def test_the_gluon_kernels_apply_only_where_they_are_tested(monkeypatch):
    """``gluon_kernels`` (CPU, the GPU's capability forced, the kernels' module a stand-in,
    so that the guard is tested whatever Gluon the installed Triton has): the Gluon
    kernels apply to a 16-bit MLP of 64 or 128 hidden units whose backward fits a
    multiprocessor's tensor memory, forward and backward, and to a float32 MLP's forward
    where one program fits a multiprocessor, on a tested CUDA GPU with a tested Triton; a
    float32 backward, another width, an untested GPU or ROCm take the Triton kernels
    silently; a tested GPU with an untested Triton takes them with one
    ISLAReferencePathWarning, and a Gluon that cannot be imported with one
    ISLAFallbackWarning, for the rest of the process."""
    import sys
    import types

    from physicsnemo.experimental.models.isla import _fallback, _triton
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis

    monkeypatch.setattr(_triton, "float32_dot_precision", lambda device: "ieee")
    name = "physicsnemo.experimental.models.isla._fused_basis_gluon"
    stand_in = types.ModuleType(name)
    stand_in.TMEM_COLUMNS = 512
    ### The backward's columns, as _fused_basis_gluon.tmem_columns counts them (h1, h2, dW2, dW1, two 16-wide bias sums, dW3).
    stand_in.tmem_columns = lambda meta, backward: (
        3 * meta["HID"] + meta["GP"] + 32 + meta["F"]
    )
    ### The float32 forward's programs per multiprocessor (none where one does not fit its shared memory).
    stand_in.float32_occupancy = lambda meta, device: (
        (4, 128) if meta["HID"] <= 128 else (0, 0)
    )
    monkeypatch.setitem(sys.modules, name, stand_in)
    monkeypatch.setattr(_fallback, "_DISABLED", {})
    monkeypatch.setattr(fused_basis, "_UNTESTED_TOLD", set())
    monkeypatch.setattr(
        fused_basis, "GLUON_TRITON_VERSIONS", (fused_basis.triton.__version__,)
    )
    monkeypatch.setattr(fused_basis, "_capability", lambda device: (10, 0))
    monkeypatch.setattr(torch.version, "hip", None)
    dev = torch.device("cuda", 0)
    meta = dict(NARROW=True, HID=64, GP=16, F=16)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert fused_basis.gluon_kernels(dev, meta) is stand_in
        assert fused_basis.gluon_kernels(dev, dict(meta, HID=128)) is stand_in
        assert fused_basis.gluon_kernels(dev, dict(meta, NARROW=False)) is stand_in
        assert (
            fused_basis.gluon_kernels(dev, dict(meta, NARROW=False, HID=32)) is stand_in
        )
        assert fused_basis.gluon_kernels(dev, dict(meta, NARROW=False), True) is None
        assert fused_basis.gluon_kernels(dev, dict(meta, NARROW=False, HID=256)) is None
        assert fused_basis.gluon_kernels(dev, meta, True) is stand_in
        with monkeypatch.context() as m:
            ### Under float32 emulation the float32 forward takes the Triton kernel's bf16x6 dots.
            m.setattr(_triton, "float32_dot_precision", lambda device: "bf16x6")
            assert fused_basis.gluon_kernels(dev, dict(meta, NARROW=False)) is None
            assert fused_basis.gluon_kernels(dev, meta) is stand_in
        assert fused_basis.gluon_kernels(dev, dict(meta, HID=32)) is None
        assert fused_basis.gluon_kernels(dev, dict(meta, HID=128, F=128)) is None
        with monkeypatch.context() as m:
            m.setattr(fused_basis, "_capability", lambda device: (9, 0))
            assert fused_basis.gluon_kernels(dev, meta) is None
            m.setattr(fused_basis, "_capability", lambda device: (10, 3))
            m.setattr(torch.version, "hip", "7.0")
            assert fused_basis.gluon_kernels(dev, meta) is None
        assert not _gluon_warnings(record)
        with monkeypatch.context() as m:
            ### An exact version string: a local build of a tested release is untested.
            m.setattr(
                fused_basis.triton,
                "__version__",
                fused_basis.triton.__version__ + "+git0123abc",
            )
            assert fused_basis.gluon_kernels(dev, meta) is None
            assert fused_basis.gluon_kernels(dev, meta) is None
        paths = _gluon_warnings(record, _fallback.ISLAReferencePathWarning)
        assert len(paths) == 1 and "+git0123abc;" in paths[0]
        assert not _gluon_warnings(record) and _fallback.enabled(fused_basis._GLUON)
        monkeypatch.setitem(sys.modules, "triton.experimental.gluon", None)
        monkeypatch.delitem(sys.modules, name)
        assert fused_basis.gluon_kernels(dev, meta) is None
        assert (
            fused_basis.gluon_kernels(dev, meta) is None
        )  # for the rest of the process
    messages = _gluon_warnings(record)
    assert len(messages) == 1 and "ImportError" in messages[0].replace(
        "ModuleNotFoundError", "ImportError"
    ), messages


@pytest.mark.parametrize(
    "hid,want", [(64, (4, 128)), (128, (1, 255)), (16, (16, 32)), (256, (0, 0))]
)
def test_the_float32_gluon_forward_fills_a_multiprocessor(hid, want, monkeypatch):
    """``float32_occupancy`` on a Blackwell multiprocessor's properties (CPU, the device
    properties forced; the kernels' module needs Gluon): as many programs as its shared
    memory holds, at most its threads' worth, and the register file split among them.
    At 64 hidden units 4 programs of 128 registers; at 128 one (registers capped at
    255); at 16 the threads bound it (16 programs of 4 warps); at 256 none fits."""
    import types

    gluon = pytest.importorskip(
        "physicsnemo.experimental.models.isla._fused_basis_gluon"
    )
    props = types.SimpleNamespace(
        shared_memory_per_multiprocessor=233472,
        shared_memory_per_block_optin=232448,
        regs_per_multiprocessor=65536,
        max_threads_per_multi_processor=2048,
        warp_size=32,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    meta = dict(HID=hid, F=16, GP=16)
    assert gluon.float32_occupancy(meta, torch.device("cuda", 0)) == want


@pytest.mark.cuda
@requires_cuda_triton
def test_tree_read_pairs_fused_takes_the_reference_basis_when_the_geometry_requires_grad(
    monkeypatch,
):
    """On CUDA ``tree_read_pairs(kernel="fused")`` with prediction points that require
    a gradient builds the basis on the reference path, whose pair invariants carry
    it: the reference's basis and its gradient in the points, bitwise and nonzero,
    and the fused basis kernel is not called."""
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis

    calls = []
    real = fused_basis.fused_kernel_basis

    def spy(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(fused_basis, "fused_kernel_basis", spy)
    torch.manual_seed(0)
    dev = torch.device("cuda")
    pts, nrm, w, g = (t.float().to(dev) for t in cloud(500, seed=3))
    q = cloud(150, seed=7, scale=(4.0,) * 3)[0].float().to(dev)
    kw = dict(
        query_n=torch.nn.functional.normalize(q, dim=-1)[None],
        query_wall=0.1 + torch.rand(1, 150, device=dev),
        boundary_r=pts[None],
        boundary_n=nrm[None],
        boundary_vecs=None,
        log_frac=torch.log(w / w.sum())[None],
        g_unit=torch.nn.functional.normalize(g, dim=-1)[None, None],
        theta=0.5,
        eps=1e-12,
    )
    basis = _KernelBasis(kernel_geo_width(1, 0)).to(dev)
    out = []
    for kernel in ("reference", "fused"):
        q_r = q[None].clone().requires_grad_(True)
        pairs = tree_read_pairs(basis, kernel=kernel, query_r=q_r, **kw)
        seed = torch.randn(
            pairs.basis.shape, device=dev, generator=torch.Generator(dev).manual_seed(2)
        )
        out.append(
            (pairs.basis, torch.autograd.grad((pairs.basis * seed).sum(), q_r)[0])
        )
    assert not calls
    (ref, g_ref), (fus, g_fus) = out
    assert (
        torch.equal(ref, fus)
        and torch.equal(g_ref, g_fus)
        and bool(g_ref.abs().max() > 0)
    )


@pytest.mark.cuda
@requires_cuda_triton
def test_tree_read_pairs_fused_on_cuda_builds_the_basis_in_the_fused_kernel(
    monkeypatch, no_tf32_matmul
):
    """On CUDA ``tree_read_pairs(kernel="fused")`` builds the basis with the fused
    basis kernel: the reference's plan, and its basis to float32 roundoff; so does
    one range of points (``walk_range_pairs``, as :meth:`ISLA.query_chunks` reads)."""
    from physicsnemo.experimental.models.isla import _fused_basis as fused_basis

    calls = []
    real = fused_basis.fused_kernel_basis

    def spy(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(fused_basis, "fused_kernel_basis", spy)
    torch.manual_seed(0)
    dev = torch.device("cuda")
    pts, nrm, w, g = (t.float().to(dev) for t in cloud(500, seed=3))
    q = cloud(150, seed=7, scale=(4.0,) * 3)[0].float().to(dev)
    kw = dict(
        query_r=q[None],
        query_n=torch.nn.functional.normalize(q, dim=-1)[None],
        query_wall=0.1 + torch.rand(1, 150, device=dev),
        boundary_r=pts[None],
        boundary_n=nrm[None],
        boundary_vecs=None,
        log_frac=torch.log(w / w.sum())[None],
        g_unit=torch.nn.functional.normalize(g, dim=-1)[None, None],
        theta=0.5,
        eps=1e-12,
    )
    basis = _KernelBasis(kernel_geo_width(1, 0)).to(dev)
    ref = tree_read_pairs(basis, kernel="reference", **kw)
    assert not calls
    fus = tree_read_pairs(basis, kernel="fused", **kw)
    assert len(calls) == 1
    assert torch.equal(ref.plan.qi.long(), fus.plan.qi.long())
    assert torch.equal(ref.plan.bj.long(), fus.plan.bj.long())
    scale = float(ref.basis.abs().max())
    assert torch.allclose(fus.basis, ref.basis, rtol=1e-5, atol=1e-5 * scale)
    ref, fus = (
        tree_read.walk_range_pairs(
            basis,
            tree_read.walk_points_range(
                tree_read.tree_read_walk(kernel=k, walk_points=False, **kw), 40, 110
            ),
        )
        for k in ("reference", "fused")
    )
    assert len(calls) == 2
    assert torch.equal(ref.plan.qi.long(), fus.plan.qi.long())
    assert torch.equal(ref.plan.bj.long(), fus.plan.bj.long())
    assert torch.allclose(fus.basis, ref.basis, rtol=1e-5, atol=1e-5 * scale)
