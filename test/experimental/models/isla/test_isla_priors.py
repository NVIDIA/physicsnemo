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

"""ISLA's prior fields (``prior_schema``), with ``prior_residual`` and ``prior_affine``.

A prior is a known approximation of the solution, declared like an output (rank 0 or
1, units) and read from an interior task's prediction points' point data (a surface
task's prediction points are its wall cells, read from the cell data), where an output
adds it in physical units (``prior_residual``), its only use there, and may take it
with a learned per-case gain (``prior_affine``). Its boundary values are boundary
data, read where a condition declares them (``boundary_schemas``). The toy priors
here are a scalar and a vector with units.

With no prior declared the model is the model without them: the same modules,
parameters, state dict, RNG draws and outputs. With priors, every other parameter keeps
its initial value, the RNG stream after construction is unchanged, the model at
construction computes the function without priors (plus the residual priors), and with
the priors' matrices awake every covariance contract and the similarity hold, every
parameter gets a gradient and ``query_chunks`` gives the forward pass's gradients.
Tests marked with ``TASK`` run on both tasks. Tolerances are absolute.
"""

import pytest
import torch
from tensordict import TensorDict

from physicsnemo.core.module import Module
from physicsnemo.experimental.models.isla import ISLA
from physicsnemo.mesh import Mesh
from test.experimental.models.isla._marks import requires_cuda
from test.experimental.models.isla._meshes import (
    cloud,
    law,
    live,
    orthogonal,
    outputs,
    same,
    soup,
    transform,
)

D = torch.float64
#: The priors' parameters, zero at construction.
PRIOR_PARAMS = ("prior_affine_head.",)
OUT = {
    "p": {"rank": 0, "units": {"U": 2}},
    "v": {"rank": 1, "units": {"U": 1}},
    "w": {"rank": 1},
    "pv": {"rank": 1, "parity": "odd"},
}
KW = dict(
    output_schema=OUT,
    boundary_schemas={
        "inlet": {"u": {"rank": 1, "units": {"U": 1}, "defines": "U"}},
        "wall": {},
    },
    global_schema={"g": {"rank": 1}},
    hidden=32,
    n_layers=2,
    n_slices=8,
    interior=True,
)
#: A vector and a scalar prior with units.
PRIORS = {
    "prior.velocity": {"rank": 1, "units": {"U": 1}},
    "prior.pressure": {"rank": 0, "units": {"U": 2}},
}
#: The priors' boundary values as boundary data: every condition declares them first.
BOUNDARY = {
    name: {**PRIORS, **fields} for name, fields in KW["boundary_schemas"].items()
}
RESIDUAL = {"v": "prior.velocity", "p": "prior.pressure"}
FORMS = {
    "residual": {"prior_residual": RESIDUAL},
    #: The residual with a per-case gain on both outputs.
    "affine": {"prior_residual": RESIDUAL, "prior_affine": ["p", "v"]},
}
EVERY = pytest.mark.parametrize("form", list(FORMS))
#: The interior task, and the surface task predicting at the wall's cells.
TASK = pytest.mark.parametrize("interior", [True, False], ids=["interior", "surface"])


def _fresh(form=None, **kw):
    torch.manual_seed(0)
    if form is None:
        return ISLA(**{**KW, **kw})
    return ISLA(**{**KW, "prior_schema": PRIORS, **FORMS[form], **kw})


def _wake_prior_head(model, seed: int = 0, prefixes=PRIOR_PARAMS):
    """``model`` with the parameters ``prefixes`` names (the prior gain's head, zero at
    construction) given seeded random values (``randn * 0.3``); returns the model."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.startswith(prefixes):
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.3)
    return model


def _model(form=None, theta=0.0, **kw):
    m = live(_fresh(form, **kw).double().eval())
    if m.interior:  # a surface task has no boundary read
        m.tree_read_theta = theta
    return _wake_prior_head(m)


def _priors(n: int, g: torch.Generator, dtype=D) -> dict:
    return {
        "prior.velocity": torch.randn(n, 3, generator=g, dtype=dtype),
        "prior.pressure": torch.randn(n, generator=g, dtype=dtype),
    }


def _td(flat: dict, n: int) -> TensorDict:
    """A flat ``{dotted name: tensor}`` mapping as nested point or cell data."""
    td = TensorDict(batch_size=[n])
    for k, v in flat.items():
        td.set(tuple(k.split(".")), v)
    return td


def _flat(data: TensorDict) -> dict:
    return {
        (".".join(k) if isinstance(k, tuple) else k): data[k]
        for k in data.keys(include_nested=True, leaves_only=True)
    }


def _case(nq=30, seed=0, dtype=D):
    g = torch.Generator().manual_seed(seed + 50)
    meshes = {}
    for k, (name, n) in enumerate(zip(("inlet", "wall"), (70, 50))):
        pts, nrm, w, drv = cloud(n, seed=seed + k, dtype=dtype)
        data = _priors(n, g, dtype)
        if name == "inlet":
            data["u"] = torch.randn(n, 3, generator=g, dtype=dtype) + 2.0
        pts[:, 0] += 5.0 * k
        meshes[name] = soup(pts, nrm, w, cell_data=dict(_td(data, n).items()))
    q = torch.randn(nq, 3, generator=g, dtype=dtype) * 3
    return meshes, {"g": drv}, Mesh(points=q, point_data=_td(_priors(nq, g, dtype), nq))


def _run(m, meshes, gd, q, grad=False):
    """The outputs at the points ``q``, or with ``q`` None at the wall's cells."""
    where = (
        {"prediction_points": q}
        if q is not None
        else {"prediction_boundaries": ["wall"]}
    )
    with torch.set_grad_enabled(grad):
        return outputs(m(boundary_meshes=meshes, global_data=gd, **where))


def _task_case(interior, **kw):
    """The case, with no prediction points for the surface task."""
    meshes, gd, q = _case(**kw)
    return meshes, gd, q if interior else None


def _bare(q):
    """The points without their priors, for a model without priors."""
    return q.points if q is not None else None


def _at_points(meshes, q) -> dict:
    """The prediction points' fields: the points', or the wall cells'."""
    return _flat(q.point_data if q is not None else meshes["wall"].cell_data)


def _moved(m, meshes, gd, q, R, shift, scale=1.0, speed=1.0):
    """The case under ``x -> scale R x + shift``, with every velocity (the inlet's and
    the velocity prior) times ``speed`` and the pressure prior times ``speed**2``."""
    specs = {**m.boundary_schemas["inlet"], **m.prior_schema}

    def fields(data):
        out = {}
        for name, t in _flat(data).items():
            if name in ("u", "prior.velocity"):
                t = t * speed
            elif name == "prior.pressure":
                t = t * speed**2
            out[name] = t
        return _td(out, data.batch_size[0])

    moved = {}
    for k, mesh in meshes.items():
        t = transform(mesh, R, shift, scale=scale, specs=specs)
        moved[k] = Mesh(points=t.points, cells=t.cells, cell_data=fields(t.cell_data))
    if q is None:
        return moved, {"g": gd["g"] @ R.T}, None
    qd = fields(q.point_data)
    qd["prior", "velocity"] = qd["prior", "velocity"] @ R.T
    return (
        moved,
        {"g": gd["g"] @ R.T},
        Mesh(points=scale * q.points @ R.T + shift, point_data=qd),
    )


@TASK
def test_no_prior_is_the_model_without_priors(interior):
    """With the defaults no module, parameter or buffer of the priors exists, the state
    dict and its metadata are those of a model built without naming them, the RNG
    stream after construction is the same, and point or cell data the model does not
    declare changes nothing."""
    kw = {**KW, "interior": interior}
    torch.manual_seed(0)
    base = ISLA(**kw)
    rng_base = torch.get_rng_state()
    torch.manual_seed(0)
    off = ISLA(**kw, prior_schema=None, prior_residual=None, prior_affine=None)
    assert torch.equal(rng_base, torch.get_rng_state())
    a, b = base.state_dict(), off.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert a._metadata == b._metadata
    assert not any(n.startswith(PRIOR_PARAMS) for n, _ in off.named_modules())
    assert off.prior_affine_head is None
    assert all(
        off._args["__args__"][k] is None
        for k in ("prior_schema", "prior_residual", "prior_affine")
    )
    meshes, gd, q = _task_case(interior)
    ### The base reads the boundaries without the undeclared prior cell data.
    bare = {
        k: Mesh(
            points=m.points,
            cells=m.cells,
            cell_data=_td(
                {n: t for n, t in _flat(m.cell_data).items() if n not in PRIORS},
                m.n_cells,
            ),
        )
        for k, m in meshes.items()
    }
    base, off = live(base.double().eval()), live(off.double().eval())
    assert same(_run(off, meshes, gd, q), _run(base, bare, gd, _bare(q)), atol=0.0)


@TASK
@EVERY
def test_priors_change_no_other_parameter_and_no_later_draw(form, interior):
    """Every other parameter keeps bitwise its initial value, the RNG stream after
    construction is the same as without priors, the priors' matrices are zero and the
    head keeps its width."""
    torch.manual_seed(0)
    base = ISLA(**{**KW, "interior": interior})
    rng_base = torch.get_rng_state()
    m = _fresh(form, interior=interior)
    assert torch.equal(rng_base, torch.get_rng_state())
    a, b = base.state_dict(), m.state_dict()
    assert all(torch.equal(b[k], a[k]) for k in a)
    extra = [k for k in b if k not in a]
    assert all(k.startswith(PRIOR_PARAMS) and not b[k].any() for k in extra)
    want = set()
    if form == "affine":
        want |= {"prior_affine_head.weight", "prior_affine_head.bias"}
    assert set(extra) == want
    assert m.head.out_features == base.head.out_features


@TASK
@EVERY
def test_the_points_prior_enters_only_as_the_residual(form, interior):
    """The points' priors (a surface task's: its prediction cells') reach the outputs
    only as the residual's base: changing them moves each residual output by its
    prior's change times one gain for the case (1 without prior_affine, the case's
    learned gain with it) and every other output not at all, so no seed and no basis
    reads them (1e-12). Every matrix that is zero at construction is awake."""
    m = _model(form, interior=interior)
    _wake_prior_head(
        m, seed=1, prefixes=tuple(n for n, p in m.named_parameters() if not p.any())
    )
    meshes, gd, q = _task_case(interior)
    flat = _at_points(meshes, q)
    new = {
        **flat,
        **_priors(len(flat["prior.pressure"]), torch.Generator().manual_seed(9)),
    }
    if interior:
        other_meshes, other = (
            meshes,
            Mesh(points=q.points, point_data=_td(new, q.n_points)),
        )
    else:
        wall = meshes["wall"]
        wall = Mesh(
            points=wall.points, cells=wall.cells, cell_data=_td(new, wall.n_cells)
        )
        other_meshes, other = {**meshes, "wall": wall}, None
    a, b = _run(m, meshes, gd, q), _run(m, other_meshes, gd, other)
    for name in OUT:
        prior = RESIDUAL.get(name)
        if prior is None:
            torch.testing.assert_close(a[name], b[name], atol=1e-12, rtol=0, msg=name)
            continue
        dp = new[prior] - flat[prior]
        dy = b[name] - a[name]
        gain = (dy * dp).sum() / dp.square().sum()
        if name not in FORMS[form].get("prior_affine", []):
            torch.testing.assert_close(gain, gain.new_tensor(1.0), atol=1e-12, rtol=0)
        assert gain.abs() > 1e-6, name
        torch.testing.assert_close(dy, gain * dp, atol=1e-12, rtol=0, msg=name)


@TASK
@EVERY
def test_at_construction_the_model_is_the_one_without_priors(form, interior):
    """A freshly built model gives bitwise the outputs of the model without priors;
    with ``prior_residual`` they are those outputs plus the priors, in physical units."""
    meshes, gd, q = _task_case(interior)
    base = live(_fresh(interior=interior).double().eval())
    m = live(_fresh(form, interior=interior).double().eval())
    want = _run(base, meshes, gd, _bare(q))
    got = _run(m, meshes, gd, q)
    residual = FORMS[form].get("prior_residual", {})
    affine = FORMS[form].get("prior_affine", [])
    for name, prior in residual.items():
        if name not in affine:  # an affine prior starts at gain zero
            want[name] = want[name] + _at_points(meshes, q)[prior]
    assert same(got, want, atol=0.0)


@TASK
@EVERY
@pytest.mark.parametrize("improper", [False, True], ids=["rotation", "reflection"])
def test_every_output_is_covariant(form, improper, interior):
    """Under a rotation and a reflection with a translation of 100 length units, the
    priors transformed with the case (the vector prior rotated), each output transforms
    by its rank and parity (1e-10)."""
    m = _model(form, interior=interior)
    meshes, gd, q = _task_case(interior)
    base = _run(m, meshes, gd, q)
    R = orthogonal(3, 3, improper)
    shift = torch.tensor([100.0, -70.0, 110.0], dtype=D)
    out = _run(m, *_moved(m, meshes, gd, q, R, shift))
    for name, spec in m.output_schema.items():
        sign = torch.det(R) if spec.parity == "odd" else 1.0
        assert torch.allclose(
            out[name], sign * law(base[name], R, spec.rank), atol=1e-10, rtol=0.0
        ), name


@TASK
@EVERY
def test_similarity_with_declared_units(form, interior):
    """Lengths times 0.05 and speeds times 12 (the inlet's velocity and the velocity
    prior; the pressure prior times 144), with a rotation: each output scales by its
    units and rotates by its rank."""
    m = _model(form, interior=interior)
    meshes, gd, q = _task_case(interior)
    base = _run(m, meshes, gd, q)
    R = orthogonal(3, 4)
    s, c = 0.05, 12.0
    out = _run(
        m, *_moved(m, meshes, gd, q, R, torch.zeros(3, dtype=D), scale=s, speed=c)
    )
    for name, spec in m.output_schema.items():
        factor = c ** OUT[name].get("units", {}).get("U", 0)
        expected = law(base[name], R, spec.rank) * factor
        torch.testing.assert_close(
            out[name], expected, atol=1e-10 * expected.abs().max(), rtol=1e-9
        )


@TASK
def test_the_boundary_priors_reach_the_outputs(interior):
    """The outputs depend on the boundary's priors where the conditions declare them as
    boundary data (and only there: else they change no output bit). A surface task's
    are the inlet's, so that its prediction cells keep their own priors."""
    m = _model("residual", boundary_schemas=BOUNDARY, interior=interior)
    meshes, gd, q = _task_case(interior)
    base = _run(m, meshes, gd, q)
    g = torch.Generator().manual_seed(9)
    other = {
        k: Mesh(
            points=v.points,
            cells=v.cells,
            cell_data=_td({**_flat(v.cell_data), **_priors(v.n_cells, g)}, v.n_cells),
        )
        if interior or k == "inlet"
        else v
        for k, v in meshes.items()
    }
    changed = _run(m, other, gd, q)
    undeclared = _model("residual", interior=interior)
    assert same(
        _run(undeclared, other, gd, q), _run(undeclared, meshes, gd, q), atol=0.0
    )
    assert not torch.allclose(changed["v"], base["v"], atol=1e-6)


def test_boundary_priors_reach_the_pair_terms_and_the_carried_vectors(monkeypatch):
    """Declared first on every condition, the boundary's vector prior is every boundary
    token's first vector channel, the path of a posed vector: doubling it on the
    boundary doubles exactly that channel in the slice layers' vectors, in the boundary
    read's pair terms (rho.u, n_q.u) and in the read's carried vectors, and leaves every
    other channel bitwise."""
    import physicsnemo.experimental.models.isla.model as isla_model

    m = _model("residual", boundary_schemas=BOUNDARY)
    assert m._n_boundary_vecs == 2  # the prior, then the inlet's u
    seen = {"block": [], "pairs": [], "carried": []}
    m.blocks[0].register_forward_pre_hook(lambda _, a: seen["block"].append(a[6]))
    m.kernel_basis.register_forward_pre_hook(lambda _, a: seen["pairs"].append(a[0]))
    carried = isla_model.carried_sources
    monkeypatch.setattr(
        isla_model,
        "carried_sources",
        lambda *a: seen["carried"].append(carried(*a)) or seen["carried"][-1],
    )

    def probe(meshes):
        for v in seen.values():
            v.clear()
        _run(m, meshes, gd, q)
        n_inv = seen["pairs"][0].shape[-1]
        return (
            seen["block"][0],
            torch.cat(seen["pairs"])[
                :, n_inv - 4 :
            ],  # rho.u_0, rho.u_1, n_q.u_0, n_q.u_1
            seen["carried"][0].unflatten(-1, (-1, 3))[:, 2:],  # the two vector channels
        )

    meshes, gd, q = _case()
    doubled = {}
    for k, v in meshes.items():
        data = _flat(v.cell_data)
        data["prior.velocity"] = 2 * data["prior.velocity"]
        doubled[k] = Mesh(
            points=v.points, cells=v.cells, cell_data=_td(data, v.n_cells)
        )
    vecs, pairs, means = probe(meshes)
    vecs2, pairs2, means2 = probe(doubled)
    for a, b, first, rest in (
        (vecs, vecs2, (..., 0, slice(None)), (..., 1, slice(None))),
        (pairs, pairs2, (slice(None), [0, 2]), (slice(None), [1, 3])),
        (means, means2, (slice(None), 0), (slice(None), 1)),
    ):
        assert a[first].abs().max() > 0
        assert torch.equal(b[first], 2 * a[first]) and torch.equal(b[rest], a[rest])


@TASK
def test_the_residual_is_added_in_physical_units_before_the_stats(interior):
    """With output_stats the residual model's output, unstandardized, is the model's
    without the residual plus the prior in physical units."""
    stats = {"p": {"mean": 0.3, "std": 2.5}, "v": {"mean": [0.0, 0.0, 0.0], "std": 4.0}}
    meshes, gd, q = _task_case(interior)
    base = live(_fresh(output_stats=stats, interior=interior).double().eval())
    m = live(_fresh("residual", output_stats=stats, interior=interior).double().eval())
    a, b = _run(base, meshes, gd, _bare(q)), _run(m, meshes, gd, q)
    flat = _at_points(meshes, q)
    torch.testing.assert_close(
        b["v"] * 4.0, a["v"] * 4.0 + flat["prior.velocity"], atol=1e-12, rtol=0
    )
    torch.testing.assert_close(
        b["p"] * 2.5 + 0.3,
        a["p"] * 2.5 + 0.3 + flat["prior.pressure"],
        atol=1e-12,
        rtol=0,
    )


@TASK
def test_the_affine_prior_takes_one_gain_per_case(interior):
    """With prior_affine awake, the output moves with its prior at the points by one
    gain for the whole case (the same at every point, and nonzero), with no offset: a
    zero prior gives the output of the model without that residual."""
    stats = {"p": {"mean": 0.3, "std": 2.5}, "v": {"mean": [0.0, 0.0, 0.0], "std": 4.0}}

    def model(**kw):
        return _wake_prior_head(
            live(
                _fresh("affine", output_stats=stats, interior=interior, **kw)
                .double()
                .eval()
            )
        )

    m = model()
    meshes, gd, q = _task_case(interior)
    flat = _at_points(meshes, q)
    g = torch.Generator().manual_seed(3)
    dp = torch.randn(len(flat["prior.pressure"]), generator=g, dtype=D)
    moved = dict(flat, **{"prior.pressure": flat["prior.pressure"] + dp})
    zero = dict(flat, **{"prior.pressure": torch.zeros_like(dp)})

    def run(d):
        if interior:
            return _run(
                m, meshes, gd, Mesh(points=q.points, point_data=_td(d, q.n_points))
            )
        wall = meshes["wall"]
        wall = Mesh(points=wall.points, cells=wall.cells, cell_data=_td(d, len(dp)))
        return _run(m, {**meshes, "wall": wall}, gd, None)

    a, b, z = run(flat), run(moved), run(zero)
    gain = (b["p"] - a["p"]) * 2.5 / dp
    assert gain.abs().min() > 1e-6
    torch.testing.assert_close(gain, gain.mean().expand_as(gain), atol=1e-10, rtol=0)
    ### The same model with no pressure residual: a zero prior leaves no offset.
    plain = model(
        prior_schema={"prior.velocity": PRIORS["prior.velocity"]},
        prior_residual={"v": "prior.velocity"},
        prior_affine=["v"],
    )
    torch.testing.assert_close(
        z["p"], _run(plain, meshes, gd, q)["p"], atol=1e-12, rtol=0
    )


def test_a_surface_task_reads_each_prediction_cell_s_own_prior():
    """A surface task predicting on both boundaries gives, cell by cell, what it gives
    predicting on each alone: each cell's outputs read its own priors (1e-12)."""
    m = _model("affine", interior=False)
    meshes, gd, _ = _case()

    def run(on):
        with torch.no_grad():
            return outputs(
                m(boundary_meshes=meshes, prediction_boundaries=on, global_data=gd)
            )

    both, inlet, wall = run(["inlet", "wall"]), run(["inlet"]), run(["wall"])
    assert same(both, {k: torch.cat([inlet[k], wall[k]]) for k in both}, atol=1e-12)


@pytest.mark.parametrize("theta", [0.0, 1.0], ids=["exact", "forest"])
def test_a_point_is_independent_of_the_others_and_of_chunking(theta):
    """A prefix, one point, any order and any chunking of the points give the same
    outputs (1e-11)."""
    m = _model("affine", theta=theta)
    meshes, gd, q = _case(nq=60)
    base = _run(m, meshes, gd, q)
    perm = torch.randperm(60, generator=torch.Generator().manual_seed(1))
    for rows in (slice(0, 20), slice(7, 8), perm):
        sub = Mesh(points=q.points[rows], point_data=q.point_data[rows])
        assert same(
            _run(m, meshes, gd, sub), {k: o[rows] for k, o in base.items()}, 1e-11
        )
    with torch.no_grad():
        counts = m.query_chunks(
            boundary_meshes=meshes, prediction_points=q, global_data=gd
        ).pair_counts
    m.query_chunk_pairs = int(counts.sum()) // 5
    assert same(_run(m, meshes, gd, q), base, atol=1e-11)


@TASK
@EVERY
def test_every_parameter_receives_a_gradient(form, interior):
    """A fresh model gives every parameter a gradient, the awake one a nonzero one to
    each new matrix, and query_chunks the forward pass's gradients."""
    meshes, gd, q = _task_case(interior)
    fresh = _fresh(form, interior=interior).double()
    sum(
        o.square().sum() for o in _run(fresh, meshes, gd, q, grad=True).values()
    ).backward()
    assert not [n for n, p in fresh.named_parameters() if p.grad is None]
    m = _model(form, interior=interior).train()
    sum(o.square().sum() for o in _run(m, meshes, gd, q, grad=True).values()).backward()
    ref = {n: p.grad.clone() for n, p in m.named_parameters()}
    dead = [n for n in ref if n.startswith(PRIOR_PARAMS) and not ref[n].abs().max() > 0]
    assert not dead, dead
    if not interior:
        return
    m.zero_grad(set_to_none=True)
    chunks = m.query_chunks(boundary_meshes=meshes, prediction_points=q, global_data=gd)
    for a in range(0, chunks.n_points, 11):
        sum(
            o.square().sum()
            for o in outputs(chunks(a, min(a + 11, chunks.n_points))).values()
        ).backward()
    chunks.backward()
    scale = max(float(g.abs().max()) for g in ref.values())
    for name, p in m.named_parameters():
        assert torch.allclose(p.grad, ref[name], rtol=1e-9, atol=1e-12 * scale), name


@TASK
def test_the_priors_are_data(interior):
    """The priors are data: a prior computed with autograd gets no gradient through
    the model, and query_chunks' chunks, which all read it, each run their backward
    pass."""
    meshes, gd, q = _task_case(interior)
    src = torch.ones((), dtype=D, requires_grad=True)
    fields = [mesh.cell_data for mesh in meshes.values()]
    for data in fields + ([q.point_data] if q is not None else []):
        for name in PRIORS:
            key = tuple(name.split("."))
            data[key] = data[key] * src
    m = _model("affine", interior=interior).train()
    sum(o.square().sum() for o in _run(m, meshes, gd, q, grad=True).values()).backward()
    assert src.grad is None
    if not interior:
        return
    chunks = m.query_chunks(boundary_meshes=meshes, prediction_points=q, global_data=gd)
    for a in range(0, chunks.n_points, 11):
        sum(
            o.square().sum()
            for o in outputs(chunks(a, min(a + 11, chunks.n_points))).values()
        ).backward()
    chunks.backward()
    assert src.grad is None


@TASK
@EVERY
def test_a_bf16_autocast_step_is_finite(form, interior):
    m = _wake_prior_head(live(_fresh(form, interior=interior)))
    meshes, gd, q = _task_case(interior, dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = _run(m, meshes, gd, q, grad=True)
    sum(o.float().square().sum() for o in out.values()).backward()
    assert all(torch.isfinite(o.float()).all() for o in out.values())
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


@TASK
def test_a_checkpoint_keeps_the_priors(tmp_path, interior):
    """``save`` and ``Module.from_checkpoint``: the loaded model declares the same
    priors and gives bitwise the same outputs."""
    m = _fresh("affine", interior=interior)
    _wake_prior_head(live(m))
    m.eval().save(str(tmp_path / "m.mdlus"))
    loaded = Module.from_checkpoint(str(tmp_path / "m.mdlus")).eval()
    loaded.tree_read_theta = m.tree_read_theta
    assert dict(loaded.prior_residual) == dict(m.prior_residual)
    assert loaded.prior_affine == ["p", "v"]
    assert list(loaded.prior_schema) == list(PRIORS)
    assert loaded.interior is interior
    meshes, gd, q = _task_case(interior, dtype=torch.float32)
    assert same(_run(loaded, meshes, gd, q), _run(m, meshes, gd, q), atol=0.0)


@EVERY
def test_a_reordered_prior_schema_loads_and_predicts_the_same(form):
    """No weight follows the prior fields' order (each output reads its prior by
    name), so a state dict loads into a model that declares its priors in another
    order, whose outputs are bitwise the same."""
    m = _model(form)
    reordered = dict(reversed(list(PRIORS.items())))
    other = ISLA(**{**KW, "prior_schema": reordered, **FORMS[form]}).double().eval()
    other.load_state_dict(m.state_dict())
    other.tree_read_theta = m.tree_read_theta
    meshes, gd, q = _task_case(True)
    assert same(_run(other, meshes, gd, q), _run(m, meshes, gd, q), atol=0.0)


@pytest.mark.cuda
@requires_cuda
def test_the_gain_head_draws_from_no_rng_under_a_cuda_default_device():
    """Under a CUDA default device, the gain's head is made there, and neither the CPU
    nor the CUDA RNG advances for it: every other parameter is bitwise the model's
    without it."""
    with torch.device("cuda"):
        torch.manual_seed(0)
        base = ISLA(**KW)
        states = torch.get_rng_state(), torch.cuda.get_rng_state()
        m = _fresh("affine")
        assert torch.equal(states[0], torch.get_rng_state())
        assert torch.equal(states[1], torch.cuda.get_rng_state())
    assert m.prior_affine_head.weight.is_cuda
    a, b = base.state_dict(), m.state_dict()
    assert all(torch.equal(b[k], a[k]) for k in a)


def test_refusals():
    """A residual without priors, a residual of other units or rank,
    an affine output without a residual, undefined units, a scale-defining prior, a
    prior with a scale, a prior no output takes, rank 2, units on a model without
    scales; at forward, bare points, a missing, misshapen or non-finite prior and, in a
    surface task, a non-finite prior at a cell and a boundary without its priors (an
    interior task reads none there)."""
    base = {**KW, "prior_schema": PRIORS}
    cases = [
        (dict(KW, prior_residual={"v": "prior.velocity"}), "declares none"),
        (dict(base, prior_residual={"v": "prior.pressure"}), "rank"),
        (dict(base, prior_residual={"w": "prior.velocity"}), "units"),
        (dict(base, prior_residual={"nope": "prior.velocity"}), "declared output"),
        (dict(base, prior_residual=["v"]), "mapping"),
        (
            dict(base, prior_residual={"v": "prior.velocity"}, prior_affine=["p"]),
            "not an output of prior_residual",
        ),
        (
            dict(base, prior_residual={"v": "prior.velocity"}, prior_affine="v"),
            "sequence",
        ),
        (
            dict(base, prior_residual=RESIDUAL, prior_affine=["p", "p"]),
            "more than once",
        ),
        (
            dict(KW, prior_schema={"a": {"rank": 0, "units": {"rho": 1}}}),
            "no field defines",
        ),
        (dict(KW, prior_schema={"a": {"rank": 1, "defines": "V"}}), "cannot define"),
        (
            dict(KW, prior_schema={"a": {"rank": 1, "scale": 0.5}}),
            "takes no scale",
        ),
        (dict(base, prior_residual={"v": "prior.velocity"}), "prior of no output"),
        (dict(KW, prior_schema={"a": {"rank": 2}}), "rank"),
    ]
    ### Units on a prior of a model that declares no scale to read them (a scale is
    ### refused on any model, above).
    unscaled = dict(
        KW,
        output_schema={"p": {"rank": 0}},
        boundary_schemas={"wall": {}},
        global_schema=None,
    )
    cases.append(
        (
            dict(unscaled, prior_schema={"a": {"rank": 0, "units": {"L": 1}}}),
            "declares no scale",
        )
    )
    for kw, match in cases:
        with pytest.raises((ValueError, TypeError, NotImplementedError), match=match):
            torch.manual_seed(0)
            ISLA(**kw)
    m = _fresh("residual").double()
    meshes, gd, q = _case()
    with pytest.raises(ValueError, match="point-cloud Mesh"):
        _run(m, meshes, gd, q.points)
    data = {k: v for k, v in _flat(q.point_data).items() if k != "prior.pressure"}
    with pytest.raises(ValueError, match="missing"):
        _run(m, meshes, gd, Mesh(points=q.points, point_data=_td(data, q.n_points)))
    bad = dict(
        _flat(q.point_data),
        **{"prior.velocity": _flat(q.point_data)["prior.velocity"][:, :2]},
    )
    with pytest.raises(ValueError, match="prior.velocity"):
        _run(m, meshes, gd, Mesh(points=q.points, point_data=_td(bad, q.n_points)))
    nan = dict(_flat(q.point_data))
    nan["prior.pressure"] = nan["prior.pressure"].clone()
    nan["prior.pressure"][3] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        _run(m, meshes, gd, Mesh(points=q.points, point_data=_td(nan, q.n_points)))
    cell_nan = {**meshes}
    wall = meshes["wall"]
    data = _flat(wall.cell_data)
    data["prior.pressure"] = data["prior.pressure"].clone()
    data["prior.pressure"][0] = float("inf")
    cell_nan["wall"] = Mesh(
        points=wall.points, cells=wall.cells, cell_data=_td(data, wall.n_cells)
    )
    stripped = {**meshes, "wall": Mesh(points=wall.points, cells=wall.cells)}
    surface = _fresh("residual", interior=False).double()
    with pytest.raises(ValueError, match="non-finite"):
        _run(surface, cell_nan, gd, None)
    with pytest.raises(ValueError, match="prior_schema"):
        _run(surface, stripped, gd, None)
    assert same(_run(m, cell_nan, gd, q), _run(m, meshes, gd, q), atol=0.0)


@EVERY
def test_a_surface_task_reads_priors_at_its_prediction_boundaries_only(form):
    """A surface task's prediction points are its prediction boundaries' cells, whose
    priors alone it reads: a boundary read as a condition only (the inlet) needs none,
    and its prior values, where given, change no output."""
    m = _model(form, interior=False)
    meshes, gd, _ = _case()
    inlet = meshes["inlet"]
    data = _flat(inlet.cell_data)
    want = _run(m, meshes, gd, None)
    bare = {k: t for k, t in data.items() if k not in PRIORS}
    shifted = {k: t + 5.0 if k in PRIORS else t for k, t in data.items()}
    for given in (bare, shifted):
        mesh = Mesh(
            points=inlet.points, cells=inlet.cells, cell_data=_td(given, inlet.n_cells)
        )
        assert same(_run(m, {**meshes, "inlet": mesh}, gd, None), want, atol=0.0)
