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

"""ISLA's output gain, carried vectors and anchor distance (the class docstring's
*Notes*).

The gain multiplies every output by the exponential of a learned log-gain
(``head_log_gain``). The carried vectors (interior task): the last block's boundary
read carries, with each head's own weights, the sources' positions, normals and
boundary vector channels to the prediction points, whose even-parity rank-1 outputs
gain them as basis vectors (``head_read_carried``). The anchor distance (interior
task): the log of a prediction point's distance to a slice anchor is the log of its
root-mean-square distance to the slice's tokens, which has no pole at the anchor.

The two matrices are zero at construction and the last entries of the state dict.
Every contract of the model holds in float64 with them given random values:
covariance under rotations, reflections and translations, similarity, independence
of the boundary's representation, of the other prediction points and of chunking,
gradients (``query_chunks`` included), ``compile_blocks`` and a checkpoint's round
trip. Every tolerance is absolute unless a relative term is stated.
"""

import copy
import math

import pytest
import torch

import physicsnemo.experimental.models.isla._blocks as isla_blocks
from physicsnemo.core.module import Module
from physicsnemo.experimental.models.isla import ISLA
from physicsnemo.experimental.models.isla._blocks import (
    _geo_region,
    _relational_invariants,
    _SliceBlock,
)
from physicsnemo.experimental.models.isla._segment_softmax import segment_softmax_read
from physicsnemo.experimental.models.isla._tree_read import (
    walk_points_range,
    walk_range_pairs,
)
from physicsnemo.mesh import Mesh
from test.experimental.models.isla import _scales_cases as scales
from test.experimental.models.isla._geometry_cases import _oriented, _sphere
from test.experimental.models.isla._marks import requires_cuda_triton
from test.experimental.models.isla._meshes import (
    cloud,
    law,
    live,
    orthogonal,
    outputs,
    rescale_measures,
    same,
    soup,
    split_cells,
    transform,
    wake_gain_and_carried,
)

D = torch.float64
TASKS = pytest.mark.parametrize("interior", [False, True], ids=["surface", "interior"])
#: The gain's and the carried vectors' matrices, each zero at construction.
GAIN_AND_CARRIED = ("head_log_gain.", "head_read_carried.")
#: Two even-parity rank-1 outputs beside a scalar, an odd vector and a tensor.
OUT = {
    "p": {"rank": 0},
    "v": {"rank": 1},
    "w": {"rank": 1},
    "pv": {"rank": 1, "parity": "odd"},
    "ts": {"rank": 2, "symmetric": True},
}
KW = dict(
    output_schema=OUT,
    boundary_schemas={"inlet": {"u": {"rank": 1}}, "wall": {}},
    global_schema={"g": {"rank": 1}},
    hidden=32,
    n_layers=2,
    n_slices=8,
)
#: The same conditions with declared units: the inlet's vector is the source of the
#: scale U and of a derived direction, and the head runs in float32 under autocast.
UNITS = {
    "boundary_schemas": {
        "inlet": {"u": {"rank": 1, "units": {"U": 1}, "defines": "U"}},
        "wall": {},
    },
    "output_schema": {
        "p": {"rank": 0, "units": {"U": 2}},
        "v": {"rank": 1, "units": {"U": 1}},
    },
}


def _fresh(interior: bool = False, **kw):
    """The float32 model as built from seed 0."""
    torch.manual_seed(0)
    return ISLA(**{**KW, "interior": interior, **kw})


def _model(dim=3, K=1, vec=True, interior=False, theta=0.0, **kw):
    """A float64 model of two conditions (the inlet with a rank-1 field when ``vec``)
    in eval mode, its boundary read at ``theta`` and live, and its gain's and carried
    vectors' matrices awake."""
    kw = {
        "boundary_schemas": {"inlet": {"u": {"rank": 1}} if vec else {}, "wall": {}},
        "global_schema": {"g": {"rank": 1}} if K else None,
        "n_spatial_dims": dim,
        **kw,
    }
    m = _fresh(interior, **kw)
    if interior:
        m.tree_read_theta = theta
    return wake_gain_and_carried(live(m.double().eval()))


def _case(dim=3, vec=True, sizes=(70, 50), nq=30, seed=0, dtype=D):
    """The two conditions' meshes (apart, as parts of one boundary), the global
    direction and ``nq`` prediction points."""
    g = torch.Generator().manual_seed(seed + 50)
    meshes = {}
    for k, (name, n) in enumerate(zip(("inlet", "wall"), sizes)):
        pts, nrm, w, drv = cloud(n, d=dim, seed=seed + k, dtype=dtype)
        data = {}
        if vec and name == "inlet":
            data["u"] = torch.randn(n, dim, dtype=dtype, generator=g)
        pts[:, 0] += 5.0 * k
        meshes[name] = soup(pts, nrm, w, cell_data=data)
    q = torch.randn(nq, dim, dtype=dtype, generator=g) * 3
    return meshes, {"g": drv}, q


def _run(m, meshes, gd, q=None, grad=False):
    """The outputs: at the points ``q`` (interior) or at every cell (surface)."""
    q = q if m.interior else None
    with torch.set_grad_enabled(grad):
        return outputs(
            m(
                boundary_meshes=meshes,
                prediction_points=q,
                prediction_boundaries=None if m.interior else list(meshes),
                global_data=gd if m.global_schema else {},
            )
        )


def _moved(m, meshes, gd, q, R, shift):
    """The case under ``x -> R x + shift``, its vector fields and direction rotated."""
    moved = {
        k: transform(v, R, shift, specs=m.boundary_schemas[k])
        for k, v in meshes.items()
    }
    return moved, {"g": gd["g"] @ R.T}, q @ R.T + shift


def _gain_and_carried(m) -> dict:
    return {n: p for n, p in m.named_parameters() if n.startswith(GAIN_AND_CARRIED)}


def _without(m, name: str):
    """A copy of ``m`` with the matrix ``name`` zero, as at construction."""
    base = copy.deepcopy(m)
    with torch.no_grad():
        getattr(base, name).weight.zero_()
    return base


def _loss(out: dict):
    return sum(o.float().square().sum() for o in out.values())


@TASKS
def test_the_gain_and_carried_matrices_are_zero_and_the_state_dict_s_last_entries(
    interior,
):
    """The carried vectors' matrix (an interior task's) and then the gain's are built
    after every other module, so they are the last entries of the state dict (the
    order a checkpoint stores) and the last to draw from the RNG; both are zero at
    construction. A surface task, which has no boundary read, has the gain's alone."""
    m = _fresh(interior)
    last = ["head_read_carried.weight"] * interior + ["head_log_gain.weight"]
    state = m.state_dict()
    assert list(state)[-len(last) :] == last == list(_gain_and_carried(m))
    assert not any(state[k].any() for k in last)
    assert m.head_log_gain.out_features == len(OUT)
    assert (m.head_read_carried is None) == (not interior)


@TASKS
@pytest.mark.parametrize("vec", [False, True], ids=["no_vectors", "vectors"])
@pytest.mark.parametrize("K", [0, 1])
@pytest.mark.parametrize("dim", [2, 3])
def test_every_output_is_covariant(interior, vec, K, dim):
    """Under a rotation and under a reflection, each with a translation of 100 length
    units (the case spans about 10), a rank-r even output transforms as R^{(x)r}, the
    odd one picks up det R and the scalar is unchanged, in two and three dimensions,
    with and without a global direction and rank-1 boundary inputs (1e-10)."""
    m = _model(dim=dim, K=K, vec=vec, interior=interior)
    meshes, gd, q = _case(dim, vec)
    base = _run(m, meshes, gd, q)
    shift = torch.tensor([100.0, -70.0, 110.0], dtype=D)[:dim]
    for improper in (False, True):
        R = orthogonal(dim, 3, improper)
        out = _run(m, *_moved(m, meshes, gd, q, R, shift))
        for name, spec in m.output_schema.items():
            sign = torch.det(R) if spec.parity == "odd" else 1.0
            assert torch.allclose(
                out[name], sign * law(base[name], R, spec.rank), atol=1e-10, rtol=0.0
            ), (name, improper)


@TASKS
def test_similarity_with_declared_units(interior):
    """``test_isla_scales.py``'s similarity (lengths, velocities and densities each
    rescaled, with a rotation): every output is scaled by its declared units and
    rotated by its rank; the gain and the carried vectors' coefficients have no units."""
    m = wake_gain_and_carried(scales._model(interior=interior))
    meshes, gd, q = scales._case()
    q = q if interior else None
    s, c, r = 0.05, 12.0, 830.0
    R = orthogonal(3, 4)
    base = scales._run(m, meshes, gd, q)
    moved, gd2, q2 = scales._similar(m, meshes, gd, q, scales.SCHEMAS, s, c, r, R)
    out = scales._run(m, moved, gd2, q2)
    for name, spec in m.output_schema.items():
        units = scales.OUTPUTS[name].get("units", {})
        expected = law(base[name], R, spec.rank) * scales._factor(units, s, c, r)
        torch.testing.assert_close(
            out[name], expected, atol=1e-10 * expected.abs().max(), rtol=1e-9
        )


@TASKS
def test_the_boundary_s_representation_changes_nothing(interior):
    """A rescale of every measure, every inlet cell as two coincident half-measure
    copies, a permutation of the inlet's cells and the order of the mapping of
    conditions each leave the outputs unchanged (a surface task's follow the cells)."""
    m = _model(interior=interior)
    meshes, gd, q = _case()
    base = _run(m, meshes, gd, q)
    inlet = meshes["inlet"]
    n = inlet.n_cells
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    permuted = Mesh(
        points=inlet.points, cells=inlet.cells[perm], cell_data=inlet.cell_data[perm]
    )
    rows = {
        "rescaled": torch.arange(n),
        "split": torch.arange(n).repeat_interleave(2),
        "permuted": perm,
    }
    for name, other, tol in (
        ("rescaled", {k: rescale_measures(x, 137.0) for k, x in meshes.items()}, 1e-9),
        ("split", {**meshes, "inlet": split_cells(inlet)}, 1e-10),
        ("permuted", {"wall": meshes["wall"], "inlet": permuted}, 1e-10),
    ):
        want = base
        if not interior:
            want = {k: torch.cat([v[:n][rows[name]], v[n:]]) for k, v in base.items()}
        assert same(_run(m, other, gd, q), want, atol=tol), name


@pytest.mark.parametrize("theta", [0.0, 1.0], ids=["exact", "forest"])
def test_a_point_is_independent_of_the_others_and_of_chunking(theta):
    """A prediction is that of its point alone, under the exact read and through the
    forest: a prefix, one point, any order of the points and any chunking of the
    forward's points give the same outputs (1e-11, another summation order)."""
    m = _model(interior=True, theta=theta)
    meshes, gd, q = _case(nq=60)
    base = _run(m, meshes, gd, q)
    assert all(torch.isfinite(o).all() for o in base.values())
    perm = torch.randperm(60, generator=torch.Generator().manual_seed(1))
    for rows in (slice(0, 20), slice(7, 8), perm):
        assert same(
            _run(m, meshes, gd, q[rows]), {k: o[rows] for k, o in base.items()}, 1e-11
        )
    with torch.no_grad():
        counts = m.query_chunks(
            boundary_meshes=meshes, prediction_points=q, global_data=gd
        ).pair_counts
    m.query_chunk_pairs = int(counts.sum()) // 5
    assert same(_run(m, meshes, gd, q), base, atol=1e-11)


@TASKS
def test_every_parameter_receives_a_gradient(interior):
    """One backward pass of a freshly built model gives every parameter a gradient,
    and with the two matrices awake every one of them a nonzero gradient; an interior
    model's ``query_chunks`` (the leaves' backward pass) gives the gradients of its
    forward pass."""
    fresh = _fresh(interior).double()
    meshes, gd, q = _case()
    _loss(_run(fresh, meshes, gd, q, grad=True)).backward()
    assert not [n for n, p in fresh.named_parameters() if p.grad is None]

    m = _model(interior=interior).train()
    _loss(_run(m, meshes, gd, q, grad=True)).backward()
    ref = {n: p.grad.clone() for n, p in m.named_parameters()}
    dead = [n for n in _gain_and_carried(m) if not ref[n].abs().amax(1).min() > 0]
    assert not dead, dead
    if not interior:
        return
    m.zero_grad(set_to_none=True)
    chunks = m.query_chunks(boundary_meshes=meshes, prediction_points=q, global_data=gd)
    for a in range(0, chunks.n_points, 11):
        _loss(outputs(chunks(a, min(a + 11, chunks.n_points)))).backward()
    chunks.backward()
    scale = max(float(g.abs().max()) for g in ref.values())
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.allclose(p.grad, ref[name], rtol=1e-9, atol=1e-12 * scale), name


@TASKS
@pytest.mark.parametrize("units", [False, True], ids=["plain", "units"])
def test_a_bf16_autocast_step_is_finite(interior, units):
    """A float32 model under bfloat16 autocast, without and with declared units (the
    head then runs in float32): finite outputs and gradients."""
    m = wake_gain_and_carried(live(_fresh(interior, **(UNITS if units else {}))))
    meshes, gd, q = _case(dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = _run(m, meshes, gd, q, grad=True)
    _loss(out).backward()
    assert all(torch.isfinite(o.float()).all() for o in out.values())
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


@TASKS
def test_a_checkpoint_keeps_the_gain_and_carried_matrices_and_resumes(
    interior, tmp_path
):
    """``save`` after a training step and ``Module.from_checkpoint``: the loaded model
    holds the same state dict, the two matrices among it, gives bitwise the same
    outputs and, resumed, the same next gradients."""
    m = _model(interior=interior).train()
    meshes, gd, q = _case()
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    _loss(_run(m, meshes, gd, q, grad=True)).backward()
    opt.step()
    ### from_checkpoint builds the model in float32 and loads the weights into it:
    ### float32-representable parameters make the float64 round trip exact.
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.float())
    m.eval().save(str(tmp_path / "m.mdlus"))
    loaded = Module.from_checkpoint(str(tmp_path / "m.mdlus")).double().eval()
    if interior:
        loaded.tree_read_theta = m.tree_read_theta
    a, b = m.state_dict(), loaded.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert all(a[k].any() for k in _gain_and_carried(m))
    assert same(_run(loaded, meshes, gd, q), _run(m, meshes, gd, q), atol=0.0)
    grads = []
    for model in (m, loaded):
        model.zero_grad(set_to_none=True)
        _loss(_run(model, meshes, gd, q, grad=True)).backward()
        grads.append({n: p.grad for n, p in model.named_parameters()})
    assert all(torch.equal(grads[0][n], grads[1][n]) for n in grads[0])


@TASKS
def test_the_gain_and_carried_matrices_pass_gradcheck(interior):
    """``torch.autograd.gradcheck`` in float64 of the outputs in the gain's and the
    carried vectors' matrices and, for an interior task, in the prediction points (the exact read,
    which is smooth), against central differences (``test_isla_gradcheck.py``'s
    step and tolerances, fast mode)."""
    m = _model(interior=interior)
    meshes, gd, q = _case(sizes=(20, 16), nq=6)
    names = list(_gain_and_carried(m))
    values = [
        p.detach().clone().requires_grad_(True) for p in _gain_and_carried(m).values()
    ]

    def fn(x, *weights):
        """Every output of the model with the two matrices at ``weights``."""
        out = torch.func.functional_call(
            m,
            dict(zip(names, weights)),
            kwargs=dict(
                boundary_meshes=meshes,
                prediction_points=x if interior else None,
                prediction_boundaries=None if interior else list(meshes),
                global_data=gd,
            ),
        )
        return torch.cat([o.reshape(-1) for o in outputs(out).values()])

    torch.manual_seed(0)  # the fast mode's random projections
    x = q.clone().requires_grad_(interior)
    assert torch.autograd.gradcheck(
        fn,
        (x, *values),
        eps=1e-6,
        atol=1e-7,
        rtol=1e-6,
        fast_mode=True,
        check_batched_grad=False,
    )


@pytest.mark.slow  # Inductor compiles two blocks' forwards and their reads
def test_compiled_blocks_match_eager():
    """``compile_blocks``: the blocks' forwards and passive reads (with the slices'
    spreads) compile, and the outputs are the eager model's up to the order of
    floating-point sums."""
    models = [
        wake_gain_and_carried(live(_fresh(True, compile_blocks=c).double().eval()))
        for c in (False, True)
    ]
    meshes, gd, q = _case()
    eager, compiled = (_run(m, meshes, gd, q) for m in models)
    assert len(models[1]._block_forwards) == len(models[1].blocks)
    assert models[1]._block_reads is not None
    assert same(compiled, eager, atol=1e-10)


@pytest.mark.slow  # Inductor compiles the whole surface model
def test_a_surface_model_with_the_gain_compiles_whole():
    """The surface task's whole model compiles in one graph with the gain awake
    (``ISLA.compile``, ``fullgraph``, dynamic shapes) and gives the eager model's
    outputs and gradients (float32, Inductor's reordered sums: 1e-4, for a gradient
    of its tensor's largest entry)."""
    torch._dynamo.reset()
    eager = wake_gain_and_carried(_fresh(False))
    model = copy.deepcopy(eager)
    model.compile(fullgraph=True, dynamic=True)
    meshes, gd, q = _case(dtype=torch.float32)
    results = []
    for m in (model, eager):
        out = _run(m, meshes, gd, q, grad=True)
        _loss(out).backward()
        results.append((out, {n: p.grad for n, p in m.named_parameters()}))
    (out, grads), (ref, ref_grads) = results
    assert same(out, ref, atol=1e-4, rtol=1e-4)
    assert grads.keys() == ref_grads.keys() and "head_log_gain.weight" in grads
    for n, g in ref_grads.items():
        tol = 1e-4 * max(1.0, float(g.abs().max()))
        torch.testing.assert_close(grads[n], g, atol=tol, rtol=1e-4, msg=n)


# --------------------------------------------------------------------------- the output gain
@TASKS
@pytest.mark.parametrize("stats", [False, True], ids=["plain", "output_stats"])
def test_the_gain_multiplies_the_output(interior, stats):
    """With ``head_log_gain`` awake, every output is that of the same weights with
    ``head_log_gain`` zero (a gain of one, as at construction) times ``exp(m)``,
    ``m = head_log_gain(LN(h)) / sqrt(hidden)`` one number per field and token
    (hidden is 32); with ``output_stats`` the product is formed before the
    standardization."""
    kw = {"output_stats": {"p": {"mean": 0.7, "std": 2.0}}} if stats else {}
    m = _model(interior=interior, **kw)
    base = _without(m, "head_log_gain")
    seen = []
    m.head_log_gain.register_forward_hook(lambda mod, i, o: seen.append(o[0]))
    meshes, gd, q = _case()
    out, ref = _run(m, meshes, gd, q), _run(base, meshes, gd, q)
    gain = seen[0] / 32**0.5
    assert len(seen) == 1 and gain.abs().max() > 0.1
    for o, name in enumerate(OUT):
        y, y0 = out[name], ref[name]
        if stats and name == "p":
            y, y0 = 2.0 * y + 0.7, 2.0 * y0 + 0.7
        g = torch.exp(gain[:, o]).reshape(-1, *(1,) * (y.dim() - 1))
        torch.testing.assert_close(y, y0 * g, atol=1e-12, rtol=1e-12)


@TASKS
@pytest.mark.parametrize("stats", [False, True], ids=["plain", "output_stats"])
def test_under_bf16_autocast_the_gain_is_float32(interior, stats):
    """A float32 model under bfloat16 autocast, without and with ``output_stats`` (the
    head then runs in float32): the gain's linear map reads and gives float32, and
    every output is the output at a zero ``head_log_gain`` times the float32
    exponential of it."""
    kw = {"output_stats": {"p": {"mean": 0.7, "std": 2.0}}} if stats else {}
    m = _model(interior=interior, **kw).float()
    base = _without(m, "head_log_gain")
    seen = []
    m.head_log_gain.register_forward_hook(lambda mod, i, o: seen.append((i[0], o[0])))
    meshes, gd, q = _case(dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, ref = _run(m, meshes, gd, q), _run(base, meshes, gd, q)
    ((h_n, gain),) = seen
    assert h_n.dtype == gain.dtype == torch.float32 and gain.abs().max() > 0.1
    for o, name in enumerate(OUT):
        y, y0 = out[name].float(), ref[name].float()
        if stats and name == "p":
            y, y0 = 2.0 * y + 0.7, 2.0 * y0 + 0.7
        g = torch.exp(gain[:, o] / 32**0.5).reshape(-1, *(1,) * (y.dim() - 1))
        torch.testing.assert_close(y, y0 * g, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------- the carried vectors
def test_without_an_even_vector_output_nothing_is_carried():
    """The carried vectors enter the even-parity rank-1 outputs only: without one the
    model has no ``head_read_carried``, the read carries nothing, and every parameter
    receives a gradient."""
    out = {"p": {"rank": 0}, "pv": {"rank": 1, "parity": "odd"}}
    m = _model(interior=True, output_schema=out).train()
    assert m.head_read_carried is None and list(_gain_and_carried(m)) == [
        "head_log_gain.weight"
    ]
    meshes, gd, q = _case()
    chunks = m.query_chunks(boundary_meshes=meshes, prediction_points=q, global_data=gd)
    assert chunks._carried is None
    _loss(_run(m, meshes, gd, q, grad=True)).backward()
    assert not [n for n, p in m.named_parameters() if p.grad is None]


def test_every_carried_vector_of_every_output_has_a_coefficient():
    """``head_read_carried`` has one row per even-parity rank-1 output and carried
    vector (8 heads, each the offset, the mean normal and the mean of the inlet's
    vector), and every row receives a nonzero gradient."""
    m = _model(interior=True).train()
    assert m.head_read_carried.out_features == 2 * 8 * 3 and m._n_carried == 24
    meshes, gd, q = _case()
    _loss(_run(m, meshes, gd, q, grad=True)).backward()
    assert m.head_read_carried.weight.grad.abs().amax(1).min() > 0


@pytest.mark.parametrize("theta", [0.0, 1.0], ids=["exact", "forest"])
def test_under_bf16_autocast_the_carried_offsets_are_float32(theta):
    """The carried values, their node means and the read's means of them stay in
    float32 under bfloat16 autocast: with the last read's logits reduced to the log
    measures (its query and kernel weights zero, so the states' rounding cannot move
    its weights), each head's offset ``r_q - ybar`` of a case 3 length units and more
    from the origin agrees with the float32 forward's to 1e-5 of its size (rounded
    to bfloat16, a mean position there is off by 1e-2)."""
    m = wake_gain_and_carried(live(_fresh(True).eval()))
    m.tree_read_theta = theta
    with torch.no_grad():
        m.kernel_reads[-1].query.weight.zero_()
        m.kernel_reads[-1].kernel.weight.zero_()
    meshes, gd, q = _case(dtype=torch.float32)
    shift = torch.tensor([30.0, 0.0, 0.0])
    meshes = {
        k: Mesh(points=x.points + shift, cells=x.cells, cell_data=x.cell_data)
        for k, x in meshes.items()
    }
    seen = []
    head = m._head
    m._head = lambda out, frame: (
        seen.append((out["r"], out["carried"])) or head(out, frame)
    )
    _run(m, meshes, gd, q + shift)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _run(m, meshes, gd, q + shift)
    (r, ref), (_, low) = seen
    assert ref.dtype == low.dtype == torch.float32 and r.norm(dim=-1).min() > 3
    u_ref, u_low = r[:, :, None] - ref[:, :, :, 0], r[:, :, None] - low[:, :, :, 0]
    size = u_ref.norm(dim=-1).max()
    assert (u_low - u_ref).abs().max() < 1e-5 * size
    assert (low - ref).abs().max() < 1e-5 * size  # the mean normals and vectors too


def test_prediction_s_carried_terms_are_the_training_einsum_s():
    """In prediction each carried output forms its terms in a fresh copy of the carried
    vectors and sums them (``_contract``'s ``overwrite_u``); with gradients one copy
    serves every output's einsum. In float64, with the carried matrices awake and two
    carried outputs, the two paths agree to rounding on every output."""
    m = _model(interior=True, theta=1.0)
    assert len(m._carried_outputs) == 2
    meshes, gd, q = _case()
    pred, train = _run(m, meshes, gd, q), _run(m, meshes, gd, q, grad=True)
    for k in pred:
        scale = float(train[k].abs().max())
        torch.testing.assert_close(
            pred[k], train[k].detach(), atol=1e-12 * scale, rtol=0
        )


def test_the_read_carries_each_head_s_weighted_means():
    """Through the forest: a node's carried values are the measure-weighted means of
    its cells' positions, normals (as summed, not renormalized) and vector channels;
    the read's carried channels are their means under the softmax weights of the
    learned values (the reference read of them as values of their own), and the
    learned update is bitwise the read's without them."""
    m = _model(interior=True, theta=1.0)
    meshes, gd, q = _case()
    with torch.no_grad():
        chunks = m.query_chunks(
            boundary_meshes=meshes, prediction_points=q, global_data=gd
        )
        read, kv, carried = m.kernel_reads[-1], chunks._sources[-1], chunks._carried
        walk = chunks._walk
        forest, n = walk.forests[0], walk.n_cells
        assert carried.shape == (n + forest.n_nodes, 3 * 3) and forest.n_nodes > 1
        for node in range(forest.n_nodes):
            a, c = int(forest.range_start[node]), int(forest.range_count[node])
            cells = forest.cells[a : a + c]
            w = walk.omega[cells, None]
            mean = (w * carried[cells]).sum(0) / w.sum()
            torch.testing.assert_close(carried[n + node], mean, atol=1e-13, rtol=0.0)
        ### a mean normal is shorter than a unit normal
        assert carried[n:, 3:6].norm(dim=-1).min() < 0.99
        q_tokens, q_wall = m._query_tokens(
            chunks._query,
            chunks._surface,
            chunks._log_w,
            chunks._g_unit,
            chunks._g_scalars,
            chunks._gauge,
            chunks._like,
        )
        pairs = walk_range_pairs(
            m.kernel_basis,
            walk_points_range(
                walk, 0, chunks.n_points, q_tokens["n_hat"], q_wall, q_tokens["r"]
            ),
            log_shift=chunks._log_shift,
            condition_shift=chunks._condition_shift,
        )
        assert pairs.n_pairs_node > 0
        h_q = torch.randn(
            chunks.n_points, 32, dtype=D, generator=torch.Generator().manual_seed(0)
        )
        delta, means = read.read(kv, h_q, pairs, carried=carried)
        assert torch.equal(read.read(kv, h_q, pairs), delta)
        ref = segment_softmax_read(
            pairs.basis @ read.kernel.weight.t(),
            pairs.src_log_m[pairs.plan.bj.long()],
            read.query(read.norm_q(h_q)).view(-1, 8, 4),
            kv[:, :32].reshape(-1, 8, 4),
            carried[:, None].expand(-1, 8, -1),
            pairs.plan,
        )
        torch.testing.assert_close(means, ref, atol=1e-13, rtol=0.0)


def _duct(n: int = 12, swirl: bool = True):
    """A conical duct about the z axis with the rotations of the ``n``-gon as its
    symmetries: the wall between rings of radius 1 at ``z = 0`` and 2 at ``z = 2``
    (each flat panel as four triangles about its centre, normals towards the axis)
    and the inlet disc at ``z = 0`` (a fan, normals along ``+z``), which carries the
    tangential field ``u`` (a swirl; with ``swirl`` off its radial counterpart, which
    the reflection about each panel's meridional plane also keeps). The prediction
    points lie in those planes, as their nearest boundary points then do."""
    a = torch.arange(n, dtype=D) * (2 * math.pi / n)
    ring = torch.stack([torch.cos(a), torch.sin(a), torch.zeros(n, dtype=D)], -1)
    top = 2 * ring + torch.tensor([0.0, 0.0, 2.0], dtype=D)
    k = torch.arange(n)
    nxt = (k + 1) % n
    ### vertices: the lower ring, the upper ring, the panels' centres, the disc's centre
    centres = (ring + ring[nxt] + top + top[nxt]) / 4
    points = torch.cat([ring, top, centres, torch.zeros(1, 3, dtype=D)])
    lo, hi, c = k, n + k, 2 * n + k
    lo2, hi2 = nxt, n + nxt
    wall = torch.cat(
        [
            torch.stack(t, -1)
            for t in ((c, lo, lo2), (c, lo2, hi2), (c, hi2, hi), (c, hi, lo))
        ]
    )
    axis = torch.tensor([1.0, 1.0, 0.0], dtype=D)
    wall = _oriented(Mesh(points=points, cells=wall), lambda x: -x * axis)
    disc = torch.stack([torch.full((n,), 3 * n), lo, lo2], -1)
    disc = _oriented(
        Mesh(points=points, cells=disc),
        lambda x: torch.tensor([0.0, 0.0, 1.0], dtype=D).expand_as(x),
    )
    x = disc.cell_centroids
    u = torch.stack([-x[:, 1], x[:, 0], x[:, 2]], -1) if swirl else x
    b = (torch.tensor([0, 2, 3, 5, 8, 10], dtype=D) + 0.5) * (2 * math.pi / n)
    rho = torch.tensor([0.3, 0.6, 0.9, 1.2, 0.5, 1.5], dtype=D)
    z = torch.tensor([0.4, 1.0, 0.5, 1.5, 1.7, 1.9], dtype=D)
    q = torch.stack([rho * torch.cos(b), rho * torch.sin(b), z], -1)
    return {"inlet": disc.with_data(cell_data={"u": u}), "wall": wall}, q


def _azimuthal(carried: bool, swirl: bool = True):
    """The largest azimuthal and the largest absolute component of the duct's rank-1
    outputs, for random head weights (the exact read); without ``carried`` the
    carried vectors' coefficients are zero, as at construction."""
    m = _fresh(
        True,
        output_schema={"v": {"rank": 1}, "w": {"rank": 1}},
        global_schema=None,
    )
    m.tree_read_theta = 0.0
    wake_gain_and_carried(live(m.double().eval()))
    if not carried:
        m = _without(m, "head_read_carried")
    meshes, q = _duct(swirl=swirl)
    out = _run(m, meshes, {}, q)
    t = torch.nn.functional.normalize(
        torch.stack([-q[:, 1], q[:, 0], 0 * q[:, 2]], -1), dim=-1
    )
    az = max(float((out[k] * t).sum(-1).abs().max()) for k in ("v", "w"))
    return az, max(float(out[k].abs().max()) for k in ("v", "w"))


def test_slice_attached_vectors_cannot_follow_a_swirl():
    """Vectors attached to slices are fixed by the configuration's symmetries: in the
    duct every anchor and every slice's mean normal lies on the axis and every slice's
    mean swirl vanishes, so with the carried vectors' coefficients zero every rank-1
    output lies in its point's meridional plane whatever the other weights (1e-10):
    the inlet's swirl cannot reach it."""
    az, size = _azimuthal(False)
    assert az < 1e-10 and size > 1e-2, (az, size)


def test_carried_vectors_follow_a_swirl():
    """The read's weights of a (point, cell) pair see the cell's swirl, so each head's
    mean position, normal and vector leave the point's meridional plane: random head
    weights give an azimuthal component. Without the swirl (a radial field instead)
    that plane is a mirror plane of the configuration and the output lies in it again."""
    az, size = _azimuthal(True)
    assert az > 1e-4 and size > 1e-2, (az, size)
    az, size = _azimuthal(True, swirl=False)
    assert az < 1e-10 and size > 1e-2, (az, size)


# --------------------------------------------------------------------------- the anchor distance
#: The direction of the points placed about an anchor.
RAY = torch.nn.functional.normalize(torch.tensor([0.3, -0.5, 0.8], dtype=D), dim=0)


def _anchors(m, meshes, gd, q):
    """The anchors ``(blocks, S, 3)`` and spreads ``(blocks, S)`` of ``m``'s slices on
    the case, in the case's own length units."""
    chunks = m.query_chunks(boundary_meshes=meshes, prediction_points=q, global_data=gd)
    gauge = chunks._gauge.to(q.dtype).squeeze()
    anchors = torch.stack([s[1][0] for s in chunks._slices]).detach().to(q.dtype)
    return anchors * gauge, torch.stack([s[4][0] for s in chunks._slices]) * gauge


def _about(anchors, radii, t):
    """The points ``t`` (one factor, or several) radii from every anchor along
    :data:`RAY`, anchor by anchor."""
    t = torch.as_tensor(t, dtype=D).reshape(-1)
    offsets = (t[:, None] * radii.flatten()).T.to(anchors.dtype)  # (anchors, t)
    return (
        anchors.flatten(0, 1)[:, None] + offsets[..., None] * RAY.to(anchors)
    ).flatten(0, 1)


def _bare(m, monkeypatch):
    """``m`` with every block's passive read given zero spreads: the bare log of the
    distance to the anchor, with its pole."""
    for block in m.blocks:
        monkeypatch.setattr(
            block,
            "read",
            lambda h, slices, *a, _read=block.read, **k: _read(
                h, (*slices[:4], torch.zeros_like(slices[4])), *a, **k
            ),
        )
    return m


def test_the_spread_changes_what_a_prediction_point_reads_not_the_boundary_side():
    """A block's states of its own tokens are bitwise the same whether or not it hands
    out its slices (the boundary tokens read the bare log of their distance), the
    slices are the prototypes, anchors, mean normals and states followed by the
    spreads ``(B, S)``, and the passive tokens' read depends on the spreads."""
    torch.manual_seed(0)
    n, n_slices, hidden = 60, 8, 16
    block = _SliceBlock(hidden, n_slices, n_global_vectors=1).double()
    unit = torch.nn.functional.normalize

    def tokens(n):
        return dict(
            r=torch.randn(1, n, 3, dtype=D),
            n_hat=unit(torch.randn(1, n, 3, dtype=D), dim=-1),
            g_hat=unit(torch.randn(1, 1, 3, dtype=D), dim=-1).expand(1, n, 1, 3),
            eps=1e-12,
        )

    own = dict(
        h=torch.randn(1, n, hidden, dtype=D),
        log_w=torch.rand(1, n, 1, dtype=D).log(),
        **tokens(n),
    )
    with torch.no_grad():
        h, slices = block(**own, slices=True)
        assert torch.equal(block(**own), h)
        assert len(slices) == 5 and slices[4].shape == (1, n_slices)
        assert slices[4].min() > 0.1
        h_q, passive = torch.randn(1, 20, hidden, dtype=D), tokens(20)
        read = block.read(h_q, slices, **passive)
        bare = block.read(h_q, (*slices[:4], 0 * slices[4]), **passive)
    assert (read - bare).abs().max() > 1e-3


@pytest.mark.parametrize("autocast", [False, True], ids=["f32", "bf16"])
def test_the_log_reads_the_rms_distance_to_the_slice_s_tokens(autocast, monkeypatch):
    """A float32 block on a boundary of unit size centred 3 length units from the
    origin, with and without bfloat16 autocast. The spread it hands its passive read
    is ``sigma_s = sqrt(sum_i a_is |r_i - z_s|^2)`` for the assignment ``a`` that
    places the anchors (computed here in float64 from the block's ``a``), in float32
    and with its gradient; a padding token changes nothing, and without ``slices``
    none is formed. By the parallel-axis identity ``sum_i a_is |x - r_i|^2 = |x -
    z_s|^2 + sigma_s^2``, so the length whose log a point reads is its
    root-mean-square distance to the slice's tokens: to float32 rounding without
    autocast, and to the rounding of the anchors (a bfloat16 product) under it."""
    torch.manual_seed(0)
    n, n_slices, hidden = 300, 6, 16
    block = _SliceBlock(hidden, n_slices, n_global_vectors=1)
    unit = torch.nn.functional.normalize
    routed, softmax = [], isla_blocks._softmax_over_points
    monkeypatch.setattr(
        isla_blocks,
        "_softmax_over_points",
        lambda x: routed.append(softmax(x)) or routed[-1],
    )
    centre = torch.tensor([3.0, 0.0, 0.0])
    inputs = dict(
        h=torch.randn(1, n, hidden),
        log_w=torch.rand(1, n, 1).log(),
        r=torch.randn(1, n, 3) + centre,
        n_hat=unit(torch.randn(1, n, 3), dim=-1),
        g_hat=unit(torch.randn(1, 1, 3), dim=-1).expand(1, n, 1, 3),
        eps=1e-12,
    )
    padded = {
        k: torch.nn.functional.pad(v, (0, 0) * (v.dim() - 2) + (0, 1))
        if torch.is_tensor(v)
        else v
        for k, v in inputs.items()
    }
    padded["log_w"][:, -1] = -math.inf
    x = torch.randn(20, 3, dtype=D) + centre.double()
    for given in (inputs, padded):
        routed.clear()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            h, slices = block(**given, slices=True)
            assert block(**given).shape == h.shape  # without slices: no spread
        protos, z_pos, m_s, z, spread = slices
        a, r = routed[0][0].detach().double(), given["r"][0].double()  # (N, S), (N, 3)
        anchors = a.T @ r
        radius = (a * (r[:, None] - anchors[None]).square().sum(-1)).sum(0).sqrt()
        assert spread.dtype == torch.float32 and spread.requires_grad
        assert 0.5 < radius.min() and radius.max() < 3
        torch.testing.assert_close(spread[0].double(), radius, rtol=1e-4, atol=0)
        direct = torch.einsum(
            "ns,qn->qs", a, (x[:, None] - r[None]).square().sum(-1)
        ).sqrt()
        to_anchor = (x[:, None] - z_pos[0].detach().double()[None]).square().sum(-1)
        length = (to_anchor + spread[0].detach().double().square()).sqrt()
        error = float(((length - direct).abs() / direct).max())
        assert error < (1e-2 if autocast else 1e-5), error


@pytest.mark.slow  # a full gradcheck of the region
def test_the_log_distance_is_smooth_at_the_anchor():
    """The eager invariants with a spread per slice: the log column is ``log
    sqrt(rho^2 + sigma_s^2)`` and every other column is the one without it, bit for
    bit. On an anchor the log is ``log sigma_s`` and its gradient in the point is
    zero; along a ray from the anchor the gradient's length is ``rho / (rho^2 +
    sigma^2)``. The region with a spread passes gradcheck in float64, in the spread
    too."""
    g = torch.Generator().manual_seed(0)
    b, n, s = 2, 40, 5
    unit = torch.nn.functional.normalize
    r = torch.randn(b, n, 3, generator=g, dtype=D)
    z = torch.randn(b, s, 3, generator=g, dtype=D)
    n_hat = unit(torch.randn(b, n, 3, generator=g, dtype=D), dim=-1)
    g_hat = unit(torch.randn(b, 1, 1, 3, generator=g, dtype=D), dim=-1).expand(
        b, n, 1, 3
    )
    m_s = unit(torch.randn(b, s, 3, generator=g, dtype=D), dim=-1)
    spread = torch.rand(b, s, generator=g, dtype=D) * 3
    base = _relational_invariants(r, n_hat, g_hat, z, m_s, 1e-12)
    out = _relational_invariants(r, n_hat, g_hat, z, m_s, 1e-12, spread=spread)
    rho = (r[:, :, None] - z[:, None]).norm(dim=-1)
    want = 0.5 * torch.log(rho.square() + spread[:, None].square())
    torch.testing.assert_close(out[..., 1], want, rtol=1e-14, atol=1e-14)
    assert torch.equal(out[..., 0], base[..., 0])
    assert torch.equal(out[..., 2:], base[..., 2:])

    ### one anchor with spread f; points on it and along a ray at t f
    f, t = 0.3, torch.tensor([0.0, 1e-9, 0.5, 1 - 1e-7, 1 + 1e-7, 4.0], dtype=D)
    points = (z[:1, :1] + (t * f)[None, :, None] * RAY).requires_grad_()
    args = (n_hat[:1, : len(t)], g_hat[:1, : len(t)], z[:1, :1], m_s[:1, :1], 1e-12)
    log = _relational_invariants(points, *args, spread=torch.full((1, 1), f, dtype=D))
    assert log[0, 0, 0, 1] == math.log(f)
    slope = torch.autograd.grad(log[..., 1].sum(), points)[0][0].norm(dim=-1)
    rho = t * f
    torch.testing.assert_close(
        slope, rho / (rho.square() + f**2), rtol=1e-9, atol=1e-12
    )
    assert slope[0] == 0 and (slope[3] - slope[4]).abs() < 1e-6 / f

    lin = torch.nn.Linear(6, 1, bias=False).double()
    logits = torch.randn(b, n, s, generator=g, dtype=D)
    leaves = [logits, r, n_hat, g_hat, z, m_s, spread]
    leaves = [x.clone().requires_grad_() for x in leaves]
    torch.autograd.gradcheck(
        lambda *x: _geo_region(lin, *x[:-1], 1e-12, spread=x[-1]), leaves
    )


def test_a_point_on_an_anchor_gets_a_finite_prediction_with_a_limit(monkeypatch):
    """Points on every anchor of every block and along a ray to it, at ``t`` hundredths
    of the slice's spread. Every prediction is finite and the prediction at
    ``t = 1e-9`` is that at ``t = 1e-6`` to 1e-5 of the output's largest entry, where
    the same weights reading the bare log of the distance (zero spreads) move 100
    times as far (by the routing weight times ``log 1000``, without bound as ``t``
    falls)."""
    m = scales._model(interior=True)
    meshes, gd, q = scales._case()
    t = [0.0, 1e-9, 1e-6]
    anchors, spreads = _anchors(m, meshes, gd, q)
    points = _about(anchors, 0.01 * spreads, t)
    out = scales._run(m, meshes, gd, points)
    want = scales._run(_bare(m, monkeypatch), meshes, gd, points)
    for k, v in out.items():
        assert torch.isfinite(v).all(), k
        scale = v.abs().max()
        y, y0 = v.unflatten(0, (-1, len(t))), want[k].unflatten(0, (-1, len(t)))
        limit = float((y[:, 1] - y[:, 2]).abs().max() / scale)
        drift = float((y0[:, 1] - y0[:, 2]).abs().max() / scale)
        assert limit < 1e-5 and drift > 100 * limit, (k, limit, drift)


def _vertex_derivative(m):
    """The derivative of the summed outputs in the vertices of a sheared ellipsoid
    (``test_isla_gradcheck.py``'s body: no tie of its frame), projected on three
    seeded random directions: autograd's, and central differences' (``h = 1e-5``)."""
    sphere = _sphere(2)
    p = sphere.points * torch.tensor([2.0, 1.0, 0.5], dtype=D)
    p[:, 0] += 0.3 * p[:, 1] ** 2
    x = torch.tensor([[3.1, 0.4, 0.3], [-0.5, 1.9, 0.2], [0.6, -0.3, 1.1]], dtype=D)

    def f(points, grad=False):
        wall = {"wall": Mesh(points=points, cells=sphere.cells)}
        return sum(o.sum() for o in _run(m, wall, {}, x, grad=grad).values())

    pg = p.clone().requires_grad_(True)
    grad = torch.autograd.grad(f(pg, grad=True), pg)[0]
    g, h = torch.Generator().manual_seed(0), 1e-5
    auto, fd = [], []
    for _ in range(3):
        v = torch.randn(p.shape, generator=g, dtype=D)
        auto.append(float((grad * v).sum()))
        fd.append(float((f(p + h * v) - f(p - h * v)) / (2 * h)))
    return torch.tensor(auto, dtype=D), torch.tensor(fd, dtype=D)


def test_the_vertex_derivative_is_complete():
    """At ``tree_read_theta=0`` in float64 the model's derivative in the boundary's
    vertices is complete with the two matrices awake: autograd's is the central
    difference's to 5e-7 of the largest, ``test_isla_gradcheck.py``'s bound. The
    carried positions and normals and their means take their gradient, and so does
    each slice's spread (held fixed, the derivative is off by 1e-5)."""
    kw = dict(boundary_schemas={"wall": {}}, global_schema=None)
    m = wake_gain_and_carried(live(_fresh(True, **kw)))
    m.tree_read_theta = 0.0
    auto, fd = _vertex_derivative(m.double().eval())
    assert float((auto - fd).abs().max()) <= 5e-7 * float(fd.abs().max())


def test_a_slice_without_spread_gives_a_zero_spread_and_finite_gradients():
    """A boundary whose tokens coincide: every slice's variance is zero or rounding of
    either sign, its spread is exactly zero where the variance is not positive, and
    the gradients of the spreads in the positions and the states are finite (the
    root's own derivative is infinite there)."""
    torch.manual_seed(0)
    n, n_slices, hidden = 50, 6, 16
    block = _SliceBlock(hidden, n_slices, n_global_vectors=1)
    block = block.double()
    unit = torch.nn.functional.normalize
    h = torch.randn(1, n, hidden, dtype=D, requires_grad=True)
    r = torch.tensor([[0.3, -1.1, 2.0]], dtype=D).expand(1, n, 3).clone()
    r.requires_grad_(True)
    _, slices = block(
        h=h,
        log_w=torch.rand(1, n, 1, dtype=D).log(),
        r=r,
        n_hat=unit(torch.randn(1, n, 3, dtype=D), dim=-1),
        g_hat=unit(torch.randn(1, 1, 3, dtype=D), dim=-1).expand(1, n, 1, 3),
        eps=1e-12,
        slices=True,
    )
    spread = slices[4]
    assert spread.requires_grad and (spread >= 0).all() and spread.max() < 1e-6
    assert (spread == 0).any()
    grads = torch.autograd.grad(spread.sum(), (r, h))
    assert all(torch.isfinite(g).all() for g in grads)


def _region_case(device, dtype, K=1, P=1):
    """A region's inputs as leaves (``test_isla_kernels.py``'s sizes), the last a
    spread per slice of the size of the pairs' distances, and weights of the three
    outputs."""
    b, n, s = 2, 500, 40
    g = torch.Generator().manual_seed(0)
    unit = torch.nn.functional.normalize

    def leaf(t):
        return t.to(device, dtype).requires_grad_()

    r, z = (
        leaf(torch.randn(b, n, 3, generator=g) * 0.1),
        leaf(torch.randn(b, s, 3, generator=g) * 0.1),
    )
    nh = leaf(unit(torch.randn(b, n, 3, generator=g), dim=-1))
    m_s = leaf(unit(torch.randn(b, s, 3, generator=g), dim=-1))
    d = leaf(unit(torch.randn(b, 1, K, 3, generator=g), dim=-1))
    v = leaf(torch.randn(b, n, P, 3, generator=g) * 0.7)
    logits = leaf(torch.randn(b, n, s, generator=g))
    spread = leaf(0.1 + 0.2 * torch.rand(b, s, generator=g))
    torch.manual_seed(0)
    lin = torch.nn.Linear(5 + K + P, 1).to(device, dtype)
    leaves = (*lin.parameters(), logits, r, nh, d, z, m_s, v, spread)
    weights = [
        torch.randn(*shape, generator=g).to(device, dtype)
        for shape in ((b, n, s), (b, n, s), (b, n, 5 + K + P))
    ]
    return lin, leaves, spread, weights


def _region_step(fused: bool, lin, leaves, spread, weights):
    """The region's three outputs and the gradient of their weighted sum at every leaf
    (``None`` at the spread when the region is run without it)."""
    logits, r, nh, d, z, m_s, v = leaves[-8:-1]
    for t in leaves:
        t.grad = None
    d_n = d.expand(*r.shape[:2], *d.shape[2:])
    if fused:
        from physicsnemo.experimental.models.isla._geo_kernel import fused_geo_region

        outs = fused_geo_region(
            lin,
            logits,
            r,
            nh,
            torch.cat([d_n, v], 2),
            z,
            m_s,
            1e-12,
            n_global=d.shape[2],
            spread=spread,
        )
    else:
        outs = _geo_region(lin, logits, r, nh, d_n, z, m_s, 1e-12, v, spread=spread)
    sum((o * w).sum() for o, w in zip(outs, weights)).backward()
    grads = [None if t.grad is None else t.grad.detach().clone() for t in leaves]
    return [o.detach() for o in outs] + grads


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize(
    "dtype, autocast",
    [
        pytest.param(torch.float64, False, marks=pytest.mark.slow),
        (torch.float32, False),
        (torch.float32, True),
    ],
    ids=["f64", "f32", "bf16"],
)
def test_the_fused_geometry_kernel_reads_the_spread_as_the_eager_region(
    dtype, autocast, no_tf32_matmul
):
    """Region level on CUDA with a spread per slice of the size of the pairs'
    distances: the fused kernel's outputs (bias, mix, pooled) and every input
    gradient, the spread's among them, are the eager region's up to the order of
    floating-point sums (float64 to 1e-11 of the largest entry, float32 to 1e-6 and
    1e-5; under bfloat16 autocast to its rounding, 2e-2). They are not those of the kernel without the spread, and a spread
    of another shape is refused."""
    lin, leaves, spread, weights = _region_case("cuda", dtype)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        eager = _region_step(False, lin, leaves, spread, weights)
        fused = _region_step(True, lin, leaves, spread, weights)
        plain = _region_step(True, lin, leaves, None, weights)
    if autocast:
        tols = [2e-2] * len(eager)
    elif dtype == D:
        tols = [1e-11] * len(eager)
    else:
        tols = [1e-6] * 3 + [1e-5] * len(leaves)
    for i, (a, b, tol) in enumerate(zip(fused, eager, tols)):
        assert (a.float() - b.float()).abs().max() <= tol * b.float().abs().max(), i
    assert (plain[2].float() - fused[2].float()).abs().max() > 0.05
    with pytest.raises(ValueError, match="spread must be"):
        _region_step(True, lin, leaves, spread[:, :-1], weights)


@pytest.mark.cuda
@requires_cuda_triton
def test_the_fused_geometry_op_with_a_spread_passes_gradcheck_and_opcheck():
    """``physicsnemo::isla_geo_region_fwd`` with a spread and its registered backward,
    float64 on CUDA: gradcheck in every differentiable input, the spread among them,
    and ``torch.library.opcheck`` of the operator."""
    from physicsnemo.experimental.models.isla import _geo_kernel

    g = torch.Generator().manual_seed(0)
    b, n, s, k = 1, 6, 5, 1
    unit = torch.nn.functional.normalize

    def rnd(*shape, scale=1.0, norm=False):
        x = torch.randn(*shape, generator=g, dtype=D)
        return (unit(x, dim=-1) if norm else scale * x).cuda()

    xs = [
        rnd(b, n, s),
        rnd(b, n, 3, scale=0.3),
        rnd(b, n, 3, norm=True),
        rnd(b, n, k, 3, norm=True),
        rnd(b, s, 3, scale=0.3),
        rnd(b, s, 3, norm=True),
        rnd(1, 5 + k, scale=0.5),
        rnd(1, scale=0.5),
    ]
    spread = (0.1 + 0.3 * torch.rand(b, s, generator=g, dtype=D)).cuda()
    leaves = [x.clone().requires_grad_() for x in (*xs, spread)]
    assert torch.autograd.gradcheck(
        lambda *x: _geo_kernel._geo_region_fwd(*x[:-1], 1e-12, False, k, x[-1]),
        leaves,
        eps=1e-6,
        atol=1e-7,
        rtol=1e-6,
        check_batched_grad=False,
    )
    torch.library.opcheck(
        torch.ops.physicsnemo.isla_geo_region_fwd.default,
        (*xs, 1e-12, False, k, spread),
    )


@pytest.mark.cuda
@requires_cuda_triton
def test_the_fused_geometry_kernel_matches_the_eager_model_about_the_anchors():
    """On CUDA with the two matrices awake and prediction points at large, half a spread
    from every anchor and on the anchors, the model on the fused geometry kernel
    computes the eager region's outputs, in float64 to 1e-8 of each output's largest
    entry (but on the anchors, where the unit relative vector is rounding error in
    either: finite)."""
    m = wake_gain_and_carried(scales._model(interior=True))
    meshes, gd, q = scales._case()
    cores = _anchors(m, meshes, gd, q)
    m = m.to("cuda")
    q = torch.cat([q, _about(*cores, 0.5), _about(*cores, 0.0)])
    on = cores[1].numel()  # the last points sit on the anchors
    meshes = {k: v.to("cuda") for k, v in meshes.items()}
    gd, q = {k: v.to("cuda") for k, v in gd.items()}, q.to("cuda")
    out = {}
    for kernel in ("eager", "fused"):
        m._geo_kernel = kernel
        out[kernel] = scales._run(m, meshes, gd, q)
    for k, want in out["eager"].items():
        assert torch.isfinite(out["fused"][k]).all(), k
        assert (out["fused"][k] - want)[:-on].abs().max() < 1e-8 * want.abs().max(), k


# --------------------------------------------------------------------------- the fast kernels
def _step(m, meshes, gd, q, autocast=False):
    """One training step's outputs and every parameter's gradient, in float64 on the CPU."""
    m.zero_grad(set_to_none=True)
    with torch.autocast(q.device.type, dtype=torch.bfloat16, enabled=autocast):
        out = _run(m, meshes, gd, q, grad=True)
    _loss(out).backward()
    grads = {n: p.grad.double().cpu() for n, p in m.named_parameters()}
    return {k: v.detach().double().cpu() for k, v in out.items()}, grads


def _on(device, meshes, gd, q, dtype=torch.float32):
    """The case on ``device`` in ``dtype``."""

    def cast(t):
        return t.to(device, dtype) if t.is_floating_point() else t.to(device)

    meshes = {k: v.to(device).apply(cast) for k, v in meshes.items()}
    return meshes, {k: cast(v) for k, v in gd.items()}, cast(q)


def _cuda(m):
    """``m`` on CUDA."""
    return m.to("cuda")


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16_autocast"])
def test_the_fast_kernels_match_the_reference_kernels(autocast):
    """On CUDA the model reads through the fused read and the fused geometry kernel by
    default. With the gain's and the carried vectors' matrices awake, one training step's
    outputs and every parameter's gradient are as close to the CPU float64 model's as
    the reference kernels' are (float32, and bfloat16 autocast; through the forest)."""
    m = wake_gain_and_carried(live(_fresh(True).eval()))
    case = _case(sizes=(700, 500), nq=200)
    exact = _step(copy.deepcopy(m).double(), *case)
    m = _cuda(m)
    args = _on("cuda", *case)
    assert m._resolve_tree_read_kernel(args[2]) == "fused"
    assert m._resolve_geo_kernel(args[2][None]) == "fused"
    fast = _step(m, *args, autocast=autocast)
    m.reference_kernels = True
    ref = _step(m, *args, autocast=autocast)
    floor = 1e-3 if autocast else 1e-6
    for a, b, e in zip(fast, ref, exact):
        for group in {k.split(".")[0] for k in e}:
            keys = [k for k in e if k.split(".")[0] == group]
            scale = max(float(e[k].abs().max()) for k in keys)
            d_fast = max(float((a[k] - e[k]).abs().max()) for k in keys) / scale
            d_ref = max(float((b[k] - e[k]).abs().max()) for k in keys) / scale
            assert d_fast <= 2 * d_ref + floor, (group, d_fast, d_ref)
            if a is fast[0] and not autocast:
                assert d_fast < 1e-3, group  # the outputs, against float64


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16_autocast"])
def test_the_fused_read_carries_the_reference_read_s_means(autocast):
    """On CUDA through the forest, the carried means of the fused read (its further
    value channels) are float32 and those of the reference read to float32 rounding,
    without and with bfloat16 autocast (the weights' logits are rounded alike on
    both paths: 1e-5 of the largest offset), and the fused read's learned update is
    that of the same read without the carried channels (its learned channels are
    summed and rounded as without them: 1e-6, bitwise but for the order of the
    kernel's sums)."""
    m = _cuda(wake_gain_and_carried(live(_fresh(True).eval())))
    meshes, gd, q = _on("cuda", *_case(sizes=(700, 500), nq=200))
    seen, updates = [], []
    head = m._head
    m._head = lambda out, frame: seen.append(out["carried"]) or head(out, frame)
    last = m.kernel_reads[-1]
    read = last.read

    def both(*args, carried):
        """The last read with the carried channels, beside the same read without."""
        delta, means = read(*args, carried=carried)
        updates.append((delta, read(*args)))
        return delta, means

    last.read = both
    for reference in (False, True):
        m.reference_kernels = reference
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            _run(m, meshes, gd, q)
    fused, ref = seen
    assert fused.dtype == ref.dtype == torch.float32
    assert (fused - ref).abs().max() < (2e-2 if autocast else 1e-5) * ref.abs().max()
    delta, plain = (x.float() for x in updates[0])  # the fused read's
    assert (delta - plain).abs().max() <= 1e-6 * plain.abs().max()


@pytest.mark.cuda
@requires_cuda_triton
def test_chunks_of_points_give_the_same_outputs_on_the_fast_kernels():
    """On CUDA with the two matrices awake, any chunking of the forward's points gives
    the same outputs to float32 rounding (1e-5 of each output's largest entry)."""
    m = _cuda(wake_gain_and_carried(live(_fresh(True).eval())))
    meshes, gd, q = _on("cuda", *_case(sizes=(700, 500), nq=200))
    base = _run(m, meshes, gd, q)
    with torch.no_grad():
        counts = m.query_chunks(
            boundary_meshes=meshes, prediction_points=q, global_data=gd
        ).pair_counts
    m.query_chunk_pairs = int(counts.sum()) // 5
    out = _run(m, meshes, gd, q)
    for k, v in base.items():
        assert (out[k] - v).abs().max() <= 1e-5 * v.abs().max(), k
