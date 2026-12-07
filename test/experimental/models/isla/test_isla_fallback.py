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

"""ISLA on a torch or Triton that cannot build one of its accelerated paths
(``_fallback.py``): each test makes one path's build fail, as a new release could, and
checks that the model warns once, naming the component, and computes what its
reference computes (bitwise where the reference runs from the start: the fall-back is
that path), and that an error of the run itself still raises.

The build failures are forced: a Triton kernel whose launch raises Triton's own error
(out of resources, ptxas), a Triton that refuses the fused basis's inline assembly, an
Inductor option or a private torch attribute that is gone, a Dynamo error at the first
call."""

import gc
import os
import subprocess
import sys
import warnings

import pytest
import torch
import torch._inductor.exc

from physicsnemo.experimental.models.isla import ISLA, _fallback
from physicsnemo.experimental.models.isla import _blocks as blocks
from physicsnemo.experimental.models.isla import _fused_basis as fused_basis
from physicsnemo.experimental.models.isla import _fused_read as fused_read
from physicsnemo.experimental.models.isla import _geo_kernel as geo_kernel
from physicsnemo.experimental.models.isla import _geometry_fast as geometry_fast
from physicsnemo.experimental.models.isla import _tree_intrinsic as tree_intrinsic
from physicsnemo.experimental.models.isla import _tree_read as tree_read
from physicsnemo.experimental.models.isla import _triton as isla_triton
from physicsnemo.experimental.models.isla import model as isla_model
from physicsnemo.experimental.models.isla._triton import HAS_TRITON, triton
from test.experimental.models.isla._marks import (
    DEVICES,
    requires_cuda,
    requires_cuda_triton,
)
from test.experimental.models.isla._meshes import cloud, outputs, soup

SPEC = dict(
    output_schema={"p": {"rank": 0}, "v": {"rank": 1}},
    boundary_schemas={"wall": {}},
    global_schema={"g": {"rank": 1}},
    hidden=64,
    n_layers=2,
    n_slices=32,
    interior=True,
)


def _fallbacks(record) -> list[str]:
    """The components named by the ISLAFallbackWarnings in ``record``."""
    found = [w for w in record if issubclass(w.category, _fallback.ISLAFallbackWarning)]
    return sorted(
        c
        for c in _fallback.COMPONENTS
        for w in found
        if f"the {c} cannot be built" in str(w.message)
    )


class _Refused:
    """A Triton kernel that the installed Triton cannot build: launching it raises
    ``error()`` (Triton's own error type, as the launch of a kernel it fails to compile
    does)."""

    def __init__(self, error):
        self.error = error

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            raise self.error()

        return launch


def _out_of_resources():
    return triton.runtime.errors.OutOfResources(1 << 20, 1 << 16, "shared memory")


def _ptxas():
    return triton.runtime.errors.PTXASError("ptxas fatal: unknown instruction")


def _case(seed=0, n=700, n_q=300, device="cuda"):
    """An interior case on ``device`` in float32: a boundary soup with a global
    direction, prediction points around it and a target."""
    pts, nrm, w, drv = cloud(n, 3, seed=seed, dtype=torch.float32)
    inputs = dict(
        boundary_meshes={"wall": soup(pts, nrm, w).to(device)},
        global_data={"g": drv.to(device)},
    )
    g = torch.Generator().manual_seed(seed + 5)
    q = (torch.randn(n_q, 3, generator=g) * 3.0).to(device)
    tgt = torch.randn(n_q, 4, generator=torch.Generator().manual_seed(seed + 6)).to(
        device
    )
    return inputs, q, tgt


def _model(device="cuda", **kw) -> ISLA:
    torch.manual_seed(0)
    return ISLA(**SPEC, **kw).to(device)


def _step(model, case, autocast=False):
    """The outputs and every parameter's gradient of one training step's loss."""
    inputs, q, tgt = case
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        o = outputs(model(**inputs, prediction_points=q))
        out = torch.cat([o["p"][..., None], o["v"]], dim=-1)
    torch.nn.functional.mse_loss(out.float(), tgt).backward()
    return out.detach(), {
        k: p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }


def _equal(a, b):
    (oa, ga), (ob, gb) = a, b
    assert torch.equal(oa, ob)
    assert ga.keys() == gb.keys()
    for k in ga:
        assert torch.equal(ga[k], gb[k]), k


def _close(a, b, tol):
    (oa, ga), (ob, gb) = a, b

    def rel(x, y):
        return float(
            (x.double() - y.double()).norm() / y.double().norm().clamp_min(1e-30)
        )

    assert rel(oa, ob) < tol, rel(oa, ob)
    total = torch.cat([g.flatten() for g in gb.values()]).norm()
    for k in gb:
        if gb[k].norm() > 1e-6 * total:
            assert rel(ga[k], gb[k]) < tol, (k, rel(ga[k], gb[k]))


# ---- the classifier and the mechanism (CPU) --------------------------------------------------------------------


def _throw(error):
    raise error


def _raised(fn):
    try:
        fn()
    except Exception as error:  # noqa: BLE001  (the classifier's input)
        return error
    raise AssertionError("did not raise")


def test_build_errors_are_told_from_errors_of_the_run():
    """Build errors: an unknown Inductor option (raised inside torch.compile), a missing
    private torch attribute, Triton's own error types and an error raised inside
    triton.compile, a Dynamo error. Errors of the run: ISLA's own IndexError,
    RuntimeError and ValueError (a CUDA failure reads like these), out of memory."""
    build = [
        _raised(lambda: torch.compile(lambda x: x, options={"no_such_option": True})),
        _raised(lambda: torch._C._no_such_isla_attribute),
        _raised(lambda: __import__("torch._inductor.no_such_isla_module")),
        _raised(lambda: _throw(torch._dynamo.exc.Unsupported("forced"))),
    ]
    if HAS_TRITON:
        build += [
            _raised(lambda: _throw(_out_of_resources())),
            _raised(lambda: _throw(_ptxas())),
            _raised(lambda: triton.compile(None)),
        ]
    run = [
        _raised(lambda: [][1]),
        _raised(
            lambda: _throw(
                RuntimeError("CUDA error: an illegal memory access was encountered")
            )
        ),
        _raised(
            lambda: _throw(
                ValueError("Pointer argument (at 0) cannot be accessed from Triton")
            )
        ),
        _raised(lambda: _throw(torch.OutOfMemoryError("CUDA out of memory"))),
        _raised(lambda: object().no_such_attribute),
        torch._inductor.exc.InductorError(
            torch.OutOfMemoryError("CUDA out of memory while tuning"), None
        ),
    ]
    assert [_fallback.build_error(e) for e in build] == [True] * len(build)
    assert [_fallback.build_error(e) for e in run] == [False] * len(run)


def test_a_fallback_s_reason_names_each_error_of_a_cyclic_cause_chain_once():
    """The reason a fallback gives (``_summary``) is each error's type and first line,
    then its cause's, and ends where the chain of causes comes back to an error it
    has named."""
    a, b = RuntimeError("first\nmore"), ValueError("second")
    a.__cause__, b.__cause__ = b, a
    assert _fallback._summary(a) == "RuntimeError: first ValueError: second"


def test_a_path_on_a_version_it_is_not_tested_on_warns_without_failing_the_tests():
    """A path that runs only on the versions it is tested on (the Gluon kernels) says
    so where it falls back on another, and this directory's tests take that warning as
    a warning (its own tests skip there), where any other fallback is an error."""
    _fallback.disable("Gluon kernel basis", "Triton 0.0.0 is untested", untested=True)
    assert not _fallback.enabled("Gluon kernel basis")
    with pytest.warns(_fallback.ISLAFallbackWarning, match="runs only on the versions"):
        _fallback._DISABLED.clear()
        _fallback.disable(
            "Gluon kernel basis", "Triton 0.0.0 is untested", untested=True
        )
    with pytest.raises(_fallback.ISLAFallbackWarning, match="cannot be built"):
        _fallback.disable("Triton import", "forced")


def test_run_falls_back_once_and_lets_errors_of_the_run_raise():
    """A build error warns once and switches the component to its reference for good; an
    error of the run raises and leaves it as it was; so does a reference that raises."""
    calls = []

    def fast():
        calls.append("fast")
        raise _fallback_build_error()

    with pytest.warns(
        _fallback.ISLAFallbackWarning, match="the fused tree read cannot be built"
    ):
        assert _fallback.run("fused tree read", fast, lambda: "ref") == "ref"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _fallback.run("fused tree read", fast, lambda: "ref") == "ref"
    assert calls == ["fast"] and not _fallback.enabled("fused tree read")

    with pytest.raises(IndexError):
        _fallback.run("fused node means", lambda: [][1], lambda: "ref")
    assert _fallback.enabled("fused node means")

    def broken_reference():
        raise ValueError("the reference fails too")

    with pytest.raises(ValueError, match="the reference fails too") as info:
        _fallback.run(
            "fused kernel basis",
            lambda: torch._C._no_such_isla_attribute,
            broken_reference,
        )
    assert _fallback.enabled("fused kernel basis")
    assert any(
        "reference path of the fused kernel basis" in n for n in info.value.__notes__
    )


def _fallback_build_error():
    try:
        torch._C._no_such_isla_attribute  # noqa: B018
    except AttributeError as error:
        return error


class _OnCuda:
    """What the kernel resolvers read of points on CUDA (device and dtype), for their
    tests without a GPU."""

    is_cuda = True
    device = torch.device("cuda", 0)

    def __init__(self, dtype=torch.float32):
        self.dtype = dtype


#: Each region of ``ISLA.resolved_kernels``: its resolver, the module whose
#: ``HAS_TRITON`` it reads, its fallback component, and its fast and reference paths.
_REGIONS = {
    "geometry region": (
        "_resolve_geo_kernel",
        geo_kernel,
        "fused geometry region",
        "fused",
        "eager",
    ),
    "tree read": (
        "_resolve_tree_read_kernel",
        fused_read,
        "fused tree read",
        "fused",
        "reference",
    ),
    "geometry search": (
        "_resolve_geometry_kernel",
        geometry_fast,
        "fast geometry search",
        "fast",
        "reference",
    ),
}


@pytest.mark.parametrize("region", list(_REGIONS))
def test_a_region_s_report_follows_its_fallback_and_warns_on_cuda(region, monkeypatch):
    """On CUDA (the resolvers' view of it, mocked) each region resolves to its fast path
    without a warning. Once its kernels fall back it resolves again (its cached choice
    is keyed on the fallback) to its reference, with one ISLAReferencePathWarning giving
    the reason, and ``resolved_kernels`` reports each choice as "fast" or "reference"."""
    resolve, module, component, fast, reference = _REGIONS[region]
    monkeypatch.setattr(module, "HAS_TRITON", True)
    m = _model("cpu")
    assert m.resolved_kernels[region] is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert getattr(m, resolve)(_OnCuda()) == fast
    assert m.resolved_kernels[region] == "fast"
    monkeypatch.setitem(_fallback._DISABLED, component, "a build error")
    with pytest.warns(
        _fallback.ISLAReferencePathWarning,
        match=r"cannot be built here \(it fell back\)",
    ) as record:
        assert getattr(m, resolve)(_OnCuda()) == reference
        assert getattr(m, resolve)(_OnCuda()) == reference
    assert [w.category for w in record] == [_fallback.ISLAReferencePathWarning]
    assert m.resolved_kernels[region] == "reference"


def test_the_tree_read_warns_on_cuda_where_float64_points_take_the_reference(
    monkeypatch,
):
    """On CUDA (mocked) float64 points resolve the tree read to its reference, with one
    ISLAReferencePathWarning giving the reason."""
    monkeypatch.setattr(fused_read, "HAS_TRITON", True)
    with pytest.warns(
        _fallback.ISLAReferencePathWarning,
        match=r"tree read does not take this forward pass \(float64 points\)",
    ):
        assert (
            _model("cpu")._resolve_tree_read_kernel(_OnCuda(torch.float64))
            == "reference"
        )


def test_resolved_kernels_report_a_forward_pass_s_paths_and_are_read_only():
    """Each region reports ``None`` before a forward pass and ``"reference"`` after one
    on the CPU, as with ``reference_kernels = True``; the report cannot be set."""
    inputs, q, _ = _case(n=200, n_q=50, device="cpu")
    want = dict.fromkeys(
        ("geometry region", "tree read", "geometry search"), "reference"
    )
    for reference in (False, True):
        m = _model("cpu").eval()
        m.reference_kernels = reference
        assert m.resolved_kernels == dict.fromkeys(want)
        with torch.no_grad():
            m(**inputs, prediction_points=q)
        assert m.resolved_kernels == want
    with pytest.raises(AttributeError):
        m.resolved_kernels = want


def test_a_call_the_fused_read_does_not_take_warns_once_on_cuda(monkeypatch):
    """Why the fused read does not take a call (``unsupported_reason``), and each such
    message of the read or its kernel basis: one ISLAReferencePathWarning on CUDA,
    however often it recurs, and an info line elsewhere."""
    basis, q, k, v = (torch.zeros(4, n, 2) for n in (1, 8, 8, 8))
    monkeypatch.setattr(fused_read, "HAS_TRITON", False)
    assert (
        fused_read.unsupported_reason(basis[:, :, 0], q, k, v)
        == "Triton is not importable"
    )
    monkeypatch.setattr(fused_read, "HAS_TRITON", True)
    assert (
        fused_read.unsupported_reason(basis[:, :, 0], q, k, v)
        == "a tensor is not on CUDA"
    )
    monkeypatch.setattr(tree_read, "_FALLBACKS_LOGGED", set())
    message = "ISLA: the fused tree read does not take this call (a reason); running the reference read."
    with pytest.warns(
        _fallback.ISLAReferencePathWarning, match=r"\(a reason\)"
    ) as record:
        tree_read._log_fallback(message, cuda=True)
        tree_read._log_fallback(message, cuda=True)
    assert len(record) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tree_read._log_fallback(message.replace("a reason", "another"), cuda=False)


def test_the_warning_classes_are_exported_from_the_package():
    """Users filter ISLA's warnings by class: both import from the package, which
    lists them in ``__all__``, as the classes ``_fallback`` warns with."""
    import physicsnemo.experimental.models.isla as isla
    from physicsnemo.experimental.models.isla import (
        ISLAFallbackWarning,
        ISLAReferencePathWarning,
    )

    assert ISLAFallbackWarning is _fallback.ISLAFallbackWarning
    assert ISLAReferencePathWarning is _fallback.ISLAReferencePathWarning
    assert {"ISLAFallbackWarning", "ISLAReferencePathWarning"} <= set(isla.__all__)


def test_a_reference_path_warning_is_not_a_build_fallback():
    """A fast path that does not take a call warns with ISLAReferencePathWarning, a
    category of its own: where ISLAFallbackWarning is an error (the module docstring's
    recipe, this directory's tests), a build fallback raises and a reference path
    warns."""
    assert not issubclass(
        _fallback.ISLAReferencePathWarning, _fallback.ISLAFallbackWarning
    )
    assert not issubclass(
        _fallback.ISLAFallbackWarning, _fallback.ISLAReferencePathWarning
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        warnings.simplefilter("error", _fallback.ISLAFallbackWarning)
        _fallback.not_taken(
            "ISLA: the fused tree read does not take this forward pass (a reason)."
        )
        with pytest.raises(_fallback.ISLAFallbackWarning, match="cannot be built on"):
            _fallback.disable("fused tree read", "a build error")
    assert [w.category for w in record] == [_fallback.ISLAReferencePathWarning]


def test_a_compiled_function_falls_back_to_eager(monkeypatch):
    """``compiled``: an option this torch does not know (at construction) and a Dynamo
    error at the first call both give the eager function's results, with one warning."""

    def fn(x):
        return torch.sin(x) * 2

    x = torch.randn(5)
    with pytest.warns(_fallback.ISLAFallbackWarning, match="compiled slice blocks"):
        f = _fallback.compiled(
            "compiled slice blocks", fn, options={"no_such_option": True}
        )
        assert torch.equal(f(x), fn(x))

    def refusing_compile(fn, **kwargs):
        def call(*args, **kw):
            raise torch._dynamo.exc.Unsupported("a construct this Dynamo cannot trace")

        return call

    monkeypatch.setattr(torch, "compile", refusing_compile)
    g = _fallback.compiled("compiled read projections", fn)
    with pytest.warns(_fallback.ISLAFallbackWarning, match="compiled read projections"):
        assert torch.equal(g(x), fn(x))
    assert torch.equal(g(x), fn(x))


def test_a_backward_graph_that_cannot_be_built_falls_back_with_its_forward():
    """``compiled`` builds a backward graph with its forward graph, so a backward that
    the backend cannot build makes the forward fall back (one warning) and ``backward()``
    runs eagerly, with the eager gradient."""
    from functorch.compile import make_boxed_func
    from torch._dynamo.backends.common import aot_autograd

    def backward_compiler(gm, example_inputs):
        raise RuntimeError("a backward graph this backend cannot lower")

    backend = aot_autograd(
        fw_compiler=lambda gm, ex: make_boxed_func(gm.forward),
        bw_compiler=backward_compiler,
    )

    def fn(x):
        return (torch.sin(x) * x).sum()

    x = torch.randn(7, requires_grad=True)
    (want,) = torch.autograd.grad(fn(x), x)
    f = _fallback.compiled("compiled slice blocks", fn, backend=backend)
    with pytest.warns(_fallback.ISLAFallbackWarning, match="compiled slice blocks"):
        y = f(x)
    (got,) = torch.autograd.grad(y, x)
    assert torch.equal(got, want)


def test_reference_grads_match_autograd_inside_a_custom_op():
    """``reference_grads`` (torch.func.vjp) gives autograd's gradients, also inside a
    custom operator's implementation, where autograd records nothing."""

    def ref(a, b):
        return a.sin() * b, (a * b).sum(-1)

    a, b = (
        torch.randn(4, 3, dtype=torch.float64),
        torch.randn(4, 3, dtype=torch.float64),
    )
    ga, gs = torch.randn(4, 3, dtype=torch.float64), torch.randn(4, dtype=torch.float64)
    a_, b_ = a.clone().requires_grad_(), b.clone().requires_grad_()
    want = torch.autograd.grad(ref(a_, b_), (a_, b_), (ga, gs))

    @torch.library.custom_op("isla_test::fallback_vjp", mutates_args=())
    def vjp(
        a: torch.Tensor, b: torch.Tensor, ga: torch.Tensor, gs: torch.Tensor
    ) -> list[torch.Tensor]:
        da, db = _fallback.reference_grads(ref, (a, b), (True, True), (ga, gs))
        return [da, db]

    for got, w in zip(vjp(a, b, ga, gs), want):
        assert torch.equal(got, w)
    assert _fallback.reference_grads(ref, (a, b), (False, True), (ga, None))[0] is None


@pytest.mark.slow  # a fresh process that imports the model
def test_a_triton_whose_modules_moved_counts_as_none():
    """A Triton from which ISLA cannot import its modules (here ``libdevice``) leaves
    HAS_TRITON False with one warning, and the model imports and runs on its references."""
    code = (
        "import sys, warnings\n"
        "sys.modules['triton.language.extra.libdevice'] = None\n"
        "warnings.simplefilter('always')\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    from physicsnemo.experimental.models.isla import _triton, ISLA\n"
        "print(_triton.HAS_TRITON, sum('the Triton import cannot be built' in str(x.message) for x in w))\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "-c", code]
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)  # noqa: S603
    assert out.stdout.split()[-2:] == ["False", "1"], out.stdout + out.stderr


def test_isla_compile_falls_back_to_eager_where_its_build_fails(monkeypatch):
    """``ISLA.compile`` where torch lacks the internal ``list_mode_options`` it reads for a
    ``mode``: the model stays eager, with one warning, and computes the eager model's
    outputs bitwise."""
    spec = {k: v for k, v in SPEC.items() if k != "interior"}
    torch.manual_seed(0)
    eager = ISLA(**spec)
    torch.manual_seed(0)
    model = ISLA(**spec)
    pts, nrm, w, drv = cloud(200, 3, seed=0, dtype=torch.float32)
    inputs = dict(
        boundary_meshes={"wall": soup(pts, nrm, w)},
        global_data={"g": drv},
        prediction_boundaries=["wall"],
    )
    inductor = __import__("torch._inductor", fromlist=["list_mode_options"])
    monkeypatch.delattr(inductor, "list_mode_options")
    with pytest.warns(_fallback.ISLAFallbackWarning, match="whole-model compile"):
        model.compile(mode="max-autotune")
        got = outputs(model(**inputs))
    want = outputs(eager(**inputs))
    assert all(torch.equal(got[k], want[k]) for k in want)


# ---- the model's paths on CUDA ----------------------------------------------------------------------------------


@pytest.mark.slow  # compiled blocks
@pytest.mark.cuda
@requires_cuda_triton
def test_the_blocks_cuda_graphs_fall_back_to_the_compiled_blocks(monkeypatch):
    """Where torch lacks the internal ``list_mode_options`` that the compiled blocks' CUDA
    graphs take their options from, a training step whose boundary tokens fill their
    budget (512 of the case's 700 cells) warns once, naming the CUDA graphs, and computes
    what the compiled blocks without graphs compute, bitwise."""
    case = _case()
    component = "CUDA graphs of the slice blocks"
    kw = dict(compile_blocks=True, n_boundary_tokens=512)
    monkeypatch.setitem(_fallback._DISABLED, component, "the reference from the start")
    want = _step(_model(**kw), case, autocast=True)
    monkeypatch.setattr(_fallback, "_DISABLED", {})
    inductor = __import__("torch._inductor", fromlist=["list_mode_options"])
    monkeypatch.delattr(inductor, "list_mode_options")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(**kw), case, autocast=True)
    assert _fallbacks(record) == [component]
    _equal(got, want)


#: (component, module, kernel): the forward kernel of each fused path whose build is made to fail.
FORWARD = [
    ("fused tree read", fused_read, "_fkr_fwd_kernel"),
    ("fused node means", fused_read, "_nm_leaf_kernel"),
    ("fused kernel basis", fused_basis, "_basis_fwd_kernel"),
    ("fused geometry region", "geo", "_geo_fwd_kernel"),
    ("fast geometry search", geometry_fast, "_canonical_kernel"),
    ("fast facet normals", geometry_fast, "_interpolated_direction_kernel"),
]
#: (component, module, kernel): a backward kernel of each fused path with a backward.
BACKWARD = [
    ("fused tree read", fused_read, "_fkr_bwd_source_kernel"),
    ("fused tree read", fused_read, "_fkr_bwd_point_kernel"),
    ("fused node means", fused_read, "_nm_down_kernel"),
    ("fused kernel basis", fused_basis, "_basis_bwd_kernel"),
    ("fused geometry region", "geo", "_geo_bwd_kernel"),
]


def _module(m):
    if m == "geo":
        from physicsnemo.experimental.models.isla import _geo_kernel

        return _geo_kernel
    return m


@pytest.mark.slow  # a sweep of every kernel's fallback
@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize(
    "component,module,kernel", FORWARD, ids=[k for _, _, k in FORWARD]
)
def test_a_forward_kernel_that_cannot_be_built_falls_back_to_its_reference(
    component, module, kernel, monkeypatch
):
    """The training step with one fused forward kernel refused computes what the step
    computes with that component on its reference from the start, and warns once:
    bitwise, but for the references that sum with CUDA's atomic ``index_add`` (the read
    and the node means), which repeat only to rounding (1e-5 relative in float32, as in
    ``test_isla_determinism.py``). The basis runs on its Triton kernels: where its Gluon
    kernels run, their own fallback tests cover them (``test_isla_tree_read.py``)."""
    if component == "fast facet normals" and geometry_fast.torch_libdevice() is None:
        pytest.skip(
            "no libdevice of torch's CUDA release: the facet normals run their torch code"
        )
    monkeypatch.setattr(
        fused_basis, "gluon_kernels", lambda device, meta, backward=False: None
    )
    case = _case()
    monkeypatch.setitem(_fallback._DISABLED, component, "the reference from the start")
    want = _step(_model(), case)
    monkeypatch.setattr(_fallback, "_DISABLED", {})
    monkeypatch.setattr(_module(module), kernel, _Refused(_out_of_resources))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(), case)
    assert _fallbacks(record) == [component]
    if component in ("fused tree read", "fused node means"):
        _close(got, want, 1e-5)
    else:
        _equal(got, want)


@pytest.mark.cuda
@requires_cuda_triton
def test_the_fast_search_s_fallback_gives_the_reference_s_outputs(monkeypatch):
    """The fast search op with its closest-weights kernel refused (it falls back inside
    the op; the kernel takes triangles) gives the reference op's outputs bitwise, its
    tie rows included, and warns once."""
    from physicsnemo.experimental.models.isla import _geometry as geometry
    from physicsnemo.mesh.geometry import compute_cell_normals
    from test.experimental.models.isla._geometry_cases import _bitwise, _box_ties

    mesh, q, _ = _box_ties(3)
    q, p = q.float().cuda(), mesh.points.float().cuda()
    cells, parity = geometry._canonical_cells(p, geometry._weld(p)[mesh.cells.cuda()])
    s = p[cells].double()
    n64 = parity[:, None].double() * compute_cell_normals(s[:, 1:] - s[:, :1])
    want = geometry._closest_candidates(q, p, cells, parity, n64)
    monkeypatch.setattr(
        geometry_fast, "_closest_weights_kernel", _Refused(_out_of_resources)
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = geometry._closest_candidates_fast(q, p, cells, parity, n64)
    assert _fallbacks(record) == ["fast geometry search"]
    assert len(got) == len(want) == 9 and want[6].numel() > 0
    assert all(_bitwise(a, b) for a, b in zip(got, want))


@pytest.mark.slow  # a sweep of every kernel's fallback
@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize(
    "component,module,kernel", BACKWARD, ids=[k for _, _, k in BACKWARD]
)
def test_a_backward_kernel_that_cannot_be_built_takes_its_reference_s_gradient(
    component, module, kernel, monkeypatch
):
    """The training step with one fused backward kernel refused (its forward ran fused)
    gives the fused step's outputs bitwise and its gradients to the fused paths'
    tolerance against their references in float32 (1e-4 relative: the geometry region's
    reference gradient, summed in another order, comes within 2e-5), and warns once."""
    case = _case()
    want = _step(_model(), case)
    monkeypatch.setattr(_module(module), kernel, _Refused(_ptxas))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(), case)
    assert _fallbacks(record) == [component]
    assert torch.equal(got[0], want[0])
    _close(got, want, 1e-4)


@pytest.mark.cuda
@requires_cuda_triton
def test_an_error_of_the_run_inside_a_kernel_still_raises(monkeypatch):
    """A CUDA error at a fused kernel's launch is not a build error: the step raises it
    and the component stays on its accelerated path."""

    class _Crashing:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError(
                    "CUDA error: an illegal memory access was encountered"
                )

            return launch

    monkeypatch.setattr(fused_read, "_fkr_fwd_kernel", _Crashing())
    with pytest.raises(RuntimeError, match="illegal memory access"):
        _step(_model(), _case())
    assert _fallback.enabled("fused tree read")


@pytest.mark.cuda
@requires_cuda_triton
def test_a_triton_that_refuses_the_inline_assembly_reads_the_tables_by_tl_load_bitwise(
    monkeypatch,
):
    """With a Triton that refuses ``tl.inline_asm_elementwise`` (forced; the kernels
    rebuilt), the fused basis reads its GELU tables by ``tl.load`` (one "PTX table
    load" warning) and the bfloat16 training step is bitwise the PTX load's. (The 16-bit
    basis on its Triton kernels: on a GPU its Gluon kernels are tested on, it would run
    on those, which read no inline assembly.)"""
    monkeypatch.setattr(
        fused_basis, "gluon_kernels", lambda device, meta, backward=False: None
    )
    case = _case()
    want = _step(_model(), case, autocast=True)

    def refused(*args, **kwargs):
        raise RuntimeError("inline assembly is not supported by this Triton")

    monkeypatch.setattr(triton.language, "inline_asm_elementwise", refused)
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    for k in (fused_basis._basis_fwd_kernel, fused_basis._basis_bwd_kernel):
        monkeypatch.setattr(
            k, "device_caches", type(k.device_caches)(k.device_caches.default_factory)
        )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(), case, autocast=True)
    assert _fallbacks(record) == ["PTX table load"]
    _equal(got, want)


#: The components with bf16x6 float32 dots, and their kernels.
_BF16X6 = (
    "float32 kernel terms by bfloat16 products",
    "float32 basis dots by bfloat16 products",
)
_BF16X6_KERNELS = (
    (fused_read, "_fkr_fwd_kernel"),
    (fused_read, "_fkr_bwd_point_kernel"),
    (fused_basis, "_basis_fwd_kernel"),
    (fused_basis, "_basis_bwd_kernel"),
)


class _RefusedBf16x6:
    """A read or basis kernel that the installed Triton cannot build with bf16x6 dots: a launch
    with ``F32_DOT="bf16x6"`` raises Triton's PTXAS error, any other runs the kernel."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            if kwargs.get("F32_DOT") == "bf16x6":
                raise _ptxas()
            return self.kernel[grid](*args, **kwargs)

        return launch


@pytest.mark.parametrize(
    "value,capability,precision",
    [
        (None, (10, 0), "ieee"),
        ("0", (10, 0), "ieee"),
        ("true", (10, 3), "ieee"),
        ("1", (10, 0), "bf16x6"),
        ("1", (10, 3), "bf16x6"),
        ("1", (9, 0), "ieee"),
        ("1", (12, 0), "ieee"),
    ],
)
def test_float32_dots_follow_cublas_float32_emulation_switch(
    value, capability, precision, monkeypatch
):
    """The float32 Triton dots are bf16x6 only where the process opts into cuBLAS's
    float32 emulation (``CUBLAS_EMULATE_SINGLE_PRECISION=1``) and cuBLAS emulates on
    the device (compute capability 10.0 or 10.3, CUDA 12.9 or later), else IEEE
    float32; always IEEE off CUDA. (A stand-in for the device's capability.)"""
    if value is None:
        monkeypatch.delenv("CUBLAS_EMULATE_SINGLE_PRECISION", raising=False)
    else:
        monkeypatch.setenv("CUBLAS_EMULATE_SINGLE_PRECISION", value)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: capability)
    monkeypatch.setattr(torch.version, "hip", None)
    isla_triton.float32_dot_precision.cache_clear()
    try:
        for cuda, want in (("12.9", precision), ("12.8", "ieee")):
            monkeypatch.setattr(torch.version, "cuda", cuda)
            isla_triton.float32_dot_precision.cache_clear()
            assert isla_triton.float32_dot_precision(torch.device("cuda", 0)) == want
            assert isla_triton.float32_dot_precision(torch.device("cpu")) == "ieee"
    finally:
        isla_triton.float32_dot_precision.cache_clear()


@pytest.mark.cuda
@requires_cuda_triton
def test_without_float32_emulation_the_read_sums_float32_kernel_terms_in_ieee(
    monkeypatch,
):
    """Without the opt-in, the float32 training step builds no bf16x6 dot, in the read
    or in the basis: it is bitwise the step with bf16x6 disabled from the start, and
    warns of nothing."""
    monkeypatch.setattr(isla_triton, "float32_dot_precision", lambda device: "ieee")
    case = _case()
    for component in _BF16X6:
        monkeypatch.setitem(_fallback._DISABLED, component, "from the start")
    want = _step(_model(), case)
    monkeypatch.setattr(_fallback, "_DISABLED", {})
    for module, k in _BF16X6_KERNELS:
        monkeypatch.setattr(module, k, _RefusedBf16x6(getattr(module, k)))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(), case)
    assert _fallbacks(record) == []
    _equal(got, want)


@pytest.mark.cuda
@requires_cuda_triton
def test_a_triton_without_bf16x6_dots_sums_the_float32_kernel_terms_bitwise(
    monkeypatch,
):
    """In a process that opts into float32 emulation, with the bf16x6 dots of the read's
    kernel terms and of the basis MLP refused, the float32 training step sums the kernel
    terms by the broadcast sum and runs the basis's IEEE dots (one warning for each
    component), bitwise the step with both components on their fallbacks from the
    start. (Under emulation the float32 basis runs on its Triton kernels, not the Gluon
    forward.)"""
    monkeypatch.setattr(isla_triton, "float32_dot_precision", lambda device: "bf16x6")
    case = _case()
    for component in _BF16X6:
        monkeypatch.setitem(_fallback._DISABLED, component, "from the start")
    want = _step(_model(), case)
    monkeypatch.setattr(_fallback, "_DISABLED", {})
    for module, k in _BF16X6_KERNELS:
        monkeypatch.setattr(module, k, _RefusedBf16x6(getattr(module, k)))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(), case)
    assert sorted(_fallbacks(record)) == sorted(_BF16X6)
    _equal(got, want)


@pytest.mark.cuda
@requires_cuda_triton
def test_compiled_blocks_with_an_unknown_inductor_option_run_eagerly(monkeypatch):
    """Inductor options this torch does not know (the blocks' and the read's) leave the
    blocks, the read's projections and the head frame's logits eager, with one warning
    each (none for the blocks' CUDA graphs, which need the compiled blocks): the step is
    bitwise the eager step."""
    case = _case()
    ### Filled: the step asks for the blocks' CUDA graphs.
    kw = dict(n_boundary_tokens=512)
    want = _step(_model(**kw), case)
    unknown = {**isla_model._block_compile_options(), "no_such": True}
    monkeypatch.setattr(isla_model, "_block_compile_options", lambda: unknown)
    monkeypatch.setattr(tree_read, "_block_compile_options", lambda: unknown)
    monkeypatch.setattr(tree_read, "_COMPILED", {})
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(compile_blocks=True, **kw), case)
    assert _fallbacks(record) == [
        "compiled head frame logits",
        "compiled read projections",
        "compiled slice blocks",
    ]
    _equal(got, want)


@pytest.mark.cuda
@requires_cuda_triton
def test_without_the_engine_query_each_fused_read_takes_its_own_basis_gradient(
    monkeypatch,
):
    """Without ``torch._C._will_engine_execute_node`` (deleted) the reads pass their own
    basis gradients to autograd instead of the shared sum: the same gradients up to the
    order of the bfloat16 sum, with one warning."""
    case = _case()
    want = _step(_model(), case, autocast=True)
    monkeypatch.delattr(torch._C, "_will_engine_execute_node")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(), case, autocast=True)
    assert _fallbacks(record) == ["shared basis gradient"]
    assert torch.equal(got[0], want[0])
    _close(got, want, 1e-2)


@pytest.mark.slow  # compiled blocks
@pytest.mark.cuda
@requires_cuda_triton
def test_without_the_activation_budget_the_blocks_compile_without_it(monkeypatch):
    """Without the prototype ``region_activation_memory_budget`` (deleted), a model with
    ``block_activation_budget`` below 1 compiles its blocks without the budget (one
    warning): bitwise the step at a budget of 1."""
    case = _case()
    want = _step(_model(compile_blocks=True), case)
    monkeypatch.delattr(torch.autograd.graph, "region_activation_memory_budget")
    model = _model(compile_blocks=True)
    model.block_activation_budget = 0.8
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(model, case)
    assert _fallbacks(record) == ["block activation budget"]
    _equal(got, want)


@pytest.mark.cuda
@requires_cuda_triton
def test_an_unknown_launch_option_is_a_build_error():
    """Triton rejecting a launch option it does not know (raised from Triton's own code,
    as a renamed option would be) is a build error."""

    @triton.jit
    def _noop(x_ptr):
        pass

    error = _raised(
        lambda: _noop[(1,)](torch.zeros(1, device="cuda"), no_such_isla_option=1)
    )
    found, text = _fallback.build_error(error), repr(error)
    ### The error's traceback holds Triton's frames and their tensors in a reference cycle:
    ### collect it now, not during a later test that counts the allocated memory.
    del error
    gc.collect()
    assert found, text


@pytest.mark.cuda
@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_gelu_tables_hold_aten_s_gelu_backward(dtype):
    """The fused basis's backward table holds GELU's gradient by autograd, bitwise
    aten's ``gelu_backward(1, x)`` at every 16-bit value."""
    _, table = fused_basis._gelu_tables(torch.device("cuda"), dtype)
    x = (
        torch.arange(1 << 16, dtype=torch.int32, device="cuda")
        .to(torch.int16)
        .view(dtype)
        .float()
    )
    want = torch.ops.aten.gelu_backward(torch.ones_like(x), x)
    got = table.view(torch.int32).view(-1, 2)[
        :, 1
    ]  # each entry: (GELU, its gradient) as float32 bits
    assert torch.equal(got, want.view(torch.int32))


def test_the_reference_read_in_chunks_of_points_is_the_read_of_every_pair():
    """``kernel_read`` over ranges of points (a point read whole) gives the read of
    every pair at once, and its gradients, to rounding (CPU, float64: the matmul and the
    vectorized exponential of a shorter range may round otherwise)."""
    from physicsnemo.experimental.models.isla._segment_softmax import (
        PairPlan,
        kernel_read,
    )

    g = torch.Generator().manual_seed(0)
    n_q, n_b, h, kc, c, f = 40, 30, 8, 4, 8, 16
    counts = torch.randint(0, 60, (n_q,), generator=g)
    counts[5] = 0
    qi = torch.repeat_interleave(torch.arange(n_q), counts)
    bj = torch.randint(0, n_b, (int(counts.sum()),), generator=g)
    leaves = [
        torch.randn(int(counts.sum()), f, generator=g, dtype=torch.float64),
        torch.randn(h, f, generator=g, dtype=torch.float64),
        -torch.rand(n_b, generator=g, dtype=torch.float64),
        torch.randn(n_q, h, kc, generator=g, dtype=torch.float64),
        torch.randn(n_b, h, kc, generator=g, dtype=torch.float64),
        torch.randn(n_b, h, c, generator=g, dtype=torch.float64),
    ]
    plan = PairPlan.build(qi, bj, n_q, n_b)
    seed = torch.randn(n_q, h, c, generator=g, dtype=torch.float64)
    results = []
    for max_pairs in (1 << 30, 100, 1):
        xs = [t.clone().requires_grad_() for t in leaves]
        out = kernel_read(*xs[:3], *xs[3:], plan, 0.5, max_pairs)
        out.backward(seed)
        results.append([out.detach()] + [x.grad for x in xs])
    assert len(plan.point_chunks(100)) > 1
    for got in results[1:]:
        for a, b in zip(got, results[0]):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


# ---- the boundary read's Warp trees and walk ----------------------------------------------------------------


def _warp_refused(*args, **kwargs):
    """A Warp kernel that the installed Warp cannot build (its code generator's error,
    as a new release could raise)."""
    from warp._src.codegen import WarpCodegenError

    raise WarpCodegenError("the installed Warp cannot build this kernel")


def test_warp_s_build_errors_are_told_from_errors_of_the_run():
    """Warp's own code-generation error is a build error; a kernel's CUDA failure, a
    ``RuntimeError`` Warp raises at the run, is not."""
    assert _fallback.build_error(_raised(_warp_refused))
    assert not _fallback.build_error(
        RuntimeError("Warp CUDA error 700: an illegal memory access was encountered")
    )


def test_an_error_raised_while_warp_loads_a_module_is_a_build_error(monkeypatch):
    """A plain ``Exception`` raised inside Warp's public ``Module.load`` (as Warp
    reports a module that fails to load) is a build error, found without Warp's
    private package path (removed here, as a Warp release could move it)."""
    import warp

    class Unloadable:
        @property
        def options(self):
            raise Exception("Failed to load CUDA module 'isla'")

    error = _raised(lambda: warp.Module.load(Unloadable(), "cpu"))
    monkeypatch.delattr(warp, "_src")
    assert _fallback.build_error(error)


@pytest.mark.slow  # the intrinsic build's and walk's fallbacks on each device
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "component,fast",
    [
        ("intrinsic tree build", "_build_warp"),
        ("intrinsic box walk", "_box_pairs_warp"),
    ],
    ids=["build", "walk"],
)
def test_the_intrinsic_build_and_walk_fall_back_where_warp_cannot_build_them(
    component, fast, device, monkeypatch
):
    """The training step with the boundary read's Warp build or walk refused (its
    trees, its walk of every point) computes what the step
    computes with that component on its torch reference from the start, bitwise (to
    rounding for the build on CUDA, whose torch sums are not repeatable there), warns
    once, and agrees with the Warp step: the walk's reference gives the same lists,
    so bitwise; the build's gives the same trees from its own sums and eigensolve, so
    the step agrees to rounding (1e-5 relative in float32)."""
    case = _case(device=device)
    assert case[0]["boundary_meshes"]["wall"].n_cells < _model(device).n_boundary_tokens
    monkeypatch.setitem(_fallback._DISABLED, component, "the reference from the start")
    want = _step(_model(device), case)
    monkeypatch.setattr(_fallback, "_DISABLED", {})
    warp_step = _step(_model(device), case)
    monkeypatch.setattr(tree_intrinsic, fast, _warp_refused)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(device), case)
    assert _fallbacks(record) == [component]
    assert any(
        f"and Warp {tree_intrinsic.wp.__version__} (" in str(w.message) for w in record
    )
    if component == "intrinsic tree build" and device == "cuda":
        _close(got, want, 1e-5)
    else:
        _equal(got, want)
    if component == "intrinsic box walk":
        _equal(got, warp_step)
    else:
        _close(got, warp_step, 1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_a_warp_without_launch_records_launches_the_build_plainly(device, monkeypatch):
    """Where Warp's launch record cannot be made (``record_cmd`` refused, as a
    changed launch API would), the build launches each kernel plainly: the training
    step bitwise, and one warning. Only the build's kernels are refused their record:
    the geometry search records its own launches, with no fallback of its own."""
    case = _case(device=device)
    want = _step(_model(device), case)
    plain = tree_intrinsic.wp.launch

    def launch(kernel, *args, record_cmd=False, **kwargs):
        if record_cmd and kernel.func.__module__ == tree_intrinsic.__name__:
            raise TypeError("launch() got an unexpected keyword argument 'record_cmd'")
        return plain(kernel, *args, record_cmd=record_cmd, **kwargs)

    monkeypatch.setattr(tree_intrinsic.wp, "launch", launch)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = _step(_model(device), case)
    assert _fallbacks(record) == ["Warp launch replay"]
    _equal(got, want)


def test_an_error_of_the_run_inside_the_intrinsic_build_still_raises(monkeypatch):
    """A CUDA failure of a Warp kernel of the build (a ``RuntimeError`` at the run) is
    not a build error: it raises, and nothing falls back."""

    def failing(*args, **kwargs):
        raise RuntimeError(
            "Warp CUDA error 700: an illegal memory access was encountered"
        )

    monkeypatch.setattr(tree_intrinsic, "_build_warp", failing)
    case = _case(device="cpu")
    with (
        warnings.catch_warnings(record=True) as record,
        pytest.raises(RuntimeError, match="Warp CUDA error"),
    ):
        warnings.simplefilter("always")
        _step(_model("cpu"), case)
    assert _fallbacks(record) == []


def _gelu_block_and_input():
    torch.manual_seed(0)
    return blocks._SliceBlock(64, 16, 1).cuda(), torch.randn(1, 4000, 64, device="cuda")


def _refusing(*args, **kwargs):
    raise TypeError("_addmm_activation() got an unexpected keyword argument 'use_gelu'")


def _refused(*args, **kwargs):
    raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul")


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("change", ["deleted", "refusing", "refused"])
def test_a_fused_gelu_product_that_cannot_run_falls_back_to_the_mlp_once(
    change, monkeypatch
):
    """Without the private ``torch._addmm_activation`` (deleted), or where it raises (a
    changed signature, a cuBLASLt that refuses the product), the block's MLP is the
    module's bitwise, with one warning, and the API is not called again."""
    calls = []
    if change == "deleted":
        monkeypatch.delattr(torch, "_addmm_activation", raising=False)
    else:
        error = _refusing if change == "refusing" else _refused

        def failing(*args, **kwargs):
            calls.append(1)
            error()

        monkeypatch.setattr(torch, "_addmm_activation", failing)
    block, x = _gelu_block_and_input()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        want = block.mlp(x)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            got = [block._mlp(x), block._mlp(x)]
    assert _fallbacks(record) == ["fused GELU product"]
    assert len(calls) == (change != "deleted")
    assert all(torch.equal(g, want) for g in got)


@pytest.mark.slow  # compiles a block
@pytest.mark.cuda
@requires_cuda_triton
def test_a_failing_fused_gelu_product_falls_back_alone_inside_a_compiled_block(
    monkeypatch,
):
    """The fused product is a custom operator, which runs at run time inside a compiled
    graph: there too a failing call falls back to the product and GELU alone (one
    warning, for that component only), and the compiled block's MLP is the module's up
    to the compiled kernels' rounding."""
    monkeypatch.setattr(torch, "_addmm_activation", _refused)
    block, x = _gelu_block_and_input()
    compiled = torch.compile(block._mlp, fullgraph=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        want = block.mlp(x)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            got = compiled(x)
    assert _fallbacks(record) == ["fused GELU product"]
    eps = torch.finfo(torch.bfloat16).eps
    assert (
        got.float() - want.float()
    ).abs().max() <= 8 * eps * want.float().abs().max()


@pytest.mark.cuda
@requires_cuda
def test_an_error_of_the_run_inside_the_fused_gelu_product_still_raises(monkeypatch):
    """Out of memory inside the fused product is an error of the run: it raises, and the
    product stays on."""

    def failing(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(torch, "_addmm_activation", failing)
    block, x = _gelu_block_and_input()
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
        pytest.raises(torch.OutOfMemoryError),
    ):
        block._mlp(x)
    assert _fallback.enabled("fused GELU product")


@pytest.mark.cuda
@requires_cuda
def test_training_never_calls_the_fused_gelu_product(monkeypatch):
    """With gradients, without autocast, in float64 or with the exact GELU the block runs
    its MLP module: training's arithmetic is unchanged."""

    def failing(*args, **kwargs):
        raise AssertionError("called")

    monkeypatch.setattr(torch, "_addmm_activation", failing)
    block, x = _gelu_block_and_input()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(block._mlp(x), block.mlp(x))
    with torch.no_grad():
        assert torch.equal(block._mlp(x), block.mlp(x))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            block64, x64 = blocks._SliceBlock(64, 16, 1).cuda().double(), x.double()
            assert torch.equal(block64._mlp(x64), block64.mlp(x64))
            block.mlp[1].approximate = "none"
            assert torch.equal(block._mlp(x), block.mlp(x))
    assert _fallback.enabled("fused GELU product")
