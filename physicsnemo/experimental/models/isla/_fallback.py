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

r"""ISLA's accelerated paths and their references: one rule for a torch, Triton or Warp
that cannot build one.

Every accelerated path of ISLA (its Triton kernels, its ``torch.compile`` regions, the
few internal torch APIs it uses, and the boundary read's Warp trees and walk) has a
reference that computes the same function, up to rounding (:data:`COMPONENTS`). When the
installed torch, Triton or Warp cannot build the accelerated path (a Triton or Warp
compile error, an Inductor option or a private attribute that a release removed, a
changed Warp launch API), :func:`run` warns once, with :class:`ISLAFallbackWarning`, naming the
component, the versions and the error, and runs the reference for that component for the
rest of the process. A run's own errors (CUDA errors, out of memory, wrong shapes, NaNs)
are not build errors (:func:`build_error`) and raise as they are. A call of a private
torch API, whose name, arguments and errors may change in any release, falls back on
any error but out of memory or a CUDA error (``run(..., private=True)``).

On CUDA, a region whose fast path does not take a forward pass or a call (float64
inputs, no Triton, a size beyond the kernel's limits) runs its reference with an
:class:`ISLAReferencePathWarning` giving the reason (:func:`not_taken`), a category of
its own: the recipe below leaves it a warning.

To make a fallback an error instead (a test suite on a new release, say), turn the
warning into one: ``warnings.simplefilter("error", ISLAFallbackWarning)``, or in pytest
``-W error::physicsnemo.experimental.models.isla.ISLAFallbackWarning``. Both classes
are exported by :mod:`physicsnemo.experimental.models.isla`.

The fused kernels' backward passes are first order: one that runs with gradient mode on,
as under ``create_graph=True``, raises (:func:`first_order`). Second derivatives need
the references (``model.reference_kernels = True``).
"""

import contextlib
import functools
import gc
import importlib
import logging
import sys
import traceback
import types
import warnings
from collections.abc import Callable, Sequence
from typing import TypeVar

import torch

from physicsnemo.utils._tracing import is_tracing

logger = logging.getLogger(__name__)
T = TypeVar("T")

#: Every component that can fall back, with its reference path and what the reference
#: costs.
COMPONENTS = {
    "Triton import": "every Triton kernel's torch reference, as with no Triton installed",
    "fused tree read": "the reference read (kernel_read), checkpointed per chunk of pairs, with the reference node means and kernel basis, not bitwise repeatable on CUDA",
    "fused node means": "the reference node means (node_means), not bitwise repeatable on CUDA",
    "fused kernel basis": "the reference basis MLP, checkpointed per chunk of pairs",
    "Gluon kernel basis": "the fused kernel basis's plain Triton kernels, the same function up to summation order, slower",
    "PTX table load": "tl.load of the same table entries in the fused basis kernels, bitwise the same",
    "float32 kernel terms by bfloat16 products": "float32 broadcast sums for the fused read's kernel terms",
    "float32 basis dots by bfloat16 products": "IEEE float32 dots in the fused basis kernels, on the CUDA cores",
    "fused geometry region": "the eager geometry region (_blocks._geo_region)",
    "fast geometry search": "the reference weld, canonical cells and closest-point weights, bitwise the same",
    "fast facet normals": "the reference interpolated normals' corner normals, cones' orientation filter and tilts and direction, bitwise the same",
    "compiled slice blocks": "the slice blocks in eager mode",
    "CUDA graphs of the slice blocks": "the compiled slice blocks without CUDA graphs: the same kernels, with more host work per call",
    "compiled read projections": "the read's projections in eager mode",
    "compiled head frame logits": "the head frame's routing logits in eager mode",
    "whole-model compile": "the model in eager mode",
    "shared basis gradient": "each fused read's own basis gradient (one more basis-sized buffer in its backward)",
    "block activation budget": "the compiled blocks without the budget (all their default activations saved)",
    "Warp launch replay": "a plain wp.launch per kernel and level, bitwise the same, with more host work per launch",
    "intrinsic tree build": "the torch build (torch.linalg.eigh per node, a level at a time): the same rule, other bits, not bitwise repeatable on CUDA",
    "intrinsic box walk": "the torch walk (a level at a time, the same float32 test): the same lists, more memory",
    "fused GELU product": "the slice block MLP's first product (with its bias) and tanh GELU as two kernels, the GELU on the rounded product",
    "split-reduction threshold": "Inductor's own split-reduction heuristic in the compiled regions, slower on compute capability 10 and above",
}


class ISLAFallbackWarning(RuntimeWarning):
    r"""An accelerated path of ISLA cannot be built on the installed torch, Triton or
    Warp, and its reference runs instead."""


class _UntestedVersionWarning(ISLAFallbackWarning):
    r"""An :class:`ISLAFallbackWarning` of a path that runs only on the versions it is
    tested on, on another version: nothing failed to build."""


class ISLAReferencePathWarning(RuntimeWarning):
    r"""On CUDA, an accelerated path of ISLA does not take a forward pass or a call, and
    its reference runs instead: its inputs or configuration are outside what it takes,
    or it fell back earlier in the process (of which one :class:`ISLAFallbackWarning`
    warned). Not itself a fallback: not an :class:`ISLAFallbackWarning`."""


#: The components that fell back, each with the error that made it fall back.
_DISABLED: dict[str, str] = {}


def enabled(component: str) -> bool:
    r"""Whether ``component`` (one of :data:`COMPONENTS`) still runs its accelerated path."""
    return component not in _DISABLED


def _versions() -> str:
    triton, warp = sys.modules.get("triton"), sys.modules.get("warp")
    versions = f"torch {torch.__version__} with Triton {getattr(triton, '__version__', 'not imported')}"
    return versions if warp is None else f"{versions} and Warp {getattr(warp, '__version__', 'unknown')}"


def _summary(error: BaseException) -> str:
    r"""The error's type and first line, and its causes' (Dynamo's wrapper of a backend's
    error says only that the backend raised), each once."""
    parts, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        parts.append(f"{type(error).__name__}: {next(iter(str(error).strip().splitlines()), '')}")
        error = getattr(error, "inner_exception", None) or error.__cause__
    return " ".join(parts)


def disable(component: str, error: BaseException | str, untested: bool = False) -> None:
    r"""Switch ``component`` to its reference for the rest of the process, with one
    :class:`ISLAFallbackWarning` (and the same text through ISLA's logger). ``error`` is
    the build error, or its summary; with ``untested``, the reason a path that runs only
    on the versions it is tested on does not run on these (a
    :class:`_UntestedVersionWarning`)."""
    if component not in COMPONENTS:
        raise KeyError(f"unknown ISLA component {component!r}; one of {sorted(COMPONENTS)}")
    if component in _DISABLED:
        return
    why = error if isinstance(error, str) else _summary(error)
    state = "runs only on the versions it is tested on, not" if untested else "cannot be built"
    message = (
        f"ISLA: the {component} {state} on {_versions()} ({why}); "
        f"running its reference path from now on: {COMPONENTS[component]}. The model computes the same "
        "function up to rounding, more slowly."
    )
    logger.warning(message)
    ### Warned first: where the warning is an error (a test suite), the component stays as it was.
    warnings.warn(message, _UntestedVersionWarning if untested else ISLAFallbackWarning, stacklevel=3)
    _DISABLED[component] = why


def not_taken(message: str) -> None:
    r"""One :class:`ISLAReferencePathWarning` with ``message`` (and the same text
    through ISLA's logger): on CUDA, a fast path does not take a forward pass or a call,
    for the reason ``message`` gives, and its reference runs. The caller warns once per
    choice or reason."""
    logger.warning(message)
    warnings.warn(message, ISLAReferencePathWarning, stacklevel=3)


def first_order(backward: Callable) -> Callable:
    r"""``backward``, a fused kernel's backward pass, raising a ``RuntimeError`` when it
    runs with gradient mode on, which in a backward pass means ``create_graph=True``:
    the kernel records no graph of its own gradient, so a second derivative would
    leave out its term without a word. The references are differentiable twice
    (``model.reference_kernels = True``)."""

    @functools.wraps(backward)
    def checked(ctx, *grads):
        if torch.is_grad_enabled():
            raise RuntimeError(
                f"ISLA: the fused kernel's backward pass ({backward.__qualname__}) is first order and cannot "
                "record a graph for a second derivative (create_graph=True); set model.reference_kernels = True "
                "for second derivatives."
            )
        return backward(ctx, *grads)

    return checked


def _code(fn) -> object:
    return getattr(getattr(fn, "__wrapped__", fn), "__code__", None)


def _module_name(obj) -> str:
    return obj.__name__ if isinstance(obj, types.ModuleType) else ""


def _toolchain(name: str) -> bool:
    return name.split(".")[0] in ("torch", "triton", "warp")


def _out_of_resources_of_the_run(error: BaseException) -> bool:
    r"""Whether ``error`` is, or wraps, an out-of-memory or CUDA error (Dynamo and Inductor
    wrap whatever a compile raises, the kernels they run while they tune included)."""
    run_errors = tuple(t for t in (torch.OutOfMemoryError, getattr(torch, "AcceleratorError", None), MemoryError) if t)
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, run_errors):
            return True
        error = getattr(error, "inner_exception", None) or error.__cause__ or error.__context__
    return False


def build_error(error: BaseException) -> bool:
    r"""Whether ``error`` says that the installed torch or Triton cannot build an
    accelerated path, as opposed to an error of the run itself. By capability, with no
    version list. An out-of-memory or CUDA error, or one that wraps it, is never one.
    Otherwise it is one of

    1. an error type the toolchain raises while it builds: Triton's own
       (:class:`triton.TritonError`: compilation, ptxas, out of resources) and those of
       Dynamo and Inductor (raised while a function is traced or compiled; a compiled
       graph's own execution raises its CUDA or memory errors as they are);
    2. any error raised while a build entry point runs: :func:`triton.compile` (an MLIR
       or LLVM pass failure is a plain ``RuntimeError``) or :func:`torch.compile` (an
       unknown Inductor option is a ``RuntimeError`` at construction);
    3. Triton rejecting how it is called, a ``LookupError``, ``TypeError``,
       ``AssertionError`` or ``ImportError`` raised through Triton's own code (an
       unknown launch option, a changed signature); its launcher raises CUDA failures
       as ``RuntimeError`` and a bad pointer as ``ValueError``, which stay errors of the
       run;
    4. a missing API: an ``AttributeError`` or ``ImportError`` for a name in a torch,
       Triton or Warp module;
    5. Warp's own: an error type of Warp's (its code generator's), any error raised
       while Warp builds a module (``Module.load``: a compiler's failure is a plain
       ``RuntimeError``), or Warp rejecting how it is called, a ``LookupError``,
       ``TypeError``, ``AssertionError`` or ``AttributeError`` raised through Warp's own
       code (a changed launch API); Warp raises a kernel's CUDA failure as
       ``RuntimeError``, which stays an error of the run.
    """
    if _out_of_resources_of_the_run(error):
        return False
    module = type(error).__module__
    if module.split(".")[0] in ("triton", "warp") or module.startswith(("torch._dynamo", "torch._inductor")):
        return True
    frames = [frame for frame, _ in traceback.walk_tb(error.__traceback__)]
    triton = sys.modules.get("triton")
    warp_load = getattr(getattr(sys.modules.get("warp"), "Module", None), "load", None)
    entries = {_code(torch.compile), _code(getattr(triton, "compile", None)), _code(warp_load)} - {None}
    if any(frame.f_code in entries for frame in frames):
        return True
    owners = {frame.f_globals.get("__name__", "").split(".")[0] for frame in frames}
    if isinstance(error, (LookupError, TypeError, AssertionError, ImportError)) and "triton" in owners:
        return True
    if isinstance(error, (LookupError, TypeError, AssertionError, AttributeError)) and "warp" in owners:
        return True
    if isinstance(error, AttributeError):
        return _toolchain(_module_name(getattr(error, "obj", None)))
    if isinstance(error, ImportError):
        return _toolchain(error.name or "")
    return False


def run(component: str, fast: Callable[[], T], reference: Callable[[], T], private: bool = False) -> T:
    r"""``fast()``, the accelerated path of ``component``, or ``reference()`` once the
    component has fallen back: at once if it fell back before, or when ``fast()`` raises
    a :func:`build_error` (with ``private``, for a fast path that is a private torch
    API's call, any error but out of memory or a CUDA error), after which
    :func:`disable` records the fall-back (once the reference has run: a reference that
    raises too propagates its error, and the component stays as it was). Any other
    error raises. Inside a traced region there is no ``try``: a build error of a traced
    call is the compile's error, which the compiled region's own :func:`run`
    (:func:`compiled`) takes."""
    if component in _DISABLED:
        return reference()
    if is_tracing():
        return fast()
    try:
        return fast()
    except Exception as error:
        if not (build_error(error) or private and not _out_of_resources_of_the_run(error)):
            raise
        ### Only the error's text outlives this block: its traceback holds the fast path's buffers,
        ### in a reference cycle where a frame holds the error, which is collected before the reference runs.
        why = _summary(error)
    gc.collect()
    try:
        out = reference()
    except BaseException as error:
        error.add_note(
            f"ISLA: raised by the reference path of the {component}, run after its accelerated path raised ({why})"
        )
        raise
    disable(component, why)
    return out


def replay(recorded: Callable[[], None], plain: Callable[[], None]) -> None:
    r"""``recorded()``, a Warp launch made from its record or recorded now, or ``plain()``,
    the same launch by ``wp.launch``, once Warp's launch record cannot be made or
    replayed: an ``AttributeError`` or ``TypeError`` of the record's API, after which
    :func:`disable` switches the "Warp launch replay" for the rest of the process."""
    if enabled("Warp launch replay"):
        try:
            recorded()
            return
        except (AttributeError, TypeError) as error:
            disable("Warp launch replay", error)
    plain()


def compiled(component: str, fn: Callable, eager: Callable | None = None, **compile_kwargs) -> Callable:
    r"""``fn`` through ``torch.compile(fn, **compile_kwargs)``, with ``eager`` (default
    ``fn`` itself) as the reference, both of building the compiled function and of every
    call (a function is traced and compiled at its first call and at each recompile).
    Under gradient a call compiles its backward graph with its forward graph (where torch
    has the internal setting for it), so that a backward that Inductor cannot build fails
    here, where the forward can still fall back, and not in ``backward()``."""
    eager = fn if eager is None else eager
    built = run(component, lambda: torch.compile(fn, **compile_kwargs), lambda: eager)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        with _backward_with_forward() if torch.is_grad_enabled() else contextlib.nullcontext():
            return run(component, lambda: built(*args, **kwargs), lambda: eager(*args, **kwargs))

    return call


def _backward_with_forward():
    r"""AOTAutograd's setting that compiles a graph's backward with its forward, or no
    setting where torch has none by that name (the backward then compiles lazily, in
    ``backward()``, as by default)."""
    try:
        config = importlib.import_module("torch._functorch.config")
    except ImportError:
        return contextlib.nullcontext()
    if not hasattr(config, "force_non_lazy_backward_lowering"):
        return contextlib.nullcontext()
    return config.patch(force_non_lazy_backward_lowering=True)


def reference_grads(
    reference: Callable[..., torch.Tensor | tuple],
    inputs: Sequence,
    needs: Sequence[bool],
    grads: Sequence[torch.Tensor | None],
    autocast: tuple[str, bool, torch.dtype] | None = None,
) -> tuple[torch.Tensor | None, ...]:
    r"""The gradients of ``reference(*inputs)`` in the inputs flagged by ``needs`` (and
    ``None`` for the others), given the outputs' gradients ``grads`` (``None`` for an
    output without one): the backward of a fused path whose backward kernels cannot be
    built. By autograd, so that a checkpointed reference keeps its memory; inside a
    custom operator's implementation, where autograd records nothing, by
    :func:`torch.func.vjp` (whose reference must then not checkpoint). ``autocast``
    ``(device type, enabled, dtype)`` is the forward pass's autocast state, under which
    the reference is recomputed."""
    cast = torch.autocast(autocast[0], dtype=autocast[2], enabled=autocast[1]) if autocast else contextlib.nullcontext()
    diff = [x.detach() for x, need in zip(inputs, needs) if need]

    def f(*diff):
        it = iter(diff)
        with cast:
            out = reference(*[next(it) if need else x for x, need in zip(inputs, needs)])
        return out if isinstance(out, tuple) else (out,)

    with torch.enable_grad():
        records = (torch.ones(1, requires_grad=True) * 1).requires_grad
        if records:
            diff = [x.requires_grad_() for x in diff]
            outs = f(*diff)
    if not records:
        outs, pull = torch.func.vjp(f, *diff)
    cot = [torch.zeros_like(o) if g is None else g.to(o.dtype) for o, g in zip(outs, grads)]
    if records:
        used = [(o, g) for o, g in zip(outs, cot) if o.requires_grad]
        got = torch.autograd.grad([o for o, _ in used], diff, [g for _, g in used], allow_unused=True) if used else [None] * len(diff)
    else:
        got = pull(tuple(cot))
    it = iter(got)
    return tuple(next(it) if need else None for need in needs)


def autocast_state(device_type: str) -> tuple[str, bool, torch.dtype]:
    r"""The autocast state on ``device_type``, for :func:`reference_grads`."""
    return device_type, torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)
