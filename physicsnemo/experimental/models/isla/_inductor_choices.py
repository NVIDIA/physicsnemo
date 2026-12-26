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

r"""Inductor's split-reduction heuristic of torch 2.14 for ISLA's compiles under torch 2.13.

On a GPU of compute capability 10 and above, torch 2.13's Inductor splits a reduction along its
reduced dimension only above 524,288 elements per output, so a reduction of a few
outputs over 100,000s of elements runs as one program per output and leaves most of the
GPU idle. Torch 2.14 lowers that threshold to 32,768 below one output per SM and to
40,960 above it (pytorch/pytorch#188579). :func:`split_reduction_options` gives the
``torch.compile`` option that gives ISLA's compiles torch 2.14's threshold under torch
2.13, and nothing under torch 2.14 and later, whose default it equals. Delete this
module, and the option in the compiles that pass it, once the minimum torch is 2.14.

A split reduction sums in a different order, so its result differs from the unsplit
one at rounding level; it stays deterministic (two passes, no atomics).

The option is Inductor's ``inductor_choices_class``, an internal hook. Where the
installed torch lacks the hook, the choices subclass cannot be built or made a thread's
first choices (below), Inductor calls the heuristic with arguments off torch 2.13's
signature, or torch 2.14's heuristic fails in the hook, Inductor's own heuristic (as
Inductor calls it) runs instead for the rest of the process, under ISLA's
warn-and-fall-back rule (:mod:`._fallback`, component "split-reduction threshold").

Inductor keeps the first choices object a thread uses for every later compile in
that thread (torch 2.13, ``virtualized._choices_default``), and the threshold applies
only while the compile's own config names this module's factory. So that compile order
does not decide the threshold, nor which kernels a compile writes to Inductor's cache
under the option's key, this module's choices become the first choices of every thread
whose first compile names no other choices class (and of the calling thread, if an
earlier compile gave it Inductor's own). That happens at ISLA's first compile, where
the option is first asked for, not at import. Another thread that compiled before the
option was built keeps the choices it holds. Another compile keeps Inductor's own
heuristic and cache key: the choices give Inductor's own split count wherever the
compile's config does not name their factory, and Inductor's cache key reads that
config. A thread whose first compile names another choices class keeps that class, for
this option's compiles and their cache entries too.
"""

import functools
import inspect

import torch

from . import _fallback

#: The component of :mod:`._fallback` under which the threshold falls back.
_COMPONENT = "split-reduction threshold"


def _fall_back(error: BaseException | str) -> None:
    r"""Inductor's own heuristic from now on, with one warning (:func:`._fallback.disable`)."""
    _fallback.disable(_COMPONENT, error)


def _split_reduction_choices():
    r"""The ``inductor_choices_class`` factory: Inductor's choices with torch 2.14's
    threshold for inner split reductions on compute capability 10 and above (built where the
    options are made, :func:`_split_reduction_options`)."""
    return _choices_class()()


def _divisors(n: int) -> list[int]:
    r"""The divisors of ``n`` (``sympy.divisors``, as Inductor's heuristic takes them;
    physicsnemo does not import sympy)."""
    small = [d for d in range(1, int(n**0.5) + 1) if n % d == 0]
    return sorted({*small, *(n // d for d in small)})


def _reduction_split_args(device, reduction_numel_hint, numel_hint, inner_reduction):
    r"""A signature template only (never called): torch 2.13's
    ``InductorChoices.reduction_split_factor`` arguments, bound in the choices'
    ``reduction_split_factor``."""


def _split_factor_214(
    device, reduction_numel_hint: int, numel_hint: int, own: int
) -> int:
    r"""Torch 2.14's split count of an inner reduction on ``device``, given Inductor's
    own count ``own``: different only on compute capability 10 and above, between 2.14's threshold and
    2.13's (524,288), below 2 x num_sm outputs."""
    from torch._inductor.runtime.hints import DeviceProperties

    props = DeviceProperties.create(device)
    if props.type != "cuda" or props.major is None or props.major < 10:
        return own
    ### Torch 2.14's _inner_reduction_no_split_threshold; above it, the split size of
    ### 2.13's (and 2.14's) inner branch, verbatim.
    num_sm = props.multi_processor_count
    threshold = 32768 if numel_hint < num_sm else 40960
    if not (numel_hint < 2 * num_sm and threshold < reduction_numel_hint <= 524288):
        return own
    warp_size = props.warp_size_or_default
    threads_per_sm = props.max_threads_per_multi_processor or 2048
    min_per_thread, max_per_thread = warp_size, 512
    num_threads = warp_size * 8
    elements = reduction_numel_hint * numel_hint
    if elements <= min_per_thread * num_sm * threads_per_sm:
        split_size = min_per_thread
    elif elements < max_per_thread * num_sm * threads_per_sm:
        target_blocks = num_sm * threads_per_sm // (2 * num_threads)
        blocks_per_output = (target_blocks + numel_hint - 1) // numel_hint
        tmp = (reduction_numel_hint + num_threads * blocks_per_output - 1) // (
            num_threads * blocks_per_output
        )
        closest = min(_divisors(reduction_numel_hint), key=lambda x: abs(x - tmp))
        split_size = max(closest, min_per_thread) if abs(closest - tmp) < 30 else tmp
    else:
        closest = min(
            _divisors(reduction_numel_hint), key=lambda x: abs(x - max_per_thread)
        )
        split_size = closest if abs(closest - max_per_thread) < 50 else max_per_thread
    return (reduction_numel_hint + split_size * num_threads - 1) // (
        split_size * num_threads
    )


@functools.cache
def _choices_class():
    from torch._inductor import config
    from torch._inductor.choices import InductorChoices

    class _SplitReductionChoices(InductorChoices):
        def uuid(self) -> str:
            return "physicsnemo-split-reduction-188579"

        @staticmethod
        def reduction_split_factor(*args, **kwargs):
            ### Inductor's own count, with whatever arguments Inductor passes; torch
            ### 2.14's only where they bind to torch 2.13's signature.
            own = InductorChoices.reduction_split_factor(*args, **kwargs)
            if (
                not _fallback.enabled(_COMPONENT)
                or config.inductor_choices_class is not _split_reduction_choices
            ):
                return own
            try:
                a = (
                    inspect.signature(_reduction_split_args)
                    .bind(*args, **kwargs)
                    .arguments
                )
                if not a["inner_reduction"]:
                    return own
                return _split_factor_214(
                    a["device"], a["reduction_numel_hint"], a["numel_hint"], own
                )
            except Exception as error:  # an internal API that a release changed
                _fall_back(error)
                return own

    return _SplitReductionChoices


def _split_reduction_options(version: tuple[int, int], config) -> dict:
    r"""The options for torch ``version`` with Inductor's ``config`` module: none from
    torch 2.14 on, nor (with the warning) where Inductor has no ``inductor_choices_class``
    or the choices subclass cannot be built or made a thread's first choices."""
    if version >= (2, 14):
        return {}
    if not hasattr(config, "inductor_choices_class"):
        _fall_back("Inductor's config has no inductor_choices_class")
        return {}
    try:
        _choices_class()
        _first_choices_everywhere()
    except Exception as error:  # an internal API that a release changed
        _fall_back(error)
        return {}
    return {"inductor_choices_class": _split_reduction_choices}


def _first_choices_everywhere() -> None:
    r"""Make this module's choices the first choices object of each thread whose first
    Inductor compile names no choices class, and of this thread if it holds Inductor's
    own (module docstring): they are Inductor's own wherever a compile does not name
    them."""
    from torch._inductor import config, virtualized
    from torch._inductor.choices import InductorChoices

    handler, threadlocal = virtualized._choices, virtualized.threadlocal
    inductor_s, key = handler._default, handler._key

    def first_choices():
        ### As Inductor's own default, which keeps the object in the thread's locals.
        if config.inductor_choices_class is not None:
            return inductor_s()
        choices = _split_reduction_choices()
        setattr(threadlocal, key, choices)
        return choices

    handler._default = first_choices
    if type(getattr(threadlocal, key, None)) is InductorChoices:
        setattr(threadlocal, key, _split_reduction_choices())


def _torch_version() -> tuple[int, int]:
    return tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])


@functools.cache
def split_reduction_options() -> dict:
    r"""The ``torch.compile`` options that give a compile torch 2.14's split-reduction
    threshold on compute capability 10 and above (module docstring), built at the first call:
    empty from torch 2.14 on, and where the installed torch has no such option or the
    choices subclass cannot be built."""
    from torch._inductor import config

    return _split_reduction_options(_torch_version(), config)
