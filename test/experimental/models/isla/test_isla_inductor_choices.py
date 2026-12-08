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

"""Torch 2.14's split-reduction threshold for ISLA's compiles under torch 2.13 on
compute capability 10 and above
(:mod:`physicsnemo.experimental.models.isla._inductor_choices`), on device properties
given to Inductor's heuristic, so no GPU is needed."""

import threading
import types
import warnings

import pytest
import torch

from physicsnemo.experimental.models.isla import _fallback, _inductor_choices
from physicsnemo.experimental.models.isla._fallback import ISLAFallbackWarning

#: The option, built as ISLA's first compile builds it.
SPLIT_REDUCTION_OPTIONS = _inductor_choices.split_reduction_options()

#: The tests of the option itself (torch 2.13: torch 2.14 and later have the threshold).
needs_option = pytest.mark.skipif(
    not SPLIT_REDUCTION_OPTIONS, reason="torch 2.14 and later have the threshold"
)


def _props(major: int):
    from torch._inductor.runtime.hints import DeviceProperties

    return DeviceProperties(
        type="cuda", index=0, multi_processor_count=152, cc=major * 10, major=major,
        max_threads_per_multi_processor=2048, warp_size=32,
    )  # fmt: skip


@pytest.fixture(autouse=True)
def fresh_fallback(monkeypatch):
    """Each test starts with the threshold not fallen back."""
    monkeypatch.setattr(_fallback, "_DISABLED", {})


@pytest.fixture
def split(monkeypatch):
    """``split(major, reduction_numel, numel, inner, active)``: the split count of the
    option's choices and of Inductor's own, on a 152-SM device of that major."""
    from torch._inductor import config
    from torch._inductor.choices import InductorChoices
    from torch._inductor.runtime.hints import DeviceProperties

    factory = SPLIT_REDUCTION_OPTIONS["inductor_choices_class"]
    device = torch.device("cuda", 0)

    def run(major, reduction_numel, numel, inner=True, active=True):
        monkeypatch.setattr(
            DeviceProperties, "create", classmethod(lambda cls, d: _props(major))
        )
        ours = factory()
        with config.patch(inductor_choices_class=factory if active else None):
            got = ours.reduction_split_factor(device, reduction_numel, numel, inner)
        return got, InductorChoices().reduction_split_factor(
            device, reduction_numel, numel, inner
        )

    return run


@needs_option
def test_a_few_outputs_over_many_points_split_on_blackwell(split):
    """128 or 1 outputs over 200,000 or 65,536 elements: one program per output under
    torch 2.13's threshold (524,288), split under torch 2.14's (32,768)."""
    for reduction_numel, numel in [(200000, 128), (200000, 1), (65536, 1)]:
        got, own = split(10, reduction_numel, numel)
        assert own == 1
        assert got > 1


@needs_option
def test_the_heuristic_is_inductor_s_elsewhere(split):
    """Inductor's own split count outside the band torch 2.14 changed: below its
    threshold, above 2.13's, with enough outputs, for outer reductions, before
    compute capability 10, and in a compile whose config does not name the choices."""
    cases = [
        dict(major=10, reduction_numel=20000, numel=128),  # below 32,768
        dict(
            major=10, reduction_numel=40000, numel=200
        ),  # below 40,960 at >= num_sm outputs
        dict(major=10, reduction_numel=1 << 20, numel=128),  # above 524,288
        dict(major=10, reduction_numel=200000, numel=400),  # >= 2 num_sm outputs
        dict(major=10, reduction_numel=200000, numel=128, inner=False),
        dict(major=9, reduction_numel=200000, numel=128),
        dict(major=10, reduction_numel=200000, numel=128, active=False),
    ]
    for case in cases:
        got, own = split(**case)
        assert got == own, case


@pytest.mark.slow  # a fresh process that imports the model
def test_importing_isla_leaves_inductor_s_defaults_alone():
    """Importing ISLA changes no Inductor default: the thread choices' first-use factory
    is replaced only when ISLA's first compile builds the option (torch 2.13), so that
    another model's compiles in a process that imports ISLA are its own. In a fresh
    process."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    probe = (
        "import torch._inductor.virtualized as v\n"
        "import physicsnemo.experimental.models.isla as isla\n"
        "from physicsnemo.experimental.models.isla import _inductor_choices as c\n"
        "before = v._choices._default is v._choices_default\n"
        "options = c.split_reduction_options()\n"
        "print(before, v._choices._default is v._choices_default, bool(options))\n"
    )
    root = str(Path(__file__).resolve().parents[4])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    out = subprocess.run(  # noqa: S603 - a fixed probe of this file's
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    ).stdout.split()
    before, after, built = (w == "True" for w in out)
    assert before
    assert after is not built


def _in_fresh_thread(fn):
    """``fn()`` in a new thread (which holds no choices object yet), re-raising its error."""
    got, errors = [], []

    def run():
        try:
            got.append(fn())
        except BaseException as error:  # re-raised in the test's thread
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    return got[0]


@pytest.mark.slow  # an Inductor compile
@needs_option
def test_a_fresh_thread_s_first_choices_are_the_option_s():
    """A thread whose first compile names no choices class gets this module's choices,
    so its later compiles that name the option get the threshold (on the CPU, where
    Inductor asks for no split count, the choices object the thread holds shows it)."""
    from torch._inductor.virtualized import V

    def first_compile_without_the_option():
        torch.compile(lambda t: t.sum(-1))(torch.randn(8, 1000))
        return type(V.choices)

    assert _in_fresh_thread(first_compile_without_the_option) is (
        _inductor_choices._choices_class()
    )


@needs_option
def test_a_thread_s_first_compile_naming_another_class_keeps_it(monkeypatch):
    """A compile that names another choices class gets that class as the thread's
    first choices, also in the thread that built the option."""
    from torch._inductor import config, virtualized
    from torch._inductor.choices import InductorChoices

    class Mine(InductorChoices):
        def uuid(self) -> str:
            return "mine"

    monkeypatch.setattr(virtualized._choices, "_default", virtualized._choices._default)

    def build_then_name_another_class():
        _inductor_choices._split_reduction_options((2, 13), config)
        with config.patch(inductor_choices_class=Mine):
            return type(virtualized.V.choices)

    assert _in_fresh_thread(build_then_name_another_class) is Mine


@needs_option
def test_a_thread_holding_inductor_s_own_choices_gets_the_option_s_when_it_is_built(
    monkeypatch,
):
    """Where a compile before the option is built gave the building thread Inductor's
    own choices, building it replaces them."""
    from torch._inductor import config, virtualized
    from torch._inductor.choices import InductorChoices

    monkeypatch.setattr(virtualized._choices, "_default", virtualized._choices._default)

    def build_after_a_compile():
        virtualized.V.set_choices_handler(InductorChoices())
        _inductor_choices._split_reduction_options((2, 13), config)
        return type(virtualized.V.choices)

    assert _in_fresh_thread(build_after_a_compile) is _inductor_choices._choices_class()


@needs_option
def test_an_inductor_without_a_thread_default_gives_no_option_and_one_warning(
    monkeypatch,
):
    """Where Inductor's choices handler has no first-use default to wrap (an internal
    API that a release changed), there is no option (the threshold would depend on
    compile order), and one warning."""
    from torch._inductor import config, virtualized

    monkeypatch.setattr(virtualized, "_choices", types.SimpleNamespace())
    with pytest.warns(ISLAFallbackWarning, match="_default") as record:
        assert _inductor_choices._split_reduction_options((2, 13), config) == {}
        assert _inductor_choices._split_reduction_options((2, 13), config) == {}
    assert len(record) == 1


@pytest.mark.slow  # Inductor compiles
@needs_option
@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10),
    reason="needs a GPU of compute capability 10 or above",
)
def test_only_the_compile_that_names_the_option_splits_in_either_order():
    """On the GPU, a sum of 128 rows of 200,000 compiles to two kernels (a split
    reduction) under the option and to one without it, in either order in a fresh
    thread (Inductor keeps a thread's first choices). Under the option, a compile that
    follows one without it in a fresh thread, cold, then one that comes first, warm,
    and one that comes first, cold, agree, kernels and bits."""
    from torch._inductor.utils import fresh_cache, run_and_get_code

    x = torch.randn(128, 200_000, device="cuda")

    def compiled(options):
        fn = torch.compile(lambda t: t.sum(-1), options=options)
        out, (code,) = run_and_get_code(fn, x)
        return code.count("@triton.jit"), out

    def order(first):
        """The kernel counts and the option's output, ``first`` compiled before it."""

        def run():
            got = [compiled(o) for o in [*first, SPLIT_REDUCTION_OPTIONS]]
            return [n for n, _ in got], got[-1][1]

        return _in_fresh_thread(run)

    with fresh_cache():
        b, out_b = order([{}])  # cold for the option, after a compile without it
        a, out_a = order([])  # warm
    with fresh_cache():
        c, out_cold = order([])
    assert (a, b, c) == ([2], [1, 2], [2])
    assert torch.equal(out_a, out_cold) and torch.equal(out_b, out_cold)


def test_from_torch_2_14_there_is_no_option():
    """Torch 2.14 and later split by default: no option, and no warning."""
    from torch._inductor import config

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _inductor_choices._split_reduction_options((2, 14), config) == {}
        assert (
            _inductor_choices._split_reduction_options((3, 0), types.SimpleNamespace())
            == {}
        )


@needs_option
def test_a_torch_without_the_hook_gets_no_option_and_one_warning():
    """A torch 2.13-like release whose Inductor has no ``inductor_choices_class``: no
    option (an unknown option would fail the compile), and one warning."""
    with pytest.warns(ISLAFallbackWarning, match="inductor_choices_class") as record:
        assert (
            _inductor_choices._split_reduction_options((2, 13), types.SimpleNamespace())
            == {}
        )
        assert (
            _inductor_choices._split_reduction_options((2, 13), types.SimpleNamespace())
            == {}
        )
    assert len(record) == 1


@needs_option
def test_a_failing_heuristic_gives_inductor_s_own_count_and_one_warning(
    split, monkeypatch
):
    """Where torch 2.14's heuristic raises in the hook (an internal API that changed),
    the compile gets Inductor's own split count, with one warning, and keeps it for the
    rest of the process."""

    def broken(*args):
        raise AttributeError(
            "'DeviceProperties' object has no attribute 'warp_size_or_default'"
        )

    monkeypatch.setattr(_inductor_choices, "_split_factor_214", broken)
    with pytest.warns(ISLAFallbackWarning, match="warp_size_or_default") as record:
        for _ in range(2):
            got, own = split(10, 200000, 128)
            assert got == own == 1
    assert len(record) == 1
    monkeypatch.undo()
    monkeypatch.setattr(
        _fallback, "_DISABLED", {_inductor_choices._COMPONENT: "fell back before"}
    )
    got, own = split(10, 200000, 128)
    assert got == own


@needs_option
def test_arguments_off_torch_2_13_s_signature_give_inductor_s_own_count(
    split, monkeypatch
):
    """Where Inductor calls the heuristic with arguments that do not bind to torch
    2.13's signature, the hook passes them to Inductor's own heuristic and returns its
    count, with one warning."""
    from torch._inductor.choices import InductorChoices

    def drifted(device, reduction_numel_hint, numel_hint, inner_reduction, hint=None):
        return 7

    monkeypatch.setattr(
        InductorChoices, "reduction_split_factor", staticmethod(drifted)
    )
    factory = SPLIT_REDUCTION_OPTIONS["inductor_choices_class"]
    from torch._inductor import config

    with config.patch(inductor_choices_class=factory):
        with pytest.warns(ISLAFallbackWarning, match="hint") as record:
            got = factory().reduction_split_factor(
                torch.device("cuda", 0), 200000, 128, True, hint=1
            )
    assert got == 7
    assert len(record) == 1


@needs_option
def test_a_choices_class_that_cannot_be_built_gives_no_option_and_one_warning(
    monkeypatch,
):
    """Where the choices subclass cannot be built, there is no option (a factory that
    cannot give choices with a ``uuid`` would fail every compile that names it), and one
    warning."""
    from torch._inductor import config

    def broken():
        raise ImportError("cannot import name 'InductorChoices'")

    monkeypatch.setattr(_inductor_choices, "_choices_class", broken)
    with pytest.warns(ISLAFallbackWarning, match="InductorChoices") as record:
        assert _inductor_choices._split_reduction_options((2, 13), config) == {}
        assert _inductor_choices._split_reduction_options((2, 13), config) == {}
    assert len(record) == 1


@pytest.mark.slow  # Inductor compiles
@needs_option
def test_a_compile_with_the_option_runs_also_after_a_fallback(monkeypatch):
    """A CPU compile that names the option runs (the choices' ``uuid`` keys Inductor's
    cache), and still runs once the threshold has fallen back. (On the CPU Inductor never
    asks for a split count, so the fallback is set here, not reached.)"""
    x = torch.randn(8, 1000)

    def compiled():
        torch._dynamo.reset()
        return torch.compile(lambda t: t.sum(-1), options=SPLIT_REDUCTION_OPTIONS)(x)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ISLAFallbackWarning)
        torch.testing.assert_close(compiled(), x.sum(-1))

    with pytest.warns(ISLAFallbackWarning, match="changed"):
        _inductor_choices._fall_back("changed")
    torch.testing.assert_close(compiled(), x.sum(-1))
