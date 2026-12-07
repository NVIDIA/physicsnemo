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

"""pytest configuration of the ISLA tests.

The tests marked ``slow`` are skipped unless ``ISLA_RUN_SLOW_TESTS=1`` is set or the
run selects them with ``-m slow``. They are every test that compiles with Inductor
(``torch.compile`` of the model, its blocks or its draw, on CPU or CUDA), the full
gradchecks, the longest checks, and the cases of a sweep past one cheap case per code
path (each code path keeps a test that runs by default). The exceptions, whose
properties are checked in the slow tier alone: the facet direction's continuity, tilt
and smoothness checks, its surface sweeps past one surface each, the two checks that
import the model in a fresh process, and the sweeps over the kernels' fallbacks
(``test_isla_fallback.py``). Elsewhere in the repository a
``slow`` test runs unless it is deselected; here it is the other way round, because
the repository's CI runs every test it collects and these take longer than the rest
of the directory together.
Run every ISLA test with::

    ISLA_RUN_SLOW_TESTS=1 pytest test/experimental/models/isla

The CUDA tests carry the ``cuda`` marker besides their skip (``_marks.py``'s
``requires_cuda`` or ``requires_cuda_triton``): the marker alone skips nothing.
``test/conftest.py`` registers both markers for the whole repository; they are
registered here too so that the ISLA directory stays self-contained (run from its own
root, or copied with the model)."""

import os
from pathlib import Path

import pytest
import torch

_HERE = Path(__file__).parent


@pytest.fixture
def no_tf32_matmul():
    """Run the test with full float32 matmuls (no TF32), then restore the setting.

    Uses ``torch.set_float32_matmul_precision`` rather than
    ``monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)``: on
    newer torch, monkeypatch's undo deletes ``allow_tf32`` instead of restoring it,
    which fails at teardown and leaves the precision setting half-changed for the
    tests that follow."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


@pytest.fixture
def tf32_matmul():
    """Run the test with TF32 float32 matmuls allowed, then restore the setting (as
    :func:`no_tf32_matmul`)."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    yield
    torch.set_float32_matmul_precision(previous)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: mark test as slow-running (for optional exclusion)"
    )
    config.addinivalue_line(
        "markers", "cuda: mark test as requiring CUDA (skipped if unavailable)"
    )


@pytest.fixture(autouse=True)
def accelerated_paths(monkeypatch):
    """Every test starts with each of ISLA's accelerated paths on (none fallen back,
    ``_fallback.py``)."""
    from physicsnemo.experimental.models.isla import _fallback

    monkeypatch.setattr(_fallback, "_DISABLED", {})


def pytest_collection_modifyitems(config, items):
    """Make an ISLAFallbackWarning an error in this directory's tests (a kernel that
    cannot be built would otherwise fall back, and a test of it would compare the
    reference with itself; a test that expects one catches it), but not one of a path
    that runs only on the versions it is tested on (the Gluon kernels on a newer
    Triton), whose tests skip there; and skip the ``slow``
    tests unless ``ISLA_RUN_SLOW_TESTS=1`` is set or the run's ``-m`` expression selects
    ``slow``."""
    fallback = pytest.mark.filterwarnings(
        "error::physicsnemo.experimental.models.isla._fallback.ISLAFallbackWarning",
        "default::physicsnemo.experimental.models.isla._fallback._UntestedVersionWarning",
    )
    for item in items:
        if _HERE in Path(item.fspath).parents:
            item.add_marker(fallback)
    if os.environ.get("ISLA_RUN_SLOW_TESTS") == "1" or "slow" in (
        config.getoption("-m") or ""
    ).replace("not slow", ""):
        return
    skip = pytest.mark.skip(
        reason="slow ISLA test: set ISLA_RUN_SLOW_TESTS=1 or pass -m slow to run it"
    )
    for item in items:
        if "slow" in item.keywords and _HERE in Path(item.fspath).parents:
            item.add_marker(skip)
