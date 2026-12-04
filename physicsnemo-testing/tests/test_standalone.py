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

"""Checks that physicsnemo.testing works with no PhysicsNeMo library installed."""

import importlib
import importlib.util
import os
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

MODULES = [
    "physicsnemo.testing",
    "physicsnemo.testing.pytest_plugin",
    "physicsnemo.testing.pytest_utils",
    "physicsnemo.testing.common",
    "physicsnemo.testing.plugins.distributed_fixtures",
    "physicsnemo.testing.plugins.distributed_print",
]


@pytest.mark.parametrize("name", MODULES)
def test_imports_without_physicsnemo_libraries(name):
    """Every module imports in an environment that has no PhysicsNeMo library."""
    try:
        has_core = importlib.util.find_spec("physicsnemo.core") is not None
    except ImportError:
        has_core = False
    if has_core:
        pytest.skip("needs an environment without physicsnemo core installed")
    importlib.import_module(name)


def test_requires_module_skips_missing_module(pytester, monkeypatch):
    """The plugin loads by name and requires_module skips on a missing module."""
    # The child interpreter must find this package even when it is not installed.
    src = Path(__file__).parents[1] / "src"
    monkeypatch.setenv("PYTHONPATH", str(src), prepend=os.pathsep)
    pytester.makepyfile(
        """
        from physicsnemo.testing.pytest_plugin import requires_module

        @requires_module("a_module_that_does_not_exist")
        def test_skipped():
            raise AssertionError

        @requires_module("pytest")
        def test_runs(device):
            assert device == "cpu" or device.startswith("cuda")
        """
    )
    # A subprocess, so the plugin's process-wide setup does not leak into this run.
    result = pytester.runpytest_subprocess("-p", "physicsnemo.testing.pytest_plugin")
    outcomes = result.parseoutcomes()
    assert outcomes["skipped"] == 1
    assert outcomes["passed"] >= 1
