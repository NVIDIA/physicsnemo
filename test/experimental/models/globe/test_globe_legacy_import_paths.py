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

"""The deprecated ``physicsnemo.experimental.models.globe`` import paths.

GLOBE moved to ``physicsnemo.models.globe``; the experimental package re-exports
it with a ``LegacyFeatureWarning``.
"""

import importlib
import re
import sys

import pytest

from physicsnemo.core.warnings import LegacyFeatureWarning
from physicsnemo.models.globe import GLOBE


def test_globe_legacy_checkpoint_class_path() -> None:
    """The class paths stored by pre-move checkpoints resolve to GLOBE."""
    from physicsnemo.experimental.models.globe import GLOBE as LegacyPackageGLOBE
    from physicsnemo.experimental.models.globe.field_kernel import (
        BarnesHutKernel as LegacyBarnesHutKernel,
    )
    from physicsnemo.experimental.models.globe.model import (
        GLOBE as LegacyModuleGLOBE,
    )
    from physicsnemo.models.globe.field_kernel import BarnesHutKernel

    assert LegacyPackageGLOBE is GLOBE
    assert LegacyModuleGLOBE is GLOBE
    assert LegacyBarnesHutKernel is BarnesHutKernel


def test_globe_legacy_import_paths() -> None:
    """The pre-move package warns and re-exports the promoted objects."""
    from physicsnemo.models.globe import field_kernel

    ### Drop the cached legacy modules so the shim warning fires again.
    for module_name in list(sys.modules):
        if module_name.startswith("physicsnemo.experimental.models.globe"):
            del sys.modules[module_name]

    with pytest.warns(
        LegacyFeatureWarning, match=re.escape("physicsnemo.models.globe")
    ):
        legacy_pkg = importlib.import_module("physicsnemo.experimental.models.globe")

    assert legacy_pkg.GLOBE is GLOBE
    for name in ["Kernel", "BarnesHutKernel", "MultiscaleKernel"]:
        assert getattr(legacy_pkg, name) is getattr(field_kernel, name), name
