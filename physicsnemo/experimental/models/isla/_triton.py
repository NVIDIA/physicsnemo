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

r"""Triton, the optional dependency of ISLA's CUDA kernels, loaded in one place.

Triton ships with the CUDA wheels of torch and is absent on CPU-only installs. ISLA
therefore treats it as a locally optional import (``CODING_STANDARDS/EXTERNAL_IMPORTS.md``,
*Locally Optional Imports*): every Triton kernel has a torch reference path, which the
model runs when ``HAS_TRITON`` is False. ``HAS_TRITON`` is a soft version check for at
least :data:`TRITON_MIN_VERSION` (:func:`triton_available`, through
:func:`~physicsnemo.core.version_check.check_version_spec`). When it holds, this module
imports ``triton``, ``triton.language`` (``tl``) and its ``libdevice``. The modules
with ``@triton.jit`` kernels take them from here, and define their kernels only then.
A Triton whose modules or names ISLA cannot import counts as none, with one
:class:`~physicsnemo.experimental.models.isla.ISLAFallbackWarning`; a kernel
that a Triton cannot build falls back on its own (:mod:`._fallback`).
"""

import functools
import importlib
import importlib.util
import os

import torch
from packaging.version import parse

from physicsnemo.core import version_check
from physicsnemo.experimental.models.isla import _fallback

#: The oldest Triton ISLA's kernels are tested on.
TRITON_MIN_VERSION = "3.7.1"


def triton_available(min_version: str = TRITON_MIN_VERSION) -> bool:
    r"""Whether a Triton of at least ``min_version`` is installed: by the version of the
    distribution named ``triton`` or, when no distribution of that name is installed
    but the module is (another distribution provides it, such as ``pytorch-triton``),
    by the module's own ``__version__``."""
    if version_check.check_version_spec("triton", min_version, hard_fail=False):
        return True
    if version_check.get_installed_version("triton") is not None:
        return False  # the distribution is older than min_version
    if importlib.util.find_spec("triton") is None:
        return False
    return parse(importlib.import_module("triton").__version__) >= parse(min_version)


#: The compute capabilities on which cuBLAS emulates float32 products by bfloat16 ones
#: (its BF16x9 emulation, from CUDA 12.9 on), as its documentation's *Floating Point
#: Emulation* lists them.
CUBLAS_FLOAT32_EMULATION_CAPABILITIES = ((10, 0), (10, 3))


@functools.cache
def float32_dot_precision(device: torch.device) -> str:
    r"""The input precision of ISLA's float32 Triton dots on ``device``: ``"bf16x6"``
    (each operand split into three bfloat16 terms, six of their nine products on the
    tensor cores: float32 accuracy, not IEEE float32's bits) where cuBLAS emulates its
    own float32 products, else ``"ieee"``: in a process that opts into cuBLAS's float32
    emulation with ``CUBLAS_EMULATE_SINGLE_PRECISION=1``, on a CUDA device of
    :data:`CUBLAS_FLOAT32_EMULATION_CAPABILITIES` with CUDA 12.9 or later. The same
    switch as cuBLAS's (PyTorch 2.13 has no setting of its own for it), read once per
    process and device as cuBLAS reads it; any other value, or none, keeps IEEE float32."""
    if os.environ.get("CUBLAS_EMULATE_SINGLE_PRECISION") != "1" or device.type != "cuda":
        return "ieee"
    if torch.version.hip is not None or torch.version.cuda is None or parse(torch.version.cuda) < parse("12.9"):
        return "ieee"
    return "bf16x6" if torch.cuda.get_device_capability(device) in CUBLAS_FLOAT32_EMULATION_CAPABILITIES else "ieee"


triton = tl = libdevice = None
HAS_TRITON = triton_available()
if HAS_TRITON:
    try:
        triton = importlib.import_module("triton")
        tl = importlib.import_module("triton.language")
        libdevice = importlib.import_module("triton.language.extra.libdevice")
    except (ImportError, AttributeError) as error:
        ### A Triton that moved one of these is a Triton the kernels were not written
        ### for: every kernel takes its torch reference, with one warning.
        HAS_TRITON, triton, tl, libdevice = False, None, None, None
        _fallback.disable("Triton import", error)
