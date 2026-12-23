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

r"""Domain parallel utilities for distributed tensor operations.

This module provides the ``ShardTensor`` class and related utilities for
domain-parallel computation across multiple devices. Unlike PyTorch's native
``DTensor``, ``ShardTensor`` supports uneven sharding where different ranks
can have different local tensor sizes.

Key components:

- ``ShardTensor``: A distributed tensor class supporting uneven sharding
- ``ShardTensorSpec``: Specification class tracking sharding metadata
- ``scatter_tensor``: Utility to distribute tensors from a source rank

Note
----
This module requires PyTorch >= 2.6.0. Earlier versions are not supported.
On those, or on a release that lacks a private PyTorch API that
``ShardTensor`` uses, ``ST_AVAILABLE`` is ``False`` and these names are
``None``.
"""

# Minimum PyTorch version requirement for ShardTensor:
# - 2.6.0+ is supported
# - 2.5.x and earlier are not supported

import warnings

import torch

from physicsnemo.core.version_check import check_version_spec

ST_AVAILABLE = check_version_spec("torch", "2.6.0a0", hard_fail=False)


if ST_AVAILABLE:

    def register_custom_ops():
        """Register all custom ShardTensor ops and shard-aware wrappers.

        Imports are deferred to this function to avoid an import cycle between
        ``shard_tensor`` and the individual op modules.
        """
        # These imports will register the custom ops with the ShardTensor class.
        # It's done here to avoid an import cycle.
        from .custom_ops import (  # noqa: F401
            _tensor_ops,
            mean_wrapper,
            sum_wrapper,
            unbind_wrapper,
        )
        from .shard_utils import register_shard_wrappers

        register_shard_wrappers()

    try:
        # If minimum versions are met, we can import the shard tensor and spec.
        from ._shard_tensor_spec import ShardTensorSpec, validate_aligned_sharding
        from .shard_tensor import (
            ShardTensor,
            TensorPromotionMode,
            scatter_tensor,
        )
        from .sync import sync_module_over_mesh

        # Register on every device: without the handlers, ops on uneven shards
        # fall back to DTensor and assume an even split.
        register_custom_ops()
    except ImportError as e:
        # ShardTensor builds on private PyTorch APIs. If a torch release moves
        # one, domain parallelism is off, and modules that import this package
        # but never shard still import.
        if (e.name or "").split(".")[0] != "torch":
            raise
        warnings.warn(
            f"physicsnemo.domain_parallel is unavailable: PyTorch "
            f"{torch.__version__} lacks a private API that ShardTensor needs ({e})"
        )
        ST_AVAILABLE = False

if not ST_AVAILABLE:
    ShardTensor = None
    ShardTensorSpec = None
    scatter_tensor = None
    TensorPromotionMode = None
    sync_module_over_mesh = None
    validate_aligned_sharding = None
