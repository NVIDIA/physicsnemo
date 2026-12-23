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

import torch

from physicsnemo.core.version_check import check_version_spec

# Prevent importing this module if the minimum version of pytorch is not met.
ST_AVAILABLE = check_version_spec("torch", "2.6.0a0", hard_fail=False)

if ST_AVAILABLE:
    from physicsnemo.domain_parallel.shard_tensor import ShardTensor

    def register_shard_wrappers():
        """Import and register all shard-aware operation wrappers with ShardTensor.

        Each imported module registers its wrapper via
        :meth:`ShardTensor.register_op` at import time.
        """
        from .attention_patches import sdpa_wrapper
        from .conv_patches import generic_conv_nd_wrapper
        from .index_ops import (
            getitem_wrapper,
            index_select_wrapper,
            sharded_select_backward_helper,
            sharded_select_helper,
        )
        from .knn import knn_sharded_wrapper
        from .linear_patches import linear_wrapper
        from .mesh_ops import sharded_signed_distance_field_wrapper
        from .natten_patches import na1d_wrapper, na2d_wrapper, na3d_wrapper
        from .normalization_patches import group_norm_wrapper
        from .padding import generic_pad_nd_wrapper
        from .point_cloud_ops import radius_search_wrapper
        from .pooling_patches import generic_avg_pool_nd_wrapper
        from .scatter_ops import scatter_add_wrapper
        from .unary_ops import expand_wrapper, unsqueeze_wrapper
        from .unpooling_patches import generic_interpolate_wrapper
        from .view_ops import flatten_wrapper, reshape_wrapper, view_wrapper
