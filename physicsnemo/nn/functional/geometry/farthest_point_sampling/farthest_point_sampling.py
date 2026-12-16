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

import warnings

import torch
from jaxtyping import Float, Int
from physicsnemo_ops.torch import farthest_point_sampling as _ops_fps

from physicsnemo.core.warnings import LegacyFeatureWarning


def farthest_point_sampling(
    points: Float[torch.Tensor, "... num_points dim"],
    num_samples: int,
    random_start: bool = False,
    implementation: str | None = None,
) -> Int[torch.Tensor, "... num_samples"]:
    """Greedy farthest-point sampling via ``physicsnemo_ops.torch.farthest_point_sampling``.

    Deprecated: use ``physicsnemo_ops.torch.farthest_point_sampling`` directly.

    Parameters
    ----------
    points : torch.Tensor
        Point cloud of shape ``(N, D)`` or ``(B, N, D)`` with ``D >= 1``.
    num_samples : int
        Number of points to select; ``1 <= num_samples <= N``.
    random_start : bool, optional
        Start from a random point per cloud instead of index 0. Default ``False``.
    implementation : str or None, optional
        Deprecated and ignored; backend dispatch is handled by ``physicsnemo_ops``.

    Returns
    -------
    torch.Tensor
        Selected ``int64`` indices of shape ``(num_samples,)`` or ``(B, num_samples)``.
    """
    if not torch.compiler.is_compiling():
        warnings.warn(
            "`physicsnemo.nn.functional.farthest_point_sampling` is deprecated and "
            "will be removed in a future release. Use "
            "`physicsnemo_ops.torch.farthest_point_sampling` instead (note: it "
            "returns int32 indices and takes an explicit `start=` tensor).",
            LegacyFeatureWarning,
            stacklevel=2,
        )
        if implementation is not None:
            warnings.warn(
                "The `implementation` argument to "
                "`physicsnemo.nn.functional.farthest_point_sampling` is deprecated "
                "and ignored; backend dispatch is handled by `physicsnemo_ops`.",
                LegacyFeatureWarning,
                stacklevel=2,
            )

    if points.ndim not in (2, 3):
        raise ValueError(f"points must be rank 2 or 3, got shape {tuple(points.shape)}")
    if isinstance(num_samples, bool) or not isinstance(num_samples, int):
        raise ValueError(
            f"num_samples must be an int, got {type(num_samples).__name__}"
        )
    num_points = points.shape[-2]
    if num_samples < 1 or num_samples > num_points:
        raise ValueError(f"num_samples must be in [1, {num_points}], got {num_samples}")

    start = None
    if random_start:
        batch_shape = points.shape[:-2]
        start = torch.randint(
            0, num_points, batch_shape, dtype=torch.int32, device=points.device
        )

    return _ops_fps(points.to(torch.float32), num_samples, start=start).to(torch.int64)


__all__ = ["farthest_point_sampling"]
