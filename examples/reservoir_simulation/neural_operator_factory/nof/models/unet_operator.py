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

"""Spatial operator and U-Net integration for the Neural Operator Factory."""

from __future__ import annotations

import math
from types import SimpleNamespace

from torch import Tensor

from physicsnemo.experimental.models.xdeeponet import DeepONet, SpatialBranch

from .custom_unet import RecipeUNetLayer


class RecipeSpatialBranch(SpatialBranch):
    """Use the recipe U-Net for each U-Net layer of a spatial branch."""

    def __init__(
        self, *, width: int, kernel_size: int, unet_dropout: float = 0.0, **kwargs
    ):
        super().__init__(width=width, kernel_size=kernel_size, **kwargs)
        for index in range(self.num_unet_layers):
            self.unet_modules[index] = RecipeUNetLayer(
                self.dimension, width, kernel_size, unet_dropout
            )

    def automatic_padding_requirements(self) -> dict:
        """Reuse grid constraints for Fourier and convolution layers.

        Each recipe U-Net pads and crops its own input. Its pooling strides
        therefore impose no divisibility requirement on the shared outer grid.
        """
        grid = SimpleNamespace(
            dimension=self.dimension,
            internal_resolution=self.internal_resolution,
            spectral_convs=self.spectral_convs,
            conv_modules=self.conv_modules,
            unet_modules=(),
        )
        return SpatialBranch.automatic_padding_requirements(grid)


class FieldOperator(DeepONet):
    """Packed xDeepONet operator accepting a channel-last secondary history."""

    def forward(
        self,
        x: Tensor,
        *,
        target_times: Tensor | None = None,
        x_branch2: Tensor | None = None,
        query_coordinates: Tensor | None = None,
    ) -> Tensor:
        """Forecast fields on the input grid at the requested query times."""
        if getattr(self, "requires_target_times", False):
            if target_times is None or target_times.shape not in ((1,), (1, 1)):
                raise ValueError(
                    "MIONet requires one explicit scheduled target time per call"
                )
            if x.ndim != self.dimension + 3 or x.shape[-2] != 1:
                raise ValueError(
                    "MIONet branch1 requires exactly one input report on its grid"
                )
            if x_branch2 is not None and (
                x_branch2.ndim not in (self.dimension + 2, self.dimension + 3)
                or x_branch2.shape[: self.dimension + 1]
                != x.shape[: self.dimension + 1]
                or (x_branch2.ndim == x.ndim and x_branch2.shape[-2] != 1)
            ):
                raise ValueError(
                    "MIONet branch2 requires one input report on the same grid"
                )
        if self.has_branch2 != (x_branch2 is not None):
            raise ValueError(
                "Supply x_branch2 exactly when a secondary branch is configured."
            )
        if x_branch2 is not None and x_branch2.ndim == self.dimension + 3:
            if x_branch2.shape[: self.dimension + 1] != x.shape[: self.dimension + 1]:
                raise ValueError(
                    "The secondary history must match the primary batch and grid."
                )
            if x_branch2.shape[-2] == 0:
                raise ValueError(
                    "The secondary history must contain at least one timestep."
                )
            # Make every history step visible to the spatial lift. Flattening
            # here gives dense and mapped inputs the same time/channel order.
            x_branch2 = x_branch2.flatten(-2)
        query_options = (
            {}
            if query_coordinates is None
            else {"query_coordinates": query_coordinates}
        )
        return super().forward(
            x,
            x_branch2=x_branch2,
            target_times=target_times,
            **query_options,
        )


class RecipeUNetOperator(FieldOperator):
    """Share minimum outer padding across native and recipe U-Net branches."""

    def __init__(self, *, padding: str, **kwargs):
        if padding != "auto":
            raise ValueError("RecipeUNetOperator requires automatic grid padding")
        super().__init__(padding=0, **kwargs)
        if not self.auto_pad:
            raise ValueError("Automatic padding requires a packed spatial grid.")
        requirements = [
            {"name": name, **branch.automatic_padding_requirements()}
            for name in ("branch1", "branch2")
            if (branch := kwargs.get(name)) is not None
        ]
        self._automatic_padding_contract = {
            "version": 1,
            "policy": "minimum_grid_v1",
            "branches": requirements,
            "alignment": [
                math.lcm(*values)
                for values in zip(*(r["alignment"] for r in requirements))
            ],
            "minimum_shape": [
                max(values)
                for values in zip(*(r["minimum_shape"] for r in requirements))
            ],
        }
        self.padding = "auto"
