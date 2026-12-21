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

import torch
from jaxtyping import Float
from torch import Tensor

from physicsnemo.experimental.models.xdeeponet import DeepONet, SpatialBranch

from .custom_unet import RecipeUNetLayer


class RecipeSpatialBranch(SpatialBranch):
    r"""Replace each U-Net stage of a spatial branch with the reservoir U-Net.

    Parameters
    ----------
    width : int
        Number of latent channels shared by the branch stages.
    kernel_size : int
        Odd spatial kernel extent for the recipe U-Net convolutions.
    unet_dropout : float, optional, default=0.0
        Dropout probability inside each recipe U-Net.
    **kwargs : object
        Additional constructor options for :class:`~physicsnemo.experimental.models.xdeeponet.SpatialBranch`.

    Forward
    -------
    x : torch.Tensor
        Channel-last inputs of shape :math:`(B, S_1, \ldots, S_d, C)`.

    Outputs
    -------
    torch.Tensor
        Latent features of shape :math:`(B, S_1, \ldots, S_d, W)`, with :math:`W` equal to ``width``.
    """

    def __init__(
        self, *, width: int, kernel_size: int, unet_dropout: float = 0.0, **kwargs
    ):
        # Forward native options so selecting this U-Net changes only its layers.
        super().__init__(width=width, kernel_size=kernel_size, **kwargs)
        for index in range(self.num_unet_layers):
            self.unet_modules[index] = RecipeUNetLayer(
                self.dimension, width, kernel_size, unet_dropout
            )

    def automatic_padding_requirements(self) -> dict:
        r"""Reuse grid constraints for Fourier and convolution layers.

        Each recipe U-Net pads and crops its own input. Its pooling strides
        therefore impose no divisibility requirement on the shared outer grid.

        Returns
        -------
        dict
            Shared outer-grid alignment, minimum extents and per-layer constraints
            in the format returned by :meth:`SpatialBranch.automatic_padding_requirements`.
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
    r"""Forecast reservoir fields from packed spatial inputs.

    The constructor and its options are inherited from
    :class:`~physicsnemo.experimental.models.xdeeponet.DeepONet`. The recipe
    builds a packed operator with the following branches and trunk.

    Parameters
    ----------
    branch1 : SpatialBranch
        Encodes the known spatial input features.
    trunk : torch.nn.Module, optional, default=None
        Encodes the query coordinates. The recipe configures a trunk for field forecasts.
    branch2 : SpatialBranch, optional, default=None
        Encodes a secondary spatial input when the configuration supplies one.

    Forward
    -------
    x : torch.Tensor
        Primary features of shape :math:`(B, S_1, \ldots, S_d, T, C_1)`.
        For a configured multi-report input, the spatial lift consumes all
        reports in chronological order. The default uses the first slice.
        Grid MIONet requires exactly the configured history length.
    target_times : torch.Tensor, optional, default=None
        Shared query times of shape :math:`(Q,)` or :math:`(Q, 1)`.
        Use either ``target_times`` or ``query_coordinates`` for a call.
        Grid MIONet and multi-report histories require explicit target times.
        Supply up to the configured output length for a final partial block.
    x_branch2 : torch.Tensor, optional, default=None
        Required when a second branch is configured. A history of shape
        :math:`(B, S_1, \ldots, S_d, H, C_2)` is flattened in time/channel order.
        A prepacked tensor of shape :math:`(B, S_1, \ldots, S_d, H C_2)`
        is forwarded directly to the core. Both forms share the primary batch
        and spatial axes, and a supplied history requires :math:`H > 0`.
        Grid MIONet and multi-report inputs require the same history length
        in both branches, or its prepacked equivalent.
    query_coordinates : torch.Tensor, optional, default=None
        Space-time queries of shape :math:`(B, S_1, \ldots, S_d, Q, d+1)`
        for an aligned-grid trunk. This layout requires explicit coordinates.
        Aligned temporal projection requires one reference time per cell.

    Outputs
    -------
    torch.Tensor
        An MLP or convolutional decoder returns fields of shape
        :math:`(B, S_1, \ldots, S_d, Q, C_o)` over the query steps.
        A temporal-projection decoder uses the configured forecast-window
        length :math:`K` in place of :math:`Q`.
    """

    def set_output_window(self, K: int) -> None:
        r"""Set the number of reports per call before creating the optimizer.

        Parameters
        ----------
        K : int
            Positive forecast length. Temporal projection replaces its learned
            head, while query decoders keep their parameters.

        Returns
        -------
        None
            Updates the forecast window in place.
        """
        if type(K) is not int or K < 1:
            raise ValueError("K must be a positive integer")
        super().set_output_window(K)
        self.output_window = K

    def forward(
        self,
        x: Float[Tensor, "batch *grid history channels"],
        *,
        target_times: (
            Float[Tensor, "steps"]  # noqa: F821 - jaxtyping axis
            | Float[Tensor, "steps 1"]
            | None
        ) = None,
        x_branch2: Float[Tensor, "batch *spatial_or_history channels2"] | None = None,
        query_coordinates: Float[Tensor, "batch *grid queries coords"] | None = None,
    ) -> Float[Tensor, "batch *grid steps outputs"]:
        r"""Forecast fields using the packed inputs and query layouts in :class:`FieldOperator`."""
        history = getattr(self, "input_window", 1)
        if getattr(self, "requires_target_times", False):
            horizon = self.output_window
            valid_times = (
                target_times is not None
                and target_times.ndim in (1, 2)
                and 1 <= target_times.shape[0] <= horizon
                and (target_times.ndim == 1 or target_times.shape[1] == 1)
            )
            valid_first = x.ndim == self.dimension + 3 and x.shape[-2] == history
            valid_second = x_branch2 is None or (
                x_branch2.ndim in (self.dimension + 2, self.dimension + 3)
                and x_branch2.shape[: self.dimension + 1]
                == x.shape[: self.dimension + 1]
                and (
                    x_branch2.ndim == self.dimension + 2
                    or x_branch2.shape[-2] == history
                )
            )
            if torch.compiler.is_compiling():
                torch._assert(valid_times, "Invalid scheduled target times.")
                torch._assert(valid_first, "Invalid primary input window.")
                torch._assert(valid_second, "Invalid secondary input window or grid.")
            elif not valid_times:
                actual = (
                    "None"
                    if target_times is None
                    else f"tensor of shape {tuple(target_times.shape)}"
                )
                raise ValueError(
                    "target_times: Expected tensor of shape (Q,) or (Q, 1) "
                    f"but got {actual}. "
                    f"Supply 1 to {horizon} scheduled target times"
                )
            elif not valid_first:
                raise ValueError(
                    f"x: Expected tensor of shape (B, *grid[{self.dimension}], {history}, C1) "
                    f"but got tensor of shape {tuple(x.shape)}. "
                    f"Branch 1 requires {history} input report(s) on its grid"
                )
            elif not valid_second:
                sizes = ", ".join(str(axis) for axis in x.shape[: self.dimension + 1])
                raise ValueError(
                    f"x_branch2: Expected tensor of shape ({sizes}, C2) "
                    f"or ({sizes}, {history}, C2) but got tensor of shape {tuple(x_branch2.shape)}. "
                    f"Branch 2 requires {history} input report(s) on the same grid"
                )
        if history > 1:
            # Native packed xDeepONet selects the first time slice of its primary
            # branch. Present the complete chronological history in that slice.
            x = x.flatten(-2).unsqueeze(-2)
        if self.has_branch2 != (x_branch2 is not None):
            raise ValueError(
                "Supply x_branch2 exactly when a secondary branch is configured."
            )
        if x_branch2 is not None and x_branch2.ndim in (
            self.dimension + 2,
            self.dimension + 3,
        ):
            grid = x.shape[: self.dimension + 1]
            same_grid = x_branch2.shape[: self.dimension + 1] == grid
            packed_history = x_branch2.ndim == self.dimension + 3
            valid_history = not packed_history or x_branch2.shape[-2] > 0
            if torch.compiler.is_compiling():
                # Broadcasting would otherwise accept a singleton secondary batch.
                torch._assert(
                    same_grid, "Secondary history must match the primary grid."
                )
                torch._assert(valid_history, "Secondary history must be nonempty.")
            elif not same_grid or not valid_history:
                sizes = ", ".join(str(axis) for axis in grid)
                axes = "H, C" if packed_history else "C"
                raise ValueError(
                    f"x_branch2: Expected tensor of shape ({sizes}, {axes}) "
                    f"but got tensor of shape {tuple(x_branch2.shape)}. "
                    "A supplied history must contain at least one timestep."
                )
            if packed_history:
                # The spatial lift consumes channels in time-major order.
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
    r"""Share the minimum outer padding across the configured field branches.

    Parameters
    ----------
    padding : str
        Use ``"auto"`` to derive the outer grid from the participating branches.
    **kwargs : object
        Constructor arguments of :class:`~physicsnemo.experimental.models.xdeeponet.DeepONet`.
        Forwarding these options keeps the same model configuration for native
        and recipe-specific branches when the outer padding policy changes.

    Forward
    -------
    See :class:`FieldOperator` for the packed features, optional history and queries.

    Outputs
    -------
    torch.Tensor
        Channel-last forecasts on the unpadded input grid, as in :class:`FieldOperator`.
    """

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
