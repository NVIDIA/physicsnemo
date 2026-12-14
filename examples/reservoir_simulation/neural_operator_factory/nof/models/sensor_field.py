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
"""Bind vector branch inputs and full-field queries to a prepared reservoir grid."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
from jaxtyping import Float
from torch import Tensor, nn

from nof.geometry.field_mapping import logical_frame

from .ordered_sensors import gather_sensor_vector, resolve_sensor_branches
from .vector_operator import (
    build_vector_operator,
    logical_query_lattice,
    predict_sensor_field,
)

if TYPE_CHECKING:
    from nof.data.prepared_dataset import PreparedReservoirDataset
    from nof.data.reservoir_grid import ReservoirGridData
    from nof.geometry.field_mapping import _FieldMap


class SensorField(nn.Module):
    r"""Share a native vector operator across prepared geometry bindings.

    Parameters
    ----------
    arch : Mapping[str, Any]
        Ordered sensor branches and native vector-operator configuration.
    dataset : PreparedReservoirDataset
        Prepared forcing, target-channel order and geometry fingerprints.
    feedback_names : Sequence[str]
        Enabled feedback channels appended after the prepared forcing channels.
    mode : str
        Field mapping mode; determines active-cell or latent-grid sensors.

    Notes
    -----
    This recipe adapter is bound to dataset context. Use the NoF training
    checkpoint to restore configuration and geometry identity, then rebuild
    the binding with :meth:`bind_grid`. Native core weights alone do not
    describe the prepared dataset, sensor order or forecast history.
    """

    consumes_previous_state = True
    previous_state_in_primary = True

    def __init__(
        self,
        arch: Mapping[str, Any],
        dataset: PreparedReservoirDataset,
        feedback_names: Sequence[str],
        mode: str,
    ) -> None:
        super().__init__()
        self.branches = resolve_sensor_branches(
            arch,
            (*dataset.input_channel_names, *feedback_names),
            dataset.output_channel_names,
        )
        self.input_width = (
            dataset.num_channels + len(feedback_names) + dataset.num_output_channels
        )
        self.input_window = arch.get("input_window", 1)
        self.domain = (
            "active_cells" if mode in {"dense", "direct_points"} else "latent_grid"
        )
        if any(branch.locations.domain != self.domain for branch in self.branches):
            raise ValueError(f"{mode} requires sensor domain {self.domain}")
        channels = {channel for branch in self.branches for channel in branch.channels}
        if any(f"forcing:{name}" not in channels for name in feedback_names):
            raise ValueError(
                "Enabled well feedback channels must be included among the sensor inputs"
            )
        self.sensor_contract = {
            "version": 1,
            "input_window": self.input_window,
            "ordering": "sensor_history_channel",
            "queries": "normalized_logical_ijk_v1",
            "geometry_fingerprints": list(dataset.manifest.geometry_fingerprints),
            "branches": [
                {
                    **b.locations.contract(),
                    "channels": list(b.channels),
                    "width": b.width,
                }
                for b in self.branches
            ],
        }
        self.model = build_vector_operator(arch, [b.width for b in self.branches])

    def bind_grid(
        self,
        grid: ReservoirGridData,
        mapping: _FieldMap | None,
        mode: str,
        logical_shape: Sequence[int] | None,
    ) -> BoundSensorField:
        r"""Prepare exact gathers and queries for one realization.

        Parameters
        ----------
        grid : ReservoirGridData
            Prepared native geometry and active-cell order.
        mapping : _FieldMap or None
            Fixed-grid encoder/decoder, or ``None`` for native values.
        mode : str
            Mapping mode used to construct the prepared dataset.
        logical_shape : Sequence[int] or None
            Common training envelope for variable logical grids.

        Returns
        -------
        BoundSensorField
            Adapter sharing this instance's native model parameters.
        """
        return BoundSensorField(self, grid, mapping, mode, logical_shape)


class BoundSensorField(nn.Module):
    r"""Forecast one report using a prepared geometry and ordered sensor history.

    Parameters
    ----------
    core : SensorField
        Dataset-bound adapter containing the shared native vector operator.
    grid : ReservoirGridData
        Native grid geometry and active-point row order.
    mapping : _FieldMap or None
        Optional encoder/decoder between native points and a fixed grid.
    mode : str
        Dense, direct-point or fixed-grid mapping mode.
    logical_shape : Sequence[int] or None
        Common logical coordinate envelope for variable grids.

    Notes
    -----
    Query points and sensor selectors are nonpersistent buffers rebuilt from
    the prepared geometry. This adapter uses the NoF checkpoint contract;
    it does not provide a self-contained native ``.mdlus`` recipe export.
    """

    consumes_previous_state = True
    previous_state_in_primary = True

    def __init__(
        self,
        core: SensorField,
        grid: ReservoirGridData,
        mapping: _FieldMap | None,
        mode: str,
        logical_shape: Sequence[int] | None,
    ) -> None:
        super().__init__()
        self.core = core
        self.input_window = core.input_window
        self.sensor_contract = core.sensor_contract
        self.mapping = mapping
        device = next(core.parameters()).device
        shape = grid.grid_shape if mapping is None else mapping.shape
        rows = grid.logical_indices if mode == "direct_points" else None
        support = grid.active_mask if mapping is None else mapping.support
        self.query_logical_shape = tuple(logical_shape or grid.grid_shape)
        self.input_shape = grid.grid_shape if mode == "dense" else (grid.num_active,)
        self.query_shape = self.input_shape if mapping is None else shape
        if rows is not None:
            # Logical coordinates use the common training envelope for variable grids.
            coords, _, _ = logical_frame(rows, shape, None, logical_shape)
        else:
            coords = logical_query_lattice(shape)
            if mode in {"fixed_geometric", "fixed_hydraulic"}:
                _, bounds, _ = logical_frame(
                    grid.logical_indices, grid.grid_shape, shape, logical_shape
                )
                lo, hi = coords.new_tensor(bounds).T
                coords = lo + coords * (hi - lo)
        self.register_buffer("query_points", coords.to(device), persistent=False)
        self.selectors = nn.ModuleList()
        for branch in core.branches:
            indices = branch.locations.bind(shape, support, rows)
            selector = nn.Module()
            selector.register_buffer("indices", indices.to(device), persistent=False)
            selector.register_buffer(
                "channels",
                torch.tensor(branch.indices, device=device),
                persistent=False,
            )
            self.selectors.append(selector)

    def forward(
        self,
        history: Float[Tensor, "batch *spatial history channels"],
        *,
        target_times: Float[Tensor, "..."],
        query_points: Float[Tensor, "queries 3"]
        | Float[Tensor, "batch queries 3"]
        | None = None,
    ) -> (
        Float[Tensor, "batch *spatial 1 fields"]
        | tuple[
            Float[Tensor, "batch *spatial 1 fields"],
            Float[Tensor, "batch queries 1 fields"],
        ]
    ):
        r"""Forecast the original field and optionally read additional trunk locations.

        Parameters
        ----------
        history : torch.Tensor
            ``(B, I, J, K, L, C)`` dense values or ``(B, N, L, C)`` native
            active points. Reports run oldest to newest; channels contain
            prepared forcing, enabled feedback, then previous-state fields.
        target_times : torch.Tensor
            One scheduled report time per realization, shaped ``(B,)`` or
            ``(B, 1)``, in the prepared dataset's time normalization.
        query_points : torch.Tensor or None, optional
            Floating normalized logical IJK coordinates, shared ``(Q, 3)`` or
            per-case ``(B, Q, 3)``, with ``Q > 0``. Coordinates must be finite
            and in ``[0, 1]`` within the bound training envelope; singleton
            axes have coordinate zero. Fractional and inactive locations can
            be predicted without a simulator reference. ``None`` requests
            only the original full field.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            ``(B, I, J, K, 1, F)`` dense or ``(B, N, 1, F)`` active-point
            predictions in prepared target-channel order. With ``query_points``,
            return ``(field, readouts)`` where readouts have shape
            ``(B, Q, 1, F)`` in supplied query order. The original full-field
            call is unchanged and supplies forecast feedback and well inputs.

        Raises
        ------
        ValueError
            If eager inputs differ from the history, clock or query contract.
        """
        if not torch.compiler.is_compiling():
            expected = (*self.input_shape, self.input_window, self.core.input_width)
            if (
                not isinstance(history, Tensor)
                or history.ndim != len(expected) + 1
                or history.shape[0] == 0
                or history.shape[1:] != expected
            ):
                actual = (
                    tuple(history.shape)
                    if isinstance(history, Tensor)
                    else type(history).__name__
                )
                raise ValueError(
                    f"history: Expected tensor of shape (B, {', '.join(map(str, expected))}) "
                    f"with B > 0 but got {actual}."
                )
            batch = history.shape[0]
            if not isinstance(target_times, Tensor) or target_times.shape not in (
                (batch,),
                (batch, 1),
            ):
                actual = (
                    tuple(target_times.shape)
                    if isinstance(target_times, Tensor)
                    else type(target_times).__name__
                )
                raise ValueError(
                    f"target_times: Expected one scheduled target time per realization "
                    f"with shape ({batch},) or ({batch}, 1) but got {actual}."
                )
            if query_points is not None:
                if (
                    not isinstance(query_points, Tensor)
                    or not query_points.is_floating_point()
                    or not (
                        (query_points.ndim == 2 and query_points.shape[-1] == 3)
                        or (
                            query_points.ndim == 3
                            and query_points.shape[0] == batch
                            and query_points.shape[-1] == 3
                        )
                    )
                    or query_points.shape[-2] == 0
                ):
                    actual = (
                        f"{tuple(query_points.shape)} with dtype {query_points.dtype}"
                        if isinstance(query_points, Tensor)
                        else type(query_points).__name__
                    )
                    raise ValueError(
                        f"query_points: Expected floating tensor of shape (Q, 3) or "
                        f"({batch}, Q, 3) with Q > 0 but got {actual}."
                    )
                if not torch.isfinite(query_points).all():
                    raise ValueError(
                        "query_points: Expected finite normalized logical coordinates "
                        "but got nonfinite coordinates."
                    )
                upper = query_points.new_tensor(
                    [int(n > 1) for n in self.query_logical_shape]
                )
                if (query_points < 0).any() or (query_points > upper).any():
                    raise ValueError(
                        "query_points: Expected normalized logical coordinates in [0, 1] "
                        "with zero on singleton axes but got out-of-envelope coordinates."
                    )
        values = history if self.mapping is None else self.mapping.encode(history)
        vectors = [
            gather_sensor_vector(values, s.indices, s.channels) for s in self.selectors
        ]
        output = predict_sensor_field(
            self.core.model,
            vectors[0],
            vectors[1] if len(vectors) == 2 else None,
            self.query_points,
            target_times,
        )
        output = output.reshape(
            history.shape[0], *self.query_shape, 1, output.shape[-1]
        )
        field = output if self.mapping is None else self.mapping.decode(output)
        if query_points is None:
            return field
        # A separate native call keeps the full-field query batch identical. The
        # sensor vectors and their optional fixed encoding are shared by both.
        readout = predict_sensor_field(
            self.core.model,
            vectors[0],
            vectors[1] if len(vectors) == 2 else None,
            query_points,
            target_times,
        )
        return field, readout
