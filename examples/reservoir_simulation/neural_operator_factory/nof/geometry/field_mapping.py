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

"""Fixed, differentiable transfers between ordered active cells and a latent grid."""

from __future__ import annotations

import itertools
import math
from collections import OrderedDict
from collections.abc import Sequence
from operator import index

import torch
from torch import Tensor, nn

from nof.data.reservoir_grid import ReservoirGridData


def _shape(sizes: Sequence[int], minimum: int) -> tuple[int, int, int]:
    if len(sizes) != 3 or any(isinstance(n, bool) for n in sizes):
        raise ValueError("the grid needs three integer extents")
    try:
        shape = tuple(index(n) for n in sizes)
    except TypeError as exc:
        raise ValueError("the grid needs three integer extents") from exc
    if min(shape) < minimum:
        raise ValueError(f"grid extents must be at least {minimum}")
    return shape


class _FieldMap(nn.Module):
    """Check prepared geometry once when loading projection buffers."""

    _version = 2

    def __init__(self, shape: tuple[int, int, int], device: torch.device):
        super().__init__()
        self.shape = shape
        self.register_buffer("grid_shape", torch.tensor(shape, device=device))
        self.register_load_state_dict_pre_hook(self._check_geometry)

    @staticmethod
    def _check_geometry(module, state, prefix, metadata, *args):
        # Earlier maps saved their projection buffers with the shape in config.
        shape_key = prefix + "grid_shape"
        if shape_key not in state and metadata.get("version", 1) < 2:
            state[shape_key] = module.grid_shape
        for name, expected in module.named_buffers(recurse=False):
            saved = state.get(prefix + name)
            if saved is None:
                continue  # Strict loading reports missing projection buffers.
            if torch.is_tensor(saved) and saved.shape == expected.shape:
                saved = saved.to(expected.device)
                compatible_dtype = saved.dtype == expected.dtype or (
                    saved.is_floating_point() and expected.is_floating_point()
                )
                if compatible_dtype and (
                    torch.equal(saved, expected)
                    or (name == "mass" and module._matches_scatter_mass(saved))
                ):
                    continue
            raise RuntimeError(f"checkpoint geometry differs in {prefix}{name}")


class FixedGridMap(_FieldMap):
    """Linear, measure-normalized active points ↔ a regular 3D grid.

    ``points`` are already in the latent coordinate frame. ``bounds`` are the
    three latent axis intervals. The eight interpolation weights per point are
    built once and saved as buffers; applying them to values remains
    differentiable. Inputs are channel-last ``(B,N,T,C)`` and grid values are
    ``(B,X,Y,Z,T,C)``.
    """

    def __init__(
        self,
        points: Tensor,
        measures: Tensor,
        shape: Sequence[int],
        bounds: Sequence[tuple[float, float]],
    ) -> None:
        shape = _shape(shape, 1)
        super().__init__(shape, points.device)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 1:
            raise ValueError("points must be a nonempty (N,3) tensor")
        if points.dtype != torch.float32 or not bool(torch.isfinite(points).all()):
            raise ValueError("points must be finite float32")
        if measures.shape != (points.shape[0],) or not bool(
            torch.isfinite(measures).all()
        ):
            raise ValueError("measures must be finite and match the points")
        if measures.dtype != points.dtype or measures.device != points.device:
            raise ValueError("measures must match point dtype and device")
        if bool((measures < 0).any()) or not bool((measures > 0).any()):
            raise ValueError("measures must be nonnegative and not all zero")
        if len(bounds) != 3 or any(
            not math.isfinite(lo) or not math.isfinite(hi) or hi < lo
            for lo, hi in bounds
        ):
            raise ValueError("bounds must be three finite ordered intervals")
        for size, (lo, hi) in zip(shape, bounds):
            if (size == 1) != (hi == lo):
                raise ValueError(
                    "a constant-coordinate axis requires a singleton latent axis"
                )

        # Coordinates and weights are geometry state, never learned parameters.
        points = points.detach()
        measures = measures.detach()

        start = points.new_tensor([lo for lo, _ in bounds])
        delta = points.new_tensor(
            [
                (hi - lo) / (size - 1) if size > 1 else 1.0
                for (lo, hi), size in zip(bounds, shape)
            ]
        )
        # Check the declared bounds before division. On long axes float32
        # division can round an exact endpoint past the last grid index.
        end = points.new_tensor([hi for _, hi in bounds])
        tolerance = delta * 1e-5
        if bool(((start - points > tolerance) | (points - end > tolerance)).any()):
            raise ValueError("point outside the declared latent grid bounds")
        position = (points - start) / delta
        position = torch.maximum(
            torch.zeros_like(position),
            torch.minimum(position, points.new_tensor(shape).sub(1)),
        )
        lower = torch.floor(position).to(torch.long)
        fraction = position - lower
        indices = []
        weights = []
        for bits in itertools.product((0, 1), repeat=3):
            corner = lower.clone()
            weight = torch.ones(
                points.shape[0], dtype=points.dtype, device=points.device
            )
            for axis, bit in enumerate(bits):
                if bit:
                    corner[:, axis] = (corner[:, axis] + 1).clamp_max(shape[axis] - 1)
                    weight = weight * fraction[:, axis]
                else:
                    weight = weight * (1.0 - fraction[:, axis])
            flat = (corner[:, 0] * shape[1] + corner[:, 1]) * shape[2] + corner[:, 2]
            indices.append(flat)
            weights.append(weight)
        indices = torch.stack(indices, dim=1)
        weights = torch.stack(weights, dim=1)
        mass = points.new_zeros(math.prod(shape))
        for corner in range(8):
            mass.index_add_(0, indices[:, corner], measures * weights[:, corner])
        self.register_buffer("indices", indices)
        self.register_buffer("weights", weights)
        self.register_buffer("measures", measures.detach().clone())
        self.register_buffer("mass", mass)
        self.register_buffer("support", mass > 0)

    def _apply(self, fn, recurse=True):
        """Move geometry with the model while preserving interpolation precision."""

        def apply_to_geometry(buffer):
            converted = fn(buffer)
            if buffer.is_floating_point() and converted.dtype in (
                torch.float16,
                torch.bfloat16,
            ):
                # Read from the original: upcasting a rounded mass loses small cells.
                return buffer.to(device=converted.device, dtype=torch.float32)
            return converted

        return super()._apply(apply_to_geometry, recurse=recurse)

    def _matches_scatter_mass(self, saved: Tensor) -> bool:
        # Input stencils and measures must still match exactly. Positive sums
        # can round differently under a different device's scatter order.
        if not bool(torch.isfinite(saved).all()) or not torch.equal(
            saved > 0, self.support
        ):
            return False
        contributes = (self.weights > 0) & (self.measures[:, None] > 0)
        count = torch.bincount(self.indices[contributes], minlength=self.mass.numel())
        actual = saved.double()
        expected = self.mass.double()
        # Mass was accumulated in float32 even if the buffers were later cast.
        precision = torch.finfo(torch.float32)
        # Each addition incurs at most half an epsilon times the final scale
        # for nonnegative terms. Allow that roundoff for both reduction orders.
        scale = torch.maximum(actual, expected).clamp_min(precision.tiny)
        return bool(((actual - expected).abs() <= count * precision.eps * scale).all())

    def encode(self, values: Tensor) -> Tensor:
        """Scatter active values, dividing supported grid nodes by cell measure."""
        if values.ndim != 4 or values.shape[1] != self.indices.shape[0]:
            raise ValueError("encode expects (B,N,T,C) active-point values")
        if not values.is_floating_point():
            raise ValueError("fixed interpolation requires floating-point fields")
        batch, _, time, channels = values.shape
        flat = values.permute(1, 0, 2, 3).reshape(self.indices.shape[0], -1)
        dtype = torch.promote_types(values.dtype, self.weights.dtype)
        grid = values.new_zeros(math.prod(self.shape), flat.shape[1], dtype=dtype)
        for corner in range(8):
            factor = self.measures * self.weights[:, corner]
            grid.index_add_(0, self.indices[:, corner], flat * factor[:, None])
        grid = grid / self.mass.masked_fill(~self.support, 1)[:, None]
        return (
            grid.to(values.dtype)
            .reshape(*self.shape, batch, time, channels)
            .permute(3, 0, 1, 2, 4, 5)
        )

    def decode(self, values: Tensor) -> Tensor:
        """Query active points from a grid; gradients flow into grid values."""
        if values.ndim != 6 or tuple(values.shape[1:4]) != self.shape:
            raise ValueError("decode expects (B,X,Y,Z,T,C) grid values")
        if not values.is_floating_point():
            raise ValueError("fixed interpolation requires floating-point fields")
        batch, _, _, _, time, channels = values.shape
        flat = values.permute(1, 2, 3, 0, 4, 5).reshape(math.prod(self.shape), -1)
        result = values.new_zeros(self.indices.shape[0], flat.shape[1])
        for corner in range(8):
            result = (
                result + flat[self.indices[:, corner]] * self.weights[:, corner, None]
            )
        return (
            result.to(values.dtype)
            .reshape(self.indices.shape[0], batch, time, channels)
            .permute(1, 0, 2, 3)
        )

    def point_support_fraction(self) -> Tensor:
        """Fraction of decode weight touching supported latent nodes."""
        return (self.support[self.indices].to(self.weights) * self.weights).sum(dim=1)


class NativeGridMap(_FieldMap):
    """Exact ordered active-cell scatter/gather, with zero inactive inputs.

    Integer indices are authoritative; no coordinate rounding, weight cutoff,
    interpolation, or pore-volume arithmetic is performed.
    """

    def __init__(self, logical_indices: Tensor, shape: Sequence[int]) -> None:
        super().__init__(_shape(shape, 1), logical_indices.device)
        if (
            logical_indices.ndim != 2
            or logical_indices.shape[1] != 3
            or logical_indices.shape[0] == 0
            or logical_indices.dtype
            not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
        ):
            raise ValueError("native mapping needs nonempty integer (N,3) indices")
        ijk = logical_indices.detach().clone().long()
        if bool((ijk < 0).any()) or bool((ijk >= ijk.new_tensor(self.shape)).any()):
            raise ValueError("native indices outside grid_shape")
        flat = (ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2]
        if flat.unique().numel() != flat.numel():
            raise ValueError("native indices repeat a grid cell")
        self.register_buffer("indices", flat)
        support = torch.zeros(
            math.prod(self.shape), dtype=torch.bool, device=ijk.device
        )
        support[flat] = True
        self.register_buffer("support", support)

    def encode(self, values: Tensor) -> Tensor:
        """Scatter active histories into the native grid with inactive values zero."""
        if values.ndim != 4 or values.shape[1] != self.indices.numel():
            raise ValueError("encode expects (B,N,T,C) active-point values")
        grid = values.new_zeros(
            values.shape[0], math.prod(self.shape), *values.shape[2:]
        )
        grid[:, self.indices] = values
        return grid.reshape(values.shape[0], *self.shape, *values.shape[2:])

    def decode(self, values: Tensor) -> Tensor:
        """Gather the original ordered active rows from a native-grid forecast."""
        if values.ndim != 6 or tuple(values.shape[1:4]) != self.shape:
            raise ValueError("decode expects (B,X,Y,Z,T,C) grid values")
        return values.reshape(
            values.shape[0], math.prod(self.shape), *values.shape[4:]
        )[:, self.indices]

    def point_support_fraction(self) -> Tensor:
        """Return full support for every native active row."""
        return torch.ones(self.indices.numel(), device=self.indices.device)


def logical_frame(indices, native_shape, latent_shape, logical_shape=None):
    """Return normalized IJK points, bounds and latent dimensions for a fixed map.

    Variable geometries use one logical envelope, even where a realization
    occupies only part of an axis. Older shared maps use their active extent.
    """
    domain = native_shape if logical_shape is None else _shape(logical_shape, 1)
    extent = indices.new_tensor(domain)
    if (indices >= extent).any():
        raise ValueError(
            "Active IJK outside mapping.logical_shape; declare a larger common envelope"
        )
    points = indices.float() / (extent - 1).clamp_min(1)
    if logical_shape is None:
        bounds = list(zip(points.amin(0).tolist(), points.amax(0).tolist()))
    else:
        bounds = [(0.0, float(size > 1)) for size in domain]
    shape = (
        tuple(
            1 if lo == hi else size
            for size, (lo, hi) in zip(domain, bounds, strict=True)
        )
        if latent_shape is None
        else _shape(latent_shape, 1)
    )
    return points, bounds, shape


def build_field_map(
    mode: str,
    geometry: ReservoirGridData,
    *,
    latent_shape: Sequence[int] | None = None,
    logical_shape: Sequence[int] | None = None,
) -> NativeGridMap | FixedGridMap | None:
    """Prepare a fixed map from a case grid or use the existing dense layout."""
    if mode in {"dense", "direct_points"}:
        if latent_shape is not None:
            raise ValueError(f"{mode} input uses its native grid shape")
        return None
    if mode == "fixed_native":
        shape = (
            geometry.grid_shape if logical_shape is None else _shape(logical_shape, 1)
        )
        if latent_shape is not None and _shape(latent_shape, 1) != shape:
            raise ValueError("fixed_native requires the native grid shape")
        return NativeGridMap(geometry.logical_indices, shape)
    if mode != "fixed_geometric":
        raise ValueError(f"unsupported field mapping: {mode!r}")
    points, bounds, shape = logical_frame(
        geometry.logical_indices, geometry.grid_shape, latent_shape, logical_shape
    )
    measures = (geometry.cell_measure / geometry.cell_measure.max()).float()
    mapping = FixedGridMap(points, measures, shape, bounds)
    if bool((mapping.point_support_fraction() <= 0).any()):
        raise ValueError("one or more active points have no supported latent node")
    return mapping


class FixedPointCloudOperator(nn.Module):
    r"""Apply a dense field operator on an ordered set of active cells.

    Parameters
    ----------
    core : torch.nn.Module
        Field operator that accepts channel-last grid inputs.
    mapping : NativeGridMap or FixedGridMap
        Prepared projection used for both encoding and decoding.

    Notes
    -----
    For a PyTorch state-dictionary checkpoint, reconstruct the core and map
    from their settings and verified geometry before loading the saved state.
    """

    def __init__(self, core: nn.Module, mapping: nn.Module):
        super().__init__()
        self.model = core
        self.mapping = mapping
        self.input_window = getattr(core, "input_window", 1)
        self.output_window = getattr(core, "output_window", 1)
        self.branch2_source = getattr(core, "branch2_source", None)
        self.has_branch2 = getattr(core, "has_branch2", False)
        if hasattr(core, "mionet_inputs"):
            self.mionet_inputs = core.mionet_inputs
        self.consumes_previous_state = getattr(core, "consumes_previous_state", False)
        self.previous_state_in_primary = getattr(
            core, "previous_state_in_primary", False
        )
        self.has_temporal_projection = getattr(core, "has_temporal_projection", False)

    @property
    def temporal_head(self):
        """Return the core's forecast head when using a temporal projection."""
        return getattr(self.model, "temporal_head", None)

    def set_output_window(self, size: int):
        r"""Set the forecast length before creating the optimizer.

        Parameters
        ----------
        size : int
            Number of reports predicted in each field call.

        Returns
        -------
        None
            Updates the underlying model and its mapped view in place.
        """
        self.model.set_output_window(size)
        self.output_window = size

    def forward(
        self,
        x: Tensor,
        target_times: Tensor | None = None,
        x_branch2: Tensor | None = None,
        *,
        query_coordinates: Tensor | None = None,
    ) -> Tensor:
        r"""Evaluate the grid operator and return predictions in input cell order.

        Parameters
        ----------
        x : torch.Tensor
            Input features of shape ``(B, N, T, C)`` for ``N`` active cells.
        target_times : torch.Tensor, optional
            Shared forecast times passed to the core. When both query arguments
            are omitted, the final feature of the first batch and cell supplies
            the times, which must be shared across the batch.
        x_branch2 : torch.Tensor, optional
            Spatial history ``(B, N, T2, C2)`` on the same cells, or a global
            vector ``(B, C2)`` passed directly to the core.
        query_coordinates : torch.Tensor, optional
            Explicit space-time queries on the latent grid, passed directly to
            the core in place of ``target_times``.

        Returns
        -------
        torch.Tensor
            Forecasts of shape ``(B, N, K, C_out)`` for ``K`` query times.
        """
        grid = self.mapping.encode(x)
        second = x_branch2
        if second is not None:
            if (
                second.device != x.device
                or second.dtype != x.dtype
                or second.ndim not in (2, 4)
                or second.shape[0] != x.shape[0]
            ):
                raise ValueError(
                    "branch2 must share batch, device and dtype and be spatial history (B,N,T,C) or a global vector (B,C)"
                )
            if second.ndim == 4:
                if second.shape[1] != x.shape[1]:
                    raise ValueError("spatial branch2 must share active rows")
                if second.shape[2] == 0:
                    raise ValueError("spatial branch2 requires at least one timestep")
                second = self.mapping.encode(second)
        if query_coordinates is not None:
            if target_times is not None:
                raise ValueError("supply target_times or query_coordinates, not both")
            prediction = self.model(
                grid, query_coordinates=query_coordinates, x_branch2=second
            )
        else:
            if (
                target_times is None
                and not self.previous_state_in_primary
                and not getattr(self.model, "requires_target_times", False)
            ):
                # The shared-time convention puts time in the final input
                # channel. The first dense corner can be an inactive zero.
                target_times = x[0, 0, :, -1]
            prediction = self.model(grid, target_times=target_times, x_branch2=second)
        return self.mapping.decode(prediction)


class CaseFieldOperator(nn.Module):
    """Share field weights and resolve each realization's fixed transfer at rollout start.

    A bound view owns its map for the entire forecast. The parent stores only
    learned weights in its state dict. Rebuildable map buffers are bounded in
    memory and shared by realizations with identical verified properties.
    """

    _cache_limit = 128 * 1024**2

    def __init__(
        self, core, mode, geometry_fingerprint, logical_shape, latent_shape, cutoff
    ):
        super().__init__()
        self.model = core
        if hasattr(core, "mionet_inputs"):
            self.mionet_inputs = core.mionet_inputs
        self.consumes_previous_state = getattr(core, "consumes_previous_state", False)
        self.previous_state_in_primary = getattr(
            core, "previous_state_in_primary", False
        )
        self.sensor_contract = getattr(core, "sensor_contract", None)
        self._mode = mode
        self._geometry_fingerprint = geometry_fingerprint
        self._logical_shape = (
            None if logical_shape is None else _shape(logical_shape, 1)
        )
        self._latent_shape = None if latent_shape is None else _shape(latent_shape, 1)
        self._cutoff = cutoff
        self._maps = OrderedDict()
        self._resident_bytes = 0
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    @property
    def hydraulic_contract(self):
        """Describe the transfer policy alongside the prepared manifest identity."""
        from .hydraulic import HydraulicGridMap

        return {
            "algorithm": HydraulicGridMap.algorithm,
            "latent_shape": list(self._latent_shape)
            if self._latent_shape is not None
            else None,
            "transmissibility_cutoff": self._cutoff,
        }

    @property
    def geometry_contract(self):
        """Identify the common undistorted logical frame and the core's spatial shape."""
        return {
            "frame": "logical_ijk_envelope_v1",
            "mode": self._mode,
            "logical_shape": list(self._logical_shape),
            "latent_shape": list(self._latent_shape or self._logical_shape),
        }

    def _apply(self, fn, recurse=True):
        self._maps.clear()
        self._resident_bytes = 0
        return super()._apply(fn, recurse)

    def verify_sensor_support(self, dataset):
        """Check each distinct transfer on this split before its first forecast."""
        seen = set()
        for case in dataset.records:
            key = (
                case.hydraulic_fingerprint
                if self._mode == "fixed_hydraulic"
                else case.geometry_fingerprint
            )
            if key not in seen:
                self.for_case(dataset, case.case_id)
                seen.add(key)

    def for_case(self, dataset, case_id):
        """Return a view with a fixed map for this case on the current device."""
        from .hydraulic import HydraulicGridMap

        case = dataset.for_case(case_id)
        fingerprint = case.records[0].geometry_fingerprint
        if (
            self._geometry_fingerprint is not None
            and fingerprint != self._geometry_fingerprint
        ):
            raise ValueError("Hydraulic field operators require shared grid topology")
        if self._mode == "dense":
            if case.grid.grid_shape != self._logical_shape:
                raise ValueError(
                    "Dense mapping needs identical native dimensions; use a fixed mapping for different grid shapes"
                )
            if self.sensor_contract is None:
                return self.model
        key = (
            case.hydraulic_key(case_id)
            if self._mode == "fixed_hydraulic"
            else fingerprint
        )
        if key in self._maps:
            self._maps.move_to_end(key)
            view, _ = self._maps[key]
        else:
            if self._mode == "fixed_hydraulic":
                pore_volume, transmissibility = case.hydraulic_properties(case_id)
                mapping = HydraulicGridMap(
                    case.grid,
                    pore_volume,
                    transmissibility,
                    latent_shape=self._latent_shape,
                    logical_shape=self._logical_shape,
                    transmissibility_cutoff=self._cutoff,
                )
            else:
                mapping = build_field_map(
                    self._mode,
                    case.grid,
                    latent_shape=self._latent_shape,
                    logical_shape=self._logical_shape,
                )
            if mapping is not None:
                mapping = mapping.to(self._device_anchor.device)
            if self.sensor_contract is None:
                view = FixedPointCloudOperator(self.model, mapping)
                size = sum(buffer.nbytes for buffer in mapping.buffers())
            else:
                view = self.model.bind_grid(
                    case.grid, mapping, self._mode, self._logical_shape
                )
                # The core is shared. Only the transfer, query lattice and sensor indices
                # are allocated per geometry.
                size = sum(
                    b.nbytes
                    for name, b in view.named_buffers()
                    if not name.startswith("core.")
                )
            if size <= self._cache_limit:
                while self._resident_bytes + size > self._cache_limit:
                    _, (_, evicted) = self._maps.popitem(last=False)
                    self._resident_bytes -= evicted
                self._maps[key] = (view, size)
                self._resident_bytes += size
        view.training = self.training
        return view

    def forward(self, *args, **kwargs):
        """Require an explicit case so a previous realization's weights cannot leak."""
        raise ValueError(
            f"Bind {self._mode} with for_case(dataset, case_id) before forecasting"
        )


def compose_field_mapping(
    core: nn.Module, mapping: NativeGridMap | FixedGridMap | None
) -> nn.Module:
    """Use a prepared active-point projection around the core or pass dense fields directly."""
    return core if mapping is None else FixedPointCloudOperator(core, mapping)
