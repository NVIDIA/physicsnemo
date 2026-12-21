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

"""Fit channel statistics on training data and use PhysicsNeMo's Normalize transform.

Streaming estimates operate on batches or individual cases. Distributed runs
can verify that every rank uses the same normalization statistics.
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Iterable, Tuple

import torch
from tensordict import TensorDict
from torch import Tensor

from physicsnemo.datapipes.transforms import Normalize

__all__ = [
    "NormStats",
    "build_normalize_transform",
    "compute_norm_stats",
    "compute_norm_stats_streaming",
    "identity_norm_stats",
    "normalization_fingerprint",
    "normalize_sample",
    "validate_normalization_replicas",
]


@dataclass
class NormStats:
    """Per-channel z-score statistics.

    Attributes
    ----------
    input_mean, input_std : Tensor
        Shape ``(1, *[1]*spatial, 1, C)`` — broadcastable to input samples.
    output_mean, output_std : Tensor
        Scalar tensors for a single output variable, or trailing-channel
        tensors broadcastable to a joint output.
    """

    input_mean: Tensor
    input_std: Tensor
    output_mean: Tensor
    output_std: Tensor

    def as_tuple(self) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Unpack for ``set_normalization(*stats.as_tuple())``."""
        return self.input_mean, self.input_std, self.output_mean, self.output_std


def compute_norm_stats(
    input_data: Tensor,
    output_data: Tensor,
    *,
    output_mask: Tensor | None = None,
    refuse_std_floor: bool = False,
) -> NormStats:
    """Compute z-score statistics from a training split.

    Parameters
    ----------
    input_data : Tensor
        ``(N, *spatial, T, C)`` — full training input tensor.
    output_data : Tensor
        ``(N, *spatial, T)`` for one target or
        ``(N, *spatial, T, C_out)`` for joint targets.

    Returns
    -------
    NormStats
    """
    joint_output = _validate_dense_pair(input_data, output_data, label="data")
    _require_finite(input_data, "data input")
    reduce_dims = tuple(range(input_data.dim() - 1))

    input_mean = input_data.mean(dim=reduce_dims, keepdim=True)
    input_count = input_data.numel() // input_data.shape[-1]
    input_std = _unbiased_std(
        input_data, count=input_count, dim=reduce_dims, keepdim=True
    )
    if joint_output:
        output_values = _flatten_output_values(
            output_data,
            output_data.shape[-1],
            output_mask,
            joint_output=True,
        )
        output_mean = output_values.mean(dim=0)
        output_std = _unbiased_std(output_values, count=output_values.shape[0], dim=0)
        output_shape = [1] * (input_data.dim() - 1) + [output_data.shape[-1]]
        output_mean = output_mean.reshape(output_shape)
        output_std = output_std.reshape(output_shape)
    else:
        output_values = _flatten_output_values(
            output_data, 1, output_mask, joint_output=False
        )
        output_mean = output_values.mean()
        output_std = _unbiased_std(output_values, count=output_values.shape[0])

    _require_finite(output_values, "data output normalization population")
    _require_finite(input_mean, "input mean")
    _require_finite(output_mean, "output mean")

    input_std = _apply_std_floor(input_std, "input", refuse_std_floor=refuse_std_floor)
    output_std = _apply_std_floor(
        output_std, "output", refuse_std_floor=refuse_std_floor
    )

    return NormStats(input_mean, input_std, output_mean, output_std)


def compute_norm_stats_streaming(
    chunks: Iterable[Tuple[Tensor, Tensor]],
    *,
    input_ndim: int,
    num_input_channels: int,
    num_output_channels: int,
    output_mask: Tensor | None = None,
    refuse_std_floor: bool = False,
) -> NormStats:
    """Fit train-only statistics from bounded input/output chunks.

    Each chunk may contain any bounded number of cases or timesteps. Moments
    are accumulated in float64, then returned in the source dtype using the
    same unbiased standard-deviation and small-value flooring semantics as
    :func:`compute_norm_stats`.
    """
    if input_ndim < 3:
        raise ValueError(f"input_ndim must be at least 3, got {input_ndim}")
    if num_input_channels < 1 or num_output_channels < 1:
        raise ValueError("normalization channel counts must be positive")

    input_mean = torch.zeros(num_input_channels, dtype=torch.float64)
    input_m2 = torch.zeros_like(input_mean)
    output_mean = torch.zeros(num_output_channels, dtype=torch.float64)
    output_m2 = torch.zeros_like(output_mean)
    input_count = 0
    output_count = 0
    input_dtype = output_dtype = None
    joint_output_layout = None

    for chunk_index, (input_chunk, output_chunk) in enumerate(chunks):
        if input_chunk.ndim != input_ndim:
            raise ValueError(
                f"input chunk {chunk_index} has rank {input_chunk.ndim}, "
                f"expected {input_ndim}"
            )
        joint_output = _validate_dense_pair(
            input_chunk,
            output_chunk,
            label=f"chunk {chunk_index}",
            allow_empty=True,
        )
        if input_chunk.shape[-1] != num_input_channels:
            raise ValueError(
                f"input chunk has {input_chunk.shape[-1]} channels, "
                f"expected {num_input_channels}"
            )
        if joint_output and output_chunk.shape[-1] != num_output_channels:
            raise ValueError(
                f"output chunk has {output_chunk.shape[-1]} channels, "
                f"expected {num_output_channels}"
            )
        if not joint_output and num_output_channels != 1:
            raise ValueError("scalar output chunks require num_output_channels=1")

        if joint_output_layout is None:
            joint_output_layout = joint_output
            input_dtype = input_chunk.dtype
            output_dtype = output_chunk.dtype
        elif joint_output != joint_output_layout:
            raise ValueError("normalization chunks mix scalar and joint output layouts")
        if input_chunk.dtype != input_dtype or output_chunk.dtype != output_dtype:
            raise ValueError(
                "normalization chunks must keep stable input/output dtypes; "
                f"expected {input_dtype}/{output_dtype}, got "
                f"{input_chunk.dtype}/{output_chunk.dtype} at chunk {chunk_index}"
            )

        flat_input = input_chunk.reshape(-1, num_input_channels)
        _require_finite(flat_input, f"input chunk {chunk_index}")
        flat_input = flat_input.to(device="cpu", dtype=torch.float64)
        input_mean, input_m2, input_count = _merge_shifted_moments(
            input_mean, input_m2, input_count, flat_input
        )

        flat_output = _flatten_output_values(
            output_chunk,
            num_output_channels,
            output_mask,
            joint_output=joint_output,
        )
        _require_finite(flat_output, f"output chunk {chunk_index}")
        flat_output = flat_output.to(device="cpu", dtype=torch.float64)
        output_mean, output_m2, output_count = _merge_shifted_moments(
            output_mean, output_m2, output_count, flat_output
        )

    if input_count == 0 or output_count == 0:
        raise ValueError("normalization requires at least one non-empty chunk")

    def moments(mean, m2, count, dtype, label):
        std = (m2 / max(count - 1, 1)).clamp_min(0).sqrt()
        std = _apply_std_floor(std, label, refuse_std_floor=refuse_std_floor)
        return mean.to(dtype), std.to(dtype)

    input_mean, input_std = moments(
        input_mean, input_m2, input_count, input_dtype, "input"
    )
    output_mean, output_std = moments(
        output_mean, output_m2, output_count, output_dtype, "output"
    )
    _require_finite(input_mean, "input mean")
    _require_finite(output_mean, "output mean")
    input_shape = [1] * (input_ndim - 1) + [num_input_channels]
    input_mean = input_mean.reshape(input_shape)
    input_std = input_std.reshape(input_shape)
    if not joint_output_layout:
        output_mean = output_mean.squeeze(0)
        output_std = output_std.squeeze(0)
    else:
        output_shape = [1] * (input_ndim - 1) + [num_output_channels]
        output_mean = output_mean.reshape(output_shape)
        output_std = output_std.reshape(output_shape)
    return NormStats(input_mean, input_std, output_mean, output_std)


def sparse_input_indices(channels):
    """Select well-control features scaled only on scheduled completion cells."""
    return [
        i
        for i, channel in enumerate(channels)
        if channel.source == "schedule" and channel.keyword != "WCID"
    ]


def compute_spatial_norm_stats(
    cases, *, num_grid_cells: int | Mapping[str, int], refuse_std_floor=False
):
    """Fit grid inputs, sparse controls and active-cell targets in their own populations.

    Inactive native grid rows contribute zero to field features other than the
    clock and its report features, which span the grid. Each declared completion cell
    contributes its control value, including physical zero. Accumulate one
    report at a time without allocating the dense grid.
    """
    moments = {}
    schema = None

    def update(key, rows, repeats=1):
        if rows.numel() == 0 or repeats == 0:
            return
        initial = torch.zeros(rows.shape[-1], dtype=torch.float64)
        previous = moments.get(key, (initial, initial, 0))
        moments[key] = _merge_shifted_moments(*previous, rows.double(), repeats=repeats)

    for case in cases:
        if schema is None:
            schema = case.input_channels
            sparse = sparse_input_indices(schema)
            regular = [i for i in range(len(schema)) if i not in sparse]
            clocks = [
                j
                for j, i in enumerate(regular)
                if schema[i].source in {"time", "report"}
            ]
            input_dtype, target_dtype = case.inputs.dtype, case.targets.dtype
        elif case.input_channels != schema:
            raise ValueError(
                "Spatial normalization requires identical field channel specifications"
            )
        grid_cells = (
            num_grid_cells[case.case_id]
            if isinstance(num_grid_cells, Mapping)
            else num_grid_cells
        )
        inactive = grid_cells - case.inputs.shape[0]
        if inactive < 0:
            raise ValueError("Native grid is smaller than the active-cell population")
        if sparse and case.schedule_support is None:
            raise ValueError("Sparse normalization needs a declared completion mask")
        for t in range(case.inputs.shape[1]):
            rows = case.inputs[:, t]
            dense_values = rows[:, regular]
            update("grid", dense_values)
            fill = dense_values.new_zeros((1, len(regular)))
            fill[:, clocks] = dense_values[:1, clocks]
            update("grid", fill, repeats=inactive)
            if sparse:
                update("completion", rows[case.schedule_support[:, t]][:, sparse])
            update("targets", case.targets[:, t])

    if "targets" not in moments:
        raise ValueError("Spatial normalization requires nonempty training cases")

    def finish(key, dtype):
        mean, m2, count = moments[key]
        std = (m2 / max(count - 1, 1)).clamp_min(0).sqrt()
        return mean.to(dtype), _apply_std_floor(
            std, key, refuse_std_floor=refuse_std_floor
        ).to(dtype)

    means = torch.zeros(len(schema), dtype=input_dtype)
    stds = torch.ones_like(means)
    if regular:
        means[regular], stds[regular] = finish("grid", input_dtype)
    if "completion" in moments:
        means[sparse], stds[sparse] = finish("completion", input_dtype)
    elif sparse and refuse_std_floor:
        raise ValueError("Sparse normalization has no training completion cells")
    target_mean, target_std = finish("targets", target_dtype)
    return NormStats(
        *(v.reshape(1, 1, 1, -1) for v in (means, stds, target_mean, target_std))
    )


def _flatten_output_values(
    output: Tensor,
    num_output_channels: int,
    output_mask: Tensor | None,
    *,
    joint_output: bool,
) -> Tensor:
    """Flatten output values, optionally retaining only a static spatial mask."""
    spatial_shape = output.shape[1:-2] if joint_output else output.shape[1:-1]
    if output_mask is not None:
        if tuple(output_mask.shape) != tuple(spatial_shape):
            raise ValueError(
                "output normalization mask must have spatial shape "
                f"{tuple(spatial_shape)}, got {tuple(output_mask.shape)}"
            )
        mask = output_mask.to(device=output.device, dtype=torch.bool)
        if not bool(mask.any()):
            raise ValueError(
                "output normalization mask must contain at least one active cell"
            )
        output = output[:, mask, ...]
    return output.reshape(-1, num_output_channels)


def _validate_dense_pair(
    input_data: Tensor,
    output_data: Tensor,
    *,
    label: str,
    allow_empty: bool = False,
) -> bool:
    """Validate the dataset-neutral ``N, spatial..., T[, C]`` contract."""
    if input_data.ndim < 3:
        raise ValueError(
            f"{label} input must have layout (N, *spatial, T, C), got rank "
            f"{input_data.ndim}"
        )
    if output_data.ndim not in (input_data.ndim - 1, input_data.ndim):
        raise ValueError(
            f"{label} output rank must be input rank or input rank - 1, got "
            f"{output_data.ndim} for input rank {input_data.ndim}"
        )
    if not torch.is_floating_point(input_data) or not torch.is_floating_point(
        output_data
    ):
        raise TypeError(f"{label} normalization requires floating-point tensors")
    if input_data.shape[-1] < 1:
        raise ValueError(f"{label} input has no channels")

    joint_output = output_data.ndim == input_data.ndim
    if joint_output and output_data.shape[-1] < 1:
        raise ValueError(f"{label} output has no channels")
    input_prefix = input_data.shape[:-1]
    output_prefix = output_data.shape[:-1] if joint_output else output_data.shape
    if output_prefix != input_prefix:
        raise ValueError(
            f"{label} input/output sample, spatial, or timestep dimensions "
            f"differ: {tuple(input_prefix)} versus {tuple(output_prefix)}"
        )
    if not allow_empty and (input_data.numel() == 0 or output_data.numel() == 0):
        raise ValueError(f"{label} normalization population must be non-empty")
    return joint_output


def _unbiased_std(values, *, count, dim=None, keepdim=False):
    """Return sample std, defining a singleton population as constant."""
    if count == 1:
        shape = values.mean(dim=dim, keepdim=keepdim).shape
        return torch.zeros(shape, dtype=values.dtype, device=values.device)
    return values.std(dim=dim, keepdim=keepdim)


def _require_finite(value: Tensor, label: str) -> None:
    """Refuse statistics populations that would silently create NaN/Inf."""
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{label} contains non-finite values")


def _apply_std_floor(std, label, *, refuse_std_floor):
    """Apply the historical floor or refuse it when the recipe requires none."""
    _require_finite(std, f"{label} standard deviation")
    floored = torch.nonzero(std.flatten() <= 1e-6).flatten().tolist()
    if refuse_std_floor and floored:
        raise ValueError(
            f"Unexpected normalization std floor for {label} channels {floored}"
        )
    return torch.where(std > 1e-6, std, torch.ones_like(std))


def _merge_shifted_moments(mean, m2, count, values, *, repeats=1):
    """Merge one chunk using the parallel Welford/shifted-moments recurrence."""
    chunk_count = values.shape[0] * repeats
    if chunk_count == 0:
        return mean, m2, count
    anchor = values[0]
    shifted = values - anchor
    shifted_mean = shifted.mean(dim=0)
    chunk_mean = anchor + shifted_mean
    chunk_m2 = (shifted - shifted_mean).square().sum(dim=0) * repeats
    if count == 0:
        return chunk_mean, chunk_m2, chunk_count
    total = count + chunk_count
    delta = chunk_mean - mean
    mean = mean + delta * (chunk_count / total)
    m2 = m2 + chunk_m2 + delta.square() * (count * chunk_count / total)
    return mean, m2, total


def normalization_fingerprint(stats: NormStats) -> str:
    """Return a stable digest over all four normalization tensors."""
    digest = hashlib.sha256()
    for tensor in stats.as_tuple():
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def validate_normalization_replicas(
    metadata, fingerprints, non_identity=None, *, expected
):
    """Require matching dtype, shape, and values on every rank.

    ``non_identity`` is accepted for compatibility with older callers but its
    values are intentionally ignored. A fitted training population can
    legitimately have zero means and unit standard deviations; replica
    fingerprints already detect a missed or divergent broadcast.
    """
    counts_match = len(metadata) == len(fingerprints) == expected
    legacy_count_matches = non_identity is None or len(non_identity) == expected
    if not counts_match or not legacy_count_matches:
        raise ValueError(
            f"Expected {expected} normalization replicas, got "
            f"metadata={len(metadata)}, fingerprints={len(fingerprints)}, "
            f"legacy_identity_flags="
            f"{None if non_identity is None else len(non_identity)}"
        )
    if len({repr(value) for value in metadata}) != 1:
        raise ValueError("Normalization dtype/shape metadata differs across ranks")
    if len(set(fingerprints)) != 1:
        raise ValueError("Normalization fingerprint differs across ranks")


def identity_norm_stats(
    input_ndim: int,
    num_channels: int,
    num_output_channels: int = 1,
    *,
    joint_output: bool = False,
    input_dtype: torch.dtype = torch.float32,
    output_dtype: torch.dtype = torch.float32,
) -> NormStats:
    """Identity (no-op) statistics for val/test before sharing.

    Parameters
    ----------
    input_ndim : int
        Dimensionality of a full input tensor (5 for 3D, 6 for 4D).
    num_channels : int
        Number of input channels (last dimension).
    num_output_channels : int
        Number of trailing target channels. One preserves scalar legacy output
        statistics.
    joint_output : bool
        Whether the output has an explicit trailing channel axis. This matters
        even when that axis has length one.
    input_dtype, output_dtype : torch.dtype
        Dtypes used by the train-rank placeholders before DDP broadcast.
    """
    shape = [1] * (input_ndim - 1) + [num_channels]
    if joint_output:
        output_shape = [1] * (input_ndim - 1) + [num_output_channels]
        output_mean = torch.zeros(output_shape, dtype=output_dtype)
        output_std = torch.ones(output_shape, dtype=output_dtype)
    else:
        if num_output_channels != 1:
            raise ValueError("scalar output layout requires num_output_channels=1")
        output_mean = torch.tensor(0.0, dtype=output_dtype)
        output_std = torch.tensor(1.0, dtype=output_dtype)
    return NormStats(
        input_mean=torch.zeros(shape, dtype=input_dtype),
        input_std=torch.ones(shape, dtype=input_dtype),
        output_mean=output_mean,
        output_std=output_std,
    )


def build_normalize_transform(stats: NormStats) -> Normalize:
    """Build a mean-std :class:`~physicsnemo.datapipes.transforms.Normalize`.

    The transform normalizes two fields, ``"input"`` and ``"output"``:

    - ``input`` uses per-channel mean/std broadcastable to ``(*spatial, T, C)``
      (the batch dim is squeezed off to align with unbatched samples).
    - ``output`` uses scalar mean/std for one field or broadcastable
      per-channel statistics for joint targets.

    ``eps=0`` reproduces the existing ``(x - mean) / std`` math exactly:
    :func:`compute_norm_stats` already floors near-zero std to ``1``.

    Parameters
    ----------
    stats : NormStats
        Fitted (train-only) normalization statistics.

    Returns
    -------
    physicsnemo.datapipes.transforms.Normalize
        Transform mapping ``{"input", "output"}`` to their z-scored values.
    """
    return Normalize(
        input_keys=["input", "output"],
        method="mean_std",
        means={
            "input": stats.input_mean.squeeze(0),
            "output": stats.output_mean.squeeze(0),
        },
        stds={
            "input": stats.input_std.squeeze(0),
            "output": stats.output_std.squeeze(0),
        },
        eps=0.0,
    )


def normalize_sample(
    input_sample: Tensor,
    output_sample: Tensor,
    stats: NormStats,
) -> Tuple[Tensor, Tensor]:
    """Apply z-score normalization to a single sample.

    Thin convenience wrapper over :func:`build_normalize_transform`; the dataset
    hot path builds the transform once and applies it directly.

    Parameters
    ----------
    input_sample : Tensor
        ``(*spatial, T, C)`` — one sample without batch dim.
    output_sample : Tensor
        ``(*spatial, T)`` for one target or
        ``(*spatial, T, C_out)`` for joint targets.
    stats : NormStats

    Returns
    -------
    Tuple[Tensor, Tensor]
        Normalized ``(input, output)``.
    """
    transform = build_normalize_transform(stats).to(input_sample.device)
    sample = TensorDict({"input": input_sample, "output": output_sample}, batch_size=[])
    normed = transform(sample)
    return normed["input"], normed["output"]
