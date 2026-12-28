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

"""Independent penalties, next-state projection and reporting in simulator units."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.spatial_losses import valid_field_weight

_Limits = tuple[float | None, float | None]


def _limit(value):
    """Reject a nonfinite or unrepresentable physical endpoint."""
    if value is None:
        return None
    if type(value) not in (int, float) or (
        value != 0 and not valid_field_weight(abs(value))
    ):
        raise ValueError("Field bounds require finite float32 endpoints")
    return float(value)


def _feedback_limits(dataset, index, limits):
    """Convert physical bounds using the selected target's stored transformation."""
    spec = dataset.target_channel_specs[index]
    mean, std = dataset.output_mean, dataset.output_std
    if mean is None and std is None:
        offset, scale = 0.0, 1.0
    elif (
        mean is None
        or std is None
        or any(x.numel() != len(dataset.target_channel_specs) for x in (mean, std))
    ):
        raise ValueError("Feedback bounds require aligned target statistics")
    else:
        offset, scale = float(mean.flatten()[index]), float(std.flatten()[index])
        if not math.isfinite(offset) or not valid_field_weight(scale):
            raise ValueError("Feedback bounds require a finite mean and positive scale")

    def convert(value):
        if value is None:
            return None
        if spec.transform == "log10":
            if value < spec.floor:
                raise ValueError("Feedback bound is below the saved log10 floor")
            value = math.log10(value)
        elif spec.transform != "identity":
            raise ValueError(f"Unsupported feedback transform {spec.transform!r}")
        normalized = _limit((value - offset) / scale)
        return torch.tensor(normalized, dtype=torch.float32, device="cpu").item()

    lower, upper = map(convert, limits)
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError("Feedback interval collapses at model precision")
    return lower, upper


def _clip(values, limits):
    """Keep predictions and detached views of the same storage independent."""
    if not limits:
        return values
    result = values.clone()
    for index, (lower, upper) in limits.items():
        result[..., index].clamp_(min=lower, max=upper)
    return result


@dataclass
class FieldBounds:
    """Resolved physical limits for the selected outputs and their normalized state."""

    settings: list[dict] = field(default_factory=list)
    feedback: dict[int, _Limits] = field(default_factory=dict)
    output: dict[int, _Limits] = field(default_factory=dict)
    penalties: dict[int, tuple[_Limits, float]] = field(default_factory=dict)

    def next_state(self, state: Tensor) -> Tensor:
        """Clip only the detached current prediction before masking inactive cells."""
        return _clip(state, self.feedback)

    def reported(self, raw: Tensor, physical: Tensor) -> Tensor:
        """Refuse invalid predictions before clipping scores or exported queries."""
        if not (torch.isfinite(raw).all() & torch.isfinite(physical).all()):
            raise ValueError("Nonfinite field prediction before applying bounds")
        return _clip(physical, self.output)

    def penalty(self, physical: Tensor) -> Tensor:
        """Sum weighted mean squared distances to intervals over active rows."""
        total = physical.new_zeros((), dtype=torch.float64)
        for index, (limits, weight) in self.penalties.items():
            raw = physical[:, index].double()
            total = total + weight * (raw - raw.clamp(*limits)).square().mean()
        return total


def build_field_bounds(
    settings: list, dataset: PreparedReservoirDataset, *, training: bool
) -> FieldBounds | None:
    """Bind opt-in policies by simulator keyword in the selected prediction order."""
    if not isinstance(settings, list):
        raise ValueError("field_bounds must be a list")
    if not settings:
        return None
    allowed = {"field", "lower", "upper", "clip_feedback", "clip_output"}
    if training:
        allowed.add("penalty_weight")
    keywords = [c.keyword.upper() for c in dataset.target_channel_specs]
    result = FieldBounds()
    seen = set()
    for item in settings:
        if not isinstance(item, dict) or item.keys() - allowed:
            raise ValueError(
                f"Expected a field_bounds entry with keys from {sorted(allowed)}"
            )
        key = item.get("field")
        if not isinstance(key, str) or keywords.count(key.upper()) != 1:
            raise ValueError(f"Expected a unique selected field keyword, got {key!r}")
        key = key.upper()
        if key in seen:
            raise ValueError(f"Duplicate field bounds for {key}")
        seen.add(key)
        index = keywords.index(key)
        lower, upper = limits = (_limit(item.get("lower")), _limit(item.get("upper")))
        if (lower is None and upper is None) or (
            lower is not None and upper is not None and lower >= upper
        ):
            raise ValueError(
                f"Provide a lower or upper bound in increasing order for {key}"
            )
        feedback = item.get("clip_feedback", False)
        output = item.get("clip_output", False)
        if type(feedback) is not bool or type(output) is not bool:
            raise ValueError("clip_feedback and clip_output must be booleans")
        weight = item.get("penalty_weight", 0.0)
        if type(weight) not in (int, float) or (
            weight != 0 and not valid_field_weight(weight)
        ):
            raise ValueError("penalty_weight must be finite and nonnegative")
        if feedback:
            result.feedback[index] = _feedback_limits(dataset, index, limits)
        if output:
            if lower is not None and upper is not None:
                lo, hi = torch.tensor(limits, dtype=torch.float32, device="cpu")
                if lo >= hi:
                    raise ValueError("Output interval collapses at field precision")
            result.output[index] = limits
        if weight:
            result.penalties[index] = (limits, float(weight))
        if feedback or output or weight:
            entry = dict(
                field=key,
                lower=lower,
                upper=upper,
                clip_feedback=feedback,
                clip_output=output,
            )
            if weight:
                entry["penalty_weight"] = float(weight)
            result.settings.append(entry)
    result.settings.sort(key=lambda entry: entry["field"])
    # A settings reorder accepted on resume must preserve the reduction order too.
    result.penalties = dict(sorted(result.penalties.items()))
    return result if result.settings else None
