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


"""Case-local weighting of normalized field errors on active cells and leads."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nof.spatial_losses import valid_field_weight


def _nonnegative(value):
    """Require a finite factor that remains representable on the field tensors."""
    if type(value) not in (int, float) or (
        value != 0 and not valid_field_weight(value)
    ):
        raise ValueError("Sample weights must be finite and nonnegative")
    return float(value)


def _time_policy(spec, count):
    """Validate explicit lead factors or half-open intervals with known edges."""
    if not isinstance(spec, dict) or spec.keys() - {"axis", "weights", "breaks"}:
        raise ValueError("Expected time axis, weights and optional breaks")
    axis = spec.get("axis")
    values = spec.get("weights")
    if axis not in ("lead", "days") or not isinstance(values, list):
        raise ValueError("Specify lead or days and a list of weights")
    weights = [_nonnegative(x) for x in values]
    if not any(weights):
        raise ValueError("At least one time weight must be positive")
    result = dict(axis=axis, weights=weights)
    if "breaks" in spec:
        edges = spec["breaks"]
        if not isinstance(edges, list) or len(weights) != len(edges) + 1:
            raise ValueError("Supply one more time weight than breaks")
        edges = [_nonnegative(x) for x in edges]
        if any(
            edge <= 0 or (i and edge <= edges[i - 1]) for i, edge in enumerate(edges)
        ):
            raise ValueError("Time breaks must be positive and strictly increasing")
        if axis == "lead" and any(not x.is_integer() for x in edges):
            raise ValueError("Lead breaks must be integer forecast leads")
        result["breaks"] = edges
    elif axis != "lead" or len(weights) != count:
        raise ValueError("Without breaks, supply one weight per forecast lead")
    return result


def _unit_mean(values):
    """Keep mean influence one separately in every realization and selected field."""
    if not torch.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
        raise ValueError("Invalid sample weights or zero total on the current case")
    normalized = (values / values.mean()).float()
    if ((values > 0) & (normalized == 0)).any():
        raise ValueError("Sample weights underflow after normalization")
    return normalized


@dataclass
class SampleWeights:
    """Resolved training policy, stored separately from any case's raw channels."""

    settings: list[dict]
    columns: tuple[int, ...]
    fields: tuple[str, ...]

    def factors(self, regions, times, device):
        """Return separable factors without constructing a cell-by-time volume."""
        leads = len(times) - 1
        cells = (
            torch.ones((len(regions), len(self.fields)), dtype=torch.float32)
            if self.columns
            else None
        )
        temporal = torch.ones((leads, len(self.fields)), dtype=torch.float32)
        column = 0
        for entry in self.settings:
            index = self.fields.index(entry["field"])
            if "region" in entry:
                raw = regions[:, column].double()
                if not torch.isfinite(raw).all() or (raw < 0).any():
                    raise ValueError("Region channels must be finite and nonnegative")
                scale = entry["region"]["multiplier"]
                # Subtract the mask first to preserve tiny positive factors at x=1.
                factors = (
                    (1 - raw) + scale * raw if scale < 1 else 1 + (scale - 1) * raw
                )
                cells[:, index] = _unit_mean(factors)
                column += 1
            if "time" in entry:
                policy = entry["time"]
                values = torch.tensor(policy["weights"], dtype=torch.float64)
                if "breaks" in policy:
                    breaks = torch.tensor(policy["breaks"], dtype=torch.float64)
                    if policy["axis"] == "days":
                        # Compare on the stored clock to avoid cancellation at late starts.
                        # Allow one unit of rounding at the report's original precision.
                        breaks = times[0].double() + breaks
                        clock = (
                            times[1:]
                            if times.is_floating_point()
                            else times[1:].double()
                        )
                        coordinate = torch.nextafter(
                            clock, torch.full_like(clock, torch.inf)
                        )
                    else:
                        coordinate = torch.arange(1, leads + 1, dtype=torch.float64)
                    values = values[torch.searchsorted(breaks, coordinate, right=True)]
                temporal[:, index] = _unit_mean(values)
        return (cells.to(device) if cells is not None else None, temporal.to(device))


def build_sample_weights(settings, dataset) -> SampleWeights | None:
    """Bind active policies to predicted keywords and untransformed static inputs."""
    if not isinstance(settings, list):
        raise ValueError("sample_weights must be a list")
    if not settings:
        return None
    fields = tuple(c.keyword.upper() for c in dataset.target_channel_specs)
    resolved = {}
    for item in settings:
        if (
            not isinstance(item, dict)
            or item.keys() - {"field", "region", "time"}
            or not (item.keys() & {"region", "time"})
        ):
            raise ValueError("Expected a field and a region or time policy")
        key = item.get("field")
        if (
            not isinstance(key, str)
            or fields.count(key.upper()) != 1
            or key.upper() in resolved
        ):
            raise ValueError(f"Expected a unique selected field, got {key!r}")
        key = key.upper()
        entry = resolved[key] = {"field": key}
        if "region" in item:
            region = item["region"]
            if not isinstance(region, dict) or set(region) != {"channel", "multiplier"}:
                raise ValueError("Specify a region channel and multiplier")
            name = region["channel"]
            if not isinstance(name, str) or name not in dataset.input_channel_names:
                raise ValueError("Select a named region input")
            spec = dataset.input_channel_specs[dataset.input_channel_names.index(name)]
            if spec.source != "init" or spec.transform != "identity":
                raise ValueError("A region must be a static identity input from init")
            scale = _nonnegative(region["multiplier"])
            if scale != 1:
                entry["region"] = dict(channel=name, multiplier=scale)
        if "time" in item:
            policy = _time_policy(item["time"], len(dataset.timestep_ids) - 1)
            if len(set(policy["weights"])) > 1:
                entry["time"] = policy
    terms = [
        resolved[name]
        for name in fields
        if name in resolved and len(resolved[name]) > 1
    ]
    columns = tuple(
        dataset.input_channel_names.index(term["region"]["channel"])
        for term in terms
        if "region" in term
    )
    return SampleWeights(terms, columns, fields) if terms else None
