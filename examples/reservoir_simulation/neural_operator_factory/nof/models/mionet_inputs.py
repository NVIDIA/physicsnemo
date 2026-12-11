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

"""Resolve independent MIONet branches against a prepared reservoir's field order."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby

import torch
from torch import Tensor


@dataclass(frozen=True)
class MIONetInputs:
    """Ordered names and positions in the combined forcing and previous-state layout."""

    channels: tuple[tuple[str, ...], tuple[str, ...]]
    indices: tuple[tuple[int, ...], tuple[int, ...]]
    forcing_width: int
    state_width: int

    def select(self, forcing: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Route one causal report to each branch, preserving batch and cell order."""
        if (
            forcing.ndim == 0
            or state.ndim == 0
            or forcing.shape[:-1] != state.shape[:-1]
            or forcing.shape[-1] != self.forcing_width
            or state.shape[-1] != self.state_width
            or forcing.device != state.device
            or forcing.dtype != state.dtype
        ):
            raise ValueError(
                "MIONet forcing and previous state must match their bound layout"
            )

        def select_branch(indices: tuple[int, ...]) -> Tensor:
            parts = []
            for is_state, run in groupby(
                indices, key=lambda i: i >= self.forcing_width
            ):
                values = state if is_state else forcing
                offset = self.forcing_width if is_state else 0
                positions = tuple(i - offset for i in run)
                start = positions[0]
                if positions == tuple(range(start, start + len(positions))):
                    # Contiguous groups, including the default whole fields, need only a view.
                    parts.append(values.narrow(-1, start, len(positions)))
                else:
                    parts.append(values[..., positions])
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        first, second = self.indices
        return select_branch(first), select_branch(second)


def resolve_branch_channels(
    arch: Mapping,
    branches: Sequence[str],
    forcing_names: Sequence[str],
    target_names: Sequence[str],
) -> tuple[tuple[tuple[str, ...], tuple[int, ...]], ...]:
    """Expand each selector in place using manifest order and qualify its input source.

    A ``forcing:`` name identifies a prepared input or enabled feedback raster.
    A ``state:`` name identifies an output supplied at the previous forecast report.
    The wildcard ``*`` selects all names within one group in their original order.
    """
    sources = {"forcing": tuple(forcing_names), "state": tuple(target_names)}
    for source, names in sources.items():
        if any(
            not isinstance(name, str) or not name or name == "*" for name in names
        ) or len(set(names)) != len(names):
            raise ValueError(
                f"Prepared {source} channel names must be distinct, nonempty and cannot be '*'"
            )
    index = {
        name: i
        for i, name in enumerate(
            f"{source}:{name}" for source, names in sources.items() for name in names
        )
    }

    def resolve(branch: str) -> tuple[str, ...]:
        settings = arch.get(branch)
        selectors = settings.get("inputs") if isinstance(settings, Mapping) else None
        if (
            not isinstance(selectors, Sequence)
            or isinstance(selectors, str)
            or not selectors
        ):
            raise ValueError(
                f"{branch}.inputs must be a nonempty ordered list of channel selectors"
            )
        result = []
        for selector in selectors:
            if not isinstance(selector, str):
                raise ValueError(
                    f"{branch}.inputs needs a forcing:<name> or state:<name> selector"
                )
            group, _, name = selector.partition(":")
            if group not in sources or not name:
                raise ValueError(
                    f"{branch}.inputs has unknown selector {selector!r}; use forcing:<name> or state:<name>"
                )
            expanded = (
                [f"{group}:{item}" for item in sources[group]]
                if name == "*"
                else [selector]
            )
            for qualified in expanded:
                if qualified not in index:
                    raise ValueError(
                        f"{branch}.inputs has unknown channel {qualified!r}"
                    )
                if qualified in result:
                    raise ValueError(
                        f"{branch}.inputs has duplicate channel {qualified!r}"
                    )
                result.append(qualified)
        if not result:
            raise ValueError(f"{branch}.inputs selected no channels")
        return tuple(result)

    channels = [resolve(branch) for branch in branches]
    if not any(ch.startswith("state:") for names in channels for ch in names):
        raise ValueError(
            "Free-running forecasting requires a previous state channel in at least one branch"
        )
    return tuple((names, tuple(index[ch] for ch in names)) for names in channels)


def resolve_mionet_inputs(
    arch: Mapping,
    forcing_names: Sequence[str],
    target_names: Sequence[str],
) -> MIONetInputs:
    """Bind the two spatial branches to ordered causal input channels."""
    first, second = resolve_branch_channels(
        arch, ("branch1", "branch2"), forcing_names, target_names
    )
    return MIONetInputs(
        (first[0], second[0]),
        (first[1], second[1]),
        len(forcing_names),
        len(target_names),
    )
