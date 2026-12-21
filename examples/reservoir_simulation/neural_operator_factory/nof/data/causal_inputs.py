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

"""Availability checks shared by field-only preflight and runtime loading."""

from __future__ import annotations

import torch

from nof.data.prepared_case import PreparedReservoirCase, _report_feature


def field_only_input_issues(case: PreparedReservoirCase) -> list[str]:
    """Refuse prepared inputs without a forecast-time availability witness."""
    issues = []
    for channel_index, channel in enumerate(case.input_channels):
        values = case.inputs[..., channel_index]
        if channel.source == "restart":
            issues.append(
                f"restart input {channel.name!r} ({channel.keyword}) has no "
                "per-channel availability/substitution witness"
            )
        elif channel.source in {"init", "grid"}:
            expected = values[:, :1].expand_as(values)
            if not torch.equal(values, expected):
                issues.append(
                    f"{channel.source.upper()} input {channel.name!r} varies by report"
                )
        elif channel.source in {"time", "report"}:
            if channel.transform not in {"identity", "scale"}:
                issues.append(
                    f"time input {channel.name!r} must be an identity or scaled clock"
                )
                continue
            clock = torch.from_numpy(
                _report_feature(case.time_values.cpu().numpy(), channel)
            ).to(values)
            if not torch.equal(values, clock[None, :].expand_as(values)):
                issues.append(
                    f"{channel.source} input {channel.name!r} differs from "
                    "recorded report times"
                )
    return issues
