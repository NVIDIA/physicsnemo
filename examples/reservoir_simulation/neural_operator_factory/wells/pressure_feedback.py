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
"""Route detached analytic bottom-hole pressures to the field operator's inputs."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping

import torch

CHANNELS = ("WBHP_PRD", "WBHP_INJ")
_ROLES = {"producer": 0, "injector": 1}


def _declared_role(well):
    """Check that the completion owner is consistent with the scheduled role."""
    mode = well["control"]["kind"]
    role = {"PRD": "producer", "INJ": "injector"}.get(mode)
    if role is None or well["role"] != role:
        raise ValueError(
            f"Unknown or inconsistent feedback well role for {well['name']}"
        )
    return role


def _solver_inputs(step):
    """Provide only forecast-time connection and declared-control metadata to the solve."""
    wells = []
    for well in step["wells"]:
        control = well["control"]
        row = {
            "name": well["name"],
            "role": _declared_role(well),
            "inj_phase": control.get("inj_phase"),
            "datum_depth": well["datum_depth"],
            "control": control,
        }
        row["completions"] = [
            {
                "cell": c["cell"],
                "cf": c["cf"],
                "depth": c["depth"],
                "declared_open": c.get("declared_open", True),
            }
            for c in well["completions"]
        ]
        wells.append(row)
    return {
        "timestep_id": step["timestep_id"],
        "time_days": step["time_days"],
        "wells": wells,
    }


class AnalyticFeedback:
    """Bind immutable per-role scaling, a physical solver and a case-static reader."""

    def __init__(
        self, solver: Callable, role_stats: Mapping, load_case_static: Callable
    ):
        self.solver = solver
        self.load_case_static = load_case_static
        if set(role_stats) != set(CHANNELS):
            raise ValueError(f"Expected feedback scaling for {CHANNELS}")
        scaling = []
        for name in CHANNELS:
            item = role_stats[name]
            mean, std, count = item["mean"], item["std"], item["count"]
            if (
                not math.isfinite(mean)
                or not math.isfinite(std)
                or std <= 0
                or type(count) is not int
                or count < 0
            ):
                raise ValueError(f"Invalid training feedback scaling for {name}")
            scaling.append((mean, std, count))
        self.scaling = tuple(scaling)

    def bind(self, dataset, case_id, seed_step, device):
        """Start a new held-pressure history from the case's initial observed gauge."""
        active = dataset.grid.num_active
        static = self.solver.bind_case(self.load_case_static(case_id), active, device)
        ijk = dataset.grid.logical_indices if dataset.layout == "dense" else None
        return _CasePressures(self.solver, self.scaling, active, ijk, static, seed_step)


class _CasePressures:
    """Maintain the latest accepted gauge on each currently present well identity."""

    def __init__(self, solver, scaling, active, ijk, static, seed):
        self.solver = solver
        self.scaling = scaling
        self.active = active
        self.ijk = ijk
        self.static = static
        self.report_id = seed["timestep_id"]
        self.counts = Counter(
            dict.fromkeys(
                (
                    "seeded",
                    "well_reports",
                    "with_completions",
                    "accepted",
                    "held",
                    "unavailable",
                    "refused",
                ),
                0,
            )
        )
        self.values = {}
        wells = seed["wells"]
        if len({w["name"] for w in wells}) != len(wells):
            raise ValueError(
                "Well names must be unique within the feedback seed report"
            )
        connected = False
        for well in wells:
            if not well["completions"]:
                continue
            connected = True
            value = well["responses"].get("wbhp")
            if value is not None and math.isfinite(value) and value > 0:
                self.values[well["name"]] = float(value)
        if connected and not self.values:
            raise ValueError(
                "No positive seed BHP for any connected well at the forecast origin"
            )
        self.counts["seeded"] = len(self.values)

    def augment(self, forcing, step):
        """Append normalized producer/injector gauges on the last report's active support."""
        if step["timestep_id"] != self.report_id or forcing.shape[-2] != 1:
            raise ValueError(
                "Feedback must use the previous field report and its completion geometry"
            )
        # Use freshly zeroed planes: missing gauges and all off-support cells stay
        # at the exact normalized sentinel, including when a well changes role.
        planes = forcing.new_zeros((*forcing.shape[:-1], len(CHANNELS)))
        entries = {}
        for well in step["wells"]:
            role = _declared_role(well)
            column = _ROLES[role]
            value = self.values.get(well["name"])
            for completion in well["completions"]:
                row = completion["cell"]
                if type(row) is not int or not 0 <= row < self.active:
                    raise ValueError(
                        f"Feedback completion outside active field rows: {row}"
                    )
                if value is None:
                    continue
                if self.scaling[column][2] == 0:
                    raise ValueError(
                        f"No training BHP observations to scale {CHANNELS[column]}"
                    )
                key = (row, column)
                if key in entries and entries[key] != value:
                    raise ValueError(
                        "Distinct well pressures collide in one feedback channel cell"
                    )
                entries[key] = value
        if entries:
            rows, columns = zip(*entries)
            values = [
                (v - self.scaling[c][0]) / self.scaling[c][1]
                for (_, c), v in entries.items()
            ]
            limit = torch.finfo(forcing.dtype).max
            if not all(abs(value) <= limit for value in values):
                raise ValueError(
                    f"Normalized BHP feedback exceeds the range of {forcing.dtype} "
                    f"at report {self.report_id}. Check the training gauge scales "
                    "or use a wider field input dtype."
                )
            if self.ijk is None:
                position = (list(rows),)
            else:
                position = tuple(
                    self.ijk[list(rows)].T.to(device=planes.device).unbind()
                )
            planes[(*position, 0, list(columns))] = planes.new_tensor(values)
        return torch.cat((forcing, planes), dim=-1)

    @torch.no_grad()
    def advance(self, step, physical_fields):
        """Solve at this report and hold an earlier accepted value only for present wells."""
        if step["timestep_id"] <= self.report_id:
            raise ValueError(
                "Analytic feedback reports must advance in chronological order"
            )
        self.report_id = step["timestep_id"]
        wells = step["wells"]
        if not wells:
            self.values.clear()
            return
        if len({w["name"] for w in wells}) != len(wells):
            raise ValueError("Well names must be unique within a feedback report")
        provided = _solver_inputs(step)
        fields = {k: v.detach() for k, v in physical_fields.items()}
        pressure, accepted = self.solver(provided, fields, self.static)
        if (
            pressure.shape != (len(wells),)
            or accepted.shape != pressure.shape
            or accepted.dtype != torch.bool
        ):
            raise ValueError(
                "The analytic solver must return one pressure and acceptance flag per well"
            )
        values = {}
        for well, candidate, accept in zip(
            wells, pressure.tolist(), accepted.tolist(), strict=True
        ):
            name = well["name"]
            connected = bool(well["completions"])
            # The solver owns the control-specific admission policy, including
            # the signed-pressure convention of the legacy control profile.
            valid = accept and connected and math.isfinite(candidate)
            self.counts["well_reports"] += 1
            self.counts["with_completions"] += int(connected)
            self.counts["refused"] += int(connected and not valid)
            if valid:
                values[name] = candidate
                self.counts["accepted"] += 1
            elif name in self.values:
                values[name] = self.values[name]
                self.counts["held"] += 1
            else:
                self.counts["unavailable"] += 1
        self.values = values
