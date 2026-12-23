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
"""Route detached bottom-hole pressures to the field operator's inputs."""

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


def completion_gauges(step, owners):
    """Return physical producer/injector pressures for each scheduled owner."""
    values = {}
    for well in step["wells"]:
        name = well["name"]
        if name in values:
            raise ValueError("Expected unique well names in a pressure report")
        value = well["responses"].get("wbhp")
        if value is None:
            value = 0.0
        if not math.isfinite(value):
            raise ValueError("Completion BHP must be finite or missing")
        values[name] = (
            (value, 0.0) if _declared_role(well) == "producer" else (0.0, value)
        )
    return [values.get(name, (0.0, 0.0)) for name in owners]


class _PressureFeedback:
    """Share training-set gauge normalization and binding to each case's active cells."""

    def __init__(self, role_stats, scaling_policy):
        if scaling_policy not in {"observed_role", "completion_raster"}:
            raise ValueError("Unknown BHP scaling policy")
        self.scaling_policy = scaling_policy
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

    def _bind(self, dataset, seed, propose, support):
        ijk = dataset.grid.logical_indices if dataset.layout == "dense" else None
        return _CasePressures(
            propose, self.scaling, dataset.grid.num_active, ijk, seed, support
        )


class AnalyticFeedback(_PressureFeedback):
    """Bind immutable per-role scaling, a physical solver and a case-static reader."""

    source = "analytic"

    def __init__(
        self,
        solver: Callable,
        role_stats: Mapping,
        load_case_static: Callable,
        *,
        scaling_policy="observed_role",
    ):
        super().__init__(role_stats, scaling_policy)
        self.solver = solver
        self.load_case_static = load_case_static

    def bind(self, dataset, case_id, seed_step, device):
        """Start a new held-pressure history from the case's initial observed gauge."""
        material = dict(self.load_case_static(case_id))
        support = (
            material.pop("completion_rows")
            if self.scaling_policy == "completion_raster"
            else None
        )
        static = self.solver.bind_case(material, dataset.grid.num_active, device)

        def propose(step, fields):
            detached = {k: v.detach() for k, v in fields.items()}
            return self.solver(_solver_inputs(step), detached, static)

        return self._bind(dataset, seed_step, propose, support)


class LearnedFeedback(_PressureFeedback):
    """Feed the temporal head's physical BHP into the next field forecast."""

    source = "learned"

    def __init__(
        self,
        role_stats: Mapping,
        load_case_support=None,
        *,
        scaling_policy="observed_role",
    ):
        super().__init__(role_stats, scaling_policy)
        if scaling_policy == "completion_raster" and not callable(load_case_support):
            raise ValueError(
                "Completion-raster BHP feedback requires prepared case support"
            )
        self.load_case_support = load_case_support

    def bind(self, dataset, case_id, seed_step, device):
        """Seed a case from the origin gauge and its declared completion support."""
        support = (
            self.load_case_support(case_id)
            if self.scaling_policy == "completion_raster"
            else None
        )
        return self._bind(dataset, seed_step, _learned_pressure, support)


def _learned_pressure(step, frame):
    """Admit current physical BHP using predicted inputs and declared controls only."""
    wells = step["wells"]
    if (
        frame is None
        or frame.names != tuple(w["name"] for w in wells)
        or frame.time_days != step["time_days"]
    ):
        raise ValueError("Learned BHP forecast and feedback report identities differ")
    if (
        frame.target_keys.count("wbhp") != 1
        or frame.predictions.shape != (len(wells), len(frame.target_keys))
        or frame.valid.shape != (len(wells),)
        or frame.valid.dtype != torch.bool
    ):
        raise ValueError(
            "Learned feedback requires one identified BHP and validity flag per well"
        )
    pressure = frame.predictions[:, frame.target_keys.index("wbhp")].detach()
    prescribed = []
    for well in wells:
        _declared_role(well)
        control = well["control"]
        flowing = (
            well["completions"]
            and control["status"] == "OPEN"
            and control["mode"] not in {"NONE", "SHUT"}
        )
        limit = control.get("bhp_limit")
        target = 0.0
        if flowing and control["mode"] == "BHP":
            if limit is None or not math.isfinite(limit) or limit <= 0:
                raise ValueError(
                    "Learned feedback requires a finite positive prescribed BHP"
                )
            target = limit
        elif flowing and limit is not None:
            raise ValueError(
                "Learned feedback does not support BHP limit switching on rate controls"
            )
        prescribed.append(target)
    if any(prescribed):
        targets = pressure.new_tensor(prescribed)
        pressure = torch.where(targets > 0, targets, pressure)
    return pressure, frame.valid & (pressure > 0)


class _CasePressures:
    """Maintain the latest accepted gauge on each currently present well identity."""

    def __init__(self, propose, scaling, active, ijk, seed, support):
        self.propose = propose
        self.scaling = scaling
        self.active = active
        self.ijk = ijk
        self.report_id = seed["timestep_id"]
        self.seed_support = support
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
        limit = torch.finfo(forcing.dtype).max

        def normalize(value, column):
            mean, std, _ = self.scaling[column]
            result = (value - mean) / std
            if not -limit <= result <= limit:
                raise ValueError(
                    f"Normalized BHP feedback exceeds the range of {forcing.dtype} "
                    f"at report {self.report_id}. Check the training gauge scales "
                    "or use a wider field input dtype."
                )
            return result

        if self.seed_support is not None:
            support = self.seed_support
            if support and any(row[2] == 0 for row in self.scaling):
                raise ValueError("No training completion entries for pressure scaling")
            cells = [cell for rows in support.values() for cell in rows]
            if len(set(cells)) != len(cells) or any(
                type(i) is not int or not 0 <= i < self.active for i in cells
            ):
                raise ValueError("Expected unique, active declared BHP completion rows")
            if cells:
                raw = completion_gauges(step, support)
                values = []
                for rows, pair in zip(support.values(), raw, strict=True):
                    if rows:
                        scaled = tuple(normalize(v, c) for c, v in enumerate(pair))
                        values.extend([scaled] * len(rows))
                position = (
                    (cells,)
                    if self.ijk is None
                    else tuple(self.ijk[cells].T.to(planes.device).unbind())
                )
                planes[(*position, 0, slice(None))] = planes.new_tensor(values)
            return torch.cat((forcing, planes), dim=-1)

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
            values = [normalize(v, c) for (_, c), v in entries.items()]
            if self.ijk is None:
                position = (list(rows),)
            else:
                position = tuple(
                    self.ijk[list(rows)].T.to(device=planes.device).unbind()
                )
            planes[(*position, 0, list(columns))] = planes.new_tensor(values)
        return torch.cat((forcing, planes), dim=-1)

    @torch.no_grad()
    def advance(self, step, prediction):
        """Accept this report's pressure or hold a present well's previous gauge."""
        if step["timestep_id"] <= self.report_id:
            raise ValueError(
                "Pressure feedback reports must advance in chronological order"
            )
        wells = step["wells"]
        if not wells:
            self.values.clear()
            self.report_id = step["timestep_id"]
            self.seed_support = None
            return
        if len({w["name"] for w in wells}) != len(wells):
            raise ValueError("Well names must be unique within a feedback report")
        pressure, accepted = self.propose(step, prediction)
        if (
            pressure.shape != (len(wells),)
            or accepted.shape != pressure.shape
            or accepted.dtype != torch.bool
        ):
            raise ValueError(
                "Feedback must supply one pressure and acceptance flag per well"
            )
        values = {}
        for well, candidate, accept in zip(
            wells, pressure.tolist(), accepted.tolist(), strict=True
        ):
            name = well["name"]
            connected = bool(well["completions"])
            # The pressure source owns the control-specific admission policy, including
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
        self.report_id = step["timestep_id"]
        self.seed_support = None
