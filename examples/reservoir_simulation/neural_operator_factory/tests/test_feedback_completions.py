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

"""Check declared per-completion hydraulic routing and schedule edges."""

import pytest
from nof.data.well_schedule import apply_completion_schedule


def _report(day):
    return {
        "time_days": day,
        "wells": [
            {
                "name": "P",
                "head_ij": [0, 0],
                "completions": [
                    {"ijk": [0, 0, 0], "open": False},
                    {"ijk": [0, 0, 1], "open": True},
                ],
            }
        ],
    }


def _event(day, keyword, row):
    return {"time_days": day, "keyword": keyword, "records": [row]}


def test_selective_shut_reopen_obeys_interval_ending_at_report():
    """Apply shut and reopen events only to the intervals they govern."""
    steps = [_report(day) for day in (0.0, 1.0, 2.0, 3.0)]
    events = [
        _event(0, "COMPDAT", ["P", None, None, "1", "2", "OPEN"]),
        _event(1, "WELOPEN", ["P", "SHUT", "1", "1", "2"]),
        _event(2, "COMPDAT", ["P", "1", "1", "2", "2", "OPEN"]),
        _event(3, "COMPDAT", ["P", "1", "1", "1", "2", "AUTO"]),
    ]
    apply_completion_schedule(steps, events)
    flags = [
        [c.get("declared_open", True) for c in s["wells"][0]["completions"]]
        for s in steps
    ]
    assert flags == [[True, True], [True, True], [True, False], [True, True]]
    assert all(s["wells"][0]["completions"][0]["open"] is False for s in steps)


def test_default_compdat_uses_declared_wellhead_when_connection_changes():
    """Resolve default completion coordinates against the declared wellhead."""
    steps = [_report(0), _report(1)]
    apply_completion_schedule(
        steps,
        [
            _event(0, "WELSPECS", ["P", "G", "1", "1"]),
            _event(0, "COMPDAT", ["P", "0", None, "1", "1", "SHUT"]),
        ],
    )
    for step in steps:
        first, second = step["wells"][0]["completions"]
        assert first["declared_open"] is False
        assert second.get("declared_open", True) is True


@pytest.mark.parametrize(
    "event",
    [
        _event(0, "COMPDAT", ["P", "1", "1", "1", "2", "AUTO"]),
        _event(0, "WELOPEN", ["P", "SHUT", None, None, None, "1", "2"]),
        _event(0, "COMPDAT", ["P*", "1", "1", "1", "2", "SHUT"]),
    ],
)
def test_unsupported_connection_semantics_fail_explicitly(event):
    """Reject automatic states and unsupported connection selectors."""
    with pytest.raises(ValueError, match="analytic.*completion"):
        apply_completion_schedule([_report(0), _report(1)], [event])


def test_declared_shut_connection_excluded_from_pressure_solve():
    """A closed, high-pressure cell must not raise an open producer's BHP."""
    from wells.analytic import AnalyticBHP
    from wells.pressure_feedback import _solver_inputs

    from .analytic_fixture import fluid_spec
    from .test_analytic_bhp import _inputs, _well

    phase = "oil_water_v1"
    solver = AnalyticBHP(fluid_spec(phase), phase_profile=phase)
    fields, static = _inputs(phase)
    well = _well("P", "ORAT", 15)
    well["role"] = "producer"
    c = well["completions"][0]
    c["ijk"] = [0, 0, 0]
    well["completions"].append({**c, "cell": 1, "ijk": [0, 0, 1]})
    step = {"time_days": 0, "timestep_id": 0, "wells": [well]}
    before, _ = solver(_solver_inputs(step), fields, static)
    apply_completion_schedule(
        [step], [_event(0, "WELOPEN", ["P", "SHUT", "1", "1", "2"])]
    )
    after, accepted = solver(_solver_inputs(step), fields, static)
    assert accepted.item() and before.item() == pytest.approx(205.0)
    assert after.item() == pytest.approx(190.0)
