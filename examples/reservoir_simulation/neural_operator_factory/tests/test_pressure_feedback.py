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
"""Test case-local closed-loop BHP forcing on active cells and logical field grids."""

import copy
from types import SimpleNamespace

import pytest
import torch
from nof.data.well_scalers import well_feature_schema, well_response_eligibility
from nof.forecast import run_forecast_epoch
from wells.forecast import WellForecast
from wells.pressure_feedback import AnalyticFeedback

from .test_forecast import _Dataset, _empty_case
from .test_well_scalers import _well


def _stats():
    """Use different scales so swapping the two BHP planes changes the expected answer."""
    return {
        "WBHP_PRD": {"mean": 100.0, "std": 10.0, "count": 3},
        "WBHP_INJ": {"mean": 200.0, "std": 5.0, "count": 3},
    }


def _dataset(phase=2, layout="points"):
    """Leave a hole between the two active cells in the logical grid."""
    dataset = _Dataset(phase, layout=layout)
    dataset.grid = SimpleNamespace(
        num_active=2, logical_indices=torch.tensor([[0, 0, 0], [2, 0, 0]])
    )
    return dataset


def _case(phase):
    """Prepare a causal control and separately measured physical outcome at each step."""
    data = _empty_case("sample")
    for step in data["steps"]:
        well = _well()
        well["name"] = "A"
        well["responses"]["wbhp"] = 120.0
        well["response_eligible"] = well_response_eligibility(well, phase)
        step["wells"] = [well]
    return data


def _solver(value=140.0, accept=True):
    """Audit the numerical solver's inputs and produce one known pressure per well."""

    def solve(step, fields, static):
        assert not torch.is_grad_enabled()
        assert all(not variable.requires_grad for variable in fields.values())
        assert torch.equal(static["PVTNUM"], torch.ones(2))
        for well in step["wells"]:
            assert (
                not {
                    "responses",
                    "response_eligible",
                    "active_control",
                    "observed_status",
                }
                & well.keys()
            )
            for c in well["completions"]:
                assert "fields" not in c and "open" not in c
                assert c["declared_open"]
        n = len(step["wells"])
        return torch.full((n,), value), torch.full((n,), accept)

    solve.bind_case = lambda data, n, device: {
        k: torch.as_tensor(v, device=device) for k, v in data.items()
    }
    return solve


def _feedback(solver):
    return AnalyticFeedback(solver, _stats(), lambda _: {"PVTNUM": [1, 1]})


class _Field(torch.nn.Module):
    """Respond to both gauge channels, recording the exact forcing given to each lead."""

    consumes_previous_state = True

    def __init__(self):
        super().__init__()
        self.forcing = []

    def forward(self, inputs, *, target_times, x_branch2):
        self.forcing.append(inputs.detach().clone())
        return x_branch2 + inputs[..., -2:].sum(dim=-1, keepdim=True) * 0.1


class _Head(torch.nn.Module):
    """Report a deliberately distinct learned BHP, independently of analytic feedback."""

    def __init__(self, phase, reported_bhp=88.0):
        super().__init__()
        self.phase = phase
        self.reported_bhp = reported_bhp
        schema = well_feature_schema(phase)["phase_schema"]
        self.target_keys, self.target_names = (
            tuple(schema["target_keys"]),
            tuple(schema["target_names"]),
        )

    def forward(self, step, fields, **kwargs):
        predictions = torch.full((len(step["wells"]), len(self.target_keys)), 88.0)
        predictions[:, self.target_names.index("BHP")] = self.reported_bhp
        return WellForecast(
            tuple(w["name"] for w in step["wells"]),
            predictions,
            torch.ones(len(step["wells"]), dtype=torch.bool),
            step["time_days"],
            self.phase,
            self.target_names,
            self.target_keys,
            torch.ones(len(self.target_keys)),
        )


@pytest.mark.parametrize("layout", ["dense", "points"])
@pytest.mark.parametrize("phases", [2, 3])
def test_origin_only_measurements_and_independent_reported_bhp(layout, phases):
    """Perturb a solver and future WBHP independently and observe only their proper consumers."""
    phase = "oil_water_v1" if phases == 2 else "three_phase_v1"
    dataset, case = _dataset(phases, layout), _case(phase)

    def evaluate(solver, reported_bhp=88.0):
        field = _Field()
        result = run_forecast_epoch(
            field,
            dataset,
            device="cpu",
            well_model=_Head(phase, reported_bhp),
            well_cases=lambda _: case,
            feedback=_feedback(solver),
        )
        return result, field.forcing

    result, forcing = evaluate(_solver())
    assert result["wells"]["BHP"]["mae"] == 32.0
    changed_head, same_forcing = evaluate(_solver(), reported_bhp=115.0)
    assert changed_head["wells"]["BHP"]["mae"] == 5.0
    assert changed_head["field"] == result["field"]
    for original, later in zip(forcing, same_forcing, strict=True):
        assert torch.equal(original, later)
    assert result["bhp_feedback"]["seeded"] == 1
    assert result["bhp_feedback"]["accepted"] == 2
    for inputs, expected in zip(forcing, [2.0, 4.0], strict=True):
        planes = inputs[0, ..., 0, -2:].reshape(-1, 2)
        assert planes[:-1].eq(0).all()
        assert planes[-1].tolist() == [expected, 0.0]
    case["steps"][1]["wells"][0]["responses"]["wbhp"] = 9999
    # The observed connection status may change response coverage but is never solver input.
    well = case["steps"][1]["wells"][0]
    well["completions"][0]["open"] = False
    well["response_eligible"] = well_response_eligibility(well, phase)
    changed_truth, same_forcing = evaluate(_solver())
    for original, later in zip(forcing, same_forcing, strict=True):
        assert torch.equal(original, later)
    assert changed_truth["field"] == result["field"]
    assert changed_truth["wells"]["BHP"]["count"] == 1
    changed_solve, changed_forcing = evaluate(_solver(value=180.0))
    assert torch.equal(forcing[0], changed_forcing[0])
    assert not torch.equal(forcing[1], changed_forcing[1])
    assert changed_solve["field"] != result["field"]


def test_hold_role_change_absence_and_no_input_mutation():
    """A refused gauge follows its owner's current connections, and disappearance drops history."""
    dataset = _dataset()
    steps = _case("oil_water_v1")["steps"]
    feedback = _feedback(_solver(float("nan"), False)).bind(
        dataset, "a", steps[0], "cpu"
    )
    current = copy.deepcopy(steps[1])
    well = current["wells"][0]
    well["role"], well["control"]["kind"] = "injector", "INJ"
    well["completions"][0]["cell"] = 0
    fields = {"pressure": torch.ones(2, requires_grad=True)}
    raw = torch.zeros(2, 1, 2, requires_grad=True)
    feedback.advance(current, fields)
    inputs = feedback.augment(raw, current)
    assert inputs[:, 0, -2:].tolist() == [[0.0, -16.0], [0.0, 0.0]]
    assert feedback.counts["held"] == feedback.counts["refused"] == 1
    assert raw.detach().eq(0).all()
    inputs.sum().backward()
    assert fields["pressure"].grad is None and raw.grad.eq(1).all()
    feedback.advance({"timestep_id": 8, "time_days": 8, "wells": []}, fields)
    feedback.advance(steps[2], fields)
    assert feedback.counts["unavailable"] == 1
    assert feedback.augment(raw, steps[2])[:, 0, -2:].eq(0).all()


def test_ambiguous_scatter_missing_seed_and_unfitted_roles_refused():
    """Surface conflicting gauge values and uncalibrated roles explicitly."""
    dataset = _dataset()
    seed = _case("oil_water_v1")["steps"][0]
    second = copy.deepcopy(seed["wells"][0])
    second["name"] = "B"
    second["responses"]["wbhp"] = 130
    seed["wells"].append(second)
    raw = torch.zeros(2, 1, 1)
    feedback = _feedback(_solver()).bind(dataset, "a", seed, "cpu")
    with pytest.raises(ValueError, match="collide"):
        feedback.augment(raw, seed)
    seed["wells"].pop()
    scaling = _stats()
    scaling["WBHP_PRD"].update(count=0, mean=0, std=1)
    feedback = AnalyticFeedback(_solver(), scaling, lambda _: {}).bind(
        dataset, "a", seed, "cpu"
    )
    with pytest.raises(ValueError, match="No training BHP"):
        feedback.augment(raw, seed)
    seed["wells"][0]["responses"]["wbhp"] = None
    with pytest.raises(ValueError, match="No positive seed BHP"):
        _feedback(_solver()).bind(dataset, "a", seed, "cpu")


@pytest.mark.parametrize("seed_days", [None, 17.0, -1.0, float("nan")])
def test_seed_interval_uses_declared_elapsed_days(seed_days):
    """Preserve the first report's elapsed time when the simulator supplies it."""
    phase = "oil_water_v1"
    case, head = _case(phase), _Head(phase)
    if seed_days is not None:
        case["steps"][0]["delta_time_days"] = seed_days
    observed = []
    head.register_forward_pre_hook(
        lambda module, args, kwargs: observed.append(kwargs["delta_time_days"]),
        with_kwargs=True,
    )

    def evaluate():
        return run_forecast_epoch(
            _Field(),
            _dataset(),
            device="cpu",
            well_model=head,
            well_cases=lambda _: case,
            feedback=_feedback(_solver()),
        )

    if seed_days is not None and not 0 <= seed_days:
        with pytest.raises(ValueError, match="initial well reporting interval"):
            evaluate()
        assert observed == []
    else:
        evaluate()
        times = [s["time_days"] for s in case["steps"]]
        assert observed == [seed_days or 0.0, times[1] - times[0], times[2] - times[1]]


@pytest.mark.parametrize("layout", ["dense", "points"])
def test_normalized_pressure_must_fit_the_field_input(layout):
    """Check that the next field input can represent a finite analytic gauge."""
    dataset = _dataset(layout=layout)
    seed, next_step, _ = _case("oil_water_v1")["steps"]
    stats = _stats()
    stats["WBHP_PRD"].update(mean=120.0, std=0.0001)
    feedback = AnalyticFeedback(
        _solver(130.0), stats, lambda _: {"PVTNUM": [1, 1]}
    ).bind(dataset, "sample", seed, "cpu")
    inputs, _, _ = dataset.load_forecast_case(0)
    forcing = inputs[..., :1, :]
    assert feedback.augment(forcing.half(), seed)[..., -2:].eq(0).all()
    feedback.advance(next_step, {"pressure": torch.ones(2)})

    # A ten-bar change normalizes to 100,000 with this training scale.
    assert feedback.augment(forcing, next_step)[..., -2].max().item() == 100_000
    with pytest.raises(ValueError, match="Normalized BHP.*torch.float16"):
        feedback.augment(forcing.half(), next_step)


@pytest.mark.parametrize("layout", ["dense", "points"])
@pytest.mark.parametrize("std", [2.0, 0.0001])
def test_completion_seed_pressure_range(layout, std):
    """Normalize the physical seed and check its range before casting to the field dtype."""
    dataset = _dataset(layout=layout)
    seed = _case("oil_water_v1")["steps"][0]
    seed["wells"][0]["responses"]["wbhp"] = 70_000.0
    stats = _stats()
    stats["WBHP_PRD"].update(mean=69_990.0, std=std)
    feedback = AnalyticFeedback(
        _solver(),
        stats,
        lambda _: {"completion_rows": {"A": [1]}},
        scaling_policy="completion_raster",
    ).bind(dataset, "sample", seed, "cpu")
    inputs, _, _ = dataset.load_forecast_case(0)
    forcing = inputs[..., :1, :]
    expected = 10.0 / std
    assert feedback.augment(forcing, seed)[..., -2].max().item() == expected
    if std == 2.0:
        assert feedback.augment(forcing.half(), seed)[..., -2].max().item() == expected
    else:
        with pytest.raises(ValueError, match="Normalized BHP.*torch.float16"):
            feedback.augment(forcing.half(), seed)
