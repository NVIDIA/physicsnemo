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
"""Verify the timing, gradients and control semantics of learned BHP feedback."""

import copy

import pytest
import torch
from nof.data.well_scalers import well_response_eligibility
from nof.forecast import run_forecast_epoch
from wells.pressure_feedback import LearnedFeedback

from .test_forecast_wells import _model
from .test_pressure_feedback import _case, _dataset, _Field, _Head, _stats


class _PressureHead(_Head):
    """Report a trainable correction to the pressure at the well's active cell."""

    def __init__(self, phase, shift=0.0):
        super().__init__(phase)
        self.shift = torch.nn.Parameter(torch.tensor(shift))

    def forward(self, step, fields, **kwargs):
        frame = super().forward(step, fields, **kwargs)
        cells = [well["completions"][0]["cell"] for well in step["wells"]]
        bhp = fields["pressure"][cells] + self.shift
        frame.predictions = torch.cat((bhp[:, None], frame.predictions[:, 1:]), dim=1)
        return frame


def _free_case(phase):
    case = _case(phase)
    for step in case["steps"]:
        step["wells"][0]["control"]["bhp_limit"] = None
    return case


@pytest.mark.parametrize("phases", [2, 3])
@pytest.mark.parametrize("layout", ["dense", "points"])
def test_temporal_bhp_only_affects_next_field_step(phases, layout):
    """Perturb head output and future observations independently and count head calls."""
    phase = "oil_water_v1" if phases == 2 else "three_phase_v1"
    case, data = _free_case(phase), _dataset(phases, layout)

    torch.manual_seed(42)
    temporal = _model(phase)

    def evaluate(shift):
        model, head, calls = _Field(), copy.deepcopy(temporal), []

        def intervene(module, args, frame):
            report_id = args[0]["timestep_id"]
            calls.append(report_id)
            if report_id == data.timestep_ids[1]:
                frame.predictions[:, 0] += shift

        head.register_forward_hook(intervene)
        report = run_forecast_epoch(
            model,
            data,
            device="cpu",
            well_model=head,
            well_cases=lambda _: case,
            feedback=LearnedFeedback(_stats()),
        )
        assert calls == list(data.timestep_ids)
        assert report["bhp_feedback"]["accepted"] == 2
        return model.forcing, report

    inputs, baseline = evaluate(0.0)
    candidate, changed = evaluate(50.0)
    assert torch.equal(candidate[0], inputs[0])
    assert changed["by_report"][0]["field"] == baseline["by_report"][0]["field"]
    assert changed["by_report"][1]["field"] != baseline["by_report"][1]["field"]
    delta = (candidate[1] - inputs[1])[0, ..., 0, -2:].reshape(-1, 2)
    assert delta[:-1].eq(0).all()
    torch.testing.assert_close(delta[-1], torch.tensor([5.0, 0.0]))
    for step in case["steps"][1:]:
        w = step["wells"][0]
        w["responses"]["wbhp"] = 9000.0
        w["completions"][0]["fields"]["pressure"] = -100.0
    poisoned, measured = evaluate(0.0)
    for x, y in zip(inputs, poisoned, strict=True):
        assert torch.equal(x, y)
    assert measured["field"] == baseline["field"]
    assert measured["wells"]["BHP"]["mae"] != baseline["wells"]["BHP"]["mae"]


@pytest.mark.parametrize("phases", [2, 3])
def test_feedback_detaches_only_at_field_input(phases):
    """A later field loss cannot train the head; the current response loss can train both."""
    phase = "oil_water_v1" if phases == 2 else "three_phase_v1"
    case, data = _free_case(phase), _dataset(phases)
    data.mode = "train"

    class Field(_Field):
        """Expose a trainable field parameter for the feedback gradient check."""

        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs) + self.offset

    def train(weight):
        model, head = Field(), _PressureHead(phase)
        optim = torch.optim.SGD([model.offset, head.shift], lr=0.5)
        report = run_forecast_epoch(
            model,
            data,
            device="cpu",
            optimizer=optim,
            well_model=head,
            well_cases=lambda _: case,
            well_loss_weight=weight,
            feedback=LearnedFeedback(_stats()),
        )
        assert report["optimizer_updates"] == 1
        return model.offset.item(), head.shift.item()

    base, no_well_grad = train(0.0)
    joint, with_well_grad = train(1.0)
    assert no_well_grad == 0 and with_well_grad != 0
    assert base != joint


def test_learned_pressure_admission_hold_and_relocation():
    """Use declared BHP, accept shut-in pressure, and hold only a present owner's gauge."""
    phase = "oil_water_v1"
    data, case = _dataset(), _free_case(phase)
    seed, first, last = case["steps"]
    bound = LearnedFeedback(_stats()).bind(data, "sample", seed, "cpu")
    current = copy.deepcopy(first)
    well = current["wells"][0]
    well["control"].update(mode="BHP", bhp_limit=135.0)
    well["response_eligible"] = well_response_eligibility(well, phase)
    frame = _Head(phase)(current, {})
    # The declared target prevails even when a caller supplies a different estimate.
    bound.advance(current, frame)
    raw = torch.zeros(2, 1, 1)
    assert bound.augment(raw, current)[1, 0, -2:].tolist() == [3.5, 0.0]
    later = copy.deepcopy(last)
    w = later["wells"][0]
    w.update(role="injector")
    w["control"].update(kind="INJ", status="SHUT", mode="SHUT")
    w["completions"][0]["cell"] = 0
    frame = _Head(phase)(later, {})
    frame.predictions[0, 0] = 180.0
    bound.advance(later, frame)
    assert bound.augment(raw, later)[:, 0, -2:].tolist() == [[0.0, -4.0], [0.0, 0.0]]
    later["timestep_id"] += 1
    later["time_days"] += 1
    frame.time_days = later["time_days"]
    frame.valid[0] = False
    bound.advance(later, frame)
    assert bound.counts["accepted"] == 2 and bound.counts["held"] == 1
    assert bound.augment(raw, later)[0, 0, -1].item() == -4.0
    empty_step = {**later, "wells": [], "timestep_id": later["timestep_id"] + 1}
    bound.advance(empty_step, None)
    later["timestep_id"] += 2
    frame.valid[0] = True
    frame.predictions[0, 0] = 0.0
    bound.advance(later, frame)
    assert bound.counts["unavailable"] == 1
    assert bound.augment(raw, later)[:, 0, -2:].eq(0).all()


def test_learned_feedback_rejects_rate_limit_and_misaligned_frame():
    """An empirical BHP cannot decide an effective switch from a declared rate limit."""
    phase = "oil_water_v1"
    data, case = _dataset(), _case(phase)
    seed, current = case["steps"][:2]
    frame = _Head(phase)(current, {})

    def advance():
        bound = LearnedFeedback(_stats()).bind(data, "sample", seed, "cpu")
        bound.advance(current, frame)

    with pytest.raises(ValueError, match="limit switching"):
        advance()
    current["wells"][0]["control"]["bhp_limit"] = None
    frame.names = ("B",)
    with pytest.raises(ValueError, match="identit"):
        advance()
    frame.names = ("A",)
    frame.time_days += 1
    with pytest.raises(ValueError, match="identit"):
        advance()
