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
"""Guard free-running field feedback, active-cell metrics and empty well fleets."""

import copy
from types import SimpleNamespace

import pytest
import torch
from nof.forecast import run_forecast_epoch
from torch import nn


class _Dataset:
    """Supply one case with two active cells, an inactive cell and irregular reports."""

    case_names = ("sample",)
    timestep_ids = (2, 4, 9)
    input_channel_specs = (SimpleNamespace(source="time"),)
    input_std = None

    def __init__(self, targets=2, *, layout="dense", split="test", future=0):
        self.mode = split
        self.layout = layout
        self.future = future
        self.output_channel_names = ["pressure", "water", "gas"][:targets]
        self.target_channel_specs = [
            SimpleNamespace(keyword=name)
            for name in ["PRESSURE", "SWAT", "SGAS"][:targets]
        ]

    def __len__(self):
        return 1

    def load_forecast_case(self, index):
        """Return synthetic initial conditions and deliberately different future truth."""
        assert index == 0
        inputs = torch.tensor([0.0, 1.0, 3.0]).repeat(3, 1).unsqueeze(-1)
        fields = torch.ones((3, 3, len(self.target_channel_specs)))
        fields[1, 0] = 100.0
        fields[:, 1:] += self.future
        if self.layout == "points":
            return inputs[[0, 2]], fields[[0, 2]], inputs[0, :, 0]
        return (
            inputs.reshape(3, 1, 1, 3, 1),
            fields.reshape(3, 1, 1, 3, -1),
            inputs[0, :, 0],
        )

    def get_static_mask(self):
        """Return the dense active-cell mask, leaving points in their native order."""
        if self.layout == "dense":
            return torch.tensor([True, False, True]).reshape(3, 1, 1)
        return None

    def project_to_active_cells(self, values, *, batched):
        """Select exactly the same active support for dense and point tensors."""
        assert not batched
        if self.layout == "dense":
            return values[[0, 2], 0, 0]
        return values

    def restore_target_units(self, values):
        """Make it observable whether evaluation measured physical or normalized errors."""
        return 3 * values + 100


class _Operator(nn.Module):
    """Emit the previous prediction plus a trainable offset and record each input."""

    consumes_previous_state = True

    def __init__(self, increment=1.0):
        super().__init__()
        self.increment = nn.Parameter(torch.tensor(increment))
        self.seen = []

    def forward(self, inputs, *, target_times, x_branch2):
        """Let the test inspect the exact state and time entering each forecast."""
        self.seen.append((x_branch2.detach().clone(), target_times.detach().clone()))
        return x_branch2 + self.increment


@pytest.mark.parametrize("phases", [2, 3])
@pytest.mark.parametrize("layout", ["dense", "points"])
def test_seed_only_feedback_metrics_and_forecast_clock(phases, layout):
    """Check physical RMSE/MAE, active-cell counts, temporal routing and future omission."""
    dataset = _Dataset(phases, layout=layout)
    model = _Operator()
    result = run_forecast_epoch(model, dataset, device="cpu")
    assert result["forecast_report_ids"] == [4, 9]
    assert result["optimizer_updates"] == 0
    assert result["wells"] == {}
    for value in result["field"].values():
        assert value["count"] == 4
        assert value["mae"] == pytest.approx(4.5)
        assert value["rmse"] == pytest.approx((22.5) ** 0.5)
    assert result["by_report"][1]["field"]["pressure"]["mae"] == 6.0
    assert [query.item() for _, query in model.seen] == [1, 3]
    assert model.seen[1][0].flatten()[0] == 2
    if layout == "dense":
        assert torch.all(model.seen[0][0][:, 1] == 0)
        assert torch.all(model.seen[1][0][:, 1] == 0)

    changed_truth = _Operator()
    shifted = run_forecast_epoch(
        changed_truth, _Dataset(phases, layout=layout, future=100), device="cpu"
    )
    for (prior, _), (new, _) in zip(model.seen, changed_truth.seen, strict=True):
        torch.testing.assert_close(prior, new, rtol=0, atol=0)
    assert shifted["field"]["pressure"]["mae"] != result["field"]["pressure"]["mae"]
    changed_feedback = _Operator(2.0)
    run_forecast_epoch(changed_feedback, dataset, device="cpu")
    assert changed_feedback.seen[1][0].flatten()[0] == 3


class _EmptyHead(nn.Module):
    """Fail on any attempt to evaluate a head without a present well."""

    target_keys = ("wbhp", "wopr", "wwpr")
    target_names = ("BHP", "WOPR", "WWPR")

    def __init__(self):
        super().__init__()
        self.coefficient = nn.Parameter(torch.tensor(1.0))

    def forward(self, *args, **kwargs):
        raise AssertionError("A case with no wells should need no well-network call")


def _empty_case(case_id):
    """Supply the same report identities and a shifted origin for all well times."""
    return {
        "case_id": case_id,
        "steps": [
            {"time_days": day, "timestep_id": idx, "wells": []}
            for day, idx in zip((6, 7, 9), (2, 4, 9), strict=True)
        ],
    }


def test_empty_fleet_preserves_field_optimizer_update():
    """The same AdamW update must result with empty wells and with the package disabled."""
    dataset = _Dataset(split="train")
    field = _Operator()
    coupled = copy.deepcopy(field)
    head = _EmptyHead()
    options = dict(lr=0.1, weight_decay=0.5)
    off = run_forecast_epoch(
        field,
        dataset,
        device="cpu",
        optimizer=torch.optim.AdamW(field.parameters(), **options),
    )
    on = run_forecast_epoch(
        coupled,
        dataset,
        device="cpu",
        optimizer=torch.optim.AdamW(
            (*coupled.parameters(), *head.parameters()), **options
        ),
        well_model=head,
        well_cases=_empty_case,
        well_loss_weight=0.3,
    )
    torch.testing.assert_close(field.increment, coupled.increment, atol=0, rtol=0)
    assert head.coefficient.item() == 1
    assert head.coefficient.grad is None
    assert off["field_loss"] == on["field_loss"]
    assert off["field"] == on["field"]
    assert on["optimizer_updates"] == 1
    assert on["well_loss"] is None
    assert on["wells"]["BHP"] == {"count": 0, "mae": None, "rmse": None}


def test_mismatched_well_clock_and_test_optimizer_refused():
    """Reject a wrong report join or an attempted optimization on held-out data."""
    model = _Operator()
    dataset = _Dataset()
    with pytest.raises(ValueError, match="training split"):
        run_forecast_epoch(
            model,
            dataset,
            device="cpu",
            optimizer=torch.optim.SGD(model.parameters(), lr=1),
        )
    with pytest.raises(ValueError, match="grad_clip_norm"):
        run_forecast_epoch(model, dataset, device="cpu", grad_clip_norm=0)
    case = _empty_case("sample")
    case["steps"][2]["time_days"] += 1
    with pytest.raises(ValueError, match="report times differ"):
        run_forecast_epoch(
            model,
            dataset,
            device="cpu",
            well_model=_EmptyHead(),
            well_cases=lambda _: case,
        )


@pytest.mark.parametrize("targets", [2, 3])
def test_well_term_updates_field_and_head_and_only_scores_free_responses(targets):
    """At zero field error, gradients must still reach field and head via well predictions."""
    from nof.data.well_scalers import well_feature_schema, well_response_eligibility
    from wells.forecast import WellForecast

    from .test_well_scalers import _well

    phase = "oil_water_v1" if targets == 2 else "three_phase_v1"
    schema = well_feature_schema(phase)["phase_schema"]
    case = _empty_case("sample")
    for step, mode in zip(case["steps"], ["ORAT", "ORAT", "BHP"], strict=True):
        well = _well(mode=mode)
        well["response_eligible"] = well_response_eligibility(well, phase)
        step["wells"] = [well]

    class Head(nn.Module):
        """A differentiable probe for the exact physical state entering the response loss."""

        target_names = tuple(schema["target_names"])
        target_keys = tuple(schema["target_keys"])

        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(0.0))

        def forward(self, step, physical_fields, **kwargs):
            value = physical_fields["pressure"][1] + self.bias
            prediction = value.expand(1, len(self.target_names))
            return WellForecast(
                ("W",),
                prediction,
                torch.ones(1, dtype=torch.bool),
                step["time_days"],
                phase,
                self.target_names,
                self.target_keys,
                torch.ones(len(self.target_keys)),
            )

    model, head = _Operator(0.0), Head()
    assert run_forecast_epoch(model, _Dataset(targets), device="cpu")["field_loss"] == 0
    args = dict(
        device="cpu", well_model=head, well_cases=lambda _: case, well_loss_weight=1
    )
    results = run_forecast_epoch(model, _Dataset(targets), **args)
    assert results["by_case_well"]["sample"]["W"] == results["wells"]
    assert results["wells"]["BHP"]["count"] == 1
    assert results["wells"]["WOPR"]["count"] == 1
    assert results["wells"]["WWPR"]["count"] == 2
    assert results["well_loss"] > 0
    optimizer = torch.optim.SGD([model.increment, head.bias], lr=0.1)
    run_forecast_epoch(
        model,
        _Dataset(targets, split="train"),
        optimizer=optimizer,
        grad_clip_norm=1.0,
        **args,
    )
    assert model.increment.item() != 0
    assert head.bias.item() != 0
