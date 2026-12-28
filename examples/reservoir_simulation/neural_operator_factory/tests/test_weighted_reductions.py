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


"""Reference calculations for the normalized field objective."""

from types import SimpleNamespace

import pytest
import torch
from nof.data.prepared_case import FieldChannel
from nof.forecast import _field_loss
from nof.sample_weights import build_sample_weights


def _resolve(**kwargs):
    data = SimpleNamespace(
        input_channel_names=["region", "clock"],
        input_channel_specs=[
            FieldChannel("region", "init", "ROCK"),
            FieldChannel("clock", "time"),
        ],
        target_channel_specs=[
            FieldChannel("water", "restart", "SWAT"),
            FieldChannel("pressure", "restart", "PRESSURE"),
        ],
        timestep_ids=[1, 3, 5, 8, 9],
    )
    return build_sample_weights([dict(field="swat", **kwargs)], data)


@pytest.mark.parametrize("kind", ["relative_l2", "mse", "l1"])
def test_weighted_objective_and_gradient(kind):
    """Check the numerator, reference norm and gradient on original active rows."""
    policy = _resolve(
        region=dict(channel="region", multiplier=3),
        time=dict(axis="days", breaks=[3, 8], weights=[1, 0, 3]),
    )
    values = torch.tensor([[0.0], [1.0], [0.5]])
    cells, leads = policy.factors(
        values, torch.tensor([10.0, 11.0, 13.0, 16.0, 18.0]), "cpu"
    )
    torch.testing.assert_close(cells[:, 0], torch.tensor([0.5, 1.5, 1.0]))
    torch.testing.assert_close(leads[:, 0], torch.tensor([1.0, 0.0, 0.0, 3.0]))
    assert cells[:, 1].eq(1).all() and leads[:, 1].eq(1).all()
    prediction = torch.tensor([[0.0, 2.0], [4.0, 1.0], [5.0, -1.0]], requires_grad=True)
    truth = torch.tensor([[1.0, 3.0], [2.0, 0.0], [2.0, 1.0]])
    loss = _field_loss(prediction, truth, [kind, "mse"], leads[-1], 1e-3, cells)
    # Repeating each row once, three times and twice is equivalent to these weights.
    rows = [0, 1, 1, 1, 2, 2]
    residual = prediction[rows, 0] - truth[rows, 0]
    if kind == "relative_l2":
        weighted = residual.norm() / truth[rows, 0].norm()
    elif kind == "mse":
        weighted = residual.square().mean()
    else:
        weighted = residual.abs().mean()
    expected = 3 * weighted + (prediction[:, 1] - truth[:, 1]).square().mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, prediction)[0],
        torch.autograd.grad(expected, prediction)[0],
    )


def test_zero_support_and_exact_match():
    """An excluded cell has zero gradient, including at a perfect relative fit."""
    policy = _resolve(
        region=dict(channel="region", multiplier=0),
        time=dict(axis="lead", breaks=[2], weights=[2, 1]),
    )
    cells, leads = policy.factors(torch.tensor([[0.0], [1.0]]), torch.arange(5), "cpu")
    torch.testing.assert_close(leads[:, 0], torch.tensor([1.6, 0.8, 0.8, 0.8]))
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0]], requires_grad=True)
    value = _field_loss(
        x, torch.zeros_like(x), ["relative_l2", "mse"], leads[0], 1e-30, cells
    )
    value.backward()
    assert value == 0 and x.grad.eq(0).all()


def test_small_positive_region_weight():
    """A tiny positive factor must survive on both mixed and uniform regions."""
    policy = _resolve(region=dict(channel="region", multiplier=1e-20))
    clock = torch.arange(5)
    cells, _ = policy.factors(torch.tensor([[0.0], [1.0]]), clock, "cpu")
    assert cells[1, 0].item() == pytest.approx(2e-20, rel=1e-6, abs=0)
    cells, _ = policy.factors(torch.ones(2, 1), clock, "cpu")
    assert cells.eq(1).all()


def test_fractional_report_boundary():
    """Handle a nonzero time origin and roundoff at a day break."""
    policy = _resolve(time=dict(axis="days", breaks=[0.2], weights=[0, 1]))
    clock = torch.tensor([0.1, 0.2999, 0.3, 0.5, 0.9], dtype=torch.float64)
    _, leads = policy.factors(None, clock, "cpu")
    torch.testing.assert_close(leads[:, 0], torch.tensor([0.0, 4 / 3, 4 / 3, 4 / 3]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_short_interval_at_late_origin(dtype):
    """Bin by the scheduled date even with a short interval late in the run."""
    policy = _resolve(time=dict(axis="days", breaks=[0.1, 0.2], weights=[0, 1, 3]))
    clock = torch.tensor([2000.2, 2000.29, 2000.3, 2000.39, 2000.4], dtype=dtype)
    _, leads = policy.factors(None, clock, "cpu")
    torch.testing.assert_close(leads[:, 0], torch.tensor([0.0, 0.8, 0.8, 2.4]))


def test_exclusion_before_squaring():
    """A finite excluded value cannot overflow the weighted squared error."""
    x = torch.tensor([[1e20, 1e20], [2.0, 1e20]], requires_grad=True)
    cells = torch.tensor([[0.0, 1.0], [2.0, 1.0]])
    value = _field_loss(
        x,
        torch.zeros_like(x),
        ["mse", "mse"],
        torch.ones(2),
        1e-3,
        cells,
        torch.tensor([1.0, 0.0]),
    )
    value.backward()
    assert value == 4.0
    torch.testing.assert_close(x.grad, torch.tensor([[0.0, 0.0], [4.0, 0.0]]))


def test_uniform_policies_preserve_the_unweighted_path():
    """A neutral policy must leave the original reductions and resume contract intact."""
    assert (
        _resolve(
            region=dict(channel="region", multiplier=1),
            time=dict(axis="lead", weights=[2, 2, 2, 2]),
        )
        is None
    )
    policy = _resolve(time=dict(axis="lead", weights=[1, 0, 0, 1]))
    cells, leads = policy.factors(None, torch.arange(5), "cpu")
    assert cells is None
    torch.testing.assert_close(leads[:, 0], torch.tensor([2.0, 0.0, 0.0, 2.0]))


@pytest.mark.parametrize(
    "region",
    [
        dict(channel="clock", multiplier=2),
        dict(channel="missing", multiplier=2),
        dict(channel="region", multiplier=-1),
        dict(channel="region", multiplier=True),
    ],
)
def test_invalid_region(region):
    """Reject dynamic channel sources and invalid factors."""
    with pytest.raises(ValueError):
        _resolve(region=region)


@pytest.mark.parametrize(
    "weights",
    [
        dict(axis="lead", weights=[1, 0]),
        dict(axis="days", weights=[1, 2, 3, 4]),
        dict(axis="days", breaks=[1, 1], weights=[1, 2, 3]),
        dict(axis="lead", breaks=[1.5], weights=[1, 2]),
        dict(axis="lead", weights=[1, -1, 1, 1]),
        dict(axis="lead", weights=[1, float("inf"), 1, 1]),
        dict(axis="lead", weights=[0, 0, 0, 0]),
    ],
)
def test_invalid_time_policy(weights):
    """Reject ambiguous time alignment before the first update."""
    with pytest.raises(ValueError):
        _resolve(time=weights)


@pytest.mark.parametrize("region", [-1, float("nan"), 1, 2])
def test_invalid_effective_support(region):
    """Require valid active weights and at least one scored lead in this case."""
    policy = _resolve(region=dict(channel="region", multiplier=0))
    with pytest.raises(ValueError):
        policy.factors(torch.tensor([[region]]), torch.arange(5), "cpu")
    policy = _resolve(time=dict(axis="days", breaks=[10], weights=[0, 1]))
    with pytest.raises(ValueError, match="zero total"):
        policy.factors(None, torch.arange(5), "cpu")
