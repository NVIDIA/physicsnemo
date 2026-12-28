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

"""Check active-cell field objectives independently of the training loop."""

import math

import pytest
import torch
from nof.forecast import (
    _field_loss,
    resolve_field_loss_types,
    valid_field_weight,
    validate_min_reference_norm,
)


def test_field_losses_follow_the_selected_simulator_keywords():
    """Ignore keyword case and resolve a subset in the requested prediction order."""
    configured = {"pressure": "relative_l2", "SwAt": "mse", "SGAS": "l1"}
    assert resolve_field_loss_types(["sgas", "PRESSURE"], configured) == [
        "l1",
        "relative_l2",
    ]
    assert resolve_field_loss_types(["SWAT"], configured) == ["mse"]
    assert resolve_field_loss_types(["SWAT", "SGAS", "OTHER"], None) == [
        "relative_l2",
        "l1",
        "relative_l2",
    ]


@pytest.mark.parametrize(
    "configured",
    [
        {"PRESSURE": "l1"},
        {"SWAT": "mse", "swat": "mse"},
        {"SWAT": "l1", "SGAS": "huber"},
        {"SWAT": ["l1"]},
        {"SWAT": "l1", "": "l1"},
        ["l1"],
    ],
)
def test_invalid_field_loss_map(configured):
    """Invalid or ambiguous choices must fail, including mistakes on unselected entries."""
    with pytest.raises(ValueError):
        resolve_field_loss_types(["SWAT"], configured)


@pytest.mark.parametrize(
    "value", [False, None, "1e-3", 0, -0.5, math.nan, math.inf, 1e-60, 1e45]
)
def test_relative_norm_floor_is_finite_and_positive(value):
    """A denominator floor must be a positive finite number."""
    with pytest.raises(ValueError, match="norm"):
        validate_min_reference_norm(value)


def test_mixed_loss_values_and_gradients():
    """Use hand-computed weighted outputs and gradients on two original active cells."""
    target = torch.tensor([[2.0, 3.0, 1.0], [1.0, 4.0, -1.0]], dtype=torch.float64)
    error = torch.tensor([[2.0, 3.0, 1.0], [-1.0, -4.0, -2.0]], dtype=torch.float64)
    pred = (target + error).requires_grad_()
    weights = pred.new_tensor([0.25, 3.0, 2.0])
    loss = _field_loss(pred, target, ["mse", "relative_l2", "l1"], weights, 1e-3)
    # 0.25*(4+1)/2 + 3*sqrt(9+16)/sqrt(9+16) + 2*(1+2)/2.
    torch.testing.assert_close(loss, pred.new_tensor(6.625))
    loss.backward()
    grad = pred.new_tensor([[0.5, 0.36, 1.0], [-0.25, -0.48, -1.0]])
    torch.testing.assert_close(pred.grad, grad)


@pytest.mark.parametrize(
    "floor,magnitude,divisor",
    [
        (1e-3, 0.0, 1e-3),
        (1e-3, 1e-7, 1e-3),
        (1e-3, 1e-3, 1e-3),
        (1e-3, 0.5, 0.5),
        (1e-8, 0.0, 1e-8),
    ],
)
def test_relative_l2_minimum_is_a_target_norm(floor, magnitude, divisor):
    """Norne's archived squared-target floor is 1e-6 and its norm floor is 1e-3."""
    target = torch.tensor([[magnitude], [0.0]], dtype=torch.float64)
    prediction = target.clone()
    prediction[1] += 1
    prediction.requires_grad_()
    value = _field_loss(
        prediction, target, ["relative_l2"], target.new_tensor([1.25]), floor
    )
    value.backward()
    assert value.item() == pytest.approx(1.25 / divisor)
    torch.testing.assert_close(
        prediction.grad, target.new_tensor([[0.0], [1.25 / divisor]])
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("reference", [0.0, 2.0])
def test_exact_match_has_finite_zero_gradients(dtype, reference):
    """Zero and nonzero reference fields give zero subgradients at a perfect prediction."""
    target = torch.full((4, 3), reference, dtype=dtype)
    prediction = target.clone().requires_grad_()
    weights = target.new_tensor([1.25, 1.0, 1.0])
    loss = _field_loss(prediction, target, ["relative_l2", "l1", "mse"], weights, 1e-3)
    loss.backward()
    assert loss.item() == 0.0
    torch.testing.assert_close(
        prediction.grad, torch.zeros_like(target), rtol=0, atol=0
    )


def test_extreme_floor_mixed_exact_match():
    """An exactly matched relative field contributes zero beside a nonzero loss."""
    truth = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 2.0]])
    prediction = truth.clone()
    prediction[:, 1] += 1
    prediction.requires_grad_()
    floor = torch.finfo(truth.dtype).tiny
    loss = _field_loss(
        prediction,
        truth,
        ["relative_l2", "mse", "l1"],
        truth.new_tensor([8, 2, 1]),
        floor,
    )
    loss.backward()
    assert loss.item() == 2.0
    torch.testing.assert_close(
        prediction.grad, truth.new_tensor([[0, 2, 0], [0, 2, 0]])
    )


@pytest.mark.parametrize(
    "value,valid",
    [
        (False, False),
        (10**1000, False),
        (1e-100, False),
        (1e39, False),
        (1e-45, True),
        (float("nan"), False),
        (0, False),
        (8, True),
    ],
)
def test_field_weight_must_survive_float32_cast(value, valid):
    """Weights must remain finite and nonzero when applied to prepared fields."""
    assert valid_field_weight(value) is valid
