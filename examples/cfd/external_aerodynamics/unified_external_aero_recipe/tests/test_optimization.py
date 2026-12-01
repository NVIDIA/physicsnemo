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

"""`optimization.WeightEMA`: its update, its swap and its state."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_RECIPE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_RECIPE_ROOT / "src"))

from optimization import WeightEMA  # noqa: E402


def _ema_model() -> torch.nn.Module:
    """Two parameters, float32 and float64, at values exact in both."""
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    model.b = torch.nn.Parameter(torch.tensor([[4.0]], dtype=torch.float64))
    model.register_buffer("count", torch.tensor(3.0))
    return model


def test_weight_ema_update_is_the_hand_computation():
    """Each update moves every average by ``1 - decay`` toward its parameter, in the
    parameter's dtype: at decay 0.75, with values a quarter step represents exactly,
    the averages are the hand computation bitwise; buffers are not averaged."""
    model = _ema_model()
    ema = WeightEMA(model, 0.75)
    assert ema.names == ["a", "b"]
    with torch.no_grad():
        model.a.copy_(torch.tensor([5.0, 2.0]))
        model.b.fill_(0.0)
    ema.update()  # 0.75 * average + 0.25 * parameter
    assert torch.equal(ema.averages[0], torch.tensor([2.0, -1.0]))
    assert torch.equal(ema.averages[1], torch.tensor([[3.0]], dtype=torch.float64))
    ema.update()
    assert torch.equal(ema.averages[0], torch.tensor([2.75, -0.25]))
    assert torch.equal(ema.averages[1], torch.tensor([[2.25]], dtype=torch.float64))
    assert [a.dtype for a in ema.averages] == [torch.float32, torch.float64]
    assert len(ema.averages) == 2  # the buffer is not averaged
    assert all(not a.requires_grad for a in ema.averages)


def test_weight_ema_swap_and_state_round_trip():
    """Inside ``swapped`` the model holds the averages, after it its own weights again,
    bitwise; ``load_state_dict`` restores ``state_dict``'s weights and averages into
    another model's EMA and refuses a state of other parameters."""
    model = _ema_model()
    ema = WeightEMA(model, 0.5)
    with torch.no_grad():
        model.a.add_(2.0)
    ema.update()
    weights = [p.detach().clone() for p in model.parameters()]
    averages = [a.clone() for a in ema.averages]
    with ema.swapped():
        assert all(torch.equal(p, a) for p, a in zip(model.parameters(), averages))
    assert all(torch.equal(p, w) for p, w in zip(model.parameters(), weights))
    assert all(torch.equal(a, b) for a, b in zip(ema.averages, averages))
    other = _ema_model()
    twin = WeightEMA(other, 0.5)
    twin.load_state_dict(ema.state_dict())
    assert all(torch.equal(p, w) for p, w in zip(other.parameters(), weights))
    assert all(torch.equal(a, b) for a, b in zip(twin.averages, averages))
    linear = WeightEMA(torch.nn.Linear(1, 1), 0.5)
    with pytest.raises(ValueError, match="names other parameters"):
        linear.load_state_dict(ema.state_dict())


@pytest.mark.parametrize("decay", [1.0, -0.1, float("nan"), True, "0.9"])
def test_weight_ema_rejects_a_decay_outside_0_1(decay):
    """A decay that is not a number in [0, 1) is a ValueError naming the option."""
    with pytest.raises(ValueError, match="ema_decay must be a number in"):
        WeightEMA(_ema_model(), decay)
