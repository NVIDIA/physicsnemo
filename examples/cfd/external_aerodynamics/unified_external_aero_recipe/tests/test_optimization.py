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

"""`optimization.WarmupCosine`: its values per epoch, its per-group scaling, its
resume refusal, and its selection as `scheduler@training.scheduler`.

The recipe steps the scheduler once per epoch, after the epoch trains, so epoch ``e``
(from 0) trains at the value ``get_last_lr()`` reads before the ``e``-th ``step()``.
"""

from __future__ import annotations

import math
from pathlib import Path

import hydra
import pytest
import torch
from hydra import compose, initialize_config_dir
from optimization import WarmupCosine

_RECIPE_ROOT = Path(__file__).resolve().parents[1]

PEAK = 3.75e-4
MIN_LR = 1e-6
WARMUP = 5


def _optimizer(*lrs: float) -> torch.optim.Optimizer:
    """SGD with one parameter group per learning rate."""
    return torch.optim.SGD(
        [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs]
    )


def _trace(scheduler: WarmupCosine, n_epochs: int) -> list[list[float]]:
    """Each epoch's group learning rates, stepped as the recipe steps them."""
    rows = []
    for _ in range(n_epochs):
        rows.append(list(scheduler.get_last_lr()))
        scheduler.optimizer.step()
        scheduler.step()
    return rows


def _expected(epoch: int, peak: float, n_epochs: int) -> float:
    """The closed form: linear warmup to peak, then cosine to MIN_LR at the last epoch."""
    if epoch < WARMUP:
        return peak * (epoch + 1) / WARMUP
    t = (epoch + 1 - WARMUP) / (n_epochs - WARMUP)
    return MIN_LR + (peak - MIN_LR) * (1 + math.cos(math.pi * t)) / 2


@pytest.mark.parametrize("n_epochs", [250, 500])
def test_values_per_epoch(n_epochs):
    """Every epoch trains at the closed form: peak/5 first, peak at epoch 4, min_lr last."""
    scheduler = WarmupCosine(
        _optimizer(PEAK), total_steps=n_epochs, warmup_steps=WARMUP, min_lr=MIN_LR
    )
    lrs = [row[0] for row in _trace(scheduler, n_epochs)]
    for epoch, lr in enumerate(lrs):
        assert lr == pytest.approx(_expected(epoch, PEAK, n_epochs), rel=1e-12)
    assert lrs[0] == pytest.approx(PEAK / WARMUP, rel=1e-12)
    assert lrs[WARMUP - 1] == pytest.approx(PEAK, rel=1e-12)
    assert lrs[-1] == pytest.approx(MIN_LR, rel=1e-12)
    assert all(a > b for a, b in zip(lrs[WARMUP - 1 :], lrs[WARMUP:]))


def test_scales_each_groups_own_base_lr():
    """Each parameter group follows the schedule scaled to its own peak learning rate."""
    peaks = (PEAK, 2 * PEAK, PEAK / 3)
    n_epochs = 40
    scheduler = WarmupCosine(
        _optimizer(*peaks), total_steps=n_epochs, warmup_steps=WARMUP, min_lr=MIN_LR
    )
    for epoch, row in enumerate(_trace(scheduler, n_epochs)):
        for lr, peak in zip(row, peaks):
            assert lr == pytest.approx(_expected(epoch, peak, n_epochs), rel=1e-12)
    assert [g["lr"] for g in scheduler.optimizer.param_groups] == pytest.approx(
        [MIN_LR] * 3, rel=1e-12
    )


def test_resume_continues_the_same_schedule():
    """A run resumed from a mid-run state dict continues the uninterrupted trace exactly."""
    n_epochs, split = 30, 12
    full = _trace(
        WarmupCosine(_optimizer(PEAK), n_epochs, WARMUP, min_lr=MIN_LR), n_epochs
    )

    first = WarmupCosine(_optimizer(PEAK), n_epochs, WARMUP, min_lr=MIN_LR)
    head = _trace(first, split)
    state = first.state_dict()

    resumed = WarmupCosine(_optimizer(PEAK), n_epochs, WARMUP, min_lr=MIN_LR)
    resumed.load_state_dict(state)
    tail = _trace(resumed, n_epochs - split)
    assert head + tail == full


@pytest.mark.parametrize(
    "configured",
    [
        {"total_steps": 250, "warmup_steps": WARMUP, "min_lr": MIN_LR},
        {"total_steps": 500, "warmup_steps": 10, "min_lr": MIN_LR},
        {"total_steps": 500, "warmup_steps": WARMUP, "min_lr": 1e-7},
    ],
)
def test_resume_refuses_another_plan(configured):
    """A state planned with other total_steps, warmup_steps or min_lr is refused."""
    saved = WarmupCosine(_optimizer(PEAK), 500, WARMUP, min_lr=MIN_LR)
    _trace(saved, 3)
    other = WarmupCosine(_optimizer(PEAK), **configured)
    with pytest.raises(ValueError, match="differs from the configured"):
        other.load_state_dict(saved.state_dict())


def test_resume_refuses_a_steplr_checkpoint():
    """A StepLR state (another schedule entirely) is refused."""
    steplr = torch.optim.lr_scheduler.StepLR(_optimizer(PEAK), step_size=100, gamma=0.1)
    cosine = WarmupCosine(_optimizer(PEAK), 250, WARMUP, min_lr=MIN_LR)
    with pytest.raises(ValueError, match="differs from the configured"):
        cosine.load_state_dict(steplr.state_dict())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_steps": 1, "warmup_steps": 0},
        {"total_steps": 250.0, "warmup_steps": WARMUP},
        {"total_steps": 250, "warmup_steps": 250},
        {"total_steps": 250, "warmup_steps": WARMUP, "min_lr": 2 * PEAK},
        {"total_steps": 250, "warmup_steps": WARMUP, "min_lr": -1.0},
    ],
)
def test_rejects_invalid_plans(kwargs):
    """Non-integer or too-short plans, and min_lr above a group's peak, are rejected."""
    with pytest.raises(ValueError):
        WarmupCosine(_optimizer(PEAK), **kwargs)


def test_selected_from_the_scheduler_group():
    """`scheduler@training.scheduler=linear_warmup_cosine` builds the schedule over
    ``training.num_epochs``, starting at the peak learning rate / 5."""
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        cfg = compose(
            config_name="train",
            overrides=["scheduler@training.scheduler=linear_warmup_cosine"],
        )
    lr = cfg.training.optimizer.lr
    scheduler = hydra.utils.instantiate(
        cfg.training.scheduler, optimizer=_optimizer(lr)
    )
    assert isinstance(scheduler, WarmupCosine)
    assert scheduler.total_steps == cfg.training.num_epochs
    assert (scheduler.warmup_steps, scheduler.min_lr) == (WARMUP, MIN_LR)
    assert scheduler.get_last_lr() == pytest.approx([lr / WARMUP], rel=1e-12)
