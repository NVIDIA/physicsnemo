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

"""`LinearWarmupCosineLR`: its values per step, its per-group scaling, and its
resume refusal.

Each trace steps the scheduler after the optimizer, so step ``s`` (from 0) trains
at the value ``get_last_lr()`` reads before the ``s``-th ``step()``.
"""

from __future__ import annotations

import math

import pytest
import torch

from physicsnemo.optim import LinearWarmupCosineLR

PEAK = 3.75e-4
MIN_LR = 1e-6
WARMUP = 5


def _optimizer(*lrs: float) -> torch.optim.Optimizer:
    """SGD with one parameter group per learning rate."""
    return torch.optim.SGD(
        [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs]
    )


def _trace(scheduler: LinearWarmupCosineLR, n_steps: int) -> list[list[float]]:
    """Each step's group learning rates, with the scheduler stepped after the optimizer."""
    rows = []
    for _ in range(n_steps):
        rows.append(list(scheduler.get_last_lr()))
        scheduler.optimizer.step()
        scheduler.step()
    return rows


def _expected(step: int, peak: float, n_steps: int) -> float:
    """The closed form: linear warmup to peak, then cosine to MIN_LR at the last step."""
    if step < WARMUP:
        return peak * (step + 1) / WARMUP
    t = (step + 1 - WARMUP) / (n_steps - WARMUP)
    return MIN_LR + (peak - MIN_LR) * (1 + math.cos(math.pi * t)) / 2


@pytest.mark.parametrize("n_steps", [250, 500])
def test_values_per_step(n_steps):
    """Every step trains at the closed form: peak/5 first, peak at step 4, min_lr last."""
    scheduler = LinearWarmupCosineLR(
        _optimizer(PEAK), total_steps=n_steps, warmup_steps=WARMUP, min_lr=MIN_LR
    )
    lrs = [row[0] for row in _trace(scheduler, n_steps)]
    for step, lr in enumerate(lrs):
        assert lr == pytest.approx(_expected(step, PEAK, n_steps), rel=1e-12)
    assert lrs[0] == pytest.approx(PEAK / WARMUP, rel=1e-12)
    assert lrs[WARMUP - 1] == pytest.approx(PEAK, rel=1e-12)
    assert lrs[-1] == pytest.approx(MIN_LR, rel=1e-12)
    assert all(a > b for a, b in zip(lrs[WARMUP - 1 :], lrs[WARMUP:]))


def test_scales_each_groups_own_base_lr():
    """Each parameter group follows the schedule scaled to its own peak learning rate."""
    peaks = (PEAK, 2 * PEAK, PEAK / 3)
    n_steps = 40
    scheduler = LinearWarmupCosineLR(
        _optimizer(*peaks), total_steps=n_steps, warmup_steps=WARMUP, min_lr=MIN_LR
    )
    for step, row in enumerate(_trace(scheduler, n_steps)):
        for lr, peak in zip(row, peaks):
            assert lr == pytest.approx(_expected(step, peak, n_steps), rel=1e-12)
    assert [g["lr"] for g in scheduler.optimizer.param_groups] == pytest.approx(
        [MIN_LR] * 3, rel=1e-12
    )


def test_resume_continues_the_same_schedule():
    """A run resumed from a mid-run state dict continues the uninterrupted trace exactly."""
    n_steps, split = 30, 12
    full = _trace(
        LinearWarmupCosineLR(_optimizer(PEAK), n_steps, WARMUP, min_lr=MIN_LR),
        n_steps,
    )

    first = LinearWarmupCosineLR(_optimizer(PEAK), n_steps, WARMUP, min_lr=MIN_LR)
    head = _trace(first, split)
    state = first.state_dict()

    resumed = LinearWarmupCosineLR(_optimizer(PEAK), n_steps, WARMUP, min_lr=MIN_LR)
    resumed.load_state_dict(state)
    tail = _trace(resumed, n_steps - split)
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
    saved = LinearWarmupCosineLR(_optimizer(PEAK), 500, WARMUP, min_lr=MIN_LR)
    _trace(saved, 3)
    other = LinearWarmupCosineLR(_optimizer(PEAK), **configured)
    with pytest.raises(ValueError, match="differs from the configured"):
        other.load_state_dict(saved.state_dict())


def test_resume_refuses_a_steplr_checkpoint():
    """A StepLR state (another schedule entirely) is refused."""
    steplr = torch.optim.lr_scheduler.StepLR(_optimizer(PEAK), step_size=100, gamma=0.1)
    cosine = LinearWarmupCosineLR(_optimizer(PEAK), 250, WARMUP, min_lr=MIN_LR)
    with pytest.raises(ValueError, match="differs from the configured"):
        cosine.load_state_dict(steplr.state_dict())


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"total_steps": 1, "warmup_steps": 0}, "total_steps"),
        ({"total_steps": 250.0, "warmup_steps": WARMUP}, "total_steps"),
        ({"total_steps": True, "warmup_steps": 0}, "total_steps"),
        ({"total_steps": 250, "warmup_steps": 250}, "warmup_steps"),
        ({"total_steps": 250, "warmup_steps": -1}, "warmup_steps"),
        ({"total_steps": 250, "warmup_steps": WARMUP, "min_lr": 2 * PEAK}, "peak"),
        ({"total_steps": 250, "warmup_steps": WARMUP, "min_lr": -1.0}, "nonnegative"),
        (
            {"total_steps": 250, "warmup_steps": WARMUP, "min_lr": float("nan")},
            "finite",
        ),
    ],
)
def test_rejects_invalid_plans(kwargs, match):
    """Non-integer or too-short plans, and a min_lr that is negative, not finite
    or above a group's peak, are rejected, each by its own check."""
    with pytest.raises(ValueError, match=match):
        LinearWarmupCosineLR(_optimizer(PEAK), **kwargs)


def test_accepts_numpy_integer_plans():
    """NumPy integers plan the same schedule as Python integers."""
    np = pytest.importorskip("numpy")
    a = LinearWarmupCosineLR(_optimizer(PEAK), np.int64(10), np.int64(2))
    b = LinearWarmupCosineLR(_optimizer(PEAK), 10, 2)
    assert _trace(a, 10) == _trace(b, 10)


def test_without_warmup_the_cosine_starts_at_the_peak():
    """With warmup_steps=0, step s uses min + (peak - min)(1 + cos(pi s / (T - 1))) / 2,
    so the first step is at the peak and the last planned one at min_lr."""
    n_steps = 7
    lrs = [
        row[0]
        for row in _trace(
            LinearWarmupCosineLR(_optimizer(PEAK), n_steps, 0, min_lr=MIN_LR),
            n_steps + 2,
        )
    ]
    expected = [
        MIN_LR + (PEAK - MIN_LR) * (1 + math.cos(math.pi * s / (n_steps - 1))) / 2
        for s in range(n_steps)
    ]
    assert lrs[:n_steps] == pytest.approx(expected, rel=1e-12, abs=0)
    assert lrs[0] == PEAK
    assert lrs[n_steps - 1 :] == pytest.approx([MIN_LR] * 3, rel=1e-12, abs=0)


def test_default_min_lr_is_zero():
    """Without min_lr, the cosine ends at 0, so any peak learning rate is valid."""
    scheduler = LinearWarmupCosineLR(_optimizer(1e-9), 4, 1)
    assert _trace(scheduler, 4)[-1] == [0.0]
