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

"""Tests for `src/plot_lr_schedules.py`, which draws the README's schedule figure."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from plot_lr_schedules import learning_rates, main  # noqa: E402

### Epochs (from 1) whose first update the tests read, in the default run of
### 500 epochs at lr 3e-3.
_EPOCHS = [1, 5, 100, 101, 250, 400, 500]


@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        ("step_lr", [3e-3, 3e-3, 3e-3, 3e-4, 3e-5, 3e-6, 3e-7]),
        (
            "warmup_cosine",
            [6e-4, 2.77e-3, 2.74e-3, 2.74e-3, 1.54e-3, 3.05e-4, 8.03e-6],
        ),
    ],
)
def test_learning_rates_of_the_default_run(
    schedule: str, expected: list[float]
) -> None:
    """StepLR drops tenfold every 100 epochs. OneCycleLR starts at lr / 5, peaks
    after 5 epochs and decays over the rest of the run."""
    lrs = learning_rates(
        [f"scheduler@training.scheduler={schedule}"], updates_per_epoch=100
    )
    assert len(lrs) == 500 * 100
    assert [lrs[100 * (e - 1)] for e in _EPOCHS] == pytest.approx(expected, rel=2e-3)


def test_main_writes_the_figure(tmp_path: Path) -> None:
    """The script draws every schedule into the file that --output names."""
    out = tmp_path / "lr.png"
    main(["training.num_epochs=10", "--output", str(out), "--updates-per-epoch", "5"])
    assert out.read_bytes().startswith(b"\x89PNG")
