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

"""Tests for :func:`physicsnemo.utils.logging.write_tensorboard_scalars`."""

import pytest
import torch

from physicsnemo.utils.logging import write_tensorboard_scalars

pytest.importorskip("tensorboard")

from tensorboard.backend.event_processing.event_accumulator import (  # noqa: E402
    EventAccumulator,
)
from tensorboard.backend.event_processing.event_file_loader import (  # noqa: E402
    EventFileLoader,
)
from torch.utils.tensorboard import SummaryWriter  # noqa: E402


def test_one_event_reads_back_as_add_scalar_per_tag(tmp_path):
    """A step's scalars in one event read back as the per-tag ``add_scalar``
    calls do: the same tags in the same order, and per tag the same steps and
    float32 values, bit for bit. The file has one event per step, with every
    value of the step."""
    records = [
        {
            "loss/pressure": 0.1 * (step + 1),
            "loss/total": 1e-30 if step == 2 else float(step) / 3,
            "metrics/pressure_l2": float("nan") if step == 1 else 0.7,
            "lr": 1.125e-3 * 0.5**step,
            "mem_gb": 0,  # an int
            "step_time_s": 0.8123456789 + step,
        }
        for step in range(5)
    ]
    per_tag, batched = SummaryWriter(tmp_path / "a"), SummaryWriter(tmp_path / "b")
    for step, values in enumerate(records):
        for tag, value in values.items():
            per_tag.add_scalar(tag, value, 100 + step)
        write_tensorboard_scalars(batched, values, 100 + step)
    per_tag.close()
    batched.close()

    def read(run: str) -> dict[str, list[tuple[int, bytes]]]:
        events = EventAccumulator(str(tmp_path / run)).Reload()
        return {
            tag: [
                (e.step, torch.tensor(e.value, dtype=torch.float32).numpy().tobytes())
                for e in events.Scalars(tag)
            ]
            for tag in events.Tags()["scalars"]
        }

    old, new = read("a"), read("b")
    assert list(new) == list(old) == list(records[0])
    assert new == old
    assert [step for step, _ in new["lr"]] == [100, 101, 102, 103, 104]

    (path,) = (tmp_path / "b").glob("events.out.tfevents.*")
    summaries = [e for e in EventFileLoader(str(path)).Load() if e.HasField("summary")]
    assert [len(e.summary.value) for e in summaries] == [len(records[0])] * 5
    assert [e.step for e in summaries] == [100, 101, 102, 103, 104]
