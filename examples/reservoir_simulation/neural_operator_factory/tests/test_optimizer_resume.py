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

"""Check Adam parameter bindings and cosine settings at training restart."""

import shutil
from copy import deepcopy

import pytest
import torch
from nof.experiment import train

from .distributed_fixture import prepare_training
from .test_resume_recovery import _published


@pytest.fixture(scope="module")
def first_epoch(tmp_path_factory):
    """Stop once with a learned well head and the complete three-epoch schedule."""
    root = tmp_path_factory.mktemp("optimizer")
    cfg = prepare_training(root, gas=False)
    cfg["training"].update(
        epochs=3,
        stop_after_epoch=1,
        field_weight_decay=1e-4,
        well_weight_decay=0.0,
        min_learning_rate=1e-6,
    )
    train(cfg)
    return cfg


@pytest.mark.parametrize(
    "change",
    ["floor", "decay", "ids", "names", "base_lr", "next_lr", "moment", "unbound_slot"],
)
def test_refuse_changed_optimizer_state(first_epoch, tmp_path, change):
    """A malformed saved policy or slot binding cannot change the continuation."""
    cfg = deepcopy(first_epoch)
    run = tmp_path / "run"
    shutil.copytree(cfg["case"]["run_root"], run)
    cfg["case"]["run_root"] = str(run)
    cfg["training"].update(resume=True, stop_after_epoch=2)
    latest = run / "latest.pt"
    state = torch.load(latest, weights_only=True)
    optimizer = state["optimizer_state"]
    group = optimizer["param_groups"][0]
    scheduler = state["scheduler_state"]
    if change == "floor":
        scheduler["eta_min"] += 1e-5
    elif change == "decay":
        group["weight_decay"] += 0.1
    elif change == "ids":
        group["params"].reverse()
    elif change == "names":
        group["param_names"].reverse()
    elif change == "base_lr":
        group["initial_lr"] = scheduler["base_lrs"][0] = 0.015
    elif change == "next_lr":
        group["lr"] = scheduler["_last_lr"][0] = 0.015
    elif change == "moment":
        next(iter(optimizer["state"].values()))["exp_avg"] = torch.empty(0)
    else:
        optimizer["state"][-1] = next(iter(optimizer["state"].values()))
    torch.save(state, latest)
    before = _published(run)
    with pytest.raises(ValueError, match="scheduler|optimizer|Adam"):
        train(cfg)
    assert _published(run) == before


@pytest.mark.parametrize(
    "key", ["field_weight_decay", "well_weight_decay", "min_learning_rate"]
)
def test_resume_requires_same_optimizer_settings(first_epoch, tmp_path, key):
    """Changing any of the three requested settings requires a new run."""
    cfg = deepcopy(first_epoch)
    run = tmp_path / "run"
    shutil.copytree(cfg["case"]["run_root"], run)
    cfg["case"]["run_root"] = str(run)
    cfg["training"].update(resume=True, stop_after_epoch=2)
    cfg["training"][key] += 1e-5
    before = _published(run)
    with pytest.raises(ValueError, match="Resume training"):
        train(cfg)
    assert _published(run) == before
