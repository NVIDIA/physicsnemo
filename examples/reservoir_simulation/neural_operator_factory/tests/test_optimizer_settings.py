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

"""Verify the role-specific Adam update and epoch-based cosine schedule."""

import math

import pytest
import torch
from nof import experiment
from torch import nn

from .test_prepared_field import _compose


def test_norne_optimizer_and_cosine():
    """Compare every scheduler boundary with the closed-form cosine on the full horizon."""
    settings = _compose("train", [])["training"]
    assert settings["field_weight_decay"] == 1e-4
    assert settings["well_weight_decay"] == 0
    assert settings["learning_rate"] == 1e-3
    assert settings["min_learning_rate"] == 1e-6
    assert settings["epochs"] == 300
    field, head = nn.Linear(1, 1), nn.Linear(1, 1)
    adam, schedule = experiment._optimizer_and_scheduler(field, head, settings)
    assert type(adam) is torch.optim.Adam
    assert isinstance(schedule, torch.optim.lr_scheduler.CosineAnnealingLR)
    for epoch in range(301):
        expected = 1e-6 + (1e-3 - 1e-6) * (1 + math.cos(math.pi * epoch / 300)) / 2
        assert schedule.last_epoch == epoch
        for group in adam.param_groups:
            assert group["lr"] == pytest.approx(expected, rel=1e-12)
        if epoch < 300:
            adam.step()
            schedule.step()


@pytest.mark.parametrize("well_decay", [0.0, 0.02])
def test_named_adam_groups_and_coupled_decay(well_decay):
    """Match two bias-corrected Adam updates independently, including bias and unused parameters."""
    field = nn.Module()
    for part in ("branch1", "branch2", "branch10", "trunk", "decoder"):
        field.add_module(part, nn.Linear(1, 1).double())
    field.decoder.bias.requires_grad_(False)
    head = nn.Linear(1, 1).double()
    options = dict(
        epochs=7,
        learning_rate=0.003,
        field_weight_decay=1e-4,
        well_weight_decay=well_decay,
        min_learning_rate=1e-6,
    )
    adam, _ = experiment._optimizer_and_scheduler(field, head, options)
    by_name = {
        **dict(field.named_parameters(prefix="field")),
        **dict(head.named_parameters(prefix="well")),
    }
    expected = {
        "field.branch10.weight": 1e-4,
        "field.branch10.bias": 1e-4,
        "field.trunk.weight": 1e-4,
        "field.trunk.bias": 1e-4,
        "field.decoder.weight": 1e-4,
        "field.branch1.weight": 0.0,
        "field.branch1.bias": 0.0,
        "field.branch2.weight": 0.0,
        "field.branch2.bias": 0.0,
        "well.weight": well_decay,
        "well.bias": well_decay,
    }
    visited = []
    for group in adam.param_groups:
        for name, parameter in zip(group["param_names"], group["params"], strict=True):
            assert parameter is by_name[name]
            assert group["weight_decay"] == expected[name]
            visited.append(name)
    assert sorted(visited) == sorted(expected)
    # Choose small gradients to distinguish coupled L2 from decoupled weight decay.
    reference = {name: p.detach().clone().fill_(0.25) for name, p in by_name.items()}
    for p in by_name.values():
        nn.init.constant_(p, 0.25)
    first, second = {}, {}
    for step, g in enumerate((2.1e-5, -4.7e-5), 1):
        for name, p in by_name.items():
            if name not in expected or name == "well.bias":
                continue
            p.grad = torch.full_like(p, g)
            grad = g + expected[name] * reference[name]
            first[name] = 0.9 * first.get(name, 0) + 0.1 * grad
            second[name] = 0.999 * second.get(name, 0) + 0.001 * grad.square()
            update = (first[name] / (1 - 0.9**step)) / (
                (second[name] / (1 - 0.999**step)).sqrt() + 1e-8
            )
            reference[name] -= options["learning_rate"] * update
        adam.step()
        for name, p in by_name.items():
            torch.testing.assert_close(p, reference[name], rtol=0, atol=1e-14)
    assert head.bias not in adam.state


@pytest.mark.parametrize(
    "key,value",
    [
        ("field_weight_decay", -1e-4),
        ("well_weight_decay", True),
        ("well_weight_decay", float("inf")),
        ("min_learning_rate", -1e-6),
        ("min_learning_rate", 0.002),
        ("min_learning_rate", float("nan")),
    ],
)
def test_invalid_optimizer_settings_fail_before_opening_corpus(tmp_path, key, value):
    """Invalid numerical settings cannot start a training run."""
    cfg = _compose(
        "train",
        [f"case.corpus_root={tmp_path}/absent", f"case.run_root={tmp_path}/run"],
    )
    cfg["training"][key] = value
    with pytest.raises(ValueError, match=key):
        experiment.train(cfg)
    assert not (tmp_path / "run").exists()
