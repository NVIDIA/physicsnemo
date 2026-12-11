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

"""Test configured objectives through training, validation and physical scoring."""

import pytest
import torch
from nof.experiment import evaluate, train
from nof.field import open_field_dataset

from .distributed_fixture import prepare_training
from .test_fno3d import _config, _prepare


@pytest.mark.parametrize("gas,mode", [(False, "dense"), (True, "fixed_geometric")])
@pytest.mark.parametrize("selected_fno", [False, True], ids=["norne", "selected-fno"])
def test_configured_field_objective(tmp_path, gas, mode, selected_fno):
    """Recover a weighted active-cell objective independently from physical errors."""
    names = ("pressure", "swat", "sgas") if gas else ("pressure", "swat")
    run = tmp_path / "run"
    if selected_fno:
        root = _prepare(tmp_path, names)
        cfg = _config(root, run, mode)
        selected = list(reversed(names))
        cfg["case"]["target_fields"] = selected
    else:
        cfg = prepare_training(tmp_path, gas, mapping=mode)
        root = cfg["case"]["corpus_root"]
        selected = list(names)
    options = cfg["training"]
    options["field_losses"] = {"PRESSURE": "mse", "SWAT": "l1", "SGAS": "mse"}
    options["field_weights"] = {"PRESSURE": 0.75, "SWAT": 2.0, "SGAS": 0.5}
    train(cfg)
    policy = torch.load(run / "best.pt", weights_only=True)["training"]
    assert policy["relative_l2_min_norm"] == 1e-3
    assert policy["field_losses"] == {
        s.upper(): options["field_losses"][s.upper()] for s in selected
    }
    report = evaluate({"case": cfg["case"], "split": "val", "device": "cpu"})
    data = open_field_dataset(root, mode, split="val", target_fields=selected)
    assert len(data) == 1
    expected = 0.0
    for name, std in zip(selected, data.output_std.flatten().tolist(), strict=True):
        metrics = report["field"][name]
        normalized = (
            metrics["mae"] / std if name == "swat" else (metrics["rmse"] / std) ** 2
        )
        expected += options["field_weights"][name.upper()] * normalized
    assert report["field_loss"] == pytest.approx(expected, rel=2e-5)
    assert (
        torch.load(run / "best.pt", weights_only=True)["validation_field_loss"]
        == report["field_loss"]
    )


def test_bad_loss_configuration_precedes_run(tmp_path):
    """Reject invalid loss choices, norms and weights before creating output."""
    opts = prepare_training(tmp_path, False, mapping="dense")
    run = tmp_path / "run"
    for key, value, problem in (
        ("field_losses", {"PRESSURE": "mse"}, "SWAT"),
        ("field_losses", {"PRESSURE": "mse", "SWAT": "unknown"}, "unknown"),
        ("field_weights", {"PRESSURE": float("nan")}, "weight"),
        ("field_weights", {"SWAT": True}, "weight"),
        ("field_weights", {"SWAT": 1e39}, "weight"),
        ("field_weights", {"SWAT": 1e-100}, "weight"),
        ("relative_l2_min_norm", 0.0, "relative_l2_min_norm"),
    ):
        cfg = {**opts, "training": {**opts["training"], key: value}}
        with pytest.raises(ValueError, match=problem):
            train(cfg)
        assert not run.exists()
