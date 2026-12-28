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

"""Exercise legacy field objectives and loss compatibility through public entry points."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from nof.checkpoint import checkpoint_field_losses
from nof.data.prepared_artifact import file_sha256
from nof.experiment import evaluate, train

from .distributed_fixture import prepare_training
from .test_distributed_resume import _start_group
from .test_resume import assert_exact
from .test_resume_recovery import _published


@pytest.mark.parametrize(
    "saved",
    [
        {},
        {"field_losses": {"SWAT": "relative_l2"}},
        {"relative_l2_min_norm": 1e-3},
        {"field_losses": None, "relative_l2_min_norm": 1e-3},
        {
            "field_losses": {"SWAT": "l1"},
            "relative_l2_min_norm": 1e-3,
            "field_weights": {},
        },
        {
            "field_losses": {"SWAT": "l1"},
            "relative_l2_min_norm": 1e-3,
            "field_weights": {"SWAT": True},
        },
        {"field_losses": {"SWAT": "relative_l2"}, "relative_l2_min_norm": True},
        {"field_losses": {"SGAS": "l1"}, "relative_l2_min_norm": 1e-3},
        {
            "field_losses": {"SWAT": "relative_l2", "SGAS": "l1"},
            "relative_l2_min_norm": 1e-3,
        },
    ],
)
def test_incomplete_or_incompatible_saved_loss(saved):
    """A malformed policy cannot silently replace the objective used for validation."""
    with pytest.raises(ValueError):
        checkpoint_field_losses(
            {"field_weights": {"SWAT": 1.0}, **saved}, ["SWAT"], legacy=False
        )


def test_absent_saved_loss_uses_historical_keywords():
    """Unversioned defaults follow simulator keywords, including sparse gas saturation."""
    kinds, floor = checkpoint_field_losses(
        {"field_losses": {"SGAS": "mse"}, "relative_l2_min_norm": 0.1},
        ["SGAS", "OTHER", "PRESSURE"],
        legacy=True,
    )
    assert list(kinds.items()) == [
        ("SGAS", "l1"),
        ("OTHER", "relative_l2"),
        ("PRESSURE", "relative_l2"),
    ]
    assert floor == 1e-8


def _write_old_schema(run, original_weights, extras):
    """Write the pre-policy public schema with its original unfiltered weight mapping."""
    for name in ("best.pt", "latest.pt"):
        path = run / name
        state = torch.load(path, weights_only=True)
        state["schema_version"] = 1
        for key in ("field_losses", "relative_l2_min_norm"):
            state["training"].pop(key)
        state["training"].update(extras)
        state["training"]["field_weights"] = {**original_weights, "pressure": 90.0}
        if name == "latest.pt":
            state["best_sha256"] = file_sha256(run / "best.pt")
        torch.save(state, path)


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_resume_legacy_field_objective(tmp_path, gas):
    """Resume by keyword in selected order and refuse incompatible explicit settings."""
    full = prepare_training(tmp_path, gas)
    split = deepcopy(full)
    full_run, split_run = tmp_path / "full", tmp_path / "split"
    for cfg, run in ((full, full_run), (split, split_run)):
        cfg["case"]["run_root"] = str(run)
        cfg["training"].update(epochs=2, relative_l2_min_norm=1e-8)
    train(full)
    split["training"]["stop_after_epoch"] = 1
    train(split)
    eval_cfg = {"case": split["case"], "split": "test", "device": "cpu"}
    original_report = evaluate(eval_cfg)
    # Old Hydra additions were serialized even when the trainer never consumed them.
    extras = (
        {"field_losses": {"SGAS": "mse"}, "relative_l2_min_norm": 0.1} if gas else {}
    )
    _write_old_schema(split_run, split["training"]["field_weights"], extras)
    assert_exact(evaluate(eval_cfg), original_report)

    split["training"].update(resume=True, stop_after_epoch=2, relative_l2_min_norm=None)
    before = _published(split_run)
    for change in (
        {"relative_l2_min_norm": 1e-3},
        {"field_losses": {**split["training"]["field_losses"], "PRESSURE": "l1"}},
        {"field_weights": {**split["training"]["field_weights"], "PRESSURE": 2.0}},
    ):
        changed = deepcopy(split)
        changed["training"].update(change)
        with pytest.raises(ValueError, match="Resume training"):
            train(changed)
        assert _published(split_run) == before

    train(split)
    actual = torch.load(split_run / "latest.pt", weights_only=True)
    reference = torch.load(full_run / "latest.pt", weights_only=True)
    assert actual["training"]["relative_l2_min_norm"] == 1e-8
    for key in (
        "training",
        "field_state",
        "well_state",
        "optimizer_state",
        "scheduler_state",
        "rng_state",
        "history",
        "best_epoch",
        "best_loss",
    ):
        assert_exact(actual[key], reference[key])
    assert_exact(evaluate(eval_cfg), evaluate({**eval_cfg, "case": full["case"]}))


def test_missing_new_objective_cannot_overwrite_results(tmp_path):
    """Both checkpoint readers refuse a new-format checkpoint with no loss policy."""
    cfg = prepare_training(tmp_path, False)
    run = tmp_path / "run"
    cfg["training"].update(epochs=2, stop_after_epoch=1)
    train(cfg)
    for name in ("best.pt", "latest.pt"):
        path = run / name
        saved = torch.load(path, weights_only=True)
        for key in ("field_losses", "relative_l2_min_norm"):
            del saved["training"][key]
        torch.save(saved, path)
    before = _published(run)
    with pytest.raises(ValueError, match="field_losses"):
        evaluate({"case": cfg["case"], "split": "test", "device": "cpu"})
    assert not (run / "test_metrics.json").exists()
    cfg["training"].update(resume=True, stop_after_epoch=2)
    with pytest.raises(ValueError, match="field_losses"):
        train(cfg)
    assert _published(run) == before


def _rank_dependent_floor(rank, cfg, root):
    _start_group(rank, root / "rendezvous")
    try:
        train(cfg)
        cfg["training"].update(resume=True, relative_l2_min_norm=None)
        before = _published(root / "run")
        load = torch.load

        def local_load(path, *args, **kwargs):
            state = load(path, *args, **kwargs)
            if path == root / "run" / "latest.pt" and rank == 1:
                state["training"]["relative_l2_min_norm"] *= 2
            return state

        with (
            patch.object(torch, "load", local_load),
            pytest.raises(ValueError, match="workers disagree on checkpoint resume"),
        ):
            train(cfg)
        assert _published(root / "run") == before
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_workers_agree_before_inheriting_saved_floor(tmp_path):
    """Two workers must admit the same numeric objective before any file repair."""
    cfg = prepare_training(tmp_path, False)
    torch.multiprocessing.spawn(_rank_dependent_floor, (cfg, tmp_path), nprocs=2)
