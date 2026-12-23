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

"""Check training-only region and time weights through the field workflow."""

import numpy as np
import pytest
import torch
from nof.experiment import evaluate, train
from nof.field import build_field_operator, open_field_dataset
from nof.forecast import run_forecast_epoch

from .test_array_preparation import _arrays, _prepare, _values
from .test_fno3d import _config
from .test_resume import assert_exact
from .test_resume_recovery import _published


def _corpus(tmp_path, gas):
    """Give each realization its own inactive cells, region values and clock origin."""
    cfg, meta, mask = _arrays(tmp_path, gas=gas, unit="hours")
    cfg["representation"]["geometry_policy"] = "per_realization"
    for i, case in enumerate(meta["cases"]):
        mask[0, i, 1] = False
        case["mask"] = f"mask{i}.npy"
        np.save(tmp_path / "raw" / case["mask"], mask)
        case["times"] = [t + 24 * (i + 1) for t in case["times"]]
    return _prepare(tmp_path, cfg, meta)


@pytest.mark.parametrize("gas", [False, True])
@pytest.mark.parametrize("mode", ["dense", "fixed_native"])
def test_weighted_field_resume(tmp_path, gas, mode):
    """Keep case-local weights out of held-out metrics and preserve them on resume."""
    root = _corpus(tmp_path, gas)
    for split, i in (("train", 1), ("val", 0), ("test", 2)):
        data = open_field_dataset(root, mode, split=split).for_case(f"case{i}")
        inputs, targets, times, regions = data.load_forecast_case(
            0, region_columns=(0,)
        )
        assert_exact((inputs, targets, times), data.load_forecast_case(0))
        static, _ = _values(i, gas)
        rows = tuple(data.grid.logical_indices.numpy().T)
        np.testing.assert_array_equal(regions, static[rows])
        active = data.project_to_active_cells(inputs, batched=False)
        assert not torch.equal(active[:, 0, :1], regions)

    cfg = _config(root, tmp_path / "full", mode)
    region = dict(channel="permx", multiplier=2.0)
    time = dict(axis="days", breaks=[4.0, 8.0], weights=[1.0, 3.0, 0.0])
    term = dict(field="SWAT", region=region, time=time)
    opts = cfg["training"]
    opts.update(epochs=2, sample_weights=[term])
    train(cfg)
    run = tmp_path / "split"
    cfg["case"]["run_root"] = str(run)
    opts.update(stop_after_epoch=1)
    train(cfg)
    opts.update(stop_after_epoch=2, resume=True)
    saved = _published(run)
    for changed in (
        [],
        [term | {"region": region | {"multiplier": 3.0}}],
        [term | {"time": time | {"breaks": [5.0, 8.0]}}],
    ):
        with pytest.raises(ValueError, match="Resume training"):
            train(cfg | {"training": opts | {"sample_weights": changed}})
        assert _published(run) == saved
    train(cfg)
    full, resumed = [
        torch.load(path / "latest.pt", weights_only=True)
        for path in (tmp_path / "full", run)
    ]
    for key in ("history", "field_state", "optimizer_state", "scheduler_state"):
        assert_exact(resumed[key], full[key])
    for epoch in resumed["history"]:
        assert "sample_weights" in epoch["train"]
        assert "sample_weights" not in epoch["validation"]

    # Rescore the same weights without the training policy, including the final
    # lead whose temporal weight was zero during optimization.
    best = torch.load(run / "best.pt", weights_only=True)
    for split in ("val", "test"):
        data = open_field_dataset(root, mode, split=split)
        model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
        model.load_state_dict(best["field_state"])
        reference = run_forecast_epoch(
            model,
            data,
            device="cpu",
            min_reference_norm=best["training"]["relative_l2_min_norm"],
        )
        report = evaluate(dict(case=cfg["case"], split=split, device="cpu"))
        assert "sample_weights" not in report
        for key in ("field", "field_loss", "by_report"):
            assert_exact(report[key], reference[key])
            if split == "val":
                logged = resumed["history"][best["epoch"] - 1]["validation"]
                assert_exact(logged[key], reference[key])


def test_selected_weighted_field(tmp_path):
    """Use one explicit weight per forecast lead after choosing a single target."""
    root = _corpus(tmp_path, True)
    cfg = _config(root, tmp_path / "run", "fixed_native")
    cfg["case"]["target_fields"] = ["swat"]
    time = dict(axis="lead", weights=[1, 2, 0, 1])
    cfg["training"]["sample_weights"] = [dict(field="PRESSURE", time=time)]
    with pytest.raises(ValueError, match="selected field"):
        train(cfg)
    cfg["training"]["sample_weights"] = [dict(field="SWAT", time=time)]
    train(cfg)
    report = evaluate(dict(case=cfg["case"], split="test", device="cpu"))
    assert list(report["field"]) == ["swat"]
    assert report["field"]["swat"]["count"] == 21 * 4
