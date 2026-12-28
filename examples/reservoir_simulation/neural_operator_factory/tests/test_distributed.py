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


"""Compare two-rank reservoir training and held-out scoring with serial references."""

import json
import os
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from nof import experiment
from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.field import open_field_dataset
from nof.field_bounds import build_field_bounds
from nof.forecast import run_forecast_epoch
from nof.sample_weights import build_sample_weights
from nof.spatial_losses import SpatialLoss, resolve_spatial_losses

from .distributed_fixture import prepare_training
from .test_resume import assert_exact


def _evaluation_config(cfg, split):
    """Test output clipping separately from the training penalty and feedback."""
    options = dict(case=cfg["case"], device="cpu", split=split)
    if split == "test" and cfg["training"]["field_bounds"]:
        options["field_bounds"] = [dict(field="SWAT", lower=1.0, clip_output=True)]
    return options


def _worker(rank, cfg, root):
    """Record cases actually visited, files published and each replica's final state."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / "rendezvous").as_uri(),
        timeout=timedelta(seconds=60),
    )
    visits = {"train": [], "val": [], "test": []}
    writes = []
    models = []
    load_case = PreparedReservoirDataset.load_forecast_case
    build = experiment._models
    replace = os.replace

    def read(data, index, **kwargs):
        visits[data.mode].append(data.case_names[index])
        return load_case(data, index, **kwargs)

    def capture(*args, **kwargs):
        built = build(*args, **kwargs)
        models.append(built[:2])
        return built

    def publish(source, destination, **kwargs):
        path = Path(destination)
        if path.parent == root / "run":
            writes.append(path.name)
        return replace(source, destination, **kwargs)

    try:
        with (
            patch.object(PreparedReservoirDataset, "load_forecast_case", read),
            patch.object(experiment, "_models", capture),
            patch.object(os, "replace", publish),
        ):
            result = experiment.train(cfg)
            field, head = models[0]
            evaluation = experiment.evaluate(_evaluation_config(cfg, "test"))
        cfg["training"]["seed"] += rank
        with pytest.raises(
            ValueError, match="Distributed workers disagree on training configuration"
        ):
            experiment.train(cfg)
        torch.save(
            {
                "result": result,
                "evaluation": evaluation,
                "visits": visits,
                "writes": writes,
                "field": field.state_dict(),
                "head": head.state_dict(),
            },
            root / f"rank-{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _reference(cfg):
    """Compute each case gradient independently, then form two matched Adam updates."""
    opts = cfg["training"]
    torch.manual_seed(opts["seed"])
    data = open_field_dataset(cfg["case"]["corpus_root"], cfg["mapping"]["mode"])
    terms = resolve_spatial_losses(
        opts["spatial_losses"], [c.keyword.upper() for c in data.target_channel_specs]
    )
    spatial = SpatialLoss(terms, data) if terms else None
    bounds = build_field_bounds(opts["field_bounds"], data, training=True)
    samples = build_sample_weights(opts["sample_weights"], data)
    field_total = 0.0
    violations = []
    penalties = []
    spec = {key: cfg[key] for key in ("arch", "mapping", "well")}
    field, head, read_wells, feedback, _ = experiment._models(
        cfg["case"], spec, data, torch.device("cpu")
    )
    parameters = [*field.parameters(), *head.parameters()]
    # Identify protected branches by module ownership, independently of the trainer.
    protected = {
        p
        for name, module in field.named_modules()
        if name.split(".")[-1] in {"branch1", "branch2"}
        for p in module.parameters()
    }
    groups = [
        {
            "params": [
                p for p in field.parameters() if p.requires_grad and p not in protected
            ],
            "weight_decay": opts["field_weight_decay"],
        },
        {
            "params": [
                p for p in field.parameters() if p.requires_grad and p in protected
            ],
            "weight_decay": 0.0,
        },
        {"params": list(head.parameters()), "weight_decay": opts["well_weight_decay"]},
    ]
    adam = torch.optim.Adam(groups, lr=opts["learning_rate"])
    # With no learning rate or momentum, SGD exposes a case's gradient without
    # changing either the input weights of the next case or any Adam state.
    probe = torch.optim.SGD(parameters, lr=0.0)
    order = torch.randperm(
        len(data), generator=torch.Generator().manual_seed(opts["seed"])
    ).tolist()
    cases = [data.case_names[i] for i in order]
    assert cases[0] == "case1" and set(cases[1:]) == {"case4", "case6"}
    for start in range(0, len(cases), 2):
        group = cases[start : start + 2]
        sums = [None] * len(parameters)
        for case in group:
            report = run_forecast_epoch(
                field,
                data.for_case(case),
                device="cpu",
                optimizer=probe,
                spatial_loss=spatial,
                field_bounds=bounds,
                sample_weights=samples,
                well_model=head,
                well_cases=read_wells,
                feedback=feedback,
                well_loss_weight=cfg["well"]["loss_weight"],
                field_weights=experiment._field_weights(opts, data),
                field_loss_types=[
                    opts["field_losses"][s.keyword.upper()]
                    for s in data.target_channel_specs
                ],
                min_reference_norm=1e-3,
            )
            field_total += report["field_loss"]
            if spatial is not None:
                penalties.append(report["spatial_loss"])
            if bounds is not None:
                violations.append(report["bounds_loss"])
            for i, parameter in enumerate(parameters):
                if parameter.grad is not None:
                    if sums[i] is None:
                        sums[i] = parameter.grad.clone()
                    else:
                        sums[i].add_(parameter.grad)
        for parameter, total in zip(parameters, sums, strict=True):
            parameter.grad = None if total is None else total.div_(len(group))
        torch.nn.utils.clip_grad_norm_(
            parameters, opts["grad_clip_norm"], error_if_nonfinite=True
        )
        adam.step()
    return cases, field, head, adam, penalties, violations, field_total / len(cases)


def _compare(actual, expected):
    """Check identities/counts exactly and allow floating-point reduction roundoff."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k, v in expected.items():
            _compare(actual[k], v)
    elif isinstance(expected, list):
        for a, e in zip(actual, expected, strict=True):
            _compare(a, e)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-9, rel=1e-10)
    else:
        assert actual == expected


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo"
)
@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
@pytest.mark.parametrize(
    "mapping,spatial,bounded,weighted",
    [
        ("fixed_native", False, False, False),
        ("fixed_hydraulic", False, False, False),
        ("fixed_hydraulic", True, False, False),
        ("fixed_hydraulic", True, True, False),
        ("fixed_hydraulic", True, True, True),
    ],
)
def test_two_rank_field_and_well_forecasts(
    tmp_path, gas, mapping, spatial, bounded, weighted
):
    """Match field/head updates and score exactly the eligible observations on uneven shards."""
    cfg = prepare_training(tmp_path, gas, mapping=mapping, region=weighted)
    _check_two_ranks(tmp_path, cfg, gas, spatial, bounded, weighted)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo"
)
@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_two_rank_well_windows(tmp_path, gas):
    """Include a partial final block in the gradient and held-out comparisons."""
    cfg = prepare_training(tmp_path, gas, mapping="fixed_hydraulic", region=True)
    cfg["arch"].update(input_window=2, output_window=3)
    _check_two_ranks(tmp_path, cfg, gas, spatial=True, bounded=True, weighted=True)


def _check_two_ranks(tmp_path, cfg, gas, spatial, bounded, weighted):
    if weighted:
        cfg["training"]["sample_weights"] = [
            dict(
                field="SWAT",
                region=dict(channel="rock", multiplier=2),
                time=dict(axis="lead", weights=[1, 2, 3, 0]),
            )
        ]
    if bounded:
        cfg["training"]["field_bounds"] = [
            dict(
                field="SWAT",
                lower=0.95,
                penalty_weight=0.25,
                clip_feedback=True,
                clip_output=True,
            )
        ]
    if spatial:
        cfg["training"]["spatial_losses"] = [
            dict(field="SWAT", kind="jump", weight=0.1),
            dict(field="SWAT", kind="integral", measure="pore_volume", weight=0.5),
        ]
    torch.multiprocessing.spawn(_worker, (cfg, tmp_path), nprocs=2)
    workers = [
        torch.load(tmp_path / f"rank-{r}.pt", weights_only=True) for r in range(2)
    ]
    run = tmp_path / "run"
    state = torch.load(run / "latest.pt", weights_only=True)
    assert state["kind"] == "distributed_training" and state["world_size"] == 2
    cases, field, head, adam, penalties, violations, mean_loss = _reference(cfg)
    _compare(state["field_state"], field.state_dict())
    _compare(state["well_state"], head.state_dict())
    # The saved scheduler has advanced one epoch; Adam moment tensors describe
    # the two completed updates and can be compared independently of the new LR.
    _compare(state["optimizer_state"]["state"], adam.state_dict()["state"])
    assert any(
        adam.state[p]["step"] == 2 for p in field.parameters() if p in adam.state
    )
    assert {
        int(adam.state[p]["step"]) for p in head.parameters() if p in adam.state
    } == {1}
    for rank in workers:
        assert_exact(rank["field"], state["field_state"])
        assert_exact(rank["head"], state["well_state"])
    _compare(workers[0]["result"], workers[1]["result"])
    _compare(workers[0]["evaluation"], workers[1]["evaluation"])
    assert {"best.pt", "latest.pt", "test_metrics.json"} <= set(workers[0]["writes"])
    assert workers[1]["writes"] == []
    epoch = json.loads((run / "epochs.jsonl").read_text())
    assert epoch["train"]["field_loss"] == pytest.approx(mean_loss)
    assert ("sample_weights" in epoch["train"]) == weighted
    assert "sample_weights" not in epoch["validation"]
    if bounded:
        assert len(violations) == len(cases) and sum(violations) > 0
        assert epoch["train"]["bounds_loss"] == pytest.approx(
            sum(violations) / len(cases)
        )
    else:
        assert "bounds_loss" not in epoch["train"]
    if spatial:
        assert len(penalties) == len(cases)
        assert epoch["train"]["spatial_loss"] == pytest.approx(
            sum(penalties) / len(cases)
        )
    else:
        assert "spatial_loss" not in epoch["train"]
    assert (
        epoch["train"]["optimizer_updates"] == 2 and epoch["train"]["case_ids"] == cases
    )
    for i, rank in enumerate(workers):
        assert rank["visits"]["train"] == cases[i::2]
        assert rank["visits"]["val"] == ["case0"][i::2]
        assert rank["visits"]["test"] == ["case2", "case3", "case5"][i::2]
    assert epoch["validation"]["case_ids"] == ["case0"]
    test = workers[0]["evaluation"]
    assert test["case_ids"] == ["case2", "case3", "case5"]
    assert test["by_case_well"]["case5"] == {}
    assert test["wells"]["BHP"]["count"] and test["wells"]["WWPR"]["count"]
    assert (
        test["reported_bhp_source"] == "learned"
        and test["bhp_feedback"]["accepted"] > 0
    )
    test_count = 80 if cfg["mapping"]["mode"] == "fixed_hydraulic" else 84
    for split, report, count in (
        ("val", epoch["validation"], 28),
        ("test", test, test_count),
    ):
        serial = experiment.evaluate(_evaluation_config(cfg, split))
        if bounded and split == "test":
            assert report["field_bounds"] == serial["field_bounds"]
            assert report["field_bounds"][0]["clip_output"]
            assert not report["field_bounds"][0]["clip_feedback"]
        for key in (
            "field",
            "wells",
            "case_ids",
            "by_report",
            "by_case_well",
            "well_coverage",
            "bhp_feedback",
            "field_loss",
            "well_loss",
        ):
            _compare(report[key], serial[key])
        if split == "test":
            _compare(report["well_ratios"], serial["well_ratios"])
            assert set(report["well_ratios"]) == ({"WWCT", "WGOR"} if gas else {"WWCT"})
            assert all(r["eligible_count"] > 0 for r in report["well_ratios"].values())
        assert all(m["count"] == count for m in report["field"].values())
    cfg["training"]["resume"] = True
    with pytest.raises(ValueError, match="(?i)distributed|training checkpoint"):
        experiment.train(cfg)
