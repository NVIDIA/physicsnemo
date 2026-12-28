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


"""Verify same-world-size restart in new workers on a shared-grid well/field forecast."""

import json
from datetime import timedelta
from hashlib import sha256
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from nof import experiment
from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.models.unet_operator import FieldOperator

from .distributed_fixture import prepare_training
from .test_resume import assert_exact


def _start_group(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=path.as_uri(),
        timeout=timedelta(seconds=90),
    )


def _run(rank, cfg, root, stage):
    """Record actual rank-local case order and training randomness in fresh workers."""
    _start_group(rank, root / f"rendezvous-{stage}")
    try:
        cfg["case"]["run_root"] = str(root / ("full" if stage == "full" else "split"))
        cfg["training"].update(
            epochs=3,
            stop_after_epoch=1 if stage == "first" else None,
            resume=stage == "resume",
        )
        predict = FieldOperator.forward
        load_case = PreparedReservoirDataset.load_forecast_case
        draws, visits = [], []

        def perturb(*args, **kwargs):
            value = predict(*args, **kwargs)
            if torch.is_grad_enabled():
                # Make rank-local random state observable in actual optimizer updates.
                noise = torch.rand(())
                draws.append(noise.item())
                value = value + 0.01 * noise
            return value

        def read(data, index):
            if data.mode == "train":
                visits.append(data.case_names[index])
            return load_case(data, index)

        with (
            patch.object(FieldOperator, "forward", perturb),
            patch.object(PreparedReservoirDataset, "load_forecast_case", read),
        ):
            training = experiment.train(cfg)
        score = (
            experiment.evaluate({"case": cfg["case"], "device": "cpu", "split": "test"})
            if stage != "first"
            else None
        )
        torch.save(
            (visits, draws, training, score),
            root / f"{stage}-{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo"
)
@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_resume_matches_two_rank_trajectory(tmp_path, gas):
    """Match training and held-out scores across an actual two-process restart."""
    cfg = prepare_training(tmp_path, gas)
    for stage in ("full", "first", "resume"):
        torch.multiprocessing.spawn(_run, (cfg, tmp_path, stage), nprocs=2)
        if stage == "first":
            first = _load(tmp_path / "split" / "latest.pt")
            assert first["epoch"] == 1 and first["scheduler_state"]["T_max"] == 3
            states = first["rng_state"]["by_rank"]
            assert [s["rank"] for s in states] == [0, 1]
            assert not torch.equal(states[0]["torch_cpu"], states[1]["torch_cpu"])

    full, split = tmp_path / "full", tmp_path / "split"
    state, reference = _load(split / "latest.pt"), _load(full / "latest.pt")
    for folder, checkpoint in ((split, state), (full, reference)):
        assert (
            checkpoint.pop("best_sha256")
            == sha256((folder / "best.pt").read_bytes()).hexdigest()
        )
    assert_exact(state, reference)
    assert_exact(_load(split / "best.pt"), _load(full / "best.pt"))
    assert state["epoch"] == 3 and state["scheduler_state"]["last_epoch"] == 3
    assert (
        max(v["step"].item() for v in state["optimizer_state"]["state"].values()) == 6
    )
    for key in ("field_state", "well_state"):
        assert any(not torch.equal(t, first[key][k]) for k, t in state[key].items())
    history = state["history"]
    assert (split / "epochs.jsonl").read_bytes() == (full / "epochs.jsonl").read_bytes()
    assert [row["epoch"] for row in history] == [1, 2, 3]
    orders = [row["train"]["case_ids"] for row in history]
    assert len({tuple(order) for order in orders}) > 1
    for rank in range(2):
        expected = _load(tmp_path / f"full-{rank}.pt")
        before = _load(tmp_path / f"first-{rank}.pt")
        after = _load(tmp_path / f"resume-{rank}.pt")
        assert (
            before[0] + after[0]
            == expected[0]
            == [case for order in orders for case in order[rank::2]]
        )
        assert before[1] and after[1] and before[1] + after[1] == expected[1]
        assert_exact(after[2:], expected[2:])
    report = json.loads((split / "test_metrics.json").read_text())
    assert report == json.loads((full / "test_metrics.json").read_text())
    assert report["case_ids"] == ["case2", "case3", "case5"]
    assert report["forecast_report_ids"] == [2, 3, 4, 5]
    assert set(report["field"]) == (
        {"pressure", "swat", "sgas"} if gas else {"pressure", "swat"}
    )
    assert all(m["count"] == 84 for m in report["field"].values())
    assert all(m["count"] > 0 for m in report["wells"].values())
    assert (
        report["reported_bhp_source"] == "learned"
        and report["bhp_feedback_source"] == "analytic"
    )
    assert report["by_case_well"]["case5"] == {}


def _check_admission(rank, cfg, root):
    """Keep an interrupted publication intact until every rank admits the checkpoint."""
    _start_group(rank, root / "rendezvous")
    try:
        result = experiment.train(cfg)
        cfg["training"]["resume"] = True
        run = root / "run"
        latest, best, pending, log = [
            run / name
            for name in ("latest.pt", "best.pt", ".best.pending.pt", "epochs.jsonl")
        ]
        if rank == 0:
            saved = latest.read_bytes()
            expected_log = log.read_bytes()
            best.rename(pending)
            log.write_bytes(b"interrupted")
        for change in (
            "legacy",
            "world size",
            "rank absent",
            "rank duplicate",
            "invalid RNG",
        ):
            if rank == 0:
                latest.write_bytes(saved)
                state = _load(latest)
                if change == "legacy":
                    state["schema_version"] = 1
                    state["rng_state"].pop("by_rank")
                elif change == "world size":
                    state["world_size"] += 1
                elif change == "rank absent":
                    state["rng_state"]["by_rank"].pop()
                elif change == "rank duplicate":
                    state["rng_state"]["by_rank"][1]["rank"] = 0
                else:
                    state["rng_state"]["by_rank"][1]["torch_cpu"] = torch.zeros(
                        1, dtype=torch.uint8
                    )
                torch.save(state, latest)
                digest = sha256(latest.read_bytes()).digest()
            dist.barrier()
            with pytest.raises(
                (ValueError, RuntimeError),
                match="(?i)checkpoint|rank|world|RNG|generator|random",
            ):
                experiment.train(cfg)
            dist.barrier()
            if rank == 0:
                assert sha256(latest.read_bytes()).digest() == digest
                assert (
                    pending.is_file()
                    and not best.exists()
                    and log.read_bytes() == b"interrupted"
                )
        if rank == 0:
            latest.write_bytes(saved)
        dist.barrier()
        assert experiment.train(cfg) == result
        if rank == 0:
            assert best.is_file() and not pending.exists()
            assert log.read_bytes() == expected_log and latest.read_bytes() == saved
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo"
)
def test_two_rank_checkpoint_admission_and_publication(tmp_path):
    """Reject incompatible states before repair and recover an admitted completed epoch."""
    cfg = prepare_training(tmp_path, False)
    torch.multiprocessing.spawn(_check_admission, (cfg, tmp_path), nprocs=2)
