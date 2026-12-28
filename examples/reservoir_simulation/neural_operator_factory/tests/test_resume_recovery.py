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

"""Exercise epoch-boundary recovery and admission using the public training entry point."""

import json
import os
import shutil
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from filelock import FileLock
from nof import experiment
from nof.data.prepared_artifact import file_sha256

from .test_experiment import _small
from .test_prepare_wells import _fields, _sources
from .test_prepared_field import _compose


@pytest.fixture(scope="module")
def stopped_run(tmp_path_factory):
    """Produce a field-only first epoch with the final three-epoch cosine schedule."""
    root = tmp_path_factory.mktemp("resume")
    raw, fields, run = (root / name for name in ("sources", "fields", "run"))
    _sources(raw, False, empty=True)
    _fields(raw, fields, False, "[0,1,2,3,4,5]")
    cfg = _compose(
        "train",
        [
            *_small(),
            "well=off",
            "device=cpu",
            "mapping.mode=fixed_native",
            f"case.corpus_root={fields}",
            f"case.run_root={run}",
        ],
    )
    cfg["training"].update(epochs=3, stop_after_epoch=1)
    experiment.train(cfg)
    return cfg


@pytest.fixture
def continuation(stopped_run, tmp_path):
    """Give each fault injection an independent copy of the committed first epoch."""
    cfg = deepcopy(stopped_run)
    run = tmp_path / "continue"
    shutil.copytree(cfg["case"]["run_root"], run)
    cfg["case"]["run_root"] = str(run)
    cfg["training"].update(resume=True, stop_after_epoch=None)
    return cfg, run


def _published(run):
    return {
        name: file_sha256(run / name)
        for name in ("latest.pt", "best.pt", "epochs.jsonl")
    }


@pytest.mark.parametrize("change", ["epochs", "seed", "geometry", "source"])
def test_incompatible_resume_preserves_run(continuation, tmp_path, change):
    """Refuse a different optimization schedule, model mapping or source manifest."""
    cfg, run = continuation
    original = _published(run)
    if change in {"epochs", "seed"}:
        cfg["training"][change] += 1
    elif change == "geometry":
        cfg["mapping"]["mode"] = "dense"
    else:
        fields = tmp_path / "different-source"
        shutil.copytree(cfg["case"]["corpus_root"], fields)
        manifest = fields / "manifest.json"
        with manifest.open("ab") as fp:
            fp.write(b"\n")
        cfg["case"]["corpus_root"] = str(fields)
    with pytest.raises(ValueError):
        experiment.train(cfg)
    assert _published(run) == original


def test_optimizer_scheduler_disagreement_refused(continuation):
    """Reject a checkpoint whose scheduler and optimizer propose different next steps."""
    cfg, run = continuation
    latest = torch.load(run / "latest.pt", weights_only=True)
    latest["scheduler_state"]["_last_lr"][0] *= 2
    torch.save(latest, run / "latest.pt")
    original = _published(run)
    with pytest.raises(ValueError, match="scheduler|learning rate"):
        experiment.train(cfg)
    assert _published(run) == original


def test_inference_checkpoint_only(continuation):
    """The selected weights still evaluate when no optimizer checkpoint exists."""
    cfg, run = continuation
    (run / "latest.pt").unlink()
    best_sha = file_sha256(run / "best.pt")
    report = experiment.evaluate(
        {"case": cfg["case"], "device": "cpu", "split": "test"}
    )
    assert report["epoch"] == 1 and report["well_mode"] == "off"
    assert all(metric["count"] > 0 for metric in report["field"].values())
    with pytest.raises((ValueError, FileNotFoundError)):
        experiment.train(cfg)
    assert file_sha256(run / "best.pt") == best_sha
    assert not (run / "latest.pt").exists()


def test_exclusive_writer(continuation):
    """A second trainer cannot change any published checkpoint or metric record."""
    cfg, run = continuation
    original = _published(run)
    with FileLock(run / ".train.lock", timeout=0):
        with pytest.raises(ValueError, match="another trainer"):
            experiment.train(cfg)
    assert _published(run) == original


def test_damaged_best_refused(continuation):
    """A committed best snapshot cannot silently be replaced with unrelated weights."""
    cfg, run = continuation
    (run / "best.pt").write_bytes(b"incomplete")
    original = _published(run)
    with pytest.raises(ValueError):
        experiment.train(cfg)
    assert _published(run) == original


@pytest.mark.parametrize("destination", ["latest.pt", "best.pt", "epochs.jsonl"])
def test_interrupted_publication_recovers(continuation, destination, monkeypatch):
    """Recover each side of the checkpoint commit and rebuild the public metric log."""
    cfg, run = continuation
    cfg["training"]["stop_after_epoch"] = 2
    original_epoch = experiment.run_forecast_epoch

    def controlled_score(model, dataset, **kwargs):
        result = original_epoch(model, dataset, **kwargs)
        if dataset.mode == "val":
            # Epoch two must select and publish a new best checkpoint.
            result["field_loss"] = 0.0
        return result

    monkeypatch.setattr(experiment, "run_forecast_epoch", controlled_score)
    replace = os.replace

    def interrupt_replace(src, dst):
        if Path(dst) == run / destination:
            raise OSError("interrupted checkpoint publication")
        return replace(src, dst)

    open_path = Path.open

    def interrupt_append(path, mode="r", *args, **kwargs):
        if path == run / "epochs.jsonl" and mode == "ab":
            with open_path(path, mode) as stream:
                stream.write(b'{"epoch":')
            raise OSError("interrupted checkpoint publication")
        return open_path(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        if destination == "epochs.jsonl":
            patch.setattr(Path, "open", interrupt_append)
        else:
            patch.setattr(os, "replace", interrupt_replace)
        with pytest.raises(OSError, match="interrupted checkpoint publication"):
            experiment.train(cfg)
    expected = 1 if destination == "latest.pt" else 2
    assert torch.load(run / "latest.pt", weights_only=True)["epoch"] == expected
    # A torn, advanced log is never an authority for the resume epoch.
    with (run / "epochs.jsonl").open("a") as log:
        log.write('{"epoch":999')
    cfg["training"]["stop_after_epoch"] = None
    result = experiment.train(cfg)
    latest = torch.load(run / "latest.pt", weights_only=True)
    best = torch.load(run / "best.pt", weights_only=True)
    log = [json.loads(line) for line in (run / "epochs.jsonl").read_text().splitlines()]
    assert [entry["epoch"] for entry in log] == [1, 2, 3]
    assert latest["epoch"] == 3 and latest["history"] == log
    assert best["epoch"] == latest["best_epoch"] == result["best_epoch"] == 2
    assert file_sha256(run / "best.pt") == latest["best_sha256"]
    assert best["well_state"] is None

    def unexpected_update(*args, **kwargs):
        pytest.fail("completed resume invoked a training or validation epoch")

    monkeypatch.setattr(experiment, "run_forecast_epoch", unexpected_update)
    original = _published(run)
    assert experiment.train(cfg) == result
    assert _published(run) == original
