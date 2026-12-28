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
"""Exercise field-only spatial FNO forecasts on original active cells."""

import json

import pytest
import torch
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepare_wells import prepare_well_corpus
from nof.experiment import evaluate, train
from nof.field import build_field_operator, open_field_dataset
from nof.forecast import run_forecast_epoch
from nof.models import build_field_model

from .reservoir_cli_fixture import FIELD_OVERRIDES, write_simulation_cases
from .test_prepared_field import _compose

_FIELDS = [
    ("pressure",),
    ("swat",),
    ("sgas",),
    ("pressure", "swat"),
    ("pressure", "swat", "sgas"),
]
_MAPPINGS = ("dense", "fixed_native", "fixed_geometric")


def _prepare(root, fields):
    raw, corpus = root / "raw", root / "fields"
    write_simulation_cases(raw, gas="sgas" in fields)
    overrides = [
        *FIELD_OVERRIDES,
        f"case.simulation_root={raw}",
        f"case.corpus_root={corpus}",
        "case.report_steps=[0,1,2,3,4,5]",
        "case.split_sizes=[1,1,1]",
    ]
    if len(fields) == 1:
        name = fields[0]
        overrides.append(
            f"case.targets=[{{name:{name},source:restart,keyword:{name.upper()}}}]"
        )
    stage = "prepare_oil_water" if fields == ("pressure", "swat") else "prepare"
    prepare_reservoir_corpus(_compose(stage, overrides))
    return corpus


@pytest.fixture(scope="module", params=_FIELDS, ids=lambda fields: "-".join(fields))
def field_corpus(tmp_path_factory, request):
    """Prepare each target schema once for the three representations."""
    fields = request.param
    return _prepare(tmp_path_factory.mktemp("fields"), fields), fields


@pytest.fixture(scope="module")
def joint_corpus(tmp_path_factory):
    """Provide one three-field ensemble for rollout and compatibility checks."""
    return _prepare(tmp_path_factory.mktemp("joint"), ("pressure", "swat", "sgas"))


def _small_fno():
    """Keep the four Fourier layers while reducing the grid-test model width."""
    return [
        "model=fno3d",
        "device=cpu",
        "training.epochs=1",
        "arch.width=4",
        "arch.decoder.width=4",
        "arch.branch1.layers.modes=[1,1,1]",
    ]


def _config(root, run, mode):
    options = [
        *_small_fno(),
        "well=off",
        f"mapping.mode={mode}",
        f"case.corpus_root={root}",
        f"case.run_root={run}",
    ]
    if mode == "fixed_geometric":
        options.append("mapping.latent_shape=[3,3,3]")
    return _compose("train", options)


@pytest.mark.parametrize("mode", _MAPPINGS)
def test_fno3d_train_restore_evaluate(tmp_path, field_corpus, mode):
    """Restore trained Fourier weights and score each requested field in physical units."""
    root, fields = field_corpus
    run = tmp_path / "run"
    cfg = _config(root, run, mode)
    dataset = open_field_dataset(root, mode)
    torch.manual_seed(cfg["training"]["seed"])
    initial = build_field_operator(cfg["arch"], dataset, **cfg["mapping"])
    core = initial if mode == "dense" else initial.model
    assert core.trunk is None and not core.has_branch2
    assert len(core.branch1.spectral_convs) == 4
    result = train(cfg)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    assert result["best_epoch"] == checkpoint["epoch"] == 1
    assert checkpoint["well_state"] is None
    assert checkpoint["spec"]["arch"]["kind"] == "fno3d"
    assert checkpoint["identity"]["forcing_order"] == ["log_permx", "time"]
    assert checkpoint["identity"]["target_order"] == list(fields)
    assert any(
        not torch.equal(value, checkpoint["field_state"][name])
        for name, value in initial.named_parameters()
        if ".spectral_convs." in name
    )
    log = json.loads((run / "epochs.jsonl").read_text())
    assert log["train"]["optimizer_updates"] == 1
    assert log["validation"]["case_ids"] == ["case0"]
    options = [f"case.corpus_root={root}", f"case.run_root={run}", "device=cpu"]
    report = evaluate(_compose("evaluate", options))
    assert report["epoch"] == 1 and report["well_mode"] == "off"
    assert report["case_ids"] == ["case2"] and report["seed_report_id"] == 0
    assert report["forecast_report_ids"] == [1, 2, 3, 4, 5]
    assert tuple(report["field"]) == fields
    for metrics in report["field"].values():
        assert metrics["count"] == 35  # Seven active cells at five forecast leads.
        assert 0 <= metrics["mae"] <= metrics["rmse"] + 1e-10


@pytest.mark.parametrize("mode", _MAPPINGS)
def test_fno3d_free_running(tmp_path, joint_corpus, mode, monkeypatch):
    """Intervene on one prediction and on future observations in separate rollouts."""
    cfg = _config(joint_corpus, tmp_path / "run", mode)
    data = open_field_dataset(joint_corpus, mode, split="test")
    torch.manual_seed(42)
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])

    def trace(perturb=False):
        packed, predictions = [], []

        def observe(_module, args, output):
            packed.append(data.project_to_active_cells(args[0]).detach().clone())
            if perturb and not predictions:
                output = output + 10
            predictions.append(data.project_to_active_cells(output).detach().clone())
            return output

        with model.register_forward_hook(observe):
            run_forecast_epoch(model, data, device="cpu")
        return packed, predictions

    inputs, targets, _ = data.load_forecast_case(0)
    forcing = data.project_to_active_cells(inputs, batched=False)[None]
    seed = data.project_to_active_cells(targets, batched=False)[None, ..., :1, :]
    packed, baseline = trace()
    assert len(baseline) == 5
    for lead, values in enumerate(packed):
        prior = baseline[lead - 1] if lead else seed
        assert baseline[lead].shape == (1, 7, 1, 3)
        expected = torch.cat((forcing[..., lead : lead + 1, :], prior), dim=-1)
        torch.testing.assert_close(values, expected, atol=0, rtol=0)

    changed_inputs, changed = trace(perturb=True)
    torch.testing.assert_close(changed[0], baseline[0] + 10, atol=0, rtol=0)
    torch.testing.assert_close(changed_inputs[1][..., -3:], changed[0], atol=0, rtol=0)
    assert not torch.equal(changed[1], baseline[1])

    load_case = data.load_forecast_case

    def changed_truth(index):
        inputs, targets, times = load_case(index)
        targets = targets.clone()
        targets[..., 1:, :] += 100
        return inputs, targets, times

    monkeypatch.setattr(data, "load_forecast_case", changed_truth)
    _, forecasts = trace()
    for actual, expected in zip(forecasts, baseline, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_fno3d_scalar_corpus_cannot_prepare_wells(tmp_path):
    """The temporal well model requires both pressure and saturation near completions."""
    fields = _prepare(tmp_path, ("pressure",))
    with pytest.raises(
        ValueError, match="Well preparation needs physical PRESSURE/SWAT"
    ):
        prepare_well_corpus(tmp_path / "raw", fields, tmp_path / "wells")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"input_window": 2}, "input_window=1"),
        ({"output_window": 2}, "output_window=1"),
        ({"dimension": 2}, "three spatial dimensions"),
        ({"trunk": {"input_type": "time"}}, "single spatial branch"),
    ],
)
def test_fno3d_rejects_incompatible_architecture(change, message):
    """Report unsupported histories, forecast windows or operators before training."""
    arch = _compose("field", ["model=fno3d"])["arch"]
    with pytest.raises(ValueError, match=message):
        build_field_model({**arch, **change})


def test_fno3d_single_layer_grid_and_one_report():
    """A scalar forecast preserves singleton grid and lead axes with multiple cases."""
    arch = _compose(
        "field", ["model=fno3d", "arch.width=4", "arch.branch1.layers.modes=[1,1,1]"]
    )["arch"]
    model = build_field_model({**arch, "out_channels": 1})
    packed = torch.randn(2, 3, 4, 1, 1, 3)
    assert model(packed, target_times=torch.tensor([1.0])).shape == (2, 3, 4, 1, 1, 1)
    with pytest.raises(ValueError, match="one scheduled report"):
        model(packed, target_times=torch.tensor([1.0, 2.0]))
    with pytest.raises(ValueError, match="forcing"):
        model(packed.expand(-1, -1, -1, -1, 2, -1))


def test_fno3d_restore_checks_forcing_order(tmp_path, joint_corpus):
    """Reject a reordered forcing contract even when input tensor sizes still match."""
    run = tmp_path / "run"
    train(_config(joint_corpus, run, "dense"))
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    checkpoint["identity"]["forcing_order"].reverse()
    torch.save(checkpoint, run / "best.pt")
    cfg = _compose(
        "evaluate",
        [f"case.corpus_root={joint_corpus}", f"case.run_root={run}", "device=cpu"],
    )
    with pytest.raises(ValueError, match="differ from the selected checkpoint"):
        evaluate(cfg)


@pytest.mark.parametrize(
    "shape, target_shape, argument, expected",
    [
        ((2, 3, 4, 1, 3), (1,), "x", "(B, I, J, K, 1, forcing + state)"),
        ((2, 3, 4, 1, 2, 3), (1,), "x", "(B, I, J, K, 1, forcing + state)"),
        ((2, 3, 4, 1, 1, 1), (1,), "x", "(B, I, J, K, 1, forcing + state)"),
        ((2, 3, 4, 1, 1, 3), (2,), "target_times", "(1,) or (1, 1)"),
    ],
)
def test_fno3d_shape_errors_identify_expected_and_actual(
    shape, target_shape, argument, expected
):
    """Reject malformed packed data at the public boundary with useful diagnostics."""
    arch = _compose("train", _small_fno())["arch"]
    model = build_field_model({**arch, "out_channels": 1})
    with pytest.raises(ValueError) as error:
        model(torch.zeros(shape), target_times=torch.zeros(target_shape))
    actual = shape if argument == "x" else target_shape
    assert f"{argument}: Expected tensor of shape {expected}" in str(error.value)
    assert f"but got tensor of shape {actual}" in str(error.value)
