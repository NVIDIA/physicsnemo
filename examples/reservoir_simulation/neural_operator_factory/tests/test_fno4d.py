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

"""Check space-time Fourier forecasts with a causal report history on the original cells."""

import json

import pytest
import torch
from nof.experiment import evaluate, train
from nof.field import build_field_operator, open_field_dataset
from nof.forecast import run_forecast_epoch
from nof.models import build_field_model

from physicsnemo.experimental.models.xdeeponet.fno4d import FNO4DWrapper

from . import test_case_geometry_forecast as geometry_fixtures
from .test_feedback_preparation import _well_training_options
from .test_fno3d import _prepare
from .test_prepared_field import _compose

case_geometry_corpus = geometry_fixtures.case_geometry_corpus


def _small_fno4d():
    return [
        "model=fno4d",
        "device=cpu",
        "training.epochs=1",
        "arch.width=4",
        "arch.decoder.width=4",
        "arch.branch1.layers.modes=[1,1,1,2]",
    ]


@pytest.fixture(
    scope="module",
    params=[("swat",), ("pressure", "swat"), ("pressure", "swat", "sgas")],
    ids=["saturation", "oil-water", "oil-water-gas"],
)
def spacetime_fields(request, tmp_path_factory):
    """Prepare a separate simulator corpus for each ordered field selection."""
    fields = request.param
    return _prepare(tmp_path_factory.mktemp("spacetime-fields"), fields), fields


def _config(root, run, mode):
    options = [
        *_small_fno4d(),
        "well=off",
        f"mapping.mode={mode}",
        f"case.corpus_root={root}",
        f"case.run_root={run}",
    ]
    if mode == "fixed_geometric":
        options.append("mapping.latent_shape=[3,3,3]")
    return _compose("train", options)


@pytest.mark.parametrize("mode", ["dense", "fixed_native", "fixed_geometric"])
def test_space_time_train_and_restore(tmp_path, spacetime_fields, mode):
    """Fit the four-dimensional Fourier weights and score the restored model."""
    root, fields = spacetime_fields
    run = tmp_path / "run"
    cfg = _config(root, run, mode)
    data = open_field_dataset(root, mode)
    torch.manual_seed(cfg["training"]["seed"])
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    (operator,) = (m for m in model.modules() if isinstance(m, FNO4DWrapper))
    assert len(operator.fno.spec_encoder.spconv_layers) == 4
    before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if ".spconv_layers." in name
    }

    assert train(cfg)["best_epoch"] == 1
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    assert checkpoint["spec"]["arch"]["kind"] == "fno4d"
    assert checkpoint["spec"]["arch"]["input_window"] == 2
    assert checkpoint["identity"]["forcing_order"] == ["log_permx", "time"]
    assert checkpoint["identity"]["target_order"] == list(fields)
    assert any(
        not torch.equal(p, checkpoint["field_state"][n]) for n, p in before.items()
    )
    epoch = json.loads((run / "epochs.jsonl").read_text())
    assert epoch["train"]["optimizer_updates"] == 1
    evaluate_cfg = _compose(
        "evaluate", [f"case.corpus_root={root}", f"case.run_root={run}", "device=cpu"]
    )
    restored_validation = evaluate({**evaluate_cfg, "split": "val"})
    assert restored_validation["by_report"] == epoch["validation"]["by_report"]
    report = evaluate(evaluate_cfg)
    assert report["epoch"] == 1 and report["well_mode"] == "off"
    assert report["case_ids"] == ["case2"] and report["forecast_report_ids"] == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert list(report["field"]) == list(fields)
    for metric in report["field"].values():
        assert metric["count"] == 35  # Seven active cells at five forecast leads.
        assert 0 <= metric["mae"] <= metric["rmse"] + 1e-10


@pytest.mark.parametrize("mode", ["dense", "fixed_native"])
def test_closed_loop_history_is_causal(tmp_path, mode, monkeypatch):
    """Observe three real report slots, intervene on feedback, and change future truth."""
    fields = ("pressure", "swat")
    root = _prepare(tmp_path, fields)
    data = open_field_dataset(root, mode, split="test")
    cfg = _config(root, tmp_path / "run", mode)
    cfg["arch"]["input_window"] = 3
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

    inputs, targets, _clock = data.load_forecast_case(0)
    forcing = data.project_to_active_cells(inputs, batched=False).unsqueeze(0)
    seed = data.project_to_active_cells(targets[..., :1, :], batched=False).unsqueeze(0)
    history, forecasts = trace()
    assert len(forecasts) == 5
    for lead, actual in enumerate(history):
        segments = []
        for raw_index in range(lead - 2, lead + 1):
            index = max(0, raw_index)
            state = forecasts[index - 1] if index else seed
            segments.append(
                torch.cat((forcing[..., index : index + 1, :], state), dim=-1)
            )
        expected = torch.cat(segments, dim=-2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert forecasts[lead].shape == (1, 7, 1, len(fields))

    changed_history, changed_forecasts = trace(perturb=True)
    torch.testing.assert_close(changed_forecasts[0], forecasts[0] + 10, rtol=0, atol=0)
    torch.testing.assert_close(
        changed_history[1][..., -1:, -2:], changed_forecasts[0], rtol=0, atol=0
    )
    assert not torch.equal(changed_forecasts[1], forecasts[1])

    original = data.load_forecast_case

    def change_future_truth(index):
        x, y, times = original(index)
        y = y.clone()
        y[..., 1:, :] += 100
        return x, y, times

    monkeypatch.setattr(data, "load_forecast_case", change_future_truth)
    _, hidden_truth = trace()
    for actual, expected in zip(hidden_truth, forecasts, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def change_last_report_time(index):
        x, y, times = original(index)
        x, times = x.clone(), times.clone()
        clock = data.input_channel_names.index("time")
        x[..., -1, clock] += x[..., -1, clock] - x[..., -2, clock]
        times[-1] += times[-1] - times[-2]
        return x, y, times

    monkeypatch.setattr(data, "load_forecast_case", change_last_report_time)
    clock_history, clock_forecasts = trace()
    for actual, expected in zip(clock_history, history, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(clock_forecasts[:-1], forecasts[:-1], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(clock_forecasts[-1], forecasts[-1])


def test_hydraulic_learned_wells_with_spacetime_history(case_geometry_corpus, tmp_path):
    """Run learned responses and analytic feedback on changing grids, including empty wells."""
    fields, wells, gas = case_geometry_corpus
    cfg = _well_training_options(
        fields,
        wells,
        tmp_path / "run",
        "fixed_hydraulic",
        "analytic",
        model_options=_small_fno4d,
    )
    trained = train(cfg)
    report = evaluate({"case": cfg["case"], "device": "cpu", "split": "test"})
    assert trained["best_epoch"] == report["epoch"] == 1
    assert report["case_ids"] == ["case2", "case4"]
    assert report["reported_bhp_source"] == "learned"
    assert report["bhp_feedback_source"] == "analytic"
    assert report["bhp_feedback"]["accepted"] > 0
    assert report["by_case_well"]["case4"] == {}
    assert report["by_case_well"]["case2"]
    assert [s["report_id"] for s in report["by_report"]] == [2, 3, 4, 5]
    assert all(
        v["count"] == 40 for v in report["field"].values()
    )  # (6 + 4) active cells
    assert report["wells"]["BHP"]["count"] == 4
    assert report["wells"]["WWPR"]["count"] == 2
    assert ("WGPR" in report["wells"]) == gas


@pytest.mark.parametrize(
    "setting,value,message",
    [
        ("input_window", 1, "input_window"),
        ("output_window", 2, "output_window"),
        ("dimension", 4, "three spatial dimensions"),
    ],
)
def test_incompatible_space_time_contract(setting, value, message):
    """Reject unsupported spatial ranks and forecast windows at construction."""
    arch = _compose("field", ["model=fno4d"])["arch"]
    with pytest.raises(ValueError, match=message):
        build_field_model({**arch, setting: value}, in_channels=3)


def test_oldest_frame_influences_next_forecast():
    """The four-layer configuration uses an older report when predicting the next one."""
    _check_history_gradient(depth=4)


def test_two_layer_space_time_operator():
    """A two-layer configuration still models all three spatial axes and report time."""
    _check_history_gradient(depth=2)


def _check_history_gradient(depth):
    arch = _compose(
        "field", ["model=fno4d", f"arch.branch1.layers.num_fourier_layers={depth}"]
    )["arch"]
    arch.update(width=4, input_window=3, out_channels=1)
    arch["branch1"]["layers"]["modes"] = [1, 1, 1, 2]
    torch.manual_seed(42)
    model = build_field_model(arch, in_channels=3)
    assert isinstance(model, FNO4DWrapper)
    assert model.fno.dimension == 4
    assert len(model.fno.spec_encoder.spconv_layers) == depth
    packed = torch.randn(2, 3, 4, 2, 3, 3, requires_grad=True)
    time = torch.tensor([3.0])
    result = model(packed, target_times=time)
    assert result.shape == (2, 3, 4, 2, 1, 1)
    (gradient,) = torch.autograd.grad(result.square().sum(), packed)
    assert torch.isfinite(gradient).all()
    assert gradient[..., 0, :].abs().max() > 0


def test_changed_history_window_cannot_resume(tmp_path):
    """Refuse a different report history even when native parameter shapes match."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _config(root, tmp_path / "run", "dense")
    cfg["training"].update(epochs=2, stop_after_epoch=1)
    assert train(cfg)["epochs"] == 1
    cfg["training"].update(resume=True, stop_after_epoch=2)
    cfg["arch"]["input_window"] = 3
    with pytest.raises(ValueError, match="Resume spec differs"):
        train(cfg)


def test_known_next_report_time_conditions_the_forecast():
    """Holding the complete history fixed, change only the requested next report time."""
    arch = _compose("field", ["model=fno4d"])["arch"]
    arch["branch1"]["layers"]["modes"] = [1, 1, 1, 2]
    arch.update(width=4, out_channels=1)
    torch.manual_seed(42)
    model = build_field_model(arch, in_channels=3)
    packed = torch.randn(1, 2, 2, 2, 2, 3)
    time = torch.tensor([1.25])
    forecast = model(packed, target_times=time)
    torch.testing.assert_close(
        forecast, model(packed, target_times=time[:, None]), rtol=0, atol=0
    )
    assert not torch.equal(forecast, model(packed, target_times=time + 1))
    with pytest.raises(ValueError, match="scheduled target time"):
        model(packed)
    with pytest.raises(ValueError, match="scheduled target time"):
        model(packed, target_times=torch.tensor([1.25, 2.25]))


def _contract_model():
    """Use a small valid field composition for the model boundary checks."""
    arch = _compose(
        "field",
        [
            "model=fno4d",
            "arch.width=4",
            "arch.decoder.width=4",
            "arch.decoder.layers=1",
            "arch.branch1.layers.num_fourier_layers=1",
            "arch.branch1.layers.modes=[1,1,1,2]",
        ],
    )["arch"]
    arch["out_channels"] = 1
    return build_field_model(arch, in_channels=3)


@pytest.mark.parametrize(
    "shape",
    [(1, 2, 2, 2, 3), (1, 2, 2, 2, 3, 3), (1, 2, 2, 2, 2, 2)],
    ids=["rank", "history", "channels"],
)
def test_input_shape_errors_identify_expected_and_actual(shape):
    """Reject wrong rank, report count and packed width at the model boundary."""
    model = _contract_model()
    with pytest.raises(ValueError) as error:
        model(torch.ones(shape), target_times=torch.tensor([1.0]))
    message = str(error.value)
    assert "x: Expected tensor of shape" in message
    assert "2, 3)" in message  # Two history reports and three packed channels.
    assert f"but got tensor of shape {shape}" in message


@pytest.mark.parametrize("shape", [None, (), (2,), (1, 1, 1)])
def test_target_shape_errors_identify_expected_and_actual(shape):
    """Identify a missing or malformed scheduled target before native computation."""
    model = _contract_model()
    target = None if shape is None else torch.ones(shape)
    with pytest.raises(ValueError) as error:
        model(torch.ones(1, 2, 2, 2, 2, 3), target_times=target)
    message = str(error.value)
    assert "target_times: Expected tensor of shape (1,) or (1, 1)" in message
    actual = "None" if shape is None else f"tensor of shape {shape}"
    assert f"but got {actual}" in message


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_fullgraph_compilation_preserves_forward_and_backward(backend):
    """Compile a scalar space-time forecast without graph breaks or changed gradients."""
    import copy

    torch.manual_seed(19)
    model = _contract_model()
    eager = copy.deepcopy(model)
    compiled_model = copy.deepcopy(model)
    inputs = torch.randn(1, 2, 2, 2, 2, 3)
    x1, x2 = (inputs.clone().requires_grad_() for _ in range(2))
    target = torch.tensor([2.0])
    expected = eager(x1, target_times=target)
    expected.square().sum().backward()
    torch.compiler.reset()
    compiled = torch.compile(compiled_model, backend=backend, fullgraph=True)
    actual = compiled(x2, target_times=target)
    actual.square().sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x2.grad, x1.grad, rtol=0, atol=0)
    for (_, wanted), (_, value) in zip(
        eager.named_parameters(), compiled_model.named_parameters(), strict=True
    ):
        torch.testing.assert_close(value.grad, wanted.grad, rtol=0, atol=0)
