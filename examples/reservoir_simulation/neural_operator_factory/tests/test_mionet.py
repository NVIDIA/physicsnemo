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
"""Verify independently selected MIONet branches through closed-loop reservoir forecasts."""

import pytest
import torch
from nof.experiment import evaluate, train
from nof.field import build_field_operator, open_field_dataset
from nof.forecast import predict_from_state, run_forecast_epoch
from nof.models import build_field_model
from nof.models.mionet_inputs import resolve_mionet_inputs

from physicsnemo.experimental.models.xdeeponet import DeepONet

from . import test_case_geometry_forecast as geometry_fixtures
from .test_experiment import _small
from .test_feedback_preparation import _well_training_options
from .test_fno3d import _prepare
from .test_prepared_field import _compose

case_geometry_corpus = geometry_fixtures.case_geometry_corpus


def _mionet():
    """Configure two small Fourier branches with different source channels."""
    return [
        "model=mionet",
        *_small(),
        "arch.branch1.inputs=[forcing:time,state:swat]",
        "arch.branch2.inputs=[forcing:log_permx,state:pressure]",
    ]


def _train_cfg(root, run, mode="dense"):
    """Build the public joint field training configuration on a prepared corpus."""
    return _compose(
        "train",
        [
            *_mionet(),
            "device=cpu",
            "well=off",
            f"mapping.mode={mode}",
            f"case.corpus_root={root}",
            f"case.run_root={run}",
        ],
    )


def test_ordered_native_inputs_and_closed_loop(tmp_path, monkeypatch):
    """Trace both native branches, perturb their sources, and independently hide future truth."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _train_cfg(root, tmp_path / "run")
    data = open_field_dataset(root, "dense", split="test")
    torch.manual_seed(42)
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    (core,) = (m for m in model.modules() if isinstance(m, DeepONet))
    original = data.load_forecast_case
    forcing, truth, _ = original(0)
    forcing = data.project_to_active_cells(forcing, batched=False)
    truth = data.project_to_active_cells(truth, batched=False)

    def active(x):
        return data.project_to_active_cells(x).detach().clone()

    def trace(*, change_prediction=False):
        first, second, predicted = [], [], []

        def observe(_module, _args, output):
            if change_prediction and not predicted:
                output = output.clone()
                output[..., 0] += 10.0
            predicted.append(active(output))
            return output

        with (
            core.branch1.register_forward_pre_hook(
                lambda _m, args: first.append(active(args[0]))
            ),
            core.branch2.register_forward_pre_hook(
                lambda _m, args: second.append(active(args[0]))
            ),
            model.register_forward_hook(observe),
        ):
            run_forecast_epoch(model, data, device="cpu")
        return first, second, predicted

    first, second, forecasts = trace()
    assert len(first) == len(second) == len(forecasts) == 5
    for lead, (primary, secondary) in enumerate(zip(first, second, strict=True)):
        previous = forecasts[lead - 1][0, ..., 0, :] if lead else truth[..., 0, :]
        torch.testing.assert_close(primary[0, ..., 0], forcing[..., lead, 1])
        torch.testing.assert_close(primary[0, ..., 1], previous[..., 1])
        torch.testing.assert_close(secondary[0, ..., 0], forcing[..., lead, 0])
        torch.testing.assert_close(secondary[0, ..., 1], previous[..., 0])
    perturbed_first, perturbed_second, with_feedback = trace(change_prediction=True)
    torch.testing.assert_close(perturbed_first[1], first[1], rtol=0, atol=0)
    torch.testing.assert_close(perturbed_second[1][..., 1], second[1][..., 1] + 10)
    assert not torch.equal(with_feedback[1], forecasts[1])

    def hide_future(index):
        x, y, times = original(index)
        y = y.clone()
        y[..., 1:, :] += 100
        return x, y, times

    monkeypatch.setattr(data, "load_forecast_case", hide_future)
    _, _, hidden = trace()
    for before, after in zip(forecasts, hidden, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def perturb_forcing(index):
        x, y, times = original(index)
        x = x.clone()
        x[..., 2, 0] += 5
        return x, y, times

    monkeypatch.setattr(data, "load_forecast_case", perturb_forcing)
    changed_first, changed_second, changed = trace()
    for lead in (0, 1):
        torch.testing.assert_close(changed[lead], forecasts[lead], rtol=0, atol=0)
    torch.testing.assert_close(changed_first[2], first[2], rtol=0, atol=0)
    torch.testing.assert_close(changed_second[2][..., 0], second[2][..., 0] + 5)
    assert not torch.equal(changed[2], forecasts[2])


@pytest.mark.parametrize(
    "first,second",
    [
        ([], ["state:*"]),
        (["forcing:missing"], ["state:*"]),
        (["forcing:*", "forcing:time"], ["state:*"]),
        (["forcing:time"], ["forcing:log_permx"]),
        (["state:sgas"], ["state:*"]),
    ],
)
def test_invalid_branch_sources(tmp_path, first, second):
    """Reject impossible inputs before the first optimizer update."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    data = open_field_dataset(root, "dense")
    cfg = _train_cfg(root, tmp_path / "run")
    cfg["arch"]["branch1"]["inputs"] = first
    cfg["arch"]["branch2"]["inputs"] = second
    with pytest.raises(ValueError, match=r"inputs|previous state"):
        build_field_operator(cfg["arch"], data, **cfg["mapping"])


def test_same_width_reordered_branch_cannot_resume(tmp_path):
    """Persist ordered branch names and detect semantic changes at equal width."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    run = tmp_path / "run"
    cfg = _train_cfg(root, run, "fixed_native")
    cfg["training"].update(epochs=2, stop_after_epoch=1)
    assert train(cfg)["epochs"] == 1
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    expected = {
        "branch1": ["forcing:time", "state:swat"],
        "branch2": ["forcing:log_permx", "state:pressure"],
    }
    assert checkpoint["identity"]["mionet_inputs"] == expected
    evaluation = {"case": cfg["case"], "split": "test", "device": "cpu"}
    assert evaluate(evaluation)["identity"]["mionet_inputs"] == expected
    cfg["training"].update(resume=True, stop_after_epoch=2)
    cfg["arch"]["branch1"]["inputs"].reverse()
    with pytest.raises(ValueError, match="Resume"):
        train(cfg)
    checkpoint["identity"]["mionet_inputs"]["branch1"].reverse()
    torch.save(checkpoint, run / "best.pt")
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate(evaluation)


def test_hydraulic_wells_receive_selected_inputs(case_geometry_corpus, tmp_path):
    """Restore both phase systems with case-local hydraulic maps and analytic feedback."""
    fields, wells, gas = case_geometry_corpus
    cfg = _well_training_options(
        fields,
        wells,
        tmp_path / "run",
        "fixed_hydraulic",
        "analytic",
        model_options=_mionet,
    )
    cfg["arch"]["branch1"]["inputs"] = ["forcing:time", "state:*"]
    cfg["arch"]["branch2"]["inputs"] = [
        "forcing:WBHP_INJ",
        "forcing:log_permx",
        "forcing:WBHP_PRD",
    ]
    assert train(cfg)["best_epoch"] == 1
    test = evaluate({"case": cfg["case"], "device": "cpu", "split": "test"})
    targets = ["pressure", "swat", "sgas"] if gas else ["pressure", "swat"]
    assert test["identity"]["mionet_inputs"] == {
        "branch1": ["forcing:time", *(f"state:{name}" for name in targets)],
        "branch2": ["forcing:WBHP_INJ", "forcing:log_permx", "forcing:WBHP_PRD"],
    }
    assert test["case_ids"] == ["case2", "case4"] and test["forecast_report_ids"] == [
        2,
        3,
        4,
        5,
    ]
    assert (
        test["reported_bhp_source"] == "learned"
        and test["bhp_feedback_source"] == "analytic"
    )
    assert test["bhp_feedback"]["accepted"] > 0
    assert test["by_case_well"]["case4"] == {} and test["by_case_well"]["case2"]
    assert list(test["field"]) == targets
    assert all(v["count"] == 40 for v in test["field"].values())
    assert test["wells"]["BHP"]["count"] == 4 and test["wells"]["WWPR"]["count"] == 2
    assert ("WGPR" in test["wells"]) == gas


@pytest.mark.parametrize("mode", ["dense", "fixed_native"])
def test_routed_branches_require_scheduled_time(tmp_path, mode):
    """Forbid inferring query time from a branch's last selected state channel."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _train_cfg(root, tmp_path / "run", mode)
    data = open_field_dataset(root, mode)
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    x, y = data[0]
    primary, secondary = model.mionet_inputs.select(
        x[None, ..., :1, :], y[None, ..., :1, :]
    )
    with pytest.raises(ValueError, match="scheduled|target_times"):
        model(primary, x_branch2=secondary)


def test_raw_operator_requires_bound_state_or_explicit_inputs():
    """Unbound rollouts and multi-report inputs must fail before native time slicing."""
    arch = _compose("train", _mionet())["arch"]
    model = build_field_model({**arch, "out_channels": 2})
    forcing = torch.randn(1, 2, 2, 2, 1, 2)
    state = torch.randn_like(forcing)
    time = torch.tensor([1.0])
    with pytest.raises(ValueError, match="bind|bound|build_field_operator"):
        predict_from_state(model, forcing, state, time)
    assert model(forcing, x_branch2=state, target_times=time).shape == forcing.shape
    for first, second in (
        (torch.cat([forcing, forcing], dim=-2), state),
        (forcing, torch.cat([state, state], dim=-2)),
    ):
        with pytest.raises(ValueError, match="report|one time|one step"):
            model(first, x_branch2=second, target_times=time)


@pytest.mark.parametrize(
    "input_name,shape",
    [
        ("x", (2, 2, 3, 2, 2)),
        ("x", (2, 2, 3, 2, 0, 2)),
        ("x", (2, 2, 3, 2, 2, 2)),
        ("x_branch2", (2, 2, 3, 2)),
        ("x_branch2", (1, 2, 3, 2, 1, 2)),
        ("x_branch2", (2, 3, 3, 2, 1, 2)),
        ("x_branch2", (2, 2, 3, 2, 0, 2)),
        ("x_branch2", (2, 2, 3, 2, 2, 2)),
        ("target_times", None),
        ("target_times", (0,)),
        ("target_times", (2,)),
        ("target_times", (1, 2)),
    ],
)
def test_shape_errors_identify_expected_and_actual(input_name, shape):
    """Reject invalid report/grid/query layouts at their public input boundary."""
    arch = _compose("train", _mionet())["arch"]
    model = build_field_model({**arch, "out_channels": 2})
    args = {
        "x": torch.randn(2, 2, 3, 2, 1, 2),
        "x_branch2": torch.randn(2, 2, 3, 2, 1, 2),
        "target_times": torch.tensor([1.0]),
    }
    args[input_name] = None if shape is None else torch.randn(shape)
    with pytest.raises(ValueError) as caught:
        model(**args)
    message = str(caught.value)
    assert f"{input_name}: Expected tensor of shape" in message
    assert ("got None" if shape is None else f"got tensor of shape {shape}") in message
    assert (
        "scheduled target time" if input_name == "target_times" else "input report"
    ) in message


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("prepacked", [False, True])
def test_fullgraph_compilation(backend, prepacked):
    """Compile both secondary layouts without changing outputs or derivatives."""
    torch.manual_seed(73)
    arch = _compose("train", _mionet())["arch"]
    model = build_field_model({**arch, "out_channels": 2})
    primary = torch.randn(2, 2, 3, 2, 1, 2, requires_grad=True)
    secondary = torch.randn(2, 2, 3, 2, 1, 3, requires_grad=True)
    if prepacked:
        secondary = secondary.flatten(-2).detach().requires_grad_()
    time = torch.tensor([[1.0]], requires_grad=True)
    expected = model(primary, x_branch2=secondary, target_times=time)
    variables = (primary, secondary, time, *model.parameters())
    expected_grads = torch.autograd.grad(expected.square().sum(), variables)
    torch.compiler.reset()
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    actual = compiled(primary, x_branch2=secondary, target_times=time)
    actual_grads = torch.autograd.grad(actual.square().sum(), variables)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_ordered_selection_fullgraph_and_views(backend):
    """Retain source ordering, metadata, contiguous views and selected gradients."""
    arch = {
        "branch1": {"inputs": ["state:s", "forcing:c", "forcing:a"]},
        "branch2": {"inputs": ["forcing:b", "forcing:c"]},
    }
    binding = resolve_mionet_inputs(arch, ("a", "b", "c"), ("p", "s"))
    forcing = torch.randn(2, 2, 3, 1, 3, dtype=torch.float64, requires_grad=True)
    state = torch.randn(2, 2, 3, 1, 2, dtype=torch.float64, requires_grad=True)
    expected = (
        torch.stack((state[..., 1], forcing[..., 2], forcing[..., 0]), dim=-1),
        forcing[..., 1:3],
    )
    actual = binding.select(forcing, state)
    assert binding.channels == (
        ("state:s", "forcing:c", "forcing:a"),
        ("forcing:b", "forcing:c"),
    )
    assert (
        actual[1].untyped_storage().data_ptr() == forcing.untyped_storage().data_ptr()
    )
    torch.compiler.reset()
    compiled = torch.compile(binding.select, backend=backend, fullgraph=True)
    compiled_values = compiled(forcing, state)
    for got, traced, ref in zip(actual, compiled_values, expected, strict=True):
        assert got.device == forcing.device and got.dtype == forcing.dtype
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        torch.testing.assert_close(traced, ref, rtol=0, atol=0)
    loss = sum(value.square().sum() for value in compiled_values)
    gradients = torch.autograd.grad(loss, (forcing, state))
    reference = torch.autograd.grad(
        sum(value.square().sum() for value in expected), (forcing, state)
    )
    for got, ref in zip(gradients, reference, strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
