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
"""Exercise ordered sensor branches and full-field forecasts on prepared simulator data."""

from contextlib import ExitStack

import pytest
import torch
from nof import forecast
from nof.data.prepare import prepare_reservoir_corpus
from nof.experiment import evaluate, train
from nof.field import build_field_operator, open_field_dataset
from nof.models.vector_operator import build_vector_operator, predict_sensor_field

from physicsnemo.experimental.models.xdeeponet import DeepONet

from . import test_case_geometry_forecast as geometry_fixtures
from .reservoir_cli_fixture import FIELD_OVERRIDES, write_simulation_cases
from .test_feedback_preparation import _well_training_options
from .test_fno3d import _prepare
from .test_prepared_field import _compose

case_geometry_corpus = geometry_fixtures.case_geometry_corpus
MODELS = ("deeponet_sensors", "mionet_sensors")
PRIMARY = ((1, 0, 1), (0, 0, 0))
SECONDARY = ((0, 1, 1),)


def _options(model, mode="dense"):
    """Use two history slots and unequal branch widths on a small fixture."""
    domain = "active_cells" if mode in {"dense", "direct_points"} else "latent_grid"
    settings = [
        f"model={model}",
        "arch.width=8",
        "arch.input_window=2",
        "arch.branch1.inputs=[state:pressure,forcing:log_permx]",
        f"arch.branch1.sensors.domain={domain}",
        "arch.branch1.sensors.locations=[[1,0,1],[0,0,0]]",
        "arch.trunk.hidden_width=8",
        "arch.trunk.num_layers=2",
        "arch.decoder.width=8",
        "training.epochs=1",
    ]
    if model == "mionet_sensors":
        settings.extend(
            [
                "arch.branch2.inputs=[forcing:time,state:swat]",
                f"arch.branch2.sensors.domain={domain}",
                "arch.branch2.sensors.locations=[[0,1,1]]",
            ]
        )
    return settings


def _cfg(corpus, run, model, mode="dense"):
    return _compose(
        "train",
        [
            *_options(model, mode),
            "device=cpu",
            "well=off",
            f"mapping.mode={mode}",
            f"case.corpus_root={corpus}",
            f"case.run_root={run}",
        ],
    )


@pytest.mark.parametrize("decoder", ["mlp", "temporal_projection"])
def test_query_times_follow_each_case(decoder):
    """Compare each case's query coordinates and clock to the native operator."""
    arch = _compose("field", ["model=mionet_sensors", f"arch.decoder.type={decoder}"])[
        "arch"
    ]
    arch["out_channels"] = 2
    torch.manual_seed(42)
    model = build_vector_operator(arch, (4, 3))
    primary, secondary = torch.randn(2, 4), torch.randn(2, 3)
    spatial = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    spatial = torch.stack((spatial, spatial.flip(0)))
    times = torch.tensor([0.75, 2.25])
    forecast = predict_sensor_field(model, primary, secondary, spatial, times)
    queries = torch.stack(
        [torch.cat((xyz, t.expand(3, 1)), dim=-1) for xyz, t in zip(spatial, times)]
    )
    native = model(primary, x_branch2=secondary, query_coordinates=queries)
    torch.testing.assert_close(forecast, native.reshape(2, 3, 1, 2), rtol=0, atol=0)
    shifted = predict_sensor_field(
        model, primary, secondary, spatial, times + torch.tensor([0.0, 2.0])
    )
    assert torch.equal(shifted[0], forecast[0])
    assert not torch.equal(shifted[1], forecast[1])


@pytest.mark.parametrize("model_name", MODELS)
def test_native_branch_order_and_causal_feedback(tmp_path, monkeypatch, model_name):
    """Compare native MLP inputs to case values addressed by IJK, report, and channel."""
    corpus = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _cfg(corpus, tmp_path / "run", model_name)
    data = open_field_dataset(corpus, "dense", split="test")
    torch.manual_seed(42)
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    (native,) = (m for m in model.modules() if isinstance(m, DeepONet))
    load = data.load_forecast_case
    forcing, truth, _ = load(0)
    predict = forecast.predict_from_state

    def trace(*, perturb=False):
        vectors = [[], []]
        predictions = []

        def observe(*args, **kwargs):
            result = predict(*args, **kwargs)
            if perturb and not predictions:
                result = result.clone()
                result[..., 0] += 10
            predictions.append(result.detach().clone())
            return result

        with ExitStack() as stack:
            patch = stack.enter_context(monkeypatch.context())
            patch.setattr(forecast, "predict_from_state", observe)
            for i, branch in enumerate(
                (native.branch1, getattr(native, "branch2", None))
            ):
                if branch is not None:
                    stack.enter_context(
                        branch.register_forward_pre_hook(
                            lambda _m, args, index=i: vectors[index].append(
                                args[0].detach().clone()
                            )
                        )
                    )
            scored = forecast.run_forecast_epoch(model, data, device="cpu")
        assert all(m["count"] == 35 for m in scored["field"].values())
        return vectors, predictions

    traces, baseline = trace()
    assert len(baseline) == len(traces[0]) == 5
    assert len(traces[1]) == (5 if model_name == MODELS[1] else 0)
    for lead in range(5):
        history = (max(0, lead - 1), lead)
        for actual, locations, pressure in (
            (traces[0], PRIMARY, True),
            (traces[1], SECONDARY, False),
        ):
            if not actual:
                continue
            expected = []
            for loc in locations:
                for t in history:
                    previous = (
                        truth[loc][0] if t == 0 else baseline[t - 1][(0, *loc, 0)]
                    )
                    expected.extend(
                        (previous[0], forcing[loc][t, 0])
                        if pressure
                        else (forcing[loc][t, 1], previous[1])
                    )
            torch.testing.assert_close(
                actual[lead], torch.stack(expected)[None], rtol=0, atol=0
            )
    changed_inputs, changed = trace(perturb=True)
    assert not torch.equal(changed_inputs[0][1], traces[0][1])
    assert not torch.equal(changed[1], baseline[1])
    if model_name == MODELS[1]:
        torch.testing.assert_close(changed_inputs[1][1], traces[1][1], rtol=0, atol=0)

    def hide_future(index):
        x, y, times = load(index)
        y = y.clone()
        y[..., 1:, :] += 100
        return x, y, times

    monkeypatch.setattr(data, "load_forecast_case", hide_future)
    _, hidden = trace()
    for before, after in zip(baseline, hidden, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("model_name", MODELS)
def test_resume_requires_same_order_and_geometry(tmp_path, model_name):
    """Reject reordered sensors or an actual changed active grid before writing a new epoch."""
    fields = _prepare(tmp_path, ("pressure", "swat"))
    run = tmp_path / "run"
    cfg = _cfg(fields, run, model_name)
    cfg["training"].update(epochs=2, stop_after_epoch=1)
    assert train(cfg)["epochs"] == 1
    latest = run / "latest.pt"
    before = latest.read_bytes()
    cfg["training"].update(resume=True, stop_after_epoch=2)
    saved = torch.load(latest, map_location="cpu", weights_only=True)
    identity = saved["identity"]["ordered_sensors"]
    assert (
        identity["ordering"] == "sensor_history_channel"
        and identity["input_window"] == 2
    )
    assert identity["branches"][0]["locations"] == [list(loc) for loc in PRIMARY]
    assert identity["branches"][0]["channels"] == [
        "state:pressure",
        "forcing:log_permx",
    ]
    assert identity["branches"][0]["width"] == len(PRIMARY) * 2 * 2
    # Change only the sensor geometry witness. All other checkpoint identities remain valid.
    identity["geometry_fingerprints"][0] = "0" * 64
    torch.save(saved, latest)
    with pytest.raises(ValueError, match="Resume|resume|sensor"):
        train(cfg)
    latest.write_bytes(before)
    positions = cfg["arch"]["branch1"]["sensors"]["locations"]
    positions.reverse()
    with pytest.raises(ValueError, match="Resume|resume|sensor"):
        train(cfg)
    assert latest.read_bytes() == before
    positions.reverse()

    raw, changed = tmp_path / "moved", tmp_path / "changed"
    write_simulation_cases(
        raw, gas=False, case_grids=[{"active": [1, 1, 0, 1, 1, 1, 1, 1]}] * 3
    )
    prepare_reservoir_corpus(
        _compose(
            "prepare_oil_water",
            [
                *FIELD_OVERRIDES,
                f"case.simulation_root={raw}",
                f"case.corpus_root={changed}",
                "case.report_steps=[0,1,2,3,4,5]",
                "case.split_sizes=[1,1,1]",
            ],
        )
    )
    cfg["case"]["corpus_root"] = str(changed)
    with pytest.raises(ValueError, match="Resume|resume|geometry"):
        train(cfg)
    assert latest.read_bytes() == before
    cfg["case"]["corpus_root"] = str(fields)
    assert train(cfg)["epochs"] == 2


@pytest.mark.parametrize(
    "mode,locations",
    [
        ("dense", [[1, 1, 1]]),
        ("fixed_native", [[1, 1, 1]]),
        ("fixed_geometric", [[-1, 0, 0]]),
        ("direct_points", [[0, 0, 0], [0, 0, 0]]),
    ],
)
def test_refuse_invalid_or_unsupported_sensors(tmp_path, mode, locations):
    """Reject inactive cells, unsupported nodes, invalid bounds and duplicate identities."""
    fields = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _cfg(fields, tmp_path / "run", MODELS[0], mode)
    cfg["arch"]["branch1"]["sensors"]["locations"] = locations
    with pytest.raises(ValueError, match=r"(?i)sensor|location"):
        train(cfg)
    assert not (tmp_path / "run" / "latest.pt").exists()


@pytest.mark.parametrize("model_name", MODELS)
def test_hydraulic_sensor_field_and_well_coverage(
    case_geometry_corpus, tmp_path, model_name
):
    """Forecast full fields and eligible wells for changing geometry and zero-well cases."""
    fields, wells, gas = case_geometry_corpus
    cfg = _well_training_options(
        fields,
        wells,
        tmp_path / "run",
        "fixed_hydraulic",
        "analytic",
        model_options=lambda: _options(model_name, "fixed_hydraulic"),
    )
    # Both locations have hydraulic support in every realization of this fixture.
    cfg["arch"]["branch1"]["sensors"]["locations"] = [[1, 1, 0], [1, 1, 1]]
    cfg["arch"]["branch1"]["inputs"] = ["forcing:*", "state:*"]
    if model_name == MODELS[1]:
        cfg["arch"]["branch2"]["sensors"]["locations"] = [[1, 0, 1]]
    assert train(cfg)["best_epoch"] == 1
    test = evaluate({"case": cfg["case"], "device": "cpu", "split": "test"})
    assert test["case_ids"] == ["case2", "case4"] and test["forecast_report_ids"] == [
        2,
        3,
        4,
        5,
    ]
    assert set(test["field"]) == (
        {"pressure", "swat", "sgas"} if gas else {"pressure", "swat"}
    )
    assert all(v["count"] == 40 for v in test["field"].values())
    assert (
        test["reported_bhp_source"] == "learned"
        and test["bhp_feedback_source"] == "analytic"
    )
    assert test["bhp_feedback"]["accepted"] > 0
    assert test["by_case_well"]["case4"] == {} and test["wells"]["BHP"]["count"] == 4
    assert test["wells"]["WWPR"]["count"] == 2 and ("WGPR" in test["wells"]) == gas


@pytest.mark.parametrize("model_name", MODELS)
def test_direct_points_match_dense_on_active_cells(tmp_path, model_name):
    """Match gathered sensors, queries and returned forecasts on native active cells."""
    corpus = _prepare(tmp_path, ("pressure", "swat"))
    result = []
    for mode in ("dense", "direct_points"):
        cfg = _cfg(corpus, tmp_path / "run", model_name, mode)
        data = open_field_dataset(corpus, mode, split="test")
        torch.manual_seed(42)
        model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
        report = forecast.run_forecast_epoch(model, data, device="cpu")
        result.append(report)
    assert (
        result[0]["case_ids"] == result[1]["case_ids"]
        and result[0]["forecast_report_ids"] == result[1]["forecast_report_ids"]
    )
    for field in ("pressure", "swat"):
        a, b = [r["field"][field] for r in result]
        assert a["count"] == b["count"] == 35
        for metric in ("mae", "rmse"):
            assert a[metric] == pytest.approx(b[metric], rel=1e-6, abs=1e-7)


def test_logical_sensor_ids_survive_point_row_permutation():
    """Gather the declared IJK order and its gradients on a noncubic active grid."""
    from nof.models.ordered_sensors import SensorLocations, gather_sensor_vector

    shape = (2, 3, 2)
    ijk = torch.tensor([[1, 2, 0], [0, 0, 1], [1, 1, 1], [0, 2, 1]])
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[tuple(ijk.T)] = True
    selector = SensorLocations("active_cells", ((0, 2, 1), (1, 2, 0)))
    samples = torch.arange(16, dtype=torch.float).reshape(1, 4, 2, 2).requires_grad_()
    vector = gather_sensor_vector(samples, selector.bind(shape, mask, ijk))
    expected = torch.tensor([[12, 13, 14, 15, 0, 1, 2, 3]], dtype=torch.float)
    torch.testing.assert_close(vector, expected, rtol=0, atol=0)
    perm = torch.tensor([2, 3, 0, 1])
    reordered = gather_sensor_vector(
        samples[:, perm], selector.bind(shape, mask, ijk[perm])
    )
    torch.testing.assert_close(reordered, expected, rtol=0, atol=0)
    reordered.sum().backward()
    wanted = torch.zeros_like(samples)
    wanted[:, [0, 3]] = 1
    torch.testing.assert_close(samples.grad, wanted, rtol=0, atol=0)


@pytest.mark.parametrize("argument", ["history", "target_times"])
def test_bound_sensor_shape_errors_identify_expected_and_actual(tmp_path, argument):
    """Reject wrong report/channel layouts and clocks at the adapter boundary."""
    corpus = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _cfg(corpus, tmp_path / "run", MODELS[0])
    data = open_field_dataset(corpus, "dense", split="test")
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    history = torch.zeros(1, *model.input_shape, 2, model.core.input_width)
    times = torch.tensor([0.5])
    if argument == "history":
        history = history[..., :1, :]
    else:
        times = torch.zeros(1, 2)
    with pytest.raises(ValueError, match=rf"{argument}: Expected.*got"):
        model(history, target_times=times)


@pytest.mark.parametrize(
    "argument", ["primary", "secondary", "spatial", "target_times"]
)
def test_sensor_vector_shape_errors_identify_expected_and_actual(argument):
    """Report malformed public vector inputs before entering the native operator."""
    arch = _compose("field", ["model=mionet_sensors"])["arch"]
    model = build_vector_operator(arch, (4, 3))
    arguments = dict(
        primary=torch.zeros(2, 4),
        secondary=torch.zeros(2, 3),
        spatial=torch.zeros(3, 3),
        target_times=torch.zeros(2),
    )
    arguments[argument] = {
        "primary": torch.zeros(4),
        "secondary": torch.zeros(1, 3),
        "spatial": torch.zeros(2, 3, 2),
        "target_times": torch.zeros(2, 2),
    }[argument]
    with pytest.raises(ValueError, match=rf"{argument}: Expected.*got"):
        predict_sensor_field(model, **arguments)


def test_sensor_channel_order_and_weighted_derivatives():
    """Keep the explicit channel order inside each oldest-first sensor history."""
    from nof.models.ordered_sensors import gather_sensor_vector

    history = torch.arange(24, dtype=torch.float).reshape(1, 3, 2, 4)
    history.requires_grad_()
    result = gather_sensor_vector(history, torch.tensor([2, 0]), torch.tensor([3, 1]))
    torch.testing.assert_close(
        result, torch.tensor([[19, 17, 23, 21, 3, 1, 7, 5.0]]), rtol=0, atol=0
    )
    (result * torch.arange(1, 9)).sum().backward()
    expected = torch.tensor(
        [
            [
                [[0, 6, 0, 5], [0, 8, 0, 7]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[0, 2, 0, 1], [0, 4, 0, 3]],
            ]
        ],
        dtype=torch.float,
    )
    torch.testing.assert_close(history.grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["dense", "fixed_native"])
def test_bound_sensor_fullgraph_compilation(tmp_path, mode):
    """Compile supported dense/native gathers without changing their derivatives."""
    corpus = _prepare(tmp_path, ("pressure", "swat"))
    cfg = _cfg(corpus, tmp_path / "run", MODELS[0], mode)
    data = open_field_dataset(corpus, mode, split="test")
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    history = torch.randn(2, *model.input_shape, 2, model.core.input_width)
    history.requires_grad_()
    times = torch.tensor([0.5, 1.5])
    eager = model(history, target_times=times)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    actual = compiled(history, target_times=times)
    torch.testing.assert_close(actual, eager, rtol=0, atol=0)
    expected_grad = torch.autograd.grad(eager.sum(), history)[0]
    actual_grad = torch.autograd.grad(actual.sum(), history)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
