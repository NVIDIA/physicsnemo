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
"""Check causal operator inputs when targets are selected from a joint corpus."""

from dataclasses import replace

import pytest
import torch
from nof import forecast
from nof.data import prepared_dataset
from nof.data.prepare import prepare_reservoir_corpus
from nof.field import build_field_operator, open_field_dataset

from .reservoir_cli_fixture import write_simulation_cases
from .test_experiment import _small
from .test_fno3d import _prepare, _small_fno
from .test_fno4d import _small_fno4d
from .test_prepared_field import _compose
from .test_sensor_forecast import _options


@pytest.fixture(
    scope="module", params=[("pressure", "swat"), ("pressure", "swat", "sgas")]
)
def phase_corpus(request, tmp_path_factory):
    """Prepare a joint simulation corpus once per phase system."""
    return _prepare(tmp_path_factory.mktemp("reservoir"), request.param), request.param


@pytest.mark.parametrize(
    "kind", ["tno", "fno3d", "fno4d", "mionet", "deeponet_sensors", "mionet_sensors"]
)
@pytest.mark.parametrize("joint", [False, True], ids=["single", "joint"])
def test_subset_free_running(phase_corpus, kind, joint, monkeypatch):
    """Change stored labels and previous predictions independently on each operator route."""
    root, fields = phase_corpus
    mode = "direct_points" if kind.endswith("_sensors") else "fixed_native"
    selected = fields[::-1] if joint else (fields[-1],)
    data = open_field_dataset(root, mode, split="test", target_fields=selected)
    selected_columns = [fields.index(name) for name in selected]
    excluded_columns = [i for i, name in enumerate(fields) if name not in selected]
    if kind.endswith("_sensors"):
        options = _options(kind, mode)
    else:
        options = {
            "tno": _small(),
            "mionet": ["model=mionet", *_small()],
            "fno3d": _small_fno(),
            "fno4d": _small_fno4d(),
        }[kind]
    arch = _compose("train", options)["arch"]
    # A narrow, randomly initialized ReLU decoder can be identically zero at these probes.
    arch["decoder"]["activation_fn"] = "gelu"
    if kind.endswith("_sensors"):
        arch["branch1"]["inputs"] = ["forcing:*", "state:*"]
        if kind == "mionet_sensors":
            arch["branch2"]["inputs"] = ["state:*"]
    torch.manual_seed(42)
    model = build_field_operator(arch, data, mode=mode)
    original_load = prepared_dataset.load_prepared_case
    predict = forecast.predict_from_state

    def trace(*, omitted=False, labels=False, perturb=False):
        states, predictions = [], []

        def load(*args, **kwargs):
            case = original_load(*args, **kwargs)
            targets = case.targets.clone()
            if omitted:
                targets[..., excluded_columns] += 100
            if labels:
                targets[:, 1:, selected_columns] += 100
            return replace(case, targets=targets)

        def observe(net, forcing, state, clock, **kwargs):
            states.append(state.detach().clone())
            result = predict(net, forcing, state, clock, **kwargs)
            if perturb and not predictions:
                result = result + 10
            predictions.append(result.detach().clone())
            return result

        with monkeypatch.context() as patch:
            patch.setattr(prepared_dataset, "load_prepared_case", load)
            patch.setattr(forecast, "predict_from_state", observe)
            report = forecast.run_forecast_epoch(model, data, device="cpu")
        assert tuple(report["field"]) == selected
        assert len(states) == len(data.timestep_ids) - 1
        assert states[0].shape == (1, data.grid.num_active, 1, len(selected))
        for previous, incoming in zip(predictions[:-1], states[1:], strict=True):
            torch.testing.assert_close(incoming, previous, rtol=0, atol=0)
        return torch.stack(predictions), report["field"]

    baseline, metric = trace()
    if excluded_columns:
        absent, absent_metric = trace(omitted=True)
        torch.testing.assert_close(absent, baseline, atol=0, rtol=0)
        assert absent_metric == metric
    future, future_metric = trace(labels=True)
    torch.testing.assert_close(future, baseline, atol=0, rtol=0)
    assert future_metric != metric
    perturbed, _ = trace(perturb=True)
    assert not torch.equal(perturbed[1], baseline[1])


def test_omitted_state_cannot_enter_through_forcing(tmp_path):
    """Reject simulator pressure presented as known forcing for a saturation-only model."""
    raw, root = tmp_path / "raw", tmp_path / "fields"
    write_simulation_cases(raw, gas=False)
    options = [
        f"case.simulation_root={raw}",
        f"case.corpus_root={root}",
        "case.report_steps=[0,1,2]",
        "case.split_sizes=[1,1,1]",
        "normalization.input_population=active_cells",
        "case.inputs=[{name:observed_pressure,source:restart,keyword:PRESSURE},"
        "{name:time,source:time}]",
    ]
    prepare_reservoir_corpus(_compose("prepare_oil_water", options))
    data = open_field_dataset(root, "dense", split="test", target_fields=["swat"])
    arch = _compose("train", _small_fno())["arch"]
    model = build_field_operator(arch, data, mode="dense")
    with pytest.raises(ValueError, match="restart input 'observed_pressure'"):
        forecast.run_forecast_epoch(model, data, device="cpu")
