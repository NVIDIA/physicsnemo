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
"""Exercise the same prepared realization through the configurable field stage."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from nof.data.prepare import prepare_reservoir_corpus
from nof.field import build_field_operator, open_field_dataset
from omegaconf import OmegaConf

from .reservoir_cli_fixture import FIELD_OVERRIDES, write_simulation_cases

_CONFIG = Path(__file__).resolve().parents[1] / "config"


def _compose(name, overrides):
    with initialize_config_dir(version_base="1.3", config_dir=str(_CONFIG)):
        cfg = compose(config_name=name, overrides=overrides)
    return OmegaConf.to_container(cfg, resolve=True)


@pytest.fixture(
    scope="module", params=[False, True], ids=["oil-water", "oil-water-gas"]
)
def corpus(tmp_path_factory, request):
    """Prepare a separate binary ensemble for each target schema."""
    gas = request.param
    directory = tmp_path_factory.mktemp("reservoir")
    raw, prepared = directory / "raw", directory / "prepared"
    # Exercise physical zero weights and unreported weights on the two field paths.
    weights = {key: [0.0] * 7 for key in ("TRANX", "TRANY", "TRANZ")} if gas else {}
    write_simulation_cases(raw, gas, transmissibility=weights)
    cfg = _compose(
        "prepare" if gas else "prepare_oil_water",
        [
            *FIELD_OVERRIDES,
            f"case.simulation_root={raw}",
            f"case.corpus_root={prepared}",
            "case.report_steps=[0,1,2,3,4,5]",
            "case.split_sizes=[1,1,1]",
            # Exercise each direction of conversion to the other view.
            f"representation.requested={'points' if gas else 'dense'}",
        ],
    )
    prepare_reservoir_corpus(cfg)
    grid = open_field_dataset(prepared, "fixed_geometric").grid
    assert grid.edges.shape == (2, 9)
    if gas:
        assert grid.edge_weights is not None and (grid.edge_weights == 0).all()
    else:
        assert grid.edge_weights is None
    return prepared, ("pressure", "swat", "sgas") if gas else ("pressure", "swat")


@pytest.mark.parametrize(
    "first,second",
    [
        ("physicsnemo", "physicsnemo"),
        ("custom_unet", "physicsnemo"),
        ("physicsnemo", "custom_unet"),
        ("custom_unet", "custom_unet"),
    ],
)
def test_independent_hydra_unet_selection(first, second):
    """Selecting a U-Net on either branch leaves the other selector independent."""
    cfg = _compose(
        "field",
        [
            "model=custom_unet",
            f"arch.branch1.layers.unet_type={first}",
            f"arch.branch2.layers.unet_type={second}",
        ],
    )
    for name, kind in (("branch1", first), ("branch2", second)):
        layers = cfg["arch"][name]["layers"]
        assert layers["num_unet_layers"] == 1
        assert layers["unet_type"] == kind


def _small_arch():
    overrides = [
        "arch.width=4",
        "arch.trunk.hidden_width=4",
        "arch.trunk.num_layers=2",
        "arch.decoder.width=4",
        "arch.padding=auto",
    ]
    for branch in ("branch1", "branch2"):
        overrides.extend(
            [
                f"arch.{branch}.layers.num_fourier_layers=1",
                f"arch.{branch}.layers.modes=[1,1,1]",
            ]
        )
    return _compose("field", overrides)["arch"]


def _step(model, dataset, inputs, history, step):
    batch = inputs.unsqueeze(0)
    query = dataset.project_to_active_cells(batch[..., step + 1, 1])[:, 0]
    return model(
        batch[..., step : step + 1, :],
        target_times=query,
        x_branch2=history,
    )


@pytest.mark.parametrize("mode", ["dense", "fixed_native", "fixed_geometric"])
def test_field_stage_update_reload_and_forecast(corpus, mode, tmp_path):
    """Train a field step, restore weights, and forecast a disjoint test realization."""
    root, fields = corpus
    torch.manual_seed(42)
    train = open_field_dataset(root, mode)
    test = open_field_dataset(root, mode, split="test")
    assert train.output_channel_names == test.output_channel_names == fields
    assert set(train.case_names).isdisjoint(test.case_names)
    arch = _small_arch()
    shape = (3, 3, 3) if mode == "fixed_geometric" else None
    model = build_field_operator(arch, train, mode=mode, latent_shape=shape)
    x, y = train[0]
    pred = _step(model, train, x, y[None, ..., :1, :], 0)
    active = train.project_to_active_cells(pred)
    assert active.shape == (1, 7, 1, len(fields))
    ref = train.project_to_active_cells(y[None, ..., 1:2, :])
    loss = (active - ref).square().mean()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss.backward()
    parameter = next(
        p for p in model.parameters() if p.grad is not None and p.grad.abs().any()
    )
    before = parameter.detach().clone()
    optimizer.step()
    assert not torch.equal(before, parameter)

    weights = tmp_path / "field.pt"
    torch.save(model.state_dict(), weights)
    model.eval()
    restored = build_field_operator(arch, test, mode=mode, latent_shape=shape).eval()
    restored.load_state_dict(torch.load(weights, weights_only=True), strict=True)
    inputs, targets = test[0]
    state = targets[None, ..., :1, :]
    with torch.no_grad():
        heads = []
        for step in range(5):
            prediction = _step(restored, test, inputs, state, step)
            torch.testing.assert_close(
                _step(model, test, inputs, state, step), prediction, atol=0, rtol=0
            )
            heads.append(test.project_to_active_cells(prediction))
            state = prediction
        physical = test.restore_target_units(torch.cat(heads, dim=-2))
    assert physical.shape == (1, 7, 5, len(fields))
    assert torch.isfinite(physical).all()


def test_native_matches_dense_on_same_active_inputs(corpus):
    """Check that the exact map preserves field and gradient values at active rows."""
    root, _ = corpus
    dense = open_field_dataset(root, "dense")
    points = open_field_dataset(root, "fixed_native")
    arch = _small_arch()
    inputs, target = dense[0]
    x, y = points[0]
    torch.testing.assert_close(
        dense.project_to_active_cells(inputs, batched=False), x, atol=0, rtol=0
    )
    torch.testing.assert_close(
        dense.project_to_active_cells(target, batched=False), y, atol=0, rtol=0
    )
    outputs, gradients = [], []
    for mode, data, features, history in (
        ("dense", dense, inputs, target),
        ("fixed_native", points, x, y),
    ):
        torch.manual_seed(17)
        model = build_field_operator(arch, data, mode=mode).eval()
        features = features.detach().requires_grad_()
        active = data.project_to_active_cells(
            _step(model, data, features, history[None, ..., :1, :], 0)
        )
        (gradient,) = torch.autograd.grad(active.sum(), features)
        gradients.append(data.project_to_active_cells(gradient, batched=False))
        outputs.append(active)
    torch.testing.assert_close(outputs[0], outputs[1])
    torch.testing.assert_close(gradients[0], gradients[1])


@pytest.mark.parametrize("mode", ["fixed_native", "fixed_geometric"])
def test_point_mapping_preserves_independent_secondary_history(corpus, mode):
    """A single forcing slice can condition on multiple previous state reports."""
    root, _ = corpus
    data = open_field_dataset(root, mode)
    operator = build_field_operator(_small_arch(), data, mode=mode).eval()
    inputs, targets = data[0]
    primary = inputs[None, ..., 1:2, :]
    history = targets[None, ..., :2, :].detach().requires_grad_()
    times = inputs[0, 2:3, 1]
    mapping = operator.mapping
    expected = mapping.decode(
        operator.model(
            mapping.encode(primary),
            target_times=times,
            x_branch2=mapping.encode(history),
        )
    )
    actual = operator(primary, target_times=times, x_branch2=history)
    torch.testing.assert_close(actual, expected)
    reference = torch.autograd.grad(expected.sum(), history)[0]
    gradient = torch.autograd.grad(actual.sum(), history)[0]
    torch.testing.assert_close(gradient, reference)
    assert all(gradient[:, :, step].abs().any() for step in range(2))
    with pytest.raises(ValueError, match="at least one timestep"):
        operator(primary, target_times=times, x_branch2=history[:, :, :0])


def test_preset_and_prepared_schema(corpus):
    """Use one Norne model preset for both manifests and reject output-width drift."""
    root, fields = corpus
    cfg = _compose("field", [])
    arch = cfg["arch"]
    assert cfg["mapping"]["mode"] == "fixed_native"
    assert (arch["width"], arch["padding"], arch["trunk"]["num_layers"]) == (96, 8, 12)
    for branch in ("branch1", "branch2"):
        assert arch[branch]["layers"]["num_fourier_layers"] == 6
        assert arch[branch]["layers"]["num_unet_layers"] == 0
        assert arch[branch]["layers"]["modes"] == [10, 10, 10]
    data = open_field_dataset(root, "dense")
    incompatible = {**arch, "out_channels": len(fields) + 1}
    with pytest.raises(ValueError, match="target fields"):
        build_field_operator(incompatible, data, mode="dense")
