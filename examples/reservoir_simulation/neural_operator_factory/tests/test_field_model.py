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

"""Exercise the configured field model and both spatial branches."""

from itertools import product

import pytest
import torch
from nof.models import build_field_model
from nof.models.custom_unet import RecipeUNetLayer
from omegaconf import OmegaConf

from physicsnemo.experimental.models.xdeeponet import SpatialBranch


def architecture(rank, fields, selectors):
    """Make a small temporal operator with independent branch options."""

    def branch(selector):
        """Select one of the U-Net implementations for this spatial branch."""
        return {
            "encoder": {"type": "linear", "activation_fn": "gelu"},
            "layers": {
                "num_fourier_layers": 1,
                "num_unet_layers": 1,
                "unet_type": selector,
                "unet_dropout": 0.125 if selector == "custom_unet" else 0.0,
                "modes": [2] * rank,
            },
        }

    return OmegaConf.create(
        {
            "dimension": rank,
            "width": 4,
            "out_channels": fields,
            "output_window": 1,
            "padding": "auto",
            "branch1": branch(selectors[0]),
            "branch2": {**branch(selectors[1]), "source": "previous_state"},
            "trunk": {
                "input_type": "time",
                "hidden_width": 8,
                "num_layers": 1,
                "activation_fn": "tanh",
                "output_activation": False,
            },
            "decoder": {"type": "temporal_projection", "width": 8, "layers": 1},
        }
    )


@pytest.mark.parametrize("setting", [False, True, None, "sigmoid"])
def test_trunk_output_activation(setting):
    """The output can be linear, follow the hidden activation, or use its own name."""
    config = architecture(2, 2, ("physicsnemo", "physicsnemo"))
    if setting is None:
        del config.trunk.output_activation
    else:
        config.trunk.output_activation = setting
    trunk = build_field_model(config).trunk
    query = torch.randn(5, 1, requires_grad=True)
    logits = trunk.final_layer.linear(trunk.layers[0](query))
    expected = logits
    if setting is True or setting is None:
        expected = logits.tanh()
    elif setting == "sigmoid":
        expected = logits.sigmoid()
    actual = trunk(query)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), query)[0],
        torch.autograd.grad(expected.sum(), query)[0],
    )


def test_stan_trunk_restore(tmp_path):
    """A native recipe checkpoint restores the distinct learned output coefficients."""
    from physicsnemo import Module

    config = architecture(2, 3, ("physicsnemo", "physicsnemo"))
    config.trunk.output_activation = "stan"
    trunk = build_field_model(config).trunk
    query = torch.randn(5, 1)
    beta = trunk.final_layer.activation_fn.beta
    with torch.no_grad():
        beta.copy_(torch.linspace(0.25, 1.0, config.width))
    logits = trunk.final_layer.linear(trunk.layers[0](query))
    output = trunk(query)
    torch.testing.assert_close(output, logits.tanh() * (1 + beta * logits))
    (grad,) = torch.autograd.grad(output.sum(), beta)
    torch.testing.assert_close(grad, (logits.tanh() * logits).sum(dim=0))
    path = str(tmp_path / "trunk.mdlus")
    trunk.save(path)
    restored = Module.from_checkpoint(path)
    torch.testing.assert_close(restored.final_layer.activation_fn.beta, beta)
    torch.testing.assert_close(restored(query), output, atol=0, rtol=0)


@pytest.mark.parametrize("on_output", [False, True])
def test_stan_uses_each_layer_width(on_output):
    """Stan on a hidden layer and on the output can have different widths."""
    config = architecture(2, 2, ("physicsnemo", "physicsnemo"))
    config.trunk.activation_fn = "stan"
    config.trunk.output_activation = on_output
    trunk = build_field_model(config).trunk
    assert trunk.layers[0].activation_fn.beta.shape == (config.trunk.hidden_width,)
    query = torch.randn(5, 1, requires_grad=True)
    output = trunk(query)
    assert output.shape == (5, config.width)
    if on_output:
        assert trunk.final_layer.activation_fn.beta.shape == (config.width,)
    output.sum().backward()
    assert query.grad is not None


def test_bad_trunk_output_activation():
    """Reject ambiguous output switches."""
    config = architecture(2, 2, ("physicsnemo", "physicsnemo"))
    config.trunk.output_activation = 1
    with pytest.raises(ValueError, match="trunk.output_activation"):
        build_field_model(config)


@pytest.mark.parametrize(
    "selectors", list(product(("physicsnemo", "custom_unet"), repeat=2))
)
@pytest.mark.parametrize("grid,fields", [((5, 7), 2), ((5, 7, 3), 3)])
def test_independent_unets_forward_backward_restore(grid, fields, selectors):
    """Each choice keeps its own gradients, output layout and checkpoint weights."""
    torch.manual_seed(42)
    config = architecture(len(grid), fields, selectors)
    model = build_field_model(config)
    x = torch.randn(2, *grid, 1, 3, requires_grad=True)
    state = torch.randn(2, *grid, 2, fields, requires_grad=True)
    time = torch.tensor([0.3])
    output = model(x, target_times=time, x_branch2=state)
    assert output.shape == (2, *grid, 1, fields)
    output.square().mean().backward()
    for branch, selector in zip((model.branch1, model.branch2), selectors):
        layer = branch.unet_modules[0]
        if selector == "custom_unet":
            assert isinstance(layer, RecipeUNetLayer)
            assert layer.unet.dropout_rate == 0.125
        else:
            assert type(branch) is SpatialBranch
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters()
        )
    assert torch.count_nonzero(x.grad)
    assert all(torch.count_nonzero(state.grad[..., i, :]) for i in range(2))

    model.eval()
    restored = build_field_model(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    expected = model(x, target_times=time, x_branch2=state)
    actual = restored(x, target_times=time, x_branch2=state.flatten(-2))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert restored.padding_contract == model.padding_contract


@pytest.mark.parametrize(
    "option,value,match",
    [
        ("unet_type", "unknown", "unet_type"),
        ("unet_dropout", 0.25, "custom_unet"),
        ("num_fourier_layers", -1, "num_fourier_layers"),
        ("modes", [3], "modes"),
    ],
)
def test_bad_branch_options(option, value, match):
    """Reject invalid options on the selected secondary branch."""
    config = architecture(2, 2, ("physicsnemo", "physicsnemo"))
    config.branch2.layers[option] = value
    with pytest.raises(ValueError, match=match):
        build_field_model(config)


def test_native_numeric_padding_parity_and_single_field():
    """The all-Fourier operator can restore a native core and its numeric padding."""
    from physicsnemo.experimental.models.xdeeponet import DeepONet
    from physicsnemo.models.mlp import FullyConnected

    torch.manual_seed(47)
    config = architecture(2, 1, ("physicsnemo", "physicsnemo"))
    config.padding = 8
    for name in ("branch1", "branch2"):
        config[name].layers.num_unet_layers = 0
    model = build_field_model(config)
    x = torch.randn(2, 5, 7, 1, 3)
    state = torch.randn(2, 5, 7, 1, 1)
    times = torch.tensor([0.75])
    native = DeepONet(
        branch1=SpatialBranch(
            dimension=2, width=4, num_fourier_layers=1, modes1=2, modes2=2
        ),
        trunk=FullyConnected(
            in_features=1,
            out_features=4,
            layer_size=8,
            num_layers=1,
            activation_fn="tanh",
        ),
        branch2=SpatialBranch(
            dimension=2, width=4, num_fourier_layers=1, modes1=2, modes2=2
        ),
        dimension=2,
        width=4,
        out_channels=1,
        decoder_type="temporal_projection",
        decoder_width=8,
        decoder_layers=1,
        output_window=1,
        auto_pad=True,
        padding=8,
    )
    expected = native(x, x_branch2=state, target_times=times)
    model.load_state_dict(native.state_dict(), strict=True)
    actual = model(x, x_branch2=state, target_times=times)
    assert actual.shape == (2, 5, 7, 1, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("prepacked", [False, True], ids=["history", "prepacked"])
def test_compiled_secondary_grid(prepacked):
    """Both secondary layouts keep their batch and grid through compilation."""
    config = architecture(2, 1, ("physicsnemo", "physicsnemo"))
    config.padding = 8
    for branch in (config.branch1, config.branch2):
        branch.layers.num_unet_layers = 0

    model = build_field_model(config).eval()
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    inputs = torch.randn(2, 5, 7, 1, 3)
    history = torch.randn(2, 5, 7, 2, 1)
    times = torch.tensor([0.75])
    state = history.flatten(-2) if prepacked else history

    with torch.no_grad():
        expected = model(inputs, x_branch2=history, target_times=times)
        actual = compiled(inputs, x_branch2=state, target_times=times)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        invalid_shapes = [
            (state[:1], "must match the primary grid"),
            (state[:, :1], "must match the primary grid"),
        ]
        if not prepacked:
            invalid_shapes.append((state[..., :0, :], "must be nonempty"))
        for invalid, reason in invalid_shapes:
            with pytest.raises(ValueError, match="Expected tensor of shape.*but got"):
                model(inputs, x_branch2=invalid, target_times=times)
            with pytest.raises((AssertionError, RuntimeError), match=reason):
                compiled(inputs, x_branch2=invalid, target_times=times)


def test_one_branch_and_explicit_coordinates():
    """Query a single branch with distinct time coordinates at each grid cell."""
    config = architecture(2, 2, ("custom_unet", "physicsnemo"))
    del config["branch2"]
    config.trunk.input_type = "grid"
    config.trunk.query_layout = "aligned_grid"
    config.decoder.type = "mlp"
    del config["output_window"]
    model = build_field_model(config)
    values = torch.randn(2, 5, 7, 1, 3)
    queries = torch.randn(2, 5, 7, 2, 3, requires_grad=True)
    result = model(values, query_coordinates=queries)
    assert result.shape == (2, 5, 7, 2, 2)
    result.sum().backward()
    assert torch.count_nonzero(queries.grad)
    assert model.branch2_source is None


def test_custom_unet_requires_layers_and_recognizes_existing_alias():
    """Reject an unused custom block and restore the previous selector spelling."""
    config = architecture(2, 2, ("custom_unet", "physicsnemo"))
    config.branch1.layers.num_unet_layers = 0
    with pytest.raises(ValueError, match="requires num_unet_layers"):
        build_field_model(config)
    config.branch1.layers.num_unet_layers = 1
    config.branch1.layers.unet_type = "custoem_unet"
    assert isinstance(
        build_field_model(config).branch1.unet_modules[0], RecipeUNetLayer
    )


@pytest.mark.parametrize("grid", [(8, 8), (2, 5, 3)])
def test_tiny_single_case_custom_unet_training(grid):
    """Check that the smallest training batch reaches a valid BatchNorm bottleneck."""
    layer = RecipeUNetLayer(len(grid), 2)
    x = torch.randn(1, 2, *grid, requires_grad=True)
    observed = []
    handle = layer.unet.conv3[1].register_forward_pre_hook(
        lambda module, args: observed.append(args[0].shape[2:].numel())
    )
    try:
        prediction = layer(x)
        assert prediction.shape == x.shape
        prediction.square().mean().backward()
        assert torch.count_nonzero(x.grad)
        layer.eval()
        assert layer(x).shape == x.shape
    finally:
        handle.remove()
    assert observed == [2, 1]
