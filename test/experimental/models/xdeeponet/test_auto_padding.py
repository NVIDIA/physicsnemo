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

"""Regression tests for structural grid padding in DeepONet's packed input mode."""

import pytest
import torch

from physicsnemo import Module
from physicsnemo.experimental.models.xdeeponet import DeepONet, SpatialBranch
from physicsnemo.experimental.models.xdeeponet.branches import _UNet3DFromUNet3D
from physicsnemo.models.mlp import FullyConnected


def _branch(modes=(2, 2), *, fourier=1, unet=0, conv=0, **kwargs):
    return SpatialBranch(
        dimension=len(modes),
        in_channels=2,
        width=2,
        num_fourier_layers=fourier,
        num_unet_layers=unet,
        num_conv_layers=conv,
        modes1=modes[0],
        modes2=modes[1],
        modes3=modes[-1],
        **kwargs,
    )


def _model(first, *, second=None, padding="auto", trunked=True, **kwargs):
    trunk = (
        FullyConnected(in_features=1, out_features=2, num_layers=1, layer_size=2)
        if trunked
        else None
    )
    return DeepONet(
        first,
        branch2=second,
        trunk=trunk,
        dimension=first.dimension,
        width=2,
        decoder_layers=0,
        auto_pad=True,
        padding=padding,
        **kwargs,
    ).eval()


def _replicate(x, target):
    """Build the reference extension directly from original cell indices."""
    for axis, size in enumerate(target, 1):
        indices = torch.arange(size, device=x.device).clamp(max=x.shape[axis] - 1)
        x = x.index_select(axis, indices)
    return x


@pytest.mark.parametrize(
    "modes,shape,expected",
    [
        ((3, 3), (5, 3), (6, 4)),
        ((3, 3), (6, 4), (6, 4)),
        ((3, 3), (7, 5), (7, 5)),
        ((2, 3, 4), (3, 5, 5), (4, 6, 6)),
        ((2, 3, 4), (5, 7, 7), (5, 7, 7)),
        ((2, 1), (3, 1), (4, 1)),
    ],
)
def test_fourier_extends_only_missing_bins(modes, shape, expected):
    """Full axes store disjoint signed bands; the real FFT axis stores one band."""
    net = _model(_branch(modes))
    seen = []
    x = torch.randn(1, *shape, 1, 2)
    with net.branch1.register_forward_pre_hook(
        lambda module, args: seen.append(args[0].shape[1:-1])
    ):
        out = net(x)
    assert seen == [expected]
    assert out.shape == (1, *shape, 1, 1)


@pytest.mark.parametrize("padding", ["auto", 0, 8])
def test_shared_packed_primary_requires_nonempty_history(padding):
    model = _model(_branch(), padding=padding)
    x = torch.empty(1, 4, 4, 0, 2)
    message = (
        r"Expected tensor of shape \(B, H, W, T, C\) but got tensor of shape "
        r"\(1, 4, 4, 0, 2\).*nonempty history"
    )
    with pytest.raises(ValueError, match=message):
        model(x)


def test_fourier_preserves_periodic_shifts_on_an_admissible_grid():
    net = _model(_branch((3, 3)))
    x = torch.randn(1, 7, 5, 1, 2)
    shift = (2, -1)
    axes = (1, 2)
    times = torch.tensor([0.3])
    with torch.no_grad():
        expected = net(x, target_times=times).roll(shift, axes)
        shifted = net(x.roll(shift, axes), target_times=times)
    torch.testing.assert_close(shifted, expected)


@pytest.mark.parametrize("shape,unets", [((5, 9), 1), ((5, 8, 7), 2)])
def test_unet_minimum_and_cropped_gradient(shape, unets):
    """Multiple complete U-Nets share a lattice divisible by their two pool stages."""
    net = _model(_branch((1,) * len(shape), fourier=0, unet=unets))
    x = torch.randn(1, *shape, 1, 2, requires_grad=True)
    t = torch.tensor([0.25, 0.75])
    target = tuple((n + 3) // 4 * 4 for n in shape)
    observed = []
    with net.branch1.register_forward_pre_hook(
        lambda module, args: observed.append(args[0].shape[1:-1])
    ):
        out = net(x, target_times=t)
    assert observed == [target]
    reference = net._forward_core(_replicate(x, target)[..., 0, :], t[:, None])
    crop = (slice(None), *(slice(n) for n in shape))
    torch.testing.assert_close(out, reference[crop], atol=0, rtol=0)
    grad = torch.autograd.grad(out.square().sum(), x)[0]
    expected_grad = torch.autograd.grad(reference[crop].square().sum(), x)[0]
    torch.testing.assert_close(grad, expected_grad)


def test_two_branches_use_one_lattice():
    """Combine the primary Fourier bandwidth with the secondary pooling depth."""
    spectral = _branch((5, 2, 2))
    spatial = _branch((1, 1, 1), fourier=0, unet=1)
    spatial.unet_modules[0] = _UNet3DFromUNet3D(2, 2, model_depth=4)
    net = _model(spectral, second=spatial)
    seen = []

    def trace(module, args):
        seen.append(args[0].shape[1:-1])

    x = torch.randn(1, 7, 9, 8, 1, 2)
    with (
        spectral.register_forward_pre_hook(trace),
        spatial.register_forward_pre_hook(trace),
    ):
        out = net(x, x_branch2=x)
    assert seen == [(16, 16, 8)] * 2
    assert out.shape == (1, 7, 9, 8, 1, 1)


def test_internal_grid_and_plain_convolutions():
    first = _branch((3, 2), unet=1, internal_resolution=[8, 4])
    second = _branch(fourier=0, conv=2)
    net = _model(first, second=second)
    shape = (5, 7)
    assert net._spatial_right_padding(shape) == (0, 0)
    x = torch.randn(1, *shape, 1, 2)
    assert net(x, x_branch2=x).shape == (1, *shape, 1, 1)
    for invalid in ([6, 4], [4, 4]):
        with pytest.raises(ValueError, match="internal_resolution"):
            _model(_branch((3, 2), unet=1, internal_resolution=invalid))


def test_global_secondary_uses_the_original_vector():
    second = FullyConnected(in_features=3, out_features=2, num_layers=1, layer_size=4)
    net = _model(_branch((3, 3)), second=second)
    x = torch.randn(2, 5, 3, 1, 2)
    v = torch.randn(2, 3, requires_grad=True)
    times = torch.tensor([0.25, 0.75])
    seen = []
    with second.register_forward_pre_hook(lambda module, args: seen.append(args[0])):
        out = net(x, x_branch2=v, target_times=times)
    assert len(seen) == 1 and seen[0] is v
    expected = net._forward_core(
        _replicate(x, (6, 4))[..., 0, :], times[:, None], x_branch2=v
    )[:, :5, :3]
    weights = torch.randn_like(expected)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(
        torch.autograd.grad(out, v, weights), torch.autograd.grad(expected, v, weights)
    )
    with pytest.raises(ValueError, match="global x_branch2"):
        net(x, x_branch2=v[:1], target_times=times)


def test_auto_requires_known_packed_spatial_operators():
    with pytest.raises(ValueError, match="packed"):
        DeepONet(_branch(), dimension=2, width=2, padding="auto")
    with pytest.raises(ValueError, match="SpatialBranch"):
        DeepONet(
            torch.nn.Identity(), dimension=2, width=2, auto_pad=True, padding="auto"
        )
    with pytest.raises(ValueError, match="convolution"):
        _model(_branch(fourier=0, conv=1, kernel_size=2))


@pytest.mark.parametrize(
    "secondary_shape", [(1, 8, 8, 2), (2, 1, 8, 2), (2, 8, 8, 0, 2)]
)
def test_spatial_secondary_must_match_original_grid(secondary_shape):
    net = _model(_branch(), second=_branch())
    with pytest.raises(ValueError, match="spatial x_branch2"):
        net(torch.randn(2, 8, 8, 1, 2), x_branch2=torch.randn(*secondary_shape))


def test_trunkless_future_crop_follows_time_extension():
    net = _model(_branch((2, 3), unet=1), trunked=False, time_modes=3)
    x = torch.randn(1, 5, 1, 2)
    times = torch.tensor([0.2, 0.4])
    result = net(x, target_times=times)
    ref = net._forward_core(_replicate(x, (8, 8)), None)
    torch.testing.assert_close(result, ref[:, :5, 1:3], atol=0, rtol=0)


@pytest.mark.parametrize(
    "padding,target", [(0, (5, 7)), (1, (16, 16)), (8, (16, 16)), (9, (24, 24))]
)
def test_numeric_padding_uses_historical_floor_and_alignment(padding, target):
    net = _model(_branch(), padding=padding)
    x = torch.randn(1, 5, 7, 1, 2, requires_grad=True)
    t = torch.tensor([0.1])
    out = net(x, target_times=t)
    reference = net._forward_core(_replicate(x, target)[..., 0, :], t[:, None])[
        :, :5, :7
    ]
    assert net.padding_contract is None
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(out.sum(), x)[0],
        torch.autograd.grad(reference.sum(), x)[0],
    )


@pytest.mark.parametrize("padding", ["auto", 1])
def test_padding_checkpoint_round_trip(padding, tmp_path):
    net = _model(_branch((3, 3)), padding=padding)
    x = torch.randn(1, 5, 3, 1, 2)
    expected = net(x)
    path = str(tmp_path / "model.mdlus")
    net.save(path)
    restored = Module.from_checkpoint(path).eval()
    assert restored.padding == net.padding
    assert restored.padding_contract == net.padding_contract
    torch.testing.assert_close(restored(x), expected, atol=0, rtol=0)


def test_auto_padding_compiled_forward(device):
    net = _model(_branch((3, 2), unet=1)).to(device)
    times = torch.tensor([0.25], device=device)
    compiled = torch.compile(net, backend="eager", fullgraph=True)
    for shape in ((7, 5), (8, 8)):
        x = torch.randn(2, *shape, 1, 2, device=device, requires_grad=True)
        expected = net(x, target_times=times)
        actual = compiled(x, target_times=times)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), x),
            torch.autograd.grad(expected.square().sum(), x),
        )
