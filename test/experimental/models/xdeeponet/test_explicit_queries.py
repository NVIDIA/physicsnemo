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

"""Tests for batch-specific trunk coordinates in DeepONet."""

import pytest
import torch

from physicsnemo import Module
from physicsnemo.experimental.models.xdeeponet import DeepONet, SpatialBranch
from physicsnemo.models.mlp import FullyConnected


def _mlp(in_features):
    return FullyConnected(
        in_features=in_features, layer_size=4, out_features=4, num_layers=1
    )


def _spatial(dimension):
    return SpatialBranch(dimension=dimension, in_channels=2, width=4, num_conv_layers=1)


def _model(branch, layout, dimension=2, **kwargs):
    return DeepONet(
        branch1=branch,
        trunk=_mlp(dimension + 1),
        trunk_input="grid",
        query_layout=layout,
        dimension=dimension,
        width=4,
        decoder_layers=1,
        decoder_width=4,
        **kwargs,
    )


@pytest.mark.parametrize(
    "dimension,fields,n_queries,second,temporal",
    [
        (2, 1, 3, False, False),
        (3, 3, 3, True, False),
        (2, 3, 1, True, True),
        (3, 1, 3, False, True),
    ],
)
def test_independent_queries(dimension, fields, n_queries, second, temporal):
    """Compare with separately decoding each sample/query pair, including Q=1."""
    model = _model(
        _mlp(2),
        "independent",
        dimension,
        branch2=_mlp(2) if second else None,
        out_channels=fields,
        decoder_type="temporal_projection" if temporal else "mlp",
        output_window=2 if temporal else None,
    )
    x = torch.randn(2, 2, requires_grad=True)
    x2 = torch.randn_like(x, requires_grad=True) if second else None
    q = torch.randn(2, n_queries * 2, dimension + 1)[:, ::2].requires_grad_()
    calls = []
    with model.branch1.register_forward_hook(lambda *_: calls.append(1)):
        actual = model(x, query_coordinates=q, x_branch2=x2)
    assert len(calls) == 1

    expected = []
    for b in range(2):
        branch = model.branch1(x[b : b + 1])
        if second:
            branch = branch * model.branch2(x2[b : b + 1])
        row = []
        for coordinate in q[b]:
            decoded = model.decoder(branch * model.trunk(coordinate.unsqueeze(0)))[0]
            if temporal:
                decoded = model.temporal_head(decoded).reshape(2, fields)
            row.append(decoded)
        expected.append(torch.stack(row))
    expected = torch.stack(expected)
    torch.testing.assert_close(actual, expected)
    inputs = (x, q, x2) if second else (x, q)
    weights = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, weights),
        torch.autograd.grad(expected, inputs, weights),
    )


@pytest.mark.parametrize(
    "shape,decoder,second",
    [
        ((2, 3), "mlp", None),
        ((2, 3, 2), "conv", "spatial"),
        ((2, 3), "temporal_projection", "vector"),
    ],
)
def test_aligned_queries(shape, decoder, second):
    """Decode each time slice on its own lattice, preserving per-cell coordinates."""
    dimension = len(shape)
    temporal = decoder == "temporal_projection"
    branch2 = (
        _spatial(dimension) if second == "spatial" else _mlp(2) if second else None
    )
    model = _model(
        _spatial(dimension),
        "aligned_grid",
        dimension,
        branch2=branch2,
        decoder_type=decoder,
        output_window=3 if temporal else None,
        out_channels=2,
    )
    x = torch.randn(2, *shape, 2, requires_grad=True)
    x2 = (
        torch.randn(2, 2, requires_grad=True)
        if second == "vector"
        else (torch.randn_like(x, requires_grad=True) if second else None)
    )
    q = torch.randn(2, *shape, 1 if temporal else 2, dimension + 1, requires_grad=True)
    actual = model(x, query_coordinates=q, x_branch2=x2)

    branch = model.branch1(x)
    if second:
        other = model.branch2(x2)
        if second == "vector":
            other = other.reshape(2, *([1] * dimension), 4)
        branch = branch * other
    slices = []
    for t in range(q.shape[-2]):
        coords = q[..., t, :].reshape(-1, dimension + 1)
        features = model.trunk(coords).reshape_as(branch) * branch
        if decoder == "conv":
            out = model.decoder(features.movedim(-1, 1)).movedim(1, -1)
        elif temporal:
            out = model.temporal_head(model.decoder(features)).reshape(2, *shape, 3, 2)
        else:
            out = model.decoder(features)
        slices.append(out)
    expected = slices[0] if temporal else torch.stack(slices, dim=-2)
    torch.testing.assert_close(actual, expected)
    inputs = (x, q, x2) if second else (x, q)
    weights = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, weights),
        torch.autograd.grad(expected, inputs, weights),
    )
    if temporal:
        with pytest.raises(ValueError, match="reference"):
            model(x, query_coordinates=q.repeat_interleave(2, dim=-2), x_branch2=x2)


def test_packed_coordinates_replicate_in_original_units():
    """Spatial padding extends both coordinate lattice axes and crops the result."""
    model = _model(_spatial(2), "aligned_grid", auto_pad=True, padding=1)
    x = torch.randn(2, 2, 3, 1, 2)
    q = torch.arange(72, dtype=x.dtype).reshape(2, 2, 3, 2, 3) + 10
    seen = []
    with model.trunk.register_forward_pre_hook(
        lambda module, args: seen.append(args[0])
    ):
        out = model(x, query_coordinates=q)
    assert out.shape == (2, 2, 3, 2, 1)
    assert len(seen) == 1
    indices = torch.arange(16)
    padded = q.index_select(1, indices.clamp(max=1)).index_select(
        2, indices.clamp(max=2)
    )
    torch.testing.assert_close(seen[0], padded.reshape(-1, 3))


@pytest.mark.parametrize("layout", ["independent", "aligned_grid"])
def test_query_layout_checkpoint(tmp_path, layout):
    """Restore the coordinate contract and the prediction from the saved model."""
    independent = layout == "independent"
    model = _model(_mlp(2) if independent else _spatial(2), layout)
    shape = () if independent else (2, 3)
    x, q = torch.randn(2, *shape, 2), torch.randn(2, *shape, 3, 3)
    model.eval()
    expected = model(x, query_coordinates=q)
    path = str(tmp_path / "model.mdlus")
    model.save(path)
    restored = Module.from_checkpoint(path).eval()
    assert restored.query_layout == layout
    torch.testing.assert_close(
        expected, restored(x, query_coordinates=q), rtol=0, atol=0
    )


@pytest.mark.parametrize("layout", ["aligned_grid", "independent"])
def test_batched_copies_match_legacy_shared_queries(layout):
    """Repeated copies of a shared coordinate set reproduce the original API."""
    independent = layout == "independent"
    legacy = _model(_mlp(2) if independent else _spatial(2), None).eval()
    model = _model(_mlp(2) if independent else _spatial(2), layout).eval()
    shape = () if independent else (2, 3)
    x, coords = torch.randn(2, *shape, 2), torch.randn(5, 3)
    batched = coords.expand(2, *shape, -1, -1)
    expected = legacy(x, coords)  # Materialize the spatial branch's lazy lift.
    model.load_state_dict(legacy.state_dict(), strict=True)
    torch.testing.assert_close(model(x, query_coordinates=batched), expected)
    with pytest.raises(ValueError, match="quer"):
        legacy(x, query_coordinates=batched)
    with pytest.raises(ValueError, match="quer"):
        model(x, coords, query_coordinates=batched)
    with pytest.raises(ValueError, match="quer"):
        model(x, target_times=torch.ones(5), query_coordinates=batched)
    with pytest.raises(ValueError, match="quer"):
        model(x)


@pytest.mark.parametrize(
    "bad_queries",
    [
        torch.zeros(1, 3, 3),
        torch.zeros(2, 3),
        torch.zeros(2, 3, 2),
        torch.zeros(2, 0, 3),
        torch.full((2, 3, 3), float("nan")),
        torch.zeros(2, 3, 3, dtype=torch.float64),
        torch.zeros(2, 3, 3, device="meta"),
    ],
)
def test_query_coordinate_validation(bad_queries):
    model = _model(_mlp(2), "independent")
    with pytest.raises(ValueError, match="quer"):
        model(torch.ones(2, 2), query_coordinates=bad_queries)


def test_nonfinite_eager_coordinates_are_recoverable(device):
    model = _model(_mlp(2), "independent").to(device)
    x = torch.ones(2, 2, device=device)
    q = torch.zeros(2, 1, 3, device=device)
    with pytest.raises(ValueError, match="finite"):
        model(x, query_coordinates=q + float("inf"))
    assert model(x, query_coordinates=q).isfinite().all()


def test_query_geometry_mismatch():
    with pytest.raises(ValueError, match="quer"):
        _model(_spatial(2), "independent")
    with pytest.raises(ValueError, match="quer"):
        _model(_mlp(2), "aligned_grid")
    model = _model(_spatial(2), "aligned_grid")
    with pytest.raises(
        ValueError, match=r"query_coordinates.*\(2, 2, 3, Q, 3\).*\(2, 3, 2, 2, 3\)"
    ):
        model(torch.randn(2, 2, 3, 2), query_coordinates=torch.randn(2, 3, 2, 2, 3))


@pytest.mark.parametrize("malformed", ["branch_width", "trunk_rows"])
def test_query_latents_require_one_width_vector_per_location(malformed):
    model = _model(_mlp(2), "independent")
    x, q = torch.randn(2, 2), torch.randn(2, 3, 3)
    if malformed == "branch_width":
        model.branch1.register_forward_hook(lambda module, args, out: out[:, :1])
    else:
        model.trunk.register_forward_hook(lambda module, args, out: out.reshape(-1, 2))
    with pytest.raises(ValueError):
        model(x, query_coordinates=q)


def test_packed_secondary_branch_matches_the_primary_grid():
    model = _model(
        _spatial(2), "aligned_grid", branch2=_spatial(2), auto_pad=True, padding=1
    )
    x = torch.randn(2, 2, 3, 1, 2)
    q = torch.randn(2, 2, 3, 2, 3)
    second = torch.randn_like(x)
    packed = model(x, query_coordinates=q, x_branch2=second)
    core = model(x, query_coordinates=q, x_branch2=second[..., 0, :])
    torch.testing.assert_close(core, packed)
    for invalid in (second[:, :1], second[..., :0, :]):
        with pytest.raises(ValueError):
            model(x, query_coordinates=q, x_branch2=invalid)


@pytest.mark.parametrize("layout", ["aligned_grid", "independent"])
def test_query_compile_fullgraph(device, layout):
    """Compile the explicit path, then compare both outputs and input gradients."""
    independent = layout == "independent"
    model = _model(_mlp(2) if independent else _spatial(2), layout).to(device)
    shape = () if independent else (2, 3)
    x = torch.randn(2, *shape, 2, device=device, requires_grad=True)
    q = torch.randn(2, *shape, 3, 3, device=device, requires_grad=True)
    expected = model(x, query_coordinates=q)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    actual = compiled(x, query_coordinates=q)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.sum(), (x, q))
    expected_grads = torch.autograd.grad(expected.sum(), (x, q))
    torch.testing.assert_close(actual_grads, expected_grads)


@pytest.mark.parametrize("branch_batch,query_batch", [(2, 1), (1, 2)])
def test_compiled_independent_queries_cannot_broadcast_batches(
    branch_batch, query_batch
):
    """Each batch member must provide its own coordinates."""
    model = _model(_mlp(2), "independent")
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    with pytest.raises(RuntimeError):
        compiled(
            torch.randn(branch_batch, 2),
            query_coordinates=torch.randn(query_batch, 3, 3),
        )


def test_compiled_aligned_window_requires_one_reference_per_cell():
    """A window projection has one reference time even in compiled mode."""
    model = _model(
        _spatial(2), "aligned_grid", decoder_type="temporal_projection", output_window=2
    )
    x = torch.randn(2, 2, 3, 2)
    q = torch.randn(2, 2, 3, 2, 3)
    model(x, query_coordinates=q[..., :1, :])
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    with pytest.raises(RuntimeError):
        compiled(x, query_coordinates=q)
