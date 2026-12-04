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

"""Regression tests for InteractionNet receiver features and VFGN targets."""

import warnings

import pytest
import torch

from physicsnemo.models.vfgn.graph_network_modules import (
    EdgeBlock,
    InteractionNet,
    ResInteractionNet,
    VFGNLearnedSimulator,
)


class _Stats:
    """Mean and std tensors consumed by ``VFGNLearnedSimulator``."""

    def __init__(self, dim):
        self.mean = torch.zeros(dim)
        self.std = torch.ones(dim)


def _graph(latent, n_nodes=4):
    """A tiny graph where node 0 is only a receiver and node 1 is only a sender."""
    node_attr = torch.randn(n_nodes, latent)
    edge_attr = torch.randn(2, latent)
    receivers = torch.tensor([0, 2])
    senders = torch.tensor([1, 2])
    return node_attr, edge_attr, receivers, senders


def _materialize_node_mlp(node_block, latent):
    """Create ``NodeBlock``'s dynamic first layer without ``torch_scatter``.

    ``use_received_edges`` is on and ``use_sent_edges`` is off, so the MLP
    sees the node features concatenated with one aggregated edge vector.
    """
    node_block._node_model(torch.zeros(2, 2 * latent))


def _clone_state(module):
    """Detach a state dict so loading cannot alias the source parameters."""
    return {
        key: value.detach().clone() if torch.is_tensor(value) else value
        for key, value in module.state_dict().items()
    }


def test_interaction_net_uses_receiver_node_features():
    """Receiver endpoints must enter the edge update, and ``aggr`` must not.

    ``InteractionNet`` used to pass ``aggr`` positionally into ``EdgeBlock``,
    which bound ``node_dim`` to that string and set ``use_receiver_nodes`` to
    the integer ``node_dim`` (``0``). Receiver features were then dropped.
    """
    latent, hidden, layers = 4, 8, 2
    net = InteractionNet(hidden, layers, latent, aggr="mean", node_dim=0)
    block = net._edge_block
    node_attr, edge_attr, receivers, senders = _graph(latent)

    block(node_attr, edge_attr, receivers, senders)
    assert block._edge_model.lin_s.in_features == 3 * latent
    assert block.use_receiver_nodes is True
    assert block.node_dim == 0
    assert net._node_block.aggr == "mean"
    assert net._node_block.node_dim == 0

    wrapped = ResInteractionNet(hidden, layers, latent, aggr="mean", node_dim=0)
    assert wrapped.itn._edge_block.use_receiver_nodes is True
    assert wrapped.itn._node_block.aggr == "mean"

    with torch.no_grad():
        # Receiver columns sit between the edge columns and the sender columns.
        block._edge_model.lin_s.weight[:, latent : 2 * latent].fill_(0.1)
    _, edges_base, _, _ = block(node_attr, edge_attr, receivers, senders)

    receiver_only = node_attr.clone()
    receiver_only[0] = receiver_only[0] + 1
    _, edges_receiver, _, _ = block(receiver_only, edge_attr, receivers, senders)
    assert not torch.allclose(edges_base, edges_receiver)

    sender_only = node_attr.clone()
    sender_only[1] = sender_only[1] + 1
    _, edges_sender, _, _ = block(sender_only, edge_attr, receivers, senders)
    assert not torch.allclose(edges_base, edges_sender)


def test_legacy_edge_checkpoint_loads_and_matches_receiver_free_output():
    """A checkpoint trained without receiver features must still load.

    Its first-layer width is ``2 * latent``. Loading into the fixed block
    inserts zero columns for the receiver features, so the forward pass
    matches the checkpoint and the layer width becomes ``3 * latent``.
    """
    latent, hidden, layers = 4, 8, 2
    node_attr, edge_attr, receivers, senders = _graph(latent)

    legacy_edge = EdgeBlock(
        hidden,
        layers,
        latent,
        node_dim=0,
        use_receiver_nodes=False,
        use_sender_nodes=True,
    )
    legacy_edge(node_attr, edge_attr, receivers, senders)
    assert legacy_edge._edge_model.lin_s.in_features == 2 * latent

    fixed = InteractionNet(hidden, layers, latent)
    fixed._edge_block(node_attr, edge_attr, receivers, senders)
    _materialize_node_mlp(fixed._node_block, latent)
    assert fixed._edge_block._edge_model.lin_s.in_features == 3 * latent

    state = _clone_state(fixed)
    for key, value in legacy_edge.state_dict().items():
        state["_edge_block." + key] = value.detach().clone()

    with pytest.warns(UserWarning, match="receiver"):
        fixed.load_state_dict(state)

    weight = fixed._edge_block._edge_model.lin_s.weight
    legacy_weight = legacy_edge._edge_model.lin_s.weight
    assert weight.shape[1] == 3 * latent
    assert torch.equal(weight[:, :latent], legacy_weight[:, :latent])
    assert torch.count_nonzero(weight[:, latent : 2 * latent]) == 0
    assert torch.equal(weight[:, 2 * latent :], legacy_weight[:, latent:])

    _, legacy_edges, _, _ = legacy_edge(node_attr, edge_attr, receivers, senders)
    _, loaded_edges, _, _ = fixed._edge_block(node_attr, edge_attr, receivers, senders)
    torch.testing.assert_close(loaded_edges, legacy_edges)

    # A migrated checkpoint still ignores receiver features until those
    # columns are trained, which is what the zero fill guarantees.
    receiver_only = node_attr.clone()
    receiver_only[0] = receiver_only[0] + 1
    _, loaded_receiver, _, _ = fixed._edge_block(
        receiver_only, edge_attr, receivers, senders
    )
    torch.testing.assert_close(loaded_receiver, loaded_edges)


def _feature_graph(n_features, n_nodes=4):
    """Graph tensors whose node and edge width is independent of ``latent_size``."""
    node_attr = torch.randn(n_nodes, n_features)
    edge_attr = torch.randn(2, n_features)
    receivers = torch.tensor([0, 2])
    senders = torch.tensor([1, 2])
    return node_attr, edge_attr, receivers, senders


def test_valid_checkpoint_is_not_widened_when_feature_size_differs_from_latent():
    """A current width of ``3 * F`` must not be treated as legacy ``2 * latent``.

    ``latent_size=6`` and four features per node and edge already use both
    endpoints, so the saved matrix has width 12. That equals ``2 * latent_size``.
    Loading it into a fresh block must keep width 12. Widening it to 18 makes
    the next forward, which still supplies 12 columns, fail.
    """
    latent, hidden, layers, features = 6, 8, 2, 4
    node_attr, edge_attr, receivers, senders = _feature_graph(features)
    source = EdgeBlock(
        hidden,
        layers,
        latent,
        node_dim=0,
        use_receiver_nodes=True,
        use_sender_nodes=True,
    )
    source(node_attr, edge_attr, receivers, senders)
    assert source._edge_model.lin_e.out_features == latent
    assert source._edge_model.lin_s.in_features == 3 * features

    fresh = EdgeBlock(
        hidden,
        layers,
        latent,
        node_dim=0,
        use_receiver_nodes=True,
        use_sender_nodes=True,
    )
    assert not hasattr(fresh._edge_model, "lin_s")
    saved = source._edge_model.lin_s.weight.detach().clone()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fresh.load_state_dict(source.state_dict())
    assert fresh._edge_model.lin_s.in_features == 3 * features
    assert torch.equal(fresh._edge_model.lin_s.weight, saved)
    _, source_edges, _, _ = source(node_attr, edge_attr, receivers, senders)
    _, loaded_edges, _, _ = fresh(node_attr, edge_attr, receivers, senders)
    torch.testing.assert_close(loaded_edges, source_edges)


def test_legacy_checkpoint_migrates_when_feature_size_is_known():
    """A checkpoint that really omitted receivers is expanded from ``2 * F``.

    The feature size is the live layer's width divided by three, not the MLP
    output size. Here ``F`` is 4 and ``latent_size`` is 6, so the legacy width
    is 8 and the current width is 12.
    """
    latent, hidden, layers, features = 6, 8, 2, 4
    node_attr, edge_attr, receivers, senders = _feature_graph(features)
    legacy_edge = EdgeBlock(
        hidden,
        layers,
        latent,
        node_dim=0,
        use_receiver_nodes=False,
        use_sender_nodes=True,
    )
    legacy_edge(node_attr, edge_attr, receivers, senders)
    assert legacy_edge._edge_model.lin_s.in_features == 2 * features

    fixed = EdgeBlock(
        hidden,
        layers,
        latent,
        node_dim=0,
        use_receiver_nodes=True,
        use_sender_nodes=True,
    )
    fixed(node_attr, edge_attr, receivers, senders)
    assert fixed._edge_model.lin_s.in_features == 3 * features

    with pytest.warns(UserWarning, match="receiver"):
        fixed.load_state_dict(legacy_edge.state_dict())

    weight = fixed._edge_model.lin_s.weight
    legacy_weight = legacy_edge._edge_model.lin_s.weight
    assert weight.shape[1] == 3 * features
    assert torch.equal(weight[:, :features], legacy_weight[:, :features])
    assert torch.count_nonzero(weight[:, features : 2 * features]) == 0
    assert torch.equal(weight[:, 2 * features :], legacy_weight[:, features:])
    _, legacy_edges, _, _ = legacy_edge(node_attr, edge_attr, receivers, senders)
    _, loaded_edges, _, _ = fixed(node_attr, edge_attr, receivers, senders)
    torch.testing.assert_close(loaded_edges, legacy_edges)


def test_fixed_width_checkpoint_loads_before_first_forward():
    """A checkpoint that already has receiver columns loads before ``lin_s`` exists."""
    latent, hidden, layers = 4, 8, 2
    node_attr, edge_attr, receivers, senders = _graph(latent)
    source = EdgeBlock(
        hidden,
        layers,
        latent,
        node_dim=0,
        use_receiver_nodes=True,
        use_sender_nodes=True,
    )
    source(node_attr, edge_attr, receivers, senders)
    assert source._edge_model.lin_s.in_features == 3 * latent

    fresh = EdgeBlock(
        hidden,
        layers,
        latent,
        node_dim=0,
        use_receiver_nodes=True,
        use_sender_nodes=True,
    )
    assert not hasattr(fresh._edge_model, "lin_s")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fresh.load_state_dict(source.state_dict())
    assert torch.equal(fresh._edge_model.lin_s.weight, source._edge_model.lin_s.weight)
    _, source_edges, _, _ = source(node_attr, edge_attr, receivers, senders)
    _, loaded_edges, _, _ = fresh(node_attr, edge_attr, receivers, senders)
    torch.testing.assert_close(loaded_edges, source_edges)


def test_current_edge_checkpoint_round_trips_without_migration():
    """A checkpoint that already includes receiver features is not rewritten."""
    latent, hidden, layers = 4, 8, 2
    node_attr, edge_attr, receivers, senders = _graph(latent)
    source = InteractionNet(hidden, layers, latent)
    source._edge_block(node_attr, edge_attr, receivers, senders)
    _materialize_node_mlp(source._node_block, latent)
    with torch.no_grad():
        source._edge_block._edge_model.lin_s.weight[:, latent : 2 * latent].fill_(0.3)
    reference = source._edge_block._edge_model.lin_s.weight.detach().clone()

    state = _clone_state(source)
    target = InteractionNet(hidden, layers, latent)
    target._edge_block(node_attr, edge_attr, receivers, senders)
    _materialize_node_mlp(target._node_block, latent)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        target.load_state_dict(state)
    assert torch.equal(target._edge_block._edge_model.lin_s.weight, reference)


def _simulator(num_dimensions, n_nodes):
    """A CPU simulator whose processor is replaced by a constant tensor."""
    dim = 3
    stats = {
        "acceleration": _Stats(dim),
        "velocity": _Stats(dim),
        "context": _Stats(1),
    }
    model = VFGNLearnedSimulator(
        num_dimensions=num_dimensions,
        num_seq=3,
        num_particle_types=1,
        normalization_stats=stats,
    )

    def _constant_acceleration(*_args, **_kwargs):
        return torch.zeros(n_nodes, model._num_dimensions)

    # Skip the processor. These tests cover the target-noise update, which
    # runs after the network and does not depend on its outputs.
    model._graph_network.forward = _constant_acceleration
    return model


def _forward_targets(model, next_positions, predict_length, n_nodes=4):
    """Run ``forward`` on a small chain and return accelerations and inputs."""
    n_steps, dim = 3, 3
    position_sequence = torch.randn(n_nodes, n_steps, dim)
    position_sequence_noise = torch.randn(n_nodes, n_steps, dim)
    senders = torch.arange(n_nodes)
    receivers = (senders + 1) % n_nodes
    predicted, target = model(
        next_positions=next_positions,
        position_sequence_noise=position_sequence_noise,
        position_sequence=position_sequence,
        n_particles_per_example=torch.tensor([n_nodes]),
        n_edges_per_example=torch.tensor([n_nodes]),
        senders=senders,
        receivers=receivers,
        predict_length=predict_length,
        global_context=None,
        particle_types=None,
    )
    return predicted, target, position_sequence, position_sequence_noise


def test_single_step_target_does_not_broadcast_to_n_by_n():
    """``(N, D) + (N, 1, D)`` must not become ``(N, N, D)``.

    A single future step is ``(N, D)`` or ``(N, 1, D)``. The last-step noise
    is tiled to ``(N, predict_length, D)``. Adding those ranks without a time
    axis broadcasts over ``N``.
    """
    n_nodes, dim = 4, 3
    model = _simulator(num_dimensions=dim, n_nodes=n_nodes)
    next_positions = torch.randn(n_nodes, dim)
    predicted, target, position_sequence, noise = _forward_targets(
        model, next_positions, predict_length=1, n_nodes=n_nodes
    )
    assert predicted.shape == (n_nodes, dim)
    assert target.shape == (n_nodes, dim)

    noisy = position_sequence + noise
    previous_velocity = noisy[:, -1] - noisy[:, -2]
    next_velocity = next_positions - position_sequence[:, -1]
    expected = (next_velocity - previous_velocity).float()
    torch.testing.assert_close(target, expected)

    sequence_targets = next_positions.unsqueeze(1)
    _, target_sequence, position_sequence, noise = _forward_targets(
        model, sequence_targets, predict_length=1, n_nodes=n_nodes
    )
    assert target_sequence.shape == (n_nodes, dim)
    noisy = position_sequence + noise
    previous_velocity = noisy[:, -1] - noisy[:, -2]
    next_velocity = sequence_targets[:, 0] - position_sequence[:, -1]
    expected = (next_velocity - previous_velocity).float()
    torch.testing.assert_close(target_sequence, expected)


def test_multistep_targets_keep_the_time_axis():
    """``predict_length > 1`` takes ``(N, predict_length, D)`` and rejects ``(N, D)``."""
    n_nodes, dim, predict_length = 4, 3, 2
    model = _simulator(num_dimensions=dim * predict_length, n_nodes=n_nodes)
    next_positions = torch.randn(n_nodes, predict_length, dim)
    predicted, target, _, _ = _forward_targets(
        model, next_positions, predict_length=predict_length, n_nodes=n_nodes
    )
    assert predicted.shape == (n_nodes, dim * predict_length)
    assert target.shape == (n_nodes, dim * predict_length)

    with pytest.raises(ValueError, match="predict_length"):
        _forward_targets(
            model,
            torch.randn(n_nodes, dim),
            predict_length=predict_length,
            n_nodes=n_nodes,
        )
