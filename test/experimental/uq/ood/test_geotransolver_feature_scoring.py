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

"""Scoring GeoTransolver's geometry features with an out-of-distribution scorer."""

import torch

from physicsnemo.experimental.uq.ood import KNNScorer
from physicsnemo.models.geotransolver import GeoTransolver


def test_feature_scoring_is_independent_of_checkpoint_backward(device):
    """Backward recomputation cannot implicitly collect reference observations."""
    model = (
        GeoTransolver(
            functional_dim=3,
            geometry_dim=3,
            out_dim=1,
            n_layers=1,
            n_hidden=16,
            n_head=4,
            slice_num=4,
            use_te=False,
            activation_checkpointing=True,
            activation_checkpointing_components=(
                "context",
                "preprocess",
                "blocks",
                "output",
            ),
        )
        .to(device)
        .train()
    )
    local = torch.randn(2, 11, 3, device=device)
    geometry = torch.randn(2, 13, 3, device=device)
    prediction, tokens = model.forward_with_geometry_features(local, geometry=geometry)
    embeddings = tokens.mean(dim=(1, 2))
    scorer = KNNScorer(k=1)
    scorer.fit(embeddings)
    snapshot = scorer.state_dict()["reference"]
    prediction.square().mean().backward()
    torch.testing.assert_close(scorer.state_dict()["reference"], snapshot)
    assert snapshot.shape[0] == 2
    assert not tokens.requires_grad
    assert any(p.grad is not None for p in model.parameters())
