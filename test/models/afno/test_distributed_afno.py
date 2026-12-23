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

"""Regression tests for single-process DistributedAFNO."""

import torch

from physicsnemo.distributed import DistributedManager
from physicsnemo.models.afno.distributed import DistributedAFNO


def test_distributed_afno_single_process_forward(monkeypatch):
    """One rank must gather the last block for depth 1 and 2.

    ``DistributedAFNONet`` marks every block's input as already sharded and
    the final block's output as not sharded. Forward used to raise
    ``UnboundLocalError`` because ``scatter_shapes`` was only set when the
    block itself scattered the activation. Depth 2 is the reported case.
    """
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29511")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")

    DistributedManager.initialize()
    try:
        DistributedManager.create_process_subgroup("model_parallel", size=1)
        # initialize() selects NCCL when CUDA is available. The head broadcast
        # in the forward pass uses that backend, so the module and the input
        # have to live on the manager device (CPU with Gloo, CUDA with NCCL).
        device = DistributedManager().device
        for depth in (1, 2):
            model = DistributedAFNO(
                inp_shape=[8, 8],
                in_channels=4,
                out_channels=4,
                patch_size=2,
                embed_dim=8,
                depth=depth,
                num_blocks=2,
                channel_parallel_inputs=False,
                channel_parallel_outputs=False,
            ).to(device)
            out = model(torch.randn(1, 4, 8, 8, device=device))
            assert out.shape == (1, 4, 8, 8)
            assert out.device == device
            assert torch.isfinite(out).all()
    finally:
        DistributedManager.cleanup()
