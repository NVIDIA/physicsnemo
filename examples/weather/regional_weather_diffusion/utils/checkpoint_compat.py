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

r"""Recipe-side patch for loading optimizers with mixed per-parameter state.

Before some distributed optimizer loads, :func:`physicsnemo.utils.load_checkpoint`
pre-fills the live optimizer state with zero placeholders via
``physicsnemo.utils.checkpoint._materialize_optimizer_state_for_dcp``. That
helper copies the state keys of one sample checkpoint entry to every parameter,
which is wrong for optimizers whose parameters hold different state (e.g.
:class:`utils.optimizers.MuonWithAuxAdamW`: ``momentum_buffer`` for Muon,
``step`` / ``exp_avg`` / ``exp_avg_sq`` for AdamW) and makes the load fail.

:func:`patch_physicsnemo_checkpoint` replaces the helper so that optimizers
providing a ``materialize_state()`` method initialize their own state, and all
other optimizers keep the original behavior.
"""

from typing import Any

import torch
import physicsnemo.utils.checkpoint as _physicsnemo_checkpoint

_original_materialize = _physicsnemo_checkpoint._materialize_optimizer_state_for_dcp


def _materialize_optimizer_state_for_dcp(
    optimizer: torch.optim.Optimizer,
    loaded_state: dict[Any, Any],
) -> None:
    materialize_state = getattr(optimizer, "materialize_state", None)
    if materialize_state is None:
        _original_materialize(optimizer, loaded_state)
    elif loaded_state:
        materialize_state()


def patch_physicsnemo_checkpoint() -> None:
    r"""Install the patched optimizer-state helper into ``physicsnemo.utils.checkpoint``.

    Idempotent. Must be called before :func:`physicsnemo.utils.load_checkpoint`.
    """
    _physicsnemo_checkpoint._materialize_optimizer_state_for_dcp = (
        _materialize_optimizer_state_for_dcp
    )
