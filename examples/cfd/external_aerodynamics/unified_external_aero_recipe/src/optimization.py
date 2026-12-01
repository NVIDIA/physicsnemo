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

"""The EMA of the weights (``training.ema_decay``) for the unified training recipe."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch


class WeightEMA:
    """An exponential moving average of a model's parameters (``training.ema_decay``).

    :meth:`update`, after each optimizer step, sets ``average = decay * average +
    (1 - decay) * parameter`` for every parameter, in place in the parameter's dtype,
    by one foreach lerp without a host sync. The averages are flat copies of the
    parameters, not a deep copy of the model, so a model that holds compiled
    submodules is not duplicated. Buffers are not averaged; the model's own are used
    as they are. Under DDP every rank holds the same parameters after a step, so the
    same averages. :meth:`swapped` puts the averages into the model (for validation
    and the model file of a checkpoint); :meth:`state_dict` holds the weights and the
    averages, for a resume.
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        if (
            isinstance(decay, bool)
            or not isinstance(decay, (int, float))
            or not 0 <= decay < 1
        ):
            raise ValueError(
                f"training.ema_decay must be a number in [0, 1) or null; got {decay!r}"
            )
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model = model.module
        self.decay = float(decay)
        self.names, self.params = map(list, zip(*model.named_parameters()))
        self.averages = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self) -> None:
        """Move every average toward its parameter by ``1 - decay``."""
        torch._foreach_lerp_(self.averages, self.params, 1.0 - self.decay)

    @contextmanager
    def swapped(self) -> Iterator[None]:
        """The model holds the averages inside the block, its own weights after it."""
        self._swap()
        try:
            yield
        finally:
            self._swap()

    @torch.no_grad()
    def _swap(self) -> None:
        """Exchange the parameters' values and the averages, in place, one at a time."""
        for p, a in zip(self.params, self.averages, strict=True):
            t = p.clone()
            p.copy_(a)
            a.copy_(t)

    def state_dict(self) -> dict[str, dict[str, torch.Tensor]]:
        """Host copies of the weights and their averages, by parameter name."""
        return {
            "weights": {
                n: p.detach().to("cpu", copy=True)
                for n, p in zip(self.names, self.params)
            },
            "averages": {
                n: a.to("cpu", copy=True) for n, a in zip(self.names, self.averages)
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, dict[str, torch.Tensor]]) -> None:
        """Restore the model's weights and their averages from :meth:`state_dict`."""
        if any(list(state[k]) != self.names for k in ("weights", "averages")):
            raise ValueError(
                "the checkpoint's EMA state names other parameters than the model's"
            )
        for n, p, a in zip(self.names, self.params, self.averages, strict=True):
            p.copy_(state["weights"][n])
            a.copy_(state["averages"][n])
