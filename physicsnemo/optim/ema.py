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

"""An exponential moving average of a model's parameters."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

__all__ = ["ExponentialMovingAverage"]


class ExponentialMovingAverage(torch.nn.Module):
    r"""An exponential moving average of a model's parameters.

    After each optimizer step, :meth:`update` sets
    ``average = decay * average + (1 - decay) * parameter`` for every parameter
    of ``model``, in place and in the parameter's dtype. It is one foreach lerp
    over all parameters, without a host sync. Keep the parameters in float32,
    because a low-precision average cannot follow small steps.

    The averages are buffers of this module, so :meth:`state_dict` holds only
    the averages and the parameter names they belong to. The module keeps
    references to the model's parameters, which are not part of its state.
    It can be passed next to the model to
    :func:`~physicsnemo.utils.checkpoint.save_checkpoint` and
    :func:`~physicsnemo.utils.checkpoint.load_checkpoint`, which save it as a
    file of its own. The model's file then keeps the trained weights.

    Buffers of ``model``, such as batch-norm statistics, are not averaged.

    Parameters
    ----------
    model : torch.nn.Module
        The model whose parameters are averaged, on the device it trains on.
        :class:`~torch.nn.parallel.DistributedDataParallel` and
        :func:`torch.compile` wrappers are unwrapped, so the names are the
        module's own. Under DDP every rank holds the same parameters after a
        step, so the same averages.
    decay : float
        The weight of the old average in each update, in ``[0, 1)``.

    Forward
    -------
    This module has no forward pass. Call :meth:`update` after each
    ``optimizer.step()``.

    Outputs
    -------
    None.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.optim import ExponentialMovingAverage
    >>> model = torch.nn.Linear(1, 1)
    >>> _ = torch.nn.init.zeros_(model.bias)
    >>> ema = ExponentialMovingAverage(model, decay=0.75)
    >>> _ = torch.nn.init.ones_(model.bias)  # in place of an optimizer step
    >>> ema.update()
    >>> with ema.swapped():  # for example, for validation
    ...     model.bias.item()
    0.25
    >>> model.bias.item()
    1.0
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        super().__init__()
        if (
            isinstance(decay, bool)
            or not isinstance(decay, (int, float))
            or not 0 <= decay < 1
        ):
            raise ValueError(f"decay must be a number in [0, 1); got {decay!r}")
        ### Unwrap DDP and torch.compile, in either order, as save_checkpoint does.
        while True:
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model = model.module
            elif isinstance(getattr(model, "_orig_mod", None), torch.nn.Module):
                model = model._orig_mod
            else:
                break
        named = list(model.named_parameters())
        if not named:
            raise ValueError("model has no parameters to average")
        self.decay = float(decay)
        self.names = [name for name, _ in named]
        self._params = [p for _, p in named]
        for i, p in enumerate(self._params):
            self.register_buffer(f"average_{i}", p.detach().clone())

    def _averages(self) -> list[torch.Tensor]:
        """The averages, in the order of the model's parameters."""
        return list(self.buffers(recurse=False))

    @torch.no_grad()
    def update(self) -> None:
        """Move every average toward its parameter by ``1 - decay``."""
        torch._foreach_lerp_(self._averages(), self._params, 1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self) -> None:
        """Copy the averages into the model's parameters, for good."""
        torch._foreach_copy_(self._params, self._averages())

    @contextmanager
    def swapped(self) -> Iterator[None]:
        """The model holds the averages inside the block, its own weights after it.

        The averages and the parameters are exchanged in place, one tensor at a
        time, on entry and again on exit.
        """
        self._swap()
        try:
            yield
        finally:
            self._swap()

    @torch.no_grad()
    def _swap(self) -> None:
        """Exchange the parameters' values and the averages, in place."""
        for p, a in zip(self._params, self._averages(), strict=True):
            t = p.clone()
            p.copy_(a)
            a.copy_(t)

    def get_extra_state(self) -> dict[str, Any]:
        """The names of the averaged parameters, saved in :meth:`state_dict`."""
        return {"names": self.names}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Refuse the averages of parameters other than the model's."""
        if state["names"] != self.names:
            raise ValueError(
                "the state holds the averages of other parameters than the model's"
            )
