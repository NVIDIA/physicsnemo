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

    Call :meth:`update` after each optimizer step. Its ``t``-th call sets, for
    every parameter of ``model``, in place and in the parameter's dtype::

        w = (1 - decay) / (1 - decay**t)
        average = (1 - w) * average + w * parameter

    This is ``m / (1 - decay**t)``, where
    ``m = decay * m + (1 - decay) * parameter`` is the exponential moving
    average started at zero, as in Adam (Kingma and Ba, 2015, section 7.2).
    ``w`` is 1 at the first call, so the weights at construction take no
    part in the averages, and it tends to ``1 - decay``. Each call is one
    foreach lerp over all parameters, without a host sync. Keep the parameters
    in float32, because a low-precision average cannot follow small steps.

    The averages are buffers of this module, so :meth:`state_dict` holds only
    the averages, the parameter names they belong to, and the number of
    updates. The module keeps references to the model's parameters, which are
    not part of its state.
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
        The decay of the exponential moving average, in ``[0, 1)``. The Notes
        section says how to choose it.

    Forward
    -------
    None
        This module has no forward pass. Call :meth:`update` after each
        ``optimizer.step()``.

    Outputs
    -------
    None.

    Notes
    -----
    Polyak-Ruppert averaging, the uniform average of the weights over all steps
    of stochastic gradient descent, goes back to Ruppert (1988) and Polyak and
    Juditsky (1992). The exponential average used here weights recent steps
    more. Kingma and Ba (2015, section 7.2) suggest it for Adam, and
    Morales-Brotons et al. (2024) study its dynamics and benefits in deep
    learning.

    Adam keeps exponential moving averages of the gradient and of its square,
    and SGD with momentum keeps an exponentially weighted sum of the gradient.
    Those set the optimizer's steps. Sebbouh et al. (2021) show that SGD with
    ``momentum=0.9`` is itself an average of weights. The model's weights are
    an exponential moving average, with decay 0.9, of a second SGD sequence,
    which steps with the learning rate ``lr / (1 - momentum)`` along gradients
    taken at the model's weights. No gradient is taken at this module's
    averages, as in Polyak-Ruppert averaging, so the optimizer takes the same
    steps with or without them. They also cover about ``1 / (1 - decay)``
    steps: 10,000 at ``decay=0.9999``, far more than the 10 and 1,000 steps of
    Adam's default ``betas=(0.9, 0.999)``.

    In practice:

    - Choose ``decay`` so that ``1 / (1 - decay)`` is a small fraction of the
      run's optimizer steps. After the first ``1 / (1 - decay)`` steps, the
      averages cover about that many of the last steps. Before that, they are
      close to the uniform average of all steps so far, early ones included.
    - ``decay`` applies per optimizer step. When the batch size grows
      ``k``-fold, for example with ``k`` times as many GPUs under DDP,
      ``decay**k`` keeps the average over the same number of samples
      (Busbridge et al., 2023).
    - Averaging reduces noise in the weights, as annealing the learning rate
      does. It can stand in for part of the annealing but not all of it, and
      the two together do best (Morales-Brotons et al., 2024; Ajroldi et al.,
      2025).

    References
    ----------
    - Ajroldi, N., Orvieto, A., and Geiping, J. (2025). When, where and why to
      average weights? *ICML*. https://arxiv.org/abs/2502.06761
    - Busbridge, D., et al. (2023). How to scale your EMA. *NeurIPS*.
      https://arxiv.org/abs/2307.13813
    - Kingma, D. P., and Ba, J. (2015). Adam: a method for stochastic
      optimization. *ICLR*. https://arxiv.org/abs/1412.6980
    - Morales-Brotons, D., Vogels, T., and Hendrikx, H. (2024). Exponential
      moving average of weights in deep learning: dynamics and benefits.
      *TMLR*. https://arxiv.org/abs/2411.18704
    - Polyak, B. T., and Juditsky, A. B. (1992). Acceleration of stochastic
      approximation by averaging. *SIAM Journal on Control and Optimization*,
      30(4), 838-855. https://doi.org/10.1137/0330046
    - Ruppert, D. (1988). Efficient estimations from a slowly convergent
      Robbins-Monro process. Technical Report 781, Cornell University.
      https://hdl.handle.net/1813/8664
    - Sebbouh, O., Gower, R. M., and Defazio, A. (2021). Almost sure
      convergence rates for stochastic gradient descent and stochastic heavy
      ball. *COLT*. https://arxiv.org/abs/2006.07867

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.optim import ExponentialMovingAverage
    >>> model = torch.nn.Linear(1, 1)
    >>> ema = ExponentialMovingAverage(model, decay=0.5)
    >>> for bias in (1.0, 4.0):  # in place of two optimizer steps
    ...     _ = torch.nn.init.constant_(model.bias, bias)
    ...     ema.update()
    >>> with ema.swapped():  # for example, for validation
    ...     model.bias.item()  # (0.5 * 1.0 + 1 * 4.0) / (0.5 + 1)
    3.0
    >>> model.bias.item()
    4.0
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
        self.num_updates = 0
        self.names = [name for name, _ in named]
        self._params = [p for _, p in named]
        for i, p in enumerate(self._params):
            self.register_buffer(f"average_{i}", p.detach().clone())

    def _averages(self) -> list[torch.Tensor]:
        """The averages, in the order of the model's parameters."""
        return list(self.buffers(recurse=False))

    @torch.no_grad()
    def update(self) -> None:
        """Move every average toward its parameter by ``w``, the bias-corrected
        ``1 - decay``."""
        self.num_updates += 1
        w = (1.0 - self.decay) / (1.0 - self.decay**self.num_updates)
        torch._foreach_lerp_(self._averages(), self._params, w)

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
        """The names of the averaged parameters and the number of updates, saved
        in :meth:`state_dict`."""
        return {"names": self.names, "num_updates": self.num_updates}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Refuse the averages of parameters other than the model's, and resume
        the number of updates."""
        if state["names"] != self.names:
            raise ValueError(
                "the state holds the averages of other parameters than the model's"
            )
        self.num_updates = state["num_updates"]
