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

"""Learning-rate schedules."""

from __future__ import annotations

import math
import numbers
from typing import Any

import torch

__all__ = ["LinearWarmupCosineLR"]


class LinearWarmupCosineLR(torch.optim.lr_scheduler.LRScheduler):
    r"""Linear warmup to each group's peak learning rate, then a cosine to ``min_lr``.

    The schedule is planned in closed form over ``total_steps`` scheduler
    steps, warmup included. With ``warmup_steps > 0``, step :math:`s` (from 0)
    uses

    .. math::

        \eta_s = \begin{cases}
            \eta_{\max} \, \frac{s + 1}{W} & s < W \\
            \eta_{\min} + \frac{\eta_{\max} - \eta_{\min}}{2}
            \left(1 + \cos\left(\pi \, \frac{s + 1 - W}{T - W}\right)\right)
            & s \geq W
        \end{cases}

    with :math:`W` = ``warmup_steps``, :math:`T` = ``total_steps``,
    :math:`\eta_{\min}` = ``min_lr`` and :math:`\eta_{\max}` each group's
    initial learning rate. So the first step uses :math:`\eta_{\max} / W`, the
    last warmup step :math:`\eta_{\max}`, and the last planned step
    ``min_lr``, for every peak. With ``warmup_steps=0`` the cosine's phase is
    :math:`s / (T - 1)` instead, so the first step uses the peak. Past
    ``total_steps`` the rate stays at ``min_lr``.

    Unlike :class:`torch.optim.lr_scheduler.OneCycleLR`, the warmup is linear
    and the floor is a fixed ``min_lr`` rather than a fraction of the peak.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Wrapped optimizer. Each parameter group's ``lr`` is its peak.
    total_steps : int
        Number of scheduler steps in the whole run, warmup included. At
        least 2.
    warmup_steps : int
        Number of linear warmup steps, in ``[0, total_steps)``.
    min_lr : float, optional
        Learning rate at the last planned step, the same for every group.
        Finite, nonnegative, and at most every group's peak. Default 0.
    last_epoch : int, optional
        Index of the last step, as in
        :class:`torch.optim.lr_scheduler.LRScheduler`. Default -1.

    Raises
    ------
    ValueError
        If ``total_steps`` or ``warmup_steps`` is not an integer in range, if
        ``min_lr`` is negative or not finite, or if ``min_lr`` exceeds a
        group's peak learning rate.
    ValueError
        From :meth:`load_state_dict`, if the state was planned with another
        ``total_steps``, ``warmup_steps`` or ``min_lr``.

    Notes
    -----
    :meth:`torch.optim.lr_scheduler.LRScheduler.load_state_dict` overwrites
    the configured plan with the saved one. A
    :class:`~torch.optim.lr_scheduler.CosineAnnealingLR` built with
    ``T_max=50`` that loads a ``T_max=10`` state keeps ``T_max=10``. A resume
    with a changed run length would then continue the old schedule silently.
    This class refuses such a state instead. Resume with the run's own plan,
    or start a new run.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.optim import LinearWarmupCosineLR
    >>> param = torch.nn.Parameter(torch.zeros(1))
    >>> optimizer = torch.optim.SGD([param], lr=1.0)
    >>> scheduler = LinearWarmupCosineLR(
    ...     optimizer, total_steps=6, warmup_steps=2, min_lr=0.0
    ... )
    >>> lrs = []
    >>> for _ in range(6):
    ...     lrs.append(round(scheduler.get_last_lr()[0], 3))
    ...     optimizer.step()
    ...     scheduler.step()
    >>> lrs
    [0.5, 1.0, 0.854, 0.5, 0.146, 0.0]
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if (
            isinstance(total_steps, bool)
            or not isinstance(total_steps, numbers.Integral)
            or total_steps < 2
        ):
            raise ValueError(
                f"total_steps must be an integer >= 2; got {total_steps!r}"
            )
        if (
            isinstance(warmup_steps, bool)
            or not isinstance(warmup_steps, numbers.Integral)
            or not 0 <= warmup_steps < total_steps
        ):
            raise ValueError(
                f"warmup_steps must be an integer in [0, total_steps={total_steps}); "
                f"got {warmup_steps!r}"
            )
        if not math.isfinite(min_lr) or min_lr < 0:
            raise ValueError(f"min_lr must be finite and nonnegative; got {min_lr!r}")
        if any(min_lr > group["lr"] for group in optimizer.param_groups):
            raise ValueError("min_lr must not exceed any group's peak learning rate")
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch=last_epoch)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore a saved schedule, refusing one planned differently.

        Parameters
        ----------
        state_dict : dict[str, Any]
            A state from :meth:`state_dict`.

        Raises
        ------
        ValueError
            If the state's ``total_steps``, ``warmup_steps`` or ``min_lr``
            differ from this scheduler's.
        """
        saved = {
            k: state_dict.get(k) for k in ("total_steps", "warmup_steps", "min_lr")
        }
        configured = {k: getattr(self, k) for k in saved}
        if all(v is None for v in saved.values()):
            raise ValueError(
                f"{type(self).__name__}: the checkpoint's schedule was saved by "
                f"another scheduler; resume with the run's own scheduler, or start "
                f"a new run"
            )
        if saved != configured:
            raise ValueError(
                f"{type(self).__name__}: the checkpoint's schedule {saved} differs from "
                f"the configured {configured}; resume with the run's own schedule, "
                f"or start a new run"
            )
        super().load_state_dict(state_dict)

    def get_lr(self) -> list[float]:
        """Return each group's learning rate for the next optimizer update."""
        step = self.last_epoch
        if step < self.warmup_steps:
            return [lr * (step + 1) / self.warmup_steps for lr in self.base_lrs]
        if self.warmup_steps:
            progress = (step + 1 - self.warmup_steps) / (
                self.total_steps - self.warmup_steps
            )
        else:
            progress = step / (self.total_steps - 1)
        factor = 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return [self.min_lr + (lr - self.min_lr) * factor for lr in self.base_lrs]
