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

"""Plot the learning rate over a training run for each schedule in conf/scheduler/.

Each schedule is composed from ``conf/train.yaml`` and built as ``train.py``
builds it, over a one-parameter optimizer, then stepped as the training loop
steps it. Other arguments are Hydra overrides, as for ``train.py``::

    python src/plot_lr_schedules.py
    python src/plot_lr_schedules.py model=isla_surface training.num_epochs=100

A schedule that the overrides do not fit, such as ``warmup_cosine`` under
``model=smart_surface``, is skipped and its error printed to stderr.

The README's figure::

    python src/plot_lr_schedules.py --output ../../../../docs/img/unified_external_aero_recipe/lr_schedules.png
"""

import argparse
import sys
from pathlib import Path

import hydra
import torch
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException, InstantiationException
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from utils import resolve_scheduler

_CONF = Path(__file__).resolve().parent.parent / "conf"


def learning_rates(overrides: list[str], updates_per_epoch: int) -> list[float]:
    """Return the learning rate of every optimizer update of the run that
    ``conf/train.yaml`` composes with ``overrides``."""
    with initialize_config_dir(config_dir=str(_CONF), version_base=None):
        cfg = compose(config_name="train", overrides=overrides)
    resolve_scheduler(cfg, updates_per_epoch=updates_per_epoch)
    per_update = cfg.training.scheduler_update_mode == "step"
    optimizer = torch.optim.SGD(
        [torch.nn.Parameter(torch.zeros(1))], lr=cfg.training.optimizer.lr
    )
    scheduler = hydra.utils.instantiate(cfg.training.scheduler, optimizer=optimizer)
    lrs = []
    for _ in range(cfg.training.num_epochs):
        for _ in range(updates_per_epoch):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            if per_update:
                scheduler.step()
        if not per_update:
            scheduler.step()
    return lrs


def _e_notation(value: float, _pos: int) -> str:
    """Write a tick as the configs write a learning rate: 0.003 as 3e-3."""
    mantissa, exponent = f"{value:e}".split("e")
    return f"{float(mantissa):g}e{int(exponent)}" if value else "0"


def main(argv: list[str] | None = None) -> None:
    """Plot every schedule on linear and log axes, and save the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, as for train.py")
    parser.add_argument("--output", default="lr_schedules.png")
    parser.add_argument("--updates-per-epoch", type=int, default=100)
    args = parser.parse_intermixed_args(argv)

    with initialize_config_dir(config_dir=str(_CONF), version_base=None):
        choices = compose(
            config_name="train", overrides=args.overrides, return_hydra_config=True
        ).hydra.runtime.choices
    default = choices["scheduler@training.scheduler"]

    fig = Figure(figsize=(9, 3.2), layout="constrained")
    linear, log = fig.subplots(1, 2)
    names = (p.stem for p in (_CONF / "scheduler").glob("*.yaml"))
    for name in sorted(names, key=lambda n: (n != default, n)):
        try:
            lrs = learning_rates(
                [*args.overrides, f"scheduler@training.scheduler={name}"],
                args.updates_per_epoch,
            )
        except (ConfigCompositionException, InstantiationException) as err:
            ### Keys for one schedule, such as SMART's StepLR ones, fit no other.
            print(f"Skipping {name}: {err}", file=sys.stderr)
            continue
        epochs = [i / args.updates_per_epoch for i in range(len(lrs))]
        label = f"{name} (default)" if name == default else name
        for ax in (linear, log):
            ax.plot(epochs, lrs, label=label)
    linear.set_ylim(bottom=0)
    linear.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
    linear.set_ylabel("Learning rate")
    linear.legend(frameon=False)
    log.set_yscale("log")
    for ax in (linear, log):
        ax.yaxis.set_major_formatter(FuncFormatter(_e_notation))
        ax.set_xlabel("Epoch")
        ax.set_xlim(left=0)
        ax.grid(color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
