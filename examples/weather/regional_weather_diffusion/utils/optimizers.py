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

r"""
Optimizer utilities for StormCast training.

Provides a factory function to build optimizers from configuration, including
Muon for selected 2-D weights combined with AdamW for all other parameters.
"""

import torch
from physicsnemo.optim import CombinedOptimizer, Muon

from utils.config import MuonConfig, OptimizerConfig
from utils.parallel import shard_dim_selector


def build_optimizer(
    net: torch.nn.Module, cfg: OptimizerConfig
) -> torch.optim.Optimizer:
    r"""
    Construct an optimizer from a config dict.

    Parameters
    ----------
    net : torch.nn.Module
        Model whose trainable parameters are optimized. Parameter names are
        used to select the Muon parameters when ``cfg.name == "muon"``.
    cfg : OptimizerConfig
        Optimizer configuration with keys:
        - ``name`` : str
            Optimizer type: "adam", "adamw", "muon".
        - ``lr`` : float, optional
            Learning rate (overrides default_lr if specified).
        - ``betas`` : list of float, optional
            Adam beta parameters [beta1, beta2], default [0.9, 0.999].
        - ``weight_decay`` : float, optional
            Weight decay (L2 regularization), default 0.0.
        - ``eps`` : float, optional
            Adam epsilon for numerical stability, default 1e-8.
        - ``fused`` : bool, optional
            Use fused CUDA kernel for better performance, default True.
        - ``muon`` : MuonConfig, optional
            Muon settings, used only when ``name == "muon"``. The Adam settings
            above then apply to the AdamW optimizer of the non-Muon parameters.

    Returns
    -------
    torch.optim.Optimizer
        Configured optimizer instance. With ``name == "muon"``, a
        :class:`physicsnemo.optim.CombinedOptimizer` of
        :class:`torch.optim.AdamW` and :class:`physicsnemo.optim.Muon`.

    Raises
    ------
    ValueError
        If an unsupported optimizer name is provided.

    Examples
    --------
    >>> optimizer = build_optimizer(
    ...     model,
    ...     {"name": "adamw", "weight_decay": 0.01},
    ... )
    """
    name = cfg.name
    params = [p for p in net.parameters() if p.requires_grad]

    if name == "adam":
        return torch.optim.Adam(
            params,
            lr=cfg.lr,
            betas=cfg.betas,
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
            fused=cfg.fused,
        )
    elif name == "adamw":
        return _build_adamw(params, cfg)
    elif name == "muon":
        return _build_muon(net, cfg)
    elif isinstance(name, tuple):
        # if you know what you're doing, you can pass the name and kwargs or any torch optimizer
        (name, opt_kwargs) = name
        opt_cls = getattr(torch.optim, name)
        return opt_cls(params, lr=cfg.lr, **opt_kwargs)
    else:
        raise ValueError(f"Unsupported optimizer '{name}'")


def param_group_base_lr(
    group: dict, optimizer: torch.optim.Optimizer, cfg: OptimizerConfig
) -> float:
    r"""Peak (post-warmup) learning rate of a parameter group of *optimizer*,
    from the config."""
    if isinstance(optimizer, CombinedOptimizer):
        for opt in optimizer.optimizers:
            if isinstance(opt, Muon) and any(group is g for g in opt.param_groups):
                return _muon_lr(cfg)
    return cfg.lr


def _muon_lr(cfg: OptimizerConfig) -> float:
    return cfg.muon.lr if cfg.muon.lr is not None else cfg.lr


def is_muon_param(name: str, param: torch.nn.Parameter, cfg: MuonConfig) -> bool:
    r"""Whether a parameter is optimized by Muon (otherwise by AdamW).

    Muon optimizes trainable 2-D weight matrices whose name contains one of
    ``cfg.include`` and none of ``cfg.exclude``, and whose smaller side is at
    least ``cfg.min_dim``. Spatial parameters that are sharded over the domain
    mesh (see :func:`utils.parallel.shard_dim_selector`) always use AdamW: they
    are positional encodings, not weight matrices, and their gradients are
    genuinely per-shard rather than replicated across domain ranks.
    """
    return (
        param.requires_grad
        and param.ndim == 2
        and shard_dim_selector(name) is None
        and min(param.shape) >= cfg.min_dim
        and any(pattern in name for pattern in cfg.include)
        and not any(pattern in name for pattern in cfg.exclude)
    )


def _build_adamw(params: list, cfg: OptimizerConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        params,
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        fused=cfg.fused,
        amsgrad=False,
    )


def _build_muon(net: torch.nn.Module, cfg: OptimizerConfig) -> CombinedOptimizer:
    muon_cfg = cfg.muon
    muon_params = []
    adamw_params = []
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if is_muon_param(name, param, muon_cfg):
            muon_params.append(param)
        else:
            adamw_params.append(param)
    if not muon_params:
        raise ValueError(
            "No parameters selected for Muon; check training.optimizer.muon.include/exclude"
        )

    muon = Muon(
        muon_params,
        lr=_muon_lr(cfg),
        weight_decay=(
            muon_cfg.weight_decay
            if muon_cfg.weight_decay is not None
            else cfg.weight_decay
        ),
        momentum=muon_cfg.momentum,
        nesterov=muon_cfg.nesterov,
        ns_coefficients=muon_cfg.ns_coefficients,
        eps=muon_cfg.eps,
        ns_steps=muon_cfg.ns_steps,
        adjust_lr_fn=muon_cfg.adjust_lr_fn,
        distributed_ns=muon_cfg.distributed_ns,
    )
    # AdamW first: the trainer logs the LR of param_groups[0], and existing
    # Muon checkpoints of this recipe list the AdamW group first.
    optimizers = [muon]
    if adamw_params:
        optimizers.insert(0, _build_adamw(adamw_params, cfg))
    return CombinedOptimizer(optimizers)
