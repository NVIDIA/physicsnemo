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

Provides a factory function to build optimizers from configuration, and
:class:`MuonWithAuxAdamW`, a Muon optimizer that supports FSDP2-sharded
parameters.
"""

import math
from collections import defaultdict
from collections.abc import Callable

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, distribute_tensor
from physicsnemo.optim.muon import _batched_newton_schulz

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
        Configured optimizer instance.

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
        return torch.optim.AdamW(
            params,
            lr=cfg.lr,
            betas=cfg.betas,
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
            fused=cfg.fused,
            amsgrad=False,
        )
    elif name == "muon":
        return _build_muon(net, cfg)
    elif isinstance(name, tuple):
        # if you know what you're doing, you can pass the name and kwargs or any torch optimizer
        (name, opt_kwargs) = name
        opt_cls = getattr(torch.optim, name)
        return opt_cls(params, lr=cfg.lr, **opt_kwargs)
    else:
        raise ValueError(f"Unsupported optimizer '{name}'")


def param_group_base_lr(group: dict, cfg: OptimizerConfig) -> float:
    r"""Peak (post-warmup) learning rate of a parameter group, from the config."""
    if group.get("use_muon", False):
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


def _build_muon(net: torch.nn.Module, cfg: OptimizerConfig) -> "MuonWithAuxAdamW":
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

    muon_weight_decay = (
        muon_cfg.weight_decay if muon_cfg.weight_decay is not None else cfg.weight_decay
    )
    param_groups = [
        {"params": adamw_params, "use_muon": False},
        {
            "params": muon_params,
            "use_muon": True,
            "lr": _muon_lr(cfg),
            "weight_decay": muon_weight_decay,
            "momentum": muon_cfg.momentum,
            "nesterov": muon_cfg.nesterov,
            "ns_coefficients": muon_cfg.ns_coefficients,
            "ns_steps": muon_cfg.ns_steps,
            "eps": muon_cfg.eps,
            "adjust_lr_fn": muon_cfg.adjust_lr_fn,
        },
    ]
    if not adamw_params:
        param_groups = param_groups[1:]
    return MuonWithAuxAdamW(
        param_groups,
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        fused=cfg.fused,
    )


def _adjust_lr(lr: float, adjust_lr_fn: str, shape: torch.Size) -> float:
    # Same scaling as torch.optim.Muon, using the global (unsharded) shape.
    (rows, cols) = shape[:2]
    if adjust_lr_fn == "original":
        return lr * math.sqrt(max(1.0, rows / cols))
    elif adjust_lr_fn == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(rows, cols))
    raise ValueError(f"Unsupported adjust_lr_fn '{adjust_lr_fn}'")


def _local(t: Tensor) -> Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


class MuonWithAuxAdamW(torch.optim.AdamW):
    r"""Muon for selected 2-D weights and AdamW for all other parameters.

    A single optimizer whose parameter groups are flagged with ``use_muon``.
    Groups with ``use_muon=False`` are stepped by :class:`torch.optim.AdamW`.
    Groups with ``use_muon=True`` follow :class:`torch.optim.Muon` (state key
    ``momentum_buffer``), with the Newton-Schulz orthogonalization batched over
    equally-shaped matrices.

    Being one standard optimizer (rather than a
    :class:`physicsnemo.optim.CombinedOptimizer`) keeps the state dict in the
    standard ``state`` / ``param_groups`` format required by the distributed
    checkpoint utilities.

    Parameters may be FSDP2 / DTensor-sharded on any mesh. The momentum and
    weight-decay updates run on the local shards; each update matrix is then
    all-gathered (in bfloat16, the precision Newton-Schulz runs in),
    orthogonalized redundantly on every rank, and sliced back to the local
    shard. Ranks holding identical gradients (e.g. across the domain-parallel
    mesh) therefore compute identical updates.

    Muon group keys: ``lr``, ``weight_decay``, ``momentum``, ``nesterov``,
    ``ns_coefficients``, ``ns_steps``, ``eps``, ``adjust_lr_fn``; see
    :class:`torch.optim.Muon`. Remaining constructor arguments are those of
    :class:`torch.optim.AdamW` and serve as defaults for the AdamW groups.
    """

    def __init__(self, params, **adamw_kwargs):
        super().__init__(params, **adamw_kwargs)
        for group in self.param_groups:
            group.setdefault("use_muon", False)
            if group["use_muon"]:
                for p in group["params"]:
                    if p.ndim != 2:
                        raise ValueError("Muon parameters must be 2D matrices")

    def __setstate__(self, state: dict) -> None:
        # Adam.__setstate__ requires a "step" entry in the state of every
        # parameter, which Muon parameters do not have.
        if "param_groups" not in state:
            super().__setstate__(state)
            return
        param_groups = state["param_groups"]
        adamw_groups = [g for g in param_groups if not g.get("use_muon", False)]
        super().__setstate__({**state, "param_groups": adamw_groups})
        self.param_groups = param_groups

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        all_groups = self.param_groups
        adamw_groups = [g for g in all_groups if not g["use_muon"]]
        if adamw_groups:
            self.param_groups = adamw_groups
            try:
                super().step()
            finally:
                self.param_groups = all_groups

        for group in all_groups:
            if group["use_muon"]:
                self._muon_group_step(group)

        return loss

    def _muon_group_step(self, group: dict) -> None:
        lr = group["lr"]
        if isinstance(lr, Tensor):
            lr = lr.item()
        weight_decay = group["weight_decay"]
        momentum = group["momentum"]

        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        for p in params:
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p, memory_format=torch.preserve_format
                )

        local_params = [_local(p) for p in params]
        local_grads = [_local(p.grad) for p in params]
        local_bufs = [_local(self.state[p]["momentum_buffer"]) for p in params]

        torch._foreach_lerp_(local_bufs, local_grads, 1 - momentum)
        if group["nesterov"]:
            local_updates = torch._foreach_lerp(local_grads, local_bufs, momentum)
        else:
            local_updates = local_bufs
        if weight_decay != 0:
            torch._foreach_mul_(local_params, 1 - lr * weight_decay)

        # Bucket by global shape; the bucket order is identical on every rank,
        # so the all-gathers below are issued in the same order everywhere.
        buckets: dict[tuple, list[int]] = defaultdict(list)
        for i, p in enumerate(params):
            buckets[tuple(p.shape)].append(i)

        for shape, idxs in buckets.items():
            stacked = torch.stack(
                [self._gather_full(local_updates[i], params[i]) for i in idxs], dim=0
            )
            ortho = _batched_newton_schulz(
                stacked, group["ns_coefficients"], group["ns_steps"], group["eps"]
            )
            del stacked
            adjusted_lr = _adjust_lr(lr, group["adjust_lr_fn"], torch.Size(shape))
            for j, i in enumerate(idxs):
                local_ortho = self._local_shard(ortho[j], params[i])
                local_params[i].add_(
                    local_ortho.to(local_params[i].dtype), alpha=-adjusted_lr
                )

    @staticmethod
    def _gather_full(local_update: Tensor, param: Tensor) -> Tensor:
        # Newton-Schulz casts to bfloat16 first, so gathering in bfloat16 is exact.
        local_update = local_update.bfloat16()
        if not isinstance(param, DTensor):
            return local_update
        return DTensor.from_local(
            local_update,
            device_mesh=param.device_mesh,
            placements=param.placements,
            run_check=False,
            shape=param.shape,
            stride=param.stride(),
        ).full_tensor()

    @staticmethod
    def _local_shard(full: Tensor, param: Tensor) -> Tensor:
        if not isinstance(param, DTensor):
            return full
        # src_data_rank=None: every rank holds the full tensor, so slice locally
        # without communication.
        return distribute_tensor(
            full.contiguous(),
            param.device_mesh,
            param.placements,
            src_data_rank=None,
        ).to_local()

    @torch.no_grad()
    def materialize_state(self) -> None:
        r"""Initialize zero optimizer state for every parameter.

        Gives each parameter the state keys its own group uses (Muon:
        ``momentum_buffer``; AdamW: ``step``, ``exp_avg``, ``exp_avg_sq``),
        matching the sharding of the parameter. Used before loading a
        distributed checkpoint into a freshly constructed optimizer; see
        :mod:`utils.checkpoint_compat`.
        """
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if group["use_muon"]:
                    state.setdefault(
                        "momentum_buffer",
                        torch.zeros_like(p, memory_format=torch.preserve_format),
                    )
                    continue
                if "step" not in state:
                    # Same placement as torch.optim.AdamW._init_group
                    state["step"] = (
                        torch.zeros((), dtype=torch.float32, device=p.device)
                        if group["capturable"] or group["fused"]
                        else torch.tensor(0.0, dtype=torch.float32)
                    )
                for key in ("exp_avg", "exp_avg_sq"):
                    state.setdefault(
                        key, torch.zeros_like(p, memory_format=torch.preserve_format)
                    )
                if group["amsgrad"]:
                    state.setdefault(
                        "max_exp_avg_sq",
                        torch.zeros_like(p, memory_format=torch.preserve_format),
                    )
