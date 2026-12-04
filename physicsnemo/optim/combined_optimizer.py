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

from collections.abc import Iterator, MutableMapping
from typing import Any, Callable, Sequence

import torch
from torch import Tensor
from torch.optim import Optimizer


class _CombinedState(MutableMapping):
    r"""The per-parameter state of several optimizers, as one mapping.

    ``state[p]`` reads and writes the state of ``p`` in the optimizer that
    owns it, creating an empty entry there on first access as
    :attr:`torch.optim.Optimizer.state` does. It looks up each optimizer's
    ``state`` on every access, so it stays current after
    :meth:`~torch.optim.Optimizer.load_state_dict` replaces them.
    """

    def __init__(self, optimizers: Sequence[Optimizer]):
        self._optimizers = optimizers
        self._owner = {
            id(p): opt
            for opt in optimizers
            for g in opt.param_groups
            for p in g["params"]
        }

    def _state_of(self, param: Tensor) -> dict[Tensor, Any]:
        try:
            return self._owner[id(param)].state
        except KeyError:
            raise KeyError(
                "parameter is not in any of the combined optimizers"
            ) from None

    def __getitem__(self, param: Tensor) -> Any:
        return self._state_of(param)[param]

    # MutableMapping derives these from __getitem__, which would create an
    # empty entry in the owner's defaultdict; like a single optimizer's state,
    # membership and get() must not. (DCP's _init_optim_state checks
    # bool(state), and dynamo checks `p not in optimizer.state`.)
    def __contains__(self, param: object) -> bool:
        opt = self._owner.get(id(param))
        return opt is not None and param in opt.state

    def get(self, param: Tensor, default: Any = None) -> Any:
        return self[param] if param in self else default

    def __setitem__(self, param: Tensor, value: Any) -> None:
        self._state_of(param)[param] = value

    def __delitem__(self, param: Tensor) -> None:
        del self._state_of(param)[param]

    def __iter__(self) -> Iterator[Tensor]:
        for opt in self._optimizers:
            yield from opt.state

    def __len__(self) -> int:
        return sum(len(opt.state) for opt in self._optimizers)

    def __repr__(self) -> str:
        return repr(dict(self))


class CombinedOptimizer(Optimizer):
    r"""Combine multiple PyTorch optimizers into a single Optimizer-like interface.

    This wrapper allows you to use different optimizers for different parts of a model
    while presenting a unified interface compatible with PyTorch's training loops and
    learning rate schedulers. The ``param_groups`` from all contained optimizers are
    concatenated, enabling schedulers to operate transparently across all parameters.

    Parameters
    ----------
    optimizers : Sequence[torch.optim.Optimizer]
        Sequence of PyTorch Optimizer instances to combine. Each optimizer
        should already be configured with its own parameters and hyperparameters.
        Must contain at least one optimizer.
    torch_compile_kwargs : dict[str, Any], optional
        Optional dictionary of keyword arguments to pass to ``torch.compile()``
        when compiling each optimizer's step function. If None, step functions
        are not compiled. Compiling can improve performance but may affect
        serialization. Default is None.

    Raises
    ------
    ValueError
        If ``optimizers`` is empty, or if any parameter appears in multiple
        optimizers (parameter groups must be disjoint).

    Notes
    -----
    * **Parameter Groups**: The ``param_groups`` attribute aggregates parameter
      groups from all underlying optimizers, making this wrapper compatible with
      learning rate schedulers.
    * **Closure Behavior**: When ``step()`` is called with a closure, the closure
      is passed to each underlying optimizer sequentially. This results in the
      closure being evaluated multiple times (at least once per optimizer), which
      triggers multiple forward and backward passes. This behavior matches calling
      ``step(closure)`` on each optimizer individually.
    * **Dynamic Parameter Addition**: The ``add_param_group()`` method is not
      supported. To add parameters dynamically, add them to the individual
      optimizers before creating the CombinedOptimizer, or create a new instance.
    * **State**: ``combined.state[p]`` is the state of ``p`` in the
      underlying optimizer that owns it, and writes to it reach that
      optimizer.
    * **Checkpoints**: :meth:`state_dict` returns the standard
      ``{"state", "param_groups"}`` format of a single optimizer, so the
      distributed checkpoint utilities (for example with FSDP2) handle a
      CombinedOptimizer like any other optimizer, and a checkpoint saved with
      FSDP2 also loads without distributed training. (The other direction,
      a checkpoint saved without distributed training loaded under FSDP2, is
      limited by DCP's handling of integer keys, as for any optimizer.)
    * **Serialization**: The optimizer can be pickled and unpickled. When
      ``torch_compile_kwargs`` is provided, the compiled step functions are
      reconstructed during unpickling.

    Examples
    --------
    Combine Adam for model backbone and SGD for the head:

    >>> import torch
    >>> import torch.nn as nn
    >>> from torch.optim import Adam, SGD
    >>> from physicsnemo.optim import CombinedOptimizer
    >>>
    >>> model = nn.Sequential(
    ...     nn.Linear(10, 20),  # backbone
    ...     nn.ReLU(),
    ...     nn.Linear(20, 2),   # head
    ... )
    >>> backbone_params = list(model[0].parameters())
    >>> head_params = list(model[2].parameters())
    >>>
    >>> opt1 = Adam(backbone_params, lr=1e-4)
    >>> opt2 = SGD(head_params, lr=1e-2, momentum=0.9)
    >>> combined_opt = CombinedOptimizer([opt1, opt2])
    >>>
    >>> # Use with a learning rate scheduler
    >>> scheduler = torch.optim.lr_scheduler.StepLR(combined_opt, step_size=10)
    >>>
    >>> # Standard training loop
    >>> for epoch in range(100):
    ...     combined_opt.zero_grad()
    ...     loss = model(torch.randn(32, 10)).sum()
    ...     loss.backward()
    ...     combined_opt.step()
    ...     scheduler.step()
    """

    def __init__(
        self,
        optimizers: Sequence[Optimizer],
        torch_compile_kwargs: dict[str, Any] | None = None,
    ):
        if not optimizers:
            raise ValueError("`optimizers` must contain at least one optimizer.")

        ### Validate that parameter groups are disjoint
        # Having overlapping parameters would cause silent bugs where the same
        # parameter is updated multiple times per step.
        seen_params: set[int] = set()
        for opt_idx, opt in enumerate(optimizers):
            for group_idx, group in enumerate(opt.param_groups):
                for param in group["params"]:
                    param_id = id(param)
                    if param_id in seen_params:
                        raise ValueError(
                            f"Parameter appears in multiple optimizers. "
                            f"Found duplicate in optimizer {opt_idx}, group {group_idx}. "
                            f"Each parameter must belong to exactly one optimizer to avoid "
                            f"being updated multiple times per step."
                        )
                    seen_params.add(param_id)

        self.optimizers = optimizers
        # Join torch.amp.GradScaler's sync-free protocol only when every
        # sub-optimizer does; ``step`` forwards ``grad_scale``/``found_inf``.
        self._step_supports_amp_scaling = all(
            getattr(opt, "_step_supports_amp_scaling", False) for opt in optimizers
        )
        self._torch_compile_kwargs = torch_compile_kwargs

        ### Aggregate parameter groups from all optimizers
        # We pass an empty defaults dict because hyperparameters are managed by
        # the individual optimizers, not this wrapper.
        param_groups = [g for opt in optimizers for g in opt.param_groups]

        # Flag to allow add_param_group during initialization
        self._initializing = True
        try:
            super().__init__(param_groups, defaults={})
        finally:
            self._initializing = False
        self.state = _CombinedState(optimizers)

        ### Setup step functions (optionally compiled)
        if torch_compile_kwargs is None:
            self.step_fns: list[Callable] = [opt.step for opt in optimizers]
        else:
            self.step_fns: list[Callable] = [
                torch.compile(opt.step, **torch_compile_kwargs) for opt in optimizers
            ]

    def zero_grad(self, set_to_none: bool = True) -> None:
        r"""Clear the gradients of all optimized parameters.

        This method delegates to the ``zero_grad()`` method of each underlying
        optimizer.

        Parameters
        ----------
        set_to_none : bool, optional
            If True (default), sets gradients to None instead of zero. This
            reduces memory usage and can improve performance. Matches the
            upstream PyTorch ``Optimizer.zero_grad()`` interface.
        """
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        r"""Perform a single optimization step.

        This method calls the ``step()`` method of each underlying optimizer. If a
        closure is provided, it is passed to each optimizer.

        Parameters
        ----------
        closure : Callable[[], float], optional
            Optional callable that reevaluates the model and returns the loss.
            If provided, it will be passed to each optimizer's step function.
            Default is None.

        Returns
        -------
        float or None
            The loss value returned by the last optimizer that returns a non-None
            value, or None if no closure was provided or no optimizer returned a
            value. When multiple optimizers return values, the result from the
            last optimizer in sequence takes precedence.

        Notes
        -----
        The return value semantics match PyTorch's ``Optimizer.step()`` interface,
        which returns ``float | None``. In practice, most closures return a
        ``torch.Tensor`` loss, and PyTorch optimizers that use the closure will
        call ``.item()`` on it internally before returning.

        If every sub-optimizer supports :class:`torch.amp.GradScaler`'s
        sync-free protocol (``_step_supports_amp_scaling``), so does this
        wrapper: the ``grad_scale`` and ``found_inf`` attributes that the scaler
        sets on it are forwarded to each sub-optimizer for the duration of its
        step.
        """
        amp_attrs = {
            name: getattr(self, name)
            for name in ("grad_scale", "found_inf")
            if hasattr(self, name)
        }
        loss = None
        for opt, step_fn in zip(self.optimizers, self.step_fns):
            for name, value in amp_attrs.items():
                setattr(opt, name, value)
            try:
                if closure is None:
                    step_fn()
                else:
                    res = step_fn(closure)
                    if res is not None:
                        loss = res
            finally:
                for name in amp_attrs:
                    if hasattr(opt, name):
                        delattr(opt, name)

        return loss

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        r"""Add a param group to the Optimizer's param_groups.

        This method is not supported for CombinedOptimizer as it would require
        logic to determine which underlying optimizer should handle the new group.

        Parameters
        ----------
        param_group : dict[str, Any]
            The parameter group to add.

        Raises
        ------
        NotImplementedError
            Always raises NotImplementedError unless called during initialization.
        """
        if getattr(self, "_initializing", False):
            super().add_param_group(param_group)
            return

        raise NotImplementedError(
            "CombinedOptimizer does not support add_param_group() after initialization, "
            "since it is ambiguous which optimizer should handle the new group.\n"
            "Add parameters to the underlying optimizers before creating the CombinedOptimizer."
        )

    def state_dict(self) -> dict[str, Any]:
        r"""Return the state of all optimizers as one standard state dict.

        The result has the same ``{"state", "param_groups"}`` format as a
        single :class:`torch.optim.Optimizer`'s, with the parameters numbered
        in ``param_groups`` order across all optimizers. Each optimizer's own
        :meth:`~torch.optim.Optimizer.state_dict` is used, so their packing
        rules and hooks apply. The format is what
        :func:`torch.distributed.checkpoint.state_dict.get_optimizer_state_dict`
        expects, so a checkpoint saved with FSDP2 has the same format as one
        saved without distributed training, and also loads without it.

        Returns
        -------
        dict[str, Any]
            A dictionary with keys ``"state"`` (per-parameter state, keyed by
            parameter index) and ``"param_groups"`` (every optimizer's groups,
            in order).

        Examples
        --------
        >>> import torch
        >>> from physicsnemo.optim import CombinedOptimizer
        >>> param1 = torch.nn.Parameter(torch.randn(3))
        >>> param2 = torch.nn.Parameter(torch.randn(3))
        >>> opt1 = torch.optim.SGD([param1], lr=0.01)
        >>> opt2 = torch.optim.Adam([param2], lr=0.001)
        >>> combined_opt = CombinedOptimizer([opt1, opt2])
        >>> state = combined_opt.state_dict()
        >>> sorted(state.keys())
        ['param_groups', 'state']
        >>> [group["params"] for group in state["param_groups"]]
        [[0], [1]]
        """
        state: dict[Any, Any] = {}
        param_groups: list[dict[str, Any]] = []
        offset = 0
        for opt in self.optimizers:
            sd = opt.state_dict()
            # Each optimizer numbers its parameters from 0; renumber them to
            # follow the previous optimizers' parameters.
            ids = sorted({i for g in sd["param_groups"] for i in g["params"]})
            remap = {old: offset + new for new, old in enumerate(ids)}
            offset += len(ids)
            state.update({remap[k]: v for k, v in sd["state"].items()})
            param_groups.extend(
                {**g, "params": [remap[i] for i in g["params"]]}
                for g in sd["param_groups"]
            )
        return {"state": state, "param_groups": param_groups}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        r"""Load the state of all optimizers from a dictionary.

        Accepts the standard format that :meth:`state_dict` returns, and the
        ``{"optimizers": [...]}`` format that earlier versions saved. In the
        standard format, the ``param_groups`` are split among the optimizers by
        their number of groups, in order, and each optimizer loads its groups
        and their parameters' state. The parameter keys may be indices or, as
        :func:`torch.distributed.checkpoint.state_dict.set_optimizer_state_dict`
        passes them, parameter names: each optimizer matches them to its
        parameters by position.

        Parameters
        ----------
        state_dict : dict[str, Any]
            A dictionary containing optimizer states, as returned by
            ``state_dict()``.

        Raises
        ------
        ValueError
            If the number of optimizers (earlier format) or of parameter groups
            (standard format) in ``state_dict`` does not match this instance.
        KeyError
            If ``state_dict`` has neither format.

        Notes
        -----
        After loading state, the ``param_groups`` attribute is refreshed to
        reflect the changes in the underlying optimizers.
        """
        if "optimizers" in state_dict:
            sub_state_dicts = self._split_legacy_state_dict(state_dict)
        elif "param_groups" in state_dict:
            sub_state_dicts = self._split_state_dict(state_dict)
        else:
            raise KeyError(
                "Expected state_dict to contain 'state' and 'param_groups' keys "
                f"(or 'optimizers' from an earlier version), but got keys: "
                f"{list(state_dict.keys())}"
            )

        ### Load state into each underlying optimizer
        for opt, sd in zip(self.optimizers, sub_state_dicts):
            opt.load_state_dict(sd)

        ### Refresh param_groups to reflect the new ones
        self.param_groups = [g for opt in self.optimizers for g in opt.param_groups]

    def _split_legacy_state_dict(
        self, state_dict: dict[str, Any]
    ) -> list[dict[str, Any]]:
        r"""Each optimizer's state dict from the earlier ``{"optimizers": [...]}`` format."""
        optimizer_states = state_dict["optimizers"]
        if len(optimizer_states) != len(self.optimizers):
            raise ValueError(
                f"State dict contains {len(optimizer_states)} optimizer(s), "
                f"but this CombinedOptimizer has {len(self.optimizers)} optimizer(s). "
                "Cannot load state from a different optimizer configuration."
            )
        return list(optimizer_states)

    def _split_state_dict(self, state_dict: dict[str, Any]) -> list[dict[str, Any]]:
        r"""Each optimizer's state dict from the standard format."""
        saved_groups = state_dict["param_groups"]
        n_groups = [len(opt.param_groups) for opt in self.optimizers]
        if len(saved_groups) != sum(n_groups):
            raise ValueError(
                f"State dict contains {len(saved_groups)} parameter group(s), "
                f"but this CombinedOptimizer has {sum(n_groups)} "
                f"({' + '.join(map(str, n_groups))} across its optimizers). "
                "Cannot load state from a different optimizer configuration."
            )
        saved_state = state_dict.get("state", {})
        sub_state_dicts = []
        start = 0
        for n in n_groups:
            groups = saved_groups[start : start + n]
            start += n
            keys = [k for g in groups for k in g["params"]]
            sub_state_dicts.append(
                {
                    "state": {k: saved_state[k] for k in keys if k in saved_state},
                    "param_groups": groups,
                }
            )
        return sub_state_dicts

    def __reduce__(
        self,
    ) -> tuple[type, tuple[Sequence[Optimizer], dict[str, Any] | None]]:
        r"""Pickle the optimizer as the arguments that construct it.

        :class:`torch.optim.Optimizer` pickles only its ``defaults``,
        ``state``, and ``param_groups``, which would drop the wrapped
        optimizers. Unpickling, and :func:`copy.deepcopy`, instead construct
        a new ``CombinedOptimizer`` from the copied optimizers, which also
        compiles its step functions again.

        Returns
        -------
        tuple
            The class, and the arguments to construct it with.
        """
        return type(self), (self.optimizers, self._torch_compile_kwargs)

    def __repr__(self) -> str:
        r"""Return a string representation of the CombinedOptimizer.

        Returns
        -------
        str
            A string showing the optimizer types being combined.
        """
        optimizer_types = [opt.__class__.__name__ for opt in self.optimizers]
        return f"CombinedOptimizer({', '.join(optimizer_types)})"
