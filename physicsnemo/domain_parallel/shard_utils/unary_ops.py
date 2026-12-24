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


r"""Unary operation helpers and functional intercept wrappers for ShardTensor.

This module provides:

- A functional-level wrapper for ``torch.unsqueeze`` that preserves and adjusts
  sharding metadata for ``ShardTensor``.
- Handlers for ``aten.unsqueeze.default`` at both ``__torch_function__`` and
  ``__torch_dispatch__`` so that direct ATen calls use the same sharding logic.
- Small utility helpers for normalizing dimensions and constructing shapes.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import (
    Shard,
)

from physicsnemo.domain_parallel import ShardTensor
from physicsnemo.domain_parallel.shard_tensor import (
    _torch_function_fallback_via_dtensor,
)

aten = torch.ops.aten


def unsqueeze_shape(shape: torch.Size | Sequence[int], dim: int) -> tuple[int, ...]:
    r"""Return a new plain int tuple with a singleton dimension inserted at ``dim``.

    If ``dim`` is within the current rank, the new dimension is inserted at
    that index. This mirrors the behavior of ``torch.unsqueeze`` at the shape level.

    Parameters
    ----------
    shape : torch.Size | Sequence[int]
        The original shape as a ``torch.Size`` or sequence of integers.
    dim : int
        The dimension index at which to insert a singleton dimension.

    Returns
    -------
    tuple[int, ...]
        A plain int tuple with the inserted dimension (never a ``torch.Size``,
        so it can be safely embedded in ``ShardTensorSpec._sharding_shapes``).
    """
    o_shape = list(shape)
    o_shape.insert(dim, 1)
    return tuple(o_shape)


def normalize_dim(dim: int, tensor_rank: int) -> int:
    r"""Normalize a possibly negative ``dim`` to a non-negative index for a given rank.

    Follows PyTorch semantics for unsqueeze: when ``dim < 0``, the effective
    index is ``tensor_rank + dim + 1``.

    Parameters
    ----------
    dim : int
        The (possibly negative) dimension index.
    tensor_rank : int
        The rank (number of dimensions) of the tensor.

    Returns
    -------
    int
        The normalized non-negative dimension index.
    """
    return dim if dim >= 0 else (dim % (tensor_rank + 1))


def unsqueeze_wrapper(
    func: Callable,
    types: tuple[Any, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ShardTensor:
    r"""Functional-level wrapper for ``torch.unsqueeze`` on ShardTensor.

    Ensures the output ShardTensor has correct placements and sharding shapes
    after inserting a singleton dimension. Replicated placements stay replicated.
    Sharded placements remain sharded, but their shard dimension is shifted by
    one if the unsqueezed dimension is before or equal to the shard dimension.

    Parameters
    ----------
    func : Callable
        The original function being wrapped (``torch.unsqueeze`` or
        ``torch.Tensor.unsqueeze``).
    types : tuple[Any, ...]
        Types of the input arguments (unused).
    args : tuple[Any, ...]
        Positional arguments. Expected to contain ``(input, dim)`` for
        ``torch.unsqueeze`` and ``(self, dim)`` for ``Tensor.unsqueeze``.
    kwargs : dict[str, Any]
        Keyword arguments (unused).

    Returns
    -------
    ShardTensor
        A new ShardTensor with the local tensor unsqueezed and sharding
        metadata adjusted.
    """
    # This is a _functional_level_ wrapper, so we're intercepting
    # torch.unsqueeze / Tensor.unsqueeze before they reach aten dispatch.

    # The reason we have this intercept is to ensure we get the output
    # sharding shapes correct on irregular data.

    # Unpack args from the __torch_function__ signature:
    input: ShardTensor = args[0]
    dim: int = args[1] if len(args) > 1 else kwargs.get("dim", 0)

    # Unsqueeze the underlying tensor:
    local_input = input.to_local()
    local_output = torch.unsqueeze(local_input, dim)

    tensor_rank = len(input.shape)

    # Normalize the dim against negative numbers:
    dim = normalize_dim(dim, tensor_rank)

    # Now, deal with tensor spec:

    in_placements = input._spec.placements

    output_placements = []

    for p in in_placements:
        # Replicated placements stay replicated

        # Sharded placements stay sharded, but if the unsqueeze
        # dim is before the sharded dim, the sharded dim is shifted by one
        if p.is_shard() and p.dim >= dim:
            output_placements.append(Shard(p.dim + 1))
        else:
            output_placements.append(p)

    in_sharding_shapes = input._spec.sharding_shapes()
    out_sharding_shapes: dict[int, list[tuple[int, ...]]] = {
        mesh_dim: [unsqueeze_shape(s, dim) for s in in_sharding_shapes[mesh_dim]]
        for mesh_dim in in_sharding_shapes.keys()
    }

    # If the unsqueeze dim is > the sharding dim, adjust it

    output = ShardTensor.from_local(
        local_output,
        input._spec.mesh,
        output_placements,
        out_sharding_shapes,
    )

    return output


def _unsqueeze_dispatch(tensor: ShardTensor, dim: int) -> ShardTensor:
    r"""Dispatch handler for ``aten.unsqueeze.default`` on :class:`ShardTensor`.

    Called at the ``__torch_dispatch__`` level so that direct ATen calls
    (e.g. from internal PyTorch or DTensor code) use the same sharding logic
    as the Python-level ``torch.unsqueeze`` / ``Tensor.unsqueeze``.

    Parameters
    ----------
    tensor : ShardTensor
        Input sharded tensor.
    dim : int
        Dimension at which to insert the singleton dimension.

    Returns
    -------
    ShardTensor
        Unsqueezed ShardTensor with correct placements and sharding shapes.
    """
    return unsqueeze_wrapper(aten.unsqueeze.default, (type(tensor),), (tensor, dim), {})


def expand_wrapper(
    func: Callable,
    types: tuple[Any, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ShardTensor:
    r"""``__torch_function__`` handler for ``expand``, ``expand_as`` and ``broadcast_to``.

    Each rank expands its own shard, so the sharded dim keeps its per-rank
    sizes. DTensor would instead rewrite that size to the ``torch.chunk`` split,
    which fails when the shards are split differently. Expanding a sharded dim
    itself (from size 1) falls back to DTensor.

    Parameters
    ----------
    func : Callable
        The intercepted function.
    types : tuple[Any, ...]
        Types of the input arguments (unused).
    args : tuple[Any, ...]
        ``(input, *sizes)``, ``(input, size)`` or ``(input, other)``.
    kwargs : dict[str, Any]
        Keyword arguments, if the sizes were passed by name.

    Returns
    -------
    ShardTensor
        The expanded tensor.
    """
    tensor = args[0] if args else kwargs["input"]
    if func is torch.Tensor.expand_as:
        other = args[1] if len(args) > 1 else kwargs["other"]
        # A grad-free scalar is not promoted, e.g. ``ones(()).expand_as(shard)``.
        # The result takes the layout of ``other``.
        if not isinstance(tensor, DTensor) and tensor.ndim == 0:
            local_other = other.to_local()
            return ShardTensor.from_local(
                tensor.expand(local_other.shape),
                other._spec.mesh,
                other._spec.placements,
                other._spec.sharding_shapes(),
                global_shape=tuple(other.shape),
            )
        size = other.shape
    elif len(args) > 1:
        size = args[1:]
    else:
        size = kwargs.get("size", kwargs.get("shape"))
    if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)):
        size = size[0]
    size = tuple(size)

    # ``expand`` may prepend new dims; the existing ones shift right by that much.
    n_new = len(size) - tensor.ndim
    placements = tensor._spec.placements
    shard_dims = {p.dim for p in placements if isinstance(p, Shard)}
    if (
        not isinstance(tensor, ShardTensor)
        or not shard_dims
        or n_new < 0
        or any(size[d + n_new] not in (-1, tensor.shape[d]) for d in shard_dims)
    ):
        return _torch_function_fallback_via_dtensor(func, args, kwargs)

    def _expanded(shape: Sequence[int]) -> tuple[int, ...]:
        # Sharded dims keep the shard's own extent; the others take the target.
        return tuple(size[:n_new]) + tuple(
            old if (d in shard_dims or size[d + n_new] == -1) else size[d + n_new]
            for d, old in enumerate(shape)
        )

    local_input = tensor.to_local()
    local_output = local_input.expand(_expanded(local_input.shape))

    return ShardTensor.from_local(
        local_output,
        tensor._spec.mesh,
        [Shard(p.dim + n_new) if isinstance(p, Shard) else p for p in placements],
        {
            mesh_dim: [_expanded(s) for s in shapes]
            for mesh_dim, shapes in tensor._spec.sharding_shapes().items()
        },
    )


def repeat_interleave_wrapper(
    func: Callable,
    types: tuple[Any, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ShardTensor:
    r"""``__torch_function__`` handler for ``repeat_interleave`` with an int ``repeats``.

    Each rank repeats its own shard, so no assumption is made about how the
    shards are split. Tensor-valued ``repeats`` and ``dim=None`` fall back to
    DTensor.

    Parameters
    ----------
    func : Callable
        The intercepted function.
    types : tuple[Any, ...]
        Types of the input arguments (unused).
    args : tuple[Any, ...]
        ``(input, repeats, dim)``; some may be passed by name instead.
    kwargs : dict[str, Any]
        Keyword arguments.

    Returns
    -------
    ShardTensor
        The repeated tensor.
    """

    def _repeat_args(input, repeats, dim=None, *, output_size=None):
        return input, repeats, dim

    tensor, repeats, dim = _repeat_args(*args, **kwargs)
    if (
        not isinstance(tensor, ShardTensor)
        or not isinstance(repeats, int)
        or dim is None
        or not any(isinstance(p, Shard) for p in tensor._spec.placements)
    ):
        return _torch_function_fallback_via_dtensor(func, args, kwargs)

    # PyTorch rejects a bad dim here, before it is wrapped into range below.
    torch.empty(tensor.shape, device="meta").repeat_interleave(repeats, dim=dim)
    dim = dim % tensor.ndim

    def _repeated(shape: Sequence[int]) -> tuple[int, ...]:
        return tuple(n * repeats if d == dim else n for d, n in enumerate(shape))

    return ShardTensor.from_local(
        tensor.to_local().repeat_interleave(repeats, dim=dim),
        tensor._spec.mesh,
        tensor._spec.placements,
        {
            mesh_dim: [_repeated(s) for s in shapes]
            for mesh_dim, shapes in tensor._spec.sharding_shapes().items()
        },
        global_shape=_repeated(tensor.shape),
    )


# Python-level function handlers (__torch_function__).
ShardTensor.register_function_handler(torch.Tensor.expand, expand_wrapper)
ShardTensor.register_function_handler(torch.Tensor.expand_as, expand_wrapper)
ShardTensor.register_function_handler(torch.broadcast_to, expand_wrapper)
ShardTensor.register_function_handler(
    torch.Tensor.repeat_interleave, repeat_interleave_wrapper
)
ShardTensor.register_function_handler(
    torch.repeat_interleave, repeat_interleave_wrapper
)
ShardTensor.register_function_handler(torch.unsqueeze, unsqueeze_wrapper)
ShardTensor.register_function_handler(torch.Tensor.unsqueeze, unsqueeze_wrapper)

# ATen op: can be invoked via __torch_function__ (e.g. PyTorch 2.6+ internal
# or DTensor codepaths) or via __torch_dispatch__.
ShardTensor.register_function_handler(aten.unsqueeze.default, unsqueeze_wrapper)
ShardTensor.register_dispatch_handler(aten.unsqueeze.default, _unsqueeze_dispatch)
