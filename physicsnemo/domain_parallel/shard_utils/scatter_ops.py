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

r"""``scatter_add`` of sharded contributions into a replicated accumulator.

This is the pattern used to sum per-cell values onto mesh points. Each rank
scatters its own rows and the partial sums are all-reduced, so no assumption is
made about how the rows are split across ranks.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Partial, Replicate, Shard

from physicsnemo.domain_parallel import ShardTensor
from physicsnemo.domain_parallel.shard_tensor import (
    _torch_function_fallback_via_dtensor,
)
from physicsnemo.domain_parallel.shard_utils.exchange import _accumulator_dtype


def _is_supported(accumulator: torch.Tensor, dim: int, index: Any, src: Any) -> bool:
    r"""Whether the operands are a replicated accumulator fed by aligned shards."""
    if not (isinstance(index, ShardTensor) and isinstance(src, ShardTensor)):
        return False
    mesh = index._spec.mesh
    if mesh.ndim != 1 or src._spec.mesh != mesh:
        return False
    # A plain tensor is replicated by convention.
    if isinstance(accumulator, DTensor) and not (
        accumulator._spec.mesh == mesh
        and isinstance(accumulator._spec.placements[0], Replicate)
    ):
        return False
    # Only a shard along the scatter dim can be summed rank by rank: along any
    # other dim the local position would not match the global one.
    sharded = (Shard(dim % index.ndim),)
    if tuple(index._spec.placements) != sharded:
        return False
    if tuple(src._spec.placements) != sharded:
        return False
    d = sharded[0].dim
    index_rows = [s[d] for s in index._spec.sharding_shapes()[0]]
    src_rows = [s[d] for s in src._spec.sharding_shapes()[0]]
    return index_rows == src_rows


def scatter_add_wrapper(
    func: Callable,
    types: tuple[Any, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ShardTensor:
    r"""``__torch_function__`` handler for ``scatter_add`` and ``scatter_add_``.

    Handles a replicated accumulator with ``index`` and ``src`` sharded along
    the scatter dim. Every other layout goes to the DTensor fallback.

    Parameters
    ----------
    func : Callable
        ``torch.Tensor.scatter_add`` or ``torch.Tensor.scatter_add_``.
    types : tuple[Any, ...]
        Types of the input arguments (unused).
    args : tuple[Any, ...]
        ``(self, dim, index, src)``; some may be passed by name instead.
    kwargs : dict[str, Any]
        Keyword arguments.

    Returns
    -------
    ShardTensor
        The replicated result.
    """

    def _scatter_args(accumulator, dim, index, src):
        return accumulator, dim, index, src

    accumulator, dim, index, src = _scatter_args(*args, **kwargs)
    inplace = func is torch.Tensor.scatter_add_

    # An in-place update of a ShardTensor accumulator cannot be recorded on the
    # wrapper by autograd, so leave that case to the fallback.
    needs_grad = torch.is_grad_enabled() and (
        accumulator.requires_grad or src.requires_grad
    )
    if not _is_supported(accumulator, dim, index, src) or (
        inplace and needs_grad and isinstance(accumulator, ShardTensor)
    ):
        return _torch_function_fallback_via_dtensor(func, args, kwargs)

    mesh = index._spec.mesh
    local_src = src.to_local()
    acc_dtype = _accumulator_dtype(local_src.dtype)
    contribution = local_src.new_zeros(
        tuple(accumulator.shape), dtype=acc_dtype
    ).scatter_add(dim, index.to_local(), local_src.to(acc_dtype))
    total = (
        DTensor.from_local(contribution, mesh, [Partial()], run_check=False)
        .redistribute(mesh, [Replicate()])
        .to_local()
        .to(accumulator.dtype)
    )

    if isinstance(accumulator, ShardTensor):
        if inplace:
            # No gradient involved (checked above), so write the storage directly.
            result = accumulator._local_tensor.add_(total)
        else:
            result = accumulator.to_local() + total
    elif isinstance(accumulator, DTensor):
        result = accumulator.to_local() + total
    else:
        # The caller's own tensor (see ``ShardTensor.__torch_function__``).
        result = accumulator.add_(total) if inplace else accumulator + total
    return ShardTensor.from_local(
        result,
        mesh,
        [Replicate()],
        sharding_shapes="chunk",
        global_shape=tuple(result.shape),
    )


ShardTensor.register_function_handler(torch.Tensor.scatter_add, scatter_add_wrapper)
ShardTensor.register_function_handler(torch.Tensor.scatter_add_, scatter_add_wrapper)
