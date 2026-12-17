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

"""Connected components by a concurrent union-find in two Warp kernels, with no
host sync and the same code on every device.

1. One thread per pair finds the roots of its two elements, and while they
   differ, hooks the root of lower rank under the other by a compare-and-swap
   that expects it to still be a root. If another thread hooked it first, the
   thread carries on from the new roots. Its finds split the paths that they
   walk: each element passed is pointed at its grandparent.
2. One thread per pair points its two elements, which now share a root,
   straight at it, and puts the smaller index on the root by an atomic minimum.

Each element then takes its root's least index; an element in no pair is its own
root. On CPU, Warp runs a launch's threads one after another, which is one of
the schedules that the argument below covers.

Why the labels are right, whatever the schedule. A pointer, once changed, leads
to an element of higher rank: a hook writes an element of higher rank, and a
split writes a grandparent. So the pointers form a forest, and a root that is
hooked never becomes a root again; a hook therefore joins two trees, and a split
moves an element within its tree. Each value that a thread reads lies in the
tree of the element that it read, then and later, since trees only join. A
thread of step 1 stops when both its finds reach one root, or when its hook
succeeds: its two elements are then in one tree for good. A hook fails only when
its root was hooked meanwhile, under one of higher rank, so the lower rank of
the thread's two roots rises with each retry. After step 1 the trees are the
components, so a tree of two or more elements holds only elements of pairs. In
step 2 the roots are fixed and the finds only read, so each write points an
element at its root, and the minimum does not depend on the order of the writes.

Why ranks. Ranks are a fixed pseudo-random order of the indices,
``splitmix64``'s finalizer, a bijection of the 64-bit integers. With the
larger index hooked under the smaller instead, a chain can become a path as
deep as it is long while many threads walk it at once; a random order keeps
the trees shallow (Jayanti and Tarjan, "A randomized concurrent algorithm for
disjoint set union", PODC 2016).

Imported lazily by
:func:`~physicsnemo.mesh.utilities._duplicate_detection.vectorized_connected_components`,
so importing :mod:`physicsnemo.mesh` registers no kernels.
"""

import torch
import warp as wp
from jaxtyping import Int

from physicsnemo.core.function_spec import FunctionSpec


@wp.func
def _rank(x: wp.int64):
    """``splitmix64``'s finalizer of ``x``, compared as an unsigned integer."""
    z = wp.uint64(x)
    z = (z ^ (z >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
    return z ^ (z >> wp.uint64(31))


@wp.func
def _find_splitting(parent: wp.array(dtype=wp.int64), x: wp.int64):
    """The root of ``x``, pointing each element passed (a non-root) at its grandparent."""
    p = parent[x]
    g = parent[p]
    while g != p:
        parent[x] = g
        x = p
        p = g
        g = parent[p]
    return p


@wp.func
def _find(parent: wp.array(dtype=wp.int64), x: wp.int64):
    """The root of ``x``."""
    p = parent[x]
    while p != x:
        x = p
        p = parent[x]
    return x


@wp.kernel(enable_backward=False)
def _union_kernel(pairs: wp.array2d(dtype=wp.int64), parent: wp.array(dtype=wp.int64)):
    """Joins the trees of the two elements of pair ``tid``."""
    i = wp.tid()
    a = _find_splitting(parent, pairs[i, 0])
    b = _find_splitting(parent, pairs[i, 1])
    while a != b:
        low = a
        high = b
        if _rank(a) > _rank(b):
            low = b
            high = a
        seen = wp.atomic_cas(parent, low, low, high)
        if seen == low:
            break
        a = _find_splitting(parent, seen)
        b = _find_splitting(parent, high)


@wp.kernel(enable_backward=False)
def _root_kernel(
    pairs: wp.array2d(dtype=wp.int64),
    parent: wp.array(dtype=wp.int64),
    least: wp.array(dtype=wp.int64),
):
    """Points the two elements of pair ``tid``, which share a root, at it, and lowers
    the root's ``least`` to the smaller index (skipping the atomic where the root
    already holds a smaller index)."""
    i = wp.tid()
    a = pairs[i, 0]
    b = pairs[i, 1]
    r = _find(parent, a)
    if parent[a] != r:
        parent[a] = r
    if parent[b] != r:
        parent[b] = r
    e = wp.min(a, b)
    if e < least[r]:
        wp.atomic_min(least, r, e)


def connected_components(
    pairs: Int[torch.Tensor, "n_pairs 2"], n_elements: int
) -> Int[torch.Tensor, " n_elements"]:
    """The least index in the component of each element, from the pairs (see the
    module's docstring)."""
    least = torch.arange(n_elements, device=pairs.device)
    if len(pairs) == 0:
        return least
    low, high = pairs.aminmax()  # the kernels do not check their indices
    torch._assert_async((low >= 0) & (high < n_elements), "pairs out of range")
    parent = torch.arange(n_elements, device=pairs.device)
    device, stream = FunctionSpec.warp_launch_context(parent)
    with FunctionSpec.warp_stream_scope(stream):
        wp.init()
        arrays = [wp.from_torch(x) for x in (pairs.long(), parent, least)]
        for kernel, inputs in ((_union_kernel, arrays[:2]), (_root_kernel, arrays)):
            wp.launch(kernel, len(pairs), inputs, device=device, stream=stream)
    return least[parent]
