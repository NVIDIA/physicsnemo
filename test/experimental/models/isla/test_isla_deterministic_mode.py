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

"""ISLA's integer index bookkeeping under ``torch.use_deterministic_algorithms(True)``
on CUDA, as a scoring harness may set it.

There, an index write (``x[i] = v``, ``scatter_``) sorts its indices and writes each
run of equal ones in series, so a write that sends many entries to one slot takes
seconds. ISLA's writes send each entry to a slot of its own, or fill places in
order (``masked_scatter_``, a prefix sum, writes no index). Each test runs one site
in deterministic mode, checks its result against a reference, and checks that no
index write in ISLA's own code repeats an index.
"""

import contextlib
import traceback
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from physicsnemo.experimental.models.isla import _geometry as geometry
from physicsnemo.experimental.models.isla import _tree_intrinsic as tree_intrinsic
from physicsnemo.experimental.models.isla._tree_intrinsic import merge_by_point
from physicsnemo.experimental.models.isla._tree_read import (
    TREE_READ_THETA,
    BoundaryForest,
)
from test.experimental.models.isla._marks import requires_cuda
from test.experimental.models.isla._meshes import cloud

pytestmark = [pytest.mark.cuda, requires_cuda]

aten = torch.ops.aten
_ISLA = str(Path(geometry.__file__).parent)
_PUTS = {aten.index_put_.default, aten.index_put.default, aten._index_put_impl_.default}
_WRITES = {
    **dict.fromkeys(_PUTS, 1),
    aten.scatter_.src: 2,
    aten.scatter.src: 2,
    aten.scatter_.value: 2,
    aten.scatter.value: 2,
    aten.index_copy_.default: 2,
    aten.index_copy.default: 2,
}


class _IndexWrites(TorchDispatchMode):
    """Records ``file:line`` of each index write without accumulation whose
    innermost frame outside torch is ISLA's (``lines``), and of those whose integer
    1-D indices repeat (``repeated``)."""

    def __init__(self):
        super().__init__()
        self.lines, self.repeated = [], []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        at = _WRITES.get(func)
        accumulate = func in _PUTS and bool(
            kwargs.get("accumulate", len(args) > 3 and args[3])
        )
        if at is not None and not accumulate:
            frame = next(
                f
                for f in reversed(traceback.extract_stack()[:-1])
                if "/torch/" not in f.filename
            )
            if frame.filename.startswith(_ISLA):
                line = f"{Path(frame.filename).name}:{frame.lineno}"
                self.lines.append(line)
                index = args[at]
                index = (
                    [i for i in index if i is not None]
                    if isinstance(index, (list, tuple))
                    else [index]
                )
                ### (a mask's places are distinct)
                if all(i.dim() == 1 and i.dtype != torch.bool for i in index):
                    rows = torch.stack([i.cpu() for i in index], 1)
                    if torch.unique(rows, dim=0).shape[0] < rows.shape[0]:
                        self.repeated.append(line)
        return func(*args, **kwargs)


@contextlib.contextmanager
def deterministic():
    """Deterministic mode as a harness sets it (``warn_only``), restored after; yields
    the :class:`_IndexWrites` record of ISLA's index writes."""
    was, warn = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with _IndexWrites() as writes:
            yield writes
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn)


def _cells(f: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(f, 3, 3, dtype=torch.float64, generator=g)


@pytest.mark.parametrize("f", [1, 2, 3, 1000])
def test_parents_in_deterministic_mode_are_the_children_inverted(f):
    """``_parents`` of the search's tree gives each child its node and the root -1."""
    (left, right, *_), _, _ = geometry._preorder_cell_tree(
        _cells(f, f).cuda(), boxes=False
    )
    left_h, right_h = left.cpu(), right.cpu()
    inner = torch.nonzero(left_h >= 0)[:, 0]
    ref = torch.full_like(left_h, -1)
    ref[left_h[inner]], ref[right_h[inner]] = inner, inner
    with deterministic() as writes:
        parent = geometry._parents(left, right)
    assert torch.equal(parent.cpu(), ref)
    assert not writes.repeated


@pytest.mark.parametrize("f", [1, 2, 3, 1000])
def test_tree_boxes_in_deterministic_mode_bound_each_subtree_s_cells(f):
    """``_tree_boxes`` gives each node the least and greatest coordinates of the cells
    of its subtree (the rows of its leaves, contiguous in preorder: leaf i holds row
    i), each rounded outward to the nearest float32."""
    (left, right, escape, levels, leaf_cell, *_), _, s = geometry._preorder_cell_tree(
        _cells(f, f), boxes=False
    )
    n = left.shape[0]
    rows_before = torch.cumsum(
        torch.cat([torch.zeros(1, dtype=torch.long), (leaf_cell >= 0).long()]), 0
    )
    end = torch.where(escape >= 0, escape, n)
    pts = [s[rows_before[p] : rows_before[end[p]]].reshape(-1, 3) for p in range(n)]
    lo, hi = (
        torch.stack([x.amin(0) for x in pts]),
        torch.stack([x.amax(0) for x in pts]),
    )
    cuda = [t.cuda() for t in (s, left, right, leaf_cell)]
    with deterministic() as writes:
        lo32, hi32 = geometry._tree_boxes(
            *cuda[:3], [lv.cuda() for lv in levels], cuda[3]
        )
    lo32, hi32 = lo32.cpu(), hi32.cpu()
    inf = torch.full_like(lo32, torch.inf)
    assert (lo32.double() <= lo).all() and (lo32.nextafter(inf).double() > lo).all()
    assert (hi32.double() >= hi).all() and (hi32.nextafter(-inf).double() < hi).all()
    assert not writes.repeated


@pytest.mark.parametrize("n_near,n_far", [(5000, 3000), (0, 3000), (5000, 0), (0, 0)])
def test_merge_by_point_in_deterministic_mode_is_the_stable_sort(n_near, n_far):
    """``merge_by_point`` gives each point's near entries, then its far ones, each in
    its list's order: the stable sort of the joined lists by (point, far), with points
    that have no entries or one kind only, and empty lists. It writes no index."""
    g = torch.Generator().manual_seed(0)
    n_q = 300
    ### (near entries at every third point, far ones at the first half)
    near_t = (3 * torch.randint(0, n_q // 3, (n_near,), generator=g)).sort().values
    far_t = torch.randint(0, n_q // 2, (n_far,), generator=g).sort().values
    near_v = torch.randint(0, 10**6, (n_near,), generator=g)
    far_v = torch.randint(10**6, 2 * 10**6, (n_far,), generator=g)
    t, v = torch.cat([near_t, far_t]), torch.cat([near_v, far_v])
    order = torch.argsort(2 * t + (v >= 10**6), stable=True)
    with deterministic() as writes:
        qi, si = merge_by_point(
            *(x.cuda() for x in (near_t, near_v, far_t, far_v)), n_q
        )
    assert qi.dtype == si.dtype == torch.int64
    assert torch.equal(qi.cpu(), t[order]) and torch.equal(si.cpu(), v[order])
    assert not writes.lines


@pytest.mark.parametrize("walk", ["_box_pairs_warp", "_box_pairs_reference"])
def test_box_walk_lists_in_deterministic_mode_are_the_reference_lists(walk):
    """The intrinsic box walk, in Warp or in its torch reference, gives in
    deterministic mode the reference walk's lists without it, and writes no index."""
    pts, nrm, w, _ = cloud(3000, d=3, seed=8)
    q, _, _, _ = cloud(2000, d=3, seed=9, scale=(3.0,) * 3)
    pts, nrm, w, q = (t.cuda() for t in (pts, nrm, w, q))
    f = BoundaryForest.build(pts, w, nrm, None, theta=TREE_READ_THETA)
    args = (f.box_walk, f.frame_points(q), f.theta, False, f.n_cells)
    qi, si, n_node = tree_intrinsic._box_pairs_reference(*args)
    with deterministic() as writes:
        qi_w, si_w, n_node_w = getattr(tree_intrinsic, walk)(*args)
    assert torch.equal(qi_w, qi) and torch.equal(si_w, si) and n_node_w == n_node > 0
    assert not writes.lines
