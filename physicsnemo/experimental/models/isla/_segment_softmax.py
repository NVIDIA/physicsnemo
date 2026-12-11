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

r"""The tree read's softmax over each point's pair list (the reference read).

For every prediction point :math:`q` with pairs :math:`p` (a cell or a virtual cell
:math:`j_p` each) the read is

.. math::

    z_{ph} = \kappa_{ph} + \langle q_{qh}, k_{j_p h} \rangle / \sqrt{c} + \log m_p,
    \qquad
    \mathrm{read}_{qh} = \frac{\sum_p e^{z_{ph}} v_{j_p h}}{\sum_p e^{z_{ph}}},

with :math:`\kappa_{ph}` the pair's kernel term (its basis through the block's kernel
weights, a matmul outside this module) and :math:`\log m_p` the source's log measure.
:func:`segment_softmax_read` materializes it pair by pair, with several
``(pairs, heads)`` tensors per block. It is the read on CPU and in float64, and the
oracle of the fused read (:mod:`._fused_read`), which serves CUDA and keeps nothing per
pair. The fused read shares the plan (:class:`PairPlan`).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint


def _offsets(sorted_idx: torch.Tensor, n: int) -> torch.Tensor:
    r"""Each of ``n`` segments' first row in the sorted index, and the row count."""
    bounds = torch.arange(n + 1, device=sorted_idx.device, dtype=sorted_idx.dtype)
    return torch.searchsorted(sorted_idx, bounds, out_int32=sorted_idx.dtype == torch.int32)


@dataclass
class PairPlan:
    r"""A pair list ``(qi, bj)`` grouped by point, with its regrouping by source.

    ``q_offsets`` ``(n_q + 1,)`` delimit each point's pairs; ``perm`` orders the pairs
    by source (stable) and ``b_offsets`` ``(n_b + 1,)`` delimit each source's pairs in
    that order; ``qi_by_b = qi[perm]``. The by-source half (``perm``, ``b_offsets``,
    ``qi_by_b``) is what the read's backward takes: it is built on first use
    (:attr:`by_source`), so a read without a backward never sorts the pairs.
    """

    qi: torch.Tensor
    bj: torch.Tensor
    n_q: int
    n_b: int
    q_offsets: torch.Tensor
    narrow: bool = False  # 32-bit indices with 64-bit offsets (build)

    @classmethod
    def build(
        cls, qi: torch.Tensor, bj: torch.Tensor, n_q: int, n_b: int, narrow: bool = False
    ) -> "PairPlan":
        r"""Index the pair list (``qi`` non-decreasing) by point and, on first use, by
        source. ``narrow`` (fewer than 2**31 pairs, points and sources) stores the
        indices ``qi``, ``bj``, ``perm`` and ``qi_by_b`` in int32, which the fused read
        widens on load, and the offsets in int64: half the plan's memory."""
        if narrow:
            qi, bj = qi.int(), bj.int()
        q_offsets = _offsets(qi, n_q)
        return cls(qi, bj, n_q, n_b, q_offsets.long() if narrow else q_offsets, narrow)

    @functools.cached_property
    def by_source(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""``(perm, b_offsets, qi_by_b)``."""
        ### A stable sort is unique, so 32-bit keys give the same permutation.
        perm = torch.argsort(self.bj.int() if self.n_b <= 2**31 else self.bj, stable=True)
        b_offsets, qi_by_b = _offsets(self.bj[perm], self.n_b), self.qi[perm]
        return (perm.int(), b_offsets.long(), qi_by_b) if self.narrow else (perm, b_offsets, qi_by_b)

    @property
    def perm(self) -> torch.Tensor:
        r"""The pairs in by-source order: a stable sort of the pairs by their source."""
        return self.by_source[0]

    @property
    def b_offsets(self) -> torch.Tensor:
        r"""Each source's first position in the by-source order, ``(n_b + 1,)``."""
        return self.by_source[1]

    @property
    def qi_by_b(self) -> torch.Tensor:
        r"""Each pair's point in the by-source order."""
        return self.by_source[2]

    def point_chunks(self, max_pairs: int) -> list[tuple[int, int, int, int, "PairPlan"]]:
        r"""The points in consecutive ranges ``[a, b)`` of at most ``max_pairs`` pairs each
        (a point with more is a range of its own), as ``(a, b, first pair, end pair,
        plan)``: each range's own plan, its points numbered from 0 (the plan itself when
        there is one range). Built once per ``max_pairs``, with one read of the offsets
        to the host."""
        cache = self.__dict__.setdefault("_point_chunks", {})
        if max_pairs not in cache:
            off = self.q_offsets.cpu()
            cuts = [0]
            while cuts[-1] < self.n_q:
                a = cuts[-1]
                b = int(torch.searchsorted(off, off[a] + max_pairs, right=True)) - 1
                cuts.append(min(max(b, a + 1), self.n_q))
            spans = [(a, b, int(off[a]), int(off[b])) for a, b in zip(cuts, cuts[1:])]
            cache[max_pairs] = [
                (a, b, pa, pb, self if len(spans) == 1 else PairPlan(
                    self.qi[pa:pb] - a, self.bj[pa:pb], b - a, self.n_b, self.q_offsets[a : b + 1] - pa, self.narrow
                ))
                for a, b, pa, pb in spans
            ]  # fmt: skip
        return cache[max_pairs]


def _eager_segment_softmax_read(ker, logm, q, k, v, plan: PairPlan, scale: float):
    r"""The read pair by pair (:func:`segment_softmax_read`)."""
    acc = torch.promote_types(q.dtype, torch.float32)
    qi, bj = plan.qi.long(), plan.bj.long()
    ### Cast before the gathers, so that their backward adds each source's (and each
    ### point's) pair gradients in acc and rounds once, as the fused read does.
    score = (q.to(acc)[qi] * k.to(acc)[bj]).sum(-1)
    logit = ker.to(acc) + score * scale + logm.to(acc)[:, None]
    counts = plan.q_offsets[1:] - plan.q_offsets[:-1]
    seg_max = torch.segment_reduce(logit.detach(), "max", lengths=counts, axis=0, unsafe=True)
    e = torch.exp(logit - seg_max[qi])
    den = e.new_zeros(plan.n_q, e.shape[1]).index_add(0, qi, e)
    num = e.new_zeros(plan.n_q, e.shape[1], v.shape[2]).index_add(0, qi, e[..., None] * v.to(acc)[bj])
    return num / den.clamp_min(torch.finfo(acc).tiny)[..., None]


def segment_softmax_read(
    ker: torch.Tensor,
    logm: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: PairPlan,
    scale: float | None = None,
) -> torch.Tensor:
    r"""Each point's softmax-weighted read of its pairs' values, ``(n_q, H, C)`` in float32
    (float64 if the inputs are): ``ker`` ``(P, H)`` the pairs' kernel terms, ``logm``
    ``(P,)``, ``q`` ``(n_q, H, KC)``, ``k`` ``(n_b, H, KC)``, ``v`` ``(n_b, H, C)``;
    ``scale`` defaults to ``1 / sqrt(KC)``. Differentiable in ``ker``, ``logm``, ``q``,
    ``k`` and ``v``."""
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[2])
    return _eager_segment_softmax_read(ker, logm, q, k, v, plan, float(scale))


def kernel_read(
    basis: torch.Tensor,
    w: torch.Tensor,
    src_logm: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: PairPlan,
    scale: float,
    max_pairs: int,
) -> torch.Tensor:
    r""":func:`segment_softmax_read` with the kernel term ``basis @ w.T`` (``basis``
    ``(P, F)``, ``w`` ``(H, F)``) and every source's log measure ``src_logm`` ``(n_b,)``,
    over ranges of consecutive points of at most ``max_pairs`` pairs each
    (:meth:`PairPlan.point_chunks`). With more than one range, each is checkpointed under
    gradient, so that, as in the fused read, nothing per pair but the basis is kept
    between forward and backward; a point's read is its own, so the ranges give the
    same values as one read of every pair."""

    def read(basis_c, q_c, sub, w, k, v, src_logm):
        return segment_softmax_read(basis_c @ w.t(), src_logm[sub.bj.long()], q_c, k, v, sub, scale)

    if plan.qi.shape[0] <= max_pairs:
        return read(basis, q, plan, w, k, v, src_logm)
    chunks = plan.point_chunks(max_pairs)
    wrap = functools.partial(checkpoint, use_reentrant=False) if torch.is_grad_enabled() else (lambda f, *a: f(*a))
    return torch.cat([wrap(read, basis[pa:pb], q[a:b], sub, w, k, v, src_logm) for a, b, pa, pb, sub in chunks])
