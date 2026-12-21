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

r"""The interior task's boundary read: passive prediction points read every boundary cell.

In the interior task, every passive prediction point :math:`q` gets one more residual
update after every slice block: a read of every boundary cell :math:`j`. A softmax over
the cells of

.. math::

    z_{qjh} = K_h(\iota_{qj}) + \langle q_{qh}, k_{jh} \rangle / \sqrt{c} + \log \omega_j

weights the cells' values :math:`v_{jh}`. With :math:`\omega_j` the cell's share of the
boundary measure, the read is a measure-weighted mean over the boundary (a
quadrature). The kernel inputs :math:`\iota_{qj}` are invariants of the pair's relative
geometry (:func:`tree_pair_invariants`). Once per forward pass, one MLP maps them to
``KERNEL_READ_BASIS`` basis functions per pair (:class:`_KernelBasis`), and each
block's kernel :math:`K_h` is a learned linear combination of that basis per head. The
values, keys and queries are linear maps of invariant token states (the cell's and the
point's own), so the read is invariant and the equivariant heads assemble every
output. Read pair by pair, it costs one term per (point, cell) pair, :math:`Q N` per
block: 1e8 on an airfoil of a thousand cells, 4e10 on a car of 200,000.

The read runs through a forest of trees over the boundary's cells
(:class:`BoundaryForest`), which each prediction point walks once, as an N-body code
walks its tree once per body. A point reads the cells of nearby leaves one by one,
and a distant cluster :math:`C` through one *virtual cell*: the
cluster's measure-weighted centroid, its measure-weighted mean normal (renormalized),
its total measure :math:`\Omega_C = \sum_{j \in C} \omega_j`, and the measure-weighted
means of its cells' keys and values at the block's depth. Because the read is a
quadrature, the virtual cell is the cluster's monopole: if the pair logit were constant
over the cluster, :math:`\sum_{j \in C} \omega_j e^{z_{qj}} v_j` would equal
:math:`\Omega_C e^{z_{qC}} v_C` exactly.

The kernel reads a cell's normal only through cosines, so a cluster is a usable virtual
cell only when its normals agree. The mean normal of a cluster spanning both faces of a
thin body is a random direction. Each tree (:mod:`~._tree_intrinsic`) therefore splits
a node by its cells' positions and normals together, at their own centroid across
their joint principal axis, so that opposite faces part, and a node is read as one
cell only when its normals' chord and its extent pass one test against the point.
When the cells declare boundary conditions, each condition gets its own tree, so a
node summarises one condition and its quadrature is that condition's own.

Carried vectors. The last block's read also averages
fixed vector values of the sources (:func:`carried_sources`) with each head's own
softmax weights :math:`\alpha^{(h)}_{qj}`: the mean position :math:`\sum_j
\alpha^{(h)}_{qj} r_j`, the mean normal and the mean of each boundary vector channel.
They are the same for every head, and every path (the reference read, where they
ride as further value channels; the fused one, which takes them as an operand of its
own; each chunk of points) weighs them with exactly the weights of the learned
values. A node's are the measure-weighted means of its cells',
as its keys and values are.

A point walks every tree. A node is admitted when :math:`(D / r)^2 + c^2 < \theta^2`,
with :math:`c = \sqrt{2 (1 - |\bar n|)}` the measure-weighted RMS chord of its normals
about their mean, :math:`D` a bound on its cells' diameter and :math:`r` the point's
distance from it (:mod:`~._tree_intrinsic`: the node's sphere and its box in its own
frame, tested in float32 with a certified margin). A leaf that is not admitted
contributes its cells; any other node hands the point to its two children. At
:math:`\theta = 0` no node is admitted and the read is exact, pair for pair. The
model reads at its ``tree_read_theta`` (default ``TREE_READ_THETA``).

Symmetries. A point's list depends on the forest and the point alone, so the read is
exactly query independent at every :math:`\theta`: a point's prediction depends on the
boundary and the point, never on the other prediction points. At :math:`\theta = 0`
every contract of the exact read holds exactly: Euclidean equivariance, the similarity
gauge, boundary-refinement and measure-scale invariance. At finite :math:`\theta` the
forest reads no frame: each node's split, bounds and own frame are functions of its
cells alone. A rotation, reflection, translation or rescale of the case then gives, for
the same cells, the same clusters and the same lists for every point, up to the trees'
ties (a tied top eigenvalue, cells exactly on a split plane, as on a symmetric boundary
or a uniform grid patch) and the pose's rounding, so the read is the same
approximation in every pose. Rounding decides a split at a tie, so there the trees can
differ between poses and between CPU and CUDA (in ISLA the cells are the drawn tokens,
whose draw orders them in the boundary's canonical frame: :mod:`~.model`, *Where the
covariance is exact*). At
:math:`\theta > 0` the read is piecewise smooth: the output jumps where a cluster's
admission changes, as the point or the boundary's vertices move. Between the jumps a
virtual cell takes the gradient of its definition in its cells: its position, normal
and measure in their positions, normals and weights (:class:`_ClusterGeometry`), and
its means of the cells' values (keys, values and carried vectors) in those values and
weights (:func:`read_node_means`). Its means of the cells' rank-1 inputs take the weights'
gradient alone (:func:`tree_read_walk`). With more than one declared condition, a node's
share shift takes no gradient from its condition's total measure :math:`A_k`
(:func:`walk_range_pairs`). At :math:`\theta = 0` the read is
smooth, and the read's own derivatives in the prediction points and in the boundary's cells are complete:
the pair invariants take a gradient whenever the geometry requires one
(:func:`_chunked_basis_from_plan`). They take the cells' rank-1 inputs without their
gradient (:func:`tree_pair_invariants`): those come from learned maps, and a gradient in
them would change training. The whole model's derivative in the boundary's
vertices also passes through the token draw's weights and the slice blocks (see
``tree_read_theta`` in :class:`~physicsnemo.experimental.models.isla.ISLA`).

Rounding. The forest is built and walked outside autocast, in the inputs' precision.
Its coordinates, about each condition's measure-weighted centroid, are computed in
float64 and rounded once, so a bf16-autocast forward builds bitwise the float32
forward's forest. The trees are built in float64, and the walk's float32 test carries
a certified margin, so a node it admits passes the exact test. Rounding still decides
the generic cases: cells within rounding of a split plane, or points of the criterion.

Constants. At a fixed :math:`\theta`, two choices change the cost and the grouping of
the exact pairs, and at :math:`\theta = 0` they change nothing: the leaf size (cells
per leaf: the model's ``tree_read_leaf_size``, default ``TREE_READ_LEAF_SIZE``) and
``TREE_READ_PAIR_CHUNK`` (pairs per chunk of the basis evaluation).
"""

import dataclasses
import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from physicsnemo.experimental.models.isla import _fallback
from physicsnemo.experimental.models.isla import _fused_basis as fused_basis
from physicsnemo.experimental.models.isla import _fused_read as fused_read
from physicsnemo.experimental.models.isla._blocks import _block_compile_options
from physicsnemo.experimental.models.isla._segment_softmax import (
    PairPlan,
    kernel_read,
)
from physicsnemo.experimental.models.isla._tree_intrinsic import (
    box_pairs,
    forest_means,
    intrinsic_structure,
)

logger = logging.getLogger(__name__)
#: Why the fused read used the reference kernel basis or read, each message logged once.
_FALLBACKS_LOGGED: set[str] = set()


def _log_fallback(message: str, cuda: bool) -> None:
    r"""``message``, once per process: a warning on CUDA (:func:`._fallback.not_taken`),
    else at info level."""
    if message in _FALLBACKS_LOGGED:
        return
    _FALLBACKS_LOGGED.add(message)
    if cuda:
        _fallback.not_taken(message)
    else:
        logger.info(message)

#: Heads of the read; each head owns ``KERNEL_READ_WIDTH // KERNEL_READ_HEADS`` value
#: channels.
KERNEL_READ_HEADS = 8
#: Value channels of the read (all heads together).
KERNEL_READ_WIDTH = 64
#: Query/key channels per head.
KERNEL_READ_KEY = 4
#: Hidden width of the shared kernel MLP on the pair invariants.
KERNEL_READ_HIDDEN = 64
#: Kernel basis functions of the pair invariants, shared by every block; each block's
#: kernel is a learned linear combination of them per head.
KERNEL_READ_BASIS = 16
#: The default Barnes-Hut opening angle of the model's read (ISLA's
#: ``tree_read_theta``). Read a model at the angle it was trained at: the kernel learns
#: to read the clusters' aggregates.
TREE_READ_THETA = 1.0

#: The default boundary cells per tree leaf (ISLA's ``tree_read_leaf_size``): at a fixed
#: ``theta`` it sets how many cells an opened leaf contributes; at ``theta = 0`` it
#: changes nothing.
TREE_READ_LEAF_SIZE = 4
#: Pairs per chunk of the kernel-basis evaluation (memory only; each chunk's
#: invariants are built once, its MLP activations are rebuilt in backward).
TREE_READ_PAIR_CHUNK = 1 << 22

_COMPILED: dict = {}


def _compiled(fn, component: str):
    r"""``fn`` through :func:`torch.compile` with dynamic shapes, built once per function,
    falling back to eager as ``component`` (:mod:`._fallback`). Parameters enter as
    arguments, so one graph serves every block and every point count (sizes 0 and 1
    aside, which torch.compile specializes)."""
    ### The slice blocks' options and Inductor's deterministic mode, as their compiles
    ### take them (ISLA._compile_block): Inductor keeps a thread's first choices for its
    ### later compiles, so every compile of the model names the same ones.
    if fn not in _COMPILED:
        options = {**_block_compile_options(), "deterministic": True}
        _COMPILED[fn] = _fallback.compiled(component, fn, dynamic=True, options=options)
    return _COMPILED[fn]


@dataclass
class BoundaryForest:
    r"""One case's boundary as a forest of trees, one per group of cells (declared
    condition), split by the cells' own moments (:mod:`~._tree_intrinsic`), with the
    trees' nodes in one table (tree by tree) and the cells in one order (tree by tree,
    each tree's cells in its leaf order).

    Node ``m`` holds the cells ``cells[range_start[m] : range_start[m] +
    range_count[m]]``; its virtual cell is ``center[m]``, ``normal[m]``,
    ``vecs[m]`` and ``measure[m]``. ``levels`` groups the internal nodes by depth,
    deepest first, with their children, for the bottom-up sums of :func:`node_means`.
    ``box_walk`` is the walk's table (each node's sphere and box in its own frame:
    :func:`~._tree_intrinsic.box_pairs`).
    """

    n_cells: int
    theta: float
    origin: torch.Tensor  # (d,) float64, the cells' measure-weighted centroid
    group_origin: torch.Tensor  # (G, d) float64, each group's measure-weighted centroid; its tree lives in x - origin_g
    node_offset: torch.Tensor  # (T + 1,) each tree's first node in the table
    cells: torch.Tensor  # (N,) every cell once, in forest order
    range_start: torch.Tensor  # (M,) each node's first position in ``cells``
    range_count: torch.Tensor  # (M,)
    left: torch.Tensor  # (M,) child in the table, -1 at a leaf
    right: torch.Tensor  # (M,)
    leaf_ids: torch.Tensor  # (L,) the leaves, in position order
    position_leaf: torch.Tensor  # (N,) the leaf (counted in ``leaf_ids``) of each position
    levels: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    center: torch.Tensor  # (M, d) measure-weighted centroid
    normal: torch.Tensor  # (M, d) renormalized measure-weighted mean normal
    normal_length: torch.Tensor  # (M,) the mean normal's length before renormalization
    vecs: torch.Tensor | None  # (M, P, d) measure-weighted mean rank-1 inputs
    measure: torch.Tensor  # (M,) total measure
    box_walk: dict

    @property
    def n_nodes(self) -> int:
        r"""The number of nodes ``M`` of the forest."""
        return int(self.range_start.shape[0])

    @classmethod
    def build(
        cls,
        points: torch.Tensor,
        measure: torch.Tensor,
        normals: torch.Tensor,
        vecs: torch.Tensor | None,
        *,
        theta: float,
        leaf_size: int = TREE_READ_LEAF_SIZE,
        eps: float = 1e-12,
        groups: torch.Tensor | None = None,
        structure: dict | None = None,
    ) -> "BoundaryForest":
        r"""The forest over cells at ``points`` ``(N, d)`` with ``measure`` ``(N,)``,
        unit ``normals`` ``(N, d)`` and rank-1 inputs ``vecs`` ``(N, P, d)`` or
        ``None``.

        ``groups`` ``(N,)`` int64 is each cell's declared condition (``None``: one
        group). Each group gets its own tree, in coordinates about its own
        measure-weighted centroid; trees go group by group in ascending order. No
        gradient flows into the forest (a numerical device), and a forward under
        autocast builds the same forest (the module docstring's *Rounding*).

        The forest is made in two steps: its :meth:`structure`, then the nodes' means,
        which alone read ``vecs``. ``structure`` is that first step already made, from
        these cells and arguments (``None``: made here)."""
        with torch.autocast(points.device.type, enabled=False):
            if structure is None:
                structure = cls.structure(points, measure, normals, theta=theta, leaf_size=leaf_size, groups=groups)
            points, measure, normals = points.detach(), measure.detach(), normals.detach()
            tables = dict(structure)
            del tables["sums"]
            center, mean_n, node_vecs = forest_means(
                structure, points, measure, normals, None if vecs is None else vecs.detach()
            )
            length = mean_n.norm(dim=-1)
            return cls(
                **tables,
                center=center,
                vecs=node_vecs,
                normal=mean_n / length[:, None].clamp_min(eps),
                normal_length=length,
            )

    @classmethod
    def structure(
        cls,
        points: torch.Tensor,
        measure: torch.Tensor,
        normals: torch.Tensor,
        *,
        theta: float,
        leaf_size: int = TREE_READ_LEAF_SIZE,
        groups: torch.Tensor | None = None,
    ) -> dict:
        r"""The first step of :meth:`build`, with its arguments: the forest's trees and
        its nodes' tables, without the nodes' means. It reads the cells' positions,
        measures and normals and no rank-1 input, so it can be made before they are;
        :meth:`build` takes it as ``structure``."""
        with torch.autocast(points.device.type, enabled=False):
            return intrinsic_structure(points, measure, normals, theta, leaf_size, groups)

    def frame_points(self, points: torch.Tensor) -> torch.Tensor:
        r"""The points in the trees' coordinates, as the cells are (:meth:`build`):
        about each group's origin in float64, rounded once to the points' dtype,
        outside autocast; ``(Q, d)`` for a forest of one group, ``(G, Q, d)`` for ``G``
        groups, whose trees each read their own group's row."""
        with torch.autocast(points.device.type, enabled=False):
            x = points.detach().double()
            if self.group_origin.shape[0] == 1:
                return (x - self.origin).to(points.dtype)
            return torch.stack([x - o for o in self.group_origin]).to(points.dtype)

    def frame_pairs(
        self, points_f: torch.Tensor, count_only: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, int] | torch.Tensor:
        r"""Every point's list ``(qi, si, n_node)``, sorted by point, for points already
        in the trees' coordinates (:meth:`frame_points`). ``si`` below ``n_cells`` names
        a cell and ``n_cells + m`` names node ``m``; ``n_node`` counts the node entries.
        Each tree is walked once per point at the forest's ``theta``, for which its
        table was made (:func:`~._tree_intrinsic.box_pairs`). A node is admitted only
        when it is certainly well separated from the point and its normals are coherent,
        so each point's list holds every cell exactly once, as itself or inside one
        node. In each point's list the cells come first, tree by tree, then the nodes,
        tree by tree. With ``count_only`` each point's number of pairs ``(Q,)`` alone,
        which the walk counts without making the lists."""
        with torch.autocast(points_f.device.type, enabled=False):
            return box_pairs(self.box_walk, points_f, self.theta, count_only, self.n_cells)


@dataclass
class TreeReadPairs:
    r"""The tree read's pairs of one forward pass, every case flattened: ``plan`` over
    the ``B * Q`` points and the virtual sources (each case's ``N`` cells followed by
    its forest's nodes), the kernel basis of every pair, every source's log measure,
    the cells' measure fractions, and each case's forest."""

    plan: PairPlan
    basis: torch.Tensor  # (P, KERNEL_READ_BASIS)
    src_log_m: torch.Tensor  # (n_b,) every source's log measure
    omega: torch.Tensor  # (B * N,) the cells' measure fractions
    forests: list[BoundaryForest]
    n_cells: int
    n_queries: int
    n_pairs_node: int  # (point, node) pairs over every case
    kernel: str = "reference"  # the blocks' read: "reference" or "fused" (_fused_read.py)
    basis_sink: tuple | None = None  # the fused reads' shared basis gradient (fused_read.basis_sink)

    @property
    def n_pairs(self) -> int:
        return int(self.plan.qi.shape[0])


def node_means(x: torch.Tensor, forest: BoundaryForest, omega: torch.Tensor) -> torch.Tensor:
    r"""The measure-weighted mean ``(M, ...)`` of the cells' rows ``x`` ``(N, ...)`` over
    every node of the forest, differentiable in ``x``. The weights ``omega`` take no
    gradient here, as in
    :func:`~physicsnemo.experimental.models.isla._fused_read.fused_node_means`;
    :func:`read_node_means` adds theirs.
    One scatter over the forest order gives the leaves' sums; each internal node is
    then the sum of its two children, depth by depth up to the roots (a tree of
    pairwise sums, no cancellation). The sums run in float64 for float64 rows and in
    float32 for float32, bfloat16 and float16 rows."""
    work = torch.float64 if x.dtype == torch.float64 else torch.float32
    cells = forest.cells
    flat = x.reshape(x.shape[0], -1).to(work)[cells]
    weighted = flat * omega.detach()[cells, None].to(work)
    n_leaves = forest.leaf_ids.shape[0]
    leaf_sums = weighted.new_zeros(n_leaves, weighted.shape[1]).index_add(
        0, forest.position_leaf, weighted
    )
    sums = weighted.new_zeros(forest.n_nodes, weighted.shape[1]).index_put(
        (forest.leaf_ids,), leaf_sums
    )
    for nodes, left, right in forest.levels:
        sums = sums.index_put((nodes,), sums[left] + sums[right])
    measure = forest.measure.to(work).clamp_min(torch.finfo(work).tiny)
    return (sums / measure[:, None]).to(x.dtype).reshape(forest.n_nodes, *x.shape[1:])


def _inverse_measure(forest: BoundaryForest) -> torch.Tensor:
    r"""The inverse of the nodes' measures ``(M, 1)`` float64, zero for a node of zero
    measure: its means are zero and take no gradient."""
    w = forest.measure.double()
    return torch.where(w > 0, 1 / w.where(w > 0, 1), 0)[:, None]


def _sum_down_tree(acc: torch.Tensor, forest: BoundaryForest) -> torch.Tensor:
    r"""Each cell's sum ``(N, D)`` of the rows ``acc`` ``(M, D)`` of the nodes that
    hold it: ``acc`` summed down each tree, root to leaf, in place (the transpose of
    :func:`node_means`' sums up the tree), then gathered from each cell's leaf. No
    atomic add and no scan, so its bits repeat on CUDA."""
    for nodes, left, right in reversed(forest.levels):
        acc[left] += acc[nodes]
        acc[right] += acc[nodes]
    per_cell = acc.new_empty(forest.n_cells, acc.shape[1])
    per_cell[forest.cells] = acc[forest.leaf_ids][forest.position_leaf]
    return per_cell


class _NodeMeanWeights(torch.autograd.Function):
    r"""The weights' gradient of the nodes' means: ``apply(means, x, omega, forest)``
    returns ``means`` ``(M, D)`` (the nodes' means of the cells' rows ``x`` ``(N, D)``, as
    :func:`node_means` or the forest's build makes them) as they are, passes their
    gradient through, and adds that of :math:`\bar x_m = \sum_{j \in m} \omega_j x_j /
    \Omega_m` in the weights ``omega`` ``(N,)``: :math:`\partial \bar x_m / \partial
    \omega_j = (x_j - \bar x_m) / \Omega_m`. Backward runs in float64 and sums each
    node's coefficients down its tree (:func:`_sum_down_tree`)."""

    @staticmethod
    def forward(ctx, means, x, omega, forest: BoundaryForest):
        ctx.forest = forest
        ctx.save_for_backward(means, x, omega)
        return means

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        f, (means, x, omega) = ctx.forest, ctx.saved_tensors
        a = g.double() * _inverse_measure(f)
        per_cell = _sum_down_tree(torch.cat([a, (a * means.double()).sum(-1, keepdim=True)], dim=1), f)
        g_w = (x.double() * per_cell[:, :-1]).sum(-1) - per_cell[:, -1]
        return g, None, g_w.to(omega.dtype), None


def read_node_means(x: torch.Tensor, forest: BoundaryForest, omega: torch.Tensor, kernel: str) -> torch.Tensor:
    r"""The nodes' means of the cells' rows ``x`` ``(N, D)`` as the read takes them:
    through the fused read's kernels (``kernel`` ``"fused"``,
    :func:`~physicsnemo.experimental.models.isla._fused_read.fused_node_means`) where
    they apply, else :func:`node_means`. At ``theta > 0``, under gradient and when the
    weights ``omega`` require one (the boundary's measures do), the means take the
    weights' gradient too (:class:`_NodeMeanWeights`, the same values)."""
    if kernel == "fused" and fused_read.node_means_supported(x):
        means = _fallback.run(
            "fused node means", lambda: fused_read.fused_node_means(x, forest, omega), lambda: node_means(x, forest, omega)
        )
    else:
        means = node_means(x, forest, omega)
    if forest.theta > 0 and torch.is_grad_enabled() and omega.requires_grad:
        means = _NodeMeanWeights.apply(means, x, omega, forest)
    return means


class _ClusterGeometry(torch.autograd.Function):
    r"""The nodes' virtual cells as functions of their cells: ``apply(r, n, omega,
    forest, eps)`` returns the forest's ``center``, ``normal`` and ``measure`` as they
    are, bitwise, and takes the gradient of their definitions in the cells' positions
    ``r`` ``(N, d)``, normals ``n`` and weights ``omega`` ``(N,)``: :math:`\Omega_m =
    \sum_{j \in m} \omega_j`, :math:`c_m = \sum_j \omega_j r_j / \Omega_m` and the
    renormalized :math:`\bar n_m = \sum_j \omega_j n_j / \Omega_m` (``eps`` its floor,
    the forest's). The weights' gradient included, the derivative is complete. Backward
    runs in float64, as the forest's means are built: each node's coefficients are summed
    down its tree, root to leaf (the transpose of :func:`node_means`' sums up the tree),
    with no atomic add and no scan, so its bits repeat on CUDA."""

    @staticmethod
    def forward(ctx, r, n, omega, forest: BoundaryForest, eps: float):
        ctx.forest, ctx.eps = forest, eps
        ctx.save_for_backward(r, n, omega)
        return forest.center.clone(), forest.normal.clone(), forest.measure.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, g_center, g_normal, g_measure):
        f, (r, n, omega) = ctx.forest, ctx.saved_tensors
        inv_w = _inverse_measure(f)
        u, length = f.normal.double(), f.normal_length.double()
        scale = length.clamp_min(ctx.eps)[:, None]
        g_n = g_normal.double()
        g_n = torch.where(length[:, None] > ctx.eps, g_n - u * (u * g_n).sum(-1, keepdim=True), g_n) / scale
        a, b = g_center.double() * inv_w, g_n * inv_w
        s = g_measure.double() - (a * f.center.double()).sum(-1) - (b * u * scale).sum(-1)
        per_cell = _sum_down_tree(torch.cat([a, b, s[:, None]], dim=1), f)
        d = r.shape[-1]
        a, b, s = per_cell[:, :d], per_cell[:, d : 2 * d], per_cell[:, 2 * d]
        w_j = omega.double()[:, None]
        g_w = (r.double() * a).sum(-1) + (n.double() * b).sum(-1) + s
        return (w_j * a).to(r.dtype), (w_j * b).to(n.dtype), g_w.to(omega.dtype), None, None


def carried_sources(r: torch.Tensor, n_hat: torch.Tensor, vecs: torch.Tensor | None, walk) -> torch.Tensor:
    r"""The fixed vector values that the last block's read carries of every source of
    ``walk`` (:class:`TreeReadWalk`), ``(sources, (2 + P') d)``:
    a cell's position ``r`` ``(B, N, d)``, its normal ``n_hat`` and its vector channels
    ``vecs`` ``(B, N, P', d)`` (or ``None``); a node's are the measure-weighted means
    of its cells' (:func:`read_node_means`; the mean normal as summed, not
    renormalized), through the fused read's kernels where the keys' and values' are
    (:meth:`_TreeKernelRead.sources`): they sum a leaf's cells in a fixed order, so
    the means repeat bitwise on CUDA, which the reference's atomic ``index_add`` does
    not. Case by case in the order of :meth:`_TreeKernelRead.sources`. Outside
    autocast, in the positions' precision."""
    with torch.autocast(r.device.type, enabled=False):
        x = [r[:, :, None], n_hat[:, :, None].to(r.dtype)] + ([] if vecs is None else [vecs.to(r.dtype)])
        x = torch.cat(x, dim=2).flatten(2)
        n = walk.n_cells
        parts = []
        for i, forest in enumerate(walk.forests):
            parts += [x[i], read_node_means(x[i], forest, walk.omega[i * n : (i + 1) * n], walk.kernel)]
        return torch.cat(parts)


def tree_pair_invariants(
    qi: torch.Tensor,
    si: torch.Tensor,
    *,
    query_r: torch.Tensor,
    query_n: torch.Tensor,
    query_wall: torch.Tensor,
    src_r: torch.Tensor,
    src_n: torch.Tensor,
    src_vecs: torch.Tensor | None,
    g_unit: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    r"""The kernel inputs of the listed (point, source) pairs of one case, ``(P, G)``,
    the sources either cells or virtual cells.

    ``query_r``, ``query_n`` ``(Q, d)``, ``query_wall`` ``(Q,)`` the point's built-in
    wall distance :math:`|d_q|` (frame units); ``src_r``, ``src_n`` ``(S, d)``, ``src_vecs`` ``(S, P_b, d)`` or ``None``;
    ``g_unit`` ``(K, d)``. With :math:`\rho = (x_q - y_j) / L`, :math:`r = |\rho|` and
    :math:`\hat\rho = \rho / r` the invariants are :math:`[r, \log r, \log(r / |d_q|),
    \hat\rho\cdot n_j, \hat\rho\cdot n_q, n_q\cdot n_j, \hat\rho\cdot g_k, n_j\cdot g_k,
    \hat\rho\cdot u, n_q\cdot u]` (``u`` the source's rank-1 inputs): lengths in units of :math:`L` or of the point's
    own wall distance, and cosines, so no length scale is chosen. The only constant is
    ``eps``, a floor on the lengths inside the logarithms and the normalization (a
    numerical guard: :math:`r \ge |d_q| > 0` for every point off the boundary and every
    cell centroid source, since :math:`|d_q|` is the distance to the boundary surface,
    on which the cell centroids lie). The rank-1 inputs enter as :func:`tree_read_walk`
    gives them: the cells' detached, and the nodes' means with their weights' gradient
    alone. So a vector map's gradient does not depend on whether the geometry requires
    one (the maps learn through the read's values); the fused basis takes none."""
    with torch.autocast(query_r.device.type, enabled=False):
        rel = query_r[qi] - src_r[si]
        dist = rel.norm(dim=-1)
        dist_g = dist.clamp_min(eps)
        rho = rel / dist_g[:, None]
        n_q, n_j = query_n[qi], src_n[si]
        log_r = torch.log(dist_g)
        feats = [
            dist,
            log_r,
            log_r - torch.log(query_wall[qi].clamp_min(eps)),
            (rho * n_j).sum(-1),
            (rho * n_q).sum(-1),
            (n_q * n_j).sum(-1),
        ]
        cols = [torch.stack(feats, -1), rho @ g_unit.t(), n_j @ g_unit.t()]
        if src_vecs is not None and src_vecs.shape[1]:
            u = src_vecs[si]
            cols += [(rho[:, None] * u).sum(-1), (n_q[:, None] * u).sum(-1)]
        return torch.cat(cols, -1)


def kernel_geo_width(n_global_vectors: int, n_boundary_vecs: int) -> int:
    r"""Width of :func:`tree_pair_invariants`: r, log r, log(r / |d_q|), rho.n_j, rho.n_q,
    n_q.n_j, then rho.g_k and n_j.g_k (2K), rho.u and n_q.u per boundary vector (2P_b)."""
    return 6 + 2 * int(n_global_vectors) + 2 * int(n_boundary_vecs)


class _KernelBasis(nn.Module):
    r"""The kernel basis ``phi(iota)`` ``(P, KERNEL_READ_BASIS)``: one MLP of the pair
    invariants, evaluated once per forward pass and shared by every block's read (the
    per-pair work of a block is then a small linear map, not an MLP)."""

    def __init__(self, n_geo: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_geo, KERNEL_READ_HIDDEN),
            nn.GELU(),
            nn.Linear(KERNEL_READ_HIDDEN, KERNEL_READ_HIDDEN),
            nn.GELU(),
            ### No bias: the basis enters only the reads' logits, through each block's
            ### linear kernel, where a constant basis offset is a per-head constant over
            ### a point's pairs, which cancels in the softmax.
            nn.Linear(KERNEL_READ_HIDDEN, KERNEL_READ_BASIS, bias=False),
        )

    def forward(self, inv: torch.Tensor) -> torch.Tensor:
        return self.net(inv)


def geometry_requires_grad(geometry: dict) -> bool:
    r"""Whether a gradient is to reach the pair invariants of one case's ``geometry``:
    under gradient, when its points, directions, wall distances, sources or global
    directions require one (its rank-1 inputs require one only when its sources'
    positions do: :func:`tree_read_walk`)."""
    keys = ("query_r", "query_n", "query_wall", "src_r", "src_n", "g_unit")
    return torch.is_grad_enabled() and any(geometry[k] is not None and geometry[k].requires_grad for k in keys)


def _basis_of_pairs(
    basis: _KernelBasis, qi, si, q_off: int, s_off: int, geometry: dict, geo_grad: bool = False
) -> torch.Tensor:
    r"""The kernel basis of the pairs ``qi``, ``si`` (the case's numbering after ``q_off``,
    ``s_off``), the invariants under gradient only with ``geo_grad``."""
    with torch.enable_grad() if geo_grad else torch.no_grad():
        inv = tree_pair_invariants(qi.long() - q_off, si.long() - s_off, **geometry)
    return basis(inv)


def _chunked_basis_from_plan(
    basis: _KernelBasis,
    plan: PairPlan,
    a: int,
    b: int,
    q_off: int,
    s_off: int,
    geometry: dict,
    weights: tuple | None = None,
) -> torch.Tensor:
    r"""The kernel basis ``(P, KERNEL_READ_BASIS)`` of one case's pairs, the plan's rows
    ``a:b``, in chunks of ``TREE_READ_PAIR_CHUNK`` pairs. The pair invariants are
    geometry of the inputs: a gradient reaches them only when the geometry requires one
    (:func:`geometry_requires_grad`). Under gradient each chunk's
    invariants and basis MLP are checkpointed: backward rebuilds them from the plan's
    indices (``q_off`` and ``s_off`` the case's first point and source), so the basis is
    all that is kept per pair. With ``weights`` (:func:`~._fused_basis.mlp_weights`) each
    chunk is one fused kernel of the invariants and the MLP (:mod:`._fused_basis`), whose
    geometry takes no gradient; the chunks fall back to the reference together
    (:mod:`._fallback`)."""
    if weights is not None:
        return _fallback.run(
            "fused kernel basis",
            lambda: _chunked_basis(basis, plan, a, b, q_off, s_off, geometry, weights),
            lambda: _chunked_basis(basis, plan, a, b, q_off, s_off, geometry, None),
        )
    return _chunked_basis(basis, plan, a, b, q_off, s_off, geometry, None)


def _chunked_basis(basis, plan, a, b, q_off, s_off, geometry, weights):
    r""":func:`_chunked_basis_from_plan` by the fused kernel (``weights``) or the reference (``None``)."""
    geo_grad = geometry_requires_grad(geometry)
    grad = geo_grad or torch.is_grad_enabled() and any(p.requires_grad for p in basis.parameters())
    ### Without gradient the fused kernel takes every pair in one launch (a pair's basis is its own tile row's,
    ### whatever the chunk): no chunks to concatenate. Under gradient the chunks stay: each one's weight
    ### gradients are summed on their own and rounded.
    chunk = max(b - a, 1) if weights is not None and not grad else TREE_READ_PAIR_CHUNK
    parts = []
    for c in range(a, b, chunk):
        e = min(c + chunk, b)
        if weights is not None:
            parts.append(fused_basis.fused_kernel_basis(weights, plan.qi[c:e], plan.bj[c:e], q_off, s_off, geometry))
            continue
        args = (basis, plan.qi[c:e], plan.bj[c:e], q_off, s_off, geometry, geo_grad)
        ### Kept in the MLP's own dtype (bfloat16 under autocast): the fused read consumes it in every block and its gradient
        ### accumulates over the blocks in that dtype; a large case has hundreds of millions of rows.
        parts.append(checkpoint(_basis_of_pairs, *args, use_reentrant=False) if grad else _basis_of_pairs(*args))
    if not parts:
        return geometry["query_r"].new_zeros(0, KERNEL_READ_BASIS)
    return _joined(parts)


@dataclass
class TreeReadWalk:
    r"""Every case's forest and point lists (:func:`tree_read_walk`), before the kernel
    basis: per case the pairs ``(qi, si, n_node)`` sorted by point, the inputs of their
    invariants (:func:`tree_pair_invariants`) and the sources' log measures.
    :func:`walk_range_pairs` assembles the pairs from it; ``kernel`` is the read's
    implementation (:func:`tree_read_walk`). A walk made with ``walk_points=False`` has
    no lists (``None`` per case). It keeps what :func:`walk_points_range` needs to walk
    a range of points: per case the points in the trees' coordinates. With ``conditions`` given to :func:`tree_read_walk`,
    ``node_condition`` holds per case each node's condition (its tree's, shared by every
    cell of the node), for the per-condition shift of the nodes' log measures in
    :func:`walk_range_pairs`."""

    forests: list[BoundaryForest]
    lists: list[tuple[torch.Tensor, torch.Tensor, int] | None]
    geometry: list[dict]
    src_logm: list[torch.Tensor]
    omega: torch.Tensor  # (B * N,) the cells' measure fractions
    n_cells: int
    n_queries: int
    kernel: str
    points_f: list[torch.Tensor] | None = None
    node_condition: list[torch.Tensor] | None = None  # per case (M,), each node's condition


def tree_read_walk(
    *,
    query_r: torch.Tensor,
    query_n: torch.Tensor | None = None,
    query_wall: torch.Tensor | None = None,
    boundary_r: torch.Tensor,
    boundary_n: torch.Tensor,
    boundary_vecs: torch.Tensor | None,
    log_frac: torch.Tensor,
    g_unit: torch.Tensor,
    theta: float,
    eps: float,
    leaf_size: int = TREE_READ_LEAF_SIZE,
    kernel: str = "reference",
    walk_points: bool = True,
    conditions: torch.Tensor | None = None,
    structures: list[dict] | None = None,
) -> TreeReadWalk:
    r"""Walk the tree read's forests for a batch of cases.

    ``query_r``, ``query_n`` ``(B, Q, d)`` (frame units; the point's built-in
    direction), ``query_wall`` ``(B, Q)`` the point's built-in wall distance (both
    ``None`` for a walk made without its lists: :func:`walk_points_range` takes a
    range's); ``boundary_r``, ``boundary_n`` ``(B, N, d)``, ``boundary_vecs``
    ``(B, N, P_b, d)`` or ``None``; ``log_frac`` ``(B, N)`` the cells' log measure
    fractions; ``g_unit`` ``(B, K, d)``; ``leaf_size`` the forest's cells per leaf.

    Per case, the forest over the cells (:class:`BoundaryForest`, with the measure
    fractions as the measure) holds the nodes' virtual cells, and each point walks it
    at ``theta`` (:meth:`BoundaryForest.frame_pairs`). The forest and the walk run
    without gradient (a numerical device). At ``theta > 0``, when the cells' positions,
    normals or measures require a gradient, the nodes' virtual cells take their cells'
    (:class:`_ClusterGeometry`, the same values). When the measures require one, the
    nodes' means of the rank-1 inputs take the weights' gradient
    (:class:`_NodeMeanWeights`, the same values) but none in the inputs: those come
    from learned maps, and a gradient in them would change training (the cells' own
    enter the sources detached). The pair invariants take a gradient when the
    geometry requires one (:func:`geometry_requires_grad`), and the basis
    (:func:`walk_range_pairs`) carries gradients to the kernel MLP's weights.

    ``kernel`` names the read's implementation, recorded for
    :func:`walk_range_pairs`: that builds the basis after the plan, from its indices,
    and rebuilds the invariants in backward (:func:`_chunked_basis_from_plan`). With
    ``"fused"`` the blocks read through :mod:`._fused_read`, and each chunk's basis is one
    fused kernel unless :func:`~._fused_basis.unsupported_reason` gives a reason against
    it. With ``walk_points=False`` no point is walked here: :func:`walk_points_range`
    walks any range of them later. ``conditions`` ``(B, N)`` (or ``None``: one) is each
    cell's declared condition. The forest then builds one tree per condition (the
    ``groups`` of :meth:`BoundaryForest.build`), so each node holds cells of one
    condition, and the walk keeps each node's. ``structures`` are the forests'
    structures already made (:func:`tree_read_structures` of the same arguments;
    ``None``: made here).
    """
    b, nq, d = query_r.shape
    n = boundary_r.shape[1]
    tiny = torch.finfo(torch.float32).tiny
    has_vecs = boundary_vecs is not None and bool(boundary_vecs.shape[2])
    forests, lists, geometries, src_logms, points_fs, node_conditions = [], [], [], [], [], []
    for i in range(b):
        with torch.no_grad():
            omega = torch.exp(log_frac[i])
            forest = BoundaryForest.build(
                boundary_r[i],
                omega,
                boundary_n[i],
                boundary_vecs[i] if has_vecs else None,
                theta=theta,
                leaf_size=leaf_size,
                eps=eps,
                groups=None if conditions is None else conditions[i],
                structure=None if structures is None else structures[i],
            )
            points_f = forest.frame_points(query_r[i])
            points_fs.append(points_f)
            lists.append(forest.frame_pairs(points_f) if walk_points else None)
            node_measure = forest.measure.to(log_frac.dtype)
            if conditions is not None:
                node_conditions.append(conditions[i][forest.cells[forest.range_start]])
        center, normal, node_vecs = forest.center, forest.normal, forest.vecs
        live = boundary_r.requires_grad or boundary_n.requires_grad or log_frac.requires_grad
        if theta > 0 and torch.is_grad_enabled() and live:
            omega = torch.exp(log_frac[i])
            center, normal, node_measure = _ClusterGeometry.apply(boundary_r[i], boundary_n[i], omega, forest, eps)
            node_measure = node_measure.to(log_frac.dtype)
            if has_vecs and omega.requires_grad:
                ### The weights' gradient alone, the rank-1 inputs held fixed.
                node_vecs = _NodeMeanWeights.apply(
                    node_vecs.flatten(1), boundary_vecs[i].flatten(1).detach(), omega, forest
                ).view_as(forest.vecs)
        src_r = torch.cat([boundary_r[i], center.to(boundary_r.dtype)])
        src_n = torch.cat([boundary_n[i], normal.to(boundary_n.dtype)])
        src_vecs = (
            torch.cat([boundary_vecs[i].detach(), node_vecs.to(boundary_vecs.dtype)])
            if has_vecs
            else None
        )
        src_logm = torch.cat([log_frac[i], torch.log(node_measure.clamp_min(tiny))])
        geometry = {
            "query_r": query_r[i],
            "query_n": None if query_n is None else query_n[i],
            "query_wall": None if query_wall is None else query_wall[i],
            "src_r": src_r,
            "src_n": src_n,
            "src_vecs": src_vecs,
            "g_unit": g_unit[i],
            "eps": eps,
        }
        forests.append(forest)
        geometries.append(geometry)
        src_logms.append(src_logm)
    return TreeReadWalk(
        forests=forests,
        lists=lists,
        geometry=geometries,
        src_logm=src_logms,
        omega=torch.exp(log_frac).reshape(-1),
        n_cells=n,
        n_queries=nq,
        kernel=kernel,
        points_f=None if walk_points else points_fs,
        node_condition=node_conditions if conditions is not None else None,
    )


def tree_read_structures(
    *,
    boundary_r: torch.Tensor,
    boundary_n: torch.Tensor,
    log_frac: torch.Tensor,
    theta: float,
    leaf_size: int = TREE_READ_LEAF_SIZE,
    conditions: torch.Tensor | None = None,
) -> list[dict]:
    r"""Per case, the structure of :func:`tree_read_walk`'s forest
    (:meth:`BoundaryForest.structure`), from :func:`tree_read_walk`'s arguments of
    these names: the part of the walk's setup that reads neither the points nor the
    cells' rank-1 inputs. :func:`tree_read_walk` takes the list as ``structures``."""
    with torch.no_grad():
        return [
            BoundaryForest.structure(
                boundary_r[i],
                torch.exp(log_frac[i]),
                boundary_n[i],
                theta=theta,
                leaf_size=leaf_size,
                groups=None if conditions is None else conditions[i],
            )
            for i in range(boundary_r.shape[0])
        ]


def walk_range_lists(walk: TreeReadWalk, start: int, stop: int) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    r"""Per case, the pair lists ``(qi, si, n_node)`` of the points ``start`` to ``stop``,
    numbered from ``start``, of a walk made without its lists
    (``tree_read_walk(walk_points=False)``): each forest walked for those points
    alone. They read the forests' structures and the points alone, so every walk made
    from the same structures and points has the same lists."""
    with torch.no_grad():
        return [f.frame_pairs(p[..., start:stop, :]) for f, p in zip(walk.forests, walk.points_f)]


def walk_points_range(
    walk: TreeReadWalk,
    start: int,
    stop: int,
    query_n: torch.Tensor | None = None,
    query_wall: torch.Tensor | None = None,
    query_r: torch.Tensor | None = None,
    lists: list[tuple[torch.Tensor, torch.Tensor, int]] | None = None,
) -> TreeReadWalk:
    r"""The walk of the points ``start`` to ``stop``, numbered from ``start``, of a walk
    made without its lists (``tree_read_walk(walk_points=False)``), with those points'
    geometry. Each forest is walked for those points alone, from the same coordinates
    in its frame. Each point's list is thus the one the walk of every point gives it,
    in the same order, and :func:`walk_range_pairs` of the result gives the pairs of
    that range. The points' built-in direction, wall distance and positions are the
    walk's rows, or ``query_n`` ``(B, stop - start, d)``, ``query_wall``
    ``(B, stop - start)`` and ``query_r`` ``(B, stop - start, d)`` when given (for a
    walk made without them, or positions in the caller's graph). ``lists`` are the
    range's lists already walked (:func:`walk_range_lists`; ``None``: walked here)."""
    if lists is None:
        lists = walk_range_lists(walk, start, stop)
    given = {"query_r": query_r, "query_n": query_n, "query_wall": query_wall}
    geometry = [
        {**g, **{k: g[k][start:stop] if v is None else v[i] for k, v in given.items()}}
        for i, g in enumerate(walk.geometry)
    ]
    return dataclasses.replace(walk, lists=lists, geometry=geometry, n_queries=stop - start, points_f=None)


def walk_pair_counts(walk: TreeReadWalk) -> torch.Tensor:
    r"""The number of pairs of each point of ``walk`` ``(Q,)``, summed over the cases;
    for a walk made without its lists, counted by each forest's walk without making
    them."""
    if walk.points_f is None:
        return sum(torch.bincount(qi, minlength=walk.n_queries) for qi, _, _ in walk.lists)
    with torch.no_grad():
        return sum(f.frame_pairs(p, count_only=True) for f, p in zip(walk.forests, walk.points_f))


def _joined(parts: list[torch.Tensor]) -> torch.Tensor:
    r"""``torch.cat(parts)``, without the copy for one part (one case)."""
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def walk_range_pairs(
    basis: _KernelBasis,
    walk: TreeReadWalk,
    log_shift: torch.Tensor | None = None,
    condition_shift: torch.Tensor | None = None,
) -> TreeReadPairs:
    r"""The pairs of every point of each case of ``walk``, with the kernel basis of
    every pair in chunks (a range of points: :func:`walk_points_range`).
    ``log_shift`` ``(B, N)`` and ``condition_shift`` ``(B, C)`` (both or neither; the
    walk made with ``conditions``) are the per-condition quadrature's shifts
    :math:`s_k = -\log A_k + \beta_k`, per cell and per condition, and may carry a
    gradient. A cell's log measure takes its own shift. A node's cells share one
    condition (:func:`tree_read_walk`), and the node takes that condition's shift as
    the sum of a one-hot mask of its condition times the shifts: exactly :math:`s_k`,
    with a product and a sum as its backward, no scatter. The forest's measures never
    take the shifts."""
    n, nq = walk.n_cells, walk.n_queries
    qis, sis, bases = [], [], []
    deferred = []
    src_off = 0
    pair_off = 0
    n_pairs_node = 0
    src_logms = walk.src_logm
    if log_shift is not None:
        src_logms = []
        for i, (cond, logm) in enumerate(zip(walk.node_condition, walk.src_logm)):
            shift = condition_shift[i]
            one_hot = cond[:, None] == torch.arange(shift.shape[0], device=cond.device)
            node_shift = (one_hot.to(shift.dtype) * shift).sum(-1)
            src_logms.append(logm + torch.cat([log_shift[i], node_shift]).to(logm.dtype))
    for i, forest in enumerate(walk.forests):
        qi, si, n_node = walk.lists[i]
        deferred.append((pair_off, pair_off + int(qi.shape[0]), i * nq, src_off, walk.geometry[i]))
        pair_off += int(qi.shape[0])
        ### The first case's lists are the plan's as they are (no shifted copy).
        qis.append(qi + i * nq if i else qi)
        sis.append(si + src_off if i else si)
        src_off += n + forest.n_nodes
        n_pairs_node += n_node
    ### 32-bit pair indices where they fit (the fused read widens them on load): half the plan's memory.
    n_points = len(walk.forests) * nq
    plan_all = PairPlan.build(
        _joined(qis), _joined(sis), n_points, src_off, narrow=max(pair_off, n_points, src_off) < 2**31
    )
    if torch.is_grad_enabled():
        ### Build the by-source half here, not inside the first backward read (the step's memory peak).
        ### Without gradient no read needs it, and it is never built.
        _ = plan_all.by_source  # build the cached by-source half now
    ### The fused read's basis: one cast of the MLP's weights for every case and chunk, as autocast's weight cache
    ### gives the reference.
    weights = None
    if walk.kernel == "fused":
        reasons = (
            fused_basis.unsupported_reason(basis, item[-1])
            or ("the geometry requires a gradient" if geometry_requires_grad(item[-1]) else None)
            for item in deferred
        )
        reason = next(filter(None, reasons), None)
        weights = fused_basis.mlp_weights(basis) if deferred and reason is None else None
        if reason is not None:
            _log_fallback(f"ISLA fused tree read: the reference kernel basis is used ({reason})", walk.omega.is_cuda)
    for a, e, q_off, s_off, geometry in deferred:
        bases.append(_chunked_basis_from_plan(basis, plan_all, a, e, q_off, s_off, geometry, weights))
    basis_all = _joined(bases)
    return TreeReadPairs(
        plan=plan_all,
        basis=basis_all,
        src_log_m=_joined(src_logms),
        omega=walk.omega,
        forests=walk.forests,
        n_cells=n,
        n_queries=nq,
        n_pairs_node=n_pairs_node,
        kernel=walk.kernel,
        basis_sink=fused_read.basis_sink(basis_all) if walk.kernel == "fused" else None,
    )


class _TreeKernelRead(nn.Module):
    r"""One block's read for the passive prediction points, through the forest.

    A softmax over each point's cells and nodes (:class:`TreeReadPairs`) with the
    logits ``K_h(iota_qj) + <q_h, k_jh> / sqrt(c) + log omega_j`` of the module
    docstring's quadrature, where ``K_h`` is a linear combination of the shared kernel
    basis. Logits linear in ``log r`` or ``log(r / |d_q|)`` are power laws, so the
    read can learn any locality; there is no radius, falloff or neighbour count. The
    cells' keys and values are linear maps of their states; a node's are the
    measure-weighted means of its cells' at this depth. The read runs through
    :func:`~physicsnemo.experimental.models.isla._fused_read.fused_kernel_read`, which
    keeps nothing per pair between forward and backward, or the reference
    :func:`~physicsnemo.experimental.models.isla._segment_softmax.kernel_read` (in
    chunks of ``TREE_READ_PAIR_CHUNK`` pairs).

    ``forward(h_b, h_q, pairs)``, with the boundary and point states flattened over
    the batch, returns the points' residual update. The output projection starts at
    zero, so the read starts as no update. ``compiled`` (``compile_blocks``) runs the
    LayerNorms with the key, value and query maps through :func:`torch.compile`.
    """

    def __init__(self, hidden: int) -> None:
        super().__init__()
        h, w = KERNEL_READ_HEADS, KERNEL_READ_WIDTH
        self.norm_b = nn.LayerNorm(hidden)
        self.norm_q = nn.LayerNorm(hidden)
        self.value = nn.Linear(hidden, w)
        self.key = nn.Linear(hidden, h * KERNEL_READ_KEY, bias=False)
        self.query = nn.Linear(hidden, h * KERNEL_READ_KEY, bias=False)
        ### No bias: a per-head constant cancels in the softmax.
        self.kernel = nn.Linear(KERNEL_READ_BASIS, h, bias=False)
        self.out = nn.Linear(w, hidden, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, h_b, h_q, pairs: TreeReadPairs, compiled: bool = False):
        return self.read(self.sources(h_b, pairs, compiled), h_q, pairs, compiled)

    def sources(self, h_b, pairs: TreeReadPairs | TreeReadWalk, compiled: bool = False):
        r"""The virtual sources' keys and values at this depth, ``(sources, H KC + W)``,
        from the boundary states ``h_b``."""
        if compiled:
            nb = self.norm_b
            kv = _compiled(_source_states, "compiled read projections")(
                h_b, nb.weight, nb.bias, nb.eps, self.key.weight, self.value.weight, self.value.bias
            )
        else:
            hb = self.norm_b(h_b)
            v_c, k_c = self.value(hb), self.key(hb)
        ### The virtual sources, case by case: the cells, then the forest's node means
        ### of the keys and values together (one scatter and one sweep per case).
        n = pairs.n_cells
        kv_parts = []
        for i, forest in enumerate(pairs.forests):
            sl = slice(i * n, (i + 1) * n)
            kv_c = kv[sl] if compiled else torch.cat([k_c[sl], v_c[sl]], dim=-1)
            kv_parts += [kv_c, read_node_means(kv_c, forest, pairs.omega[sl], pairs.kernel)]
        return torch.cat(kv_parts)

    def read(self, kv_src, h_q, pairs: TreeReadPairs, compiled: bool = False, carried=None):
        r"""The points' residual update from the sources' keys and values (:meth:`sources`).
        With ``carried`` ``(sources, m)`` (:func:`carried_sources`), also every head's
        mean of those fixed values under its own softmax weights, ``(points, H, m)``
        in float32 (float64 if the inputs are): ``(update, means)``."""
        nh, c, kc = KERNEL_READ_HEADS, KERNEL_READ_WIDTH // KERNEL_READ_HEADS, KERNEL_READ_KEY
        if compiled:
            nq = self.norm_q
            q = _compiled(_query_states, "compiled read projections")(h_q, nq.weight, nq.bias, nq.eps, self.query.weight)
            q = q.view(-1, nh, kc)
        else:
            q = self.query(self.norm_q(h_q)).view(-1, nh, kc)
        k_src = kv_src[:, : nh * kc].reshape(-1, nh, kc)
        v_src = kv_src[:, nh * kc :].reshape(-1, nh, c)
        ### The carried values ride with the learned ones, the same for every head, so every
        ### path weighs them with the learned values' softmax weights. The fused read takes
        ### them apart from the learned values (fused_kernel_read's carried).
        def fused():
            ### The same read with the kernel term computed inside it (_fused_read.py), its
            ### output rounded where the reference's is: to h_q's dtype if that is narrow,
            ### else at the output projection's input under autocast.
            low = (torch.bfloat16, torch.float16)
            dev = h_q.device.type
            if h_q.dtype in low:
                out_dtype = h_q.dtype
            elif torch.is_autocast_enabled(dev) and torch.get_autocast_dtype(dev) in low:
                out_dtype = torch.get_autocast_dtype(dev)
            else:
                out_dtype = torch.float32
            read = fused_read.fused_kernel_read(
                pairs.basis,
                self.kernel.weight.to(pairs.basis.dtype),
                pairs.src_log_m,
                q,
                k_src,
                v_src,
                pairs.plan,
                scale=1.0 / math.sqrt(kc),
                sink=pairs.basis_sink,
                out_dtype=out_dtype,
                carried=carried,
            )
            return (read, None) if carried is None else read

        def reference():
            v = v_src
            if carried is not None:
                ### As further value channels after each head's learned ones.
                v = torch.cat([v_src, carried[:, None].expand(-1, nh, -1)], dim=-1)
            read = kernel_read(
                pairs.basis, self.kernel.weight.to(pairs.basis.dtype), pairs.src_log_m, q, k_src, v, pairs.plan,
                1.0 / math.sqrt(kc), TREE_READ_PAIR_CHUNK,
            )  # fmt: skip
            if carried is None:
                return read, None
            return read[..., :c], read[..., c : c + carried.shape[1]]

        reason = fused_read.unsupported_reason(pairs.basis, q, k_src, v_src, carried) if pairs.kernel == "fused" else None
        if pairs.kernel == "fused" and reason is None:
            read, means = _fallback.run("fused tree read", fused, reference)
        else:
            if reason is not None:
                _log_fallback(f"ISLA: the fused tree read does not take this call ({reason}); running the reference read.", q.is_cuda)
            read, means = reference()
        read = read.reshape(-1, nh * c)
        dev = h_q.device.type
        ### Under autocast to the read's own dtype the projection takes the read as it is: the
        ### round trip through h_q's dtype would be exact, and costs two passes over the read.
        if not (torch.is_autocast_enabled(dev) and torch.get_autocast_dtype(dev) == read.dtype):
            read = read.to(h_q.dtype)
        delta = self.out(read)
        return delta if carried is None else (delta, means)


def _source_states(h_b, ln_w, ln_b, ln_eps: float, w_key, w_value, b_value):
    r"""The cells' keys and values ``[k | v]`` from their states (:class:`_TreeKernelRead`)."""
    hb = F.layer_norm(h_b, (h_b.shape[-1],), ln_w, ln_b, ln_eps)
    return torch.cat([F.linear(hb, w_key), F.linear(hb, w_value, b_value)], dim=-1)


def _query_states(h_q, ln_w, ln_b, ln_eps: float, w_query):
    r"""The points' queries from their states (:class:`_TreeKernelRead`)."""
    return F.linear(F.layer_norm(h_q, (h_q.shape[-1],), ln_w, ln_b, ln_eps), w_query)
