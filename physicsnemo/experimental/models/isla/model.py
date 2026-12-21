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

r"""ISLA: Invariant Slice Attention.

An E(d)-equivariant soft-slice transformer for surrogates of steady boundary-value
PDEs, on PhysicsNeMo's mesh-native model API (:class:`~physicsnemo.mesh.mesh.Mesh` in
and out). It takes one case at a time:

- the boundary, a mapping of ``Mesh[d-1, d]`` objects keyed by boundary-condition
  name. Its cells are the tokens, with their centroids, normals and effective
  measures: every cell for a surface task, and for an interior task a sample of the
  full-resolution cells, drawn inside the model;
- the problem's data, as *named fields of declared tensor rank*: global inputs in a
  TensorDict (a direction, a diffusivity, a dimensionless group), and per-cell
  boundary inputs in the meshes' ``cell_data``, declared per condition (an inlet's
  prescribed velocity, a loaded face's traction; a no-slip wall declares none);
- an interior task's prediction points, read by their positions alone (the model
  computes their geometry).

It returns a point-cloud ``Mesh`` whose ``point_data`` holds fields of declared
rank, scalars to rank-4 tensors, each covariant by its rank. The attention operates
only on invariants of the per-point vector set :math:`\{r_i, n_i, \hat g_1, \dots,
\hat g_K, v_{i1}, \dots\}` (scaled position, unit normal, unit global directions, the
token's own vector inputs). Each block routes the tokens to slices by bounded cosine
logits against prototypes synthesized per sample. The frame is re-attached only at
the heads, so exact rotation, reflection and translation covariance is paid for once,
at the network's edges, instead of in every layer. Every constructor argument and
every ``forward`` input is keyword-only, so a call can be written as a mapping of
argument names to values; the class docstring of :class:`ISLA` documents them.

**Where the covariance is exact.** The network is exactly covariant by construction.
The interior task draws its boundary tokens along a Morton order taken in the
boundary's canonical frame (``canonical_frame``: the principal axes of the cells'
measure-weighted covariance, each signed by its third moment), and in three
dimensions orders the cell tree of its distance and winding-number search in that
frame. Its boundary read
takes no frame of the whole boundary: each node of its trees splits at its cells'
centroid across the principal axis of their positions and normals together, bounded
by its sphere and its own box (``_tree_intrinsic``), so the read's clusters are a
function of the tokens alone, up to the trees' ties: a tied top eigenvalue, or cells
exactly on a split plane, as on a symmetric boundary or a uniform grid patch (a box's
faces, say). Rounding decides a split at a tie, so there the trees, and with them the
outputs at ``tree_read_theta > 0``, can differ between poses and between CPU and CUDA.
Away from ties the full model is therefore exactly covariant, up to roundoff, when
the canonical frame is unique. The draw is not a continuous function of the
coordinates, though: a rotation applied in floating point moves them by roundoff,
which can change the drawn cells of a dense boundary close to a tie (two nearly
equal principal variances, or an axis that is nearly symmetric), and the outputs
then agree only approximately. The frame is not unique on a boundary with a symmetry
that reverses a principal axis (a mirror plane, a two-fold axis, a centre of
symmetry), or with equal spread along two principal axes; the tied axes then take
their direction or their sign from the lab axes. On such a boundary a surface task,
which samples no cells and has neither read nor tree, stays exact. An interior task
is exact only with ``n_boundary_tokens`` at least the cell count (the draw's order
depends on the frame), ``tree_read_theta=0`` (a mirror plane puts cells on the read's
split planes and ties its clusters) and a closed boundary (near a hole in an open
boundary the distance's sign depends on the pose); otherwise the outputs agree only
approximately. A reflection must also reverse each boundary cell's vertex order,
which sets the cell's normal.

**Rank specs.** Inputs and outputs are declared in the field-schema grammar that
every mesh model shares (``physicsnemo.mesh.fields``). A schema maps a field name to
a :class:`~physicsnemo.mesh.fields.RankSpec`, or to a mapping ``{"rank": r,
"symmetric": bool, "parity": "even" | "odd"}`` (``r`` = 0 scalar, 1 vector, 2 rank-2
tensor, ...); a mapping of mappings is a nested group, and a dotted flat name
(``"surface.pressure"``) declares the same nesting. ``symmetric`` (rank :math:`\ge
2`) means fully symmetric under index permutation. ``parity="odd"`` (outputs only)
declares a pseudotensor, which flips sign under a reflection (a vorticity);
pseudoscalar outputs are refused. One name declares one field. The same grammar
serves ``output_schema``, each schema of ``boundary_schemas`` and ``global_schema``,
and the same dotted names address the fields in the meshes' ``cell_data`` and in
``global_data``.

**Inputs of any rank enter through invariants.** A rank-1 boundary input
:math:`v_i` contributes the seed scalars :math:`v_i \cdot \hat n_i`, :math:`v_i
\cdot \hat g_k`, :math:`|v_i|` and its dot products with the token's other vector
inputs, and in every slice layer :math:`v_i \cdot \hat\rho_{is}` with the
token-to-anchor direction. A rank-2 input :math:`T_i` contributes :math:`a^{\mathsf
T} T_i b` over :math:`a, b \in \{\hat n_i, \hat g_k\}`, :math:`\operatorname{tr}
T_i` and :math:`\|T_i\|_F`, and in the layers :math:`\hat\rho^{\mathsf T} T_i
\hat\rho`, :math:`\hat\rho \cdot T_i \hat n_i` and :math:`\hat\rho \cdot T_i \hat
g_k`. The input side has only true vectors and no cross products, so every input
invariant is invariant under improper rotations too, and pseudotensor inputs are
refused. Rank-0 inputs are the scalars themselves; inputs of rank above 2 are
refused, since the contraction set grows combinatorially.

**Boundary conditions by name.** ``boundary_schemas`` declares the conditions by
name, each with its own per-cell fields (an empty schema for a condition without
any). A condition's identity is structural: its tokens enter through its own input
layer and reach the shared slice layers through its own linear maps onto shared
vector and tensor channels; every condition's tokens route into the same slices,
which is how the conditions interact. ``forward`` takes any non-empty subset of the
declared names, in any order. With more than one declared condition the quadrature
is per condition: a token's log weight is :math:`\log a_i - \log A_k + \beta_k`, with
:math:`A_k` the full-resolution measure of its condition :math:`k` and
:math:`\beta_k` a learned log share (``condition_log_shares.beta``, zero at
construction), so each condition weighs :math:`e^{\beta_k}` in every
measure-weighted read, whatever its size.

**Outputs.** One linear head on the normalized final token state emits invariant
coefficients. A rank-:math:`r` output contracts them with tensor products of
:math:`r` vectors of the token's basis: for even parity the true vectors (the global
directions, the normal, the radial direction from the token's soft anchor and the
:math:`e_\theta` complements, :math:`2K + 3` in every dimension); for odd parity
products with one pseudovector factor (the cross products of :math:`\hat g_k, \hat
n_i, \hat u_i` in three dimensions, their perpendiculars in two; refused in four or
more, where a pseudovector needs :math:`d - 1` vectors); and the isotropic tensors of
that rank and parity. A symmetric spec uses the symmetrized basis; ranks above 4 are
refused. The true vectors span at most :math:`K + 2` directions, so with no global
direction in three dimensions every even-parity vector output lies in the plane of
:math:`\hat n` and :math:`\hat u` (a known limit). The output gain, the interior
task's carried vectors and its anchor distance are in the class docstring's *Notes*.

**The frame.** ISLA has no frame origin: positions enter only as point-to-anchor
differences. The one length scale :math:`L` is the measure-weighted root-mean-square
pairwise distance of every cell of the given boundaries at full resolution, each
cell with its own second moment, computed before an interior task's token draw. It
is the same for every draw, unchanged by subdividing a cell, and converges under
refinement of any boundary with a finite second moment.

**Scales (opt-in).** A field of a condition's schema, of ``global_schema`` or of
``output_schema`` may declare ``units``: exponents of named scales, such as ``{"L":
-1, "E": 1}``, the built-in length :math:`L` and the scales the fields define
(``defines: <name>``). Rank-1 boundary fields (pooled) or one rank-1 global define
one scale, :math:`S = (\sum a |v|^2 / \sum a)^{1/2}` over the sources'
full-resolution cells (or a global source's magnitude), and boundary sources append
the direction :math:`\hat g = \sum a v / |\sum a v|` to the global directions; both
are computed per case in float64 before the draw, and a source whose mean vector
cancels to within rounding is refused in eager mode (``_scales``). A rank-0 global
that defines a scale gives its value. Every declared boundary field and rank-0 global
is divided by its units' :math:`\prod \text{scale}^{\text{exp}}` and its constant
``scale`` before it enters the invariants, and every output with units is the head's
dimensionless prediction times both, then standardized by ``output_stats``. So a
similarity of the problem leaves every internal state unchanged and scales each output
by its units. With none declared the model is the unscaled one.

**Global inputs.** Rank-1 global inputs are the :math:`K` global directions,
normalized to unit length (a magnitude belongs among the rank-0 globals). Rank-0
global inputs are appended to every token's seed. Rank-2 globals are refused:
broadcast the tensor to the boundary cells and declare it as a boundary input.

**Surface and interior tasks.** Both tasks read the whole boundary. A surface task
(``interior=False``) predicts at the centroids of the cells of the
``prediction_boundaries`` given to ``forward``. An interior task (``interior=True``)
predicts at the ``prediction_points``: a point-cloud ``Mesh``, whose ``points`` (and
declared prior fields) alone are read, or an ``(N, d)`` tensor. They enter as
passive tokens that read the slices, anchors and prototypes the boundary formed at
every depth and never write into them, and after every block each reads every
boundary cell (``_tree_read``): a learned kernel of the pair's relative geometry and
an attention over the cells' states, weighted by each cell's share of the boundary
measure and evaluated through a Barnes-Hut forest. The prediction at a point is then
a function of that point and the boundary alone, so a request split into chunks
gives the same result. The two tasks own different parameters, so the task is a
constructor argument.

**Interior geometry.** A prediction point's direction (its "normal" in every
invariant) and its distance to the wall are computed from the boundary surface at
full resolution, never taken as inputs (``_geometry._signed_geometry``): the exact
closest point on the cells gives the distance, and the generalized winding number of
the oriented cells its sign, positive on the side the normals point to (give the
whole boundary: an open surface is signed by a threshold that depends on its shape).
The token reads :math:`s = d / L` and :math:`\operatorname{asinh}(s / 10^{-6})`
(``soft_log_length``), and as its direction a blend over the surface's connected
pieces of each piece's interpolated normal (``_geometry._blend_pieces``,
:mod:`~physicsnemo.experimental.models.isla._facet_normals`), signed by the distance.
Both are functions of the surface and its orientation alone, the same for every draw,
and differentiable. Both are continuous through the surface inside a cell. The
direction is continuous on the convex side of edges and vertices and between
pieces. It steps across the wall at an edge or a vertex, and across the medial
surfaces of one piece (inside a pipe, say), by much less than the closest point's
direction does there. A connected piece is a set of cells joined by welded vertices
(bitwise equal positions). The search's memory and time grow with the prediction
points times the pieces: it keeps a table of every point and piece, and it resolves
each (point, piece) pair within its band. So weld the coincident vertices of a
surface given as a soup or as separate patches. The boundary read
also takes :math:`\log(r / |d|)`, floored at :math:`|d| = 10^{-12} L`, which is not
continuous at the wall: predict boundary values at a small offset into the domain,
the offset the model was trained at. The search is a Warp BVH in three dimensions
and an exact brute force in two; the interior task is implemented in two and three
dimensions.

**Boundary tokens of the interior task.** The ``n_boundary_tokens`` tokens per case
(default 200,000) are shared over the named boundaries by water filling, and each
cell is drawn with probability :math:`\pi_i` proportional to its measure (capped at
one) by systematic sampling along the Morton order of the cell centroids
(``_sampling.sample_boundary_cells``). The count is :math:`\min(\text{cells},
\text{n\_boundary\_tokens})`, so shapes stay static, and each kept cell's measure is
its Horvitz-Thompson weight :math:`a_i / \pi_i`, so every measure-weighted read is an
unbiased quadrature of the full surface, exact on a boundary kept whole. The weight
takes the gradient of :math:`a_i` with the kept cells and :math:`\pi_i` held fixed.
In training the draw's start is uniform from the global torch RNG; in evaluation it
is fixed, so inference is deterministic (with ``query_chunk_pairs="auto"``, up to the
rounding of the chunks that the device's free memory sets). A surface task samples none.

**Prior fields.** Either task may read a known approximation of its solution,
declared like the outputs in ``prior_schema`` (rank 0 or 1, with ``units``), at its
prediction points, where an output adds its prior (``prior_residual``), optionally
with a learned per-case gain (``prior_affine``), so that the network predicts the
difference. A prior's values on the boundary are boundary data, declared in
``boundary_schemas``. A model with priors starts as the model without them plus the
priors of the outputs not in ``prior_affine``, whose gains start at zero.

**Kernels.** The slice blocks' geometry region runs a fused Triton kernel on CUDA
where its constraints hold (float32 or float64 geometry, autocast off or bfloat16, at
most three dimensions, 1024 slices and four per-point vectors, no rank-2 inputs) and
an eager PyTorch region otherwise, the same arithmetic; the prediction points'
geometry search runs a fast implementation on CUDA with Triton and its reference
otherwise, bitwise the same; the interior task's tree read runs fused where it can
and its reference otherwise, the same up to summation order; the read's forest build
and walk run Warp, with torch references only where Warp cannot build them
(``_fallback``). Each choice is logged once, and on CUDA a reference warns with its
reason; :attr:`~physicsnemo.experimental.models.isla.ISLA.resolved_kernels` reports
the choices. Setting
:attr:`~physicsnemo.experimental.models.isla.ISLA.reference_kernels` to ``True`` runs
every reference; it is an execution choice, not stored in a checkpoint. Otherwise, in
prediction under CUDA autocast, the slice blocks' MLPs take their first product, bias
and GELU in one cuBLASLt kernel: the same function up to the rounding of the product
before the activation. On GPUs of
compute capability 10.0 and 10.3, ``CUBLAS_EMULATE_SINGLE_PRECISION=1``, with
``CUBLASLT_WORKSPACE_SIZE=32768``, both set before the process starts, makes cuBLAS
compute float32 products through bfloat16 tensor-core products, which can shorten a
float32 prediction; the results differ from IEEE float32's at rounding level
(measured with PyTorch 2.13). The model does not set either variable, and its tree
read follows them: set both only in a process that predicts or scores, never in
training, where they change the bits and save no time. The surface task's whole
model compiles into one graph with
:meth:`~physicsnemo.experimental.models.isla.ISLA.compile` (``fullgraph=True,
dynamic=True``), **not** ``torch.compile(model)``, whose default options make it
compute a different function under torch 2.13 where it runs the eager geometry
region; the interior task compiles its blocks with ``compile_blocks``.

**Data layout.** Inside ``forward`` the tokens stay TensorDicts in a block layout
over every declared condition, so all conditions' cells, and the draw's sample of
them, are one token set with static widths, completed to a multiple of
``_TOKEN_ALIGNMENT`` tokens by padding tokens of no measure. The field inputs enter
the invariants, and the head's coefficients leave as the output fields, through
cached, schema-ordered :class:`~tensordict.PackLayout` objects. The slice blocks take
plain tensors.
"""

import contextlib
import functools
import logging
import math
import numbers
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int
from tensordict import TensorDict

from physicsnemo.core.meta import ModelMetaData
from physicsnemo.core.module import Module
from physicsnemo.experimental.models.isla import _fallback, _fused_read
from physicsnemo.experimental.models.isla._blocks import (
    _block_compile_options,
    MLP_RATIO,
    ROUTING_TEMPERATURE,
    _cosine_logits,
    _QueryTokens,
    _RoutingLogits,
    _SliceBlock,
    _softmax_over_points,
)
from physicsnemo.experimental.models.isla._facet_normals import (
    connected_pieces,
    interpolated_normal_geometry,
    prepared_bytes,
    prepared_surface,
)
from physicsnemo.experimental.models.isla._geometry import piece_table_bytes, soft_log_length
from physicsnemo.experimental.models.isla._heads import (
    _assemble_output,
    _contract,
    _OutputLayout,
    _polar_complement,
    _pseudovectors,
)
from physicsnemo.experimental.models.isla._inputs import (
    _BoundaryCondition,
    _contract_vectors,
    _declare,
    _InputSet,
    _missing_fields,
    _pack,
    _schema_layout,
)
from physicsnemo.experimental.models.isla._sampling import sample_boundary_cells
from physicsnemo.experimental.models.isla._scales import (
    DEFINES,
    LENGTH,
    length_unit,
    merged,
    parse_scales,
    rms_moments,
    scale_factor,
    split_scale_keys,
)
from physicsnemo.experimental.models.isla._second_stream import (
    SecondStream,
    second_stream,
    set_aside,
)
from physicsnemo.experimental.models.isla._tree_read import (
    KERNEL_READ_BASIS,
    KERNEL_READ_HEADS,
    KERNEL_READ_KEY,
    KERNEL_READ_WIDTH,
    TREE_READ_LEAF_SIZE,
    TREE_READ_THETA,
    TreeReadWalk,
    _compiled,
    _KernelBasis,
    _TreeKernelRead,
    carried_sources,
    kernel_geo_width,
    tree_read_structures,
    tree_read_walk,
    walk_pair_counts,
    walk_points_range,
    walk_range_lists,
    walk_range_pairs,
)
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.calculus.measure import EFFECTIVE_MEASURE_KEY, cell_measures
from physicsnemo.mesh.fields import FieldSchema, FieldSchemaLike
from physicsnemo.mesh.sampling.systematic_sampling import _draw_inputs
from physicsnemo.utils._tracing import is_tracing

logger = logging.getLogger(__name__)

#: Numerical floor for norms and logarithms of quantities without units (lengths
#: in frame units, unit normals) and, relative to their condition's total, for the
#: cells' measures.
_EPS = 1e-12
#: The derived direction ``g`` is refused when the sources' mean vector is less than
#: this many rounding units of their dtype times their RMS magnitude: its error is
#: at most about 0.6 rounding units over that ratio (0.1 to 0.2 for sources of
#: tens of cells), so an accepted direction errs by at most about 2e-4 in either
#: precision.
_G_ROUNDING_UNITS = 3e3
#: The interior task's default boundary-token budget per case.
_BOUNDARY_TOKENS = 200_000
#: The systematic draw's start in evaluation mode (the middle of its range), so
#: that inference is deterministic.
_EVAL_START = 0.5
#: The token axis is completed to a multiple of this count by padding tokens
#: (:func:`_pad_tokens`). On CUDA in bfloat16 the slice blocks' GEMMs that reduce
#: over the token axis run on cuBLAS's fast kernels only when its rows span a
#: multiple of 16 bytes (8 tokens), and the LayerNorm backward's weight-gradient
#: reduction over more than 65,536 rows takes its aligned path only for a multiple
#: of its 32-row tile.
_TOKEN_ALIGNMENT = 32
#: :meth:`ISLA.query_chunks` with ``ready`` measures its prediction points' geometry
#: at once, on its second stream, where the bytes of it that grow with the points are
#: at most those of this many points on a surface of one piece: the results (a
#: distance and a direction per point), the search's working memory
#: (:data:`_GEOMETRY_WORK_VALUES`) and, on a surface of several connected pieces, the
#: search's dense tables over the points and pieces (:func:`_piece_bytes`). Otherwise
#: each chunk of :class:`QueryChunks` measures its own, so that the geometry's memory
#: follows the chunk and not the point count. At this bound on a surface of one piece,
#: the search's working memory is about 0.4 GiB (3-D, float32), beside its
#: boundary-side part; the results are 8 MiB.
_SECOND_STREAM_GEOMETRY_POINTS = 2**19
#: The geometry search's working memory per prediction point on a surface of one piece,
#: beside its results and its boundary side, in values of the points' dtype: 791 to 901
#: bytes per point measured in three dimensions in float32 (the fast search on CUDA,
#: surfaces of 1,280 and 20,480 cells, 2**15 to 2**17 points), rounded up. With it, a
#: surface of a few pieces keeps nearly the whole bound of
#: :data:`_SECOND_STREAM_GEOMETRY_POINTS` (two pieces: 97% in float32), and one of many pieces
#: measures at once only as many points as its tables leave room for.
_GEOMETRY_WORK_VALUES = 240
#: The default of ``query_chunk_pairs``: the most walk pairs (prediction point,
#: boundary source) an interior task's :meth:`ISLA.forward` reads in one chunk of
#: prediction points. Above it the points run in chunks of consecutive points, each
#: holding only its own pair lists and kernel basis, so the read's memory stays flat
#: in the point count and each chunk stays within the fast walk's array limit.
#: A surface forward has no such control: every cell goes through each block at once.
_QUERY_CHUNK_PAIRS = 2**28
#: The measured terms of :meth:`QueryChunks._chunk_bytes`, where the code does not give the
#: count. Each was measured on a large interior case (compute capability 10.0, widths 128,
#: 256 and 512, bfloat16 and float32, chunks of 10**5 to 1.6 * 10**6 points) and is rounded
#: up, which is its margin. With a gradient, the activations of the width (``hidden``) that a
#: compiled block's read of the points keeps per point for the backward: Inductor's
#: partitioner chooses them; 10.7 measured.
_CHUNK_KEPT_WIDTHS = 11
#: With a gradient and eager blocks (``compile_blocks=False``), what an eager block's read keeps
#: for the backward, counted from its saved tensors (a census on CPU): 13.5 activations of the
#: width and two of the MLP's hidden (``mlp_ratio`` widths each), taken as float32, the widest
#: that autocast keeps them in (LayerNorm's outputs).
_CHUNK_KEPT_WIDTHS_EAGER = (14, 2)
#: Without a gradient, the activations of the width live at once in a block, as (in the chunks'
#: dtype, in float32), with the slice block MLP's first product fused (``_SliceBlock._mlp``): 7
#: and 2 measured. Without that fusion (float32) two more of the MLP's hidden activations and
#: one of the width are counted: measured at width 512, where Inductor keeps them (at 128 and
#: 256 it does not), and counted at every width.
_CHUNK_LIVE_WIDTHS = (7, 2)
#: Per pair with a gradient, beyond the pair plan's indices, the basis and its gradient and the
#: logit gradients: 4 bytes and two values of the chunks' dtype (measured 8 in bfloat16 and 11.5
#: in float32; not attributed).
_CHUNK_UNATTRIBUTED_PAIR = (4, 2)
#: What a chunk's step takes beyond the counted terms (the compiled read's and the allocator's
#: workspaces among it): the probes' largest excess, 0.37 GiB with a gradient and 0.49 without
#: (also at widths 192 and 384, 64 and 256 slices, 6 layers and an MLP ratio of 2). It does not
#: scale with the chunk (a 0.82 GiB prediction chunk measured 2.5 times its counted terms, every
#: chunk over 8 GiB at most 1.04 times), so it is a fixed term, not a fraction; 1 GiB covers the
#: largest twice over, for allocator history and cases the probes did not see.
_CHUNK_UNATTRIBUTED_BYTES = 2**30


#: The values of each execution-choice attribute (module docstring, *Kernels*), checked
#: when it is resolved (:meth:`ISLA._kernel_choice`).
_KERNEL_CHOICES = {
    "_geo_kernel": ("auto", "eager", "fused"),
    "_geometry_kernel": ("auto", "reference", "fast"),
    "_tree_read_kernel": ("auto", "reference"),
}
#: Each execution-choice attribute's reference path, which ``reference_kernels=True`` sets.
_REFERENCE_KERNELS = {"_geo_kernel": "eager", "_geometry_kernel": "reference", "_tree_read_kernel": "reference"}
#: The code object of the activation budget's wrapper for each block function it wraps
#: (:meth:`ISLA._compile_block`).
_BUDGET_CODES: dict = {}


def _graph_options() -> dict:
    r"""The Inductor options of the slice blocks' CUDA graphs (:meth:`ISLA._compile_block`):
    those of ``mode="reduce-overhead"``.

    Each block's forward is one call of one compiled function, the same for every block,
    whose backward is still to run when the next block calls it: cudagraph trees then
    record each block's graph as a child of the one before, as they should, and warn
    once that the calls cannot hit their fast path, which they do from the next step
    on. That warning alone is silenced, for the process (Python's warning filters are
    global)."""
    from torch._inductor import list_mode_options

    warnings.filterwarnings(
        "ignore", message="Unable to hit fast path of CUDAGraphs", module=r"torch\._inductor\.cudagraph_trees"
    )
    return list_mode_options("reduce-overhead")


def _hint_token_axis(n, widths) -> None:
    r"""Tell torch.compile that ``k * n`` is a multiple of the token count ``n``.

    With dynamic shapes a token axis made of several inputs (boundary meshes,
    boundary and query tokens) has a length that is a sum of sizes, ``a + b``,
    and Inductor cannot prove that ``k * a + k * b`` divides by ``a + b``: its
    code generation fails with CantSplit where it tiles a flattened ``(k n,)``
    loop of a ``(B, n, k)`` tensor as ``(n, k)``. :func:`torch._check` records
    each (always true) fact as a guard, which those static checks then read.
    Skipped in eager mode, where every fact is trivially true; the test is
    ``is_tracing()`` since dynamo traces a SymInt as an int.

    The CantSplit failure is an Inductor bug in torch 2.13, fixed
    from torch 2.14.0 on. Its trigger in ISLA is an affine LayerNorm over a
    concatenated token axis whose output feeds both a dtype cast and a
    reduction over the hidden dimension (``norm_assign(h)`` into ``k_proj``
    and ``F.normalize``). Remove this function once the minimum torch is
    2.14.0, after checking that compiles across token counts still produce
    one graph: without these hints, torch 2.14 compiled a second graph when
    the token count doubled."""
    if is_tracing():
        for k in widths:
            torch._check(k * n % n == 0)


def _pad_tokens(tokens: TensorDict, alignment: int) -> TensorDict:
    r"""``tokens`` ``(B, N)`` followed by ``-N mod alignment`` padding tokens: every
    field zero and the log-weight ``-inf``. Like passive tokens they hold no measure
    in any softmax over points, so no other token reads them, and no output is read
    from them: every output and gradient is the unpadded one up to the summation
    order of the longer reductions."""
    b, n = tokens.batch_size
    pad = -n % alignment
    ### In eager mode an aligned count keeps the tokens as they are. A compiled graph
    ### always pads: a test of pad == 0 would guard the dynamic token count on it.
    if not is_tracing() and pad == 0:
        return tokens

    ### F.pad rather than a concatenated block of pad tokens: under dynamic shapes
    ### a separate (B, pad, .) tensor makes torch.compile guard on pad == 0.
    def fill(v, value=0.0):
        return F.pad(v, (0, 0) * (v.dim() - 2) + (0, pad), value=value)

    padded = TensorDict({k: fill(v) for k, v in tokens.items()}, batch_size=[b, n + pad])
    padded.set("log_w", fill(tokens["log_w"], -math.inf))
    return padded


def _integer_knob(name: str, value) -> int:
    r"""A constructor knob that is a positive integer, as an int (a ValueError naming it otherwise)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return int(value)


def _free_bytes(device: torch.device) -> int | None:
    r"""What the caching allocator can still give this process on ``device``, for work
    on its compute stream: the device's free memory, within the process's memory
    fraction (``torch.cuda.set_per_process_memory_fraction``, which ``mem_get_info``
    does not see: the allocator reserves no more than it allows), and the memory the
    allocator holds reserved and unallocated, less what that work cannot take: what
    the device's second, side and set-aside streams hold idle and every private pool
    (the compiled blocks' CUDA graphs' among them;
    :meth:`~physicsnemo.experimental.models.isla._second_stream.SecondStream.idle_bytes`).
    Bytes; ``None`` off CUDA, or where the device does not report its free memory
    (``torch.cuda.mem_get_info`` missing or failing). One allocator snapshot
    (milliseconds)."""
    if device.type != "cuda":
        return None
    try:
        free, total = torch.cuda.mem_get_info(device)
    except (AttributeError, RuntimeError):
        return None
    reserved = torch.cuda.memory_reserved(device)
    free = max(min(free, int(torch.cuda.get_per_process_memory_fraction(device) * total) - reserved), 0)
    held = second_stream(device).idle_bytes(private_pools=True)
    return free + reserved - torch.cuda.memory_allocated(device) - held


def _piece_bytes(surface: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype) -> int:
    r"""The bytes per prediction point of the geometry search's dense tables over the
    connected pieces of ``surface`` (``(points, cells)``, :class:`_CaseInputs`), for
    points of ``dtype``: the pieces (``connected_pieces``) times ``piece_table_bytes``,
    0 on a surface of one piece, which has none. One read of the device."""
    points, cells = surface
    n = connected_pieces(points, cells, dtype)
    return 0 if n < 2 else n * piece_table_bytes(points.shape[1], dtype)


def _chunk_pairs_knob(name: str, value) -> int | Literal["auto"]:
    r"""``query_chunk_pairs``: a positive integer as an int, or ``"auto"`` (a ValueError naming it otherwise)."""
    if isinstance(value, str) and value == "auto":
        return value
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer or 'auto'; got {value!r}")
    return int(value)


def _real_knob(name: str, value, positive: bool) -> float:
    r"""A constructor knob that is a finite number at least 0 (above 0 when ``positive``),
    as a float (a ValueError naming it otherwise)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be a finite {bound} number; got {value!r}")
    return float(value)


def _token_count(name: str, value) -> int:
    r"""A positive integer (an integral float included), as an int (a ValueError naming
    it otherwise)."""
    try:
        integral = int(value) == value
    except (TypeError, ValueError, OverflowError):  # None, a string, nan or infinity
        integral = False
    if isinstance(value, bool) or not integral or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return int(value)


def _checked_knob(name: str, check, doc: str, default, surface: str) -> property:
    r"""A knob the forward pass reads, as a property whose every assignment, the
    constructor's and a later one, is checked by ``check(name, value)``. The knob
    belongs to the interior task, so a surface task refuses any value but
    ``default``, with the message ``surface`` (formatted with ``default`` and
    ``value``)."""
    attr = f"_{name}"

    def set_(self, value):
        value = check(name, value)
        if getattr(self, "interior", True) is False and value != default:
            raise ValueError(surface.format(name=name, default=default, value=value))
        setattr(self, attr, value)

    return property(lambda self: getattr(self, attr), set_, doc=doc)


#: A surface task's refusal of a boundary-read knob (:func:`_checked_knob`).
_READ_KNOB_ON_SURFACE = (
    "{name} sets the interior task's boundary read; a surface task (interior=False) "
    "has none, so it takes the default ({default!r}); got {value!r}"
)


def _refuse_other_state_dict_version(module, state_dict, prefix, local_metadata, *args) -> None:
    r"""A load_state_dict pre-hook: a state dict whose state-dict version (torch's
    ``nn.Module._version``, recorded in its metadata) is not ``ISLA._version`` is
    refused on every loading path (``Module.load``, ``load_checkpoint``,
    ``load_state_dict``), not only ``Module.from_checkpoint``, which checks the
    recorded checkpoint version. ISLA keeps no upgrade path. A state dict without
    metadata (a copy into a plain ``dict`` drops it, and so does
    ``torch.distributed.checkpoint``'s full state dict) loads with a warning that
    nothing was checked."""
    version = local_metadata.get("version")
    if version is None:
        logger.warning(
            "ISLA: this state dict has no metadata (torch's state_dict()._metadata, which a copy into a "
            "plain dict or torch.distributed.checkpoint's full state dict drops), so neither its "
            "state-dict version nor its fields' order is checked"
        )
    elif version != type(module)._version:
        raise RuntimeError(
            f"this ISLA state dict has state-dict version {version}; ISLA "
            f"{module.__model_checkpoint_version__} loads version {type(module)._version} only (no upgrade path)"
        )


def _field_order(module) -> dict[str, list[str]]:
    r"""The declared fields' names in the orders the trained weights follow, one list
    per set of columns: the output schema's (the head's), and the global schema's and
    each boundary condition's of each rank (the condition names themselves are sorted)."""
    order = {
        "output_schema": list(module.output_schema),
        "global_schema rank-1": list(module._global_vector_names),
        "global_schema rank-0": list(module._global_scalar_names),
    }
    for name, schema in module.boundary_schemas.items():
        for rank in range(module.MAX_INPUT_RANK + 1):
            order[f"boundary_schemas[{name!r}] rank-{rank}"] = [k for k, s in schema.items() if s.rank == rank]
    return {group: names for group, names in order.items() if names}


def _record_field_order(module, state_dict, prefix, local_metadata) -> None:
    r"""A state_dict post-hook: the declared fields' order (:func:`_field_order`) in the
    state dict's metadata, beside its version, for :func:`_refuse_reordered_fields`."""
    local_metadata["fields"] = _field_order(module)


def _refuse_reordered_fields(module, state_dict, prefix, local_metadata, *args) -> None:
    r"""A load_state_dict pre-hook: a state dict whose metadata records a field of this
    model at another place in its schema is refused, since its weights would load
    into another field's columns without a shape mismatch. A renamed field, or a
    state dict without the record (an earlier save, or no metadata, as from a plain
    ``dict`` or ``torch.distributed.checkpoint``), is not checked."""
    stored = local_metadata.get("fields")
    if stored is None:
        return
    for group, names in _field_order(module).items():
        saved = stored.get(group, [])
        if any(n in saved and saved.index(n) != i for i, n in enumerate(names)):
            raise RuntimeError(
                f"this ISLA state dict was saved with the {group} fields in the order {saved!r} and this "
                f"model declares {names!r}: the weights follow the declaration order, so they would load "
                "into the wrong fields; declare the fields in the saved order"
            )


class _CaseInputs(NamedTuple):
    r"""One case's inputs to the network (:meth:`ISLA._case_inputs`): the surface task's
    :meth:`ISLA._forward_tokens`, the interior task's :class:`QueryChunks`."""

    #: The boundary tokens over ``(1, N)`` (the interior task's drawn ones).
    boundary: TensorDict
    #: The prediction-point tokens over ``(1, Q)`` (interior), else None.
    query: TensorDict | None
    #: The boundary surface ``(points, cells)`` the prediction points' geometry is
    #: measured from (interior), else None.
    surface: tuple[torch.Tensor, torch.Tensor] | None
    #: The unit global directions ``(1, K, d)`` and the global scalars ``(1, S)`` or None.
    g_unit: torch.Tensor
    g_scalars: torch.Tensor | None
    #: The length unit ``(1, 1, 1)``.
    gauge: torch.Tensor
    #: The case's scales (:meth:`ISLA._case_scales`), None when none are declared.
    scales: dict | None
    #: The output Mesh's points and global data.
    out_points: torch.Tensor
    global_td: TensorDict
    #: The surface task's output token rows as ``(start, stop)`` ranges, None for every row.
    out_rows: list[tuple[int, int]] | None


class _ChunkShared(NamedTuple):
    r"""What a range of one case's prediction points reads that depends on no parameter
    (:meth:`QueryChunks._shared`)."""

    #: The points' signed distance ``(Q,)`` and direction ``(Q, d)`` (:meth:`ISLA._points_geometry`).
    geometry: tuple[torch.Tensor, torch.Tensor]
    #: Per case, the points' pair lists ``(qi, si, n_node)`` (``walk_range_lists``).
    lists: list[tuple[torch.Tensor, torch.Tensor, int]]
    #: The range ``(start, stop)``.
    span: tuple[int, int]
    #: The case's inputs they were made from, which every :class:`QueryChunks` that may
    #: take them holds.
    case: _CaseInputs
    #: Whether they were made with grad mode on (a graph into the points' geometry).
    grad: bool


class ISLA(Module):
    r"""ISLA (Invariant Slice Attention): invariant backbone, equivariant edges.

    A soft-slice transformer for steady boundary-value problems. Its attention
    operates only on invariants of the per-point vector set, and its heads
    re-assemble outputs of any rank in an equivariant basis, so the network is
    exactly covariant under rotations, reflections and translations by
    construction. The full model is exactly covariant, up to roundoff, except on
    some symmetric or nearly symmetric boundaries (module docstring, *Where the
    covariance is exact*). Every argument is keyword-only.

    For more details, see the paper: Peter Sharpe, *ISLA: A Coordinate-Free,
    Measure-Weighted Transformer for Boundary-Driven PDEs*, arXiv preprint
    `arXiv:2611.17141 <https://arxiv.org/abs/2611.17141>`__, 2026.

    **Setting up a new problem.** ISLA learns the map from a boundary-value
    problem's boundary data to its solution, so its inputs must pose that problem
    completely. Its inputs differ from a point-cloud model's. These are the
    usual ways a setup goes wrong:

    1. *Every condition, with its data.* Pass every part of the domain's
       boundary (inlets, outlets, walls, far field, tunnel walls, symmetry
       planes) as a condition. Declare in ``boundary_schemas`` every value
       each one prescribes (an inlet's velocity and turbulence values, an
       outlet's pressure, a moving wall's velocity). ``forward`` accepts any
       subset of the declared conditions, so a pipeline that drops one runs
       without an error and trains on an underposed problem. If a dataset
       stores only the body, build the missing parts from its own documented
       constants. The inputs must determine the solution: a pressure defined
       up to a constant needs the condition that fixes its level (an outlet's
       prescribed pressure). A field that is zero in every training case
       contributes nothing and its weights get no gradient, so a later
       fine-tune on cases where it varies starts from untrained weights.
    2. *A condition is a boundary-condition type.* Use one name per kind of
       condition (what is prescribed, and how), with the same partition in
       every case. Each declared condition has its own input layer and, with
       more than one, its own learned share of every measure-weighted read
       (module docstring, *Boundary conditions by name*), so splitting one
       condition into parts, or lumping different ones together, changes
       the model.
    3. *Cells at full resolution.* Each boundary is a ``Mesh[n_spatial_dims -
       1, n_spatial_dims]`` of cells, not a point cloud: the model reads the
       cells' centroids, normals and measures. For an interior task, pass every
       cell and let ``n_boundary_tokens`` draw the tokens: decimating or
       subsampling the boundary first changes the surface the prediction
       points measure their distance to, and the length unit. A surface task
       reads every cell it is given, so subsample a large surface in the data
       pipeline, with each kept cell's Horvitz-Thompson measure in
       ``cell_data["_effective_measure"]``.
    4. *One orientation.* A cell's normal follows its vertex order. Orient
       every boundary the same way in every case, into the domain where the
       outputs live (into the fluid, for a flow). The interior task's signed
       distance is positive on the side the normals point to, and the input
       invariants read each vector input against the normal. Reorient in the data
       pipeline, not in the stored data: reverse the vertex order of a
       boundary's cells to flip its normals. A sheet with the domain on both
       sides is stored as two sheets, one facing each side. If a condition
       lies inside a solid body (enclosed by another condition whose normals
       point away from it), it is outside the domain and must not be given.
       The model does not check this: a boundary that breaks it gives a wrong
       signed distance, and so wrong outputs, without an error; check a
       dataset once before training.
    5. *No derived geometry and no coordinates as fields.* The model computes
       every geometric quantity it uses (the length unit, the frame, each
       prediction point's signed distance and direction) from the boundary
       cells. Coordinates given as fields break the covariance contracts, a
       stored signed-distance field duplicates what the model computes, and
       the prediction points' ``point_data`` is read only for the declared
       prior fields (``prior_schema``).
    6. *Declared ranks.* A vector is one rank-1 field and a stress one rank-2
       field (``symmetric`` when it is), never several scalars: the
       covariance holds per declared field.
    7. *Units.* Declare ``units`` on every dimensional field, and let a field
       define each scale: an inlet's velocity with ``defines: U`` (its
       measure-weighted RMS speed, and its mean direction as a global
       direction), a loaded face's traction the same way for a stress scale, a
       density global with ``defines: rho``. The length ``L`` is built in: the
       RMS pairwise distance of all the given boundaries, so it measures the
       whole domain when its far field is given. Each input is divided by its
       units' scale and each output multiplied by its own, so the model is
       covariant under similarity. A dimensional field without ``units``
       enters, or leaves, as raw numbers.
       :func:`~physicsnemo.experimental.models.isla.case_scales` gives a case's
       scales for preprocessing or for another model.
    8. *Global inputs.* A rank-0 global enters every token's seed as given
       (after its units and ``scale``, when declared), so pass it
       dimensionless and of order one: a standardized log Reynolds number,
       not ``Re`` or ``nu``. A rank-1 global keeps only its direction, so give
       a magnitude that matters as a rank-0 global or a scale.
    9. *Interior or surface.* ``interior=True`` predicts at prediction points
       in the domain, ``interior=False`` at the cells of named boundaries.
       The two have different parameters, so the choice is made at
       construction.
    10. *One case per call.* ``forward`` takes one case, with no batch axis,
        and returns a point-cloud ``Mesh``, not a ``(B, N, C)`` tensor: train
        with one case per GPU. An interior task's prediction points are
        independent of one another, so train on a random subset of each
        case's points, and predict any number of them in chunks
        (``query_chunk_pairs``, :meth:`query_chunks`).
    11. *Targets.* With ``output_stats`` the outputs are standardized physical
        fields, ``(y - mean) / std``; without it, physical fields (when units
        are declared). Train against targets in the same form.

    A model configuration for a dataset records these choices once, for every
    case: the conditions and their fields, the units and defined scales, the
    global inputs, the task and the output statistics.

    **Rank specs.** ``output_schema``, each schema of ``boundary_schemas`` and
    ``global_schema`` are :data:`~physicsnemo.mesh.fields.FieldSchemaLike`
    declarations (module docstring, *Rank specs*); each parsed declaration is the
    :class:`~physicsnemo.mesh.fields.FieldSchema` attribute of the same name.

    Parameters
    ----------
    output_schema : FieldSchemaLike
        Output fields, a rank spec per name (module docstring, *Rank specs*). Each
        field is a leaf of the returned Mesh's ``point_data``, nested per the dotted
        name: a rank-0 field has shape :math:`(N,)`, a rank-:math:`r` field
        :math:`(N, d, \dots, d)` with :math:`r` trailing axes (:math:`d` is
        ``n_spatial_dims``); a symmetric spec gives a symmetric tensor. Ranks up to
        :attr:`MAX_OUTPUT_RANK`. Each field's coefficients come from the shared
        linear head; with :math:`m = 2K + 3` true basis vectors and :math:`p`
        pseudovectors (:math:`(K+2)(K+1)/2` in three dimensions, :math:`K + 2` in
        two) the counts per field are 1 at rank 0; :math:`m` (even) or :math:`p`
        (odd) at rank 1; :math:`m^2 + 1` (even, the identity included) or
        :math:`m(m+1)/2 + 1` (even symmetric), :math:`2pm` (odd; :math:`2pm + 1`
        in two dimensions, where the Levi-Civita symbol is an odd rank-2 tensor)
        or :math:`pm` (odd symmetric) at rank 2. For :math:`K = 1`
        (:math:`m = 5, p = 3`) a vector costs 5, a symmetric rank-2 tensor 16
        and a pseudovector 3.
    boundary_schemas : Mapping[str, FieldSchemaLike]
        The boundary conditions by name, each with the per-cell fields it carries:
        a rank spec per field with ranks 0 to 2 and even parity (an inlet's
        prescribed velocity as ``{"rank": 1}``, an outlet's pressure as
        ``{"rank": 0}``), or an empty schema for a condition without fields (a
        no-slip wall: ``{}``). The names are fixed here, in canonical (sorted)
        order; a name is a non-empty string without ``"."``. ``forward`` takes any
        non-empty subset of them, each mesh carrying its own condition's fields.
        Each condition has its own input layer (``boundary_conditions[name].seed``).
        It maps the condition's seed ``[1, n.g_k, its fields' invariants, the
        global scalars]`` to the token width, ahead of the shared GELU and linear
        layer (``embed``). Its first column, on the constant, is the condition's
        learned offset, so a condition's identity is in the parameters its tokens
        read even when it declares no field. A condition's rank-1 and rank-2
        inputs (and the vectors derived from its rank-2 inputs) reach the slice
        layers through its own linear maps onto shared vector and tensor channels,
        as many as the widest condition has. There they contract with the
        token-to-anchor direction (module docstring); every condition shares the
        slice layers themselves. Declare every condition of the domain's
        boundary and every value it prescribes, one name per condition type with
        the same partition in every case (*Setting up a new problem*, items 1 and
        2).
    global_schema : FieldSchemaLike, optional, default=None
        Per-case fields, a rank spec per name with rank 0 (appended to every
        token's seed) or rank 1 (a global direction, normalized to unit length
        inside the model). The :math:`K` rank-1 entries, in declaration order, are
        the global directions of the geometry region and the head basis. Read from
        ``global_data`` by name; extra leaves there are ignored. A rank-0 field
        without ``units`` enters as given, so it should be dimensionless and of
        order one; a rank-1 field's magnitude is dropped (*Setting up a new
        problem*, item 8).
    interior : bool, optional, default=False
        The task structure. ``False``: a surface task. The outputs are predicted
        at the cells of the boundaries ``forward`` names in
        ``prediction_boundaries`` (every given boundary is read); ``forward`` takes
        no ``prediction_points``, and the model has no prediction-point parameters.
        ``True``: an interior task. The outputs are predicted at the
        ``prediction_points`` that ``forward`` requires, which enter the encoder
        as passive tokens (the query-independent form; module docstring,
        *Surface and interior tasks*), so each prediction depends on its own
        point and the boundary only (on CPU to rounding, since torch's vectorized
        trigonometric functions round an element by its place in the call). The
        boundary read breaks the whole-model fullgraph compile (use
        ``compile_blocks``), and rank-2 boundary inputs are refused.
        The two tasks have different parameter sets (a parameter without a
        gradient stops DDP), so the choice is made at construction.
    n_boundary_tokens : int, optional, default=200000
        Interior task only: the number of boundary tokens per case. ``forward``
        takes each named boundary at full resolution and draws its tokens from
        the cells inside the model, each kept cell with its Horvitz-Thompson
        measure (module docstring, *Boundary tokens of the interior task*). The
        draw's Morton order is taken in the boundary's canonical frame, so the
        drawn cells move with the case unless the boundary has a symmetry that
        reverses a principal axis (a mirror plane, a two-fold axis, a centre of
        symmetry), or equal spread along two principal axes (module docstring,
        *Where the covariance is exact*). The token count
        is exactly ``min(total cells, n_boundary_tokens)``; a boundary with all
        its cells kept is read as given. In training the draw's start is uniform
        from the global torch RNG (``torch.manual_seed`` reproduces it). In
        evaluation (``model.eval()``) it is fixed, so inference is deterministic.
        Pass the boundaries undecimated and unsubsampled: the draw is the
        subsampling. A surface task reads every cell it is given and samples
        none, so it takes only the default.
    tree_read_theta : float, optional, default=1.0
        Interior task only: the Barnes-Hut opening angle :math:`\theta` of the
        boundary read. A cluster of boundary cells is read as one virtual cell
        when :math:`(D / r)^2 + c^2 < \theta^2`, with :math:`D` the smaller of its
        box's diagonal and its sphere's diameter, :math:`r` the larger of the
        point's distances to its box and to its sphere, and :math:`c` the RMS chord
        of its normals about their mean (``_tree_intrinsic``). A smaller angle
        reads more cells one by one, more exactly and at more pairs per point; 0
        is the exact read (every cell of every point). The read's trees split each
        node at its cells' centroid across the principal axis of their positions and
        normals together; the angle only decides which nodes are read as clusters.
        At :math:`\theta > 0` the read is piecewise smooth:
        the output jumps where a cluster's admission changes, in the point and in
        the boundary's vertices. Between the jumps a cluster's position, normal,
        measure and means of the cells' values take their cells' gradient, the
        cells' weights included. Its means of the boundary's vector inputs take
        their weights' gradient alone. With more than one declared condition, a
        cluster's share shift (the per-condition quadrature, module docstring)
        takes no gradient from its condition's total measure. At 0 the read is
        smooth, and the model's derivatives in the prediction points and in the
        boundary's vertices are complete. At every angle the read's kernel takes
        the boundary's vector inputs without their gradient (their maps learn
        through the read's values), so a derivative in a vector boundary field
        omits the kernel's part. When the
        interior task keeps fewer boundary tokens than cells, the kept set
        changes in jumps as the vertices move, and the vertex derivative holds
        the kept cells and their inclusion probabilities fixed (the token draw,
        in the module docstring). Read a model at the angle it was trained
        at: a cluster's aggregate is what the kernel learns to read. A finite
        number at least 0; a surface task takes only the default.
    tree_read_leaf_size : int, optional, default=4
        Interior task only: the boundary cells per leaf of the read's trees. At
        :math:`\theta > 0` a leaf that is not read as a cluster is read cell by
        cell, so a larger leaf reads more cells exactly near each point, at more
        pairs per point and a shallower tree; at :math:`\theta = 0` it changes
        nothing. A positive integer; a surface task takes only the default.
    query_chunk_pairs : int or "auto", optional, default=2**28
        Interior task only: the most walk pairs (prediction point, boundary
        source) ``forward`` reads in one chunk of prediction points. Above it the
        points run in chunks of consecutive points, each holding only its own
        pairs, so a smaller value lowers the peak memory of a large point set at
        the cost of more, smaller launches; the outputs are the same up to
        summation order. ``"auto"``: without a gradient, the default's chunks,
        made smaller where the device's free memory at that call would not take
        them, as the model predicts their memory (:meth:`QueryChunks.spans`
        with both bounds, whose prediction leaves out the geometry search's rows
        of the pieces near each point: *Interior geometry*); the default where the
        device gives no free memory (off CUDA), where not even a chunk of one
        point is predicted to fit, under :func:`torch.compile`, and under a
        gradient, when every chunk's graph is kept. Its outputs then depend at
        rounding level on the free memory at the call, which sets the chunks;
        an integer budget gives the same outputs at every call.
        :meth:`query_chunks` takes its chunks from the caller. A positive integer
        or ``"auto"``; a surface task takes only the default. This knob, ``n_boundary_tokens``
        and ``tree_read_theta`` may also be set after construction, where their
        ranges are checked as here (a value set so is not saved with the model;
        pass it to ``Module.from_checkpoint``'s ``override_args`` instead).
    hidden : int, optional, default=512
        Token width of the slice blocks.
    n_layers : int, optional, default=12
        Number of slice-attention blocks.
    n_slices : int, optional, default=128
        Number of soft slices (data-adaptive anchors) per block.
    mlp_ratio : int, optional, default=4
        Expansion ratio of each block's per-token and per-slice MLPs: their hidden
        width is ``mlp_ratio * hidden``, so their parameters and compute grow
        linearly in it. A positive integer.
    routing_temperature : float, optional, default=10.0
        The bound :math:`T` of the cosine routing logits: each block's
        point-to-slice logit, and the head frame's, is :math:`T` times a cosine,
        so it lies in :math:`[-T, T]`. A larger :math:`T` lets a block route each
        point more sharply to one slice; a smaller one keeps the routing closer to
        uniform. It costs nothing. A finite positive number.
    compile_blocks : bool, optional, default=False
        Run every slice block through :func:`torch.compile`. The compiled function
        is the block's forward, built at the first forward pass, so parameter
        names, checkpoints and the eager path are unchanged; the fused geometry
        kernel stays a custom-op leaf. The head frame's routing logits compile
        too, and in an interior task the boundary read's LayerNorms and its key,
        value and query maps (dynamic shapes, one graph for every block), so
        float32 training gives gradients that differ from eager at rounding
        level. These compiles run in Inductor's
        deterministic mode (no on-device benchmarking), so that two processes
        compile the same kernels. A bf16 training step of an interior model (as
        with :meth:`query_chunks`) is then bitwise the same between processes,
        one GPU per process. Two exceptions: a float64 interior
        model on CUDA (the reference read's atomics), and compiled blocks in
        float32 without autocast, which are not bitwise between processes.
        Where an interior task's boundary tokens fill their budget
        (``n_boundary_tokens``) and require gradients on CUDA (a training step of
        :meth:`query_chunks` or ``forward``), the blocks' forwards and their backward
        passes replay CUDA graphs (Inductor's cudagraph trees, as
        ``torch.compile(mode="reduce-overhead")``): the same kernels, so the same
        results, with less host work per step. The graphs keep
        the blocks' activations and outputs in their own memory pool, which stays
        reserved between steps, and the next step's blocks write them over: a
        boundary-side tensor kept from one step (a :class:`QueryChunks` kept past
        the next step's forward, say) then holds the next step's values: clone what
        is to be kept. The graphs run where no block parameter holds a gradient at
        the forward (``optimizer.zero_grad()`` before it, as by
        default). The
        gradients that their backward gives the parameters read only by the blocks
        stay in that pool too, until the next graphed step, so later forwards that
        accumulate into them run the compiled blocks without graphs; a loop that
        zeroes the gradients after the forward graphs its first step only, and the
        pool stays reserved. Other forwards (without gradients, as in evaluation and
        prediction, or of fewer tokens, or a surface task) run the compiled blocks
        without graphs. Building the graphs silences Inductor's "Unable to hit fast
        path of CUDAGraphs" warning for the process.
        Compiles once per distinct token count
        (an interior task whose cases fill its token budget, with a fixed number of
        prediction points per step, compiles once, and once more for the graphs);
        with a token count that changes every case, leave it off.
    n_spatial_dims : int, optional, default=3
        Spatial dimension :math:`d` of the domain, Mesh's ``n_spatial_dims``.
        Every boundary mesh is a ``Mesh[n_spatial_dims - 1, n_spatial_dims]`` and
        every prediction point has ``n_spatial_dims`` coordinates. Every geometric
        quantity is built for ``n_spatial_dims`` dimensions and the head's basis
        follows it (pseudovectors by the Levi-Civita construction: cross products
        in three dimensions, perpendiculars in two; odd-parity outputs are refused
        for ``n_spatial_dims >= 4``). The fused Triton geometry kernel runs two and
        three dimensions; higher ones run the eager region. The interior task (its
        exact boundary geometry) is implemented in two and three dimensions. Pass
        a two-dimensional problem with ``n_spatial_dims=2`` (polyline
        boundaries), not embedded with a zero third coordinate.
    output_stats : Mapping[str, Mapping], optional, default=None
        ``{name: {"mean", "std"}}`` over declared outputs (the format of
        ``NormalizeMeshFields.stats``; ``type`` is ignored): each output, after its
        units are restored, is returned as ``(y - mean) / std``, so the model
        predicts a dataset's standardized physical targets. The mean of a field of
        rank 1 or more must be 0. ``None``: the outputs as the head gives them (in
        physical units when declared). The schemas declare the units and the
        defined scales (module docstring, *Scales*): a field's mapping may carry
        ``units`` (``"L"`` and the defined scales' names to exponents),
        ``defines`` (a scale's name, on a rank-1 field or a rank-0 global) and
        ``scale`` (an output's positive constant :math:`c`: :math:`y = c \hat y
        \prod \text{scale}^{\text{exp}}`). With any of them, or ``output_stats``,
        the head and the output assembly run in the parameters' precision under
        autocast. A loss compares the outputs with targets in the same form:
        standardized by the same stats when they are given, physical otherwise.
    prior_schema : FieldSchemaLike, optional, default=None
        Prior fields, a known approximation of the solution (a cheaper model's
        fields, say), declared like the outputs: a rank spec per name with rank
        0 or 1 and even parity, with optional ``units`` (the defined scales'
        names to exponents). Each is the prior of an output of
        ``prior_residual``, its only use, read in physical units by its
        (possibly dotted) name, so it takes no ``scale``: in an interior task
        from ``prediction_points.point_data``, a value at every prediction
        point, and in a surface task, whose prediction points are cells, from
        the ``cell_data`` of each of the ``prediction_boundaries``, a value at
        every cell (a boundary read as a condition only needs none). A
        prior's values read as boundary inputs are boundary data, declared in
        ``boundary_schemas`` like any posed value.
    prior_residual : Mapping[str, str], optional, default=None
        ``{output: prior}``: each named output adds its prior in physical units,
        after its units are restored and before ``output_stats``, so the network
        predicts the difference. An output and its prior have the same rank and
        the same ``units``. No parameter; the outputs at construction are the
        model's without it plus the priors.
    prior_affine : Sequence[str], optional, default=None
        Outputs of ``prior_residual`` whose prior enters with a learned per-case
        gain :math:`a`: the output adds :math:`a\,p` in place of its prior
        :math:`p`. :math:`a` comes from ``prior_affine_head``, a linear map of
        the case's state (the measure-weighted mean of the boundary tokens' last
        states, layer-normalized, over :math:`\sqrt{hidden}`), zero at
        construction, so the model starts as the one without these outputs'
        residual.

        Every covariance contract and the similarity hold with the priors
        transformed as the fields they declare. ``prior_affine_head`` is made
        after every other module without a draw of any RNG, so every other
        parameter, and every later random draw, is the model's without it; with no prior
        declared it does not exist. The priors are data: no derivative is taken
        through whatever computed them, and a derivative of the outputs, with
        respect to the prediction points too, holds the priors fixed.

    Forward
    -------
    boundary_meshes : Mapping[str, Mesh]
        The boundary, as ``Mesh[n_spatial_dims - 1, n_spatial_dims]`` objects keyed
        by boundary-condition name (a polyline in two dimensions, a surface in
        three): any non-empty subset of the names declared in
        ``boundary_schemas``, in any order. An unknown name is a ``ValueError``;
        an absent condition, like one with no cells, contributes no tokens. The
        subset is for a case that has no part of that kind (a domain without slip
        walls). A condition the case has but the pipeline leaves out is not
        reported, and the model then solves a different problem. Every mesh's
        cell normals point the same way in every case, into the domain where the
        outputs live (*Setting up a new problem*, item 4). Their floating dtype
        is the parameters' (another is a ``ValueError``). The cells are the
        boundary tokens, the conditions in canonical (sorted) order and each
        condition's cells in its mesh's order. A token's position is the cell
        centroid, its normal the cell normal, and its quadrature measure the
        cell's effective measure (``cell_data["_effective_measure"]``) when
        present, else the cell's geometric measure. Each condition's
        ``boundary_schemas`` fields, and in a surface task each prediction
        boundary's ``prior_schema`` fields, are read from its mesh's ``cell_data`` by their
        (possibly dotted) names; other cell data are ignored. A surface
        task's tokens are every cell of every given boundary: those of its
        prediction boundaries and those read as conditions only (a tunnel's
        floor, walls, inlet and outlet). An interior task takes the boundaries at
        full resolution: their cells are the surface of the prediction points'
        geometry, and its tokens are ``n_boundary_tokens`` of them drawn inside
        the model (module docstring), each kept cell with its Horvitz-Thompson
        measure.
    prediction_points : Mesh or torch.Tensor, optional, default=None
        The interior task's prediction points (``interior=True``, required there):
        a point-cloud ``Mesh`` whose ``points`` are the prediction points (its
        ``point_data`` is read only for the ``prior_schema`` fields, so other
        features attached there are ignored), or a
        bare tensor of shape :math:`(N, d)`, in the boundary meshes' coordinates,
        of a floating dtype no wider than the parameters' (narrower points are
        promoted to it, the returned Mesh's points included; wider ones are a
        ``ValueError``). A rotation, reflection,
        translation or scaling applied to both transforms the outputs covariantly
        (exactly where the module docstring's *Where the covariance is exact*
        says), provided a reflection also reverses each boundary cell's vertex
        order, since that order sets the cell's normal; one applied to the points
        alone poses another problem. Each
        point's prediction depends on that point and the boundary only, so any
        subset of a case's points (a training sample, one chunk of a large
        evaluation) gives the same values at those points, up to summation order.
        The points enter the encoder as passive readers of the boundary (the
        query-independent form). Each one's signed distance to the boundary
        surface (the cells of ``boundary_meshes``) and the direction from it are
        computed inside the model, never taken as inputs (module docstring,
        *Interior geometry*). The points run after the boundary side, in chunks
        of at most ``query_chunk_pairs`` walk pairs each (with ``"auto"``, also
        within the free memory). ``None`` for a surface task.
    prediction_boundaries : list[str] or tuple[str, ...], optional, default=None
        The surface task's output boundaries (``interior=False``, required there):
        a non-empty list or tuple of distinct names of given boundaries with
        cells, at whose cells the outputs are predicted (for a body in a tunnel:
        ``["body"]``, with the tunnel's floor, walls, inlet and outlet read as
        conditions only; a surface whose conditions together carry the outputs
        names them all). Their order does not matter. The argument owns no
        parameters: the head reads the same tokens whichever boundaries carry the outputs, and
        only the rows it returns differ. The prediction is a quadrature over the
        cells given for these boundaries (the request), so a request must cover
        the body. ``None`` for an interior task.
    global_data : TensorDict or Mapping[str, torch.Tensor], optional, default=None
        The case's per-case fields, a TensorDict (or mapping) with the
        ``global_schema`` fields as leaves (a rank-0 field a scalar, a rank-1 field
        a tensor of shape :math:`(d,)`); extra leaves are ignored, a missing one is
        an error. ``None`` when nothing is declared. A rank-0 field without
        ``units`` should be dimensionless and of order one (a standardized log
        Reynolds number); a rank-1 field gives a direction only.

    Outputs
    -------
    Mesh
        A point-cloud ``Mesh`` whose ``points`` are the prediction points
        (interior) or the cell centroids of the prediction boundaries (surface:
        those boundaries in sorted name order, each one's cells in its mesh's
        order), whose ``point_data`` holds one leaf per declared output at its
        natural shape (:math:`(N,)` at rank 0, :math:`(N, d)` at rank 1,
        :math:`(N, d, d)` at rank 2, nested per the dotted names), and whose
        ``global_data`` is the selected ``global_data`` passed through. The
        outputs are physical fields when ``units`` are declared, and standardized
        by ``output_stats`` when it is given. A field declared with rank :math:`r`
        and even parity transforms as a true rank-:math:`r` tensor under every
        orthogonal map :math:`R` of the inputs (:math:`T \to R^{\otimes r} T`;
        rotations and reflections alike, a reflected boundary keeping its normals'
        side by reversing its cells' vertex order) and is invariant under
        translations. An
        odd field picks up the extra sign :math:`\det R`. Both hold exactly where
        the module docstring's *Where the covariance is exact* says, and
        approximately otherwise. Components in any frame are only ever a view of
        such a field.

    Notes
    -----
    The input checks of ``forward`` run in eager mode only; under
    :func:`torch.compile` a malformed case is not refused.

    :attr:`reference_kernels` (``False``) selects how the geometry region, the
    boundary geometry's search and the tree read run, not what they compute
    (module docstring, *Kernels*); checkpoints do not store it.
    ``block_activation_budget`` (1.0; above 0 and at most 1) is the share of their
    default saved activations that the compiled blocks keep for the backward pass
    (``compile_blocks``; the rest is recomputed there).

    *The output gain.* Each declared output, of any rank and parity, is
    multiplied by :math:`e^m` before its units are restored, with one log-gain
    per output field and token, :math:`m = W\,\mathrm{LN}(h) /
    \sqrt{\text{hidden}}`, :math:`W` the bias-free matrix ``head_log_gain``
    (``hidden`` parameters per output field), zero at construction. The head
    forms every other magnitude as a linear map of a normalized state; the gain
    adds one that is linear in a logarithm. :math:`m` is an invariant without
    units, so every covariance contract and the similarity hold. It is computed
    in the parameters' precision under autocast.

    *The carried vectors* (interior task). Vectors carried by the last block's
    boundary read join the basis of the even-parity rank-1 outputs. The softmax
    weights :math:`\alpha^{(h)}_{qj}` with which each of the read's 8 heads
    averages the boundary tokens' values for a prediction point also average
    those tokens' positions, normals and boundary vector channels (the
    :math:`P'` shared channels of the conditions' rank-1 inputs): per head,
    :math:`u = r_q - \sum_j \alpha_{qj} r_j`, :math:`\bar n = \sum_j \alpha_{qj}
    n_j` and :math:`\bar v_p = \sum_j \alpha_{qj} v_{jp}`, all unnormalized. A
    cluster of the read's forest enters with the measure-weighted means of its
    cells' (the mean normal as summed). Each even-parity rank-1 output gains
    these :math:`8 (2 + P')` true vectors with coefficients from
    ``head_read_carried``, a bias-free linear map of the head's normalized
    state, zero at construction, so ``head`` keeps its width. Vectors attached
    to slices are fixed by the symmetries of the whole configuration (on an
    axisymmetric boundary they have no azimuthal part, whatever the boundary
    data); these are weighted pair by pair, as the terms of a boundary integral
    are, and are not. :math:`u` is a difference of positions in the length unit
    and the means have no units, so every covariance contract, the similarity
    and the independence of the prediction points hold. The carried values stay
    in float32 under autocast. The fused read gathers them once per pair into a
    tile of their own; the reference read appends them to every head's values.
    A model without an even-parity rank-1 output carries nothing and has no
    ``head_read_carried``; neither has a surface task, which has no boundary
    read.

    *The anchor distance* (interior task). A prediction point reads a distance
    to each slice anchor that has no pole at the anchor and no constant. In
    every block's geometry, where a boundary token at distance :math:`\rho` from
    the anchor of slice :math:`s` reads :math:`\log\rho`, a prediction point
    reads :math:`\log\sqrt{\rho^2 + \sigma_s^2}`, with :math:`\sigma_s^2 =
    \sum_i a_{is} |r_i - z_s|^2` the slice's mean-square spread about its anchor
    :math:`z_s` under the assignment :math:`a` that places the anchor. Since
    :math:`\sum_i a_{is} |x - r_i|^2 = |x - z_s|^2 + \sigma_s^2`, it is the log
    of the root-mean-square distance from the point to the slice's tokens. It is
    bounded and smooth at a point on an anchor, where :math:`\log\rho` has a
    pole, and it is :math:`\log\rho` far from the slice. :math:`\sigma_s` is
    computed per block and case, in float32 under autocast, and takes its
    gradient, so the vertex derivative at ``tree_read_theta=0`` stays complete.
    The distance itself, the unit relative vector and the boundary tokens' own
    geometry do not read it. No parameter.

    *Checkpoints.* ISLA keeps no upgrade path: a checkpoint of another
    ``__model_checkpoint_version__`` is refused; read it with the code it was
    trained with.

    *Public attributes.* The public surface is the constructor, ``forward``,
    :meth:`query_chunks`, :meth:`compile`, :attr:`MAX_OUTPUT_RANK`,
    :attr:`MAX_INPUT_RANK`, :attr:`reference_kernels`, :attr:`resolved_kernels` and
    ``block_activation_budget``. Each constructor argument is also kept as an
    attribute of its name, and ``boundary_names`` lists the declared conditions in
    canonical order. The submodules (``blocks``, ``head``, ``qt``, ``kernel_basis``,
    ``kernel_reads``, ``head_log_gain``, ``head_read_carried``, ``prior_affine_head``,
    ...) name the checkpoint's entries; every other attribute is internal.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.experimental.models.isla import ISLA
    >>> from physicsnemo.mesh.primitives.surfaces import sphere_icosahedral
    >>> body = sphere_icosahedral.load(subdivisions=1)
    >>> model = ISLA(
    ...     output_schema={"pressure": {"rank": 0}, "wss": {"rank": 1}},
    ...     boundary_schemas={"body": {}},
    ...     global_schema={"U_inf_dir": {"rank": 1}},
    ...     hidden=32,
    ...     n_layers=2,
    ...     n_slices=8,
    ... )
    >>> out = model(
    ...     boundary_meshes={"body": body},
    ...     prediction_boundaries=["body"],
    ...     global_data={"U_inf_dir": torch.tensor([1.0, 0.0, 0.0])},
    ... )
    >>> out.point_data["pressure"].shape, out.point_data["wss"].shape
    (torch.Size([80]), torch.Size([80, 3]))
    """

    @dataclass
    class MetaData(ModelMetaData):
        jit: bool = False
        amp: bool = True

    #: Largest output rank; the ordered basis grows as ``m**rank``.
    MAX_OUTPUT_RANK = 4
    #: Largest per-token input rank; see the module docstring.
    MAX_INPUT_RANK = 2

    #: The checkpoint version ``Module`` records and ``Module.from_checkpoint`` checks.
    __model_checkpoint_version__ = "0.26.0"
    #: torch's state-dict version of the module (``nn.Module._version``, recorded in
    #: every state dict's metadata), so a state dict of another version is refused on
    #: load (:func:`_refuse_other_state_dict_version`).
    _version = 26

    #: The knobs the forward pass reads (the docstring), checked on every assignment as
    #: the constructor checks them, and overridable in ``Module.from_checkpoint``.
    n_boundary_tokens = _checked_knob(
        "n_boundary_tokens",
        _token_count,
        "The interior task's boundary tokens per case.",
        _BOUNDARY_TOKENS,
        "n_boundary_tokens is the interior task's budget of boundary tokens; a surface "
        "task (interior=False) reads every boundary cell it is given and samples "
        "none, so it takes the default ({default}); got {value!r}",
    )
    tree_read_theta = _checked_knob(
        "tree_read_theta",
        lambda name, value: _real_knob(name, value, positive=False),
        "The boundary read's Barnes-Hut opening angle.",
        TREE_READ_THETA,
        _READ_KNOB_ON_SURFACE,
    )
    query_chunk_pairs = _checked_knob(
        "query_chunk_pairs",
        _chunk_pairs_knob,
        "The most walk pairs a chunk of prediction points reads in forward, or 'auto' (from the device's memory).",
        _QUERY_CHUNK_PAIRS,
        _READ_KNOB_ON_SURFACE,
    )
    _overridable_args = {"n_boundary_tokens", "tree_read_theta", "query_chunk_pairs"}

    def __init__(
        self,
        *,
        output_schema: FieldSchemaLike,
        boundary_schemas: Mapping[str, FieldSchemaLike],
        global_schema: FieldSchemaLike | None = None,
        interior: bool = False,
        n_boundary_tokens: int = _BOUNDARY_TOKENS,
        tree_read_theta: float = TREE_READ_THETA,
        tree_read_leaf_size: int = TREE_READ_LEAF_SIZE,
        query_chunk_pairs: int | Literal["auto"] = _QUERY_CHUNK_PAIRS,
        hidden: int = 512,
        n_layers: int = 12,
        n_slices: int = 128,
        mlp_ratio: int = MLP_RATIO,
        routing_temperature: float = ROUTING_TEMPERATURE,
        compile_blocks: bool = False,
        n_spatial_dims: int = 3,
        output_stats: Mapping[str, Mapping] | None = None,
        prior_schema: FieldSchemaLike | None = None,
        prior_residual: Mapping[str, str] | None = None,
        prior_affine: Sequence[str] | None = None,
    ) -> None:
        super().__init__(meta=self.MetaData())
        ### compile_blocks (the docstring): the blocks see only the (B, n_tokens, .)
        ### tensors; the mesh-facing forward, whose vertex count varies per case, stays eager.
        self.compile_blocks = bool(compile_blocks)
        self._block_forwards: list | None = None
        self._block_graphs: list | None = None
        ### The boundary sides whose blocks replayed the CUDA graphs (QueryChunks._check_in_time).
        self._graphed_sides = 0
        self._block_reads: list | None = None
        ### Filled once a block with an activation budget has run outside torch.compile
        ### with gradients on and the model has said so (_compile_block); a list, so
        ### that the blocks' wrappers hold it and not the model.
        self._budget_eager_warned: list = []
        ### Whether an interior forward pass of this model has logged its chunks (once).
        self._forward_chunks_logged = False
        ### The head's basis and coefficient count depend on the spatial dimension d
        ### (pseudovectors by the Levi-Civita construction), so d is a constructor
        ### argument and forward checks the points against it.
        self.n_spatial_dims = _integer_knob("n_spatial_dims", n_spatial_dims)
        if self.n_spatial_dims < 2:
            raise ValueError(f"n_spatial_dims must be at least 2, got {n_spatial_dims!r}")
        ### Every input and output is a named field of declared rank; the grammar
        ### is the mesh models' shared one (physicsnemo.mesh.fields), flattened to
        ### dotted names here. The ISLA-local keys of a field (units, defines, scale;
        ### _scales.py) are popped before the shared grammar parses it.
        output_schema, out_extras = split_scale_keys("output_schema", output_schema)
        self.output_schema = _declare(
            "output_schema",
            output_schema,
            max_rank=self.MAX_OUTPUT_RANK,
            allow_odd=True,
        )
        if not self.output_schema:
            raise ValueError("output_schema must declare at least one field")
        ### The boundary conditions by name, in canonical (sorted) order, each with the
        ### per-cell fields it alone carries (an empty schema is a condition without
        ### fields, a no-slip wall).
        if not isinstance(boundary_schemas, Mapping) or not boundary_schemas:
            raise ValueError(
                "boundary_schemas must be a non-empty mapping of boundary-condition name to "
                f"field schema; got {boundary_schemas!r}"
            )
        for name in boundary_schemas:
            if not isinstance(name, str) or not name or "." in name:
                raise ValueError(
                    f"boundary_schemas: a condition name is a non-empty string without '.'; got {name!r}"
                )
            ### A name keys the conditions' nn.ModuleDict, so it cannot be one of its
            ### attributes ("keys", "update", "training", ...).
            if hasattr(nn.ModuleDict(), name):
                raise ValueError(
                    f"boundary_schemas: the condition name {name!r} is an attribute of nn.ModuleDict, "
                    "which holds the conditions' parameters; choose another name"
                )
        split = {
            name: split_scale_keys(f"boundary_schemas[{name!r}]", boundary_schemas[name])
            for name in sorted(boundary_schemas)
        }
        b_extras = {name: extras for name, (_, extras) in split.items()}
        self.boundary_schemas = {
            name: _declare(
                f"boundary_schemas[{name!r}]",
                spec,
                max_rank=self.MAX_INPUT_RANK,
                allow_odd=False,
            )
            for name, (spec, _) in split.items()
        }
        global_schema, g_extras = split_scale_keys("global_schema", global_schema)
        self.global_schema = _declare(
            "global_schema", global_schema, max_rank=1, allow_odd=False
        )
        ### The opt-in scales (module docstring, *Scales*), checked against the schemas.
        sc = parse_scales(
            out_extras, b_extras, g_extras, output_stats, self.output_schema, self.boundary_schemas, self.global_schema
        )
        self._output_units, self._output_scale = sc.output_units, sc.output_scale
        self._global_units, self._global_scale = sc.global_units, sc.global_scale
        self._boundary_units, self._boundary_scale = sc.boundary_units, sc.boundary_scale
        self._boundary_sources, self._global_sources = sc.boundary_sources, sc.global_sources
        self._defined_values, self._rms_scale = sc.defined_values, sc.rms_scale
        self.output_stats, self._scaled, self._fp32_head = sc.output_stats, sc.scaled, sc.fp32_head
        ### The task structure: a surface task predicts at the cells of the boundaries
        ### forward names and has no prediction-point parameters; an interior task
        ### predicts at prediction points that enter the encoder as tokens, passive
        ### readers of the boundary (the query-independent form).
        self.interior = bool(interior)
        if self.interior and self.n_spatial_dims not in (2, 3):
            raise NotImplementedError(
                "the interior task's built-in geometry (the exact distance to the boundary "
                f"surface) is implemented in two and three dimensions; got n_spatial_dims={self.n_spatial_dims}"
            )
        self.n_boundary_tokens = n_boundary_tokens
        ### The tunable knobs (the docstring). The boundary read's are the interior
        ### task's, so a surface task takes their defaults, as it does n_boundary_tokens'.
        self.tree_read_theta = tree_read_theta
        self.tree_read_leaf_size = _integer_knob("tree_read_leaf_size", tree_read_leaf_size)
        self.query_chunk_pairs = query_chunk_pairs
        self.mlp_ratio = _integer_knob("mlp_ratio", mlp_ratio)
        self.routing_temperature = _real_knob("routing_temperature", routing_temperature, positive=True)
        if not self.interior and self.tree_read_leaf_size != TREE_READ_LEAF_SIZE:
            raise ValueError(
                _READ_KNOB_ON_SURFACE.format(
                    name="tree_read_leaf_size", default=TREE_READ_LEAF_SIZE, value=self.tree_read_leaf_size
                )
            )
        ### Checkpoints store the constructor arguments as JSON. Recording the parsed
        ### schemas (a FieldSchema is a dict), merged with their ISLA-local keys, keeps
        ### the metadata JSON-safe whatever container the caller passed (a Hydra
        ### DictConfig, for instance).
        self._args["__args__"]["output_schema"] = merged(self.output_schema, out_extras) or None
        self._args["__args__"]["global_schema"] = merged(self.global_schema, g_extras) or None
        self._args["__args__"]["boundary_schemas"] = {
            name: merged(schema, b_extras[name]) for name, schema in self.boundary_schemas.items()
        }
        self._args["__args__"]["output_stats"] = self.output_stats
        ### The global DIRECTIONS (rank 1) and SCALARS (rank 0; module docstring,
        ### *Global inputs*). With rank-1 boundary sources the derived direction g is
        ### the last direction; a rank-0 global that defines a scale is consumed, not
        ### appended.
        self._global_vector_names = [
            n for n, s in self.global_schema.items() if s.rank == 1
        ]
        self._global_scalar_names = [
            n for n, s in self.global_schema.items() if s.rank == 0 and n not in self._defined_values.values()
        ]
        self._n_global_vectors = K = len(self._global_vector_names) + bool(self._boundary_sources)
        self._n_global_scalars = len(self._global_scalar_names)
        ### Each kind's columns in schema order (cached layouts, see _global_fields).
        self._global_vector_layout = _schema_layout({k: (self.n_spatial_dims,) for k in self._global_vector_names})
        self._global_scalar_layout = _schema_layout({k: () for k in self._global_scalar_names})
        ### The execution choices (module docstring, *Kernels*), resolved at the first
        ### forward pass (_resolve_geo_kernel, _resolve_geometry_kernel); reference_kernels
        ### sets them.
        self._geo_kernel = "auto"
        self._geometry_kernel = "auto"
        ### How much of their default saved activations the compiled blocks
        ### (compile_blocks) keep for the backward pass: below 1, torch.compile's
        ### partitioner recomputes the cheapest of them in the backward pass instead
        ### (torch.autograd.graph.region_activation_memory_budget). Read when the blocks
        ### are first compiled.
        self.block_activation_budget = 1.0
        self.hidden = _integer_knob("hidden", hidden)
        self.n_layers = _integer_knob("n_layers", n_layers)
        self.n_slices = _integer_knob("n_slices", n_slices)
        ### Each boundary condition's fields, each set with its own invariant layout
        ### (_InputSet). A condition's block vectors and tensors reach the slice
        ### layers through its own linear maps onto shared channels, as many as the
        ### widest condition has (_BoundaryCondition); every token carries them
        ### (zeros for the prediction points), so one geometry region serves every token.
        n_frame = 1 + K  # {n_hat, g_1..g_K}
        inputs = {
            name: _InputSet(schema, n_frame, dim=self.n_spatial_dims)
            for name, schema in self.boundary_schemas.items()
        }
        self._n_boundary_vecs = max(i.n_block_vecs for i in inputs.values())
        self._n_boundary_tens = max(i.n_block_tens for i in inputs.values())
        ### A condition's seed: [1, n.g_k (the K origin-free scalars of {n, g_k};
        ### positions enter through the anchors), its fields' invariants, the global
        ### scalars], mapped to the token width by its own input layer and then by the
        ### shared GELU and linear layer (embed). A boundary token carries its seed in
        ### its condition's columns of one block layout over every declared condition,
        ### zeros elsewhere, so one product with the concatenated input layers encodes
        ### a mixed set of tokens whose conditions the in-model draw decides, and every
        ### condition's parameters take part in every pass (DDP), present or not.
        self.boundary_conditions = nn.ModuleDict(
            {
                name: _BoundaryCondition(
                    inp,
                    K + inp.n_features + self._n_global_scalars,
                    hidden,
                    self._n_boundary_vecs,
                    self._n_boundary_tens,
                )
                for name, inp in inputs.items()
            }
        )
        self.boundary_names = tuple(self.boundary_schemas)
        self._condition_index = {name: i for i, name in enumerate(self.boundary_names)}
        self._seed_columns = self._offsets(c.seed.in_features for c in self.boundary_conditions.values())
        self._vec_columns = self._offsets(i.n_block_vecs for i in inputs.values())
        self._tens_columns = self._offsets(i.n_block_tens for i in inputs.values())
        self.embed = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(
            _SliceBlock(
                hidden,
                n_slices,
                n_global_vectors=K,
                n_block_vecs=self._n_boundary_vecs,
                n_block_tens=self._n_boundary_tens,
                routing_temperature=self.routing_temperature,
                mlp_ratio=self.mlp_ratio,
            )
            for _ in range(n_layers)
        )
        ### Head frame: per-point soft slice anchor for the radial basis vector.
        ### Built only when an output of rank >= 1 reads the token basis: a
        ### scalar-only model never touches the radial direction, and a parameter
        ### that receives no gradient stops DDP at the second step.
        self._needs_frame = any(spec.rank >= 1 for spec in self.output_schema.values())
        self.frame_assign = (
            _RoutingLogits(hidden, n_slices, self.routing_temperature) if self._needs_frame else None
        )
        self.norm_out = nn.LayerNorm(hidden)
        ### One linear head emits every output's invariant coefficients, which are
        ### contracted with the token's basis vectors (_OutputLayout, _assemble_output;
        ### module docstring, *Outputs*). True vectors: g_1..g_K, n, rhat,
        ### e_th(rhat, n), e_th(rhat, g_k), so m = 2K+3. Pseudovectors: p = K + 2 in
        ### two dimensions, C(K+2, 2) in three; for d >= 4, odd-parity outputs are
        ### refused (a pseudovector needs d - 1 vectors). For K = 1 in 3-D and outputs {scalar: 0, vector: 1} the head
        ### has width 1 + 5.
        self._n_true_basis = 3 + 2 * K
        odd_scalars = [n for n, sp in self.output_schema.items() if sp.rank == 0 and sp.parity == "odd"]
        if odd_scalars:
            raise NotImplementedError(
                f"odd-parity rank-0 outputs {odd_scalars!r}: pseudoscalar outputs are not implemented"
            )
        if self.n_spatial_dims == 3:
            self._n_pseudo_basis = (K + 2) * (K + 1) // 2
        elif self.n_spatial_dims == 2:
            self._n_pseudo_basis = K + 2
        else:
            self._n_pseudo_basis = 0
            odd = [n for n, sp in self.output_schema.items() if sp.parity == "odd"]
            if odd:
                raise NotImplementedError(
                    f"odd-parity outputs {odd!r} in n_spatial_dims={self.n_spatial_dims}: a pseudovector needs "
                    f"{self.n_spatial_dims - 1} vectors (the Levi-Civita construction); only two and "
                    "three dimensions are implemented"
                )
        self._output_layouts = {
            name: _OutputLayout(spec, self._n_true_basis, self._n_pseudo_basis, self.n_spatial_dims)
            for name, spec in self.output_schema.items()
        }
        self._n_head_coeffs = sum(
            layout.n_coeffs for layout in self._output_layouts.values()
        )
        ### The head's columns field by field in schema order, unpacked into the
        ### output fields' coefficients (a rank-0 field is its one coefficient).
        self._coeff_layout = _schema_layout(
            {n: (lay.n_coeffs,) if lay.spec.rank else () for n, lay in self._output_layouts.items()}
        )
        ### Each layout's coefficient index as a (non-persistent) buffer, so it
        ### follows the model's device instead of being copied there every pass.
        for i, layout in enumerate(self._output_layouts.values()):
            if layout.index is not None:
                self.register_buffer(f"_output_index_{i}", layout.index, persistent=False)
        self.head = nn.Linear(hidden, self._n_head_coeffs)
        ### Prediction-point tokens (interior=True): the same {n_q, g_k} invariant seeds
        ### as the boundary tokens, through the parameters of _QueryTokens; passive (the
        ### query-independent form). Registered after the boundary side, so its
        ### parameter order is a surface model's. A surface model has none of them, so
        ### every parameter it owns takes part in every forward pass.
        self._n_query_features = 2  # the built-in distance channels
        self.qt = (
            _QueryTokens(hidden, K + self._n_global_scalars + self._n_query_features)
            if self.interior
            else None
        )
        ### The interior task's boundary read (_tree_read.py): after every block the
        ### prediction points read every boundary cell through a Barnes-Hut forest.
        ### Registered after the blocks, the head and the prediction-point tokens, so
        ### those keep their places.
        ### _tree_read_kernel names the read's implementation, as _geo_kernel does the
        ### geometry region's: "reference" (the kernel term a matmul read by
        ### _segment_softmax.py) or "auto", where the read (_fused_read.py: the kernel
        ### term computed inside the read, nothing per pair kept but the basis) takes
        ### its fast path where its requirements hold. reference_kernels sets it.
        self._tree_read_kernel = "auto"
        self.kernel_basis = None
        self.kernel_reads = None
        if self.interior:
            if self._n_boundary_tens:
                raise NotImplementedError(
                    "the interior task (interior=True) with rank-2 boundary inputs "
                    "(the boundary read's pair contractions are not implemented)"
                )
            n_geo = kernel_geo_width(K, self._n_boundary_vecs)
            self.kernel_basis = _KernelBasis(n_geo)
            self.kernel_reads = nn.ModuleList(_TreeKernelRead(hidden) for _ in range(n_layers))
        ### Per-condition quadrature (module docstring): with more than one declared
        ### condition, the learned log shares beta_k (canonical order; zeros, no RNG
        ### draw). Held by a submodule registered after every other parameter but the
        ### carried vectors' and the gain's matrices (built last, below), so every other
        ### parameter keeps its place. One declared condition has none: its shift is a
        ### constant, which cancels in every softmax over the tokens.
        self.condition_log_shares = None
        if len(self.boundary_names) > 1:
            self.condition_log_shares = nn.Module()
            self.condition_log_shares.beta = nn.Parameter(torch.zeros(len(self.boundary_names)))
        ### A state dict of another version fails with its version named on every
        ### loading path, not with a list of missing and unexpected keys.
        self.register_load_state_dict_pre_hook(_refuse_other_state_dict_version)
        ### The weights follow the schemas' declaration order, so a state dict records it
        ### and loads only where the fields it shares with the model keep their places.
        self.register_state_dict_post_hook(_record_field_order)
        self.register_load_state_dict_pre_hook(_refuse_reordered_fields)
        ### The carried vectors' and the gain's matrices are built here, after every
        ### other module: they are the state dict's last entries and the last to draw
        ### from the RNG, so every other parameter keeps its place and initial value.
        ### The carried vectors (the docstring): per head of the last block's boundary
        ### read, the point's offset from the mean source position, the mean normal and
        ### the P' mean vector channels, for the even-parity rank-1 outputs alone. Their
        ### coefficients, output by output in schema order, come from their own matrix,
        ### zero at construction: the head keeps its width (and so its optimizer step).
        ### Without such an output the read carries nothing.
        self._carried_outputs = tuple(n for n, s in self.output_schema.items() if s.rank == 1 and s.parity == "even")
        self._n_carried = 0
        if self.interior and self._carried_outputs:
            self._n_carried = KERNEL_READ_HEADS * (2 + self._n_boundary_vecs)
        self.head_read_carried = None
        if self._n_carried:
            n_coeffs = len(self._carried_outputs) * self._n_carried
            self.head_read_carried = nn.Linear(hidden, n_coeffs, bias=False)
            nn.init.zeros_(self.head_read_carried.weight)
        ### The output gain (the docstring): one log-gain per output field, from its own
        ### matrix, zero at construction (a gain of one).
        self.head_log_gain = nn.Linear(hidden, len(self.output_schema), bias=False)
        nn.init.zeros_(self.head_log_gain.weight)
        ### The prior fields and their matrices (the docstring), built last.
        self._init_priors(prior_schema, prior_residual, prior_affine, sc, hidden)
        ### The trailing widths k of the per-token tensors: every small width (the
        ### input features, frames and vector stacks) and every layer's (see
        ### _hint_token_axis).
        self._token_widths = tuple(
            sorted(
                set(range(1, max(32, self._seed_columns[-1]) + 1))
                | {n_slices}
                | {f for m in self.modules() if isinstance(m, nn.Linear) for f in (m.in_features, m.out_features)}
                | {m.normalized_shape[-1] for m in self.modules() if isinstance(m, nn.LayerNorm)}
            )
        )

    def _init_priors(self, prior_schema, residual, affine, sc, hidden: int) -> None:
        r"""The prior fields (the docstring, ``prior_schema``): the parsed schema, its
        units, the residual and affine outputs, and the affine's matrix, zero at
        construction and made without a draw of any RNG."""
        schema, extras = split_scale_keys("prior_schema", prior_schema)
        self.prior_schema = _declare("prior_schema", schema, max_rank=1, allow_odd=False)
        if residual is not None and not isinstance(residual, Mapping):
            raise TypeError(f"prior_residual must be a mapping of output name to prior name; got {residual!r}")
        self.prior_residual = {str(k): str(v) for k, v in (residual or {}).items()}
        if isinstance(affine, str) or (affine is not None and not isinstance(affine, Sequence)):
            raise TypeError(f"prior_affine must be a sequence of output names; got {affine!r}")
        self.prior_affine = [str(n) for n in (affine or ())]
        repeated = sorted({n for n in self.prior_affine if self.prior_affine.count(n) > 1})
        if repeated:
            raise ValueError(f"prior_affine names {repeated!r} more than once; it takes one gain per output")
        self._args["__args__"]["prior_schema"] = merged(self.prior_schema, extras) or None
        self._args["__args__"]["prior_residual"] = self.prior_residual or None
        self._args["__args__"]["prior_affine"] = self.prior_affine or None
        self.prior_affine_head = None
        self._prior_units: dict = {}
        for out in self.prior_affine:
            if out not in self.prior_residual:
                raise ValueError(
                    f"prior_affine names {out!r}, which is not an output of prior_residual "
                    f"{list(self.prior_residual)!r}"
                )
        if not self.prior_schema:
            if self.prior_residual:
                raise ValueError("prior_residual names prior fields, and prior_schema declares none")
            return
        declared = {LENGTH, *sc.defined_values, *([sc.rms_scale] if sc.rms_scale else [])}
        for name, e in extras.items():
            if DEFINES in e:
                raise ValueError(f"prior_schema[{name!r}]: a prior field cannot define a scale")
            if "scale" in e:
                raise ValueError(f"prior_schema[{name!r}]: a prior is read in physical units, so it takes no scale")
            undefined = sorted(set(e.get("units", {})) - declared)
            if undefined:
                raise ValueError(
                    f"prior_schema[{name!r}]: units name {undefined!r}, which no field defines; the scales are "
                    f"{sorted(declared)!r}"
                )
        self._prior_units = {n: e["units"] for n, e in extras.items() if e.get("units")}
        if self._prior_units and not self._scaled:
            raise ValueError("prior_schema declares units, and this model declares no scale to read them")
        for out, prior in self.prior_residual.items():
            if out not in self.output_schema or prior not in self.prior_schema:
                raise ValueError(
                    f"prior_residual[{out!r}] = {prior!r}: name a declared output and a declared prior; outputs "
                    f"{list(self.output_schema)!r}, priors {list(self.prior_schema)!r}"
                )
            o, p = self.output_schema[out], self.prior_schema[prior]
            if o.rank != p.rank or o.parity != p.parity:
                raise ValueError(f"prior_residual[{out!r}]: the output and the prior {prior!r} differ in rank or parity")
            if self._output_units.get(out) != self._prior_units.get(prior):
                raise ValueError(
                    f"prior_residual[{out!r}]: the output's units {self._output_units.get(out)!r} are not the "
                    f"prior {prior!r}'s {self._prior_units.get(prior)!r}"
                )
        unused = [n for n in self.prior_schema if n not in self.prior_residual.values()]
        if unused:
            raise ValueError(f"prior_schema declares {unused!r}, the prior of no output of prior_residual (its only use)")
        ### prior_affine: a gain per output, made without a draw of any RNG (skip_init) and zeroed.
        if self.prior_affine:
            self.prior_affine_head = nn.utils.skip_init(
                nn.Linear, hidden, len(self.prior_affine), device=torch.get_default_device()
            )
            nn.init.zeros_(self.prior_affine_head.weight)
            nn.init.zeros_(self.prior_affine_head.bias)

    def _prior_values(self, data: TensorDict, dtype: torch.dtype) -> TensorDict:
        r"""The prior fields of ``data`` (point or cell data) in ``dtype``, as given
        (physical units) and detached, a TensorDict keyed by the fields' names."""
        return data.select(*(FieldSchema.key(n) for n in self.prior_schema)).apply(lambda t: t.detach().to(dtype))

    @staticmethod
    def _offsets(widths) -> tuple[int, ...]:
        r"""The column offsets of consecutive blocks of the given ``widths``, one block
        per declared condition in canonical order: ``(0, w_0, w_0 + w_1, ..., total)``."""
        out = [0]
        for w in widths:
            out.append(out[-1] + int(w))
        return tuple(out)

    @staticmethod
    def _dots(x, g_hat):
        r"""x (B, N, d) against the K unit global directions g_hat (B, N, K, d) -> (B, N, K)
        (:func:`~physicsnemo.experimental.models.isla._inputs._contract_vectors`)."""
        return _contract_vectors(x[:, :, None], g_hat)[:, :, 0]

    @staticmethod
    def _in_block(x, cols: tuple[int, ...], i: int, dim: int):
        r"""``x`` placed in block ``i`` of the block layout ``cols`` along ``dim``
        (zeros in every other block)."""
        b, n = x.shape[:2]
        before = x.new_zeros(b, n, cols[i], *x.shape[dim + 1 :])
        after = x.new_zeros(b, n, cols[-1] - cols[i + 1], *x.shape[dim + 1 :])
        return torch.cat([before, x, after], dim)

    def _condition_tokens(
        self, name: str, points, normals, measure, fields: TensorDict, g_unit, g_scalars
    ) -> TensorDict:
        r"""One condition's boundary tokens over ``(B, n)``: their ``points``,
        ``normals`` and ``measure`` and, in the block layout
        over every declared condition (zeros in the other conditions' columns), the
        ``seed`` ``[1, n.g_k, the fields' invariants, global scalars]`` and the
        condition's block vectors ``vecs`` and rank-2 tensors ``tens`` (when any
        condition has them). ``fields`` holds the condition's declared fields over
        ``(B, n)``; ``g_unit`` ``(B, K, d)`` and ``g_scalars`` ``(B, S)`` or ``None``
        are the case's global inputs (:meth:`_global_fields`)."""
        i = self._condition_index[name]
        inputs = self.boundary_conditions[name].inputs
        b, n, d = points.shape
        n_hat = normals / normals.norm(dim=-1, keepdim=True).clamp_min(_EPS)
        g_hat = g_unit[:, None].expand(b, n, -1, d).to(points.dtype)
        seed = [points.new_ones(b, n, 1), self._dots(n_hat, g_hat)]
        if inputs:
            feat, vecs, tens = inputs.features(fields, torch.cat([n_hat[:, :, None], g_hat], dim=2))
            seed.append(feat)
        if g_scalars is not None:
            seed.append(g_scalars[:, None, :].expand(b, n, -1).to(points.dtype))
        tokens = TensorDict(
            points=points,
            normals=normals,
            seed=self._in_block(torch.cat(seed, -1), self._seed_columns, i, 2),
            batch_size=[b, n],
        )
        tokens["measure"] = measure
        if self._vec_columns[-1]:
            if not inputs.n_block_vecs:
                vecs = points.new_zeros(b, n, 0, d)
            tokens["vecs"] = self._in_block(vecs, self._vec_columns, i, 2)
        if self._tens_columns[-1]:
            if not inputs.n_block_tens:
                tens = points.new_zeros(b, n, 0, d, d)
            tokens["tens"] = self._in_block(tens, self._tens_columns, i, 2)
        return tokens

    def _boundary_channels(self, boundary: TensorDict):
        r"""The boundary tokens' initial state and their shared vector and tensor
        channels: the block layout's seed through the conditions' concatenated input
        layers and the shared GELU and linear layer, and each condition's block
        vectors and tensors through its linear maps (``None`` where the model has
        none). Every declared condition's parameters enter the products."""
        conditions = list(self.boundary_conditions.values())
        weight = torch.cat([c.seed.weight for c in conditions], dim=1)
        h = self.embed(torch.nn.functional.linear(boundary["seed"], weight))
        vecs = tens = None
        with torch.autocast(h.device.type, enabled=False):
            if self._vec_columns[-1]:
                maps = [c.vector_map for c in conditions if c.vector_map is not None]
                m = torch.cat(maps, dim=1).to(boundary["vecs"].dtype)
                vecs = torch.einsum("vp,bnpi->bnvi", m, boundary["vecs"])
            if self._tens_columns[-1]:
                maps = [c.tensor_map for c in conditions if c.tensor_map is not None]
                m = torch.cat(maps, dim=1).to(boundary["tens"].dtype)
                tens = torch.einsum("vp,bnpij->bnvij", m, boundary["tens"])
        return h, vecs, tens

    def _block_extras(self, b_vecs, b_tens, b: int, n: int, like) -> dict:
        r"""The block-level stacks of one token class, as its token fields: the
        boundary channels ``vecs`` (B, N, P', d) and ``tens`` (B, N, Q, d, d);
        zeros for the prediction points, which carry none, and neither when no
        token carries one."""
        if not (self._n_boundary_vecs or self._n_boundary_tens):
            return {}
        d = self.n_spatial_dims
        if b_vecs is None:
            b_vecs = like.new_zeros(b, n, self._n_boundary_vecs, d)
        if b_tens is None:
            b_tens = like.new_zeros(b, n, self._n_boundary_tens, d, d)
        return {"vecs": b_vecs, "tens": b_tens}

    def _kernel_choice(self, name: str) -> str:
        r"""The execution-choice attribute ``name`` (``_geo_kernel``, ``_geometry_kernel`` or
        ``_tree_read_kernel``), a ValueError naming it unless it is one of its values
        (:data:`_KERNEL_CHOICES`)."""
        value, choices = getattr(self, name), _KERNEL_CHOICES[name]
        if value not in choices:
            raise ValueError(f"{name} must be one of {choices!r}, not {value!r}")
        return value

    @property
    def reference_kernels(self) -> bool:
        r"""Whether every region runs its reference path; ``False`` by default.

        Under ``False`` the geometry region of every slice layer, the search of the
        prediction points' boundary geometry and the interior task's tree read run
        their fast kernels where their requirements hold (CUDA and Triton among
        them), and their reference paths otherwise, and in prediction under CUDA
        autocast the slice blocks' MLPs fuse their first product and GELU. ``True``
        runs every one on its reference path: the eager geometry region, the
        reference search, the reference tree read and the MLPs' modules. Both
        compute the same outputs up to summation order and rounding (module
        docstring, *Kernels*). The read's forest build and walk run Warp
        either way, and their torch references only where Warp cannot build them
        (the reference build's trees agree with Warp's up to near-ties). A checkpoint does not store this
        execution choice, and a loaded model starts at ``False``. Second-order
        gradients need ``True``: the fast kernels' backward passes are first order,
        and one that runs under ``create_graph=True`` raises. In the
        boundary's vertices or measures they also need ``tree_read_theta = 0``:
        above 0 the gradients that the read's clusters take from their cells
        are first order on every path, and a second ``backward()`` through
        them raises too.

        Returns
        -------
        bool
            ``True`` when every region is set to its reference path.
        """
        regions = all(getattr(self, name) == path for name, path in _REFERENCE_KERNELS.items())
        return regions and not any(block.fuse_gelu for block in self.blocks)

    @reference_kernels.setter
    def reference_kernels(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(f"reference_kernels must be True or False, not {value!r}")
        for name, path in _REFERENCE_KERNELS.items():
            setattr(self, name, path if value else "auto")
        for block in self.blocks:
            block.fuse_gelu = not value

    @property
    def resolved_kernels(self) -> dict[str, str | None]:
        r"""The path each region resolved to at its last use, ``"fast"`` or
        ``"reference"``, for the ``"geometry region"``, the ``"tree read"`` and the
        ``"geometry search"``; ``None`` for a region before its first use, or one used
        only inside a :func:`torch.compile` trace. Read-only, a diagnostic: the names
        may change between versions. A call that the fused tree read does not take
        runs the reference read under ``"fast"``, and on CUDA warns; under
        ``"fast"`` the geometry search's facet normals take their reference where
        autograd records on their inputs.

        Returns
        -------
        dict[str, str | None]
            Each region's implementation name, or ``None``.
        """
        resolved = getattr(self, "_resolved_kernels", {})
        public = {"fused": "fast", "fast": "fast", "eager": "reference", "reference": "reference"}
        return {region: public.get(resolved.get(region)) for region in ("geometry region", "tree read", "geometry search")}

    def _resolved(self, region: str, chosen: str) -> str:
        r"""``chosen``, recorded as ``region``'s implementation (:attr:`resolved_kernels`)
        outside a traced region."""
        if not is_tracing():
            self.__dict__.setdefault("_resolved_kernels", {})[region] = chosen
        return chosen

    def _resolve_geo_kernel(self, points: torch.Tensor) -> str:
        r"""The geometry-kernel implementation this forward pass will use.

        ``"eager"`` or ``"fused"`` when the ``_geo_kernel`` attribute forces it;
        under the default (``"auto"``) the fused kernel where
        :meth:`_geo_kernel_unsupported` finds no reason against it, else the eager
        region. The decision is cached per device, autocast dtype and parameter
        dtype, and logged once; on CUDA the eager region is a warning with its reason
        (:class:`~physicsnemo.experimental.models.isla.ISLAReferencePathWarning`).
        """
        if self._kernel_choice("_geo_kernel") != "auto":
            return self._resolved("geometry region", self._geo_kernel)
        dev = points.device.type
        amp = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else None
        key = (dev, points.device.index, amp, self.head.weight.dtype, _fallback.enabled("fused geometry region"))
        cached = getattr(self, "_geo_kernel_cache", None)
        if cached is not None and cached[0] == key:
            return self._resolved("geometry region", cached[1])
        reason = self._geo_kernel_unsupported(points, amp)
        chosen = "eager" if reason else "fused"
        if is_tracing():
            ### Inside a traced region: no cache write and no logging (a logger
            ### call breaks fullgraph=True, a module write adds a recompile guard).
            return chosen
        self._geo_kernel_cache = (key, chosen)
        logger.info("ISLA geometry region resolved to %r on %s (%s)", chosen, points.device, reason or "supported")
        if points.is_cuda and reason:
            _fallback.not_taken(f"ISLA: the fused geometry kernel does not take this forward pass ({reason}); running the eager region.")
        return self._resolved("geometry region", chosen)

    def _geo_kernel_unsupported(self, points: torch.Tensor, amp: torch.dtype | None) -> str | None:
        r"""Why the fused geometry kernel cannot run this forward pass, ``None`` when it
        can: it needs ``points`` on CUDA, Triton, CUDA autocast off or in bfloat16 (its
        only autocast dtype, and then float32 parameters: autocast leaves float64 ones
        as they are), at most three spatial dimensions, at most four per-point vectors
        (global directions, none counted as one, plus rank-1 token inputs), at most
        1024 slices and no rank-2 inputs. ``amp`` is the autocast dtype or ``None``."""
        from physicsnemo.experimental.models.isla._geo_kernel import (
            HAS_TRITON,
            MAX_DIRECTIONS,
            MAX_SLICES,
        )

        vectors = max(self._n_global_vectors, 1) + self._n_boundary_vecs
        reasons = (
            (not points.is_cuda, f"the points are on {points.device.type}, not CUDA"),
            (not HAS_TRITON, "Triton is not importable"),
            (not _fallback.enabled("fused geometry region"), "its kernels cannot be built here (it fell back)"),
            (amp not in (None, torch.bfloat16), f"{amp} autocast (the kernel's only autocast dtype is bfloat16)"),
            (amp is not None and self.head.weight.dtype == torch.float64, "float64 parameters under autocast"),
            (self.n_spatial_dims > 3, f"{self.n_spatial_dims} spatial dimensions (at most 3)"),
            (vectors > MAX_DIRECTIONS, f"{vectors} per-point vectors (at most {MAX_DIRECTIONS})"),
            (self.n_slices > MAX_SLICES, f"{self.n_slices} slices (at most {MAX_SLICES})"),
            (bool(self._n_boundary_tens), "rank-2 boundary inputs"),
        )
        return next((why for unsupported, why in reasons if unsupported), None)

    def _resolve_tree_read_kernel(self, points: torch.Tensor) -> str:
        r"""The interior task's boundary read implementation this forward pass will use.

        ``"reference"`` when the ``_tree_read_kernel`` attribute is ``"reference"``;
        under the default (``"auto"``) ``"fused"`` when ``points`` is on CUDA, not
        float64, Triton is importable and the fused read has not fallen back, else the
        reference read. Both compute the same read up to summation order. On CUDA the
        reference read sums its node means with atomics, so a float64 interior model on
        CUDA is not bitwise the same run to run. The decision is cached per device and
        dtype and logged once; on CUDA the reference read is a warning with its reason.
        """
        if self._kernel_choice("_tree_read_kernel") == "reference":
            return self._resolved("tree read", "reference")
        key = (points.device.type, points.device.index, points.dtype, _fallback.enabled("fused tree read"))
        cached = getattr(self, "_tree_read_kernel_cache", None)
        if cached is not None and cached[0] == key:
            return self._resolved("tree read", cached[1])
        reasons = (
            (not points.is_cuda, f"the points are on {points.device.type}, not CUDA"),
            (not _fused_read.HAS_TRITON, "Triton is not importable"),
            (not key[-1], "its kernels cannot be built here (it fell back)"),
            (points.dtype == torch.float64, "float64 points"),
        )
        reason = next((why for unsupported, why in reasons if unsupported), None)
        chosen = "reference" if reason else "fused"
        if is_tracing():
            return chosen
        self._tree_read_kernel_cache = (key, chosen)
        logger.info("ISLA tree read resolved to %r on %s (%s)", chosen, points.device, reason or "supported")
        if points.is_cuda and reason:
            _fallback.not_taken(f"ISLA: the fused tree read does not take this forward pass ({reason}); running the reference read.")
        return self._resolved("tree read", chosen)

    def _resolve_geometry_kernel(self, points: torch.Tensor) -> str:
        r"""The implementation of the boundary geometry's search this forward pass will
        use (``kernel`` of ``_geometry._closest_features``).

        ``"reference"`` or ``"fast"`` when the ``_geometry_kernel`` attribute forces it;
        under the default (``"auto"``) the fast search when ``points`` is on CUDA and
        Triton is importable (its weld and canonical-cell kernels), else the
        reference. The decision is cached per device and logged once; on CUDA the
        reference is a warning with its reason.
        """
        if self._kernel_choice("_geometry_kernel") != "auto":
            return self._resolved("geometry search", self._geometry_kernel)
        key = (points.device.type, points.device.index, _fallback.enabled("fast geometry search"))
        cached = getattr(self, "_geometry_kernel_cache", None)
        if cached is not None and cached[0] == key:
            return self._resolved("geometry search", cached[1])
        from physicsnemo.experimental.models.isla._geometry_fast import HAS_TRITON

        reasons = (
            (not points.is_cuda, f"the points are on {points.device.type}, not CUDA"),
            (not HAS_TRITON, "Triton is not importable"),
            (not key[-1], "its kernels cannot be built here (it fell back)"),
        )
        reason = next((why for unsupported, why in reasons if unsupported), None)
        chosen = "reference" if reason else "fast"
        if is_tracing():
            return chosen
        self._geometry_kernel_cache = (key, chosen)
        logger.info("ISLA boundary geometry search resolved to %r on %s (%s)", chosen, points.device, reason or "supported")
        if points.is_cuda and reason:
            _fallback.not_taken(f"ISLA: the fast geometry search does not take this forward pass ({reason}); running the reference search.")
        return self._resolved("geometry search", chosen)

    def __getstate__(self):
        r"""The state without the compiled blocks, which hold this model's blocks: a
        deep copy or an unpickled model compiles its own at its first forward."""
        state = super().__getstate__()
        state["_block_forwards"] = state["_block_graphs"] = state["_block_reads"] = None
        return state

    def _block_callables(self, graphs: bool = False):
        r"""The slice blocks as callables: the modules themselves, or their forwards
        under :func:`torch.compile` when ``compile_blocks`` is set (built once). With
        ``graphs`` (a boundary side of fixed shape that requires gradients on CUDA,
        :class:`QueryChunks`), the forwards replay CUDA graphs (:meth:`_compile_block`):
        each block's forward then has its backward to come, for which the graphs keep
        their outputs. Their backward leaves the gradient of a parameter that only the
        blocks read in the graphs' memory, which the next replay writes over, so they
        run only where no block parameter holds a gradient yet: a forward whose
        gradients accumulate into earlier ones (or into zeros) runs the blocks compiled
        without graphs."""
        if not self.compile_blocks or is_tracing():
            return self.blocks
        if graphs and all(p.grad is None for p in self.blocks.parameters()):
            if self._block_graphs is None:
                self._block_graphs = [self._compile_block(block.forward, graphs=True) for block in self.blocks]
            return self._block_graphs
        if self._block_forwards is None:
            self._block_forwards = [self._compile_block(block.forward) for block in self.blocks]
        return self._block_forwards

    def _reads_compiled(self) -> bool:
        r"""Whether the boundary reads run their projections compiled, and the head
        frame its routing logits (``compile_blocks`` outside a whole-model compile)."""
        return self.compile_blocks and not is_tracing()

    def _block_read_callables(self):
        r"""The slice blocks' passive reads (:meth:`_SliceBlock.read`), compiled as
        :meth:`_block_callables` compiles their forwards."""
        if not self.compile_blocks or is_tracing():
            return [block.read for block in self.blocks]
        if self._block_reads is None:
            self._block_reads = [self._compile_block(block.read) for block in self.blocks]
        return self._block_reads

    def _compile_block(self, fn, graphs: bool = False):
        r"""A block's forward or read under :func:`torch.compile` with the blocks'
        Inductor options and, when ``block_activation_budget`` is below 1, that
        activation memory budget for its graph. With ``graphs``, each call, and its
        backward, replays a CUDA graph (Inductor's cudagraph trees, as
        ``mode="reduce-overhead"``), recorded once per shape: the same kernels with one
        launch, where the host otherwise issues each kernel and runs the compiled
        graph's wrappers. The graphs fall back to the compiled blocks where torch
        cannot build them; a failed capture is an error of the run and raises."""
        budget = float(self.block_activation_budget)
        if not 0.0 < budget <= 1.0:
            raise ValueError(
                "block_activation_budget must be above 0 and at most 1; "
                f"got {self.block_activation_budget!r}"
            )
        ### The budget's context is a prototype API (looked up here, outside the trace):
        ### where torch lacks it, the blocks compile without it (:mod:`._fallback`).
        budget_region, eager = None, fn
        if budget < 1.0:
            budget_region = _fallback.run(
                "block activation budget", lambda: torch.autograd.graph.region_activation_memory_budget, lambda: None
            )
        if budget_region is not None:
            inner, warned = fn, self._budget_eager_warned

            def fn(*args, **kwargs):
                if not is_tracing():
                    ### Past Dynamo's recompile limit this frame runs eager, where the
                    ### budget's context raises and no partitioner saves anything:
                    ### say so once, when a backward pass can follow.
                    if torch.is_grad_enabled() and not warned:
                        warned.append(True)
                        logger.warning(
                            "ISLA: a block's %s runs outside torch.compile (Dynamo's recompile limit?), so"
                            " block_activation_budget=%s saves no memory there",
                            inner.__name__,
                            budget,
                        )
                    return inner(*args, **kwargs)
                with budget_region(budget):
                    return inner(*args, **kwargs)

            ### Dynamo counts a code object's graphs against its recompile limit, and
            ### every closure of one def shares its code object: the wrapper gets one
            ### copy per wrapped function (all blocks' forwards, all blocks' reads), as
            ### the blocks share the functions' own code objects without the budget.
            fn.__code__ = _BUDGET_CODES.setdefault(inner.__func__, fn.__code__.replace())
        ### Inductor's deterministic mode, so that every process compiles the same kernels.
        ### Without it Inductor pads a matmul and picks a reduction kernel's tiles by
        ### timings it takes on the device, and two processes get kernels that sum in
        ### different orders. As an option it holds in every compile of the block:
        ### TORCHINDUCTOR_DETERMINISTIC=1 holds in a process's first compiled frame only
        ### (torch 2.13: Dynamo restores torch.use_deterministic_algorithms after each
        ### frame, and that write resets Inductor's flag; pytorch/pytorch#198563, fixed
        ### upstream by #198572, after which the environment variable would hold too; the
        ### option still asks for the mode when no variable is set).
        ### Where this torch cannot compile a block (an option it does not know, a Dynamo or
        ### Inductor failure), the block runs eagerly (:func:`._fallback.compiled`).
        options = {**_block_compile_options(), "deterministic": True}
        compiled = _fallback.compiled("compiled slice blocks", fn, eager, options=options)
        ### Graphs fall back to the blocks compiled without them, with the mode's options
        ### looked up here, outside the trace, as ISLA.compile looks them up.
        graph_options = None
        if graphs and _fallback.enabled("compiled slice blocks"):
            graph_options = _fallback.run("CUDA graphs of the slice blocks", _graph_options, lambda: None)
        if graph_options is None:
            return compiled
        return _fallback.compiled("CUDA graphs of the slice blocks", fn, compiled, options={**options, **graph_options})

    def compile(self, *args, **kwargs) -> None:
        r"""Compile the whole model in place, as :meth:`torch.nn.Module.compile`, with
        Inductor's mix-order reduction off.

        **Use this, not** ``torch.compile(model)``. On torch 2.13 Inductor's
        default ``triton.mix_order_reduction`` (pytorch/pytorch#195845) makes the slice
        blocks compute a different function from the eager model wherever they run
        the eager geometry region (on CUDA wherever the fused geometry kernel cannot
        run, such as with rank-2 boundary inputs or float16 autocast, or with
        ``model.reference_kernels = True``), and nothing warns: the model cannot see
        the options it is compiled with.

        The arguments are those of :func:`torch.compile`. With the Inductor backend
        (named, or the default one when ``backend`` is absent or ``None``) a ``mode``
        is passed as its options (``torch._inductor.list_mode_options``) and the
        option is added to ``options`` unless they set it, as are the slice blocks'
        other Inductor options (a split-reduction threshold for compute capability
        10 and above under torch 2.13); another backend gets the arguments as given.
        Unlike ``compile_blocks``' compiles, the whole-model compile is not in
        Inductor's deterministic mode, so that a caller may ask it to autotune (a
        ``mode`` that tunes on the device, which deterministic mode would override):
        two processes can compile different kernels, so its outputs are not bitwise
        between processes. Pass ``options={"deterministic": True}`` for that.

        Parameters
        ----------
        *args, **kwargs
            The arguments of ``torch.compile``, handled as above.

        Returns
        -------
        None
            The model is compiled in place.
        """
        if args:
            raise TypeError("ISLA.compile takes torch.compile's keyword arguments")
        eager = self._call_impl

        def inductor_options():
            options = dict(kwargs)
            from torch._dynamo.backends.registry import get_default_backend

            if (options.get("backend") or get_default_backend()) == "inductor":
                from torch._inductor import list_mode_options

                mode = options.pop("mode", None)
                options["options"] = {
                    **(list_mode_options(mode) if mode else {}),
                    **_block_compile_options(),
                    **(options.get("options") or {}),
                }
            return options

        ### As nn.Module.compile, with torch.compile's reference, the eager model, wherever
        ### this torch cannot build the compiled one: the options' internal lookups here,
        ### then construction and every call (:func:`._fallback.compiled`).
        options = _fallback.run("whole-model compile", inductor_options, lambda: None)
        self._compiled_call_impl = eager if options is None else _fallback.compiled("whole-model compile", eager, **options)

    def _global_rows(self, data: TensorDict, like) -> TensorDict:
        r"""The declared global fields of ``data`` as one case's row, in ``like``'s
        dtype at their declared shapes."""
        rows = TensorDict(batch_size=[1])
        for name, spec in self.global_schema.items():
            shape, width = spec.shape(self.n_spatial_dims), spec.numel(self.n_spatial_dims)
            t = data.get(FieldSchema.key(name))
            if not is_tracing():
                if not isinstance(t, torch.Tensor) or t.numel() % width:
                    raise ValueError(
                        f"global_data[{name!r}]: expected {width} values per case, got "
                        f"{tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__}"
                    )
                if t.numel() != width:
                    raise ValueError(
                        f"global_data[{name!r}] gives {t.numel() // width} rows for a batch of 1"
                    )
            rows.set(FieldSchema.key(name), t.reshape(1, *shape).to(like.dtype))
        return rows

    def _global_fields(self, global_rows: TensorDict, like, scales: dict | None = None, g_dir=None):
        r"""The unit global directions (B, K, d) and the global scalars (B, S)
        (``None`` when none are declared) from the global fields over the batch
        (:meth:`_global_rows`), each kind's columns in schema order; with
        ``scales`` (:meth:`_case_scales`) the rank-0 globals divided by their
        units' scale, and the derived direction ``g_dir``, if any, appended to the
        directions."""
        if self._global_vector_names:
            gv = _pack(global_rows, self._global_vector_layout).unflatten(-1, (-1, self.n_spatial_dims))
            ### Each direction is normalized; the magnitude, if it means anything,
            ### is a rank-0 global input.
            ### (A floor of the dtype's smallest normal number: it guards a zero vector
            ### only, whatever the global's units.)
            g_unit = gv / gv.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(gv.dtype).tiny)  # (B, K, d)
        else:
            g_unit = like.new_zeros(global_rows.batch_size[0], 0, self.n_spatial_dims)
        g_scalars = _pack(global_rows, self._global_scalar_layout) if self._global_scalar_names else None
        if scales is None:
            return g_unit, g_scalars
        if self._global_units or self._global_scale:
            g_scalars = g_scalars / torch.stack(
                [
                    self._input_factor(self._global_units.get(n), self._global_scale.get(n), scales).to(like.dtype)
                    for n in self._global_scalar_names
                ]
            )
        if g_dir is not None:
            g_unit = torch.cat([g_unit, g_dir.to(g_unit.dtype).expand(g_unit.shape[0], 1, -1)], 1)
        return g_unit, g_scalars

    @staticmethod
    def _gauge(meshes, measures) -> torch.Tensor:
        r"""The length unit ``(1, 1, 1)`` of the given boundary meshes: the RMS pairwise
        distance of their piecewise-flat cells, each cell with its centroid, measure and
        own second moment (:func:`~physicsnemo.experimental.models.isla._scales.length_unit`,
        which :func:`~physicsnemo.experimental.models.isla.case_scales` shares)."""
        return length_unit(meshes, measures)

    def _case_scales(self, names, meshes, measures, global_rows: TensorDict, gauge, tests: list) -> tuple:
        r"""The case's scales in float64 from its full-resolution boundary and its
        globals, before the token draw, by name: ``L`` (the gauge), the scale the
        rank-1 fields define (the measure-weighted RMS magnitude pooled over the
        boundary sources, or the global source's magnitude) and each scale a rank-0
        global defines (its value); and apart from them, so that no scale's name
        can collide with it, the derived direction ``g`` ``(1, 1, d)`` (``None``
        unless the sources are boundary fields). An absent source is refused
        here, in eager mode and under torch.compile alike (it is structural); a zero
        source, sources whose mean vector cancels to within rounding
        (``_G_ROUNDING_UNITS``) or a non-positive value in eager mode, as flags on the
        device with their messages, appended to ``tests`` for :meth:`_case_inputs` to
        read. Under torch.compile these data-dependent checks are skipped (as every
        input check of ``forward`` is), so a compiled model reads such a case as NaN
        or inf."""
        check = not is_tracing()
        scales, g_dir = {"L": gauge.reshape(()).double()}, None
        if self._boundary_sources:
            present = dict(zip(names, zip(meshes, measures)))
            sources = [
                (present[c][0].cell_data.get(FieldSchema.key(n)), present[c][1])
                for c, n in self._boundary_sources
                if c in present
            ]
            s0, s2, s1 = rms_moments(sources)
            absent = (
                f"the sources {self._boundary_sources!r} of the scale {self._rms_scale!r} are absent from this "
                "case, have no cells or are zero everywhere: the scale is undefined"
            )
            if not isinstance(s0, torch.Tensor):
                raise ValueError(absent)
            norm = s1.norm()
            if check:
                ### g carries the sources' rounding divided by |s1| / sqrt(s0 s2) (at most 1,
                ### by Cauchy-Schwarz; no rescale of the measures, the lengths or the field
                ### changes it): refused below _G_ROUNDING_UNITS of their unit roundoff.
                u = max(torch.finfo(t.dtype).eps for pair in sources for t in pair)
                ratio = norm / (s0 * s2).sqrt()
                tests += [
                    ((s0 > 0) & (s2 > 0), lambda: absent),
                    (
                        ratio > _G_ROUNDING_UNITS * u,
                        lambda: f"the sources {self._boundary_sources!r} of the scale {self._rms_scale!r} cancel "
                        f"(|sum a v| is {ratio.item():.1e} of sqrt(sum a * sum a |v|^2), below "
                        f"{_G_ROUNDING_UNITS * u:.1e}): the direction g is undefined",
                    ),
                ]
            scales[self._rms_scale] = (s2 / s0).sqrt()
            g_dir = (s1 / norm)[None, None]
        elif self._global_sources:
            v = global_rows.get(FieldSchema.key(self._global_sources[0]))[0].double()
            scales[self._rms_scale] = v.norm()
            if check:
                tests.append(
                    (
                        scales[self._rms_scale] > 0,
                        lambda: f"the source {self._global_sources[0]!r} of the scale {self._rms_scale!r} is zero: "
                        "the scale is undefined",
                    )
                )
        for key, n in self._defined_values.items():
            scales[key] = global_rows.get(FieldSchema.key(n))[0].double().reshape(())
            if check:
                tests.append(
                    (
                        scales[key] > 0,
                        lambda key=key, n=n: f"the scale {key!r} ({n!r}) must be positive; got {scales[key].item()}",
                    )
                )
        return scales, g_dir

    @staticmethod
    def _input_factor(units, c, scales) -> torch.Tensor:
        r"""An input's divisor: its units' scale times its constant ``scale``."""
        factor = scale_factor(units, scales)
        if factor is None:
            factor = scales["L"].new_ones(())
        return factor if c is None else factor * c

    def _nondimensional(self, condition: str, fields: TensorDict, scales: dict | None) -> TensorDict:
        r"""A condition's declared fields, each divided by its units' scale and then by
        its constant ``scale``."""
        if scales is None:
            return fields
        units, cs = self._boundary_units.get(condition, {}), self._boundary_scale.get(condition, {})
        names = [n for n in self.boundary_schemas[condition] if n in units or n in cs]
        if not names:
            return fields
        fields = fields.clone(False)
        for name in names:
            key = FieldSchema.key(name)
            t = fields.get(key)
            fields.set(key, t / self._input_factor(units.get(name), cs.get(name), scales).to(t.dtype))
        return fields

    def _redimensionalize(
        self, fields: TensorDict, scales: dict | None, query: TensorDict | None = None, case: torch.Tensor | None = None
    ) -> TensorDict:
        r"""The outputs times their constant ``scale`` and their units' scale, then
        standardized by ``output_stats``, in the outputs' precision (the head's, see
        :meth:`_head`). With ``prior_residual``, the named outputs add the priors of
        the prediction points ``query`` in physical units, at least in float32, before
        ``output_stats``; with ``prior_affine``, those named take their prior times the
        case's gain, from ``case`` ``(B, n_affine)`` (:meth:`_case_affine`)."""
        j = 0
        for name, spec in self.output_schema.items():
            factor = scale_factor(self._output_units.get(name), scales) if scales is not None else None
            c = self._output_scale.get(name)
            stats = (self.output_stats or {}).get(name)
            prior = self.prior_residual.get(name) if query is not None else None
            if factor is None and c is None and stats is None and prior is None:
                continue
            key = FieldSchema.key(name)
            y = fields.get(key)
            if c is not None:
                y = y * c
            if factor is not None:
                y = y * factor.to(y.dtype)
            if prior is not None:
                base = query["prior"].get(FieldSchema.key(prior))
                if name in self.prior_affine:
                    ### a p, with a per case.
                    y = y.to(torch.promote_types(y.dtype, torch.float32))
                    a = case[:, j].to(y.dtype).reshape(-1, *(1,) * (y.dim() - 1))
                    y, j = y + a * base.to(y.device, y.dtype), j + 1
                else:
                    y = y.to(torch.promote_types(y.dtype, torch.float32)) + base.to(y.device)
            if stats is not None:
                y = (y - stats["mean"]) / stats["std"] if spec.rank == 0 else y / stats["std"]
            fields.set(key, y)
        return fields

    ### -----------------------------------------------------------------------
    ### The mesh API
    ### -----------------------------------------------------------------------

    def _check_fields(self, specs, data: TensorDict, n: int, label: str) -> None:
        r"""Every declared field is a leaf of ``data`` (by dotted name) with the
        shape its rank prescribes over ``n`` entities; extra leaves are ignored."""
        missing = _missing_fields(specs, data)
        if missing:
            raise ValueError(f"{label} is missing the declared fields {missing!r}")
        for name, spec in specs.items():
            t = data.get(FieldSchema.key(name))
            expected = (n, *spec.shape(self.n_spatial_dims))
            if tuple(t.shape) != expected:
                raise ValueError(
                    f"{label}[{name!r}]: expected shape {expected} (rank {spec.rank}), "
                    f"got {tuple(t.shape)}"
                )

    def _validate_meshes(self, boundary_meshes, prediction_points, prediction_boundaries) -> None:
        r"""Mesh-level checks for :meth:`forward`: dimensions, declared fields
        and the task structure (``interior``, where the outputs are)."""
        d = self.n_spatial_dims
        if not isinstance(boundary_meshes, Mapping) or not boundary_meshes:
            raise ValueError("boundary_meshes must be a non-empty mapping of name to Mesh")
        unknown = sorted(str(name) for name in boundary_meshes if name not in self.boundary_schemas)
        if unknown:
            raise ValueError(
                f"boundary_meshes names {unknown!r}, which are not declared boundary conditions; "
                f"this model declares {list(self.boundary_names)!r} (boundary_schemas)"
            )
        for name, mesh in boundary_meshes.items():
            if not isinstance(mesh, Mesh):
                raise TypeError(
                    f"boundary_meshes[{name!r}] must be a physicsnemo.mesh.Mesh, got "
                    f"{type(mesh).__name__}"
                )
            if mesh.n_spatial_dims != d:
                raise ValueError(
                    f"boundary_meshes[{name!r}] has {mesh.n_spatial_dims} spatial dimensions; "
                    f"this model has n_spatial_dims={d}"
                )
            if mesh.n_manifold_dims != d - 1:
                raise ValueError(
                    f"boundary_meshes[{name!r}]: the boundary of a {d}-dimensional domain is a "
                    f"Mesh[{d - 1}, {d}] (its cells carry the normals); got a "
                    f"Mesh[{mesh.n_manifold_dims}, {d}]"
                )
            self._check_dtype(mesh.points.dtype, f"boundary_meshes[{name!r}]")
            self._check_fields(
                self.boundary_schemas[name],
                mesh.cell_data,
                mesh.n_cells,
                f"boundary_meshes[{name!r}].cell_data",
            )
            if self.prior_schema and not self.interior and name in (prediction_boundaries or ()):
                label = f"boundary_meshes[{name!r}].cell_data (prior_schema)"
                self._check_fields(self.prior_schema, mesh.cell_data, mesh.n_cells, label)
        if prediction_points is None:
            if self.interior:
                raise ValueError(
                    "this model was built with interior=True and predicts at prediction "
                    "points; pass prediction_points (a point-cloud Mesh or an (N, n_spatial_dims) "
                    "tensor)"
                )
            self._validate_prediction_boundaries(prediction_boundaries, boundary_meshes)
            return
        if not self.interior:
            raise ValueError(
                "this model was built with interior=False (a surface task: predictions at "
                "the boundary cells), so prediction_points must be None; build with "
                "interior=True for an interior task"
            )
        if prediction_boundaries is not None:
            raise ValueError(
                "this model was built with interior=True and predicts at prediction_points, "
                "so prediction_boundaries must be None (a surface task names the boundaries "
                "it predicts on)"
            )
        self._validate_point_set(prediction_points, "prediction_points")
        if self.prior_schema:
            if not isinstance(prediction_points, Mesh):
                raise ValueError(
                    "this model reads prior fields (prior_schema) from prediction_points.point_data: pass "
                    "the points as a point-cloud Mesh that carries them"
                )
            self._check_fields(
                self.prior_schema, prediction_points.point_data, prediction_points.n_points, "prediction_points.point_data"
            )
        if not any(mesh.n_cells for mesh in boundary_meshes.values()):
            raise ValueError(
                "boundary_meshes have no cells: the interior task's prediction points "
                "measure their distance to the boundary surface"
            )

    def _validate_prediction_boundaries(self, names, boundary_meshes) -> None:
        r"""A surface task's prediction boundaries: a non-empty sequence of distinct
        names of given boundaries (not a bare string)."""
        if names is None:
            raise ValueError(
                "this model was built with interior=False (a surface task) and predicts at "
                "the cells of named boundaries; pass prediction_boundaries, the names of "
                f"the given boundaries that carry the outputs (given: {sorted(boundary_meshes)!r})"
            )
        if isinstance(names, str) or not isinstance(names, (list, tuple)) or not names:
            raise ValueError(
                "prediction_boundaries must be a non-empty list or tuple of boundary names; "
                f"got {names!r}"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"prediction_boundaries names a boundary twice: {list(names)!r}")
        absent = [n for n in names if n not in boundary_meshes]
        if absent:
            raise ValueError(
                f"prediction_boundaries names {absent!r}, which are not in boundary_meshes "
                f"({sorted(boundary_meshes)!r}); the outputs are predicted at given cells"
            )
        if not any(boundary_meshes[n].n_cells for n in names):
            raise ValueError(
                f"prediction_boundaries {list(names)!r} have no cells, so there is nothing to "
                "predict at: name at least one boundary with cells"
            )

    def _check_dtype(self, dtype: torch.dtype, label: str, promoted: bool = False) -> None:
        r"""An input's points in the parameters' dtype (autocast changes neither), or with
        ``promoted`` in any dtype that promotes to it (narrower points are promoted). The
        parameters are float32 or float64: reduced precision runs under autocast."""
        want = self.head.weight.dtype
        full = (torch.float32, torch.float64)
        if want not in full:
            raise ValueError(
                f"this model's parameters are {want}: ISLA computes in float32 or float64, so keep its "
                "parameters in one of them (model.float()) and run in reduced precision under torch.autocast"
            )
        if (torch.promote_types(dtype, want) if promoted else dtype) != want:
            slower = ", which on CUDA runs the slower reference boundary read" if self.interior and dtype == torch.float64 else ""
            model_cast = f" or the model (model.to({dtype}){slower})" if dtype in full else ""
            raise ValueError(
                f"{label} has {dtype} points and this model's parameters are {want}: "
                f"cast the input (.to({want})){model_cast}"
            )

    def _validate_point_set(self, pts, label: str) -> None:
        r"""An interior point set of at least one point: a point-cloud Mesh (its
        ``points``) or a bare ``(N, n_spatial_dims)`` tensor."""
        d = self.n_spatial_dims
        if isinstance(pts, Mesh):
            if pts.n_spatial_dims != d:
                raise ValueError(
                    f"{label} has {pts.n_spatial_dims} spatial "
                    f"dimensions; this model has n_spatial_dims={d}"
                )
        elif not isinstance(pts, torch.Tensor) or pts.ndim != 2 or pts.shape[-1] != d:
            raise ValueError(
                f"{label} must be a point-cloud Mesh or a tensor of shape (N, {d}); "
                f"got {tuple(pts.shape) if isinstance(pts, torch.Tensor) else type(pts).__name__}"
            )
        dtype = (pts.points if isinstance(pts, Mesh) else pts).dtype
        if not dtype.is_floating_point:
            raise TypeError(f"{label} must have a floating-point dtype; got {dtype}: cast the points")
        self._check_dtype(dtype, label, promoted=True)
        if (pts.n_points if isinstance(pts, Mesh) else pts.shape[0]) == 0:
            raise ValueError(f"{label} has no points; pass at least one")

    def _select_global_data(self, global_data, device) -> TensorDict:
        r"""The declared leaves of ``global_data`` as a TensorDict (extra leaves
        dropped, a missing one an error); this is also what the output Mesh carries."""
        if global_data is None:
            td = TensorDict({}, batch_size=[], device=device)
        elif isinstance(global_data, TensorDict):
            td = global_data
        elif isinstance(global_data, Mapping):
            ### A plain mapping may name its leaves with dotted strings; TensorDict
            ### takes those as nested keys only in tuple form.
            td = TensorDict({}, batch_size=[], device=device)
            for name, value in global_data.items():
                td.set(FieldSchema.key(name) if isinstance(name, str) else name, value)
        else:
            raise TypeError(
                f"global_data must be a TensorDict or a mapping of name to tensor, got "
                f"{type(global_data).__name__}"
            )
        ### Skipped under torch.compile, where listing the leaves would guard on
        ### their order (the strict select below still fails on a missing leaf).
        if not is_tracing():
            missing = _missing_fields(self.global_schema, td)
            if missing:
                raise ValueError(f"global_data is missing the declared fields {missing!r}")
        return td.select(*(FieldSchema.key(name) for name in self.global_schema))

    def forward(
        self,
        *,
        boundary_meshes: Mapping[str, Mesh],
        prediction_points: Mesh | Float[torch.Tensor, "n_points n_spatial_dims"] | None = None,
        prediction_boundaries: list[str] | tuple[str, ...] | None = None,
        global_data: TensorDict | Mapping[str, torch.Tensor] | None = None,
    ) -> Mesh:
        r"""Predict the declared output fields for one case.

        Both tasks read the whole boundary in ``boundary_meshes``. The outputs are
        at ``prediction_points`` for an interior task and at
        ``prediction_boundaries`` for a surface task; pass exactly the one the task
        requires. The inputs pose one boundary-value problem, so they should
        determine its solution: every condition with its prescribed values, the
        boundaries at full resolution and oriented alike (class docstring,
        *Setting up a new problem*). The input checks run in eager mode only;
        under :func:`torch.compile` a malformed case is not refused.

        The class docstring's *Forward* and *Outputs* sections document the inputs
        and the output.
        """
        c = self._case_inputs(boundary_meshes, prediction_points, global_data, prediction_boundaries)
        if c.query is None:
            fields = self._forward_tokens(
                c.boundary, c.g_unit, c.g_scalars, gauge=c.gauge, out_rows=c.out_rows, scales=c.scales
            )
        else:
            ### The interior task: the training step's path (query_chunks) without its leaves, the
            ### prediction points in chunks of at most query_chunk_pairs walk pairs; with "auto" and
            ### no graph to keep, the default's chunks, made smaller where the device's free memory
            ### would not take them (a case's first forward in larger chunks measured slower).
            chunks = QueryChunks(self, c, _detach=False)
            budget, free = self.query_chunk_pairs, None
            if budget == "auto":
                budget = _QUERY_CHUNK_PAIRS
                ### (not under torch.compile, which cannot trace the allocator's snapshot)
                free = None if torch.is_grad_enabled() or is_tracing() else chunks._free_bytes()
                if free is not None:
                    ### Each chunk's outputs stay until they are joined, twice over at the join.
                    free -= 2 * chunks.n_points * chunks._output_bytes()
            try:
                spans = chunks.spans(budget, max_bytes=free)
            except torch.OutOfMemoryError:
                ### Not even a chunk of one point is predicted to fit: the default's chunks (the
                ### prediction's margin may be what does not fit).
                spans, free = chunks.spans(budget), None
            bound = f"of at most {budget} walk pairs"
            if free is not None:
                bound += f" that fit {free / 2**30:.1f} GiB"
            if len(spans) > 1 and not self._forward_chunks_logged:
                self._forward_chunks_logged = True
                logger.info(
                    "ISLA forward runs %d prediction points in %d chunks %s", chunks.n_points, len(spans), bound
                )
            parts = [chunks._fields(a, b) for a, b in spans]
            fields = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return Mesh(
            points=c.out_points,
            point_data=fields[0].to(c.out_points.device),
            global_data=c.global_td,
        )

    def query_chunks(
        self,
        *,
        boundary_meshes: Mapping[str, Mesh],
        prediction_points: Mesh | Float[torch.Tensor, "n_points n_spatial_dims"],
        global_data: TensorDict | Mapping[str, torch.Tensor] | None = None,
        ready: torch.cuda.Event | None = None,
    ) -> "QueryChunks":
        r"""The interior task's ``forward`` in chunks of prediction points, for a training
        step that holds the activations of one chunk of points at a time.

        It takes ``forward``'s arguments and runs the boundary side of the forward
        pass once: the case's inputs (the token draw included, which consumes the
        global RNG as ``forward`` does), the boundary tokens through every block,
        and the forest, which each chunk walks for its own points. What the
        prediction points read of each block (its prototypes, anchors and slice
        states, and the boundary read's keys and values) and the head frame's
        prototypes and anchors become leaves that accumulate gradients.

        Call the result ``chunks``, a :class:`QueryChunks`, as
        ``chunks(start, stop)`` for the output Mesh of
        ``prediction_points[start:stop]``. It equals those rows of ``forward`` up
        to summation order (each point reads exactly what it reads among all of
        them; on CPU to rounding, since torch's vectorized trigonometric functions
        round an element by its place in the call), and is differentiable in the parameters and the leaves. After the
        chunks' backward passes, ``chunks.backward()`` carries the leaves'
        gradients through the boundary side once. The parameters' gradients are
        then those of the unchunked step whose loss is the sum of the chunks'
        (``chunks.n_points`` points in all), and so are the boundary points' and
        the global data's where they require gradients. The prediction points stay
        in the caller's graph, so a chunk's backward pass frees any graph upstream
        of them: pass them as a leaf, or call each chunk's backward with
        ``retain_graph=True`` when that graph must survive. Where the blocks run as
        CUDA graphs (``compile_blocks`` in the class docstring: a training step on
        CUDA), the graphs hold the boundary side's state: use the result, every chunk and
        ``chunks.backward()`` before the next training step's boundary side runs
        on the device, which writes that state over. A later use raises.

        Each chunk computes its own points' geometry (their signed distance and
        direction), so the geometry's memory grows with the chunk, not with all
        the points. In prediction (eval mode, no gradient), where the memory allows,
        the geometry's boundary side (the weld, the search's trees and the normals'
        tables) is made once for the chunks of some of the points and kept while the
        result is held; otherwise each chunk makes its own. The outputs are the same
        in every bit either way. Interior task only: a surface model has no
        prediction points to chunk.

        **With** ``ready`` (CUDA only), the part of this call that reads no parameter
        runs on a second CUDA stream of the device, which waits for ``ready`` and
        not for what else the caller's stream has queued
        (:class:`~physicsnemo.experimental.models.isla._second_stream.SecondStream`).
        That part is bound by the host: it launches thousands of small kernels and
        waits for the device a dozen times. A training loop that takes its next
        batch while the device still works through the step before passes an event
        recorded at that take: the host then gets through that part while the device
        finishes the step before, instead of making it wait first. The part is the
        case's inputs with the token draw, the structure of the forest, and the
        prediction points' geometry, measured there once for every point where its
        memory that grows with the points is at most that of ``2**19`` points on a
        surface of one piece (fewer on a surface of many connected pieces, class
        docstring, *Interior geometry*; otherwise per chunk, as without ``ready``).
        The result is the same in every bit, and the draw consumes the global RNG at
        this call either way. Four rules come with ``ready``:

        - ``ready`` is recorded on the caller's stream after the inputs are
          written, so that the inputs are complete once it has completed, and
          nothing writes them between ``ready`` and this call's return. The call
          refuses an event never recorded, but cannot tell one recorded too early.
        - No input requires a gradient (the call raises): a backward pass would run
          the inputs' part of the graph on the second stream.
        - The result, with every chunk and :meth:`QueryChunks.backward`, is used
          before the next call with ``ready`` on the same device, and all such calls
          come from one stream: the second stream then reuses the memory of what it
          made here. A later use raises. A graph of a chunk's outputs holds that
          memory too, and so may the outputs' points and global data and what the
          meshes cache: run the graph's backward pass, and read those, before that
          next call.
        - What the second stream makes of the inputs, with what their meshes cache
          and the prediction points, stays allocated until the second such call
          after this one (two cases' at any time).

        Parameters
        ----------
        boundary_meshes : Mapping[str, Mesh]
            The boundary, as in ``forward`` (class docstring, *Forward*).
        prediction_points : Mesh or torch.Tensor
            The prediction points, a point-cloud ``Mesh`` or a tensor of shape
            :math:`(N, d)`, as in ``forward``.
        global_data : TensorDict or Mapping[str, torch.Tensor], optional, default=None
            The case's per-case fields, as in ``forward``.
        ready : torch.cuda.Event, optional, default=None
            An event recorded on the caller's stream after the inputs are written, to
            run the part of this call that reads no parameter on a second stream
            (above). ``None``: everything runs on the current stream.

        Returns
        -------
        QueryChunks
            The boundary side's result, called per chunk of prediction points.

        Raises
        ------
        ValueError
            If the model is a surface model (``interior=False``), or ``ready`` is
            given and the model is not on CUDA, ``ready`` was never recorded, or an
            input that the case reads requires a gradient.
        """
        if not self.interior:
            raise ValueError(
                "query_chunks needs an interior model (interior=True): a surface model has "
                "no prediction points to chunk"
            )
        given = (boundary_meshes, prediction_points, global_data)
        if ready is None:
            return QueryChunks(self, self._case_inputs(*given))
        if not is_tracing():
            self._validate_meshes(boundary_meshes, prediction_points, None)
        device = self.head.weight.device
        if device.type != "cuda":
            raise ValueError("query_chunks(ready=...) needs a model on CUDA, whose second stream it runs on")
        ### A torch.cuda.Event never recorded has no CUDA event yet (a generic torch.Event does not
        ### say, and is taken as given).
        if getattr(ready, "cuda_event", None) == 0:
            raise ValueError(
                "query_chunks(ready=...) takes an event recorded after the inputs were made (an event never "
                "recorded completes at once, so the second stream would read them unfinished)"
            )
        ### What the case's inputs read: the points, the declared fields and given measures, the
        ### declared globals (the priors are read detached).
        leaves = [prediction_points.points if isinstance(prediction_points, Mesh) else prediction_points]
        for name, mesh in boundary_meshes.items():
            keys = [FieldSchema.key(k) for k in self.boundary_schemas[name]] + [EFFECTIVE_MEASURE_KEY]
            leaves += [mesh.points, *(mesh.cell_data.get(k, None) for k in keys)]
        leaves += list(self._select_global_data(global_data, device).values(include_nested=True, leaves_only=True))
        if any(isinstance(t, torch.Tensor) and t.requires_grad for t in leaves):
            raise ValueError(
                "query_chunks(ready=...) takes inputs that require no gradient: a backward pass would run "
                "their part of the graph on the second stream. Call without ready."
            )
        second = second_stream(self.head.weight.device)
        ### The keeper takes the meshes' caches with what the part made: a mesh caches
        ### its cells' measures, centroids and normals where they are first computed,
        ### which here is in the second stream's pool.
        caches = [m._cache for m in (*boundary_meshes.values(), prediction_points) if isinstance(m, Mesh)]
        inputs, structures, geometry = second.run(ready, lambda: self._second_stream_part(*given), caches)
        return QueryChunks(self, inputs, _structures=structures, _geometry=geometry, _second=second)

    def _second_stream_part(self, boundary_meshes, prediction_points, global_data) -> tuple:
        r"""The part of :meth:`query_chunks` that runs on the second stream, as
        :class:`QueryChunks` takes it: the case's inputs, the forests' structures and
        the points' geometry (``None`` where each chunk measures its own). It reads
        no parameter and no buffer: an optimizer step that the caller's stream still
        has queued may write them while this runs. No input requires a gradient here
        (:meth:`query_chunks`)."""
        inputs = self._case_inputs(boundary_meshes, prediction_points, global_data)
        boundary = inputs.boundary
        forest = self._forest_inputs(*self._boundary_frame(boundary, inputs.gauge), boundary.get("condition", None))
        ### Each chunk measures its own geometry (QueryChunks) where the points are too
        ### many to measure at once. Otherwise the forest's structures are made while
        ### the host waits for the geometry's searches (set_aside).
        q_points, geometry = inputs.query["points"][0], None
        per_point = (1 + q_points.shape[1] + _GEOMETRY_WORK_VALUES) * q_points.dtype.itemsize
        at_once = _SECOND_STREAM_GEOMETRY_POINTS * per_point
        if q_points.shape[0] > _SECOND_STREAM_GEOMETRY_POINTS or q_points.shape[0] * (
            per_point + _piece_bytes(inputs.surface, q_points.dtype)
        ) > at_once:
            return inputs, tree_read_structures(**forest), geometry
        with set_aside(lambda: tree_read_structures(**forest), list(forest.values()), q_points.device) as structures:
            geometry = self._points_geometry(q_points, inputs.surface)
        return inputs, structures[0], geometry

    def _case_inputs(
        self, boundary_meshes, prediction_points, global_data, prediction_boundaries=None
    ) -> "_CaseInputs":
        r"""One case's inputs to the network from :meth:`forward`'s
        (:class:`_CaseInputs`: the surface task's :meth:`_forward_tokens`, the
        interior task's :class:`QueryChunks`)."""
        ### Validation at the API boundary (skipped under torch.compile): fail
        ### here with the offending mesh, not inside the network.
        if not is_tracing():
            self._validate_meshes(boundary_meshes, prediction_points, prediction_boundaries)
        ### The given conditions in canonical order.
        names = [name for name in self.boundary_names if name in boundary_meshes]
        meshes = [boundary_meshes[name] for name in names]
        ### A surface task's outputs: the token rows of its prediction boundaries, as
        ### (start, stop) ranges in token order, adjacent conditions' ranges merged;
        ### None when every given boundary is one, so that the head reads the token
        ### state itself (decided by name: a test on the counts would guard on them).
        out_rows = None
        if prediction_points is None and not set(names) <= set(prediction_boundaries):
            out_rows, start = [], 0
            for name, m in zip(names, meshes):
                if name in prediction_boundaries:
                    if out_rows and out_rows[-1][1] == start:
                        out_rows[-1] = (out_rows[-1][0], start + m.n_cells)
                    else:
                        out_rows.append((start, start + m.n_cells))
                start += m.n_cells
        measures = [cell_measures(m) for m in meshes]
        ### The case's data-dependent tests, in order, each a flag on the device with
        ### its message. They are read together once the tokens are built (below): one
        ### transfer to the host, and none while the device still runs what was queued
        ### before this call. Nothing in between raises on the values they test.
        tests: list = []
        if not is_tracing():
            for name, m, w in zip(names, meshes, measures):
                if m.n_cells:
                    tests.append(
                        (
                            torch.isfinite(m.points).all(),
                            lambda name=name: f"boundary_meshes[{name!r}] has a non-finite point coordinate: "
                            "repair or remove its points before the forward pass",
                        )
                    )
                    tests.append(
                        (
                            (torch.isfinite(w) & (w >= 0)).all(),
                            lambda name=name: f"boundary_meshes[{name!r}] has a negative or non-finite cell measure "
                            f"(its cells' areas, or cell_data[{EFFECTIVE_MEASURE_KEY!r}]): a quadrature weight "
                            "is finite and at least 0, so repair its cells or the measures given",
                        )
                    )
                    tests.append(
                        (
                            w.sum() > 0,
                            lambda name=name: f"boundary_meshes[{name!r}] has cells but no measure (their areas, or "
                            f"cell_data[{EFFECTIVE_MEASURE_KEY!r}], sum to zero): the boundary's "
                            "quadrature weights are undefined",
                        )
                    )
                    for field in self.boundary_schemas[name]:
                        tests.append(
                            (
                                torch.isfinite(m.cell_data.get(FieldSchema.key(field))).all(),
                                lambda name=name, field=field: f"boundary_meshes[{name!r}].cell_data[{field!r}] has a "
                                "non-finite value: repair or remove its cells before the forward pass",
                            )
                        )
        like = meshes[0].points
        global_td = self._select_global_data(global_data, like.device)
        global_rows = self._global_rows(global_td, like)
        if not is_tracing():
            for name in self.global_schema:
                tests.append(
                    (
                        torch.isfinite(global_rows.get(FieldSchema.key(name))).all(),
                        lambda name=name: f"global_data[{name!r}] has a non-finite value in this model's dtype",
                    )
                )
        ### The length unit (_gauge), from the full-resolution boundary before the draw;
        ### with declared scales, the case's other scales (_case_scales).
        gauge = self._gauge(meshes, measures)
        scales, g_dir = (
            self._case_scales(names, meshes, measures, global_rows, gauge, tests) if self._scaled else (None, None)
        )
        g_unit, g_scalars = self._global_fields(global_rows, like, scales, g_dir)
        ### The boundary cells, each condition's with its own inputs, concatenated in
        ### canonical order over a batch axis of one.
        boundary = torch.cat(
            [
                self._condition_tokens(
                    name,
                    m.cell_centroids[None],
                    m.cell_normals[None],
                    w[None],
                    self._nondimensional(
                        name, m.cell_data.select(*(FieldSchema.key(k) for k in self.boundary_schemas[name])), scales
                    )[None],
                    g_unit,
                    g_scalars,
                )
                for name, m, w in zip(names, meshes, measures)
            ],
            dim=1,
        )
        ### A surface task's prediction points are its cells: their priors, as given
        ### (prior_residual), as the interior task's query carries them; the cells of a
        ### boundary read as a condition only carry zeros, which no output reads.
        if self.prior_schema and prediction_points is None:
            values = []
            for name, m in zip(names, meshes):
                if name not in prediction_boundaries:
                    zeros = TensorDict({}, batch_size=[m.n_cells], device=like.device)
                    for field, spec in self.prior_schema.items():
                        zeros.set(FieldSchema.key(field), like.new_zeros(m.n_cells, *spec.shape(self.n_spatial_dims)))
                    values.append(TensorDict(prior=zeros, batch_size=[m.n_cells]))
                    continue
                if not is_tracing():
                    for field in self.prior_schema:
                        tests.append(
                            (
                                torch.isfinite(m.cell_data.get(FieldSchema.key(field))).all(),
                                lambda name=name, field=field: f"boundary_meshes[{name!r}].cell_data[{field!r}] "
                                "(a prior field) has a non-finite value",
                            )
                        )
                values.append(TensorDict(prior=self._prior_values(m.cell_data, like.dtype), batch_size=[m.n_cells]))
            boundary.update(torch.cat(values)[None])
        ### With more than one declared condition, each cell's condition (canonical
        ### order, so an absent condition keeps its number) and the log of its
        ### condition's full-resolution measure (float64, before the draw).
        if len(self.boundary_names) > 1:
            boundary["condition"] = torch.cat(
                [torch.full((1, m.n_cells), self._condition_index[name], device=like.device) for name, m in zip(names, meshes)],
                dim=1,
            )
            boundary["condition_log_measure"] = torch.cat(
                [torch.log(w.double().sum()).expand(1, m.n_cells) for m, w in zip(meshes, measures)], dim=1
            )
        if prediction_points is not None and not is_tracing():
            pts = prediction_points.points if isinstance(prediction_points, Mesh) else prediction_points
            tests.append(
                (
                    torch.isfinite(pts).all().to(like.device),  # read with the boundary's flags
                    lambda: "prediction_points has a non-finite coordinate: pass finite points",
                )
            )
            for field in self.prior_schema:
                tests.append(
                    (
                        torch.isfinite(prediction_points.point_data.get(FieldSchema.key(field))).all().to(like.device),
                        lambda field=field: f"prediction_points.point_data[{field!r}] (a prior field) has a "
                        "non-finite value: every prediction point needs its prior",
                    )
                )
        if tests:
            for ok, (_, message) in zip(torch.stack([flag for flag, _ in tests]).tolist(), tests):
                if not ok:
                    raise ValueError(message())
        query = surface = None
        if prediction_points is None:
            out_points = boundary["points"][0]
            if out_rows is not None:
                out_points = torch.cat([out_points[a:b] for a, b in out_rows])
        else:
            query = self._point_set(prediction_points)
            if self.prior_schema:
                ### The priors at the points, as given (prior_residual).
                query["prior"] = self._prior_values(prediction_points.point_data, query["points"].dtype)
            out_points = query["points"]
            ### The boundary surface the points' geometry is measured from
            ### (_points_geometry): the union of the named meshes' cells at full
            ### resolution, at the parameters' precision.
            q_points = query["points"]
            with torch.autocast(q_points.device.type, enabled=False):
                offsets = [0]
                for m in meshes[:-1]:
                    offsets.append(offsets[-1] + m.n_points)
                points = torch.cat([m.points.to(q_points.device, q_points.dtype) for m in meshes])
                cells = torch.cat([m.cells.to(q_points.device) + o for m, o in zip(meshes, offsets)])
            surface = (points, cells)
            ### The boundary tokens: the sample of the cells (sample_boundary_cells),
            ### each kept cell with its Horvitz-Thompson measure. A uniform start
            ### from the global torch RNG in training, a fixed one in evaluation; in
            ### float64 from the input meshes whatever the model's precision or the
            ### autocast, the weights cast to the tokens' measures at the end.
            if self.training:
                start = torch.rand((), dtype=torch.float64, device=q_points.device)
            else:
                start = torch.full((), _EVAL_START, dtype=torch.float64, device=q_points.device)
            with torch.autocast(q_points.device.type, enabled=False):
                draw = [_draw_inputs(m) for m in meshes]
                ### The draw's measures take the gradient of the meshes' own (w - w.detach()
                ### is exactly 0), so the weights carry it in the vertices.
                kept, weights = sample_boundary_cells(
                    [a + (w - w.detach()).double() for (a, _), w in zip(draw, measures)],
                    [x for _, x in draw],
                    self.n_boundary_tokens,
                    start,
                )
            boundary = boundary.apply(lambda t: t[:, kept], batch_size=[1, kept.shape[0]])
            boundary["measure"] = weights[None].to(boundary["measure"].dtype)
            query = query[None]
        return _CaseInputs(boundary, query, surface, g_unit, g_scalars, gauge, scales, out_points, global_td, out_rows)

    def _point_set(self, pts) -> TensorDict:
        r"""An interior point set's tokens: the points of a point-cloud Mesh or a bare
        tensor, promoted to the parameters' dtype."""
        points = (pts.points if isinstance(pts, Mesh) else pts).to(self.head.weight.dtype)
        return TensorDict(points=points, batch_size=points.shape[:1])

    def _log_shift(self, boundary: TensorDict, dtype: torch.dtype) -> torch.Tensor | None:
        r"""Each boundary token's log share shift ``-log A_k + beta_k`` ``(B, N)`` in
        ``dtype`` (the per-condition quadrature, module docstring), ``None`` for a model
        of one declared condition. beta_k is a one-hot mask of the token's condition
        times beta, summed: exactly beta_k, with a backward of a product and a sum (no
        scatter: Inductor's CPU codegen fails on an indexing's atomic-add backward), and
        an absent condition's share takes a zero gradient."""
        if self.condition_log_shares is None:
            return None
        beta = self.condition_log_shares.beta.to(dtype)
        one_hot = boundary["condition"][..., None] == torch.arange(beta.shape[0], device=beta.device)
        return (-boundary["condition_log_measure"]).to(dtype) + (one_hot.to(dtype) * beta).sum(-1)

    def _condition_shift(self, boundary: TensorDict, dtype: torch.dtype) -> torch.Tensor:
        r"""Each declared condition's log share shift ``-log A_k + beta_k`` ``(B, C)`` in
        ``dtype``, for the interior task's tree nodes (:func:`walk_range_pairs`): ``-log A_k`` that of
        the condition's tokens, cast as :meth:`_log_shift` casts it (so a node of one
        condition takes exactly its cells' shift), zero for a condition without tokens
        (no node holds it)."""
        beta = self.condition_log_shares.beta.to(dtype)
        with torch.no_grad():
            one_hot = boundary["condition"][..., None] == torch.arange(beta.shape[0], device=beta.device)
            neg = (-boundary["condition_log_measure"]).to(dtype)[..., None]
            neg = torch.where(one_hot, neg, -math.inf).amax(1)
            neg = torch.where(one_hot.any(1), neg, 0.0)
        return neg + beta

    def _forest_inputs(self, r, n_hat, log_w, conditions=None) -> dict:
        r"""What the boundary read's forest structure is made from, as the arguments
        :func:`~physicsnemo.experimental.models.isla._tree_read.tree_read_structures`
        and ``tree_read_walk`` share: the boundary tokens' ``r``, ``n_hat`` and
        ``log_w`` (:meth:`_boundary_frame`) and ``conditions`` ``(B, N)`` (or ``None``)
        each token's declared condition, one tree per condition."""
        return dict(
            boundary_r=r,
            boundary_n=n_hat,
            log_frac=log_w[..., 0] - torch.logsumexp(log_w[..., 0], dim=1, keepdim=True),
            theta=self.tree_read_theta,
            leaf_size=self.tree_read_leaf_size,
            conditions=conditions,
        )

    def _tree_read_walk(
        self,
        bnd: TensorDict,
        q_r,
        g_unit,
        conditions=None,
        structures=None,
    ) -> TreeReadWalk:
        r"""The boundary read's forest, its points not yet walked
        (:func:`~physicsnemo.experimental.models.isla._tree_read.tree_read_walk` with
        ``walk_points=False``: :func:`walk_points_range` walks a range of them, with
        that range's geometry); ``bnd`` are the boundary's tokens, ``q_r`` ``(B, Q,
        d)`` the points (frame units), ``conditions`` as in :meth:`_forest_inputs`, and
        ``structures`` the forests' structures already made from those inputs
        (:meth:`_second_stream_part`; ``None``: made here)."""
        return tree_read_walk(
            query_r=q_r,
            boundary_vecs=bnd.get("vecs", None),
            g_unit=g_unit,
            eps=_EPS,
            kernel=self._resolve_tree_read_kernel(q_r),
            walk_points=False,
            structures=structures,
            **self._forest_inputs(bnd["r"], bnd["n_hat"], bnd["log_w"], conditions),
        )

    def _forward_tokens(
        self,
        boundary: TensorDict,
        g_unit: torch.Tensor,
        g_scalars: torch.Tensor | None,
        gauge: torch.Tensor,
        out_rows: list[tuple[int, int]] | None = None,
        scales: dict | None = None,
    ) -> TensorDict:
        r"""The batched network on the surface task's token inputs.

        ``boundary`` holds the boundary tokens over ``(B, N)``: ``points`` and
        ``normals`` ``(B, N, d)``, ``measure`` ``(B, N)`` and the conditions' inputs
        in the block layout, ``seed`` and
        the block ``vecs`` and ``tens`` (:meth:`_condition_tokens`), and with
        ``prior_schema`` each cell's ``prior`` (the prediction cells' priors, as
        given);
        ``g_unit`` ``(B, K, d)`` and ``g_scalars`` ``(B, S)`` (or ``None``) the
        global inputs (:meth:`_global_fields`); ``gauge`` ``(B, 1, 1)`` the length
        unit (:meth:`_gauge`); ``out_rows`` the
        surface task's output tokens as ``(start, stop)`` ranges of the boundary
        tokens (``None``: every boundary token); ``scales`` the case's scales
        (:meth:`_case_scales`). Returns the declared outputs over the ``(B, N_out)``
        tokens the head reads (:meth:`_redimensionalize`).

        The token state is one TensorDict over ``(B, N)``, the boundary tokens, then
        the padding tokens that complete ``N`` to a multiple of
        :data:`_TOKEN_ALIGNMENT` (:func:`_pad_tokens`), with fields ``h``, ``r``, ``n_hat``,
        ``g_hat``, ``log_w`` and the block-level ``vecs`` and ``tens``; the slice
        blocks take its tensors (module docstring, *Data layout*). The interior task
        runs :class:`QueryChunks` instead.
        """
        tokens, gauge, geo_kernel = self._boundary_tokens(boundary, g_unit, gauge)
        log_shift = self._log_shift(boundary, tokens["log_w"].dtype)
        ### The blocks' and the head frame's log weights take the shift.
        if log_shift is not None:
            tokens.set("log_w", tokens["log_w"] + log_shift[..., None])
        padded = _pad_tokens(tokens, _TOKEN_ALIGNMENT)
        ### The end of the real tokens when padding follows them, None when nothing was
        ### padded: then every read below is that of the unpadded token set.
        n_real = None if padded is tokens else tokens.batch_size[1]
        tokens = padded
        _hint_token_axis(tokens.batch_size[1], self._token_widths)

        h, log_w, r = tokens["h"], tokens["log_w"], tokens["r"]
        vecs, tens = tokens.get("vecs", None), tokens.get("tens", None)
        for block in self._block_callables():
            h = block(h, log_w, r, tokens["n_hat"], tokens["g_hat"], _EPS, vecs, tens, geo_kernel=geo_kernel)
        tokens.set("h", h)

        ### The tokens the head reads: the prediction boundaries' cells, never the
        ### padding tokens. The head frame builds its slice anchors from ALL tokens (r, log_w and h).
        if out_rows is not None:
            out = torch.cat([tokens[:, a:b] for a, b in out_rows], dim=1)
        else:
            out = tokens if n_real is None else tokens[:, :n_real]
        ### The prediction cells' priors (prior_schema), as the interior task's query.
        query = None
        if self.prior_schema:
            query = boundary.select("prior")
            if out_rows is not None:
                query = torch.cat([query[:, a:b] for a, b in out_rows], dim=1)
        ### The frame is built after the head's coefficients: autograd accumulates the
        ### gradient of h over its consumers in the order they were built.
        fields = self._head(out, (lambda: self._frame_anchors(h, log_w, r)) if self._needs_frame else None)
        ### prior_affine: the case's gains, from its tokens' last states.
        case = self._case_affine(h, log_w) if self.prior_affine_head is not None else None
        return self._redimensionalize(fields, scales, query if self.prior_residual else None, case)

    def _boundary_tokens(self, boundary: TensorDict, g_unit: torch.Tensor, gauge: torch.Tensor):
        r"""The boundary tokens' state over ``(B, N)`` (:meth:`_forward_tokens`,
        :class:`QueryChunks`), the
        length unit and the geometry kernel the blocks are called with."""
        points = boundary["points"]
        b, n, _ = points.shape
        _hint_token_axis(n, self._token_widths)
        geo_kernel = self._resolve_geo_kernel(points)
        K, dim = self._n_global_vectors, self.n_spatial_dims
        g_hat = g_unit[:, None].expand(b, n, K, dim)
        r, n_hat, log_w = self._boundary_frame(boundary, gauge)

        ### Boundary inputs: each condition's seed through its input layer, its
        ### vectors and tensors through its maps onto the shared channels.
        h, b_vecs, b_tens = self._boundary_channels(boundary)
        tokens = TensorDict(
            h=h,
            r=r,
            n_hat=n_hat,
            g_hat=g_hat,
            log_w=log_w,
            **self._block_extras(b_vecs, b_tens, b, n, points),
            batch_size=[b, n],
        )
        return tokens, gauge, geo_kernel

    def _boundary_frame(self, boundary: TensorDict, gauge: torch.Tensor):
        r"""The boundary tokens' positions ``r`` ``(B, N, d)`` in units of ``gauge``,
        unit normals ``n_hat`` ``(B, N, d)`` and log weights ``log_w`` ``(B, N, 1)``:
        the part of :meth:`_boundary_tokens` that reads no parameter."""
        points = boundary["points"]
        ### Frame: no origin. Positions enter in units of gauge, the full-resolution
        ### boundary's measure-weighted RMS pairwise distance (_gauge, the same for
        ### every draw).
        normals = boundary["normals"]
        n_hat = normals / normals.norm(dim=-1, keepdim=True).clamp_min(_EPS)

        ### A cell of zero measure keeps a weight of _EPS times its own condition's
        ### full-resolution total (the tokens' total, with one declared condition): a
        ### floor relative to the case's units, so a similarity leaves every log weight
        ### shifted by one constant, which no softmax over points reads, and a condition
        ### of small measure keeps its cells' relative weights.
        measure = boundary["measure"].to(points.dtype)
        if self.condition_log_shares is None:
            total = measure.sum(1, keepdim=True)
        else:
            total = torch.exp(boundary["condition_log_measure"]).to(points.dtype)
        log_w = torch.log(measure.clamp_min(_EPS * total))[..., None]
        return points / gauge, n_hat, log_w

    def _query_tokens(self, query: TensorDict, surface, log_w, g_unit, g_scalars, gauge, like, geometry=None):
        r"""The prediction points' tokens over ``(B, Q)`` (:meth:`QueryChunks._fields`) and
        their built-in wall distance ``(B, Q)`` in frame units, their geometry measured
        from ``surface`` or given as ``geometry`` (:meth:`_query_geometry`); ``log_w``
        and ``like`` are the boundary tokens' log weights and points."""
        b = like.shape[0]
        K, dim = self._n_global_vectors, self.n_spatial_dims
        query_points = query["points"]
        nq = query_points.shape[1]
        q_nhat, s, builtin = self._query_geometry(query, surface, gauge, like, geometry)
        q_g = g_unit[:, None].expand(b, nq, K, dim)
        q_seed = [self._dots(q_nhat, q_g)]
        if g_scalars is not None:
            q_seed.append(g_scalars[:, None, :].expand(b, nq, -1).to(like.dtype))
        h_q = self.embed(self.qt.seed(torch.cat([*q_seed, builtin], -1)))
        ### Passive queries: log-weight -inf leaves them out of every softmax
        ### over points (routing prototypes, anchors, slice states, head-frame
        ### anchors), so they read every block's slices and never write.
        q_logw = log_w.new_full((b, nq, 1), -math.inf)
        q_tokens = TensorDict(
            h=h_q,
            r=query_points / gauge,
            n_hat=q_nhat,
            g_hat=q_g,
            log_w=q_logw,
            **self._block_extras(None, None, b, nq, like),
            batch_size=[b, nq],
        )
        return q_tokens, s[..., 0].abs()

    def _points_geometry(self, q_points, surface, prepared=None):
        r"""The signed distance ``(Q,)`` and direction ``(Q, d)`` of the points
        ``q_points`` ``(Q, d)`` from the boundary surface ``surface`` (``(points,
        cells)``, :class:`_CaseInputs`): ``interpolated_normal_geometry``, outside
        autocast, on the surface's side ``prepared`` (:meth:`_prepared_surface`;
        ``None``: made here). It reads no parameter, and each point's row is its own
        (on CPU to rounding: :mod:`~physicsnemo.experimental.models.isla._facet_normals`,
        *Cost*)."""
        with torch.autocast(q_points.device.type, enabled=False):
            return interpolated_normal_geometry(
                q_points, *surface, kernel=self._resolve_geometry_kernel(q_points), prepared=prepared
            )

    def _prepared_surface(self, q_points, surface):
        r"""The surface's side of :meth:`_points_geometry` for points like ``q_points``
        (their dtype, device and kernel), made once for the calls of every chunk of
        a case (``prepared_surface``)."""
        with torch.autocast(q_points.device.type, enabled=False):
            return prepared_surface(*surface, q_points.dtype, kernel=self._resolve_geometry_kernel(q_points))

    def _query_geometry(self, query: TensorDict, surface, gauge, like, geometry=None):
        r"""The prediction points' direction ``(B, Q, d)``, signed distance ``s``
        ``(B, Q, 1)`` in frame units and built-in channels ``(B, Q, 2)``, from the
        boundary surface ``surface`` (``(points, cells)``, :class:`_CaseInputs`) of
        their one case; ``geometry`` is their :meth:`_points_geometry` already
        measured (``None``: measured here)."""
        ### The built-in channels s and asinh(s / 1e-6), and the token's "normal"
        ### sign(d) u with sign(0) = +1, the gradient of the signed distance: both
        ### continuous through the surface (module docstring, *Interior geometry*).
        dist, u = self._points_geometry(query["points"][0], surface) if geometry is None else geometry
        with torch.autocast(like.device.type, enabled=False):
            dist, u = dist[None].to(like.dtype), u[None].to(like.dtype)
            q_nhat = torch.where((dist >= 0)[..., None], u, -u)
            s = (dist / gauge.squeeze(-1))[..., None]  # (B, Q, 1), in frame units
            builtin = torch.cat([s, soft_log_length(s)], -1)
        return q_nhat, s, builtin

    def _frame_anchors(self, h, log_w, r):
        r"""The head frame's prototypes ``(B, S, hidden)`` and slice anchors ``(B, S, d)``
        from the tokens' states, log weights and positions."""
        ### The frame's prototypes are synthesized once from the tokens with their
        ### measures (the same quadrature that weights the anchors), so the frame is
        ### refinement invariant like the blocks; both routings read those prototypes.
        protos_f = self.frame_assign.prototypes(h, log_w)
        a_f = _softmax_over_points(self._frame_logits(h, protos_f) + log_w)
        return protos_f, torch.einsum("bns,bnc->bsc", a_f, r)

    def _frame_logits(self, h, protos_f):
        r"""The head frame's routing logits ``(B, N, S)`` of the states ``h`` against its
        prototypes, through :func:`torch.compile` where the boundary reads' projections
        are (:meth:`_reads_compiled`), as the blocks' own routing is: eager, the
        normalizations' divisions and their backward each pass over ``(B, N, hidden)``
        in float32."""
        if self._reads_compiled():
            return _compiled(_cosine_logits, "compiled head frame logits")(h, protos_f, self.frame_assign.temperature)
        return self.frame_assign.logits(h, protos_f)

    def _head(self, out: TensorDict, frame) -> TensorDict:
        r"""The declared outputs of the tokens ``out`` (their ``h``, ``r``, ``n_hat`` and
        ``g_hat``), with the head frame's ``(prototypes, anchors)``
        (:meth:`_frame_anchors`, or a callable returning them; ``None`` without outputs
        of rank 1 or more)."""
        K, dim = self._n_global_vectors, self.n_spatial_dims
        ### With declared scales or output_stats the head and the assembly run in the
        ### parameters' precision under autocast: bf16's relative step (4e-3) would be
        ### carried into the physical outputs by the redimensionalization.
        head_dtype = self.head.weight.dtype
        if self._fp32_head:
            head_ctx = lambda: torch.autocast(out["h"].device.type, enabled=False)  # noqa: E731
            h_out = out["h"].to(head_dtype)
        else:
            head_ctx, h_out = contextlib.nullcontext, out["h"]
        with head_ctx():
            h_n = self.norm_out(h_out)
            coeffs = self._coeff_layout.unpack(self.head(h_n))
            c_carried = self.head_read_carried(h_n) if self._n_carried else None
        ### The log-gain reads a unit-norm functional of the state (|LN(h)| is
        ### about sqrt(hidden)), the scale of _RoutingLogits' prototype attention;
        ### in the parameters' precision on every path, as its exponential is.
        with torch.autocast(h_n.device.type, enabled=False):
            h_gain = h_n if self._fp32_head else self.norm_out(out["h"].to(head_dtype))
            gain = self.head_log_gain(h_gain) / math.sqrt(h_gain.shape[-1])
        if not self._needs_frame:
            ### Scalar-only outputs are the coefficients themselves; no token basis.
            return self._apply_gain(coeffs, gain)
        ### Head frame: the radial basis vector is the direction from the token's
        ### soft slice anchor (measure-weighted mean of token positions), not
        ### from a centroid; translation covariant.
        protos_f, z_f = frame() if callable(frame) else frame
        b_f = torch.softmax(self._frame_logits(out["h"], protos_f), dim=-1)
        r_out = out["r"]
        u = r_out - torch.einsum("bns,bsc->bnc", b_f, z_f).to(r_out.dtype)
        r_hat = u / u.norm(dim=-1, keepdim=True).clamp_min(_EPS)

        ### The token basis. True vectors: the global directions, the normal, the
        ### radial direction and the polar complements of (rhat, n) and each
        ### (rhat, g_k) (the vector's component orthogonal to rhat, left
        ### unnormalized so it vanishes smoothly where the pair is parallel; any
        ### dimension). Pseudovectors: the Levi-Civita construction from the
        ### primaries {g_k, n, rhat}: in three dimensions their pairwise cross
        ### products (for K = 1: g x n, g x rhat, n x rhat), in two their
        ### perpendiculars; both flip sign under a reflection while their
        ### coefficients do not.
        n_out, g_out = out["n_hat"], out["g_hat"]
        gs = [g_out[:, :, k] for k in range(K)]
        true_basis = gs + [n_out, r_hat, _polar_complement(r_hat, n_out)]
        for g in gs:
            true_basis.append(_polar_complement(r_hat, g))
        primaries = gs + [n_out, r_hat]
        pseudo_basis = _pseudovectors(primaries, dim)
        true_vecs = torch.stack(true_basis, dim=-2)  # (B, N, m, d)
        pseudo_vecs = (
            torch.stack(pseudo_basis, dim=-2)
            if pseudo_basis
            else true_vecs.new_zeros(*out.batch_size, 0, dim)
        )
        if self._fp32_head:
            true_vecs, pseudo_vecs = true_vecs.to(head_dtype), pseudo_vecs.to(head_dtype)
        if self._n_carried:
            ### The carried vectors: head by head of the last read, the point's offset from the
            ### mean source position (a difference of positions, so no origin enters),
            ### then the mean normal and the mean vector channels, (B, N, H (2 + P'), d).
            carried, vecs_dtype = out["carried"], true_vecs.dtype  # (B, N, H, 2 + P', d)

            def carried_vecs():
                u = r_out[:, :, None] - carried[:, :, :, 0].to(r_out.dtype)
                vecs = torch.cat([u[:, :, :, None], carried[:, :, :, 1:].to(u.dtype)], dim=3)
                return vecs.flatten(2, 3).to(vecs_dtype)

            ### In prediction in the parameters' precision (where _contract takes its broadcast
            ### branch inside head_ctx) each output forms its terms in a copy of its own (below);
            ### otherwise every output's einsum reads this one.
            own = not torch.is_grad_enabled() and (self._fp32_head or not torch.is_autocast_enabled(r_out.device.type))
            shared_vecs = None if own else carried_vecs()
        ### Each output of rank >= 1 from its coefficients, in place of them.
        with head_ctx():
            for i, (name, layout) in enumerate(self._output_layouts.items()):
                if layout.spec.rank:
                    key = FieldSchema.key(name)
                    index = getattr(self, f"_output_index_{i}")
                    coeffs.set(key, _assemble_output(coeffs.get(key), layout, true_vecs, pseudo_vecs, index))
            ### Each even-parity rank-1 output gains its carried vectors' terms: by the einsum on
            ### the one copy, or in prediction by the product formed in the output's own fresh
            ### copy and its sum (_contract's overwrite_u). The einsum's batched product of tiny
            ### matrices runs far below the memory's rate, and a product beside one shared copy
            ### would hold a (B, N, H (2 + P'), d) temporary at the peak.
            if c_carried is not None:
                c_carried = c_carried.unflatten(-1, (len(self._carried_outputs), -1))
                for j, name in enumerate(self._carried_outputs):
                    key = FieldSchema.key(name)
                    if own:
                        term = _contract(c_carried[:, :, j, :, None], carried_vecs(), overwrite_u=True)[:, :, 0]
                    else:
                        term = torch.einsum("bne,bned->bnd", c_carried[:, :, j], shared_vecs)
                    coeffs.set(key, coeffs.get(key) + term)
        return self._apply_gain(coeffs, gain)

    def _case_affine(self, h: torch.Tensor, log_w: torch.Tensor) -> torch.Tensor:
        r"""``prior_affine``: the case's gains ``(B, n_affine)``, a linear map
        of the measure-weighted mean of the boundary tokens' states ``h`` ``(B, N,
        hidden)`` (log weights ``log_w`` ``(B, N, 1)``), layer-normalized and over
        :math:`\sqrt{hidden}`, in the parameters' precision."""
        dtype = self.prior_affine_head.weight.dtype
        with torch.autocast(h.device.type, enabled=False):
            w = torch.softmax(log_w[..., 0].to(dtype), dim=1)
            mean = torch.einsum("bn,bnh->bh", w, h.to(dtype))
            state = F.layer_norm(mean, mean.shape[-1:])
            return self.prior_affine_head(state) / math.sqrt(state.shape[-1])

    def _apply_gain(self, fields: TensorDict, gain: torch.Tensor) -> TensorDict:
        r"""Each output field times the exponential of its log-gain ``gain[..., o]``
        ``(B, N, n_outputs)``."""
        for o, name in enumerate(self.output_schema):
            key = FieldSchema.key(name)
            y = fields.get(key)
            fields.set(key, y * torch.exp(gain[..., o]).reshape(gain.shape[:2] + (1,) * (y.dim() - 2)))
        return fields


class QueryChunks:
    r"""An interior task's forward pass split into chunks of prediction points.

    The result of :meth:`ISLA.query_chunks`, which runs the interior task's boundary side
    once and holds what the prediction points read of it as leaves that accumulate
    gradients. Calling ``chunks(start, stop)`` runs the points' side for a range of
    the prediction points; after the chunks' backward passes,
    :meth:`backward` carries the leaves' gradients through the boundary side once.
    The constructor is internal: only :meth:`ISLA.query_chunks` and :meth:`for_model`
    build one (and ``ISLA.forward``, whose interior path is the same computation in
    one graph, without leaves).

    A chunk's part that reads no parameter, its points' geometry and pair lists,
    runs on the device's second stream in prediction with the chunks of
    :meth:`ISLA.query_chunks` (not ``ISLA.forward``'s): on CUDA, for a model in eval
    mode, under ``torch.no_grad()``. Its many small kernels and
    host waits then wait for that stream alone, so the host gets through them while
    the caller's stream still runs the chunks before (or the boundary side, for the
    first), which the host has already queued there. The outputs are the same in
    every bit.

    Several models of one configuration that differ only in their weights (an
    ensemble's members) can share one case's part that reads no parameter:
    :meth:`for_model` makes each member's chunks from the case inputs and forest
    structures of one.

    Examples
    --------
    One training step over chunks of at most ``max_pairs`` walk pairs:

    >>> chunks = model.query_chunks(boundary_meshes=..., prediction_points=points)  # doctest: +SKIP
    >>> for start, stop in chunks.spans(max_pairs):  # doctest: +SKIP
    ...     loss(chunks(start, stop), targets[start:stop]).backward()
    >>> chunks.backward()  # doctest: +SKIP

    An ensemble's members in prediction on one case, its inputs and forest
    structures made once:

    >>> lead = models[0].query_chunks(boundary_meshes=..., prediction_points=points)  # doctest: +SKIP
    >>> members = [lead] + [lead.for_model(m) for m in models[1:]]  # doctest: +SKIP
    >>> outputs = [chunks(0, chunks.n_points) for chunks in members]  # doctest: +SKIP
    """

    def __init__(
        self,
        model: ISLA,
        inputs: "_CaseInputs",
        *,
        _detach: bool = True,
        _structures=None,
        _geometry=None,
        _second: SecondStream | None = None,
        _prepared: dict | None = None,
    ) -> None:
        ### _structures, _geometry: the forests' structures and the geometry of every
        ### point, where ISLA._second_stream_part made them with the inputs (None: the
        ### forest makes its own, each chunk measures its own). _second: the stream that
        ### made them, at the call whose results these are.
        boundary, query, g_unit = inputs.boundary, inputs.query, inputs.g_unit
        self._inputs, self._geometry = inputs, _geometry
        self._second, self._second_call = _second, None if _second is None else _second.calls
        ### _detach=False (forward): what the points read stays in the boundary side's
        ### graph, so one backward pass reaches the parameters.
        self._detach = _detach
        self._model, self._query, self._g_unit, self._g_scalars = model, query, g_unit, inputs.g_scalars
        ### The dtype the chunks compute in, for _chunk_bytes: autocast's here, as the chunks run under it.
        dev = query["points"].device.type
        ### Autocast leaves float64 as it is.
        self._autocast = torch.is_autocast_enabled(dev) and model.head.weight.dtype != torch.float64
        self._dtype = torch.get_autocast_dtype(dev) if self._autocast else model.head.weight.dtype
        ### The surface's side of the chunks' geometry (the weld, the search's trees and
        ### the normals' tables), kept for the chunks that measure some of the points in
        ### prediction (eval mode, no gradient) where it fits (_hold_surface), in a
        ### holder that for_model's objects share. A chunk of every point measures with
        ### its own, and so does every chunk of a training-mode model (a training step's
        ### chunks are planned against the memory allocated before them, which would
        ### not count it).
        self._surface = inputs.surface
        self._prepared = {"surface": None, "decided": False} if _prepared is None else _prepared
        self._scales, self._out_points, self._global_td = inputs.scales, inputs.out_points, inputs.global_td
        self._roots, self._leaves = [], []
        tokens, self._gauge, self._geo_kernel = model._boundary_tokens(boundary, g_unit, inputs.gauge)
        log_shift = model._log_shift(boundary, tokens["log_w"].dtype)
        self._like, self._log_w = boundary["points"], tokens["log_w"]
        ### The forest now; each chunk walks its own points with their geometry, so the
        ### pair lists and geometry held are one chunk's, and the fast walk's array
        ### limit applies per chunk. Its structures are kept for for_model.
        conditions = boundary.get("condition", None)
        if _structures is None:
            _structures = tree_read_structures(
                **model._forest_inputs(tokens["r"], tokens["n_hat"], tokens["log_w"], conditions)
            )
        self._structures = _structures
        self._walk = model._tree_read_walk(
            tokens, query["points"] / self._gauge, g_unit, conditions=conditions, structures=_structures
        )
        ### What _shared reads is complete here, so a chunk's shared part on the second
        ### stream may run beside the rest of the boundary side.
        self._walked = None
        if _detach and query["points"].is_cuda and not model.training:
            self._walked = torch.cuda.current_stream(query["points"].device).record_event()
        ### Every other boundary-side tensor the chunks read is a leaf too, so a chunk's
        ### backward pass stops there and backward() carries the inputs' gradients (the
        ### boundary points', the global data's) through the boundary side once. The
        ### prediction points stay in the caller's graph, so a chunk's outputs can be
        ### differentiated in space.
        if _detach:
            self._gauge, self._like, self._g_unit = map(self._leaf, (self._gauge, self._like, g_unit))
            if self._g_scalars is not None:
                self._g_scalars = self._leaf(self._g_scalars)
            self._surface = (self._leaf(self._surface[0]), self._surface[1])
            if self._scales is not None:
                self._scales = {k: self._leaf(v) for k, v in self._scales.items()}
            ### The read's sources too: their pair invariants take a gradient when the geometry requires one, and
            ### their log measures take one when the cells' measures do (from the vertices, or given). Their
            ### rank-1 inputs take one only through the clusters' weights (tree_read_walk).
            sources = ("src_r", "src_n", "src_vecs", "g_unit")
            self._walk.geometry = [
                {k: self._leaf(v) if k in sources and v is not None else v for k, v in g.items()}
                for g in self._walk.geometry
            ]
            self._walk.src_logm = [self._leaf(t) for t in self._walk.src_logm]
        ### The carried vectors: what the last block's read carries of every source, a leaf too.
        self._carried = None
        if model._n_carried:
            self._carried = self._leaf(
                carried_sources(tokens["r"], tokens["n_hat"], tokens.get("vecs", None), self._walk)
            )
        ### The blocks' log weights take the shift (the forest took the raw ones); each
        ### chunk's read takes the cells' and the conditions' shifts as leaves.
        self._log_shift = self._condition_shift = None
        if log_shift is not None:
            tokens.set("log_w", tokens["log_w"] + log_shift[..., None])
            self._log_shift = self._leaf(log_shift)
            self._condition_shift = self._leaf(model._condition_shift(boundary, log_shift.dtype))
        ### The boundary side's token axis completed as forward completes its own
        ### (_pad_tokens): at an unaligned count cuBLAS reduces some token-axis bf16
        ### products, the slice anchors among them, with split-K partial sums rounded to bf16.
        n_cells = tokens.batch_size[1]
        tokens = _pad_tokens(tokens, _TOKEN_ALIGNMENT)
        h, log_w, r = tokens["h"], tokens["log_w"], tokens["r"]
        vecs, tens = tokens.get("vecs", None), tokens.get("tens", None)
        self._slices, self._sources = [], []
        ### CUDA graphs replay one shape: where the boundary tokens fill their budget,
        ### every case's is the same.
        graphs = h.is_cuda and h.requires_grad and n_cells == model.n_boundary_tokens
        blocks = model._block_callables(graphs)
        ### (a later boundary side's replays write over the graphs' state that these chunks read)
        self._graphed_side = None
        if model._block_graphs is not None and blocks is model._block_graphs:
            model._graphed_sides += 1
            self._graphed_side = model._graphed_sides
        for i, block in enumerate(blocks):
            h, slices = block(
                h, log_w, r, tokens["n_hat"], tokens["g_hat"], _EPS, vecs, tens, geo_kernel=self._geo_kernel, slices=True
            )
            self._slices.append(tuple(self._leaf(t) for t in slices))
            h_b = h[:, :n_cells].reshape(-1, h.shape[-1])
            kv = model.kernel_reads[i].sources(h_b, self._walk, model._reads_compiled())
            self._sources.append(self._leaf(kv))
        self._frame = (
            tuple(self._leaf(t) for t in model._frame_anchors(h, log_w, r)) if model._needs_frame else None
        )
        ### prior_affine: the case's gains, from its tokens' last states.
        self._case = self._leaf(model._case_affine(h, log_w)) if model.prior_affine_head is not None else None

    @property
    def n_points(self) -> int:
        r"""The number of prediction points, :math:`Q`.

        Returns
        -------
        int
            :math:`Q`.
        """
        return int(self._query.shape[1])

    def _check_in_time(self) -> None:
        r"""Raise if a later :meth:`ISLA.query_chunks` call with ``ready`` was made
        on the device of this result of one: the second stream keeps what it made
        for the reads issued before its next call, and may write that memory after
        it (:class:`~physicsnemo.experimental.models.isla._second_stream.SecondStream`);
        or if this result's blocks replayed CUDA graphs (``compile_blocks``) and a later
        boundary side of its model replayed them again, writing over the state its
        chunks read."""
        if self._graphed_side is not None and self._model._graphed_sides != self._graphed_side:
            raise RuntimeError(
                "this QueryChunks' boundary side ran its blocks as CUDA graphs, and a later boundary side of its "
                "model replayed them, writing over the state its chunks read. Use every chunk and backward() "
                "before the next training step's boundary side, and clone what is to be kept."
            )
        if self._second is not None and self._second.calls != self._second_call:
            raise RuntimeError(
                "this QueryChunks came from query_chunks(ready=...), and a later such call was made on its "
                "device: the second stream may already reuse the memory of what it made for this one. Use "
                "every chunk and backward() before the next query_chunks(ready=...) call, or call without ready."
            )

    @functools.cached_property
    def pair_counts(self) -> Int[torch.Tensor, " n_points"]:
        r"""The number of (prediction point, boundary source) pairs of the boundary
        read that each prediction point reads, counted without making the pair
        lists. The counts depend on ``tree_read_theta``, the trees' leaf size and
        their split rule, and may change between releases.

        Returns
        -------
        torch.Tensor
            Integer tensor of shape :math:`(Q,)`.
        """
        self._check_in_time()
        return walk_pair_counts(self._walk)

    def spans(
        self, max_pairs: int | None = None, *, max_bytes: int | Literal["free"] | None = None
    ) -> list[tuple[int, int]]:
        r"""Split the prediction points into ranges of bounded pair counts, of
        bounded memory, or both.

        Parameters
        ----------
        max_pairs : int, optional, default=None
            The most walk pairs (:attr:`pair_counts`) a range may hold, a
            positive integer.
        max_bytes : int or "free", optional, default=None
            The most memory a range may take above what is allocated when it
            starts, as the model predicts it from its dimensions, the surface's
            connected pieces and this grad mode (with a gradient: the range's
            forward and backward, a training step's chunk; without: its forward).
            The prediction leaves out the geometry search's rows of the (point,
            piece) pairs within its band, which grow with the pieces near each
            point: weld coincident vertices to keep them few (class docstring,
            *Interior geometry*). Give one of the two bounds or both.
            ``"free"``: the memory of this process that the chunks can take now,
            on the chunks' CUDA device. First what no pool of the caching allocator
            holds (the device's free memory, within the process's memory fraction,
            ``torch.cuda.set_per_process_memory_fraction``), which needs no
            allocator snapshot; where that splits the points, also the memory the
            allocator holds reserved and unallocated, less what the chunks cannot
            take (the second, side and set-aside streams' idle memory and every
            private pool, the CUDA graphs' among them), from one snapshot
            (milliseconds). Off CUDA, or where the device does not report its free
            memory (``torch.cuda.mem_get_info`` missing or failing), the default
            chunks instead, as ``query_chunk_pairs="auto"`` takes them: at most
            ``max_pairs``, else ``2**28``, walk pairs each.

        Returns
        -------
        list[tuple[int, int]]
            Consecutive ranges ``(start, stop)`` that cover ``0`` to
            :attr:`n_points`, the fewest, filled from the start, each within every
            bound given. A point with more pairs than ``max_pairs`` is alone in its
            range.

        Raises
        ------
        ValueError
            If neither bound is given, ``max_pairs`` is not a positive integer, or
            ``max_bytes`` is neither an integer nor ``"free"``.
        torch.OutOfMemoryError
            If one point alone is predicted to take more than ``max_bytes``.
        """
        if max_pairs is None and max_bytes is None:
            raise ValueError("spans takes a bound: max_pairs, max_bytes or both")
        if max_pairs is not None:
            max_pairs = _integer_knob("max_pairs", max_pairs)
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, (numbers.Integral, str, type(None))):
            raise ValueError(f"max_bytes is a number of bytes or 'free'; got {max_bytes!r}")
        if isinstance(max_bytes, str):
            if max_bytes != "free":
                raise ValueError(f"max_bytes is a number of bytes or 'free'; got {max_bytes!r}")
            return self._spans_in_free_memory(max_pairs)
        n = self.n_points
        if n == 0:
            return [(0, 0)]
        ### Every point in one range where it is within every bound (the common case: one read of
        ### the total, not every point's running count).
        total = int(self.pair_counts.sum())
        if (max_pairs is None or total <= max_pairs) and (max_bytes is None or self._chunk_bytes(total, n) <= max_bytes):
            return [(0, n)]
        cum = self.pair_counts.cumsum(0).cpu()
        ### A range's pairs are its cost under max_pairs.
        pairs = [] if max_pairs is None else [(cum, 1, 0, max_pairs)]
        if max_bytes is None:
            tiers = [pairs]
        else:
            ### A range's cost is each stage's, linear in its pairs and points (_chunk_bytes), with
            ### the pair indices' width as the pair plan takes it: a range of 2**31 pairs or more
            ### costs the wide rate, so the narrow rate bounds a range only below that.
            index = torch.arange(1, n + 1)
            tiers = [
                pairs + [(a * cum + b * index, a, b, max_bytes - c) for a, b, c in self._chunk_cost(wide)]
                for wide in (False, True)
            ]
        spans, start = [], 0
        while start < n:
            base = int(cum[start - 1]) if start else 0
            narrow = start + 1
            for wide, stages in enumerate(tiers):
                ### Within every bound and at every stage: the nearest stop of theirs.
                stop = min(
                    int(torch.searchsorted(keys, bound + a * base + b * start, right=True)) for keys, a, b, bound in stages
                )
                stop = max(stop, start + 1)
                if wide or max_bytes is None or int(cum[stop - 1]) - base < 2**31 or stop == start + 1:
                    break
                ### The narrow rate holds up to the last stop below 2**31 pairs.
                narrow = max(min(stop, int(torch.searchsorted(cum, base + 2**31 - 1, right=True))), narrow)
            stop = max(stop, narrow)
            if max_bytes is not None and stop == start + 1:
                need = self._chunk_bytes(int(cum[start]) - base, 1)
                if need > max_bytes:
                    raise torch.OutOfMemoryError(
                        f"ISLA: prediction point {start} alone is predicted to take {need / 2**30:.2f} GiB, "
                        f"over max_bytes {max_bytes / 2**30:.2f} GiB"
                    )
            spans.append((start, stop))
            start = stop
        return spans

    def _spans_in_free_memory(self, max_pairs: int | None) -> list[tuple[int, int]]:
        r""":meth:`spans` with ``max_bytes="free"`` (its docstring)."""
        device = self._query["points"].device
        default = _QUERY_CHUNK_PAIRS if max_pairs is None else max_pairs
        if device.type != "cuda":
            return self.spans(default)
        try:
            free, total = torch.cuda.mem_get_info(device)
        except (AttributeError, RuntimeError):
            return self.spans(default)
        ### First within what no pool holds: no snapshot. The figure of free memory adds the
        ### allocator's unallocated memory less the part the chunks cannot take, which is never
        ### more than all it reserves, so the plan is that of a rule that always reads it.
        reserved = torch.cuda.memory_reserved(device)
        first = min(free, int(torch.cuda.get_per_process_memory_fraction(device) * total) - reserved)
        try:
            spans = self.spans(max_pairs, max_bytes=first)
            if len(spans) == 1:
                return spans
        except torch.OutOfMemoryError:
            spans = None
        figure = self._free_bytes()
        if figure is None:
            return self.spans(default)
        if spans is not None and figure == first:
            return spans
        return self.spans(max_pairs, max_bytes=figure)

    def _chunk_bytes(self, n_pairs: int, n_points: int) -> int:
        r"""The memory a chunk of prediction points is predicted to take above what
        is allocated when it starts.

        In the current grad mode: with a gradient, the chunk's forward and its
        backward pass (a training step's chunk: what its forward keeps for the
        backward, and the backward's own work); without, its forward. In the dtype
        the chunks compute in (autocast's at :meth:`ISLA.query_chunks`, else the
        parameters'). The terms follow from the model's dimensions: per pair, the
        pair plan's indices, the kernel basis and, with a gradient, its gradient and
        the read's per-pair work in its backward; per point, the activations of the
        width ``hidden`` that each of the ``n_layers`` blocks keeps or has live at
        once, and the tree read's own state, and, on a surface of several connected
        pieces, the geometry search's table of each point and piece; and, with a
        gradient, the gradients of what the chunks read of the boundary side, made at
        the first chunk's backward. Not counted: the search's rows of the (point,
        piece) pairs within its band, which grow with the pieces near each point
        (class docstring, *Interior geometry*).

        Parameters
        ----------
        n_pairs : int
            The chunk's walk pairs (a sum of :attr:`pair_counts`).
        n_points : int
            The chunk's prediction points.

        Returns
        -------
        int
            Bytes.
        """
        stages = self._chunk_cost(max(n_pairs, n_points) >= 2**31)
        return max(per_pair * n_pairs + per_point * n_points + fixed for per_pair, per_point, fixed in stages)

    def _chunk_cost(self, wide: bool) -> list[tuple[int, int, int]]:
        r""":meth:`_chunk_bytes`' rates, per stage of a chunk whose peak may come at
        any of them: ``(bytes per pair, bytes per point, fixed bytes)``, the pair plan's
        indices 64-bit when ``wide`` (2**31 pairs or points or more, as
        ``PairPlan.build`` narrows them). The last stage is the chunk's geometry
        search's dense tables over the surface's pieces (:attr:`_piece_bytes`)."""
        m = self._model
        e = self._dtype.itemsize  # the chunks' activations, the kernel basis and the points' queries
        ### What the tree read accumulates and its backward works in, and LayerNorm's outputs under autocast:
        ### float32, or the chunks' dtype where wider.
        f32 = torch.promote_types(self._dtype, torch.float32).itemsize
        idx, offset = (8 if wide else 4), torch.int64.itemsize
        heads, basis, width = KERNEL_READ_HEADS, KERNEL_READ_BASIS, m.hidden
        ### Per point and block, the tree read's queries and values (key and value channels of a
        ### source), in the chunks' dtype.
        kv = heads * KERNEL_READ_KEY + KERNEL_READ_WIDTH
        if torch.is_grad_enabled():
            ### Per pair: the plan by point and by source with each pair's by-source position
            ### (qi, bj, perm, qi_by_b, inv), the kernel basis and its gradient's running sum, one
            ### block backward's logit gradients (two per head, float32), and the measured rest.
            pad_bytes, pad_values = _CHUNK_UNATTRIBUTED_PAIR
            per_pair = 5 * idx + 2 * basis * e + 2 * heads * f32 + pad_bytes + pad_values * e
            ### Per point, every block's kept activations (compiled or eager), the read's query and
            ### output projection inputs (kv, chunks' dtype), its output and log-sum-exp and the
            ### points' slice logits and mixing weights (float32); one block backward's query and
            ### kernel-weight gradients (float32); and the plan's offset.
            if m.compile_blocks:
                kept = _CHUNK_KEPT_WIDTHS * width * e
            else:
                widths, hidden_widths = _CHUNK_KEPT_WIDTHS_EAGER
                kept = (widths + hidden_widths * m.mlp_ratio) * width * f32
            per_layer = kept + kv * e + (KERNEL_READ_WIDTH + heads + 2 * m.n_slices) * f32
            per_point = m.n_layers * per_layer + heads * (KERNEL_READ_KEY + basis) * f32 + offset
            ### Fixed: the gradients of every block's sources' keys and values (the chunks' dtype),
            ### made at the first chunk's backward and kept, and one block backward's work on them
            ### (their gradients and per-source parts in float32, and their table's gradient taken
            ### as its key and value slices').
            n_sources = sum(self._walk.n_cells + f.n_nodes for f in self._walk.forests)
            fixed = n_sources * (m.n_layers * kv * e + (2 * kv + 1) * f32 + 2 * kv * e) + _CHUNK_UNATTRIBUTED_BYTES
            return [(per_pair, per_point, fixed), (0, self._piece_bytes, fixed)]
        ### Without a gradient the peak is at one of two stages. Making the pairs: the walk's
        ### lists (64-bit), the plan's indices and the kernel basis; per point the plan's offset
        ### and the points' token states (float32 at most).
        lists = (2 * offset + 2 * idx + basis * e, offset + width * f32, _CHUNK_UNATTRIBUTED_BYTES)
        ### The blocks: the plan and the basis; per point a block's live activations, its slice
        ### logits and mixing weights and the read's output and log-sum-exp (float32), the read's
        ### queries, and the plan's offset.
        live_e, live_f32 = _CHUNK_LIVE_WIDTHS
        if not (self._autocast and e < f32 and self._query["points"].is_cuda):
            live_e += 2 * m.mlp_ratio + 1
        live = width * (live_e * e + live_f32 * f32) + (2 * m.n_slices + KERNEL_READ_WIDTH + heads) * f32
        blocks = (2 * idx + basis * e, live + heads * KERNEL_READ_KEY * e + offset, _CHUNK_UNATTRIBUTED_BYTES)
        return [lists, blocks, (0, self._piece_bytes, _CHUNK_UNATTRIBUTED_BYTES)]

    @functools.cached_property
    def _piece_bytes(self) -> int:
        r"""The bytes per point of a chunk's geometry search's dense tables over the
        surface's connected pieces (:func:`_piece_bytes`), a stage of
        :meth:`_chunk_cost` before the chunk's pairs: 0 where the chunks measure no
        geometry (it was measured with the inputs) or the surface is one piece."""
        if self._geometry is not None:
            return 0
        return _piece_bytes(self._surface, self._query["points"].dtype)

    def _free_bytes(self) -> int | None:
        r"""The memory the device can give the chunks now (:func:`_free_bytes` of
        the chunks' device): its free memory, within the process's memory fraction
        (``torch.cuda.set_per_process_memory_fraction``), and the memory the caching
        allocator holds unallocated, less what the chunks cannot take (what the
        device's second, side and set-aside streams hold idle, and the private pools,
        the compiled blocks' CUDA graphs' among them). Reading it takes the
        allocator's snapshot (milliseconds).

        Returns
        -------
        int or None
            Bytes; ``None`` off CUDA, or where the device does not report its free
            memory (``torch.cuda.mem_get_info`` missing or failing).
        """
        return _free_bytes(self._query["points"].device)

    def _output_bytes(self) -> int:
        r"""The bytes of one prediction point's outputs: every output field's
        components, at most :math:`d^r` for rank :math:`r`, in float32 or wider."""
        m = self._model
        size = torch.promote_types(self._dtype, torch.float32).itemsize
        return size * sum(m.n_spatial_dims**spec.rank for spec in m.output_schema.values())

    def _leaf(self, t: torch.Tensor) -> torch.Tensor:
        if not self._detach:
            return t
        leaf = t.detach().requires_grad_(t.requires_grad)
        self._roots.append(t)
        self._leaves.append(leaf)
        return leaf

    def for_model(self, model: ISLA) -> "QueryChunks":
        r"""This case's chunks for ``model``, another model of this one's
        configuration that may differ in its weights, such as another member of an
        ensemble: ``model.query_chunks`` of the same inputs, made from this object's
        case inputs and forest structures, which read no parameter. It runs
        ``model``'s boundary side. Its chunks and this object's can also share each
        range's geometry and pair lists, through an internal hand-over. For
        prediction: both models are in eval mode, in which the boundary tokens' draw
        is fixed (in training each call draws its own).

        In prediction, where it fits, a case's chunks make the surface's side of
        their geometry once and hold it, and every model's chunks read the one held
        until the chunk of the last points lets it go. Members run one after another
        (each member's spans, then the next member's) gain from it in the first
        member alone: the others' chunks each make their own, as they would without
        it. Running each span through every member before the next span shares it
        with them all, up to the last span, where the first member lets it go. The
        outputs are the same either way.

        Parameters
        ----------
        model : ISLA
            An interior ISLA of this object's model's class in eval mode, built with
            equal arguments, with equal knobs (``n_boundary_tokens`` and
            ``tree_read_theta``; ``query_chunk_pairs`` is ``forward``'s alone),
            execution choices, parameter dtype and device.

        Returns
        -------
        QueryChunks
            ``model``'s chunks of this case; their outputs equal those of
            ``model.query_chunks`` of this object's inputs, in every bit where the
            kernels are deterministic.

        Raises
        ------
        ValueError
            If either model is in training mode, or ``model`` differs from this
            object's model in anything but its parameters and buffers.
        """
        self._check_in_time()
        lead = self._model
        if not isinstance(model, ISLA) or model.training or lead.training:
            raise ValueError(
                "for_model takes an ISLA, and both models in eval mode: in training each call draws its own "
                "boundary tokens"
            )
        differ = [
            what
            for what, same in (
                ("class", type(model) is type(lead)),
                ("constructor arguments", model._args == lead._args),
                ("knobs", all(getattr(model, k) == getattr(lead, k) for k in ("n_boundary_tokens", "tree_read_theta"))),
                ("execution choices", all(getattr(model, k) == getattr(lead, k) for k in _KERNEL_CHOICES)
                 and [b.fuse_gelu for b in model.blocks] == [b.fuse_gelu for b in lead.blocks]),
                ("parameter dtype or device", (model.head.weight.dtype, model.head.weight.device) == (lead.head.weight.dtype, lead.head.weight.device)),
            )
            if not same
        ]  # fmt: skip
        if differ:
            raise ValueError(
                f"for_model takes a model that differs from this one's only in its weights; it differs in its "
                f"{', '.join(differ)}"
            )
        return QueryChunks(
            model, self._inputs, _structures=self._structures, _geometry=self._geometry, _second=self._second,
            _prepared=self._prepared,
        )  # fmt: skip

    def _shared(self, start: int, stop: int) -> "_ChunkShared":
        r"""What the prediction points ``start`` to ``stop`` read that depends on no
        parameter: their geometry (signed distance and direction) and each forest's
        pair lists. In prediction (on CUDA, eval mode, no graph) with the chunks of
        :meth:`ISLA.query_chunks`, made on the device's second stream (class docstring).

        Parameters
        ----------
        start, stop : int
            The range of prediction points, as in ``prediction_points[start:stop]``.

        Returns
        -------
        _ChunkShared
            The range's tensors, which :meth:`__call__` takes as ``_shared``, in this
            object and in every :class:`QueryChunks` that :meth:`for_model` made
            from it or from the object it came from, in the same grad mode. They may
            be used for as long as they are held. Pass it back as it is: its fields
            are not part of the API.
        """
        self._check_in_time()
        grad, ready = torch.is_grad_enabled(), self._walked
        partial = self._geometry is None and (start, stop) != (0, self.n_points)
        ### (not under torch.compile, which cannot trace the allocator's snapshot)
        if partial and not grad and not self._model.training and not self._prepared["decided"] and not is_tracing():
            self._hold_surface(start, stop)
            if ready is not None:
                ### (the second stream reads what this stream made of the surface)
                ready = torch.cuda.current_stream(self._query["points"].device).record_event()

        def work() -> tuple:
            geometry = None if self._geometry is None else tuple(t[start:stop] for t in self._geometry)
            if geometry is None:
                points = self._query[:, start:stop]["points"][0]
                geometry = self._model._points_geometry(points, self._surface, self._prepared["surface"])
            return geometry, walk_range_lists(self._walk, start, stop)

        if ready is None or grad or self._model.training:
            geometry, lists = work()
        else:
            geometry, lists = second_stream(self._query["points"].device).hand_over(ready, work)
        if stop == self.n_points:
            ### (the chunk of the last points lets it go, before its own network part and
            ### whatever the caller does after the chunks)
            self._prepared["surface"] = None
        return _ChunkShared(geometry, lists, (start, stop), self._inputs, grad)

    def _hold_surface(self, start: int, stop: int) -> None:
        r"""Decide, at the first prediction chunk that measures some of the points (the
        points ``start`` to ``stop``), whether the chunks share the surface's side of
        their geometry (``ISLA._prepared_surface``), and make it, on the current
        stream, where they do. The chunk of the last points lets it go
        (:meth:`_shared`).

        The outputs are the same in every bit either way: the choice sets time and
        memory alone. The surface's side is made only where the memory the device can
        still give the chunks (:meth:`_free_bytes`) covers its size (an upper bound from
        the surface's counts, ``prepared_bytes``) and this chunk's predicted working
        set (:meth:`_chunk_bytes`), and kept only where that memory, with it held,
        still covers the working set; not where that memory is unknown (off CUDA), nor
        where making it runs out of memory. A later chunk that runs out of memory
        while it is held lets it go and runs again (:meth:`_fields`). So holding it
        moves a case's peak only where the peak fits; else every chunk makes its own,
        as it would without it."""
        state = self._prepared
        state["decided"] = True
        free, (points, cells) = self._free_bytes(), self._surface
        working = None if free is None else self._chunk_bytes(int(self.pair_counts[start:stop].sum()), stop - start)
        ### (not made where it would not fit: the allocator then sees what it would see without it)
        if free is None or free < prepared_bytes(cells.shape[0], points.shape[0], points.shape[1]) + working:
            return
        try:
            made = self._model._prepared_surface(self._query[:, start:stop]["points"][0], self._surface)
        except torch.OutOfMemoryError:
            return
        if self._free_bytes() >= working:
            state["surface"] = made

    def __call__(self, start: int, stop: int, *, _shared: "_ChunkShared | None" = None) -> Mesh:
        r"""The output of the prediction points ``start`` to ``stop``.

        Parameters
        ----------
        start, stop : int
            The range of prediction points, as in ``prediction_points[start:stop]``.

        Returns
        -------
        Mesh
            The point-cloud ``Mesh`` that ``ISLA.forward`` returns, restricted to
            those points: its rows equal ``ISLA.forward``'s up to summation
            order, differentiable in the parameters and the leaves.
        """
        ### _shared (internal): the range's parameter-free part (_shared), from this object or
        ### another of the same case inputs (for_model), None: made here; another range's or
        ### case's raises a ValueError.
        points = self._out_points[start:stop]
        return Mesh(
            points=points, point_data=self._fields(start, stop, _shared)[0].to(points.device), global_data=self._global_td
        )

    def _fields(self, start: int, stop: int, shared: "_ChunkShared | None" = None) -> TensorDict:
        r"""The declared output fields of the prediction points ``start`` to ``stop``.

        A chunk that runs out of memory while the chunks hold the surface's side of
        their geometry (:meth:`_hold_surface`, whose check reads the first such
        chunk's predicted working set, not a later, larger one's) lets it go and runs
        again, as it would without it: the same outputs, in every bit.

        Parameters
        ----------
        start, stop : int
            The range of prediction points, as in ``prediction_points[start:stop]``.
        shared : _ChunkShared, optional, default=None
            As in :meth:`__call__`.

        Returns
        -------
        TensorDict
            The output fields, keyed as the ``point_data`` of :meth:`__call__`'s
            ``Mesh``, with batch size ``(1, stop - start)``.
        """
        try:
            return self._chunk_fields(start, stop, shared)
        except torch.OutOfMemoryError:
            if self._prepared["surface"] is None:
                raise
        self._prepared["surface"] = None
        return self._chunk_fields(start, stop, shared)

    def _chunk_fields(self, start: int, stop: int, shared: "_ChunkShared | None" = None) -> TensorDict:
        r""":meth:`_fields`, one attempt."""
        self._check_in_time()
        if shared is None:
            shared = self._shared(start, stop)
        elif shared.span != (start, stop) or shared.case is not self._inputs or shared.grad != torch.is_grad_enabled():
            case = "this" if shared.case is self._inputs else "another"
            raise ValueError(
                f"_shared holds points {shared.span} of {case} case, made with grad {'on' if shared.grad else 'off'}, "
                f"for points {(start, stop)} of this one with grad {'on' if torch.is_grad_enabled() else 'off'}: pass "
                "_shared(start, stop) of this object or of one made with it by for_model, in this grad mode"
            )
        m = self._model
        q_tokens, q_wall = m._query_tokens(
            self._query[:, start:stop], self._surface, self._log_w, self._g_unit, self._g_scalars, self._gauge, self._like,
            shared.geometry,
        )  # fmt: skip
        pairs = walk_range_pairs(
            m.kernel_basis,
            walk_points_range(self._walk, start, stop, q_tokens["n_hat"], q_wall, q_tokens["r"], shared.lists),
            log_shift=self._log_shift,
            condition_shift=self._condition_shift,
        )
        ### The pairs hold what they need of the lists: a chunk made here holds them no longer than before.
        shared = None
        h = q_tokens["h"]
        vecs, tens = q_tokens.get("vecs", None), q_tokens.get("tens", None)
        ### In prediction each tree read's update joins h inside the next block's read (its delta),
        ### and the last one before the head: the same sums, without a pass over h for each.
        fold, delta = not torch.is_grad_enabled(), None
        for i, read in enumerate(m._block_read_callables()):
            h = read(
                h, self._slices[i], q_tokens["r"], q_tokens["n_hat"], q_tokens["g_hat"], _EPS, vecs, tens,
                geo_kernel=self._geo_kernel, delta=delta,
            )  # fmt: skip
            read_args = (self._sources[i], h.reshape(-1, h.shape[-1]), pairs, m._reads_compiled())
            if self._carried is not None and i == len(m.kernel_reads) - 1:
                ### The last read also gives every head's carried vectors, (B, Q, H, 2 + P', d).
                delta, carried = m.kernel_reads[i].read(*read_args, carried=self._carried)
                q_tokens.set("carried", carried.unflatten(-1, (-1, m.n_spatial_dims)).unflatten(0, h.shape[:2]))
            else:
                delta = m.kernel_reads[i].read(*read_args)
            delta = delta.view_as(h)
            if not fold:
                h, delta = h + delta, None
        if delta is not None:
            h = h + delta
        q_tokens.set("h", h)
        query = self._query[:, start:stop] if m.prior_residual else None
        return m._redimensionalize(m._head(q_tokens, self._frame), self._scales, query, self._case)

    def backward(self) -> None:
        r"""Run the boundary side's backward pass.

        Carries the gradients that the chunks' backward passes accumulated in the
        leaves through the boundary side once, so the parameters' gradients are
        those of the unchunked step whose loss is the sum of the chunks'. Releases
        the boundary side's graph; call it once, after every chunk's backward pass.

        Returns
        -------
        None
            The gradients accumulate in the parameters' ``.grad``.
        """
        self._check_in_time()
        roots = [(t, leaf.grad) for t, leaf in zip(self._roots, self._leaves) if leaf.grad is not None]
        self._roots, self._leaves = [], []
        if roots:
            torch.autograd.backward([t for t, _ in roots], [g for _, g in roots])
