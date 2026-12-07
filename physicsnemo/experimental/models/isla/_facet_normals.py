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

r"""ISLA's prediction-point direction from interpolated normals.

:func:`interpolated_normal_geometry` gives the prediction points the signed distance
of :func:`~physicsnemo.experimental.models.isla._geometry._signed_geometry`,
unchanged, and in place of its closest-point direction :math:`u` a direction
:math:`N(x)` interpolated from the cells' corner normals, blended over the
surface's pieces (*The blend over the pieces*). :math:`u` is constant in a
cell's region and turns by the facets' angle across an edge's wedge and a vertex's
cone, so its derivative jumps where those regions meet; :math:`N` does not step
where they meet (cell, edge, vertex), at every kind of edge and vertex, borders
included, except at non-manifold edges (*Where it keeps the closest-point
direction*), at ties (*At a tie*) and at the vertex rule's two limits (a vertex on
an exactly straight crease whose sides are not flat, and a corner of a vertex's
cone where three or more edges' planes meet), and spreads the turn over the cells.
On an edge or at a vertex it is the closest-point direction turned by less than 90
degrees, so it never points away from the query (*No turn away from the query*).
Both properties assume that every edge's two cells agree in orientation, as on a
consistently oriented surface (*Limits of the edge and vertex rules*). It is built
from the same closest cell and barycentric weights as :math:`u`, on the same welded
canonical cells, from the boundary surface alone: triangles in three dimensions,
segments in two.

*Corner normals.* For each cell :math:`f` and corner vertex :math:`v`

.. math::

    N_{f,v} = \operatorname{normalize}\Bigl(\sum_{g \ni v} \theta_{g,v}\,
    w(n_f \cdot n_g)\, n_g\Bigr), \qquad w(c) = \max(0, c)^2,

over the cells :math:`g` at :math:`v` (:math:`f` among them), with
:math:`\theta_{g,v}` the angle of :math:`g` at :math:`v` (Thuermer and Wuethrich,
1998); in two dimensions every segment weighs one. The weight is 1 between coplanar
cells and falls smoothly to 0 at 90 degrees and beyond, so the corner normals are a
smooth surface's vertex normals where the facets turn little, and a cell's own
normal at a vertex whose other cells all turn from it by 90 degrees or more (a
cube's corner), with no crease angle between. :math:`\max(0, c)^2` is the lowest
power of :math:`c` whose weight is :math:`C^1` at 90 degrees, so the corner normals
stay :math:`C^1` in the shape where two cells cross 90 degrees. A corner normal sums
the cell's own normal and normals within 90 degrees of it, so its *tilt*, its angle
from the cell's normal, is under 90 degrees.

*The direction*, by the closest feature, with :math:`\omega` the unit vector from the
closest point to the query. On an edge or at a vertex :math:`N` is :math:`\omega`
(on an edge off its arc by rounding, the arc's nearer end, below) turned by a tilt
:math:`\xi`, a tangent vector of the sphere of directions at :math:`\omega`: :math:`N
= \exp_\omega(\xi) = \cos|\xi|\, \omega + \sin|\xi|\, \xi / |\xi|`. The corner
normals give the tilts at the ends of the feature's set of directions,
:math:`\log_p(N)`, the tangent at :math:`p` toward :math:`N` of length their angle;
inside the set the tilts are carried to :math:`\omega` by parallel transport, which
keeps their length, and blended by arc length:

- inside cell :math:`f`: :math:`\operatorname{normalize}(\sum_i b_i N_{f,i})`, with
  :math:`b` the closest point's barycentric weights (in two dimensions the
  interpolation of the segment's two end normals at the closest point's parameter);
- inside an edge of cells :math:`f, g` at parameter :math:`t` (in two dimensions: at
  a vertex of segments :math:`f, g`), with :math:`N_f(t)` the interpolation of
  :math:`f`'s two corner normals along the edge (in two dimensions its end normal
  there), the *edge rule* (:func:`_edge_tilt`). The directions from which a point of
  the edge is closest make an arc of the circle normal to the edge's direction
  :math:`e` (:math:`f`'s directed edge, with :math:`f`'s interior on its left about
  :math:`n_f`): with :math:`\Phi = \operatorname{atan2}(e \cdot (n_f \times n_g), n_f
  \cdot n_g)` the signed angle about :math:`e` from :math:`n_f` to :math:`n_g`, one
  of the two arcs that turn :math:`s n_f` by :math:`\Phi` about :math:`e` to :math:`s
  n_g` (a convex edge seen from outside, :math:`s = 1`, or a concave one from
  behind, :math:`s = -1`), the one whose middle :math:`s m` is nearer :math:`\omega`
  (:math:`m` is :math:`n_f` turned by :math:`\Phi / 2`, and :math:`s =
  \operatorname{sign}(\omega \cdot m)`, :math:`\operatorname{sign}(0) = +1`). The
  rule reads :math:`\omega` at :math:`r`, :math:`\omega` itself on the arc and the
  arc's nearer end off it (where the search's closest feature is the edge only by
  rounding, as on a flat edge's arc of zero length). With :math:`\tau \in [0, 1]` the
  place of :math:`r` along the arc (its angle from the middle over :math:`\Phi`,
  plus 1/2; 1/2 at :math:`\Phi = 0`, where the two cells' values agree), the ends'
  tilts :math:`\xi_f = \log_{s n_f}(s N_f(t))` and :math:`\xi_g = \log_{s n_g}(s
  N_g(t))` have components :math:`(a, b)` on the frame :math:`(e, e \times p)`,
  parallel along the arc, and

  .. math::

      N = \exp_r(a\, e + b\, e \times r), \qquad (a, b) = (1 - \tau)
      (a_f, b_f) + \tau (a_g, b_g),

  the arc's value where it reads :math:`\omega`: off the arc, its end's, the
  neighbouring cell's own value at the edge, so the direction does not follow the
  search's choice between a cell and its edge.
  It is :math:`f`'s value :math:`s N_f(t)` where the arc meets :math:`f`'s region
  and :math:`g`'s at the other end, :math:`\omega` itself where the corner normals
  are the cells' own (at an edge of 90 degrees or more between flat neighbourhoods,
  as on a cube), and exact for a constant normal in the plane normal to the edge and
  for normals turning about the edge. A border edge (of one cell) is the half turn from the cell's front to its
  back: :math:`n_g = -n_f`, :math:`N_g = -N_f`, :math:`\Phi = \pi`. In two dimensions
  :math:`e` is the axis out of the plane, so :math:`N` is :math:`r` turned by
  :math:`(1 - \tau) \psi_f + \tau \psi_g`, with :math:`\psi` the ends' signed tilt
  angles (:func:`_vertex_turn`); a free end of a segment is the half turn through the
  direction out of the end, where the end normal is the segment's own, so there
  :math:`N = \omega`;
- at a vertex (three dimensions), the *vertex rule* (:func:`_cone_direction`). With
  :math:`e` the unit directions of the vertex's edges, the directions from which the
  vertex is the closest point make its cone :math:`K = \{w : w \cdot e \le 0` for
  every edge :math:`e\}`, an intersection of half-spaces, so convex. Where it is
  pointed and has an interior it is a convex spherical polygon, each of whose sides
  lies on the plane normal to one edge, inside that edge's arc: the side is where
  :math:`K` meets that edge's region. Each corner :math:`c` of a side carries the
  tilt :math:`\xi_c` of the side's edge rule there (at a corner that is a cell's
  normal, the tilt toward that cell's corner normal, exactly; at a non-manifold
  edge, none). The rule carries them to :math:`\omega` by parallel transport
  :math:`P_c` and interpolates them over :math:`K` by mean-value coordinates in
  :math:`\omega`'s exponential chart (Floater, 2003, at the corners' images there;
  the spherical ones of Langer, Belyaev and Seidel, 2006, take :math:`\sin r` for
  :math:`r`):

  .. math::

      \xi = \frac{\sum_s \tan\frac{a_s}{2}\, \bigl(P_{c_a} \xi_a / r_a + P_{c_b} \xi_b /
      r_b\bigr)}{\sum_s \tan\frac{a_s}{2}\, \bigl(1 / r_a + 1 / r_b\bigr)}, \qquad N =
      \exp_\omega(\xi),

  over :math:`K`'s sides from corner :math:`c_a` to :math:`c_b`, with :math:`a_s` the
  angle the side subtends at :math:`\omega` and :math:`r` a corner's angle from
  :math:`\omega`. Inside a convex polygon the weights are positive, and toward a
  side they become the arc-length interpolation of its corners, along which
  transport keeps the edge's parallel frame, so on a side the rule is that side's
  edge rule, and at a corner that is a cell's normal it is that cell's corner
  normal: the direction meets each edge's region and each cell's. Where the corner
  normals are the cells' own (a cube's corner) every tilt is zero and :math:`N =
  \omega`. In two dimensions the cone is the arc between the two segments' normals,
  and this rule is the edge rule above. One formula covers convex, saddle and fold
  vertices, vertices on a border and vertices where cones meet; it needs no order of
  the cells around the vertex. :math:`K`'s corners are the directions :math:`s (e_a
  \times e_b)` with :math:`s (e_a \times e_b) \cdot e_i \le 0` for every edge
  :math:`i` (and some product nonzero). Which of them are corners, which planes hold
  sides, and whether :math:`K` has an interior (every edge's constraint holds
  strictly at some corner) follow from the exact signs of the orientations of the
  vertex and three of its neighbours (:func:`_orientations`), so they carry no
  rounding; each corner's direction is its edges' cross product with every
  component's sign exact (:func:`_edge_cross`), so it lies in :math:`K` to rounding
  even where two edges are nearly antiparallel. The rule branches only at exact
  degeneracies, each taking its limit: :math:`\omega` at a corner takes its tilt,
  and on a side between its corners that side's interpolation; outside :math:`K` by
  rounding (a side's :math:`\omega \cdot e > 0`) it takes the tilt of the most
  violated side's edge, read where :math:`\omega` meets that edge's arc (projected on
  the edge's normal plane, at the arc's nearer end off the arc) and carried to
  :math:`\omega`, the limit from that edge's region; a corner off its edge's arc by
  rounding takes the arc's nearer end; a side of zero length (where three or more
  edges' planes meet) is no side. A cone with no interior (a flat vertex's line, a
  straight crease's wedge in a plane, a single direction, or none) is reached at
  ties, by rounding, and exactly in the normal plane of a vertex on an exactly
  straight crease (as at points of a grid aligned with the crease), and where the
  vertex's cells are coplanar on a border (a flat sheet's border, or a border
  vertex of one cell), where it is a lune (not pointed). Such a vertex takes the
  tilt of the edge with the largest :math:`\omega \cdot e`, read and carried in the
  same way: the limit from the region of the edge the query is nearest to, and on
  such a border (where every tilt is zero) the closest-point direction, as beside
  it.

  The rule has two limits of its own. At a corner of :math:`K` where three or more
  edges' planes meet, the sides that end there carry their own edges' tilts, which
  differ where those edges' tilts do: the direction's limit at that corner depends
  on the direction of approach, and at the corner it takes one side's tilt. The
  corner lies on a medial surface (a tie between those edges), where the
  closest-point direction already jumps. And at a vertex on an exactly straight
  crease whose sides are not flat (two of its edges exactly opposite, and the
  cells beside them not coplanar), the cone has no interior: it is the crease's
  normal plane, where the two crease edges' limits differ (their cells' corner
  normals at the vertex differ), so the direction steps across that plane by their
  difference, and in the plane, where both edges have :math:`\omega \cdot e = 0`,
  the edges' order picks one of them, the one choice the rules leave to the
  numbering. Either step is of the corner normals' differences there; a choice by
  the geometry alone would need an order of directions (a global frame), and an
  average of the two would be a patch over the tie. Cones with no interior take the
  limit above, which needs the exact predicate.

*No turn away from the query.* Every tilt the rules blend is under 90 degrees: a
corner normal's is (*Corner normals*), and so is that of an interpolation of two of
them along an edge, which stays within the larger. The edge rule's :math:`(a, b)` is
a convex combination of the ends' on an orthonormal frame, and the vertex rule's
weights are positive, with transport keeping lengths, so the tilt is no longer than
the longest tilt blended: on edges, inside cones, and on the guards' rows (outside
:math:`K` by rounding, cones with no interior), whose tilt is carried to
:math:`\omega`. So :math:`N \cdot \omega = \cos|\xi| > 0` at vertices, and on edges
:math:`N \cdot \omega \ge \cos(|\xi| + \angle(\omega, r))`: :math:`\cos|\xi|` on
the arc, where :math:`r = \omega`, and off it short of that by an angle of the
search's rounding. :math:`N` needs no orientation toward the query (inside a cell it
is oriented by the cell's side, as :math:`u` is), and it cannot step from :math:`N`
to :math:`-N`. At an edge whose two cells disagree in orientation, though,
:math:`\omega` can lie far off the arc, and there :math:`N` can turn away from the
query and step to nearly :math:`-N` (*Limits of the edge and vertex rules*).

*Limits of the edge and vertex rules.* The edge rule assumes that the edge's two
cells agree in orientation (:math:`g`'s directed edge, with :math:`g`'s interior on
its left about :math:`n_g`, is :math:`-e`), as every edge of a consistently oriented
surface does. Where they do not (both cells run the edge the same way, as in a soup
of triangles), the rule's arc between :math:`\pm n_f` and :math:`\pm n_g` is not
the edge's region: :math:`\omega` can lie far off it and is read at its nearer end,
so :math:`N` is the value of that end's cell at the edge, and it can step inside the
edge's region and turn away from the query. An edge whose two cells lie exactly on
each other (:math:`n_g = -n_f` exactly, not a border: a zero-thickness fold) has
:math:`\Phi = \pm\pi` by the sign of a zero, so its region is the half turn on one
side or the other (a sheet or a crack), and within rounding of it the side follows
the rounding; the search ties there anyway, between coincident cells. The rules
reproduce a constant normal in the plane normal to an edge and normals turning about
the edge, but not every linear
map of the direction, as an interpolation of the normals' values over each region
would.

*The blend over the pieces*
(:func:`~physicsnemo.experimental.models.isla._geometry._blend_pieces`). The
direction of a query is the smooth direction's blend over the connected pieces of
the surface within 3 times its distance, each weighing its share of the largest
empty ball around the query (so the weights have no constant), with each piece's
term the interpolated normal from that piece's own closest point (its closest cell
and barycentric weights from the same search, read on the same tables) in place of
that point's closest-point direction. So where one piece is weighted the direction
is the interpolated normal, bitwise, and the blend makes it continuous across the
medial surfaces between pieces, where the nearest piece changes. A piece's term at
a closest-feature tie within that piece takes the tie's rule (*At a tie*), as the
nearest piece's does.

*The triangulation.* The direction depends on the cells around each vertex, by
design: a remesh of the same surface into other cells changes it (it converges as
the cells refine, as the corner normals do). Coincident copies of a cell (equal
vertices and orientation) are read as one cell (:func:`_first_copies`), so the
direction is invariant to duplicated cells; two cells of opposite orientation on
the same vertices (a zero-thickness sheet) stay two.

*At a tie.* Where several features tie for the closest point off the surface (the
search's certified tie, as at a medial surface or within rounding of a concave
edge between nearly coplanar cells), the direction is the least-norm point of the
hull of the tied cells' own directions, each by the rules above at that cell's
closest point, where the closest-point direction is the least-norm point of their
closest-point directions. So where a tie's band ends, and one of its cells is the
closest alone, the direction steps by at most the spread of the tied cells' values,
not by the facets' angle. On the surface a tie keeps the closest-point direction
(the least-norm point of the tied cells' normals). The tie's direction is a
function of the set of its values, and carries no gradient, as :math:`u` at a tie
does not.

*Where it keeps the closest-point direction.* On the surface :math:`\omega` is the
closest-point direction (the normal, or a tie's least-norm normal). It is
also :math:`u` where the closest cell has zero measure or no normal, and inside a
non-manifold edge (of three or more cells; in two dimensions at a vertex of more
than two segments), whose region the rule of two cells does not span. Such an edge
carries no tilt on the sides of the vertex cones it holds, so a vertex next to it
meets its region too. So the direction is finite everywhere, with a finite
derivative, and it steps (by the facets' angle, :math:`O(h)`) only where it changes
rule: on the boundaries of non-manifold edges' regions, and at ties on the surface
(off it, by at most the tied cells' values' spread: *At a tie*); and, by the
corner normals' differences there, at the vertex rule's two limits.

*Derivatives.* The barycentric weights, the edge parameter and :math:`\omega` take the
derivative of the closest point as it moves (a projection inside a cell, sliding
along an edge, fixed at a vertex), in the queries and the vertex positions, as
:math:`u` does; their values are the search's. The cells' normals, their corner
angles, the corner normals, the edges' directions and the cones' corners carry
their derivative in the vertex positions too (autograd records it only when the
vertices require a gradient). The rules' choices (which feature, which arc, a
cone's corners and sides) are piecewise constant. Where cells are exactly coplanar
the direction is Lipschitz in the vertices but not differentiable: an edge of zero
angle, or a cone's corner where three or more edges' planes meet, splits its weight
by the direction of the motion. Within one choice of the rules, and away from cells
at exactly 90 degrees to each other (where the corner normals' weight :math:`w` is
only :math:`C^1`), these derivatives hold to every order, second derivatives
included.

*Cost.* The tables are built in float64, from the cells alone: on a call's own, on
the cells the call reaches (:func:`_reached_cells`): every cell at a vertex of a
query's or a pair's closest cell, or of a cell tied for one off the surface; on a
surface prepared for many calls (:func:`prepared_surface`, where the vertices take
no gradient), once, on every cell, and each call then builds only its cones. Every
entry the direction reads (the closest cells' corner normals, normals, edges'
partners and their corner normals at those vertices, and those vertices' cones)
depends only on the cells at those vertices (a cell's coincident copies among them),
in their order, so it is the entry of the tables of the whole surface, bitwise, and
so are the direction and its gradients. The loops' round counts follow the tables'
cells' most corners at one vertex (the reached cells', or the whole surface's), at
least those of every vertex the direction reads, past which a round adds exact
zeros or repeats a least value. On CPU a corner
angle's, or an edge or vertex row's, last bit can follow its place in the call
(torch's vectorized ``atan2``, ``sin`` and ``cos`` take a call's last few elements
apart), so there the direction can move at
rounding with the other points measured together; on CUDA it cannot. A call's own
tables cost what the reached cells do, not the surface: sorts and gathers over
their corners and edges, after one pass over the surface's cells that finds them.
Each corner normal's sum runs over the corners at its vertex in a fixed order, one
slot offset per round up to the most corners at one vertex (a count read from the
device once per table). The cones are built only for the vertices the call's vertex
rows land on (the queries', the pairs' and the tied cells'): each vertex's edges,
every pair of them with every edge of the vertex, and the orientations' signs, padded
per vertex to the most edges at one of them. Their count goes as the cube of a vertex's edges, except
at a vertex whose edges lie in one plane (a flat vertex, whose cone has no
interior), which one exact test per edge decides with no pair read. The
orientations' coordinates and exact sums are built in chunks of the search's block
(``_geometry._SEARCH_PAIRS`` entries), so only their index and sign rows, a few
integers each, grow as that cube, as the time does. A vertex row's sides are summed
one slot at a time, so its bits do not depend on the padding (nor, on CUDA, on the
other vertices). Their sizes are a few counts read from the
device per call (and the exact sums' pass count where the float64 filter leaves a
sign undecided, and whether a vertex row takes a guard, which is otherwise not
evaluated), and no loop runs over cells, vertices or queries.
"""

import functools
import math
from typing import NamedTuple

import torch
import warp as wp
from jaxtyping import Float, Int

from physicsnemo.experimental.models.isla import _geometry_fast as geometry_fast
from physicsnemo.experimental.models.isla._geometry import (
    _N_SETUP,
    _NodeChildren,
    _WindingNode,
    _ORIENT_ERRBOUND,
    _SEARCH_PAIRS,
    _area_proven,
    _blend_pieces,
    _canonical_surface,
    _closest_features,
    _fake_setup,
    _packed_setup,
    _search_setup,
    _surface_normals,
    _unaliased,
    _weld,
    _welded_pieces,
    _cross_expansion,
    _grouped_min_norm,
    _rebuilt_features,
    _signed_geometry,
    _sum_signs,
    _two_product,
    _zero_area,
)
from physicsnemo.utils._index_tuple_ops import unique_rows

#: Shewchuk's (1997) bound on the rounding of a three-dimensional orientation
#: determinant evaluated in float64 from rounded coordinate differences, ``(7 + 56
#: e) e`` with ``e = 2^-53`` times its permanent (:func:`_orientations`).
_ORIENT3D_ERRBOUND = (7 + 56 * 2.0**-53) * 2.0**-53


class _VertexCones(NamedTuple):
    r"""The cones of the vertices the vertex rows of a call land on
    (:func:`_vertex_cones`), each vertex's edges padded to the most edges at one of
    them: the edge from vertex ``vertices[r]`` in slot ``k`` is ``edges[r, k]``."""

    vertices: torch.Tensor  # (U,) the vertices, in increasing order
    edges: torch.Tensor  # (U, W, 3) the unit edge directions e (zero where not present)
    present: torch.Tensor  # (U, W) the slot holds an edge
    #: (U, W, 5, 3) the edge's rule: its cells' normals n_f, n_g, their corner normals
    #: N_f, N_g at the vertex, and f's directed edge (f's interior on its left about n_f)
    rules: torch.Tensor
    arc: torch.Tensor  # (U, W) the edge takes the edge rule (else, non-manifold, no tilt)
    border: torch.Tensor  # (U, W) the edge has one cell
    side: torch.Tensor  # (U, W) the edge's plane holds a side of the vertex's cone (one with an interior)
    corners: torch.Tensor  # (U, W, 2, 3) the side's two corners (unit)
    values: torch.Tensor  # (U, W, 2, 3) the edge rule's tilts at them (tangent there)
    interior: torch.Tensor  # (U,) the cone is pointed and has an interior


class _FacetTables(NamedTuple):
    r"""The per-cell and per-edge tables of the interpolated normals of a triangle
    surface, and the cones of the call's vertex rows (:func:`_facet_tables`).
    Half-edge ``3 f + k`` is cell ``f``'s edge opposite its corner ``k``."""

    normals: torch.Tensor  # (F, 3) unit normals (zero on a cell without one)
    valid: torch.Tensor  # (F,) the cell has nonzero area and a normal
    corner_normals: torch.Tensor  # (F, 3, 3)
    partner: torch.Tensor  # (3F,) the other half-edge of a manifold edge (itself otherwise)
    partner_slots: torch.Tensor  # (3F, 2) the partner cell's corners of the edge's two vertices
    manifold: torch.Tensor  # (3F,) an edge of exactly two cells
    border: torch.Tensor  # (3F,) an edge of one cell
    cones: _VertexCones


class _SegmentTables(NamedTuple):
    r"""The tables of the interpolated normals of a polyline (:func:`_segment_tables`).
    Corner ``2 f + j`` is segment ``f``'s end ``j``."""

    normals: torch.Tensor  # (F, 2) unit normals (zero on a segment without one)
    valid: torch.Tensor  # (F,) the segment has nonzero length and a normal
    end_normals: torch.Tensor  # (F, 2, 2) the corner normals of its two ends
    partner: torch.Tensor  # (2F,) the other segment's corner at a vertex of two (itself otherwise)
    manifold: torch.Tensor  # (2F,) the end's vertex has exactly two segments
    border: torch.Tensor  # (2F,) the end's vertex has one segment


def _corner_angles(tri: torch.Tensor) -> torch.Tensor:
    r"""The interior angle of each triangle ``(F, 3, 3)`` at each corner ``(F, 3)``, one
    corner column at a time (on CPU ``atan2``'s vectorized blocks and scalar tail can
    differ by an ulp, so its input's layout is part of its bits)."""
    out = []
    for j in range(3):
        a, b = tri[:, (j + 1) % 3] - tri[:, j], tri[:, (j + 2) % 3] - tri[:, j]
        out.append(torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1)))
    return torch.stack(out, 1)


def _corner_normals(
    normals: torch.Tensor, weights: torch.Tensor, cells: torch.Tensor, longest: int, kernel: str = "reference"
) -> torch.Tensor:
    r"""The corner normals ``(F, k, d)`` (module docstring) of the cells ``cells``
    ``(F, k)`` with unit ``normals`` ``(F, d)`` and corner weights ``weights``
    ``(F, k)`` (zero on a cell without a normal): each corner's sum over the corners
    at its vertex, one slot offset per round, in the stable order of the corners by
    vertex (a fixed order, so the same bits on every run and device). ``longest``
    bounds the corners at one vertex. A corner whose sum is zero keeps its cell's
    normal. ``kernel="fast"`` computes a triangle surface's by one Triton kernel on
    CUDA where autograd records nothing, bitwise the same
    (:func:`~physicsnemo.experimental.models.isla._geometry_fast.corner_normals`)."""
    nf, k = cells.shape
    n = nf * k
    flat_v = cells.reshape(-1)
    order = torch.sort(flat_v.int() if flat_v.numel() < 2**31 else flat_v, stable=True)[1]
    sv = flat_v.index_select(0, order)
    start, stop = torch.searchsorted(sv, sv), torch.searchsorted(sv, sv, right=True)
    ### (each corner's first slot among its vertex's corners, and their count)
    first = torch.empty_like(order).index_copy_(0, order, start)
    count = torch.empty_like(order).index_copy_(0, order, stop - start)
    flat_w = weights.reshape(-1)

    def reference():
        cell = torch.arange(n, device=cells.device) // k
        own = normals.index_select(0, cell)
        acc = torch.zeros_like(own)
        for o in range(longest):
            other = order.index_select(0, (first + o).clamp_max(n - 1))
            n_g = normals.index_select(0, cell.index_select(0, other))
            c = (own * n_g).sum(-1)
            w = torch.where(o < count, flat_w.index_select(0, other), 0.0) * c.clamp_min(0).square()
            acc = acc + w[:, None] * n_g
        length = acc.norm(dim=-1, keepdim=True)
        good = length > 0
        return torch.where(good, acc / torch.where(good, length, 1.0), own).view(nf, k, normals.shape[1])

    if kernel == "fast" and k == 3 and normals.shape[1] == 3:
        return geometry_fast.corner_normals(normals, flat_w, order, first, count, longest, reference)
    return reference()


def _facet_tables(
    points: torch.Tensor,
    cells: torch.Tensor,
    normals: torch.Tensor,
    vertices: torch.Tensor | None = None,
    kernel: str = "reference",
) -> _FacetTables:
    r"""The tables of the interpolated normals of the surface ``points`` ``(V, 3)``
    (float64), ``cells`` ``(F, 3)`` (welded, canonical) with their unit ``normals``
    ``(F, 3)`` (float64, oriented), and the cones of ``vertices`` ``(U,)`` (sorted,
    distinct; none by default). Differentiable in ``points`` and ``normals``.
    ``kernel="fast"`` computes the corner normals and the cones' orientation filter
    and tilts by Triton kernels on CUDA where autograd records nothing, bitwise the same
    (:mod:`~physicsnemo.experimental.models.isla._geometry_fast`)."""
    nf, nv, dev = cells.shape[0], points.shape[0], cells.device
    longest = int(torch.bincount(cells.reshape(-1), minlength=1).max())  # (0 without cells)
    tri = points[cells]
    flat = _zero_area(tri.detach(), cells)[0]
    valid = ~flat & ((normals.detach() * normals.detach()).sum(-1) > 0.5)
    ### (a cell without area takes a stand-in triangle: its angles' derivative at a
    ### repeated vertex is 0 / 0)
    stand_in = torch.eye(3, dtype=tri.dtype, device=dev)
    ang = torch.where(valid[:, None], _corner_angles(torch.where(valid[:, None, None], tri, stand_in)), 0.0)
    corner_normals = _corner_normals(normals, ang, cells, longest, kernel)
    ### The half-edges, grouped by their (unordered) vertex pair; a cell without a
    ### normal takes no part (a key of its own).
    he = torch.arange(3 * nf, device=dev)
    va, vb = cells.roll(-1, 1).reshape(-1), cells.roll(1, 1).reshape(-1)  # (no index copied over)
    key = torch.where(valid.repeat_interleave(3), torch.minimum(va, vb) * nv + torch.maximum(va, vb), -1 - he)
    s, order = torch.sort(key, stable=True)
    runs = torch.searchsorted(s, s, right=True) - torch.searchsorted(s, s)  # the half-edges of each key
    count = torch.empty_like(he).index_copy_(0, order, runs)
    same_next = torch.cat([s[1:] == s[:-1], s.new_zeros(1, dtype=torch.bool)])
    other = torch.where(same_next, order.roll(-1), order.roll(1))
    partner = torch.empty_like(he).index_copy_(0, order, other)
    manifold, border = count == 2, count == 1
    partner = torch.where(manifold, partner, he)
    ### The partner cell's corners at the edge's vertices va, vb.
    kp = partner % 3
    first = (kp + 1) % 3
    at_first = cells[partner // 3, first] == va
    partner_slots = torch.stack(
        [torch.where(at_first, first, (kp + 2) % 3), torch.where(at_first, (kp + 2) % 3, first)], -1
    )
    tables = _FacetTables(normals, valid, corner_normals, partner, partner_slots, manifold, border, None)
    if vertices is None:
        vertices = cells.new_zeros(0)
    return tables._replace(cones=_vertex_cones(points, cells, tables, vertices, kernel))


def _orientation_filter(quad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""The float64 sign (-1, 0 or +1, ``(n,)`` int64) of ``det(a - d, b - d, c - d)`` for
    each row ``(a, b, c, d)`` of ``quad`` ``(n, 4, 3)`` (float64, the coordinates as
    the search reads them), as Shewchuk's (1997) ``orient3d`` evaluates it, and where
    it is proven exact ``(n,)``: by his error bound (:data:`_ORIENT3D_ERRBOUND`), which
    proves the sign of all but nearly coplanar rows, or where one coordinate of ``a``,
    ``b`` and ``c`` equals ``d``'s (the four points in one axis plane: a column of
    exact zeros, so the determinant and its float64 value are zero)."""
    a, b, c, d = quad.unbind(1)
    ad, bd, cd = a - d, b - d, c - d
    (adx, ady, adz), (bdx, bdy, bdz), (cdx, cdy, cdz) = ad.unbind(-1), bd.unbind(-1), cd.unbind(-1)
    bdxcdy, cdxbdy = bdx * cdy, cdx * bdy
    cdxady, adxcdy = cdx * ady, adx * cdy
    adxbdy, bdxady = adx * bdy, bdx * ady
    det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady)
    permanent = (
        (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
        + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
        + (adxbdy.abs() + bdxady.abs()) * cdz.abs()
    )
    plane = ((ad == 0) & (bd == 0) & (cd == 0)).any(-1)
    return torch.sign(det).long(), (det.abs() > _ORIENT3D_ERRBOUND * permanent) | plane


def _quads(pts: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    r"""The rows ``(a, b, c, d)`` ``(n, 4, 3)`` of the points ``pts`` at the indices
    ``at`` ``(4, n)``."""
    return torch.stack([pts[i] for i in at], 1)


def _filtered(pts: torch.Tensor, at: torch.Tensor, kernel: str = "reference") -> tuple[torch.Tensor, torch.Tensor]:
    r""":func:`_orientation_filter` of the rows :func:`_quads` ``(pts, at)``;
    ``kernel="fast"`` gathers and filters them by one Triton kernel on CUDA, bitwise
    the same (:func:`~physicsnemo.experimental.models.isla._geometry_fast.orientation_filter`)."""
    if kernel == "fast":
        return geometry_fast.orientation_filter(pts, at, _ORIENT3D_ERRBOUND, lambda: _orientation_filter(_quads(pts, at)))
    return _orientation_filter(_quads(pts, at))


def _settle(pts: torch.Tensor, at: torch.Tensor, sign: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    r"""``sign`` ``(n,)`` of the rows :func:`_quads` ``(pts, at)`` with its rows ``rows``
    ``(r,)`` evaluated exactly (:func:`_exact_orientations`), in chunks within the
    search's block (``_geometry._SEARCH_PAIRS`` terms of 96-term rows), none without
    rows."""
    for chunk in rows.split(max(1, _SEARCH_PAIRS // 96)) if rows.numel() else ():
        sign[chunk] = _exact_orientations(_quads(pts, at[:, chunk]))
    return sign


def _orientations(
    pts: torch.Tensor, at: torch.Tensor, skip: torch.Tensor | None = None, kernel: str = "reference"
) -> torch.Tensor:
    r"""The sign (-1, 0 or +1, ``(n,)`` int64) of ``det(a - d, b - d, c - d)`` for each
    row ``(a, b, c, d)`` of the points ``pts`` ``(V, 3)`` (float64, the coordinates as
    the search reads them) at the indices ``at`` ``(4, n)``, exactly: the float64 sign
    where :func:`_orientation_filter` proves it (:func:`_filtered`, by ``kernel``), the
    exact one elsewhere (:func:`_settle`); zero, without the exact sign, on the rows
    ``skip`` ``(n,)`` (none by default). Exact unless an intermediate overflows or
    underflows, as :func:`~physicsnemo.experimental.models.isla._geometry._zero_area`
    is."""
    sign, proven = _filtered(pts, at, kernel)
    if skip is None:
        return _settle(pts, at, sign, (~proven).nonzero()[:, 0])
    return torch.where(skip, 0, _settle(pts, at, sign, (~(proven | skip)).nonzero()[:, 0]))


#: The rows of the 4 x 4 orientation determinant's expansion,
#: ``det(a - d, b - d, c - d) = det(a, b, c) - det(d, b, c) - det(a, d, c) - det(a, b, d)``:
#: the points of each 3 x 3 determinant (indices into ``(a, b, c, d)``) and its sign.
_ORIENT3D_TERMS = (((0, 1, 2), 1.0), ((3, 1, 2), -1.0), ((0, 3, 2), -1.0), ((0, 1, 3), -1.0))

#: The 24 monomials of that expansion: for each, the three coordinates it multiplies
#: (indices into a row's 12 coordinates, ``3 point + axis``) and its sign.
_ORIENT3D_MONOMIALS = tuple(
    ([3 * points[k] + axes[k] for k in range(3)], sign * parity)
    for points, sign in _ORIENT3D_TERMS
    for axes, parity in (((0, 1, 2), 1.0), ((1, 2, 0), 1.0), ((2, 0, 1), 1.0), ((0, 2, 1), -1.0), ((2, 1, 0), -1.0), ((1, 0, 2), -1.0))
)  # fmt: skip


def _exact_orientations(quad: torch.Tensor) -> torch.Tensor:
    r""":func:`_orientations` of every row exactly: the determinant's 24 monomials, each
    a product of three coordinates, as 96 exact terms (:func:`_two_product`, twice),
    whose sum's sign is :func:`_sum_signs`'."""
    pick = torch.tensor([m[0] for m in _ORIENT3D_MONOMIALS], device=quad.device).T
    sign = torch.tensor([m[1] for m in _ORIENT3D_MONOMIALS], dtype=quad.dtype, device=quad.device)
    x, y, z = (quad.reshape(-1, 12)[:, k] for k in pick)
    h, low = _two_product(x, y)
    terms = torch.cat([*_two_product(h, z), *_two_product(low, z)], 1) * sign.repeat(4)
    return _sum_signs(terms)


def _exact_cross(pts, v, a, b, need):
    r"""For each row ``(v, a, b)`` ``(n,)``, the components of the cross product of the
    edges from vertex ``v`` to ``a`` and ``b`` (on the coordinates ``pts`` as the
    search reads them) whose float64 sign Shewchuk's (1997) bound
    (:data:`_ORIENT_ERRBOUND`) cannot prove, as rows ``(r,)`` and a mask ``(n, 3)``,
    and their exact values rounded ``(r, 3)``: zero where both of a component's
    products have a factor exactly zero (an equal coordinate), else, on the rows
    ``need`` ``(n,)`` that read them, the exact expansion
    (:func:`~physicsnemo.experimental.models.isla._geometry._cross_expansion`) summed
    smallest term first, as _geometry's accurate weights do; and whether each row's
    values are known ``(r,)`` (``None`` twice without rows)."""
    pa, pb = pts[a] - pts[v], pts[b] - pts[v]
    ### (component (i, j) = (1, 2), (2, 0), (0, 1): axis i is the next axis, a roll by
    ### -1, and j the one after, a roll by 1)
    left, right = pa.roll(-1, 1) * pb.roll(1, 1), pa.roll(1, 1) * pb.roll(-1, 1)
    ### (an edge with itself is exactly zero, as its float64 value is)
    unsure = ~((left - right).abs() > _ORIENT_ERRBOUND * (left.abs() + right.abs())) & (a != b)[:, None]
    rows = unsure.any(-1).nonzero()[:, 0]
    if rows.numel() == 0:
        return rows, unsure, None, None
    zero_a, zero_b = pa[rows] == 0, pb[rows] == 0
    zero = (zero_a.roll(-1, 1) | zero_b.roll(1, 1)) & (zero_a.roll(1, 1) | zero_b.roll(-1, 1))
    hard = (unsure[rows] & ~zero).any(-1)
    known = ~hard | need[rows]
    exact = pts.new_zeros(rows.numel(), 3)
    hard = (hard & need[rows]).nonzero()[:, 0]
    if hard.numel():
        at = rows[hard]
        expansion = _cross_expansion(pts[v[at]], pts[a[at]], pts[b[at]], [1, 2, 0], [2, 0, 1])
        total = expansion[0]
        for term in expansion[1:]:
            total = total + term
        exact = exact.index_put((hard,), total)
    return rows, unsure, exact, known


def _edge_cross(off_a, off_b, fallback, first=0):
    r"""``off_a x off_b`` ``(n, 3)``, the cross product of two edges' offsets from a
    vertex (which carry the derivative), with every component's sign exact where a
    side reads it: a component whose float64 sign is not proven takes its exact value
    where :func:`_exact_cross`'s ``fallback`` knows it (its rows ``first`` to ``first +
    n``; the other rows keep their float64 values), so a corner of two nearly parallel
    edges is not read as its antipode; a value the float64 one already equals is kept,
    its zero's sign included."""
    cross = torch.linalg.cross(off_a, off_b)
    rows, unsure, exact, known = fallback
    if exact is not None:
        own = known & (rows >= first) & (rows < first + cross.shape[0])
        pick, k = (unsure[rows] & own[:, None]).nonzero().unbind(1)
        at, value = rows[pick] - first, exact[pick, k]
        near = cross[at, k]
        cross = cross.index_put((at, k), torch.where(value == near, near, near + (value - near).detach()))
    return cross


def _vertex_cones(
    points: torch.Tensor, cells: torch.Tensor, t: _FacetTables, vertices: torch.Tensor, kernel: str = "reference"
) -> _VertexCones:
    r"""The cones ``K = {w : w . e <= 0}`` of ``vertices`` ``(U,)`` (sorted, distinct)
    over their edges ``e`` (module docstring, the vertex rule), from the cells at them:
    for each edge its rule and, where its plane holds a side of ``K``, that side's two
    corners and the rule's tilts there. ``K``'s combinatorics (which corners, which
    sides, whether it has an interior) follow from exact orientation signs
    (:func:`_orientations`) of the vertex and three of its neighbours; the corners'
    directions and tilts carry the derivative in ``points``."""
    nv, dev = points.shape[0], cells.device
    n_u = vertices.numel()
    if n_u == 0:
        z, no = points.new_zeros(0, 0, 3), torch.zeros(0, 0, dtype=torch.bool, device=dev)
        pairs = z.new_zeros(0, 0, 2, 3)
        return _VertexCones(vertices, z, no, z.new_zeros(0, 0, 5, 3), no, no, no, pairs, pairs, no.new_zeros(0))
    pick = torch.full((nv,), -1, dtype=torch.long, device=dev)
    pick[vertices] = torch.arange(n_u, device=dev)
    flat = cells.reshape(-1)
    corner = ((pick[flat] >= 0) & t.valid.repeat_interleave(3)).nonzero()[:, 0]
    f, j = corner // 3, corner % 3
    ### Each corner's two edges at its vertex, as (vertex row, neighbour, half-edge);
    ### an edge is one (vertex, neighbour) pair, read from its first half-edge.
    row = pick[flat[corner]].repeat(2)
    nbr = torch.cat([cells[f, (j + 1) % 3], cells[f, (j + 2) % 3]])
    half = torch.cat([3 * f + (j + 2) % 3, 3 * f + (j + 1) % 3])
    s, order = torch.sort(row * nv + nbr, stable=True)
    first = torch.cat([s.new_ones(min(1, s.numel()), dtype=torch.bool), s[1:] != s[:-1]])
    keep = order[first]
    e_row, e_nbr, h = row[keep], nbr[keep], half[keep]
    n_e = e_row.numel()
    ### (the edges come in the order of their vertex rows)
    u = torch.arange(n_u, device=dev)
    start = torch.searchsorted(e_row, u)
    count = torch.searchsorted(e_row, u, right=True) - start
    slot = torch.arange(n_e, device=dev) - start[e_row]
    width = int(count.max())
    v_e = vertices[e_row]
    offset = points[e_nbr] - points[v_e]
    ### The edge's rule: its cells f, g (g = f off a manifold edge), their normals,
    ### their corner normals at the vertex and f's directed edge, and the corners
    ### opposite the edge.
    fe, k = h // 3, h % 3
    hp = t.partner[h]
    ge = hp // 3
    at_a = cells[fe, (k + 1) % 3] == v_e
    sf = torch.where(at_a, (k + 1) % 3, (k + 2) % 3)
    sg = t.partner_slots[h].gather(1, (~at_a).long()[:, None])[:, 0]
    n_f, n_g = t.normals[fe], t.normals[ge]
    c_f, c_g = t.corner_normals[fe, sf], t.corner_normals[ge, sg]
    arc, border = t.manifold[h] | t.border[h], t.border[h]
    third_f, third_g = cells[fe, k], cells[ge, hp % 3]
    pts = points.detach()
    wind = _winding(pts[cells[fe]], n_f)
    e_f = offset * torch.where(at_a, wind, -wind)[:, None]
    ### A vertex whose edges all lie in one plane has a cone with no interior (it holds
    ### the plane's normal and its antipode): a test of each edge against the plane of
    ### the first edge and an edge across it (not parallel) settles it, with no pair of
    ### edges read. Each test is exact, and at each vertex the float64 filters settle
    ### all they can first: an edge across the first where one is proven (the first
    ### such), else the exact test of every edge; the vertex is solid where an edge's
    ### orientation against that plane is proven nonzero, else by the exact test of
    ### every edge the filter leaves. (An edge is not across the first when it is the
    ### first, nor off the plane when it spans it.)
    first_e = start[e_row]
    tri = torch.stack([pts[v_e], pts[e_nbr[first_e]], pts[e_nbr]], 1)
    across = _area_proven(tri)
    some = torch.zeros(n_u, dtype=torch.bool, device=dev).index_put((e_row,), across, accumulate=True)
    test = (~some[e_row] & (e_nbr != e_nbr[first_e])).nonzero()[:, 0]
    if test.numel():
        across = across.index_put((test,), ~_zero_area(tri[test], test.new_zeros(test.numel(), 3))[0])
    second = torch.full((n_u,), n_e, dtype=torch.long, device=dev).scatter_reduce(
        0, e_row, torch.where(across, torch.arange(n_e, device=dev), n_e), "amin"
    )
    has_second = second < n_e
    second = torch.where(has_second, second, start)[e_row]
    test = (has_second[e_row] & (e_nbr != e_nbr[first_e]) & (e_nbr != e_nbr[second])).nonzero()[:, 0]
    at = torch.stack([e_nbr[first_e[test]], e_nbr[second[test]], e_nbr[test], v_e[test]])
    plane, proven = _filtered(pts, at, kernel)
    off = torch.zeros(n_u, dtype=torch.bool, device=dev).index_put((e_row[test],), proven & (plane != 0), accumulate=True)
    plane = _settle(pts, at, plane, (~proven & ~off[e_row[test]]).nonzero()[:, 0])
    solid = torch.zeros(n_u, dtype=torch.bool, device=dev).index_put((e_row[test],), plane != 0, accumulate=True) & has_second
    ### The pairs (a, b), a before b, of each such vertex's edges, and for each pair
    ### every edge i of its vertex: the sign of det(e_a, e_b, e_i) (zero at i = a, b).
    n_pair = torch.where(solid[e_row], count[e_row] - 1 - slot, 0)
    ### (the pairs and their (pair, edge) rows in all, read from the device at once)
    n_pa, n_tp = torch.stack([n_pair.sum(), (n_pair * count[e_row]).sum()]).tolist()
    pa = torch.repeat_interleave(torch.arange(n_e, device=dev), n_pair, output_size=n_pa)
    pb = pa + 1 + torch.arange(pa.numel(), device=dev) - (torch.cumsum(n_pair, 0) - n_pair)[pa]
    per = count[e_row[pa]]
    tstart = torch.cumsum(per, 0) - per
    tp = torch.repeat_interleave(torch.arange(pa.numel(), device=dev), per, output_size=n_tp)
    ti = start[e_row[pa]][tp] + torch.arange(tp.numel(), device=dev) - tstart[tp]
    ### (zero at i = a, b, skipped; the rows in chunks of the search's block of (row,
    ### coordinate) entries)
    own = (ti == pa[tp]) | (ti == pb[tp])
    sign = torch.zeros_like(ti)
    for chunk in torch.arange(ti.numel(), device=dev).split(max(1, _SEARCH_PAIRS // 12)):
        a_, b_, i_ = pa[tp[chunk]], pb[tp[chunk]], ti[chunk]
        sign[chunk] = _orientations(pts, torch.stack([e_nbr[a_], e_nbr[b_], e_nbr[i_], v_e[i_]]), own[chunk], kernel)
    ### A pair spans a corner s (e_a x e_b) of K where s det(e_a, e_b, e_i) <= 0 for
    ### every i, and some det is nonzero (else every edge lies in the pair's plane, or
    ### e_a and e_b are parallel); its corners lie on the planes of a and b.
    high = sign.new_zeros(pa.numel()).scatter_reduce(0, tp, sign, "amax", include_self=False)
    low = sign.new_zeros(pa.numel()).scatter_reduce(0, tp, sign, "amin", include_self=False)
    spans = (high != 0) | (low != 0)
    plus, minus = spans & (high <= 0), spans & (low >= 0)
    ### K is pointed with an interior where every edge's constraint holds strictly at
    ### some corner (else K lies in that edge's plane, or has no corner).
    strict = (plus[tp] & (sign < 0)) | (minus[tp] & (sign > 0))
    marked = sign.new_zeros(n_e).scatter_reduce(0, ti, strict.long(), "amax")
    interior = sign.new_ones(n_u).scatter_reduce(0, e_row, marked, "amin") > 0
    ### Edge a's plane meets K between its two ends: the corner +(e_a x e_j) of its
    ### first pair that spans one, and the corner -(e_a x e_j) of its first pair that
    ### spans that (a pair (a, b) gives b's plane the opposite signs). It holds a side
    ### where both exist and differ, det(e_a, e_j+, e_j-) != 0.
    pair = torch.arange(pa.numel(), device=dev).repeat(2)
    edge = torch.cat([pa, pb])
    none = pa.numel()
    ### (a spare pair of edge 0 with itself, and a spare zero sign, for edges with none)
    pa_, pb_, tstart_ = (torch.cat([x, x.new_zeros(1)]) for x in (pa, pb, tstart))
    sign_ = torch.cat([sign, sign.new_zeros(1)])
    ends = []
    for want in (torch.cat([plus, minus]), torch.cat([minus, plus])):
        best = pair.new_full((n_e,), none).scatter_reduce(0, edge, torch.where(want, pair, none), "amin")
        found = best < none
        ends.append((found, best, torch.where(pa_[best] == torch.arange(n_e, device=dev), pb_[best], pa_[best])))
    (has_p, p_p, j_p), (has_m, _, j_m) = ends
    distinct = sign_[torch.where(has_p & has_m, tstart_[p_p] + slot[j_m], sign.numel())] != 0
    side = has_p & has_m & distinct & interior[e_row]
    ### (exact where a side's corners are read: an edge without a side weighs nothing;
    ### the signs of both corners of every edge in one pass, rows n_e + i for the second)
    exact = _exact_cross(pts, v_e.repeat(2), e_nbr.repeat(2), e_nbr[torch.cat([j_p, j_m])], side.repeat(2))
    corners = torch.stack(
        [
            _direction(_edge_cross(offset, offset[j_p], exact)),
            -_direction(_edge_cross(offset, offset[j_m], exact, n_e)),
        ],
        1,
    )
    ### The rule's tilts at the corners: at a corner that is one of the edge's cells'
    ### normals (the edge's partner is that cell's third vertex), exactly toward that
    ### cell's corner normal, signed as the corner; else the edge rule's.
    def tilts():
        values = []
        for c, jj in ((corners[:, 0], j_p), (corners[:, 1], j_m)):
            read, tilt = _edge_tilt(c, e_f, n_f, n_g, c_f, c_g, border)
            value = torch.where(arc[:, None], _transport(tilt, read, c), 0.0)
            hit_f, hit_g = arc & (e_nbr[jj] == third_f), arc & (e_nbr[jj] == third_g)
            ### (g's where both hit: a border edge, whose g is f)
            nn, cn = torch.where(hit_g[:, None], n_g, n_f), torch.where(hit_g[:, None], c_g, c_f)
            target = torch.where(((c * nn).sum(-1) >= 0)[:, None], cn, -cn)
            values.append(torch.where((hit_f | hit_g)[:, None], _log(c, target), value))
        return torch.stack(values, 1)

    if kernel == "fast":
        ends = torch.stack([j_p, j_m])
        values = geometry_fast.cone_values(corners, e_f, n_f, n_g, c_f, c_g, border, arc, e_nbr, ends, third_f, third_g, tilts)
    else:
        values = tilts()
    ### (the edges in the order of their (row, slot): each one's slot in the padded
    ### layout, filled in that order)
    present = torch.arange(width, device=dev) < count[:, None]

    def padded(x):
        return x.new_zeros(n_u, width, *x.shape[1:]).masked_scatter_(present.view(n_u, width, *[1] * (x.dim() - 1)), x)

    edges = _direction(offset)
    rules = torch.stack([n_f, n_g, c_f, c_g, e_f], 1)
    return _VertexCones(
        vertices, padded(edges), present, padded(rules), padded(arc), padded(border),
        padded(side), padded(corners), padded(values), interior,
    )  # fmt: skip


def _segment_tables(points: torch.Tensor, cells: torch.Tensor, normals: torch.Tensor) -> _SegmentTables:
    r"""The tables of the interpolated normals of the polyline ``points`` ``(V, 2)``
    (float64), ``cells`` ``(F, 2)`` (welded, canonical) with their unit ``normals``
    ``(F, 2)`` (float64, oriented). Differentiable in ``normals``."""
    nf, nv, dev = cells.shape[0], points.shape[0], cells.device
    valid = (cells[:, 0] != cells[:, 1]) & ((normals.detach() * normals.detach()).sum(-1) > 0.5)
    longest = int(torch.bincount(cells.reshape(-1), minlength=1).max())  # (0 without cells)
    end_normals = _corner_normals(normals, valid[:, None].to(normals.dtype).expand(nf, 2), cells, longest)
    ### The ends grouped by vertex; a segment without a normal takes no part (a key
    ### of its own).
    corner = torch.arange(2 * nf, device=dev)
    key = torch.where(valid.repeat_interleave(2), cells.reshape(-1), nv + corner)
    s, order = torch.sort(key, stable=True)
    runs = torch.searchsorted(s, s, right=True) - torch.searchsorted(s, s)
    count = torch.empty_like(corner).index_copy_(0, order, runs)
    same_next = torch.cat([s[1:] == s[:-1], s.new_zeros(1, dtype=torch.bool)])
    other = torch.where(same_next, order.roll(-1), order.roll(1))
    manifold = count == 2
    partner = torch.where(manifold, torch.empty_like(corner).index_copy_(0, order, other), corner)
    return _SegmentTables(normals, valid, end_normals, partner, manifold, count == 1)


def _safe_div(num: torch.Tensor, den: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    r"""``num / den`` where ``ok``, ``num`` elsewhere: no division by a zero, so the
    rows ``torch.where`` drops keep a finite gradient."""
    return num / torch.where(ok, den, 1.0)


def _unit(v: torch.Tensor):
    r"""``v / |v|`` ``(..., d)`` and whether ``|v|`` is nonzero."""
    n = v.norm(dim=-1, keepdim=True)
    ok = n > 0
    return _safe_div(v, n, ok), ok[..., 0]


def _direction(off: torch.Tensor) -> torch.Tensor:
    r"""The unit vector of the offsets ``off`` ``(..., d)`` from the closest point to
    the query, at any length above zero (zero stays zero: the wall's rows, which take
    the closest-point direction)."""
    r = off.norm(dim=-1, keepdim=True)
    return off / torch.where(r > 0, r, 1.0)


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    r"""``a x b`` ``(..., 3)`` in three dimensions, ``(..., 1)`` (its one component) in
    two."""
    if a.shape[-1] == 2:
        return (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])[..., None]
    return torch.linalg.cross(a, b)


def _winding(tri: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
    r"""+1 where the triangles ``(R, 3, 3)`` wind counterclockwise about their unit
    ``normals`` ``(R, 3)`` (each corner's next one is its cell's next corner, so each
    directed edge ``c_k -> c_(k+1)`` has the cell's interior on its left), -1 where
    they wind clockwise: exact for a cell with a normal, which is its vertices' cross
    product's, normalized and signed."""
    m = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return torch.where((normals * m).sum(-1) >= 0, 1.0, -1.0)


def _norm(v: torch.Tensor):
    r"""``|v|`` ``(..., 1)`` and whether it is nonzero, with a finite gradient at
    ``v = 0`` (where it is 1)."""
    s2 = (v * v).sum(-1, keepdim=True)
    nz = s2 > 0
    return torch.sqrt(torch.where(nz, s2, 1.0)), nz


def _log(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    r"""The tilt from the unit ``p`` to ``v`` ``(..., 3)`` (``p . v > 0``): the tangent
    vector at ``p`` toward ``v``, of length their angle."""
    c = (p * v).sum(-1, keepdim=True)
    w = v - c * p
    s, nz = _norm(w)
    return w * torch.where(nz, torch.atan2(s, c) / s, 1.0 / torch.where(nz, 1.0, c))


def _exp(w: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
    r"""The unit direction ``(..., 3)`` the tilt ``tilt`` (tangent at the unit ``w``)
    turns ``w`` to: along the tilt, by its length."""
    a, nz = _norm(tilt)
    return torch.where(nz, torch.cos(a), 1.0) * w + torch.where(nz, torch.sin(a) / a, 1.0) * tilt


def _transport(tilt: torch.Tensor, c: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    r"""The tilt ``tilt`` ``(..., 3)`` at the unit ``c`` carried to the unit ``w`` by
    parallel transport along their geodesic: it keeps its length and its angle with
    the geodesic. Between antipodes (``c = -w``, where no geodesic is unique; only on
    rows the rules discard) the division is guarded (:func:`_safe_div`)."""
    num, den = (tilt * w).sum(-1, keepdim=True), 1 + (c * w).sum(-1, keepdim=True)
    return tilt - _safe_div(num, den, den != 0) * (c + w)


def _edge_tilt(w, e, n_f, n_g, v_f, v_g, border):
    r"""The edge rule (module docstring) at the unit directions ``w`` ``(R, 3)`` of an
    edge of cells ``f, g`` with unit normals ``n_f, n_g``, corner values ``v_f, v_g``
    and ``f``'s directed edge ``e`` ``(R, 3)`` (a ``border`` ``(R,)`` edge: ``g`` is
    ``f``'s back): the direction ``read`` where ``w`` is read on the edge's arc, and
    the tilt there (tangent at ``read``). The arc is the one of the two arcs from
    ``+-n_f`` to ``+-n_g`` about ``e`` whose midpoint is nearer ``w``."""
    n_g = torch.where(border[:, None], -n_f, n_g)
    v_g = torch.where(border[:, None], -v_f, v_g)
    e = _direction(e)
    phi = torch.where(border, math.pi, torch.atan2((e * torch.linalg.cross(n_f, n_g)).sum(-1), (n_f * n_g).sum(-1)))
    m = torch.cos(0.5 * phi)[:, None] * n_f + torch.sin(0.5 * phi)[:, None] * torch.linalg.cross(e, n_f)
    s = torch.where((w * m).sum(-1) >= 0, 1.0, -1.0)[:, None]
    p_f, p_g, m = s * n_f, s * n_g, s * m
    ### w is read on the circle normal to the edge (where a vertex's row lies by
    ### rounding or by its guard), and at the arc's nearer end off the arc (by
    ### rounding, as on a flat edge's arc of zero length)
    read = _direction(w - (w * e).sum(-1, keepdim=True) * e)
    turn = torch.atan2((e * torch.linalg.cross(m, read)).sum(-1), (m * read).sum(-1))
    tau = 0.5 + torch.where(phi != 0, turn / torch.where(phi != 0, phi, 1.0), 0.0)
    read = torch.where((tau < 0)[:, None], p_f, torch.where((tau > 1)[:, None], p_g, read))
    tau = tau.clamp(0, 1)[:, None]
    ### each end's tilt on the frame (e, e x p) parallel along the arc, blended by
    ### arc length
    t_f, t_g = _log(p_f, s * v_f), _log(p_g, s * v_g)
    a = (1 - tau) * (t_f * e).sum(-1, keepdim=True) + tau * (t_g * e).sum(-1, keepdim=True)
    b = (1 - tau) * (t_f * torch.linalg.cross(e, p_f)).sum(-1, keepdim=True) + tau * (
        t_g * torch.linalg.cross(e, p_g)
    ).sum(-1, keepdim=True)
    return read, a * e + b * torch.linalg.cross(e, read)


def _turn(v: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    r"""The 2-D vectors ``v`` ``(R, 2)`` turned counterclockwise by ``angle`` ``(R,)``."""
    c, s = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    return torch.cat([c * v[:, :1] - s * v[:, 1:], s * v[:, :1] + c * v[:, 1:]], -1)


def _vertex_turn(w, n_f, n_g, v_f, v_g, phi):
    r"""The edge rule in two dimensions (module docstring) at the unit directions ``w``
    ``(R, 2)`` of a vertex of segments ``f, g`` with unit normals ``n_f, n_g`` and end
    normals ``v_f, v_g`` there, ``phi`` ``(R,)`` the signed angle from ``n_f`` to
    ``n_g``: ``w`` (off the arc, the arc's nearer end) turned by the ends' tilt
    angles, blended by arc length."""
    m = _turn(n_f, 0.5 * phi)
    s = torch.where((w * m).sum(-1) >= 0, 1.0, -1.0)[:, None]
    m = s * m
    turn = torch.atan2(_cross(m, w)[:, 0], (m * w).sum(-1))
    tau = 0.5 + torch.where(phi != 0, turn / torch.where(phi != 0, phi, 1.0), 0.0)
    ### (off the arc, by rounding, w is read at the arc's nearer end)
    read = torch.where((tau < 0)[:, None], s * n_f, torch.where((tau > 1)[:, None], s * n_g, w))
    tau = tau.clamp(0, 1)
    psi_f = torch.atan2(_cross(n_f, v_f)[:, 0], (n_f * v_f).sum(-1))
    psi_g = torch.atan2(_cross(n_g, v_g)[:, 0], (n_g * v_g).sum(-1))
    return _turn(read, (1 - tau) * psi_f + tau * psi_g)


def _cone_direction(omega: torch.Tensor, cone: torch.Tensor, c: _VertexCones) -> torch.Tensor:
    r"""The vertex rule (module docstring, the vertex rule) at unit directions ``omega``
    ``(R, 3)`` from the vertices of rows ``cone`` ``(R,)`` of ``c``: the unit
    direction."""
    e, side = c.edges[cone], c.side[cone]
    ca, cb = c.corners[cone].unbind(2)
    xa, xb = c.values[cone].unbind(2)
    w = omega[:, None, :]
    ### Mean-value coordinates in omega's exponential chart: each side's angle a seen
    ### from omega between its corners' tangent offsets d (|d| = sin r), and the
    ### corners' angles r from omega.
    ca_w, cb_w = (ca * w).sum(-1), (cb * w).sum(-1)
    da, db = ca - ca_w[..., None] * w, cb - cb_w[..., None] * w
    ### (the norm and atan2 are guarded at their zero arguments, a padded slot's and a
    ### side's corner, so their second derivatives stay finite there)
    nza, nzb = (da != 0).any(-1, keepdim=True), (db != 0).any(-1, keepdim=True)
    sa = torch.where(nza[..., 0], torch.where(nza, da, 1.0).norm(dim=-1), 0.0)
    sb = torch.where(nzb[..., 0], torch.where(nzb, db, 1.0).norm(dim=-1), 0.0)
    ka, kb = nza[..., 0] | (ca_w != 0), nzb[..., 0] | (cb_w != 0)
    ra = torch.where(ka, torch.atan2(torch.where(ka, sa, 1.0), ca_w), 0.0)
    rb = torch.where(kb, torch.atan2(torch.where(kb, sb, 1.0), cb_w), 0.0)
    cross = (torch.linalg.cross(da, db) * w).sum(-1).abs()
    dot = (da * db).sum(-1)
    e_dot = (e * w).sum(-1)  # <= 0 inside K
    ### Exactly on K: at a side's first corner (each corner once), its tilt; on a side
    ### between its corners, the interpolation along it; else tan(a / 2), as cross /
    ### (sa sb + dot), or (sa sb - dot) / cross where a is obtuse (there sa sb + dot
    ### cancels toward its rounding as omega nears the side).
    at = side & (sa == 0)
    ends = (sa == 0) | (sb == 0)
    on = side & ~ends & (dot < 0) & ((e_dot == 0) | (cross == 0))
    generic = side & ~ends & ~on
    acute = dot >= 0
    tan = torch.where(
        acute,
        _safe_div(cross, sa * sb + dot, generic & acute),
        _safe_div(sa * sb - dot, cross, generic & ~acute),
    )
    wa, wb = _safe_div(tan, ra, generic)[..., None], _safe_div(tan, rb, generic)[..., None]
    ### the corners' tilts carried to omega
    ta, tb = _transport(xa, ca, w), _transport(xb, cb, w)
    lerp = _safe_div(rb[..., None] * ta + ra[..., None] * tb, (ra + rb)[..., None], on[..., None])
    terms = torch.cat(
        [
            torch.where(generic[..., None], wa * ta + wb * tb, 0.0),
            torch.where(generic[..., None], wa + wb, 0.0),
            torch.where(at[..., None], ta, 0.0),
            at[..., None].to(ta.dtype),
            torch.where(on[..., None], lerp, 0.0),
            on[..., None].to(ta.dtype),
        ],
        -1,
    )
    ### (each row's sides summed in their slots' order: the same bits for any padding)
    sums = terms.new_zeros(terms.shape[0], terms.shape[2])
    for k in range(terms.shape[1]):
        sums = sums + terms[:, k]
    num, total = sums[:, 0:3], sums[:, 3:4]
    at_value, n_at = sums[:, 4:7], sums[:, 7:8]
    on_value, n_on = sums[:, 8:11], sums[:, 11:12]
    tilt = torch.where(
        n_at > 0,
        _safe_div(at_value, n_at, n_at > 0),
        torch.where(n_on > 0, _safe_div(on_value, n_on, n_on > 0), _safe_div(num, total, total > 0)),
    )
    ### Outside K by rounding (a side's omega . e > 0): the tilt of the most violated
    ### side's edge, read where omega meets its arc and carried to omega, the limit
    ### from that edge's region. A cone with no interior: that of the edge with the
    ### largest omega . e.
    interior = c.interior[cone]
    by_side = torch.where(side, e_dot, -torch.inf)
    by_edge = torch.where(c.present[cone], e_dot, -torch.inf)
    outside = (by_side > 0).any(1)
    k = torch.where(interior, by_side.argmax(1), by_edge.argmax(1))
    guard = outside | ~interior
    if bool(guard.any()):  # (a count read from the device; skipped when no row takes a guard)
        n_f, n_g, v_f, v_g, e_f = c.rules[cone, k].unbind(1)
        read, edge = _edge_tilt(omega, e_f, n_f, n_g, v_f, v_g, c.border[cone, k])
        edge = torch.where(c.arc[cone, k][:, None], _transport(edge, read, omega), 0.0)
        tilt = torch.where(guard[:, None], edge, tilt)
    return _exp(omega, tilt)


def _interpolated_direction(x, points, cells, idx, weights, tied, on_wall, u, t: _FacetTables):
    r"""The direction :math:`N` ``(Q, 3)`` (float64) of the queries ``x`` (float64) from
    the search's closest cell ``idx`` and weights, the closest-point direction ``u``
    (float64) where it stands in (module docstring)."""
    corners = cells[idx]
    tri = points[corners]
    pos = weights > 0
    region = pos.sum(-1)
    n_c, nc_c = t.normals[idx], t.corner_normals[idx]
    use = t.valid[idx] & ~tied
    ### Inside a cell: the projection's weights (the search's values, the projection's
    ### derivative).
    e1, e2, r = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], x - tri[:, 0]
    g11, g12, g22 = (e1 * e1).sum(-1), (e1 * e2).sum(-1), (e2 * e2).sum(-1)
    r1, r2 = (r * e1).sum(-1), (r * e2).sum(-1)
    det = g11 * g22 - g12 * g12
    ok = det > 0
    b1, b2 = _safe_div(g22 * r1 - g12 * r2, det, ok), _safe_div(g11 * r2 - g12 * r1, det, ok)
    b = torch.where(ok[:, None], torch.stack([1 - b1 - b2, b1, b2], -1), weights)
    b = weights + (b - b.detach())
    out, good = _unit((b[..., None] * nc_c).sum(1))
    out = torch.where(((u * n_c).sum(-1) >= 0)[:, None], out, -out)
    use = use & torch.where(region == 3, good, True)
    ### Inside an edge: the edge rule between the two cells' interpolated corner
    ### normals, about f's directed edge.
    rows = ((region == 2) & use).nonzero()[:, 0]
    if rows.numel():
        k = (~pos[rows]).to(torch.int8).argmax(-1)
        f = idx[rows]
        ia, ib = (k + 1) % 3, (k + 2) % 3
        a, ab = tri[rows, ia], tri[rows, ib] - tri[rows, ia]
        ab2 = (ab * ab).sum(-1)
        s = _safe_div(((x[rows] - a) * ab).sum(-1), ab2, ab2 > 0)
        s = weights[rows, ib] + (s - s.detach())
        omega = _direction(x[rows] - (a + s[:, None] * ab))
        omega = torch.where(on_wall[rows, None], u[rows], omega)
        h = 3 * f + k
        g = t.partner[h] // 3
        ga, gb = t.partner_slots[h].unbind(-1)
        cfa, cga = t.corner_normals[f, ia], t.corner_normals[g, ga]
        n_f = cfa + s[:, None] * (t.corner_normals[f, ib] - cfa)
        n_g = cga + s[:, None] * (t.corner_normals[g, gb] - cga)
        e = ab * _winding(tri[rows].detach(), n_c[rows])[:, None]
        read, tilt = _edge_tilt(omega, e, n_c[rows], t.normals[g], n_f, n_g, t.border[h])
        out = out.index_put((rows,), _exp(read, tilt))
        use = use.index_put((rows,), t.manifold[h] | t.border[h])
    ### At a vertex: the vertex rule over its cone.
    rows = ((region == 1) & use).nonzero()[:, 0]
    if rows.numel():
        j = pos[rows].to(torch.int8).argmax(-1)
        v = corners[rows, j]
        omega = _direction(x[rows] - points[v])
        omega = torch.where(on_wall[rows, None], u[rows], omega)
        out = out.index_put((rows,), _cone_direction(omega, torch.searchsorted(t.cones.vertices, v), t.cones))
    return torch.where(use[:, None], out, u)


def _segment_direction(x, points, cells, idx, weights, tied, on_wall, u, t: _SegmentTables):
    r"""The direction :math:`N` ``(Q, 2)`` (float64) of the queries ``x`` (float64) from
    the search's closest segment ``idx`` and weights, the closest-point direction
    ``u`` (float64) where it stands in (module docstring)."""
    corners = cells[idx]
    seg = points[corners]
    pos = weights > 0
    region = pos.sum(-1)
    n_c, e_c = t.normals[idx], t.end_normals[idx]
    use = t.valid[idx] & ~tied
    ### Inside a segment: its end normals at the projection's parameter (the search's
    ### value, the projection's derivative).
    a, ab = seg[:, 0], seg[:, 1] - seg[:, 0]
    ab2 = (ab * ab).sum(-1)
    s = _safe_div(((x - a) * ab).sum(-1), ab2, ab2 > 0)
    s = weights[:, 1] + (s - s.detach())
    out, good = _unit(e_c[:, 0] + s[:, None] * (e_c[:, 1] - e_c[:, 0]))
    out = torch.where(((u * n_c).sum(-1) >= 0)[:, None], out, -out)
    use = use & torch.where(region == 2, good, True)
    ### At a vertex of two segments: the edge rule between their end normals there;
    ### at a free end, the half turn from the segment's front to its back through the
    ### direction out of the end.
    rows = ((region == 1) & use).nonzero()[:, 0]
    if rows.numel():
        j = pos[rows].to(torch.int8).argmax(-1)
        omega = _direction(x[rows] - points[corners[rows, j]])
        omega = torch.where(on_wall[rows, None], u[rows], omega)
        c = 2 * idx[rows] + j
        other = t.partner[c]
        g = other // 2
        free = t.border[c]
        n_f, v_f = n_c[rows], e_c[rows, j]
        n_g = torch.where(free[:, None], -n_f, t.normals[g])
        v_g = torch.where(free[:, None], -v_f, t.end_normals[g, other % 2])
        out_of_end = (seg[rows, 0] - seg[rows, 1]) * torch.where(j == 0, 1.0, -1.0)[:, None]
        half = torch.where(_cross(n_f, out_of_end.detach())[:, 0] >= 0, math.pi, -math.pi)
        phi = torch.where(free, half, torch.atan2(_cross(n_f, n_g)[:, 0], (n_f * n_g).sum(-1)))
        out = out.index_put((rows,), _vertex_turn(omega, n_f, n_g, v_f, v_g, phi))
        use = use.index_put((rows,), t.manifold[c] | free)
    return torch.where(use[:, None], out, u)


def _first_copies(cells: torch.Tensor, parity: torch.Tensor, normals: torch.Tensor, idx: torch.Tensor):
    r"""Coincident copies of an oriented cell (equal canonical vertices and parity) as
    one: the union surface holds the cell once. Each later copy loses its normal, so
    it takes no part in the tables (a key of its own), and the queries whose closest
    cell is a copy read the first. Copies of opposite parity (the two sides of a
    zero-thickness sheet) stay two cells. The ``normals`` ``(F, d)`` and ``idx``
    ``(Q,)``."""
    n = cells.shape[0]
    _, group = unique_rows(torch.cat([cells, parity[:, None].to(cells.dtype)], 1), return_inverse=True)
    order = torch.arange(n, device=cells.device)
    first = torch.full((n,), n, dtype=order.dtype, device=cells.device).scatter_reduce(0, group, order, "amin")[group]
    return torch.where((first != order)[:, None], 0.0, normals), first[idx]


def _vertex_of(cells: torch.Tensor, idx: torch.Tensor, weights: torch.Tensor, tied: torch.Tensor) -> torch.Tensor:
    r"""The vertex ``(Q,)`` of each untied query whose closest point is a vertex of its
    closest cell ``idx`` (one nonzero weight), ``-1`` elsewhere."""
    pos = weights > 0
    v = cells[idx].gather(1, pos.to(torch.int8).argmax(-1, keepdim=True))[:, 0]
    return torch.where((pos.sum(-1) == 1) & ~tied, v, -1)


def _reached_cells(cells: torch.Tensor, idx: torch.Tensor, n_vertices: int) -> torch.Tensor:
    r"""The cells ``(R,)``, in increasing order, that share a vertex with a cell of
    ``idx`` ``(Q,)`` among ``cells`` ``(F, d)`` on ``n_vertices`` vertices: every cell
    whose table entries the direction at those cells reads, or that those entries
    depend on (module docstring, *Cost*)."""
    reached = torch.zeros(n_vertices, dtype=torch.bool, device=cells.device)
    reached[cells[idx].reshape(-1)] = True
    return reached[cells].any(-1).nonzero()[:, 0]


@torch.library.custom_op("physicsnemo::isla_geometry_setup", mutates_args=())
def _geometry_setup(points: torch.Tensor, cells: torch.Tensor, fast: bool) -> list[torch.Tensor]:
    r"""Every step of :func:`interpolated_normal_geometry` that depends on the surface
    ``points``, ``cells`` alone, made once for the calls of its queries (points of the
    dtype the search runs in): the weld, the canonical cells and their parities, the
    float64 normals and the connected pieces; the search's boundary side
    (:func:`~physicsnemo.experimental.models.isla._geometry._search_setup`: the
    zero-area filter, the distinct cells and their order, the centred frame, the cell
    tree, its slabs and child records, the winding number's far field and the piece
    masks); and the tables of the whole surface's interpolated normals, on its
    vertices renumbered in order, each cell's first copy, without the cones (each
    call makes those of its vertex rows). ``fast`` is the ``"fast"`` kernel's
    implementation. A list of tensors, read only by
    :func:`interpolated_normal_geometry`."""
    kernel = "fast" if fast else "reference"
    welded, canon, parity = _canonical_surface(points, cells, kernel)
    n64 = _surface_normals(points, canon, parity)
    piece = _welded_pieces(welded, points.shape[0])
    del welded
    several = bool(piece.any())
    arrays = _packed_setup(_search_setup(points, canon, parity, n64, points.dtype, piece if several else None, True), points)
    ### (the tables of every cell, on all of the cells' vertices: each entry the tables
    ### of the cells a call reaches would hold, which are all it reads)
    verts, local = torch.unique(canon, return_inverse=True)
    normals, first = _first_copies(local, parity, n64, torch.arange(canon.shape[0], device=canon.device))
    pts = points.double()[verts]
    ### (the tables' normals, the copies' zeroed, are made from the normals per call)
    if points.shape[1] == 3:
        t = _facet_tables(pts, local, normals, None, kernel)
        tables = [t.valid, t.corner_normals, t.partner, t.partner_slots, t.manifold, t.border]
    else:
        t = _segment_tables(pts, local, normals)
        tables = [t.valid, t.end_normals, t.partner, t.partner.new_zeros(0, 2), t.manifold, t.border]
    return _unaliased([*arrays, canon, parity, n64, piece, local, pts, first, *tables], (points, cells))


@_geometry_setup.register_fake
def _(points, cells, fast):
    f, dim = cells.shape[0], points.shape[1]
    n_vertices = torch.library.get_ctx().new_dynamic_size()
    long, double = torch.int64, torch.float64
    return [
        *_fake_setup(points), cells.new_empty(f, dim, dtype=long), cells.new_empty(f, dtype=long),
        points.new_empty(f, dim, dtype=double), cells.new_empty(f, dtype=long), cells.new_empty(f, dim, dtype=long),
        points.new_empty(n_vertices, dim, dtype=double), cells.new_empty(f, dtype=long),
        cells.new_empty(f, dtype=torch.bool), points.new_empty(f, dim, dim, dtype=double),
        cells.new_empty(dim * f, dtype=long),
        cells.new_empty(3 * f if dim == 3 else 0, 2, dtype=long), cells.new_empty(dim * f, dtype=torch.bool),
        cells.new_empty(dim * f, dtype=torch.bool),
    ]  # fmt: skip


def connected_pieces(
    points: Float[torch.Tensor, "vertices dim"], cells: Int[torch.Tensor, "cells dim"], dtype: torch.dtype
) -> int:
    r"""The number of connected pieces of the surface ``points``, ``cells`` that
    :func:`interpolated_normal_geometry` blends over for queries of ``dtype``: those
    of its cells welded in that precision (module docstring, *The blend over the
    pieces*), at least the search's. One read of the device."""
    if cells.shape[0] == 0:
        return 0
    with torch.no_grad():
        welded = _weld(points.detach().to(dtype))[cells]
        return int(_welded_pieces(welded, points.shape[0]).max()) + 1


def prepared_bytes(n_cells: int, n_vertices: int, dim: int) -> int:
    r"""An upper bound on the device memory a prepared surface of ``n_cells`` cells on
    ``n_vertices`` vertices in ``dim`` dimensions holds (:func:`prepared_surface`), from
    its arrays' dtypes and sizes, each at its largest: zero-area cells kept, cells
    left out, repeated cells, two or more pieces. Bytes; the build's own temporaries
    are not counted."""
    f, v, d = n_cells, n_vertices, dim
    i64, f64, b = 8, 8, 1
    ### The canonical surface and the tables (isla_geometry_setup's arrays after the search's).
    surface = f * (d * i64 + i64 + d * f64 + i64 + d * i64 + i64) + v * d * f64
    tables = f * (b + d * d * f64 + d * i64 + 2 * d * b) + (3 * f * 2 * i64 if d == 3 else 0)
    ### The search's arrays (_SETUP_ARRAYS), the cells' own where some are left out.
    search = f * (d * i64 + i64 + i64 + b + d * d * f64 + 2 * f64 + i64 + d * f64 + f64) + (v + 1) * i64
    if d == 3:
        nodes = 2 * f
        records = wp.types.type_size_in_bytes(_NodeChildren) + wp.types.type_size_in_bytes(_WindingNode)
        search += nodes * (records + i64 + 3 * f64) + f * (i64 + i64 + 9 * f64 + f64 + 9 * f64 + 2 * f64 + 16 * 4)
        search += f * (9 * 4 + f64 + 3 * i64 + i64)
    else:
        search += f * (d * d * f64 + f64 + i64) + v * d * f64
    return surface + tables + search


def prepared_surface(
    points: Float[torch.Tensor, "vertices dim"],
    cells: Int[torch.Tensor, "cells dim"],
    dtype: torch.dtype,
    kernel: str = "reference",
) -> list[torch.Tensor]:
    r"""The surface's side of :func:`interpolated_normal_geometry` for queries of
    ``dtype`` by ``kernel``'s implementation (``isla_geometry_setup``), made once for
    any number of its calls on these ``points`` and ``cells`` (its ``prepared``). It
    takes no gradient: a call whose vertices require one remakes what is
    differentiated."""
    points = points.detach().to(dtype)
    if dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    return _geometry_setup(points, cells, kernel == "fast")


def interpolated_normal_geometry(
    query_points: Float[torch.Tensor, "queries dim"],
    points: Float[torch.Tensor, "vertices dim"],
    cells: Int[torch.Tensor, "cells dim"],
    kernel: str = "reference",
    prepared: list[torch.Tensor] | None = None,
) -> tuple[Float[torch.Tensor, " queries"], Float[torch.Tensor, "queries dim"]]:
    r"""Signed distance and interpolated-normal direction from a boundary surface to
    each query (module docstring): the distance of
    :func:`~physicsnemo.experimental.models.isla._geometry._signed_geometry`,
    bitwise, and the direction :math:`N`, blended over the surface's pieces by each
    piece's share of the largest empty ball around the query
    (:func:`~physicsnemo.experimental.models.isla._geometry._blend_pieces`), with
    each piece's term the interpolated normal from that piece's closest point (module
    docstring, *The blend over the pieces*), in the queries' dtype. Segments in two
    dimensions, triangles in three; ``kernel`` names the search's implementation, as
    there, and ``"fast"`` computes the tables' corner normals, the cones' orientation
    filter and tilts and the direction of triangles by Triton kernels on CUDA, bitwise
    the same, where autograd records nothing, torch's libdevice is found and the call
    is not traced (:mod:`~physicsnemo.experimental.models.isla._geometry_fast`).
    ``prepared`` is the surface's side of the call, made once for any number of calls
    on these ``points`` and ``cells`` by ``kernel``, for queries of this dtype
    (:func:`prepared_surface`), or ``None``: made here. The outputs are the same in
    every bit on CUDA (on CPU to rounding, as the module docstring's *Cost* says of
    any change of the cells a call reaches)."""
    dim = query_points.shape[-1]
    if dim not in (2, 3):
        raise NotImplementedError(
            f"the interpolated-normal direction is implemented in two and three dimensions; got {dim}"
        )
    if cells.shape[0] == 0:
        raise ValueError("the boundary has no cells; there is no surface to measure distance to")
    features, pairs, (canon, parity, n64, idx, weights), pair_search, ties = _closest_features(
        query_points, points, cells, kernel, prepared
    )
    d, u = _signed_geometry(*features)
    tied, on_wall = features[3], features[7]
    ### The tie rows off the surface (of the queries, then of the pairs), and the query
    ### of each.
    n_q = idx.shape[0]
    of_row, wall = torch.arange(n_q, device=idx.device), on_wall
    if pairs is not None:
        of_row, wall = torch.cat([of_row, pairs[1]]), torch.cat([wall, pairs[0][7]])
    tie_row, tie_cell, tie_w = (t[~wall[ties[0]]] for t in ties)
    tie_x = query_points[of_row[tie_row]]
    no = torch.zeros_like(tie_row, dtype=torch.bool)
    ### (each tie row's own closest-point direction, where its interpolated normal
    ### stands in)
    tie_features = _rebuilt_features(
        tie_x, points.to(tie_x.dtype), canon, parity, n64, tie_cell, no, torch.zeros_like(tie_x),
        torch.ones_like(tie_x[:, 0]), no, tie_w,
    )  # fmt: skip
    tie_u = _signed_geometry(*tie_features)[1]
    ### The tables of the cells the queries', the pairs' and the tie rows' closest cells
    ### reach, on those cells and their vertices renumbered in order; the closest cells
    ### become rows of them, mapped to their first copies.
    closest = torch.cat([idx, *([] if pairs is None else [pair_search[0]]), tie_cell])
    ### (the prepared tables, where the vertices take no gradient)
    whole = prepared is not None and not (torch.is_grad_enabled() and points.requires_grad)
    if whole:
        local, pts, first, *tables = prepared[_N_SETUP + 4 :]
        ### (the tables' normals: each cell's, but a later copy's none, as _first_copies)
        n64 = torch.where((first != torch.arange(first.shape[0], device=first.device))[:, None], 0.0, n64)
        tables, closest = [n64, *tables], first[closest]
    else:
        sub = _reached_cells(canon, closest, points.shape[0])
        verts, local = torch.unique(canon[sub], return_inverse=True)
        n64, closest = _first_copies(local, parity[sub], n64[sub], torch.searchsorted(sub, closest))
        pts = points.to(query_points.dtype).double()[verts]
    n_rows = of_row.shape[0]
    idx, pair_idx, tie_idx = closest[:n_q], closest[n_q:n_rows], closest[n_rows:]
    if dim == 3:
        ### (the cones of the vertices the vertex rows of this call land on)
        rows = [(idx, weights, tied), (tie_idx, tie_w, no)]
        if pairs is not None:
            rows.append((pair_idx, pair_search[1], pairs[0][3]))
        at = torch.cat([_vertex_of(local, *r) for r in rows])
        cones = torch.unique(at[at >= 0])
        if whole:
            tables = _FacetTables(*tables, None)
            tables = tables._replace(cones=_vertex_cones(pts, local, tables, cones, kernel))
        else:
            tables = _facet_tables(pts, local, n64, cones, kernel)
        direction = _interpolated_direction
        if kernel == "fast":
            direction = functools.partial(geometry_fast.interpolated_direction, reference=_interpolated_direction)
    else:
        tables = _SegmentTables(*tables[:4], *tables[5:]) if whole else _segment_tables(pts, local, n64)
        direction = _segment_direction
    x = query_points.double()
    ### The queries' rows and the tie rows in one call; at a tie off the surface, the
    ### least-norm point of the tied cells' own interpolated normals at their closest
    ### points.
    n = direction(
        torch.cat([x, x[of_row[tie_row]]]), pts, local, torch.cat([idx, tie_idx]), torch.cat([weights, tie_w]),
        torch.cat([tied, no]), torch.cat([on_wall, no]), torch.cat([u.double(), tie_u.double()]), tables,
    )  # fmt: skip
    at_tie = _grouped_min_norm(tie_row, n[n_q:].detach(), n_rows)
    n = torch.where((tied & ~on_wall)[:, None], at_tie[:n_q], n[:n_q])
    if pairs is not None:
        ### Each piece's term from its own closest point, on the same tables; the
        ### blend's weights are the smooth direction's.
        pair_features, pq, pp, nearest = pairs
        d_k, u_k = _signed_geometry(*pair_features)
        n_k = direction(
            x[pq], pts, local, pair_idx, pair_search[1], pair_features[3], pair_features[7], u_k.double(), tables
        )
        n_k = torch.where((pair_features[3] & ~pair_features[7])[:, None], at_tie[n_q:], n_k)
        n = _blend_pieces(d, n, tied, d_k, n_k, pq, pp, nearest)
    return d, n.to(query_points.dtype)
