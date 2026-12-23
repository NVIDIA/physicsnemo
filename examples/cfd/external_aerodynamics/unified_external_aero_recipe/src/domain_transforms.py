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

"""
Mesh transforms of this recipe.

- :class:`AddBoxBoundaries`: the faces of a box-shaped domain (SHIFT-SUV's
  CFD box), built from constants, for datasets whose case files do not store
  them.
- :class:`AddHemisphereBoundaries`: the far field of a half-model domain
  inside a hemisphere (HiLift's), split into inlet and outlet by each case's
  freestream.
- :class:`AreaPoissonSubsampleMesh`: a draw of a surface's cells in proportion
  to their area, for scoring.

Recipe-local module registered into the global datapipe component registry
so the classes can be referenced via ``${dp:...}`` short names in Hydra
YAML configs. Import this module before Hydra instantiation
(``src/datasets.py`` does this at import time).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from jaxtyping import Float
from tensordict import TensorDict

from physicsnemo.datapipes.registry import register
from physicsnemo.datapipes.transforms.mesh.base import MeshTransform
from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.calculus.measure import scale_measures
from physicsnemo.mesh.primitives.planar import structured_grid
from physicsnemo.mesh.primitives.surfaces import hemisphere
from physicsnemo.mesh.repair import remove_isolated_points
from physicsnemo.mesh.sampling.systematic_sampling import _pps_inclusion_probabilities

_BOX_FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


def _box_face(bounds: torch.Tensor, face: str, n_per_side: tuple[int, int]) -> Mesh:
    """One face of the box ``bounds`` (``(3, 2)``, min and max per axis).

    A structured grid of ``n_per_side`` points along its two in-plane axes (in
    xyz order), two triangles per quad, every normal into the box.
    """
    axis, side = "xyz".index(face[0]), 0 if face.endswith("min") else 1
    a, b = [i for i in range(3) if i != axis]
    grid = structured_grid.load(
        x_min=float(bounds[a, 0]),
        x_max=float(bounds[a, 1]),
        y_min=float(bounds[b, 0]),
        y_max=float(bounds[b, 1]),
        n_x=n_per_side[0],
        n_y=n_per_side[1],
        device=bounds.device,
    )
    points = torch.empty(grid.n_points, 3, dtype=bounds.dtype, device=bounds.device)
    points[:, axis] = bounds[axis, side]
    points[:, a], points[:, b] = grid.points[:, 0], grid.points[:, 1]
    cells = grid.cells
    p0, p1, p2 = points[cells[0]]
    inward = 1.0 if side == 0 else -1.0
    if float(torch.linalg.cross(p1 - p0, p2 - p0)[axis]) * inward < 0:
        cells = cells[:, [0, 2, 1]]
    return Mesh(points=points, cells=cells)


@register()
class AddBoxBoundaries(MeshTransform):
    r"""Add the faces of a box-shaped flow domain as named boundaries.

    For datasets whose case files store the body alone while the CFD domain
    is a box. Each face is a structured grid of ``n_per_side`` points along
    its two in-plane axes, triangulated, with every normal into the box (the
    fluid). ``faces`` names each boundary and the faces it holds (several
    faces merge into one mesh). It must hold each of the six faces exactly
    once, so the box is closed.

    On a :class:`~physicsnemo.mesh.DomainMesh` the faces join its boundaries.
    On a bare :class:`~physicsnemo.mesh.Mesh` the result is a ``DomainMesh``
    with the mesh as its interior and the faces as its boundaries, the shape
    that ``MeshReaderWithGlobalData`` returns with ``domain_boundaries``.
    Apply it in the files' raw coordinates, before every pose, so that the
    later transforms move the faces with the body (for example first in a
    model config's ``dataset_prepend_transforms``). The faces are built
    once, on CPU, and each sample gets them on its own device and dtype.

    Parameters
    ----------
    bounds : sequence of sequence of float
        ``[[x_min, x_max], [y_min, y_max], [z_min, z_max]]``.
    faces : dict[str, sequence of str]
        ``{boundary name: [face, ...]}``, each face one of ``x_min``,
        ``x_max``, ``y_min``, ``y_max``, ``z_min``, ``z_max``.
    n_per_side : sequence of int, default (20, 20)
        Points along each in-plane axis of a face (722 triangles per face at
        the default).

    Raises
    ------
    ValueError
        If ``bounds`` or ``faces`` is unset (a dataset file without
        ``domain_box``), if ``bounds`` is not ``(3, 2)`` with min < max on
        each axis, if ``faces`` does not hold each face exactly once, or, on
        a ``DomainMesh``, if it has a boundary of one of the names already.
    """

    def __init__(
        self,
        bounds: Sequence[Sequence[float]],
        faces: dict[str, Sequence[str]],
        n_per_side: Sequence[int] = (20, 20),
    ) -> None:
        super().__init__()
        if bounds is None or faces is None:
            raise ValueError(
                "AddBoxBoundaries: bounds and faces are unset; the dataset file "
                "must define domain_box"
            )
        self.bounds = torch.tensor(bounds, dtype=torch.float32)
        if tuple(self.bounds.shape) != (3, 2) or not bool(
            (self.bounds[:, 0] < self.bounds[:, 1]).all()
        ):
            raise ValueError(
                f"AddBoxBoundaries: bounds must be [[min, max]] * 3 with min < max, "
                f"got {bounds!r}"
            )
        self.faces = {str(name): [str(f) for f in fs] for name, fs in faces.items()}
        held = sorted(f for fs in self.faces.values() for f in fs)
        if held != sorted(_BOX_FACES) or not all(self.faces.values()):
            raise ValueError(
                f"AddBoxBoundaries: faces must hold each of {list(_BOX_FACES)} "
                f"exactly once, got {self.faces!r}"
            )
        self.n_per_side = (int(n_per_side[0]), int(n_per_side[1]))
        self._meshes = {}
        for name, fs in self.faces.items():
            parts = [_box_face(self.bounds, f, self.n_per_side) for f in fs]
            self._meshes[name] = parts[0] if len(parts) == 1 else Mesh.merge(parts)
        ### The faces on each device and dtype that samples use, copied once.
        self._placed: dict[tuple[torch.device, torch.dtype], dict[str, Mesh]] = {}

    def _boundaries(self, like: torch.Tensor) -> dict[str, Mesh]:
        key = (like.device, like.dtype)
        if key not in self._placed:
            self._placed[key] = {
                name: m.to(device=like.device, dtype=like.dtype)
                for name, m in self._meshes.items()
            }
        ### Each sample gets its own face meshes over the cached tensors, so a
        ### later step that writes into one cannot reach the next sample.
        return {name: m.with_data() for name, m in self._placed[key].items()}

    def __call__(self, mesh: Mesh) -> DomainMesh:  # type: ignore[override]
        """The mesh as the interior of a ``DomainMesh`` whose boundaries are the faces."""
        return DomainMesh(
            interior=mesh,
            boundaries=self._boundaries(mesh.points),
            global_data=mesh.global_data,
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Add the faces beside the domain's boundaries."""
        taken = [n for n in self.faces if n in domain.boundary_names]
        if taken:
            raise ValueError(f"AddBoxBoundaries: boundaries {taken!r} exist already")
        return DomainMesh(
            interior=domain.interior,
            boundaries={
                **{n: domain.boundaries[n] for n in domain.boundary_names},
                **self._boundaries(domain.interior.points),
            },
            global_data=domain.global_data,
        )

    def extra_repr(self) -> str:
        """The box, its named faces and the grid size."""
        return (
            f"bounds={self.bounds.tolist()}, faces={self.faces}, "
            f"n_per_side={self.n_per_side}"
        )


@register()
class AddHemisphereBoundaries(MeshTransform):
    r"""Add the far field of a half-model domain inside a hemisphere.

    For datasets whose case files store the body alone while the CFD domain
    is the half space ``y >= 0`` inside a hemisphere about the origin, as
    HiLift's is. The far field is the library's hemisphere primitive of
    ``radius``, turned so that its pole is on ``+y`` and its equator on the
    plane ``y = 0``, with every normal toward the origin (into the fluid). Its
    cells are split by each case's freestream ``global_data["U_inf"]``, which
    must lie in the plane ``y = 0`` (no sideslip, as in a half-model's CFD).
    Each cell's image under a half turn about the pole axis is another cell,
    and the turn changes the sign of ``dot(centroid, U_inf)``. Of each such
    pair, the cell with the smaller ``dot(centroid, U_inf)`` is in ``inlet``
    and the other in ``outlet``. That is the rule of physicsnemo-curator's
    ``HemisphereBoundaries`` (``inlet`` where ``dot(centroid, U_inf) <= 0``),
    except that a pair whose dot products are both 0 splits one to each half.
    So each half holds half of the cells, and the split reads nothing on the
    host. Both halves keep all of the hemisphere's points, so each holds the
    points that only the other half's cells use.

    On a :class:`~physicsnemo.mesh.DomainMesh` the halves join its boundaries,
    and ``U_inf`` is read from its ``global_data``. On a bare
    :class:`~physicsnemo.mesh.Mesh` the result is a ``DomainMesh`` with the
    mesh as its interior and the halves as its boundaries. Apply it in the
    files' raw coordinates, before every pose, so that the later transforms
    move the far field with the body (for example first in a model config's
    ``dataset_prepend_transforms``). The hemisphere and its cell pairs are
    built once, on CPU, and copied once to each device and dtype that samples
    use.

    Parameters
    ----------
    radius : float
        The hemisphere's radius, in the files' units.
    theta_resolution : int, default 64
        Points around the equator, an even number so that the half turn maps
        cells onto cells.
    phi_resolution : int, default 32
        Points from the equator to the pole, the pole included (3,904
        triangles at the defaults).

    Raises
    ------
    ValueError
        If ``radius`` is unset (a dataset file without ``domain_hemisphere``)
        or not finite and positive, if ``theta_resolution`` is odd, if the
        sample has no ``U_inf`` of shape ``(3,)``, or, on a ``DomainMesh``, if
        it has a boundary named ``inlet`` or ``outlet`` already.
    RuntimeError
        If ``U_inf`` is zero, not finite, or has a ``y`` component beyond
        rounding. The check runs on the sample's device without a host sync,
        so on CUDA it is a device-side assert.
    """

    def __init__(
        self,
        radius: float,
        theta_resolution: int = 64,
        phi_resolution: int = 32,
    ) -> None:
        super().__init__()
        if radius is None:
            raise ValueError(
                "AddHemisphereBoundaries: radius is unset; the dataset file must "
                "define domain_hemisphere"
            )
        if not (math.isfinite(radius) and radius > 0):
            raise ValueError(
                "AddHemisphereBoundaries: radius must be finite and > 0, got "
                f"{radius!r}"
            )
        if int(theta_resolution) % 2:
            raise ValueError(
                "AddHemisphereBoundaries: theta_resolution must be even, got "
                f"{theta_resolution!r}"
            )
        self.radius = float(radius)
        self.theta_resolution = int(theta_resolution)
        self.phi_resolution = int(phi_resolution)
        mesh = hemisphere.load(
            radius=self.radius,
            theta_resolution=self.theta_resolution,
            phi_resolution=self.phi_resolution,
        )
        ### Swapping y and z puts the pole on +y and reverses the orientation,
        ### so the primitive's outward normals point to the origin. Since
        ### cos(pi / 2) is not 0 in float32, the equator lies just below
        ### y = 0; put it on the plane.
        points = mesh.points[:, [0, 2, 1]]
        points[:, 1] = points[:, 1].clamp(min=0.0)
        self._mesh = Mesh(points=points, cells=mesh.cells)
        ### The primitive's cells come in rows of theta_resolution with the
        ### azimuth fastest, so the half turn about the pole maps the first
        ### half of each row onto its second half.
        rows = torch.arange(self._mesh.n_cells).view(-1, self.theta_resolution)
        half = self.theta_resolution // 2
        first, second = rows[:, :half].reshape(-1), rows[:, half:].reshape(-1)
        cells, centroids = self._mesh.cells, self._mesh.cell_centroids
        ### The points, each pair's cells and their centroids, on CPU.
        self._parts = (
            points,
            cells[first],
            cells[second],
            centroids[first],
            centroids[second],
        )
        ### The same on each device and dtype that samples use, copied once.
        self._placed: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]
        ] = {}

    def _boundaries(
        self, global_data: TensorDict, like: Float[torch.Tensor, "n_points 3"]
    ) -> dict[str, Mesh]:
        u_inf = global_data["U_inf"] if "U_inf" in global_data.keys() else None
        if u_inf is None or tuple(u_inf.shape) != (3,):
            raise ValueError(
                "AddHemisphereBoundaries: the sample needs global_data['U_inf'] of "
                f"shape (3,), got {None if u_inf is None else tuple(u_inf.shape)}"
            )
        key = (like.device, like.dtype)
        if key not in self._placed:
            ### Blocking copies: one host sync per device and dtype, which also
            ### fills the cache before another prefetch stream reads it.
            self._placed[key] = tuple(
                t.to(like.dtype if t.is_floating_point() else t.dtype).to(like.device)
                for t in self._parts
            )
        points, cells_a, cells_b, centroids_a, centroids_b = self._placed[key]
        u_inf = u_inf.to(like.dtype)
        speed = torch.linalg.vector_norm(u_inf)
        rounding = 4 * torch.finfo(like.dtype).eps * speed
        torch._assert_async(
            torch.isfinite(u_inf).all() & (speed > 0) & (u_inf[1].abs() <= rounding),
            "AddHemisphereBoundaries: U_inf must be finite, nonzero and in y = 0",
        )
        ### Of each cell and its image, the more upstream one is in the inlet.
        take_a = (centroids_a @ u_inf <= centroids_b @ u_inf)[:, None]
        return {
            "inlet": Mesh(points=points, cells=torch.where(take_a, cells_a, cells_b)),
            "outlet": Mesh(points=points, cells=torch.where(take_a, cells_b, cells_a)),
        }

    def __call__(self, mesh: Mesh) -> DomainMesh:  # type: ignore[override]
        """The mesh as the interior of a ``DomainMesh`` whose boundaries are the far field."""
        return DomainMesh(
            interior=mesh,
            boundaries=self._boundaries(mesh.global_data, mesh.points),
            global_data=mesh.global_data,
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Add the inlet and the outlet beside the domain's boundaries."""
        taken = [n for n in ("inlet", "outlet") if n in domain.boundary_names]
        if taken:
            raise ValueError(
                f"AddHemisphereBoundaries: boundaries {taken!r} exist already"
            )
        return DomainMesh(
            interior=domain.interior,
            boundaries={
                **{n: domain.boundaries[n] for n in domain.boundary_names},
                **self._boundaries(domain.global_data, domain.interior.points),
            },
            global_data=domain.global_data,
        )

    def extra_repr(self) -> str:
        """The radius and the grid size."""
        return (
            f"radius={self.radius}, theta_resolution={self.theta_resolution}, "
            f"phi_resolution={self.phi_resolution}"
        )


@register()
class AreaPoissonSubsampleMesh(MeshTransform):
    r"""Keep each cell independently with probability proportional to its area.

    Cell :math:`i`, of area :math:`a_i`, is kept with probability
    :math:`\pi_i = \min(1, c\, a_i)`, with :math:`c` the one constant for
    which the :math:`\pi_i` sum to ``n_cells_expected`` (or to the count of
    cells of positive area, if that is smaller). This is the exact fixed point
    of capping and rescaling, computed in float64 as the library's systematic
    sampler computes it. Each kept cell's measure is divided by its
    :math:`\pi_i`, so a measure-weighted sum over the kept cells is an
    unbiased (Horvitz-Thompson) estimate of the integral over the surface.

    The kept cells sample the surface uniformly by area, whatever the mesher's
    refinement, except in the cells that are always kept. These are the cells
    of area at least the surface's area over ``n_cells_expected``, and perhaps
    some smaller ones that the rescaling caps. :class:`SubsampleMesh` samples
    uniformly over cells instead, and so follows the refinement. Scoring a
    model on this draw shows how much its error depends on the mesh that
    samples the surface. The kept count varies per sample around
    ``n_cells_expected``. A mesh with ``n_cells_expected`` cells or fewer
    passes unchanged, apart from the cast below. Otherwise, cells of zero or
    non-finite area are never kept. Points that no kept cell uses are removed.

    A mesh in half precision is cast to float32 and comes back so, since a
    kept cell's measure, about the surface's area over ``n_cells_expected``,
    can exceed float16's range. The uniforms are float64 for every dtype, so a
    seed keeps the same cells of a float16 mesh and of its float32 copy.

    Parameters
    ----------
    n_cells_expected : int
        The expected number of kept cells.

    Raises
    ------
    ValueError
        If a mesh to subsample has no cell of positive, finite area, or if the
        draw keeps no cell. The chance of an empty draw is about
        :math:`e^{-n}` for ``n_cells_expected`` :math:`= n`, so only tiny
        budgets meet it.
    """

    def __init__(self, n_cells_expected: int) -> None:
        super().__init__()
        self.n_cells_expected = int(n_cells_expected)
        self._generator: torch.Generator | None = None

    def __call__(self, mesh: Mesh) -> Mesh:
        """Draw the cells and divide each kept cell's measure by its probability."""
        ### In half precision the areas' sum overflows and small cells' areas
        ### round to zero, so read them in at least float32, as
        ### surface_force_moment_coefficients does. Strip the caches first: a
        ### cast keeps cached half-precision geometry.
        dtype = torch.promote_types(mesh.points.dtype, torch.float32)
        if mesh.points.dtype != dtype:
            mesh = mesh.strip_caches().to(dtype)
        n = mesh.n_cells
        if n <= self.n_cells_expected:
            return mesh
        areas = mesh.cell_areas.double()
        areas = torch.where(torch.isfinite(areas), areas, torch.zeros_like(areas))
        ### No host sync until the draw: the budget is filled on the device,
        ### not copied there, and the library's helper reads nothing on the
        ### host. The helper is private, but it is the exact capped fixed point
        ### the library's own draws use, so the recipe shares it rather than
        ### copy it. All-zero areas give every pi 0.
        budget = areas.new_full((), self.n_cells_expected)
        pi = _pps_inclusion_probabilities(areas, budget)
        u = torch.rand(n, device=pi.device, dtype=pi.dtype, generator=self._generator)
        ### The kept count is data-dependent: this nonzero, and the point
        ### compaction after it (as in SubsampleMesh), are the draw's host syncs.
        kept = (u < pi).nonzero(as_tuple=True)[0]
        if kept.numel() == 0:
            if not bool((areas > 0).any()):
                raise ValueError(
                    "AreaPoissonSubsampleMesh: no cell has a positive, finite area"
                )
            raise ValueError(
                f"AreaPoissonSubsampleMesh: the draw kept none of {n} cells; raise "
                f"n_cells_expected ({self.n_cells_expected}), since the chance of "
                "an empty draw is about exp(-n_cells_expected)"
            )
        kept_pi = pi[kept]
        mesh, _ = remove_isolated_points(mesh.slice_cells(kept))
        scale_measures(mesh, (1.0 / kept_pi).to(mesh.points.dtype))
        return mesh

    def extra_repr(self) -> str:
        """The expected kept count."""
        return f"n_cells_expected={self.n_cells_expected}"
