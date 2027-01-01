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
Integrated aerodynamic force and moment coefficients from surface fields.

Surface models in this recipe predict, per surface cell, a pressure
coefficient :math:`C_p = (p - p_\\infty)/q_\\infty` and a skin-friction
coefficient vector :math:`C_f = \\tau_w / q_\\infty` (the pipeline's
``NonDimensionalizeByMetadata`` produces exactly these). They are
integrated over the vehicle by
:func:`physicsnemo.metrics.cae.surface_forces.surface_force_moment_coefficients`,
which documents the traction, the integrals and the (drag, lift, side) axes of
the returned ``CD``, ``CL``, ``CS``, ``CMR``, ``CMP`` and ``CMY``. This module
passes it the conventions that the dataset declares.

Conventions and assumptions:

- **Normal orientation.** ``Mesh.cell_normals`` follow the cell winding,
  and stored surfaces are wound either way. A dataset YAML declares where
  its surface's normals point with the top-level key
  ``surface_normals_point``: ``outward`` (the default) or ``inward``.
  With the wrong orientation the pressure force has the wrong sign. The
  surface must be wound consistently. :meth:`ForceContext.coefficients`
  checks the declaration against the sign of the vehicle's enclosed volume
  (:func:`enclosed_volume_evidence`). When the measurement is conclusive and
  disagrees, it raises for a watertight vehicle and warns for an open one,
  whose openings can reverse the sign of its volume. HiLift's wing, a half
  model open at its symmetry plane, draws no conclusion, so its declaration
  stands. The same holds for a vehicle that carries effective cell measures:
  any subsample, and any ``point_sets`` read with ``retain_cells_as``, even
  one that keeps every cell.
- **Wall shear side.** Solvers do not agree on which side the wall shear
  stress acts on. OpenFOAM's ``wallShearStress`` is the stress the wall
  exerts on the fluid, so the friction force on the body is its negative.
  Other solvers write the stress the fluid exerts on the body. A dataset
  YAML declares its convention with the top-level key
  ``wall_shear_acts_on``: ``body`` (the default) or ``fluid``. With the
  wrong side, the friction force is subtracted where it must be added.
- **Checking a dataset.** A wrong declaration gives wrong absolute
  coefficients, and the predicted-vs-reference error does not reveal it,
  because both are integrated the same way. To find a dataset's
  conventions, call :func:`force_moment_coefficients` on one stored case
  with the defaults, once with zero shear and once with zero pressure.
  With zero shear, ``CD`` must be positive for a car, and ``CL`` for a
  wing at a positive angle of attack; if it is negative, the normals
  point ``inward``. With zero pressure, ``CD`` must be positive, because
  the friction force on a body points downstream; if it is negative, the
  wall shear stress acts on the ``fluid``.
- **Reference area / length** are physical-unit quantities supplied by
  the caller. ``CD``/``CL``/``CM`` magnitudes are only physically
  meaningful when ``reference_area`` matches the dataset's convention;
  the predicted-vs-reference comparison is independent of it (a common
  positive scale factor cancels in the relative error).
- **Geometry scale.** Pipeline geometry is non-dimensionalized by
  ``L_ref`` (coordinates divided by ``L_ref``). Pass ``length_scale =
  L_ref`` to integrate on a physical-scale surface; areas and moment
  arms are translation-invariant, so the lost ``CenterMesh`` offset does
  not affect forces. ``ForceContext`` takes moments about the origin of
  this frame by default: the ``CenterMesh`` center, or the files' origin
  for a dataset that does not center. An explicit ``moment_center`` is in
  the case files' coordinates: the stored ``global_data.center`` is
  subtracted from it, so centering does not move it. The point stays fixed
  in the files' frame, so a transform that rotates or moves the geometry
  after reading, such as an augmentation, moves the surface relative to it.
- **Subsampled surfaces.** Cell subsampling, by the reader's
  ``subsample_n_cells`` or by ``SubsampleMesh``, multiplies each retained
  cell's effective measure by ``n_before / n_kept``. ``Mesh.integrate`` uses
  that complete measure to compensate for the retained-area shrinkage. This
  gives an unbiased Horvitz--Thompson estimate when every cell has inclusion
  probability ``n_kept / n_before`` and its field value and physical moment
  reference are fixed independently of the sample.
  The large-population ``poisson_gap`` sampler is approximate, so this
  guarantee does not apply to every ``SubsampleMesh`` path. Predictions
  that depend on the sampled geometry can introduce additional bias.
  Likewise, centering after reader-level subsampling changes the physical
  moment origin between samples; reweighting cannot correct that frame change.
  An explicit ``moment_center`` stays at one physical point instead.
  The reader keeps one contiguous (cyclic) block of cells in storage order.
  Storage order is often spatially coherent, so reader-subsampled estimates
  can be much noisier than those from ``SubsampleMesh``'s uniform random
  subset.
  Subsampled coefficients can have both sampling noise and bias and should be
  checked for convergence with surface resolution.
  ``ForceContext.coefficients``'s 1:1 points/cells contract check cannot
  tell an exact full-surface integral from such an estimate; ``infer.py``
  warns when a vehicle's cell count sits at the ``sampling_resolution``
  cap.
"""

import math
import warnings
from dataclasses import dataclass
from typing import Any, get_args

import torch
from forward_kwargs import walk_path
from jaxtyping import Float
from nondim import NondimFieldType
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from utils import by_source_fields

from physicsnemo.datapipes.keys import as_nested_key
from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.calculus import EFFECTIVE_MEASURE_KEY
from physicsnemo.metrics.cae.surface_forces import (
    NormalsOrientation,
    WallShearSide,
    surface_force_moment_coefficients,
)

### Coefficient keys returned by :func:`force_moment_coefficients`, in a
### stable order so callers can build tables / accumulators against them.
COEFFICIENT_NAMES: tuple[str, ...] = ("CD", "CL", "CS", "CMR", "CMP", "CMY")


def force_moment_coefficients(
    vehicle: Mesh,
    pressure_coeff: Float[torch.Tensor, "n_cells ..."],
    shear_coeff: Float[torch.Tensor, "n_cells 3"],
    *,
    flow_direction: Float[torch.Tensor, "3"],
    up_direction: Float[torch.Tensor, "3"],
    moment_center: Float[torch.Tensor, "3"],
    reference_area: float,
    reference_length: float,
    length_scale: float = 1.0,
    surface_normals_point: NormalsOrientation = "outward",
    wall_shear_acts_on: WallShearSide = "body",
) -> dict[str, float]:
    r"""Integrate per-cell surface coefficients into force/moment scalars.

    Args:
        vehicle: Triangulated surface mesh (codimension-1) carrying the
            body. Its cells define the quadrature; ``cell_normals`` and
            the complete effective cell measures (including sampling corrections)
            are taken from this mesh.
        pressure_coeff: Per-cell pressure coefficient :math:`C_p`, shape
            ``(n_cells,)`` (a trailing singleton dim, e.g. ``(n_cells, 1)``,
            is flattened internally). Must align 1:1 with ``vehicle`` cells.
        shear_coeff: Per-cell skin-friction coefficient vector
            :math:`C_f`, shape ``(n_cells, 3)``, with the dataset's sign.
        flow_direction: Freestream velocity for the sample, shape ``(3,)``
            (defines the drag axis).
        up_direction: Global "up" reference, shape ``(3,)`` (defines the
            lift axis, orthogonalized against drag).
        moment_center: Moment reference point :math:`x_\text{ref}`, shape
            ``(3,)``, in the same (centered, ``length_scale``-applied)
            frame as the mesh.
        reference_area: :math:`A_\text{ref}` in physical units.
        reference_length: :math:`L_\text{ref}` for the moment coefficient.
        length_scale: Factor applied to the mesh geometry before
            integration (pass the pipeline's ``L_ref`` to recover a
            physical-scale surface from non-dimensionalized coordinates).
        surface_normals_point: Where the cell normals of ``vehicle`` point:
            ``"outward"`` (out of the body) or ``"inward"``.
        wall_shear_acts_on: Which side ``shear_coeff`` acts on: ``"body"``
            (the friction force on the body is :math:`+C_f`) or ``"fluid"``
            (it is :math:`-C_f`, as for OpenFOAM's ``wallShearStress``).

    Returns:
        ``{name: float}`` for each of :data:`COEFFICIENT_NAMES`
        (``CD``, ``CL``, ``CS``, ``CMR``, ``CMP``, ``CMY``).
    """
    mesh = vehicle.scale(length_scale) if length_scale != 1.0 else vehicle
    coefficients = surface_force_moment_coefficients(
        mesh,
        pressure_coeff,
        shear_coeff,
        flow_direction=flow_direction,
        up_direction=up_direction,
        moment_center=moment_center,
        reference_area=reference_area,
        reference_length=reference_length,
        surface_normals_point=surface_normals_point,
        wall_shear_acts_on=wall_shear_acts_on,
    )
    ### Batched D2H: one .tolist() for all six coefficients.
    values = torch.stack([coefficients[name] for name in COEFFICIENT_NAMES])
    return dict(zip(COEFFICIENT_NAMES, values.tolist()))


def enclosed_volume_evidence(vehicle: Mesh) -> Float[torch.Tensor, "2"]:
    r"""The vehicle's signed enclosed volume and the margin its sign must clear.

    Returns :math:`(V, B)` as one float64 tensor on the vehicle's device, without
    a host sync. :math:`V = \tfrac13 \sum_c (\mathbf{x}_c - \mathbf{x}_0) \cdot
    \mathbf{n}_c A_c`, with :math:`A_c` the cell areas. :math:`V > 0` on a closed
    surface with outward normals. Moving :math:`\mathbf{x}_0` changes :math:`V` by
    :math:`-\tfrac13 \Delta\mathbf{x} \cdot \mathbf{S}`, with :math:`\mathbf{S} =
    \sum_c \mathbf{n}_c A_c` the net vector area, which is zero on a closed
    surface. :math:`B = \tfrac13 L |\mathbf{S}|`, with :math:`L` the diagonal of
    the vehicle's bounding box, so :math:`|V| > B` gives one sign for every
    :math:`\mathbf{x}_0` in the box. That is the only conclusive case: the normals
    point outward if :math:`V > B` and inward if :math:`V < -B`. An open surface
    draws a conclusion only when the net vector area of its holes is small next
    to its enclosed volume. Openings that face opposite ways, such as an inlet
    and an outlet, cancel in it, so its conclusion can be wrong. A conclusion
    that contradicts the declaration therefore raises only for a watertight
    vehicle, and warns for an open one (:func:`check_surface_normals_point`).

    A half model is open at its symmetry plane, so a contradiction there warns.
    HiLift's wing draws no conclusion, so its declaration stands.

    A subsampled vehicle, one that carries effective cell measures, draws no
    conclusion (:math:`V = 0`, :math:`B = \infty`): a patch of a surface, such as
    one cavity, can enclose the opposite sign. A ``point_sets`` read with
    ``retain_cells_as`` carries them even when it keeps every cell.

    The check reuses the vehicle's cached cell geometry and leaves its caches as
    they were, so the force integral that follows computes the same values as
    without this check. A vehicle stored in half precision is first promoted to
    float32, as the force integral does, so that small cells' areas are not
    rounded away.
    """
    dtype = torch.float64
    device = vehicle.points.device
    if EFFECTIVE_MEASURE_KEY in vehicle.cell_data:
        return torch.stack(
            [torch.zeros((), dtype=dtype, device=device)]
            + [torch.full((), math.inf, dtype=dtype, device=device)]
        )
    geometry_dtype = torch.promote_types(vehicle.points.dtype, torch.float32)
    if vehicle.points.dtype != geometry_dtype:
        vehicle = vehicle.strip_caches().to(geometry_dtype)
    else:
        ### What the check computes stays in the copy's own cache containers.
        vehicle = vehicle.strip_caches(
            keep=[("cell", "areas"), ("cell", "normals"), ("cell", "centroids")]
        )
    ### Each op promotes the normals and centroids to float64 rather than casting
    ### them first, and the product reuses the offsets' buffer.
    area_vectors = vehicle.cell_normals * vehicle.cell_areas.to(dtype).unsqueeze(-1)
    net = area_vectors.sum(0)  # (3,)
    lower, upper = torch.aminmax(vehicle.points.to(dtype), dim=0)
    x0 = (lower + upper) / 2
    volume = (vehicle.cell_centroids - x0).mul_(area_vectors).sum() / 3
    return torch.stack([volume, (upper - lower).norm() * net.norm() / 3])


def check_surface_normals_point(
    volume: float, margin: float, declared: NormalsOrientation, vehicle: Mesh
) -> None:
    """Raise or warn if :func:`enclosed_volume_evidence` is conclusive and disagrees.

    Only a conclusive contradiction reads the vehicle's topology. A watertight
    vehicle then raises. An open one warns, with the same text for every sample,
    so the warning shows once per run.

    Raises:
        ValueError: If ``abs(volume) > margin``, the sign of ``volume``
            contradicts ``declared``, and ``vehicle`` is watertight.
    """
    if not abs(volume) > margin:  # also inconclusive for NaN
        return
    measured = "outward" if volume > 0 else "inward"
    if measured == declared:
        return
    if not vehicle.is_watertight():
        warnings.warn(
            f"The dataset declares surface_normals_point: {declared}, but the "
            f"vehicle's enclosed volume says {measured}. The vehicle is open, so "
            "the sign of its volume can mislead. Check one vehicle as the model "
            "reads it, after the model config's transforms, with "
            "force_moment_coefficients and zero shear: CD must be positive for a "
            "car, and CL for a wing at a positive angle of attack. If it is "
            "negative, correct the dataset YAML's surface_normals_point, or the "
            "model config's dataset_overrides.",
            stacklevel=2,
        )
        return
    raise ValueError(
        f"The dataset declares surface_normals_point: {declared}, but the "
        f"vehicle's enclosed volume says {measured} (signed volume {volume:.4g}, "
        f"beyond its margin {margin:.4g}). Correct the dataset YAML's "
        "surface_normals_point, or the model config's dataset_overrides."
    )


def surface_force_fields(
    field_types: dict[str, NondimFieldType],
    target_sources: dict[str, str] | None = None,
) -> tuple[str, str] | None:
    """Identify the (pressure, shear) field names for force integration.

    Returns the field names whose non-dim recipes are ``"pressure"`` and
    ``"stress"`` (i.e. :math:`C_p` and :math:`C_f`), or ``None`` if the
    dataset does not declare both -- e.g. volume runs, which carry no
    surface traction, so force integration auto-skips. With
    *target_sources*, the first pair of target names whose source fields
    have those recipes and share a source mesh.
    """
    if target_sources is not None:
        split = {n: p.split(".point_data.", 1) for n, p in target_sources.items()}
        kind = {n: field_types.get(leaf) for n, (_, leaf) in split.items()}
        pairs = (
            (p, s)
            for p, (mesh_p, _) in split.items()
            for s, (mesh_s, _) in split.items()
            if kind[p] == "pressure" and kind[s] == "stress" and mesh_p == mesh_s
        )
        return next(pairs, None)
    pressure = next((n for n, t in field_types.items() if t == "pressure"), None)
    shear = next((n for n, t in field_types.items() if t == "stress"), None)
    if pressure is None or shear is None:
        return None
    return pressure, shear


@dataclass(frozen=True, eq=False)
class ForceContext:
    """Resolved configuration for integrating surface force/moment coefficients.

    Built once per run via :meth:`from_config`; :meth:`coefficients`
    then integrates the predicted + reference coefficients for each
    surface sample. Auto-disables (``from_config`` returns ``None``) when
    force coefficients are turned off or the dataset has no Cp/Cf fields.
    """

    pressure_field: str
    shear_field: str
    reference_area: float
    reference_length: float | None
    moment_center: torch.Tensor | None
    up_direction: torch.Tensor
    surface_normals_point: NormalsOrientation = "outward"
    wall_shear_acts_on: WallShearSide = "body"

    def __post_init__(self) -> None:
        ### Fail at setup, not on the first sample, for a misspelled value.
        for key, allowed in (
            ("surface_normals_point", get_args(NormalsOrientation)),
            ("wall_shear_acts_on", get_args(WallShearSide)),
        ):
            if getattr(self, key) not in allowed:
                raise ValueError(
                    f"{key} must be one of {allowed}, got {getattr(self, key)!r}."
                )

    @classmethod
    def from_config(
        cls,
        force_cfg: DictConfig | None,
        field_types: dict[str, NondimFieldType],
        device: torch.device | str,
        dataset_cfg: DictConfig | None = None,
        target_sources: dict[str, str] | None = None,
    ) -> "ForceContext | None":
        """Build a context from the ``force_coefficients`` config block.

        ``dataset_cfg`` is the dataset YAML. Its top-level keys
        ``surface_normals_point`` and ``wall_shear_acts_on`` declare the
        conventions of the stored surface (see the module docstring). A
        missing key, or no dataset config, means ``outward`` and ``body``.
        ``target_sources`` picks fields on one mesh (see
        :func:`surface_force_fields`).

        Returns ``None`` when the block is absent, disabled, or the
        dataset declares no pressure + shear surface fields (so callers
        can simply skip force integration).
        """
        if force_cfg is None or not force_cfg.get("enabled", False):
            return None
        fields = surface_force_fields(field_types, target_sources)
        if fields is None:
            return None
        pressure_field, shear_field = fields
        conventions = {
            key: default
            if dataset_cfg is None
            else OmegaConf.select(dataset_cfg, key, default=default)
            for key, default in (
                ("surface_normals_point", "outward"),
                ("wall_shear_acts_on", "body"),
            )
        }
        ref_len = force_cfg.get("reference_length", None)
        center = force_cfg.get("moment_center", None)
        ### `list()` resolves a ListConfig (iteration resolves any
        ### interpolations) and passes a plain-list default through
        ### unchanged, so absent keys genuinely fall back to the defaults.
        return cls(
            pressure_field=pressure_field,
            shear_field=shear_field,
            reference_area=float(force_cfg.get("reference_area", 1.0)),
            reference_length=float(ref_len) if ref_len is not None else None,
            moment_center=None
            if center is None
            else torch.tensor(list(center), dtype=torch.float32, device=device),
            up_direction=torch.tensor(
                list(force_cfg.get("up_direction", [0.0, 0.0, 1.0])),
                dtype=torch.float32,
                device=device,
            ),
            **conventions,
        )

    def coefficients(
        self,
        domain: DomainMesh,
        pred_pts: TensorDict,
        true_pts: TensorDict,
        normalizer: Any | None,
        target_sources: dict[str, str] | None = None,
    ) -> tuple[dict[str, float], dict[str, float]] | None:
        """Integrate predicted + reference coefficients for one surface sample.

        ``pred_pts`` / ``true_pts`` are per-point (training-space)
        prediction / target TensorDicts; they are un-normalized (when a
        *normalizer* is supplied) into Cp / Cf coefficient space -- always,
        independent of any physical re-dimensionalization -- before
        integration over the ``vehicle`` boundary. Returns ``None`` when
        the sample is not a surface case (no ``vehicle`` boundary, or the
        interior points do not map 1:1 to the vehicle cells). With
        *target_sources*, the pressure and shear targets are integrated on
        the point set that holds them both, which must then sit at the
        vehicle cell centroids (else this warns once and returns ``None``).
        A conclusive enclosed volume that contradicts ``surface_normals_point``
        raises for a watertight vehicle and warns for an open one (see
        :func:`check_surface_normals_point`).
        """
        if "vehicle" not in domain.boundary_names:
            return None
        vehicle = domain.boundaries["vehicle"]
        sources = target_sources or {}
        paths = {
            sources.get(n, "interior").split(".point_data.")[0]
            for n in (self.pressure_field, self.shear_field)
        }
        if len(paths) != 1:
            return None
        surface = walk_path(domain, paths.pop())
        ### Surface contract: the prediction points are the vehicle cell
        ### centroids, so predictions align 1:1 with cells. A mismatch
        ### means this is not a surface case (e.g. a volume interior).
        if surface.n_points != vehicle.n_cells:
            return None
        ### A pose rotates the queries and the vehicle's vertices apart, so a
        ### coordinate near zero keeps rounding on the scale of the largest one,
        ### M. A rotated coordinate is off by at most 3 sqrt(3) u M (u = eps / 2),
        ### and the centroid's mean adds 3 u M: under 7 eps M between the two.
        ### Twice that covers the stored centroids' own rounding. A shuffled
        ### query is off by a cell's size, far more. The relative tolerance is
        ### `torch.allclose`'s default, and the check reads the host once.
        if target_sources is not None and vehicle.n_cells:
            centroids = vehicle.cell_centroids
            atol = 16 * torch.finfo(centroids.dtype).eps * vehicle.points.abs().amax()
            gap = (surface.points - centroids).abs()
            if not bool((gap <= atol + 1e-5 * centroids.abs()).all()):
                warnings.warn(
                    "Surface targets are not aligned with vehicle cells; "
                    "skipping force integration",
                    stacklevel=2,
                )
                return None

        unnorm = normalizer.inverse_td if normalizer is not None else (lambda td: td)
        pred_coeff = by_source_fields(pred_pts.float(), target_sources, unnorm)
        true_coeff = by_source_fields(true_pts.float(), target_sources, unnorm)

        gd = domain.global_data
        evidence = enclosed_volume_evidence(vehicle)
        ### One read for the orientation check and the length scale.
        reads = [evidence] + (
            [gd["L_ref"].reshape(1).to(evidence)] if "L_ref" in gd else []
        )
        volume, margin, *l_ref = torch.cat(reads).tolist()
        check_surface_normals_point(volume, margin, self.surface_normals_point, vehicle)
        length_scale = l_ref[0] if l_ref else 1.0
        ref_len = (
            self.reference_length if self.reference_length is not None else length_scale
        )
        if self.moment_center is None:
            moment_center = torch.zeros_like(self.up_direction)
        elif "center" in gd:
            moment_center = self.moment_center - gd["center"]
        else:
            moment_center = self.moment_center
        common = dict(
            flow_direction=gd["U_inf"],
            up_direction=self.up_direction,
            moment_center=moment_center,
            reference_area=self.reference_area,
            reference_length=ref_len,
            length_scale=length_scale,
            surface_normals_point=self.surface_normals_point,
            wall_shear_acts_on=self.wall_shear_acts_on,
        )
        ### Field names come from the dataset YAML and may spell nested
        ### leaves ("solution.pressure"); resolve them to TensorDict keys.
        pressure_key = as_nested_key(self.pressure_field)
        shear_key = as_nested_key(self.shear_field)
        pred = force_moment_coefficients(
            vehicle,
            pred_coeff[pressure_key],
            pred_coeff[shear_key],
            **common,
        )
        true = force_moment_coefficients(
            vehicle,
            true_coeff[pressure_key],
            true_coeff[shear_key],
            **common,
        )
        return pred, true


class ForceAccumulator:
    """Running sums of per-sample force/moment coefficients for reporting.

    Accumulates predicted / reference means and per-coefficient MAE across
    samples. A sample with a non-finite coefficient, such as one with a NaN
    cell, is left out and counted in ``skipped``, as the field metrics leave
    out NaN. ``totals``, ``count`` and ``skipped`` are public so an external
    all-reduce can fold them across ranks before :meth:`summary`.
    """

    def __init__(self) -> None:
        ### Pre-populate every coefficient key at zero so the key set is
        ### identical on every rank, whether or not that rank's shard
        ### contained a surface sample. ``infer._allreduce_sums`` folds
        ### ``totals`` into a single fixed-length tensor for the cross-rank
        ### all-reduce; a rank that never called ``update`` would otherwise
        ### pack a shorter tensor and deadlock (NCCL) / abort (gloo) the
        ### collective. ``count`` stays 0 on such a rank, so the reported
        ### means are unaffected.
        self.totals: dict[str, float] = {
            f"{name}_{stat}": 0.0
            for name in COEFFICIENT_NAMES
            for stat in ("pred", "true", "mae")
        }
        self.count: int = 0
        self.skipped: int = 0

    def update(self, pred: dict[str, float], true: dict[str, float]) -> None:
        """Fold one sample's predicted / reference coefficients into the sums."""
        if not all(
            math.isfinite(sample[name])
            for sample in (pred, true)
            for name in COEFFICIENT_NAMES
        ):
            self.skipped += 1
            return
        for name in COEFFICIENT_NAMES:
            self.totals[f"{name}_pred"] += pred[name]
            self.totals[f"{name}_true"] += true[name]
            self.totals[f"{name}_mae"] += abs(pred[name] - true[name])
        self.count += 1

    def summary(self) -> tuple[list[list[str]], dict[str, dict[str, float]]]:
        """Return ``(table_rows, jsonl_dict)`` of mean pred / true / MAE per coeff."""
        denom = max(self.count, 1)
        rows: list[list[str]] = []
        summary: dict[str, dict[str, float]] = {}
        for name in COEFFICIENT_NAMES:
            mean_pred = self.totals[f"{name}_pred"] / denom
            mean_true = self.totals[f"{name}_true"] / denom
            mae = self.totals[f"{name}_mae"] / denom
            summary[name] = {"pred_mean": mean_pred, "true_mean": mean_true, "mae": mae}
            rows.append([name, f"{mean_pred:.5f}", f"{mean_true:.5f}", f"{mae:.5f}"])
        return rows, summary
