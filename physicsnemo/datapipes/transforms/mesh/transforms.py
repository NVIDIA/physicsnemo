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
Deterministic mesh transforms (Mesh -> Mesh) and terminal conversions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

import torch
from jaxtyping import Float, Int
from tensordict import TensorDict

from physicsnemo.datapipes._local_shard import (
    AREA_WEIGHTED_CENTER,
    POINT_MEAN,
    LocalMeshShard,
)
from physicsnemo.datapipes.keys import (
    KEY_SEPARATOR,
    NestedKey,
    as_nested_key,
    as_nested_keys,
    exclude_keys,
    key_to_str,
    rename_keys,
    require_keys,
)
from physicsnemo.datapipes.registry import register
from physicsnemo.datapipes.transforms.mesh.base import MeshTransform
from physicsnemo.mesh import (
    MESH_FIELD_ASSOCIATIONS,
    DomainMesh,
    Mesh,
    MeshFieldAssociation,
)
from physicsnemo.mesh.calculus.measure import (
    EFFECTIVE_MEASURE_KEY,
    cell_measures,
    point_measure_dimension,
    point_measures,
    scale_measures,
    set_point_measures,
)
from physicsnemo.utils import weighted_multinomial


@register()
class ScaleMesh(MeshTransform):
    r"""Scale mesh geometry (and optionally point/cell/global data) by a uniform factor."""

    local_shard_safe = True

    def __init__(
        self,
        factor: float | Float[torch.Tensor, ""],
        transform_point_data: bool = False,
        transform_cell_data: bool = False,
        transform_global_data: bool = False,
    ) -> None:
        super().__init__()
        self.factor = factor
        self.transform_point_data = transform_point_data
        self.transform_cell_data = transform_cell_data
        self.transform_global_data = transform_global_data

    def __call__(self, mesh: Mesh) -> Mesh:
        return mesh.scale(
            self.factor,
            transform_point_data=self.transform_point_data,
            transform_cell_data=self.transform_cell_data,
            transform_global_data=self.transform_global_data,
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Apply uniform scaling to a :class:`DomainMesh`.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        DomainMesh
            Scaled domain mesh.
        """
        return domain.scale(
            self.factor,
            transform_point_data=self.transform_point_data,
            transform_cell_data=self.transform_cell_data,
            transform_global_data=self.transform_global_data,
        )

    def extra_repr(self) -> str:
        return f"factor={self.factor}"


@register()
class TranslateMesh(MeshTransform):
    r"""Translate mesh geometry by a vector."""

    local_shard_safe = True

    def __init__(
        self, vector: Float[torch.Tensor, " spatial_dims"] | list[float]
    ) -> None:
        super().__init__()
        if not isinstance(vector, torch.Tensor):
            vector = torch.tensor(vector, dtype=torch.float32)
        self.vector = vector

    def __call__(self, mesh: Mesh) -> Mesh:
        return mesh.translate(self.vector.to(mesh.points.device))

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Apply translation to a :class:`DomainMesh`.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        DomainMesh
            Translated domain mesh.
        """
        return domain.translate(self.vector.to(domain.interior.points.device))

    def extra_repr(self) -> str:
        return f"vector={self.vector.tolist()}"


@register()
class RotateMesh(MeshTransform):
    r"""Rotate mesh geometry (and optionally point/cell/global data) about an axis."""

    local_shard_safe = True

    def __init__(
        self,
        angle: float,
        axis: Float[torch.Tensor, " spatial_dims"]
        | list
        | tuple
        | Literal["x", "y", "z"]
        | None = None,
        center: Float[torch.Tensor, " spatial_dims"] | list | tuple | None = None,
        transform_point_data: bool = False,
        transform_cell_data: bool = False,
        transform_global_data: bool = False,
    ) -> None:
        super().__init__()
        self.angle = angle
        self.axis = axis
        self.center = center
        self.transform_point_data = transform_point_data
        self.transform_cell_data = transform_cell_data
        self.transform_global_data = transform_global_data

    def __call__(self, mesh: Mesh) -> Mesh:
        return mesh.rotate(
            self.angle,
            axis=self.axis,
            center=self.center,
            transform_point_data=self.transform_point_data,
            transform_cell_data=self.transform_cell_data,
            transform_global_data=self.transform_global_data,
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Apply rotation to a :class:`DomainMesh`.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        DomainMesh
            Rotated domain mesh.
        """
        return domain.rotate(
            self.angle,
            axis=self.axis,
            center=self.center,
            transform_point_data=self.transform_point_data,
            transform_cell_data=self.transform_cell_data,
            transform_global_data=self.transform_global_data,
        )

    def extra_repr(self) -> str:
        parts = [f"angle={self.angle}"]
        if self.axis is not None:
            parts.append(f"axis={self.axis}")
        if self.center is not None:
            parts.append(f"center={self.center}")
        return ", ".join(parts)


@register()
class CenterMesh(MeshTransform):
    r"""Translate mesh so its center of mass is at the origin.

    Parameters
    ----------
    use_area_weighting : bool, default ``True``
        Weight cell centroids by cell area when computing the center. If
        ``False``, use the arithmetic mean of the mesh points.
    store_center_as : str or None, default ``None``
        Optional ``global_data`` key under which to store the center that was
        subtracted, so inference can shift results back. A dotted name is a
        nested key, as in the other mesh transforms. For a
        :class:`DomainMesh`, the center is stored in the domain-level
        ``global_data``. A later origin-fixed :class:`RotateMesh` or
        :class:`ScaleMesh` with ``transform_global_data={<key>: True}``
        transforms the stored center too; translations and non-origin pivots
        do not update it. The default preserves the historical
        behavior without adding metadata.
    """

    def __init__(
        self,
        use_area_weighting: bool = True,
        store_center_as: str | None = None,
    ) -> None:
        super().__init__()
        self.use_area_weighting = use_area_weighting
        self.store_center_as = (
            None if store_center_as is None else as_nested_key(store_center_as)
        )

    def _compute_com(self, mesh: Mesh) -> Float[torch.Tensor, " spatial_dims"]:
        """Compute center of mass for a single mesh."""
        if self.use_area_weighting and mesh.n_cells > 0:
            areas = mesh.cell_areas  # (n_cells,)
            centroids = mesh.cell_centroids  # (n_cells, n_spatial_dims)
            total_area = areas.sum()
            com = (centroids * areas.unsqueeze(-1)).sum(dim=0) / total_area
        else:
            com = mesh.points.mean(dim=0)
        # On a sharded mesh the reduction yields a ShardTensor. Materialize
        # it: the offset broadcasts against plain and sharded tensors alike,
        # whereas a ShardTensor offset would promote every plain sub-mesh it
        # touches (e.g. a replicated SDF reference surface) into ShardTensors.
        if hasattr(com, "full_tensor"):
            com = com.full_tensor()
        return com

    def _center(self, mesh: Mesh, com: torch.Tensor) -> Mesh:
        centered = mesh.translate(-com)
        if self.store_center_as is not None:
            global_data = centered.global_data.copy()
            global_data[self.store_center_as] = com
            centered.global_data = global_data
        return centered

    def __call__(self, mesh: Mesh) -> Mesh:
        return self._center(mesh, self._compute_com(mesh))

    @property
    def _stat_key(self) -> str:
        return AREA_WEIGHTED_CENTER if self.use_area_weighting else POINT_MEAN

    def required_shard_stats(self) -> frozenset[str]:
        """The whole-sample center statistic."""
        return frozenset({self._stat_key})

    def apply_local_shard(self, data: Mesh, shard: LocalMeshShard) -> Mesh:
        """Center a rank's share by the (already reduced) whole-sample center."""
        if not isinstance(data, Mesh):
            raise NotImplementedError(
                f"CenterMesh needs a Mesh under the local layout, got {type(data).__name__}"
            )
        if self.use_area_weighting:
            # As _compute_com does: cache areas/centroids before translating.
            data.cell_areas, data.cell_centroids  # noqa: B018
        return self._center(data, shard.stats[self._stat_key].to(data.points.dtype))

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Translate a :class:`DomainMesh` so its interior center of mass is at the origin.

        The center of mass is computed from the interior mesh and the same
        translation is applied to all boundaries to keep them consistent.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        DomainMesh
            Centered domain mesh.
        """
        com = self._compute_com(domain.interior)
        centered = domain.translate(-com)
        if self.store_center_as is not None:
            global_data = centered.global_data.copy()
            global_data[self.store_center_as] = com
            centered.global_data = global_data
        return centered

    def extra_repr(self) -> str:
        parts = [f"use_area_weighting={self.use_area_weighting}"]
        if self.store_center_as is not None:
            parts.append(f"store_center_as={self.store_center_as!r}")
        return ", ".join(parts)


def _compact_points(mesh: Mesh) -> Mesh:
    """Remove unreferenced points and remap cell indices."""
    if mesh.n_cells == 0:
        return mesh
    referenced = torch.unique(mesh.cells)
    if referenced.numel() == mesh.n_points:
        return mesh
    new_points = mesh.points[referenced]
    remap = torch.empty(mesh.n_points, dtype=torch.long, device=mesh.cells.device)
    remap[referenced] = torch.arange(referenced.numel(), device=mesh.cells.device)
    new_cells = remap[mesh.cells]
    new_point_data = (
        mesh.point_data[referenced] if mesh.point_data.keys() else mesh.point_data
    )
    return Mesh(
        points=new_points,
        cells=new_cells,
        point_data=new_point_data,
        cell_data=mesh.cell_data,
        global_data=mesh.global_data,
    )


@register()
class SubsampleMesh(MeshTransform):
    r"""Subsample a mesh to a fixed number of cells and/or points.

    Sampling multiplies explicit effective measures by the stage's inverse
    inclusion probability. Cell measures default to geometric measures;
    point measures remain absent unless supplied explicitly. Point sampling
    does not correct cell measures for cells removed indirectly.
    """

    def __init__(
        self,
        n_cells: int | None = None,
        n_points: int | None = None,
        compact: bool = True,
    ) -> None:
        super().__init__()
        if n_cells is None and n_points is None:
            raise ValueError("At least one of n_cells or n_points must be specified.")
        self.n_cells = n_cells
        self.n_points = n_points
        self.compact = compact
        self._generator: torch.Generator | None = None

    def _random_indices(
        self, total: int, k: int, device: torch.device
    ) -> Int[torch.Tensor, " k"]:
        if total <= k:
            return torch.arange(total, device=device)
        if total > 2**24:
            return weighted_multinomial(
                total,
                k,
                strategy="poisson_gap",
                device=device,
                generator=self._generator,
            )
        return weighted_multinomial(
            total,
            k,
            strategy="exact",
            device=device,
            generator=self._generator,
        )

    def __call__(self, mesh: Mesh) -> Mesh:
        if self.n_cells is not None and mesh.n_cells > self.n_cells:
            n_before = mesh.n_cells
            indices = self._random_indices(n_before, self.n_cells, mesh.cells.device)
            mesh = mesh.slice_cells(indices)
            if self.compact:
                mesh = _compact_points(mesh)
            ### Compose this stage's inverse inclusion probability into the
            ### mesh's effective measures.
            ### `_random_indices` is exact below the large-population threshold
            ### and uses the near-uniform Poisson-gap approximation above it.
            scale_measures(mesh, n_before / self.n_cells)

        if self.n_points is not None and mesh.n_points > self.n_points:
            indices = self._random_indices(
                mesh.n_points, self.n_points, mesh.points.device
            )
            n_before = mesh.n_points
            mesh = mesh.slice_points(indices)
            if EFFECTIVE_MEASURE_KEY in mesh.point_data:
                scale_measures(mesh, n_before / self.n_points, association="points")

        return mesh

    def apply_local_shard(self, data: Mesh, shard: LocalMeshShard) -> Mesh:
        """No-op if it would not subsample the whole sample; else unsupported."""
        info = shard.info
        if (self.n_cells is None or self.n_cells >= info.n_cells) and (
            self.n_points is None or self.n_points >= info.n_points
        ):
            return data
        raise NotImplementedError(
            "SubsampleMesh would subsample the whole sample, unsupported in the "
            'local layout; subsample in the reader or use mesh_layout "global"'
        )

    def extra_repr(self) -> str:
        parts = []
        if self.n_cells is not None:
            parts.append(f"n_cells={self.n_cells}")
        if self.n_points is not None:
            parts.append(f"n_points={self.n_points}")
        return ", ".join(parts)


def _parse_key_mapping(mapping: dict[str, str] | None) -> dict[NestedKey, NestedKey]:
    """Normalize a YAML ``{old: new}`` rename map into TensorDict keys."""
    return {as_nested_key(k): as_nested_key(v) for k, v in (mapping or {}).items()}


@register()
class DropMeshFields(MeshTransform):
    r"""Remove fields from a Mesh's point_data, cell_data, or global_data.

    Useful for dropping fields that would interfere with downstream
    transforms (e.g. removing a scalar ``TimeValue`` from ``global_data``
    before a rotation that expects all global fields to be 3-vectors).

    Field names may address nested leaves with ``"."`` (``"solution.p"``);
    see :mod:`physicsnemo.datapipes.keys`.

    On a :class:`~physicsnemo.mesh.DomainMesh`, ``global_data`` fields are
    dropped from the domain-level ``global_data`` as well as from every
    sub-mesh's ``global_data``.
    """

    preserves_geometry = True
    local_shard_safe = True

    def __init__(
        self,
        point_data: list[str] | None = None,
        cell_data: list[str] | None = None,
        global_data: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._point_data_keys = as_nested_keys(point_data)
        self._cell_data_keys = as_nested_keys(cell_data)
        self._global_data_keys = as_nested_keys(global_data)

    def __call__(self, mesh: Mesh) -> Mesh:
        ### ``exclude_keys`` tolerates missing keys and drops groups emptied
        ### by removing their last leaf.
        return mesh.with_data(
            point_data=exclude_keys(mesh.point_data, self._point_data_keys),
            cell_data=exclude_keys(mesh.cell_data, self._cell_data_keys),
            global_data=exclude_keys(mesh.global_data, self._global_data_keys),
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Drop the fields from a :class:`DomainMesh`.

        Drops the ``global_data`` fields from the domain-level
        ``global_data`` in addition to the base-class broadcast, which
        only reaches sub-mesh ``global_data``.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        DomainMesh
            Domain mesh with the fields dropped from the domain-level and
            every sub-mesh ``global_data``.
        """
        domain = super().apply_to_domain(domain)
        return DomainMesh(
            interior=domain.interior,
            boundaries=domain.boundaries,
            global_data=exclude_keys(domain.global_data, self._global_data_keys),
        )

    def extra_repr(self) -> str:
        parts = []
        if self._point_data_keys:
            parts.append(f"point_data={self._point_data_keys}")
        if self._cell_data_keys:
            parts.append(f"cell_data={self._cell_data_keys}")
        if self._global_data_keys:
            parts.append(f"global_data={self._global_data_keys}")
        return ", ".join(parts)


@register()
class RenameMeshFields(MeshTransform):
    r"""Rename fields in a Mesh's point_data, cell_data, or global_data.

    Useful for harmonizing field names across datasets that store
    the same physical quantity under different keys (e.g.
    ``pMeanTrim`` vs ``pressure_average``).

    Both sides of a mapping may address nested leaves with ``"."``, so
    ``{"solution.pMeanTrim": "pressure"}`` hoists a nested field to the top
    level and ``{"p": "solution.p"}`` does the reverse. Missing source keys
    are silently skipped.

    On a :class:`~physicsnemo.mesh.DomainMesh`, ``global_data`` fields are
    renamed in the domain-level ``global_data`` as well as in every
    sub-mesh's ``global_data``.
    """

    preserves_geometry = True
    local_shard_safe = True

    def __init__(
        self,
        point_data: dict[str, str] | None = None,
        cell_data: dict[str, str] | None = None,
        global_data: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._point_data_map = _parse_key_mapping(point_data)
        self._cell_data_map = _parse_key_mapping(cell_data)
        self._global_data_map = _parse_key_mapping(global_data)

    def __call__(self, mesh: Mesh) -> Mesh:
        new_pd = (
            rename_keys(mesh.point_data, self._point_data_map, strict=False)
            if self._point_data_map
            else mesh.point_data
        )
        new_cd = (
            rename_keys(mesh.cell_data, self._cell_data_map, strict=False)
            if self._cell_data_map
            else mesh.cell_data
        )
        new_gd = (
            rename_keys(mesh.global_data, self._global_data_map, strict=False)
            if self._global_data_map
            else mesh.global_data
        )
        return mesh.with_data(
            point_data=new_pd,
            cell_data=new_cd,
            global_data=new_gd,
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Rename the fields in a :class:`DomainMesh`.

        Renames the ``global_data`` fields in the domain-level
        ``global_data`` in addition to the base-class broadcast, which
        only reaches sub-mesh ``global_data``.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        DomainMesh
            Domain mesh with the fields renamed in the domain-level and
            every sub-mesh ``global_data``.
        """
        domain = super().apply_to_domain(domain)
        if not self._global_data_map:
            return domain
        return DomainMesh(
            interior=domain.interior,
            boundaries=domain.boundaries,
            global_data=rename_keys(
                domain.global_data, self._global_data_map, strict=False
            ),
        )

    def extra_repr(self) -> str:
        parts = []
        if self._point_data_map:
            parts.append(f"point_data={self._point_data_map}")
        if self._cell_data_map:
            parts.append(f"cell_data={self._cell_data_map}")
        if self._global_data_map:
            parts.append(f"global_data={self._global_data_map}")
        return ", ".join(parts)


def _as_plain_containers(value):  # noqa: ANN001, ANN202
    """Recursively copy Mapping / Sequence containers (e.g. OmegaConf) into dict / list."""
    if isinstance(value, Mapping):
        return {k: _as_plain_containers(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_as_plain_containers(v) for v in value]
    return value


@register()
class SetGlobalField(MeshTransform):
    r"""Inject constant tensor fields into a Mesh's global_data.

    Fields are set on every call, overwriting any existing field with
    the same key.  Tensors are moved to the mesh's device automatically.

    Typical use: inject a per-dataset inlet velocity vector so that
    downstream rotation transforms (with ``transform_global_data=True``)
    rotate it consistently with the mesh geometry.

    On a :class:`~physicsnemo.mesh.DomainMesh`, the fields are written to
    the domain-level ``global_data`` as well as to every sub-mesh's
    ``global_data``.
    """

    preserves_geometry = True
    local_shard_safe = True

    def __init__(
        self,
        fields: Mapping[str, torch.Tensor | Sequence[float] | Mapping],
    ) -> None:
        super().__init__()
        ### Coerce + bundle into a single TensorDict so the per-sample
        ### path in __call__ can collapse to a batched ``td.to(...)`` plus
        ### ``new_gd.update(...)`` (no Python-level per-key loop). The
        ### constructor turns nested dicts into sub-TensorDicts and lists
        ### into tensors; ``unflatten_keys`` then nests ``"a.b"`` names.
        ### dtype is aligned to the mesh in ``__call__``. Hydra hands us
        ### OmegaConf containers, which the constructor rejects, so copy
        ### into plain dicts / lists first.
        self._fields: TensorDict = TensorDict(
            _as_plain_containers(fields), batch_size=[]
        ).unflatten_keys(KEY_SEPARATOR)

    def __call__(self, mesh: Mesh) -> Mesh:
        new_gd = mesh.global_data.clone()
        new_gd.update(
            self._fields.to(device=mesh.points.device, dtype=mesh.points.dtype)
        )
        return mesh.with_data(global_data=new_gd)

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Inject the fields into a :class:`DomainMesh`.

        Writes the fields to the domain-level ``global_data`` in addition
        to the base-class broadcast, which only reaches sub-mesh
        ``global_data``.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        DomainMesh
            Domain mesh with the fields set in the domain-level and every
            sub-mesh ``global_data``.
        """
        domain = super().apply_to_domain(domain)
        reference = domain.interior.points
        new_gd = domain.global_data.clone()
        new_gd.update(self._fields.to(device=reference.device, dtype=reference.dtype))
        return DomainMesh(
            interior=domain.interior,
            boundaries=domain.boundaries,
            global_data=new_gd,
        )

    def extra_repr(self) -> str:
        shapes = {
            key_to_str(k): tuple(v.shape)
            for k, v in self._fields.items(include_nested=True, leaves_only=True)
        }
        return f"fields={shapes}"


@register()
class NormalizeMeshFields(MeshTransform):
    r"""Standardize mesh data fields with direction-preserving vector support.

    For **scalar** fields: ``(x - mean) / std``.

    For **vector** fields: ``(x - mean_vec) / std_shared`` where
    ``mean_vec`` is a per-component mean and ``std_shared`` is a single
    scalar applied uniformly to all components.  This preserves relative
    component magnitudes (and therefore vector direction) while bringing
    the overall field scale to O(1).

    Statistics may come from two sources (checked in order):

    1. **stats_file** — path to a ``.pt`` file mapping field names to
       dicts with keys ``type``, ``mean``, ``std``.
    2. **fields** — inline dict supplied directly in YAML.

    Example YAML (inline)::

        - _target_: ${dp:NormalizeMeshFields}
          association: point_data
          fields:
            pressure: {type: scalar, mean: -0.15, std: 0.45}
            wss: {type: vector, mean: [0.003, 0.0, 0.0], std: 0.005}

    Example YAML (from .pt file)::

        - _target_: ${dp:NormalizeMeshFields}
          association: point_data
          stats_file: /path/to/norm_stats.pt

    Field names may address nested leaves with ``"."``
    (``"solution.pressure"``); the same spelling is used in ``stats_file``
    and in the ``target_config`` passed to :meth:`inverse_tensor`.

    On a :class:`~physicsnemo.mesh.DomainMesh` with
    ``association="global_data"``, the fields are normalized in the
    domain-level ``global_data`` as well as in every sub-mesh's
    ``global_data``.
    """

    preserves_geometry = True
    local_shard_safe = True

    def __init__(
        self,
        association: MeshFieldAssociation = "point_data",
        fields: dict[str, dict] | None = None,
        stats_file: str | None = None,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if association not in MESH_FIELD_ASSOCIATIONS:
            raise ValueError(
                f"association must be one of {MESH_FIELD_ASSOCIATIONS!r}, "
                f"got {association!r}"
            )
        self._association = association
        self._eps = eps

        if stats_file is not None:
            raw_stats: dict = torch.load(stats_file, weights_only=True)
            # Match the inline branch: stats are float32 regardless of the
            # dtype they were computed/saved in, so normalization never
            # promotes field dtypes.
            for s in raw_stats.values():
                s["mean"] = torch.as_tensor(s["mean"], dtype=torch.float32)
                s["std"] = torch.as_tensor(s["std"], dtype=torch.float32)
        elif fields is not None:
            raw_stats = {
                name: {
                    "type": cfg["type"],
                    "mean": torch.as_tensor(cfg["mean"], dtype=torch.float32),
                    "std": torch.as_tensor(cfg["std"], dtype=torch.float32),
                }
                for name, cfg in fields.items()
            }
        else:
            raise ValueError("Provide one of 'stats_file' or 'fields'")
        ### Stats are keyed by normalized TensorDict key so a nested field
        ### spelled ``"solution.p"`` in YAML / on disk matches the leaf
        ### ``("solution", "p")`` that ``named_apply(nested_keys=True)``
        ### and ``new_td[key]`` see.
        self._stats: dict[
            NestedKey, dict[str, Float[torch.Tensor, " *shape"] | str]
        ] = {as_nested_key(name): stats for name, stats in raw_stats.items()}

    def to(self, device: torch.device | str) -> "NormalizeMeshFields":
        """Move internal tensors and the nested field statistics to *device*.

        Extends :meth:`MeshTransform.to` by also moving the per-field
        ``mean`` and ``std`` tensors in ``self._stats`` so the per-sample
        ``.to()`` in :meth:`__call__` is a no-op.

        Parameters
        ----------
        device : torch.device or str
            Target device.

        Returns
        -------
        NormalizeMeshFields
            ``self``, for chaining.
        """
        # Base .to() moves only bare tensor attrs; move the nested stats too
        # so the per-sample .to() in __call__ is a no-op (no H2D copy/sync).
        super().to(device)
        for s in self._stats.values():
            s["mean"] = s["mean"].to(self._device)
            s["std"] = s["std"].to(self._device)
        return self

    def _normalize_td(self, td: TensorDict) -> TensorDict:
        ### Clone and z-score ``td`` in place; fields absent from `_stats`
        ### (or absent from ``td``) are left untouched. ``key in td``
        ### handles nested keys.
        new_td = td.clone()
        for field_name, stats in self._stats.items():
            if field_name not in new_td:
                continue
            val = new_td[field_name].float()
            new_td[field_name] = (val - stats["mean"]) / (stats["std"] + self._eps)
        return new_td

    def __call__(self, mesh: Mesh) -> Mesh:
        new_td = self._normalize_td(getattr(mesh, self._association))
        return mesh.with_data(
            point_data=new_td if self._association == "point_data" else None,
            cell_data=new_td if self._association == "cell_data" else None,
            global_data=new_td if self._association == "global_data" else None,
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Normalize the fields of a :class:`DomainMesh`.

        With ``association="global_data"``, also normalizes the
        domain-level ``global_data``, which the base-class broadcast
        leaves unchanged.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        DomainMesh
            Domain mesh with the fields normalized in every sub-mesh and,
            for ``global_data``, in the domain-level ``global_data``.
        """
        domain = super().apply_to_domain(domain)
        if self._association != "global_data":
            return domain
        ### ``replace`` keeps a DomainMesh subclass and its own fields, as the
        ### base-class broadcast does.
        return replace(domain, global_data=self._normalize_td(domain.global_data))

    def inverse_tensor(
        self,
        tensor: Float[torch.Tensor, "*batch channels"],
        target_config: dict[str, str],
        n_spatial_dims: int = 3,
    ) -> Float[torch.Tensor, "*batch channels"]:
        """Un-normalize a concatenated output tensor back to physical units.

        Fields present in ``target_config`` but absent from the stored
        normalization stats are passed through unchanged (their channels
        are skipped).  This allows partial normalization (e.g. only WSS)
        without requiring every field to have stats.

        Parameters
        ----------
        tensor : Tensor
            Shape ``(*, C)`` where channels are ordered according to
            *target_config*.
        target_config : dict[str, str]
            Ordered mapping of ``{field_name: field_type}`` matching the
            channel layout, e.g. ``{"pressure": "scalar", "wss": "vector"}``.
        n_spatial_dims : int, optional
            Dimensionality of vector fields. Default is 3.

        Returns
        -------
        Tensor
            Same shape, with each normalized field's channels un-normalized.
        """
        out = tensor.clone()
        idx = 0
        for name, ftype in target_config.items():
            dim = 1 if ftype == "scalar" else n_spatial_dims
            stats = self._stats.get(as_nested_key(name))
            if stats is not None:
                out[..., idx : idx + dim] = (
                    out[..., idx : idx + dim] * (stats["std"] + self._eps)
                    + stats["mean"]
                )
            idx += dim
        return out

    def inverse_td(self, td: TensorDict) -> TensorDict:
        r"""Un-normalize a per-field :class:`~tensordict.TensorDict` back to physical units.

        Companion to :meth:`inverse_tensor` for the per-field
        TensorDict-keyed I/O flow used by recipes that consume named
        prediction fields directly (rather than a concatenated
        ``(*, C)`` tensor). Each leaf is independently un-normalized
        using the stored stats; leaves whose names are absent from the
        stats dict are passed through unchanged.

        Parameters
        ----------
        td : TensorDict
            Per-field TensorDict whose leaves are normalized predictions
            keyed by field name. Each leaf can be any shape -- mean and
            std are broadcast against it -- as long as the trailing
            dim(s) match the stats' shape.

        Returns
        -------
        TensorDict
            New TensorDict (same keys, batch_size, and device as *td*)
            whose leaves are in physical units.
        """

        ### ``named_apply(nested_keys=True)`` walks every leaf, passing the
        ### full key (a string at the top level, a tuple when nested) so a
        ### nested leaf is matched against the same key the forward pass
        ### used, and collects the returns into a fresh TD; leaves absent
        ### from ``self._stats`` pass through unchanged.
        def _inverse_field(name: NestedKey, val: torch.Tensor) -> torch.Tensor:
            stats = self._stats.get(name)
            if stats is None:
                return val
            return val * (stats["std"] + self._eps) + stats["mean"]

        ### ``named_apply`` is typed ``TensorDict | None`` for its
        ### in-place mode; the out-of-place path always returns a TD.
        return td.named_apply(_inverse_field, nested_keys=True)  # ty: ignore[invalid-return-type]

    @property
    def stats(self) -> dict[str, dict]:
        """Normalization statistics keyed by ``"."``-joined field name (for serialization).

        Returns a fresh dict; to replace the live statistics (e.g. with the
        ones persisted next to a checkpoint) assign to this property.
        """
        return {key_to_str(k): v for k, v in self._stats.items()}

    @stats.setter
    def stats(self, value: Mapping[str, dict]) -> None:
        """Replace the live statistics; names are re-keyed via :func:`as_nested_key`.

        Applies the same float32 coercion as ``__init__`` and moves the
        tensors to the device a previous :meth:`to` selected.
        """
        self._stats = {
            as_nested_key(name): {
                **s,
                "mean": torch.as_tensor(s["mean"], dtype=torch.float32),
                "std": torch.as_tensor(s["std"], dtype=torch.float32),
            }
            for name, s in value.items()
        }
        if self._device is not None:
            self.to(self._device)

    def extra_repr(self) -> str:
        parts = []
        for name, s in self._stats.items():
            parts.append(
                f"{key_to_str(name)}({s['type']}): mean={s['mean']}, std={s['std']}"
            )
        return f"association={self._association!r}, " + ", ".join(parts)


@register()
class ComputeSurfaceNormals(MeshTransform):
    r"""Compute surface normal vectors and store them in point_data or cell_data.

    Uses the :class:`~physicsnemo.mesh.Mesh` built-in normal computation
    (cross product for triangles in 3D, angle-area weighted averaging for
    vertex normals).

    Place this transform **before** :class:`SubsampleMesh` so that the
    normals are subsampled along with the other fields.

    Parameters
    ----------
    store_as : {"cell_data", "point_data"}
        Where to store the computed normals.  ``"cell_data"`` stores one
        normal per cell (the face normal).  ``"point_data"`` stores one
        normal per vertex (angle-area weighted average of adjacent face
        normals).  Both modes require the mesh to have cells.
    field_name : str
        Key under which to store the normals.  Default ``"normals"``.
    """

    preserves_geometry = True

    def __init__(
        self,
        store_as: Literal["cell_data", "point_data"] = "cell_data",
        field_name: str = "normals",
    ) -> None:
        super().__init__()
        if store_as not in ("cell_data", "point_data"):
            raise ValueError(
                f"store_as must be 'cell_data' or 'point_data', got {store_as!r}"
            )
        self.store_as = store_as
        self.field_name = as_nested_key(field_name)

    def __call__(self, mesh: Mesh) -> Mesh:
        if self.store_as == "cell_data":
            normals = mesh.cell_normals
            new_cd = mesh.cell_data.clone()
            new_cd[self.field_name] = normals
            return mesh.with_data(cell_data=new_cd)
        else:
            normals = mesh.point_normals
            new_pd = mesh.point_data.clone()
            new_pd[self.field_name] = normals
            return mesh.with_data(point_data=new_pd)

    def apply_local_shard(self, data: Mesh, shard: LocalMeshShard) -> Mesh:
        """Cell normals are per cell; point normals need the neighbouring ranks."""
        if self.store_as == "point_data":
            raise NotImplementedError(
                "point_data normals need cells across the rank seam; use cell_data "
                'or mesh_layout "global"'
            )
        if isinstance(data, DomainMesh):
            return self.apply_to_domain(data)
        return self(data)

    def extra_repr(self) -> str:
        return f"store_as={self.store_as!r}, field_name={self.field_name!r}"


@register()
class FlipBoundaryOrientation(MeshTransform):
    r"""Reverse the orientation of meshes: their cell winding and stored normals.

    A cell's normal follows its vertex order, and datasets differ in which way
    they wind their boundaries. This transform swaps the last two vertices of
    every cell, which reverses each cell normal and keeps each cell and its
    measure. It also negates the ``cell_data`` fields named in
    ``normal_fields``, so that stored normals follow the new winding.

    On a :class:`Mesh` it reverses that mesh. On a
    :class:`~physicsnemo.mesh.DomainMesh` it reverses only the boundaries
    named in ``boundaries`` and keeps the interior.

    Parameters
    ----------
    boundaries : sequence of str, default ()
        Names of the :class:`~physicsnemo.mesh.DomainMesh` boundaries to
        reverse. Used only on a ``DomainMesh``. Every name must exist.
    normal_fields : sequence of str, default ()
        ``cell_data`` fields holding stored normals. A mesh that lacks a
        field skips it.

    Raises
    ------
    ValueError
        If the cells have fewer than 2 vertices.
    KeyError
        If a name in ``boundaries`` is not a boundary of the ``DomainMesh``.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.mesh import DomainMesh, Mesh
    >>> wall = Mesh(
    ...     points=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
    ...     cells=torch.tensor([[0, 1, 2]]),
    ... )
    >>> FlipBoundaryOrientation()(wall).cell_normals
    tensor([[ 0.,  0., -1.]])
    >>> domain = DomainMesh(
    ...     interior=Mesh(points=torch.zeros(1, 3)),
    ...     boundaries={"wall": wall, "inlet": wall},
    ... )
    >>> out = FlipBoundaryOrientation(boundaries=["wall"]).apply_to_domain(domain)
    >>> out.boundaries["wall"].cell_normals, out.boundaries["inlet"].cell_normals
    (tensor([[ 0.,  0., -1.]]), tensor([[0., 0., 1.]]))
    """

    preserves_geometry = True
    local_shard_safe = True

    def __init__(
        self, boundaries: Sequence[str] = (), normal_fields: Sequence[str] = ()
    ) -> None:
        super().__init__()
        self.boundaries = [str(name) for name in boundaries]
        self.normal_fields = as_nested_keys(list(normal_fields))

    def __call__(self, mesh: Mesh) -> Mesh:
        if mesh.cells.shape[-1] < 2:
            raise ValueError(
                "FlipBoundaryOrientation needs cells of at least 2 vertices"
            )
        ### Each cell keeps its vertices, so with_cells keeps its measure and drops
        ### the normals cached for the old winding.
        flipped = mesh.with_cells(
            torch.cat((mesh.cells[:, :-2], mesh.cells[:, -2:].flip(1)), dim=1)
        )
        cell_data = flipped.cell_data.copy()  # only the negated fields get new tensors
        for key in self.normal_fields:
            if key in cell_data.keys(include_nested=True):
                cell_data[key] = -cell_data[key]
        return flipped.with_data(cell_data=cell_data)

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Reverse the named boundaries of a :class:`DomainMesh`.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh.

        Returns
        -------
        DomainMesh
            The domain with the named boundaries reversed.
        """
        missing = [b for b in self.boundaries if b not in domain.boundary_names]
        if missing:
            raise KeyError(
                f"FlipBoundaryOrientation: boundaries {missing} not found; "
                f"available: {domain.boundary_names}"
            )
        return DomainMesh(
            interior=domain.interior,
            boundaries={
                name: self(b) if name in self.boundaries else b
                for name, b in domain.boundaries.items()
            },
            global_data=domain.global_data,
        )

    def extra_repr(self) -> str:
        return f"boundaries={self.boundaries}, normal_fields={self.normal_fields}"


@register()
class BoundaryCellsToPoints(MeshTransform):
    r"""Add a point-cloud boundary at drawn cells of another boundary.

    Draws ``n_cells`` cells of the :class:`~physicsnemo.mesh.DomainMesh`
    boundary ``source`` without replacement, as :class:`SubsampleMesh` does:
    uniformly up to :math:`2^{24}` cells, and above that with its ordered,
    near-uniform ``poisson_gap`` draw. It adds a point-cloud boundary ``name``
    with one point per drawn cell. The ``cell_data`` fields named in
    ``fields`` become its ``point_data`` fields and are removed from
    ``source``, so that no model reads them through it, as in
    :class:`MeshToDomainMesh`. ``source`` keeps all its cells.

    Each point sits at its cell's centroid moved ``offset`` along the cell's
    unit normal, on the side the normal points to. Each point records its
    cell's measure times N / n, for n cells drawn of N, under
    :data:`~physicsnemo.mesh.calculus.measure.EFFECTIVE_MEASURE_KEY`, so sums
    over the points estimate integrals over ``source``: without bias for a
    uniform draw, and only close to unbiased above :math:`2^{24}` cells.

    Parameters
    ----------
    source : str
        Name of the boundary whose cells are drawn.
    name : str
        Name of the new point-cloud boundary.
    fields : Mapping[str, str]
        ``{source cell_data field: new point_data field}``.
    n_cells : int or None, default None
        Cells drawn per sample; ``None`` takes every cell.
    offset : float, default 0.0
        Distance off the cell along its unit normal, in the coordinates'
        units; 0 puts the points at the centroids.

    Raises
    ------
    TypeError
        When called on a bare :class:`Mesh`: the transform needs a
        ``DomainMesh``.
    KeyError
        If ``source``, or a field of ``fields`` on it, is missing.
    ValueError
        If the domain already has a boundary ``name``.

    Examples
    --------
    >>> import torch
    >>> from physicsnemo.mesh import DomainMesh, Mesh
    >>> wall = Mesh(
    ...     points=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
    ...     cells=torch.tensor([[0, 1, 2]]),
    ...     cell_data={"p": torch.tensor([2.0])},
    ... )
    >>> domain = DomainMesh(interior=Mesh(points=torch.zeros(1, 3)), boundaries={"wall": wall})
    >>> out = BoundaryCellsToPoints(
    ...     source="wall", name="wall_points", fields={"p": "p_wall"}, offset=0.5
    ... ).apply_to_domain(domain)
    >>> out.boundaries["wall_points"].points
    tensor([[0.3333, 0.3333, 0.5000]])
    >>> out.boundaries["wall_points"].point_data["p_wall"], "p" in out.boundaries["wall"].cell_data
    (tensor([2.]), False)
    """

    def __init__(
        self,
        source: str,
        name: str,
        fields: Mapping[str, str],
        n_cells: int | None = None,
        offset: float = 0.0,
    ) -> None:
        super().__init__()
        self.source = str(source)
        self.name = str(name)
        self.fields = _parse_key_mapping(dict(fields))
        self.n_cells = n_cells
        self.offset = float(offset)
        self._generator: torch.Generator | None = None

    def __call__(self, mesh: Mesh) -> Mesh:
        raise TypeError("BoundaryCellsToPoints needs a DomainMesh, not a Mesh")

    def apply_local_shard(self, data: DomainMesh, shard: LocalMeshShard) -> DomainMesh:
        """Unsupported: the cells are drawn over the whole boundary."""
        raise NotImplementedError(
            'BoundaryCellsToPoints is unsupported in the local layout; use mesh_layout "global"'
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Add the point-cloud boundary ``name`` (see the class docstring).

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh.

        Returns
        -------
        DomainMesh
            The domain with ``source``'s fields moved onto the new boundary.
        """
        if self.source not in domain.boundary_names:
            raise KeyError(
                f"BoundaryCellsToPoints: boundary {self.source!r} not found; "
                f"available: {domain.boundary_names}"
            )
        if self.name in domain.boundary_names:
            raise ValueError(f"BoundaryCellsToPoints: {self.name!r} already exists")
        source = domain.boundaries[self.source]
        require_keys(source.cell_data, self.fields, what="Source field")
        drawn = source
        if self.n_cells is not None:
            sampler = SubsampleMesh(n_cells=self.n_cells, compact=False)
            sampler._generator = self._generator
            drawn = sampler(source)
        points = drawn.cell_centroids
        if self.offset:
            points = points + self.offset * drawn.cell_normals
        new = Mesh(
            points=points,
            point_data=rename_keys(
                drawn.cell_data.select(*self.fields), self.fields, strict=True
            ),
        )
        set_point_measures(new, cell_measures(drawn), dimension=drawn.n_manifold_dims)
        boundaries = dict(domain.boundaries.items())
        boundaries[self.source] = source.with_data(
            cell_data=exclude_keys(source.cell_data, self.fields)
        )
        boundaries[self.name] = new
        return DomainMesh(
            interior=domain.interior,
            boundaries=boundaries,
            global_data=domain.global_data,
        )

    def extra_repr(self) -> str:
        return (
            f"source={self.source!r}, name={self.name!r}, fields={self.fields}, "
            f"n_cells={self.n_cells}, offset={self.offset}"
        )


def _mesh_to_tensordict(mesh: Mesh) -> TensorDict:
    """Convert a single Mesh into a flat TensorDict (no cache, no tensorclass)."""
    out: dict = {
        "points": mesh.points,
        "cells": mesh.cells,
    }
    if mesh.point_data.keys():
        out["point_data"] = mesh.point_data.clone()
    if mesh.cell_data.keys():
        out["cell_data"] = mesh.cell_data.clone()
    if mesh.global_data.keys():
        out["global_data"] = mesh.global_data.clone()
    return TensorDict(out, batch_size=[])


@register()
class MeshToTensorDict(MeshTransform):
    r"""Convert a Mesh or DomainMesh into a plain TensorDict.

    This is a terminal transform -- place it last in the transform chain.
    After conversion the data is no longer a Mesh and cannot be passed to
    other MeshTransform instances.

    For a single :class:`Mesh` the output layout is::

        TensorDict({
            "points":     (N_p, D_s),
            "cells":      (N_c, D_m+1),
            "point_data": TensorDict({field: tensor, ...}),
            "cell_data":  TensorDict({field: tensor, ...}),
            "global_data": TensorDict({field: tensor, ...}),
        })

    For a :class:`DomainMesh` the output layout is::

        TensorDict({
            "interior":   TensorDict({points, cells, ...}),
            "boundaries": TensorDict({
                "wall":  TensorDict({points, cells, ...}),
                ...
            }),
            "global_data": TensorDict({field: tensor, ...}),
        })
    """

    local_shard_safe = True

    def __call__(self, mesh: Mesh) -> TensorDict:  # type: ignore[override]
        return _mesh_to_tensordict(mesh)

    def apply_to_domain(self, domain: DomainMesh) -> TensorDict:  # type: ignore[override]
        """Convert a :class:`DomainMesh` into a nested :class:`TensorDict`.

        The output contains an ``"interior"`` key with the interior mesh
        converted via :func:`_mesh_to_tensordict`, an optional
        ``"boundaries"`` sub-dict keyed by boundary name, and an optional
        ``"global_data"`` entry.

        Parameters
        ----------
        domain : DomainMesh
            Input domain mesh (interior + boundaries).

        Returns
        -------
        TensorDict
            Nested TensorDict representation of the domain.
        """
        out: dict = {
            "interior": _mesh_to_tensordict(domain.interior),
        }
        if domain.n_boundaries > 0:
            out["boundaries"] = TensorDict(
                {
                    name: _mesh_to_tensordict(domain.boundaries[name])
                    for name in domain.boundary_names
                },
                batch_size=[],
            )
        if domain.global_data.keys():
            out["global_data"] = domain.global_data.clone()
        return TensorDict(out, batch_size=[])


@register()
class ComputeCellCentroids(MeshTransform):
    r"""Compute cell centroids from points and cells in a TensorDict.

    Placed after :class:`MeshToTensorDict`, this adds a ``cell_centroids``
    key of shape :math:`(N_c, D_s)` computed as the mean of each cell's
    vertex positions.  Requires ``points`` and ``cells`` to be present.
    """

    def __call__(self, td: TensorDict) -> TensorDict:  # type: ignore[override]
        points = td["points"]
        cells = td["cells"]
        centroids = points[cells].mean(dim=1)
        td = td.clone()
        td["cell_centroids"] = centroids
        return td


@register()
class RestructureTensorDict(MeshTransform):
    r"""Reorganize a flat TensorDict into named groups.

    Placed after :class:`MeshToTensorDict`, this transform picks fields
    from the flat layout and assembles them into a structured dict
    (e.g. separate ``input`` and ``output`` groups for model training).

    Each group is defined as ``{dest_key: source_path}`` where both
    ``source_path`` and ``dest_key`` use dots for nesting (e.g.
    ``point_data.pressure``; see :mod:`physicsnemo.datapipes.keys`).

    Example YAML::

        - _target_: ${dp:RestructureTensorDict}
          groups:
            input:
              points: points
              inlet_velocity: global_data.inlet_velocity
            output:
              pressure: point_data.pressure
              wss: point_data.wss
    """

    def __init__(self, groups: dict[str, dict[str, str]]) -> None:
        super().__init__()
        self._groups = groups

    def apply_local_shard(self, data: TensorDict, shard: LocalMeshShard) -> TensorDict:
        """Refuse to move any ``cells``: its per-rank point offset is keyed on that name."""
        keys = [as_nested_key(s) for g in self._groups.values() for s in g.values()]
        if any((k if isinstance(k, str) else k[-1]) == "cells" for k in keys):
            raise NotImplementedError(
                "RestructureTensorDict cannot move 'cells' under the local layout "
                '(rank-local vertex ids need the point offset); use mesh_layout "global"'
            )
        return self(data)

    def __call__(self, td: TensorDict) -> TensorDict:  # type: ignore[override]
        out = TensorDict({}, batch_size=[])
        for group_name, mapping in self._groups.items():
            for dest_key, source_path in mapping.items():
                out.set(
                    as_nested_key(f"{group_name}{KEY_SEPARATOR}{dest_key}"),
                    td[as_nested_key(source_path)],
                )
        return out

    def extra_repr(self) -> str:
        lines = []
        for group, mapping in self._groups.items():
            sources = ", ".join(f"{k}<-{v}" for k, v in mapping.items())
            lines.append(f"{group}: {{{sources}}}")
        return "; ".join(lines)


@register()
class MeshToDomainMesh(MeshTransform):
    r"""Convert a :class:`Mesh` into a :class:`DomainMesh` with a prediction-vs-input split.

    The output ``DomainMesh`` follows a semantic contract that separates
    *where the predictions live* from *what the inputs are*:

    - ``interior``: a :class:`Mesh` (typically a point cloud
      :class:`Mesh[0, n_spatial_dims]`) whose ``points`` are the prediction
      locations and whose ``point_data`` carries the prediction targets.
    - ``boundaries``: a single named entry mapping ``boundary_name`` to the
      input mesh, with target fields removed (so consumers cannot accidentally
      read targets through the boundary).
    - ``global_data``: passed through unchanged from the input mesh.

    This transform is intended for the common case where a single :class:`Mesh`
    serves as both the input geometry and (after centroid sampling or vertex
    sampling) the prediction locations -- e.g. surface CFD datasets where the
    model is asked to predict ``C_p`` and ``C_f`` on the same surface that
    forms its boundary condition.

    Wide inputs / narrow outputs:

    - Accepts any :class:`Mesh` (any manifold dimension; any cell / point /
      global data layout).
    - Always produces a :class:`DomainMesh` with exactly one boundary entry.
    - For :class:`DomainMesh` inputs, :meth:`apply_to_domain` is an identity
      passthrough so this transform may sit harmlessly at the end of any
      pipeline.

    Parameters
    ----------
    cell_data_targets : list[str] or None, default ``None``
        Names of cell-centered fields on the input mesh to use as prediction
        targets. They are moved out of the boundary's ``cell_data`` and into
        ``interior.point_data``. Use with ``interior_points='cell_centroids'``.
        If ``None`` (and ``point_data_targets`` is also ``None``), no user
        targets are placed on the interior. Centroid mode still records each
        source cell's effective measure under
        :data:`~physicsnemo.mesh.calculus.measure.EFFECTIVE_MEASURE_KEY`, so integrals over the query
        points remain possible after the cells are gone.
    point_data_targets : list[str] or None, default ``None``
        Names of vertex-centered fields on the input mesh to use as prediction
        targets. They are moved out of the boundary's ``point_data`` and into
        ``interior.point_data``. Use with ``interior_points='vertices'``.
    interior_points : str, default ``'cell_centroids'``
        Where the prediction interior is located. One of:

        - ``'cell_centroids'``: the interior is a point cloud
          :class:`Mesh[0, n_spatial_dims]` at ``mesh.cell_centroids``. Requires
          ``mesh.n_cells > 0``.
        - ``'vertices'``: the interior is a point cloud
          :class:`Mesh[0, n_spatial_dims]` at ``mesh.points``.
    boundary_name : str, default ``'vehicle'``
        Key used in the output ``DomainMesh``'s ``boundaries`` dict for the
        input mesh. The default ``'vehicle'`` matches the curated DrivAerML
        and HighLiftAeroML ``.pdmsh`` files, which standardize on
        ``vehicle`` as the body-boundary key in both their surface and
        volume layouts; downstream code can then resolve
        ``boundaries.vehicle`` uniformly across domains. Override with a
        more descriptive name when working outside that convention (e.g.
        ``'wing'``, ``'turbine_blade'``).

    Raises
    ------
    NotImplementedError
        Raised at call time when the requested combination of arguments is
        not implemented in this version. v1 implements two diagonals:
        ``(cell_data_targets, interior_points='cell_centroids')`` and
        ``(point_data_targets, interior_points='vertices')``. Cross-corners
        (cell-centered targets at vertex-located interior, or vice versa)
        require cell-to-point / point-to-cell interpolation and are deferred.
        Also raised if ``interior_points='cell_centroids'`` and the input mesh
        has no cells.

    Examples
    --------
    Convert a triangulated surface mesh into a DomainMesh with predictions at
    cell centroids and the original mesh as the ``vehicle`` boundary:

    >>> import torch
    >>> from physicsnemo.mesh import Mesh
    >>> mesh = Mesh(
    ...     points=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
    ...     cells=torch.tensor([[0, 1, 2]]),
    ...     cell_data={"C_p": torch.tensor([0.5]), "normals": torch.tensor([[0., 0., 1.]])},
    ... )
    >>> transform = MeshToDomainMesh(
    ...     cell_data_targets=["C_p"], interior_points="cell_centroids", boundary_name="vehicle",
    ... )
    >>> domain = transform(mesh)
    >>> domain.interior.n_points  # one centroid per input cell
    1
    >>> "C_p" in domain.interior.point_data.keys()
    True
    >>> "normals" in domain.boundaries["vehicle"].cell_data.keys()  # non-target stays on boundary
    True
    >>> "C_p" in domain.boundaries["vehicle"].cell_data.keys()  # target removed from boundary
    False
    """

    _IMPLEMENTED_INTERIOR_POINTS = ("cell_centroids", "vertices")
    local_shard_safe = True

    def __init__(
        self,
        cell_data_targets: list[str] | None = None,
        point_data_targets: list[str] | None = None,
        interior_points: Literal["cell_centroids", "vertices"] = "cell_centroids",
        boundary_name: str = "vehicle",
    ) -> None:
        super().__init__()
        ### Defensive runtime check: YAML / Hydra inputs bypass static
        ### typing, so we still validate against the implemented tuple.
        if interior_points not in self._IMPLEMENTED_INTERIOR_POINTS:
            raise ValueError(
                f"interior_points must be one of "
                f"{self._IMPLEMENTED_INTERIOR_POINTS!r}, got {interior_points!r}"
            )
        ### Targets may address nested leaves (``"solution.C_p"``);
        ### ``select`` / ``exclude`` below accept the parsed tuple keys.
        self._cell_data_targets: list[NestedKey] = as_nested_keys(cell_data_targets)
        self._point_data_targets: list[NestedKey] = as_nested_keys(point_data_targets)
        reserved = as_nested_key(EFFECTIVE_MEASURE_KEY)
        if reserved in self._cell_data_targets or reserved in self._point_data_targets:
            raise ValueError(
                f"{EFFECTIVE_MEASURE_KEY!r} is reserved for effective "
                "measure bookkeeping and cannot be configured as a user target."
            )
        self._interior_points = interior_points
        self._boundary_name = boundary_name

    def __call__(self, mesh: Mesh) -> DomainMesh:  # type: ignore[override]
        ### v1 supports two diagonal corners:
        ### (cell_data_targets, interior_points='cell_centroids')
        ### (point_data_targets, interior_points='vertices')
        ### Cross-corners require cell<->point interpolation and are deferred.
        if self._interior_points == "cell_centroids":
            if self._point_data_targets:
                raise NotImplementedError(
                    f"point_data_targets={self._point_data_targets!r} requires "
                    f"point-to-cell interpolation when interior_points='cell_centroids'; "
                    f"this combination is not implemented in v1. Use "
                    f"interior_points='vertices' for point-centered targets, or "
                    f"interpolate to cell_data upstream."
                )
            if mesh.n_cells == 0:
                raise NotImplementedError(
                    f"interior_points='cell_centroids' requires the input mesh to "
                    f"have at least one cell, but got n_cells={mesh.n_cells}. Use "
                    f"interior_points='vertices' for point-cloud inputs."
                )
            return self._call_cell_centroids(mesh)
        else:  # interior_points == 'vertices'
            if self._cell_data_targets:
                raise NotImplementedError(
                    f"cell_data_targets={self._cell_data_targets!r} requires "
                    f"cell-to-point interpolation when interior_points='vertices'; "
                    f"this combination is not implemented in v1. Use "
                    f"interior_points='cell_centroids' for cell-centered targets, "
                    f"or interpolate to point_data upstream."
                )
            return self._call_vertices(mesh)

    def _call_cell_centroids(self, mesh: Mesh) -> DomainMesh:
        ### Build the interior as a point cloud at cell centroids, with target
        ### cell_data fields moved into interior.point_data.  The original
        ### cells disappear at this boundary, so materialize their effective
        ### measure beside the centroid queries while cell geometry and any
        ### sampling corrections are still available.
        require_keys(mesh.cell_data, self._cell_data_targets, what="Target field")
        interior_point_data = (
            mesh.cell_data.select(*self._cell_data_targets)
            if self._cell_data_targets
            else TensorDict({}, batch_size=[mesh.n_cells])
        )
        interior = Mesh(
            points=mesh.cell_centroids,
            point_data=interior_point_data,
        )
        set_point_measures(
            interior, cell_measures(mesh), dimension=mesh.n_manifold_dims
        )
        ### Build the boundary by stripping target fields from cell_data.
        boundary_cell_data = (
            exclude_keys(mesh.cell_data, self._cell_data_targets)
            if self._cell_data_targets
            else mesh.cell_data
        )
        boundary = mesh.with_data(cell_data=boundary_cell_data)
        return DomainMesh(
            interior=interior,
            boundaries={self._boundary_name: boundary},
            global_data=mesh.global_data,
        )

    def _call_vertices(self, mesh: Mesh) -> DomainMesh:
        ### Build the interior as a point cloud at the input mesh's vertices,
        ### with target point_data fields moved into interior.point_data.
        require_keys(mesh.point_data, self._point_data_targets, what="Target field")
        interior_point_data = (
            mesh.point_data.select(*self._point_data_targets)
            if self._point_data_targets
            else TensorDict({}, batch_size=[mesh.n_points])
        )
        interior = Mesh(
            points=mesh.points,
            point_data=interior_point_data,
        )
        if EFFECTIVE_MEASURE_KEY in mesh.point_data:
            set_point_measures(
                interior,
                point_measures(mesh),
                dimension=int(point_measure_dimension(mesh)),
            )
        boundary_point_data = (
            exclude_keys(mesh.point_data, self._point_data_targets)
            if self._point_data_targets
            else mesh.point_data
        )
        boundary = mesh.with_data(point_data=boundary_point_data)
        return DomainMesh(
            interior=interior,
            boundaries={self._boundary_name: boundary},
            global_data=mesh.global_data,
        )

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:  # type: ignore[override]
        """Identity passthrough for :class:`DomainMesh` inputs.

        A ``DomainMesh`` already satisfies the prediction-vs-input contract,
        so this transform is a no-op when applied to one. This lets you place
        :class:`MeshToDomainMesh` at the end of any pipeline -- it converts
        single-Mesh outputs and leaves DomainMesh outputs alone.

        Parameters
        ----------
        domain : DomainMesh

        Returns
        -------
        DomainMesh
            The input, unchanged.
        """
        return domain

    def extra_repr(self) -> str:
        parts: list[str] = []
        if self._cell_data_targets:
            parts.append(f"cell_data_targets={self._cell_data_targets}")
        if self._point_data_targets:
            parts.append(f"point_data_targets={self._point_data_targets}")
        parts.append(f"interior_points={self._interior_points!r}")
        parts.append(f"boundary_name={self._boundary_name!r}")
        return ", ".join(parts)
