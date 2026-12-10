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

r"""The ``"local"`` domain-parallel layout of a mesh with cells.

Each rank reads its ``torch.chunk``-style share of the (windowed) cells plus
the vertices they reference, ordered as ``[owned | halo]`` and renumbered
locally, as a plain :class:`LocalMeshShard`. ``MeshDataset`` runs the local-safe
transforms on it without ShardTensor dispatch, then wraps the result into
``Shard(0)`` ShardTensors (:func:`wrap_local_sample`, communication-free).

Cells and per-cell outputs are ``Shard(0)`` over the global cell count. At wrap
time, ``points`` and ``point_data`` are sliced to each rank's owned prefix
``[:n_owned]`` so the sharded point axis has exact global length ``n_points``
with no seam duplicates (matching the ``"global"`` layout), and ``cells`` are
remapped through ``local_to_global`` into that owned-partitioned point axis.
Transforms needing whole-mesh statistics implement ``required_shard_stats`` /
``apply_local_shard``; point normals and random ``SubsampleMesh`` cannot run
locally (use ``"global"``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from tensordict import TensorDict
from torch.distributed.tensor.placement_types import Shard

from physicsnemo.domain_parallel import ShardTensor
from physicsnemo.mesh import DomainMesh, Mesh

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

# Whole-mesh statistics a local-layout reader can compute (as ``CenterMesh`` does).
POINT_MEAN = "point_mean"
AREA_WEIGHTED_CENTER = "area_weighted_center"
SHARD_STATS = frozenset({POINT_MEAN, AREA_WEIGHTED_CENTER})

# Per-rank float64 partial sums, combined by :func:`reduce_shard_stats`.
POINT_SUM = "point_sum"
POINT_COUNT = "point_count"
AREA_MOMENT = "area_moment"
AREA_TOTAL = "area_total"
_PARTIALS = (
    (POINT_MEAN, POINT_SUM, POINT_COUNT),
    (AREA_WEIGHTED_CENTER, AREA_MOMENT, AREA_TOTAL),
)

Axis = Literal["cells", "points"]


# ---------------------------------------------------------------------------
# Host payload
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalShardInfo:
    r"""Global context of one rank's local share of a mesh with cells.

    Parameters
    ----------
    device_mesh : DeviceMesh
        1-D device mesh the sample is sharded over.
    rank : int
        This rank's index on ``device_mesh``.
    cell_sizes : tuple[int, ...]
        Cells per rank (``torch.chunk``-style split of the global cell count).
    point_sizes : tuple[int, ...]
        Owned vertices per rank (disjoint partition summing to ``n_points``,
        no seam duplicates).
    local_n_points : int
        Number of vertices in this rank's local mesh during local transforms
        (``point_sizes[rank]`` owned vertices followed by halo vertices).
    n_points : int
        Point count of the unsharded sample (the window's referenced vertices
        under cell subsampling, else every point of the source); equals
        ``sum(point_sizes)``.
    interior_axis : {"cells", "points"} or None, default None
        Explicit sharding axis for a point-cloud ``DomainMesh.interior``
        produced by :class:`~physicsnemo.datapipes.transforms.mesh.MeshToDomainMesh`
        (``"cells"`` for ``cell_centroids``, ``"points"`` for ``vertices``).
    """

    device_mesh: DeviceMesh
    rank: int
    cell_sizes: tuple[int, ...]
    point_sizes: tuple[int, ...]
    local_n_points: int
    n_points: int
    interior_axis: Axis | None = None

    @property
    def n_cells(self) -> int:
        """Global (windowed) cell count."""
        return sum(self.cell_sizes)


@dataclass(frozen=True)
class LocalMeshShard:
    r"""Host payload of a ``"local"``-layout read: a plain rank-local mesh.

    Parameters
    ----------
    mesh : Mesh
        This rank's cells with the vertices they reference, ordered as
        ``[owned | halo]``; ``cells`` index ``points`` locally in
        ``[0, info.local_n_points)``. Cell-subsampling measure corrections
        are applied.
    info : LocalShardInfo
        Global sizes needed to wrap the transformed sample.
    stats : TensorDict
        Per-rank partial sums for the statistics requested by the
        transforms (:data:`POINT_SUM`, ...); after :func:`reduce_shard_stats`
        the whole-mesh statistics (:data:`SHARD_STATS`), identical on every
        rank.
    local_to_global : torch.Tensor
        1-D integer lookup table of length ``info.local_n_points`` mapping
        this rank's local vertex indices to global indices in the
        owned-partitioned sharded point axis.
    """

    mesh: Mesh
    info: LocalShardInfo
    stats: TensorDict
    local_to_global: torch.Tensor

    def to(self, device: torch.device, non_blocking: bool = False) -> LocalMeshShard:
        r"""Return a copy with the mesh, statistics and remap table on *device*."""
        return LocalMeshShard(
            mesh=self.mesh.to(device, non_blocking=non_blocking),
            info=self.info,
            stats=self.stats.to(device, non_blocking=non_blocking),
            local_to_global=self.local_to_global.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> LocalMeshShard:
        r"""Return a copy with the mesh, statistics and remap table in pinned host memory."""
        return LocalMeshShard(
            mesh=self.mesh.pin_memory(),
            info=self.info,
            stats=self.stats.pin_memory(),
            local_to_global=self.local_to_global.pin_memory(),
        )


def reduce_shard_stats(shard: LocalMeshShard) -> LocalMeshShard:
    r"""Combine the per-rank partial sums of *shard* into whole-sample statistics.

    One float64 ``all_reduce`` (SUM); no collective if there are no stats.

    Parameters
    ----------
    shard : LocalMeshShard
        Payload whose ``stats`` hold partial keys (:data:`POINT_SUM`, ...).

    Returns
    -------
    LocalMeshShard
        The same shard with ``stats`` holding :data:`POINT_MEAN` and/or
        :data:`AREA_WEIGHTED_CENTER` (float64).
    """
    keys = set(shard.stats.keys())
    if not keys:
        return shard
    present = [p for p in _PARTIALS if p[1] in keys]
    parts = [shard.stats[k].reshape(-1) for _, num, den in present for k in (num, den)]
    sizes = [p.numel() for p in parts]
    buffer = torch.cat([p.to(torch.float64) for p in parts])
    out_device = buffer.device
    device_mesh = shard.info.device_mesh
    if buffer.device.type != device_mesh.device_type:
        dev = torch.device(device_mesh.device_type)
        if dev.type == "cuda":
            dev = torch.device("cuda", torch.cuda.current_device())
        buffer = buffer.to(dev)
    torch.distributed.all_reduce(buffer, group=device_mesh.get_group())
    values = buffer.to(out_device).split(sizes)
    stats = {
        key: values[2 * i] / values[2 * i + 1] for i, (key, _, _) in enumerate(present)
    }
    return LocalMeshShard(
        mesh=shard.mesh,
        info=shard.info,
        stats=TensorDict(stats, batch_size=[]),
        local_to_global=shard.local_to_global,
    )


# ---------------------------------------------------------------------------
# Wrap: transformed local sample -> ShardTensor-backed sample
# ---------------------------------------------------------------------------


def _shard(t: torch.Tensor, sizes: tuple[int, ...], info: LocalShardInfo):
    trailing = tuple(t.shape[1:])
    return ShardTensor.from_local(
        t,
        info.device_mesh,
        (Shard(0),),
        sharding_shapes={0: [(n, *trailing) for n in sizes]},
    )


def _sizes(axis: Axis, info: LocalShardInfo) -> tuple[int, ...]:
    return info.cell_sizes if axis == "cells" else info.point_sizes


def _wrap_tree(
    td: TensorDict,
    axis: Axis,
    info: LocalShardInfo,
    *,
    slice_to: int | None = None,
) -> TensorDict:
    """Wrap every leaf on *axis*, optionally slicing dim 0 to *slice_to*."""
    sizes = _sizes(axis, info)
    out: dict[str, Any] = {}
    for key, value in td.items():
        if isinstance(value, TensorDict):
            out[key] = _wrap_tree(value, axis, info, slice_to=slice_to)
        else:
            leaf = value if slice_to is None else value[:slice_to]
            out[key] = _shard(leaf, sizes, info)
    return TensorDict(out, batch_size=[], device=td.device)


def _mesh_axes(
    n_points: int,
    n_cells: int,
    info: LocalShardInfo,
    what: str,
    point_cloud_axis: Axis | None = None,
) -> tuple[Axis, bool]:
    """``(points_axis, cells_sharded)`` of a (sub-)mesh of the transformed sample."""
    if n_cells > 0:
        cells, points = info.cell_sizes[info.rank], info.local_n_points
        if n_cells != cells or n_points != points:
            raise ValueError(
                f"local mesh layout: {what} has {n_cells} cells and {n_points} "
                f"points, but this rank's share has {cells} cells and {points} "
                "points; a transform changed the shard's cells, which the local "
                'layout cannot follow. Use domain_parallel={"mesh_layout": '
                '"global"} for this transform chain.'
            )
        return "points", True
    # Point cloud (e.g. DomainMesh.interior from MeshToDomainMesh): axis must
    # be tagged explicitly rather than guessed from dim-0 length.
    if point_cloud_axis is None:
        raise ValueError(
            f"local mesh layout: cannot determine sharding axis for point-cloud "
            f'{what}; use domain_parallel={{"mesh_layout": "global"}} for this '
            "transform chain."
        )
    expected = (
        info.cell_sizes[info.rank]
        if point_cloud_axis == "cells"
        else info.local_n_points
    )
    if n_points != expected:
        raise ValueError(
            f"local mesh layout: {what} has {n_points} points, expected "
            f"{expected} for axis {point_cloud_axis!r}; use "
            'domain_parallel={"mesh_layout": "global"} for this transform chain.'
        )
    return point_cloud_axis, False


def _wrap_parts(
    points,
    cells,
    point_data,
    cell_data,
    info: LocalShardInfo,
    local_to_global: torch.Tensor,
    what: str,
    point_cloud_axis: Axis | None = None,
):
    """Wrap the points / cells / point_data / cell_data of a (sub-)mesh."""
    n_cells = 0 if cells is None else cells.shape[0]
    points_axis, cells_sharded = _mesh_axes(
        points.shape[0], n_cells, info, what, point_cloud_axis=point_cloud_axis
    )
    # On the point axis, drop the rank-local halo and keep only owned vertices
    # so global point count and reductions match the global layout.
    slice_to = info.point_sizes[info.rank] if points_axis == "points" else None
    points_local = points if slice_to is None else points[:slice_to]
    points = _shard(points_local, _sizes(points_axis, info), info)
    if point_data is not None:
        point_data = _wrap_tree(point_data, points_axis, info, slice_to=slice_to)
    if cells_sharded:
        # Remap rank-local [owned | halo] vertex ids into the global
        # owned-partitioned point axis.
        cells = _shard(local_to_global[cells.long()], info.cell_sizes, info)
        if cell_data is not None:
            cell_data = _wrap_tree(cell_data, "cells", info)
    return points, cells, point_data, cell_data


def _wrap_mesh(
    mesh: Mesh,
    info: LocalShardInfo,
    local_to_global: torch.Tensor,
    what: str,
    point_cloud_axis: Axis | None = None,
) -> Mesh:
    points, cells, point_data, cell_data = _wrap_parts(
        mesh.points,
        mesh.cells,
        mesh.point_data,
        mesh.cell_data,
        info,
        local_to_global,
        what,
        point_cloud_axis=point_cloud_axis,
    )
    return Mesh(
        points=points,
        cells=cells,
        point_data=point_data,
        cell_data=cell_data,
        global_data=mesh.global_data,
    )


def wrap_local_sample(
    sample: Any,
    info: LocalShardInfo,
    local_to_global: torch.Tensor,
) -> Any:
    r"""Wrap a transformed local ``Mesh`` or ``DomainMesh`` into ``Shard(0)`` ShardTensors.

    Communication-free. Every axis placement is determined structurally
    (never guessed from tensor dim-0 length): a mesh with cells must match
    this rank's shard, a point-cloud ``DomainMesh.interior`` uses
    ``info.interior_axis``, and ``global_data`` stays plain. Point-axis
    tensors are sliced to this rank's owned prefix ``[:info.point_sizes[rank]]``
    and ``cells`` are remapped via *local_to_global* into the owned-partitioned
    point axis.

    Parameters
    ----------
    sample : Mesh or DomainMesh
        Output of the mesh transform chain on the local shard.
    info : LocalShardInfo
        The read's global sizes and optional ``interior_axis``.
    local_to_global : torch.Tensor
        Rank-local to global owned-point index lookup table.

    Returns
    -------
    Mesh or DomainMesh
        The same structure with sharded leaves wrapped.

    Raises
    ------
    ValueError
        If a mesh with cells is not this rank's shard (a transform changed
        the cells), or a point-cloud sub-mesh has no tagged axis.
    TypeError
        For any other sample type.
    """
    if isinstance(sample, (Mesh, DomainMesh)):
        # Sharded leaves land on the device mesh's device type (as
        # ``ShardTensor.from_local`` moves them); keep the plain ones beside them.
        device_type = info.device_mesh.device_type
        leaf = sample.points if isinstance(sample, Mesh) else sample.interior.points
        if leaf is not None and leaf.device.type != device_type:
            sample = sample.to(device_type)
            leaf = sample.points if isinstance(sample, Mesh) else sample.interior.points
        if leaf is not None and local_to_global.device != leaf.device:
            local_to_global = local_to_global.to(leaf.device)
    if isinstance(sample, Mesh):
        return _wrap_mesh(sample, info, local_to_global, "the mesh")
    if isinstance(sample, DomainMesh):
        return DomainMesh(
            interior=_wrap_mesh(
                sample.interior,
                info,
                local_to_global,
                "the interior",
                point_cloud_axis=info.interior_axis,
            ),
            boundaries={
                name: _wrap_mesh(
                    sample.boundaries[name],
                    info,
                    local_to_global,
                    f"boundary {name!r}",
                )
                for name in sample.boundary_names
            },
            global_data=sample.global_data,
        )
    raise TypeError(
        "local mesh layout: expected a Mesh or DomainMesh to wrap into "
        f"ShardTensors, got {type(sample).__name__}"
    )
