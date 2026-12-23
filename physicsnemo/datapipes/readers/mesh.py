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
Mesh readers - Load physicsnemo Mesh / DomainMesh from physicsnemo mesh format (.pmsh / .pdmsh).

MeshReader returns (Mesh, metadata) per sample.
DomainMeshReader returns (DomainMesh, metadata) per sample.
Both use tensorclass .load(path) directly; no conversion from other formats.
"""

from __future__ import annotations

import glob as _glob
import logging
import operator
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Literal

import numpy as np
import torch
from tensordict import TensorDict

from physicsnemo.datapipes._domain_parallel import (
    DomainParallelConfig,
    PlacementName,
    ShardedProto,
    as_leaf_key,
    chunk_bounds,
    register_proto_kind,
)
from physicsnemo.datapipes._indexing import _cyclic_block_indices
from physicsnemo.datapipes._rng import spawn_generator
from physicsnemo.datapipes.keys import as_nested_key
from physicsnemo.datapipes.registry import register
from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.calculus.measure import (
    EFFECTIVE_MEASURE_KEY,
    cell_measures,
    scale_measures,
    set_cell_measures,
)
from physicsnemo.mesh.io import io_zarr

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

logger = logging.getLogger(__name__)

# Default extensions for physicsnemo mesh formats (tensordict/tensorclass layout).
# Do not hardcode elsewhere so format can evolve.
DEFAULT_MESH_EXTENSION = ".pmsh"
DEFAULT_DOMAIN_MESH_EXTENSION = ".pdmsh"


def _sample_point_sets(
    domain: DomainMesh,
    specifications: dict[str, dict],
    *,
    seed: int,
    epoch: int,
    index: int,
) -> DomainMesh:
    """Gather configured point sets without materializing complete memmap fields.

    See ``DomainMeshReader.point_sets`` for the configuration contract. Original
    source names take precedence over outputs. Draw dependencies first, and add
    retained meshes after sampling so they cannot shadow the source geometry.
    Shared indices require the identical source mesh and association.
    """
    originals = dict(domain.boundaries.items())
    originals["interior"] = domain.interior
    dependencies = {}
    for name, spec in specifications.items():
        needed = set() if spec["source"] in originals else {spec["source"]}
        if spec.get("indices_from") is not None:
            needed.add(spec["indices_from"])
        dependencies[name] = needed
    outputs = {}
    retained_outputs = {}
    selections = {}
    for name in TopologicalSorter(dependencies).static_order():
        spec = specifications[name]
        source = spec["source"]
        mesh = originals[source] if source in originals else outputs[source]
        association = spec.get("association", "points")
        if association not in ("points", "cell_centroids"):
            raise ValueError(
                "point-set association must be 'points' or 'cell_centroids'"
            )
        count = spec.get("count")
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 1
        ):
            raise ValueError("point-set count must be a positive integer or None")
        stream = spec["stream"]
        if isinstance(stream, bool) or not isinstance(stream, int) or stream < 0:
            raise ValueError("point-set stream must be a nonnegative integer")
        total = mesh.n_points if association == "points" else mesh.n_cells
        if total == 0:
            raise ValueError(f"Point-set source {source!r} has no {association}")
        shared = spec.get("indices_from")
        if shared is not None:
            previous_mesh, previous_association, ids = selections[shared]
            if mesh is not previous_mesh or association != previous_association:
                raise ValueError(
                    "indices_from must reference the same source and association"
                )
        elif count is None or count >= total:
            ids = torch.arange(total, device=mesh.points.device)
        else:
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, epoch, index, stream])
            )
            ids = torch.from_numpy(np.sort(rng.choice(total, count, replace=False)))
        selections[name] = mesh, association, ids
        if association == "points":
            points = mesh.points[ids].clone()
            data = mesh.point_data
        else:
            points = mesh.points[mesh.cells[ids].long()].mean(dim=1)
            data = mesh.cell_data
        fields = TensorDict({}, batch_size=[len(ids)])
        for src, dst in spec.get("fields", {}).items():
            fields.set(as_nested_key(dst), data[as_nested_key(src)][ids].clone())
        outputs[name] = Mesh(points=points, point_data=fields)
        retained = spec.get("retain_cells_as")
        if retained is not None:
            if association != "cell_centroids":
                raise ValueError("retain_cells_as requires cell_centroids")
            if (
                retained == "interior"
                or retained in outputs
                or retained in retained_outputs
                or retained in specifications
            ):
                raise ValueError("retain_cells_as must name a distinct output boundary")
            vertices, cells = torch.unique(
                mesh.cells[ids].long(), sorted=True, return_inverse=True
            )
            selected = Mesh(
                points=mesh.points[vertices].clone(), cells=cells.reshape(len(ids), -1)
            )
            measures = (
                mesh.cell_data["_effective_measure"][ids].clone()
                if "_effective_measure" in mesh.cell_data
                else cell_measures(selected)
            )
            set_cell_measures(selected, measures * (total / len(ids)))
            retained_outputs[retained] = selected
    outputs.update(retained_outputs)
    interior = outputs.pop("interior", None)
    if interior is None:
        interior = Mesh(
            points=next(iter(outputs.values())).points.new_empty(
                (0, domain.interior.n_spatial_dims)
            )
        )
    return DomainMesh(
        interior=interior, boundaries=outputs, global_data=domain.global_data.clone()
    )


def _cyclic_block_start(
    total: int,
    k: int,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> int:
    """Draw the starting index of a ``k``-element cyclic block in ``[0, total)``.

    Matches :func:`_cyclic_block_indices` RNG consumption so seeded draws select
    the exact same window while allowing contiguous slicing instead of fancy
    indexing.
    """
    if k == 0 or k == total:
        return 0
    random_device = generator.device if generator is not None else device
    return int(
        torch.randint(
            0,
            total,
            (1,),
            generator=generator,
            device=random_device,
        ).item()
    )


def _slice_cyclic(tensor: torch.Tensor, start: int, count: int) -> torch.Tensor:
    """Slice *count* consecutive rows starting at *start*, wrapping at dim 0.

    Uses 1-2 contiguous slices instead of fancy-indexing ``tensor[idx]``,
    avoiding index-tensor allocation and scatter-gather overhead on
    memmap-backed tensors. Always returns a materialized (non-memmap) tensor.
    """
    n = tensor.shape[0]
    end = start + count
    if end <= n:
        return torch.as_tensor(tensor[start:end]).clone()
    rem = end - n
    return torch.cat(
        [torch.as_tensor(tensor[start:]), torch.as_tensor(tensor[:rem])], dim=0
    )


def _iter_selected_leaves(
    td: TensorDict,
    fields: Sequence[str] | None,
    *,
    preserve_measure: bool = True,
) -> Iterator[tuple[str | tuple[str, ...], torch.Tensor]]:
    """Yield ``(key, leaf_tensor)`` pairs for all or selected *fields* of *td*.

    Raises ``KeyError`` if any requested field is absent from *td*.
    When *preserve_measure* is ``True`` and *fields* is not ``None``, any
    existing ``_effective_measure`` entry is also yielded so saved
    integration weights survive field filtering.
    """
    if fields is None:
        yield from td.items(include_nested=True, leaves_only=True)
        return
    saw_measure = False
    for name in fields:
        key = as_nested_key(name)
        try:
            value = td[key]
        except KeyError as e:
            available = sorted(map(str, td.keys(include_nested=True, leaves_only=True)))
            raise KeyError(
                f"Field {name!r} not found in TensorDict; available fields: {available}"
            ) from e
        if key == EFFECTIVE_MEASURE_KEY:
            saw_measure = True
        if isinstance(value, TensorDict):
            prefix = (key,) if isinstance(key, str) else key
            for sub_key, leaf in value.items(include_nested=True, leaves_only=True):
                sub_parts = (sub_key,) if isinstance(sub_key, str) else sub_key
                yield (*prefix, *sub_parts), leaf
        else:
            yield key, value
    if preserve_measure and not saw_measure and EFFECTIVE_MEASURE_KEY in td.keys():
        yield EFFECTIVE_MEASURE_KEY, td[EFFECTIVE_MEASURE_KEY]


def _slice_tensordict_cyclic(
    td: TensorDict,
    start: int,
    count: int,
    *,
    fields: Sequence[str] | None = None,
    preserve_measure: bool = True,
) -> TensorDict:
    """Contiguously cyclic-slice leaves of *td*, optionally filtering to *fields*."""
    out = TensorDict({}, batch_size=[count], device=td.device)
    for key, value in _iter_selected_leaves(
        td, fields, preserve_measure=preserve_measure
    ):
        out.set(key, _slice_cyclic(value, start, count))
    return out


def _gather_tensordict(
    td: TensorDict,
    indices: torch.Tensor,
    *,
    fields: Sequence[str] | None = None,
    preserve_measure: bool = True,
) -> TensorDict:
    """Gather dim-0 *indices* from leaves of *td*, optionally filtering to *fields*."""
    out = TensorDict({}, batch_size=[indices.numel()], device=td.device)
    for key, value in _iter_selected_leaves(
        td, fields, preserve_measure=preserve_measure
    ):
        out.set(key, value[indices])
    return out


def _filter_tensordict(
    td: TensorDict,
    *,
    fields: Sequence[str] | None = None,
    materialize: bool = True,
    preserve_measure: bool = True,
) -> TensorDict:
    """Select *fields* from *td* (or all leaves when *fields* is ``None``)."""
    out = TensorDict({}, batch_size=td.batch_size, device=td.device)
    for key, value in _iter_selected_leaves(
        td, fields, preserve_measure=preserve_measure
    ):
        out.set(key, _read(value) if materialize else value)
    return out


def _filter_mesh_fields(
    mesh: Mesh,
    *,
    cell_data_fields: Sequence[str] | None = None,
    point_data_fields: Sequence[str] | None = None,
    materialize: bool = False,
    preserve_measure: bool = True,
) -> Mesh:
    """Return a Mesh keeping only the requested ``cell_data`` / ``point_data`` fields."""
    if cell_data_fields is None and point_data_fields is None:
        return mesh
    new_cell_data = (
        _filter_tensordict(
            mesh.cell_data,
            fields=cell_data_fields,
            materialize=materialize,
            preserve_measure=preserve_measure,
        )
        if cell_data_fields is not None
        else mesh.cell_data
    )
    new_point_data = (
        _filter_tensordict(
            mesh.point_data,
            fields=point_data_fields,
            materialize=materialize,
            preserve_measure=preserve_measure,
        )
        if point_data_fields is not None
        else mesh.point_data
    )
    return mesh.with_data(cell_data=new_cell_data, point_data=new_point_data)


def _clone_mesh_if_aliased(mesh: Mesh, cached: Mesh | None) -> Mesh:
    """Clone *mesh* (or its shared ``global_data``) if it aliases *cached*.

    Ensures callers receiving unpinned samples from cached read-only memmap
    handles can mutate tensors or containers in place without corrupting
    subsequent reads.
    """
    if cached is None:
        return mesh
    if mesh is cached or mesh.points is cached.points:
        return mesh.clone()
    if mesh.global_data is cached.global_data:
        return mesh.with_data(global_data=mesh.global_data.clone())
    return mesh


def _available_zarr_leaves(grp: Any, prefix: tuple[str, ...] = ()) -> list[str]:
    """Return sorted stringified leaf keys under a zarr group (for error messages)."""
    keys: list[str] = []
    for k, _ in grp.arrays():
        keys.append(str((*prefix, k)) if prefix else k)
    for k, sub in grp.groups():
        keys.extend(_available_zarr_leaves(sub, (*prefix, k)))
    return sorted(keys)


def _zarr_read_tree_filtered(
    group: Any,
    name: str,
    fields: Sequence[str] | None,
    *,
    leaf_reader: Any = None,
    preserve_measure: bool = True,
) -> TensorDict:
    """Read all or selected *fields* from zarr subgroup *name* as a TensorDict.

    Raises ``KeyError`` if any requested field is absent. When
    *preserve_measure* is ``True`` and *fields* is not ``None``, any existing
    ``_effective_measure`` array in the subgroup is retained automatically.
    """
    if fields is None:
        return io_zarr._read_tree(group, name, leaf_reader=leaf_reader)

    reader = leaf_reader or io_zarr._read_full
    out = TensorDict({}, batch_size=[])
    if name not in group:
        if len(fields) > 0:
            raise KeyError(
                f"Field {fields[0]!r} not found in zarr group {name!r}; "
                "available fields: []"
            )
        return out

    sub_root = group[name]
    saw_measure = False

    def _read_subtree(grp: Any, prefix: tuple[str, ...]) -> None:
        for k, arr in grp.arrays():
            out.set((*prefix, k), reader(arr))
        for k, sub in grp.groups():
            _read_subtree(sub, (*prefix, k))

    for field_name in fields:
        key = as_nested_key(field_name)
        parts = (key,) if isinstance(key, str) else key
        cur = sub_root
        for part in parts:
            if part not in cur:
                available = _available_zarr_leaves(sub_root)
                raise KeyError(
                    f"Field {field_name!r} not found in zarr group {name!r}; "
                    f"available fields: {available}"
                )
            cur = cur[part]
        if key == EFFECTIVE_MEASURE_KEY:
            saw_measure = True
        if hasattr(cur, "arrays"):
            _read_subtree(cur, parts)
        else:
            out.set(key, reader(cur))

    if preserve_measure and not saw_measure and EFFECTIVE_MEASURE_KEY in sub_root:
        out.set(EFFECTIVE_MEASURE_KEY, reader(sub_root[EFFECTIVE_MEASURE_KEY]))

    return out


def _subsample_mesh_points(
    mesh: Mesh,
    n_points: int,
    generator: torch.Generator | None = None,
    *,
    cell_data_fields: Sequence[str] | None = None,
    point_data_fields: Sequence[str] | None = None,
) -> Mesh:
    """Subsample a Mesh to *n_points* via a cyclic contiguous block read.

    Uses one or two contiguous runs for page-sequential I/O on memmap-backed
    data while giving every point the same inclusion probability.
    For point clouds (``n_cells == 0``) this avoids the heavy
    cell-remapping logic in :meth:`Mesh.slice_points` which allocates
    two *N*-element intermediate tensors.  For meshes with cells it
    falls back to ``slice_points``.

    Unlike :func:`_subsample_mesh_cells`, this does NOT maintain
    cell-measure corrections: dropping points removes cells implicitly, with
    no per-cell inclusion probability to invert.  Prefer cell
    subsampling when downstream code integrates over the mesh.
    """
    if mesh.n_points <= n_points:
        return _filter_mesh_fields(
            mesh,
            cell_data_fields=cell_data_fields,
            point_data_fields=point_data_fields,
            preserve_measure=True,
        )
    if mesh.n_cells == 0:
        start = _cyclic_block_start(
            mesh.n_points,
            n_points,
            generator=generator,
            device=mesh.points.device,
        )
        result = Mesh(
            points=_slice_cyclic(mesh.points, start, n_points),
            cells=_read(mesh.cells),
            point_data=_slice_tensordict_cyclic(
                mesh.point_data,
                start,
                n_points,
                fields=point_data_fields,
                preserve_measure=True,
            ),
            cell_data=(
                _filter_tensordict(
                    mesh.cell_data,
                    fields=cell_data_fields,
                    materialize=True,
                    preserve_measure=True,
                )
                if cell_data_fields is not None
                else mesh.cell_data.clone()
            ),
            global_data=mesh.global_data.clone(),
        )
    else:
        if cell_data_fields is not None or point_data_fields is not None:
            mesh = _filter_mesh_fields(
                mesh,
                cell_data_fields=cell_data_fields,
                point_data_fields=point_data_fields,
                materialize=False,
                preserve_measure=True,
            )
        indices = _cyclic_block_indices(
            mesh.n_points,
            n_points,
            generator=generator,
            device=mesh.points.device,
        )
        result = mesh.slice_points(indices)
        result = result.with_data(global_data=result.global_data.clone())
    if EFFECTIVE_MEASURE_KEY in result.point_data:
        scale_measures(result, mesh.n_points / n_points, association="points")
    return result


def _subsample_mesh_cells(
    mesh: Mesh,
    n_cells: int,
    generator: torch.Generator | None = None,
    *,
    cell_data_fields: Sequence[str] | None = None,
    point_data_fields: Sequence[str] | None = None,
) -> Mesh:
    """Subsample a Mesh to *n_cells* via a cyclic contiguous block read on cells.

    Preserves cell topology: each selected cell retains its full vertex
    connectivity.  Unreferenced points are compacted out directly via
    ``torch.unique(cells, return_inverse=True)``.  Uses 1-2 contiguous slices
    for page-sequential I/O on memmap-backed cell tensors.

    Preserves the mesh's integration measure: every cell's inclusion
    probability is exactly ``k/N``, and the retained cells' measure
    (see :mod:`physicsnemo.mesh.calculus.measure`) is multiplied by
    ``N/k``, composing with corrections from earlier sampling stages.
    Consumers of the effective cell measure (see
    :mod:`physicsnemo.mesh.calculus.measure`) then see an unbiased estimate
    of the full-mesh measure rather than the ~``k/N`` retained fraction.

    Use this instead of :func:`_subsample_mesh_points` when the mesh
    has cell connectivity (triangulated surfaces, volume meshes) and
    downstream transforms or outputs depend on cell topology (e.g.
    surface normals, cell centroids, cell_data fields).
    """
    n_total = mesh.n_cells
    if n_total <= n_cells:
        return _filter_mesh_fields(
            mesh,
            cell_data_fields=cell_data_fields,
            point_data_fields=point_data_fields,
            preserve_measure=True,
        )
    start = _cyclic_block_start(
        n_total,
        n_cells,
        generator=generator,
        device=mesh.cells.device,
    )
    cells = _slice_cyclic(mesh.cells, start, n_cells)
    cell_data = _slice_tensordict_cyclic(
        mesh.cell_data, start, n_cells, fields=cell_data_fields, preserve_measure=True
    )
    # Compact: gather only vertices referenced by surviving cells and remap
    # connectivity via return_inverse=True, avoiding an n_points old_to_new
    # lookup table and redundant cell_data re-slicing.
    referenced, inverse = torch.unique(cells, return_inverse=True)
    if referenced.numel() < mesh.n_points:
        points = mesh.points[referenced]
        point_data = _gather_tensordict(
            mesh.point_data,
            referenced,
            fields=point_data_fields,
            preserve_measure=True,
        )
        cells = inverse.reshape(cells.shape)
    else:
        points = _read(mesh.points)
        point_data = _filter_tensordict(
            mesh.point_data,
            fields=point_data_fields,
            materialize=True,
            preserve_measure=True,
        )
    result = Mesh(
        points=points,
        cells=cells,
        point_data=point_data,
        cell_data=cell_data,
        global_data=mesh.global_data.clone(),
    )
    ### Compose the Horvitz-Thompson weight for this sampling stage.
    ### cell_data is a fresh TensorDict, so the in-place update cannot
    ### leak into the memmap-backed source.
    scale_measures(result, n_total / n_cells)
    return result


def _indices_to_runs(indices: torch.Tensor) -> list[tuple[int, int]]:
    """Convert cyclic-block indices (1-2 ascending contiguous runs) to runs."""
    breaks = torch.nonzero(indices[1:] != indices[:-1] + 1).flatten()
    starts = [0] + [int(b) + 1 for b in breaks]
    ends = [int(b) + 1 for b in breaks] + [len(indices)]
    return [(int(indices[s]), int(indices[e - 1]) + 1) for s, e in zip(starts, ends)]


def _zarr_mesh_subsampled(
    group: Any,
    n_cells: int | None,
    n_points: int | None,
    generator: torch.Generator | None,
    *,
    drop_cells: bool = False,
    cell_data_fields: Sequence[str] | None = None,
    point_data_fields: Sequence[str] | None = None,
) -> Mesh:
    """Partial-read a zarr mesh group: fetch only the subsample window.

    Reproduces :func:`_subsample_mesh` semantics (cyclic contiguous blocks,
    vertex compaction, Horvitz-Thompson measure corrections) while reading only
    the selected rows from the store instead of materializing the full mesh.
    The generator advances as in :func:`_subsample_mesh`, so a seed selects the
    same rows as on the memmap path. ``drop_cells`` reads a mesh with cells as
    a point cloud, as ``DomainMeshReader(drop_interior_cells=True)`` does; a
    mesh with zero cells keeps its cell shape.
    """
    _ioz = io_zarr

    drop_cells = drop_cells and _mesh_counts(group)[1] > 0
    total_points, total_cells = _mesh_counts(group, drop_cells)

    if total_cells > 0 and n_cells is not None and total_cells > n_cells:
        indices = _cyclic_block_indices(total_cells, n_cells, generator=generator)
        runs = _indices_to_runs(indices)
        cells = _ioz._read_rows(group["cells"], runs)
        # Compact: gather only referenced vertices; remap connectivity to the
        # sorted-unique order, matching slice_cells + slice_points.
        referenced, inverse = torch.unique(cells, return_inverse=True)
        cells = inverse.reshape(cells.shape)
        ref_np = referenced.numpy()
        mesh = Mesh(
            points=_ioz._read_index(group["points"], ref_np),
            cells=cells,
            point_data=_zarr_read_tree_filtered(
                group,
                "point_data",
                point_data_fields,
                leaf_reader=lambda a: _ioz._read_index(a, ref_np),
            ),
            cell_data=_zarr_read_tree_filtered(
                group,
                "cell_data",
                cell_data_fields,
                leaf_reader=lambda a: _ioz._read_rows(a, runs),
            ),
            global_data=_ioz._read_tree(group, "global_data"),
        )
        scale_measures(mesh, total_cells / n_cells)
        if n_points is not None:
            mesh = _subsample_mesh_points(mesh, n_points, generator=generator)
        return mesh

    if total_cells == 0 and n_points is not None and total_points > n_points:
        indices = _cyclic_block_indices(total_points, n_points, generator=generator)
        runs = _indices_to_runs(indices)
        cell_data = (
            None
            if drop_cells
            else _zarr_read_tree_filtered(group, "cell_data", cell_data_fields)
        )
        mesh = Mesh(
            points=_ioz._read_rows(group["points"], runs),
            cells=None
            if drop_cells or "cells" not in group
            else _ioz._read_full(group["cells"]),
            point_data=_zarr_read_tree_filtered(
                group,
                "point_data",
                point_data_fields,
                leaf_reader=lambda a: _ioz._read_rows(a, runs),
            ),
            cell_data=cell_data,
            global_data=_ioz._read_tree(group, "global_data"),
        )
        if EFFECTIVE_MEASURE_KEY in mesh.point_data:
            scale_measures(mesh, total_points / n_points, association="points")
        return mesh

    # No window read applies (small mesh, or a point subsample of a mesh with
    # cells): read in full and subsample in memory, as the memmap path does.
    # Subsampling here, not in __getitem__, keeps the generator's draws in
    # sub-mesh order, so later sub-meshes also select the memmap path's rows.
    cells = (
        None
        if drop_cells or "cells" not in group
        else _ioz._read_full(group["cells"], None)
    )
    cell_data = (
        None
        if drop_cells
        else _zarr_read_tree_filtered(group, "cell_data", cell_data_fields)
    )
    mesh = Mesh(
        points=_ioz._read_full(group["points"], None),
        cells=cells,
        point_data=_zarr_read_tree_filtered(group, "point_data", point_data_fields),
        cell_data=cell_data,
        global_data=_ioz._read_tree(group, "global_data", None),
    )
    return _subsample_mesh(mesh, n_cells, n_points, generator=generator)


def _subsample_mesh(
    mesh: Mesh,
    n_cells: int | None = None,
    n_points: int | None = None,
    generator: torch.Generator | None = None,
    *,
    cell_data_fields: Sequence[str] | None = None,
    point_data_fields: Sequence[str] | None = None,
) -> Mesh:
    """Apply cell and/or point subsampling (and optional field filtering) to a Mesh.

    Cells are subsampled first (preserving topology) so that the
    subsequent point subsample operates on the already-reduced mesh.
    """
    if n_cells is not None:
        mesh = _subsample_mesh_cells(
            mesh,
            n_cells,
            generator=generator,
            cell_data_fields=cell_data_fields,
            point_data_fields=point_data_fields,
        )
        # Fields were already filtered during cell subsampling; do not re-filter
        # in the point stage (which could drop freshly added _effective_measure).
        cell_data_fields = None
        point_data_fields = None
    if n_points is not None:
        mesh = _subsample_mesh_points(
            mesh,
            n_points,
            generator=generator,
            cell_data_fields=cell_data_fields,
            point_data_fields=point_data_fields,
        )
        cell_data_fields = None
        point_data_fields = None
    if cell_data_fields is not None or point_data_fields is not None:
        mesh = _filter_mesh_fields(
            mesh,
            cell_data_fields=cell_data_fields,
            point_data_fields=point_data_fields,
        )
    return mesh


# ---------------------------------------------------------------------------
# Domain-parallel (rank-local) reading
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Domain-parallel (rank-local) reading
# ---------------------------------------------------------------------------
#
# A mesh is read one of two ways: a lazy memmap ``Mesh`` (``Mesh.load``) whose
# entries can be sliced without materializing the file, or a zarr group whose
# entries are fetched with ``io_zarr._read_rows`` / ``_read_index``. ``_read_mesh_selection``
# hides that difference; everything above it plans in terms of dim-0 selections.
#
# Layout: one batch axis per mesh, always even chunks.
# - Point cloud (no cells): ``points`` / ``point_data`` chunk over the
#   (windowed) point range; ``global_data`` replicates. A mesh with zero cells
#   is laid out the same way, and keeps its empty ``cells`` and ``cell_data``.
# - Mesh with cells: ``cells`` / ``cell_data`` chunk over the (windowed) cell
#   range and ``points`` / ``point_data`` chunk over the point range -- after
#   the same global compaction onto referenced vertices the eager reader
#   performs when a cell window applies. Cells keep global vertex ids, so
#   ``points[cells]`` on the assembled mesh is ShardTensor's routed gather.
#   Point subsampling on a mesh with cells is not supported.
# Caches are dropped (they recompute lazily through ShardTensor ops).

IndexSelection = slice | torch.Tensor
ShardedMap = dict[tuple[str, ...], tuple[int, ...]]
MeshSource = Mesh | Any  # a lazy ``Mesh`` or a zarr group


def _is_zarr(src: MeshSource) -> bool:
    return not isinstance(src, Mesh)


def _mesh_counts(src: MeshSource, drop_cells: bool = False) -> tuple[int, int]:
    """``(n_points, n_cells)`` of a lazy mesh or zarr group; metadata only."""
    if _is_zarr(src):
        n_points = src["points"].shape[0]
        n_cells = src["cells"].shape[0] if "cells" in src else 0
    else:
        n_points, n_cells = src.n_points, src.n_cells
    return n_points, 0 if drop_cells else n_cells


def _read(t: torch.Tensor) -> torch.Tensor:
    # clone() materializes memmap entries into plain host memory NOW, on the
    # calling (worker) thread -- on a lazy mesh this is the actual disk read.
    return torch.as_tensor(t).clone()


def _read_leaves(td: TensorDict, selection: IndexSelection | None = None) -> TensorDict:
    """Read every (nested) leaf of a lazy TensorDict, optionally a dim-0 selection."""
    out = TensorDict({}, batch_size=[])
    for key, value in td.items(include_nested=True, leaves_only=True):
        out.set(key, _read(value if selection is None else value[selection]))
    return out


def _zarr_selection(arr: Any, selection: IndexSelection, n: int) -> torch.Tensor:
    """Read a selection of a zarr array: a contiguous run, 1-2 runs, or scattered ids."""
    if isinstance(selection, slice):
        start, stop, _ = selection.indices(n)
        return io_zarr._read_rows(arr, [(start, stop)])
    runs = _indices_to_runs(selection)
    if len(runs) <= 2:  # a cyclic-block window: page-sequential run reads
        return io_zarr._read_rows(arr, runs)
    return io_zarr._read_index(arr, selection.numpy())  # scattered ids


def _read_cells(src: MeshSource, selection: IndexSelection) -> torch.Tensor:
    """Connectivity only (used to compact a cell window before reading points)."""
    if _is_zarr(src):
        return _zarr_selection(src["cells"], selection, src["cells"].shape[0])
    return _read(src.cells[selection])


def _read_mesh_selection(
    src: MeshSource,
    point_selection: IndexSelection,
    cell_selection: IndexSelection,
    *,
    drop_cells: bool = False,
    cell_data_fields: Sequence[str] | None = None,
    point_data_fields: Sequence[str] | None = None,
) -> Mesh:
    """Read a selection of points and cells of a mesh into memory.

    Parameters
    ----------
    src : Mesh or zarr group
        A lazy memmap ``Mesh`` or an open zarr mesh group.
    point_selection, cell_selection : slice or Tensor
        Dim-0 selection of the point and cell axes (``point_data`` /
        ``cell_data`` leaves follow their axis).
    drop_cells : bool, default=False
        Read the mesh as a point cloud: no cells or cell data.
    cell_data_fields, point_data_fields : sequence of str, optional
        Optional field subsets to read from ``cell_data`` / ``point_data``.

    Returns
    -------
    Mesh
        Plain in-memory mesh holding exactly that selection; ``global_data``
        is read whole. Caches are not carried over.
    """
    empty = TensorDict({}, batch_size=[])
    if _is_zarr(src):
        n_points, n_cells = _mesh_counts(src)
        points = _zarr_selection(src["points"], point_selection, n_points)
        point_data = _zarr_read_tree_filtered(
            src,
            "point_data",
            point_data_fields,
            leaf_reader=lambda a: _zarr_selection(a, point_selection, n_points),
        )
        if drop_cells or "cells" not in src:
            if cell_data_fields:
                _zarr_read_tree_filtered(src, "cell_data", cell_data_fields)
            cells, cell_data = None, empty
        else:
            cells = _zarr_selection(src["cells"], cell_selection, n_cells)
            cell_data = _zarr_read_tree_filtered(
                src,
                "cell_data",
                cell_data_fields,
                leaf_reader=lambda a: _zarr_selection(a, cell_selection, n_cells),
            )
        global_data = io_zarr._read_tree(src, "global_data")
    else:
        points = _read(src.points[point_selection])
        point_data = _read_leaves(src.point_data, point_selection)
        if drop_cells:
            cells, cell_data = None, empty
        else:
            cells = _read(src.cells[cell_selection])
            cell_data = _read_leaves(src.cell_data, cell_selection)
        global_data = _read_leaves(src.global_data)
    return Mesh(
        points=points,
        cells=cells,
        point_data=point_data,
        cell_data=cell_data,
        global_data=global_data,
    )


def _require_seed_for_domain_parallel(generator: torch.Generator | None) -> None:
    """Domain-parallel subsampling needs a seed: every rank must draw the same window.

    Without one the draw falls back to each process's global RNG, so ranks
    would read different entries while agreeing on the global shapes -- a
    silently corrupt sample.
    """
    if generator is None:
        raise ValueError(
            "domain-parallel reading with subsampling requires a seed so every "
            "rank draws the same window: call set_generator on the dataset (the "
            "DataLoader does this when given a seed)"
        )


# ---- placement per sub-mesh -------------------------------------------------


def mesh_axis_names(path: str) -> tuple[str, str]:
    r"""``(points_axis, cells_axis)`` names for the sub-mesh at *path*.

    ``path`` is ``""`` for a standalone mesh, ``"interior"`` or
    ``"boundaries.<name>"`` inside a domain mesh. A mesh has exactly one
    batch axis: ``points`` for a point cloud, ``cells`` otherwise (its
    vertices follow the cell partition).
    """
    prefix = f"{path}." if path else ""
    return f"{prefix}points", f"{prefix}cells"


def resolve_mesh_placements(
    shapes: dict[str, tuple[int, int]],
    config: DomainParallelConfig,
    pinned: dict[str, PlacementName] | None = None,
) -> dict[str, tuple[bool, bool]]:
    r"""Decide ``(shard_points, shard_cells)`` per sub-mesh from global counts.

    Parameters
    ----------
    shapes : dict[str, tuple[int, int]]
        ``path -> (n_points, n_cells)`` for every sub-mesh, where the counts
        are the effective global counts (the subsample window length when
        one applies).
    config : DomainParallelConfig
        Parsed configuration bound to the device mesh.
    pinned : dict[str, PlacementName], optional
        Reader-supplied structural pins (``"boundaries.stl": "replicate"``).

    Returns
    -------
    dict[str, tuple[bool, bool]]
        Per-path ``(shard_points, shard_cells)``. A point cloud is gated on
        its ``points`` axis and never shards cells; a mesh with cells is
        gated on its ``cells`` axis and its vertices follow that decision.
    """
    axes: dict[str, int] = {}
    for path, (n_points, n_cells) in shapes.items():
        points_axis, cells_axis = mesh_axis_names(path)
        if n_cells > 0:
            axes[cells_axis] = n_cells
        else:
            axes[points_axis] = n_points
    decisions = config.decide(axes, pinned)
    out: dict[str, tuple[bool, bool]] = {}
    for path, (_n_points, n_cells) in shapes.items():
        points_axis, cells_axis = mesh_axis_names(path)
        if n_cells > 0:
            out[path] = (decisions[cells_axis], decisions[cells_axis])
        else:
            out[path] = (decisions[points_axis], False)
    return out


# Proto-only key: a cell-window measure factor applied after assembly.
_PENDING_MEASURE_SCALE_KEY = "_pending_measure_scale"


# ---- selection plan and read ------------------------------------------------


@dataclass(frozen=True)
class MeshSelectionPlan:
    r"""What this rank selects of one (sub-)mesh, decided from global counts only.

    Parameters
    ----------
    shard_points, shard_cells : bool
        Placement of the two batch axes. For a mesh with cells they are equal
        (both follow the ``cells`` axis decision).
    n_points_src, n_cells_src : int
        Point and cell counts of the source mesh.
    point_window : Tensor or None
        Point-subsample cyclic block (point clouds only). The global point
        count is then the window length.
    cell_window : Tensor or None
        Cell-subsample cyclic block (meshes with cells only). Selecting a
        window compacts the point set to the vertices the window references
        -- the same global operation the eager reader performs -- so every
        rank reads the whole window of ``cells`` (integers, cheap) to derive
        the identical referenced set, then reads only its chunk of it.
    measure_factor : float or None
        Horvitz-Thompson factor for a cell window (``n_cells_src / n_cells``).
    device_mesh : DeviceMesh
        1-D mesh the chunks are taken against.
    """

    shard_points: bool
    shard_cells: bool
    n_points_src: int
    n_cells_src: int
    point_window: torch.Tensor | None
    cell_window: torch.Tensor | None
    measure_factor: float | None
    device_mesh: DeviceMesh

    @property
    def n_cells(self) -> int:
        """Number of cells after windowing: the window length, else the source count."""
        return (
            len(self.cell_window) if self.cell_window is not None else self.n_cells_src
        )


def plan_mesh_selection(
    n_points_src: int,
    n_cells_src: int,
    shard_points: bool,
    shard_cells: bool,
    device_mesh: DeviceMesh,
    point_window: torch.Tensor | None = None,
    cell_window: torch.Tensor | None = None,
) -> MeshSelectionPlan:
    r"""Validate and bundle a :class:`MeshSelectionPlan`; see the class for the fields."""
    if n_cells_src > 0 and point_window is not None:
        raise ValueError(
            "point subsampling on a mesh with cells is not supported under "
            "domain parallelism (it would remap connectivity globally); "
            "subsample cells instead, or drop the cells"
        )
    if n_cells_src == 0 and cell_window is not None:
        raise ValueError("cell_window applies to meshes with cells only")
    if n_cells_src > 0:
        shard_points = shard_cells  # vertices follow the cells axis
    return MeshSelectionPlan(
        shard_points=shard_points,
        shard_cells=shard_cells,
        n_points_src=n_points_src,
        n_cells_src=n_cells_src,
        point_window=point_window,
        cell_window=cell_window,
        measure_factor=(
            n_cells_src / len(cell_window) if cell_window is not None else None
        ),
        device_mesh=device_mesh,
    )


def compact_cells(cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""``(referenced_vertex_ids, remapped_cells)``: remap *cells* onto their vertices.

    ``referenced_vertex_ids`` is sorted, matching what ``Mesh.slice_cells`` +
    ``slice_points`` produce; ``remapped_cells`` index into it.
    """
    referenced, inverse = torch.unique(cells, return_inverse=True)
    return referenced, inverse.reshape(cells.shape)


def _chunk(n: int, shard: bool, device_mesh: DeviceMesh) -> slice:
    return slice(*chunk_bounds(n, device_mesh)) if shard else slice(None)


def _select(window: torch.Tensor | None, share: slice) -> IndexSelection:
    return window[share] if window is not None else share


def mesh_selection_to_proto(
    src: MeshSource,
    plan: MeshSelectionPlan,
    prefix: tuple[str, ...] = (),
    *,
    cell_data_fields: Sequence[str] | None = None,
    point_data_fields: Sequence[str] | None = None,
) -> tuple[TensorDict, ShardedMap]:
    r"""Execute a :class:`MeshSelectionPlan` against a lazy mesh or zarr group.

    Three layouts, all even ``torch.chunk``-style splits so the assembly wrap
    needs no communication:

    - point cloud, mesh with zero cells, or mesh whose cells were dropped:
      this rank's share of the (windowed) point range;
    - mesh with cells, no window: this rank's share of the cell range and of
      the point range -- cells keep their global vertex ids;
    - mesh with cells and a cell window: the whole window of ``cells`` is
      read (integers) and compacted onto its referenced vertices identically
      on every rank; this rank then keeps its share of the remapped cells and
      cell data and reads its share of the referenced vertices.

    Returns the nested proto TensorDict and its sharded-leaf map
    (``path -> global shape``). Cells always index the global (compacted)
    vertex space; ``points[cells]`` on the assembled mesh is the routed gather.
    """
    device_mesh = plan.device_mesh
    field_kw = dict(
        cell_data_fields=cell_data_fields,
        point_data_fields=point_data_fields,
    )
    if plan.n_cells_src == 0:
        n_points = (
            len(plan.point_window)
            if plan.point_window is not None
            else plan.n_points_src
        )
        p = _select(plan.point_window, _chunk(n_points, plan.shard_points, device_mesh))
        # A source with cells had them dropped. One with zero cells keeps
        # their shape and its (empty) cell data, as the eager reader does.
        cells_dropped = _mesh_counts(src)[1] > 0
        local = _read_mesh_selection(
            src, p, slice(0, 0), drop_cells=cells_dropped, **field_kw
        )
        cells = local.cells
    elif plan.cell_window is None:
        n_points = plan.n_points_src
        c = _chunk(plan.n_cells_src, plan.shard_cells, device_mesh)
        p = _chunk(n_points, plan.shard_points, device_mesh)
        local = _read_mesh_selection(src, p, c, **field_kw)
        cells = local.cells
    else:
        window = plan.cell_window
        referenced, remapped = compact_cells(_read_cells(src, window))
        n_points = len(referenced)
        if plan.shard_points and n_points < device_mesh.size(0):
            raise ValueError(
                f"the cell window references only {n_points} vertices, fewer than "
                f"the {device_mesh.size(0)} ranks sharding them; use a larger "
                "subsample_n_cells or replicate this mesh"
            )
        c = _chunk(len(window), plan.shard_cells, device_mesh)
        p_ids = referenced[_chunk(n_points, plan.shard_points, device_mesh)]
        local = _read_mesh_selection(src, p_ids, window[c], **field_kw)
        cells = remapped[c]

    cell_data = local.cell_data
    fields = {
        "points": local.points,
        "cells": cells,
        "point_data": local.point_data,
        "cell_data": cell_data,
        "global_data": local.global_data,
    }
    if plan.measure_factor is not None:
        # The Horvitz-Thompson correction scales complete cell measures, which
        # default to cell areas. A rank cannot compute those here: its cells
        # index the global (compacted) vertex set, most of which other ranks
        # hold. Carry the factor as a replicated scalar and apply it in
        # ``_rebuild_mesh``, after assembly, where ``points[cells]`` is the
        # routed gather.
        fields[_PENDING_MEASURE_SCALE_KEY] = torch.tensor(
            plan.measure_factor, dtype=local.points.dtype
        )

    tensors = TensorDict(fields, batch_size=[])

    def leaves(td: TensorDict):
        for key, value in td.items(include_nested=True, leaves_only=True):
            yield as_leaf_key(key), value

    sharded: ShardedMap = {}
    if plan.shard_points:
        sharded[(*prefix, "points")] = (n_points, *local.points.shape[1:])
        for k, v in leaves(local.point_data):
            sharded[(*prefix, "point_data", *k)] = (n_points, *v.shape[1:])
    if plan.shard_cells:
        sharded[(*prefix, "cells")] = (plan.n_cells, *cells.shape[1:])
        for k, v in leaves(cell_data):
            sharded[(*prefix, "cell_data", *k)] = (plan.n_cells, *v.shape[1:])
    return tensors, sharded


# ---- per sub-mesh preparation (phase A: metadata and windows only) ------------


@dataclass
class _PreparedSubmesh:
    """A sub-mesh ready for rank-local reading: source + effective global counts.

    ``src`` is a lazy memmap ``Mesh`` or an open zarr group. ``point_window`` /
    ``cell_window`` are the subsample cyclic blocks (point clouds / meshes
    with cells respectively); the effective global count of the windowed axis
    is the window length.
    """

    src: MeshSource
    n_points: int
    n_cells: int
    point_window: torch.Tensor | None = None
    cell_window: torch.Tensor | None = None


def _prepare_submesh(
    src: MeshSource,
    *,
    n_cells_sub: int | None,
    n_points_sub: int | None,
    generator: torch.Generator | None,
    drop_cells: bool = False,
) -> _PreparedSubmesh:
    """Phase A of a rank-local read: subsample decisions from metadata only.

    Nothing is read here. A mesh with cells draws its cell window; a point
    cloud draws its point window. Point subsampling on a mesh with cells is
    rejected (it remaps connectivity globally). The generator draw order
    matches :func:`_subsample_mesh` (cells, then points), so every rank
    derives the same windows.
    """
    total_points, total_cells = _mesh_counts(src, drop_cells)

    if total_cells > 0:
        if n_points_sub is not None:
            raise NotImplementedError(
                "subsample_n_points on a mesh with cells is not supported under "
                "domain-parallel reading; use subsample_n_cells (or drop the "
                "cells to read the mesh as a point cloud)"
            )
        cell_window = None
        if n_cells_sub is not None and total_cells > n_cells_sub:
            _require_seed_for_domain_parallel(generator)
            cell_window = _cyclic_block_indices(
                total_cells, n_cells_sub, generator=generator
            )
        return _PreparedSubmesh(
            src=src,
            n_points=total_points,
            n_cells=total_cells if cell_window is None else len(cell_window),
            cell_window=cell_window,
        )

    point_window = None
    if n_points_sub is not None and total_points > n_points_sub:
        _require_seed_for_domain_parallel(generator)
        point_window = _cyclic_block_indices(
            total_points, n_points_sub, generator=generator
        )
    return _PreparedSubmesh(
        src=src,
        n_points=total_points if point_window is None else len(point_window),
        n_cells=0,
        point_window=point_window,
    )


def _read_prepared(
    prep: _PreparedSubmesh,
    shard_points: bool,
    shard_cells: bool,
    device_mesh: DeviceMesh,
    prefix: tuple[str, ...] = (),
    *,
    cell_data_fields: Sequence[str] | None = None,
    point_data_fields: Sequence[str] | None = None,
) -> tuple[TensorDict, ShardedMap]:
    """Phase B: plan this rank's selection and read it into proto tensors."""
    plan = plan_mesh_selection(
        *_mesh_counts(prep.src, drop_cells=prep.n_cells == 0),
        shard_points,
        shard_cells,
        device_mesh,
        point_window=prep.point_window,
        cell_window=prep.cell_window,
    )
    return mesh_selection_to_proto(
        prep.src,
        plan,
        prefix,
        cell_data_fields=cell_data_fields,
        point_data_fields=point_data_fields,
    )


# ---- rebuild (device side, after the ShardTensor wrap) --------------------------


def _rebuild_mesh(td: TensorDict) -> Mesh:
    mesh = Mesh(
        points=td["points"],
        cells=td["cells"],
        point_data=td["point_data"],
        cell_data=td["cell_data"],
        global_data=td["global_data"],
    )
    # Deferred cell-window measure correction (see ``mesh_selection_to_proto``).
    factor = td.get(_PENDING_MEASURE_SCALE_KEY, None)
    if factor is not None:
        scale_measures(mesh, factor)
    return mesh


def _rebuild_domain_mesh(td: TensorDict) -> DomainMesh:
    boundaries = td["boundaries"]
    return DomainMesh(
        interior=_rebuild_mesh(td["interior"]),
        boundaries={
            name: _rebuild_mesh(boundaries[name]) for name in boundaries.keys()
        },
        global_data=td["global_data"],
    )


register_proto_kind("mesh", _rebuild_mesh)
register_proto_kind("domain_mesh", _rebuild_domain_mesh)


class _MeshReaderBase:
    """State and helpers shared by :class:`MeshReader` and :class:`DomainMeshReader`.

    Per-sample RNG (base seed + epoch), the cached zarr group and memmap
    handles, and the domain-parallel configuration.
    """

    def _init_common(
        self, domain_parallel: dict | None, device_mesh: DeviceMesh | None
    ) -> None:
        self._domain_parallel = DomainParallelConfig.from_dict(
            domain_parallel, device_mesh
        )
        # Base seed + epoch for deterministic per-index RNG (see
        # :meth:`set_generator`). ``None`` means unseeded.
        self._seed_base: int | None = None
        self._epoch: int = 0
        self._zarr_groups: dict[Path, Any] = {}
        self._memmap_handles: dict[Path, Mesh | DomainMesh] = {}
        self._memmap_lock = threading.Lock()

    def _zarr_group(self, path: Path) -> Any:
        """Open (and cache) the zarr group at *path*.

        Re-opening walks the store's group-metadata chain, and on networked
        filesystems every uncached lookup is a metadata-server round-trip
        per draw.
        """
        group = self._zarr_groups.get(path)
        if group is None:
            group = self._zarr_groups[path] = io_zarr._open_group(path)
        return group

    def _memmap_mesh(self, path: Path) -> Mesh:
        """Open (and cache) a read-only memmap :class:`Mesh` handle at *path*.

        ``Mesh.load(path, mode="r")`` opens a tree of ``meta.json`` and
        ``*.memmap`` files; on networked filesystems each uncached load pays
        18+ metadata syscalls per sample access. ``mode="r"`` maps copy-on-write
        and takes no write locks.
        """
        handle = self._memmap_handles.get(path)
        if handle is None:
            loaded = Mesh.load(path, mode="r")
            with self._memmap_lock:
                handle = self._memmap_handles.setdefault(path, loaded)
        return handle  # type: ignore[return-value]

    def _memmap_domain_mesh(self, path: Path) -> DomainMesh:
        """Open (and cache) a read-only memmap :class:`DomainMesh` handle at *path*."""
        handle = self._memmap_handles.get(path)
        if handle is None:
            loaded = DomainMesh.load(path, mode="r")
            with self._memmap_lock:
                handle = self._memmap_handles.setdefault(path, loaded)
        return handle  # type: ignore[return-value]

    def _index_generator(self, index: int) -> torch.Generator | None:
        """Per-sample generator from ``(base_seed, epoch, index)``; ``None`` if unseeded."""
        return (
            None
            if self._seed_base is None
            else spawn_generator(self._seed_base, self._epoch, index)
        )

    def set_generator(self, generator: torch.Generator) -> None:
        """Assign a base seed for reproducible, order-independent subsampling.

        Called by :class:`MeshDataset` when the DataLoader provides a
        seed.  Stores ``generator.initial_seed()`` as the base seed; each
        sample then derives its own generator from
        ``(base_seed, epoch, index)``, so subsampling is reproducible
        regardless of read order or worker thread. Required for
        domain-parallel subsampling, where every rank must draw the same
        window.

        Parameters
        ----------
        generator : torch.Generator
            Generator whose ``initial_seed()`` seeds all per-sample RNG.
        """
        self._seed_base = generator.initial_seed()

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to vary per-sample RNG deterministically.

        The epoch is folded into each sample's derived seed, producing a
        different (but deterministic) sequence of contiguous blocks each
        epoch when a base seed has been assigned via :meth:`set_generator`.
        """
        self._epoch = epoch

    def close(self) -> None:
        """Release cached zarr store and memmap handles (``MeshDataset.close`` calls this)."""
        self._zarr_groups.clear()
        with self._memmap_lock:
            self._memmap_handles.clear()


@register()
class MeshReader(_MeshReaderBase):
    r"""
    Read single-mesh samples from directories of physicsnemo mesh files.

    Each sample is one Mesh. Returns (Mesh, metadata) per index.
    Uses Mesh.load(path) for physicsnemo mesh format (.pmsh).
    """

    def __init__(
        self,
        path: Path | str,
        *,
        pattern: str = f"**/*{DEFAULT_MESH_EXTENSION}",
        pin_memory: bool = False,
        include_index_in_metadata: bool = True,
        subsample_n_points: int | None = None,
        subsample_n_cells: int | None = None,
        cell_data_fields: Sequence[str] | None = None,
        point_data_fields: Sequence[str] | None = None,
        domain_parallel: dict | None = None,
        device_mesh: "torch.distributed.device_mesh.DeviceMesh | None" = None,
    ) -> None:
        """
        Initialize the mesh reader.

        Parameters
        ----------
        path : Path or str
            Root directory containing mesh files (e.g. .pmsh directories).
        pattern : str, optional
            Glob pattern for mesh paths under ``path``. Default matches ``**/*.pmsh``.
        pin_memory : bool, default=False
            If True, place tensors in pinned (page-locked) memory for faster
            async CPU→GPU transfers.
        include_index_in_metadata : bool, default=True
            If True, include sample index in metadata.
        subsample_n_points : int, optional
            If set, subsample the mesh to this many points *before*
            ``pin_memory``.  Uses cyclic contiguous block reads for
            page-sequential I/O on memmap-backed data, with uniform point
            inclusion probability.  Appropriate for point clouds
            or meshes where cell topology is not needed downstream.
            For best results, pre-shuffle the on-disk point order so
            that a contiguous block is spatially representative.
        subsample_n_cells : int, optional
            If set, subsample the mesh to this many cells *before*
            ``pin_memory``.  Uses cyclic contiguous block reads on the
            cell tensor for sequential I/O, then compacts unreferenced
            vertices.  Preserves cell topology and is the correct
            choice for triangulated surface meshes where downstream
            transforms depend on cells (e.g. surface normals, cell
            centroids, cell_data fields).  Records the inverse inclusion
            probability to effective measures, preserving the integration
            measure (see :mod:`physicsnemo.mesh.calculus.measure`).  Applied before
            ``subsample_n_points`` when both are set.
        cell_data_fields : sequence of str, optional
            If provided, read and retain only these keys from ``cell_data``
            (skipping unused fields before memmap page-faulting, pinning, and
            H2D transfer). Raises ``KeyError`` if a requested field is absent.
        point_data_fields : sequence of str, optional
            If provided, read and retain only these keys from ``point_data``
            (skipping unused fields before memmap page-faulting, pinning, and
            H2D transfer). Raises ``KeyError`` if a requested field is absent.
        domain_parallel : dict, optional
            Optional dict to configure domain-parallel (rank-local)
            reading; see :mod:`physicsnemo.datapipes._domain_parallel` for
            the schema. The mesh has two batch axes, ``points`` (points +
            point_data) and ``cells`` (cell_data), each gated by
            ``auto_shard_size`` or pinned via ``placements``
            (``{"points": "shard"}``). Composes with the ``subsample_*``
            options: a point cloud reads only this rank's chunk of the
            (rank-consistent) subsample window; a mesh with cells is
            subsampled in full first, since cell subsampling compacts the
            point set globally. The sample returns as a proto payload that
            ``MeshDataset`` assembles into a ShardTensor-backed ``Mesh`` on
            the GPU.
        device_mesh : torch.distributed.device_mesh.DeviceMesh, optional
            1-D device mesh for domain-parallel reading; required with
            ``domain_parallel``. Constructed and injected at runtime.
        """
        if isinstance(cell_data_fields, str):
            raise TypeError(
                "cell_data_fields must be a sequence of field names, not a str"
            )
        if isinstance(point_data_fields, str):
            raise TypeError(
                "point_data_fields must be a sequence of field names, not a str"
            )
        self._root = Path(path)
        self._pattern = pattern
        self.pin_memory = pin_memory
        self.include_index_in_metadata = include_index_in_metadata
        self.subsample_n_points = subsample_n_points
        self.subsample_n_cells = subsample_n_cells
        self.cell_data_fields = (
            tuple(cell_data_fields) if cell_data_fields is not None else None
        )
        self.point_data_fields = (
            tuple(point_data_fields) if point_data_fields is not None else None
        )
        self._init_common(domain_parallel, device_mesh)

        if not self._root.exists():
            raise FileNotFoundError(f"Path not found: {self._root}")
        if not self._root.is_dir():
            raise ValueError(f"Path must be a directory: {self._root}")

        # glob.glob instead of Path.glob: the latter re-stats each entry and
        # silently drops entries under Lustre metadata-server load.
        self._paths = sorted(
            Path(p) for p in _glob.glob(str(self._root / pattern), recursive=True)
        )
        if not self._paths:
            raise ValueError(f"No paths matching {pattern!r} found in {self._root}")

    def _load_sample(self, index: int) -> Mesh:
        """Load a single Mesh from disk."""
        mesh_path = self._paths[index]
        if (mesh_path / "zarr.json").exists():
            from physicsnemo.mesh.io import from_zarr

            if (
                self.subsample_n_cells is not None
                or self.subsample_n_points is not None
            ):
                # Push the subsample into the read: fetch only the selected
                # window from the store. The generator derivation matches
                # __getitem__, so the draw is identical to subsampling after
                # an eager load (whose subsample then no-ops).
                return _zarr_mesh_subsampled(
                    self._zarr_group(mesh_path),
                    self.subsample_n_cells,
                    self.subsample_n_points,
                    self._index_generator(index),
                    cell_data_fields=self.cell_data_fields,
                    point_data_fields=self.point_data_fields,
                )
            if self.cell_data_fields is not None or self.point_data_fields is not None:
                group = self._zarr_group(mesh_path)
                cells = io_zarr._read_full(group["cells"]) if "cells" in group else None
                return Mesh(
                    points=io_zarr._read_full(group["points"]),
                    cells=cells,
                    point_data=_zarr_read_tree_filtered(
                        group, "point_data", self.point_data_fields
                    ),
                    cell_data=_zarr_read_tree_filtered(
                        group, "cell_data", self.cell_data_fields
                    ),
                    global_data=io_zarr._read_tree(group, "global_data"),
                )
            return from_zarr(mesh_path)
        return self._memmap_mesh(mesh_path)

    def _load_domain_parallel(self, index: int) -> ShardedProto:
        """Rank-local read: this rank's share of the (windowed) mesh as a proto."""
        mesh_path = self._paths[index]
        sub_kw = dict(
            n_cells_sub=self.subsample_n_cells,
            n_points_sub=self.subsample_n_points,
            generator=self._index_generator(index),
        )
        is_zarr = (mesh_path / "zarr.json").exists()
        if is_zarr:
            prep = _prepare_submesh(self._zarr_group(mesh_path), **sub_kw)
        else:
            # Through ``_load_sample`` (a lazy memmap load) so subclass hooks
            # that enrich the sample (e.g. merging external global_data)
            # apply under domain-parallel reading too.
            sample = self._load_sample(index)
            if self.cell_data_fields is not None or self.point_data_fields is not None:
                sample = _filter_mesh_fields(
                    sample,
                    cell_data_fields=self.cell_data_fields,
                    point_data_fields=self.point_data_fields,
                    materialize=False,
                    preserve_measure=True,
                )
            prep = _prepare_submesh(sample, **sub_kw)

        device_mesh = self._domain_parallel.device_mesh
        (shard_points, shard_cells) = resolve_mesh_placements(
            {"": (prep.n_points, prep.n_cells)}, self._domain_parallel
        )[""]
        tensors, sharded = _read_prepared(
            prep,
            shard_points,
            shard_cells,
            device_mesh,
            cell_data_fields=self.cell_data_fields if is_zarr else None,
            point_data_fields=self.point_data_fields if is_zarr else None,
        )
        return ShardedProto(
            tensors=tensors, sharded=sharded, device_mesh=device_mesh, kind="mesh"
        )

    def _get_sample_metadata(self, index: int) -> dict[str, Any]:
        """Return metadata for the sample (e.g. source path)."""
        return {"source_path": str(self._paths[index])}

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> tuple[Mesh, dict[str, Any]]:
        metadata = self._get_sample_metadata(index)
        if self.include_index_in_metadata:
            metadata["index"] = index

        if self._domain_parallel is not None:
            # Rank-local read: only this rank's share leaves the store. The
            # window is rank-consistent by the (seed, epoch, index) RNG
            # scheme; the dataset assembles the ShardTensors on the GPU.
            proto = self._load_domain_parallel(index)
            return (proto.pin_memory() if self.pin_memory else proto), metadata

        mesh = self._load_sample(index)
        mesh = _subsample_mesh(
            mesh,
            self.subsample_n_cells,
            self.subsample_n_points,
            generator=self._index_generator(index),
            cell_data_fields=self.cell_data_fields,
            point_data_fields=self.point_data_fields,
        )
        if self.pin_memory:
            mesh = mesh.pin_memory()
        else:
            cached = self._memmap_handles.get(self._paths[index])
            if isinstance(cached, Mesh):
                mesh = _clone_mesh_if_aliased(mesh, cached)
        return mesh, metadata

    def __iter__(self) -> Iterator[tuple[Mesh, dict[str, Any]]]:
        for i in range(len(self)):
            try:
                yield self[i]
            except Exception as e:
                logger.error("Sample %s failed: %s", i, e)
                raise RuntimeError(f"Sample {i} failed: {e}") from e

    def __repr__(self) -> str:
        return f"MeshReader(path={self._root!r}, len={len(self)})"


@register()
class DomainMeshReader(_MeshReaderBase):
    r"""
    Read DomainMesh samples from a directory of physicsnemo mesh files.

    Each sample is one DomainMesh (interior + named boundaries + global_data).
    Returns (DomainMesh, metadata) per index.
    Uses DomainMesh.load(path) for physicsnemo mesh format (.pdmsh).
    """

    def __init__(
        self,
        path: Path | str,
        *,
        pattern: str = f"**/*{DEFAULT_DOMAIN_MESH_EXTENSION}",
        pin_memory: bool = False,
        include_index_in_metadata: bool = True,
        subsample_n_points: int | None = None,
        subsample_n_cells: int | None = None,
        boundary_subsample: Literal["both", "cells", "points"] = "both",
        extra_boundaries: dict[str, dict] | None = None,
        drop_interior_cells: bool = False,
        drop_in_file_boundaries: bool = False,
        interior_n_points_range: tuple[int, int] | None = None,
        point_sets: dict[str, dict] | None = None,
        domain_parallel: dict | None = None,
        device_mesh: "torch.distributed.device_mesh.DeviceMesh | None" = None,
    ) -> None:
        """
        Initialize the domain mesh reader.

        Parameters
        ----------
        path : Path or str
            Root directory containing DomainMesh files (e.g. .pdmsh archives).
        pattern : str, optional
            Glob pattern for DomainMesh paths under ``path``.
            Default matches ``**/*.pdmsh``.
        pin_memory : bool, default=False
            If True, place tensors in pinned (page-locked) memory for faster
            async CPU→GPU transfers.
        include_index_in_metadata : bool, default=True
            If True, include sample index in metadata.
        subsample_n_points : int, optional
            If set, subsample the interior and each boundary mesh to
            at most this many points *before* ``pin_memory``.  Uses
            cyclic contiguous block reads for page-sequential I/O on
            memmap-backed data, with uniform point inclusion probability.
            Appropriate for point clouds or meshes where cell topology is
            not needed downstream.  For best results,
            pre-shuffle the on-disk point order so that a contiguous
            block is spatially representative.
        subsample_n_cells : int, optional
            If set, subsample the interior and each boundary mesh to
            at most this many cells *before* ``pin_memory``.  Uses
            cyclic contiguous block reads on cell tensors for
            sequential I/O, then compacts unreferenced vertices.
            Preserves cell topology and is the correct choice when
            downstream transforms depend on cells.  Records the
            inverse inclusion probability to effective measures, preserving
            the integration measure (see
            :mod:`physicsnemo.mesh.calculus.measure`).  Applied
            before
            ``subsample_n_points`` when both are set.
        boundary_subsample : {"both", "cells", "points"}, default="both"
            Which of the two subsamples apply to the in-file boundary
            meshes.  ``"both"`` applies ``subsample_n_cells`` then
            ``subsample_n_points`` (the historical behaviour);
            ``"cells"`` applies only ``subsample_n_cells``; ``"points"``
            applies only ``subsample_n_points``.  The interior is
            unaffected.  Use ``"cells"`` when both sizes are set to the
            same ``N`` for a point-cloud interior next to a triangulated
            boundary: composing cells-then-points on that boundary keeps
            only the cells whose vertices *all* survive the point cut, so
            a surface meant to keep ``N`` cells (about ``3N`` vertices)
            keeps roughly ``N * (N / 3N)**3 ≈ N / 27`` of them.
        interior_n_points_range : (int, int), optional
            If set, the *interior* point count is drawn per sample, uniformly
            over the closed integer range ``[lo, hi]``, from the sample's
            generator (so it is reproducible per ``(epoch, index)`` under
            ``set_epoch``), and overrides ``subsample_n_points`` for the
            interior only; boundaries are subsampled as without it, per
            ``boundary_subsample`` (so with ``"points"`` and no
            ``subsample_n_points`` they stay at full resolution). A count above
            the interior's size keeps all of its points, so the draw is
            uniform only when ``hi`` is at most that size. This is
            query-count augmentation: a model trained on a range of interior
            request sizes is asked to give the same field at every size
            (consistency in the fine-mesh limit) instead of learning the one
            count it was trained at. Under ``MeshDataset(cache_host=True)``
            the first draw for each sample is cached and reused, so the
            augmentation has no effect across epochs. Default ``None``
            leaves behaviour unchanged.
        extra_boundaries : dict[str, dict] or None, optional
            Load additional sibling meshes as extra boundaries on each
            sample.  Each key is the boundary name to assign; each value
            is a dict with a ``"pattern"`` key giving a glob pattern
            (relative to the sample's parent directory) to find the mesh
            file.  These meshes are loaded at full resolution and are
            **not** subsampled, making them suitable for geometric
            queries like SDF computation.

            Example::

                extra_boundaries:
                  stl_geometry:
                    pattern: "*_single_solid.stl.pmsh"
        drop_interior_cells : bool, default=False
            If True, discard the interior mesh's cell connectivity (and
            cell_data) immediately after load, turning it into a point
            cloud.  This makes ``subsample_n_points`` take the cheap
            contiguous-block path instead of the expensive
            ``slice_points`` remap (which allocates an ``n_points`` map
            and scatter-reads the full cell array from the memmap).  Use
            for point-based models that consume only ``interior.points``
            and ``interior.point_data`` (e.g. GeoTransolver volume) and
            never the interior tet/cell topology.  Boundaries are
            unaffected, so surface normals etc. still work.
        drop_in_file_boundaries : bool, default=False
            If True, discard the boundaries stored *in* the DomainMesh
            file immediately after load (before subsampling and pinning).
            ``extra_boundaries`` are added afterwards and are therefore
            unaffected.  Use when the model consumes only the interior
            (plus any ``extra_boundaries``) and never the in-file
            boundaries -- e.g. a volume pipeline whose SDF comes from an
            injected STL, where the in-file car-surface boundary would
            otherwise be subsampled (an expensive ``slice_points`` remap,
            GIL-held, that blocks worker-thread overlap) and pinned every
            sample for nothing.
        point_sets : dict[str, dict], optional
            Construct independently sampled point clouds before pinning or device
            transfer. Each key names an output boundary (``interior`` is reserved
            for the interior). Each specification contains ``source`` (an input
            boundary, ``interior``, or another configured point set). Original
            mesh names take precedence; dependencies are sampled first. Each
            specification also contains ``association`` (``points`` or
            ``cell_centroids``), ``count`` (positive integer or None for all),
            and an integer ``stream``. Optional
            ``fields`` maps source field names to output point-data names.
            ``indices_from`` reuses another set's selection from the same source
            and association, e.g. to supervise anchors. ``retain_cells_as`` keeps
            the selected cells as an additional boundary, with inverse-inclusion
            integration measures, added after all sets are sampled. Other input
            meshes and fields are discarded.

            Sampling is uniform without replacement and deterministic per
            reader seed, epoch, sample index, and stream, independent of access
            order and other point-set sizes. Memory-mapped stores gather only
            selected rows; Zarr uses the full-domain load. Cannot be combined
            with the other subsampling, drop, extra-boundary, or domain-parallel
            options. An omitted interior becomes an empty point cloud.
        domain_parallel : dict, optional
            Optional dict to configure domain-parallel (rank-local)
            reading; see :class:`MeshReader`. Every sub-mesh's two batch
            axes are gated independently and addressable in
            ``placements`` by path: ``interior.points``,
            ``boundaries.<name>.cells``, or ``boundaries.<name>`` for both.
            ``extra_boundaries`` are pinned to replicate by default (they
            exist for whole-geometry queries such as SDF) but an explicit
            ``placements`` entry overrides that.
        device_mesh : torch.distributed.device_mesh.DeviceMesh, optional
            1-D device mesh for domain-parallel reading; required with
            ``domain_parallel``. Constructed and injected at runtime.
        """
        if point_sets is not None and (
            not point_sets
            or subsample_n_points is not None
            or subsample_n_cells is not None
            or interior_n_points_range is not None
            or extra_boundaries
            or drop_interior_cells
            or drop_in_file_boundaries
            or domain_parallel is not None
        ):
            raise ValueError(
                "point_sets must be nonempty and cannot be combined with other reader selections"
            )
        self.point_sets = point_sets
        self._root = Path(path)
        self._pattern = pattern
        self.pin_memory = pin_memory
        self.include_index_in_metadata = include_index_in_metadata
        self.drop_interior_cells = drop_interior_cells
        self.drop_in_file_boundaries = drop_in_file_boundaries
        self.subsample_n_points = subsample_n_points
        self.subsample_n_cells = subsample_n_cells
        if boundary_subsample not in ("both", "cells", "points"):
            raise ValueError(
                "boundary_subsample must be one of 'both', 'cells', 'points'; "
                f"got {boundary_subsample!r}"
            )
        self.boundary_subsample = boundary_subsample
        if interior_n_points_range is not None:
            try:
                lo, hi = (operator.index(n) for n in interior_n_points_range)
                valid = 0 < lo <= hi
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(
                    "interior_n_points_range must be two integers (lo, hi) with "
                    f"0 < lo <= hi, got {interior_n_points_range!r}"
                )
            interior_n_points_range = (lo, hi)
        self.interior_n_points_range = interior_n_points_range
        self._init_common(domain_parallel, device_mesh)
        self._extra_boundaries = extra_boundaries or {}

        if not self._root.exists():
            raise FileNotFoundError(f"Path not found: {self._root}")
        if not self._root.is_dir():
            raise ValueError(f"Path must be a directory: {self._root}")

        # glob.glob instead of Path.glob: the latter re-stats each entry and
        # silently drops entries under Lustre metadata-server load.
        self._paths = sorted(
            Path(p) for p in _glob.glob(str(self._root / pattern), recursive=True)
        )
        if not self._paths:
            raise ValueError(f"No paths matching {pattern!r} found in {self._root}")

    def _boundary_subsample_sizes(self) -> tuple[int | None, int | None]:
        """``(n_cells, n_points)`` to apply to boundaries per ``boundary_subsample``."""
        n_cells = (
            self.subsample_n_cells if self.boundary_subsample != "points" else None
        )
        n_points = (
            self.subsample_n_points if self.boundary_subsample != "cells" else None
        )
        return n_cells, n_points

    def _subsamples(self) -> bool:
        """Whether any subsample (cells, points or an interior range) is set."""
        return (
            self.subsample_n_cells is not None
            or self.subsample_n_points is not None
            or self.interior_n_points_range is not None
        )

    def _interior_n_points(self, generator: torch.Generator | None) -> int | None:
        """Interior point budget for one sample.

        The fixed ``subsample_n_points`` unless ``interior_n_points_range`` is
        set, in which case one count is drawn from ``generator`` before the
        subsample consumes it, so ``(epoch, index)`` fixes both the count and
        the draw.
        """
        if self.interior_n_points_range is None:
            return self.subsample_n_points
        lo, hi = self.interior_n_points_range
        return int(torch.randint(lo, hi + 1, (1,), generator=generator).item())

    def _load_sample(
        self,
        index: int,
        generator: torch.Generator | None = None,
        interior_n_points: int | None = None,
    ) -> DomainMesh:
        """Load a single DomainMesh from disk.

        A zarr store is subsampled during the read, with the ``generator``
        and ``interior_n_points`` that :meth:`__getitem__` drew for this
        sample.
        """
        path = self._paths[index]
        if (path / "zarr.json").exists():
            from physicsnemo.mesh.io import from_zarr

            if self._subsamples():
                # Push the subsample into the read (window reads per
                # sub-mesh); drop flags are honored at read time so skipped
                # data is never fetched. The generator, interior count and
                # sub-mesh order match __getitem__, whose subsample then
                # no-ops.
                root = self._zarr_group(path)
                interior = _zarr_mesh_subsampled(
                    root["interior"],
                    self.subsample_n_cells,
                    interior_n_points,
                    generator,
                    drop_cells=self.drop_interior_cells,
                )
                boundaries = {}
                if not self.drop_in_file_boundaries and "boundaries" in root:
                    bnd_n_cells, bnd_n_points = self._boundary_subsample_sizes()
                    boundaries = {
                        name: _zarr_mesh_subsampled(
                            grp,
                            bnd_n_cells,
                            bnd_n_points,
                            generator,
                        )
                        for name, grp in root["boundaries"].groups()
                    }
                return DomainMesh(
                    interior=interior,
                    boundaries=boundaries,
                    global_data=io_zarr._read_tree(root, "global_data"),
                )
            return from_zarr(path)
        return self._memmap_domain_mesh(path)  # see MeshReader._load_sample

    def __len__(self) -> int:
        return len(self._paths)

    def _load_domain_parallel(self, index: int) -> ShardedProto:
        """Rank-local read of every sub-mesh; one proto for the whole domain.

        Phase A prepares each sub-mesh (subsample decisions, window draws)
        from metadata in the same order as the eager path draws its
        generator; placements are then resolved jointly from the effective
        global counts; phase B reads only this rank's share. Extra boundaries
        are pinned to replicate unless ``placements`` says otherwise.
        """
        path = self._paths[index]
        generator = self._index_generator(index)
        if self.interior_n_points_range is not None:
            # Every rank must draw the same count.
            _require_seed_for_domain_parallel(generator)
        # Drawn before any window, in the same order as the eager path.
        interior_n_points = (
            self._interior_n_points(generator) if self._subsamples() else None
        )
        sub_kw = dict(
            n_cells_sub=self.subsample_n_cells,
            n_points_sub=self.subsample_n_points,
            generator=generator,
        )
        interior_kw = {**sub_kw, "n_points_sub": interior_n_points}

        prepared: dict[str, _PreparedSubmesh] = {}
        if (path / "zarr.json").exists():
            root = self._zarr_group(path)
            prepared["interior"] = _prepare_submesh(
                root["interior"], drop_cells=self.drop_interior_cells, **interior_kw
            )
            if not self.drop_in_file_boundaries and "boundaries" in root:
                for name, grp in root["boundaries"].groups():
                    prepared[f"boundaries.{name}"] = _prepare_submesh(grp, **sub_kw)
            global_data = io_zarr._read_tree(root, "global_data")
        else:
            # Through ``_load_sample`` (a lazy memmap load) so subclass hooks
            # that enrich the sample apply under domain-parallel reading too.
            domain = self._load_sample(index)
            prepared["interior"] = _prepare_submesh(
                domain.interior, drop_cells=self.drop_interior_cells, **interior_kw
            )
            if not self.drop_in_file_boundaries:
                for name in domain.boundary_names:
                    prepared[f"boundaries.{name}"] = _prepare_submesh(
                        domain.boundaries[name], **sub_kw
                    )
            global_data = domain.global_data

        # Extra boundaries: full resolution, never subsampled, replicate by
        # default -- they exist for whole-geometry queries (e.g. SDF).
        pinned: dict[str, PlacementName] = {}
        for name, mesh in self._load_extra_boundary_meshes(index).items():
            prepared[f"boundaries.{name}"] = _PreparedSubmesh(
                src=mesh, n_points=mesh.n_points, n_cells=mesh.n_cells
            )
            pinned[f"boundaries.{name}"] = "replicate"

        device_mesh = self._domain_parallel.device_mesh
        decisions = resolve_mesh_placements(
            {p: (prep.n_points, prep.n_cells) for p, prep in prepared.items()},
            self._domain_parallel,
            pinned=pinned,
        )

        sharded: ShardedMap = {}
        boundaries: dict[str, TensorDict] = {}
        interior = None
        for p, prep in prepared.items():
            shard_points, shard_cells = decisions[p]
            prefix = tuple(p.split("."))
            td, sub = _read_prepared(
                prep, shard_points, shard_cells, device_mesh, prefix
            )
            sharded.update(sub)
            if p == "interior":
                interior = td
            else:
                boundaries[prefix[1]] = td

        tensors = TensorDict(
            {
                "interior": interior,
                "boundaries": TensorDict(boundaries, batch_size=[]),
                # Nesting-aware: global_data may hold sub-TensorDicts.
                "global_data": _read_leaves(global_data),
            },
            batch_size=[],
        )
        return ShardedProto(
            tensors=tensors,
            sharded=sharded,
            device_mesh=device_mesh,
            kind="domain_mesh",
        )

    def __getitem__(self, index: int) -> tuple[DomainMesh, dict[str, Any]]:
        if self._domain_parallel is not None:
            proto = self._load_domain_parallel(index)
            metadata: dict[str, Any] = {
                "source_path": str(self._paths[index]),
                "boundary_names": sorted(proto.tensors["boundaries"].keys()),
            }
            if self.include_index_in_metadata:
                metadata["index"] = index
            return (proto.pin_memory() if self.pin_memory else proto), metadata

        subsample = self._subsamples()
        # One generator and one interior count per sample, shared with the
        # zarr read in _load_sample, so an unseeded range is drawn only once.
        generator = self._index_generator(index) if subsample else None
        interior_n_points = self._interior_n_points(generator) if subsample else None
        dm = self._load_sample(index, generator, interior_n_points)

        if self.point_sets is not None:
            dm = _sample_point_sets(
                dm,
                self.point_sets,
                seed=self._seed_base or 0,
                epoch=self._epoch,
                index=index,
            )

        # Trim unused data before subsample/pin. Both references are lazy (no
        # memmap materialization here):
        #  - drop_interior_cells: turn the interior into a point cloud so its
        #    point subsample takes the cheap contiguous-block path instead of a
        #    full slice_points remap + scattered reads.
        #  - drop_in_file_boundaries: skip the in-file boundaries entirely so we
        #    don't subsample (an expensive, GIL-held slice_points remap that
        #    starves worker-thread overlap) or pin a surface the model ignores.
        if (self.drop_interior_cells and dm.interior.n_cells > 0) or (
            self.drop_in_file_boundaries and len(dm.boundary_names) > 0
        ):
            interior = dm.interior
            if self.drop_interior_cells and interior.n_cells > 0:
                interior = Mesh(
                    points=interior.points,
                    point_data=interior.point_data,
                    global_data=interior.global_data,
                )
            boundaries = {} if self.drop_in_file_boundaries else dm.boundaries
            dm = DomainMesh(
                interior=interior,
                boundaries=boundaries,
                global_data=dm.global_data,
            )

        if subsample:
            interior = _subsample_mesh(
                dm.interior,
                n_cells=self.subsample_n_cells,
                n_points=interior_n_points,
                generator=generator,
            )
            bnd_n_cells, bnd_n_points = self._boundary_subsample_sizes()
            boundaries = {
                name: _subsample_mesh(
                    dm.boundaries[name],
                    n_cells=bnd_n_cells,
                    n_points=bnd_n_points,
                    generator=generator,
                )
                for name in dm.boundary_names
            }
            dm = DomainMesh(
                interior=interior,
                boundaries=boundaries,
                global_data=dm.global_data,
            )

        # Load extra boundary meshes (full resolution, no subsampling).
        extra_names: set[str] = set()
        if self._extra_boundaries:
            extra_names = set(self._extra_boundaries.keys())
            dm = self._load_extra_boundaries(dm, index)

        metadata: dict[str, Any] = {
            "source_path": str(self._paths[index]),
            "boundary_names": dm.boundary_names,
        }
        if self.include_index_in_metadata:
            metadata["index"] = index

        if self.pin_memory:
            dm = dm.pin_memory()
        else:
            cached_dm = self._memmap_handles.get(self._paths[index])
            if isinstance(cached_dm, DomainMesh) and dm is cached_dm:
                dm = dm.clone()
            elif isinstance(cached_dm, DomainMesh) or extra_names:
                cached_interior = (
                    cached_dm.interior if isinstance(cached_dm, DomainMesh) else None
                )
                cached_bnds = (
                    cached_dm.boundaries if isinstance(cached_dm, DomainMesh) else {}
                )
                interior = _clone_mesh_if_aliased(dm.interior, cached_interior)
                boundaries = {}
                for name in dm.boundary_names:
                    bnd = dm.boundaries[name]
                    if name in extra_names:
                        # Extra boundaries loaded from memmap are cached in
                        # ``_memmap_handles``; clone so caller edits cannot
                        # mutate the cached handle.
                        if any(bnd is h for h in self._memmap_handles.values()):
                            bnd = bnd.clone()
                    elif name in cached_bnds:
                        bnd = _clone_mesh_if_aliased(bnd, cached_bnds[name])
                    boundaries[name] = bnd
                global_data = (
                    dm.global_data.clone()
                    if isinstance(cached_dm, DomainMesh)
                    and dm.global_data is cached_dm.global_data
                    else dm.global_data
                )
                dm = DomainMesh(
                    interior=interior,
                    boundaries=boundaries,
                    global_data=global_data,
                )

        return dm, metadata

    def _load_extra_boundaries(self, dm: DomainMesh, index: int) -> DomainMesh:
        """Attach the sibling meshes from :meth:`_load_extra_boundary_meshes`."""
        return DomainMesh(
            interior=dm.interior,
            boundaries={
                **dict(dm.boundaries),
                **self._load_extra_boundary_meshes(index),
            },
            global_data=dm.global_data,
        )

    def _load_extra_boundary_meshes(self, index: int) -> dict[str, Mesh]:
        """Find and load sibling meshes configured as extra boundaries.

        Extra boundaries are loaded at full resolution (no subsampling)
        so they are suitable for geometric queries like SDF computation.
        """
        case_dir = Path(self._paths[index]).parent
        new_boundaries: dict[str, Mesh] = {}

        for bnd_name, bnd_cfg in self._extra_boundaries.items():
            glob_pattern = bnd_cfg["pattern"]
            matches = sorted(case_dir.glob(glob_pattern))
            if not matches:
                raise FileNotFoundError(
                    f"No mesh matching {glob_pattern!r} found in "
                    f"{case_dir} for extra boundary {bnd_name!r}"
                )
            if len(matches) > 1:
                logger.warning(
                    "Multiple meshes found for extra boundary %r in %s "
                    "matching %r; using %s",
                    bnd_name,
                    case_dir,
                    glob_pattern,
                    matches[0],
                )
            if (matches[0] / "zarr.json").exists():
                from physicsnemo.mesh.io import from_zarr

                new_boundaries[bnd_name] = from_zarr(matches[0])
            else:
                new_boundaries[bnd_name] = self._memmap_mesh(matches[0])

        return new_boundaries

    def __iter__(self) -> Iterator[tuple[DomainMesh, dict[str, Any]]]:
        for i in range(len(self)):
            try:
                yield self[i]
            except Exception as e:
                logger.error("Sample %s failed: %s", i, e)
                raise RuntimeError(f"Sample {i} failed: {e}") from e

    def __repr__(self) -> str:
        return f"DomainMeshReader(path={self._root!r}, len={len(self)})"
