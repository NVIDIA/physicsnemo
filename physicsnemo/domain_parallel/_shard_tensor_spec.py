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

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor._dtensor_spec import (
    DTensorSpec,
    TensorMeta,
)
from torch.distributed.tensor.placement_types import (
    Placement,
    Shard,
)


def _is_symbolic(spec: "ShardTensorSpec") -> bool:
    r"""Whether the spec's global shape or stride holds a SymInt."""
    meta = spec.tensor_meta
    return meta is not None and any(
        type(d) is not int for d in (*meta.shape, *meta.stride)
    )


def _same_dims(a, b) -> bool:
    r"""Equal dims without SymInt arithmetic: ints by value, SymInts by identity."""
    return len(a) == len(b) and all(
        x is y or (type(x) is int and type(y) is int and x == y) for x, y in zip(a, b)
    )


@dataclass(kw_only=True)
class ShardTensorSpec(DTensorSpec):
    r"""A distributed tensor specification that tracks sharding information.

    This class extends ``DTensorSpec`` to include information about global
    placements of shards. This is useful when the tensor is distributed in
    an uneven or unexpected way.

    Placement metadata describes the local data's current semantic state.
    In particular, ``Partial`` means the local tensor is an additive
    contribution with a pending collective reduction. Fully reduced data must
    use ``Replicate``; ``Partial`` is never a layout-only label, including for
    gradients.

    Attributes
    ----------
    _local_shape : Optional[torch.Size]
        The shape of the local shard of the tensor.
    _sharding_shapes : Optional[dict[int, Tuple[Tuple[int, ...], ...]]]
        Mapping from mesh dimension to shard shapes. Keys are mesh dimensions,
        values are tuples of plain int tuples representing shard shapes along
        that dimension. Shard shapes are only tracked along the sharded
        dimensions, not replicated dimensions.

        Storage type note: we deliberately use plain ``tuple[int, ...]``
        rather than ``torch.Size`` here. ``torch.Size`` is special-cased by
        PyTorch's symbolic shape machinery: when a ``ShardTensor`` is
        fakeified by dynamo, any ``torch.Size`` stored in this dict has its
        contained ints converted into unbacked ``SymInt``s. Those SymInts
        then orphan whenever an op's output drops or filters
        ``_sharding_shapes`` (e.g. Partial-only outputs from reductions),
        producing ``PendingUnbackedSymbolNotFound`` errors during AOT
        tracing. Plain Python int tuples don't trigger this path.
    """

    _local_shape: torch.Size | None = field(default_factory=lambda: None)
    # This dict is a mapping from the mesh dimension to the shard shapes, _not_ the tensor index
    _sharding_shapes: dict[int, tuple[tuple[int, ...], ...]] | None = field(
        default_factory=lambda: None
    )

    def _hash_impl(self) -> int:
        r"""Implement hashing for the spec including sharding information.

        Based on ``DTensor`` hash spec but explicitly including shard size
        information.

        Returns
        -------
        int
            Hash value incorporating mesh, placements, tensor metadata, and
            sharding shapes.
        """

        hash_items = []
        hash_items.append(self.mesh)
        hash_items.append(self.placements)

        if self.tensor_meta is not None:
            hash_items.append(self.tensor_meta.shape)
            hash_items.append(self.tensor_meta.stride)
            hash_items.append(self.tensor_meta.dtype)
        if self._sharding_shapes is not None:
            hash_items.append(tuple(sorted(self._sharding_shapes.items())))
        try:
            return hash(tuple(hash_items))
        except TypeError:
            # Symbolic (SymInt) shapes under torch.compile are unhashable;
            # collisions are allowed and __eq__ still discriminates.
            return hash((self.mesh, self.placements))

    def __setattr__(self, attr: str, value) -> None:
        r"""Invalidate the cached hash when the sharding shapes change.

        ``DTensorSpec.__setattr__`` resets ``_hash`` for the fields it hashes;
        ``_sharding_shapes`` is hashed here as well and is populated lazily,
        so it needs the same treatment or a spec hashed before population
        keeps a stale hash.
        """
        super().__setattr__(attr, value)
        if attr == "_sharding_shapes" and hasattr(self, "_hash"):
            self._hash = None

    def __hash__(self) -> int:
        r"""Compute the hash lazily.

        Just like the parent class, the hash is computed lazily and cached.
        See ``torch.distributed.tensor._dtensor_spec.py`` for more information.

        Returns
        -------
        int
            The hash value for this spec.
        """
        if self._hash is None:
            self._hash = self._hash_impl()
        return self._hash

    def _stable_hash(self) -> str:
        r"""Return a cross-process stable hash of this spec.

        Extends ``DTensorSpec._stable_hash`` with ``_sharding_shapes`` and
        ``_local_shape`` so different uneven layouts do not collide.
        ``_local_shape`` matters when ``_sharding_shapes`` is ``None``: the
        spec then carries nothing else that distinguishes this rank's slice
        of an uneven layout from an even chunking of the same global shape.
        PyTorch versions before 2.12 use the same metadata in a local
        fallback. Consumed by the AOT autograd cache through
        ``ShardTensor._stable_hash_for_caching``.

        Returns
        -------
        str
            Deterministic hex digest identifying this spec.
        """
        sharding_shapes = (
            None
            if self._sharding_shapes is None
            else tuple(sorted(self._sharding_shapes.items()))
        )
        local_shape = None if self._local_shape is None else tuple(self._local_shape)
        if torch.__version__ >= (2, 12):
            stable_key = (super()._stable_hash(), sharding_shapes, local_shape)
        else:
            mesh = self.mesh.mesh
            stable_key = (
                self.mesh.device_type,
                tuple(mesh.shape),
                tuple(mesh.flatten().tolist()),
                self.mesh.mesh_dim_names,
                self.placements,
                self.shard_order,
                self.tensor_meta,
                sharding_shapes,
                local_shape,
            )
        return hashlib.blake2b(repr(stable_key).encode(), digest_size=16).hexdigest()

    def sharding_shapes(
        self, mesh_dim: int | None = None
    ) -> dict[int, tuple[tuple[int, ...], ...]] | tuple[tuple[int, ...], ...]:
        r"""Get the shapes of shards along specified mesh dimensions.

        Parameters
        ----------
        mesh_dim : Optional[int], optional
            If provided, return shapes only for this mesh dimension.

        Returns
        -------
        Union[Dict[int, Tuple[Tuple[int, ...], ...]], Tuple[Tuple[int, ...], ...]]
            Dictionary of shard shapes by mesh dim if ``mesh_dim`` is ``None``,
            or tuple of shapes for the specific mesh dimension.
        """
        if self._sharding_shapes is None:
            if mesh_dim is None:
                shard_shapes_by_dim, global_shape = _all_gather_shard_shapes(
                    self._local_shape, self.placements, self.mesh
                )
                self._sharding_shapes = shard_shapes_by_dim
                self.tensor_meta = self.tensor_meta._replace(shape=global_shape)
            else:
                return _gather_shard_shapes_for_dim(
                    self._local_shape,
                    mesh_dim,
                    self.mesh.get_group(mesh_dim),
                    do_checks=False,
                )
        if mesh_dim is not None:
            if mesh_dim in self._sharding_shapes:
                return self._sharding_shapes[mesh_dim]
        return self._sharding_shapes

    def __eq__(self, other: object) -> bool:
        r"""Check if two ShardTensorSpecs are equal.

        Parameters
        ----------
        other : object
            The other object to compare to.

        Returns
        -------
        bool
            ``True`` if the specs are equal, ``False`` otherwise.
        """
        if not isinstance(other, ShardTensorSpec):
            return False
        if _is_symbolic(self) or _is_symbolic(other):
            # Symbolic shapes hash by (mesh, placements) only, so collisions
            # with specs from other traces reach here: never compare SymInts
            # (that records guards or fails across traces). Same objects or
            # equal ints only; anything else is a cache miss, not an error.
            if self is other:
                return True
            a, b = self.tensor_meta, other.tensor_meta
            if (
                self.mesh != other.mesh
                or self.placements != other.placements
                or (a is None) != (b is None)
            ):
                return False
            if a is not None and not (
                a.dtype == b.dtype
                and _same_dims(a.shape, b.shape)
                and _same_dims(a.stride, b.stride)
            ):
                return False
            sa, sb = self._sharding_shapes, other._sharding_shapes
            if sa is None or sb is None:
                return sa is sb
            return sa.keys() == sb.keys() and all(
                len(sa[k]) == len(sb[k])
                and all(_same_dims(x, y) for x, y in zip(sa[k], sb[k]))
                for k in sa
            )
        if not super().__eq__(other):
            return False
        if self._sharding_shapes != other._sharding_shapes:
            return False
        return True

    @property
    def local_shape(self) -> torch.Size:
        r"""Get the shape of the local shard.

        Returns
        -------
        torch.Size
            Shape of local tensor shard.

        Raises
        ------
        RuntimeError
            If local shape has not been set.
        """
        if self._local_shape is None:
            raise Exception("Missing local shape!")
        return self._local_shape

    @local_shape.setter
    def local_shape(self, value: torch.Size) -> None:
        r"""Set the local shard shape.

        Parameters
        ----------
        value : torch.Size
            Shape to set for local shard.

        Raises
        ------
        TypeError
            If value is not a ``torch.Size``.
        """
        if not isinstance(value, torch.Size):
            raise TypeError("Local shape must be instance of torch.Size")
        self._local_shape = value

    def offsets(self, mesh_dim: int | None = None) -> tuple[int, ...] | int:
        r"""Calculate offsets for the local shard within the global tensor.

        Returns the effective offset of this tensor along sharded dimensions,
        as if it was all collected into one device and you wanted to slice it
        to recover the local slice.

        Parameters
        ----------
        mesh_dim : Optional[int], optional
            If provided, return offset only for this mesh dimension.

        Returns
        -------
        Union[Tuple[int, ...], int]
            Tuple of offsets for each mesh dimension, or single offset if
            ``mesh_dim`` is specified.
        """
        offsets = []
        for loop_mesh_dim in range(self.mesh.ndim):
            coord = self.mesh.get_coordinate()[loop_mesh_dim]
            placement = self.placements[loop_mesh_dim]
            # If the placement is not shard, offset is 0:
            if isinstance(placement, Shard):
                shards = self._sharding_shapes[loop_mesh_dim]
                tensor_dim = placement.dim
                o = sum([s[tensor_dim] for s in shards[:coord]])
                offsets.append(o)
            else:
                offsets.append(0)

        if mesh_dim is not None:
            return offsets[mesh_dim]

        return tuple(offsets)  # Fixed: Return tuple instead of list


def _stride_from_contiguous_shape_C_style(shape: tuple[int, ...]) -> tuple[int, ...]:
    r"""Compute strides from a tensor shape assuming contiguous C-style layout.

    Parameters
    ----------
    shape : Tuple[int, ...]
        Input shape as tuple or ``torch.Size``.

    Returns
    -------
    Tuple[int, ...]
        Tuple of strides of same length as input.
    """

    # For scalars, stride is empty:
    if len(shape) == 0:
        return ()

    # Implicitly, assume sharding only happens over specified placements
    # To compute strides, we make the assumption that the tensors are in the "C" style layout (default)
    # So, all strides at the deepest level are 1.
    stride = [
        1,
    ]
    for axis_len in reversed(shape[1:]):
        next_stride = stride[-1] * axis_len
        stride.append(next_stride)

    stride = tuple(reversed(stride))
    return stride


def _gather_shard_shapes_for_dim(
    local_shape: torch.Size | torch.Tensor,
    tensor_dim: int,
    local_group: dist.ProcessGroup,
    do_checks: bool = False,
) -> tuple[torch.Size, ...]:
    r"""Gather tensor shapes from all ranks in a process group for a given dimension.

    This function collects the shapes of tensor shards from all ranks in a
    process group and performs optional validation checks on the gathered
    shapes. Uses NCCL, which requires two-way transfers between host and device.

    Parameters
    ----------
    local_shape : Union[torch.Size, torch.Tensor]
        Shape of the local tensor shard, either as ``torch.Size`` or tensor.
    tensor_dim : int
        The tensor dimension being sharded.
    local_group : dist.ProcessGroup
        Process group to gather shapes from.
    do_checks : bool, default=False
        Whether to validate shape consistency across ranks.

    Returns
    -------
    Tuple[torch.Size, ...]
        Tuple of ``torch.Size`` objects containing gathered shapes from all ranks.

    Raises
    ------
    ValueError
        If shape validation fails when ``do_checks=True``:

        - Ranks have different tensor dimensions.
        - Non-sharded dimensions don't match across ranks.
    """
    local_size = dist.get_world_size(group=local_group)

    # Collectives run on the process group's backend device: CUDA when
    # available, otherwise CPU (gloo) -- so CPU-only single-process use of
    # ``sharding_shapes="infer"`` works too.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if isinstance(local_shape, torch.Tensor):
        shape = local_shape
    else:
        shape = torch.tensor(local_shape, device="cpu", pin_memory=(device == "cuda"))

    local_shape = shape.to(device=device, non_blocking=True)

    all_shapes = [
        torch.zeros_like(local_shape, device=device) for _ in range(local_size)
    ]

    dist.all_gather(all_shapes, local_shape, group=local_group)

    all_shapes = [tuple(s.cpu().tolist()) for s in all_shapes]

    if do_checks:
        # Check that all shapes are the same rank
        if not all(len(local_shape) == len(all_s) for all_s in all_shapes):
            raise ValueError(
                "Rank mismatch detected when attempting to infer shapes and sizes"
            )

        # Every dimension must be equal for this list, along the sharded axis
        for d in range(len(local_shape)):
            if d == tensor_dim:
                continue  # skip the sharded dimension
            if not all([local_shape[d] == all_s[d] for all_s in all_shapes]):
                raise ValueError(
                    f"Dimension mismatch detected at non-sharded dimension {d}. "
                    "All local shapes must match except along sharded dimension."
                )

    return tuple(all_shapes)


def _all_gather_shard_shapes(
    local_shape: torch.Size,
    placements: tuple[Placement, ...],
    target_mesh: DeviceMesh,
    do_checks: bool = False,
) -> tuple[dict[int, tuple[tuple[int, ...], ...]], tuple[int, ...]]:
    r"""Gather shard shapes from all ranks across all sharded mesh dimensions.

    Parameters
    ----------
    local_shape : torch.Size
        Shape of the local tensor shard.
    placements : Tuple[Placement, ...]
        Tuple of placement specifications for each mesh dimension.
    target_mesh : DeviceMesh
        Device mesh containing process groups.
    do_checks : bool, default=False
        Whether to validate shape consistency across ranks.

    Returns
    -------
    Tuple[Dict[int, Tuple[Tuple[int, ...], ...]], Tuple[int, ...]]
        Tuple containing:

        - Dictionary mapping mesh dimensions to tuples of shard shapes.
        - The inferred global shape as a tuple.
    """
    shard_shapes_by_dim = {}
    global_shape = [s for s in local_shape]
    # We start by assuming the global shape is the local shape and fix it on sharded axes
    for mesh_axis, placement in enumerate(placements):
        if isinstance(placement, Shard):
            tensor_dim = placement.dim
            local_group = target_mesh.get_group(mesh_axis)

            shard_shapes_for_dim = _gather_shard_shapes_for_dim(
                local_shape, tensor_dim, local_group, do_checks
            )
            local_meta = tuple(
                # torch.Size(tuple(s)) for s in zip(all_shapes)
                shard_shapes_for_dim
            )

            shard_shapes_by_dim[mesh_axis] = local_meta

            # To infer the global shape _for this axis_,
            # we have to loop over each axis in the rank list
            # To check what placement is there.
            # This assumes full sharding:
            global_shape[tensor_dim] = sum([all_s[tensor_dim] for all_s in local_meta])

    return shard_shapes_by_dim, tuple(global_shape)


def compute_sharding_shapes_from_chunking_global_shape(
    mesh: DeviceMesh,
    placements: tuple[Placement, ...],
    global_shape: tuple[int, ...],
) -> dict[int, list[tuple[int, ...]]]:
    r"""Compute shard sizes for each mesh dimension based on global shape.

    For each sharded dimension in the mesh, computes the chunk sizes that
    would result from evenly dividing the global tensor shape. Returns a
    mapping from mesh dimensions to lists of plain int tuples representing
    the shape of each shard.

    Parameters
    ----------
    mesh : DeviceMesh
        Device mesh defining the process topology.
    placements : Tuple[Placement, ...]
        Tuple of placement specifications for each mesh dimension.
    global_shape : Tuple[int, ...]
        Global shape of the full tensor before sharding.

    Returns
    -------
    Dict[int, List[Tuple[int, ...]]]
        Dictionary mapping mesh dimensions to lists of plain int tuples
        representing shard shapes for that dimension.

    Raises
    ------
    ValueError
        If placements length doesn't match mesh dimensions.
    """
    if len(placements) != mesh.ndim:
        raise ValueError("Number of placements must match mesh dimensions")

    # Compute the full per-rank chunk-size lists for each sharded mesh dim
    # (the same on every rank, derived purely from the global shape +
    # mesh size via ceil-sized chunking, including empty ranks).
    chunk_sizes_per_dim: dict[int, list[int]] = {}
    for m in range(mesh.ndim):
        if isinstance(placements[m], Shard):
            input_dim = global_shape[placements[m].dim]
            # DTensor uses ceil-sized torch.chunk shards, including trailing
            # empty ranks when torch.chunk returns fewer pieces. The general
            # compute_split_shapes helper avoids empty ranks by switching to
            # floor-sized chunks, which is a different layout in that case.
            mesh_size = mesh.size(m)
            chunk_size = (input_dim + mesh_size - 1) // mesh_size
            chunk_sizes_per_dim[m] = [
                max(0, min(chunk_size, input_dim - rank * chunk_size))
                for rank in range(mesh_size)
            ]

    # This rank's chunk for each sharded mesh dim. Used to fill in tensor
    # dims sharded along *other* mesh dims when constructing a given mesh
    # dim's per-rank shape list.
    this_rank_chunks: dict[int, int] = {
        m: chunks[mesh.get_local_rank(m)] for m, chunks in chunk_sizes_per_dim.items()
    }

    # For each sharded mesh dim ``m``, build a list of length ``mesh.size(m)``
    # where entry ``r`` is the local shape that rank ``r`` (along mesh_dim
    # ``m``) holds. Along tensor dim ``placements[m].dim`` the value is
    # rank ``r``'s chunk (varies). Along tensor dims sharded by *other*
    # mesh dims, we use this rank's coordinate -- matching the historical
    # multi-dim semantics where ``_sharding_shapes[mesh_dim][r]`` is the
    # rank-``r``-on-mesh-dim-``m`` cross-section through this rank's
    # coordinates on every other mesh dim.
    sharding_shapes: dict[int, list[tuple[int, ...]]] = {}
    for m, chunks in chunk_sizes_per_dim.items():
        shape_list: list[tuple[int, ...]] = []
        for r, rank_chunk in enumerate(chunks):
            shape = list(global_shape)
            shape[placements[m].dim] = rank_chunk
            for other_m, other_chunk in this_rank_chunks.items():
                if other_m == m:
                    continue
                shape[placements[other_m].dim] = other_chunk
            # Plain int tuple (not torch.Size) -- see field docstring.
            shape_list.append(tuple(shape))
        sharding_shapes[m] = shape_list

    return sharding_shapes


def _infer_shard_tensor_spec_from_local_chunks(
    local_chunk: torch.Tensor,
    target_mesh: DeviceMesh,
    placements: tuple[Placement, ...],
    sharding_shapes: str | dict[int, list[tuple[int, ...]]] = "chunk",
    global_shape: tuple[int, ...] | None = None,
) -> ShardTensorSpec:
    r"""Build a ShardTensorSpec from local sizes, target mesh, and placements.

    Performs checks that all local tensors are compatible with the
    specified sharding configuration.

    Parameters
    ----------
    local_chunk : torch.Tensor
        Local tensor to be used as a shard of a global tensor.
    target_mesh : DeviceMesh
        Device mesh object to build this ShardTensor on.
    placements : Tuple[Placement, ...]
        Specified placements of this tensor.
    sharding_shapes : Union[str, Dict[int, List[Tuple[int, ...]]]], default="chunk"
        Controls how shard tensor spec is generated:

        - ``"chunk"``: Use ``torch.chunk`` shapes to infer shapes from
          global shape (no communication). Requires ``global_shape``.
        - ``"infer"``: Use collective communication to infer shapes from
          mesh neighbors.
        - Manual dict mapping mesh dim to list of shard shapes: Use
          provided shapes directly.
    global_shape : Optional[Tuple[int, ...]], optional
        Global shape of the tensor. Required if ``sharding_shapes="chunk"``.

    Returns
    -------
    ShardTensorSpec
        Specification to be used in creating a ShardTensor. Key feature
        of this spec is that each ShardTensor knows the shape and size of
        other shards, and can compute global offsets and reductions properly.

    Raises
    ------
    ValueError
        If ``sharding_shapes`` is an invalid string, if ``"chunk"`` is used
        without ``global_shape``, if placements length doesn't match mesh
        dimensions, or if inferred shapes don't match local tensor shape.
    """
    # Sharding_shapes, if a string, must be one of "chunk" "infer"
    if isinstance(sharding_shapes, str) and sharding_shapes not in [
        "chunk",
        "infer",
    ]:
        raise ValueError(
            "If sharding_shapes is a string, it must be one of: 'chunk', 'infer'"
        )

    # if sharding_shapes is a chunk, global_shape must be provided
    if sharding_shapes == "chunk" and global_shape is None:
        raise ValueError("If sharding_shapes is 'chunk', global_shape must be provided")

    # Check if sharding_shapes is an empty dict
    if isinstance(sharding_shapes, dict) and not sharding_shapes:
        # Raise an error only if the placements contains a shard:
        if any(isinstance(placement, Shard) for placement in placements):
            raise ValueError("sharding_shapes as a dict cannot be empty")

    # Need to infer the placements on each dimension of the mesh.
    if len(placements) != target_mesh.ndim:
        raise ValueError("Mesh dimension must match placements length")
    # If sharding_shapes is chunk, compute the chunk sizes from the global shape
    if isinstance(sharding_shapes, str):
        if sharding_shapes == "chunk":
            # This is communication-free.  It's the path from a properly-formated DTensorSpec.
            shard_shapes_by_dim = compute_sharding_shapes_from_chunking_global_shape(
                target_mesh,
                placements,
                list(global_shape),
            )
            # Basic sanity check, make sure the inferred shape matches the
            # local shape on the first sharded mesh dimension
            mesh_rank = None
            for mesh_dim, p in enumerate(placements):
                if isinstance(p, Shard):
                    mesh_rank = target_mesh.get_coordinate()[mesh_dim]
                    break

            if mesh_rank is not None:
                inferred_local_shape = shard_shapes_by_dim[mesh_dim][mesh_rank]
                if inferred_local_shape != local_chunk.shape:
                    raise ValueError(
                        f"Rank {dist.get_rank()} expected local shape {inferred_local_shape} does not match tensor's local shape {local_chunk.shape}"
                    )

        if sharding_shapes == "infer":
            # When unsure, this is a good option.
            shard_shapes_by_dim, global_shape = _all_gather_shard_shapes(
                local_chunk.shape,
                placements,
                target_mesh,
            )
    else:
        # We have been passed sharding shapes manually (yay!  best performance)
        # so infer the global shape from them
        global_shape = list(local_chunk.shape)
        for i in range(target_mesh.ndim):
            if isinstance(placements[i], Shard):
                # Sum the sides for this axis:
                tensor_dim = placements[i].dim
                global_shape[tensor_dim] = sum(
                    [s[tensor_dim] for s in sharding_shapes[i]]
                )

        shard_shapes_by_dim = sharding_shapes

    stride = _stride_from_contiguous_shape_C_style(global_shape)

    # # Finally, build a tensor spec to return:
    global_meta = TensorMeta(
        shape=tuple(global_shape), stride=stride, dtype=local_chunk.dtype
    )

    # Normalize inner shapes to plain int tuples (never torch.Size) -- see the
    # ``ShardTensorSpec._sharding_shapes`` field docstring for the dynamo /
    # fakeification rationale.
    sharding_shapes = {
        dim: tuple(tuple(inner) for inner in shapes)
        for dim, shapes in shard_shapes_by_dim.items()
    }
    return ShardTensorSpec(
        mesh=target_mesh,
        placements=placements,
        tensor_meta=global_meta,
        _local_shape=local_chunk.shape,
        _sharding_shapes=sharding_shapes,
    )


def validate_aligned_sharding(specs, op_name: str) -> None:
    r"""Reject operand specs whose uneven shard boundaries are misaligned.

    The unified alignment check for multi-operand ops: used by the core
    DTensor-fallback paths in ``shard_tensor.py`` and available to custom
    op handlers (``custom_ops`` / ``shard_utils``) that pair local tensors
    themselves.

    With uneven sharding, two ShardTensors can share a global shape and a
    placement tuple while assigning DIFFERENT global rows to each rank;
    local execution then pairs unrelated rows and silently returns wrong
    values (zero-size shards even defeat the local shape check, since a
    size-1 dim broadcasts against a size-0 dim). See issue #1943.

    The raise is reserved for the pathological case: EVERYTHING else about
    the layout agrees -- same mesh, same tensor rank, same placements tuple,
    and same global extent on every sharded tensor dim -- yet the per-rank
    boundary partition differs. Any other disagreement (different meshes,
    ranks, placements, or global extents) is a different-layout situation
    with its own error paths (redistribution, broadcasting shape checks) and
    is deliberately left alone.

    Specs without cached shard shapes are skipped -- this check is pure
    metadata and must never trigger the lazy collective inference in
    ``sharding_shapes()`` -- as are plain ``DTensorSpec`` objects (their
    boundaries are implicitly even). The check is identical on every rank,
    so the raise can never desynchronize a collective.

    Parameters
    ----------
    specs : Sequence
        Operand specs; ``ShardTensorSpec`` entries are compared, anything
        without cached ``_sharding_shapes`` is tolerated and skipped.
    op_name : str
        Operation name for the error message.

    Raises
    ------
    RuntimeError
        If two specs agree on mesh, rank, placements, and sharded-dim
        global extents but split those extents differently across ranks.
    """
    if len(specs) < 2:
        return

    # Boundaries are only comparable between specs whose layout otherwise
    # agrees: same mesh, tensor rank, placements, and sharded-dim extents.
    # The first spec seen for a layout sets the reference partition
    # (setdefault); later specs must match it.
    reference: dict = {}
    for spec in specs:
        placements = tuple(spec.placements)
        sharded = tuple(
            (mesh_dim, p.dim) for mesh_dim, p in enumerate(placements) if p.is_shard()
        )
        if not sharded:
            continue
        cached = getattr(spec, "_sharding_shapes", None) or {}
        shape = tuple(spec.tensor_meta.shape)
        if any(type(d) is not int for d in shape):
            continue  # symbolic shapes: boundaries can't be compared here
        key = (spec.mesh, len(shape), placements, tuple(shape[d] for _, d in sharded))
        known = reference.setdefault(key, {})
        for mesh_dim, tensor_dim in sharded:
            if mesh_dim not in cached:
                continue  # boundaries not cached; comparing would need comms
            sizes = tuple(s[tensor_dim] for s in cached[mesh_dim])
            ref_sizes = known.setdefault(mesh_dim, sizes)
            if ref_sizes != sizes:
                raise RuntimeError(
                    f"{op_name} on ShardTensor operands with misaligned uneven "
                    f"shard boundaries: the specs agree on mesh, placements, "
                    f"and global shape, but mesh dim {mesh_dim} splits tensor "
                    f"dim {tensor_dim} as {ref_sizes} on one operand and "
                    f"{sizes} on another. Local execution would pair "
                    "unrelated elements; gather or reshard first."
                )
