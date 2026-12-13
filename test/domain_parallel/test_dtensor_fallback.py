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

r"""Fallback and flatten preserve data when local boundaries differ from chunking."""

import warnings
from unittest.mock import patch

import pytest
import torch
from torch.distributed.tensor.placement_types import Replicate, Shard

from physicsnemo.distributed import DistributedManager
from physicsnemo.domain_parallel import ShardTensor

pytestmark = [pytest.mark.multigpu_static, pytest.mark.timeout(120)]


def _shard(full, mesh, rows=None, requires_grad=False):
    """Build a tensor and retain its leaf for local-gradient comparisons."""
    rank = mesh.get_local_rank(0)
    placements = (Shard(0),) + (Replicate(),) * (mesh.ndim - 1)
    if rows is None:
        chunks = torch.chunk(full, mesh.size(0))
        rows = [len(chunk) for chunk in chunks]
        rows += [0] * (mesh.size(0) - len(rows))
    offset = sum(rows[:rank])
    local = full[offset : offset + rows[rank]].clone().requires_grad_(requires_grad)
    shapes = {0: [(r, *full.shape[1:]) for r in rows]}
    return ShardTensor.from_local(local, mesh, placements, shapes), local


def _full(tensor):
    return tensor.full_tensor() if isinstance(tensor, ShardTensor) else tensor


@pytest.mark.parametrize("aten", [False, True])
def test_expand_reshaped_shards(distributed_mesh, aten):
    """Expand must retain all corners and return gradients to their original rows."""
    mesh = distributed_mesh
    device = DistributedManager().device
    full = (
        torch.arange((2 * mesh.size(0) + 1) * 3, device=device).float().reshape(-1, 3)
    )
    source, local = _shard(full, mesh, requires_grad=True)
    corners = source.reshape(-1, 1)
    if aten:
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.ops.aten.expand.default(corners, [-1, 3])
    else:
        result = corners.expand(-1, 3)
    torch.testing.assert_close(_full(result), full.reshape(-1, 1).expand(-1, 3))
    result.sum().backward()
    torch.testing.assert_close(local.grad, torch.full_like(local, 3))


@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_add_keeps_all_rows(distributed_mesh, inplace):
    """Scatter must not truncate source rows to DTensor's assumed shard size."""
    mesh = distributed_mesh
    device = DistributedManager().device
    n = 2 * mesh.size(0) + 1
    indices = torch.arange(n * 3, device=device).reshape(n, 3) % 7
    values = torch.arange(n * 3, device=device).float().reshape(n, 3) + 1
    index, _ = _shard(indices, mesh)
    source, _ = _shard(values, mesh)
    index, source = index.reshape(-1, 1), source.reshape(-1, 1)
    target = torch.zeros(7, 1, device=device)
    fn = target.scatter_add_ if inplace else target.scatter_add
    result = fn(0, index, source)
    expected = torch.zeros_like(target).scatter_add_(
        0, indices.reshape(-1, 1), values.reshape(-1, 1)
    )
    torch.testing.assert_close(_full(result), expected)
    assert _full(result).sum() == values.sum()


@pytest.mark.parametrize("empty", [False, True])
def test_same_shape_fallback_metadata_and_backward(distributed_mesh, empty):
    """Same-shape outputs need chunk metadata and a reverse redistribution in backward."""
    mesh = distributed_mesh
    device = DistributedManager().device
    rows = (
        ([2] + [1] * (mesh.size(0) - 2) + [0])
        if empty
        else ([1] * (mesh.size(0) - 1) + [3])
    )
    full = torch.arange(sum(rows) * 2, device=device).float().reshape(-1, 2) / 10
    source, local = _shard(full, mesh, rows, requires_grad=True)
    result = torch.sigmoid(source)
    torch.testing.assert_close(_full(result), full.sigmoid())
    assert tuple(result.to_local().shape) == tuple(result._spec.local_shape)
    result.sum().backward()
    expected = local.detach().sigmoid()
    torch.testing.assert_close(local.grad, expected * (1 - expected))


@pytest.mark.parametrize("api", ["method", "function", "aten"])
def test_flatten_uneven_cells(distributed_mesh, api):
    """All flatten entry points use the uneven reshape implementation."""
    mesh = distributed_mesh
    full = torch.arange(
        (2 * mesh.size(0) + 1) * 6, device=DistributedManager().device
    ).reshape(-1, 2, 3)
    source, _ = _shard(full, mesh)
    if api == "method":
        result = source.flatten(0, -2)
    elif api == "function":
        result = torch.flatten(source, start_dim=0, end_dim=1)
    else:
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.ops.aten.flatten.using_ints(source, 0, 1)
    torch.testing.assert_close(_full(result), full.flatten(0, 1))


def test_chunk_fallback_needs_no_redistribution(distributed_mesh):
    """Normal chunk layouts keep the communication-free fallback conversion."""
    mesh = distributed_mesh
    full = torch.ones(2 * mesh.size(0) + 1, 3, device=DistributedManager().device)
    source, _ = _shard(full, mesh)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = torch.sigmoid(source)
    assert not any("Redistributing non-chunk" in str(item.message) for item in seen)
    torch.testing.assert_close(_full(result), full.sigmoid())


@pytest.mark.parametrize("api", ["method", "operator", "out", "aten", "setitem"])
def test_nonchunk_inplace_write_fails_before_mutation(distributed_mesh, api):
    """Writing to a temporary must raise rather than leave the destination unchanged."""
    mesh = distributed_mesh
    rows = [1] * (mesh.size(0) - 1) + [3]
    full = torch.ones(sum(rows), 2, device=DistributedManager().device)
    source, local = _shard(full, mesh, rows)
    with pytest.raises(NotImplementedError, match="cannot write"):
        if api == "method":
            source.add_(1)
        elif api == "operator":
            source += 1
        elif api == "out":
            torch.add(source, 1, out=source)
        elif api == "aten":
            with torch._C.DisableTorchFunctionSubclass():
                torch.ops.aten.add_.Tensor(source, torch.ones_like(local))
        else:
            source[0] = 2
    torch.testing.assert_close(local, torch.ones_like(local))


@pytest.mark.parametrize("weighting", ["area", "unweighted", "angle", "angle_area"])
def test_point_normals_match_unsharded(distributed_mesh, weighting):
    """Curved-surface normals must agree after uneven corner expansion/scatter."""
    from physicsnemo.mesh import Mesh
    from physicsnemo.mesh.primitives.surfaces import plane

    mesh = distributed_mesh
    device = DistributedManager().device
    source = plane.load(subdivisions=14)
    points = source.points.to(device)
    points[:, 2] = points[:, 0] * points[:, 1] + points[:, 0].square()
    cells = source.cells[:331].to(device)
    expected = Mesh(points=points, cells=cells).compute_point_normals(weighting)
    sharded_points, _ = _shard(points, mesh)
    sharded_cells, _ = _shard(cells, mesh)
    result = Mesh(points=sharded_points, cells=sharded_cells).compute_point_normals(
        weighting
    )
    torch.testing.assert_close(_full(result), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("aten", [False, True])
def test_metadata_and_detach_stay_local(distributed_mesh, aten):
    """Rank-local inspections and detach must not start rechunk collectives."""
    mesh = distributed_mesh
    rows = [1] * (mesh.size(0) - 1) + [3]
    full = torch.ones(sum(rows), 2, device=DistributedManager().device)
    source, local = _shard(full, mesh, rows, requires_grad=True)
    with patch.object(
        ShardTensor, "redistribute", side_effect=AssertionError("metadata communicated")
    ):
        assert source.shape == full.shape
        assert source.size(0) == len(full)
        assert source.stride() == full.stride()
        assert source.dtype == full.dtype
        assert source.device == full.device
        assert source.numel() == full.numel()
        assert source.ndim == full.ndim
        assert len(source) == len(full)
        assert source.is_contiguous()
        detached = torch.ops.aten.detach.default(source) if aten else source.detach()
    assert not detached.requires_grad
    assert detached._spec.sharding_shapes() == source._spec.sharding_shapes()
    assert detached.to_local().data_ptr() == local.data_ptr()
    torch.testing.assert_close(_full(detached), full)


@pytest.mark.parametrize("aten", [False, True])
def test_fallback_rechunks_to_empty_shards(distributed_mesh, aten):
    """Rechunking can create empty ranks and must restore the source's gradients."""
    mesh = distributed_mesh
    rows = [0] * (mesh.size(0) - 1) + [1]
    full = torch.tensor([[0.2, 0.5]], device=DistributedManager().device)
    source, local = _shard(full, mesh, rows, requires_grad=True)
    if aten:
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.ops.aten.sigmoid.default(source)
    else:
        result = torch.sigmoid(source)
    torch.testing.assert_close(_full(result), full.sigmoid())
    result.sum().backward()
    expected = local.detach().sigmoid()
    torch.testing.assert_close(local.grad, expected * (1 - expected))


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_fallback_backward(distributed_mesh, backend):
    """Compiled reshape/fallback/backward agrees with the unsharded reference."""
    mesh = distributed_mesh
    full = (
        torch.arange((2 * mesh.size(0) + 1) * 3, device=DistributedManager().device)
        .float()
        .reshape(-1, 3)
        / 10
    )
    source, local = _shard(full, mesh, requires_grad=True)

    def loss(x):
        return x.reshape(-1, 1).sigmoid().expand(-1, 2).sum()

    torch.compiler.reset()
    result = torch.compile(loss, backend=backend)(source)
    torch.testing.assert_close(_full(result), loss(full))
    result.backward()
    sigmoid = local.detach().sigmoid()
    torch.testing.assert_close(local.grad, 2 * sigmoid * (1 - sigmoid))


def _asymmetric_2d_shards(mesh, *, reverse_axes=False, transpose=False):
    """Build column groups with different outer-axis shard boundaries."""
    row_axis, col_axis = (1, 0) if reverse_axes else (0, 1)
    nrow_ranks, ncol_ranks = mesh.size(row_axis), mesh.size(col_axis)
    nrows, ncols = 2 * nrow_ranks + 1, 2 * ncol_ranks + 3
    coordinate = mesh.get_coordinate()
    row_rank, col_rank = coordinate[row_axis], coordinate[col_axis]
    chunk_size = (nrows + nrow_ranks - 1) // nrow_ranks

    def rows_for_column(column):
        if column == 0 and ncol_ranks > 1:
            return [
                min(chunk_size, max(0, nrows - r * chunk_size))
                for r in range(nrow_ranks)
            ]
        return [1] * (nrow_ranks - 1) + [nrows - nrow_ranks + 1]

    rows = rows_for_column(col_rank)
    cols = [1] * (ncol_ranks - 1) + [ncols - ncol_ranks + 1]
    full = (
        torch.arange(nrows * ncols, device=DistributedManager().device)
        .float()
        .reshape(nrows, ncols)
        / 10
    )
    row_start, col_start = sum(rows[:row_rank]), sum(cols[:col_rank])
    local = full[
        row_start : row_start + rows[row_rank],
        col_start : col_start + cols[col_rank],
    ].clone()
    shapes = {
        row_axis: [(size, cols[col_rank]) for size in rows],
        col_axis: [(rows_for_column(c)[row_rank], size) for c, size in enumerate(cols)],
    }
    placements = [None, None]
    placements[row_axis], placements[col_axis] = Shard(0), Shard(1)
    if transpose:
        local, full = local.T.contiguous(), full.T.contiguous()
        shapes = {
            axis: [shape[::-1] for shape in group] for axis, group in shapes.items()
        }
        placements = [Shard(1 - p.dim) for p in placements]
    local.requires_grad_()
    source = ShardTensor.from_local(local, mesh, tuple(placements), shapes)
    return source, local, full


@pytest.mark.parametrize("aten", [False, True])
def test_fallback_with_different_2d_group_boundaries(distributed_mesh_2d, aten):
    """Only groups needing a given-axis rechunk participate in that collective."""
    source, local, full = _asymmetric_2d_shards(distributed_mesh_2d)
    if aten:
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.ops.aten.sigmoid.default(source)
    else:
        result = torch.sigmoid(source)
    torch.testing.assert_close(_full(result), full.sigmoid())
    result.sum().backward()
    sigmoid = local.detach().sigmoid()
    torch.testing.assert_close(local.grad, sigmoid * (1 - sigmoid))


@pytest.mark.parametrize("api", ["method", "function", "aten"])
def test_review_flatten_preserves_leading_dimension_order(distributed_mesh, api):
    """Flattening leading dimensions cannot concatenate interleaved column shards."""
    mesh = distributed_mesh
    device = DistributedManager().device
    ncols = mesh.size(0) + 1
    full = torch.arange(2 * ncols, device=device).float().reshape(2, ncols)
    sizes = [1] * (mesh.size(0) - 1) + [ncols - mesh.size(0) + 1]
    rank = mesh.get_local_rank(0)
    start = sum(sizes[:rank])
    local = full[:, start : start + sizes[rank]].clone().requires_grad_()
    source = ShardTensor.from_local(
        local, mesh, (Shard(1),), {0: [(2, size) for size in sizes]}
    )
    if api == "method":
        result = source.flatten()
    elif api == "function":
        result = torch.flatten(source)
    else:
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.ops.aten.flatten.using_ints(source)
    torch.testing.assert_close(_full(result), full.flatten())
    result.square().sum().backward()
    torch.testing.assert_close(local.grad, 2 * local.detach())


@pytest.mark.parametrize("branches", [1, 3])
def test_review_native_fallback_before_cross_backward(distributed_mesh, branches):
    """Native fallback gradients must fit a custom backward's saved uneven shards."""
    mesh = distributed_mesh
    device = DistributedManager().device
    rows = [1] * (mesh.size(0) - 1) + [3]
    a = torch.arange(sum(rows) * 3, device=device).float().reshape(-1, 3) / 10
    b = torch.cos(a + 0.4)
    a_ref, b_ref = a.clone().requires_grad_(), b.clone().requires_grad_()
    expected = branches * torch.linalg.cross(a_ref, b_ref).sigmoid().sum()
    expected.backward()
    a_shard, a_local = _shard(a, mesh, rows, requires_grad=True)
    b_shard, b_local = _shard(b, mesh, rows, requires_grad=True)

    def compute_loss(left, right):
        cross = torch.linalg.cross(left, right)
        loss = None
        for _ in range(branches):
            with torch._C.DisableTorchFunctionSubclass():
                value = torch.ops.aten.sigmoid.default(cross)
            term = value.sum()
            loss = term if loss is None else loss + term
        return loss

    loss = compute_loss(a_shard, b_shard)
    torch.testing.assert_close(_full(loss), expected.detach())
    loss.backward()
    rank = mesh.get_local_rank(0)
    offset = sum(rows[:rank])
    torch.testing.assert_close(a_local.grad, a_ref.grad[offset : offset + rows[rank]])
    torch.testing.assert_close(b_local.grad, b_ref.grad[offset : offset + rows[rank]])


@pytest.mark.parametrize("aten", [False, True])
def test_review_fallback_after_partial_reduction(distributed_mesh, aten):
    """A spatial rechunk must resolve another axis's pending reduction safely."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.placement_types import Partial

    dm = DistributedManager()
    world = distributed_mesh.size()
    mesh = init_device_mesh(
        dm.device.type, (2, world // 2) if world >= 4 else (1, world)
    )
    batch_rank, spatial_rank = mesh.get_coordinate()
    batch = 2 * mesh.size(0)
    spatial = mesh.size(1) + 2
    rows = [1] * (mesh.size(1) - 1) + [spatial - mesh.size(1) + 1]
    offset = sum(rows[:spatial_rank])
    full = (
        torch.arange(batch * spatial * 3, device=dm.device)
        .float()
        .reshape(batch, spatial, 3)
        / 100
    )
    local = (
        full[2 * batch_rank : 2 * batch_rank + 2, offset : offset + rows[spatial_rank]]
        .clone()
        .requires_grad_()
    )
    source = ShardTensor.from_local(
        local,
        mesh,
        (Shard(0), Shard(1)),
        {
            0: [(2, rows[spatial_rank], 3)] * mesh.size(0),
            1: [(2, size, 3) for size in rows],
        },
    )
    reduced = source.sum(dim=0)
    assert reduced.placements == (Partial(), Shard(0))
    if aten:
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.ops.aten.sigmoid.default(reduced)
    else:
        result = reduced.sigmoid()
    expected = full.sum(dim=0).sigmoid()
    torch.testing.assert_close(_full(result), expected)
    result.sum().backward()
    derivative = expected * (1 - expected)
    torch.testing.assert_close(
        local.grad, derivative[offset : offset + rows[spatial_rank]].expand_as(local)
    )


@pytest.mark.parametrize("api", ["method", "function", "aten"])
def test_review_flatten_asymmetric_2d_order(distributed_mesh_2d, api):
    """Flatten preserves global order when 2D groups have different row extents."""
    source, local, full = _asymmetric_2d_shards(distributed_mesh_2d)
    if api == "method":
        result = source.flatten()
    elif api == "function":
        result = torch.flatten(source)
    else:
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.ops.aten.flatten.using_ints(source)
    torch.testing.assert_close(_full(result), full.flatten())
    result.square().sum().backward()
    torch.testing.assert_close(local.grad, 2 * local.detach())


@pytest.mark.parametrize("api", ["method", "function", "aten"])
@pytest.mark.parametrize(
    "reverse_axes,transpose", [(True, False), (False, True), (True, True)]
)
def test_review_flatten_permuted_2d_order(
    distributed_mesh_2d, api, reverse_axes, transpose
):
    """Gather order follows shape dependencies rather than mesh or tensor axis order."""
    source, local, full = _asymmetric_2d_shards(
        distributed_mesh_2d, reverse_axes=reverse_axes, transpose=transpose
    )
    if api == "method":
        result = source.flatten()
    elif api == "function":
        result = torch.flatten(source)
    else:
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.ops.aten.flatten.using_ints(source)
    torch.testing.assert_close(_full(result), full.flatten())
    result.square().sum().backward()
    torch.testing.assert_close(local.grad, 2 * local.detach())


@pytest.mark.parametrize("reshape", [False, True])
@pytest.mark.parametrize(
    "reverse_axes,transpose", [(False, False), (True, False), (False, True)]
)
def test_review_aot_interleaved_view(
    distributed_mesh_2d, reshape, reverse_axes, transpose
):
    """AOT traces interleaved views without reading collective results into Python."""
    from functorch.compile import make_boxed_func
    from torch._functorch.aot_autograd import aot_function

    source, local, full = _asymmetric_2d_shards(
        distributed_mesh_2d, reverse_axes=reverse_axes, transpose=transpose
    )
    placements = source.placements
    shapes = source._spec.sharding_shapes()
    mesh = distributed_mesh_2d
    graphs = []

    def loss(value):
        x = ShardTensor.from_local(value, mesh, placements, shapes)
        viewed = x.reshape(-1) if reshape else x.flatten()
        return viewed.square().sum().to_local()

    def compiler(graph, _inputs):
        graphs.append(graph)
        return make_boxed_func(graph.forward)

    result = aot_function(loss, fw_compiler=compiler, bw_compiler=compiler)(local)
    torch.testing.assert_close(result, full.square().sum())
    result.backward()
    torch.testing.assert_close(local.grad, 2 * local.detach())
    assert len(graphs) == 2  # Both the forward and backward graphs were traced.
