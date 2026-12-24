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

r"""Ops on ``ShardTensor`` shards that are not split like ``torch.chunk`` (gloo/CPU).

330 triangles on 4 ranks split 83/83/83/81, so flattening the cells gives
249/249/249/243 rows where ``torch.chunk`` would give 248/248/248/246.
Every result is compared with the same computation on one device.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Replicate, Shard

N_CELLS = 330


def _check_uneven_ops(rank: int, world_size: int) -> None:
    from torch.distributed.device_mesh import DeviceMesh

    from physicsnemo.domain_parallel import ShardTensor
    from physicsnemo.domain_parallel.shard_utils.halo_scatter import (
        register_halo_scatter_handlers,
    )
    from physicsnemo.mesh import Mesh
    from physicsnemo.mesh.primitives.surfaces import plane

    mesh = DeviceMesh("cpu", list(range(world_size)))

    def shard(t):
        """Shard dim 0 the way ``torch.chunk`` splits it."""
        return ShardTensor.from_local(
            torch.chunk(t, world_size)[rank].clone(),
            mesh,
            [Shard(0)],
            sharding_shapes="chunk",
            global_shape=tuple(t.shape),
        )

    def full(t):
        return t.full_tensor() if isinstance(t, ShardTensor) else t

    def same(actual, expected):
        torch.testing.assert_close(full(actual), expected)

    cells = torch.arange(N_CELLS * 3).reshape(N_CELLS, 3) % 225
    corners = cells.reshape(-1, 1)

    ### Shape ops keep every rank's rows where they are
    sharded_corners = shard(cells).reshape(-1, 1)
    local_rows = sharded_corners.to_local().shape[0]

    for expanded in (
        sharded_corners.expand(-1, 3),
        sharded_corners.expand(len(corners), 3),
        torch.broadcast_to(sharded_corners, (len(corners), 3)),
    ):
        assert expanded.to_local().shape == (local_rows, 3)
        same(expanded, corners.expand(-1, 3))
    leading = sharded_corners.expand(2, -1, -1)
    assert leading.placements == (Shard(1),)
    same(leading, corners.expand(2, -1, -1))

    ones = torch.ones((), dtype=torch.int64).expand_as(sharded_corners)
    assert ones.to_local().shape == (local_rows, 1)

    for flat in (shard(cells).flatten(), torch.flatten(shard(cells))):
        assert flat.to_local().shape == (local_rows,)
        same(flat, cells.flatten())

    repeated = shard(cells).repeat_interleave(2, dim=0)
    assert repeated.to_local().shape[0] == 2 * shard(cells).to_local().shape[0]
    same(repeated, cells.repeat_interleave(2, dim=0))

    ### scatter_add counts every row, forward and backward
    values = torch.linspace(-1, 1, len(corners), dtype=torch.float64).reshape(-1, 1)
    weights = torch.arange(225, dtype=torch.float64).reshape(-1, 1)

    def check_scatter():
        ref_src = values.clone().requires_grad_(True)
        ref = torch.ones(225, 1, dtype=torch.float64).scatter_add(0, corners, ref_src)
        (ref * weights).sum().backward()

        for inplace in (False, True):
            # Sharded per cell and flattened, so split like ``sharded_corners``.
            per_cell = shard(values.reshape(N_CELLS, 3)).requires_grad_(True)
            src = per_cell.reshape(-1, 1)
            accumulator = torch.ones(225, 1, dtype=torch.float64)
            if inplace:
                accumulator.scatter_add_(0, sharded_corners, src)
                out = accumulator
            else:
                out = full(accumulator.scatter_add(0, sharded_corners, src))
            same(out, ref.detach())
            (out * weights).sum().backward()
            same(per_cell.grad, ref_src.grad.reshape(N_CELLS, 3))

        # A replicated ShardTensor accumulator works too.
        accumulator = ShardTensor.from_local(
            torch.ones(225, 1, dtype=torch.float64),
            mesh,
            [Replicate()],
            sharding_shapes="chunk",
            global_shape=(225, 1),
        )
        src = shard(values.reshape(N_CELLS, 3)).reshape(-1, 1)
        same(accumulator.scatter_add(0, sharded_corners, src), ref.detach())

    check_scatter()

    ### In place, every kind of destination is updated, with gradients
    def check_scatter_inplace_destinations():
        ref_src = values.clone().requires_grad_(True)
        ref = torch.ones(225, 1, dtype=torch.float64).scatter_add(0, corners, ref_src)
        (ref * weights).sum().backward()

        def replicated_shard_tensor(t):
            return ShardTensor.from_local(
                t, mesh, [Replicate()], sharding_shapes="chunk", global_shape=t.shape
            )

        def replicated_dtensor(t):
            return DTensor.from_local(t, mesh, [Replicate()], run_check=False)

        for wrap in (replicated_shard_tensor, replicated_dtensor):
            for requires_grad in (False, True):
                per_cell = shard(values.reshape(N_CELLS, 3))
                per_cell.requires_grad_(requires_grad)
                accumulator = wrap(torch.ones(225, 1, dtype=torch.float64))
                returned = accumulator.scatter_add_(
                    0, sharded_corners, per_cell.reshape(-1, 1)
                )
                assert returned is accumulator
                actual = accumulator.full_tensor()
                torch.testing.assert_close(actual, ref.detach())
                if requires_grad:
                    (actual * weights).sum().backward()
                    same(per_cell.grad, ref_src.grad.reshape(N_CELLS, 3))

    check_scatter_inplace_destinations()

    ### Out-of-range dims raise as they do for a plain tensor
    for bad_call, error in (
        (lambda t: t.flatten(start_dim=2), IndexError),
        (lambda t: t.flatten(-3), IndexError),
        (lambda t: t.flatten(1, 0), RuntimeError),
        (lambda t: t.repeat_interleave(2, dim=2), IndexError),
        (lambda t: t.repeat_interleave(2, dim=-3), IndexError),
    ):
        with pytest.raises(error):
            bad_call(shard(cells))

    ### Mesh operations from the issue, including gradients to the points
    source = plane.load(subdivisions=14)
    mesh_cells = source.cells[:N_CELLS]
    cell_values = torch.arange(N_CELLS, dtype=torch.float32)
    direction = torch.tensor([0.3, -0.5, 0.8])
    # Bend the plane so that the normals depend on the weighting.
    points = source.points.clone()
    points[:, 2] = points[:, 0] ** 2 + points[:, 1] ** 3

    for weighting in ("unweighted", "area", "angle", "angle_area"):
        ref_points = points.clone().requires_grad_(True)
        expected = Mesh(ref_points, mesh_cells)._compute_point_normals(weighting)
        (expected * direction).sum().backward()

        sharded_points = shard(points).requires_grad_(True)
        normals = Mesh(sharded_points, shard(mesh_cells))._compute_point_normals(
            weighting
        )
        same(normals, expected.detach())
        (normals * direction).sum().backward()
        same(sharded_points.grad, ref_points.grad)

    expected = Mesh(points, mesh_cells, cell_data={"a": cell_values})
    actual = Mesh(shard(points), shard(mesh_cells), cell_data={"a": shard(cell_values)})
    same(
        actual.cell_data_to_point_data().point_data["a"],
        expected.cell_data_to_point_data().point_data["a"],
    )

    ### The opt-in halo handlers must not replace the scatter fix
    register_halo_scatter_handlers()
    check_scatter()
    check_scatter_inplace_destinations()


def _worker(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        _check_uneven_ops(rank, world_size)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo backend required")
@pytest.mark.parametrize("world_size", [2, 4])
def test_uneven_shard_ops(world_size: int, tmp_path) -> None:
    """``expand``, ``flatten``, ``repeat_interleave`` and ``scatter_add`` on uneven shards."""
    mp.spawn(_worker, args=(world_size, str(tmp_path / "init")), nprocs=world_size)
