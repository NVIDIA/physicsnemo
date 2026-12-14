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

from typing import Literal

import torch
from jaxtyping import Float

from physicsnemo.core.function_spec import FunctionSpec

from ._torch_impl import radius_search as radius_search_torch
from ._warp_impl import radius_search as radius_search_warp


class RadiusSearch(FunctionSpec):
    """Performs radius-based neighbor search to find points within a specified radius of query points.

    Can use brute-force methods with PyTorch, or an accelerated spatial decomposition method with Warp.

    Accepts both unbatched inputs of shape ``(N, D)`` and batched inputs of shape ``(B, N, D)``,
    where the number of coordinates ``D`` is the same for points and queries. The torch backend
    accepts any ``D``, and the Warp backend accepts 1, 2, or 3. By default, points with more than
    3 coordinates use the torch backend.
    When unbatched inputs are provided, they are treated as ``B=1`` internally and the batch
    dimension is stripped from the output. Only ranks 2 and 3 are accepted; higher-rank inputs
    raise ``ValueError``.

    This function has differing behavior based on the argument for max_points.  If max_points is None,
    the function will find ALL points within the radius and return a flattened list of indices,
    (optionally) distances, and (optionally) points.  For unbatched inputs the indices will have a
    shape of ``(2, N)`` where N is the aggregate number of neighbors found for all queries. The 0th
    row is the query index and the 1st row is the point index. For batched inputs the indices will
    have shape ``(3, N)`` where the 0th row is the batch index, the 1st row is the query index, and
    the 2nd row is the point index.

    If max_points is not None, the function will find up to max_points neighbors within the radius
    and return a statically sized array of indices, (optionally) distances, and (optionally) points.
    For unbatched inputs the indices will have shape ``(Q, max_points)``. For batched inputs the
    indices will have shape ``(B, Q, max_points)``. Unused slots are filled with 0. Which neighbors
    are kept when a query has more than max_points neighbors in the Warp backend is controlled by
    ``selection`` (default ``"first"`` returns the first hash-grid hits; ``"closest"`` and
    ``"closest_sorted"`` return the max_points nearest neighbors).

    Because the shape when max_points=None is dynamic, this function is incompatible with torch.compile
    in that case.  When max_points is set, this function is compatible with torch.compile regardless of
    backend.

    The different backends are not necessarily certain to provide identical output, for two reasons:
    first, with ``selection="first"`` (default), when max_points is lower than the number of
    neighbors found, the Warp backend stops after the first max_points hash-grid hits (which
    traverse cells in fixed lexicographic order), whereas the torch backend returns the closest
    max_points neighbors. Use ``selection="closest"`` for nearest-neighbor parity with the torch
    backend, or ``selection="closest_sorted"`` on the Warp backend for deterministic ascending
    ``(distance, x, y, z)`` slot ordering and vertex-permutation invariance. Second, the outputs
    may still differ in ordering between backends (including equal-distance ties, which the torch
    backend breaks by input index order via ``torch.topk`` rather than coordinates).

    Note:
        With the Warp backend, there will be an automatic casting of inputs to float32 from reduced precision,
        and results will be returned in their original precision.

    Args:
        points (torch.Tensor): The reference point cloud tensor of shape ``(N, D)`` or ``(B, N, D)``.
        queries (torch.Tensor): The query points tensor of shape ``(M, D)`` or ``(B, M, D)``.
        radius (float): The search radius. Points within or at this radius of a query point will be
            considered neighbors.
        max_points (int | None, optional): Maximum number of neighbors to return for each query point.
            If None, returns all neighbors within radius. Defaults to None.  See documentation for details.
        return_dists (bool, optional): If True, returns the distances to the neighbor points.
            Defaults to False.
        return_points (bool, optional): If True, returns the actual neighbor points in addition to
            their indices. Defaults to False.
        selection (Literal["first", "closest", "closest_sorted"], optional): Neighbor selection mode
            when ``max_points`` is not None. On the Warp backend, ``"first"`` (default) stops after
            the first ``max_points`` hash-grid hits (fastest, zero extra scratch memory); ``"closest"``
            returns the ``max_points`` nearest neighbors via an in-kernel max-heap; and
            ``"closest_sorted"`` additionally sorts valid slots by ascending ``(distance, x, y, z)``
            for vertex-permutation invariance. On the torch backend, all three modes return the
            ``max_points`` nearest neighbors sorted by distance via ``torch.topk`` (equal-distance
            ties remain index-order dependent).
        implementation (str, optional): Explicit implementation name ("warp" or "torch").
            Defaults to None, which selects by rank.

    Returns:
        tuple | torch.Tensor:
            Neighbor indices are always returned first. Additional tensors are
            appended when requested:
            - ``indices`` (always): Neighbor indices
            - ``points`` (optional): Neighbor points when ``return_points=True``
            - ``distances`` (optional): Neighbor distances when ``return_dists=True``

    Raises:
        KeyError: If an explicit implementation name is not registered.
        ImportError: If the selected implementation is unavailable.
        ValueError: If inputs are not rank 2 or 3, if points and queries have a
            different number of coordinates, if they have no coordinates, or if the
            Warp backend gets more than 3.

    """

    _BENCHMARK_CASES = (
        ("small-p1024-q512-r0p1-m32", 1, 1024, 512, 0.1, 32),
        ("medium-p4096-q2048-r0p1-m32", 1, 4096, 2048, 0.1, 32),
        ("large-p8192-q4096-r0p1-m32", 1, 8192, 4096, 0.1, 32),
        ("batched-b4-p1024-q512-r0p1-m32", 4, 1024, 512, 0.1, 32),
    )
    _BACKWARD_BENCHMARK_CASES = (
        ("small-bwd-p1024-q512-r0p1-m32", 1, 1024, 512, 0.1, 32),
        ("medium-bwd-p4096-q2048-r0p1-m32", 1, 4096, 2048, 0.1, 32),
        ("batched-bwd-b4-p1024-q512-r0p1-m32", 4, 1024, 512, 0.1, 32),
    )

    @FunctionSpec.register(name="warp", required_imports=("warp>=0.6.0",), rank=0)
    def warp_forward(
        points: Float[torch.Tensor, "*batch num_points dim"],
        queries: Float[torch.Tensor, "*batch num_queries dim"],
        radius: float,
        max_points: int | None = None,
        return_dists: bool = False,
        return_points: bool = False,
        selection: Literal["first", "closest", "closest_sorted"] = "first",
    ) -> tuple[torch.Tensor, ...]:
        """Warp-accelerated radius search using spatial hash grids."""
        return radius_search_warp(
            points, queries, radius, max_points, return_dists, return_points, selection
        )

    @FunctionSpec.register(name="torch", rank=1, baseline=True)
    def torch_forward(
        points: Float[torch.Tensor, "*batch num_points dim"],
        queries: Float[torch.Tensor, "*batch num_queries dim"],
        radius: float,
        max_points: int | None = None,
        return_dists: bool = False,
        return_points: bool = False,
        selection: Literal["first", "closest", "closest_sorted"] = "first",
    ) -> tuple[torch.Tensor, ...]:
        """Pure-PyTorch brute-force radius search via cdist."""
        return radius_search_torch(
            points, queries, radius, max_points, return_dists, return_points, selection
        )

    @classmethod
    def dispatch(
        cls,
        points: Float[torch.Tensor, "*batch num_points dim"],
        queries: Float[torch.Tensor, "*batch num_queries dim"],
        radius: float,
        max_points: int | None = None,
        return_dists: bool = False,
        return_points: bool = False,
        selection: Literal["first", "closest", "closest_sorted"] = "first",
        *,
        implementation: Literal["warp", "torch"] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Select the torch backend for points with more than 3 coordinates by default.

        The Warp kernels use 3D points, so the Warp backend accepts 1, 2, or 3
        coordinates. An explicit ``implementation`` is used as given.
        """
        if implementation is None and points.ndim > 0 and points.shape[-1] > 3:
            implementation = "torch"
        return super().dispatch(
            points,
            queries,
            radius,
            max_points,
            return_dists,
            return_points,
            selection,
            implementation=implementation,
        )

    @classmethod
    def make_inputs_forward(
        cls,
        device: torch.device | str = "cpu",
    ):
        """Yield ``(label, args, kwargs)`` tuples for forward-pass benchmarking."""
        device = torch.device(device)
        for (
            label,
            batch_size,
            num_points,
            num_queries,
            radius,
            max_points,
        ) in cls._BENCHMARK_CASES:
            if batch_size == 1:
                points = torch.rand(num_points, 3, device=device)
                queries = torch.rand(num_queries, 3, device=device)
            else:
                points = torch.rand(batch_size, num_points, 3, device=device)
                queries = torch.rand(batch_size, num_queries, 3, device=device)
            yield (
                label,
                (points, queries, radius),
                {
                    "max_points": max_points,
                    "return_dists": True,
                    "return_points": True,
                },
            )

    @classmethod
    def make_inputs_backward(
        cls,
        device: torch.device | str = "cpu",
    ):
        """Yield ``(label, args, kwargs)`` tuples for backward-pass benchmarking."""
        device = torch.device(device)
        for (
            label,
            batch_size,
            num_points,
            num_queries,
            radius,
            max_points,
        ) in cls._BACKWARD_BENCHMARK_CASES:
            if batch_size == 1:
                points = torch.rand(num_points, 3, device=device, requires_grad=True)
                queries = torch.rand(num_queries, 3, device=device, requires_grad=True)
            else:
                points = torch.rand(
                    batch_size, num_points, 3, device=device, requires_grad=True
                )
                queries = torch.rand(
                    batch_size, num_queries, 3, device=device, requires_grad=True
                )
            yield (
                label,
                (points, queries, radius),
                {
                    "max_points": max_points,
                    "return_dists": False,
                    "return_points": True,
                },
            )

    @classmethod
    def compare_forward(cls, output: tuple, reference: tuple) -> None:
        """Order-invariant comparison of two forward-pass outputs."""
        # Radius-search backends can return neighbors in different orders.
        if len(output) != len(reference):
            raise AssertionError("output and reference tuples must have equal length")

        # Fixed-size (max_points) indices for 2 or 3 queries also have 2 or 3
        # rows, so also require the dynamic (N, D) points and (N,) distances.
        dynamic_output = (
            len(output) > 0
            and output[0].ndim == 2
            and output[0].shape[0] in (2, 3)
            and output[0].dtype in (torch.int32, torch.int64)
            and all(
                t.ndim <= 2 and t.shape[0] == output[0].shape[1] for t in output[1:]
            )
        )

        for output_tensor, reference_tensor in zip(output, reference):
            if output_tensor.dtype in (torch.int32, torch.int64):
                if output_tensor.ndim == 2 and output_tensor.shape[0] == 2:
                    torch.testing.assert_close(
                        output_tensor.sum(dim=1).to(torch.int64),
                        reference_tensor.sum(dim=1).to(torch.int64),
                    )
                elif output_tensor.ndim >= 2:
                    # Indices hold the neighbors along their last dimension.
                    torch.testing.assert_close(
                        output_tensor.sum(dim=-1).to(torch.int64),
                        reference_tensor.sum(dim=-1).to(torch.int64),
                    )
                else:
                    torch.testing.assert_close(
                        output_tensor.sum().to(torch.int64),
                        reference_tensor.sum().to(torch.int64),
                    )
                continue

            if dynamic_output and output_tensor.shape == output[0].shape:
                # With max_points equal to the number of queries, fixed-size
                # distances pass as dynamic points, so compare their total sum.
                torch.testing.assert_close(
                    output_tensor.sum(),
                    reference_tensor.sum(),
                )
            elif dynamic_output and output_tensor.ndim == 2:
                torch.testing.assert_close(
                    output_tensor.sum(dim=0),
                    reference_tensor.sum(dim=0),
                )
            elif dynamic_output and output_tensor.ndim == 1:
                torch.testing.assert_close(
                    output_tensor.sum(),
                    reference_tensor.sum(),
                )
            elif output_tensor.ndim >= 2:
                # Fixed-size outputs hold the neighbors of each query along the
                # last dimension of the indices.
                torch.testing.assert_close(
                    output_tensor.sum(dim=output[0].ndim - 1),
                    reference_tensor.sum(dim=output[0].ndim - 1),
                )
            else:
                torch.testing.assert_close(
                    output_tensor.sum(),
                    reference_tensor.sum(),
                )

    @classmethod
    def compare_backward(cls, output: torch.Tensor, reference: torch.Tensor) -> None:
        """Element-wise comparison of two backward-pass gradient tensors."""
        torch.testing.assert_close(output, reference, atol=1e-5, rtol=1e-5)


radius_search = RadiusSearch.make_function("radius_search")
