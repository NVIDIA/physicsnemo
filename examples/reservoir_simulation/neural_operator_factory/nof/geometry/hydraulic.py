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

"""Fixed one-hop hydraulic allocation in normalized logical IJK coordinates."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from nof.data.reservoir_grid import ReservoirGridData
from nof.geometry.field_mapping import FixedGridMap


def _anchors(points: Tensor, stencil: FixedGridMap, bounds):
    """Anchor each supported node to its nearest contributing cell, breaking ties by row."""
    cells, corners = torch.where(stencil.weights > 0)
    nodes = stencil.indices[cells, corners]
    shape = stencil.shape
    positions = torch.stack(torch.unravel_index(nodes, shape), dim=-1)
    origin = points.new_tensor([lo for lo, _ in bounds])
    spacing = points.new_tensor(
        [(hi - lo) / max(n - 1, 1) for n, (lo, hi) in zip(shape, bounds, strict=True)]
    )
    distance = (origin + positions * spacing - points[cells]).square().sum(dim=1)
    size = math.prod(shape)
    minimum = points.new_full((size,), torch.inf)
    minimum.scatter_reduce_(0, nodes, distance, reduce="amin")
    tied = distance == minimum[nodes]
    best = cells.new_full((size,), points.shape[0])
    best.scatter_reduce_(0, nodes[tied], cells[tied], reduce="amin")
    occupied = torch.where(best < points.shape[0])[0]
    node_points = (
        origin + torch.stack(torch.unravel_index(occupied, shape), -1) * spacing
    )
    return occupied, best[occupied], node_points


def _transitions(edges, transmissibility, count, cutoff):
    """Row-normalize conductances on the open undirected graph in double precision."""
    if (
        not isinstance(transmissibility, Tensor)
        or not transmissibility.is_floating_point()
    ):
        raise ValueError(
            "hydraulic mapping requires measured linear transmissibilities"
        )
    values = transmissibility.detach().cpu().double()
    edge_count = 0 if edges is None else edges.shape[1]
    if (
        values.shape != (edge_count,)
        or not torch.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(
            "expected one finite nonnegative linear transmissibility per physical connection"
        )
    links = (
        torch.empty((2, 0), dtype=torch.long) if edges is None else edges.cpu().long()
    )
    open_edges = values > cutoff
    links = links[:, open_edges]
    values = values[open_edges]
    # Each source record is one physical connection. A face and a parallel NNC
    # add only if each is open; zero or cutoff edges never enter the graph.
    graph = torch.sparse_coo_tensor(
        torch.cat((links, links.flip(0)), dim=1),
        values.repeat(2),
        (count, count),
        check_invariants=True,
    ).coalesce()
    src, dest = graph.indices()
    conductance = graph.values()
    if not torch.isfinite(conductance).all():
        raise ValueError("parallel hydraulic conductance overflow")
    peak = conductance.new_zeros(count).scatter_reduce_(
        0, src, conductance, reduce="amax"
    )
    scaled = conductance / peak[src]
    total = scaled.new_zeros(count).index_add_(0, src, scaled)
    probability = scaled / total[src]
    if (probability <= 0).any():
        raise ValueError("positive hydraulic transition underflow")
    return dest, probability, torch.bincount(src, minlength=count)


def _allocation(points, stencil, bounds, edges, transmissibility, cutoff):
    """Allocate each cell across reachable latent nodes by proximity and bounded walk affinity."""
    nodes, anchor, node_points = _anchors(points, stencil, bounds)
    neighbor, probability, degree = _transitions(
        edges, transmissibility, len(points), cutoff
    )
    # Expand only the neighbors of each anchor. Indices in a coalesced COO
    # matrix are sorted by source, so each cell's neighbors form a CSR row.
    offsets = degree.cumsum(0) - degree
    lengths = degree[anchor]
    owner = torch.repeat_interleave(torch.arange(len(nodes)), lengths)
    starts = lengths.cumsum(0) - lengths
    edge = torch.arange(len(owner)) - starts[owner] + offsets[anchor[owner]]
    # Unit anchor affinity plus a half-weighted, one-step walk. At an isolated
    # cell the walk stays at its origin. The distance scale is one in normalized IJK.
    slot = torch.cat((torch.arange(len(nodes)), owner))
    cell = torch.cat((anchor, neighbor[edge]))
    affinity = torch.cat((1.0 + 0.5 * (lengths == 0).double(), 0.5 * probability[edge]))
    affinity = affinity / (1 + (node_points[slot] - points[cell]).square().sum(dim=1))
    total = affinity.new_zeros(len(points)).index_add_(0, cell, affinity)
    if (total == 0).any():
        raise ValueError(
            "hydraulic allocation leaves active cells uncovered; increase the latent resolution"
        )
    return nodes[slot], cell, affinity / total[cell]


class HydraulicGridMap(nn.Module):
    """Conservatively transfer active-cell fields to and from a regular latent grid.

    Every allocation column sums to one. Its product with cell pore volume
    defines the pore volume at each supported latent node. Encoding averages
    by this induced volume; decoding averages by the original allocation.
    Both transfers preserve pore-volume-weighted integrals and convex bounds.
    The fixed coefficients are derived from the bound realization.
    """

    algorithm = "logical_ijk_conservative_one_hop_v1"

    def __init__(
        self,
        geometry: ReservoirGridData,
        pore_volume: Tensor,
        transmissibility: Tensor,
        *,
        latent_shape: Sequence[int] | None = None,
        transmissibility_cutoff: float = 0.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("hydraulic map coefficients require FP32 or FP64")
        if (
            type(transmissibility_cutoff) not in (int, float)
            or not math.isfinite(transmissibility_cutoff)
            or transmissibility_cutoff < 0
        ):
            raise ValueError(
                "transmissibility_cutoff must be finite and nonnegative in linear source units"
            )
        n = geometry.num_active
        if not isinstance(pore_volume, Tensor) or not pore_volume.is_floating_point():
            raise ValueError("hydraulic mapping requires physical pore volumes")
        pv = pore_volume.detach().cpu().double()
        if pv.shape != (n,) or not torch.isfinite(pv).all() or (pv <= 0).any():
            raise ValueError(
                "hydraulic mapping requires positive finite pore volume for each active cell"
            )
        # Construct once on CPU in simulator active-row order. The geometric
        # stencil supplies candidate anchors only; its weights do not transfer fields.
        ijk = geometry.logical_indices.detach().cpu()
        extent = ijk.new_tensor(geometry.grid_shape).sub(1).clamp_min(1)
        points = ijk.float() / extent
        bounds = list(
            zip(points.amin(0).tolist(), points.amax(0).tolist(), strict=True)
        )
        if latent_shape is None:
            latent_shape = tuple(
                1 if lo == hi else size
                for size, (lo, hi) in zip(geometry.grid_shape, bounds, strict=True)
            )
        stencil = FixedGridMap(points, points.new_ones(n), latent_shape, bounds)
        self.shape = stencil.shape
        self.num_cells = n
        node, cell, fraction = _allocation(
            points.double(),
            stencil,
            bounds,
            geometry.edges,
            transmissibility,
            transmissibility_cutoff,
        )
        volume = pv[cell] * fraction
        mass = pv.new_zeros(math.prod(self.shape)).index_add_(0, node, volume)
        weight = fraction.to(dtype)
        encode_weight = (volume / mass[node]).to(dtype)
        if (
            not torch.isfinite(mass).all()
            or not torch.isfinite(encode_weight).all()
            or (weight <= 0).any()
            or (encode_weight <= 0).any()
        ):
            raise ValueError(
                "positive hydraulic allocation is not representable at the selected precision"
            )
        self.register_buffer("indices", node, persistent=False)
        self.register_buffer("cell_indices", cell, persistent=False)
        self.register_buffer("weights", weight, persistent=False)
        self.register_buffer("encoder_weights", encode_weight, persistent=False)
        self.register_buffer("measures", pv, persistent=False)
        self.register_buffer("mass", mass, persistent=False)
        self.register_buffer("support", mass > 0, persistent=False)

    def _apply(self, fn, recurse=True):
        """Move buffers with the operator while keeping the precision of the fixed allocation."""

        def move(buffer):
            converted = fn(buffer)
            if buffer.is_floating_point() and converted.dtype != buffer.dtype:
                return buffer.to(device=converted.device)
            return converted

        return super()._apply(move, recurse=recurse)

    def encode(self, values: Tensor) -> Tensor:
        """Encode (B,N,T,C) active-cell values by pore-volume averaging on supported nodes."""
        if (
            values.ndim != 4
            or values.shape[1] != self.num_cells
            or not values.is_floating_point()
        ):
            raise ValueError(
                "hydraulic encode expects floating (B,N,T,C) active-cell fields"
            )
        batch, _, time, channels = values.shape
        flat = values.transpose(0, 1).reshape(self.num_cells, -1)
        weighted = flat[self.cell_indices] * self.encoder_weights[:, None]
        grid = weighted.new_zeros((math.prod(self.shape), flat.shape[1]))
        grid.index_add_(0, self.indices, weighted)
        return (
            grid.to(values.dtype)
            .reshape(*self.shape, batch, time, channels)
            .permute(3, 0, 1, 2, 4, 5)
        )

    def decode(self, values: Tensor) -> Tensor:
        """Decode (B,I,J,K,T,C) latent values to the original simulator active-cell rows."""
        if (
            values.ndim != 6
            or tuple(values.shape[1:4]) != self.shape
            or not values.is_floating_point()
        ):
            raise ValueError(
                "hydraulic decode expects floating (B,I,J,K,T,C) latent fields"
            )
        batch, _, _, _, time, channels = values.shape
        flat = values.permute(1, 2, 3, 0, 4, 5).reshape(math.prod(self.shape), -1)
        weighted = flat[self.indices] * self.weights[:, None]
        active = weighted.new_zeros((self.num_cells, flat.shape[1]))
        active.index_add_(0, self.cell_indices, weighted)
        return (
            active.to(values.dtype)
            .reshape(self.num_cells, batch, time, channels)
            .transpose(0, 1)
        )
