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
"""Compose a field operator with the representation of a prepared reservoir."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from torch import nn

from nof.data.prepared_artifact import (
    load_prepared_manifest,
    verify_prepared_case_artifacts,
)
from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.distributed import rank
from nof.geometry import build_field_map, compose_field_mapping
from nof.models import build_field_model


def _layout(mode: str) -> str:
    if mode == "dense":
        return "dense"
    if mode in {"fixed_native", "fixed_geometric"}:
        return "points"
    raise ValueError(
        f"Unknown field mapping {mode!r}; use dense, fixed_native, or fixed_geometric"
    )


def open_field_dataset(
    root: str | Path,
    mode: str,
    *,
    split: str = "train",
    verify_split_only: bool = False,
    shared_verification: bool = False,
) -> PreparedReservoirDataset:
    """Open one split as a dense grid or point rows.

    In a coordinated single-node stage, shared verification checks trajectory
    hashes on rank zero. Callers must collectively admit the manifest identity,
    shared root, and startup outcome before forecasting. All processes still
    validate their local metadata, normalization, and grid.
    """
    root = Path(root)
    manifest = load_prepared_manifest(root / "manifest.json")
    layout = _layout(mode)
    if shared_verification and not verify_split_only:
        raise ValueError("Shared verification requires an explicit split check")
    if verify_split_only:
        verify_prepared_case_artifacts(
            root,
            manifest,
            split=split,
            verify_hashes=not shared_verification or rank() == 0,
        )
    return PreparedReservoirDataset(
        root,
        manifest,
        split=split,
        verify_artifacts=not verify_split_only,
        layout=layout,
        logical_dense_projection=(
            manifest.representation == "points" and layout == "dense"
        ),
        active_point_view=(manifest.representation == "dense" and layout == "points"),
    )


def build_field_operator(
    arch: Mapping[str, Any],
    dataset: PreparedReservoirDataset,
    *,
    mode: str,
    latent_shape: Sequence[int] | None = None,
) -> nn.Module:
    """Build the configured operator using the prepared field order and shared geometry.

    For FNO3D the primary input packs known forcing followed by previous state
    in manifest target order. A two-branch forecast receives state history
    on its second branch. Dense outputs use logical IJK order and fixed-map
    outputs use prepared active-cell order.
    """
    if dataset.layout != _layout(mode):
        raise ValueError(
            f"Field mapping {mode!r} cannot consume dataset layout {dataset.layout!r}"
        )
    if arch.get("dimension") != len(dataset.grid.grid_shape):
        raise ValueError(
            "arch.dimension must match the spatial rank of the prepared grid"
        )
    fields = dataset.num_output_channels
    if "out_channels" in arch and arch["out_channels"] != fields:
        raise ValueError("arch.out_channels differs from the prepared target fields")
    mapper = build_field_map(mode, dataset.grid, latent_shape=latent_shape)
    core = build_field_model({**arch, "out_channels": fields})
    return compose_field_mapping(core, mapper)
