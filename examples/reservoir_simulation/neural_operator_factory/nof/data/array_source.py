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


"""Read declared array axes and physical times at the preparation boundary."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from nof.data.prepared_case import _elapsed_times, _report_feature
from nof.data.reservoir_grid import ReservoirGridData, _logical_indices


def _unique_keys(items):
    """Reject repeated JSON keys before the last value can hide another one."""
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate array metadata key")
    return result


def _text(value):
    """Require an explicit nonempty identifier or unit."""
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("Array metadata requires nonempty names, paths and units")
    return value


def _path(root, name):
    """Resolve local source files without following paths outside the source tree."""
    relative = Path(_text(name))
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError("Array paths must be relative to and inside source.root")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _identity(path):
    """Keep aliases of one trajectory from entering multiple dataset splits."""
    info = path.stat()
    return (info.st_dev, info.st_ino) if info.st_ino else path


def _load(path):
    """Load exactly one dense numeric array without arbitrary object unpickling."""
    if path.suffix == ".npy":
        with path.open("rb") as stream:
            if stream.read(6) != b"\x93NUMPY":
                raise ValueError("Expected a single NumPy array")
            stream.seek(0)
            value = np.load(stream, allow_pickle=False)
    elif path.suffix == ".pt":
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if type(tensor) is not torch.Tensor or tensor.layout != torch.strided:
            raise ValueError("Expected a single dense tensor")
        value = tensor.detach().numpy()
    else:
        raise ValueError("Array paths require a .npy or .pt file")
    if value.dtype.kind not in "biuf":
        raise ValueError("Expected a real numeric array")
    return value


@dataclass(frozen=True)
class ArrayCase:
    """One field realization and its schedule in elapsed days."""

    case_id: str
    paths: dict[str, Path]
    times: np.ndarray


class ArraySource:
    """Shared channel and layout contract for the selected ensemble."""

    def __init__(self, root, filename, inputs, targets, steps):
        self.path = _path(root, filename)
        meta = json.loads(
            self.path.read_text(encoding="utf8"), object_pairs_hook=_unique_keys
        )
        if not isinstance(meta, dict):
            raise ValueError("Expected an array manifest object")
        if meta.keys() - {
            "input_axes",
            "target_axes",
            "inputs",
            "targets",
            "timestep_ids",
            "time_unit",
            "cases",
            "coordinate_unit",
        }:
            raise ValueError("Unsupported top-level array metadata")
        if any(c.source not in {"init", "grid", "time", "report"} for c in inputs):
            raise ValueError(
                "Arrays support static inputs and known report features only"
            )
        clocks = [c for c in inputs if c.source == "time"]
        if len(clocks) != 1 or clocks[0].transform not in {"identity", "scale"}:
            raise ValueError(
                "Arrays require one elapsed time input with identity or scale"
            )
        if any(c.source != "restart" for c in targets):
            raise ValueError("Array targets must use restart channels")
        self.schema = {key: value for key, value in meta.items() if key != "cases"}
        self.columns = {}
        self.permutation = {}
        for key, axes, fields in (
            ("inputs", "IJKC", [c for c in inputs if c.source == "init"]),
            ("targets", "IJKTC", targets),
        ):
            order = _text(meta.get(key[:-1] + "_axes"))
            if sorted(order) != sorted(axes):
                raise ValueError(f"Array {key} axes must be a permutation of {axes}")
            self.permutation[key] = tuple(order.index(x) for x in axes)
            specs = meta.get(key)
            if not isinstance(specs, list) or not specs:
                raise ValueError(f"Declare array {key} with keyword and unit")
            names = []
            for spec in specs:
                if not isinstance(spec, dict) or set(spec) != {"keyword", "unit"}:
                    raise ValueError(f"Each {key} channel needs a keyword and unit")
                names.append(_text(spec["keyword"]))
                _text(spec["unit"])
            if len(set(names)) != len(names) or set(names) != {
                c.keyword for c in fields
            }:
                raise ValueError(
                    f"Array {key} must match the configured keywords exactly"
                )
            self.columns[key] = names

        ids = meta.get("timestep_ids")
        if ids != list(steps) or len(steps) < 2 or any(type(i) is not int for i in ids):
            raise ValueError("Array timestep_ids must match the configured reports")
        unit = _text(meta.get("time_unit"))
        units = {"days": 1, "hours": 24, "seconds": 86400}
        if unit not in units:
            raise ValueError("Array time_unit must be days, hours or seconds")
        self.coordinate_unit = meta.get("coordinate_unit")
        cases = meta.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("Declare at least one array case")
        self.cases = {}
        seen = set()
        for case in cases:
            if not isinstance(case, dict) or case.keys() - {
                "id",
                "times",
                "inputs",
                "targets",
                "mask",
                "centers",
            }:
                raise ValueError("Unsupported array case metadata")
            name = _text(case.get("id"))
            times = case.get("times")
            if not isinstance(times, list) or any(
                type(t) not in (int, float) or t < 0 for t in times
            ):
                raise ValueError(
                    "Declare nonnegative elapsed times for each array case"
                )
            # Compute interval features before rounding large elapsed times to model precision.
            days = _elapsed_times(
                [v / units[unit] for v in times], steps, dtype=np.float64
            )
            clock = _report_feature(days, clocks[0])
            if not np.isfinite(clock).all() or not (np.diff(clock) > 0).all():
                raise ValueError("Array times must increase at field precision")
            paths = {key: _path(root, case.get(key)) for key in ("inputs", "targets")}
            for key in ("mask", "centers"):
                if key in case:
                    paths[key] = _path(root, case[key])
            target = _identity(paths["targets"])
            if name in self.cases or target in seen:
                raise ValueError("Duplicate array case ID or target file")
            seen.add(target)
            self.cases[name] = ArrayCase(name, paths, days)
        if seen.intersection(_identity(c.paths["inputs"]) for c in self.cases.values()):
            raise ValueError("Target files cannot be used as static inputs")
        if self.coordinate_unit is not None or any(
            "centers" in c.paths for c in self.cases.values()
        ):
            _text(self.coordinate_unit)
            if any("centers" not in c.paths for c in self.cases.values()):
                raise ValueError("Coordinate units require centers for every case")

    def load(self, case):
        """Gather each active row by IJK before sharing simulator feature transforms."""
        arrays = {}
        for key in ("inputs", "targets"):
            raw = _load(case.paths[key])
            order = self.permutation[key]
            if raw.ndim != len(order) or raw.dtype.kind == "b":
                raise ValueError(f"Invalid numeric shape or dtype for {key}")
            array = raw.transpose(order)
            if array.shape[-1] != len(self.columns[key]):
                raise ValueError(f"Array {key} width differs from channel declarations")
            arrays[key] = array
        shape = arrays["inputs"].shape[:3]
        if arrays["targets"].shape[:-1] != (*shape, len(case.times)):
            raise ValueError("Array targets must align with the input grid and reports")
        if "mask" in case.paths:
            mask = _load(case.paths["mask"])
            if mask.shape != shape or mask.dtype.kind != "b":
                raise ValueError("Array mask must be a boolean IJK grid")
            active = torch.from_numpy(mask)
        else:
            active = torch.ones(shape, dtype=torch.bool)
        logical = _logical_indices(active)
        indices = tuple(logical.numpy().T)
        if "centers" in case.paths:
            unit = self.coordinate_unit
            xyz = _load(case.paths["centers"])
            if xyz.shape != (*shape, 3) or xyz.dtype.kind == "b":
                raise ValueError("Array centers must have shape (I,J,K,3)")
            centers = torch.from_numpy(xyz[indices].astype(np.float64))
        else:
            unit = "index"
            centers = logical.double()
        grid = ReservoirGridData(
            grid_shape=shape,
            active_mask=active,
            logical_indices=logical,
            cell_centers=centers,
            coordinate_units=(unit,) * 3,
            cell_measure=torch.ones(len(logical)),
            cell_measure_semantics="uniform",
            source="array_fields",
        )
        inputs = arrays["inputs"][indices]
        targets = arrays["targets"][indices]
        static = dict(zip(self.columns["inputs"], inputs.T, strict=True))
        dynamic = dict(zip(self.columns["targets"], targets.T, strict=True))
        return grid, static, dynamic
