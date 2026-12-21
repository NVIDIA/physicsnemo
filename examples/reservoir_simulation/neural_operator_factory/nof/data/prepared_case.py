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

"""Canonical active-cell case payload for generic reservoir preparation.

The simulator reader stays in ``sim_utils``. This module adapts its public
dictionary output into named tensors and provides dense and point views without
embedding Norne dimensions, field choices, or well data in shared code.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from nof.data.prepared_artifact import (
    PreparedCaseArtifact,
    file_sha256,
)
from nof.data.reservoir_grid import (
    ReservoirGridData,
    reservoir_grid_from_sim_utils,
)

__all__ = [
    "FieldChannel",
    "PreparedReservoirCase",
    "case_from_ecl_reader",
    "load_prepared_case",
    "load_reservoir_grid",
    "reservoir_grid_from_ecl_reader",
    "write_prepared_case",
    "write_reservoir_grid",
]

_CASE_SCHEMA_VERSION = 1
_GRID_SCHEMA_VERSION = 1
_FACE_TRAN_KEYS = ("TRANX", "TRANY", "TRANZ")
_GRID_INIT_KEYS = ("INTEHEAD", "PORV", *_FACE_TRAN_KEYS, "TRANNNC")
_GRID_EGRID_KEYS = ("COORD", "ZCORN", "FILEHEAD", "NNC1", "NNC2")


def _atomic_torch_save(
    path: Path, payload: Mapping[str, Any], *, overwrite: bool
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(handle)
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _name(value: Any, label: str) -> str:
    result = str(value).strip()
    if not result:
        raise ValueError(f"{label} must be nonempty")
    return result


def _fingerprint(value: Any, label: str) -> str:
    result = _name(value, label).lower()
    if len(result) != 64 or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise ValueError(f"{label} must be a SHA-256 digest")
    return result


@dataclass(frozen=True)
class FieldChannel:
    """One simulator quantity or declared derived feature, in saved model order."""

    name: str
    source: str
    keyword: Optional[str] = None
    transform: str = "identity"
    floor: Optional[float] = None
    divisor: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, "channel name"))
        source = str(self.source).strip().lower()
        if source not in {"init", "restart", "time", "report", "grid", "schedule"}:
            raise ValueError(f"Unknown field channel source {source!r}")
        object.__setattr__(self, "source", source)
        if source == "time":
            if self.keyword is not None:
                raise ValueError("time channel must not declare a keyword")
        else:
            if self.keyword is None:
                raise ValueError(f"{source} channel requires a keyword")
            keyword = _name(self.keyword, "keyword")
            object.__setattr__(self, "keyword", keyword)
        transform = str(self.transform).strip().lower()
        transforms = {
            "init": {"identity", "log10", "active_max"},
            "restart": {"identity", "log10"},
            "time": {"identity", "log10", "scale"},
            "report": {"identity"},
            "grid": {"minmax"} if self.keyword in ("X", "Y", "Z") else {"identity"},
            "schedule": {"identity"},
        }
        if transform not in transforms[source]:
            raise ValueError(f"Invalid {source} transform {transform!r}")
        if source == "report" and self.keyword not in {"INDEX", "FRACTION", "NEXT_DT"}:
            raise ValueError("Report keyword must be INDEX, FRACTION, or NEXT_DT")
        if source == "grid" and self.keyword not in {"X", "Y", "Z", "ACTNUM"}:
            raise ValueError("Grid keyword must be X, Y, Z, or ACTNUM")
        if source == "schedule":
            from nof.data.schedule_rasters import SCHEDULE_KEYWORDS

            if self.keyword not in SCHEDULE_KEYWORDS:
                raise ValueError(f"Unknown schedule raster {self.keyword!r}")
        if transform == "scale":
            divisor = self.divisor
            if (
                isinstance(divisor, bool)
                or not isinstance(divisor, (int, float))
                or not np.isfinite(divisor)
                or divisor <= 0
            ):
                raise ValueError(
                    "Scaled time requires a finite positive divisor in days"
                )
            object.__setattr__(self, "divisor", float(divisor))
        elif self.divisor is not None:
            raise ValueError("divisor is valid only for a scaled clock")
        object.__setattr__(self, "transform", transform)
        if transform == "log10":
            floor = 1e-30 if self.floor is None else float(self.floor)
            if not np.isfinite(floor) or floor <= 0:
                raise ValueError("log10 channel floor must be finite and positive")
            object.__setattr__(self, "floor", floor)
        elif self.floor is not None:
            raise ValueError("floor is valid only for a log10 channel")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the channel source and the transform applied during preparation."""
        return {
            "name": self.name,
            "source": self.source,
            "keyword": self.keyword,
            "transform": self.transform,
            "floor": self.floor,
            **({"divisor": self.divisor} if self.divisor is not None else {}),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FieldChannel":
        """Rebuild and validate a channel specification from its saved fields."""
        return cls(**dict(payload))


def _apply_transform(values: np.ndarray, channel: FieldChannel) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"channel {channel.name!r} contains non-finite values")
    if channel.transform == "log10":
        result = np.log10(np.maximum(result, channel.floor)).astype(np.float32)
    elif channel.transform == "active_max":
        maximum = result.max()
        if maximum <= 0 or result.min() < 0:
            raise ValueError(
                f"Channel {channel.name!r} needs nonnegative active values and a positive maximum"
            )
        result = result / maximum
    elif channel.transform == "minmax":
        low, high = result.min(), result.max()
        result = (result - low) / (high - low) if high > low else np.zeros_like(result)
    elif channel.transform == "scale":
        result = result / channel.divisor
    return result


def _report_feature(time_values: np.ndarray, channel: FieldChannel) -> np.ndarray:
    """Derive forcing on the selected physical clock before any forecast slicing."""
    if channel.source == "time":
        values = time_values
    elif channel.source != "report":
        raise ValueError("Report features require a time or report channel")
    elif channel.keyword == "NEXT_DT":
        # Forcing at report i predicts i+1. The final report has no successor.
        values = np.diff(time_values, append=time_values[-1:])
    else:
        values = np.arange(len(time_values), dtype=np.float32)
        if channel.keyword == "FRACTION":
            values /= max(len(time_values) - 1, 1)
    return _apply_transform(values, channel)


def active_cell_vector(values: Any, grid: ReservoirGridData, label: str) -> np.ndarray:
    """Return simulator values in prepared active-cell order."""
    array = np.asarray(values).reshape(-1)
    if array.size == grid.num_active:
        result = array
    elif array.size == int(np.prod(grid.grid_shape)):
        mask = grid.active_mask.permute(2, 1, 0).reshape(-1).cpu().numpy()
        result = array[mask]
    else:
        raise ValueError(
            f"{label} has {array.size} cells; expected {grid.num_active} active "
            f"or {int(np.prod(grid.grid_shape))} full-grid values"
        )
    return result


def _restart_steps(
    raw: Mapping[Any, Any],
    keywords: Sequence[str],
    timestep_ids: Sequence[int],
    *,
    require_time: bool,
    simulator_days: bool = False,
) -> Tuple[Dict[str, Sequence[Any]], np.ndarray]:
    """Normalize both public EclReader restart return layouts."""
    steps = tuple(int(value) for value in timestep_ids)
    if not steps or any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError("timestep_ids must be nonempty, unique, and increasing")

    if all(keyword in raw for keyword in keywords):
        series = {keyword: raw[keyword] for keyword in keywords}
        counts = {keyword: len(series[keyword]) for keyword in keywords}
        if len(set(counts.values())) != 1:
            raise ValueError(f"restart keyword step counts differ: {counts}")
        count = next(iter(counts.values()))
        if any(step < 0 or step >= count for step in steps):
            raise ValueError(
                f"requested restart indices {steps} outside available 0..{count - 1}"
            )
        selected = {
            keyword: [series[keyword][step] for step in steps] for keyword in keywords
        }
        if simulator_days:
            headers = raw.get("DOUBHEAD")
            if headers is None or len(headers) != count:
                raise ValueError("Missing DOUBHEAD elapsed simulator days")
            return selected, _simulator_days([headers[step] for step in steps])
        times = raw.get("TIME")
        if times is None or np.shape(times) != (count,):
            if require_time:
                raise ValueError(
                    "restart TIME must contain one elapsed time per report"
                )
            times = steps
        else:
            times = [times[step] for step in steps]
        return selected, _elapsed_times(times, steps)

    by_step = {}
    for key, value in raw.items():
        try:
            by_step[int(key)] = value
        except (TypeError, ValueError):
            continue
    missing_steps = [step for step in steps if step not in by_step]
    if missing_steps:
        raise ValueError(f"restart output is missing timestep(s) {missing_steps}")
    selected = {keyword: [] for keyword in keywords}
    times = []
    for step in steps:
        payload = by_step[step]
        missing = [keyword for keyword in keywords if keyword not in payload]
        if missing:
            raise KeyError(f"restart timestep {step} is missing keyword(s) {missing}")
        for keyword in keywords:
            selected[keyword].append(payload[keyword])
        if simulator_days:
            times.append(payload.get("DOUBHEAD"))
            continue
        if require_time and payload.get("TIME") is None:
            raise ValueError(f"restart timestep {step} is missing elapsed TIME")
        times.append(payload.get("TIME", float(step)))
    if simulator_days:
        return selected, _simulator_days(times)
    return selected, _elapsed_times(times, steps)


def _simulator_days(headers: Sequence[Any]) -> np.ndarray:
    """Read DOUBHEAD[0] from the simulation origin at native precision."""
    if any(h is None or np.size(h) == 0 for h in headers):
        raise ValueError("Missing DOUBHEAD elapsed simulator days")
    days = np.array([np.asarray(h).reshape(-1)[0] for h in headers], dtype=np.float64)
    if not np.isfinite(days).all() or np.any(days < 0) or np.any(np.diff(days) <= 0):
        raise ValueError(
            "DOUBHEAD elapsed simulator days must be finite, nonnegative and increasing"
        )
    return days


def _elapsed_times(
    times: Sequence[Any], steps: Sequence[int], *, dtype=np.float32
) -> np.ndarray:
    """Validate physical time before exposing it as a model input."""
    try:
        values = np.asarray(times, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError("restart TIME must contain numeric elapsed times") from exc
    if values.shape != (len(steps),) or not np.isfinite(values).all():
        raise ValueError("restart TIME must contain one finite elapsed time per report")
    if np.any(values[1:] <= values[:-1]):
        raise ValueError("restart TIME must increase strictly across selected reports")
    return values


@dataclass(frozen=True)
class PreparedReservoirCase:
    """One realization in simulator active-cell order."""

    case_id: str
    inputs: Tensor
    targets: Tensor
    timestep_ids: Tuple[int, ...]
    time_values: Tensor
    input_channels: Tuple[FieldChannel, ...]
    target_channels: Tuple[FieldChannel, ...]
    grid_fingerprint: str
    source_fingerprint: Optional[str] = None
    schedule_fingerprint: Optional[str] = None
    schedule_support: Optional[Tensor] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _name(self.case_id, "case_id"))
        if self.inputs.ndim != 3 or self.targets.ndim != 3:
            raise ValueError(
                "case tensors must have shape (active_cells, time, channels)"
            )
        if self.inputs.shape[:2] != self.targets.shape[:2]:
            raise ValueError("case input and target cell/time dimensions differ")
        if self.inputs.shape[0] < 1 or self.inputs.shape[1] < 1:
            raise ValueError("case tensors must contain cells and timesteps")
        if not torch.is_floating_point(self.inputs) or not torch.is_floating_point(
            self.targets
        ):
            raise TypeError("case input and target tensors must be floating point")
        if not bool(torch.isfinite(self.inputs).all()) or not bool(
            torch.isfinite(self.targets).all()
        ):
            raise ValueError("case input and target tensors must be finite")
        input_channels = tuple(self.input_channels)
        target_channels = tuple(self.target_channels)
        if len(input_channels) != self.inputs.shape[-1]:
            raise ValueError("input channel declarations do not match tensor width")
        if len(target_channels) != self.targets.shape[-1]:
            raise ValueError("target channel declarations do not match tensor width")
        for channels, label in ((input_channels, "input"), (target_channels, "target")):
            names = tuple(channel.name for channel in channels)
            if len(set(names)) != len(names):
                raise ValueError(f"case repeats a {label} channel name")
        if any(channel.source != "restart" for channel in target_channels):
            raise ValueError("target channels must come from restart fields")
        if any(channel.source == "report" for channel in input_channels):
            clocks = [channel for channel in input_channels if channel.source == "time"]
            if len(clocks) != 1 or clocks[0].transform not in {"identity", "scale"}:
                raise ValueError(
                    "Report features require exactly one identity or scaled time input"
                )
        object.__setattr__(self, "input_channels", input_channels)
        object.__setattr__(self, "target_channels", target_channels)
        steps = tuple(int(value) for value in self.timestep_ids)
        if len(steps) != self.inputs.shape[1] or any(
            b <= a for a, b in zip(steps, steps[1:])
        ):
            raise ValueError("timestep_ids must match the increasing tensor time axis")
        object.__setattr__(self, "timestep_ids", steps)
        if tuple(self.time_values.shape) != (len(steps),):
            raise ValueError("time_values must match timestep_ids")
        if not torch.is_floating_point(self.time_values) or not bool(
            torch.isfinite(self.time_values).all()
        ):
            raise ValueError("time_values must be a finite floating tensor")
        object.__setattr__(
            self,
            "grid_fingerprint",
            _fingerprint(self.grid_fingerprint, "grid_fingerprint"),
        )
        schedule_cols = [
            i
            for i, channel in enumerate(input_channels)
            if channel.source == "schedule"
        ]
        if schedule_cols:
            support = self.schedule_support
            if (
                support is None
                or support.dtype != torch.bool
                or support.shape != self.inputs.shape[:2]
            ):
                raise ValueError(
                    "Schedule features require a Boolean completion support mask for each cell and report"
                )
            if self.schedule_fingerprint is None:
                raise ValueError(
                    "Schedule features require the declared schedule fingerprint"
                )
            object.__setattr__(
                self,
                "schedule_fingerprint",
                _fingerprint(self.schedule_fingerprint, "schedule_fingerprint"),
            )
            for col in schedule_cols:
                if bool(torch.any(self.inputs[..., col][~support] != 0)):
                    raise ValueError(
                        "Schedule raster contains values outside declared completions"
                    )
        elif self.schedule_fingerprint is not None or self.schedule_support is not None:
            raise ValueError(
                "Unexpected schedule metadata for a case without schedule inputs"
            )
        if self.source_fingerprint is not None:
            object.__setattr__(
                self,
                "source_fingerprint",
                _fingerprint(self.source_fingerprint, "source_fingerprint"),
            )
        if len(steps) > 1 and bool(
            (self.time_values[1:] <= self.time_values[:-1]).any()
        ):
            raise ValueError("time_values must be strictly increasing")


def case_from_ecl_reader(
    reader: Any,
    grid: ReservoirGridData,
    *,
    case_id: str,
    timestep_ids: Sequence[int],
    input_channels: Sequence[FieldChannel],
    target_channels: Sequence[FieldChannel],
    source_fingerprint: Optional[str] = None,
    schedule=None,
    schedule_fingerprint: Optional[str] = None,
) -> PreparedReservoirCase:
    """Read configured fields through an existing ``sim_utils.EclReader``."""
    inputs = tuple(input_channels)
    targets = tuple(target_channels)
    if not inputs or not targets:
        raise ValueError("case preparation requires input and target channels")
    if any(channel.source != "restart" for channel in targets):
        raise ValueError("target channels must come from restart fields")

    init_keywords = tuple(
        dict.fromkeys(channel.keyword for channel in inputs if channel.source == "init")
    )
    restart_keywords = tuple(
        dict.fromkeys(
            channel.keyword
            for channel in inputs + targets
            if channel.source == "restart"
        )
    )
    init_data = reader.read_init(list(init_keywords)) if init_keywords else {}
    missing_init = [keyword for keyword in init_keywords if keyword not in init_data]
    if missing_init:
        raise KeyError(f"INIT output is missing keyword(s) {missing_init}")
    require_time = any(channel.source == "time" for channel in inputs)
    schedule_keys = [
        channel.keyword for channel in inputs if channel.source == "schedule"
    ]
    simulator_days = bool(schedule_keys) or any(
        channel.transform == "scale" for channel in inputs
    )
    requested_keys = list(restart_keywords)
    if simulator_days and "DOUBHEAD" not in requested_keys:
        requested_keys.append("DOUBHEAD")
    if require_time:
        from sim_utils import EclReader

        # Numbered ECLIPSE restart files carry the report date in INTEHEAD.
        # Other reader adapters can return elapsed TIME directly.
        if isinstance(reader, EclReader) and "INTEHEAD" not in requested_keys:
            requested_keys.append("INTEHEAD")
    raw_restart = reader.read_restart(requested_keys)
    restart, time_values = _restart_steps(
        raw_restart,
        restart_keywords,
        timestep_ids,
        require_time=require_time,
        simulator_days=simulator_days,
    )
    schedule_support = None
    schedule_values = {}
    if schedule_keys:
        from nof.data.schedule_rasters import schedule_rasters

        if schedule is None or schedule_fingerprint is None:
            raise ValueError(
                "Schedule channels require a fingerprinted simulator deck schedule"
            )
        schedule_values, schedule_support = schedule_rasters(
            schedule, grid.logical_indices, time_values, schedule_keys
        )

    return case_from_fields(
        grid,
        case_id=case_id,
        timestep_ids=timestep_ids,
        input_channels=inputs,
        target_channels=targets,
        source_fingerprint=source_fingerprint,
        init_data=init_data,
        restart=restart,
        time_values=time_values,
        schedule_values=schedule_values,
        schedule_support=schedule_support,
        schedule_fingerprint=schedule_fingerprint,
    )


def case_from_fields(
    grid: ReservoirGridData,
    *,
    case_id: str,
    timestep_ids: Sequence[int],
    input_channels: Sequence[FieldChannel],
    target_channels: Sequence[FieldChannel],
    source_fingerprint: Optional[str],
    init_data: Mapping,
    restart: Mapping,
    time_values: np.ndarray,
    schedule_values=None,
    schedule_support=None,
    schedule_fingerprint=None,
) -> PreparedReservoirCase:
    """Apply one field ordering and transform policy to both source formats."""
    inputs, targets = tuple(input_channels), tuple(target_channels)

    def materialize(channel: FieldChannel) -> np.ndarray:
        if channel.source in {"init", "grid"}:
            if channel.source == "init":
                vector = active_cell_vector(
                    init_data[channel.keyword], grid, channel.keyword
                )
            elif channel.keyword == "ACTNUM":
                vector = np.ones(grid.num_active, dtype=np.float32)
            else:
                vector = grid.cell_centers[
                    :, ("X", "Y", "Z").index(channel.keyword)
                ].numpy()
            vector = _apply_transform(vector, channel)
            return np.broadcast_to(
                vector[:, None], (grid.num_active, len(timestep_ids))
            )
        elif channel.source == "schedule":
            values = schedule_values[channel.keyword]
        elif channel.source in {"time", "report"}:
            return np.broadcast_to(
                _report_feature(time_values, channel)[None, :],
                (grid.num_active, len(timestep_ids)),
            )
        else:
            columns = [
                active_cell_vector(value, grid, f"{channel.keyword} restart")
                for value in restart[channel.keyword]
            ]
            values = np.stack(columns, axis=1)
        return _apply_transform(values, channel)

    input_tensor = torch.from_numpy(
        np.stack([materialize(channel) for channel in inputs], axis=-1).copy()
    )
    target_tensor = torch.from_numpy(
        np.stack([materialize(channel) for channel in targets], axis=-1).copy()
    )
    return PreparedReservoirCase(
        case_id=case_id,
        inputs=input_tensor,
        targets=target_tensor,
        timestep_ids=tuple(timestep_ids),
        time_values=torch.from_numpy(time_values),
        input_channels=inputs,
        target_channels=targets,
        grid_fingerprint=grid.fingerprint,
        source_fingerprint=source_fingerprint,
        schedule_fingerprint=schedule_fingerprint,
        schedule_support=None
        if schedule_support is None
        else torch.as_tensor(schedule_support),
    )


def _grid_transmissibilities(
    init_data: Mapping[str, np.ndarray], egrid_data: Mapping[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Return measured weights only when they cover every retained connection."""
    active = np.asarray(init_data["PORV"]) > 0
    nnc1, nnc2 = egrid_data["NNC1"], egrid_data["NNC2"]
    if nnc1.ndim != 1 or nnc1.shape != nnc2.shape:
        raise ValueError("NNC1 and NNC2 must be paired connection endpoint vectors")
    if nnc1.size and any(
        not np.issubdtype(ids.dtype, np.integer)
        or np.any(ids < 1)
        or np.any(ids > active.size)
        for ids in (nnc1, nnc2)
    ):
        raise ValueError("NNC1 and NNC2 must contain one-based grid cell indices")

    observed = {}
    n_active = np.count_nonzero(active)
    for key in (*_FACE_TRAN_KEYS, "TRANNNC"):
        values = np.asarray(init_data.get(key, ()))
        if not values.size:
            continue
        count = nnc1.size if key == "TRANNNC" else n_active
        if values.shape != (count,):
            raise ValueError(
                f"{key} must have {count} entries, got shape {values.shape}"
            )
        observed[key] = values
    if not observed:
        return {}

    shape = tuple(int(n) for n in init_data["INTEHEAD"][8:11])
    active_grid = active.reshape(shape, order="F")
    required = set()
    for axis, key in enumerate(_FACE_TRAN_KEYS):
        # Grid omits vertical faces for a single matrix/fracture layer pair.
        if axis == 2 and shape[2] == 2 and egrid_data["FILEHEAD"][5] in (1, 2):
            continue
        planes = np.moveaxis(active_grid, axis, 0)
        if np.any(planes[:-1] & planes[1:]):
            required.add(key)
    if nnc1.size and np.any(active[nnc1 - 1] & active[nnc2 - 1]):
        required.add("TRANNNC")

    # An observed keyword may apply only to faces outside the active grid.
    if required.isdisjoint(observed):
        return {}
    missing = required.difference(observed)
    if missing:
        raise ValueError(
            "incomplete transmissibility for active connections; missing "
            + ", ".join(sorted(missing))
        )
    if nnc1.size and "TRANNNC" not in observed:
        # Grid masks inactive NNCs after assembling its full connection vector.
        observed["TRANNNC"] = np.full(nnc1.size, np.nan)
    return observed


def reservoir_grid_from_ecl_reader(
    reader: Any,
    *,
    coordinate_units: Tuple[str, str, str] = (
        "simulator_length_unit",
        "simulator_length_unit",
        "simulator_length_unit",
    ),
    source_fingerprint: Optional[str] = None,
    require_hydraulic: bool = False,
) -> ReservoirGridData:
    """Build the canonical grid by composing existing EclReader and Grid APIs."""
    from sim_utils import Grid

    if require_hydraulic:
        from nof.data.hydraulic_source import read_hydraulic_grid_inputs

        init_data, egrid_data = read_hydraulic_grid_inputs(reader)
    else:
        init_data = reader.read_init(list(_GRID_INIT_KEYS))
        egrid_data = reader.read_egrid(list(_GRID_EGRID_KEYS))
    required_init = ("INTEHEAD", "PORV")
    required_egrid = ("COORD", "ZCORN", "FILEHEAD")
    missing = [
        f"INIT:{key}"
        for key in required_init
        if key not in init_data or np.asarray(init_data[key]).size == 0
    ] + [
        f"EGRID:{key}"
        for key in required_egrid
        if key not in egrid_data or np.asarray(egrid_data[key]).size == 0
    ]
    if missing:
        raise ValueError(f"simulator grid output is missing required data: {missing}")
    egrid_data = {key: np.asarray(egrid_data.get(key, ())) for key in _GRID_EGRID_KEYS}
    grid_init = {key: init_data[key] for key in required_init}
    grid_init.update(_grid_transmissibilities(init_data, egrid_data))
    return reservoir_grid_from_sim_utils(
        Grid(grid_init, egrid_data),
        coordinate_units=coordinate_units,
        source_fingerprint=source_fingerprint,
    )


def write_hydraulic_properties(root: Path, grid: ReservoirGridData, key: str) -> None:
    """Store one distinct realization's PV and linear T without duplicating its topology."""
    path = root / "hydraulics" / f"{key}.pt"
    if not path.exists():
        _atomic_torch_save(
            path,
            {"pore_volume": grid.cell_measure, "transmissibility": grid.edge_weights},
            overwrite=False,
        )


def load_hydraulic_properties(
    root: Path,
    grid: ReservoirGridData,
    key: str,
    shared_key: str,
) -> tuple[Tensor, Tensor]:
    """Verify the requested realization's properties on the already loaded support."""
    if key != shared_key:
        path = root / "hydraulics" / f"{key}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        grid = replace(
            grid,
            cell_measure=payload["pore_volume"],
            edge_weights=payload["transmissibility"],
        )
        if grid.fingerprint != key:
            raise ValueError(
                "Hydraulic property fingerprint differs from prepared content"
            )
    if grid.cell_measure is None or (
        grid.edges is not None and grid.edge_weights is None
    ):
        raise ValueError("Prepared hydraulic properties are incomplete")
    return grid.cell_measure, (
        grid.edge_weights if grid.edges is not None else grid.cell_measure.new_empty(0)
    )


def write_reservoir_grid(
    path: Path, grid: ReservoirGridData, *, overwrite: bool = False
) -> None:
    """Persist the validated grid using a weights-only-loadable tensor mapping."""
    payload = {
        "schema_version": _GRID_SCHEMA_VERSION,
        "grid_shape": grid.grid_shape,
        "active_mask": grid.active_mask.cpu(),
        "logical_indices": grid.logical_indices.cpu(),
        "cell_centers": grid.cell_centers.cpu(),
        "cell_measure": grid.cell_measure.cpu(),
        "edges": None if grid.edges is None else grid.edges.cpu(),
        "edge_weights": None if grid.edge_weights is None else grid.edge_weights.cpu(),
        "cell_measure_semantics": grid.cell_measure_semantics,
        "connectivity_semantics": grid.connectivity_semantics,
        "edge_weight_semantics": grid.edge_weight_semantics,
        "has_non_neighbor_connections": grid.has_non_neighbor_connections,
        "coordinate_units": grid.coordinate_units,
        "source": grid.source,
        "source_fingerprint": grid.source_fingerprint,
        "grid_fingerprint": grid.fingerprint,
    }
    _atomic_torch_save(Path(path), payload, overwrite=overwrite)


def load_reservoir_grid(
    path: Path, *, expected_fingerprint: Optional[str] = None
) -> ReservoirGridData:
    """Load a persisted grid and verify its semantic fingerprint."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.pop("schema_version", None) != _GRID_SCHEMA_VERSION:
        raise ValueError("unsupported prepared grid schema")
    recorded = payload.pop("grid_fingerprint", None)
    grid = ReservoirGridData(**payload)
    if recorded != grid.fingerprint:
        raise ValueError("prepared grid fingerprint does not match its content")
    if expected_fingerprint is not None and recorded != expected_fingerprint:
        raise ValueError("prepared grid does not match the requested geometry")
    return grid


def write_prepared_case(
    root: Path,
    relative_path: str,
    case: PreparedReservoirCase,
    grid: ReservoirGridData,
    *,
    overwrite: bool = False,
) -> PreparedCaseArtifact:
    """Write one case and its deduplicated semantic grid artifact."""
    if case.grid_fingerprint != grid.fingerprint:
        raise ValueError("case and grid fingerprints differ")
    if case.source_fingerprint is None:
        raise ValueError("prepared case writing requires a source_fingerprint")
    root = Path(root)
    grid_path = root / "geometry" / f"{grid.fingerprint}.pt"
    if grid_path.exists():
        load_reservoir_grid(grid_path, expected_fingerprint=grid.fingerprint)
    else:
        write_reservoir_grid(grid_path, grid)
    case_path = root / relative_path
    try:
        portable = case_path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            "prepared case path must remain inside its artifact root"
        ) from exc
    payload = {
        "schema_version": _CASE_SCHEMA_VERSION,
        "case_id": case.case_id,
        "inputs": case.inputs.cpu(),
        "targets": case.targets.cpu(),
        "timestep_ids": case.timestep_ids,
        "time_values": case.time_values.cpu(),
        "input_channels": [channel.to_dict() for channel in case.input_channels],
        "target_channels": [channel.to_dict() for channel in case.target_channels],
        "grid_fingerprint": case.grid_fingerprint,
        "source_fingerprint": case.source_fingerprint,
    }
    if case.schedule_support is not None:
        payload["schedule_support"] = case.schedule_support.cpu()
        payload["schedule_fingerprint"] = case.schedule_fingerprint
    _atomic_torch_save(case_path, payload, overwrite=overwrite)
    return PreparedCaseArtifact(
        case_id=case.case_id,
        artifact=portable.as_posix(),
        artifact_sha256=file_sha256(case_path),
        geometry_fingerprint=grid.fingerprint,
        source_fingerprint=case.source_fingerprint,
    )


def load_prepared_case(
    path: Path, *, record: Optional[PreparedCaseArtifact] = None
) -> PreparedReservoirCase:
    """Load one case, validating its manifest identity when supplied."""
    path = Path(path)
    if record is not None and file_sha256(path) != record.artifact_sha256:
        raise ValueError(f"prepared case {record.case_id} byte digest does not match")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.pop("schema_version", None) != _CASE_SCHEMA_VERSION:
        raise ValueError("unsupported prepared case schema")
    payload["input_channels"] = tuple(
        FieldChannel.from_dict(value) for value in payload["input_channels"]
    )
    payload["target_channels"] = tuple(
        FieldChannel.from_dict(value) for value in payload["target_channels"]
    )
    result = PreparedReservoirCase(**payload)
    if record is not None and (
        result.case_id != record.case_id
        or result.grid_fingerprint != record.geometry_fingerprint
        or result.source_fingerprint != record.source_fingerprint
    ):
        raise ValueError(f"prepared case {record.case_id} identity does not match")
    return result
