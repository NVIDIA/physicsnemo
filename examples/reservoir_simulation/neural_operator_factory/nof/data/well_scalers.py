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

"""Calibrate the temporal well head from the prepared training realizations."""

import math
import re
from collections.abc import Iterable, Mapping, Sequence

import torch

from nof.data.splits import manifest_case_splits

_CONTROL_MODES = (
    "NONE",
    "SHUT",
    "ORAT",
    "WRAT",
    "GRAT",
    "LRAT",
    "RESV",
    "BHP",
    "THP",
    "RATE",
    "GRUP",
    "CRAT",
)
_CONTROL_KEYS = {
    "ORAT": "orat",
    "WRAT": "wrat",
    "GRAT": "grat",
    "LRAT": "lrat",
    "RESV": "resv",
    "RATE": "inj_rate",
    "BHP": "bhp_limit",
}
_PINNED = {"wbhp": "BHP", "wopr": "ORAT", "wwpr": "WRAT", "wgpr": "GRAT"}


def _phases(phase_profile):
    """Select the phase order used by the operator and the temporal response head."""
    if phase_profile == "oil_water_v1":
        return ["oil", "water"]
    if phase_profile == "three_phase_v1":
        return ["oil", "water", "gas"]
    raise ValueError(f"Unknown well phase profile: {phase_profile}")


def well_feature_schema(phase_profile):
    """Describe the ordered mean-feature contract accepted by the temporal head."""
    phases = _phases(phase_profile)
    gas = "gas" in phases
    fields = ["pressure", "swat"] + (["sgas"] if gas else [])
    controls = [key for key in _CONTROL_KEYS.values() if key != "grat" or gas]
    field_means = ["pressure_mean_bar", "swat_mean"] + (["sgas_mean"] if gas else [])
    injectants = ["water", "gas", "oil"] if gas else ["water", "oil"]
    names = field_means + [
        "connection_factor_sum",
        "depth_mean_m",
        "datum_offset_mean_m",
        "completion_count",
        "is_producer",
        "is_injector",
        "declared_open",
    ]
    names += ["injection_" + name for name in injectants] + [
        "time_days",
        "delta_time_days",
    ]
    names += ["mode_" + mode for mode in _CONTROL_MODES if mode != "GRAT" or gas]
    names += [column for key in controls for column in (key, key + "_known")]
    target_keys = list(_PINNED)[: len(phases) + 1]
    targets = ["BHP"] + [name.upper() for name in target_keys[1:]]
    units = ["bar"] + ["m3/day"] * len(phases)
    moments = [
        f"{field}_connection_{stat}" + ("_bar" if field == "pressure" else "")
        for stat in ("mean", "spread")
        for field in fields
    ]
    return {
        "phase_schema": {
            "version": "well_phase_schema_v1",
            "name": phase_profile,
            "active_phases": phases,
            "completion_fields": fields,
            "target_names": targets,
            "target_keys": target_keys,
            "output_order": ["bhp", *phases],
            "response_units": units,
            "control_names": controls,
            "base_feature_names": names,
            "injection_codes": [1, 2, 3] if gas else [1, 3],
            "connection_moment_names": moments,
        },
        "feature_names": names,
        "target_names": targets,
        "response_units": units,
        "scoring_policy": {
            "version": "well_scoring_policy_v1",
            "name": "portable_reference_v1",
            "min_reference_bhp_bar": None,
            "comparison": "strict_greater_than",
            "initial_report_scored": False,
        },
    }


def well_response_eligibility(well: Mapping, phase_profile: str) -> dict[str, bool]:
    """Mark free, observed responses with both scheduled and binding controls.

    BHP applies to producers and injectors. Production rates apply to producers.
    A liquid total constraint leaves its individual phases free. A report without
    a known supported binding mode supplies no verifiable free responses.
    """
    modes = (well["control"]["mode"], well["active_control"])
    control = well["control"]
    role_matches = (control["kind"] == "PRD" and well["role"] == "producer") or (
        control["kind"] == "INJ"
        and well["role"] == "injector"
        and control["inj_phase"] == well["inj_phase"]
    )
    flowing = (
        role_matches
        and control["status"] == "OPEN"
        and well["observed_status"] == "OPEN"
        and all(mode in _CONTROL_KEYS for mode in modes)
        and any(connection["open"] for connection in well["completions"])
    )
    eligible = {}
    for key in list(_PINNED)[: len(_phases(phase_profile)) + 1]:
        value = well["responses"].get(key)
        pressure = key == "wbhp"
        eligible[key] = (
            flowing
            and (pressure or well["control"]["kind"] == "PRD")
            and _PINNED[key] not in modes
            and value is not None
            and math.isfinite(value)
            and (value > 0 if pressure else value >= 0)
        )
    return eligible


def _metadata_row(well, time, delta, phase):
    """Build the static and declared-schedule part of one well feature row."""
    connections = well["completions"]
    if not connections:
        return None
    count = len(connections)
    depth = sum(c["depth"] for c in connections) / count
    factors = [c["cf"] for c in connections]
    if any(factor < 0 for factor in factors):
        raise ValueError("Completion connection factors must be nonnegative")
    control = well["control"]
    mode = control["mode"]
    status = control["status"]
    kind = control["kind"]
    if status not in {"OPEN", "SHUT", "STOP"} or kind not in {"PRD", "INJ"}:
        raise ValueError("Unsupported declared well status or role")
    if mode not in {*_CONTROL_KEYS, "NONE", "SHUT"}:
        raise ValueError(f"Unsupported well control mode: {mode}")
    injectant = control["inj_phase"]
    gas = "gas" in phase["active_phases"]
    if not gas and (mode == "GRAT" or injectant == "GAS"):
        raise ValueError("Gas control contradicts oil-water phase profile")
    if status == "OPEN" and mode not in {"NONE", "SHUT"}:
        if kind == "INJ" and (
            mode not in {"RATE", "BHP"} or injectant not in {"OIL", "WATER", "GAS"}
        ):
            raise ValueError("Incompatible injector control mode or phase")
        if kind == "PRD" and mode == "RATE":
            raise ValueError("RATE requires an injector")
    row = [
        sum(factors),
        depth,
        depth - well["datum_depth"],
        count,
        kind == "PRD",
        kind == "INJ",
        status == "OPEN",
    ]
    row += [
        kind == "INJ" and injectant == name
        for name in (("WATER", "GAS", "OIL") if gas else ("WATER", "OIL"))
    ]
    row += [time, delta]
    row += [mode == name for name in _CONTROL_MODES if name != "GRAT" or gas]
    bound = _CONTROL_KEYS.get(mode)
    history_keys = ["orat", "wrat"] + (["grat"] if gas else [])
    history = (
        mode == "RESV"
        and control.get("resv") is None
        and control.get("source", "WCONHIST") == "WCONHIST"
    )
    if (
        history
        and status == "OPEN"
        and not all(
            control.get(key) is not None
            and math.isfinite(control[key])
            and control[key] >= 0
            for key in history_keys
        )
    ):
        raise ValueError("A history RESV control requires all declared phase rates")
    for name in phase["control_names"]:
        value = control.get(name)
        applicable = (name in history_keys) if history else (name == bound)
        known = applicable and value is not None and math.isfinite(value) and value >= 0
        if name == "bhp_limit" and known:
            known = value > 0
        if applicable and not known and status == "OPEN":
            raise ValueError(f"Missing declared target for {mode}")
        row.extend((value if known else 0.0, known))
    if not all(math.isfinite(value) for value in row):
        raise ValueError("Nonfinite completion state or declared feature")
    return row


def build_well_features(
    step: Mapping,
    phase_profile: str,
    *,
    delta_time_days: float,
    completion_fields: Mapping[str, torch.Tensor],
) -> tuple[tuple[str, ...], torch.Tensor, torch.Tensor]:
    """Gather model-supplied physical state at each well's current completions.

    Supply one vector per field in prepared active-cell order. At rollout steps
    after the initial state, these are the field model's predictions. The
    returned names, feature rows and valid mask share the report's well order.
    Wells with no completions have a zero row and a false validity flag.
    """
    schema = well_feature_schema(phase_profile)
    phase = schema["phase_schema"]
    fields = phase["completion_fields"]
    if not torch.compiler.is_compiling():
        if set(completion_fields) != set(fields):
            raise ValueError(
                f"Supply exactly these physical active-cell fields: {fields}"
            )
        ref = completion_fields[fields[0]]
        for name in fields:
            value = completion_fields[name]
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise ValueError(
                    f"{name}: expected a floating-point active-cell tensor"
                )
            if value.ndim != 1:
                raise ValueError(
                    f"{name}: Expected tensor of shape (N,) but got tensor of shape {tuple(value.shape)}"
                )
            if value.shape != ref.shape:
                raise ValueError(
                    f"{name}: Expected tensor of shape {tuple(ref.shape)} "
                    f"but got tensor of shape {tuple(value.shape)}"
                )
            if value.dtype != ref.dtype or value.device != ref.device:
                raise ValueError("Completion fields must share dtype and device")
    ref = completion_fields[fields[0]]
    time = step["time_days"]
    if (
        not math.isfinite(time)
        or not math.isfinite(delta_time_days)
        or delta_time_days < 0
    ):
        raise ValueError("Expected finite time and a nonnegative report interval")
    wells = step["wells"]
    names = tuple(well["name"] for well in wells)
    if len(set(names)) != len(names):
        raise ValueError("Well names must be unique within a report")
    width = len(schema["feature_names"])
    counts, cells, metadata = [], [], []
    for well in wells:
        connections = well["completions"]
        counts.append(len(connections))
        cells.extend(c["cell"] for c in connections)
        values = _metadata_row(well, time, delta_time_days, phase)
        metadata.append(values if values is not None else [0.0] * (width - len(fields)))
    if any(type(cell) is not int or not 0 <= cell < ref.numel() for cell in cells):
        raise ValueError("Completion cell is outside the supplied active-cell fields")
    valid = torch.tensor([n > 0 for n in counts], dtype=torch.bool, device=ref.device)
    dtype = torch.promote_types(ref.dtype, torch.float32)
    if not cells:
        return names, ref.new_zeros((len(wells), width), dtype=dtype), valid
    indices = torch.tensor(cells, device=ref.device)
    values = torch.stack(
        [completion_fields[key].index_select(0, indices) for key in fields], dim=1
    ).to(dtype)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Nonfinite predicted state at a well completion")
    counts_t = torch.tensor(counts, device=ref.device)
    owners = torch.arange(len(wells), device=ref.device).repeat_interleave(
        counts_t, output_size=len(cells)
    )
    sums = values.new_zeros((len(wells), len(fields))).index_add(0, owners, values)
    means = sums / counts_t.clamp_min(1).unsqueeze(1)
    return names, torch.cat([means, means.new_tensor(metadata)], dim=1), valid


def fit_well_scalers(
    training_cases: Iterable[tuple[str, Sequence[Mapping]]],
    *,
    splits: Mapping,
    phase_profile: str,
    manifest_sha256: str,
) -> dict | None:
    """Fit the head's phase-ordered feature moments and masked response RMS.

    Each pair contains a realization ID and report records in chronological order.
    Training features use physical completion fields, with a separate eligibility
    mask for targets. The fit includes eligible training observations at the
    initial report; forecast metrics start after the initial state.
    A training population without completion rows produces no scaler artifact.
    """
    if re.fullmatch(r"[a-f0-9]{64}", manifest_sha256) is None:
        raise ValueError("Expected the SHA-256 digest of the field manifest")
    declared = manifest_case_splits({"version": 1, "splits": splits})
    train_ids = declared["train"]
    if not train_ids:
        raise ValueError("A nonempty training split is required")
    schema = well_feature_schema(phase_profile)
    phase = schema["phase_schema"]
    keys = phase["target_keys"]
    size = len(schema["feature_names"])
    mean = torch.zeros(size, dtype=torch.float64)
    m2 = torch.zeros_like(mean)
    count = 0
    response_square = torch.zeros(len(keys), dtype=torch.float64)
    response_counts = torch.zeros(len(keys), dtype=torch.int64)
    seen = set()
    for case_id, steps in training_cases:
        if case_id not in train_ids or case_id in seen:
            raise ValueError(f"Unexpected or duplicate training case: {case_id}")
        seen.add(case_id)
        rows, response_rows = [], []
        previous_time = None
        for step in steps:
            time = step["time_days"]
            if not math.isfinite(time) or (
                previous_time is not None and time <= previous_time
            ):
                raise ValueError("Well report times must be finite and increasing")
            delta = step.get(
                "delta_time_days",
                0.0 if previous_time is None else time - previous_time,
            )
            if not math.isfinite(delta) or delta < 0:
                raise ValueError("Well report interval must be finite and nonnegative")
            previous_time = time
            for well in step["wells"]:
                metadata = _metadata_row(well, time, delta, phase)
                if metadata is not None:
                    connections = well["completions"]
                    means = [
                        sum(c["fields"][key] for c in connections) / len(connections)
                        for key in phase["completion_fields"]
                    ]
                    rows.append(means + metadata)
                mask = well_response_eligibility(well, phase_profile)
                response_rows.append(
                    [well["responses"][key] if mask[key] else math.nan for key in keys]
                )
        if rows:
            batch = torch.tensor(rows, dtype=torch.float64)
            variance, batch_mean = torch.var_mean(batch, dim=0, correction=0)
            n = len(rows)
            shift = batch_mean - mean
            m2 += variance * n + shift.square() * (count * n / (count + n))
            mean += shift * (n / (count + n))
            count += n
        if response_rows:
            values = torch.tensor(response_rows, dtype=torch.float64)
            valid = torch.isfinite(values)
            response_square += torch.where(valid, values, 0).square().sum(0)
            response_counts += valid.sum(0)
    if seen != set(train_ids):
        raise ValueError("Scaler must consume every declared training realization")
    if not count:
        return None
    std = (m2 / count).sqrt()
    scaling = {
        "center": mean.float(),
        "scale": torch.where(std < 1e-6, 1, std).float(),
        "response_scale": (response_square / response_counts.clamp_min(1))
        .sqrt()
        .clamp_min(1)
        .float(),
        "response_counts": response_counts.double(),
    }
    if not all(torch.isfinite(value).all() for value in scaling.values()):
        raise ValueError("Nonfinite training scaler statistics")
    return {
        "version": "temporal_scaling_v1",
        "fit_case_ids": list(train_ids),
        "source_identity": {"manifest_sha256": manifest_sha256},
        "schema": schema,
        "scaling": scaling,
    }
