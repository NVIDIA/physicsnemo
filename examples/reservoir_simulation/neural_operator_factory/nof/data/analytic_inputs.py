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

"""Prepare causal material properties and pressure-channel statistics for well feedback."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from nof.data.ecl_records import read_ecl_records, read_restart_reports
from nof.data.prepared_artifact import file_sha256
from nof.data.prepared_case import active_cell_vector


def read_fluid_input(path):
    """Read shared METRIC table definitions plus optional explicit region assignments."""
    from wells.analytic import load_fluid_spec

    spec = load_fluid_spec(path)
    uniform = spec.pop("uniform_regions", {})
    if not isinstance(uniform, dict) or set(uniform) - {"PVTNUM", "SATNUM"}:
        raise ValueError("uniform_regions accepts PVTNUM and SATNUM")
    if any(type(region) is not int or region < 1 for region in uniform.values()):
        raise ValueError("Uniform region IDs must be positive integers")
    return spec, uniform


def _seed_rs(paths, seed_id):
    """Read dissolved gas from the initial forecast report in either restart layout."""
    for path in paths:
        unified = path.suffix.upper() == ".UNRST"
        split_id = None if unified else int(path.suffix[2:])
        if not unified and split_id != seed_id:
            continue
        reports = read_restart_reports(
            path, split_id, {"SEQNUM": "INTE", "RS": "float"}
        )
        for position, (_, arrays) in enumerate(reports):
            if (position if unified else split_id) == seed_id:
                if "RS" not in arrays:
                    raise ValueError(
                        f"{path.name}: missing dissolved gas RS at the forecast seed"
                    )
                return arrays["RS"]
    raise ValueError(f"Missing forecast seed report {seed_id}")


def prepare_case_static(source, grid, seed_id, fluid, uniform):
    """Join simulator region arrays and initial composition to canonical active cells."""
    init = source.source_files[1]
    result = {}
    groups = {"PVTNUM": "pvt_regions", "SATNUM": "scal_regions"}
    for key, array in read_ecl_records(
        init, dict.fromkeys(groups, "INTE"), reject={"LGR", "LGRHEADI"}
    ):
        if key in result:
            raise ValueError(f"{init.name}: duplicate {key}")
        values = active_cell_vector(array, grid, key).astype(np.int64)
        if key in uniform and (values != uniform[key]).any():
            raise ValueError(f"{key} differs from its declared uniform value")
        result[key] = torch.from_numpy(values)
    for key, group in groups.items():
        if key not in result:
            if key not in uniform:
                raise ValueError(
                    f"Missing {key} in INIT. Supply the actual uniform region explicitly when applicable."
                )
            result[key] = torch.full((grid.num_active,), uniform[key], dtype=torch.long)
        if any(str(i) not in fluid[group] for i in torch.unique(result[key]).tolist()):
            raise ValueError(f"{key} refers to an undefined material region")
    if fluid["phase_profile"] == "three_phase_v1":
        data = _seed_rs(source.source_files[3:], seed_id)
        rs = active_cell_vector(data, grid, "RS").astype(np.float64)
        if not np.isfinite(rs).all() or (rs < 0).any() or (rs >= 1e19).any():
            raise ValueError("Invalid dissolved gas RS at the forecast origin")
        result["RS_INIT"] = torch.from_numpy(rs)
    return result


class GaugeStatistics:
    """Fit the two sparse pressure planes from completed cells in training cases."""

    def __init__(self, policy="observed_role"):
        if policy not in {"observed_role", "completion_raster"}:
            raise ValueError("Unknown BHP scaling policy")
        self.policy = policy
        self.moments = {name: (0, 0.0, 0.0) for name in ("WBHP_PRD", "WBHP_INJ")}

    def update(self, steps, completion_rows=None):
        """Accumulate pressures on the selected training population."""
        if self.policy == "completion_raster":
            self._update_completion_raster(steps, completion_rows)
            return
        for step in steps:
            for well in step["wells"]:
                value = well["responses"].get("wbhp")
                weight = len({c["cell"] for c in well["completions"]})
                if (
                    not weight
                    or value is None
                    or value <= 0
                    or not math.isfinite(value)
                ):
                    continue
                key = {"producer": "WBHP_PRD", "injector": "WBHP_INJ"}[well["role"]]
                n, mean, m2 = self.moments[key]
                total = n + weight
                delta = value - mean
                self.moments[key] = (
                    total,
                    mean + delta * weight / total,
                    m2 + delta * delta * n * weight / total,
                )

    def _update_completion_raster(self, steps, support):
        """Include physical zeros on all scheduled slots, including absent owners."""
        from wells.pressure_feedback import CHANNELS, completion_gauges

        if support is None:
            raise ValueError("Completion-raster scaling requires declared well support")
        if not support or not steps:
            return
        weights = torch.tensor(
            [len(rows) for rows in support.values()], dtype=torch.float64
        )
        count = int(weights.sum()) * len(steps)
        if not count:
            return
        values = torch.tensor(
            [completion_gauges(step, support) for step in steps], dtype=torch.float64
        )
        means = (values * weights[None, :, None]).sum((0, 1)) / count
        sums = ((values - means).square() * weights[None, :, None]).sum((0, 1))
        for name, mean, squared in zip(
            CHANNELS, means.tolist(), sums.tolist(), strict=True
        ):
            n, previous, m2 = self.moments[name]
            total = n + count
            delta = mean - previous
            self.moments[name] = (
                total,
                previous + delta * count / total,
                m2 + squared + delta * delta * n * count / total,
            )

    def finish(self):
        """Return population statistics with unit scaling for constant or empty channels."""
        result = {}
        for key, (count, mean, m2) in self.moments.items():
            std = math.sqrt(m2 / count) if count else 0.0
            if self.policy == "completion_raster":
                # The sparse completion sample uses Bessel's correction and FP32 storage.
                std = math.sqrt(m2 / max(1, count - 1))
                mean, std = (
                    float(np.float32(mean)),
                    float(np.float32(std if std > 1e-6 else 1.0)),
                )
            result[key] = {
                "count": count,
                "mean": mean,
                "std": std if std >= 1e-8 else 1.0,
            }
        return result


class FeedbackPreparation:
    """Fit pressure planes and optionally prepare the analytic solver's material inputs."""

    def __init__(self, path, stage, manifest, scaling_policy="observed_role"):
        self.fluid = None
        if path is not None:
            from wells.analytic import AnalyticBHP

            self.fluid, self.uniform = read_fluid_input(path)
            AnalyticBHP(self.fluid, phase_profile=self.fluid["phase_profile"])
            self.path = stage / "analytic_fluid.json"
            self.path.write_text(
                json.dumps(self.fluid, allow_nan=False), encoding="utf-8"
            )
        self.stage = stage
        self.seed = manifest.timestep_ids[0]
        self.train_cases = tuple(manifest.splits["train"])
        self.stats = GaugeStatistics(scaling_policy)

    def add_case(self, source, grid, steps, phase, index, geometry, context):
        """Persist the causal properties and update pressure statistics on training cases."""
        static = {}
        if self.fluid is not None:
            if self.fluid["phase_profile"] != phase:
                raise ValueError("Supplied fluid phases differ from the prepared case")
            static = prepare_case_static(
                source, grid, self.seed, self.fluid, self.uniform
            )
        support = None
        if self.stats.policy == "completion_raster":
            from nof.data.schedule_rasters import declared_completion_rows

            support = declared_completion_rows(context, grid.logical_indices)
            owner_rows = {name: set(rows) for name, rows in support.items()}
            for step in steps:
                for well in step["wells"]:
                    if any(
                        c["cell"] not in owner_rows.get(well["name"], ())
                        for c in well["completions"]
                    ):
                        raise ValueError(
                            "Restart completion is missing from declared BHP raster support"
                        )
        if source.case_id in self.train_cases:
            self.stats.update(steps, support)
        if support is not None:
            static["completion_rows"] = support
        if not static:
            return None
        rel = f"cases/{index:06d}_feedback.pt"
        torch.save(
            {
                "case_id": source.case_id,
                "geometry": geometry,
                "seed_id": self.seed,
                "static": static,
            },
            self.stage / rel,
        )
        return {
            "path": rel,
            "sha256": file_sha256(self.stage / rel),
            "active_cells": grid.num_active,
        }

    def manifest_record(self):
        """Describe the exact fluid inputs and pressure statistics used by the rollout."""
        return {
            "schema_version": 1,
            "seed_id": self.seed,
            "fit_case_ids": list(self.train_cases),
            "channel_stats": self.stats.finish(),
            **(
                {"scaling_policy": self.stats.policy}
                if self.stats.policy != "observed_role"
                else {}
            ),
            **(
                {"fluid": {"path": self.path.name, "sha256": file_sha256(self.path)}}
                if self.fluid is not None
                else {"pressure_unit": "bar"}
            ),
        }


def _checked_path(root, record):
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root) or file_sha256(path) != record["sha256"]:
        raise ValueError(
            "Prepared pressure feedback artifact differs from its manifest"
        )
    return path


def _feedback_inputs(well_root, field_manifest, scaling_policy, *, learned):
    """Verify the shared train-only gauge contract and bind the case-static reader."""
    from nof.data.prepare_wells import _verified_index

    root = Path(well_root).resolve()
    index = _verified_index(root, field_manifest)
    data = index.get("analytic_feedback")
    analytic = data is not None
    if not analytic and learned:
        data = index.get("pressure_feedback")
    if not isinstance(data, dict):
        if learned:
            raise ValueError(
                "Prepare the well corpus with case.well_feedback=learned to enable learned feedback"
            )
        raise ValueError(
            "Prepare the well corpus with case.feedback_fluid to enable analytic feedback"
        )
    # Earlier analytic corpora only admitted METRIC input and do not have a unit key.
    if data.get("pressure_unit", "bar" if analytic else None) != "bar":
        raise ValueError("Prepared feedback requires BHP in bar")
    if (
        scaling_policy not in {"observed_role", "completion_raster"}
        or data.get("scaling_policy", "observed_role") != scaling_policy
    ):
        raise ValueError(
            "Prepared BHP scaling policy differs from the requested profile"
        )
    if (
        data["schema_version"] != 1
        or data["fit_case_ids"] != list(field_manifest.splits["train"])
        or data["seed_id"] != field_manifest.timestep_ids[0]
    ):
        raise ValueError("Pressure feedback scaling population or seed differs")
    stats = data["channel_stats"]
    if set(stats) != {"WBHP_PRD", "WBHP_INJ"} or any(
        type(row["count"]) is not int
        or row["count"] < 0
        or not math.isfinite(row["mean"])
        or not math.isfinite(row["std"])
        or row["std"] <= 0
        for row in stats.values()
    ):
        raise ValueError("Invalid pressure-channel statistics")

    geometries = {
        case.case_id: case.geometry_fingerprint for case in field_manifest.cases
    }

    def read_static(case_id):
        """Return verified static values and their active-cell count for one realization."""
        record = index["cases"][case_id]
        if record["geometry_fingerprint"] != geometries[case_id]:
            raise ValueError("Pressure feedback geometry differs from the field corpus")
        key = "analytic_static" if analytic else "pressure_static"
        if key not in record:
            raise ValueError(f"Missing prepared feedback support for {case_id}")
        receipt = record[key]
        payload = torch.load(
            _checked_path(root, receipt), weights_only=True, map_location="cpu"
        )
        if (
            payload["case_id"] != case_id
            or payload["geometry"] != record["geometry_fingerprint"]
            or payload["seed_id"] != data["seed_id"]
        ):
            raise ValueError("Pressure feedback case, geometry or seed differs")
        return payload["static"], receipt["active_cells"]

    return root, index, data, read_static


def load_learned_feedback_inputs(
    well_root, field_manifest, *, scaling_policy="observed_role"
):
    """Load METRIC gauge scaling and optional scheduled support without opening fluid tables."""
    _, _, data, read_static = _feedback_inputs(
        well_root, field_manifest, scaling_policy, learned=True
    )

    def support(case_id):
        """Return case-local seed support for the completion-raster policy."""
        if scaling_policy == "observed_role":
            return {}
        values, _ = read_static(case_id)
        if "completion_rows" not in values:
            raise ValueError(f"Missing declared BHP completion rows for {case_id}")
        return values["completion_rows"]

    return data["channel_stats"], support


def load_feedback_inputs(well_root, field_manifest, *, scaling_policy="observed_role"):
    """Verify fluid, train-only scalers and the case-local material assignments."""
    root, index, data, read_static = _feedback_inputs(
        well_root, field_manifest, scaling_policy, learned=False
    )
    fluid = json.loads(_checked_path(root, data["fluid"]).read_text(encoding="utf-8"))
    if fluid["phase_profile"] != index["phase_profile"]:
        raise ValueError("Analytic fluid phases differ from the well corpus")

    def read_case(case_id):
        """Return verified per-active-cell properties for the analytic solver."""
        values, active_cells = read_static(case_id)
        keys = {"PVTNUM", "SATNUM"}
        if fluid["phase_profile"] == "three_phase_v1":
            keys.add("RS_INIT")
        expected = keys | (
            {"completion_rows"} if scaling_policy == "completion_raster" else set()
        )
        if set(values) != expected or any(
            values[key].shape != (active_cells,) for key in keys
        ):
            raise ValueError(
                "Analytic feedback static rows differ from prepared geometry"
            )
        return values

    return fluid, data["channel_stats"], read_case
