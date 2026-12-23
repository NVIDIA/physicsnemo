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

"""Join simulator wells to a prepared field corpus and fit training-only scalers."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import torch

from nof.data.prepare import discover_simulator_cases, fingerprint_source_files
from nof.data.prepared_artifact import file_sha256, load_prepared_manifest
from nof.data.prepared_case import load_prepared_case, load_reservoir_grid
from nof.data.well_scalers import fit_well_scalers, well_response_eligibility
from nof.data.well_schedule import (
    ANALYTIC_CONNECTION_POLICY,
    apply_completion_schedule,
    controls_for_report,
    read_well_schedule,
)
from nof.data.well_source import read_well_steps
from nof.data.well_summary import apply_summary_responses


def _write(path, payload):
    """Write strict portable JSON, including literal nulls for missing references."""
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(payload, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


def _checked_case(root, record, case_id):
    """Check the indexed file and confirm the case identity inside the payload."""
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root) or file_sha256(path) != record["sha256"]:
        raise ValueError(f"Well case artifact differs from its manifest: {case_id}")
    with path.open(encoding="utf-8") as stream:
        case = json.load(stream)
    if case["case_id"] != case_id:
        raise ValueError(f"Well case identity does not match {case_id}")
    return case


def _verified_index(root, field_manifest):
    """Verify that the well and field artifacts refer to the same corpus."""
    with (root / "manifest.json").open(encoding="utf-8") as stream:
        index = json.load(stream)
    if (
        index["schema_version"] != 1
        or index["field_manifest_fingerprint"] != field_manifest.fingerprint
        or index["splits"] != {k: list(v) for k, v in field_manifest.splits.items()}
    ):
        raise ValueError("Well corpus does not match the requested field manifest")
    return index


def load_well_scalers(well_root, field_manifest_path):
    """Verify the scaler file, fit population and field identity before use."""
    root = Path(well_root).resolve()
    field = load_prepared_manifest(Path(field_manifest_path))
    index = _verified_index(root, field)
    info = index["temporal_scaling"]
    if info is None:
        return None
    path = (root / info["path"]).resolve()
    if not path.is_relative_to(root) or file_sha256(path) != info["sha256"]:
        raise ValueError("Well scaler digest differs from its manifest")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["source_identity"] != {
        "manifest_sha256": file_sha256(Path(field_manifest_path))
    } or bundle["fit_case_ids"] != list(field.splits["train"]):
        raise ValueError("Scaler provenance differs from the training corpus")
    return bundle


def load_well_case(well_root, field_manifest, case_id, *, analytic_completions=False):
    """Load one verified case using the identity of the prepared field manifest."""
    root = Path(well_root).resolve()
    index = _verified_index(root, field_manifest)
    record = index["cases"][case_id]
    case = _checked_case(root, record, case_id)
    expected = next(
        (c.geometry_fingerprint for c in field_manifest.cases if c.case_id == case_id),
        None,
    )
    if (
        expected is None
        or record["geometry_fingerprint"] != expected
        or (
            field_manifest.geometry_policy == "per_realization"
            and case.get("geometry_fingerprint") != expected
        )
    ):
        raise ValueError(
            f"Well completions belong to a different field geometry for {case_id}"
        )
    if [step["timestep_id"] for step in case["steps"]] != list(
        field_manifest.timestep_ids
    ):
        raise ValueError("Well and field report identities differ")
    if analytic_completions and "analytic_connection_policy" not in case:
        # Earlier corpora retained the source declarations but did not bind
        # their open/shut status to the per-report connection rows.
        apply_completion_schedule(case["steps"], case["schedule_context"])
    elif (
        analytic_completions
        and case["analytic_connection_policy"] != ANALYTIC_CONNECTION_POLICY
    ):
        raise ValueError("Unrecognized analytic connection status policy")
    return case


def validate_well_completion_rows(steps, logical_indices):
    """Check that each distinct restart completion still selects its physical IJK."""
    coordinates = {}
    for step in steps:
        for well in step["wells"]:
            for completion in well["completions"]:
                row, ijk = completion["cell"], list(completion["ijk"])
                if (
                    type(row) is not int
                    or not 0 <= row < len(logical_indices)
                    or len(ijk) != 3
                    or any(type(i) is not int for i in ijk)
                    or coordinates.setdefault(row, ijk) != ijk
                ):
                    raise ValueError("Invalid case-local well completion row or IJK")
    if coordinates and logical_indices[list(coordinates)].tolist() != list(
        coordinates.values()
    ):
        raise ValueError("Well completion IJK differs from its case-local active row")


def _build_steps(source, field, grid, source_root, response_source):
    """Align the controls, completions, and physical reference fields of one case."""
    channels = {c.keyword.lower(): i for i, c in enumerate(field.target_channels)}
    gas = "sgas" in channels
    if (
        len(channels) != len(field.target_channels)
        or set(channels)
        != ({"pressure", "swat", "sgas"} if gas else {"pressure", "swat"})
        or any(
            c.transform != "identity" or c.source != "restart"
            for c in field.target_channels
        )
    ):
        raise ValueError(
            "Well preparation needs physical PRESSURE/SWAT targets with optional SGAS"
        )
    days, states, files, context = read_well_schedule(
        source.deck_path, source_root, gas=gas
    )
    steps = read_well_steps(
        source.source_files[3:],
        field.timestep_ids,
        grid.logical_indices,
        gas=gas,
        read_responses=response_source == "restart",
    )
    if [s["timestep_id"] for s in steps] != list(field.timestep_ids):
        raise ValueError("Restart well blocks do not match selected field report IDs")
    response_info = {"source": response_source}
    if response_source == "summary":
        paths, details = apply_summary_responses(
            source.deck_path, steps, gas=gas, source_root=source_root
        )
        response_info.update(details)
        if paths:
            response_info["source_fingerprint"] = fingerprint_source_files(
                paths, root=source_root
            )
    else:
        response_info["source_fingerprint"] = source.source_fingerprint
    profile = "three_phase_v1" if gas else "oil_water_v1"
    for i, step in enumerate(steps):
        time = step["time_days"]
        if any(c.source == "time" for c in field.input_channels) and not math.isclose(
            time - steps[0]["time_days"],
            float(field.time_values[i] - field.time_values[0]),
            rel_tol=1e-6,
            abs_tol=1e-5,
        ):
            raise ValueError("Elapsed time differs between the well and field reports")
        controls = controls_for_report(days, states, time)
        for well in step["wells"]:
            name = well["name"]
            if name not in controls:
                raise ValueError(
                    f"Missing declared schedule control for {source.case_id}/{name} at day {time}"
                )
            control = controls[name]
            role = "PRD" if well["role"] == "producer" else "INJ"
            if control["kind"] != role or control["inj_phase"] != well["inj_phase"]:
                raise ValueError(
                    f"Declared and restart well role or injection phase differ for {name} at day {time}"
                )
            well["control"] = control
            for completion in well["completions"]:
                row = completion["cell"]
                completion["fields"] = {
                    key: float(field.targets[row, i, column])
                    for key, column in channels.items()
                }
            well["response_eligible"] = well_response_eligibility(well, profile)
    return (
        steps,
        profile,
        context,
        response_info,
        fingerprint_source_files(tuple(files), root=source_root),
    )


def prepare_well_corpus(
    source_root,
    field_root,
    well_root,
    *,
    response_source="summary",
    feedback_fluid=None,
    feedback_scaling="observed_role",
    feedback_source=None,
):
    """Build an immutable, case-local well corpus using the field split and reports."""
    if feedback_scaling not in {"observed_role", "completion_raster"}:
        raise ValueError("Unknown BHP scaling policy")
    if feedback_source not in {None, "off", "analytic", "learned"}:
        raise ValueError("Unknown well feedback source")
    learned = feedback_source == "learned"
    if (
        feedback_scaling == "completion_raster"
        and feedback_fluid is None
        and not learned
    ):
        raise ValueError("Completion-raster BHP scaling needs case.feedback_fluid")
    if response_source not in {"summary", "restart"}:
        raise ValueError("response_source must be 'summary' or 'restart'")
    if not all((source_root, field_root, well_root)):
        raise ValueError(
            "Set the simulator, prepared field and well output directories"
        )
    source_root, field_root, output = (
        Path(value).resolve() for value in (source_root, field_root, well_root)
    )
    if output.is_relative_to(source_root) or output.is_relative_to(field_root):
        raise ValueError(
            "The well output must be outside the simulator and field directories"
        )
    if output.exists():
        raise FileExistsError(f"Well output already exists: {output}")
    field_path = field_root / "manifest.json"
    manifest = load_prepared_manifest(field_path)
    if manifest.simulator_format == "array_fields":
        raise ValueError("Array corpora are field-only. Use well=off.")
    sources = discover_simulator_cases(
        source_root, case_ids=[record.case_id for record in manifest.cases]
    )
    by_id = {src.case_id: src for src in sources}
    splits = {key: list(ids) for key, ids in manifest.splits.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".preparing-wells-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "corpus"
        (stage / "cases").mkdir(parents=True)
        feedback = None
        if feedback_fluid is not None or learned:
            from nof.data.analytic_inputs import FeedbackPreparation

            feedback = FeedbackPreparation(
                None if learned else feedback_fluid, stage, manifest, feedback_scaling
            )
        records = {}
        profiles = set()
        for index, record in enumerate(manifest.cases):
            src = by_id[record.case_id]
            if record.source_fingerprint != src.source_fingerprint:
                raise ValueError(
                    f"Simulator source differs from field preparation for {record.case_id}"
                )
            case_path = (field_root / record.artifact).resolve()
            if not case_path.is_relative_to(field_root):
                raise ValueError("Field case resolves outside its artifact directory")
            field = load_prepared_case(case_path, record=record)
            grid = load_reservoir_grid(
                field_root / "geometry" / f"{record.geometry_fingerprint}.pt",
                expected_fingerprint=record.geometry_fingerprint,
            )
            if (
                field.timestep_ids != manifest.timestep_ids
                or tuple(c.name for c in field.target_channels)
                != manifest.target_channel_names
            ):
                raise ValueError(
                    "Prepared field case disagrees with manifest reports or targets"
                )
            steps, phase, context, response_info, schedule_hash = _build_steps(
                src, field, grid, source_root, response_source
            )
            if (
                field.schedule_fingerprint is not None
                and schedule_hash != field.schedule_fingerprint
            ):
                raise ValueError(
                    f"Declared schedule differs from prepared field inputs for {record.case_id}"
                )
            if feedback is not None and not learned:
                apply_completion_schedule(steps, context)
            profiles.add(phase)
            rel = f"cases/{index:06d}.json"
            _write(
                stage / rel,
                {
                    "case_id": record.case_id,
                    **(
                        {"geometry_fingerprint": record.geometry_fingerprint}
                        if manifest.geometry_policy == "per_realization"
                        else {}
                    ),
                    "steps": steps,
                    "schedule_context": context,
                    **(
                        {"analytic_connection_policy": ANALYTIC_CONNECTION_POLICY}
                        if feedback is not None and not learned
                        else {}
                    ),
                },
            )
            records[record.case_id] = {
                "path": rel,
                "sha256": file_sha256(stage / rel),
                "schedule_fingerprint": schedule_hash,
                "responses": response_info,
                "geometry_fingerprint": record.geometry_fingerprint,
                "well_count": len({w["name"] for s in steps for w in s["wells"]}),
            }
            if feedback is not None:
                static = feedback.add_case(
                    src, grid, steps, phase, index, record.geometry_fingerprint, context
                )
                if static is not None:
                    records[record.case_id][
                        "pressure_static" if learned else "analytic_static"
                    ] = static
        if len(profiles) != 1:
            raise ValueError("Well phase profiles differ across the corpus")
        phase = profiles.pop()
        training = (
            (k, _checked_case(stage, records[k], k)["steps"]) for k in splits["train"]
        )
        scaling = fit_well_scalers(
            training,
            splits=splits,
            phase_profile=phase,
            manifest_sha256=file_sha256(field_path),
        )
        scaler_info = None
        if scaling is not None:
            scaler_path = stage / "temporal_scaling.pt"
            torch.save(scaling, scaler_path)
            scaler_info = {"path": scaler_path.name, "sha256": file_sha256(scaler_path)}
        _write(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "dataset_id": manifest.dataset_id,
                "phase_profile": phase,
                "response_source": response_source,
                "field_manifest_fingerprint": manifest.fingerprint,
                "splits": splits,
                "timestep_ids": list(manifest.timestep_ids),
                "cases": records,
                "temporal_scaling": scaler_info,
                **(
                    {
                        "pressure_feedback"
                        if learned
                        else "analytic_feedback": feedback.manifest_record()
                    }
                    if feedback is not None
                    else {}
                ),
                "response_mask": "declared_and_realized_free_responses_v1",
            },
        )
        if output.exists():
            raise FileExistsError(f"Well output already exists: {output}")
        os.rename(stage, output)
    return output
