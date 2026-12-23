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

"""Configuration-driven preparation for OPM/ECLIPSE and array cases.

The orchestration in this module is deliberately independent of Hydra and of
the concrete simulator reader.  Hydra is a thin entry-point concern, while a
reader factory can be injected by tests or replaced by another compatible
OPM/ECLIPSE reader without changing the artifact contract.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral
from pathlib import Path
from typing import Any, Optional

from nof.data.array_source import ArraySource
from nof.data.prepared_artifact import (
    PreparedDatasetManifest,
    build_prepared_manifest,
    fit_normalization_artifact,
    load_normalization_artifact,
    load_prepared_manifest,
    verify_prepared_case_artifacts,
    write_prepared_manifest,
)
from nof.data.prepared_case import (
    FieldChannel,
    case_from_ecl_reader,
    case_from_fields,
    load_prepared_case,
    reservoir_grid_from_ecl_reader,
    write_hydraulic_properties,
    write_prepared_case,
)
from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.data.query_locations import normalize_query_locations, validate_query_bounds
from nof.data.reservoir_grid import (
    DEFAULT_GEOMETRY_TOLERANCE,
    select_grid_representation,
)
from nof.data.splits import partition_cases

__all__ = [
    "DiscoveredSimulatorCase",
    "PreparationResult",
    "discover_simulator_cases",
    "fingerprint_source_files",
    "prepare_reservoir_corpus",
    "resolve_case_source_files",
]


@dataclass(frozen=True)
class DiscoveredSimulatorCase:
    """One simulator deck and the exact files consumed while preparing it."""

    case_id: str
    deck_path: Path
    source_files: tuple[Path, ...]
    source_fingerprint: str


@dataclass(frozen=True)
class PreparationResult:
    """Verified identities emitted by one completed preparation run."""

    root: Path
    manifest: PreparedDatasetManifest
    report_path: Path


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a sequence")
    return value


def _required(mapping: Mapping[str, Any], key: str, label: str) -> Any:
    value = mapping.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{label}.{key} is required")
    return value


def _channel_specs(values: Any, label: str) -> tuple[FieldChannel, ...]:
    result = []
    for index, value in enumerate(_sequence(values, label)):
        if not isinstance(value, Mapping):
            raise ValueError(f"{label}[{index}] must be a mapping")
        result.append(FieldChannel.from_dict(value))
    if not result:
        raise ValueError(f"{label} must not be empty")
    return tuple(result)


def _integers(values: Any, label: str) -> tuple[int, ...]:
    result = tuple(_sequence(values, label))
    if any(
        isinstance(value, bool) or not isinstance(value, Integral) for value in result
    ):
        raise ValueError(f"{label} must contain integers")
    return tuple(int(value) for value in result)


def resolve_case_source_files(deck_path: Path) -> tuple[Path, ...]:
    """Resolve the deck, INIT, EGRID, and selected restart representation.

    A unified restart is preferred exactly as ``sim_utils.EclReader`` prefers
    it.  Split restart files are used only when no unified restart exists.
    """
    deck = Path(deck_path).resolve()
    if not deck.is_file():
        raise FileNotFoundError(f"simulator deck does not exist: {deck}")
    if deck.suffix.upper() not in {".DATA", ".AFI"}:
        raise ValueError(f"unsupported simulator deck extension: {deck.suffix}")
    base = deck.with_suffix("")
    init_path = deck.with_suffix(".INIT")
    grid_path = deck.with_suffix(".EGRID")
    for path in (init_path, grid_path):
        if not path.is_file():
            raise FileNotFoundError(f"required simulator output does not exist: {path}")
    unified = deck.with_suffix(".UNRST")
    if unified.is_file():
        restart = (unified,)
    else:
        restart = tuple(
            sorted(
                path.resolve()
                for path in deck.parent.glob(f"{base.name}.X[0-9][0-9][0-9][0-9]")
                if path.is_file()
            )
        )
        if not restart:
            raise FileNotFoundError(
                f"no restart output (.UNRST or .X####) exists for {deck}"
            )
    return (deck, init_path.resolve(), grid_path.resolve(), *restart)


def fingerprint_source_files(paths: Sequence[Path], *, root: Path) -> str:
    """Hash portable file identities and bytes without embedding host paths."""
    root = Path(root).resolve()
    resolved = tuple(Path(path).resolve() for path in paths)
    if not resolved:
        raise ValueError("source fingerprint requires at least one file")
    digest = hashlib.sha256()
    for path in sorted(resolved, key=lambda item: item.relative_to(root).as_posix()):
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"source file lies outside discovery root: {path}"
            ) from exc
        if not path.is_file():
            raise FileNotFoundError(f"source file does not exist: {path}")
        name = relative.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def discover_simulator_cases(
    root: Path,
    *,
    patterns: Sequence[str] = ("*.DATA", "*.AFI"),
    recursive: bool = True,
    case_ids: Optional[Sequence[str]] = None,
    max_cases: Optional[int] = None,
    selection_seed: int = 42,
) -> tuple[DiscoveredSimulatorCase, ...]:
    """Discover a deterministic subset and derive relocation-stable IDs.

    Selection happens before related simulator outputs are resolved or hashed.
    This is important for smoke validation on a large corpus: unselected cases
    incur no restart-file I/O.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"simulator source root is not a directory: {root}")
    decks: set[Path] = set()
    for pattern in _sequence(patterns, "source.patterns"):
        pattern = str(pattern).strip()
        if not pattern:
            raise ValueError("source.patterns must not contain an empty pattern")
        iterator = root.rglob(pattern) if recursive else root.glob(pattern)
        decks.update(path.resolve() for path in iterator if path.is_file())
    if not decks:
        raise FileNotFoundError(
            f"no simulator decks matching {tuple(patterns)} were found under {root}"
        )

    by_id: dict[str, Path] = {}
    for deck in sorted(decks, key=lambda path: path.relative_to(root).as_posix()):
        identity = deck.relative_to(root).with_suffix("").as_posix()
        if identity in by_id:
            raise ValueError(
                "multiple simulator decks resolve to duplicate case identity "
                f"{identity!r}"
            )
        by_id[identity] = deck

    selected_ids = _select_ids(
        by_id, case_ids=case_ids, max_cases=max_cases, selection_seed=selection_seed
    )
    result = []
    for case_id in selected_ids:
        deck = by_id[case_id]
        files = resolve_case_source_files(deck)
        result.append(
            DiscoveredSimulatorCase(
                case_id=case_id,
                deck_path=deck,
                source_files=files,
                source_fingerprint=fingerprint_source_files(files, root=root),
            )
        )
    return tuple(result)


def _select_ids(by_id, *, case_ids, max_cases, selection_seed):
    """Apply the same deterministic subset before opening either source format."""
    if case_ids is not None and max_cases is not None:
        raise ValueError("source.case_ids and source.max_cases are mutually exclusive")
    if case_ids is not None:
        selected_ids = tuple(
            str(value) for value in _sequence(case_ids, "source.case_ids")
        )
        if not selected_ids or len(set(selected_ids)) != len(selected_ids):
            raise ValueError("source.case_ids must be nonempty and unique")
        unknown = sorted(set(selected_ids) - set(by_id))
        if unknown:
            raise ValueError(f"source.case_ids contains unknown identities: {unknown}")
        selected_ids = tuple(sorted(selected_ids))
    elif max_cases is not None:
        if isinstance(max_cases, bool) or not isinstance(max_cases, Integral):
            raise ValueError("source.max_cases must be a positive integer")
        max_cases = int(max_cases)
        if max_cases < 1:
            raise ValueError("source.max_cases must be a positive integer")
        candidates = sorted(by_id)
        random.Random(int(selection_seed)).shuffle(candidates)
        selected_ids = tuple(sorted(candidates[:max_cases]))
    else:
        selected_ids = tuple(sorted(by_id))

    return selected_ids


def _reader_factory_default(deck_path: str) -> Any:
    from sim_utils import EclReader

    return EclReader(deck_path)


def _mapping_policy(
    representation_cfg: Mapping[str, Any], training_case_ids: Sequence[str]
) -> tuple[str, Optional[str]]:
    """Resolve the mapping reference against the same split used by the manifest."""
    mapping_cfg = representation_cfg.get("mapping", {})
    if not isinstance(mapping_cfg, Mapping):
        raise ValueError("representation.mapping must be a mapping")
    policy = str(mapping_cfg.get("property_policy", "auto")).strip().lower()
    if policy == "auto":
        policy = (
            "case_local"
            if representation_cfg.get("geometry_policy") == "per_realization"
            else "require_shared"
        )
    if (
        policy == "case_local"
        and representation_cfg.get("geometry_policy") != "per_realization"
    ):
        raise ValueError("case_local properties require per_realization geometry")
    reference_case = mapping_cfg.get("reference_case")
    if policy in {"require_shared", "per_realization", "case_local"}:
        if reference_case is not None:
            raise ValueError(
                "representation.mapping.reference_case must be null when "
                f"property_policy='{policy}'"
            )
        return policy, None

    if policy != "reference_case":
        raise ValueError(
            "representation.mapping.property_policy must be 'auto', 'require_shared', "
            "'reference_case', 'case_local' or 'per_realization'"
        )
    if reference_case is None or not str(reference_case).strip():
        raise ValueError(
            "representation.mapping.reference_case is required when "
            "property_policy='reference_case'"
        )
    reference_case = str(reference_case)
    if reference_case not in training_case_ids:
        raise ValueError(
            "representation.mapping.reference_case must identify a training "
            f"realization, got {reference_case!r}"
        )
    return policy, reference_case


def _write_report(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def prepare_reservoir_corpus(
    config: Mapping[str, Any],
    *,
    reader_factory: Optional[Callable[[str], Any]] = None,
) -> PreparationResult:
    """Prepare and verify one complete, immutable corpus.

    The destination must not exist.  All work happens in a sibling staging
    directory which is atomically renamed only after every verification gate
    succeeds, so a failed run cannot masquerade as a complete corpus.
    """
    if not isinstance(config, Mapping):
        raise TypeError("preparation config must be a mapping")
    query_locations = normalize_query_locations(
        config.get("case", {}).get("query_locations")
    )
    source_cfg = config.get("source", {})
    artifact_cfg = config.get("artifact", {})
    channel_cfg = config.get("channels", {})
    split_cfg = config.get("split", {})
    representation_cfg = config.get("representation", {})
    normalization_cfg = config.get("normalization", {})
    for label, value in (
        ("source", source_cfg),
        ("artifact", artifact_cfg),
        ("channels", channel_cfg),
        ("split", split_cfg),
        ("representation", representation_cfg),
        ("normalization", normalization_cfg),
    ):
        if not isinstance(value, Mapping):
            raise ValueError(f"{label} must be a mapping")

    source_root = Path(_required(source_cfg, "root", "source")).resolve()
    output_root = Path(_required(artifact_cfg, "root", "artifact")).resolve()
    dataset_id = str(_required(artifact_cfg, "dataset_id", "artifact")).strip()
    if output_root.is_relative_to(source_root):
        raise ValueError("artifact.root must be outside source.root")
    read_only_root_cfg = source_cfg.get("read_only_root")
    if read_only_root_cfg is not None:
        read_only_root = Path(read_only_root_cfg).resolve()
        if not source_root.is_relative_to(read_only_root):
            raise ValueError("source.root must be inside source.read_only_root")
        if output_root.is_relative_to(read_only_root):
            raise ValueError("artifact.root must be outside source.read_only_root")
    patterns = tuple(
        str(value)
        for value in _sequence(
            source_cfg.get("patterns", ("*.DATA", "*.AFI")), "source.patterns"
        )
    )
    selection = dict(
        case_ids=source_cfg.get("case_ids"),
        max_cases=source_cfg.get("max_cases"),
        selection_seed=int(source_cfg.get("selection_seed", 42)),
    )
    input_channels = _channel_specs(channel_cfg.get("inputs"), "channels.inputs")
    target_channels = _channel_specs(channel_cfg.get("targets"), "channels.targets")
    timestep_ids = _integers(config.get("timestep_ids"), "timestep_ids")
    array_manifest = source_cfg.get("array_manifest")
    arrays = None
    if array_manifest is not None:
        if reader_factory is not None:
            raise ValueError("Choose either an array manifest or a simulator reader")
        arrays = ArraySource(
            source_root, array_manifest, input_channels, target_channels, timestep_ids
        )
        cases = tuple(
            arrays.cases[name] for name in _select_ids(arrays.cases, **selection)
        )
    else:
        cases = discover_simulator_cases(
            source_root,
            patterns=patterns,
            recursive=bool(source_cfg.get("recursive", True)),
            **selection,
        )
    split_sizes = _integers(split_cfg.get("sizes"), "split.sizes")
    if len(split_sizes) != 3 or any(size < 1 for size in split_sizes):
        raise ValueError("split.sizes must contain positive train, val, and test sizes")
    if sum(split_sizes) != len(cases):
        raise ValueError(
            f"split.sizes sum to {sum(split_sizes)} but discovery found "
            f"{len(cases)} cases"
        )
    held_out = split_cfg.get("held_out_cases")
    if held_out is not None:
        held_out = tuple(
            str(value) for value in _sequence(held_out, "split.held_out_cases")
        )
    split_seed = int(split_cfg.get("seed", 42))
    splits = partition_cases(
        [case.case_id for case in cases],
        sizes=split_sizes,
        held_out_cases=held_out,
        seed=split_seed,
    )
    mapping_policy, mapping_reference_case = _mapping_policy(
        representation_cfg, splits["train"]
    )
    geometry_policy = representation_cfg.get("geometry_policy", "shared")
    if geometry_policy not in {"shared", "per_realization"}:
        raise ValueError(
            "representation.geometry_policy must be shared or per_realization"
        )
    case_geometry = geometry_policy == "per_realization"
    if case_geometry and mapping_reference_case is not None:
        raise ValueError("reference_case requires shared geometry")
    if arrays is not None and mapping_policy not in {"case_local", "require_shared"}:
        raise ValueError(
            "Array fields do not supply hydraulic properties or a reference case"
        )
    if output_root.exists():
        raise FileExistsError(
            f"refusing to replace existing prepared corpus: {output_root}"
        )
    output_root.parent.mkdir(parents=True, exist_ok=True)

    factory = reader_factory or _reader_factory_default
    stage = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.preparing.", dir=output_root.parent
        )
    )
    committed = False
    try:
        requested = str(representation_cfg.get("requested", "auto"))
        atol = float(representation_cfg.get("atol", DEFAULT_GEOMETRY_TOLERANCE))
        rtol = float(representation_cfg.get("rtol", DEFAULT_GEOMETRY_TOLERANCE))
        # Read the reference first. File numbering and manifest/report order
        # still follow discovery, independently of the chosen reference.
        reference_id = mapping_reference_case or splits["train"][0]
        ordered = sorted(
            enumerate(cases), key=lambda item: item[1].case_id != reference_id
        )
        records = {}
        case_reports = {}
        native_shapes = {}
        properties_by_support = {}
        for index, source_case in ordered:
            if arrays is not None:
                source_files = (arrays.path, *source_case.paths.values())
                fingerprint = fingerprint_source_files(source_files, root=source_root)
                grid, static, dynamic = arrays.load(source_case)
            else:
                source_files = source_case.source_files
                fingerprint = source_case.source_fingerprint
                reader = factory(str(source_case.deck_path))
                if mapping_policy == "per_realization":
                    grid = reservoir_grid_from_ecl_reader(
                        reader, require_hydraulic=True
                    )
                else:
                    grid = reservoir_grid_from_ecl_reader(reader)
            decision = select_grid_representation(
                grid, requested=requested, atol=atol, rtol=rtol
            )
            support = grid.support_fingerprint
            properties = grid.fingerprint
            if source_case.case_id == reference_id:
                mapping_grid = grid
                mapping_support = support
                mapping_properties = properties
                layout = decision.layout
            elif not case_geometry and support != mapping_support:
                raise ValueError(
                    "the prepared corpus requires one shared grid support fingerprint"
                )
            elif case_geometry:
                if decision.layout != layout:
                    # Rows are stored in active order for both source layouts.
                    layout = "points"
            elif decision.layout != layout:
                raise ValueError(
                    "automatic representation selection differs across cases; request "
                    "points explicitly or prepare geometrically compatible corpora separately"
                )
            elif (
                mapping_policy == "require_shared" and properties != mapping_properties
            ):
                raise ValueError(
                    "grid support is shared, but mapping properties (cell measure "
                    "or edge weights) differ across realizations; set an explicit "
                    "representation.mapping.property_policy"
                )
            if case_geometry:
                mapping_grid = grid
                expected = properties_by_support.setdefault(support, properties)
                if mapping_policy == "require_shared" and expected != properties:
                    raise ValueError(
                        "Cases on the same support have different mapping properties; "
                        "use auto for geometric mapping or per_realization for hydraulic sources"
                    )
            native_shapes[source_case.case_id] = grid.grid_shape
            schedule = None
            schedule_files = ()
            schedule_fingerprint = None
            if any(channel.source == "schedule" for channel in input_channels):
                from nof.data.well_schedule import read_well_schedule

                # A field-only forecast can retain gas forcing while predicting
                # a subset of the source simulation's state variables.
                schedule = read_well_schedule(source_case.deck_path, source_root)
                schedule_files = tuple(sorted(schedule[2]))
                schedule_fingerprint = fingerprint_source_files(
                    schedule_files, root=source_root
                )
            case_options = dict(
                case_id=source_case.case_id,
                timestep_ids=timestep_ids,
                input_channels=input_channels,
                target_channels=target_channels,
                source_fingerprint=fingerprint,
            )
            if arrays is not None:
                prepared = case_from_fields(
                    mapping_grid,
                    **case_options,
                    init_data=static,
                    restart=dynamic,
                    time_values=source_case.times,
                )
                del static, dynamic
            else:
                prepared = case_from_ecl_reader(
                    reader,
                    mapping_grid,
                    **case_options,
                    schedule=schedule,
                    schedule_fingerprint=schedule_fingerprint,
                )
                del reader
            records[source_case.case_id] = write_prepared_case(
                stage, f"cases/{index:06d}.pt", prepared, mapping_grid
            )
            if mapping_policy == "per_realization":
                if not case_geometry and properties != mapping_properties:
                    write_hydraulic_properties(stage, grid, properties)
                records[source_case.case_id] = replace(
                    records[source_case.case_id], hydraulic_fingerprint=properties
                )
            case_reports[source_case.case_id] = {
                "case_id": source_case.case_id,
                "source_files": [
                    path.relative_to(source_root).as_posix() for path in source_files
                ],
                "source_fingerprint": fingerprint,
                "support_fingerprint": support,
                "realization_property_fingerprint": properties,
                "mapping_geometry_fingerprint": records[
                    source_case.case_id
                ].geometry_fingerprint,
                "representation_reason": decision.reason,
                "max_axis_residual": decision.max_axis_residual,
            }
            if arrays is None:
                case_reports[source_case.case_id]["deck"] = (
                    source_case.deck_path.relative_to(source_root).as_posix()
                )
            if schedule_fingerprint is not None:
                case_reports[source_case.case_id]["schedule_fingerprint"] = (
                    schedule_fingerprint
                )
                case_reports[source_case.case_id]["schedule_files"] = [
                    path.relative_to(source_root).as_posix() for path in schedule_files
                ]
            # Release this realization's reader, fields and geometry before opening the next one.
            del prepared, grid

        manifest = build_prepared_manifest(
            dataset_id=dataset_id,
            representation=layout,
            geometry_atol=atol,
            geometry_rtol=rtol,
            geometry_policy=geometry_policy,
            training_grid_shape=(
                tuple(
                    map(
                        max,
                        zip(*(native_shapes[i] for i in splits["train"]), strict=True),
                    )
                )
                if case_geometry
                else None
            ),
            cases=[records[case.case_id] for case in cases],
            split_sizes=split_sizes,
            held_out_cases=held_out,
            seed=split_seed,
            timestep_ids=timestep_ids,
            input_channel_names=tuple(channel.name for channel in input_channels),
            target_channel_names=tuple(channel.name for channel in target_channels),
            simulator_format="array_fields"
            if arrays is not None
            else str(config.get("simulator_format", "OPM/ECLIPSE")),
        )
        if query_locations is not None:
            validate_query_bounds(
                query_locations,
                manifest.training_grid_shape or native_shapes[reference_id],
            )
        if not case_geometry:
            manifest.require_shared_geometry()
        write_prepared_manifest(stage / "manifest.json", manifest)
        by_id = {record.case_id: record for record in manifest.cases}

        def training_case(case_id):
            return load_prepared_case(
                stage / by_id[case_id].artifact, record=by_id[case_id]
            )

        input_population = normalization_cfg.get("input_population", "active_cells")
        refuse_floor = bool(normalization_cfg.get("refuse_std_floor", False))
        if input_population == "grid_and_completions":
            from nof.data.normalization import compute_spatial_norm_stats
            from nof.data.prepared_artifact import write_normalization_artifact

            stats = compute_spatial_norm_stats(
                (training_case(i) for i in manifest.splits["train"]),
                num_grid_cells={
                    i: math.prod(native_shapes[i]) for i in manifest.splits["train"]
                },
                refuse_std_floor=refuse_floor,
            )
            write_normalization_artifact(
                stage,
                stats,
                manifest,
                output_population="active_cells",
                input_population=input_population,
            )
        elif input_population == "active_cells":

            def chunks_for_case(case_id):
                prepared = training_case(case_id)
                yield prepared.inputs.unsqueeze(0), prepared.targets.unsqueeze(0)

            fit_normalization_artifact(
                stage,
                manifest,
                chunks_for_case,
                input_ndim=4,
                output_population="active_cells",
                refuse_std_floor=refuse_floor,
            )
        else:
            raise ValueError(
                f"Unknown normalization.input_population {input_population!r}"
            )
        report = {
            "schema_version": 1,
            "dataset_id": dataset_id,
            "manifest_fingerprint": manifest.fingerprint,
            "representation": layout,
            "requested_representation": requested,
            "mapping": {
                "property_policy": mapping_policy,
                "reference_case": mapping_reference_case,
                "support_fingerprint": mapping_support,
                "geometry_fingerprint": mapping_properties,
            },
            "source_selection": {
                "case_ids": (
                    list(source_cfg["case_ids"])
                    if source_cfg.get("case_ids") is not None
                    else None
                ),
                "max_cases": source_cfg.get("max_cases"),
                "selection_seed": int(source_cfg.get("selection_seed", 42)),
                "selected_count": len(cases),
            },
            "cases": [case_reports[case.case_id] for case in cases],
            "splits": {name: list(values) for name, values in manifest.splits.items()},
            "verification_gates": {
                "source_files_fingerprinted": True,
                "case_artifact_digests": True,
                "shared_grid_support": len(
                    {entry["support_fingerprint"] for entry in case_reports.values()}
                )
                == 1,
                "explicit_mapping_properties": True,
                "train_only_normalization": True,
                "runtime_adapter": True,
            },
        }
        if arrays is not None:
            report["array_source"] = arrays.schema
        if case_geometry:
            report["mapping"].update(
                geometry_policy=geometry_policy,
                support_fingerprint=None,
                geometry_fingerprint=None,
                distinct_geometries=len(manifest.geometry_fingerprints),
            )
        if mapping_policy == "per_realization":
            report["mapping"].update(
                unit_system="METRIC",
                pore_volume_source="INIT:PORV",
                transmissibility_source="INIT:TRANX/TRANY/TRANZ/TRANNNC",
                transmissibility_transform="linear",
            )
        _write_report(stage / "preparation_report.json", report)

        reloaded = load_prepared_manifest(stage / "manifest.json")
        verify_prepared_case_artifacts(stage, reloaded)
        load_normalization_artifact(stage, manifest=reloaded)
        verified_geometries = set()
        verified_hydraulics = set()
        for split in ("train", "val", "test"):
            # The complete staged corpus was just verified. Exercise the reader
            # for each split without hashing all trajectory files three more times.
            dataset = PreparedReservoirDataset(
                stage, reloaded, split=split, verify_artifacts=False
            )
            dataset[0]
            if case_geometry:
                for record in dataset.records:
                    if record.geometry_fingerprint not in verified_geometries:
                        dataset.grid_for_case(record.case_id)
                        verified_geometries.add(record.geometry_fingerprint)
            if mapping_policy == "per_realization":
                for case_id in dataset.case_names:
                    key = dataset.hydraulic_key(case_id)
                    if key not in verified_hydraulics:
                        dataset.hydraulic_properties(case_id)
                        verified_hydraulics.add(key)
        os.replace(stage, output_root)
        committed = True
        return PreparationResult(
            root=output_root,
            manifest=manifest,
            report_path=output_root / "preparation_report.json",
        )
    finally:
        if not committed and stage.exists():
            shutil.rmtree(stage)
