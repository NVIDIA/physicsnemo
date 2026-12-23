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

"""Portable records for prepared reservoir datasets.

Tensor layout and storage remain adapter concerns.  This module records the
identities which make those tensors usable without guessing: cases, splits,
timesteps, channels, representation, content digests, geometry identities, and
the exact train-only population used to fit normalization statistics.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import torch

from nof.data.reservoir_grid import DEFAULT_GEOMETRY_TOLERANCE
from nof.data.splits import SPLIT_NAMES, partition_cases

if TYPE_CHECKING:
    from nof.data.normalization import NormStats

__all__ = [
    "NormalizationArtifact",
    "PreparedCaseArtifact",
    "PreparedDatasetManifest",
    "build_prepared_manifest",
    "file_sha256",
    "fit_normalization_artifact",
    "load_normalization_artifact",
    "load_prepared_manifest",
    "verify_prepared_case_artifacts",
    "write_normalization_artifact",
    "write_prepared_manifest",
]

_SCHEMA_VERSION = 1
_HEX = frozenset("0123456789abcdef")


def _identity(value: Any, label: str) -> str:
    result = str(value).strip()
    if not result:
        raise ValueError(f"{label} must be nonempty")
    return result


def _digest(value: Any, label: str) -> str:
    result = _identity(value, label).lower()
    if len(result) != 64 or any(character not in _HEX for character in result):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _relative_path(value: Any, label: str) -> str:
    raw = _identity(value, label)
    windows_path = PureWindowsPath(raw)
    if windows_path.is_absolute() or windows_path.drive:
        raise ValueError(f"{label} must be a portable relative path")
    result = raw.replace("\\", "/")
    path = PurePosixPath(result)
    if path.is_absolute() or ".." in path.parts or result.startswith("//"):
        raise ValueError(f"{label} must be a portable relative path")
    return str(path)


def _unique(values: Sequence[Any], label: str) -> Tuple[str, ...]:
    result = tuple(_identity(value, label) for value in values)
    if not result or len(set(result)) != len(result):
        raise ValueError(f"{label} must be nonempty and unique")
    return result


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one artifact file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, payload: bytes, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@dataclass(frozen=True)
class PreparedCaseArtifact:
    """Identity and integrity record for one prepared simulator realization."""

    case_id: str
    artifact: str
    artifact_sha256: str
    geometry_fingerprint: str
    source_fingerprint: Optional[str] = None
    hydraulic_fingerprint: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _identity(self.case_id, "case_id"))
        object.__setattr__(self, "artifact", _relative_path(self.artifact, "artifact"))
        object.__setattr__(
            self, "artifact_sha256", _digest(self.artifact_sha256, "artifact_sha256")
        )
        object.__setattr__(
            self,
            "geometry_fingerprint",
            _digest(self.geometry_fingerprint, "geometry_fingerprint"),
        )
        if self.source_fingerprint is not None:
            object.__setattr__(
                self,
                "source_fingerprint",
                _digest(self.source_fingerprint, "source_fingerprint"),
            )

        if self.hydraulic_fingerprint is not None:
            object.__setattr__(
                self,
                "hydraulic_fingerprint",
                _digest(self.hydraulic_fingerprint, "hydraulic_fingerprint"),
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize a realization's artifact path, checksums and geometry identity."""
        payload = {
            "case_id": self.case_id,
            "artifact": self.artifact,
            "artifact_sha256": self.artifact_sha256,
            "geometry_fingerprint": self.geometry_fingerprint,
        }
        if self.source_fingerprint is not None:
            payload["source_fingerprint"] = self.source_fingerprint
        if self.hydraulic_fingerprint is not None:
            payload["hydraulic_fingerprint"] = self.hydraulic_fingerprint
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PreparedCaseArtifact":
        """Rebuild and validate one realization's artifact record."""
        return cls(**dict(payload))


@dataclass(frozen=True)
class PreparedDatasetManifest:
    """Checked dataset identity, independent of its tensor backend."""

    dataset_id: str
    representation: str
    simulator_format: str
    cases: Tuple[PreparedCaseArtifact, ...]
    splits: Mapping[str, Tuple[str, ...]]
    timestep_ids: Tuple[int, ...]
    input_channel_names: Tuple[str, ...]
    target_channel_names: Tuple[str, ...]
    schema_version: int = _SCHEMA_VERSION
    geometry_atol: float = DEFAULT_GEOMETRY_TOLERANCE
    geometry_rtol: float = DEFAULT_GEOMETRY_TOLERANCE
    geometry_policy: str = "shared"
    training_grid_shape: Optional[Tuple[int, int, int]] = None

    def __post_init__(self) -> None:
        if self.schema_version != _SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported prepared manifest schema {self.schema_version}"
            )
        object.__setattr__(self, "dataset_id", _identity(self.dataset_id, "dataset_id"))
        representation = str(self.representation).strip().lower()
        if representation not in {"dense", "points"}:
            raise ValueError("representation must be 'dense' or 'points'")
        object.__setattr__(self, "representation", representation)
        for tolerance in (self.geometry_atol, self.geometry_rtol):
            if not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError("geometry tolerances must be finite and nonnegative")
        object.__setattr__(
            self,
            "simulator_format",
            _identity(self.simulator_format, "simulator_format"),
        )
        if self.geometry_policy not in {"shared", "per_realization"}:
            raise ValueError("geometry_policy must be shared or per_realization")
        if self.geometry_policy == "per_realization":
            shape = self.training_grid_shape
            if (
                shape is None
                or len(shape) != 3
                or any(type(n) is not int or n < 1 for n in shape)
            ):
                raise ValueError(
                    "per_realization geometry requires a positive three-axis training_grid_shape"
                )
            object.__setattr__(self, "training_grid_shape", tuple(shape))
        elif self.training_grid_shape is not None:
            raise ValueError(
                "training_grid_shape is derived from the grid for shared geometry"
            )
        cases = tuple(self.cases)
        if not cases:
            raise ValueError("prepared manifest requires at least one case")
        case_ids = tuple(case.case_id for case in cases)
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("prepared manifest contains duplicate case identities")
        if len({case.artifact for case in cases}) != len(cases):
            raise ValueError("prepared manifest contains duplicate artifact paths")
        object.__setattr__(self, "cases", cases)

        split_payload = {name: tuple(self.splits.get(name, ())) for name in SPLIT_NAMES}
        if set(self.splits) != set(SPLIT_NAMES):
            raise ValueError("splits must contain exactly train, val, and test")
        flattened = tuple(
            value for name in SPLIT_NAMES for value in split_payload[name]
        )
        if not split_payload["train"]:
            raise ValueError("train split must contain at least one case")
        if len(flattened) != len(set(flattened)) or set(flattened) != set(case_ids):
            raise ValueError("splits must partition every prepared case exactly once")
        object.__setattr__(self, "splits", split_payload)

        timesteps = tuple(int(value) for value in self.timestep_ids)
        if not timesteps or any(b <= a for a, b in zip(timesteps, timesteps[1:])):
            raise ValueError("timestep_ids must be nonempty, unique, and increasing")
        object.__setattr__(self, "timestep_ids", timesteps)
        object.__setattr__(
            self,
            "input_channel_names",
            _unique(self.input_channel_names, "input_channel_names"),
        )
        object.__setattr__(
            self,
            "target_channel_names",
            _unique(self.target_channel_names, "target_channel_names"),
        )

    @property
    def fingerprint(self) -> str:
        """Hash the canonical manifest payload used to identify this corpus."""
        return hashlib.sha256(_canonical_json(self._payload())).hexdigest()

    @property
    def geometry_fingerprints(self) -> Tuple[str, ...]:
        """Return the distinct geometry fingerprints across all recorded cases."""
        return tuple(sorted({case.geometry_fingerprint for case in self.cases}))

    def require_shared_geometry(self) -> str:
        """Return a single geometry identity for consumers that require shared geometry."""
        values = self.geometry_fingerprints
        if len(values) != 1:
            raise ValueError(
                "current NOF model instances require one shared geometry; "
                f"the prepared manifest records {len(values)} geometries"
            )
        return values[0]

    def _payload(self) -> Dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "representation": self.representation,
            "simulator_format": self.simulator_format,
            "cases": [case.to_dict() for case in self.cases],
            "splits": {name: list(self.splits[name]) for name in SPLIT_NAMES},
            "timestep_ids": list(self.timestep_ids),
            "input_channel_names": list(self.input_channel_names),
            "target_channel_names": list(self.target_channel_names),
        }
        if self.geometry_policy == "per_realization":
            payload["geometry_policy"] = self.geometry_policy
            payload["training_grid_shape"] = list(self.training_grid_shape)
        # Default corpora retain their original serialized payload and fingerprint.
        if (self.geometry_atol, self.geometry_rtol) != (
            DEFAULT_GEOMETRY_TOLERANCE,
            DEFAULT_GEOMETRY_TOLERANCE,
        ):
            payload.update(
                geometry_atol=self.geometry_atol, geometry_rtol=self.geometry_rtol
            )
        return payload

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the manifest together with its content fingerprint."""
        payload = self._payload()
        payload["manifest_fingerprint"] = self.fingerprint
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PreparedDatasetManifest":
        """Restore the manifest and verify the fingerprint against its contents."""
        values = dict(payload)
        expected = values.pop("manifest_fingerprint", None)
        values["cases"] = tuple(
            PreparedCaseArtifact.from_dict(case) for case in values["cases"]
        )
        values["splits"] = {
            name: tuple(items) for name, items in values["splits"].items()
        }
        for name in ("timestep_ids", "input_channel_names", "target_channel_names"):
            values[name] = tuple(values[name])
        result = cls(**values)
        if (
            expected is None
            or _digest(expected, "manifest_fingerprint") != result.fingerprint
        ):
            raise ValueError(
                "prepared manifest fingerprint is missing or does not match"
            )
        return result


def build_prepared_manifest(
    *,
    dataset_id: str,
    representation: str,
    cases: Sequence[PreparedCaseArtifact],
    split_sizes: Sequence[int],
    timestep_ids: Sequence[int],
    input_channel_names: Sequence[str],
    target_channel_names: Sequence[str],
    seed: int = 42,
    held_out_cases: Optional[Sequence[str]] = None,
    simulator_format: str = "OPM/ECLIPSE",
    geometry_atol: float = DEFAULT_GEOMETRY_TOLERANCE,
    geometry_rtol: float = DEFAULT_GEOMETRY_TOLERANCE,
    geometry_policy: str = "shared",
    training_grid_shape: Optional[Tuple[int, int, int]] = None,
) -> PreparedDatasetManifest:
    """Build a manifest using the existing backend-neutral split policy."""
    records = tuple(cases)
    splits = partition_cases(
        [case.case_id for case in records],
        sizes=split_sizes,
        seed=seed,
        held_out_cases=held_out_cases,
    )
    return PreparedDatasetManifest(
        dataset_id=dataset_id,
        representation=representation,
        geometry_atol=geometry_atol,
        geometry_rtol=geometry_rtol,
        geometry_policy=geometry_policy,
        training_grid_shape=training_grid_shape,
        simulator_format=simulator_format,
        cases=records,
        splits={name: tuple(splits[name]) for name in SPLIT_NAMES},
        timestep_ids=tuple(timestep_ids),
        input_channel_names=tuple(input_channel_names),
        target_channel_names=tuple(target_channel_names),
    )


def write_prepared_manifest(
    path: Path, manifest: PreparedDatasetManifest, *, overwrite: bool = False
) -> None:
    """Atomically write canonical JSON; replacement must be explicitly enabled."""
    payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True).encode() + b"\n"
    _atomic_write(Path(path), payload, overwrite=overwrite)


def load_prepared_manifest(path: Path) -> PreparedDatasetManifest:
    """Load a manifest and verify its embedded content fingerprint."""
    return PreparedDatasetManifest.from_dict(json.loads(Path(path).read_text()))


def verify_prepared_case_artifacts(
    root: Path,
    manifest: PreparedDatasetManifest,
    *,
    split: str | None = None,
    verify_hashes: bool = True,
) -> Tuple[Path, ...]:
    """Check paths and optionally their byte digests over the selected cases."""
    root = Path(root).resolve()
    selected = None if split is None else set(manifest.splits[split])
    verified = []
    for case in manifest.cases:
        if selected is not None and case.case_id not in selected:
            continue
        path = (root / case.artifact).resolve()
        if not path.is_relative_to(root):
            raise ValueError(
                f"prepared case {case.case_id} resolves outside the artifact root"
            )
        if not path.is_file():
            raise FileNotFoundError(
                f"prepared case {case.case_id} artifact does not exist: {path}"
            )
        if verify_hashes and file_sha256(path) != case.artifact_sha256:
            raise ValueError(
                f"prepared case {case.case_id} artifact digest does not match"
            )
        verified.append(path)
    return tuple(verified)


@dataclass(frozen=True)
class NormalizationArtifact:
    """Train-only normalization tensors and their checked population identity."""

    stats: NormStats
    manifest_fingerprint: str
    source_case_ids: Tuple[str, ...]
    source_timestep_ids: Tuple[int, ...]
    input_channel_names: Tuple[str, ...]
    target_channel_names: Tuple[str, ...]
    output_population: str
    tensor_fingerprint: str
    tensor_file_sha256: str
    input_population: str = "active_cells"


def _validate_stats(stats: NormStats, manifest: PreparedDatasetManifest) -> None:
    tensors = stats.as_tuple()
    if any(not torch.is_floating_point(value) for value in tensors):
        raise TypeError("normalization statistics must be floating-point tensors")
    if any(not bool(torch.isfinite(value).all()) for value in tensors):
        raise ValueError("normalization statistics must be finite")
    if bool((stats.input_std <= 0).any()) or bool((stats.output_std <= 0).any()):
        raise ValueError("normalization standard deviations must be positive")
    if stats.input_mean.shape != stats.input_std.shape:
        raise ValueError("input normalization mean/std shapes differ")
    if stats.output_mean.shape != stats.output_std.shape:
        raise ValueError("output normalization mean/std shapes differ")
    if stats.input_mean.ndim < 1 or stats.input_mean.shape[-1] != len(
        manifest.input_channel_names
    ):
        raise ValueError("input normalization width does not match manifest channels")
    output_width = 1 if stats.output_mean.ndim == 0 else stats.output_mean.shape[-1]
    if output_width != len(manifest.target_channel_names):
        raise ValueError("output normalization width does not match manifest channels")


def write_normalization_artifact(
    root: Path,
    stats: NormStats,
    manifest: PreparedDatasetManifest,
    *,
    output_population: str,
    input_population: str = "active_cells",
    overwrite: bool = False,
) -> NormalizationArtifact:
    """Persist statistics with an exact train-case and timestep witness."""
    from nof.data.normalization import normalization_fingerprint

    if input_population not in {"active_cells", "grid_and_completions"}:
        raise ValueError(f"Unknown normalization input population {input_population!r}")
    _validate_stats(stats, manifest)
    root = Path(root)
    tensor_path = root / "normalization.pt"
    metadata_path = root / "normalization.json"
    if (tensor_path.exists() or metadata_path.exists()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite normalization artifact in {root}")
    root.mkdir(parents=True, exist_ok=True)

    handle, temporary = tempfile.mkstemp(prefix=".normalization.pt.", dir=root)
    os.close(handle)
    try:
        torch.save(
            {
                "input_mean": stats.input_mean.detach().cpu(),
                "input_std": stats.input_std.detach().cpu(),
                "output_mean": stats.output_mean.detach().cpu(),
                "output_std": stats.output_std.detach().cpu(),
            },
            temporary,
        )
        os.replace(temporary, tensor_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    tensor_fingerprint = normalization_fingerprint(stats)
    file_digest = file_sha256(tensor_path)
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "tensor_file": tensor_path.name,
        "tensor_file_sha256": file_digest,
        "tensor_fingerprint": tensor_fingerprint,
        "manifest_fingerprint": manifest.fingerprint,
        "source_split": "train",
        "source_case_ids": list(manifest.splits["train"]),
        "source_timestep_ids": list(manifest.timestep_ids),
        "input_channel_names": list(manifest.input_channel_names),
        "target_channel_names": list(manifest.target_channel_names),
        "output_population": _identity(output_population, "output_population"),
    }
    if input_population != "active_cells":
        payload["input_population"] = input_population
    _atomic_write(
        metadata_path,
        json.dumps(payload, indent=2, sort_keys=True).encode() + b"\n",
        overwrite=overwrite,
    )
    return load_normalization_artifact(root, manifest=manifest)


def fit_normalization_artifact(
    root: Path,
    manifest: PreparedDatasetManifest,
    chunks_for_case: Callable[[str], Iterable[Tuple[torch.Tensor, torch.Tensor]]],
    *,
    input_ndim: int,
    output_population: str,
    output_mask: Optional[torch.Tensor] = None,
    refuse_std_floor: bool = False,
    overwrite: bool = False,
) -> NormalizationArtifact:
    """Fit and persist statistics by reading only manifest training cases.

    ``chunks_for_case`` keeps simulator and tensor-store knowledge in the data
    adapter.  This orchestration boundary owns the leakage-sensitive policy:
    cases are requested in the manifest's recorded train order, while
    validation and test identities are never passed to the callback.
    """
    from nof.data.normalization import compute_norm_stats_streaming

    def train_chunks() -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
        for case_id in manifest.splits["train"]:
            chunks = chunks_for_case(case_id)
            if chunks is None:
                raise ValueError(f"normalization callback returned None for {case_id}")
            yield from chunks

    stats = compute_norm_stats_streaming(
        train_chunks(),
        input_ndim=input_ndim,
        num_input_channels=len(manifest.input_channel_names),
        num_output_channels=len(manifest.target_channel_names),
        output_mask=output_mask,
        refuse_std_floor=refuse_std_floor,
    )
    return write_normalization_artifact(
        root,
        stats,
        manifest,
        output_population=output_population,
        overwrite=overwrite,
    )


def load_normalization_artifact(
    root: Path, *, manifest: PreparedDatasetManifest
) -> NormalizationArtifact:
    """Load and verify statistics against their bytes and prepared manifest."""
    from nof.data.normalization import NormStats, normalization_fingerprint

    root = Path(root)
    metadata = json.loads((root / "normalization.json").read_text())
    if metadata.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("unsupported normalization artifact schema")
    tensor_file = _relative_path(metadata.get("tensor_file"), "tensor_file")
    if "/" in tensor_file:
        raise ValueError("normalization tensor_file must be a local filename")
    tensor_path = root / tensor_file
    if file_sha256(tensor_path) != _digest(
        metadata.get("tensor_file_sha256"), "tensor_file_sha256"
    ):
        raise ValueError("normalization tensor file digest does not match")
    if metadata.get("manifest_fingerprint") != manifest.fingerprint:
        raise ValueError("normalization artifact belongs to a different manifest")
    if metadata.get("source_split") != "train":
        raise ValueError("normalization artifact must be fitted on the train split")
    if tuple(metadata.get("source_case_ids", ())) != tuple(manifest.splits["train"]):
        raise ValueError("normalization source cases do not match the train split")
    if tuple(metadata.get("source_timestep_ids", ())) != manifest.timestep_ids:
        raise ValueError("normalization source timesteps do not match the manifest")
    if tuple(metadata.get("input_channel_names", ())) != manifest.input_channel_names:
        raise ValueError("normalization input channels do not match the manifest")
    if tuple(metadata.get("target_channel_names", ())) != manifest.target_channel_names:
        raise ValueError("normalization target channels do not match the manifest")

    payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
    required = ("input_mean", "input_std", "output_mean", "output_std")
    if set(payload) != set(required):
        raise ValueError("normalization tensor file has unexpected fields")
    stats = NormStats(*(payload[name] for name in required))
    _validate_stats(stats, manifest)
    fingerprint = normalization_fingerprint(stats)
    if fingerprint != _digest(metadata.get("tensor_fingerprint"), "tensor_fingerprint"):
        raise ValueError("normalization tensor fingerprint does not match")
    input_population = metadata.get("input_population", "active_cells")
    if input_population not in {"active_cells", "grid_and_completions"}:
        raise ValueError(f"Unknown normalization input population {input_population!r}")
    return NormalizationArtifact(
        input_population=input_population,
        stats=stats,
        manifest_fingerprint=manifest.fingerprint,
        source_case_ids=tuple(metadata["source_case_ids"]),
        source_timestep_ids=tuple(metadata["source_timestep_ids"]),
        input_channel_names=tuple(metadata["input_channel_names"]),
        target_channel_names=tuple(metadata["target_channel_names"]),
        output_population=_identity(
            metadata.get("output_population"), "output_population"
        ),
        tensor_fingerprint=fingerprint,
        tensor_file_sha256=metadata["tensor_file_sha256"],
    )
