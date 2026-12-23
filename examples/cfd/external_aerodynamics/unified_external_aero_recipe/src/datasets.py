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

"""
Dataset factory functions for external aerodynamics mesh pipelines.

Builds MeshDataset instances from Hydra-instantiable YAML configs.
Each config's ``pipeline:`` block declares a ``reader:`` and ``transforms:``
list with ``_target_: ${dp:ComponentName}`` entries, instantiated via
``hydra.utils.instantiate()``.

The single builder ``build_dataset`` is mesh-type-agnostic: it works
identically for surface and volume mesh configs because the distinction
is entirely in the YAML transform chain (volume YAMLs already produce a
``DomainMesh`` natively via ``DomainMeshReader``; surface YAMLs append a
``MeshToDomainMesh`` terminal transform to reach the same shape).

Also hosts ``build_dataloaders`` -- the train/val ``DataLoader`` assembly
(samplers, collate, manifest splits) shared by ``train.py`` and
``infer.py``.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Sampler

import physicsnemo.datapipes  # noqa: F401  (registers ${dp:...} resolvers)
from physicsnemo.datapipes import DataLoader, MeshDataset, MultiDataset
from physicsnemo.datapipes.transforms.mesh import NormalizeMeshFields
from physicsnemo.distributed import DistributedManager

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

### Make this folder importable by its bare module names (`nondim`, `sdf`)
### regardless of whether the caller invoked `python src/train.py` (which
### already adds `src/` to sys.path[0]) or imported `datasets` from a
### different working directory. Guarded so repeated imports are no-ops.
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

### Recipe-local modules are imported by bare name, which only resolves
### after the sys.path insertion above (hence the E402 suppressions). The
### side-effect `import`s also register datapipe components.
import domain_transforms  # noqa: F401, E402  (registers its transforms)
import merge_global_data  # noqa: F401, E402  (registers MeshReaderWithGlobalData)
import nondim  # noqa: F401, E402  (registers NonDimensionalizeByMetadata)
import sdf  # noqa: F401, E402  (registers ComputeSDFFromBoundary, DropBoundary)
from collate import build_collate_fn  # noqa: E402
from metrics import MetricName  # noqa: E402
from output_normalize import check_output_sets  # noqa: E402
from utils import FieldType, field_dim, resolve_dict  # noqa: E402

### Module-level logger used for warnings emitted from helpers below
### (e.g. ``validate_dataset_consistency``, ``build_dataloaders``). Goes
### through the same Python logging pipeline as the recipe's
### ``PythonLogger``, so it shows up in whatever handlers the training
### script has configured.
_LOGGER = logging.getLogger("training.datasets")


def load_dataset_config(yaml_path: str | Path) -> DictConfig:
    """Load a dataset YAML config and return an OmegaConf DictConfig.

    The returned config is merged with ``dataset_paths.yaml`` (looked up in
    the same directory as *yaml_path*, then one level up) so that dataset
    YAMLs can use ``${dataset_paths.<key>}`` interpolation for root paths.
    """
    yaml_path = Path(yaml_path)
    paths_file = yaml_path.parent / "dataset_paths.yaml"
    paths = OmegaConf.load(paths_file) if paths_file.exists() else OmegaConf.create()
    cfg = OmegaConf.load(yaml_path)
    return OmegaConf.merge({"dataset_paths": paths}, cfg)


def apply_model_config(dataset_cfg: DictConfig, recipe_cfg: DictConfig) -> DictConfig:
    """A dataset config as the recipe config's model reads it.

    Applies the model config's ``dataset_reader_overrides`` and
    ``dataset_overrides`` (merged into the dataset config with
    ``OmegaConf.merge``, which merges nested keys and replaces lists, for
    example a surface convention its appended transforms change), then
    prepends its ``dataset_prepend_transforms`` to ``pipeline.transforms``
    and appends its ``dataset_append_transforms`` and, last, its
    ``extra_task.transforms`` (so steps one model needs leave the dataset
    files and the other models' samples as they are). Prepended steps see
    the sample as read, before every augmentation. A run's own
    ``dataset_protocol_transforms`` (an evaluation protocol such as
    ``FixedRandomPose``) follow the model's prepended steps, so a command
    line adds them without replacing the model config's list.
    ``extra_task.targets`` and ``extra_task.target_sources`` join the
    dataset's; ``train.py`` reads ``extra_task.field_weights``. Without these
    keys the config is unchanged.
    """
    dataset_cfg = _apply_dataset_reader_overrides(dataset_cfg, recipe_cfg)
    overrides = OmegaConf.select(recipe_cfg, "dataset_overrides", default=None)
    if overrides:
        dataset_cfg = OmegaConf.merge(dataset_cfg, overrides)
    task = OmegaConf.select(recipe_cfg, "extra_task", default=None) or {}
    prepends = OmegaConf.select(recipe_cfg, "dataset_prepend_transforms", default=None)
    appends = OmegaConf.select(recipe_cfg, "dataset_append_transforms", default=None)
    protocol = OmegaConf.select(recipe_cfg, "dataset_protocol_transforms", default=None)
    prepends = [*(prepends or []), *(protocol or [])]
    shared = (
        _share_normalizer_constants(t, dataset_cfg) for t in task.get("transforms", [])
    )
    extra = [*(appends or []), *shared]
    updates = {k: task[k] for k in ("targets", "target_sources") if k in task}
    if prepends or extra:
        own = dataset_cfg.pipeline.get("transforms") or []
        updates["pipeline"] = {"transforms": [*prepends, *own, *extra]}
    return OmegaConf.merge(dataset_cfg, updates) if updates else dataset_cfg


def _apply_dataset_reader_overrides(
    dataset_cfg: DictConfig, recipe_cfg: DictConfig
) -> DictConfig:
    """Apply optional model/recipe overrides to a dataset's reader config."""
    reader_overrides = OmegaConf.select(
        recipe_cfg, "dataset_reader_overrides", default=None
    )
    if not reader_overrides:
        return dataset_cfg
    return OmegaConf.merge(dataset_cfg, {"pipeline": {"reader": reader_overrides}})


def check_target_sources(target_sources: dict[str, str]) -> None:
    """Raise unless every path has the form ``<mesh path>.point_data.<field>``."""
    for name, path in target_sources.items():
        mesh, sep, field = str(path).partition(".point_data.")
        if not (mesh and sep and field):
            raise ValueError(
                f"target_sources[{name!r}] is {path!r}, not of the form "
                f"'<mesh path>.point_data.<field>'"
            )


def _share_normalizer_constants(
    t_cfg: DictConfig, dataset_cfg: DictConfig
) -> DictConfig:
    """Fill the named fields of an ``extra_task`` ``NormalizeMeshFields`` entry.

    A field whose value is a string (``{surface_p: pressure}``) takes the
    constants the dataset's own first ``NormalizeMeshFields`` holds under that
    name, so an extra set's field is standardized exactly like the target it is
    compared with.
    """
    if not str(t_cfg.get("_target_", "")).endswith(".NormalizeMeshFields"):
        return t_cfg
    names = {f: n for f, n in (t_cfg.get("fields") or {}).items() if isinstance(n, str)}
    own_cfg = next(
        (
            t
            for t in dataset_cfg.pipeline.get("transforms") or []
            if str(t.get("_target_", "")).endswith(".NormalizeMeshFields")
        ),
        {},
    )
    if names and own_cfg.get("stats_file"):
        raise ValueError(
            "extra_task shares normalization constants only with a dataset "
            "NormalizeMeshFields that lists its fields inline, not a stats_file"
        )
    own = own_cfg.get("fields") or {}
    missing = sorted(set(names.values()) - set(own))
    if missing:
        raise ValueError(
            f"extra_task reuses the normalization constants of {missing!r}, which "
            f"the dataset's NormalizeMeshFields does not hold"
        )
    return OmegaConf.merge(t_cfg, {"fields": {f: own[n] for f, n in names.items()}})


def _validation_dataset_config(dataset_cfg: DictConfig) -> DictConfig:
    """Apply validation reader settings after shared recipe overrides."""
    reader_overrides = dataset_cfg.get("validation_reader_overrides", None)
    if not reader_overrides:
        return dataset_cfg
    return OmegaConf.merge(dataset_cfg, {"pipeline": {"reader": reader_overrides}})


### Transform-config kwargs whose values are file paths and should be
### resolved against the recipe root before Hydra instantiates the
### transform. Add new entries here when introducing transforms with
### path arguments (e.g. an ``index_file`` for a future indexing
### transform). Matched by exact key name; values that are already
### absolute paths or that don't exist on disk are passed through
### unchanged so the underlying transform owns the error message.
_PATH_KEYS = {"stats_file"}

### Match `.CenterMesh` (with leading dot) on the fully-qualified
### `_target_` so a hypothetical sibling like `CenterMeshAdjusted`
### doesn't silently capture the augmentation insertion point.
_CENTER_MESH_TARGET_SUFFIX = ".CenterMesh"
_MESH_TO_DOMAIN_MESH_SUFFIX = "MeshToDomainMesh"


def _resolve_transform_paths(t_cfg: DictConfig, base_dir: Path) -> DictConfig:
    """Resolve relative file paths in a transform config against *base_dir*.

    Walks the keys in :data:`_PATH_KEYS` and, for each that resolves to
    a relative existing path under *base_dir*, rewrites it to an absolute
    path so Hydra's working-directory change doesn't break the
    instantiation. Transforms like ``NormalizeMeshFields``'s
    ``stats_file`` parameter rely on this.
    """
    for key in _PATH_KEYS:
        val = OmegaConf.select(t_cfg, key, default=None)
        if val is not None and not Path(val).is_absolute():
            resolved = base_dir / val
            if resolved.exists():
                t_cfg = OmegaConf.merge(t_cfg, {key: str(resolved)})
    return t_cfg


def _maybe_inject_targets(t_cfg: DictConfig, target_names: list[str]) -> DictConfig:
    """Auto-inject target names into a ``MeshToDomainMesh`` transform.

    The dataset YAML's ``targets:`` block is the single source of truth for
    target field names. Repeating the names inside the ``MeshToDomainMesh``
    transform is redundant and error-prone, so when the user omits them we
    fill them in here based on the transform's ``interior_points`` strategy:

    - ``interior_points='cell_centroids'`` (default) uses ``cell_data_targets``.
    - ``interior_points='vertices'`` uses ``point_data_targets``.

    No-op for transforms that aren't ``MeshToDomainMesh`` or that already
    specify target names explicitly.
    """
    target = OmegaConf.select(t_cfg, "_target_", default="") or ""
    if not target.endswith(_MESH_TO_DOMAIN_MESH_SUFFIX):
        return t_cfg

    interior = OmegaConf.select(t_cfg, "interior_points", default="cell_centroids")
    if interior == "cell_centroids":
        if OmegaConf.select(t_cfg, "cell_data_targets", default=None) is None:
            t_cfg = OmegaConf.merge(
                t_cfg, OmegaConf.create({"cell_data_targets": list(target_names)})
            )
    elif interior == "vertices":
        if OmegaConf.select(t_cfg, "point_data_targets", default=None) is None:
            t_cfg = OmegaConf.merge(
                t_cfg, OmegaConf.create({"point_data_targets": list(target_names)})
            )
    return t_cfg


class ChainedNormalizer:
    """Several :class:`NormalizeMeshFields` of one pipeline, inverted as one.

    ``inverse_td`` undoes each in reverse pipeline order; ``stats`` merges
    their stats, and setting it hands each normalizer back its own fields.
    """

    def __init__(self, normalizers: list[NormalizeMeshFields]) -> None:
        counts = Counter(k for n in normalizers for k in n.stats)
        repeated = sorted(k for k, c in counts.items() if c > 1)
        if repeated:
            raise ValueError(
                f"Several NormalizeMeshFields normalize {repeated!r}; each field "
                f"may be normalized once"
            )
        self.normalizers = normalizers

    def inverse_td(self, td: Any) -> Any:
        """Undo every normalizer, last applied first."""
        for normalizer in reversed(self.normalizers):
            td = normalizer.inverse_td(td)
        return td

    @property
    def stats(self) -> dict[str, dict]:
        """The merged statistics of every normalizer."""
        return {k: v for n in self.normalizers for k, v in n.stats.items()}

    @stats.setter
    def stats(self, stats: dict[str, dict]) -> None:
        """Hand each normalizer its own fields of *stats*."""
        for n in self.normalizers:
            n.stats = {k: stats[k] for k in n.stats if k in stats}


def find_normalizer(
    datasets: list[MeshDataset],
) -> NormalizeMeshFields | ChainedNormalizer | None:
    """Return the normalization of the first of *datasets* that has one.

    That is its :class:`NormalizeMeshFields`, or a :class:`ChainedNormalizer`
    of all of them when its pipeline has several (e.g. one an ``extra_task``
    adds). Used at checkpoint-save time to persist normalization stats
    alongside the model weights so inference can re-apply the inverse.
    Returns ``None`` when no dataset has a ``NormalizeMeshFields`` transform.
    """
    for ds in datasets:
        found = [
            t
            for t in getattr(ds, "transforms", [])
            if isinstance(t, NormalizeMeshFields)
        ]
        if found:
            return found[0] if len(found) == 1 else ChainedNormalizer(found)
    return None


def validate_dataset_consistency(
    ds_key: str,
    ds_targets: dict[str, FieldType],
    ds_metrics: list[MetricName],
    first_targets: dict[str, FieldType],
    first_metrics: list[MetricName],
) -> None:
    """Reject ``targets:`` mismatch across multi-dataset training.

    ``targets:`` is the loss / metric contract; mismatched names or types
    silently produces wrong per-field losses (only the first dataset's
    keys are honored downstream). ``metrics:`` is softer -- the recipe
    still uses the first dataset's view -- but drift is almost always a
    config bug, so we warn loudly. Freestream conditions used to be
    declared per-dataset under ``metadata:`` and validated here too;
    they now live inside each sample's ``global_data`` instead, so no
    cross-dataset metadata check is needed.
    """
    if ds_targets != first_targets:
        raise ValueError(
            f"Dataset {ds_key!r} declares targets={ds_targets!r}, "
            f"which does not match the first dataset's targets="
            f"{first_targets!r}. All datasets in `cfg.dataset` + "
            f"`cfg.extra_datasets` must declare the same `targets:` "
            f"block (same names, same types, same iteration order)."
        )
    if ds_metrics != first_metrics:
        _LOGGER.warning(
            f"Dataset {ds_key!r} declares metrics={ds_metrics!r}, "
            f"which differs from the first dataset's metrics="
            f"{first_metrics!r}. Using the first dataset's metrics."
        )


def resolve_manifest_spec(ds_yaml: DictConfig, ds_cfg_block: DictConfig) -> dict | None:
    """Resolve a `data.<key>` block's manifest config; return ``None`` for directory mode.

    Two manifest styles are recognised:

    - **Style A (separate files):** ``train_manifest`` / ``val_manifest``
      point at flat lists of run subpaths.
    - **Style B (single dict manifest):** ``manifest`` + ``train_split`` /
      ``val_split`` keys into a JSON dict. If ``manifest`` is omitted, we
      look for a sibling ``manifest.json`` next to the dataset YAML's
      ``train_datadir``.

    Returns a flat dict with both styles' fields present (extras are
    ``None``); returns ``None`` if neither style is configured.

    Raises ``ValueError`` if the user clearly intended manifest mode (any
    of ``manifest``, ``train_manifest``, ``val_manifest``, ``train_split``,
    ``val_split`` is set) but no usable manifest could be located. This
    prevents the silent fallback to directory mode, which - combined with
    a dataset YAML that has no ``val_datadir`` - would otherwise leave the
    val loader iterating the train data.

    Warns (but still returns ``None``) when directory mode is selected for
    a dataset that nonetheless has a sibling ``manifest.json``: that
    combination silently sweeps the manifest's held-out val / test entries
    into the training set.
    """
    train_manifest = ds_cfg_block.get("train_manifest", None)
    val_manifest = ds_cfg_block.get("val_manifest", None)
    manifest = ds_cfg_block.get("manifest", None)
    train_split = ds_cfg_block.get("train_split", None)
    val_split = ds_cfg_block.get("val_split", None)

    train_datadir = OmegaConf.select(ds_yaml, "train_datadir", default=None)
    sibling_manifest: Path | None = (
        Path(str(train_datadir)) / "manifest.json" if train_datadir else None
    )

    ### Auto-derive manifest path from `train_datadir/manifest.json` when
    ### the user gave a split key but no explicit manifest path.
    derived_path: Path | None = None
    if manifest is None and train_split is not None and sibling_manifest is not None:
        derived_path = sibling_manifest
        if derived_path.exists():
            manifest = str(derived_path)

    has_manifest = train_manifest is not None or (
        manifest is not None and train_split is not None
    )
    if not has_manifest:
        ### Distinguish "user wanted manifest mode but we couldn't find one"
        ### (loud error) from "user is in pure directory mode" (silent None).
        ### Returning None silently in the former case used to make the val
        ### loader fall back to the train dataset; raise instead so the
        ### misconfiguration surfaces at startup.
        user_intended_manifest = any(
            v is not None
            for v in (train_manifest, val_manifest, manifest, train_split, val_split)
        )
        if user_intended_manifest:
            looked_for = (
                str(sibling_manifest)
                if sibling_manifest is not None
                else "<no train_datadir set in dataset YAML>"
            )
            raise ValueError(
                f"Manifest mode was requested but no usable manifest could be "
                f"located. Got train_manifest={train_manifest!r}, "
                f"val_manifest={val_manifest!r}, manifest={manifest!r}, "
                f"train_split={train_split!r}, val_split={val_split!r}. "
                f"Looked for sibling manifest at {looked_for!r}. "
                f"Either set 'manifest:' (or 'train_manifest:' / "
                f"'val_manifest:') explicitly in the data block, or place a "
                f"manifest.json next to the dataset's train_datadir."
            )
        ### Genuine directory mode, but a manifest sits right next to the
        ### data. Almost always a misconfiguration: left silent, every run
        ### under train_datadir -- including the manifest's held-out val /
        ### test entries -- is swept into training. This is easy to hit now
        ### that mixing manifest- and directory-mode datasets requires
        ### clearing the top-level split selectors, so warn loudly.
        if sibling_manifest is not None and sibling_manifest.exists():
            _LOGGER.warning(
                "Directory mode selected for a dataset that has a manifest "
                "at %s, so the manifest's splits are ignored: every run "
                "under %s (including its held-out val/test entries) will be "
                "used for training. Set 'train_split' / 'val_split', or set "
                "'train_manifest' / 'val_manifest' on the dataset YAML, to "
                "honor the manifest.",
                str(sibling_manifest),
                str(train_datadir),
            )
        return None
    return {
        "train_manifest": train_manifest,
        "val_manifest": val_manifest,
        "manifest": manifest,
        "train_split": train_split,
        "val_split": val_split,
    }


def build_dataset(
    cfg: DictConfig,
    base_dir: Path | None = None,
    augment: bool = False,
    device: str | torch.device | None = "auto",
    num_workers: int = 1,
    pin_memory: bool = False,
    domain_parallel: dict | None = None,
    device_mesh: "DeviceMesh | None" = None,
) -> MeshDataset:
    """Build a single MeshDataset from a Hydra-style pipeline config.

    Freestream conditions (``U_inf``, ``rho_inf``, ``p_inf``, ``L_ref``,
    ...) are read directly out of each sample's ``global_data`` by
    downstream transforms (e.g. ``NonDimensionalizeByMetadata``); the
    dataset YAML no longer carries a ``metadata:`` block, and this
    builder no longer prepends a metadata-injection transform.

    Args:
        cfg: Dataset config with a ``pipeline:`` block containing
            ``reader:`` and ``transforms:`` entries. An optional
            ``pipeline.augmentations`` list defines stochastic
            augmentation transforms (e.g. ``RandomRotateMesh``,
            ``RandomTranslateMesh``) that are inserted after
            ``CenterMesh`` when *augment* is ``True``.
        base_dir: Root directory for resolving relative paths in
            transform configs (e.g. ``stats_file``). Defaults to the
            recipe root (two levels above this file).
        augment: When ``True``, ``pipeline.augmentations`` transforms
            are inserted into the pipeline after ``CenterMesh``. Should
            be ``False`` for validation / test datasets.
        device: Device to transfer mesh data to before transforms. When
            ``None``, data stays on CPU.
        num_workers: Number of worker threads for the MeshDataset
            prefetch pool.
        pin_memory: If True, the reader places tensors in pinned
            (page-locked) memory for faster async CPU-to-GPU transfers.
        domain_parallel: Optional domain-parallel reading policy dict
            (see :class:`physicsnemo.datapipes.readers.base.Reader`);
            requires *device_mesh*. The reader then reads each rank's
            share and the dataset assembles ShardTensor-backed meshes.
        device_mesh: Runtime 1-D DeviceMesh for domain-parallel reading
            (the ``domain`` axis of the training mesh); never config.

    Returns:
        Configured ``MeshDataset`` ready to be wrapped in a DataLoader.
    """
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent

    ### The domain-parallel policy is already a plain dict (see
    ### ``_domain_parallel_from_cfg``), so both branches instantiate the same way.
    reader_kwargs: dict[str, Any] = {"pin_memory": pin_memory}
    if domain_parallel is not None:
        reader_kwargs.update(domain_parallel=domain_parallel, device_mesh=device_mesh)
    reader = hydra.utils.instantiate(cfg.pipeline.reader, **reader_kwargs)
    resolved = []

    ### Only targets on the interior (the default) come from MeshToDomainMesh,
    ### under their source field names.
    sources = resolve_dict(cfg, "target_sources") or {}
    paths = [
        sources.get(n, f"interior.point_data.{n}")
        for n in resolve_dict(cfg, "targets") or {}
    ]
    target_names = [
        p.removeprefix("interior.point_data.")
        for p in paths
        if p.startswith("interior.point_data.")
    ]

    if "transforms" in cfg.pipeline and cfg.pipeline.transforms:
        for t in cfg.pipeline.transforms:
            t = _resolve_transform_paths(t, base_dir)
            t = _maybe_inject_targets(t, target_names)
            resolved.append(hydra.utils.instantiate(t))

        if augment and "augmentations" in cfg.pipeline and cfg.pipeline.augmentations:
            aug = [hydra.utils.instantiate(a) for a in cfg.pipeline.augmentations]
            insert_idx = next(
                (
                    i + 1
                    for i, t_cfg in enumerate(cfg.pipeline.transforms)
                    if t_cfg.get("_target_", "").endswith(_CENTER_MESH_TARGET_SUFFIX)
                ),
                len(resolved),
            )
            resolved[insert_idx:insert_idx] = aug

    transforms = resolved if resolved else None
    return MeshDataset(
        reader, transforms=transforms, device=device, num_workers=num_workers
    )


# ---------------------------------------------------------------------------
# Manifest-based split support
# ---------------------------------------------------------------------------


def load_manifest(path: str | Path, *, split: str | None = None) -> list[str]:
    """Load a split manifest file.

    Supports three formats:

    - **JSON dict** (with *split*): a dict of ``{split_name: [paths, ...]}``.
      The *split* key selects which list to return.  This is the format
      used by ``PhysicsNeMo-HighLiftAeroML/manifest.json``.
    - **JSON list** (without *split*): a flat list of sub-path strings.
    - **Text** (without *split*): one sub-path per line (blank lines and
      ``#`` comments are stripped).

    Args:
        path: Path to the manifest file.
        split: Key to extract from a JSON dict manifest (e.g.
            ``"single_aoa_4_train"``). Required when the manifest is a
            dict; ignored for flat list / text manifests.

    Returns:
        Sorted list of sub-path strings.

    Raises:
        KeyError: If *split* is given but not found in the manifest dict.
        ValueError: If the manifest format doesn't match expectations.
    """
    p = Path(path)
    text = p.read_text()
    # Try JSON first
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            if split is None:
                raise ValueError(
                    f"Manifest {p.name} is a JSON dict; "
                    f"a 'split' key is required. "
                    f"Available keys: {list(data.keys())[:10]}"
                )
            if split not in data:
                raise KeyError(
                    f"Split {split!r} not found in manifest. "
                    f"Available: {list(data.keys())}"
                )
            entries = data[split]
        elif isinstance(data, list):
            entries = data
        else:
            raise ValueError(
                f"Manifest JSON must be a list or dict, got {type(data).__name__}"
            )
        return sorted(str(e) for e in entries)
    except json.JSONDecodeError:
        pass
    # Fall back to one-per-line text
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            entries.append(line)
    return sorted(entries)


def resolve_manifest_indices(
    reader,
    manifest_entries: list[str],
) -> list[int]:
    """Map manifest sub-paths to reader sample indices.

    Each manifest entry is matched against the reader's discovered paths.
    A reader path matches if any of its parent directories (relative to
    the reader root) equals the manifest entry.

    Args:
        reader: An instantiated reader (``MeshReader`` or
            ``DomainMeshReader``) with ``_root`` and ``_paths`` attributes.
        manifest_entries: Sub-path strings from the manifest
            (e.g. ``["run_1", "run_5"]``).

    Returns:
        Sorted list of reader indices whose paths match the manifest.

    Raises:
        ValueError: If no reader paths match any manifest entry.
    """
    entry_set = set(manifest_entries)
    indices = []
    for idx, full_path in enumerate(reader._paths):
        try:
            rel = full_path.relative_to(reader._root)
        except ValueError:
            continue
        # Check if any parent component matches a manifest entry
        # e.g. rel = "run_1/domain_1.pmsh" -> parts = ("run_1", "domain_1.pmsh")
        for part in rel.parts[:-1]:
            if part in entry_set:
                indices.append(idx)
                break
        else:
            # Also check if the immediate parent dir name matches
            if rel.parent.name in entry_set:
                indices.append(idx)
    if not indices:
        raise ValueError(
            f"No reader paths matched manifest entries. "
            f"Reader root: {reader._root}, "
            f"sample entries: {list(entry_set)[:5]}"
        )
    return sorted(indices)


class ManifestSampler(Sampler[int]):
    """Sampler that restricts iteration to a subset of dataset indices.

    Supports shuffling with epoch-aware seeding and distributed sharding.

    Args:
        indices: Dataset indices that belong to this split.
        shuffle: Whether to shuffle indices each epoch.
        seed: Base random seed for reproducible shuffling.
        rank: Current process rank (for distributed sharding). 0 for
            single-GPU.
        world_size: Total number of processes. 1 for single-GPU.
        drop_last: If True, drop tail indices so every rank gets the
            same count.
    """

    def __init__(
        self,
        indices: list[int],
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
    ) -> None:
        self._indices = list(indices)
        self._shuffle = shuffle
        self._seed = seed
        self._rank = rank
        self._world_size = world_size
        self._drop_last = drop_last
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for deterministic shuffling."""
        self._epoch = epoch

    def __len__(self) -> int:
        n = len(self._indices)
        if self._world_size > 1:
            if self._drop_last:
                n = n // self._world_size
            else:
                n = math.ceil(n / self._world_size)
        return n

    def __iter__(self) -> Iterator[int]:
        indices = list(self._indices)
        if self._shuffle:
            g = torch.Generator()
            g.manual_seed(self._seed + self._epoch)
            perm = torch.randperm(len(indices), generator=g).tolist()
            indices = [indices[i] for i in perm]

        if self._world_size > 1:
            if self._drop_last:
                # Truncate so every rank gets the same count
                n_keep = (len(indices) // self._world_size) * self._world_size
                indices = indices[:n_keep]
            else:
                # Pad to make evenly divisible
                padding = math.ceil(
                    len(indices) / self._world_size
                ) * self._world_size - len(indices)
                indices += indices[:padding]
            # Shard
            indices = indices[self._rank :: self._world_size]

        return iter(indices)


# ---------------------------------------------------------------------------
# DataLoader assembly
# ---------------------------------------------------------------------------


def _resolve_manifest_indices_from_spec(
    reader: Any, manifest_spec: dict[str, Any]
) -> tuple[list[int], list[int] | None]:
    """Resolve a manifest spec to ``(train_indices, val_indices_or_None)``."""
    if manifest_spec["train_manifest"] is not None:
        train_entries = load_manifest(manifest_spec["train_manifest"])
    else:
        train_entries = load_manifest(
            manifest_spec["manifest"], split=manifest_spec["train_split"]
        )
    train_indices = resolve_manifest_indices(reader, train_entries)

    if manifest_spec["val_manifest"] is not None:
        val_entries = load_manifest(manifest_spec["val_manifest"])
        val_indices = resolve_manifest_indices(reader, val_entries)
    elif manifest_spec["val_split"] is not None:
        val_entries = load_manifest(
            manifest_spec["manifest"], split=manifest_spec["val_split"]
        )
        val_indices = resolve_manifest_indices(reader, val_entries)
    else:
        val_indices = None
    return train_indices, val_indices


def _build_manifest_val_dataset(
    ds_yaml: DictConfig,
    *,
    augment: bool,
    device: str | torch.device | None,
    num_workers: int,
    pin_memory: bool,
    domain_parallel: dict | None = None,
    device_mesh: "DeviceMesh | None" = None,
) -> MeshDataset | None:
    """Build a dedicated un-augmented validation dataset for manifest mode.

    Manifest mode shares a single reader across the train / val splits
    (the :class:`ManifestSampler` pair carves out per-split indices). That
    means validation would otherwise run through the *augmented* transform
    chain whenever ``augment`` is enabled -- unlike directory mode, which
    always builds its val dataset with ``augment=False``.

    To restore parity, when *augment* is ``True`` this returns a separate
    dataset built with ``augment=False`` over the same ``train_datadir``.
    Its reader globs the same sorted paths, so manifest indices resolved
    against the train reader address the same samples here. When *augment*
    is ``False`` and neither validation option below is set, the train and
    val transform chains are identical, so this returns ``None`` and the caller
    lets validation share the train dataset (avoiding a redundant second reader).

    ``independent_validation`` or ``validation_reader_overrides`` also requests
    a separate reader, isolating sampling state and applying validation settings.
    """
    # Stochastic anchor readers require separate epoch state even without
    # augmentation; their validation reader stays at epoch zero.
    if (
        not augment
        and not ds_yaml.get("independent_validation", False)
        and not ds_yaml.get("validation_reader_overrides", None)
    ):
        return None
    return build_dataset(
        _validation_dataset_config(ds_yaml),
        augment=False,
        device=device,
        num_workers=num_workers,
        pin_memory=pin_memory,
        domain_parallel=domain_parallel,
        device_mesh=device_mesh,
    )


def _build_collate(
    cfg: DictConfig,
    target_config: dict[str, FieldType],
    target_sources: dict[str, str] | None = None,
) -> Callable[[list[tuple[Any, Any]]], dict[str, Any]]:
    """Build the per-sample collate from the model YAML's I/O contract."""
    if not target_config:
        raise ValueError(
            "Dataset YAML must declare a non-empty `targets:` block. "
            "Targets are the single source of truth for prediction field "
            "names + types."
        )
    input_type = cfg.get("input_type", None)
    if input_type is None:
        raise ValueError(
            "Model YAML must declare `input_type` (one of 'mesh', 'tensors')."
        )
    forward_kwargs_spec = resolve_dict(cfg, "forward_kwargs")
    if not forward_kwargs_spec:
        raise ValueError("Model YAML must declare a non-empty `forward_kwargs:` block.")
    return build_collate_fn(
        input_type=input_type,
        forward_kwargs_spec=forward_kwargs_spec,
        target_config=target_config,
        target_sources=target_sources,
    )


def _combine_datasets(
    datasets: list[MeshDataset],
) -> MeshDataset | MultiDataset:
    """Wrap a list of `MeshDataset`s in a `MultiDataset` if there's more than one."""
    if len(datasets) == 1:
        return datasets[0]
    return MultiDataset(*datasets, output_strict=False)


def _build_directory_samplers(
    train_dataset: Any,
    val_dataset: Any,
    *,
    use_distributed: bool,
    sampler_seed: int,
    data_parallel_mesh: "DeviceMesh | None" = None,
) -> tuple[Sampler | None, Sampler | None]:
    """Per-split :class:`DistributedSampler` pair for **directory-mode** datasets.

    Used when each split has its own dataset (separate ``train_datadir``
    and ``val_datadir`` in the dataset YAML); manifest-mode shares a
    single dataset across splits and uses :func:`_build_manifest_samplers`
    instead. Returns ``(None, None)`` on a single rank, where torch's
    default sequential sampler is sufficient.

    Under domain parallelism, samples are distributed over the ``ddp``
    axis only (*data_parallel_mesh*): every rank in a domain group must receive
    the same sample index, since each holds one shard of that sample.
    """
    if not use_distributed:
        return None, None
    replica_kwargs = {}
    if data_parallel_mesh is not None:
        replica_kwargs = {
            "num_replicas": data_parallel_mesh.size(),
            "rank": data_parallel_mesh.get_local_rank(),
        }
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, shuffle=True, drop_last=True, seed=sampler_seed, **replica_kwargs
    )
    val_sampler = torch.utils.data.distributed.DistributedSampler(
        val_dataset, shuffle=False, drop_last=False, **replica_kwargs
    )
    return train_sampler, val_sampler


def _build_manifest_samplers(
    train_indices: list[int],
    val_indices: list[int],
    *,
    dist_manager: DistributedManager,
    sampler_seed: int,
    data_parallel_mesh: "DeviceMesh | None" = None,
) -> tuple[ManifestSampler, ManifestSampler]:
    """ManifestSamplers over global dataset indices, with optional sharding.

    Under domain parallelism, indices are sharded over the ``ddp`` axis
    only (*data_parallel_mesh*): every rank in a domain group must receive the same
    sample index, since each holds one shard of that sample.
    """
    if data_parallel_mesh is not None:
        rank = data_parallel_mesh.get_local_rank()
        world_size = data_parallel_mesh.size()
    elif dist_manager.world_size > 1:
        rank, world_size = dist_manager.rank, dist_manager.world_size
    else:
        rank, world_size = 0, 1

    train_sampler = ManifestSampler(
        train_indices,
        shuffle=True,
        seed=sampler_seed,
        rank=rank,
        world_size=world_size,
        drop_last=True,
    )
    val_sampler = ManifestSampler(
        val_indices,
        shuffle=False,
        seed=sampler_seed,
        rank=rank,
        world_size=world_size,
        drop_last=False,
    )
    return train_sampler, val_sampler


def _domain_parallel_from_cfg(cfg: DictConfig) -> dict[str, Any]:
    """The reader-facing ``domain_parallel`` dict from ``cfg.domain_parallelism``.

    Everything in the block except ``domain_size`` (a launch-topology knob
    consumed by ``train.py``) is handed to the readers unchanged, so the
    datapipes' own validation sees exactly what the user wrote.
    """
    block = OmegaConf.to_container(
        cfg.get("domain_parallelism", OmegaConf.create({})), resolve=True
    )
    policy = dict(block or {})
    policy.pop("domain_size", None)
    return policy


def build_dataloaders(
    cfg: DictConfig,
    *,
    domain_parallel_mesh: "DeviceMesh | None" = None,
    data_parallel_mesh: "DeviceMesh | None" = None,
) -> tuple[DataLoader, DataLoader, "NormalizeMeshFields | None", dict[str, Any]]:
    """Build train and val dataloaders from the chosen dataset(s).

    The recipe picks one primary dataset via ``cfg.dataset`` (a string
    naming a file under ``datasets/``) and optionally combines it with
    additional datasets listed in ``cfg.extra_datasets``. Each dataset
    is loaded via :func:`load_dataset_config` from its standalone
    pipeline YAML; ``cfg.sampling_resolution`` is applied as a uniform
    cap.

    Supports two split strategies:

    **Directory-based**: separate ``train_datadir`` and ``val_datadir``
    in the dataset YAML. Each split gets its own reader and dataset.

    **Manifest-based**: a single ``train_datadir`` in the dataset YAML
    with a sibling ``manifest.json`` (or explicit ``manifest`` /
    ``train_manifest`` / ``val_manifest`` paths). The recipe-level
    ``cfg.train_split`` / ``cfg.val_split`` keys select which subsets to
    use; one reader covers the full directory and
    :class:`ManifestSampler` restricts each loader to the matching
    indices. Augmentations are training-only: when ``cfg.augment`` is set,
    validation uses a separate un-augmented dataset over the same
    directory (mirroring directory mode); otherwise it shares the train
    dataset, unless ``independent_validation`` or ``validation_reader_overrides``
    is set.

    Multiple datasets may use either split strategy. Each dataset's local
    train and validation indices are shifted by its cumulative offset in
    the corresponding :class:`MultiDataset` before the samplers are built.
    Directory-mode datasets contribute their full local index ranges when
    combined with manifest-mode datasets.
    """
    recipe_root = Path(__file__).resolve().parent.parent
    batch_size = cfg.training.get("batch_size", 1)
    if batch_size != 1:
        raise NotImplementedError(
            f"This recipe requires batch_size=1, got batch_size={batch_size}. "
            f"All models in this recipe assume B=1; the YAML field is "
            f"reserved for future use."
        )
    sampling_resolution = cfg.get("sampling_resolution", None)
    train_split = cfg.get("train_split", None)
    val_split = cfg.get("val_split", None)
    augment = cfg.get("augment", False)
    dist_manager = DistributedManager()
    use_distributed = dist_manager.world_size > 1

    ### DataLoader / MeshDataset performance tuning from cfg.dataloader
    dl_cfg = cfg.get("dataloader", {})
    prefetch_factor = dl_cfg.get("prefetch_factor", 2)
    num_streams = dl_cfg.get("num_streams", 4)
    use_streams = dl_cfg.get("use_streams", False)
    num_workers = dl_cfg.get("num_workers", 1)
    pin_memory = dl_cfg.get("pin_memory", False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sampler_seed = cfg.training.get("seed", 0) or 0

    ### Domain parallelism: declarative reading policy from cfg, paired
    ### with the runtime device mesh injected by the caller. None when off.
    domain_parallel = (
        _domain_parallel_from_cfg(cfg) if domain_parallel_mesh is not None else None
    )

    ### The primary dataset is `cfg.dataset` (a single string); extras
    ### combine via MultiDataset. The same `train_split`/`val_split`
    ### apply to every chosen dataset; when they are set,
    ### `resolve_manifest_spec` requires each dataset to have a locatable
    ### manifest (it raises otherwise) -- clear them (null) for
    ### directory-mode datasets.
    primary_name: str = cfg.dataset
    extras: list[str] = list(cfg.get("extra_datasets", []) or [])
    dataset_names: list[str] = [primary_name, *extras]

    train_datasets: list[MeshDataset] = []
    val_datasets: list[MeshDataset] = []
    combined_train_indices: list[int] = []
    combined_val_indices: list[int] = []
    train_offset = 0
    val_offset = 0
    using_manifests = False
    first_target_sources: dict[str, str] | None = None
    first_targets: dict[str, str] | None = None
    first_metrics: list[str] | None = None
    first_metric_dims: int | None = None

    for ds_name in dataset_names:
        config_path = recipe_root / "datasets" / f"{ds_name}.yaml"
        if not config_path.exists():
            ### Warn-and-skip on a missing dataset config so a typo in
            ### `cfg.dataset` / `cfg.extra_datasets` surfaces in the run
            ### log rather than vanishing as an empty dataloader at
            ### training time.
            _LOGGER.warning(
                f"Skipping dataset {ds_name!r}: config file not found at "
                f"{str(config_path)!r}. Check `cfg.dataset` / "
                f"`cfg.extra_datasets` against the files under "
                f"datasets/."
            )
            continue

        ds_yaml = load_dataset_config(config_path)
        if sampling_resolution is not None:
            ds_yaml = OmegaConf.merge(
                ds_yaml, {"sampling_resolution": sampling_resolution}
            )
        ds_yaml = apply_model_config(ds_yaml, cfg)

        train_datadir = OmegaConf.select(ds_yaml, "train_datadir", default=None)
        if train_datadir and not Path(str(train_datadir)).exists():
            _LOGGER.warning(
                f"Skipping dataset {ds_name!r}: train_datadir "
                f"{str(train_datadir)!r} does not exist. Check the "
                f"`dataset_paths` interpolation in "
                f"datasets/dataset_paths.yaml."
            )
            continue

        ### Read the dataset YAML's targets block so we can validate
        ### consistency across multi-dataset training. Metrics are no
        ### longer per-dataset (recipe-side via cfg.metrics).
        ds_targets = OmegaConf.to_container(
            OmegaConf.select(ds_yaml, "targets", default=OmegaConf.create({})),
            resolve=True,
        )
        ds_metrics = OmegaConf.to_container(
            OmegaConf.select(ds_yaml, "metrics", default=OmegaConf.create([])),
            resolve=True,
        )
        ### Targets live at interior.point_data.<name> unless the dataset (or
        ### the model's extra_task) names other point sets in target_sources;
        ### then every target gets a path, defaulting to the interior.
        ds_sources = resolve_dict(ds_yaml, "target_sources")
        if ds_sources is not None:
            check_target_sources(ds_sources)
            ds_sources = {
                n: ds_sources.get(n, f"interior.point_data.{n}") for n in ds_targets
            }
        ### A dataset embedded in a lower-dimensional space (AirfRANS: the
        ### plane z = 0) caps the per-component metrics at its axes.
        ds_metric_dims = OmegaConf.select(ds_yaml, "metric_spatial_dims", default=3)
        n_axes = field_dim("vector")
        if type(ds_metric_dims) is not int or not 1 <= ds_metric_dims <= n_axes:
            raise ValueError(
                f"Dataset {ds_name!r} declares metric_spatial_dims="
                f"{ds_metric_dims!r}, which must be an integer from 1 to {n_axes}."
            )
        if first_targets is None:
            first_targets, first_metrics = ds_targets, ds_metrics
            first_target_sources = ds_sources
            first_metric_dims = ds_metric_dims
        else:
            if ds_sources != first_target_sources:
                raise ValueError(
                    f"Dataset {ds_name!r} declares target_sources={ds_sources!r}, "
                    f"which does not match the first dataset's "
                    f"{first_target_sources!r}."
                )
            validate_dataset_consistency(
                ds_name,
                ds_targets,
                ds_metrics,
                first_targets,
                first_metrics,
            )
            if ds_metric_dims != first_metric_dims:
                raise ValueError(
                    f"Dataset {ds_name!r} declares metric_spatial_dims="
                    f"{ds_metric_dims}, which does not match the first "
                    f"dataset's {first_metric_dims}."
                )

        ### resolve_manifest_spec expects a single "block" carrying both
        ### the manifest paths (which live in the dataset YAML when set)
        ### and the split selectors (which are recipe-level via cfg).
        ### Assemble one here so each dataset's manifest resolution sees
        ### the correct combination.
        ds_cfg_block = OmegaConf.create(
            {
                "train_manifest": OmegaConf.select(
                    ds_yaml, "train_manifest", default=None
                ),
                "val_manifest": OmegaConf.select(ds_yaml, "val_manifest", default=None),
                "manifest": OmegaConf.select(ds_yaml, "manifest", default=None),
                "train_split": train_split,
                "val_split": val_split,
            }
        )
        manifest_spec = resolve_manifest_spec(ds_yaml, ds_cfg_block)
        dataset = build_dataset(
            ds_yaml,
            augment=augment,
            device=device,
            num_workers=num_workers,
            pin_memory=pin_memory,
            domain_parallel=domain_parallel,
            device_mesh=domain_parallel_mesh,
        )
        train_datasets.append(dataset)

        if manifest_spec is not None:
            using_manifests = True
            local_train_indices, local_val_indices = (
                _resolve_manifest_indices_from_spec(dataset.reader, manifest_spec)
            )
            combined_train_indices.extend(
                train_offset + index for index in local_train_indices
            )
            train_offset += len(dataset)

            ### A missing validation split falls back per dataset, before
            ### offsets are applied. This keeps that dataset's training
            ### selection in validation without accidentally pulling in
            ### another dataset's indices.
            if local_val_indices is None:
                _LOGGER.warning(
                    "Manifest mode for dataset %r: no val_split / "
                    "val_manifest configured; validation will iterate "
                    "that dataset's train split (%d samples). Set "
                    "'val_split:' or 'val_manifest:' to use a real holdout.",
                    ds_name,
                    len(local_train_indices),
                )
                local_val_indices = local_train_indices

            ### Augmentations are training-only: when enabled, give
            ### validation its own un-augmented dataset over the same
            ### directory so eval is never augmented. Otherwise, unless validation
            ### options are set, this entry shares its training dataset, preserving
            ### the same local index space without constructing another reader.
            manifest_val_dataset = _build_manifest_val_dataset(
                ds_yaml,
                augment=augment,
                device=device,
                num_workers=num_workers,
                pin_memory=pin_memory,
                domain_parallel=domain_parallel,
                device_mesh=domain_parallel_mesh,
            )
            val_dataset = (
                manifest_val_dataset if manifest_val_dataset is not None else dataset
            )
            val_datasets.append(val_dataset)
            combined_val_indices.extend(
                val_offset + index for index in local_val_indices
            )
            val_offset += len(val_dataset)
            continue

        ### Directory mode: separate readers / datasets per split.
        combined_train_indices.extend(range(train_offset, train_offset + len(dataset)))
        train_offset += len(dataset)
        val_datadir = OmegaConf.select(ds_yaml, "val_datadir", default=None)
        val_yaml = None
        if val_datadir and Path(val_datadir).exists():
            val_yaml = OmegaConf.merge(ds_yaml, {"train_datadir": val_datadir})
        elif ds_yaml.get("independent_validation", False) or ds_yaml.get(
            "validation_reader_overrides", None
        ):
            # Keep validation sampling fixed even when the fallback uses train cases.
            val_yaml = ds_yaml
        if val_yaml is not None:
            val_dataset = build_dataset(
                _validation_dataset_config(val_yaml),
                augment=False,
                device=device,
                num_workers=num_workers,
                pin_memory=pin_memory,
                domain_parallel=domain_parallel,
                device_mesh=domain_parallel_mesh,
            )
            val_datasets.append(val_dataset)
            combined_val_indices.extend(
                range(val_offset, val_offset + len(val_dataset))
            )
            val_offset += len(val_dataset)

    if not train_datasets:
        raise RuntimeError(
            "No valid datasets found. Check `cfg.dataset` and the "
            "`dataset_paths` entries in datasets/dataset_paths.yaml."
        )

    ### Auto-derive the model's output channel count from the chosen
    ### dataset's `targets:` block and inject it as a top-level cfg key
    ### so the model template's `out_dim: ${out_dim}` interpolation
    ### resolves before `hydra.utils.instantiate(cfg.model)`.  GLOBE's
    ### model template doesn't reference `out_dim`, so the extra key is
    ### a harmless no-op for it.
    out_dim_total = sum(
        field_dim(cast(FieldType, ftype)) for ftype in (first_targets or {}).values()
    )
    output_sets = resolve_dict(cfg, "output_sets")
    if output_sets:
        check_output_sets(
            output_sets, first_target_sources, resolve_dict(cfg, "forward_kwargs")
        )
    OmegaConf.update(cfg, "out_dim", out_dim_total, force_add=True)

    normalizer = find_normalizer(train_datasets)
    collate_fn = _build_collate(cfg, first_targets or {}, first_target_sources)
    train_dataset = _combine_datasets(train_datasets)

    if using_manifests:
        ### At least one manifest selection requires explicit samplers for
        ### the whole concatenation. The accumulated indices already include
        ### full directory-mode ranges and independent train/val offsets.
        val_dataset = _combine_datasets(val_datasets)
        train_sampler, val_sampler = _build_manifest_samplers(
            combined_train_indices,
            combined_val_indices,
            dist_manager=dist_manager,
            sampler_seed=sampler_seed,
            data_parallel_mesh=data_parallel_mesh,
        )
    else:
        ### Directory mode: separate datasets per split, with per-rank
        ### DistributedSamplers when world_size > 1.
        val_dataset = _combine_datasets(val_datasets) if val_datasets else train_dataset
        train_sampler, val_sampler = _build_directory_samplers(
            train_dataset,
            val_dataset,
            use_distributed=use_distributed,
            sampler_seed=sampler_seed,
            data_parallel_mesh=data_parallel_mesh,
        )

    ### Shared loader knobs; the two splits differ only in dataset / shuffle /
    ### sampler / drop_last.
    loader_kwargs = dict(
        batch_size=batch_size,
        collate_fn=collate_fn,
        prefetch_factor=prefetch_factor,
        num_streams=num_streams,
        use_streams=use_streams,
        seed=sampler_seed,
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        sampler=val_sampler,
        drop_last=False,
        **loader_kwargs,
    )

    ### `metrics` are now recipe-side (cfg.metrics) -- the training /
    ### inference entry points handle that. We just hand back targets here
    ### so the loss / metric calculators can be built against the dataset
    ### contract.
    dataset_info = {
        "targets": first_targets or {},
        "target_sources": first_target_sources,
        "metric_spatial_dims": first_metric_dims,
    }
    return train_loader, val_loader, normalizer, dataset_info
