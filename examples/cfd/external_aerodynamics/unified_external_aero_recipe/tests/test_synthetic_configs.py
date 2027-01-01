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

"""Synthetic end-to-end smoke tests for every recipe-style invocation of train.yaml.

Each test:

1. Composes ``conf/train.yaml`` with ``model=<...> dataset=<...> [+ overrides]``
   to mirror what each previously-named train_*.yaml recipe used to do.
2. Loads the corresponding ``datasets/<dataset>.yaml`` to read the
   ``targets:`` block and injects the resulting channel-count sum as
   ``cfg.out_dim`` (production code does the same in
   ``build_dataloaders``; the synthetic test path bypasses that and so
   has to set it explicitly).
3. Builds a synthetic post-pipeline ``DomainMesh`` matching the structure
   the dataset's pipeline would have produced.
4. Builds the recipe collate from the composed cfg's ``forward_kwargs``
   spec.
5. Instantiates the model at shrunk dimensions (small ``n_layers``,
   ``n_hidden``, ``n_head``, ``slice_num``; ``include_local_features``
   off) so each test runs in seconds on CPU.
6. Runs ``model.forward(**batch["forward_kwargs"])`` and verifies the
   output shape matches ``target_config``.
7. Computes the dict-based loss to confirm pred / target shapes line up.

Tests skip if the model class is not importable (for example, DoMINO
is not yet wired up). The test set deliberately excludes DoMINO recipes
because their ``forward_kwargs`` references fields the dataset doesn't expose
(documented in the model template comments).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import NamedTuple

import hydra
import pytest
import torch
from collate import build_collate_fn
from datasets import (
    _apply_dataset_reader_overrides,
    apply_model_config,
    load_dataset_config,
)
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from loss import LossCalculator
from omegaconf import DictConfig, OmegaConf, open_dict
from output_normalize import normalize_output_to_tensordict, resolve_output_layout
from tensordict import TensorDict
from utils import field_dim, resolve_field_weights, resolve_scheduler

from physicsnemo.datapipes.keys import as_nested_key
from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.primitives.surfaces import sphere_icosahedral

warnings.filterwarnings("ignore", category=DeprecationWarning)


_RECIPE_ROOT = Path(__file__).resolve().parent.parent


def _load_dataset_targets(dataset_name: str) -> dict[str, str]:
    """Read the ``targets:`` block out of a dataset pipeline YAML."""
    dataset_path = _RECIPE_ROOT / "datasets" / f"{dataset_name}.yaml"
    dataset_cfg = OmegaConf.load(dataset_path)
    targets = OmegaConf.to_container(dataset_cfg.targets, resolve=True)
    assert isinstance(targets, dict) and targets, f"{dataset_name} has no targets:"
    return targets


def _compose_train_cfg(
    model: str, dataset: str, *, overrides: list[str] | None = None
) -> DictConfig:
    """Compose ``conf/train.yaml`` with the given model + dataset selection.

    Mirrors what ``@hydra.main`` does at runtime, then injects
    ``cfg.out_dim`` from the chosen dataset's ``targets:`` block (the
    production launcher does the same inside ``build_dataloaders``;
    synthetic tests bypass that and have to do it themselves so the
    model template's ``${out_dim}`` interpolation resolves).
    """
    targets = _load_dataset_targets(dataset)
    out_dim = sum(field_dim(ftype) for ftype in targets.values())

    cli_overrides = [
        f"model={model}",
        f"dataset={dataset}",
        f"+out_dim={out_dim}",  # not declared in train.yaml; production sets it in build_dataloaders
        *(overrides or []),
    ]
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"),
        version_base=None,
    ):
        return compose(config_name="train", overrides=cli_overrides)


@pytest.mark.parametrize(
    "model,dataset,expected_drop",
    [
        ("globe_volume", "drivaer_ml_volume", False),
        ("smart_volume", "drivaer_ml_volume", False),
        ("geotransolver_volume", "drivaer_ml_volume", True),
        ("geotransolver_volume_highlift", "highlift_volume", True),
        ("transolver_volume", "drivaer_ml_volume", True),
        ("flare_volume", "drivaer_ml_volume", True),
        ("domino_volume", "drivaer_ml_volume", True),
    ],
)
def test_volume_dataset_reader_boundary_policy(
    model: str, dataset: str, expected_drop: bool
) -> None:
    """Point models opt into dropping boundaries; GLOBE keeps the safe default."""
    dataset_path = _RECIPE_ROOT / "datasets" / f"{dataset}.yaml"
    dataset_cfg = OmegaConf.load(dataset_path)
    train_cfg = _compose_train_cfg(model, dataset)

    assert dataset_cfg.pipeline.reader.drop_in_file_boundaries is False
    resolved = _apply_dataset_reader_overrides(dataset_cfg, train_cfg)
    assert resolved.pipeline.reader.drop_in_file_boundaries is expected_drop
    assert resolved.pipeline.reader.boundary_subsample == "cells"
    if model == "globe_volume":
        assert "dataset_reader_overrides" not in train_cfg
        assert train_cfg.forward_kwargs.boundary_meshes.vehicle == "boundaries.vehicle"


_MODEL_NAMES = sorted(p.stem for p in (_RECIPE_ROOT / "conf" / "model").glob("*.yaml"))
### conf/scheduler/step_lr.yaml.
_STEP_LR = {
    "_target_": "torch.optim.lr_scheduler.StepLR",
    "update_mode": "epoch",
    "step_size": 100,
    "gamma": 0.1,
}
### Optimizer updates per epoch, for schedules stepped after every update.
_UPDATES = 7


def _build_scheduler(
    cfg: DictConfig,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Build cfg's schedule over a one-parameter optimizer, as train.py does."""
    resolve_scheduler(cfg, updates_per_epoch=_UPDATES)
    opt = torch.optim.SGD(
        [torch.nn.Parameter(torch.zeros(1))], lr=cfg.training.optimizer.lr
    )
    return opt, hydra.utils.instantiate(cfg.training.scheduler, optimizer=opt)


@pytest.mark.parametrize(
    "model", [m for m in _MODEL_NAMES if not m.startswith(("isla", "smart"))]
)
def test_model_configs_default_to_warmup_cosine_per_update(model: str) -> None:
    """Every model config without its own schedule trains with `warmup_cosine`,
    torch's OneCycleLR, stepped after every optimizer update over the whole run,
    starting at its own learning rate / 5."""
    dataset = "drivaer_ml_surface" if "surface" in model else "drivaer_ml_volume"
    cfg = _compose_train_cfg(model, dataset)
    opt, scheduler = _build_scheduler(cfg)
    assert isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
    assert cfg.training.scheduler_update_mode == "step"
    assert scheduler.total_steps == cfg.training.num_epochs * _UPDATES
    assert opt.param_groups[0]["lr"] == pytest.approx(
        cfg.training.optimizer.lr / 5, rel=1e-12
    )


def test_readme_step_lr_override_keeps_step_lr() -> None:
    """The README gallery's `scheduler@training.scheduler=step_lr` keeps StepLR
    with its own keys, and those keys alone fail against the default."""
    model, dataset = "transolver_surface", "drivaer_ml_surface"
    cfg = _compose_train_cfg(
        model,
        dataset,
        overrides=[
            "scheduler@training.scheduler=step_lr",
            "training.scheduler.gamma=0.5",
        ],
    )
    assert cfg.training.scheduler == OmegaConf.merge(_STEP_LR, {"gamma": 0.5})
    with pytest.raises(ConfigCompositionException, match="training.scheduler.gamma"):
        _compose_train_cfg(model, dataset, overrides=["training.scheduler.gamma=0.5"])


@pytest.mark.parametrize("model", [m for m in _MODEL_NAMES if m.startswith("smart")])
def test_smart_keeps_its_step_lr(model: str) -> None:
    """SMART selects `step_lr` with its own scheduler keys, and a CLI override
    still lands on top."""
    own = OmegaConf.load(_RECIPE_ROOT / "conf" / "model" / f"{model}.yaml")
    expected = OmegaConf.merge(
        _STEP_LR, OmegaConf.select(own, "training.scheduler", default={})
    )
    dataset = "drivaer_ml_surface" if "surface" in model else "drivaer_ml_volume"
    cfg = _compose_train_cfg(model, dataset)
    assert cfg.training.scheduler == expected
    resolve_scheduler(cfg, updates_per_epoch=_UPDATES)
    assert cfg.training.scheduler_update_mode == "epoch"
    cfg = _compose_train_cfg(
        model, dataset, overrides=["training.scheduler.gamma=0.25"]
    )
    assert cfg.training.scheduler == OmegaConf.merge(expected, {"gamma": 0.25})


@pytest.mark.parametrize("epochs", [10, 14])
def test_a_one_step_warmup_becomes_none(epochs: int) -> None:
    """OneCycleLR raises ZeroDivisionError on a warmup of exactly one step: 10
    epochs of 10 updates at the default pct_start of 0.01. The resolved schedule
    then has no warmup and starts at the peak. Longer runs keep their warmup."""
    cfg = _compose_train_cfg(
        "transolver_surface",
        "drivaer_ml_surface",
        overrides=[f"training.num_epochs={epochs}"],
    )
    resolve_scheduler(cfg, updates_per_epoch=10)
    opt = torch.optim.SGD(
        [torch.nn.Parameter(torch.zeros(1))], lr=cfg.training.optimizer.lr
    )
    scheduler = hydra.utils.instantiate(cfg.training.scheduler, optimizer=opt)
    for _ in range(epochs * 10):
        opt.step()
        scheduler.step()
    peak = cfg.training.optimizer.lr
    assert cfg.training.scheduler.pct_start == (0.0 if epochs == 10 else 0.01)
    fresh = hydra.utils.instantiate(
        cfg.training.scheduler,
        optimizer=torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=peak),
    )
    first = fresh.optimizer.param_groups[0]["lr"]
    if epochs == 10:  # the decay's first step, a hair below the peak
        assert first == pytest.approx(peak, rel=1e-3)
    else:
        assert first == pytest.approx(peak / 5, rel=1e-6)


@pytest.mark.parametrize("model", [m for m in _MODEL_NAMES if m.startswith("isla")])
def test_isla_schedule_warms_up_then_decays(model: str) -> None:
    """`warmup_cosine` at the defaults, stepped after every update: 0.2 of the
    peak at the first update, the peak once 1% of the run is done, 1e-6 at the
    last update."""
    dataset = "drivaer_ml_surface" if "surface" in model else "drivaer_ml_volume"
    cfg = _compose_train_cfg(model, dataset)
    peak = cfg.training.optimizer.lr
    assert peak == 3.75e-4
    opt, scheduler = _build_scheduler(cfg)
    assert cfg.training.scheduler_update_mode == "step"
    total = cfg.training.num_epochs * _UPDATES
    lrs = []
    for _ in range(total):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()
    top = round(0.01 * total) - 1
    assert lrs[0] == pytest.approx(0.2 * peak, rel=1e-9)
    assert max(range(total), key=lrs.__getitem__) == top
    assert lrs[top] == pytest.approx(peak, rel=1e-9)
    assert lrs[-1] == pytest.approx(1e-6, rel=1e-9)
    assert all(a >= b for a, b in zip(lrs[top:], lrs[top + 1 :]))


@pytest.mark.parametrize(
    ("override", "mode", "total"),
    [(None, "step", 100 * _UPDATES), ("epoch", "epoch", 101)],
)
def test_scheduler_update_mode_overrides_the_schedule(
    override: str | None, mode: str, total: int
) -> None:
    """`training.scheduler_update_mode` forces a mode on any schedule, and the
    step count follows it. Stepped per update, a 100-epoch OneCycleLR builds."""
    epochs = 100 if override is None else 101
    overrides = [f"training.num_epochs={epochs}"]
    if override is not None:
        overrides.append(f"training.scheduler_update_mode={override}")
    cfg = _compose_train_cfg(
        "transolver_surface", "drivaer_ml_surface", overrides=overrides
    )
    _, scheduler = _build_scheduler(cfg)
    assert cfg.training.scheduler_update_mode == mode
    assert "update_mode" not in cfg.training.scheduler
    assert scheduler.total_steps == total


def test_a_schedule_without_update_mode_steps_once_per_epoch() -> None:
    """A schedule config of one's own without `update_mode` keeps stepping once
    per epoch, as before."""
    cfg = _compose_train_cfg(
        "transolver_surface",
        "drivaer_ml_surface",
        overrides=["scheduler@training.scheduler=step_lr"],
    )
    with open_dict(cfg):
        del cfg.training.scheduler.update_mode
    _, scheduler = _build_scheduler(cfg)
    assert cfg.training.scheduler_update_mode == "epoch"
    assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)


def test_scheduler_update_mode_must_be_step_or_epoch() -> None:
    """Any other update mode raises before the schedule is built."""
    cfg = _compose_train_cfg(
        "transolver_surface",
        "drivaer_ml_surface",
        overrides=["training.scheduler_update_mode=batch"],
    )
    with pytest.raises(ValueError, match="'step' or 'epoch'"):
        resolve_scheduler(cfg, updates_per_epoch=_UPDATES)


@pytest.mark.parametrize("config_name", ["train", "infer"])
def test_measure_weighted_defaults_on_and_command_line_turns_it_off(
    config_name: str,
) -> None:
    """``base.yaml`` sets ``measure_weighted: true`` for both entry points, and
    ``measure_weighted=false`` on the command line overrides it."""
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        select = ["model=transolver_surface", "dataset=drivaer_ml_surface"]
        default = compose(config_name=config_name, overrides=select)
        off = compose(
            config_name=config_name, overrides=[*select, "measure_weighted=false"]
        )
    assert default.measure_weighted is True
    assert off.measure_weighted is False


### ---------------------------------------------------------------------------
### Synthetic DomainMesh builders
### ---------------------------------------------------------------------------
###
### These wrap the shared `conftest.make_*_domain_mesh` factories with the
### larger N (80 surface cells / 200 volume points) the synthetic E2E
### pipeline needs in order for the shrunk transformer / GLOBE models to
### produce non-degenerate outputs.

from conftest import make_surface_domain_mesh, make_volume_domain_mesh  # noqa: E402


def _surface_domain_mesh(
    target_config: dict[str, str], n_cells: int = 80
) -> DomainMesh:
    """Surface DomainMesh sized for synthetic E2E testing (80 cells default)."""
    return make_surface_domain_mesh(target_config, n_cells=n_cells)


def _volume_domain_mesh(target_config: dict[str, str], n_pts: int = 200) -> DomainMesh:
    """Volume DomainMesh sized for synthetic E2E testing (200 points default)."""
    return make_volume_domain_mesh(target_config, n_pts=n_pts)


def _ab_upt_domain_mesh(mode: str) -> DomainMesh:
    """Post-pipeline point sets with unequal surface and volume query counts."""
    surface = make_surface_domain_mesh(n_cells=11)
    geometry = surface.boundaries["vehicle"].points
    boundaries = {
        "geometry": Mesh(points=geometry),
        "supernodes": Mesh(points=geometry[:5]),
    }
    if mode != "volume":
        boundaries["surface_anchors"] = Mesh(points=surface.interior.points[:7])
        if mode == "surface":
            interior = surface.interior
        else:
            boundaries["surface_queries"] = Mesh(
                points=surface.interior.points,
                point_data=surface.interior.point_data,
            )
    if mode != "surface":
        volume = make_volume_domain_mesh(n_pts=13).interior
        boundaries["volume_anchors"] = Mesh(points=volume.points[:9])
        fields = volume.point_data.select("velocity", "pressure", "nut")
        interior = Mesh(
            points=volume.points,
            point_data=fields,
        )
    return DomainMesh(
        interior=interior, boundaries=boundaries, global_data=surface.global_data
    )


### ---------------------------------------------------------------------------
### Model-shrinking overrides
### ---------------------------------------------------------------------------


### Override knobs that don't change the model's external interface
### (input / output channel counts) but make the model much cheaper to
### run on CPU. Per-class because each model exposes a different set of
### shrinkable knobs.
_MODEL_SHRINK_OVERRIDES: dict[str, dict] = {
    "ABUPT": {
        "hidden_dim": 24,
        "num_heads": 3,
        "num_interaction_blocks": 1,
        "num_shared_layers": 1,
        "num_decoder_layers": 1,
        "pooling_chunk_size": 31,
        "query_chunk_size": 4,
        "radius_search_backend": "torch",
    },
    "SMART": {
        "hidden_dim": 16,
        "num_heads": 2,
        "num_layers": 2,
        "num_latents": 8,
        "geometry_subsample": 16,
    },
    "GeoTransolver": {
        "n_layers": 2,
        "n_hidden": 32,
        "slice_num": 16,
        "n_head": 2,
        # Local-features path needs ball-query ops that are heavy on CPU and
        # do not exercise our changes; disable for the smoke test.
        "include_local_features": False,
    },
    "Transolver": {
        "n_layers": 2,
        "n_hidden": 32,
        "slice_num": 16,
        "n_head": 2,
    },
    "FLARE": {
        "n_layers": 2,
        "n_hidden": 32,
        "slice_num": 16,
        "n_head": 2,
    },
}


def _shrink_model_cfg(model_cfg: DictConfig) -> DictConfig:
    """Apply the per-class shrink overrides to a model config."""
    target = model_cfg._target_
    cls_name = target.split(".")[-1]
    overrides = _MODEL_SHRINK_OVERRIDES.get(cls_name)
    if overrides is None:
        return model_cfg
    return OmegaConf.merge(model_cfg, OmegaConf.create(overrides))


### ---------------------------------------------------------------------------
### Recipes under test (the previously-named train_*.yaml files mapped
### to (model, dataset, [overrides]) tuples for the new train.yaml).
### ---------------------------------------------------------------------------


### DoMINO is excluded by design (illustrative-only forward_kwargs.data_dict
### references fields the dataset doesn't expose).


class _RecipeSpec(NamedTuple):
    recipe_id: str
    model: str
    dataset: str
    domain: str
    overrides: list[str]


_TENSOR_INPUT_RECIPES: list[_RecipeSpec] = [
    _RecipeSpec(
        "ab_upt_surface",
        "ab_upt_surface",
        "drivaer_ml_surface_point_sets",
        "ab_upt_surface",
        [],
    ),
    _RecipeSpec(
        "ab_upt_volume",
        "ab_upt_volume",
        "drivaer_ml_volume_point_sets",
        "ab_upt_volume",
        [],
    ),
    _RecipeSpec(
        "ab_upt_joint",
        "ab_upt_joint",
        "drivaer_ml_joint_point_sets",
        "ab_upt_joint",
        [],
    ),
    _RecipeSpec("smart_surface", "smart_surface", "drivaer_ml_surface", "surface", []),
    _RecipeSpec("smart_volume", "smart_volume", "drivaer_ml_volume", "volume", []),
    _RecipeSpec(
        "geotransolver_surface",
        "geotransolver_surface",
        "drivaer_ml_surface",
        "surface",
        [],
    ),
    _RecipeSpec(
        "geotransolver_volume",
        "geotransolver_volume",
        "drivaer_ml_volume",
        "volume",
        [],
    ),
    _RecipeSpec(
        "geotransolver_fa_surface",
        "geotransolver_surface",
        "drivaer_ml_surface",
        "surface",
        ["+model.attention_type=GALE_FA"],
    ),
    _RecipeSpec(
        "geotransolver_fa_volume",
        "geotransolver_volume",
        "drivaer_ml_volume",
        "volume",
        [
            "+model.attention_type=GALE_FA",
            "model.n_layers=20",
            "model.state_mixing_mode=concat_project",
        ],
    ),
    _RecipeSpec(
        "geotransolver_fa_highlift_surface",
        "geotransolver_surface",
        "highlift_surface",
        "surface",
        ["+model.attention_type=GALE_FA"],
    ),
    _RecipeSpec(
        "transolver_surface", "transolver_surface", "drivaer_ml_surface", "surface", []
    ),
    _RecipeSpec(
        "transolver_volume", "transolver_volume", "drivaer_ml_volume", "volume", []
    ),
    _RecipeSpec("flare_surface", "flare_surface", "drivaer_ml_surface", "surface", []),
    _RecipeSpec("flare_volume", "flare_volume", "drivaer_ml_volume", "volume", []),
    _RecipeSpec(
        "highlift_surface", "geotransolver_surface", "highlift_surface", "surface", []
    ),
    _RecipeSpec(
        "highlift_volume",
        "geotransolver_volume_highlift",
        "highlift_volume",
        "volume",
        [],
    ),
]


### ---------------------------------------------------------------------------
### Test driver
### ---------------------------------------------------------------------------


def _output_to_tensordict(
    output, target_config: dict[str, str], n_spatial_dims: int = 3, **layout
) -> TensorDict:
    """Mirror the output-normalization step in ``train.forward_pass``.

    Dispatches on output type the same way the production code does:
    ``Mesh`` outputs use ``output.point_data.select(*target_config)``;
    tensor outputs go through :func:`split_concat_by_target` (with
    DoMINO-style ``(vol, surf)`` tuple unwrapping). The choice of
    ``output_type`` is inferred here from the value's runtime type so a
    single helper can drive both the tensor- and mesh-input parametrized
    suites.
    """
    output_type = "mesh" if isinstance(output, Mesh) else "tensors"
    return normalize_output_to_tensordict(
        output, target_config, output_type, n_spatial_dims, **layout
    )


@pytest.mark.parametrize("entry", ["train", "infer"])
@pytest.mark.parametrize(
    "model,dataset,reference",
    [
        ("transolver_surface", "highlift_surface", 2679.5),
        ("flare_surface", "shift_suv_estate_surface", 38.89),
        ("geotransolver_surface", "drivaer_ml_surface", 38.89),
        ("transolver_volume", "drivaer_ml_volume", 38.89),
        ("flare_volume", "drivaer_ml_volume", 38.89),
        ("geotransolver_volume", "drivaer_ml_volume", 38.89),
        ("geotransolver_volume_highlift", "highlift_volume", 2679.5),
    ],
)
def test_freestream_input(entry, model, dataset, reference):
    """Keep relative speed and direction, including when broadcasting over cells."""
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        cfg = compose(
            config_name=entry, overrides=[f"model={model}", f"dataset={dataset}"]
        )
    targets = _load_dataset_targets(dataset)
    domain = (
        _volume_domain_mesh(targets)
        if dataset.endswith("_volume")
        else _surface_domain_mesh(targets)
    )
    spec = OmegaConf.to_container(cfg.forward_kwargs, resolve=True)
    collate = build_collate_fn("tensors", spec, targets)
    for speed in (reference, reference / 2):
        u = torch.tensor([0.8, 0.0, -0.6]) * speed
        domain.global_data["U_inf"] = u.clone()
        kwargs = collate([(domain, {})])["forward_kwargs"]
        if model.startswith("geotransolver"):
            actual, count = kwargs["global_embedding"], 1
        else:
            actual, count = kwargs["fx"], domain.interior.n_points
        torch.testing.assert_close(actual, (u / reference).expand(1, count, 3))
        torch.testing.assert_close(domain.global_data["U_inf"], u)


@pytest.mark.parametrize("entry", ["train", "infer"])
def test_raw_freestream_checkpoint(entry):
    """The same override restores the original input for training and inference."""
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        cfg = compose(
            config_name=entry,
            overrides=[
                "model=geotransolver_volume_highlift",
                "dataset=highlift_volume",
                "freestream_reference_speed=1.0",
            ],
        )
    targets = _load_dataset_targets(cfg.dataset)
    domain = _volume_domain_mesh(targets)
    spec = OmegaConf.to_container(cfg.forward_kwargs, resolve=True)
    expected = domain.global_data["U_inf"].clone().view(1, 1, 3)
    batch = build_collate_fn("tensors", spec, targets)([(domain, {})])
    assert torch.equal(batch["forward_kwargs"]["global_embedding"], expected)


@pytest.mark.parametrize(
    "recipe_id,model,dataset,domain,overrides",
    _TENSOR_INPUT_RECIPES,
    ids=[r.recipe_id for r in _TENSOR_INPUT_RECIPES],
)
def test_tensor_input_config_synthetic_e2e(
    recipe_id: str,
    model: str,
    dataset: str,
    domain: str,
    overrides: list[str],
) -> None:
    """Build a synthetic DomainMesh, run the configured model end-to-end."""
    train_cfg = _compose_train_cfg(model, dataset, overrides=overrides)

    ### The chosen model template must declare a tensor-input contract
    ### for the test driver below to work (it builds tensor batches via
    ### the collate's `input_type='tensors'` branch).
    input_type = OmegaConf.select(train_cfg, "input_type")
    output_type = OmegaConf.select(train_cfg, "output_type")
    assert input_type == "tensors", (
        f"{recipe_id}: {model=} has {input_type=}, not 'tensors'"
    )
    assert output_type == "tensors", (
        f"{recipe_id}: {model=} has {output_type=}, not 'tensors'"
    )

    target_config = _load_dataset_targets(dataset)

    ### Build a synthetic post-pipeline DomainMesh.
    if domain.startswith("ab_upt_"):
        ds = _ab_upt_domain_mesh(domain.removeprefix("ab_upt_"))
    elif domain == "surface":
        ds = _surface_domain_mesh(target_config)
    elif domain == "volume":
        ds = _volume_domain_mesh(target_config)
    else:  # pragma: no cover -- table-only typo guard
        raise ValueError(f"Unknown domain {domain!r}")

    ### Build the recipe collate the same way `build_dataloaders` would.
    forward_kwargs_spec = OmegaConf.to_container(train_cfg.forward_kwargs, resolve=True)
    dataset_cfg = OmegaConf.load(_RECIPE_ROOT / "datasets" / f"{dataset}.yaml")
    target_sources = (
        OmegaConf.to_container(dataset_cfg.target_sources, resolve=True)
        if "target_sources" in dataset_cfg
        else None
    )
    collate = build_collate_fn(
        input_type="tensors",
        forward_kwargs_spec=forward_kwargs_spec,
        target_config=target_config,
        target_sources=target_sources,
    )
    batch = collate([(ds, {})])

    ### Instantiate model with shrunk knobs. Skip if the model class
    ### is not importable in this environment (e.g., experimental gates).
    try:
        small_model_cfg = _shrink_model_cfg(train_cfg.model)
        model_inst = hydra.utils.instantiate(small_model_cfg, _convert_="partial")
    except (ImportError, ModuleNotFoundError) as e:
        pytest.skip(f"model class not importable: {e}")

    ### Forward and verify output shape matches the target channel count.
    with torch.no_grad():
        output = model_inst(**batch["forward_kwargs"])
    pred_td = _output_to_tensordict(
        output, target_config, **resolve_output_layout(train_cfg)
    )

    for name in target_config:
        key = as_nested_key(name)
        assert key in pred_td.keys(include_nested=True, leaves_only=True), (
            f"{name} missing from pred"
        )
        pred_t = pred_td[key]
        target_t = batch["targets"][key]
        assert pred_t.shape == target_t.shape, (
            f"shape mismatch for {name}: pred={tuple(pred_t.shape)} "
            f"vs target={tuple(target_t.shape)}"
        )

    ### Loss computes without errors.
    field_weights = (
        OmegaConf.to_container(
            OmegaConf.select(
                train_cfg, "training.field_weights", default=OmegaConf.create({})
            ),
            resolve=True,
        )
        or None
    )
    lc = LossCalculator(
        target_config=target_config,
        loss_type=train_cfg.training.loss_type,
        field_weights=field_weights,
    )
    loss, _ = lc(pred_td, batch["targets"])
    assert torch.isfinite(loss), f"loss not finite: {float(loss)}"


### ---------------------------------------------------------------------------
### GLOBE (mesh-input / mesh-output) recipes
### ---------------------------------------------------------------------------


### Different shrink overrides for GLOBE: it has no n_layers / n_hidden in the
### transformer sense; instead, dial down `n_communication_hyperlayers` and
### kernel MLP sizes. `expand_far_targets` is left True (matches default).
_GLOBE_SHRINK_OVERRIDES = {
    "n_communication_hyperlayers": 1,
    "hidden_layer_sizes": [16, 16],
    "n_latent_scalars": 4,
    "n_latent_vectors": 2,
    "n_spherical_harmonics": 2,
}


_ISLA_SMALL = ["model.hidden=16", "model.n_layers=1", "model.n_slices=4"]

_MESH_INPUT_RECIPES: list[tuple[str, str, str, str, list[str]]] = [
    ("globe_surface", "globe_surface", "drivaer_ml_surface", "surface", []),
    ("globe_volume", "globe_volume", "drivaer_ml_volume", "volume", []),
    ("isla_surface", "isla_surface", "drivaer_ml_surface", "surface", _ISLA_SMALL),
    (
        "isla_surface_shift_suv",
        "isla_surface_shift_suv",
        "shift_suv_estate_surface",
        "surface",
        _ISLA_SMALL,
    ),
    (
        "isla_surface_highlift",
        "isla_surface_highlift",
        "highlift_surface",
        "surface",
        _ISLA_SMALL,
    ),
    ("isla_volume", "isla_volume", "drivaer_ml_volume", "volume", _ISLA_SMALL),
    (
        "isla_volume_joint",
        "isla_volume_joint",
        "drivaer_ml_volume",
        "volume",
        _ISLA_SMALL,
    ),
]


@pytest.mark.parametrize(
    "recipe_id,model,dataset,domain,overrides",
    _MESH_INPUT_RECIPES,
    ids=[r[0] for r in _MESH_INPUT_RECIPES],
)
def test_mesh_input_config_synthetic_e2e(
    recipe_id: str,
    model: str,
    dataset: str,
    domain: str,
    overrides: list[str],
) -> None:
    """Same shape as the tensor-input test but for GLOBE-style mesh I/O.

    Builds a synthetic post-pipeline DomainMesh, instantiates GLOBE with
    shrunk kernel sizes, runs ``forward()`` with the mesh-native batch
    (no batch dim added), and confirms the output Mesh's ``point_data``
    contains every target field at the right shape.
    """
    train_cfg = _compose_train_cfg(model, dataset, overrides=overrides)

    assert OmegaConf.select(train_cfg, "input_type") == "mesh"
    assert OmegaConf.select(train_cfg, "output_type") == "mesh"

    target_config = _load_dataset_targets(dataset)

    if domain == "surface":
        ds = _surface_domain_mesh(target_config)
    elif domain == "volume":
        ds = _volume_domain_mesh(target_config)
    else:  # pragma: no cover
        raise ValueError(f"Unknown domain {domain!r}")
    ### The other boundaries a model reads (ISLA's tunnel), as one triangle each.
    read = OmegaConf.select(train_cfg, "forward_kwargs.boundary_meshes", default={})
    extra = {
        name: Mesh(points=torch.eye(3) * 8.0 + i, cells=torch.tensor([[0, 1, 2]]))
        for i, name in enumerate(read)
        if name not in ds.boundary_names
    }
    task = OmegaConf.select(train_cfg, "extra_task")
    if task is not None:
        ### The model's extra prediction set, from a closed vehicle that
        ### carries DrivAerML's stored wall fields.
        vehicle = sphere_icosahedral.load(subdivisions=1)
        n = vehicle.n_cells
        extra["vehicle"] = vehicle.with_data(
            cell_data={
                "pMeanTrim": torch.randn(n) * 100,
                "wallShearStressMeanTrim": torch.randn(n, 3),
            }
        )
    if extra:
        ds = DomainMesh(
            interior=ds.interior,
            boundaries={**dict(ds.boundaries.items()), **extra},
            global_data=ds.global_data,
        )
    target_sources = None
    if task is not None:
        for t_cfg in task.transforms:
            ds = hydra.utils.instantiate(t_cfg).apply_to_domain(ds)
        target_config = {**target_config, **OmegaConf.to_container(task.targets)}
        target_sources = {
            name: task.target_sources.get(name, f"interior.point_data.{name}")
            for name in target_config
        }

    forward_kwargs_spec = OmegaConf.to_container(train_cfg.forward_kwargs, resolve=True)
    collate = build_collate_fn(
        input_type="mesh",
        forward_kwargs_spec=forward_kwargs_spec,
        target_config=target_config,
        target_sources=target_sources,
    )
    batch = collate([(ds, {})])

    ### Shrink GLOBE while preserving the externally-visible
    ### `output_schema` and `boundary_source_schemas`.
    small_model_cfg = (
        OmegaConf.merge(train_cfg.model, OmegaConf.create(_GLOBE_SHRINK_OVERRIDES))
        if model.startswith("globe")
        else train_cfg.model
    )
    try:
        model_inst = hydra.utils.instantiate(small_model_cfg, _convert_="partial")
    except (ImportError, ModuleNotFoundError) as e:
        pytest.skip(f"GLOBE not importable: {e}")

    with torch.no_grad():
        output = model_inst(**batch["forward_kwargs"])
    pred_td = normalize_output_to_tensordict(
        output,
        target_config,
        "mesh",
        targets=batch["targets"],
        **resolve_output_layout(train_cfg),
    )

    for name in target_config:
        assert name in pred_td.keys(), f"{name} missing from pred"
        pred_t = pred_td[name]
        target_t = batch["targets"][name]
        assert pred_t.shape == target_t.shape, (
            f"shape mismatch for {name}: pred={tuple(pred_t.shape)} "
            f"vs target={tuple(target_t.shape)}"
        )

    lc = LossCalculator(
        target_config=target_config,
        loss_type=train_cfg.training.loss_type,
        field_weights=resolve_field_weights(train_cfg),
    )
    loss, _ = lc(pred_td, batch["targets"])
    assert torch.isfinite(loss), f"loss not finite: {float(loss)}"


def test_isla_volume_joint_is_isla_volume_plus_the_wall_set() -> None:
    """The joint config composes as isla_volume with only the wall-set keys
    added or changed."""
    base = OmegaConf.to_container(
        _compose_train_cfg("isla_volume", "drivaer_ml_volume")
    )
    joint = OmegaConf.to_container(
        _compose_train_cfg("isla_volume_joint", "drivaer_ml_volume")
    )
    wall_set = "boundaries.vehicle_points"
    assert joint.pop("extra_task")["target_sources"] == {
        "pressure_wall": f"{wall_set}.point_data.pressure_wall",
        "wss": f"{wall_set}.point_data.wss",
    }
    assert joint.pop("output_sets") == {
        "interior": {"velocity": "velocity", "pressure": "pressure", "nut": "nut"},
        wall_set: {"pressure_wall": "pressure", "wss": "wss"},
    }
    assert joint["forward_kwargs"].pop("prediction_points") == {
        "concat_point_sets": ["interior", wall_set]
    }
    base["forward_kwargs"].pop("prediction_points")
    assert joint["model"]["output_schema"].pop("wss") == {"rank": 1}
    assert joint == base


@pytest.mark.parametrize(
    "model, dataset",
    [
        ("isla_surface", "drivaer_ml_surface"),
        ("isla_volume", "drivaer_ml_volume"),
        ("isla_volume_joint", "drivaer_ml_volume"),
    ],
)
def test_isla_configs_declare_the_reversed_vehicle(model: str, dataset: str) -> None:
    """Each ISLA config reverses the vehicle, so the dataset as it reads it declares
    outward normals and keeps DrivAerML's wall shear on the fluid side."""
    cfg = _compose_train_cfg(model, dataset)
    stored = load_dataset_config(_RECIPE_ROOT / "datasets" / f"{dataset}.yaml")
    assert (stored.surface_normals_point, stored.wall_shear_acts_on) == (
        "inward",
        "fluid",
    )
    adapted = apply_model_config(stored, cfg)
    assert (adapted.surface_normals_point, adapted.wall_shear_acts_on) == (
        "outward",
        "fluid",
    )


### ---------------------------------------------------------------------------
### Train + infer on several prediction sets, end to end
### ---------------------------------------------------------------------------

_SETS_MODELS = """
import torch
from physicsnemo.mesh import Mesh


class Branch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.surface, self.volume = torch.nn.Linear(3, 4), torch.nn.Linear(3, 4)

    def forward(self, surface_points, volume_points):
        return self.surface(surface_points), self.volume(volume_points)


class Pointwise(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(3, 4)

    def forward(self, prediction_points):
        out = self.head(prediction_points.points)
        return Mesh(
            points=prediction_points.points,
            point_data={"p": out[..., 0], "vec": out[..., 1:]},
        )
"""

_SETS_DATASET = {
    "pipeline": {
        "reader": {
            "_target_": "${dp:DomainMeshReader}",
            "path": "${train_datadir}",
            "pattern": "run_*/domain_*.pdmsh",
        },
        "transforms": [
            {
                "_target_": "${dp:NonDimensionalizeByMetadata}",
                "fields": {
                    "pressure": "pressure",
                    "velocity": "velocity",
                    "wss": "stress",
                },
            },
            {
                "_target_": "${dp:NormalizeMeshFields}",
                "fields": {
                    "pressure": {"type": "scalar", "mean": 0.5, "std": 2.0},
                    "velocity": {"type": "vector", "mean": [0.1, 0, 0], "std": 0.5},
                    "wss": {"type": "vector", "mean": [0, 0, 0], "std": 0.01},
                },
            },
        ],
    },
    ### The README's naming: targets named apart from their source fields.
    "targets": {
        "volume.pressure": "scalar",
        "volume.velocity": "vector",
        "surface.pressure": "scalar",
        "surface.wss": "vector",
    },
    "target_sources": {
        "volume.pressure": "interior.point_data.pressure",
        "volume.velocity": "interior.point_data.velocity",
        "surface.pressure": "boundaries.surface_queries.point_data.pressure",
        "surface.wss": "boundaries.surface_queries.point_data.wss",
    },
}

_SETS_LAYOUTS = {
    "branch": {
        "input_type": "tensors",
        "output_type": "tensors",
        "forward_kwargs": {
            "surface_points": "boundaries.surface_queries.points",
            "volume_points": "interior.points",
        },
        "output_groups": [
            ["surface.pressure", "surface.wss"],
            ["volume.pressure", "volume.velocity"],
        ],
        "model": {"_target_": "e2e_models.Branch"},
    },
    "single_decoder": {
        "input_type": "mesh",
        "output_type": "mesh",
        "forward_kwargs": {
            "prediction_points": {
                "concat_point_sets": ["interior", "boundaries.surface_queries"]
            }
        },
        "output_sets": {
            "interior": {"volume.pressure": "p", "volume.velocity": "vec"},
            "boundaries.surface_queries": {
                "surface.pressure": "p",
                "surface.wss": "vec",
            },
        },
        "model": {"_target_": "e2e_models.Pointwise"},
    },
}


def _write_sets_data(root: Path) -> dict[str, DomainMesh]:
    """Volume samples with a surface point set at the vehicle cell centroids."""
    g = torch.Generator().manual_seed(0)
    val = {}
    for split, n in (("train", 2), ("val", 2)):
        for i in range(n):
            vehicle = Mesh(
                points=torch.randn(16, 3, generator=g),
                cells=torch.stack(
                    [torch.randperm(16, generator=g)[:3] for _ in range(8)]
                ),
            )
            surface = Mesh(
                points=vehicle.cell_centroids,
                point_data={
                    "pressure": torch.randn(8, generator=g) * 100,
                    "wss": torch.randn(8, 3, generator=g),
                },
            )
            interior = Mesh(
                points=torch.randn(20, 3, generator=g) * 3,
                point_data={
                    "pressure": torch.randn(20, generator=g) * 100,
                    "velocity": torch.randn(20, 3, generator=g) * 30,
                },
            )
            domain = DomainMesh(
                interior=interior,
                boundaries={"vehicle": vehicle, "surface_queries": surface},
                global_data={
                    "U_inf": torch.tensor([30.0, 0.0, 0.0]),
                    "p_inf": torch.tensor(10.0),
                    "rho_inf": torch.tensor(1.2),
                    "L_ref": torch.tensor(2.0),
                },
            )
            path = root / split / f"run_{i}" / "domain_0.pdmsh"
            path.parent.mkdir(parents=True)
            domain.save(str(path))
            if split == "val":
                val[f"run_{i}"] = domain
    return val


@pytest.mark.parametrize("layout", list(_SETS_LAYOUTS))
def test_prediction_sets_train_and_infer(layout: str, tmp_path: Path) -> None:
    """Train one epoch and infer: exports are physical, forces use the surface set."""
    raw = _write_sets_data(tmp_path / "data")
    dataset = {
        "train_datadir": str(tmp_path / "data" / "train"),
        "val_datadir": str(tmp_path / "data" / "val"),
        **_SETS_DATASET,
    }
    OmegaConf.save(OmegaConf.create(dataset), tmp_path / "sets.yaml")
    (tmp_path / "conf" / "model").mkdir(parents=True)
    (tmp_path / "conf" / "model" / "sets.yaml").write_text(
        "# @package _global_\n" + OmegaConf.to_yaml(_SETS_LAYOUTS[layout])
    )
    (tmp_path / "e2e_models.py").write_text(_SETS_MODELS)

    common = [
        "model=sets",
        f"dataset={tmp_path / 'sets'}",
        f"hydra.searchpath=[file://{tmp_path / 'conf'}]",
        "run_id=sets",
        "compile=false",
        "precision=float32",
        "augment=false",
        "sampling_resolution=null",
        "train_split=null",
        "dataloader.num_workers=1",
        "dataloader.use_streams=false",
        "dataloader.pin_memory=false",
    ]
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), *sys.path, os.environ.get("PYTHONPATH", "")]
        ),
    }
    runs = tmp_path / "runs"
    for script, extra in (
        ("train.py", ["val_split=null", "training.num_epochs=1", f"output_dir={runs}"]),
        (
            "infer.py",
            [
                "infer_split=null",
                f"checkpoint_dir={runs}",
                f"output_dir={tmp_path / 'infer'}",
            ],
        ),
    ):
        result = subprocess.run(  # noqa: S603 - the recipe scripts, with test arguments
            [
                sys.executable,
                str(_RECIPE_ROOT / "src" / script),
                *common,
                *extra,
                f"hydra.run.dir={tmp_path / 'hydra' / script}",
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    predictions = sorted((tmp_path / "infer" / "sets" / "predictions").glob("*.pdmsh"))
    assert len(predictions) == len(raw)
    for path in predictions:
        saved = DomainMesh.load(str(path))
        source = next(d for run, d in raw.items() if run in path.name)
        for mesh, fields in (
            ("interior", ("pressure", "velocity")),
            ("surface_queries", ("pressure", "wss")),
        ):
            got = saved.interior if mesh == "interior" else saved.boundaries[mesh]
            want = source.interior if mesh == "interior" else source.boundaries[mesh]
            for field in fields:
                torch.testing.assert_close(
                    got.point_data[f"true_{field}"].reshape(
                        want.point_data[field].shape
                    ),
                    want.point_data[field],
                    rtol=1e-4,
                    atol=1e-3,
                )
                assert got.point_data[f"pred_{field}"].shape[0] == got.n_points

    records = [
        json.loads(line)
        for line in (tmp_path / "infer" / "sets" / "metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    forces = [r for r in records if r.get("phase") == "infer_forces_summary"]
    assert forces and forces[0]["num_samples"] == len(raw)
    assert forces[0]["num_skipped"] == 0
