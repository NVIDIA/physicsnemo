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

"""Train and score free-running forecasts using the same prepared-corpus contract."""

import json
import math
import os
import tempfile
from functools import partial
from pathlib import Path

import torch

from nof.data.prepared_artifact import file_sha256
from nof.field import build_field_operator, open_field_dataset
from nof.forecast import run_forecast_epoch


def _path(case, key):
    value = case.get(key)
    if not value:
        raise ValueError(f"Set case.{key} for this stage")
    return Path(value).expanduser().resolve()


def _device(value):
    return torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else value
    )


def _models(case, spec, dataset, device):
    field_root = _path(case, "corpus_root")
    identity = {
        "field_manifest_sha256": file_sha256(field_root / "manifest.json"),
        "normalization_sha256": file_sha256(field_root / "normalization.json"),
        "target_order": list(dataset.output_channel_names),
    }
    field = build_field_operator(spec["arch"], dataset, **spec["mapping"]).to(device)
    well_cfg = spec["well"]
    mode = well_cfg["mode"]
    feedback_source = well_cfg.get("feedback", "off")
    if feedback_source not in {"off", "analytic"}:
        raise ValueError("well.feedback must be off or analytic")
    if mode == "off" and feedback_source != "off":
        raise ValueError(
            "Analytic BHP feedback requires the active temporal well model"
        )
    if mode == "off":
        return field, None, None, None, identity
    if mode != "temporal":
        raise ValueError(f"Unknown well mode {mode!r}")
    from nof.data.prepare_wells import load_well_case, load_well_scalers

    well_root = _path(case, "well_root")
    bundle = load_well_scalers(well_root, field_root / "manifest.json")
    index_path = well_root / "manifest.json"
    identity["well_manifest_sha256"] = file_sha256(index_path)
    read_case = partial(load_well_case, well_root, dataset.manifest)
    if bundle is None:
        splits = ("train", "val") if dataset.mode == "train" else (dataset.mode,)
        for split in splits:
            for case_id in dataset.manifest.splits[split]:
                case_steps = read_case(case_id)["steps"]
                if any(
                    well["completions"] for step in case_steps for well in step["wells"]
                ):
                    raise ValueError(
                        f"{split} case {case_id} has completions but no fitted training well scalers"
                    )
        return field, None, None, None, identity
    from wells.forecast import TemporalWellModel

    head = TemporalWellModel(bundle, **well_cfg["head"]).to(device)
    fields = {ch.keyword.upper() for ch in dataset.target_channel_specs}
    phases = {
        "oil_water_v1": {"PRESSURE", "SWAT"},
        "three_phase_v1": {"PRESSURE", "SWAT", "SGAS"},
    }
    if fields != phases[head.phase_profile]:
        raise ValueError("Well scaler phases differ from the prepared field targets")
    feedback = None
    if feedback_source == "analytic":
        from wells.analytic import AnalyticBHP
        from wells.pressure_feedback import CHANNELS, AnalyticFeedback

        from nof.data.analytic_inputs import load_feedback_inputs
        from nof.data.well_schedule import ANALYTIC_CONNECTION_POLICY

        read_case = partial(
            load_well_case, well_root, dataset.manifest, analytic_completions=True
        )
        existing = {v.name.upper() for v in dataset.input_channel_specs}
        existing.update(
            v.keyword.upper() for v in dataset.input_channel_specs if v.keyword
        )
        if existing.intersection(CHANNELS):
            raise ValueError(
                "Analytic feedback creates its own BHP planes; remove stored BHP inputs"
            )
        control_policy = well_cfg.get("feedback_control_policy", "declared")
        scaling_policy = well_cfg.get("feedback_scaling", "observed_role")
        fluid, scaling, read_static = load_feedback_inputs(
            well_root, dataset.manifest, scaling_policy=scaling_policy
        )
        solver = AnalyticBHP(
            fluid,
            phase_profile=head.phase_profile,
            control_policy=control_policy,
            numerical_policy="stable_v1",
        ).to(device)
        feedback = AnalyticFeedback(
            solver, scaling, read_static, scaling_policy=scaling_policy
        )
        identity["bhp_feedback"] = {
            "version": 1,
            "channels": list(CHANNELS),
            "control_policy": control_policy,
            "numerical_policy": "stable_v1",
            "connection_policy": ANALYTIC_CONNECTION_POLICY,
            "role_scaling": scaling,
            **(
                {"scaling_policy": scaling_policy}
                if scaling_policy != "observed_role"
                else {}
            ),
        }
    return field, head, read_case, feedback, identity


def _bhp_sources(head, feedback):
    """Identify the configured reporting head and the field's pressure input."""
    return {
        "reported_bhp_source": "learned" if head is not None else None,
        "bhp_feedback_source": "analytic" if feedback is not None else "off",
    }


def _field_weights(options, dataset):
    """Select loss weights in the prepared keyword order for the active phases."""
    weights = options["field_weights"]
    return [weights.get(ch.keyword.upper(), 1.0) for ch in dataset.target_channel_specs]


def _save_best(checkpoint, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train(cfg):
    """Fit on training cases and save the epoch with lowest validation field loss."""
    case = cfg["case"]
    root = _path(case, "corpus_root")
    run = _path(case, "run_root")
    spec = {key: cfg[key] for key in ("arch", "mapping", "well")}
    if (
        case.get("feedback_scaling", "observed_role") != "observed_role"
        and spec["well"].get("feedback") == "analytic"
    ):
        spec["well"] = {**spec["well"], "feedback_scaling": case["feedback_scaling"]}
    options = cfg["training"]
    epochs, lr = options["epochs"], options["learning_rate"]
    if type(epochs) is not int or epochs < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Training requires positive epochs and learning_rate")
    weight = spec["well"].get("loss_weight", 0.0)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("well.loss_weight must be finite and nonnegative")
    inputs = [root]
    if spec["well"]["mode"] != "off":
        inputs.append(_path(case, "well_root"))
    if any(run.is_relative_to(path) or path.is_relative_to(run) for path in inputs):
        raise ValueError("Use a new run directory separate from the prepared inputs")
    train_data, val_data = [
        open_field_dataset(
            root, spec["mapping"]["mode"], split=split, verify_split_only=True
        )
        for split in ("train", "val")
    ]
    device = _device(cfg["device"])
    seed = options["seed"]
    torch.manual_seed(seed)
    field, head, read_case, feedback, identity = _models(case, spec, train_data, device)
    parameters = list(field.parameters())
    if head is not None:
        parameters.extend(head.parameters())
    optimizer = torch.optim.Adam(parameters, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    order_generator = torch.Generator().manual_seed(seed)
    run.mkdir(parents=True, exist_ok=False)
    best = math.inf
    best_epoch = None
    arguments = dict(
        field_weights=_field_weights(options, train_data),
        device=device,
        well_model=head,
        well_cases=read_case,
        feedback=feedback,
        well_loss_weight=weight if head is not None else 0.0,
    )
    sources = _bhp_sources(head, feedback)
    with (run / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            order = torch.randperm(len(train_data), generator=order_generator).tolist()
            training = run_forecast_epoch(
                field,
                train_data,
                optimizer=optimizer,
                case_order=order,
                grad_clip_norm=options["grad_clip_norm"],
                **arguments,
            )
            validation = run_forecast_epoch(field, val_data, **arguments)
            training.update(sources)
            validation.update(sources)
            entry = {"epoch": epoch, "train": training, "validation": validation}
            record = json.dumps(entry, allow_nan=False)
            loss = validation["field_loss"]
            if not math.isfinite(loss):
                raise ValueError("Validation field loss must be finite")
            if loss < best:
                best = loss
                best_epoch = epoch
                _save_best(
                    {
                        "schema_version": 1,
                        "epoch": epoch,
                        "validation_field_loss": loss,
                        "spec": spec,
                        "identity": identity,
                        "training": options,
                        "field_state": field.state_dict(),
                        "well_state": head.state_dict() if head is not None else None,
                    },
                    run / "best.pt",
                )
            log.write(record + "\n")
            log.flush()
            scheduler.step()
    return {
        "best_epoch": best_epoch,
        "validation_field_loss": best,
        "epochs": epochs,
        "requested_bhp_feedback": spec["well"].get("feedback", "off"),
        **sources,
        "requested_well_mode": spec["well"]["mode"],
        "well_mode": "temporal" if head is not None else "off",
    }


def evaluate(cfg):
    """Restore the selected field and well weights and score the declared split."""
    case = cfg["case"]
    split = cfg["split"]
    if split not in {"val", "test"}:
        raise ValueError("Select val or test for held-out evaluation")
    run = _path(case, "run_root")
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("schema_version") != 1:
        raise ValueError("Unsupported forecast checkpoint version")
    spec = checkpoint["spec"]
    device = _device(cfg["device"])
    dataset = open_field_dataset(
        _path(case, "corpus_root"),
        spec["mapping"]["mode"],
        split=split,
        verify_split_only=True,
    )
    field, head, read_case, feedback, identity = _models(case, spec, dataset, device)
    if identity != checkpoint["identity"] or (head is None) != (
        checkpoint["well_state"] is None
    ):
        raise ValueError(
            "Prepared field or well artifacts differ from the selected checkpoint"
        )
    field.load_state_dict(checkpoint["field_state"], strict=True)
    if head is not None:
        saved = checkpoint["well_state"]
        for name in ("center", "scale", "response_scale"):
            fitted = getattr(head, name).detach().cpu()
            if (
                name not in saved
                or saved[name].dtype != fitted.dtype
                or not torch.equal(saved[name], fitted)
            ):
                raise ValueError(
                    f"Checkpoint scaler {name} differs from the prepared training scaler"
                )
        head.load_state_dict(saved, strict=True)
    report = run_forecast_epoch(
        field,
        dataset,
        field_weights=_field_weights(checkpoint["training"], dataset),
        device=device,
        well_model=head,
        well_cases=read_case,
        feedback=feedback,
        well_loss_weight=spec["well"].get("loss_weight", 0.0)
        if head is not None
        else 0.0,
    )
    report.update(
        epoch=checkpoint["epoch"],
        requested_bhp_feedback=spec["well"].get("feedback", "off"),
        requested_well_mode=spec["well"]["mode"],
        well_mode="temporal" if head is not None else "off",
        identity=identity,
        **_bhp_sources(head, feedback),
    )
    data = json.dumps(report, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=run, delete=False
    ) as stream:
        stream.write(data + "\n")
        temporary = Path(stream.name)
    try:
        os.replace(temporary, run / f"{split}_metrics.json")
    finally:
        temporary.unlink(missing_ok=True)
    return report
