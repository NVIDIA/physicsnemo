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
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from nof.checkpoint import (
    checkpoint_field_losses,
    restore_epoch,
    restore_weights,
    save_epoch,
    training_directory,
)
from nof.data.prepared_artifact import file_sha256
from nof.distributed import (
    checkpoint_rng,
    forecast_device,
    initialize_replicas,
    matching_workers,
    primary_io,
    world_size,
)
from nof.field import build_field_operator, forecast_query_locations, open_field_dataset
from nof.field_bounds import build_field_bounds
from nof.forecast import (
    LEGACY_MIN_REFERENCE_NORM,
    NORNE_MIN_REFERENCE_NORM,
    resolve_field_loss_types,
    run_forecast_epoch,
    valid_field_weight,
    validate_min_reference_norm,
)
from nof.sample_weights import build_sample_weights
from nof.spatial_losses import SpatialLoss, resolve_spatial_losses


def _path(case, key):
    value = case.get(key)
    if not value:
        raise ValueError(f"Set case.{key} for this stage")
    return Path(value).expanduser().resolve()


def _models(case, spec, dataset, device):
    field_root = _path(case, "corpus_root")
    identity = {
        "field_manifest_sha256": file_sha256(field_root / "manifest.json"),
        "normalization_sha256": file_sha256(field_root / "normalization.json"),
        "target_order": list(dataset.output_channel_names),
    }
    well_cfg = spec["well"]
    mode = well_cfg["mode"]
    feedback_source = well_cfg.get("feedback", "off")
    if feedback_source not in {"off", "analytic", "learned"}:
        raise ValueError("well.feedback must be off, analytic or learned")
    if mode == "off" and feedback_source != "off":
        raise ValueError("BHP feedback requires the active temporal well model")
    if mode not in {"off", "temporal"}:
        raise ValueError(f"Unknown well mode {mode!r}")
    feedback_channels = ()
    if mode == "temporal":
        from nof.data.prepare_wells import load_well_case, load_well_scalers

        well_root = _path(case, "well_root")
        bundle = load_well_scalers(well_root, field_root / "manifest.json")
        if bundle is not None and feedback_source != "off":
            from wells.pressure_feedback import CHANNELS

            feedback_channels = CHANNELS
    field = build_field_operator(
        spec["arch"],
        dataset,
        feedback_channels=feedback_channels,
        **spec["mapping"],
    ).to(device)
    if spec["mapping"]["mode"] == "fixed_hydraulic":
        identity["hydraulic_mapping"] = field.hydraulic_contract
    if dataset.manifest.geometry_policy == "per_realization":
        identity["case_geometry"] = field.geometry_contract
    if (sensor_contract := getattr(field, "sensor_contract", None)) is not None:
        identity["ordered_sensors"] = sensor_contract
    if (binding := getattr(field, "mionet_inputs", None)) is not None:
        identity["mionet_inputs"] = {
            "branch1": list(binding.channels[0]),
            "branch2": list(binding.channels[1]),
        }
    if getattr(field, "previous_state_in_primary", False):
        identity["forcing_order"] = [*dataset.input_channel_names, *feedback_channels]
    if mode == "off":
        return field, None, None, None, identity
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
    fields = [ch.keyword.lower() for ch in dataset.target_channel_specs]
    required = bundle["schema"]["phase_schema"]["completion_fields"]
    if sorted(fields) != sorted(required):
        raise ValueError(
            f"Active wells require predicted {', '.join(required)} for {head.phase_profile}; "
            f"selected {', '.join(fields)}. Use well=off for a partial field state."
        )
    feedback = None
    if feedback_channels:
        existing = {v.name.upper() for v in dataset.input_channel_specs}
        existing.update(
            v.keyword.upper() for v in dataset.input_channel_specs if v.keyword
        )
        if existing.intersection(feedback_channels):
            raise ValueError(
                "Feedback creates its own BHP planes; remove stored BHP inputs"
            )
        feedback, identity["bhp_feedback"] = _pressure_feedback(
            well_cfg, well_root, dataset.manifest, head.phase_profile, device
        )
        if feedback_source == "analytic":
            read_case = partial(
                load_well_case, well_root, dataset.manifest, analytic_completions=True
            )
    return field, head, read_case, feedback, identity


def _pressure_feedback(well_cfg, well_root, manifest, phase_profile, device):
    """Build the selected pressure source and the identity checked on restore."""
    from wells.pressure_feedback import CHANNELS, AnalyticFeedback, LearnedFeedback

    control = well_cfg.get("feedback_control_policy", "declared")
    scaling = well_cfg.get("feedback_scaling", "observed_role")
    identity = {"version": 1, "channels": list(CHANNELS), "control_policy": control}
    if scaling != "observed_role":
        identity["scaling_policy"] = scaling
    if well_cfg["feedback"] == "learned":
        from nof.data.analytic_inputs import load_learned_feedback_inputs

        if control != "declared":
            raise ValueError(
                "Learned BHP feedback requires feedback_control_policy=declared"
            )
        stats, read_support = load_learned_feedback_inputs(
            well_root, manifest, scaling_policy=scaling
        )
        feedback = LearnedFeedback(stats, read_support, scaling_policy=scaling)
        identity.update(source="learned", pressure_unit="bar")
    else:
        from wells.analytic import AnalyticBHP

        from nof.data.analytic_inputs import load_feedback_inputs
        from nof.data.well_schedule import ANALYTIC_CONNECTION_POLICY

        fluid, stats, read_static = load_feedback_inputs(
            well_root, manifest, scaling_policy=scaling
        )
        solver = AnalyticBHP(
            fluid,
            phase_profile=phase_profile,
            control_policy=control,
            numerical_policy="stable_v1",
        ).to(device)
        feedback = AnalyticFeedback(solver, stats, read_static, scaling_policy=scaling)
        identity.update(
            numerical_policy="stable_v1", connection_policy=ANALYTIC_CONNECTION_POLICY
        )
    identity["role_scaling"] = stats
    return feedback, identity


def _bhp_sources(head, feedback):
    """Identify the configured reporting head and the field's pressure input."""
    return {
        "reported_bhp_source": "learned" if head is not None else None,
        "bhp_feedback_source": feedback.source if feedback is not None else "off",
    }


def _field_keywords(dataset):
    """Return simulator keywords in the model's output order."""
    return [ch.keyword.upper() for ch in dataset.target_channel_specs]


def _field_weights(options, dataset):
    """Select loss weights in the prepared keyword order for the active phases."""
    weights = options["field_weights"]
    return [weights.get(key, 1.0) for key in _field_keywords(dataset)]


def _configure_field_loss(options, dataset, resume):
    """Resolve the requested objectives and weights on the selected simulator fields."""
    keywords = _field_keywords(dataset)
    configured = options.get("field_losses")
    kinds = resolve_field_loss_types(keywords, configured)
    terms = resolve_spatial_losses(options.pop("spatial_losses", []), keywords)
    if terms:
        options["spatial_losses"] = terms
    weights = options["field_weights"]
    if not isinstance(weights, dict):
        raise ValueError("field_weights must map simulator keywords to weights")
    if configured is not None:
        canonical = {}
        for name, value in weights.items():
            if not isinstance(name, str) or not name.strip() or name != name.strip():
                raise ValueError("field_weights requires nonempty simulator keywords")
            if name.upper() in canonical:
                raise ValueError(f"Duplicate field_weights keyword {name!r}")
            canonical[name.upper()] = value
        weights = canonical
    selected_weights = {key: weights.get(key, 1.0) for key in keywords}
    if any(
        not valid_field_weight(w)
        for w in (selected_weights if configured is None else weights).values()
    ):
        raise ValueError("Field weights must be finite positive float32 values")
    floor = options.get("relative_l2_min_norm")
    if floor is not None:
        floor = validate_min_reference_norm(floor)
    elif not resume:
        floor = (
            LEGACY_MIN_REFERENCE_NORM
            if configured is None
            else NORNE_MIN_REFERENCE_NORM
        )
    # A null floor on resume is resolved from the admitted checkpoint.
    options.update(
        field_losses=dict(zip(keywords, kinds, strict=True)),
        field_weights=selected_weights,
        relative_l2_min_norm=floor,
    )


def train(cfg):
    """Fit on training cases and save the epoch with lowest validation field loss."""
    with forecast_device(cfg["device"]) as device:
        return _train(cfg, device)


def _train(cfg, device):
    """Validate the shared training contract before building the replicas."""
    with matching_workers("training configuration and prepared data") as receipt:
        case = cfg["case"]
        root = _path(case, "corpus_root")
        run = _path(case, "run_root")
        spec = {key: cfg[key] for key in ("arch", "mapping", "well")}
        if case.get("feedback_scaling", "observed_role") != "observed_role" and spec[
            "well"
        ].get("feedback") in {"analytic", "learned"}:
            spec["well"] = {
                **spec["well"],
                "feedback_scaling": case["feedback_scaling"],
            }
        options = dict(cfg["training"])
        resume = options.pop("resume", False)
        stop = options.pop("stop_after_epoch", None)
        epochs, lr = options["epochs"], options["learning_rate"]
        if type(epochs) is not int or epochs < 1:
            raise ValueError("Training requires positive epochs")
        if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("Training requires a finite positive learning_rate")
        for key in ("field_weight_decay", "well_weight_decay", "min_learning_rate"):
            value = options.setdefault(key, 0.0)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if options["min_learning_rate"] > lr:
            raise ValueError("min_learning_rate cannot exceed learning_rate")
        if type(resume) is not bool:
            raise ValueError("training.resume must be true or false")
        if stop is None:
            stop = epochs
        if type(stop) is not int or not 1 <= stop <= epochs:
            raise ValueError(
                "training.stop_after_epoch must be within the total epoch budget"
            )
        weight = spec["well"].get("loss_weight", 0.0)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("well.loss_weight must be finite and nonnegative")
        inputs = [root]
        if spec["well"]["mode"] != "off":
            inputs.append(_path(case, "well_root"))
        if any(run.is_relative_to(path) or path.is_relative_to(run) for path in inputs):
            raise ValueError(
                "Use a new run directory separate from the prepared inputs"
            )
        train_data, val_data = [
            open_field_dataset(
                root,
                spec["mapping"]["mode"],
                split=split,
                target_fields=case.get("target_fields"),
                verify_split_only=True,
                shared_verification=True,
            )
            for split in ("train", "val")
        ]
        if train_data.output_channel_names != train_data.manifest.target_channel_names:
            spec["target_fields"] = list(train_data.output_channel_names)
        _configure_field_loss(options, train_data, resume)
        bounds = build_field_bounds(
            options.pop("field_bounds", []), train_data, training=True
        )
        if bounds is not None:
            options["field_bounds"] = bounds.settings
        samples = build_sample_weights(options.pop("sample_weights", []), train_data)
        if samples is not None:
            options["sample_weights"] = samples.settings
        spatial = (
            SpatialLoss(options["spatial_losses"], train_data)
            if "spatial_losses" in options
            else None
        )
        locations = forecast_query_locations(
            case.get("query_locations"), spec["arch"], train_data, spec["mapping"]
        )
        if locations is not None:
            spec["query_locations"] = locations
        seed = options["seed"]
        torch.manual_seed(seed)
        field, head, read_case, feedback, identity = _models(
            case, spec, train_data, device
        )
        if getattr(field, "sensor_contract", None) is not None and hasattr(
            field, "verify_sensor_support"
        ):
            field.verify_sensor_support(val_data)
        if world_size() > 1:
            feedback_width = len(identity.get("bhp_feedback", {}).get("channels", ()))
            _initialize_lifts(
                field,
                len(train_data.input_channel_names) + feedback_width,
                train_data.num_output_channels,
            )
        # Older grid checkpoints omit the implicit single-report history.
        arch = spec["arch"]
        if arch.get("kind") in (None, "mionet") and arch.get("input_window") == 1:
            spec["arch"] = dict(arch)
            spec["arch"].pop("input_window")
        spec["mapping"] = dict(spec["mapping"])
        if spec["mapping"].get("logical_shape") is None:
            spec["mapping"].pop("logical_shape", None)
        if spec["mapping"]["mode"] != "fixed_hydraulic":
            spec["mapping"].pop("transmissibility_cutoff", None)
        contract = {
            "spec": spec,
            "identity": identity,
            "training": options,
            "device_type": device.type,
        }
        receipt.update(
            contract,
            prepared_manifests=[
                train_data.manifest.fingerprint,
                val_data.manifest.fingerprint,
            ],
            input_roots=[str(path) for path in inputs],
            run_root=str(run),
            resume=resume,
            stop_after_epoch=stop,
        )
    return _fit(
        (field, head, read_case, feedback),
        contract,
        device,
        run,
        resume,
        stop,
        train_data,
        val_data,
        spatial,
        bounds,
        samples,
    )


def _initialize_lifts(field, forcing_width, target_width):
    """Materialize spatial lifts in forward order without reading an extra case."""
    from nof.models.unet_operator import FieldOperator

    core = next(
        (module for module in field.modules() if isinstance(module, FieldOperator)),
        None,
    )
    if core is None:  # FNO4D and global MLP branches already have eager input layers.
        return
    primary_width = forcing_width + (
        target_width if getattr(core, "previous_state_in_primary", False) else 0
    )
    secondary_width = target_width
    if (binding := getattr(core, "mionet_inputs", None)) is not None:
        primary_width, secondary_width = map(len, binding.channels)
    for branch, channels in (
        (core.branch1, primary_width),
        (getattr(core, "branch2", None), secondary_width),
    ):
        if branch is None:
            continue
        # Each lift receives all history channels and a single coordinate grid.
        width = channels * getattr(core, "input_window", 1)
        if branch.coord_features:
            width += branch.dimension
        for layer in branch.lift.modules():
            if (
                isinstance(layer, torch.nn.LazyLinear)
                and layer.has_uninitialized_params()
            ):
                sample = torch.empty(
                    (1, width), device=layer.weight.device, dtype=layer.weight.dtype
                )
                layer.initialize_parameters(sample)


def _optimizer_and_scheduler(field, head, options):
    """Build coupled Adam groups and the epoch-based cosine schedule."""
    field_decay, well_decay = (
        options["field_weight_decay"],
        options["well_weight_decay"],
    )
    if field_decay == 0 and well_decay == 0:
        # Preserve parameter order and single-group layout for existing checkpoints.
        parameters = list(field.parameters())
        if head is not None:
            parameters.extend(head.parameters())
        optimizer = torch.optim.Adam(parameters, lr=options["learning_rate"])
    else:
        decayed, branches, wells = [], [], []
        for name, parameter in field.named_parameters():
            if parameter.requires_grad:
                exempt = field_decay > 0 and not {"branch1", "branch2"}.isdisjoint(
                    name.split(".")[:-1]
                )
                group = branches if exempt else decayed
                group.append((f"field.{name}", parameter))
        if head is not None:
            wells = [
                (f"well.{name}", p)
                for name, p in head.named_parameters()
                if p.requires_grad
            ]
        groups = []
        for named, decay in (
            (decayed, field_decay),
            (branches, 0.0),
            (wells, well_decay),
        ):
            if named:
                names, parameters = zip(*named)
                groups.append(
                    dict(
                        params=list(parameters),
                        param_names=list(names),
                        weight_decay=decay,
                    )
                )
        optimizer = torch.optim.Adam(groups, lr=options["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=options["epochs"], eta_min=options["min_learning_rate"]
    )
    return optimizer, scheduler


def _fit(
    models,
    contract,
    device,
    run,
    resume,
    stop,
    train_data,
    val_data,
    spatial,
    bounds,
    samples,
):
    """Fit verified replicas and publish each epoch from the primary rank."""
    field, head, read_case, feedback = models
    spec, options = contract["spec"], contract["training"]
    seed = options["seed"]
    if not resume:
        initialize_replicas(field, head, seed)
    optimizer, scheduler = _optimizer_and_scheduler(field, head, options)
    order_generator = torch.Generator().manual_seed(seed)
    with ExitStack() as stack:
        with primary_io() as primary:
            if primary:
                stack.enter_context(training_directory(run, resume))
        completed, history, best_epoch, best, best_digest = 0, [], None, math.inf, None
        if resume:
            completed, history, best_epoch, best, best_digest = restore_epoch(
                run,
                contract,
                field,
                head,
                optimizer,
                scheduler,
                order_generator,
                device,
                stop,
            )
        arguments = dict(
            field_weights=_field_weights(options, train_data),
            field_loss_types=[
                options["field_losses"][key] for key in _field_keywords(train_data)
            ],
            min_reference_norm=options["relative_l2_min_norm"],
            device=device,
            well_model=head,
            well_cases=read_case,
            feedback=feedback,
            well_loss_weight=spec["well"].get("loss_weight", 0.0)
            if head is not None
            else 0.0,
        )
        sources = _bhp_sources(head, feedback)
        for epoch in range(completed + 1, stop + 1):
            order = torch.randperm(len(train_data), generator=order_generator).tolist()
            training = run_forecast_epoch(
                field,
                train_data,
                optimizer=optimizer,
                spatial_loss=spatial,
                field_bounds=bounds,
                sample_weights=samples,
                case_order=order,
                grad_clip_norm=options["grad_clip_norm"],
                **arguments,
            )
            scheduler.step()
            validation = run_forecast_epoch(
                field,
                val_data,
                query_locations=spec.get("query_locations"),
                **arguments,
            )
            training.update(sources)
            validation.update(sources)
            entry = {"epoch": epoch, "train": training, "validation": validation}
            loss = validation["field_loss"]
            if not math.isfinite(loss):
                raise ValueError("Validation field loss must be finite")
            improved = loss < best
            if improved:
                best, best_epoch = loss, epoch
            rng = checkpoint_rng(order_generator, device)
            with primary_io() as primary:
                if not primary:
                    continue
                history.append(entry)
                record = (json.dumps(entry, allow_nan=False) + "\n").encode()
                checkpoint = {
                    **contract,
                    "schema_version": 3,
                    "kind": "single_device_training"
                    if world_size() == 1
                    else "distributed_training",
                    "epoch": epoch,
                    "history": history,
                    "field_state": field.state_dict(),
                    "well_state": head.state_dict() if head is not None else None,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "rng_state": rng,
                    "best_epoch": best_epoch,
                    "best_loss": best,
                    "best_sha256": best_digest,
                }
                if world_size() > 1:
                    checkpoint["world_size"] = world_size()
                best_digest = save_epoch(run, checkpoint, improved, record)
    return {
        "best_epoch": best_epoch,
        "validation_field_loss": best,
        "epochs": stop,
        "total_epochs": options["epochs"],
        "requested_bhp_feedback": spec["well"].get("feedback", "off"),
        **sources,
        "requested_well_mode": spec["well"]["mode"],
        "well_mode": "temporal" if head is not None else "off",
    }


def evaluate(cfg):
    """Restore the selected field and well weights and score the declared split."""
    with forecast_device(cfg["device"]) as device:
        return _evaluate(cfg, device)


def _evaluate(cfg, device):
    """Evaluate the selected checkpoint with the current process group."""
    with matching_workers("evaluation configuration and prepared data") as receipt:
        case = cfg["case"]
        split = cfg["split"]
        if split not in {"val", "test"}:
            raise ValueError("Select val or test for held-out evaluation")
        run = _path(case, "run_root")
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint.get("schema_version") not in (1, 2) or "kind" in checkpoint:
            raise ValueError("Unsupported forecast checkpoint version")
        spec = checkpoint["spec"]
        requested_targets = case.get("target_fields")
        if requested_targets is None:
            requested_targets = spec.get("target_fields")
        dataset = open_field_dataset(
            _path(case, "corpus_root"),
            spec["mapping"]["mode"],
            split=split,
            target_fields=requested_targets,
            verify_split_only=True,
            shared_verification=True,
        )
        saved_targets = spec.get(
            "target_fields", list(dataset.manifest.target_channel_names)
        )
        if list(dataset.output_channel_names) != saved_targets:
            raise ValueError(
                f"Requested target order differs from the checkpoint: expected {saved_targets}"
            )
        keywords = _field_keywords(dataset)
        bounds = build_field_bounds(
            cfg.get("field_bounds", []), dataset, training=False
        )
        loss_types, norm_floor = checkpoint_field_losses(
            checkpoint["training"],
            keywords,
            legacy=checkpoint["schema_version"] == 1,
        )
        field, head, read_case, feedback, identity = _models(
            case, spec, dataset, device
        )
        if identity != checkpoint["identity"] or (head is None) != (
            checkpoint["well_state"] is None
        ):
            raise ValueError(
                "Prepared field or well artifacts differ from the selected checkpoint"
            )
        requested = case.get("query_locations")
        if requested is None:
            requested = spec.get("query_locations")
        locations = forecast_query_locations(
            requested, spec["arch"], dataset, spec["mapping"]
        )
        restore_weights(checkpoint, field, head)
        receipt.update(
            run_root=str(run),
            corpus_root=str(_path(case, "corpus_root")),
            well_root=str(_path(case, "well_root"))
            if spec["well"]["mode"] != "off"
            else None,
            split=split,
            prepared_manifest=dataset.manifest.fingerprint,
            field_bounds=bounds.settings if bounds else [],
            query_locations=locations,
            identity=identity,
            spec=spec,
            epoch=checkpoint["epoch"],
            training=checkpoint["training"],
            device_type=device.type,
        )
    report = run_forecast_epoch(
        field,
        dataset,
        field_weights=_field_weights(checkpoint["training"], dataset),
        field_bounds=bounds,
        field_loss_types=[loss_types[key] for key in keywords],
        min_reference_norm=norm_floor,
        score_well_ratios=True,
        query_locations=locations,
        export_queries=locations is not None,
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
    with primary_io() as primary:
        if primary:
            _write_report(run / f"{split}_metrics.json", report)
    return report


def _write_report(path, report):
    """Publish the JSON report as one same-directory replacement."""
    data = json.dumps(report, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        stream.write(data + "\n")
        temporary = Path(stream.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
