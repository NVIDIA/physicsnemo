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
"""Free-running field and well forecasts on the prepared active-cell support."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence

import torch
from torch import nn

from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.distributed import rank, world_size
from nof.distributed_epoch import (
    epoch_cases,
    gather_case_reports,
    sync_running_statistics,
)
from nof.field_bounds import FieldBounds
from nof.sample_weights import SampleWeights
from nof.spatial_losses import SpatialLoss, valid_field_weight
from physicsnemo.distributed import fused_all_reduce

_FIELD_LOSS_TYPES = ("relative_l2", "l1", "mse")
LEGACY_MIN_REFERENCE_NORM = 1e-8
NORNE_MIN_REFERENCE_NORM = 1e-3


def _report_metrics(names, sums):
    """Report population errors in simulator units, retaining empty populations."""
    result = {}
    for name, (absolute, squared, count) in zip(names, sums.T.tolist(), strict=True):
        if not math.isfinite(absolute) or not math.isfinite(squared):
            raise ValueError(f"Nonfinite physical error for {name}")
        result[name] = {
            "count": int(count),
            "mae": absolute / count if count else None,
            "rmse": math.sqrt(squared / count) if count else None,
        }
    return result


def resolve_field_loss_types(keywords, configured):
    """Select the data-fitting loss for each simulator keyword in prediction order."""
    if configured is None:
        return ["l1" if key.upper() == "SGAS" else "relative_l2" for key in keywords]
    if not isinstance(configured, Mapping):
        raise ValueError("field_losses must map simulator keywords to loss types")
    named = {}
    for key, kind in configured.items():
        if not isinstance(key, str) or not key.strip() or key != key.strip():
            raise ValueError("field_losses requires a nonempty simulator keyword")
        if key.upper() in named:
            raise ValueError(f"Duplicate field_losses keyword {key!r}")
        if kind not in _FIELD_LOSS_TYPES:
            raise ValueError(
                f"Unknown field loss {kind!r} for {key}. Expected one of {_FIELD_LOSS_TYPES}"
            )
        named[key.upper()] = kind
    try:
        return [named[key.upper()] for key in keywords]
    except KeyError as exc:
        raise ValueError(f"Missing field_losses entry for {exc.args[0]}") from exc


def validate_min_reference_norm(value):
    """Require a positive normal float32 floor for the prepared field tensors."""
    bounds = torch.finfo(torch.float32)
    if type(value) not in (float, int) or not bounds.tiny <= value <= bounds.max:
        raise ValueError(
            "relative_l2_min_norm must be positive, finite and normal in float32"
        )
    return float(value)


def _field_loss(
    predicted,
    reference,
    loss_types,
    weights,
    min_reference_norm,
    cell_weights=None,
    lead_weights=None,
):
    """Reduce normalized fields over the original active cells at one forecast lead."""
    errors = predicted - reference
    if lead_weights is not None:
        weights = weights * lead_weights
    if cell_weights is not None or lead_weights is not None:
        # Exclude before taking norms or squares to avoid zero times infinity.
        excluded = weights == 0
        if cell_weights is not None:
            excluded = excluded | (cell_weights == 0)
        errors = errors.masked_fill(excluded, 0)
        reference = reference.masked_fill(excluded, 0)
    if "relative_l2" in loss_types:
        # Keep the columnwise reduction also used by pre-policy checkpoints.
        # vector_norm gives a finite zero subgradient at an exact match.
        residual, target = errors, reference
        if cell_weights is not None:
            root = cell_weights.sqrt()
            residual, target = residual * root, target * root
        error_norm = torch.linalg.vector_norm(residual, dim=0)
        reference_norm = torch.linalg.vector_norm(target, dim=0).clamp_min(
            min_reference_norm
        )
        # At zero error, avoid an overflowing weight / floor in the backward pass.
        denominator = torch.where(error_norm == 0, 1.0, reference_norm)
        relative = error_norm / denominator
    terms = []
    for i, kind in enumerate(loss_types):
        if kind == "relative_l2":
            terms.append(relative[i])
        else:
            values = errors[:, i].abs() if kind == "l1" else errors[:, i].square()
            if cell_weights is not None:
                values = values * cell_weights[:, i]
            terms.append(values.mean())
    return weights.dot(torch.stack(terms))


def _well_steps(data, case_id, report_ids, times):
    """Check that controls and predicted fields describe the same report sequence."""
    case = data(case_id)
    steps = case["steps"]
    if case["case_id"] != case_id or [s["timestep_id"] for s in steps] != report_ids:
        raise ValueError(f"Well and field report identities differ for {case_id}")
    days = torch.tensor([s["time_days"] for s in steps], dtype=torch.float64)
    if not torch.isfinite(days).all() or not (torch.diff(days) > 0).all():
        raise ValueError(f"Invalid well report times for {case_id}")
    elapsed = times.detach().cpu().double()
    if not torch.allclose(elapsed - elapsed[0], days - days[0], rtol=1e-6, atol=1e-5):
        raise ValueError(f"Well and field report times differ for {case_id}")
    return steps


def _score_counts(steps, keys):
    """Count eligible targets over forecast reports so sparse wells get correct weights."""
    return [
        sum(
            well["response_eligible"][key]
            for step in steps[1:]
            for well in step["wells"]
        )
        for key in keys
    ]


def _physical_fields(dataset, values, fields):
    """Restore named predicted completion inputs on the canonical active rows."""
    physical = dataset.restore_target_units(values)
    return dict(zip(fields, physical.unbind(dim=-1), strict=True))


def field_for_case(model, dataset, case_id):
    """Resolve a case-specific transfer once, or use an already shared operator."""
    bind = getattr(model, "for_case", None)
    return model if bind is None else bind(dataset, case_id)


def predict_from_state(
    model, forcing, state, target_times, *, history=None, query_points=None
):
    """Forecast a block from known forcing and the preceding field states.

    At startup the first available report fills the missing history slots.
    Keep inputs on the original cells until the model applies its grid mapping.
    """
    if query_points is not None and getattr(model, "sensor_contract", None) is None:
        raise ValueError(
            "External query locations require an ordered-sensor vector operator"
        )
    length = getattr(model, "input_window", 1)
    if length > 1:
        if history is None:
            history = deque(maxlen=length)
        if not history:
            history.extend([(forcing, state)] * (length - 1))
        history.append((forcing, state))
        forcing = torch.cat([pair[0] for pair in history], dim=-2)
        state = torch.cat([pair[1] for pair in history], dim=-2)
    if hasattr(model, "mionet_inputs"):
        if model.mionet_inputs is None:
            raise ValueError(
                "MIONet forecasting requires branch inputs bound to a prepared dataset"
            )
        primary, secondary = model.mionet_inputs.select(forcing, state)
        return model(primary, x_branch2=secondary, target_times=target_times)
    if getattr(model, "previous_state_in_primary", False):
        packed = torch.cat((forcing, state), dim=-1)
        if query_points is not None:
            return model(packed, target_times=target_times, query_points=query_points)
        return model(packed, target_times=target_times)
    return model(forcing, x_branch2=state, target_times=target_times)


class _CaseQueryReadout:
    """Bind observation locations to a single grid and score exact simulator rows."""

    def __init__(self, locations, dataset, field, sums, export):
        from nof.data.query_locations import bind_query_locations

        points, rows = bind_query_locations(
            locations, dataset.grid, field.query_logical_shape
        )
        self.points = points.to(sums.device)
        self.query_indices = torch.tensor(
            [i for i, row in enumerate(rows) if row is not None],
            dtype=torch.long,
            device=sums.device,
        )
        self.active_rows = torch.tensor(
            [row for row in rows if row is not None],
            dtype=torch.long,
            device=sums.device,
        )
        self.sums = sums
        self.report = {"reference_rows": list(rows), "reports": []} if export else None

    def observe(self, case_data, values, truth, report_id, days, bounds=None):
        """Record direct predictions in physical units and pool errors on matching rows."""
        expected = (1, self.points.shape[0], 1, self.sums.shape[-1])
        if not isinstance(values, torch.Tensor) or values.shape != expected:
            actual = (
                tuple(values.shape)
                if isinstance(values, torch.Tensor)
                else type(values).__name__
            )
            raise ValueError(
                f"query readout: Expected tensor of shape {expected} but got {actual}."
            )
        raw = values[0, :, 0, :]
        physical = case_data.restore_target_units(raw)
        if bounds is not None:
            physical = bounds.reported(raw, physical)
        elif not torch.isfinite(physical).all():
            raise ValueError("Nonfinite external query prediction")
        if self.active_rows.numel():
            delta = (
                physical[self.query_indices].double()
                - case_data.restore_target_units(truth[self.active_rows]).double()
            )
            self.sums[0] += delta.abs().sum(dim=0)
            self.sums[1] += delta.square().sum(dim=0)
            self.sums[2] += delta.shape[0]
        if self.report is not None:
            self.report["reports"].append(
                {
                    "report_id": report_id,
                    "time_days": float(days),
                    "predictions": physical.tolist(),
                }
            )


def run_forecast_epoch(
    model: nn.Module,
    dataset: PreparedReservoirDataset,
    *,
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
    well_model: nn.Module | None = None,
    feedback=None,
    well_cases: Callable[[str], Mapping] | None = None,
    well_loss_weight: float = 0.0,
    case_order: Sequence[int] | None = None,
    field_weights: Sequence[float] | None = None,
    field_loss_types: Sequence[str] | None = None,
    spatial_loss: SpatialLoss | None = None,
    field_bounds: FieldBounds | None = None,
    sample_weights: SampleWeights | None = None,
    min_reference_norm: float = LEGACY_MIN_REFERENCE_NORM,
    grad_clip_norm: float | None = None,
    score_well_ratios: bool = False,
    query_locations: Sequence[Mapping] | None = None,
    export_queries: bool = False,
) -> dict:
    """Train or score one split using only its initial field and known forcing.

    Each update uses the mean case objective over one realization per participating
    rank. The final group can contain fewer cases. Detached predictions
    seed the next block. Each report advances the well history and BHP feedback
    in order, including the final partial block. A well loss differentiates through
    its predicted completion fields. Each nonempty response channel is weighted
    equally after averaging over its eligible observations within the realization.
    Field loss types follow the selected targets in order and act on normalized
    active-cell values. The relative-L2 denominator floors the reference L2 norm.
    Optional spatial terms use decoded physical errors during training only.
    Sample weighting applies only to the normalized training field objective.
    Bounds can project the next state independently of field reporting.
    Raw predictions always supply the losses, well model and BHP calculation.
    Metrics pool physical errors across all cases, active cells and forecast leads.
    """
    training = optimizer is not None
    if spatial_loss is not None and not training:
        raise ValueError("Spatial losses are training-only")
    if sample_weights is not None and not training:
        raise ValueError("Sample weights are training-only")
    penalize = field_bounds is not None and bool(field_bounds.penalties)
    if penalize and not training:
        raise ValueError("Field bounds penalties are training-only")
    if score_well_ratios and (training or dataset.mode not in {"val", "test"}):
        raise ValueError(
            "Supplemental well ratios require a validation or test forecast"
        )
    learned_feedback = getattr(feedback, "source", None) == "learned"
    if query_locations is not None:
        if training or dataset.mode not in {"val", "test"}:
            raise ValueError(
                "External query readouts require validation or test forecasts"
            )
        if getattr(model, "sensor_contract", None) is None:
            raise ValueError(
                "External query locations require an ordered-sensor vector operator"
            )
    if grad_clip_norm is not None and (
        not math.isfinite(grad_clip_norm) or grad_clip_norm <= 0
    ):
        raise ValueError("grad_clip_norm must be positive and finite")
    if training and dataset.mode != "train":
        raise ValueError("An optimizer may only be used on the training split")
    if feedback is not None and well_model is None:
        raise ValueError(
            "BHP feedback requires prepared well data and a temporal response model"
        )
    if (well_model is None) != (well_cases is None):
        raise ValueError("Supply the well model and prepared well cases together")
    if well_loss_weight < 0 or not math.isfinite(well_loss_weight):
        raise ValueError("well_loss_weight must be nonnegative and finite")
    if well_model is None and well_loss_weight:
        raise ValueError("A well loss requires an enabled well model")
    if not getattr(model, "consumes_previous_state", False):
        raise ValueError(
            "Free-running forecasting requires an operator configured to consume previous_state"
        )
    report_ids = list(dataset.timestep_ids)
    if len(report_ids) < 2:
        raise ValueError("A forecast requires a seed and at least one later report")
    order = list(range(len(dataset))) if case_order is None else list(case_order)
    if sorted(order) != list(range(len(dataset))) or not order:
        raise ValueError("case_order must contain each realization in the split once")
    time_channels = [
        i for i, c in enumerate(dataset.input_channel_specs) if c.source == "time"
    ]
    if len(time_channels) != 1:
        raise ValueError("Forecasting requires one known simulation-time feature")
    clock = time_channels[0]
    keywords = [s.keyword.upper() for s in dataset.target_channel_specs]
    if field_loss_types is None:
        field_loss_types = resolve_field_loss_types(keywords, None)
    if (
        isinstance(field_loss_types, str)
        or not isinstance(field_loss_types, Sequence)
        or len(field_loss_types) != len(keywords)
        or any(kind not in _FIELD_LOSS_TYPES for kind in field_loss_types)
    ):
        raise ValueError(f"Supply one of {_FIELD_LOSS_TYPES} for each selected target")
    min_reference_norm = validate_min_reference_norm(min_reference_norm)
    if field_weights is None:
        field_weights = [1.25 if key == "PRESSURE" else 1.0 for key in keywords]
    if len(field_weights) != len(keywords) or any(
        not valid_field_weight(w) for w in field_weights
    ):
        raise ValueError(
            "Supply a finite positive field weight for each target channel"
        )
    device = torch.device(device)
    physical_keys = [k.lower() for k in keywords]
    field_names = dataset.output_channel_names
    well_names = () if well_model is None else well_model.target_names
    ratio_names = ()
    if score_well_ratios and well_model is not None:
        ratio_names = ("WWCT", "WGOR") if "WGPR" in well_names else ("WWCT",)
    field_sums = torch.zeros((3, len(keywords)), dtype=torch.float64, device=device)
    lead_count = len(report_ids) - 1
    field_leads = field_sums.new_zeros((lead_count, 3, len(keywords)))
    well_leads = field_sums.new_zeros((lead_count, 3, len(well_names)))
    well_sums = field_sums.new_zeros((3, len(well_names)))
    ratio_sums = field_sums.new_zeros((4, len(ratio_names)))
    query_sums = torch.zeros_like(field_sums) if query_locations is not None else None
    per_case_queries = {}
    field_objective = field_sums.new_zeros(())
    if spatial_loss is not None:
        spatial_objective = field_sums.new_zeros(())
    if penalize:
        bounds_objective = field_sums.new_zeros(())
    well_objective = field_sums.new_zeros(())
    coverage = {
        "forecast_reports": 0,
        "well_rows": 0,
        "valid_feature_rows": 0,
        "eligible_responses": 0,
    }
    per_case_wells = {}
    feedback_counts = Counter()
    well_cases_scored = 0
    model.train(training)
    if well_model is not None:
        from wells.forecast import measure_well_ratios, measure_well_responses

        well_model.train(training)
    variable = (
        getattr(getattr(dataset, "manifest", None), "geometry_policy", "shared")
        == "per_realization"
    )
    if variable and well_model is not None:
        from nof.data.prepare_wells import validate_well_completion_rows
    shared_mask = None if variable else dataset.get_static_mask()
    if shared_mask is not None:
        shared_mask = shared_mask.to(device)
    size = world_size()
    if (
        training
        and size > 1
        and any(
            isinstance(layer, nn.SyncBatchNorm)
            for net in (model, well_model)
            if net is not None
            for layer in net.modules()
        )
    ):
        raise ValueError(
            "Synchronized BatchNorm requires matching forwards across ranks"
        )
    local_ids = []
    with torch.set_grad_enabled(training):
        for index in epoch_cases(order, rank(), size, optimizer, grad_clip_norm):
            name = dataset.case_names[index]
            local_ids.append(name)
            case_data = dataset.for_case(name) if variable else dataset
            case_field = field_for_case(model, case_data, name)
            if spatial_loss is not None:
                spatial_loss.bind(case_data, name, device)
            queries = None
            if query_locations is not None:
                queries = _CaseQueryReadout(
                    query_locations, case_data, case_field, query_sums, export_queries
                )
                if export_queries:
                    per_case_queries[name] = queries.report
            field_history = deque(maxlen=getattr(case_field, "input_window", 1))
            horizon = getattr(case_field, "output_window", 1)
            fixed_output = getattr(case_field, "has_temporal_projection", False)
            mask = case_data.get_static_mask() if variable else shared_mask
            if variable and mask is not None:
                mask = mask.to(device)
            case_index = 0 if variable else index
            regions = cell_weights = temporal_weights = None
            if sample_weights is not None and sample_weights.columns:
                inputs, targets, physical_times, regions = case_data.load_forecast_case(
                    case_index, region_columns=sample_weights.columns
                )
            else:
                inputs, targets, physical_times = case_data.load_forecast_case(
                    case_index
                )
            if sample_weights is not None:
                cell_weights, temporal_weights = sample_weights.factors(
                    regions, physical_times, device
                )
            inputs, targets = inputs.to(device), targets.to(device)
            if len(keywords) == 1:
                targets = targets.unsqueeze(-1)
            times = case_data.project_to_active_cells(
                inputs[..., clock], batched=False
            )[0]
            if not torch.isfinite(times).all() or not (torch.diff(times) > 0).all():
                raise ValueError(
                    f"Simulation times must be finite and increasing for {name}"
                )
            state = targets[..., :1, :]
            if mask is not None:
                state = state.masked_fill(~mask[..., None, None], 0)
            weights = inputs.new_tensor(field_weights)
            steps = None
            case_feedback = None
            if well_model is not None:
                steps = _well_steps(well_cases, name, report_ids, physical_times)
                if variable:
                    validate_well_completion_rows(steps, case_data.grid.logical_indices)
                if feedback is not None:
                    case_feedback = feedback.bind(
                        case_data, name, steps[0], inputs.device
                    )
                if not training:
                    well_index = {
                        w: i
                        for i, w in enumerate(
                            sorted({w["name"] for s in steps[1:] for w in s["wells"]})
                        )
                    }
                    by_name = well_sums.new_zeros((len(well_index), 3, len(well_names)))
                expected = well_sums.new_tensor(
                    _score_counts(steps, well_model.target_keys)
                )
                seen = torch.zeros_like(expected)
                observed = expected > 0
                has_observations = bool(observed.any())
                well_cases_scored += int(has_observations)
                seed_days = float(steps[0].get("delta_time_days", 0.0))
                if not math.isfinite(seed_days) or seed_days < 0:
                    raise ValueError(
                        "The initial well reporting interval must be finite and nonnegative"
                    )
                history = {}
                if steps[0]["wells"]:
                    initial = case_data.project_to_active_cells(
                        state[..., 0, :], batched=False
                    )
                    with torch.no_grad():
                        well_model(
                            steps[0],
                            _physical_fields(case_data, initial, physical_keys),
                            delta_time_days=seed_days,
                            history=history,
                        )
            for lead in range(1, len(report_ids)):
                forcing = inputs[..., lead - 1 : lead, :]
                if case_feedback is not None:
                    forcing = case_feedback.augment(forcing, steps[lead - 1])
                offset = (lead - 1) % horizon
                if offset == 0:
                    block_loss = None
                    count = min(horizon, len(report_ids) - lead)
                    # A temporal projection emits the entire block from its first
                    # target time. Query decoders evaluate only the real dates.
                    times_to_query = 1 if fixed_output else count
                    block = predict_from_state(
                        case_field,
                        forcing.unsqueeze(0),
                        state.unsqueeze(0),
                        times[lead : lead + times_to_query],
                        history=field_history,
                        query_points=queries.points if queries is not None else None,
                    )
                    if queries is not None:
                        block, readout = block
                    outputs = horizon if fixed_output else count
                    expected_shape = (1, *state.shape[:-2], outputs, state.shape[-1])
                    if block.shape != expected_shape:
                        raise ValueError(
                            f"Expected forecast shape {expected_shape} at report "
                            f"{report_ids[lead]}, got {tuple(block.shape)}"
                        )
                elif field_history.maxlen > 1:
                    # Capture this report before the next BHP update. It can
                    # affect the next block but never a prediction already made.
                    field_history.append((forcing.unsqueeze(0), state.unsqueeze(0)))
                prediction = (
                    block if horizon == 1 else block[..., offset : offset + 1, :]
                )
                state = prediction[0].detach()
                if field_bounds is not None and lead < lead_count:
                    state = field_bounds.next_state(state)
                if mask is not None:
                    state = state.masked_fill(~mask[..., None, None], 0)
                active = case_data.project_to_active_cells(
                    prediction[0, ..., 0, :], batched=False
                )
                truth = case_data.project_to_active_cells(
                    targets[..., lead, :], batched=False
                )
                if queries is not None:
                    queries.observe(
                        case_data,
                        readout,
                        truth,
                        report_ids[lead],
                        physical_times[lead],
                        field_bounds,
                    )
                field_term = (
                    _field_loss(
                        active,
                        truth,
                        field_loss_types,
                        weights,
                        min_reference_norm,
                        cell_weights,
                        None
                        if temporal_weights is None
                        else temporal_weights[lead - 1],
                    )
                    / lead_count
                )
                objective = field_term
                field_objective += field_term.detach()
                physical = case_data.restore_target_units(active)
                reference = case_data.restore_target_units(truth).double()
                with torch.set_grad_enabled(spatial_loss is not None):
                    delta = physical.double() - reference
                if spatial_loss is not None:
                    spatial_term = spatial_loss(delta) / lead_count
                    objective = objective + spatial_term
                    spatial_objective += spatial_term.detach()
                if penalize:
                    penalty = field_bounds.penalty(physical) / lead_count
                    objective = objective + penalty
                    bounds_objective += penalty.detach()
                with torch.no_grad():
                    if field_bounds is not None:
                        reported = field_bounds.reported(active, physical)
                        if field_bounds.output:
                            delta = reported.double() - reference
                    field_leads[lead - 1, 0] += delta.abs().sum(dim=0)
                    field_leads[lead - 1, 1] += delta.square().sum(dim=0)
                    field_leads[lead - 1, 2] += delta.shape[0]
                if steps is not None:
                    step = steps[lead]
                    fields = dict(zip(physical_keys, physical.unbind(-1), strict=True))
                    coverage["forecast_reports"] += 1
                    if case_feedback is not None and not learned_feedback:
                        case_feedback.advance(step, fields)
                    frame = None
                    if not step["wells"]:
                        history.clear()
                if steps is not None and step["wells"]:
                    days = step["time_days"] - steps[lead - 1]["time_days"]
                    frame = well_model(
                        step, fields, delta_time_days=days, history=history
                    )
                    stats = measure_well_responses(frame, step)
                    if ratio_names:
                        ratio_sums += measure_well_ratios(frame, step)
                    seen += stats.count
                    coverage["well_rows"] += len(step["wells"])
                    coverage["valid_feature_rows"] += int(frame.valid.sum())
                    well_leads[lead - 1, 0] += stats.absolute_sum.detach()
                    well_leads[lead - 1, 1] += stats.squared_sum.detach()
                    well_leads[lead - 1, 2] += stats.count
                    if not training:
                        rows = [well_index[w] for w in frame.names]
                        absolute = stats.absolute_by_row
                        by_name[rows] += torch.stack(
                            (absolute, absolute.square(), stats.mask_by_row), dim=1
                        )
                    if has_observations and stats.count.any():
                        well_term = (
                            stats.loss_sum[observed] / expected[observed].to(active)
                        ).mean()
                        well_objective += well_term.detach()
                        if well_loss_weight:
                            objective = objective + well_loss_weight * well_term
                if case_feedback is not None and learned_feedback:
                    case_feedback.advance(step, frame)
                if not torch.isfinite(objective):
                    raise ValueError(
                        f"Nonfinite objective for {name} at report {report_ids[lead]}"
                    )
                if training:
                    # All real leads in this block share one field graph.
                    block_loss = (
                        objective if block_loss is None else block_loss + objective
                    )
                    if offset + 1 == count:
                        block_loss.backward()
            if case_feedback is not None:
                feedback_counts.update(case_feedback.counts)
            if steps is not None and not torch.equal(seen, expected):
                raise ValueError(
                    f"Well scoring coverage differs from prepared eligibility for {name}"
                )
            if steps is not None and not training:
                by_name = by_name.cpu()
                per_case_wells[name] = {
                    w: _report_metrics(well_names, by_name[row])
                    for w, row in well_index.items()
                }
    case_ids = [dataset.case_names[i] for i in order]
    if size > 1:
        if training:
            sync_running_statistics(model, well_model)
        # Keep the raw physical numerators and sample counts until every shard is in.
        losses = [field_objective, well_objective]
        if spatial_loss is not None:
            losses.append(spatial_objective)
        if penalize:
            losses.append(bounds_objective)
        totals = torch.cat(
            (
                torch.stack(losses),
                field_leads.new_tensor([well_cases_scored, *coverage.values()]),
            )
        )
        field_leads, well_leads, totals, ratio_sums = fused_all_reduce(
            (field_leads, well_leads, totals, ratio_sums)
        )
        field_objective, well_objective, *counts = totals.tolist()
        if spatial_loss is not None:
            spatial_objective = counts.pop(0)
        if penalize:
            bounds_objective = counts.pop(0)
        well_cases_scored = counts.pop(0)
        coverage = dict(zip(coverage, map(int, counts), strict=True))
        per_case_wells, feedback_counts = gather_case_reports(
            case_ids, local_ids, per_case_wells, feedback_counts
        )
        if query_sums is not None:
            (query_sums,) = fused_all_reduce((query_sums,))
            if export_queries:
                per_case_queries, _ = gather_case_reports(
                    case_ids, local_ids, per_case_queries, {}
                )
    field_sums = field_leads.sum(dim=0)
    well_sums = well_leads.sum(dim=0)
    coverage["eligible_responses"] = int(well_sums[2].sum())
    report = {
        "split": dataset.mode,
        "case_ids": case_ids,
        "seed_report_id": report_ids[0],
        "forecast_report_ids": report_ids[1:],
        "field": _report_metrics(field_names, field_sums),
        "wells": _report_metrics(well_names, well_sums),
        "by_case_well": per_case_wells,
        "by_report": [
            {
                "report_id": report_id,
                "field": _report_metrics(field_names, field_leads[i]),
                "wells": _report_metrics(well_names, well_leads[i]),
            }
            for i, report_id in enumerate(report_ids[1:])
        ],
        "field_loss": float(field_objective) / len(order),
        "well_loss": float(well_objective) / well_cases_scored
        if well_cases_scored
        else None,
        "well_coverage": coverage,
        "bhp_feedback": dict(feedback_counts) if feedback is not None else None,
        "optimizer_updates": (len(order) + size - 1) // size if training else 0,
    }
    if spatial_loss is not None:
        report["spatial_loss"] = float(spatial_objective) / len(order)
    if field_bounds is not None:
        report["field_bounds"] = field_bounds.settings
    if sample_weights is not None:
        report["sample_weights"] = sample_weights.settings
    if penalize:
        report["bounds_loss"] = float(bounds_objective) / len(order)
    if score_well_ratios:
        report["well_ratios"] = {}
        if ratio_names:
            ratios = _report_metrics(ratio_names, ratio_sums[:3])
            for name, eligible in zip(ratio_names, ratio_sums[3].tolist(), strict=True):
                ratios[name]["eligible_count"] = int(eligible)
                ratios[name]["invalid_prediction_count"] = (
                    int(eligible) - ratios[name]["count"]
                )
            report["well_ratios"] = ratios
    if query_sums is not None:
        report["queries"] = {
            "frame": "logical_ijk",
            "prediction_source": "direct_trunk",
            "locations": query_locations,
            "fields": list(field_names),
            "field": _report_metrics(field_names, query_sums),
        }
        if export_queries:
            report["queries"]["by_case"] = per_case_queries
    return report
