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
"""Check the configured field model on a training realization."""

import json

import hydra
import torch
from nof.data.query_locations import bind_query_locations
from nof.field import build_field_operator, forecast_query_locations, open_field_dataset
from nof.forecast import field_for_case, predict_from_state
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base="1.3", config_path="config", config_name="field")
def main(cfg: DictConfig) -> None:
    """Run a field-model forward pass and report the active prediction dimensions."""
    if not cfg.case.corpus_root:
        raise ValueError("Set case.corpus_root to a prepared reservoir corpus")
    sensors = cfg.arch.get("kind") in {"deeponet_sensors", "mionet_sensors"}
    secondary = cfg.arch.get("branch2")
    if (
        secondary is not None
        and not sensors
        and cfg.arch.get("kind") != "mionet"
        and secondary.get("source") != "previous_state"
    ):
        raise ValueError(
            "Select model=mionet for named secondary inputs, or use previous_state; "
            "pass independent second inputs directly to the field operator"
        )
    if not sensors and (cfg.arch.get("trunk") or {}).get("query_layout") is not None:
        raise ValueError(
            "This prepared-data check uses shared report times; pass explicit "
            "query_coordinates directly to the field operator"
        )
    arch = OmegaConf.to_container(cfg.arch, resolve=True)
    mapping = OmegaConf.to_container(cfg.mapping, resolve=True)
    case = OmegaConf.to_container(cfg.case, resolve=True)
    dataset = open_field_dataset(
        case["corpus_root"], mapping["mode"], target_fields=case.get("target_fields")
    )
    locations = forecast_query_locations(
        case.get("query_locations"), arch, dataset, mapping
    )
    model = build_field_operator(arch, dataset, **mapping).to(cfg.device).eval()
    dataset = dataset.for_case(dataset.case_names[0])
    model = field_for_case(model, dataset, dataset.case_names[0])
    horizon = min(cfg.arch.output_window, dataset.time_steps - 1)
    if horizon < 1:
        raise ValueError("Supply an initial state and at least one later report")
    projection = getattr(model, "has_temporal_projection", False)
    time_channels = [
        i for i, c in enumerate(dataset.input_channel_specs) if c.source == "time"
    ]
    if len(time_channels) != 1:
        raise ValueError(
            "The report sequence requires one prepared simulation-time feature"
        )
    if model.consumes_previous_state:
        inputs, targets, _ = dataset.load_forecast_case(0)
    else:
        inputs, targets = dataset[0]
    # Read the query from an active cell. IJK (0,0,0) may be inactive.
    queries = 1 if projection else horizon
    times = inputs[..., 1 : queries + 1, time_channels[0]]
    times = dataset.project_to_active_cells(times, batched=False)[0]
    if dataset.num_output_channels == 1:
        targets = targets.unsqueeze(-1)
    query_report = {}
    with torch.inference_mode():
        forcing = inputs[None, ..., :1, :].to(cfg.device)
        times = times.to(cfg.device)
        if model.consumes_previous_state:
            seed = targets[None, ..., :1, :].to(cfg.device)
            if locations is None:
                prediction = predict_from_state(model, forcing, seed, times)
            else:
                points, rows = bind_query_locations(
                    locations, dataset.grid, model.query_logical_shape
                )
                prediction, sampled = predict_from_state(
                    model, forcing, seed, times, query_points=points
                )
                if (
                    tuple(sampled.shape)
                    != (1, len(locations), 1, dataset.num_output_channels)
                    or not torch.isfinite(sampled).all()
                ):
                    raise ValueError(
                        "Expected one finite query prediction per location and field"
                    )
                query_report["queries"] = {
                    "locations": locations,
                    "reference_rows": list(rows),
                    "shape": list(sampled.shape),
                }
        else:
            prediction = model(forcing, target_times=times)
        active = dataset.project_to_active_cells(prediction)
    outputs = cfg.arch.output_window if projection else horizon
    shape = (1, dataset.grid.num_active, outputs, dataset.num_output_channels)
    if tuple(active.shape) != shape:
        raise ValueError(f"Expected active-cell predictions with shape {shape}")
    active = active[..., :horizon, :]
    if not torch.isfinite(active).all():
        raise ValueError("Expected finite active-cell predictions")
    print(
        json.dumps(
            {
                "case": dataset.case_names[0],
                "mapping": cfg.mapping.mode,
                "fields": list(dataset.output_channel_names),
                "forecast_steps": list(dataset.timestep_ids[1 : horizon + 1]),
                "active_output_shape": list(active.shape),
                **query_report,
            }
        )
    )


if __name__ == "__main__":
    main()
