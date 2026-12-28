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

"""Test the default Norne feature layout and normalization populations."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from nof.data import normalization

FEATURES = (
    "PERMX_log10 PERMZ_log10 PORO PORV_norm NTG ACTNUM WCID grid_x grid_y grid_z "
    "grid_t ORAT WWIR WGIR WELL_OPEN IS_PRODUCER IS_INJECTOR"
).split()


def test_norne_defaults_for_every_stage():
    """Every stage selects the measured case, including oil/water preparation."""
    directory = Path(__file__).resolve().parents[1] / "config"
    with initialize_config_dir(config_dir=str(directory), version_base="1.3"):
        for stage in (
            "prepare",
            "prepare_oil_water",
            "prepare_wells",
            "field",
            "train",
            "evaluate",
        ):
            cfg = compose(config_name=stage)
            assert cfg == compose(config_name=stage, overrides=["case=norne"])
            assert [x.name for x in cfg.case.inputs] == FEATURES
            assert list(cfg.case.report_steps) == list(range(2, 64))
            assert cfg.case.feedback_scaling == "completion_raster"
            if stage == "train":
                assert cfg.well.feedback == "analytic"
                assert cfg.well.feedback_control_policy == "legacy_orat"
                assert cfg.well.mode == "temporal"
                assert cfg.mapping.mode == "fixed_native"
            elif stage in {"prepare", "prepare_oil_water"}:
                assert cfg.normalization.input_population == "grid_and_completions"
                targets = ["PRESSURE", "SWAT"]
                if stage == "prepare":
                    targets.append("SGAS")
                assert [c.keyword for c in cfg.channels.targets] == targets


def test_grid_and_completion_statistics():
    """Compare train-only moments with explicit grid and completion populations."""
    specs = [
        SimpleNamespace(source=s, keyword=k)
        for s, k in [
            ("init", "PORO"),
            ("time", None),
            ("schedule", "WCID"),
            ("schedule", "ORAT"),
        ]
    ]
    # Two of three cells are active. Zero rate on a completed cell is physical data.
    x = torch.tensor(
        [
            [[1.0, 2.0, -1.0, 0.0], [1.0, 4.0, -1.0, 8.0]],
            [[3.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0]],
        ]
    )
    y = x[:, :, :1]
    case = SimpleNamespace(
        inputs=x,
        targets=y,
        input_channels=specs,
        schedule_support=torch.tensor([[True, True], [False, False]]),
    )
    stats = normalization.compute_spatial_norm_stats([case], num_grid_cells=3)
    dense = torch.cat(
        (x, torch.tensor([[[0.0, 2.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]]]))
    ).flatten(0, 1)
    expected = [dense[:, i] for i in range(3)] + [torch.tensor([0.0, 8.0])]
    torch.testing.assert_close(
        stats.input_mean.flatten(), torch.stack([v.mean() for v in expected])
    )
    torch.testing.assert_close(
        stats.input_std.flatten(), torch.stack([v.std() for v in expected])
    )
    torch.testing.assert_close(stats.output_mean.flatten(), y.mean().reshape(1))
    torch.testing.assert_close(stats.output_std.flatten(), y.std().reshape(1))
    with pytest.raises(ValueError, match="grid"):
        normalization.compute_spatial_norm_stats([case], num_grid_cells=1)


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_norne_defaults_train_and_evaluate_from_simulations(tmp_path, gas):
    """Exercise the ordered inputs, completion mask and checkpointed well feedback."""
    import json

    from nof.field import open_field_dataset

    from .analytic_fixture import fluid_spec
    from .reservoir_cli_fixture import write_simulation_cases
    from .test_experiment import _cli, _small
    from .test_prepare_wells import _run
    from .well_restart_fixture import keyword, write_well_restart
    from .well_summary_fixture import write_well_summary

    raw, corpus, wells = tmp_path / "raw", tmp_path / "fields", tmp_path / "wells"
    write_simulation_cases(raw, gas=gas, feedback_inputs=True)
    for deck in sorted(raw.glob("*.DATA")):
        deck.write_text(
            "RUNSPEC\nMETRIC\nSTART\n 1 JAN 2020 /\nSCHEDULE\n"
            "COMPDAT\n P 1 1 1 1 OPEN /\n I 2 1 1 1 OPEN /\n/\n"
            "WCONPROD\n P OPEN ORAT 20 /\n/\n"
            "WCONINJE\n I WATER OPEN RATE 30 /\n/\nEND\n"
        )
        with deck.with_suffix(".INIT").open("ab") as stream:
            for key, value in [("PERMZ", 2.0), ("PORO", 0.2), ("NTG", 0.8)]:
                stream.write(keyword(key, [value] * 7, ">f4"))
        steps = [
            [
                dict(
                    name="P",
                    role="producer",
                    active_control="ORAT",
                    ijk=[[0, 0, 0]],
                    responses={"wbhp": 190.0 + t, "wopr": 20, "wwpr": 3, "wgpr": 4},
                ),
                dict(
                    name="I",
                    role="injector",
                    inj_phase="WATER",
                    active_control="RATE",
                    ijk=[[1, 0, 0]],
                    responses={"wbhp": 220.0 + t},
                ),
            ]
            for t in range(6)
        ]
        write_well_restart(deck.with_suffix(""), steps, gas=gas)
        write_well_summary(deck.with_suffix(""), steps, gas=gas)

    fluid = tmp_path / "fluid.json"
    fluid.write_text(
        json.dumps(fluid_spec("three_phase_v1" if gas else "oil_water_v1"))
    )
    case = [
        f"case.simulation_root={raw}",
        f"case.corpus_root={corpus}",
        f"case.well_root={wells}",
        f"case.run_root={tmp_path / 'run'}",
        f"case.feedback_fluid={fluid}",
        "case.report_steps=[0,1,2,3,4,5]",
        "case.split_sizes=[1,1,1]",
    ]
    phase = [] if gas else ["--config-name", "prepare_oil_water"]
    _run("prepare_reservoir.py", [*phase, *case], tmp_path / "field-log")
    dataset = open_field_dataset(corpus, "fixed_native", split="train")
    assert tuple(dataset.input_channel_names) == tuple(FEATURES)
    inputs, _, times = dataset.load_forecast_case(0)
    torch.testing.assert_close(times, torch.arange(6, dtype=times.dtype))
    dense = open_field_dataset(corpus, "dense", split="train")
    grid_inputs, _, _ = dense.load_forecast_case(0)
    inactive = grid_inputs[~dense.grid.active_mask]
    assert len(inactive) == 1
    expected_rock = (-dense.input_mean / dense.input_std).flatten()[:10]
    torch.testing.assert_close(
        inactive[0, :, :10], expected_rock.expand(len(times), -1)
    )
    torch.testing.assert_close(inactive[0, :, 10], inputs[0, :, 10])
    assert inactive[..., 11:].count_nonzero() == 0
    sparse = inputs[..., 11:17]
    assert sparse[2:].count_nonzero() == 0
    # Role-zero and off-completion zero are distinct in standardized space.
    assert sparse[1, :, 0].abs().min() > 0
    _run("prepare_wells.py", case, tmp_path / "well-log")
    trained = _cli(
        "train",
        [
            *case,
            "device=cpu",
            *_small(),
            "well.head.width=4",
            "well.head.modes=2",
            "well.head.decoder_width=4",
        ],
        tmp_path / "train-log",
    )
    assert trained["best_epoch"] == 1
    score = _cli("evaluate", [*case, "device=cpu"], tmp_path / "eval-log")
    assert score["reported_bhp_source"] == "learned"
    assert score["bhp_feedback_source"] == "analytic"
    assert score["bhp_feedback"]["accepted"] > 0
    assert set(score["field"]) == (
        {"pressure", "swat", "sgas"} if gas else {"pressure", "swat"}
    )
