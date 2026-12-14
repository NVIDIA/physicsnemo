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

"""Verify geometry binding and the train-only spatial populations on changing grids."""

import pytest
import torch
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepared_artifact import load_normalization_artifact
from nof.data.prepared_dataset import PreparedReservoirDataset

from .reservoir_cli_fixture import FIELD_OVERRIDES, _record, write_simulation_cases
from .test_prepared_field import _compose


def test_variable_grid_statistics_and_binding(tmp_path):
    """Fit statistics on each training extent and score the matching active rows."""
    raw, corpus = tmp_path / "sim", tmp_path / "corpus"
    grids = [
        {"shape": (5, 2, 2), "shear": 0.25},
        {"shape": (2, 2, 2), "active": [0, 1, 1, 1, 1, 1, 1, 0]},
        {"shape": (3, 2, 2), "active": [1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0]},
        {"shape": (2, 2, 2)},
    ]
    write_simulation_cases(raw, False, case_grids=grids)
    cfg = _compose(
        "prepare_oil_water",
        [
            FIELD_OVERRIDES[0],
            f"case.simulation_root={raw}",
            f"case.corpus_root={corpus}",
            "case.report_steps=[0,1,2]",
            "case.split_sizes=[2,1,1]",
            "representation.geometry_policy=per_realization",
            "normalization.input_population=grid_and_completions",
        ],
    )
    manifest = prepare_reservoir_corpus(cfg).manifest
    # Logical extents and moments are derived only from the training split.
    assert manifest.splits["train"] == ("case1", "case2")
    assert manifest.training_grid_shape == (3, 2, 2)
    assert manifest.representation == "points"
    ds = PreparedReservoirDataset(
        corpus,
        manifest,
        split="train",
        layout="dense",
        logical_dense_projection=True,
        normalize=False,
    )
    with pytest.raises(ValueError, match="for_case"):
        _ = ds.grid
    with pytest.raises(ValueError, match="outside"):
        ds.for_case("case0")
    first, second = (ds.for_case(name) for name in ds.case_names)
    assert (first.grid.num_active, second.grid.num_active) == (6, 9)
    assert first.grid.grid_shape == grids[1]["shape"]
    assert second.grid.grid_shape == grids[2]["shape"]
    assert first.training_grid_shape == second.training_grid_shape == (3, 2, 2)
    # Case binding remains stable when views are retained across a change of case.
    for i, view in enumerate((first, second)):
        x, y, _ = view.load_forecast_case(0)
        torch.testing.assert_close(y, ds[i][1])
        projected = view.project_to_active_cells(y, batched=False)
        rows = torch.nonzero(torch.tensor(grids[i + 1]["active"])).flatten()
        torch.testing.assert_close(projected[:, 0, 0], (220 + i + 1 + rows).float())
        assert torch.equal(view.get_static_mask(), view.grid.active_mask)
        assert x.shape[:3] == view.grid.grid_shape

    norm = load_normalization_artifact(corpus, manifest=manifest)
    # The regular feature includes native inactive cells as physical zeros.
    input_population, targets = [], []
    for i in (1, 2):
        active = torch.tensor(grids[i]["active"], dtype=torch.bool)
        cells = torch.arange(active.numel(), dtype=torch.float)
        perm = (cells + 1).log10().masked_fill(~active, 0)
        for lead in range(3):
            input_population.append(
                torch.stack((perm, torch.full_like(perm, lead)), dim=-1)
            )
            targets.append(220 + cells[active] + lead + i)
    expected = torch.cat(input_population)
    torch.testing.assert_close(norm.stats.input_mean.flatten(), expected.mean(0))
    torch.testing.assert_close(norm.stats.input_std.flatten(), expected.std(0))
    torch.testing.assert_close(
        norm.stats.output_mean.flatten()[0], torch.cat(targets).mean()
    )
    # Substituting another valid geometry file must fail before exposing its rows.
    a, b = (corpus / "geometry" / f"{r.geometry_fingerprint}.pt" for r in ds.records)
    a.write_bytes(b.read_bytes())
    reopened = PreparedReservoirDataset(corpus, manifest, split="train")
    with pytest.raises(ValueError, match="fingerprint|requested geometry"):
        reopened.for_case("case1")


@pytest.mark.parametrize("partial", [False, True], ids=["unreported", "incomplete"])
def test_case_geometry_with_unreported_or_incomplete_transmissibility(
    tmp_path,
    partial,
):
    """Vary pore volume on identical topology and require real measurements for hydraulic use."""
    raw, corpus = tmp_path / "sim", tmp_path / "corpus"
    faces = {"TRANY": [1] * 7, "TRANZ": [1] * 7} if partial else {}
    write_simulation_cases(raw, False, transmissibility=faces)
    for i in range(3):
        path = raw / f"case{i}.INIT"
        original = path.read_bytes()
        values = original.replace(
            _record("PORV", [1] * 7 + [0], ">f4"),
            _record("PORV", [i + 1] + [1] * 6 + [0], ">f4"),
        )
        path.write_bytes(values)
    cfg = _compose(
        "prepare_oil_water",
        [
            *FIELD_OVERRIDES,
            f"case.simulation_root={raw}",
            f"case.corpus_root={corpus}",
            "case.report_steps=[0,1,2]",
            "case.split_sizes=[1,1,1]",
            "representation.geometry_policy=per_realization",
        ],
    )
    if partial:
        with pytest.raises(ValueError, match="missing TRANX"):
            prepare_reservoir_corpus(cfg)
        assert not corpus.exists()
        return
    manifest = prepare_reservoir_corpus(cfg).manifest
    assert len(manifest.geometry_fingerprints) == 3
    for split in manifest.splits:
        ds = PreparedReservoirDataset(corpus, manifest, split=split)
        (name,) = ds.case_names
        assert ds.grid_for_case(name).edge_weights is None
        assert ds.grid_for_case(name).cell_measure[0].item() == int(name[-1]) + 1
        with pytest.raises(ValueError, match="property_policy=per_realization"):
            ds.hydraulic_key(name)

    cfg["artifact"]["root"] = str(tmp_path / "strict")
    cfg["representation"]["mapping"]["property_policy"] = "require_shared"
    with pytest.raises(ValueError, match="same support"):
        prepare_reservoir_corpus(cfg)
