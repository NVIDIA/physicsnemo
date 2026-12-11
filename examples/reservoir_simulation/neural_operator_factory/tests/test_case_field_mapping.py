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

"""Verify one shared IJK frame for changing active boundaries and native extents."""

import pytest
import torch
from nof.data.prepare import prepare_reservoir_corpus
from nof.experiment import evaluate, train
from nof.field import build_field_operator, open_field_dataset
from nof.geometry.field_mapping import build_field_map

from .reservoir_cli_fixture import FIELD_OVERRIDES, write_simulation_cases
from .test_fno3d import _small_fno
from .test_hydraulic_map import _grid, _map
from .test_prepared_field import _compose


def _transfer(mode, grid, shape, latent_shape=None):
    if mode == "fixed_hydraulic":
        return _map(grid, [], latent_shape=latent_shape, logical_shape=shape)
    return build_field_map(mode, grid, latent_shape=latent_shape, logical_shape=shape)


@pytest.mark.parametrize("mode", ["fixed_geometric", "fixed_native", "fixed_hydraulic"])
def test_boundary_change_preserves_logical_location(mode):
    """The same IJK impulse occupies the same latent node despite a different active row."""
    shape = (5, 1, 1)
    for grid in (_grid(4, active=[1, 3]), _grid(5, active=[0, 1, 4])):
        mapper = _transfer(mode, grid, shape)
        impulse = (grid.logical_indices[:, 0] == 1).double().reshape(1, -1, 1, 1)
        encoded = mapper.encode(impulse)
        torch.testing.assert_close(
            encoded.flatten(), encoded.new_tensor([0, 1, 0, 0, 0])
        )
        torch.testing.assert_close(mapper.decode(encoded), impulse)
    with pytest.raises(ValueError, match="outside"):
        _transfer(mode, _grid(6, active=[5]), shape)


@pytest.mark.parametrize("mode", ["fixed_geometric", "fixed_hydraulic"])
def test_single_occupied_plane_in_larger_common_frame(mode):
    """An isolated cell can occupy the middle of a latent axis with higher resolution."""
    mapper = _transfer(mode, _grid(4, active=[2]), (5, 1, 1), (9, 1, 1))
    encoded = mapper.encode(torch.ones(1, 1, 1, 1))
    assert tuple(encoded.shape) == (1, 9, 1, 1, 1, 1)
    assert encoded.flatten().nonzero().flatten().tolist() == [4]


def test_held_out_extent_and_checkpoint_contract(tmp_path):
    """Admit an explicitly wider reservoir family and reject a changed evaluation frame."""
    source, corpus, run = (tmp_path / part for part in ("simulations", "fields", "run"))
    write_simulation_cases(source, False, case_grids=[{}, {}, {"shape": (3, 2, 2)}])
    prepare_reservoir_corpus(
        _compose(
            "prepare_oil_water",
            [
                *FIELD_OVERRIDES,
                f"case.simulation_root={source}",
                f"case.corpus_root={corpus}",
                "representation.geometry_policy=per_realization",
                "case.report_steps=[1,2,3]",
                "case.split_sizes=[1,1,1]",
                "split.held_out_cases=[case2]",
            ],
        )
    )
    cfg = _compose(
        "train",
        [
            *_small_fno(),
            "well=off",
            "mapping.mode=fixed_geometric",
            "mapping.logical_shape=[3,2,2]",
            "mapping.latent_shape=[4,2,2]",
            f"case.corpus_root={corpus}",
            f"case.run_root={run}",
        ],
    )
    test = open_field_dataset(corpus, "fixed_geometric", split="test")
    assert test.training_grid_shape == (2, 2, 2)
    default = build_field_operator(cfg["arch"], test, mode="fixed_geometric")
    with pytest.raises(ValueError, match="outside mapping.logical_shape"):
        default.for_case(test, "case2")
    dense = open_field_dataset(corpus, "dense", split="test")
    with pytest.raises(ValueError, match="native dimensions"):
        build_field_operator(cfg["arch"], dense, mode="dense").for_case(dense, "case2")

    train(cfg)
    evaluation = {"case": cfg["case"], "device": "cpu", "split": "test"}
    result = evaluate(evaluation)
    assert result["identity"]["case_geometry"] == {
        "frame": "logical_ijk_envelope_v1",
        "mode": "fixed_geometric",
        "logical_shape": [3, 2, 2],
        "latent_shape": [4, 2, 2],
    }
    assert result["case_ids"] == ["case2"]
    assert all(metric["count"] == 22 for metric in result["field"].values())
    path = run / "best.pt"
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["spec"]["mapping"]["logical_shape"] = [4, 2, 2]
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="selected checkpoint"):
        evaluate(evaluation)
