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
"""Check external IJK requests against the simulator's native active rows."""

from types import SimpleNamespace

import pytest
import torch
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.query_locations import bind_query_locations, normalize_query_locations

from .reservoir_cli_fixture import FIELD_OVERRIDES, write_simulation_cases
from .test_prepared_field import _compose


def test_normalized_query_order_and_duplicates():
    """Preserve user order and canonicalize equivalent integral addresses."""
    assert normalize_query_locations(None) is None
    original = [
        {"name": "high", "ijk": [1.0, 0, 0.5]},
        {"name": "low", "ijk": [0.0, 1, 0]},
    ]
    assert normalize_query_locations(original) == [
        {"name": "high", "ijk": [1, 0, 0.5]},
        {"name": "low", "ijk": [0, 1, 0]},
    ]
    for second in [
        {"name": "high", "ijk": [0, 1, 0]},
        {"name": "low", "ijk": [1, 0, 0.5]},
    ]:
        with pytest.raises(ValueError, match="duplicate|unique"):
            normalize_query_locations([original[0], second])


@pytest.mark.parametrize(
    "value",
    [
        [],
        "cell",
        {"name": "q", "ijk": [0, 1, 2]},
        [{"name": "", "ijk": [0, 0, 0]}],
        [{"name": "q", "xyz": [0, 0, 0]}],
        [{"name": "q", "ijk": [0, True, 0]}],
        [{"name": "q", "ijk": [0, -0.5, 0]}],
        [{"name": "q", "ijk": [0, float("nan"), 0]}],
        [{"name": "q", "ijk": [0, float("inf"), 0]}],
        [{"name": "q", "ijk": [1, 2]}],
        [{"name": "q", "ijk": ["1", 2, 0]}],
    ],
)
def test_query_schema_rejects_invalid_values(value):
    """Refuse malformed requests before reading the simulation corpus."""
    with pytest.raises(ValueError, match="quer|IJK"):
        normalize_query_locations(value)


def test_native_rows_training_frame_and_reference_precision():
    """Look up simulator rows first and distinguish nearby fractional coordinates."""
    # The simulator numbers I fastest; tensor mask flattening would choose different rows.
    grid = SimpleNamespace(
        grid_shape=(3, 3, 1),
        logical_indices=torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 2, 0]]),
    )
    entries = [
        {"name": "j", "ijk": [0, 1, 0]},
        {"name": "i", "ijk": [1, 0, 0]},
        {"name": "near_i", "ijk": [1.00000000001, 0, 0]},
        {"name": "inactive", "ijk": [1, 1, 0]},
        {"name": "outside_current_case", "ijk": [3, 0, 0]},
    ]
    coords, rows = bind_query_locations(entries, grid, logical_shape=(5, 3, 1))
    assert rows == (2, 1, None, None, None)
    torch.testing.assert_close(
        coords,
        torch.tensor(
            [
                [0.0, 0.5, 0.0],
                [0.25, 0.0, 0.0],
                [0.25, 0.0, 0.0],
                [0.25, 0.5, 0.0],
                [0.75, 0.0, 0.0],
            ]
        ),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="envelope|extent"):
        bind_query_locations(entries, grid)


def test_query_rows_use_wide_offsets_for_compact_geometry():
    """Compute global cell addresses without narrowing to the stored IJK dtype."""
    grid = SimpleNamespace(
        grid_shape=(256, 256, 2),
        logical_indices=torch.tensor([[0, 0, 0], [1, 0, 1]], dtype=torch.int16),
    )
    _, rows = bind_query_locations([{"name": "upper", "ijk": [1, 0, 1]}], grid)
    assert rows == (1,)


def test_prepare_validates_queries_without_changing_corpus(tmp_path):
    """Use one reusable corpus contract for all valid query populations."""
    raw, corpus = tmp_path / "raw", tmp_path / "prepared"
    write_simulation_cases(raw, gas=False)
    cfg = _compose(
        "prepare_oil_water",
        [
            *FIELD_OVERRIDES,
            f"case.simulation_root={raw}",
            f"case.corpus_root={corpus}",
            "case.report_steps=[0,1,2,3,4,5]",
            "case.split_sizes=[1,1,1]",
        ],
    )
    baseline = prepare_reservoir_corpus(cfg)
    cfg["artifact"]["root"] = str(tmp_path / "query_copy")
    cfg["case"]["query_locations"] = [{"name": "inside", "ijk": [0.5, 1, 0]}]
    checked = prepare_reservoir_corpus(cfg)
    assert baseline.manifest.fingerprint == checked.manifest.fingerprint
    assert (baseline.root / "manifest.json").read_bytes() == (
        checked.root / "manifest.json"
    ).read_bytes()
    cfg["artifact"]["root"] = str(tmp_path / "invalid")
    cfg["case"]["query_locations"] = [{"name": "past_end", "ijk": [2, 1, 0]}]
    with pytest.raises(ValueError, match="envelope|extent"):
        prepare_reservoir_corpus(cfg)
    assert not (tmp_path / "invalid").exists()
