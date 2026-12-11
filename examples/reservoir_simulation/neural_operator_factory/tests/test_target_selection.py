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
"""Verify runtime target views of a single immutable prepared ensemble."""

from dataclasses import replace

import pytest
import torch
from nof.data.prepared_artifact import (
    file_sha256,
    load_prepared_manifest,
)
from nof.data.prepared_case import load_prepared_case
from nof.data.prepared_dataset import PreparedReservoirDataset

from . import test_prepared_field as prepared_fixtures
from .test_fno3d import _prepare

corpus = prepared_fixtures.corpus


@pytest.mark.parametrize("layout", ["dense", "points"])
def test_selected_fields_reuse_training_moments_and_case_rows(corpus, layout):
    """Match saved train-only moments and simulator units for every split and order."""
    root, fields = corpus
    manifest = load_prepared_manifest(root / "manifest.json")
    before = {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}
    options = dict(
        layout=layout,
        logical_dense_projection=manifest.representation == "points"
        and layout == "dense",
        active_point_view=manifest.representation == "dense" and layout == "points",
    )
    cases = {
        record.case_id: load_prepared_case(root / record.artifact, record=record)
        for record in manifest.cases
    }
    fit = torch.cat(
        [
            cases[name].targets.reshape(-1, len(fields))
            for name in manifest.splits["train"]
        ]
    ).double()
    mean, std = fit.mean(dim=0).float(), fit.std(dim=0).float()
    # The held-out realizations have different pressures. Even when their means
    # happen to average to the training mean, pooling all cases changes the deviation.
    all_values = torch.cat([c.targets.reshape(-1, len(fields)) for c in cases.values()])
    assert not torch.isclose(all_values.std(dim=0)[0], std[0])
    selections = [[field] for field in fields] + [list(reversed(fields)), list(fields)]
    if len(fields) == 3:
        selections.append(["sgas", "pressure"])
    for split in ("train", "val", "test"):
        original = PreparedReservoirDataset(root, manifest, split=split, **options)
        forcing, joint = original[0]
        for names in selections:
            view = PreparedReservoirDataset(
                root, manifest, split=split, target_fields=names, **options
            )
            columns = [fields.index(name) for name in names]
            assert view.output_channel_names == tuple(names)
            assert tuple(c.name for c in view.target_channel_specs) == tuple(names)
            assert view.manifest.target_channel_names == fields
            assert view.normalization_source_case_names == manifest.splits["train"]
            assert view.normalization_source_timestep_ids == manifest.timestep_ids
            torch.testing.assert_close(
                view.input_mean, original.input_mean, rtol=0, atol=0
            )
            torch.testing.assert_close(
                view.input_std, original.input_std, rtol=0, atol=0
            )
            torch.testing.assert_close(view.output_mean.flatten(), mean[columns])
            torch.testing.assert_close(view.output_std.flatten(), std[columns])
            x, y = view[0]
            torch.testing.assert_close(x, forcing, rtol=0, atol=0)
            expected = joint[..., columns]
            if len(names) == 1:
                expected = expected.squeeze(-1)
            torch.testing.assert_close(y, expected, rtol=0, atol=0)
            active = view.project_to_active_cells(y, batched=False)
            raw = cases[view.case_names[0]].targets[..., columns]
            raw = raw.squeeze(-1) if len(names) == 1 else raw
            torch.testing.assert_close(view.restore_target_units(active), raw)
    assert before == {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "invalid",
    [[], "pressure", ["pressure", "pressure"], ["missing"], [1], {"swat": True}],
)
def test_invalid_target_selection(corpus, invalid):
    """Refuse ambiguous or unavailable names before exposing a view."""
    root, _ = corpus
    manifest = load_prepared_manifest(root / "manifest.json")
    with pytest.raises(ValueError, match="target_fields"):
        PreparedReservoirDataset(root, manifest, split="train", target_fields=invalid)


def test_validate_full_payload_before_slicing(corpus):
    """Even a changed unselected target specification must fail the source check."""
    root, _ = corpus
    manifest = load_prepared_manifest(root / "manifest.json")
    view = PreparedReservoirDataset(root, manifest, split="val", target_fields=["swat"])
    record = view.records[0]
    case = load_prepared_case(root / record.artifact, record=record)
    specs = list(case.target_channels)
    specs[0] = replace(specs[0], transform="log10")
    with pytest.raises(ValueError, match="target channel specifications"):
        view._format_case(replace(case, target_channels=tuple(specs)))


def test_unscaled_and_scalar_only_corpora(tmp_path):
    """Selecting the sole field retains legacy rank and passes through raw values."""
    root = _prepare(tmp_path, ("pressure",))
    manifest = load_prepared_manifest(root / "manifest.json")
    for normalized in (False, True):
        original = PreparedReservoirDataset(
            root, manifest, split="test", normalize=normalized
        )
        view = PreparedReservoirDataset(
            root,
            manifest,
            split="test",
            normalize=normalized,
            target_fields=["pressure"],
        )
        x0, y0 = original[0]
        x, y = view[0]
        torch.testing.assert_close(x, x0, rtol=0, atol=0)
        torch.testing.assert_close(y, y0, rtol=0, atol=0)
        assert y.ndim == x.ndim - 1
        if not normalized:
            assert view.output_mean is None and view.restore_target_units(y) is y
