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

"""Check realization isolation and fixed-grid provenance during preparation."""

import hashlib
import json
import weakref
from pathlib import Path

import pytest
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepared_artifact import PreparedDatasetManifest, load_prepared_manifest
from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.data.reservoir_grid import select_grid_representation
from sim_utils import EclReader

from .reservoir_cli_fixture import _record, write_simulation_cases


def _config(tmp_path, reference, held_out):
    return {
        "source": {"root": str(tmp_path / "raw")},
        "artifact": {"root": str(tmp_path / "out"), "dataset_id": "test"},
        "timestep_ids": [0, 1],
        "channels": {
            "inputs": [{"name": "time", "source": "time", "keyword": None}],
            "targets": [
                {"name": "pressure", "source": "restart", "keyword": "PRESSURE"}
            ],
        },
        "representation": {
            "mapping": {
                "property_policy": "reference_case",
                "reference_case": reference,
            }
        },
        "split": {"sizes": [1, 1, 1], "seed": 42, "held_out_cases": held_out},
    }


@pytest.mark.parametrize(
    "held_out,reference",
    [(None, "case0"), (None, "case2"), (["case0"], "case1"), (["case0"], "case0")],
)
def test_mapping_reference_excludes_validation_and_test(tmp_path, held_out, reference):
    """Refuse mapping properties from either held-out split."""
    write_simulation_cases(tmp_path / "raw", gas=False)
    with pytest.raises(ValueError, match="training realization"):
        prepare_reservoir_corpus(
            _config(tmp_path, reference, held_out),
            reader_factory=lambda _: pytest.fail("Unexpected simulator decoding"),
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("setting", ["atol", "rtol"])
def test_reload_dense_grid_with_configured_tolerance(tmp_path, setting):
    """Reopen a sheared grid that only qualifies as dense at the specified tolerance."""
    write_simulation_cases(tmp_path / "raw", gas=False, shear=0.01)
    config = _config(tmp_path, "case2", ["case0"])
    config["representation"][setting] = 0.02
    result = prepare_reservoir_corpus(config)
    manifest = load_prepared_manifest(result.root / "manifest.json")
    assert manifest.representation == "dense"
    dataset = PreparedReservoirDataset(result.root, manifest, split="test")
    assert select_grid_representation(dataset.grid).layout == "points"
    inputs, _ = dataset[0]
    assert inputs.shape == (2, 2, 2, 2, 1)

    # Original manifests recorded the chosen layout without geometry tolerances.
    legacy = manifest.to_dict()
    legacy.pop("geometry_atol")
    legacy.pop("geometry_rtol")
    del legacy["manifest_fingerprint"]
    encoded = json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()
    legacy["manifest_fingerprint"] = hashlib.sha256(encoded).hexdigest()
    original = PreparedDatasetManifest.from_dict(legacy)
    assert original.to_dict() == legacy
    assert original.fingerprint != manifest.fingerprint
    with pytest.raises(ValueError, match="dense representation is incompatible"):
        PreparedReservoirDataset(result.root, original, split="test", normalize=False)


def test_reference_first_keeps_artifact_order_and_releases_readers(tmp_path):
    """Read the reference first while preserving artifact order and releasing each reader."""
    raw = tmp_path / "raw"
    write_simulation_cases(raw, gas=False)
    # Give the training case distinct pore-volume values on the same active grid.
    init_file = raw / "case2.INIT"
    previous = _record("PORV", [1] * 7 + [0], ">f4")
    replacement = _record("PORV", [2] * 7 + [0], ">f4")
    payload = init_file.read_bytes()
    assert payload.count(previous) == 1
    init_file.write_bytes(payload.replace(previous, replacement))
    live = weakref.WeakSet()
    opened = []

    def open_case(path):
        assert not live, "A previous realization's reader is still retained"
        reader = EclReader(path)
        live.add(reader)
        opened.append(Path(path).stem)
        return reader

    result = prepare_reservoir_corpus(
        _config(tmp_path, "case2", ["case0"]), reader_factory=open_case
    )
    assert opened == ["case2", "case0", "case1"]
    assert result.manifest.splits == {
        "train": ("case2",),
        "val": ("case1",),
        "test": ("case0",),
    }
    assert [(case.case_id, case.artifact) for case in result.manifest.cases] == [
        (f"case{i}", f"cases/{i:06d}.pt") for i in range(3)
    ]
    report = json.loads(result.report_path.read_text())
    assert report["splits"] == {"train": ["case2"], "val": ["case1"], "test": ["case0"]}
    assert [row["case_id"] for row in report["cases"]] == ["case0", "case1", "case2"]
    fixed = report["mapping"]["geometry_fingerprint"]
    assert report["mapping"]["reference_case"] == "case2"
    assert all(row["mapping_geometry_fingerprint"] == fixed for row in report["cases"])
    assert report["cases"][2]["realization_property_fingerprint"] == fixed
    assert report["cases"][0]["realization_property_fingerprint"] != fixed
