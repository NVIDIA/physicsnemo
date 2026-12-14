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


def _prepared_transmissibility_grid(tmp_path, transmissibility, **grid_options):
    write_simulation_cases(
        tmp_path / "raw", gas=False, transmissibility=transmissibility, **grid_options
    )
    result = prepare_reservoir_corpus(_config(tmp_path, "case2", ["case0"]))
    return PreparedReservoirDataset(result.root, result.manifest, split="test").grid


@pytest.mark.parametrize("nnc", [None, (1, 7)], ids=["faces", "faces-and-nnc"])
def test_missing_transmissibility_preserves_unweighted_topology(tmp_path, nnc):
    """Missing simulator keywords must not create artificial closed connections."""
    grid = _prepared_transmissibility_grid(tmp_path, {}, nnc=nnc)
    assert grid.edges.shape == (2, 10 if nnc else 9)
    assert grid.edge_weights is None
    assert grid.edge_weight_semantics == "absent"
    if nnc:
        assert grid.edges[:, -1].tolist() == [0, 6]


@pytest.mark.parametrize("zeros", [False, True], ids=["vary-by-face", "closed"])
def test_reported_transmissibility_preserves_face_and_nnc_weights(tmp_path, zeros):
    """Retain physical zeros and match each recorded weight to its original edge."""
    keywords = ("TRANX", "TRANY", "TRANZ")
    data = {
        key: [0 if zeros else 10 * axis + row for row in range(7)]
        for axis, key in enumerate(keywords)
    }
    data["TRANNNC"] = [0 if zeros else 99]
    grid = _prepared_transmissibility_grid(tmp_path, data, nnc=(1, 7))
    assert grid.edge_weight_semantics == "transmissibility"
    assert grid.edges.shape == (2, 10)
    expected = []
    for left, right in grid.edges[:, :-1].T.tolist():
        delta = (grid.logical_indices[right] - grid.logical_indices[left]).tolist()
        assert sum(delta) == 1
        expected.append(data[keywords[delta.index(1)]][left])
    assert grid.edges[:, -1].tolist() == [0, 6]
    assert grid.edge_weights.tolist() == expected + data["TRANNNC"]


def test_inactive_nnc_leaves_measured_face_transmissibilities_intact(tmp_path):
    """An NNC to an inactive cell contributes neither an edge nor a missing weight."""
    data = {key: list(range(1, 8)) for key in ("TRANX", "TRANY", "TRANZ")}
    ref_path, nnc_path = tmp_path / "faces", tmp_path / "with_nnc"
    ref_path.mkdir()
    nnc_path.mkdir()
    reference = _prepared_transmissibility_grid(ref_path, data)
    actual = _prepared_transmissibility_grid(nnc_path, data, nnc=(1, 8))
    assert actual.edges.tolist() == reference.edges.tolist()
    assert actual.edge_weights.tolist() == reference.edge_weights.tolist()


def test_transmissibility_needs_only_directions_with_active_faces(tmp_path):
    """Y has no active neighbors and Z is a singleton, so only TRANX is required."""
    grid = _prepared_transmissibility_grid(
        tmp_path,
        {"TRANX": [4, 8, 12]},
        shape=(4, 2, 1),
        active_mask=[1, 1, 1, 0, 0, 0, 0, 0],
    )
    assert grid.edges.T.tolist() == [[0, 1], [1, 2]]
    assert grid.edge_weights.tolist() == [4, 8]


@pytest.mark.parametrize(
    "change,nnc,keyword",
    [
        ({"TRANY": []}, None, "TRANY"),
        ({"TRANX": [1]}, None, "TRANX"),
        ({}, (1, 7), "TRANNNC"),
        ({"TRANNNC": [3, 5]}, (1, 7), "TRANNNC"),
    ],
    ids=["missing-face", "short-face", "missing-nnc", "long-nnc"],
)
def test_incomplete_transmissibility_refuses_partial_corpus(
    tmp_path, change, nnc, keyword
):
    """Reject partial records instead of broadcasting a weight or inventing a zero."""
    data = {key: [1] * 7 for key in ("TRANX", "TRANY", "TRANZ")}
    data.update(change)
    data = {key: values for key, values in data.items() if values}
    with pytest.raises(ValueError, match=keyword):
        _prepared_transmissibility_grid(tmp_path, data, nnc=nnc)
    assert not (tmp_path / "out").exists()
