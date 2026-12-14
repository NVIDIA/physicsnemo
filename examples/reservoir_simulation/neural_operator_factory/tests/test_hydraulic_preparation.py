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

"""Hydraulic source and artifact verification on manufactured simulator output."""

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepared_artifact import load_prepared_manifest
from nof.data.prepared_case import reservoir_grid_from_ecl_reader
from nof.data.prepared_dataset import PreparedReservoirDataset
from omegaconf import OmegaConf
from sim_utils import EclReader

from .reservoir_cli_fixture import FIELD_OVERRIDES, _record, write_simulation_cases


def _prepare(raw, output, policy="per_realization"):
    config_dir = Path(__file__).resolve().parents[1] / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        cfg = compose(
            config_name="prepare",
            overrides=[
                *FIELD_OVERRIDES,
                f"case.simulation_root={raw}",
                f"case.corpus_root={output}",
                "case.report_steps=[0,1,2]",
                "case.split_sizes=[1,1,1]",
                f"representation.mapping.property_policy={policy}",
            ],
        )
    return prepare_reservoir_corpus(OmegaConf.to_container(cfg, resolve=True))


def _replace_record(path, before, after):
    data = path.read_bytes()
    assert data.count(before) == 1
    path.write_bytes(data.replace(before, after))


def _add_nnc(raw, case, value):
    path = raw / f"case{case}.EGRID"
    path.write_bytes(
        path.read_bytes() + _record("NNC1", [1], ">i4") + _record("NNC2", [7], ">i4")
    )
    path = raw / f"case{case}.INIT"
    path.write_bytes(path.read_bytes() + _record("TRANNNC", [value], ">f4"))


def test_shared_faces_and_nnc_retain_measured_case_properties(tmp_path):
    """Persist, deduplicate, and verify case-local face and non-neighbor conductances."""
    raw, corpus = tmp_path / "sources", tmp_path / "corpus"
    open_x = np.arange(1, 8)
    write_simulation_cases(
        raw,
        True,
        transmissibility=[
            {"TRANX": open_x},
            {"TRANX": np.zeros(7)},
            {"TRANX": open_x},
        ],
    )
    for case in range(3):
        _add_nnc(raw, case, 0 if case == 1 else 40)
    _replace_record(
        raw / "case1.INIT",
        _record("PORV", [1] * 7 + [0], ">f4"),
        _record("PORV", [2] * 7 + [0], ">f4"),
    )
    _prepare(raw, corpus)
    manifest = load_prepared_manifest(corpus / "manifest.json")
    keys = {}
    datasets = {}
    for split in manifest.splits:
        ds = PreparedReservoirDataset(corpus, manifest, split=split)
        (case,) = ds.case_names
        datasets[case] = ds
        keys[case] = ds.hydraulic_key(case)
        pv, tr = ds.hydraulic_properties(case)
        assert pv.dtype == tr.dtype == torch.float64
        torch.testing.assert_close(pv, torch.full_like(pv, 2 if case == "case1" else 1))
        edges = ds.grid.edges.T.tolist()
        assert edges[:3] == [[0, 1], [2, 3], [4, 5]]
        assert edges[-1] == [0, 6]
        assert tr[:3].tolist() == ([0, 0, 0] if case == "case1" else [1, 3, 5])
        assert tr[-1].item() == (0 if case == "case1" else 40)
    assert keys["case0"] == keys["case2"] != keys["case1"]
    assert len(list((corpus / "geometry").glob("*.pt"))) == 1
    (sidecar,) = (corpus / "hydraulics").glob("*.pt")
    with pytest.raises(ValueError, match="outside"):
        datasets["case0"].hydraulic_key("case1")
    payload = torch.load(sidecar, weights_only=True)
    payload["pore_volume"] *= 2
    torch.save(payload, sidecar)
    affected = next(case for case in keys if keys[case] == sidecar.stem)
    with pytest.raises(ValueError, match="fingerprint"):
        datasets[affected].hydraulic_properties(affected)


def test_hydraulic_rejects_unverified_geometric_artifact(tmp_path):
    """Require a hydraulic receipt before exposing properties from a geometric corpus."""
    raw, corpus = tmp_path / "raw", tmp_path / "corpus"
    write_simulation_cases(raw, True)
    _prepare(raw, corpus, "require_shared")
    ds = PreparedReservoirDataset(
        corpus, load_prepared_manifest(corpus / "manifest.json"), split="train"
    )
    with pytest.raises(ValueError, match="property_policy=per_realization"):
        ds.hydraulic_properties(ds.case_names[0])


def test_hydraulic_refuses_changed_nnc_support(tmp_path):
    """Reject a realization that changes geometric support even when its added link is closed."""
    raw, corpus = tmp_path / "raw", tmp_path / "corpus"
    write_simulation_cases(raw, True)
    _add_nnc(raw, 1, 0)
    with pytest.raises(ValueError, match="shared grid support"):
        _prepare(raw, corpus)
    assert not corpus.exists()


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing", "missing INIT:TRANX"),
        ("negative", "Invalid linear"),
        ("repeated", "repeated hydraulic keyword"),
        ("nnc_left", "paired"),
        ("nnc_tran", "one measured"),
        ("nnc_unknown", "outside active"),
        ("actnum", "ACTNUM"),
        ("units", "METRIC"),
        ("local", "LGR"),
        ("nnc_header", "NNCHEAD"),
        ("grid_shape", "GRIDHEAD"),
        ("count", "PORV count"),
        ("dual", "single-porosity"),
    ],
)
def test_incomplete_or_ambiguous_hydraulic_source_is_refused(tmp_path, defect, message):
    """Refuse incomplete, inconsistent or ambiguous measurements before constructing a map."""
    raw = tmp_path / "raw"
    write_simulation_cases(raw, False)
    init, egrid = raw / "case0.INIT", raw / "case0.EGRID"
    direction = _record("TRANX", np.ones(7), ">f4")
    if defect in {"missing", "negative", "repeated"}:
        replacement = {
            "missing": b"",
            "negative": _record("TRANX", [-1] * 7, ">f4"),
            "repeated": direction * 2,
        }
        _replace_record(init, direction, replacement[defect])
    elif defect == "nnc_header":
        egrid.write_bytes(egrid.read_bytes() + _record("NNCHEAD", [1, 0], ">i4"))
    elif defect == "grid_shape":
        egrid.write_bytes(egrid.read_bytes() + _record("GRIDHEAD", [1, 2, 4, 1], ">i4"))
    elif defect.startswith("nnc"):
        egrid.write_bytes(egrid.read_bytes() + _record("NNC1", [1], ">i4"))
        if defect != "nnc_left":
            egrid.write_bytes(egrid.read_bytes() + _record("NNC2", [8], ">i4"))
        if defect == "nnc_unknown":
            init.write_bytes(init.read_bytes() + _record("TRANNNC", [1], ">f4"))
    elif defect == "actnum":
        egrid.write_bytes(egrid.read_bytes() + _record("ACTNUM", [1] * 8, ">i4"))
    elif defect == "local":
        egrid.write_bytes(egrid.read_bytes() + _record("LGR", [1], ">i4"))
    elif defect == "dual":
        head = np.zeros(100)
        head[5] = 1
        _replace_record(
            egrid,
            _record("FILEHEAD", [0] * 100, ">i4"),
            _record("FILEHEAD", head, ">i4"),
        )
    else:
        head = np.zeros(100)
        head[2], head[8:12] = 1, (2, 2, 2, 7)
        old = _record("INTEHEAD", head, ">i4")
        if defect == "count":
            head[11] = 0
        else:
            head[2] = 2
        _replace_record(init, old, _record("INTEHEAD", head, ">i4"))
    with pytest.raises(ValueError, match=message):
        reservoir_grid_from_ecl_reader(
            EclReader(str(raw / "case0.DATA")), require_hydraulic=True
        )


def test_parallel_nnc_order_and_orientation_preserve_each_weight(tmp_path):
    """Canonicalize reordered undirected links without combining parallel conductances."""
    raw = tmp_path / "raw"
    write_simulation_cases(raw, True)
    grids = []
    # Two distinct links for cells 1/7; the third links 2/6. No pair aggregation.
    for case, (a, b, tr) in enumerate(
        (
            ([1, 2, 1], [7, 6, 7], [0, 11, 5]),
            ([7, 7, 6], [1, 1, 2], [5, 0, 11]),
        )
    ):
        egrid, init = raw / f"case{case}.EGRID", raw / f"case{case}.INIT"
        egrid.write_bytes(
            egrid.read_bytes()
            + _record("NNCHEAD", [3, 0], ">i4")
            + _record("NNC1", a, ">i4")
            + _record("NNC2", b, ">i4")
        )
        init.write_bytes(init.read_bytes() + _record("TRANNNC", tr, ">f4"))
        grids.append(
            reservoir_grid_from_ecl_reader(
                EclReader(str(raw / f"case{case}.DATA")), require_hydraulic=True
            )
        )
    assert grids[0].fingerprint == grids[1].fingerprint
    assert grids[0].edges.T.tolist()[-3:] == [[0, 6], [0, 6], [1, 5]]
    assert grids[0].edge_weights[-3:].tolist() == [0, 5, 11]


def test_one_active_cell_without_faces_needs_no_transmissibility(tmp_path):
    """Accept a physical single-cell grid with no faces and no transmissibility records."""
    raw = tmp_path / "raw"
    write_simulation_cases(raw, False)
    head = np.zeros(100)
    head[2], head[8:12] = 1, (1, 1, 1, 1)
    (raw / "case0.INIT").write_bytes(
        _record("INTEHEAD", head, ">i4") + _record("PORV", [2], ">f4")
    )
    pillars = [(i, j, 0, i, j, 1) for j in range(2) for i in range(2)]
    (raw / "case0.EGRID").write_bytes(
        _record("FILEHEAD", [0] * 100, ">i4")
        + _record("COORD", pillars, ">f4")
        + _record("ZCORN", [0] * 4 + [1] * 4, ">f4")
    )
    grid = reservoir_grid_from_ecl_reader(
        EclReader(str(raw / "case0.DATA")), require_hydraulic=True
    )
    assert grid.edges is None
    assert grid.cell_measure.tolist() == [2]
