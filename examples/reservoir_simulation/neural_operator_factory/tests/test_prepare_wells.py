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

"""Exercise case-local wells and leakage protection through the public stages."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepare_wells import (
    load_well_case,
    load_well_scalers,
    prepare_well_corpus,
)
from nof.data.prepared_artifact import load_prepared_manifest
from nof.data.well_schedule import controls_for_report, read_well_schedule
from omegaconf import OmegaConf

from .reservoir_cli_fixture import FIELD_OVERRIDES, write_simulation_cases
from .well_restart_fixture import write_well_restart
from .well_summary_fixture import write_well_summary

_PREP = Path(__file__).resolve().parents[1] / "preprocessing"


def _run(script, args, work):
    """Run the same Hydra command as the user guide on temporary input files."""
    result = subprocess.run(  # noqa: S603 - fixed recipe script and manufactured paths
        [sys.executable, str(_PREP / script), *args, f"hydra.run.dir={work}"],
        check=False,
        cwd=work.parent,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _sources(
    raw,
    gas,
    extreme=0,
    empty=False,
    *,
    populated_test=False,
    empty_cases=(),
    feedback_inputs=False,
    count=3,
    transmissibility=None,
    case_grids=None,
    completion_ijk=None,
):
    """Emit one mixed population, one injector-only population and an empty case."""
    write_simulation_cases(
        raw,
        gas,
        feedback_inputs=feedback_inputs,
        transmissibility=transmissibility,
        case_grids=case_grids,
        count=count,
    )
    for n in range(count if case_grids is None else len(case_grids)):
        case = raw / f"case{n}"
        mixed = n == 1 or (n == 2 and populated_test)
        no_wells = empty or n in empty_cases or (n == 2 and not populated_test)
        case.with_suffix(".DATA").write_text(
            f"RUNSPEC\nMETRIC\nSTART\n 1 JAN 2020 /\nSCHEDULE\nINCLUDE\n 'case{n}.inc' /\nEND\n"
        )
        producer = "WCONPROD\n 'P' OPEN ORAT 20 /\n/\n"
        injector = "WCONINJE\n 'I' WATER OPEN RATE 30 /\n/\n"
        change = (
            "DATES\n 3 JAN 2020 /\n/\nWCONPROD\n 'P' OPEN BHP 5* 150 /\n/\n"
            "TSTEP\n 1 /\nWELOPEN\n 'P' SHUT 5* /\n 'P' OPEN 0 0 0 /\n/\n"
            "TSTEP\n 1 /\nWCONPROD\n 'I' OPEN WRAT 1* 6 /\n/\n"
        )
        schedule = "" if no_wells else injector + (producer + change if mixed else "")
        case.with_suffix(".inc").write_text(schedule)
        steps = []
        for t in range(6):
            injection = dict(
                name="I",
                role="injector",
                inj_phase="WATER",
                active_control="RATE",
                ijk=[[0, n % 2, 0]],
                responses={"wbhp": 210 + t},
            )
            if mixed and t == 5:
                injection = dict(
                    name="I", role="producer", active_control="WRAT", ijk=[[0, 1, 0]]
                )
            production = dict(
                name="P",
                role="producer",
                active_control="BHP" if t in (2, 3) else "ORAT",
                observed_status="SHUT" if t > 3 else "OPEN",
                ijk=[[1 if t > 1 else 0, 0, 0]],
                responses={
                    "wbhp": 190 + t,
                    "wwpr": 50 + t,
                    "wopr": 20,
                    "wgpr": 100 + t,
                },
            )
            rows = [] if no_wells else [injection]
            if mixed and not no_wells:
                if t != 1:
                    rows.append(production)
                if t % 2:
                    rows.reverse()
            if completion_ijk is not None:
                for well in rows:
                    well["ijk"] = [completion_ijk(n, t, well["name"])]
            steps.append(rows)
        write_well_restart(case, steps, gas=gas)
        if n == 0 and not no_wells:
            for t, wells in enumerate(steps):
                wells[0]["responses"]["wbhp"] = 310 + t + extreme
        if any(steps):
            write_well_summary(case, steps, gas=gas)


def _fields(raw, fields, gas, steps, *, cli=False):
    """Use the phase preset in-process for repeat comparisons and via CLI for smoke tests."""
    name = "prepare" if gas else "prepare_oil_water"
    args = [
        *FIELD_OVERRIDES,
        f"case.simulation_root={raw}",
        f"case.corpus_root={fields}",
        f"case.report_steps={steps}",
        "case.split_sizes=[1,1,1]",
    ]
    if cli:
        _run(
            "prepare_reservoir.py",
            ["--config-name", name, *args],
            fields.parent / "field-log",
        )
    else:
        with initialize_config_dir(
            config_dir=str(_PREP.parent / "config"), version_base="1.3"
        ):
            cfg = compose(config_name=name, overrides=args)
        prepare_reservoir_corpus(OmegaConf.to_container(cfg, resolve=True))


def _prepare(root, gas, extreme=0, *, cli=False):
    """Build field artifacts and prepare the wells using the same case settings."""
    root.mkdir()
    raw, fields, wells = root / "raw", root / "fields", root / "wells"
    _sources(raw, gas, extreme)
    _fields(raw, fields, gas, "[0,1,2,3,4,5]", cli=cli)
    if cli:
        _run(
            "prepare_wells.py",
            [
                f"case.simulation_root={raw}",
                f"case.corpus_root={fields}",
                f"case.well_root={wells}",
                "case.feedback_scaling=observed_role",
            ],
            root / "well-log",
        )
    else:
        prepare_well_corpus(raw, fields, wells)
    return raw, fields, wells


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_well_preparation_from_binary_output(tmp_path, gas):
    """Check time, active row, free-response masks and both real CLI entry points."""
    raw, fields, wells = _prepare(tmp_path / "example", gas, cli=True)
    fm = load_prepared_manifest(fields / "manifest.json")
    metadata = json.loads((wells / "manifest.json").read_text())
    assert metadata["response_source"] == "summary"
    assert metadata["splits"]["train"] == ["case1"]
    assert [metadata["cases"][f"case{n}"]["well_count"] for n in range(3)] == [1, 2, 0]
    assert all(
        not step["wells"] for step in load_well_case(wells, fm, "case2")["steps"]
    )
    mixed = load_well_case(wells, fm, "case1")
    assert mixed["schedule_context"] == [
        {
            "time_days": 3,
            "keyword": "WELOPEN",
            "records": [["P", "OPEN", "0", "0", "0"]],
        }
    ]
    steps = mixed["steps"]
    named = [{well["name"]: well for well in s["wells"]} for s in steps]
    assert named[4]["I"]["control"]["kind"] == "INJ"
    assert named[5]["I"]["control"]["kind"] == "PRD"
    assert named[5]["I"]["response_eligible"]["wwpr"] is False
    assert "P" not in named[1]
    assert [named[t]["P"]["control"]["mode"] for t in (0, 2, 3)] == [
        "ORAT",
        "ORAT",
        "BHP",
    ]
    assert named[4]["P"]["control"]["status"] == "SHUT"
    assert named[4]["P"]["completions"][0]["open"]
    assert not any(named[4]["P"]["response_eligible"].values())
    assert not named[2]["P"]["response_eligible"]["wbhp"]
    assert not named[2]["P"]["response_eligible"]["wopr"]
    assert named[2]["P"]["response_eligible"]["wwpr"]
    old, moved = (named[t]["P"]["completions"][0] for t in (0, 2))
    assert old["cell"] != moved["cell"]
    assert moved["fields"]["pressure"] == pytest.approx(223 + moved["cell"])
    assert ("sgas" in moved["fields"]) == gas
    assert ("wgpr" in named[2]["P"]["response_eligible"]) == gas
    scaler = load_well_scalers(wells, fields / "manifest.json")
    assert scaler["fit_case_ids"] == ["case1"]
    # The two source choices produce distinguishable references for the same well and time.
    companion = tmp_path / "restart-wells"
    prepare_well_corpus(raw, fields, companion, response_source="restart")
    for directory, bhp in ((companion, 210), (wells, 310)):
        step = load_well_case(directory, fm, "case0")["steps"][0]
        assert step["wells"][0]["responses"]["wbhp"] == bhp
    with pytest.raises(FileExistsError):
        prepare_well_corpus(raw, fields, wells)
    with (wells / "temporal_scaling.pt").open("ab") as out:
        out.write(b"changed")
    with pytest.raises(ValueError, match="digest"):
        load_well_scalers(wells, fields / "manifest.json")
    # Reject a switched role only if the corresponding simulator report disagrees.
    (raw / "case1.inc").write_text(
        "WCONPROD\n 'I' OPEN ORAT 11 /\n 'P' OPEN ORAT 20 /\n/\n"
    )
    with pytest.raises(ValueError, match="role or injection phase"):
        prepare_well_corpus(raw, fields, tmp_path / "wrong-role")
    # A stale field/well pairing fails before a new corpus is published.
    with (raw / "case0.DATA").open("a") as out:
        out.write("-- modified source\n")
    with pytest.raises(ValueError, match="source differs"):
        prepare_well_corpus(raw, fields, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_held_out_response_changes_have_no_effect_on_scaling(tmp_path, gas):
    """Change held-out summary BHP and compare all fitted scaler tensors."""
    data = [
        _prepare(tmp_path / label, gas, extreme)
        for label, extreme in (("normal", 0), ("changed", 1e5))
    ]
    fitted = []
    observed = []
    for _, fields, wells in data:
        case = load_well_case(
            wells, load_prepared_manifest(fields / "manifest.json"), "case0"
        )
        observed.append(case["steps"][0]["wells"][0]["responses"]["wbhp"])
        fitted.append(
            torch.load(wells / "temporal_scaling.pt", weights_only=True)["scaling"]
        )
    assert observed[1] - observed[0] == pytest.approx(1e5)
    assert set(fitted[0]) == set(fitted[1])
    for key in fitted[0]:
        assert torch.equal(fitted[0][key], fitted[1][key])


def test_declared_history_and_unsupported_schedule(tmp_path):
    """Keep history RESV targets causal and reject unsupported scheduled changes."""
    deck = tmp_path / "example.DATA"
    prefix = "RUNSPEC\nMETRIC\nSCHEDULE\n"
    deck.write_text(prefix + "WCONHIST\n 'A' OPEN RESV 100 20 2 3* 155 /\n/\nEND\n")
    days, states, _, _ = read_well_schedule(deck, tmp_path, gas=True)
    ctl = controls_for_report(days, states, 1)["A"]
    assert [ctl[k] for k in ("orat", "wrat", "grat", "bhp_limit")] == [100, 20, 2, None]
    for event in ("WCONPROD\n 'A' OPEN GRUP /", "WCONINJP\n 'A' /"):
        deck.write_text(prefix + event + "\n/\nEND\n")
        with pytest.raises(ValueError, match="Unsupported"):
            read_well_schedule(deck, tmp_path, gas=True)


def test_nested_schedule_include_and_history_bhp(tmp_path):
    """Match deck-relative includes, ENDINC and round-off at a schedule edge."""
    deck = tmp_path / "example.DATA"
    sub = tmp_path / "schedules"
    sub.mkdir()
    deck.write_text(
        "RUNSPEC\nMETRIC\nSCHEDULE\nINCLUDE\n 'schedules/first.inc' /\nEND\n"
    )
    (sub / "first.inc").write_text(
        "INCLUDE\n 'controls.inc' /\nENDINC\nWCONPROD\n 'A' OPEN ORAT 999 /\n/\n"
    )
    (sub / "controls.inc").write_text("WCONPROD\n 'A' OPEN ORAT 333 /\n/\n")
    (tmp_path / "controls.inc").write_text(
        "WCONHIST\n 'A' OPEN BHP 6* 155 /\n/\nTSTEP\n 0.3 /\n"
        "WCONPROD\n 'A' OPEN ORAT 55 /\n/\n"
    )
    days, states, _, _ = read_well_schedule(deck, tmp_path, gas=True)
    assert controls_for_report(days, states, 0.1 + 0.2)["A"]["bhp_limit"] == 155
    assert controls_for_report(days, states, 0.30001)["A"]["orat"] == 55


def test_schedule_switches_role_and_injector_requires_a_phase(tmp_path):
    """Follow a named well changing roles and refuse an undeclared injection phase."""
    deck = tmp_path / "example.DATA"
    prefix = "RUNSPEC\nMETRIC\nSCHEDULE\nWCONPROD\n 'A' OPEN ORAT 5 /\n/\nTSTEP\n 1 /\n"
    deck.write_text(prefix + "WCONINJE\n 'A' WATER OPEN RATE 7 /\n/\n")
    days, states, _, _ = read_well_schedule(deck, tmp_path, gas=False)
    assert controls_for_report(days, states, 1)["A"]["kind"] == "PRD"
    assert controls_for_report(days, states, 2)["A"]["kind"] == "INJ"
    deck.write_text(prefix + "WCONINJE\n 'A' 1* OPEN RATE 7 /\n/\n")
    with pytest.raises(ValueError, match="injection phase"):
        read_well_schedule(deck, tmp_path, gas=False)


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_empty_training_wells_do_not_borrow_held_out_statistics(tmp_path, gas):
    """Allow a corpus with no training wells without fitting a held-out scaler."""
    raw, fields, wells = tmp_path / "raw", tmp_path / "field", tmp_path / "wells"
    _sources(raw, gas, empty=True)
    # Prepare a held-out case with wells, leaving the training realization empty.
    other = tmp_path / "other"
    _sources(other, gas)
    for suffix in (".inc", ".UNRST", ".SMSPEC", ".UNSMRY"):
        path = other / ("case0" + suffix)
        (raw / path.name).write_bytes(path.read_bytes())
    _fields(raw, fields, gas, "[1,3,5]")
    prepare_well_corpus(raw, fields, wells)
    assert load_well_scalers(wells, fields / "manifest.json") is None
    assert not (wells / "temporal_scaling.pt").exists()
    fm = load_prepared_manifest(fields / "manifest.json")
    assert len(load_well_case(wells, fm, "case0")["steps"][0]["wells"]) == 1


def test_contextual_schedule_events_do_not_become_well_targets(tmp_path):
    """Retain group/physics settings separately even when a group limit binds."""
    deck = tmp_path / "example.DATA"
    deck.write_text(
        "METRIC\nSTART\n 1 JLY 2020 /\nSCHEDULE\nWCONINJE\n 'I' WATER OPEN RATE 30 /\n/\n"
        "DATES\n 2 JUL 2020 /\n/\nGCONINJE\n 'G' WATER RATE 12 /\n/\n"
        "WTEST\n 'I' 5 'PE' /\n/\nVAPPARS\n 0.5 0 /\nEND\n"
    )
    days, states, _, events = read_well_schedule(deck, tmp_path, gas=True)
    assert days == [0, 1]
    assert [event["keyword"] for event in events] == ["GCONINJE", "WTEST", "VAPPARS"]
    assert events[0]["records"] == [["G", "WATER", "RATE", "12"]]
    assert controls_for_report(days, states, 2)["I"]["inj_rate"] == 30


def test_reopening_requires_a_known_target(tmp_path):
    """A shut well may omit its target until it is opened."""
    deck = tmp_path / "example.DATA"
    shut = "METRIC\nSCHEDULE\nWCONPROD\n 'A' SHUT ORAT /\n/\nTSTEP\n 1 /\n"
    deck.write_text(shut)
    _, states, _, _ = read_well_schedule(deck, tmp_path, gas=False)
    assert states[0]["A"]["orat"] is None
    deck.write_text(shut + "WELOPEN\n 'A' OPEN /\n/\n")
    with pytest.raises(ValueError, match="Missing declared"):
        read_well_schedule(deck, tmp_path, gas=False)
