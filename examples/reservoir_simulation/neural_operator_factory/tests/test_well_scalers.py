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

"""Check both temporal head profiles against independently known well statistics."""

import copy

import pytest
import torch
from nof.data.well_scalers import (
    build_well_features,
    fit_well_scalers,
    well_response_eligibility,
)


def _well(*, mode="ORAT", phase="", pressure=250.0):
    """Build one identified training observation with measured and prescribed values."""
    control = {
        "kind": "INJ" if phase else "PRD",
        "status": "OPEN",
        "mode": mode,
        "inj_phase": phase,
        "orat": 12.0,
        "wrat": 4.0,
        "bhp_limit": 270.0,
        "inj_rate": 300.0,
    }
    return {
        "name": "W",
        "role": "injector" if phase else "producer",
        "inj_phase": phase or None,
        "control": control,
        "observed_status": "OPEN",
        "active_control": mode,
        "completions": [
            {
                "cell": 1,
                "open": True,
                "depth": 1100.0,
                "cf": 2.0,
                "fields": {"pressure": pressure, "swat": 0.3, "sgas": 0.02},
            }
        ],
        "datum_depth": 1000.0,
        "responses": {"wbhp": 100.0, "wopr": 12.0, "wwpr": 4.0, "wgpr": 8.0},
    }


def _fit(cases, phase="three_phase_v1", splits=None):
    """Use a frozen split and digest with no dependence on held-out values."""
    return fit_well_scalers(
        cases,
        splits=splits or {"train": ["a", "b"], "val": ["v"], "test": ["t"]},
        phase_profile=phase,
        manifest_sha256="1" * 64,
    )


@pytest.mark.parametrize("gas", [False, True])
def test_phase_order_and_case_local_scaling(gas):
    """Weight observed well-reports, preserving physical units and pinned exclusions."""
    phase = "three_phase_v1" if gas else "oil_water_v1"
    early = _well()
    late = _well(mode="BHP", pressure=350.0)
    late["responses"].update(wbhp=1e8, wopr=9.0, wwpr=0.0, wgpr=None)
    # A missing well is no well; it is not a zero-valued training observation.
    cases = [
        ("a", [{"time_days": 0, "wells": [early]}, {"time_days": 2, "wells": [late]}]),
        ("b", [{"time_days": 0, "wells": []}]),
    ]
    bundle = _fit(cases, phase)
    scaling = bundle["scaling"]
    assert bundle["fit_case_ids"] == ["a", "b"]
    assert bundle["source_identity"] == {"manifest_sha256": "1" * 64}
    schema = bundle["schema"]
    assert schema["target_names"] == ["BHP", "WOPR", "WWPR"] + (["WGPR"] if gas else [])
    names = schema["feature_names"]
    assert len(names) == (41 if gas else 36)
    assert ("injection_gas" in names) == ("sgas_mean" in names) == gas
    assert scaling["center"][names.index("pressure_mean_bar")].item() == 300
    assert scaling["scale"][names.index("pressure_mean_bar")].item() == 50
    assert scaling["scale"][names.index("swat_mean")].item() == 1
    assert scaling["center"][names.index("datum_offset_mean_m")].item() == 100
    assert scaling["center"][names.index("delta_time_days")].item() == 1
    assert scaling["center"][names.index("orat")].item() == 6
    assert scaling["response_counts"].tolist() == [1, 1, 2] + ([1] if gas else [])
    assert scaling["response_scale"].tolist() == pytest.approx(
        [100.0, 9.0, 8.0**0.5] + ([8.0] if gas else [])
    )


@pytest.mark.parametrize("heldout", ["t", "v"])
def test_split_refused_before_reading_rows(heldout):
    """A validation or test case is rejected even when its rows cannot be iterated."""
    with pytest.raises(ValueError, match="Unexpected or duplicate training case"):
        _fit([("a", []), (heldout, None)])


def test_missing_duplicate_overlapping_and_empty_cases():
    """Incomplete, repeated or overlapping populations cannot create scaler provenance."""
    with pytest.raises(ValueError, match="every declared training"):
        _fit([("a", [])])
    with pytest.raises(ValueError, match="duplicate training"):
        _fit([("a", []), ("a", [])])
    with pytest.raises(ValueError, match="one-to-one"):
        _fit([], splits={"train": ["a"], "val": ["a"], "test": []})
    assert _fit([("a", [{"time_days": 0.0, "wells": []}]), ("b", [])]) is None


def test_response_masks_do_not_change_input_features():
    """A binding BHP limit, shut well and missing labels affect eligibility only."""
    well = _well()
    adjusted = copy.deepcopy(well)
    adjusted["active_control"] = "BHP"
    adjusted["responses"].update(wbhp=1e6, wwpr=float("nan"))
    eligible = well_response_eligibility(adjusted, "three_phase_v1")
    assert eligible == {"wbhp": False, "wopr": False, "wwpr": False, "wgpr": True}
    earlier = _fit([("a", [{"time_days": 0, "wells": [well]}]), ("b", [])])
    later = _fit([("a", [{"time_days": 0, "wells": [adjusted]}]), ("b", [])])
    for key in ("center", "scale"):
        torch.testing.assert_close(earlier["scaling"][key], later["scaling"][key])
    assert later["scaling"]["response_scale"].tolist() == [1.0, 1.0, 1.0, 8.0]
    for status in ("STOP", "SHUT", "AUTO"):
        adjusted["observed_status"] = status
        assert not any(well_response_eligibility(adjusted, "three_phase_v1").values())


def test_injection_and_close_do_not_invent_production():
    """Injection can contribute BHP, but never a producer rate."""
    injector = _well(mode="RATE", phase="WATER")
    assert well_response_eligibility(injector, "oil_water_v1") == {
        "wbhp": True,
        "wopr": False,
        "wwpr": False,
    }
    injector["completions"][0]["open"] = False
    assert not any(well_response_eligibility(injector, "oil_water_v1").values())


def test_oil_water_rejects_gas_controls():
    """The two-phase scaler cannot silently map gas controls to liquid injection."""
    with pytest.raises(ValueError, match="Gas control"):
        _fit(
            [("a", [{"time_days": 0, "wells": [_well(mode="RATE", phase="GAS")]}])],
            "oil_water_v1",
        )


@pytest.mark.parametrize("gas", [False, True])
def test_forecast_uses_only_supplied_field_values(gas):
    """The live feature gather stays differentiable and ignores stored outcomes."""
    phase = "three_phase_v1" if gas else "oil_water_v1"
    well = _well()
    second = copy.deepcopy(well["completions"][0])
    second["cell"] = 3
    well["completions"].append(second)
    dry = _well()
    dry.update(name="UNCOMPLETED", completions=[])
    step = {"time_days": 10, "wells": [well, dry]}
    fields = {
        k: (torch.arange(5.0) + a).requires_grad_()
        for a, k in enumerate(["pressure", "swat"] + (["sgas"] if gas else []))
    }
    names, rows, valid = build_well_features(
        step, phase, delta_time_days=1.0, completion_fields=fields
    )
    assert names == ("W", "UNCOMPLETED") and valid.tolist() == [True, False]
    width = len(fields)
    torch.testing.assert_close(rows[0, :width], torch.arange(width) + 2.0)
    assert torch.count_nonzero(rows[1]) == 0
    rows[0, :width].sum().backward()
    for field in fields.values():
        torch.testing.assert_close(field.grad, torch.tensor([0.0, 0.5, 0.0, 0.5, 0.0]))
    # An evaluation consumer must be able to remove every stored truth value.
    for w in step["wells"]:
        for key in (
            "responses",
            "observed_status",
            "active_control",
            "role",
            "inj_phase",
        ):
            del w[key]
        for c in w["completions"]:
            del c["fields"]
            del c["open"]
    _, blind, _ = build_well_features(
        step, phase, delta_time_days=1.0, completion_fields=fields
    )
    torch.testing.assert_close(blind, rows)
    _, empty, available = build_well_features(
        {"time_days": 11, "wells": []},
        phase,
        delta_time_days=1.0,
        completion_fields=fields,
    )
    assert empty.shape == (0, rows.shape[1]) and not available.numel()
    with pytest.raises(ValueError, match="exactly"):
        build_well_features(step, phase, delta_time_days=1.0, completion_fields={})


def test_mismatched_open_roles_and_injection_phases_refuse_labels():
    """A changed observed role cannot turn injection into a learned production target."""
    well = _well()
    well.update(role="injector", inj_phase="WATER")
    assert not any(well_response_eligibility(well, "three_phase_v1").values())
    well = _well(mode="RATE", phase="WATER")
    well["inj_phase"] = "GAS"
    assert not any(well_response_eligibility(well, "three_phase_v1").values())


def test_initial_report_is_fit_data_but_not_a_forecast():
    """The scaler includes the initial training reference; forecasts begin afterward."""
    initial = _well()
    initial["responses"]["wbhp"] = 30000.0
    steps = [
        {"time_days": 0.0, "wells": [initial]},
        {"time_days": 1.0, "wells": [_well()]},
    ]
    bundle = _fit([("a", steps), ("b", [])])
    assert not bundle["schema"]["scoring_policy"]["initial_report_scored"]
    assert bundle["scaling"]["response_counts"][0] == 2
    assert bundle["scaling"]["response_scale"][0].item() == pytest.approx(
        ((30000**2 + 100**2) / 2) ** 0.5
    )


def test_full_size_schedule_targets_with_half_precision_fields():
    """Large physical controls must survive until the model normalizes them."""
    well = _well()
    well["control"]["orat"] = 150_000.0
    step = {"time_days": 0.0, "wells": [well]}
    fields = {k: torch.ones(3, dtype=torch.float16) for k in ("pressure", "swat")}
    _, values, _ = build_well_features(
        step, "oil_water_v1", delta_time_days=0.0, completion_fields=fields
    )
    assert values.dtype == torch.float32
    assert torch.isfinite(values).all() and (values == 150_000.0).any()


@pytest.mark.parametrize("phase", ["oil_water_v1", "three_phase_v1"])
@pytest.mark.parametrize("source", ["WCONHIST", "WCONPROD"])
def test_shut_resv_well_can_omit_its_targets(phase, source):
    """Keep a shut producer with completions and require the right target at reopening."""
    well = _well(mode="RESV")
    control = well["control"]
    control.update(source=source, status="SHUT", orat=None, wrat=None, grat=None)
    cases = [("a", [{"time_days": 0, "wells": [well]}]), ("b", [])]
    bundle = _fit(cases, phase)
    names = bundle["schema"]["feature_names"]
    rates = ["orat", "wrat"] + (["grat"] if phase == "three_phase_v1" else [])
    for key in [*rates, "resv"]:
        assert bundle["scaling"]["center"][names.index(key + "_known")] == 0
    assert not bundle["scaling"]["response_counts"].any()

    control["status"] = "OPEN"
    with pytest.raises(ValueError, match="requires all|Missing declared"):
        _fit(cases, phase)
    control.update(orat=12.0, wrat=4.0, grat=8.0 if "grat" in rates else None)
    if source == "WCONPROD":
        with pytest.raises(ValueError, match="Missing declared target for RESV"):
            _fit(cases, phase)
        control["resv"] = 25.0
    restored = _fit(cases, phase)["scaling"]["center"]
    assert restored[names.index("resv_known")] == (source == "WCONPROD")
    for key in rates:
        assert restored[names.index(key + "_known")] == (source == "WCONHIST")
