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

"""Manufactured inversions isolate well controls and each physical unit conversion."""

import copy

import pytest
import torch
from wells.analytic import AnalyticBHP

from .analytic_fixture import fluid_spec


def _well(
    name, mode, target=0.0, *, injector=False, status="OPEN", cell=0, cap=None, z=1000.0
):
    """Provide one known connection without any future response or status witness."""
    key = (
        "bhp_limit" if mode == "BHP" else "inj_rate" if mode == "RATE" else mode.lower()
    )
    control = {
        "kind": "INJ" if injector else "PRD",
        "inj_phase": "WATER" if injector else None,
        "status": status,
        "mode": mode,
        "bhp_limit": cap,
        key: target,
    }
    return {
        "name": name,
        "datum_depth": 1000.0,
        "control": control,
        "completions": [{"cell": cell, "cf": 2.0, "depth": z}],
    }


def _inputs(phase):
    """Make two pressure cells and aligned static region IDs."""
    fields = {
        "pressure": torch.tensor([200.0, 220.0], requires_grad=True),
        "swat": torch.tensor([0.25, 0.25]),
    }
    static = {"PVTNUM": [1, 1], "SATNUM": [1, 1]}
    if phase == "three_phase_v1":
        fields["sgas"] = torch.tensor([0.1, 0.1])
        static["RS_INIT"] = [5.0, 5.0]
    return fields, static


def test_surface_modes_limits_and_shut_equilibrium():
    """Each binding mode selects the correct mobility, sign, bound and altitude."""
    phase = "oil_water_v1"
    solver = AnalyticBHP(fluid_spec(phase), phase_profile=phase)
    fields, static = _inputs(phase)
    wells = [
        _well("oil", "ORAT", 15),
        _well("water", "WRAT", 5),
        _well("liquid", "LRAT", 20),
        _well("fixed", "BHP", 180),
        _well("injector", "RATE", 20, injector=True),
        _well("capped", "RATE", 20, injector=True, cap=205.0),
        _well("min", "WRAT", 20, cap=195.0),
        _well("shut", "ORAT", 700, status="SHUT"),
        _well("offset", "RATE", 20, injector=True, z=1020.0),
    ]
    bhp, valid = solver({"wells": wells}, fields, static)
    torch.testing.assert_close(
        bhp,
        bhp.new_tensor(
            [
                190.0,
                190.0,
                190.0,
                180.0,
                210.0,
                205.0,
                195.0,
                200.0,
                210.0 - 1000 * 20 * 9.80665e-5,
            ]
        ),
    )
    assert valid.all()
    bhp.sum().backward()
    assert fields["pressure"].grad.tolist() == [6.0, 0.0]


@pytest.mark.parametrize("phase", ["oil_water_v1", "three_phase_v1"])
def test_case_local_gather_and_unavailable_pressures(phase):
    """Changing well identity/order, unavailable connections and region data remain explicit."""
    solver = AnalyticBHP(fluid_spec(phase), phase_profile=phase)
    fields, static = _inputs(phase)
    missing = _well("absent", "ORAT", 1.0)
    missing["completions"] = []
    moved = _well("moving", "BHP", 180.0, cell=1)
    dry = _well("dry", "ORAT", 10.0)
    dry["completions"][0]["cf"] = 0.0
    fixed = _well("shut conn", "ORAT", 100.0)
    fixed["completions"][0]["declared_open"] = False
    wells = [dry, moved, missing, fixed]
    bound = solver.bind_case(static, 2, "cpu")
    bhp, ok = solver({"wells": wells}, fields, bound)
    assert ok.tolist() == [False, True, False, True]
    torch.testing.assert_close(
        bhp, bhp.new_tensor([torch.nan, 180.0, torch.nan, 200.0]), equal_nan=True
    )
    again, valid = solver({"wells": list(reversed(wells))}, fields, bound)
    torch.testing.assert_close(bhp, again.flip(0), equal_nan=True)
    assert torch.equal(ok, valid.flip(0))
    assert solver({"wells": []}, fields, bound)[0].numel() == 0
    with pytest.raises(ValueError, match="Unregistered region"):
        solver({"wells": wells}, fields, {**static, "PVTNUM": [1, 2]})


def test_declared_region_and_historical_surface_alias():
    """Explicit legacy history-rate control has a separate contract from reservoir volumes."""
    phase = "three_phase_v1"
    spec = fluid_spec(phase)
    other = copy.deepcopy(spec["pvt_regions"]["1"])
    other["PVTW"][3] = 2.0
    spec["pvt_regions"]["2"] = other
    fields, static = _inputs(phase)
    static["PVTNUM"] = [1, 2]
    solver = AnalyticBHP(spec, phase_profile=phase)
    wells = [_well("first", "WRAT", 2.0), _well("second", "WRAT", 2.0, cell=1)]
    pressure, _ = solver({"wells": wells}, fields, static)
    torch.testing.assert_close(pressure, pressure.new_tensor([196.0, 212.0]))
    history = _well("history", "RESV", None)
    history["control"]["orat"] = 2.0
    with pytest.raises(ValueError, match="Unsupported"):
        solver({"wells": [history]}, fields, static)
    old = AnalyticBHP(spec, phase_profile=phase, control_policy="legacy_orat")
    actual, _ = old({"wells": [history]}, fields, static)
    expected, _ = solver({"wells": [_well("oil", "ORAT", 2.0)]}, fields, static)
    torch.testing.assert_close(actual, expected)
    history["control"]["resv"] = 3.0
    with pytest.raises(ValueError, match="reservoir-volume"):
        old({"wells": [history]}, fields, static)


def test_requires_measured_tables_and_causal_composition():
    """A missing fluid curve or initial solution ratio cannot activate a fallback."""
    spec = fluid_spec("three_phase_v1")
    fields, static = _inputs("three_phase_v1")
    solver = AnalyticBHP(spec, phase_profile="three_phase_v1")
    del static["RS_INIT"]
    with pytest.raises(ValueError, match="RS_INIT"):
        solver({"wells": [_well("p", "ORAT", 2.0)]}, fields, static)
    del spec["scal_regions"]["1"]["SGOF"]
    with pytest.raises(ValueError, match="SGOF"):
        AnalyticBHP(spec, phase_profile="three_phase_v1")


def test_zero_rate_injector_equilibrium_depends_on_selected_control_policy():
    """Only the historical policy selects producer-side mobility at zero injection."""
    phase = "oil_water_v1"
    spec = fluid_spec(phase)
    fields, static = _inputs(phase)
    injector = _well("idle", "RATE", 0.0, injector=True, z=1020.0)
    idle = {"wells": [injector]}
    active, _ = AnalyticBHP(spec, phase_profile=phase)(idle, fields, static)
    historical, _ = AnalyticBHP(
        spec, phase_profile=phase, control_policy="legacy_orat"
    )(idle, fields, static)
    oil_mixture = 0.75 * 800.0 + 0.25 * 1000.0
    torch.testing.assert_close(
        active, active.new_tensor([200.0 - 20 * 1000 * 9.80665e-5])
    )
    torch.testing.assert_close(
        historical, historical.new_tensor([200.0 - 20 * oil_mixture * 9.80665e-5])
    )


def test_undersaturated_oil_and_wet_gas_surface_rate():
    """Solve a gas target using an interpolated live-oil contribution plus free gas."""
    phase = "three_phase_v1"
    spec = fluid_spec(phase)
    table = spec["pvt_regions"]["1"]
    table["PVTO"] = [
        [10.0, [[100.0, 1.0, 1.0], [300.0, 3.0, 1.0]]],
        [50.0, [[200.0, 2.0, 1.0], [400.0, 4.0, 1.0]]],
    ]
    fields, static = _inputs(phase)
    fields["pressure"] = torch.tensor([250.0, 250.0])
    fields["sgas"] = torch.zeros(2)
    static["RS_INIT"] = [30.0, 30.0]
    # Rs=30 places the curve halfway between the two oil-ratio nodes.
    # Their range at this ratio is [150,350]; 250 is the midpoint. Bo=2.5,
    # kro=.75, so surface gas mobility from dissolved gas is 30*.75/2.5=9.
    solver = AnalyticBHP(spec, phase_profile=phase)
    predicted, ok = solver({"wells": [_well("gas", "GRAT", 18.0)]}, fields, static)
    torch.testing.assert_close(predicted, predicted.new_tensor([249.0]))
    assert ok.tolist() == [True]


@pytest.mark.parametrize("phase", ["oil_water_v1", "three_phase_v1"])
def test_mixed_wells_switch_from_rate_to_bhp_control(phase):
    """Reuse a case binding as the producer and injector change control modes."""
    solver = AnalyticBHP(fluid_spec(phase), phase_profile=phase)
    fields, static = _inputs(phase)
    binding = solver.bind_case(static, 2, fields["pressure"].device)
    producer = _well("producer", "WRAT", 5.0)
    injector = _well("injector", "RATE", 20.0, injector=True, cell=1)
    step = {"wells": [producer, injector]}

    # Unit volume factors and viscosities give water and injection connection
    # weights of 0.5 and 2.0. Production lowers BHP and injection raises it.
    rates, ok = solver(step, fields, binding)
    torch.testing.assert_close(rates, rates.new_tensor([190.0, 230.0]))
    assert ok.all()

    producer["control"]["bhp_limit"] = 195.0
    injector["control"]["bhp_limit"] = 225.0
    limited, ok = solver(step, fields, binding)
    torch.testing.assert_close(limited, limited.new_tensor([195.0, 225.0]))
    assert ok.all()

    producer["control"].update(mode="BHP", bhp_limit=180.0)
    injector["control"].update(mode="BHP", bhp_limit=240.0)
    pinned, ok = solver(step, fields, binding)
    assert pinned.tolist() == [180.0, 240.0]
    assert ok.all()


@pytest.mark.parametrize("phase", ["oil_water_v1", "three_phase_v1"])
def test_bhp_acceptance_uses_returned_precision(phase):
    """An unrepresentable prescribed pressure is refused for its well only."""
    solver = AnalyticBHP(fluid_spec(phase), phase_profile=phase)
    fields, static = _inputs(phase)
    step = {
        "wells": [
            _well("producer", "BHP", 180),
            _well("injector", "BHP", 70000, injector=True),
        ]
    }
    full, valid = solver(step, fields, static)
    assert valid.tolist() == [True, True]
    assert full.tolist() == [180.0, 70000.0]

    fields = {key: value.half() for key, value in fields.items()}
    result, valid = solver(step, fields, static)
    assert result.dtype == torch.float16
    assert valid.tolist() == [True, False]
    assert result[0].item() == 180.0 and result[1].isnan()
