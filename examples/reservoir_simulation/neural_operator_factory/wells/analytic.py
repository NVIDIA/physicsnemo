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

"""Analytic bottom-hole pressure for an explicitly declared well schedule."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from .analytic_fluids import FluidRegion, RockRegion, load_fluid_spec

__all__ = ["AnalyticBHP", "load_fluid_spec"]


_PHASE = {"OIL": 0, "WATER": 1, "GAS": 2}
_SURFACE = {"ORAT": 0, "WRAT": 1, "GRAT": 2, "LRAT": 3}


def _region_modules(regions, constructor, gas):
    """Use positive, canonical, one-based simulator region identifiers."""
    if not isinstance(regions, Mapping) or not regions:
        raise ValueError("Provide at least one explicitly numbered region")
    if any(
        not isinstance(k, str)
        or not k.isascii()
        or not k.isdigit()
        or k.startswith("0")
        for k in regions
    ):
        raise ValueError("Region keys must be positive decimal integers")
    return nn.ModuleDict({key: constructor(rows, gas) for key, rows in regions.items()})


def _control(c, gas, policy):
    """Resolve the schedule into a signed target, phase, pressure pin and limits."""
    kind, status, mode = c["kind"], c["status"], c["mode"]
    if kind not in {"PRD", "INJ"} or status not in {"OPEN", "SHUT", "STOP"}:
        raise ValueError("Unsupported declared role or status for analytic feedback")
    inj = kind == "INJ"
    injectant = c.get("inj_phase")
    phase = _PHASE.get(injectant, 0)
    if not gas and (mode == "GRAT" or injectant == "GAS"):
        raise ValueError("Gas control contradicts the oil/water fluid profile")
    flowing = status == "OPEN" and mode not in {"NONE", "SHUT"}
    if inj and injectant not in _PHASE and flowing:
        raise ValueError("An open injector requires a declared injection phase")
    if mode == "RESV" and policy == "legacy_orat":
        if c.get("resv") is not None:
            raise ValueError(
                "An explicit reservoir-volume target cannot be inverted as a surface oil rate"
            )
        mode = "ORAT"
    if mode not in {*_SURFACE, "RATE", "BHP", "SHUT", "NONE"}:
        raise ValueError(f"Unsupported analytic well control: {mode}")
    if flowing and (
        (inj and mode not in {"RATE", "BHP"}) or (not inj and mode == "RATE")
    ):
        raise ValueError("Analytic well control contradicts declared role")
    limit = c.get("bhp_limit")
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("A declared BHP limit must be finite and positive")
    key = (
        "bhp_limit" if mode == "BHP" else "inj_rate" if mode == "RATE" else mode.lower()
    )
    target = c.get(key) if flowing else 0.0
    if target is None or not math.isfinite(target) or target < 0:
        raise ValueError(f"Missing or invalid analytic target for {mode}")
    if flowing and policy == "legacy_orat":
        if mode != ("RATE" if inj else "ORAT"):
            raise ValueError(
                "legacy_orat requires producer oil targets and injector surface rates"
            )
        if inj and limit is not None and limit != 600:
            raise ValueError("legacy_orat uses a 600 bar injector cap")
        limit = 600.0 if inj else None
    if policy == "legacy_orat" and inj:
        # A zero-rate injector uses the producer-side equilibrium mixture in
        # this historical policy, including while shut. Keep this explicit.
        rate = c.get("inj_rate")
        if rate is None or abs(rate) <= 1e-9:
            inj = False
            target = 0.0
            limit = None
    prescribed = flowing and mode == "BHP"
    # Sign follows production. Shut wells have a zero target for the equilibrium solve.
    return (
        inj,
        phase,
        _SURFACE.get(mode, 0),
        flowing,
        prescribed,
        -target if inj and not prescribed else target,
        (limit if limit is not None else -math.inf) if not inj else -math.inf,
        (limit if limit is not None else math.inf) if inj else math.inf,
    )


@dataclass(frozen=True)
class _CaseBinding:
    """Hold verified tensors for one realization and this particular solver."""

    solver: nn.Module
    nactive: int
    device: torch.device
    static: dict


class AnalyticBHP(nn.Module):
    """Solve datum BHP from predicted active-cell fields and forecast-time controls.

    Required case arrays follow the prepared active-cell order. PVTNUM and SATNUM
    select fluid and saturation-function regions. For live oil, RS_INIT is the
    initial solution ratio. Predicted gas saturation determines the transition
    from that initial value to saturated oil. Gas PVT uses the saturated locus.
    With declared controls, a positive surface-rate target draws down producer
    pressure or raises injector pressure. Accepted rate solves respect the
    producer's minimum or the injector's maximum BHP. A rate solve with
    vanishing mobility or an unconstrained pressure magnitude of 10,000 bar
    or more is refused before applying these limits. An open BHP-controlled
    well with an open connection uses its prescribed pressure directly.

    Returned pressures are in bar and use the field pressure dtype. A false
    entry in the paired acceptance mask is accompanied by a NaN.
    """

    def __init__(
        self,
        fluid_spec,
        *,
        phase_profile,
        control_policy="declared",
        numerical_policy="stable_v1",
    ):
        super().__init__()
        if phase_profile not in {"oil_water_v1", "three_phase_v1"}:
            raise ValueError("Unknown well phase profile")
        if (
            control_policy not in {"declared", "legacy_orat"}
            or numerical_policy != "stable_v1"
        ):
            raise ValueError("Unsupported analytic control or numerical policy")
        if set(fluid_spec) != {
            "unit_system",
            "schema_version",
            "phase_profile",
            "pvt_regions",
            "scal_regions",
        }:
            raise ValueError("Unexpected or missing analytic fluid profile keys")
        if (
            type(fluid_spec["schema_version"]) is not int
            or fluid_spec["schema_version"] != 1
            or fluid_spec["unit_system"] != "METRIC"
        ):
            raise ValueError("Expected version 1 metric analytic fluid tables")
        if fluid_spec["phase_profile"] != phase_profile:
            raise ValueError("Fluid phase profile differs from the field configuration")
        self.gas = phase_profile == "three_phase_v1"
        self.control_policy = control_policy
        self.pvt = _region_modules(fluid_spec["pvt_regions"], FluidRegion, self.gas)
        self.scal = _region_modules(fluid_spec["scal_regions"], RockRegion, self.gas)

    def bind_case(self, case_static, nactive, device):
        """Check static regional identities and causal initial composition on the active grid."""
        keys = {"PVTNUM", "SATNUM"} | ({"RS_INIT"} if self.gas else set())
        if set(case_static) != keys:
            raise ValueError(f"Expected case static fields {sorted(keys)}")
        bound = {}
        for key in keys:
            value = torch.as_tensor(case_static[key], device=device)
            if value.shape != (nactive,):
                raise ValueError(f"{key} must cover the active-cell axis")
            if key == "RS_INIT":
                if (
                    value.dtype == torch.bool
                    or value.is_complex()
                    or not torch.isfinite(value).all()
                    or (value < 0).any()
                ):
                    raise ValueError("RS_INIT requires finite nonnegative ratios")
                bound[key] = (
                    torch.as_tensor(
                        case_static[key], dtype=torch.float64, device=device
                    )
                    .detach()
                    .clone()
                )
                continue
            if (
                value.is_floating_point()
                or value.is_complex()
                or value.dtype == torch.bool
            ):
                raise ValueError(f"{key} requires integer region identifiers")
            allowed = self.pvt if key == "PVTNUM" else self.scal
            ids = value.long()
            if not torch.isin(ids, ids.new_tensor([int(k) for k in allowed])).all():
                raise ValueError(f"Unregistered region in {key}")
            bound[key] = ids.detach().clone()
        return _CaseBinding(self, nactive, bound["PVTNUM"].device, bound)

    def forward(self, step, physical_fields, case_static):
        """Return BHP and acceptance in report order, independent of observed well responses."""
        expected = {"pressure", "swat"} | ({"sgas"} if self.gas else set())
        if set(physical_fields) != expected:
            raise ValueError(f"Expected active fields {sorted(expected)}")
        ref = physical_fields["pressure"]
        if (
            not isinstance(ref, torch.Tensor)
            or ref.ndim != 1
            or not ref.is_floating_point()
        ):
            raise ValueError("Pressure must be a floating active-cell vector")
        if any(
            not isinstance(v, torch.Tensor)
            or v.shape != ref.shape
            or v.device != ref.device
            or not v.is_floating_point()
            for v in physical_fields.values()
        ):
            raise ValueError(
                "All physical fields must share the same active cells and device"
            )
        # A checked binding is reusable by successive reports of the same case.
        if isinstance(case_static, _CaseBinding):
            if (
                case_static.solver is not self
                or case_static.nactive != ref.numel()
                or case_static.device != ref.device
            ):
                raise ValueError(
                    "Analytic case binding differs from the solver or field grid"
                )
            static = case_static.static
        else:
            static = self.bind_case(case_static, ref.numel(), ref.device).static
        wells = step["wells"]
        if len({w["name"] for w in wells}) != len(wells):
            raise ValueError("Well names must be unique within a report")
        controls, cells, owners, factors, offsets, open_cells = [], [], [], [], [], []
        for i, well in enumerate(wells):
            controls.append(_control(well["control"], self.gas, self.control_policy))
            for c in well["completions"]:
                row, cf, dz = c["cell"], c["cf"], c["depth"] - well["datum_depth"]
                is_open = c.get("declared_open", True)
                if (
                    type(row) is not int
                    or not 0 <= row < ref.numel()
                    or type(is_open) is not bool
                ):
                    raise ValueError(
                        "Invalid completion cell or declared connection status"
                    )
                if not math.isfinite(cf) or cf < 0 or not math.isfinite(dz):
                    raise ValueError("Invalid completion connection factor or depth")
                cells.append(row)
                owners.append(i)
                offsets.append(dz)
                factors.append(cf)
                open_cells.append(is_open)
        if not cells:
            return ref.new_full((len(wells),), torch.nan), torch.zeros(
                len(wells), device=ref.device, dtype=torch.bool
            )
        cell = torch.tensor(cells, device=ref.device)
        owner = torch.tensor(owners, device=ref.device)
        ctrl = torch.tensor(controls, device=ref.device, dtype=torch.float64)
        cf = ctrl.new_tensor(factors)
        p = ref[cell].double().clamp_min(1.0)
        sw = physical_fields["swat"][cell].double().clamp(0, 1)
        sg = (
            torch.minimum(physical_fields["sgas"][cell].double().clamp(0, 1), 1 - sw)
            if self.gas
            else torch.zeros_like(sw)
        )
        if not all(torch.isfinite(physical_fields[k][cell]).all() for k in expected):
            raise ValueError("Nonfinite predicted state at an analytic completion")
        rs_init = static["RS_INIT"][cell] if self.gas else torch.zeros_like(sw)
        b, mu, density, rs, rv = self._fluid(p, sg, rs_init, static["PVTNUM"][cell])
        kr = p.new_zeros((len(p), 3))
        for key, rock in self.scal.items():
            selected = static["SATNUM"][cell] == int(key)
            kr[selected] = rock(sw[selected], sg[selected])
        mobility = kr / mu
        streams = mobility / b
        oil, water, gas = streams.unbind(1)
        surf_o = oil + rv * gas
        surf_g = gas + rs * oil
        producer = torch.stack([surf_o, water, surf_g, surf_o + water], dim=1)
        inj, phase, mode, flowing, pinned, target, low, high = ctrl.unbind(1)
        phase_at = phase[owner].long().unsqueeze(1)
        tot = mobility.sum(1)
        inj_mob = tot / b.gather(1, phase_at).squeeze(1)
        prod_mob = producer.gather(1, mode[owner].long().unsqueeze(1)).squeeze(1)
        weight = cf * torch.where(inj[owner].bool(), inj_mob, prod_mob)
        rho_mix = (mobility * density).sum(1) / tot.clamp_min(1e-30)
        rho = torch.where(
            inj[owner].bool(), density.gather(1, phase_at).squeeze(1), rho_mix
        )
        potential = p - rho * 9.80665e-5 * ctrl.new_tensor(offsets)

        def aggregate(x):
            """Sum connection quantities in case-local well order."""
            return x.new_zeros(len(wells)).index_add(0, owner, x)

        enabled = torch.tensor(open_cells, device=p.device) & flowing[owner].bool()
        has_open = aggregate(enabled.long()) > 0
        # A drilled, shut well equilibrates at zero net flow using the present
        # completion set. Missing or vanishing mobility leaves the solve refused.
        weight = torch.where(~has_open[owner] | enabled, weight, 0)
        den = aggregate(weight)
        num = aggregate(weight * potential) - torch.where(has_open, target, 0)
        ok = (den > 1e-20) & (den * 1.0e4 > num.abs())
        pressure = num / torch.where(ok, den, 1)
        pressure = torch.where(has_open, pressure.clamp(min=low, max=high), pressure)
        pressure = torch.where(has_open & pinned.bool(), target, pressure)
        pressure = pressure.to(ref.dtype)
        ok = (ok | (has_open & pinned.bool())) & torch.isfinite(pressure)
        if self.control_policy == "declared":
            ok = ok & (pressure > 0)
        return torch.where(ok, pressure, torch.nan), ok

    def _fluid(self, p, sg, rs_init, region):
        """Gather each completion's PVT properties from its declared fluid region."""
        b = p.new_empty((len(p), 3))
        mu, density = torch.empty_like(b), torch.empty_like(b)
        rs, rv = torch.empty_like(p), torch.empty_like(p)
        for key, pvt in self.pvt.items():
            chosen = region == int(key)
            b[chosen], mu[chosen], density[chosen], rs[chosen], rv[chosen] = pvt(
                p[chosen], sg[chosen], rs_init[chosen]
            )
        return b, mu, density, rs, rv
