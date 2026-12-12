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

"""Read metric PVT and saturation-function tables for analytic well feedback."""

import json
from pathlib import Path

import torch
from torch import nn


def load_fluid_spec(path):
    """Read the explicit region-indexed metric fluid and rock tables from JSON."""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _values(data, name):
    """Read finite numeric table values, retaining input precision for the small solve."""
    tensor = torch.as_tensor(data)
    if tensor.dtype == torch.bool or tensor.is_complex():
        raise ValueError(f"{name} requires finite numeric values")
    tensor = torch.as_tensor(data, dtype=torch.float64)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Nonfinite {name} table")
    return tensor


def _table(data, name, columns):
    """Check the row layout and strictly increasing interpolation axis."""
    table = _values(data, name)
    if table.ndim != 2 or table.shape[0] < 2 or table.shape[1] != columns:
        raise ValueError(f"{name} needs at least two rows of {columns} columns")
    if not bool((table[1:, 0] > table[:-1, 0]).all()):
        raise ValueError(f"{name} axis must increase strictly")
    return table


def _blend(a, b, weight):
    """Linearly interpolate rows with one weight per query."""
    return a * (1.0 - weight[:, None]) + b * weight[:, None]


def _bracket(axis, x):
    """Bracket on a strictly increasing axis, with constant endpoint extrapolation."""
    hi = torch.searchsorted(axis.contiguous(), x.contiguous()).clamp(1, len(axis) - 1)
    lo = hi - 1
    frac = ((x - axis[lo]) / (axis[hi] - axis[lo])).clamp(0, 1)
    return lo, hi, frac


def _curve(table, x):
    """Evaluate every value column at the same one-dimensional query."""
    lo, hi, weight = _bracket(table[:, 0], x)
    return _blend(table[lo, 1:], table[hi, 1:], weight)


def _property_table(data, name):
    """Read pressure, formation volume factor and viscosity in metric units."""
    table = _table(data, name, 3)
    if not bool((table > 0).all()):
        raise ValueError(
            f"{name} pressure, formation volume factor and viscosity must be positive"
        )
    return table


class _LiveOil(nn.Module):
    """Interpolate oil properties on the triangular pressure/solution-ratio surface."""

    def __init__(self, blocks):
        super().__init__()
        axis = _values([ratio for ratio, _ in blocks], "PVTO")
        rows = [_property_table(row, "PVTO") for _, row in blocks]
        if len(rows) < 2 or (axis < 0).any() or not (axis[1:] > axis[:-1]).all():
            raise ValueError(
                "PVTO needs at least two strictly increasing solution ratios"
            )
        bubbles = torch.stack([row[0, 0] for row in rows])
        if not (bubbles[1:] > bubbles[:-1]).all():
            raise ValueError("PVTO bubble pressures must increase with solution ratio")
        width = max(len(row) for row in rows)
        padded = torch.stack(
            [torch.cat([row, row[-1:].expand(width - len(row), -1)]) for row in rows]
        )
        self.register_buffer("rows", padded)
        self.register_buffer("counts", torch.tensor([len(row) for row in rows]))
        self.register_buffer("bubble_ratio", torch.column_stack([bubbles, axis]))
        self.register_buffer("upper", torch.stack([row[-1, 0] for row in rows]))

    def _row(self, index, pressure):
        """Interpolate each selected PVTO row along its own pressure knots."""
        rows = self.rows[index]
        hi = torch.searchsorted(
            rows[:, :, 0].contiguous(), pressure[:, None].contiguous(), right=True
        ).squeeze(1)
        hi = torch.minimum(hi.clamp_min(1), self.counts[index] - 1)
        sample = torch.arange(len(index), device=index.device)
        left = rows[sample, hi - 1]
        right = rows[sample, hi]
        weight = ((pressure - left[:, 0]) / (right[:, 0] - left[:, 0])).clamp(0, 1)
        return _blend(left[:, 1:], right[:, 1:], weight)

    def forward(self, pressure, sg, initial_rs):
        """Blend the saturated and initial solution ratios, then interpolate Bo and viscosity."""
        saturated = _curve(self.bubble_ratio, pressure)[:, 0]
        undersaturated = torch.minimum(saturated, initial_rs)
        rs = undersaturated + torch.tanh(sg.clamp_min(0) / 0.001) * (
            saturated - undersaturated
        )
        left, right, weight = _bracket(self.bubble_ratio[:, 1], rs)
        lower = self.bubble_ratio[:, 0]
        a = lower[left] * (1 - weight) + lower[right] * weight
        b = self.upper[left] * (1 - weight) + self.upper[right] * weight
        u = ((pressure - a) / (b - a)).clamp(0, 1)
        left_values = self._row(
            left, lower[left] + u * (self.upper[left] - lower[left])
        )
        right_values = self._row(
            right, lower[right] + u * (self.upper[right] - lower[right])
        )
        bo, mu = _blend(left_values, right_values, weight).unbind(1)
        return bo, mu, rs


class FluidRegion(nn.Module):
    """PVT properties of one explicitly selected metric black-oil or dead-oil region."""

    def __init__(self, tables, gas):
        super().__init__()
        self.gas = gas
        required = {"PVTW", "DENSITY", *(("PVTO", "PVTG") if gas else ("PVDO",))}
        if set(tables) != required:
            raise ValueError(f"Expected PVT keys {sorted(required)}")
        densities = _values(tables["DENSITY"], "DENSITY")
        water = _values(tables["PVTW"], "PVTW")
        if densities.shape != ((3,) if gas else (2,)) or not (densities > 0).all():
            raise ValueError(
                "Supply one positive surface density for each active phase"
            )
        if water.shape != (5,) or not (water[[0, 1, 3]] > 0).all() or water[2] < 0:
            raise ValueError("Invalid metric PVTW reference values")
        self.register_buffer("density", densities)
        self.register_buffer("pvtw", water)
        if gas:
            self.live_oil = _LiveOil(tables["PVTO"])
            saturated = []
            for pressure, data in tables["PVTG"]:
                rows = _values(data, "PVTG")
                if rows.ndim != 2 or rows.shape[0] < 1 or rows.shape[1] != 3:
                    raise ValueError(
                        "PVTG needs ratio, volume factor and viscosity on each row"
                    )
                ratios = rows[:, 0]
                delta = torch.diff(ratios)
                if (
                    (ratios < 0).any()
                    or not (rows[:, 1:] > 0).all()
                    or not ((delta > 0).all() or (delta < 0).all())
                ):
                    raise ValueError("Invalid PVTG ratios or properties")
                saturated.append([pressure, *rows[ratios.argmax()].tolist()])
            table = _table(saturated, "PVTG saturated", 4)
            if (table[:, 0] <= 0).any():
                raise ValueError("PVTG pressure must be positive")
            self.register_buffer("gas_curve", table)
        else:
            self.register_buffer("dead_oil", _property_table(tables["PVDO"], "PVDO"))

    def forward(self, p, sg, initial_rs):
        """Return oil/water/gas volume factors, viscosities, densities and surface ratios."""
        pref, bwref, cw, muwref, cv = self.pvtw.unbind()
        x, y = cw * (p - pref), -cv * (p - pref)
        bw, muw = (
            bwref / (1 + x + 0.5 * x.square()),
            muwref / (1 + y + 0.5 * y.square()),
        )
        if self.gas:
            bo, muo, rs = self.live_oil(p, sg, initial_rs)
            rv, bg, mug = _curve(self.gas_curve, p).unbind(1)
            rho_g = self.density[2]
        else:
            bo, muo = _curve(self.dead_oil, p).unbind(1)
            bg = mug = torch.ones_like(p)
            rs = rv = torch.zeros_like(p)
            rho_g = 0.0
        rho_o, rho_w = self.density[:2]
        density = torch.stack(
            [(rho_o + rs * rho_g) / bo, rho_w / bw, (rho_g + rv * rho_o) / bg], dim=1
        )
        return (
            torch.stack([bo, bw, bg], dim=1),
            torch.stack([muo, muw, mug], dim=1),
            density,
            rs,
            rv,
        )


class RockRegion(nn.Module):
    """Oil/water curves and saturation-weighted three-phase relative permeability."""

    def __init__(self, tables, gas):
        super().__init__()
        if set(tables) != ({"SWOF", "SGOF"} if gas else {"SWOF"}):
            raise ValueError(
                "Supply SWOF and, for three phases, SGOF in each SCAL region"
            )
        for keyword, rows in tables.items():
            table = _table(rows, keyword, 4)
            if ((table[:, 0] < 0) | (table[:, 0] > 1)).any() or (
                table[:, 1:3] < 0
            ).any():
                raise ValueError(
                    f"Invalid {keyword} saturation or relative permeability"
                )
            self.register_buffer(keyword.lower(), table)

    def forward(self, sw, sg):
        """Return oil, water and gas relative permeabilities at the provided saturations."""
        krw, kro = _curve(self.swof, sw)[:, :2].unbind(1)
        if not hasattr(self, "sgof"):
            return torch.stack([kro, krw, torch.zeros_like(sw)], dim=1)
        sw_eff = sw - self.swof[0, 0]
        krow = _curve(self.swof, sw + sg)[:, 1]
        krog = _curve(self.sgof, sg + sw_eff)[:, 1]
        total = sg + sw_eff
        regular = total > torch.finfo(total.dtype).eps
        safe = torch.where(regular, total, 1)
        kro = torch.where(
            regular, (sg * krog + sw_eff * krow) / safe, self.swof[0, 2]
        ).clamp_min(0)
        return torch.stack([kro, krw, _curve(self.sgof, sg)[:, 0]], dim=1)
