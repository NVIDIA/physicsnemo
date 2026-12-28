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

"""Map causal completion histories to shared per-well forecasts in physical units."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from jaxtyping import Float
from nof.data.well_scalers import (
    build_well_features,
    well_feature_schema,
    well_response_eligibility,
)
from torch import Tensor
from torch.nn import functional as F

from physicsnemo import Module


@dataclass
class WellForecast:
    """Hold one report in prepared well order, separate from its observed responses."""

    names: tuple[str, ...]
    predictions: Tensor
    valid: Tensor
    time_days: float
    phase_profile: str
    target_names: tuple[str, ...]
    target_keys: tuple[str, ...]
    response_scale: Tensor


@dataclass
class WellResponseSums:
    """Per-response sums and counts suitable for reduction across reports or cases."""

    absolute_sum: Tensor
    squared_sum: Tensor
    count: Tensor
    loss_sum: Tensor
    absolute_by_row: Tensor
    mask_by_row: Tensor

    @property
    def loss(self) -> Tensor:
        """Mean asinh-Huber error per observed response, giving each response equal weight."""
        return (self.loss_sum / self.count.clamp_min(1)).sum() / (
            self.count > 0
        ).sum().clamp_min(1)


def _verified_report_rows(frame: WellForecast, step: dict):
    """Match the report and verify each prepared well's free-response mask."""
    wells = step["wells"]
    if (
        tuple(w["name"] for w in wells) != frame.names
        or step["time_days"] != frame.time_days
    ):
        raise ValueError("Well forecast and target report identities differ")
    for well in wells:
        eligibility = well_response_eligibility(well, frame.phase_profile)
        if well.get("response_eligible") != eligibility:
            raise ValueError("Prepared well eligibility differs from the report")
        yield well, eligibility


def measure_well_responses(frame: WellForecast, step: dict) -> WellResponseSums:
    """Score only measured, free responses after the caller has made its forecast."""
    masks, values = [], []
    for well, eligibility in _verified_report_rows(frame, step):
        masks.append([eligibility[k] for k in frame.target_keys])
        values.append(
            [well["responses"][k] if eligibility[k] else 0.0 for k in frame.target_keys]
        )
    prediction = frame.predictions
    mask = torch.tensor(masks, dtype=torch.bool, device=prediction.device).reshape_as(
        prediction
    )
    mask = mask & frame.valid[:, None]
    # Restart targets can retain double precision even when the model uses FP32.
    target = prediction.new_tensor(values, dtype=torch.float64).reshape_as(prediction)
    absolute = torch.where(mask, (prediction.detach().double() - target).abs(), 0)
    # A separate loss reduction across channels avoids weighting densely observed
    # responses more heavily than responses with fewer free observations.
    errors = F.smooth_l1_loss(
        torch.asinh(prediction / frame.response_scale),
        torch.asinh(target.to(prediction.dtype) / frame.response_scale),
        reduction="none",
    )
    return WellResponseSums(
        absolute.sum(0),
        absolute.square().sum(0),
        mask.sum(0),
        torch.where(mask, errors, 0).sum(0),
        absolute,
        mask,
    )


def _surface_ratios(rates: Tensor) -> tuple[Tensor, Tensor]:
    """Return producer water cut and optional gas/oil ratio with their validity."""
    oil = rates[:, :1]
    numerator = rates[:, 1:]
    liquid = oil + rates[:, 1:2]
    denominator = torch.cat((liquid, oil), dim=1) if rates.shape[1] == 3 else liquid
    defined = (
        torch.isfinite(oil)
        & (oil >= 0)
        & torch.isfinite(numerator)
        & (numerator >= 0)
        & torch.isfinite(denominator)
        & (denominator > 1e-3)
    )
    ratio = numerator / torch.where(defined, denominator, 1.0)
    return ratio, defined & torch.isfinite(ratio)


@torch.no_grad()
def measure_well_ratios(frame: WellForecast, step: dict) -> Tensor:
    """Sum absolute/squared errors, scored and eligible counts by derived response.

    Columns are water cut, then gas/oil ratio when gas is present. A prescribed
    phase rate can contribute to a ratio when its other constituent is free.
    """
    keys = ("wopr", "wwpr", "wgpr") if "wgpr" in frame.target_keys else ("wopr", "wwpr")
    prediction = frame.predictions[:, [frame.target_keys.index(k) for k in keys]]
    references = []
    eligible_rates = []
    for well, eligibility in _verified_report_rows(frame, step):
        observed = well["responses"]
        references.append(
            [observed[k] if observed.get(k) is not None else math.nan for k in keys]
        )
        eligible_rates.append(
            [well["role"] == "producer" and eligibility[k] for k in keys]
        )
    # The summary join marks REAL observations; restart XWEL observations are DOUB.
    reference_dtype = torch.float32 if "summary_time_days" in step else torch.float64
    target = prediction.new_tensor(references, dtype=reference_dtype).reshape_as(
        prediction
    )
    free = prediction.new_tensor(eligible_rates, dtype=torch.bool).reshape_as(
        prediction
    )
    reference, reference_defined = _surface_ratios(target)
    estimated, prediction_defined = _surface_ratios(prediction)
    eligible = reference_defined & (free[:, :1] | free[:, 1:])
    scored = eligible & frame.valid[:, None] & prediction_defined
    difference = torch.where(scored, estimated.double() - reference.double(), 0.0)
    return torch.stack(
        (
            difference.abs().sum(0),
            difference.square().sum(0),
            scored.sum(0),
            eligible.sum(0),
        )
    )


class TemporalWellModel(Module):
    r"""Forecast well responses from the causal history at their completions.

    Parameters
    ----------
    scaler_bundle : dict
        Training-only feature schema and scales from ``load_well_scalers``.
    history : int, optional
        Number of consecutive report slots supplied to the temporal FNO.
    width : int, optional
        Latent channel count.
    num_fourier_layers : int, optional
        Number of spectral layers along report time.
    modes : int, optional
        Number of retained temporal Fourier modes.
    decoder_width : int, optional
        Hidden channel count in the FNO decoder.
    arm : str, optional
        Well-head architecture name, ``history_pressure_residual``.
    control_semantics : str, optional
        Schedule policy name, ``declared_controls_empirical_v1``.

    Forward
    -------
    step : dict
        Current report time and case-local wells with scheduled controls.
    physical_fields : Mapping[str, torch.Tensor]
        Predicted pressure in bar and saturations, each of shape :math:`(N,)`
        for :math:`N` native active cells.
    delta_time_days : float
        Days elapsed since the previous report (zero at the origin).
    history : dict
        Mutable report history owned by one realization. Start with an empty
        dictionary; the module detaches stored features between reports.

    Outputs
    -------
    WellForecast
        Contains physical predictions of shape :math:`(W, R)` and a presence
        mask of shape :math:`(W,)`, for :math:`W` case-local wells and
        :math:`R` pressure and surface production-rate channels. Predictions
        follow prepared well order and include the declared controls.
    """

    def __new__(cls, scaler_bundle=None, **options):
        r"""Allocate the head and record the inputs needed to reconstruct it.

        Parameters
        ----------
        scaler_bundle : dict, optional
            Prepared training scalers. Deep copy and unpickling omit the bundle
            during allocation and restore the module state afterward.
        **options
            Temporal model settings documented in the class constructor.

        Returns
        -------
        TemporalWellModel
            An uninitialized head with JSON-serializable constructor arguments.
        """
        if scaler_bundle is None:
            return super().__new__(cls, **options)

        # Module records constructor inputs for its native checkpoint. Only the
        # three model scales, their version and schema belong in those inputs.
        stored = scaler_bundle
        if isinstance(stored, dict) and isinstance(stored.get("scaling"), dict):
            scales = {}
            for key in ("center", "scale", "response_scale"):
                value = stored["scaling"].get(key)
                scales[key] = value.tolist() if isinstance(value, Tensor) else value
            stored = {k: stored.get(k) for k in ("version", "schema")}
            stored["scaling"] = scales
        return super().__new__(cls, stored, **options)

    def __init__(
        self,
        scaler_bundle,
        *,
        history=16,
        width=96,
        num_fourier_layers=3,
        modes=8,
        decoder_width=96,
        arm="history_pressure_residual",
        control_semantics="declared_controls_empirical_v1",
    ):
        super().__init__()
        from physicsnemo.models.fno import FNO

        if (
            not isinstance(scaler_bundle, dict)
            or scaler_bundle.get("version") != "temporal_scaling_v1"
        ):
            raise ValueError("Expected a prepared training well scaler bundle")
        schema = scaler_bundle["schema"]
        self.phase_profile = schema["phase_schema"]["name"]
        if schema != well_feature_schema(self.phase_profile):
            raise ValueError(
                "Prepared scaler has incompatible well feature or target order"
            )
        dimensions = (width, num_fourier_layers, history, decoder_width, modes)
        if any(type(n) is not int or n < 1 for n in dimensions) or width < 2:
            raise ValueError(
                "Expected positive temporal dimensions and width of at least two"
            )
        if modes > history // 2 + 1:
            raise ValueError("Temporal modes exceed available real FFT frequencies")
        if (
            arm != "history_pressure_residual"
            or control_semantics != "declared_controls_empirical_v1"
        ):
            raise ValueError(
                "Unsupported temporal well architecture or control semantics"
            )
        self.target_names = tuple(schema["target_names"])
        self.target_keys = tuple(schema["phase_schema"]["target_keys"])
        self.feature_names = tuple(schema["feature_names"])
        self.history = history
        for key in ("center", "scale", "response_scale"):
            value = scaler_bundle["scaling"][key]
            if isinstance(value, list) and all(type(v) is float for v in value):
                value = torch.tensor(value, dtype=torch.float32)
            length = (
                len(self.target_names)
                if key == "response_scale"
                else len(self.feature_names)
            )
            if (
                not isinstance(value, Tensor)
                or value.shape != (length,)
                or not torch.is_floating_point(value)
            ):
                raise ValueError(f"Invalid well training scaler dimensions: {key}")
            if not bool(torch.isfinite(value).all()) or (
                key != "center" and not bool((value > 0).all())
            ):
                raise ValueError(f"Invalid well training scaler: {key}")
            self.register_buffer(key, value.detach().clone().to(torch.float32))
        self.operator = FNO(
            in_channels=len(self.feature_names) + 1,
            out_channels=len(self.target_names),
            dimension=1,
            latent_channels=width,
            num_fno_layers=num_fourier_layers,
            num_fno_modes=modes,
            padding=0,
            decoder_layers=2,
            decoder_layer_size=decoder_width,
            coord_features=False,
        )

    def forward(
        self,
        step: dict,
        physical_fields: Mapping[str, Float[Tensor, "active_cells"]],  # noqa: F821 -- symbolic tensor axis
        *,
        delta_time_days: float,
        history: dict,
    ) -> WellForecast:
        r"""Advance one report using only field predictions and the declared schedule."""
        time = step["time_days"]
        if "time" in history:
            interval = time - history["time"]
            if interval <= 0 or not math.isclose(
                interval, delta_time_days, rel_tol=1e-5, abs_tol=1e-6
            ):
                raise ValueError(
                    "Well reports must have increasing times and matched intervals"
                )
        names, fields, present = build_well_features(
            step,
            self.phase_profile,
            delta_time_days=delta_time_days,
            completion_fields=physical_fields,
        )
        if fields.device != self.center.device:
            raise ValueError(
                "Well scalers and supplied completion fields must share a device"
            )
        fields = fields.to(self.center.dtype)
        rows = (fields - self.center) / self.scale
        old = history.get("rows", {})
        current, windows, indices = {}, [], []
        for i, available in enumerate(present.tolist()):
            if not available:
                continue
            row = rows[i : i + 1]
            name = names[i]
            window = torch.cat((old[name], row)) if name in old else row
            if self.history > 1:
                current[name] = window[-(self.history - 1) :].detach().clone()
            marked = torch.cat((window, window.new_ones((len(window), 1))), dim=1)
            windows.append(F.pad(marked, (0, 0, self.history - len(window), 0)))
            indices.append(i)
        raw = rows.new_zeros((len(names), len(self.target_names)))
        if windows:
            inputs = torch.stack(windows).transpose(1, 2).contiguous()
            logits = self.operator(inputs)[:, :, -1]
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Nonfinite temporal well response logits")
            index = torch.tensor(indices, device=rows.device)
            raw = raw.index_copy(0, index, logits.to(raw.dtype))
        predictions = self._decode(raw, fields[:, 0], present, step["wells"])
        if not bool(torch.isfinite(predictions).all()):
            raise ValueError("Nonfinite decoded well response")
        history.update(time=time, rows=current)
        return WellForecast(
            names,
            predictions,
            present,
            time,
            self.phase_profile,
            self.target_names,
            self.target_keys,
            self.response_scale,
        )

    def _decode(self, raw, pressure, present, wells):
        r"""Apply the scheduled production-rate or bottomhole pressure constraints.

        Parameters
        ----------
        raw : torch.Tensor
            Unconstrained values of shape :math:`(W, R)`.
        pressure : torch.Tensor
            Completion pressure anchors in bar of shape :math:`(W,)`.
        present : torch.Tensor
            Boolean completion-presence mask of shape :math:`(W,)`.
        wells : list of dict
            Current report metadata in the same well order.

        Returns
        -------
        torch.Tensor
            Physical response matrix of shape :math:`(W, R)`. Reservoir-volume
            controls supply empirical input features without a limit-switch solve.
        """
        if bool((present & (pressure <= 0)).any()):
            raise ValueError(
                "Present well completions require positive forecast pressure"
            )
        x = torch.where(present, pressure / self.response_scale[0], 1)
        p = (
            F.softplus(x + torch.log(-torch.expm1(-x)) + raw[:, 0])
            * self.response_scale[0]
        )
        rates = list((F.softplus(raw[:, 1:]) * self.response_scale[1:]).unbind(1))
        controls = [w["control"] for w in wells]
        flowing = present & present.new_tensor(
            [
                c["status"] == "OPEN" and c["mode"] not in {"NONE", "SHUT"}
                for c in controls
            ]
        )
        producer = flowing & present.new_tensor([c["kind"] == "PRD" for c in controls])
        for i, mode in enumerate(("ORAT", "WRAT", "GRAT")[: len(rates)]):
            selected, target = _scheduled(controls, producer, raw, mode, mode.lower())
            rates[i] = torch.where(selected, target, rates[i])
        liquid, total = _scheduled(controls, producer, raw, "LRAT", "lrat")
        fraction = rates[1] / (rates[0] + rates[1]).clamp_min(1e-12)
        rates[0] = torch.where(liquid, total * (1 - fraction), rates[0])
        rates[1] = torch.where(liquid, total * fraction, rates[1])
        pinned, limit = _scheduled(controls, flowing, raw, "BHP", "bhp_limit")
        p = torch.where(pinned, limit, p)
        return torch.stack(
            [
                torch.where(present, p, 0),
                *[torch.where(producer, rate, 0) for rate in rates],
            ],
            dim=1,
        )


def _scheduled(controls, population, ref, mode, target_key):
    """Extract the declared target only on rows where the corresponding mode applies."""
    selected = population & population.new_tensor([c["mode"] == mode for c in controls])
    targets = ref.new_tensor(
        [(c.get(target_key) or 0.0) if c["mode"] == mode else 0.0 for c in controls]
    )
    return selected, targets
