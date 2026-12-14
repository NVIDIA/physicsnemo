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

"""Verify derived physical well metrics on independently constructed response populations."""

import pytest
import torch
from wells.forecast import WellForecast, measure_well_ratios

from .test_forecast_wells import _fields, _model, _step
from .test_well_scalers import _well


def _measure(
    well,
    reference,
    prediction,
    *,
    gas=True,
    valid=True,
    dtype=torch.float64,
    summary=False,
):
    """Measure one prepared report, preserving the physical value of a pinned phase."""
    phase = "three_phase_v1" if gas else "oil_water_v1"
    well["responses"].update(zip(("wopr", "wwpr", "wgpr"), reference, strict=True))
    step = _step(phase, 1, well)
    if summary:
        step["summary_time_days"] = step["time_days"]
    names = ("BHP", "WOPR", "WWPR", "WGPR") if gas else ("BHP", "WOPR", "WWPR")
    values = (250.0, *prediction)[: len(names)]
    frame = WellForecast(
        (well["name"],),
        torch.tensor([values], dtype=dtype, requires_grad=True),
        torch.tensor([valid]),
        step["time_days"],
        phase,
        names,
        tuple("wbhp" if k == "BHP" else k.lower() for k in names),
        torch.ones(len(names)),
    )
    sums = measure_well_ratios(frame, step)
    assert sums.dtype == torch.float64 and not sums.requires_grad
    return sums


@pytest.mark.parametrize("gas", [False, True], ids=["oil-water", "oil-water-gas"])
def test_well_ratios_use_a_prescribed_rate_with_a_free_rate(gas):
    """A fixed oil rate still supplies the denominator for each free response."""
    sums = _measure(_well(mode="ORAT"), (12.0, 4.0, 12.0), (12.0, 8.0, 24.0), gas=gas)
    # Water cut changes from 1/4 to 2/5; gas/oil changes from 1 to 2.
    error = [0.15, 1.0] if gas else [0.15]
    expected = torch.tensor(
        [error, [v**2 for v in error], [1] * len(error), [1] * len(error)],
        dtype=torch.float64,
    )
    torch.testing.assert_close(sums, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("reference", "prediction", "valid", "scored", "eligible"),
    [
        ((0.001, 0.0, 1.0), (1, 0, 1), True, [0, 0], [0, 0]),
        ((0.001, 0.001, 1.0), (1, 1, 1), True, [1, 0], [1, 0]),
        ((2, 0, 3), (0.001, 0, 2), True, [0, 0], [1, 1]),
        ((2, 2, 3), (0, 2, 3), True, [1, 0], [1, 1]),
        ((2, None, 3), (2, 2, 3), True, [0, 1], [0, 1]),
        ((2, 2, float("nan")), (2, 2, 3), True, [1, 0], [1, 0]),
        ((2, -1, 3), (2, 2, 3), True, [0, 1], [0, 1]),
        ((2, 2, 3), (2, float("nan"), 3), True, [0, 1], [1, 1]),
        ((2, 2, 3), (2, 2, 3), False, [0, 0], [1, 1]),
    ],
)
def test_well_ratios_keep_reference_and_prediction_coverage_separate(
    reference, prediction, valid, scored, eligible
):
    """A missing reference and a failed prediction give different coverage counts."""
    sums = _measure(_well(mode="BHP"), reference, prediction, valid=valid)
    assert sums[2].tolist() == scored and sums[3].tolist() == eligible
    assert torch.isfinite(sums).all()


@pytest.mark.parametrize(
    ("mode", "active", "injectant", "expected"),
    [
        ("RATE", "RATE", "WATER", [0, 0]),
        ("ORAT", "WRAT", "", [0, 1]),
        ("ORAT", "GRAT", "", [1, 0]),
        ("GRAT", "GRUP", "", [0, 0]),
    ],
)
def test_well_ratios_use_free_producer_controls(mode, active, injectant, expected):
    """Skip injector rows, unsupported controls and pairs with both phases pinned."""
    well = _well(mode=mode, phase=injectant)
    well["active_control"] = active
    sums = _measure(well, (12, 4, 3), (12, 4, 3))
    assert sums[2:].tolist() == [expected, expected]
    assert sums[:2].count_nonzero() == 0


@pytest.mark.parametrize(
    ("oil_reference", "expected"), [(1e-3 - 1e-12, 0), (1e-3, 0), (1e-3 + 1e-12, 1)]
)
def test_reference_ratio_mask_preserves_simulator_precision(oil_reference, expected):
    """The FP32 field model must not round a double restart rate onto the reporting floor."""
    sums = _measure(
        _well(mode="BHP"),
        (oil_reference, 0.0, 1.0),
        (2.0, 0.0, 1.0),
        dtype=torch.float32,
    )
    assert sums[2:].tolist() == [[expected, expected], [expected, expected]]


@pytest.mark.parametrize("summary", [True, False], ids=["summary", "restart"])
def test_well_ratio_reference_uses_its_own_source_dtype(summary):
    """The rounded REAL floor is exactly the summary bound but lies above the DOUB bound."""
    raw_oil = torch.tensor(1e-3, dtype=torch.float32).item()
    assert raw_oil > 1e-3
    sums = _measure(
        _well(mode="BHP"),
        (raw_oil, 0.0, 1.0),
        (2.0, 0.0, 1.0),
        dtype=torch.float64,
        summary=summary,
    )
    count = int(not summary)
    assert sums[2:].tolist() == [[count, count], [count, count]]


def test_stale_well_eligibility_is_rejected():
    """A changed schedule cannot silently reuse the prepared scoring mask."""
    phase = "oil_water_v1"
    well = _well(mode="ORAT")
    step = _step(phase, 1, well)
    frame = _model(phase)(step, _fields(phase), history={}, delta_time_days=1)
    well["response_eligible"]["wopr"] = True
    with pytest.raises(ValueError, match="eligibility differs"):
        measure_well_ratios(frame, step)
