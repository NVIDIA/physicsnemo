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
"""Tests for observation metadata featurization (standard and extended).

The Triton kernel tests require CUDA and triton, and validate that the Triton
implementation matches the reference Python implementation.  The CPU reference
tests run regardless of triton availability.
"""

import warnings

import pytest
import torch

from physicsnemo.core.warnings import ExperimentalFeatureWarning

# This test module deliberately exercises experimental APIs, so the
# accompanying ``ExperimentalFeatureWarning`` is informational rather than
# actionable.  Suppress it locally at import time (a module-level
# ``pytest.mark.filterwarnings`` would not apply during collection).
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ExperimentalFeatureWarning)
    from physicsnemo.experimental.datapipes.healda.transforms import (
        obs_features as standard,
    )
    from physicsnemo.experimental.datapipes.healda.transforms import (
        obs_features_ext as extended,
    )


def _make_obs_data(n, device, include_lat=False):
    g = torch.Generator(device=device)
    g.manual_seed(42)

    height = torch.rand(n, device=device, generator=g) * 50000
    pressure = torch.rand(n, device=device, generator=g) * 1100
    scan_angle = torch.rand(n, device=device, generator=g) * 100 - 50
    sat_zenith_angle = torch.rand(n, device=device, generator=g) * 120 - 60
    sol_zenith_angle = torch.rand(n, device=device, generator=g) * 160 + 10

    # Conv/sat split: NaN height -> satellite, valid height -> conventional
    is_sat = torch.rand(n, device=device, generator=g) < 0.4
    height[is_sat] = float("nan")
    pressure[is_sat] = float("nan")
    scan_angle[~is_sat] = float("nan")
    sat_zenith_angle[~is_sat] = float("nan")
    sol_zenith_angle[~is_sat] = float("nan")

    data = dict(
        target_time_sec=torch.full(
            (n,), 1_700_000_000, dtype=torch.int64, device=device
        ),
        time=torch.full(
            (n,), 1_700_000_100_000_000_000, dtype=torch.int64, device=device
        ),
        lon=torch.rand(n, device=device, generator=g) * 360 - 180,
        height=height,
        pressure=pressure,
        scan_angle=scan_angle,
        sat_zenith_angle=sat_zenith_angle,
        sol_zenith_angle=sol_zenith_angle,
    )
    if include_lat:
        data["lat"] = torch.rand(n, device=device, generator=g) * 180 - 90
    return data


@pytest.mark.parametrize("n", [0, 1, 137, 10_000])
def test_standard_cpu_reference(n):
    """CPU reference path works without triton."""
    device = torch.device("cpu")
    data = _make_obs_data(max(n, 1), device)
    if n == 0:
        data = {k: v[:0] for k, v in data.items()}

    ref = standard._compute_unified_metadata_reference(**data)
    out = standard.compute_unified_metadata(**data)

    assert ref.shape == out.shape == (n, standard.N_FEATURES)
    if n > 0:
        torch.testing.assert_close(ref, out)


@pytest.mark.parametrize("n", [0, 1, 137, 10_000])
def test_extended_cpu_reference(n):
    """CPU reference path works without triton."""
    device = torch.device("cpu")
    data = _make_obs_data(max(n, 1), device, include_lat=True)
    if n == 0:
        data = {k: v[:0] for k, v in data.items()}

    ref = extended._compute_unified_metadata_reference(**data)
    out = extended.compute_unified_metadata(**data)

    assert ref.shape == out.shape == (n, extended.N_FEATURES)
    if n > 0:
        torch.testing.assert_close(ref, out)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel"
)
@pytest.mark.parametrize("n", [0, 1, 137, 10_000])
def test_standard_triton_matches_reference(n):
    pytest.importorskip("triton")
    device = torch.device("cuda")
    data = _make_obs_data(max(n, 1), device)
    if n == 0:
        data = {k: v[:0] for k, v in data.items()}

    ref = standard._compute_unified_metadata_reference(**data)
    triton_out = standard.compute_unified_metadata(**data)

    assert ref.shape == triton_out.shape == (n, standard.N_FEATURES)
    if n > 0:
        torch.testing.assert_close(ref, triton_out, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel"
)
@pytest.mark.parametrize("n", [0, 1, 137, 10_000])
def test_extended_triton_matches_reference(n):
    pytest.importorskip("triton")
    device = torch.device("cuda")
    data = _make_obs_data(max(n, 1), device, include_lat=True)
    if n == 0:
        data = {k: val[:0] for k, val in data.items()}

    ref = extended._compute_unified_metadata_reference(**data)
    triton_out = extended.compute_unified_metadata(**data)

    assert ref.shape == triton_out.shape == (n, extended.N_FEATURES)
    if n > 0:
        torch.testing.assert_close(ref, triton_out, atol=1e-5, rtol=1e-5)


def _make_varying_obs_data(n, device, include_lat=False):
    """Build observation data with row-varying timestamps as well as float fields."""
    count = max(n, 1)
    data = _make_obs_data(count, device, include_lat=include_lat)
    idx = torch.arange(count, dtype=torch.int64, device=device)
    data["target_time_sec"] = 1_700_000_000 + idx * 37
    data["time"] = 1_700_000_100_000_000_000 + idx * (61 * 1_000_000_000)
    if n == 0:
        data = {k: v[:0] for k, v in data.items()}
    return data


def _make_strided_view(tensor, stride, offset=0):
    """Place a 1D tensor into a larger buffer with distinct decoys in skipped slots."""
    n = tensor.shape[0]
    if n == 0:
        buf = torch.zeros(offset + 1, dtype=tensor.dtype, device=tensor.device)
        return buf[offset:offset:stride]
    total = offset + n * stride
    idx = torch.arange(total, dtype=tensor.dtype, device=tensor.device)
    if tensor.dtype == torch.int64:
        # Large, row-distinct integer decoys that produce unmistakable time errors.
        buf = 1_600_000_000 + idx * 997
    else:
        # Finite, distinct float decoys so skipped NaN or angle slots stand out.
        buf = 10_000.0 + idx * 0.5
    view = buf[offset : offset + n * stride : stride]
    view.copy_(tensor)
    return view


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel"
)
@pytest.mark.parametrize("n", [0, 1, 137, 10_000])
@pytest.mark.parametrize("module", [standard, extended], ids=["standard", "extended"])
def test_triton_distinct_strides_and_offsets(module, n):
    """Per-tensor prime strides and nonzero storage offsets match the reference."""
    pytest.importorskip("triton")
    device = torch.device("cuda")
    data = _make_varying_obs_data(n, device, include_lat=module is extended)

    layout = {
        "lon": (2, 1),
        "time": (3, 2),
        "target_time_sec": (5, 3),
        "height": (7, 1),
        "pressure": (11, 2),
        "scan_angle": (13, 1),
        "sat_zenith_angle": (17, 3),
        "sol_zenith_angle": (19, 2),
    }
    if module is extended:
        layout["lat"] = (23, 4)

    views = {
        k: _make_strided_view(v, *layout[k]) for k, v in data.items()
    }
    for k, (stride, offset) in layout.items():
        assert views[k].storage_offset() == offset
        if n > 1:
            assert views[k].stride(0) == stride
            assert not views[k].is_contiguous()

    ref = module._compute_unified_metadata_reference(**views)
    triton_out = module.compute_unified_metadata(**views)

    assert ref.shape == triton_out.shape == (n, module.N_FEATURES)
    if n > 0:
        torch.testing.assert_close(ref, triton_out, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel"
)
@pytest.mark.parametrize("n", [0, 1, 137, 10_000])
@pytest.mark.parametrize("module", [standard, extended], ids=["standard", "extended"])
def test_triton_mixed_and_zero_stride_inputs(module, n):
    """Mixed zero-stride expanded, contiguous, and strided views match the reference."""
    pytest.importorskip("triton")
    device = torch.device("cuda")
    base = _make_varying_obs_data(max(n, 1), device, include_lat=module is extended)
    data = {k: v[:n] for k, v in base.items()}

    views = dict(data)
    # Zero-stride expanded views (always keep 1 backing element even when n == 0).
    views["target_time_sec"] = base["target_time_sec"][:1].expand(n)
    views["time"] = base["time"][:1].expand(n)
    views["lon"] = base["lon"][:1].expand(n)
    views["sat_zenith_angle"] = base["sat_zenith_angle"][:1].expand(n)
    if module is extended:
        views["lat"] = base["lat"][:1].expand(n)
    # Strided views with nonzero storage offsets mixed alongside contiguous inputs.
    views["height"] = _make_strided_view(data["height"], stride=2, offset=1)
    views["scan_angle"] = _make_strided_view(data["scan_angle"], stride=3, offset=2)

    if n > 1:
        assert views["target_time_sec"].stride(0) == 0
        assert views["lon"].stride(0) == 0
        assert views["pressure"].is_contiguous()
        assert not views["height"].is_contiguous()
        assert not views["scan_angle"].is_contiguous()

    ref = module._compute_unified_metadata_reference(**views)
    triton_out = module.compute_unified_metadata(**views)

    assert ref.shape == triton_out.shape == (n, module.N_FEATURES)
    if n > 0:
        torch.testing.assert_close(ref, triton_out, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel"
)
@pytest.mark.parametrize("height_is_nan", [False, True], ids=["conv", "sat"])
@pytest.mark.parametrize("module", [standard, extended], ids=["standard", "extended"])
def test_triton_all_zero_stride_inputs(module, height_is_nan):
    """All inputs expanded with stride 0 handle both conv and sat height branches."""
    pytest.importorskip("triton")
    n = 137
    device = torch.device("cuda")
    data = _make_varying_obs_data(1, device, include_lat=module is extended)
    if height_is_nan:
        data["height"].fill_(float("nan"))
        data["pressure"].fill_(float("nan"))
        data["scan_angle"].fill_(12.5)
        data["sat_zenith_angle"].fill_(25.0)
        data["sol_zenith_angle"].fill_(45.0)
    else:
        data["height"].fill_(1500.0)
        data["pressure"].fill_(850.0)
        data["scan_angle"].fill_(float("nan"))
        data["sat_zenith_angle"].fill_(float("nan"))
        data["sol_zenith_angle"].fill_(float("nan"))

    views = {k: v[:1].expand(n) for k, v in data.items()}
    assert all(v.stride(0) == 0 for v in views.values())

    ref = module._compute_unified_metadata_reference(**views)
    triton_out = module.compute_unified_metadata(**views)

    assert ref.shape == triton_out.shape == (n, module.N_FEATURES)
    torch.testing.assert_close(ref, triton_out, atol=1e-5, rtol=1e-5)
