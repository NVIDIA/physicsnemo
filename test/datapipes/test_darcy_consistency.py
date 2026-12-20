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

"""CPU-only, conservative consistency checks for Darcy2D fields."""

import numpy as np
import pytest


def _darcy_consistency(
    pressure: np.ndarray,
    permeability: np.ndarray,
    source: np.ndarray | float,
    dx: float,
) -> tuple[np.ndarray, float]:
    """Return div(-k grad(p)) - source and net flux minus integrated source.

    Pressure and scalar permeability are unnormalized nodal fields, including
    the boundary values, on a uniform square grid of spacing dx. The source
    is scalar or defined on the interior nodes. The flux balance is for the
    union of the interior dual cells (faces halfway to the boundary nodes).
    This is a conservative diagnostic, not the datapipe's solver stencil
    or an estimate of the continuum boundary integral.
    """
    p = np.asarray(pressure, dtype=np.float64)
    k = np.asarray(permeability, dtype=np.float64)
    f = np.asarray(source, dtype=np.float64)
    if p.ndim != 2 or min(p.shape) < 3 or p.shape != k.shape:
        raise ValueError("expected matching 2D pressure and permeability grids")
    if f.ndim and f.shape != (p.shape[0] - 2, p.shape[1] - 2):
        raise ValueError("expected a scalar source or values at interior nodes")
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("expected positive finite spacing")
    if not all(np.isfinite(a).all() for a in (p, k, f)) or np.any(k <= 0):
        raise ValueError("expected finite fields and positive permeability")

    kx = 0.5 * (k[:-1, 1:-1] + k[1:, 1:-1])
    ky = 0.5 * (k[1:-1, :-1] + k[1:-1, 1:])
    qx = -kx * np.diff(p[:, 1:-1], axis=0) / dx
    qy = -ky * np.diff(p[1:-1, :], axis=1) / dx
    residual = (np.diff(qx, axis=0) + np.diff(qy, axis=1)) / dx - f

    outward = dx * ((qx[-1] - qx[0]).sum() + (qy[:, -1] - qy[:, 0]).sum())
    total_source = dx**2 * np.broadcast_to(f, residual.shape).sum()
    return residual, float(outward - total_source)


@pytest.mark.parametrize("n", [8, 32])
def test_darcy_consistency_on_manufactured_field(n):
    """The flux-form stencil is exact for this polynomial and linear k."""
    grid = np.linspace(0.0, 1.0, n + 2)
    x, y = np.meshgrid(grid, grid, indexing="ij")
    a, b = x * (1 - x), y * (1 - y)
    p, k = a * b, 1 + x
    f = (2 * k * (a + b) - (1 - 2 * x) * b)[1:-1, 1:-1]

    dx = grid[1]
    residual, imbalance = _darcy_consistency(p, k, f, dx)
    np.testing.assert_allclose(residual, 0, atol=2e-12)
    np.testing.assert_allclose(imbalance, 0, atol=2e-12)

    # A wrong amplitude violates both the PDE and the global balance.
    residual, imbalance = _darcy_consistency(1.1 * p, k, f, dx)
    np.testing.assert_allclose(residual, 0.1 * f, atol=2e-12)
    np.testing.assert_allclose(imbalance, 0.1 * dx**2 * f.sum(), atol=2e-12)

    # A localized interior error can violate the PDE without changing
    # the net flux. The global balance alone cannot detect it.
    p[n // 2, n // 2] += 0.01
    residual, imbalance = _darcy_consistency(p, k, f, dx)
    assert np.max(np.abs(residual)) > 0.01
    np.testing.assert_allclose(imbalance, 0, atol=2e-12)
