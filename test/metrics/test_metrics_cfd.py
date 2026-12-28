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

import numpy as np
import pytest
import torch

from physicsnemo.metrics.cae.cfd import (
    compute_force_coefficients,
    compute_p_q_r,
    compute_tke_spectrum,
    dominant_freq_calc,
)
from physicsnemo.testing.pytest_plugin import requires_module

pv = pytest.importorskip("pyvista")


@pytest.fixture
def generate_sphere(theta_res=100, phi_res=100):
    """
    Generates discretized sphere mesh in 3D of unit radius
    """
    sphere = pv.Sphere(radius=1.0, theta_resolution=theta_res, phi_resolution=phi_res)
    return sphere


@pytest.fixture
def generate_box(level=500):
    """
    Generates discretized cube mesh in 3D of unit side
    """
    box = pv.Box(bounds=(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0), level=level, quads=True)
    return box


@requires_module(["pyvista", "shapely"])
def test_frontal_area(generate_sphere, pytestconfig):
    from physicsnemo.metrics.cae.cfd import compute_frontal_area

    sphere = generate_sphere

    # area of circle
    area = compute_frontal_area(sphere, direction="x")
    assert np.allclose(area, np.pi, rtol=1e-3)


@requires_module(["pyvista"])
def test_force_coeffs(generate_box, pytestconfig):
    box = generate_box
    box = box.compute_normals()
    box = box.point_data_to_cell_data()
    box = box.compute_cell_sizes()
    cell_centers = box.cell_centers().points

    # forces on a unit cube
    with pytest.warns(DeprecationWarning, match="surface_force_moment_coefficients"):
        c_total, c_p, c_f = compute_force_coefficients(
            box.cell_data["Normals"],
            box.cell_data["Area"],
            1.0,
            cell_centers[:, 0],
            np.stack(
                [cell_centers[:, 0], cell_centers[:, 1], cell_centers[:, 2]], axis=1
            ),
            force_direction=np.array([1, 0, 0]),
        )

    assert np.allclose(c_total, 8, rtol=1e-3, atol=1e-2)
    assert np.allclose(c_p, 8, rtol=1e-3, atol=1e-2)
    assert np.allclose(c_f, 0, rtol=1e-3, atol=1e-2)


def test_dominant_freq_calc():
    x = np.linspace(0, 10 * np.pi, 1000)

    signal = np.sin(x) + 10 * np.sin(20 * x)

    dominant_freq = dominant_freq_calc(signal, sample_spacing=10 * np.pi / 1000)
    assert np.allclose(dominant_freq, 20 / (2 * np.pi))


def test_p_q_r():
    n = 32
    nx, ny, nz = n, n, n

    vel_gradient = torch.rand((2, 3, 3, nx, ny, nz))
    p, q, r = compute_p_q_r(vel_gradient)

    # TODO: Add more rigorous mathematical tests
    assert p.shape == (2, nx * ny * nz)
    assert q.shape == (2, nx * ny * nz)
    assert r.shape == (2, nx * ny * nz)


def test_compute_tke_spectrum():
    n = 32
    nx, ny, nz = n, n, n
    field = np.random.rand(3, nx, ny, nz)

    mk, E, wv, tke = compute_tke_spectrum(field)
    assert mk.shape == (nx * ny * nz,)
    assert E.shape == (nx * ny * nz,)
    assert wv.shape == (n + 1,)
    assert tke.shape == (n + 1,)

    # Parseval: the binned spectrum adds up to the mean kinetic energy
    np.testing.assert_allclose(tke.sum(), 0.5 * np.mean(np.sum(field**2, axis=0)))


@pytest.mark.parametrize("n", [16, 17])
@pytest.mark.parametrize("length", [None, 1.0])
def test_compute_tke_spectrum_single_mode(n, length):
    """A plane wave puts all of its energy at its own wave number."""
    mode = 3
    k = 2 * np.pi * mode / (2 * np.pi if length is None else length)
    y = np.arange(n) * 2 * np.pi * mode / n
    field = np.zeros((3, n, n, n))
    field[0] = np.cos(y)[None, :, None]

    _, _, wave_numbers, tke = compute_tke_spectrum(field, length=length)

    expected = np.zeros(n + 1)
    expected[mode] = 0.25  # mean of cos(k y)^2 / 2
    np.testing.assert_allclose(tke, expected, atol=1e-12)
    np.testing.assert_allclose(wave_numbers[mode], k)


def test_compute_tke_spectrum_length():
    n = 8
    field = np.random.rand(3, n, n, n)

    mk_default, E_default, _, tke_default = compute_tke_spectrum(field)
    mk_2pi, E_2pi, _, tke_2pi = compute_tke_spectrum(field, length=2 * np.pi)
    np.testing.assert_allclose(mk_2pi, mk_default)
    np.testing.assert_allclose(E_2pi, E_default)
    np.testing.assert_allclose(tke_2pi, tke_default)

    # Wavenumbers scale inversely with the domain length
    mk_unit, _, _, _ = compute_tke_spectrum(field, length=1.0)
    np.testing.assert_allclose(mk_unit, mk_default * 2 * np.pi)
