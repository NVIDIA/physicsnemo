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

"""Tests for `physicsnemo.metrics.cae.surface_forces`.

The physics is pinned on a closed regular tetrahedron centered at the origin,
where the answers are analytic: uniform pressure gives no net load, uniform
shear gives a force of the shear times the total area, and a non-uniform
pressure and an offset moment center pin every sign convention.
"""

import math

import pytest
import torch

from physicsnemo.mesh import Mesh
from physicsnemo.mesh.calculus.measure import scale_measures
from physicsnemo.metrics.cae.surface_forces import (
    _drag_lift_side_axes,
    surface_force_moment_coefficients,
)
from test.mesh.mesh.test_slicing_sync import _cuda_sync_budget

COEFFICIENT_NAMES = ("CD", "CL", "CS", "CMR", "CMP", "CMY")


def _closed_tetrahedron() -> Mesh:
    """A regular tetrahedron centered at the origin, all faces wound outward."""
    verts = torch.tensor(
        [[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float32
    )
    faces = torch.tensor([[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]])
    mesh = Mesh(points=verts, cells=faces)
    ### Guard the winding convention: every normal must point away from the
    ### origin-centered body, or the pressure-force sign tests are invalid.
    assert ((mesh.cell_normals * mesh.cell_centroids).sum(-1) > 0).all()
    return mesh


_COMMON = dict(
    flow_direction=torch.tensor([1.0, 0.0, 0.0]),
    up_direction=torch.tensor([0.0, 0.0, 1.0]),
    moment_center=torch.zeros(3),
    reference_area=1.0,
    reference_length=1.0,
    surface_normals_point="outward",
    wall_shear_acts_on="body",
)


def _coefficients(surface, cp, cf, **kwargs) -> dict[str, float]:
    result = surface_force_moment_coefficients(surface, cp, cf, **{**_COMMON, **kwargs})
    assert set(result.keys()) == set(COEFFICIENT_NAMES) and result.batch_size == ()
    return {name: result[name].item() for name in COEFFICIENT_NAMES}


def test_uniform_pressure_on_closed_surface_is_zero_load():
    """Uniform Cp over a closed surface gives no net force or moment."""
    surface = _closed_tetrahedron()
    n = surface.n_cells
    res = _coefficients(surface, torch.ones(n), torch.zeros(n, 3))
    for name, value in res.items():
        assert abs(value) < 1e-4, f"{name}={value} should be ~0 for a closed body"


def test_uniform_shear_gives_drag_equal_to_c_times_area():
    """Uniform Cf = [c, 0, 0] on the body gives CD = c * area and no lift or side."""
    surface = _closed_tetrahedron()
    n = surface.n_cells
    area = float(surface.cell_areas.sum())
    cf = torch.tensor([[2.0, 0.0, 0.0]]).repeat(n, 1)
    res = _coefficients(surface, torch.zeros(n), cf)
    assert res["CD"] == pytest.approx(2.0 * area, abs=1e-3)
    assert abs(res["CL"]) < 1e-4 and abs(res["CS"]) < 1e-4


def test_shear_on_the_fluid_gives_the_opposite_friction_force():
    """A stress on the fluid along -x (OpenFOAM's sign) is a drag along +x."""
    surface = _closed_tetrahedron()
    n = surface.n_cells
    area = float(surface.cell_areas.sum())
    cf_on_fluid = torch.tensor([[-2.0, 0.0, 0.0]]).repeat(n, 1)
    res = _coefficients(
        surface, torch.zeros(n), cf_on_fluid, wall_shear_acts_on="fluid"
    )
    assert res["CD"] == pytest.approx(2.0 * area, abs=1e-3)
    assert abs(res["CL"]) < 1e-4 and abs(res["CS"]) < 1e-4

    ### The pressure force does not depend on the shear side.
    cp = torch.arange(n, dtype=torch.float32)
    on_body = _coefficients(surface, cp, torch.zeros(n, 3))
    on_fluid = _coefficients(surface, cp, torch.zeros(n, 3), wall_shear_acts_on="fluid")
    assert on_fluid == on_body


def test_inward_normals_declared_give_the_outward_result():
    """A surface wound inward integrates like its outward twin once declared."""
    outward = _closed_tetrahedron()
    ### Swapping two vertices of every face reverses the winding.
    inward = Mesh(points=outward.points, cells=outward.cells[:, [0, 2, 1]])
    n = outward.n_cells
    cp = torch.arange(1, n + 1, dtype=torch.float32)
    cf = torch.tensor([[2.0, -1.0, 0.5]]).repeat(n, 1)
    reference = _coefficients(outward, cp, cf)
    declared = _coefficients(inward, cp, cf, surface_normals_point="inward")
    undeclared = _coefficients(inward, cp, cf)
    friction = _coefficients(outward, torch.zeros(n), cf)
    ### This pins the sign of the pressure force itself: for Cp = [1, 2, 3, 4]
    ### on this tetrahedron, -sum(Cp n A) = (-8, -4, 0), and the side axis is +y.
    assert reference["CD"] - friction["CD"] == pytest.approx(-8.0, abs=1e-4)
    assert reference["CS"] - friction["CS"] == pytest.approx(-4.0, abs=1e-4)
    assert reference["CL"] - friction["CL"] == pytest.approx(0.0, abs=1e-4)
    for name in COEFFICIENT_NAMES:
        assert declared[name] == pytest.approx(reference[name], abs=1e-4)
        pressure = reference[name] - friction[name]
        assert undeclared[name] == pytest.approx(friction[name] - pressure, abs=1e-4)


@pytest.mark.parametrize(
    ("flow", "drag_lift_side"),
    [
        ([1.0, 0.0, 0.0], [[1.0, 0, 0], [0, 0, 1], [0, 1, 0]]),
        ### A frame that is not its own transpose, so it pins the projection.
        (
            [2.0, 0.0, 1.0],
            [[2 / 5**0.5, 0, 1 / 5**0.5], [-1 / 5**0.5, 0, 2 / 5**0.5], [0, 1, 0]],
        ),
    ],
)
def test_uniform_traction_moment_about_offset_center(flow, drag_lift_side):
    """Uniform traction t and an offset center x_ref give M = A t x x_ref.

    The tetrahedron's area-weighted centroid is the origin, so the moment of a
    uniform traction is ``-x_ref x (A t)``. Generic ``t`` and ``x_ref`` give
    distinct components, which pins the cross-product order, the center
    subtraction, and the roll, pitch and yaw axes at once.
    """
    surface = _closed_tetrahedron()
    n = surface.n_cells
    area = float(surface.cell_areas.sum())
    t = torch.tensor([2.0, -1.0, 0.5])
    center = torch.tensor([0.3, 1.0, -0.7])
    res = _coefficients(
        surface,
        torch.zeros(n),
        t.repeat(n, 1),
        flow_direction=torch.tensor(flow),
        moment_center=center,
    )
    force = area * t
    moment = torch.linalg.cross(force, center)
    ### Up is z. Roll, pitch and yaw are about the drag, side and lift axes.
    drag, lift, side = torch.tensor(drag_lift_side)
    projected = [force @ drag, force @ lift, force @ side]
    projected += [moment @ drag, moment @ side, moment @ lift]
    expected = dict(zip(COEFFICIENT_NAMES, projected))
    for name in COEFFICIENT_NAMES:
        assert res[name] == pytest.approx(float(expected[name]), abs=1e-4), name


def test_reference_area_and_length_scale_the_coefficients():
    """Forces scale as 1 / A_ref and moments as 1 / (A_ref L_ref)."""
    torch.manual_seed(0)
    surface = _closed_tetrahedron()
    cp, cf = torch.randn(surface.n_cells), torch.randn(surface.n_cells, 3)
    center = torch.tensor([0.4, -1.1, 0.7])
    base = _coefficients(surface, cp, cf, moment_center=center)
    scaled = _coefficients(
        surface,
        cp,
        cf,
        moment_center=center,
        reference_area=4.0,
        reference_length=2.0,
    )
    for name in COEFFICIENT_NAMES:
        factor = 4.0 if name in ("CD", "CL", "CS") else 8.0
        assert scaled[name] == pytest.approx(base[name] / factor, rel=1e-5, abs=1e-7)


def test_subsampled_surface_with_effective_measures_recovers_full_drag():
    """Effective measures make the integral over kept cells estimate the full one."""
    full = _closed_tetrahedron()
    kept = torch.tensor([0, 1])
    unweighted = full.slice_cells(kept)
    weighted = full.slice_cells(kept)
    scale_measures(weighted, full.n_cells / weighted.n_cells)
    cp = torch.zeros(len(kept))
    cf = torch.tensor([[2.0, 0.0, 0.0]]).repeat(len(kept), 1)
    ### Equal face areas: two of four cells weighted by 4/2 give the full value.
    expected = 2.0 * float(full.cell_areas.sum())
    assert _coefficients(weighted, cp, cf)["CD"] == pytest.approx(expected, abs=1e-3)
    assert _coefficients(unweighted, cp, cf)["CD"] == pytest.approx(
        expected / 2, abs=1e-3
    )


def test_rejects_non_surfaces_and_misspelled_conventions():
    """Only triangulated 3-D surfaces and the named conventions are accepted."""
    surface = _closed_tetrahedron()
    n = surface.n_cells
    cp, cf = torch.zeros(n), torch.zeros(n, 3)
    for key, bad in (("wall_shear_acts_on", "wall"), ("surface_normals_point", "in")):
        with pytest.raises(ValueError, match=key):
            _coefficients(surface, cp, cf, **{key: bad})
    curve = Mesh(
        points=torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
        cells=torch.tensor([[0, 1], [1, 2]]),
    )
    with pytest.raises(ValueError, match="3-D"):
        _coefficients(curve, torch.zeros(2), torch.zeros(2, 3))


def test_rejects_point_data_and_a_flat_shear():
    """Inputs need one row per cell, so a flat Cf of 3 * n_cells values fails too."""
    square = Mesh(
        points=torch.tensor([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]),
        cells=torch.tensor([[0, 1, 2], [0, 2, 3]]),
    )  # 2 cells, 4 points
    for cp, cf in (
        (torch.zeros(2), torch.ones(4, 3)),  # Cf at the points
        (torch.zeros(4), torch.ones(2, 3)),  # Cp at the points
        (torch.zeros(2), torch.ones(6)),  # flat Cf
    ):
        with pytest.raises(ValueError, match="n_cells=2"):
            _coefficients(square, cp, cf)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan])
@pytest.mark.parametrize("key", ["reference_area", "reference_length"])
def test_rejects_a_reference_that_is_not_positive(key, bad):
    """A zero, negative or NaN reference raises, where it would give inf or NaN."""
    surface = _closed_tetrahedron()
    n = surface.n_cells
    with pytest.raises(ValueError, match=f"{key} must be positive"):
        _coefficients(surface, torch.zeros(n), torch.zeros(n, 3), **{key: bad})


def test_conventions_are_required():
    """Each caller states its normal orientation and shear side."""
    surface = _closed_tetrahedron()
    n = surface.n_cells
    conventions = {"surface_normals_point": "outward", "wall_shear_acts_on": "body"}
    common = {k: v for k, v in _COMMON.items() if k not in conventions}
    for missing in conventions:
        given = dict(conventions)
        del given[missing]
        with pytest.raises(TypeError, match=missing):
            surface_force_moment_coefficients(
                surface, torch.zeros(n), torch.zeros(n, 3), **common, **given
            )


def test_a_nan_cell_makes_every_coefficient_nan():
    """A missing value is not left out of the integral, which would bias it."""
    surface = _closed_tetrahedron()
    cp = torch.tensor([0.0, float("nan"), 0.0, 0.0])
    res = _coefficients(surface, cp, torch.ones(4, 3))
    assert all(math.isnan(value) for value in res.values())


def test_drag_lift_side_axes_orthonormal_and_right_handed():
    """The axes are unit, orthogonal, with drag along the flow and side = lift x drag."""
    frame = _drag_lift_side_axes(
        torch.tensor([2.0, 0.0, 1.0]), torch.tensor([0.0, 0.0, 3.0])
    )
    drag, lift, side = frame
    torch.testing.assert_close(frame @ frame.T, torch.eye(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(drag, torch.tensor([2.0, 0.0, 1.0]) / 5**0.5)
    torch.testing.assert_close(side, torch.tensor([0.0, 1.0, 0.0]))
    assert lift[2] > 0


### An axis-aligned flow pins the surrogate to the world axis least aligned
### with it. A flow tied on every axis would pick the same one either way.
@pytest.mark.parametrize("flow", [[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
def test_drag_lift_side_axes_up_parallel_to_flow(flow):
    """Up parallel to the flow still yields an orthonormal frame, so the
    fallback lift axis is orthogonalized against the flow."""
    flow = torch.tensor(flow)
    frame = _drag_lift_side_axes(flow, flow)
    torch.testing.assert_close(frame @ frame.T, torch.eye(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(frame[0], flow / flow.norm())


def test_drag_lift_side_axes_of_small_vectors():
    """The axes do not depend on the magnitude of the flow and up vectors."""
    for scale in (1e-12, 1.0, 1e12):
        frame = _drag_lift_side_axes(
            scale * torch.tensor([3.0, 0.0, 4.0]), scale * torch.tensor([0.0, 0.0, 1.0])
        )
        torch.testing.assert_close(frame @ frame.T, torch.eye(3), atol=1e-6, rtol=0)
        torch.testing.assert_close(frame[0], torch.tensor([0.6, 0.0, 0.8]))


def test_no_host_sync():
    """The function runs on the meta device, which fails on any read of a value."""
    tet = _closed_tetrahedron()
    surface = Mesh(points=tet.points.to("meta"), cells=tet.cells.to("meta"))
    zeros = {
        k: torch.zeros(3, device="meta") for k in ("flow_direction", "up_direction")
    }
    result = surface_force_moment_coefficients(
        surface,
        torch.zeros(4, device="meta"),
        torch.zeros(4, 3, device="meta"),
        **{**_COMMON, **zeros, "moment_center": torch.zeros(3, device="meta")},
    )
    assert all(value.device.type == "meta" for value in result.values())


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required to detect synchronizations"
)
def test_no_cuda_sync():
    """No CUDA synchronization, also while the mesh computes its geometry.

    The meta device catches reads of values, not blocking copies to the device.
    """
    tet = _closed_tetrahedron()
    common = {k: v.cuda() if torch.is_tensor(v) else v for k, v in _COMMON.items()}
    cp, cf = torch.ones(4, device="cuda"), torch.ones(4, 3, device="cuda")
    fresh = [Mesh(points=tet.points.cuda(), cells=tet.cells.cuda()) for _ in range(2)]
    surface_force_moment_coefficients(fresh[0], cp, cf, **common)  # load the kernels
    torch.cuda.synchronize()
    with _cuda_sync_budget(0):
        surface_force_moment_coefficients(fresh[1], cp, cf, **common)


@pytest.mark.parametrize(
    "dtype, compute_dtype",
    [
        (torch.float64, torch.float64),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
    ],
)
def test_computes_in_the_surface_dtype_or_float32(dtype, compute_dtype):
    """A float64 surface gives float64 coefficients, from float32 inputs too.

    A half-precision surface computes in float32, so its geometry and sums do
    not round in half precision, even with its areas already cached. The
    tetrahedron's vertices are exact in both.
    """
    tet = _closed_tetrahedron()
    surface = Mesh(points=tet.points.to(dtype), cells=tet.cells)
    _ = surface.cell_areas  # cached in the surface's dtype
    cf = torch.tensor([[2.0, 0.0, 0.0]]).repeat(surface.n_cells, 1)
    result = surface_force_moment_coefficients(
        surface, torch.zeros(surface.n_cells), cf, **_COMMON
    )
    assert all(value.dtype == compute_dtype for value in result.values())
    expected = (
        2.0 * Mesh(points=tet.points.to(compute_dtype), cells=tet.cells).cell_areas
    )
    torch.testing.assert_close(result["CD"], expected.sum())
    assert surface.points.dtype == dtype  # the caller's mesh is not cast
