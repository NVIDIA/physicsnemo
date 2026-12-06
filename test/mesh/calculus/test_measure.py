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

"""Effective cell measures, composable sampling corrections, and integration."""

import math

import pytest
import torch

from physicsnemo.mesh import Mesh
from physicsnemo.mesh.calculus import integrate_moment
from physicsnemo.mesh.calculus.measure import (
    EFFECTIVE_MEASURE_KEY,
    cell_measures,
    point_measures,
    scale_measures,
    set_cell_measures,
    set_point_measures,
)
from physicsnemo.mesh.primitives.basic import two_triangles_2d
from physicsnemo.mesh.transformations.geometric import rotation_matrix


def make_triangle_strip(n_cells: int, widths: torch.Tensor | None = None) -> Mesh:
    """Planar 3D mesh of *n_cells* disjoint right triangles with known areas.

    Triangle ``i`` has vertices ``(x_i, 0, 0)``, ``(x_i + w_i, 0, 0)``,
    ``(x_i, 1, 0)`` and area ``w_i / 2``.  Vertices are not shared, so cell
    slicing keeps the area bookkeeping trivial.
    """
    if widths is None:
        widths = torch.ones(n_cells)
    x0 = torch.cat([torch.zeros(1), torch.cumsum(widths, dim=0)[:-1]])
    pts = []
    for i in range(n_cells):
        pts += [
            [float(x0[i]), 0.0, 0.0],
            [float(x0[i] + widths[i]), 0.0, 0.0],
            [float(x0[i]), 1.0, 0.0],
        ]
    return Mesh(
        points=torch.tensor(pts),
        cells=torch.arange(3 * n_cells).reshape(n_cells, 3),
    )


class TestSamplingWeights:
    def test_defaults_to_ones(self):
        mesh = two_triangles_2d.load()
        w = cell_measures(mesh)
        assert w.shape == (mesh.n_cells,)
        torch.testing.assert_close(w, mesh.cell_areas)
        ### The fallback must not materialize the reserved key.
        assert EFFECTIVE_MEASURE_KEY not in mesh.cell_data.keys()
        ### And the effective measure is exactly the geometric one.
        torch.testing.assert_close(cell_measures(mesh), mesh.cell_areas)

    def test_compose_roundtrip_via_reserved_key(self):
        mesh = two_triangles_2d.load()
        scale_measures(mesh, torch.tensor([2.0, 3.0]))
        assert EFFECTIVE_MEASURE_KEY in mesh.cell_data.keys()
        torch.testing.assert_close(
            cell_measures(mesh), mesh.cell_areas * torch.tensor([2.0, 3.0])
        )
        ### Stages compose multiplicatively.
        scale_measures(mesh, 10.0)
        torch.testing.assert_close(
            cell_measures(mesh), mesh.cell_areas * torch.tensor([20.0, 30.0])
        )

    def test_storage_rejects_wrong_shape(self):
        ### cell_data's batch dimension rejects a wrong leading dimension.
        mesh = two_triangles_2d.load()
        with pytest.raises(RuntimeError):
            mesh.cell_data[EFFECTIVE_MEASURE_KEY] = torch.ones(mesh.n_cells + 1)

    def test_reserved_field_rejects_trailing_singleton_dimension(self):
        ### TensorDict accepts vector-valued cell data, so the reserved
        ### scalar field must enforce its own exact shape.
        mesh = two_triangles_2d.load()
        mesh.cell_data[EFFECTIVE_MEASURE_KEY] = torch.ones(mesh.n_cells, 1)

        with pytest.raises(ValueError, match="one scalar per cell"):
            cell_measures(mesh)

    def test_compose_rejects_non_scalar_broadcast_shape(self):
        mesh = two_triangles_2d.load()
        with pytest.raises(ValueError, match="scalar or have shape"):
            scale_measures(mesh, torch.ones(mesh.n_cells, 1))

    def test_weights_survive_slice_cells(self):
        mesh = make_triangle_strip(6)
        scale_measures(mesh, torch.arange(1.0, 7.0))
        sliced = mesh.slice_cells(torch.tensor([1, 4]))
        torch.testing.assert_close(
            cell_measures(sliced), sliced.cell_areas * torch.tensor([2.0, 5.0])
        )

    def test_compiled_lookup_ignores_the_cell_data_key_order(self):
        """The effective measure read under torch.compile must not guard on the
        order of the cell_data keys: datasets add it at different stages."""

        def mesh_with(order: list[str]) -> Mesh:
            mesh = make_triangle_strip(4)
            for key in order:
                mesh.cell_data[key] = torch.arange(1.0, 5.0)
            return mesh

        torch._dynamo.reset()
        compiled = torch.compile(cell_measures, backend="eager", fullgraph=True)
        for i, order in enumerate(
            [["bc", EFFECTIVE_MEASURE_KEY], [EFFECTIVE_MEASURE_KEY, "bc"]]
        ):
            with torch._dynamo.config.patch(error_on_recompile=i > 0):
                torch.testing.assert_close(
                    compiled(mesh_with(order)), torch.arange(1.0, 5.0)
                )

    def test_set_cell_measures_copies_cached_areas(self):
        ### Storing the fallback measure must not alias the cached cell areas.
        mesh = two_triangles_2d.load()
        set_cell_measures(mesh, cell_measures(mesh))
        stored = mesh.cell_data[EFFECTIVE_MEASURE_KEY]
        areas = mesh.cell_areas.clone()
        assert stored is not mesh.cell_areas
        assert torch.equal(stored, areas)
        stored.mul_(2.0)
        assert torch.equal(mesh.cell_areas, areas)
        ### Any other tensor is stored by reference.
        values = torch.ones(mesh.n_cells)
        set_cell_measures(mesh, values)
        assert mesh.cell_data[EFFECTIVE_MEASURE_KEY] is values

    def test_measure_from_cached_areas_does_not_recompile(self):
        ### A compiled reader must not guard on the measure aliasing the cache.
        def make(aliased: bool) -> Mesh:
            mesh = make_triangle_strip(4)
            measure = cell_measures(mesh)
            set_cell_measures(mesh, measure if aliased else measure.clone())
            return mesh

        torch._dynamo.reset()
        compiled = torch.compile(
            lambda mesh: cell_measures(mesh.to(torch.float64)).sum(),
            backend="eager",
            dynamic=True,
        )
        with torch._dynamo.config.patch(error_on_recompile=True):
            for aliased in (True, False):
                mesh = make(aliased)
                torch.testing.assert_close(
                    compiled(mesh), cell_measures(mesh).double().sum()
                )


class TestWeightedIntegration:
    def test_integrate_cell_data_uses_effective_measure(self):
        mesh = make_triangle_strip(4)
        mesh.cell_data["f"] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        unweighted = mesh.integrate("f")
        scale_measures(mesh, torch.full((4,), 2.5))
        torch.testing.assert_close(mesh.integrate("f"), unweighted * 2.5)

    def test_integrate_point_data_uses_effective_measure(self):
        mesh = make_triangle_strip(3)
        mesh.point_data["T"] = torch.randn(mesh.n_points)
        unweighted = mesh.integrate("T", data_source="points")
        scale_measures(mesh, torch.full((3,), 4.0))
        torch.testing.assert_close(
            mesh.integrate("T", data_source="points"), unweighted * 4.0
        )

    def test_integrate_flux_uses_effective_measure(self):
        mesh = make_triangle_strip(3)  # planar, normals +/- z
        mesh.cell_data["v"] = torch.randn(3, 3)
        unweighted = mesh.integrate_flux("v")
        scale_measures(mesh, torch.full((3,), 3.0))
        torch.testing.assert_close(mesh.integrate_flux("v"), unweighted * 3.0)

    def test_integrate_moment_uses_effective_measure(self):
        mesh = make_triangle_strip(4)
        left = torch.randn(4, 2)
        right = torch.randn(4, 3)
        unweighted = integrate_moment(mesh, left, right)
        scale_measures(mesh, torch.full((4,), 2.0))
        torch.testing.assert_close(
            integrate_moment(mesh, left, right), unweighted * 2.0
        )
        ### Mesh method forwards to the same weighted implementation.
        torch.testing.assert_close(mesh.integrate_moment(left, right), unweighted * 2.0)

    def test_no_weights_matches_geometric_measure(self):
        """Meshes without weights integrate against the bare geometric areas."""
        mesh = make_triangle_strip(5, widths=torch.rand(5) + 0.5)
        mesh.cell_data["f"] = torch.randn(5)
        expected = (mesh.cell_data["f"] * mesh.cell_areas).sum()
        torch.testing.assert_close(mesh.integrate("f"), expected)

    def test_ht_subsample_integral_unbiased_over_all_starts(self):
        """Mean over all cyclic-block subsamples equals the full integral."""
        n, k = 11, 4
        mesh = make_triangle_strip(n, widths=torch.rand(n) + 0.5)
        mesh.cell_data["f"] = torch.randn(n)
        full = mesh.integrate("f").to(torch.float64)

        estimates = []
        for start in range(n):
            idx = torch.arange(start, start + k) % n
            sub = mesh.slice_cells(idx)
            scale_measures(sub, torch.full((k,), n / k))
            estimates.append(sub.integrate("f").to(torch.float64))
        torch.testing.assert_close(
            torch.stack(estimates).mean(), full, rtol=1e-5, atol=1e-6
        )


class TestWeightsUnderTransforms:
    def test_weights_invariant_under_rigid_and_scaling_transforms(self):
        """Dimensionless weights ride along; the effective measure tracks
        geometry through rotation/translation (invariant) and scaling
        (quadratic in the factor)."""
        n = 5
        mesh = make_triangle_strip(n, widths=torch.rand(n) + 0.5)
        mesh.cell_data["f"] = torch.ones(n)
        scale_measures(mesh, torch.full((n,), 2.0))
        base_integral = mesh.integrate("f")

        moved = (
            mesh.rotate(math.pi / 3, axis="z", transform_cell_data=True)
            .translate(torch.tensor([1.0, -2.0, 0.5]))
            .scale(1.0 / 5.0, transform_cell_data=True)
        )

        torch.testing.assert_close(cell_measures(moved), moved.cell_areas * 2.0)
        torch.testing.assert_close(
            moved.integrate("f"), base_integral / 25.0, rtol=1e-5, atol=1e-7
        )

    @staticmethod
    def _with_zero_area_cell(device) -> Mesh:
        """A proper triangle and a collinear one, both with explicit measures."""
        mesh = Mesh(
            points=torch.tensor(
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 0.0]], device=device
            ),
            cells=torch.tensor([[0, 1, 2], [0, 1, 3]], device=device),
        )
        set_cell_measures(mesh, torch.tensor([0.5, 1e-3], device=device))
        return mesh

    @pytest.mark.parametrize(
        "move, factor",
        [
            (lambda m: m.scale(2.0), 4.0),
            (lambda m: m.scale([-2.0, 2.0], center=[1.0, 1.0]), 4.0),
            (lambda m: m.rotate(math.pi / 3), 1.0),
            (
                lambda m: m.transform(
                    3.0
                    * rotation_matrix(0.7, None, 2, m.points.device, m.points.dtype),
                    assume_similarity=True,
                ),
                9.0,
            ),
            (
                lambda m: m.transform(
                    rotation_matrix(0.7, None, 2, m.points.device, m.points.dtype)
                ),
                1.0,
            ),
            (lambda m: m.scale(torch.tensor([2.0, 2.0], device=m.points.device)), 4.0),
        ],
        ids=[
            "scale",
            "reflect_about_center",
            "rotate",
            "similarity",
            "tested_rotation",
            "tested_vector_scale",
        ],
    )
    def test_similarities_scale_measures_of_zero_area_cells(self, move, factor, device):
        """A similarity scales every measure alike, with no area to divide by."""
        mesh = self._with_zero_area_cell(device)
        assert mesh.cell_areas[1] == 0

        torch.testing.assert_close(
            cell_measures(move(mesh)),
            torch.tensor([0.5, 1e-3], device=device) * factor,
        )

    def test_similarity_scales_point_lengths_by_a_large_finite_factor(self, device):
        """Point measures of length take the same factor, where squaring the
        matrix overflowed float32 to infinity."""
        points = Mesh(points=torch.tensor([[0.0, 0.0], [1e-10, 0.0]], device=device))
        set_point_measures(points, torch.ones(2, device=device), dimension=1)
        torch.testing.assert_close(
            point_measures(points.scale(1e20)), torch.full((2,), 1e20, device=device)
        )

    @pytest.mark.parametrize("assume_similarity", [None, True])
    def test_a_trainable_matrix_keeps_the_geometric_gradient(
        self, assume_similarity, device
    ):
        """A proper cell takes the area ratio even under a similarity, which a
        trainable matrix need not stay: at the identity an xy-plane triangle's
        measure moves with the x and y scales only."""
        mesh = Mesh(
            points=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=device
            ),
            cells=torch.tensor([[0, 1, 2]], device=device),
        )
        set_cell_measures(mesh, torch.tensor([0.5], device=device))
        matrix = torch.eye(3, device=device, requires_grad=True)
        moved = mesh.transform(matrix, assume_similarity=assume_similarity)
        cell_measures(moved).sum().backward()
        torch.testing.assert_close(
            matrix.grad.diagonal(), torch.tensor([0.5, 0.5, 0.0], device=device)
        )

    def test_similarity_measures_have_a_finite_gradient_at_zero_scale(self, device):
        """A triangle's measure under ``scale(s)`` is ``s**2`` times its own,
        so its derivative at ``s = 0`` is 0, not NaN."""
        mesh = self._with_zero_area_cell(device)
        s = torch.zeros((), device=device, requires_grad=True)
        cell_measures(mesh.scale(s, assume_invertible=False)).sum().backward()
        assert s.grad is not None
        assert torch.equal(s.grad, torch.zeros((), device=device))

    def test_edges_have_a_zero_gradient_at_zero_scale(self, device):
        """An edge's measure under ``scale(s)`` is ``|s|`` times its own; at
        ``s = 0`` its gradient is 0, as the area ratio gave, not NaN."""
        edge = Mesh(
            points=torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=device),
            cells=torch.tensor([[0, 1]], device=device),
        )
        set_cell_measures(edge, torch.ones(1, device=device))
        s = torch.zeros((), device=device, requires_grad=True)
        cell_measures(edge.scale(s, assume_invertible=False)).sum().backward()
        assert torch.equal(s.grad, torch.zeros((), device=device))

    @pytest.mark.parametrize(
        "move",
        [
            lambda m: m.scale(2.0),
            lambda m: m.transform(torch.eye(0, device=m.points.device)),
        ],
        ids=["scale", "transform"],
    )
    def test_zero_spatial_dimensions_keep_measures(self, move, device):
        """With no coordinates to move, cell measures stay as they are."""
        mesh = Mesh(
            points=torch.zeros(3, 0, device=device),
            cells=torch.arange(3, device=device)[:, None],
        )
        set_cell_measures(mesh, torch.tensor([1.0, 2.0, 3.0], device=device))
        assert torch.equal(cell_measures(move(mesh)), cell_measures(mesh))

    @pytest.mark.cuda
    @pytest.mark.parametrize("device", ["cuda"])
    @pytest.mark.parametrize("op", ["rotate", "transform"])
    def test_3d_rotations_keep_float32_measures_with_tf32(self, op, device):
        """Regression: with TF32 allowed, the factor's ``M.T @ M`` moved measures
        by up to 5e-4, and the similarity test rejected most float32
        rotations, so ``transform`` raised on the zero-area cell."""
        torch.set_float32_matmul_precision("high")
        mesh = Mesh(
            points=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]],
                device=device,
            ),
            cells=torch.tensor([[0, 1, 2], [0, 1, 3]], device=device),
        )
        measures = torch.tensor([0.5, 1e-3], device=device)
        set_cell_measures(mesh, measures)
        generator = torch.Generator().manual_seed(0)
        for _ in range(100):
            axis = torch.randn(3, generator=generator).tolist()
            angle = float(torch.rand((), generator=generator)) * 2 * math.pi
            if op == "rotate":
                moved = mesh.rotate(angle, axis=axis)
            else:
                matrix = rotation_matrix(
                    angle, axis, 3, mesh.points.device, torch.float32
                )
                moved = mesh.transform(matrix)
            torch.testing.assert_close(
                cell_measures(moved),
                measures,
                rtol=16 * torch.finfo(torch.float32).eps,
                atol=0,
            )

    def test_compiled_scale_keeps_measures_of_zero_area_cells(self, device):
        """Traced code agrees with eager code instead of zeroing the measure."""
        mesh = self._with_zero_area_cell(device)
        compiled = torch.compile(
            lambda m: cell_measures(m.scale(2.0)), backend="eager", fullgraph=True
        )
        assert torch.equal(compiled(mesh), cell_measures(mesh.scale(2.0)))
        assert torch.equal(compiled(mesh), torch.tensor([2.0, 4e-3], device=device))

    def test_compiled_default_flag_agrees_with_eager(self, device):
        """Under the default flag, traced code tests for a similarity on the
        device, so it scales a zero-area cell as eager code does. For another
        map, eager code raises and traced code gives that cell NaN."""
        mesh = self._with_zero_area_cell(device)
        rotation = 3.0 * rotation_matrix(
            0.7, None, 2, mesh.points.device, torch.float32
        )
        shear = torch.tensor([[1.0, 0.5], [0.0, 1.0]], device=device)

        def move(m: Mesh, matrix: torch.Tensor) -> torch.Tensor:
            return cell_measures(m.transform(matrix, assume_invertible=True))

        compiled = torch.compile(move, backend="eager", fullgraph=True)
        assert torch.equal(compiled(mesh, rotation), move(mesh, rotation))
        torch.testing.assert_close(
            compiled(mesh, rotation), torch.tensor([4.5, 9e-3], device=device)
        )
        with pytest.raises(ValueError, match="zero-measure cell"):
            move(mesh, shear)
        torch.testing.assert_close(
            compiled(mesh, shear),
            torch.tensor([0.5, torch.nan], device=device),
            equal_nan=True,
        )
        ### A zero measure stays zero under any map, as on ``main``.
        set_cell_measures(mesh, torch.tensor([0.5, 0.0], device=device))
        expected = torch.tensor([0.5, 0.0], device=device)
        torch.testing.assert_close(move(mesh, shear), expected)
        torch.testing.assert_close(compiled(mesh, shear), expected)

    @staticmethod
    def _flip(mesh: Mesh, order: tuple[int, ...] = (0, 2, 1)) -> Mesh:
        return mesh.with_cells(mesh.cells[:, list(order)])

    def test_winding_flip_keeps_subsampled_measures_and_areas_bitwise(self, device):
        """A reordered row is the same simplex: its measure and area are kept."""
        g = torch.Generator().manual_seed(0)
        mesh = Mesh(
            points=torch.rand(60, 3, generator=g).to(device),
            cells=torch.randperm(60, generator=g).reshape(20, 3).to(device),
        )
        sub = mesh.slice_cells(torch.arange(0, 20, 2, device=device))
        scale_measures(sub, 2.0)

        flipped = self._flip(sub)

        assert torch.equal(cell_measures(flipped), cell_measures(sub))
        assert torch.equal(flipped._cache["cell", "areas"], sub.cell_areas)

    @pytest.mark.parametrize("order", [[0, 2, 1], [1, 2, 0]], ids=["flip", "cyclic"])
    def test_reordering_a_zero_area_cell_keeps_its_measure(self, order, device):
        mesh = Mesh(
            points=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], device=device
            ),
            cells=torch.tensor([[0, 1, 2]], device=device),
        )
        set_cell_measures(mesh, torch.tensor([1.5], device=device))

        reordered = self._flip(mesh, order)

        assert torch.equal(cell_measures(reordered), torch.tensor([1.5], device=device))

    def test_winding_flip_of_slivers_keeps_measures_bitwise(self, device):
        """Float32 areas of slivers depend on the vertex order; measures do not."""
        g = torch.Generator().manual_seed(0)
        base = torch.rand(200, 1, 3, generator=g)
        direction = torch.rand(200, 1, 3, generator=g)
        offsets = torch.tensor([0.0, 1.0, 2.0])[:, None] + 1e-4 * torch.rand(
            200, 3, 1, generator=g
        )
        mesh = Mesh(
            points=(base + offsets * direction).reshape(-1, 3).to(device),
            cells=torch.arange(600, device=device).reshape(200, 3),
        )
        set_cell_measures(mesh, mesh.cell_areas * 3.0)
        flipped_cells = mesh.cells[:, [0, 2, 1]]
        assert not torch.equal(
            Mesh(points=mesh.points, cells=flipped_cells).cell_areas, mesh.cell_areas
        )

        flipped = mesh.with_cells(flipped_cells)

        assert torch.equal(cell_measures(flipped), cell_measures(mesh))
        assert torch.equal(flipped._cache["cell", "areas"], mesh.cell_areas)

    def test_changed_vertex_sets_still_follow_the_area_ratio(self, device):
        mesh = Mesh(
            points=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]],
                device=device,
            ),
            cells=torch.tensor([[0, 1, 2], [0, 2, 1]], device=device),
        )
        set_cell_measures(mesh, torch.tensor([3.0, 5.0], device=device))

        updated = mesh.with_cells(torch.tensor([[0, 2, 1], [0, 3, 1]], device=device))

        assert torch.equal(
            cell_measures(updated), torch.tensor([3.0, 10.0], device=device)
        )

    def test_changed_vertex_set_of_a_zero_area_cell_raises(self, device):
        mesh = Mesh(
            points=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                device=device,
            ),
            cells=torch.tensor([[0, 1, 2], [0, 1, 3]], device=device),
        )
        set_cell_measures(mesh, torch.tensor([1.0, 1.0], device=device))

        with pytest.raises(ValueError, match="zero-measure cell"):
            mesh.with_cells(torch.tensor([[0, 1, 3], [0, 3, 1]], device=device))
