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

"""HiLift's symmetry plane: ``root_outline`` and ``symmetry_plane`` build it,
``tools/build_symmetry_plane.py`` writes it into each case once, and the
reader loads it beside the wing."""

import sys
from pathlib import Path

import pytest
import torch
from domain_transforms import (
    AddHemisphereBoundaries,
    far_field_hemisphere,
    root_outline,
    symmetry_plane,
)
from merge_global_data import MeshReaderWithGlobalData
from omegaconf import OmegaConf

from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.primitives.surfaces import sphere_icosahedral

_RECIPE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_RECIPE_ROOT / "tools"))
import build_symmetry_plane  # noqa: E402

#: Two roots on y = 0: (x, z, radius, points around).
ROOTS = [(0.0, 0.0, 100.0, 24), (400.0, 50.0, 60.0, 16)]


def _dome(x: float, z: float, radius: float, n: int) -> Mesh:
    """A dome over y >= 0, closed except at its root loop of n points on y = 0."""
    m = far_field_hemisphere(radius, n, 6)
    return Mesh(points=m.points + torch.tensor([x, 0.0, z]), cells=m.cells)


def _wing(roots=ROOTS) -> Mesh:
    return Mesh.merge([_dome(*r) for r in roots])


def _edges(mesh: Mesh) -> set[frozenset[tuple[float, ...]]]:
    """A mesh's edges, each as the pair of its end points' coordinates."""
    c = mesh.cells
    pairs = torch.cat([c[:, [i, (i + 1) % c.shape[1]]] for i in range(c.shape[1])])
    return {frozenset(map(tuple, mesh.points[p].tolist())) for p in pairs}


def _loop_area(loop: Mesh, x: float, z: float) -> float:
    """The area in (x, z) of a convex loop about (x, z), in float64."""
    p = loop.points.double()[:, [0, 2]] - torch.tensor([x, z]).double()
    p = p[torch.atan2(p[:, 1], p[:, 0]).argsort()]
    q = p.roll(-1, dims=0)
    return 0.5 * float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())


def test_root_outline_finds_each_root_loop():
    """One loop per root, of its points on y = 0 and its edges there; a
    duplicated root triangle changes nothing."""
    for roots in (ROOTS[:1], ROOTS):
        wing = _wing(roots)
        outline = root_outline(wing)
        assert outline.n_cells == outline.n_points == sum(r[3] for r in roots)
        assert bool((outline.points[:, 1] == 0).all())
        on_plane = {e for e in _edges(wing) if all(p[1] == 0 for p in e)}
        assert _edges(outline) == on_plane
    root_cell = wing.cells[(wing.points[wing.cells][..., 1] == 0).sum(dim=1) == 2][0]
    doubled = Mesh(
        points=wing.points, cells=torch.cat([wing.cells, root_cell.flip(0)[None]])
    )
    assert _edges(root_outline(doubled)) == _edges(outline)


def test_root_outline_refuses_a_broken_root():
    """An open root, a T-junction on the plane, and a surface off the plane
    are refused."""
    wing = _wing()
    at_root = (wing.points[wing.cells][..., 1] == 0).sum(dim=1) == 2
    first = int(at_root.nonzero()[0])
    open_root = Mesh(
        points=wing.points,
        cells=torch.cat([wing.cells[:first], wing.cells[first + 1 :]]),
    )
    on = (wing.points[:, 1] == 0).nonzero().reshape(-1)
    off = int((wing.points[:, 1] > 0).nonzero()[0])
    t_junction = Mesh(
        points=wing.points,
        cells=torch.cat([wing.cells, torch.tensor([[int(on[0]), int(on[5]), off]])]),
    )
    sphere = sphere_icosahedral.load(subdivisions=1)
    no_root = Mesh(
        points=sphere.points + torch.tensor([0.0, 2.0, 0.0]), cells=sphere.cells
    )
    for broken in (open_root, t_junction, no_root):
        with pytest.raises(ValueError, match="do not form closed loops"):
            root_outline(broken)


def test_symmetry_plane_fits_the_root_and_the_rim():
    """The plane's open edges are exactly the far field's rim and the root's
    loops, it adds no point, its normals point to +y, and its area is the disk
    minus the holes."""
    far_field = far_field_hemisphere(5000.0, 16, 8)
    outline = root_outline(_wing())
    plane = symmetry_plane(far_field, outline)
    rim = far_field.get_boundary_mesh()
    assert _edges(plane.get_boundary_mesh()) == _edges(rim) | _edges(outline)
    assert plane.n_points == 16 + outline.n_points
    assert bool((plane.points[:, 1] == 0).all())
    assert bool((plane.cell_normals[:, 1] > 0).all())
    holes = sum(_loop_area(root_outline(_dome(*r)), r[0], r[1]) for r in ROOTS)
    disk = _loop_area(Mesh(points=rim.points[rim.cells.unique()]), 0.0, 0.0)
    area = float(plane.to(torch.float64).cell_areas.sum())
    assert area == pytest.approx(disk - holes, rel=1e-9)


def test_symmetry_plane_refuses_a_root_outside_the_rim():
    """A root inside the far field's radius but outside its rim polygon is
    refused, and one inside the polygon still builds."""
    far_field = far_field_hemisphere(500.0, theta_resolution=4)
    outside = _wing([(300.0, 300.0, 60.0, 16)])
    assert float(outside.points.norm(dim=1).max()) < 500.0
    with pytest.raises(ValueError, match="16 of the root's 16 points are not"):
        symmetry_plane(far_field, root_outline(outside))
    inside = root_outline(_wing([(150.0, 150.0, 60.0, 16)]))
    assert symmetry_plane(far_field, inside).n_points == 4 + 16


def _store(root: Path, case: str, wing: Mesh) -> Path:
    path = root / case / f"domain_{case}.pdmsh"
    path.parent.mkdir(parents=True)
    DomainMesh(
        interior=Mesh(points=torch.zeros(0, 3)),
        boundaries={"vehicle": wing},
        global_data={"U_inf": torch.tensor([1.0, 0.0, 0.2])},
    ).save(path)
    return path


def test_the_tool_writes_the_plane_and_the_reader_loads_it(tmp_path, capsys):
    """The tool writes `symmetry` beside each wing from the dataset file's far
    field, refuses a broken case by name, keeps what it built unless told to
    overwrite, and the reader loads the plane with `domain_boundaries`. The
    stored DomainMesh reads as before."""
    wing = _wing()
    good = _store(tmp_path, "geo_LHC001_AoA_10", wing)
    at_root = (wing.points[wing.cells][..., 1] == 0).sum(dim=1) == 2
    broken = Mesh(points=wing.points, cells=wing.cells[~at_root])
    _store(tmp_path, "geo_LHC002_AoA_10", broken)
    with pytest.raises(SystemExit, match="1 of 2 cases refused"):
        build_symmetry_plane.main([str(tmp_path)])
    assert "geo_LHC002_AoA_10" in capsys.readouterr().out.split("refused")[1]
    assert not list((tmp_path / "geo_LHC002_AoA_10").glob("*/*/*/symmetry"))

    dataset = OmegaConf.load(_RECIPE_ROOT / "datasets" / "highlift_surface.yaml")
    expected = symmetry_plane(
        far_field_hemisphere(**dataset.domain_hemisphere), root_outline(wing)
    )
    stored = Mesh.load(good / "_tensordict" / "boundaries" / "symmetry")
    assert torch.equal(stored.points, expected.points)
    assert torch.equal(stored.cells, expected.cells)
    assert DomainMesh.load(good).boundary_names == ["vehicle"]

    reader = MeshReaderWithGlobalData(
        path=tmp_path,
        pattern="geo_LHC001*/*.pdmsh/_tensordict/boundaries/vehicle",
        merge_global_data_from="../../global_data",
        domain_boundaries=["symmetry"],
    )
    domain, _ = reader[0]
    assert torch.equal(domain.boundaries["symmetry"].points, expected.points)
    assert torch.equal(domain.interior.points, wing.points)

    (tmp_path / "geo_LHC002_AoA_10").rename(tmp_path / "broken")
    build_symmetry_plane.main([str(tmp_path)])
    assert "kept the existing symmetry" in capsys.readouterr().out
    build_symmetry_plane.main([str(tmp_path), "--overwrite"])
    assert "triangles in" in capsys.readouterr().out
    assert torch.equal(
        Mesh.load(good / "_tensordict" / "boundaries" / "symmetry").cells,
        expected.cells,
    )


def test_an_odd_grid_is_refused_and_keeps_the_plane(tmp_path, monkeypatch):
    """The tool refuses the odd grids that the training transform refuses,
    with the same message, and a refused rebuild keeps the stored plane."""
    case = _store(tmp_path, "geo_LHC001_AoA_10", _wing())
    plane = case / "_tensordict" / "boundaries" / "symmetry"
    build_symmetry_plane.main([str(tmp_path)])
    cells = Mesh.load(plane).cells
    dataset = OmegaConf.load(build_symmetry_plane._DATASET)
    dataset.domain_hemisphere.theta_resolution = 63
    monkeypatch.setattr(OmegaConf, "load", lambda _: dataset)
    with pytest.raises(ValueError, match="theta_resolution must be even, got 63"):
        build_symmetry_plane.main([str(tmp_path), "--overwrite"])
    assert torch.equal(Mesh.load(plane).cells, cells)
    with pytest.raises(ValueError, match="theta_resolution must be even, got 63"):
        AddHemisphereBoundaries(**dataset.domain_hemisphere)


@pytest.mark.parametrize("radius", [0.0, -500.0, float("nan"), float("inf")])
def test_the_far_field_refuses_a_radius_the_transform_refuses(radius):
    """The tool and the training transform share one radius check."""
    with pytest.raises(ValueError, match="radius must be finite and > 0"):
        far_field_hemisphere(radius, theta_resolution=4)
    with pytest.raises(ValueError, match="radius must be finite and > 0"):
        AddHemisphereBoundaries(radius=radius, theta_resolution=4, phi_resolution=2)


def test_the_tool_refuses_an_empty_wing_and_builds_the_next(tmp_path, capsys):
    """An empty wing is refused by name, and the next case gets its plane."""
    empty = Mesh(points=torch.empty(0, 3), cells=torch.empty(0, 3, dtype=torch.long))
    _store(tmp_path, "geo_LHC001_AoA_10", empty)
    good = _store(tmp_path, "geo_LHC002_AoA_10", _wing())
    with pytest.raises(SystemExit, match="1 of 2 cases refused"):
        build_symmetry_plane.main([str(tmp_path)])
    refused = capsys.readouterr().out.split("refused")[1]
    assert "geo_LHC001_AoA_10" in refused and "has no points" in refused
    assert (good / "_tensordict" / "boundaries" / "symmetry").exists()
