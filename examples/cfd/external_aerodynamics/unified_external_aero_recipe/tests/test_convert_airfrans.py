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

"""Round trip of ``tools/convert_airfrans.py`` on a synthetic AirfRANS download."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pv = pytest.importorskip("pyvista")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import convert_airfrans  # noqa: E402

from physicsnemo.mesh import DomainMesh, Mesh  # noqa: E402

### The release's winding (clockwise airfoil, counterclockwise far field) and
### its reverse, which the converter must undo.
CASES = {
    "airFoil2D_SST_31.5_5.0_2.0_4.0_12.0": True,
    "airFoil2D_SST_60.0_-3.0_0.0_0.0_12.0": False,
}
N_FOIL, N_FREE = 40, 24


def _ellipse(n: int, center: float, a: float, b: float) -> np.ndarray:
    """``n`` points counterclockwise on an ellipse, in the release's plane z = 0.5."""
    t = np.arange(n) * 2 * np.pi / n
    return np.stack([center + a * np.cos(t), b * np.sin(t), np.full(n, 0.5)], 1)


def _naca0012_thickness(x: np.ndarray) -> np.ndarray:
    """Half-thickness of a NACA 0012 whose trailing edge closes in a cusp."""
    c = (0.2969, -0.1260, -0.3516, 0.2843, -0.1036)
    return 0.6 * (c[0] * np.sqrt(x) + x * (c[1] + x * (c[2] + x * (c[3] + x * c[4]))))


def _naca0012(n: int) -> np.ndarray:
    """``n`` points counterclockwise on a NACA 0012 from its trailing edge (1, 0)."""
    t = np.arange(n) * 2 * np.pi / n
    x = 0.5 * (1 + np.cos(t))
    y = np.sign(np.sin(t)) * _naca0012_thickness(x)
    return np.stack([x, y, np.full(n, 0.5)], 1)


def _write_curve(path: Path, points: np.ndarray, counterclockwise: bool) -> None:
    """A closed curve as 2-point line cells, with a field the converter drops."""
    n = len(points)
    i = np.arange(n)
    pairs = np.stack([i, (i + 1) % n] if counterclockwise else [(i + 1) % n, i], 1)
    poly = pv.PolyData(points, lines=np.hstack([np.full((n, 1), 2), pairs]).ravel())
    poly.point_data["U"] = np.ones((n, 3))
    poly.save(path)


def _write_case(root: Path, case: str, release_winding: bool, seed: int) -> None:
    """One case folder: an elliptic airfoil, a circular far field, random points."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform([-2.0, -2.0], [3.0, 2.0], size=(400, 2))
    xy = xy[((xy[:, 0] - 0.5) / 0.5) ** 2 + (xy[:, 1] / 0.06) ** 2 > 1.5]
    foil = _ellipse(N_FOIL, 0.5, 0.5, 0.06)
    ### The release's wall nodes are solution points too, at distance zero.
    points = np.concatenate([np.c_[xy, np.full(len(xy), 0.5)], foil[:5]])
    volume = pv.PolyData(points).cast_to_unstructured_grid()
    volume.point_data["U"] = rng.normal(size=(len(points), 3))
    volume.point_data["p"] = rng.normal(size=len(points))
    volume.point_data["nut"] = rng.uniform(size=len(points))
    volume.point_data["implicit_distance"] = -np.ones(len(points))
    (root / case).mkdir()
    volume.save(root / case / f"{case}_internal.vtu")
    _write_curve(root / case / f"{case}_aerofoil.vtp", foil, not release_winding)
    free = _ellipse(N_FREE, 0.5, 20.0, 20.0)
    _write_curve(root / case / f"{case}_freestream.vtp", free, release_winding)


def _closest_on_curve(q: np.ndarray, curve: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Brute-force distance and direction from the curve's closest point."""
    a, b = curve.points.double().numpy()[curve.cells.numpy()].transpose(1, 0, 2)
    ab = b - a
    t = np.clip(((q[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
    closest = a + t[..., None] * ab
    d = np.linalg.norm(q[:, None] - closest, axis=-1)
    j = d.argmin(1)
    offset = q - closest[np.arange(len(q)), j]
    dist = d[np.arange(len(q)), j]
    return dist, offset / np.maximum(dist, 1e-30)[:, None]


@pytest.fixture(scope="module")
def converted(tmp_path_factory) -> Path:
    """A two-case raw tree in the download's layout, converted once."""
    raw = tmp_path_factory.mktemp("airfrans") / "Dataset"
    raw.mkdir()
    for seed, (case, release_winding) in enumerate(CASES.items()):
        _write_case(raw, case, release_winding, seed)
    manifest = {"full_train": [next(iter(CASES))], "full_test": [list(CASES)[1]]}
    (raw / "manifest.json").write_text(json.dumps(manifest))
    out = raw.parent / "converted"
    convert_airfrans.main([str(raw), str(out)])
    return out


def test_a_stopped_save_leaves_no_finished_case(converted, monkeypatch):
    """A save that stops midway leaves only a ``.partial`` folder, so the next
    run converts the case again instead of taking it as finished."""
    import shutil

    case = next(iter(CASES))
    dst = converted / case / f"{case}.pdmsh"
    raw = converted.parent / "Dataset"
    shutil.rmtree(dst)

    def stopped_save(self, path):
        Path(path).mkdir(parents=True)
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(DomainMesh, "save", stopped_save)
        with pytest.raises(OSError, match="disk full"):
            convert_airfrans.main([str(raw), str(converted)])
    assert not dst.exists()
    convert_airfrans.main([str(raw), str(converted)])
    assert dst.is_dir()
    assert not dst.with_name(dst.name + ".partial").exists()


def test_an_output_folder_inside_the_download_is_not_a_case(tmp_path):
    """Only folders holding a case's source files are cases, so a second run
    into an output folder inside the download converts the same cases."""
    raw = tmp_path / "Dataset"
    raw.mkdir()
    case, release_winding = next(iter(CASES.items()))
    _write_case(raw, case, release_winding, 0)
    (raw / "manifest.json").write_text(json.dumps({"full_train": [case]}))
    out = raw / "converted"
    for _ in range(2):
        convert_airfrans.main([str(raw), str(out)])
    assert sorted(p.name for p in out.iterdir()) == sorted([case, "manifest.json"])


def test_distance_at_a_cusped_trailing_edge(tmp_path):
    """Behind a cusp the band's pseudo-normals can give the wrong sign, and
    the closest points leave the plane by roundoff. The distance is still the
    airfoil's, and its direction stays in the plane."""
    path = tmp_path / "foil.vtp"
    _write_curve(path, _naca0012(N_FOIL), counterclockwise=False)
    foil = convert_airfrans.read_curve(path, normals_outward=True)
    rng = np.random.default_rng(0)
    xy = rng.uniform([-0.5, -0.5], [2.5, 0.5], size=(2000, 2))
    in_chord = (xy[:, 0] > 0) & (xy[:, 0] < 1)
    thickness = _naca0012_thickness(np.clip(xy[:, 0], 0, 1))
    xy = xy[~in_chord | (np.abs(xy[:, 1]) > 1.1 * thickness + 1e-3)]
    wake = np.c_[np.linspace(1.001, 2.5, 50), np.zeros(50)]
    q = torch.tensor(np.c_[np.r_[xy, wake], np.zeros(len(xy) + 50)]).float()

    sdf, normals = convert_airfrans.distance_to(foil, q)
    dist, direction = _closest_on_curve(q.double().numpy(), foil)
    np.testing.assert_allclose(sdf.numpy(), dist, atol=1e-6)
    np.testing.assert_allclose(normals.numpy(), direction, atol=1e-3)
    assert torch.equal(normals[:, 2], torch.zeros(len(q)))


def test_manifest_is_written(converted):
    """The split manifest is written beside the converted cases."""
    manifest = json.loads((converted / "manifest.json").read_text())
    assert manifest == {
        "full_train": [next(iter(CASES))],
        "full_test": [list(CASES)[1]],
    }


def test_a_limited_manifest_lists_only_the_converted_cases(converted, tmp_path):
    """With ``--limit``, each split keeps only the cases converted, and a split
    left without any stays as an empty list."""
    raw = converted.parent / "Dataset"
    convert_airfrans.main([str(raw), str(tmp_path), "--limit", "1"])
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest == {"full_train": [next(iter(CASES))], "full_test": []}


def test_a_missing_manifest_fails_before_any_case(tmp_path):
    """A download without ``manifest.json`` fails before it converts a case."""
    raw = tmp_path / "Dataset"
    raw.mkdir()
    case, release_winding = next(iter(CASES.items()))
    _write_case(raw, case, release_winding, 0)
    out = tmp_path / "converted"
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        convert_airfrans.main([str(raw), str(out)])
    assert not out.exists()


@pytest.mark.parametrize("case", CASES)
def test_case_round_trip(converted, case):
    """Each case file holds the release's fields, the airfoil distance, both
    curves wound with the fluid on the left, and the freestream values."""
    d = DomainMesh.load(converted / case / f"{case}.pdmsh")
    raw = pv.read(converted.parent / "Dataset" / case / f"{case}_internal.vtu")
    interior = d.interior
    assert interior.n_cells == 0
    assert torch.equal(interior.points[:, 2], torch.zeros(interior.n_points))
    torch.testing.assert_close(
        interior.points[:, :2], torch.as_tensor(raw.points[:, :2]).float()
    )
    pd = interior.point_data
    assert {k: tuple(v.shape) for k, v in pd.items()} == {
        "velocity": (raw.n_points, 3),
        "pressure": (raw.n_points,),
        "nut": (raw.n_points,),
        "sdf": (raw.n_points,),
        "sdf_normals": (raw.n_points, 3),
    }
    for name, key in (("velocity", "U"), ("pressure", "p"), ("nut", "nut")):
        torch.testing.assert_close(pd[name], torch.as_tensor(raw[key]).float())

    ### The distance and its direction are the airfoil's, not the release's
    ### implicit distance (set to -1 here); the wall nodes sit at zero.
    dist, direction = _closest_on_curve(
        interior.points.double().numpy(), d.boundaries["airfoil"]
    )
    np.testing.assert_allclose(pd["sdf"].numpy(), dist, atol=1e-6)
    off_wall = dist > 1e-3
    np.testing.assert_allclose(
        pd["sdf_normals"].numpy()[off_wall], direction[off_wall], atol=1e-3
    )
    assert (pd["sdf"][-5:] == 0).all()

    ### Both curves, whatever their stored winding, have their 2-D cell normals
    ### pointing into the fluid: away from the airfoil, inward from the far field.
    assert set(d.boundaries.keys()) == {"airfoil", "freestream"}
    for name, sign in (("airfoil", 1.0), ("freestream", -1.0)):
        curve = d.boundaries[name]
        assert not list(curve.point_data.keys()) and not list(curve.cell_data.keys())
        assert torch.equal(curve.points[:, 2], torch.zeros(curve.n_points))
        plane = Mesh(points=curve.points[:, :2], cells=curve.cells)
        outward = plane.cell_centroids - torch.tensor([0.5, 0.0])
        assert ((plane.cell_normals * outward).sum(-1) * sign > 0).all()

    speed, aoa = (float(v) for v in case.split("_")[2:4])
    direction = torch.tensor(
        [math.cos(math.radians(aoa)), math.sin(math.radians(aoa)), 0.0]
    )
    expected = {
        "U_inf": speed * direction,
        "U_inf_dir": direction,
        "U_inf_mag": torch.tensor(speed),
        "rho_inf": torch.tensor(1.0),
        "p_inf": torch.tensor(0.0),
        "nu": torch.tensor(1.56e-5),
        "L_ref": torch.tensor(1.0),
        "Re": torch.tensor(speed / 1.56e-5),
    }
    assert set(d.global_data.keys()) == set(expected)
    for name, value in expected.items():
        torch.testing.assert_close(d.global_data[name], value)
