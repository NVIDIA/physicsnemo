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

"""Passing a ``FieldSchema`` to the mesh transforms applies each field's parity."""

import math

import pytest
import torch

from physicsnemo.datapipes.transforms.mesh import ScaleMesh
from physicsnemo.mesh import DomainMesh, FieldSchema, Mesh

SCHEMA = FieldSchema.parse(
    {
        "pressure": {"rank": 0},
        "helicity": {"rank": 0, "parity": "odd"},
        "velocity": {"rank": 1},
        "flow": {"vorticity": {"rank": 1, "parity": "odd"}},
        "stress": {"rank": 2},
        "twist": {"rank": 2, "parity": "odd"},
    }
)
MIRROR = torch.diag(torch.tensor([1.0, -1.0, 1.0]))


def _fields(batch: tuple[int, ...]) -> dict:
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn((*batch, *shape), generator=generator)

    return {
        "pressure": rand(),
        "helicity": rand(),
        "velocity": rand(3),
        "flow": {"vorticity": rand(3)},
        "stress": rand(3, 3),
        "twist": rand(3, 3),
        "undeclared": rand(3),
    }


def _mesh() -> Mesh:
    return Mesh(
        points=torch.eye(3),
        cells=torch.tensor([[0, 1, 2]]),
        point_data=_fields((3,)),
        cell_data=_fields((1,)),
        global_data=_fields(()),
    )


def _check(before, after, matrix: torch.Tensor) -> None:
    """``after`` follows the law of every declared field under orthogonal ``matrix``."""
    sign = torch.linalg.det(matrix).sign()

    def vector(v):
        return v @ matrix.T

    def tensor(t):
        return matrix @ t @ matrix.T

    for name, expected in (
        ("pressure", before["pressure"]),
        ("helicity", sign * before["helicity"]),
        ("velocity", vector(before["velocity"])),
        (("flow", "vorticity"), sign * vector(before["flow", "vorticity"])),
        ("stress", tensor(before["stress"])),
        ("twist", sign * tensor(before["twist"])),
        ("undeclared", before["undeclared"]),
    ):
        torch.testing.assert_close(after[name], expected, msg=str(name))


@pytest.mark.parametrize(
    "matrix",
    [MIRROR, -torch.eye(3), torch.eye(3)],
    ids=["mirror", "inversion", "identity"],
)
def test_transform_applies_parity_to_every_association(matrix):
    mesh = _mesh()
    out = mesh.transform(
        matrix,
        transform_point_data=SCHEMA,
        transform_cell_data=SCHEMA,
        transform_global_data=SCHEMA,
    )
    for name in ("point_data", "cell_data", "global_data"):
        _check(getattr(mesh, name), getattr(out, name), matrix)
    # The input mesh is not modified.
    torch.testing.assert_close(mesh.point_data["velocity"], _fields((3,))["velocity"])


def test_negative_scale_keeps_a_pseudovector():
    """In 3D, ``scale(-1)`` is improper: a pseudovector does not change."""
    mesh = _mesh()
    out = mesh.scale(-1.0, transform_point_data=SCHEMA)
    torch.testing.assert_close(
        out.point_data["flow", "vorticity"], mesh.point_data["flow", "vorticity"]
    )
    torch.testing.assert_close(out.point_data["velocity"], -mesh.point_data["velocity"])


def test_rotation_only_selects_fields():
    mesh = _mesh()
    by_schema = mesh.rotate(math.pi / 3, axis="z", transform_point_data=SCHEMA)
    by_shape = mesh.rotate(math.pi / 3, axis="z", transform_point_data=True)
    for name in ("velocity", ("flow", "vorticity"), "stress", "twist"):
        torch.testing.assert_close(
            by_schema.point_data[name], by_shape.point_data[name]
        )
    torch.testing.assert_close(
        by_schema.point_data["undeclared"], mesh.point_data["undeclared"]
    )


def test_domain_mesh_and_datapipe_transform():
    domain = DomainMesh(
        interior=_mesh(), boundaries={"wall": _mesh()}, global_data=_fields(())
    )
    for out in (
        domain.transform(
            -torch.eye(3),
            transform_point_data=SCHEMA,
            transform_global_data=SCHEMA,
        ),
        ScaleMesh(
            -1.0, transform_point_data=SCHEMA, transform_global_data=SCHEMA
        ).apply_to_domain(domain),
    ):
        _check(domain.global_data, out.global_data, -torch.eye(3))
        _check(
            domain.boundaries["wall"].point_data,
            out.boundaries["wall"].point_data,
            -torch.eye(3),
        )


def test_missing_declared_fields_are_skipped():
    mesh = Mesh(points=torch.eye(3), point_data={"helicity": torch.ones(3)})
    out = mesh.transform(MIRROR, transform_point_data=SCHEMA)
    torch.testing.assert_close(out.point_data["helicity"], -torch.ones(3))


@pytest.mark.parametrize(
    "value, matrix, match",
    [
        (torch.ones(3, 3), MIRROR, "trailing shape"),
        (torch.ones(3, dtype=torch.int64), MIRROR, "floating-point"),
        (torch.ones(3), torch.eye(3)[:2], "square matrix"),
    ],
    ids=["rank", "integer", "projection"],
)
def test_invalid_odd_scalar_raises(value, matrix, match):
    mesh = Mesh(points=torch.eye(3), point_data={"helicity": value})
    with pytest.raises(ValueError, match=match):
        mesh.transform(matrix, transform_point_data=SCHEMA)


def test_hydra_instantiate_passes_a_schema_through():
    """A YAML pipeline can declare the schema for a mesh transform."""
    hydra = pytest.importorskip("hydra")
    transform = hydra.utils.instantiate(
        {
            "_target_": "physicsnemo.datapipes.transforms.mesh.ScaleMesh",
            "factor": -1.0,
            "transform_point_data": {
                "_target_": "physicsnemo.mesh.FieldSchema.parse",
                "spec": {"helicity": {"rank": 0, "parity": "odd"}},
            },
        }
    )
    mesh = Mesh(points=torch.eye(3), point_data={"helicity": torch.ones(3)})
    torch.testing.assert_close(transform(mesh).point_data["helicity"], -torch.ones(3))
