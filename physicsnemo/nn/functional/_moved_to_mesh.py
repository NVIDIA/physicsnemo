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

"""Deprecated ``physicsnemo.nn.functional`` names of the mesh functionals.

These functionals moved to ``physicsnemo.mesh.functional`` (with higher-level
``Mesh`` operations in the corresponding ``physicsnemo.mesh`` submodules).
``nn`` must not import ``mesh``, so the old names resolve lazily, on first
access. Remove this module, the ``__getattr__`` hooks that call it, and its
``.importlinter`` exception when ``physicsnemo.mesh`` becomes its own library.
"""

import warnings

from physicsnemo.core.warnings import LegacyFeatureWarning

_DEFORM = "physicsnemo.mesh.transformations.deform"
_ENERGIES = (
    "closed_surface_volume_energy",
    "simplex_inversion_energy",
    "simplex_measure_energy",
    "simplex_strain_energy",
    "surface_bending_energy",
    "total_measure_energy",
)

# Each moved function -> the Mesh operation that wraps it, or None if none does.
_USE_INSTEAD = {
    "mesh_green_gauss_gradient": None,
    "mesh_lsq_gradient": (
        "physicsnemo.mesh.calculus.compute_gradient_points_lsq on a Mesh, with"
        " adjacency= for your own neighbor graph and implementation='warp' for"
        " the same backend"
    ),
    "displace_points": f"{_DEFORM}.displace on a Mesh",
    "free_form_deform_points": f"{_DEFORM}.free_form_deform on a Mesh",
    "morph_points": f"{_DEFORM}.morph on a Mesh",
    "radial_basis_function_deform_points": (
        f"{_DEFORM}.radial_basis_function_deform on a Mesh"
    ),
    "shrinkwrap_points": f"{_DEFORM}.shrinkwrap on a Mesh",
    "sobolev_deform_points": f"{_DEFORM}.sobolev_deform on a Mesh",
    **{name: f"physicsnemo.mesh.deformation.{name} on a Mesh" for name in _ENERGIES},
    "remeshing": "physicsnemo.mesh.remeshing.remesh on a Mesh",
    "mesh_poisson_disk_sample": None,
    "mesh_to_voxel_fraction": None,
    "ray_mesh_intersect": None,
}
_DERIVATIVES = ("mesh_green_gauss_gradient", "mesh_lsq_gradient")
_GEOMETRY = tuple(name for name in _USE_INSTEAD if name not in _DERIVATIVES)
_RENDERING = (
    "isosurface_render",
    "line_integral_convolution",
    "mesh_raycast",
    "point_cloud_render",
    "scalar_field_to_rgba",
    "vector_field_to_rgba",
    "volume_render",
    "wireframe_render",
)

# Old module -> the names it exported that moved into physicsnemo.mesh.
MOVED_TO_MESH = {
    "physicsnemo.nn.functional": _DERIVATIVES + _GEOMETRY + _RENDERING,
    "physicsnemo.nn.functional.derivatives": _DERIVATIVES
    + ("MeshGreenGaussGradient", "MeshLSQGradient"),
    "physicsnemo.nn.functional.geometry": _GEOMETRY
    + (
        "ClosedSurfaceVolumeEnergy",
        "DisplacePoints",
        "FreeFormDeformPoints",
        "MeshPoissonDiskSample",
        "MeshToVoxelFraction",
        "MorphPoints",
        "RadialBasisFunctionDeformPoints",
        "RayMeshIntersect",
        "Remeshing",
        "ShrinkwrapPoints",
        "SimplexInversionEnergy",
        "SimplexMeasureEnergy",
        "SimplexStrainEnergy",
        "SobolevDeformPoints",
        "SurfaceBendingEnergy",
        "TotalMeasureEnergy",
    ),
    "physicsnemo.nn.functional.rendering": _RENDERING
    + (
        "IsosurfaceRender",
        "LineIntegralConvolution",
        "MeshRaycast",
        "PointCloudRender",
        "ScalarFieldToRGBA",
        "VectorFieldToRGBA",
        "VolumeRender",
        "WireframeRender",
    ),
}


def moved_to_mesh(module: str, name: str):
    """Return ``name`` from ``physicsnemo.mesh.functional``, with a warning.

    For a module ``__getattr__``: raises ``AttributeError`` for names that did
    not move.
    """
    if name not in MOVED_TO_MESH[module]:
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    import physicsnemo.mesh.functional as mesh_functional

    mesh_api = _USE_INSTEAD.get(name)
    replacement = f"physicsnemo.mesh.functional.{name}"
    if mesh_api:
        replacement = f"{replacement} (or {mesh_api})"
    warnings.warn(
        f"Importing {name!r} from {module!r} is deprecated and will stop working "
        f"in a future release. Use {replacement} instead.",
        LegacyFeatureWarning,
        stacklevel=3,
    )
    return getattr(mesh_functional, name)
