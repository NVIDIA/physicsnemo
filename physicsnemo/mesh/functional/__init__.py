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

"""Pure-tensor functional kernels for mesh and geometry operations.

Each functional here operates directly on :class:`torch.Tensor` inputs (and
exposes its corresponding :class:`~physicsnemo.core.function_spec.FunctionSpec`
class). Higher-level :class:`~physicsnemo.mesh.Mesh` interfaces live in the
domain submodules (e.g. ``physicsnemo.mesh.calculus``,
``physicsnemo.mesh.deformation``, ``physicsnemo.mesh.remeshing``,
``physicsnemo.mesh.transformations.deform``).
"""

from physicsnemo.mesh.calculus._green_gauss_gradient import (
    MeshGreenGaussGradient,
    mesh_green_gauss_gradient,
)
from physicsnemo.mesh.calculus._lsq_gradient import (
    MeshLSQGradient,
    mesh_lsq_gradient,
)
from physicsnemo.mesh.deformation._kernels import (
    ClosedSurfaceVolumeEnergy,
    SimplexInversionEnergy,
    SimplexMeasureEnergy,
    SimplexStrainEnergy,
    SurfaceBendingEnergy,
    TotalMeasureEnergy,
    closed_surface_volume_energy,
    simplex_inversion_energy,
    simplex_measure_energy,
    simplex_strain_energy,
    surface_bending_energy,
    total_measure_energy,
)
from physicsnemo.mesh.functional.rendering import (
    IsosurfaceRender,
    LineIntegralConvolution,
    MeshRaycast,
    PointCloudRender,
    ScalarFieldToRGBA,
    VectorFieldToRGBA,
    VolumeRender,
    WireframeRender,
    isosurface_render,
    line_integral_convolution,
    mesh_raycast,
    point_cloud_render,
    scalar_field_to_rgba,
    vector_field_to_rgba,
    volume_render,
    wireframe_render,
)
from physicsnemo.mesh.remeshing._kernels import (
    Remeshing,
    remeshing,
)
from physicsnemo.mesh.sampling._poisson_disk import (
    MeshPoissonDiskSample,
    mesh_poisson_disk_sample,
)
from physicsnemo.mesh.spatial._ray_mesh_intersect import (
    RayMeshIntersect,
    ray_mesh_intersect,
)
from physicsnemo.mesh.spatial._voxel_fraction import (
    MeshToVoxelFraction,
    mesh_to_voxel_fraction,
)
from physicsnemo.mesh.transformations.deform._kernels import (
    DisplacePoints,
    FreeFormDeformPoints,
    MorphPoints,
    RadialBasisFunctionDeformPoints,
    ShrinkwrapPoints,
    SobolevDeformPoints,
    displace_points,
    free_form_deform_points,
    morph_points,
    radial_basis_function_deform_points,
    shrinkwrap_points,
    sobolev_deform_points,
)

__all__ = [
    "ClosedSurfaceVolumeEnergy",
    "DisplacePoints",
    "FreeFormDeformPoints",
    "IsosurfaceRender",
    "LineIntegralConvolution",
    "MeshGreenGaussGradient",
    "MeshLSQGradient",
    "MeshPoissonDiskSample",
    "MeshRaycast",
    "MeshToVoxelFraction",
    "MorphPoints",
    "PointCloudRender",
    "RadialBasisFunctionDeformPoints",
    "RayMeshIntersect",
    "Remeshing",
    "ScalarFieldToRGBA",
    "ShrinkwrapPoints",
    "SimplexInversionEnergy",
    "SimplexMeasureEnergy",
    "SimplexStrainEnergy",
    "SobolevDeformPoints",
    "SurfaceBendingEnergy",
    "TotalMeasureEnergy",
    "VectorFieldToRGBA",
    "VolumeRender",
    "WireframeRender",
    "closed_surface_volume_energy",
    "displace_points",
    "free_form_deform_points",
    "isosurface_render",
    "line_integral_convolution",
    "mesh_green_gauss_gradient",
    "mesh_lsq_gradient",
    "mesh_poisson_disk_sample",
    "mesh_raycast",
    "mesh_to_voxel_fraction",
    "morph_points",
    "point_cloud_render",
    "radial_basis_function_deform_points",
    "ray_mesh_intersect",
    "remeshing",
    "scalar_field_to_rgba",
    "shrinkwrap_points",
    "simplex_inversion_energy",
    "simplex_measure_energy",
    "simplex_strain_energy",
    "sobolev_deform_points",
    "surface_bending_energy",
    "total_measure_energy",
    "vector_field_to_rgba",
    "volume_render",
    "wireframe_render",
]
