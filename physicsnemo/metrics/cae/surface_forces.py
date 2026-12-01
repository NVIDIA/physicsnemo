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

r"""Aerodynamic force and moment coefficients of a 3-D surface mesh.

With the outward unit normal :math:`\mathbf{n}` and the traction coefficient
:math:`\mathbf{t} = -C_p\,\mathbf{n} + \mathbf{C}_f` on the body,
:meth:`physicsnemo.mesh.Mesh.integrate` gives

.. math::
    \mathbf{C}_F = \frac{1}{A_\text{ref}} \int_S \mathbf{t}\,dA,
    \qquad
    \mathbf{C}_M = \frac{1}{A_\text{ref} L_\text{ref}}
        \int_S (\mathbf{x} - \mathbf{x}_\text{ref}) \times \mathbf{t}\,dA,

which are projected on the drag, lift and side axes.
"""

from typing import TYPE_CHECKING, Literal

import torch
from jaxtyping import Float

if TYPE_CHECKING:
    from physicsnemo.mesh import Mesh

### Order of `surface_force_moment_coefficients`'s result: the force along the
### drag, lift and side axes, then the moment about drag, side and lift (roll,
### pitch, yaw).
COEFFICIENT_NAMES: tuple[str, ...] = ("CD", "CL", "CS", "CMR", "CMP", "CMY")


def _drag_lift_side_axes(
    flow_direction: Float[torch.Tensor, "3"],
    up_direction: Float[torch.Tensor, "3"],
    eps: float = 1e-8,
) -> Float[torch.Tensor, "3 3"]:
    """Rows: drag along the flow, lift along the part of up orthogonal to it (or
    the world axis least aligned with the flow), and side = lift x drag.

    An up within :math:`\sqrt{\epsilon}` radians of the flow, with
    :math:`\epsilon` the dtype's machine epsilon, counts as parallel: the
    rounding of the orthogonalization is about :math:`\epsilon`, so a smaller
    remainder has no direction.
    """
    drag = flow_direction / (flow_direction.norm() + eps)
    up = up_direction / (up_direction.norm() + eps)
    ### A 1-element index gathers on the device; a 0-d index would sync.
    world = torch.eye(3, dtype=drag.dtype, device=drag.device)
    surrogate = world[drag.abs().argmin(0, keepdim=True)][0]
    lift = up - (up @ drag) * drag
    parallel = lift.norm() < torch.finfo(drag.dtype).eps ** 0.5
    lift = torch.where(parallel, surrogate - (surrogate @ drag) * drag, lift)
    lift = lift / (lift.norm() + eps)
    side = torch.linalg.cross(lift, drag)
    return torch.stack([drag, lift, side / (side.norm() + eps)])


def surface_force_moment_coefficients(
    surface: "Mesh",
    pressure_coeff: Float[torch.Tensor, " n_cells"],
    shear_coeff: Float[torch.Tensor, "n_cells 3"],
    *,
    flow_direction: Float[torch.Tensor, "3"],
    up_direction: Float[torch.Tensor, "3"],
    moment_center: Float[torch.Tensor, "3"],
    reference_area: float,
    reference_length: float,
    normal_sign: Literal[1, -1],
    shear_sign: Literal[1, -1],
    length_scale: float = 1.0,
) -> Float[torch.Tensor, "6"]:
    r"""Integrate per-cell :math:`C_p` and :math:`C_f` into force and moment coefficients.

    3-D triangulated surfaces only. The integral uses the cells' effective
    measures, so a reweighted cell subsample estimates the full surface. The
    result stays on the device, with no host sync.

    Parameters
    ----------
    surface : Mesh
        Triangulated surface of the body in 3-D. Its dtype is the compute dtype.
    pressure_coeff : torch.Tensor
        Per-cell :math:`C_p`, of shape :math:`(N_{cells},)` or :math:`(N_{cells}, 1)`.
    shear_coeff : torch.Tensor
        Per-cell :math:`\mathbf{C}_f`, of shape :math:`(N_{cells}, 3)`.
    flow_direction, up_direction : torch.Tensor
        Freestream velocity and "up" reference, each of shape :math:`(3,)`.
    moment_center : torch.Tensor
        Moment reference point of shape :math:`(3,)`, in physical units.
    reference_area, reference_length : float
        :math:`A_\text{ref}` and :math:`L_\text{ref}`, in physical units.
    normal_sign : {1, -1}
        ``1`` if the cell normals point out of the body, ``-1`` if they point
        into it. Required, since stored surfaces differ and a wrong sign
        reverses the pressure force without changing the field errors.
    shear_sign : {1, -1}
        ``1`` if ``shear_coeff`` is the stress the fluid exerts on the body,
        ``-1`` if it is the stress the wall exerts on the fluid (as OpenFOAM's
        ``wallShearStress``). Required, as ``normal_sign`` is.
    length_scale : float, default 1.0
        Physical length of one mesh unit. The integrals are taken in mesh units,
        then the force is scaled by ``length_scale**2`` and the moment by
        ``length_scale**3``.

    Returns
    -------
    torch.Tensor
        Shape :math:`(6,)`, ordered as :data:`COEFFICIENT_NAMES`.

    Examples
    --------
    A uniform skin friction along the flow gives a drag coefficient of
    :math:`C_f` times the wetted area over :math:`A_\text{ref}`:

    >>> import torch
    >>> from physicsnemo.mesh import Mesh
    >>> points = torch.tensor([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    >>> cells = torch.tensor([[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]])
    >>> body = Mesh(points=points, cells=cells)  # a tetrahedron, wound outward
    >>> coefficients = surface_force_moment_coefficients(
    ...     body,
    ...     pressure_coeff=torch.zeros(4),
    ...     shear_coeff=torch.tensor([0.01, 0.0, 0.0]).expand(4, 3),
    ...     flow_direction=torch.tensor([1.0, 0.0, 0.0]),
    ...     up_direction=torch.tensor([0.0, 0.0, 1.0]),
    ...     moment_center=torch.zeros(3),
    ...     reference_area=1.0,
    ...     reference_length=1.0,
    ...     normal_sign=1,
    ...     shear_sign=1,
    ... )
    >>> drag = coefficients[COEFFICIENT_NAMES.index("CD")]
    >>> torch.allclose(drag, 0.01 * body.cell_areas.sum())
    True
    """
    if surface.n_spatial_dims != 3 or surface.n_manifold_dims != 2:
        raise ValueError(
            f"Expected a triangulated surface in 3-D, got {surface.n_manifold_dims=} "
            f"and {surface.n_spatial_dims=}."
        )
    if normal_sign not in (1, -1) or shear_sign not in (1, -1):
        raise ValueError(f"Signs must be 1 or -1, got {normal_sign=}, {shear_sign=}.")
    dtype, device = surface.points.dtype, surface.points.device

    normals = normal_sign * surface.cell_normals  # (C, 3), out of the body
    cp = pressure_coeff.to(device=device, dtype=dtype).reshape(-1, 1)  # (C, 1)
    cf = shear_coeff.to(device=device, dtype=dtype).reshape(cp.shape[0], 3)
    traction = -cp * normals + shear_sign * cf  # (C, 3), force per area / q_inf

    ### Areas scale by length_scale**2 and moment arms by length_scale.
    force = surface.integrate(traction, data_source="cells") * length_scale**2
    arm = surface.cell_centroids - moment_center.to(device, dtype) / length_scale
    moment = surface.integrate(torch.linalg.cross(arm, traction), data_source="cells")
    c_f = force / reference_area
    c_m = moment * length_scale**3 / (reference_area * reference_length)

    axes = _drag_lift_side_axes(  # (3, 3)
        flow_direction.to(device, dtype), up_direction.to(device, dtype)
    )
    ### Moments in COEFFICIENT_NAMES order: roll (drag), pitch (side), yaw (lift).
    return torch.cat([axes @ c_f, axes[[0, 2, 1]] @ c_m])
