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

The inputs are the pressure coefficient
:math:`C_p = (p - p_\infty) / q_\infty` and the skin-friction coefficient
:math:`\mathbf{C}_f = \boldsymbol{\tau}_w / q_\infty`, with :math:`\boldsymbol{\tau}_w`
the wall shear stress and :math:`q_\infty` the freestream dynamic pressure.
With the outward unit normal :math:`\mathbf{n}` and the traction coefficient
:math:`\mathbf{t} = -C_p\,\mathbf{n} + \mathbf{C}_f` on the body,
:meth:`physicsnemo.mesh.mesh.Mesh.integrate` gives

.. math::
    \mathbf{C}_F = \frac{1}{A_\text{ref}} \int_S \mathbf{t}\,dA,
    \qquad
    \mathbf{C}_M = \frac{1}{A_\text{ref} L_\text{ref}}
        \int_S (\mathbf{x} - \mathbf{x}_\text{ref}) \times \mathbf{t}\,dA,

which are projected on the drag, lift and side axes.
"""

from typing import TYPE_CHECKING, Literal, get_args

import torch
from jaxtyping import Float
from tensordict import TensorDict

if TYPE_CHECKING:
    from physicsnemo.mesh import Mesh

NormalsOrientation = Literal["outward", "inward"]
WallShearSide = Literal["body", "fluid"]


def _drag_lift_side_axes(
    flow_direction: Float[torch.Tensor, "3"],
    up_direction: Float[torch.Tensor, "3"],
) -> Float[torch.Tensor, "3 3"]:
    r"""Rows: drag along the flow, lift along the part of up orthogonal to it (or
    the world axis least aligned with the flow), and side = lift x drag.

    An up within :math:`\sqrt{\epsilon}` radians of the flow, with
    :math:`\epsilon` the dtype's machine epsilon, counts as parallel: the
    rounding of the orthogonalization is about :math:`\epsilon`, so a smaller
    remainder has no direction. Norms are offset by the dtype's smallest normal
    number, which only guards a zero vector.
    """
    finfo = torch.finfo(flow_direction.dtype)
    tiny = finfo.tiny
    drag = flow_direction / (flow_direction.norm() + tiny)
    up = up_direction / (up_direction.norm() + tiny)
    ### A 1-element index gathers on the device; a 0-d index would sync.
    world = torch.eye(3, dtype=drag.dtype, device=drag.device)
    surrogate = world[drag.abs().argmin(0, keepdim=True)][0]
    lift = up - (up @ drag) * drag
    parallel = lift.norm() < finfo.eps**0.5
    lift = torch.where(parallel, surrogate - (surrogate @ drag) * drag, lift)
    lift = lift / (lift.norm() + tiny)
    side = torch.linalg.cross(lift, drag)
    return torch.stack([drag, lift, side / (side.norm() + tiny)])


def surface_force_moment_coefficients(
    surface: "Mesh",
    pressure_coeff: Float[torch.Tensor, "n_cells ..."],
    shear_coeff: Float[torch.Tensor, "n_cells 3"],
    *,
    flow_direction: Float[torch.Tensor, "3"],
    up_direction: Float[torch.Tensor, "3"],
    moment_center: Float[torch.Tensor, "3"],
    reference_area: float,
    reference_length: float,
    surface_normals_point: NormalsOrientation,
    wall_shear_acts_on: WallShearSide,
) -> TensorDict:
    r"""Integrate per-cell :math:`C_p` and :math:`C_f` into force and moment coefficients.

    3-D triangulated surfaces only. The integral uses the cells' effective
    measures, so a reweighted cell subsample estimates the full surface. A NaN
    in any cell makes every coefficient NaN. The result stays on the device,
    with no host sync when every tensor input is on the surface's device.
    ``surface``, ``moment_center``, ``reference_area`` and ``reference_length``
    share one length unit: to integrate a non-dimensional surface in physical
    units, scale it first with :meth:`physicsnemo.mesh.mesh.Mesh.scale`.

    Parameters
    ----------
    surface : Mesh
        Triangulated surface of the body in 3-D. Its dtype, promoted to at least
        float32, is the compute dtype.
    pressure_coeff : torch.Tensor
        Per-cell :math:`C_p`, of shape :math:`(N_{cells},)` or :math:`(N_{cells}, 1)`.
    shear_coeff : torch.Tensor
        Per-cell :math:`\mathbf{C}_f`, of shape :math:`(N_{cells}, 3)`.
    flow_direction : torch.Tensor
        Freestream velocity of shape :math:`(3,)`, which sets the drag axis.
        Must be nonzero: a zero vector gives zero ``CD``, ``CS``, ``CMR`` and
        ``CMP`` with no error, since a check would sync.
    up_direction : torch.Tensor
        "Up" reference of shape :math:`(3,)`, which sets the lift axis after
        its part along the flow is removed.
    moment_center : torch.Tensor
        Moment reference point of shape :math:`(3,)`.
    reference_area : float
        :math:`A_\text{ref}`, which divides the forces and moments. Must be
        positive.
    reference_length : float
        :math:`L_\text{ref}`, which also divides the moments. Must be positive.
    surface_normals_point : {"outward", "inward"}
        Where the cell normals point: out of the body or into it. Required,
        since stored surfaces differ and the wrong one reverses the pressure
        force without changing the field errors.
    wall_shear_acts_on : {"body", "fluid"}
        ``"body"`` if ``shear_coeff`` is the stress the fluid exerts on the
        body, ``"fluid"`` if it is the stress the wall exerts on the fluid (as
        OpenFOAM's ``wallShearStress``). Required, as
        ``surface_normals_point`` is.

    Returns
    -------
    TensorDict
        0-d tensors keyed ``CD``, ``CL`` and ``CS`` (force along the drag, lift
        and side axes) and ``CMR``, ``CMP`` and ``CMY`` (roll, pitch and yaw
        moment, about the drag, side and lift axes).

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
    ...     surface_normals_point="outward",
    ...     wall_shear_acts_on="body",
    ... )
    >>> torch.allclose(coefficients["CD"], 0.01 * body.cell_areas.sum())
    True
    """
    if surface.n_spatial_dims != 3 or surface.n_manifold_dims != 2:
        raise ValueError(
            f"Expected a triangulated surface in 3-D, got {surface.n_manifold_dims=} "
            f"and {surface.n_spatial_dims=}."
        )
    for name, value, allowed in (
        ("surface_normals_point", surface_normals_point, get_args(NormalsOrientation)),
        ("wall_shear_acts_on", wall_shear_acts_on, get_args(WallShearSide)),
    ):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {value!r}.")
    for name, value in (
        ("pressure_coeff", pressure_coeff),
        ("shear_coeff", shear_coeff),
    ):
        if value.shape[:1] != (surface.n_cells,):
            raise ValueError(
                f"{name} must have one row per cell, n_cells={surface.n_cells}, got "
                f"shape {tuple(value.shape)}. For point data, use "
                "Mesh.point_data_to_cell_data."
            )
    for name, value in (
        ("reference_area", reference_area),
        ("reference_length", reference_length),
    ):
        if not value > 0:  # Python floats, so no sync; also rejects NaN
            raise ValueError(f"{name} must be positive, got {value}.")
    ### Half precision would round small cells' areas away and sum in a narrow
    ### dtype, so compute in at least float32, as _transfer_cell_measures does.
    ### Strip the caches first: a cast keeps cached half-precision geometry.
    dtype = torch.promote_types(surface.points.dtype, torch.float32)
    if surface.points.dtype != dtype:
        surface = surface.strip_caches().to(dtype)
    device = surface.points.device
    normal_sign = 1 if surface_normals_point == "outward" else -1
    shear_sign = 1 if wall_shear_acts_on == "body" else -1

    normals = normal_sign * surface.cell_normals  # (C, 3), out of the body
    cp = pressure_coeff.to(device=device, dtype=dtype).reshape(-1, 1)  # (C, 1)
    cf = shear_coeff.to(device=device, dtype=dtype).reshape(cp.shape[0], 3)
    traction = -cp * normals + shear_sign * cf  # (C, 3), force per area / q_inf

    force = surface.integrate(traction, data_source="cells", nan_policy="propagate")
    arm = surface.cell_centroids - moment_center.to(device, dtype)
    moment = surface.integrate(
        torch.linalg.cross(arm, traction), data_source="cells", nan_policy="propagate"
    )
    c_f = force / reference_area
    c_m = moment / (reference_area * reference_length)

    axes = _drag_lift_side_axes(  # (3, 3)
        flow_direction.to(device, dtype), up_direction.to(device, dtype)
    )
    ### Unbind rather than index with a Python list, whose copy to the device syncs.
    cd, cl, cs = (axes @ c_f).unbind()
    roll, yaw, pitch = (axes @ c_m).unbind()  # about drag, lift and side
    return TensorDict(
        {"CD": cd, "CL": cl, "CS": cs, "CMR": roll, "CMP": pitch, "CMY": yaw},
        batch_size=[],
    )
