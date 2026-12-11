ISLA (Experimental)
===================

ISLA (Invariant Slice Attention) is a measure-aware slice-attention surrogate
for steady boundary-value problems. It is :math:`E(d)`-equivariant (covariant
under rotations, reflections, and translations). Its surface task runs in any
spatial dimension :math:`d \geq 2`. Its interior task runs in two and three
dimensions and takes boundary inputs up to rank 1. Odd-parity outputs need two
or three dimensions.

Each boundary comes in as a named :class:`~physicsnemo.mesh.mesh.Mesh`, one per
boundary condition. The problem data are *named fields of declared tensor
rank*, specified with the mesh library's
:class:`~physicsnemo.mesh.fields.FieldSchema` and
:class:`~physicsnemo.mesh.fields.RankSpec`:

- Global inputs, such as a direction or a partial differential equation (PDE)
  parameter.
- Per-cell inputs of a boundary condition, such as an inlet's prescribed
  velocity or a loaded face's traction. A no-slip wall declares none.

A surface task predicts at the cells of named boundaries. An interior task
predicts at points in the domain. Its inputs at each point are the point's
position and any declared prior fields (``prior_schema``). The model itself
computes the point's distance and direction to the boundary. Both tasks output
named fields of declared rank: scalars, vectors, and tensors up to rank 4.

Each output field is covariant according to its rank. The attention uses only
invariants of each cell's and each point's vectors, such as its position, its
normal, and the global directions. The output heads rebuild each field from
those vectors, so that the network is exactly covariant by construction. The full
model is exactly covariant, up to roundoff, except on some symmetric or nearly
symmetric boundaries. This exception arises because the interior task draws its
boundary tokens, and in three dimensions orders its distance search, in the
boundary's canonical frame. The module docstring below (*Where the covariance is
exact*) says where the model is exact and why.

Either task can also read a known approximation of its solution at its
prediction points, such as a cheaper model's fields, declared in
``prior_schema``. Each output named in ``prior_residual`` then adds its prior,
optionally with a learned gain for each case (``prior_affine``), so that the
network predicts the difference.

ISLA is in ``physicsnemo.experimental.models.isla`` and can change between
releases. The class docstring below documents its inputs and outputs, and the
module docstring of ``physicsnemo.experimental.models.isla.model`` gives an
overview of its design.

Citation
--------

The architecture and its guarantees are described in Peter Sharpe, *ISLA: A
Coordinate-Free, Measure-Weighted Transformer for Boundary-Driven PDEs*, arXiv
preprint `arXiv:2611.17141 <https://arxiv.org/abs/2611.17141>`__, 2026. If you
use or extend ISLA, cite:

.. code-block:: bibtex

    @misc{sharpe2026isla,
      author        = {Sharpe, Peter},
      title         = {{ISLA}: A Coordinate-Free, Measure-Weighted Transformer
                       for Boundary-Driven {PDE}s},
      year          = {2026},
      howpublished  = {arXiv preprint arXiv:2611.17141},
      eprint        = {2611.17141},
      archivePrefix = {arXiv},
      primaryClass  = {cs.LG},
      url           = {https://arxiv.org/abs/2611.17141}
    }

Quick Start
-----------

The first example is a surface task. It predicts at the body's cells and uses
the floor only as a boundary condition. The class defaults are ``hidden=512``,
``n_layers=12``, and ``n_slices=128``. The example uses a smaller model, a
sphere as the body, and a plane below it as the floor:

>>> import torch
>>> from physicsnemo.experimental.models.isla import ISLA
>>> from physicsnemo.mesh.primitives.surfaces import plane, sphere_icosahedral
>>> body = sphere_icosahedral.load(subdivisions=1)  # Mesh[2, 3], 80 triangles
>>> floor = plane.load(size=4.0, subdivisions=4).translate([0.0, 0.0, -1.5])
>>> model = ISLA(
...     output_schema={"pressure": {"rank": 0}, "wss": {"rank": 1}},  # a scalar and a vector field
...     boundary_schemas={"body": {}, "floor": {}},  # conditions without per-cell fields
...     global_schema={"U_inf_dir": {"rank": 1}},  # one global direction
...     hidden=32,
...     n_layers=2,
...     n_slices=8,
... )
>>> out = model(
...     boundary_meshes={"body": body, "floor": floor},
...     prediction_boundaries=["body"],  # the outputs live on the body
...     global_data={"U_inf_dir": torch.tensor([1.0, 0.0, 0.0])},
... )
>>> out.point_data["pressure"].shape, out.point_data["wss"].shape  # one row per body cell
(torch.Size([80]), torch.Size([80, 3]))

For an interior task, set ``interior=True`` and pass ``prediction_points``, a
point-cloud ``Mesh`` or an ``(N, n_spatial_dims)`` tensor, instead of
``prediction_boundaries``. Pass the boundaries at full resolution. The forward
pass samples up to ``n_boundary_tokens`` of their cells as boundary tokens. Each
prediction depends only on its own point and the boundary, so ``forward``
runs a large request in chunks of points (``query_chunk_pairs``), and
:meth:`~physicsnemo.experimental.models.isla.ISLA.query_chunks` splits a
training step the same way. This example predicts a pressure and a velocity at
points around the same body:

>>> model = ISLA(
...     output_schema={"pressure": {"rank": 0}, "velocity": {"rank": 1}},
...     boundary_schemas={"body": {}, "floor": {}},
...     global_schema={"U_inf_dir": {"rank": 1}},
...     interior=True,
...     hidden=32,
...     n_layers=2,
...     n_slices=8,
... )
>>> points = 1.25 * torch.nn.functional.normalize(torch.randn(100, 3), dim=-1)  # (N, 3), in the fluid around the body
>>> out = model(
...     boundary_meshes={"body": body, "floor": floor},
...     prediction_points=points,
...     global_data={"U_inf_dir": torch.tensor([1.0, 0.0, 0.0])},
... )
>>> out.point_data["pressure"].shape, out.point_data["velocity"].shape
(torch.Size([100]), torch.Size([100, 3]))

The `unified external aerodynamics recipe
<https://github.com/NVIDIA/physicsnemo/tree/main/examples/cfd/external_aerodynamics/unified_external_aero_recipe#isla>`_
has ISLA configurations, among them three on DrivAerML:

- ``isla_surface``: a surface task on the vehicle.
- ``isla_volume``: an interior task.
- ``isla_volume_joint``: an interior task that also predicts the wall
  pressure and wall shear stress at points just off the vehicle.

Its README documents how the dataset maps to the model's inputs.

.. autoclass:: physicsnemo.experimental.models.isla.ISLA
    :show-inheritance:
    :members:
    :exclude-members: forward, MetaData

.. automodule:: physicsnemo.experimental.models.isla.model
    :no-members:

.. autoclass:: physicsnemo.experimental.models.isla.QueryChunks()
    :members:

    .. automethod:: __call__(start, stop)

.. autofunction:: physicsnemo.experimental.models.isla.case_scales

.. autoclass:: physicsnemo.experimental.models.isla.ISLAFallbackWarning

.. autoclass:: physicsnemo.experimental.models.isla.ISLAReferencePathWarning
