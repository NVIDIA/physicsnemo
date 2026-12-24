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

"""Linear and affine transformations for simplicial meshes.

This module implements geometric point transformations with intelligent cache
handling. Topology caches survive coordinate-only changes; geometry caches are
invalidated unless a transformation explicitly preserves or updates them.

Cached fields handled:
- areas: point and cell cache categories
- normals: point and cell cache categories
- centroids: cell cache category only

"""

import math
import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from jaxtyping import Float
from tensordict import TensorDict

from physicsnemo.mesh.fields import FieldSchema
from physicsnemo.mesh.utilities._device import to_device
from physicsnemo.mesh.utilities._normalization import safe_normalize
from physicsnemo.mesh.utilities._thin_matmul import thin_matmul
from physicsnemo.utils._tracing import is_tracing

if TYPE_CHECKING:
    from physicsnemo.mesh.mesh import Mesh


### User Data Transformation ###


def _transform_tensordict(
    data: TensorDict,
    matrix: Float[torch.Tensor, "new_n_spatial_dims n_spatial_dims"],
    n_spatial_dims: int,
    field_type: str,
    mask: TensorDict | FieldSchema | None = None,
) -> TensorDict:
    """Transform vector/tensor fields in a TensorDict.

    When ``mask`` is ``None``, all fields with compatible shapes are
    transformed. When ``mask`` is a ``TensorDict`` of scalar bool leaves,
    only fields whose corresponding mask value is ``True`` are transformed;
    fields absent from the mask are left unchanged. When ``mask`` is a
    ``FieldSchema``, only the fields it declares are transformed, and those with
    ``parity="odd"`` also change sign if ``matrix`` reverses orientation.

    Parameters
    ----------
    data : TensorDict
        TensorDict with cache already stripped.
    matrix : Float[torch.Tensor, "new_n_spatial_dims n_spatial_dims"]
        Transformation matrix, shape :math:`(S', S)`.
    n_spatial_dims : int
        Expected spatial dimensionality.
    field_type : str
        Description for error messages (e.g., ``"point_data"``, ``"global_data"``).
    mask : TensorDict or FieldSchema or None, optional
        Parallel TensorDict with scalar ``bool`` tensor leaves. When
        provided, only keys whose mask is ``True`` are transformed.
        Keys absent from the mask default to ``False`` (not transformed).
        A ``FieldSchema`` selects the fields it declares.

    Returns
    -------
    TensorDict
        TensorDict with transformed fields (modified in place).
    """
    batch_size = data.batch_size

    def transform_field(key: str, value: torch.Tensor) -> torch.Tensor:
        """Transform a single vector or tensor field."""
        shape = value.shape[len(batch_size) :]

        ### Scalars are invariant under linear transformations
        if len(shape) == 0:
            return value

        ### Validate spatial dimension compatibility
        if shape[0] != n_spatial_dims:
            raise ValueError(
                f"Cannot transform {field_type} field {key!r} with shape {value.shape}. "
                f"First spatial dimension must be {n_spatial_dims}, but got {shape[0]}. "
                f"Use a dict to select specific fields, e.g. "
                f'transform_{field_type}={{"field_name": True}}.'
            )

        ### thin_matmul would promote an integer or boolean field to the matrix dtype
        if not (value.is_floating_point() or value.is_complex()):
            raise ValueError(
                f"Cannot transform {field_type} field {key!r} of dtype {value.dtype}. "
                f"Only floating-point and complex fields transform. "
                f"Use a dict to select specific fields, e.g. "
                f'transform_{field_type}={{"field_name": True}}.'
            )

        ### Each field keeps its dtype: VTK files often pair float64 points
        ### (and so a float64 matrix) with float32 fields.
        field_matrix = matrix.to(value.dtype)

        ### Every index transforms by M: v' = v @ M^T for a vector, T' = M @ T @ M^T
        ### for a rank-2 tensor (a stress tensor), and so on. As column products: a
        ### float32 GEMM or einsum would run in TF32 where that is allowed.
        if all(s == n_spatial_dims for s in shape):
            result = value
            for dim in range(-len(shape), 0):
                result = thin_matmul(result.movedim(dim, -1), field_matrix.T).movedim(
                    -1, dim
                )
            return result

        raise ValueError(
            f"Cannot transform {field_type} field {key!r} with shape {value.shape}. "
            f"Expected all spatial dimensions to be {n_spatial_dims}, but got {shape}"
        )

    if mask is None:
        transformed = data.named_apply(transform_field, batch_size=batch_size)
    elif isinstance(mask, FieldSchema):
        specs = {mask.key(name): spec for name, spec in mask.items()}
        sign = (
            _orientation_sign(matrix)
            if any(spec.parity == "odd" for spec in mask.values())
            else None
        )

        def declared_transform(
            key: str | tuple[str, ...], value: torch.Tensor
        ) -> torch.Tensor:
            """Transform a field by its declared law."""
            spec = specs.get(key)
            if spec is None:
                return value
            rank = value.ndim - len(batch_size)
            if rank != spec.rank:
                raise ValueError(
                    f"Cannot transform {field_type} field {key!r}: its schema "
                    f"declares rank {spec.rank}, but the field has rank {rank}."
                )
            result = transform_field(key, value)
            if spec.parity == "even":
                return result
            if not (value.is_floating_point() or value.is_complex()):
                raise ValueError(
                    f"Cannot transform {field_type} field {key!r} of dtype "
                    f"{value.dtype}. Only floating-point and complex fields can "
                    f"have odd parity."
                )
            return result * sign.to(value.dtype)

        transformed = data.named_apply(
            declared_transform, nested_keys=True, batch_size=batch_size
        )
    else:

        def selective_transform(
            key: str, value: torch.Tensor, should_transform: torch.Tensor
        ) -> torch.Tensor:
            if not should_transform.item():
                return value
            return transform_field(key, value)

        transformed = data.named_apply(
            selective_transform,
            mask,
            default=torch.tensor(False),
            batch_size=batch_size,
        )

    data.update(transformed)
    return data


def _orientation_sign(
    matrix: Float[torch.Tensor, "new_n_spatial_dims n_spatial_dims"],
) -> Float[torch.Tensor, ""]:
    """-1 if ``matrix`` reverses orientation (negative determinant), else 1.

    A singular matrix has no orientation and gives 1. ``slogdet`` keeps the sign
    where the determinant itself would underflow to zero. The result is a device
    scalar, so computing it does not synchronize on CUDA.
    """
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"Fields with parity='odd' need a square matrix, whose determinant "
            f"gives their sign. Got matrix.shape={tuple(matrix.shape)}."
        )
    # LU has no float16/bfloat16 kernels
    matrix = matrix.to(torch.promote_types(matrix.dtype, torch.float32))
    return torch.where(torch.linalg.slogdet(matrix).sign < 0, -1.0, 1.0)


### Rotation Matrix Construction ###


def _build_rotation_matrix(
    angle: float | Float[torch.Tensor, ""],
    axis: Float[torch.Tensor, " n_spatial_dims"] | None,
    device: torch.device,
    dtype: torch.dtype,
    assume_valid_axis: bool = False,
) -> Float[torch.Tensor, "n_spatial_dims n_spatial_dims"]:
    """Build rotation matrix for 2D or 3D.

    Parameters
    ----------
    angle : float or Float[torch.Tensor, ""]
        Rotation angle in radians.
    axis : Float[torch.Tensor, " n_spatial_dims"] or None
        Rotation axis vector. None for 2D, shape :math:`(3,)` for 3D. A host
        axis must be one built from Python values by
        :func:`_resolve_rotation_axis`.
    device : device
        Target device for the output matrix.
    dtype : torch.dtype
        Dtype of the output matrix. The trigonometry runs in this dtype, or in
        ``float32`` for reduced-precision dtypes.
    assume_valid_axis : bool
        Skip the check that ``axis`` has non-zero length. See :func:`rotate`.

    Returns
    -------
    Float[torch.Tensor, "n_spatial_dims n_spatial_dims"]
        Rotation matrix: :math:`(2, 2)` if axis is None,
        :math:`(3, 3)` if axis has shape :math:`(3,)`.
    """
    angle = to_device(angle, device, torch.promote_types(dtype, torch.float32))
    c, s = torch.cos(angle), torch.sin(angle)

    if axis is None:
        ### 2D rotation matrix: [[c, -s], [s, c]]
        return torch.stack([torch.stack([c, -s]), torch.stack([s, c])])

    ### 3D rotation using Rodrigues' formula: R = cI + s[u]_× + (1-c)(u⊗u)
    # An axis given as Python values arrives as a host tensor, so validating it
    # reads no device memory; it moves to the device afterwards.
    axis = axis.to(dtype=angle.dtype)
    if axis.shape != (3,):
        raise NotImplementedError(
            f"Rotation only supported for 2D (axis=None) or 3D (axis shape (3,)). "
            f"Got axis with shape {axis.shape}."
        )
    if not assume_valid_axis and axis.norm() < 1e-10:
        raise ValueError(f"Axis vector has near-zero length: {axis.norm()=}")

    # A host axis is fresh pageable memory, staged by CUDA before the copy returns
    u = F.normalize(axis.to(device, non_blocking=True), dim=0, eps=0.0)
    ux, uy, uz = u
    zero = torch.zeros((), device=device, dtype=u.dtype)

    # Skew-symmetric cross-product matrix [u]_×
    u_cross = torch.stack(
        [
            torch.stack([zero, -uz, uy]),
            torch.stack([uz, zero, -ux]),
            torch.stack([-uy, ux, zero]),
        ]
    )

    identity = torch.eye(3, device=device, dtype=u.dtype)
    return c * identity + s * u_cross + (1 - c) * u.outer(u)


### Axis Resolution ###


def _resolve_rotation_axis(
    axis: Float[torch.Tensor, " n_spatial_dims"]
    | Sequence[float]
    | Literal["x", "y", "z"]
    | None,
    n_spatial_dims: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Float[torch.Tensor, " n_spatial_dims"] | None:
    """Normalize an axis specification into a tensor or None.

    Parameters
    ----------
    axis : Float[torch.Tensor, " n_spatial_dims"] or Sequence[float] or {"x", "y", "z"} or None
        Rotation axis. ``None`` for 2D, tensor/sequence/string for 3D.
    n_spatial_dims : int
        Number of spatial dimensions (used for validation).
    device : torch.device
        Target device for a tensor axis. An axis given as a string or as
        Python values is returned on the host, so that it can be validated
        there without a device synchronization.
    dtype : torch.dtype
        Dtype of the rotation matrix. A tensor or sequence axis is resolved in
        this dtype, or in ``float32`` for reduced-precision dtypes.

    Returns
    -------
    Float[torch.Tensor, " n_spatial_dims"] or None
        Axis tensor with shape :math:`(3,)`, or ``None`` for 2D rotation.
    """
    if isinstance(axis, str):
        axis_map = {"x": 0, "y": 1, "z": 2}
        if axis not in axis_map:
            raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
        idx = axis_map[axis]
        if idx >= n_spatial_dims:
            raise ValueError(
                f"axis={axis!r} is invalid for mesh with "
                f"n_spatial_dims={n_spatial_dims}"
            )
        return torch.eye(n_spatial_dims, device="cpu")[idx]

    if axis is not None:
        axis = torch.as_tensor(
            axis,
            device=device if isinstance(axis, torch.Tensor) else "cpu",
            dtype=torch.promote_types(dtype, torch.float32),
        )

    expected_dims = 2 if axis is None else 3
    if n_spatial_dims != expected_dims:
        raise ValueError(
            f"axis={'None' if axis is None else 'provided'} implies "
            f"{expected_dims}D rotation, but mesh has "
            f"n_spatial_dims={n_spatial_dims}"
        )
    return axis


### Matrix Construction Helpers ###


def rotation_matrix(
    angle: float,
    axis: Float[torch.Tensor, " n_spatial_dims"]
    | Sequence[float]
    | Literal["x", "y", "z"]
    | None,
    n_spatial_dims: int,
    device: torch.device,
    dtype: torch.dtype,
    assume_valid_axis: bool = False,
) -> Float[torch.Tensor, "n_spatial_dims n_spatial_dims"]:
    """Build a rotation matrix from angle and axis.

    Parameters
    ----------
    angle : float
        Rotation angle in radians (counterclockwise, right-hand rule).
    axis : Float[torch.Tensor, " n_spatial_dims"] or Sequence[float] or {"x", "y", "z"} or None
        Rotation axis. ``None`` for 2D, tensor/sequence/string for 3D.
    n_spatial_dims : int
        Number of spatial dimensions.
    device : torch.device
        Target device for the output matrix.
    dtype : torch.dtype
        Target dtype for the output matrix.
    assume_valid_axis : bool
        Skip the check that ``axis`` has non-zero length. See :func:`rotate`.

    Returns
    -------
    Float[torch.Tensor, "n_spatial_dims n_spatial_dims"]
        Rotation matrix, shape :math:`(S, S)`.
    """
    resolved = _resolve_rotation_axis(axis, n_spatial_dims, device, dtype)
    return _build_rotation_matrix(
        angle=angle,
        axis=resolved,
        device=device,
        dtype=dtype,
        assume_valid_axis=assume_valid_axis,
    ).to(dtype=dtype)


def scale_matrix(
    factor: float | Float[torch.Tensor, " n_spatial_dims"] | Sequence[float],
    n_spatial_dims: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Float[torch.Tensor, "n_spatial_dims n_spatial_dims"]:
    """Build a diagonal scale matrix from a factor specification.

    Parameters
    ----------
    factor : float or Float[torch.Tensor, " n_spatial_dims"] or Sequence[float]
        Scale factor(s). Scalar for uniform, vector for non-uniform.
    n_spatial_dims : int
        Number of spatial dimensions.
    device : torch.device
        Target device for the output matrix.
    dtype : torch.dtype
        Target dtype for the output matrix.

    Returns
    -------
    Float[torch.Tensor, "n_spatial_dims n_spatial_dims"]
        Diagonal scale matrix, shape :math:`(S, S)`.

    Raises
    ------
    ValueError
        If ``factor`` is a vector whose length does not match
        ``n_spatial_dims``.
    """
    factor_t = to_device(factor, device, dtype)
    if factor_t.ndim == 0:
        factor_t = factor_t.expand(n_spatial_dims)
    elif not is_tracing() and factor_t.shape[-1] != n_spatial_dims:
        raise ValueError(
            f"factor must be scalar or shape ({n_spatial_dims},), got {factor_t.shape}"
        )
    return torch.diag(factor_t)


### Transform Mask Normalization ###


def _normalize_transform_mask(
    spec: bool | dict | TensorDict | FieldSchema,
) -> TensorDict | FieldSchema | None:
    """Convert a transform spec to a TensorDict mask or schema, or None.

    Parameters
    ----------
    spec : bool or dict or TensorDict or FieldSchema
        Transform specification. ``True`` returns ``None`` (transform all).
        A ``dict`` of bools is recursively converted to a ``TensorDict``
        with scalar ``bool`` tensor leaves. A ``TensorDict`` or a
        ``FieldSchema`` is used directly.

    Returns
    -------
    TensorDict or FieldSchema or None
        Mask TensorDict with scalar bool leaves, a schema, or ``None`` to
        transform all fields.
    """
    if spec is True:
        return None
    # A FieldSchema is a dict, so test for it before the dict branch
    if isinstance(spec, (TensorDict, FieldSchema)):
        return spec
    if isinstance(spec, dict):
        return TensorDict(
            {
                k: torch.tensor(v)
                if isinstance(v, bool)
                else _normalize_transform_mask(v)
                for k, v in spec.items()
            },
            batch_size=[],
        )
    raise TypeError(
        f"Expected bool, dict, TensorDict, or FieldSchema, got {type(spec)!r}"
    )


def _maybe_transform_data(
    data: TensorDict,
    spec: bool | TensorDict | FieldSchema,
    matrix: torch.Tensor,
    n_spatial_dims: int,
    label: str,
) -> TensorDict:
    """Clone and transform a data TensorDict if spec is not False."""
    if spec is False:
        return data
    cloned = data.clone()
    _transform_tensordict(
        cloned,
        matrix,
        n_spatial_dims,
        label,
        mask=_normalize_transform_mask(spec),
    )
    return cloned


def _is_similarity_transform(matrix: torch.Tensor, atol: float = 1e-6) -> bool:
    r"""Whether ``matrix`` is orthogonal up to a uniform scale (:math:`M^\top M = cI`).

    Such maps -- rotations, reflections, isotropic scales, and their compositions
    -- preserve angles. Angle-based vertex-normal weighting is therefore invariant
    under them, so the inverse-transpose cache propagation of point normals is exact.
    Shears and non-uniform scales fail this test.

    The test divides :math:`M` by its largest absolute entry, then compares
    :math:`M^\top M / c` with :math:`I`, so its outcome is independent of the
    overall scale. The zero map (:math:`c = 0`) passes, as a uniform scale by
    zero, and so does the empty map; maps with non-finite entries fail. The
    test computes in at least float32, with no matrix product to run in TF32.
    Float16 and bfloat16 rounding moves the Gram matrix of a similarity by up
    to about 1.5 epsilons, so for those dtypes ``atol`` is raised to two
    epsilons; float32 and float64 keep ``atol``.
    """
    return bool(_similarity_test(matrix, atol))


def _similarity_test(matrix: torch.Tensor, atol: float = 1e-6) -> torch.Tensor:
    """:func:`_is_similarity_transform` as a boolean device scalar, which
    neither synchronizes on CUDA nor breaks a ``torch.compile`` graph."""
    if matrix.numel() == 0:
        return torch.ones((), dtype=torch.bool, device=matrix.device)
    n = matrix.shape[-1]
    if matrix.is_floating_point():
        atol = max(atol, 2 * torch.finfo(matrix.dtype).eps)
    matrix = matrix.to(torch.promote_types(matrix.dtype, torch.float32))
    peak = matrix.abs().amax()
    matrix = matrix / torch.where(peak > 0, peak, 1)
    gram = thin_matmul(matrix.T, matrix)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean()
    nonzero = scale != 0
    identity = torch.eye(n, device=matrix.device, dtype=matrix.dtype)
    return torch.isclose(
        gram / torch.where(nonzero, scale, 1),
        nonzero * identity,
        atol=atol,
        rtol=1e-5,
    ).all()


def _scale_assumptions(
    factor: float | Float[torch.Tensor, " n_spatial_dims"] | Sequence[float],
    n_spatial_dims: int,
    dtype: torch.dtype,
) -> tuple[bool | None, bool | None]:
    """Whether a scale is invertible and a similarity, where knowable on the host.

    :func:`transform` otherwise tests both at runtime, and each test reads a
    device scalar back to the host. For Python factors, this applies the same
    tests to ``diag(factor)`` in Python arithmetic: ``|det| > 1e-10``, and the
    ``M.T @ M == c * I`` test of :func:`_is_similarity_transform`, with its
    tolerance for ``dtype``, the dtype the matrix is applied in. Factors that
    round to zero in ``dtype`` count as zero. They are otherwise unrounded, so
    the similarity test can differ from the runtime one for a factor that
    rounding to ``dtype`` moves across its tolerance. A scalar factor is an
    isotropic scale, hence a similarity, whatever its value. Products use
    ``*``, which overflows to ``inf`` as tensor arithmetic does, where Python's
    ``**`` raises :class:`OverflowError`.

    Returns
    -------
    tuple[bool or None, bool or None]
        ``(assume_invertible, assume_similarity)`` for :func:`transform`,
        with ``None`` where only the device values can tell.
    """
    if isinstance(factor, torch.Tensor):
        return None, (True if factor.ndim == 0 else None)
    # A value rounds to zero in dtype up to half its smallest subnormal. Rounding
    # each value through a CPU tensor instead would break torch.compile, where
    # .item() of a traced float is data-dependent.
    finfo = torch.finfo(dtype)
    underflow = finfo.tiny * finfo.eps / 2
    if isinstance(factor, numbers.Real):
        factor = factor if abs(factor) > underflow else 0.0
        return abs(math.prod([factor] * n_spatial_dims)) > 1e-10, True
    values = [v if abs(v) > underflow else 0.0 for v in map(float, factor)]
    peak = max(abs(v) for v in values)
    squares = [(v / peak) * (v / peak) if peak > 0 else v * v for v in values]
    mean = sum(squares) / len(squares)
    # _similarity_test's torch.isclose(..., I, atol, rtol=1e-5) bounds
    # each diagonal entry by atol + rtol * 1, with atol raised for 16-bit dtypes
    atol = max(1e-6, 2 * finfo.eps)
    is_similarity = mean == 0 or all(abs(s / mean - 1) <= atol + 1e-5 for s in squares)
    return abs(math.prod(values)) > 1e-10, is_similarity


### Public API ###


def transform(
    mesh: "Mesh",
    matrix: Float[torch.Tensor, "new_n_spatial_dims n_spatial_dims"],
    transform_point_data: bool | TensorDict | FieldSchema = False,
    transform_cell_data: bool | TensorDict | FieldSchema = False,
    transform_global_data: bool | TensorDict | FieldSchema = False,
    assume_invertible: bool | None = None,
    assume_similarity: bool | None = None,
) -> "Mesh":
    """Apply a linear transformation to the mesh.

    Call it as ``transform(mesh, ...)`` or as ``mesh.transform(...)``. The
    bound method supplies ``mesh`` automatically.

    Parameters
    ----------
    mesh : Mesh
        Input mesh to transform.
    matrix : Float[torch.Tensor, "new_n_spatial_dims n_spatial_dims"]
        Transformation matrix, shape :math:`(S', S)`.
    transform_point_data : bool or TensorDict or FieldSchema
        Controls transformation of ``point_data`` fields. ``True``
        transforms all compatible fields; ``False`` transforms none;
        a ``TensorDict`` (or ``dict``) with scalar bool leaves
        selectively transforms only the named fields. A
        :class:`~physicsnemo.mesh.fields.FieldSchema` transforms only the
        fields it declares, and raises if one has another rank. Its
        ``parity="odd"`` fields (pseudotensors such as vorticity), scalars
        included, also change sign if ``matrix`` has a negative determinant.
        Fields that the schema declares but the data lacks are skipped.
    transform_cell_data : bool or TensorDict or FieldSchema
        Same semantics as ``transform_point_data``, for ``cell_data``.
    transform_global_data : bool or TensorDict or FieldSchema
        Same semantics as ``transform_point_data``, for ``global_data``.
    assume_invertible : bool or None
        Controls cache propagation for square matrices:

        - ``True``: assume ``matrix`` is invertible and propagate caches
          (compile-safe). This is a promise, not a check. If ``matrix`` is in
          fact singular, the inverse-transpose step silently yields non-finite
          values instead of raising, so the propagated ``normals`` and ``areas``
          caches -- and anything derived from them, such as the sum of
          ``cell_areas`` -- come back as NaN. Use ``False`` or ``None`` unless
          you know the matrix is non-singular.
        - ``False``: assume ``matrix`` is singular and skip cache propagation
          (compile-safe). Caches are dropped and recomputed lazily on demand,
          which is always correct, just slower.
        - ``None`` (default): test ``abs(det(matrix)) > 1e-10`` at runtime and
          take one of the branches above. Safe for singular input, but the test
          reads a device scalar back to the host, which synchronizes on CUDA and
          may cause graph breaks under ``torch.compile``.
    assume_similarity : bool or None
        Whether ``matrix`` is a similarity, orthogonal up to a uniform scale
        (rotations, reflections, isotropic scales, and their compositions).
        Similarities preserve angles, so they exactly carry over the cached
        angle-weighted point normals of 2+ manifolds and the point measures of
        lower-dimensional quadrature, and the cell measures of zero-area cells:

        - ``True``: assume a similarity (compile-safe). This is a promise, not
          a check: for any other matrix the propagated point normals are
          silently inexact, and point measures and the measures of zero-area
          cells scale incorrectly.
        - ``False``: assume not a similarity (compile-safe). The point-normal
          cache is dropped and recomputed lazily on demand.
        - ``None`` (default): test ``M.T @ M == c * I`` at runtime, at most
          once, when the answer is needed. The test reads a device scalar back
          to the host, which synchronizes on CUDA. Under ``torch.compile``,
          the point-normal cache is dropped, and cell measures test on the
          device: a zero-area cell of another map gets a NaN measure.

    Returns
    -------
    Mesh
        New Mesh with transformed geometry and appropriately updated caches.

    Notes
    -----
    Explicit effective measures follow geometry independently of the ordinary
    field-transformation flags. Cell measures follow geometric measure ratios.
    Zero-area cells have none: a similarity scales them by a constant, and
    other maps raise ValueError. Point measures use their represented dimension
    for similarities and the determinant for full-dimensional square maps.
    Other point-measure maps require support geometry and raise ValueError. To
    retain reference measures explicitly, use
    ``mesh.with_points(new_points, preserve_measures=True)``.

    Cache Handling:

        - areas: For square invertible matrices:

            - Full-dimensional meshes: scaled by ``|det|``
            - Codimension-1 manifolds: per-element scaling using ``|det| * ||M^{-T} n||``
            - Higher codimension: invalidated
        - centroids: Always transformed
        - normals: For square invertible matrices, transformed by inverse-transpose
    """
    if not is_tracing():
        if matrix.ndim != 2:
            raise ValueError(f"matrix must be 2D, got shape {matrix.shape}")
        if matrix.shape[1] != mesh.n_spatial_dims:
            raise ValueError(
                f"matrix shape[1] must equal mesh.n_spatial_dims.\n"
                f"Got matrix.shape={matrix.shape}, mesh.n_spatial_dims={mesh.n_spatial_dims}"
            )

    ### thin_matmul would promote where a matrix product refuses mixed dtypes
    if matrix.dtype != mesh.points.dtype:
        raise ValueError(
            f"matrix dtype must equal the dtype of mesh.points.\n"
            f"Got matrix.dtype={matrix.dtype}, mesh.points.dtype={mesh.points.dtype}"
        )

    ### As column products: a float32 GEMM would run in TF32 where that is allowed
    new_points = thin_matmul(mesh.points, matrix.T)

    ### The similarity test reads a device scalar back to the host: run it at
    # most once, for whichever of normals and measures first needs it
    similarity = assume_similarity

    def is_similarity() -> bool:
        nonlocal similarity
        if similarity is None:
            similarity = _is_similarity_transform(matrix)
        return similarity

    ### Start from the cache policy for coordinate replacement: retain topology,
    # invalidate geometry, then opt individual transformed values back in below.
    transformed_mesh = mesh.with_points(new_points, preserve_measures=True)
    new_cache = transformed_mesh._cache

    ### Opt-in: areas and normals (only for square invertible matrices)
    if matrix.shape[0] == matrix.shape[1]:
        ### det and inv_ex need LU, which has no float16/bfloat16 kernels, and
        # |det| can overflow float16: work in at least float32, cast each result
        solve_dtype = torch.promote_types(matrix.dtype, torch.float32)
        solve_matrix = matrix.to(solve_dtype)
        det = solve_matrix.det()

        ### The runtime det test syncs (host readback of a cuda tensor).
        if assume_invertible is not None:
            is_invertible = assume_invertible
        else:
            is_invertible = bool(det.abs() > 1e-10)

        if is_invertible:
            det_sign = det.sign()
            det_abs = det.abs()

            ### Full-dimensional meshes: global area scaling
            if mesh.n_manifold_dims == mesh.n_spatial_dims:
                if (v := mesh._cache.get(("cell", "areas"), None)) is not None:
                    new_cache["cell", "areas"] = (v.to(solve_dtype) * det_abs).to(
                        v.dtype
                    )

            ### Codimension-1 manifolds: per-element area scaling via normals
            # Formula: area' = area * |det(M)| * ||M^{-T} n||
            elif mesh.codimension == 1:
                # Normals map by the inverse transpose: as rows, n' = n @ M^-1. One
                # small inverse and a product; on CUDA, solve_ex with millions of
                # right-hand sides is ~200x slower whenever its LU factorization pivots.
                if any(
                    mesh._cache.get((association, "normals"), None) is not None
                    for association in ("cell", "point")
                ):
                    inverse = torch.linalg.inv_ex(
                        solve_matrix, check_errors=False
                    ).inverse

                ### Cell (face) normals: the inverse-transpose law is exact per face.
                if (v := mesh._cache.get(("cell", "normals"), None)) is not None:
                    transformed = thin_matmul(v.to(solve_dtype), inverse)
                    norm_scale = transformed.norm(dim=-1)
                    if (areas := mesh._cache.get(("cell", "areas"), None)) is not None:
                        new_cache["cell", "areas"] = (
                            areas.to(solve_dtype) * det_abs * norm_scale
                        ).to(areas.dtype)
                    new_cache["cell", "normals"] = (
                        det_sign * safe_normalize(transformed, dim=-1)
                    ).to(v.dtype)

                ### Vertex (point) normals are a *weighted average* of incident
                # cell normals, so the inverse-transpose law applies to the average
                # only when M preserves the averaging weights. Area weighting (used
                # for 1-manifolds) is preserved under any invertible M, but the
                # angle / angle_area weighting used for 2+ manifolds is NOT preserved
                # by anisotropic maps (interior angles change). Only propagate when
                # the weighting is area-based (n_manifold_dims < 2) or M is a
                # similarity; otherwise drop the cache so point_normals recomputes
                # lazily and correctly. (Under torch.compile we conservatively skip
                # the similarity check -- a host sync -- and drop the cache to avoid
                # a graph break.)
                if (v := mesh._cache.get(("point", "normals"), None)) is not None and (
                    mesh.n_manifold_dims < 2
                    or (
                        assume_similarity
                        if assume_similarity is not None
                        else (not is_tracing() and is_similarity())
                    )
                ):
                    transformed = thin_matmul(v.to(solve_dtype), inverse)
                    new_cache["point", "normals"] = (
                        det_sign * safe_normalize(transformed, dim=-1)
                    ).to(v.dtype)

    ### Opt-in: centroids
    if (v := mesh._cache.get(("cell", "centroids"), None)) is not None:
        new_cache["cell", "centroids"] = thin_matmul(v, matrix.T)

    ### Transform user data if requested
    new_point_data = _maybe_transform_data(
        mesh.point_data, transform_point_data, matrix, mesh.n_spatial_dims, "point_data"
    )
    new_cell_data = _maybe_transform_data(
        mesh.cell_data, transform_cell_data, matrix, mesh.n_spatial_dims, "cell_data"
    )
    new_global_data = _maybe_transform_data(
        mesh.global_data,
        transform_global_data,
        matrix,
        mesh.n_spatial_dims,
        "global_data",
    )

    if (
        transform_point_data is not False
        or transform_cell_data is not False
        or transform_global_data is not False
    ):
        transformed_mesh = transformed_mesh.with_data(
            point_data=(new_point_data if transform_point_data is not False else None),
            cell_data=new_cell_data if transform_cell_data is not False else None,
            global_data=(
                new_global_data if transform_global_data is not False else None
            ),
        )

    from physicsnemo.mesh.calculus.measure import (
        _transform_cell_measures,
        _transform_point_measures,
    )

    _transform_cell_measures(
        mesh, transformed_mesh, matrix, assume_similarity, is_similarity
    )
    _transform_point_measures(
        mesh, transformed_mesh, matrix, assume_similarity, is_similarity
    )
    return transformed_mesh


def translate(
    mesh: "Mesh",
    offset: Float[torch.Tensor, " n_spatial_dims"] | Sequence[float],
) -> "Mesh":
    """Apply a translation to the mesh.

    Translation only affects point positions and centroids. Vector/tensor fields
    are unchanged by translation (they represent directions, not positions).

    Call it as ``translate(mesh, ...)`` or as ``mesh.translate(...)``. The
    bound method supplies ``mesh`` automatically.

    Parameters
    ----------
    mesh : Mesh
        Input mesh to translate.
    offset : Float[torch.Tensor, " n_spatial_dims"] or Sequence[float]
        Translation vector, shape :math:`(S,)`.

    Returns
    -------
    Mesh
        New Mesh with translated geometry.

    Notes
    -----
    Cache Handling:

        - areas: Unchanged
        - centroids: Translated
        - normals: Unchanged
    """
    offset = to_device(offset, mesh.points.device, mesh.points.dtype)

    if not is_tracing():
        if offset.shape[-1] != mesh.n_spatial_dims:
            raise ValueError(
                f"offset must have shape ({mesh.n_spatial_dims},), got {offset.shape}"
            )

    new_points = mesh.points + offset
    translated_mesh = mesh.with_points(
        new_points,
        preserve_measures=True,
        keep=(
            "topology",
            ("cell", "areas"),
            ("cell", "centroids"),
            ("cell", "normals"),
            ("point", "areas"),
            ("point", "normals"),
        ),
    )

    ### Centroids are translated
    if (v := mesh._cache.get(("cell", "centroids"), None)) is not None:
        translated_mesh._cache["cell", "centroids"] = v + offset

    return translated_mesh


def rotate(
    mesh: "Mesh",
    angle: float,
    axis: Float[torch.Tensor, " n_spatial_dims"]
    | Sequence[float]
    | Literal["x", "y", "z"]
    | None = None,
    center: Float[torch.Tensor, " n_spatial_dims"] | Sequence[float] | None = None,
    transform_point_data: bool | TensorDict | FieldSchema = False,
    transform_cell_data: bool | TensorDict | FieldSchema = False,
    transform_global_data: bool | TensorDict | FieldSchema = False,
    assume_valid_axis: bool = False,
) -> "Mesh":
    """Rotate the mesh about an axis by a specified angle.

    Call it as ``rotate(mesh, ...)`` or as ``mesh.rotate(...)``. The bound
    method supplies ``mesh`` automatically.

    Parameters
    ----------
    mesh : Mesh
        Input mesh to rotate.
    angle : float
        Rotation angle in radians (counterclockwise, right-hand rule).
    axis : Float[torch.Tensor, " n_spatial_dims"] or Sequence[float] or {"x", "y", "z"} or None
        Rotation axis vector. ``None`` for 2D, shape :math:`(3,)` for 3D.
        String literals ``"x"``, ``"y"``, ``"z"`` are converted to unit
        vectors ``(1,0,0)``, ``(0,1,0)``, ``(0,0,1)`` respectively.
    center : Float[torch.Tensor, " n_spatial_dims"] or Sequence[float] or None
        Center point for rotation. If ``None``, rotates about the origin.
    transform_point_data : bool or TensorDict or FieldSchema
        Controls transformation of ``point_data`` fields. See
        :func:`transform` for full semantics.
    transform_cell_data : bool or TensorDict or FieldSchema
        Same semantics as ``transform_point_data``, for ``cell_data``.
    transform_global_data : bool or TensorDict or FieldSchema
        Same semantics as ``transform_point_data``, for ``global_data``.
    assume_valid_axis : bool
        Skip the check that ``axis`` has non-zero length (compile-safe). Only
        an axis given as a device tensor benefits: checking it reads a device
        scalar back to the host, which synchronizes on CUDA, whereas an axis
        given as Python values or a string is checked on the host. This is a
        promise, not a check: a zero-length axis then gives a NaN rotation.

    Returns
    -------
    Mesh
        New Mesh with rotated geometry.

    Notes
    -----
    Cache Handling:

        - areas: Unchanged (rotation preserves volumes)
        - centroids: Rotated
        - normals: Rotated
    """
    R = rotation_matrix(
        angle=angle,
        axis=axis,
        n_spatial_dims=mesh.n_spatial_dims,
        device=mesh.points.device,
        dtype=mesh.points.dtype,
        assume_valid_axis=assume_valid_axis,
    )

    ### Handle center by translate-rotate-translate
    if center is not None:
        center = to_device(center, mesh.points.device, mesh.points.dtype)
        return translate(
            rotate(
                translate(mesh, -center),
                angle,
                axis,
                center=None,
                transform_point_data=transform_point_data,
                transform_cell_data=transform_cell_data,
                transform_global_data=transform_global_data,
                assume_valid_axis=assume_valid_axis,
            ),
            center,
        )

    return transform(
        mesh,
        matrix=R,
        transform_point_data=transform_point_data,
        transform_cell_data=transform_cell_data,
        transform_global_data=transform_global_data,
        assume_invertible=True,
        assume_similarity=True,
    )


def scale(
    mesh: "Mesh",
    factor: float | Float[torch.Tensor, " n_spatial_dims"] | Sequence[float],
    center: Float[torch.Tensor, " n_spatial_dims"] | Sequence[float] | None = None,
    transform_point_data: bool | TensorDict | FieldSchema = False,
    transform_cell_data: bool | TensorDict | FieldSchema = False,
    transform_global_data: bool | TensorDict | FieldSchema = False,
    assume_invertible: bool | None = None,
) -> "Mesh":
    """Scale the mesh by specified factor(s).

    Call it as ``scale(mesh, ...)`` or as ``mesh.scale(...)``. The bound method
    supplies ``mesh`` automatically.

    Parameters
    ----------
    mesh : Mesh
        Input mesh to scale.
    factor : float or Float[torch.Tensor, " n_spatial_dims"] or Sequence[float]
        Scale factor(s). Scalar for uniform, vector for non-uniform.
    center : Float[torch.Tensor, " n_spatial_dims"] or Sequence[float] or None
        Center point for scaling. If ``None``, scales about the origin.
    transform_point_data : bool or TensorDict or FieldSchema
        Controls transformation of ``point_data`` fields. See
        :func:`transform` for full semantics.
    transform_cell_data : bool or TensorDict or FieldSchema
        Same semantics as ``transform_point_data``, for ``cell_data``.
    transform_global_data : bool or TensorDict or FieldSchema
        Same semantics as ``transform_point_data``, for ``global_data``.
    assume_invertible : bool or None
        Controls cache propagation:

        - True: Assume all factors are non-zero, propagate caches (compile-safe)
        - False: Assume some factor is zero, skip cache propagation (compile-safe)
        - None: Check the determinant; on the host for Python factors, else at
          runtime (may cause graph breaks under torch.compile)

    Returns
    -------
    Mesh
        New Mesh with scaled geometry.

    Notes
    -----
    Cache Handling:

        - areas: Scaled correctly. For non-isotropic transforms of codimension-1
                 embedded manifolds, per-element scaling is computed using normals.
        - centroids: Scaled
        - normals: Transformed by inverse-transpose (direction adjusted, magnitude normalized)
    """
    M = scale_matrix(
        factor=factor,
        n_spatial_dims=mesh.n_spatial_dims,
        device=mesh.points.device,
        dtype=mesh.points.dtype,
    )

    ### Handle center by translate-scale-translate
    if center is not None:
        center = to_device(center, mesh.points.device, mesh.points.dtype)
        return translate(
            scale(
                translate(mesh, -center),
                factor,
                center=None,
                transform_point_data=transform_point_data,
                transform_cell_data=transform_cell_data,
                transform_global_data=transform_global_data,
                assume_invertible=assume_invertible,
            ),
            center,
        )

    is_invertible, is_similarity = _scale_assumptions(
        factor, mesh.n_spatial_dims, mesh.points.dtype
    )
    return transform(
        mesh,
        matrix=M,
        transform_point_data=transform_point_data,
        transform_cell_data=transform_cell_data,
        transform_global_data=transform_global_data,
        assume_invertible=is_invertible
        if assume_invertible is None
        else assume_invertible,
        assume_similarity=is_similarity,
    )
