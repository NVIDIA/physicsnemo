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

"""
Recipe-local mesh transforms that the library does not provide.

Registered into the global datapipe component registry, so the classes can be
referenced via ``${dp:...}`` short names in Hydra YAML configs. Import this
module before Hydra instantiation (``src/datasets.py`` does this at import
time, like :mod:`nondim` and :mod:`sdf`).
"""

from __future__ import annotations

from tensordict import TensorDict

from physicsnemo.datapipes.registry import register
from physicsnemo.datapipes.transforms.mesh.base import MeshTransform
from physicsnemo.mesh import DomainMesh, Mesh


@register()
class StandardizeGlobalLeaf(MeshTransform):
    r"""Write a standardized copy of a ``global_data`` leaf.

    ``global_data[output_field] = (global_data[field] - mean) / std``, where
    ``mean`` and ``std`` are constants of the dataset, so every case gets the
    same map. The source leaf stays, and an existing ``output_field`` is
    refused. On a ``DomainMesh`` this reads and writes the domain-level
    ``global_data``, which the recipe's ``forward_kwargs`` read. The library's
    ``NormalizeMeshFields(association="global_data")`` instead standardizes in
    place, and only in the sub-meshes' ``global_data``.

    Parameters
    ----------
    field : str
        The ``global_data`` leaf to read.
    output_field : str
        The new ``global_data`` leaf to write.
    mean, std : float
        The standardization constants. ``std`` must be positive.
    """

    def __init__(self, field: str, output_field: str, mean: float, std: float):
        super().__init__()
        if std <= 0:
            raise ValueError(f"StandardizeGlobalLeaf: std must be positive, got {std}")
        self.field, self.output_field = str(field), str(output_field)
        self.mean, self.std = float(mean), float(std)

    def _write(self, global_data: TensorDict) -> TensorDict:
        if self.output_field in global_data.keys():
            raise ValueError(
                f"StandardizeGlobalLeaf: global_data already has {self.output_field!r}"
            )
        value = global_data[self.field].float()
        new_gd = global_data.clone()
        new_gd[self.output_field] = (value - self.mean) / self.std
        return new_gd

    def __call__(self, mesh: Mesh) -> Mesh:
        return mesh.with_data(global_data=self._write(mesh.global_data))

    def apply_to_domain(self, domain: DomainMesh) -> DomainMesh:
        """Standardize in the domain-level ``global_data``."""
        return DomainMesh(
            interior=domain.interior,
            boundaries=domain.boundaries,
            global_data=self._write(domain.global_data),
        )

    def extra_repr(self) -> str:
        return f"{self.output_field} = ({self.field} - {self.mean}) / {self.std}"
