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

"""Small, explicitly tabulated fluid systems for analytic feedback tests."""


def fluid_spec(phase_profile):
    """Build unit-FVF fluids and linear relative permeabilities in metric units."""
    pvt = {"DENSITY": [800.0, 1000.0], "PVTW": [200.0, 1.0, 0.0, 1.0, 0.0]}
    scal = {"SWOF": [[0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]]}
    if phase_profile == "oil_water_v1":
        pvt["PVDO"] = [[100.0, 1.0, 1.0], [350.0, 1.0, 1.0]]
    else:
        pvt["DENSITY"].append(1.0)
        pvt.update(
            PVTO=[
                [10.0, [[100.0, 1.0, 1.0], [400.0, 1.0, 1.0]]],
                [50.0, [[300.0, 1.0, 1.0], [450.0, 1.0, 1.0]]],
            ],
            PVTG=[
                [100.0, [[0.002, 1.0, 1.0], [0.0, 1.0, 1.0]]],
                [350.0, [[0.004, 1.0, 1.0], [0.0, 1.0, 1.0]]],
            ],
        )
        scal["SGOF"] = [[0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
    return {
        "schema_version": 1,
        "unit_system": "METRIC",
        "phase_profile": phase_profile,
        "pvt_regions": {"1": pvt},
        "scal_regions": {"1": scal},
    }
