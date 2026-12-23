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


"""Shared fixed-grid reservoir and checkpoint comparisons for restart tests."""

import json

from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepare_wells import prepare_well_corpus

from .analytic_fixture import fluid_spec
from .reservoir_cli_fixture import FIELD_OVERRIDES
from .test_experiment import _small
from .test_prepare_wells import _sources
from .test_prepared_field import _compose


def prepare_training(root, gas, *, mapping="fixed_native", region=False):
    """Generate three training, one validation and three test realizations."""
    geometry_options = {}
    prepare_options = []
    if mapping == "fixed_hydraulic":
        from .test_case_geometry_forecast import _GRIDS, _completion

        geometry_options = {
            "case_grids": (*_GRIDS, _GRIDS[3], _GRIDS[1]),
            "completion_ijk": _completion,
        }
        prepare_options = [
            "representation.geometry_policy=per_realization",
            "representation.mapping.property_policy=per_realization",
        ]
    if region:
        prepare_options.append(
            "case.inputs=[{name:rock,source:init,keyword:PERMX},{name:time,source:time}]"
        )
    fields, wells, raw = (root / k for k in ("fields", "wells", "raw"))
    _sources(
        raw,
        gas,
        populated_test=True,
        empty_cases=(4, 5, 6),
        feedback_inputs=True,
        count=7,
        **geometry_options,
    )
    prepare_reservoir_corpus(
        _compose(
            "prepare" if gas else "prepare_oil_water",
            [
                *FIELD_OVERRIDES,
                *prepare_options,
                f"case.simulation_root={raw}",
                f"case.corpus_root={fields}",
                "case.report_steps=[1,2,3,4,5]",
                "case.split_sizes=[3,1,3]",
                "split.held_out_cases=[case2,case3,case5]",
            ],
        )
    )
    fluid = root / "fluid.json"
    fluid.write_text(
        json.dumps(fluid_spec("three_phase_v1" if gas else "oil_water_v1"))
    )
    prepare_well_corpus(raw, fields, wells, feedback_fluid=fluid)
    return _compose(
        "train",
        [
            *_small(),
            f"case.corpus_root={fields}",
            f"case.well_root={wells}",
            f"case.run_root={root / 'run'}",
            f"mapping.mode={mapping}",
            "device=cpu",
            "well.feedback=analytic",
            "well.feedback_control_policy=declared",
            "case.feedback_scaling=observed_role",
            "well.head.width=4",
            "well.head.modes=2",
            "well.head.history=4",
            "well.head.decoder_width=4",
        ],
    )
