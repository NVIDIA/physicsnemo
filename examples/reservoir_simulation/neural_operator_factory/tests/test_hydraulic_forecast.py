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

"""Exercise per-realization hydraulic transfers and completion forecasts on shared IJK cells."""

import json

import pytest
import torch
from nof.data.prepare import prepare_reservoir_corpus
from nof.data.prepare_wells import prepare_well_corpus
from nof.experiment import evaluate
from nof.field import build_field_operator, open_field_dataset

from .analytic_fixture import fluid_spec
from .reservoir_cli_fixture import FIELD_OVERRIDES
from .test_experiment import _small
from .test_feedback_preparation import (
    _check_learned_well_training,
    _check_well_loss_gradients,
)
from .test_fno3d import _small_fno
from .test_prepare_wells import _sources
from .test_prepared_field import _compose


@pytest.fixture(
    scope="module", params=[False, True], ids=["oil-water", "oil-water-gas"]
)
def hydraulic_corpus(tmp_path_factory, request):
    """Give three simulator realizations the same cells and different X-face conductance."""
    gas = request.param
    root = tmp_path_factory.mktemp("hydraulic")
    raw, fields, wells = (root / name for name in ("raw", "fields", "wells"))
    _sources(
        raw,
        gas,
        populated_test=True,
        feedback_inputs=True,
        transmissibility=[{"TRANX": [value] * 7} for value in (0, 1, 16)],
    )
    args = [
        *FIELD_OVERRIDES,
        f"case.simulation_root={raw}",
        f"case.corpus_root={fields}",
        "case.report_steps=[1,2,3,4,5]",
        "case.split_sizes=[1,1,1]",
        "representation.mapping.property_policy=per_realization",
    ]
    prepare_reservoir_corpus(_compose("prepare" if gas else "prepare_oil_water", args))
    fluid = root / "fluid.json"
    fluid.write_text(
        json.dumps(fluid_spec("three_phase_v1" if gas else "oil_water_v1"))
    )
    prepare_well_corpus(raw, fields, wells, feedback_fluid=fluid)
    return fields, wells, gas


def test_same_cells_distinct_flow_paths(hydraulic_corpus):
    """A closed face stays closed after rebinding the model across held-out realizations."""
    fields, _, _ = hydraulic_corpus
    datasets = [
        open_field_dataset(fields, "fixed_hydraulic", split=s)
        for s in ("val", "train", "test")
    ]
    arch = _compose("field", ["model=fno3d"])["arch"]
    operator = build_field_operator(arch, datasets[1], mode="fixed_hydraulic")
    high_side = datasets[0].grid.logical_indices[:, 0] == 1
    indicator = high_side.float().reshape(1, -1, 1, 1)

    def transfer(data):
        mapping = operator.for_case(data, data.case_names[0]).mapping
        return mapping.decode(mapping.encode(indicator)).flatten()

    closed, opened, stronger = (transfer(data) for data in datasets)
    torch.testing.assert_close(closed, indicator.flatten())
    assert opened[~high_side].max() > 0
    assert not torch.allclose(opened, stronger)
    torch.testing.assert_close(transfer(datasets[0]), closed, atol=0, rtol=0)


@pytest.mark.parametrize("model_options", [_small_fno, _small], ids=["fno3d", "tno"])
@pytest.mark.parametrize("feedback", ["analytic", "off"])
def test_hydraulic_learned_wells(hydraulic_corpus, tmp_path, model_options, feedback):
    """Train on one conductance graph and restore on a different held-out realization."""
    fields, wells, gas = hydraulic_corpus
    run = tmp_path / "run"
    report = _check_learned_well_training(
        fields, wells, gas, run, "fixed_hydraulic", feedback, model_options
    )
    assert report["identity"]["hydraulic_mapping"]["transmissibility_cutoff"] == 0.0
    if feedback == "analytic" and model_options is _small_fno:
        checkpoint = torch.load(run / "best.pt", weights_only=True)
        checkpoint["spec"]["mapping"]["transmissibility_cutoff"] = 2.0
        torch.save(checkpoint, run / "best.pt")
        with pytest.raises(ValueError, match="selected checkpoint"):
            evaluate(
                {
                    "case": {
                        "corpus_root": fields,
                        "well_root": wells,
                        "run_root": run,
                    },
                    "device": "cpu",
                    "split": "test",
                }
            )


def test_hydraulic_completion_loss_gradient(hydraulic_corpus, tmp_path):
    """Differentiate the learned responses through hydraulic decoding into the field operator."""
    fields, wells, _ = hydraulic_corpus
    _check_well_loss_gradients(fields, wells, tmp_path / "run", "fixed_hydraulic")
