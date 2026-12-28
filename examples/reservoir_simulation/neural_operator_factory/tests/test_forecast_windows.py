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


"""Check causal grid histories, scheduled query times and partial output blocks."""

import json

import pytest
import torch
from check_field_model import main as check_field
from nof.field import build_field_operator, open_field_dataset
from nof.forecast import run_forecast_epoch
from nof.models import build_field_model
from omegaconf import OmegaConf

from .test_experiment import _small
from .test_fno3d import _prepare
from .test_mionet import _mionet
from .test_prepared_field import _compose


@pytest.mark.parametrize("history,horizon", [(3, 1), (1, 2), (3, 2), (2, 7)])
@pytest.mark.parametrize("options", [_small, _mionet], ids=["projection", "queries"])
def test_forecast_blocks(tmp_path, monkeypatch, history, horizon, options):
    """Use the real clock, never future labels, and train on every valid output once."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    data = open_field_dataset(root, "dense", split="train")
    cfg = _compose(
        "train",
        [
            *options(),
            "well=off",
            "mapping.mode=dense",
            f"arch.input_window={history}",
            f"arch.output_window={horizon}",
        ],
    )
    torch.manual_seed(42)
    model = build_field_operator(cfg["arch"], data, **cfg["mapping"])
    forcing, targets, days = data.load_forecast_case(0)
    clock = torch.tensor([0.0, 0.1, 0.2, 0.5, 0.7, 1.0])
    forcing[..., data.input_channel_names.index("time")] = clock
    monkeypatch.setattr(data, "load_forecast_case", lambda _: (forcing, targets, days))

    def trace(optimizer=None):
        blocks = []

        def observe(_module, _args, kwargs, output):
            if optimizer is not None:
                output.retain_grad()
            blocks.append((kwargs["target_times"], output))

        with model.register_forward_hook(observe, with_kwargs=True):
            run_forecast_epoch(model, data, device="cpu", optimizer=optimizer)
        return blocks

    forecast = trace()
    assert len(forecast) == len(range(1, len(clock), horizon))
    targets[..., 1:, :] += 100
    for (_, before), (_, after) in zip(forecast, trace(), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    training = trace(torch.optim.SGD(model.parameters(), lr=0.0))
    for lead, (times, output) in zip(
        range(1, len(clock), horizon), training, strict=True
    ):
        scheduled = clock[lead : lead + horizon]
        fixed = options is _small
        torch.testing.assert_close(times, scheduled[:1] if fixed else scheduled)
        assert output.shape[-2] == (horizon if fixed else len(scheduled))
        gradients = output.grad.flatten(0, -3).abs().sum(dim=(0, 2))
        assert torch.isfinite(gradients).all()
        assert (gradients > 0).tolist() == [
            i < len(scheduled) for i in range(len(gradients))
        ]


@pytest.mark.parametrize("name", ["xdeeponet", "mionet"])
def test_check_partial_window(tmp_path, capsys, name):
    """The field check should describe only the available reports, like evaluation."""
    root = _prepare(tmp_path, ("pressure", "swat"))
    options = [item for item in _small() if item.startswith("arch.")]
    cfg = _compose(
        "field",
        [
            f"model={name}",
            *options,
            "arch.input_window=2",
            "arch.output_window=7",
            f"case.corpus_root={root}",
        ],
    )
    check_field(OmegaConf.create(cfg))
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["forecast_steps"] == [1, 2, 3, 4, 5]
    assert report["active_output_shape"] == [1, 7, 5, 2]


def test_compiled_history_contract():
    """Distinguish histories even if different time/channel shapes pack to the same width."""
    arch = _compose("train", _small())["arch"]
    arch.update(input_window=2, output_window=3)
    torch.manual_seed(42)
    model = build_field_model(arch).eval()
    first = torch.randn(1, 3, 3, 3, 2, 2, requires_grad=True)
    second = torch.randn_like(first, requires_grad=True)
    times = torch.tensor([0.25])
    expected = model(first, x_branch2=second, target_times=times)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    result = compiled(first, x_branch2=second, target_times=times)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    for grad in torch.autograd.grad(result.square().sum(), (first, second)):
        for slot in grad.unbind(-2):
            assert torch.isfinite(slot).all() and slot.abs().sum() > 0
    invalid = first.flatten(-2).unsqueeze(-2)
    for x, y, t, reason in (
        (invalid, second, times, "primary input window"),
        (first, invalid, times, "secondary input window"),
        (first, second, times.repeat(4), "scheduled target times"),
    ):
        with pytest.raises(ValueError, match="Expected tensor of shape"):
            model(x, x_branch2=y, target_times=t)
        with pytest.raises((AssertionError, RuntimeError), match=reason):
            compiled(x, x_branch2=y, target_times=t)


def test_window_configuration():
    """Keep implicit one-step projection and reject ambiguous multi-report layouts."""
    arch = _compose("train", _small())["arch"]
    del arch["output_window"]
    model = build_field_model(arch)
    assert model.output_window == model.temporal_head.out_features == 1
    model.set_output_window(3)
    assert model.output_window == model.temporal_head.out_features == 3
    for key in ("input_window", "output_window"):
        for bad in (0, True, 1.5):
            with pytest.raises(ValueError, match=key):
                build_field_model({**arch, key: bad})
    arch.update(input_window=2)
    with pytest.raises(ValueError, match="previous-state branch"):
        build_field_model({**arch, "branch2": None})
    arch["trunk"].update(input_type="grid", query_layout="aligned_grid")
    with pytest.raises(ValueError, match="shared time trunk"):
        build_field_model(arch)
