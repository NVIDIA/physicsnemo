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

import pytest
import torch

from physicsnemo.distributed import DistributedManager
from physicsnemo.optim import ExponentialMovingAverage
from physicsnemo.utils import load_checkpoint, save_checkpoint


def _model(device="cpu") -> torch.nn.Module:
    """Two parameters, float32 and float64, at values exact in both, and a buffer."""
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(torch.tensor([1.0, -2.0], device=device))
    model.b = torch.nn.Parameter(
        torch.tensor([[4.0]], dtype=torch.float64, device=device)
    )
    model.register_buffer("count", torch.tensor(3.0, device=device))
    return model


def _averages(ema: ExponentialMovingAverage) -> list[torch.Tensor]:
    return [a.clone() for a in ema.buffers()]


def test_update_is_the_hand_computation(device):
    """After ``t`` updates each average is the bias-corrected exponential moving
    average of its parameter, in the parameter's dtype: the parameter after update
    ``s`` weighs ``(1 - decay) * decay**(t - s)``, normalized to sum to one. So the
    first update copies the parameters, and the weights at construction take no
    part. Buffers are not averaged."""
    model = _model(device)
    ema = ExponentialMovingAverage(model, 0.75)
    assert ema.names == ["a", "b"]
    seen = []
    for a, b in [([5.0, 2.0], 0.0), ([1.0, 6.0], 8.0), ([-3.0, 2.0], 4.0)]:
        with torch.no_grad():
            model.a.copy_(torch.tensor(a))
            model.b.fill_(b)
        ema.update()
        seen.append([p.detach().clone() for p in model.parameters()])
        averages = _averages(ema)
        assert len(averages) == 2
        if len(seen) == 1:
            assert all(torch.equal(x, y) for x, y in zip(averages, seen[0]))
        w = [0.25 * 0.75 ** (len(seen) - s) for s in range(1, len(seen) + 1)]
        for i, got in enumerate(averages):
            want = sum(ws * x[i].double() for ws, x in zip(w, seen)) / sum(w)
            assert got.dtype == seen[0][i].dtype
            torch.testing.assert_close(got.double(), want, rtol=1e-6, atol=1e-6)
    assert ema.num_updates == 3
    assert all(not a.requires_grad for a in ema.buffers())
    assert list(ema.parameters()) == []


def test_swap_round_trip_and_copy_to():
    """Inside ``swapped`` the model holds the averages, after it its own weights
    again, bitwise. ``copy_to`` leaves the averages in the model."""
    model = _model()
    ema = ExponentialMovingAverage(model, 0.5)
    ema.update()
    with torch.no_grad():
        model.a.add_(2.0)
    ema.update()
    weights = [p.detach().clone() for p in model.parameters()]
    averages = _averages(ema)
    assert not torch.equal(weights[0], averages[0])
    with ema.swapped():
        assert all(torch.equal(p, a) for p, a in zip(model.parameters(), averages))
    assert all(torch.equal(p, w) for p, w in zip(model.parameters(), weights))
    assert all(torch.equal(a, b) for a, b in zip(ema.buffers(), averages))
    ### A block that raises still gives the model its own weights back.
    with pytest.raises(RuntimeError, match="validation failed"):
        with ema.swapped():
            raise RuntimeError("validation failed")
    assert all(torch.equal(p, w) for p, w in zip(model.parameters(), weights))
    assert all(torch.equal(a, b) for a, b in zip(ema.buffers(), averages))
    ema.copy_to()
    assert all(torch.equal(p, a) for p, a in zip(model.parameters(), averages))


def test_state_dict_round_trip_and_refusal():
    """The state holds only the averages, the parameter names and the number of
    updates. Another EMA of the same model loads it, and an EMA of another model
    refuses it."""
    model = _model()
    ema = ExponentialMovingAverage(model, 0.5)
    with torch.no_grad():
        model.a.add_(2.0)
    ema.update()
    state = ema.state_dict()
    assert sorted(state) == ["_extra_state", "average_0", "average_1"]
    twin = ExponentialMovingAverage(_model(), 0.5)
    twin.load_state_dict(state)
    assert twin.num_updates == 1
    assert all(torch.equal(a, b) for a, b in zip(twin.buffers(), ema.buffers()))
    renamed = torch.nn.Module()
    renamed.x, renamed.y = model.a, model.b
    for other in (renamed, torch.nn.Linear(1, 1)):
        with pytest.raises(ValueError, match="averages of other parameters"):
            ExponentialMovingAverage(other, 0.5).load_state_dict(state)


def test_ddp_is_unwrapped():
    """A DDP wrapper is unwrapped, so the names are the module's own."""
    model = _model()

    class FakeDDP(torch.nn.parallel.DistributedDataParallel):
        def __init__(self, module):
            torch.nn.Module.__init__(self)
            self.module = module

    assert ExponentialMovingAverage(FakeDDP(model), 0.5).names == ["a", "b"]


def test_compile_is_unwrapped():
    """A torch.compile wrapper is unwrapped, so an EMA built on a compiled model
    loads into one built on the plain model."""
    model = _model()
    compiled = ExponentialMovingAverage(torch.compile(model), 0.5)
    assert compiled.names == ["a", "b"]
    ExponentialMovingAverage(model, 0.5).load_state_dict(compiled.state_dict())


def test_rejects_a_model_without_parameters():
    """A model with no parameters is a ValueError, not an unpacking error."""
    with pytest.raises(ValueError, match="no parameters"):
        ExponentialMovingAverage(torch.nn.ReLU(), 0.5)


@pytest.mark.parametrize("decay", [1.0, -0.1, float("nan"), True, "0.9"])
def test_rejects_a_decay_outside_0_1(decay):
    """A decay that is not a number in [0, 1) is a ValueError."""
    with pytest.raises(ValueError, match="decay must be a number in"):
        ExponentialMovingAverage(_model(), decay)


def _train(model, optimizer, ema, ks):
    """SGD steps on a squared error of ``model`` at ``[k, 1]``, each followed by
    an EMA update."""
    for k in ks:
        optimizer.zero_grad()
        ((model(torch.tensor([[k, 1.0]])).sum() - 1.0) ** 2).backward()
        optimizer.step()
        ema.update()


def _setup(seed):
    torch.manual_seed(seed)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    return model, optimizer, ExponentialMovingAverage(model, 0.9)


def test_save_and_resume_through_the_checkpoint_api_continue_bitwise(tmp_path):
    """Three steps, ``save_checkpoint(models=[model, ema])``, a resume into a fresh
    model and three more steps are six steps straight, bitwise: the weights, the
    averages and the optimizer. The model's file holds the trained weights, and
    the EMA's file the averages."""
    if not DistributedManager.is_initialized():
        DistributedManager.initialize()
    straight, opt, ema = _setup(0)
    _train(straight, opt, ema, range(6))

    first, opt1, ema1 = _setup(0)
    _train(first, opt1, ema1, range(3))
    save_checkpoint(tmp_path, models=[first, ema1], optimizer=opt1, epoch=1)
    saved = torch.load(tmp_path / "Linear.0.1.pt")
    assert all(torch.equal(saved[n], p) for n, p in first.named_parameters())
    saved = torch.load(tmp_path / "ExponentialMovingAverage.0.1.pt")
    assert saved["_extra_state"] == {"names": ["weight", "bias"], "num_updates": 3}
    assert all(
        torch.equal(saved[f"average_{i}"], a) for i, a in enumerate(ema1.buffers())
    )

    resumed, opt2, ema2 = _setup(1)
    assert load_checkpoint(tmp_path, models=[resumed, ema2], optimizer=opt2) == 1
    _train(resumed, opt2, ema2, range(3, 6))
    for a, b in zip(straight.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b)
    for a, b in zip(ema.buffers(), ema2.buffers(), strict=True):
        assert torch.equal(a, b)
    s, r = opt.state_dict()["state"], opt2.state_dict()["state"]
    assert all(torch.equal(s[i]["momentum_buffer"], r[i]["momentum_buffer"]) for i in s)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_update_swap_and_copy_do_not_sync_with_the_device():
    """``update``, ``swapped`` and ``copy_to`` raise no sync under torch's sync
    debug mode."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1)).cuda()
    ema = ExponentialMovingAverage(model, 0.9)
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        ema.update()
        with ema.swapped():
            pass
        ema.copy_to()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
