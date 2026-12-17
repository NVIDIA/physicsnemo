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

"""Sample-conditioned slice prototypes (the routing of every slice block): parameter
accounting, exactness of the centered, scale-bounded construction and
collapse-proofness. The model's contracts with them are test_isla.py's and
test_isla_conditions.py's."""

import torch

from physicsnemo.experimental.models.isla import ISLA
from physicsnemo.experimental.models.isla._blocks import _RoutingLogits

KW = dict(
    output_schema={"p": {"rank": 0}, "v": {"rank": 1}},
    boundary_schemas={"wall": {}},
    global_schema={"g": {"rank": 1}},
    hidden=32,
    n_layers=2,
    n_slices=8,
)


def test_prototypes_depend_on_the_sample_and_are_accounted_for():
    """The prototypes change with the tokens, the logits stay within the temperature,
    and each block's routing holds S x H seeds, two H x H maps and one gain."""
    torch.manual_seed(0)
    rl = _RoutingLogits(16, 4)
    x1, x2 = torch.randn(1, 50, 16), torch.randn(1, 50, 16)
    lw = torch.zeros(1, 50, 1)
    p1, p2 = rl.prototypes(x1, lw), rl.prototypes(x2, lw)
    assert p1.shape == (1, 4, 16) and not torch.allclose(p1, p2)
    assert rl(x1, lw).abs().max() <= 10.0 + 1e-5  # bounded by the temperature
    # per block: the seeds (S x H), the key and value maps (2 H^2) and the gain
    n_routing = sum(p.numel() for b in ISLA(**KW).blocks for p in b.assign.parameters())
    assert n_routing == KW["n_layers"] * (
        KW["n_slices"] * KW["hidden"] + 2 * KW["hidden"] ** 2 + 1
    )


def test_centered_prototypes_are_centered_and_scale_bounded():
    """The prototypes' offsets from the seeds have zero mean over the slices, and
    their RMS is the unbounded offset's squashed below g times the seeds' RMS."""
    torch.manual_seed(0)
    rl = _RoutingLogits(16, 4).eval()
    x = torch.randn(2, 50, 16)
    lw = torch.randn(2, 50, 1)
    with torch.no_grad():
        delta = rl.prototypes(x, lw) - rl.weight[None]  # (B, S, H)
        # the unbounded centered term, recomputed from the module's own maps
        att = torch.softmax(
            torch.einsum("sh,bnh->bsn", rl.weight, rl.k_proj(x)) * rl.scale
            + lw[..., 0][:, None, :],
            -1,
        )
        raw = torch.einsum("bsn,bnh->bsh", att, rl.v_proj(x))
        raw = raw - raw.mean(dim=1, keepdim=True)
    assert delta.shape == (2, 4, 16)
    torch.testing.assert_close(delta.mean(dim=1), torch.zeros(2, 16), rtol=0, atol=1e-5)
    rms_delta = delta.square().mean(dim=(1, 2)).sqrt()
    rms_raw = raw.square().mean(dim=(1, 2)).sqrt()
    bound = rl.gain * rl.weight.square().mean().sqrt()
    torch.testing.assert_close(
        rms_delta, bound * rms_raw / (rms_raw + bound), rtol=1e-4, atol=0
    )
    assert (rms_delta <= bound).all()  # saturates at g rms(seeds)


def test_centered_prototypes_equal_the_seeds_on_identical_tokens():
    """When every token is the same, every slice reads the same value, so the
    centered offsets vanish and the prototypes are the seeds: the routing cannot
    collapse to one slice."""
    torch.manual_seed(0)
    rl = _RoutingLogits(16, 4).eval()
    x = (
        torch.randn(1, 1, 16).expand(1, 50, 16).clone()
    )  # every token identical: one value for every seed
    lw = torch.randn(1, 50, 1)
    with torch.no_grad():
        protos = rl.prototypes(x, lw)
    torch.testing.assert_close(
        protos, rl.weight[None].expand_as(protos), rtol=0, atol=1e-6
    )


def test_a_negative_gain_bounds_the_prototypes_as_its_magnitude_does():
    """The bound reads the gain's magnitude. With the gain itself, the quotient
    ``b / (rms(Delta_c) + b)``, ``b = g rms(seeds)``, has a pole at
    ``g = -rms(Delta_c) / rms(seeds)``, a different gain for each sample: there the
    sample's prototypes are infinite, and between two samples' poles they leave the
    seeds by many times ``|g| rms(seeds)``. With the magnitude every gain (each
    sample's pole, gains beyond them all, zero) gives finite prototypes within
    ``|g| rms(seeds)`` of the seeds in rms, with a finite gradient, and a positive
    gain gives the prototypes of the formula with the gain itself, bit for bit."""
    torch.manual_seed(21)
    rl = _RoutingLogits(32, 12).double()
    spread = torch.tensor([1.0, 0.3, 2.5], dtype=torch.float64)[:, None, None]
    x = torch.randn(3, 70, 32, dtype=torch.float64) * spread
    lw = torch.log(torch.rand(3, 70, 1, dtype=torch.float64) + 0.1)
    with torch.no_grad():
        att = torch.softmax(
            torch.einsum("sh,bnh->bsn", rl.weight, rl.k_proj(x)) * rl.scale
            + lw[..., 0][:, None, :],
            -1,
        )
        raw = torch.einsum("bsn,bnh->bsh", att, rl.v_proj(x))
        raw = raw - raw.mean(dim=1, keepdim=True)
        rms_raw = raw.square().mean(dim=(1, 2), keepdim=True).sqrt()
        rms_seeds = rl.weight.square().mean().sqrt()
        poles = (-rms_raw / rms_seeds).flatten()
        for gain in (*poles.tolist(), -0.5, -3.0, -1e-3, 0.0, 0.1, 0.02):
            rl.gain.fill_(gain)
            protos = rl.prototypes(x, lw)
            assert torch.isfinite(protos).all(), gain
            left = (protos - rl.weight).square().mean(dim=(1, 2)).sqrt()
            assert (left <= abs(gain) * rms_seeds * (1 + 1e-12)).all(), gain
            if gain > 0:
                bound = rl.gain * rms_seeds
                assert torch.equal(
                    protos, rl.weight[None] + raw * (bound / (rms_raw + bound))
                )
    rl.gain.data.fill_(poles[0].item() + 1e-6)
    x.requires_grad_()
    rl.prototypes(x, lw).square().sum().backward()
    assert torch.isfinite(rl.gain.grad) and rl.gain.grad.abs() < 1e3
    assert torch.isfinite(x.grad).all()
