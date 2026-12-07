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

"""The slice block's update without gradients (the readback folded into the broadcast
layer) against its update with gradients (the unfolded form training runs)."""

import pytest
import torch
import torch.nn.functional as F

from physicsnemo.experimental.models.isla._blocks import _gelu_product, _SliceBlock
from test.experimental.models.isla._marks import requires_cuda


def _block_and_inputs(batch=2, n_cells=300, n_points=500, hidden=64, n_slices=16):
    torch.manual_seed(0)
    block = _SliceBlock(hidden, n_slices, 1).double()

    def unit(*shape):
        return F.normalize(torch.randn(*shape, dtype=torch.float64), dim=-1)

    cells = (
        torch.randn(batch, n_cells, hidden, dtype=torch.float64),
        torch.zeros(batch, n_cells, 1, dtype=torch.float64),
        torch.randn(batch, n_cells, 3, dtype=torch.float64),
        unit(batch, n_cells, 3),
        unit(batch, n_cells, 1, 3),
    )
    points = (
        torch.randn(batch, n_points, hidden, dtype=torch.float64),
        torch.randn(batch, n_points, 3, dtype=torch.float64),
        unit(batch, n_points, 3),
        unit(batch, n_points, 1, 3),
    )
    return block, cells, points


def test_the_folded_update_is_the_unfolded_one():
    """Without gradients, the block's forward and its passive read equal the ones with
    gradients to float64 rounding, and each point's read depends on its own row only."""
    block, (h, log_w, r, n_hat, g_hat), (hq, rq, nq, gq) = _block_and_inputs()
    out, slices = block(h, log_w, r, n_hat, g_hat, 1e-12, slices=True)
    read = block.read(hq, slices, rq, nq, gq, 1e-12)
    with torch.no_grad():
        out_folded, slices_folded = block(h, log_w, r, n_hat, g_hat, 1e-12, slices=True)
        read_folded = block.read(
            hq, tuple(t.detach() for t in slices), rq, nq, gq, 1e-12
        )
        read_rows = block.read(
            hq[:, :7],
            tuple(t.detach() for t in slices),
            rq[:, :7],
            nq[:, :7],
            gq[:, :7],
            1e-12,
        )

    def close(unfolded, folded, h_in):
        return (unfolded.detach() - folded).abs().max() <= 1e-13 * (
            unfolded.detach() - h_in
        ).abs().max()

    assert (
        close(out, out_folded, h)
        and close(read, read_folded, hq)
        and close(read[:, :7], read_rows, hq[:, :7])
    )
    assert all(torch.equal(a.detach(), b) for a, b in zip(slices, slices_folded))


def test_the_update_with_gradients_keeps_training_arithmetic():
    """With gradients, the update is the unfolded broadcast of [h_n, point_mix @ z,
    geo_feat(pooled)], op for op, so training's results are those of before the fold."""
    block, _, (hq, *_) = _block_and_inputs(batch=1)
    z = torch.randn(1, 16, 64, dtype=torch.float64)
    point_mix = torch.softmax(torch.randn(1, 500, 16, dtype=torch.float64), dim=-1)
    pooled = torch.randn(1, 500, block.n_geo, dtype=torch.float64)
    h_n = block.norm_assign(hq)
    back = torch.einsum("bns,bsh->bnh", point_mix, z)
    h = hq + block.broadcast(torch.cat([h_n, back, block.geo_feat(pooled)], dim=-1))
    expected = h + block.mlp(block.norm_mlp(h))
    assert torch.equal(block._update(hq, h_n, point_mix, pooled, z), expected)


def test_the_folded_read_under_bf16_autocast():
    """Under bfloat16 autocast (training's validation), the folded read keeps the unfolded
    one's dtype and agrees with it to bfloat16 rounding of the update."""
    block, cells, points = _block_and_inputs()
    block = block.float()
    (h, log_w, r, n_hat, g_hat), (hq, rq, nq, gq) = (
        [t.float() for t in cells],
        [t.float() for t in points],
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, slices = block(h, log_w, r, n_hat, g_hat, 1e-12, slices=True)
        slices = tuple(t.detach() for t in slices)
        unfolded = block.read(hq, slices, rq, nq, gq, 1e-12).detach()
        with torch.no_grad():
            folded = block.read(hq, slices, rq, nq, gq, 1e-12)
    assert folded.dtype == unfolded.dtype
    eps = torch.finfo(torch.bfloat16).eps
    assert (folded - unfolded).abs().max() <= 4 * eps * (unfolded - hq).abs().max()


def test_the_folded_update_concatenates_in_the_products_dtype():
    """Under bfloat16 autocast the folded update rounds h_n, point_mix and the broadcast
    weight's state part to bfloat16 before its concatenations, which the product rounded
    them to anyway: in eager mode it equals the float32-concatenation form bit for bit."""
    block, _, (hq, *_) = _block_and_inputs(batch=1)
    block, hq = block.float(), hq.float()
    z = torch.randn(1, 16, 64)
    point_mix = torch.softmax(torch.randn(1, 500, 16), dim=-1)
    pooled = torch.randn(1, 500, block.n_geo)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        h_n = block.norm_assign(hq)
        w_h, w_b, w_g = block.broadcast.weight.split([64, 64, block.geo_width], dim=1)
        w = torch.cat([w_h.T[None], torch.einsum("bsh,oh->bso", z, w_b)], dim=1)
        x = torch.cat([h_n, point_mix], dim=-1)
        geo = F.linear(pooled, w_g @ block.geo_feat.weight)
        h = hq + (
            torch.matmul(x, w)
            + geo
            + (block.broadcast.bias + w_g @ block.geo_feat.bias)
        )
        expected = h + block.mlp(block.norm_mlp(h))
        assert x.dtype == torch.float32 and h_n.dtype == torch.float32
        assert torch.equal(block._update(hq, h_n, point_mix, pooled, z), expected)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_fused_gelu_product_is_the_mlp_up_to_rounding(dtype):
    """In prediction under autocast on CUDA the block MLP's first product, bias and tanh
    GELU run as one cuBLASLt kernel: the module's output, in its dtype, up to the
    rounding of the product before the activation. With gradients the block runs the
    module."""
    torch.manual_seed(0)
    block = _SliceBlock(64, 16, 1).cuda()
    x = torch.randn(1, 4000, 64, device="cuda")
    with torch.autocast("cuda", dtype=dtype):
        assert torch.equal(block._mlp(x), block.mlp(x))
        with torch.no_grad():
            want = block.mlp(x)
            got = block._mlp(x)
    assert got.dtype == want.dtype == dtype and not torch.equal(got, want)
    eps = torch.finfo(dtype).eps
    assert (
        got.float() - want.float()
    ).abs().max() <= 8 * eps * want.float().abs().max()


@pytest.mark.cuda
@requires_cuda
def test_the_fused_gelu_product_s_gelu_is_the_tanh_approximation(no_tf32_matmul):
    """On CUDA the fused product's GELU is the module's tanh approximation (torch's CPU
    kernel of the same private API applies the exact GELU): in float32 it matches the
    tanh form to float32 rounding, a tenth of the exact form's distance or less."""
    torch.manual_seed(0)
    x, w, b = (torch.randn(*s, device="cuda") for s in ((4000, 64), (256, 64), (256,)))
    got = _gelu_product(b, x, w)
    y = F.linear(x, w, b)
    tanh, exact = F.gelu(y, approximate="tanh"), F.gelu(y)
    assert (got - tanh).abs().max() < 0.1 * (exact - tanh).abs().max()


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_the_fused_gelu_product_passes_opcheck(dtype):
    """``torch.library.opcheck`` of ``physicsnemo::isla_gelu_product`` (its schema, fake
    tensor and dispatch registrations) on CUDA, in each dtype prediction runs it in."""
    g = torch.Generator().manual_seed(0)
    x, w, b = (
        torch.randn(*s, generator=g).to("cuda", dtype)
        for s in ((40, 16), (32, 16), (32,))
    )
    torch.library.opcheck(torch.ops.physicsnemo.isla_gelu_product.default, (b, x, w))
