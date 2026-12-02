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

"""Tests for the FLARE and FLARE++ attention layers (v2=True and v2=False)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from physicsnemo.core.warnings import LegacyFeatureWarning
from physicsnemo.nn import FLARE, FLAREPlusPlus
from test.conftest import requires_module


def _load_or_create_output_reference(
    file_name: str, output: torch.Tensor
) -> torch.Tensor:
    """Load a local golden output, or create it and require a second run."""
    reference_path = Path(__file__).parent / "data" / file_name
    if not reference_path.exists():
        torch.save({"output": output.detach().cpu()}, reference_path)
        raise IOError(
            f"Golden output {reference_path} was missing and has been created; "
            "commit it and re-run the test."
        )
    reference = torch.load(reference_path, weights_only=True)
    return next(iter(reference.values())).to(output.device)


@pytest.mark.parametrize("v2", [True, False])
def test_flare_forward(device, v2):
    """Test FLARE forward pass and output shape."""
    torch.manual_seed(42)
    flare = FLARE(
        dim=64, heads=4, dim_head=16, n_global_queries=32, use_te=False, v2=v2
    ).to(device)
    x = torch.randn(2, 100, 64).to(device)
    out = flare(x)
    assert out.shape == (2, 100, 64)
    assert not torch.isnan(out).any()


@pytest.mark.parametrize("v2", [True, False])
@pytest.mark.parametrize("heads,dim_head", [(2, 32), (8, 8), (4, 16)])
def test_flare_configs(device, heads, dim_head, v2):
    """Test FLARE with different head configurations."""
    torch.manual_seed(42)
    dim = heads * dim_head
    flare = FLARE(
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        n_global_queries=16,
        use_te=False,
        v2=v2,
    ).to(device)
    x = torch.randn(2, 50, dim).to(device)
    out = flare(x)
    assert out.shape == x.shape


@requires_module("transformer_engine>=2.14.0")
@pytest.mark.parametrize("v2", [True, False])
def test_flare_use_te_forward_backward(device, v2):
    """Test TE cross-attention with unequal global and token sequence lengths."""
    if device == "cpu":
        pytest.skip("Transformer Engine requires CUDA")

    torch.manual_seed(42)
    flare = FLARE(
        dim=64,
        heads=4,
        dim_head=16,
        dropout=0.25,
        n_global_queries=7,
        use_te=True,
        v2=v2,
    ).to(device)
    x = torch.randn(2, 19, 64, device=device, requires_grad=True)

    assert flare.attn_fn.attention_dropout == 0.0
    assert flare.out_dropout.p == 0.25

    out = flare(x)
    assert out.shape == x.shape
    assert not torch.isnan(out).any()

    out.sum().backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


@pytest.mark.parametrize("v2", [True, False])
def test_flare_gradient_flow(device, v2):
    """Test gradient flow through FLARE."""
    torch.manual_seed(42)
    flare = FLARE(dim=32, heads=4, dim_head=8, use_te=False, v2=v2).to(device)
    x = torch.randn(2, 20, 32, device=device, requires_grad=True)
    out = flare(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"dim": 64}, (8, 64, 64, 64**-0.5)),
        (
            {
                "dim": 24,
                "heads": 3,
                "dim_head": 8,
                "n_global_queries": 5,
                "attn_scale": 0.25,
            },
            (3, 8, 5, 0.25),
        ),
    ],
    ids=("defaults", "custom"),
)
def test_flare_plus_plus_constructor(kwargs, expected):
    """Default and custom v2=False constructor values are exposed consistently."""
    attention = FLAREPlusPlus(**kwargs, v2=False)
    heads, dim_head, n_queries, scale = expected

    assert attention.dim == kwargs["dim"]
    assert attention.heads == heads
    assert attention.dim_head == dim_head
    assert attention.n_global_queries == n_queries
    assert attention.scale == pytest.approx(scale)
    assert attention.q_seed.shape == (1, heads, n_queries, dim_head)
    assert attention.in_projection.out_features == 4 * heads * dim_head
    assert attention.out_linear.in_features == heads * dim_head
    if heads * dim_head == kwargs["dim"]:
        projection_weights = (
            attention.in_projection.weight.numel() + attention.out_linear.weight.numel()
        )
        assert projection_weights == 5 * kwargs["dim"] ** 2


def test_flare_plus_plus_forward_accuracy(device):
    """A freshly initialized v2=False FLARE++ layer matches its golden output."""
    torch.manual_seed(1234)
    attention = FLAREPlusPlus(
        dim=24,
        heads=3,
        dim_head=8,
        n_global_queries=5,
        v2=False,
    ).to(device)
    x = torch.randn(2, 17, 24).to(device)
    with torch.no_grad():
        output = attention(x)
    reference = _load_or_create_output_reference(
        "flare_plus_plus_attention_output.pth", output
    )

    torch.testing.assert_close(output, reference, atol=1e-3, rtol=1e-3)


def test_flare_plus_plus_matches_paper_equations(device):
    """v2=False FLARE++ matches the three-SDPA formulation from the paper."""
    torch.manual_seed(7)
    attention = FLAREPlusPlus(
        dim=24,
        heads=3,
        dim_head=8,
        n_global_queries=5,
        dropout=0.0,
        v2=False,
    ).to(device)
    attention.eval()
    x = torch.randn(2, 11, 24, device=device)

    actual = attention(x)
    query_k, query_v, physical_k, physical_v = attention.in_projection(x).chunk(
        4, dim=-1
    )

    def split_heads(tensor):
        return tensor.reshape(2, 11, 3, 8).transpose(1, 2)

    query_k, query_v, physical_k, physical_v = map(
        split_heads, (query_k, query_v, physical_k, physical_v)
    )
    queries = F.scaled_dot_product_attention(
        attention.q_seed.expand(2, -1, -1, -1),
        query_k,
        query_v,
        scale=attention.scale,
    )
    routed_values = F.scaled_dot_product_attention(
        queries, physical_k, physical_v, scale=attention.scale
    )
    expected = F.scaled_dot_product_attention(
        physical_k, queries, routed_values, scale=attention.scale
    )
    expected = expected.transpose(1, 2).reshape(2, 11, 24)
    expected = attention.out_dropout(attention.out_linear(expected))

    torch.testing.assert_close(actual, expected)


def test_flare_plus_plus_routing_is_input_conditioned(device):
    """Different samples synthesize different routing queries."""
    torch.manual_seed(11)
    attention = FLAREPlusPlus(
        dim=16,
        heads=2,
        dim_head=8,
        n_global_queries=4,
        v2=False,
    ).to(device)
    x = torch.stack(
        (
            torch.zeros(9, 16, device=device),
            torch.ones(9, 16, device=device),
        )
    )
    query_k, query_v, _, _ = attention.in_projection(x).chunk(4, dim=-1)
    query_k = query_k.reshape(2, 9, 2, 8).transpose(1, 2)
    query_v = query_v.reshape(2, 9, 2, 8).transpose(1, 2)
    queries = F.scaled_dot_product_attention(
        attention.q_seed.expand(2, -1, -1, -1),
        query_k,
        query_v,
        scale=attention.scale,
    )

    assert not torch.allclose(queries[0], queries[1])


@pytest.mark.parametrize("v2", [True, False])
def test_flare_plus_plus_eval_is_rng_free(device, v2):
    """Standalone FLARE++ attention is deterministic during evaluation."""
    torch.manual_seed(43)
    attention = FLAREPlusPlus(
        dim=32,
        heads=4,
        dim_head=8,
        n_global_queries=7,
        dropout=0.4,
        v2=v2,
    ).to(device)
    x = torch.randn(2, 23, 32, device=device)

    attention.eval()
    model_device = next(attention.parameters()).device
    cpu_rng_before = torch.random.get_rng_state().clone()
    cuda_rng_before = (
        torch.cuda.get_rng_state(model_device).clone()
        if model_device.type == "cuda"
        else None
    )
    with torch.no_grad():
        output_1 = attention(x)
        output_2 = attention(x)

    assert torch.equal(output_1, output_2)
    assert torch.equal(torch.random.get_rng_state(), cpu_rng_before)
    if cuda_rng_before is not None:
        assert torch.equal(torch.cuda.get_rng_state(model_device), cuda_rng_before)


def test_flare_plus_plus_gradient_flow(device):
    """v2=False: gradients reach the input, learned seeds, and fused projections."""
    attention = FLAREPlusPlus(
        dim=32,
        heads=4,
        dim_head=8,
        n_global_queries=7,
        v2=False,
    ).to(device)
    x = torch.randn(2, 20, 32, device=device, requires_grad=True)
    attention(x).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for parameter in (
        attention.q_seed,
        attention.in_projection.weight,
        attention.out_linear.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_flare_plus_plus_validates_options():
    """v2=False: unsupported backends and invalid scales fail during construction."""
    with pytest.raises(ValueError, match="does not support Transformer Engine"):
        FLAREPlusPlus(dim=32, use_te=True, v2=False)

    for scale in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="attn_scale"):
            FLAREPlusPlus(dim=32, attn_scale=scale, v2=False)


@pytest.mark.parametrize("v2", [True, False])
def test_flare_plus_plus_torch_compile_fullgraph(device, v2):
    """FLARE++ can be captured by torch.compile with fullgraph enabled."""
    torch._dynamo.config.error_on_recompile = True
    attention = FLAREPlusPlus(
        dim=16,
        heads=2,
        dim_head=8,
        n_global_queries=4,
        v2=v2,
    ).to(device)
    x = torch.randn(2, 13, 16, device=device)
    expected = attention(x)
    backend = "inductor" if str(device).startswith("cuda") else "aot_eager"
    compiled = torch.compile(attention, backend=backend, fullgraph=True)

    actual = compiled(x)
    repeated = compiled(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(repeated, expected)


def test_flare_attention_legacy_import_paths():
    """Test the import paths used before the move out of experimental."""
    # Drop the cached legacy module so the shim warning fires again.
    sys.modules.pop("physicsnemo.experimental.nn.flare_attention", None)

    with pytest.warns(
        LegacyFeatureWarning, match=re.escape("from physicsnemo.nn import FLARE")
    ):
        from physicsnemo.experimental.nn.flare_attention import (
            FLARE as LegacyModuleFLARE,
        )
    with pytest.warns(
        LegacyFeatureWarning, match=re.escape("from physicsnemo.nn import FLARE")
    ):
        from physicsnemo.experimental.nn import FLARE as LegacyPackageFLARE

    assert LegacyPackageFLARE is FLARE
    assert LegacyModuleFLARE is FLARE


def test_experimental_nn_import_does_not_warn():
    """Importing physicsnemo.experimental.nn alone must not raise the FLARE shim warning.

    Runs in a subprocess because a module body executes once per process: by the
    time this test runs, the modules are already cached, so an in-process check
    would pass regardless of what the package imports.
    """
    snippet = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import physicsnemo.experimental.nn\n"
        "leaked = [str(w.message) for w in caught if 'FLARE' in str(w.message)]\n"
        "assert not leaked, leaked\n"
    )
    subprocess.run(  # noqa: S603 - interpreter and snippet are test constants
        [sys.executable, "-c", snippet],
        check=True,
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# v2 selection and variant-only options
# ---------------------------------------------------------------------------


def test_v2_selects_layer():
    """v2=False (default) and v2=True build different parameters."""
    v2_layer = FLARE(dim=32, heads=4, v2=True)
    assert v2_layer.v2 is True
    assert v2_layer.dim_head == 8 and v2_layer.scale == pytest.approx(8**-0.5)
    assert set(v2_layer.state_dict()) == {
        "latent_q",
        "q_norm.weight",
        "k_norm.weight",
        *(
            f"{p}.{w}"
            for p in ("k_proj", "v_proj", "out_proj")
            for w in ("weight", "bias")
        ),
    }
    assert v2_layer.no_weight_decay() == {"latent_q"}

    v1_layer = FLARE(dim=32, heads=4)
    assert v1_layer.v2 is False
    # The previous layer's defaults: dim_head=64, scale 1.
    assert v1_layer.dim_head == 64 and v1_layer.scale == 1.0
    assert set(v1_layer.state_dict()) == {
        "q_global",
        *(
            f"{p}.{w}"
            for p in ("in_project_x", "self_k", "self_v", "out_linear")
            for w in ("weight", "bias")
        ),
    }
    assert v1_layer.no_weight_decay() == set()

    v1_pp = FLAREPlusPlus(dim=32, heads=4)
    assert v1_pp.v2 is False
    assert v1_pp.dim_head == 64
    assert v1_pp.no_weight_decay() == set()


@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_v1_reset_parameters_redraws_queries(cls):
    """v2=False: reset_parameters() redraws only the learned queries."""
    torch.manual_seed(0)
    layer = cls(dim=32, heads=4, dim_head=8, v2=False)
    name = "q_global" if cls is FLARE else "q_seed"
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    layer.reset_parameters()
    after = layer.state_dict()
    assert not torch.equal(after[name], before[name])
    assert all(torch.equal(after[k], before[k]) for k in before if k != name)


@pytest.mark.parametrize(
    "cls, kwargs, other",
    [
        (FLARE, {"v2": False, "qk_norm": False}, True),
        (FLARE, {"v2": False, "use_rmsnorm": False}, True),
        (FLAREPlusPlus, {"v2": False, "k_norm": False}, True),
        (FLAREPlusPlus, {"v2": False, "share_k0_v0": False}, True),
        (FLAREPlusPlus, {"v2": False, "q_fixed_norm": False}, True),
        (FLAREPlusPlus, {"v2": False, "gate_logit_init": 1.0}, True),
        (FLAREPlusPlus, {"v2": False, "use_rmsnorm": False}, True),
        (FLAREPlusPlus, {"v2": True, "attn_scale": 0.5}, False),
    ],
)
def test_variant_only_options_rejected(cls, kwargs, other):
    """Options of one variant raise when set to a non-default value with the other."""
    with pytest.raises(ValueError, match=f"only apply with v2={other}"):
        cls(dim=32, heads=4, **kwargs)


# v2=True layers.
_MIXERS = {
    "flare": (FLARE, {"v2": True, "qk_norm": False}),
    "flare_qk_norm": (FLARE, {"v2": True, "qk_norm": True}),
    "flarepp": (FLAREPlusPlus, {"v2": True}),
    "flarepp_unshared": (
        FLAREPlusPlus,
        {
            "v2": True,
            "share_k0_v0": False,
            "k_norm": False,
            "q_fixed_norm": False,
        },
    ),
}


def _projections(mixer: nn.Module) -> list[nn.Linear]:
    names = ("k0_proj", "v0_proj", "k_proj", "v_proj")
    return [getattr(mixer, n) for n in names if getattr(mixer, n, None) is not None]


@pytest.mark.parametrize("name", list(_MIXERS))
@pytest.mark.parametrize("use_rmsnorm", [True, False])
def test_v2_forward_backward(device, name, use_rmsnorm):
    """Shapes, finite outputs and gradients to the input and every parameter."""
    cls, kwargs = _MIXERS[name]
    torch.manual_seed(0)
    mixer = cls(
        dim=32, heads=4, n_global_queries=6, use_rmsnorm=use_rmsnorm, **kwargs
    ).to(device)
    x = torch.randn(2, 19, 32, device=device, requires_grad=True)
    out = mixer(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    for pname, param in mixer.named_parameters():
        assert param.grad is not None, pname
        assert torch.isfinite(param.grad).all(), pname


@pytest.mark.parametrize("name", list(_MIXERS))
def test_v2_norm_type(name):
    """use_rmsnorm selects RMSNorm (eps 1e-6) or LayerNorm for the head norms."""
    cls, kwargs = _MIXERS[name]
    for use_rmsnorm, norm_cls in ((True, nn.RMSNorm), (False, nn.LayerNorm)):
        mixer = cls(dim=32, heads=4, use_rmsnorm=use_rmsnorm, **kwargs)
        norms = [
            m for m in mixer.modules() if isinstance(m, (nn.RMSNorm, nn.LayerNorm))
        ]
        assert all(type(m) is norm_cls for m in norms)
        assert norms or name == "flare"
        if use_rmsnorm:
            assert all(m.eps == 1e-6 for m in norms)


def test_v2_flare_qk_norm_modules():
    """qk_norm adds affine per-head norms on latent queries and keys."""
    plain = FLARE(dim=32, heads=4, v2=True, qk_norm=False)
    assert isinstance(plain.q_norm, nn.Identity)
    assert isinstance(plain.k_norm, nn.Identity)
    normed = FLARE(dim=32, heads=4, v2=True)
    for norm in (normed.q_norm, normed.k_norm):
        assert isinstance(norm, nn.RMSNorm)
        assert norm.normalized_shape == (8,)
        assert norm.weight is not None


def test_v2_flare_plus_plus_norm_modules():
    """FLARE++ norm layout: q0/k affine, k0/v0/q_fixed without affine."""
    mixer = FLAREPlusPlus(dim=32, heads=4, v2=True)
    assert mixer.q0_norm.weight is not None
    assert mixer.k_norm.weight is not None
    for norm in (mixer.k0_norm, mixer.q_fixed_norm):
        assert isinstance(norm, nn.RMSNorm) and norm.weight is None
    assert mixer.v0_proj is None and mixer.v0_norm is None
    unshared = FLAREPlusPlus(dim=32, heads=4, v2=True, share_k0_v0=False)
    assert unshared.v0_proj is not None
    assert isinstance(unshared.v0_norm, nn.RMSNorm) and unshared.v0_norm.weight is None
    off = FLAREPlusPlus(dim=32, heads=4, v2=True, k_norm=False, q_fixed_norm=False)
    assert isinstance(off.k_norm, nn.Identity)
    assert isinstance(off.q_fixed_norm, nn.Identity)


@pytest.mark.parametrize("name", list(_MIXERS))
def test_v2_identity_plus_noise_init(name):
    """K/V projections start at identity plus small noise with zero bias.

    ``reset_parameters()`` restores this init (and the latents) after the
    parameters have been overwritten.
    """
    cls, kwargs = _MIXERS[name]
    torch.manual_seed(0)
    mixer = cls(dim=64, heads=4, **kwargs)
    projections = _projections(mixer)
    assert projections
    for reset in (False, True):
        if reset:
            with torch.no_grad():
                for param in mixer.parameters():
                    param.zero_()
            mixer.reset_parameters()
        for proj in projections:
            noise = proj.weight - torch.eye(64)
            assert noise.abs().max() < 0.15
            assert 0.015 < noise.std() < 0.025
            assert torch.all(proj.bias == 0)
        for pname, param in mixer.named_parameters():
            if pname.startswith("latent"):
                assert 0.015 < param.std() < 0.025, pname
        if hasattr(mixer, "gate_logit"):
            torch.testing.assert_close(mixer.gate_logit, torch.full((4,), 0.25))


def test_v2_latent_init_and_shapes():
    """Latent queries are N(0, 0.02) with shape (heads, M, dim_head)."""
    torch.manual_seed(0)
    flare = FLARE(dim=128, heads=8, n_global_queries=64, v2=True)
    assert flare.latent_q.shape == (8, 64, 16)
    assert 0.018 < flare.latent_q.std() < 0.022
    mixer = FLAREPlusPlus(
        dim=128, heads=8, n_global_queries=64, v2=True, gate_logit_init=0.5
    )
    assert mixer.latent_q0.shape == mixer.latent_q_fixed.shape == (8, 64, 16)
    torch.testing.assert_close(mixer.gate_logit, torch.full((8,), 0.5))


def test_v2_no_weight_decay():
    """Each mixer declares its latent parameters as no-weight-decay."""
    flare = FLARE(dim=32, heads=4, v2=True)
    assert flare.no_weight_decay() == {"latent_q"}
    mixer = FLAREPlusPlus(dim=32, heads=4, v2=True)
    assert mixer.no_weight_decay() == {"latent_q0", "latent_q_fixed", "gate_logit"}
    for module in (flare, mixer):
        params = dict(module.named_parameters(recurse=False))
        assert module.no_weight_decay() <= params.keys()


def test_v2_flare_matches_reference():
    """v2 FLARE equals the two-pass SDPA reference computation."""
    torch.manual_seed(0)
    flare = FLARE(dim=32, heads=4, n_global_queries=5, v2=True, qk_norm=True).eval()
    x = torch.randn(2, 11, 32)

    def heads(t):
        return t.reshape(2, 11, 4, 8).transpose(1, 2)

    k = flare.k_norm(heads(flare.k_proj(x)))
    v = heads(flare.v_proj(x))
    q = flare.q_norm(flare.latent_q).expand(2, -1, -1, -1)
    z = F.scaled_dot_product_attention(q, k, v, scale=8**-0.5)
    y = F.scaled_dot_product_attention(k, q, z, scale=8**-0.5)
    expected = flare.out_proj(y.transpose(1, 2).reshape(2, 11, 32))
    torch.testing.assert_close(flare(x), expected)


def test_v2_flare_plus_plus_gate_mixes_dynamic_queries():
    """A very negative gate logit reduces FLARE++ to fixed-query FLARE routing."""
    torch.manual_seed(0)
    mixer = FLAREPlusPlus(dim=32, heads=4, n_global_queries=5, v2=True).eval()
    x = torch.randn(2, 11, 32)
    with torch.no_grad():
        mixer.gate_logit.fill_(-1e4)

    def heads(t):
        return t.reshape(2, 11, 4, 8).transpose(1, 2)

    k = mixer.k_norm(heads(mixer.k_proj(x)))
    v = heads(mixer.v_proj(x))
    q = mixer.q_fixed_norm(mixer.latent_q_fixed).expand(2, -1, -1, -1)
    z = F.scaled_dot_product_attention(q, k, v, scale=8**-0.5)
    y = F.scaled_dot_product_attention(k, q, z, scale=8**-0.5)
    expected = mixer.out_proj(y.transpose(1, 2).reshape(2, 11, 32))
    torch.testing.assert_close(mixer(x), expected)
    with torch.no_grad():
        mixer.gate_logit.fill_(0.25)
    assert not torch.allclose(mixer(x), expected)


@pytest.mark.parametrize("name", list(_MIXERS))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_v2_autocast(device, name, dtype):
    """Half-precision autocast forward and backward stay finite."""
    if device == "cpu" and dtype == torch.float16:
        pytest.skip("float16 autocast is CUDA-only")
    cls, kwargs = _MIXERS[name]
    torch.manual_seed(0)
    mixer = cls(dim=32, heads=4, **kwargs).to(device)
    x = torch.randn(2, 19, 32, device=device)
    with torch.autocast(device_type=torch.device(device).type, dtype=dtype):
        out = mixer(x)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    out.float().sum().backward()


@pytest.mark.parametrize("name", list(_MIXERS))
def test_v2_low_precision_module(device, name):
    """The mixers run with half-precision parameters and inputs."""
    cls, kwargs = _MIXERS[name]
    mixer = cls(dim=32, heads=4, **kwargs).to(device=device, dtype=torch.bfloat16)
    out = mixer(torch.randn(2, 19, 32, device=device, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"dim": 32, "heads": 4, "dim_head": 16}, "heads \\* dim_head"),
        ({"dim": 30, "heads": 4}, "divisible"),
        ({"dim": 32, "heads": 4, "n_global_queries": 0}, "n_global_queries"),
    ],
)
@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_v2_invalid_arguments(cls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cls(v2=True, **kwargs)


def test_v2_flare_plus_plus_invalid_gate():
    with pytest.raises(ValueError, match="gate_logit_init"):
        FLAREPlusPlus(dim=32, heads=4, v2=True, gate_logit_init=float("nan"))


@pytest.mark.parametrize("name", list(_MIXERS))
def test_v2_torch_compile(device, name):
    """torch.compile(fullgraph=True) matches eager."""
    cls, kwargs = _MIXERS[name]
    torch.manual_seed(0)
    mixer = cls(dim=32, heads=4, **kwargs).to(device).eval()
    x = torch.randn(2, 19, 32, device=device)
    expected = mixer(x)
    compiled = torch.compile(mixer, fullgraph=True)
    torch.testing.assert_close(compiled(x), expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", list(_MIXERS))
def test_v2_use_te_requires_transformer_engine(name, monkeypatch):
    """use_te=True fails clearly when Transformer Engine is missing."""
    import physicsnemo.nn.module.flare_attention as fa

    cls, kwargs = _MIXERS[name]

    class _Missing:
        available = False

    monkeypatch.setattr(fa, "te", _Missing())
    with pytest.raises(ImportError, match="Transformer Engine"):
        cls(dim=32, heads=4, use_te=True, **kwargs)


class _TokenSharded(torch.Tensor):
    """Stand-in for a token-sharded ShardTensor (only ``redistribute`` matters)."""

    def redistribute(self, *args, **kwargs):  # pragma: no cover - never called
        raise AssertionError


@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_v2_use_te_rejects_token_sharded_inputs(cls):
    """TE attention is not ShardTensor aware, so sharded inputs must raise."""
    mixer = cls(dim=32, heads=4, v2=True)
    x = torch.randn(1, 8, 32).as_subclass(_TokenSharded)
    mixer.use_te = True  # the check runs before any TE module is touched
    with pytest.raises(NotImplementedError, match="use_te=True"):
        mixer(x)


@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_v2_compiled_use_te_rejects_token_sharded_inputs(cls):
    """The token-sharded + use_te check also runs under torch.compile."""
    import torch._dynamo

    torch._dynamo.reset()
    mixer = cls(dim=32, heads=4, v2=True)
    x = torch.randn(1, 8, 32).as_subclass(_TokenSharded)
    mixer.use_te = True
    compiled = torch.compile(mixer, backend="eager")
    with pytest.raises(Exception, match="use_te=True") as ei:
        compiled(x)
    assert "NotImplementedError" in repr(type(ei.value).__mro__) or isinstance(
        ei.value, NotImplementedError
    )


@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_v2_compiled_rejects_wrong_ndim(cls):
    """The ndim check also runs under torch.compile."""
    import torch._dynamo

    torch._dynamo.reset()
    compiled = torch.compile(cls(dim=32, heads=4, v2=True), backend="eager")
    with pytest.raises(Exception, match="3D input"):
        compiled(torch.randn(8, 32))


@requires_module("transformer_engine>=2.14.0")
@pytest.mark.parametrize("name", list(_MIXERS))
@pytest.mark.parametrize("use_rmsnorm", [True, False])
def test_v2_use_te_matches_pytorch(device, name, use_rmsnorm):
    """The Transformer Engine backend computes the same mixer as the SDPA backend."""
    if device == "cpu":
        pytest.skip("Transformer Engine requires CUDA")
    import transformer_engine.pytorch as te

    cls, kwargs = _MIXERS[name]
    torch.manual_seed(0)
    common = dict(dim=64, heads=4, n_global_queries=7, use_rmsnorm=use_rmsnorm)
    ref = cls(**common, **kwargs).to(device)
    mixer = cls(**common, use_te=True, **kwargs).to(device)
    assert mixer.use_te and isinstance(mixer.attn_fn, te.DotProductAttention)
    for proj in _projections(mixer):
        assert isinstance(proj, te.Linear)
        noise = proj.weight.detach() - torch.eye(64, device=device)
        assert noise.abs().max() < 0.15

    # Parameter names are backend independent; TE adds only _extra_state.
    result = mixer.load_state_dict(ref.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(k.endswith("_extra_state") for k in result.missing_keys)

    x = torch.randn(2, 19, 64, device=device)
    x_ref, x_te = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    out_ref, out_te = ref(x_ref), mixer(x_te)
    torch.testing.assert_close(out_te, out_ref, atol=2e-3, rtol=2e-3)
    out_ref.square().mean().backward()
    out_te.square().mean().backward()
    torch.testing.assert_close(x_te.grad, x_ref.grad, atol=2e-3, rtol=2e-3)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = mixer(x)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), out_ref.detach(), atol=5e-2, rtol=5e-2)
