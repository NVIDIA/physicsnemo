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

"""Tests for FLARE attention layer."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from physicsnemo.core.warnings import LegacyFeatureWarning
from physicsnemo.nn import FLARE, FLAREPlusPlus
from physicsnemo.nn.module.flare_attention import (
    _flare_decode_num_chunks,
    _flare_decode_sdpa,
    _flare_encode_sdpa,
    _flare_num_chunks,
    _flare_select_encode_backend,
)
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


def test_flare_forward(device):
    """Test FLARE forward pass and output shape."""
    torch.manual_seed(42)
    flare = FLARE(dim=64, heads=4, dim_head=16, n_global_queries=32, use_te=False).to(
        device
    )
    x = torch.randn(2, 100, 64).to(device)
    out = flare(x)
    assert out.shape == (2, 100, 64)
    assert not torch.isnan(out).any()


@pytest.mark.parametrize("heads,dim_head", [(2, 32), (8, 8), (4, 16)])
def test_flare_configs(device, heads, dim_head):
    """Test FLARE with different head configurations."""
    torch.manual_seed(42)
    dim = heads * dim_head
    flare = FLARE(
        dim=dim, heads=heads, dim_head=dim_head, n_global_queries=16, use_te=False
    ).to(device)
    x = torch.randn(2, 50, dim).to(device)
    out = flare(x)
    assert out.shape == x.shape


@requires_module("transformer_engine>=2.14.0")
def test_flare_use_te_forward_backward(device):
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


def test_flare_gradient_flow(device):
    """Test gradient flow through FLARE."""
    torch.manual_seed(42)
    flare = FLARE(dim=32, heads=4, dim_head=8, use_te=False).to(device)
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
    """Default and custom constructor values are exposed consistently."""
    attention = FLAREPlusPlus(**kwargs)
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
    """A freshly initialized FLARE++ attention layer matches its golden output."""
    torch.manual_seed(1234)
    attention = FLAREPlusPlus(
        dim=24,
        heads=3,
        dim_head=8,
        n_global_queries=5,
    ).to(device)
    x = torch.randn(2, 17, 24).to(device)
    with torch.no_grad():
        output = attention(x)
    reference = _load_or_create_output_reference(
        "flare_plus_plus_attention_output.pth", output
    )

    torch.testing.assert_close(output, reference, atol=1e-3, rtol=1e-3)


def test_flare_plus_plus_matches_paper_equations(device):
    """FLARE++ matches the three-SDPA formulation from the paper."""
    torch.manual_seed(7)
    attention = FLAREPlusPlus(
        dim=24,
        heads=3,
        dim_head=8,
        n_global_queries=5,
        dropout=0.0,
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


def test_flare_plus_plus_eval_is_rng_free(device):
    """Standalone FLARE++ attention is deterministic during evaluation."""
    torch.manual_seed(43)
    attention = FLAREPlusPlus(
        dim=32,
        heads=4,
        dim_head=8,
        n_global_queries=7,
        dropout=0.4,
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
    """Gradients reach the input, learned seeds, and fused projections."""
    attention = FLAREPlusPlus(
        dim=32,
        heads=4,
        dim_head=8,
        n_global_queries=7,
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
    """Unsupported backends and invalid scales fail during construction."""
    with pytest.raises(ValueError, match="does not support Transformer Engine"):
        FLAREPlusPlus(dim=32, use_te=True)

    for scale in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="attn_scale"):
            FLAREPlusPlus(dim=32, attn_scale=scale)


def test_flare_plus_plus_torch_compile_fullgraph(device):
    """FLARE++ can be captured by torch.compile with fullgraph enabled."""
    torch._dynamo.config.error_on_recompile = True
    attention = FLAREPlusPlus(
        dim=16,
        heads=2,
        dim_head=8,
        n_global_queries=4,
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


def _rel_l2_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Compute relative L2 error in fp32."""
    diff = (actual.float() - expected.float()).norm()
    denom = expected.float().norm().clamp_min(1e-12)
    return (diff / denom).item()


def _assert_sdpa_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
    label: str,
) -> None:
    """Assert SDPA output/gradient parity with dtype-appropriate tolerances."""
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    elif dtype == torch.float16:
        err = _rel_l2_error(actual, expected)
        assert err <= 5e-3, f"{label} rel L2 error {err:.3e} > 5e-3"
    elif dtype == torch.bfloat16:
        err = _rel_l2_error(actual, expected)
        assert err <= 2e-2, f"{label} rel L2 error {err:.3e} > 2e-2"
    else:
        raise AssertionError(f"Unexpected dtype: {dtype}")


def _can_use_flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Return whether PyTorch's flash SDPA backend is enabled and eligible."""
    if not q.is_cuda or not torch.backends.cuda.flash_sdp_enabled():
        return False
    params = torch.backends.cuda.SDPAParams(
        *(t.detach().requires_grad_(True) for t in (q, k, v)),
        None,
        0.0,
        False,
        False,
    )
    return torch.backends.cuda.can_use_flash_attention(params)


def _can_use_cudnn_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Return whether PyTorch's cuDNN SDPA backend is enabled and eligible."""
    if (
        not q.is_cuda
        or not hasattr(torch.backends.cuda, "can_use_cudnn_attention")
        or not torch.backends.cuda.cudnn_sdp_enabled()
    ):
        return False
    params = torch.backends.cuda.SDPAParams(
        *(t.detach().requires_grad_(True) for t in (q, k, v)),
        None,
        0.0,
        False,
        False,
    )
    return torch.backends.cuda.can_use_cudnn_attention(params)


# aten forward op each encode backend emits in a traced graph.
_BACKEND_KERNELS = {
    "cudnn": "_scaled_dot_product_cudnn_attention",
    "flash": "_scaled_dot_product_flash_attention",
    "efficient": "_scaled_dot_product_efficient_attention",
}


def _select_encode_backend(dtype: torch.dtype, head_dim: int) -> str:
    """Backend ``_flare_encode_sdpa`` picks for CUDA ``dtype`` inputs (or ``none``)."""
    return _flare_select_encode_backend(
        "cuda",
        torch.cuda.current_device(),
        (dtype, dtype, dtype),
        (head_dim, head_dim, head_dim),
        None,
        allow_fallback_none=True,
    )


def _assert_graph_uses_only(graph: str, backend: str) -> None:
    """Assert ``graph`` emits ``backend``'s forward kernel and no other fused one."""
    assert _BACKEND_KERNELS[backend] in graph, f"{backend} kernel missing from graph"
    for other, kernel in _BACKEND_KERNELS.items():
        if other != backend:
            assert kernel not in graph, f"unexpected {other} kernel in graph"


def _record_aot_forward_graphs(fn, *args) -> list[str]:
    """Trace ``fn(*args)`` with ``aot_autograd`` and return forward graph code."""
    from functorch.compile import make_boxed_func
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch import config as functorch_config

    graphs: list[str] = []

    def fw_compiler(gm, _example_inputs):
        graphs.append(gm.code)
        return make_boxed_func(gm.forward)

    torch._dynamo.reset()
    with functorch_config.patch(enable_autograd_cache=False):
        compiled = torch.compile(
            fn,
            backend=aot_autograd(fw_compiler=fw_compiler),
            fullgraph=True,
            dynamic=False,
        )
        compiled(*args)
    return graphs


def _sdpa_forward_backward(sdpa_fn, q, k, v, grad_out, **kwargs):
    """Run ``sdpa_fn`` forward and backward on fresh leaf clones."""
    q_in = q.detach().clone().requires_grad_(True)
    k_in = k.detach().clone().requires_grad_(True)
    v_in = v.detach().clone().requires_grad_(True)
    out = sdpa_fn(q_in, k_in, v_in, **kwargs)
    out.backward(grad_out)
    return out.detach(), q_in.grad.detach(), k_in.grad.detach(), v_in.grad.detach()


def test_flare_decode_num_chunks_heuristic():
    """Chunking heuristic returns 1 on CPU/small N/large M and snaps on CUDA."""
    cpu = torch.device("cpu")
    assert _flare_decode_num_chunks(1, 8, 200_000, 64, cpu) == 1
    assert _flare_decode_num_chunks(1, 8, 128, 64, cpu) == 1
    assert _flare_decode_num_chunks(1, 8, 32_768, 512, cpu) == 1

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    cuda = torch.device("cuda")
    assert _flare_decode_num_chunks(1, 8, 128, 64, cuda) == 1
    assert _flare_decode_num_chunks(1, 8, 32_768, 512, cuda) == 1

    k_div = _flare_decode_num_chunks(1, 8, 200_000, 64, cuda)
    assert k_div > 1
    assert 200_000 % k_div == 0

    k_prime = _flare_decode_num_chunks(1, 8, 16_387, 64, cuda)
    assert k_prime > 1
    assert 16_387 // k_prime >= 2048

    # Encode and decode share one heuristic (``_flare_decode_num_chunks`` is an alias).
    for n_long in (200_000, 16_387, 128):
        assert _flare_num_chunks(1, 8, n_long, 64, cuda) == _flare_decode_num_chunks(
            1, 8, n_long, 64, cuda
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_flare_encode_sdpa_float64_fallback():
    """``_flare_encode_sdpa`` and ``FLARE`` fall back to public SDPA for float64."""
    batch_size, heads, n_queries, seq_len, head_dim = 1, 8, 64, 16384, 16
    assert (
        _flare_num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda"))
        > 1
    )

    q = torch.randn(
        batch_size, heads, n_queries, head_dim, device="cuda", dtype=torch.float64
    )
    k = torch.randn(
        batch_size, heads, seq_len, head_dim, device="cuda", dtype=torch.float64
    )
    v = torch.randn(
        batch_size, heads, seq_len, head_dim, device="cuda", dtype=torch.float64
    )
    grad_out = torch.randn_like(q)

    got = _sdpa_forward_backward(_flare_encode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    for g, r in zip(got, ref):
        torch.testing.assert_close(g, r, atol=1e-12, rtol=1e-12)

    dim = heads * head_dim
    model = FLARE(
        dim=dim, heads=heads, dim_head=head_dim, n_global_queries=n_queries, dropout=0.0
    ).to(device="cuda", dtype=torch.float64)
    x = torch.randn(
        batch_size, seq_len, dim, device="cuda", dtype=torch.float64, requires_grad=True
    )
    out = model(x)
    assert out.dtype == torch.float64 and out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and x.grad.dtype == torch.float64


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
@pytest.mark.parametrize("seq_len", [128, 16384, 16387])
def test_flare_encode_sdpa_parity(dtype, seq_len):
    """Chunked ``_flare_encode_sdpa`` matches unchunked SDPA on every backend.

    ``seq_len`` covers a small ``N`` (no chunking), a divisible ``N`` and a
    prime ``N`` (exact tail chunk). For bf16 and the prime ``N`` the cuDNN, flash,
    efficient and math backends are each forced with ``sdpa_kernel``.
    """
    batch_size, heads, n_queries, head_dim = 2, 4, 64, 32
    if seq_len >= 16384:
        # The chunked forward must really run (K=8 for 16384, K=7 for 16387).
        assert (
            _flare_num_chunks(
                batch_size, heads, seq_len, n_queries, torch.device("cuda")
            )
            > 1
        )
    inv_scale = head_dim**-0.25
    q = (
        torch.randn(batch_size, heads, n_queries, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, seq_len, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda", dtype=dtype)
    grad_out = torch.randn_like(q)

    # Probe backend availability in the default context, before forcing any.
    overrides = [SDPBackend.EFFICIENT_ATTENTION]
    if dtype == torch.bfloat16 and seq_len == 16387:
        if _can_use_cudnn_attention(q, k, v):
            overrides.append(SDPBackend.CUDNN_ATTENTION)
        if _can_use_flash_attention(q, k, v):
            overrides.append(SDPBackend.FLASH_ATTENTION)
        # With every fused backend off, encode falls back to plain SDPA.
        overrides.append(SDPBackend.MATH)

    got = _sdpa_forward_backward(_flare_encode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    for label, g, r in zip(("out", "dq", "dk", "dv"), got, ref):
        _assert_sdpa_close(g, r, dtype, label)

    for override in overrides:
        with sdpa_kernel(override):
            got_o = _sdpa_forward_backward(
                _flare_encode_sdpa, q, k, v, grad_out, scale=1.0
            )
            ref_o = _sdpa_forward_backward(
                F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
            )
        for label, g, r in zip(("out", "dq", "dk", "dv"), got_o, ref_o):
            _assert_sdpa_close(g, r, dtype, f"{override.name}/{label}")

    if dtype == torch.bfloat16 and seq_len == 16384:

        def encode(q_, k_, v_):
            return _flare_encode_sdpa(q_, k_, v_, scale=1.0)

        q_g, k_g, v_g = (t.detach().clone().requires_grad_(True) for t in (q, k, v))

        # seq_len=16384 satisfies the chunking gate, so a fused kernel is traced.
        # Default context: the kernel of the selected backend, and no other.
        chosen = _select_encode_backend(dtype, head_dim)
        if chosen != "none":
            graph = "\n".join(_record_aot_forward_graphs(encode, q_g, k_g, v_g))
            _assert_graph_uses_only(graph, chosen)

        # An enclosing sdpa_kernel excluding cuDNN and flash must be honored.
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            assert not torch.backends.cuda.flash_sdp_enabled()
            assert _select_encode_backend(dtype, head_dim) == "efficient"
            graph = "\n".join(_record_aot_forward_graphs(encode, q_g, k_g, v_g))
            _assert_graph_uses_only(graph, "efficient")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
@pytest.mark.parametrize("seq_len", [128, 16384, 16387])
def test_flare_decode_sdpa_parity(dtype, seq_len):
    """``_flare_decode_sdpa`` matches SDPA for small, divisible, and prime N."""
    batch_size, heads, n_queries, head_dim = 1, 8, 64, 32
    if seq_len >= 16384:
        assert (
            _flare_decode_num_chunks(
                batch_size, heads, seq_len, n_queries, torch.device("cuda")
            )
            > 1
        )

    inv_scale = head_dim**-0.25
    q = (
        torch.randn(batch_size, heads, seq_len, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, n_queries, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, n_queries, head_dim, device="cuda", dtype=dtype)
    grad_out = torch.randn_like(q) / (seq_len**0.5)

    got = _sdpa_forward_backward(_flare_decode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    for label, g, r in zip(("out", "dq", "dk", "dv"), got, ref):
        _assert_sdpa_close(g, r, dtype, label)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
@pytest.mark.parametrize("seq_len", [16384, 16387])
def test_flare_decode_sdpa_unequal_head_dims(dtype, seq_len):
    """``_flare_decode_sdpa`` handles ``D_k != D_v`` across chunked and tail paths."""
    batch_size, heads, n_queries, dim_qk, dim_v = 1, 8, 64, 16, 32
    assert (
        _flare_decode_num_chunks(
            batch_size, heads, seq_len, n_queries, torch.device("cuda")
        )
        > 1
    )

    inv_scale = dim_qk**-0.25
    q = (
        torch.randn(batch_size, heads, seq_len, dim_qk, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, n_queries, dim_qk, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, n_queries, dim_v, device="cuda", dtype=dtype)
    grad_out = torch.randn(
        batch_size, heads, seq_len, dim_v, device="cuda", dtype=dtype
    ) / (seq_len**0.5)

    got = _sdpa_forward_backward(_flare_decode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    assert got[0].shape == (batch_size, heads, seq_len, dim_v)
    for label, g, r in zip(("out", "dq", "dk", "dv"), got, ref):
        _assert_sdpa_close(g, r, dtype, label)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_flare_decode_sdpa_batch_broadcast_fallback():
    """``_flare_decode_sdpa`` falls back cleanly when batch sizes broadcast."""
    q = torch.randn(1, 8, 16384, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 8, 64, 16, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 8, 64, 16, device="cuda", dtype=torch.bfloat16)
    out = _flare_decode_sdpa(q, k, v, scale=1.0)
    ref = F.scaled_dot_product_attention(q, k, v, scale=1.0)
    assert out.shape == ref.shape == (2, 8, 16384, 16)
    _assert_sdpa_close(out, ref, torch.bfloat16, "broadcast_batch")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_flare_encode_sdpa_autocast():
    """``_flare_encode_sdpa`` selects flash under ``torch.autocast('cuda', bf16)``."""
    batch_size, heads, n_queries, seq_len, head_dim = 2, 4, 64, 16384, 32
    q = torch.randn(batch_size, heads, n_queries, head_dim, device="cuda")
    k = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda")
    v = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda")
    grad_out = torch.randn_like(q)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = _sdpa_forward_backward(_flare_encode_sdpa, q, k, v, grad_out, scale=1.0)
        ref = _sdpa_forward_backward(
            F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
        )
    for label, g, r in zip(("out", "dq", "dk", "dv"), got, ref):
        _assert_sdpa_close(g, r, torch.bfloat16, f"autocast/{label}")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_flare_compile_fullgraph(batch_size, dtype):
    """FLARE compiles with ``fullgraph=True`` for B=1,2 and emits the encode backend."""
    seq_len, heads, dim_head, n_queries = 16387, 8, 32, 64
    dim = heads * dim_head

    torch.manual_seed(42)
    model = FLARE(
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        n_global_queries=n_queries,
        dropout=0.0,
    ).to(device="cuda", dtype=dtype)

    x_base = torch.randn(batch_size, seq_len, dim, device="cuda", dtype=dtype) * 0.1
    grad_out = torch.randn_like(x_base) / (seq_len**0.5)

    def run_step(fn):
        for p in model.parameters():
            p.grad = None
        x_in = x_base.detach().clone().requires_grad_(True)
        out = fn(x_in)
        out.backward(grad_out)
        param_grads = {
            name: p.grad.detach().clone() for name, p in model.named_parameters()
        }
        return out.detach().clone(), x_in.grad.detach().clone(), param_grads

    eager_out, eager_x_grad, eager_param_grads = run_step(model)

    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled_out, compiled_x_grad, compiled_param_grads = run_step(compiled)

    def assert_match(got: torch.Tensor, want: torch.Tensor, label: str) -> None:
        if dtype == torch.float32:
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
        else:
            err = _rel_l2_error(got, want)
            assert err <= 2e-2, f"{label} rel L2 error {err:.3e} > 2e-2"

    assert_match(compiled_out, eager_out, "out")
    assert_match(compiled_x_grad, eager_x_grad, "x.grad")
    for name, eager_grad in eager_param_grads.items():
        assert_match(compiled_param_grads[name], eager_grad, f"param/{name}")

    if dtype == torch.bfloat16:
        chosen = _select_encode_backend(dtype, dim_head)
        if chosen == "none":
            pytest.skip("no fused SDPA backend is eligible for bf16 encode")

        # The whole model emits the encode backend's kernel. (Decode runs on
        # PyTorch's default backend, which differs by GPU, so only the encode
        # backend's presence is asserted here.)
        graph = "\n".join(_record_aot_forward_graphs(model, x_base))
        assert _BACKEND_KERNELS[chosen] in graph

        # The encode alone, traced in isolation, emits exactly the chosen backend.
        q_probe, k_probe, v_probe = (
            torch.randn(
                batch_size, heads, length, dim_head, device="cuda", dtype=dtype
            ).requires_grad_(True)
            for length in (n_queries, seq_len, seq_len)
        )
        graph_enc = "\n".join(
            _record_aot_forward_graphs(
                lambda q_, k_, v_: _flare_encode_sdpa(q_, k_, v_, scale=1.0),
                q_probe,
                k_probe,
                v_probe,
            )
        )
        _assert_graph_uses_only(graph_enc, chosen)
