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
from physicsnemo.testing.pytest_plugin import requires_module
from physicsnemo.utils._chunked_sdpa import (
    _any_sharded,
    _chunked_decode_sdpa,
    _chunked_encode_sdpa,
    _encode_local_fwd,
    _lse_kernel_layout,
    _num_chunks,
    _probe_encode_backend,
    _select_encode_backend,
    _split_kernel_lse,
)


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
    exact: torch.Tensor | None = None,
) -> None:
    """Assert SDPA output/gradient parity with dtype-appropriate tolerances.

    With an fp32 reference ``exact``, a bf16 ``actual`` may be at most twice as
    far from it as the bf16 ``expected`` is (plus 1e-3). That bound is a few
    1e-3, tight enough to catch a dropped chunk or tail (about 1e-2).
    """
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    elif dtype == torch.float16:
        err = _rel_l2_error(actual, expected)
        assert err <= 5e-3, f"{label} rel L2 error {err:.3e} > 5e-3"
    elif dtype == torch.bfloat16 and exact is not None:
        err = _rel_l2_error(actual, exact)
        plain_err = _rel_l2_error(expected, exact)
        assert err <= 2 * plain_err + 1e-3, (
            f"{label} bf16 rel L2 error {err:.3e} vs plain SDPA bf16 "
            f"{plain_err:.3e} (both against fp32)"
        )
    elif dtype == torch.bfloat16:
        err = _rel_l2_error(actual, expected)
        assert err <= 2e-2, f"{label} rel L2 error {err:.3e} > 2e-2"
    else:
        raise AssertionError(f"Unexpected dtype: {dtype}")


def _fp32_reference(q, k, v, grad_out):
    """Plain SDPA forward and backward (``scale=1.0``) on the same inputs in fp32."""
    return _sdpa_forward_backward(
        F.scaled_dot_product_attention,
        q.float(),
        k.float(),
        v.float(),
        grad_out.float(),
        scale=1.0,
    )


def _assert_sdpa_parity(got, ref, exact, dtype: torch.dtype, prefix: str = "") -> None:
    """Assert parity of ``(out, dq, dk, dv)`` between ``got`` and ``ref``.

    ``exact`` is the fp32 reference (:func:`_fp32_reference`) that bf16 errors
    are measured against.
    """
    for label, g, r, x in zip(("out", "dq", "dk", "dv"), got, ref, exact):
        _assert_sdpa_close(g, r, dtype, prefix + label, exact=x)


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


# A prime length: no chunk count in [2, N) divides it, so the chunked paths must
# run their exact tail call.
PRIME_N = 16411


def _assert_chunked_with_tail(
    batch_size: int, heads: int, seq_len: int, n_latents: int
) -> int:
    """Assert the long side is split into chunks that leave a tail; return ``K``."""
    n_chunks = _num_chunks(batch_size, heads, seq_len, n_latents, torch.device("cuda"))
    assert n_chunks > 1, "chunking did not trigger"
    assert seq_len % n_chunks != 0, (
        f"{seq_len} divides evenly into {n_chunks} chunks; the tail path is not run"
    )
    return n_chunks


def _torch_backend_choice(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> str:
    """Backend PyTorch's own SDPA dispatcher would run (``none`` for math)."""
    names = {
        SDPBackend.CUDNN_ATTENTION.value: "cudnn",
        SDPBackend.FLASH_ATTENTION.value: "flash",
        SDPBackend.EFFICIENT_ATTENTION.value: "efficient",
    }
    choice = int(torch._fused_sdp_choice(q, k, v, None, 0.0, False))
    return names.get(choice, "none")


@pytest.fixture
def fresh_probe_cache():
    """Clear the cached backend probe around a test."""
    _probe_encode_backend.cache_clear()
    yield
    _probe_encode_backend.cache_clear()


def _encode_backend(dtype: torch.dtype, head_dim: int) -> str:
    """Backend ``_chunked_encode_sdpa`` picks for CUDA ``dtype`` inputs (or ``none``)."""
    return _select_encode_backend(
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


def test_num_chunks_heuristic():
    """Chunking heuristic returns 1 on CPU/small N/large M and snaps on CUDA."""
    cpu = torch.device("cpu")
    assert _num_chunks(1, 8, 200_000, 64, cpu) == 1
    assert _num_chunks(1, 8, 128, 64, cpu) == 1
    assert _num_chunks(1, 8, 32_768, 512, cpu) == 1

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    cuda = torch.device("cuda")
    assert _num_chunks(1, 8, 128, 64, cuda) == 1
    assert _num_chunks(1, 8, 32_768, 512, cuda) == 1

    k_div = _num_chunks(1, 8, 200_000, 64, cuda)
    assert k_div > 1
    assert 200_000 % k_div == 0

    # A prime N is split into chunks of at least 2048 tokens and leaves a tail.
    k_prime = _assert_chunked_with_tail(1, 8, PRIME_N, 64)
    assert PRIME_N // k_prime >= 2048

    # Enough heads to fill the GPU on their own: nothing to chunk.
    sm_count = torch.cuda.get_device_properties(cuda).multi_processor_count
    assert _num_chunks(1, sm_count, 200_000, 64, cuda) == 1


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_encode_sdpa_float64_fallback():
    """``_chunked_encode_sdpa`` and ``FLARE`` fall back to public SDPA for float64."""
    batch_size, heads, n_queries, seq_len, head_dim = 1, 8, 64, 16384, 16
    assert _num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda")) > 1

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

    got = _sdpa_forward_backward(_chunked_encode_sdpa, q, k, v, grad_out, scale=1.0)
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
@pytest.mark.parametrize("seq_len", [16384, 16411])
def test_chunked_encode_sdpa_parity(dtype, seq_len):
    """Chunked ``_chunked_encode_sdpa`` matches unchunked SDPA on every backend.

    ``seq_len`` covers a divisible ``N`` and a
    prime ``N`` (exact tail chunk). For bf16 and the prime ``N`` the cuDNN, flash,
    efficient and math backends are each forced with ``sdpa_kernel``.
    """
    batch_size, heads, n_queries, head_dim = 2, 4, 64, 32
    if seq_len == PRIME_N:
        # The chunked forward must run and leave a tail.
        _assert_chunked_with_tail(batch_size, heads, seq_len, n_queries)
    elif seq_len >= 16384:
        assert (
            _num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda")) > 1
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
    if dtype == torch.bfloat16 and seq_len == PRIME_N:
        if _can_use_cudnn_attention(q, k, v):
            overrides.append(SDPBackend.CUDNN_ATTENTION)
        if _can_use_flash_attention(q, k, v):
            overrides.append(SDPBackend.FLASH_ATTENTION)
        # With every fused backend off, encode falls back to plain SDPA.
        overrides.append(SDPBackend.MATH)

    got = _sdpa_forward_backward(_chunked_encode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    exact = _fp32_reference(q, k, v, grad_out)
    _assert_sdpa_parity(got, ref, exact, dtype)

    for override in overrides:
        with sdpa_kernel(override):
            got_o = _sdpa_forward_backward(
                _chunked_encode_sdpa, q, k, v, grad_out, scale=1.0
            )
            ref_o = _sdpa_forward_backward(
                F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
            )
        prefix = f"{override.name}/"
        _assert_sdpa_parity(got_o, ref_o, exact, dtype, prefix)

    if dtype == torch.bfloat16 and seq_len == 16384:

        def encode(q_, k_, v_):
            return _chunked_encode_sdpa(q_, k_, v_, scale=1.0)

        q_g, k_g, v_g = (t.detach().clone().requires_grad_(True) for t in (q, k, v))

        # seq_len=16384 satisfies the chunking gate, so a fused kernel is traced.
        # Default context: the kernel of the selected backend, and no other.
        chosen = _encode_backend(dtype, head_dim)
        if chosen != "none":
            graph = "\n".join(_record_aot_forward_graphs(encode, q_g, k_g, v_g))
            _assert_graph_uses_only(graph, chosen)

        # An enclosing sdpa_kernel excluding cuDNN and flash must be honored.
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            assert not torch.backends.cuda.flash_sdp_enabled()
            assert _encode_backend(dtype, head_dim) == "efficient"
            graph = "\n".join(_record_aot_forward_graphs(encode, q_g, k_g, v_g))
            _assert_graph_uses_only(graph, "efficient")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
@pytest.mark.parametrize("seq_len", [16384, 16411])
def test_chunked_decode_sdpa_parity(dtype, seq_len):
    """``_chunked_decode_sdpa`` matches SDPA for small, divisible, and prime N."""
    batch_size, heads, n_queries, head_dim = 1, 8, 64, 32
    if seq_len == PRIME_N:
        _assert_chunked_with_tail(batch_size, heads, seq_len, n_queries)
    elif seq_len >= 16384:
        assert (
            _num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda")) > 1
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

    got = _sdpa_forward_backward(_chunked_decode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    exact = _fp32_reference(q, k, v, grad_out)
    _assert_sdpa_parity(got, ref, exact, dtype)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
@pytest.mark.parametrize("seq_len", [16384, 16411])
def test_chunked_decode_sdpa_unequal_head_dims(dtype, seq_len):
    """``_chunked_decode_sdpa`` handles ``D_k != D_v`` across chunked and tail paths."""
    batch_size, heads, n_queries, dim_qk, dim_v = 1, 8, 64, 16, 32
    if seq_len == PRIME_N:
        _assert_chunked_with_tail(batch_size, heads, seq_len, n_queries)
    else:
        assert (
            _num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda")) > 1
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

    got = _sdpa_forward_backward(_chunked_decode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    assert got[0].shape == (batch_size, heads, seq_len, dim_v)
    exact = _fp32_reference(q, k, v, grad_out)
    _assert_sdpa_parity(got, ref, exact, dtype)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_decode_sdpa_batch_broadcast_fallback():
    """``_chunked_decode_sdpa`` falls back cleanly when batch sizes broadcast."""
    q = torch.randn(1, 8, 16384, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 8, 64, 16, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 8, 64, 16, device="cuda", dtype=torch.bfloat16)
    out = _chunked_decode_sdpa(q, k, v, scale=1.0)
    ref = F.scaled_dot_product_attention(q, k, v, scale=1.0)
    assert out.shape == ref.shape == (2, 8, 16384, 16)
    _assert_sdpa_close(out, ref, torch.bfloat16, "broadcast_batch")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_encode_sdpa_autocast():
    """``_chunked_encode_sdpa`` matches SDPA under ``torch.autocast('cuda', bf16)``."""
    batch_size, heads, n_queries, seq_len, head_dim = 2, 4, 64, 16384, 32
    q = torch.randn(batch_size, heads, n_queries, head_dim, device="cuda")
    k = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda")
    v = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda")
    grad_out = torch.randn_like(q)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = _sdpa_forward_backward(_chunked_encode_sdpa, q, k, v, grad_out, scale=1.0)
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
    seq_len, heads, dim_head, n_queries = PRIME_N, 8, 32, 64
    dim = heads * dim_head
    # Both the encode and the decode of this model split a prime N with a tail.
    _assert_chunked_with_tail(batch_size, heads, seq_len, n_queries)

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
        chosen = _encode_backend(dtype, dim_head)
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
                lambda q_, k_, v_: _chunked_encode_sdpa(q_, k_, v_, scale=1.0),
                q_probe,
                k_probe,
                v_probe,
            )
        )
        _assert_graph_uses_only(graph_enc, chosen)


class _TensorSubclass(torch.Tensor):
    """A tensor subclass, standing in for ``ShardTensor`` and ``DTensor``."""


def test_any_sharded():
    """Only tensor subclasses count; plain tensors and parameters do not.

    The check must be a type test, not ``has_torch_function``: that returns
    False for a ``ShardTensor`` under ``torch.compile`` and for a ``DTensor``
    even in eager.
    """
    plain = torch.randn(4)
    param = torch.nn.Parameter(torch.randn(4))
    subclass = torch.randn(4).as_subclass(_TensorSubclass)

    assert not _any_sharded()
    assert not _any_sharded(plain, param)
    assert _any_sharded(subclass)
    assert _any_sharded(plain, subclass, param)


def test_chunked_sdpa_cpu_fallback():
    """On CPU both passes are plain SDPA, however long the sequences are."""
    torch.manual_seed(0)
    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 5000, 16)
    v = torch.randn(1, 2, 5000, 16)
    cpu = torch.device("cpu")
    assert _num_chunks(1, 2, 5000, 8, cpu) == 1

    encode = _chunked_encode_sdpa(q, k, v, scale=1.0)
    torch.testing.assert_close(
        encode, F.scaled_dot_product_attention(q, k, v, scale=1.0), atol=0, rtol=0
    )
    # Decode: the 5000 tokens are the queries, the 8 latents the keys/values.
    latents = torch.randn(1, 2, 8, 16)
    decode = _chunked_decode_sdpa(k, q, latents, scale=1.0)
    torch.testing.assert_close(
        decode, F.scaled_dot_product_attention(k, q, latents, scale=1.0), atol=0, rtol=0
    )


@pytest.mark.parametrize(
    "batch_size,heads,long_len,short_len,expected",
    [
        # 132 SMs / 8 heads -> 17 chunks; 16 is the closest divisor of 200000.
        (1, 8, 200_000, 64, 16),
        # Prime N: capped at N // 2048 = 8 chunks, no divisor to snap to.
        (1, 8, PRIME_N, 64, 8),
        # Capped at 9 chunks; 8 is the closest divisor of 20000.
        (1, 8, 20_000, 64, 8),
        # 16 and 18 both divide 36864 and are equally close to 17: the smaller.
        (1, 8, 36_864, 64, 16),
        # The target or the cap already divides N.
        (2, 4, 16_384, 64, 8),
        (4, 8, 200_000, 64, 5),
        (1, 8, 32_768, 256, 16),
        (1, 8, 4096, 64, 2),
        # One head: 132 chunks wanted, capped at 97; 80 is the closest divisor.
        (1, 1, 200_000, 64, 80),
        # No chunking: enough heads, short N, or too many latents.
        (1, 132, 200_000, 64, 1),
        (1, 8, 4095, 64, 1),
        (1, 8, 128, 64, 1),
        (1, 8, 32_768, 257, 1),
        (1, 8, 32_768, 512, 1),
    ],
)
def test_num_chunks_exact_values(
    monkeypatch, batch_size, heads, long_len, short_len, expected
):
    """``_num_chunks`` returns exact chunk counts for a 132-SM GPU (runs on CPU)."""
    monkeypatch.setattr(
        "physicsnemo.utils._chunked_sdpa._get_sm_count", lambda _index: 132
    )
    # Only the device type and index are read; no CUDA runtime is needed.
    cuda = torch.device("cuda", 0)
    assert _num_chunks(batch_size, heads, long_len, short_len, cuda) == expected
    assert _num_chunks(batch_size, heads, long_len, short_len, torch.device("cpu")) == 1


def test_chunked_decode_tail_cpu(monkeypatch):
    """Chunked decode with a tail matches plain SDPA (runs on CPU).

    ``_num_chunks`` is patched to 8, so the prime ``N`` leaves 3 tail rows.
    """
    n_chunks = 8
    monkeypatch.setattr(
        "physicsnemo.utils._chunked_sdpa._num_chunks", lambda *a, **kw: n_chunks
    )
    assert PRIME_N % n_chunks != 0
    torch.manual_seed(0)
    batch_size, heads, n_latents, head_dim = 1, 2, 64, 16
    dtype = torch.float64
    q = torch.randn(batch_size, heads, PRIME_N, head_dim, dtype=dtype)
    k = torch.randn(batch_size, heads, n_latents, head_dim, dtype=dtype)
    v = torch.randn(batch_size, heads, n_latents, head_dim, dtype=dtype)
    grad_out = torch.randn_like(q)

    got = _sdpa_forward_backward(_chunked_decode_sdpa, q, k, v, grad_out, scale=0.5)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=0.5
    )
    assert got[0].shape == ref[0].shape
    for g, r in zip(got, ref):
        torch.testing.assert_close(g, r, atol=1e-10, rtol=1e-10)


def _cpu_flash_sdpa_fwd(q, k, v, backend, *, scale=None):
    """CPU stand-in for ``_aten_sdpa_fwd``: the CPU flash kernel returns its log-sum-exp."""
    out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        q, k, v, 0.0, False, scale=scale
    )
    return out, lse, torch.empty(0), torch.empty(0)


@pytest.mark.parametrize("seq_len", [16384, PRIME_N])
def test_encode_local_fwd_merge_cpu(monkeypatch, seq_len):
    """Chunked encode forward merges chunks and tail exactly (runs on CPU).

    The fused CUDA kernels are replaced by the CPU flash kernel, so the chunk
    split, the tail call and the log-sum-exp merge of ``_encode_local_fwd``
    run in CPU CI. Dropping or shifting the 3-key tail of the prime ``N``
    moves the output by about 1e-2 relative.
    """
    monkeypatch.setattr(
        "physicsnemo.utils._chunked_sdpa._aten_sdpa_fwd", _cpu_flash_sdpa_fwd
    )
    torch.manual_seed(0)
    batch_size, heads, n_queries, head_dim, n_chunks = 1, 2, 64, 16, 8
    scale = head_dim**-0.5
    q = torch.randn(batch_size, heads, n_queries, head_dim)
    k = torch.randn(batch_size, heads, seq_len, head_dim)
    v = torch.randn(batch_size, heads, seq_len, head_dim)

    out, lse, _seed, _offset, lse_layout = _encode_local_fwd(
        q, k, v, "flash", n_chunks, scale=scale
    )

    q64, k64, v64 = q.double(), k.double(), v.double()
    ref_out = F.scaled_dot_product_attention(q64, k64, v64, scale=scale)
    ref_lse = torch.logsumexp(q64 @ k64.transpose(-2, -1) * scale, dim=-1)

    assert out.shape == ref_out.shape
    assert out.dtype == torch.float32
    assert lse.shape == (batch_size, heads, n_queries)
    assert lse.dtype == torch.float32
    assert lse_layout == (3, n_queries)
    err = ((out.double() - ref_out).norm() / ref_out.norm()).item()
    assert err <= 1e-4, f"out rel L2 error {err:.3e} > 1e-4"
    torch.testing.assert_close(lse.double(), ref_lse, atol=1e-4, rtol=0)

    # The unchunked call returns the same plain log-sum-exp.
    out_1, lse_1, _, _, lse_layout_1 = _encode_local_fwd(
        q, k, v, "flash", 1, scale=scale
    )
    assert lse_layout_1 == lse_layout
    torch.testing.assert_close(out, out_1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, lse_1, atol=1e-4, rtol=0)


def test_kernel_lse_layout_round_trip():
    """``_split_kernel_lse`` / ``_lse_kernel_layout`` invert each kernel layout."""
    torch.manual_seed(0)
    batch_size, heads, n_queries = 2, 3, 40
    plain = torch.randn(batch_size, heads, n_queries)

    # Flash: plain (B, H, S_q).
    lse, layout = _split_kernel_lse(plain, n_queries)
    assert layout == (3, n_queries)
    torch.testing.assert_close(lse, plain, atol=0, rtol=0)
    torch.testing.assert_close(_lse_kernel_layout(lse, layout), plain, atol=0, rtol=0)

    # cuDNN: (B, H, S_q, 1).
    lse, layout = _split_kernel_lse(plain.unsqueeze(-1), n_queries)
    assert layout == (4, n_queries)
    torch.testing.assert_close(lse, plain, atol=0, rtol=0)
    rebuilt = _lse_kernel_layout(lse, layout)
    assert rebuilt.shape == (batch_size, heads, n_queries, 1)
    torch.testing.assert_close(rebuilt.squeeze(-1), plain, atol=0, rtol=0)

    # Efficient attention: sequence dim padded to an alignment multiple.
    padded = torch.full((batch_size, heads, 64), float("inf"))
    padded[..., :n_queries] = plain
    lse, layout = _split_kernel_lse(padded, n_queries)
    assert layout == (3, 64)
    torch.testing.assert_close(lse, plain, atol=0, rtol=0)
    rebuilt = _lse_kernel_layout(lse, layout)
    assert rebuilt.shape == padded.shape
    torch.testing.assert_close(rebuilt[..., :n_queries], plain, atol=0, rtol=0)
    assert torch.count_nonzero(rebuilt[..., n_queries:]) == 0


def test_select_encode_backend_cpu():
    """CPU inputs never get a fused backend."""
    dtypes, head_dims = (torch.float16,) * 3, (16,) * 3
    assert (
        _select_encode_backend(
            "cpu", None, dtypes, head_dims, None, allow_fallback_none=True
        )
        == "none"
    )
    assert _select_encode_backend("cpu", None, dtypes, head_dims, None) == "efficient"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_select_encode_backend_unsupported_dtype(fresh_probe_cache):
    """No fused backend runs float64, so encode keeps plain SDPA."""
    index = torch.cuda.current_device()
    dtypes, head_dims = (torch.float64,) * 3, (16,) * 3
    assert (
        _select_encode_backend(
            "cuda", index, dtypes, head_dims, None, allow_fallback_none=True
        )
        == "none"
    )
    # Mixed dtypes are not fused either.
    mixed = (torch.bfloat16, torch.float32, torch.bfloat16)
    assert (
        _select_encode_backend(
            "cuda", index, mixed, head_dims, None, allow_fallback_none=True
        )
        == "none"
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_select_encode_backend_autocast_keeps_float64(fresh_probe_cache):
    """CUDA autocast only downcasts float32, so float64 inputs stay unfused."""
    index = torch.cuda.current_device()
    assert (
        _select_encode_backend(
            "cuda",
            index,
            (torch.float64,) * 3,
            (16,) * 3,
            torch.bfloat16,
            allow_fallback_none=True,
        )
        == "none"
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_select_encode_backend_unequal_head_dims_deterministic(fresh_probe_cache):
    """Unequal ``D_k`` / ``D_v`` under deterministic mode matches PyTorch's
    dispatcher and never promotes a rejected flash/cuDNN probe to efficient."""
    from torch.nn.attention import SDPBackend

    index = torch.cuda.current_device()
    device = torch.device("cuda", index)
    dtypes = (torch.bfloat16,) * 3
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        q = torch.zeros(
            1, 1, 8, 16, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.zeros(
            1, 1, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.zeros(
            1, 1, 16, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        choice = int(torch._fused_sdp_choice(q, k, v, None, 0.0, False))
        expected = {
            int(SDPBackend.CUDNN_ATTENTION): "none",
            int(SDPBackend.FLASH_ATTENTION): "none",
            int(SDPBackend.EFFICIENT_ATTENTION): "efficient",
        }.get(choice, "none")
        assert (
            _select_encode_backend(
                "cuda", index, dtypes, (16, 16, 32), None, allow_fallback_none=True
            )
            == expected
        )
    finally:
        torch.use_deterministic_algorithms(prev)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_encode_backend_matches_pytorch_dispatcher(fresh_probe_cache):
    """Encode picks the backend plain SDPA would, in every dispatcher setting.

    The choice must follow PyTorch's own (``torch._fused_sdp_choice``), not a
    fixed cuDNN, flash, efficient order: PyTorch only prefers cuDNN on some
    GPUs and cuDNN versions, honors ``sdpa_kernel(..., set_priority=True)``, and
    rules cuDNN out under deterministic mode.
    """
    dtype, head_dim = torch.bfloat16, 16

    def make(length: int) -> torch.Tensor:
        return torch.randn(
            1, 8, length, head_dim, device="cuda", dtype=dtype, requires_grad=True
        )

    q, k, v = make(64), make(PRIME_N), make(PRIME_N)

    def selected() -> str:
        return _select_encode_backend(
            "cuda",
            torch.cuda.current_device(),
            (dtype,) * 3,
            (head_dim,) * 3,
            None,
            allow_fallback_none=True,
        )

    default = _torch_backend_choice(q, k, v)
    assert selected() == default

    # A user-set priority order: efficient first, then cuDNN, then flash.
    order = [
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
    ]
    with sdpa_kernel(order, set_priority=True):
        assert _torch_backend_choice(q, k, v) == "efficient"
        assert selected() == "efficient"
    assert selected() == default, "choice leaked out of the sdpa_kernel context"

    # Deterministic mode, turned on after a warm call: a cached cuDNN choice must
    # not survive it, because cuDNN SDPA is not deterministic.
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert selected() == _torch_backend_choice(q, k, v)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    assert selected() == default, "choice leaked out of deterministic mode"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_chunked_encode_sdpa_unequal_head_dims(dtype):
    """``D_k != D_v`` works through the chunked encode, including the tail."""
    batch_size, heads, n_queries, dim_qk, dim_v = 1, 8, 64, 16, 32
    _assert_chunked_with_tail(batch_size, heads, PRIME_N, n_queries)

    inv_scale = dim_qk**-0.25
    q = (
        torch.randn(batch_size, heads, n_queries, dim_qk, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, PRIME_N, dim_qk, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, PRIME_N, dim_v, device="cuda", dtype=dtype)
    grad_out = torch.randn(
        batch_size, heads, n_queries, dim_v, device="cuda", dtype=dtype
    )

    got = _sdpa_forward_backward(_chunked_encode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    assert got[0].shape == (batch_size, heads, n_queries, dim_v)
    exact = _fp32_reference(q, k, v, grad_out)
    _assert_sdpa_parity(got, ref, exact, dtype)


def _flare_for_compile() -> FLARE:
    """A small bf16 FLARE with 8 heads and 64 latents on CUDA."""
    torch.manual_seed(0)
    return FLARE(dim=128, heads=8, dim_head=16, n_global_queries=64, dropout=0.0).to(
        device="cuda", dtype=torch.bfloat16
    )


def _flare_step(model: FLARE, fn, n_points: int, dtype: torch.dtype = torch.bfloat16):
    """Forward and backward of ``fn`` on ``n_points`` points of fixed data.

    Returns the output, the input gradient and every parameter gradient.
    """
    gen = torch.Generator(device="cuda").manual_seed(n_points)
    shape = (1, n_points, 128)
    x_bf16 = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.1
    )
    grad_out_bf16 = torch.randn(
        shape, device="cuda", dtype=torch.bfloat16, generator=gen
    ) / (n_points**0.5)
    x = x_bf16.to(dtype).detach().requires_grad_(True)
    grad_out = grad_out_bf16.to(dtype)

    model.zero_grad(set_to_none=True)
    out = fn(x)
    out.backward(grad_out)
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    return out.detach().clone(), x.grad.detach().clone(), grads


def _flare_fp32_ref(model: FLARE) -> FLARE:
    """Return an fp32 copy of ``model`` with identical weights for reference checks."""
    model32 = FLARE(dim=128, heads=8, dim_head=16, n_global_queries=64, dropout=0.0).to(
        device="cuda", dtype=torch.float32
    )
    model32.load_state_dict({k: v.float() for k, v in model.state_dict().items()})
    return model32


def _assert_flare_steps_match(got, eager, ref, label: str) -> None:
    """Assert compiled bf16 error against fp32 stays within 2x eager bf16 error."""
    triples = {"out": (got[0], eager[0], ref[0]), "x.grad": (got[1], eager[1], ref[1])}
    triples.update({f"param/{n}": (got[2][n], eager[2][n], ref[2][n]) for n in ref[2]})
    for name, (g, e, r) in triples.items():
        e_compiled = _rel_l2_error(g, r)
        e_eager = _rel_l2_error(e, r)
        assert e_compiled <= 2 * e_eager + 1e-3, (
            f"{label} {name}: compiled bf16 rel err {e_compiled:.3e} vs "
            f"eager bf16 {e_eager:.3e} (both against fp32 eager)"
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.timeout(600)
def test_flare_compile_dynamic_shapes(monkeypatch):
    """``torch.compile(dynamic=True)`` compiles FLARE once for varying N.

    Dynamo traces point counts as symbolic sizes here. The chunk count needs a
    concrete size, so the chunked paths must step aside (one chunk) rather than
    trace a symbolic chunk count, and the encode must not take its attention
    scale through the autograd function as a traced float.
    """
    from physicsnemo.utils import _chunked_sdpa

    model = _flare_for_compile()
    model32 = _flare_fp32_ref(model)
    sizes = (16384, 20480)
    # dynamic=True steps aside to one chunk, so compare against unchunked eager
    # (chunked eager reduces bf16 rounding on small-norm bias grads, making it
    # a tighter baseline than plain SDPA).
    with monkeypatch.context() as mp:
        mp.setattr(_chunked_sdpa, "_num_chunks", lambda *a, **kw: 1)
        eager = {n: _flare_step(model, model, n) for n in sizes}
    ref = {n: _flare_step(model32, model32, n, dtype=torch.float32) for n in sizes}

    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True, dynamic=True)
    for n in sizes:
        _assert_flare_steps_match(
            _flare_step(model, compiled, n),
            eager[n],
            ref[n],
            f"dynamic=True N={n}",
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.timeout(600)
def test_flare_compile_default_varying_point_counts(monkeypatch):
    """The default ``torch.compile`` handles varying N without graph breaks.

    Point counts change from sample to sample at inference, so after the first
    call Dynamo marks N dynamic. The chunk-count search must not graph-break
    there (a ``min`` with a non-constant key did), and the number of graphs
    stays what a plain model gets: one static, then one dynamic.
    """
    from torch._dynamo.utils import counters

    from physicsnemo.utils import _chunked_sdpa

    model = _flare_for_compile()
    model32 = _flare_fp32_ref(model)
    sizes = (16384, 20480, 24576, 28672)
    # First call is static (chunked); subsequent calls are dynamic (unchunked).
    eager = {sizes[0]: _flare_step(model, model, sizes[0])}
    with monkeypatch.context() as mp:
        mp.setattr(_chunked_sdpa, "_num_chunks", lambda *a, **kw: 1)
        for n in sizes[1:]:
            eager[n] = _flare_step(model, model, n)
    ref = {n: _flare_step(model32, model32, n, dtype=torch.float32) for n in sizes}

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(model)
    for n in sizes:
        _assert_flare_steps_match(
            _flare_step(model, compiled, n),
            eager[n],
            ref[n],
            f"default compile N={n}",
        )

    assert not counters["graph_break"], dict(counters["graph_break"])
    assert counters["stats"]["unique_graphs"] <= 2, counters["stats"]["unique_graphs"]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_flare_no_grad_and_inference_mode():
    """FLARE gives the same output under ``no_grad`` and ``inference_mode``.

    A prime point count takes the chunked encode and decode with their tails.
    """
    _assert_chunked_with_tail(1, 8, PRIME_N, 64)
    model = _flare_for_compile()
    x = torch.randn(1, PRIME_N, 128, device="cuda", dtype=torch.bfloat16) * 0.1

    ref = model(x).detach()
    with torch.no_grad():
        out_no_grad = model(x)
    with torch.inference_mode():
        out_inference = model(x)

    assert not out_no_grad.requires_grad
    assert out_inference.is_inference()
    _assert_sdpa_close(out_no_grad, ref, torch.bfloat16, "no_grad")
    _assert_sdpa_close(out_inference, ref, torch.bfloat16, "inference_mode")
