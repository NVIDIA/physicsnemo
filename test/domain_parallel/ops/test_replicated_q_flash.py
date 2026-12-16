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

"""Replicated-Q / sharded-KV SDPA: parity against unsharded SDPA across
backends (``auto``, which follows PyTorch's own SDPA backend choice, and
``sdpa_kernel``-forced efficient), dtypes, uneven shards, head dims, and local
chunking of long shards, including the exact tail of a prime-length shard."""

import contextlib

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.tensor.placement_types import Replicate, Shard
from torch.nn.attention import SDPBackend, sdpa_kernel

from physicsnemo.distributed import DistributedManager
from physicsnemo.domain_parallel import scatter_tensor
from physicsnemo.utils._chunked_sdpa import (
    _num_chunks,
    _probe_encode_backend,
    _select_encode_backend,
)

from .utils import (
    collective_assert,
    default_tensor_comparison,
    numerical_shard_tensor_check,
    sharded_to_local,
    validate_shard_tensor_spec,
)

# Relative L2 bound for fp16/bf16 outputs and gradients. An elementwise
# tolerance cannot be used: the outputs are ~0.05 and the gradients below 0.01,
# so a loose one passes an all-zero result, and a dropped chunk or tail (a
# relative L2 error above 1e-2) with it.
_HALF_REL_L2 = 1e-2


def _rel_l2_comparison(output, d_output, atol, rtol, group=None) -> bool:
    """Collectively assert a relative L2 error of at most ``rtol`` (``atol`` unused)."""
    if hasattr(d_output, "_spec"):
        validate_shard_tensor_spec(d_output, group)
    expected = output.detach().float()
    actual = sharded_to_local(d_output).detach().float()
    err = ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()
    collective_assert(err <= rtol, f"relative L2 error {err:.3e} > {rtol:.1e}", group)
    return True


def _parity_check_kwargs(dtype: torch.dtype) -> dict:
    """Comparison settings for ``numerical_shard_tensor_check`` by dtype.

    fp32 is compared elementwise; fp16/bf16 by relative L2 error.
    """
    if dtype == torch.float32:
        compare, tol = default_tensor_comparison, 1e-4
    else:
        compare, tol = _rel_l2_comparison, _HALF_REL_L2
    return {
        "fwd_comparison_fn": compare,
        "grad_comparison_fn": compare,
        "atol": tol,
        "rtol": tol,
    }


def _ap():
    from physicsnemo.domain_parallel.shard_utils import attention_patches as ap

    return ap


def _backend_helper():
    return _ap()._replicated_q_sdpa_backend


def torch_can_use_flash(q, k, v) -> bool:
    r"""PyTorch's own flash eligibility for these shapes (with grad)."""
    if not q.is_cuda:
        return False
    params = torch.backends.cuda.SDPAParams(
        *(t.detach().requires_grad_(True) for t in (q, k, v)), None, 0.0, False, False
    )
    return torch.backends.cuda.can_use_flash_attention(params)


def torch_can_use_cudnn(q, k, v) -> bool:
    r"""PyTorch's own cuDNN eligibility for these shapes (with grad)."""
    if (
        not q.is_cuda
        or not hasattr(torch.backends.cuda, "can_use_cudnn_attention")
        or not torch.backends.cuda.cudnn_sdp_enabled()
    ):
        return False
    params = torch.backends.cuda.SDPAParams(
        *(t.detach().requires_grad_(True) for t in (q, k, v)), None, 0.0, False, False
    )
    return torch.backends.cuda.can_use_cudnn_attention(params)


_BACKEND_NAMES = {
    SDPBackend.CUDNN_ATTENTION.value: "cudnn",
    SDPBackend.FLASH_ATTENTION.value: "flash",
    SDPBackend.EFFICIENT_ATTENTION.value: "efficient",
}


def torch_backend_choice(q, k, v) -> str:
    r"""Backend PyTorch's own SDPA dispatcher runs for these inputs (with grad).

    When it picks no fused backend (math), the efficient kernel stays, as in
    the replicated-q selector.
    """
    qg, kg, vg = (t.detach().requires_grad_(True) for t in (q, k, v))
    choice = int(torch._fused_sdp_choice(qg, kg, vg, None, 0.0, False))
    return _BACKEND_NAMES.get(choice, "efficient")


def expected_backend(q, k, v) -> str:
    r"""Backend the selector should pick: the one PyTorch's dispatcher picks.

    The raw cuDNN and flash ops do not pad the head dim, so they run only for
    equal head dims that are a multiple of 8 and at most 256, in half
    precision. Anything else stays on the efficient kernel.
    """
    choice = torch_backend_choice(q, k, v)
    if choice in ("cudnn", "flash"):
        head_dim = q.shape[-1]
        raw_op_ok = (
            q.dtype in (torch.float16, torch.bfloat16)
            and head_dim <= 256
            and head_dim % 8 == 0
            and head_dim == k.shape[-1] == v.shape[-1]
        )
        if not raw_op_ok:
            return "efficient"
    return choice


@pytest.fixture
def fresh_backend_cache():
    r"""Clear the cached backend probe around a test."""
    _probe_encode_backend.cache_clear()
    yield
    _probe_encode_backend.cache_clear()


def _sum_of_squares(out):
    """Loss with O(1) gradients (the default mean gives ~1e-6 grads here)."""
    return out.float().square().sum()


class ReplicatedQSDPA(torch.nn.Module):
    r"""TESTING ONLY: SDPA, optionally under a forced ``sdpa_kernel`` backend.

    Under a sharded run it also asserts that the replicated-q selector picked
    ``expected_backend`` for the local shards and, if ``expect_chunked``, that
    the local keys/values are long enough to be split into chunks. With
    ``expect_tail`` the chunks must also leave a tail (the shard length is not a
    multiple of the chunk count), so the exact tail call runs.
    """

    def __init__(
        self,
        force_efficient: bool,
        expected_backend: str,
        expect_chunked: bool = False,
        expect_tail: bool = False,
    ) -> None:
        super().__init__()
        self.force_efficient = force_efficient
        self.expected_backend = expected_backend
        self.expect_chunked = expect_chunked
        self.expect_tail = expect_tail

    def forward(self, q, k, v):
        ctx = (
            sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
            if self.force_efficient
            else contextlib.nullcontext()
        )
        with ctx:
            if hasattr(q, "_spec"):
                lq, lk, lv = q.to_local(), k.to_local(), v.to_local()
                got = _backend_helper()(lq, lk, lv)
                assert got == self.expected_backend
                if self.expect_chunked or self.expect_tail:
                    n_chunks = _num_chunks(
                        lq.shape[0], lq.shape[1], lk.shape[2], lq.shape[2], lq.device
                    )
                    assert n_chunks > 1
                    if self.expect_tail:
                        assert lk.shape[2] % n_chunks != 0
            return F.scaled_dot_product_attention(q, k, v)


@pytest.mark.multigpu_static
@pytest.mark.timeout(300)
@pytest.mark.parametrize("backend", ["auto", "efficient"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str
)
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("head_dim", [16, 64])
@pytest.mark.parametrize("seq_len_kv", [1001, 4099, 20001, 65537])
def test_replicated_q_flash_parity(
    distributed_mesh, backend, dtype, batch_size, head_dim, seq_len_kv
):
    r"""Sharded vs unsharded output and q/k/v grads (uneven KV shards)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    dm = DistributedManager()
    H, Sq = 8, 64
    mk = lambda s: torch.randn(  # noqa: E731
        batch_size, H, s, head_dim, device=dm.device, dtype=dtype
    )
    q, k, v = mk(Sq), mk(seq_len_kv), mk(seq_len_kv)

    sq = scatter_tensor(q, 0, distributed_mesh, (Replicate(),), requires_grad=True)
    sk = scatter_tensor(k, 0, distributed_mesh, (Shard(2),), requires_grad=True)
    sv = scatter_tensor(v, 0, distributed_mesh, (Shard(2),), requires_grad=True)

    expected = expected_backend(q, k, v) if backend == "auto" else "efficient"
    # Local shards of at least 4096 keys are split into chunks in the forward
    # (the shortest shard holds seq_len_kv // world_size keys).
    expect_chunked = seq_len_kv // distributed_mesh.size(0) >= 4096

    numerical_shard_tensor_check(
        distributed_mesh,
        ReplicatedQSDPA(backend == "efficient", expected, expect_chunked),
        [sq, sk, sv],
        {},
        check_grads=True,
        **_parity_check_kwargs(dtype),
        loss_fn=_sum_of_squares,
        output_check_fn=_check_replicated,
    )


def _check_replicated(out):
    assert out._spec.placements == (Replicate(),)


def test_replicated_q_backend_selector(fresh_backend_cache):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    helper = _backend_helper()
    dev = "cuda"
    q = torch.randn(1, 8, 64, 16, device=dev, dtype=torch.float16)
    k = torch.randn(1, 8, 100, 16, device=dev, dtype=torch.float16)
    assert helper(q, k, k) == expected_backend(q, k, k)
    assert helper(q.float(), k.float(), k.float()) == "efficient"
    # The raw cuDNN and flash ops do not pad the head dim.
    q12, k12 = q[..., :12], k[..., :12]
    assert helper(q12, k12, k12) == "efficient"


def test_replicated_q_backend_respects_torch_capability(
    monkeypatch, fresh_backend_cache
):
    r"""The selector asks PyTorch's dispatcher once per configuration, and keeps
    the efficient kernel where PyTorch picks neither cuDNN nor flash (e.g. sm75,
    a build without them)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    helper = _backend_helper()
    q = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 8, 100, 64, device="cuda", dtype=torch.bfloat16)
    index = torch.cuda.current_device()
    calls = []

    def efficient_only(*args, **kwargs):
        calls.append(args)
        return SDPBackend.EFFICIENT_ATTENTION.value

    monkeypatch.setattr(torch, "_fused_sdp_choice", efficient_only)
    assert helper(q, k, k) == "efficient"
    assert helper(q, k, k) == "efficient"
    assert len(calls) == 1, "the probe must be cached per configuration"

    # No fused backend at all (PyTorch would run math): replicated-q keeps the
    # efficient kernel, while the encode path reports that it has none.
    _probe_encode_backend.cache_clear()
    monkeypatch.setattr(
        torch, "_fused_sdp_choice", lambda *args, **kwargs: SDPBackend.MATH.value
    )
    assert helper(q, k, k) == "efficient"
    assert (
        _select_encode_backend(
            "cuda",
            index,
            (torch.bfloat16,) * 3,
            (64,) * 3,
            None,
            allow_fallback_none=True,
        )
        == "none"
    )


def test_replicated_q_backend_respects_sdpa_kernel(fresh_backend_cache):
    r"""An ``sdpa_kernel`` context, a user-set priority order and deterministic
    mode steer the selector exactly as they steer plain SDPA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    helper = _backend_helper()
    q = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 8, 100, 64, device="cuda", dtype=torch.float16)
    # Eligibility is probed in the default context, before forcing a backend.
    default = expected_backend(q, k, k)
    can_cudnn = torch_can_use_cudnn(q, k, k)
    can_flash = torch_can_use_flash(q, k, k)

    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        assert not torch.backends.cuda.flash_sdp_enabled()
        assert not torch.backends.cuda.cudnn_sdp_enabled()
        assert helper(q, k, k) == "efficient"
    if can_flash:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            assert helper(q, k, k) == "flash"
    if can_cudnn:
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            assert helper(q, k, k) == "cudnn"
    assert helper(q, k, k) == default

    # A user-set priority order: efficient first, then cuDNN, then flash.
    order = [
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
    ]
    with sdpa_kernel(order, set_priority=True):
        assert expected_backend(q, k, k) == "efficient"
        assert helper(q, k, k) == "efficient"
    assert helper(q, k, k) == default, "choice leaked out of the sdpa_kernel context"

    # Deterministic mode, turned on after the cache is warm: cuDNN SDPA is not
    # deterministic, so a cached cuDNN choice must not survive it.
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert helper(q, k, k) == expected_backend(q, k, k)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    assert helper(q, k, k) == default, "choice leaked out of deterministic mode"


@pytest.mark.multigpu_static
@pytest.mark.timeout(300)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
def test_replicated_q_chunked_tail_parity(distributed_mesh, dtype):
    r"""Sharded vs unsharded when every local shard leaves a chunk tail.

    ``16411 * world_size`` keys split evenly into shards of the prime length
    16411. No chunk count divides a prime, so the chunked forward must run its
    exact tail call on every rank (asserted on the local shard).
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    dm = DistributedManager()
    batch_size, H, Sq, head_dim = 1, 8, 64, 16
    seq_len_kv = 16411 * distributed_mesh.size(0)
    mk = lambda s: torch.randn(  # noqa: E731
        batch_size, H, s, head_dim, device=dm.device, dtype=dtype
    )
    q, k, v = mk(Sq), mk(seq_len_kv), mk(seq_len_kv)

    sq = scatter_tensor(q, 0, distributed_mesh, (Replicate(),), requires_grad=True)
    sk = scatter_tensor(k, 0, distributed_mesh, (Shard(2),), requires_grad=True)
    sv = scatter_tensor(v, 0, distributed_mesh, (Shard(2),), requires_grad=True)

    numerical_shard_tensor_check(
        distributed_mesh,
        ReplicatedQSDPA(False, expected_backend(q, k, v), True, True),
        [sq, sk, sv],
        {},
        check_grads=True,
        **_parity_check_kwargs(dtype),
        loss_fn=_sum_of_squares,
        output_check_fn=_check_replicated,
    )
