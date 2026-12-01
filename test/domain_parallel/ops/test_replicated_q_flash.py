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
backends (``auto`` and ``sdpa_kernel``-forced efficient), dtypes, uneven shards, head dims."""

import contextlib

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.tensor.placement_types import Replicate, Shard
from torch.nn.attention import SDPBackend, sdpa_kernel

from physicsnemo.distributed import DistributedManager
from physicsnemo.domain_parallel import scatter_tensor

from .utils import numerical_shard_tensor_check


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


@pytest.fixture
def fresh_backend_cache():
    r"""Clear the cached flash capability probe around a test."""
    _ap()._flash_attention_supported.cache_clear()
    yield
    _ap()._flash_attention_supported.cache_clear()


def _sum_of_squares(out):
    """Loss with O(1) gradients (the default mean gives ~1e-6 grads here)."""
    return out.float().square().sum()


class ReplicatedQSDPA(torch.nn.Module):
    r"""TESTING ONLY: SDPA, optionally under a forced ``sdpa_kernel`` backend.

    Under a sharded run it also asserts that the replicated-q selector picked
    ``expected_backend`` for the local shards.
    """

    def __init__(self, force_efficient: bool, expected_backend: str) -> None:
        super().__init__()
        self.force_efficient = force_efficient
        self.expected_backend = expected_backend

    def forward(self, q, k, v):
        ctx = (
            sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
            if self.force_efficient
            else contextlib.nullcontext()
        )
        with ctx:
            if hasattr(q, "_spec"):
                got = _backend_helper()(q.to_local(), k.to_local(), v.to_local())
                assert got == self.expected_backend
            return F.scaled_dot_product_attention(q, k, v)


@pytest.mark.multigpu_static
@pytest.mark.timeout(300)
@pytest.mark.parametrize("backend", ["auto", "efficient"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str
)
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("head_dim", [16, 64])
@pytest.mark.parametrize("seq_len_kv", [1001, 4099, 20001])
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

    flash_ok = dtype != torch.float32 and torch_can_use_flash(q, k, v)
    expected = "flash" if flash_ok and backend == "auto" else "efficient"
    # Elementwise tolerance; fp16/bf16 outputs and grads agree to ~2e-2.
    tol = 1e-4 if dtype == torch.float32 else 5e-2

    numerical_shard_tensor_check(
        distributed_mesh,
        ReplicatedQSDPA(backend == "efficient", expected),
        [sq, sk, sv],
        {},
        check_grads=True,
        atol=tol,
        rtol=tol,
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
    flash_ok = torch_can_use_flash(q, k, k)
    assert helper(q, k, k) == ("flash" if flash_ok else "efficient")
    assert helper(q.float(), k.float(), k.float()) == "efficient"
    # The raw flash op does not pad the head dim.
    q12, k12 = q[..., :12], k[..., :12]
    assert helper(q12, k12, k12) == "efficient"


def test_replicated_q_backend_respects_torch_capability(
    monkeypatch, fresh_backend_cache
):
    r"""Where PyTorch says flash cannot run (e.g. sm75, a build without flash),
    the efficient kernel is kept."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    helper = _backend_helper()
    q = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 8, 100, 64, device="cuda", dtype=torch.bfloat16)
    calls = []

    def no_flash(params, debug=False):
        calls.append(params)
        return False

    monkeypatch.setattr(torch.backends.cuda, "can_use_flash_attention", no_flash)
    assert helper(q, k, k) == "efficient"
    assert helper(q, k, k) == "efficient"
    assert len(calls) == 1, "capability probe must be cached per configuration"


def test_replicated_q_backend_respects_sdpa_kernel(fresh_backend_cache):
    r"""An ``sdpa_kernel`` context that excludes flash keeps the selector off flash."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    helper = _backend_helper()
    q = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 8, 100, 64, device="cuda", dtype=torch.float16)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        assert not torch.backends.cuda.flash_sdp_enabled()
        assert helper(q, k, k) == "efficient"
    expected = "flash" if torch_can_use_flash(q, k, k) else "efficient"
    assert helper(q, k, k) == expected
