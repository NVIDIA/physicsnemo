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

"""Tests for the union-find in ``vectorized_connected_components``.

Callers rely on each label being the smallest index in its component.
"""

import warnings

import pytest
import torch

from physicsnemo.mesh.utilities import _duplicate_detection
from physicsnemo.mesh.utilities._duplicate_detection import (
    vectorized_connected_components,
)

# Fail, rather than warn, if the torch fallback does not converge.
pytestmark = [
    pytest.mark.filterwarnings("error:Union-find did not converge"),
    pytest.mark.filterwarnings("ignore:vectorized_connected_components falls back"),
]


@pytest.fixture(autouse=True, params=["warp", "torch"])
def implementation(request, monkeypatch) -> str:
    """Runs each test on the Warp union-find and on the torch fallback that takes its
    place where Warp is missing."""
    if request.param == "torch":
        monkeypatch.setattr(_duplicate_detection, "_warp_available", lambda: False)
    return request.param


def _labels(pairs: list[list[int]], n_elements: int, device: str) -> list[int]:
    pairs = torch.tensor(pairs, dtype=torch.long, device=device).reshape(-1, 2)
    return vectorized_connected_components(pairs, n_elements).tolist()


def _sequential_labels(pairs: list[list[int]], n_elements: int) -> list[int]:
    """Smallest index in the component of each element, by a sequential union-find."""
    parent = list(range(n_elements))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        root_a, root_b = find(a), find(b)
        parent[max(root_a, root_b)] = min(root_a, root_b)
    return [find(i) for i in range(n_elements)]


def test_no_pairs_leave_each_element_alone(device) -> None:
    assert _labels([], 4, device) == [0, 1, 2, 3]


def test_disconnected_groups_take_their_smallest_index(device) -> None:
    # Groups {1, 6}, {3, 7, 9} and {5, 8}. Elements 0, 2 and 4 are alone.
    labels = _labels([[7, 3], [8, 5], [3, 9], [6, 1]], 10, device)
    assert labels == [0, 1, 2, 3, 4, 5, 1, 3, 5, 3]


def test_repeated_and_self_pairs_change_nothing(device) -> None:
    pairs = [[4, 2], [6, 4]]
    noisy = [[4, 2], [2, 4], [5, 5], [6, 4], [4, 2], [0, 0], [6, 4]]
    assert _labels(pairs, 7, device) == [0, 1, 2, 3, 2, 5, 2]
    assert _labels(noisy, 7, device) == [0, 1, 2, 3, 2, 5, 2]


def test_only_the_fallback_warns(implementation) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _labels([[0, 1]], 2, "cpu") == [0, 0]
    messages = [str(w.message) for w in caught]
    if implementation == "warp":
        assert messages == []
    else:
        assert len(messages) == 1
        assert messages[0].startswith("vectorized_connected_components falls back")


def test_the_fallback_warning_names_one_reason_and_no_sizes(implementation) -> None:
    """The message names the reason that applied, without the input's sizes, so
    Python shows it once per call site rather than once per input size."""
    if implementation == "warp":
        pytest.skip("only the fallback warns")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for n in (2, 3, 5, 8):
            _labels([[0, 1]], n, "cpu")
    messages = {str(w.message) for w in caught}
    assert len(messages) == 1
    (message,) = messages
    assert message.endswith("since Warp is not installed")


def test_inputs_too_large_for_warp_fall_back(implementation, monkeypatch) -> None:
    """Warp refuses arrays of 2**31 elements or more. A limit of 4 stands in for it."""
    if implementation == "torch":
        pytest.skip("the torch fallback has no size limit")
    monkeypatch.setattr(_duplicate_detection, "_WARP_MAX_ELEMENTS", 4)
    for pairs, n_elements in (([[0, 1]], 4), ([[0, 1]] * 4, 2)):
        with pytest.warns(UserWarning, match="falls back"):
            labels = _labels(pairs, n_elements, "cpu")
        assert labels == [0, 0] + list(range(2, n_elements))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _labels([[0, 1]] * 3, 3, "cpu") == [0, 0, 2]


def test_pairs_out_of_range_raise(implementation) -> None:
    """By Warp on CPU; on CUDA the check is a device-side assert."""
    if implementation == "torch":
        pytest.skip("the torch fallback indexes with the pairs as given")
    for pairs in ([[0, 3]], [[0, -1]]):
        with pytest.raises(RuntimeError, match="pairs out of range"):
            _labels(pairs, 3, "cpu")


def test_shuffled_chain_takes_its_smallest_index(device) -> None:
    # A chain through elements 5 to 999 in random order. Elements 0 to 4 are alone.
    chain = 5 + torch.randperm(995, generator=torch.Generator().manual_seed(0))
    pairs = torch.stack([chain[:-1], chain[1:]], dim=1)

    labels = vectorized_connected_components(pairs.to(device), 1000)

    assert labels.tolist() == [0, 1, 2, 3, 4] + [5] * 995


@pytest.mark.parametrize("n_pairs", [10, 100, 1000])
def test_random_graphs_match_sequential_union_find(n_pairs, device) -> None:
    """From mostly isolated elements to one large component, on 200 elements."""
    generator = torch.Generator().manual_seed(n_pairs)
    pairs = torch.randint(0, 200, (n_pairs, 2), generator=generator)

    labels = vectorized_connected_components(pairs.to(device), 200)

    assert labels.tolist() == _sequential_labels(pairs.tolist(), 200)


@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_chain_and_its_far_end_take_the_smallest_index(order, device) -> None:
    """A chain of 1000 elements, its pairs in either order, then pairs that join its far
    end to all of it: deep trees that many threads walk at once, were the larger root
    always hooked under the smaller. Element 1000 is alone."""
    i = torch.arange(999)
    chain = torch.stack([i, i + 1], dim=1)
    if order == "descending":
        chain = chain.flip(0)
    far = torch.stack([torch.full((1000,), 999), torch.arange(1000)], dim=1)

    labels = vectorized_connected_components(torch.cat([chain, far]).to(device), 1001)

    assert labels.tolist() == [0] * 1000 + [1000]


def _cycle_or_stars(kind: str, n: int, generator: torch.Generator) -> torch.Tensor:
    """A cycle, a star, or stars whose centres form a chain, on n elements in random order."""
    perm = torch.randperm(n, generator=generator)
    if kind == "cycle":
        return torch.stack([perm, perm.roll(1)], dim=1)
    if kind == "star":
        return torch.stack([perm[:1].expand(n - 1), perm[1:]], dim=1)
    assert kind == "chained_stars", kind
    centres = perm[: max(n // 8, 1)]
    owner = centres[torch.randint(0, len(centres), (n,), generator=generator)]
    return torch.cat(
        [
            torch.stack([centres[:-1], centres[1:]], dim=1),
            torch.stack([owner, torch.arange(n)], dim=1),
        ]
    )


@pytest.mark.parametrize("kind", ["cycle", "star", "chained_stars"])
def test_cycles_and_stars_match_sequential_union_find(kind, device) -> None:
    """From 2 to 300 elements."""
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        n = int(torch.randint(2, 301, (1,), generator=generator))
        pairs = _cycle_or_stars(kind, n, generator)

        labels = vectorized_connected_components(pairs.to(device), n)

        assert labels.tolist() == _sequential_labels(pairs.tolist(), n)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_contended_pairs_on_cuda_match_the_torch_loop(
    implementation, monkeypatch
) -> None:
    """About a million random pairs on 2**18 elements, which form one large component
    whose root many threads hook into at once."""
    if implementation == "torch":
        pytest.skip("compares the Warp union-find with the torch loop")
    generator = torch.Generator().manual_seed(0)
    pairs = torch.randint(0, 2**18, (2**20, 2), generator=generator).cuda()

    labels = vectorized_connected_components(pairs, 2**18)
    monkeypatch.setattr(_duplicate_detection, "_warp_available", lambda: False)
    expected = vectorized_connected_components(pairs, 2**18)

    assert torch.equal(labels, expected)
