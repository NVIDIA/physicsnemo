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

"""Backend-neutral case split utilities for the NOF recipe.

Resolve dataset-specific aliases before partitioning realization IDs.
The version-1 manifest specifies the training, validation and test cases.
"""

import random
from numbers import Integral
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

SPLIT_NAMES: Tuple[str, str, str] = ("train", "val", "test")


def partition_cases(
    cases: Sequence[str],
    *,
    sizes: Sequence[int],
    seed: int = 42,
    held_out_cases: Optional[Sequence[str]] = None,
) -> Dict[str, List[str]]:
    """Deterministically partition full case identities.

    ``held_out_cases`` accepts only exact, already-resolved case identities.
    Corpus aliases and abbreviated identifiers intentionally stay outside this
    function so the generic split policy does not acquire dataset knowledge.
    """
    if len(sizes) != 3:
        raise ValueError(f"sizes must be (train, val, test), got {tuple(sizes)}.")
    if any(isinstance(size, bool) or not isinstance(size, Integral) for size in sizes):
        raise ValueError(
            f"split sizes must be non-negative integers, got {tuple(sizes)}."
        )
    normalized_sizes = tuple(int(size) for size in sizes)
    if any(size < 0 for size in normalized_sizes):
        raise ValueError(
            f"split sizes must be non-negative integers, got {tuple(sizes)}."
        )

    case_names = [str(case) for case in cases]
    if len(set(case_names)) != len(case_names):
        raise ValueError("cases contains duplicate case identities.")
    if sum(normalized_sizes) > len(case_names):
        raise ValueError(
            f"split sizes sum to {sum(normalized_sizes)} but only "
            f"{len(case_names)} cases exist."
        )
    n_train, n_val, n_test = normalized_sizes

    if held_out_cases is None:
        shuffled = sorted(case_names)
        random.Random(seed).shuffle(shuffled)
        return {
            "train": sorted(shuffled[:n_train]),
            "val": sorted(shuffled[n_train : n_train + n_val]),
            "test": sorted(shuffled[n_train + n_val : n_train + n_val + n_test]),
        }

    if isinstance(held_out_cases, str):
        raise ValueError("held_out_cases must be a sequence, not a bare string.")
    held_out = [str(case) for case in held_out_cases]
    if not held_out:
        raise ValueError("held_out_cases is empty; pass None for the shuffled split.")
    if len(set(held_out)) != len(held_out):
        raise ValueError("held_out_cases contains duplicate case identities.")
    unknown = sorted(set(held_out) - set(case_names))
    if unknown:
        raise ValueError(f"held_out_cases contains unknown case identities: {unknown}.")
    if len(held_out) != n_test:
        raise ValueError(
            f"held_out_cases names {len(held_out)} case(s) but sizes asks for "
            f"{n_test} test case(s)."
        )

    held_out_set = set(held_out)
    remaining = sorted(case for case in case_names if case not in held_out_set)
    random.Random(seed).shuffle(remaining)
    return {
        "train": sorted(remaining[:n_train]),
        "val": sorted(remaining[n_train : n_train + n_val]),
        "test": sorted(held_out),
    }


def manifest_case_splits(
    manifest: Mapping[str, object],
) -> Dict[str, Tuple[str, ...]]:
    """Expand and validate train/validation/test identities in a v1 manifest."""
    if manifest.get("version") != 1:
        raise ValueError(
            f"Unsupported case manifest version: {manifest.get('version')}"
        )

    if "dense_order" in manifest:
        if not manifest.get("case_name_template"):
            raise ValueError("Compact case manifest requires case_name_template")
        sizes = manifest.get("split_sizes")
        if not isinstance(sizes, Mapping) or set(sizes) != set(SPLIT_NAMES):
            raise ValueError(
                "Compact case manifest requires train/val/test split_sizes"
            )
        order = manifest["dense_order"]
        if not isinstance(order, Sequence) or isinstance(order, (str, bytes)):
            raise ValueError("Compact case manifest dense_order must be a sequence")
        if sum(int(sizes[split]) for split in SPLIT_NAMES) != len(order):
            raise ValueError("Dense order length does not equal its split sizes")
        splits = {}
        start = 0
        for split in SPLIT_NAMES:
            stop = start + int(sizes[split])
            splits[split] = order[start:stop]
            start = stop
    else:
        splits = manifest.get("splits")
        if not isinstance(splits, Mapping) or set(splits) != set(SPLIT_NAMES):
            raise ValueError("Case manifest must contain train, val, and test splits")

    for split in SPLIT_NAMES:
        values = splits[split]
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError(f"Case manifest {split} split must be a sequence")

    name_template = manifest.get("case_name_template")

    def expand_name(value: object) -> str:
        if name_template is None:
            return str(value)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("A compact case manifest must contain integer indices")
        return str(name_template).format(index=value)

    expanded = {
        split: tuple(expand_name(value) for value in splits[split])
        for split in SPLIT_NAMES
    }
    all_names = [name for split in SPLIT_NAMES for name in expanded[split]]
    if len(set(all_names)) != len(all_names):
        raise ValueError("Case manifest mapping is not one-to-one")
    return expanded
