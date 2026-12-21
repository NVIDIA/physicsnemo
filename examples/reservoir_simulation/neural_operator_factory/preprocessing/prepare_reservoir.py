#!/usr/bin/env python3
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

"""Hydra entry point for OPM/ECLIPSE or declared array sources."""

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

recipe_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(recipe_root), str(recipe_root.parent)]


@hydra.main(version_base="1.3", config_path="../config", config_name="prepare")
def main(cfg: DictConfig) -> None:
    """Prepare the configured corpus and print its manifest fingerprint."""
    from nof.data.prepare import prepare_reservoir_corpus

    config = OmegaConf.to_container(cfg, resolve=True)
    result = prepare_reservoir_corpus(config)
    print(f"Prepared {result.manifest.dataset_id} at {result.root}")
    print(f"Manifest fingerprint: {result.manifest.fingerprint}")


if __name__ == "__main__":
    main()
