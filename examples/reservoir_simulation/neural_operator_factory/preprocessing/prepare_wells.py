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

"""Prepare well inputs and train-only scalers for a prepared field corpus."""

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

recipe_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(recipe_root), str(recipe_root.parent)]


@hydra.main(version_base="1.3", config_path="../config", config_name="prepare_wells")
def main(cfg: DictConfig) -> None:
    """Read case-local well data and print the verified output directory."""
    from nof.data.prepare_wells import prepare_well_corpus

    output = prepare_well_corpus(
        cfg.source_root,
        cfg.field_root,
        cfg.output_root,
        response_source=cfg.response_source,
        feedback_fluid=cfg.case.feedback_fluid,
        feedback_source=cfg.case.get("well_feedback"),
        feedback_scaling=cfg.case.get("feedback_scaling", "observed_role"),
    )
    print(f"Prepared wells at {output}")


if __name__ == "__main__":
    main()
