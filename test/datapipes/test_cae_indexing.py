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

"""Tests for legacy CAE readers."""

import numpy as np
import pytest
import torch

from physicsnemo.datapipes.cae.cae_dataset import CAEDataset, NpzFileReader


def test_volume_subsampling_wraps_within_requested_range(monkeypatch):
    reader = NpzFileReader([], {})
    monkeypatch.setattr(np.random, "randint", lambda _: 8)

    indices = reader.select_random_sections_from_slice(5, 15, 4)

    np.testing.assert_array_equal(indices, np.array([13, 14, 5, 6]))


def test_cae_dataset_reads_stl_directories(tmp_path):
    pv = pytest.importorskip("pyvista")
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    pv.Box().triangulate().save(run_dir / "box.stl")

    dataset = CAEDataset(
        data_dir=tmp_path,
        keys_to_read=["stl_coordinates", "stl_faces"],
        keys_to_read_if_available={},
        output_device=torch.device("cpu"),
    )
    try:
        sample = dataset[0]
    finally:
        dataset.close()

    assert sample["stl_coordinates"].shape == (8, 3)
    assert sample["stl_faces"].shape == (12 * 3,)
