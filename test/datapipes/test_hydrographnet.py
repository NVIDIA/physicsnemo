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

"""
Unit tests for the HydroGraphDataset datapipe.
"""

import shutil
from pathlib import Path

import pytest
import torch

from physicsnemo.testing.pytest_plugin import requires_module

from . import common

Tensor = torch.Tensor


@pytest.fixture(scope="session")
def hydrograph_data_dir(nfs_data_dir, tmp_path_factory):
    """
    Make a **writable copy** of the tiny HydroGraph dataset so tests can
    freely create cache files without touching the pristine NFS copy.
    """
    src = nfs_data_dir.joinpath("datasets/hydrographnet_tiny")
    dst = tmp_path_factory.mktemp("hydrograph_unit_test")
    shutil.copytree(src, dst, dirs_exist_ok=True)
    return Path(dst)


@requires_module(["torch_geometric", "torch_scatter", "scipy", "tqdm"])
@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_hydrograph_constructor(hydrograph_data_dir, device, pytestconfig):
    """Constructor & basic iteration checks."""

    from physicsnemo.datapipes.gnn.hydrographnet_dataset import HydroGraphDataset

    # -- build a tiny train‑split dataset ------------------------------------
    dataset = HydroGraphDataset(
        data_dir=hydrograph_data_dir,
        split="train",
        num_samples=2,
        n_time_steps=2,
        k=2,
        noise_type="none",
    )

    common.check_datapipe_iterable(dataset)
    assert len(dataset) > 0

    sample = dataset[0]
    if isinstance(sample, tuple):  # physics / push‑forward mode
        g, physics = sample
        assert isinstance(physics, dict)
    else:
        g = sample
    assert g.x.shape[0] == g.num_nodes
    assert g.edge_attr.shape[0] == g.num_edges

    # -- invalid split --------------------------------------------------------
    with pytest.raises(ValueError):
        _ = HydroGraphDataset(
            data_dir=hydrograph_data_dir,
            split="validation",
            num_samples=1,
        )

    # -- test‑split rollout length -------------------------------------------
    rollout_len = 5
    test_ds = HydroGraphDataset(
        data_dir=hydrograph_data_dir,
        split="test",
        num_samples=1,
        n_time_steps=2,
        rollout_length=rollout_len,
    )
    g_test, rollout = test_ds[0]
    for key in ["inflow", "precipitation", "water_depth_gt", "volume_gt"]:
        assert rollout[key].shape[0] == rollout_len
    assert g_test.num_nodes > 0


def _write_synthetic_hydrograph(data_dir: Path, n_nodes: int = 9, n_steps: int = 16):
    """Write a tiny HydroGraph dataset whose hydrograph curves, so that
    consecutive increments differ. ``load_dynamic_data`` skips 72 rows."""
    import numpy as np

    skip = 72
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    xx, yy = np.meshgrid(np.arange(3.0), np.arange(3.0))
    xy = np.c_[xx.ravel() * 50.0, yy.ravel() * 50.0][:n_nodes]
    np.savetxt(data_dir / "M80_XY.txt", xy, delimiter="\t")
    for key in ["CA", "CE", "CS", "A", "CU", "N", "FA", "IP"]:
        np.savetxt(data_dir / f"M80_{key}.txt", rng.uniform(1.0, 2.0, n_nodes))
    t = np.arange(skip + n_steps, dtype=float)
    depth = (
        0.2 + 0.05 * t[:, None] + 0.004 * t[:, None] ** 2 + 0.01 * np.arange(n_nodes)
    )
    np.savetxt(data_dir / "M80_WD_001.txt", depth, delimiter="\t")
    np.savetxt(data_dir / "M80_V_001.txt", 2500.0 * depth, delimiter="\t")
    inflow = np.c_[t, 100.0 + 3.0 * t + 0.5 * t**2]
    np.savetxt(data_dir / "M80_US_InF_001.txt", inflow, delimiter="\t")
    np.savetxt(data_dir / "M80_Pr_001.txt", 1e-4 * (1.0 + np.sin(t)))


@requires_module(["torch_geometric", "scipy", "tqdm"])
def test_hydrograph_pushforward_target_after_window(tmp_path):
    """With pushforward noise, the target must be the step after the input
    window, not a step the one-step pass already receives as input."""

    from physicsnemo.datapipes.gnn.hydrographnet_dataset import HydroGraphDataset

    _write_synthetic_hydrograph(tmp_path)
    n = 2
    n_static = 12
    dataset = HydroGraphDataset(
        data_dir=tmp_path,
        split="train",
        num_samples=1,
        n_time_steps=n,
        k=2,
        noise_type="pushforward",
        return_physics=True,
    )
    assert len(dataset) > 0
    for idx in range(len(dataset)):
        g, physics = dataset[idx]
        h, t = dataset.sample_index[idx]
        dyn = dataset.dynamic_data[h]
        depth = torch.tensor(dyn["water_depth"], dtype=torch.float)
        volume = torch.tensor(dyn["volume"], dtype=torch.float)

        # Input window: steps t .. t + n; the one-step pass reads t + 1 .. t + n.
        assert g.x.shape[1] == n_static + 2 * (n + 1)
        torch.testing.assert_close(g.y[:, 0], depth[t + n + 1] - depth[t + n])
        torch.testing.assert_close(g.y[:, 1], volume[t + n + 1] - volume[t + n])

        one_step_depth = g.x[:, n_static + 1 : n_static + n + 1]
        last_increment = one_step_depth[:, -1] - one_step_depth[:, -2]
        assert not torch.allclose(g.y[:, 0], last_increment)

        # The physics data refer to the same step as the target.
        assert physics["past_volume"] == pytest.approx(
            float(dyn["volume"][t + n].sum()), rel=1e-6
        )


@requires_module(["torch_geometric", "scipy", "tqdm"])
def test_hydrograph_rollout_forcing_matches_training(tmp_path):
    """The forcing returned for rollout step r feeds the window that starts at
    step r + 1, which in training receives the forcing of step r + 1."""

    from physicsnemo.datapipes.gnn.hydrographnet_dataset import HydroGraphDataset

    _write_synthetic_hydrograph(tmp_path)
    n = 2
    rollout_len = 5
    train_ds = HydroGraphDataset(
        data_dir=tmp_path,
        split="train",
        num_samples=1,
        n_time_steps=n,
        k=2,
        noise_type="none",
    )
    test_ds = HydroGraphDataset(
        data_dir=tmp_path,
        split="test",
        num_samples=1,
        n_time_steps=n,
        k=2,
        rollout_length=rollout_len,
    )
    _, rollout = test_ds[0]
    for r in range(rollout_len):
        start = r + 1
        idx = train_ds.sample_index.index((0, start))
        g_train = train_ds[idx]
        # Columns 10 and 11 hold the inflow and precipitation forcing.
        torch.testing.assert_close(rollout["inflow"][r], g_train.x[0, 10])
        torch.testing.assert_close(rollout["precipitation"][r], g_train.x[0, 11])
