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

"""Continuity losses of the HydroGraphNet example, on a small basin with outflow."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from physicsnemo.testing.pytest_plugin import requires_module

DELTA_T = 1200.0
SKIP = 72  # rows that HydroGraphDataset skips at the start of each series
RAIN_UNIT = 2.7778e-7  # mm/h to m/s, as in HydroGraphDataset


@pytest.fixture(scope="module")
def example_utils():
    """The ``utils.py`` of the HydroGraphNet example."""
    path = (
        Path(__file__).parents[2]
        / "examples/weather/flood_modeling/hydrographnet/utils.py"
    )
    spec = importlib.util.spec_from_file_location("hydrographnet_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_basin(data_dir: Path, hydrograph_ids=("001", "002"), n_steps=16):
    """Write a dataset whose volumes follow from inflow, rain and outflow, so that the
    water balance closes over every step with the mean of the flows at its two ends."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    xx, yy = np.meshgrid(np.arange(3.0), np.arange(3.0))
    xy = np.c_[xx.ravel() * 50.0, yy.ravel() * 50.0]
    n_nodes = xy.shape[0]
    area = rng.uniform(2000.0, 3000.0, n_nodes)
    impervious = rng.uniform(10.0, 60.0, n_nodes)  # percent
    np.savetxt(data_dir / "M80_XY.txt", xy, delimiter="\t")
    np.savetxt(data_dir / "M80_CA.txt", area)
    np.savetxt(data_dir / "M80_IP.txt", impervious)
    for key in ["CE", "CS", "A", "CU", "N", "FA"]:
        np.savetxt(data_dir / f"M80_{key}.txt", rng.uniform(1.0, 2.0, n_nodes))

    t = np.arange(SKIP + n_steps, dtype=float)
    for k, hid in enumerate(hydrograph_ids):
        inflow = 20.0 + 4.0 * k + 0.5 * t  # still rising at the end: no step is cut off
        outflow = 15.0 + 0.4 * t
        rain = 5.0 + 2.0 * np.sin(t + k)  # mm/h
        net = inflow + rain * RAIN_UNIT * np.sum(impervious * area) / 100.0 - outflow
        total = 2.0e5 + np.r_[0.0, np.cumsum(DELTA_T * (net[1:] + net[:-1]) / 2.0)]
        volume = total[:, None] * area / area.sum()
        for key, value in {
            "WD": volume / area,
            "V": volume,
            "US_InF": np.c_[t, inflow],
            "DS_OuF": np.c_[t, outflow],
            "Pr": rain,
        }.items():
            np.savetxt(data_dir / f"M80_{key}_{hid}.txt", value, delimiter="\t")


def _load_batch(data_dir: Path, **kwargs):
    """All training samples of the basin as one batch, with their physics data."""
    from torch_geometric.loader import DataLoader

    from physicsnemo.datapipes.gnn.hydrographnet_dataset import HydroGraphDataset

    dataset = HydroGraphDataset(
        data_dir=data_dir,
        split="train",
        n_time_steps=2,
        k=2,
        return_physics=True,
        **{"return_outflow": True, **kwargs},
    )
    return next(iter(DataLoader(dataset, batch_size=len(dataset))))


def _loss_and_grad(utils, graph, physics, error, loss_type):
    """Loss and gradient if the model misses the true volume increments by ``error`` (m3 per node)."""
    pred = graph.y.clone()
    pred[:, 1] += error / physics["volume_std"][0]
    pred.requires_grad_()
    loss = utils.compute_physics_loss(
        pred, physics, graph, delta_t=DELTA_T, loss_type=loss_type
    )
    loss.backward()
    return loss.item(), pred.grad


@requires_module(["torch_geometric", "scipy", "tqdm"])
@pytest.mark.parametrize("with_outflow", [True, False])
def test_two_sided_loss_sees_errors_that_the_bounds_miss(
    example_utils, tmp_path, with_outflow
):
    """With outflow, a volume error smaller than one step of outflow lies inside both
    one-sided bounds. The two-sided loss measures it, for either sign of the error."""
    _write_basin(tmp_path)
    if not with_outflow:
        for path in tmp_path.glob("M80_DS_OuF_*.txt"):
            path.unlink()
    graph, physics = _load_batch(tmp_path)
    assert ("avg_outflow" in physics) == with_outflow

    # The true volumes satisfy the balance.
    loss, _ = _loss_and_grad(example_utils, graph, physics, 0.0, "two_sided")
    assert loss < 1e-10

    n_nodes = physics["num_nodes"][0].item()
    for error in (-1000.0, 1000.0):
        assert abs(error) * n_nodes < DELTA_T * 15.0  # one step of outflow

        loss, grad = _loss_and_grad(example_utils, graph, physics, error, "one_sided")
        assert loss == 0.0
        assert torch.all(grad == 0.0)

        loss, grad = _loss_and_grad(example_utils, graph, physics, error, "two_sided")
        depth_error = n_nodes * error / physics["area_sum"][0].item()
        assert loss == pytest.approx(depth_error**2, rel=1e-3)
        assert torch.all(torch.sign(grad[:, 1]) == np.sign(error))
        assert torch.all(grad[:, 0] == 0.0)


@requires_module(["torch_geometric", "scipy", "tqdm"])
def test_physics_loss_type_is_opt_in(example_utils, tmp_path):
    """The default stays the one-sided loss, and other names are refused."""
    _write_basin(tmp_path)
    graph, physics = _load_batch(tmp_path)
    pred = graph.y + 5.0  # large enough to cross the upper bound
    default = example_utils.compute_physics_loss(pred, physics, graph, delta_t=DELTA_T)
    one_sided = example_utils.compute_physics_loss(
        pred, physics, graph, delta_t=DELTA_T, loss_type="one_sided"
    )
    assert default > 0.0
    assert default == one_sided
    with pytest.raises(ValueError, match="loss_type"):
        example_utils.compute_physics_loss(pred, physics, graph, loss_type="both")


@requires_module(["torch_geometric", "scipy", "tqdm"])
@pytest.mark.parametrize("noise_type", ["none", "pushforward"])
def test_physics_data_with_outflow(tmp_path, noise_type):
    """``target_volume`` and ``avg_outflow`` refer to the step that the target covers."""
    _write_basin(tmp_path)
    graph, physics = _load_batch(tmp_path, noise_type=noise_type)
    increments = torch.zeros_like(physics["past_volume"]).index_add_(
        0, graph.batch, graph.y[:, 1]
    )
    torch.testing.assert_close(
        physics["target_volume"] - physics["past_volume"],
        increments,
        rtol=1e-4,
        atol=1e-4,
    )
    stored = physics["volume_std"] * increments
    rain = physics["avg_precipitation"] * physics["infiltration_area_sum"]
    outflow = physics["avg_inflow"] + rain - stored / DELTA_T
    torch.testing.assert_close(physics["avg_outflow"], outflow, rtol=1e-3, atol=0.0)


@requires_module(["torch_geometric", "scipy", "tqdm"])
def test_outflow_files_for_all_hydrographs_or_none(tmp_path):
    """Outflow files for only some hydrographs, or files that are too short, are errors."""
    _write_basin(tmp_path)
    path = tmp_path / "M80_DS_OuF_002.txt"
    np.savetxt(path, np.loadtxt(path, delimiter="\t")[:-1], delimiter="\t")
    with pytest.raises(ValueError, match="time steps"):
        _load_batch(tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="outflow"):
        _load_batch(tmp_path)


@requires_module(["torch_geometric", "scipy", "tqdm"])
def test_outflow_files_are_not_read_by_default(tmp_path):
    """A dataset with an incomplete set of outflow files still trains with the one-sided loss."""
    _write_basin(tmp_path)
    path = tmp_path / "M80_DS_OuF_001.txt"
    np.savetxt(path, np.loadtxt(path, delimiter="\t")[:-1], delimiter="\t")
    (tmp_path / "M80_DS_OuF_002.txt").unlink()
    _, physics = _load_batch(tmp_path, return_outflow=False)
    assert "avg_outflow" not in physics
