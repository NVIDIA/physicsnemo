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

"""``AreaPoissonSubsampleMesh``, a draw of a surface's cells in proportion to
their area, and ``drivaer_ml_surface_by_area.yaml``, which scores a model on it."""

import re
import shlex
from math import nan
from pathlib import Path

import hydra
import pytest
import torch
from collate import build_collate_fn
from datasets import apply_model_config, build_dataset, load_dataset_config
from domain_transforms import AreaPoissonSubsampleMesh
from hydra import compose, initialize_config_dir
from infer import resolve_checkpoint_path
from omegaconf import DictConfig, OmegaConf
from output_normalize import normalize_output_to_tensordict, resolve_output_layout

from physicsnemo.datapipes.protocols import DatasetBase
from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.calculus.measure import cell_measures, scale_measures
from physicsnemo.mesh.sampling.systematic_sampling import _pps_inclusion_probabilities

_RECIPE_ROOT = Path(__file__).resolve().parents[1]


def _graded_plate(n: int = 50, ratio: float = 10.0) -> Mesh:
    """A unit plate of ``2 n^2`` triangles whose x-spacing grows ``ratio``-fold
    across it, so a cell's area and its share of the cells differ."""
    t = torch.linspace(0.0, 1.0, n + 1)
    gx, gy = torch.meshgrid((ratio**t - 1.0) / (ratio - 1.0), t, indexing="ij")
    points = torch.stack((gx.flatten(), gy.flatten(), torch.zeros(gx.numel())), -1)
    idx = torch.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    v00, v10 = idx[:-1, :-1].flatten(), idx[1:, :-1].flatten()
    v01, v11 = idx[:-1, 1:].flatten(), idx[1:, 1:].flatten()
    cells = torch.cat(
        (torch.stack((v00, v10, v11), -1), torch.stack((v00, v11, v01), -1))
    )
    return Mesh(points=points, cells=cells)


def _draw(mesh: Mesh, n_expected: int, seed: int, device="cpu") -> Mesh:
    t = AreaPoissonSubsampleMesh(n_cells_expected=n_expected)
    t.set_generator(torch.Generator(device=device).manual_seed(seed))
    return t(mesh)


def test_inclusion_probabilities_and_weights_are_exact():
    """Below the cap pi_i = n * a_i / A, so every kept cell's measure is
    a_i / pi_i = A / n, and a measure the mesh carries already (here 2x, as
    an earlier subsample records) is multiplied, not replaced. The points no
    kept cell uses are gone."""
    mesh = _graded_plate()
    areas, n_expected = mesh.cell_areas, 500
    assert n_expected * areas.max() / areas.sum() < 1.0  # no cell is capped
    scale_measures(mesh, 2.0)
    sub = _draw(mesh, n_expected, seed=0)
    assert 0 < sub.n_cells < mesh.n_cells
    expected = 2.0 * areas.sum() / n_expected
    torch.testing.assert_close(
        cell_measures(sub), expected.expand(sub.n_cells), rtol=1e-5, atol=0.0
    )
    assert torch.equal(torch.unique(sub.cells), torch.arange(sub.n_points))
    ### Large cells are kept more often than small ones.
    kept_small = (sub.cell_areas < areas.median()).float().mean()
    assert kept_small < 0.4


def test_the_measure_sum_is_the_total_area_in_expectation():
    """Over many draws the mean measure sum is the surface's area and the mean
    kept count is ``n_cells_expected`` (each draw's relative spread is about
    1 / sqrt(1000), so 200 draws put the means within 1%)."""
    mesh = _graded_plate()
    totals, counts = [], []
    for seed in range(200):
        sub = _draw(mesh, 1000, seed)
        totals.append(float(cell_measures(sub).sum()))
        counts.append(sub.n_cells)
    assert len(set(counts)) > 1  # the kept count varies
    assert sum(totals) / len(totals) == pytest.approx(
        float(mesh.cell_areas.sum()), rel=0.01
    )
    assert sum(counts) / len(counts) == pytest.approx(1000, rel=0.01)


def test_the_probability_is_capped_at_one():
    """With a large expected count the largest cells reach probability one:
    they are kept in every draw with their own area as measure. The deficit
    goes to the others, which share one probability per unit area, so their
    measures are equal, and the expected count stays ``n_cells_expected``."""
    mesh = _graded_plate()
    areas, n_expected = mesh.cell_areas, 2000
    capped = n_expected * areas / areas.sum() >= 1.0
    assert int(capped.sum()) == 100  # the largest column of cells
    big = areas[capped].min()
    counts = []
    for seed in range(20):
        sub = _draw(mesh, n_expected, seed)
        counts.append(sub.n_cells)
        kept, measure = sub.cell_areas, cell_measures(sub)
        at_one = torch.isclose(measure, kept, rtol=1e-5)
        assert int((kept >= big).sum()) == int(capped.sum())
        assert bool(at_one[kept >= big].all())
        rest = measure[~at_one]
        assert rest.numel() > 0 and bool((rest > kept[~at_one]).all())
        torch.testing.assert_close(rest, rest[0].expand_as(rest), rtol=1e-5, atol=0.0)
    assert sum(counts) / len(counts) == pytest.approx(n_expected, rel=0.01)


def _three_size_plate(dtype=torch.float32) -> Mesh:
    """A strip of 5,000 triangles of areas 10000, 100 and 1, 100, 100 and 4800
    of each. A budget of 1,000 caps the first two sizes only after rescaling."""
    widths = torch.tensor([10000.0] * 50 + [100.0] * 50 + [1.0] * 2400)
    x = torch.cat([torch.zeros(1), widths.cumsum(0)]).repeat_interleave(2)
    y = torch.tensor([0.0, 2.0]).repeat(2501)
    points = torch.stack([x, y, torch.zeros_like(x)], 1).to(dtype)
    a = torch.arange(0, 5000, 2)
    cells = torch.cat(
        [torch.stack([a, a + 2, a + 3], 1), torch.stack([a, a + 3, a + 1], 1)]
    )
    return Mesh(points=points, cells=cells)


def test_the_probabilities_sum_to_the_budget_when_rescaling_caps_more_cells():
    """On the plate with three cell sizes, capping the largest leaves a budget
    that caps the middle size too. Each kept cell's measure is its area over
    its probability, so the probabilities read back from a float64 draw sum to
    the budget within float64 rounding, with both larger sizes at exactly 1."""
    mesh = _three_size_plate(torch.float64)
    sub = _draw(mesh, 1000, seed=0)
    pi = sub.cell_areas / cell_measures(sub)
    total = 0.0
    for area, count in ((10000.0, 100), (100.0, 100), (1.0, 4800)):
        of_size = pi[torch.isclose(sub.cell_areas, torch.tensor(area, dtype=pi.dtype))]
        assert of_size.numel() > 0
        torch.testing.assert_close(of_size, of_size[0].expand_as(of_size))
        if area > 1.0:
            assert sub.cell_areas.eq(area).sum() == count and bool(of_size.eq(1).all())
        total += count * float(of_size[0])
    assert total == pytest.approx(1000.0, rel=1e-12)


def test_the_mean_kept_count_is_the_budget_when_rescaling_caps_more_cells():
    """Over 100 seeds the mean kept count on the plate with three cell sizes
    is the budget, within four standard errors of the binomial spread."""
    mesh = _three_size_plate()
    counts = [_draw(mesh, 1000, seed).n_cells for seed in range(100)]
    pi = _pps_inclusion_probabilities(mesh.cell_areas.double(), 1000.0)
    std_error = float((pi * (1 - pi)).sum() / len(counts)) ** 0.5
    assert abs(sum(counts) / len(counts) - 1000) < 4 * std_error


def test_a_half_precision_mesh_is_drawn_in_float32():
    """On a 257 x 257 grid of 131,072 triangles of area 0.5, the float16 area
    sum overflows. The draw reads the areas in float32 instead, so it keeps
    the same cells as from the float32 copy on the same seed, returns float32,
    and its measures sum to the area within four standard deviations of the
    Horvitz-Thompson estimate."""
    x, y = torch.meshgrid(torch.arange(257), torch.arange(257), indexing="ij")
    points = torch.stack((x, y, torch.zeros_like(x)), -1).reshape(-1, 3)
    i = torch.arange(len(points)).reshape(257, 257)[:-1, :-1].flatten()
    cells = torch.cat(
        [torch.stack((i, i + 257, i + 258), 1), torch.stack((i, i + 258, i + 1), 1)]
    )
    half = Mesh(points=points.half(), cells=cells)
    assert torch.isinf(half.cell_areas.sum())
    single = Mesh(points=points.float(), cells=cells)
    a, b = _draw(half, 1024, seed=0), _draw(single, 1024, seed=0)
    assert a.points.dtype == torch.float32 and cell_measures(a).dtype == torch.float32
    assert torch.equal(a.points, b.points) and torch.equal(a.cells, b.cells)
    torch.testing.assert_close(cell_measures(a), cell_measures(b))
    areas = single.cell_areas.double()
    pi = _pps_inclusion_probabilities(areas, 1024.0)
    std = float((areas**2 * (1 - pi) / pi).sum()) ** 0.5
    assert abs(float(cell_measures(a).sum()) - float(areas.sum())) < 4 * std


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs CUDA"
            ),
        ),
    ],
)
def test_a_seeded_generator_on_the_samples_device_reproduces_the_draw(device):
    """The same seed gives the same cells, another seed other cells, and
    ``set_epoch`` reseeds as the library's transforms do. On CUDA the
    generator is ``torch.Generator(device="cuda")``, without an index, as
    ``MeshDataset.set_generator`` makes it, and the sample is on ``cuda:N``."""
    if device == "cuda":
        device = f"cuda:{torch.cuda.current_device()}"
    mesh = _graded_plate().to(device)
    gen_device = torch.device(device).type
    a, b = _draw(mesh, 500, 3, gen_device), _draw(mesh, 500, 3, gen_device)
    assert torch.equal(a.points, b.points) and torch.equal(a.cells, b.cells)
    assert torch.equal(cell_measures(a), cell_measures(b))
    assert not torch.equal(a.cells, _draw(mesh, 500, 4, gen_device).cells)
    t = AreaPoissonSubsampleMesh(n_cells_expected=500)
    t.set_generator(torch.Generator(device=gen_device).manual_seed(3))
    t.set_epoch(1)
    first = t(mesh)
    t.set_epoch(1)
    assert torch.equal(t(mesh).cells, first.cells)
    if gen_device == "cuda":
        with pytest.raises(RuntimeError, match="generator"):
            _draw(mesh, 500, 3, "cpu")


def test_all_zero_areas_are_refused_and_small_meshes_pass():
    """A surface without a cell of positive area cannot be drawn by area:
    refused. A mesh at or below the expected count passes unchanged."""
    flat = Mesh(
        points=torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
        cells=torch.tensor([[0, 1, 2], [1, 2, 3], [0, 1, 3]]),
    )
    with pytest.raises(ValueError, match="positive, finite area"):
        _draw(flat, 1, seed=0)
    mesh = _graded_plate(n=4)
    assert _draw(mesh, mesh.n_cells, seed=0) is mesh


def test_a_budget_above_the_positive_cells_keeps_each_at_its_area():
    """When the budget exceeds the cells of positive area, no cell is left to
    take the deficit: each positive cell is kept with its own area as measure.
    Cells of zero or NaN area are never kept, and their points are removed."""
    mesh = Mesh(
        points=torch.tensor(
            [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [nan, 0, 0]]
        ),
        cells=torch.tensor([[0, 1, 2], [1, 3, 2], [0, 1, 4], [0, 1, 5]]),
    )
    for seed in range(5):
        sub = _draw(mesh, 3, seed)
        assert sub.n_cells == 2 and sub.n_points == 4
        torch.testing.assert_close(cell_measures(sub), torch.full((2,), 0.5))


def test_an_empty_draw_is_refused():
    """A tiny budget can keep no cell, which no later step can use: refused,
    naming the budget. The same budget keeps a cell on another seed."""
    plate = _graded_plate(n=10, ratio=2.0)
    with pytest.raises(ValueError, match="kept none of 200 cells"):
        _draw(plate, 1, seed=1)
    assert _draw(plate, 1, seed=2).n_cells == 1


def _readme_overrides(dataset: str = "drivaer_ml_surface_by_area") -> list[str]:
    """The overrides of the README's area-draw command on ``dataset``."""
    readme = (_RECIPE_ROOT / "README.md").read_text()
    match = re.search(
        rf"python src/infer\.py [^\n]*dataset={dataset}(?!\w)(?:[^\n]*\\\n)*[^\n]*",
        readme,
    )
    assert match, f"README has no {dataset} command"
    command = match.group(0).replace("<the trained run_id>", "area")
    return shlex.split(command.replace("\\\n", " "))[2:]


def _compose(overrides: list[str]) -> DictConfig:
    with initialize_config_dir(
        config_dir=str(_RECIPE_ROOT / "conf"), version_base=None
    ):
        return compose(config_name="infer", overrides=overrides)


def test_the_area_dataset_is_drivaer_ml_surface_with_the_area_draw():
    """The file is drivaer_ml_surface.yaml with a reader that reads the whole
    surface and the area draw in SubsampleMesh's place, before
    SurfaceMeshToDomainMesh."""
    ours = load_dataset_config(
        _RECIPE_ROOT / "datasets" / "drivaer_ml_surface_by_area.yaml"
    )
    base = load_dataset_config(_RECIPE_ROOT / "datasets" / "drivaer_ml_surface.yaml")
    ours, base = OmegaConf.to_container(ours), OmegaConf.to_container(base)
    assert "subsample_n_cells" not in ours["pipeline"]["reader"]
    base["pipeline"]["reader"].pop("subsample_n_cells")
    ours_steps, base_steps = (
        ours["pipeline"].pop("transforms"),
        base["pipeline"].pop("transforms"),
    )
    i = next(
        k for k, t in enumerate(base_steps) if t["_target_"].endswith(":SubsampleMesh}")
    )
    assert ours_steps[i] == {
        "_target_": "${dp:AreaPoissonSubsampleMesh}",
        "n_cells_expected": "${sampling_resolution}",
    }
    assert ours_steps[i + 1]["_target_"].endswith(":SurfaceMeshToDomainMesh}")
    assert ours_steps[:i] + ours_steps[i + 1 :] == base_steps[:i] + base_steps[i + 1 :]
    assert ours == base


def _save_case(root: Path) -> int:
    """Save a synthetic DrivAerML case, a graded plate as its vehicle, as
    ``root/run_1/case.pdmsh``, and return the plate's cell count."""
    vehicle = _graded_plate(n=20)
    n = vehicle.n_cells
    g = torch.Generator().manual_seed(0)
    vehicle = Mesh(
        points=vehicle.points,
        cells=vehicle.cells,
        cell_data={
            "pMeanTrim": torch.randn(n, generator=g),
            "wallShearStressMeanTrim": torch.randn(n, 3, generator=g),
        },
        global_data={"TimeValue": torch.tensor(0.0)},
    )
    case = DomainMesh(
        interior=Mesh(points=torch.zeros(0, 3)),
        boundaries={"vehicle": vehicle},
        global_data={
            "U_inf": torch.tensor([38.89, 0.0, 0.0]),
            "rho_inf": torch.tensor(1.205),
            "p_inf": torch.tensor(0.0),
            "nu": torch.tensor(1.5e-5),
            "L_ref": torch.tensor(5.0),
        },
    )
    path = root / "run_1" / "case.pdmsh"
    path.parent.mkdir()
    case.save(path)
    return n


def test_the_readme_command_scores_a_synthetic_case(tmp_path):
    """The README's infer command composes. On a synthetic case its dataset
    keeps a varying share of the cells, scored at their centroids, and the
    batch collates and runs one forward of the model."""
    cfg = _compose(_readme_overrides())
    assert (
        cfg.dataset == "drivaer_ml_surface_by_area"
        and cfg.sampling_resolution == 200000
    )
    ds_cfg = load_dataset_config(_RECIPE_ROOT / "datasets" / f"{cfg.dataset}.yaml")
    draw = OmegaConf.merge(ds_cfg, {"sampling_resolution": cfg.sampling_resolution})
    assert [
        t["n_cells_expected"]
        for t in OmegaConf.to_container(draw.pipeline.transforms, resolve=True)
        if t["_target_"].endswith(".AreaPoissonSubsampleMesh")
    ] == [200000]

    n = _save_case(tmp_path)
    ### The same command at a count the synthetic case can hold.
    small = OmegaConf.merge(
        ds_cfg,
        {"dataset_paths": {"drivaer_ml": str(tmp_path)}, "sampling_resolution": 200},
    )
    ds_cfg = apply_model_config(small, cfg)
    dataset = build_dataset(ds_cfg, augment=False, device=None, num_workers=1)
    try:
        counts = []
        for seed in range(3):
            dataset.set_generator(torch.Generator().manual_seed(seed))
            domain, _ = dataset[0]
            counts.append(domain.interior.n_points)
    finally:
        DatasetBase.close(dataset)
    assert len(set(counts)) > 1 and all(0 < c < n for c in counts)
    surface = domain.boundaries["vehicle"]
    torch.testing.assert_close(domain.interior.points, surface.cell_centroids)

    targets = OmegaConf.to_container(ds_cfg.targets)
    collate = build_collate_fn(
        input_type=cfg.input_type,
        forward_kwargs_spec=OmegaConf.to_container(cfg.forward_kwargs, resolve=True),
        target_config=targets,
    )
    batch = collate([(domain, {})])
    ### The metrics weight each scored point by its kept cell's measure.
    torch.testing.assert_close(
        batch["target_measure"].reshape(-1), cell_measures(surface)
    )
    model_cfg = OmegaConf.merge(
        cfg.model,
        {"out_dim": 4, "n_layers": 1, "n_hidden": 16, "n_head": 2, "slice_num": 4},
    )
    model = hydra.utils.instantiate(model_cfg, _convert_="partial")
    with torch.no_grad():
        output = model(**batch["forward_kwargs"])
    pred = normalize_output_to_tensordict(
        output,
        targets,
        cfg.output_type,
        targets=batch["targets"],
        **resolve_output_layout(cfg),
    )
    for name in targets:
        assert pred[name].shape == batch["targets"][name].shape
        assert bool(torch.isfinite(pred[name]).all())


def test_the_readme_commands_write_apart():
    """The README's two commands load the same checkpoint, and each writes its
    predictions and metrics.jsonl under an output_dir of its own."""
    area = _compose(_readme_overrides())
    baseline = _compose(_readme_overrides("drivaer_ml_surface"))
    assert area.output_dir != baseline.output_dir
    assert resolve_checkpoint_path(area) == resolve_checkpoint_path(baseline)


def test_the_readme_baseline_reads_and_centers_the_whole_surface(tmp_path):
    """The README's baseline command is the area command on drivaer_ml_surface,
    but for its output_dir, with a reader that reads the whole surface. So on a
    synthetic case both datasets center the surface at the same point, and only
    the draw differs. Without the override the reader keeps a block of cells,
    centered elsewhere."""
    area, baseline = _readme_overrides(), _readme_overrides("drivaer_ml_surface")
    whole = "+dataset_reader_overrides.subsample_n_cells=null"
    assert baseline == [
        o.replace("=drivaer_ml_surface_by_area", "=drivaer_ml_surface")
        for o in area
        if not o.startswith("output_dir=")
    ] + [whole]
    _save_case(tmp_path)
    centers, counts = {}, {}
    for name, overrides in (
        ("area", area),
        ("baseline", baseline),
        ("block", baseline[:-1]),
    ):
        cfg = _compose(overrides)
        ds_cfg = OmegaConf.merge(
            load_dataset_config(_RECIPE_ROOT / "datasets" / f"{cfg.dataset}.yaml"),
            {
                "dataset_paths": {"drivaer_ml": str(tmp_path)},
                "sampling_resolution": 200,
            },
        )
        dataset = build_dataset(
            apply_model_config(ds_cfg, cfg), augment=False, device=None, num_workers=1
        )
        try:
            domain, _ = dataset[0]
        finally:
            DatasetBase.close(dataset)
        centers[name] = domain.global_data["center"]
        counts[name] = domain.interior.n_points
    torch.testing.assert_close(centers["baseline"], centers["area"])
    assert not torch.allclose(centers["block"], centers["area"])
    assert counts["baseline"] == counts["block"] == 200
