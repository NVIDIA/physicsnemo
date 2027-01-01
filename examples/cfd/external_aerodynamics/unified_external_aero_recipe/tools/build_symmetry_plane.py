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

"""Write HiLift's symmetry plane into each case file, once.

The HiLift CFD domain is the half space ``y >= 0`` inside a hemisphere, so its
boundary is the wing, the far field and the symmetry plane ``y = 0``. The case
files store the wing, which is closed except where its root meets the plane.
For each case under ``data_dir`` that the dataset file's reader pattern
matches (``.../boundaries/vehicle``), this script writes the plane beside the
wing as ``.../boundaries/symmetry``:

- its holes are the wing's root loops (``root_outline``), read from the whole
  stored wing, in chunks of cells;
- its rim is the equator of the far field that ``AddHemisphereBoundaries``
  builds from the dataset file's ``domain_hemisphere`` constants;
- it is meshed with no point of its own (``symmetry_plane``), so it shares
  every edge with both, and its normals point into the fluid (``+y``).

A model config reads it with ``dataset_reader_overrides: {domain_boundaries:
[symmetry]}``. An empty case, a case whose open edges on ``y = 0`` do not
form closed loops, and a case whose root is not inside the far field's equator
are refused by name. A ``radius`` that is not finite and positive, or an odd
``theta_resolution``, stops the tool before it writes anything. After a change
to ``domain_hemisphere``, rerun with ``--overwrite``.

Usage::

    python tools/build_symmetry_plane.py <data_dir> [--overwrite] [--jobs N]
"""

from __future__ import annotations

import argparse
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from omegaconf import OmegaConf

_RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_RECIPE / "src"))
from domain_transforms import (  # noqa: E402
    far_field_hemisphere,
    root_outline,
    symmetry_plane,
)

from physicsnemo.mesh import Mesh  # noqa: E402

_DATASET = _RECIPE / "datasets" / "highlift_surface.yaml"


def build_case(wing: Path, far_field: Mesh, overwrite: bool) -> tuple[bool, str]:
    """Write the plane beside one stored wing: whether it is there, and what was done."""
    out = wing.parent / "symmetry"
    if out.exists() and not overwrite:
        return True, f"{wing}: kept the existing {out.name}"
    start = time.perf_counter()
    try:
        plane = symmetry_plane(far_field, root_outline(Mesh.load(wing, mode="r")))
    except ValueError as e:
        return False, f"refused {wing}: {e}"
    ### Write beside it, then swap, so an interrupted run leaves no half plane.
    partial_out = out.with_name(out.name + ".partial")
    shutil.rmtree(partial_out, ignore_errors=True)
    plane.save(partial_out)
    shutil.rmtree(out, ignore_errors=True)
    partial_out.rename(out)
    return (
        True,
        f"{wing}: {plane.n_cells} triangles in {time.perf_counter() - start:.1f} s",
    )


def main(argv: list[str] | None = None) -> None:
    """Build the plane for every case under the data directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path, help="the HiLift case files' folder")
    parser.add_argument(
        "--overwrite", action="store_true", help="rebuild planes that exist"
    )
    parser.add_argument("--jobs", type=int, default=1, help="cases built at once")
    args = parser.parse_args(argv)

    dataset = OmegaConf.load(_DATASET)
    wings = sorted(args.data_dir.glob(dataset.pipeline.reader.pattern))
    if not wings:
        raise SystemExit(f"no case matches {dataset.pipeline.reader.pattern}")
    far_field = far_field_hemisphere(**dataset.domain_hemisphere)
    build = partial(build_case, far_field=far_field, overwrite=args.overwrite)
    ### One case at a time in this process. A pool spawns fresh workers, since
    ### forking a process that runs torch threads can deadlock.
    spawn = multiprocessing.get_context("spawn")
    n_refused = 0
    with (
        ProcessPoolExecutor(args.jobs, mp_context=spawn)
        if args.jobs > 1
        else nullcontext()
    ) as pool:
        for done, message in (pool.map if pool else map)(build, wings):
            print(message, flush=True)
            n_refused += not done
    if n_refused:
        raise SystemExit(f"{n_refused} of {len(wings)} cases refused")


if __name__ == "__main__":
    main()
