# Neural Operator Factory for reservoir simulation

## Overview

The Norne example prepares an ensemble of OPM/ECLIPSE simulations for field
forecasting. It preserves the identity of each active cell across report steps
and keeps entire realizations together when splitting the ensemble. The same
reader supports oil/water and oil/water/gas forecasts.

## Quick start

### 1. Supply simulator outputs

From the PhysicsNeMo repository root, install the package and enter the example
directory. Run the remaining commands from there.

```bash
python -m pip install -e .
cd examples/reservoir_simulation/neural_operator_factory
python -m pip install -r requirements.txt
```

For each realization, supply a deck and its matching binary outputs in the same
directory. A case named `case01` needs the following files.

- `case01.DATA` or `case01.AFI`, plus `case01.INIT` and `case01.EGRID`.
- `case01.UNRST` or numbered restart files such as `case01.X0001`.

The default inputs are log-base-10 permeability (`PERMX`) and elapsed simulator
time in days. Pressure keeps the simulator's pressure unit. Water and gas
saturation are fractions. Use the same unit system for all realizations.

### 2. Configure the case

Set paths, report steps, split sizes and channels in the
[Norne case profile](config/case/norne.yaml). Supply three positive split sizes in train,
validation and test order. Their sum must equal the number of selected cases.
The [preparation config](config/prepare.yaml) controls file discovery,
geometry selection and normalization.

For a unified restart file, use zero-based report positions. For numbered
restart files, use their numeric suffixes. For example, `case01.X0007` is
step 7. The reader measures whole days from the first available restart report.
Select reports with strictly increasing calendar dates.

| Phase configuration | Preparation preset | Ordered targets |
| --- | --- | --- |
| Oil/water/gas | `prepare` (default) | Pressure, SWAT, SGAS |
| Oil/water | [`prepare_oil_water`](config/prepare_oil_water.yaml) | Pressure, SWAT |

### 3. Prepare the corpus

After editing the case profile, run `python preprocessing/prepare_reservoir.py`.
For oil/water data, add `--config-name prepare_oil_water`. The two-phase preset
does not require a gas-saturation keyword in the restart files.

You can also override the profile on the command line. This example selects
six report steps from an ensemble of five realizations. Set `SIM_OUTPUT` to
your simulations and `NEW_CORPUS` to a new directory outside the source tree.

```bash
python preprocessing/prepare_reservoir.py \
  case.simulation_root="$SIM_OUTPUT" case.corpus_root="$NEW_CORPUS" \
  'case.report_steps=[0,1,2,3,4,5]' 'case.split_sizes=[3,1,1]'
```

## Working with active-cell fields

Export `NEW_CORPUS` in your shell so Python can open the corpus created above.
Select the first training realization.
This example works for either prepared layout. The field tensor passed to
the mapping has axes for batch, active cell, report time and channel.

```python
import os
from pathlib import Path

import torch

from nof.data.prepared_artifact import load_prepared_manifest
from nof.data.prepared_dataset import PreparedReservoirDataset
from nof.geometry import build_field_map

root = Path(os.environ["NEW_CORPUS"])
manifest = load_prepared_manifest(root / "manifest.json")
dataset = PreparedReservoirDataset(root, manifest, split="train", normalize=False)
inputs, _ = dataset[0]
active_values = dataset.project_to_active_cells(inputs, batched=False).unsqueeze(0)
mapping = build_field_map("fixed_native", dataset.grid)
grid = mapping.encode(active_values)
active_again = mapping.decode(grid)
torch.testing.assert_close(active_again, active_values, rtol=0, atol=0)
```

The native mapping preserves each active value in a round trip. For fixed
trilinear interpolation, select `fixed_geometric` and provide a regular
`latent_shape`. This mapping uses logical IJK positions and cell measure.

### Restoring a fixed-map field operator

The composed operator's PyTorch state dictionary contains the core weights
and the mapping buffers. To restore it, keep the core architecture settings,
mapping mode, latent shape and prepared geometry fingerprint with your run.
Build a fresh core from the same settings. Use the verified geometry from
the prepared corpus (the `grid` attribute of a `PreparedReservoirDataset` instance).

For example, after saving `torch.save(operator.state_dict(), path)`, restore
the operator with the following function.

```python
import torch

from nof.geometry import build_field_map, compose_field_mapping


def restore_operator(core, geometry, path, *, mode, latent_shape, fingerprint):
    if geometry.fingerprint != fingerprint:
        raise ValueError("The prepared geometry differs from the training run")
    mapping = build_field_map(mode, geometry, latent_shape=latent_shape)
    operator = compose_field_mapping(core, mapping)
    state = torch.load(path, map_location="cpu", weights_only=True)
    operator.load_state_dict(state, strict=True)
    return operator.eval()
```

Use `fixed_native` or `fixed_geometric` with its original latent shape.
The strict load checks the core and projection keys; the mapping also checks
the rebuilt geometry buffers against the saved values.

## Geometry and verification

Target rows follow active-cell order. The reader interpolates each corner along
its pillar at the recorded depth. The preparation step uses cell centers and
connectivity to choose a dense logical grid or a point layout. If you change
`representation.atol` or `representation.rtol`, the manifest records both
tolerances so the dataset reader can repeat the dense-grid check.

The workflow requires shared grid support across realizations. If pore volume or
transmissibility varies, select a training realization as the mapping reference
using `representation.mapping.property_policy=reference_case` and
`representation.mapping.reference_case=<case_id>`.

The new corpus includes the following verification records.

- `manifest.json` records field order, report IDs, geometry and split membership.
- `normalization.json` identifies the training cases used to fit the statistics.
- `preparation_report.json` records source fingerprints, geometry decisions and
  verification results. The output directory appears after the stored cases and
  split readers pass verification.

To run the tests, first install the development dependencies from the
PhysicsNeMo repository root with `python -m pip install --group dev`
(pip 25.1 or newer). In the same environment, run `python -m pytest tests`
from this example directory. The tests exercise the reader, corner geometry
and both preparation presets with generated simulator outputs.
