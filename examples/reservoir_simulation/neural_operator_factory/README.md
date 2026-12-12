# Neural Operator Factory for reservoir simulation

## Overview

The Norne example prepares an ensemble of OPM/ECLIPSE simulations for field
forecasting. It preserves the identity of each active cell across report steps
and keeps entire realizations together when splitting the ensemble. The same
reader supports oil/water and oil/water/gas forecasts. The field model uses a
temporal neural operator with separate branches for known inputs and previous
reservoir states.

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

### 4. Prepare well inputs

For forecasts with wells, set `case.well_root` in the shared case profile and
run `python preprocessing/prepare_wells.py`. For the command below, set
`NEW_WELLS` to a new directory outside the simulator and field directories.
Field-only forecasts can proceed directly to step 5.

```bash
python preprocessing/prepare_wells.py \
  case.simulation_root="$SIM_OUTPUT" case.corpus_root="$NEW_CORPUS" \
  case.well_root="$NEW_WELLS"
```

The [well stage](config/prepare_wells.yaml) uses the field manifest's phase
configuration, realizations, split and report IDs. Supply METRIC OPM/ECLIPSE
decks with uppercase, column-one schedule keywords and binary restart well
tables. Supply the schedule used for that simulation, including its original
`START` date for calendar events. Nested schedule include paths resolve from
the main deck directory. Use matching oil/water or oil/water/gas simulator
outputs. The field time channel currently supports whole-day report intervals.
A realization may contain no wells.

By default well rates and BHP come from the case's `.SMSPEC` and `.UNSMRY`
(or numbered `.S####`) summary outputs. The stage matches each well by name
and its report time within 0.001 day. If only restart responses are available,
set `response_source=restart` for the whole corpus. The manifest records the
chosen source. Rates and BHP from the two sources can differ.

The case files join completions to active field rows by logical IJK and keep
well identity local to each realization and report. This supports producers,
injectors, changing locations, and opening or shutting wells. Declared controls
come from `WCONPROD`, `WCONINJE`, `WCONHIST` and whole-well `WELOPEN`.
At a `DATES` or `TSTEP` edge the reported flow belongs to the interval ending
there. History RESV retains its declared phase rates. Each case also records
dated schedule context, including group injection constraints, completion
declarations and well tests. These events support provenance. The feature
builder consumes individual well controls, and a realized group-controlled
report is excluded from response scoring. An unsupported individual control
(such as GRUP or THP) or unrecognized schedule keyword raises an error.

`manifest.json` indexes the case files and binds them to the field manifest.
Each completion contains physical **reference** fields for fitting the well
input scalers. During forecasting, supply predicted fields at those locations.
Observed responses and realized controls are label and scoring data. The
eligibility mask excludes prescribed or missing responses. The well stage
fits `temporal_scaling.pt` from training realizations only. Its absence is
explicit in the manifest when training contains no usable well inputs.

Use `load_well_case` and `load_well_scalers` from `nof.data.prepare_wells` to
verify the artifacts against the field manifest. To construct the learned
head's inputs at forecast time, call `nof.data.well_scalers.build_well_features`
with the report, phase profile, elapsed interval, and **predicted** active-cell
pressure and saturation tensors in physical units. For a future forecast,
supply the wells and completion locations known at that lead, including any
planned workovers. The function returns well names, the feature matrix and a
validity mask for wells with completions.

### 5. Check the field model

Point `case.corpus_root` in the shared case profile at the prepared corpus,
then run the following command from this example directory.

```bash
python check_field_model.py
```

The check builds a fresh field model, runs the first training realization
and prints its field order, report IDs and active prediction shape. It reads
the number and order of output fields from the prepared manifest, so the same
command works for either phase configuration.

The [field stage](config/field.yaml) selects the mapping. Each mode can read
the same prepared corpus.

| `mapping.mode` | Input to the field model |
| --- | --- |
| `dense` | Dense native IJK grid, with inactive input cells filled with zero. |
| `fixed_native` | Exact active-cell scatter and gather on the native IJK grid. |
| `fixed_geometric` | Volume-weighted encoding on a regular latent grid. |

`fixed_native` uses the native shape and preserves active values exactly in a
round trip. `fixed_geometric` works in normalized logical IJK coordinates.
It uses trilinear interpolation in both directions, computes the weights once
and reuses them for known inputs,
previous states, and predicted fields. You can set `mapping.latent_shape` for
this mode. An active extent that is constant along an axis uses one latent
node along that axis. Interpolation can change field values in a round trip.
These geometric maps use cell positions and pore volumes. They work with
unreported transmissibility and preserve any recorded zero weights in the
prepared data.

When calling a point-mapped model directly, pass the batch's shared forecast
times as a one-dimensional `target_times` tensor. If you omit the query, the
model reads the last input channel at the first active cell of the first
realization and assumes the batch shares those times. The field-check command
looks up the configured time channel and passes forecast times explicitly.
Group realizations with different forecast schedules into separate batches.

The [Norne field architecture](config/model/xdeeponet.yaml) uses width 96,
six Fourier layers per branch, ten modes per spatial axis, a 12-layer time
trunk and a temporal projection decoder. The Norne preset uses a numeric
padding of eight. On xDeepONet versions with automatic padding, use
`arch.padding=auto` to derive the minimum for the selected Fourier modes and
U-Net branches.

The default has zero U-Net layers.
To try U-Nets, select the [custom preset](config/model/custom_unet.yaml).
For example, this uses the recipe U-Net for the known inputs in branch 1
and the PhysicsNeMo U-Net for the previous state in branch 2.

```bash
python check_field_model.py model=custom_unet \
  arch.branch2.layers.unet_type=physicsnemo mapping.mode=fixed_native
```

To reverse the assignments, override `arch.branch1.layers.unet_type=physicsnemo`
instead. Both branches default to `custom_unet` in this preset. When editing
the Fourier preset directly, also set `num_unet_layers` above zero on each
branch where you want a U-Net. The two selectors are independent.

### 6. Train a forecast model

Set `RUN` to a new output directory, or set `case.run_root` in the shared
case profile. The same command works for both phase configurations and uses
the temporal well head by default.

```bash
python train.py case.corpus_root="$NEW_CORPUS" case.well_root="$NEW_WELLS" \
  case.run_root="$RUN"
```

The [training settings](config/train.yaml) control the random seed, epoch
budget, field loss weights and optimizer. Training uses one realization per
update on a single device. The initial report seeds the field state. Each later
step uses the previous prediction and the known forcing.
The [well head](config/well/temporal.yaml)
samples predicted fields at current active completions, uses the declared
controls, and applies three Fourier layers along each well's report history.
Well loss propagates into the field operator through these completion values.
The learned head supplies the reported BHP with either feedback setting.

Use this forecast when the future well schedule and completion geometry are
known at the forecast origin. If simulator decisions change completions in
response to future conditions, replaying those changes measures performance
conditional on that geometry. Realized controls and observed responses are
used to score eligible predictions.

For a field-only run, set `RUN` to a separate output directory. You can skip
well preparation and train directly from the field corpus.

```bash
python train.py well=off case.corpus_root="$NEW_CORPUS" case.run_root="$RUN"
```

Each epoch writes training and
validation metrics to `epochs.jsonl`. The lowest normalized validation field
loss selects `best.pt`, which stores the selected architecture and weights.
Choose a new run directory for each experiment.

#### Optional analytic BHP feedback

Set `case.feedback_fluid` in the shared case profile before preparing the
well corpus. Supply your reservoir's METRIC material tables in a JSON file.
During training select `well.feedback=analytic`. The two additional field
inputs carry producer and injector pressure. Train the field model with the
same setting that you intend to use at inference. Evaluation reads the choice
from the checkpoint. The default `well.feedback=off` uses the ordinary field
inputs and requires no material tables.

```bash
python preprocessing/prepare_wells.py case.simulation_root="$SIM_OUTPUT" \
  case.corpus_root="$NEW_CORPUS" case.well_root="$NEW_WELLS" \
  case.feedback_fluid="$FLUID_JSON"
python train.py case.corpus_root="$NEW_CORPUS" case.well_root="$NEW_WELLS" \
  case.run_root="$RUN" well.feedback=analytic
```

The fluid file has `schema_version: 1`, `unit_system: METRIC`, a
`phase_profile`, and `pvt_regions` and `scal_regions` keyed by positive
region IDs as strings. Each region uses the simulator's METRIC table columns.
The [manufactured fluid tables](tests/analytic_fixture.py) show the JSON
structure for both phase profiles.

| Phase profile | Fluid tables per PVT region | Rock tables per saturation region |
| --- | --- | --- |
| `oil_water_v1` | DENSITY (oil, water), PVTW, PVDO | SWOF |
| `three_phase_v1` | DENSITY (oil, water, gas), PVTW, PVTO, PVTG | SWOF, SGOF |

Preparation reads PVTNUM and SATNUM from each INIT file. For a known
uniform region omitted from INIT, explicitly supply its ID in the fluid
file, for example `"uniform_regions": {"PVTNUM": 1, "SATNUM": 1}`. The
three-phase calculation also reads dissolved gas RS at the forecast seed.
The supplied-state approximation uses that initial composition as its
undersaturated reference. The gas calculation uses the saturated PVTG curve.
These assumptions should match the intended reservoir model.

If any wells are connected at the forecast origin, at least one of them must
have a finite, positive observed BHP to seed the feedback. When the preceding
restart report is available, its elapsed time sets the first interval for the
temporal head. Without that report the interval defaults to zero. On later reports,
the solver uses predicted completion fields, connection factors, depth and
declared controls. A solved BHP enters the next forecast at its well's active
cells. A failed solve reuses the most recent available pressure for that
present well. Missing pressures occupy zero in normalized input space.
For a rate-controlled well, the solver checks the unconstrained pressure before
applying the scheduled BHP limit. Very small mobility or an unconstrained
pressure magnitude of 10,000 bar or more can therefore trigger a held gauge.
The two role-specific scalers use training cases only. If a normalized gauge
exceeds the field input dtype's range, check the training gauge scales or
select a wider input dtype. The evaluation report
records accepted, held and unavailable pressures alongside learned well errors.
`reported_bhp_source` identifies the learned head when it is active.
`bhp_feedback_source` identifies the pressure input used for the next field step.

The default control policy handles declared producer surface-rate targets,
injector surface rates and prescribed BHP. Supply the completion topology
known at the forecast origin. The analytic solve honors explicit `COMPDAT`
I/J/K ranges and connection-selective `WELOPEN` I/J/K declarations, using the
same report-edge convention as the well controls. For changes to connection
status, use explicit well names and grid cells. Automatic connection states
and connection-number selectors require additional simulator semantics and
raise an error. Observed binding modes remain
reserved for response scoring. General reservoir-volume control requires a
separate conversion. The optional `legacy_orat` policy uses the declared
oil rate for producer history controls and a 600 bar injector cap.

### 7. Evaluate held-out realizations

```bash
python evaluate.py case.corpus_root="$NEW_CORPUS" case.well_root="$NEW_WELLS" \
  case.run_root="$RUN"
```

Evaluation restores the mapping, phase order and well configuration from
`best.pt`. Supply the prepared inputs used for training. A model trained with `well=off`
requires only the field corpus. If `well=temporal` fell back to field-only
training because every training and validation completion set was empty,
supply the well corpus at evaluation. The evaluator checks the requested
split and reports an error if it contains completions without fitted scalers.

The default `test_metrics.json` reports MAE, RMSE and scored counts in physical units
on the test split, excluding the
seed report and inactive cells. Well BHP is in bar and production rates are
in surface m³/day. Oil/water runs score BHP, oil and water rates. Oil/water/gas
runs also score gas rate. Missing, shut-in and prescribed responses are
excluded from the corresponding metrics. A count of zero gives a null
error. Use `split=val` to score validation instead.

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
from this example directory. The tests generate simulator outputs for both
phase configurations, check corner geometry and U-Net branch selection,
and run the public training and evaluation commands with wells enabled and
disabled. Held-out checks cover active-cell field errors, free well responses,
scored counts and checkpoint restoration.
