# Neural Operator Factory for reservoir simulation

## Overview

The Norne example prepares an ensemble of OPM/ECLIPSE simulations for field
forecasting. It preserves the identity of each active cell across report steps
and keeps entire realizations together when splitting the ensemble. The same
reader supports oil/water and oil/water/gas forecasts. The field model uses a
temporal neural operator with separate branches for known inputs and previous
reservoir states. A learned well head uses predicted fields at the completions
to forecast bottomhole pressure (BHP) and phase rates. Analytically computed
BHP feeds the next field prediction. The default Norne case uses the input layout,
architecture and well coupling evaluated in the [61-step Norne forecast](#norne-test-results).

## Quick start

### 1. Supply simulator outputs

From the PhysicsNeMo repository root, install the package and enter the example
directory. Run the remaining commands from there.

```bash
python -m pip install -e .
cd examples/reservoir_simulation/neural_operator_factory
python -m pip install -r requirements.txt
```

You supply the simulator outputs and train the model you will evaluate. For
each realization, place its deck and matching binary outputs in the same
directory. A case named `case01` needs the following files.

- `case01.DATA` or `case01.AFI`, plus `case01.INIT` and `case01.EGRID`.
- `case01.UNRST` or numbered restart files such as `case01.X0001`, including
  field states, report times and well/completion records.
- The schedule and its include files, with known well controls and completion
  locations. The defaults use METRIC units.
- `case01.SMSPEC` and `case01.UNSMRY` (or numbered `.S####` files) for well
  responses. For restart-based well responses, see [step 4](#4-prepare-well-inputs).

Use INIT files containing `PERMX`, `PERMZ`, `PORO`, `PORV` and `NTG`.
Supply matching METRIC fluid and rock tables for the analytic well calculation.
The [feedback inputs](#analytic-bhp-feedback) list the required region and fluid properties
for each phase configuration. Pressure is in bar and saturations are fractions.

### 2. Configure the case

All stages select [`case=norne`](config/case/norne.yaml) by default. Set these
paths once in that file before running the commands below.

| Case setting | What to supply |
| --- | --- |
| `simulation_root` | Directory containing your simulations. |
| `corpus_root` | New field-corpus directory outside the simulator directory. |
| `well_root` | New well-corpus directory outside the simulator and field directories. |
| `feedback_fluid` | METRIC fluid and rock tables for analytic BHP feedback. Learned feedback accepts `null`. |
| `run_root` | New training output directory, reused for evaluation. |

For another reservoir, copy the Norne case YAML to `config/case/my_reservoir.yaml`,
edit its dataset ID, paths, report IDs, split sizes and available input channels,
and pass `case=my_reservoir` to each command. Review the [well-control policy](#analytic-bhp-feedback)
and the time-channel divisor for your simulations. The [preparation config](config/prepare.yaml)
controls file discovery, geometry selection and normalization.

Norne uses report 2 as the initial state and forecasts reports 3–63. Report
IDs are zero-based positions in a unified restart and numeric suffixes in a
numbered restart series. For example, `case01.X0007` is step 7. Select
reports with strictly increasing elapsed simulator times. The default split is
400/50/50. For your ensemble, supply three positive realization counts in
train, validation and test order that sum to the number of selected cases.

| Phase configuration | Preparation preset | Ordered targets |
| --- | --- | --- |
| Oil/water/gas | `prepare` (default) | Pressure, SWAT, SGAS |
| Oil/water | [`prepare_oil_water`](config/prepare_oil_water.yaml) | Pressure, SWAT |

#### Field and well inputs

| Field branch 1 | Channels in stored order |
| --- | --- |
| Rock and active mask | `PERMX_log10, PERMZ_log10, PORO, PORV_norm, NTG, ACTNUM` |
| Well indicator and grid | `WCID, grid_x, grid_y, grid_z, grid_t` |
| Planned well controls | `ORAT, WWIR, WGIR, WELL_OPEN, IS_PRODUCER, IS_INJECTOR` |
| BHP appended during rollout | `WBHP_PRD, WBHP_INJ` |

The field preparer derives the mask from grid support, divides pore volume
by the maximum over active cells and scales each physical cell-centre
coordinate to the range [0, 1] on those cells. The geometry mapping uses
logical IJK. The time feature uses elapsed simulator days from DOUBHEAD
divided by 3,260. Set the time
divisor to a duration appropriate to your own case. The well head uses physical
elapsed days for its intervals.

Supply the known operating schedule and explicit COMPDAT locations, including
the deck's referenced schedule files. The rate channels contain declared
targets. The signed well indicator uses scheduled-open producer (−1) and
injector (+1) cells. The rate and role planes use each well's declared completion
cells. The separate open flag carries well-level status. Each active completion
cell must belong to a single well in the declared schedule.

Normalization uses training realizations only. Rock, well indicator and
coordinate inputs use the logical-grid population, with zero fill on inactive
cells. Time covers the entire grid. Control and feedback scalers include
physical zeros on completion support. Outside that support the standardized
well-control planes stay zero. The reported BHP and rates come from the learned
head. Observed BHP seeds the initial planes. The analytic solver supplies
feedback on subsequent steps.

### 3. Prepare the corpus

From the example directory, run field preparation using the shared paths.

```bash
python preprocessing/prepare_reservoir.py
```

For oil/water data, run `python preprocessing/prepare_reservoir.py --config-name prepare_oil_water`
instead. This is the only stage that needs a different phase preset. Well
preparation, training and evaluation read the field order from the prepared
corpus or checkpoint. If you run both phase configurations, give each its own
`corpus_root`, `well_root` and `run_root`.

Hydra also accepts case overrides, for example `'case.split_sizes=[3,1,1]'` and
`'case.report_steps=[0,1,2,3,4,5]'` for a five-realization, six-report ensemble.

For hydraulic mapping, prepare the field corpus with each realization's own
pore volumes and connection transmissibilities. Add the same override for an
oil/water corpus.

```bash
python preprocessing/prepare_reservoir.py representation.mapping.property_policy=per_realization
```

If active cells, cell coordinates or connection endpoints differ between
realizations, add `representation.geometry_policy=per_realization` when
preparing the corpus. Hydraulic mapping on different grids uses both options.

```bash
python preprocessing/prepare_reservoir.py \
  representation.geometry_policy=per_realization \
  representation.mapping.property_policy=per_realization
```

For native or geometric mapping on different grids, only the geometry override
is needed. The well preparation command is the same for both geometry policies.

#### Optional field-only arrays

If you have already extracted static properties and field trajectories, set
`source.array_manifest` in [prepare.yaml](config/prepare.yaml) to the path
of a JSON manifest relative to `source.root`. This replaces deck discovery
for field preparation. Keep the original simulation files for the Norne
workflow with wells or hydraulic mapping.

For example, the following manifest describes three oil/water realizations.
All file paths are relative to the same source root.

```json
{
  "input_axes": "IJKC",
  "target_axes": "TIJKC",
  "inputs": [{"keyword": "PERMX", "unit": "mD"}],
  "targets": [{"keyword": "PRESSURE", "unit": "bar"}, {"keyword": "SWAT", "unit": "1"}],
  "timestep_ids": [0, 2, 5],
  "time_unit": "hours",
  "cases": [
    {"id": "a", "inputs": "xa.npy", "targets": "ya.npy", "times": [0, 24, 72]},
    {"id": "b", "inputs": "xb.pt", "targets": "yb.pt", "times": [0, 24, 72]},
    {"id": "c", "inputs": "xc.npy", "targets": "yc.npy", "times": [0, 24, 72]}
  ]
}
```

Use one numeric NumPy array (`.npy`) or one dense PyTorch tensor (`.pt`) per
file. Declare each axis exactly once in storage order. I, J and K identify
logical grid axes, T identifies reports, and C follows the listed keywords.
The initial report seeds the rollout. Target files must be distinct across
cases. Declare all field units consistently. Only times are converted to days,
from `days`, `hours` or `seconds`.

Each case may also supply `mask` (a boolean I × J × K file) and `centers`
(an I × J × K × 3 file in XYZ order with a top-level `coordinate_unit`).
Omitting these selects all cells and logical coordinates, respectively.
Use `representation.geometry_policy=per_realization` for changing grids.
Array cells have uniform weights. No pore volumes or flow paths are inferred.

For this example, set the following entries in your shared case profile.
Set the source, corpus and run directories as usual.

```yaml
report_steps: [0, 2, 5]
split_sizes: [1, 1, 1]
field_input_population: active_cells
inputs:
  - {name: permx, source: init, keyword: PERMX}
  - {name: time, source: time}
  - {name: next_dt, source: report, keyword: NEXT_DT}
targets:
  - {name: pressure, source: restart, keyword: PRESSURE}
  - {name: swat, source: restart, keyword: SWAT}
```

Preparation orders the columns by the profile, fits statistics only on
training cases and writes the usual corpus. Skip well preparation and train
with `well=off`. Use `case.target_fields` to select or reorder predictions
from that corpus.

For either source, keep one physical time channel. Additional `report`
inputs are optional. `INDEX` counts selected reports from zero and `FRACTION`
divides that index by the last index. `NEXT_DT` gives the days from the
current report to the next, with zero at the last report. The example above
produces intervals of 1, 2 and 0 days. Use these features only when the
forecast schedule is known in advance.

### 4. Prepare well inputs

Run well preparation after field preparation. The Norne profile reads
`case.feedback_fluid` and fits the feedback scalers on training cases. For
[learned BHP feedback](#learned-bhp-feedback), set the source in your case
profile before preparing the wells. Field-only forecasts can proceed directly to step 5.

```bash
python preprocessing/prepare_wells.py
```

The [well stage](config/prepare_wells.yaml) uses the field manifest's phase
configuration, realizations, split and report IDs. Supply METRIC OPM/ECLIPSE
decks with uppercase, column-one schedule keywords and binary restart well
tables. Supply the schedule used for that simulation, including its original
`START` date for calendar events. Nested schedule include paths resolve from
the main deck directory. Use matching oil/water or oil/water/gas simulator
outputs and consistent elapsed report times for fields, well records and
summaries. A realization may contain no wells.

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

Check the field operator against the prepared field corpus.

```bash
python check_field_model.py
```

This field-only check builds a fresh operator, runs the first training realization
and prints its field order, report IDs and active prediction shape. It reads
the output order from `case.target_fields` or, by default, from the prepared
manifest. The same command works for either phase configuration.

The [field stage](config/field.yaml) selects how fields move between active cells
and the regular grid used by the operator.

| `mapping.mode` | Input to the field model |
| --- | --- |
| `dense` | Full native IJK grid with active and inactive cells. |
| `fixed_native` | Exact active-cell scatter and gather on the native IJK grid. |
| `fixed_geometric` | Volume-weighted encoding on a regular latent grid. |
| `fixed_hydraulic` | Conservative transfer using each realization's pore volumes and open connections. |

`fixed_native` uses the native shape and preserves active values exactly in a
round trip. `fixed_geometric` works in normalized logical IJK coordinates.
It uses trilinear interpolation in both directions, computes the weights once
and reuses them for known inputs,
previous states, and predicted fields. You can set `mapping.latent_shape` for
this mode. With shared geometry, an active extent that is constant along
an axis uses one latent node along that axis. Interpolation can change field
values in a round trip.
These geometric maps use cell positions and pore volumes. They work with
unreported transmissibility and preserve any recorded zero weights in the
prepared data.

When calling a point-mapped model directly, pass the batch's shared forecast
times as a one-dimensional `target_times` tensor. If you omit the query, the
model reads the last input channel at the first active cell of the first
realization and assumes the batch shares those times. The field-check command
looks up the configured time channel and passes forecast times explicitly.
Group realizations with different forecast schedules into separate batches.

Use `fixed_hydraulic` to include each realization's transmissibilities and pore
volumes. Each occupied latent node has
an active-cell anchor. The transfer weights use open connections to adjacent
cells, including declared non-neighbor connections. A connection is open if
its transmissibility exceeds `mapping.transmissibility_cutoff` (default
`0.0`, in source units). A closed edge contributes no direct transfer in
either direction. A Fourier layer can still couple the resulting grid values.

Encoding and decoding preserve the pore-volume-weighted saturation total
between active cells and supported latent nodes. Both preserve constants on
their support and use nonnegative weights. These properties apply to the
transfers themselves. Set `mapping.latent_shape` to change grid resolution;
preparation and model checks report unsupported layouts or missing properties.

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

Both phase configurations use the learned temporal well head and analytic BHP
feedback by default. Train from the prepared field and well corpora.

```bash
python train.py
```

The [training settings](config/train.yaml) control the random seed, epoch
budget, field loss weights and optimizer. Training uses one realization per
update on a single device. The initial report seeds the field state. Later
field calls use the model's predictions and the known forcing.

Choose a loss for each simulator keyword in `training.field_losses`. Norne uses
relative L2 for pressure and water saturation, and mean absolute error (`l1`)
for gas saturation. To use mean squared error for water saturation, run
`python train.py training.field_losses.SWAT=mse`. List the fields you predict.
For oil/water, the recipe uses the pressure and water saturation entries in the
prepared output order. At each forecast lead it computes each loss over the
normalized original active cells and applies its `training.field_weights`
entry. A missing weight defaults to 1. Evaluation reports MAE and RMSE in
physical units.

Relative L2 divides the error norm by the larger of the reference norm and
`training.relative_l2_min_norm`. With the supplied loss map and the default
`null`, fresh training uses a norm floor of `1e-3` (a squared-norm floor of
`1e-6`). On resume, `null` inherits the saved floor. An exact match has zero
loss and zero gradient. Checkpoints created before per-field loss configuration
retain their original per-keyword losses and `1e-8` norm floor.
For an older custom case, `training.field_losses=null`
restores the original keyword rule (L1 for SGAS and relative L2 otherwise).
Changing a selected loss, weight or floor requires a fresh training run.

#### Optional spatial losses

To add training penalties on the original active cells, edit the
`training.spatial_losses` list in `config/train.yaml`. For example,

```yaml
training:
  spatial_losses:
    - {field: SWAT, kind: slope, axes: [i, j], weight: 0.1}
    - {field: SWAT, kind: jump, weight: 0.1}
    - {field: SWAT, kind: integral, measure: uniform, weight: 0.1}
```

Each term uses prediction minus reference in simulator units after decoding.
Use selected target keywords, one positive coefficient per field and kind.
Choose coefficients for the units of each field. The example values are
illustrative. An empty list preserves the original training objective.

- `slope` matches centered differences over three consecutive active cells.
  It averages squared errors within each populated axis, then over those axes.
- `jump` averages absolute signed-difference errors over all selected active
  faces, counting each pair once. Both spatial differences use unit logical
  IJK spacing and default to all axes. They ignore non-neighbor connections
  and transmissibility, so an active face can cross a sealed fault. Missing
  stencils contribute zero when no selected axis has valid neighbors.
- `integral` squares the mean field error over a realization. Use `uniform`
  (default) or `pore_volume`. The latter requires preparation with
  `representation.mapping.property_policy=per_realization` for verified
  case-specific pore volumes. Matching a reference mean does not enforce
  a material balance.

Training adds the weighted sum to the base objective and reports it separately
as `spatial_loss`, averaged over forecast leads and cases. Validation, checkpoint
selection and held-out scores use their original definitions. Changing these
terms requires a fresh run.

#### Weight field errors by location and forecast time

To emphasize water saturation in a particular zone or forecast interval,
edit `training.sample_weights` in `config/train.yaml`. Use one entry per
selected simulator keyword. Either `region` or `time` can be omitted.
For example, if you prepared a binary static input named `zone`, use

```yaml
training:
  sample_weights:
    - field: SWAT
      region: {channel: zone, multiplier: 3}
      time: {axis: days, breaks: [30, 90], weights: [1, 3, 1]}
```

The example gives cells in the zone three times the weight of other active
cells. Reports from day 30 up to but excluding day 90 receive three times
the weight of the other reports. Days are measured from the initial selected
report. To specify a factor per forecast step instead, use, for example,
`time: {axis: lead, weights: [1, 2, 3, 0]}` for a four-step forecast. Lead
numbers start at one. With either axis, a report at a break starts the next
interval. To allow for rounding, a report within one representable time
step below a day boundary also counts as reaching it. This uses the stored
clock precision. All report times must be known before forecasting.

Choose a static `init` input with the identity transform. Adding a new
channel requires preparing the data again. The region factor uses the raw
active-cell value `x` before normalization or mapping and equals
`1 + (multiplier - 1) * x`. Use finite nonnegative values, multipliers and
factors. Each case must retain positive weight on at least one cell and lead.

For each realization and field, the cell and time factors each average to
one. Cell factors weight absolute or squared errors. Relative L2 applies
their square roots to both residual and reference before taking the norms.
Time factors weight the resulting per-lead losses. Only the base training
field loss changes. The separate spatial, bounds and well losses, validation
and held-out metrics keep their definitions. Leave the default `[]` for
equal weighting. Changing the active policy requires a fresh run.

#### Optional field bounds

Use the selected simulator keyword and specify `lower`, `upper` or both in
simulator units. The switches default to false and the penalty defaults to
zero. An empty list preserves the original forecast and checkpoint contract.

For example, to penalize water saturation outside the unit interval and limit
its use in the next training step, edit [train.yaml](config/train.yaml).

```yaml
training:
  field_bounds:
    - {field: SWAT, lower: 0, upper: 1, penalty_weight: 0.1, clip_feedback: true}
```

- `penalty_weight` multiplies the mean squared distance outside the interval
  on active cells, averaged over forecast leads and realizations. Training
  reports the sum of these weighted terms as `bounds_loss`.
- `clip_feedback` limits detached predictions in the next field input.
  It preserves observed history and uses the target's training statistics.
  For log-transformed targets, feedback limits must be at least the stored
  positive log floor.
- `clip_output` limits reported field MAE and RMSE inputs and direct query
  predictions. It leaves the next state unchanged.

The base and spatial losses, completion fields and well pressure calculation
use the raw current prediction. Feedback can change later predictions. The
limits are independent for each field and do not constrain their sum.

Training settings apply only to training rollouts. Changing them requires a
fresh run. Validation for checkpoint selection remains unbounded. Standalone
evaluation uses only [evaluate.yaml](config/evaluate.yaml), where the training
penalty is unavailable. To limit reported values while keeping the original
rollout, set

```yaml
field_bounds:
  - {field: SWAT, lower: 0, upper: 1, clip_output: true}
```

Reports record enabled settings. Leave both lists empty for comparison with
the published Norne scores.

#### Optimizer and schedule

Adam applies coupled L2 decay (`training.field_weight_decay`) to trainable
field parameters outside the named `branch1` and `branch2` modules. Both
branches are exempt, including their biases. Trunk and decoder biases receive
the same decay as their weights. The well head uses `training.well_weight_decay`.
The scheduler advances once per completed training epoch from
`training.learning_rate` to `training.min_learning_rate` over the full
`training.epochs` budget. A shorter invocation keeps that schedule.
To resume a checkpoint created before these settings were available, set
both weight decays and the minimum learning rate to zero.

The [well head](config/well/temporal.yaml)
samples predicted fields at current active completions, uses the declared
controls, and applies three Fourier layers along each well's report history.
Well loss propagates into the field operator through these completion values.
The learned head supplies the reported BHP for all three feedback settings.

Use this forecast when the future well schedule and completion geometry are
known at the forecast origin. If simulator decisions change completions in
response to future conditions, replaying those changes measures performance
conditional on that geometry. Realized controls and observed responses are
used to score eligible predictions.

#### Choose the forecast windows

The Norne example uses one input report and predicts one report per field
call. For grid xDeepONet and grid MIONet with a time trunk, set the two
lengths independently. For example, to read two reports and predict three
with analytic BHP feedback, use

```bash
python train.py arch.input_window=2 arch.output_window=3 well.feedback=analytic case.run_root=./window_run
python evaluate.py case.run_root=./window_run
```

For a seed at report 0, both branches first read reports `[0, 0]` and
predict fields for `[1, 2, 3]`. The next call reads `[2, 3]`, using the
predicted states, known forcing and any enabled BHP feedback at those reports.
The initial report fills missing history. Resume requires both window lengths
to match the checkpoint.

The learned head processes every forecast report in order with its own
`well.head.history`, current controls and completions. Analytic or learned
BHP can affect the next field call through the retained input reports.
Use `arch.output_window=1` when each pressure or schedule change must
influence the very next field prediction. The temporal projection uses the
first target time to predict the block. Query decoders use each scheduled
time. Only real reports in the final block enter the losses, well calculations
and metrics.

#### Select fields from a prepared corpus

The case profile's `targets` list defines what preparation stores. Leave
`case.target_fields` at its default (`null`) to train on all of them, or set
it to an ordered list of prepared channel **names** for a particular run.
For example, use the same prepared corpus to train SWAT alone and then to
train all its fields jointly. Give each run its own directory.

```bash
python train.py well=off 'case.target_fields=[swat]' case.run_root=./swat_run
python evaluate.py case.run_root=./swat_run
python train.py case.run_root=./joint_run
```

All selections reuse the original split and train-only statistics for the
chosen channels. Only the initial selected state seeds the rollout. Each
later call consumes the model's own selected predictions. For branch inputs
that name a previous state explicitly, choose a field in the selection.

A populated learned well head needs predicted pressure and water saturation
for oil/water, plus gas saturation for oil/water/gas, for all feedback settings.
Use `well=off` for a partial state. Evaluation restores the saved field order
automatically. For training resume, use the original selection.

For a field-only run, select `well=off` and give that run its own directory.
The field corpus still includes any schedule-derived channels declared in
your case profile.

```bash
python train.py well=off case.run_root=./field_only_run
```

To train the [four-layer spatial FNO](config/model/fno3d.yaml) with learned
well responses, prepare the field and well corpora for either joint phase
configuration. Choose how well pressure enters the next forecast at training.

```bash
python train.py model=fno3d well=temporal well.feedback=analytic case.run_root=./fno_analytic
python evaluate.py case.run_root=./fno_analytic
```

Use `well.feedback=off` in a new run directory to train the same learned head
without feeding pressure back. The head reports BHP and free
rates from predicted fields at active completions. Use `model=fno3d well=off`
for a field-only run with one target or either joint phase configuration.

Select `model=fno4d` to use the space-time Fourier neural operator from xDeepONet.
Each Fourier layer acts on the three spatial axes (I, J, K) and one time axis
containing the last `arch.input_window` reports (default 2). Set the operator
depth with `arch.branch1.layers.num_fourier_layers` (default 4). Each call
predicts one scheduled report. At startup the initial report fills the
history. Each new forecast then enters the history with the forcing and
optional analytic BHP available at that report. Only the initial field comes
from observations. The Fourier time axis follows report order. The model also
receives the known next report time on the same scale as its input clock, so
it can distinguish different reporting intervals for the same field history.
The local `SpaceTimeFNO4D` interface takes channel-last input
`(batch, I, J, K, history, forcing + state)`, with reports ordered from oldest
to newest, known forcing channels first, and previous-state fields in the
declared target order. Pass exactly one scheduled next time through
`target_times`, shaped `(1,)` or `(1, 1)`. It is broadcast as a conditioning
channel across the history, using the history clock's units. The output always
has shape `(batch, I, J, K, 1, fields)`, including scalar fields. Shape checks
run eagerly and are skipped under `torch.compile`; the compiled caller must
supply the same valid input contract. Numeric and automatic spatial padding
both crop forecasts back to the original grid.

```bash
python train.py model=fno4d case.run_root=./space_time_run
python evaluate.py case.run_root=./space_time_run
```

At each report the FNO packs the known inputs, the optional producer and
injector BHP channels, and the previous field prediction, in that order.
The initial field report supplies the seed. With `mapping.mode=fixed_native`
or either fixed interpolation mode, the FNO encodes those channels together and decodes
its prediction to the original active cells before sampling well completions.
Use `mapping.mode=dense` for a native-grid run. Evaluation restores the
training choices from the selected checkpoint.

To choose the two grid inputs to xDeepONet independently, select
[the MIONet configuration](config/model/mionet.yaml). Set
`arch.branch1.inputs` and `arch.branch2.inputs` in the order each branch
should receive its channels. By default, the first branch receives all known
forcing (`forcing:*`), and the second receives the preceding field state
(`state:*`). The initial report seeds that state. Later reports use the
model's own predictions.

Use the names in your prepared case profile. For example, to give the second
branch permeability alongside its state on Norne:

```bash
python train.py model=mionet 'arch.branch2.inputs=[state:*,forcing:PERMX_log10]' case.run_root=./mionet_run
python evaluate.py case.run_root=./mionet_run
```

With analytic or learned well feedback, include both `forcing:WBHP_PRD` and
`forcing:WBHP_INJ` across the branches. The default `forcing:*` includes
both. Fixed mapping encodes the selected channels on each realization's grid.
Checkpoints record the resolved channel names and their order for evaluation
and resume.

#### Use ordered sensors with a vector-input operator

Choose [DeepONet](config/model/deeponet_sensors.yaml) for one sensor vector or
[MIONet](config/model/mionet_sensors.yaml) for two independently configured
vectors. For each branch, set `sensors.locations` to an ordered list of
zero-based IJK triplets and `inputs` to the forcing and prior-state channels
it should read. Set `arch.input_window` to the number of reports in each
sensor's history. A branch with three sensors, two reports and four channels
receives 24 values, ordered by sensor, oldest to newest report, then channel.

Use `sensors.domain=active_cells` with `mapping.mode=dense` or
`mapping.mode=direct_points`. The latter reads the active point rows by IJK
and queries only active cells. With `fixed_native`, `fixed_geometric` or
`fixed_hydraulic`, set each branch's domain to `latent_grid` and choose
locations on the encoded grid. Each location must have support in every
realization. The sensor list limits the branch inputs; the forecast is still
scored over all active cells.

For example, for a prepared case where cells `[0,0,0]` and `[1,0,0]` are
active in every realization:

```bash
python train.py model=deeponet_sensors mapping.mode=direct_points \
  'arch.branch1.sensors.locations=[[0,0,0],[1,0,0]]' arch.input_window=2 \
  case.run_root=./sensor_run
python evaluate.py case.run_root=./sensor_run
```

With `model=mionet_sensors`, also supply `arch.branch2.sensors.locations`.
The defaults send forcing to branch one and the previous prediction to branch
two. Each call forecasts one scheduled report. The initial observation fills
the history at startup; later reports use the model's own predictions and any
enabled BHP feedback. Resume and evaluation check the ordered locations,
channel order and prepared geometry against the checkpoint.

Sensor forecasts use the NoF `latest.pt`/`best.pt` checkpoint contract. Restore
the recipe configuration and prepared dataset, validate their recorded identity,
then rebuild the geometry binding before loading the adapter state. The query
coordinates and ordered sensor selectors are nonpersistent buffers rebuilt from
that geometry. A native core weight reload restores the vector operator's
parameters only; it does not restore sensor order, channel names, geometry,
normalization, causal history, optimizer state or training progress. The bound
recipe adapters do not provide a self-contained native `.mdlus` export.

#### Query additional forecast locations

With either vector-input model, branch sensors determine what the operator
reads. Use `case.query_locations` to choose where to read additional field
predictions. For example, to evaluate an existing sensor-model checkpoint at
a cell and halfway along the I axis:

```bash
python evaluate.py case.run_root=./sensor_run \
  'case.query_locations=[{name:cell,ijk:[1,0,0]},{name:midpoint,ijk:[0.5,0,0]}]'
```

Give each location a unique name and zero-based logical IJK coordinates in
the training grid's coordinate frame. The same list applies to every case.
Each case supplies its own scheduled report times. The ordered predictions
in `queries.by_case` use simulator units and follow the channel order in
`queries.fields`. An integer address contributes to `queries.field` MAE and RMSE
only when the cell is active for that realization. A fractional address or
an inactive cell has a prediction and a null reference row. A field with no
eligible references has count zero and null errors.

With fixed mapping, xDeepONet evaluates its trunk and output head at the
requested locations before the fixed map decodes the grid forecast. The full-field and
well metrics continue to use the decoded active-cell forecast, which can
differ even at the same address.
Field feedback, well inputs and the training loss use the full field.

Set the list in your case profile to check the locations during preparation
and report pooled query errors during validation. Resume with the same list
and order to keep the validation history comparable. Evaluation uses the
saved list by default; supplying a different list evaluates the same weights
on those sites. Existing prepared data and vector checkpoints can be used
without repeating preparation or training.

The bound sensor model also accepts optional `query_points` in Python. Supply
a floating tensor shaped `(Q, 3)` for shared locations or `(B, Q, 3)` for
per-case locations, with at least one query. These are normalized logical IJK
coordinates in the bound training envelope: each nonsingleton axis spans
`[0, 1]`, and a singleton axis is zero. Eager calls reject nonfinite,
out-of-envelope and malformed queries. With `query_points=None`, the model
returns the original full-field tensor. With queries, it returns
`(field, readouts)`, where `field` keeps its original geometry and `readouts`
has shape `(B, Q, 1, F)` in supplied query and prepared field-channel order.
Additional readouts preserve the full-field prediction used for wells and
feedback. In-envelope fractional, inactive or outside-current-case locations
remain prediction-only when no exact active simulator row is available.

Each completed epoch writes training and validation metrics to `epochs.jsonl`.
The lowest validation field loss selects `best.pt` for evaluation. Training also
saves `latest.pt` with the field and well weights, optimizer, scheduler, and
random state needed to continue from that epoch.

#### Train and resume on one machine

The usual `python train.py` and `python evaluate.py` commands use one device.
The default `device=auto` uses CUDA when available and otherwise uses CPU.
To use two local workers, launch the same entry points with `torchrun`. It
starts both processes and connects them on the same machine. The paths in
your case profile must be accessible to both workers.
If an offline container cannot resolve its own hostname, add
`--local-addr=127.0.0.1` before the script name to use the loopback address.

```bash
torchrun --standalone --nproc-per-node=2 train.py case.run_root=./parallel_run \
  training.epochs=300 training.stop_after_epoch=20
torchrun --standalone --nproc-per-node=2 train.py case.run_root=./parallel_run \
  training.epochs=300 training.resume=true
torchrun --standalone --nproc-per-node=2 evaluate.py case.run_root=./parallel_run
```

With two workers, automatic selection uses GPUs when NCCL and two visible GPUs
are available. Otherwise both workers use CPU. Set `device=cpu` to explicitly
use CPU, or `device=cuda` to require one GPU per worker.

The example stops after epoch 20 and resumes at epoch 21. Choose a fresh run
directory on the first launch. On restart use the same directory, prepared
inputs, training configuration, total epoch budget, device type and worker
count. The same overrides work with the single-process commands. After an
interruption, `training.resume=true` restores the last completed epoch and
reconciles its selected weights and metric log. Each worker resumes its own
random state. A run that has only `best.pt` can still be evaluated.

Each optimizer step averages gradients over the participating realizations,
one per worker, then clips the gradient and updates the weights. A final
partial batch counts each remaining realization once. BatchNorm uses local
batch statistics during training and the primary worker's running statistics
during evaluation. Held-out MAE and RMSE pool physical error sums and counts
across workers, including for uneven splits. The primary worker writes the
checkpoints and reports. You can evaluate its selected checkpoint on one
device or with multiple workers.

#### Learned BHP feedback

For a reservoir with known controls, completion locations and observed BHP at
the forecast origin, the temporal head can also supply pressure to the next
field call. Set these entries in your case profile before well preparation.

```yaml
well_feedback: learned
feedback_control_policy: declared
feedback_scaling: observed_role
feedback_fluid: null
```

Run `python preprocessing/prepare_wells.py`, then `python train.py`, with the
same case profile. Use fresh output directories for new artifacts. The
`observed_role` policy fits separate producer and injector pressure scalers
from training gauges. You can also use `completion_raster` when the deck
declares the completion cells. A well corpus prepared for analytic feedback
already contains the gauge statistics for its scaling policy.

The initial gauge seeds the rollout. At each subsequent report, the head reads
the predicted completion fields once. Its BHP in bar is detached and placed
on the producer or injector plane for the **next** field forecast. The well
loss still trains the head and the field model. Declared BHP controls supply
their scheduled target. Learned feedback supports declared rate controls
without a BHP limit; use the analytic source for rate controls that can switch
at a pressure limit. Evaluation restores the pressure source from the
checkpoint. Changing that source requires a fresh training run.

#### Analytic BHP feedback

With the default `well.feedback=analytic`, producer and injector BHP supply
two additional field inputs. The learned head supplies the reported well
responses. Evaluation restores the training setting from the checkpoint.
To train the learned head without returning BHP to the field model, select
`well.feedback=off` at training. You can reuse the prepared well corpus.
To prepare wells without material tables, set `feedback_fluid: null` and
`feedback_scaling: observed_role` in your case YAML and train with feedback off.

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
`bhp_feedback_source` identifies the pressure input used for the next field call.

The Norne feedback policy, `legacy_orat`, uses the declared oil rate for
producer history controls and a 600 bar injector cap. If your reservoir uses
declared producer surface-rate targets, injector surface rates or prescribed
BHP, review those assumptions and select `case.feedback_control_policy=declared`
when appropriate. Supply the completion topology known at the forecast origin.
The analytic solve honors explicit `COMPDAT` I/J/K ranges and
connection-selective `WELOPEN` I/J/K declarations, using the same report-edge
convention as the well controls. For changes to connection
status, use explicit well names and grid cells. Automatic connection states
and connection-number selectors require additional simulator semantics and
raise an error. Observed binding modes remain
reserved for response scoring. General reservoir-volume control requires a
separate conversion.

To train with hydraulic mapping, use the per-realization field corpus from
step 3 and the prepared wells from step 4. The head reads decoded fields
at the original completion cells. Either pressure source enters the next field
call through the same realization's encoder.

```bash
python train.py mapping.mode=fixed_hydraulic well=temporal well.feedback=analytic case.run_root=./hydraulic_run
python evaluate.py case.run_root=./hydraulic_run
```

### 7. Evaluate held-out realizations

```bash
python evaluate.py
```

Evaluation restores the mapping, phase order and well configuration from
`best.pt`. Supply the prepared inputs used for training. A model trained with `well=off`
requires only the field corpus. If `well=temporal` fell back to field-only
training because every training and validation completion set was empty,
supply the well corpus at evaluation. The evaluator checks the requested
split and reports an error if it contains completions without fitted scalers.

The evaluator writes `test_metrics.json` in your `case.run_root`, next to
the selected `best.pt`. It reports MAE, RMSE and scored counts in physical
units on the test split. Field scores exclude the seed report and inactive
cells. Well BHP is in bar and production rates are
in surface m³/day. Oil/water runs score BHP, oil and water rates. Oil/water/gas
runs also score gas rate. Missing, shut-in and prescribed responses are
excluded from the corresponding metrics. A count of zero gives a null
error. Use `split=val` to score validation instead.

The `well_ratios` section reports producer water cut (WWCT) as the fraction
of liquid production that is water, `WWPR / (WOPR + WWPR)`. Three-phase runs
also report the surface gas–oil volume ratio (WGOR), `WGPR / WOPR`. Both
constituent rates must be observed and at least one must be free. Rates must
be finite and nonnegative. The denominator must exceed 0.001 sm³/day for
both the observation and the forecast.

Each ratio reports the eligible observation count, the scored count, and how
many eligible observations had an invalid prediction. MAE and RMSE use the
scored observations. Compare models on the same well reports when coverage
differs. With wells off, `well_ratios` is empty.

## Norne test results

This three-phase forecast used 400 training, 50 validation and 50 held-out test
realizations. Field validation loss selected the model at epoch 215. Report 2
supplied the initial state. The model then forecast reports 3–63 in sequence,
feeding its own predictions into the next step. Each forecast step was scored
on 44,431 active cells per realization.

The field model used `mapping.mode=fixed_native` on the 46 × 112 × 22 logical
IJK grid. Its first branch received 17 rock, grid, time and well-schedule
channels plus producer and injector BHP feedback. Its second branch received
the previous pressure, water saturation and gas saturation. The
[temporal well head](config/well/temporal.yaml) predicted BHP and phase rates.
Analytic BHP supplied feedback for the next field step
(`well.feedback=analytic`, `well.feedback_control_policy=legacy_orat`).
The [default Norne profile](config/case/norne.yaml) configures this input
layout, fixed mapping and well coupling for user-supplied simulations.
Fresh training fits scalers to your training split. The benchmark trained on
eight devices. The Norne training defaults match its Adam settings, with
`1e-4` field weight decay outside the two branches, zero well-head decay,
and a 300-epoch cosine schedule from `1e-3` to `1e-6`. Validation field loss
selects the epoch for each new run.

| Field | Unit | Scored values | MAE | RMSE |
| --- | --- | ---: | ---: | ---: |
| Pressure | bar | 135,514,550 | 0.466297 | 0.822295 |
| Water saturation (SWAT) | fraction | 135,514,550 | 0.00308346 | 0.00922263 |
| Gas saturation (SGAS) | fraction | 135,514,550 | 0.00257881 | 0.01171422 |

Mean absolute error (MAE) and root mean squared error (RMSE) are pooled over
the scored values. For wells, each response has its own eligibility mask.
This benchmark used declared controls to exclude prescribed responses. The
BHP row includes producing and injecting wells with observed BHP strictly
above 1 bar. The production-rate rows cover producers. For newly prepared
simulations, eligibility uses both declared and realized controls and accepts
positive observed BHP. These rules can give different scored counts.

| Well response | Unit | Scored values | MAE | RMSE |
| --- | --- | ---: | ---: | ---: |
| Bottomhole pressure (BHP) | bar | 52,300 | 1.60422 | 2.44172 |
| Oil production rate (WOPR) | sm³/day | 25,800 | 46.9390 | 88.4775 |
| Water production rate (WWPR) | sm³/day | 34,700 | 21.7174 | 89.8957 |
| Gas production rate (WGPR) | sm³/day | 34,700 | 6,608.31 | 16,572.38 |
| Water cut (WWCT) | fraction | 25,800 | 0.0138929 | 0.0509855 |
| Gas–oil ratio (WGOR) | sm³/sm³ | 25,799 | 53.4853 | 475.0830 |

Water cut and gas–oil ratio are supplemental measures derived from the
predicted phase rates. Water cut divides water rate by total liquid rate.
Gas–oil ratio divides gas rate by oil rate. The scored counts reflect the
usable observations for each ratio. In the table, sm³ denotes a standard cubic metre.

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

By default, preparation verifies that all realizations share the same active
cells, coordinates and connection endpoints. With
`representation.geometry_policy=per_realization`, each case carries its own
static grid. Its active set and connections can differ from those of another
case. The well pipeline joins each completion's simulator IJK to that
realization's active-cell row at each report. A restart completion on an
inactive cell is an input error. A case with no wells still contributes its
active cells to the field metrics.

The fixed mappings use a common logical IJK frame so removing boundary cells
does not move the other cells on the operator grid. Its default extents are
the per-axis maxima of native dimensions in the training split. If you know
a larger logical domain is required, set `mapping.logical_shape=[nx,ny,nz]`
when training. `mapping.latent_shape` selects interpolation resolution for
the geometric and hydraulic modes. Dense mapping supports different active masks
on grids with identical native dimensions. Each grid stays fixed during its
forecast. Use a consistent IJK convention across simulations. Evaluation checks
that each case belongs to the prepared corpus recorded in the checkpoint.
For hydraulic mapping, choose `representation.mapping.property_policy=per_realization`.
Supply unformatted, single-grid, single-porosity METRIC simulator outputs
with pore volume and measured transmissibility for every active face.
Non-neighbor connections require paired endpoint and transmissibility records.
Closed connections have a measured value of zero. Identical property arrays
share one stored artifact. Hydraulic forecasts bind their realization's properties
before the first step. The operator builds transfer weights on demand and
reuses them across forecast steps. A bounded cache lets realizations with
identical geometry and properties reuse weights within a process. With
`fixed_geometric`, per-realization geometry uses each case's own pore
volumes. Shared geometry uses the training reference's pore volumes.

To name a particular training reference for shared geometry, choose
`representation.mapping.property_policy=reference_case` and
`representation.mapping.reference_case=<training_case_id>`.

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
