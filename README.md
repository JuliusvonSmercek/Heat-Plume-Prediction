# PT-LGCNN: Time-aware ML-Based Modeling of Heat Flow around Groundwater Heat Pumps

## Abstract

This project introduces a hybrid machine learning and physics-based approach to model heat plumes in groundwater systems. Building upon the **LGCNN** architecture, we extend the methodology to account for time-dependent (seasonal) factors and a particle-tracking (RWPT) thermal prior: **PT-LGCNN**. The method combines explicit numerical solvers for the groundwater flow and the global heat transport with a Convolutional Neural Network (CNN) for the final temperature field.


## Methodology

The pipeline has three ordered stages that together predict the temperature field $T(\mathbf{x})$. Configured via YAML, a single run can execute any subset of these stages.

### 1. Velocity
Stage1 gives the velocity with the injecting wells, by `run_configuration.velocity_source`:
- `solver`: steady Darcy flow $\nabla\cdot(k/\mu\,\nabla p) = q$ solved on the GPU (no learning). The initial
  pressure gives the boundary pressure, and every heat-pump cell injects `injection_rate_m3_per_s` at the prediction time.
- `cnn`: a U-Net (inputs `p, k, i` → outputs `x, y`, the original LGCNN stage1), trained on the train split.
  Optional inputs `u`, `v` are the ambient velocity: the same Darcy solver without wells.
- `truth`: the PFLOTRAN velocities (no stage1 needed).

Outputs: X-velocity, Y-velocity, plus their error against PFLOTRAN. Stage2 and stage3 use the velocities of `velocity_source`.

### 2. RWPT Thermal Prior
RWPT thermal prior (not a full PFLOTRAN run): particles advected and dispersed in the velocity field, each well a fixed-flux heat source; the result is clamped into the band between the ambient and the injection temperatures.

| Channel | Name | Description |
|---------|------|-------------|
| `7` | RWPT | GPU-computed thermal plume |

- inputs: X-velocity, Y-velocity, heat-pump positions
- outputs: 1 tensor (channel `7`)

### 3. Temperature Regression
A U-Net maps physical priors (and selected raw channels) to $T(\mathbf{x})$.


## Installation

### Prerequisites
* Python >=3.12
* NVIDIA GPU + CUDA recommended for stage 2. CPU works for install and light runs; set `run_configuration.device` to `cpu` in the YAML if needed.

### Setup
```sh
# HPC (optional): module load python/3.12.9
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Dataset Setup
~76 GB from DaRUS; expect hours depending on network. If the dataset is still private, put the API key in `.darus_apikey` at the **repo root**. Submodule deps are only in `darus_data_download/requirements.txt`. Re-running `get_data.py` will continue the download.

```sh
git submodule update --init --recursive --force
cd darus_data_download
pip install -r requirements.txt
python scripts/get_data.py
unzip scripts/data/datasets-100-heat-pumps-synthetic-permeability-fields-simulation-raw-3-1-data-points/random_perm_3dp.zip
mkdir -p ../datasets ../results
mv dataset_giant_100hp_varyK ../datasets/
mv scripts/data/student-thesis-on-transient-adaptation-of-lgcnn/datasets/* ../datasets/
mv scripts/data/student-thesis-on-transient-adaptation-of-lgcnn/probabilistic-lgcnn/results/* ../results/
cd ..
```

Where the configs look for data (`paths:` block of every YAML, relative to the repo root):

| Key | Default | Content |
|-----|---------|---------|
| `paths.datasets_raw` | `../../datasets` | raw datasets, one folder per `run_configuration.dataset` (e.g. `seasonal`, `steady-state-large`, `steady-state-small`) |
| `paths.results` | `./results` | per run: velocities, priors, models, metrics, plots, timing |

Either move the downloaded datasets to `../../datasets/<name>` or point `paths.datasets_raw` at them; the folder name must match `run_configuration.dataset`.


## Usage

### Running a pipeline

Everything is driven by one YAML file and one entry point (run from the repo root):

```bash
python -m pt_lgcnn settings/seasonal.yaml        # add -v for debug logging
```

`run_configuration.pipeline` is an ordered list of actions; each runs in the listed order:

| Action | Modes | What it does |
|--------|-------|--------------|
| `clean` | `results-stage1`, `results-stage2`, `results-stage3` | delete a stage's results (`results-stage1`: only `stage1/<velocity_source>/`) |
| `stage1` | solver: `train`, `test`; cnn: `train`, `test`, `hopt` | velocity with the injecting wells (Darcy solve or U-Net) |
| `stage2` | `train`, `test` | RWPT thermal prior, with the velocities from `velocity_source` |
| `stage3` | `train`, `test`, `finetune`, `hopt` | temperature U-Net |

`general_configuration.datapoints` (train / validation / test, 0-based indices into the sorted `RUN_*` folders) is the
split for all stages. `train` / `hopt` / `finetune` process only train + validation in every stage, also in the stages
without learning (stage2, the stage1 solver: `train` only computes the outputs of train + val): the U-Net normalization
(min / max) comes from train + validation and the test split is never read. The test split follows after the whole
training phase: `stage1: test` → `stage2: test` → `stage3: test`. `test` processes **only the test datapoints** in
every stage: the U-Nets are loaded (`stage1/cnn/model.pt`, `stage3/model.pt`) and normalize with their saved
`info.yaml`, while ambient velocities, stage1 velocities and stage2 priors of the test datapoints are recomputed, so a
test run measures the full inference. `finetune` loads `stage3/model.pt`; `hopt` runs an Optuna search over `hopt_parameters`.
There is no prepared dataset cache: every stage reads the raw data and the outputs of the earlier stages in `results/<run_name>/`.

```yaml
run_configuration:
  run_name: seasonal            # → results/seasonal/
  dataset: seasonal             # → <datasets_raw>/seasonal/
  device: cuda:0                # or cpu
  velocity_source: solver       # stage2/3 velocities: solver / cnn (stage1) or truth (PFLOTRAN)
  pipeline:
    - stage1: train             # train + val (solver: Darcy solve, cnn: U-Net)
    - stage2: train
    - stage3: train
    - stage1: test              # only the test datapoints
    - stage2: test
    - stage3: test
```

Every option is documented in [`settings/template.yaml`](settings/template.yaml).

Progress bars (tqdm) can be tuned with environment variables, which is useful in tmux or when piping into a log file. U-Net training (stage1 cnn, stage3) also logs one line per epoch (losses, learning rate, duration), so nothing is lost without bars:

```bash
TQDM_DISABLE=1 python -m pt_lgcnn settings/seasonal.yaml     # no bars
TQDM_NCOLS=80 python -m pt_lgcnn settings/seasonal.yaml      # fixed width instead of following the terminal
TQDM_MININTERVAL=60 python -m pt_lgcnn settings/seasonal.yaml  # redraw at most once a minute
```

Note: tqdm treats *any* non-empty `TQDM_DISABLE` (also `0` or `false`) as "disable"; unset it to get the bars back.

### Provided configs

| Config | Dataset |
|--------|---------|
| `settings/seasonal.yaml`, `settings/seasonal_hopt.yaml` | legacy PFLOTRAN `seasonal` (ambient 10.6 °C) |
| `settings/steady-state-large.yaml`, `settings/steady-state-small.yaml` | steady-state `steady-state-large` / `steady-state-small` |
| `settings/step-1-single-heat-plume.yaml`, `settings/full_dataset.yaml` | DaRUS-converted datasets (ambient 10.0 °C) |
| `settings/test-*.yaml` | tiny smoke versions (1 epoch) used by the tests |
| `settings/physical_parameters-*.yaml` | shared physical parameters, pulled into `general_configuration.physical_parameters` (used by all stages) via `include:` |

### Outputs

```
results/<run_name>/
  config.yaml              # copy of the config of the last call
  config_resolved.yaml     # the same with includes and defaults resolved
  log_<timestamp>.txt
  timing.yaml              # timing of the last call (see Timing)
  stage1/
    ambient_velocity/RUN_<i>.pt                           # ambient [u, v] (no wells), only for U-Net inputs u, v; reused (recomputed in test)
    solver/ and cnn/                                      # one folder per method, kept side by side:
      velocity/RUN_<i>.pt                                 #   [x, y] velocity in m/y, read by stage2 / stage3
      RUN_<i>/velocity_{x,y}_{solved,true}.*              #   plot specs (+ .png if visualize)
      RUN_<i>/velocity_{x,y}_error.yaml (+ .png)          #   |solved - true|; MAE / RMSE / max under meta
    solver/measurements.yaml     # MAE / RMSE / max error vs PFLOTRAN per run and component, plus the mean
    cnn/velocity_measurements.yaml                        # the same for the U-Net velocities
    cnn/model.pt, info.yaml, measurements.yaml, ...       # U-Net (as stage3)
  stage3/
    model.pt, info.yaml, model_structure.txt
    measurements.yaml      # MSE/MAE/Huber/L∞/PAT/SSIM: train/val from train, test from stage3: test (+ training time)
    events.out.tfevents.*  # TensorBoard: tensorboard --logdir results/<run_name>
    val_0_input_*, val_0_output_*_out / *_error, test_*   # plot specs (+ .png if visualize)
  stage2/
    priors/RUN_<i>.pt                                     # normalized thermal prior (channel 7), read by stage3
    RUN_<i>-RWPT-ThermalPrior.*         # thermal prior plot spec (+ .png if visualize)
    RUN_<i>/thermal_prior_vs_true_{prior,true}.*          # prior / truth in °C: plot specs (+ .png if visualize)
    RUN_<i>/thermal_prior_vs_true_error.yaml (+ .png)     # |prior - true| computed from the two npy; MAE / RMSE / max under meta
```

### Visualization

Every plot is written as plot data: `<name>.npy` (raw values) + `<name>.yaml` (how to draw it).
Each stage's `visualize` setting decides whether the images are rendered as well:

| Value | Output |
|-------|--------|
| `false` | plot specs only (`.npy` + `.yaml`) |
| `true` | plot specs + rendered images (`.png`) |

```yaml
general_configuration:
  stage1:
    general:
      visualize: true
  stage2:
    general:                    # stage2 settings: visualize + RWPT parameters (samples, max_steps_per_day, ...)
      visualize: false
```

Plotting lives in the self-contained package [`pt_lgcnn/plotting/`](pt_lgcnn/plotting) (numpy, yaml, matplotlib, scipy only — the folder can be copied elsewhere). Render or re-render specs at any time, e.g. after `visualize: false`:

```bash
python -m pt_lgcnn.plotting results/<run_name>/stage2                 # all specs in a folder (recursive); prints a count
python -m pt_lgcnn.plotting results/<run_name>/stage3/val_0_output_Temperature\ [C]_out.yaml --format pdf --dpi 300
```

To restyle a figure, edit its yaml and render again. A spec looks like this (shortened):

```yaml
data: RUN_0-RWPT-ThermalPrior.npy
kind: panel
colormap: {name: jp_temperature_upperlinear, vmin: 10.6, vmax: 15.6, colorbar: true, ...}
axes: {show: true, show_labels: false, xlabel: y [m], ylabel: x [m], extent: [0, 320, 1280, 0], ...}
cutout: {enabled: false, rows: [100, 400], cols: [100, 400]}
display: {interpolation: nearest, marker_dilation_px: 0}
output: {format: png, dpi: 160, figsize: [8.4, 6.5], bbox_inches: tight}
```

A panel can also be derived from other panels' data instead of storing its own npy, e.g. the prior-vs-truth error panel:

```yaml
data: {op: abs_diff, of: [thermal_prior_vs_true_prior.npy, thermal_prior_vs_true_true.npy]}   # ops: abs_diff, diff
```

Unknown keys are rejected, so typos fail loudly.

### Timing

Every `python -m pt_lgcnn` call writes `results/<run_name>/timing.yaml` (also when the run fails or is interrupted): the
run context (host, GPU, pipeline) and the wall clock per pipeline stage, measured in `main` around each action (so
including data loading, plot specs and rendering), plus the total of the call:

```yaml
velocity_source: solver
pipeline: ['stage1: train', 'stage2: train', 'stage3: train', 'stage1: test', 'stage2: test', 'stage3: test']
stages_s:
  stage1_train: 28.1
  stage2_train: 210.4
  stage3_train: 16395.3
  stage1_test: 6.2
  stage2_test: 41.3
  stage3_test: 9.8
total_s: 16697.4
```

The `*_test` stages are the inference time of the test datapoints (a separate test-only call gives the same).
The file is overwritten by the next call, so copy it if you run several configs into the same `run_name`.
U-Net metrics (`measurements.yaml`) still record `training_time` and the best epoch.

### Reproducing the paper numbers

[`generate-reproducible-number/`](generate-reproducible-number/README.md) trains and evaluates all paper cases at three RWPT budgets on several GPUs, keeps each stage's `timing.yaml`, and collects metrics plus a timing overview into `paper_numbers.yaml`.

### Tests

```sh
python -m unittest discover -s tests -t tests
```

Covers config parsing, plot specs and rendering, the timing report, the Darcy solver and stage1 (solver and U-Net, test mode) on a synthetic dataset, stage2 APIs / tiny RWPT, U-Net train+infer, hyperparameter search, and minimal seasonal / steady-state pipelines via `settings/test-seasonal.yaml` and `settings/test-steady-state-large.yaml`. The seasonal smoke test runs stage2→3 with the PFLOTRAN velocities on CPU, then a test run; the steady-state smoke test runs stage1→2→3 with the solved velocities and is skipped without CUDA. Pipeline tests are skipped if the raw datasets are missing under `datasets_raw`; they take several minutes.

### Data conversion

Upstream data come from [VampireMan](https://github.com/JuliaPelzer/VampireMan) (PFLOTRAN). To convert a VampireMan dataset into this pipeline's layout:

```bash
python -m pt_lgcnn.tools.converter [path_to_vampireman_dataset] [path_to_save_dataset]
```

DaRUS NPZ datasets (`step-1-single-heat-plume`, `full_dataset`) are converted with `python -m pt_lgcnn.tools.convert_npz_dataset` (see its docstring). Besides the PFLOTRAN-style fields, the converted runs store each well's maximum rate (injection +, extraction −), the aquifer thickness and a velocity scale at t = 0; stage1 and stage2 use them when present.


## Acknowledgements

This project is based on the research from [Heat-Plume-Prediction](https://github.com/JuliaPelzer/Heat-Plume-Prediction) and utilizes the [VampireMan](https://github.com/JuliaPelzer/VampireMan) data generation tool.
