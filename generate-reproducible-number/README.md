# Generate reproducible paper numbers

Runs the PT-LGCNN paper cases at three RWPT budgets (`rwpt-default`: all 12 runs; `rwpt-high-res`, `rwpt-low-res`: only the 4 `true_vel` runs) and writes metrics, plot specs and timing under `results/`.

Datasets: `seasonal`, `steady-state-large` (formerly old/varyK), `steady-state-small` (formerly correct) and `full_dataset` (DaRUS, 2560², 10 y, 86–2292 wells per run). `full_dataset` uses the same samples per well as the other datasets (40k / 100k / 10k, default / high-res / low-res), so its RWPT takes much longer (~56× the wells per run), and `skip_per_dir: 32` (2560² fields).

Each dataset has up to three runs, differing in the velocities used by stage2 and stage3 (`velocity_source`):

| Run | `velocity_source` | Velocities |
|-----|-------------------|------------|
| `<dataset>-solver_vel` | `solver` | stage1: Darcy flow with the injecting wells, solved per datapoint on the GPU |
| `<dataset>-cnn_vel` | `cnn` | stage1: U-Net `p, k, i → x, y` (the former `pred_vel` runs, reference numbers) |
| `<dataset>-true_vel` | `truth` | PFLOTRAN velocities (no stage1) |

Older results of the U-Net runs (`pred_vel`) are kept in `results_old/`.
All stages use the split `general_configuration.datapoints` (train / validation / test).

## Layout

```
config/rwpt-high-res/       # 100k samples, max_steps_per_day 1.0 (≈10k steps), Courant 1
config/rwpt-default/        # 40k samples, max_steps_per_day 0.4 (≈4k steps), Courant 1
config/rwpt-low-res/        # 10k samples, max_steps_per_day 0.4 (≈4k steps), target_courant: 2
results/<variant>/<run>/{stage1,stage2,stage3,timing/,timings.yaml}
```

One YAML per run (`config/<variant>/<run>.yaml`). The variants differ only in the RWPT settings (`stage2.general`). The runner sets the pipeline and device per call.
There is no prepared dataset: stage1 keeps its velocities (`stage1/{solver,cnn}/velocity/`, ambient velocity cache `stage1/ambient_velocity/`) and the U-Net, stage2 its priors (`stage2/priors/`), stage3 its model.

## Run

From the repo root (prefer **tmux**):

```bash
tmux new-session -d -s paper-baseline \
  'cd /path/to/Heat-Plume-Prediction && .venv/bin/python generate-reproducible-number/run_paper_baseline.py; echo DONE; exec bash'
```

| Flag | Effect |
|------|--------|
| `--dry-run` | Print planned stages only |
| `--only name1,name2` | Subset of runs, run in the given order (default: cnn, solver, then true runs) |
| `--variants rwpt-default,rwpt-low-res` | Subset of variants, run in the given order |
| `--gpus 1,2` | GPUs to use, one job per GPU at a time (default: `GPUS` in the script) |
| `--stage1-epochs N`, `--stage3-epochs N` | Override stage1 (cnn_vel U-Net) / stage3 `training.epochs` of every config (the YAMLs stay at 100) |
| `--stage1-only` | Run only stage1 (Darcy solve for `solver_vel`, U-Net training for `cnn_vel`; `true_vel` runs are skipped). Continue with `--from-stage2` |
| `--from-stage2` | Reuse the existing stage1 output; rerun stage2 → stage3 |
| `--from-stage3` | Reuse existing stage1/stage2 output; rerun stage3 training only (needs `timing/stage2.yaml`, i.e. a finished stage2) |

| `--progress-bars` | Show tqdm bars (default: off, one log line per epoch) |
| `--no-notify` | Do not send Pushover notifications |

`timings.yaml` keeps the `wall_s` / `render_s` of stages from earlier calls (e.g. `stage1` before `--from-stage2`); each call's `timing.yaml` stays in `timing/<call>.yaml`.

### Notifications

At the start, after every stage and after every run, the runner prints a one-line `NOTIFY …` message with the
estimated remaining time and finish time, e.g.
`default/seasonal-solver_vel stage3_train ✓ 6h 20m · rest ~2d 6h (Fri 14:00)`.
If `.pushover` in the repo root (gitignored) holds a Pushover URL, the message is also sent there:

```
https://api.pushover.net/1/messages.json?token=<app token>&user=<user key>
```

The query parameters are posted as form fields together with `title` and `message`. The estimate uses the stage
durations measured so far in this invocation (same dataset; stage2 also same variant) and rough defaults
(`baseline_progress.py`) until then, divided by the number of GPUs.

## Skip / resume

- `stage3/measurements.yaml` and `timings.yaml` present → skip
- **Trained models** present (`stage3/model.pt`, cnn_vel also `stage1/cnn/model.pt`), but not complete → test run in one call: `stage1: test` (not for true_vel) → `stage2: test` → `stage3: test`, only the test datapoints (models loaded, velocities and priors recomputed, U-Nets at batch size 1 on full fields), timed as `test`
- Otherwise (no `results/<variant>/<run>/`, or a training that was interrupted before `stage3/model.pt`) → from scratch: training phase on train + val (`stage1: train` unless true_vel → `stage2: train` → `stage3: train`, one call each, each cleaning its stage first), then the test run above

`stage3/measurements.yaml` holds the metrics of the best-epoch model on the full train/val fields (batch size 1) from training and the `test` entry from the test run that follows the training phase (training never reads the test split; normalization from train + val). `stage1/solver/measurements.yaml` and `stage1/cnn/velocity_measurements.yaml` hold the error of the stage1 velocity against PFLOTRAN per run and its mean; `stage1/cnn/measurements.yaml` the U-Net metrics as for stage3.
Results produced before the 2026-11-02 layout change (`stage1/velocity/`, `data_prep/`) can be collected; a test run of solver_vel / true_vel ones works (it only needs `stage3/model.pt` + `info.yaml` and recomputes the rest), old `pred_vel` folders cannot be test-run.

## Visualization

The runner uses `visualize` / `visualize_epochs` as set in the config YAMLs. Plot data is always written as
`<name>.npy` + `<name>.yaml`.

- `visualize: true`: images are rendered right away, inside the timed stage.
- `visualize: false` (the committed configs): no images during the run; the stage's specs are rendered in a separate,
  untimed call afterwards:

| After | Rendered |
|-------|----------|
| stage1 | `python -m pt_lgcnn.plotting results/<variant>/<run>/stage1` |
| stage2 | `python -m pt_lgcnn.plotting results/<variant>/<run>/stage2` |
| stage3 train | `python -m pt_lgcnn.plotting results/<variant>/<run>/stage3` |

Its duration goes to `render_s` in `timings.yaml`, not into the stage times; a rendering failure only prints a warning.
Restyle by editing a spec yaml and re-running the same command (e.g. with `--format pdf`).

The prior-vs-truth plots (`stage2/RUN_<i>/thermal_prior_vs_true_{prior,true,error}`: three separate images in °C;
MAE/RMSE in the error yaml's `meta`) are rendered with the rest of stage2.

## Timing

Every `python -m pt_lgcnn` call writes `timing.yaml`, moved to `results/<variant>/<run>/timing/<call>.yaml`
(`stage1`, `stage2`, `stage3_train`, `test`). It holds the seconds per pipeline stage measured in
`main` (`stages_s`: `stage1_train`, `stage2_train`, `stage3_train`, or `stage{1,2,3}_test`, each including
data loading and plot-spec writing) and the call's `total_s`.
`timings.yaml` keeps the per-call wall clock including process start-up (`wall_s`), the rendering time (`render_s`) and the code version (`git: {commit, dirty}`; `dirty` = uncommitted changes to tracked files).

## Collect numbers

```bash
.venv/bin/python generate-reproducible-number/collect_paper_numbers.py   # → paper_numbers.yaml
```

`timing_overview` at the top lists per variant/run the seconds per stage of the training calls (`stage1_train_s`,
`stage2_train_s`, `stage3_train_s`), of a test run (`test_stage*_test_s`, `test_total_s`) and the wall
clock. Timing files from before 2026-11-02 (with a `summary` per stage) are not read.
