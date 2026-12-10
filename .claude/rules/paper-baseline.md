---
paths:
  - "generate-reproducible-number/**"
---

# Paper baseline (`generate-reproducible-number/`)

Reproduces the PT-LGCNN cases at three RWPT budgets: all 12 runs in `rwpt-default`, only the 4 `true_vel` runs in `rwpt-high-res` / `rwpt-low-res` (their cnn_vel / solver_vel configs were removed on 2026-11-02; runner and collector skip runs without a config). Configs are committed as **one YAML per run**: `config/<variant>/<run>.yaml`. There are no separate train/test files; edit the YAMLs directly.

| Variant | RWPT budget |
|---------|-------------|
| `rwpt-high-res` | 100k samples (200k before 2026-11-02), `max_steps_per_day: 1.0` (≈10k steps over 27.5 y), Courant 1 |
| `rwpt-default` | 40k samples, `max_steps_per_day: 0.4` (≈4k steps), Courant 1 |
| `rwpt-low-res` | 10k samples, `max_steps_per_day: 0.4`, `target_courant: 2` |

Renamed on 2026-10-16: the former `rwpt-low-res` is now `rwpt-default`, and the former `rwpt-very-low-res` is now `rwpt-low-res`. All datasets use `duration_years: 27.5`, `thickness_aquifer_m: 5.0`, dispersivity 5.0 / 0.5, and the split `general_configuration.datapoints` (steady-state-large: train [0], val [1], test [2]). Exception `full_dataset` (added 2026-11-02): `duration_years: 10.0`, the data's thickness field for the RWPT cell volume (no `thickness_aquifer_m`, it is optional and only needed without a thickness field), include `physical_parameters-seasonal-10_0C.yaml`, split 11/4/2, the same `samples` as the other datasets (40k / 100k / 10k; since 2026-11-02, before 10k / 50k / 2.5k; ~836 wells per run vs 15, so its stage2 is the slowest), and `skip_per_dir: 32`.

The variants differ **only** in `stage2.general` (`samples`, `max_steps_per_day`, `target_courant`). Everything else is identical: stage3 training (100 epochs, `init_lr: 1e-3`, `skip_per_dir: 8`, `weight_decay: 0.05`, patience 5 → early stop after 10), model, datapoints, physics, and `visualize: false` / `visualize_epochs: false` everywhere (the runner renders untimed afterwards).

Runs: `{seasonal,steady-state-small,steady-state-large,full_dataset}-{cnn,solver,true}_vel` (`full_dataset-cnn_vel` added 2026-11-02), set by `velocity_source`: `cnn_vel` = `cnn` (stage1 U-Net, the former `pred_vel`, restored on 2026-11-02 for reference numbers; old results in `results_old/`), `solver_vel` = `solver` (stage1 Darcy flow with the wells), `true_vel` = `truth` (PFLOTRAN, no stage1).

Results (gitignored): `results/<variant>/<run>/{stage1,stage2,stage3,timing/<call>.yaml,timings.yaml}` (no `data_prep` since 2026-11-02; older solver_vel / true_vel results can still be test-run: the test run needs only `stage3/model.pt` + `info.yaml`). Folders like `*_old` / `*_100ep_old` are kept by the user for comparison; they are ignored by the runner and the collector.

## `run_paper_baseline.py`

| Result folder state | Action |
|---------------------|--------|
| missing, or no trained models (interrupted training) | full: training phase on train + val (`stage1: train` unless true_vel → `stage2: train` → `stage3: train`, one call each), then the test run (next row) |
| trained models (`stage3/model.pt`, cnn_vel also `stage1/cnn/model.pt`), missing `stage3/measurements.yaml` or `timings.yaml` | test-only: one call `stage1: test` (not true_vel) → `stage2: test` → `stage3: test` on the test split (U-Nets batch 1, no cutouts), timed as `test` |
| complete | skip |

- **Train / test separation (since 2026-11-02):** the training phase reads only train + val in every stage (also stage2 and the stage1 solver; also for the normalization); the test run afterwards (`timing/test.yaml`) computes stage1 velocities, stage2 priors and stage3 metrics of the test split only, so its time is the inference time.
- **The runner sets per call:** pipeline, device, and test settings (test-only mode). It **respects** `visualize` / `visualize_epochs` from the YAML.
  - `visualize: false`: after each stage, the runner renders that stage's specs with an untimed `python -m pt_lgcnn.plotting results/<variant>/<run>/<stage>`. The duration goes to `render_s` in `timings.yaml`.
  - `visualize: true`: images are rendered inside the timed stage.
- **Timing files:** each call's `timing.yaml` (`stages_s` = seconds per stage measured in main, `total_s`) is moved to `timing/<call>.yaml`; `timings.yaml` holds `wall_s` (including process start-up) and `render_s`. Paper timings come from `timing/*.yaml`, not from `wall_s`.
- **Flags:** `--variants a,b`, `--only run1,run2`, `--gpus 1` (one job per GPU at a time), `--stage1-only` (stage1 of the solver_vel / cnn_vel runs only), `--from-stage2` (reuse stage1 output), `--from-stage3` (reuse stage2 output, rerun stage3 train only), `--stage1-epochs N` / `--stage3-epochs N` (override `training.epochs` of the stage1 cnn / stage3 U-Net in every config, the YAMLs stay at 100), `--dry-run` (writes nothing, sends nothing), `--no-notify`, `--progress-bars` (default: `TQDM_DISABLE=1`, per-epoch log lines).
- **Notifications:** `baseline_progress.py` prints `NOTIFY …` lines (start, every stage, every run, end) with the remaining-time estimate and posts them to the URL in `<repo>/.pushover` (gitignored secret; never print or commit it).
- **Rerunning a complete case:** move its result folder aside first (e.g. `mv X X_old`), otherwise it is skipped.

## `collect_paper_numbers.py`

Writes `paper_numbers.yaml`: a top-level `timing_overview` per variant/run, plus metrics and `stage_timing`.
- `timing_overview`: seconds per stage of the training calls and of a test run (`test_*`); timing files from before 2026-11-02 (with a `summary`) are not read.
- Per stage it stores all `*measurements.yaml` below `stage1/` / `stage3/` and the `model.pt` paths. Pre-2026-10-16 results (now in `results_old/`) are not supported.

## Commands (repo root, in tmux)

```bash
mkdir -p generate-reproducible-number/logs
tmux new-session -d -s baseline-default \
  '.venv/bin/python generate-reproducible-number/run_paper_baseline.py --gpus 1 --variants rwpt-default 2>&1 | tee generate-reproducible-number/logs/baseline-default.log; echo DONE; exec bash'
.venv/bin/python generate-reproducible-number/run_paper_baseline.py --only seasonal-true_vel --variants rwpt-low-res --dry-run
.venv/bin/python generate-reproducible-number/collect_paper_numbers.py
```
