# Heat-Plume-Prediction (PT-LGCNN)

Hybrid ML + physics pipeline predicting groundwater heat plumes. Three stages, driven by one YAML:

1. **stage1**: velocity (x, y) with the injecting wells, by `velocity_source`: `solver` = Darcy solve on the GPU from permeability + initial pressure (no learning); `cnn` = U-Net `p, k, i → x, y` (the original LGCNN stage1, restored on 2026-11-02 for reference numbers); `truth` = PFLOTRAN, no stage1.
2. **stage2**: RWPT (random-walk particle tracking) thermal prior, channel `7`, computed on GPU; no learning.
3. **stage3**: U-Net maps priors + raw channels to temperature.

User-facing docs: `README.md` (usage, outputs, visualization, timing), `generate-reproducible-number/README.md` (paper baseline). Keep them in sync with code changes.

## Hard rules

- **Git: never stage or commit** unless the user explicitly asks. No `git add`, no `git mv` / `git rm`; use plain `mv` / `rm` and report it. When reviewing, read `git diff --cached` / `git status` only.
- **Never commit** machine-local paths, API keys (`.darus_apikey`, `.pushover`), results or smoke artifacts (`results/`, `generate-reproducible-number/results/`, `tests/heatplume_*_smoke/`).
- **Long jobs (training, pipelines, the baseline runner) run in tmux**: `tmux new-session -d -s <name> '…'`. Also tee output into a log under the project, e.g. `generate-reproducible-number/logs/`. Tell the user the session name and `tmux attach -t <name>`. Don't restart running non-tmux jobs just to move them.
- **No large data in `/tmp`** or the agent scratchpad. Test runs (prep data, results, plots) go under `/data/scratch/vonsmejs/…` (e.g. a gitignored repo folder) and are deleted afterwards.
- Check `nvidia-smi` before starting GPU work. GPUs are shared; the baseline uses `cuda:1..3` by default.

## Environment and commands (repo root, venv)

```bash
.venv/bin/python -m pt_lgcnn settings/<config>.yaml            # run a pipeline (-v = debug log)
.venv/bin/python -m pt_lgcnn.plotting <dir|yaml> [--format pdf] [--dpi 300]   # (re)render plot specs
.venv/bin/python -m unittest discover -s tests -t tests    # all tests (pipeline smokes take ~7 min)
.venv/bin/python -m unittest discover -s tests -t tests -k Timer -k PlotSpec -k ConfigParse -k Unet -k Hopt   # fast subset
.venv/bin/python generate-reproducible-number/run_paper_baseline.py --dry-run   # baseline plan
```

- `-s tests -t tests` is required (tests import `helpers`). There is no pytest in the venv.
- `python -m pt_lgcnn` sets `CUDA_VISIBLE_DEVICES` to the YAML `cuda:N` right after parsing the config (`select_gpu` in `main`, before the first CUDA call); inside, the device is `cuda:0`. `timing.yaml` records the physical `cuda:N`.
- Progress bars: `TQDM_DISABLE=1` (any non-empty value disables, even `0`), `TQDM_NCOLS=80`, `TQDM_MININTERVAL=60`. Training also logs one line per epoch.

## Code map

| Path | Role |
|------|------|
| `pt_lgcnn/__main__.py` | entry: parse config, select the GPU, run the `pipeline` actions (`stageN.main.run(config, mode)`), write `config.yaml` (verbatim copy), `config_resolved.yaml`, `timing.yaml` |
| `pt_lgcnn/config/` | `yaml_parser.py`: pydantic config models (`AppConfig`); `yaml_includes.py` resolves `include:` |
| `pt_lgcnn/data/` | `run_data.py`: `RunData` reads per datapoint the raw fields + earlier stage outputs (no prepared cache), `build_info` (normalization, saved as `info.yaml` with the model); `datasets.py`: in-memory datasets (`DataPoint`, `SimulationDatasetCuts`), `init_data`, dataloaders, `dataset_type`; `raw_loading.py` (h5), `transforms.py` (min / max) |
| `pt_lgcnn/stage1/` | `main.py`: driver, Darcy solve or U-Net per split `RUN_*`, writes `stage1/{solver,cnn}/velocity/RUN_<i>.pt`, plot specs vs PFLOTRAN, measurements. `darcy.py`: Darcy solve from k + initial pressure (GPU CG, IFC-67 viscosity); with the injecting wells: stage1; without wells: channels `u`, `v`, cached in `results/<run>/stage1/ambient_velocity/` |
| `pt_lgcnn/stage2/` | `main.py`: driver (priors + plot specs per `RUN_*`), `rwpt.py`: RWPT solver |
| `pt_lgcnn/stage3/` | `main.py`: `run` = `unet.stage.stage_cnn` on the stage3 config |
| `pt_lgcnn/unet/` | shared by the stage1 cnn and stage3: `stage.py` (`stage_cnn`, Optuna hopt, `load_trained_model`), `training.py` (`prepare_data`, `build_model`: stage1 `UNet` padded, stage3 `UNetNoPad2`), `trainer.py` (`Trainer`: train loop, early stopping, metrics), `networks.py`, `model.py`, `losses.py` |
| `pt_lgcnn/visualization.py` | pipeline side of plotting: tensors → plot specs (`DataToVisualize`, `write_prior_vs_true`, …) |
| `pt_lgcnn/plotting/` | **self-contained** plotting package (numpy/yaml/matplotlib/scipy only, relative imports, no other `pt_lgcnn.*`): `spec.py`, `render.py`, `cmaps.py` |
| `pt_lgcnn/tools/` | `convert_npz_dataset.py` (DaRUS NPZ), `converter.py` (VampireMan) → `RUN_*/pflotran.h5` layout; `injection_series_to_yaml.py` |
| `pt_lgcnn/utils/` | `logging.py`, `utils_args.py` |

Restructured on 2026-11-02 (paper name **PT-LGCNN**): package `code` → `pt_lgcnn` (a Python package name cannot contain `-`; the distribution in `pyproject.toml` is `pt-lgcnn`), `streamlines/` → `stage2/`, `velocity/` + `ambient_velocity.py` → `stage1/{main,darcy}.py`, `processing/` → `unet/` (`Solver` → `Trainer`, `cnn_main` → `stage`), `preprocessing/` → `data/`, converters → `tools/`. The prior channel `7` is named `RWPT-ThermalPrior` (was `Streamline-TemperatureApproximation`; older results and their `info.yaml` keep the old name, normalization goes by index so they still load).

## Behaviour to know (current state)

- **Configs:** `general_configuration.physical_parameters` is shared by all stages (stage1 well rate, stage2 RWPT, stage3 plot colour scale; moved out of stage2 on 2026-11-02). `general_configuration.datapoints` (train / validation / test) is the one split for all stages (moved out of stage3 on 2026-11-02; a stage-level `datapoints` is rejected). stage1 has `general: {visualize, visualize_epochs}` plus, for `cnn`, `training` / `model_parameters` / `hopt_parameters` like stage3. stage3 has `general:` (`visualize`, `visualize_epochs`) and `training:` (`epochs`, `init_lr`, `scheduler: ReduceLROnPlateau`, `patience`, `threshold`, …). Stage2 has `general:` holding `visualize` plus all RWPT knobs (`samples`, `max_steps_per_day` = step ceiling per simulated day, `target_courant`, …). The only scheduler is `ReduceLROnPlateau` (StepLR was removed). `settings/template.yaml` documents every option.
- **Visualization:** plot specs (`<name>.npy` + `<name>.yaml`) are always written. `visualize: true` also renders PNGs immediately. There is no "off" option.
  - Derived panels (`data: {op: abs_diff, of: [a.npy, b.npy]}`) store no npy of their own.
  - Unknown spec keys are rejected.
  - Cutouts keep real axis coordinates.
- **Stage2 outputs per `RUN_<i>`:**
  - `thermal_prior_vs_true_{prior,true}.npy/.yaml` + `_error.yaml` (derived; MAE/RMSE/max under `meta`)
  - `RUN_<i>-RWPT-ThermalPrior.*` (one folder up, in `stage2/`)
  - The RWPT stage plots (`rwpt/`, multi-panel `*.figure.yaml`) were removed on 2026-11-02, together with LIC and the ConvLSTM / RNN sequence path.
- **Modes:** every stage takes `train` / `test`; U-Net stages (stage3, stage1 with `cnn`) also `hopt`, stage3 also `finetune`. Mismatches are config errors; `stage1/2: run` was renamed to `train` on 2026-11-02 (rejected with a hint). `train` / `hopt` / `finetune` process only train + val in every stage (stage2 and the stage1 solver only compute those outputs); the configs run the whole training phase first, then `stage1: test` → `stage2: test` → `stage3: test`. `test` processes **only the test split** in every stage: models + their `info.yaml` are loaded, ambient velocities, stage1 velocities and stage2 priors are recomputed; measurements files are merged (only the test entries change).
- **No `datasets_prep`** (removed on 2026-11-02, also `paths.datasets_prep` and `clean: data_prep`). Per run: `stage1/ambient_velocity/`, `stage1/{solver,cnn}/` (side by side; `clean: results-stage1` removes only the current method), `stage2/priors/RUN_<i>.pt` (normalized prior 7), `stage3/` (model). Normalization stats: min/max over train + val (since 2026-11-02; before: all runs), x/y always from the PFLOTRAN velocities, prior 7 unnormalized.
- **Cleanup 2026-11-02 (behaviour):** RWPT is one solve on the full grid + clamp into the injection band; its per-step kernel is `torch.compile` (was `torch.jit.script`, deprecated), branch-free with masks instead of boolean indexing, ~2× faster, first call per process compiles ~15 s (the multi-resolution acceptance iteration and its `stage2.general` knobs were removed; it never ran with the defaults). The RWPT cell size is the dataset grid's (`grid_of`); `physical_parameters.resolution_m` was removed (full_dataset now uses 1.951 m instead of the step-1 include's 1.996 m). The stage1 `UNet` honours `activation`, `stride`, `dilation`, `repeat_inner` (`ReLU` + `repeat_inner: true` = the original stage1, set in all configs). `info.yaml` holds only min / max (no Welford mean / std). No fixed `manual_seed(0)` in training and no Ctrl-C prompt. Dataset type (colour scale) comes from the injection temperatures (`dataset_type`). Removed keys (`resolution_m`, `thickness_field_scale`, acceptance knobs, `network`) are rejected.
- **Metrics (U-Nets):** at the end of training, `measurements.yaml` is computed from the **best-epoch** weights (deep-copied state) on **full fields** for train/val (batch size 1); the following `stageX: test` adds the test entry (merged). Runs before 2026-10-16 saved last-epoch weights instead.
- **Best epoch / early stopping:** an epoch counts as better if `val_loss < best * (1 - training.threshold)` (same relative rule as `ReduceLROnPlateau`). Early stopping comes after `patience × early_stop_patience_multiplier` epochs without improvement; `weight_decay` is also a `training` field. Before 2026-10-16 the rule was a fixed `best - 1e-6`, which is too coarse for stage3 losses (~1e-6).
- **Timing:** each `python -m pt_lgcnn` writes `results/<run>/timing.yaml`: run meta, `stages_s` (seconds per pipeline action, measured in `main` incl. loading and plot specs) and `total_s`. The hierarchical TIMER (`pt_lgcnn/utils/timing.py`) was removed on 2026-11-02. It is overwritten by the next call into the same `run_name`.
- **Velocity source** (`run_configuration.velocity_source`): `solver` / `cnn` = stage2 and stage3 read `results/<run>/stage1/<source>/velocity/` (run stage1 first), `truth` = PFLOTRAN velocities (no stage1). Replaced `use_velocity_model`.
- **Stage1 outputs** (in `stage1/solver/` or `stage1/cnn/`): `velocity/RUN_<i>.pt` ((2, H, W) [x, y] m/y), `RUN_<i>/velocity_{x,y}_{solved,true}` + `_error.yaml` plot specs, solver `measurements.yaml` / cnn `velocity_measurements.yaml` (MAE/RMSE/max per run and component + mean); cnn also `model.pt`, `info.yaml`, `measurements.yaml` (U-Net metrics). The well source uses the grid cell height (`grid_of`), not the RWPT `thickness_aquifer_m`. DaRUS runs (converted since 2026-11-02) carry optional t=0 fields `Well Max Rate [m^3/s]` (per well, + injection / − extraction), `Aquifer Thickness [m]` and the attribute `Darcy velocity scale [-]`: stage1 then solves div(k b/μ ∇p) = Q with per-well rates (max rate × config rate series / its max) and multiplies by the scale; stage2 scales each well's RWPT rate the same way and uses the thickness field for the cell volume (the empirical `thickness_field_scale` (0.7) was removed on 2026-11-02: no consistent gain on the test runs). PFLOTRAN datasets have none of these and are unchanged.
- **Data location:** raw data at `../../datasets` relative to the repo root. `run_configuration.dataset` must equal the folder name.

Topic rules in `.claude/rules/`: datasets (always), settings layout (`settings/**`), paper baseline (`generate-reproducible-number/**`).
