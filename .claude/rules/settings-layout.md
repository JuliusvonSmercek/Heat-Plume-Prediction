---
paths:
  - "settings/**"
---

# `settings/` layout and conventions

| File | Role |
|------|------|
| `seasonal.yaml` / `seasonal_hopt.yaml` | legacy PFLOTRAN seasonal (train / Optuna search) |
| `steady-state-large.yaml` / `steady-state-small.yaml` | steady-state (large = old, small = new) |
| `step-1-single-heat-plume.yaml` / `full_dataset.yaml` | DaRUS-converted sets |
| `test-*.yaml` | smoke configs used by `tests/` (1 epoch, tiny RWPT) |
| `physical_parameters-seasonal-10_{0,6}C.yaml`, `physical_parameters-steady-state.yaml` | shared physics fragments (**not** full `AppConfig` files) |
| `template.yaml` | documents every option; update it when adding/removing a config field |

Deleted legacy names (do not revive): `seasonal_pflotran-dataset*.yaml`, `seasonal_stage{1,3}-dataset.yaml`, `steady-state.yaml` (→ `-large`), `steady-state-new.yaml` (→ `-small`), `seasonal-test.yaml` / `steady-state-test.yaml` (→ `test-*`).

## Structure

```yaml
run_configuration: {run_name, dataset, seed, device, velocity_source: solver|cnn|truth, pipeline: [...]}
general_configuration:
  physical_parameters: {include: ./physical_parameters-….yaml, ...overrides}   # shared by all stages
  datapoints: {train: [...], validation: [...], test: [...]}   # one split for all stages
  stage1:
    general: {visualize: true|false, visualize_epochs: true|false}
    training / model_parameters: {...}   # U-Net p, k, i -> x, y; used only with velocity_source: cnn
  stage3:
    general: {visualize: true|false, visualize_epochs: true|false}
    training: {epochs, scheduler: ReduceLROnPlateau, init_lr, weight_decay, mode, factor, patience, early_stop_patience_multiplier, threshold, min_lr}   # only scheduler
    model_parameters: {inputs, outputs, batchsize, ...}   # U-Net (no network key any more; unknown keys rejected); hopt_parameters for mode hopt
  stage2:
    general: {visualize: true|false, samples, max_steps_per_day, ...RWPT knobs}
paths: {datasets_raw, results}   # datasets_prep was removed (rejected)
```

Pipeline modes: stage1 `train`/`test` (solver) or `train`/`test`/`hopt` (cnn); stage2 `train`/`test` (`run` was renamed to `train` on 2026-11-02 and covers train + val only); stage3 `train`/`test`/`hopt`/`finetune`; clean `results-stage{1,2,3}`.

- Every `training` field except `scheduler`/`mode` is mandatory. The old layout (`general.epochs` + `scheduler:`) is no longer accepted.
- Includes are resolved relative to the including file. Local keys override included ones.
- `visualize: false` still writes plot specs (npy + yaml); `true` also renders images.
- Validate after editing: `.venv/bin/python -c "from pt_lgcnn.config.yaml_parser import parse_config; parse_config('settings/X.yaml')"`.

## Paths

Relative to the **repo root** (the cwd of `python -m pt_lgcnn`):

```yaml
paths:
  datasets_raw: ../../datasets
  results: ./results
```

No absolute `/data/scratch/...` host paths in committed settings.
