# Datasets and data-pipeline invariants

Raw data lives at `../../datasets/<name>/RUN_*/pflotran.h5` relative to the **repo root**; settings use that relative path. No in-repo `datasets/` checkout is needed. `run_configuration.dataset` = folder name.

| Dataset | Configs | Phys include (`settings/`) | Notes |
|---------|---------|----------------------------|-------|
| `seasonal` (legacy PFLOTRAN) | `seasonal.yaml`, `seasonal_hopt.yaml`, smoke `test-seasonal.yaml` | `physical_parameters-seasonal-10_6C.yaml` (ambient **10.6 °C**) | prediction snapshot ~27.5 y in `pflotran.h5`; Material IDs already mark heat-pump cells, do not filter inject/extract in shared loaders |
| `steady-state-large` (ex old/varyK) | `steady-state-large.yaml`, smoke `test-steady-state-large.yaml` | `physical_parameters-steady-state.yaml` (10.6 °C, spread 5.0) | 2560² / 100 HPs: full stage2/3 needs CUDA |
| `steady-state-small` (ex "correct") | `steady-state-small.yaml` | `physical_parameters-steady-state.yaml` | |
| `step-1-single-heat-plume` (DaRUS) | `step-1-single-heat-plume.yaml` | `physical_parameters-seasonal-10_0C.yaml` (ambient **10.0 °C**, spread **5.0015006**) | duration **10.0 y**; injection series 10×73 + wrap; flow scale **0.0005**; Material ID = injection wells only |
| `full_dataset` (DaRUS step-3) | `full_dataset.yaml`, `test-full_dataset.yaml` | same 10.0 °C include | YAML `datapoints` are **0-based indices into sorted `RUN_*`**, not Sim IDs |

## Invariants (don't break)

- Injection-only filtering happens **only in the converter** (`pt_lgcnn/tools/convert_npz_dataset.py`). Do not change Material ID binarization in `pt_lgcnn/data/raw_loading.py`.
- DaRUS conventions (verified 2026-11-02, see the converter docstring): injection wells have a **negative** rate (converters before 2026-11-02 took the positive = extraction wells); flow is div(K b ∇h) = Q with per-well rate = max rate × normalized series; stored velocities are **cell size × (−K∇h)** and the DaRUS heat transport matches those, hence the `Darcy velocity scale [-]` attribute. Extraction wells and rates go into `Well Max Rate [m^3/s]`, never into Material ID.
- `get_time_prediction` picks the **largest non-zero** HDF5 time group.
- The GPU selection (`select_gpu`) runs inside `main()` only, never on a unittest import.
- `general_configuration.datapoints` (one split for all stages) holds explicit index lists; there is no automatic train/val/test split. A train index in validation or test is a config error (validation = test is allowed, the smoke configs use it). Stages process only the split datapoints: `train` / `hopt` / `finetune` train + val (every stage), `test` only the test split.

## Commands

```bash
.venv/bin/python -m pt_lgcnn.tools.convert_npz_dataset --src … --out … --clean      # DaRUS NPZ → RUN_*/pflotran.h5
.venv/bin/python -m pt_lgcnn.tools.injection_series_to_yaml --temp … --flow … --year auto
.venv/bin/python -m pt_lgcnn.tools.converter <vampireman_dataset> <out_dir>          # VampireMan → pipeline layout
```
