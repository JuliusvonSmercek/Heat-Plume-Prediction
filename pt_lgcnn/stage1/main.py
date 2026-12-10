"""
Stage1: velocity with the injecting wells for the datapoints of the split, by ``velocity_source``:

- ``solver`` (modes train / test): Darcy solve from the permeability and the initial pressure; every heat-pump cell
  injects ``physical_parameters.injection_rate_m3_per_s`` at the prediction time, or, for datasets with per-well
  rates (DaRUS), every well its own maximum rate scaled by that series (see `darcy`).
- ``cnn`` (modes train / test / hopt): the U-Net ``p, k, i -> x, y`` (the former stage1), trained on the train
  split; the velocities are its predictions.
- ``truth``: nothing to do (stage2 / stage3 read the PFLOTRAN velocities).

``train`` / ``hopt`` cover train + val, ``test`` only the test split.

Outputs under results/<run>/stage1/<method>/ (solver and cnn side by side):
- velocity/RUN_<i>.pt: (2, H, W) float32 [x, y] in m/year, read by stage2 / stage3
- RUN_<i>/velocity_{x,y}_{solved,true}.npy/.yaml + velocity_{x,y}_error.yaml: plot specs vs PFLOTRAN
- solver: measurements.yaml, cnn: velocity_measurements.yaml: MAE / RMSE / max |error| vs PFLOTRAN per run and
  component, plus the mean over the runs
- cnn: model.pt, info.yaml, measurements.yaml (U-Net metrics as for stage3), plots
If u, v are among the U-Net inputs, their ambient velocities are cached in results/<run>/stage1/ambient_velocity/.
"""

from pt_lgcnn.config.yaml_parser import AppConfig, PhysicalParameters
from pt_lgcnn.data.run_data import RunData, TIME_INIT, VELOCITY_KEYS, save_atomic, time_in_years, velocity_dir
from pt_lgcnn.data.transforms import NormalizeTransform
from pt_lgcnn.stage1 import darcy
from pt_lgcnn.unet.stage import load_trained_model, stage_cnn
from pt_lgcnn.utils import logging as log  # noqa: F401
from pt_lgcnn.utils.utils_args import load_yaml, save_yaml
from pt_lgcnn.visualization import write_velocity_vs_true
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def solve_datapoint(data: RunData, index: int, physical_parameters: PhysicalParameters) -> torch.Tensor:
    """(2, H, W) [x, y] Darcy velocity [m/year] of one run, with the wells injecting at the prediction time.

    The aquifer thickness is the dataset's thickness field if it has one, else the cell height of the simulation
    grid (not the RWPT ``thickness_aquifer_m``).
    """
    assert data.cell_size[0] == data.cell_size[1], f"stage1 needs square cells, got {data.cell_size}"
    series = physical_parameters.injection_rate_m3_per_s
    vx, vy = darcy.load_darcy_velocity(
        data.data_paths[index], TIME_INIT, data.dims, data.cell_size[0], data.sides, torch.device(data.device),
        injection_rate_m3_per_s=series.at(time_in_years(data.time_prediction(index))),
        max_injection_rate_m3_per_s=max(series.values.values()),
        thickness=data.cell_size[2],
    )
    return torch.stack([vx.squeeze(-1), vy.squeeze(-1)])


def _mean_metrics(per_run: dict[str, dict]) -> dict[str, dict[str, float]]:
    first = next(iter(per_run.values()))
    return {c: {m: float(np.mean([run[c][m] for run in per_run.values()])) for m in first[c]} for c in first}


def _save_and_compare(
    config: AppConfig, data: RunData, index: int, velocity: torch.Tensor, out_dir: Path, render: bool
) -> dict:
    """Save one stage1 velocity and its plot specs vs PFLOTRAN; returns the metrics."""
    phys = config.general_configuration.physical_parameters
    run = data.runs[index]
    save_atomic(velocity, out_dir / "velocity" / f"{run}.pt")
    spec_paths, metrics = write_velocity_vs_true(
        out_dir / run / "velocity",
        velocity,
        data.fields(index, list(VELOCITY_KEYS), labels=True),
        cells_size=data.cell_size.tolist(),
        ambient_temperature_C=phys.ambient_temperature_C,
        temperature_spread_C=phys.temperature_spread_C,
    )
    if render:
        from pt_lgcnn.plotting.render import render_panel

        for spec_path in spec_paths:
            render_panel(spec_path)
    log.info(f"{run} velocity vs true: MAE x {metrics['x']['mae_m_per_y']:.4g}, y {metrics['y']['mae_m_per_y']:.4g} m/y")
    return metrics


def _write_measurements(path: Path, per_run: dict[str, dict]) -> None:
    """Per-run metrics (merged into an existing file, so a test run keeps the other runs) and their mean."""
    runs = (load_yaml(path) or {}).get("runs", {}) if path.is_file() else {}
    runs.update(per_run)
    measurements = {"mean": _mean_metrics(runs), "runs": runs}
    save_yaml(measurements, path)
    mean = measurements["mean"]
    log.info(
        f"Stage1 mean velocity MAE vs true: x {mean['x']['mae_m_per_y']:.4g}, y {mean['y']['mae_m_per_y']:.4g} m/y "
        f"({path})"
    )


def run(config: AppConfig, mode: str) -> None:
    """``stage1: train | test`` (solver) or ``train | test | hopt`` (cnn)."""
    source = config.run_configuration.velocity_source
    if source == "truth":
        log.info("Stage1 skipped: velocity_source truth uses the PFLOTRAN velocities")
        return
    data = RunData.from_config(config, mode)
    indices = config.general_configuration.datapoints.for_mode(mode)
    data.check(indices)
    out_dir = velocity_dir(data.run_dir, source).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stage1_conf = config.general_configuration.stage1
    render = stage1_conf.general.visualize

    if source == "solver":
        phys = config.general_configuration.physical_parameters
        log.info(f"Stage1: Darcy velocity with the wells for {len(indices)} datapoints, fixed pressure on {data.sides}")
        per_run = {
            data.runs[i]: _save_and_compare(config, data, i, solve_datapoint(data, i, phys), out_dir, render)
            for i in tqdm(indices, desc="Solving velocities")
        }
        _write_measurements(out_dir / "measurements.yaml", per_run)
        return

    # cnn: train / test / hopt the U-Net, then predict the velocities of the split
    model_dir = stage_cnn(config, stage1_conf.as_ml_stage(), "stage1", mode, data, out_dir)
    model, inputs = load_trained_model(model_dir, "stage1", stage1_conf.model_parameters, data.device)
    norm = NormalizeTransform(load_yaml(model_dir / "info.yaml"))
    log.info(f"Stage1: U-Net velocity ({model_dir}) for {len(indices)} datapoints")
    per_run = {}
    for i in tqdm(indices, desc="Predicting velocities"):
        x = norm(data.fields(i, inputs), "Inputs")
        velocity = norm.reverse(model.infer(x.unsqueeze(0), data.device).cpu().squeeze(0), "Labels")
        per_run[data.runs[i]] = _save_and_compare(config, data, i, velocity, out_dir, render)
    _write_measurements(out_dir / "velocity_measurements.yaml", per_run)
