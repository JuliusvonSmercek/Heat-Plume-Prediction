"""
Stage2: RWPT thermal prior (channel 7) for train + val (mode train) or the test split (mode test).

Per RUN_<i> in results/<run>/stage2/: priors/RUN_<i>.pt (normalized prior, read by stage3), the prior plot spec
``RUN_<i>-RWPT-ThermalPrior.*`` and RUN_<i>/thermal_prior_vs_true_* (vs PFLOTRAN, metrics in meta).
The velocity is that of ``velocity_source`` (PFLOTRAN or the stage1 output).
"""

from pt_lgcnn.config.yaml_parser import AppConfig, PhysicalParameters, SimulationStageConfig
from pt_lgcnn.data.datasets import DatasetType, dataset_type
from pt_lgcnn.data.raw_loading import get_hp_location_raw_np
from pt_lgcnn.data.run_data import PRIOR_DIR, RunData, TIME_INIT, expand_property_names, save_atomic
from pt_lgcnn.stage1 import darcy
from pt_lgcnn.stage2.rwpt import run_rwpt_thermal_prior
from pt_lgcnn.utils import logging as log  # noqa: F401
from pt_lgcnn.visualization import visualize_prior, write_prior_vs_true
from pathlib import Path
import time

import numpy as np
import torch
from tqdm import tqdm


def process_single_datapoint(
    data: RunData,
    index: int,
    results_path: Path,
    stage2_config: SimulationStageConfig,
    phys: PhysicalParameters,
    device: torch.device,
) -> None:
    """For one datapoint: RWPT thermal prior with the velocity of ``velocity_source``, saved with its plot specs."""
    run_id = data.runs[index]
    start_time = time.time()
    cells_size = data.cell_size.tolist()

    heat_pumps = data.fields(index, ["i"])
    velocity_field = data.velocity(index)
    pos_hps_np = extract_heat_pump_positions(heat_pumps, 0)
    log.info(f"Processing {run_id}: {pos_hps_np.shape[0]} heat pumps detected.")

    heat_pump_pos = torch.from_numpy(pos_hps_np).float().to(device)
    vx_m_per_year = velocity_field[0].float().t().to(device)
    vy_m_per_year = velocity_field[1].float().t().to(device)
    dims = heat_pumps[0].shape

    # per-well rates and aquifer thickness, if the dataset stores them (DaRUS)
    well_rate, thickness = darcy.load_well_fields(data.data_paths[index], TIME_INIT, data.dims)
    rate_factors = thickness_hw = None
    if well_rate is not None:
        rows, cols = np.floor(pos_hps_np).astype(int).T
        max_rates = well_rate[rows, cols]
        assert (max_rates > 0).all(), f"{run_id}: heat-pump cells without an injection rate"
        rate_factors = torch.from_numpy(max_rates / max(phys.injection_rate_m3_per_s.values.values())).float()
    if thickness is not None:
        thickness_hw = torch.from_numpy(thickness).float()
    elif phys.thickness_aquifer_m is None:
        raise ValueError(f"{run_id} has no thickness field: set physical_parameters.thickness_aquifer_m")

    thermal_prior, thermal_prior_C = run_rwpt_thermal_prior(
        stage2_config.general,
        phys,
        heat_pump_pos.clone(),
        vx_m_per_year,
        vy_m_per_year,
        dims,
        resolution_m=float(data.cell_size[0]),
        rate_factors=rate_factors,
        thickness_hw=thickness_hw,
    )

    datasetType = dataset_type(phys)
    log.info(f"Dataset type: {datasetType.name} (injection vs ambient {phys.ambient_temperature_C} °C)")

    save_atomic(thermal_prior.detach().cpu(), data.run_dir / PRIOR_DIR / f"{run_id}.pt")
    run_visualization(
        datasetType,
        thermal_prior,
        results_path,
        run_id,
        cells_size=cells_size,
        ambient_temperature_C=phys.ambient_temperature_C,
        temperature_spread_C=phys.temperature_spread_C,
        render=stage2_config.general.visualize,
    )

    # Prior vs GT (°C): three plot specs always (prior / true npy + yaml, |error| yaml with
    # the metrics under meta); the images only if visualize.
    spec_paths, metrics = write_prior_vs_true(
        results_path / run_id / "thermal_prior_vs_true",
        thermal_prior_C,
        data.fields(index, ["t"], labels=True)[0],
        datasetType=datasetType,
        cells_size=cells_size,
        ambient_temperature_C=phys.ambient_temperature_C,
        temperature_spread_C=phys.temperature_spread_C,
    )
    log.info(
        f"{run_id} prior vs true: MAE {metrics['mae_C']:.4g} C, RMSE {metrics['rmse_C']:.4g} C, "
        f"max |error| {metrics['max_abs_C']:.4g} C ({spec_paths[-1]})"
    )
    if stage2_config.general.visualize:
        from pt_lgcnn.plotting.render import render_panel

        for spec_path in spec_paths:
            render_panel(spec_path)

    log.info(f"Finished {run_id} in {time.time() - start_time:.2f}s")


def extract_heat_pump_positions(input_tensor: torch.Tensor, channel_index: int) -> np.ndarray:
    """(N, 2) (row, col) cell centres of the heat pumps (Material ID == 1).

    ``get_hp_location_raw_np`` squeezes a single HP to shape (2,); reshape back to (2, 1) so stage2 still gets
    one origin (multi-HP (2, N) is unchanged).
    """
    locs = np.asarray(get_hp_location_raw_np(input_tensor[channel_index].detach().cpu().numpy()))
    if locs.size == 0:
        return np.zeros((0, 2), dtype=float)
    if locs.ndim == 1:
        locs = locs.reshape(2, 1)
    return locs.T.astype(float) + 0.5


def run_visualization(
    datasetType: DatasetType,
    thermal_prior: torch.Tensor,
    results_path: Path,
    run_name: str,
    *,
    cells_size: list[float] | tuple[float, ...],
    ambient_temperature_C: float,
    temperature_spread_C: float,
    render: bool = True,
) -> None:
    """Plot spec (and optionally image) of the prior: ``<run_name>-RWPT-ThermalPrior``."""
    results_path.mkdir(exist_ok=True, parents=True)
    prop_name = expand_property_names("7")[0]
    visualize_prior(
        datasetType,
        results_path / f"{run_name}-{prop_name}",
        prop_name,
        thermal_prior,
        cells_size=cells_size,
        ambient_temperature_C=ambient_temperature_C,
        temperature_spread_C=temperature_spread_C,
        render=render,
    )


def run(config: AppConfig, mode: str) -> None:
    """``stage2: train`` (train + val) or ``stage2: test`` (the test split)."""
    gen_conf = config.general_configuration
    data = RunData.from_config(config, mode)
    indices = gen_conf.datapoints.for_mode(mode)
    data.check(indices)
    results_path = data.run_dir / "stage2"
    results_path.mkdir(parents=True, exist_ok=True)
    device = torch.device(config.run_configuration.device)

    log.info(f"Starting the RWPT prior for {len(indices)} datapoints (velocity_source {data.velocity_source}).")
    for index in tqdm(indices, desc="RWPT priors"):
        process_single_datapoint(data, index, results_path, gen_conf.stage2, gen_conf.physical_parameters, device)
