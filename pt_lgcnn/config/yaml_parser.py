from pt_lgcnn.config.yaml_includes import load_yaml_with_includes
from pt_lgcnn.utils import logging as log  # noqa: F401
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import torch
import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, ValidationError, model_validator

# --- Helper Types & Validators ---


def force_string(v: Any) -> str:
    """Coerces any input to string."""
    return str(v)


CoercedString = Annotated[str, BeforeValidator(force_string)]
DAYS_PER_YEAR = 365.25

# --- Configuration Models ---


class Datapoints(BaseModel):
    """Global train / validation / test split: 0-based indices into the sorted ``RUN_*`` folders, used by all stages."""

    model_config = ConfigDict(extra="forbid")
    train: list[int]
    validation: list[int]
    test: list[int]

    @model_validator(mode="after")
    def _train_disjoint(self) -> "Datapoints":
        """No train datapoint in validation or test (validation = test is allowed, e.g. in the smoke configs)."""
        for name, split in (("validation", self.validation), ("test", self.test)):
            if overlap := sorted(set(self.train) & set(split)):
                raise ValueError(f"datapoints {overlap} are in both train and {name}")
        return self

    def for_mode(self, mode: str) -> list[int]:
        """Datapoints a stage processes: ``test`` the test split, ``train`` / ``hopt`` / ``finetune`` train + val
        (the training phase never reads the test split, also not in the stages without learning)."""
        return sorted(self.test) if mode == "test" else sorted(set(self.train) | set(self.validation))


class GeneralSettings(BaseModel):
    """Output settings of a training stage."""

    visualize: bool  # plot specs (npy + yaml) are always written; true also renders images
    visualize_epochs: bool = False  # extra plots after improving epochs


class TrainingConfig(BaseModel):
    """Optimisation loop: epoch budget, learning rate, ReduceLROnPlateau (the only scheduler) and early stopping."""

    epochs: int
    init_lr: float
    weight_decay: float  # optimizer L2 regularization
    scheduler: Literal["ReduceLROnPlateau"] = "ReduceLROnPlateau"
    mode: str = "min"
    factor: float
    patience: int  # LR drop after `patience` epochs without improvement
    early_stop_patience_multiplier: int  # early stop after patience * multiplier epochs without improvement
    threshold: float  # min. relative improvement, for LR drop, best epoch and early stopping
    min_lr: float


class UNetParameters(BaseModel):
    """U-Net hyperparameters (stage1: padded ``UNet``, stage3: ``UNetNoPad2``)."""

    model_config = ConfigDict(extra="forbid")
    inputs: list[CoercedString]
    outputs: list[CoercedString]
    batchsize: int
    kernel_size: int
    depth: int
    init_features: int
    stride: int
    dilation: int
    norm: str | None
    repeat_inner: bool
    skip_per_dir: int
    len_box: int
    train_loss: str
    bool_cutouts: bool
    optimizer: str
    activation: str


class HoptParameters(BaseModel):
    """Optuna search space: list-valued mirrors of ``UNetParameters`` scalar fields."""

    n_trials: int = 100
    inputs: list[list[CoercedString]]
    outputs: list[list[CoercedString]]
    batchsize: list[int]
    kernel_size: list[int]
    depth: list[int]
    init_features: list[int]
    stride: list[int]
    dilation: list[int]
    norm: list[str | None]
    repeat_inner: list[bool]
    skip_per_dir: list[int]
    len_box: list[int]
    train_loss: list[str]
    bool_cutouts: list[bool]
    optimizer: list[str]
    activation: list[str]


class MLStageConfig(BaseModel):
    """Configuration for ML pipeline stages (the datapoints are global: ``general_configuration.datapoints``)."""

    model_config = ConfigDict(extra="forbid")
    general: GeneralSettings
    training: TrainingConfig
    model_parameters: UNetParameters
    hopt_parameters: HoptParameters | None = None


class VelocityStageConfig(BaseModel):
    """Stage1: velocity with the injecting wells, from the Darcy solver or the U-Net (``velocity_source``).

    ``training`` and ``model_parameters`` (U-Net ``p, k, i`` -> ``x, y``) are needed only for ``velocity_source: cnn``.
    """

    model_config = ConfigDict(extra="forbid")
    general: GeneralSettings
    training: TrainingConfig | None = None
    model_parameters: UNetParameters | None = None
    hopt_parameters: HoptParameters | None = None

    def as_ml_stage(self) -> MLStageConfig:
        """The U-Net part as an ``MLStageConfig`` (``velocity_source: cnn``)."""
        return MLStageConfig(
            general=self.general,
            training=self.training,
            model_parameters=self.model_parameters,
            hopt_parameters=self.hopt_parameters,
        )


class SimulationGeneral(BaseModel):
    """Stage2 ``general`` block: visualization + RWPT parameters."""

    model_config = ConfigDict(extra="forbid")  # rejects the former acceptance-iteration knobs
    visualize: bool  # plot specs (npy + yaml) are always written; true also renders images (+ prior-vs-true PNG)
    samples: int
    max_steps_per_day: float  # Cost ceiling on RWPT time steps per simulated day (Courant selection may use fewer).
    target_courant: float = 1.0 # Thermal Courant target for automatic step counts (Co = |v_T|_max * dt / dx).
    particles_per_batch: int = 5_000_000 # Particle batch size.
    deposit_points_per_axis: int = 2 # Gauss-Hermite quadrature points per axis for deposit_energy_quadrature.

    def max_steps(self, duration_years: float) -> int:
        """Step ceiling for a simulation of ``duration_years``."""
        return max(2, round(self.max_steps_per_day * duration_years * DAYS_PER_YEAR))


class TimeSeriesParam(BaseModel):
    """Time-dependent physical parameters."""

    time_unit: str
    values: dict[float, float]

    def at(self, time_years: float) -> float:
        """Value at ``time_years``: the series covers one year [0, 1] and repeats (as in ``convert_injection_config``)."""
        if self.time_unit != "year":
            raise ValueError(f"Unsupported time unit: {self.time_unit}. Only 'year' is supported.")
        times = np.array(sorted(self.values))
        values = np.array([self.values[t] for t in times])
        fraction = time_years - np.ceil(time_years) + 1.0 if time_years > 0 else 0.0  # end of a year -> 1.0
        return float(np.interp(fraction, times, values))


class PhysicalParameters(BaseModel):
    """Physical constants and field parameters (the grid resolution comes from the dataset)."""

    model_config = ConfigDict(extra="forbid")  # rejects the former resolution_m and thickness_field_scale
    duration_years: float
    porosity_frac: float
    rock_density_kg_per_m3: float
    rock_specific_heat_J_per_kgK: float
    water_density_kg_per_m3: float
    water_specific_heat_J_per_kgK: float
    thermal_conductivity_wet_W_per_mK: float
    thickness_aquifer_m: float | None = None  # stage2, needed only where the dataset has no thickness field (PFLOTRAN)
    longitudinal_dispersivity_m: float
    transverse_dispersivity_h_m: float
    ambient_temperature_C: float
    temperature_spread_C: float
    injection_temperature_C: TimeSeriesParam
    injection_rate_m3_per_s: TimeSeriesParam


class SimulationStageConfig(BaseModel):
    """Configuration for physics simulation stage."""

    general: SimulationGeneral


class GeneralConfiguration(BaseModel):
    """Aggregated configuration for all pipeline stages."""

    physical_parameters: PhysicalParameters  # shared by all stages
    datapoints: Datapoints  # shared by all stages
    stage1: VelocityStageConfig
    stage2: SimulationStageConfig
    stage3: MLStageConfig


class RunConfiguration(BaseModel):
    """Meta-configuration for the execution environment."""

    run_name: str
    dataset: str
    seed: int
    device: str
    # velocities for stage2/stage3: PFLOTRAN truth, the stage1 Darcy solve with the wells, or the stage1 U-Net
    velocity_source: Literal["truth", "solver", "cnn"]
    pipeline: list[dict[str, str]]


class Paths(BaseModel):
    """Directory paths for data and results."""

    model_config = ConfigDict(extra="forbid")  # rejects the former datasets_prep
    datasets_raw: Path
    results: Path


CLEAN_TARGETS = ("results-stage1", "results-stage2", "results-stage3")


def stage_modes(stage: str, velocity_source: str) -> tuple[str, ...]:
    """Valid pipeline modes of ``stage``: ``train`` (train + val) / ``test`` (test split) everywhere, plus ``hopt`` for
    the U-Nets and ``finetune`` for stage3. For the stages without learning (stage2, stage1 solver), ``train`` only
    computes the outputs of train + val."""
    if stage == "stage1":
        return ("train", "test", "hopt") if velocity_source == "cnn" else ("train", "test")
    if stage == "stage2":
        return ("train", "test")
    if stage == "stage3":
        return ("train", "test", "hopt", "finetune")
    if stage == "clean":
        return CLEAN_TARGETS
    raise ValueError(f"Unknown pipeline action '{stage}'")


class AppConfig(BaseModel):
    """Root configuration object."""

    run_configuration: RunConfiguration
    general_configuration: GeneralConfiguration
    paths: Paths

    @model_validator(mode="after")
    def _check_pipeline(self) -> "AppConfig":
        source = self.run_configuration.velocity_source
        for action in self.run_configuration.pipeline:
            for stage, mode in action.items():
                if mode == "run" and stage in ("stage1", "stage2"):
                    raise ValueError(f"pipeline '{stage}: run' was renamed to '{stage}: train' (train + val; test: test)")
                if mode not in stage_modes(stage, source):
                    raise ValueError(
                        f"pipeline '{stage}: {mode}' with velocity_source {source}: use one of {stage_modes(stage, source)}"
                    )
        stage1 = self.general_configuration.stage1
        if source == "cnn" and (stage1.training is None or stage1.model_parameters is None):
            raise ValueError("velocity_source: cnn needs general_configuration.stage1.training and .model_parameters")
        return self


# --- Logic & Parsers ---
def load_config[T: BaseModel](yaml_path: str | Path, model_cls: type[T]) -> T:
    """Generic loader for YAML to Pydantic models (with include resolution)."""
    try:
        data = load_yaml_with_includes(yaml_path)
        if not isinstance(data, dict):
            raise ValueError(f"Root of {yaml_path} must be a mapping, got {type(data).__name__}")
        return model_cls(**data)
    except (ValidationError, FileNotFoundError, yaml.YAMLError, ValueError) as e:
        raise ValueError(f"Failed to load {model_cls.__name__} from {yaml_path}: {e}") from e


def parse_config(yaml_file_path: str) -> AppConfig:
    """Parses main application configuration."""
    return load_config(yaml_file_path, AppConfig)


def convert_injection_config(
    data: TimeSeriesParam, steps_count: int, time_end_years: float, device: str | torch.device
) -> torch.Tensor:
    """Interpolates time-series injection data into a tensor for simulation."""
    if data.time_unit != "year":
        raise ValueError(f"Unsupported time unit: {data.time_unit}. Only 'year' is supported.")
    if steps_count <= 1:
        raise ValueError("Step count must be greater than 1 to define time intervals.")
    if time_end_years <= 0:
        raise ValueError(f"Time end must be positive. Got {time_end_years}.")

    # Sort control points by time
    sorted_times = np.array(sorted(data.values.keys()))
    sorted_values = np.array([data.values[t] for t in sorted_times])

    if sorted_times[0] != 0.0:
        raise ValueError("Time series must start at time 0.0 years.")
    if sorted_times[-1] != 1.0:
        raise ValueError("Time series must end at time 1.0 years.")

    num_cycles = int(np.ceil(time_end_years))

    base_t = sorted_times[:-1]
    base_v = sorted_values[:-1]

    cycle_offsets = np.arange(num_cycles)

    full_times = (base_t[None, :] + cycle_offsets[:, None]).flatten()
    full_values = np.tile(base_v, num_cycles)

    full_times = np.append(full_times, num_cycles)
    full_values = np.append(full_values, sorted_values[-1])

    # Vectorized interpolation
    t_eval = np.linspace(0, time_end_years, steps_count)
    cycle_values = np.interp(t_eval, full_times, full_values)
    return torch.from_numpy(cycle_values).float().to(device)
