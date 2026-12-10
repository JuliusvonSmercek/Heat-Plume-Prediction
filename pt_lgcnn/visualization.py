"""Pipeline-facing visualization: turn tensors into plot specs (npy + yaml).

Each ``visualize_*`` always writes ``<stem>.npy`` + ``<stem>.yaml`` via ``pt_lgcnn.plotting``
and, if ``render`` is true, also draws the image. Re-render later with
``python -m pt_lgcnn.plotting <dir|yaml>``.
"""

from pt_lgcnn.plotting.spec import (
    AxesSpec,
    ColormapSpec,
    DisplaySpec,
    OutputSpec,
    PlotSpec,
    derived,
    panel_npy_name,
    write_panel,
)
from pt_lgcnn.data.datasets import DatasetType
from pt_lgcnn.data.transforms import NormalizeTransform
from pt_lgcnn.utils import logging as log  # noqa: F401
from copy import deepcopy
from dataclasses import dataclass, field
from math import inf
from pathlib import Path

import numpy as np
import torch
from torch.nn import Module

# Physical properties whose single-cell markers are dilated for display.
_MARKER_PROPERTIES = {"Material ID", "Positions of Heat Pumps [-]"}


def as_numpy_hw(data: torch.Tensor | np.ndarray | None) -> np.ndarray | None:
    """Detach/squeeze a field to a 2-D numpy array.

    A (1, 2, H, W) velocity stack is reduced to speed ``|q|`` so callers can pass the
    same tensor the RWPT kernel uses without pre-collapsing it.
    """
    if data is None:
        return None
    if torch.is_tensor(data):
        tensor = data.detach().cpu().float()
        if tensor.ndim == 4:
            tensor = torch.linalg.vector_norm(tensor[0], dim=0)
        array = tensor.numpy()
    else:
        array = np.asarray(data, dtype=np.float64)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D field after squeeze, got shape {array.shape}")
    return array.astype(np.float64, copy=False)


def extent_highs_for_plot(cells_size, spatial_shape) -> tuple[float, float]:
    """Map grid ``(nx, ny)`` lengths to imshow extents ``(y_max, x_max)``.

    Pipeline tensors are ``(..., nx, ny)`` with X vertical / Y horizontal in figures
    (``ylabel='x'``, ``xlabel='y'``). ``CellsSize[:2] * shape[-2:]`` yields ``(Lx, Ly)``;
    plots need ``(Ly, Lx)`` so the long plume axis is not drawn on the short scale.
    """
    lx_ly = np.asarray(cells_size[:2], dtype=float) * np.asarray(spatial_shape[-2:], dtype=float)
    return float(lx_ly[1]), float(lx_ly[0])


@dataclass
class DataToVisualize:
    datasetType: DatasetType
    data: np.ndarray
    category: str
    physical_property: str
    # (y_extent [m], x_extent [m]) — horizontal then vertical, matching xlabel/ylabel
    extent_highs: tuple[float, float] = (1280, 100)
    vmax: float | None = None
    vmin: float | None = None
    # From physical_parameters (required; no hardcoded fallbacks)
    ambient_temperature_C: float = field(kw_only=True)
    temperature_spread_C: float = field(kw_only=True)
    cmap: str = field(init=False)

    def __post_init__(self):
        match self.physical_property:
            case (
                "Liquid X-Velocity [m_per_y]"
                | "Liquid Y-Velocity [m_per_y]"
                | "Liquid X-Velocity Ambient [m_per_y]"
                | "Liquid Y-Velocity Ambient [m_per_y]"
                | "Liquid Pressure [Pa]"
                | "Permeability X [m^2]"
            ):
                cmap = "jp_linear"
            case "Material ID":
                cmap = "binary"
                self.vmin = 0
                self.vmax = 1
            case "Temperature [C]" | "RWPT-ThermalPrior":
                match self.datasetType:
                    case DatasetType.seasonal:
                        cmap = "jp_temperature_bidirectional"
                        self.vmin = self.ambient_temperature_C - self.temperature_spread_C
                        self.vmax = self.ambient_temperature_C + self.temperature_spread_C
                    case DatasetType.steady_state_heating:
                        cmap = "jp_temperature_upperlinear"
                        self.vmin = self.ambient_temperature_C
                        self.vmax = self.ambient_temperature_C + self.temperature_spread_C
                    case DatasetType.steady_state_cooling:
                        cmap = "jp_temperature_lowerlinear"
                        self.vmin = self.ambient_temperature_C - self.temperature_spread_C
                        self.vmax = self.ambient_temperature_C
                    case _:
                        raise ValueError(f"Unknown dataset type: {self.datasetType}")
                if self.physical_property == "RWPT-ThermalPrior":
                    self.vmin = 0
                    self.vmax = 1
            case _:
                raise ValueError(f"Unknown physical property: {self.physical_property}")
        self.cmap = cmap
        self._normalize_labels()

    def _normalize_labels(self):
        mapping = {
            "Liquid Pressure [Pa]": "Pressure [Pa]",
            "Material ID": "Positions of Heat Pumps [-]",
            "Permeability X [m^2]": "Permeability [m$^2$]",
        }
        if self.physical_property in mapping:
            self.physical_property = mapping[self.physical_property]

    def to_spec(self, name: str, pic_format: str = "png", dpi: float = 160) -> PlotSpec:
        """Panel spec; ``name`` containing "error" switches to free-scaled jp_linear."""
        cmap, vmin, vmax = self.cmap, self.vmin, self.vmax
        if "error" in name.lower():
            cmap, vmin, vmax = "jp_linear", None, None
        jp_params = None
        if cmap.startswith("jp_temperature"):
            jp_params = {
                "ambient_temperature_C": self.ambient_temperature_C,
                "temperature_spread_C": self.temperature_spread_C,
            }
        dilation = 0
        if self.physical_property in _MARKER_PROPERTIES:
            # One cell on a ~1280×320 figure is sub-pixel; expand markers for display only.
            dilation = max(3, min(as_numpy_hw(self.data).shape) // 80)
        return PlotSpec(
            title=self.category or None,
            quantity=self.physical_property,
            colormap=ColormapSpec(name=cmap, vmin=vmin, vmax=vmax, jp_params=jp_params),
            axes=AxesSpec(extent=[0, int(self.extent_highs[0]), int(self.extent_highs[1]), 0]),
            display=DisplaySpec(marker_dilation_px=dilation),
            output=OutputSpec(format=pic_format, dpi=dpi),
        )


def emit_panel(path_stem: str | Path, data, spec: PlotSpec, render: bool) -> Path:
    """Write npy+yaml for one panel and optionally render it; returns the yaml path."""
    yaml_path = write_panel(path_stem, as_numpy_hw(data), spec)
    if render:
        from pt_lgcnn.plotting.render import render_panel

        render_panel(yaml_path)
    return yaml_path


def write_datafields(
    data: dict[str, DataToVisualize],
    name_pic: str,
    pic_format: str = "png",
    render: bool = True,
) -> None:
    """One npy+yaml (+ image) per field, named ``<name_pic>_<field name>``."""
    for name, datapoint in data.items():
        log.info(f"Plotting {name}...")
        emit_panel(f"{name_pic}_{name}", datapoint.data, datapoint.to_spec(name, pic_format), render)


def reverse_norm_one_dp_outputs(y_out: torch.Tensor, norm: NormalizeTransform):
    y_sq = y_out.detach().cpu().squeeze(0)
    try:
        return norm.reverse(y_sq, "Labels")
    except TypeError:
        return norm.reverse(y_out.squeeze(0), "Labels")


def reverse_norm_one_dp_inputs(x: torch.Tensor, y: torch.Tensor, norm: NormalizeTransform):
    x_rev = norm.reverse(x.detach().cpu().squeeze(0), "Inputs")
    y_detached = y.detach().cpu()
    if len(y.shape) == 4:
        y_rev = norm.reverse(y_detached.squeeze(0), "Labels")
    else:
        y_rev = norm.reverse(y_detached, "Labels")
    return x_rev, y_rev


def prepare_data_to_plot_inputs(
    datasetType: DatasetType,
    x: torch.Tensor,
    y: torch.Tensor,
    info: dict,
    *,
    ambient_temperature_C: float,
    temperature_spread_C: float,
) -> dict[str, DataToVisualize]:
    required_size = y.shape
    h_diff = y.shape[1] - required_size[1]
    w_diff = y.shape[2] - required_size[2]

    start_h = h_diff // 2
    start_w = w_diff // 2
    y_reduced = y[:, start_h : start_h + required_size[1], start_w : start_w + required_size[2]]

    num_channels = len(y_reduced)
    outs_max = [y_reduced[i].max().item() for i in range(num_channels)]
    outs_min = [y_reduced[i].min().item() for i in range(num_channels)]
    temp_kw = {
        "ambient_temperature_C": ambient_temperature_C,
        "temperature_spread_C": temperature_spread_C,
    }

    dict_to_plot = {}
    for input_name, input_info in info["Inputs"].items():
        idx = input_info["index"]
        dict_to_plot[input_name] = DataToVisualize(
            datasetType=datasetType,
            data=x[idx],
            category="",
            physical_property=input_name,
            extent_highs=extent_highs_for_plot(info["CellsSize"], x.shape),
            **temp_kw,
        )
    for label_name, label_info in info["Labels"].items():
        idx = label_info["index"]
        dict_to_plot[f"{label_name}_true"] = DataToVisualize(
            datasetType=datasetType,
            data=y_reduced[idx],
            category="Label",
            physical_property=label_name,
            extent_highs=extent_highs_for_plot(info["CellsSize"], y.shape),
            vmax=outs_max[idx],
            vmin=outs_min[idx],
            **temp_kw,
        )

    return dict_to_plot


def prepare_data_to_plot_outputs(
    datasetType: DatasetType,
    y: torch.Tensor,
    y_out: torch.Tensor,
    info: dict,
    *,
    ambient_temperature_C: float,
    temperature_spread_C: float,
) -> dict[str, DataToVisualize]:
    required_size = y_out.shape
    h_diff = y.shape[1] - required_size[1]
    w_diff = y.shape[2] - required_size[2]

    start_h = h_diff // 2
    start_w = w_diff // 2
    y_reduced = y[:, start_h : start_h + required_size[1], start_w : start_w + required_size[2]]

    num_channels = len(y_reduced)
    outs_max = [y_reduced[i].max().item() for i in range(num_channels)]
    outs_min = [y_reduced[i].min().item() for i in range(num_channels)]

    extent_vals = extent_highs_for_plot(info["CellsSize"], y_out.shape)
    temp_kw = {
        "ambient_temperature_C": ambient_temperature_C,
        "temperature_spread_C": temperature_spread_C,
    }
    dict_to_plot = {}

    for label_name, label_info in info["Labels"].items():
        idx = label_info["index"]
        dict_to_plot[f"{label_name}_out"] = DataToVisualize(
            datasetType=datasetType,
            data=y_out[idx],
            category="Prediction",
            physical_property=label_name,
            extent_highs=extent_vals,
            vmax=outs_max[idx],
            vmin=outs_min[idx],
            **temp_kw,
        )
        dict_to_plot[f"{label_name}_error"] = DataToVisualize(
            datasetType=datasetType,
            data=torch.abs(y_reduced[idx] - y_out[idx]),
            category="Absolute Error",
            physical_property=label_name,
            extent_highs=extent_vals,
            **temp_kw,
        )

    return dict_to_plot


def visualize_inputs(
    datasetType: DatasetType,
    dataloader,
    args: dict,
    amount_datapoints_to_visu: int = inf,
    plot_path: str = "default",
    pic_format: str = "png",
    render: bool = True,
):
    log.info("Visualizing Inputs...")
    total_samples = len(dataloader.dataset)
    limit = min(amount_datapoints_to_visu, total_samples)

    norm = dataloader.dataset.norm
    info = dataloader.dataset.info

    current_count = 0
    temp_kw = {
        "ambient_temperature_C": args["ambient_temperature_C"],
        "temperature_spread_C": args["temperature_spread_C"],
    }

    for inputs, labels in dataloader:
        log.info(inputs.shape, labels.shape, "shape of inputs and labels")
        batch_size = inputs.shape[0]

        for i in range(batch_size):
            if current_count >= limit:
                return

            name_pic = f"{plot_path}_{current_count}_input"
            x, y = reverse_norm_one_dp_inputs(inputs[i], labels[i], norm)

            dict_to_plot = prepare_data_to_plot_inputs(datasetType, x, y, info, **temp_kw)
            write_datafields(dict_to_plot, name_pic, pic_format, render)

            current_count += 1


def visualize_outputs(
    datasetType: DatasetType,
    model: Module,
    dataloader,
    args: dict,
    amount_datapoints_to_visu: int = inf,
    plot_path: str = "default",
    pic_format: str = "png",
    render: bool = True,
):
    log.info("Visualizing Outputs...")
    total_samples = len(dataloader.dataset)
    limit = min(amount_datapoints_to_visu, total_samples)

    norm = dataloader.dataset.norm
    info = dataloader.dataset.info

    current_count = 0
    device = args["device"]
    temp_kw = {
        "ambient_temperature_C": args["ambient_temperature_C"],
        "temperature_spread_C": args["temperature_spread_C"],
    }

    for inputs, labels in dataloader:
        log.info(inputs.shape, labels.shape, "shape of inputs and labels")
        batch_size = inputs.shape[0]

        for i in range(batch_size):
            if current_count >= limit:
                return

            name_pic = f"{plot_path}_{current_count}_output"
            # deepcopy to avoid in-place operations messing up gradients
            x_copy = deepcopy(inputs[i])
            y_copy = deepcopy(labels[i])

            y_out_raw = model.infer(x_copy.unsqueeze(0), device)

            y_out = reverse_norm_one_dp_outputs(y_out_raw, norm)
            _, y_denorm = reverse_norm_one_dp_inputs(x_copy, y_copy, norm)

            dict_to_plot = prepare_data_to_plot_outputs(datasetType, y_denorm, y_out, info, **temp_kw)

            write_datafields(dict_to_plot, name_pic, pic_format, render)

            current_count += 1


def visualize_prior(
    datasetType: DatasetType,
    output_name: str,
    prop_name: str,
    tensor_data: torch.Tensor,
    *,
    cells_size: list[float] | tuple[float, ...],
    ambient_temperature_C: float,
    temperature_spread_C: float,
    render: bool = True,
) -> None:
    """Writes the plot spec (and optionally the image) of one thermal prior field."""
    datapoint = DataToVisualize(
        datasetType,
        tensor_data,
        "Input",
        prop_name,
        extent_highs_for_plot(cells_size, tensor_data.shape),
        ambient_temperature_C=ambient_temperature_C,
        temperature_spread_C=temperature_spread_C,
    )
    emit_panel(output_name, tensor_data, datapoint.to_spec(f"RWPT - {prop_name}"), render)


def write_prior_vs_true(
    out_stem: str | Path,
    prior_C: torch.Tensor | np.ndarray,
    true_C: torch.Tensor | np.ndarray,
    *,
    datasetType: DatasetType,
    cells_size: list[float] | tuple[float, ...],
    ambient_temperature_C: float,
    temperature_spread_C: float,
) -> tuple[list[Path], dict[str, float]]:
    """Three separate plot specs: thermal prior, ground truth and |prior - true| (all °C).

    Writes ``<stem>_prior.npy/.yaml``, ``<stem>_true.npy/.yaml`` and ``<stem>_error.yaml``
    (computed from the two npy on load, no npy of its own; MAE, RMSE and max error under
    ``meta``). Returns the three yaml paths and the metrics.
    """
    prior_hw = as_numpy_hw(prior_C)
    true_hw = as_numpy_hw(true_C)
    if prior_hw.shape != true_hw.shape:
        raise ValueError(f"Shape mismatch: prior {prior_hw.shape} vs true {true_hw.shape}")
    error_hw = np.abs(prior_hw - true_hw)
    metrics = {
        "mae_C": float(np.mean(error_hw)),
        "rmse_C": float(np.sqrt(np.mean(error_hw**2))),
        "max_abs_C": float(np.max(error_hw)),
    }

    extent_highs = extent_highs_for_plot(cells_size, prior_hw.shape)
    temp_kw = {"ambient_temperature_C": ambient_temperature_C, "temperature_spread_C": temperature_spread_C}
    yaml_paths = []
    for suffix, data, title in (
        ("prior", prior_hw, "Thermal prior [C]"),
        ("true", true_hw, "Ground truth [C]"),
        ("error", error_hw, "|prior - true| [C]"),
    ):
        spec = DataToVisualize(datasetType, data, title, "Temperature [C]", extent_highs, **temp_kw).to_spec(suffix)
        if suffix == "error":
            spec.colormap.vmin = 0.0
            spec.data = derived("abs_diff", panel_npy_name(out_stem, "prior"), panel_npy_name(out_stem, "true"))
            spec.meta = dict(metrics)
            data = None
        yaml_paths.append(write_panel(f"{out_stem}_{suffix}", data, spec))
    return yaml_paths, metrics


def write_velocity_vs_true(
    out_stem: str | Path,
    solved: torch.Tensor | np.ndarray,
    true: torch.Tensor | np.ndarray,
    *,
    cells_size: list[float] | tuple[float, ...],
    ambient_temperature_C: float,
    temperature_spread_C: float,
) -> tuple[list[Path], dict[str, dict[str, float]]]:
    """Stage1 velocity vs PFLOTRAN: per component c in (x, y) plot specs of the solved and the true field
    and |solved - true| (m/y).

    Writes ``<stem>_<c>_solved.npy/.yaml``, ``<stem>_<c>_true.npy/.yaml`` and ``<stem>_<c>_error.yaml``
    (derived, MAE, RMSE and max error under ``meta``). ``solved`` / ``true`` are (2, H, W) as [x, y].
    Returns the yaml paths and the metrics per component.
    """
    yaml_paths, metrics = [], {}
    for index, (component, quantity) in enumerate(
        (("x", "Liquid X-Velocity [m_per_y]"), ("y", "Liquid Y-Velocity [m_per_y]"))
    ):
        solved_hw, true_hw = as_numpy_hw(solved[index]), as_numpy_hw(true[index])
        if solved_hw.shape != true_hw.shape:
            raise ValueError(f"Shape mismatch: solved {solved_hw.shape} vs true {true_hw.shape}")
        error_hw = np.abs(solved_hw - true_hw)
        metrics[component] = {
            "mae_m_per_y": float(np.mean(error_hw)),
            "rmse_m_per_y": float(np.sqrt(np.mean(error_hw**2))),
            "max_abs_m_per_y": float(np.max(error_hw)),
        }
        stem = f"{out_stem}_{component}"
        extent_highs = extent_highs_for_plot(cells_size, solved_hw.shape)
        temp_kw = {"ambient_temperature_C": ambient_temperature_C, "temperature_spread_C": temperature_spread_C}
        for suffix, data, title in (
            ("solved", solved_hw, f"Solved {component}-velocity [m/y]"),
            ("true", true_hw, f"PFLOTRAN {component}-velocity [m/y]"),
            ("error", error_hw, f"|solved - true| {component}-velocity [m/y]"),
        ):
            spec = DataToVisualize(None, data, title, quantity, extent_highs, **temp_kw).to_spec(suffix)
            if suffix == "error":
                spec.colormap.vmin = 0.0
                spec.data = derived("abs_diff", panel_npy_name(stem, "solved"), panel_npy_name(stem, "true"))
                spec.meta = dict(metrics[component])
                data = None
            yaml_paths.append(write_panel(f"{stem}_{suffix}", data, spec))
    return yaml_paths, metrics

