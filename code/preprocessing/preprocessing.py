from code.preprocessing.preparing_datasets import ambient_velocity
from code.preprocessing.preparing_datasets import raw_data_loading as load
from code.preprocessing.preparing_datasets.statistics import WelfordStatistics
from code.preprocessing.transforms import ToTensorTransform, get_transforms, normalize
from code.utils import logging as log  # noqa: F401
from code.utils.timing import TIMER
from code.utils.utils_args import is_empty, load_time_steps, load_yaml, save_yaml
from pathlib import Path
import re

import h5py
import numpy as np
import torch
from tqdm import tqdm


def preprocessing(args: dict):
    log.info("Preparing dataset")
    network = args.get("network", "unet").lower()
    if is_unprepared(args["data_prep"]):
        info = load_yaml(args["model"] / "info.yaml") if args["case"] != "train" else None

        if network in ["convlstm", "rnn", "lstm"]:
            info = prepare_dataset_for_sequence(args, info=info)
        else:
            info = prepare_dataset(args, info=info)
    else:
        info = load_yaml(args["data_prep"] / "info.yaml")
    log.info(f"Dataset prepared: {args['data_prep']}")

    if args["case"] == "train":
        save_yaml(info, args["destination"] / "info.yaml")
    return info


# helper function
def is_unprepared(path: Path):
    (path / "Inputs").mkdir(parents=True, exist_ok=True)
    (path / "Labels").mkdir(parents=True, exist_ok=True)
    return is_empty(path / "Inputs") or is_empty(path / "Labels") or not (path / "info.yaml").exists()


def get_time_prediction(data_path):
    """Return the HDF5 time group for the final prediction snapshot.

    Supports legacy PFLOTRAN dumps (e.g. 27.5 y) and DaRUS-converted runs (e.g. 10 y)
    by selecting the group with the largest parsed time, ignoring t=0.
    """
    time_re = re.compile(r"Time\s+([0-9.]+E[+-]?[0-9]+)\s+y", re.IGNORECASE)
    best_key = None
    best_years = -1.0
    with h5py.File(data_path, "r") as file:
        for item in file.keys():
            match = time_re.search(item)
            if not match:
                continue
            years = float(match.group(1))
            if years > best_years:
                best_years = years
                best_key = item
    if best_key is None or best_years <= 0.0:
        raise ValueError(f"Could not find a non-zero prediction time group in {data_path}")
    return best_key


def prepare_dataset(args: dict, info: dict = None):
    """
    Create a dataset from the raw pflotran data in raw_data_path.
    The saved dataset is normalized using the mean and standard deviation, which are saved to info.yaml in the new dataset folder.

    Parameters
    ----------
        raw_data_path : str
            Path to the raw pflotran data directory.
        datasets_path : str
            Path to the directory where all dataset are saved.
        dataset_name : str
            Name of the raw data. This will also be the name of the new dataset.
        input_variables : str
            String of characters, each of which is either x, y, z, p, t, k, i, s, g, ...
    """

    transforms = get_transforms()
    inputs = expand_property_names(args["inputs"])
    outputs = expand_property_names(args["outputs"])
    time_init = "   0 Time  0.00000E+00 y"

    try:  # old data (before 2025)
        pflotran_settings = load_yaml(args["data_raw"] / "inputs" / "settings.yaml")
        total_size = np.array(pflotran_settings["grid"]["size"])
        dims = np.array(pflotran_settings["grid"]["ncells"])
        cell_size = total_size / dims
        resolution = cell_size[0]
    except Exception: # new data (2025)
        pflotran_settings = load_yaml(args["data_raw"] / "settings.yaml")
        resolution = 5  # [m] # goal-resolution
        total_size = np.array([*pflotran_settings["grid"]["size [m]"], resolution])
        cell_size = resolution * np.ones(len(total_size))
        dims = (total_size / cell_size).astype(int)

    if info is None:
        calc = WelfordStatistics()
    tensor_transform = ToTensorTransform()
    data_paths, runs = load.detect_datapoints(args["data_raw"])
    total = len(data_paths)
    print_bool = True
    needs_ambient = any(key in (ambient_velocity.KEY_X, ambient_velocity.KEY_Y) for key in inputs + outputs)
    if needs_ambient:
        assert cell_size[0] == cell_size[1], f"Ambient velocity needs square cells, got {cell_size}"
        sides = ambient_velocity.dirichlet_sides(args["data_raw"])
        log.info(f"Ambient velocity from permeability and initial pressure, fixed pressure on {sides}")
    for data_path, run in tqdm(zip(data_paths, runs, strict=True), desc="Converting", total=total):
        time_prediction = get_time_prediction(data_path)
        ambient = None
        if needs_ambient:
            with TIMER.section("ambient_velocity"):
                ambient = ambient_velocity.cached_ambient_velocity(
                    args["data_prep"].parent / ambient_velocity.CACHE_DIR,
                    run, data_path, time_init, dims, cell_size[0], sides, args.get("device"),
                )
        x = load.load_raw_data(
            data_path, time_init, inputs, dims, time_prediction, print_bool=print_bool, precomputed=ambient
        )
        y = load.load_raw_data(
            data_path, time_prediction, outputs, dims, time_prediction, print_bool=print_bool, precomputed=ambient
        )
        print_bool = False
        loc_hp = load.get_hp_location(x)
        x = transforms(x, loc_hp=loc_hp)
        if info is None:
            calc.add_data(x)
        x = tensor_transform(x)
        y = transforms(y, loc_hp=loc_hp)
        if info is None:
            calc.add_data(y)
        y = tensor_transform(y)
        torch.save(x, args["data_prep"] / "Inputs" / f"{run}.pt")
        torch.save(y, args["data_prep"] / "Labels" / f"{run}.pt")

    if info is not None:
        info["CellsNumberPrior"] = info["CellsNumber"]
        info["PositionHPPrior"] = info["PositionLastHP"]
        assert info["CellsSize"][:2] == cell_size.tolist()[:2], (
            f"Cell size changed between given info.yaml {info['CellsSize']} and data {cell_size.tolist()}"
        )
    else:
        info = dict()
        means = calc.mean()
        stds = calc.std()
        mins = calc.min()
        maxs = calc.max()
        info["Inputs"] = {
            key: {
                "mean": means[key],
                "std": stds[key],
                "min": mins[key],
                "max": maxs[key],
                "norm": "Rescale",
                "index": n,
            }
            for n, key in enumerate(inputs)
        }
        info["Labels"] = {
            key: {
                "mean": means[key],
                "std": stds[key],
                "min": mins[key],
                "max": maxs[key],
                "norm": "Rescale",
                "index": n,
            }
            for n, key in enumerate(outputs)
        }

    info["CellsSize"] = cell_size.tolist()
    assert len(y.shape) == 3, "y is expected to be 2D"
    dims = list(y.shape)[1:]
    info["CellsNumber"] = dims
    info["goal resolution"] = resolution
    try:
        info["PositionLastHP"] = loc_hp.tolist()
    except Exception:
        info["PositionLastHP"] = loc_hp
    save_yaml(info, args["data_prep"] / "info.yaml")
    normalize(args["data_prep"], info, total)
    save_yaml({"dataset": args["data_raw"].name, "inputs": inputs, "outputs": outputs}, args["data_prep"] / "args.yaml")

    return info


def prepare_dataset_for_sequence(args: dict, info: dict = None):
    transforms = get_transforms()
    inputs = expand_property_names(args["inputs"])
    outputs = expand_property_names(args["outputs"])
    times = load_time_steps(Path(args["data_raw"], "RUN_" + str(args["datapoint_train"]), "pflotran.h5"))
    time_init = times[0]
    time_prediction = times[1:]

    pflotran_settings = load_yaml(args["data_raw"] / "inputs" / "settings.yaml")
    total_size = np.array(pflotran_settings["grid"]["size"])
    dims = np.array(pflotran_settings["grid"]["ncells"])
    cell_size = total_size / dims
    resolution = cell_size[0]

    if info is None:
        calc = WelfordStatistics()
    tensor_transform = ToTensorTransform()
    data_paths, runs = load.detect_datapoints(args["data_raw"])
    total = len(data_paths)
    print_bool = False
    for data_path, run in tqdm(zip(data_paths, runs, strict=True), desc="Converting", total=total):
        x = load.load_raw_data(data_path, time_init, inputs, dims, time_prediction[0], print_bool=print_bool)

        y = {output: [] for output in outputs}
        for time in time_prediction:
            for output in outputs:
                value = load.load_raw_data(data_path, time, [output], dims, time_prediction, print_bool=print_bool)[
                    output
                ]
                value = torch.unsqueeze(value, dim=0)  # (channels, time, H, W)
                y[output].append(value)

        for output in outputs:
            y[output] = torch.cat(y[output], dim=0)

        print_bool = False

        loc_hp = load.get_hp_location(x)
        x = transforms(x, loc_hp=loc_hp)
        if info is None:
            calc.add_data(x)
        x = tensor_transform(x)
        x = torch.unsqueeze(x, dim=1)  # add time dim -> (C, T, H, W)
        y = transforms(y, loc_hp=loc_hp)
        if info is None:
            calc.add_data(y)
        y = tensor_transform(y)
        torch.save(x, args["data_prep"] / "Inputs" / f"{run}.pt")
        torch.save(y, args["data_prep"] / "Labels" / f"{run}.pt")

    if info is not None:
        info["CellsNumberPrior"] = info["CellsNumber"]
        info["PositionHPPrior"] = info["PositionLastHP"]
        assert info["CellsSize"][:2] == cell_size.tolist()[:2], (
            f"Cell size changed between given info.yaml {info['CellsSize']} and data {cell_size.tolist()}"
        )
    else:
        info = dict()
        means = calc.mean()
        stds = calc.std()
        mins = calc.min()
        maxs = calc.max()
        info["Inputs"] = {
            key: {
                "mean": means[key],
                "std": stds[key],
                "min": mins[key],
                "max": maxs[key],
                "norm": "Rescale",
                "index": n,
            }
            for n, key in enumerate(inputs)
        }
        info["Labels"] = {
            key: {
                "mean": means[key],
                "std": stds[key],
                "min": mins[key],
                "max": maxs[key],
                "norm": "Rescale",
                "index": n,
            }
            for n, key in enumerate(outputs)
        }

    info["CellsSize"] = cell_size.tolist()
    dims = list(y.shape)[-2:]
    info["CellsNumber"] = dims
    info["goal resolution"] = resolution
    try:
        info["PositionLastHP"] = loc_hp.tolist()
    except Exception:
        info["PositionLastHP"] = loc_hp
    save_yaml(info, args["data_prep"] / "info.yaml")
    normalize(args["data_prep"], info, total)
    save_yaml({"dataset": args["data_raw"].name, "inputs": inputs, "outputs": outputs}, args["data_prep"] / "args.yaml")

    return info


def expand_property_names(properties: str):
    translation = {
        "x": "Liquid X-Velocity [m_per_y]",
        "y": "Liquid Y-Velocity [m_per_y]",
        "u": ambient_velocity.KEY_X,  # computed from permeability and initial pressure
        "v": ambient_velocity.KEY_Y,
        "z": "Liquid Z-Velocity [m_per_y]",
        "p": "Liquid Pressure [Pa]",
        "k": "Permeability X [m^2]",
        "g": "Pressure Gradient [-]",
        "i": "Material ID",
        "t": "Temperature [C]",
        "l": "Line Integral Convolution",
        "d": "Streamlines Faded [-]",
        "c": "Streamlines Faded Outer [-]",
        "7": "Streamline-TemperatureApproximation",
    }
    possible_vars = ",".join(translation.keys())
    assert all((prop in possible_vars) for prop in properties), (
        f"input parameters have to be a string of characters, each of which is either {possible_vars}"
    )
    return [translation[prop] for prop in properties]
