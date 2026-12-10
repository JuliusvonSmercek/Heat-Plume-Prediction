from pt_lgcnn.utils import logging as log  # noqa: F401
from pathlib import Path

import h5py
import numpy as np
import torch


def load_raw_data(
    data_path: Path,
    time: str,
    variables: dict,
    dimensions_of_datapoint: tuple,
    time_prediction: str,
    print_bool: bool = False,
):
    """Fields `variables` of one simulation, each reshaped to `dimensions_of_datapoint`: velocities at
    `time_prediction`, everything else at `time`. Material ID becomes a binary heat-pump mask."""
    def fct_reshape(x):
        return x.reshape(dimensions_of_datapoint)
    data = {}

    with h5py.File(data_path, "r") as file:
        for key in variables:  # properties
            timi = time_prediction if "velocity" in key.lower() else time
            if timi in file and key in file[timi]:
                data[key] = torch.tensor(fct_reshape(np.array(file[timi][key]))).float()
                if key == "Material ID":
                    # create binary field for heat pump locations
                    data[key] = (1 != data[key]).float()
            else:
                raise KeyError(f"Key '{key}' not found in {data_path} at time {timi}")
            if print_bool:
                log.info(f"Loaded {key} at time {timi} with shape {data[key].shape}")
    return data


def get_hp_location_raw_np(ids):
    return np.array(np.where(1 == ids)).squeeze()


def detect_datapoints(dataset_path_raw: Path):
    """
    Create the simulation dataset by preparing a list of samples
    Simulation data are sorted in an ascending order by run number
    :returns: (data_paths, runs) where:
        - data_paths is a list containing paths to all simulation runs in the dataset, NOT the actual simulated data
        - runs is a list containing one label per run
    """
    set_data_paths_runs, runs = [], []
    found_dataset = False

    for folder in dataset_path_raw.iterdir():
        if folder.is_dir():
            for file in folder.iterdir():
                if file.name == "pflotran.h5":
                    set_data_paths_runs.append((folder.name, file))
                    found_dataset = True
    # Sort the data and runs in ascending order
    set_data_paths_runs = sorted(set_data_paths_runs, key=lambda val: int(val[0].strip("RUN_")))
    runs = [data_path[0] for data_path in set_data_paths_runs]
    data_paths = [data_path[1] for data_path in set_data_paths_runs]
    if not found_dataset:
        raise ValueError(f"No dataset found in {dataset_path_raw}")

    return data_paths, runs
