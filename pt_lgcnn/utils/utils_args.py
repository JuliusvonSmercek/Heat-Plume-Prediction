from pt_lgcnn.utils import logging as log  # noqa: F401
from pathlib import Path

import numpy as np
import yaml
from torch import Tensor


def check_model_avail(args: dict):
    # model, destination
    if not (args["model"] / "model.pt").exists():
        raise FileNotFoundError(f"model.pt not found in {args['model']}")
    if not (args["model"] / "info.yaml").exists():
        raise FileNotFoundError(f"info.yaml not found in {args['model']}")


def load_yaml(path: Path, **kwargs) -> dict:
    with open(path) as file:
        args = yaml.safe_load(file, **kwargs)
    return args


def convert_to_python_datatypes(data):
    """Tensors, numpy values and Paths (also nested in dicts / lists) as plain Python types for YAML."""
    if isinstance(data, Tensor):
        return data.item() if data.numel() == 1 else data.tolist()
    elif isinstance(data, (np.ndarray, np.generic)):
        return data.item() if np.isscalar(data) else data.tolist()
    elif isinstance(data, Path):
        return str(data)
    elif isinstance(data, dict):
        return {k: convert_to_python_datatypes(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return [convert_to_python_datatypes(v) for v in data]
    else:
        return data


def save_yaml(args: dict, destination_file):
    with open(destination_file, "w") as file:
        yaml.dump(convert_to_python_datatypes(args), file, default_flow_style=False)
