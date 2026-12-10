"""
Fields of one datapoint, read straight from the raw data and the stage outputs of the run (no prepared dataset).

Per channel key (see `expand_property_names`):
- raw keys (p, k, i, t, ...) from RUN_<i>/pflotran.h5; inputs at t = 0, labels and PFLOTRAN velocities at the
  prediction time
- u, v: ambient Darcy velocity (no wells), cached in results/<run>/stage1/ambient_velocity/
- x, y: the velocity of ``velocity_source``: PFLOTRAN (truth), results/<run>/stage1/solver/velocity/ or
  results/<run>/stage1/cnn/velocity/
- 7: RWPT thermal prior (normalized), results/<run>/stage2/priors/

The CNN stages normalize with `build_info` (min / max over the given datapoints, saved as info.yaml next to the model).
"""

from pt_lgcnn.data import raw_loading as load
from pt_lgcnn.data.transforms import NormalizeTransform
from pt_lgcnn.stage1 import darcy
from pt_lgcnn.utils import logging as log  # noqa: F401
from pt_lgcnn.utils.utils_args import load_yaml
from dataclasses import dataclass, field
from pathlib import Path
import os
import re

import h5py
import numpy as np
import torch

AMBIENT_DIR = Path("stage1") / "ambient_velocity"  # (2, H, W) [x, y] m/year, reused in run/train mode
PRIOR_DIR = Path("stage2") / "priors"  # (H, W) normalized thermal prior (channel 7)
VELOCITY_KEYS = ("x", "y")
UNNORMALIZED = ("7",)  # the prior is already normalized by stage2


def velocity_dir(run_dir: Path, method: str) -> Path:
    """Stage1 velocities of ``method`` (solver | cnn): RUN_<i>.pt, (2, H, W) [x, y] in m/year."""
    return run_dir / "stage1" / method / "velocity"


def save_atomic(obj, path: Path) -> None:
    """torch.save via a temporary file, so an interrupted run leaves no half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


TIME_INIT = "   0 Time  0.00000E+00 y"
TIME_RE = re.compile(r"Time\s+([0-9.]+E[+-]?[0-9]+)\s+y", re.IGNORECASE)


def time_in_years(time_group: str) -> float:
    """Simulated time [y] of an HDF5 time group such as '  55 Time  2.75000E+01 y'."""
    match = TIME_RE.search(time_group)
    if not match:
        raise ValueError(f"No time in years in {time_group!r}")
    return float(match.group(1))


def get_time_prediction(data_path):
    """Return the HDF5 time group for the final prediction snapshot.

    Supports legacy PFLOTRAN dumps (e.g. 27.5 y) and DaRUS-converted runs (e.g. 10 y)
    by selecting the group with the largest parsed time, ignoring t=0.
    """
    best_key = None
    best_years = -1.0
    with h5py.File(data_path, "r") as file:
        for item in file.keys():
            match = TIME_RE.search(item)
            if not match:
                continue
            years = float(match.group(1))
            if years > best_years:
                best_years = years
                best_key = item
    if best_key is None or best_years <= 0.0:
        raise ValueError(f"Could not find a non-zero prediction time group in {data_path}")
    return best_key


def grid_of(data_raw: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """(dims, cell_size, resolution) of a raw dataset, from its inputs/settings.yaml (all converters write it)."""
    pflotran_settings = load_yaml(data_raw / "inputs" / "settings.yaml")
    total_size = np.array(pflotran_settings["grid"]["size"])
    dims = np.array(pflotran_settings["grid"]["ncells"])
    cell_size = total_size / dims
    return dims, cell_size, cell_size[0]


def expand_property_names(properties: str):
    translation = {
        "x": "Liquid X-Velocity [m_per_y]",
        "y": "Liquid Y-Velocity [m_per_y]",
        "u": darcy.KEY_X,  # computed from permeability and initial pressure
        "v": darcy.KEY_Y,
        "p": "Liquid Pressure [Pa]",
        "k": "Permeability X [m^2]",
        "i": "Material ID",
        "t": "Temperature [C]",
        "7": "RWPT-ThermalPrior",
    }
    possible_vars = ",".join(translation.keys())
    assert all((prop in possible_vars) for prop in properties), (
        f"input parameters have to be a string of characters, each of which is either {possible_vars}"
    )
    return [translation[prop] for prop in properties]


@dataclass
class RunData:
    """The raw dataset of a run and its stage outputs in ``run_dir`` (results/<run>)."""

    dataset_path: Path
    run_dir: Path
    velocity_source: str
    device: str | torch.device = "cpu"
    reuse_ambient: bool = True  # False (test mode): recompute the ambient velocity
    data_paths: list[Path] = field(init=False)
    runs: list[str] = field(init=False)

    def __post_init__(self):
        self.data_paths, self.runs = load.detect_datapoints(self.dataset_path)
        self.dims, self.cell_size, self.resolution = grid_of(self.dataset_path)
        assert self.dims[2] == 1, f"2D datasets only, got dims {self.dims}"
        self._sides = None
        self._time_prediction: dict[int, str] = {}
        self._solved: set[int] = set()  # ambient velocities solved by this process

    @classmethod
    def from_config(cls, config, mode: str = "train") -> "RunData":
        run_conf = config.run_configuration
        return cls(
            config.paths.datasets_raw / run_conf.dataset,
            config.paths.results / run_conf.run_name,
            run_conf.velocity_source,
            run_conf.device,
            reuse_ambient=mode != "test",
        )

    def check(self, indices: list[int]) -> None:
        bad = [i for i in indices if not 0 <= i < len(self.runs)]
        if bad:
            raise IndexError(f"datapoints {bad} out of range: {self.dataset_path} has {len(self.runs)} RUN_* folders")

    def time_prediction(self, index: int) -> str:
        if index not in self._time_prediction:
            self._time_prediction[index] = get_time_prediction(self.data_paths[index])
        return self._time_prediction[index]

    @property
    def sides(self) -> tuple[str, ...]:
        if self._sides is None:
            self._sides = darcy.dirichlet_sides(self.dataset_path)
        return self._sides

    def ambient_velocity(self, index: int) -> torch.Tensor:
        """(2, H, W) ambient Darcy velocity (no wells), solved once and cached (re-solved once per test run)."""
        path = self.run_dir / AMBIENT_DIR / f"{self.runs[index]}.pt"
        if (self.reuse_ambient or index in self._solved) and path.is_file():
            return torch.load(path)
        assert self.cell_size[0] == self.cell_size[1], f"Ambient velocity needs square cells, got {self.cell_size}"
        vx, vy = darcy.load_darcy_velocity(
            self.data_paths[index], TIME_INIT, self.dims, self.cell_size[0], self.sides, self.device
        )
        velocity = torch.stack([vx.squeeze(-1), vy.squeeze(-1)])
        save_atomic(velocity, path)
        self._solved.add(index)
        return velocity

    def stage1_velocity(self, index: int, method: str | None = None) -> torch.Tensor:
        """(2, H, W) stage1 output of ``method`` (default: ``velocity_source``)."""
        method = method or self.velocity_source
        path = velocity_dir(self.run_dir, method) / f"{self.runs[index]}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}: velocity_source: {method} needs stage1 first")
        return torch.load(path)

    def velocity(self, index: int) -> torch.Tensor:
        """(2, H, W) [x, y] velocity [m/year] of ``velocity_source``."""
        if self.velocity_source == "truth":
            return self.fields(index, list(VELOCITY_KEYS))
        return self.stage1_velocity(index)

    def prior(self, index: int) -> torch.Tensor:
        path = self.run_dir / PRIOR_DIR / f"{self.runs[index]}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}: the prior (channel 7) needs stage2 first")
        return torch.load(path)

    def fields(self, index: int, keys: list[str], *, labels: bool = False, truth_velocity: bool = False) -> torch.Tensor:
        """(C, H, W) physical fields of one datapoint, one per channel key.

        Inputs are read at t = 0, ``labels`` at the prediction time. x, y are the velocities of ``velocity_source``
        for inputs, PFLOTRAN for labels or with ``truth_velocity``.
        """
        names = expand_property_names("".join(keys))
        truth = labels or truth_velocity or self.velocity_source == "truth"
        raw = [name for key, name in zip(keys, names, strict=True)
               if key not in ("u", "v", "7") and (truth or key not in VELOCITY_KEYS)]
        time_prediction = self.time_prediction(index)
        data = load.load_raw_data(self.data_paths[index], time_prediction if labels else TIME_INIT, raw, self.dims,
                                  time_prediction) if raw else {}
        out = []
        for key, name in zip(keys, names, strict=True):
            if name in data:
                out.append(data[name].squeeze(-1))
            elif key in ("u", "v"):
                out.append(self.ambient_velocity(index)["uv".index(key)])
            elif key in VELOCITY_KEYS:
                out.append(self.stage1_velocity(index)[VELOCITY_KEYS.index(key)])
            else:
                out.append(self.prior(index))
        return torch.stack([f.float() for f in out])

    def build_info(self, indices: list[int], inputs: list[str], outputs: list[str]) -> dict:
        """Normalization info (Rescale with min / max over ``indices``) in the info.yaml layout.

        x, y always get the range of the PFLOTRAN velocities, the prior 7 is left unnormalized.
        """
        in_keys = [k for k in inputs if k not in UNNORMALIZED]
        lo: dict[str, float] = {}
        hi: dict[str, float] = {}
        for index in indices:
            for keys, fields in ((in_keys, self.fields(index, in_keys, truth_velocity=True)),
                                 (outputs, self.fields(index, outputs, labels=True))):
                for key, f in zip(keys, fields, strict=True):
                    lo[key] = min(lo.get(key, float("inf")), float(f.min()))
                    hi[key] = max(hi.get(key, float("-inf")), float(f.max()))
                shape = list(fields.shape[1:])

        def section(keys: list[str]) -> dict:
            return {
                name: {"min": 0.0, "max": 1.0, "norm": None, "index": n} if key in UNNORMALIZED
                else {"min": lo[key], "max": hi[key], "norm": "Rescale", "index": n}
                for n, (key, name) in enumerate(zip(keys, expand_property_names("".join(keys)), strict=True))
            }

        return {
            "Inputs": section(inputs),
            "Labels": section(outputs),
            "CellsSize": self.cell_size.tolist(),
            "CellsNumber": shape,
            "goal resolution": float(self.resolution),
        }

    def normalized(self, indices: list[int], inputs: list[str], outputs: list[str], info: dict):
        """Normalized (inputs, labels) per datapoint, lists of (C, H, W) tensors."""
        norm = NormalizeTransform(info)
        xs = [norm(self.fields(i, inputs), "Inputs") for i in indices]
        ys = [norm(self.fields(i, outputs, labels=True), "Labels") for i in indices]
        return xs, ys
