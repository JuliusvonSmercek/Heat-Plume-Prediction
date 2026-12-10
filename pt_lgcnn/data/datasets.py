"""In-memory datasets of normalized datapoints (full fields or cutouts) and their dataloaders."""

import enum
from pt_lgcnn.data.transforms import NormalizeTransform
from pt_lgcnn.utils import logging as log  # noqa: F401

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class DatasetType(enum.Enum):
    """Sign of the injection relative to the ambient temperature (picks the temperature colour scale)."""

    seasonal = 1
    steady_state_cooling = 2
    steady_state_heating = 3


def dataset_type(physical_parameters) -> DatasetType:
    """Heating, cooling or seasonal: injection temperatures all above, all at/below, or on both sides of ambient."""
    temps = physical_parameters.injection_temperature_C.values.values()
    ambient = physical_parameters.ambient_temperature_C
    if min(temps) > ambient:
        return DatasetType.steady_state_heating
    if max(temps) <= ambient:
        return DatasetType.steady_state_cooling
    return DatasetType.seasonal


class DataPoint(Dataset):
    """Normalized datapoints held in memory, one full-field sample each: lists of (C, H, W) inputs and labels
    plus their info.yaml dict."""

    def __init__(self, inputs: list[torch.Tensor], labels: list[torch.Tensor], info: dict):
        Dataset.__init__(self)
        if len(inputs) != len(labels):
            raise ValueError("Number of Inputs and labels does not match!")
        self.inputs = inputs
        self.labels = labels
        self.info = info
        self.norm = NormalizeTransform(self.info)

    @property
    def input_channels(self):
        return len(self.info["Inputs"])

    @property
    def output_channels(self):
        return len(self.info["Labels"])

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx]


class SimulationDatasetCuts(DataPoint):
    """Boxes of ``box_size`` px cut from the datapoints every ``skip_per_dir`` px per direction."""

    def __init__(
        self,
        inputs: list[torch.Tensor],
        labels: list[torch.Tensor],
        info: dict,
        skip_per_dir: int = 4,
        box_size: int = 64,
    ):
        DataPoint.__init__(self, inputs, labels, info)
        # Boxes are cut straight from the (C, H, W) tensors of the lists (views, no copy), so the full-field
        # evaluation of the train split can share them.
        shapes = {tuple(t.shape[1:]) for t in (*inputs, *labels)}
        assert len(shapes) == 1, f"inputs and labels should have the same spatial shape, got {shapes}"
        self.spatial_size = next(iter(shapes))
        self.n_dp = len(inputs)

        self.box_size = np.array([box_size, box_size])
        self.skip_per_dir = skip_per_dir

    def __len__(self):
        return (
            self.n_dp
            * (self.spatial_size[0] - self.box_size[0])
            * (self.spatial_size[1] - self.box_size[1])
            // self.skip_per_dir**2
        )

    def __getitem__(self, i):
        id, (row, col) = self.idx_to_pos(i)
        rows, cols = slice(row, row + self.box_size[0]), slice(col, col + self.box_size[1])
        return self.inputs[id][:, rows, cols], self.labels[id][:, rows, cols]

    def idx_to_pos(self, i):
        """(datapoint, (row, col) of the box corner) of box ``i``; consecutive boxes alternate the datapoint."""
        idx_mod = i % self.n_dp
        idx_div = i // self.n_dp
        return idx_mod, np.array(
            [
                ((idx_div * self.skip_per_dir) // (self.spatial_size[1] - self.box_size[1])) * self.skip_per_dir,
                (idx_div * self.skip_per_dir) % (self.spatial_size[1] - self.box_size[1]),
            ]
        )


def init_data(args: dict, splits: dict[str, tuple[list, list]], info: dict) -> dict[str, DataPoint]:
    """Datasets per split from normalized (inputs, labels); the train split as cutouts if ``bool_cutouts``."""
    datasets = {}
    for split, (inputs, labels) in splits.items():
        if split == "train" and args["bool_cutouts"] and args["case"] != "test":
            datasets[split] = SimulationDatasetCuts(
                inputs, labels, info, skip_per_dir=args["skip_per_dir"], box_size=args["len_box"]
            )
        else:
            datasets[split] = DataPoint(inputs, labels, info)
    return datasets


def construct_dataloader(batch_size: int, dataset: DataPoint, shuffle: bool, seed: int | None = None) -> DataLoader:
    """``seed`` gives the shuffle order (and worker seeds) its own RNG, independent of the global torch RNG."""
    effective_batch = min(len(dataset), batch_size)
    return DataLoader(
        dataset,
        batch_size=effective_batch,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        drop_last=len(dataset) > effective_batch,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,  # keeps the workers across epochs (about 10x faster than respawning)
        prefetch_factor=4,
    )
