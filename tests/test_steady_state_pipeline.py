"""Steady-state pipeline smoke test (settings/test-steady-state-large.yaml)."""

from __future__ import annotations

import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from helpers import ROOT, run_pipeline

SMOKE_STEADY_OUT = Path(__file__).resolve().parent / "heatplume_steady_smoke"


class TestSteadyStatePipelineSmoke(unittest.TestCase):
    def test_steady_state_yaml_minimal_pipeline(self):
        """Run settings/test-steady-state-large.yaml (1 epoch, tiny RWPT).

        Artifacts under tests/heatplume_steady_smoke/ (not cleaned up).
        stage1 (Darcy solve with the wells) → stage2 → stage3; 2560² / 100 HPs needs CUDA.
        """
        from pt_lgcnn.config.yaml_parser import parse_config

        config = parse_config(str(ROOT / "settings" / "test-steady-state-large.yaml"))
        raw = Path(config.paths.datasets_raw) / config.run_configuration.dataset
        if not (raw / "RUN_1" / "pflotran.h5").is_file():
            self.skipTest(f"steady-state-large dataset not available under {raw}")

        smoke_root = SMOKE_STEADY_OUT
        smoke_root.mkdir(parents=True, exist_ok=True)
        config.paths.results = smoke_root / "results"

        if not torch.cuda.is_available():
            self.skipTest("steady-state-large smoke needs CUDA (2560² Darcy solve and RWPT)")
        config.run_configuration.device = "cuda:0"

        def _cpu_safe_dataloader(batchsize: int, dataset, shuffle: bool = True, seed: int | None = None):
            return DataLoader(
                dataset,
                batch_size=min(len(dataset), batchsize),
                shuffle=shuffle,
                drop_last=False,
                num_workers=0,
            )

        with ExitStack() as stack:
            stack.enter_context(patch("pt_lgcnn.unet.trainer.visualize_outputs"))
            stack.enter_context(patch("pt_lgcnn.stage2.main.run_visualization"))
            stack.enter_context(
                patch("pt_lgcnn.unet.training.construct_dataloader", side_effect=_cpu_safe_dataloader)
            )
            try:
                run_pipeline(config)
            except Exception as exc:  # noqa: BLE001
                self.fail(f"steady-state smoke pipeline failed: {exc}")

        run_dir = Path(config.paths.results) / config.run_configuration.run_name
        self.assertTrue((run_dir / "stage1" / "solver" / "measurements.yaml").is_file())
        self.assertTrue((run_dir / "config.yaml").is_file())
        self.assertTrue((run_dir / "stage3" / "model.pt").is_file())


if __name__ == "__main__":
    unittest.main()
