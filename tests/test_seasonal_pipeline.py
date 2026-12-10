"""Seasonal pipeline smoke test (settings/test-seasonal.yaml)."""

from __future__ import annotations

import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from helpers import ROOT, run_pipeline

SMOKE_SEASONAL_OUT = Path(__file__).resolve().parent / "heatplume_seasonal_smoke"


class TestSeasonalPipelineSmoke(unittest.TestCase):
    def test_seasonal_yaml_minimal_pipeline(self):
        """Run settings/test-seasonal.yaml (1 epoch, 2 RUNs, tiny RWPT).

        stage2→3 with the PFLOTRAN velocities (velocity_source: truth) on CPU (1000², few HPs).
        """
        from pt_lgcnn.config.yaml_parser import parse_config

        config = parse_config(str(ROOT / "settings" / "test-seasonal.yaml"))
        raw = Path(config.paths.datasets_raw) / config.run_configuration.dataset
        if not (raw / "RUN_0" / "pflotran.h5").is_file():
            self.skipTest(f"seasonal dataset not available under {raw}")

        smoke_root = SMOKE_SEASONAL_OUT
        smoke_root.mkdir(parents=True, exist_ok=True)
        config.paths.results = smoke_root / "results"

        if not torch.cuda.is_available():
            config.run_configuration.device = "cpu"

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
            if str(config.run_configuration.device) == "cpu" or not torch.cuda.is_available():
                stack.enter_context(patch("torch.cuda.synchronize"))
            try:
                run_pipeline(config)
                run_dir = Path(config.paths.results) / config.run_configuration.run_name
                prior_train = (run_dir / "stage2" / "priors" / "RUN_0.pt").stat().st_mtime_ns
                # test run: only the test split (RUN_1) is recomputed
                config.run_configuration.pipeline = [{"stage2": "test"}, {"stage3": "test"}]
                run_pipeline(config)
            except Exception as exc:  # noqa: BLE001
                self.fail(f"seasonal smoke pipeline failed: {exc}")

        self.assertEqual((run_dir / "stage2" / "priors" / "RUN_0.pt").stat().st_mtime_ns, prior_train)
        self.assertTrue((run_dir / "stage2" / "priors" / "RUN_1.pt").is_file())
        self.assertTrue((run_dir / "stage2" / "RUN_0" / "thermal_prior_vs_true_error.yaml").is_file())
        self.assertTrue((run_dir / "config.yaml").is_file())
        self.assertTrue((run_dir / "stage3" / "model.pt").is_file())


if __name__ == "__main__":
    unittest.main()
