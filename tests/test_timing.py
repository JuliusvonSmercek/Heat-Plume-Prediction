"""timing.yaml: seconds per pipeline stage, measured in main."""

from __future__ import annotations

import unittest
from types import SimpleNamespace


class TestTimingReport(unittest.TestCase):
    def test_report_has_stage_seconds_and_total(self):
        from pt_lgcnn.__main__ import _timing_report

        run = SimpleNamespace(
            run_name="unit",
            dataset="seasonal",
            device="cpu",
            velocity_source="cnn",
            pipeline=[{"clean": "results-stage1"}, {"stage1": "train"}, {"stage2": "train"}, {"stage3": "train"}],
        )
        config = SimpleNamespace(run_configuration=run)
        stages = {"stage1_train": 12.5, "stage2_train": 3.0, "stage3_train": 40.0}
        report = _timing_report(config, "settings/x.yaml", stages, 60.1234)
        self.assertEqual(report["stages_s"], stages)
        self.assertEqual(report["total_s"], 60.123)
        self.assertEqual(report["velocity_source"], "cnn")
        self.assertEqual(report["pipeline"][1], "stage1: train")
        self.assertEqual(report["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
