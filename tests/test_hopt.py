"""Optuna hopt wiring: YAML → trial folders → solver args."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class TestResolveOptimizer(unittest.TestCase):
    def test_known_names(self):
        from torch.optim import SGD, Adam, AdamW

        from pt_lgcnn.unet.trainer import resolve_optimizer

        self.assertIs(resolve_optimizer("AdamW"), AdamW)
        self.assertIs(resolve_optimizer("adam"), Adam)
        self.assertIs(resolve_optimizer("SGD"), SGD)

    def test_unknown_raises(self):
        from pt_lgcnn.unet.trainer import resolve_optimizer

        with self.assertRaises(ValueError):
            resolve_optimizer("LBFGS")


class TestHoptConfigParse(unittest.TestCase):
    def test_template_hopt_has_n_trials(self):
        from pt_lgcnn.config.yaml_parser import parse_config

        config = parse_config(str(ROOT / "settings" / "template.yaml"))
        self.assertEqual(config.general_configuration.stage3.hopt_parameters.n_trials, 100)
        self.assertIn(3, config.general_configuration.stage3.hopt_parameters.kernel_size)

    def test_seasonal_pflotran_hopt_space(self):
        from pt_lgcnn.config.yaml_parser import parse_config

        config = parse_config(str(ROOT / "settings" / "seasonal_hopt.yaml"))
        hopt = config.general_configuration.stage3.hopt_parameters
        self.assertIsNotNone(hopt)
        self.assertEqual(hopt.n_trials, 40)
        self.assertEqual(hopt.kernel_size, [3, 5])
        self.assertEqual(hopt.depth, [2, 3, 4])
        self.assertEqual(hopt.init_features, [32, 64, 128])
        self.assertTrue(any(action.get("stage3") == "hopt" for action in config.run_configuration.pipeline))


class TestHoptTrialFolders(unittest.TestCase):
    def test_each_trial_gets_own_folder_and_params(self):
        from pt_lgcnn.config.yaml_parser import parse_config
        from pt_lgcnn.unet.stage import stage_cnn

        config = parse_config(str(ROOT / "settings" / "seasonal_hopt.yaml"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config.paths.results = tmp_path / "results"
            config.paths.datasets_raw = tmp_path / "raw"
            config.run_configuration.run_name = "hopt_unit"
            config.general_configuration.stage3.hopt_parameters.n_trials = 2
            config.general_configuration.stage3.general.visualize = False

            seen_destinations: list[Path] = []

            seen_channels: set[tuple[str, str]] = set()

            def fake_training(args: dict, info: dict, splits: dict) -> float:
                seen_destinations.append(Path(args["destination"]))
                seen_channels.add((args["inputs"], args["outputs"]))
                # Assert solver-facing knobs are present for every trial
                for key in (
                    "depth",
                    "init_features",
                    "kernel_size",
                    "optimizer",
                    "batchsize",
                    "train_loss",
                    "activation_fct",
                    "norm",
                    "stride",
                    "dilation",
                    "repeat_inner",
                    "bool_cutouts",
                    "len_box",
                    "skip_per_dir",
                    "inputs",
                    "outputs",
                ):
                    self.assertIn(key, args, msg=f"missing {key}")
                self.assertTrue(args["destination"].is_dir())
                self.assertTrue((args["destination"] / "trial_params.yaml").is_file())
                return 0.42 + len(seen_destinations) * 0.01

            stage3 = config.paths.results / config.run_configuration.run_name / "stage3"
            with (
                patch("pt_lgcnn.unet.stage.training", side_effect=fake_training),
                patch("pt_lgcnn.unet.stage.prepare_data", return_value=({}, {})) as prepare,
            ):
                best = stage_cnn(config, config.general_configuration.stage3, "stage3", "hopt", None, stage3)
            # trials with the same input / output channels share the prepared data
            self.assertEqual(prepare.call_count, len(seen_channels))
            self.assertEqual(best, seen_destinations[0])  # lowest val_loss
            self.assertEqual(len(seen_destinations), 2)
            self.assertEqual(len({d.resolve() for d in seen_destinations}), 2)
            for dest in seen_destinations:
                self.assertTrue(dest.name.startswith("trial_"))
                self.assertTrue((dest / "trial_result.yaml").is_file())
            self.assertTrue((stage3 / "optuna_study.db").is_file())
            self.assertTrue((stage3 / "best_trial.yaml").is_file())


class TestPrepareData(unittest.TestCase):
    def test_training_never_reads_the_test_split(self):
        from pt_lgcnn.config.yaml_parser import Datapoints
        from pt_lgcnn.unet.training import prepare_data

        class FakeData:
            def __init__(self):
                self.read: list[int] = []

            def build_info(self, indices, inputs, outputs):
                self.read += indices
                return {"stats_from": list(indices)}

            def normalized(self, indices, inputs, outputs, info):
                self.read += indices
                return [indices], [indices]

        data = FakeData()
        args = {"case": "train", "inputs": "pk", "outputs": "t",
                "datapoints": Datapoints(train=[0, 1], validation=[2], test=[3, 4])}
        info, splits = prepare_data(args, data)
        self.assertEqual(info["stats_from"], [0, 1, 2])
        self.assertEqual(set(splits), {"train", "val"})
        self.assertNotIn(3, data.read)
        self.assertNotIn(4, data.read)


class TestTrialFolderName(unittest.TestCase):
    def test_includes_architecture_knobs(self):
        from pt_lgcnn.unet.stage import _trial_folder_name

        name = _trial_folder_name(7, {"depth": 3, "init_features": 64, "kernel_size": 5, "batchsize": 20})
        self.assertEqual(name, "trial_0007_d3_f64_k5_bs20")


if __name__ == "__main__":
    unittest.main()
