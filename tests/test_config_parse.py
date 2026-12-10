"""Config parse smoke tests."""

from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestConfigParse(unittest.TestCase):
    def test_parse_template_yaml(self):
        from pt_lgcnn.config.yaml_parser import parse_config

        config = parse_config(str(ROOT / "settings" / "template.yaml"))
        self.assertEqual(config.run_configuration.run_name, "template_name")
        self.assertTrue(any("stage2" in action for action in config.run_configuration.pipeline))
        self.assertEqual(config.general_configuration.physical_parameters.duration_years, 27.5)
        self.assertTrue(config.general_configuration.stage2.general.visualize)
        self.assertEqual(config.run_configuration.velocity_source, "solver")
        self.assertTrue(config.general_configuration.stage1.general.visualize)


    def test_training_fields_mandatory(self):
        from pt_lgcnn.config.yaml_includes import load_yaml_with_includes
        from pt_lgcnn.config.yaml_parser import MLStageConfig

        stage = load_yaml_with_includes(ROOT / "settings" / "template.yaml")["general_configuration"]["stage3"]
        for key in ("epochs", "weight_decay", "early_stop_patience_multiplier"):
            training = {k: v for k, v in stage["training"].items() if k != key}
            with self.subTest(key=key), self.assertRaises(ValueError):
                MLStageConfig.model_validate({**stage, "training": training})


    def test_stage_datapoints_and_prep_path_rejected(self):
        # the split is global now and datasets_prep is gone: old sections must fail instead of being ignored
        from pt_lgcnn.config.yaml_includes import load_yaml_with_includes
        from pt_lgcnn.config.yaml_parser import AppConfig, MLStageConfig

        data = load_yaml_with_includes(ROOT / "settings" / "template.yaml")
        stage3 = data["general_configuration"]["stage3"]
        with self.assertRaises(ValueError):
            MLStageConfig.model_validate({**stage3, "datapoints": data["general_configuration"]["datapoints"]})
        with self.assertRaises(ValueError):
            AppConfig.model_validate({**data, "paths": {**data["paths"], "datasets_prep": "./datasets_prep"}})

    def test_removed_keys_rejected(self):
        # resolution_m (comes from the dataset grid), thickness_field_scale, the RWPT acceptance iteration and network: unet are gone
        from pt_lgcnn.config.yaml_includes import load_yaml_with_includes
        from pt_lgcnn.config.yaml_parser import PhysicalParameters, SimulationGeneral, UNetParameters

        gen = load_yaml_with_includes(ROOT / "settings" / "template.yaml")["general_configuration"]
        for model, data, key, value in (
            (PhysicalParameters, gen["physical_parameters"], "resolution_m", 5.0),
            (PhysicalParameters, gen["physical_parameters"], "thickness_field_scale", 0.7),
            (SimulationGeneral, gen["stage2"]["general"], "acceptance_grid_fractions", [1.0]),
            (UNetParameters, gen["stage3"]["model_parameters"], "network", "unet"),
        ):
            model.model_validate(data)
            with self.subTest(key=key), self.assertRaises(ValueError):
                model.model_validate({**data, key: value})

    def test_pipeline_modes_match_velocity_source(self):
        from pt_lgcnn.config.yaml_includes import load_yaml_with_includes
        from pt_lgcnn.config.yaml_parser import AppConfig

        data = load_yaml_with_includes(ROOT / "settings" / "template.yaml")

        def config(source: str, pipeline: list[dict], **stage1):
            run = {**data["run_configuration"], "velocity_source": source, "pipeline": pipeline}
            general = {**data["general_configuration"], "stage1": {**data["general_configuration"]["stage1"], **stage1}}
            return AppConfig.model_validate({**data, "run_configuration": run, "general_configuration": general})

        config("solver", [{"stage1": "train"}, {"stage2": "train"}, {"stage3": "train"}, {"stage1": "test"}])
        config("cnn", [{"stage1": "train"}, {"stage2": "test"}, {"stage3": "test"}])
        for source, pipeline in (
            ("solver", [{"stage1": "hopt"}]),  # nothing to optimize
            ("cnn", [{"stage1": "run"}]),
            ("truth", [{"stage2": "run"}]),  # renamed to train
            ("truth", [{"stage2": "hopt"}]),
            ("truth", [{"clean": "data_prep"}]),
        ):
            with self.subTest(source=source, pipeline=pipeline), self.assertRaises(ValueError):
                config(source, pipeline)
        with self.assertRaises(ValueError):  # cnn needs the U-Net sections
            config("cnn", [{"stage1": "train"}], model_parameters=None)

    def test_datapoints_for_mode(self):
        from pt_lgcnn.config.yaml_parser import Datapoints

        datapoints = Datapoints(train=[4, 0], validation=[2], test=[3, 1])
        self.assertEqual(datapoints.for_mode("train"), [0, 2, 4])  # never the test split, in every stage
        self.assertEqual(datapoints.for_mode("test"), [1, 3])
        with self.assertRaises(ValueError):  # a train datapoint must not be validated / tested on
            Datapoints(train=[0, 1], validation=[2], test=[1])


class TestYamlIncludes(unittest.TestCase):
    def test_include_key_merges_docs(self):
        from pt_lgcnn.config.yaml_includes import load_yaml_with_includes

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "injection_temp.yaml").write_text(
                "time_unit: year\nvalues:\n  0.0: 11.0\n  1.0: 11.0\n", encoding="utf-8"
            )
            (root / "stage1.yaml").write_text(
                textwrap.dedent(
                    """\
                    datapoints: {train: [0], validation: [1], test: [2]}
                    general: {epochs: 20, visualize: true}
                    """
                ),
                encoding="utf-8",
            )
            (root / "main.yaml").write_text(
                textwrap.dedent(
                    """\
                    stage1:
                      include: ./stage1.yaml
                    injection_temperature_C:
                      include: ./injection_temp.yaml
                    """
                ),
                encoding="utf-8",
            )

            data = load_yaml_with_includes(root / "main.yaml")
            self.assertEqual(data["stage1"]["general"]["epochs"], 20)
            self.assertEqual(data["injection_temperature_C"]["values"][0.0], 11.0)

    def test_circular_include_raises(self):
        from pt_lgcnn.config.yaml_includes import load_yaml_with_includes

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.yaml").write_text("include: ./b.yaml\n", encoding="utf-8")
            (root / "b.yaml").write_text("include: ./a.yaml\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_yaml_with_includes(root / "a.yaml")
            self.assertIn("Circular", str(ctx.exception))

    def test_missing_include_raises(self):
        from pt_lgcnn.config.yaml_includes import load_yaml_with_includes

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.yaml").write_text("include: ./missing.yaml\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                load_yaml_with_includes(root / "main.yaml")


if __name__ == "__main__":
    unittest.main()
