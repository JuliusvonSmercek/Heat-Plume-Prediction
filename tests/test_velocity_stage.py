"""Stage1 (Darcy solve and U-Net velocity with the wells) end to end on a tiny synthetic dataset."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
T0 = "   0 Time  0.00000E+00 y"
T_PRED = "   1 Time  2.75000E+01 y"


class TestVelocityStage(unittest.TestCase):
    def setUp(self):
        from pt_lgcnn.stage1 import darcy as av

        self.av = av
        # fields are (n0, n1) like load_raw_data with ncells [n0, n1, 1]; the solver's x is axis 1, y axis 0
        self.h, self.n0, self.n1 = 5.0, 30, 40
        yy, xx = np.meshgrid((np.arange(self.n0) + 0.5) * self.h, (np.arange(self.n1) + 0.5) * self.h, indexing="ij")
        self.grad_x, self.grad_y = 10.0, -30.0  # [Pa/m]
        self.pressure = 1e5 + self.grad_x * xx + self.grad_y * yy
        self.k = 1e-10

    def _write_dataset(self, root: Path, heterogeneous: bool = False) -> Path:
        """Two runs (RUN_1 with one well); ``heterogeneous``: varying k and "PFLOTRAN" velocity, so the U-Net
        inputs and labels have a range to normalize."""
        import h5py

        dataset = root / "synthetic"
        (dataset / "inputs").mkdir(parents=True)
        (dataset / "inputs" / "settings.yaml").write_text(
            yaml.safe_dump({"grid": {"size": [self.n0 * self.h, self.n1 * self.h, self.h], "ncells": [self.n0, self.n1, 1]}})
        )
        darcy = -self.k / self.av.water_viscosity(10.6) * self.av.SECONDS_PER_YEAR
        shape = (self.n0, self.n1)
        factor = 1 + 0.5 * np.sin(np.arange(self.n1) / 5.0)[None, :] * np.ones(shape) if heterogeneous else np.ones(shape)
        for run, wells in (("RUN_0", []), ("RUN_1", [(15, 20)])):
            material = np.ones(shape)
            for cell in wells:
                material[cell] = 2
            (dataset / run).mkdir()
            with h5py.File(dataset / run / "pflotran.h5", "w") as f:
                f[f"{T0}/Permeability X [m^2]"] = (self.k * factor).ravel()
                f[f"{T0}/Liquid Pressure [Pa]"] = self.pressure.ravel()
                f[f"{T0}/Temperature [C]"] = np.full(shape, 10.6).ravel()
                f[f"{T0}/Material ID"] = material.ravel()
                # "PFLOTRAN" velocity = ambient Darcy flow (no wells)
                f[f"{T_PRED}/Liquid X-Velocity [m_per_y]"] = (darcy * self.grad_x * factor).ravel()
                f[f"{T_PRED}/Liquid Y-Velocity [m_per_y]"] = (darcy * self.grad_y * factor).ravel()
        return dataset

    def _config(self, root: Path, dataset: Path, source: str = "solver", test: list[int] | None = None):
        from pt_lgcnn.config.yaml_includes import load_yaml_with_includes
        from pt_lgcnn.config.yaml_parser import AppConfig

        data = load_yaml_with_includes(ROOT / "settings" / "template.yaml")
        data["run_configuration"].update(run_name="velocity_test", dataset=dataset.name, device="cpu", velocity_source=source)
        data["run_configuration"]["pipeline"] = []
        gen = data["general_configuration"]
        gen["datapoints"] = {"train": [0], "validation": [1], "test": [1] if test is None else test}
        gen["stage1"]["general"].update(visualize=False, visualize_epochs=False)
        # tiny U-Net on full fields (the grid is smaller than len_box)
        gen["stage1"]["training"].update(epochs=1)
        gen["stage1"]["model_parameters"].update(batchsize=1, depth=2, init_features=4, kernel_size=3, bool_cutouts=False)
        data["paths"] = {"datasets_raw": str(dataset.parent), "results": str(root / "results")}
        return AppConfig.model_validate(data)

    def test_run_writes_velocities_and_metrics(self):
        from pt_lgcnn.data.run_data import RunData
        from pt_lgcnn.stage1.main import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, self._write_dataset(root))
            run(config, "train")

            stage1 = root / "results" / "velocity_test" / "stage1" / "solver"
            measurements = yaml.safe_load((stage1 / "measurements.yaml").read_text())
            # no wells: the solve is exact; one well: it differs from the ambient "truth"
            self.assertLess(measurements["runs"]["RUN_0"]["x"]["mae_m_per_y"], 1e-3)
            self.assertLess(measurements["runs"]["RUN_0"]["y"]["mae_m_per_y"], 1e-3)
            self.assertGreater(measurements["runs"]["RUN_1"]["x"]["max_abs_m_per_y"], 1.0)
            self.assertIn("mean", measurements)

            data = RunData.from_config(config)
            velocity = data.stage1_velocity(1)
            self.assertEqual(tuple(velocity.shape), (2, self.n0, self.n1))
            # the well pushes water outwards: x velocity left of it below, right of it above the ambient value
            ambient_x = data.stage1_velocity(0)[0, 0, 0].item()
            self.assertLess(velocity[0, 15, 17].item(), ambient_x)
            self.assertGreater(velocity[0, 15, 23].item(), ambient_x)
            for suffix in ("x_solved.yaml", "x_true.yaml", "x_error.yaml", "y_error.yaml"):
                self.assertTrue((stage1 / "RUN_1" / f"velocity_{suffix}").is_file(), suffix)

    def test_test_mode_only_test_datapoints(self):
        from pt_lgcnn.stage1.main import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, self._write_dataset(root), test=[1])
            run(config, "test")
            velocities = root / "results" / "velocity_test" / "stage1" / "solver" / "velocity"
            self.assertEqual(sorted(p.name for p in velocities.iterdir()), ["RUN_1.pt"])

    def test_cnn_then_solver_side_by_side(self):
        from pt_lgcnn.__main__ import clean_target
        from pt_lgcnn.stage1.main import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root, heterogeneous=True)
            config = self._config(root, dataset, source="cnn")
            run(config, "train")
            stage1 = root / "results" / "velocity_test" / "stage1"
            for name in ("model.pt", "info.yaml", "measurements.yaml", "velocity_measurements.yaml",
                         "velocity/RUN_0.pt", "velocity/RUN_1.pt"):
                self.assertTrue((stage1 / "cnn" / name).is_file(), name)
            self.assertFalse((stage1 / "ambient_velocity").exists())  # inputs p, k, i: no ambient solve needed
            info = yaml.safe_load((stage1 / "cnn" / "info.yaml").read_text())
            self.assertEqual(list(info["Labels"]), ["Liquid X-Velocity [m_per_y]", "Liquid Y-Velocity [m_per_y]"])

            # switching to the solver keeps the U-Net and its velocities
            solver = self._config(root, dataset, source="solver")
            clean_target(solver, "results-stage1")
            run(solver, "train")
            self.assertTrue((stage1 / "cnn" / "model.pt").is_file())
            self.assertTrue((stage1 / "solver" / "velocity" / "RUN_1.pt").is_file())

            # test run of the U-Net: only the test split, measurements merged
            run(config, "test")
            measurements = yaml.safe_load((stage1 / "cnn" / "measurements.yaml").read_text())
            self.assertEqual(set(measurements["loss"]), {"train", "val", "test"})

    def test_ambient_velocity_cached(self):
        from unittest import mock

        from pt_lgcnn.data.run_data import RunData

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = self._write_dataset(root)
            with mock.patch.object(self.av, "solve_darcy_velocity", wraps=self.av.solve_darcy_velocity) as solve:
                train = RunData(dataset, root / "results", "cnn")
                first, second = train.ambient_velocity(0), train.ambient_velocity(0)
                self.assertEqual(solve.call_count, 1)
                test = RunData(dataset, root / "results", "cnn", reuse_ambient=False)  # re-solved once per test run
                test.ambient_velocity(0), test.ambient_velocity(0)
                self.assertEqual(solve.call_count, 2)
            self.assertEqual(tuple(first.shape), (2, self.n0, self.n1))
            np.testing.assert_allclose(first.numpy(), second.numpy())

    def test_stage2_needs_stage1_output(self):
        from pt_lgcnn.data.run_data import RunData

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = RunData(self._write_dataset(root), root / "results", "solver")
            with self.assertRaises(FileNotFoundError):
                data.velocity(0)


if __name__ == "__main__":
    unittest.main()
