"""DaRUS NPZ -> pflotran.h5 conversion: well signs, per-well rates, thickness and velocity scale."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np


class TestDarusConvert(unittest.TestCase):
    def test_injection_wells_are_negative(self):
        from pt_lgcnn.tools.convert_npz_dataset import wells_to_material_id

        wells = np.array([[0.0, -50.0], [30.0, 0.0]])  # DaRUS: injection < 0, extraction > 0
        np.testing.assert_array_equal(wells_to_material_id(wells), [[1, 7], [1, 1]])

    def test_convert_sim_fields(self):
        import h5py

        from pt_lgcnn.stage1 import darcy as av
        from pt_lgcnn.tools.convert_npz_dataset import TIME_INIT, convert_sim

        n = 6
        conductivity, head, thickness = np.full((n, n), 86.4), np.full((n, n), 480.0), np.full((n, n), 12.0)
        wells = np.zeros((n, n))
        wells[1, 2], wells[4, 3] = -86.4, 43.2  # m^3/d
        inputs = np.stack([conductivity, head, thickness, np.zeros((n, n)), np.zeros((n, n)), wells])
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "Sim_0.npz"
            np.savez(npz, inputs=inputs, interim_labels=np.zeros((2, n, n)), labels=np.full((4, n, n), 11.0))
            time_pred = "  20 Time  1.00000E+01 y"
            n_inject = convert_sim(
                npz, Path(tmp) / "RUN_0", time_pred=time_pred, source_label="unit", ambient_c=10.0, cell_size_m=2.0
            )
            with h5py.File(Path(tmp) / "RUN_0" / "pflotran.h5") as f:
                init = f[TIME_INIT]
                rate = np.array(init[av.KEY_WELL_RATE]).reshape(n, n)
                material = np.array(init["Material ID"]).reshape(n, n)
                k = np.array(init["Permeability X [m^2]"])
                self.assertEqual(init.attrs[av.ATTR_VELOCITY_SCALE], 2.0)
                np.testing.assert_allclose(np.array(init[av.KEY_THICKNESS]), 12.0)
                np.testing.assert_allclose(np.array(init["Temperature [C]"]), 10.0)
                np.testing.assert_allclose(np.array(f[time_pred]["Temperature [C]"]), 11.0)
        self.assertEqual(n_inject, 1)
        # transposed to (ny, nx); injection +, extraction -
        self.assertAlmostEqual(rate[2, 1], 86.4 / 86400)
        self.assertAlmostEqual(rate[3, 4], -43.2 / 86400)
        self.assertEqual(material[2, 1], 7)
        self.assertEqual(material[3, 4], 1)
        # k / mu(10 C) * rho g = K: the Darcy solve reproduces the conductivity
        np.testing.assert_allclose(k / av.water_viscosity(10.0) * 1000.0 * 9.81, 86.4 / 86400)


if __name__ == "__main__":
    unittest.main()
