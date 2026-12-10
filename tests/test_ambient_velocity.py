"""Darcy velocity solver (channels u, v; stage1 velocity with the wells) on small analytic cases."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


class TestDarcyVelocity(unittest.TestCase):
    def setUp(self):
        from pt_lgcnn.stage1 import darcy as av

        self.av = av
        self.h = 5.0
        ny, nx = 40, 30
        yc = (np.arange(ny) + 0.5) * self.h
        xc = (np.arange(nx) + 0.5) * self.h
        yy, xx = np.meshgrid(yc, xc, indexing="ij")
        self.grad_y, self.grad_x = -30.0, 10.0  # [Pa/m]
        self.pressure = 1e5 + self.grad_y * yy + self.grad_x * xx
        self.shape = (ny, nx)

    def test_homogeneous_is_darcy(self):
        k, mu = 1e-10, self.av.water_viscosity(10.6)
        vx, vy = self.av.solve_darcy_velocity(np.full(self.shape, k), self.pressure, mu, self.h, device="cpu")
        darcy = -k / mu * self.av.SECONDS_PER_YEAR
        torch.testing.assert_close(vx, torch.full(self.shape, darcy * self.grad_x), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(vy, torch.full(self.shape, darcy * self.grad_y), rtol=1e-5, atol=1e-6)

    def test_nonlinear_initial_pressure(self):
        # p = plane + c*x*y is harmonic and linear along every edge, so the discrete solution is exact
        k, mu, c = 1e-10, self.av.water_viscosity(10.6), 0.05  # c [Pa/m^2]
        ny, nx = self.shape
        yc = (np.arange(ny) + 0.5) * self.h
        xc = (np.arange(nx) + 0.5) * self.h
        yy, xx = np.meshgrid(yc, xc, indexing="ij")
        vx, vy = self.av.solve_darcy_velocity(
            np.full(self.shape, k), self.pressure + c * xx * yy, mu, self.h, device="cpu"
        )
        darcy = -k / mu * self.av.SECONDS_PER_YEAR
        torch.testing.assert_close(vx.double(), torch.from_numpy(darcy * (self.grad_x + c * yy)), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(vy.double(), torch.from_numpy(darcy * (self.grad_y + c * xx)), rtol=1e-4, atol=1e-4)

    def test_heterogeneous_conserves_mass(self):
        rng = np.random.default_rng(0)
        k = 10 ** rng.uniform(-11, -9, self.shape)
        vx, vy = self.av.solve_darcy_velocity(
            k, self.pressure, self.av.water_viscosity(10.6), self.h, sides=("south", "north"), device="cpu"
        )
        # no flow through west/east: the mean y flux is the same through every row
        flux_per_row = vy.double().sum(dim=1)
        torch.testing.assert_close(flux_per_row, flux_per_row.mean().expand_as(flux_per_row), rtol=1e-3, atol=0)
        self.assertGreater(vx.abs().max().item(), 0.0)

    def test_well_gives_radial_flow(self):
        # one injecting well in still water: 2D radial flow q(r) = Q / (2 pi r b) around it
        n, k, mu, rate, thickness = 81, 1e-10, self.av.water_viscosity(10.6), 1e-3, 5.0
        source = np.zeros((n, n))
        source[n // 2, n // 2] = rate
        vx, vy = self.av.solve_darcy_velocity(
            np.full((n, n), k), np.full((n, n), 1e5), mu, self.h, source_m3_per_s=source, thickness=thickness,
            device="cpu",
        )
        for cells in (8, 16):  # closer to the well the cell average of the face fluxes is a few % high
            r = cells * self.h
            expected = rate / (2 * np.pi * r * thickness) * self.av.SECONDS_PER_YEAR
            self.assertAlmostEqual(vx[n // 2, n // 2 + cells].item() / expected, 1.0, delta=0.02)
            self.assertAlmostEqual(-vy[n // 2 - cells, n // 2].item() / expected, 1.0, delta=0.02)
        torch.testing.assert_close(vx, -vx.flip(1))  # symmetric around the well

    def test_thickness_field_matches_scalar(self):
        # a constant thickness field is the scalar case; the well velocity scales with 1 / b
        n, k, mu = 41, 1e-10, self.av.water_viscosity(10.6)
        source = np.zeros((n, n))
        source[n // 2, n // 2] = 1e-3
        args = (np.full((n, n), k), np.full((n, n), 1e5), mu, self.h)
        scalar = self.av.solve_darcy_velocity(*args, source_m3_per_s=source, thickness=4.0, device="cpu")
        field = self.av.solve_darcy_velocity(*args, source_m3_per_s=source, thickness=np.full((n, n), 4.0), device="cpu")
        thin = self.av.solve_darcy_velocity(*args, source_m3_per_s=source, thickness=2.0, device="cpu")
        for a, b, c in zip(scalar, field, thin, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(c, 2 * a, rtol=1e-5, atol=1e-6)

    def test_per_well_rates_thickness_and_velocity_scale(self):
        # DaRUS layout: per-well max rates (+ injection, - extraction), a thickness field and a velocity scale
        import h5py

        t0 = "   0 Time  0.00000E+00 y"
        n, k = 41, 1e-10
        well_rate = np.zeros((n, n))
        well_rate[20, 10], well_rate[20, 30] = 2e-3, -1e-3
        material = np.where(well_rate > 0, 7, 1)
        thickness = np.linspace(5.0, 15.0, n)[None, :].repeat(n, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pflotran.h5"
            with h5py.File(path, "w") as f:
                group = f.create_group(t0)
                group["Permeability X [m^2]"] = np.full((n, n), k).ravel()
                group["Liquid Pressure [Pa]"] = np.full((n, n), 1e5).ravel()
                group["Temperature [C]"] = np.full((n, n), 10.0).ravel()
                group["Material ID"] = material.ravel()
                group[self.av.KEY_WELL_RATE] = well_rate.ravel()
                group[self.av.KEY_THICKNESS] = thickness.ravel()
                group.attrs[self.av.ATTR_VELOCITY_SCALE] = 2.0
            vx, vy = self.av.load_darcy_velocity(
                path, t0, (n, n, 1), self.h, device="cpu",
                injection_rate_m3_per_s=0.5, max_injection_rate_m3_per_s=2.0, thickness=99.0,
            )
        ex, ey = self.av.solve_darcy_velocity(
            np.full((n, n), k), np.full((n, n), 1e5), self.av.water_viscosity(10.0), self.h,
            source_m3_per_s=well_rate * 0.25, thickness=thickness, device="cpu",
        )
        torch.testing.assert_close(vx.squeeze(-1), 2 * ex)
        torch.testing.assert_close(vy.squeeze(-1), 2 * ey)
        self.assertGreater(vx[20, 12].item(), 0)  # away from the injection well
        self.assertGreater(vx[20, 28].item(), 0)  # towards the extraction well

    def test_rate_at_prediction_time(self):
        from pt_lgcnn.config.yaml_parser import TimeSeriesParam

        series = TimeSeriesParam(time_unit="year", values={0.0: 1.0, 0.5: 3.0, 1.0: 5.0})
        self.assertAlmostEqual(series.at(0.0), 1.0)
        self.assertAlmostEqual(series.at(0.25), 2.0)
        self.assertAlmostEqual(series.at(27.5), 3.0)
        self.assertAlmostEqual(series.at(10.0), 5.0)  # end of a year, as in convert_injection_config

    def test_water_viscosity(self):
        # IFC-67 reference values (PFLOTRAN default water EOS)
        self.assertAlmostEqual(self.av.water_viscosity(10.6), 1.2781e-3, delta=1e-7)
        self.assertAlmostEqual(self.av.water_viscosity(10.0), 1.2995e-3, delta=1e-7)

    def test_dirichlet_sides(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp)
            self.assertEqual(self.av.dirichlet_sides(dataset), self.av.SIDES)
            (dataset / "inputs").mkdir()
            (dataset / "inputs" / "pflotran.in").write_text(
                "REGION west\n  FILE west.ex\nEND\n"
                "BOUNDARY_CONDITION\n  FLOW_CONDITION initial\n  REGION north\n/\n"
                "BOUNDARY_CONDITION\n  FLOW_CONDITION initial\n  REGION south # inflow\n/\n"
            )
            self.assertEqual(self.av.dirichlet_sides(dataset), ("south", "north"))

    def test_channel_letters(self):
        from pt_lgcnn.data.run_data import expand_property_names

        self.assertEqual(expand_property_names("uv"), [self.av.KEY_X, self.av.KEY_Y])


if __name__ == "__main__":
    unittest.main()
