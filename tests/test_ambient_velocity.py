"""Ambient velocity solver (step1 inputs u, v) on small analytic cases."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


class TestAmbientVelocity(unittest.TestCase):
    def setUp(self):
        from code.preprocessing.preparing_datasets import ambient_velocity as av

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
        vx, vy = self.av.solve_ambient_velocity(np.full(self.shape, k), self.pressure, mu, self.h, device="cpu")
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
        vx, vy = self.av.solve_ambient_velocity(
            np.full(self.shape, k), self.pressure + c * xx * yy, mu, self.h, device="cpu"
        )
        darcy = -k / mu * self.av.SECONDS_PER_YEAR
        torch.testing.assert_close(vx.double(), torch.from_numpy(darcy * (self.grad_x + c * yy)), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(vy.double(), torch.from_numpy(darcy * (self.grad_y + c * xx)), rtol=1e-4, atol=1e-4)

    def test_heterogeneous_conserves_mass(self):
        rng = np.random.default_rng(0)
        k = 10 ** rng.uniform(-11, -9, self.shape)
        vx, vy = self.av.solve_ambient_velocity(
            k, self.pressure, self.av.water_viscosity(10.6), self.h, sides=("south", "north"), device="cpu"
        )
        # no flow through west/east: the mean y flux is the same through every row
        flux_per_row = vy.double().sum(dim=1)
        torch.testing.assert_close(flux_per_row, flux_per_row.mean().expand_as(flux_per_row), rtol=1e-3, atol=0)
        self.assertGreater(vx.abs().max().item(), 0.0)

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

    def test_cache_solves_once(self):
        import h5py
        from unittest import mock

        t0 = "   0 Time  0.00000E+00 y"
        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / "RUN_0" / "pflotran.h5"
            h5_path.parent.mkdir()
            with h5py.File(h5_path, "w") as f:
                f[f"{t0}/Permeability X [m^2]"] = np.full(self.shape, 1e-10).ravel()
                f[f"{t0}/Liquid Pressure [Pa]"] = self.pressure.ravel()
                f[f"{t0}/Temperature [C]"] = np.full(self.shape, 10.6).ravel()
            dims, cache = (*self.shape, 1), Path(tmp) / "cache"
            with mock.patch.object(self.av, "solve_ambient_velocity", wraps=self.av.solve_ambient_velocity) as solve:
                first = self.av.cached_ambient_velocity(cache, "RUN_0", h5_path, t0, dims, self.h, device="cpu")
                second = self.av.cached_ambient_velocity(cache, "RUN_0", h5_path, t0, dims, self.h, device="cpu")
            self.assertEqual(solve.call_count, 1)
            self.assertEqual(first[self.av.KEY_X].shape, dims)
            torch.testing.assert_close(first, second)

    def test_channel_letters(self):
        from code.preprocessing.preprocessing import expand_property_names

        self.assertEqual(expand_property_names("uv"), [self.av.KEY_X, self.av.KEY_Y])


if __name__ == "__main__":
    unittest.main()
