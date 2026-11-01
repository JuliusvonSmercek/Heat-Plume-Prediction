"""
Undisturbed (ambient) Darcy velocity field v_amb computed from the permeability and the initial pressure field.

Solves the steady flow equation div(k/mu grad p) = 0 without GWHPs on the simulation grid with a
two-point flux finite-volume scheme (harmonic mean of k on the faces, as in PFLOTRAN). The initial pressure
field gives the fixed (Dirichlet) pressure on the boundary faces.
The cell velocity is the mean of the Darcy fluxes through the two opposite faces. The viscosity is PFLOTRAN's
default (IFC-67) at the initial temperature.

The linear system is solved matrix-free with Jacobi-preconditioned CG in float64 on the GPU (CPU fallback).

Dirichlet sides:
- new data (2025, VampireMan): pressure fixed on all four sides
- old data (pre 2025, steady-state-large): only the sides listed as BOUNDARY_CONDITION in inputs/pflotran.in

Array layout as loaded by `load_raw_data`: axis 0 = y, axis 1 = x.
"""

import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from code.utils import logging as log  # noqa: F401

SECONDS_PER_YEAR = 365.25 * 24 * 3600  # PFLOTRAN year
KEY_X = "Liquid X-Velocity Ambient [m_per_y]"
KEY_Y = "Liquid Y-Velocity Ambient [m_per_y]"
SIDES = ("south", "north", "west", "east")  # y = 0, y = max, x = 0, x = max
CACHE_DIR = "ambient_velocity"  # per dataset in datasets_prep, shared by all prepared channel combinations


def dirichlet_sides(dataset_path: Path) -> tuple[str, ...]:
    """Sides with fixed pressure: from inputs/pflotran.in if present (old data), else all four (new data)."""
    pflotran_in = dataset_path / "inputs" / "pflotran.in"
    if not pflotran_in.exists():
        return SIDES
    sides = set()
    in_condition = False
    for line in pflotran_in.read_text().splitlines():
        words = line.split("#")[0].split()
        if not words:
            continue
        if words[0].upper() == "BOUNDARY_CONDITION":
            in_condition = True
        elif words[0] in ("/", "END"):
            in_condition = False
        elif in_condition and words[0].upper() == "REGION" and len(words) > 1 and words[1].lower() in SIDES:
            sides.add(words[1].lower())
    if not sides:
        raise ValueError(f"No boundary condition on {SIDES} found in {pflotran_in}")
    return tuple(side for side in SIDES if side in sides)


def water_viscosity(temperature_C: float) -> float:
    """Water viscosity [Pa s] after IFC-67, the default of PFLOTRAN's water EOS (pressure dependence neglected)."""
    return 2.414e-5 * 10 ** (247.8 / (temperature_C + 133.15))


def default_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _pcg(apply, rhs: torch.Tensor, inv_diag: torch.Tensor, rtol: float, max_iter: int, check_every: int = 50):
    """Jacobi-preconditioned CG from x0 = 0. Stops when ||r|| <= rtol * ||rhs||."""
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = inv_diag * r
    d = z.clone()
    rz = (r * z).sum()
    target = rtol * torch.linalg.vector_norm(rhs).item()
    residual = torch.linalg.vector_norm(r).item()
    iteration = 0
    while residual > target and iteration < max_iter:
        q = apply(d)
        alpha = rz / (d * q).sum()
        x.add_(alpha * d)
        r.sub_(alpha * q)
        z = inv_diag * r
        rz_new = (r * z).sum()
        d.mul_(rz_new / rz).add_(z)
        rz = rz_new
        iteration += 1
        if iteration % check_every == 0:  # avoid a GPU sync every iteration
            residual = torch.linalg.vector_norm(r).item()
    residual = torch.linalg.vector_norm(r).item()
    if residual > target:
        relative = residual / target * rtol
        log.warning(f"Ambient flow CG did not converge: ||r||/||b|| = {relative:.2e} after {iteration} iterations")
    return x, iteration


def solve_ambient_velocity(
    permeability: np.ndarray | torch.Tensor,
    pressure_init: np.ndarray | torch.Tensor,
    viscosity: float,
    cell_size: float = 5.0,
    sides: tuple[str, ...] = SIDES,
    rtol: float = 1e-8,
    max_iter: int = 200_000,
    device: str | torch.device | None = None,
):
    """
    Compute v_amb on a 2D grid.

    Parameters
    ----------
        permeability : (ny, nx) permeability [m^2]
        pressure_init : (ny, nx) initial pressure field [Pa], defines the boundary pressure on the fixed sides
        viscosity : dynamic viscosity [Pa s], see `water_viscosity`
        cell_size : cell width [m]
        sides : sides with fixed (Dirichlet) pressure, see `dirichlet_sides`; the others are no-flow
        rtol : CG tolerance on the residual, relative to its value for the initial pressure

    Returns
    -------
        vx, vy : (ny, nx) float32 CPU tensors, Darcy velocity [m/year]
    """
    assert sides and set(sides) <= set(SIDES), f"sides must be a non-empty subset of {SIDES}, got {sides}"
    device = default_device(device)
    f64 = torch.float64
    lam = torch.as_tensor(permeability, device=device).to(f64) / viscosity
    p_init = torch.as_tensor(pressure_init, device=device).to(f64)
    assert lam.ndim == 2 and lam.shape == p_init.shape, f"Expected matching 2D fields, got {lam.shape}, {p_init.shape}"
    ny, nx = lam.shape
    assert ny >= 2 and nx >= 2, f"Need at least 2x2 cells, got {lam.shape}"
    h = float(cell_size)

    # transmissibilities [1/(Pa s)] per cell area: interior faces and boundary half-cells (0 = no flow)
    ty = 2 * lam[1:, :] * lam[:-1, :] / (lam[1:, :] + lam[:-1, :]) / h**2
    tx = 2 * lam[:, 1:] * lam[:, :-1] / (lam[:, 1:] + lam[:, :-1]) / h**2
    t_south, t_north, t_west, t_east = (
        2 * edge / h**2 if side in sides else torch.zeros_like(edge)
        for side, edge in zip(SIDES, (lam[0, :], lam[-1, :], lam[:, 0], lam[:, -1]), strict=True)
    )
    # boundary face pressure: initial pressure of the edge cells, extrapolated linearly by half a cell
    p_south, p_north = 1.5 * p_init[0, :] - 0.5 * p_init[1, :], 1.5 * p_init[-1, :] - 0.5 * p_init[-2, :]
    p_west, p_east = 1.5 * p_init[:, 0] - 0.5 * p_init[:, 1], 1.5 * p_init[:, -1] - 0.5 * p_init[:, -2]

    diag = torch.zeros((ny, nx), dtype=f64, device=device)
    diag[1:, :] += ty
    diag[:-1, :] += ty
    diag[:, 1:] += tx
    diag[:, :-1] += tx
    diag[0, :] += t_south
    diag[-1, :] += t_north
    diag[:, 0] += t_west
    diag[:, -1] += t_east
    b = torch.zeros((ny, nx), dtype=f64, device=device)
    b[0, :] += t_south * p_south
    b[-1, :] += t_north * p_north
    b[:, 0] += t_west * p_west
    b[:, -1] += t_east * p_east

    def apply(p):
        out = diag * p
        out[1:, :] -= ty * p[:-1, :]
        out[:-1, :] -= ty * p[1:, :]
        out[:, 1:] -= tx * p[:, :-1]
        out[:, :-1] -= tx * p[:, 1:]
        return out

    # solve for the change from the initial pressure (already the solution for homogeneous k and a planar p_init)
    start = time.perf_counter()
    deviation, iterations = _pcg(apply, b - apply(p_init), 1 / diag, rtol, max_iter)
    p = p_init + deviation
    solve_s = time.perf_counter() - start
    log.info(f"Solved ambient flow on {ny}x{nx} cells ({device}) in {iterations} CG iterations, {solve_s:.2f} s")

    # Darcy fluxes through the faces [m/s]
    qy = torch.zeros((ny + 1, nx), dtype=f64, device=device)
    qx = torch.zeros((ny, nx + 1), dtype=f64, device=device)
    qy[1:-1, :] = -ty * h * (p[1:, :] - p[:-1, :])
    qx[:, 1:-1] = -tx * h * (p[:, 1:] - p[:, :-1])
    qy[0, :] = -t_south * h * (p[0, :] - p_south)
    qy[-1, :] = -t_north * h * (p_north - p[-1, :])
    qx[:, 0] = -t_west * h * (p[:, 0] - p_west)
    qx[:, -1] = -t_east * h * (p_east - p[:, -1])

    vy = 0.5 * (qy[1:, :] + qy[:-1, :]) * SECONDS_PER_YEAR
    vx = 0.5 * (qx[:, 1:] + qx[:, :-1]) * SECONDS_PER_YEAR
    return vx.float().cpu(), vy.float().cpu()


def load_ambient_velocity(
    data_path: Path,
    time_init: str,
    dims: tuple,
    cell_size: float,
    sides: tuple[str, ...] = SIDES,
    device: str | torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """v_amb for one simulation as {KEY_X: vx, KEY_Y: vy}, each shaped `dims` like the fields of `load_raw_data`."""
    with h5py.File(data_path, "r") as file:
        permeability = np.array(file[time_init]["Permeability X [m^2]"]).reshape(dims).squeeze()
        pressure = np.array(file[time_init]["Liquid Pressure [Pa]"]).reshape(dims).squeeze()
        temperature = float(np.mean(file[time_init]["Temperature [C]"]))
    viscosity = water_viscosity(temperature)
    log.info(f"Ambient flow viscosity {viscosity:.5e} Pa s at the initial temperature {temperature:.2f} °C")
    vx, vy = solve_ambient_velocity(permeability, pressure, viscosity, cell_size, sides=sides, device=device)
    return {KEY_X: vx.reshape(tuple(dims)), KEY_Y: vy.reshape(tuple(dims))}


def cached_ambient_velocity(
    cache_dir: Path,
    run: str,
    data_path: Path,
    time_init: str,
    dims: tuple,
    cell_size: float,
    sides: tuple[str, ...] = SIDES,
    device: str | torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """
    `load_ambient_velocity`, solved once per run and cached as <cache_dir>/<run>.pt.
    The cache lives in datasets_prep/<dataset>/, so every prepared channel combination of a dataset reuses it.
    """
    cache = cache_dir / f"{run}.pt"
    if cache.exists():
        return torch.load(cache)
    ambient = load_ambient_velocity(data_path, time_init, dims, cell_size, sides, device)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"{run}.{os.getpid()}.tmp"  # atomic, in case two jobs prepare the same dataset
    torch.save(ambient, tmp)
    tmp.replace(cache)
    return ambient
