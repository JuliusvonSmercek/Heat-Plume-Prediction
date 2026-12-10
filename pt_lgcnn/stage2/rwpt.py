"""Physical RWPT thermal transport (seasonal injection -> temperature prior).

Advection comes entirely from the supplied velocity field. That field is the
end-state flow field and already contains the heat pumps, so no analytic radial well
term is added here -- doing so would place every well in the domain twice. The wells
enter this module only as energy sources.

Energy is deposited along the whole particle path rather than only at the final
snapshot. This is the frozen-field path equivalence: for a time-invariant transport
field, the ensemble injected at time s and observed at final time T has the same law
as the same path evaluated at elapsed time a = T - s. Summing one path over all ages
reconstructs the snapshot at T at ~1/T of the cost. The equivalence requires a
stationary field, which the end-state field satisfies by construction.

Formulation: sampled Darcy flux -> seepage velocity -> thermal velocity v_s/R,
alpha |v_s| / R mechanical dispersion, deposition via the particle's own analytic
transition kernel (see deposit_energy_quadrature).

Fixed-flux sources
------------------
The wells are modelled as fixed-flux sources (Edot = Q rho_w c_w (T_inj - T_amb),
constant). A fixed-flux source obeys no maximum principle: in a field with no outflow
(recirculation, no extraction wells) energy is conserved but cannot leave, so a region
can be driven past the injection temperature. run_rwpt_thermal_prior clamps the result
into the physical band [min(T_inj, T_amb), max(T_inj, T_amb)].

Deposit kernel
--------------
Each particle's one-step displacement is drawn from a known anisotropic Gaussian (mean
= advective drift, std = sigmaL/sigmaT along/across the local flow direction) -- exactly
what drives the random walk itself. Rather than sampling one random position and
splatting a hard point there (bilinear Cloud-in-Cell) or materializing that Gaussian's
full PDF over a truncated patch of grid cells, deposit_energy_quadrature represents the same anisotropic Gaussian by a small, FIXED number of weighted points --
Gauss-Hermite quadrature nodes along the local (longitudinal, transverse) axes, chosen
so their mean and variance exactly match the true kernel's for any sigma -- and
bilinearly (CIC) splats each of those points onto its own 4 neighbouring cells. This
removes both the "which of 4 corners did this one random draw land in" shot noise of
plain CIC AND the sigma-dependent cost/truncation tradeoff of the patch-based kernel:
quadrature cost is a fixed 2*P^2 scatter-adds per particle per step (P =
points_per_axis, default 2) regardless of how large sigma gets, so unlike a patch
kernel it needs no radius tuning. A quadrature point that lands outside the domain is
simply dropped (absorbing boundary).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from pt_lgcnn.utils import logging as log  # noqa: F401

# convert_injection_config tiles a 1-year periodic profile across the multi-year
# duration and linearly interpolates it onto the solve grid. Returns a float32
# tensor of shape (timeSteps_count,).
from pt_lgcnn.config.yaml_parser import convert_injection_config

# Physical constants (SI units)
SECONDS_PER_YEAR_S: float = 365.25 * 24.0 * 3600.0

# Particles are seeded on a ring one pixel from the well node rather than on the node
# itself: a radial source has (near-)zero interpolated velocity at its own centre, so a
# particle seeded exactly there would only leave by dispersion. One pixel puts the seed
# on the neighbouring nodes, where the outward flux is resolved.
SEED_RADIUS_PX: float = 1.0

# Default for the low-level deposit API; the pipeline sets it from stage2.general (SimulationGeneral).
DEFAULT_DEPOSIT_QUADRATURE_POINTS: int = 2


@dataclass
class RwptConfig:
    """Configuration for physical RWPT thermal transport simulation."""

    device: str
    resolution_m_per_px: float
    ambientTemp_C: float

    # Injection data: [Sources, TimeSteps] (one row per well, so per-well rates are possible)
    injectionRate_m3_per_s: torch.Tensor
    injectionTemp_C: torch.Tensor

    # Solve timeline
    timeSteps_count: int
    timeEnd_years: float

    # Sampling
    samplesPerSource_count: int

    # Aquifer properties
    porosity_frac: float
    rockDensity_kg_per_m3: float
    rockSpecificHeat_J_per_kgK: float
    waterDensity_kg_per_m3: float
    waterSpecificHeat_J_per_kgK: float
    thermalConductivityWet_W_per_mK: float
    thicknessAquifer_m: float | None  # None: thicknessField_m is set

    # Dispersion parameters
    longitudinalDispersivity_m: float
    transverseDispersivityH_m: float

    # Memory batching constraint
    particles_per_batch_count: int

    # Number of Gauss-Hermite quadrature points per axis used by
    # deposit_energy_quadrature (see the module docstring's Deposit kernel section).
    depositPointsPerAxis_count: int

    # Optional (H, W) aquifer thickness [m] (DaRUS); replaces thicknessAquifer_m in the cell volume.
    thicknessField_m: torch.Tensor | None = None

    @property
    def timeStep_s(self) -> float:
        # dt = t_end * S_yr / N_steps
        return (self.timeEnd_years * SECONDS_PER_YEAR_S) / float(self.timeSteps_count)

    @property
    def volumetricHeatCapacityAquifer_J_per_m3K(self) -> float:
        # (rho c)_aq = theta rho_w c_w + (1-theta) rho_r c_r
        rho_cw_J_per_m3K = self.waterDensity_kg_per_m3 * self.waterSpecificHeat_J_per_kgK
        rho_cr_J_per_m3K = self.rockDensity_kg_per_m3 * self.rockSpecificHeat_J_per_kgK
        return self.porosity_frac * rho_cw_J_per_m3K + (1.0 - self.porosity_frac) * rho_cr_J_per_m3K

    @property
    def retardationFactor_dimless(self) -> float:
        # R = (rho c)_aq / (theta rho_w c_w)
        rho_cw_J_per_m3K = self.waterDensity_kg_per_m3 * self.waterSpecificHeat_J_per_kgK
        return self.volumetricHeatCapacityAquifer_J_per_m3K / (self.porosity_frac * rho_cw_J_per_m3K)

    @property
    def thermalDiffusivity_m2_per_s(self) -> float:
        # Conduction term of the retarded ADE, obtained by dividing the bulk energy
        # equation by (rho c)_aq:  D_cond = lambda_wet / (rho c)_aq. No further 1/R.
        return self.thermalConductivityWet_W_per_mK / self.volumetricHeatCapacityAquifer_J_per_m3K


def sample_velocity_bilinear(
    positions_px: torch.Tensor,
    fieldTensor_m_per_year: torch.Tensor,
    invWidth_per_px: float,
    invHeight_per_px: float,
    resolution_m_per_px: float,
    secondsPerYear_s: float,
) -> torch.Tensor:
    """
    Interpolates the Darcy flux at particle positions.
    fieldTensor_m_per_year must be shape (1, 2, H, W); channel 0 is qx, channel 1 is qy.
    Returns tensor of shape (N, 2) in px/s with columns (qx, qy).
    """
    num_particles_count = positions_px.size(0)

    # align_corners=True mapping: xhat = 2x/(W-1) - 1 in [-1, 1]
    norm_x_dimless = positions_px[:, 0] * invWidth_per_px - 1.0
    norm_y_dimless = positions_px[:, 1] * invHeight_per_px - 1.0
    grid_dimless = torch.stack((norm_x_dimless, norm_y_dimless), dim=-1).view(1, num_particles_count, 1, 2)

    v_sample_m_per_year = F.grid_sample(
        fieldTensor_m_per_year,
        grid_dimless,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )

    # q_px = q_m/yr / (S_yr dx); sample is (1, 2, N, 1)
    v_m_per_s = v_sample_m_per_year.squeeze(0).squeeze(-1).t() / secondsPerYear_s
    return v_m_per_s / resolution_m_per_px


def _gauss_hermite_probabilists(points_per_axis: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Nodes (in units of sigma) and weights (summing to 1) of the probabilists'
    Gauss-Hermite quadrature for a standard normal distribution -- the smallest point
    set that reproduces a Gaussian's low-order moments exactly.

    points_per_axis=2 matches mean and variance exactly (nodes +-1, weights 1/2 each,
    exact for polynomials up to degree 3). points_per_axis=3 additionally matches
    skewness and kurtosis (nodes 0, +-sqrt(3), weights 2/3, 1/6, 1/6, exact up to
    degree 5). Used by deposit_energy_quadrature to deposit each particle's own
    anisotropic Gaussian transition kernel as a small, fixed set of weighted points
    instead of materializing its PDF over a variable-size patch of grid cells (see the
    module docstring's Deposit kernel section).
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(points_per_axis)
    weights = weights / weights.sum()
    return torch.tensor(nodes, dtype=torch.float32), torch.tensor(weights, dtype=torch.float32)


def deposit_energy_quadrature(
    grid_flat_J: torch.Tensor,
    positions_px: torch.Tensor,
    weights_J: torch.Tensor,
    active_mask_bool: torch.Tensor,
    uL_dimless: torch.Tensor,
    sigmaL_px: torch.Tensor,
    sigmaT_px: torch.Tensor,
    width_px: int,
    height_px: int,
    quadNodes_sigma: torch.Tensor,
    quadWeights_dimless: torch.Tensor,
) -> None:
    """Deposit energy at a small, fixed set of quadrature points instead of a
    truncated patch or a single random draw.

    Represents the particle's anisotropic Gaussian transition kernel (mean = the
    advective drift, std = sigmaL/sigmaT along/across the local flow direction) by its
    Gauss-Hermite quadrature points along each of the local (longitudinal, transverse)
    axes (see _gauss_hermite_probabilists) -- chosen so their mean and variance exactly
    match the true kernel's for ANY sigma -- and bilinearly (Cloud-in-Cell) splats each
    of the resulting points**points_per_axis quadrature points onto its own 4
    neighbouring cells.

    Every particle is processed (fixed shapes for torch.compile); inactive ones and
    off-domain corners add 0. Cost is a fixed 4 * quadNodes_sigma.size(0)^2 scatter-adds
    per particle per step, independent of how large sigma gets -- unlike a patch kernel, this
    never truncates and never needs its point count re-tuned when sigma changes. A
    quadrature point that lands outside the domain is simply dropped (its share of the
    weight is lost off-domain: absorbing boundary).
    """
    mask_bool = active_mask_bool & (weights_J.abs() > 1e-12)

    num_sel = positions_px.size(0)
    points_count = quadNodes_sigma.size(0)

    sigL_px = sigmaL_px.clamp(min=1e-6)
    sigT_px = sigmaT_px.clamp(min=1e-6)

    uLx = uL_dimless[:, 0].view(num_sel, 1, 1)
    uLy = uL_dimless[:, 1].view(num_sel, 1, 1)
    uTx = (-uL_dimless[:, 1]).view(num_sel, 1, 1)
    uTy = uL_dimless[:, 0].view(num_sel, 1, 1)

    px_val = positions_px[:, 0]
    py_val = positions_px[:, 1]

    # Quadrature offsets along the local L/T axes, in px: (N, P, 1) and (N, 1, P).
    offL_px = quadNodes_sigma.view(1, points_count, 1) * sigL_px.view(num_sel, 1, 1)
    offT_px = quadNodes_sigma.view(1, 1, points_count) * sigT_px.view(num_sel, 1, 1)

    # Quadrature point absolute positions, tensor product over (L, T): (N, P, P).
    qx_px = px_val.view(num_sel, 1, 1) + offL_px * uLx + offT_px * uTx
    qy_px = py_val.view(num_sel, 1, 1) + offL_px * uLy + offT_px * uTy

    # Tensor-product quadrature weight per point, times the particle's own weight.
    quadW_pp = quadWeights_dimless.view(1, points_count, 1) * quadWeights_dimless.view(1, 1, points_count)
    point_weight_J = (weights_J.view(num_sel, 1, 1) * quadW_pp).reshape(-1)
    point_mask_bool = mask_bool.view(num_sel, 1, 1).expand(num_sel, points_count, points_count).reshape(-1)

    qx_flat = qx_px.reshape(-1)
    qy_flat = qy_px.reshape(-1)

    x0_px = torch.floor(qx_flat).to(torch.long)
    y0_px = torch.floor(qy_flat).to(torch.long)
    x1_px = x0_px + 1
    y1_px = y0_px + 1

    fx_dimless = qx_flat - x0_px.to(qx_flat.dtype)
    fy_dimless = qy_flat - y0_px.to(qy_flat.dtype)

    # w_ij = w (1-fx)^(1-i) fx^i (1-fy)^(1-j) fy^j per quadrature point (bilinear
    # Cloud-in-Cell split of each of the P*P points).
    corners = (
        (x0_px, y0_px, point_weight_J * (1.0 - fx_dimless) * (1.0 - fy_dimless)),
        (x1_px, y0_px, point_weight_J * fx_dimless * (1.0 - fy_dimless)),
        (x0_px, y1_px, point_weight_J * (1.0 - fx_dimless) * fy_dimless),
        (x1_px, y1_px, point_weight_J * fx_dimless * fy_dimless),
    )
    # Fixed shapes for torch.compile: every point is scattered, masked ones (inactive
    # particle or corner off the domain) add 0 into their clamped cell. Clamping instead
    # of a common dummy cell keeps those zero adds spread out (no atomic hot spot).
    for xc_px, yc_px, wc_J in corners:
        m_bool = point_mask_bool & (xc_px >= 0) & (xc_px < width_px) & (yc_px >= 0) & (yc_px < height_px)
        idx = yc_px.clamp(0, height_px - 1) * width_px + xc_px.clamp(0, width_px - 1)
        grid_flat_J.scatter_add_(0, idx, torch.where(m_bool, wc_J, torch.zeros_like(wc_J)))


def local_transport_state(
    positions_px: torch.Tensor,
    fieldTensor_m_per_year: torch.Tensor,
    invWidth_per_px: float,
    invHeight_per_px: float,
    resolution_m_per_px: float,
    secondsPerYear_s: float,
    invPorosity_dimless: float,
    thermalRetardationScale_dimless: float,
    thermalDiffusivity_m2_per_s: float,
    alphaL_m: float,
    alphaT_m: float,
    res_sq_m2: float,
    uL_default_dimless: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # The sampled field is the total specific discharge (Darcy flux) and already
    # includes every well; nothing is superposed on top of it here.
    q_px_per_s = sample_velocity_bilinear(
        positions_px,
        fieldTensor_m_per_year,
        invWidth_per_px,
        invHeight_per_px,
        resolution_m_per_px,
        secondsPerYear_s,
    )

    # v_s = q / theta (pore velocity), v_T = v_s / R (retarded thermal front)
    vSeepage_px_per_s = q_px_per_s * invPorosity_dimless
    vSeepageMag_px_per_s = torch.norm(vSeepage_px_per_s, dim=1, keepdim=True)
    vSeepageMag_m_per_s = vSeepageMag_px_per_s * resolution_m_per_px
    vThermal_px_per_s = vSeepage_px_per_s * thermalRetardationScale_dimless

    uL_dimless = torch.where(
        vSeepageMag_px_per_s > 1e-12,
        vSeepage_px_per_s / vSeepageMag_px_per_s,
        uL_default_dimless,
    )
    uT_dimless = torch.stack((-uL_dimless[:, 1], uL_dimless[:, 0]), dim=1)

    # Mechanical dispersion is alpha |v_s| on the pore velocity, retarded by 1/R only:
    # the theta in the bulk dispersive flux theta rho_w c_w D_mech cancels against the
    # theta in (rho c)_aq = theta rho_w c_w R.
    # D_L = (D_cond + alpha_L |v_s| / R) / dx^2
    # D_T = (D_cond + alpha_T |v_s| / R) / dx^2
    diffL_px2_per_s = (
        thermalDiffusivity_m2_per_s
        + alphaL_m * vSeepageMag_m_per_s * thermalRetardationScale_dimless
    ) / res_sq_m2
    diffT_px2_per_s = (
        thermalDiffusivity_m2_per_s
        + alphaT_m * vSeepageMag_m_per_s * thermalRetardationScale_dimless
    ) / res_sq_m2

    return vThermal_px_per_s, diffL_px2_per_s, diffT_px2_per_s, uL_dimless, uT_dimless


@torch.compile(dynamic=True)
def _rwpt_stream_step(
    accumEnergyGrid_flat_J: torch.Tensor,
    positions_px: torch.Tensor,
    fieldTensor_m_per_year: torch.Tensor,
    sourceIndices_idx: torch.Tensor,
    injectionEnergyRate_J_per_s: torch.Tensor,
    birthIndices_count: torch.Tensor,
    still_in_domain_bool: torch.Tensor,
    maxSigmaL_px_running: torch.Tensor,
    maxSigmaT_px_running: torch.Tensor,
    i_idx: int,
    steps_count: int,
    timeStep_s: float,
    width_px: int,
    height_px: int,
    resolution_m_per_px: float,
    weight_scale_s: float,
    invWidth_per_px: float,
    invHeight_per_px: float,
    res_sq_m2: float,
    thermalRetardationScale_dimless: float,
    invPorosity_dimless: float,
    sqrt_2_dt_s05: float,
    alphaL_m: float,
    alphaT_m: float,
    thermalDiffusivity_m2_per_s: float,
    secondsPerYear_s: float,
    uL_default_dimless: torch.Tensor,
    quadNodes_sigma: torch.Tensor,
    quadWeights_dimless: torch.Tensor,
) -> None:
    """One timestep of the RWPT kernel: deposit (via the quadrature transition kernel),
    predictor-corrector advance, absorbing-boundary latch.

    Split out of rwpt_seasonal_stream_kernel so the outer Python loop can drive it and
    report progress (a tqdm instance would break the compiled graph). positions_px and
    still_in_domain_bool are mutated in place.

    Compiled with torch.compile (dynamic shapes: the particle count and step count change
    between batches and runs without recompiling). The step and deposit_energy_quadrature
    are branch-free with fixed shapes -- inactive particles are masked by torch.where
    instead of boolean indexing, so there is no host sync and no graph break per step.

    maxSigmaL_px_running / maxSigmaT_px_running are single-element tensors the caller
    owns; this function bumps them (in place, via torch.maximum) with the largest
    per-step dispersion sigma actually seen among ACTIVE (currently depositing)
    particles, so the caller can log the dispersion actually occurring in this run
    (purely informational now that deposit_energy_quadrature's cost and accuracy don't
    depend on how large sigma gets).
    """
    num_particles_count = positions_px.size(0)
    device = positions_px.device

    born_bool = i_idx >= birthIndices_count
    active_mask_bool = born_bool & still_in_domain_bool

    # Deposit before stepping: the particle has travelled exactly age steps here,
    # which is the travel time the phase label assumes.
    # a = i - b, injection step s = T - 1 - a
    # For a not-yet-born particle (i_idx < birthIndices_count) age is negative, which
    # pushes injection_step_idx past steps_count-1 -- out of bounds for
    # injectionEnergyRate_J_per_s's time axis. active_mask_bool excludes these particles
    # from the deposit itself (in deposit_energy_quadrature, below), but that mask is
    # applied AFTER this gather, so the index must be clamped into range here regardless
    # of activity: the gathered value for an inactive particle is discarded later, it just
    # can't be allowed to read out of bounds first (silently wrong on CPU, a device-side
    # assert on CUDA).
    age_steps_count = i_idx - birthIndices_count
    injection_step_idx = (steps_count - 1 - age_steps_count).clamp(0, steps_count - 1)
    current_weight_J = injectionEnergyRate_J_per_s[sourceIndices_idx, injection_step_idx] * weight_scale_s

    # Local transport state at the pre-step position is needed both to size the deposit
    # kernel (it IS this step's known transition distribution) and to drive the
    # predictor-corrector advance below, so it's computed once, ahead of the deposit.
    v0_px_per_s, dL0_px2_per_s, dT0_px2_per_s, uL0_dimless, uT0_dimless = local_transport_state(
        positions_px,
        fieldTensor_m_per_year,
        invWidth_per_px,
        invHeight_per_px,
        resolution_m_per_px,
        secondsPerYear_s,
        invPorosity_dimless,
        thermalRetardationScale_dimless,
        thermalDiffusivity_m2_per_s,
        alphaL_m,
        alphaT_m,
        res_sq_m2,
        uL_default_dimless,
    )
    sigmaL0_px = torch.sqrt(torch.clamp(dL0_px2_per_s, min=0.0)) * sqrt_2_dt_s05
    sigmaT0_px = torch.sqrt(torch.clamp(dT0_px2_per_s, min=0.0)) * sqrt_2_dt_s05

    active_col_bool = active_mask_bool.unsqueeze(1)
    active_sigmaL_px = torch.where(active_col_bool, sigmaL0_px, torch.zeros_like(sigmaL0_px))
    active_sigmaT_px = torch.where(active_col_bool, sigmaT0_px, torch.zeros_like(sigmaT0_px))
    maxSigmaL_px_running.copy_(torch.maximum(maxSigmaL_px_running, active_sigmaL_px.max().view(1)))
    maxSigmaT_px_running.copy_(torch.maximum(maxSigmaT_px_running, active_sigmaT_px.max().view(1)))

    deposit_energy_quadrature(
        accumEnergyGrid_flat_J,
        positions_px,
        current_weight_J,
        active_mask_bool,
        uL0_dimless,
        sigmaL0_px,
        sigmaT0_px,
        width_px,
        height_px,
        quadNodes_sigma,
        quadWeights_dimless,
    )

    # Same noise draw is reused by predictor and corrector (Heun). The div(D) drift
    # correction for spatially varying D is not included; with the well now resolved
    # on the grid, D varies over a cell rather than singularly, so the residual bias
    # is small but nonzero near the source.
    noiseL_dimless = torch.randn((num_particles_count, 1), device=device)
    noiseT_dimless = torch.randn((num_particles_count, 1), device=device)

    disp_pred_px = (
        (v0_px_per_s * timeStep_s)
        + (uL0_dimless * noiseL_dimless * sigmaL0_px)
        + (uT0_dimless * noiseT_dimless * sigmaT0_px)
    )
    positions_star_px = positions_px + disp_pred_px

    v1_px_per_s, dL1_px2_per_s, dT1_px2_per_s, uL1_dimless, _ = local_transport_state(
        positions_star_px,
        fieldTensor_m_per_year,
        invWidth_per_px,
        invHeight_per_px,
        resolution_m_per_px,
        secondsPerYear_s,
        invPorosity_dimless,
        thermalRetardationScale_dimless,
        thermalDiffusivity_m2_per_s,
        alphaL_m,
        alphaT_m,
        res_sq_m2,
        uL_default_dimless,
    )

    # X_{n+1} = X_n + 0.5(v0 + v1)dt + u_L xiL sigmaL + u_T xiT sigmaT
    v_mid_px_per_s = 0.5 * (v0_px_per_s + v1_px_per_s)
    dL_mid_px2_per_s = 0.5 * (dL0_px2_per_s + dL1_px2_per_s)
    dT_mid_px2_per_s = 0.5 * (dT0_px2_per_s + dT1_px2_per_s)
    uL_mid_dimless = 0.5 * (uL0_dimless + uL1_dimless)
    uL_mid_norm_dimless = torch.norm(uL_mid_dimless, dim=1, keepdim=True)
    uL_mid_dimless = torch.where(
        uL_mid_norm_dimless > 1e-12, uL_mid_dimless / uL_mid_norm_dimless, uL_default_dimless
    )
    uT_mid_dimless = torch.stack((-uL_mid_dimless[:, 1], uL_mid_dimless[:, 0]), dim=1)

    sigmaL_px = torch.sqrt(torch.clamp(dL_mid_px2_per_s, min=0.0)) * sqrt_2_dt_s05
    sigmaT_px = torch.sqrt(torch.clamp(dT_mid_px2_per_s, min=0.0)) * sqrt_2_dt_s05
    disp_px = (
        (v_mid_px_per_s * timeStep_s)
        + (uL_mid_dimless * noiseL_dimless * sigmaL_px)
        + (uT_mid_dimless * noiseT_dimless * sigmaT_px)
    )

    positions_px.copy_(torch.where(active_col_bool, positions_px + disp_px, positions_px))

    in_bounds_bool = (
        (positions_px[:, 0] >= 0.0)
        & (positions_px[:, 0] <= float(width_px - 1))
        & (positions_px[:, 1] >= 0.0)
        & (positions_px[:, 1] <= float(height_px - 1))
    )
    still_in_domain_bool.copy_(still_in_domain_bool & in_bounds_bool)


def rwpt_seasonal_stream_kernel(
    accumEnergyGrid_flat_J: torch.Tensor,
    positions_px: torch.Tensor,
    fieldTensor_m_per_year: torch.Tensor,
    sourceIndices_idx: torch.Tensor,
    injectionEnergyRate_J_per_s: torch.Tensor,
    birthIndices_count: torch.Tensor,
    timeStep_s: float,
    steps_count: int,
    width_px: int,
    height_px: int,
    resolution_m_per_px: float,
    alphaL_m: float,
    alphaT_m: float,
    thermalDiffusivity_m2_per_s: float,
    porosity_frac: float,
    retardationFactor_dimless: float,
    secondsPerYear_s: float,
    totalSamplesPerSource_count: int,
    points_per_axis: int = DEFAULT_DEPOSIT_QUADRATURE_POINTS,
    progress_desc: str = "RWPT solver steps",
) -> None:
    """Python-level driver over the `steps_count` timesteps.

    The heavy per-step math lives in `_rwpt_stream_step`, which is torch.compile'd
    for speed (the first call in a process compiles it, ~15 s; later calls reuse it).
    Iteration itself happens here, in plain Python, only so a tqdm bar can
    report progress through the timesteps. This adds one Python-level dispatch into compiled code per timestep,
    which is negligible next to the tensor work each step does across the whole
    particle batch.

    The bar is updated exactly ~100 times over the run rather than once per timestep
    (tqdm's own redraw cost would otherwise dominate a 5000-step loop): every
    `steps_count // 100` completed steps triggers one update() call, with any leftover
    remainder from a non-round steps_count flushed once at the end.

    After the loop, logs a deposit-kernel QA line: the largest sigmaL/sigmaT actually
    seen among depositing particles, purely informational now that deposition uses a
    fixed-size Gauss-Hermite quadrature (see deposit_energy_quadrature) whose cost and
    accuracy don't depend on how large sigma gets.
    """
    num_particles_count = positions_px.size(0)
    device = positions_px.device

    invWidth_per_px = 2.0 / float(width_px - 1)
    invHeight_per_px = 2.0 / float(height_px - 1)
    res_sq_m2 = resolution_m_per_px * resolution_m_per_px

    thermalRetardationScale_dimless = 1.0 / retardationFactor_dimless
    invPorosity_dimless = 1.0 / porosity_frac

    sqrt_2_dt_s05 = math.sqrt(2.0 * timeStep_s)
    # Per-particle energy share; uses the total across all batches so that the sum over
    # ages reproduces the total injected energy exactly. Do NOT additionally divide by
    # steps_count -- the deposits along one path already sweep the full injection profile
    # once, so total deposited == total injected with this weight alone.
    # w = Edot(phase) dt / N_tot
    weight_scale_s = timeStep_s / float(totalSamplesPerSource_count)

    uL_default_dimless = torch.zeros((num_particles_count, 2), device=device)
    uL_default_dimless[:, 0] = 1.0

    quadNodes_sigma, quadWeights_dimless = _gauss_hermite_probabilists(points_per_axis)
    quadNodes_sigma = quadNodes_sigma.to(device)
    quadWeights_dimless = quadWeights_dimless.to(device)

    # Monotonic latch: once a particle leaves the domain it stays inactive (absorbing
    # outflow boundary -- energy that exits the domain is gone).
    still_in_domain_bool = torch.ones(num_particles_count, dtype=torch.bool, device=device)

    maxSigmaL_px_running = torch.zeros(1, device=device)
    maxSigmaT_px_running = torch.zeros(1, device=device)

    update_every_count = max(1, steps_count // 100)
    pending_count = 0

    with tqdm(total=steps_count, desc=progress_desc, leave=False) as pbar:
        for i_idx in range(steps_count):
            _rwpt_stream_step(
                accumEnergyGrid_flat_J,
                positions_px,
                fieldTensor_m_per_year,
                sourceIndices_idx,
                injectionEnergyRate_J_per_s,
                birthIndices_count,
                still_in_domain_bool,
                maxSigmaL_px_running,
                maxSigmaT_px_running,
                i_idx,
                steps_count,
                timeStep_s,
                width_px,
                height_px,
                resolution_m_per_px,
                weight_scale_s,
                invWidth_per_px,
                invHeight_per_px,
                res_sq_m2,
                thermalRetardationScale_dimless,
                invPorosity_dimless,
                sqrt_2_dt_s05,
                alphaL_m,
                alphaT_m,
                thermalDiffusivity_m2_per_s,
                secondsPerYear_s,
                uL_default_dimless,
                quadNodes_sigma,
                quadWeights_dimless,
            )

            pending_count += 1
            if pending_count == update_every_count:
                pbar.update(pending_count)
                pending_count = 0

        if pending_count > 0:
            pbar.update(pending_count)

    maxSigmaL_px_val = float(maxSigmaL_px_running.item())
    maxSigmaT_px_val = float(maxSigmaT_px_running.item())
    log.info(
        f"RWPT[{progress_desc}] deposit kernel QA: max sigmaL={maxSigmaL_px_val:.3f} px, "
        f"max sigmaT={maxSigmaT_px_val:.3f} px, quadrature points_per_axis={points_per_axis} "
        f"({points_per_axis * points_per_axis} points/particle/step, fixed cost regardless of sigma)"
    )


def _orient_field_hw(
    v_m_per_year: torch.Tensor, grid_h_px: int, grid_w_px: int, name: str
) -> torch.Tensor:
    """Return the field in (H, W) layout expected by grid_sample.

    Accepts (W, H) (the caller's native x-major layout) or (H, W). Square grids are
    ambiguous and are treated as (W, H), matching the caller. Anything else is an error
    rather than a silent pass-through.
    """
    if v_m_per_year.shape == (grid_w_px, grid_h_px):
        return v_m_per_year.t().contiguous()
    if v_m_per_year.shape == (grid_h_px, grid_w_px):
        return v_m_per_year
    raise ValueError(
        f"{name} has shape {tuple(v_m_per_year.shape)}; expected "
        f"{(grid_w_px, grid_h_px)} or {(grid_h_px, grid_w_px)}"
    )


def _prepare_velocity_field(
    vx_m_per_year: torch.Tensor, vy_m_per_year: torch.Tensor, grid_h_px: int, grid_w_px: int, device: torch.device
) -> torch.Tensor:
    """Orient the raw vx/vy fields into the (1, 2, H, W) shape the kernel expects."""
    vx_hw_m_per_year = _orient_field_hw(vx_m_per_year.to(device), grid_h_px, grid_w_px, "vx")
    vy_hw_m_per_year = _orient_field_hw(vy_m_per_year.to(device), grid_h_px, grid_w_px, "vy")
    return torch.stack([vx_hw_m_per_year, vy_hw_m_per_year]).unsqueeze(0).float()


def _retardation_factor(modeConstants: Any) -> float:
    """R = (rho c)_aq / (theta rho_w c_w) -- same formula as RwptConfig.retardationFactor_dimless,
    but computable straight from modeConstants before any RwptConfig (and therefore before
    a step count) exists. Needed by _min_steps_for_courant, which has to run BEFORE the
    config that would otherwise supply this property.
    """
    rho_cw_J_per_m3K = modeConstants.water_density_kg_per_m3 * modeConstants.water_specific_heat_J_per_kgK
    rho_cr_J_per_m3K = modeConstants.rock_density_kg_per_m3 * modeConstants.rock_specific_heat_J_per_kgK
    rho_c_aq_J_per_m3K = (
        modeConstants.porosity_frac * rho_cw_J_per_m3K + (1.0 - modeConstants.porosity_frac) * rho_cr_J_per_m3K
    )
    return rho_c_aq_J_per_m3K / (modeConstants.porosity_frac * rho_cw_J_per_m3K)


def _min_steps_for_courant(
    vField_m_per_year: torch.Tensor,
    resolution_m_per_px: float,
    duration_years: float,
    porosity_frac: float,
    retardationFactor_dimless: float,
    max_courant: float,
) -> int:
    """Minimum step count that keeps the thermal Courant number at or below max_courant.

    Co = |v_T|_max * dt / dx, with dt = duration_years * S_yr / steps and
    |v_T|_max = |q|_max / (theta * R) the fastest RETARDED thermal front speed anywhere
    in the field. Requiring Co <= max_courant and solving for steps gives

        steps >= |v_T|_max * duration_years * S_yr / (dx * max_courant)

    i.e. this hands back the smallest step count for which particles don't cross more
    than max_courant cells per step near the fastest-flowing wells -- past that point,
    the source region gets smeared into a disc set by dt rather than by the physics.
    """
    maxFlux_m_per_year = torch.norm(vField_m_per_year[0], dim=0).max().item()
    maxThermal_m_per_s = maxFlux_m_per_year / SECONDS_PER_YEAR_S / (porosity_frac * retardationFactor_dimless)
    required_steps = (
        maxThermal_m_per_s * duration_years * SECONDS_PER_YEAR_S / (resolution_m_per_px * max_courant)
    )
    return max(1, math.ceil(required_steps))


def _log_step_diagnostics(config: RwptConfig, tag: str) -> None:
    """Log the steps/samples actually being used for this solve.

    The step count itself is chosen once, up front in run_rwpt_thermal_prior, via
    _min_steps_for_courant (capped at the yaml-configured max) -- there's nothing left
    to compute or warn about here, just what ended up being used.
    """
    log.info(
        f"RWPT[{tag}] using steps={config.timeSteps_count}, samples={config.samplesPerSource_count} "
        f"(dt={config.timeStep_s / 86400.0:.2f} d, dx={config.resolution_m_per_px:.2f} m)"
    )


def generate_physical_plumes(
    config: RwptConfig,
    heatPumpPositions_px: torch.Tensor,
    vx_m_per_year: torch.Tensor | None,
    vy_m_per_year: torch.Tensor | None,
    dims_px: tuple[int, int],
    tag: str = "run",
    vField_m_per_year: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the RAW (unclamped) temperature field in Celsius, shape (H, W).

    Either pass raw vx_m_per_year/vy_m_per_year (oriented and stacked internally) or the
    field already prepared by _prepare_velocity_field, shape (1, 2, H, W); then
    vx_m_per_year/vy_m_per_year are ignored and may be None.
    """
    device = torch.device(config.device)
    grid_h_px, grid_w_px = int(dims_px[0]), int(dims_px[1])
    numHps_count = len(heatPumpPositions_px)

    with torch.inference_mode():
        if numHps_count == 0:
            return torch.full((grid_h_px, grid_w_px), config.ambientTemp_C, dtype=torch.float32)

        if vField_m_per_year is not None:
            vField_m_per_year = vField_m_per_year.to(device).float()
        else:
            assert vx_m_per_year is not None and vy_m_per_year is not None, (
                "generate_physical_plumes needs either vField_m_per_year or both vx_m_per_year "
                "and vy_m_per_year"
            )
            vField_m_per_year = _prepare_velocity_field(vx_m_per_year, vy_m_per_year, grid_h_px, grid_w_px, device)

        _log_step_diagnostics(config, tag)

        # Input positions are (row, col); the kernel works in (x, y) = (col, row).
        positions_rowcol_px = heatPumpPositions_px.to(device)
        positions_xy_px = torch.stack([positions_rowcol_px[:, 1], positions_rowcol_px[:, 0]], dim=1)

        globalEnergy_J = torch.zeros(grid_h_px * grid_w_px, device=device, dtype=torch.float32)

        rho_cw_J_per_m3K = config.waterDensity_kg_per_m3 * config.waterSpecificHeat_J_per_kgK

        # Distribute particle capacity evenly across all sources
        samples_per_hp_batch_count = max(1, config.particles_per_batch_count // numHps_count)
        samples_per_hp_batch_count = min(samples_per_hp_batch_count, config.samplesPerSource_count)
        total_samples_count = config.samplesPerSource_count

        # Edot = Q rho_w c_w (T_inj - T_amb)  [J/s]. This is the only place the injection
        # rate enters: the flow it drives is already in the sampled field.
        injectionEnergyRate_J_per_s = (
            config.injectionRate_m3_per_s * (config.injectionTemp_C - config.ambientTemp_C) * rho_cw_J_per_m3K
        )

        for s_idx in tqdm(
            range(0, total_samples_count, samples_per_hp_batch_count),
            desc=f"RWPT[{tag}] batches",
            leave=False,
        ):
            s_end_idx = min(s_idx + samples_per_hp_batch_count, total_samples_count)
            curr_sub_samples_count = s_end_idx - s_idx
            flat_count = numHps_count * curr_sub_samples_count

            # All particles are released at step 0: under the path->snapshot mapping each
            # path already spans every age 0..T-1, so every age gets the full sample
            # count. Staggering births instead truncates the oldest ages.
            birthIndices_count = torch.zeros(flat_count, dtype=torch.long, device=device)
            srcIndices_idx = torch.arange(numHps_count, device=device).repeat_interleave(curr_sub_samples_count)

            flat_origins_px = positions_xy_px.repeat_interleave(curr_sub_samples_count, dim=0)

            angle_rad = torch.rand(flat_count, device=device) * 2.0 * math.pi
            offset_px = torch.stack([torch.cos(angle_rad), torch.sin(angle_rad)], dim=1) * SEED_RADIUS_PX
            flat_particles_px = flat_origins_px + offset_px

            rwpt_seasonal_stream_kernel(
                globalEnergy_J,
                flat_particles_px,
                vField_m_per_year,
                srcIndices_idx,
                injectionEnergyRate_J_per_s,
                birthIndices_count,
                float(config.timeStep_s),
                config.timeSteps_count,
                grid_w_px,
                grid_h_px,
                float(config.resolution_m_per_px),
                config.longitudinalDispersivity_m,
                config.transverseDispersivityH_m,
                config.thermalDiffusivity_m2_per_s,
                config.porosity_frac,
                config.retardationFactor_dimless,
                SECONDS_PER_YEAR_S,
                total_samples_count,
                config.depositPointsPerAxis_count,
                f"RWPT[{tag}] steps (batch {s_idx // samples_per_hp_batch_count + 1})",
            )

        # dT = E / (V_cell (rho c)_aq), V_cell = dx^2 b
        thickness_m: float | torch.Tensor | None = config.thicknessAquifer_m
        if config.thicknessField_m is not None:
            thickness_m = config.thicknessField_m.to(device).float().view(grid_h_px, grid_w_px)
        cellVolume_m3 = (config.resolution_m_per_px**2) * thickness_m
        heatCapacityAquifer_J_per_m3K = config.volumetricHeatCapacityAquifer_J_per_m3K

        energyGrid_2d_J = globalEnergy_J.view(grid_h_px, grid_w_px)
        deltaTempMap_C = energyGrid_2d_J / (cellVolume_m3 * heatCapacityAquifer_J_per_m3K)
        finalTempMap_C = config.ambientTemp_C + deltaTempMap_C

        return finalTempMap_C.cpu()


def _overshoot_beyond_band_C(tempMap_C: torch.Tensor, min_temp_C: float, max_temp_C: float) -> float:
    """Worst temperature (in C) by which any cell exceeds the physical band."""
    hi = (tempMap_C - max_temp_C).clamp(min=0.0).max().item()
    lo = (min_temp_C - tempMap_C).clamp(min=0.0).max().item()
    return max(hi, lo)


def _build_config(
    modeConstants: Any,
    numHps_count: int,
    steps: int,
    samples: int,
    particles_per_batch: int,
    device: torch.device,
    duration_years: float,
    deposit_points_per_axis: int,
    resolution_m_per_px: float,
    rate_factors: torch.Tensor | None = None,
    thickness_hw: torch.Tensor | None = None,
) -> RwptConfig:
    """Build an RwptConfig with the injection profile resampled to `steps` time steps, on a grid of
    `resolution_m_per_px` (the dataset's cell size).

    `rate_factors` (one per well, default 1) scale the configured injection rate per well."""
    rate_m3_per_s = convert_injection_config(modeConstants.injection_rate_m3_per_s, steps, duration_years, device)
    temp_C = convert_injection_config(modeConstants.injection_temperature_C, steps, duration_years, device)

    rates_m3_per_s = rate_m3_per_s.unsqueeze(0).repeat(numHps_count, 1)
    if rate_factors is not None:
        rates_m3_per_s = rates_m3_per_s * rate_factors.to(rates_m3_per_s).view(-1, 1)

    cfg = RwptConfig(
        device=str(device),
        samplesPerSource_count=samples,
        timeSteps_count=steps,
        resolution_m_per_px=resolution_m_per_px,
        ambientTemp_C=modeConstants.ambient_temperature_C,
        injectionRate_m3_per_s=rates_m3_per_s,
        injectionTemp_C=temp_C.unsqueeze(0).repeat(numHps_count, 1),
        timeEnd_years=duration_years,
        porosity_frac=modeConstants.porosity_frac,
        rockDensity_kg_per_m3=modeConstants.rock_density_kg_per_m3,
        rockSpecificHeat_J_per_kgK=modeConstants.rock_specific_heat_J_per_kgK,
        waterDensity_kg_per_m3=modeConstants.water_density_kg_per_m3,
        waterSpecificHeat_J_per_kgK=modeConstants.water_specific_heat_J_per_kgK,
        thermalConductivityWet_W_per_mK=modeConstants.thermal_conductivity_wet_W_per_mK,
        thicknessAquifer_m=modeConstants.thickness_aquifer_m,
        longitudinalDispersivity_m=modeConstants.longitudinal_dispersivity_m,
        transverseDispersivityH_m=modeConstants.transverse_dispersivity_h_m,
        particles_per_batch_count=particles_per_batch,
        depositPointsPerAxis_count=deposit_points_per_axis,
        thicknessField_m=thickness_hw,
    )
    return cfg


def run_rwpt_thermal_prior(
    mode_rwpt: Any,
    modeConstants: Any,
    heatPumpPositions_px: torch.Tensor,
    vx_m_per_year: torch.Tensor,
    vy_m_per_year: torch.Tensor,
    dims_px: tuple[int, int],
    resolution_m: float,
    rate_factors: torch.Tensor | None = None,
    thickness_hw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Thermal prior: one RWPT solve on the full grid, clamped into the physical band.

    `resolution_m` is the dataset's cell size. `rate_factors` (one per well in `heatPumpPositions_px`,
    default 1) scale the configured injection rate per well; `thickness_hw` (H, W) replaces the scalar
    aquifer thickness (both from DaRUS data, see `stage1.darcy.load_well_fields`).

    The step count is chosen from the thermal Courant number (see _min_steps_for_courant), capped at
    ``max_steps_per_day`` × simulated days. Tunable fields come from the YAML ``stage2.general`` block
    (``pt_lgcnn.config.yaml_parser.SimulationGeneral``), which also defines their defaults.

    Returns
    -------
    normalized_01 :
        Clamped [0, 1] map for the CNN input channel.
    temp_C :
        Physical temperature [°C] after the final clamp (pre-normalization).
    """
    device = heatPumpPositions_px.device
    numHps_count = len(heatPumpPositions_px)
    duration_years = modeConstants.duration_years
    max_steps = mode_rwpt.max_steps(duration_years)
    target_courant = float(mode_rwpt.target_courant)

    ambient_temp_C = modeConstants.ambient_temperature_C
    temp_spread_C = modeConstants.temperature_spread_C
    grid_h_px, grid_w_px = int(dims_px[0]), int(dims_px[1])

    vField_m_per_year = _prepare_velocity_field(vx_m_per_year, vy_m_per_year, grid_h_px, grid_w_px, device)

    # Steps needed to keep the thermal Courant number at target_courant, capped at `max_steps` (yaml
    # `max_steps_per_day` × simulated days) -- a cost ceiling, never a floor: if the flow is slow enough
    # that fewer steps already satisfy the Courant condition, use fewer.
    required_steps = _min_steps_for_courant(
        vField_m_per_year, resolution_m, duration_years,
        modeConstants.porosity_frac, _retardation_factor(modeConstants), target_courant,
    )
    steps_used = min(max_steps, required_steps)
    log.info(
        f"RWPT steps: {required_steps} needed for Courant<={target_courant:.2f} "
        f"(dx={resolution_m:.4g} m), max_steps={max_steps} ({mode_rwpt.max_steps_per_day:g}/day) -> using {steps_used}"
    )

    config = _build_config(
        modeConstants, numHps_count, steps_used, mode_rwpt.samples, int(mode_rwpt.particles_per_batch), device,
        duration_years, int(mode_rwpt.deposit_points_per_axis), resolution_m, rate_factors, thickness_hw,
    )
    # No heat pumps → no injection temperatures; the band collapses to ambient.
    injection_C = config.injectionTemp_C
    inj_min_C = float(injection_C.min().item()) if injection_C.numel() else ambient_temp_C
    inj_max_C = float(injection_C.max().item()) if injection_C.numel() else ambient_temp_C
    min_temp_C = min(inj_min_C, ambient_temp_C)
    max_temp_C = max(inj_max_C, ambient_temp_C)

    tempMap_C = generate_physical_plumes(
        config, heatPumpPositions_px, None, None, dims_px, vField_m_per_year=vField_m_per_year
    )

    # --- Final clamp: absorb the overshoot of the fixed-flux sources into the physical band ---
    residual_C = _overshoot_beyond_band_C(tempMap_C, min_temp_C, max_temp_C)
    log.info(
        f"RWPT final clamp: residual overshoot {residual_C:.4f} C into band "
        f"[{min_temp_C:.3f}, {max_temp_C:.3f}] C"
    )
    tempMap_C = torch.clamp(tempMap_C, min=min_temp_C, max=max_temp_C)

    # --- Normalize to [0, 1] for the CNN (three-branch, matching the injection sign) ---
    if ambient_temp_C <= tempMap_C.min().item():
        normalizedMap_dimless = (tempMap_C - ambient_temp_C) / temp_spread_C
    elif tempMap_C.max().item() <= ambient_temp_C:
        normalizedMap_dimless = (tempMap_C - (ambient_temp_C - temp_spread_C)) / temp_spread_C
    else:
        normalizedMap_dimless = (tempMap_C - (ambient_temp_C - temp_spread_C)) / (2.0 * temp_spread_C)

    log.info(
        f"RWPT thermal prior: min={normalizedMap_dimless.min():.3f}, "
        f"max={normalizedMap_dimless.max():.3f}, mean={normalizedMap_dimless.mean():.4f}"
    )
    return torch.clamp(normalizedMap_dimless, min=0.0, max=1.0), tempMap_C
