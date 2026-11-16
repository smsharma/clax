"""Perturbations module for clax.

Integrates the linearized Einstein-Boltzmann equations for each Fourier mode k,
producing source functions S(k,τ) for temperature, E-polarization, and lensing.

Integrates the full photon, polarization and neutrino hierarchies (no
ultra-relativistic fluid approximation), keeping CLASS's two photon-sector
approximations because the hierarchies are truncated: the tight-coupling blend
at early times (``_compute_tca_criterion``, ``_tca_blend``) and the radiation
streaming approximation (RSA) once ``k*tau >
PrecisionParams.pt_rsa_trigger_tau_over_tau_k`` and ``tau >
ThermoResult.tau_free_streaming`` (CLASS perturbations.c
``perturbations_approximations``; thermodynamics.c ``tau_free_streaming``,
tau_c/tau > ``pt_rsa_trigger_tau_c_over_tau``). An optional CLASS-style
late-time ``ncdm`` fluid approximation is controlled by
``PrecisionParams.ncdm_fluid_approximation``. The "approximation-free, no
TCA/RSA switching" wording in CLAUDE.md and DESIGN.md predates both switches
(docs/highl_residual_2026-10-12.md, branch exp/highl-investigation).

Key function:
    perturbations_solve(params, prec, bg, th) -> PerturbationResult

The state vector for each k-mode (synchronous gauge) contains:
    - Metric: η, h' (or equivalently h_prime_over_6)
    - CDM: δ_cdm
    - Baryons: δ_b, θ_b
    - Photons: F_γ,0 through F_γ,l_max (monopole through l_max)
    - Polarization: G_γ,0 through G_γ,l_max
    - Massless neutrinos: F_ur,0 through F_ur,l_max
    - (Optional) Massive neutrinos: Ψ_l(q_i) for each q bin and multipole
    - (Optional) Dark energy: δ_de, θ_de

References:
    CLASS source: perturbations.c (10528 lines)
    Ma & Bertschinger (1995) ApJ 455, 7
    DISCO-EB: perturbations.py
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import diffrax
import equinox as eqx
import jax
import jax.flatten_util as jfu
import jax.numpy as jnp
from jaxtyping import Array, Float

from clax import constants as const
from clax.background import BackgroundResult
from clax.interpolation import CubicSpline
from clax.ode import _get_adjoint, _get_stiff_solver
from clax.params import CosmoParams, PrecisionParams
from clax.thermodynamics import ThermoResult

# Module-level flag to disable RSA relaxation damping in the ODE RHS.
# Set to False for testing whether RSA damping helps or hurts.
_RSA_DAMPING_ENABLED = True

# Width [Mpc] of the sigmoid that turns the RSA relaxation on at
# ThermoResult.tau_free_streaming. CLASS switches abruptly; the ramp keeps the
# RHS smooth in tau and in the cosmological parameters (AD). 2.5 Mpc is the
# local width in tau that the former kappa'/(aH)-based sigmoid had at the
# fiducial cosmology (tau_c/tau grows by e per ~25 Mpc near tau ~ 365 Mpc) and
# is short against the relaxation time 1/k (>= 3 Mpc for k <= 0.3/Mpc). For
# planck_cl's k up to 1.0/Mpc, 1/k = 1 Mpc < 2.5 Mpc, so there the hierarchy
# follows the ramp rather than the reverse; those modes feed l > 4000 and the
# visibility is at 2.4% of its peak at the switch, so it is immaterial. The
# sigmoid is centred on tau_free_streaming (half-on at the switch, ~12% on
# 5 Mpc before it); CLASS turns on strictly after.
_RSA_TAU_BLEND_WIDTH = 2.5

# Width, in ln(k*tau), of the sigmoid that hands an ncdm species from its
# Psi_l(q) hierarchy to the fluid equations at k*tau = 31. CLASS switches hard
# (perturbations.c:6274-6281). At 50 the fluid weight runs from 5% to 95%
# between k*tau = 29.2 and 32.9, so the hierarchy, damped by (1 - w) inside the
# window, stalls for only ~6% of the switch time. At 5 (the value until
# smsharma/clax#46) the window ran from k*tau = 17 to 56: the stalled hierarchy
# carried weight for about a Hubble time and P_m(z=0) left CLASS by up to 1.2%
# at 0.30 eV. With exact-derivative tracking (below, in _perturbation_rhs) the
# residual against CLASS's own fluid result, max over k = 1.5e-3 to 5e-2 Mpc^-1
# at 0.15 eV, is 1.1e-3 at width 5, 1.5e-4 at 20 and 3.0e-5 at 50
# (/lustre/work/n2minh/clax-probes/nu46, Oct 25, 2026). The switch sits at a
# fixed tau = 31/k that no cosmological parameter moves.
_NCDMFA_WIDTH = 50.0


@dataclass(frozen=True)
class PerturbationPIDControllerConfig:
    """Static scalar-perturbation PID controller configuration.

    The defaults follow the DISCO-EB strategy: use a filtered state-space norm
    plus tuned PID gains instead of Diffrax's unweighted default norm.
    """

    pcoeff: float = 0.25
    icoeff: float = 0.80
    dcoeff: float = 0.0
    factormax: float = 20.0
    factormin: float = 0.3


SCALAR_PID_FILTERED_VARIABLE_NAMES: tuple[str, ...] = (
    "eta",
    "delta_cdm",
    "delta_b",
    "F_g_0",
    "theta_b",
    "F_g_1",
)


def _resolve_scalar_pid_config(
    *,
    pt_pid_pcoeff: float = 0.25,
    pt_pid_icoeff: float = 0.80,
    pt_pid_dcoeff: float = 0.0,
    pt_pid_factormax: float = 20.0,
    pt_pid_factormin: float = 0.3,
) -> PerturbationPIDControllerConfig:
    """Build a static PID configuration for scalar perturbation solves."""
    return PerturbationPIDControllerConfig(
        pcoeff=pt_pid_pcoeff,
        icoeff=pt_pid_icoeff,
        dcoeff=pt_pid_dcoeff,
        factormax=pt_pid_factormax,
        factormin=pt_pid_factormin,
    )


def _scalar_pid_filtered_variable_indices(idx) -> jnp.ndarray:
    """Map the fixed DISCO-EB-style filtered variables onto the active state layout."""
    missing = [name for name in SCALAR_PID_FILTERED_VARIABLE_NAMES if name not in idx]
    if missing:
        raise KeyError(
            f"Unknown scalar PID filter names {missing!r}; available names include {sorted(idx.keys())[:12]!r}..."
        )
    return jnp.asarray([idx[name] for name in SCALAR_PID_FILTERED_VARIABLE_NAMES], dtype=jnp.int32)


def _scalar_pid_filtered_variable_weights(k) -> jnp.ndarray:
    """Return the fixed DISCO-EB-style k-dependent weights for scalar PID control."""
    k2 = jnp.maximum(jnp.asarray(k) ** 2, 1e-30)
    return jnp.asarray([k2, 1.0, 1.0, 1.0, 1.0 / k2, 1.0], dtype=float)


@jax.custom_jvp
def _rms_norm_safe(x):
    """RMS norm with finite JVP at zero and inf-valued inputs."""
    x_sq = jnp.real(x * jnp.conj(x))
    return jnp.sqrt(jnp.mean(x_sq))


@_rms_norm_safe.defjvp
def _rms_norm_safe_jvp(primals, tangents):
    (x,) = primals
    (tx,) = tangents
    out = _rms_norm_safe(x)
    pred = (out == 0) | jnp.isinf(out)
    numerator = jnp.where(pred, 0, x)
    denominator = jnp.where(pred, 1, out * x.size)
    t_out = jnp.dot(numerator / denominator, tx)
    return out, t_out


def _scalar_pid_filtered_rms_norm(
    x,
    filter_indices: jnp.ndarray,
    filter_weights: jnp.ndarray,
):
    """Compute a filtered RMS norm for scalar perturbation error control."""
    x_flat, _ = jfu.ravel_pytree(x)
    if x_flat.size == 0:
        return jnp.asarray(0.0)
    return _rms_norm_safe(x_flat[filter_indices] * filter_weights)


class _ScalarPidFilteredNorm(eqx.Module):
    """Callable pytree carrying the filtered-norm weights for the PID controller.

    The weights MUST be pytree leaves rather than values captured in a closure.
    ``_scalar_pid_filtered_variable_weights(k)`` builds an array containing ``k``
    (a tracer, since the controller is constructed inside the ``vmap`` over the
    k-grid). A value hidden in a ``lambda`` closure is an opaque constant to JAX:
    ``jax.lax.map``/``vmap`` cannot thread it, so it escapes its trace. That is a
    real leak, not a theoretical one -- ``JAX_CHECK_TRACER_LEAKS=1`` reported

        This BatchTracer ... was created on line:
          clax/perturbations.py:115 (_scalar_pid_filtered_variable_weights)

    escaping via ``_solve_k_modes_batched`` -> ``lax.map(solve_chunk)`` ->
    ``vmap(solve_single_k)``, and it surfaced as ``UnexpectedTracerError`` when a
    later transformation (``grad`` w.r.t. ``h`` re-entering the solve through EPT)
    used the stale tracer. Held as leaves here, the weights are ordinary inputs
    that every transformation maps correctly.

    Numerically identical to the previous closure: same
    ``_scalar_pid_filtered_rms_norm`` on the same operands.
    """

    filter_indices: jnp.ndarray
    filter_weights: jnp.ndarray

    def __call__(self, err):
        return _scalar_pid_filtered_rms_norm(err, self.filter_indices, self.filter_weights)


def _make_scalar_pid_controller(
    *,
    prec: PrecisionParams,
    k,
    idx,
    config: PerturbationPIDControllerConfig,
):
    """Construct the DISCO-EB-style scalar perturbation PID controller."""
    filter_indices = _scalar_pid_filtered_variable_indices(idx)
    filter_weights = _scalar_pid_filtered_variable_weights(k)
    return diffrax.PIDController(
        rtol=prec.pt_ode_rtol,
        atol=prec.pt_ode_atol,
        norm=_ScalarPidFilteredNorm(filter_indices, filter_weights),
        pcoeff=config.pcoeff,
        icoeff=config.icoeff,
        dcoeff=config.dcoeff,
        factormax=config.factormax,
        factormin=config.factormin,
    )


def _scalar_pid_filtered_rms_norm_batched(
    x,
    filter_indices: jnp.ndarray,
    filter_weights_batch: jnp.ndarray,
):
    """Batched filtered RMS norm — single scalar from ``(batch_size, n_eq)`` error.

    Selects filtered variables per mode, applies k-dependent weights, then
    flattens everything into one vector and returns its RMS.  This ensures
    the shared step size is controlled by the worst-case error across the
    batch.

    cf. DISCO-EB ``rms_norm_filtered_batched``
    """
    # x is (batch_size, n_eq) — select and weight per mode
    xs_weighted = jax.vmap(
        lambda x_single, w: x_single[filter_indices] * w,
        (0, 0),
    )(x, filter_weights_batch)  # (batch_size, n_filter)
    return _rms_norm_safe(xs_weighted.ravel())


def _make_scalar_pid_controller_batched(
    *,
    prec: PrecisionParams,
    k_batch,
    idx,
    config: PerturbationPIDControllerConfig,
):
    """Construct PID controller for the batched Rosenbrock solver.

    Pre-computes per-mode k-dependent filter weights and returns a
    controller whose norm collapses the ``(batch_size, n_eq)`` error
    estimate to a single scalar.
    """
    filter_indices = _scalar_pid_filtered_variable_indices(idx)
    filter_weights_batch = jax.vmap(_scalar_pid_filtered_variable_weights)(k_batch)
    return diffrax.PIDController(
        rtol=prec.pt_ode_rtol,
        atol=prec.pt_ode_atol,
        norm=lambda err: _scalar_pid_filtered_rms_norm_batched(
            err, filter_indices, filter_weights_batch,
        ),
        pcoeff=config.pcoeff,
        icoeff=config.icoeff,
        dcoeff=config.dcoeff,
        factormax=config.factormax,
        factormin=config.factormin,
    )


def _make_scalar_pid_controller_unfiltered(
    *,
    prec: PrecisionParams,
    config: PerturbationPIDControllerConfig,
):
    """Construct a plain tuned PID controller without the k-dependent filtered norm."""
    return diffrax.PIDController(
        rtol=prec.pt_ode_rtol,
        atol=prec.pt_ode_atol,
        pcoeff=config.pcoeff,
        icoeff=config.icoeff,
        dcoeff=config.dcoeff,
        factormax=config.factormax,
        factormin=config.factormin,
    )


# ---------------------------------------------------------------------------
# State vector index layout
# ---------------------------------------------------------------------------

def _build_indices(
    l_max_g: int,
    l_max_pol: int,
    l_max_ur: int,
    n_q_ncdm: int = 0,
    l_max_ncdm: int = 17,
    *,
    include_polarization: bool = True,
    include_ncdm_fluid: bool = True,
):
    """Build index mapping for the perturbation state vector.

    Returns a dict mapping variable names to indices.
    """
    idx = {}
    i = 0

    # Metric perturbations (synchronous gauge)
    idx['eta'] = i; i += 1
    idx['h_prime'] = i; i += 1  # h' = dh/dτ (trace part)

    # CDM
    idx['delta_cdm'] = i; i += 1
    # theta_cdm = 0 by synchronous gauge convention

    # Baryons
    idx['delta_b'] = i; i += 1
    idx['theta_b'] = i; i += 1

    # Photons (temperature hierarchy)
    idx['F_g_start'] = i
    for l in range(l_max_g + 1):
        idx[f'F_g_{l}'] = i; i += 1
    idx['F_g_end'] = i

    idx['has_polarization'] = include_polarization
    if include_polarization:
        # Photon polarization hierarchy
        idx['G_g_start'] = i
        for l in range(l_max_pol + 1):
            idx[f'G_g_{l}'] = i; i += 1
        idx['G_g_end'] = i

    # Massless neutrinos (ultra-relativistic)
    idx['F_ur_start'] = i
    for l in range(l_max_ur + 1):
        idx[f'F_ur_{l}'] = i; i += 1
    idx['F_ur_end'] = i

    # Massive neutrinos (ncdm) — full Boltzmann hierarchy Ψ_l(q)
    # Layout: [Ψ_0(q0), Ψ_1(q0), ..., Ψ_lmax(q0), Ψ_0(q1), ..., Ψ_lmax(qN)]
    # Each q-bin has (l_max_ncdm + 1) multipoles.
    # cf. CLASS perturbations.c:9575-9625
    idx['psi_ncdm_start'] = i
    idx['n_q_ncdm'] = n_q_ncdm
    idx['l_max_ncdm'] = l_max_ncdm
    n_ncdm_vars = n_q_ncdm * (l_max_ncdm + 1)
    i += n_ncdm_vars
    idx['psi_ncdm_end'] = i

    # Integrated ncdm fluid variables used by the CLASS late-time closure.
    idx['ncdm_fluid_start'] = i
    if n_q_ncdm > 0 and include_ncdm_fluid:
        idx['ncdm_fluid_delta'] = i; i += 1
        idx['ncdm_fluid_theta'] = i; i += 1
        idx['ncdm_fluid_shear'] = i; i += 1
    idx['ncdm_fluid_end'] = i

    # Dark energy fluid perturbations (CPL w0-wa models).
    # Always allocated (2 extra variables) — zeroed when w0=-1, wa=0 (LCDM).
    # cf. CLASS perturbations.c:3940-3946 (standard fluid mode)
    idx['delta_fld'] = i; i += 1
    idx['theta_fld'] = i; i += 1

    idx['n_eq'] = i
    return idx


def _ncdm_quadrature(params, prec):
    """Compute ncdm momentum quadrature quantities for perturbation hierarchy.

    Returns: (q, w, M, dlnf0_dlnq) arrays for the momentum bins.
    """
    from clax.background import _gauss_laguerre_nodes_weights
    q, w = _gauss_laguerre_nodes_weights(prec.ncdm_q_size)

    T_ncdm_K = params.T_ncdm_over_T_cmb * params.T_cmb
    T_ncdm_eV = const.k_B_SI * T_ncdm_K / const.eV_SI
    M = params.m_ncdm / params.N_ncdm / T_ncdm_eV  # dimensionless mass

    # dlnf0/dlnq for Fermi-Dirac: d(ln f0)/d(ln q) = -q * exp(q) / (exp(q) + 1)
    dlnf0_dlnq = -q * jnp.exp(q) / (jnp.exp(q) + 1.0)

    return q, w, M, dlnf0_dlnq


def _ncdm_integrated_moments(y, q, w, M, a, k, idx):
    """Compute integrated density/velocity/shear moments from Ψ_l(q) hierarchy.

    Returns: (rho_delta, rho_plus_p_theta, rho_plus_p_shear, delta_p)
    All are UNNORMALIZED (need to multiply by factor/a^4, or equivalently
    divide by the corresponding background integrals).

    cf. CLASS perturbations.c:7090-7093
    """
    n_q = idx['n_q_ncdm']
    l_max = idx['l_max_ncdm']
    n_l = l_max + 1
    start = idx['psi_ncdm_start']

    epsilon = jnp.sqrt(q**2 + (M * a)**2)

    # Extract Ψ_0, Ψ_1, Ψ_2 for each q-bin using array indexing
    # Layout: psi_ncdm[start + iq * n_l + l]
    iq_indices = jnp.arange(n_q)
    psi_0 = y[start + iq_indices * n_l]
    psi_1 = y[start + iq_indices * n_l + 1]
    psi_2 = y[start + iq_indices * n_l + 2]

    # Integrated moments (unnormalized)
    rho_delta = jnp.dot(w * epsilon, psi_0)        # Σ w ε Ψ_0
    rho_plus_p_theta = k * jnp.dot(w * q, psi_1)   # k Σ w q Ψ_1
    rho_plus_p_shear = (2.0/3.0) * jnp.dot(w * q**2 / epsilon, psi_2)
    delta_p = (1.0/3.0) * jnp.dot(w * q**2 / epsilon, psi_0)

    # Background integrals for normalization
    rho_unnorm = jnp.dot(w, epsilon)
    p_unnorm = jnp.dot(w, q**2 / (3.0 * epsilon))

    return rho_delta, rho_plus_p_theta, rho_plus_p_shear, delta_p, rho_unnorm, p_unnorm


def _ncdm_fluid_mode_code(mode: str) -> int:
    """Map CLASS-style ``ncdm_fluid_approximation`` strings to integer codes."""
    mode_map = {"mb": 0, "hu": 1, "class": 2, "none": 3}
    try:
        return mode_map[mode.lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported ncdm_fluid_approximation={mode!r}; expected one of "
            "'mb', 'hu', 'class', 'none'."
        ) from exc


def _ncdm_background_quantities(bg: BackgroundResult, loga):
    """Return background ``ncdm`` quantities needed by the CLASS fluid closure."""
    rho_ncdm = bg.rho_ncdm_of_loga.evaluate(loga)
    p_ncdm = bg.p_ncdm_of_loga.evaluate(loga)
    pseudo_p_ncdm = bg.pseudo_p_ncdm_of_loga.evaluate(loga)
    w_ncdm = bg.w_ncdm_of_loga.evaluate(loga)
    ca2_ncdm = bg.ca2_ncdm_of_loga.evaluate(loga)
    return rho_ncdm, p_ncdm, pseudo_p_ncdm, w_ncdm, ca2_ncdm


def _ncdm_hierarchy_observables(y, q, w, M, a, k, idx):
    """Project the full ``ncdm`` hierarchy onto integrated fluid observables."""
    rho_delta_ncdm, rho_plus_p_theta_ncdm, rho_plus_p_shear_ncdm, delta_p_ncdm_raw, rho_unnorm_ncdm, p_unnorm_ncdm = (
        _ncdm_integrated_moments(y, q, w, M, a, k, idx)
    )
    rho_plus_p_ncdm = jnp.maximum(rho_unnorm_ncdm + p_unnorm_ncdm, 1e-30)
    delta_ncdm = rho_delta_ncdm / jnp.maximum(rho_unnorm_ncdm, 1e-30)
    theta_ncdm = rho_plus_p_theta_ncdm / rho_plus_p_ncdm
    shear_ncdm = rho_plus_p_shear_ncdm / rho_plus_p_ncdm
    delta_p_over_rho_ncdm = delta_p_ncdm_raw / jnp.maximum(rho_unnorm_ncdm, 1e-30)
    return delta_ncdm, theta_ncdm, shear_ncdm, delta_p_over_rho_ncdm


def _ncdmfa_blend_weight(mode_code: int, trigger_tau_over_tau_k: float, tau, k, idx):
    """Return smooth sigmoid weight for the ncdm fluid approximation.

    Returns w ∈ (0, 1): w → 1 when fluid is fully active (late times),
    w → 0 when hierarchy is active (early times), half-on at
    ``tau * k = trigger``. The width ``_NCDMFA_WIDTH`` (50 in ln(k*tau)) keeps
    the window within ±6% of CLASS's hard switch (perturbations.c:6274-6281).

    The switch time tau = trigger / k depends on no cosmological parameter, so
    a hard switch would not move under a parameter change either. The sigmoid
    spreads the change of right-hand side over several solver steps, so that
    where a step lands relative to the switch does not set the result; the
    batched solvers share one step sequence across modes whose switch times
    differ, and their filtered error norm holds no ncdm variable.
    """
    enabled = (idx["n_q_ncdm"] > 0) & (mode_code != 3)
    ratio = (tau * k) / jnp.maximum(trigger_tau_over_tau_k, 1e-30)
    w = jax.nn.sigmoid(_NCDMFA_WIDTH * jnp.log(jnp.maximum(ratio, 1e-30)))
    return jnp.where(enabled, w, 0.0)


def _ncdm_observables_from_state(
    y,
    tau,
    k,
    bg: BackgroundResult,
    idx,
    q_ncdm,
    w_ncdm,
    M_ncdm,
    mode_code: int = 3,
    trigger_tau_over_tau_k: float = 31.0,
):
    """Return ``delta_ncdm``, ``theta_ncdm``, ``shear_ncdm`` and ``delta_p/rho``."""
    loga = bg.loga_of_tau.evaluate(tau)
    a = jnp.exp(loga)
    _, _, _, _, ca2_ncdm = _ncdm_background_quantities(bg, loga)

    delta_ncdm_h, theta_ncdm_h, shear_ncdm_h, delta_p_over_rho_h = _ncdm_hierarchy_observables(
        y, q_ncdm, w_ncdm, M_ncdm, a, k, idx
    )
    w_fa = _ncdmfa_blend_weight(mode_code, trigger_tau_over_tau_k, tau, k, idx)

    if idx["ncdm_fluid_end"] > idx["ncdm_fluid_start"]:
        delta_ncdm_f = y[idx["ncdm_fluid_delta"]]
        theta_ncdm_f = y[idx["ncdm_fluid_theta"]]
        shear_ncdm_f = y[idx["ncdm_fluid_shear"]]
    else:
        delta_ncdm_f = delta_ncdm_h
        theta_ncdm_f = theta_ncdm_h
        shear_ncdm_f = shear_ncdm_h

    delta_ncdm = w_fa * delta_ncdm_f + (1.0 - w_fa) * delta_ncdm_h
    theta_ncdm = w_fa * theta_ncdm_f + (1.0 - w_fa) * theta_ncdm_h
    shear_ncdm = w_fa * shear_ncdm_f + (1.0 - w_fa) * shear_ncdm_h
    delta_p_over_rho_ncdm = w_fa * (ca2_ncdm * delta_ncdm_f) + (1.0 - w_fa) * delta_p_over_rho_h
    return delta_ncdm, theta_ncdm, shear_ncdm, delta_p_over_rho_ncdm


# ---------------------------------------------------------------------------
# PerturbationResult
# ---------------------------------------------------------------------------

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PerturbationResult:
    """Output of the perturbation module.

    Contains source function tables on a (k, τ) grid.
    """
    k_grid: Float[Array, "Nk"]
    tau_grid: Float[Array, "Ntau"]

    # Source functions: shape (Nk, Ntau)
    source_T0: Float[Array, "Nk Ntau"]   # Temperature monopole source (SW + ISW + Doppler)
    source_T1: Float[Array, "Nk Ntau"]   # Temperature dipole source (ISW dipole)
    source_T2: Float[Array, "Nk Ntau"]   # Temperature quadrupole source (g*Pi)
    source_E: Float[Array, "Nk Ntau"]    # E-polarization source
    source_lens: Float[Array, "Nk Ntau"]  # Lensing potential source (exp(-kappa)*2*phi)
    delta_m: Float[Array, "Nk Ntau"]     # Total matter density contrast

    # Decomposed T0 subterms for diagnostics
    source_SW: Float[Array, "Nk Ntau"]       # Sachs-Wolfe: g*(delta_g/4 + alpha')
    source_ISW_vis: Float[Array, "Nk Ntau"]  # ISW visibility: g*(eta - alpha' - 2*H*alpha)
    source_ISW_fs: Float[Array, "Nk Ntau"]   # ISW free-streaming: exp(-kappa)*2*Phi'
    source_Doppler: Float[Array, "Nk Ntau"]  # Doppler IBP: (g*theta_b' + g'*theta_b)/k^2

    # Non-IBP Doppler sources (for alternative TT computation)
    source_Doppler_nonIBP: Float[Array, "Nk Ntau"]  # g*theta_b_shifted/k (uses j_l' radial)
    source_T0_noDopp: Float[Array, "Nk Ntau"]       # SW + ISW (no Doppler)

    # Weyl potential (phi+psi) in synchronous gauge (eta + alpha_prime)
    source_phi_plus_psi: Float[Array, "Nk Ntau"]

    # Baryon+CDM density contrast for galaxy clustering (CLASS-PT `cb: Yes`):
    # the delta_m combination without the ncdm term, for every N_ncdm.
    # Must stay LAST: tree_unflatten is positional (``cls(*fields)``), so the
    # dataclass field order and the tree_flatten order both end with delta_cb.
    delta_cb: Float[Array, "Nk Ntau"]

    def tree_flatten(self):
        return [
            self.k_grid, self.tau_grid,
            self.source_T0, self.source_T1, self.source_T2,
            self.source_E, self.source_lens, self.delta_m,
            self.source_SW, self.source_ISW_vis, self.source_ISW_fs, self.source_Doppler,
            self.source_Doppler_nonIBP, self.source_T0_noDopp,
            self.source_phi_plus_psi,
            self.delta_cb,
        ], None

    @classmethod
    def tree_unflatten(cls, aux, fields):
        return cls(*fields)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class MatterPerturbationResult:
    """Reduced perturbation output for the dedicated linear-matter-power path.

    Integrated to the full conformal age (``tau_max_factor=1.0``), so its
    ``tau_grid`` ends today -- unlike ``PerturbationResult``, whose grid stops
    at 0.999*tau0. Use this result for any P(k) or EPT evaluation near z=0.
    """

    k_grid: Float[Array, "Nk"]
    tau_grid: Float[Array, "Ntau"]
    delta_m: Float[Array, "Nk Ntau"]
    # Baryon+CDM contrast (galaxy-clustering field, CLASS-PT `cb: Yes`).
    # tree_unflatten is positional: keep delta_cb LAST in both orders.
    delta_cb: Float[Array, "Nk Ntau"]

    def tree_flatten(self):
        return [self.k_grid, self.tau_grid, self.delta_m, self.delta_cb], None

    @classmethod
    def tree_unflatten(cls, aux, fields):
        return cls(*fields)


# ---------------------------------------------------------------------------
# Adiabatic initial conditions (Ma & Bertschinger 1995)
# ---------------------------------------------------------------------------

def _adiabatic_ic(k, tau_ini, bg, params, idx, n_eq, args_ncdm=None):
    """Compute adiabatic initial conditions at conformal time tau_ini.

    Deep in the radiation era (kτ << 1), all modes are super-horizon.
    The adiabatic mode satisfies: all species share the same curvature perturbation.

    cf. Ma & Bertschinger (1995), DISCO-EB perturbations.py
    cf. CLASS perturbations.c: perturbations_initial_conditions()

    Normalization: we set the initial curvature perturbation to 1.
    """
    y0 = jnp.zeros(n_eq)

    # Get background quantities at tau_ini
    loga_ini = bg.loga_of_tau.evaluate(tau_ini)
    a_ini = jnp.exp(loga_ini)
    H_ini = bg.H_of_loga.evaluate(loga_ini)
    a_prime_over_a = a_ini * H_ini

    # Fractional densities at tau_ini
    rho_g = bg.rho_g_of_loga.evaluate(loga_ini)
    rho_b = bg.rho_b_of_loga.evaluate(loga_ini)
    rho_cdm = bg.rho_cdm_of_loga.evaluate(loga_ini)
    rho_ur = bg.rho_ur_of_loga.evaluate(loga_ini)
    rho_ncdm = bg.rho_ncdm_of_loga.evaluate(loga_ini)

    # Radiation and matter densities
    rho_r = rho_g + rho_ur + rho_ncdm  # all radiation (ncdm relativistic at early times)
    rho_m = rho_b + rho_cdm

    # Neutrino fraction of radiation
    rho_nu = rho_ur + rho_ncdm
    fracnu = rho_nu / rho_r
    fracg = rho_g / rho_r

    # omega parameter (matter/radiation ratio parameter)
    # cf. CLASS perturbations.c:5398
    om = a_ini * rho_m / jnp.sqrt(rho_r)

    # Initial curvature perturbation normalization
    # cf. CLASS: ppr->curvature_ini = 1 (default)
    curvature_ini = 1.0
    s2_squared = 1.0  # flat space

    ktau_two = k**2 * tau_ini**2
    ktau_three = k * tau_ini * ktau_two

    # --- CLASS adiabatic initial conditions (perturbations.c:5432-5511) ---
    # These are valid at leading order in (kτ) and (om*τ)

    # Photon density: cf. CLASS line 5432
    delta_g = -ktau_two / 3.0 * (1.0 - om * tau_ini / 5.0) * curvature_ini * s2_squared

    # Photon velocity: cf. CLASS line 5436
    theta_g = -k * ktau_three / 36.0 * (
        1.0 - 3.0 * (1.0 + 5.0 * rho_b / rho_m - fracnu) / 20.0 / (1.0 - fracnu) * om * tau_ini
    ) * curvature_ini * s2_squared

    # Baryons: cf. CLASS lines 5440-5441
    delta_b = 3.0 / 4.0 * delta_g
    theta_b = theta_g

    # CDM: cf. CLASS line 5444
    delta_cdm = 3.0 / 4.0 * delta_g

    # Neutrinos: cf. CLASS lines 5496-5503
    delta_ur = delta_g

    theta_ur = -k * ktau_three / 36.0 / (4.0 * fracnu + 15.0) * (
        4.0 * fracnu + 11.0 + 12.0 * s2_squared
        - 3.0 * (8.0 * fracnu**2 + 50.0 * fracnu + 275.0) / 20.0 / (2.0 * fracnu + 15.0) * tau_ini * om
    ) * curvature_ini * s2_squared

    shear_ur = ktau_two / (45.0 + 12.0 * fracnu) * (3.0 * s2_squared - 1.0) * (
        1.0 + (4.0 * fracnu - 5.0) / 4.0 / (2.0 * fracnu + 15.0) * tau_ini * om
    ) * curvature_ini
    l3_ur = ktau_three * 2.0 / 7.0 / (12.0 * fracnu + 45.0) * curvature_ini

    # Metric η: cf. CLASS line 5511
    eta = curvature_ini * (
        1.0 - ktau_two / 12.0 / (15.0 + 4.0 * fracnu) * (
            5.0 + 4.0 * s2_squared * fracnu
            - (16.0 * fracnu**2 + 280.0 * fracnu + 325.0) / 10.0 / (2.0 * fracnu + 15.0) * tau_ini * om
        )
    )

    # h' from h'' + aH h' = source → at early times h' ≈ 2k²τ*η (leading order)
    # cf. CLASS: h is obtained from integration, h' from the trace Einstein eq
    h_prime = 2.0 * k**2 * tau_ini * eta

    # Set state vector
    y0 = y0.at[idx['eta']].set(eta)
    y0 = y0.at[idx['h_prime']].set(h_prime)
    y0 = y0.at[idx['delta_cdm']].set(delta_cdm)
    y0 = y0.at[idx['delta_b']].set(delta_b)
    y0 = y0.at[idx['theta_b']].set(theta_b)

    # Photon hierarchy
    y0 = y0.at[idx['F_g_0']].set(delta_g)
    y0 = y0.at[idx['F_g_1']].set(4.0 * theta_g / (3.0 * k))

    # Neutrino hierarchy
    y0 = y0.at[idx['F_ur_0']].set(delta_ur)
    y0 = y0.at[idx['F_ur_1']].set(4.0 * theta_ur / (3.0 * k))
    y0 = y0.at[idx['F_ur_2']].set(2.0 * shear_ur)  # F_2 = 2σ
    if idx['F_ur_end'] - idx['F_ur_start'] >= 4:
        y0 = y0.at[idx['F_ur_3']].set(l3_ur)

    # Massive neutrino (ncdm) Boltzmann hierarchy Ψ_l(q)
    # At early times, ncdm is relativistic and ICs match massless neutrinos
    # weighted by dlnf0/dlnq for each momentum bin.
    # cf. CLASS perturbations.c:5815-5821
    n_q = idx['n_q_ncdm']
    l_max_ncdm = idx['l_max_ncdm']
    n_l_ncdm = l_max_ncdm + 1
    ncdm_start = idx['psi_ncdm_start']

    if n_q > 0:
        q_ncdm, w_ncdm, M_ncdm, dlnf0 = args_ncdm
        epsilon_ini = jnp.sqrt(q_ncdm**2 + (M_ncdm * a_ini)**2)

        for iq in range(n_q):
            base = ncdm_start + iq * n_l_ncdm
            # Ψ_0(q) = -1/4 * δ_ur * dlnf0/dlnq
            y0 = y0.at[base].set(-0.25 * delta_ur * dlnf0[iq])
            # Ψ_1(q) = -(ε/(3qk)) * θ_ur * dlnf0/dlnq
            # θ_ur = 3kF_ur_1/4, so Ψ_1 = -(ε/(3qk)) * 3k*F_ur_1/4 * dlnf0
            #       = -ε * F_ur_1 / (4q) * dlnf0
            # But simpler: Ψ_1 = -(ε/(3qk)) * theta_ur * dlnf0
            psi1_val = -(epsilon_ini[iq] / (3.0 * q_ncdm[iq] * k)) * theta_ur * dlnf0[iq]
            y0 = y0.at[base + 1].set(psi1_val)
            # Ψ_2(q) = -1/2 * σ_ur * dlnf0/dlnq
            y0 = y0.at[base + 2].set(-0.5 * shear_ur * dlnf0[iq])
            if l_max_ncdm >= 3:
                # CLASS also seeds the l=3 moment; starting from zero distorts Psi_2.
                y0 = y0.at[base + 3].set(-0.25 * l3_ur * dlnf0[iq])
            # Higher moments remain zero.

        if idx["ncdm_fluid_end"] > idx["ncdm_fluid_start"]:
            delta_ncdm_ini, theta_ncdm_ini, shear_ncdm_ini, _ = _ncdm_hierarchy_observables(
                y0, q_ncdm, w_ncdm, M_ncdm, a_ini, k, idx
            )
            y0 = y0.at[idx['ncdm_fluid_delta']].set(delta_ncdm_ini)
            y0 = y0.at[idx['ncdm_fluid_theta']].set(theta_ncdm_ini)
            y0 = y0.at[idx['ncdm_fluid_shear']].set(shear_ncdm_ini)

    # Polarization starts at 0 (correct for adiabatic IC)

    # Dark energy fluid perturbations (CPL w0-wa).
    # cf. CLASS perturbations.c:5462-5469 (adiabatic IC for fld)
    # δ_fld = -(kτ)²/4 * (1+w)(4 - 3*cs2) / (4 - 6w + 3*cs2) * curvature_ini
    # θ_fld = -k*(kτ)³/4 * cs2 / (4 - 6w + 3*cs2) * curvature_ini
    w_fld_ini = params.w0 + params.wa * (1.0 - a_ini)
    cs2_fld = params.cs2_fld
    has_fld = (params.w0 != -1.0) | (params.wa != 0.0)
    denom_fld = 4.0 - 6.0 * w_fld_ini + 3.0 * cs2_fld
    # Protect against division by zero (denom ≈ 10+3cs2 for w≈-1)
    safe_denom_fld = jnp.where(jnp.abs(denom_fld) > 1e-10, denom_fld, 1.0)
    delta_fld_ini = jnp.where(
        has_fld,
        -ktau_two / 4.0 * (1.0 + w_fld_ini) * (4.0 - 3.0 * cs2_fld)
        / safe_denom_fld * curvature_ini * s2_squared,
        0.0,
    )
    theta_fld_ini = jnp.where(
        has_fld,
        -k * ktau_three / 4.0 * cs2_fld
        / safe_denom_fld * curvature_ini * s2_squared,
        0.0,
    )
    y0 = y0.at[idx['delta_fld']].set(delta_fld_ini)
    y0 = y0.at[idx['theta_fld']].set(theta_fld_ini)

    return y0


# ---------------------------------------------------------------------------
# Shared TCA helpers (used by both RHS and source extraction)
# ---------------------------------------------------------------------------

def _compute_tca_criterion(kappa_dot, a_prime_over_a, k):
    """Compute smooth TCA switching criterion matching CLASS dual criteria.

    CLASS (perturbations.c:6178-6179) uses:
        tca_on when tau_c/tau_h < 0.005 AND tau_c/tau_k < 0.01
    Returns is_tca: ~1 when tightly coupled, ~0 when free-streaming.
    """
    tau_c = 1.0 / jnp.maximum(kappa_dot, 1e-30)
    tau_h = 1.0 / a_prime_over_a
    tau_k = 1.0 / k
    crit1 = tau_c / tau_h  # must be < 0.005
    crit2 = tau_c / tau_k  # must be < 0.01
    tca_ratio = jnp.maximum(crit1 / 0.005, crit2 / 0.01)
    _TCA_WIDTH = 5.0
    return jax.nn.sigmoid(-_TCA_WIDTH * jnp.log(jnp.maximum(tca_ratio, 1e-30))), tau_c


def _tca_blend(is_tca, tca_val, full_val):
    """Continuously blend the TCA and full expressions across the TCA handoff.

    The hard ``jnp.where(is_tca > 0.5, ...)`` switch this replaces injected a
    finite discontinuity into the RHS at the TCA-off crossover
    (``tau_c/tau_k ~ 0.01``, near matter-radiation equality) which destabilised
    the solve at k ~ 0.05 Mpc^-1 (delta_b -> 1e49). ``is_tca`` is already a
    smooth sigmoid (cf. ``_compute_tca_criterion``, CLASS perturbations.c:6178-6179),
    so weighting the two expressions by it removes the jump while reproducing
    each limit exactly.

    NaN/Inf immunity, done per-operand rather than by an ``is_tca`` window:
    an earlier version of this function masked based on ``is_tca`` being
    within ``1e-6`` of 0 or 1, which only protects 0.0002% of the domain —
    everywhere else (essentially the whole physically relevant transition,
    since ``is_tca`` is a pure function of background/thermo quantities and
    is unrelated to how diverged the ODE state ``y`` is) it degenerated
    to the plain, NaN-unsafe arithmetic blend. Instead we test each operand
    for finiteness directly: a non-finite operand is masked to 0.0 *before*
    the arithmetic (so it cannot contribute via ``0 * inf = NaN``), and if
    either operand is non-finite the blended result is discarded in favour
    of directly *selecting* the finite operand (or, if both are non-finite,
    falling back to the original hard ``is_tca > 0.5`` select). Because
    ``jnp.where``'s VJP routes the cotangent to only the selected branch
    (true multiplexing, not a masked multiply), neither the primal nor the
    gradient can be poisoned by a non-finite value in the discarded operand,
    regardless of where ``is_tca`` sits in ``[0, 1]``. When both operands are
    finite (the overwhelmingly common case) this reduces exactly to the
    continuous arithmetic blend for every ``is_tca`` in ``[0, 1]`` — so, unlike
    the windowed version, there is no leftover boundary discontinuity either.

    Known residual gap (matches ``jnp.where`` today, not a regression): if an
    operand is *finite* but was produced by an expression with a locally
    singular derivative (e.g. a ``1/x`` term evaluated near ``x=0``), the
    gradient through that operand can still be non-finite even though this
    function's own primal/grad are protected — exactly as for a plain
    ``jnp.where`` on the same expressions. See
    ``test_grad_can_still_be_nan_for_singular_derivative_parity_with_where``
    in ``tests/test_tca_transition.py``.
    """
    tca_finite = jnp.isfinite(tca_val)
    full_finite = jnp.isfinite(full_val)
    both_finite = tca_finite & full_finite

    # Mask each operand to an innocuous value BEFORE the arithmetic so a
    # non-finite operand can never contribute via 0 * inf = NaN.
    tca_safe = jnp.where(tca_finite, tca_val, 0.0)
    full_safe = jnp.where(full_finite, full_val, 0.0)
    blended = is_tca * tca_safe + (1.0 - is_tca) * full_safe

    # If exactly one operand is non-finite, select the finite one outright
    # (a true select, so the non-finite operand's value/gradient cannot leak
    # in even when is_tca gives it non-negligible weight). If both are
    # non-finite, fall back to the original hard select — no worse than
    # jnp.where's own behaviour in that case.
    hard_select = jnp.where(is_tca > 0.5, tca_val, full_val)
    only_tca_finite = tca_finite & ~full_finite
    only_full_finite = full_finite & ~tca_finite
    fallback = jnp.where(only_tca_finite, tca_val,
                jnp.where(only_full_finite, full_val, hard_select))
    return jnp.where(both_finite, blended, fallback)


def _compute_theta_b_prime_blended(
    theta_b, delta_b, theta_g, delta_g, F_g_2, G_g_0, G_g_2,
    a_prime_over_a, cs2, k, k2, kappa_dot,
    rho_g, rho_b, bg, th, loga, a, h_prime, eta_prime, is_tca, tau_c,
    alpha_prime=None,
    dkd_dloga=None,
):
    """Compute theta_b' with proper TCA/full blending, matching the ODE RHS.

    Uses the compromise_CLASS TCA scheme (CLASS default) with second-order
    corrections to both the photon-baryon slip and the photon shear.
    cf. CLASS perturbations.c:9100-9103 (TCA), 10303-10316 (compromise_CLASS)

    This must be called from both _perturbation_rhs and _extract_sources
    to ensure the Doppler IBP source uses the same theta_b' as the evolution.
    """
    R = 4.0 * rho_g / (3.0 * rho_b)
    metric_continuity = h_prime / 2.0
    metric_shear = (h_prime + 6.0 * eta_prime) / 2.0

    # --- First-order TCA quantities ---
    # Shear: cf. CLASS perturbations.c:10193
    tca_shear_g = 16.0 / 45.0 * tau_c * (theta_g + metric_shear)

    # Slip: cf. CLASS perturbations.c:10157 (compromise_CLASS first-order part)
    F_tca = tau_c / (1.0 + R)
    dH_dloga = bg.H_of_loga.derivative(loga)
    # a''/a = 2(aH)^2 + a*H'_tau  (cf. CLASS perturbations.c:10032)
    a_primeprime_over_a = a_prime_over_a * (2.0 * a_prime_over_a + a * dH_dloga)

    # dtau_c = d(tau_c)/d(tau) = -ddkappa*tau_c^2 (cf. CLASS perturbations.c:10074)
    # ddkappa = d(kappa_dot)/d(tau) = d(kappa_dot)/d(loga) * aH
    if dkd_dloga is None:
        dkd_dloga = th.dkappa_dot_dloga_of_loga.evaluate(loga)
    ddkappa = dkd_dloga * a_prime_over_a
    dtau_c = -ddkappa * tau_c * tau_c
    dtau_c_over_tau_c = dtau_c / jnp.maximum(tau_c, 1e-30)

    tca_slip = (dtau_c_over_tau_c - 2.0 * a_prime_over_a / (1.0 + R)) * (theta_b - theta_g) \
        + F_tca * (
            -a_primeprime_over_a * theta_b
            + k2 * (
                -a_prime_over_a * delta_g / 2.0
                + cs2 * (-theta_b - metric_continuity)
                - (1.0/3.0) * (-theta_g - metric_continuity)
            )
        )

    # --- Second-order corrections (compromise_CLASS) ---
    # cf. CLASS perturbations.c:10303-10316
    # Zero-order theta' = (-aH*theta_b + k^2*(cb2*delta_b + R/4*delta_g))/(1+R)
    # cf. CLASS perturbations.c:10137
    theta_prime_0 = (-a_prime_over_a * theta_b + k2 * (cs2 * delta_b + R / 4.0 * delta_g)) / (1.0 + R)

    # metric_shear_prime = k^2 * alpha_prime (cf. CLASS perturbations.c:10117)
    # If alpha_prime not provided, approximate as 0 during early TCA
    metric_shear_prime = k2 * alpha_prime if alpha_prime is not None else 0.0

    # F_prime = dtau_c/(1+R) + tau_c*aH*R/(1+R)^2 (cf. CLASS perturbations.c:10077)
    F_prime = dtau_c / (1.0 + R) + tau_c * a_prime_over_a * R / (1.0 + R)**2

    # shear_g_prime at first order (cf. CLASS perturbations.c:10203)
    shear_g_prime = 16.0/45.0 * (tau_c * (theta_prime_0 + metric_shear_prime)
                                  + dtau_c * (theta_g + metric_shear))

    # Second-order slip correction (cf. CLASS perturbations.c:10307)
    # slip = (1-2*aH*F)*slip + F*k^2*(2*aH*shear_g + shear_g' - (1/3-cb2)*(F*theta'+2*F'*theta_b))
    tca_slip = ((1.0 - 2.0 * a_prime_over_a * F_tca) * tca_slip
                + F_tca * k2 * (
                    2.0 * a_prime_over_a * tca_shear_g
                    + shear_g_prime
                    - (1.0/3.0 - cs2) * (F_tca * theta_prime_0 + 2.0 * F_prime * theta_b)
                ))

    # Second-order shear correction (cf. CLASS perturbations.c:10315)
    # shear_g = (1-11/6*dtau_c)*shear_g - 11/6*tau_c*16/45*tau_c*(theta'+metric_shear')
    tca_shear_g = ((1.0 - 11.0/6.0 * dtau_c) * tca_shear_g
                   - 11.0/6.0 * tau_c * 16.0/45.0 * tau_c * (theta_prime_0 + metric_shear_prime))

    # --- TCA theta_b' with second-order corrected slip and shear ---
    theta_b_tca = (-a_prime_over_a * theta_b
                   + k2 * (cs2 * delta_b + R * (delta_g / 4.0 - tca_shear_g))
                   + R * tca_slip) / (1.0 + R)

    # --- Full (non-TCA) theta_b' ---
    theta_b_full = -a_prime_over_a * theta_b + cs2 * k2 * delta_b + R * kappa_dot * (theta_g - theta_b)

    # Continuous TCA<->full handoff (see _tca_blend); a hard switch here destabilised the solve.
    return _tca_blend(is_tca, theta_b_tca, theta_b_full)


# ---------------------------------------------------------------------------
# Boltzmann hierarchy RHS (synchronous gauge)
# ---------------------------------------------------------------------------

def _perturbation_rhs(tau, y, args):
    """Right-hand side of the perturbation ODE system in synchronous gauge.

    KEY INSIGHT (from CLASS perturbations.c:6529-6675):
    h' is NOT an evolved variable. It is computed at each step from the
    00 Einstein CONSTRAINT equation. Only η is evolved as a metric variable.
    This is critical for getting the correct growth rate.

    Implements Tight Coupling Approximation (TCA) for early times when
    Thomson scattering is fast (κ' >> k). During TCA:
    - Photon-baryon system evolves as a single fluid
    - Photon shear σ_g = (16/45) * τ_c * (θ_g + metric_shear)
    - Higher photon multipoles (l>=3) are damped to zero
    - Photon-baryon slip Δ = θ_b - θ_g expanded to first order in τ_c
    RSA switching uses jnp.where (JAX-traceable, no branching); the TCA<->full
    handoff uses the continuous blend _tca_blend to avoid a finite discontinuity
    in the RHS at the crossover (see _tca_blend docstring).

    State: y = [η, h'(dummy), δ_cdm, δ_b, θ_b, F_g_0..l_max, G_g_0..l_max, F_ur_0..l_max]
    (h' slot exists for compatibility but its evolution equation is not used)

    cf. CLASS perturbations.c: perturbations_derivs() + perturbations_einstein()
    cf. CLASS perturbations.c:9960-10200: perturbations_tca_slip_and_shear()
    cf. Ma & Bertschinger (1995) Eqs. (25)-(56)
    """
    (k, bg, th, params, idx, l_max_g, l_max_pol, l_max_ur) = args[:8]
    # ncdm quadrature arrays (static across k-modes, stored as extra args)
    # Note: use _qw prefix to avoid collision with background w_ncdm (equation of state)
    if len(args) > 8:
        ncdmfa_mode_code, ncdmfa_trigger = args[8], args[9]
        q_ncdm_qw, w_ncdm_qw, M_ncdm_qw, dlnf0_ncdm_qw = args[10], args[11], args[12], args[13]
    else:
        ncdmfa_mode_code = 3
        ncdmfa_trigger = 31.0
        q_ncdm_qw = jnp.zeros(1)
        w_ncdm_qw = jnp.zeros(1)
        M_ncdm_qw = 0.0
        dlnf0_ncdm_qw = jnp.zeros(1)
    # RSA first trigger k*tau > PrecisionParams.pt_rsa_trigger_tau_over_tau_k
    # (args[14]); callers passing the older 14-tuple get CLASS's default 45.
    rsa_tau_over_tau_k = args[14] if len(args) > 14 else 45.0

    # Background quantities at this τ
    loga = bg.loga_of_tau.evaluate(tau)
    a = jnp.exp(loga)
    H = bg.H_of_loga.evaluate(loga)
    a_prime_over_a = a * H  # conformal Hubble aH
    a2 = a * a
    k2 = k * k

    rho_g = bg.rho_g_of_loga.evaluate(loga)
    rho_b = bg.rho_b_of_loga.evaluate(loga)
    rho_cdm = bg.rho_cdm_of_loga.evaluate(loga)
    rho_ur = bg.rho_ur_of_loga.evaluate(loga)
    rho_ncdm, p_ncdm, pseudo_p_ncdm, w_ncdm, ca2_ncdm = _ncdm_background_quantities(bg, loga)
    rho_de = bg.rho_de_of_loga.evaluate(loga)

    # Dark energy equation of state (CPL)
    w_fld = params.w0 + params.wa * (1.0 - a)
    cs2_fld = params.cs2_fld

    # Thermodynamic quantities
    kappa_dot = th.kappa_dot_of_loga.evaluate(loga)
    cs2 = th.cs2_of_loga.evaluate(loga)

    # Unpack state
    eta = y[idx['eta']]
    delta_cdm = y[idx['delta_cdm']]
    delta_b = y[idx['delta_b']]
    theta_b = y[idx['theta_b']]

    F_g = y[idx['F_g_start']:idx['F_g_end']]
    delta_g = F_g[0]
    theta_g = 3.0 * k * F_g[1] / 4.0

    has_polarization = idx.get('has_polarization', True)
    if has_polarization:
        G_g = y[idx['G_g_start']:idx['G_g_end']]
        G_g_0 = G_g[0]
        G_g_2 = G_g[2]
    else:
        G_g = jnp.zeros(0, dtype=y.dtype)
        G_g_0 = jnp.array(0.0, dtype=y.dtype)
        G_g_2 = jnp.array(0.0, dtype=y.dtype)

    F_ur = y[idx['F_ur_start']:idx['F_ur_end']]
    delta_ur = F_ur[0]
    theta_ur = 3.0 * k * F_ur[1] / 4.0

    # Massive neutrino (ncdm) integrated moments from Ψ_l(q) hierarchy
    # cf. CLASS perturbations.c:7047-7118
    n_q = idx['n_q_ncdm']
    l_max_ncdm = idx['l_max_ncdm']
    w_ncdmfa = _ncdmfa_blend_weight(ncdmfa_mode_code, ncdmfa_trigger, tau, k, idx)
    if n_q > 0:
        delta_ncdm_h, theta_ncdm_h, shear_ncdm_h, delta_p_over_rho_ncdm_h = _ncdm_hierarchy_observables(
            y, q_ncdm_qw, w_ncdm_qw, M_ncdm_qw, a, k, idx
        )
        if idx["ncdm_fluid_end"] > idx["ncdm_fluid_start"]:
            delta_ncdm_f = y[idx['ncdm_fluid_delta']]
            theta_ncdm_f = y[idx['ncdm_fluid_theta']]
            shear_ncdm_f = y[idx['ncdm_fluid_shear']]
        else:
            delta_ncdm_f = delta_ncdm_h
            theta_ncdm_f = theta_ncdm_h
            shear_ncdm_f = shear_ncdm_h
        delta_ncdm = w_ncdmfa * delta_ncdm_f + (1.0 - w_ncdmfa) * delta_ncdm_h
        theta_ncdm = w_ncdmfa * theta_ncdm_f + (1.0 - w_ncdmfa) * theta_ncdm_h
        shear_ncdm_F2 = w_ncdmfa * shear_ncdm_f + (1.0 - w_ncdmfa) * shear_ncdm_h
        delta_p_over_rho_ncdm = w_ncdmfa * (ca2_ncdm * delta_ncdm_f) + (1.0 - w_ncdmfa) * delta_p_over_rho_ncdm_h
    else:
        delta_ncdm = delta_ur
        theta_ncdm = theta_ur
        shear_ncdm_F2 = F_ur[2] / 2.0
        delta_p_over_rho_ncdm = delta_ur / 3.0

    Pi = F_g[2] + G_g_0 + G_g_2

    # === Dark energy fluid perturbations ===
    delta_fld = y[idx['delta_fld']]
    theta_fld = y[idx['theta_fld']]

    # === TCA CRITERION (shared helper, dual criteria matching CLASS) ===
    is_tca, tau_c = _compute_tca_criterion(kappa_dot, a_prime_over_a, k)

    # === RSA CRITERION (CLASS perturbations.c, perturbations_approximations()) ===
    # rsa_on once tau/tau_k > radiation_streaming_trigger_tau_over_tau_k (45)
    # AND tau > tau_free_streaming, the first time after recombination at which
    # tau_c/tau = 1/(kappa' tau) exceeds radiation_streaming_trigger_tau_c_over_tau
    # (5): CLASS thermodynamics.c, here ThermoResult.tau_free_streaming (~365 Mpc,
    # visibility at 2.4% of its peak). After that, replace the hierarchy values by
    # the algebraic RSA expressions in the Einstein equations, so that the
    # truncated hierarchy cannot contaminate h', η'.
    # cf. CLASS: perturbations_einstein() uses rsa_delta_g when rsa_on (line 8218-8224)
    # Until Oct 12, 2026 the second condition was kappa'/(aH) < 5, i.e. kappa' tau
    # < ~10 in matter domination: it fired at 296 Mpc with the visibility at 69%
    # of its peak and zeroed the photon quadrupole source for k > 0.15/Mpc during
    # recombination (docs/highl_residual_2026-10-12.md, exp/highl-investigation).
    tau_k = tau * k
    is_rsa = (tau_k > rsa_tau_over_tau_k) & (tau > th.tau_free_streaming)

    # === EINSTEIN EQUATIONS with RSA substitution ===
    # cf. CLASS perturbations.c:6611-6644, 8218-8265, 10407-10462
    #
    # Step 1: Compute h' from raw hierarchy (needed for RSA formulas).
    # Step 2: Compute RSA delta_g/theta_g from h'.
    # Step 3: Substitute RSA values into Einstein eqs for corrected h', eta'.
    #
    # This matches CLASS which uses RSA values from the previous timestep
    # in perturbations_einstein(). Our one-step approach is equivalent.

    # Raw delta_rho and h_prime (used to compute RSA values)
    # ncdm uses integrated moments from full Ψ_l(q) hierarchy
    # cf. CLASS perturbations.c:7184, 7261: delta_rho includes fld contribution
    delta_rho_raw = (rho_g * delta_g + rho_b * delta_b + rho_cdm * delta_cdm
                     + rho_ur * delta_ur + rho_ncdm * delta_ncdm
                     + rho_de * delta_fld)
    h_prime_raw = (k2 * eta + 1.5 * a2 * delta_rho_raw) / (0.5 * a_prime_over_a)

    # RSA photon values (synchronous gauge, rsa_MD_with_reio)
    # cf. CLASS perturbations.c:10417-10425
    rsa_delta_g_base = (4.0 / k2) * (a_prime_over_a * h_prime_raw - k2 * eta)
    # Reionization correction for delta_g
    rsa_delta_g = rsa_delta_g_base - (4.0 / k2) * kappa_dot * (theta_b + 0.5 * h_prime_raw)
    # RSA theta_g (base + reionization correction, cf. CLASS perturbations.c:10419-10435)
    rsa_theta_g = -0.5 * h_prime_raw
    # Reionization correction for theta_g (rsa_MD_with_reio)
    # cf. CLASS perturbations.c:10427-10435
    dkd_dloga = th.dkappa_dot_dloga_of_loga.evaluate(loga)
    ddkappa = dkd_dloga * a_prime_over_a  # d²κ/dτ²
    rsa_theta_g = rsa_theta_g + (3.0 / k2) * (
        ddkappa * (theta_b + 0.5 * h_prime_raw)
        + kappa_dot * (-a_prime_over_a * theta_b
                       + cs2 * k2 * delta_b
                       - a_prime_over_a * h_prime_raw
                       + k2 * eta))

    # RSA neutrino values (synchronous gauge, no reio correction)
    # cf. CLASS perturbations.c:10445-10447
    rsa_delta_ur = rsa_delta_g_base  # same formula as photons (no reio correction)
    rsa_theta_ur = -0.5 * h_prime_raw

    # Substitute RSA when active
    delta_g_ein = jnp.where(is_rsa, rsa_delta_g, delta_g)
    theta_g_ein = jnp.where(is_rsa, rsa_theta_g, theta_g)
    delta_ur_ein = jnp.where(is_rsa, rsa_delta_ur, delta_ur)
    theta_ur_ein = jnp.where(is_rsa, rsa_theta_ur, theta_ur)

    # Total density perturbation δρ with RSA substitution.
    # CLASS applies RSA to photons and ur, but not to ncdm or fld.
    # cf. CLASS perturbations.c:7184, 7261: δρ_fld = ρ_fld * δ_fld
    delta_ncdm_ein = delta_ncdm
    theta_ncdm_ein = theta_ncdm
    delta_rho = (rho_g * delta_g_ein + rho_b * delta_b + rho_cdm * delta_cdm
                 + rho_ur * delta_ur_ein + rho_ncdm * delta_ncdm_ein
                 + rho_de * delta_fld)

    # Total (ρ+p)θ with RSA + ncdm hierarchy
    # cf. CLASS perturbations.c:7185, 7262: (ρ+p)θ_fld = (1+w)ρ_fld * θ_fld
    rho_plus_p_theta = (4.0/3.0 * rho_g * theta_g_ein + rho_b * theta_b
                        + 4.0/3.0 * rho_ur * theta_ur_ein
                        + (rho_ncdm + p_ncdm) * theta_ncdm_ein
                        + (1.0 + w_fld) * rho_de * theta_fld)

    # h' from 00 Einstein CONSTRAINT (NOT evolved!)
    # cf. CLASS line 6612: h' = (k2*eta + 1.5*a2*delta_rho) / (0.5*a'/a)
    h_prime = (k2 * eta + 1.5 * a2 * delta_rho) / (0.5 * a_prime_over_a)

    # η' from 0i Einstein equation
    # cf. CLASS line 6635: η' = 1.5 * a² * (ρ+p)θ / k²  (flat space)
    eta_prime = 1.5 * a2 * rho_plus_p_theta / k2

    # Total pressure perturbation δp with RSA substitution.
    # Keep exact ncdm pressure perturbations even when photon/ur RSA is active.
    # cf. CLASS perturbations.c:7188, 7263: δp_fld = cs2*δρ_fld + (cs2-ca2)*3ℋ(ρ+p)θ/k²
    delta_p_ncdm_ein = rho_ncdm * delta_p_over_rho_ncdm
    # Adiabatic sound speed: c_a² = w - (dw/dlna)/(3(1+w))
    # dw/dlna = a * dw/da = -a * wa
    # cf. CLASS perturbations.c:9370
    one_plus_w_fld = 1.0 + w_fld
    safe_one_plus_w = jnp.where(jnp.abs(one_plus_w_fld) > 1e-10, one_plus_w_fld, 1.0)
    ca2_fld = w_fld + a * params.wa / (3.0 * safe_one_plus_w)
    delta_p_fld = (cs2_fld * rho_de * delta_fld
                   + (cs2_fld - ca2_fld) * 3.0 * a_prime_over_a
                   * one_plus_w_fld * rho_de * theta_fld / k2)
    delta_p = rho_g * delta_g_ein / 3.0 + rho_ur * delta_ur_ein / 3.0 + delta_p_ncdm_ein + delta_p_fld

    # α = (h' + 6η') / (2k²) -- gauge variable
    alpha = (h_prime + 6.0 * eta_prime) / (2.0 * k2)

    # metric_shear = k²α = (h' + 6η')/2, source for l=2 equations
    # cf. CLASS perturbations.c:8984
    metric_shear = k2 * alpha
    # metric_continuity = h'/2 in synchronous gauge
    metric_continuity = h_prime / 2.0

    # === CDM ===
    # cf. CLASS: δ'_cdm = -h'/2 (θ_cdm = 0 in synchronous gauge)
    delta_cdm_prime = -h_prime / 2.0

    # === TCA PHOTON SHEAR (needed for photon hierarchy l=2 TCA) ===
    # Step 1: First-order shear (cf. CLASS perturbations.c:10193)
    tca_shear_g_1st = 16.0 / 45.0 * tau_c * (theta_g + metric_shear)
    tca_F_g_2_1st = 2.0 * tca_shear_g_1st

    # Step 2: alpha_prime using TCA-blended and RSA-corrected shear
    # During TCA: F_g_2 → tca_F_g_2; during RSA: F_g_2 → 0
    # cf. CLASS perturbations.c:8259-8265 (RSA shear substitution)
    F_g_2_blended = _tca_blend(is_tca, tca_F_g_2_1st, F_g[2])
    F_g_2_blended = jnp.where(is_rsa, 0.0, F_g_2_blended)
    F_ur_2_blended = jnp.where(is_rsa, 0.0, F_ur[2])
    # ncdm shear: use integrated moments from Ψ_l(q) hierarchy.
    # CLASS does not zero ncdm shear under photon/ur RSA.
    shear_ncdm_blended = shear_ncdm_F2
    rho_plus_p_shear = (2.0/3.0 * rho_g * F_g_2_blended
                        + 2.0/3.0 * rho_ur * F_ur_2_blended
                        + (rho_ncdm + p_ncdm) * shear_ncdm_blended)
    alpha_prime = (-2.0 * a_prime_over_a * alpha
                   + eta
                   - 4.5 * (a2 / k2) * rho_plus_p_shear)

    # Step 3: Second-order shear correction (compromise_CLASS, cf. perturbations.c:10315)
    # Needs theta_prime_0 and metric_shear_prime
    R_tca = 4.0 * rho_g / (3.0 * rho_b)
    theta_prime_0 = (-a_prime_over_a * theta_b + k2 * (cs2 * delta_b + R_tca / 4.0 * delta_g)) / (1.0 + R_tca)
    metric_shear_prime = k2 * alpha_prime
    # dtau_c = -ddkappa*tau_c^2 (cf. CLASS perturbations.c:10074)
    # Reuse dkd_dloga computed above for the RSA reionization correction.
    ddkappa_rhs = dkd_dloga * a_prime_over_a
    dtau_c_rhs = -ddkappa_rhs * tau_c * tau_c
    # Apply second-order shear correction
    tca_shear_g = ((1.0 - 11.0/6.0 * dtau_c_rhs) * tca_shear_g_1st
                   - 11.0/6.0 * tau_c * 16.0/45.0 * tau_c * (theta_prime_0 + metric_shear_prime))
    tca_F_g_2 = 2.0 * tca_shear_g

    # === BARYON VELOCITY (TCA/full blended via shared helper) ===
    R = 4.0 * rho_g / (3.0 * rho_b)
    theta_b_prime = _compute_theta_b_prime_blended(
        theta_b, delta_b, theta_g, delta_g, F_g[2], G_g_0, G_g_2,
        a_prime_over_a, cs2, k, k2, kappa_dot,
        rho_g, rho_b, bg, th, loga, a, h_prime, eta_prime, is_tca, tau_c,
        alpha_prime=alpha_prime, dkd_dloga=dkd_dloga,
    )

    # === TCA PHOTON VELOCITY ===
    # Need TCA theta_b' for photon velocity computation
    # Recompute TCA shear and theta_b_tca for photon velocity
    theta_b_tca = _compute_theta_b_prime_blended(
        theta_b, delta_b, theta_g, delta_g, F_g[2], G_g_0, G_g_2,
        a_prime_over_a, cs2, k, k2, kappa_dot,
        rho_g, rho_b, bg, th, loga, a, h_prime, eta_prime,
        jnp.ones_like(is_tca), tau_c,  # force TCA mode
        alpha_prime=alpha_prime, dkd_dloga=dkd_dloga,
    )
    # cf. CLASS perturbations.c:9204-9206
    theta_g_tca = -(theta_b_tca + a_prime_over_a * theta_b - k2 * cs2 * delta_b) / R \
        + k2 * (0.25 * delta_g - tca_shear_g)
    F1_prime_tca = 4.0 * theta_g_tca / (3.0 * k)

    # === FULL (non-TCA) BARYONS ===
    delta_b_prime = -theta_b - h_prime / 2.0

    # === PHOTON HIERARCHY ===
    dy = jnp.zeros_like(y)

    # l=0 (monopole): δ'_γ = -4/3 θ_γ - 2/3 h'
    # In F_l convention: F'_0 = -k F_1 - 2/3 h'
    # Same in both TCA and full (monopole equation is identical)
    # DEBUG: check shapes
    dy = dy.at[idx['F_g_0']].set(-k * F_g[1] - 2.0/3.0 * h_prime)

    # l=1 (dipole): different in TCA vs full
    # Full: F'_1 = k/3 (F_0 - 2F_2) - κ'(F_1 - 4θ_b/(3k))
    # cf. CLASS perturbations.c:9127-9130
    F1_source = -kappa_dot * (F_g[1] - 4.0 * theta_b / (3.0 * k))
    F1_prime_full = k/3.0 * (F_g[0] - 2.0*F_g[2]) + F1_source
    F1_prime = _tca_blend(is_tca, F1_prime_tca, F1_prime_full)
    dy = dy.at[idx['F_g_1']].set(F1_prime)

    # l=2 to l_max-1
    def photon_hierarchy_step(l, dy_acc):
        Fl_prime = k/(2.0*l+1.0) * (l*F_g[l-1] - (l+1.0)*F_g[jnp.minimum(l+1, l_max_g)]) - kappa_dot*F_g[l]
        # For l=2: add metric shear source 8/15*metric_shear (divided by the F_l normalization)
        # cf. CLASS perturbations.c:9137-9140
        Fl_prime = Fl_prime + jnp.where(l == 2, 8.0/15.0 * metric_shear + kappa_dot * Pi / 10.0, 0.0)

        # TCA for l=2: drive F_g_2 toward tca_F_g_2 = 2*sigma_g^{tca}
        # F'_2^{tca} = (tca_F_g_2 - F_g_2) / tau_c  (relax toward TCA value)
        # For l>=3: drive F_g_l toward zero: F'_l^{tca} = -F_g_l / tau_c
        F2_prime_tca = (tca_F_g_2 - F_g[2]) / tau_c
        Fl_prime_tca = jnp.where(l == 2, F2_prime_tca, -F_g[l] / tau_c)

        Fl_prime = _tca_blend(is_tca, Fl_prime_tca, Fl_prime)
        return dy_acc.at[idx['F_g_start'] + l].set(Fl_prime)
    dy = jax.lax.fori_loop(2, l_max_g, photon_hierarchy_step, dy)

    # l=l_max (truncation using CLASS closure: cotKgen = 1/(k*tau) for flat space)
    # cf. CLASS perturbations.c:8882-8893, 9159-9161
    # The free-streaming solution j_l(k*tau) gives the closure relation:
    #   F_{l+1} ≈ (2l+1)/(k*tau) * F_l - F_{l-1}
    # Substituting into the hierarchy gives:
    #   dF_l/dτ = k*F_{l-1} - (l+1)/tau * F_l - κ̇*F_l
    # Cap truncation rate: for k*tau < 1, hierarchy at l_max is negligible
    # (free-streaming hasn't developed to l_max yet), so capping is safe.
    # This prevents extreme stiffness at early times with low l_max.
    tau_safe = jnp.maximum(tau, 1.0 / jnp.maximum(k, 1e-10))
    F_lmax_prime_full = k*F_g[l_max_g-1] - (l_max_g+1.0)/tau_safe*F_g[l_max_g] - kappa_dot*F_g[l_max_g]
    F_lmax_prime_tca = -F_g[l_max_g] / tau_c
    F_lmax_prime = _tca_blend(is_tca, F_lmax_prime_tca, F_lmax_prime_full)
    dy = dy.at[idx['F_g_start'] + l_max_g].set(F_lmax_prime)

    # === RSA (Radiation Streaming Approximation) ===
    # After recombination, photons free-stream and hierarchy moments cascade
    # to high l. Truncation at l_max causes ringing that contaminates the
    # metric via Einstein equations. RSA damps the hierarchy toward algebraic
    # targets computed from the metric, preventing this contamination.
    #
    # cf. CLASS perturbations.c:6235-6243, 10408-10449
    # Condition: tau*k > pt_rsa_trigger_tau_over_tau_k (45) AND
    # tau > ThermoResult.tau_free_streaming (CLASS's two triggers, see the RSA
    # CRITERION block above), each as a sigmoid so that the relaxation rate is
    # smooth in tau and in the cosmological parameters (AD): width 2 in k*tau,
    # _RSA_TAU_BLEND_WIDTH in tau.
    # Targets (synchronous gauge):
    #   delta_g_rsa = 4/k² * (aH*h' - k²*eta)
    #   theta_g_rsa = -h'/2  →  F_1_rsa = -2*h'/(3*k)
    #   F_l_rsa = 0 for l >= 2
    #
    # Implementation: add relaxation term  rsa_crit * (target - F_l) * k
    # This damps toward RSA on a timescale ~1/k (conformal Hubble time for
    # the mode), which is fast enough to prevent ringing but slow enough for
    # the ODE solver to handle.
    tau_k = tau * k
    rsa_crit = (jax.nn.sigmoid(0.5 * (tau_k - rsa_tau_over_tau_k))
                * jax.nn.sigmoid((tau - th.tau_free_streaming) / _RSA_TAU_BLEND_WIDTH))

    # RSA targets
    delta_g_rsa = 4.0 / k2 * (a_prime_over_a * h_prime - k2 * eta)
    F_g_1_rsa = -2.0 * h_prime / (3.0 * k)

    # Damping rate: k is the natural rate for free-streaming modes
    rsa_rate = rsa_crit * k
    # Gate on module-level flag (allows disabling for testing)
    rsa_rate = jnp.where(_RSA_DAMPING_ENABLED, rsa_rate, 0.0)

    # Apply RSA relaxation to monopole and dipole
    dy = dy.at[idx['F_g_0']].add(rsa_rate * (delta_g_rsa - F_g[0]))
    dy = dy.at[idx['F_g_1']].add(rsa_rate * (F_g_1_rsa - F_g[1]))

    # Apply RSA damping to l >= 2 (target = 0)
    def rsa_damp_step(l, dy_acc):
        return dy_acc.at[idx['F_g_start'] + l].add(-rsa_rate * F_g[l])
    dy = jax.lax.fori_loop(2, l_max_g + 1, rsa_damp_step, dy)

    if has_polarization:
        # === POLARIZATION HIERARCHY ===
        # During TCA, all polarization is zero (scattering damps it instantly).
        # Drive polarization to zero: G'_l = -G_l / tau_c
        G0_full = -k*G_g[1] - kappa_dot*(G_g[0] - Pi/2.0)
        G0_tca = -G_g[0] / tau_c
        dy = dy.at[idx['G_g_0']].set(_tca_blend(is_tca, G0_tca, G0_full))

        G1_full = k/3.0*(G_g[0] - 2.0*G_g[2]) - kappa_dot*G_g[1]
        G1_tca = -G_g[1] / tau_c
        dy = dy.at[idx['G_g_1']].set(_tca_blend(is_tca, G1_tca, G1_full))

        def pol_hierarchy_step(l, dy_acc):
            Gl_prime = k/(2.0*l+1.0)*(l*G_g[l-1] - (l+1.0)*G_g[jnp.minimum(l+1, l_max_pol)]) - kappa_dot*G_g[l]
            Gl_prime = Gl_prime + jnp.where(l == 2, kappa_dot * Pi / 10.0, 0.0)
            Gl_prime_tca = -G_g[l] / tau_c
            Gl_prime = _tca_blend(is_tca, Gl_prime_tca, Gl_prime)
            return dy_acc.at[idx['G_g_start'] + l].set(Gl_prime)
        dy = jax.lax.fori_loop(2, l_max_pol, pol_hierarchy_step, dy)

        G_lmax_prime_full = k*G_g[l_max_pol-1] - (l_max_pol+1.0)/tau_safe*G_g[l_max_pol] - kappa_dot*G_g[l_max_pol]
        G_lmax_prime_tca = -G_g[l_max_pol] / tau_c
        dy = dy.at[idx['G_g_start'] + l_max_pol].set(_tca_blend(is_tca, G_lmax_prime_tca, G_lmax_prime_full))

    # === MASSLESS NEUTRINO HIERARCHY ===
    # Neutrinos have no scattering — no TCA. Full hierarchy at all times.
    dy = dy.at[idx['F_ur_0']].set(-k*F_ur[1] - 2.0/3.0*h_prime)
    dy = dy.at[idx['F_ur_1']].set(k/3.0*(F_ur[0] - 2.0*F_ur[2]))

    def ur_hierarchy_step(l, dy_acc):
        Fl_prime = k/(2.0*l+1.0)*(l*F_ur[l-1] - (l+1.0)*F_ur[jnp.minimum(l+1, l_max_ur)])
        # For l=2: add metric shear source (same as photons but without scattering)
        # cf. CLASS perturbations.c:9434-9439
        Fl_prime = Fl_prime + jnp.where(l == 2, 8.0/15.0 * metric_shear, 0.0)
        return dy_acc.at[idx['F_ur_start'] + l].set(Fl_prime)
    dy = jax.lax.fori_loop(2, l_max_ur, ur_hierarchy_step, dy)

    F_ur_lmax_prime = k*F_ur[l_max_ur-1] - (l_max_ur+1.0)/tau_safe*F_ur[l_max_ur]
    dy = dy.at[idx['F_ur_start'] + l_max_ur].set(F_ur_lmax_prime)

    # RSA damping for massless neutrinos (same physics as photons, no scattering)
    # Targets: delta_ur_rsa = delta_g_rsa (same for all relativistic species)
    #          F_ur_1_rsa = F_g_1_rsa = -2h'/(3k)
    #          F_ur_l = 0 for l >= 2
    delta_ur_rsa = delta_g_rsa
    F_ur_1_rsa = F_g_1_rsa
    dy = dy.at[idx['F_ur_0']].add(rsa_rate * (delta_ur_rsa - F_ur[0]))
    dy = dy.at[idx['F_ur_1']].add(rsa_rate * (F_ur_1_rsa - F_ur[1]))
    def rsa_damp_ur_step(l, dy_acc):
        return dy_acc.at[idx['F_ur_start'] + l].add(-rsa_rate * F_ur[l])
    dy = jax.lax.fori_loop(2, l_max_ur + 1, rsa_damp_ur_step, dy)

    if has_polarization:
        # RSA damping for polarization (target = 0 for all moments)
        def rsa_damp_pol_step(l, dy_acc):
            return dy_acc.at[idx['G_g_start'] + l].add(-rsa_rate * G_g[l])
        dy = jax.lax.fori_loop(0, l_max_pol + 1, rsa_damp_pol_step, dy)

    # === MASSIVE NEUTRINO (ncdm) BOLTZMANN HIERARCHY Ψ_l(q) ===
    # Full phase-space evolution for each momentum bin q.
    # cf. CLASS perturbations.c:9575-9625
    #
    # dΨ_0/dτ = -(kq/ε)Ψ_1 + (h'/6)*dlnf0/dlnq
    # dΨ_1/dτ = (kq/ε)/3*(Ψ_0 - 2Ψ_2)  [metric_euler=0 sync gauge]
    # dΨ_2/dτ = (kq/ε)/5*(2Ψ_1 - 3Ψ_3) - (2/15)*metric_shear*dlnf0/dlnq
    # dΨ_l/dτ = (kq/ε)/(2l+1)*(lΨ_{l-1} - (l+1)Ψ_{l+1})  for l>2
    # dΨ_lmax/dτ = (kq/ε)*Ψ_{lmax-1} - (lmax+1)/τ*Ψ_lmax  (Ma & Bertschinger closure)
    n_l_ncdm = l_max_ncdm + 1
    ncdm_start = idx['psi_ncdm_start']
    epsilon_ncdm = jnp.sqrt(q_ncdm_qw**2 + (M_ncdm_qw * a)**2)
    has_ncdm_fluid = idx["ncdm_fluid_end"] > idx["ncdm_fluid_start"]

    if n_q > 0:
        def ncdm_hierarchy_all_q(iq, dy_acc):
            """Evolve all multipoles for q-bin iq."""
            q_i = q_ncdm_qw[iq]
            eps_i = epsilon_ncdm[iq]
            dlnf0_i = dlnf0_ncdm_qw[iq]
            kq_over_eps = k * q_i / eps_i
            base = ncdm_start + iq * n_l_ncdm

            # Extract Ψ values for this q-bin
            psi = jax.lax.dynamic_slice(y, (base,), (n_l_ncdm,))

            # l=0: monopole
            dpsi_0 = -kq_over_eps * psi[1] + (h_prime / 6.0) * dlnf0_i
            dy_acc = dy_acc.at[base].set(dpsi_0)

            # l=1: dipole (metric_euler = 0 in synchronous gauge)
            dpsi_1 = kq_over_eps / 3.0 * (psi[0] - 2.0 * psi[2])
            dy_acc = dy_acc.at[base + 1].set(dpsi_1)

            # l=2: quadrupole (with metric shear source)
            psi_3 = jnp.where(l_max_ncdm >= 3, psi[jnp.minimum(3, l_max_ncdm)], 0.0)
            dpsi_2 = kq_over_eps / 5.0 * (2.0 * psi[1] - 3.0 * psi_3) \
                      - (2.0 / 15.0) * metric_shear * dlnf0_i
            dy_acc = dy_acc.at[base + 2].set(dpsi_2)

            # l=3 to l_max-1: standard hierarchy
            def ncdm_l_step(l, dy_inner):
                psi_lm1 = psi[l - 1]
                psi_lp1 = psi[jnp.minimum(l + 1, l_max_ncdm)]
                dpsi_l = kq_over_eps / (2.0 * l + 1.0) * (
                    l * psi_lm1 - (l + 1.0) * psi_lp1)
                return dy_inner.at[base + l].set(dpsi_l)
            dy_acc = jax.lax.fori_loop(3, l_max_ncdm, ncdm_l_step, dy_acc)

            # l=l_max: truncation (Ma & Bertschinger closure)
            # CLASS uses k*cotKgen = 1/tau in the flat case here rather than
            # the capped photon ``tau_safe`` helper above.
            # cf. perturbations.c:9124-9128
            tau_ncdm_closure = jnp.maximum(tau, 1.0e-30)
            dpsi_lmax = kq_over_eps * psi[l_max_ncdm - 1] \
                        - (l_max_ncdm + 1.0) / tau_ncdm_closure * psi[l_max_ncdm]
            dy_acc = dy_acc.at[base + l_max_ncdm].set(dpsi_lmax)

            return dy_acc

        dy = jax.lax.fori_loop(0, n_q, ncdm_hierarchy_all_q, dy)
        # The hierarchy's own time derivative, before the damping below; the
        # fluid variables follow its moments until the switch.
        dy_ncdm_hierarchy = dy

        # Smooth damping of ncdm hierarchy when fluid approximation is active.
        # Instead of the hard ``jax.lax.cond`` freeze, we multiply the hierarchy
        # RHS by ``(1 - w_ncdmfa)`` so it is smoothly suppressed near and beyond
        # the transition. Inside the narrow blend window (k*tau 29-33) the
        # damped hierarchy lags for only ~6% of the switch time.
        def damp_ncdm_hierarchy(iq, dy_acc):
            base = ncdm_start + iq * n_l_ncdm
            def damp_l(l, dy_inner):
                return dy_inner.at[base + l].set((1.0 - w_ncdmfa) * dy_inner[base + l])
            return jax.lax.fori_loop(0, n_l_ncdm, damp_l, dy_acc)

        dy = jax.lax.fori_loop(0, n_q, damp_ncdm_hierarchy, dy)

        if has_ncdm_fluid:
            fluid_delta = y[idx['ncdm_fluid_delta']]
            fluid_theta = y[idx['ncdm_fluid_theta']]
            fluid_shear = y[idx['ncdm_fluid_shear']]
            w_safe = jnp.maximum(w_ncdm, 1e-30)
            p_safe = jnp.maximum(p_ncdm, 1e-30)
            rho_plus_p_safe = jnp.maximum(1.0 + w_ncdm, 1e-30)
            ceff2_ncdm = ca2_ncdm
            cvis2_ncdm = jnp.where(
                ncdmfa_mode_code == 1,
                w_ncdm,
                3.0 * w_ncdm * ca2_ncdm,
            )
            metric_euler = 0.0  # vanishes in synchronous gauge
            fluid_delta_prime = -(1.0 + w_ncdm) * (fluid_theta + metric_continuity) \
                - 3.0 * a_prime_over_a * (ceff2_ncdm - w_ncdm) * fluid_delta
            fluid_theta_prime = -a_prime_over_a * (1.0 - 3.0 * ca2_ncdm) * fluid_theta \
                + ceff2_ncdm / rho_plus_p_safe * k2 * fluid_delta \
                - k2 * fluid_shear + metric_euler
            fluid_shear_mb = -3.0 * (
                a_prime_over_a * (2.0 / 3.0 - ca2_ncdm - pseudo_p_ncdm / (3.0 * p_safe))
                + 1.0 / tau_safe
            ) * fluid_shear + 8.0 / 3.0 * cvis2_ncdm / rho_plus_p_safe * (fluid_theta + metric_shear)
            fluid_shear_hu = -3.0 * a_prime_over_a * ca2_ncdm / w_safe * fluid_shear \
                + 8.0 / 3.0 * cvis2_ncdm / rho_plus_p_safe * (fluid_theta + metric_shear)
            fluid_shear_class = -3.0 * (
                a_prime_over_a * (2.0 / 3.0 - ca2_ncdm - pseudo_p_ncdm / (3.0 * p_safe))
                + 1.0 / tau_safe
            ) * fluid_shear + 8.0 / 3.0 * cvis2_ncdm / rho_plus_p_safe * (fluid_theta + metric_continuity)
            fluid_shear_prime = jnp.where(
                ncdmfa_mode_code == 1,
                fluid_shear_hu,
                jnp.where(ncdmfa_mode_code == 0, fluid_shear_mb, fluid_shear_class),
            )
            # Before the switch (w_ncdmfa ≈ 0) the fluid variables follow the
            # exact time derivative of the hierarchy's moments, so they equal
            # the moments at the switch: CLASS starts its fluid from them there
            # (perturbations.c:4920-4987). The moments (delta, theta, shear) are
            # linear in Psi_l(q) with coefficients set by epsilon(q, a); their
            # tau-derivative is the projection of dPsi/dtau plus the explicit
            # a-dependence times a' = a * aH, one forward-mode pass over the
            # n_q momenta. The adiabatic initial conditions set the fluid
            # variables to the moments at tau_ini. Until smsharma/clax#46 they
            # relaxed toward the moments at 20 max(aH, 1/tau) instead: ~5% behind
            # a delta_ncdm growing as tau^2, and pulled toward the damped,
            # stalled hierarchy inside the blend (delta_ncdm 40% low today at
            # k = 3.7e-3 Mpc^-1, 0.15 eV).
            _, (ddelta_ncdm_h, dtheta_ncdm_h, dshear_ncdm_h) = jax.jvp(
                lambda y_, a_: _ncdm_hierarchy_observables(
                    y_, q_ncdm_qw, w_ncdm_qw, M_ncdm_qw, a_, k, idx
                )[:3],
                (y, a),
                (dy_ncdm_hierarchy, a * a_prime_over_a),
            )
            fluid_delta_rhs = w_ncdmfa * fluid_delta_prime + (1.0 - w_ncdmfa) * ddelta_ncdm_h
            fluid_theta_rhs = w_ncdmfa * fluid_theta_prime + (1.0 - w_ncdmfa) * dtheta_ncdm_h
            fluid_shear_rhs = w_ncdmfa * fluid_shear_prime + (1.0 - w_ncdmfa) * dshear_ncdm_h

            dy = dy.at[idx['ncdm_fluid_delta']].set(fluid_delta_rhs)
            dy = dy.at[idx['ncdm_fluid_theta']].set(fluid_theta_rhs)
            dy = dy.at[idx['ncdm_fluid_shear']].set(fluid_shear_rhs)

    # === SET METRIC DERIVATIVES ===
    dy = dy.at[idx['eta']].set(eta_prime)
    dy = dy.at[idx['h_prime']].set(0.0)  # h' is not evolved (constraint), keep dummy at 0

    # === SET MATTER DERIVATIVES ===
    dy = dy.at[idx['delta_cdm']].set(delta_cdm_prime)
    dy = dy.at[idx['delta_b']].set(delta_b_prime)
    dy = dy.at[idx['theta_b']].set(theta_b_prime)

    # === DARK ENERGY FLUID PERTURBATIONS ===
    # cf. CLASS perturbations.c:9375-9385 (standard fluid equations, synchronous gauge)
    # δ'_fld = -(1+w)(θ_fld + h'/2) - 3(cs2-w)ℋ δ_fld - 9(1+w)(cs2-ca2)ℋ² θ_fld/k²
    # θ'_fld = -(1-3cs2)ℋ θ_fld + cs2 k²/(1+w) δ_fld
    delta_fld_prime = (
        -one_plus_w_fld * (theta_fld + metric_continuity)
        - 3.0 * (cs2_fld - w_fld) * a_prime_over_a * delta_fld
        - 9.0 * one_plus_w_fld * (cs2_fld - ca2_fld)
        * a_prime_over_a * a_prime_over_a * theta_fld / k2
    )
    theta_fld_prime = (
        -(1.0 - 3.0 * cs2_fld) * a_prime_over_a * theta_fld
        + cs2_fld * k2 / safe_one_plus_w * delta_fld
    )
    dy = dy.at[idx['delta_fld']].set(delta_fld_prime)
    dy = dy.at[idx['theta_fld']].set(theta_fld_prime)

    return dy


# ---------------------------------------------------------------------------
# Source function extraction
# ---------------------------------------------------------------------------

def _extract_sources(y, k, tau, bg, th, idx, params,
                     q_ncdm=None, w_ncdm=None, M_ncdm=0.0,
                     ncdmfa_mode_code: int = 3,
                     ncdmfa_trigger: float = 31.0,
                     rsa_trigger_tau_over_tau_k: float = 45.0):
    """Extract CMB source functions from the perturbation state.

    Uses the non-IBP form: S_T0 × j_l + S_T1 × j_l' in the transfer integral.
    S_T0 = SW + ISW, S_T1 = Doppler (original form, not integration-by-parts).

    The Newtonian gauge potential Φ = η - ℋα is used for the ISW free-streaming
    term (more accurate than using η directly), while the SW uses the synchronous
    gauge form g*(δ_g/4 + η) which is numerically stable.

    cf. CLASS perturbations.c: perturbations_source_functions()
    cf. CLASS perturbations.c:6611-6674 (Einstein constraints)
    """
    loga = bg.loga_of_tau.evaluate(tau)
    a = jnp.exp(loga)
    H = bg.H_of_loga.evaluate(loga)
    a_prime_over_a = a * H  # ℋ = conformal Hubble
    k2 = k * k
    a2 = a * a

    kappa_dot = th.kappa_dot_of_loga.evaluate(loga)
    exp_m_kappa = th.exp_m_kappa_of_loga.evaluate(loga)
    g = th.g_of_loga.evaluate(loga)  # visibility

    # Unpack state vector
    eta = y[idx['eta']]
    delta_g = y[idx['F_g_0']]
    F_g_1 = y[idx['F_g_1']]
    F_g_2 = y[idx['F_g_2']]
    theta_b = y[idx['theta_b']]
    delta_b = y[idx['delta_b']]
    delta_cdm = y[idx['delta_cdm']]

    has_polarization = idx.get('has_polarization', True)
    if has_polarization:
        G_g_0 = y[idx['G_g_0']]
        G_g_2 = y[idx['G_g_2']]
    else:
        G_g_0 = jnp.array(0.0, dtype=y.dtype)
        G_g_2 = jnp.array(0.0, dtype=y.dtype)
    Pi = F_g_2 + G_g_0 + G_g_2

    F_ur_0 = y[idx['F_ur_0']]
    F_ur_1 = y[idx['F_ur_1']]
    F_ur_2 = y[idx['F_ur_2']]

    # Background densities
    rho_g = bg.rho_g_of_loga.evaluate(loga)
    rho_b = bg.rho_b_of_loga.evaluate(loga)
    rho_cdm = bg.rho_cdm_of_loga.evaluate(loga)
    rho_ur = bg.rho_ur_of_loga.evaluate(loga)
    rho_ncdm, p_ncdm, _, _, _ = _ncdm_background_quantities(bg, loga)
    rho_de = bg.rho_de_of_loga.evaluate(loga)
    w_fld = params.w0 + params.wa * (1.0 - a)

    # Dark energy fluid perturbation variables
    delta_fld = y[idx['delta_fld']]
    theta_fld = y[idx['theta_fld']]

    # Massive neutrino integrated moments from Ψ_l(q) hierarchy
    n_q = idx['n_q_ncdm']
    if n_q > 0 and q_ncdm is not None:
        delta_ncdm_src, theta_ncdm_src, shear_ncdm_F2_src, _ = _ncdm_observables_from_state(
            y, tau, k, bg, idx, q_ncdm, w_ncdm, M_ncdm, ncdmfa_mode_code, ncdmfa_trigger
        )
    else:
        delta_ncdm_src = F_ur_0
        theta_ncdm_src = 3.0 * k * F_ur_1 / 4.0
        shear_ncdm_F2_src = F_ur_2 / 2.0

    # --- Einstein constraints WITH RSA substitution ---
    theta_g_raw = 3.0 * k * F_g_1 / 4.0
    theta_ur_raw = 3.0 * k * F_ur_1 / 4.0

    # RSA criterion (same as the ODE RHS: k*tau > pt_rsa_trigger_tau_over_tau_k
    # and tau > ThermoResult.tau_free_streaming, CLASS's two triggers)
    tau_k = tau * k
    is_rsa = (tau_k > rsa_trigger_tau_over_tau_k) & (tau > th.tau_free_streaming)

    # First compute raw h' (needed for RSA algebraic values)
    # ncdm: use integrated moments from hierarchy; includes fld
    delta_rho_raw = (rho_g * delta_g + rho_b * delta_b + rho_cdm * delta_cdm
                     + rho_ur * F_ur_0 + rho_ncdm * delta_ncdm_src
                     + rho_de * delta_fld)
    h_prime_raw = (k2 * eta + 1.5 * a2 * delta_rho_raw) / (0.5 * a_prime_over_a)

    # RSA photon/neutrino values (cf. CLASS perturbations.c:10417-10447)
    rsa_delta_g_ein = (4.0 / k2) * (a_prime_over_a * h_prime_raw - k2 * eta) \
                      - (4.0 / k2) * kappa_dot * (theta_b + 0.5 * h_prime_raw)
    rsa_theta_g = -0.5 * h_prime_raw
    # Reionization correction for theta_g (rsa_MD_with_reio)
    # cf. CLASS perturbations.c:10427-10435
    dkd_dloga_src = th.dkappa_dot_dloga_of_loga.evaluate(loga)
    ddkappa_src = dkd_dloga_src * a_prime_over_a  # d²κ/dτ²
    cs2_src = th.cs2_of_loga.evaluate(loga)
    rsa_theta_g = rsa_theta_g + (3.0 / k2) * (
        ddkappa_src * (theta_b + 0.5 * h_prime_raw)
        + kappa_dot * (-a_prime_over_a * theta_b
                       + cs2_src * k2 * delta_b
                       - a_prime_over_a * h_prime_raw
                       + k2 * eta))
    rsa_delta_ur = (4.0 / k2) * (a_prime_over_a * h_prime_raw - k2 * eta)
    rsa_theta_ur = -0.5 * h_prime_raw

    # Substitute RSA values in Einstein equations
    delta_g_ein = jnp.where(is_rsa, rsa_delta_g_ein, delta_g)
    theta_g_ein = jnp.where(is_rsa, rsa_theta_g, theta_g_raw)
    delta_ur_ein = jnp.where(is_rsa, rsa_delta_ur, F_ur_0)
    theta_ur_ein = jnp.where(is_rsa, rsa_theta_ur, theta_ur_raw)

    # ncdm: keep exact integrated moments even when photon/ur RSA is active.
    delta_ncdm_ein_src = delta_ncdm_src
    theta_ncdm_ein_src = theta_ncdm_src
    delta_rho = (rho_g * delta_g_ein + rho_b * delta_b + rho_cdm * delta_cdm
                 + rho_ur * delta_ur_ein + rho_ncdm * delta_ncdm_ein_src
                 + rho_de * delta_fld)

    rho_plus_p_theta = (4.0/3.0 * rho_g * theta_g_ein + rho_b * theta_b
                        + 4.0/3.0 * rho_ur * theta_ur_ein
                        + (rho_ncdm + p_ncdm) * theta_ncdm_ein_src
                        + (1.0 + w_fld) * rho_de * theta_fld)

    # h' from 00 Einstein CONSTRAINT (now with RSA-corrected densities)
    # cf. CLASS perturbations.c:6612
    h_prime = (k2 * eta + 1.5 * a2 * delta_rho) / (0.5 * a_prime_over_a)

    # η' from 0i Einstein equation
    # cf. CLASS perturbations.c:6635
    eta_prime = 1.5 * a2 * rho_plus_p_theta / k2

    # α = (h' + 6η')/(2k²) -- gauge shear potential
    # cf. CLASS perturbations.c:6644
    alpha = (h_prime + 6.0 * eta_prime) / (2.0 * k2)

    # α' from trace-free ij Einstein constraint (also RSA-corrected photon/ur shear)
    # cf. CLASS perturbations.c:6671-6674
    # For RSA: photon shear → 0, neutrino shear → 0
    F_g_2_ein = jnp.where(is_rsa, 0.0, F_g_2)
    F_ur_2_ein = jnp.where(is_rsa, 0.0, F_ur_2)
    shear_ncdm_ein_src = shear_ncdm_F2_src
    rho_plus_p_shear = (2.0/3.0 * rho_g * F_g_2_ein
                        + 2.0/3.0 * rho_ur * F_ur_2_ein
                        + (rho_ncdm + p_ncdm) * shear_ncdm_ein_src)
    alpha_prime = (-2.0 * a_prime_over_a * alpha
                   + eta
                   - 4.5 * (a2 / k2) * rho_plus_p_shear)

    # Newtonian gauge potential Φ = η - ℋα
    phi_newt = eta - a_prime_over_a * alpha

    # Φ' = η' - ℋ'α - ℋα' (for ISW)
    dH_dloga = bg.H_of_loga.derivative(loga)
    H_prime_conformal = a_prime_over_a * (a_prime_over_a + a * dH_dloga)
    phi_prime = eta_prime - H_prime_conformal * alpha - a_prime_over_a * alpha_prime

    # === RSA substitution in source functions (CLASS perturbations.c:7553-7567) ===
    # After recombination, CLASS substitutes RSA-corrected values for delta_g and P.
    # Uses the FINAL h_prime (RSA-corrected from Einstein eqs above).
    # is_rsa was already computed above in the Einstein constraints section.
    # cf. CLASS perturbations.c:7553-7556, 10417-10426
    rsa_delta_g_src = (4.0 / k2) * (a_prime_over_a * h_prime - k2 * eta) \
                      - (4.0 / k2) * kappa_dot * (theta_b + 0.5 * h_prime)
    delta_g_src = jnp.where(is_rsa, rsa_delta_g_src, delta_g)
    Pi_src = jnp.where(is_rsa, 0.0, Pi)

    # === Source functions (CLASS synchronous gauge IBP form) ===
    # cf. CLASS perturbations.c:7660-7678
    # C_l = 4π ∫ dlnk P_R(k) |T_l(k)|²  (Dodelson 2003, eq. 9.35)
    # T_l(k) = ∫ dτ S_T0(k,τ) j_l(kχ)  (IBP form: only j_l needed)
    #
    # The IBP form is the gauge-invariant transfer function formula.
    # Doppler is integrated by parts: g*v_b*j_l' → (g'*v_b + g*v_b')/k² * j_l

    # g' = dg/dτ (use pre-computed analytic value)
    # CLASS thermodynamics.c:3482: g' = (κ̈ + κ̇²) e^{-κ}
    g_prime = th.g_prime_of_loga.evaluate(loga)

    # θ_b' from the ODE RHS, consistent with TCA/full switching.
    # CRITICAL: CLASS (perturbations.c:7535) uses dy[theta_b] directly from the
    # RHS evaluation, which includes TCA/full switching. We must do the same.
    # Use the shared helper to reproduce the exact same TCA blending as the RHS.
    cs2 = th.cs2_of_loga.evaluate(loga)

    is_tca, tau_c = _compute_tca_criterion(kappa_dot, a_prime_over_a, k)
    theta_b_prime = _compute_theta_b_prime_blended(
        theta_b, delta_b, theta_g_raw, delta_g, F_g_2, G_g_0, G_g_2,
        a_prime_over_a, cs2, k, k2, kappa_dot,
        rho_g, rho_b, bg, th, loga, a, h_prime, eta_prime, is_tca, tau_c,
        alpha_prime=alpha_prime,
    )

    # === GAUGE SHIFT for Doppler source (CLASS perturbations.c:7632-7633) ===
    # In sync gauge, the gauge-invariant baryon velocity is θ_b + k²α.
    # CLASS absorbs this shift into θ_b before computing the IBP Doppler source,
    # making the total source function gauge-invariant.
    theta_b_shifted = theta_b + k2 * alpha
    theta_b_prime_shifted = theta_b_prime + k2 * alpha_prime

    # SW: g*(δ_g/4 + α')  [cf. perturbations.c:7660]
    # Uses RSA-corrected delta_g when RSA is active
    source_SW = g * (delta_g_src / 4.0 + alpha_prime)

    # ISW (visibility): g*(η - α' - 2ℋα)  [cf. perturbations.c:7662-7664]
    source_ISW_vis = g * (eta - alpha_prime - 2.0 * a_prime_over_a * alpha)

    # ISW (free-streaming): exp(-κ)*2Φ'  [cf. perturbations.c:7665-7667]
    source_ISW_fs = exp_m_kappa * 2.0 * (eta_prime
                                          - H_prime_conformal * alpha
                                          - a_prime_over_a * alpha_prime)

    # Doppler (IBP): (1/k²)*(g*θ_b' + g'*θ_b)  [cf. perturbations.c:7668]
    # Uses SHIFTED velocities (gauge-invariant): θ_b + k²α, θ_b' + k²α'
    source_Doppler = (1.0 / k2) * (g * theta_b_prime_shifted + g_prime * theta_b_shifted)

    # Non-IBP Doppler: g * theta_b_shifted / k (uses j_l' radial function)
    # This bypasses the IBP transformation and directly couples the baryon velocity.
    # The transfer integral becomes: int dtau (g*v_b) * j_l'(kchi) dtau
    # where v_b = theta_b_shifted / k
    source_Doppler_nonIBP = g * theta_b_shifted / k

    # Non-IBP source_T0: SW + ISW_vis + ISW_fs (no Doppler, added via j_l' in harmonic)
    source_T0_noDopp = source_SW + source_ISW_vis + source_ISW_fs

    # IBP source_T0 (original, for comparison)
    source_T0 = source_SW + source_ISW_vis + source_ISW_fs + source_Doppler

    # S_T1: ISW dipole (small in flat space)
    # cf. perturbations.c:7672-7674
    source_T1 = exp_m_kappa * k * (alpha_prime + 2.0 * a_prime_over_a * alpha - eta)

    # S_T2: Quadrupole source (P → 0 under RSA)
    source_T2 = g * Pi_src

    # E-polarization source (P → 0 under RSA)
    # CLASS perturbations.c:7690: source_p = sqrt(6)*g*P where P = Pi/8
    # CLASS transfer.c:4197: radial factor = sqrt(3/8*(l+2)(l+1)l(l-1))
    # Combined factor: sqrt(6)*sqrt(3/8)/8 = 3/16 (no k² dependence!)
    # Our harmonic.py has E_l = sqrt((l+2)(l+1)l(l-1)) * int source_E * j_l/(kchi)^2 dtau
    source_E = 3.0 * g * Pi_src / 16.0

    # Lensing potential source (visibility-weighted, for backward compatibility)
    source_lens = exp_m_kappa * 2.0 * phi_newt

    # Weyl potential (phi+psi) in synchronous gauge, without exp(-kappa).
    # CLASS perturbations.c:7754-7756 (synchronous gauge):
    #   source_phi_plus_psi = y[index_pt_eta] + pvecmetric[index_mt_alpha_prime]
    # The geometric lensing kernel is applied in compute_cl_pp_transfer.
    source_phi_plus_psi = eta + alpha_prime

    # Baryon+CDM density contrast (galaxy-clustering field, CLASS-PT `cb: Yes`)
    delta_cb = (rho_b * delta_b + rho_cdm * delta_cdm) / (rho_b + rho_cdm)

    # Matter density contrast (for P(k))
    # Include ncdm when hierarchy is active (n_q > 0) to match CLASS P_m(k)
    if n_q > 0 and q_ncdm is not None:
        delta_m = (rho_b * delta_b + rho_cdm * delta_cdm + rho_ncdm * delta_ncdm_src) / (rho_b + rho_cdm + rho_ncdm)
    else:
        delta_m = delta_cb

    return (source_T0, source_T1, source_T2, source_E, source_lens, delta_m,
            source_SW, source_ISW_vis, source_ISW_fs, source_Doppler,
            source_Doppler_nonIBP, source_T0_noDopp, source_phi_plus_psi,
            delta_cb)


def _extract_delta_m(
    y,
    k,
    tau,
    bg,
    idx,
    *,
    q_ncdm=None,
    w_ncdm=None,
    M_ncdm=0.0,
    ncdmfa_mode_code: int = 3,
    ncdmfa_trigger: float = 31.0,
):
    """Extract total matter density contrast from one perturbation state."""
    loga = bg.loga_of_tau.evaluate(tau)
    rho_b = bg.rho_b_of_loga.evaluate(loga)
    rho_cdm = bg.rho_cdm_of_loga.evaluate(loga)
    rho_ncdm = bg.rho_ncdm_of_loga.evaluate(loga)

    delta_b = y[idx["delta_b"]]
    delta_cdm = y[idx["delta_cdm"]]
    n_q = idx["n_q_ncdm"]
    if n_q > 0 and q_ncdm is not None:
        delta_ncdm, _, _, _ = _ncdm_observables_from_state(
            y,
            tau,
            k,
            bg,
            idx,
            q_ncdm,
            w_ncdm,
            M_ncdm,
            ncdmfa_mode_code,
            ncdmfa_trigger,
        )
        return (rho_b * delta_b + rho_cdm * delta_cdm + rho_ncdm * delta_ncdm) / (
            rho_b + rho_cdm + rho_ncdm
        )
    return (rho_b * delta_b + rho_cdm * delta_cdm) / (rho_b + rho_cdm)


def _extract_delta_cb(y, tau, bg, idx):
    """Baryon+CDM density contrast from one perturbation state.

    The galaxy-clustering field (CLASS-PT ``cb: Yes``), with the same density
    weighting as the ``delta_cb`` source in ``_extract_sources``. It has no
    ncdm term by construction, so it needs no ncdm quadrature arguments.
    """
    loga = bg.loga_of_tau.evaluate(tau)
    rho_b = bg.rho_b_of_loga.evaluate(loga)
    rho_cdm = bg.rho_cdm_of_loga.evaluate(loga)
    # delta_cb = (rho_b delta_b + rho_cdm delta_cdm)/(rho_b + rho_cdm), cf.
    # perturbations.c:7039 (perturbations_total_stress_energy, `delta_cb =
    # delta_rho_m/rho_m` before the ncdm term is added; delta_rho_m and rho_m
    # accumulate b at :6939-6940 and cdm at :6956-6957). Line numbers read in
    # the CLASS-PT tree (_VERSION_ v3.3.4); stock class_public-3.3.4 not rechecked.
    return (rho_b * y[idx["delta_b"]] + rho_cdm * y[idx["delta_cdm"]]) / (rho_b + rho_cdm)


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------

def _make_tau_grid(tau_min, tau_max, tau_star, n_points):
    """Create non-uniform τ grid concentrated around recombination.

    The visibility function g(τ) peaks sharply around τ_* with width ~30 Mpc.
    A uniform grid wastes resolution on late times where the source is smooth.
    We use a piecewise grid: sparse before and after recombination, dense around it.

    Args:
        tau_min: earliest conformal time
        tau_max: latest conformal time (~ conformal age)
        tau_star: recombination conformal time (from thermodynamics)
        n_points: total number of grid points (static for JIT)

    Returns:
        Non-uniform τ grid, shape (n_points,)
    """
    # Allocate points: 10% early, 60% recombination, 30% late
    n_early = n_points // 10
    n_recomb = 6 * n_points // 10
    n_late = n_points - n_early - n_recomb

    # Recombination region: τ_* ± 200 Mpc (covers ~7σ of visibility peak)
    tau_recomb_start = jnp.maximum(tau_star - 200.0, tau_min * 1.01)
    tau_recomb_end = jnp.minimum(tau_star + 300.0, tau_max * 0.99)

    grid_early = jnp.linspace(tau_min, tau_recomb_start, n_early + 1)[:-1]
    grid_recomb = jnp.linspace(tau_recomb_start, tau_recomb_end, n_recomb)
    grid_late = jnp.linspace(tau_recomb_end, tau_max, n_late + 1)[1:]

    return jnp.concatenate([grid_early, grid_recomb, grid_late])


def _mpk_tau_n_points(prec: PrecisionParams) -> int:
    """Return the compact save grid size for the dedicated matter-power path."""
    return max(64, prec.pt_tau_n_points // 2)


def _k_grid(prec: PrecisionParams) -> Float[Array, "Nk"]:
    """Generate the k-grid for perturbation integration.

    "log": log-uniform (historical default, bit-identical). "chebyshev":
    Chebyshev-Lobatto nodes in log10(k) -- same count and endpoints,
    spectral placement so downstream barycentric source interpolation
    converges spectrally (issue #31). Every consumer treats the result
    as an opaque ascending array, so the knob is safe by construction.
    """
    n_k = int(math.log10(prec.pt_k_max_cl / prec.pt_k_min) * prec.pt_k_per_decade)
    if prec.pt_k_grid_type == "chebyshev":
        from clax.interpolation import chebyshev_lobatto_nodes
        log_nodes = chebyshev_lobatto_nodes(
            math.log10(prec.pt_k_min), math.log10(prec.pt_k_max_cl), n_k)
        return jnp.asarray(10.0 ** log_nodes)
    return jnp.logspace(math.log10(prec.pt_k_min),
                        math.log10(prec.pt_k_max_cl), n_k)


def _perturbation_solve_setup(params, prec, bg, th, *, n_tau_override=None, tau_max_factor=0.999):
    """Shared setup for the full-source and mPk perturbation solve paths.

    Computes the index layout, ncdm quadrature, k-grid, tau-grid, tau_ini,
    and ncdm fluid approximation parameters that are common to both paths.

    Args:
        params: cosmological parameters
        prec: precision parameters
        bg: background result
        th: thermodynamics result
        n_tau_override: if given, override the save-grid size (used by mpk)
        tau_max_factor: multiplicative safety margin on ``bg.conformal_age``
            for the integration upper limit. Default 0.999 was a defensive
            choice for the source-function/C_l path. The matter-power paths
            (single-k ``compute_pk`` and table ``compute_pk_table``) override
            this to 1.0 because the ~14 Mpc gap missed by 0.999 contributes
            ~0.33% to ``P(k)`` via linear growth.

    Returns:
        Tuple of (idx, n_eq, k_grid, tau_grid, tau_ini, n_tau,
                  ncdmfa_mode_code, ncdmfa_trigger, args_ncdm,
                  l_max_g, l_max_pol, l_max_ur, l_max_ncdm)
    """
    l_max_g = prec.pt_l_max_g
    l_max_pol = prec.pt_l_max_pol_g
    l_max_ur = prec.pt_l_max_ur

    n_q_ncdm = prec.ncdm_q_size if params.N_ncdm > 0 else 0
    l_max_ncdm = prec.pt_l_max_ncdm
    include_ncdm_fluid = prec.ncdm_fluid_approximation.lower() != "none"

    idx = _build_indices(
        l_max_g,
        l_max_pol,
        l_max_ur,
        n_q_ncdm,
        l_max_ncdm,
        include_polarization=True,
        include_ncdm_fluid=include_ncdm_fluid,
    )
    n_eq = idx["n_eq"]
    ncdmfa_mode_code = _ncdm_fluid_mode_code(prec.ncdm_fluid_approximation)
    ncdmfa_trigger = prec.ncdm_fluid_trigger_tau_over_tau_k

    if n_q_ncdm > 0:
        q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm = _ncdm_quadrature(params, prec)
    else:
        q_ncdm = jnp.zeros(1)
        w_ncdm = jnp.zeros(1)
        M_ncdm = 0.0
        dlnf0_ncdm = jnp.zeros(1)
    args_ncdm = (q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm)

    k_grid = _k_grid(prec)

    # kτ_ini = 0.01 at k_max → IC truncation error O((kτ)²) < 0.01%
    tau_ini = 0.01 / prec.pt_k_max_cl

    n_tau = n_tau_override if n_tau_override is not None else prec.pt_tau_n_points
    tau_min = jnp.maximum(bg.tau_table[0] * 1.1, tau_ini * 1.01)
    tau_max = bg.conformal_age * tau_max_factor
    tau_star = th.tau_star
    tau_grid = _make_tau_grid(tau_min, tau_max, tau_star, n_tau)

    return (idx, n_eq, k_grid, tau_grid, tau_ini, n_tau, tau_max,
            ncdmfa_mode_code, ncdmfa_trigger, args_ncdm,
            l_max_g, l_max_pol, l_max_ur, l_max_ncdm)


def _pt_output_memory_cap_bytes() -> int:
    """Return the backend-specific cap for saved perturbation outputs."""
    platform = jax.devices()[0].platform
    if platform == "gpu":
        return 6 * 1024**3
    return 512 * 1024**2


def _pt_auto_batch_mode_cap(*, platform: str, solve_kind: str) -> int:
    """Return a backend-specific upper bound for auto-batched ``k`` solves.

    The saved-state memory estimate is necessary but not sufficient for good
    performance. On CPU, very large vmaps over stiff perturbation solves often
    pay more in compile/runtime overhead than they recover in vectorization.
    On GPU, the reduced-output ``mPk`` path benefits from larger batches than
    the full source-function path.
    """
    if platform == "gpu":
        return 256 if solve_kind == "mpk" else 128
    return 8 if solve_kind == "mpk" else 4


def _pt_saved_output_count(*, solve_kind: str) -> int:
    """Return the number of saved arrays materialized per ``(k, tau)`` sample."""
    if solve_kind == "mpk":
        return 2  # delta_m + delta_cb
    if solve_kind == "full":
        return 14  # 13 source arrays + delta_cb (see _extract_sources)
    raise ValueError(f"Unknown perturbation solve kind: {solve_kind}")


def _pt_checkpoint_store_bytes_per_mode(prec: PrecisionParams, *, n_eq: int) -> int:
    """Bytes per ``k``-mode of the reverse pass's per-step checkpoint store.

    The perturbation solves ask ``RecursiveCheckpointAdjoint`` for
    ``ode_max_steps`` checkpoints (see ``clax.ode._get_adjoint``), so the backward
    pass holds one loop state per step of the budget, for every mode of the batch,
    whether or not the steps are taken.  A state is the ``n_eq`` solution values,
    the ``n_eq`` cached right-hand side of the Rosenbrock solver and a few scalars;
    ``3 n_eq + 32`` doubles is a bound measured against fit_cl (100 modes, 106
    variables, a budget of 8192: 2.0 GiB on a V100, job 38691; this estimate gives
    2.1 GiB).  The direct adjoint has its own O(max_steps) residual store, which
    this function does not describe.
    """
    if prec.ode_adjoint != "recursive_checkpoint":
        return 0
    return prec.ode_max_steps * (3 * n_eq + 32) * 8


def _resolve_pt_k_batch_size(
    prec: PrecisionParams,
    *,
    n_k: int,
    n_tau: int,
    n_outputs: int,
    solve_kind: str,
    n_eq: int | None = None,
) -> int:
    """Resolve the effective ``k`` batch size for perturbation solves.

    Semantics:
    - ``pt_k_chunk_size > 0``: exact chunk size
    - ``pt_k_chunk_size == 0``: auto-batched mode using saved-output estimates
      plus, when ``n_eq`` is given, the reverse pass's per-step checkpoint store
      (``_pt_checkpoint_store_bytes_per_mode``)
    - ``pt_k_chunk_size < 0``: explicit full-``vmap`` mode
    """
    chunk_size = prec.pt_k_chunk_size
    if chunk_size < 0:
        return n_k
    if chunk_size > 0:
        return min(chunk_size, n_k)

    platform = jax.devices()[0].platform
    bytes_per_mode = max(1, n_tau * n_outputs * 8)
    if n_eq is not None:
        bytes_per_mode += _pt_checkpoint_store_bytes_per_mode(prec, n_eq=n_eq)
    auto_batch = _pt_output_memory_cap_bytes() // bytes_per_mode
    auto_batch = min(auto_batch, _pt_auto_batch_mode_cap(platform=platform, solve_kind=solve_kind))
    return max(1, min(n_k, auto_batch))


def _solve_k_modes_batched(solve_single_k, k_grid, batch_size: int):
    """Evaluate one-mode solvers over ``k`` with bounded peak memory."""
    n_k = len(k_grid)
    if batch_size >= n_k:
        return jax.vmap(solve_single_k)(k_grid)
    if batch_size == 1:
        return jax.lax.map(solve_single_k, k_grid)

    n_full = n_k // batch_size
    n_tail = n_k % batch_size

    def solve_chunk(k_chunk):
        return jax.vmap(solve_single_k)(k_chunk)

    if n_full > 0:
        k_chunks = k_grid[: n_full * batch_size].reshape(n_full, batch_size)
        head_results = jax.lax.map(solve_chunk, k_chunks)
        head_results = jax.tree_util.tree_map(
            lambda x: x.reshape((n_full * batch_size,) + x.shape[2:]),
            head_results,
        )
    else:
        head_results = None

    if n_tail == 0:
        return head_results

    tail_results = jax.vmap(solve_single_k)(k_grid[n_full * batch_size :])
    if head_results is None:
        return tail_results
    return jax.tree_util.tree_map(
        lambda head, tail: jnp.concatenate([head, tail], axis=0),
        head_results,
        tail_results,
    )


# ---------------------------------------------------------------------------
# Shared latent-correctness guard for all compute_pk* entry points
# ---------------------------------------------------------------------------

def _raise_if_diverged(x, label):
    """AD-safe/jit-safe divergence guard shared by every ``delta_m`` output.

    A diverged perturbation solve (e.g. the TCA-transition instability at
    ``k/kappa_dot ~ 0.01``, matter-radiation equality) can be silently
    reported as "success" by the filtered-norm step-size controller while
    returning an astronomically large, but still finite, ``delta_m``
    (observed: P(k) ~ 1e98). ``eqx.error_if`` is AD-safe (jvp/grad pass
    through unaffected) and jit-safe (compiles to a runtime check rather than
    a trace-time branch), so it converts that silent garbage into a loud
    error instead of masking it with ``stop_gradient`` or a fudge factor.
    Threshold 1e20 is far above any physically healthy delta_m (O(1e1) at
    k=0.05, z=0).

    ``x`` may be any shape (scalar for the single-k path, 2D ``(n_k, n_tau)``
    for the batched table paths) — the predicate is reduced with ``jnp.any``
    so a single bad entry anywhere in the array raises.

    ``x`` may also be a pytree of arrays, e.g. the ``(delta_m, delta_cb)``
    pair of the matter-power solve: every leaf is tested and one bad entry in
    any leaf raises. For a single array this is the same predicate as before,
    so the single-array call sites are unchanged.

    Used at all 3 divergence-guard call sites (single-k
    ``_matter_delta_m_single_k_impl``, batched ``_solve_mpk_batched_rosenbrock``,
    and the table-assembly ``_perturbations_solve_mpk_impl``) so that deleting
    or bypassing any one of them is a one-line diff to spot in review, and so
    that ``tests/test_divergence_guard.py`` can exercise the real guard
    instead of a re-implemented mirror of its predicate.
    """
    bad = jnp.zeros((), dtype=bool)
    for leaf in jax.tree_util.tree_leaves(x):
        bad = bad | jnp.any(~jnp.isfinite(leaf) | (jnp.abs(leaf) > 1e20))
    return eqx.error_if(
        x,
        bad,
        f"{label}: perturbation solve diverged for at least one entry "
        "(|delta_m|>1e20 or non-finite) — likely a TCA-transition "
        "instability; see project memory.",
    )


def _raise_if_tau_outside_grid(tau_z, tau_grid, label):
    """AD-safe/jit-safe guard for a tau(z) lookup on a perturbation result.

    ``perturbations_solve`` (the C_l solve) integrates only to
    ``0.999 * bg.conformal_age``, while ``clax.interpolation.CubicSpline``
    clamps out-of-range evaluations. A z~0 lookup on that result therefore
    used to return delta from z~0.003 silently: -0.33% in P(k) at z=0
    (smsharma/clax#42; the same 14-Mpc effect commit 18fd88d fixed for the
    matter-power paths in May 2026). This raises instead.

    Tolerance 1e-8 relative: the truncation gap is 1e-3 relative and node
    round-off ~1e-15, so it can neither miss the gap nor fire on a
    tau0-complete result. ``tau_z`` may be a scalar or a vector (vmapped
    z-grids); the predicate is reduced with ``jnp.any``. Mirrors
    ``_raise_if_diverged``: returns ``tau_z`` unchanged; jvp/grad pass
    through.
    """
    lo = tau_grid[0] * (1.0 - 1e-8)
    hi = tau_grid[-1] * (1.0 + 1e-8)
    return eqx.error_if(
        tau_z,
        jnp.any((tau_z < lo) | (tau_z > hi)),
        f"{label}: tau(z) lies outside the perturbation tau_grid, so the lookup "
        "would silently clamp -- perturbations_solve stops at 0.999*tau0 "
        "(~14 Mpc before today). For P(k) or EPT near z=0 use "
        "perturbations_solve_mpk.",
    )


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def perturbations_solve(
    params: CosmoParams,
    prec: PrecisionParams,
    bg: BackgroundResult,
    th: ThermoResult,
    *,
    pt_pid_pcoeff: float = 0.25,
    pt_pid_icoeff: float = 0.80,
    pt_pid_dcoeff: float = 0.0,
    pt_pid_factormax: float = 20.0,
    pt_pid_factormin: float = 0.3,
) -> PerturbationResult:
    """Public scalar perturbation solve wrapper with configurable PID gains.

    The filtered norm variable set and k-dependent weights are fixed internal
    controller policy following the DISCO-EB strategy. Source outputs are saved
    directly during the Diffrax solve, and ``pt_k_chunk_size`` follows the
    memory-managed semantics ``>0`` exact chunk, ``0`` auto-batched, ``<0``
    explicit full-``vmap``.
    """
    pid_config = _resolve_scalar_pid_config(
        pt_pid_pcoeff=pt_pid_pcoeff,
        pt_pid_icoeff=pt_pid_icoeff,
        pt_pid_dcoeff=pt_pid_dcoeff,
        pt_pid_factormax=pt_pid_factormax,
        pt_pid_factormin=pt_pid_factormin,
    )
    return _perturbations_solve_impl(params, prec, bg, th, pid_config)


@functools.partial(jax.jit, static_argnums=(1, 4))
def _perturbations_solve_impl(
    params: CosmoParams,
    prec: PrecisionParams,
    bg: BackgroundResult,
    th: ThermoResult,
    pid_config: PerturbationPIDControllerConfig,
) -> PerturbationResult:
    """Solve the Einstein-Boltzmann system for all k-modes.

    Returns:
        PerturbationResult with source function tables
    """
    (idx, n_eq, k_grid, tau_grid, tau_ini, n_tau, tau_max,
     ncdmfa_mode_code, ncdmfa_trigger, args_ncdm,
     l_max_g, l_max_pol, l_max_ur, l_max_ncdm) = _perturbation_solve_setup(
        params, prec, bg, th)
    q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm = args_ncdm
    n_k = len(k_grid)

    def solve_single_k(k):
        """Solve for a single k-mode."""
        y0 = _adiabatic_ic(k, jnp.array(tau_ini), bg, params, idx, n_eq,
                           args_ncdm=args_ncdm)
        ode_args = (k, bg, th, params, idx, l_max_g, l_max_pol, l_max_ur,
                    ncdmfa_mode_code, ncdmfa_trigger,
                    q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm,
                    prec.pt_rsa_trigger_tau_over_tau_k)

        def save_sources(tau_i, y_i, args_unused):
            return _extract_sources(
                y_i, k, tau_i, bg, th, idx, params,
                q_ncdm=q_ncdm, w_ncdm=w_ncdm, M_ncdm=M_ncdm,
                ncdmfa_mode_code=ncdmfa_mode_code,
                ncdmfa_trigger=ncdmfa_trigger,
                rsa_trigger_tau_over_tau_k=prec.pt_rsa_trigger_tau_over_tau_k,
            )

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(_perturbation_rhs),
            solver=_get_stiff_solver(prec.pt_ode_solver),
            t0=tau_ini,
            t1=tau_max,
            dt0=tau_ini * 0.1,
            y0=y0,
            saveat=diffrax.SaveAt(ts=tau_grid),
            stepsize_controller=_make_scalar_pid_controller(
                prec=prec, k=k, idx=idx, config=pid_config,
            ),
            adjoint=_get_adjoint(prec.ode_adjoint, checkpoints=prec.ode_max_steps),
            max_steps=prec.ode_max_steps,
            args=ode_args,
        )

        def extract_at_tau(i):
            return save_sources(tau_grid[i], sol.ys[i], None)

        return jax.vmap(extract_at_tau)(jnp.arange(n_tau))

    batch_size = _resolve_pt_k_batch_size(
        prec, n_k=n_k, n_tau=n_tau,
        n_outputs=_pt_saved_output_count(solve_kind="full"),
        solve_kind="full", n_eq=n_eq,
    )
    all_sources = _solve_k_modes_batched(solve_single_k, k_grid, batch_size)

    return PerturbationResult(
        k_grid=k_grid,
        tau_grid=tau_grid,
        source_T0=all_sources[0],
        source_T1=all_sources[1],
        source_T2=all_sources[2],
        source_E=all_sources[3],
        source_lens=all_sources[4],
        delta_m=all_sources[5],
        source_SW=all_sources[6],
        source_ISW_vis=all_sources[7],
        source_ISW_fs=all_sources[8],
        source_Doppler=all_sources[9],
        source_Doppler_nonIBP=all_sources[10],
        source_T0_noDopp=all_sources[11],
        source_phi_plus_psi=all_sources[12],
        delta_cb=all_sources[13],
    )


def perturbations_solve_mpk(
    params: CosmoParams,
    prec: PrecisionParams,
    bg: BackgroundResult,
    th: ThermoResult,
    *,
    pt_pid_pcoeff: float = 0.25,
    pt_pid_icoeff: float = 0.80,
    pt_pid_dcoeff: float = 0.0,
    pt_pid_factormax: float = 20.0,
    pt_pid_factormin: float = 0.3,
) -> MatterPerturbationResult:
    """Solve the reduced fixed-shape scalar perturbation system for ``mPk``.

    This path stores only ``delta_m(k, tau)`` on a compact ``tau`` grid rather
    than the full perturbation state history.
    """
    pid_config = _resolve_scalar_pid_config(
        pt_pid_pcoeff=pt_pid_pcoeff,
        pt_pid_icoeff=pt_pid_icoeff,
        pt_pid_dcoeff=pt_pid_dcoeff,
        pt_pid_factormax=pt_pid_factormax,
        pt_pid_factormin=pt_pid_factormin,
    )
    return _perturbations_solve_mpk_impl(params, prec, bg, th, pid_config)


def _solve_mpk_batched_rosenbrock(
    k_grid, batch_size, tau_ini, tau_max, tau_grid, n_tau, n_eq,
    bg, th, params, prec, idx, pid_config, args_ncdm,
    l_max_g, l_max_pol, l_max_ur,
    ncdmfa_mode_code, ncdmfa_trigger,
):
    """Solve the mPk perturbation system using ``Rodas5Batched``.

    Each chunk of ``batch_size`` k-modes is solved in a single
    ``diffeqsolve`` call with shared time-stepping.
    """
    from clax.rosenbrock import Rodas5Batched

    q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm = args_ncdm
    n_k = len(k_grid)

    # Shared args captured in closure — only k varies per mode.
    shared_args = (bg, th, params, idx, l_max_g, l_max_pol, l_max_ur,
                   ncdmfa_mode_code, ncdmfa_trigger,
                   q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm,
                   prec.pt_rsa_trigger_tau_over_tau_k)

    def f_single(t, y, k_scalar):
        """Single-mode RHS for Jacobian computation by Rodas5Batched."""
        return _perturbation_rhs(t, y, (k_scalar,) + shared_args)

    def vf_batched(t, y_batch, args):
        """Batched vector field: vmaps f_single over the batch dimension.

        During diffrax's compatibility check ``args = (f, k_batch)``; during
        actual solve ``args = k_batch`` (just the per-mode data).
        cf. DISCO-EB perturbations.py:842-863
        """
        if isinstance(args, tuple) and len(args) == 2:
            return jax.tree_util.tree_map(jnp.zeros_like, y_batch)
        return jax.vmap(f_single, in_axes=(None, 0, 0))(t, y_batch, args)

    def solve_batch(k_batch):
        """Solve one batch of k-modes with shared stepping."""
        y0_batch = jax.vmap(
            lambda ki: _adiabatic_ic(ki, jnp.array(tau_ini), bg, params, idx, n_eq,
                                     args_ncdm=args_ncdm)
        )(k_batch)

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(vf_batched),
            solver=Rodas5Batched(),
            t0=tau_ini,
            t1=tau_max,
            dt0=tau_ini * 0.1,
            y0=y0_batch,
            saveat=diffrax.SaveAt(ts=tau_grid),
            stepsize_controller=_make_scalar_pid_controller_batched(
                prec=prec, k_batch=k_batch, idx=idx, config=pid_config,
            ),
            adjoint=diffrax.DirectAdjoint(),
            max_steps=prec.ode_max_steps,
            args=(f_single, k_batch),
        )
        # sol.ys: (n_tau, batch_size, n_eq)
        # Extract (delta_m, delta_cb) for each (tau, k) pair.
        def extract_at_tau(i):
            def both(y_single, ki):
                dm = _extract_delta_m(
                    y_single, ki, tau_grid[i], bg, idx,
                    q_ncdm=q_ncdm, w_ncdm=w_ncdm, M_ncdm=M_ncdm,
                    ncdmfa_mode_code=ncdmfa_mode_code,
                    ncdmfa_trigger=ncdmfa_trigger,
                )
                return dm, _extract_delta_cb(y_single, tau_grid[i], bg, idx)
            return jax.vmap(both, in_axes=(0, 0))(sol.ys[i], k_batch)

        return jax.vmap(extract_at_tau)(jnp.arange(n_tau))  # pair, each (n_tau, batch_size)

    # Pad to full chunks to avoid recompilation for the tail.
    n_tail = n_k % batch_size
    pad_size = (batch_size - n_tail) if n_tail > 0 else 0
    k_padded = jnp.concatenate([k_grid, jnp.full(pad_size, k_grid[-1])])
    k_chunks = k_padded.reshape(-1, batch_size)  # (n_chunks, batch_size)

    def _to_k_tau(a):
        # lax.map stacks to (n_chunks, n_tau, batch_size) -> (n_k, n_tau)
        a = jnp.transpose(a, (0, 2, 1))
        return a.reshape(-1, n_tau)[:n_k]

    all_delta_m, all_delta_cb = jax.lax.map(solve_batch, k_chunks)
    all_delta_m, all_delta_cb = _to_k_tau(all_delta_m), _to_k_tau(all_delta_cb)

    # Latent-correctness guard (see _raise_if_diverged for the full
    # rationale): the batched Rosenbrock path feeds compute_pk_table /
    # compute_pk_interpolator via the *filtered*-norm step-size controller,
    # which is exactly the controller observed to report a diverged solve
    # (P(k) ~ 1e98 from the TCA-transition instability) as "success". Both
    # arrays go through ONE call (tests/test_divergence_guard.py pins the
    # module's call count).
    all_delta_m, all_delta_cb = _raise_if_diverged(
        (all_delta_m, all_delta_cb), "_solve_mpk_batched_rosenbrock")
    return all_delta_m, all_delta_cb


def _perturbations_solve_mpk_impl(
    params: CosmoParams,
    prec: PrecisionParams,
    bg: BackgroundResult,
    th: ThermoResult,
    pid_config: PerturbationPIDControllerConfig,
) -> MatterPerturbationResult:
    """Solve the reduced scalar system used by the public matter-power APIs."""
    (idx, n_eq, k_grid, tau_grid, tau_ini, n_tau, tau_max,
     ncdmfa_mode_code, ncdmfa_trigger, args_ncdm,
     l_max_g, l_max_pol, l_max_ur, l_max_ncdm) = _perturbation_solve_setup(
        params, prec, bg, th,
        n_tau_override=_mpk_tau_n_points(prec),
        tau_max_factor=1.0,
    )
    q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm = args_ncdm
    n_k = len(k_grid)

    def solve_single_k(k):
        y0 = _adiabatic_ic(k, jnp.array(tau_ini), bg, params, idx, n_eq,
                           args_ncdm=args_ncdm)
        ode_args = (k, bg, th, params, idx, l_max_g, l_max_pol, l_max_ur,
                    ncdmfa_mode_code, ncdmfa_trigger,
                    q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm,
                    prec.pt_rsa_trigger_tau_over_tau_k)

        def save_delta_m(tau_i, y_i, args_unused):
            dm = _extract_delta_m(
                y_i, k, tau_i, bg, idx,
                q_ncdm=q_ncdm, w_ncdm=w_ncdm, M_ncdm=M_ncdm,
                ncdmfa_mode_code=ncdmfa_mode_code,
                ncdmfa_trigger=ncdmfa_trigger,
            )
            return dm, _extract_delta_cb(y_i, tau_i, bg, idx)

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(_perturbation_rhs),
            solver=_get_stiff_solver(prec.pt_ode_solver),
            t0=tau_ini,
            t1=tau_max,
            dt0=tau_ini * 0.1,
            y0=y0,
            saveat=diffrax.SaveAt(ts=tau_grid),
            stepsize_controller=_make_scalar_pid_controller_unfiltered(
                prec=prec, config=pid_config,
            ),
            adjoint=_get_adjoint(prec.ode_adjoint, checkpoints=prec.ode_max_steps),
            max_steps=prec.ode_max_steps,
            args=ode_args,
        )

        def extract_at_tau(i):
            return save_delta_m(tau_grid[i], sol.ys[i], None)

        return jax.vmap(extract_at_tau)(jnp.arange(n_tau))

    batch_size = _resolve_pt_k_batch_size(
        prec, n_k=n_k, n_tau=n_tau,
        n_outputs=_pt_saved_output_count(solve_kind="mpk"),
        solve_kind="mpk", n_eq=n_eq,
    )

    if prec.pt_ode_solver in ("rodas5", "rosenbrock", "rosenbrock_batched"):
        all_delta_m, all_delta_cb = _solve_mpk_batched_rosenbrock(
            k_grid, batch_size, tau_ini, tau_max, tau_grid, n_tau, n_eq,
            bg, th, params, prec, idx, pid_config, args_ncdm,
            l_max_g, l_max_pol, l_max_ur,
            ncdmfa_mode_code, ncdmfa_trigger,
        )
    else:
        all_delta_m, all_delta_cb = _solve_k_modes_batched(solve_single_k, k_grid, batch_size)

    # Latent-correctness guard (see _raise_if_diverged for the full
    # rationale). This is the production entry point behind compute_pk_table
    # and compute_pk_interpolator: both the batched-Rosenbrock and the
    # per-k-chunk unbatched path above use the filtered-norm step-size
    # controller, which can report a diverged solve (P(k) ~ 1e98) as
    # "success", so guard the assembled table once here regardless of which
    # solver path produced it. (Redundant with the guard already inside
    # _solve_mpk_batched_rosenbrock when that path is taken — kept so each
    # function is independently unit-testable and a guard removed from one
    # site does not silently lose all coverage.)
    # Both arrays in ONE call: tests/test_divergence_guard.py pins the count.
    all_delta_m, all_delta_cb = _raise_if_diverged(
        (all_delta_m, all_delta_cb), "_perturbations_solve_mpk_impl")

    return MatterPerturbationResult(k_grid=k_grid, tau_grid=tau_grid,
                                    delta_m=all_delta_m, delta_cb=all_delta_cb)


_perturbations_solve_mpk_impl = functools.partial(jax.jit, static_argnums=(1, 4))(
    _perturbations_solve_mpk_impl
)


def _matter_delta_m_single_k_impl(
    params: CosmoParams,
    prec: PrecisionParams,
    bg: BackgroundResult,
    th: ThermoResult,
    pid_config: PerturbationPIDControllerConfig,
    k: float,
):
    """Return final-time ``delta_m(k)`` from the reduced ``mPk`` perturbation system."""
    (idx, n_eq, _k_grid_unused, _tau_grid_unused, _tau_ini_batch, _n_tau, _tau_max,
     ncdmfa_mode_code, ncdmfa_trigger, args_ncdm,
     l_max_g, l_max_pol, l_max_ur, l_max_ncdm) = _perturbation_solve_setup(
        params, prec, bg, th, tau_max_factor=1.0)
    q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm = args_ncdm

    tau_ini = jnp.minimum(jnp.array(0.5), 0.01 / k)
    # ``compute_pk()`` is a fixed-redshift observable evaluated at ``z=0``,
    # so we integrate to the full ``bg.conformal_age``. The 0.999 safety
    # margin used elsewhere costs ~0.33% in ``P(k)`` via linear growth over
    # the missed ~14 Mpc; it is unnecessary for matter power and removed.
    #
    # Why ``stop_gradient`` on the integration boundary, and the Taylor
    # correction below: ``RecursiveCheckpointAdjoint`` + diffrax's
    # ``PIDController`` cannot reverse-mode AD through a traced ``t1`` —
    # the controller marks its accepted-step factor as ``nondifferentiable``
    # and JAX raises ``RuntimeError: Unexpected tangent`` if anything in the
    # adjoint solve depends on ``t1``. We therefore freeze ``t1`` for the
    # solve, then reintroduce the
    #     dδ_m/dτ_end · dτ_end/dparams
    # contribution analytically via a first-order Taylor expansion around the
    # frozen endpoint. The expansion is exact at fiducial params (where
    # ``tau_traced − tau_frozen`` is identically zero), so ``jax.grad`` /
    # ``jax.jvp`` evaluated at fiducial pick up the correct linear coefficient.
    tau_traced = bg.conformal_age
    tau_end = jax.lax.stop_gradient(tau_traced)
    y0 = _adiabatic_ic(k, tau_ini, bg, params, idx, n_eq, args_ncdm=args_ncdm)
    ode_args = (k, bg, th, params, idx, l_max_g, l_max_pol, l_max_ur,
                ncdmfa_mode_code, ncdmfa_trigger,
                q_ncdm, w_ncdm, M_ncdm, dlnf0_ncdm,
                prec.pt_rsa_trigger_tau_over_tau_k)
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(_perturbation_rhs),
        solver=_get_stiff_solver(prec.pt_ode_solver),
        t0=tau_ini,
        t1=tau_end,
        dt0=tau_ini * 0.1,
        y0=y0,
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=_make_scalar_pid_controller_unfiltered(
            prec=prec, config=pid_config,
        ),
        adjoint=_get_adjoint(prec.ode_adjoint, checkpoints=prec.ode_max_steps),
        max_steps=prec.ode_max_steps,
        args=ode_args,
    )
    y_final = sol.ys[-1]

    # Recover the dτ_end gradient sacrificed by ``stop_gradient`` above.
    # δ_m(τ_traced) ≈ δ_m(τ_end) + (dδ_m/dτ)|_{τ_end} · (τ_traced − τ_end)
    # where dy/dτ at the endpoint is the ODE RHS (carries full param-tracing
    # via ode_args), and dδ_m/dτ also includes the explicit τ-dependence in
    # ρ_b(τ), ρ_cdm(τ), ρ_ncdm(τ) inside ``_extract_delta_m``.
    dy_dtau = _perturbation_rhs(tau_end, y_final, ode_args)

    def _extract(y, tau):
        return _extract_delta_m(
            y, k, tau, bg, idx,
            q_ncdm=q_ncdm, w_ncdm=w_ncdm, M_ncdm=M_ncdm,
            ncdmfa_mode_code=ncdmfa_mode_code,
            ncdmfa_trigger=ncdmfa_trigger,
        )

    delta_m_frozen, ddelta_m_dtau = jax.jvp(
        _extract,
        (y_final, tau_end),
        (dy_dtau, jnp.ones_like(tau_end)),
    )
    delta_m = delta_m_frozen + ddelta_m_dtau * (tau_traced - tau_end)

    # Latent-correctness guard: see _raise_if_diverged for the full
    # rationale (a diverged solve can be silently reported as "success" by
    # the filtered-norm step-size controller while returning an
    # astronomically large, but still finite, delta_m — observed:
    # P(k) ~ 1e98).
    delta_m = _raise_if_diverged(delta_m, "_matter_delta_m_single_k_impl")
    return delta_m


_matter_delta_m_single_k_impl = functools.partial(jax.jit, static_argnums=(1, 4))(
    _matter_delta_m_single_k_impl
)


# ===========================================================================
# TENSOR PERTURBATIONS (gravitational waves → B-mode polarization)
# ===========================================================================

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TensorPerturbationResult:
    """Output of the tensor perturbation module.

    Contains tensor source function tables on a (k, tau) grid for
    computing C_l^BB (and tensor contributions to TT, EE).
    """
    k_grid: Float[Array, "Nk"]
    tau_grid: Float[Array, "Ntau"]

    # Tensor source functions: shape (Nk, Ntau)
    source_t: Float[Array, "Nk Ntau"]   # Tensor temperature source
    source_p: Float[Array, "Nk Ntau"]   # Tensor polarization source (for BB)

    def tree_flatten(self):
        return [self.k_grid, self.tau_grid, self.source_t, self.source_p], None

    @classmethod
    def tree_unflatten(cls, aux, fields):
        return cls(*fields)


def _build_tensor_indices(l_max_g: int, l_max_pol: int, l_max_ur: int):
    """Build index mapping for the tensor perturbation state vector.

    The tensor state vector contains:
        - GW metric perturbation: h, h'
        - Tensor photon hierarchy: F_g,0 through F_g,l_max (intensity)
        - Tensor photon polarization: G_g,0 through G_g,l_max
        - Tensor massless neutrino hierarchy: F_ur,0 through F_ur,l_max

    cf. CLASS perturbations.c: index_pt_gw, index_pt_gwdot, etc.
    """
    idx = {}
    i = 0

    # GW metric perturbation
    idx['gw'] = i; i += 1         # h tensor
    idx['gw_dot'] = i; i += 1     # h' tensor

    # Tensor photon hierarchy (temperature/intensity)
    idx['F_g_start'] = i
    for l in range(l_max_g + 1):
        idx[f'F_g_{l}'] = i; i += 1
    idx['F_g_end'] = i

    # Tensor photon polarization hierarchy
    idx['G_g_start'] = i
    for l in range(l_max_pol + 1):
        idx[f'G_g_{l}'] = i; i += 1
    idx['G_g_end'] = i

    # Tensor massless neutrino hierarchy
    idx['F_ur_start'] = i
    for l in range(l_max_ur + 1):
        idx[f'F_ur_{l}'] = i; i += 1
    idx['F_ur_end'] = i

    idx['n_eq'] = i
    return idx


_SQRT6 = math.sqrt(6.0)
_SQRT2 = math.sqrt(2.0)


def _tensor_ic(k, tau_ini, bg, idx, n_eq):
    """Tensor initial conditions.

    cf. CLASS perturbations.c:5957:
        y[index_pt_gw] = gw_ini / sqrt(6)
    where gw_ini = 1 (default).

    For flat space (K=0), the GW initial condition is h = 1/sqrt(6),
    and the correction at order tau^2 gives:
        h_corr = -h * k^2 / (6 + 8/5 * rho_fs/rho_r) * tau^2
    where rho_fs = rho_ur (free-streaming radiation).

    cf. CLASS perturbations.c:6009-6014
    """
    y0 = jnp.zeros(n_eq)

    loga_ini = bg.loga_of_tau.evaluate(tau_ini)
    a_ini = jnp.exp(loga_ini)

    rho_g = bg.rho_g_of_loga.evaluate(loga_ini)
    rho_ur = bg.rho_ur_of_loga.evaluate(loga_ini)
    rho_ncdm = bg.rho_ncdm_of_loga.evaluate(loga_ini)
    rho_r = rho_g + rho_ur + rho_ncdm
    rho_fs = rho_ur + rho_ncdm  # free-streaming species

    k2 = k * k

    # Leading order: h = 1/sqrt(6) (normalized to unit primordial tensor)
    h0 = 1.0 / _SQRT6

    # Second-order correction (CLASS perturbations.c:6012-6014)
    h_corr = -h0 * k2 / (6.0 + 8.0 / 5.0 * rho_fs / rho_r) * tau_ini**2
    h_val = h0 + h_corr
    hdot_val = 2.0 * h_corr / tau_ini

    y0 = y0.at[idx['gw']].set(h_val)
    y0 = y0.at[idx['gw_dot']].set(hdot_val)

    # Photon/neutrino quadrupoles start at order tau^2 (set by CLASS at 6016-6032)
    # F_g_0 (tensor delta_g) at leading order: proportional to h' * tau
    # For simplicity, start all hierarchy moments at zero (they build up quickly)

    return y0


def _tensor_rhs(tau, y, args):
    """Right-hand side of the tensor perturbation ODE system.

    Implements the full tensor Boltzmann hierarchy in synchronous gauge.

    The GW equation (CLASS perturbations.c:6744, flat space K=0):
        h'' + 2*aH*h' + k^2*h = gw_source

    where gw_source = tensor anisotropic stress from photons + neutrinos.

    The tensor photon Boltzmann hierarchy (CLASS perturbations.c:9815-9868):
        F'_0 = -4/3*theta_g - kappa'*(F_0 + sqrt(6)*P^(2)) + sqrt(6)*h'
        F'_1 (theta_g) = k^2*(F_0/4 - s2*sigma_g) - kappa'*theta_g
        F'_2 (sigma_g) = 4/15*s2*theta_g - 3/10*k*s3*F_3 - kappa'*sigma_g
        F'_l = k/(2l+1)*(l*s_l*F_{l-1} - (l+1)*s_{l+1}*F_{l+1}) - kappa'*F_l

    Tensor polarization hierarchy (CLASS perturbations.c:9851-9868):
        G'_0 = -k*G_1 - kappa'*(G_0 - sqrt(6)*P^(2))
        G'_l = k/(2l+1)*(l*s_l*G_{l-1} - (l+1)*s_{l+1}*G_{l+1}) - kappa'*G_l

    where P^(2) is the tensor polarization term (CLASS perturbations.c:9795-9802):
        P^(2) = -1/sqrt(6) * (1/10*F_0 + 2/7*sigma_g + 3/70*F_4
                               - 3/5*G_0 + 6/7*G_2 - 3/70*G_4)

    Tensor neutrino hierarchy (CLASS perturbations.c:9873-9893):
        F'_ur_0 = -4/3*theta_ur + sqrt(6)*h'
        F'_ur_1 = k^2*(F_ur_0/4 - s2*sigma_ur)
        F'_ur_2 = 4/15*theta_ur - 3/10*k*s3/s2*F_ur_3
        F'_ur_l = k/(2l+1)*(l*s_l*F_ur_{l-1} - (l+1)*s_{l+1}*F_ur_{l+1})

    For flat space, all s_l factors = 1.
    """
    (k, bg, th, idx, l_max_g, l_max_pol, l_max_ur) = args

    loga = bg.loga_of_tau.evaluate(tau)
    a = jnp.exp(loga)
    H = bg.H_of_loga.evaluate(loga)
    a_prime_over_a = a * H
    a2 = a * a
    k2 = k * k

    rho_g = bg.rho_g_of_loga.evaluate(loga)
    rho_ur = bg.rho_ur_of_loga.evaluate(loga)
    rho_ncdm = bg.rho_ncdm_of_loga.evaluate(loga)

    kappa_dot = th.kappa_dot_of_loga.evaluate(loga)

    # Unpack GW state
    gw = y[idx['gw']]
    gw_dot = y[idx['gw_dot']]

    # Photon tensor hierarchy
    F_g = y[idx['F_g_start']:idx['F_g_end']]
    delta_g = F_g[0]
    theta_g = F_g[1]  # NOTE: In tensor mode, theta_g = (3k/4)*F_1, but CLASS stores theta_g directly
    # Actually CLASS stores F_0, theta_g (= 3k/4 * F_1), shear_g (= F_2/2), F_3, ...
    # For simplicity, we store all F_l in our hierarchy and use them directly.
    # theta_g in CLASS = 3k/4 * F_1_ours; sigma_g in CLASS = F_2_ours / 2.

    # Polarization tensor hierarchy
    G_g = y[idx['G_g_start']:idx['G_g_end']]

    # Neutrino tensor hierarchy
    F_ur = y[idx['F_ur_start']:idx['F_ur_end']]

    # === GW ANISOTROPIC STRESS SOURCE ===
    # cf. CLASS perturbations.c:7322-7358
    # gw_source from photons: -sqrt(6)*4*a^2*rho_g * (1/15*F_0 + 4/21*sigma_g + 1/35*F_4)
    # where sigma_g = F_2/2 in our convention
    F_g_4 = jnp.where(l_max_g >= 4, F_g[jnp.minimum(4, l_max_g)], 0.0)
    sigma_g = F_g[jnp.minimum(2, l_max_g)] / 2.0

    gw_source = -_SQRT6 * 4.0 * a2 * rho_g * (
        1.0/15.0 * delta_g + 4.0/21.0 * sigma_g + 1.0/35.0 * F_g_4
    )

    # Neutrino contribution
    F_ur_4 = jnp.where(l_max_ur >= 4, F_ur[jnp.minimum(4, l_max_ur)], 0.0)
    sigma_ur = F_ur[jnp.minimum(2, l_max_ur)] / 2.0

    rho_relativistic = rho_ur + rho_ncdm
    gw_source += -_SQRT6 * 4.0 * a2 * rho_relativistic * (
        1.0/15.0 * F_ur[0] + 4.0/21.0 * sigma_ur + 1.0/35.0 * F_ur_4
    )

    # === GW EQUATION ===
    # h'' = -2*aH*h' - k^2*h + gw_source
    gw_prime_prime = -2.0 * a_prime_over_a * gw_dot - k2 * gw + gw_source

    dy = jnp.zeros_like(y)
    dy = dy.at[idx['gw']].set(gw_dot)
    dy = dy.at[idx['gw_dot']].set(gw_prime_prime)

    # === P^(2) TENSOR POLARIZATION TERM ===
    # cf. CLASS perturbations.c:9795-9802
    G_g_2 = G_g[jnp.minimum(2, l_max_pol)]
    G_g_4 = jnp.where(l_max_pol >= 4, G_g[jnp.minimum(4, l_max_pol)], 0.0)
    P2 = -1.0 / _SQRT6 * (
        1.0/10.0 * delta_g
        + 2.0/7.0 * sigma_g
        + 3.0/70.0 * F_g_4
        - 3.0/5.0 * G_g[0]
        + 6.0/7.0 * G_g_2
        - 3.0/70.0 * G_g_4
    )

    # === PHOTON TENSOR HIERARCHY ===
    # l=0: F'_0 = -4/3*theta_g - kappa'*(F_0 + sqrt(6)*P2) + sqrt(6)*h'
    # cf. CLASS perturbations.c:9816-9820 (synchronous gauge)
    dy = dy.at[idx['F_g_0']].set(
        -4.0/3.0 * theta_g - kappa_dot * (delta_g + _SQRT6 * P2) + _SQRT6 * gw_dot
    )

    # l=1: theta'_g = k^2*(F_0/4 - sigma_g) - kappa'*theta_g
    # cf. CLASS perturbations.c:9822-9825 (synchronous gauge)
    dy = dy.at[idx['F_g_1']].set(
        k2 * (delta_g / 4.0 - sigma_g) - kappa_dot * theta_g
    )

    # l=2: sigma'_g = 4/15*theta_g - 3/10*k*F_3 - kappa'*sigma_g
    # cf. CLASS perturbations.c:9827-9830
    # sigma_g = F_2/2, so F'_2 = 2*sigma'_g
    F_g_3 = F_g[jnp.minimum(3, l_max_g)]
    sigma_g_prime = 4.0/15.0 * theta_g - 3.0/10.0 * k * F_g_3 - kappa_dot * sigma_g
    dy = dy.at[idx['F_g_2']].set(2.0 * sigma_g_prime)

    # l=3: F'_3 = k/7*(6*sigma_g - 4*F_4) - kappa'*F_3
    # cf. CLASS perturbations.c:9832-9835 (with F_2 = 2*sigma_g)
    dy = dy.at[idx['F_g_3']].set(
        k/7.0 * (6.0 * sigma_g - 4.0 * F_g_4) - kappa_dot * F_g_3
    )

    # l=4 to l_max-1
    def photon_tensor_step(l, dy_acc):
        Fl_prime = k/(2.0*l+1.0) * (l*F_g[l-1] - (l+1.0)*F_g[jnp.minimum(l+1, l_max_g)]) - kappa_dot*F_g[l]
        return dy_acc.at[idx['F_g_start'] + l].set(Fl_prime)
    dy = jax.lax.fori_loop(4, l_max_g, photon_tensor_step, dy)

    # l=l_max truncation (CLASS closure: cotKgen = 1/(k*tau) for flat space)
    tau_safe_t = jnp.maximum(tau, 1.0 / jnp.maximum(k, 1e-10))
    dy = dy.at[idx['F_g_start'] + l_max_g].set(
        k * F_g[l_max_g - 1] - (l_max_g + 1.0) / tau_safe_t * F_g[l_max_g] - kappa_dot * F_g[l_max_g]
    )

    # === POLARIZATION TENSOR HIERARCHY ===
    # l=0: G'_0 = -k*G_1 - kappa'*(G_0 - sqrt(6)*P2)
    # cf. CLASS perturbations.c:9851-9854
    dy = dy.at[idx['G_g_0']].set(
        -k * G_g[jnp.minimum(1, l_max_pol)] - kappa_dot * (G_g[0] - _SQRT6 * P2)
    )

    # l >= 1 to l_max-1
    def pol_tensor_step(l, dy_acc):
        Gl_prime = k/(2.0*l+1.0) * (l*G_g[l-1] - (l+1.0)*G_g[jnp.minimum(l+1, l_max_pol)]) - kappa_dot*G_g[l]
        return dy_acc.at[idx['G_g_start'] + l].set(Gl_prime)
    dy = jax.lax.fori_loop(1, l_max_pol, pol_tensor_step, dy)

    # l=l_max truncation
    dy = dy.at[idx['G_g_start'] + l_max_pol].set(
        k * G_g[l_max_pol - 1] - (l_max_pol + 1.0) / tau_safe_t * G_g[l_max_pol] - kappa_dot * G_g[l_max_pol]
    )

    # === NEUTRINO TENSOR HIERARCHY ===
    # l=0: F'_ur_0 = -4/3*theta_ur + sqrt(6)*h'
    # cf. CLASS perturbations.c:9875
    theta_ur = F_ur[jnp.minimum(1, l_max_ur)]
    dy = dy.at[idx['F_ur_0']].set(-4.0/3.0 * theta_ur + _SQRT6 * gw_dot)

    # l=1: theta'_ur = k^2*(F_ur_0/4 - sigma_ur)
    # cf. CLASS perturbations.c:9877
    dy = dy.at[idx['F_ur_1']].set(k2 * (F_ur[0] / 4.0 - sigma_ur))

    # l=2: sigma'_ur = 4/15*theta_ur - 3/10*k*F_ur_3
    # cf. CLASS perturbations.c:9879-9880
    F_ur_3 = F_ur[jnp.minimum(3, l_max_ur)]
    sigma_ur_prime = 4.0/15.0 * theta_ur - 3.0/10.0 * k * F_ur_3
    dy = dy.at[idx['F_ur_2']].set(2.0 * sigma_ur_prime)

    # l=3
    dy = dy.at[idx['F_ur_3']].set(
        k/7.0 * (6.0 * sigma_ur - 4.0 * F_ur_4)
    )

    # l=4 to l_max-1
    def ur_tensor_step(l, dy_acc):
        Fl_prime = k/(2.0*l+1.0) * (l*F_ur[l-1] - (l+1.0)*F_ur[jnp.minimum(l+1, l_max_ur)])
        return dy_acc.at[idx['F_ur_start'] + l].set(Fl_prime)
    dy = jax.lax.fori_loop(4, l_max_ur, ur_tensor_step, dy)

    # l=l_max truncation
    dy = dy.at[idx['F_ur_start'] + l_max_ur].set(
        k * F_ur[l_max_ur - 1] - (l_max_ur + 1.0) / tau_safe_t * F_ur[l_max_ur]
    )

    return dy


def _extract_tensor_sources(y, k, tau, bg, th, idx, l_max_g, l_max_pol):
    """Extract tensor CMB source functions from the tensor perturbation state.

    Tensor temperature source (CLASS perturbations.c:8055-8056):
        S_t = -h' * e^{-kappa} + g * P

    Tensor polarization source (CLASS perturbations.c:8067):
        S_p = sqrt(6) * g * P

    where P = P^(2) is the tensor polarization term.

    cf. CLASS perturbations.c:8036-8067
    """
    loga = bg.loga_of_tau.evaluate(tau)
    exp_m_kappa = th.exp_m_kappa_of_loga.evaluate(loga)
    g = th.g_of_loga.evaluate(loga)
    kappa_dot = th.kappa_dot_of_loga.evaluate(loga)

    gw_dot = y[idx['gw_dot']]

    F_g = y[idx['F_g_start']:idx['F_g_end']]
    G_g = y[idx['G_g_start']:idx['G_g_end']]
    delta_g = F_g[0]
    sigma_g = F_g[jnp.minimum(2, l_max_g)] / 2.0

    # P^(2) (CLASS perturbations.c:8036-8042)
    F_g_4 = jnp.where(l_max_g >= 4, F_g[jnp.minimum(4, l_max_g)], 0.0)
    G_g_2 = G_g[jnp.minimum(2, l_max_pol)]
    G_g_4 = jnp.where(l_max_pol >= 4, G_g[jnp.minimum(4, l_max_pol)], 0.0)

    P = -(1.0/10.0 * delta_g
          + 2.0/7.0 * sigma_g
          + 3.0/70.0 * F_g_4
          - 3.0/5.0 * G_g[0]
          + 6.0/7.0 * G_g_2
          - 3.0/70.0 * G_g_4) / _SQRT6

    # During tight coupling, use TCA expression:
    # P_tca = -1/3 * h' / kappa'  (CLASS perturbations.c:8046-8047)
    P_tca = -1.0/3.0 * gw_dot / jnp.maximum(kappa_dot, 1e-30)
    tau_c = 1.0 / jnp.maximum(kappa_dot, 1e-30)
    # NOTE: intentionally NOT _compute_tca_criterion — this uses only the
    # tau_c*k <-> 0.01 criterion (no tau_c/tau_h check), a pre-existing
    # simplification for the tensor source; unifying it with the shared
    # scalar criterion would change the tensor is_tca formula and needs its
    # own validation, so it is left as-is (see CHANGELOG for the tracked gap).
    is_tca = jax.nn.sigmoid(-5.0 * (jnp.log(tau_c * k + 1e-30) - jnp.log(0.01)))
    # Continuous handoff (_tca_blend) rather than a hard switch: this P feeds
    # source_p -> C_l^BB, and a hard jnp.where here reproduces the same class
    # of value-discontinuity the scalar RHS switch had (see _tca_blend).
    P = _tca_blend(is_tca, P_tca, P)

    # Temperature source: -h' * e^{-kappa} + g * P
    source_t = -gw_dot * exp_m_kappa + g * P

    # Polarization source: sqrt(6) * g * P (CMBFAST/CAMB sign convention)
    # cf. CLASS perturbations.c:8067
    source_p = _SQRT6 * g * P

    return source_t, source_p


@functools.partial(jax.jit, static_argnums=(1,))
def tensor_perturbations_solve(
    params: CosmoParams,
    prec: PrecisionParams,
    bg: BackgroundResult,
    th: ThermoResult,
) -> TensorPerturbationResult:
    """Solve tensor perturbations (gravitational waves) for all k-modes.

    Integrates the tensor GW equation coupled with the tensor photon
    and neutrino Boltzmann hierarchies for each k-mode.

    The tensor power spectrum uses:
        P_T(k) = A_s * r * (k/k_pivot)^{n_t}
    which is applied in the C_l computation (harmonic module).

    Args:
        params: cosmological parameters (r_t > 0 needed for nonzero BB)
        prec: precision parameters
        bg: background result
        th: thermodynamics result

    Returns:
        TensorPerturbationResult with tensor source function tables
    """
    l_max_g = prec.pt_l_max_g
    l_max_pol = prec.pt_l_max_pol_g
    l_max_ur = prec.pt_l_max_ur

    idx = _build_tensor_indices(l_max_g, l_max_pol, l_max_ur)
    n_eq = idx['n_eq']

    # k-grid for tensor modes (use same grid as scalars up to k_max_cl)
    k_grid = _k_grid(prec)

    # tau grid (same approach as scalar)
    tau_ini = 0.1 / prec.pt_k_max_cl
    tau_min = jnp.maximum(bg.tau_table[0] * 1.1, tau_ini * 1.01)
    tau_max = bg.conformal_age * 0.999
    tau_star = th.tau_star
    tau_grid = _make_tau_grid(tau_min, tau_max, tau_star, prec.pt_tau_n_points)

    def solve_single_k(k):
        y0 = _tensor_ic(k, jnp.array(tau_ini), bg, idx, n_eq)
        ode_args = (k, bg, th, idx, l_max_g, l_max_pol, l_max_ur)

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(_tensor_rhs),
            solver=_get_stiff_solver(prec.pt_ode_solver),
            t0=tau_ini,
            t1=bg.conformal_age * 0.999,
            dt0=tau_ini * 0.1,
            y0=y0,
            saveat=diffrax.SaveAt(ts=tau_grid),
            stepsize_controller=diffrax.PIDController(
                rtol=prec.pt_ode_rtol, atol=prec.pt_ode_atol,
            ),
            adjoint=_get_adjoint(prec.ode_adjoint, checkpoints=prec.ode_max_steps),
            max_steps=prec.ode_max_steps,
            args=ode_args,
        )

        def extract_at_tau(i):
            y_i = sol.ys[i]
            tau_i = tau_grid[i]
            return _extract_tensor_sources(y_i, k, tau_i, bg, th, idx, l_max_g, l_max_pol)

        sources = jax.vmap(extract_at_tau)(jnp.arange(prec.pt_tau_n_points))
        return sources  # tuple of 2 arrays, each shape (n_tau,)

    all_sources = jax.vmap(solve_single_k)(k_grid)

    return TensorPerturbationResult(
        k_grid=k_grid,
        tau_grid=tau_grid,
        source_t=all_sources[0],
        source_p=all_sources[1],
    )
