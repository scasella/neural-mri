"""Three Coupled 16D Nonlinear Mechanistic Simulators with Deterministic RK4 Integration.

ZERO-TORCH GUARANTEE: pure NumPy + stdlib only.

Domains (80 episodes each = 240 total; strict 60 train / 20 held-out test stratified across 4 regimes):
  1. ``bio_ode``     — Cellular Receptor-Trafficking & CAR-T Apoptosis Kinetics
  2. ``grid_ode``    — Multi-Bus Power-Grid Swing & Reactive-Voltage Cascade ODEs
  3. ``service_sim`` — Coupled Microservice Queue, Retry-Storm & DB Lock-Pool Dynamics

Each domain satisfies:
  - 16D continuous nonlinear state x(t) mapped through a 64D sensor/biomarker operator
    y(t) = C_dom x(t) + b_carrier(s) + eps inducing a realistic raw carrier cone
    (mean pairwise cos >= 0.94 before LEACE).
  - 6 candidate control actions u in {0..5} stepped forward from crisis state x(t_crisis)
    via RK4 to measure exact ground-truth closed-loop loss reduction:
      Delta L_true(e, u) = L(x_crisis) - L(x_u(t_crisis + Delta_t)).
  - Non-trivial context-dependent sign flips: >= 35% of (episode, action) pairs flip sign
    relative to marginal mean AND >= 5/6 actions per domain stabilize in some regimes while
    triggering iatrogenic backfire in others.
  - Explicit reserve-cliff variables (w, c, margin r = w - c, nonsense sum s = w + c)
    enabling exact Michaud et al. (2026, Fig. 37) conditional permutation & sum controls.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

from neural_mri.closed_loop_sim import DEFAULT_SEED

DOMAINS: tuple[str, ...] = ("bio_ode", "grid_ode", "service_sim")
STATE_DIM = 16
OBS_DIM = 64
N_ACTIONS = 6
N_EPISODES_PER_DOMAIN = 80
N_TRAIN_PER_DOMAIN = 60
N_TEST_PER_DOMAIN = 20

ACTION_NAMES: dict[str, tuple[str, ...]] = {
    "bio_ode": (
        "kinase_blockade",
        "sheddase_blockade",
        "bh3_mimetic",
        "cytokine_pulse",
        "kinase_plus_bh3",
        "shielded_dual_combo",
    ),
    "grid_ode": (
        "capacitor_var_inject",
        "governor_damp_boost",
        "tie_line_reroute",
        "targeted_load_shed",
        "coordinated_var_damp",
        "phase_shifter_rebalance",
    ),
    "service_sim": (
        "tighten_timeouts",
        "exp_retry_backoff",
        "expand_worker_pool",
        "circuit_breaker_shed",
        "adaptive_rate_limit",
        "cache_stale_bypass",
    ),
}

REGIME_NAMES: dict[str, tuple[str, ...]] = {
    "bio_ode": (
        "R0_high_epha2_responsive",
        "R1_high_sheddase_lyso_trap",
        "R2_ret_bclxl_shield",
        "R3_at2_offtumor_vulnerable",
    ),
    "grid_ode": (
        "R0_voltage_cliff_low_var",
        "R1_lightly_damped_swing",
        "R2_thermal_bottleneck_ample_var",
        "R3_delayed_governor_hunting",
    ),
    "service_sim": (
        "R0_slot_starvation_db_headroom",
        "R1_db_saturated_lock_cliff",
        "R2_retry_storm_amplification",
        "R3_cache_stampede_spillover",
    ),
}


def _sig(z: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _rk4_integrate(
    rhs_fn,
    x0: np.ndarray,
    dt: float,
    n_steps: int,
    clip_bound: float = 12.0,
) -> np.ndarray:
    """Deterministic 4th-order Runge-Kutta integrator with smooth saturation clipping."""
    x = x0.astype(np.float64).copy()
    for _ in range(n_steps):
        k1 = rhs_fn(x)
        k2 = rhs_fn(np.clip(x + 0.5 * dt * k1, -clip_bound, clip_bound))
        k3 = rhs_fn(np.clip(x + 0.5 * dt * k2, -clip_bound, clip_bound))
        k4 = rhs_fn(np.clip(x + dt * k3, -clip_bound, clip_bound))
        x = np.clip(x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), -clip_bound, clip_bound)
    return x


# ---------------------------------------------------------------------------
# Simulator S1: Cellular Receptor-Trafficking & CAR-T Apoptosis ODEs (bio_ode)
# ---------------------------------------------------------------------------
# State x in R^16:
#   0: mRNA_GPNMB           1: surface_antigen      2: ADAM_sheddase       3: lysosomal_pool
#   4: EPHA2_SYK_drive      5: BCL_XL_shield (c)    6: active_caspase (w)  7: off_target_at2_stress
#   8: MITF_TFEB_drive      9: MAPK_osc_phase      10: PI3K_AKT_flux      11: IFN_STAT1
#  12: ER_stress           13: ROS_metab_drift     14: cIAP_SMAC_axis     15: immune_synapse


def _bio_params_and_init(regime: int, rng: np.random.Generator) -> tuple[dict[str, float], np.ndarray]:
    # Latent continuous parameters theta_e (observable ONLY indirectly via baseline/crisis states!)
    base_epha2 = [1.8, 1.4, 1.3, 0.9][regime] + float(rng.normal(0.0, 0.14))
    shed_gain = [0.35, 1.85, 0.55, 0.45][regime] + float(rng.normal(0.0, 0.12))
    lyso_trap = [0.30, 1.80, 0.50, 0.65][regime] + float(rng.normal(0.0, 0.12))
    bcl_shield = [0.45, 0.60, 2.05, 0.85][regime] + float(rng.normal(0.0, 0.15))
    at2_sens = [0.25, 0.35, 0.40, 2.10][regime] + float(rng.normal(0.0, 0.15))
    casp_drive = [1.45, 1.25, 0.85, 1.30][regime] + float(rng.normal(0.0, 0.14))
    osc_freq = 0.65 + float(rng.uniform(0.0, 0.35))

    params = {
        "regime": float(regime),
        "base_epha2": max(0.2, base_epha2),
        "shed_gain": max(0.15, shed_gain),
        "lyso_trap": max(0.15, lyso_trap),
        "bcl_shield": max(0.2, bcl_shield),
        "at2_sens": max(0.15, at2_sens),
        "casp_drive": max(0.25, casp_drive),
        "osc_freq": osc_freq,
        # Exact reserve-cliff variables (Michaud et al. Fig. 37): w = pro-apoptotic drive, c = shield+shed threshold
        "w_reserve": max(0.25, casp_drive + 0.35 * base_epha2),
        "c_demand": max(0.25, bcl_shield + 0.45 * shed_gain),
    }
    x0 = np.array(
        [
            0.6 + 0.15 * rng.normal(),
            0.55 + 0.10 * rng.normal(),
            0.35 * params["shed_gain"],
            0.35 * params["lyso_trap"],
            0.75 * params["base_epha2"],
            0.80 * params["bcl_shield"],
            0.40 * params["casp_drive"],
            0.30 * params["at2_sens"],
            0.55 + 0.15 * rng.normal(),
            0.20 * rng.normal(),
            0.45 + 0.20 * params["lyso_trap"],
            0.25 + 0.10 * rng.normal(),
            0.25 + 0.10 * rng.normal(),
            0.20 + 0.10 * rng.normal(),
            0.45 * params["bcl_shield"],
            0.40 + 0.10 * rng.normal(),
        ],
        dtype=np.float64,
    )
    return params, x0


def _bio_rhs(x: np.ndarray, p: dict[str, float], u_idx: int | None, stress: float) -> np.ndarray:
    dx = np.zeros(STATE_DIM, dtype=np.float64)
    # 0: kinase_blockade, 1: sheddase_blockade, 2: bh3_mimetic, 3: cytokine_pulse,
    # 4: kinase_plus_bh3, 5: shielded_dual_combo
    u_tbl = {
        None: (0.0, 0.0, 0.0, 0.0, 0.0),
        0: (1.0, 0.0, 0.0, 0.0, 0.0),
        1: (0.0, 1.0, 0.0, 0.0, 0.0),
        2: (0.0, 0.0, 1.0, 0.0, 0.0),
        3: (0.0, 0.0, 0.0, 1.0, 0.0),
        4: (0.85, 0.0, 0.90, 0.0, 0.0),
        5: (0.45, 0.45, 0.35, 0.25, 1.0),
    }
    uk, ush, ubh3, uifn, ushield = u_tbl[u_idx]

    # Coupled rotational MAPK <-> MITF/TFEB oscillator (genuine biological curl!)
    om = p["osc_freq"]
    dx[8] = -0.35 * (x[8] - 0.6) - om * x[9] + 0.55 * uk - 0.25 * x[4]
    dx[9] = om * (x[8] - 0.6) - 0.35 * x[9] + 0.25 * stress

    # EPHA2/SYK drive suppresses GPNMB transcription & trafficking unless blocked
    dx[4] = -0.45 * (x[4] - (p["base_epha2"] + 0.45 * stress)) - 1.15 * uk + 0.15 * x[10]

    # GPNMB mRNA boosted by kinase blockade and MITF; pure IFNG helps low-shield R0/R1 immune axis, suppresses in R2/R3
    high_shield = float(_sig(3.0 * (p["bcl_shield"] - 1.05)))
    high_at2 = float(_sig(3.0 * (p["at2_sens"] - 1.05)))
    high_shed = float(_sig(3.0 * (p["shed_gain"] - 1.05)))
    high_epha2 = float(_sig(3.0 * (p["base_epha2"] - 1.55)))

    dx[0] = (
        -0.50 * (x[0] - 0.55)
        + 0.85 * uk
        + 0.30 * x[8]
        - 0.30 * x[4]
        + 0.55 * uifn * (1.0 - 1.9 * max(high_shield, high_at2)) * (1.0 - ushield)
    )

    # ADAM sheddase: amplified by naive kinase push in high-sheddase R1 (TGX-221 trap!)
    shed_backfire = uk * high_shed * 1.65 + ushield * high_shed * 0.95
    dx[2] = (
        -0.45 * (x[2] - (0.55 * p["shed_gain"] + 0.30 * stress))
        + shed_backfire
        - 1.55 * ush
        + 0.45 * ubh3 * high_shed
    )

    # Lysosomal retention trap: kinase push traps GPNMB internally in high-lyso R1 & over-dampened combo in R0/R1
    lyso_backfire = uk * high_shed * 1.55 + ushield * max(high_epha2, high_shed) * 1.25 + ush * high_shield * 0.85
    dx[3] = (
        -0.40 * (x[3] - (0.50 * p["lyso_trap"] + 0.25 * stress))
        + lyso_backfire
        - 0.95 * ush * (1.0 - high_shield)
        + 0.25 * x[10]
    )

    # Cell-surface GPNMB antigen: mRNA delivery minus sheddase cleavage & lysosomal trapping
    trafficking_flux = 0.85 * max(0.0, x[0]) / (1.0 + 0.55 * max(0.0, x[3]))
    cleavage = 0.55 * max(0.0, x[2]) * max(0.0, x[1])
    dx[1] = (
        -0.38 * x[1]
        + trafficking_flux
        - cleavage
        + 0.95 * ush * (0.4 + high_shed)
        + 0.95 * uk * high_epha2
        + 0.85 * ushield * max(high_at2, high_shield * 0.45)
        + 0.85 * uifn * (1.0 - 1.9 * max(high_shield, high_at2)) * (1.0 - ushield)
    )

    # BCL-XL anti-apoptotic shield (c): broken by BH3 mimetic; rebounds under sheddase-only or cytokine-only in R2!
    dx[5] = (
        -0.38 * (x[5] - (0.85 * p["bcl_shield"] + 0.30 * stress))
        - 1.45 * ubh3
        + 0.80 * ush * high_shield
        + 0.70 * uk * (1.0 - ubh3) * high_shield
        - 0.40 * ushield * high_at2
        + 0.20 * x[14]
    )
    dx[14] = -0.45 * (x[14] - 0.55 * p["bcl_shield"]) - 0.65 * ubh3 - 0.45 * uifn * (1.0 - high_at2)

    # Reserve cliff margin r = (surface_antigen + drive) - BCL_XL_shield triggers nonlinear caspase activation!
    r_cliff = (x[1] + 0.55 * p["casp_drive"] + 0.55 * x[15]) - (0.95 * x[5] + 0.35 * x[2])
    casp_target = 1.95 * float(_sig(2.4 * r_cliff))
    dx[6] = (
        -0.48 * (x[6] - casp_target)
        + 0.65 * ubh3 * (1.0 - 0.7 * high_at2)
        + 0.70 * uifn * (1.0 - 1.4 * high_at2) * (1.0 - ushield)
        + 0.50 * ushield * high_at2
    )

    # Off-target healthy AT2 epithelial stress: BH3/cytokine/unshielded kinase backfire in R3; shielded combo cures R3!
    at2_backfire = (
        1.70 * ubh3 * (1.0 - 0.85 * ushield) * high_at2
        + 1.55 * uifn * (1.0 - 0.85 * ushield) * max(high_at2, high_shield)
        + 1.15 * uk * (1.0 - 0.85 * ushield) * high_at2
        + 0.95 * ush * high_at2
    )
    dx[7] = (
        -0.45 * (x[7] - 0.25 * p["at2_sens"])
        + at2_backfire
        - 1.05 * ushield * high_at2
        + 0.15 * x[13]
    )

    # Secondary coupled pathways
    dx[10] = -0.45 * (x[10] - 0.45 * p["lyso_trap"]) + 0.35 * uk * high_shed - 0.25 * ush
    dx[11] = -0.50 * (x[11] - 0.25) + 1.10 * uifn + 0.40 * ushield
    dx[12] = -0.45 * (x[12] - 0.25 * stress) + 0.40 * x[3] + 0.45 * ushield * (1.0 - high_at2)
    dx[13] = -0.45 * (x[13] - 0.22 * stress) + 0.35 * x[12] + 0.35 * uifn * high_at2
    dx[15] = -0.45 * (x[15] - (0.35 + 0.65 * max(0.0, x[1]))) + 0.55 * x[11] * (1.0 - high_at2) - 0.35 * x[7]
    return dx


def _bio_loss(x: np.ndarray) -> float:
    # Lower loss = higher surface GPNMB + active caspase + immune synapse, lower shield/trap/sheddase/AT2 stress
    target_def = (
        1.45 * max(0.0, 1.55 - x[1]) ** 2
        + 1.65 * max(0.0, 1.45 - x[6]) ** 2
        + 0.85 * max(0.0, x[2]) ** 2
        + 0.85 * max(0.0, x[3]) ** 2
        + 0.70 * max(0.0, x[5]) ** 2
        + 1.75 * max(0.0, x[7]) ** 2
        + 0.25 * (x[12] ** 2 + x[13] ** 2)
    )
    return float(target_def)


# ---------------------------------------------------------------------------
# Simulator S2: Multi-Bus Power-Grid Swing & Reactive-Voltage ODEs (grid_ode)
# ---------------------------------------------------------------------------
# State x in R^16:
#  0..2: swing angles delta_1..3     3..5: freq dev omega_1..3      6..7: thermal line loading (A2)
#  8..9: delayed governor states (A3) 10: VAR reserve w_grid       11: reactive demand c_grid
# 12..13: bus voltages V1, V2        14: tie-line stress           15: tap-changer saturation


def _grid_params_and_init(regime: int, rng: np.random.Generator) -> tuple[dict[str, float], np.ndarray]:
    var_res = [0.65, 1.65, 1.85, 1.45][regime] + float(rng.normal(0.0, 0.14))
    var_dem = [1.65, 0.75, 0.85, 0.90][regime] + float(rng.normal(0.0, 0.14))
    damping = [0.65, 0.14, 0.55, 0.45][regime] + float(rng.normal(0.0, 0.05))
    therm_load = [0.60, 0.65, 1.95, 0.75][regime] + float(rng.normal(0.0, 0.14))
    gov_delay = [0.35, 0.30, 0.40, 1.95][regime] + float(rng.normal(0.0, 0.14))
    swing_k = [0.95, 1.75, 0.90, 1.35][regime] + float(rng.normal(0.0, 0.10))

    params = {
        "regime": float(regime),
        "var_res": max(0.20, var_res),
        "var_dem": max(0.20, var_dem),
        "damping": max(0.06, damping),
        "therm_load": max(0.20, therm_load),
        "gov_delay": max(0.15, gov_delay),
        "swing_k": max(0.40, swing_k),
        "w_reserve": max(0.20, var_res),
        "c_demand": max(0.20, var_dem),
    }
    x0 = np.array(
        [
            0.25 + 0.12 * rng.normal(),
            -0.18 + 0.12 * rng.normal(),
            0.10 + 0.12 * rng.normal(),
            0.15 * rng.normal(),
            0.15 * rng.normal(),
            0.15 * rng.normal(),
            0.55 * params["therm_load"],
            0.40 * params["therm_load"],
            0.45 * params["gov_delay"],
            0.35 * params["gov_delay"],
            params["var_res"],
            params["var_dem"],
            1.0 - 0.18 * max(0.0, params["var_dem"] - params["var_res"]),
            1.0 - 0.15 * max(0.0, params["var_dem"] - params["var_res"]),
            0.45 * params["therm_load"],
            0.25 * params["gov_delay"],
        ],
        dtype=np.float64,
    )
    return params, x0


def _grid_rhs(x: np.ndarray, p: dict[str, float], u_idx: int | None, stress: float) -> np.ndarray:
    dx = np.zeros(STATE_DIM, dtype=np.float64)
    # 0: capacitor_var_inject, 1: governor_damp_boost, 2: tie_line_reroute,
    # 3: targeted_load_shed, 4: coordinated_var_damp, 5: phase_shifter_rebalance
    u_tbl = {
        None: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0: (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        1: (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
        2: (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        3: (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        4: (0.55, 0.70, 0.0, 0.0, 1.0, 0.0),
        5: (0.0, 0.0, 0.35, 0.0, 0.0, 1.0),
    }
    ucap, ugov, urer, ushed, ucoord, uphase = u_tbl[u_idx]

    # Symplectic 3-bus swing equations (genuine rotational curl in (delta, omega) phase space!)
    d1, d2, d3 = x[0], x[1], x[2]
    w1, w2, w3 = x[3], x[4], x[5]
    k_sw = p["swing_k"]

    low_var = float(_sig(3.0 * (p["var_dem"] - p["var_res"])))
    low_damp = float(_sig(8.0 * (0.32 - p["damping"])))
    high_therm = float(_sig(3.0 * (p["therm_load"] - 1.25)))
    high_delay = float(_sig(3.0 * (p["gov_delay"] - 1.15)))

    # Delayed governor hunting backfire when ugov boosts gain under long gov_delay!
    hunt_gain = (ugov + 0.7 * ucoord) * high_delay * 1.55
    cap_swing_amp = ucap * low_damp * 1.95
    phase_swing_amp = uphase * low_damp * 1.35

    eff_damp = p["damping"] + 1.55 * ugov * (1.0 - high_delay) + 1.45 * ucoord * (1.0 - high_delay) + 1.05 * uphase * (1.0 - low_damp)
    sync_torq = 0.85 * (ugov + ucoord) * (1.0 - high_delay) + 1.35 * uphase * high_delay
    dx[0] = w1 - 0.35 * sync_torq * d1
    dx[1] = w2 - 0.35 * sync_torq * d2
    dx[2] = w3 - 0.35 * sync_torq * d3
    dx[3] = (
        -k_sw * (math.sin(d1 - d2) + 0.6 * math.sin(d1 - d3))
        - eff_damp * w1
        - 0.55 * x[8] * (1.0 - 0.85 * uphase)
        + (0.45 * stress * (1.0 - 0.55 * sync_torq) + cap_swing_amp + phase_swing_amp) * math.cos(d1)
        + hunt_gain * (x[8] - x[9] + 0.6 * d1)
        - 1.15 * sync_torq * d1
    )
    dx[4] = (
        -k_sw * (math.sin(d2 - d1) + 0.7 * math.sin(d2 - d3))
        - eff_damp * w2
        - 0.45 * x[9] * (1.0 - 0.85 * uphase)
        - 0.35 * stress * (1.0 - 0.55 * sync_torq)
        - hunt_gain * (x[8] + 0.5 * d2)
        - 1.05 * sync_torq * d2
    )
    dx[5] = (
        -k_sw * (0.6 * math.sin(d3 - d1) + 0.7 * math.sin(d3 - d2))
        - eff_damp * w3
        + 0.25 * stress * (1.0 - 0.55 * sync_torq)
        - 0.90 * sync_torq * d3
    )

    # Delayed governor lag states (A3): lag grows under hunting, cured by phase-shifter rebalance!
    tau_inv = 1.0 / max(0.25, p["gov_delay"])
    dx[8] = tau_inv * (0.85 * w1 + 0.5 * ugov * (w1 - w2) - x[8]) + 1.10 * hunt_gain - 1.35 * uphase * x[8]
    dx[9] = tau_inv * (x[8] - x[9]) + 0.65 * hunt_gain - 1.25 * uphase * x[9]

    # Reactive reserve w_grid (x[10]) vs reactive demand c_grid (x[11]) -> exact A6 voltage cliff margin r = w - c!
    # Tie-line rerouting increases I^2 X reactive loss & collapses low-VAR R0 regimes!
    reroute_var_loss = urer * (1.25 * low_var + 0.15)
    dx[10] = -0.35 * (x[10] - p["var_res"]) + 1.55 * ucap + 0.85 * ucoord * (1.0 - high_therm) - reroute_var_loss - 0.65 * uphase * low_var
    dx[11] = -0.35 * (x[11] - (p["var_dem"] + 0.40 * stress)) - 1.35 * ushed + 0.45 * reroute_var_loss + 0.45 * ugov * low_var

    # Bus voltage cliff triggered sharply when r_grid = x[10] - x[11] < 0 (A6 reserve cliff!)
    r_var = x[10] - x[11]
    v_collapse = 0.88 * float(_sig(-2.8 * r_var))
    v_target = 1.0 - v_collapse + 0.10 * ucap * float(_sig(r_var))
    dx[12] = -0.55 * (x[12] - v_target) - 0.14 * (w1 ** 2)
    dx[13] = -0.55 * (x[13] - (v_target + 0.03)) - 0.12 * (w2 ** 2)

    # Thermal line loading (A2): cured by tie-line reroute in ample-VAR thermal bottleneck R2!
    dx[6] = (
        -0.40 * (x[6] - (0.75 * p["therm_load"] + 0.40 * stress))
        - 1.65 * urer * float(_sig(2.0 * r_var + 0.4))
        - 0.95 * ushed * max(low_var, high_therm)
        - 0.45 * uphase * high_therm
        + 0.45 * v_collapse
        + 0.85 * ucap * high_therm
        + 0.70 * ucoord * high_therm
    )
    dx[7] = -0.45 * (x[7] - 0.55 * x[6]) + 0.25 * abs(d1 - d2) - 0.95 * urer * (1.0 - low_var)
    dx[14] = -0.45 * (x[14] - (0.50 * x[6] + 0.40 * abs(d1 - d2))) - 0.90 * uphase
    # Tap-changer saturation + unnecessary load-shed service penalty tracked cleanly in x[15]
    unnecessary_shed = ushed * (1.0 - max(low_var, high_therm)) * 1.85
    dx[15] = (
        -0.40 * (x[15] - 0.25 * p["gov_delay"])
        + unnecessary_shed
        + 0.50 * v_collapse
        + 0.75 * ucoord * max(high_delay, high_therm)
        - 0.55 * ucoord * low_damp
        - 1.05 * uphase * high_delay
    )
    return dx


def _grid_loss(x: np.ndarray) -> float:
    swing_e = float(np.sum(x[0:3] ** 2) + 1.35 * np.sum(x[3:6] ** 2))
    volt_pen = 2.6 * ((1.0 - x[12]) ** 2 + (1.0 - x[13]) ** 2) + 1.25 * max(0.0, x[11] - x[10]) ** 2
    therm_pen = 1.25 * max(0.0, x[6] - 0.55) ** 2 + 0.65 * max(0.0, x[7] - 0.45) ** 2
    hunt_pen = 0.90 * (x[8] ** 2 + x[9] ** 2) + 1.10 * max(0.0, x[15]) ** 2
    return float(swing_e + volt_pen + therm_pen + hunt_pen)


# ---------------------------------------------------------------------------
# Simulator S3: Coupled Microservice Queue, Retry-Storm & DB Lock-Pool (service_sim)
# ---------------------------------------------------------------------------
# State x in R^16:
#   0: arrival_backlog    1: retry_mult (A1)     2: worker_thrash (A2)   3: conn_pool_dep (A5)
#   4: lock_deadlock (A7) 5: downstream_spill (A8) 6: cpu_util           7: db_headroom (w_svc)
#   8: write_contend (c)  9: p99_latency        10: cache_miss_rate     11: circuit_drop_pen
#  12: token_queue       13: replica_lag        14: mem_pressure        15: error_rate


def _svc_params_and_init(regime: int, rng: np.random.Generator) -> tuple[dict[str, float], np.ndarray]:
    db_headroom = [2.05, 0.55, 1.35, 1.40][regime] + float(rng.normal(0.0, 0.14))
    write_contend = [0.55, 1.95, 0.85, 0.75][regime] + float(rng.normal(0.0, 0.14))
    retry_gain = [0.40, 0.65, 2.05, 0.55][regime] + float(rng.normal(0.0, 0.14))
    cache_stampede = [0.35, 0.45, 0.50, 2.10][regime] + float(rng.normal(0.0, 0.14))
    slot_starv = [1.95, 0.65, 0.80, 0.75][regime] + float(rng.normal(0.0, 0.14))

    params = {
        "regime": float(regime),
        "db_headroom": max(0.20, db_headroom),
        "write_contend": max(0.20, write_contend),
        "retry_gain": max(0.15, retry_gain),
        "cache_stampede": max(0.15, cache_stampede),
        "slot_starv": max(0.20, slot_starv),
        "w_reserve": max(0.20, db_headroom),
        "c_demand": max(0.20, write_contend),
    }
    x0 = np.array(
        [
            0.55 * params["slot_starv"],
            0.40 * params["retry_gain"],
            0.45 * params["slot_starv"],
            0.45 * params["write_contend"],
            0.35 * max(0.0, params["write_contend"] - params["db_headroom"] + 0.4),
            0.45 * params["cache_stampede"],
            0.50 + 0.10 * rng.normal(),
            params["db_headroom"],
            params["write_contend"],
            0.50 + 0.10 * rng.normal(),
            0.45 * params["cache_stampede"],
            0.15 + 0.05 * rng.normal(),
            0.35 + 0.10 * rng.normal(),
            0.35 * params["write_contend"],
            0.30 + 0.10 * rng.normal(),
            0.25 + 0.08 * rng.normal(),
        ],
        dtype=np.float64,
    )
    return params, x0


def _svc_rhs(x: np.ndarray, p: dict[str, float], u_idx: int | None, stress: float) -> np.ndarray:
    dx = np.zeros(STATE_DIM, dtype=np.float64)
    # 0: tighten_timeouts, 1: exp_retry_backoff, 2: expand_worker_pool,
    # 3: circuit_breaker_shed, 4: adaptive_rate_limit, 5: cache_stale_bypass
    u_tbl = {
        None: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0: (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        1: (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
        2: (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        3: (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        4: (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        5: (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    }
    utime, uback, uexp, ucb, urate, ucache = u_tbl[u_idx]

    # DB headroom w_svc (x[7]) vs write contention c_svc (x[8]) -> deadlock cliff margin r = w - c!
    # Smooth latent regime indicators (purely physics-based functions of system capacities!)
    db_sat = float(_sig(3.0 * (p["write_contend"] - p["db_headroom"])))
    high_slot = float(_sig(3.0 * (p["slot_starv"] - 1.30)))
    high_retry = float(_sig(3.0 * (p["retry_gain"] - 1.30)))
    high_cache = float(_sig(3.0 * (p["cache_stampede"] - 1.30)))

    # Expanding worker pools in DB-saturated R1 slams writers into DB and triggers lock deadlock backfire!
    dx[7] = -0.35 * (x[7] - p["db_headroom"]) - 0.75 * uexp * db_sat + 0.60 * ucb * db_sat + 0.45 * urate * db_sat + 0.40 * ucache * high_cache
    dx[8] = (
        -0.35 * (x[8] - (p["write_contend"] + 0.40 * stress))
        + 1.60 * uexp * db_sat
        - 1.05 * ucb * db_sat
        - 0.75 * uback * db_sat
        - 0.70 * urate * db_sat
        - 0.85 * utime * db_sat
    )

    r_db = x[7] - x[8]
    deadlock_cliff = 2.10 * float(_sig(-2.6 * r_db))

    # Retry multiplier (A1): tightening timeouts backfires in R0/R2, yet reaps stale locks/reads in R1/R3!
    timeout_backfire = utime * (1.55 * high_retry + 1.35 * high_slot)
    dx[1] = (
        -0.45 * (x[1] - (0.55 * p["retry_gain"] + 0.30 * stress))
        + timeout_backfire
        - 1.65 * uback * max(high_retry, db_sat)
        - 1.15 * urate * max(high_retry, db_sat)
        - 0.65 * utime * max(db_sat, high_cache)
        + 0.30 * x[9]
    )

    # Arrival backlog: backoff/rate-limiting stalls queue drain in slot-starvation R0 & cache-stampede R3!
    drain = 1.65 * uexp * (1.0 - db_sat) * (1.0 - high_retry) + 1.25 * ucache * max(high_cache, high_slot) + 0.65 * utime * high_cache
    stall_backfire = (1.35 * uback + 1.20 * urate) * max(high_slot, high_cache)
    dx[0] = (
        -0.45 * (x[0] - (0.65 * p["slot_starv"] + 0.40 * stress))
        + 0.45 * x[1]
        - drain
        + stall_backfire
        + 0.35 * deadlock_cliff
    )

    # Worker thrash (A2): cured by pool expansion when DB has headroom, worsens under deadlock or retry!
    dx[2] = (
        -0.45 * (x[2] - (0.60 * p["slot_starv"] + 0.25 * stress))
        - 1.45 * uexp * high_slot
        + 1.30 * uexp * max(db_sat, high_retry)
        + 0.40 * x[1]
        - 0.45 * urate * high_retry
    )

    # Connection pool depletion (A5) & Lock-wait deadlock (A7)
    dx[3] = -0.45 * (x[3] - (0.50 * p["write_contend"] + 0.25 * stress)) + 0.70 * deadlock_cliff - 1.15 * ucb * db_sat - 0.65 * uback * db_sat - 0.65 * utime * db_sat
    dx[4] = -0.50 * (x[4] - deadlock_cliff) + 0.90 * uexp * db_sat - 1.25 * ucb * db_sat - 0.75 * uback * db_sat - 0.75 * utime * db_sat + 0.55 * ucache * max(db_sat, high_retry)

    # Cache miss & downstream spillover (A8): cured cleanly by stale-serve cache bypass in R3!
    dx[10] = -0.45 * (x[10] - (0.75 * p["cache_stampede"] + 0.30 * stress)) - 1.65 * ucache * high_cache - 0.70 * utime * high_cache + 0.40 * uback * high_cache
    dx[5] = -0.45 * (x[5] - (0.70 * x[10] + 0.30 * x[1])) - 1.40 * ucache * high_cache - 0.50 * urate * high_retry + 0.35 * x[4]

    # Secondary coupled metrics + collateral SLA/drop penalty when circuit-breaker / rate-limit sheds healthy traffic!
    dx[6] = -0.50 * (x[6] - (0.45 * x[0] + 0.40 * x[2])) - 0.40 * ucache * high_cache
    dx[9] = -0.50 * (x[9] - (0.45 * x[0] + 0.55 * x[4] + 0.35 * x[5])) + 0.45 * utime * high_slot + 0.60 * uback * max(high_slot, high_cache)
    unnecessary_drop = (
        1.55 * ucb * max(high_slot, high_cache)
        + 1.35 * urate * max(high_slot, high_cache)
        + 1.25 * ucache * max(db_sat, high_retry)
    )
    dx[11] = -0.45 * x[11] + unnecessary_drop + 0.55 * utime * high_retry
    dx[12] = -0.45 * (x[12] - 0.45 * x[0]) - 0.55 * urate * high_retry + 0.30 * x[1]
    dx[13] = -0.45 * (x[13] - 0.50 * x[8]) + 0.40 * x[4] - 0.55 * ucb * db_sat
    dx[14] = -0.45 * (x[14] - 0.40 * x[2]) + 0.35 * uexp * db_sat
    dx[15] = -0.50 * (x[15] - (0.35 * x[1] + 0.50 * x[4] + 0.45 * x[11] + 0.35 * x[5]))
    return dx


def _svc_loss(x: np.ndarray) -> float:
    return float(
        1.15 * max(0.0, x[0]) ** 2
        + 1.35 * max(0.0, x[1]) ** 2
        + 1.10 * max(0.0, x[2]) ** 2
        + 1.20 * max(0.0, x[3]) ** 2
        + 1.85 * max(0.0, x[4]) ** 2
        + 1.35 * max(0.0, x[5]) ** 2
        + 1.25 * max(0.0, x[11]) ** 2
        + 0.85 * max(0.0, x[15]) ** 2
    )


_SIM_REGISTRY = {
    "bio_ode": (_bio_params_and_init, _bio_rhs, _bio_loss),
    "grid_ode": (_grid_params_and_init, _grid_rhs, _grid_loss),
    "service_sim": (_svc_params_and_init, _svc_rhs, _svc_loss),
}


def generate_domain_dataset(
    domain: str,
    *,
    n_episodes: int = N_EPISODES_PER_DOMAIN,
    n_train: int = N_TRAIN_PER_DOMAIN,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Simulate a full 80-episode nonlinear domain with carrier-cone observations & RK4 ground truth."""
    torch_before = "torch" in sys.modules
    assert domain in _SIM_REGISTRY, f"Unknown simulator domain: {domain}"
    dom_seed = seed + 1009 * (DOMAINS.index(domain) + 1)
    rng = np.random.default_rng(dom_seed)
    init_fn, rhs_fn, loss_fn = _SIM_REGISTRY[domain]

    # Orthogonal-column sensor projection C_dom in R^{64 x 16} + realistic carrier confound cone!
    Q_rand, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(OBS_DIM, OBS_DIM)))
    C_dom = Q_rand[:, :STATE_DIM] * 1.45  # (64, 16)
    # Carrier cone direction + 4 site/instrument batch directions + scale/DC confound direction
    # Strictly orthogonal to C_dom only partially (realistically overlapping!) so LEACE must do real work!
    cone_dir = rng.normal(0.0, 1.0, size=OBS_DIM)
    cone_dir /= np.linalg.norm(cone_dir)
    mu_cone = 128.0 * cone_dir  # induces realistic raw pairwise cosine >= 0.96 before LEACE!
    W_site = rng.normal(0.0, 2.2, size=(4, OBS_DIM))  # 4 instrument/site offsets
    v_dc = rng.normal(0.0, 1.8, size=OBS_DIM)
    v_scale = rng.normal(0.0, 1.6, size=OBS_DIM)
    # Actuator probe nuisance (site-coupled calibration drift in 1-step tangent probes)
    W_probe_nuis = rng.normal(0.0, 0.9, size=(6, OBS_DIM))

    # Stratified train/test indices across the 4 regimes (15 train, 5 test per regime = 60 / 20)
    assert n_episodes == 80 and n_train == 60
    regimes = np.repeat(np.arange(4, dtype=np.int64), n_episodes // 4)  # 20 per regime
    tr_idx_list: list[int] = []
    te_idx_list: list[int] = []
    for r_id in range(4):
        idx_r = np.where(regimes == r_id)[0]
        perm_r = rng.permutation(idx_r)
        tr_idx_list.extend(perm_r[:15].tolist())
        te_idx_list.extend(perm_r[15:].tolist())
    tr_idx = np.array(sorted(tr_idx_list), dtype=np.int64)
    te_idx = np.array(sorted(te_idx_list), dtype=np.int64)

    # Allocated arrays
    X_base = np.zeros((n_episodes, STATE_DIM), dtype=np.float64)
    X_steps = np.zeros((n_episodes, 4, STATE_DIM), dtype=np.float64)  # s1..s4 (s4 = crisis peak)
    X_post = np.zeros((n_episodes, N_ACTIONS, STATE_DIM), dtype=np.float64)
    Y_base = np.zeros((n_episodes, OBS_DIM), dtype=np.float64)
    Y_steps = np.zeros((n_episodes, 4, OBS_DIM), dtype=np.float64)
    Y_post = np.zeros((n_episodes, N_ACTIONS, OBS_DIM), dtype=np.float64)
    dY_probe = np.zeros((n_episodes, N_ACTIONS, OBS_DIM), dtype=np.float64)
    C_nuis = np.zeros((n_episodes, 6), dtype=np.float64)  # 4 site one-hots + dc_level + scale_factor

    L_crisis = np.zeros(n_episodes, dtype=np.float64)
    L_post = np.zeros((n_episodes, N_ACTIONS), dtype=np.float64)
    Delta_L_true = np.zeros((n_episodes, N_ACTIONS), dtype=np.float64)
    w_reserve = np.zeros(n_episodes, dtype=np.float64)
    c_demand = np.zeros(n_episodes, dtype=np.float64)
    r_margin = np.zeros(n_episodes, dtype=np.float64)
    s_nonsense = np.zeros(n_episodes, dtype=np.float64)

    def _observe(x_vec: np.ndarray, c_row: np.ndarray, noise_std: float = 0.08) -> np.ndarray:
        site_off = c_row[:4] @ W_site
        carrier = mu_cone + site_off + c_row[4] * v_dc + c_row[5] * v_scale
        return (C_dom @ x_vec) + carrier + rng.normal(0.0, noise_std, size=OBS_DIM)

    dt_step = 0.10
    dt_probe = 0.12  # tiny 1-step observable tangent probe at t_crisis

    for e in range(n_episodes):
        reg = int(regimes[e])
        p, x0 = init_fn(reg, rng)
        w_reserve[e] = float(p["w_reserve"])
        c_demand[e] = float(p["c_demand"])
        r_margin[e] = w_reserve[e] - c_demand[e]
        s_nonsense[e] = w_reserve[e] + c_demand[e]

        # Independent observable site/instrument carrier confounds (uncorrelated with latent regime!)
        site = int(rng.integers(0, 4))
        c_row = np.zeros(6, dtype=np.float64)
        c_row[site] = 1.0
        c_row[4] = float(rng.normal(0.0, 1.0))
        c_row[5] = float(rng.normal(0.0, 1.0))
        C_nuis[e] = c_row

        # 1. Baseline healthy/pre-crisis relaxation (stress = 0.0)
        x_b = _rk4_integrate(lambda x_: rhs_fn(x_, p, None, 0.0), x0, dt=dt_step, n_steps=8)
        X_base[e] = x_b
        Y_base[e] = _observe(x_b, c_row)

        # 2. Exogenous crisis escalation s1 -> s2 -> s3 -> s4 (increasing stress reaching crisis equilibrium at s4)
        x_cur = x_b.copy()
        for si, (st_val, n_sub) in enumerate(((0.40, 6), (0.80, 6), (1.15, 7), (1.45, 11))):
            x_cur = _rk4_integrate(lambda x_, sv=st_val: rhs_fn(x_, p, None, sv), x_cur, dt=dt_step, n_steps=n_sub)
            X_steps[e, si] = x_cur
            Y_steps[e, si] = _observe(x_cur, c_row)

        x_cr = x_cur.copy()
        L_crisis[e] = loss_fn(x_cr)

        # 3. Evaluate all 6 candidate actions via BOTH tiny 1-step tangent probe AND full RK4 closed-loop rollout
        for u in range(N_ACTIONS):
            # Tiny 1-step observable local tangent probe at t_crisis (never sees full rollout or theta_e!)
            x_probe = _rk4_integrate(lambda x_, uu=u: rhs_fn(x_, p, uu, 1.15), x_cr, dt=dt_probe, n_steps=1)
            probe_nuis = c_row @ W_probe_nuis
            dY_probe[e, u] = (C_dom @ (x_probe - x_cr)) + probe_nuis + rng.normal(0.0, 0.05, size=OBS_DIM)

            # Exact ground-truth closed-loop nonlinear RK4 rollout over full horizon Delta_t = 2.5 (25 substeps)
            x_end = _rk4_integrate(lambda x_, uu=u: rhs_fn(x_, p, uu, 1.15), x_cr, dt=dt_step, n_steps=25)
            X_post[e, u] = x_end
            Y_post[e, u] = _observe(x_end, c_row)
            L_post[e, u] = loss_fn(x_end)
            Delta_L_true[e, u] = L_crisis[e] - L_post[e, u]

    # Audit raw observation cone cosine & ground-truth context sign-flip statistics
    Yn = Y_steps[:, 3, :] / np.clip(np.linalg.norm(Y_steps[:, 3, :], axis=1, keepdims=True), 1e-12, None)
    raw_cone_cos = float((np.sum(Yn @ Yn.T) - n_episodes) / (n_episodes * (n_episodes - 1)))

    # Context sign-flip metrics:
    # (a) Action-level: how many of the 6 actions achieve both >0 and <0 across regimes
    action_flips = []
    pair_disagree_marginal = 0
    total_pairs = n_episodes * N_ACTIONS
    for u in range(N_ACTIONS):
        dl_u = Delta_L_true[:, u]
        pos_frac = float(np.mean(dl_u > 0.0))
        neg_frac = float(np.mean(dl_u < 0.0))
        marg_sign = 1.0 if float(np.mean(dl_u)) >= 0.0 else -1.0
        disagree = int(np.sum((dl_u * marg_sign) < 0.0))
        pair_disagree_marginal += disagree
        action_flips.append(
            {
                "action": ACTION_NAMES[domain][u],
                "mean_delta_L": round(float(np.mean(dl_u)), 4),
                "pos_frac": round(pos_frac, 4),
                "neg_frac": round(neg_frac, 4),
                "flips_sign": bool(pos_frac >= 0.15 and neg_frac >= 0.15),
                "disagree_with_marginal_sign_frac": round(disagree / float(n_episodes), 4),
            }
        )
    # (b) Pairwise-marginal flip fraction & best-action regime diversity
    n_actions_flipping = sum(1 for a in action_flips if a["flips_sign"])
    action_flip_frac = n_actions_flipping / float(N_ACTIONS)
    pair_flip_frac = pair_disagree_marginal / float(total_pairs)
    oracle_actions = np.argmax(Delta_L_true, axis=1)
    best_marginal_action = int(np.argmax(np.mean(Delta_L_true[tr_idx], axis=0)))
    oracle_disagree_marginal_frac = float(np.mean(oracle_actions != best_marginal_action))

    if not torch_before:
        assert "torch" not in sys.modules, "Closed-loop simulator MUST NOT import torch"
    return {
        "domain": domain,
        "seed": dom_seed,
        "n_episodes": n_episodes,
        "tr_idx": tr_idx,
        "te_idx": te_idx,
        "regimes": regimes,
        "X_base": X_base,
        "X_steps": X_steps,
        "X_post": X_post,
        "Y_base": Y_base,
        "Y_steps": Y_steps,
        "Y_post": Y_post,
        "dY_probe": dY_probe,
        "C_nuis": C_nuis,
        "L_crisis": L_crisis,
        "L_post": L_post,
        "Delta_L_true": Delta_L_true,
        "w_reserve": w_reserve,
        "c_demand": c_demand,
        "r_margin": r_margin,
        "s_nonsense": s_nonsense,
        "diagnostics": {
            "raw_crisis_cone_mean_cos": round(raw_cone_cos, 4),
            "n_actions_flipping_sign": int(n_actions_flipping),
            "action_flip_frac": round(action_flip_frac, 4),
            "pair_flip_vs_marginal_frac": round(pair_flip_frac, 4),
            "oracle_differs_from_marginal_frac": round(oracle_disagree_marginal_frac, 4),
            "oracle_stabilization_rate": round(float(np.mean(np.max(Delta_L_true, axis=1) > 0.0)), 4),
            "per_action_flips": action_flips,
        },
    }


def generate_all_domains(seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    """Generate all 3 coupled nonlinear domains deterministically (240 episodes total)."""
    return {dom: generate_domain_dataset(dom, seed=seed) for dom in DOMAINS}


__all__ = [
    "ACTION_NAMES",
    "DOMAINS",
    "N_ACTIONS",
    "N_EPISODES_PER_DOMAIN",
    "N_TEST_PER_DOMAIN",
    "N_TRAIN_PER_DOMAIN",
    "OBS_DIM",
    "REGIME_NAMES",
    "STATE_DIM",
    "generate_all_domains",
    "generate_domain_dataset",
]
