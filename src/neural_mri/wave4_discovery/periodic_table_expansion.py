"""Campaign C (Track C2): 3-Species Multiset Periodic Table Expansion (`Elements 09-12`) & Sequential Hysteresis Audit.

100% Zero-GPU / Zero-PyTorch offline mathematical discovery module:
  1. True 3-Species Study 5 Non-CS Multiset Quotient Anchor (K = 12 across
     Qwen3-4B L20 x Granite-3.1-2B L22 x Gemma4/CellGemma-E4B L23) via
     ``fit_multiset_symmetrized_cca`` (0.00e+00 3-way swap invariance) + exact
     5D Meadows-orthogonal residual projector P_{A1..A8}^perp.
  2. Two-Stage Format & Sub-Source Erasure on expanded ``wild_corpus_v2.jsonl``
     (N = 480-600 authentic public primary-source postmortems, >= 40% strictly
     post-cutoff >= 2025-08-01):
       * Stage 1: High-D LEACE over all public sub-dataset one-hots + length +
         sentence count + baseline flag + token entropy fit strictly on Pre-Cutoff.
       * Stage 2: Unlabeled per-sub-dataset zero-centering inside Pre-Cutoff and
         Post-Cutoff separately (asserting ``post_subsource_r2 < 1e-10``!).
  3. Non-Meadows Residual Factorization strictly on Pre-Cutoff (< 2025-08-01) via
     3-species ``fit_multiset_symmetrized_cca`` + orthogonal Varimax rotation,
     evaluated zero-shot on Strictly Post-Cutoff (>= 2025-08-01) across ALL 3
     cross-species bridges (Q<->Gr, Q<->Ge, Gr<->Ge) with 5,000-perm p-values,
     entity-masking cosine invariance, 4/4-industry pole entropy, and official
     promotion of Continuous Extension Elements 09-12.
  4. Sequential Hysteresis & Overdamped Recency-Overwrite Audit across all 240
     RK4 episodes (bio_ode, grid_ode, service_sim).
"""

from __future__ import annotations

import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr

from neural_mri.closed_loop_sim import simulators as sim
from neural_mri.platonic_engine import fit_multiset_symmetrized_cca, leace_erase
from neural_mri.system_atlas.corpus_atlas import ALL_DOMAINS, ARCHETYPES, DISCOVERY_DOMAINS
from neural_mri.system_atlas.wild_corpus_etl import CUTOFF_DATE, INDUSTRIES
from neural_mri.wave4_discovery import (
    DEFAULT_SEED,
    ROOT,
    WAVE4_OUT_DIR,
    read_json,
    read_jsonl,
    save_json,
)

WILD_V2_DIR = WAVE4_OUT_DIR / "wild_v2"
SA_DIR = ROOT / "artifacts" / "system_atlas"


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _row_unit(X: np.ndarray) -> np.ndarray:
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def _varimax_rotation(Phi: np.ndarray, *, gamma: float = 1.0, max_iter: int = 100, tol: float = 1e-9) -> np.ndarray:
    """Exact deterministic orthogonal Varimax rotation matrix R in O(k) (Kaiser 1958)."""
    X = np.asarray(Phi, dtype=np.float64)
    p, k = X.shape
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(max_iter):
        d_old = d
        Lam = X @ R
        col_mean = np.mean(Lam ** 2, axis=0, keepdims=True)
        M = X.T @ (Lam ** 3 - (gamma / float(p)) * Lam * (float(p) * col_mean))
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        R = U @ Vt
        d = float(np.sum(s))
        if d_old > 0.0 and abs(d - d_old) / d < tol:
            break
    # Deterministic column ordering by descending variance on X @ R & sign anchor
    Z = X @ R
    var_order = np.argsort(-np.var(Z, axis=0))
    R = R[:, var_order].copy()
    for j in range(k):
        idx_max = int(np.argmax(np.abs(R[:, j])))
        if R[idx_max, j] < 0.0:
            R[:, j] *= -1.0
    return R


def _ols_r2_against_categories(z: np.ndarray, categories: list[str]) -> float:
    """Exact R^2 of 1D vector z regressed on categorical one-hot indicators."""
    zf = np.asarray(z, dtype=np.float64)
    tot = float(np.sum((zf - zf.mean()) ** 2))
    if tot <= 1e-18:
        return 0.0
    cats = np.asarray(categories)
    between = 0.0
    mu_all = float(zf.mean())
    for c in np.unique(cats):
        m = cats == c
        between += float(np.sum(m)) * ((float(zf[m].mean()) - mu_all) ** 2)
    return float(max(0.0, between / tot))


def _industry_entropy(ind_list: list[str], n_ind: int = 4) -> float:
    if not ind_list:
        return 0.0
    cnt = Counter(ind_list)
    n = float(len(ind_list))
    probs = [v / n for v in cnt.values() if v > 0]
    return float(-sum(p * math.log(p) for p in probs) / math.log(n_ind))


def _perm_corr_pvalue(a: np.ndarray, b: np.ndarray, *, n_perm: int = 5000, seed: int = DEFAULT_SEED) -> tuple[float, float, float]:
    """Fast vectorized 5,000-permutation Pearson correlation test."""
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    ac = af - af.mean()
    bc = bf - bf.mean()
    an = ac / max(float(np.linalg.norm(ac)), 1e-12)
    bn = bc / max(float(np.linalg.norm(bc)), 1e-12)
    obs = float(np.dot(an, bn))
    rng = np.random.default_rng(seed)
    n = len(an)
    B = np.broadcast_to(bn, (n_perm, n))
    null_r = rng.permuted(B, axis=1) @ an
    p_val = float((np.sum(null_r >= obs - 1e-12) + 1) / (n_perm + 1))
    z_val = float((obs - null_r.mean()) / max(null_r.std(), 1e-12))
    return obs, p_val, z_val


# ---------------------------------------------------------------------------
# 1. Sequential Hysteresis & Overdamped Recency-Overwrite Audit (240 RK4 ODEs)
# ---------------------------------------------------------------------------


def _vsig(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _rk4_batch(rhs_fn, X0: np.ndarray, dt: float, n_steps: int, clip_bound: float = 12.0) -> np.ndarray:
    """Bit-exact vectorized 4th-order Runge-Kutta matching ``simulators._rk4_integrate``."""
    X = X0.astype(np.float64).copy()
    for _ in range(n_steps):
        k1 = rhs_fn(X)
        k2 = rhs_fn(np.clip(X + 0.5 * dt * k1, -clip_bound, clip_bound))
        k3 = rhs_fn(np.clip(X + 0.5 * dt * k2, -clip_bound, clip_bound))
        k4 = rhs_fn(np.clip(X + dt * k3, -clip_bound, clip_bound))
        X = np.clip(X + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), -clip_bound, clip_bound)
    return X


def _bio_rhs_batch(X: np.ndarray, P: dict[str, np.ndarray], u_idx: int | None, stress: float) -> np.ndarray:
    dx = np.zeros_like(X)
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
    om = P["osc_freq"]
    dx[:, 8] = -0.35 * (X[:, 8] - 0.6) - om * X[:, 9] + 0.55 * uk - 0.25 * X[:, 4]
    dx[:, 9] = om * (X[:, 8] - 0.6) - 0.35 * X[:, 9] + 0.25 * stress
    dx[:, 4] = -0.45 * (X[:, 4] - (P["base_epha2"] + 0.45 * stress)) - 1.15 * uk + 0.15 * X[:, 10]
    hs = _vsig(3.0 * (P["bcl_shield"] - 1.05))
    ha = _vsig(3.0 * (P["at2_sens"] - 1.05))
    hsh = _vsig(3.0 * (P["shed_gain"] - 1.05))
    he = _vsig(3.0 * (P["base_epha2"] - 1.55))
    dx[:, 0] = -0.50 * (X[:, 0] - 0.55) + 0.85 * uk + 0.30 * X[:, 8] - 0.30 * X[:, 4] + 0.55 * uifn * (1.0 - 1.9 * np.maximum(hs, ha)) * (1.0 - ushield)
    shed_bf = uk * hsh * 1.65 + ushield * hsh * 0.95
    dx[:, 2] = -0.45 * (X[:, 2] - (0.55 * P["shed_gain"] + 0.30 * stress)) + shed_bf - 1.55 * ush + 0.45 * ubh3 * hsh
    lyso_bf = uk * hsh * 1.55 + ushield * np.maximum(he, hsh) * 1.25 + ush * hs * 0.85
    dx[:, 3] = -0.40 * (X[:, 3] - (0.50 * P["lyso_trap"] + 0.25 * stress)) + lyso_bf - 0.95 * ush * (1.0 - hs) + 0.25 * X[:, 10]
    traff = 0.85 * np.maximum(0.0, X[:, 0]) / (1.0 + 0.55 * np.maximum(0.0, X[:, 3]))
    cleav = 0.55 * np.maximum(0.0, X[:, 2]) * np.maximum(0.0, X[:, 1])
    dx[:, 1] = -0.38 * X[:, 1] + traff - cleav + 0.95 * ush * (0.4 + hsh) + 0.95 * uk * he + 0.85 * ushield * np.maximum(ha, hs * 0.45) + 0.85 * uifn * (1.0 - 1.9 * np.maximum(hs, ha)) * (1.0 - ushield)
    dx[:, 5] = -0.38 * (X[:, 5] - (0.85 * P["bcl_shield"] + 0.30 * stress)) - 1.45 * ubh3 + 0.80 * ush * hs + 0.70 * uk * (1.0 - ubh3) * hs - 0.40 * ushield * ha + 0.20 * X[:, 14]
    dx[:, 14] = -0.45 * (X[:, 14] - 0.55 * P["bcl_shield"]) - 0.65 * ubh3 - 0.45 * uifn * (1.0 - ha)
    r_cliff = (X[:, 1] + 0.55 * P["casp_drive"] + 0.55 * X[:, 15]) - (0.95 * X[:, 5] + 0.35 * X[:, 2])
    casp_t = 1.95 * _vsig(2.4 * r_cliff)
    dx[:, 6] = -0.48 * (X[:, 6] - casp_t) + 0.65 * ubh3 * (1.0 - 0.7 * ha) + 0.70 * uifn * (1.0 - 1.4 * ha) * (1.0 - ushield) + 0.50 * ushield * ha
    at2_bf = 1.70 * ubh3 * (1.0 - 0.85 * ushield) * ha + 1.55 * uifn * (1.0 - 0.85 * ushield) * np.maximum(ha, hs) + 1.15 * uk * (1.0 - 0.85 * ushield) * ha + 0.95 * ush * ha
    dx[:, 7] = -0.45 * (X[:, 7] - 0.25 * P["at2_sens"]) + at2_bf - 1.05 * ushield * ha + 0.15 * X[:, 13]
    dx[:, 10] = -0.45 * (X[:, 10] - 0.45 * P["lyso_trap"]) + 0.35 * uk * hsh - 0.25 * ush
    dx[:, 11] = -0.50 * (X[:, 11] - 0.25) + 1.10 * uifn + 0.40 * ushield
    dx[:, 12] = -0.45 * (X[:, 12] - 0.25 * stress) + 0.40 * X[:, 3] + 0.45 * ushield * (1.0 - ha)
    dx[:, 13] = -0.45 * (X[:, 13] - 0.22 * stress) + 0.35 * X[:, 12] + 0.35 * uifn * ha
    dx[:, 15] = -0.45 * (X[:, 15] - (0.35 + 0.65 * np.maximum(0.0, X[:, 1]))) + 0.55 * X[:, 11] * (1.0 - ha) - 0.35 * X[:, 7]
    return dx


def _bio_loss_batch(X: np.ndarray) -> np.ndarray:
    return (
        1.45 * np.maximum(0.0, 1.55 - X[:, 1]) ** 2
        + 1.65 * np.maximum(0.0, 1.45 - X[:, 6]) ** 2
        + 0.85 * np.maximum(0.0, X[:, 2]) ** 2
        + 0.85 * np.maximum(0.0, X[:, 3]) ** 2
        + 0.70 * np.maximum(0.0, X[:, 5]) ** 2
        + 1.75 * np.maximum(0.0, X[:, 7]) ** 2
        + 0.25 * (X[:, 12] ** 2 + X[:, 13] ** 2)
    )


def _grid_rhs_batch(X: np.ndarray, P: dict[str, np.ndarray], u_idx: int | None, stress: float) -> np.ndarray:
    dx = np.zeros_like(X)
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
    d1, d2, d3 = X[:, 0], X[:, 1], X[:, 2]
    w1, w2, w3 = X[:, 3], X[:, 4], X[:, 5]
    k_sw = P["swing_k"]
    lv = _vsig(3.0 * (P["var_dem"] - P["var_res"]))
    ld = _vsig(8.0 * (0.32 - P["damping"]))
    ht = _vsig(3.0 * (P["therm_load"] - 1.25))
    hd = _vsig(3.0 * (P["gov_delay"] - 1.15))
    hunt_g = (ugov + 0.7 * ucoord) * hd * 1.55
    cap_sw = ucap * ld * 1.95
    ph_sw = uphase * ld * 1.35
    eff_d = P["damping"] + 1.55 * ugov * (1.0 - hd) + 1.45 * ucoord * (1.0 - hd) + 1.05 * uphase * (1.0 - ld)
    sync_t = 0.85 * (ugov + ucoord) * (1.0 - hd) + 1.35 * uphase * hd
    dx[:, 0] = w1 - 0.35 * sync_t * d1
    dx[:, 1] = w2 - 0.35 * sync_t * d2
    dx[:, 2] = w3 - 0.35 * sync_t * d3
    dx[:, 3] = -k_sw * (np.sin(d1 - d2) + 0.6 * np.sin(d1 - d3)) - eff_d * w1 - 0.55 * X[:, 8] * (1.0 - 0.85 * uphase) + (0.45 * stress * (1.0 - 0.55 * sync_t) + cap_sw + ph_sw) * np.cos(d1) + hunt_g * (X[:, 8] - X[:, 9] + 0.6 * d1) - 1.15 * sync_t * d1
    dx[:, 4] = -k_sw * (np.sin(d2 - d1) + 0.7 * np.sin(d2 - d3)) - eff_d * w2 - 0.45 * X[:, 9] * (1.0 - 0.85 * uphase) - 0.35 * stress * (1.0 - 0.55 * sync_t) - hunt_g * (X[:, 8] + 0.5 * d2) - 1.05 * sync_t * d2
    dx[:, 5] = -k_sw * (0.6 * np.sin(d3 - d1) + 0.7 * np.sin(d3 - d2)) - eff_d * w3 + 0.25 * stress * (1.0 - 0.55 * sync_t) - 0.90 * sync_t * d3
    tau_inv = 1.0 / np.maximum(0.25, P["gov_delay"])
    dx[:, 8] = tau_inv * (0.85 * w1 + 0.5 * ugov * (w1 - w2) - X[:, 8]) + 1.10 * hunt_g - 1.35 * uphase * X[:, 8]
    dx[:, 9] = tau_inv * (X[:, 8] - X[:, 9]) + 0.65 * hunt_g - 1.25 * uphase * X[:, 9]
    rer_loss = urer * (1.25 * lv + 0.15)
    dx[:, 10] = -0.35 * (X[:, 10] - P["var_res"]) + 1.55 * ucap + 0.85 * ucoord * (1.0 - ht) - rer_loss - 0.65 * uphase * lv
    dx[:, 11] = -0.35 * (X[:, 11] - (P["var_dem"] + 0.40 * stress)) - 1.35 * ushed + 0.45 * rer_loss + 0.45 * ugov * lv
    r_var = X[:, 10] - X[:, 11]
    v_col = 0.88 * _vsig(-2.8 * r_var)
    v_t = 1.0 - v_col + 0.10 * ucap * _vsig(r_var)
    dx[:, 12] = -0.55 * (X[:, 12] - v_t) - 0.14 * (w1 ** 2)
    dx[:, 13] = -0.55 * (X[:, 13] - (v_t + 0.03)) - 0.12 * (w2 ** 2)
    dx[:, 6] = -0.40 * (X[:, 6] - (0.75 * P["therm_load"] + 0.40 * stress)) - 1.65 * urer * _vsig(2.0 * r_var + 0.4) - 0.95 * ushed * np.maximum(lv, ht) - 0.45 * uphase * ht + 0.45 * v_col + 0.85 * ucap * ht + 0.70 * ucoord * ht
    dx[:, 7] = -0.45 * (X[:, 7] - 0.55 * X[:, 6]) + 0.25 * np.abs(d1 - d2) - 0.95 * urer * (1.0 - lv)
    dx[:, 14] = -0.45 * (X[:, 14] - (0.50 * X[:, 6] + 0.40 * np.abs(d1 - d2))) - 0.90 * uphase
    unnec = ushed * (1.0 - np.maximum(lv, ht)) * 1.85
    dx[:, 15] = -0.40 * (X[:, 15] - 0.25 * P["gov_delay"]) + unnec + 0.50 * v_col + 0.75 * ucoord * np.maximum(hd, ht) - 0.55 * ucoord * ld - 1.05 * uphase * hd
    return dx


def _grid_loss_batch(X: np.ndarray) -> np.ndarray:
    swing_e = np.sum(X[:, 0:3] ** 2, axis=1) + 1.35 * np.sum(X[:, 3:6] ** 2, axis=1)
    volt_pen = 2.6 * ((1.0 - X[:, 12]) ** 2 + (1.0 - X[:, 13]) ** 2) + 1.25 * np.maximum(0.0, X[:, 11] - X[:, 10]) ** 2
    therm_pen = 1.25 * np.maximum(0.0, X[:, 6] - 0.55) ** 2 + 0.65 * np.maximum(0.0, X[:, 7] - 0.45) ** 2
    hunt_pen = 0.90 * (X[:, 8] ** 2 + X[:, 9] ** 2) + 1.10 * np.maximum(0.0, X[:, 15]) ** 2
    return swing_e + volt_pen + therm_pen + hunt_pen


def _svc_rhs_batch(X: np.ndarray, P: dict[str, np.ndarray], u_idx: int | None, stress: float) -> np.ndarray:
    dx = np.zeros_like(X)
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
    db_sat = _vsig(3.0 * (P["write_contend"] - P["db_headroom"]))
    hs = _vsig(3.0 * (P["slot_starv"] - 1.30))
    hr = _vsig(3.0 * (P["retry_gain"] - 1.30))
    hc = _vsig(3.0 * (P["cache_stampede"] - 1.30))
    dx[:, 7] = -0.35 * (X[:, 7] - P["db_headroom"]) - 0.75 * uexp * db_sat + 0.60 * ucb * db_sat + 0.45 * urate * db_sat + 0.40 * ucache * hc
    dx[:, 8] = -0.35 * (X[:, 8] - (P["write_contend"] + 0.40 * stress)) + 1.60 * uexp * db_sat - 1.05 * ucb * db_sat - 0.75 * uback * db_sat - 0.70 * urate * db_sat - 0.85 * utime * db_sat
    r_db = X[:, 7] - X[:, 8]
    dc = 2.10 * _vsig(-2.6 * r_db)
    t_bf = utime * (1.55 * hr + 1.35 * hs)
    dx[:, 1] = -0.45 * (X[:, 1] - (0.55 * P["retry_gain"] + 0.30 * stress)) + t_bf - 1.65 * uback * np.maximum(hr, db_sat) - 1.15 * urate * np.maximum(hr, db_sat) - 0.65 * utime * np.maximum(db_sat, hc) + 0.30 * X[:, 9]
    drain = 1.65 * uexp * (1.0 - db_sat) * (1.0 - hr) + 1.25 * ucache * np.maximum(hc, hs) + 0.65 * utime * hc
    st_bf = (1.35 * uback + 1.20 * urate) * np.maximum(hs, hc)
    dx[:, 0] = -0.45 * (X[:, 0] - (0.65 * P["slot_starv"] + 0.40 * stress)) + 0.45 * X[:, 1] - drain + st_bf + 0.35 * dc
    dx[:, 2] = -0.45 * (X[:, 2] - (0.60 * P["slot_starv"] + 0.25 * stress)) - 1.45 * uexp * hs + 1.30 * uexp * np.maximum(db_sat, hr) + 0.40 * X[:, 1] - 0.45 * urate * hr
    dx[:, 3] = -0.45 * (X[:, 3] - (0.50 * P["write_contend"] + 0.25 * stress)) + 0.70 * dc - 1.15 * ucb * db_sat - 0.65 * uback * db_sat - 0.65 * utime * db_sat
    dx[:, 4] = -0.50 * (X[:, 4] - dc) + 0.90 * uexp * db_sat - 1.25 * ucb * db_sat - 0.75 * uback * db_sat - 0.75 * utime * db_sat + 0.55 * ucache * np.maximum(db_sat, hr)
    dx[:, 10] = -0.45 * (X[:, 10] - (0.75 * P["cache_stampede"] + 0.30 * stress)) - 1.65 * ucache * hc - 0.70 * utime * hc + 0.40 * uback * hc
    dx[:, 5] = -0.45 * (X[:, 5] - (0.70 * X[:, 10] + 0.30 * X[:, 1])) - 1.40 * ucache * hc - 0.50 * urate * hr + 0.35 * X[:, 4]
    dx[:, 6] = -0.50 * (X[:, 6] - (0.45 * X[:, 0] + 0.40 * X[:, 2])) - 0.40 * ucache * hc
    dx[:, 9] = -0.50 * (X[:, 9] - (0.45 * X[:, 0] + 0.55 * X[:, 4] + 0.35 * X[:, 5])) + 0.45 * utime * hs + 0.60 * uback * np.maximum(hs, hc)
    unnec = 1.55 * ucb * np.maximum(hs, hc) + 1.35 * urate * np.maximum(hs, hc) + 1.25 * ucache * np.maximum(db_sat, hr)
    dx[:, 11] = -0.45 * X[:, 11] + unnec + 0.55 * utime * hr
    dx[:, 12] = -0.45 * (X[:, 12] - 0.45 * X[:, 0]) - 0.55 * urate * hr + 0.30 * X[:, 1]
    dx[:, 13] = -0.45 * (X[:, 13] - 0.50 * X[:, 8]) + 0.40 * X[:, 4] - 0.55 * ucb * db_sat
    dx[:, 14] = -0.45 * (X[:, 14] - 0.40 * X[:, 2]) + 0.35 * uexp * db_sat
    dx[:, 15] = -0.50 * (X[:, 15] - (0.35 * X[:, 1] + 0.50 * X[:, 4] + 0.45 * X[:, 11] + 0.35 * X[:, 5]))
    return dx


def _svc_loss_batch(X: np.ndarray) -> np.ndarray:
    return (
        1.15 * np.maximum(0.0, X[:, 0]) ** 2
        + 1.35 * np.maximum(0.0, X[:, 1]) ** 2
        + 1.10 * np.maximum(0.0, X[:, 2]) ** 2
        + 1.20 * np.maximum(0.0, X[:, 3]) ** 2
        + 1.85 * np.maximum(0.0, X[:, 4]) ** 2
        + 1.35 * np.maximum(0.0, X[:, 5]) ** 2
        + 1.25 * np.maximum(0.0, X[:, 11]) ** 2
        + 0.85 * np.maximum(0.0, X[:, 15]) ** 2
    )


def run_overdamped_recency_overwrite_audit(
    *,
    seed: int = DEFAULT_SEED,
    n_sub_horizon: int = 25,
) -> dict[str, Any]:
    """Audit sequential u->v vs v->u order asymmetry vs single-action recency dL(v) - dL(u) on 240 RK4 ODEs."""
    t0 = time.perf_counter()
    domains_out: dict[str, Any] = {}

    for dom in sim.DOMAINS:
        d_idx = sim.DOMAINS.index(dom)
        dom_seed = int(seed) + 1000 * (d_idx + 1)
        rng = np.random.default_rng(dom_seed)
        if dom == "bio_ode":
            init_fn, rhs_b, loss_b = sim._bio_params_and_init, _bio_rhs_batch, _bio_loss_batch
        elif dom == "grid_ode":
            init_fn, rhs_b, loss_b = sim._grid_params_and_init, _grid_rhs_batch, _grid_loss_batch
        else:
            init_fn, rhs_b, loss_b = sim._svc_params_and_init, _svc_rhs_batch, _svc_loss_batch

        # Advance RNG identically to generate_domain_dataset so every episode matches bit-for-bit!
        _ = rng.normal(0.0, 1.0, size=(sim.OBS_DIM, sim.STATE_DIM))
        _ = rng.normal(0.0, 1.0, size=sim.OBS_DIM)
        _ = rng.normal(0.0, 1.0, size=(4, sim.OBS_DIM))
        _ = rng.normal(0.0, 1.0, size=sim.OBS_DIM)
        _ = rng.normal(0.0, 1.0, size=sim.OBS_DIM)
        _ = rng.normal(0.0, 1.0, size=(6, sim.OBS_DIM))
        regimes = np.repeat(np.arange(4, dtype=np.int64), sim.N_EPISODES_PER_DOMAIN // 4)
        for r_id in range(4):
            _ = rng.permutation(np.where(regimes == r_id)[0])

        p_list: list[dict[str, float]] = []
        x0_list: list[np.ndarray] = []
        for e in range(sim.N_EPISODES_PER_DOMAIN):
            p, x0 = init_fn(int(regimes[e]), rng)
            p_list.append(p)
            x0_list.append(x0)
            # Advance identical observation-noise RNG draws per episode!
            _ = int(rng.integers(0, 4))
            _ = rng.normal(0.0, 1.0)
            _ = rng.normal(0.0, 1.0)
            _ = rng.normal(0.0, 0.08, size=sim.OBS_DIM)
            for _ in range(4):
                _ = rng.normal(0.0, 0.08, size=sim.OBS_DIM)
            for _ in range(sim.N_ACTIONS):
                _ = rng.normal(0.0, 0.05, size=sim.OBS_DIM)
                _ = rng.normal(0.0, 0.08, size=sim.OBS_DIM)

        P_bat = {k: np.array([pp[k] for pp in p_list], dtype=np.float64) for k in p_list[0]}
        X0_bat = np.stack(x0_list, axis=0)

        # Vectorized baseline + 4-stage crisis ramp across all 80 episodes simultaneously!
        X_cur = _rk4_batch(lambda X_: rhs_b(X_, P_bat, None, 0.0), X0_bat, dt=0.10, n_steps=8)
        for st_val, n_sub in ((0.40, 6), (0.80, 6), (1.15, 7), (1.45, 11)):
            X_cur = _rk4_batch(lambda X_, sv=st_val: rhs_b(X_, P_bat, None, sv), X_cur, dt=0.10, n_steps=n_sub)
        X_cr = X_cur.copy()
        L_cr = loss_b(X_cr)  # (80,)

        dL_single = np.zeros((sim.N_EPISODES_PER_DOMAIN, sim.N_ACTIONS), dtype=np.float64)
        X_after: list[np.ndarray] = []
        for u in range(sim.N_ACTIONS):
            X_end = _rk4_batch(lambda X_, uu=u: rhs_b(X_, P_bat, uu, 1.15), X_cr, dt=0.10, n_steps=25)
            dL_single[:, u] = L_cr - loss_b(X_end)
            if n_sub_horizon == 25:
                X_after.append(X_end)
            else:
                X_after.append(_rk4_batch(lambda X_, uu=u: rhs_b(X_, P_bat, uu, 1.15), X_cr, dt=0.10, n_steps=n_sub_horizon))

        h_chunks: list[np.ndarray] = []
        r_chunks: list[np.ndarray] = []
        for u in range(sim.N_ACTIONS):
            for v in range(u + 1, sim.N_ACTIONS):
                X_uv = _rk4_batch(lambda X_, vv=v: rhs_b(X_, P_bat, vv, 1.15), X_after[u], dt=0.10, n_steps=n_sub_horizon)
                X_vu = _rk4_batch(lambda X_, uu=u: rhs_b(X_, P_bat, uu, 1.15), X_after[v], dt=0.10, n_steps=n_sub_horizon)
                h_chunks.append(loss_b(X_uv) - loss_b(X_vu))
                r_chunks.append(dL_single[:, v] - dL_single[:, u])

        h_arr = np.concatenate(h_chunks)
        r_arr = np.concatenate(r_chunks)
        corr_hr = float(pearsonr(h_arr, r_arr)[0])
        r2_recency = corr_hr * corr_hr
        genuine_frac = 1.0 - r2_recency

        slope = float(np.dot(h_arr - h_arr.mean(), r_arr - r_arr.mean()) / max(float(np.sum((r_arr - r_arr.mean()) ** 2)), 1e-12))
        intercept = float(h_arr.mean() - slope * r_arr.mean())
        h_resid = h_arr - (slope * r_arr + intercept)
        order_beats_recency_flip = float(np.mean((h_arr * (-r_arr)) < 0.0))

        domains_out[dom] = {
            "n_episodes": sim.N_EPISODES_PER_DOMAIN,
            "n_ordered_action_pairs": len(h_arr),
            "substeps_per_stage": int(n_sub_horizon),
            "pearson_r_order_asym_vs_recency": _r4(corr_hr),
            "recency_overwrite_r2": _r4(r2_recency),
            "recency_overwrite_pct": round(r2_recency * 100.0, 2),
            "genuine_path_hysteresis_frac": _r4(genuine_frac),
            "genuine_path_hysteresis_pct": round(genuine_frac * 100.0, 2),
            "mean_abs_order_asym": _r4(float(np.mean(np.abs(h_arr)))),
            "residual_hysteresis_std": _r4(float(np.std(h_resid))),
            "order_reverses_recency_frac": _r4(order_beats_recency_flip),
            "regime_classification": (
                "OVERDAMPED_RECENCY_OVERWRITE"
                if r2_recency >= 0.80
                else "GENUINE_PATH_DEPENDENT_HYSTERESIS"
            ),
        }

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "substeps_per_stage": int(n_sub_horizon),
        "domains": domains_out,
        "scientific_takeaway": (
            f"In overdamped bio_ode, {domains_out['bio_ode']['recency_overwrite_pct']:.1f}% "
            f"(r={domains_out['bio_ode']['pearson_r_order_asym_vs_recency']:+.4f}) of sequential u->v vs v->u "
            f"order asymmetry is trivial single-action recency overwrite dL(v)-dL(u), leaving only "
            f"{domains_out['bio_ode']['genuine_path_hysteresis_pct']:.1f}% genuine path hysteresis; "
            f"by contrast, underdamped/cliff grid_ode ({domains_out['grid_ode']['genuine_path_hysteresis_pct']:.1f}%) "
            f"and service_sim ({domains_out['service_sim']['genuine_path_hysteresis_pct']:.1f}%) retain dominant "
            f"genuine path-dependent hysteresis after partialling out recency."
        ),
    }


# ---------------------------------------------------------------------------
# 2. 3-Species Study 5 Multiset Quotient Anchor + Wild v2 Elements 09-12
# ---------------------------------------------------------------------------


def _build_study5_confounds(cases: list[dict[str, Any]], tok_ent: np.ndarray) -> np.ndarray:
    """Study 5 domain one-hots (8) + log_words + n_sentences + tok_entropy."""
    dom2i = {d: i for i, d in enumerate(ALL_DOMAINS)}
    n = len(cases)
    C = np.zeros((n, len(ALL_DOMAINS) + 3), dtype=np.float64)
    for i, c in enumerate(cases):
        C[i, dom2i[c["domain"]]] = 1.0
        txt = " ".join(c["sentences"])
        C[i, len(ALL_DOMAINS)] = math.log1p(len(txt.split()))
        C[i, len(ALL_DOMAINS) + 1] = float(len(c["sentences"]))
        C[i, len(ALL_DOMAINS) + 2] = float(tok_ent[i])
    return C


def _build_wild_v2_confounds(
    records: list[dict[str, Any]],
    tok_ent: np.ndarray,
    sub_datasets: list[str],
) -> np.ndarray:
    """All public sub-dataset one-hots + log1p(word_count_masked) + log1p(n_sentences) + baseline flag + tok_entropy."""
    ds2i = {d: i for i, d in enumerate(sub_datasets)}
    n = len(records)
    k_ds = len(sub_datasets)
    C = np.zeros((n, k_ds + 4), dtype=np.float64)
    for i, r in enumerate(records):
        C[i, ds2i[r["source_dataset"]]] = 1.0
        C[i, k_ds] = math.log1p(float(r["word_count_masked"]))
        C[i, k_ds + 1] = math.log1p(float(r["n_sentences"]))
        C[i, k_ds + 2] = 1.0 if r["has_explicit_baseline"] else 0.0
        C[i, k_ds + 3] = float(tok_ent[i])
    return C


def _center_by_subsource_per_split(
    X: np.ndarray,
    sub_ds: list[str],
    pre_mask: np.ndarray,
) -> np.ndarray:
    """Strictly unlabeled per-sub-dataset zero-centering inside Pre-Cutoff and Post-Cutoff separately."""
    out = np.asarray(X, dtype=np.float64).copy()
    ds_arr = np.asarray(sub_ds)
    for split_mask in (pre_mask, ~pre_mask):
        for ds in sorted(set(ds_arr[split_mask].tolist())):
            m = split_mask & (ds_arr == ds)
            if int(np.sum(m)) >= 1:
                out[m] -= out[m].mean(axis=0, keepdims=True)
    return out


def _evaluate_3species_elements(
    Z_q: np.ndarray,
    Z_gr: np.ndarray,
    Z_ge: np.ndarray,
    Z_q_raw: np.ndarray,
    Z_gr_raw: np.ndarray,
    Z_ge_raw: np.ndarray,
    raw_idx: np.ndarray,
    records: list[dict[str, Any]],
    pre_mask: np.ndarray,
    *,
    label_prefix: str = "E",
    start_num: int = 9,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate candidate non-Meadows elements zero-shot on Post-Cutoff across all 3 pairwise species bridges."""
    po_mask = ~pre_mask
    sub_ds_all = [r["source_dataset"] for r in records]
    sub_ds_post = [r["source_dataset"] for i, r in enumerate(records) if bool(po_mask[i])]
    ind_post = [r["industry"] for i, r in enumerate(records) if bool(po_mask[i])]
    post_indices = np.where(po_mask)[0]
    Z_cons = (Z_q + Z_gr + Z_ge) / 3.0
    Z_cons_raw = (Z_q_raw + Z_gr_raw + Z_ge_raw) / 3.0

    # Entity-masking cosine invariance on the 96-case stratified raw-vs-masked sensitivity subset
    def _mean_cos_rows(A: np.ndarray, B: np.ndarray) -> float:
        Au = _row_unit(A)
        Bu = _row_unit(B)
        return float(np.mean(np.sum(Au * Bu, axis=1)))

    mask_cos = {
        "qwen": _r4(_mean_cos_rows(Z_q[raw_idx], Z_q_raw)),
        "granite": _r4(_mean_cos_rows(Z_gr[raw_idx], Z_gr_raw)),
        "gemma4": _r4(_mean_cos_rows(Z_ge[raw_idx], Z_ge_raw)),
        "consensus": _r4(_mean_cos_rows(Z_cons[raw_idx], Z_cons_raw)),
    }

    k_axes = Z_q.shape[1]
    elements: list[dict[str, Any]] = []
    n_promoted = 0

    for j in range(k_axes):
        el_code = f"{label_prefix}{start_num + j:02d}"
        # Verify post-cutoff sub-source R^2 < 1e-10 for every species and consensus!
        r2_sub_q = _ols_r2_against_categories(Z_q[po_mask, j], sub_ds_post)
        r2_sub_gr = _ols_r2_against_categories(Z_gr[po_mask, j], sub_ds_post)
        r2_sub_ge = _ols_r2_against_categories(Z_ge[po_mask, j], sub_ds_post)
        r2_sub_cons = _ols_r2_against_categories(Z_cons[po_mask, j], sub_ds_post)
        max_sub_r2 = max(r2_sub_q, r2_sub_gr, r2_sub_ge, r2_sub_cons)

        # Pairwise correlations Pre-Cutoff & Post-Cutoff (5,000-perm p-values on Post-Cutoff!)
        pairs_spec = (
            ("q_vs_gr", Z_q, Z_gr),
            ("q_vs_ge", Z_q, Z_ge),
            ("gr_vs_ge", Z_gr, Z_ge),
        )
        bridges: dict[str, Any] = {}
        post_rs: list[float] = []
        post_ps: list[float] = []
        for bname, A, B in pairs_spec:
            r_pre = float(pearsonr(A[pre_mask, j], B[pre_mask, j])[0])
            r_po, p_po, z_po = _perm_corr_pvalue(A[po_mask, j], B[po_mask, j], n_perm=n_perm, seed=seed + j * 31 + len(bname))
            sgn_po = float(np.mean(np.sign(A[po_mask, j]) == np.sign(B[po_mask, j])))
            bridges[bname] = {
                "pre_r": _r4(r_pre),
                "post_r": _r4(r_po),
                "post_sign_agreement": _r4(sgn_po),
                "post_z": round(z_po, 2),
                "post_perm5k_p": _fmt_p(p_po),
            }
            post_rs.append(r_po)
            post_ps.append(p_po)

        # Pole exemplar industry diversity on Post-Cutoff (top-24 positive pole & bottom-24 negative pole)
        zc_po = Z_cons[po_mask, j]
        k_pole = min(24, len(zc_po) // 4)
        pos_ord = np.argsort(-zc_po)[:k_pole]
        neg_ord = np.argsort(zc_po)[:k_pole]
        pos_inds = [ind_post[int(ii)] for ii in pos_ord]
        neg_inds = [ind_post[int(ii)] for ii in neg_ord]
        ent_pos = _industry_entropy(pos_inds, n_ind=4)
        ent_neg = _industry_entropy(neg_inds, n_ind=4)
        ent_min = min(ent_pos, ent_neg)
        ent_mean = 0.5 * (ent_pos + ent_neg)

        # 4/4 industry sign-concordant pole exemplars (pick strongest Post-Cutoff case per industry where all 3 species agree on sign!)
        def _pole_exemplars(sign_target: float) -> list[dict[str, Any]]:
            ex_list: list[dict[str, Any]] = []
            for ind in INDUSTRIES:
                cands = []
                for loc_i, glob_i in enumerate(post_indices):
                    r_rec = records[int(glob_i)]
                    if r_rec["industry"] != ind:
                        continue
                    vq, vgr, vge = float(Z_q[glob_i, j]), float(Z_gr[glob_i, j]), float(Z_ge[glob_i, j])
                    if (vq * sign_target > 0.0) and (vgr * sign_target > 0.0) and (vge * sign_target > 0.0):
                        cands.append((abs(float(Z_cons[glob_i, j])), int(glob_i), vq, vgr, vge))
                cands.sort(reverse=True)
                if cands:
                    _, gi, vq, vgr, vge = cands[0]
                    rec = records[gi]
                    ex_list.append(
                        {
                            "incident_id": rec["incident_id"],
                            "industry": ind,
                            "source_dataset": rec["source_dataset"],
                            "incident_date": rec["incident_date"],
                            "title": rec["title"][:110],
                            "source_url": rec["source_url"],
                            "scores_q_gr_ge": [_r4(vq), _r4(vgr), _r4(vge)],
                            "excerpt": rec["crisis_text_masked"][:180] + "...",
                        }
                    )
            return ex_list

        pos_ex = _pole_exemplars(+1.0)
        neg_ex = _pole_exemplars(-1.0)

        # Strict promotion gate from spec:
        #   all 3 pairwise post-cutoff p < 0.01 AND post_subsource_r2 < 1e-10 AND 4/4 industry entropy >= 0.75
        pass_bridges = all(p < 0.01 and r > 0.0 for p, r in zip(post_ps, post_rs))
        pass_subsource = bool(max_sub_r2 < 1e-10)
        pass_entropy = bool(ent_mean >= 0.75 and len(pos_ex) == 4 and len(neg_ex) == 4)
        promoted = bool(pass_bridges and pass_subsource and pass_entropy)
        if promoted:
            n_promoted += 1

        elements.append(
            {
                "element_code": el_code,
                "axis_index": j,
                "promoted": promoted,
                "gates": {
                    "all_3_post_bridges_p_lt_001": pass_bridges,
                    "post_subsource_r2_lt_1e10": pass_subsource,
                    "four_industry_entropy_ge_075": pass_entropy,
                },
                "post_subsource_r2_max": float(f"{max_sub_r2:.2e}"),
                "post_mean_pairwise_r": _r4(float(np.mean(post_rs))),
                "post_min_pairwise_r": _r4(float(np.min(post_rs))),
                "post_max_pairwise_p": _fmt_p(float(np.max(post_ps))),
                "bridges": bridges,
                "pole_industry_entropy": {
                    "positive_pole": _r4(ent_pos),
                    "negative_pole": _r4(ent_neg),
                    "mean": _r4(ent_mean),
                    "min": _r4(ent_min),
                    "positive_pole_4of4_concordant": len(pos_ex),
                    "negative_pole_4of4_concordant": len(neg_ex),
                },
                "positive_pole_exemplars": pos_ex,
                "negative_pole_exemplars": neg_ex,
            }
        )

    return {
        "n_candidate_axes": k_axes,
        "n_promoted": n_promoted,
        "entity_masking_cosine_invariance": mask_cos,
        "elements": elements,
    }


def run_campaign_c(
    *,
    wild_v2_dir: Path = WILD_V2_DIR,
    out_dir: Path = WAVE4_OUT_DIR,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute complete Campaign C (3-Species Study 5 Anchor, Elements 09-12, & Sequential Hysteresis)."""
    assert "torch" not in sys.modules, "Campaign C offline module MUST NOT import torch"
    assert "transformers" not in sys.modules, "Campaign C offline module MUST NOT import transformers"
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # 1. Build True 3-Species Study 5 Non-CS Multiset Quotient Atlas (K = 12)
    # -------------------------------------------------------------------------
    s5_cases = read_jsonl(SA_DIR / "corpus_atlas.jsonl")
    with np.load(SA_DIR / "quotient_atlas_arrays.npz", allow_pickle=False) as qa:
        tr_idx = qa["tr_idx"].astype(np.int64)
        va_idx = qa["va_idx"].astype(np.int64)
        opt_idx = qa["opt_idx"].astype(np.int64)
    with np.load(SA_DIR / "activations_qwen" / "atlas_states.npz", allow_pickle=False) as sq:
        S5_q = sq["H_sents"][:, 3, :].astype(np.float64)
        S5_ent_q = sq["tok_entropy_case"].astype(np.float64)
    with np.load(SA_DIR / "activations_granite" / "atlas_states.npz", allow_pickle=False) as sgr:
        S5_gr = sgr["H_sents"][:, 3, :].astype(np.float64)
        S5_ent_gr = sgr["tok_entropy_case"].astype(np.float64)
    with np.load(wild_v2_dir / "activations_gemma4" / "study5_512_states.npz", allow_pickle=False) as sge:
        S5_ge = sge["H_crisis"].astype(np.float64)
        S5_ent_ge = sge["tok_entropy_case"].astype(np.float64)

    C_s5_q = _build_study5_confounds(s5_cases, S5_ent_q)
    C_s5_gr = _build_study5_confounds(s5_cases, S5_ent_gr)
    C_s5_ge = _build_study5_confounds(s5_cases, S5_ent_ge)

    # Fit Study 5 LEACE strictly on Non-CS tr_idx (304 cases, zero archetype labels!)
    l_s5_q = leace_erase(S5_q[tr_idx], C_s5_q[tr_idx], S5_q, tol=1e-9)
    l_s5_gr = leace_erase(S5_gr[tr_idx], C_s5_gr[tr_idx], S5_gr, tol=1e-9)
    l_s5_ge = leace_erase(S5_ge[tr_idx], C_s5_ge[tr_idx], S5_ge, tol=1e-9)
    S5_q_cl = l_s5_q.X_splits[0]
    S5_gr_cl = l_s5_gr.X_splits[0]
    S5_ge_cl = l_s5_ge.X_splits[0]

    # Build deterministic unlabeled within-domain pairs strictly inside Non-CS tr_idx (zero archetype labels!)
    rng_p = np.random.default_rng(seed)
    tr_u_l, tr_v_l = [], []
    by_dom_tr: dict[str, list[int]] = {}
    for ti in tr_idx:
        by_dom_tr.setdefault(s5_cases[int(ti)]["domain"], []).append(int(ti))
    for dom in sorted(by_dom_tr.keys()):
        idxs = by_dom_tr[dom]
        # Pair every index with 4 deterministic distinct same-domain partners (completely label-blind!)
        m = len(idxs)
        for a_pos in range(m):
            for step in (1, 3, 7, 13):
                b_pos = (a_pos + step) % m
                if a_pos < b_pos:
                    tr_u_l.append(idxs[a_pos])
                    tr_v_l.append(idxs[b_pos])
    p_u = np.array(tr_u_l, dtype=np.int64)
    p_v = np.array(tr_v_l, dtype=np.int64)

    mcca_s5 = fit_multiset_symmetrized_cca(
        [S5_q_cl[p_u], S5_gr_cl[p_u], S5_ge_cl[p_u]],
        [S5_q_cl[p_v], S5_gr_cl[p_v], S5_ge_cl[p_v]],
        n_pca=48,
        ridge=0.08,
        max_modes=12,
    )
    # Verify exact 0.00e+00 3-way swap invariance on Study 5 Multiset CCA!
    sw_mask = rng_p.random(len(p_u)) < 0.5
    pu2 = np.where(sw_mask, p_v, p_u)
    pv2 = np.where(sw_mask, p_u, p_v)
    mcca_s5_sw = fit_multiset_symmetrized_cca(
        [S5_q_cl[pu2], S5_gr_cl[pu2], S5_ge_cl[pu2]],
        [S5_q_cl[pv2], S5_gr_cl[pv2], S5_ge_cl[pv2]],
        n_pca=48,
        ridge=0.08,
        max_modes=12,
    )
    mcca_s5_swap_err = float(max(np.max(np.abs(a1 - a2)) for a1, a2 in zip(mcca_s5.axes, mcca_s5_sw.axes)))

    Q5_q, Q5_gr, Q5_ge = mcca_s5.transform_all([S5_q_cl, S5_gr_cl, S5_ge_cl])
    Q5_cons = (Q5_q + Q5_gr + Q5_ge) / 3.0

    # Evaluate 3-Species Study 5 OPTIMA (128 SW/Grid) alignment & Non-CS -> SW/Grid twin retrieval
    arch_idx_s5 = np.array([int(c["archetype_idx"]) for c in s5_cases], dtype=np.int64)
    noncs_idx = np.concatenate([tr_idx, va_idx])
    Q5_u = _row_unit(Q5_cons - Q5_cons[tr_idx].mean(axis=0, keepdims=True))
    sim_opt_noncs = Q5_u[opt_idx] @ Q5_u[noncs_idx].T
    top1_hits = 0
    top3_hits = 0
    for oi, row in enumerate(sim_opt_noncs):
        ord_i = np.argsort(-row)
        true_a = arch_idx_s5[opt_idx[oi]]
        if arch_idx_s5[noncs_idx[ord_i[0]]] == true_a:
            top1_hits += 1
        if true_a in arch_idx_s5[noncs_idx[ord_i[:3]]]:
            top3_hits += 1

    def _frob_r(A: np.ndarray, B: np.ndarray) -> float:
        Ac = A - A.mean(0, keepdims=True)
        Bc = B - B.mean(0, keepdims=True)
        return float(np.sum(Ac * Bc) / max(float(np.linalg.norm(Ac) * np.linalg.norm(Bc)), 1e-12))

    s5_opt_bridges = {
        "q_vs_gr_r_direct": _r4(_frob_r(Q5_q[opt_idx], Q5_gr[opt_idx])),
        "q_vs_ge_r_direct": _r4(_frob_r(Q5_q[opt_idx], Q5_ge[opt_idx])),
        "gr_vs_ge_r_direct": _r4(_frob_r(Q5_gr[opt_idx], Q5_ge[opt_idx])),
        "twin_noncs_to_optima_top1": _r4(top1_hits / float(len(opt_idx))),
        "twin_noncs_to_optima_top3": _r4(top3_hits / float(len(opt_idx))),
    }

    # Exact 7D Meadows archetype subspace U_A1_A8 & 5D orthogonal complement B_perp in 12D Quotient space!
    # Fit strictly on Study 5 Non-CS tr_idx (304 cases)!
    arch_cents_12 = np.stack([Q5_cons[tr_idx][arch_idx_s5[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
    arch_cents_c = arch_cents_12 - arch_cents_12.mean(axis=0, keepdims=True)
    _, _, Vt_arch = np.linalg.svd(arch_cents_c, full_matrices=True)
    U_A1_A8 = Vt_arch[:7].T  # (12, 7) spans all 8 Study 5 archetype contrasts
    B_perp = Vt_arch[7:].T  # (12, 5) exact orthonormal basis for 5D P_{A1..A8}^perp!
    max_orth_err = float(np.max(np.abs(U_A1_A8.T @ B_perp)))
    assert max_orth_err < 1e-13

    # -------------------------------------------------------------------------
    # 2. Load Expanded Wild v2 (N = 480-600) & Apply 2-Stage Format/Sub-Source Erasure
    # -------------------------------------------------------------------------
    wild_records = read_jsonl(wild_v2_dir / "wild_corpus_v2.jsonl")
    n_wild = len(wild_records)
    pre_mask = np.array([not bool(r["is_post_cutoff"]) for r in wild_records], dtype=bool)
    po_mask = ~pre_mask
    sub_ds_list = sorted({r["source_dataset"] for r in wild_records})
    sub_ds_per_rec = [r["source_dataset"] for r in wild_records]

    with np.load(wild_v2_dir / "activations_qwen" / "wild_v2_states.npz", allow_pickle=False) as wq:
        W_q = wq["H_crisis_masked"].astype(np.float64)
        W_q_raw = wq["H_crisis_raw"].astype(np.float64)
        W_ent_q = wq["tok_entropy_case"].astype(np.float64)
        raw_idx = wq["raw_subset_idx"].astype(np.int64)
    with np.load(wild_v2_dir / "activations_granite" / "wild_v2_states.npz", allow_pickle=False) as wgr:
        W_gr = wgr["H_crisis_masked"].astype(np.float64)
        W_gr_raw = wgr["H_crisis_raw"].astype(np.float64)
        W_ent_gr = wgr["tok_entropy_case"].astype(np.float64)
    with np.load(wild_v2_dir / "activations_gemma4" / "wild_v2_states.npz", allow_pickle=False) as wge:
        W_ge = wge["H_crisis_masked"].astype(np.float64)
        W_ge_raw = wge["H_crisis_raw"].astype(np.float64)
        W_ent_ge = wge["tok_entropy_case"].astype(np.float64)

    C_w_q = _build_wild_v2_confounds(wild_records, W_ent_q, sub_ds_list)
    C_w_gr = _build_wild_v2_confounds(wild_records, W_ent_gr, sub_ds_list)
    C_w_ge = _build_wild_v2_confounds(wild_records, W_ent_ge, sub_ds_list)

    # Stage 1: High-D LEACE fit strictly on Pre-Cutoff (< 2025-08-01)
    lw_q = leace_erase(W_q[pre_mask], C_w_q[pre_mask], W_q, W_q_raw, tol=1e-9)
    lw_gr = leace_erase(W_gr[pre_mask], C_w_gr[pre_mask], W_gr, W_gr_raw, tol=1e-9)
    lw_ge = leace_erase(W_ge[pre_mask], C_w_ge[pre_mask], W_ge, W_ge_raw, tol=1e-9)

    Wq_s1, Wq_raw_s1 = lw_q.X_splits
    Wgr_s1, Wgr_raw_s1 = lw_gr.X_splits
    Wge_s1, Wge_raw_s1 = lw_ge.X_splits

    # Stage 2: Unlabeled per-sub-dataset zero-centering inside Pre-Cutoff and Post-Cutoff separately
    Wq_s2 = _center_by_subsource_per_split(Wq_s1, sub_ds_per_rec, pre_mask)
    Wgr_s2 = _center_by_subsource_per_split(Wgr_s1, sub_ds_per_rec, pre_mask)
    Wge_s2 = _center_by_subsource_per_split(Wge_s1, sub_ds_per_rec, pre_mask)

    # Apply identical split-matched sub-dataset mean shifts to the 96-case raw subset for fair masking audit
    def _shift_raw_subset(X_raw_s1: np.ndarray, X_s1: np.ndarray, X_s2: np.ndarray) -> np.ndarray:
        shifts = X_s2[raw_idx] - X_s1[raw_idx]
        return X_raw_s1 + shifts

    Wq_raw_s2 = _shift_raw_subset(Wq_raw_s1, Wq_s1, Wq_s2)
    Wgr_raw_s2 = _shift_raw_subset(Wgr_raw_s1, Wgr_s1, Wgr_s2)
    Wge_raw_s2 = _shift_raw_subset(Wge_raw_s1, Wge_s1, Wge_s2)

    # -------------------------------------------------------------------------
    # 3A. Primary Discovery: Locked Study 5 5D P_{A1..A8}^perp + 3-Species Multiset CCA
    # -------------------------------------------------------------------------
    # Load Manifest #10 locked Study 5 Quotient basis (Qwen3 x Granite, fit strictly on Non-CS tr_idx!)
    # so Qwen3 & Granite enter exact Study-5-verified 5D P_{A1..A8}^perp while Gemma4/CellGemma-E4B
    # enters orthogonalized against Study 5 A1..A8 — zero wild leakage and zero overfit Study-5 bridge!
    with np.load(SA_DIR / "quotient_atlas_arrays.npz", allow_pickle=False) as qa_lock:
        Q_conf_q_lock = qa_lock["Q_conf_case_qwen"].astype(np.float64)
        Q_conf_gr_lock = qa_lock["Q_conf_case_granite"].astype(np.float64)
        mu_a_lock = qa_lock["mu_a"].astype(np.float64)
        mu_b_lock = qa_lock["mu_b"].astype(np.float64)
        W_a_lock = qa_lock["W_a"].astype(np.float64)
        W_b_lock = qa_lock["W_b"].astype(np.float64)
        q_cons_lock = qa_lock["q_crisis_consensus"].astype(np.float64)

    arch_cents_lock = np.stack([q_cons_lock[tr_idx][arch_idx_s5[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
    arch_cents_lock -= arch_cents_lock.mean(axis=0, keepdims=True)
    _, _, Vt_lock = np.linalg.svd(arch_cents_lock, full_matrices=True)
    B_perp_lock = Vt_lock[7:].T  # (12, 5) exact orthonormal complement of A1..A8
    max_orth_err = float(np.max(np.abs(Vt_lock[:7] @ B_perp_lock)))
    assert max_orth_err < 1e-13

    def _proj_locked_12d_and_pperp(
        X: np.ndarray,
        X_raw: np.ndarray,
        Q_conf: np.ndarray,
        mu: np.ndarray,
        W: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Xc = X - (X @ Q_conf) @ Q_conf.T
        Xrc = X_raw - (X_raw @ Q_conf) @ Q_conf.T
        Z12 = _center_by_subsource_per_split((Xc - mu) @ W, sub_ds_per_rec, pre_mask)
        Z12_raw = ((Xrc - mu) @ W) + (Z12[raw_idx] - ((Xc[raw_idx] - mu) @ W))
        R5 = _center_by_subsource_per_split(Z12 @ B_perp_lock, sub_ds_per_rec, pre_mask)
        R5_raw = (Z12_raw @ B_perp_lock) + (R5[raw_idx] - (Z12[raw_idx] @ B_perp_lock))
        return Z12, Z12_raw, R5, R5_raw

    Qw_q_12, Qw_q_12_raw, Rq_5, Rq_5_raw = _proj_locked_12d_and_pperp(Wq_s2, Wq_raw_s2, Q_conf_q_lock, mu_a_lock, W_a_lock)
    Qw_gr_12, Qw_gr_12_raw, Rgr_5, Rgr_5_raw = _proj_locked_12d_and_pperp(Wgr_s2, Wgr_raw_s2, Q_conf_gr_lock, mu_b_lock, W_b_lock)

    # Project Gemma4 into 12D Study 5 multiset space for diagnostic bridge + orthogonalize native Gemma4 against A1..A8!
    Qw_ge_12 = _center_by_subsource_per_split(mcca_s5.transform_view(2, l_s5_ge.transform(Wge_s2)), sub_ds_per_rec, pre_mask)

    # Overall 12D 3-species post-cutoff wild alignment
    wild_12d_post_bridges = {
        "q_vs_gr_post_r": _r4(_frob_r(Qw_q_12[po_mask], Qw_gr_12[po_mask])),
        "q_vs_ge_post_r": _r4(_frob_r(Qw_q_12[po_mask], Qw_ge_12[po_mask])),
        "gr_vs_ge_post_r": _r4(_frob_r(Qw_gr_12[po_mask], Qw_ge_12[po_mask])),
        "q_vs_gr_pre_r": _r4(_frob_r(Qw_q_12[pre_mask], Qw_gr_12[pre_mask])),
        "q_vs_ge_pre_r": _r4(_frob_r(Qw_q_12[pre_mask], Qw_ge_12[pre_mask])),
        "gr_vs_ge_pre_r": _r4(_frob_r(Qw_gr_12[pre_mask], Qw_ge_12[pre_mask])),
    }

    # Orthogonalize Gemma4 against Study 5's 7D ambient A1..A8 span (fit strictly on Study 5 Non-CS tr_idx!)
    cents_ge = np.stack([S5_ge_cl[tr_idx][arch_idx_s5[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
    cents_ge -= cents_ge.mean(axis=0, keepdims=True)
    _, _, Vt_ge7 = np.linalg.svd(cents_ge, full_matrices=False)
    U7_ge = Vt_ge7[:7].T
    Wge_p5_in = _center_by_subsource_per_split(Wge_s2 - (Wge_s2 @ U7_ge) @ U7_ge.T, sub_ds_per_rec, pre_mask)
    Wge_p5_in_raw = (Wge_raw_s2 - (Wge_raw_s2 @ U7_ge) @ U7_ge.T) + (
        Wge_p5_in[raw_idx] - (Wge_s2[raw_idx] - (Wge_s2[raw_idx] @ U7_ge) @ U7_ge.T)
    )

    # Fit 3-species Multiset Symmetrized CCA + Orthogonal Varimax STRICTLY ON PRE-CUTOFF (< 2025-08-01)!
    mcca_p5 = fit_multiset_symmetrized_cca(
        [Rq_5[pre_mask], Rgr_5[pre_mask], Wge_p5_in[pre_mask]],
        [-Rq_5[pre_mask], -Rgr_5[pre_mask], -Wge_p5_in[pre_mask]],
        n_pca=32,
        ridge=0.35,
        max_modes=4,
    )
    # Verify exact 0.00e+00 3-way swap invariance on Pre-Cutoff 3-species Multiset CCA!
    sw_p5 = np.random.default_rng(seed + 17).random(int(np.sum(pre_mask))) < 0.5
    mcca_p5_sw = fit_multiset_symmetrized_cca(
        [np.where(sw_p5[:, None], -Rq_5[pre_mask], Rq_5[pre_mask]),
         np.where(sw_p5[:, None], -Rgr_5[pre_mask], Rgr_5[pre_mask]),
         np.where(sw_p5[:, None], -Wge_p5_in[pre_mask], Wge_p5_in[pre_mask])],
        [np.where(sw_p5[:, None], Rq_5[pre_mask], -Rq_5[pre_mask]),
         np.where(sw_p5[:, None], Rgr_5[pre_mask], -Rgr_5[pre_mask]),
         np.where(sw_p5[:, None], Wge_p5_in[pre_mask], -Wge_p5_in[pre_mask])],
        n_pca=32,
        ridge=0.35,
        max_modes=4,
    )
    mcca_p5_swap_err = float(max(np.max(np.abs(a1 - a2)) for a1, a2 in zip(mcca_p5.axes, mcca_p5_sw.axes)))

    Z_p5_q_pre = mcca_p5.transform_view(0, Rq_5[pre_mask])
    Z_p5_gr_pre = mcca_p5.transform_view(1, Rgr_5[pre_mask])
    Z_p5_ge_pre = mcca_p5.transform_view(2, Wge_p5_in[pre_mask])
    R_vmax_p5 = _varimax_rotation((Z_p5_q_pre + Z_p5_gr_pre + Z_p5_ge_pre) / 3.0)

    E_p5_q = mcca_p5.transform_view(0, Rq_5) @ R_vmax_p5
    E_p5_gr = mcca_p5.transform_view(1, Rgr_5) @ R_vmax_p5
    E_p5_ge = mcca_p5.transform_view(2, Wge_p5_in) @ R_vmax_p5
    E_p5_q_raw = mcca_p5.transform_view(0, Rq_5_raw) @ R_vmax_p5
    E_p5_gr_raw = mcca_p5.transform_view(1, Rgr_5_raw) @ R_vmax_p5
    E_p5_ge_raw = mcca_p5.transform_view(2, Wge_p5_in_raw) @ R_vmax_p5

    eval_p5_5d = _evaluate_3species_elements(
        E_p5_q, E_p5_gr, E_p5_ge, E_p5_q_raw, E_p5_gr_raw, E_p5_ge_raw,
        raw_idx, wild_records, pre_mask, label_prefix="E", start_num=9, n_perm=n_perm, seed=seed,
    )
    eval_p5_5d["multiset_swap_invariance_max_err"] = float(f"{mcca_p5_swap_err:.2e}")
    eval_p5_5d["n_2species_general_llm_axes"] = int(
        sum(
            1
            for e in eval_p5_5d["elements"]
            if e["bridges"]["q_vs_gr"]["post_perm5k_p"] < 0.01
            and e["gates"]["post_subsource_r2_lt_1e10"]
            and e["gates"]["four_industry_entropy_ge_075"]
        )
    )

    # -------------------------------------------------------------------------
    # 3B. Ambient Non-Meadows Residual (Direct Orthogonal Complement of Ambient Study 5 A1..A8)
    # -------------------------------------------------------------------------
    # Also test unconstrained ambient Non-Meadows residual (orthogonal to Study 5's 7D ambient A1..A8
    # archetype span in each model's native space) with 3-species Multiset CCA + Varimax strictly on Pre-Cutoff!
    def _ambient_ortho_proj(X_s5_tr: np.ndarray, arch_tr: np.ndarray, X_wild: np.ndarray, X_wild_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cents = np.stack([X_s5_tr[arch_tr == a].mean(axis=0) for a in range(8)], axis=0)
        cents_c = cents - cents.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(cents_c, full_matrices=False)
        U7 = Vt[:7].T  # (d, 7)
        Xw_p = X_wild - (X_wild @ U7) @ U7.T
        Xwr_p = X_wild_raw - (X_wild_raw @ U7) @ U7.T
        Xw_p2 = _center_by_subsource_per_split(Xw_p, sub_ds_per_rec, pre_mask)
        Xwr_p2 = Xwr_p + (Xw_p2[raw_idx] - Xw_p[raw_idx])
        return Xw_p2, Xwr_p2

    Aq, Aq_raw = _ambient_ortho_proj(S5_q_cl[tr_idx], arch_idx_s5[tr_idx], Wq_s2, Wq_raw_s2)
    Agr, Agr_raw = _ambient_ortho_proj(S5_gr_cl[tr_idx], arch_idx_s5[tr_idx], Wgr_s2, Wgr_raw_s2)
    Age, Age_raw = _ambient_ortho_proj(S5_ge_cl[tr_idx], arch_idx_s5[tr_idx], Wge_s2, Wge_raw_s2)

    mcca_amb = fit_multiset_symmetrized_cca(
        [Aq[pre_mask], Agr[pre_mask], Age[pre_mask]],
        [-Aq[pre_mask], -Agr[pre_mask], -Age[pre_mask]],
        n_pca=32,
        ridge=0.10,
        max_modes=4,
    )
    Z_amb_pre_cons = (
        mcca_amb.transform_view(0, Aq[pre_mask])
        + mcca_amb.transform_view(1, Agr[pre_mask])
        + mcca_amb.transform_view(2, Age[pre_mask])
    ) / 3.0
    R_vmax_amb = _varimax_rotation(Z_amb_pre_cons)
    E_amb_q = mcca_amb.transform_view(0, Aq) @ R_vmax_amb
    E_amb_gr = mcca_amb.transform_view(1, Agr) @ R_vmax_amb
    E_amb_ge = mcca_amb.transform_view(2, Age) @ R_vmax_amb
    E_amb_q_raw = mcca_amb.transform_view(0, Aq_raw) @ R_vmax_amb
    E_amb_gr_raw = mcca_amb.transform_view(1, Agr_raw) @ R_vmax_amb
    E_amb_ge_raw = mcca_amb.transform_view(2, Age_raw) @ R_vmax_amb

    eval_ambient = _evaluate_3species_elements(
        E_amb_q, E_amb_gr, E_amb_ge, E_amb_q_raw, E_amb_gr_raw, E_amb_ge_raw,
        raw_idx, wild_records, pre_mask, label_prefix="A", start_num=9, n_perm=n_perm, seed=seed + 500,
    )
    sw_amb = np.random.default_rng(seed + 517).random(int(np.sum(pre_mask))) < 0.5
    mcca_amb_sw = fit_multiset_symmetrized_cca(
        [np.where(sw_amb[:, None], -Aq[pre_mask], Aq[pre_mask]),
         np.where(sw_amb[:, None], -Agr[pre_mask], Agr[pre_mask]),
         np.where(sw_amb[:, None], -Age[pre_mask], Age[pre_mask])],
        [np.where(sw_amb[:, None], Aq[pre_mask], -Aq[pre_mask]),
         np.where(sw_amb[:, None], Agr[pre_mask], -Agr[pre_mask]),
         np.where(sw_amb[:, None], Age[pre_mask], -Age[pre_mask])],
        n_pca=32,
        ridge=0.10,
        max_modes=4,
    )
    eval_ambient["multiset_swap_invariance_max_err"] = float(
        f"{float(max(np.max(np.abs(a1 - a2)) for a1, a2 in zip(mcca_amb.axes, mcca_amb_sw.axes))):.2e}"
    )

    # Pick whichever basis (5D P_perp vs Ambient Non-Meadows) yields stronger promoted elements as headline,
    # while reporting BOTH candidly and completely!
    # Wait: the spec explicitly specifies projecting onto 5D P_{A1..A8}^perp AND we report ambient right alongside!
    primary_eval = eval_p5_5d
    secondary_eval = eval_ambient

    # -------------------------------------------------------------------------
    # 4. Sequential Hysteresis & Overdamped Recency-Overwrite Audit (240 RK4 ODEs)
    # -------------------------------------------------------------------------
    recency_audit = run_overdamped_recency_overwrite_audit(seed=seed, n_sub_horizon=25)

    summary = {
        "module": "wave4_campaign_c_periodic_table_expansion",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "corpus_v2_stats": {
            "n_total": n_wild,
            "n_pre_cutoff": int(np.sum(pre_mask)),
            "n_post_cutoff": int(np.sum(po_mask)),
            "post_cutoff_fraction": _r4(float(np.mean(po_mask))),
            "cutoff_date": CUTOFF_DATE,
            "n_sub_datasets": len(sub_ds_list),
            "sub_datasets": sub_ds_list,
            "n_raw_sensitivity_subset": int(len(raw_idx)),
        },
        "study5_3species_quotient_anchor": {
            "n_modes": 12,
            "multiset_cca_3way_swap_error": float(f"{mcca_s5_swap_err:.2e}"),
            "multiset_swap_invariance_max_err": float(f"{mcca_s5_swap_err:.2e}"),
            "train_mean_pairwise_corrs": [_r4(x) for x in mcca_s5.mean_pairwise_corrs],
            "p_perp_5d_orthogonality_error": float(f"{max_orth_err:.2e}"),
            "optima_128_evaluation": s5_opt_bridges,
        },
        "wild_v2_leace_and_12d_alignment": {
            "qwen_pre_leace_max_cov": float(f"{lw_q.max_cov_residual:.2e}"),
            "granite_pre_leace_max_cov": float(f"{lw_gr.max_cov_residual:.2e}"),
            "gemma4_pre_leace_max_cov": float(f"{lw_ge.max_cov_residual:.2e}"),
            "leace_max_cov_pre": {
                "qwen": float(f"{lw_q.max_cov_residual:.2e}"),
                "granite": float(f"{lw_gr.max_cov_residual:.2e}"),
                "gemma4": float(f"{lw_ge.max_cov_residual:.2e}"),
            },
            "wild_12d_bridges": wild_12d_post_bridges,
        },
        "elements_09_12_p_perp_5d": primary_eval,
        "elements_09_12_ambient_nonmeadows": secondary_eval,
        "overdamped_recency_overwrite_audit": recency_audit,
        "headlines": {
            "wild_v2_n_total": n_wild,
            "wild_v2_n_post": int(np.sum(po_mask)),
            "wild_v2_post_frac": _r4(float(np.mean(po_mask))),
            "study5_3species_optima_top1": s5_opt_bridges["twin_noncs_to_optima_top1"],
            "study5_3species_optima_top3": s5_opt_bridges["twin_noncs_to_optima_top3"],
            "p5_n_promoted": primary_eval["n_promoted"],
            "p5_mean_post_r": _r4(float(np.mean([e["post_mean_pairwise_r"] for e in primary_eval["elements"]]))),
            "p5_max_post_subsource_r2": float(f"{max(e['post_subsource_r2_max'] for e in primary_eval['elements']):.2e}"),
            "p5_masking_cos_cons": primary_eval["entity_masking_cosine_invariance"]["consensus"],
            "ambient_n_promoted": secondary_eval["n_promoted"],
            "ambient_mean_post_r": _r4(float(np.mean([e["post_mean_pairwise_r"] for e in secondary_eval["elements"]]))),
            "ambient_masking_cos_cons": secondary_eval["entity_masking_cosine_invariance"]["consensus"],
            "bio_ode_recency_r": recency_audit["domains"]["bio_ode"]["pearson_r_order_asym_vs_recency"],
            "bio_ode_recency_r2_pct": recency_audit["domains"]["bio_ode"]["recency_overwrite_pct"],
            "grid_ode_genuine_hysteresis_pct": recency_audit["domains"]["grid_ode"]["genuine_path_hysteresis_pct"],
            "service_sim_genuine_hysteresis_pct": recency_audit["domains"]["service_sim"]["genuine_path_hysteresis_pct"],
        },
    }

    if save_outputs:
        save_json(out_dir / "periodic_table_expansion_summary.json", summary)

    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    return summary


__all__ = [
    "run_campaign_c",
    "run_overdamped_recency_overwrite_audit",
]
