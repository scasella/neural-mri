"""Phase 2B: Neural Trajectory Teachers, Peel-0 Deflation, 3 Cognitive Laws & 5-Step Platonic Onion-Peeling.

Strict scientific discipline:
  - All neural teachers, Peel-0 projection matrices P_surf, and Peels 1..5 block selections
    are fit STRICTLY on Discovery-Train Same-OP pairs (zero Discovery-Val, OPTIMA, or Parkinson's peeking!).
  - Evaluates the 3 Cognitive Laws across BOTH Qwen3-4B (L20) and Granite-3.1-2B (L22) with
    paired Wilcoxon tests, paired t-tests, Same-OP win-rates, and 2,000-resample bootstrap CIs.
  - Verifies exact numerical orthogonality residual < 1e-5 for Peel 0 and every Peel 1..5.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.stats import ttest_1samp, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from neural_mri.belief_kinematics import (
    load_config,
    read_json,
    read_jsonl,
    save_json,
)
from neural_mri.belief_kinematics.kinematic_grammar import (
    PEEL0_CONFOUND_NAMES,
    extract_peel0_confounds,
)
from neural_mri.belief_kinematics.platonic_bsf import (
    compute_velocities_from_states,
    get_split_trajectory_ids,
)


def paired_win_rate(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    if len(diff) == 0:
        return 0.5
    return float(np.mean(diff > 0.0) + 0.5 * np.mean(diff == 0.0))


def unpaired_auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    y = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])
    s = np.concatenate([scores_pos, scores_neg])
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, s))


def paired_stats_summary(
    vals_win: np.ndarray,
    vals_lose: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired Same-OP statistical test suite: win-rate, mean diff, Wilcoxon p, t-test p, 95% bootstrap CI."""
    a = np.asarray(vals_win, dtype=np.float64)
    b = np.asarray(vals_lose, dtype=np.float64)
    d = a - b
    n = len(d)
    wr = paired_win_rate(a, b)
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    cohen_d = mean_d / max(std_d, 1e-12)

    t_res = ttest_1samp(d, 0.0)
    t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
    p_t = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0

    nz = d[np.abs(d) > 1e-12]
    if len(nz) >= 5:
        w_res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        p_wilcox = float(w_res.pvalue)
    else:
        p_wilcox = 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_d = d[idx]
    boot_wr = np.mean(boot_d > 0.0, axis=1) + 0.5 * np.mean(boot_d == 0.0, axis=1)
    boot_md = np.mean(boot_d, axis=1)
    wr_lo, wr_hi = np.quantile(boot_wr, [0.025, 0.975])
    md_lo, md_hi = np.quantile(boot_md, [0.025, 0.975])

    return {
        "n_pairs": int(n),
        "mean_win": round(float(np.mean(a)), 5),
        "mean_lose": round(float(np.mean(b)), 5),
        "mean_diff": round(mean_d, 5),
        "mean_diff_ci95": [round(float(md_lo), 5), round(float(md_hi), 5)],
        "cohen_d": round(cohen_d, 4),
        "paired_win_rate": round(wr, 4),
        "win_rate_ci95": [round(float(wr_lo), 4), round(float(wr_hi), 4)],
        "t_stat": round(t_stat, 3),
        "p_ttest": float(p_t),
        "p_wilcoxon": float(p_wilcox),
    }


def _unit_norm_rows(X: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.clip(nrm, 1e-8, None)


def _compute_phase_velocities(
    V: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-trajectory (v_open, v_mid, v_late, v_mean) in float32."""
    N = len(offsets) - 1
    d = V.shape[1]
    v_open = np.zeros((N, d), dtype=np.float32)
    v_mid = np.zeros((N, d), dtype=np.float32)
    v_late = np.zeros((N, d), dtype=np.float32)
    v_mean = np.zeros((N, d), dtype=np.float32)

    for tid in range(N):
        s0 = int(offsets[tid])
        s1 = int(offsets[tid + 1])
        T = s1 - s0
        if T <= 0:
            continue
        vs = V[s0:s1]
        v_mean[tid] = vs.mean(axis=0)
        n_op = max(1, math.ceil(0.25 * T))
        n_lt = max(n_op, min(T - 1, math.floor(0.75 * T)))
        v_open[tid] = vs[:n_op].mean(axis=0)
        if n_lt > n_op:
            v_mid[tid] = vs[n_op:n_lt].mean(axis=0)
        else:
            v_mid[tid] = vs[max(0, T // 3) : max(1, (2 * T) // 3)].mean(axis=0)
        v_late[tid] = vs[n_lt:].mean(axis=0)
    return v_open, v_mid, v_late, v_mean


def _build_teacher_features(
    H0: np.ndarray,
    H_eval: np.ndarray,
    H_sents: np.ndarray,
    V: np.ndarray,
    offsets: np.ndarray,
) -> dict[str, np.ndarray]:
    """Construct trajectory views in ambient hidden space (raw & phase-aggregated)."""
    N = len(H0)
    d = H0.shape[1]
    H_last = np.zeros((N, d), dtype=np.float32)
    H_mean = np.zeros((N, d), dtype=np.float32)
    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        H_last[tid] = H_sents[s1 - 1].astype(np.float32)
        H_mean[tid] = H_sents[s0:s1].astype(np.float32).mean(axis=0)

    v_open, v_mid, v_late, v_mean = _compute_phase_velocities(V, offsets)
    He = H_eval.astype(np.float32)
    eval_minus_op = He - H0.astype(np.float32)

    return {
        "h_eval": He,
        "h_mean": H_mean,
        "h_last": H_last,
        "eval_minus_op": eval_minus_op,
        "he_plus_hmean": np.concatenate([He, H_mean], axis=1),
        "he_plus_v_phases": np.concatenate([He, v_open, v_mid, v_late], axis=1),
        "v_phases": np.concatenate([v_open, v_mid, v_late], axis=1),
    }


def _fit_pairwise_linear_probe(
    X_all: np.ndarray,
    train_pairs_idx: np.ndarray,
    *,
    c_grid: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0),
    pca_grid: tuple[int | None, ...] = (32, 64, 128, None),
    seed: int = 42,
) -> dict[str, Any]:
    """Fit an exact linear pairwise-ranking probe strictly via 5-fold CV on Discovery-Train pairs.

    Evaluates high-regularization Ridge (on unit-normalized pair diffs), Difference-in-Means,
    and PCA-folded L2 Logistic Regression strictly inside Discovery-Train 5-fold CV, returning
    a single exact ambient linear direction `w_ambient` so score(i) = w_ambient @ X[i].
    """
    D_tr_raw = (X_all[train_pairs_idx[:, 0]] - X_all[train_pairs_idx[:, 1]]).astype(np.float64)
    n_tr = len(D_tr_raw)
    # RMS-scale diffs for logistic regression; unit-normalize per pair for Ridge/DiffMean
    rms = float(np.sqrt(np.mean(np.sum(D_tr_raw * D_tr_raw, axis=1))) + 1e-8)
    D_tr_rms = D_tr_raw / rms
    D_tr_u = D_tr_raw / np.clip(np.linalg.norm(D_tr_raw, axis=1, keepdims=True), 1e-8, None)

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(kf.split(D_tr_raw))

    best_cv = -1.0
    best_spec: tuple[str, int | None, float] = ("ridge", None, 200.0)

    # 1. Unit-normalized Ridge (robust in D > N regime; folds cleanly to ambient linear w!)
    for alpha in (5.0, 20.0, 100.0, 500.0, 2000.0):
        fold_wrs = []
        for tr_i, va_i in folds:
            Dt = D_tr_u[tr_i]
            Dv = D_tr_raw[va_i]
            Xsym = np.vstack([Dt, -Dt])
            ysym = np.concatenate([np.ones(len(Dt)), -np.ones(len(Dt))])
            w = Ridge(alpha=alpha, fit_intercept=False).fit(Xsym, ysym).coef_
            sv = Dv @ w
            fold_wrs.append(float(np.mean(sv > 0.0) + 0.5 * np.mean(sv == 0.0)))
        cv_wr = float(np.mean(fold_wrs))
        if cv_wr > best_cv:
            best_cv = cv_wr
            best_spec = ("ridge", None, float(alpha))

    # 2. PCA-folded L2 LogisticRegression on RMS-scaled diffs
    for n_comp in pca_grid:
        for C in c_grid:
            fold_wrs = []
            for tr_i, va_i in folds:
                Dt = D_tr_rms[tr_i]
                Dv = D_tr_rms[va_i]
                if n_comp is not None and n_comp < min(Dt.shape[0] - 2, Dt.shape[1]):
                    pca = PCA(n_components=n_comp, random_state=seed)
                    Zt = pca.fit_transform(np.vstack([Dt, -Dt]))
                    Zv = pca.transform(Dv)
                else:
                    Zt = np.vstack([Dt, -Dt])
                    Zv = Dv
                yt = np.concatenate([np.ones(len(Dt)), np.zeros(len(Dt))])
                clf = LogisticRegression(C=C, fit_intercept=False, max_iter=500, random_state=seed)
                clf.fit(Zt, yt)
                sv = Zv @ clf.coef_[0]
                fold_wrs.append(float(np.mean(sv > 0.0) + 0.5 * np.mean(sv == 0.0)))
            cv_wr = float(np.mean(fold_wrs))
            if cv_wr > best_cv:
                best_cv = cv_wr
                best_spec = ("logreg", n_comp, float(C))

    kind, n_comp, param = best_spec
    if kind == "ridge":
        Xsym = np.vstack([D_tr_u, -D_tr_u])
        ysym = np.concatenate([np.ones(n_tr), -np.ones(n_tr)])
        w_ambient = Ridge(alpha=param, fit_intercept=False).fit(Xsym, ysym).coef_.astype(np.float64)
    else:
        X_sym = np.vstack([D_tr_rms, -D_tr_rms])
        y_sym = np.concatenate([np.ones(n_tr), np.zeros(n_tr)])
        if n_comp is not None and n_comp < min(D_tr_rms.shape[0] - 2, D_tr_rms.shape[1]):
            pca = PCA(n_components=n_comp, random_state=seed)
            Z_sym = pca.fit_transform(X_sym)
            clf = LogisticRegression(C=param, fit_intercept=False, max_iter=1000, random_state=seed)
            clf.fit(Z_sym, y_sym)
            w_ambient = ((clf.coef_[0] @ pca.components_) / rms).astype(np.float64)
        else:
            clf = LogisticRegression(C=param, fit_intercept=False, max_iter=1000, random_state=seed)
            clf.fit(X_sym, y_sym)
            w_ambient = (clf.coef_[0] / rms).astype(np.float64)

    scores_all = (X_all.astype(np.float64) @ w_ambient).astype(np.float64)
    return {
        "cv_win_rate": round(best_cv, 4),
        "probe_kind": kind,
        "pca_dim": n_comp,
        "C": float(param),
        "w_ambient": w_ambient,
        "scores_all": scores_all,
    }


def _fit_peel0_projector(
    X_train: np.ndarray,
    C_train: np.ndarray,
    alpha: float = 10.0,
) -> tuple[np.ndarray, float]:
    """Fit ridge directions predicting the 6 Peel-0 surface confounds & orthonormalize via QR.

    Returns (P_surf [d, k], max_annihilation_residual_on_train).
    """
    sc_c = StandardScaler()
    Cz = sc_c.fit_transform(C_train)
    Xc = X_train - X_train.mean(axis=0, keepdims=True)
    # Ridge regression Xc -> Cz gives k directions in R^d
    reg = Ridge(alpha=alpha, fit_intercept=False)
    reg.fit(Xc, Cz)
    W = reg.coef_.T.astype(np.float64)  # (d, k)
    Q, _ = np.linalg.qr(W, mode="reduced")  # (d, k), Q^T Q = I_k
    # Verify exact annihilation
    X_def = X_train.astype(np.float64) - (X_train.astype(np.float64) @ Q) @ Q.T
    resid = float(np.max(np.abs(X_def @ Q)))
    return Q.astype(np.float64), resid


def _project_out_subspace(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    Xf = X.astype(np.float64)
    out = Xf - (Xf @ Q) @ Q.T
    return out.astype(np.float32)


def _compute_judo_law1_metrics(
    H0: np.ndarray,
    H_sents: np.ndarray,
    V_std: np.ndarray,
    offsets: np.ndarray,
    train_tids: list[int],
) -> dict[str, np.ndarray]:
    """Compute Law 1 ('Judo vs. Sumo') trajectory kinematics for every trajectory i=0..N-1."""
    N = len(H0)
    H0_f = H0.astype(np.float32)
    Hs_f = H_sents.astype(np.float32)
    # Center OP stance vector strictly using Discovery-Train OP mean!
    mu_h0 = H0_f[train_tids].mean(axis=0, keepdims=True)

    cos_open = np.zeros(N, dtype=np.float64)
    cos_mid = np.zeros(N, dtype=np.float64)
    cos_late = np.zeros(N, dtype=np.float64)
    e_perp_mid = np.zeros(N, dtype=np.float64)
    e_perp_open = np.zeros(N, dtype=np.float64)
    turn_curv = np.zeros(N, dtype=np.float64)
    turn_mid_curv = np.zeros(N, dtype=np.float64)
    open_vel_align = np.zeros(N, dtype=np.float64)
    late_reint_vel = np.zeros(N, dtype=np.float64)

    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        T = s1 - s0
        u_op = H0_f[tid] - mu_h0[0]
        u_op = u_op / max(float(np.linalg.norm(u_op)), 1e-8)

        ds = Hs_f[s0:s1] - mu_h0[0][None, :]
        ds_u = ds / np.clip(np.linalg.norm(ds, axis=1, keepdims=True), 1e-8, None)

        vs = V_std[s0:s1]
        vs_u = vs / np.clip(np.linalg.norm(vs, axis=1, keepdims=True), 1e-8, None)

        n_op = max(1, math.ceil(0.25 * T))
        n_lt = max(n_op, min(T - 1, math.floor(0.75 * T)))
        mid_sl = slice(n_op, n_lt) if n_lt > n_op else slice(max(0, T // 3), max(1, (2 * T) // 3))

        # Alignment of trajectory states h_t with OP stance u_OP
        align_d = ds_u @ u_op
        cos_open[tid] = float(align_d[:n_op].mean())
        cos_mid[tid] = float(align_d[mid_sl].mean())
        cos_late[tid] = float(align_d[n_lt:].mean())

        # Velocity projection onto u_OP and orthogonal reframing energy E_perp = ||v_hat - <v_hat, u_OP> u_OP||^2
        proj_v = vs_u @ u_op  # (T,)
        e_perp_t = np.clip(1.0 - proj_v * proj_v, 0.0, 1.0)
        e_perp_open[tid] = float(e_perp_t[:n_op].mean())
        e_perp_mid[tid] = float(e_perp_t[mid_sl].mean())
        open_vel_align[tid] = float(proj_v[:n_op].mean())
        late_reint_vel[tid] = float(proj_v[n_lt:].mean())

        # Inter-sentence turning curvature theta_turn(t) = arccos(<v_hat_t, v_hat_{t-1}>)
        if T >= 2:
            dots = np.clip(np.sum(vs_u[1:] * vs_u[:-1], axis=1), -1.0, 1.0)
            angles = np.arccos(dots)
            turn_curv[tid] = float(angles.mean())
            if n_lt > n_op:
                m_lo = max(0, n_op - 1)
                m_hi = min(len(angles), n_lt - 1)
                turn_mid_curv[tid] = float(angles[m_lo:m_hi].mean()) if m_hi > m_lo else float(angles.mean())
            else:
                turn_mid_curv[tid] = float(angles.mean())

    # Standardized Judo Composite Index (calibrated strictly using Discovery-Train stats!)
    def _z(arr: np.ndarray) -> np.ndarray:
        mu = float(arr[train_tids].mean())
        sd = float(arr[train_tids].std() + 1e-12)
        return (arr - mu) / sd

    # Raw product & standardized composite
    judo_product = cos_open * e_perp_mid
    judo_composite = _z(cos_open) + _z(e_perp_mid)
    judo_full_arc = _z(cos_open) + _z(e_perp_mid) - _z(turn_curv)

    return {
        "cos_alpha_open": cos_open,
        "cos_alpha_mid": cos_mid,
        "cos_alpha_late": cos_late,
        "e_perp_open": e_perp_open,
        "e_perp_mid": e_perp_mid,
        "open_vel_align": open_vel_align,
        "late_reint_vel": late_reint_vel,
        "turn_curvature": turn_curv,
        "turn_mid_curvature": turn_mid_curv,
        "judo_product": judo_product,
        "judo_composite": judo_composite,
        "judo_full_arc": judo_full_arc,
    }


def _compute_crux_law2_metrics(
    V_def: np.ndarray,
    offsets: np.ndarray,
    D: np.ndarray,
    b_dec: np.ndarray,
    platonic_block_ids: list[int],
) -> dict[str, np.ndarray]:
    """Compute Law 2 (Focused Platonic Crux Concentration vs. Shotgun Dilution) metrics."""
    N = len(offsets) - 1
    P = len(platonic_block_ids)
    D_sub = D[platonic_block_ids]  # (P, d, 4)
    d = D.shape[1]
    D_mat = D_sub.transpose(0, 2, 1).reshape(P * 4, d).T  # (d, P*4)

    # Dense 4D projections onto Platonic velocity blocks
    N_sent = len(V_def)
    Z = np.empty((N_sent, P, 4), dtype=np.float32)
    for s0 in range(0, N_sent, 2048):
        s1 = min(N_sent, s0 + 2048)
        xc = V_def[s0:s1] - b_dec[None, :]
        Z[s0:s1] = (xc @ D_mat).reshape(s1 - s0, P, 4)

    dir_coherence = np.zeros(N, dtype=np.float64)
    hhi_conc = np.zeros(N, dtype=np.float64)
    top3_energy_share = np.zeros(N, dtype=np.float64)
    inv_part_ratio = np.zeros(N, dtype=np.float64)
    sustained_momentum = np.zeros(N, dtype=np.float64)

    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        T = s1 - s0
        zt = Z[s0:s1].astype(np.float64)  # (T, P, 4)
        # Coherent vector sum across sentences vs scalar norm sum
        vec_sum = zt.sum(axis=0)  # (P, 4)
        coh_norms = np.linalg.norm(vec_sum, axis=1)  # (P,)
        step_norms = np.linalg.norm(zt, axis=2)  # (T, P)
        tot_norms = step_norms.sum(axis=0)  # (P,)

        dir_coherence[tid] = float(coh_norms.sum() / max(tot_norms.sum(), 1e-12))
        # Normalized by 1/sqrt(T) baseline so length T doesn't confound coherence!
        sustained_momentum[tid] = dir_coherence[tid] * math.sqrt(max(1, T))

        # Block energy distribution across Platonic operators
        e_blk = coh_norms * coh_norms
        e_tot = float(e_blk.sum())
        if e_tot > 1e-12:
            p_blk = e_blk / e_tot
            hhi = float(np.sum(p_blk * p_blk))
            hhi_conc[tid] = hhi
            inv_part_ratio[tid] = hhi * P  # scaled relative to uniform 1/P
            top3_energy_share[tid] = float(np.sort(p_blk)[-min(3, P) :].sum())

    return {
        "platonic_dir_coherence": dir_coherence,
        "platonic_sustained_momentum": sustained_momentum,
        "platonic_hhi_concentration": hhi_conc,
        "platonic_inv_part_ratio": inv_part_ratio,
        "platonic_top3_energy_share": top3_energy_share,
    }


def _block_stable_rank(Z_4d: np.ndarray) -> float:
    """Stable rank ||Z||_F^2 / ||Z||_2^2 in [1, 4] of centered 4D activations."""
    Zc = Z_4d.astype(np.float64) - Z_4d.mean(axis=0, keepdims=True, dtype=np.float64)
    s = np.linalg.svd(Zc, compute_uv=False)
    s2 = s * s
    return float(s2.sum() / max(s2[0], 1e-12)) if len(s2) else 1.0


def _run_onion_peeling(
    V_def_A: np.ndarray,
    V_def_B: np.ndarray | None,
    offsets: np.ndarray,
    D_A: np.ndarray,
    D_B: np.ndarray | None,
    candidate_blocks: list[dict[str, Any]],
    train_pairs_idx: np.ndarray,
    train_sent_idx: np.ndarray,
    *,
    n_peels: int = 5,
    min_sr: float = 1.65,
    deflation_tol: float = 1e-5,
    seed: int = 42,
    dual_model: bool = True,
) -> dict[str, Any]:
    """Run P=5 steps of exact orthogonal Onion-Peeling via Discovery-Train 5-fold CV over Platonic blocks."""
    N = len(offsets) - 1
    VA = V_def_A.astype(np.float64).copy()
    VB = V_def_B.astype(np.float64).copy() if (dual_model and V_def_B is not None) else None

    kf5 = KFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(kf5.split(train_pairs_idx))
    tr_flat = train_pairs_idx.ravel()
    eye12 = np.eye(12, dtype=np.float64)
    ridge_alpha = 100.0

    used_a: set[int] = set()
    used_b: set[int] = set()
    peel_records: list[dict[str, Any]] = []
    Z_traj_A = np.zeros((N, n_peels, 4), dtype=np.float32)
    Z_traj_B = np.zeros((N, n_peels, 4), dtype=np.float32)
    Z_traj_A_phases = np.zeros((N, n_peels, 12), dtype=np.float32)
    Z_traj_B_phases = np.zeros((N, n_peels, 12), dtype=np.float32)
    peel_scores_A = np.zeros((N, n_peels), dtype=np.float64)
    peel_scores_B = np.zeros((N, n_peels), dtype=np.float64)
    peel_scores_consensus = np.zeros((N, n_peels), dtype=np.float64)
    peel_scores_oof = np.zeros((N, n_peels), dtype=np.float64)
    max_deflation_resid = 0.0

    for peel_idx in range(n_peels):
        # Compute 3-phase velocity trajectory vectors on current deflated residual space
        vo_A, vm_A, vl_A, vmean_A = _compute_phase_velocities(VA.astype(np.float32), offsets)
        vo_A64 = vo_A.astype(np.float64)
        vm_A64 = vm_A.astype(np.float64)
        vl_A64 = vl_A.astype(np.float64)

        if dual_model and VB is not None and D_B is not None:
            vo_B, vm_B, vl_B, vmean_B = _compute_phase_velocities(VB.astype(np.float32), offsets)
            vo_B64 = vo_B.astype(np.float64)
            vm_B64 = vm_B.astype(np.float64)
            vl_B64 = vl_B.astype(np.float64)
        else:
            vo_B = vm_B = vl_B = vmean_B = None
            vo_B64 = vm_B64 = vl_B64 = None

        # Score every remaining candidate block strictly by 5-fold OOF Discovery-Train CV!
        best_cand = None
        best_score = -1e18
        best_payload = None

        for sr_floor in (min_sr, 1.40, 1.0):
            for cand in candidate_blocks:
                ga = int(cand["block_a"])
                if ga in used_a:
                    continue
                gb = int(cand["block_b"]) if dual_model else -1
                if dual_model and gb in used_b:
                    continue

                Da = D_A[ga].astype(np.float64)  # (d_A, 4)
                sr_a = _block_stable_rank(VA[train_sent_idx] @ Da)
                if sr_a < sr_floor:
                    continue

                za_ph = np.hstack([vo_A64 @ Da, vm_A64 @ Da, vl_A64 @ Da])  # (N, 12)
                Da_p = za_ph[train_pairs_idx[:, 0]] - za_ph[train_pairs_idx[:, 1]]

                if dual_model and VB is not None and D_B is not None and vo_B64 is not None:
                    Db = D_B[gb].astype(np.float64)
                    sr_b = _block_stable_rank(VB[train_sent_idx] @ Db)
                    if sr_b < sr_floor:
                        continue
                    zb_ph = np.hstack([vo_B64 @ Db, vm_B64 @ Db, vl_B64 @ Db])  # (N, 12)
                    Db_p = zb_ph[train_pairs_idx[:, 0]] - zb_ph[train_pairs_idx[:, 1]]

                    oof_da = np.zeros(len(train_pairs_idx), dtype=np.float64)
                    oof_db = np.zeros(len(train_pairs_idx), dtype=np.float64)
                    oof_dc = np.zeros(len(train_pairs_idx), dtype=np.float64)
                    for ti, vi in folds:
                        wa_f = np.linalg.solve(Da_p[ti].T @ Da_p[ti] + ridge_alpha * eye12, Da_p[ti].sum(axis=0))
                        wb_f = np.linalg.solve(Db_p[ti].T @ Db_p[ti] + ridge_alpha * eye12, Db_p[ti].sum(axis=0))
                        sa_v = Da_p[vi] @ wa_f
                        sb_v = Db_p[vi] @ wb_f
                        oof_da[vi] = sa_v
                        oof_db[vi] = sb_v
                        oof_dc[vi] = (
                            sa_v / max(float(np.std(Da_p[ti] @ wa_f)), 1e-12)
                            + sb_v / max(float(np.std(Db_p[ti] @ wb_f)), 1e-12)
                        )

                    wr_a = float(np.mean(oof_da > 0.0) + 0.5 * np.mean(oof_da == 0.0))
                    wr_b = float(np.mean(oof_db > 0.0) + 0.5 * np.mean(oof_db == 0.0))
                    wr_c = float(np.mean(oof_dc > 0.0) + 0.5 * np.mean(oof_dc == 0.0))
                    t_a = float(np.mean(oof_da) / max(np.std(oof_da) / math.sqrt(len(oof_da)), 1e-12))
                    t_b = float(np.mean(oof_db) / max(np.std(oof_db) / math.sqrt(len(oof_db)), 1e-12))
                    t_c = float(np.mean(oof_dc) / max(np.std(oof_dc) / math.sqrt(len(oof_dc)), 1e-12))

                    rank_val = wr_c + 0.02 * t_c + 0.25 * min(wr_a, wr_b)
                    if rank_val > best_score:
                        best_score = rank_val
                        best_cand = cand
                        best_payload = (
                            ga, gb, sr_a, sr_b, wr_a, wr_b, wr_c, t_a, t_b, t_c,
                            za_ph, zb_ph, Da_p, Db_p,
                        )
                else:
                    oof_da = np.zeros(len(train_pairs_idx), dtype=np.float64)
                    for ti, vi in folds:
                        wa_f = np.linalg.solve(Da_p[ti].T @ Da_p[ti] + ridge_alpha * eye12, Da_p[ti].sum(axis=0))
                        oof_da[vi] = Da_p[vi] @ wa_f
                    wr_a = float(np.mean(oof_da > 0.0) + 0.5 * np.mean(oof_da == 0.0))
                    t_a = float(np.mean(oof_da) / max(np.std(oof_da) / math.sqrt(len(oof_da)), 1e-12))
                    rank_val = wr_a + 0.02 * t_a
                    if rank_val > best_score:
                        best_score = rank_val
                        best_cand = cand
                        best_payload = (
                            ga, -1, sr_a, 0.0, wr_a, 0.5, wr_a, t_a, 0.0, t_a,
                            za_ph, None, Da_p, None,
                        )
            if best_cand is not None:
                break

        if best_cand is None or best_payload is None:
            raise RuntimeError(f"Onion-peeling ran out of candidate blocks at peel {peel_idx + 1}!")

        ga, gb, sr_a, sr_b, wr_a, wr_b, wr_c, t_a, t_b, t_c, za_ph, zb_ph, Da_p, Db_p = best_payload
        Da = D_A[ga].astype(np.float64)

        # Full-train regularized direction (for Val/all evaluation) + exact OOF scores on Discovery-Train!
        wa_full = np.linalg.solve(Da_p.T @ Da_p + ridge_alpha * eye12, Da_p.sum(axis=0))
        sa = za_ph @ wa_full
        sa_std = (sa - float(np.mean(sa[tr_flat]))) / max(float(np.std(sa[tr_flat])), 1e-12)
        var_a = float(np.var(sa[train_pairs_idx[:, 0]] - sa[train_pairs_idx[:, 1]]))

        s_oof_vec = np.zeros(N, dtype=np.float64)
        if dual_model and VB is not None and D_B is not None and zb_ph is not None and Db_p is not None:
            Db = D_B[gb].astype(np.float64)
            wb_full = np.linalg.solve(Db_p.T @ Db_p + ridge_alpha * eye12, Db_p.sum(axis=0))
            sb = zb_ph @ wb_full
            sb_std = (sb - float(np.mean(sb[tr_flat]))) / max(float(np.std(sb[tr_flat])), 1e-12)
            s_cons = 0.5 * (sa_std + sb_std)
            var_b = float(np.var(sb[train_pairs_idx[:, 0]] - sb[train_pairs_idx[:, 1]]))

            s_oof_vec[:] = s_cons
            for ti, vi in folds:
                wa_f = np.linalg.solve(Da_p[ti].T @ Da_p[ti] + ridge_alpha * eye12, Da_p[ti].sum(axis=0))
                wb_f = np.linalg.solve(Db_p[ti].T @ Db_p[ti] + ridge_alpha * eye12, Db_p[ti].sum(axis=0))
                sa_f = za_ph @ wa_f
                sb_f = zb_ph @ wb_f
                tr_i = train_pairs_idx[ti].ravel()
                sa_fn = (sa_f - float(np.mean(sa_f[tr_i]))) / max(float(np.std(sa_f[tr_i])), 1e-12)
                sb_fn = (sb_f - float(np.mean(sb_f[tr_i]))) / max(float(np.std(sb_f[tr_i])), 1e-12)
                for p_i in vi:
                    u0, u1 = int(train_pairs_idx[p_i, 0]), int(train_pairs_idx[p_i, 1])
                    s_oof_vec[u0] = 0.5 * (sa_fn[u0] + sb_fn[u0])
                    s_oof_vec[u1] = 0.5 * (sa_fn[u1] + sb_fn[u1])
            zb_mean = (vmean_B.astype(np.float64) @ Db).astype(np.float32)
            zb_ph_f32 = zb_ph.astype(np.float32)
        else:
            sb = np.zeros_like(sa)
            s_cons = sa_std
            var_b = 0.0
            s_oof_vec[:] = s_cons
            for ti, vi in folds:
                wa_f = np.linalg.solve(Da_p[ti].T @ Da_p[ti] + ridge_alpha * eye12, Da_p[ti].sum(axis=0))
                sa_f = za_ph @ wa_f
                tr_i = train_pairs_idx[ti].ravel()
                sa_fn = (sa_f - float(np.mean(sa_f[tr_i]))) / max(float(np.std(sa_f[tr_i])), 1e-12)
                for p_i in vi:
                    u0, u1 = int(train_pairs_idx[p_i, 0]), int(train_pairs_idx[p_i, 1])
                    s_oof_vec[u0] = sa_fn[u0]
                    s_oof_vec[u1] = sa_fn[u1]
            zb_mean = np.zeros((N, 4), dtype=np.float32)
            zb_ph_f32 = np.zeros((N, 12), dtype=np.float32)

        used_a.add(ga)
        if dual_model:
            used_b.add(gb)

        Z_traj_A[:, peel_idx] = (vmean_A.astype(np.float64) @ Da).astype(np.float32)
        Z_traj_B[:, peel_idx] = zb_mean
        Z_traj_A_phases[:, peel_idx] = za_ph.astype(np.float32)
        Z_traj_B_phases[:, peel_idx] = zb_ph_f32
        peel_scores_A[:, peel_idx] = sa
        peel_scores_B[:, peel_idx] = sb
        peel_scores_consensus[:, peel_idx] = s_cons
        peel_scores_oof[:, peel_idx] = s_oof_vec

        # Exact orthogonal deflation: v^(p) = (I - D_g D_g^T) v^(p-1)
        VA = VA - (VA @ Da) @ Da.T
        resid_a = float(np.max(np.abs(VA @ Da)))
        resid_b = 0.0
        if dual_model and VB is not None and D_B is not None:
            Db = D_B[gb].astype(np.float64)
            VB = VB - (VB @ Db) @ Db.T
            resid_b = float(np.max(np.abs(VB @ Db)))
        step_resid = max(resid_a, resid_b)
        max_deflation_resid = max(max_deflation_resid, step_resid)
        assert step_resid < deflation_tol, f"Peel {peel_idx + 1} deflation residual {step_resid:.2e} >= {deflation_tol}"

        peel_records.append(
            {
                "peel": peel_idx + 1,
                "block_a": ga,
                "block_b": gb,
                "rho_act_val": best_cand.get("rho_act_val"),
                "subspace_cos_val": best_cand.get("subspace_cos_val"),
                "p_sub_val": best_cand.get("p_sub_val"),
                "Q_procrustes": best_cand.get("Q_procrustes"),
                "stable_rank_a": round(sr_a, 3),
                "stable_rank_b": round(sr_b, 3),
                "train_win_rate_a": round(wr_a, 4),
                "train_win_rate_b": round(wr_b, 4),
                "train_win_rate_consensus": round(wr_c, 4),
                "train_t_a": round(t_a, 3),
                "train_t_b": round(t_b, 3),
                "train_t_consensus": round(t_c, 3),
                "train_logit_var_a": float(var_a),
                "train_logit_var_b": float(var_b),
                "deflation_residual": float(step_resid),
            }
        )

    return {
        "peels": peel_records,
        "max_deflation_residual": float(max_deflation_resid),
        "Z_traj_A": Z_traj_A,
        "Z_traj_B": Z_traj_B,
        "Z_traj_A_phases": Z_traj_A_phases,
        "Z_traj_B_phases": Z_traj_B_phases,
        "peel_scores_A": peel_scores_A,
        "peel_scores_B": peel_scores_B,
        "peel_scores_consensus": peel_scores_consensus,
        "peel_scores_oof": peel_scores_oof,
    }


def run_peel_and_laws(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Run Phase 2B: Neural Teachers, Peel-0 Deflation, 3 Cognitive Laws & 5-Step Platonic Onion-Peeling."""
    out = Path(cfg["out"])
    out_json = out / "peel_and_laws_summary.json"
    out_npz = out / "peel_tensors.npz"
    if not force and out_json.is_file() and out_npz.is_file():
        return read_json(out_json)

    t0 = time.monotonic()
    seed = int(cfg.get("seed", 42))
    splits = get_split_trajectory_ids(cfg)
    key_to_tid = splits["key_to_tid"]
    train_tids = splits["train_tids"]

    # Load cohorts & pair tid index arrays
    disc = read_jsonl(out / "discovery_pairs.jsonl")
    optima = read_jsonl(out / "optima_pairs.jsonl")
    pa_pairs = read_jsonl(out / "parkinsons_a_pairs.jsonl")
    pb_pairs = read_jsonl(out / "parkinsons_b_pairs.jsonl")

    def _pair_tids(pairs: list[dict[str, Any]], ka: str, kb: str) -> np.ndarray:
        rows = []
        for p in pairs:
            ca = p[ka].get("conversation_id", p["conversation_id"])
            cb = p[kb].get("conversation_id", p["conversation_id"])
            rows.append([key_to_tid[f"{ca}__{p[ka]['reply_id']}"], key_to_tid[f"{cb}__{p[kb]['reply_id']}"]])
        return np.asarray(rows, dtype=np.int64)

    disc_tr_pairs = [p for p in disc if p["split"] == "train"]
    disc_va_pairs = [p for p in disc if p["split"] == "val"]
    idx_tr = _pair_tids(disc_tr_pairs, "win", "lose")
    idx_va = _pair_tids(disc_va_pairs, "win", "lose")
    idx_opt = _pair_tids(optima, "win", "lose")
    idx_pa = _pair_tids(pa_pairs, "pseudo_pos", "pseudo_neg")
    idx_pb = _pair_tids(pb_pairs, "pseudo_pos", "pseudo_neg")

    # Load harvested hidden states & BSF checkpoints
    data_a = np.load(out / "activations_qwen" / "trajectory_states.npz")
    data_b = np.load(out / "activations_granite" / "trajectory_states.npz")
    offsets = data_a["offsets"]
    N = len(offsets) - 1

    bsf_a_ckpt = torch.load(out / "bsf_qwen.pt", map_location="cpu", weights_only=False)
    bsf_b_ckpt = torch.load(out / "bsf_granite.pt", map_location="cpu", weights_only=False)
    plat_summary = read_json(out / "platonic_bsf_summary.json")
    platonic_pairs = plat_summary["platonic"]["platonic_pairs"]
    non_platonic_a = plat_summary["platonic"]["non_platonic_blocks_a"]

    V_a_raw = compute_velocities_from_states(data_a["H0"], data_a["H_sents"], offsets)
    V_b_raw = compute_velocities_from_states(data_b["H0"], data_b["H_sents"], offsets)
    V_a_std = ((V_a_raw - bsf_a_ckpt["v_mean"]) / bsf_a_ckpt["v_scale"]).astype(np.float32)
    V_b_std = ((V_b_raw - bsf_b_ckpt["v_mean"]) / bsf_b_ckpt["v_scale"]).astype(np.float32)

    # Build 6 Peel-0 confound matrices (per trajectory AND per sentence) for each model
    idx_meta = read_json(out / "trajectory_index.json")
    # Reconstruct text lookup from pair jsonls
    text_by_tid: dict[int, tuple[str, str, list[str]]] = {}
    for plist, sides in [
        (disc, ("win", "lose")),
        (optima, ("win", "lose")),
        (pa_pairs, ("pseudo_pos", "pseudo_neg")),
        (pb_pairs, ("pseudo_pos", "pseudo_neg")),
    ]:
        for p in plist:
            for s in sides:
                sub = p[s]
                cid = sub.get("conversation_id", p["conversation_id"])
                tid = key_to_tid[f"{cid}__{sub['reply_id']}"]
                if tid not in text_by_tid:
                    text_by_tid[tid] = (sub.get("op_text", p["op_text"]), sub["text"], sub["sentences"])

    C_traj_A = np.zeros((N, len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)
    C_traj_B = np.zeros((N, len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)
    sent_ent_A = data_a["sent_entropy"]
    sent_ent_B = data_b["sent_entropy"]
    C_sent_A = np.zeros((len(V_a_std), len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)
    C_sent_B = np.zeros((len(V_b_std), len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)

    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        op_txt, rep_txt, sents = text_by_tid[tid]
        ent_a = float(sent_ent_A[s0:s1].mean())
        ent_b = float(sent_ent_B[s0:s1].mean())
        p0_a = extract_peel0_confounds(op_txt, rep_txt, sents, mean_tok_entropy=ent_a)
        p0_b = extract_peel0_confounds(op_txt, rep_txt, sents, mean_tok_entropy=ent_b)
        row_a = [p0_a[k] for k in PEEL0_CONFOUND_NAMES]
        row_b = [p0_b[k] for k in PEEL0_CONFOUND_NAMES]
        C_traj_A[tid] = row_a
        C_traj_B[tid] = row_b
        # Sentence-level confounds replace mean entropy with sentence-specific entropy
        for j in range(s1 - s0):
            ra = list(row_a)
            rb = list(row_b)
            ra[-1] = float(sent_ent_A[s0 + j])
            rb[-1] = float(sent_ent_B[s0 + j])
            C_sent_A[s0 + j] = ra
            C_sent_B[s0 + j] = rb

    tr_sent_idx = np.concatenate([np.arange(int(offsets[t]), int(offsets[t + 1])) for t in train_tids])

    # --- 1. Neural Trajectory Teachers (Qwen3-4B L20, Granite-3.1-2B L22, Consensus) ---
    print("[peel_laws] Fitting Discovery-Train CV-locked Neural Trajectory Teachers ...")
    views_A = _build_teacher_features(data_a["H0"], data_a["H_eval"], data_a["H_sents"], V_a_std, offsets)
    views_B = _build_teacher_features(data_b["H0"], data_b["H_eval"], data_b["H_sents"], V_b_std, offsets)

    def _select_best_teacher_view(views: dict[str, np.ndarray], label: str) -> tuple[str, dict[str, Any]]:
        best_name = ""
        best_fit: dict[str, Any] | None = None
        for vname in ("h_eval", "he_plus_hmean", "he_plus_v_phases", "eval_minus_op", "h_mean"):
            fit = _fit_pairwise_linear_probe(views[vname], idx_tr, seed=seed)
            print(f"  [{label}] view={vname:24s} Discovery-Train 5-fold CV win-rate={fit['cv_win_rate']:.4f} (kind={fit['probe_kind']}, pca={fit['pca_dim']}, param={fit['C']})")
            if best_fit is None or fit["cv_win_rate"] > best_fit["cv_win_rate"]:
                best_fit = fit
                best_name = vname
        assert best_fit is not None
        return best_name, best_fit

    view_A_name, teacher_A = _select_best_teacher_view(views_A, "Qwen3-4B L20")
    view_B_name, teacher_B = _select_best_teacher_view(views_B, "Granite-3.1-2B L22")

    s_A = teacher_A["scores_all"]
    s_B = teacher_B["scores_all"]
    # Standardize each teacher strictly on Discovery-Train pairwise diffs before equal-weight consensus
    sd_A = float(np.std(s_A[idx_tr[:, 0]] - s_A[idx_tr[:, 1]]) + 1e-12)
    sd_B = float(np.std(s_B[idx_tr[:, 0]] - s_B[idx_tr[:, 1]]) + 1e-12)
    s_cons = 0.5 * (s_A / sd_A) + 0.5 * (s_B / sd_B)

    def _eval_teacher_splits(scores: np.ndarray) -> dict[str, Any]:
        return {
            "discovery_train_wr": round(paired_win_rate(scores[idx_tr[:, 0]], scores[idx_tr[:, 1]]), 4),
            "discovery_val_wr": round(paired_win_rate(scores[idx_va[:, 0]], scores[idx_va[:, 1]]), 4),
            "discovery_val_auc": round(unpaired_auroc(scores[idx_va[:, 0]], scores[idx_va[:, 1]]), 4),
            "optima_wr": round(paired_win_rate(scores[idx_opt[:, 0]], scores[idx_opt[:, 1]]), 4),
            "optima_auc": round(unpaired_auroc(scores[idx_opt[:, 0]], scores[idx_opt[:, 1]]), 4),
            "parkinsons_a_wr": round(paired_win_rate(scores[idx_pa[:, 0]], scores[idx_pa[:, 1]]), 4),
            "parkinsons_a_auc": round(unpaired_auroc(scores[idx_pa[:, 0]], scores[idx_pa[:, 1]]), 4),
            "parkinsons_b_wr": round(paired_win_rate(scores[idx_pb[:, 0]], scores[idx_pb[:, 1]]), 4),
            "parkinsons_b_auc": round(unpaired_auroc(scores[idx_pb[:, 0]], scores[idx_pb[:, 1]]), 4),
        }

    teacher_eval = {
        "qwen": {"view": view_A_name, "cv_wr": teacher_A["cv_win_rate"], "pca_dim": teacher_A["pca_dim"], "C": teacher_A["C"], **_eval_teacher_splits(s_A)},
        "granite": {"view": view_B_name, "cv_wr": teacher_B["cv_win_rate"], "pca_dim": teacher_B["pca_dim"], "C": teacher_B["C"], **_eval_teacher_splits(s_B)},
        "consensus": _eval_teacher_splits(s_cons),
    }
    print(
        f"[peel_laws] Teachers Discovery-Val WR: Qwen3={teacher_eval['qwen']['discovery_val_wr']:.4f} | "
        f"Granite={teacher_eval['granite']['discovery_val_wr']:.4f} | "
        f"Consensus={teacher_eval['consensus']['discovery_val_wr']:.4f}"
    )
    print(
        f"[peel_laws] Teachers Unseen OPTIMA WR: Qwen3={teacher_eval['qwen']['optima_wr']:.4f} | "
        f"Granite={teacher_eval['granite']['optima_wr']:.4f} | "
        f"Consensus={teacher_eval['consensus']['optima_wr']:.4f}"
    )

    # --- 2. Explicit Peel-0 Deflation (both velocity space AND trajectory teacher space!) ---
    print("[peel_laws] Executing Peel-0 surface/politeness/formatting/confidence deflation ...")
    P0_vel_A, resid_vel_A = _fit_peel0_projector(V_a_std[tr_sent_idx], C_sent_A[tr_sent_idx])
    P0_vel_B, resid_vel_B = _fit_peel0_projector(V_b_std[tr_sent_idx], C_sent_B[tr_sent_idx])
    V_a_def0 = _project_out_subspace(V_a_std, P0_vel_A)
    V_b_def0 = _project_out_subspace(V_b_std, P0_vel_B)
    # Verify exact annihilation across ALL sentences
    full_resid_vel_A = float(np.max(np.abs(V_a_def0.astype(np.float64) @ P0_vel_A)))
    full_resid_vel_B = float(np.max(np.abs(V_b_def0.astype(np.float64) @ P0_vel_B)))
    assert full_resid_vel_A < 1e-5 and full_resid_vel_B < 1e-5, (
        f"Peel-0 velocity annihilation failed: {full_resid_vel_A:.2e}, {full_resid_vel_B:.2e}"
    )

    # Peel-0 on trajectory teacher space -> Law 3 test!
    P0_traj_A, resid_traj_A = _fit_peel0_projector(views_A[view_A_name][train_tids], C_traj_A[train_tids])
    P0_traj_B, resid_traj_B = _fit_peel0_projector(views_B[view_B_name][train_tids], C_traj_B[train_tids])
    X_A_def0 = _project_out_subspace(views_A[view_A_name], P0_traj_A)
    X_B_def0 = _project_out_subspace(views_B[view_B_name], P0_traj_B)
    full_resid_traj_A = float(np.max(np.abs(X_A_def0.astype(np.float64) @ P0_traj_A)))
    full_resid_traj_B = float(np.max(np.abs(X_B_def0.astype(np.float64) @ P0_traj_B)))
    assert full_resid_traj_A < 1e-5 and full_resid_traj_B < 1e-5

    teacher_A_p0 = _fit_pairwise_linear_probe(X_A_def0, idx_tr, seed=seed)
    teacher_B_p0 = _fit_pairwise_linear_probe(X_B_def0, idx_tr, seed=seed)
    s_A_p0 = teacher_A_p0["scores_all"]
    s_B_p0 = teacher_B_p0["scores_all"]
    sd_A_p0 = float(np.std(s_A_p0[idx_tr[:, 0]] - s_A_p0[idx_tr[:, 1]]) + 1e-12)
    sd_B_p0 = float(np.std(s_B_p0[idx_tr[:, 0]] - s_B_p0[idx_tr[:, 1]]) + 1e-12)
    s_cons_p0 = 0.5 * (s_A_p0 / sd_A_p0) + 0.5 * (s_B_p0 / sd_B_p0)

    def _law3_retention(s_before: np.ndarray, s_after: np.ndarray, pairs_idx: np.ndarray) -> dict[str, Any]:
        wr_b = paired_win_rate(s_before[pairs_idx[:, 0]], s_before[pairs_idx[:, 1]])
        wr_a = paired_win_rate(s_after[pairs_idx[:, 0]], s_after[pairs_idx[:, 1]])
        ret = (wr_a - 0.5) / max(wr_b - 0.5, 1e-8)
        st_after = paired_stats_summary(s_after[pairs_idx[:, 0]], s_after[pairs_idx[:, 1]], seed=seed)
        return {
            "wr_before_peel0": round(wr_b, 4),
            "wr_after_peel0": round(wr_a, 4),
            "excess_retention": round(float(ret), 4),
            "p_after_peel0": st_after["p_wilcoxon"],
            "win_rate_ci95_after": st_after["win_rate_ci95"],
        }

    idx_heldout = np.vstack([idx_va, idx_opt])

    # --- 3. Empirical Tests of the 3 Cognitive Laws across BOTH Model Families ---
    print("[peel_laws] Running quantitative tests of Cognitive Laws 1, 2, and 3 ...")
    law1_A = _compute_judo_law1_metrics(data_a["H0"], data_a["H_sents"], V_a_def0, offsets, train_tids)
    law1_B = _compute_judo_law1_metrics(data_b["H0"], data_b["H_sents"], V_b_def0, offsets, train_tids)

    D_A = bsf_a_ckpt["state_dict"]["D"].numpy().astype(np.float32)
    b_dec_A = bsf_a_ckpt["state_dict"]["b_dec"].numpy().astype(np.float32)
    D_B = bsf_b_ckpt["state_dict"]["D"].numpy().astype(np.float32)
    b_dec_B = bsf_b_ckpt["state_dict"]["b_dec"].numpy().astype(np.float32)

    plat_ids_A = [int(r["block_a"]) for r in platonic_pairs]
    plat_ids_B = [int(r["block_b"]) for r in platonic_pairs]
    law2_A = _compute_crux_law2_metrics(V_a_def0, offsets, D_A, b_dec_A, plat_ids_A)
    law2_B = _compute_crux_law2_metrics(V_b_def0, offsets, D_B, b_dec_B, plat_ids_B)

    def _summarize_law_dict(metrics_dict: dict[str, np.ndarray]) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        for k, arr in metrics_dict.items():
            out_d[k] = {
                "discovery_val": paired_stats_summary(arr[idx_va[:, 0]], arr[idx_va[:, 1]], seed=seed),
                "optima": paired_stats_summary(arr[idx_opt[:, 0]], arr[idx_opt[:, 1]], seed=seed),
                "heldout_all": paired_stats_summary(arr[idx_heldout[:, 0]], arr[idx_heldout[:, 1]], seed=seed),
            }
        return out_d

    laws_report = {
        "peel0_annihilation": {
            "vel_qwen_max_resid": full_resid_vel_A,
            "vel_granite_max_resid": full_resid_vel_B,
            "traj_qwen_max_resid": full_resid_traj_A,
            "traj_granite_max_resid": full_resid_traj_B,
            "confounds": list(PEEL0_CONFOUND_NAMES),
        },
        "law1_judo_vs_sumo": {
            "qwen": _summarize_law_dict(law1_A),
            "granite": _summarize_law_dict(law1_B),
        },
        "law2_crux_concentration": {
            "qwen": _summarize_law_dict(law2_A),
            "granite": _summarize_law_dict(law2_B),
        },
        "law3_post_peel0_persistence": {
            "qwen": {
                "discovery_val": _law3_retention(s_A, s_A_p0, idx_va),
                "optima": _law3_retention(s_A, s_A_p0, idx_opt),
                "heldout_all": _law3_retention(s_A, s_A_p0, idx_heldout),
            },
            "granite": {
                "discovery_val": _law3_retention(s_B, s_B_p0, idx_va),
                "optima": _law3_retention(s_B, s_B_p0, idx_opt),
                "heldout_all": _law3_retention(s_B, s_B_p0, idx_heldout),
            },
            "consensus": {
                "discovery_val": _law3_retention(s_cons, s_cons_p0, idx_va),
                "optima": _law3_retention(s_cons, s_cons_p0, idx_opt),
                "heldout_all": _law3_retention(s_cons, s_cons_p0, idx_heldout),
            },
        },
    }

    for mk in ("qwen", "granite"):
        l1 = laws_report["law1_judo_vs_sumo"][mk]
        l2 = laws_report["law2_crux_concentration"][mk]
        l3 = laws_report["law3_post_peel0_persistence"][mk]["heldout_all"]
        print(
            f"[law-audit:{mk}] "
            f"L1 cos_open={l1['cos_alpha_open']['heldout_all']['paired_win_rate']:.3f} (p={l1['cos_alpha_open']['heldout_all']['p_wilcoxon']:.2e}) | "
            f"e_perp_mid={l1['e_perp_mid']['heldout_all']['paired_win_rate']:.3f} (p={l1['e_perp_mid']['heldout_all']['p_wilcoxon']:.2e}) | "
            f"judo_comp={l1['judo_composite']['heldout_all']['paired_win_rate']:.3f} (p={l1['judo_composite']['heldout_all']['p_wilcoxon']:.2e})"
        )
        print(
            f"[law-audit:{mk}] "
            f"L2 dir_coh={l2['platonic_dir_coherence']['heldout_all']['paired_win_rate']:.3f} (p={l2['platonic_dir_coherence']['heldout_all']['p_wilcoxon']:.2e}) | "
            f"mom={l2['platonic_sustained_momentum']['heldout_all']['paired_win_rate']:.3f} (p={l2['platonic_sustained_momentum']['heldout_all']['p_wilcoxon']:.2e}) | "
            f"hhi={l2['platonic_hhi_concentration']['heldout_all']['paired_win_rate']:.3f} (p={l2['platonic_hhi_concentration']['heldout_all']['p_wilcoxon']:.2e}) | "
            f"L3 ret={l3['excess_retention']:.1%}"
        )

    # --- 4. 5-Step Orthogonal Onion-Peeling Over Replicated Platonic Velocity Blocks ---
    p_cfg = cfg["peel"]
    n_peels = int(p_cfg["n_peels"])
    min_sr = float(p_cfg["min_stable_rank"])
    def_tol = float(p_cfg["deflation_tol"])

    print(f"[peel_laws] Running {n_peels}-step orthogonal Onion-Peeling over {len(platonic_pairs)} Platonic blocks ...")
    plat_peel = _run_onion_peeling(
        V_a_def0, V_b_def0, offsets, D_A, D_B, platonic_pairs,
        idx_tr, tr_sent_idx, n_peels=n_peels, min_sr=min_sr, deflation_tol=def_tol, seed=seed, dual_model=True,
    )
    for pr in plat_peel["peels"]:
        print(
            f"  Peel {pr['peel']}: (A={pr['block_a']:3d}, B={pr['block_b']:3d}) "
            f"SR=({pr['stable_rank_a']:.2f},{pr['stable_rank_b']:.2f}) "
            f"tr_WR=({pr['train_win_rate_a']:.3f},{pr['train_win_rate_b']:.3f},cons={pr['train_win_rate_consensus']:.3f}) "
            f"resid={pr['deflation_residual']:.2e}"
        )

    # --- 5. Control: 5-Step Onion-Peeling on Non-Platonic Single-Model Blocks (Gate 6 Ablation!) ---
    non_plat_cands = [{"block_a": int(g), "block_b": -1} for g in non_platonic_a[:160]]
    print(f"[peel_laws] Running {n_peels}-step control peeling on {len(non_plat_cands)} Non-Platonic Qwen3 blocks ...")
    nonplat_peel = _run_onion_peeling(
        V_a_def0, None, offsets, D_A, None, non_plat_cands,
        idx_tr, tr_sent_idx, n_peels=n_peels, min_sr=min_sr, deflation_tol=def_tol, seed=seed + 50, dual_model=False,
    )

    # Save neural score tensors & per-peel projections for Phase 3 kink distillation & UI
    np.savez(
        out_npz,
        teacher_qwen=s_A,
        teacher_granite=s_B,
        teacher_consensus=s_cons,
        teacher_qwen_peel0=s_A_p0,
        teacher_granite_peel0=s_B_p0,
        teacher_consensus_peel0=s_cons_p0,
        Z_plat_A=plat_peel["Z_traj_A"],
        Z_plat_B=plat_peel["Z_traj_B"],
        Z_plat_A_phases=plat_peel["Z_traj_A_phases"],
        Z_plat_B_phases=plat_peel["Z_traj_B_phases"],
        peel_scores_A=plat_peel["peel_scores_A"],
        peel_scores_B=plat_peel["peel_scores_B"],
        peel_scores_consensus=plat_peel["peel_scores_consensus"],
        peel_scores_oof=plat_peel["peel_scores_oof"],
        Z_nonplat_A=nonplat_peel["Z_traj_A"],
        Z_nonplat_A_phases=nonplat_peel["Z_traj_A_phases"],
        nonplat_scores_A=nonplat_peel["peel_scores_A"],
        nonplat_scores_oof=nonplat_peel["peel_scores_oof"],
        law1_qwen_cos_open=law1_A["cos_alpha_open"],
        law1_qwen_e_perp_mid=law1_A["e_perp_mid"],
        law1_granite_cos_open=law1_B["cos_alpha_open"],
        law1_granite_e_perp_mid=law1_B["e_perp_mid"],
        law2_qwen_dir_coh=law2_A["platonic_dir_coherence"],
        law2_granite_dir_coh=law2_B["platonic_dir_coherence"],
    )

    # Also compute per-sentence polar trajectory samples (cos_alpha_t vs E_perp_t) for UI visualization
    # on a clean set of held-out OPTIMA pairs!
    ui_polar_traces: list[dict[str, Any]] = []
    mu_h0_A = data_a["H0"][train_tids].astype(np.float32).mean(axis=0)
    for p in optima[:12]:
        cid = p["conversation_id"]
        traces_pair: dict[str, Any] = {
            "pair_id": p["pair_id"],
            "domain": p["domain"],
            "op_title": p["op_title"],
        }
        for side in ("win", "lose"):
            tid = key_to_tid[f"{cid}__{p[side]['reply_id']}"]
            s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
            T = s1 - s0
            u_op = data_a["H0"][tid].astype(np.float32) - mu_h0_A
            u_op = u_op / max(float(np.linalg.norm(u_op)), 1e-8)
            ds = data_a["H_sents"][s0:s1].astype(np.float32) - mu_h0_A[None, :]
            ds_u = ds / np.clip(np.linalg.norm(ds, axis=1, keepdims=True), 1e-8, None)
            vs = V_a_def0[s0:s1]
            vs_u = vs / np.clip(np.linalg.norm(vs, axis=1, keepdims=True), 1e-8, None)
            ca = (ds_u @ u_op).tolist()
            ep = np.clip(1.0 - (vs_u @ u_op) ** 2, 0.0, 1.0).tolist()
            traces_pair[side] = {
                "reply_id": p[side]["reply_id"],
                "n_sentences": T,
                "cos_alpha": [round(float(x), 4) for x in ca],
                "e_perp": [round(float(x), 5) for x in ep],
                "sentences": p[side]["sentences"],
            }
        ui_polar_traces.append(traces_pair)

    summary = {
        "teachers": teacher_eval,
        "laws": laws_report,
        "platonic_peels": {
            "peels": plat_peel["peels"],
            "max_deflation_residual": plat_peel["max_deflation_residual"],
        },
        "non_platonic_peels": {
            "peels": nonplat_peel["peels"],
            "max_deflation_residual": nonplat_peel["max_deflation_residual"],
        },
        "ui_polar_traces": ui_polar_traces,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    save_json(out_json, summary)

    del data_a, data_b, V_a_raw, V_b_raw, V_a_std, V_b_std, V_a_def0, V_b_def0
    gc.collect()
    return summary


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_peel_and_laws(cfg, force=args.force)


if __name__ == "__main__":
    _main()
