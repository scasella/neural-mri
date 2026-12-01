"""Platonic-Coordinate White-Box Test & Zero-Shot Cross-Architecture Law Transfer.

Tests the "Stop Compiling One Layer Higher" hypothesis directly atop cached
Qwen3-4B (L20) and Granite-3.1-2B (L22) activations & 384x4D GrassmannianBSFs
with ZERO transformer weight loading (< 30s wall time, <= 2.5 GB peak RSS).

Strict scientific isolation invariants:
  1. Exact Peel-0 surface/politeness/hedging/formatting/confidence annihilation
     (< 1e-5 residual across ALL splits) fit strictly on Discovery-Train.
  2. All cross-model alignments (Procrustes Q_p, consensus 4D SVD axis w_p,
     Regularized CCA axes a_k, b_k, and per-model standardization) fit strictly
     on UNLABELED Discovery-Train (zero Delta label access!).
  3. Zero-Shot Cross-Architecture Law Transfer (`Qwen3 -> Granite` and
     `Granite -> Qwen3`) selects terms, kinks, and weights 100% on the source
     model's Discovery-Train coordinates and evaluates untouched on the partner
     model's unsupervised Platonic coordinates.
  4. Zero post-hoc tuning on Discovery-Val, unseen OPTIMA, or Parkinson's A/B.
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import binomtest, norm, wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from neural_mri.belief_kinematics import (
    ROOT,
    load_config,
    read_json,
    read_jsonl,
    save_json,
    verify_belief_kinematics_archives,
)
from neural_mri.belief_kinematics.kinematic_grammar import (
    PEEL0_CONFOUND_NAMES,
    extract_peel0_confounds,
)
from neural_mri.belief_kinematics.kink_distiller import compute_manifold_stretch_kappa
from neural_mri.belief_kinematics.operator_cards import (
    build_operator_cards,
    decompose_optima_debates,
)
from neural_mri.belief_kinematics.peel_and_laws import (
    _fit_peel0_projector,
    _project_out_subspace,
    paired_win_rate,
    unpaired_auroc,
)
from neural_mri.belief_kinematics.platonic_bsf import (
    compute_velocities_from_states,
    get_split_trajectory_ids,
)

PLATONIC_TEST_OUT = ROOT / "artifacts" / "belief_kinematics_platonic_test"
BELIEF_KINEMATICS_MANIFEST = PLATONIC_TEST_OUT / "archive_belief_kinematics.sha256"


def current_rss_gb() -> float:
    """Return process peak RSS in GB (macOS ru_maxrss is in bytes)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / 1e9
    return float(ru) * 1024.0 / 1e9


def verify_all_8_archives() -> dict[str, int]:
    """Verify all 7 historical SHA-256 manifests plus archive_belief_kinematics.sha256."""
    counts = verify_belief_kinematics_archives()
    if not BELIEF_KINEMATICS_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing belief_kinematics archive manifest: {BELIEF_KINEMATICS_MANIFEST}")
    n_ok = 0
    for line in BELIEF_KINEMATICS_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hex, rel_path = line.split(None, 1)
        fp = ROOT / rel_path.strip()
        if not fp.is_file():
            raise RuntimeError(f"Missing archived file in belief_kinematics manifest: {rel_path}")
        h = hashlib.sha256()
        with fp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected_hex:
            raise RuntimeError(f"SHA-256 mismatch in archived belief_kinematics file: {rel_path}")
        n_ok += 1
    counts["artifacts/belief_kinematics_platonic_test/archive_belief_kinematics.sha256"] = n_ok
    return counts


# ---------------------------------------------------------------------------
# 1. Exact Peel-0 Annihilation across Velocity, OP-Displacement & Net Shift
# ---------------------------------------------------------------------------


def _fit_peel0_projector_frugal(
    X: np.ndarray,
    idx: np.ndarray,
    C: np.ndarray,
    alpha: float = 10.0,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Memory-frugal exact closed-form Ridge Peel-0 orthonormal basis Q (d, k_c) using < 40 MB RAM."""
    C_tr = C[idx].astype(np.float64)
    c_mu = C_tr.mean(axis=0, keepdims=True)
    c_sd = np.clip(C_tr.std(axis=0, keepdims=True), 1e-8, None)
    Cz = (C_tr - c_mu) / c_sd  # (n, k_c)
    n, k_c = Cz.shape
    d = X.shape[1]

    # Exact float64 mean of X[idx] in chunks
    x_sum = np.zeros(d, dtype=np.float64)
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        x_sum += X[idx[s0:s1]].astype(np.float64).sum(axis=0)
    x_mu = x_sum / max(1, n)

    # Exact normal equations: (Cz^T Cz + alpha I) W = Cz^T (X_tr - x_mu)
    B = np.zeros((k_c, d), dtype=np.float64)
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        blk = X[idx[s0:s1]].astype(np.float64) - x_mu[None, :]
        B += Cz[s0:s1].T @ blk
    G = (Cz.T @ Cz) + float(alpha) * np.eye(k_c, dtype=np.float64)
    W = np.linalg.solve(G, B)  # (k_c, d)
    Q, _ = np.linalg.qr(W.T, mode="reduced")  # (d, k_c)
    return Q


def _project_out_subspace_inplace(X: np.ndarray, Q: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    """In-place memory-frugal float64 orthogonal projection (I - Q Q^T) X on a float32 array (< 80 MB peak)."""
    N = X.shape[0]
    Qt = Q.T.astype(np.float64, copy=False)
    Qf = Q.astype(np.float64, copy=False)
    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        blk = X[s0:s1].astype(np.float64)
        blk -= (blk @ Qf) @ Qt
        X[s0:s1] = blk.astype(np.float32)
    return X


def _max_proj_residual_chunked(X: np.ndarray, Q: np.ndarray, chunk_size: int = 4096) -> float:
    Qf = Q.astype(np.float64, copy=False)
    mx = 0.0
    for s0 in range(0, len(X), chunk_size):
        s1 = min(len(X), s0 + chunk_size)
        r = float(np.max(np.abs(X[s0:s1].astype(np.float64) @ Qf)))
        if r > mx:
            mx = r
    return mx


def fit_and_apply_peel0(
    H0: np.ndarray,
    H_eval: np.ndarray,
    H_sents: np.ndarray,
    offsets: np.ndarray,
    C_sent: np.ndarray,
    C_traj: np.ndarray,
    tr_sent_idx: np.ndarray,
    train_tids: np.ndarray,
    *,
    alpha: float = 10.0,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Fit 3 orthonormal 6D Peel-0 surface/confidence bases on Discovery-Train and annihilate across all splits."""
    N = len(H0)
    H0_f = H0.astype(np.float32)
    He_f = H_eval.astype(np.float32)
    Hs_f = H_sents.astype(np.float32)

    # 1. Deflated step velocity v_t = h_t - h_{t-1} (in-place projection)
    V_def0 = compute_velocities_from_states(H0_f, Hs_f, offsets)
    P_vel = _fit_peel0_projector_frugal(V_def0, tr_sent_idx, C_sent, alpha=alpha)
    _project_out_subspace_inplace(V_def0, P_vel)
    r_vel = _max_proj_residual_chunked(V_def0, P_vel)

    # 2. Deflated OP-relative trajectory state d_t = h_t - h_0 (reuse Hs_f buffer in-place!)
    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        Hs_f[s0:s1] -= H0_f[tid][None, :]
    D_def0 = Hs_f
    P_disp = _fit_peel0_projector_frugal(D_def0, tr_sent_idx, C_sent, alpha=alpha)
    _project_out_subspace_inplace(D_def0, P_disp)
    r_disp = _max_proj_residual_chunked(D_def0, P_disp)

    # 3. Deflated post-reading net belief shift Delta h_eval = h_eval - h_0
    dHe_def0 = (He_f - H0_f).astype(np.float32)
    del H0_f, He_f
    P_eval = _fit_peel0_projector_frugal(dHe_def0, train_tids, C_traj, alpha=alpha)
    _project_out_subspace_inplace(dHe_def0, P_eval)
    r_eval = _max_proj_residual_chunked(dHe_def0, P_eval)

    assert r_vel < tol and r_disp < tol and r_eval < tol, (
        f"Peel-0 annihilation failed: vel={r_vel:.2e}, disp={r_disp:.2e}, eval={r_eval:.2e}"
    )

    return {
        "V_def0": V_def0,
        "D_def0": D_def0,
        "dHe_def0": dHe_def0,
        "P_vel": P_vel,
        "P_disp": P_disp,
        "P_eval": P_eval,
        "residuals": {
            "vel_max_resid": r_vel,
            "disp_max_resid": r_disp,
            "eval_max_resid": r_eval,
        },
    }


# ---------------------------------------------------------------------------
# 2. Unsupervised Cross-Model Platonic Coordinate Bank (ZERO Delta Labels!)
# ---------------------------------------------------------------------------


def compute_family1_kinematic_invariants(
    H0: np.ndarray,
    V_def0: np.ndarray,
    D_def0: np.ndarray,
    offsets: np.ndarray,
    train_tids: np.ndarray,
) -> np.ndarray:
    """Compute the 4 zero-parameter Universal Kinematic Frame Invariants (K1..K4)."""
    N = len(H0)
    H0_f = H0.astype(np.float64)
    mu_op = H0_f[train_tids].mean(axis=0)
    U_op = H0_f - mu_op[None, :]
    U_op /= np.clip(np.linalg.norm(U_op, axis=1, keepdims=True), 1e-8, None)

    out = np.zeros((N, 4), dtype=np.float64)
    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        T = s1 - s0
        if T <= 0:
            continue
        u_op = U_op[tid]
        vt = V_def0[s0:s1].astype(np.float64)
        dt = D_def0[s0:s1].astype(np.float64)
        vt_u = vt / np.clip(np.linalg.norm(vt, axis=1, keepdims=True), 1e-8, None)
        dt_u = dt / np.clip(np.linalg.norm(dt, axis=1, keepdims=True), 1e-8, None)

        # K1: E_perp(open) = 1 - <d_hat_1, u_OP>^2
        d1_dot = float(np.dot(dt_u[0], u_op))
        out[tid, 0] = max(0.0, 1.0 - d1_dot * d1_dot)
        # K2: Opening non-recoil <v_hat_1, u_OP>
        out[tid, 1] = float(np.dot(vt_u[0], u_op))
        # K3: Multi-step rhetorical pivot diversity = 1 - ||sum v_hat_t|| / T
        out[tid, 2] = 1.0 - float(np.linalg.norm(vt_u.sum(axis=0)) / max(1, T))
        # K4: Closing OP-crux turn = mean_{u>0.75} <d_hat_t, u_OP> - mean_{0.25<u<=0.75} <d_hat_t, u_OP>
        dots_d = dt_u @ u_op
        us = (np.arange(T, dtype=np.float64) + 1.0) / T
        mid_m = (us > 0.25) & (us <= 0.75)
        late_m = us > 0.75
        if not np.any(mid_m):
            mid_m[max(0, T // 3) : max(1, (2 * T) // 3)] = True
        if not np.any(late_m):
            late_m[-1] = True
        out[tid, 3] = float(dots_d[late_m].mean() - dots_d[mid_m].mean())
    return out


def fit_unsupervised_regularized_cca(
    Y_A: np.ndarray,
    Y_B: np.ndarray,
    train_tids: np.ndarray,
    val_tids: np.ndarray,
    *,
    unlabeled_pairs_tr: np.ndarray | None = None,
    unlabeled_pairs_va: np.ndarray | None = None,
    pca_dim: int = 64,
    ridge: float = 1e-2,
    max_modes: int = 24,
    min_val_r: float = 0.25,
    max_val_p: float = 1e-4,
) -> dict[str, Any]:
    """Solve 100% unsupervised 64-PCA + Regularized CCA strictly on unlabeled Discovery-Train.

    When `unlabeled_pairs_tr` (Same-OP reply pairs `(u, v)`) is provided, fits PCA+CCA
    on the symmetric within-OP difference cloud `[+(Y[u]-Y[v])/2, -(Y[u]-Y[v])/2]`
    with each pair canonically ordered `(min(u,v), max(u,v))`. This cancels 100% of
    static OP-topic variance while remaining bitwise invariant (0.00e+00) to swapping
    win <-> lose on any pair (literal ZERO Delta label access!).

    Retains only Platonic canonical axes whose unlabeled Discovery-Val cross-model
    Pearson correlation satisfies r >= min_val_r and p < max_val_p (zero Delta labels!).
    """
    A_tr_raw = Y_A[train_tids].astype(np.float64)
    B_tr_raw = Y_B[train_tids].astype(np.float64)
    mu_a = A_tr_raw.mean(axis=0, keepdims=True)
    mu_b = B_tr_raw.mean(axis=0, keepdims=True)
    A_c = Y_A.astype(np.float64) - mu_a
    B_c = Y_B.astype(np.float64) - mu_b

    if unlabeled_pairs_tr is not None and len(unlabeled_pairs_tr) > 0:
        # Canonicalize (min(u, v), max(u, v)) and symmetrize (+d, -d) -> 100% label-swap invariant!
        p_tr = np.sort(np.asarray(unlabeled_pairs_tr, dtype=np.int64), axis=1)
        dA_tr = 0.5 * (Y_A[p_tr[:, 0]].astype(np.float64) - Y_A[p_tr[:, 1]].astype(np.float64))
        dB_tr = 0.5 * (Y_B[p_tr[:, 0]].astype(np.float64) - Y_B[p_tr[:, 1]].astype(np.float64))
        A_tr = np.vstack([dA_tr, -dA_tr])
        B_tr = np.vstack([dB_tr, -dB_tr])
        n_tr = len(A_tr)
    else:
        A_tr = A_c[train_tids]
        B_tr = B_c[train_tids]
        n_tr = len(train_tids)

    # Thin SVD on unlabeled Discovery-Train to extract top `pca_dim` PCA subspace
    _, Sa, Vt_a = np.linalg.svd(A_tr, full_matrices=False)
    _, Sb, Vt_b = np.linalg.svd(B_tr, full_matrices=False)
    k_a = min(pca_dim, len(Sa))
    k_b = min(pca_dim, len(Sb))
    Va = Vt_a[:k_a].T  # (d_A, k_a)
    Vb = Vt_b[:k_b].T  # (d_B, k_b)
    lam_a = (Sa[:k_a] ** 2) / max(1, n_tr)
    lam_b = (Sb[:k_b] ** 2) / max(1, n_tr)

    # Scale-consistent whitening with ridge relative to mean PCA eigenvalue
    reg_a = ridge * float(np.mean(lam_a))
    reg_b = ridge * float(np.mean(lam_b))
    inv_sqrt_a = 1.0 / np.sqrt(lam_a + reg_a)
    inv_sqrt_b = 1.0 / np.sqrt(lam_b + reg_b)

    W_a = Va * inv_sqrt_a[None, :]  # (d_A, k_a)
    W_b = Vb * inv_sqrt_b[None, :]  # (d_B, k_b)
    Za_tr = A_tr @ W_a  # (n_tr, k_a)
    Zb_tr = B_tr @ W_b  # (n_tr, k_b)

    # Exact CCA via SVD of whitened cross-covariance C_AB = Za^T Zb / n_tr
    C_ab = (Za_tr.T @ Zb_tr) / max(1, n_tr)
    U, sig, Vt = np.linalg.svd(C_ab, full_matrices=False)

    # Ambient canonical projection directions (positive sign guaranteed by SVD singular values >= 0!)
    A_axes = W_a @ U  # (d_A, k_min)
    B_axes = W_b @ Vt.T  # (d_B, k_min)
    P_A_all = A_c @ A_axes  # (N, k_min)
    P_B_all = B_c @ B_axes  # (N, k_min)

    use_pair_val = unlabeled_pairs_va is not None and len(unlabeled_pairs_va) > 0
    if use_pair_val:
        p_va = np.sort(np.asarray(unlabeled_pairs_va, dtype=np.int64), axis=1)
        p_tr_c = np.sort(np.asarray(unlabeled_pairs_tr, dtype=np.int64), axis=1) if unlabeled_pairs_tr is not None else None
        n_va_eff = len(p_va)
    else:
        p_va = None
        p_tr_c = None
        n_va_eff = len(val_tids)

    kept_idx: list[int] = []
    mode_stats: list[dict[str, Any]] = []
    for k in range(len(sig)):
        ra_va_raw = float(np.corrcoef(P_A_all[val_tids, k], P_B_all[val_tids, k])[0, 1])
        if use_pair_val and p_va is not None:
            da_va = P_A_all[p_va[:, 0], k] - P_A_all[p_va[:, 1], k]
            db_va = P_B_all[p_va[:, 0], k] - P_B_all[p_va[:, 1], k]
            ra_va = float(np.dot(da_va, db_va) / max(np.linalg.norm(da_va) * np.linalg.norm(db_va), 1e-12))
            if p_tr_c is not None:
                da_t = P_A_all[p_tr_c[:, 0], k] - P_A_all[p_tr_c[:, 1], k]
                db_t = P_B_all[p_tr_c[:, 0], k] - P_B_all[p_tr_c[:, 1], k]
                ra_tr = float(np.dot(da_t, db_t) / max(np.linalg.norm(da_t) * np.linalg.norm(db_t), 1e-12))
            else:
                ra_tr = float(np.corrcoef(P_A_all[train_tids, k], P_B_all[train_tids, k])[0, 1])
        else:
            ra_tr = float(np.corrcoef(P_A_all[train_tids, k], P_B_all[train_tids, k])[0, 1])
            ra_va = ra_va_raw

        t_va = ra_va * math.sqrt(max(1, n_va_eff - 2) / max(1e-12, 1.0 - ra_va * ra_va))
        p_va_stat = float(2.0 * norm.sf(abs(t_va)))
        if ra_va >= min_val_r and p_va_stat < max_val_p and len(kept_idx) < max_modes:
            kept_idx.append(k)
            mode_stats.append(
                {
                    "mode": len(kept_idx),
                    "raw_cca_idx": int(k),
                    "canon_corr_train": round(ra_tr, 4),
                    "canon_corr_val": round(ra_va, 4),
                    "canon_corr_val_raw": round(ra_va_raw, 4),
                    "val_p": float(p_va_stat),
                }
            )

    kept_A_axes = A_axes[:, kept_idx] if kept_idx else np.zeros((Y_A.shape[1], 0), dtype=np.float64)
    kept_B_axes = B_axes[:, kept_idx] if kept_idx else np.zeros((Y_B.shape[1], 0), dtype=np.float64)

    return {
        "Z_A": P_A_all[:, kept_idx] if kept_idx else np.zeros((len(Y_A), 0), dtype=np.float64),
        "Z_B": P_B_all[:, kept_idx] if kept_idx else np.zeros((len(Y_B), 0), dtype=np.float64),
        "A_axes": kept_A_axes,
        "B_axes": kept_B_axes,
        "mu_a": mu_a,
        "mu_b": mu_b,
        "n_kept": len(kept_idx),
        "mode_stats": mode_stats,
        "within_op_centered": bool(unlabeled_pairs_tr is not None and len(unlabeled_pairs_tr) > 0),
    }


def _pool_late_phase_only(sent_mat: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Memory-frugal late-phase (u > 0.75) mean pooling without copying the full sentence matrix to float64."""
    N = len(offsets) - 1
    M = sent_mat.shape[1]
    p_late = np.zeros((N, M), dtype=np.float64)
    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        T = s1 - s0
        if T <= 0:
            continue
        n_op = max(1, math.floor(0.30 * T))
        n_lt = max(n_op, min(T - 1, math.floor(0.75 * T)))
        p_late[tid] = sent_mat[s0 + n_lt : s1].astype(np.float64).mean(axis=0)
    return p_late


def _pool_4d_mean_frugal(Z_sent: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Memory-frugal trajectory mean of (N_sent, P, 4) float32 -> (N_traj, P, 4) float32."""
    N = len(offsets) - 1
    P = Z_sent.shape[1]
    out = np.zeros((N, P, 4), dtype=np.float32)
    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        if s1 > s0:
            out[tid] = Z_sent[s0:s1].mean(axis=0, dtype=np.float64).astype(np.float32)
    return out


def _residualize_against_peel0(
    X_raw: np.ndarray,
    C_traj: np.ndarray,
    train_tids: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Fit 100% unsupervised Peel-0 linear confound removal on Discovery-Train and apply to all N rows.

    Ensures even nonlinear features (energies r = ||z||_2, Markov products, K1..K4)
    cannot carry linear surface/politeness/formatting/length/entropy leakage into Parkinson's A/B!
    """
    C_tr = C_traj[train_tids].astype(np.float64)
    c_mu = C_tr.mean(axis=0, keepdims=True)
    c_sd = np.clip(C_tr.std(axis=0, keepdims=True), 1e-8, None)
    C_z = (C_traj.astype(np.float64) - c_mu) / c_sd
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(C_z[train_tids], X_raw[train_tids].astype(np.float64))
    X_res = X_raw.astype(np.float64) - reg.predict(C_z)
    # Check max residual correlation with C_z on Discovery-Train
    Xt = X_res[train_tids] - X_res[train_tids].mean(axis=0, keepdims=True)
    Ct = C_z[train_tids] - C_z[train_tids].mean(axis=0, keepdims=True)
    num = np.abs(Ct.T @ Xt)
    den = np.clip(np.outer(np.linalg.norm(Ct, axis=0), np.linalg.norm(Xt, axis=0)), 1e-12, None)
    max_corr = float(np.max(num / den))
    return X_res, max_corr


def _pool_phases_vectorized(
    sent_mat: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool (N_sent, M) sentence activations into (open, mid, late, full) each of shape (N_traj, M)."""
    N = len(offsets) - 1
    M = sent_mat.shape[1]
    X = sent_mat.astype(np.float64, copy=False)

    p_open = np.zeros((N, M), dtype=np.float64)
    p_mid = np.zeros((N, M), dtype=np.float64)
    p_late = np.zeros((N, M), dtype=np.float64)
    p_full = np.zeros((N, M), dtype=np.float64)

    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        T = s1 - s0
        if T <= 0:
            continue
        seg = X[s0:s1]
        p_full[tid] = seg.mean(axis=0)
        # Opening (u <= 0.30), Mid-Arc (0.30 < u <= 0.75), Closing (u > 0.75)
        n_op = max(1, math.floor(0.30 * T))
        n_lt = max(n_op, min(T - 1, math.floor(0.75 * T)))
        p_open[tid] = seg[:n_op].mean(axis=0)
        if n_lt > n_op:
            p_mid[tid] = seg[n_op:n_lt].mean(axis=0)
        else:
            m0 = max(0, T // 3)
            m1 = max(m0 + 1, (2 * T) // 3)
            p_mid[tid] = seg[m0:m1].mean(axis=0)
        p_late[tid] = seg[n_lt:].mean(axis=0)

    return p_open, p_mid, p_late, p_full


def _extract_model_prebank(
    npz_path: Path,
    bsf_path: Path,
    plat_block_ids: list[int],
    nonplat_block_ids: list[int],
    offsets: np.ndarray,
    C_sent: np.ndarray,
    C_traj: np.ndarray,
    tr_sent_idx: np.ndarray,
    train_tids: np.ndarray,
) -> dict[str, Any]:
    """Stream one model's cached npz + BSF through Peel-0 -> compact prebank (~170 MB) and free full H_sents/V_def0/D_def0."""
    data = np.load(npz_path)
    H0 = data["H0"].copy()
    H_eval = data["H_eval"].copy()
    H_sents = data["H_sents"]
    peel0 = fit_and_apply_peel0(H0, H_eval, H_sents, offsets, C_sent, C_traj, tr_sent_idx, train_tids)
    data.close()
    del data, H_eval
    gc.collect()

    N_sent = len(peel0["V_def0"])
    P = len(plat_block_ids)
    n_np = len(nonplat_block_ids)

    # 1. Family I invariants & late-phase closing displacement (then free D_def0 immediately!)
    K = compute_family1_kinematic_invariants(H0, peel0["V_def0"], peel0["D_def0"], offsets, train_tids)
    dclose = _pool_late_phase_only(peel0["D_def0"], offsets)
    del peel0["D_def0"], H0
    gc.collect()

    # 2. Chunked float32 projection of V_def0 onto Platonic 4D blocks & non-Platonic control blocks
    bsf = torch.load(bsf_path, map_location="cpu", weights_only=False)
    D_all = bsf["state_dict"]["D"].numpy().astype(np.float32)
    inv_scale = np.float32(1.0 / float(bsf["v_scale"]))
    del bsf

    D_mat = D_all[plat_block_ids].transpose(0, 2, 1).reshape(P * 4, D_all.shape[1]).T.astype(np.float32)
    D_np = D_all[nonplat_block_ids].transpose(0, 2, 1).reshape(n_np * 4, D_all.shape[1]).T.astype(np.float32)
    del D_all

    V_def0 = peel0["V_def0"]
    Z_plat = np.empty((N_sent, P, 4), dtype=np.float32)
    r_np = np.empty((N_sent, n_np), dtype=np.float32)
    chunk = 4096
    for s0 in range(0, N_sent, chunk):
        s1 = min(N_sent, s0 + chunk)
        vb = V_def0[s0:s1] * inv_scale
        Z_plat[s0:s1] = (vb @ D_mat).reshape(s1 - s0, P, 4)
        znp = (vb @ D_np).reshape(s1 - s0, n_np, 4)
        r_np[s0:s1] = np.linalg.norm(znp, axis=2)

    del peel0["V_def0"], V_def0, D_mat, D_np
    _, _, _, rnp_fl = _pool_phases_vectorized(r_np, offsets)
    del r_np
    gc.collect()

    return {
        "K": K,
        "dclose": dclose,
        "dHe_def0": peel0["dHe_def0"],
        "Z_plat": Z_plat,
        "rnp_fl": rnp_fl,
        "residuals": peel0["residuals"],
    }


def build_unsupervised_platonic_bank(
    pre_A: dict[str, Any],
    pre_B: dict[str, Any],
    C_traj_A: np.ndarray,
    C_traj_B: np.ndarray,
    offsets: np.ndarray,
    platonic_pairs: list[dict[str, Any]],
    train_tids: np.ndarray,
    val_tids: np.ndarray,
    tr_sent_idx: np.ndarray,
    *,
    unlabeled_pairs_tr: np.ndarray | None = None,
    unlabeled_pairs_va: np.ndarray | None = None,
) -> dict[str, Any]:
    """Construct the complete 100% UNSUPERVISED cross-model Platonic coordinate bank (ZERO Delta labels!).

    Builds:
      - Family I: K1..K4 zero-parameter kinematic frame invariants (4)
      - Family II (Tier 1): Phase-stratified 272 Platonic velocity operators (signed + energy x 4 phases)
        + Top-16 lag-1 Markov operator transitions + Top-16 late-minus-open phase shifts
      - Family III (Tier 2): Unsupervised within-OP topic-cancelled Regularized CCA modes on
        Delta h_eval (<= 24) & d_close (<= 12)
      - Control Bank: Model-specific Non-Platonic residual PCA + non-Platonic velocity blocks
    """
    N = len(offsets) - 1
    Za = pre_A["Z_plat"]  # (N_sent, P, 4) float32 (modified in-place to save RAM!)
    Zb = pre_B["Z_plat"]
    N_sent, P, _ = Za.shape

    # --- Family I: 4 Zero-Parameter Universal Kinematic Invariants ---
    K_A = pre_A["K"]
    K_B = pre_B["K"]
    k_names = [
        "K1_open_orthogonality",
        "K2_open_non_recoil",
        "K3_pivot_diversity",
        "K4_late_crux_turn",
    ]

    # --- Family II (Tier 1): 272 Procrustes-Aligned Platonic Velocity Operators + Markov Transitions ---
    ids_a = [int(r["block_a"]) for r in platonic_pairs]
    ids_b = [int(r["block_b"]) for r in platonic_pairs]
    Q_stack = np.asarray([r["Q_procrustes"] for r in platonic_pairs], dtype=np.float32)  # (P, 4, 4)

    # Unsupervised Discovery-Train centering in-place (float32)
    mu_za = Za[tr_sent_idx].mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    mu_zb = Zb[tr_sent_idx].mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    Za -= mu_za
    Zb -= mu_zb

    # Check exact Procrustes orientation chunk-wise ONLY on unlabeled Discovery-Train slice
    c_fwd = np.zeros(P, dtype=np.float64)
    c_rev = np.zeros(P, dtype=np.float64)
    n_tr_s = len(tr_sent_idx)
    for s0 in range(0, n_tr_s, 2048):
        idx_c = tr_sent_idx[s0 : min(n_tr_s, s0 + 2048)]
        a_sl = Za[idx_c]
        b_sl = Zb[idx_c]
        c_fwd += np.sum(np.einsum("npk,pkl->npl", a_sl, Q_stack) * b_sl, axis=(0, 2), dtype=np.float64)
        c_rev += np.sum(np.einsum("npk,plk->npl", a_sl, Q_stack) * b_sl, axis=(0, 2), dtype=np.float64)
    Q_eff = Q_stack.copy()
    flip_q = c_rev > c_fwd
    if np.any(flip_q):
        Q_eff[flip_q] = Q_stack[flip_q].transpose(0, 2, 1)

    # Apply Procrustes rotation IN-PLACE in 2048-row chunks (ZERO 95 MB duplicate!)
    for s0 in range(0, N_sent, 2048):
        s1 = min(N_sent, s0 + 2048)
        Za[s0:s1] = np.einsum("npk,pkl->npl", Za[s0:s1], Q_eff)

    # Normalize each block's 4D RMS in-place on unlabeled Discovery-Train before consensus 1st PC SVD
    ss_a = np.zeros(P, dtype=np.float64)
    ss_b = np.zeros(P, dtype=np.float64)
    for s0 in range(0, n_tr_s, 2048):
        idx_c = tr_sent_idx[s0 : min(n_tr_s, s0 + 2048)]
        ss_a += np.sum(Za[idx_c].astype(np.float64) ** 2, axis=(0, 2))
        ss_b += np.sum(Zb[idx_c].astype(np.float64) ** 2, axis=(0, 2))
    rms_a = np.sqrt(ss_a / max(1, n_tr_s) + 1e-12).astype(np.float32)
    rms_b = np.sqrt(ss_b / max(1, n_tr_s) + 1e-12).astype(np.float32)
    Za /= rms_a[None, :, None]
    Zb /= rms_b[None, :, None]

    # Chunked batched 4x4 covariance eigen-decomp for consensus 1st principal axis w_p in S^3
    cov = np.zeros((P, 4, 4), dtype=np.float64)
    for s0 in range(0, n_tr_s, 2048):
        idx_c = tr_sent_idx[s0 : min(n_tr_s, s0 + 2048)]
        zc = (0.5 * (Za[idx_c] + Zb[idx_c])).astype(np.float64)
        cov += np.einsum("npk,npl->pkl", zc, zc)
    cov /= max(1, n_tr_s)
    _, eigvecs = np.linalg.eigh(cov)  # ascending eigenvalues -> index -1 is PC1
    W_pc1 = eigvecs[:, :, -1].astype(np.float32)  # (P, 4)

    sent_s_A = np.empty((N_sent, P), dtype=np.float32)
    sent_s_B = np.empty((N_sent, P), dtype=np.float32)
    sent_r_A = np.empty((N_sent, P), dtype=np.float32)
    sent_r_B = np.empty((N_sent, P), dtype=np.float32)
    for s0 in range(0, N_sent, 4096):
        s1 = min(N_sent, s0 + 4096)
        sent_s_A[s0:s1] = np.einsum("npk,pk->np", Za[s0:s1], W_pc1)
        sent_s_B[s0:s1] = np.einsum("npk,pk->np", Zb[s0:s1], W_pc1)
        sent_r_A[s0:s1] = np.linalg.norm(Za[s0:s1], axis=2)
        sent_r_B[s0:s1] = np.linalg.norm(Zb[s0:s1], axis=2)

    # Verify positive cross-model sign agreement on unlabeled Discovery-Train sentences!
    pc1_tr_corrs = np.zeros(P, dtype=np.float64)
    for p in range(P):
        a0 = sent_s_A[tr_sent_idx, p].astype(np.float64)
        b0 = sent_s_B[tr_sent_idx, p].astype(np.float64)
        r0 = float(np.corrcoef(a0, b0)[0, 1]) if (np.std(a0) > 1e-9 and np.std(b0) > 1e-9) else 0.0
        if r0 < 0.0:
            sent_s_B[:, p] = -sent_s_B[:, p]
            r0 = -r0
        pc1_tr_corrs[p] = r0

    # Trajectory-averaged 4D block states (N, P, 4) float32 for direct kappa(x) manifold stretch!
    Z4_mean_A = _pool_4d_mean_frugal(Za, offsets)
    Z4_mean_B = _pool_4d_mean_frugal(Zb, offsets)
    pre_A.pop("Z_plat", None)
    pre_B.pop("Z_plat", None)
    del Za, Zb
    gc.collect()

    # Pool signed s and energy r across Opening / Mid / Late / Full
    sA_op, sA_md, sA_lt, sA_fl = _pool_phases_vectorized(sent_s_A, offsets)
    sB_op, sB_md, sB_lt, sB_fl = _pool_phases_vectorized(sent_s_B, offsets)
    rA_op, rA_md, rA_lt, rA_fl = _pool_phases_vectorized(sent_r_A, offsets)
    rB_op, rB_md, rB_lt, rB_fl = _pool_phases_vectorized(sent_r_B, offsets)

    # Top-16 Platonic blocks ranked PURELY by unlabeled Discovery-Train Procrustes score (zero Delta labels!)
    unlab_scores = [
        float(r.get("rho_act_train", 0.0)) * float(r.get("subspace_cos_train", 0.0))
        for r in platonic_pairs
    ]
    top16_idx = list(np.argsort(-np.asarray(unlab_scores))[:16])

    # Standardize top-16 sentence energies on Discovery-Train before lag-1 Markov product
    r16_A = sent_r_A[:, top16_idx].astype(np.float64)
    r16_B = sent_r_B[:, top16_idx].astype(np.float64)
    r16_A_z = (r16_A - r16_A[tr_sent_idx].mean(0, keepdims=True)) / np.clip(r16_A[tr_sent_idx].std(0, keepdims=True), 1e-8, None)
    r16_B_z = (r16_B - r16_B[tr_sent_idx].mean(0, keepdims=True)) / np.clip(r16_B[tr_sent_idx].std(0, keepdims=True), 1e-8, None)
    r16_A_pos = np.maximum(0.0, r16_A_z + 1.5)
    r16_B_pos = np.maximum(0.0, r16_B_z + 1.5)

    M_A = np.zeros((N, 16 * 16), dtype=np.float64)
    M_B = np.zeros((N, 16 * 16), dtype=np.float64)
    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        T = s1 - s0
        if T >= 2:
            M_A[tid] = ((r16_A_pos[s0 : s1 - 1].T @ r16_A_pos[s0 + 1 : s1]) / (T - 1)).ravel()
            M_B[tid] = ((r16_B_pos[s0 : s1 - 1].T @ r16_B_pos[s0 + 1 : s1]) / (T - 1)).ravel()

    # Early-to-late phase shifts on top-16 Platonic blocks (signed + energy)
    shift_s_A = sA_lt[:, top16_idx] - sA_op[:, top16_idx]
    shift_s_B = sB_lt[:, top16_idx] - sB_op[:, top16_idx]
    shift_r_A = rA_lt[:, top16_idx] - rA_op[:, top16_idx]
    shift_r_B = rB_lt[:, top16_idx] - rB_op[:, top16_idx]

    # --- Family III (Tier 2): Unsupervised Within-OP Topic-Cancelled Regularized CCA ---
    cca_ridge = 5e-2 if (unlabeled_pairs_tr is not None and len(unlabeled_pairs_tr) > 0) else 1e-2
    cca_eval = fit_unsupervised_regularized_cca(
        pre_A["dHe_def0"],
        pre_B["dHe_def0"],
        train_tids,
        val_tids,
        unlabeled_pairs_tr=unlabeled_pairs_tr,
        unlabeled_pairs_va=unlabeled_pairs_va,
        pca_dim=64,
        ridge=cca_ridge,
        max_modes=24,
        min_val_r=0.25,
        max_val_p=1e-4,
    )
    cca_close = fit_unsupervised_regularized_cca(
        pre_A["dclose"],
        pre_B["dclose"],
        train_tids,
        val_tids,
        unlabeled_pairs_tr=unlabeled_pairs_tr,
        unlabeled_pairs_va=unlabeled_pairs_va,
        pca_dim=64,
        ridge=cca_ridge,
        max_modes=12,
        min_val_r=0.25,
        max_val_p=1e-4,
    )
    pre_A.pop("dclose", None)
    pre_B.pop("dclose", None)

    # --- Assemble Unified Feature Matrices (X_A_raw, X_B_raw) + Rich Metadata ---
    blocks_A: list[np.ndarray] = []
    blocks_B: list[np.ndarray] = []
    feat_names: list[str] = []
    feat_meta: dict[str, dict[str, Any]] = {}

    # Family I (4)
    blocks_A.append(K_A)
    blocks_B.append(K_B)
    for k_i, kn in enumerate(k_names):
        feat_names.append(kn)
        feat_meta[kn] = {"family": "family1_kinematics", "tier": 0, "is_static_pool": False}

    # Family II: Velocity BSF Operators (272 x 2 x 4)
    vel_specs = [
        ("signed", "open", sA_op, sB_op, False),
        ("signed", "mid", sA_md, sB_md, False),
        ("signed", "late", sA_lt, sB_lt, False),
        ("signed", "full", sA_fl, sB_fl, True),
        ("energy", "open", rA_op, rB_op, False),
        ("energy", "mid", rA_md, rB_md, False),
        ("energy", "late", rA_lt, rB_lt, False),
        ("energy", "full", rA_fl, rB_fl, True),
    ]
    for skind, phase, matA, matB, is_stat in vel_specs:
        blocks_A.append(matA)
        blocks_B.append(matB)
        tag = "s" if skind == "signed" else "r"
        for p_i in range(P):
            ga, gb = ids_a[p_i], ids_b[p_i]
            fn = f"P{p_i + 1:03d}_A{ga}_B{gb}_{tag}_{phase}"
            feat_names.append(fn)
            feat_meta[fn] = {
                "family": "tier1_velocity",
                "tier": 1,
                "plat_idx": p_i,
                "block_a": ga,
                "block_b": gb,
                "stat_kind": skind,
                "phase": phase,
                "is_static_pool": is_stat,
            }

    # Family II: Top-16 Phase Shifts (32)
    blocks_A.extend([shift_s_A, shift_r_A])
    blocks_B.extend([shift_s_B, shift_r_B])
    for skind, tag in (("signed", "s"), ("energy", "r")):
        for loc_i, p_i in enumerate(top16_idx):
            ga, gb = ids_a[p_i], ids_b[p_i]
            fn = f"P{p_i + 1:03d}_A{ga}_B{gb}_{tag}_shift_late_open"
            feat_names.append(fn)
            feat_meta[fn] = {
                "family": "tier1_velocity",
                "tier": 1,
                "plat_idx": p_i,
                "block_a": ga,
                "block_b": gb,
                "stat_kind": skind,
                "phase": "shift",
                "is_static_pool": False,
            }

    # Family II: Top-16 Markov Lag-1 Transitions (256)
    blocks_A.append(M_A)
    blocks_B.append(M_B)
    for ia, pi in enumerate(top16_idx):
        for ib, pj in enumerate(top16_idx):
            fn = f"M_P{pi + 1:03d}_to_P{pj + 1:03d}"
            feat_names.append(fn)
            feat_meta[fn] = {
                "family": "tier1_markov",
                "tier": 1,
                "plat_idx_p": pi,
                "plat_idx_q": pj,
                "is_static_pool": False,
            }

    # Family III: Regularized CCA Belief-Shift Modes (eval_cca + close_cca)
    if cca_eval["n_kept"] > 0:
        blocks_A.append(cca_eval["Z_A"])
        blocks_B.append(cca_eval["Z_B"])
        for m_i in range(cca_eval["n_kept"]):
            fn = f"eval_cca_{m_i + 1:02d}"
            feat_names.append(fn)
            feat_meta[fn] = {
                "family": "tier2_eval_cca",
                "tier": 2,
                "cca_idx": m_i,
                "is_static_pool": True,
                "canon_corr_val": cca_eval["mode_stats"][m_i]["canon_corr_val"],
            }

    if cca_close["n_kept"] > 0:
        blocks_A.append(cca_close["Z_A"])
        blocks_B.append(cca_close["Z_B"])
        for m_i in range(cca_close["n_kept"]):
            fn = f"close_cca_{m_i + 1:02d}"
            feat_names.append(fn)
            feat_meta[fn] = {
                "family": "tier2_close_cca",
                "tier": 2,
                "cca_idx": m_i,
                "is_static_pool": False,
                "canon_corr_val": cca_close["mode_stats"][m_i]["canon_corr_val"],
            }

    X_A_raw = np.hstack(blocks_A)
    X_B_raw = np.hstack(blocks_B)

    # Unsupervised Peel-0 residualization of ALL coordinate columns strictly on Discovery-Train
    X_A_res, peel0_coord_corr_A = _residualize_against_peel0(X_A_raw, C_traj_A, train_tids, alpha=1.0)
    X_B_res, peel0_coord_corr_B = _residualize_against_peel0(X_B_raw, C_traj_B, train_tids, alpha=1.0)
    del X_A_raw, X_B_raw

    # Strictly per-model Discovery-Train z-standardization (ZERO Val/OPTIMA/Parkinson's stats!)
    mu_A = X_A_res[train_tids].mean(axis=0, keepdims=True)
    sd_A = np.clip(X_A_res[train_tids].std(axis=0, keepdims=True), 1e-8, None)
    mu_B = X_B_res[train_tids].mean(axis=0, keepdims=True)
    sd_B = np.clip(X_B_res[train_tids].std(axis=0, keepdims=True), 1e-8, None)

    X_A = (X_A_res - mu_A) / sd_A
    X_B = (X_B_res - mu_B) / sd_B
    del X_A_res, X_B_res
    X_cons = 0.5 * (X_A + X_B)

    # Unlabeled cross-model Pearson correlations on Discovery-Train & Discovery-Val
    r_ab_tr_raw = np.mean(X_A[train_tids] * X_B[train_tids], axis=0)
    if unlabeled_pairs_tr is not None and len(unlabeled_pairs_tr) > 0:
        p_tr_c = np.sort(np.asarray(unlabeled_pairs_tr, dtype=np.int64), axis=1)
        dA_t = X_A[p_tr_c[:, 0]] - X_A[p_tr_c[:, 1]]
        dB_t = X_B[p_tr_c[:, 0]] - X_B[p_tr_c[:, 1]]
        r_ab_tr = np.sum(dA_t * dB_t, axis=0) / np.clip(
            np.linalg.norm(dA_t, axis=0) * np.linalg.norm(dB_t, axis=0), 1e-12, None
        )
    else:
        r_ab_tr = r_ab_tr_raw

    Xa_v = X_A[val_tids] - X_A[val_tids].mean(axis=0, keepdims=True)
    Xb_v = X_B[val_tids] - X_B[val_tids].mean(axis=0, keepdims=True)
    r_ab_va = np.sum(Xa_v * Xb_v, axis=0) / np.clip(
        np.linalg.norm(Xa_v, axis=0) * np.linalg.norm(Xb_v, axis=0), 1e-12, None
    )

    # --- Non-Platonic Model-Specific Residual Bank (for Gate 4 Cross-Species Control!) ---
    def _residual_pca(Y: np.ndarray, axes: np.ndarray, n_comp: int = 24) -> np.ndarray:
        Yc = Y.astype(np.float64) - Y[train_tids].mean(axis=0, keepdims=True)
        if axes.shape[1] > 0:
            Q_pl, _ = np.linalg.qr(axes, mode="reduced")
            Y_res = Yc - (Yc @ Q_pl) @ Q_pl.T
        else:
            Y_res = Yc
        _, _, Vt = np.linalg.svd(Y_res[train_tids], full_matrices=False)
        Z = Y_res @ Vt[:n_comp].T
        return (Z - Z[train_tids].mean(0, keepdims=True)) / np.clip(Z[train_tids].std(0, keepdims=True), 1e-8, None)

    np_eval_A = _residual_pca(pre_A["dHe_def0"], cca_eval["A_axes"], n_comp=24)
    np_eval_B = _residual_pca(pre_B["dHe_def0"], cca_eval["B_axes"], n_comp=24)

    rnp_a_res, _ = _residualize_against_peel0(pre_A["rnp_fl"], C_traj_A, train_tids, alpha=1.0)
    rnp_b_res, _ = _residualize_against_peel0(pre_B["rnp_fl"], C_traj_B, train_tids, alpha=1.0)
    rnp_a_z = (rnp_a_res - rnp_a_res[train_tids].mean(0, keepdims=True)) / np.clip(rnp_a_res[train_tids].std(0, keepdims=True), 1e-8, None)
    rnp_b_z = (rnp_b_res - rnp_b_res[train_tids].mean(0, keepdims=True)) / np.clip(rnp_b_res[train_tids].std(0, keepdims=True), 1e-8, None)

    n_np_blk = rnp_a_z.shape[1]
    X_nonplat_A = np.hstack([np_eval_A, rnp_a_z])
    X_nonplat_B = np.hstack([np_eval_B, rnp_b_z])
    nonplat_names = [f"nonplat_eval_pc{i + 1:02d}" for i in range(24)] + [
        f"nonplat_vel_blk{i + 1:02d}" for i in range(n_np_blk)
    ]

    return {
        "X_A": X_A,
        "X_B": X_B,
        "X_cons": X_cons,
        "feat_names": feat_names,
        "feat_meta": feat_meta,
        "r_ab_train": r_ab_tr,
        "r_ab_val": r_ab_va,
        "peel0_coord_max_corr_A": round(peel0_coord_corr_A, 6),
        "peel0_coord_max_corr_B": round(peel0_coord_corr_B, 6),
        "cca_eval": cca_eval,
        "cca_close": cca_close,
        "Z4_mean_A": Z4_mean_A,
        "Z4_mean_B": Z4_mean_B,
        "sent_s_A": sent_s_A,
        "sent_s_B": sent_s_B,
        "sent_r_A": sent_r_A,
        "sent_r_B": sent_r_B,
        "top16_idx": top16_idx,
        "pc1_tr_corrs_min": float(np.min(pc1_tr_corrs)),
        "pc1_tr_corrs_mean": float(np.mean(pc1_tr_corrs)),
        "X_nonplat_A": X_nonplat_A,
        "X_nonplat_B": X_nonplat_B,
        "nonplat_names": nonplat_names,
    }


# ---------------------------------------------------------------------------
# 3. Direct Platonic kappa(x) Kinks & Bootstrap-Stable White-Box Compiler
# ---------------------------------------------------------------------------


def compute_platonic_coordinate_kappa(
    j: int,
    *,
    X_fit: np.ndarray,
    feat_names: list[str],
    feat_meta: dict[str, dict[str, Any]],
    train_tids: np.ndarray,
    Z4_mean_A: np.ndarray,
    Z4_mean_B: np.ndarray | None,
    Z_cca_A: np.ndarray,
    Z_cca_B: np.ndarray | None,
    source_model: str = "consensus",
) -> dict[str, Any]:
    """Compute direct local-linear Manifold Capacity Stretch kappa(x) for Platonic coordinate j."""
    x_tr = X_fit[train_tids, j]
    cname = feat_names[j]
    meta = feat_meta.get(cname, {})
    fam = str(meta.get("family", ""))

    if fam == "tier1_velocity" and "plat_idx" in meta:
        p = int(meta["plat_idx"])
        Za = Z4_mean_A[train_tids, p, :]
        Zb = Z4_mean_B[train_tids, p, :] if Z4_mean_B is not None else None
    elif fam == "tier1_markov" and "plat_idx_p" in meta and "plat_idx_q" in meta:
        ip, iq = int(meta["plat_idx_p"]), int(meta["plat_idx_q"])
        Za = np.hstack([Z4_mean_A[train_tids, ip, :], Z4_mean_A[train_tids, iq, :]])
        Zb = (
            np.hstack([Z4_mean_B[train_tids, ip, :], Z4_mean_B[train_tids, iq, :]])
            if Z4_mean_B is not None
            else None
        )
    else:
        Za = Z_cca_A[train_tids] if Z_cca_A.shape[1] > 0 else Z4_mean_A[train_tids, 0, :]
        Zb = (Z_cca_B[train_tids] if (Z_cca_B is not None and Z_cca_B.shape[1] > 0) else None)

    if source_model == "qwen":
        k_res = compute_manifold_stretch_kappa(x_tr, Za, None, n_grid=64, bw_frac=0.18, q_lo=0.10, q_hi=0.90)
    elif source_model == "granite" and Zb is not None:
        k_res = compute_manifold_stretch_kappa(x_tr, Zb, None, n_grid=64, bw_frac=0.18, q_lo=0.10, q_hi=0.90)
    else:
        k_res = compute_manifold_stretch_kappa(x_tr, Za, Zb, n_grid=64, bw_frac=0.18, q_lo=0.10, q_hi=0.90)

    # Smooth kink scale on standardized coordinates so sigmoid transitions cleanly across interior bulk
    iqr = float(np.quantile(x_tr, 0.75) - np.quantile(x_tr, 0.25))
    std = float(np.std(x_tr))
    k_res["scale"] = float(max(0.55 * iqr, 0.45 * std, 0.25))
    return k_res


def _eval_basis_matrix(
    X: np.ndarray,
    sel_idx: list[int],
    kink_specs: list[dict[str, Any]],
    mode: str = "linear",
) -> np.ndarray:
    """Transform N x K selected Platonic coordinates under linear, kappa-sigmoid, or median-split basis."""
    N = X.shape[0]
    K = len(sel_idx)
    Phi = np.zeros((N, K), dtype=np.float64)
    for k, (j, ks) in enumerate(zip(sel_idx, kink_specs)):
        x = X[:, j]
        if mode == "linear":
            Phi[:, k] = x
        elif mode == "sigmoid":
            z = np.clip((x - float(ks["kink_x"])) / max(float(ks["scale"]), 1e-6), -35.0, 35.0)
            Phi[:, k] = 1.0 / (1.0 + np.exp(-z))
        elif mode == "median_split":
            Phi[:, k] = (x > float(ks["median_x"])).astype(np.float64)
        else:
            raise ValueError(mode)
    return Phi


def _apply_whitebox_model(
    X_eval: np.ndarray,
    model_spec: dict[str, Any],
    name_to_j: dict[str, int],
) -> np.ndarray:
    """Evaluate a locked <= 12-weight white-box Platonic rule on any model's coordinate matrix X_eval."""
    terms = model_spec["terms"]
    interactions = model_spec.get("interactions", [])
    N = X_eval.shape[0]
    K = len(terms)
    Phi = np.zeros((N, K), dtype=np.float64)
    w_main = np.zeros(K, dtype=np.float64)
    for k, t in enumerate(terms):
        j = name_to_j[t["feature"]]
        x = X_eval[:, j]
        basis = t.get("basis", "linear")
        if basis == "sigmoid":
            z = np.clip((x - float(t["kink_x"])) / max(float(t["scale"]), 1e-6), -35.0, 35.0)
            Phi[:, k] = 1.0 / (1.0 + np.exp(-z))
        elif basis == "median_split":
            Phi[:, k] = (x > float(t["median_x"])).astype(np.float64)
        else:
            Phi[:, k] = x
        w_main[k] = float(t["weight"])

    scores = Phi @ w_main
    for it in interactions:
        ia, ib, w = int(it["term_a"]), int(it["term_b"]), float(it["weight"])
        scores = scores + w * (Phi[:, ia] * Phi[:, ib])
    return scores


def fit_platonic_whitebox_rule(
    X_fit: np.ndarray,
    idx_tr: np.ndarray,
    conv_groups_tr: np.ndarray,
    train_tids: np.ndarray,
    feat_names: list[str],
    feat_meta: dict[str, dict[str, Any]],
    eligible_idx: list[int],
    *,
    Z4_mean_A: np.ndarray | None = None,
    Z4_mean_B: np.ndarray | None = None,
    Z_cca_A: np.ndarray | None = None,
    Z_cca_B: np.ndarray | None = None,
    source_model: str = "consensus",
    max_main: int = 10,
    max_total_weights: int = 12,
    max_corr: float = 0.50,
    n_boot: int = 200,
    c_grid: tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25),
    basis_mode: str = "auto",  # "auto" (CV linear vs sigmoid), "sigmoid", "linear", "median_split"
    allow_interactions: bool = True,
    fixed_k: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap-stability selection + strongly-shrunk antisymmetric white-box fitter (strictly Discovery-Train!).

    Guarantees:
      - Zero access to Discovery-Val, OPTIMA, or Parkinson's A/B.
      - Exact antisymmetry score(A, B) = -score(B, A) via fit_intercept=False on [D, -D].
      - <= max_total_weights (<= 12) total weights, pairwise |r| <= 0.50 redundancy pruning.
      - Quadratic interactions added ONLY if >= 80% bootstrap sign stability AND >= +0.75 pp
        improvement on 5-fold conversation-grouped Discovery-Train CV!
    """
    rng = np.random.default_rng(seed)
    n_pairs = len(idx_tr)
    elig = np.asarray(eligible_idx, dtype=np.int64)
    D_elig = X_fit[idx_tr[:, 0]][:, elig] - X_fit[idx_tr[:, 1]][:, elig]  # (n_pairs, M_elig)
    M_elig = len(elig)

    # 1. 200 conversation-grouped bootstrap resamples on Discovery-Train
    uniq_groups = np.unique(conv_groups_tr)
    # Fast mapping since each Discovery-Train pair has a unique conversation_id (verify general case too)
    if len(uniq_groups) == n_pairs:
        boot_idx = rng.integers(0, n_pairs, size=(n_boot, n_pairs))
        # Vectorized t-stats across all 200 bootstrap draws!
        t_boot = np.zeros((n_boot, M_elig), dtype=np.float64)
        for b in range(n_boot):
            Db = D_elig[boot_idx[b]]
            mb = Db.mean(axis=0)
            sb = np.clip(Db.std(axis=0, ddof=1), 1e-8, None)
            t_boot[b] = mb / (sb / math.sqrt(n_pairs))
    else:
        g_to_rows = {g: np.where(conv_groups_tr == g)[0] for g in uniq_groups}
        t_boot = np.zeros((n_boot, M_elig), dtype=np.float64)
        for b in range(n_boot):
            chosen_g = rng.choice(uniq_groups, size=len(uniq_groups), replace=True)
            rows = np.concatenate([g_to_rows[g] for g in chosen_g])
            Db = D_elig[rows]
            mb = Db.mean(axis=0)
            sb = np.clip(Db.std(axis=0, ddof=1), 1e-8, None)
            t_boot[b] = mb / (sb / math.sqrt(len(rows)))

    mean_t = t_boot.mean(axis=0)
    sign_stab = np.maximum(np.mean(t_boot > 0.0, axis=0), np.mean(t_boot < 0.0, axis=0))

    # 2. Bootstrap L1 / Elastic-Net selection frequencies on top-64 t-screened candidates
    n_screen = min(64, M_elig)
    # Apply mild family-size multiplicity penalty (sqrt(log(family_size))) to prevent 2,400-feature winner's curse!
    fam_counts: dict[str, int] = {}
    for j in elig:
        fam = str(feat_meta.get(feat_names[int(j)], {}).get("family", "other"))
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
    mult_pen = np.array(
        [
            1.0 / math.sqrt(1.0 + 0.35 * math.log(max(1, fam_counts[str(feat_meta.get(feat_names[int(j)], {}).get("family", "other"))])))
            for j in elig
        ],
        dtype=np.float64,
    )
    pre_score = np.abs(mean_t) * sign_stab * mult_pen
    top_screen = np.argsort(-pre_score)[:n_screen]

    elnet_freq = np.zeros(M_elig, dtype=np.float64)
    n_en_boot = 40
    D_scr = D_elig[:, top_screen]
    y_sym = np.concatenate([np.ones(n_pairs), np.zeros(n_pairs)])
    for b in range(n_en_boot):
        bi = rng.integers(0, n_pairs, size=n_pairs)
        Db = D_scr[bi]
        X_sym = np.vstack([Db, -Db])
        clf = LogisticRegression(
            solver="saga",
            l1_ratio=0.5,
            C=0.05,
            fit_intercept=False,
            max_iter=200,
            random_state=seed + b,
        )
        clf.fit(X_sym, y_sym)
        active = np.abs(clf.coef_[0]) > 1e-4
        elnet_freq[top_screen[active]] += 1.0 / n_en_boot

    # Combined bootstrap stability score (strictly on Discovery-Train!)
    comb_score = pre_score * (0.45 + 0.55 * elnet_freq)
    rank_local = np.argsort(-comb_score)

    # 3. Redundancy-pruned ranked pool (|r(x_i, x_j)| <= max_corr on Discovery-Train)
    X_tr_traj = X_fit[train_tids]
    pruned_pool: list[tuple[int, int]] = []  # (global_j, local_idx)
    max_pool_size = min(max_total_weights, M_elig)
    for loc_i in rank_local:
        gj = int(elig[int(loc_i)])
        if len(pruned_pool) >= max_pool_size:
            break
        ok = True
        for prev_gj, _ in pruned_pool:
            r = float(np.corrcoef(X_tr_traj[:, gj], X_tr_traj[:, prev_gj])[0, 1])
            if not np.isfinite(r) or abs(r) > max_corr:
                ok = False
                break
        if ok:
            pruned_pool.append((gj, int(loc_i)))

    # 4. Precompute direct local-linear kappa(x) specs for every candidate in pruned_pool (strictly Discovery-Train!)
    pool_kinks: list[dict[str, Any]] = []
    for gj, _ in pruned_pool:
        if Z4_mean_A is not None and Z_cca_A is not None:
            ks = compute_platonic_coordinate_kappa(
                gj,
                X_fit=X_fit,
                feat_names=feat_names,
                feat_meta=feat_meta,
                train_tids=train_tids,
                Z4_mean_A=Z4_mean_A,
                Z4_mean_B=Z4_mean_B,
                Z_cca_A=Z_cca_A,
                Z_cca_B=Z_cca_B,
                source_model=source_model,
            )
        else:
            x_tr = X_tr_traj[:, gj]
            iqr = float(np.quantile(x_tr, 0.75) - np.quantile(x_tr, 0.25))
            std = float(np.std(x_tr))
            ks = {
                "kink_x": float(np.median(x_tr)),
                "median_x": float(np.median(x_tr)),
                "scale": float(max(0.55 * iqr, 0.45 * std, 0.25)),
                "peak_ratio": 1.0,
            }
        pool_kinks.append(ks)

    # 5. Conversation-grouped 5-fold CV strictly on Discovery-Train over k in {4..max_main} & C in c_grid
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(idx_tr, groups=conv_groups_tr))

    if fixed_k is not None:
        k_grid = [min(fixed_k, len(pruned_pool))]
    else:
        k_grid = sorted({k for k in (4, 6, 8, 10, min(max_total_weights, max_main + 2)) if 1 <= k <= len(pruned_pool)})
        if not k_grid:
            k_grid = [len(pruned_pool)]

    modes_to_try = ["sigmoid", "linear"] if basis_mode == "auto" else [basis_mode]

    def _cv_eval(M_all: np.ndarray, C: float) -> float:
        D_m = M_all[idx_tr[:, 0]] - M_all[idx_tr[:, 1]]
        wrs = []
        for ti, vi in folds:
            Dt, Dv = D_m[ti], D_m[vi]
            sd = np.clip(np.std(Dt, axis=0, keepdims=True), 1e-6, None)
            Xt = np.vstack([Dt / sd, -Dt / sd])
            yt = np.concatenate([np.ones(len(Dt)), np.zeros(len(Dt))])
            clf = LogisticRegression(C=C, fit_intercept=False, max_iter=600, random_state=seed)
            clf.fit(Xt, yt)
            w_raw = clf.coef_[0] / sd[0]
            sv = Dv @ w_raw
            wrs.append(float(np.mean(sv > 0.0) + 0.5 * np.mean(sv == 0.0)))
        return float(np.mean(wrs))

    best_cv = -1.0
    best_cfg = (k_grid[0], modes_to_try[0], c_grid[0])
    for k_cnt in k_grid:
        sel_j = [p[0] for p in pruned_pool[:k_cnt]]
        sel_k = pool_kinks[:k_cnt]
        for bmode in modes_to_try:
            Phi_k = _eval_basis_matrix(X_fit, sel_j, sel_k, mode=bmode)
            for C in c_grid:
                cv_wr = _cv_eval(Phi_k, C)
                # Mild parsimony tie-breaker favoring simpler k and stronger shrinkage
                adj = cv_wr - 0.0003 * k_cnt
                if adj > best_cv:
                    best_cv = adj
                    best_cfg = (k_cnt, bmode, C)

    best_k, best_bmode, best_C = best_cfg
    sel_pool = pruned_pool[:best_k]
    sel_j = [p[0] for p in sel_pool]
    sel_loc = [p[1] for p in sel_pool]
    sel_kinks = pool_kinks[:best_k]
    Phi_main = _eval_basis_matrix(X_fit, sel_j, sel_kinks, mode=best_bmode)
    base_cv = _cv_eval(Phi_main, best_C)

    # 6. Optional <= 2 pairwise interactions ONLY if >= 80% bootstrap sign stability AND >= +0.75 pp CV gain!
    chosen_ints: list[tuple[int, int]] = []
    final_cv = base_cv
    if allow_interactions and best_k >= 2 and best_k < max_total_weights:
        max_add = min(2, max_total_weights - best_k)
        cand_ints: list[tuple[float, float, tuple[int, int]]] = []
        for ia, ib in itertools.combinations(range(best_k), 2):
            prod = Phi_main[:, ia] * Phi_main[:, ib]
            dp = prod[idx_tr[:, 0]] - prod[idx_tr[:, 1]]
            # Check bootstrap sign stability across 200 draws
            b_means = np.array([dp[rng.integers(0, n_pairs, size=n_pairs)].mean() for _ in range(n_boot)])
            stab_p = float(max(np.mean(b_means > 0.0), np.mean(b_means < 0.0)))
            if stab_p >= 0.80:
                t_p = abs(float(dp.mean() / max(dp.std(ddof=1) / math.sqrt(n_pairs), 1e-8)))
                cand_ints.append((t_p, stab_p, (ia, ib)))
        cand_ints.sort(key=lambda t: -t[0])
        top_ints = [pair for _, _, pair in cand_ints[:5]]

        best_int_cv = base_cv
        best_int_set: list[tuple[int, int]] = []
        subsets: list[tuple[tuple[int, int], ...]] = [(p,) for p in top_ints]
        if max_add >= 2:
            subsets.extend(itertools.combinations(top_ints, 2))
        for s_int in subsets:
            cols = [Phi_main] + [(Phi_main[:, ia] * Phi_main[:, ib])[:, None] for ia, ib in s_int]
            M_try = np.hstack(cols)
            cv_try = _cv_eval(M_try, best_C)
            if cv_try >= base_cv + 0.0075 and cv_try > best_int_cv:
                best_int_cv = cv_try
                best_int_set = list(s_int)
        chosen_ints = best_int_set
        final_cv = best_int_cv

    # 7. Final fit strictly on Discovery-Train Same-OP pairs (exact antisymmetry: fit_intercept=False!)
    cols_final = [Phi_main] + [(Phi_main[:, ia] * Phi_main[:, ib])[:, None] for ia, ib in chosen_ints]
    M_final = np.hstack(cols_final)
    D_tr = M_final[idx_tr[:, 0]] - M_final[idx_tr[:, 1]]
    sd_tr = np.clip(np.std(D_tr, axis=0, keepdims=True), 1e-6, None)
    clf_final = LogisticRegression(C=best_C, fit_intercept=False, max_iter=1000, random_state=seed)
    clf_final.fit(np.vstack([D_tr / sd_tr, -D_tr / sd_tr]), y_sym)
    w_raw = (clf_final.coef_[0] / sd_tr[0]).astype(np.float64)
    w_std = clf_final.coef_[0].astype(np.float64)

    terms_spec: list[dict[str, Any]] = []
    for k_i, (gj, loc_i, ks) in enumerate(zip(sel_j, sel_loc, sel_kinks)):
        terms_spec.append(
            {
                "term_idx": k_i + 1,
                "feature": feat_names[gj],
                "family": str(feat_meta.get(feat_names[gj], {}).get("family", "other")),
                "basis": best_bmode,
                "kink_x": round(float(ks["kink_x"]), 6),
                "median_x": round(float(ks["median_x"]), 6),
                "scale": round(float(ks["scale"]), 6),
                "kappa_peak_ratio": round(float(ks.get("peak_ratio", 1.0)), 4),
                "weight": float(w_raw[k_i]),
                "weight_std": round(float(w_std[k_i]), 5),
                "bootstrap_sign_stability": round(float(sign_stab[loc_i]), 4),
                "bootstrap_select_freq": round(float(elnet_freq[loc_i]), 4),
                "bootstrap_mean_t": round(float(mean_t[loc_i]), 3),
            }
        )

    int_spec: list[dict[str, Any]] = []
    for m_i, (ia, ib) in enumerate(chosen_ints):
        int_spec.append(
            {
                "term_a": int(ia),
                "term_b": int(ib),
                "feature_a": feat_names[sel_j[ia]],
                "feature_b": feat_names[sel_j[ib]],
                "weight": float(w_raw[best_k + m_i]),
                "weight_std": round(float(w_std[best_k + m_i]), 5),
            }
        )

    return {
        "n_weights": len(terms_spec) + len(int_spec),
        "n_main_terms": len(terms_spec),
        "n_interactions": len(int_spec),
        "basis": best_bmode,
        "C": float(best_C),
        "discovery_train_cv_wr": round(float(final_cv), 4),
        "terms": terms_spec,
        "interactions": int_spec,
        "selected_indices": sel_j,
        "selected_kinks": sel_kinks,
    }


def format_whitebox_equation(model_spec: dict[str, Any], cards: list[dict[str, Any]] | None = None) -> str:
    """Render clean human-readable <= 12-weight white-box equation string."""
    parts: list[str] = []
    for t in model_spec["terms"]:
        w = float(t["weight"])
        fn = t["feature"]
        if t["basis"] == "sigmoid":
            parts.append(f"{w:+.4f}·σ(({fn} - {float(t['kink_x']):.3f})/{float(t['scale']):.3f})")
        elif t["basis"] == "median_split":
            parts.append(f"{w:+.4f}·𝟙({fn} > {float(t['median_x']):.3f})")
        else:
            parts.append(f"{w:+.4f}·{fn}")
    for it in model_spec.get("interactions", []):
        w = float(it["weight"])
        parts.append(f"{w:+.4f}·φ_{int(it['term_a']) + 1}·φ_{int(it['term_b']) + 1}")
    return "ΔScore(A, B) = s(A) - s(B),  s(x) = " + " ".join(parts)


# ---------------------------------------------------------------------------
# 4. Statistical Evaluation & Full 9-Model + Sub-Ablation Runner
# ---------------------------------------------------------------------------


def eval_split_detailed(
    scores: np.ndarray,
    pair_idx: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Same-OP paired win-rate, 95% bootstrap CI, Wilcoxon p, exact binomial p & unpaired ROC-AUC."""
    sa = np.asarray(scores[pair_idx[:, 0]], dtype=np.float64)
    sb = np.asarray(scores[pair_idx[:, 1]], dtype=np.float64)
    diff = sa - sb
    n = len(diff)
    wr = paired_win_rate(sa, sb)
    auc = unpaired_auroc(sa, sb)

    # Exact two-sided binomial p-value on strict non-tie wins
    n_pos = int(np.sum(diff > 0.0))
    n_neg = int(np.sum(diff < 0.0))
    n_nz = n_pos + n_neg
    p_binom = float(binomtest(n_pos, n_nz, 0.5, alternative="two-sided").pvalue) if n_nz > 0 else 1.0

    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 5:
        p_wilcox = float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
    else:
        p_wilcox = 1.0

    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, n, size=(n_boot, n))
    bd = diff[b_idx]
    b_wr = np.mean(bd > 0.0, axis=1) + 0.5 * np.mean(bd == 0.0, axis=1)
    lo, hi = np.quantile(b_wr, [0.025, 0.975])

    return {
        "n_pairs": int(n),
        "paired_win_rate": round(float(wr), 4),
        "win_rate_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "unpaired_auroc": round(float(auc), 4),
        "p_wilcoxon": float(p_wilcox),
        "p_binom": float(p_binom),
        "abs_dev_from_50": round(abs(float(wr) - 0.5), 4),
    }


def paired_model_contrast(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    pair_idx: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap delta_wr = WR(model_a) - WR(model_b) on identical Same-OP pairs."""
    da = scores_a[pair_idx[:, 0]] - scores_a[pair_idx[:, 1]]
    db = scores_b[pair_idx[:, 0]] - scores_b[pair_idx[:, 1]]
    wa = np.where(da > 0.0, 1.0, np.where(da == 0.0, 0.5, 0.0))
    wb = np.where(db > 0.0, 1.0, np.where(db == 0.0, 0.5, 0.0))
    delta = wa - wb
    obs = float(np.mean(delta))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    boot = np.mean(delta[idx], axis=1)
    p_one = float((np.sum(boot <= 0.0) + 1.0) / (n_boot + 1.0)) if obs >= 0 else float((np.sum(boot >= 0.0) + 1.0) / (n_boot + 1.0))
    p_two = min(1.0, 2.0 * p_one)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "delta_wr": round(obs, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_value": float(p_two),
    }


def run_platonic_coordinate_experiment(
    config_path: str | Path = ROOT / "configs" / "belief_kinematics_primary.yaml",
    out_dir: str | Path = PLATONIC_TEST_OUT,
) -> dict[str, Any]:
    """Execute the full < 30s Zero-LLM Platonic-Coordinate White-Box Test & Cross-Species Transfer."""
    t_start = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Verify all 8 SHA-256 archive manifests first!
    archive_counts = verify_all_8_archives()
    cfg = load_config(config_path)
    src_dir = Path(cfg["out"])
    seed = int(cfg.get("seed", 42))

    # 2. Load cached cohorts, trajectory splits, hidden states & BSFs (ZERO HuggingFace LLM loading!)
    splits = get_split_trajectory_ids(cfg)
    key_to_tid = splits["key_to_tid"]
    train_tids = np.asarray(splits["train_tids"], dtype=np.int64)
    val_tids = np.asarray(splits["val_tids"], dtype=np.int64)

    disc = read_jsonl(src_dir / "discovery_pairs.jsonl")
    optima = read_jsonl(src_dir / "optima_pairs.jsonl")
    pa_pairs = read_jsonl(src_dir / "parkinsons_a_pairs.jsonl")
    pb_pairs = read_jsonl(src_dir / "parkinsons_b_pairs.jsonl")
    disc_tr = [p for p in disc if p["split"] == "train"]
    disc_va = [p for p in disc if p["split"] == "val"]

    def _pair_tids(pairs: list[dict[str, Any]], ka: str, kb: str) -> np.ndarray:
        rows = []
        for p in pairs:
            ca = p[ka].get("conversation_id", p["conversation_id"])
            cb = p[kb].get("conversation_id", p["conversation_id"])
            rows.append([key_to_tid[f"{ca}__{p[ka]['reply_id']}"], key_to_tid[f"{cb}__{p[kb]['reply_id']}"]])
        return np.asarray(rows, dtype=np.int64)

    idx_tr = _pair_tids(disc_tr, "win", "lose")
    idx_va = _pair_tids(disc_va, "win", "lose")
    idx_opt = _pair_tids(optima, "win", "lose")
    idx_heldout = np.vstack([idx_va, idx_opt])
    idx_pa = _pair_tids(pa_pairs, "pseudo_pos", "pseudo_neg")
    idx_pb = _pair_tids(pb_pairs, "pseudo_pos", "pseudo_neg")
    conv_groups_tr = np.asarray([p["conversation_id"] for p in disc_tr])

    # Text lookup for Peel-0 confounds, Baseline_Tan2016, Regex v1 & Operator Cards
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

    # Load metadata & Platonic block IDs before streaming each model's cached npz sequentially
    plat_summary = read_json(src_dir / "platonic_bsf_summary.json")
    platonic_pairs = plat_summary["platonic"]["platonic_pairs"]
    non_plat_a = plat_summary["platonic"]["non_platonic_blocks_a"]
    ids_a = [int(r["block_a"]) for r in platonic_pairs]
    ids_b = [int(r["block_b"]) for r in platonic_pairs]
    n_blocks_b = int(plat_summary.get("bsf_granite", {}).get("n_blocks", 384))
    used_b_set = set(ids_b)
    non_plat_b = [g for g in range(n_blocks_b) if g not in used_b_set]
    n_np_blk = min(len(non_plat_a), len(non_plat_b), 48)
    np_a_ids = [int(g) for g in non_plat_a[:n_np_blk]]
    np_b_ids = [int(g) for g in non_plat_b[:n_np_blk]]

    # Read offsets & entropies without decompressing H_sents
    with np.load(src_dir / "activations_qwen" / "trajectory_states.npz") as da_meta:
        offsets = da_meta["offsets"].copy()
        sent_ent_A = da_meta["sent_entropy"].copy()
    with np.load(src_dir / "activations_granite" / "trajectory_states.npz") as db_meta:
        sent_ent_B = db_meta["sent_entropy"].copy()

    N = len(offsets) - 1
    N_sent = int(offsets[-1])
    tr_sent_idx = np.concatenate([np.arange(int(offsets[t]), int(offsets[t + 1])) for t in train_tids])

    C_traj_A = np.zeros((N, len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)
    C_traj_B = np.zeros((N, len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)
    C_sent_A = np.zeros((N_sent, len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)
    C_sent_B = np.zeros((N_sent, len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)

    for tid in range(N):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        op_txt, rep_txt, sents = text_by_tid[tid]
        p0_base = extract_peel0_confounds(op_txt, rep_txt, sents, mean_tok_entropy=0.0)
        row_a = [p0_base[k] for k in PEEL0_CONFOUND_NAMES]
        row_b = list(row_a)
        row_a[-1] = float(sent_ent_A[s0:s1].mean())
        row_b[-1] = float(sent_ent_B[s0:s1].mean())
        C_traj_A[tid] = row_a
        C_traj_B[tid] = row_b
        C_sent_A[s0:s1] = row_a
        C_sent_A[s0:s1, -1] = sent_ent_A[s0:s1]
        C_sent_B[s0:s1] = row_b
        C_sent_B[s0:s1, -1] = sent_ent_B[s0:s1]
    del sent_ent_A, sent_ent_B

    # 3. Stream Qwen3-4B then Granite-3.1-2B sequentially through Peel-0 + BSF projection (Peak RSS <= 2.5 GB!)
    pre_A = _extract_model_prebank(
        src_dir / "activations_qwen" / "trajectory_states.npz",
        src_dir / "bsf_qwen.pt",
        ids_a,
        np_a_ids,
        offsets,
        C_sent_A,
        C_traj_A,
        tr_sent_idx,
        train_tids,
    )
    del C_sent_A
    gc.collect()

    pre_B = _extract_model_prebank(
        src_dir / "activations_granite" / "trajectory_states.npz",
        src_dir / "bsf_granite.pt",
        ids_b,
        np_b_ids,
        offsets,
        C_sent_B,
        C_traj_B,
        tr_sent_idx,
        train_tids,
    )
    del C_sent_B
    gc.collect()

    peel0_residuals = {
        "qwen": pre_A["residuals"],
        "granite": pre_B["residuals"],
    }

    # 4. Build 100% Unsupervised Cross-Model Platonic Coordinate Bank (ZERO Delta labels!)
    bank = build_unsupervised_platonic_bank(
        pre_A,
        pre_B,
        C_traj_A,
        C_traj_B,
        offsets,
        platonic_pairs,
        train_tids,
        val_tids,
        tr_sent_idx,
        unlabeled_pairs_tr=idx_tr,
        unlabeled_pairs_va=idx_va,
    )

    dHe_def0_A = pre_A["dHe_def0"]
    dHe_def0_B = pre_B["dHe_def0"]
    del pre_A, pre_B, C_traj_A, C_traj_B
    gc.collect()

    X_A = bank["X_A"]
    X_B = bank["X_B"]
    X_cons = bank["X_cons"]
    feat_names = bank["feat_names"]
    feat_meta = bank["feat_meta"]
    name_to_j = {n: i for i, n in enumerate(feat_names)}
    r_ab_tr = bank["r_ab_train"]

    Z_cca_A = bank["cca_eval"]["Z_A"]
    Z_cca_B = bank["cca_eval"]["Z_B"]

    # Eligible coordinate index pools screened PURELY by UNSUPERVISED cross-model reliability r_ab_train!
    # Ranking Tier-1 candidates strictly by unlabeled r_ab_train avoids 2,250-feature winner's curse with ZERO labels!
    idx_f1 = [i for i, n in enumerate(feat_names) if feat_meta[n]["family"] == "family1_kinematics"]
    idx_cca = [i for i, n in enumerate(feat_names) if feat_meta[n]["tier"] == 2]
    idx_cca_static = [i for i in idx_cca if feat_meta[feat_names[i]].get("is_static_pool", False)]

    tier1_all_cand = [i for i, n in enumerate(feat_names) if feat_meta[n]["tier"] == 1 and r_ab_tr[i] >= 0.25]
    tier1_all_ranked = sorted(tier1_all_cand, key=lambda i: -float(r_ab_tr[i]))

    tier1_stat_cand = [
        i for i in tier1_all_cand
        if feat_meta[feat_names[i]]["family"] == "tier1_velocity"
        and feat_meta[feat_names[i]].get("is_static_pool", False)
    ]
    tier1_stat_ranked = sorted(tier1_stat_cand, key=lambda i: -float(r_ab_tr[i]))

    idx_tier1 = idx_f1 + tier1_all_ranked[:96]
    idx_tier1_static = tier1_stat_ranked[:96]
    idx_tier2 = idx_f1 + idx_cca + tier1_all_ranked[:48]
    idx_tier2_static = idx_cca_static + tier1_stat_ranked[:48]

    # 5. Fit White-Box Models Strictly on Discovery-Train!
    # 5a. Model 3: 4-Scalar Universal Kinematics (K1..K4 alone — keep all 4 with max_corr=1.0!)
    spec_4scalar = fit_platonic_whitebox_rule(
        X_cons, idx_tr, conv_groups_tr, train_tids, feat_names, feat_meta, idx_f1,
        Z4_mean_A=bank["Z4_mean_A"], Z4_mean_B=bank["Z4_mean_B"],
        Z_cca_A=Z_cca_A, Z_cca_B=Z_cca_B,
        source_model="consensus", max_main=4, max_total_weights=4,
        max_corr=1.0, allow_interactions=False, fixed_k=4, basis_mode="linear", seed=seed,
    )

    # 5b. Model 4: Tier 1 Velocity Operators + Markov Transitions (<= 10 weights, ZERO h_eval!)
    spec_tier1 = fit_platonic_whitebox_rule(
        X_cons, idx_tr, conv_groups_tr, train_tids, feat_names, feat_meta, idx_tier1,
        Z4_mean_A=bank["Z4_mean_A"], Z4_mean_B=bank["Z4_mean_B"],
        Z_cca_A=Z_cca_A, Z_cca_B=Z_cca_B,
        source_model="consensus", max_main=10, max_total_weights=10,
        max_corr=0.50, allow_interactions=True, basis_mode="auto", seed=seed + 1,
    )

    # 5c. Model 5: Tier 2 Platonic Consensus White-Box (<= 12 weights)
    spec_tier2_cons = fit_platonic_whitebox_rule(
        X_cons, idx_tr, conv_groups_tr, train_tids, feat_names, feat_meta, idx_tier2,
        Z4_mean_A=bank["Z4_mean_A"], Z4_mean_B=bank["Z4_mean_B"],
        Z_cca_A=Z_cca_A, Z_cca_B=Z_cca_B,
        source_model="consensus", max_main=10, max_total_weights=12,
        max_corr=0.50, allow_interactions=True, basis_mode="auto", seed=seed + 2,
    )

    # 5d. Model 6 & 7: Qwen3-Only SingleModel -> Zero-Shot Transfer Qwen3 -> Granite!
    # CRITICAL ISOLATION: fit 100% on X_A (Qwen3-4B) ONLY; NEVER touches X_B!
    spec_tier2_qwen = fit_platonic_whitebox_rule(
        X_A, idx_tr, conv_groups_tr, train_tids, feat_names, feat_meta, idx_tier2,
        Z4_mean_A=bank["Z4_mean_A"], Z4_mean_B=None,
        Z_cca_A=Z_cca_A, Z_cca_B=None,
        source_model="qwen", max_main=10, max_total_weights=12,
        max_corr=0.50, allow_interactions=True, basis_mode="auto", seed=seed + 3,
    )

    # 5e. Model 8: Granite-Only SingleModel -> Zero-Shot Transfer Granite -> Qwen3!
    # CRITICAL ISOLATION: fit 100% on X_B (Granite-3.1-2B) ONLY; NEVER touches X_A!
    spec_tier2_granite = fit_platonic_whitebox_rule(
        X_B, idx_tr, conv_groups_tr, train_tids, feat_names, feat_meta, idx_tier2,
        Z4_mean_A=bank["Z4_mean_A"], Z4_mean_B=bank["Z4_mean_B"],
        Z_cca_A=Z_cca_A, Z_cca_B=Z_cca_B,
        source_model="granite", max_main=10, max_total_weights=12,
        max_corr=0.50, allow_interactions=True, basis_mode="auto", seed=seed + 4,
    )

    # 5f. Sub-Ablations on the EXACT selected Platonic coordinates of spec_tier2_cons:
    #     (i) kappa(x) Kink-Locked vs Linear Unkinked vs Naive Median-Split (q50)
    def _refit_basis_variant(base_spec: dict[str, Any], X_mat: np.ndarray, mode: str) -> dict[str, Any]:
        sel_j = list(base_spec["selected_indices"])
        sel_k = list(base_spec["selected_kinks"])
        Phi = _eval_basis_matrix(X_mat, sel_j, sel_k, mode=mode)
        gkf = GroupKFold(n_splits=5)
        folds = list(gkf.split(idx_tr, groups=conv_groups_tr))
        D_tr = Phi[idx_tr[:, 0]] - Phi[idx_tr[:, 1]]
        best_c, best_cv = 0.05, -1.0
        for C in (0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25):
            wrs = []
            for ti, vi in folds:
                Dt, Dv = D_tr[ti], D_tr[vi]
                sd = np.clip(np.std(Dt, axis=0, keepdims=True), 1e-6, None)
                clf = LogisticRegression(C=C, fit_intercept=False, max_iter=600, random_state=seed)
                clf.fit(np.vstack([Dt / sd, -Dt / sd]), np.concatenate([np.ones(len(Dt)), np.zeros(len(Dt))]))
                sv = Dv @ (clf.coef_[0] / sd[0])
                wrs.append(float(np.mean(sv > 0.0) + 0.5 * np.mean(sv == 0.0)))
            if float(np.mean(wrs)) > best_cv:
                best_cv = float(np.mean(wrs))
                best_c = C
        sd_tr = np.clip(np.std(D_tr, axis=0, keepdims=True), 1e-6, None)
        clf = LogisticRegression(C=best_c, fit_intercept=False, max_iter=1000, random_state=seed)
        clf.fit(np.vstack([D_tr / sd_tr, -D_tr / sd_tr]), np.concatenate([np.ones(len(D_tr)), np.zeros(len(D_tr))]))
        w_raw = (clf.coef_[0] / sd_tr[0]).astype(np.float64)
        terms = []
        for k_i, t in enumerate(base_spec["terms"]):
            nt = dict(t)
            nt["basis"] = mode
            nt["weight"] = float(w_raw[k_i])
            terms.append(nt)
        return {
            "n_weights": len(terms),
            "basis": mode,
            "C": best_c,
            "discovery_train_cv_wr": round(best_cv, 4),
            "terms": terms,
            "interactions": [],
        }

    spec_ablation_kink = _refit_basis_variant(spec_tier2_cons, X_cons, "sigmoid")
    spec_ablation_linear = _refit_basis_variant(spec_tier2_cons, X_cons, "linear")
    spec_ablation_median = _refit_basis_variant(spec_tier2_cons, X_cons, "median_split")

    # (ii) Static Trajectory Pool vs + Phase-Stratified & Markov Operator Transitions
    spec_tier1_static = fit_platonic_whitebox_rule(
        X_cons, idx_tr, conv_groups_tr, train_tids, feat_names, feat_meta, idx_tier1_static,
        Z4_mean_A=bank["Z4_mean_A"], Z4_mean_B=bank["Z4_mean_B"],
        Z_cca_A=Z_cca_A, Z_cca_B=Z_cca_B,
        source_model="consensus", max_main=10, max_total_weights=10,
        max_corr=0.50, allow_interactions=False, basis_mode="auto", seed=seed + 10,
    )
    spec_tier2_static = fit_platonic_whitebox_rule(
        X_cons, idx_tr, conv_groups_tr, train_tids, feat_names, feat_meta, idx_tier2_static,
        Z4_mean_A=bank["Z4_mean_A"], Z4_mean_B=bank["Z4_mean_B"],
        Z_cca_A=Z_cca_A, Z_cca_B=Z_cca_B,
        source_model="consensus", max_main=10, max_total_weights=12,
        max_corr=0.50, allow_interactions=False, basis_mode="auto", seed=seed + 11,
    )

    # (iii) Non-Platonic Residual Coordinates Cross-Species Control (Qwen3 <-> Granite!)
    np_names = bank["nonplat_names"]
    np_meta = {n: {"family": "nonplat_eval" if "eval" in n else "nonplat_vel", "tier": 2} for n in np_names}
    np_name_to_j = {n: i for i, n in enumerate(np_names)}
    np_elig = list(range(len(np_names)))
    spec_nonplat_qwen = fit_platonic_whitebox_rule(
        bank["X_nonplat_A"], idx_tr, conv_groups_tr, train_tids, np_names, np_meta, np_elig,
        source_model="qwen", max_main=10, max_total_weights=12,
        max_corr=0.50, allow_interactions=False, basis_mode="linear", seed=seed + 20,
    )
    spec_nonplat_granite = fit_platonic_whitebox_rule(
        bank["X_nonplat_B"], idx_tr, conv_groups_tr, train_tids, np_names, np_meta, np_elig,
        source_model="granite", max_main=10, max_total_weights=12,
        max_corr=0.50, allow_interactions=False, basis_mode="linear", seed=seed + 21,
    )

    # 6. Load Baseline_Tan2016_Lexical, Distilled_Stdlib_Regex_v1 & BlackBox_4608D_Consensus_Teacher
    #    directly from locked artifacts/belief_kinematics/ (ZERO re-fitting!)
    from neural_mri.belief_kinematics.kinematic_grammar import (
        TAN2016_BASELINE_FEATURES,
        extract_tan2016_baseline,
    )
    from neural_mri.belief_kinematics.standalone_persuasion_rule import load_standalone_persuasion_rule

    tan_spec = read_json(src_dir / "locked_tan2016_baseline.json")
    tan_mu = np.asarray(tan_spec["scaler_mean"], dtype=np.float64)
    tan_sc = np.clip(np.asarray(tan_spec["scaler_scale"], dtype=np.float64), 1e-12, None)
    tan_w = np.asarray(tan_spec["weights"], dtype=np.float64)
    regex_v1_rule = load_standalone_persuasion_rule(src_dir / "distilled_persuasion_rule.json")

    scores_tan = np.zeros(N, dtype=np.float64)
    scores_regex_v1 = np.zeros(N, dtype=np.float64)
    for tid in range(N):
        op_txt, rep_txt, sents = text_by_tid[tid]
        tf = extract_tan2016_baseline(op_txt, rep_txt, sents)
        x_t = np.asarray([tf[k] for k in TAN2016_BASELINE_FEATURES], dtype=np.float64)
        scores_tan[tid] = float(((x_t - tan_mu) / tan_sc) @ tan_w)
        scores_regex_v1[tid] = float(regex_v1_rule.score_argument(op_txt, sentences=sents, include_details=False)["logit"])

    # Dense Peel-0-deflated 4,608-D Consensus Teacher ceiling (fit strictly via 5-fold CV on Discovery-Train)
    pt_cached = np.load(src_dir / "peel_tensors.npz")
    scores_blackbox_4608d = pt_cached["teacher_consensus_peel0"].astype(np.float64)
    pt_cached.close()
    # Also compute exact 4,608-D concatenated [Delta h_eval_A^(0), Delta h_eval_B^(0)] Peel-0 teacher for transparency
    X_bb_4608 = np.hstack([dHe_def0_A, dHe_def0_B]).astype(np.float64)
    D_bb = X_bb_4608[idx_tr[:, 0]] - X_bb_4608[idx_tr[:, 1]]
    D_bb_u = D_bb / np.clip(np.linalg.norm(D_bb, axis=1, keepdims=True), 1e-8, None)
    w_bb_4608 = Ridge(alpha=200.0, fit_intercept=False).fit(
        np.vstack([D_bb_u, -D_bb_u]), np.concatenate([np.ones(len(D_bb_u)), -np.ones(len(D_bb_u))])
    ).coef_
    scores_bb_concat = X_bb_4608 @ w_bb_4608
    del X_bb_4608, D_bb, D_bb_u
    # Use the archived Peel-0 Consensus Teacher as the primary ceiling (exact match to RESULTS_BELIEF_KINEMATICS.md),
    # and report direct 4,608-D concatenated Delta h_eval teacher alongside!

    # 7. Evaluate All 9 Benchmark Models + Sub-Ablations!
    scores_4scalar = _apply_whitebox_model(X_cons, spec_4scalar, name_to_j)
    scores_tier1 = _apply_whitebox_model(X_cons, spec_tier1, name_to_j)
    scores_tier2_cons = _apply_whitebox_model(X_cons, spec_tier2_cons, name_to_j)
    scores_tier2_qwen = _apply_whitebox_model(X_A, spec_tier2_qwen, name_to_j)
    scores_transfer_q2g = _apply_whitebox_model(X_B, spec_tier2_qwen, name_to_j)  # UNTOUCHED Qwen weights on Granite!
    scores_tier2_granite = _apply_whitebox_model(X_B, spec_tier2_granite, name_to_j)
    scores_transfer_g2q = _apply_whitebox_model(X_A, spec_tier2_granite, name_to_j)  # UNTOUCHED Granite weights on Qwen!

    # Verify exact antisymmetry on every white-box model!
    for m_sc in (scores_4scalar, scores_tier1, scores_tier2_cons, scores_tier2_qwen, scores_transfer_q2g, scores_transfer_g2q):
        d_ab = m_sc[idx_opt[:, 0]] - m_sc[idx_opt[:, 1]]
        d_ba = m_sc[idx_opt[:, 1]] - m_sc[idx_opt[:, 0]]
        assert float(np.max(np.abs(d_ab + d_ba))) < 1e-12

    model_scores_9: dict[str, tuple[np.ndarray, int]] = {
        "Baseline_Tan2016_Lexical": (scores_tan, 12),
        "Distilled_Stdlib_Regex_v1": (scores_regex_v1, regex_v1_rule.n_nonzero_weights),
        "WhiteBox_4Scalar_Kinematics": (scores_4scalar, spec_4scalar["n_weights"]),
        "Tier1_WhiteBox_Velocity_Operators": (scores_tier1, spec_tier1["n_weights"]),
        "Tier2_WhiteBox_Platonic_Consensus": (scores_tier2_cons, spec_tier2_cons["n_weights"]),
        "Tier2_WhiteBox_Qwen3_SingleModel": (scores_tier2_qwen, spec_tier2_qwen["n_weights"]),
        "ZeroShot_Transfer_Qwen3_to_Granite": (scores_transfer_q2g, spec_tier2_qwen["n_weights"]),
        "ZeroShot_Transfer_Granite_to_Qwen3": (scores_transfer_g2q, spec_tier2_granite["n_weights"]),
        "BlackBox_4608D_Consensus_Teacher": (scores_blackbox_4608d, 4608),
    }

    extra_eval_scores: dict[str, tuple[np.ndarray, int]] = {
        "Tier2_WhiteBox_Granite_SingleModel": (scores_tier2_granite, spec_tier2_granite["n_weights"]),
        "BlackBox_4608D_Concat_EvalShift": (scores_bb_concat, 4608),
        "Ablation_Kappa_Kink_Locked": (_apply_whitebox_model(X_cons, spec_ablation_kink, name_to_j), spec_ablation_kink["n_weights"]),
        "Ablation_Linear_Unkinked": (_apply_whitebox_model(X_cons, spec_ablation_linear, name_to_j), spec_ablation_linear["n_weights"]),
        "Ablation_Naive_MedianSplit_q50": (_apply_whitebox_model(X_cons, spec_ablation_median, name_to_j), spec_ablation_median["n_weights"]),
        "Ablation_Tier1_StaticPool_Only": (_apply_whitebox_model(X_cons, spec_tier1_static, name_to_j), spec_tier1_static["n_weights"]),
        "Ablation_Tier2_StaticPool_Only": (_apply_whitebox_model(X_cons, spec_tier2_static, name_to_j), spec_tier2_static["n_weights"]),
        "Control_NonPlatonic_Qwen_Within": (_apply_whitebox_model(bank["X_nonplat_A"], spec_nonplat_qwen, np_name_to_j), spec_nonplat_qwen["n_weights"]),
        "Control_NonPlatonic_Transfer_Q2G": (_apply_whitebox_model(bank["X_nonplat_B"], spec_nonplat_qwen, np_name_to_j), spec_nonplat_qwen["n_weights"]),
        "Control_NonPlatonic_Granite_Within": (_apply_whitebox_model(bank["X_nonplat_B"], spec_nonplat_granite, np_name_to_j), spec_nonplat_granite["n_weights"]),
        "Control_NonPlatonic_Transfer_G2Q": (_apply_whitebox_model(bank["X_nonplat_A"], spec_nonplat_granite, np_name_to_j), spec_nonplat_granite["n_weights"]),
    }

    opt_domains = sorted({p["domain"] for p in optima})
    opt_dom_masks = {dom: np.array([p["domain"] == dom for p in optima]) for dom in opt_domains}

    def _evaluate_score_vector(sc: np.ndarray, n_w: int) -> dict[str, Any]:
        row: dict[str, Any] = {
            "n_weights": int(n_w),
            "discovery_val": eval_split_detailed(sc, idx_va, seed=seed),
            "optima": eval_split_detailed(sc, idx_opt, seed=seed),
            "heldout_all": eval_split_detailed(sc, idx_heldout, seed=seed),
            "parkinsons_a": eval_split_detailed(sc, idx_pa, seed=seed),
            "parkinsons_b": eval_split_detailed(sc, idx_pb, seed=seed),
            "optima_by_domain": {},
        }
        for dom in opt_domains:
            row["optima_by_domain"][dom] = eval_split_detailed(sc, idx_opt[opt_dom_masks[dom]], seed=seed)
        return row

    benchmark = {m: _evaluate_score_vector(sc, nw) for m, (sc, nw) in model_scores_9.items()}
    ablations = {m: _evaluate_score_vector(sc, nw) for m, (sc, nw) in extra_eval_scores.items()}

    # Paired bootstrap comparisons for Gates 3 & 4
    sc_nonplat_q2g = extra_eval_scores["Control_NonPlatonic_Transfer_Q2G"][0]
    sc_nonplat_g2q = extra_eval_scores["Control_NonPlatonic_Transfer_G2Q"][0]
    comparisons = {
        "tier2_cons_vs_regex_v1_val": paired_model_contrast(scores_tier2_cons, scores_regex_v1, idx_va, seed=seed),
        "tier2_cons_vs_regex_v1_optima": paired_model_contrast(scores_tier2_cons, scores_regex_v1, idx_opt, seed=seed),
        "tier2_cons_vs_regex_v1_heldout": paired_model_contrast(scores_tier2_cons, scores_regex_v1, idx_heldout, seed=seed),
        "tier2_cons_vs_tan2016_val": paired_model_contrast(scores_tier2_cons, scores_tan, idx_va, seed=seed),
        "tier2_cons_vs_tan2016_optima": paired_model_contrast(scores_tier2_cons, scores_tan, idx_opt, seed=seed),
        "tier2_cons_vs_tan2016_heldout": paired_model_contrast(scores_tier2_cons, scores_tan, idx_heldout, seed=seed),
        "tier1_vs_regex_v1_heldout": paired_model_contrast(scores_tier1, scores_regex_v1, idx_heldout, seed=seed),
        "tier2_vs_tier1_heldout": paired_model_contrast(scores_tier2_cons, scores_tier1, idx_heldout, seed=seed),
        "transfer_q2g_vs_nonplat_q2g_heldout": paired_model_contrast(scores_transfer_q2g, sc_nonplat_q2g, idx_heldout, seed=seed),
        "transfer_g2q_vs_nonplat_g2q_heldout": paired_model_contrast(scores_transfer_g2q, sc_nonplat_g2q, idx_heldout, seed=seed),
        "kink_vs_linear_heldout": paired_model_contrast(
            extra_eval_scores["Ablation_Kappa_Kink_Locked"][0],
            extra_eval_scores["Ablation_Linear_Unkinked"][0],
            idx_heldout,
            seed=seed,
        ),
        "kink_vs_median_heldout": paired_model_contrast(
            extra_eval_scores["Ablation_Kappa_Kink_Locked"][0],
            extra_eval_scores["Ablation_Naive_MedianSplit_q50"][0],
            idx_heldout,
            seed=seed,
        ),
    }

    # Retention of BlackBox_4608D_Consensus_Teacher excess paired win-rate over 0.50
    def _excess_ret(child_wr: float, teacher_wr: float) -> float:
        return round((child_wr - 0.5) / max(teacher_wr - 0.5, 1e-8), 4)

    bb_val = benchmark["BlackBox_4608D_Consensus_Teacher"]["discovery_val"]["paired_win_rate"]
    bb_opt = benchmark["BlackBox_4608D_Consensus_Teacher"]["optima"]["paired_win_rate"]
    bb_all = benchmark["BlackBox_4608D_Consensus_Teacher"]["heldout_all"]["paired_win_rate"]
    t2_val = benchmark["Tier2_WhiteBox_Platonic_Consensus"]["discovery_val"]["paired_win_rate"]
    t2_opt = benchmark["Tier2_WhiteBox_Platonic_Consensus"]["optima"]["paired_win_rate"]
    t2_all = benchmark["Tier2_WhiteBox_Platonic_Consensus"]["heldout_all"]["paired_win_rate"]
    t1_all = benchmark["Tier1_WhiteBox_Velocity_Operators"]["heldout_all"]["paired_win_rate"]

    teacher_retention = {
        "tier2_cons_discovery_val": _excess_ret(t2_val, bb_val),
        "tier2_cons_optima": _excess_ret(t2_opt, bb_opt),
        "tier2_cons_heldout_all": _excess_ret(t2_all, bb_all),
        "tier1_vel_heldout_all": _excess_ret(t1_all, bb_all),
        "bb_concat_4608_heldout_all": _excess_ret(
            t2_all, ablations["BlackBox_4608D_Concat_EvalShift"]["heldout_all"]["paired_win_rate"]
        ),
    }

    # 8. Deterministic Empirical Operator Cards & Featured OPTIMA Decompositions
    cards_tier2 = build_operator_cards(
        spec_tier2_cons["terms"],
        X_A=X_A,
        X_B=X_B,
        feat_names=feat_names,
        feat_meta=feat_meta,
        train_tids=train_tids,
        val_tids=val_tids,
        offsets=offsets,
        text_by_tid=text_by_tid,
        sent_vel_A=bank["sent_s_A"],
        sent_vel_B=bank["sent_s_B"],
        sent_r_A=bank["sent_r_A"],
        sent_r_B=bank["sent_r_B"],
    )
    cards_tier1 = build_operator_cards(
        spec_tier1["terms"],
        X_A=X_A,
        X_B=X_B,
        feat_names=feat_names,
        feat_meta=feat_meta,
        train_tids=train_tids,
        val_tids=val_tids,
        offsets=offsets,
        text_by_tid=text_by_tid,
        sent_vel_A=bank["sent_s_A"],
        sent_vel_B=bank["sent_s_B"],
        sent_r_A=bank["sent_r_A"],
        sent_r_B=bank["sent_r_B"],
    )
    optima_decomps = decompose_optima_debates(
        spec_tier2_cons,
        cards_tier2,
        X_cons=X_cons,
        X_A=X_A,
        X_B=X_B,
        feat_names=feat_names,
        optima_pairs=optima,
        key_to_tid=key_to_tid,
    )

    # 2x2 Zero-Shot Cross-Species Transfer Matrix (Train Row -> Eval Column)
    transfer_matrix = {
        "qwen_to_qwen": benchmark["Tier2_WhiteBox_Qwen3_SingleModel"],
        "qwen_to_granite": benchmark["ZeroShot_Transfer_Qwen3_to_Granite"],
        "granite_to_qwen": benchmark["ZeroShot_Transfer_Granite_to_Qwen3"],
        "granite_to_granite": ablations["Tier2_WhiteBox_Granite_SingleModel"],
        "nonplat_qwen_to_qwen": ablations["Control_NonPlatonic_Qwen_Within"],
        "nonplat_qwen_to_granite": ablations["Control_NonPlatonic_Transfer_Q2G"],
        "nonplat_granite_to_qwen": ablations["Control_NonPlatonic_Transfer_G2Q"],
        "nonplat_granite_to_granite": ablations["Control_NonPlatonic_Granite_Within"],
    }

    elapsed = round(time.monotonic() - t_start, 2)
    peak_rss = round(current_rss_gb(), 3)

    # Strip large raw numpy arrays before saving JSON
    def _clean_spec(sp: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in sp.items() if k not in ("selected_indices", "selected_kinks")}

    summary = {
        "elapsed_seconds": elapsed,
        "peak_rss_gb": peak_rss,
        "zero_llm_loaded": True,
        "archives_verified": archive_counts,
        "peel0_residuals": peel0_residuals,
        "coordinate_bank": {
            "n_total_features": len(feat_names),
            "n_family1_kinematics": len(idx_f1),
            "n_tier1_eligible": len(idx_tier1),
            "n_tier2_eligible": len(idx_tier2),
            "n_platonic_velocity_blocks": len(platonic_pairs),
            "n_eval_cca_kept": bank["cca_eval"]["n_kept"],
            "n_close_cca_kept": bank["cca_close"]["n_kept"],
            "within_op_cca": bool(bank["cca_eval"].get("within_op_centered", False)),
            "peel0_coord_max_corr_qwen": bank["peel0_coord_max_corr_A"],
            "peel0_coord_max_corr_granite": bank["peel0_coord_max_corr_B"],
            "eval_cca_modes": bank["cca_eval"]["mode_stats"],
            "close_cca_modes": bank["cca_close"]["mode_stats"],
            "pc1_train_corr_min": round(bank["pc1_tr_corrs_min"], 4),
            "pc1_train_corr_mean": round(bank["pc1_tr_corrs_mean"], 4),
        },
        "equations": {
            "tier2_consensus": format_whitebox_equation(spec_tier2_cons, cards_tier2),
            "tier1_velocity": format_whitebox_equation(spec_tier1, cards_tier1),
            "tier2_qwen_single": format_whitebox_equation(spec_tier2_qwen),
            "tier2_granite_single": format_whitebox_equation(spec_tier2_granite),
            "four_scalar_kinematics": format_whitebox_equation(spec_4scalar),
        },
        "models_spec": {
            "four_scalar": _clean_spec(spec_4scalar),
            "tier1_velocity": _clean_spec(spec_tier1),
            "tier2_consensus": _clean_spec(spec_tier2_cons),
            "tier2_qwen": _clean_spec(spec_tier2_qwen),
            "tier2_granite": _clean_spec(spec_tier2_granite),
        },
        "benchmark": benchmark,
        "ablations": ablations,
        "transfer_matrix": transfer_matrix,
        "comparisons": comparisons,
        "teacher_retention": teacher_retention,
        "operator_cards_tier2": cards_tier2,
        "operator_cards_tier1": cards_tier1,
        "optima_decompositions": optima_decomps,
    }

    save_json(out / "platonic_whitebox_summary.json", summary)
    save_json(out / "platonic_whitebox_equation.json", _clean_spec(spec_tier2_cons))
    save_json(out / "operator_cards.json", {"tier2": cards_tier2, "tier1": cards_tier1})

    del dHe_def0_A, dHe_def0_B, bank
    gc.collect()
    return summary


__all__ = [
    "PLATONIC_TEST_OUT",
    "build_unsupervised_platonic_bank",
    "compute_family1_kinematic_invariants",
    "fit_and_apply_peel0",
    "fit_platonic_whitebox_rule",
    "fit_unsupervised_regularized_cca",
    "run_platonic_coordinate_experiment",
    "verify_all_8_archives",
]
