"""Shared mathematical primitives for Model-to-Rule Distillation:
- Isotropic L2-regularized logistic outcome probes (CV locked strictly on train)
- Block logit-variance attribution over GrassmannianBSF orthonormal blocks
- Exact orthogonal deflation h^(p) = (I - D_g D_g^T) h^(p-1) with annihilation assertions
- Local-linear smoothed Manifold Capacity Stretch kappa(x) = ||d z_bar(x) / dx||_2
- Paired bootstrap AUROC significance tests and retention ratios
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


@dataclass
class LinearProbe:
    w: np.ndarray  # shape (d,), float64
    b: float
    best_c: float
    cv_auroc: float

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = np.clip(self.decision_function(X), -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits))


def safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    if not np.all(np.isfinite(s)):
        s = np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)
    if float(np.std(s)) < 1e-12:
        return 0.5
    return float(roc_auc_score(y, s))


def fit_l2_logistic_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    c_grid: list[float] | tuple[float, ...] = (0.02, 0.1, 0.5, 2.0, 8.0),
    n_splits: int = 5,
    seed: int = 42,
) -> LinearProbe:
    """Fit an isotropic L2-regularized logistic probe on CPU float64, selecting C strictly via train CV."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int64)
    min_class = int(min(np.sum(y == 0), np.sum(y == 1)))
    k_folds = max(2, min(int(n_splits), min_class))
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)

    best_c = float(c_grid[0])
    best_cv = -1.0
    for c_val in c_grid:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr_i, va_i in skf.split(X, y):
            clf = LogisticRegression(
                C=float(c_val),
                solver="lbfgs",
                max_iter=1000,
                random_state=seed,
            )
            clf.fit(X[tr_i], y[tr_i])
            oof[va_i] = clf.decision_function(X[va_i])
        auc = safe_auroc(y, oof)
        if auc > best_cv + 1e-6:
            best_cv = auc
            best_c = float(c_val)

    clf_final = LogisticRegression(
        C=best_c,
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    clf_final.fit(X, y)
    w = clf_final.coef_[0].astype(np.float64).copy()
    b = float(clf_final.intercept_[0])
    return LinearProbe(w=w, b=b, best_c=best_c, cv_auroc=float(best_cv))


def block_orthogonality_error(D: np.ndarray) -> float:
    """Return max_g ||D_g^T D_g - I_b||_inf across all G blocks of shape (G, d, b)."""
    D64 = np.asarray(D, dtype=np.float64)
    b = D64.shape[-1]
    eye = np.eye(b, dtype=np.float64)[None, :, :]
    gram = np.einsum("gdi,gdj->gij", D64, D64)
    return float(np.max(np.abs(gram - eye)))


def stable_rank_matrix(Z: np.ndarray) -> float:
    """Compute Stable Rank ||Z_c||_F^2 / ||Z_c||_2^2 for a centered point cloud (N, b)."""
    Z64 = np.asarray(Z, dtype=np.float64)
    if Z64.ndim != 2 or len(Z64) < 2:
        return 1.0
    Zc = Z64 - Z64.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Zc, compute_uv=False)
    if len(s) == 0 or s[0] < 1e-12:
        return 1.0
    return float(np.sum(s * s) / (s[0] * s[0]))


def orthogonal_deflate(
    H: np.ndarray,
    D_g: np.ndarray,
    tol: float = 1e-5,
) -> tuple[np.ndarray, float]:
    """Exact orthogonal deflation H_next = H - (H D_g) D_g^T with numerical annihilation check.

    Supports both single-view H of shape (N, d) and concatenated multi-view H of shape (N, V * d)
    where each d-dim view lives in the same Grassmannian space as D_g (d, b).
    """
    H64 = np.asarray(H, dtype=np.float64)
    Dg = np.asarray(D_g, dtype=np.float64)
    d = Dg.shape[0]
    if H64.shape[1] == d:
        Z = H64 @ Dg
        H_next = H64 - Z @ Dg.T
        resid = float(np.max(np.abs(H_next @ Dg)))
    elif H64.shape[1] % d == 0:
        n_views = H64.shape[1] // d
        H_views = H64.reshape(len(H64), n_views, d)
        Z = np.einsum("nvd,db->nvb", H_views, Dg)
        H_next_views = H_views - np.einsum("nvb,db->nvd", Z, Dg)
        resid = float(np.max(np.abs(np.einsum("nvd,db->nvb", H_next_views, Dg))))
        H_next = H_next_views.reshape(len(H64), n_views * d)
    else:
        raise ValueError(f"Incompatible shapes for deflation: H={H64.shape}, D_g={Dg.shape}")

    if resid >= tol:
        raise AssertionError(
            f"Orthogonal deflation failed annihilation bound: max |D_g^T h_next| = {resid:.3e} >= {tol:.1e}"
        )
    return H_next, resid


def rank_blocks_by_logit_variance(
    H_train: np.ndarray,
    D: np.ndarray,
    w_probe: np.ndarray,
    peeled: set[int] | None = None,
    y_train: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Project H_train onto all G blocks D_g, compute logit contributions c_g = (w^T D_g)(D_g^T h),
    and rank unpeeled blocks by Var_train(c_g).

    Supports both single-view H_train (N, d) and concatenated V-view H_train (N, V*d).
    """
    H64 = np.asarray(H_train, dtype=np.float64)
    D64 = np.asarray(D, dtype=np.float64)
    w64 = np.asarray(w_probe, dtype=np.float64)
    G, d, b = D64.shape
    peeled_set = set(peeled) if peeled is not None else set()

    if H64.shape[1] % d != 0:
        raise ValueError(f"H_train dim {H64.shape[1]} is not a multiple of block d={d}")
    n_views = H64.shape[1] // d
    D_flat = D64.transpose(0, 2, 1).reshape(G * b, d)  # (G*b, d)

    C = np.zeros((len(H64), G), dtype=np.float64)
    Z_primary = None
    for v in range(n_views):
        Hv = H64[:, v * d : (v + 1) * d]
        wv = w64[v * d : (v + 1) * d]
        Zv = (Hv @ D_flat.T).reshape(len(H64), G, b)
        if v == 0:
            Z_primary = Zv
        w_proj = (D_flat @ wv).reshape(G, b)  # (G, b)
        C += np.einsum("ngb,gb->ng", Zv, w_proj)

    var_c = np.var(C, axis=0)
    total_var = float(np.sum(var_c)) + 1e-12
    ranked: list[dict[str, Any]] = []
    for g in range(G):
        if g in peeled_set:
            continue
        sr = stable_rank_matrix(Z_primary[:, g, :]) if Z_primary is not None else 1.0
        rec: dict[str, Any] = {
            "block_id": int(g),
            "logit_var": float(var_c[g]),
            "logit_var_share": float(var_c[g] / total_var),
            "stable_rank": float(sr),
        }
        if y_train is not None:
            rec["train_block_auroc"] = safe_auroc(y_train, C[:, g])
        ranked.append(rec)

    ranked.sort(key=lambda r: r["logit_var"], reverse=True)
    return ranked


def run_onion_peeling(
    H_train: np.ndarray,
    y_train: np.ndarray,
    H_val: np.ndarray,
    y_val: np.ndarray,
    D: np.ndarray,
    n_peels: int = 4,
    c_grid: list[float] | tuple[float, ...] = (0.02, 0.1, 0.5, 2.0, 8.0),
    seed: int = 42,
    deflation_tol: float = 1e-5,
) -> dict[str, Any]:
    """Execute iterative orthogonal block deflation ('onion peeling') for P steps.

    Strict anti-leakage guarantee:
    - All C selection, probe fitting, block ranking, and block selection use H_train / y_train only.
    - H_val / y_val are evaluated only passively after each locked train step.
    """
    H_tr_cur = np.asarray(H_train, dtype=np.float64).copy()
    H_va_cur = np.asarray(H_val, dtype=np.float64).copy()
    D64 = np.asarray(D, dtype=np.float64)
    G, d, b = D64.shape
    orth_err = block_orthogonality_error(D64)

    probe0 = fit_l2_logistic_probe(H_tr_cur, y_train, c_grid=c_grid, seed=seed)
    base_tr_auc = safe_auroc(y_train, probe0.decision_function(H_tr_cur))
    base_va_auc = safe_auroc(y_val, probe0.decision_function(H_va_cur))

    steps: list[dict[str, Any]] = [
        {
            "step": 0,
            "peeled_block_id": None,
            "best_c": probe0.best_c,
            "cv_auroc": round(probe0.cv_auroc, 5),
            "train_auroc": round(base_tr_auc, 5),
            "val_auroc": round(base_va_auc, 5),
            "max_deflation_residual": 0.0,
            "logit_var": None,
            "logit_var_share": None,
            "stable_rank": None,
            "train_block_auroc": None,
            "val_block_auroc": None,
        }
    ]

    peeled: set[int] = set()
    peeled_order: list[int] = []
    peeled_directions: list[dict[str, Any]] = []
    probe_cur = probe0

    for p in range(1, int(n_peels) + 1):
        ranked = rank_blocks_by_logit_variance(
            H_tr_cur, D64, probe_cur.w, peeled=peeled, y_train=y_train
        )
        top = ranked[0]
        g_star = int(top["block_id"])
        D_g = D64[g_star]

        # Extract the block's exact pre-deflation 4D pole weights across views
        n_views = H_tr_cur.shape[1] // d
        w_block_views = []
        c_tr = np.zeros(len(H_tr_cur), dtype=np.float64)
        c_va = np.zeros(len(H_va_cur), dtype=np.float64)
        Z_tr_g = (H_tr_cur[:, :d] @ D_g).astype(np.float64)
        Z_va_g = (H_va_cur[:, :d] @ D_g).astype(np.float64)
        for v in range(n_views):
            wv = probe_cur.w[v * d : (v + 1) * d]
            wb = wv @ D_g  # (4,)
            w_block_views.append(wb)
            c_tr += (H_tr_cur[:, v * d : (v + 1) * d] @ D_g) @ wb
            c_va += (H_va_cur[:, v * d : (v + 1) * d] @ D_g) @ wb

        val_block_auc = safe_auroc(y_val, c_va)

        # Exact orthogonal deflation
        H_tr_next, resid_tr = orthogonal_deflate(H_tr_cur, D_g, tol=deflation_tol)
        H_va_next, resid_va = orthogonal_deflate(H_va_cur, D_g, tol=deflation_tol)
        max_resid = max(resid_tr, resid_va)

        peeled.add(g_star)
        peeled_order.append(g_star)
        peeled_directions.append(
            {
                "step": p,
                "block_id": g_star,
                "w_block_primary": w_block_views[0].tolist(),
                "Z_train": Z_tr_g,
                "Z_val": Z_va_g,
                "c_train": c_tr,
                "c_val": c_va,
            }
        )

        probe_next = fit_l2_logistic_probe(H_tr_next, y_train, c_grid=c_grid, seed=seed + p)
        tr_auc = safe_auroc(y_train, probe_next.decision_function(H_tr_next))
        va_auc = safe_auroc(y_val, probe_next.decision_function(H_va_next))

        steps.append(
            {
                "step": p,
                "peeled_block_id": g_star,
                "best_c": probe_next.best_c,
                "cv_auroc": round(probe_next.cv_auroc, 5),
                "train_auroc": round(tr_auc, 5),
                "val_auroc": round(va_auc, 5),
                "max_deflation_residual": float(max_resid),
                "logit_var": round(float(top["logit_var"]), 6),
                "logit_var_share": round(float(top["logit_var_share"]), 5),
                "stable_rank": round(float(top["stable_rank"]), 4),
                "train_block_auroc": round(float(top["train_block_auroc"]), 5),
                "val_block_auroc": round(float(val_block_auc), 5),
                "top5_candidates": [
                    {
                        "block_id": int(r["block_id"]),
                        "logit_var": round(float(r["logit_var"]), 6),
                        "stable_rank": round(float(r["stable_rank"]), 3),
                    }
                    for r in ranked[:5]
                ],
            }
        )

        H_tr_cur = H_tr_next
        H_va_cur = H_va_next
        probe_cur = probe_next

    return {
        "n_peels": int(n_peels),
        "block_orth_error": float(orth_err),
        "teacher_val_auroc": round(base_va_auc, 5),
        "teacher_train_auroc": round(base_tr_auc, 5),
        "teacher_cv_auroc": round(probe0.cv_auroc, 5),
        "peeled_blocks": peeled_order,
        "steps": steps,
        "peeled_artifacts": peeled_directions,
        "teacher_probe": probe0,
    }


def compute_manifold_stretch(
    x: np.ndarray,
    Z: np.ndarray,
    n_grid: int = 60,
    bw_frac: float = 0.16,
    q_lo: float = 0.05,
    q_hi: float = 0.95,
    ridge: float = 1e-4,
    n_quantile_bins: int = 16,
) -> dict[str, Any]:
    """Compute Manifold Capacity Density / Metric Stretch kappa(x) = ||d z_bar(x) / dx||_2.

    Uses weighted local linear Gaussian kernel regression directly on (x_i, Z_i) (plus
    quantile-bin summary points for visualization) so:
      - Constant/linear Z(x) = a + v*x yields flat kappa(x) = ||v||_2 (peak_ratio ~= 1.0).
      - Sigmoidal/phase-transition kinks around a decision boundary x* produce a clean peak
        at x* = argmax_x kappa(x) with peak_ratio = max(kappa) / median(kappa) >> 1.35.
    """
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    Zv = np.asarray(Z, dtype=np.float64)
    if Zv.ndim == 1:
        Zv = Zv[:, None]
    mask = np.isfinite(xv) & np.all(np.isfinite(Zv), axis=1)
    xv = xv[mask]
    Zv = Zv[mask]

    if len(xv) < 12 or float(np.std(xv)) < 1e-9:
        return {
            "x_grid": [],
            "kappa": [],
            "x_star": float(np.median(xv)) if len(xv) else 0.0,
            "kappa_max": 0.0,
            "kappa_median": 0.0,
            "peak_ratio": 1.0,
            "n_samples": int(len(xv)),
            "bin_centers": [],
            "bin_z_norms": [],
        }

    lo = float(np.quantile(xv, q_lo))
    hi = float(np.quantile(xv, q_hi))
    if hi - lo < 1e-8:
        lo = float(np.min(xv))
        hi = float(np.max(xv))
    if hi - lo < 1e-8:
        return {
            "x_grid": [lo],
            "kappa": [0.0],
            "x_star": lo,
            "kappa_max": 0.0,
            "kappa_median": 0.0,
            "peak_ratio": 1.0,
            "n_samples": int(len(xv)),
            "bin_centers": [],
            "bin_z_norms": [],
        }

    span = hi - lo
    h = max(bw_frac * span, 1e-6)
    x_grid = np.linspace(lo, hi, int(n_grid), dtype=np.float64)
    z_smooth = np.zeros((len(x_grid), Zv.shape[1]), dtype=np.float64)
    dz_dx = np.zeros((len(x_grid), Zv.shape[1]), dtype=np.float64)
    eff_n = np.zeros(len(x_grid), dtype=np.float64)

    for i, x0 in enumerate(x_grid):
        dx = xv - x0
        u = dx / h
        w = np.exp(-0.5 * u * u)
        sw = float(np.sum(w))
        eff_n[i] = sw
        # Local linear weighted ridge fit: Z(x) ~= a + b * u, so dZ/dx = b / h
        s0 = sw + ridge
        s1 = float(np.sum(w * u))
        s2 = float(np.sum(w * u * u)) + ridge
        det = s0 * s2 - s1 * s1
        wz = w[:, None] * Zv
        r0 = np.sum(wz, axis=0)
        r1 = np.sum(wz * u[:, None], axis=0)
        if abs(det) < 1e-12:
            z_smooth[i] = r0 / max(s0, 1e-12)
            dz_dx[i] = 0.0
        else:
            a_hat = (s2 * r0 - s1 * r1) / det
            b_hat = (-s1 * r0 + s0 * r1) / det
            z_smooth[i] = a_hat
            dz_dx[i] = b_hat / h

    # Compute kappa(x) = ||dz_dx||_2, and guard against sparse-edge boundary artifacts
    kappa = np.linalg.norm(dz_dx, axis=1)
    # Require interior density >= 20% of median effective weight and exclude extreme 5% edge bins
    min_eff = max(3.0, 0.20 * float(np.median(eff_n)))
    edge_pad = max(1, len(x_grid) // 12) if len(x_grid) >= 12 else 0
    interior = np.zeros(len(x_grid), dtype=bool)
    interior[edge_pad : len(x_grid) - edge_pad] = True
    valid = (eff_n >= min_eff) & interior
    if np.sum(valid) >= 5:
        idx_valid = np.flatnonzero(valid)
        best_local = idx_valid[int(np.argmax(kappa[idx_valid]))]
        kappa_med = float(np.median(kappa[idx_valid]))
        kappa_max = float(kappa[best_local])
    else:
        best_local = int(np.argmax(kappa))
        kappa_med = float(np.median(kappa))
        kappa_max = float(kappa[best_local])

    peak_ratio = float(kappa_max / max(kappa_med, 1e-12))
    x_star = float(x_grid[best_local])

    # Also build quantile-bin summary for clean UI plotting
    edges = np.unique(np.quantile(xv, np.linspace(0.0, 1.0, int(n_quantile_bins) + 1)))
    bin_centers: list[float] = []
    bin_z_norms: list[float] = []
    for j in range(len(edges) - 1):
        if j == len(edges) - 2:
            m = (xv >= edges[j]) & (xv <= edges[j + 1])
        else:
            m = (xv >= edges[j]) & (xv < edges[j + 1])
        if np.any(m):
            bin_centers.append(round(float(np.mean(xv[m])), 5))
            bin_z_norms.append(round(float(np.linalg.norm(np.mean(Zv[m], axis=0))), 5))

    return {
        "x_grid": [round(float(v), 5) for v in x_grid],
        "kappa": [round(float(v), 5) for v in kappa],
        "x_star": round(x_star, 5),
        "kappa_max": round(kappa_max, 5),
        "kappa_median": round(kappa_med, 5),
        "peak_ratio": round(peak_ratio, 4),
        "n_samples": int(len(xv)),
        "x_lo": round(lo, 5),
        "x_hi": round(hi, 5),
        "bandwidth": round(h, 5),
        "bin_centers": bin_centers,
        "bin_z_norms": bin_z_norms,
    }


def paired_bootstrap_auroc_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test of AUROC(scores_a) - AUROC(scores_b) > 0."""
    y = np.asarray(y_true, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    auc_a = safe_auroc(y, sa)
    auc_b = safe_auroc(y, sb)
    obs_diff = auc_a - auc_b

    rng = np.random.default_rng(seed)
    n = len(y)
    diffs: list[float] = []
    for _ in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(safe_auroc(yb, sa[idx]) - safe_auroc(yb, sb[idx]))

    if not diffs:
        return {
            "auroc_a": round(auc_a, 5),
            "auroc_b": round(auc_b, 5),
            "diff": round(obs_diff, 5),
            "ci95_lo": round(obs_diff, 5),
            "ci95_hi": round(obs_diff, 5),
            "p_value_one_sided": 0.5,
        }

    arr = np.asarray(diffs, dtype=np.float64)
    p_one = float((np.sum(arr <= 0.0) + 1.0) / (len(arr) + 1.0))
    return {
        "auroc_a": round(auc_a, 5),
        "auroc_b": round(auc_b, 5),
        "diff": round(obs_diff, 5),
        "ci95_lo": round(float(np.quantile(arr, 0.025)), 5),
        "ci95_hi": round(float(np.quantile(arr, 0.975)), 5),
        "p_value_one_sided": round(p_one, 6),
    }


def excess_auroc_retention(student_auroc: float, teacher_auroc: float) -> float:
    """Compute (AUROC_student - 0.50) / (AUROC_teacher - 0.50)."""
    denom = float(teacher_auroc) - 0.5
    if abs(denom) < 1e-9:
        return 0.0
    return float((float(student_auroc) - 0.5) / denom)
