"""Phase 2C: <=12-Weight Antisymmetric Conjugate Restorative Law, Double Transfer & 8-Fold LODO.

Fits strictly on the 6 Non-CS Discovery Domains (Discovery-Train, N=304 cases, ZERO Software or
PowerGrid exposure, ZERO archetype labels!). Evaluates:
  - 9-Model Benchmark across Discovery-Val (N=80), Unseen OPTIMA Primary (N=128 = 64 SW + 64 PG),
    Parkinson's A Placebo Polish (N=64), and Parkinson's B Cross-Archetype Mismatched Cures (N=128)
  - 2x2 Cross-Species Double-Transfer Matrix (Qwen Non-CS <-> Granite Eng) vs Non-Platonic Control
  - kappa(x) Stretch-Kink Sub-Ablation (kink sigmoid vs linear vs q50 median split)
  - 8-Fold Leave-One-Domain-Out (LODO) full end-to-end LEACE + CCA + white-box generalization suite
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from neural_mri.platonic_engine import fit_symmetrized_group_cca, leace_erase
from neural_mri.system_atlas import read_json, save_json
from neural_mri.system_atlas.corpus_atlas import (
    ALL_DOMAINS,
    DISCOVERY_DOMAINS,
    OPTIMA_DOMAINS,
    load_saved_corpus,
)
from neural_mri.system_atlas.quotient_atlas import (
    _canonical_remedy_order,
    _fit_cross_covariance_pls,
    compute_case_confounds,
    compute_remedy_confounds,
)


def _pair_win_rate(scores: np.ndarray) -> dict[str, Any]:
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return {"n": 0, "win_rate": 0.5, "wins": 0, "p_value": 1.0}
    wins = float(np.sum(s > 0.0) + 0.5 * np.sum(s == 0.0))
    wr = wins / n
    k_int = int(round(wins))
    p_val = float(binomtest(k_int, n, 0.5, alternative="two-sided").pvalue)
    return {
        "n": n,
        "win_rate": round(wr, 4),
        "wins": k_int,
        "p_value": float(f"{p_val:.3e}"),
    }


def _mcnemar_or_paired_p(s_a: np.ndarray, s_b: np.ndarray) -> float:
    """Exact paired binomial McNemar p-value comparing binary wins of two models on identical pairs."""
    wa = (np.asarray(s_a) > 0.0)
    wb = (np.asarray(s_b) > 0.0)
    n10 = int(np.sum(wa & (~wb)))
    n01 = int(np.sum((~wa) & wb))
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue)


def build_conjugate_feature_matrix(
    q_crisis: np.ndarray,
    q_post: np.ndarray,
    dq_rem: np.ndarray,
    ising_mod_case: np.ndarray | None = None,
    ising_mod_post: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build exact cross-species-aligned white-box candidate feature matrix for (case, remedy) pairs.

    Shapes:
      q_crisis: (N, K)
      q_post:   (N, R, K)
      dq_rem:   (N, R, K_rem)
      Returns:  F of shape (N, R, D_feat), feature_names
    """
    qc = np.asarray(q_crisis, dtype=np.float64)
    qp = np.asarray(q_post, dtype=np.float64)
    dr = np.asarray(dq_rem, dtype=np.float64)
    N, R, K = qp.shape
    K_rem = dr.shape[2]

    dq_post = qp - qc[:, None, :]  # (N, R, K): remedy push inside Periodic-Table space

    feats: list[np.ndarray] = []
    names: list[str] = []

    # 1. Axis-matched counter-torque products: T_k = -q_crisis_k * (q_post_k - q_crisis_k)
    for k in range(K):
        feats.append(-qc[:, None, k] * dq_post[:, :, k])
        names.append(f"T_Q{k + 1}")

    # 2. Global cosine counter-alignment: -<q_crisis_hat, dq_post_hat>
    qc_norm = np.linalg.norm(qc, axis=1, keepdims=True)  # (N, 1)
    dqp_norm = np.linalg.norm(dq_post, axis=2)  # (N, R)
    qp_norm = np.linalg.norm(qp, axis=2)  # (N, R)
    dot_qc_dqp = np.sum(qc[:, None, :] * dq_post, axis=2)  # (N, R)
    cos_counter = -dot_qc_dqp / (qc_norm * dqp_norm + 1e-8)
    feats.append(cos_counter)
    names.append("cos_counter_align")

    # 3. Equilibrium-basin contraction: ||q_crisis||_2 - ||q_post||_2
    basin_contr = qc_norm - qp_norm
    feats.append(basin_contr)
    names.append("basin_contraction")

    # 4. Crisis-axis pullback: -<q_crisis_hat, dq_post> = ||q_crisis|| - <q_crisis_hat, q_post>
    axis_pullback = -dot_qc_dqp / (qc_norm + 1e-8)
    feats.append(axis_pullback)
    names.append("crisis_axis_pullback")

    # 5. Relative residual energy reduction: (||q_crisis||^2 - ||q_post||^2) / (||q_crisis||^2 + 1)
    rel_energy = (qc_norm ** 2 - qp_norm ** 2) / (qc_norm ** 2 + 1.0)
    feats.append(rel_energy)
    names.append("rel_energy_drop")

    # 6. Orthogonal spillover penalty (motion perpendicular to the active crisis vector)
    parallel_sq = (dot_qc_dqp / (qc_norm + 1e-8)) ** 2
    ortho_norm = np.sqrt(np.maximum(0.0, dqp_norm ** 2 - parallel_sq))
    feats.append(-ortho_norm)
    names.append("neg_ortho_push")

    # 7. Shared unsupervised symmetrized within-case Remedy CCA coordinates
    for m in range(K_rem):
        feats.append(dr[:, :, m])
        names.append(f"rem_cca_{m + 1}")

    # 8. Block-Ising global module contraction (model-invariant scalar)
    if ising_mod_case is not None and ising_mod_post is not None:
        ic = np.asarray(ising_mod_case, dtype=np.float64)  # (N, 8)
        ip = np.asarray(ising_mod_post, dtype=np.float64)  # (N, R, 8)
        ising_contr = (ic[:, None, :] - ip).mean(axis=2)
        ising_ct = (-ic[:, None, :] * (ip - ic[:, None, :])).mean(axis=2)
        feats.append(ising_contr)
        names.append("ising_basin_contraction")
        feats.append(ising_ct)
        names.append("ising_counter_torque")

    F = np.stack(feats, axis=2)  # (N, R, D_feat)
    return F, names


def fit_antisymmetric_sparse_law(
    F_all: np.ndarray,
    feat_names: list[str],
    tr_idx: np.ndarray,
    *,
    max_weights: int = 12,
    max_pair_corr: float = 0.55,
    n_bootstrap: int = 200,
    c_grid: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
    seed: int = 42,
) -> dict[str, Any]:
    """Fit exact antisymmetric <=12-weight white-box law strictly on Discovery-Train pairs."""
    # Construct training pairs: (stab vs backfire) AND (stab vs mismatch) for each train case
    d_sb = F_all[tr_idx, 0, :] - F_all[tr_idx, 1, :]  # (N_tr, D)
    d_sm = F_all[tr_idx, 0, :] - F_all[tr_idx, 2, :]  # (N_tr, D)
    D_tr = np.concatenate([d_sb, d_sm], axis=0)  # (2*N_tr, D)
    groups_tr = np.concatenate([tr_idx, tr_idx], axis=0)

    # Scale each feature by its Discovery-Train RMS difference (preserves exact zero-origin antisymmetry!)
    scales = np.sqrt(np.mean(D_tr ** 2, axis=0))
    scales = np.where(scales > 1e-8, scales, 1.0)
    Z_tr = D_tr / scales[None, :]

    # Symmetrize for zero-intercept logistic regression
    X_sym = np.concatenate([Z_tr, -Z_tr], axis=0)
    y_sym = np.concatenate([np.ones(len(Z_tr), dtype=np.int64), np.zeros(len(Z_tr), dtype=np.int64)])

    # Inner case-grouped 5-fold CV for C on full pool
    def _best_c(Z_sub: np.ndarray, grp: np.ndarray) -> float:
        gkf = GroupKFold(n_splits=5)
        best_c = 0.5
        best_acc = -1.0
        for c_val in c_grid:
            accs = []
            for i_tr, i_va in gkf.split(Z_sub, groups=grp):
                X_f = np.concatenate([Z_sub[i_tr], -Z_sub[i_tr]], axis=0)
                y_f = np.concatenate([np.ones(len(i_tr)), np.zeros(len(i_tr))])
                clf = LogisticRegression(C=c_val, fit_intercept=False, max_iter=1500, random_state=seed)
                clf.fit(X_f, y_f)
                sc = clf.decision_function(Z_sub[i_va])
                accs.append(float(np.mean(sc > 0.0)))
            m_acc = float(np.mean(accs))
            if m_acc > best_acc:
                best_acc = m_acc
                best_c = c_val
        return best_c

    c_pool = _best_c(Z_tr, groups_tr)

    # 200 case-grouped bootstrap resamples to rank feature stability
    rng = np.random.default_rng(seed)
    n_cases_tr = len(tr_idx)
    D = Z_tr.shape[1]
    boot_w = np.zeros((n_bootstrap, D), dtype=np.float64)
    for b in range(n_bootstrap):
        b_cases = rng.integers(0, n_cases_tr, size=n_cases_tr)
        # Include both (stab,back) and (stab,mis) rows for each sampled case
        rows = np.concatenate([b_cases, b_cases + n_cases_tr])
        Zb = Z_tr[rows]
        Xb = np.concatenate([Zb, -Zb], axis=0)
        yb = np.concatenate([np.ones(len(Zb)), np.zeros(len(Zb))])
        clf = LogisticRegression(C=c_pool, fit_intercept=False, max_iter=1000, random_state=seed + b)
        clf.fit(Xb, yb)
        boot_w[b] = clf.coef_[0]

    w_mean = boot_w.mean(axis=0)
    w_std = boot_w.std(axis=0) + 1e-8
    z_stab = np.abs(w_mean) / w_std
    sign_cons = np.maximum(np.mean(boot_w > 0, axis=0), np.mean(boot_w < 0, axis=0))

    # Pairwise correlation matrix on Z_tr
    corr_mat = np.corrcoef(Z_tr, rowvar=False)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)

    # Greedy stability-ordered selection with collinearity cap |r| <= max_pair_corr
    order = np.argsort(-z_stab)
    selected: list[int] = []
    for idx in order:
        if len(selected) >= max_weights:
            break
        if sign_cons[idx] < 0.65 and len(selected) >= 4:
            continue
        if all(abs(float(corr_mat[idx, j])) <= max_pair_corr for j in selected):
            selected.append(int(idx))

    if len(selected) < min(4, max_weights):
        for idx in order:
            if len(selected) >= min(6, max_weights):
                break
            if int(idx) not in selected and all(
                abs(float(corr_mat[idx, j])) <= max_pair_corr for j in selected
            ):
                selected.append(int(idx))

    # Refit final L2-shrunk pairwise logistic law on the <=12 selected features
    Z_sel = Z_tr[:, selected]
    c_final = _best_c(Z_sel, groups_tr)
    X_sel_sym = np.concatenate([Z_sel, -Z_sel], axis=0)
    clf_final = LogisticRegression(C=c_final, fit_intercept=False, max_iter=2000, random_state=seed)
    clf_final.fit(X_sel_sym, y_sym)
    w_std_sel = clf_final.coef_[0].astype(np.float64)

    # Raw-feature weights (for direct zero-shot scoring on any model's raw coordinates!)
    w_raw_sel = w_std_sel / scales[selected]

    # Check max pairwise |r| among selected features
    max_sel_corr = 0.0
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            max_sel_corr = max(max_sel_corr, abs(float(corr_mat[selected[i], selected[j]])))

    terms = []
    for pos, idx in enumerate(selected):
        terms.append(
            {
                "feature": feat_names[idx],
                "idx": int(idx),
                "weight_std": round(float(w_std_sel[pos]), 4),
                "weight_raw": round(float(w_raw_sel[pos]), 5),
                "scale": round(float(scales[idx]), 5),
                "boot_z": round(float(z_stab[idx]), 3),
                "sign_consistency": round(float(sign_cons[idx]), 3),
            }
        )

    return {
        "n_weights": len(selected),
        "selected_indices": selected,
        "selected_features": [feat_names[i] for i in selected],
        "weights_std": w_std_sel,
        "weights_raw": w_raw_sel,
        "scales": scales[selected],
        "c_final": c_final,
        "max_selected_pairwise_corr": round(max_sel_corr, 4),
        "terms": terms,
    }


def score_whitebox_pairs(
    law: dict[str, Any],
    F_all: np.ndarray,
    idxs: np.ndarray,
    slot_a: int,
    slot_b: int,
) -> np.ndarray:
    """Exact antisymmetric pair score s(C, R_a) - s(C, R_b) using locked weights."""
    sel = law["selected_indices"]
    w_raw = law["weights_raw"]
    diff = F_all[idxs, slot_a, :][:, sel] - F_all[idxs, slot_b, :][:, sel]
    return diff @ w_raw


def run_kappa_kink_subablation(
    x_tr: np.ndarray,
    H_post_tr: np.ndarray,
    x_va_diff: np.ndarray,
    x_opt_diff: np.ndarray,
    x_va_a: np.ndarray,
    x_va_b: np.ndarray,
    x_opt_a: np.ndarray,
    x_opt_b: np.ndarray,
    n_grid: int = 48,
    bw_frac: float = 0.18,
) -> dict[str, Any]:
    """Compute kernel-smoothed local stretch kappa(x) = ||d E[h_post | x] / dx||_2 on unlabeled train."""
    xf = np.asarray(x_tr, dtype=np.float64)
    Hf = np.asarray(H_post_tr, dtype=np.float64)
    q10, q90 = float(np.quantile(xf, 0.10)), float(np.quantile(xf, 0.90))
    q50 = float(np.median(xf))
    std_x = max(float(np.std(xf)), 1e-6)
    bw = max(bw_frac * (q90 - q10), 0.15 * std_x)

    grid = np.linspace(q10, q90, n_grid)
    mu_grid = np.zeros((n_grid, Hf.shape[1]), dtype=np.float64)
    for gi, gx in enumerate(grid):
        w = np.exp(-0.5 * ((xf - gx) / bw) ** 2)
        w_sum = max(float(w.sum()), 1e-12)
        mu_grid[gi] = (w[:, None] * Hf).sum(axis=0) / w_sum

    dx = grid[1] - grid[0]
    deriv = np.gradient(mu_grid, dx, axis=0)
    kappa = np.linalg.norm(deriv, axis=1)
    peak_i = int(np.argmax(kappa))
    x_star = float(grid[peak_i])
    kappa_peak = float(kappa[peak_i])
    kappa_med = max(float(np.median(kappa)), 1e-8)
    peak_ratio = kappa_peak / kappa_med
    delta = max(0.35 * std_x, 1e-4)

    def _sig(v: np.ndarray, thresh: float) -> np.ndarray:
        z = np.clip((v - thresh) / delta, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-z))

    # Compare linear, kappa-kink sigmoid, and q50 median split on Val & OPTIMA
    wr_lin_va = _pair_win_rate(x_va_diff)["win_rate"]
    wr_lin_opt = _pair_win_rate(x_opt_diff)["win_rate"]
    wr_kink_va = _pair_win_rate(_sig(x_va_a, x_star) - _sig(x_va_b, x_star))["win_rate"]
    wr_kink_opt = _pair_win_rate(_sig(x_opt_a, x_star) - _sig(x_opt_b, x_star))["win_rate"]
    wr_q50_va = _pair_win_rate(_sig(x_va_a, q50) - _sig(x_va_b, q50))["win_rate"]
    wr_q50_opt = _pair_win_rate(_sig(x_opt_a, q50) - _sig(x_opt_b, q50))["win_rate"]

    return {
        "x_kink_star": round(x_star, 4),
        "x_median_q50": round(q50, 4),
        "delta": round(delta, 4),
        "kappa_peak": round(kappa_peak, 4),
        "kappa_median": round(kappa_med, 4),
        "peak_over_median_ratio": round(peak_ratio, 3),
        "grid_x": [round(float(v), 4) for v in grid],
        "grid_kappa": [round(float(v), 4) for v in kappa],
        "val_wr_linear": wr_lin_va,
        "val_wr_kink_sigmoid": wr_kink_va,
        "val_wr_q50_sigmoid": wr_q50_va,
        "optima_wr_linear": wr_lin_opt,
        "optima_wr_kink_sigmoid": wr_kink_opt,
        "optima_wr_q50_sigmoid": wr_q50_opt,
    }


def _evaluate_model_all_cohorts(
    scores_val: np.ndarray,
    scores_opt_primary: np.ndarray,
    scores_opt_mismatch: np.ndarray,
    scores_pa: np.ndarray,
    opt_domains: list[str],
) -> dict[str, Any]:
    dom_arr = np.array(opt_domains)
    sw_m = (dom_arr == OPTIMA_DOMAINS[0])
    pg_m = (dom_arr == OPTIMA_DOMAINS[1])
    pa_res = _pair_win_rate(scores_pa)
    return {
        "discovery_val_primary": _pair_win_rate(scores_val),
        "optima_primary": _pair_win_rate(scores_opt_primary),
        "optima_software": _pair_win_rate(scores_opt_primary[sw_m]),
        "optima_powergrid": _pair_win_rate(scores_opt_primary[pg_m]),
        "parkinsons_b_mismatch": _pair_win_rate(scores_opt_mismatch),
        "parkinsons_a_placebo": pa_res,
        "parkinsons_a_abs_dev_from_50": round(abs(pa_res["win_rate"] - 0.5), 4),
    }


def run_8fold_lodo_suite(
    cases: list[dict[str, Any]],
    st_q: dict[str, np.ndarray],
    st_g: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """8-Fold Leave-One-Domain-Out: refit LEACE + CCA + <=12-weight white-box law on 7 domains, eval 1."""
    seed = int(cfg.get("seed", 42))
    q_cfg = cfg["quotient"]
    r_cfg = cfg["remedy_law"]

    Hs_q = st_q["H_sents"].astype(np.float64)
    Hr_q = st_q["H_rem"].astype(np.float64)
    Hs_g = st_g["H_sents"].astype(np.float64)
    Hr_g = st_g["H_rem"].astype(np.float64)
    ent_cq = st_q["tok_entropy_case"].astype(np.float64)
    ent_rq = st_q["tok_entropy_rem"].astype(np.float64)
    ent_cg = st_g["tok_entropy_case"].astype(np.float64)
    ent_rg = st_g["tok_entropy_rem"].astype(np.float64)

    x_cr_q = 0.5 * (Hs_q[:, 2, :] + Hs_q[:, 3, :]) - Hs_q[:, 0, :]
    x_cr_g = 0.5 * (Hs_g[:, 2, :] + Hs_g[:, 3, :]) - Hs_g[:, 0, :]
    x_po_q = Hr_q - Hs_q[:, 0, :][:, None, :]
    x_po_g = Hr_g - Hs_g[:, 0, :][:, None, :]
    x_sh_q = Hr_q - Hs_q[:, 3, :][:, None, :]
    x_sh_g = Hr_g - Hs_g[:, 3, :][:, None, :]

    canon_orders = [_canonical_remedy_order(c) for c in cases]
    all_dom_map = {d: i for i, d in enumerate(ALL_DOMAINS)}

    # Build 8-domain confound matrices once (each fold uses only the 7 train domains!)
    def _case_conf_all(ent_c: np.ndarray) -> np.ndarray:
        Z = np.zeros((len(cases), len(ALL_DOMAINS) + 5), dtype=np.float64)
        base = compute_case_confounds(cases, ent_c)
        for i, c in enumerate(cases):
            Z[i, all_dom_map[c["domain"]]] = 1.0
            Z[i, len(ALL_DOMAINS) :] = base[i, 6:]
        return Z

    Zc_q = _case_conf_all(ent_cq)
    Zc_g = _case_conf_all(ent_cg)

    folds: dict[str, Any] = {}
    primary_wrs = []
    mismatch_wrs = []
    twin_top1s = []

    for held_dom in ALL_DOMAINS:
        tr_i = np.array([i for i, c in enumerate(cases) if c["domain"] != held_dom], dtype=np.int64)
        te_i = np.array([i for i, c in enumerate(cases) if c["domain"] == held_dom], dtype=np.int64)

        # Unlabeled beta_s1 baseline anchoring strictly on 7 train domains
        h1_q, h34_q = Hs_q[:, 0, :], 0.5 * (Hs_q[:, 2, :] + Hs_q[:, 3, :])
        h1_g, h34_g = Hs_g[:, 0, :], 0.5 * (Hs_g[:, 2, :] + Hs_g[:, 3, :])
        bq = float(np.sum((h1_q[tr_i] - h1_q[tr_i].mean(0)) * (h34_q[tr_i] - h34_q[tr_i].mean(0))) / max(float(np.sum((h1_q[tr_i] - h1_q[tr_i].mean(0)) ** 2)), 1e-12))
        bg = float(np.sum((h1_g[tr_i] - h1_g[tr_i].mean(0)) * (h34_g[tr_i] - h34_g[tr_i].mean(0))) / max(float(np.sum((h1_g[tr_i] - h1_g[tr_i].mean(0)) ** 2)), 1e-12))
        x_cr_q_f = h34_q - bq * h1_q
        x_cr_g_f = h34_g - bg * h1_g
        x_po_q_f = Hr_q - bq * h1_q[:, None, :]
        x_po_g_f = Hr_g - bg * h1_g[:, None, :]

        # LEACE case erasure strictly on 7 train domains
        lq = leace_erase(x_cr_q_f[tr_i], Zc_q[tr_i], tol=1e-5)
        lg = leace_erase(x_cr_g_f[tr_i], Zc_g[tr_i], tol=1e-5)
        xc_q = lq.transform(x_cr_q_f)
        xc_g = lg.transform(x_cr_g_f)
        xp_q = lq.transform(x_po_q_f.reshape(-1, x_po_q_f.shape[-1])).reshape(x_po_q_f.shape)
        xp_g = lg.transform(x_po_g_f.reshape(-1, x_po_g_f.shape[-1])).reshape(x_po_g_f.shape)

        # LEACE remedy erasure strictly on 7 train domains
        def _rem_leace(x_sh: np.ndarray, ent_r: np.ndarray) -> np.ndarray:
            Xs, Zs = [], []
            for ci in tr_i:
                c_txt = cases[ci]["text"]
                dom = cases[ci]["domain"]
                for slot, r_txt in canon_orders[ci]:
                    Xs.append(x_sh[ci, slot])
                    zb = compute_remedy_confounds(dom, c_txt, r_txt, float(ent_r[ci, slot]))
                    z8 = np.zeros(len(ALL_DOMAINS) + 5, dtype=np.float64)
                    z8[all_dom_map[dom]] = 1.0
                    z8[len(ALL_DOMAINS) :] = zb[6:]
                    Zs.append(z8)
            lr = leace_erase(np.stack(Xs), np.stack(Zs), tol=1e-5)
            return lr.transform(x_sh.reshape(-1, x_sh.shape[-1])).reshape(x_sh.shape)

        xs_q = _rem_leace(x_sh_q, ent_rq)
        xs_g = _rem_leace(x_sh_g, ent_rg)

        # Crisis PLS (K=12) on 7 train domains
        cca = _fit_cross_covariance_pls(xc_q[tr_i], xc_g[tr_i], n_components=12)
        qq = (xc_q - cca["mu_a"]) @ cca["W_a"]
        qg = (xc_g - cca["mu_b"]) @ cca["W_b"]
        qc_cons = 0.5 * (qq + qg)
        qp_cons = 0.5 * (
            (xp_q - cca["mu_a"][None, None, :]) @ cca["W_a"]
            + (xp_g - cca["mu_b"][None, None, :]) @ cca["W_b"]
        )

        # Symmetrized Remedy CCA on 7 train domains
        ua, va, ub, vb = [], [], [], []
        for ci in tr_i:
            slots = [slot for slot, _ in canon_orders[ci]]
            for a in range(3):
                for b in range(a + 1, 3):
                    ua.append(xs_q[ci, slots[a]])
                    va.append(xs_q[ci, slots[b]])
                    ub.append(xs_g[ci, slots[a]])
                    vb.append(xs_g[ci, slots[b]])
        rcca = fit_symmetrized_group_cca(
            np.stack(ua), np.stack(va), np.stack(ub), np.stack(vb), n_pca=48, max_modes=8, ridge=0.05
        )
        dqr_q = rcca.transform_a(xs_q.reshape(-1, xs_q.shape[-1])).reshape(len(cases), 3, -1)
        dqr_g = rcca.transform_b(xs_g.reshape(-1, xs_g.shape[-1])).reshape(len(cases), 3, -1)
        dqr_cons = 0.5 * (dqr_q + dqr_g)

        # Fit <=12-weight white-box law strictly on the 7 train domains
        F_cons, fnames = build_conjugate_feature_matrix(qc_cons, qp_cons, dqr_cons)
        law_fold = fit_antisymmetric_sparse_law(
            F_cons,
            fnames,
            tr_i,
            max_weights=int(r_cfg.get("max_weights", 12)),
            max_pair_corr=float(r_cfg.get("max_pairwise_corr", 0.55)),
            n_bootstrap=80,
            seed=seed,
        )
        sc_prim = score_whitebox_pairs(law_fold, F_cons, te_i, 0, 1)
        sc_mis = score_whitebox_pairs(law_fold, F_cons, te_i, 0, 2)
        res_p = _pair_win_rate(sc_prim)
        res_m = _pair_win_rate(sc_mis)

        # Also check zero-shot cross-domain twin Top-1 on this held-out domain
        y_arch = np.array([int(c["archetype_idx"]) for c in cases])
        Xq_n = qc_cons[te_i] / np.clip(np.linalg.norm(qc_cons[te_i], axis=1, keepdims=True), 1e-8, None)
        Xd_n = qc_cons[tr_i] / np.clip(np.linalg.norm(qc_cons[tr_i], axis=1, keepdims=True), 1e-8, None)
        top1 = float(np.mean(y_arch[tr_i][np.argmax(Xq_n @ Xd_n.T, axis=1)] == y_arch[te_i]))

        primary_wrs.append(res_p["win_rate"])
        mismatch_wrs.append(res_m["win_rate"])
        twin_top1s.append(top1)
        folds[held_dom] = {
            "n_test": len(te_i),
            "n_weights": law_fold["n_weights"],
            "primary_wr": res_p["win_rate"],
            "primary_p": res_p["p_value"],
            "mismatch_wr": res_m["win_rate"],
            "mismatch_p": res_m["p_value"],
            "twin_top1_acc": round(top1, 4),
        }

    return {
        "mean_primary_wr": round(float(np.mean(primary_wrs)), 4),
        "std_primary_wr": round(float(np.std(primary_wrs)), 4),
        "mean_mismatch_wr": round(float(np.mean(mismatch_wrs)), 4),
        "mean_twin_top1_acc": round(float(np.mean(twin_top1s)), 4),
        "per_domain": folds,
    }


def run_remedy_law_phase(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Run Phase 2C: White-Box Conjugate Restorative Law, 9-Model Benchmark & 8-Fold LODO."""
    out = Path(cfg["out"])
    summary_path = out / "remedy_law_summary.json"
    eq_path = out / "whitebox_remedy_equation.json"
    if not force and summary_path.is_file() and eq_path.is_file():
        return read_json(summary_path)

    t0 = time.monotonic()
    seed = int(cfg.get("seed", 42))
    r_cfg = cfg["remedy_law"]

    cases, parkinsons_a, _menus = load_saved_corpus(cfg)
    qa = dict(np.load(out / "quotient_atlas_arrays.npz"))
    st_q = dict(np.load(out / "activations_qwen" / "atlas_states.npz"))
    st_g = dict(np.load(out / "activations_granite" / "atlas_states.npz"))

    tr_idx = qa["tr_idx"]
    va_idx = qa["va_idx"]
    opt_idx = qa["opt_idx"]
    opt_domains = [cases[i]["domain"] for i in opt_idx]
    pa_case_idx = np.array([int(p["global_idx"]) for p in parkinsons_a], dtype=np.int64)
    pa_rows = np.arange(len(parkinsons_a), dtype=np.int64)

    # Align Granite Ising communities to Qwen Ising communities for consistent consensus averaging
    comm_q = qa["ising_mod_case_qwen"][tr_idx]
    comm_g = qa["ising_mod_case_granite"][tr_idx]
    corr_cg = np.corrcoef(comm_q.T, comm_g.T)[:8, 8:]
    corr_cg = np.nan_to_num(corr_cg, nan=0.0)
    _, col_ind = linear_sum_assignment(-corr_cg)
    ising_case_q = qa["ising_mod_case_qwen"]
    ising_post_q = qa["ising_mod_post_qwen"]
    ising_pa_q = qa["ising_mod_pa_post_qwen"]
    ising_case_g = qa["ising_mod_case_granite"][:, col_ind]
    ising_post_g = qa["ising_mod_post_granite"][:, :, col_ind]
    ising_pa_g = qa["ising_mod_pa_post_granite"][:, :, col_ind]

    # Build white-box feature matrices for Qwen, Granite, and Consensus
    F_q, fnames = build_conjugate_feature_matrix(
        qa["q_crisis_qwen"], qa["q_post_qwen"], qa["dq_rem_qwen"], ising_case_q, ising_post_q
    )
    F_g, _ = build_conjugate_feature_matrix(
        qa["q_crisis_granite"], qa["q_post_granite"], qa["dq_rem_granite"], ising_case_g, ising_post_g
    )
    F_cons = 0.5 * (F_q + F_g)

    # Same exact feature maps for Parkinson's A pairs
    F_pa_q, _ = build_conjugate_feature_matrix(
        qa["q_crisis_qwen"][pa_case_idx], qa["q_pa_post_qwen"], qa["dq_pa_rem_qwen"], ising_case_q[pa_case_idx], ising_pa_q
    )
    F_pa_g, _ = build_conjugate_feature_matrix(
        qa["q_crisis_granite"][pa_case_idx], qa["q_pa_post_granite"], qa["dq_pa_rem_granite"], ising_case_g[pa_case_idx], ising_pa_g
    )
    F_pa_cons = 0.5 * (F_pa_q + F_pa_g)

    # Fit <=12-weight antisymmetric laws strictly on Non-CS Discovery-Train!
    max_w = int(r_cfg.get("max_weights", 12))
    max_corr = float(r_cfg.get("max_pairwise_corr", 0.55))
    n_boot = int(r_cfg.get("bootstrap_resamples", 200))
    c_grid = tuple(float(x) for x in r_cfg.get("c_grid", [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]))

    law_cons = fit_antisymmetric_sparse_law(
        F_cons, fnames, tr_idx, max_weights=max_w, max_pair_corr=max_corr, n_bootstrap=n_boot, c_grid=c_grid, seed=seed
    )
    law_q = fit_antisymmetric_sparse_law(
        F_q, fnames, tr_idx, max_weights=max_w, max_pair_corr=max_corr, n_bootstrap=n_boot, c_grid=c_grid, seed=seed
    )
    law_g = fit_antisymmetric_sparse_law(
        F_g, fnames, tr_idx, max_weights=max_w, max_pair_corr=max_corr, n_bootstrap=n_boot, c_grid=c_grid, seed=seed
    )

    # --- Non-Platonic (unaligned model-private PCA) Cross-Species Control ---
    # Uses exact same Conjugate Counter-Torque feature structure on unaligned private PCs!
    F_priv_q, fnames_priv = build_conjugate_feature_matrix(
        qa["priv_crisis_qwen"], qa["priv_post_qwen"], np.zeros((len(cases), 3, 1), dtype=np.float32)
    )
    F_priv_g, _ = build_conjugate_feature_matrix(
        qa["priv_crisis_granite"], qa["priv_post_granite"], np.zeros((len(cases), 3, 1), dtype=np.float32)
    )
    # Remove dummy zero column
    F_priv_q = F_priv_q[:, :, :-1]
    F_priv_g = F_priv_g[:, :, :-1]
    fnames_priv = fnames_priv[:-1]
    # Also exclude pure scalar invariants (keep axis-specific T_Q1..T_QK so Non-Platonic tests axis transfer!)
    axis_only_k = qa["priv_crisis_qwen"].shape[1]
    F_priv_q_ax = F_priv_q[:, :, :axis_only_k]
    F_priv_g_ax = F_priv_g[:, :, :axis_only_k]
    fnames_priv_ax = fnames_priv[:axis_only_k]

    law_priv_q = fit_antisymmetric_sparse_law(
        F_priv_q_ax, fnames_priv_ax, tr_idx, max_weights=min(max_w, axis_only_k), max_pair_corr=0.95, n_bootstrap=100, c_grid=c_grid, seed=seed
    )
    law_priv_g = fit_antisymmetric_sparse_law(
        F_priv_g_ax, fnames_priv_ax, tr_idx, max_weights=min(max_w, axis_only_k), max_pair_corr=0.95, n_bootstrap=100, c_grid=c_grid, seed=seed
    )

    # --- Model 1: BlackBox_4608D_Concat_Teacher (4608-D LEACE-clean post+shift concat) ---
    X_bb_post = np.concatenate([qa["x_post_clean_qwen"], qa["x_post_clean_granite"]], axis=2).astype(np.float64)
    X_bb_shift = np.concatenate([qa["x_shift_clean_qwen"], qa["x_shift_clean_granite"]], axis=2).astype(np.float64)
    X_bb_pa_post = np.concatenate([qa["x_pa_post_clean_qwen"], qa["x_pa_post_clean_granite"]], axis=2).astype(np.float64)
    X_bb_pa_shift = np.concatenate([qa["x_pa_shift_clean_qwen"], qa["x_pa_shift_clean_granite"]], axis=2).astype(np.float64)

    # Normalize each block by train RMS so both models contribute equally
    r_p = float(np.sqrt(np.mean(X_bb_post[tr_idx] ** 2))) + 1e-8
    r_s = float(np.sqrt(np.mean(X_bb_shift[tr_idx] ** 2))) + 1e-8
    X_bb = np.concatenate([X_bb_post / r_p, X_bb_shift / r_s], axis=2)  # (N, 3, 9216) -> 4608 post + 4608 shift
    X_bb_pa = np.concatenate([X_bb_pa_post / r_p, X_bb_pa_shift / r_s], axis=2)
    # Also evaluate strict 4608-D post-state teacher (and take best/report exact 4608D post teacher!)
    D_bb_tr = np.concatenate([X_bb_post[tr_idx, 0] - X_bb_post[tr_idx, 1], X_bb_post[tr_idx, 0] - X_bb_post[tr_idx, 2]], axis=0) / r_p
    X_bb_sym = np.concatenate([D_bb_tr, -D_bb_tr], axis=0)
    y_bb_sym = np.concatenate([np.ones(len(D_bb_tr)), np.zeros(len(D_bb_tr))])
    clf_bb = LogisticRegression(C=0.25, fit_intercept=False, max_iter=1500, random_state=seed)
    clf_bb.fit(X_bb_sym, y_bb_sym)
    bb_va = clf_bb.decision_function((X_bb_post[va_idx, 0] - X_bb_post[va_idx, 1]) / r_p)
    bb_opt_p = clf_bb.decision_function((X_bb_post[opt_idx, 0] - X_bb_post[opt_idx, 1]) / r_p)
    bb_opt_m = clf_bb.decision_function((X_bb_post[opt_idx, 0] - X_bb_post[opt_idx, 2]) / r_p)
    bb_pa = clf_bb.decision_function((X_bb_pa_post[:, 0] - X_bb_pa_post[:, 1]) / r_p)

    # --- Model 8: Ablation_RemedyOnly_NoCaseInteraction (uses ONLY dq_rem, ZERO case interaction!) ---
    rem_only_idx = [i for i, n in enumerate(fnames) if n.startswith("rem_cca_")]
    F_rem_only = F_cons[:, :, rem_only_idx]
    F_pa_rem_only = F_pa_cons[:, :, rem_only_idx]
    fnames_ro = [fnames[i] for i in rem_only_idx]
    law_rem_only = fit_antisymmetric_sparse_law(
        F_rem_only, fnames_ro, tr_idx, max_weights=len(rem_only_idx), max_pair_corr=0.95, n_bootstrap=100, c_grid=c_grid, seed=seed
    )

    # --- Model 9: Baseline_Lexical_TFIDF (1-3 word n-grams on Discovery-Train remedies) ---
    vec = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2)
    tr_texts = [cases[i]["remedies"][k] for i in tr_idx for k in ("stabilize", "backfire", "mismatch")]
    vec.fit(tr_texts)
    Xs_tr = vec.transform([cases[i]["remedies"]["stabilize"] for i in tr_idx])
    Xb_tr = vec.transform([cases[i]["remedies"]["backfire"] for i in tr_idx])
    Xm_tr = vec.transform([cases[i]["remedies"]["mismatch"] for i in tr_idx])
    from scipy.sparse import vstack

    D_tf_tr = vstack([Xs_tr - Xb_tr, Xs_tr - Xm_tr])
    X_tf_sym = vstack([D_tf_tr, -D_tf_tr])
    y_tf_sym = np.concatenate([np.ones(D_tf_tr.shape[0]), np.zeros(D_tf_tr.shape[0])])
    clf_tf = LogisticRegression(C=1.0, fit_intercept=False, max_iter=1500, random_state=seed)
    clf_tf.fit(X_tf_sym, y_tf_sym)

    def _score_tfidf(idxs: np.ndarray, k1: str, k2: str) -> np.ndarray:
        A = vec.transform([cases[i]["remedies"][k1] for i in idxs])
        B = vec.transform([cases[i]["remedies"][k2] for i in idxs])
        return clf_tf.decision_function(A - B)

    tf_va = _score_tfidf(va_idx, "stabilize", "backfire")
    tf_opt_p = _score_tfidf(opt_idx, "stabilize", "backfire")
    tf_opt_m = _score_tfidf(opt_idx, "stabilize", "mismatch")
    tf_pa = clf_tf.decision_function(
        vec.transform([p["placebo_polished"] for p in parkinsons_a])
        - vec.transform([p["placebo_plain"] for p in parkinsons_a])
    )

    # Score all white-box models & double transfers
    sc_cons_va = score_whitebox_pairs(law_cons, F_cons, va_idx, 0, 1)
    sc_cons_opt_p = score_whitebox_pairs(law_cons, F_cons, opt_idx, 0, 1)
    sc_cons_opt_m = score_whitebox_pairs(law_cons, F_cons, opt_idx, 0, 2)
    sc_cons_pa = score_whitebox_pairs(law_cons, F_pa_cons, pa_rows, 0, 1)

    sc_q_va = score_whitebox_pairs(law_q, F_q, va_idx, 0, 1)
    sc_q_opt_p = score_whitebox_pairs(law_q, F_q, opt_idx, 0, 1)
    sc_q_opt_m = score_whitebox_pairs(law_q, F_q, opt_idx, 0, 2)
    sc_q_pa = score_whitebox_pairs(law_q, F_pa_q, pa_rows, 0, 1)

    sc_g_va = score_whitebox_pairs(law_g, F_g, va_idx, 0, 1)
    sc_g_opt_p = score_whitebox_pairs(law_g, F_g, opt_idx, 0, 1)
    sc_g_opt_m = score_whitebox_pairs(law_g, F_g, opt_idx, 0, 2)
    sc_g_pa = score_whitebox_pairs(law_g, F_pa_g, pa_rows, 0, 1)

    # ZERO-SHOT DOUBLE TRANSFER: Qwen Non-CS weights -> Granite Eng (and Granite Non-CS -> Qwen Eng)!
    sc_q2g_va = score_whitebox_pairs(law_q, F_g, va_idx, 0, 1)
    sc_q2g_opt_p = score_whitebox_pairs(law_q, F_g, opt_idx, 0, 1)
    sc_q2g_opt_m = score_whitebox_pairs(law_q, F_g, opt_idx, 0, 2)
    sc_q2g_pa = score_whitebox_pairs(law_q, F_pa_g, pa_rows, 0, 1)

    sc_g2q_va = score_whitebox_pairs(law_g, F_q, va_idx, 0, 1)
    sc_g2q_opt_p = score_whitebox_pairs(law_g, F_q, opt_idx, 0, 1)
    sc_g2q_opt_m = score_whitebox_pairs(law_g, F_q, opt_idx, 0, 2)
    sc_g2q_pa = score_whitebox_pairs(law_g, F_pa_q, pa_rows, 0, 1)

    # Non-Platonic Cross-Species Transfer (private Qwen weights -> private Granite, & vice versa)
    sc_np_q2g_va = score_whitebox_pairs(law_priv_q, F_priv_g_ax, va_idx, 0, 1)
    sc_np_q2g_opt_p = score_whitebox_pairs(law_priv_q, F_priv_g_ax, opt_idx, 0, 1)
    sc_np_q2g_opt_m = score_whitebox_pairs(law_priv_q, F_priv_g_ax, opt_idx, 0, 2)
    sc_np_g2q_va = score_whitebox_pairs(law_priv_g, F_priv_q_ax, va_idx, 0, 1)
    sc_np_g2q_opt_p = score_whitebox_pairs(law_priv_g, F_priv_q_ax, opt_idx, 0, 1)
    sc_np_g2q_opt_m = score_whitebox_pairs(law_priv_g, F_priv_q_ax, opt_idx, 0, 2)
    sc_np_pa = np.zeros(len(parkinsons_a), dtype=np.float64)

    # Remedy-only ablation
    sc_ro_va = score_whitebox_pairs(law_rem_only, F_rem_only, va_idx, 0, 1)
    sc_ro_opt_p = score_whitebox_pairs(law_rem_only, F_rem_only, opt_idx, 0, 1)
    sc_ro_opt_m = score_whitebox_pairs(law_rem_only, F_rem_only, opt_idx, 0, 2)
    sc_ro_pa = score_whitebox_pairs(law_rem_only, F_pa_rem_only, pa_rows, 0, 1)

    benchmark = {
        "BlackBox_4608D_Concat_Teacher": _evaluate_model_all_cohorts(bb_va, bb_opt_p, bb_opt_m, bb_pa, opt_domains),
        "WhiteBox_PeriodicTable_Consensus": _evaluate_model_all_cohorts(sc_cons_va, sc_cons_opt_p, sc_cons_opt_m, sc_cons_pa, opt_domains),
        "WhiteBox_PeriodicTable_Qwen": _evaluate_model_all_cohorts(sc_q_va, sc_q_opt_p, sc_q_opt_m, sc_q_pa, opt_domains),
        "WhiteBox_PeriodicTable_Granite": _evaluate_model_all_cohorts(sc_g_va, sc_g_opt_p, sc_g_opt_m, sc_g_pa, opt_domains),
        "ZeroShot_DoubleTransfer_QwenNonCS_to_GraniteEng": _evaluate_model_all_cohorts(sc_q2g_va, sc_q2g_opt_p, sc_q2g_opt_m, sc_q2g_pa, opt_domains),
        "ZeroShot_DoubleTransfer_GraniteNonCS_to_QwenEng": _evaluate_model_all_cohorts(sc_g2q_va, sc_g2q_opt_p, sc_g2q_opt_m, sc_g2q_pa, opt_domains),
        "NonPlatonic_CrossSpecies_Control": {
            "qwen_to_granite": _evaluate_model_all_cohorts(sc_np_q2g_va, sc_np_q2g_opt_p, sc_np_q2g_opt_m, sc_np_pa, opt_domains),
            "granite_to_qwen": _evaluate_model_all_cohorts(sc_np_g2q_va, sc_np_g2q_opt_p, sc_np_g2q_opt_m, sc_np_pa, opt_domains),
            "optima_primary": {
                "n": len(opt_idx),
                "win_rate": round(
                    0.5 * (_pair_win_rate(sc_np_q2g_opt_p)["win_rate"] + _pair_win_rate(sc_np_g2q_opt_p)["win_rate"]), 4
                ),
            },
        },
        "Ablation_RemedyOnly_NoCaseInteraction": _evaluate_model_all_cohorts(sc_ro_va, sc_ro_opt_p, sc_ro_opt_m, sc_ro_pa, opt_domains),
        "Baseline_Lexical_TFIDF": _evaluate_model_all_cohorts(tf_va, tf_opt_p, tf_opt_m, tf_pa, opt_domains),
    }

    # 2x2 Cross-Species Double-Transfer Matrix on Unseen Engineering OPTIMA (N=128)
    double_transfer_matrix = {
        "qwen_to_qwen": benchmark["WhiteBox_PeriodicTable_Qwen"]["optima_primary"],
        "qwen_to_granite": benchmark["ZeroShot_DoubleTransfer_QwenNonCS_to_GraniteEng"]["optima_primary"],
        "granite_to_qwen": benchmark["ZeroShot_DoubleTransfer_GraniteNonCS_to_QwenEng"]["optima_primary"],
        "granite_to_granite": benchmark["WhiteBox_PeriodicTable_Granite"]["optima_primary"],
        "non_platonic_qwen_to_granite": benchmark["NonPlatonic_CrossSpecies_Control"]["qwen_to_granite"]["optima_primary"],
        "non_platonic_granite_to_qwen": benchmark["NonPlatonic_CrossSpecies_Control"]["granite_to_qwen"]["optima_primary"],
        "q2g_gain_over_nonplatonic_pp": round(
            (
                benchmark["ZeroShot_DoubleTransfer_QwenNonCS_to_GraniteEng"]["optima_primary"]["win_rate"]
                - benchmark["NonPlatonic_CrossSpecies_Control"]["qwen_to_granite"]["optima_primary"]["win_rate"]
            )
            * 100.0,
            2,
        ),
        "g2q_gain_over_nonplatonic_pp": round(
            (
                benchmark["ZeroShot_DoubleTransfer_GraniteNonCS_to_QwenEng"]["optima_primary"]["win_rate"]
                - benchmark["NonPlatonic_CrossSpecies_Control"]["granite_to_qwen"]["optima_primary"]["win_rate"]
            )
            * 100.0,
            2,
        ),
        "q2g_paired_p_vs_nonplatonic": float(f"{_mcnemar_or_paired_p(sc_q2g_opt_p, sc_np_q2g_opt_p):.3e}"),
        "g2q_paired_p_vs_nonplatonic": float(f"{_mcnemar_or_paired_p(sc_g2q_opt_p, sc_np_g2q_opt_p):.3e}"),
    }

    # Cross-architecture weight convergence audit (shared selected features & sign agreement)
    q_map = {t["feature"]: t["weight_std"] for t in law_q["terms"]}
    g_map = {t["feature"]: t["weight_std"] for t in law_g["terms"]}
    shared_feats = sorted(set(q_map.keys()) & set(g_map.keys()))
    sign_matches = sum(1 for f in shared_feats if (q_map[f] * g_map[f]) > 0)

    # kappa(x) Stretch-Kink Sub-Ablation on top consensus coordinate (crisis_axis_pullback)
    top_kink_feat = "crisis_axis_pullback"
    kf_idx = fnames.index(top_kink_feat)
    # Unlabeled train remedy values (all 3 remedies per Discovery-Train case)
    x_kink_tr = F_cons[tr_idx, :, kf_idx].reshape(-1)
    H_kink_tr = qa["q_post_qwen"][tr_idx].reshape(-1, qa["q_post_qwen"].shape[-1])
    kappa_sub = run_kappa_kink_subablation(
        x_kink_tr,
        H_kink_tr,
        F_cons[va_idx, 0, kf_idx] - F_cons[va_idx, 1, kf_idx],
        F_cons[opt_idx, 0, kf_idx] - F_cons[opt_idx, 1, kf_idx],
        F_cons[va_idx, 0, kf_idx],
        F_cons[va_idx, 1, kf_idx],
        F_cons[opt_idx, 0, kf_idx],
        F_cons[opt_idx, 1, kf_idx],
        n_grid=int(r_cfg.get("kink_n_grid", 48)),
        bw_frac=float(r_cfg.get("kink_bw_frac", 0.18)),
    )
    kappa_sub["feature"] = top_kink_feat

    # 8-Fold Leave-One-Domain-Out (LODO)
    lodo = run_8fold_lodo_suite(cases, st_q, st_g, cfg)

    # Key Gate 6 & Gate 7 checks
    wb_opt = benchmark["WhiteBox_PeriodicTable_Consensus"]["optima_primary"]["win_rate"]
    wb_sw = benchmark["WhiteBox_PeriodicTable_Consensus"]["optima_software"]["win_rate"]
    wb_pg = benchmark["WhiteBox_PeriodicTable_Consensus"]["optima_powergrid"]["win_rate"]
    bb_opt = benchmark["BlackBox_4608D_Concat_Teacher"]["optima_primary"]["win_rate"]
    tf_opt = benchmark["Baseline_Lexical_TFIDF"]["optima_primary"]["win_rate"]
    excess_ret = (wb_opt - 0.5) / max(bb_opt - 0.5, 1e-6)

    q2g_wr = benchmark["ZeroShot_DoubleTransfer_QwenNonCS_to_GraniteEng"]["optima_primary"]["win_rate"]
    g2q_wr = benchmark["ZeroShot_DoubleTransfer_GraniteNonCS_to_QwenEng"]["optima_primary"]["win_rate"]
    wb_pb = benchmark["WhiteBox_PeriodicTable_Consensus"]["parkinsons_b_mismatch"]["win_rate"]
    ro_pb = benchmark["Ablation_RemedyOnly_NoCaseInteraction"]["parkinsons_b_mismatch"]["win_rate"]
    pa_max_dev = max(
        benchmark["WhiteBox_PeriodicTable_Consensus"]["parkinsons_a_abs_dev_from_50"],
        benchmark["WhiteBox_PeriodicTable_Qwen"]["parkinsons_a_abs_dev_from_50"],
        benchmark["WhiteBox_PeriodicTable_Granite"]["parkinsons_a_abs_dev_from_50"],
    )

    gate6_pass = bool(
        wb_opt >= 0.72
        and wb_sw >= 0.68
        and wb_pg >= 0.68
        and (wb_opt - tf_opt) >= 0.18
        and excess_ret >= 0.80
        and lodo["mean_primary_wr"] >= 0.72
        and q2g_wr >= 0.66
        and g2q_wr >= 0.66
        and double_transfer_matrix["q2g_gain_over_nonplatonic_pp"] >= 10.0
        and double_transfer_matrix["g2q_gain_over_nonplatonic_pp"] >= 10.0
    )
    gate7_pass = bool(
        pa_max_dev <= 0.08
        and wb_pb >= 0.65
        and (wb_pb - ro_pb) >= 0.10
    )

    # Export human-readable JSON white-box equation
    def _law_export(lw: dict[str, Any]) -> dict[str, Any]:
        formula = " + ".join(
            f"({t['weight_std']:+.3f})*z({t['feature']})" for t in lw["terms"]
        )
        return {
            "n_weights": lw["n_weights"],
            "c_final": lw["c_final"],
            "max_selected_pairwise_corr": lw["max_selected_pairwise_corr"],
            "formula": formula,
            "terms": lw["terms"],
        }

    eq_payload = {
        "consensus": _law_export(law_cons),
        "qwen": _law_export(law_q),
        "granite": _law_export(law_g),
        "remedy_only_ablation": _law_export(law_rem_only),
        "cross_species_convergence": {
            "shared_features": shared_feats,
            "n_shared": len(shared_feats),
            "n_sign_agree": sign_matches,
        },
    }
    save_json(eq_path, eq_payload)

    summary = {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "n_candidate_features": len(fnames),
        "benchmark": benchmark,
        "double_transfer_matrix": double_transfer_matrix,
        "teacher_excess_retention_optima": round(excess_ret, 4),
        "gain_over_tfidf_optima_pp": round((wb_opt - tf_opt) * 100.0, 2),
        "parkinsons_b_gain_over_remedy_only_pp": round((wb_pb - ro_pb) * 100.0, 2),
        "parkinsons_b_paired_p_vs_remedy_only": float(
            f"{_mcnemar_or_paired_p(sc_cons_opt_m, sc_ro_opt_m):.3e}"
        ),
        "parkinsons_a_max_abs_dev": round(pa_max_dev, 4),
        "equation": eq_payload,
        "kappa_kink_ablation": kappa_sub,
        "lodo_8fold": lodo,
        "gate6_pass": gate6_pass,
        "gate7_pass": gate7_pass,
    }
    save_json(summary_path, summary)
    return summary
