"""Phase 2B: Bidirectional Behavioral Belief Manifold & Geiger's Inverse Belief-to-Activation Test.

Strictly unsupervised fitting (ZERO archetype or remedy labels used in fitting G_inv or clr):
  1. Applies unlabeled per-permutation contextual calibration to debiased 8-way log-probabilities
     before mapping into centered log-ratio (clr) simplex coordinates b^(M)(C).
  2. Forward Activation <-> Behavioral Belief RSA on the 128 Unseen OPTIMA cases, comparing
     Unsupervised Quotient Space vs. Raw Unquotiented Space across both Qwen3-4B & Granite-3.1-2B
     (reporting both 128-case pairwise RSA and 8-mode geometric centroid RSA).
  3. Geiger's Inverse Belief-to-Activation Trajectory Test: fits CV-regularized ridge inverse
     map G_inv^(M): b -> q_crisis on unlabeled Discovery-Train, smoothly interpolates geodesically
     on the probability simplex across all 28 opposing crisis-mode pairs on Unseen OPTIMA,
     and compares midpoint off-manifold k-NN distance ratio d_off (normalized by each cloud's
     local k-NN manifold density) against naive unquotiented chord interpolation!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr, wilcoxon

from neural_mri.system_atlas import read_json, save_json
from neural_mri.system_atlas.corpus_atlas import ARCHETYPES, load_saved_corpus


def compute_clr_belief_coords(
    belief_log_probs: np.ndarray,
    domains: list[str],
    belief_log_probs_perms: np.ndarray | None = None,
) -> np.ndarray:
    """Compute unlabeled contextually calibrated centered log-ratio (clr) simplex coordinates."""
    dom_arr = np.array(domains)
    if belief_log_probs_perms is not None and belief_log_probs_perms.ndim == 3:
        lpp = np.asarray(belief_log_probs_perms, dtype=np.float64)
        lp_cal = np.zeros_like(lpp)
        for p_i in range(lpp.shape[0]):
            for d in sorted(set(domains)):
                m = (dom_arr == d)
                lp_cal[p_i, m] = lpp[p_i, m] - lpp[p_i, m].mean(axis=0, keepdims=True)
        lp = lp_cal.mean(axis=0)
    else:
        lp = np.asarray(belief_log_probs, dtype=np.float64)
    clr = lp - lp.mean(axis=1, keepdims=True)
    out = np.zeros_like(clr)
    for d in sorted(set(domains)):
        m = (dom_arr == d)
        out[m] = clr[m] - clr[m].mean(axis=0, keepdims=True)
    return out


def compute_calibrated_probs(
    belief_log_probs: np.ndarray,
    domains: list[str],
    belief_log_probs_perms: np.ndarray | None = None,
) -> np.ndarray:
    """Contextually calibrated 8-way behavioral probabilities (100% unlabeled)."""
    B = compute_clr_belief_coords(belief_log_probs, domains, belief_log_probs_perms)
    m = B.max(axis=1, keepdims=True)
    e = np.exp(B - m)
    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)


def fit_inverse_belief_map(
    B_train: np.ndarray,
    Q_train: np.ndarray,
    ridge: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit purely unlabeled linear ridge inverse map G_inv: b -> q on Discovery-Train.

    When ridge is None, chooses optimal ridge from [1, 5, 20, 60, 150, 400] via
    deterministic 5-fold CV strictly on unlabeled Discovery-Train.
    """
    B = np.asarray(B_train, dtype=np.float64)
    Q = np.asarray(Q_train, dtype=np.float64)
    mu_b = B.mean(axis=0, keepdims=True)
    mu_q = Q.mean(axis=0, keepdims=True)
    Bc = B - mu_b
    Qc = Q - mu_q
    n, p = Bc.shape

    if ridge is None:
        best_r = 20.0
        best_mse = float("inf")
        n_folds = min(5, max(2, n // 4))
        for cand in (1.0, 5.0, 20.0, 60.0, 150.0, 400.0):
            mses = []
            for f in range(n_folds):
                va_m = (np.arange(n) % n_folds) == f
                tr_m = ~va_m
                Bf, Qf = Bc[tr_m], Qc[tr_m]
                Wf = np.linalg.solve(Bf.T @ Bf + cand * np.eye(p), Bf.T @ Qf)
                pred = Bc[va_m] @ Wf
                mses.append(float(np.mean((Qc[va_m] - pred) ** 2)))
            mm = float(np.mean(mses))
            if mm < best_mse:
                best_mse = mm
                best_r = cand
        ridge_use = best_r
    else:
        ridge_use = float(ridge)

    A = Bc.T @ Bc + ridge_use * np.eye(p, dtype=np.float64)
    W = np.linalg.solve(A, Bc.T @ Qc)
    return W, mu_b.ravel(), mu_q.ravel()


def _knn_off_manifold_ratio(points: np.ndarray, cloud: np.ndarray, k: int = 5) -> np.ndarray:
    """Off-manifold k-NN distance normalized by the cloud's own median k-NN density scale.

    A value of 1.0 means the interpolated point sits at the exact typical k-NN density of real
    data points on the manifold; values > 1.0 quantify cutting off-manifold into sparse voids,
    making ratios directly comparable across different ambient dimensions.
    """
    cloud_f = np.asarray(cloud, dtype=np.float64)
    pts_f = np.asarray(points, dtype=np.float64)
    k_eff = min(k, max(1, cloud_f.shape[0] - 1))

    # Cloud self k-NN scale (excluding self)
    c_sq = np.sum(cloud_f ** 2, axis=1, keepdims=True)
    D_cc = np.sqrt(np.maximum(0.0, c_sq + c_sq.T - 2.0 * (cloud_f @ cloud_f.T)))
    np.fill_diagonal(D_cc, np.inf)
    self_knn = np.partition(D_cc, kth=k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)
    local_scale = max(float(np.median(self_knn)), 1e-8)

    p_sq = np.sum(pts_f ** 2, axis=1, keepdims=True)
    D_pc = np.sqrt(np.maximum(0.0, p_sq + c_sq.T - 2.0 * (pts_f @ cloud_f.T)))
    pt_knn = np.partition(D_pc, kth=k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)
    return pt_knn / local_scale


def evaluate_belief_manifold_for_model(
    belief_log_probs: np.ndarray,
    belief_probs: np.ndarray,
    q_crisis: np.ndarray,
    h_raw: np.ndarray,
    domains: list[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    opt_idx: np.ndarray,
    y_arch: np.ndarray,
    *,
    belief_log_probs_perms: np.ndarray | None = None,
    ridge: float | None = None,
    n_steps: int = 11,
    knn_k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Forward RSA and Inverse Belief-to-Activation path test for one model."""
    B_all = compute_clr_belief_coords(belief_log_probs, domains, belief_log_probs_perms)
    P_cal = compute_calibrated_probs(belief_log_probs, domains, belief_log_probs_perms)

    # Center q_crisis per domain (unlabeled!) to match per-domain centered B for RSA
    dom_arr = np.array(domains)
    q_dc = np.asarray(q_crisis, dtype=np.float64).copy()
    for d in sorted(set(domains)):
        m = (dom_arr == d)
        q_dc[m] -= q_dc[m].mean(axis=0, keepdims=True)

    # 1. Forward Activation <-> Behavioral Belief RSA on Unseen OPTIMA (128 cases)
    d_behav_opt = pdist(B_all[opt_idx], metric="cosine")
    d_quot_opt = pdist(q_dc[opt_idx], metric="cosine")
    d_quot_euc_opt = pdist(q_dc[opt_idx], metric="euclidean")
    d_raw_opt = pdist(h_raw[opt_idx], metric="cosine")

    rsa_quot_cos = spearmanr(d_quot_opt, d_behav_opt)
    rsa_quot_euc = spearmanr(d_quot_euc_opt, d_behav_opt)
    rsa_raw_cos = spearmanr(d_raw_opt, d_behav_opt)

    # 8-mode archetype centroid geometric RSA on Unseen OPTIMA (28 mode pairs!)
    y_opt = y_arch[opt_idx]
    b_means = np.stack([B_all[opt_idx][y_opt == k].mean(axis=0) for k in range(8)], axis=0)
    q_means_dc = np.stack([q_dc[opt_idx][y_opt == k].mean(axis=0) for k in range(8)], axis=0)
    h_means_raw = np.stack([h_raw[opt_idx][y_opt == k].mean(axis=0) for k in range(8)], axis=0)
    rsa_mode_quot = spearmanr(pdist(q_means_dc, "cosine"), pdist(b_means, "cosine"))
    rsa_mode_raw = spearmanr(pdist(h_means_raw, "cosine"), pdist(b_means, "cosine"))

    # Mantel permutation test (2000 permutations) for 128-case OPTIMA RSA
    rng = np.random.default_rng(seed)
    D_q_sq = squareform(d_quot_opt)
    D_b_sq = squareform(d_behav_opt)
    ti, tj = np.triu_indices(len(opt_idx), k=1)
    rq = rankdata(D_q_sq[ti, tj])
    rq_c = rq - rq.mean()
    rq_n = rq_c / max(float(np.linalg.norm(rq_c)), 1e-12)
    rb_base = rankdata(D_b_sq[ti, tj])
    rb_std = max(float(np.linalg.norm(rb_base - rb_base.mean())), 1e-12)
    obs_rs = float(rsa_quot_cos.statistic)
    exceed = 0
    n_perm = 2000
    for _ in range(n_perm):
        p = rng.permutation(len(opt_idx))
        vp = D_b_sq[np.ix_(p, p)][ti, tj]
        rp = rankdata(vp)
        r_p = float(np.dot(rq_n, rp - rp.mean()) / rb_std)
        if r_p >= obs_rs:
            exceed += 1
    rsa_mantel_p = float((exceed + 1) / (n_perm + 1))

    # Discovery-Val RSA
    d_behav_va = pdist(B_all[va_idx], metric="cosine")
    d_quot_va = pdist(q_dc[va_idx], metric="cosine")
    d_raw_va = pdist(h_raw[va_idx], metric="cosine")
    rsa_val_quot = float(spearmanr(d_quot_va, d_behav_va).statistic)
    rsa_val_raw = float(spearmanr(d_raw_va, d_behav_va).statistic)

    # Calibrated 8-way behavioral accuracy (post-hoc audit only)
    cal_acc_disc = float(np.mean(np.argmax(P_cal[tr_idx], axis=1) == y_arch[tr_idx]))
    cal_acc_val = float(np.mean(np.argmax(P_cal[va_idx], axis=1) == y_arch[va_idx]))
    cal_acc_opt = float(np.mean(np.argmax(P_cal[opt_idx], axis=1) == y_opt))

    # 2. Geiger's Inverse Belief-to-Activation Trajectory Test
    W_inv, mu_b, mu_q = fit_inverse_belief_map(B_all[tr_idx], q_dc[tr_idx], ridge=ridge)
    Q_hat_va = (B_all[va_idx] - mu_b) @ W_inv + mu_q
    Q_hat_opt = (B_all[opt_idx] - mu_b) @ W_inv + mu_q

    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    r2_va = _r2(q_dc[va_idx], Q_hat_va)
    r2_opt = _r2(q_dc[opt_idx], Q_hat_opt)

    # Empirical quantile shell radius on Discovery-Train (unlabeled)
    tr_radii = np.linalg.norm(q_dc[tr_idx] - mu_q, axis=1)
    r_shell = float(np.median(tr_radii))

    cloud_quot = q_dc[opt_idx]
    cloud_raw = h_raw[opt_idx].astype(np.float64)

    lambdas = np.linspace(0.0, 1.0, n_steps)
    mid_idx = n_steps // 2

    inv_mid_doff: list[float] = []
    quot_chord_mid_doff: list[float] = []
    raw_chord_mid_doff: list[float] = []
    curve_inv = np.zeros(n_steps, dtype=np.float64)
    curve_raw = np.zeros(n_steps, dtype=np.float64)

    n_pairs = 0
    for a in range(8):
        for b in range(a + 1, 8):
            b_path = (1.0 - lambdas[:, None]) * b_means[a][None, :] + lambdas[:, None] * b_means[b][None, :]
            q_inv_raw = (b_path - mu_b[None, :]) @ W_inv + mu_q[None, :]
            rel = q_inv_raw - mu_q[None, :]
            rel_norm = np.clip(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8, None)
            # Soft shell projection matching empirical median radius (interpolated cleanly between endpoint radii)
            r_a = float(np.linalg.norm(q_means_dc[a] - mu_q))
            r_b = float(np.linalg.norm(q_means_dc[b] - mu_q))
            r_tgt = 0.5 * ((1.0 - lambdas[:, None]) * r_a + lambdas[:, None] * r_b) + 0.5 * r_shell
            q_inv_shell = mu_q[None, :] + rel * (r_tgt / rel_norm)

            q_chord = (1.0 - lambdas[:, None]) * q_means_dc[a][None, :] + lambdas[:, None] * q_means_dc[b][None, :]
            h_chord = (1.0 - lambdas[:, None]) * h_means_raw[a][None, :] + lambdas[:, None] * h_means_raw[b][None, :]

            d_inv = _knn_off_manifold_ratio(q_inv_shell, cloud_quot, k=knn_k)
            d_qch = _knn_off_manifold_ratio(q_chord, cloud_quot, k=knn_k)
            d_rch = _knn_off_manifold_ratio(h_chord, cloud_raw, k=knn_k)

            inv_mid_doff.append(float(d_inv[mid_idx]))
            quot_chord_mid_doff.append(float(d_qch[mid_idx]))
            raw_chord_mid_doff.append(float(d_rch[mid_idx]))
            curve_inv += d_inv
            curve_raw += d_rch
            n_pairs += 1

    curve_inv /= max(n_pairs, 1)
    curve_raw /= max(n_pairs, 1)
    inv_arr = np.array(inv_mid_doff)
    raw_arr = np.array(raw_chord_mid_doff)
    qch_arr = np.array(quot_chord_mid_doff)

    w_p = float(wilcoxon(inv_arr, raw_arr, alternative="less").pvalue) if np.any(inv_arr != raw_arr) else 1.0
    rel_reduction_pct = float((raw_arr.mean() - inv_arr.mean()) / max(raw_arr.mean(), 1e-8) * 100.0)

    mean_p_by_arch = {}
    for ai, aname in enumerate(ARCHETYPES):
        mean_p_by_arch[aname] = [round(float(x), 4) for x in P_cal[opt_idx][y_opt == ai].mean(axis=0)]

    return {
        "calibrated_8way_acc_train": round(cal_acc_disc, 4),
        "calibrated_8way_acc_val": round(cal_acc_val, 4),
        "calibrated_8way_acc_optima": round(cal_acc_opt, 4),
        "rsa_optima_quotient_cosine": round(float(rsa_quot_cos.statistic), 4),
        "rsa_optima_quotient_euclid": round(float(rsa_quot_euc.statistic), 4),
        "rsa_optima_raw_cosine": round(float(rsa_raw_cos.statistic), 4),
        "rsa_optima_mantel_p": float(f"{rsa_mantel_p:.3e}"),
        "rsa_optima_gain_over_raw": round(float(rsa_quot_cos.statistic - rsa_raw_cos.statistic), 4),
        "rsa_optima_mode_centroid_quotient": round(float(rsa_mode_quot.statistic), 4),
        "rsa_optima_mode_centroid_p": float(f"{float(rsa_mode_quot.pvalue):.3e}"),
        "rsa_optima_mode_centroid_raw": round(float(rsa_mode_raw.statistic), 4),
        "rsa_val_quotient_cosine": round(rsa_val_quot, 4),
        "rsa_val_raw_cosine": round(rsa_val_raw, 4),
        "inverse_map_r2_val": round(r2_va, 4),
        "inverse_map_r2_optima": round(r2_opt, 4),
        "inverse_path_n_pairs": n_pairs,
        "midpoint_doff_inverse_geodesic": round(float(inv_arr.mean()), 4),
        "midpoint_doff_quotient_chord": round(float(qch_arr.mean()), 4),
        "midpoint_doff_raw_chord": round(float(raw_arr.mean()), 4),
        "midpoint_doff_reduction_vs_raw_pct": round(rel_reduction_pct, 2),
        "midpoint_doff_wilcoxon_p": float(f"{w_p:.3e}"),
        "path_lambdas": [round(float(x), 2) for x in lambdas],
        "path_curve_inverse_doff": [round(float(x), 4) for x in curve_inv],
        "path_curve_raw_chord_doff": [round(float(x), 4) for x in curve_raw],
        "mean_optima_belief_by_archetype": mean_p_by_arch,
        "passes_rsa_and_inverse": bool(
            float(rsa_quot_cos.statistic) >= 0.25
            and rsa_mantel_p < 1e-4
            and float(rsa_quot_cos.statistic) > float(rsa_raw_cos.statistic)
            and float(inv_arr.mean()) < float(raw_arr.mean())
        ),
        "W_inv": W_inv,
        "mu_b": mu_b,
        "mu_q": mu_q,
        "B_all": B_all,
    }


def run_belief_manifold_phase(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Run Phase 2B bidirectional Behavioral Belief Manifold analysis for both models."""
    out = Path(cfg["out"])
    summary_path = out / "belief_manifold_summary.json"
    if not force and summary_path.is_file():
        return read_json(summary_path)

    t0 = time.monotonic()
    cases, _pa, _menus = load_saved_corpus(cfg)
    domains = [c["domain"] for c in cases]
    y_arch = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)

    qa = dict(np.load(out / "quotient_atlas_arrays.npz"))
    st_q = dict(np.load(out / "activations_qwen" / "atlas_states.npz"))
    st_g = dict(np.load(out / "activations_granite" / "atlas_states.npz"))

    b_cfg = cfg.get("belief", {})
    n_steps = int(b_cfg.get("n_interp_steps", 11))
    knn_k = int(b_cfg.get("knn_k", 5))
    seed = int(cfg.get("seed", 42))

    tr_idx = qa["tr_idx"]
    va_idx = qa["va_idx"]
    opt_idx = qa["opt_idx"]

    h_raw_q = st_q["H_sents"].astype(np.float64).mean(axis=1)
    h_raw_g = st_g["H_sents"].astype(np.float64).mean(axis=1)

    res_q = evaluate_belief_manifold_for_model(
        st_q["belief_log_probs"],
        st_q["belief_probs"],
        qa["q_crisis_qwen"],
        h_raw_q,
        domains,
        tr_idx,
        va_idx,
        opt_idx,
        y_arch,
        belief_log_probs_perms=st_q.get("belief_log_probs_perms"),
        ridge=None,
        n_steps=n_steps,
        knn_k=knn_k,
        seed=seed,
    )
    res_g = evaluate_belief_manifold_for_model(
        st_g["belief_log_probs"],
        st_g["belief_probs"],
        qa["q_crisis_granite"],
        h_raw_g,
        domains,
        tr_idx,
        va_idx,
        opt_idx,
        y_arch,
        belief_log_probs_perms=st_g.get("belief_log_probs_perms"),
        ridge=None,
        n_steps=n_steps,
        knn_k=knn_k,
        seed=seed + 100,
    )

    d_bq = pdist(res_q["B_all"][opt_idx], metric="cosine")
    d_bg = pdist(res_g["B_all"][opt_idx], metric="cosine")
    cross_behav_rsa = float(spearmanr(d_bq, d_bg).statistic)

    np.savez_compressed(
        out / "belief_manifold_arrays.npz",
        B_qwen=res_q["B_all"].astype(np.float32),
        B_granite=res_g["B_all"].astype(np.float32),
        W_inv_qwen=res_q["W_inv"].astype(np.float32),
        W_inv_granite=res_g["W_inv"].astype(np.float32),
        mu_b_qwen=res_q["mu_b"].astype(np.float32),
        mu_b_granite=res_g["mu_b"].astype(np.float32),
        mu_q_qwen=res_q["mu_q"].astype(np.float32),
        mu_q_granite=res_g["mu_q"].astype(np.float32),
    )

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("W_inv", "mu_b", "mu_q", "B_all")}

    summary = {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "qwen": _strip(res_q),
        "granite": _strip(res_g),
        "cross_species_optima_belief_rsa": round(cross_behav_rsa, 4),
        "passes_belief_gate": bool(
            res_q["passes_rsa_and_inverse"] and res_g["passes_rsa_and_inverse"]
        ),
    }
    save_json(summary_path, summary)
    return summary
