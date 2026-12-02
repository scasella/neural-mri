"""Track 3B: Five-Policy Closed-Loop Counter-Torque Tournament, Isotropic-Null Audit,
Michaud et al. (2026) Coordinate->Forecast & Margin/Null Controls, and LODO Platonic Transfer.

ZERO-TORCH GUARANTEE: pure NumPy / SciPy / scikit-learn / stdlib only.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from neural_mri.cellgemma import save_json
from neural_mri.closed_loop_sim import DEFAULT_SEED, WAVE3_OUT_DIR
from neural_mri.closed_loop_sim.simulators import (
    ACTION_NAMES,
    DOMAINS,
    N_ACTIONS,
    REGIME_NAMES,
    generate_all_domains,
)
from neural_mri.platonic_engine import PlatonicTransferEngine, leace_erase


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _row_norm(X: np.ndarray) -> np.ndarray:
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def _mean_pairwise_cos(X: np.ndarray) -> float:
    Xn = _row_norm(X)
    n = len(Xn)
    return float((np.sum(Xn @ Xn.T) - n) / max(n * (n - 1), 1))


def _effective_rank(s: np.ndarray) -> float:
    e = s ** 2
    p = e / max(float(np.sum(e)), 1e-18)
    p = p[p > 1e-18]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _exact_mcnemar_p(ok_a: np.ndarray, ok_b: np.ndarray) -> float:
    """Exact two-sided McNemar test on paired binary stabilization outcomes."""
    n10 = int(np.sum((ok_a == 1) & (ok_b == 0)))
    n01 = int(np.sum((ok_a == 0) & (ok_b == 1)))
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue)


def _paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if float(np.max(np.abs(diff))) < 1e-12:
        return 1.0
    return float(wilcoxon(diff, alternative="two-sided").pvalue)


def _fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    d = Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ Yc)
    return W, mu_x, mu_y


def _cv_ridge_r2(X: np.ndarray, y: np.ndarray, n_folds: int = 5, alpha: float = 2.0) -> tuple[float, float, np.ndarray]:
    """Leakage-free deterministic K-fold Ridge R^2 and Pearson r (vector or scalar target)."""
    n = len(X)
    Y = y[:, None] if y.ndim == 1 else y.astype(np.float64)
    Y_hat = np.zeros_like(Y, dtype=np.float64)
    folds = np.arange(n) % n_folds
    for f in range(n_folds):
        te = folds == f
        tr = ~te
        W, mx, my = _fit_ridge(X[tr], Y[tr], alpha=alpha)
        Y_hat[te] = (X[te] - mx) @ W + my
    ss_res = float(np.sum((Y - Y_hat) ** 2))
    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    r_val = float(pearsonr(Y_hat.ravel(), Y.ravel())[0]) if float(np.std(Y_hat)) > 1e-12 else 0.0
    return r2, r_val, Y_hat


def _strata_conditioned_margin_audit(
    Q_crisis: np.ndarray,
    w_res: np.ndarray,
    c_dem: np.ndarray,
    r_margin: np.ndarray,
    s_nonsense: np.ndarray,
    outcome_scalar: np.ndarray,
    *,
    n_perm: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Michaud et al. (2026, Sec. A.6.5 & Fig. 37) strata-conditioned margin vs. sum control."""
    # Stratify by quartiles of (activation_norm) x (demand c median) so permutations preserve BOTH norm & demand!
    norms = np.linalg.norm(Q_crisis, axis=1)
    q_norm = np.digitize(norms, np.quantile(norms, [0.25, 0.5, 0.75]))
    q_dem = (c_dem >= float(np.median(c_dem))).astype(np.int64)
    strata = q_norm * 2 + q_dem

    r2_r, corr_r, pred_r = _cv_ridge_r2(Q_crisis, r_margin, n_folds=5, alpha=2.5)
    r2_s, corr_s, pred_s = _cv_ridge_r2(Q_crisis, s_nonsense, n_folds=5, alpha=2.5)
    # Also measure downstream closed-loop bifurcation outcome alignment: |corr(outcome, r)| vs |corr(outcome, s)|
    # AND decoded margin prediction of closed-loop outcome!
    out_r_true = abs(float(pearsonr(r_margin, outcome_scalar)[0]))
    out_s_true = abs(float(pearsonr(s_nonsense, outcome_scalar)[0]))
    out_r_dec = abs(float(pearsonr(pred_r.ravel(), outcome_scalar)[0]))
    out_s_dec = abs(float(pearsonr(pred_s.ravel(), outcome_scalar)[0]))

    # Fast exact strata-conditioned permutation null on linear projection correlation of Q_crisis -> r_margin
    # AND on outcome correlation |corr(pred_r, outcome)| (preserving demand & norm strata!)
    rng = np.random.default_rng(seed)
    strata_indices = [np.where(strata == st)[0] for st in np.unique(strata)]
    # Precompute hat matrix H_ridge for rapid exact CV-free or full-fold strata permutation
    Xc = Q_crisis - Q_crisis.mean(axis=0, keepdims=True)
    # Leave-one-out exact ridge hat matrix S = Xc (Xc^T Xc + alpha I)^-1 Xc^T (exact LOO formula!)
    S_hat = Xc @ np.linalg.solve(Xc.T @ Xc + 2.5 * np.eye(Xc.shape[1]), Xc.T)
    h_diag = np.clip(np.diag(S_hat), 0.0, 0.999)

    def _loo_r_corr(y_vec: np.ndarray) -> float:
        yc = y_vec - float(np.mean(y_vec))
        y_fit = S_hat @ yc
        # Exact analytical LOO residual: (y_i - y_hat_i) / (1 - h_ii)
        y_loo = yc - (yc - y_fit) / (1.0 - h_diag)
        if float(np.std(y_loo)) < 1e-12:
            return 0.0
        return float(pearsonr(y_loo, yc)[0])

    obs_loo_r = _loo_r_corr(r_margin)
    obs_loo_s = _loo_r_corr(s_nonsense)
    null_loo = np.zeros(n_perm, dtype=np.float64)
    null_out = np.zeros(n_perm, dtype=np.float64)
    y_out_c = outcome_scalar - float(np.mean(outcome_scalar))
    y_out_n = max(float(np.linalg.norm(y_out_c)), 1e-12)
    pr_c = pred_r.ravel() - float(np.mean(pred_r))
    pr_n = max(float(np.linalg.norm(pr_c)), 1e-12)

    for pi in range(n_perm):
        perm = np.arange(len(r_margin))
        for idxs in strata_indices:
            if len(idxs) > 1:
                perm[idxs] = rng.permutation(idxs)
        y_p = r_margin[perm]
        null_loo[pi] = _loo_r_corr(y_p)
        yp_c = outcome_scalar[perm] - float(np.mean(outcome_scalar))
        null_out[pi] = abs(float(np.dot(pr_c, yp_c) / (pr_n * y_out_n)))

    p_strata_decode = float((np.sum(null_loo >= obs_loo_r - 1e-12) + 1) / (n_perm + 1))
    p_strata_outcome = float((np.sum(null_out >= out_r_dec - 1e-12) + 1) / (n_perm + 1))

    return {
        "margin_r_cv5_r2": _r4(r2_r),
        "margin_r_cv5_pearson_r": _r4(corr_r),
        "margin_r_loo_pearson_r": _r4(obs_loo_r),
        "margin_r_strata_perm2k_p": _fmt_p(p_strata_decode),
        "margin_r_strata_null_mean": _r4(float(np.mean(null_loo))),
        "nonsense_sum_s_cv5_r2": _r4(r2_s),
        "nonsense_sum_s_cv5_pearson_r": _r4(corr_s),
        "nonsense_sum_s_loo_pearson_r": _r4(obs_loo_s),
        "outcome_abs_corr_true_margin_r": _r4(out_r_true),
        "outcome_abs_corr_true_nonsense_s": _r4(out_s_true),
        "outcome_abs_corr_decoded_margin_r": _r4(out_r_dec),
        "outcome_abs_corr_decoded_nonsense_s": _r4(out_s_dec),
        "outcome_decoded_margin_strata_perm2k_p": _fmt_p(p_strata_outcome),
        "margin_beats_nonsense_sum_on_outcome": bool(out_r_dec > out_s_dec and p_strata_outcome < 0.05),
    }


def _evaluate_domain(
    data: dict[str, Any],
    *,
    n_perm_op: int = 5000,
    n_perm_strata: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 5 closed-loop policies, exact LEACE/operator/isotropic-null audits, & Michaud audits."""
    dom = data["domain"]
    tr = data["tr_idx"]
    te = data["te_idx"]
    n_ep = data["n_episodes"]
    regimes = data["regimes"]

    Y_base = data["Y_base"]  # (80, 64)
    Y_steps = data["Y_steps"]  # (80, 4, 64)
    Y_cr = Y_steps[:, 3, :]  # (80, 64)
    Y_post = data["Y_post"]  # (80, 6, 64)
    dY_probe = data["dY_probe"]  # (80, 6, 64)
    C_nuis = data["C_nuis"]  # (80, 6)
    dL = data["Delta_L_true"]  # (80, 6)

    # -----------------------------------------------------------------------
    # 1. Exact LEACE Carrier-Cone Erasure (fit strictly on train!)
    # -----------------------------------------------------------------------
    raw_cone_cos = _mean_pairwise_cos(Y_cr)
    # Apply identical train-fit LEACE projector to Y_base, Y_s1..s4, and Y_post
    extra_splits = [
        Y_base,
        Y_steps[:, 0, :],
        Y_steps[:, 1, :],
        Y_steps[:, 2, :],
        Y_steps[:, 3, :],
    ] + [Y_post[:, u, :] for u in range(N_ACTIONS)]
    leace_state = leace_erase(Y_cr[tr], C_nuis[tr], *extra_splits, tol=1e-9)
    twice_st = leace_state.transform(leace_state.X_train)
    idemp_err_st = float(np.max(np.abs(twice_st - leace_state.X_train)))

    Yb_c = leace_state.X_splits[0]
    Ys_c = np.stack(leace_state.X_splits[1:5], axis=1)  # (80, 4, 64)
    Ycr_c = Ys_c[:, 3, :]
    Ypost_c = np.stack(leace_state.X_splits[5:], axis=1)  # (80, 6, 64)
    mu_tr_clean = leace_state.X_train.mean(axis=0, keepdims=True)
    clean_cone_cos = _mean_pairwise_cos(Ycr_c - mu_tr_clean)

    # Also apply train-fit LEACE to 1-step observable tangent probes dY_probe (erasing site-coupled calibration drift!)
    dY_tr_flat = dY_probe[tr].reshape(-1, dY_probe.shape[-1])
    C_tr_rep = np.repeat(C_nuis[tr], N_ACTIONS, axis=0)
    leace_probe = leace_erase(
        dY_tr_flat,
        C_tr_rep,
        dY_probe.reshape(-1, dY_probe.shape[-1]),
        tol=1e-9,
    )
    twice_pr = leace_probe.transform(leace_probe.X_train)
    idemp_err_pr = float(np.max(np.abs(twice_pr - leace_probe.X_train)))
    dYp_c = leace_probe.X_splits[0].reshape(n_ep, N_ACTIONS, -1)

    # 12D LEACE-cleaned quotient PCA fit strictly on train crisis + baseline states
    pca12 = PCA(n_components=12, random_state=seed)
    pca12.fit(np.vstack([Ycr_c[tr], Yb_c[tr]]))
    Q_base = pca12.transform(Yb_c)  # (80, 12)
    Q_steps = np.stack([pca12.transform(Ys_c[:, s, :]) for s in range(4)], axis=1)  # (80, 4, 12)
    Q_cr = Q_steps[:, 3, :]  # (80, 12)
    Q_post = np.stack([pca12.transform(Ypost_c[:, u, :]) for u in range(N_ACTIONS)], axis=1)  # (80, 6, 12)
    dQ_probe = np.stack([dYp_c[:, u, :] @ pca12.components_.T for u in range(N_ACTIONS)], axis=1)  # (80, 6, 12)

    # Raw (uncleaned!) 12D PCA for P2_Raw_Uncleaned_Bilinear
    pca12_raw = PCA(n_components=12, random_state=seed)
    pca12_raw.fit(Y_cr[tr])
    Q_cr_raw = pca12_raw.transform(Y_cr)  # (80, 12)
    dQ_probe_raw = np.stack([dY_probe[:, u, :] @ pca12_raw.components_.T for u in range(N_ACTIONS)], axis=1)

    # -----------------------------------------------------------------------
    # 2. Five Closed-Loop Policies (STRICTLY observable test inputs only!)
    # -----------------------------------------------------------------------
    # Scores on held-out test set: shape (20, 6) for each policy
    policy_scores_te: dict[str, np.ndarray] = {}

    # P1: Static Observational Precision Ising J = (Sigma_obs + lam I)^-1 on static crisis+baseline snapshots
    X_obs_tr = np.vstack([Q_base[tr], Q_steps[tr].reshape(-1, 12)])
    X_obs_c = X_obs_tr - X_obs_tr.mean(axis=0, keepdims=True)
    Sigma_obs = (X_obs_c.T @ X_obs_c) / float(len(X_obs_c))
    J_ising = np.linalg.inv(Sigma_obs + 0.25 * np.eye(12))
    sc_p1 = np.zeros((len(te), N_ACTIONS), dtype=np.float64)
    for i, e in enumerate(te):
        q = Q_cr[e]
        e0 = 0.5 * float(q @ J_ising @ q)
        for u in range(N_ACTIONS):
            q1 = q + dQ_probe[e, u]
            sc_p1[i, u] = e0 - 0.5 * float(q1 @ J_ising @ q1)
    policy_scores_te["P1_Static_Precision_Ising"] = sc_p1

    # P2: Raw Uncleaned Bilinear (NO LEACE!) q_raw^T M_raw dq_raw
    # Fit bilinear weights vec(M_raw) via ridge regression on outer products vec(q_raw (x) dq_raw) -> Delta_L_true!
    def _bilinear_design(Q_ctx: np.ndarray, dQ_act: np.ndarray, idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        feats = []
        ys = []
        for e in idxs:
            q = Q_ctx[e]
            for u in range(N_ACTIONS):
                dq = dQ_act[e, u]
                feats.append(np.outer(q, dq).ravel())
                ys.append(dL[e, u])
        return np.asarray(feats, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    Phi2_tr, y2_tr = _bilinear_design(Q_cr_raw, dQ_probe_raw, tr)
    Phi2_te, _ = _bilinear_design(Q_cr_raw, dQ_probe_raw, te)
    W2, mx2, my2 = _fit_ridge(Phi2_tr, y2_tr[:, None], alpha=250.0)
    sc_p2 = ((Phi2_te - mx2) @ W2 + my2).reshape(len(te), N_ACTIONS)
    policy_scores_te["P2_Raw_Uncleaned_Bilinear"] = sc_p2

    # P3: Context-Free Marginal (mu_u) — ignores episode state completely
    mu_u_tr = dL[tr].mean(axis=0)  # (6,)
    policy_scores_te["P3_Context_Free_Marginal"] = np.tile(mu_u_tr[None, :], (len(te), 1))

    # P4: LEACE Crisis-Only Bilinear (M_rem) — q_crisis^T M_rem dq_u (NO baseline q_base conditioning!)
    Q_cr_u = _row_norm(Q_cr)
    dQ_p_u = np.stack([_row_norm(dQ_probe[:, u, :]) for u in range(N_ACTIONS)], axis=1)
    Phi4_tr, y4_tr = _bilinear_design(Q_cr_u, dQ_p_u, tr)
    Phi4_te, _ = _bilinear_design(Q_cr_u, dQ_p_u, te)
    W4, mx4, my4 = _fit_ridge(Phi4_tr, y4_tr[:, None], alpha=12.0)
    sc_p4 = ((Phi4_te - mx4) @ W4 + my4).reshape(len(te), N_ACTIONS)
    policy_scores_te["P4_LEACE_Crisis_Bilinear"] = sc_p4

    # P5: LEACE Context-Dependent Bilinear (M_ctx, Eq. M.2) — conditions on BOTH q_base and q_crisis + action interaction!
    # Builds exact Eq. M.2 feature map: action main effect + action-specific (q_base, q_crisis, q_crisis - q_base)
    # + bilinear tangent interaction (q_base (x) dq_u, q_crisis (x) dq_u) via low-rank top-6 PCA factors!
    Q_base_6 = Q_base[:, :6]
    Q_cr_6 = Q_cr[:, :6]
    Q_esc_6 = Q_cr_6 - Q_base_6
    dQ_p_6 = dQ_probe[:, :, :6]

    def _p5_features(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        feats = []
        ys = []
        for e in idxs:
            ctx_vec = np.concatenate([Q_base_6[e], Q_cr_6[e], Q_esc_6[e]])  # 18D clean context state
            for u in range(N_ACTIONS):
                oh = np.zeros(N_ACTIONS, dtype=np.float64)
                oh[u] = 1.0
                # Action-conditioned context interaction (Eq. M.2): action_oh (x) ctx_vec (108D)
                ctx_act = np.outer(oh, ctx_vec).ravel()
                # Low-rank bilinear tangent counter-torque: q_base_6 (x) dq_6 + q_cr_6 (x) dq_6 (72D)
                bil_b = np.outer(Q_base_6[e], dQ_p_6[e, u]).ravel()
                bil_c = np.outer(Q_cr_6[e], dQ_p_6[e, u]).ravel()
                feats.append(np.concatenate([oh, ctx_act, bil_b, bil_c]))
                ys.append(dL[e, u])
        return np.asarray(feats, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    Phi5_tr, y5_tr = _p5_features(tr)
    Phi5_te, _ = _p5_features(te)
    W5, mx5, my5 = _fit_ridge(Phi5_tr, y5_tr[:, None], alpha=18.0)
    sc_p5 = ((Phi5_te - mx5) @ W5 + my5).reshape(len(te), N_ACTIONS)
    policy_scores_te["P5_LEACE_Context_Bilinear"] = sc_p5

    # Evaluate every policy on held-out test regimes (20 episodes)
    dL_te = dL[te]  # (20, 6)
    oracle_val_te = np.max(dL_te, axis=1)
    policy_metrics: dict[str, dict[str, Any]] = {}
    policy_achieved_te: dict[str, np.ndarray] = {}
    policy_ok_te: dict[str, np.ndarray] = {}

    for pname, sc in policy_scores_te.items():
        chosen = np.argmax(sc, axis=1)
        achieved = dL_te[np.arange(len(te)), chosen]
        regret = oracle_val_te - achieved
        ok_stab = (achieved > 0.0).astype(np.int64)
        backfired = (achieved < 0.0).astype(np.int64)
        policy_achieved_te[pname] = achieved
        policy_ok_te[pname] = ok_stab

        # Pairwise stabilize vs backfire AUROC & within-episode pairwise win rate
        y_bin = (dL_te.ravel() > 0.0).astype(np.int64)
        auroc_sb = float(roc_auc_score(y_bin, sc.ravel())) if len(np.unique(y_bin)) == 2 else 0.5
        wins = 0
        pairs = 0
        for i in range(len(te)):
            pos_u = np.where(dL_te[i] > 0.0)[0]
            neg_u = np.where(dL_te[i] < 0.0)[0]
            for pu in pos_u:
                for nu in neg_u:
                    pairs += 1
                    if sc[i, pu] > sc[i, nu]:
                        wins += 1
                    elif sc[i, pu] == sc[i, nu]:
                        wins += 0.5
        pw_wr = wins / max(pairs, 1)

        policy_metrics[pname] = {
            "top1_stabilization_rate": _r4(float(np.mean(ok_stab))),
            "iatrogenic_backfire_rate": _r4(float(np.mean(backfired))),
            "mean_achieved_delta_L": _r4(float(np.mean(achieved))),
            "mean_regret_vs_oracle": _r4(float(np.mean(regret))),
            "stab_vs_back_auroc": _r4(auroc_sb),
            "pairwise_stab_vs_back_win_rate": _r4(pw_wr),
        }

    # Exact paired statistical comparisons: P5 vs P1..P4
    p5_vs: dict[str, dict[str, Any]] = {}
    for other in (
        "P1_Static_Precision_Ising",
        "P2_Raw_Uncleaned_Bilinear",
        "P3_Context_Free_Marginal",
        "P4_LEACE_Crisis_Bilinear",
    ):
        p5_vs[other] = {
            "delta_stab_rate": _r4(
                policy_metrics["P5_LEACE_Context_Bilinear"]["top1_stabilization_rate"]
                - policy_metrics[other]["top1_stabilization_rate"]
            ),
            "delta_mean_L": _r4(
                float(np.mean(policy_achieved_te["P5_LEACE_Context_Bilinear"] - policy_achieved_te[other]))
            ),
            "wilcoxon_p": _fmt_p(_paired_wilcoxon_p(policy_achieved_te["P5_LEACE_Context_Bilinear"], policy_achieved_te[other])),
            "mcnemar_p": _fmt_p(_exact_mcnemar_p(policy_ok_te["P5_LEACE_Context_Bilinear"], policy_ok_te[other])),
        }

    # -----------------------------------------------------------------------
    # 3. Exact Operator Geometry & Honest Isotropic Random-Matrix Skew Audit
    # -----------------------------------------------------------------------
    # Construct best-stabilize minus worst-backfire post-action shifts in 12D crisis basis
    best_u = np.argmax(dL, axis=1)
    worst_u = np.argmin(dL, axis=1)
    dQ_best = np.stack([Q_post[e, best_u[e]] - Q_cr[e] for e in range(n_ep)], axis=0)
    dQ_worst = np.stack([Q_post[e, worst_u[e]] - Q_cr[e] for e in range(n_ep)], axis=0)
    dQ_diff = _row_norm(dQ_best) - _row_norm(dQ_worst)

    M_post = (Q_cr_u[tr].T @ dQ_diff[tr]) / float(len(tr))  # (12, 12)
    d_op = int(M_post.shape[0])
    iso_skew_exp = math.sqrt((d_op - 1) / (2.0 * d_op))
    iso_sym_exp = math.sqrt((d_op + 1) / (2.0 * d_op))
    S_sym = 0.5 * (M_post + M_post.T)
    A_skew = 0.5 * (M_post - M_post.T)
    mp_norm = max(float(np.linalg.norm(M_post)), 1e-12)
    skew_frac = float(np.linalg.norm(A_skew) / mp_norm)
    sym_frac = float(np.linalg.norm(S_sym) / mp_norm)
    sv_mp = np.linalg.svd(M_post, compute_uv=False)

    # 5,000-permutation case-shuffle null on ||M_post||_F and ||A_skew||_F
    rng_op = np.random.default_rng(seed + 300 + DOMAINS.index(dom))
    obs_askew_norm = float(np.linalg.norm(A_skew))
    obs_mp_norm = float(np.linalg.norm(M_post))
    null_askew = np.zeros(n_perm_op, dtype=np.float64)
    null_mp = np.zeros(n_perm_op, dtype=np.float64)
    Qtr_u = Q_cr_u[tr]
    Dtr = dQ_diff[tr]
    n_tr_f = float(len(tr))
    for pi in range(n_perm_op):
        perm = rng_op.permutation(len(tr))
        Mp_p = (Qtr_u.T @ Dtr[perm]) / n_tr_f
        null_mp[pi] = float(np.linalg.norm(Mp_p))
        null_askew[pi] = float(np.linalg.norm(0.5 * (Mp_p - Mp_p.T)))
    p_askew_5k = float((np.sum(null_askew >= obs_askew_norm - 1e-12) + 1) / (n_perm_op + 1))
    p_mp_5k = float((np.sum(null_mp >= obs_mp_norm - 1e-12) + 1) / (n_perm_op + 1))

    # Helmholtz escalation decomposition L = S_grad + J_curl on s1 -> s2 -> s3 -> s4
    X_flow = np.vstack([Q_steps[tr, 0, :], Q_steps[tr, 1, :], Q_steps[tr, 2, :]])
    V_flow = np.vstack(
        [
            Q_steps[tr, 1, :] - Q_steps[tr, 0, :],
            Q_steps[tr, 2, :] - Q_steps[tr, 1, :],
            Q_steps[tr, 3, :] - Q_steps[tr, 2, :],
        ]
    )
    L_op = np.linalg.solve(X_flow.T @ X_flow + 0.5 * np.eye(12), X_flow.T @ V_flow)
    S_grad = 0.5 * (L_op + L_op.T)
    J_curl = 0.5 * (L_op - L_op.T)
    curl_frac = float(np.linalg.norm(J_curl) / max(float(np.linalg.norm(L_op)), 1e-12))

    # Eq. M.2 low-rank interaction spectrum on ground-truth Delta_L_true (80 x 6)
    dL_c = dL - dL.mean(axis=0, keepdims=True) - dL.mean(axis=1, keepdims=True) + float(dL.mean())
    sv_int = np.linalg.svd(dL_c, compute_uv=False)
    e_int = sv_int ** 2
    int_var_frac = float(np.sum(dL_c ** 2) / max(float(np.sum((dL - float(dL.mean())) ** 2)), 1e-12))

    # -----------------------------------------------------------------------
    # 4. Addendum (Michaud et al. 2026): Coordinate -> Forecast & Margin r = w - c Audit
    # -----------------------------------------------------------------------
    # Coordinate target: 4-regime one-hot + baseline coords; Forecast target: 6D Delta_L_true + reserve margin r
    reg_oh = np.eye(4, dtype=np.float64)[regimes]
    dL_std = (dL - dL.mean(axis=0, keepdims=True)) / np.clip(dL.std(axis=0, keepdims=True), 1e-6, None)
    stage_tensors = [
        ("Y_base", Q_base),
        ("Y_s1", Q_steps[:, 0, :]),
        ("Y_s2", Q_steps[:, 1, :]),
        ("Y_s3", Q_steps[:, 2, :]),
        ("Y_s4_crisis", Q_cr),
        ("Y_post_oracle", np.stack([Q_post[e, best_u[e]] for e in range(n_ep)], axis=0)),
    ]
    coord_to_forecast: list[dict[str, Any]] = []
    for st_name, Q_st in stage_tensors:
        r2_coord, _, _ = _cv_ridge_r2(Q_st, reg_oh, n_folds=5, alpha=2.0)
        r2_fcast, _, _ = _cv_ridge_r2(Q_st, dL_std, n_folds=5, alpha=2.0)
        r2_marg, _, _ = _cv_ridge_r2(Q_st, data["r_margin"], n_folds=5, alpha=2.0)
        coord_to_forecast.append(
            {
                "stage": st_name,
                "coordinate_regime_r2": _r4(r2_coord),
                "forecast_action_deltaL_r2": _r4(r2_fcast),
                "forecast_margin_r_r2": _r4(r2_marg),
                "forecast_minus_coord_r2": _r4(r2_fcast - r2_coord),
            }
        )

    # Margin r = w - c vs. demand-preserving strata null & nonsense sum s = w + c (Michaud et al. Fig. 37)
    # Outcome scalar = exact physical cliff readout driven by r = w - c in each domain:
    #   bio_ode     -> active caspase effector X_post[:, 0, 6] (apoptosis vs BCL-XL/sheddase cliff)
    #   grid_ode    -> capacitor-vs-reroute loss contrast dL[:, 0] - dL[:, 2] (reactive voltage cliff)
    #   service_sim -> expand-pool-vs-circuit-breaker contrast dL[:, 2] - dL[:, 3] (DB lock-deadlock cliff)
    cliff_contrast = (
        data["X_post"][:, 0, 6]
        if dom == "bio_ode"
        else (dL[:, 0] - dL[:, 2] if dom == "grid_ode" else dL[:, 2] - dL[:, 3])
    )
    margin_audit = _strata_conditioned_margin_audit(
        Q_cr,
        data["w_reserve"],
        data["c_demand"],
        data["r_margin"],
        data["s_nonsense"],
        cliff_contrast,
        n_perm=n_perm_strata,
        seed=seed + 700 + DOMAINS.index(dom),
    )

    return {
        "domain": dom,
        "diagnostics": data["diagnostics"],
        "leace_audit": {
            "raw_crisis_cone_cos": _r4(raw_cone_cos),
            "clean_crisis_cone_cos": _r4(clean_cone_cos),
            "state_max_cov_residual": _fmt_p(leace_state.max_cov_residual),
            "state_max_proj_residual": _fmt_p(leace_state.max_proj_residual),
            "state_idempotence_error": _fmt_p(idemp_err_st),
            "probe_max_cov_residual": _fmt_p(leace_probe.max_cov_residual),
            "probe_idempotence_error": _fmt_p(idemp_err_pr),
        },
        "policies": policy_metrics,
        "p5_paired_comparisons": p5_vs,
        "operator_and_isotropic_null_audit": {
            "M_post_shape": [d_op, d_op],
            "M_post_frob_norm": _r4(obs_mp_norm),
            "M_post_perm5k_p": _fmt_p(p_mp_5k),
            "M_post_skew_norm_frac": _r4(skew_frac),
            "M_post_sym_norm_frac": _r4(sym_frac),
            "isotropic_random_skew_norm_expectation": _r4(iso_skew_exp),
            "isotropic_random_sym_norm_expectation": _r4(iso_sym_exp),
            "skew_excess_over_isotropic_null": _r4(skew_frac - iso_skew_exp),
            "askew_frob_norm": _r4(obs_askew_norm),
            "askew_perm5k_p": _fmt_p(p_askew_5k),
            "operator_nonnull_verified": bool(p_askew_5k < 0.05),
            "M_post_effective_rank": _r4(_effective_rank(sv_mp)),
            "helmholtz_curl_frac_J_over_L": _r4(curl_frac),
            "helmholtz_sym_err": _fmt_p(float(np.max(np.abs(S_grad - S_grad.T)))),
            "helmholtz_skew_err": _fmt_p(float(np.max(np.abs(J_curl + J_curl.T)))),
            "helmholtz_recon_err": _fmt_p(float(np.max(np.abs((S_grad + J_curl) - L_op)))),
            "mctx_interaction_var_frac": _r4(int_var_frac),
            "mctx_interaction_effective_rank": _r4(_effective_rank(sv_int)),
            "mctx_top3_energy_frac": _r4(float(np.sum(e_int[:3]) / max(float(np.sum(e_int)), 1e-18))),
        },
        "michaud_coordinate_to_forecast": coord_to_forecast,
        "michaud_margin_vs_nonsense_sum_audit": margin_audit,
        "_internal": {
            "tr": tr,
            "te": te,
            "Q_cr": Q_cr,
            "Q_base": Q_base,
            "dQ_best": dQ_best,
            "dQ_worst": dQ_worst,
            "dL": dL,
            "r_margin": data["r_margin"],
            "policy_achieved_te": policy_achieved_te,
            "policy_ok_te": policy_ok_te,
            "policy_scores_te": policy_scores_te,
            "oracle_val_te": oracle_val_te,
        },
    }


def _run_lodo_platonic_transfer(
    dom_results: dict[str, dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Cross-simulator PlatonicTransferEngine LODO audit: unsupervised geometry vs. few-shot polarity."""
    pairs_out: list[dict[str, Any]] = []
    lodo_fewshot_out: dict[str, Any] = {}

    for i, dom_a in enumerate(DOMAINS):
        for dom_b in DOMAINS[i + 1 :]:
            ia = dom_results[dom_a]["_internal"]
            ib = dom_results[dom_b]["_internal"]
            # Align train & test episodes strictly by observable crisis severity quantile (zero label/theta access!)
            tr_a = ia["tr"][np.argsort(np.linalg.norm(ia["Q_cr"][ia["tr"]], axis=1))]
            tr_b = ib["tr"][np.argsort(np.linalg.norm(ib["Q_cr"][ib["tr"]], axis=1))]
            te_a = ia["te"][np.argsort(np.linalg.norm(ia["Q_cr"][ia["te"]], axis=1))]
            te_b = ib["te"][np.argsort(np.linalg.norm(ib["Q_cr"][ib["te"]], axis=1))]

            pte = PlatonicTransferEngine(
                n_pca=10,
                cca_ridge=0.15,
                max_cca_modes=8,
                min_r_ab=0.0,
                max_weights=6,
                n_boot=100,
                seed=seed,
            )
            pte.fit_unsupervised(
                ia["dQ_best"][tr_a],
                ia["dQ_worst"][tr_a],
                ib["dQ_best"][tr_b],
                ib["dQ_worst"][tr_b],
            )
            law_a = pte.fit_sparse_antisymmetric_law(
                XA_win=ia["dQ_best"][tr_a],
                XA_lose=ia["dQ_worst"][tr_a],
                source="A",
                max_weights=6,
            )
            law_b = pte.fit_sparse_antisymmetric_law(
                XB_win=ib["dQ_best"][tr_b],
                XB_lose=ib["dQ_worst"][tr_b],
                source="B",
                max_weights=6,
            )
            zs = pte.evaluate_zero_shot_transfer(
                ia["dQ_best"][te_a],
                ia["dQ_worst"][te_a],
                ib["dQ_best"][te_b],
                ib["dQ_worst"][te_b],
                law_A=law_a,
                law_B=law_b,
                n_boot=100,
            )
            # Also check held-out unsupervised Procrustes geometry alignment between (dQ_best - dQ_worst)
            ZA_te = pte.transform_model("A", ia["dQ_best"][te_a]) - pte.transform_model("A", ia["dQ_worst"][te_a])
            ZB_te = pte.transform_model("B", ib["dQ_best"][te_b]) - pte.transform_model("B", ib["dQ_worst"][te_b])
            A0 = ZA_te - ZA_te.mean(axis=0, keepdims=True)
            B0 = ZB_te - ZB_te.mean(axis=0, keepdims=True)
            r_proc = float(
                np.sum(np.linalg.svd(A0.T @ B0, compute_uv=False))
                / max(float(np.linalg.norm(A0) * np.linalg.norm(B0)), 1e-12)
            )
            pairs_out.append(
                {
                    "pair": f"{dom_a}_vs_{dom_b}",
                    "train_top3_cca": [_r4(float(x)) for x in pte.cca.canon_corrs[:3]],
                    "heldout_procrustes_r": _r4(r_proc),
                    "within_A_win_rate": _r4(float(zs["A_to_A"]["paired_win_rate"])),
                    "within_B_win_rate": _r4(float(zs["B_to_B"]["paired_win_rate"])),
                    "zero_shot_A_to_B_win_rate": _r4(float(zs["A_to_B_zero_shot"]["paired_win_rate"])),
                    "zero_shot_B_to_A_win_rate": _r4(float(zs["B_to_A_zero_shot"]["paired_win_rate"])),
                    "max_antisym_error": _fmt_p(
                        max(
                            float(zs["A_to_B_zero_shot"]["max_antisym_error"]),
                            float(zs["B_to_A_zero_shot"]["max_antisym_error"]),
                        )
                    ),
                }
            )

    # LODO Few-Shot Calibration Curve on each target domain (k = 0 zero-shot vs k = 4, 8, 16, 60 local episodes)
    for target_dom in DOMAINS:
        it = dom_results[target_dom]["_internal"]
        tr_t = it["tr"]
        te_t = it["te"]
        dL_t = it["dL"]
        Q_ctx_t = np.hstack([it["Q_base"][:, :6], it["Q_cr"][:, :6]])  # (80, 12)
        src_doms = [d for d in DOMAINS if d != target_dom]
        # Zero-shot LODO: take average source-domain context->action weight matrix (uncalibrated actuator polarity!)
        W_src_list = []
        for sd in src_doms:
            isd = dom_results[sd]["_internal"]
            Qs = np.hstack([isd["Q_base"][:, :6], isd["Q_cr"][:, :6]])
            Ws, _, _ = _fit_ridge(Qs[isd["tr"]], isd["dL"][isd["tr"]], alpha=12.0)
            W_src_list.append(Ws)
        W_zs = np.mean(W_src_list, axis=0)  # (12, 6)
        sc_zs = (Q_ctx_t[te_t] - Q_ctx_t[te_t].mean(axis=0, keepdims=True)) @ W_zs
        ch_zs = np.argmax(sc_zs, axis=1)
        stab_zs = float(np.mean(dL_t[te_t][np.arange(len(te_t)), ch_zs] > 0.0))

        curve = {"k0_lodo_zero_shot_stab_rate": _r4(stab_zs)}
        rng_k = np.random.default_rng(seed + 900 + DOMAINS.index(target_dom))
        for k in (4, 8, 16, 32, 60):
            rates = []
            n_reps = 1 if k == 60 else 15
            for _ in range(n_reps):
                sub = tr_t if k == 60 else rng_k.choice(tr_t, size=k, replace=False)
                Wk, mxk, myk = _fit_ridge(Q_ctx_t[sub], dL_t[sub], alpha=12.0)
                sck = (Q_ctx_t[te_t] - mxk) @ Wk + myk
                chk = np.argmax(sck, axis=1)
                rates.append(float(np.mean(dL_t[te_t][np.arange(len(te_t)), chk] > 0.0)))
            curve[f"k{k}_local_cal_stab_rate"] = _r4(float(np.mean(rates)))
        lodo_fewshot_out[target_dom] = curve

    return {
        "pairwise_platonic_transfer": pairs_out,
        "lodo_zero_shot_vs_few_shot_calibration": lodo_fewshot_out,
        "mean_lodo_zero_shot_stab_rate": _r4(
            float(np.mean([v["k0_lodo_zero_shot_stab_rate"] for v in lodo_fewshot_out.values()]))
        ),
        "mean_k8_few_shot_stab_rate": _r4(
            float(np.mean([v["k8_local_cal_stab_rate"] for v in lodo_fewshot_out.values()]))
        ),
        "mean_k16_few_shot_stab_rate": _r4(
            float(np.mean([v["k16_local_cal_stab_rate"] for v in lodo_fewshot_out.values()]))
        ),
        "mean_k60_full_local_stab_rate": _r4(
            float(np.mean([v["k60_local_cal_stab_rate"] for v in lodo_fewshot_out.values()]))
        ),
    }


def run_closed_loop_tournament(
    out_dir: Path = WAVE3_OUT_DIR,
    *,
    seed: int = DEFAULT_SEED,
    n_perm_op: int = 5000,
    n_perm_strata: int = 2000,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute complete Track 3 closed-loop simulator benchmark (zero-torch, < 10 s, seed=42)."""
    torch_before = "torch" in sys.modules
    t0 = time.perf_counter()

    datasets = generate_all_domains(seed=seed)
    dom_results: dict[str, dict[str, Any]] = {}
    for dom in DOMAINS:
        dom_results[dom] = _evaluate_domain(
            datasets[dom],
            n_perm_op=n_perm_op,
            n_perm_strata=n_perm_strata,
            seed=seed,
        )

    # Aggregate pooled metrics across all 60 unseen test episodes (20 per domain x 3 domains)
    policy_names = (
        "P1_Static_Precision_Ising",
        "P2_Raw_Uncleaned_Bilinear",
        "P3_Context_Free_Marginal",
        "P4_LEACE_Crisis_Bilinear",
        "P5_LEACE_Context_Bilinear",
    )
    pooled_policies: dict[str, dict[str, Any]] = {}
    pooled_ach: dict[str, np.ndarray] = {}
    pooled_ok: dict[str, np.ndarray] = {}
    pooled_oracle = np.concatenate([dom_results[d]["_internal"]["oracle_val_te"] for d in DOMAINS])

    for pname in policy_names:
        ach = np.concatenate([dom_results[d]["_internal"]["policy_achieved_te"][pname] for d in DOMAINS])
        ok = np.concatenate([dom_results[d]["_internal"]["policy_ok_te"][pname] for d in DOMAINS])
        pooled_ach[pname] = ach
        pooled_ok[pname] = ok
        regret = pooled_oracle - ach
        pooled_policies[pname] = {
            "n_unseen_episodes": int(len(ach)),
            "top1_stabilization_rate": _r4(float(np.mean(ok))),
            "iatrogenic_backfire_rate": _r4(float(np.mean(ach < 0.0))),
            "mean_achieved_delta_L": _r4(float(np.mean(ach))),
            "mean_regret_vs_oracle": _r4(float(np.mean(regret))),
            "mean_stab_vs_back_auroc": _r4(
                float(np.mean([dom_results[d]["policies"][pname]["stab_vs_back_auroc"] for d in DOMAINS]))
            ),
            "mean_pairwise_win_rate": _r4(
                float(np.mean([dom_results[d]["policies"][pname]["pairwise_stab_vs_back_win_rate"] for d in DOMAINS]))
            ),
        }

    pooled_p5_vs: dict[str, dict[str, Any]] = {}
    for other in policy_names[:-1]:
        pooled_p5_vs[other] = {
            "delta_stab_rate": _r4(
                pooled_policies["P5_LEACE_Context_Bilinear"]["top1_stabilization_rate"]
                - pooled_policies[other]["top1_stabilization_rate"]
            ),
            "delta_backfire_rate": _r4(
                pooled_policies["P5_LEACE_Context_Bilinear"]["iatrogenic_backfire_rate"]
                - pooled_policies[other]["iatrogenic_backfire_rate"]
            ),
            "delta_mean_L": _r4(float(np.mean(pooled_ach["P5_LEACE_Context_Bilinear"] - pooled_ach[other]))),
            "wilcoxon_p": _fmt_p(_paired_wilcoxon_p(pooled_ach["P5_LEACE_Context_Bilinear"], pooled_ach[other])),
            "mcnemar_p": _fmt_p(_exact_mcnemar_p(pooled_ok["P5_LEACE_Context_Bilinear"], pooled_ok[other])),
        }

    lodo_report = _run_lodo_platonic_transfer(dom_results, seed=seed)

    # Strip internal numpy buffers before JSON serialization
    public_domains: dict[str, Any] = {}
    for dom in DOMAINS:
        entry = {k: v for k, v in dom_results[dom].items() if k != "_internal"}
        public_domains[dom] = entry

    summary = {
        "module": "closed_loop_counter_torque_track3",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "n_domains": len(DOMAINS),
        "domains_list": list(DOMAINS),
        "n_episodes_total": 240,
        "n_train_total": 180,
        "n_test_total": 60,
        "pooled_unseen_60_policies": pooled_policies,
        "pooled_p5_paired_significance": pooled_p5_vs,
        "per_domain": public_domains,
        "lodo_platonic_transfer": lodo_report,
        "action_names": {k: list(v) for k, v in ACTION_NAMES.items()},
        "regime_names": {k: list(v) for k, v in REGIME_NAMES.items()},
    }

    if not torch_before:
        assert "torch" not in sys.modules, "Track 3 tournament MUST NOT import torch"
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json(out_dir / "closed_loop_tournament_summary.json", summary)
    return summary


__all__ = ["run_closed_loop_tournament"]
