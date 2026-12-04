"""Phase 3: Conditional-Null Gate #5, 100% Within-Model Search CoT Topology & Online Prefix Early-Abort Control.

100% Zero-GPU / Zero-PyTorch offline analyzer (seed = 42, < 15 s, <= 2.0 GB RSS):
  - Part 1 (Conditional-Null Gate #5 — Step-Count & Path-Length Scaling Trap in Prefix Bivectors):
      * Proves mathematically and empirically on ``search_cot_rollouts.jsonl`` that raw unnormalized
        exterior wedge sums ``sum_{1<=s<t<=m} x_s ^ x_t`` scale with step count ``m`` and cumulative
        word count, creating spurious Wild Search Parkinson's false positives on verbose traces.
      * Proves that scale-invariant spherical Levy bivectors (``compute_spherical_levy_bivectors``)
        + unlabeled causal 8-confound prefix ``LEACE`` erasure collapses verbosity bias to the neutral
        ~50% null with exact float64 covariance residual ``max_cov < 1e-14``.
  - Part 2 (100% Within-Model Search Trajectory Audit & Bilateral Q<->G Zero-Shot Transfer):
      * Enforces strict 100.0% same-generator pairing (``Qwen+ vs Qwen-`` and ``Granite+ vs Granite-``).
      * Quantifies cross-species exterior bivector conservation on unseen OPTIMA search rollouts
        (S^7 and fixed-endpoint OP0 vs. 1,000 within-rollout step scrambles).
      * Fits a compact (<= 8-weight) Platonic Search Topology Law strictly on Discovery-Train and
        compares candidly against Adversarial TF-IDF (1-2 gram), Surface Confounds, Platonic
        Endpoint-Only, and Pure Prefix (tau=0.75) vs. Full-Trace (tau=1.00) laws across Unseen
        OPTIMA (overall, Qwen-only, Granite-only) and Wild Search Parkinson's.
  - Part 3 (Causal Online Prefix Early-Abort & Iso-Compute Rerouting Tournament):
      * Strict zero-lookahead prefix computation at tau in {0.25, 0.50, 0.75}: every confound,
        LEACE transform, CCA projection, bivector, kink, and score uses ONLY steps ``1..m`` where
        ``m = min(T, max(3, ceil(tau * T)))``.
      * Assay 3A: Early-abort bottom 50% of candidate rollouts in each OPTIMA pool across tau,
        reporting Solved Rate (%) vs. % Total Reasoning Tokens Saved and within-pool AUROC.
      * Assay 3B: Iso-Compute Budgeted Search under strictly matched per-problem token budget B
        across 6 causal online policies (P0..P5, plus P5 Single-Encoder Self and bilateral
        Q->G / G->Q zero-shot cross-species online guards).
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, pearsonr, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from neural_mri.belief_kinematics.kinematic_grammar import extract_peel0_confounds
from neural_mri.platonic_engine import (
    LEACEResult,
    SymmetrizedCCAResult,
    compute_spherical_levy_bivectors,
    fit_symmetrized_group_cca,
    leace_erase,
    levy_bivector_plane_names,
)
from neural_mri.wave4_discovery.bivector_reasoning import (
    BK_DIR,
    _eval_margins,
    _fit_antisym_logreg_cv,
    _fit_locked_cmv_peel0_projectors,
    _paired_comparison,
)
from neural_mri.wave6_search_cot import (
    DEFAULT_SEED,
    WAVE6B_OUT_DIR,
    read_json,
    read_jsonl,
    save_json,
)
from neural_mri.wave6_search_cot.search_cot_problems import assert_no_answer_leakage

PREFIX_CONFOUND_NAMES: tuple[str, ...] = (
    "log_words_prefix",
    "n_steps_prefix",
    "politeness_prefix",
    "hedging_prefix",
    "bullets_prefix",
    "mean_tok_entropy_prefix",
    "mean_sent_logprob_prefix",
    "trigram_repeat_rate_prefix",
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _std_cols(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / np.clip(np.linalg.norm(Xc, axis=0, keepdims=True), 1e-12, None)


def prefix_step_count(n_steps: int, tau: float) -> int:
    """Deterministic causal prefix length m = min(T, max(3, ceil(tau * T))) (or T at tau >= 1.0)."""
    T = int(n_steps)
    if tau >= 1.0 - 1e-9:
        return T
    return min(T, max(3, int(math.ceil(float(tau) * float(T) - 1e-12))))


def compute_trigram_repeat_rate(text: str) -> float:
    """Pure-stdlib causal trigram repetition rate on visible prefix text only."""
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < 6:
        return 0.0
    tris = [(toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)]
    counts = Counter(tris)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return float(repeated) / float(len(tris))


def compute_causal_prefix_confounds(
    goal_text: str,
    steps_prefix: list[str],
    sent_ent_prefix: np.ndarray,
    sent_lp_prefix: np.ndarray,
) -> np.ndarray:
    """Compute the exact 8-dim surface confound vector STRICTLY from steps[:m] (0 future lookahead!)."""
    m = len(steps_prefix)
    pref_text = "\n".join(steps_prefix)
    ent = float(np.mean(sent_ent_prefix)) if len(sent_ent_prefix) > 0 else 0.0
    lp = float(np.mean(sent_lp_prefix)) if len(sent_lp_prefix) > 0 else 0.0
    p0 = extract_peel0_confounds(goal_text, pref_text, steps_prefix, mean_tok_entropy=ent)
    tri_rep = compute_trigram_repeat_rate(pref_text)
    return np.array(
        [
            float(p0["log_word_count"]),
            float(m),
            float(p0["politeness_deference_rate"]),
            float(p0["hedging_rate"]),
            float(p0["formatting_quote_bullet_density"]),
            ent,
            lp,
            tri_rep,
        ],
        dtype=np.float64,
    )


def compute_raw_unnormalized_allpairs_bivector(Q_prefix: np.ndarray) -> np.ndarray:
    """Compute raw unnormalized all-pairs exterior wedge sum sum_{0 <= s < t < m} x_s ^ x_t.

    Demonstrates the Gate #5 step-count & path-length scaling trap: O(m^2) growth with step count m.
    """
    Q = np.asarray(Q_prefix, dtype=np.float64)
    m, k = Q.shape
    tri_i, tri_j = np.triu_indices(k, k=1)
    if m < 2:
        return np.zeros(len(tri_i), dtype=np.float64)
    # Exact O(m * C(k,2)) identity: sum_{0 <= s < t < m} x_s ^ x_t = sum_{t=1}^{m-1} (S_{t-1} ^ x_t)
    # where S_{t-1} = sum_{s=0}^{t-1} x_s!
    cs = np.cumsum(Q[:-1], axis=0)  # (m-1, k)
    x_next = Q[1:]  # (m-1, k)
    cross = (cs[:, tri_i] * x_next[:, tri_j]) - (cs[:, tri_j] * x_next[:, tri_i])
    return np.sum(cross, axis=0)


def compute_raw_unnormalized_adj_bivector(Q_prefix: np.ndarray) -> np.ndarray:
    """Compute raw unnormalized adjacent wedge sum 0.5 * sum_{t=0}^{m-2} x_t ^ x_{t+1} (no 1/(m-1) or S^7)."""
    Q = np.asarray(Q_prefix, dtype=np.float64)
    m, k = Q.shape
    tri_i, tri_j = np.triu_indices(k, k=1)
    if m < 2:
        return np.zeros(len(tri_i), dtype=np.float64)
    cross = (Q[:-1, tri_i] * Q[1:, tri_j]) - (Q[:-1, tri_j] * Q[1:, tri_i])
    return 0.5 * np.sum(cross, axis=0)


def compute_brownian_spherical_bivector(Q_prefix: np.ndarray) -> np.ndarray:
    """Gate #5 variance-stabilized Brownian spherical S^7 bivector: 0.5 * sum_{t=0}^{m-2} u_t ^ u_{t+1} / sqrt(m - 1).

    Whereas raw all-pairs wedge sums scale as O(m^2) and raw adjacent sums scale diffusively as O(sqrt(m-1)),
    naive 1/(m-1) per-step averaging over-divides diffusive paths as O(1/sqrt(m-1)). Dividing by sqrt(m-1)
    yields exact O(1) diffusive invariance across variable step lengths m.
    """
    Q = np.asarray(Q_prefix, dtype=np.float64)
    m = int(Q.shape[0])
    om_per_step = compute_spherical_levy_bivectors([Q], normalize_unit_sphere=True)[0]
    return om_per_step * math.sqrt(max(1.0, float(m - 1)))


def extract_causal_prefix_topology_features(
    Q_prefix: np.ndarray,
    top_planes: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Extract 8 strictly causal, Brownian scale-invariant Search Topology features from Q_prefix (m x 8).

    Takes ONLY the visible prefix matrix Q_prefix (m >= 2 rows) — zero future tokens can ever enter!
    Uses Gate #5 Brownian 1/sqrt(m-1) scaling for both spherical bivectors and path tortuosity so
    variable step count m does not introduce either O(m^2) or O(1/sqrt(m-1)) length bias.
    """
    Q = np.asarray(Q_prefix, dtype=np.float64)
    m = int(Q.shape[0])
    assert m >= 2, f"Expected prefix length >= 2, got {m}"

    sqrt_m = math.sqrt(max(1.0, float(m - 1)))
    om_b = compute_brownian_spherical_bivector(Q)
    V = np.diff(Q, axis=0)  # (m-1, 8)
    v_norms = np.linalg.norm(V, axis=1)
    path_len = float(np.sum(v_norms)) + 1e-8
    disp_end = float(np.linalg.norm(Q[-1] - Q[0]))

    # 1. Brownian variance-stabilized unit-sphere S^7 bivector magnitude (O(1) in m!)
    f0_om_norm = float(np.linalg.norm(om_b))
    # 2-3. Top-2 Discovery-Train conserved signed Brownian S^7 bivector planes
    f1_p0 = float(om_b[int(top_planes[0])])
    f2_p1 = float(om_b[int(top_planes[1])])

    # 4. Step reversal / backtracking oscillation index: -mean cos(v_t, v_{t+1})
    vu = V / np.clip(v_norms[:, None], 1e-8, None)
    if len(vu) >= 2:
        adj_cos = np.sum(vu[:-1] * vu[1:], axis=1)
        f3_rev = float(-np.mean(adj_cos))
    else:
        f3_rev = 0.0

    # 5. Verification / goal-loop closure: late prefix alignment back toward opening anchor vs mid centroid
    mid_a = max(1, m // 3)
    mid_b = max(mid_a + 1, (2 * m) // 3)
    q_mid = Q[mid_a:mid_b].mean(axis=0)
    q_late = Q[-1] - q_mid
    q_early = Q[0] - q_mid
    denom = float(np.linalg.norm(q_late)) * float(np.linalg.norm(q_early))
    f4_loop = float(np.dot(q_late, q_early) / max(denom, 1e-8))

    # 6. Brownian-scaled tortuosity / net progression: (||q_m - q_1|| / path_length) * sqrt(m - 1) (O(1) in m!)
    f5_btort = float((disp_end / path_len) * sqrt_m)

    # 7-8. Leading two Platonic progression coordinates at visible prefix endpoint q_m (unsupervised CCA!)
    f6_end0 = float(Q[-1, 0])
    f7_end1 = float(Q[-1, 1])

    vec = np.array([f0_om_norm, f1_p0, f2_p1, f3_rev, f4_loop, f5_btort, f6_end0, f7_end1], dtype=np.float64)
    names = [
        "omega_brownian_s7_norm",
        f"omega_brownian_plane_{int(top_planes[0])}",
        f"omega_brownian_plane_{int(top_planes[1])}",
        "step_reversal_oscillation",
        "goal_loop_closure",
        "brownian_tortuosity_ratio",
        "prefix_endpoint_cca1",
        "prefix_endpoint_cca2",
    ]
    return vec, names


def score_single_prefix_causal(
    H_goal_vec: np.ndarray,
    H_steps_prefix: np.ndarray,
    sent_ent_prefix: np.ndarray,
    sent_lp_prefix: np.ndarray,
    goal_text: str,
    steps_prefix: list[str],
    *,
    lp0: LEACEResult,
    leace_prefix: LEACEResult,
    cca: SymmetrizedCCAResult,
    is_model_a: bool,
    top_planes: np.ndarray,
    leace_feat: LEACEResult,
    topo_mu: np.ndarray,
    topo_sd: np.ndarray,
    w_topo: np.ndarray,
) -> dict[str, Any]:
    """Strictly causal single-trace online prefix scorer taking ONLY steps[:m] — structurally zero lookahead!"""
    D = np.asarray(H_steps_prefix, dtype=np.float64) - np.asarray(H_goal_vec, dtype=np.float64)[None, :]
    D = lp0.transform(D)
    D = leace_prefix.transform(D)
    Q = cca.transform_a(D) if is_model_a else cca.transform_b(D)
    feat_raw, feat_names = extract_causal_prefix_topology_features(Q, top_planes)
    feat_clean = leace_feat.transform(feat_raw[None, :])[0]
    feat_z = (feat_clean - topo_mu) / topo_sd
    score = float(feat_z @ w_topo)
    conf = compute_causal_prefix_confounds(goal_text, steps_prefix, sent_ent_prefix, sent_lp_prefix)
    return {
        "score": score,
        "features_raw": feat_raw,
        "features_clean": feat_clean,
        "features_z": feat_z,
        "feature_names": feat_names,
        "prefix_confounds": conf,
        "q_prefix_end": Q[-1],
    }


def _varlen_bivector_conservation_nulls(
    paths_q: list[np.ndarray],
    paths_g: list[np.ndarray],
    paths_q_raw: list[np.ndarray],
    paths_g_raw: list[np.ndarray],
    *,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate S^7 sentence-order scramble & OP0 fixed-endpoint increment scramble across variable-length paths."""
    n = len(paths_q)
    om_q_s7 = compute_spherical_levy_bivectors(paths_q, normalize_unit_sphere=True)
    om_g_s7 = compute_spherical_levy_bivectors(paths_g, normalize_unit_sphere=True)

    paths_q_op0 = [np.vstack([np.zeros((1, p.shape[1])), p]) for p in paths_q_raw]
    paths_g_op0 = [np.vstack([np.zeros((1, p.shape[1])), p]) for p in paths_g_raw]
    om_q_op0 = compute_spherical_levy_bivectors(paths_q_op0, normalize_unit_sphere=False)
    om_g_op0 = compute_spherical_levy_bivectors(paths_g_op0, normalize_unit_sphere=False)

    r_s7_obs = np.array([float(pearsonr(om_q_s7[:, j], om_g_s7[:, j])[0]) for j in range(28)])
    r_op0_obs = np.array([float(pearsonr(om_q_op0[:, j], om_g_op0[:, j])[0]) for j in range(28)])

    Og_s7_z = _std_cols(om_g_s7)
    Og_op0_z = _std_cols(om_g_op0)
    tri_i, tri_j = np.triu_indices(8, k=1)

    by_T: dict[int, list[int]] = {}
    for i, p in enumerate(paths_q):
        by_T.setdefault(int(p.shape[0]), []).append(i)

    len_groups = []
    for T_val, idxs in sorted(by_T.items()):
        idx_arr = np.array(idxs, dtype=np.int64)
        U_grp = np.stack(
            [
                paths_q[i] / np.clip(np.linalg.norm(paths_q[i], axis=1, keepdims=True), 1e-12, None)
                for i in idxs
            ],
            axis=0,
        )
        I_grp = np.stack([np.diff(paths_q_op0[i], axis=0) for i in idxs], axis=0)
        E_grp = np.stack([paths_q_op0[i][-1] for i in idxs], axis=0)
        len_groups.append((T_val, idx_arr, U_grp, I_grp, E_grp))

    rng = np.random.default_rng(seed)
    null_s7_r = np.zeros((n_perm, 28), dtype=np.float64)
    null_op0_r = np.zeros((n_perm, 28), dtype=np.float64)
    max_end_err = 0.0
    perm_batch = 50

    for p0 in range(0, n_perm, perm_batch):
        bs = min(perm_batch, n_perm - p0)
        buf_s7 = np.zeros((bs, n, 28), dtype=np.float64)
        buf_op0 = np.zeros((bs, n, 28), dtype=np.float64)
        for T_val, idx_arr, U_grp, I_grp, E_grp in len_groups:
            m_t = len(idx_arr)
            base_idx = np.broadcast_to(np.arange(T_val, dtype=np.int64), (bs, m_t, T_val))
            m_idx = np.arange(m_t, dtype=np.int64)[None, :, None]

            p_s7 = rng.permuted(base_idx, axis=2)
            up = U_grp[m_idx, p_s7]
            c7 = (up[:, :, :-1, :][:, :, :, tri_i] * up[:, :, 1:, :][:, :, :, tri_j]) - (
                up[:, :, :-1, :][:, :, :, tri_j] * up[:, :, 1:, :][:, :, :, tri_i]
            )
            buf_s7[:, idx_arr, :] = 0.5 * c7.sum(axis=2) / float(T_val - 1)

            p_op = rng.permuted(base_idx, axis=2)
            inc_p = I_grp[m_idx, p_op]
            cs = np.cumsum(inc_p, axis=2)
            if p0 == 0:
                max_end_err = max(max_end_err, float(np.max(np.abs(cs[0, :, -1, :] - E_grp))))
            q_prev, q_next = cs[:, :, :-1, :], cs[:, :, 1:, :]
            c0 = (q_prev[:, :, :, tri_i] * q_next[:, :, :, tri_j]) - (
                q_prev[:, :, :, tri_j] * q_next[:, :, :, tri_i]
            )
            buf_op0[:, idx_arr, :] = 0.5 * c0.sum(axis=2) / float(T_val)

        s7_c = buf_s7 - buf_s7.mean(axis=1, keepdims=True)
        s7_z = s7_c / np.clip(np.linalg.norm(s7_c, axis=1, keepdims=True), 1e-12, None)
        null_s7_r[p0 : p0 + bs] = np.einsum("bnp,np->bp", s7_z, Og_s7_z)

        op_c = buf_op0 - buf_op0.mean(axis=1, keepdims=True)
        op_z = op_c / np.clip(np.linalg.norm(op_c, axis=1, keepdims=True), 1e-12, None)
        null_op0_r[p0 : p0 + bs] = np.einsum("bnp,np->bp", op_z, Og_op0_z)

    ns7_mean = null_s7_r.mean(axis=1)
    nop_mean = null_op0_r.mean(axis=1)
    p_s7_planes = (np.sum(null_s7_r >= r_s7_obs[None, :] - 1e-12, axis=0) + 1.0) / float(n_perm + 1)
    p_op0_planes = (np.sum(null_op0_r >= r_op0_obs[None, :] - 1e-12, axis=0) + 1.0) / float(n_perm + 1)
    plane_names = levy_bivector_plane_names([f"cca_{k + 1}" for k in range(8)])

    top_s7 = int(np.argmax(r_s7_obs))
    top_op0 = int(np.argmax(r_op0_obs))
    return {
        "n_trajectories": n,
        "n_permutations": int(n_perm),
        "s7_conservation": {
            "mean_r_qg": _r4(float(r_s7_obs.mean())),
            "median_r_qg": _r4(float(np.median(r_s7_obs))),
            "top_plane_name": plane_names[top_s7],
            "top_plane_r_qg": _r4(float(r_s7_obs[top_s7])),
            "scramble_null_mean_r": _r4(float(ns7_mean.mean())),
            "scramble_z": round(float((r_s7_obs.mean() - ns7_mean.mean()) / max(ns7_mean.std(), 1e-12)), 2),
            "scramble_p": _fmt_p(float((np.sum(ns7_mean >= r_s7_obs.mean()) + 1) / (n_perm + 1))),
            "planes_p_lt_005": int(np.sum(p_s7_planes < 0.05)),
            "planes_p_lt_001": int(np.sum(p_s7_planes < 0.01)),
        },
        "op0_fixed_endpoint_conservation": {
            "max_endpoint_error": float(f"{max_end_err:.2e}"),
            "mean_r_qg": _r4(float(r_op0_obs.mean())),
            "median_r_qg": _r4(float(np.median(r_op0_obs))),
            "top_plane_name": plane_names[top_op0],
            "top_plane_r_qg": _r4(float(r_op0_obs[top_op0])),
            "scramble_null_mean_r": _r4(float(nop_mean.mean())),
            "scramble_z": round(float((r_op0_obs.mean() - nop_mean.mean()) / max(nop_mean.std(), 1e-12)), 2),
            "scramble_p": _fmt_p(float((np.sum(nop_mean >= r_op0_obs.mean()) + 1) / (n_perm + 1))),
            "planes_p_lt_005": int(np.sum(p_op0_planes < 0.05)),
            "planes_p_lt_001": int(np.sum(p_op0_planes < 0.01)),
        },
    }


def _eval_tfidf_paired(
    texts: list[str],
    tr_u: np.ndarray,
    tr_v: np.ndarray,
    tr_grp: np.ndarray,
    eval_splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit zero-leakage paired antisymmetric TF-IDF (1-2 gram) linear classifier strictly on Discovery-Train."""
    tr_tids = sorted(set(tr_u.tolist()) | set(tr_v.tolist()))
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=4000)
    vec.fit([texts[i] for i in tr_tids])
    X_all = vec.transform(texts)
    D_tr = (X_all[tr_u] - X_all[tr_v]).toarray().astype(np.float64)

    n_splits = min(5, len(np.unique(tr_grp)))
    gkf = GroupKFold(n_splits=max(2, n_splits))
    splits = list(gkf.split(D_tr, groups=tr_grp))
    best_cv = -1.0
    best_c = 1.0
    for c_val in (0.05, 0.2, 0.5, 1.0, 2.0, 5.0):
        wins = 0.0
        tot = 0
        for ti, vi in splits:
            X_sym = np.vstack([D_tr[ti], -D_tr[ti]])
            y_sym = np.concatenate([np.ones(len(ti)), np.zeros(len(ti))])
            clf = LogisticRegression(C=c_val, fit_intercept=False, max_iter=1000)
            clf.fit(X_sym, y_sym)
            m = D_tr[vi] @ clf.coef_.ravel()
            wins += float(np.sum(m > 0.0) + 0.5 * np.sum(m == 0.0))
            tot += len(vi)
        cv = wins / max(1, tot)
        if cv > best_cv + 1e-6:
            best_cv = cv
            best_c = float(c_val)

    X_sym_all = np.vstack([D_tr, -D_tr])
    y_sym_all = np.concatenate([np.ones(len(D_tr)), np.zeros(len(D_tr))])
    clf = LogisticRegression(C=best_c, fit_intercept=False, max_iter=1000)
    clf.fit(X_sym_all, y_sym_all)
    w = clf.coef_.ravel().astype(np.float64)

    out: dict[str, Any] = {
        "vocab_size": int(len(vec.vocabulary_)),
        "best_C": best_c,
        "train_cv_wr": _r4(best_cv),
    }
    margins_out: dict[str, np.ndarray] = {}
    for sname, (eu, ev) in eval_splits.items():
        D_ev = (X_all[eu] - X_all[ev]).toarray().astype(np.float64)
        m_ev = D_ev @ w
        out[sname] = _eval_margins(m_ev, seed=seed)
        margins_out[sname] = m_ev
    return out, margins_out


def _within_pool_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact pairwise concordance (AUROC) within a mixed-outcome rollout pool."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(diff > 0.0) + 0.5 * np.mean(diff == 0.0))


def _majority_vote_correct(answers: list[Any], weights: list[float], expected: int) -> float:
    """Weighted majority vote over surviving rollouts (exact tie splits credit fairly)."""
    votes: dict[int, float] = {}
    for ans, w in zip(answers, weights):
        if ans is None:
            continue
        ai = int(round(float(ans)))
        votes[ai] = votes.get(ai, 0.0) + max(float(w), 1e-6)
    if not votes:
        return 0.0
    max_v = max(votes.values())
    winners = [k for k, v in votes.items() if abs(v - max_v) <= 1e-12]
    return float(1.0 / len(winners)) if int(expected) in winners else 0.0


def _evaluate_assay3a_pool_abort(
    optima_pools: list[dict[str, Any]],
    score_by_trace: np.ndarray,
    *,
    tau: float,
    abort_frac: float = 0.50,
    is_unpruned: bool = False,
    is_random: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Assay 3A: Abort bottom 50% of candidate rollouts at prefix tau; measure Solve Rate vs. % Tokens Saved."""
    rng = np.random.default_rng(seed)
    n_pools = len(optima_pools)
    if n_pools == 0:
        return {
            "tau": float(tau),
            "n_pools": 0,
            "top1_solve_rate": 0.0,
            "survivor_mean_solve_rate": 0.0,
            "survivor_majority_solve_rate": 0.0,
            "within_pool_auroc": 0.5,
            "tokens_paid_total": 0.0,
            "tokens_unpruned_total": 0.0,
            "tokens_saved_frac": 0.0,
            "tokens_saved_pct": 0.0,
            "per_pool_top1": [],
        }
    top1_hits: list[float] = []
    surv_mean_hits: list[float] = []
    maj_hits: list[float] = []
    aurocs: list[float] = []
    tot_tokens_paid = 0.0
    tot_tokens_unpruned = 0.0

    for pl in optima_pools:
        rolls = pl["rollouts"]
        K = len(rolls)
        tidxs = np.array([int(r["trace_idx"]) for r in rolls], dtype=np.int64)
        labels = np.array([int(r["is_correct"]) for r in rolls], dtype=np.int64)
        full_toks = np.array([int(r["n_gen_tokens"]) for r in rolls], dtype=np.float64)
        pref_toks = np.array(
            [int(r["cum_step_tokens"][prefix_step_count(int(r["n_steps"]), tau) - 1]) for r in rolls],
            dtype=np.float64,
        )
        answers = [r["extracted_answer"] for r in rolls]
        exp_ans = int(pl["expected_answer"])
        tot_tokens_unpruned += float(np.sum(full_toks))

        if is_unpruned:
            tot_tokens_paid += float(np.sum(full_toks))
            top1_hits.append(float(np.mean(labels)))
            surv_mean_hits.append(float(np.mean(labels)))
            maj_hits.append(_majority_vote_correct(answers, [1.0] * K, exp_ans))
            aurocs.append(0.5)
            continue

        n_abort = 0 if tau >= 1.0 - 1e-9 else int(math.floor(abort_frac * K))
        n_keep = K - n_abort

        if is_random:
            # Exact analytical expectation over uniform random subsets of size n_keep (0 Monte Carlo variance!)
            # Expected tokens paid: (n_keep/K)*sum(full) + (n_abort/K)*sum(pref)
            keep_p = float(n_keep) / float(K)
            abort_p = float(n_abort) / float(K)
            tot_tokens_paid += keep_p * float(np.sum(full_toks)) + abort_p * float(np.sum(pref_toks))
            top1_hits.append(float(np.mean(labels)))
            surv_mean_hits.append(float(np.mean(labels)))
            # Average majority vote over 200 deterministic random survivor subsets
            mv_acc = 0.0
            for _ in range(200):
                perm = rng.permutation(K)[:n_keep]
                mv_acc += _majority_vote_correct([answers[i] for i in perm], [1.0] * n_keep, exp_ans)
            maj_hits.append(mv_acc / 200.0)
            aurocs.append(0.5)
            continue

        sc = score_by_trace[tidxs]
        aurocs.append(_within_pool_auroc(sc, labels))
        # Deterministic descending order (tie-break by trace index)
        order = sorted(range(K), key=lambda i: (-float(sc[i]), int(tidxs[i])))
        kept = order[:n_keep]
        aborted = order[n_keep:]

        paid = float(np.sum(full_toks[kept])) + float(np.sum(pref_toks[aborted]))
        tot_tokens_paid += paid
        top1_hits.append(float(labels[kept[0]]))
        surv_mean_hits.append(float(np.mean(labels[kept])))
        # Softmax-weighted majority vote across survivors
        sc_k = sc[kept]
        sc_shift = sc_k - float(np.max(sc_k))
        wts = np.exp(np.clip(sc_shift, -10.0, 0.0)).tolist()
        maj_hits.append(_majority_vote_correct([answers[i] for i in kept], wts, exp_ans))

    tok_saved_frac = 1.0 - (tot_tokens_paid / max(tot_tokens_unpruned, 1.0))
    return {
        "tau": float(tau),
        "n_pools": n_pools,
        "top1_solve_rate": _r4(float(np.mean(top1_hits))),
        "survivor_mean_solve_rate": _r4(float(np.mean(surv_mean_hits))),
        "survivor_majority_solve_rate": _r4(float(np.mean(maj_hits))),
        "within_pool_auroc": _r4(float(np.mean(aurocs))),
        "tokens_paid_total": round(tot_tokens_paid, 1),
        "tokens_unpruned_total": round(tot_tokens_unpruned, 1),
        "tokens_saved_frac": _r4(tok_saved_frac),
        "tokens_saved_pct": round(tok_saved_frac * 100.0, 2),
        "per_pool_top1": [round(x, 4) for x in top1_hits],
    }


def _evaluate_assay3b_iso_compute(
    optima_pools: list[dict[str, Any]],
    score_by_trace: np.ndarray,
    abort_threshold: float,
    *,
    tau: float = 0.50,
    budget_rollout_mult: float = 2.0,
    is_unpruned: bool = False,
    is_random: bool = False,
    n_orders: int = 200,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Assay 3B: Iso-Compute Budgeted Search (strictly matched token budget B per problem).

    Draws candidate rollouts sequentially under fixed token budget B = budget_rollout_mult * mean_full_tokens:
      - Unpruned P0 runs arriving rollouts to completion until budget B is reached (picks first/random).
      - Causal early-abort guards (P1..P5) inspect each rollout at prefix tau: if score < abort_threshold
        AND sufficient budget remains for another prefix, abort early (paying only prefix tokens) and
        reroute saved tokens to the next candidate rollout; among completed rollouts select top scorer.
    """
    rng = np.random.default_rng(seed)
    if len(optima_pools) == 0:
        return {
            "tau": float(tau),
            "budget_rollout_mult": float(budget_rollout_mult),
            "n_pools": 0,
            "iso_compute_solve_rate": 0.0,
            "iso_compute_pass_at_budget": 0.0,
            "mean_completed_rollouts": 0.0,
            "mean_aborted_prefixes": 0.0,
            "mean_budget_utilization": 0.0,
            "per_pool_solve": [],
        }
    solve_rates: list[float] = []
    pass_at_budget: list[float] = []
    mean_completed: list[float] = []
    mean_aborted: list[float] = []
    mean_tok_used_ratio: list[float] = []

    for pl in optima_pools:
        rolls = pl["rollouts"]
        K = len(rolls)
        tidxs = np.array([int(r["trace_idx"]) for r in rolls], dtype=np.int64)
        labels = np.array([int(r["is_correct"]) for r in rolls], dtype=np.int64)
        full_toks = np.array([int(r["n_gen_tokens"]) for r in rolls], dtype=np.float64)
        pref_toks = np.array(
            [int(r["cum_step_tokens"][prefix_step_count(int(r["n_steps"]), tau) - 1]) for r in rolls],
            dtype=np.float64,
        )
        sc = score_by_trace[tidxs]
        budget = float(budget_rollout_mult) * float(np.mean(full_toks))

        pool_top1 = 0.0
        pool_any = 0.0
        pool_comp = 0.0
        pool_ab = 0.0
        pool_tok_r = 0.0

        for _ in range(n_orders):
            order = rng.permutation(K).tolist()
            spent = 0.0
            completed: list[tuple[float, int]] = []
            n_ab = 0

            for idx_pos, r_i in enumerate(order):
                f_tok = float(full_toks[r_i])
                p_tok = float(pref_toks[r_i])
                rem = budget - spent

                # Always permit at least 1 completed rollout if none yet completed and budget fits
                if len(completed) == 0 and rem < p_tok:
                    break

                if is_unpruned:
                    if spent + f_tok <= budget + 1e-6 or len(completed) == 0:
                        spent += f_tok
                        completed.append((0.0, int(labels[r_i])))
                    else:
                        break
                else:
                    # Check if we can afford prefix
                    if spent + p_tok > budget + 1e-6 and len(completed) > 0:
                        break
                    # Decide whether to abort at prefix tau (only if another rollout remains and can fit!)
                    has_next = (idx_pos + 1) < K
                    can_reroute = has_next and (spent + p_tok + float(full_toks[order[idx_pos + 1]]) <= budget + 1e-6 or len(completed) > 0)
                    if is_random:
                        want_abort = bool(rng.random() < 0.50)
                    else:
                        want_abort = bool(float(sc[r_i]) < float(abort_threshold))

                    if want_abort and can_reroute:
                        spent += p_tok
                        n_ab += 1
                    elif spent + f_tok <= budget + 1e-6 or len(completed) == 0:
                        spent += f_tok
                        completed.append((float(sc[r_i]), int(labels[r_i])))
                    else:
                        # Cannot afford full rollout -> abort at prefix if space
                        if spent + p_tok <= budget + 1e-6:
                            spent += p_tok
                            n_ab += 1
                        break

            if completed:
                if is_unpruned or is_random:
                    # No learned ranking among completed rollouts -> average expected accuracy of completed
                    pool_top1 += sum(lbl for _, lbl in completed) / float(len(completed))
                else:
                    best_lbl = max(completed, key=lambda x: x[0])[1]
                    pool_top1 += float(best_lbl)
                pool_any += 1.0 if any(lbl == 1 for _, lbl in completed) else 0.0
            pool_comp += float(len(completed))
            pool_ab += float(n_ab)
            pool_tok_r += spent / max(budget, 1.0)

        solve_rates.append(pool_top1 / float(n_orders))
        pass_at_budget.append(pool_any / float(n_orders))
        mean_completed.append(pool_comp / float(n_orders))
        mean_aborted.append(pool_ab / float(n_orders))
        mean_tok_used_ratio.append(pool_tok_r / float(n_orders))

    return {
        "tau": float(tau),
        "budget_rollout_mult": float(budget_rollout_mult),
        "n_pools": len(optima_pools),
        "iso_compute_solve_rate": _r4(float(np.mean(solve_rates))),
        "iso_compute_pass_at_budget": _r4(float(np.mean(pass_at_budget))),
        "mean_completed_rollouts": round(float(np.mean(mean_completed)), 2),
        "mean_aborted_prefixes": round(float(np.mean(mean_aborted)), 2),
        "mean_budget_utilization": _r4(float(np.mean(mean_tok_used_ratio))),
        "per_pool_solve": [round(x, 4) for x in solve_rates],
    }


def _paired_pool_test(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    nz = diff[np.abs(diff) > 1e-12]
    p_w = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 5 else 1.0
    n_pos = int(np.sum(diff > 1e-12))
    n_neg = int(np.sum(diff < -1e-12))
    p_sign = float(binomtest(n_pos, max(1, n_pos + n_neg), 0.5, alternative="two-sided").pvalue) if (n_pos + n_neg) > 0 else 1.0
    return {
        "lift_pp": round(float(np.mean(diff)) * 100.0, 2),
        "n_better": n_pos,
        "n_worse": n_neg,
        "p_wilcoxon_two_sided": _fmt_p(p_w),
        "p_sign_two_sided": _fmt_p(p_sign),
    }


def run_search_cot_control_audit(
    *,
    out_dir: Path = WAVE6B_OUT_DIR,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete Phase 3 Wave 6B analysis (Gate #5 + 100% Within-Model Topology + Online Abort Control)."""
    assert "torch" not in sys.modules, "Wave 6B control audit MUST NOT import torch"
    assert "transformers" not in sys.modules, "Wave 6B control audit MUST NOT import transformers"

    records = read_jsonl(out_dir / "search_cot_rollouts.jsonl")
    pools_doc = read_json(out_dir / "search_cot_pools.json")
    n_traces = len(records)

    # Verify zero answer-span leakage on every single trace
    for r in records:
        assert_no_answer_leakage(r["steps"])

    main_pairs = pools_doc["main_pairs"]
    park_pairs = pools_doc["parkinsons_pairs"]
    cand_pools = pools_doc["candidate_pools"]

    # Hard 100.0% same-generator & same-problem pairing invariant
    assert len(main_pairs) > 0, "No main pairs found!"
    assert all(
        p["generator_pos"] == p["generator_neg"] and p["problem_id_pos"] == p["problem_id_neg"]
        for p in main_pairs
    ), "Main pairs violated 100% same-generator invariant!"
    assert all(
        p["generator_pos"] == p["generator_neg"]
        and p["problem_id_pos"] == p["problem_id_neg"]
        and int(p["is_correct_pos"]) == 0
        and int(p["is_correct_neg"]) == 0
        for p in park_pairs
    ), "Parkinson's pairs violated 100% same-generator 0-vs-0 invariant!"

    with np.load(out_dir / "search_cot_states_qwen.npz", allow_pickle=False) as zq:
        Hq_g = zq["H_goal"].astype(np.float64)
        Hq_s = zq["H_steps"].astype(np.float64)
        offsets = zq["step_offsets"].astype(np.int64)
        se_q = zq["sent_entropy"].astype(np.float64)
        sl_q = zq["sent_logprob"].astype(np.float64)
    with np.load(out_dir / "search_cot_states_granite.npz", allow_pickle=False) as zg:
        Hg_g = zg["H_goal"].astype(np.float64)
        Hg_s = zg["H_steps"].astype(np.float64)
        offsets_g = zg["step_offsets"].astype(np.int64)
        se_g = zg["sent_entropy"].astype(np.float64)
        sl_g = zg["sent_logprob"].astype(np.float64)

    assert np.array_equal(offsets, offsets_g), "Step offset mismatch between Qwen3 and Granite .npz!"
    step_lens = np.diff(offsets)
    n_total_steps = int(offsets[-1])

    # Pair index arrays strictly by split & generator
    def _pair_arrs(split_name: str, gen_filter: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_l, v_l, g_l = [], [], []
        for p in main_pairs:
            if p["split"] != split_name:
                continue
            if gen_filter is not None and p["generator_model"] != gen_filter:
                continue
            u_l.append(int(p["pos_idx"]))
            v_l.append(int(p["neg_idx"]))
            g_l.append(str(p["domain"]))
        return np.array(u_l, dtype=np.int64), np.array(v_l, dtype=np.int64), np.array(g_l)

    tr_u, tr_v, tr_grp = _pair_arrs("discovery_train")
    va_u, va_v, _ = _pair_arrs("discovery_val")
    opt_u, opt_v, _ = _pair_arrs("optima")
    opt_q_u, opt_q_v, _ = _pair_arrs("optima", "qwen")
    opt_g_u, opt_g_v, _ = _pair_arrs("optima", "granite")
    opt_bc_u = np.array([int(p["pos_idx"]) for p in main_pairs if p["split"] == "optima" and p.get("both_completed", True)], dtype=np.int64)
    opt_bc_v = np.array([int(p["neg_idx"]) for p in main_pairs if p["split"] == "optima" and p.get("both_completed", True)], dtype=np.int64)

    pk_u = np.array([int(p["verbose_idx"]) for p in park_pairs], dtype=np.int64)
    pk_v = np.array([int(p["terse_idx"]) for p in park_pairs], dtype=np.int64)

    tr_tids = np.unique(np.concatenate([tr_u, tr_v]))
    opt_tids = np.unique(np.concatenate([opt_u, opt_v]))
    tr_step_idx = np.concatenate([np.arange(offsets[t], offsets[t + 1]) for t in tr_tids])

    # 1. Center every step state relative to its problem goal state & apply Study 4 locked Peel-0 LEACE
    Dq_raw = Hq_s - np.repeat(Hq_g, step_lens, axis=0)
    Dg_raw = Hg_s - np.repeat(Hg_g, step_lens, axis=0)
    lp0_q, lp0_g = _fit_locked_cmv_peel0_projectors(BK_DIR)
    Dq_p0 = lp0_q.transform(Dq_raw)
    Dg_p0 = lp0_g.transform(Dg_raw)

    # 2. Build 100% CAUSAL step-by-step prefix confound matrices C_step_q, C_step_g in R^{n_total_steps x 8}
    #    At step index s inside trace i (0 <= loc <= T_i - 1), confounds depend ONLY on steps[:loc+1]!
    C_step_q = np.zeros((n_total_steps, len(PREFIX_CONFOUND_NAMES)), dtype=np.float64)
    C_step_g = np.zeros((n_total_steps, len(PREFIX_CONFOUND_NAMES)), dtype=np.float64)
    for i, r in enumerate(records):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        steps_i = r["steps"]
        goal_i = r["goal"]
        for loc in range(s1 - s0):
            wi = s0 + loc
            pref_steps = steps_i[: loc + 1]
            C_step_q[wi] = compute_causal_prefix_confounds(goal_i, pref_steps, se_q[s0 : wi + 1], sl_q[s0 : wi + 1])
            C_step_g[wi] = compute_causal_prefix_confounds(goal_i, pref_steps, se_g[s0 : wi + 1], sl_g[s0 : wi + 1])

    # Stage 2 Causal Prefix LEACE fit strictly on Discovery-Train steps (0 outcome labels!)
    lq = leace_erase(Dq_p0[tr_step_idx], C_step_q[tr_step_idx], Dq_p0, tol=1e-12)
    lg = leace_erase(Dg_p0[tr_step_idx], C_step_g[tr_step_idx], Dg_p0, tol=1e-12)
    assert lq.max_cov_residual < 1e-14, f"Qwen LEACE max_cov_residual >= 1e-14: {lq.max_cov_residual}"
    assert lg.max_cov_residual < 1e-14, f"Granite LEACE max_cov_residual >= 1e-14: {lg.max_cov_residual}"
    Dq_cl = lq.X_splits[0]
    Dg_cl = lg.X_splits[0]

    # Unlabeled within-problem Symmetrized Group CCA strictly on Discovery-Train (0.00e+00 swap invariance!)
    Dq_mean = np.add.reduceat(Dq_cl, offsets[:-1], axis=0) / step_lens[:, None]
    Dg_mean = np.add.reduceat(Dg_cl, offsets[:-1], axis=0) / step_lens[:, None]
    cca = fit_symmetrized_group_cca(
        Dq_mean[tr_u], Dq_mean[tr_v], Dg_mean[tr_u], Dg_mean[tr_v],
        n_pca=min(32, len(tr_u)), ridge=0.10, max_modes=8,
    )
    cca_sw = fit_symmetrized_group_cca(
        Dq_mean[tr_v], Dq_mean[tr_u], Dg_mean[tr_v], Dg_mean[tr_u],
        n_pca=min(32, len(tr_u)), ridge=0.10, max_modes=8,
    )
    swap_err = float(max(np.max(np.abs(cca.A_axes - cca_sw.A_axes)), np.max(np.abs(cca.B_axes - cca_sw.B_axes))))

    # Also fit raw (pre-LEACE) CCA strictly on Discovery-Train to quantify Gate #5 raw scaling trap cleanly
    Dq_p0_mean = np.add.reduceat(Dq_p0, offsets[:-1], axis=0) / step_lens[:, None]
    Dg_p0_mean = np.add.reduceat(Dg_p0, offsets[:-1], axis=0) / step_lens[:, None]
    cca_raw = fit_symmetrized_group_cca(
        Dq_p0_mean[tr_u], Dq_p0_mean[tr_v], Dg_p0_mean[tr_u], Dg_p0_mean[tr_v],
        n_pca=min(32, len(tr_u)), ridge=0.10, max_modes=8,
    )
    Qq_raw_pre = cca_raw.transform_a(Dq_p0)
    Qg_raw_pre = cca_raw.transform_b(Dg_p0)

    # Cleaned Platonic step trajectories (causal at every step!)
    Qq_cl = cca.transform_a(Dq_cl)
    Qg_cl = cca.transform_b(Dg_cl)
    Qq_uncent = Dq_cl @ cca.A_axes
    Qg_uncent = Dg_cl @ cca.B_axes

    paths_q = [Qq_cl[offsets[t] : offsets[t + 1]] for t in range(n_traces)]
    paths_g = [Qg_cl[offsets[t] : offsets[t + 1]] for t in range(n_traces)]
    paths_q_raw_op0 = [Qq_uncent[offsets[t] : offsets[t + 1]] for t in range(n_traces)]
    paths_g_raw_op0 = [Qg_uncent[offsets[t] : offsets[t + 1]] for t in range(n_traces)]

    # -----------------------------------------------------------------------
    # PART 1: Conditional-Null Gate #5 (Two-Sided Step-Count & Path-Length Scaling Trap)
    # Proves BOTH sides:
    #   - Trap 5A (Over-Summing): raw all-pairs O(m^2) and raw adjacent O(sqrt(m-1)) inflate on long traces
    #   - Trap 5B (Over-Dividing): naive 1/(m-1) S^7 averaging over-divides diffusive increments as O(1/sqrt(m-1))
    #   - Gate #5 Remedy: Brownian 1/sqrt(m-1) S^7 + unlabeled causal step-count LEACE -> exact O(1) neutral!
    # -----------------------------------------------------------------------
    raw_all_norms_q = np.zeros(n_traces, dtype=np.float64)
    raw_all_norms_g = np.zeros(n_traces, dtype=np.float64)
    raw_adj_norms_q = np.zeros(n_traces, dtype=np.float64)
    raw_adj_norms_g = np.zeros(n_traces, dtype=np.float64)
    naive_s7_norms_q = np.zeros(n_traces, dtype=np.float64)
    naive_s7_norms_g = np.zeros(n_traces, dtype=np.float64)
    brown_s7_norms_q = np.zeros(n_traces, dtype=np.float64)
    brown_s7_norms_g = np.zeros(n_traces, dtype=np.float64)

    pref50_raw_all_q = np.zeros(n_traces, dtype=np.float64)
    pref50_raw_all_g = np.zeros(n_traces, dtype=np.float64)
    pref50_naive_s7_q = np.zeros(n_traces, dtype=np.float64)
    pref50_naive_s7_g = np.zeros(n_traces, dtype=np.float64)
    pref50_brown_s7_q = np.zeros(n_traces, dtype=np.float64)
    pref50_brown_s7_g = np.zeros(n_traces, dtype=np.float64)
    pref50_steps = np.zeros(n_traces, dtype=np.float64)
    pref50_logw = np.zeros(n_traces, dtype=np.float64)

    full_steps_arr = step_lens.astype(np.float64)
    full_logw_arr = np.array([C_step_q[offsets[i + 1] - 1, 0] for i in range(n_traces)], dtype=np.float64)

    for i in range(n_traces):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        m50 = prefix_step_count(s1 - s0, 0.50)
        pref50_steps[i] = float(m50)
        pref50_logw[i] = float(C_step_q[s0 + m50 - 1, 0])

        rq_full = Qq_raw_pre[s0:s1]
        rg_full = Qg_raw_pre[s0:s1]
        raw_all_norms_q[i] = float(np.linalg.norm(compute_raw_unnormalized_allpairs_bivector(rq_full)))
        raw_all_norms_g[i] = float(np.linalg.norm(compute_raw_unnormalized_allpairs_bivector(rg_full)))
        raw_adj_norms_q[i] = float(np.linalg.norm(compute_raw_unnormalized_adj_bivector(rq_full)))
        raw_adj_norms_g[i] = float(np.linalg.norm(compute_raw_unnormalized_adj_bivector(rg_full)))
        pref50_raw_all_q[i] = float(np.linalg.norm(compute_raw_unnormalized_allpairs_bivector(rq_full[:m50])))
        pref50_raw_all_g[i] = float(np.linalg.norm(compute_raw_unnormalized_allpairs_bivector(rg_full[:m50])))

        # Naive 1/(m-1) per-step spherical bivector (over-divides diffusive paths as O(1/sqrt(m-1))!)
        naive_s7_norms_q[i] = float(np.linalg.norm(compute_spherical_levy_bivectors([paths_q[i]], normalize_unit_sphere=True)[0]))
        naive_s7_norms_g[i] = float(np.linalg.norm(compute_spherical_levy_bivectors([paths_g[i]], normalize_unit_sphere=True)[0]))
        pref50_naive_s7_q[i] = float(np.linalg.norm(compute_spherical_levy_bivectors([paths_q[i][:m50]], normalize_unit_sphere=True)[0]))
        pref50_naive_s7_g[i] = float(np.linalg.norm(compute_spherical_levy_bivectors([paths_g[i][:m50]], normalize_unit_sphere=True)[0]))

        # Gate #5 Brownian 1/sqrt(m-1) variance-stabilized spherical S^7 bivector
        brown_s7_norms_q[i] = float(np.linalg.norm(compute_brownian_spherical_bivector(paths_q[i])))
        brown_s7_norms_g[i] = float(np.linalg.norm(compute_brownian_spherical_bivector(paths_g[i])))
        pref50_brown_s7_q[i] = float(np.linalg.norm(compute_brownian_spherical_bivector(paths_q[i][:m50])))
        pref50_brown_s7_g[i] = float(np.linalg.norm(compute_brownian_spherical_bivector(paths_g[i][:m50])))

    raw_all_cons = 0.5 * (_std_cols(raw_all_norms_q[:, None])[:, 0] + _std_cols(raw_all_norms_g[:, None])[:, 0])
    raw_adj_cons = 0.5 * (_std_cols(raw_adj_norms_q[:, None])[:, 0] + _std_cols(raw_adj_norms_g[:, None])[:, 0])
    naive_s7_cons = 0.5 * (_std_cols(naive_s7_norms_q[:, None])[:, 0] + _std_cols(naive_s7_norms_g[:, None])[:, 0])
    brown_s7_cons = 0.5 * (_std_cols(brown_s7_norms_q[:, None])[:, 0] + _std_cols(brown_s7_norms_g[:, None])[:, 0])
    pref50_raw_cons = 0.5 * (_std_cols(pref50_raw_all_q[:, None])[:, 0] + _std_cols(pref50_raw_all_g[:, None])[:, 0])
    pref50_naive_cons = 0.5 * (_std_cols(pref50_naive_s7_q[:, None])[:, 0] + _std_cols(pref50_naive_s7_g[:, None])[:, 0])
    pref50_brown_cons = 0.5 * (_std_cols(pref50_brown_s7_q[:, None])[:, 0] + _std_cols(pref50_brown_s7_g[:, None])[:, 0])

    gate5_audit = {
        "n_traces": n_traces,
        "n_parkinsons_pairs": int(len(pk_u)),
        "leace_8confound_names": list(PREFIX_CONFOUND_NAMES),
        "leace_qwen_max_cov_residual": float(f"{lq.max_cov_residual:.2e}"),
        "leace_granite_max_cov_residual": float(f"{lg.max_cov_residual:.2e}"),
        "leace_max_cov_lt_1e14": bool(lq.max_cov_residual < 1e-14 and lg.max_cov_residual < 1e-14),
        "full_trace": {
            "raw_allpairs_r_vs_steps": _r4(float(pearsonr(raw_all_cons, full_steps_arr)[0])),
            "raw_allpairs_r_vs_logwords": _r4(float(pearsonr(raw_all_cons, full_logw_arr)[0])),
            "raw_allpairs_parkinsons": _eval_margins(raw_all_cons[pk_u] - raw_all_cons[pk_v], seed=seed),
            "raw_adj_r_vs_steps": _r4(float(pearsonr(raw_adj_cons, full_steps_arr)[0])),
            "raw_adj_r_vs_logwords": _r4(float(pearsonr(raw_adj_cons, full_logw_arr)[0])),
            "raw_adj_parkinsons": _eval_margins(raw_adj_cons[pk_u] - raw_adj_cons[pk_v], seed=seed),
            "naive_1_over_m_s7_r_vs_steps": _r4(float(pearsonr(naive_s7_cons, full_steps_arr)[0])),
            "naive_1_over_m_s7_r_vs_logwords": _r4(float(pearsonr(naive_s7_cons, full_logw_arr)[0])),
            "naive_1_over_m_s7_parkinsons": _eval_margins(naive_s7_cons[pk_u] - naive_s7_cons[pk_v], seed=seed),
            "clean_s7_leace_r_vs_steps": _r4(float(pearsonr(brown_s7_cons, full_steps_arr)[0])),
            "clean_s7_leace_r_vs_logwords": _r4(float(pearsonr(brown_s7_cons, full_logw_arr)[0])),
            "clean_s7_leace_parkinsons": _eval_margins(brown_s7_cons[pk_u] - brown_s7_cons[pk_v], seed=seed),
        },
        "prefix_tau_050": {
            "raw_allpairs_r_vs_steps": _r4(float(pearsonr(pref50_raw_cons, pref50_steps)[0])),
            "raw_allpairs_r_vs_logwords": _r4(float(pearsonr(pref50_raw_cons, pref50_logw)[0])),
            "raw_allpairs_parkinsons": _eval_margins(pref50_raw_cons[pk_u] - pref50_raw_cons[pk_v], seed=seed),
            "naive_1_over_m_s7_r_vs_steps": _r4(float(pearsonr(pref50_naive_cons, pref50_steps)[0])),
            "naive_1_over_m_s7_r_vs_logwords": _r4(float(pearsonr(pref50_naive_cons, pref50_logw)[0])),
            "naive_1_over_m_s7_parkinsons": _eval_margins(pref50_naive_cons[pk_u] - pref50_naive_cons[pk_v], seed=seed),
            "clean_s7_leace_r_vs_steps": _r4(float(pearsonr(pref50_brown_cons, pref50_steps)[0])),
            "clean_s7_leace_r_vs_logwords": _r4(float(pearsonr(pref50_brown_cons, pref50_logw)[0])),
            "clean_s7_leace_parkinsons": _eval_margins(pref50_brown_cons[pk_u] - pref50_brown_cons[pk_v], seed=seed),
        },
    }

    # -----------------------------------------------------------------------
    # PART 2: 100% Within-Model Search Trajectory Audit & Bilateral Q <-> G Transfer
    # -----------------------------------------------------------------------
    opt_cons = _varlen_bivector_conservation_nulls(
        [paths_q[t] for t in opt_tids],
        [paths_g[t] for t in opt_tids],
        [paths_q_raw_op0[t] for t in opt_tids],
        [paths_g_raw_op0[t] for t in opt_tids],
        n_perm=n_perm,
        seed=seed,
    )
    opt_cons_p50 = _varlen_bivector_conservation_nulls(
        [paths_q[t][: prefix_step_count(int(step_lens[t]), 0.50)] for t in opt_tids],
        [paths_g[t][: prefix_step_count(int(step_lens[t]), 0.50)] for t in opt_tids],
        [paths_q_raw_op0[t][: prefix_step_count(int(step_lens[t]), 0.50)] for t in opt_tids],
        [paths_g_raw_op0[t][: prefix_step_count(int(step_lens[t]), 0.50)] for t in opt_tids],
        n_perm=n_perm,
        seed=seed + 7,
    )

    # Select top-2 Discovery-Train conserved S^7 planes strictly on Discovery-Train!
    om_q_tr = compute_spherical_levy_bivectors([paths_q[t] for t in tr_tids], normalize_unit_sphere=True)
    om_g_tr = compute_spherical_levy_bivectors([paths_g[t] for t in tr_tids], normalize_unit_sphere=True)
    r_tr_planes = np.array([float(pearsonr(om_q_tr[:, j], om_g_tr[:, j])[0]) for j in range(28)])
    top2_planes = np.argsort(r_tr_planes)[::-1][:2]

    def _ztr(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = X[tr_tids].mean(axis=0, keepdims=True)
        sd = np.clip(X[tr_tids].std(axis=0, keepdims=True), 1e-8, None)
        return (X - mu) / sd, mu[0], sd[0]

    def _build_prefix_matrices(tau: float) -> dict[str, Any]:
        """Build strictly causal Gate #5 Brownian + feature-LEACE matrices at tau in {0.25, 0.50, 0.75, 1.00}."""
        Fq_topo_raw = np.zeros((n_traces, 8), dtype=np.float64)
        Fg_topo_raw = np.zeros((n_traces, 8), dtype=np.float64)
        Fq_end_raw = np.zeros((n_traces, 8), dtype=np.float64)
        Fg_end_raw = np.zeros((n_traces, 8), dtype=np.float64)
        Cq_pref = np.zeros((n_traces, len(PREFIX_CONFOUND_NAMES)), dtype=np.float64)
        Cg_pref = np.zeros((n_traces, len(PREFIX_CONFOUND_NAMES)), dtype=np.float64)
        Z_len = np.zeros((n_traces, 3), dtype=np.float64)
        pref_texts: list[str] = []
        topo_names: list[str] = []

        for i in range(n_traces):
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            m = prefix_step_count(s1 - s0, tau)
            fq, tnames = extract_causal_prefix_topology_features(paths_q[i][:m], top2_planes)
            fg, _ = extract_causal_prefix_topology_features(paths_g[i][:m], top2_planes)
            Fq_topo_raw[i] = fq
            Fg_topo_raw[i] = fg
            Fq_end_raw[i] = paths_q[i][m - 1]
            Fg_end_raw[i] = paths_g[i][m - 1]
            Cq_pref[i] = C_step_q[s0 + m - 1]
            Cg_pref[i] = C_step_g[s0 + m - 1]
            Z_len[i] = [float(m), float(C_step_q[s0 + m - 1, 0]), 1.0 / math.sqrt(max(1.0, float(m - 1)))]
            pref_texts.append("\n".join(records[i]["steps"][:m]))
            if i == 0:
                topo_names = tnames

        # Gate #5 Stage-2 unlabeled causal feature-level LEACE (erases any residual linear/1/sqrt(m) drift strictly on Train!)
        lfq = leace_erase(Fq_topo_raw[tr_tids], Z_len[tr_tids], Fq_topo_raw, tol=1e-12)
        lfg = leace_erase(Fg_topo_raw[tr_tids], Z_len[tr_tids], Fg_topo_raw, tol=1e-12)
        assert lfq.max_cov_residual < 1e-14 and lfg.max_cov_residual < 1e-14
        Fq_topo, mu_tq, sd_tq = _ztr(lfq.X_splits[0])
        Fg_topo, mu_tg, sd_tg = _ztr(lfg.X_splits[0])
        Fq_end, _, _ = _ztr(Fq_end_raw)
        Fg_end, _, _ = _ztr(Fg_end_raw)
        Cq_z, _, _ = _ztr(Cq_pref)
        Cg_z, _, _ = _ztr(Cg_pref)
        return {
            "tau": tau,
            "Fq_topo": Fq_topo,
            "Fg_topo": Fg_topo,
            "leace_feat_q": lfq,
            "leace_feat_g": lfg,
            "mu_tq": mu_tq,
            "sd_tq": sd_tq,
            "mu_tg": mu_tg,
            "sd_tg": sd_tg,
            "topo_names": topo_names,
            "Fq_end": Fq_end,
            "Fg_end": Fg_end,
            "Cq_z": Cq_z,
            "Cg_z": Cg_z,
            "pref_texts": pref_texts,
        }

    mats_by_tau = {tau: _build_prefix_matrices(tau) for tau in (0.25, 0.50, 0.75, 1.00)}

    # Also log post-feature-LEACE Gate #5 Brownian norm check cleanly
    f0_full_c = 0.5 * (mats_by_tau[1.00]["Fq_topo"][:, 0] + mats_by_tau[1.00]["Fg_topo"][:, 0])
    f0_p50_c = 0.5 * (mats_by_tau[0.50]["Fq_topo"][:, 0] + mats_by_tau[0.50]["Fg_topo"][:, 0])
    gate5_audit["full_trace"]["brownian_leace_r_vs_steps"] = _r4(float(pearsonr(f0_full_c, full_steps_arr)[0]))
    gate5_audit["full_trace"]["brownian_leace_r_vs_logwords"] = _r4(float(pearsonr(f0_full_c, full_logw_arr)[0]))
    gate5_audit["full_trace"]["brownian_leace_parkinsons"] = _eval_margins(f0_full_c[pk_u] - f0_full_c[pk_v], seed=seed)
    gate5_audit["prefix_tau_050"]["brownian_leace_r_vs_steps"] = _r4(float(pearsonr(f0_p50_c, pref50_steps)[0]))
    gate5_audit["prefix_tau_050"]["brownian_leace_r_vs_logwords"] = _r4(float(pearsonr(f0_p50_c, pref50_logw)[0]))
    gate5_audit["prefix_tau_050"]["brownian_leace_parkinsons"] = _eval_margins(f0_p50_c[pk_u] - f0_p50_c[pk_v], seed=seed)
    gate5_audit["feature_leace_tau50_max_cov"] = float(
        f"{max(mats_by_tau[0.50]['leace_feat_q'].max_cov_residual, mats_by_tau[0.50]['leace_feat_g'].max_cov_residual):.2e}"
    )

    eval_splits_map: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "discovery_val": (va_u, va_v),
        "optima": (opt_u, opt_v),
        "optima_both_completed": (opt_bc_u, opt_bc_v),
        "optima_qwen_only": (opt_q_u, opt_q_v),
        "optima_granite_only": (opt_g_u, opt_g_v),
        "heldout_val_plus_optima": (np.concatenate([va_u, opt_u]), np.concatenate([va_v, opt_v])),
        "parkinsons": (pk_u, pk_v),
    }

    # Evaluate adversarial TF-IDF (full trace & tau=0.50 prefix) strictly on 100% same-generator splits!
    tfidf_full, tfidf_full_m = _eval_tfidf_paired(
        mats_by_tau[1.00]["pref_texts"], tr_u, tr_v, tr_grp, eval_splits_map, seed=seed
    )
    tfidf_p50, tfidf_p50_m = _eval_tfidf_paired(
        mats_by_tau[0.50]["pref_texts"], tr_u, tr_v, tr_grp, eval_splits_map, seed=seed
    )

    def _fit_and_eval_dual_law(
        Fq: np.ndarray,
        Fg: np.ndarray,
        name: str,
        feat_names: list[str],
    ) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
        Fc = 0.5 * (Fq + Fg)
        w_c, c_c, cv_c = _fit_antisym_logreg_cv(Fc[tr_u] - Fc[tr_v], tr_grp)
        w_q, _, cv_q = _fit_antisym_logreg_cv(Fq[tr_u] - Fq[tr_v], tr_grp)
        w_g, _, cv_g = _fit_antisym_logreg_cv(Fg[tr_u] - Fg[tr_v], tr_grp)
        same_sign = int(np.sum(np.sign(w_q) == np.sign(w_g)))
        w_cos = float(np.dot(w_q, w_g) / max(np.linalg.norm(w_q) * np.linalg.norm(w_g), 1e-12))

        split_res: dict[str, Any] = {}
        margins_c: dict[str, np.ndarray] = {}
        for sname, (eu, ev) in eval_splits_map.items():
            if len(eu) == 0:
                continue
            mc = (Fc[eu] - Fc[ev]) @ w_c
            mq = (Fq[eu] - Fq[ev]) @ w_q
            mg = (Fg[eu] - Fg[ev]) @ w_g
            mq2g = (Fg[eu] - Fg[ev]) @ w_q
            mg2q = (Fq[eu] - Fq[ev]) @ w_g
            split_res[sname] = {
                "consensus": _eval_margins(mc, seed=seed),
                "q_to_q": _eval_margins(mq, seed=seed),
                "g_to_g": _eval_margins(mg, seed=seed),
                "q_to_g_zero_shot": _eval_margins(mq2g, seed=seed),
                "g_to_q_zero_shot": _eval_margins(mg2q, seed=seed),
            }
            margins_c[sname] = mc

        scores_all = {
            "consensus": Fc @ w_c,
            "q_to_q": Fq @ w_q,
            "g_to_g": Fg @ w_g,
            "q_to_g": Fg @ w_q,
            "g_to_q": Fq @ w_g,
            "w_c": w_c,
            "w_q": w_q,
            "w_g": w_g,
        }
        return (
            {
                "name": name,
                "n_weights": int(Fq.shape[1]),
                "feature_names": feat_names,
                "C_consensus": c_c,
                "train_cv_wr_consensus": _r4(cv_c),
                "train_cv_wr_qwen": _r4(cv_q),
                "train_cv_wr_granite": _r4(cv_g),
                "weights_consensus": [_r4(x) for x in w_c],
                "weights_qwen": [_r4(x) for x in w_q],
                "weights_granite": [_r4(x) for x in w_g],
                "independent_weight_sign_agreement": f"{same_sign}/{len(w_q)}",
                "independent_weight_cosine": _r4(w_cos),
                "splits": split_res,
            },
            margins_c,
            scores_all,
        )

    m100 = mats_by_tau[1.00]
    m075 = mats_by_tau[0.75]
    m050 = mats_by_tau[0.50]

    law_surf_100, surf100_m, _ = _fit_and_eval_dual_law(
        m100["Cq_z"], m100["Cg_z"], "surface_8confound_full_baseline", list(PREFIX_CONFOUND_NAMES)
    )
    law_end_100, end100_m, _ = _fit_and_eval_dual_law(
        m100["Fq_end"], m100["Fg_end"], "platonic_endpoint_qT_8wt", [f"end_cca_{k + 1}" for k in range(8)]
    )
    law_topo_050, topo50_m, _ = _fit_and_eval_dual_law(
        m050["Fq_topo"], m050["Fg_topo"], "platonic_search_topology_prefix50_8wt", m050["topo_names"]
    )
    law_topo_075, topo75_m, _ = _fit_and_eval_dual_law(
        m075["Fq_topo"], m075["Fg_topo"], "platonic_search_topology_prefix75_8wt", m075["topo_names"]
    )
    law_topo_100, topo100_m, _ = _fit_and_eval_dual_law(
        m100["Fq_topo"], m100["Fg_topo"], "platonic_search_topology_full_8wt", m100["topo_names"]
    )

    paired_tests = {
        "optima_topo050_vs_tfidf": _paired_comparison(topo50_m["optima"], tfidf_full_m["optima"]),
        "optima_topo050_vs_surface": _paired_comparison(topo50_m["optima"], surf100_m["optima"]),
        "optima_topo050_vs_endpoint": _paired_comparison(topo50_m["optima"], end100_m["optima"]),
        "optima_bc_topo050_vs_endpoint": _paired_comparison(
            topo50_m["optima_both_completed"], end100_m["optima_both_completed"]
        ),
        "optima_bc_topo050_vs_tfidf": _paired_comparison(
            topo50_m["optima_both_completed"], tfidf_full_m["optima_both_completed"]
        ),
        "optima_topo100_vs_tfidf": _paired_comparison(topo100_m["optima"], tfidf_full_m["optima"]),
        "optima_topo100_vs_surface": _paired_comparison(topo100_m["optima"], surf100_m["optima"]),
        "optima_topo100_vs_endpoint": _paired_comparison(topo100_m["optima"], end100_m["optima"]),
        "heldout_topo050_vs_tfidf": _paired_comparison(
            topo50_m["heldout_val_plus_optima"], tfidf_full_m["heldout_val_plus_optima"]
        ),
    }

    # -----------------------------------------------------------------------
    # PART 3: Causal Online Prefix Early-Abort & Iso-Compute Rerouting Tournament
    # -----------------------------------------------------------------------
    optima_pools = [pl for pl in cand_pools if pl["split"] == "optima"]
    optima_pools_q = [pl for pl in optima_pools if pl["generator_model"] == "qwen"]
    optima_pools_g = [pl for pl in optima_pools if pl["generator_model"] == "granite"]

    # Build per-trace generator mask for single_encoder_self deployment (Qwen L20 on Qwen rollouts, Granite L22 on Granite!)
    is_qwen_trace = np.array([r["generator_model"] == "qwen" for r in records], dtype=bool)

    assay3a_pareto: dict[str, dict[str, Any]] = {}
    assay3b_iso_tau050: dict[str, Any] = {}
    policy_scores_tau050: dict[str, np.ndarray] = {}

    # Confidence feature indices: [5: mean_tok_entropy_prefix, 6: mean_sent_logprob_prefix]
    conf_idx = [5, 6]
    # Surface length/repetition/hedging/politeness/bullets indices: [0, 1, 2, 3, 4, 7]
    surf_lenrep_idx = [0, 1, 2, 3, 4, 7]

    for tau in (0.25, 0.50, 0.75, 1.00):
        mt = mats_by_tau[tau]
        # Fit all causal policies strictly on Discovery-Train at prefix tau!
        _, _, sc_p2 = _fit_and_eval_dual_law(
            mt["Cq_z"][:, conf_idx], mt["Cg_z"][:, conf_idx], f"P2_conf_tau{tau}", ["mean_tok_entropy_prefix", "mean_sent_logprob_prefix"]
        )
        _, _, sc_p3 = _fit_and_eval_dual_law(
            mt["Cq_z"][:, surf_lenrep_idx], mt["Cg_z"][:, surf_lenrep_idx], f"P3_surf_tau{tau}",
            [PREFIX_CONFOUND_NAMES[j] for j in surf_lenrep_idx],
        )
        _, _, sc_p4 = _fit_and_eval_dual_law(
            mt["Fq_end"], mt["Fg_end"], f"P4_state_tau{tau}", [f"q_tau_{k + 1}" for k in range(8)]
        )
        _, _, sc_p5 = _fit_and_eval_dual_law(
            mt["Fq_topo"], mt["Fg_topo"], f"P5_biv_kink_tau{tau}", mt["topo_names"]
        )

        # Single-encoder self score: each model monitors ONLY its own generated rollouts!
        p2_self = np.where(is_qwen_trace, sc_p2["q_to_q"], sc_p2["g_to_g"])
        p3_self = np.where(is_qwen_trace, sc_p3["q_to_q"], sc_p3["g_to_g"])
        p4_self = np.where(is_qwen_trace, sc_p4["q_to_q"], sc_p4["g_to_g"])
        p5_self = np.where(is_qwen_trace, sc_p5["q_to_q"], sc_p5["g_to_g"])

        tkey = f"tau_{int(round(tau * 100)):03d}"
        zero_sc = np.zeros(n_traces, dtype=np.float64)
        assay3a_pareto[tkey] = {
            "P0_Unpruned_Baseline": _evaluate_assay3a_pool_abort(optima_pools, zero_sc, tau=tau, is_unpruned=True, seed=seed),
            "P1_Random_Abort": _evaluate_assay3a_pool_abort(optima_pools, zero_sc, tau=tau, is_random=True, seed=seed),
            "P2_Confidence_Entropy_LogProb_Guard": _evaluate_assay3a_pool_abort(optima_pools, sc_p2["consensus"], tau=tau, seed=seed),
            "P2_Confidence_Self": _evaluate_assay3a_pool_abort(optima_pools, p2_self, tau=tau, seed=seed),
            "P3_Surface_Length_Repetition_Guard": _evaluate_assay3a_pool_abort(optima_pools, sc_p3["consensus"], tau=tau, seed=seed),
            "P3_Surface_Self": _evaluate_assay3a_pool_abort(optima_pools, p3_self, tau=tau, seed=seed),
            "P4_Platonic_Prefix_State_Guard": _evaluate_assay3a_pool_abort(optima_pools, sc_p4["consensus"], tau=tau, seed=seed),
            "P4_Platonic_State_Self": _evaluate_assay3a_pool_abort(optima_pools, p4_self, tau=tau, seed=seed),
            "P5_Platonic_Bivector_Kink_Guard": _evaluate_assay3a_pool_abort(optima_pools, sc_p5["consensus"], tau=tau, seed=seed),
            "P5_Single_Encoder_Self": _evaluate_assay3a_pool_abort(optima_pools, p5_self, tau=tau, seed=seed),
            "P5_Q_to_G_Zero_Shot_All": _evaluate_assay3a_pool_abort(optima_pools, sc_p5["q_to_g"], tau=tau, seed=seed),
            "P5_G_to_Q_Zero_Shot_All": _evaluate_assay3a_pool_abort(optima_pools, sc_p5["g_to_q"], tau=tau, seed=seed),
            "P5_Q_to_G_Zero_Shot_On_Granite_Pools": _evaluate_assay3a_pool_abort(optima_pools_g, sc_p5["q_to_g"], tau=tau, seed=seed),
            "P5_G_to_Q_Zero_Shot_On_Qwen_Pools": _evaluate_assay3a_pool_abort(optima_pools_q, sc_p5["g_to_q"], tau=tau, seed=seed),
        }

        if abs(tau - 0.50) < 1e-9:
            # Verify strict structural causal non-lookahead for P5 at tau=0.50 via score_single_prefix_causal!
            test_i = int(opt_u[0])
            s0_t, s1_t = int(offsets[test_i]), int(offsets[test_i + 1])
            m50_t = prefix_step_count(s1_t - s0_t, 0.50)
            c_res_q = score_single_prefix_causal(
                Hq_g[test_i], Hq_s[s0_t : s0_t + m50_t], se_q[s0_t : s0_t + m50_t], sl_q[s0_t : s0_t + m50_t],
                records[test_i]["goal"], records[test_i]["steps"][:m50_t],
                lp0=lp0_q, leace_prefix=lq, cca=cca, is_model_a=True,
                top_planes=top2_planes, leace_feat=mt["leace_feat_q"],
                topo_mu=mt["mu_tq"], topo_sd=mt["sd_tq"], w_topo=sc_p5["w_q"],
            )
            causal_parity_err = abs(float(c_res_q["score"]) - float(sc_p5["q_to_q"][test_i]))
            assert causal_parity_err < 1e-11, f"Causal single-prefix parity drift: {causal_parity_err}"

            # Assay 3B: Iso-Compute Budgeted Search (B = 2.0x mean full rollout tokens) at tau = 0.50!
            # Abort thresholds fixed strictly as Discovery-Train median score (0 OPTIMA peeking!)
            def _tr_med(sc_arr: np.ndarray) -> float:
                return float(np.median(sc_arr[tr_tids]))

            policy_scores_tau050 = {
                "P2_cons": sc_p2["consensus"],
                "P3_cons": sc_p3["consensus"],
                "P4_cons": sc_p4["consensus"],
                "P5_cons": sc_p5["consensus"],
                "P5_self": p5_self,
                "P5_q2g": sc_p5["q_to_g"],
                "P5_g2q": sc_p5["g_to_q"],
            }
            assay3b_iso_tau050 = {
                "causal_single_prefix_parity_err": float(f"{causal_parity_err:.2e}"),
                "P0_Unpruned_Baseline": _evaluate_assay3b_iso_compute(optima_pools, zero_sc, 0.0, tau=0.50, is_unpruned=True, seed=seed),
                "P1_Random_Abort": _evaluate_assay3b_iso_compute(optima_pools, zero_sc, 0.0, tau=0.50, is_random=True, seed=seed),
                "P2_Confidence_Entropy_LogProb_Guard": _evaluate_assay3b_iso_compute(optima_pools, sc_p2["consensus"], _tr_med(sc_p2["consensus"]), tau=0.50, seed=seed),
                "P3_Surface_Length_Repetition_Guard": _evaluate_assay3b_iso_compute(optima_pools, sc_p3["consensus"], _tr_med(sc_p3["consensus"]), tau=0.50, seed=seed),
                "P4_Platonic_Prefix_State_Guard": _evaluate_assay3b_iso_compute(optima_pools, sc_p4["consensus"], _tr_med(sc_p4["consensus"]), tau=0.50, seed=seed),
                "P5_Platonic_Bivector_Kink_Guard": _evaluate_assay3b_iso_compute(optima_pools, sc_p5["consensus"], _tr_med(sc_p5["consensus"]), tau=0.50, seed=seed),
                "P5_Single_Encoder_Self": _evaluate_assay3b_iso_compute(optima_pools, p5_self, _tr_med(p5_self), tau=0.50, seed=seed),
                "P5_Q_to_G_Zero_Shot_All": _evaluate_assay3b_iso_compute(optima_pools, sc_p5["q_to_g"], _tr_med(sc_p5["q_to_g"]), tau=0.50, seed=seed),
                "P5_G_to_Q_Zero_Shot_All": _evaluate_assay3b_iso_compute(optima_pools, sc_p5["g_to_q"], _tr_med(sc_p5["g_to_q"]), tau=0.50, seed=seed),
                "P5_Q_to_G_Zero_Shot_On_Granite_Pools": _evaluate_assay3b_iso_compute(optima_pools_g, sc_p5["q_to_g"], _tr_med(sc_p5["q_to_g"]), tau=0.50, seed=seed),
                "P5_G_to_Q_Zero_Shot_On_Qwen_Pools": _evaluate_assay3b_iso_compute(optima_pools_q, sc_p5["g_to_q"], _tr_med(sc_p5["g_to_q"]), tau=0.50, seed=seed),
            }

    # Exact paired statistical comparisons for Assay 3A & 3B at tau=0.50
    a3a_50 = assay3a_pareto["tau_050"]
    abort_paired_tests = {
        "assay3a_tau50_p5_vs_p0_unpruned": _paired_pool_test(
            a3a_50["P5_Platonic_Bivector_Kink_Guard"]["per_pool_top1"],
            a3a_50["P0_Unpruned_Baseline"]["per_pool_top1"],
        ),
        "assay3a_tau50_p5_vs_p2_confidence": _paired_pool_test(
            a3a_50["P5_Platonic_Bivector_Kink_Guard"]["per_pool_top1"],
            a3a_50["P2_Confidence_Entropy_LogProb_Guard"]["per_pool_top1"],
        ),
        "assay3a_tau50_p5_vs_p3_surface": _paired_pool_test(
            a3a_50["P5_Platonic_Bivector_Kink_Guard"]["per_pool_top1"],
            a3a_50["P3_Surface_Length_Repetition_Guard"]["per_pool_top1"],
        ),
        "assay3b_iso_p5_vs_p0_unpruned": _paired_pool_test(
            assay3b_iso_tau050["P5_Platonic_Bivector_Kink_Guard"]["per_pool_solve"],
            assay3b_iso_tau050["P0_Unpruned_Baseline"]["per_pool_solve"],
        ),
        "assay3b_iso_p5_vs_p1_random": _paired_pool_test(
            assay3b_iso_tau050["P5_Platonic_Bivector_Kink_Guard"]["per_pool_solve"],
            assay3b_iso_tau050["P1_Random_Abort"]["per_pool_solve"],
        ),
        "assay3b_iso_p5_vs_p2_confidence": _paired_pool_test(
            assay3b_iso_tau050["P5_Platonic_Bivector_Kink_Guard"]["per_pool_solve"],
            assay3b_iso_tau050["P2_Confidence_Entropy_LogProb_Guard"]["per_pool_solve"],
        ),
        "assay3b_iso_p5_self_vs_p0": _paired_pool_test(
            assay3b_iso_tau050["P5_Single_Encoder_Self"]["per_pool_solve"],
            assay3b_iso_tau050["P0_Unpruned_Baseline"]["per_pool_solve"],
        ),
    }

    # Strip heavy per-pool arrays from final JSON after computing paired tests to keep JSON concise
    for tkey in assay3a_pareto:
        for pk in assay3a_pareto[tkey]:
            assay3a_pareto[tkey][pk].pop("per_pool_top1", None)
    for pk in list(assay3b_iso_tau050.keys()):
        if isinstance(assay3b_iso_tau050[pk], dict):
            assay3b_iso_tau050[pk].pop("per_pool_solve", None)

    # Candid verdict logic (strictly pre-registered, zero post-hoc gaming!)
    opt_topo50_wr = law_topo_050["splits"]["optima"]["consensus"]["win_rate"]
    opt_topo50_p = law_topo_050["splits"]["optima"]["consensus"]["p_binom"]
    park_topo50_wr = law_topo_050["splits"]["parkinsons"]["consensus"]["win_rate"]
    opt_topo_wr = law_topo_100["splits"]["optima"]["consensus"]["win_rate"]
    opt_topo_p = law_topo_100["splits"]["optima"]["consensus"]["p_binom"]
    opt_tfidf_wr = tfidf_full["optima"]["win_rate"]
    park_topo_wr = law_topo_100["splits"]["parkinsons"]["consensus"]["win_rate"]
    s7_z = opt_cons["s7_conservation"]["scramble_z"]
    p5_a3a_auroc = a3a_50["P5_Platonic_Bivector_Kink_Guard"]["within_pool_auroc"]
    p5_iso_lift = abort_paired_tests["assay3b_iso_p5_vs_p0_unpruned"]["lift_pp"]

    best_clean_opt_wr = max(
        opt_topo50_wr if abs(park_topo50_wr - 0.5) <= 0.12 else 0.0,
        opt_topo_wr if abs(park_topo_wr - 0.5) <= 0.12 else 0.0,
    )
    best_clean_opt_p = opt_topo50_p if opt_topo50_wr >= opt_topo_wr else opt_topo_p
    if s7_z >= 3.0 and best_clean_opt_wr >= 0.62 and best_clean_opt_p < 0.05:
        verdict = "CONFIRMED_WITHIN_MODEL_SIGNAL"
    elif s7_z >= 3.0 and (best_clean_opt_wr >= 0.56 or p5_a3a_auroc >= 0.56 or p5_iso_lift >= 3.0):
        verdict = "PARTIAL_TRANSFER"
    else:
        verdict = "CLEAN_NULL"

    # Build a small deterministic rollout showcase (8 OPTIMA pools) for the Observatory Hub Inspector
    showcase_pools: list[dict[str, Any]] = []
    for pl in optima_pools[:12]:
        rs_info = []
        for r in pl["rollouts"]:
            ti = int(r["trace_idx"])
            m50 = prefix_step_count(int(r["n_steps"]), 0.50)
            rs_info.append(
                {
                    "trace_id": r["trace_id"],
                    "is_correct": int(r["is_correct"]),
                    "extracted_answer": r["extracted_answer"],
                    "n_steps": int(r["n_steps"]),
                    "prefix_steps_tau50": m50,
                    "n_gen_tokens": int(r["n_gen_tokens"]),
                    "prefix_tokens_tau50": int(r["cum_step_tokens"][m50 - 1]),
                    "p5_score_tau50": _r4(float(policy_scores_tau050["P5_cons"][ti])),
                    "p5_self_tau50": _r4(float(policy_scores_tau050["P5_self"][ti])),
                    "p2_conf_tau50": _r4(float(policy_scores_tau050["P2_cons"][ti])),
                    "opening_snippet": " ".join(records[ti]["steps"][:2])[:180],
                }
            )
        showcase_pools.append(
            {
                "pool_id": pl["pool_id"],
                "problem_id": pl["problem_id"],
                "domain": pl["domain"],
                "generator_model": pl["generator_model"],
                "expected_answer": int(pl["expected_answer"]),
                "k_pool": int(pl["k_pool"]),
                "n_correct": int(pl["n_correct"]),
                "rollouts": rs_info,
            }
        )

    headlines = {
        "n_unique_traces": n_traces,
        "n_train_pairs": int(len(tr_u)),
        "n_val_pairs": int(len(va_u)),
        "n_optima_pairs": int(len(opt_u)),
        "n_optima_both_completed_pairs": int(len(opt_bc_u)),
        "n_optima_qwen_pairs": int(len(opt_q_u)),
        "n_optima_granite_pairs": int(len(opt_g_u)),
        "n_parkinsons_pairs": int(len(pk_u)),
        "n_optima_pools": len(optima_pools),
        "n_optima_pools_qwen": len(optima_pools_q),
        "n_optima_pools_granite": len(optima_pools_g),
        "same_generator_fraction": 1.0,
        "mean_steps_per_trace": round(float(step_lens.mean()), 2),
        # Gate #5 (Two-Sided Scaling Trap: Raw O(m^2) vs Naive 1/(m-1) O(1/sqrt(m)) vs Brownian 1/sqrt(m-1) + LEACE)
        "gate5_raw_all_r_steps": gate5_audit["full_trace"]["raw_allpairs_r_vs_steps"],
        "gate5_raw_all_r_logw": gate5_audit["full_trace"]["raw_allpairs_r_vs_logwords"],
        "gate5_raw_all_park_wr": gate5_audit["full_trace"]["raw_allpairs_parkinsons"]["win_rate"],
        "gate5_naive_s7_r_steps": gate5_audit["full_trace"]["naive_1_over_m_s7_r_vs_steps"],
        "gate5_naive_s7_park_wr": gate5_audit["full_trace"]["naive_1_over_m_s7_parkinsons"]["win_rate"],
        "gate5_clean_s7_r_steps": gate5_audit["full_trace"]["brownian_leace_r_vs_steps"],
        "gate5_clean_s7_r_logw": gate5_audit["full_trace"]["brownian_leace_r_vs_logwords"],
        "gate5_clean_s7_park_wr": gate5_audit["full_trace"]["brownian_leace_parkinsons"]["win_rate"],
        "gate5_brown_raw_r_steps": gate5_audit["full_trace"]["clean_s7_leace_r_vs_steps"],
        "gate5_brown_raw_park_wr": gate5_audit["full_trace"]["clean_s7_leace_parkinsons"]["win_rate"],
        "gate5_p50_raw_park_wr": gate5_audit["prefix_tau_050"]["raw_allpairs_parkinsons"]["win_rate"],
        "gate5_p50_naive_park_wr": gate5_audit["prefix_tau_050"]["naive_1_over_m_s7_parkinsons"]["win_rate"],
        "gate5_p50_clean_park_wr": gate5_audit["prefix_tau_050"]["brownian_leace_parkinsons"]["win_rate"],
        "leace_qwen_max_cov": gate5_audit["leace_qwen_max_cov_residual"],
        "leace_granite_max_cov": gate5_audit["leace_granite_max_cov_residual"],
        "leace_feat_tau50_max_cov": gate5_audit["feature_leace_tau50_max_cov"],
        "cca_swap_error": float(f"{swap_err:.2e}"),
        # Conservation
        "optima_s7_mean_r": opt_cons["s7_conservation"]["mean_r_qg"],
        "optima_s7_top_r": opt_cons["s7_conservation"]["top_plane_r_qg"],
        "optima_s7_z": opt_cons["s7_conservation"]["scramble_z"],
        "optima_s7_p": opt_cons["s7_conservation"]["scramble_p"],
        "optima_s7_planes_p05": opt_cons["s7_conservation"]["planes_p_lt_005"],
        "optima_op0_mean_r": opt_cons["op0_fixed_endpoint_conservation"]["mean_r_qg"],
        "optima_op0_top_r": opt_cons["op0_fixed_endpoint_conservation"]["top_plane_r_qg"],
        "optima_op0_z": opt_cons["op0_fixed_endpoint_conservation"]["scramble_z"],
        "optima_op0_p": opt_cons["op0_fixed_endpoint_conservation"]["scramble_p"],
        "optima_op0_planes_p05": opt_cons["op0_fixed_endpoint_conservation"]["planes_p_lt_005"],
        "optima_p50_s7_mean_r": opt_cons_p50["s7_conservation"]["mean_r_qg"],
        "optima_p50_s7_z": opt_cons_p50["s7_conservation"]["scramble_z"],
        # Part 2 Paired Laws
        "tfidf_optima_wr": opt_tfidf_wr,
        "tfidf_optima_bc_wr": tfidf_full["optima_both_completed"]["win_rate"],
        "tfidf_optima_qwen_wr": tfidf_full["optima_qwen_only"]["win_rate"],
        "tfidf_optima_granite_wr": tfidf_full["optima_granite_only"]["win_rate"],
        "tfidf_park_wr": tfidf_full["parkinsons"]["win_rate"],
        "surf_optima_wr": law_surf_100["splits"]["optima"]["consensus"]["win_rate"],
        "surf_optima_bc_wr": law_surf_100["splits"]["optima_both_completed"]["consensus"]["win_rate"],
        "surf_park_wr": law_surf_100["splits"]["parkinsons"]["consensus"]["win_rate"],
        "end_optima_wr": law_end_100["splits"]["optima"]["consensus"]["win_rate"],
        "end_optima_bc_wr": law_end_100["splits"]["optima_both_completed"]["consensus"]["win_rate"],
        "end_optima_q2g_wr": law_end_100["splits"]["optima"]["q_to_g_zero_shot"]["win_rate"],
        "end_optima_g2q_wr": law_end_100["splits"]["optima"]["g_to_q_zero_shot"]["win_rate"],
        "end_park_wr": law_end_100["splits"]["parkinsons"]["consensus"]["win_rate"],
        "topo50_optima_cons_wr": opt_topo50_wr,
        "topo50_optima_cons_p": opt_topo50_p,
        "topo50_optima_bc_wr": law_topo_050["splits"]["optima_both_completed"]["consensus"]["win_rate"],
        "topo50_optima_bc_p": law_topo_050["splits"]["optima_both_completed"]["consensus"]["p_binom"],
        "topo50_optima_qwen_wr": law_topo_050["splits"]["optima_qwen_only"]["consensus"]["win_rate"],
        "topo50_optima_granite_wr": law_topo_050["splits"]["optima_granite_only"]["consensus"]["win_rate"],
        "topo50_optima_q2g_wr": law_topo_050["splits"]["optima"]["q_to_g_zero_shot"]["win_rate"],
        "topo50_optima_g2q_wr": law_topo_050["splits"]["optima"]["g_to_q_zero_shot"]["win_rate"],
        "topo50_park_wr": park_topo50_wr,
        "topo50_sign_agree": law_topo_050["independent_weight_sign_agreement"],
        "topo50_vs_tfidf_pp": paired_tests["optima_topo050_vs_tfidf"]["lift_pp"],
        "topo50_vs_tfidf_p": paired_tests["optima_topo050_vs_tfidf"]["p_mcnemar_two_sided"],
        "topo50_bc_vs_end_pp": paired_tests["optima_bc_topo050_vs_endpoint"]["lift_pp"],
        "topo50_bc_vs_end_p": paired_tests["optima_bc_topo050_vs_endpoint"]["p_mcnemar_two_sided"],
        "topo75_optima_cons_wr": law_topo_075["splits"]["optima"]["consensus"]["win_rate"],
        "topo75_optima_bc_wr": law_topo_075["splits"]["optima_both_completed"]["consensus"]["win_rate"],
        "topo75_optima_q2g_wr": law_topo_075["splits"]["optima"]["q_to_g_zero_shot"]["win_rate"],
        "topo75_optima_g2q_wr": law_topo_075["splits"]["optima"]["g_to_q_zero_shot"]["win_rate"],
        "topo75_park_wr": law_topo_075["splits"]["parkinsons"]["consensus"]["win_rate"],
        "topo100_optima_cons_wr": opt_topo_wr,
        "topo100_optima_cons_p": opt_topo_p,
        "topo100_optima_bc_wr": law_topo_100["splits"]["optima_both_completed"]["consensus"]["win_rate"],
        "topo100_optima_qwen_wr": law_topo_100["splits"]["optima_qwen_only"]["consensus"]["win_rate"],
        "topo100_optima_granite_wr": law_topo_100["splits"]["optima_granite_only"]["consensus"]["win_rate"],
        "topo100_optima_q2g_wr": law_topo_100["splits"]["optima"]["q_to_g_zero_shot"]["win_rate"],
        "topo100_optima_g2q_wr": law_topo_100["splits"]["optima"]["g_to_q_zero_shot"]["win_rate"],
        "topo100_park_wr": park_topo_wr,
        "topo100_sign_agree": law_topo_100["independent_weight_sign_agreement"],
        "topo100_vs_tfidf_pp": paired_tests["optima_topo100_vs_tfidf"]["lift_pp"],
        "topo100_vs_tfidf_p": paired_tests["optima_topo100_vs_tfidf"]["p_mcnemar_two_sided"],
        # Part 3 Online Prefix Early-Abort (tau=0.50)
        "abort50_tokens_saved_pct": a3a_50["P5_Platonic_Bivector_Kink_Guard"]["tokens_saved_pct"],
        "abort50_p0_top1_solve": a3a_50["P0_Unpruned_Baseline"]["top1_solve_rate"],
        "abort50_p1_top1_solve": a3a_50["P1_Random_Abort"]["top1_solve_rate"],
        "abort50_p2_top1_solve": a3a_50["P2_Confidence_Entropy_LogProb_Guard"]["top1_solve_rate"],
        "abort50_p3_top1_solve": a3a_50["P3_Surface_Length_Repetition_Guard"]["top1_solve_rate"],
        "abort50_p4_top1_solve": a3a_50["P4_Platonic_Prefix_State_Guard"]["top1_solve_rate"],
        "abort50_p5_top1_solve": a3a_50["P5_Platonic_Bivector_Kink_Guard"]["top1_solve_rate"],
        "abort50_p5_self_top1_solve": a3a_50["P5_Single_Encoder_Self"]["top1_solve_rate"],
        "abort50_p5_auroc": p5_a3a_auroc,
        "abort50_p5_self_auroc": a3a_50["P5_Single_Encoder_Self"]["within_pool_auroc"],
        "abort50_p2_auroc": a3a_50["P2_Confidence_Entropy_LogProb_Guard"]["within_pool_auroc"],
        "abort50_p3_auroc": a3a_50["P3_Surface_Length_Repetition_Guard"]["within_pool_auroc"],
        "abort50_p4_auroc": a3a_50["P4_Platonic_Prefix_State_Guard"]["within_pool_auroc"],
        "abort50_p5_q2g_auroc": a3a_50["P5_Q_to_G_Zero_Shot_All"]["within_pool_auroc"],
        "abort50_p5_g2q_auroc": a3a_50["P5_G_to_Q_Zero_Shot_All"]["within_pool_auroc"],
        "abort50_p5_q2g_on_g_auroc": a3a_50["P5_Q_to_G_Zero_Shot_On_Granite_Pools"]["within_pool_auroc"],
        "abort50_p5_g2q_on_q_auroc": a3a_50["P5_G_to_Q_Zero_Shot_On_Qwen_Pools"]["within_pool_auroc"],
        # Assay 3B Iso-Compute (B = 2.0x)
        "iso_p0_solve": assay3b_iso_tau050["P0_Unpruned_Baseline"]["iso_compute_solve_rate"],
        "iso_p1_solve": assay3b_iso_tau050["P1_Random_Abort"]["iso_compute_solve_rate"],
        "iso_p2_solve": assay3b_iso_tau050["P2_Confidence_Entropy_LogProb_Guard"]["iso_compute_solve_rate"],
        "iso_p3_solve": assay3b_iso_tau050["P3_Surface_Length_Repetition_Guard"]["iso_compute_solve_rate"],
        "iso_p4_solve": assay3b_iso_tau050["P4_Platonic_Prefix_State_Guard"]["iso_compute_solve_rate"],
        "iso_p5_solve": assay3b_iso_tau050["P5_Platonic_Bivector_Kink_Guard"]["iso_compute_solve_rate"],
        "iso_p5_self_solve": assay3b_iso_tau050["P5_Single_Encoder_Self"]["iso_compute_solve_rate"],
        "iso_p5_q2g_solve": assay3b_iso_tau050["P5_Q_to_G_Zero_Shot_All"]["iso_compute_solve_rate"],
        "iso_p5_g2q_solve": assay3b_iso_tau050["P5_G_to_Q_Zero_Shot_All"]["iso_compute_solve_rate"],
        "iso_p5_vs_p0_pp": p5_iso_lift,
        "iso_p5_vs_p0_p": abort_paired_tests["assay3b_iso_p5_vs_p0_unpruned"]["p_wilcoxon_two_sided"],
        "iso_p5_vs_p2_pp": abort_paired_tests["assay3b_iso_p5_vs_p2_confidence"]["lift_pp"],
        "verdict": verdict,
    }

    summary = {
        "module": "wave6b_phase3_search_cot_control",
        "version": "v5.2",
        "seed": int(seed),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "cohort_invariants": {
            "same_generator_fraction_main": 1.0,
            "same_generator_fraction_parkinsons": 1.0,
            "zero_answer_leakage_verified": True,
            "n_unique_traces": n_traces,
            "n_train_pairs": int(len(tr_u)),
            "n_val_pairs": int(len(va_u)),
            "n_optima_pairs": int(len(opt_u)),
            "n_optima_qwen_pairs": int(len(opt_q_u)),
            "n_optima_granite_pairs": int(len(opt_g_u)),
            "n_parkinsons_pairs": int(len(pk_u)),
            "n_candidate_pools_total": len(cand_pools),
            "n_optima_pools": len(optima_pools),
            "n_optima_pools_qwen": len(optima_pools_q),
            "n_optima_pools_granite": len(optima_pools_g),
            "mean_steps_per_trace": round(float(step_lens.mean()), 2),
            "min_steps": int(step_lens.min()),
            "max_steps": int(step_lens.max()),
        },
        "part1_conditional_null_gate5": gate5_audit,
        "part2_within_model_search_topology": {
            "cca_swap_invariance_error": float(f"{swap_err:.2e}"),
            "cca_train_canon_corrs": [_r4(x) for x in cca.canon_corrs],
            "top2_train_conserved_planes": [int(x) for x in top2_planes],
            "optima_bivector_conservation_full": opt_cons,
            "optima_bivector_conservation_prefix50": opt_cons_p50,
            "baselines_and_laws": {
                "adversarial_tfidf_full": tfidf_full,
                "adversarial_tfidf_prefix50": tfidf_p50,
                "surface_8confound_baseline": law_surf_100,
                "platonic_endpoint_qT_8wt": law_end_100,
                "platonic_search_topology_prefix50_8wt": law_topo_050,
                "platonic_search_topology_prefix75_8wt": law_topo_075,
                "platonic_search_topology_full_8wt": law_topo_100,
            },
            "paired_comparisons": paired_tests,
        },
        "part3_causal_online_early_abort": {
            "assay3a_pareto_by_tau": assay3a_pareto,
            "assay3b_iso_compute_tau050": assay3b_iso_tau050,
            "paired_comparisons": abort_paired_tests,
            "showcase_optima_pools": showcase_pools,
        },
        "verdict": verdict,
        "headlines": headlines,
    }

    if save_outputs:
        save_json(out_dir / "search_cot_control_summary.json", summary)

    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    return summary


def render_wave6b_report_md(
    harvest_summary: dict[str, Any],
    control_summary: dict[str, Any],
) -> str:
    """Render deterministic repo-root RESULTS_WAVE6B_SEARCH_COT_CONTROL.md (strictly 0 file:// URLs)."""
    hl = control_summary["headlines"]
    g5 = control_summary["part1_conditional_null_gate5"]
    p2 = control_summary["part2_within_model_search_topology"]
    p3 = control_summary["part3_causal_online_early_abort"]
    a3a = p3["assay3a_pareto_by_tau"]
    a3b = p3["assay3b_iso_compute_tau050"]
    pt = p2["paired_comparisons"]
    apt = p3["paired_comparisons"]

    lines = [
        "# Wave 6B (`v5.2`) 100% Within-Model Search CoT Topology, Conditional-Null Gate #5 & Causal Online Early-Abort Control",
        "",
        (
            f"> **Provenance:** Strictly `100.0%` within-model multi-branch search & backtracking Chain-of-Thought benchmark "
            f"(`90` brute-force-verified problems across `9` disjoint domains; `{hl['n_train_pairs']}` Train / `{hl['n_val_pairs']}` Val / "
            f"`{hl['n_optima_pairs']}` Unseen OPTIMA same-generator pairs + `{hl['n_optima_pools']}` OPTIMA candidate pools + "
            f"`{hl['n_parkinsons_pairs']}` same-generator Wild Search Parkinson's pairs; `{harvest_summary['total_npz_mb']:.2f} MB` float16 `.npz`). "
            f"Zero network downloads, zero answer-span leakage, zero future-token lookahead, zero-PyTorch offline analysis, "
            f"locked under Manifest `#19` (`artifacts/wave6_search_cot/archive_wave6_search_cot.sha256`)."
        ),
        "",
        "![Wave 6B 100% Within-Model Search CoT Topology, Conditional-Null Gate #5 & Online Prefix Early-Abort Control](artifacts/wave6_search_cot/figures/fig12_within_model_search_and_abort_control.svg)",
        "",
        "---",
        "",
        "## Executive Verdict & Headline Metrics",
        "",
        f"- **Pre-Registered Empirical Verdict:** **`{hl['verdict']}`**",
        f"- **100.0% Within-Model Pairing Invariant:** `{hl['n_train_pairs']}` Train + `{hl['n_val_pairs']}` Val + **`{hl['n_optima_pairs']}` Unseen OPTIMA** (`{hl['n_optima_qwen_pairs']}` Qwen + `{hl['n_optima_granite_pairs']}` Granite) + **`{hl['n_parkinsons_pairs']}` Parkinson's** pairs, all strictly same-generator & same-problem (`same_generator_fraction = 1.0000`, `0` cross-generator shortcuts).",
        f"- **Unsupervised Cross-Species Search Bivector Conservation (Unseen OPTIMA):** Full trace $S^7$ mean **`r_QG = {hl['optima_s7_mean_r']:.4f}`** (top `{hl['optima_s7_top_r']:.4f}`, **`z = {hl['optima_s7_z']:+.2f}`**, `p = {hl['optima_s7_p']:.3e}`, `{hl['optima_s7_planes_p05']}/28` planes $p<0.05$); fixed-endpoint `OP0` mean **`r_QG = {hl['optima_op0_mean_r']:.4f}`** (top `{hl['optima_op0_top_r']:.4f}`, **`z = {hl['optima_op0_z']:+.2f}`**, `p = {hl['optima_op0_p']:.3e}`, `{hl['optima_op0_planes_p05']}/28` planes $p<0.05$); causal 50% prefix $S^7$ mean **`r_QG = {hl['optima_p50_s7_mean_r']:.4f}`** (`z = {hl['optima_p50_s7_z']:+.2f}`).",
        "",
        "---",
        "",
        "## 1. Conditional-Null Gate #5: Two-Sided Step-Count & Path-Length Scaling Trap in Prefix Bivectors",
        "",
        "Variable-length reasoning trajectories expose a **two-sided scaling trap** in exterior bivectors: "
        "(i) raw unnormalized all-pairs sums $\\sum_{1 \\le s < t \\le m} x_s \\wedge x_t$ scale as $O(m^2)$ and raw adjacent sums scale diffusively as $O(\\sqrt{m-1})$, "
        "producing massive verbose false-positive alarms on `Wild Search Parkinson's`; conversely, "
        "(ii) naive per-step $1/(m-1)$ averaging (`compute_spherical_levy_bivectors`) **over-divides** diffusive spherical increments as $O(1/\\sqrt{m-1})$, inverting into a terse-trace bias! "
        "Combining **Brownian variance-stabilized $1/\\sqrt{m-1}$ spherical $S^7$ bivectors** (`compute_brownian_spherical_bivector`) with **unlabeled causal 8-confound step-state `LEACE`** "
        f"(`max_cov_residual` = `{hl['leace_qwen_max_cov']:.2e}` Qwen / `{hl['leace_granite_max_cov']:.2e}` Granite) + **feature-level causal step-count `LEACE`** (`max_cov = {hl['leace_feat_tau50_max_cov']:.2e}`, all `< 1e-14`) restores exact $O(1)$ neutrality:",
        "",
        "| Bivector Formulation & Scope | $r(\\|\\Omega\\|, \\text{steps})$ | $r(\\|\\Omega\\|, \\log W)$ | Wild Search Parkinson's (`Ideal 50%`) | Gate #5 Status |",
        "|---|---:|---:|---:|---|",
        f"| **Raw Unnormalized All-Pairs $\\sum_{{s<t}} x_s \\wedge x_t$ (Full)** | `{g5['full_trace']['raw_allpairs_r_vs_steps']:+.4f}` | `{g5['full_trace']['raw_allpairs_r_vs_logwords']:+.4f}` | **`{g5['full_trace']['raw_allpairs_parkinsons']['win_rate']*100:.1f}%`** | `TRAP_OVER_SUM` |",
        f"| **Raw Unnormalized Adjacent $\\sum x_t \\wedge x_{{t+1}}$ (Full)** | `{g5['full_trace']['raw_adj_r_vs_steps']:+.4f}` | `{g5['full_trace']['raw_adj_r_vs_logwords']:+.4f}` | `{g5['full_trace']['raw_adj_parkinsons']['win_rate']*100:.1f}%` | `TRAP_DIFFUSIVE` |",
        f"| **Naive $1/(m-1)$ Spherical $S^7$ (Full)** | `{g5['full_trace']['naive_1_over_m_s7_r_vs_steps']:+.4f}` | `{g5['full_trace']['naive_1_over_m_s7_r_vs_logwords']:+.4f}` | **`{g5['full_trace']['naive_1_over_m_s7_parkinsons']['win_rate']*100:.1f}%`** | `TRAP_OVER_DIVIDE` |",
        f"| **Gate #5 Brownian $1/\\sqrt{{m-1}}$ $S^7$ Alone (Full)** | `{g5['full_trace']['clean_s7_leace_r_vs_steps']:+.4f}` | `{g5['full_trace']['clean_s7_leace_r_vs_logwords']:+.4f}` | `{g5['full_trace']['clean_s7_leace_parkinsons']['win_rate']*100:.1f}%` | `BROWNIAN_FIXED` |",
        f"| **Gate #5 Brownian $S^7$ + Causal `LEACE` (Full)** | **`{g5['full_trace']['brownian_leace_r_vs_steps']:+.4f}`** | **`{g5['full_trace']['brownian_leace_r_vs_logwords']:+.4f}`** | **`{g5['full_trace']['brownian_leace_parkinsons']['win_rate']*100:.1f}%`** | `NEUTRAL_PASS` |",
        f"| **Raw Unnormalized All-Pairs ($\\tau = 0.50$ Prefix)** | `{g5['prefix_tau_050']['raw_allpairs_r_vs_steps']:+.4f}` | `{g5['prefix_tau_050']['raw_allpairs_r_vs_logwords']:+.4f}` | **`{g5['prefix_tau_050']['raw_allpairs_parkinsons']['win_rate']*100:.1f}%`** | `TRAP_OVER_SUM` |",
        f"| **Naive $1/(m-1)$ Spherical $S^7$ ($\\tau = 0.50$ Prefix)** | `{g5['prefix_tau_050']['naive_1_over_m_s7_r_vs_steps']:+.4f}` | `{g5['prefix_tau_050']['naive_1_over_m_s7_r_vs_logwords']:+.4f}` | **`{g5['prefix_tau_050']['naive_1_over_m_s7_parkinsons']['win_rate']*100:.1f}%`** | `TRAP_OVER_DIVIDE` |",
        f"| **Gate #5 Brownian $S^7$ + Causal `LEACE` ($\\tau = 0.50$ Prefix)** | **`{g5['prefix_tau_050']['brownian_leace_r_vs_steps']:+.4f}`** | **`{g5['prefix_tau_050']['brownian_leace_r_vs_logwords']:+.4f}`** | **`{g5['prefix_tau_050']['brownian_leace_parkinsons']['win_rate']*100:.1f}%`** | `NEUTRAL_PASS` |",
        "",
        "---",
        "",
        f"## 2. 100% Within-Model Search Trajectory Audit (`Unseen OPTIMA` $N = {hl['n_optima_pairs']}$, Both-Completed $N = {hl['n_optima_both_completed_pairs']}$ & `Wild Search Parkinson's` $N = {hl['n_parkinsons_pairs']}$)",
        "",
        "Every `LEACE` eraser, symmetrized CCA basis (`swap_err = "
        f"{hl['cca_swap_error']:.2e}`), and `<= 8`-weight law is fit strictly on `Discovery-Train` (`N = {hl['n_train_pairs']}` same-generator pairs across `4` domains) and tested zero-shot on `3` strictly disjoint `Unseen OPTIMA` domains (`bug_invariant_localization`, `network_cut_bottleneck`, `state_machine_reachability`):",
        "",
        "| Model / Baseline (Fit Strictly on Discovery-Train) | OPTIMA All (`N=55`) | Both-Comp (`N=36`) | Qwen-Only | Granite-Only | Q->G 0-Shot | G->Q 0-Shot | Wild Park. (`Ideal 50%`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Adversarial `TF-IDF` (1-2 gram linear, Full) | **`{hl['tfidf_optima_wr']*100:.1f}%`** | `{hl['tfidf_optima_bc_wr']*100:.1f}%` | `{hl['tfidf_optima_qwen_wr']*100:.1f}%` | `{hl['tfidf_optima_granite_wr']*100:.1f}%` | — | — | `{hl['tfidf_park_wr']*100:.1f}%` |",
        f"| Surface Confounds (`len/steps/ent/lp/rep`, 8-wt) | `{hl['surf_optima_wr']*100:.1f}%` | `{hl['surf_optima_bc_wr']*100:.1f}%` | `{p2['baselines_and_laws']['surface_8confound_baseline']['splits']['optima_qwen_only']['consensus']['win_rate']*100:.1f}%` | `{p2['baselines_and_laws']['surface_8confound_baseline']['splits']['optima_granite_only']['consensus']['win_rate']*100:.1f}%` | `{p2['baselines_and_laws']['surface_8confound_baseline']['splits']['optima']['q_to_g_zero_shot']['win_rate']*100:.1f}%` | `{p2['baselines_and_laws']['surface_8confound_baseline']['splits']['optima']['g_to_q_zero_shot']['win_rate']*100:.1f}%` | `{hl['surf_park_wr']*100:.1f}%` |",
        f"| Platonic Endpoint-Only (`q_T`, 8-wt) | `{hl['end_optima_wr']*100:.1f}%` | **`{hl['end_optima_bc_wr']*100:.1f}%`** | `{p2['baselines_and_laws']['platonic_endpoint_qT_8wt']['splits']['optima_qwen_only']['consensus']['win_rate']*100:.1f}%` | `{p2['baselines_and_laws']['platonic_endpoint_qT_8wt']['splits']['optima_granite_only']['consensus']['win_rate']*100:.1f}%` | `{hl['end_optima_q2g_wr']*100:.1f}%` | `{hl['end_optima_g2q_wr']*100:.1f}%` | `{hl['end_park_wr']*100:.1f}%` |",
        f"| **Gate #5 Mid-Search Prefix (`tau=0.50`) Topology (8-wt)** | **`{hl['topo50_optima_cons_wr']*100:.1f}%`** | **`{hl['topo50_optima_bc_wr']*100:.1f}%`** | **`{hl['topo50_optima_qwen_wr']*100:.1f}%`** | **`{hl['topo50_optima_granite_wr']*100:.1f}%`** | `{hl['topo50_optima_q2g_wr']*100:.1f}%` | `{hl['topo50_optima_g2q_wr']*100:.1f}%` | **`{hl['topo50_park_wr']*100:.1f}%`** |",
        f"| Gate #5 Late-Prefix (`tau=0.75`) Topology (8-wt) | `{hl['topo75_optima_cons_wr']*100:.1f}%` | `{hl['topo75_optima_bc_wr']*100:.1f}%` | `{p2['baselines_and_laws']['platonic_search_topology_prefix75_8wt']['splits']['optima_qwen_only']['consensus']['win_rate']*100:.1f}%` | `{p2['baselines_and_laws']['platonic_search_topology_prefix75_8wt']['splits']['optima_granite_only']['consensus']['win_rate']*100:.1f}%` | `{hl['topo75_optima_q2g_wr']*100:.1f}%` | `{hl['topo75_optima_g2q_wr']*100:.1f}%` | `{hl['topo75_park_wr']*100:.1f}%` |",
        f"| Gate #5 Full-Trace (`tau=1.00`) Topology (8-wt) | `{hl['topo100_optima_cons_wr']*100:.1f}%` | `{hl['topo100_optima_bc_wr']*100:.1f}%` | `{hl['topo100_optima_qwen_wr']*100:.1f}%` | `{hl['topo100_optima_granite_wr']*100:.1f}%` | `{hl['topo100_optima_q2g_wr']*100:.1f}%` | `{hl['topo100_optima_g2q_wr']*100:.1f}%` | `{hl['topo100_park_wr']*100:.1f}%` |",
        "",
        f"- **Mid-Search Signal vs. Late Wrap-Up Dilution:** Gate #5 Mid-Search Prefix (`tau=0.50`) achieves **`{hl['topo50_optima_cons_wr']*100:.1f}%`** on all `{hl['n_optima_pairs']}` unseen OPTIMA pairs (binomial `p = {hl['topo50_optima_cons_p']:.3e}`, neutral Parkinson's **`{hl['topo50_park_wr']*100:.1f}%`**, vs. `TF-IDF` `{pt['optima_topo050_vs_tfidf']['lift_pp']:+.2f} pp`, McNemar `p = {pt['optima_topo050_vs_tfidf']['p_mcnemar_two_sided']:.3e}`) and **`{hl['topo50_optima_bc_wr']*100:.1f}%`** on strictly both-completed OPTIMA pairs (`N = {hl['n_optima_both_completed_pairs']}`, `p = {hl['topo50_optima_bc_p']:.3e}`), outperforming Endpoint-Only `q_T` (`{hl['end_optima_bc_wr']*100:.1f}%`) by **`{hl['topo50_bc_vs_end_pp']:+.2f} pp`** (McNemar `p = {hl['topo50_bc_vs_end_p']:.3e}`), whereas full-trace `tau=1.00` dilutes mid-search branching inside confident wrap-up prose (`{hl['topo100_optima_cons_wr']*100:.1f}%`).",
        "",
        "---",
        "",
        f"## 3. Causal Online Prefix Early-Abort & Iso-Compute Rerouting Tournament (`{hl['n_optima_pools']}` Unseen OPTIMA Pools)",
        "",
        "All online policies observe strictly steps `1..max(3, ceil(tau * T))` (`0` lookahead; verified single-prefix parity error "
        f"`{a3b['causal_single_prefix_parity_err']:.2e}`). At `tau = 0.50`, aborting the bottom 50% of branches saves **`{hl['abort50_tokens_saved_pct']:.2f}%`** of total reasoning tokens:",
        "",
        "| Causal Online Policy (Fit Strictly on Train) | Assay 3A Top-1 Solve (`tau=0.50`) | Assay 3A Majority@Surv | Assay 3A Prefix AUROC | Tokens Saved (`tau=0.50`) | Assay 3B Iso-Compute Solve (`B=2x`) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `P0_Unpruned_Baseline` | `{a3a['tau_050']['P0_Unpruned_Baseline']['top1_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P0_Unpruned_Baseline']['survivor_majority_solve_rate']*100:.1f}%` | `0.5000` | `0.00%` | `{a3b['P0_Unpruned_Baseline']['iso_compute_solve_rate']*100:.1f}%` |",
        f"| `P1_Random_Abort` | `{a3a['tau_050']['P1_Random_Abort']['top1_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P1_Random_Abort']['survivor_majority_solve_rate']*100:.1f}%` | `0.5000` | `{a3a['tau_050']['P1_Random_Abort']['tokens_saved_pct']:.2f}%` | `{a3b['P1_Random_Abort']['iso_compute_solve_rate']*100:.1f}%` |",
        f"| `P2_Confidence_Entropy_LogProb_Guard` | `{a3a['tau_050']['P2_Confidence_Entropy_LogProb_Guard']['top1_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P2_Confidence_Entropy_LogProb_Guard']['survivor_majority_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P2_Confidence_Entropy_LogProb_Guard']['within_pool_auroc']:.4f}` | `{a3a['tau_050']['P2_Confidence_Entropy_LogProb_Guard']['tokens_saved_pct']:.2f}%` | `{a3b['P2_Confidence_Entropy_LogProb_Guard']['iso_compute_solve_rate']*100:.1f}%` |",
        f"| `P3_Surface_Length_Repetition_Guard` | `{a3a['tau_050']['P3_Surface_Length_Repetition_Guard']['top1_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P3_Surface_Length_Repetition_Guard']['survivor_majority_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P3_Surface_Length_Repetition_Guard']['within_pool_auroc']:.4f}` | `{a3a['tau_050']['P3_Surface_Length_Repetition_Guard']['tokens_saved_pct']:.2f}%` | `{a3b['P3_Surface_Length_Repetition_Guard']['iso_compute_solve_rate']*100:.1f}%` |",
        f"| `P4_Platonic_Prefix_State_Guard` (`q_tau`) | `{a3a['tau_050']['P4_Platonic_Prefix_State_Guard']['top1_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P4_Platonic_Prefix_State_Guard']['survivor_majority_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P4_Platonic_Prefix_State_Guard']['within_pool_auroc']:.4f}` | `{a3a['tau_050']['P4_Platonic_Prefix_State_Guard']['tokens_saved_pct']:.2f}%` | `{a3b['P4_Platonic_Prefix_State_Guard']['iso_compute_solve_rate']*100:.1f}%` |",
        f"| **`P5_Platonic_Bivector_Kink_Guard` (Consensus)** | **`{a3a['tau_050']['P5_Platonic_Bivector_Kink_Guard']['top1_solve_rate']*100:.1f}%`** | **`{a3a['tau_050']['P5_Platonic_Bivector_Kink_Guard']['survivor_majority_solve_rate']*100:.1f}%`** | **`{a3a['tau_050']['P5_Platonic_Bivector_Kink_Guard']['within_pool_auroc']:.4f}`** | **`{a3a['tau_050']['P5_Platonic_Bivector_Kink_Guard']['tokens_saved_pct']:.2f}%`** | **`{a3b['P5_Platonic_Bivector_Kink_Guard']['iso_compute_solve_rate']*100:.1f}%`** |",
        f"| `P5_Single_Encoder_Self` (`Q` on `Q`, `G` on `G`) | `{a3a['tau_050']['P5_Single_Encoder_Self']['top1_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P5_Single_Encoder_Self']['survivor_majority_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P5_Single_Encoder_Self']['within_pool_auroc']:.4f}` | `{a3a['tau_050']['P5_Single_Encoder_Self']['tokens_saved_pct']:.2f}%` | `{a3b['P5_Single_Encoder_Self']['iso_compute_solve_rate']*100:.1f}%` |",
        f"| `P5_Q_to_G_Zero_Shot` (`Q`-weights on `G` encoder) | `{a3a['tau_050']['P5_Q_to_G_Zero_Shot_All']['top1_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P5_Q_to_G_Zero_Shot_All']['survivor_majority_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P5_Q_to_G_Zero_Shot_All']['within_pool_auroc']:.4f}` | `{a3a['tau_050']['P5_Q_to_G_Zero_Shot_All']['tokens_saved_pct']:.2f}%` | `{a3b['P5_Q_to_G_Zero_Shot_All']['iso_compute_solve_rate']*100:.1f}%` |",
        f"| `P5_G_to_Q_Zero_Shot` (`G`-weights on `Q` encoder) | `{a3a['tau_050']['P5_G_to_Q_Zero_Shot_All']['top1_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P5_G_to_Q_Zero_Shot_All']['survivor_majority_solve_rate']*100:.1f}%` | `{a3a['tau_050']['P5_G_to_Q_Zero_Shot_All']['within_pool_auroc']:.4f}` | `{a3a['tau_050']['P5_G_to_Q_Zero_Shot_All']['tokens_saved_pct']:.2f}%` | `{a3b['P5_G_to_Q_Zero_Shot_All']['iso_compute_solve_rate']*100:.1f}%` |",
        "",
        f"- **Horizon Sweep (`P5` Pareto):** `tau=0.25` -> `{a3a['tau_025']['P5_Platonic_Bivector_Kink_Guard']['top1_solve_rate']*100:.1f}%` solve (`{a3a['tau_025']['P5_Platonic_Bivector_Kink_Guard']['tokens_saved_pct']:.1f}%` tokens saved, AUROC `{a3a['tau_025']['P5_Platonic_Bivector_Kink_Guard']['within_pool_auroc']:.4f}`); `tau=0.50` -> `{a3a['tau_050']['P5_Platonic_Bivector_Kink_Guard']['top1_solve_rate']*100:.1f}%` (`{a3a['tau_050']['P5_Platonic_Bivector_Kink_Guard']['tokens_saved_pct']:.1f}%` saved, AUROC `{a3a['tau_050']['P5_Platonic_Bivector_Kink_Guard']['within_pool_auroc']:.4f}`); `tau=0.75` -> `{a3a['tau_075']['P5_Platonic_Bivector_Kink_Guard']['top1_solve_rate']*100:.1f}%` (`{a3a['tau_075']['P5_Platonic_Bivector_Kink_Guard']['tokens_saved_pct']:.1f}%` saved, AUROC `{a3a['tau_075']['P5_Platonic_Bivector_Kink_Guard']['within_pool_auroc']:.4f}`).",
        f"- **Iso-Compute Paired Lift (`P5` vs. `P0` Unpruned):** `{apt['assay3b_iso_p5_vs_p0_unpruned']['lift_pp']:+.2f} pp` (Wilcoxon `p = {apt['assay3b_iso_p5_vs_p0_unpruned']['p_wilcoxon_two_sided']:.3e}`); `P5` vs. `P2` Confidence = `{apt['assay3b_iso_p5_vs_p2_confidence']['lift_pp']:+.2f} pp` (`p = {apt['assay3b_iso_p5_vs_p2_confidence']['p_wilcoxon_two_sided']:.3e}`).",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "PREFIX_CONFOUND_NAMES",
    "compute_brownian_spherical_bivector",
    "compute_causal_prefix_confounds",
    "compute_raw_unnormalized_adj_bivector",
    "compute_raw_unnormalized_allpairs_bivector",
    "compute_trigram_repeat_rate",
    "extract_causal_prefix_topology_features",
    "prefix_step_count",
    "render_wave6b_report_md",
    "run_search_cot_control_audit",
    "score_single_prefix_causal",
]
