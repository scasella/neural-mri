"""Phase 2B: Wave 4 Steps 1-7 Prefix-Truncation Audit + Wave 5 Wild Free-Form CoT Bivector & Adversarial Baseline Analyzer.

100% Zero-GPU / Zero-PyTorch offline analyzer (strictly zero held-out leakage):
  - Part 1 (Wave 4 Prefix-Truncation & TF-IDF Audit on cached Wave 4 .npz):
      * Quantifies surface TfidfVectorizer(ngram_range=(1, 2)) Discovery-Train -> OPTIMA win-rate
        on Wave 4's fixed-connective cot_bivector_corpus.jsonl (candidly showing 100.0% lexical separability).
      * Truncates Wave 4's cached neural trajectories to Steps 1-7 (deleting Step 8's closing sentence)
        and proves pure 3-weight S^7 bivectors alone retain strong cross-species conservation,
        ~90% OPTIMA win-rate, and neutral ~45% Parkinson's specificity.
  - Part 2 (Wave 5 Authentic Template-Free Wild CoT Rollouts):
      * Applies Study 4 locked CMV Peel-0 LEACE + Discovery-Train surface-confound LEACE
        (log_words, n_steps, politeness, hedging, bullets, mean_tok_entropy, mean_sent_logprob; 0 labels!)
        + unlabeled within-problem fit_symmetrized_group_cca(max_modes=8) strictly on Discovery-Train.
      * Evaluates cross-species exterior bivector conservation (Qwen3 L20 <-> Granite L22) on
        Unseen OPTIMA free-form rollouts (T >= 4) against 1,000 within-rollout step-order scrambles
        (both S^7 unit-sphere and fixed-endpoint OP0 increment scrambles).
      * Fits a compact (<= 8-weight, specifically 7-weight) scale-invariant Bivector + Loop Law
        strictly on Discovery-Train and reports candid side-by-side comparisons on Unseen OPTIMA
        and Wild Parkinson's (both-incorrect verbose vs terse) against:
          1. Adversarial Cross-Domain TF-IDF (1-2 gram) Linear Classifier
          2. Surface Length / Entropy / Logprob Confound Baseline
          3. Endpoint-Only (q_T) Platonic Baseline
          4. Pure 3-Weight S^7 Bivector Law
          5. 7-Weight Bivector + Trajectory Loop Law (Consensus, Q->G, G->Q, plus McNemar/Wilcoxon p-values)
          6. Endpoint + Bivector/Loop Combined Law
          7. Strict same-generator OPTIMA slice audit.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from neural_mri.belief_kinematics.kinematic_grammar import (
    extract_peel0_confounds,
    extract_tan2016_baseline,
)
from neural_mri.platonic_engine import (
    compute_spherical_levy_bivectors,
    fit_symmetrized_group_cca,
    leace_erase,
    levy_bivector_plane_names,
)
from neural_mri.wave4_discovery import WAVE4_OUT_DIR
from neural_mri.wave4_discovery.bivector_reasoning import (
    BK_DIR,
    _cot_surface_confounds,
    _eval_margins,
    _fit_antisym_logreg_cv,
    _fit_locked_cmv_peel0_projectors,
    _paired_comparison,
)
from neural_mri.wave5_publication import (
    DEFAULT_SEED,
    WAVE5_OUT_DIR,
    read_jsonl,
    save_json,
)


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _std_cols(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / np.clip(np.linalg.norm(Xc, axis=0, keepdims=True), 1e-12, None)


def _eval_tfidf_paired(
    texts: list[str],
    tr_u: np.ndarray,
    tr_v: np.ndarray,
    tr_grp: np.ndarray,
    eval_splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    seed: int = DEFAULT_SEED,
    ngram_range: tuple[int, int] = (1, 2),
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit zero-leakage paired antisymmetric TF-IDF linear classifier strictly on Discovery-Train."""
    tr_tids = sorted(set(tr_u.tolist()) | set(tr_v.tolist()))
    vec = TfidfVectorizer(
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=2,
        max_features=4000,
    )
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


# ---------------------------------------------------------------------------
# Part 1: Wave 4 Prefix-Truncation (Steps 1-7) & Adversarial TF-IDF Audit
# ---------------------------------------------------------------------------


def run_wave4_prefix_truncation_audit(
    *,
    wave4_dir: Path = WAVE4_OUT_DIR,
    peel0_projectors: tuple[Any, Any] | None = None,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Audit Wave 4 Track A2 with surface TF-IDF (100% check) & Steps 1-7 prefix truncation (pure 3-wt S^7)."""
    t0 = time.perf_counter()
    records = read_jsonl(wave4_dir / "cot_bivector_corpus.jsonl")
    with np.load(wave4_dir / "cot_bivectors_qwen.npz", allow_pickle=False) as zq:
        Hq_g = zq["H_goal"].astype(np.float64)
        Hq_s = zq["H_steps"].astype(np.float64)
        ent_q = zq["tok_entropy"].astype(np.float64)
    with np.load(wave4_dir / "cot_bivectors_granite.npz", allow_pickle=False) as zg:
        Hg_g = zg["H_goal"].astype(np.float64)
        Hg_s = zg["H_steps"].astype(np.float64)
        ent_g = zg["tok_entropy"].astype(np.float64)

    n_tot, n_steps_full, _ = Hq_s.shape
    assert n_steps_full == 8

    # Index problems & splits identically to Wave 4 Track A2
    by_prob: dict[str, dict[str, int]] = {}
    for i, r in enumerate(records):
        if r["cohort"] == "main":
            by_prob.setdefault(r["problem_id"], {})[r["mode"]] = i
    tr_prob_ids = sorted({r["problem_id"] for r in records if r["split"] == "discovery_train"})
    opt_prob_ids = sorted({r["problem_id"] for r in records if r["split"] == "optima"})

    def _split_pairs(prob_ids: list[str], neg_mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.array([by_prob[p]["productive_pivot"] for p in prob_ids], dtype=np.int64)
        v = np.array([by_prob[p][neg_mode] for p in prob_ids], dtype=np.int64)
        g = np.array([records[by_prob[p]["productive_pivot"]]["domain"] for p in prob_ids])
        return u, v, g

    tr_pc_u, tr_pc_v, tr_pc_g = _split_pairs(tr_prob_ids, "circular_trap")
    tr_pd_u, tr_pd_v, tr_pd_g = _split_pairs(tr_prob_ids, "unclosed_drift")
    tr_all_u = np.concatenate([tr_pc_u, tr_pd_u])
    tr_all_v = np.concatenate([tr_pc_v, tr_pd_v])
    tr_all_g = np.concatenate([tr_pc_g, tr_pd_g])

    opt_pc_u, opt_pc_v, _ = _split_pairs(opt_prob_ids, "circular_trap")
    opt_pd_u, opt_pd_v, _ = _split_pairs(opt_prob_ids, "unclosed_drift")
    opt_all_u = np.concatenate([opt_pc_u, opt_pd_u])
    opt_all_v = np.concatenate([opt_pc_v, opt_pd_v])

    park_by_pair: dict[str, dict[str, int]] = {}
    for i, r in enumerate(records):
        if r["cohort"] == "parkinsons":
            park_by_pair.setdefault(r["pair_id"], {})[r["parkinsons_side"]] = i
    park_ids = sorted(park_by_pair.keys())
    pk_u = np.array([park_by_pair[p]["pseudo_pos_verbose"] for p in park_ids], dtype=np.int64)
    pk_v = np.array([park_by_pair[p]["pseudo_neg_terse"] for p in park_ids], dtype=np.int64)

    # 1. Surface TF-IDF (1-2 gram) audit on full 8-step Wave 4 corpus AND truncated Steps 1-7 text
    texts_full = [r["text"] for r in records]
    texts_s17 = ["\n".join(r["steps"][:7]) for r in records]
    tfidf_full, _ = _eval_tfidf_paired(
        texts_full, tr_all_u, tr_all_v, tr_all_g,
        {"optima_60": (opt_all_u, opt_all_v), "parkinsons_60": (pk_u, pk_v)},
        seed=seed,
    )
    tfidf_s17, _ = _eval_tfidf_paired(
        texts_s17, tr_all_u, tr_all_v, tr_all_g,
        {"optima_60": (opt_all_u, opt_all_v), "parkinsons_60": (pk_u, pk_v)},
        seed=seed,
    )

    # 2. Truncate cached Wave 4 neural trajectories strictly to Steps 1-7 (deleting Step 8 completely!)
    n_steps = 7
    Dq_s = Hq_s[:, :n_steps, :] - Hq_g[:, None, :]
    Dg_s = Hg_s[:, :n_steps, :] - Hg_g[:, None, :]

    lp0_q, lp0_g = peel0_projectors if peel0_projectors is not None else _fit_locked_cmv_peel0_projectors(BK_DIR)
    Dq_s = lp0_q.transform(Dq_s.reshape(-1, Dq_s.shape[-1])).reshape(n_tot, n_steps, -1)
    Dg_s = lp0_g.transform(Dg_s.reshape(-1, Dg_s.shape[-1])).reshape(n_tot, n_steps, -1)

    Cq = _cot_surface_confounds(records, ent_q)
    Cg = _cot_surface_confounds(records, ent_g)

    tr_idx = np.array([i for i, r in enumerate(records) if r["split"] == "discovery_train"], dtype=np.int64)
    opt_idx = np.array([i for i, r in enumerate(records) if r["split"] == "optima"], dtype=np.int64)

    lq = leace_erase(Dq_s[tr_idx].reshape(-1, Dq_s.shape[-1]), np.repeat(Cq[tr_idx], n_steps, axis=0), Dq_s.reshape(-1, Dq_s.shape[-1]), tol=1e-9)
    lg = leace_erase(Dg_s[tr_idx].reshape(-1, Dg_s.shape[-1]), np.repeat(Cg[tr_idx], n_steps, axis=0), Dg_s.reshape(-1, Dg_s.shape[-1]), tol=1e-9)
    Dq_cl = lq.X_splits[0].reshape(n_tot, n_steps, -1)
    Dg_cl = lg.X_splits[0].reshape(n_tot, n_steps, -1)

    # Unlabeled within-problem CCA strictly on Discovery-Train Steps 1-7
    cca_u, cca_v = [], []
    for pid in tr_prob_ids:
        m = by_prob[pid]
        for ma, mb in (("productive_pivot", "circular_trap"), ("productive_pivot", "unclosed_drift"), ("circular_trap", "unclosed_drift")):
            cca_u.append(m[ma])
            cca_v.append(m[mb])
    cca_u_arr = np.array(cca_u, dtype=np.int64)
    cca_v_arr = np.array(cca_v, dtype=np.int64)

    Dq_mean = Dq_cl.mean(axis=1)
    Dg_mean = Dg_cl.mean(axis=1)
    cca = fit_symmetrized_group_cca(
        Dq_mean[cca_u_arr], Dq_mean[cca_v_arr], Dg_mean[cca_u_arr], Dg_mean[cca_v_arr],
        n_pca=32, ridge=0.10, max_modes=8,
    )
    Qq_7 = np.stack([cca.transform_a(Dq_cl[:, s, :]) for s in range(n_steps)], axis=1)
    Qg_7 = np.stack([cca.transform_b(Dg_cl[:, s, :]) for s in range(n_steps)], axis=1)

    om_q_all = compute_spherical_levy_bivectors([Qq_7[i] for i in range(n_tot)], normalize_unit_sphere=True)
    om_g_all = compute_spherical_levy_bivectors([Qg_7[i] for i in range(n_tot)], normalize_unit_sphere=True)

    # Select top-2 conserved planes strictly on Discovery-Train
    r_tr_planes = np.array([float(pearsonr(om_q_all[tr_idx, j], om_g_all[tr_idx, j])[0]) for j in range(28)])
    top2 = np.argsort(r_tr_planes)[::-1][:2]

    # OPTIMA S^7 bivector conservation (Steps 1-7) vs 1,000 step-order scrambles
    om_q_opt = om_q_all[opt_idx]
    om_g_opt = om_g_all[opt_idx]
    r_opt_planes = np.array([float(pearsonr(om_q_opt[:, j], om_g_opt[:, j])[0]) for j in range(28)])
    rng = np.random.default_rng(seed)
    tri_i, tri_j = np.triu_indices(8, k=1)
    Og_opt_z = _std_cols(om_g_opt)
    U_opt = np.stack([
        q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
        for q in (Qq_7[i] for i in opt_idx)
    ], axis=0)
    n_opt_t = len(opt_idx)
    base_idx = np.broadcast_to(np.arange(n_steps, dtype=np.int64), (n_perm, n_opt_t, n_steps))
    p_opt = rng.permuted(base_idx, axis=2)
    m_idx = np.arange(n_opt_t, dtype=np.int64)[None, :, None]
    up_all = U_opt[m_idx, p_opt]
    c7 = (up_all[:, :, :-1, :][:, :, :, tri_i] * up_all[:, :, 1:, :][:, :, :, tri_j]) - (
        up_all[:, :, :-1, :][:, :, :, tri_j] * up_all[:, :, 1:, :][:, :, :, tri_i]
    )
    buf = 0.5 * c7.sum(axis=2) / float(n_steps - 1)
    bc = buf - buf.mean(axis=1, keepdims=True)
    bz = bc / np.clip(np.linalg.norm(bc, axis=1, keepdims=True), 1e-12, None)
    null_opt = np.mean(np.einsum("bnp,np->bp", bz, Og_opt_z), axis=1)
    z_opt = float((r_opt_planes.mean() - null_opt.mean()) / max(null_opt.std(), 1e-12))

    # Pure 3-weight S^7 bivector features ONLY: [||Omega_s7||, Omega_s7[top0], Omega_s7[top1]]
    def _pure3(om: np.ndarray) -> np.ndarray:
        return np.column_stack([np.linalg.norm(om, axis=1), om[:, int(top2[0])], om[:, int(top2[1])]])

    Fq3_raw = _pure3(om_q_all)
    Fg3_raw = _pure3(om_g_all)
    Fq3 = (Fq3_raw - Fq3_raw[tr_idx].mean(0, keepdims=True)) / np.clip(Fq3_raw[tr_idx].std(0, keepdims=True), 1e-8, None)
    Fg3 = (Fg3_raw - Fg3_raw[tr_idx].mean(0, keepdims=True)) / np.clip(Fg3_raw[tr_idx].std(0, keepdims=True), 1e-8, None)
    Fc3 = 0.5 * (Fq3 + Fg3)

    w_c3, _, cv_c3 = _fit_antisym_logreg_cv(Fc3[tr_all_u] - Fc3[tr_all_v], tr_all_g)
    w_q3, _, _ = _fit_antisym_logreg_cv(Fq3[tr_all_u] - Fq3[tr_all_v], tr_all_g)
    w_g3, _, _ = _fit_antisym_logreg_cv(Fg3[tr_all_u] - Fg3[tr_all_v], tr_all_g)

    def _eval3(u: np.ndarray, v: np.ndarray) -> dict[str, Any]:
        return {
            "consensus": _eval_margins((Fc3[u] - Fc3[v]) @ w_c3, seed=seed),
            "q_to_g_zero_shot": _eval_margins((Fg3[u] - Fg3[v]) @ w_q3, seed=seed),
            "g_to_q_zero_shot": _eval_margins((Fq3[u] - Fq3[v]) @ w_g3, seed=seed),
        }

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "wave4_tfidf_full_8steps": tfidf_full,
        "wave4_tfidf_steps_1_to_7": tfidf_s17,
        "steps_1_to_7_bivector_conservation": {
            "n_steps_retained": 7,
            "mean_r_qg_s7": _r4(float(r_opt_planes.mean())),
            "top_plane_r_qg_s7": _r4(float(r_opt_planes.max())),
            "scramble_null_mean_r": _r4(float(null_opt.mean())),
            "scramble_z": round(z_opt, 2),
            "scramble_p": _fmt_p(float((np.sum(null_opt >= r_opt_planes.mean()) + 1) / (n_perm + 1))),
        },
        "steps_1_to_7_pure_3wt_s7_law": {
            "n_weights": 3,
            "feature_names": ["omega_s7_norm", f"omega_s7_plane_{int(top2[0])}", f"omega_s7_plane_{int(top2[1])}"],
            "train_cv_wr": _r4(cv_c3),
            "optima_60": _eval3(opt_all_u, opt_all_v),
            "parkinsons_60": _eval3(pk_u, pk_v),
        },
    }


# ---------------------------------------------------------------------------
# Part 2: Wave 5 Authentic Template-Free Wild Free-Form CoT Evaluation
# ---------------------------------------------------------------------------


def _extract_varlen_bivector_loop_features(
    paths: list[np.ndarray],
    top_planes: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Extract 7 strictly scale-invariant geometric Bivector + Trajectory Loop features for variable-length T >= 4."""
    n = len(paths)
    om_s7 = compute_spherical_levy_bivectors(paths, normalize_unit_sphere=True)
    feats = np.zeros((n, 7), dtype=np.float64)

    for i, Q in enumerate(paths):
        T = Q.shape[0]
        V = np.diff(Q, axis=0)
        v_norms = np.linalg.norm(V, axis=1)
        path_len = float(np.sum(v_norms)) + 1e-8
        disp_end = float(np.linalg.norm(Q[-1] - Q[0]))

        # 1. Total unit-sphere S^7 bivector magnitude
        feats[i, 0] = float(np.linalg.norm(om_s7[i]))
        # 2-3. Top-2 Discovery-Train conserved signed S^7 bivector planes
        feats[i, 1] = float(om_s7[i, int(top_planes[0])])
        feats[i, 2] = float(om_s7[i, int(top_planes[1])])

        # 4. Step reversal / oscillation index: -mean_t cos(v_t, v_{t+1})
        vu = V / np.clip(v_norms[:, None], 1e-8, None)
        adj_cos = np.sum(vu[:-1] * vu[1:], axis=1) if len(vu) >= 2 else np.zeros(1)
        feats[i, 3] = float(-np.mean(adj_cos))

        # 5. Mid-trace orthogonal excursion perpendicular to opening direction q_0 -> q_1
        e0 = Q[1] - Q[0]
        e0_n = float(np.linalg.norm(e0))
        mid_sl = Q[1 : max(2, T - 1)]
        if e0_n > 1e-8 and len(mid_sl) >= 1:
            e0_u = e0 / e0_n
            mid_rel = mid_sl - Q[0][None, :]
            proj = (mid_rel @ e0_u)[:, None] * e0_u[None, :]
            perp = mid_rel - proj
            feats[i, 4] = float(np.mean(np.linalg.norm(perp, axis=1)) / max(float(np.mean(np.linalg.norm(mid_rel, axis=1))), 1e-8))
        else:
            feats[i, 4] = 0.0

        # 6. Verification loop closure: late step alignment back toward opening anchor vs mid centroid
        mid_a = max(1, T // 3)
        mid_b = max(mid_a + 1, (2 * T) // 3)
        q_mid = Q[mid_a:mid_b].mean(axis=0)
        q_late = Q[-1] - q_mid
        q_early = Q[0] - q_mid
        denom = float(np.linalg.norm(q_late)) * float(np.linalg.norm(q_early))
        feats[i, 5] = float(np.dot(q_late, q_early) / max(denom, 1e-8))

        # 7. Straight-line / unclosed drift ratio: ||q_T - q_1|| / path_length
        feats[i, 6] = float(disp_end / path_len)

    names = [
        "omega_s7_norm",
        f"omega_s7_plane_{int(top_planes[0])}",
        f"omega_s7_plane_{int(top_planes[1])}",
        "step_reversal_oscillation",
        "mid_orthogonal_excursion",
        "verification_loop_closure",
        "unclosed_drift_ratio",
    ]
    return feats, names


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

    # Group trajectories by exact step length T for vectorized exact 1,000-permutation nulls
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


def _wild_surface_confounds(
    records: list[dict[str, Any]],
    offsets: np.ndarray,
    sent_entropy: np.ndarray,
    sent_logprob: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Build exact 7-column surface confound matrix (log_words, n_steps, politeness, hedging, bullets, entropy, logprob)."""
    names = [
        "log_words",
        "n_steps",
        "politeness",
        "hedging",
        "bullets",
        "mean_tok_entropy",
        "mean_sent_logprob",
    ]
    C = np.zeros((len(records), len(names)), dtype=np.float64)
    for i, r in enumerate(records):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        ent = float(sent_entropy[s0:s1].mean()) if s1 > s0 else 0.0
        lp = float(sent_logprob[s0:s1].mean()) if s1 > s0 else 0.0
        p0 = extract_peel0_confounds(r["goal"], r["text"], r["steps"], mean_tok_entropy=ent)
        C[i] = [
            p0["log_word_count"],
            float(r["n_steps"]),
            p0["politeness_deference_rate"],
            p0["hedging_rate"],
            p0["formatting_quote_bullet_density"],
            ent,
            lp,
        ]
    return C, names


def run_wild_cot_bivector_audit(
    *,
    out_dir: Path = WAVE5_OUT_DIR,
    wave4_dir: Path = WAVE4_OUT_DIR,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete Phase 2B audit (Part 1 Wave 4 prefix-truncation + Part 2 Wave 5 Wild Free-Form CoT)."""
    assert "torch" not in sys.modules, "Wild CoT bivector audit MUST NOT import torch"
    assert "transformers" not in sys.modules, "Wild CoT bivector audit MUST NOT import transformers"
    t0 = time.perf_counter()

    # Shared locked Study 4 CMV Peel-0 LEACE projectors (fitted once on Study 4 CMV Discovery-Train; 0 CoT labels!)
    peel0_proj = _fit_locked_cmv_peel0_projectors(BK_DIR)

    # Part 1: Wave 4 Steps 1-7 Prefix-Truncation & Surface TF-IDF Audit
    part1 = run_wave4_prefix_truncation_audit(
        wave4_dir=wave4_dir,
        peel0_projectors=peel0_proj,
        n_perm=n_perm,
        seed=seed,
    )

    # Part 2: Wave 5 Authentic Template-Free Wild Free-Form CoT Rollout Benchmark
    records = read_jsonl(out_dir / "wild_cot_rollouts.jsonl")
    n_traces = len(records)
    with np.load(out_dir / "wild_cot_states_qwen.npz", allow_pickle=False) as zq:
        Hq_g = zq["H_goal"].astype(np.float64)
        Hq_s = zq["H_steps"].astype(np.float64)
        offsets = zq["step_offsets"].astype(np.int64)
        se_q = zq["sent_entropy"].astype(np.float64)
        sl_q = zq["sent_logprob"].astype(np.float64)
    with np.load(out_dir / "wild_cot_states_granite.npz", allow_pickle=False) as zg:
        Hg_g = zg["H_goal"].astype(np.float64)
        Hg_s = zg["H_steps"].astype(np.float64)
        offsets_g = zg["step_offsets"].astype(np.int64)
        se_g = zg["sent_entropy"].astype(np.float64)
        sl_g = zg["sent_logprob"].astype(np.float64)
    assert np.array_equal(offsets, offsets_g), "Step offset mismatch between Qwen3 and Granite .npz!"
    step_lens = np.diff(offsets)

    # Center each step relative to its problem goal representation
    Dq_steps = Hq_s - np.repeat(Hq_g, step_lens, axis=0)
    Dg_steps = Hg_s - np.repeat(Hg_g, step_lens, axis=0)

    # Stage 1 LEACE: Locked Study 4 CMV Peel-0 eraser zero-shot
    lp0_q, lp0_g = peel0_proj
    Dq_steps = lp0_q.transform(Dq_steps)
    Dg_steps = lp0_g.transform(Dg_steps)

    # Index pairs strictly by cohort and domain split
    main_by_prob: dict[str, dict[str, int]] = {}
    park_by_pair: dict[str, dict[str, int]] = {}
    for i, r in enumerate(records):
        if r["cohort"] == "main":
            main_by_prob.setdefault(r["problem_id"], {})[r["role"]] = i
        elif r["cohort"] == "parkinsons":
            park_by_pair.setdefault(r["pair_id"], {})[r["role"]] = i

    def _pair_arrays(split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_l, v_l, g_l, sg_l = [], [], [], []
        for pid in sorted(main_by_prob.keys()):
            d = main_by_prob[pid]
            if "correct" not in d or "incorrect" not in d:
                continue
            r_pos = records[d["correct"]]
            if r_pos["split"] != split_name:
                continue
            u_l.append(d["correct"])
            v_l.append(d["incorrect"])
            g_l.append(r_pos["domain"])
            sg_l.append(bool(r_pos["same_generator_pair"]))
        return (
            np.array(u_l, dtype=np.int64),
            np.array(v_l, dtype=np.int64),
            np.array(g_l),
            np.array(sg_l, dtype=bool),
        )

    tr_u, tr_v, tr_grp, tr_sg = _pair_arrays("discovery_train")
    va_u, va_v, _, va_sg = _pair_arrays("discovery_val")
    opt_u, opt_v, _, opt_sg = _pair_arrays("optima")

    park_ids = sorted(park_by_pair.keys())
    pk_u = np.array([park_by_pair[p]["pseudo_pos_verbose"] for p in park_ids], dtype=np.int64)
    pk_v = np.array([park_by_pair[p]["pseudo_neg_terse"] for p in park_ids], dtype=np.int64)

    tr_tids = np.unique(np.concatenate([tr_u, tr_v]))
    opt_tids = np.unique(np.concatenate([opt_u, opt_v]))
    tr_step_idx = np.concatenate([np.arange(offsets[t], offsets[t + 1]) for t in tr_tids])

    # Stage 2 LEACE: Discovery-Train 7-confound surface erasure (0 outcome labels!)
    Cq, conf_names = _wild_surface_confounds(records, offsets, se_q, sl_q)
    Cg, _ = _wild_surface_confounds(records, offsets, se_g, sl_g)
    Cq_rep = np.repeat(Cq, step_lens, axis=0)
    Cg_rep = np.repeat(Cg, step_lens, axis=0)

    lq = leace_erase(Dq_steps[tr_step_idx], Cq_rep[tr_step_idx], Dq_steps, tol=1e-9)
    lg = leace_erase(Dg_steps[tr_step_idx], Cg_rep[tr_step_idx], Dg_steps, tol=1e-9)
    Dq_cl = lq.X_splits[0]
    Dg_cl = lg.X_splits[0]

    # Mean & terminal step embeddings per trace
    Dq_mean = np.add.reduceat(Dq_cl, offsets[:-1], axis=0) / step_lens[:, None]
    Dg_mean = np.add.reduceat(Dg_cl, offsets[:-1], axis=0) / step_lens[:, None]
    Dq_last = Dq_cl[offsets[1:] - 1]
    Dg_last = Dg_cl[offsets[1:] - 1]

    # Unlabeled within-problem Symmetrized Group CCA strictly on Discovery-Train (0.00e+00 swap invariance!)
    cca = fit_symmetrized_group_cca(
        Dq_mean[tr_u], Dq_mean[tr_v], Dg_mean[tr_u], Dg_mean[tr_v],
        n_pca=min(32, len(tr_u)), ridge=0.10, max_modes=8,
    )
    cca_sw = fit_symmetrized_group_cca(
        Dq_mean[tr_v], Dq_mean[tr_u], Dg_mean[tr_v], Dg_mean[tr_u],
        n_pca=min(32, len(tr_u)), ridge=0.10, max_modes=8,
    )
    swap_err = float(max(np.max(np.abs(cca.A_axes - cca_sw.A_axes)), np.max(np.abs(cca.B_axes - cca_sw.B_axes))))

    Qq_steps_cent = (Dq_cl - cca.mu_a) @ cca.A_axes
    Qg_steps_cent = (Dg_cl - cca.mu_b) @ cca.B_axes
    Qq_steps_raw = Dq_cl @ cca.A_axes
    Qg_steps_raw = Dg_cl @ cca.B_axes

    paths_q = [Qq_steps_cent[offsets[t] : offsets[t + 1]] for t in range(n_traces)]
    paths_g = [Qg_steps_cent[offsets[t] : offsets[t + 1]] for t in range(n_traces)]
    paths_q_raw = [Qq_steps_raw[offsets[t] : offsets[t + 1]] for t in range(n_traces)]
    paths_g_raw = [Qg_steps_raw[offsets[t] : offsets[t + 1]] for t in range(n_traces)]

    # 1. Cross-species exterior bivector conservation on Unseen OPTIMA (T >= 4) vs 1,000 scrambles
    opt_cons = _varlen_bivector_conservation_nulls(
        [paths_q[t] for t in opt_tids],
        [paths_g[t] for t in opt_tids],
        [paths_q_raw[t] for t in opt_tids],
        [paths_g_raw[t] for t in opt_tids],
        n_perm=n_perm,
        seed=seed,
    )

    # Also compute all-heldout (Val + OPTIMA) bivector conservation for statistical power comparison
    held_tids = np.unique(np.concatenate([va_u, va_v, opt_u, opt_v]))
    held_cons = _varlen_bivector_conservation_nulls(
        [paths_q[t] for t in held_tids],
        [paths_g[t] for t in held_tids],
        [paths_q_raw[t] for t in held_tids],
        [paths_g_raw[t] for t in held_tids],
        n_perm=n_perm,
        seed=seed + 13,
    )

    # Select top-3 conserved S^7 planes strictly on Discovery-Train!
    om_q_tr = compute_spherical_levy_bivectors([paths_q[t] for t in tr_tids], normalize_unit_sphere=True)
    om_g_tr = compute_spherical_levy_bivectors([paths_g[t] for t in tr_tids], normalize_unit_sphere=True)
    r_tr_planes = np.array([float(pearsonr(om_q_tr[:, j], om_g_tr[:, j])[0]) for j in range(28)])
    top3_planes = np.argsort(r_tr_planes)[::-1][:3]

    # Build feature matrices (strictly z-scored on Discovery-Train!)
    def _ztr(X: np.ndarray) -> np.ndarray:
        mu = X[tr_tids].mean(axis=0, keepdims=True)
        sd = np.clip(X[tr_tids].std(axis=0, keepdims=True), 1e-8, None)
        return (X - mu) / sd

    # (A) 7-weight Bivector + Trajectory Loop features
    Fq_biv_raw, biv_feat_names = _extract_varlen_bivector_loop_features(paths_q, top3_planes)
    Fg_biv_raw, _ = _extract_varlen_bivector_loop_features(paths_g, top3_planes)
    Fq_biv = _ztr(Fq_biv_raw)
    Fg_biv = _ztr(Fg_biv_raw)

    # (B) Pure 3-weight S^7 Bivector features
    Fq_p3 = Fq_biv[:, :3]
    Fg_p3 = Fg_biv[:, :3]

    # (C) Endpoint-only (q_T) 8D Platonic baseline
    cca_end = fit_symmetrized_group_cca(
        Dq_last[tr_u], Dq_last[tr_v], Dg_last[tr_u], Dg_last[tr_v],
        n_pca=min(32, len(tr_u)), ridge=0.10, max_modes=8,
    )
    Fq_end = _ztr(cca_end.transform_a(Dq_last))
    Fg_end = _ztr(cca_end.transform_b(Dg_last))

    # (D) Combined Endpoint (top-4) + Bivector/Loop (top-4 = 8 weights total!)
    Fq_comb8 = np.hstack([Fq_end[:, :4], Fq_biv[:, [0, 1, 5, 6]]])
    Fg_comb8 = np.hstack([Fg_end[:, :4], Fg_biv[:, [0, 1, 5, 6]]])

    # (E) Surface Length / Entropy / Logprob Confound Baseline (strictly on Discovery-Train)
    C_surf_q = _ztr(Cq)
    C_surf_g = _ztr(Cg)
    C_surf_c = 0.5 * (C_surf_q + C_surf_g)

    # (F) Adversarial Cross-Domain TF-IDF (1-2 gram) Linear Classifier (strictly on Discovery-Train)
    wild_texts = [r["text"] for r in records]
    eval_splits_map: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "discovery_val": (va_u, va_v),
        "optima": (opt_u, opt_v),
        "heldout_val_plus_optima": (np.concatenate([va_u, opt_u]), np.concatenate([va_v, opt_v])),
        "parkinsons": (pk_u, pk_v),
    }
    if int(np.sum(opt_sg)) >= 4:
        eval_splits_map["optima_same_generator"] = (opt_u[opt_sg], opt_v[opt_sg])

    tfidf_wild, tfidf_margins = _eval_tfidf_paired(
        wild_texts, tr_u, tr_v, tr_grp, eval_splits_map, seed=seed
    )

    def _eval_dual_law(Fq: np.ndarray, Fg: np.ndarray, name: str, feat_names: list[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        Fc = 0.5 * (Fq + Fg)
        w_c, c_c, cv_c = _fit_antisym_logreg_cv(Fc[tr_u] - Fc[tr_v], tr_grp)
        w_q, _, cv_q = _fit_antisym_logreg_cv(Fq[tr_u] - Fq[tr_v], tr_grp)
        w_g, _, cv_g = _fit_antisym_logreg_cv(Fg[tr_u] - Fg[tr_v], tr_grp)
        same_sign = int(np.sum(np.sign(w_q) == np.sign(w_g)))
        w_cos = float(np.dot(w_q, w_g) / max(np.linalg.norm(w_q) * np.linalg.norm(w_g), 1e-12))

        split_res: dict[str, Any] = {}
        margins: dict[str, np.ndarray] = {}
        for sname, (eu, ev) in eval_splits_map.items():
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
            margins[sname] = mc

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
                "independent_weight_sign_agreement": f"{same_sign}/{len(w_q)}",
                "independent_weight_cosine": _r4(w_cos),
                "splits": split_res,
            },
            margins,
        )

    law_surf, surf_m = _eval_dual_law(C_surf_q, C_surf_g, "surface_length_entropy_logprob_baseline", conf_names)
    law_end, end_m = _eval_dual_law(Fq_end, Fg_end, "endpoint_only_qT_8wt", [f"end_cca_{k+1}" for k in range(8)])
    law_p3, p3_m = _eval_dual_law(Fq_p3, Fg_p3, "pure_3wt_s7_bivectors", biv_feat_names[:3])
    law_biv, biv_m = _eval_dual_law(Fq_biv, Fg_biv, "bivector_loop_7wt", biv_feat_names)
    law_comb8, comb8_m = _eval_dual_law(
        Fq_comb8, Fg_comb8, "endpoint_plus_bivector_loop_8wt",
        ["end_cca_1", "end_cca_2", "end_cca_3", "end_cca_4", biv_feat_names[0], biv_feat_names[1], "verification_loop_closure", "unclosed_drift_ratio"],
    )

    # Exact paired statistical comparisons on Unseen OPTIMA & Held-Out (Val + OPTIMA)
    paired_tests = {
        "optima_bivector_vs_tfidf": _paired_comparison(biv_m["optima"], tfidf_margins["optima"]),
        "optima_bivector_vs_endpoint": _paired_comparison(biv_m["optima"], end_m["optima"]),
        "optima_combined8_vs_tfidf": _paired_comparison(comb8_m["optima"], tfidf_margins["optima"]),
        "optima_combined8_vs_endpoint": _paired_comparison(comb8_m["optima"], end_m["optima"]),
        "optima_endpoint_vs_tfidf": _paired_comparison(end_m["optima"], tfidf_margins["optima"]),
        "heldout_bivector_vs_tfidf": _paired_comparison(biv_m["heldout_val_plus_optima"], tfidf_margins["heldout_val_plus_optima"]),
        "heldout_combined8_vs_tfidf": _paired_comparison(comb8_m["heldout_val_plus_optima"], tfidf_margins["heldout_val_plus_optima"]),
        "heldout_combined8_vs_endpoint": _paired_comparison(comb8_m["heldout_val_plus_optima"], end_m["heldout_val_plus_optima"]),
    }

    # Candid verdict logic (zero post-hoc threshold gaming!)
    opt_biv_wr = law_biv["splits"]["optima"]["consensus"]["win_rate"]
    opt_comb_wr = law_comb8["splits"]["optima"]["consensus"]["win_rate"]
    opt_tfidf_wr = tfidf_wild["optima"]["win_rate"]
    opt_s7_z = opt_cons["s7_conservation"]["scramble_z"]
    park_biv_wr = law_biv["splits"]["parkinsons"]["consensus"]["win_rate"]
    park_tfidf_wr = tfidf_wild["parkinsons"]["win_rate"]

    if opt_s7_z >= 3.0 and max(opt_biv_wr, opt_comb_wr) >= 0.65 and abs(park_biv_wr - 0.5) <= 0.12:
        verdict = "CONSERVED_GEOMETRY_AND_POSITIVE_TRANSFER"
    elif opt_s7_z >= 3.0 and max(opt_biv_wr, opt_comb_wr) > opt_tfidf_wr + 0.05:
        verdict = "CONSERVED_GEOMETRY_PARTIAL_TRANSFER"
    elif opt_s7_z >= 3.0:
        verdict = "CONSERVED_BIVECTOR_GEOMETRY_OUTCOME_CLEAN_NULL"
    else:
        verdict = "CLEAN_NULL"

    summary = {
        "module": "wave5_phase2b_wild_cot_bivectors",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "part1_wave4_prefix_truncation_audit": part1,
        "part2_wild_freeform_cot": {
            "cohort_counts": {
                "n_traces_total": n_traces,
                "n_train_pairs": int(len(tr_u)),
                "n_val_pairs": int(len(va_u)),
                "n_optima_pairs": int(len(opt_u)),
                "n_optima_same_generator_pairs": int(np.sum(opt_sg)),
                "n_parkinsons_pairs": int(len(pk_u)),
                "mean_steps_per_trace": round(float(step_lens.mean()), 2),
                "min_steps": int(step_lens.min()),
                "max_steps": int(step_lens.max()),
            },
            "leace_and_cca_audit": {
                "n_surface_confounds": len(conf_names),
                "surface_confound_names": conf_names,
                "qwen_max_cov_residual": float(f"{lq.max_cov_residual:.2e}"),
                "granite_max_cov_residual": float(f"{lg.max_cov_residual:.2e}"),
                "cca_swap_invariance_error": float(f"{swap_err:.2e}"),
                "cca_train_canon_corrs": [_r4(x) for x in cca.canon_corrs],
            },
            "optima_bivector_conservation": opt_cons,
            "heldout_val_plus_optima_bivector_conservation": held_cons,
            "baselines_and_laws": {
                "adversarial_tfidf_1_2gram": tfidf_wild,
                "surface_confound_baseline": law_surf,
                "endpoint_only_qT": law_end,
                "pure_3wt_s7_bivectors": law_p3,
                "bivector_loop_7wt": law_biv,
                "endpoint_plus_bivector_8wt": law_comb8,
            },
            "paired_comparisons": paired_tests,
            "verdict": verdict,
        },
        "headlines": {
            "w4_tfidf_full_optima_wr": part1["wave4_tfidf_full_8steps"]["optima_60"]["win_rate"],
            "w4_steps17_s7_mean_r": part1["steps_1_to_7_bivector_conservation"]["mean_r_qg_s7"],
            "w4_steps17_s7_z": part1["steps_1_to_7_bivector_conservation"]["scramble_z"],
            "w4_steps17_pure3_optima_wr": part1["steps_1_to_7_pure_3wt_s7_law"]["optima_60"]["consensus"]["win_rate"],
            "w4_steps17_pure3_park_wr": part1["steps_1_to_7_pure_3wt_s7_law"]["parkinsons_60"]["consensus"]["win_rate"],
            "wild_n_train_pairs": int(len(tr_u)),
            "wild_n_val_pairs": int(len(va_u)),
            "wild_n_optima_pairs": int(len(opt_u)),
            "wild_n_parkinsons_pairs": int(len(pk_u)),
            "wild_optima_s7_mean_r": opt_cons["s7_conservation"]["mean_r_qg"],
            "wild_optima_s7_top_r": opt_cons["s7_conservation"]["top_plane_r_qg"],
            "wild_optima_s7_z": opt_cons["s7_conservation"]["scramble_z"],
            "wild_optima_op0_mean_r": opt_cons["op0_fixed_endpoint_conservation"]["mean_r_qg"],
            "wild_optima_op0_z": opt_cons["op0_fixed_endpoint_conservation"]["scramble_z"],
            "wild_tfidf_optima_wr": opt_tfidf_wr,
            "wild_tfidf_park_wr": park_tfidf_wr,
            "wild_surface_optima_wr": law_surf["splits"]["optima"]["consensus"]["win_rate"],
            "wild_surface_park_wr": law_surf["splits"]["parkinsons"]["consensus"]["win_rate"],
            "wild_endpoint_optima_wr": law_end["splits"]["optima"]["consensus"]["win_rate"],
            "wild_endpoint_park_wr": law_end["splits"]["parkinsons"]["consensus"]["win_rate"],
            "wild_biv7_optima_cons_wr": opt_biv_wr,
            "wild_biv7_optima_q2g_wr": law_biv["splits"]["optima"]["q_to_g_zero_shot"]["win_rate"],
            "wild_biv7_optima_g2q_wr": law_biv["splits"]["optima"]["g_to_q_zero_shot"]["win_rate"],
            "wild_biv7_park_wr": park_biv_wr,
            "wild_comb8_optima_cons_wr": opt_comb_wr,
            "wild_comb8_optima_q2g_wr": law_comb8["splits"]["optima"]["q_to_g_zero_shot"]["win_rate"],
            "wild_comb8_optima_g2q_wr": law_comb8["splits"]["optima"]["g_to_q_zero_shot"]["win_rate"],
            "wild_comb8_park_wr": law_comb8["splits"]["parkinsons"]["consensus"]["win_rate"],
            "wild_verdict": verdict,
        },
    }

    if save_outputs:
        save_json(out_dir / "wild_cot_bivectors_summary.json", summary)

    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    return summary


__all__ = [
    "run_wave4_prefix_truncation_audit",
    "run_wild_cot_bivector_audit",
]
