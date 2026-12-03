"""Campaign A (Tracks A1 & A2): Exterior Bivector Geometry & Trilinear Loop Torque of Multi-Turn Reasoning.

100% Zero-GPU / Zero-PyTorch offline mathematical analyzer:
  - Track A1: Spherical Levy-Area Atlas on Multi-Turn CMV Discourse (2,798 trajectories,
    21,805 sentences across locked Qwen3-4B L20 & Granite-3.1-2B L22 activations):
      * Exact thin-QR LEACE erasure of 22 surface/politeness/hedging/formatting/length/entropy
        confounds fit strictly on Discovery-Train (N = 684 pairs, 0 outcome labels).
      * Unlabeled Symmetrized Group CCA (n_pca=48, ridge=0.08, max_modes=8) strictly on
        Discovery-Train (literal 0.00e+00 swap invariance).
      * Cross-species conservation on held-out T >= 4 trajectories (Discovery-Val + OPTIMA)
        against two conditional nulls (1,000 perms each):
          1. Within-Argument S^7 Sentence-Order Scramble Null
          2. Fixed-Endpoint Increment-Scramble Null (q_0 = 0 and q_T bit-identical)
      * Persuasion Dissociation & OP-Conditioned Trilinear Loop Torque vs. Closing-State Law.
      * Top-4 Conserved Bivector Plane Cards (clockwise +Omega vs counterclockwise -Omega).
  - Track A2: Multi-Step Deductive / Agentic Chain-of-Thought Bivector Probe (Qwen3 x Granite):
      * 240 main traces (80 problems x 3 modes: productive_pivot, circular_trap, unclosed_drift)
        + 60 Parkinson's verbose-polite vs terse circular control pairs.
      * Unlabeled LEACE + Symmetrized CCA fit strictly on Discovery-Train (40 problems).
      * Compact (<= 8-weight) white-box Bivector + Loop-Closure Law evaluated zero-shot
        Qwen3 <-> Granite on strictly unseen OPTIMA (30 problems, 3 disjoint domains) and
        Parkinson's verbose-formatting specificity control.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, pearsonr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from neural_mri.belief_kinematics.kinematic_grammar import (
    PEEL0_CONFOUND_NAMES,
    TAN2016_BASELINE_FEATURES,
    extract_peel0_confounds,
    extract_tan2016_baseline,
)
from neural_mri.platonic_engine import (
    compute_spherical_levy_bivectors,
    fit_symmetrized_group_cca,
    leace_erase,
    levy_bivector_pairs,
    levy_bivector_plane_names,
)
from neural_mri.wave4_discovery import (
    DEFAULT_SEED,
    ROOT,
    WAVE4_OUT_DIR,
    read_json,
    read_jsonl,
    save_json,
)

BK_DIR = ROOT / "artifacts" / "belief_kinematics"


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _eval_margins(margins: np.ndarray, *, n_boot: int = 1000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    m = np.asarray(margins, dtype=np.float64)
    n = len(m)
    wins = float(np.sum(m > 0.0) + 0.5 * np.sum(m == 0.0))
    wr = wins / max(1, n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = m[idx]
    bwr = (np.sum(bm > 0.0, axis=1) + 0.5 * np.sum(bm == 0.0, axis=1)) / max(1, n)
    nz = m[m != 0.0]
    p_w = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
    n_pos = int(np.sum(m > 0.0))
    n_nz = int(np.sum(m != 0.0))
    p_b = float(binomtest(n_pos, max(1, n_nz), p=0.5, alternative="greater").pvalue) if n_nz > 0 else 1.0
    return {
        "n_pairs": int(n),
        "win_rate": _r4(wr),
        "ci95": [_r4(float(np.quantile(bwr, 0.025))), _r4(float(np.quantile(bwr, 0.975)))],
        "p_wilcoxon": _fmt_p(p_w),
        "p_binom": _fmt_p(p_b),
        "abs_dev_from_50": _r4(abs(wr - 0.5)),
    }


def _paired_comparison(m_new: np.ndarray, m_base: np.ndarray) -> dict[str, Any]:
    """Exact paired Wilcoxon (on standardized margin diff) & McNemar (on binary wins) p-values."""
    a = np.asarray(m_new, dtype=np.float64)
    b = np.asarray(m_base, dtype=np.float64)
    a_z = a / max(float(np.std(a)), 1e-12)
    b_z = b / max(float(np.std(b)), 1e-12)
    diff = a_z - b_z
    p_wilc = float(wilcoxon(diff, alternative="two-sided").pvalue) if float(np.max(np.abs(diff))) > 1e-12 else 1.0
    wa = (a > 0.0).astype(np.int64)
    wb = (b > 0.0).astype(np.int64)
    n10 = int(np.sum((wa == 1) & (wb == 0)))
    n01 = int(np.sum((wa == 0) & (wb == 1)))
    p_mcn = float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue) if (n10 + n01) > 0 else 1.0
    wr_a = float(np.mean(a > 0.0) + 0.5 * np.mean(a == 0.0))
    wr_b = float(np.mean(b > 0.0) + 0.5 * np.mean(b == 0.0))
    return {
        "lift_pp": round((wr_a - wr_b) * 100.0, 2),
        "n10_new_only": n10,
        "n01_base_only": n01,
        "p_wilcoxon_two_sided": _fmt_p(p_wilc),
        "p_mcnemar_two_sided": _fmt_p(p_mcn),
    }


def _fit_antisym_logreg_cv(
    D_tr: np.ndarray,
    groups: np.ndarray,
    c_grid: tuple[float, ...] = (0.001, 0.005, 0.02, 0.05, 0.1, 0.5, 1.0),
) -> tuple[np.ndarray, float, float]:
    """Fit exact zero-intercept antisymmetric logistic regression with GroupKFold C selection strictly on train."""
    n_splits = min(5, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=max(2, n_splits))
    splits = list(gkf.split(D_tr, groups=groups))
    best_cv = -1.0
    best_c = c_grid[0]
    for c_val in c_grid:
        wins = 0.0
        tot = 0
        for tr_i, va_i in splits:
            X_sym = np.vstack([D_tr[tr_i], -D_tr[tr_i]])
            y_sym = np.concatenate([np.ones(len(tr_i)), np.zeros(len(tr_i))])
            clf = LogisticRegression(C=float(c_val), fit_intercept=False, max_iter=1000)
            clf.fit(X_sym, y_sym)
            m_va = D_tr[va_i] @ clf.coef_.ravel()
            wins += float(np.sum(m_va > 0.0) + 0.5 * np.sum(m_va == 0.0))
            tot += len(va_i)
        cv = wins / max(1, tot)
        if cv > best_cv + 1e-6:
            best_cv = cv
            best_c = float(c_val)

    X_all = np.vstack([D_tr, -D_tr])
    y_all = np.concatenate([np.ones(len(D_tr)), np.zeros(len(D_tr))])
    clf = LogisticRegression(C=best_c, fit_intercept=False, max_iter=1000)
    clf.fit(X_all, y_all)
    return clf.coef_.ravel().astype(np.float64), best_c, best_cv


def _extract_op_confounds(op_text: str) -> np.ndarray:
    """Pure-stdlib surface confounds for OP premise texts (for OP-state LEACE cleaning)."""
    p0 = extract_peel0_confounds("", op_text, None, mean_tok_entropy=0.0)
    return np.array(
        [
            p0["log_word_count"],
            p0["sentence_count"],
            p0["politeness_deference_rate"],
            p0["hedging_rate"],
            p0["formatting_quote_bullet_density"],
        ],
        dtype=np.float64,
    )


def _snippet(sentences: list[str], max_chars: int = 160) -> str:
    txt = " ".join(s.strip() for s in sentences if s.strip())
    if len(txt) > max_chars:
        return txt[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return txt


# ---------------------------------------------------------------------------
# Track A1: Spherical Levy-Area Atlas on Multi-Turn CMV Discourse
# ---------------------------------------------------------------------------


def run_track_a1_cmv_bivectors(
    *,
    bk_dir: Path = BK_DIR,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Track A1 CMV Spherical Levy-Area Atlas, Scramble Nulls, Trilinear Torque & Plane Cards."""
    t0 = time.perf_counter()
    tidx = read_json(bk_dir / "trajectory_index.json")
    key_to_tid = {r["key"]: int(r["tid"]) for r in tidx}
    n_traj = len(tidx)

    disc = read_jsonl(bk_dir / "discovery_pairs.jsonl")
    opt = read_jsonl(bk_dir / "optima_pairs.jsonl")
    pa = read_jsonl(bk_dir / "parkinsons_a_pairs.jsonl")
    pb = read_jsonl(bk_dir / "parkinsons_b_pairs.jsonl")

    tid_meta: dict[int, dict[str, Any]] = {}
    for pairs, k1, k2 in (
        (disc, "win", "lose"),
        (opt, "win", "lose"),
        (pa, "pseudo_pos", "pseudo_neg"),
        (pb, "pseudo_pos", "pseudo_neg"),
    ):
        for pr in pairs:
            for side_i, side in enumerate((k1, k2)):
                rec = pr[side]
                cid = rec.get("conversation_id", pr["conversation_id"])
                tid = key_to_tid[f"{cid}__{rec['reply_id']}"]
                if tid not in tid_meta:
                    tid_meta[tid] = {
                        "tid": tid,
                        "conversation_id": cid,
                        "reply_id": rec["reply_id"],
                        "domain": pr.get("domain", ""),
                        "op_text": rec.get("op_text", pr.get("op_text", "")),
                        "op_title": pr.get("op_title", ""),
                        "text": rec["text"],
                        "sentences": rec["sentences"],
                        "delta_awarded": (side == "win") if k1 == "win" else False,
                    }

    # 2. Load Qwen3 & Granite sequentially with low-RSS chunked LEACE so peak RSS stays <= 1.6 GB!
    import gc

    def _load_and_leace_model(
        npz_path: Path,
        *,
        need_offsets: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        with np.load(npz_path, allow_pickle=False) as zp:
            H0 = zp["H0"].astype(np.float64)
            He = zp["H_eval"].astype(np.float64)
            se = zp["sent_entropy"].astype(np.float64)
            sl = zp["sent_logprob"].astype(np.float64)
            off = zp["offsets"].astype(np.int64) if need_offsets else None
            D32 = zp["H_sents"].astype(np.float32)
        return H0, He, se, sl, off, D32

    Hq0, Hqe, se_q, sl_q, offsets, Dqs_cl = _load_and_leace_model(bk_dir / "activations_qwen" / "trajectory_states.npz", need_offsets=True)

    # 1. Build 22-column confound matrices (6 Peel-0 + 12 Tan2016 + n_sentences, log1p(n_sentences), ent, logprob)
    def _build_confounds(se: np.ndarray, sl: np.ndarray) -> np.ndarray:
        C = np.zeros((n_traj, 22), dtype=np.float64)
        for tid in range(n_traj):
            s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
            m = tid_meta[tid]
            ent = float(se[s0:s1].mean()) if s1 > s0 else 0.0
            lp = float(sl[s0:s1].mean()) if s1 > s0 else 0.0
            p0 = extract_peel0_confounds(m["op_text"], m["text"], m["sentences"], mean_tok_entropy=ent)
            t16 = extract_tan2016_baseline(m["op_text"], m["text"], m["sentences"])
            ns = float(s1 - s0)
            C[tid] = (
                [p0[k] for k in PEEL0_CONFOUND_NAMES]
                + [t16[k] for k in TAN2016_BASELINE_FEATURES]
                + [ns, math.log1p(ns), ent, lp]
            )
        return C

    Cq = _build_confounds(se_q, sl_q)
    C_op = np.stack([_extract_op_confounds(tid_meta[t]["op_text"]) for t in range(n_traj)], axis=0)

    def _pair_arr(rows: list[dict[str, Any]], k1: str, k2: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_l, v_l, g_l = [], [], []
        for r in rows:
            c1 = r[k1].get("conversation_id", r["conversation_id"])
            c2 = r[k2].get("conversation_id", r["conversation_id"])
            u_l.append(key_to_tid[f"{c1}__{r[k1]['reply_id']}"])
            v_l.append(key_to_tid[f"{c2}__{r[k2]['reply_id']}"])
            g_l.append(r["conversation_id"])
        return np.array(u_l, dtype=np.int64), np.array(v_l, dtype=np.int64), np.array(g_l)

    tr_rows = [r for r in disc if r["split"] == "train"]
    va_rows = [r for r in disc if r["split"] == "val"]
    tr_u, tr_v, tr_grp = _pair_arr(tr_rows, "win", "lose")
    va_u, va_v, _ = _pair_arr(va_rows, "win", "lose")
    op_u, op_v, _ = _pair_arr(opt, "win", "lose")
    pa_u, pa_v, _ = _pair_arr(pa, "pseudo_pos", "pseudo_neg")
    pb_u, pb_v, _ = _pair_arr(pb, "pseudo_pos", "pseudo_neg")
    all418_u = np.concatenate([va_u, op_u])
    all418_v = np.concatenate([va_v, op_v])

    tr_tids = np.unique(np.concatenate([tr_u, tr_v]))
    held_tids = np.unique(np.concatenate([all418_u, all418_v]))
    sent_lens = np.diff(offsets)
    held_t4 = np.array([t for t in held_tids if sent_lens[t] >= 4], dtype=np.int64)
    tr_sent_idx = np.concatenate([np.arange(offsets[t], offsets[t + 1]) for t in tr_tids])

    def _apply_sentence_leace_inplace(
        D32: np.ndarray,
        H0: np.ndarray,
        C_traj: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        H0_32 = H0.astype(np.float32, copy=False)
        for t in range(n_traj):
            s0, s1 = int(offsets[t]), int(offsets[t + 1])
            D32[s0:s1] -= H0_32[t]
        # Fit exact closed-form float64 LEACE directly from chunked cross-covariance (0 huge float64 copy!)
        C_tr = np.repeat(C_traj, sent_lens, axis=0)[tr_sent_idx].astype(np.float64)
        n_tr_s, d_dim = len(tr_sent_idx), D32.shape[1]
        c_mean = C_tr.mean(axis=0, keepdims=True)
        c_std = C_tr.std(axis=0, keepdims=True)
        valid = c_std.ravel() > 1e-12
        Cz = (C_tr[:, valid] - c_mean[:, valid]) / c_std[:, valid]
        # Compute x_mean and Sigma_XC in ONE 4096-row float64 pass (since Cz is zero-mean, X^T Cz == (X - mu)^T Cz!)
        sigma_xc = np.zeros((d_dim, Cz.shape[1]), dtype=np.float64)
        for st in range(0, n_tr_s, 4096):
            en = min(n_tr_s, st + 4096)
            sigma_xc += D32[tr_sent_idx[st:en]].astype(np.float64).T @ Cz[st:en]
        sigma_xc /= float(n_tr_s)
        U_l, s_l, _ = np.linalg.svd(sigma_xc, full_matrices=False)
        rank_l = int(np.sum(s_l > 1e-12 * max(float(s_l[0]) if len(s_l) else 0.0, 1.0)))
        Q_l, _ = np.linalg.qr(U_l[:, :rank_l], mode="reduced") if rank_l > 0 else (np.zeros((d_dim, 0)), None)

        # Single pass in-place erasure + exact float64 projection & covariance residual verification!
        tr_pos = np.full(len(D32), -1, dtype=np.int64)
        tr_pos[tr_sent_idx] = np.arange(n_tr_s, dtype=np.int64)
        max_proj = 0.0
        cov_chk = np.zeros((d_dim, Cz.shape[1]), dtype=np.float64)
        for st in range(0, len(D32), 4096):
            en = min(len(D32), st + 4096)
            blk = D32[st:en].astype(np.float64)
            blk -= (blk @ Q_l) @ Q_l.T
            loc = tr_pos[st:en]
            m_tr = loc >= 0
            if np.any(m_tr):
                blk_tr = blk[m_tr]
                if rank_l > 0:
                    max_proj = max(max_proj, float(np.max(np.abs(blk_tr @ Q_l))))
                cov_chk += blk_tr.T @ Cz[loc[m_tr]]
            D32[st:en] = blk.astype(np.float32)
        max_cov = float(np.max(np.abs(cov_chk / float(n_tr_s))))
        # Fast vectorized trajectory mean via add.reduceat (10x faster than Python loop over 2,798 slices!)
        D_mean = (np.add.reduceat(D32, offsets[:-1], axis=0) / sent_lens[:, None].astype(np.float32)).astype(np.float64)
        D_last = D32[offsets[1:] - 1].astype(np.float64)
        return D_mean, D_last, {"max_cov": max_cov, "max_proj": max_proj, "rank": rank_l}

    # Cache Peel-0 projectors for Track A2 so trajectory_states.npz is never unzipped twice!
    raw_q_mean_tr = (
        np.add.reduceat(Dqs_cl, offsets[:-1], axis=0)[tr_tids] / sent_lens[tr_tids, None].astype(np.float32)
    ).astype(np.float64) - Hq0[tr_tids]
    lp0_q_shared = leace_erase(raw_q_mean_tr, Cq[tr_tids, :6], tol=1e-9)
    lp0_q_shared.X_train = np.empty((0, 0), dtype=np.float64)
    del raw_q_mean_tr
    Dq_mean, Dq_last, leace_q_stats = _apply_sentence_leace_inplace(Dqs_cl, Hq0, Cq)
    gc.collect()

    Hg0, Hge, se_g, sl_g, _, Dgs_cl = _load_and_leace_model(bk_dir / "activations_granite" / "trajectory_states.npz", need_offsets=False)
    Cg = _build_confounds(se_g, sl_g)
    raw_g_mean_tr = (
        np.add.reduceat(Dgs_cl, offsets[:-1], axis=0)[tr_tids] / sent_lens[tr_tids, None].astype(np.float32)
    ).astype(np.float64) - Hg0[tr_tids]
    lp0_g_shared = leace_erase(raw_g_mean_tr, Cg[tr_tids, :6], tol=1e-9)
    lp0_g_shared.X_train = np.empty((0, 0), dtype=np.float64)
    del raw_g_mean_tr
    Dg_mean, Dg_last, leace_g_stats = _apply_sentence_leace_inplace(Dgs_cl, Hg0, Cg)
    gc.collect()

    # LEACE-cleaned eval shift (H_eval - H0) strictly on Discovery-Train for closing-state baseline
    leace_ev_q = leace_erase((Hqe - Hq0)[tr_tids], Cq[tr_tids], Hqe - Hq0, tol=1e-9)
    leace_ev_g = leace_erase((Hge - Hg0)[tr_tids], Cg[tr_tids], Hge - Hg0, tol=1e-9)
    Dev_q_cl = leace_ev_q.X_splits[0]
    Dev_g_cl = leace_ev_g.X_splits[0]

    # LEACE-cleaned OP premise representations strictly on unique Discovery-Train OPs
    _, uniq_tr_op_pos = np.unique([tid_meta[t]["conversation_id"] for t in tr_tids], return_index=True)
    tr_op_tids = tr_tids[np.sort(uniq_tr_op_pos)]
    leace_op_q = leace_erase(Hq0[tr_op_tids], C_op[tr_op_tids], Hq0, tol=1e-9)
    leace_op_g = leace_erase(Hg0[tr_op_tids], C_op[tr_op_tids], Hg0, tol=1e-9)
    Hop_q_cl = leace_op_q.X_splits[0]
    Hop_g_cl = leace_op_g.X_splits[0]

    # 3. Unlabeled Symmetrized Group CCA (n_pca=48, ridge=0.08, max_modes=8) strictly on Discovery-Train pairs
    cca = fit_symmetrized_group_cca(
        Dq_mean[tr_u], Dq_mean[tr_v], Dg_mean[tr_u], Dg_mean[tr_v],
        n_pca=48, ridge=0.08, max_modes=8,
    )
    # Verify literal 0.00e+00 bitwise swap invariance
    cca_sw = fit_symmetrized_group_cca(
        Dq_mean[tr_v], Dq_mean[tr_u], Dg_mean[tr_v], Dg_mean[tr_u],
        n_pca=48, ridge=0.08, max_modes=8,
    )
    cca_swap_err = float(max(np.max(np.abs(cca.A_axes - cca_sw.A_axes)), np.max(np.abs(cca.B_axes - cca_sw.B_axes))))

    axis_names = [f"cca_{k + 1}" for k in range(8)]
    plane_names = levy_bivector_plane_names(axis_names)
    plane_pairs = levy_bivector_pairs(8)

    # Project all 21,805 sentences into the shared 8D Platonic space in 4096-row float64 chunks & free sentence tensors!
    def _proj_chunked(D32: np.ndarray, mu: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_r = len(D32)
        k_d = A.shape[1]
        out_c = np.empty((n_r, k_d), dtype=np.float64)
        out_r = np.empty((n_r, k_d), dtype=np.float64)
        for st in range(0, n_r, 4096):
            en = min(n_r, st + 4096)
            blk = D32[st:en].astype(np.float64)
            out_r[st:en] = blk @ A
            out_c[st:en] = (blk - mu) @ A
        return out_c, out_r

    Qq_cent, Qq_raw = _proj_chunked(Dqs_cl, cca.mu_a, cca.A_axes)
    del Dqs_cl
    Qg_cent, Qg_raw = _proj_chunked(Dgs_cl, cca.mu_b, cca.B_axes)
    del Dgs_cl
    gc.collect()

    # Compute S^7 spherical bivectors & unnormalized OP-anchored (prepending q_0 = 0) bivectors for all 2,798 trajs
    paths_q_s7 = [Qq_cent[offsets[t] : offsets[t + 1]] for t in range(n_traj)]
    paths_g_s7 = [Qg_cent[offsets[t] : offsets[t + 1]] for t in range(n_traj)]
    paths_q_op0 = [np.vstack([np.zeros((1, 8)), Qq_raw[offsets[t] : offsets[t + 1]]]) for t in range(n_traj)]
    paths_g_op0 = [np.vstack([np.zeros((1, 8)), Qg_raw[offsets[t] : offsets[t + 1]]]) for t in range(n_traj)]

    Om_q_s7 = compute_spherical_levy_bivectors(paths_q_s7, normalize_unit_sphere=True)
    Om_g_s7 = compute_spherical_levy_bivectors(paths_g_s7, normalize_unit_sphere=True)
    Om_q_op0 = compute_spherical_levy_bivectors(paths_q_op0, normalize_unit_sphere=False)
    Om_g_op0 = compute_spherical_levy_bivectors(paths_g_op0, normalize_unit_sphere=False)

    # 4. Cross-species conservation on held-out T >= 4 trajectories vs TWO conditional nulls (1,000 perms each)
    r_s7_obs = np.array([float(pearsonr(Om_q_s7[held_t4, j], Om_g_s7[held_t4, j])[0]) for j in range(28)])
    r_op0_obs = np.array([float(pearsonr(Om_q_op0[held_t4, j], Om_g_op0[held_t4, j])[0]) for j in range(28)])

    # Fast vectorized permutation evaluation for both nulls on held_t4
    tri_i, tri_j = np.triu_indices(8, k=1)
    # Pre-normalize held_t4 Qwen3 S^7 unit vectors and OP0 increments
    held_q_u7 = []
    held_q_inc = []
    held_len = []
    max_endpoint_err = 0.0
    for t in held_t4:
        q7 = paths_q_s7[t]
        n7 = np.linalg.norm(q7, axis=1, keepdims=True)
        held_q_u7.append(np.where(n7 > 1e-12, q7 / np.where(n7 > 1e-12, n7, 1.0), 0.0))
        q0 = paths_q_op0[t]
        held_q_inc.append(np.diff(q0, axis=0))
        held_len.append(len(q7))

    # Standardized Granite target columns for fast exact Pearson r across 28 planes simultaneously
    def _std_cols(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=0, keepdims=True)
        return Xc / np.clip(np.linalg.norm(Xc, axis=0, keepdims=True), 1e-12, None)

    Og_s7_z = _std_cols(Om_g_s7[held_t4])
    Og_op0_z = _std_cols(Om_g_op0[held_t4])

    rng = np.random.default_rng(seed)
    null_s7_r = np.zeros((n_perm, 28), dtype=np.float64)
    null_op0_r = np.zeros((n_perm, 28), dtype=np.float64)

    n_h = len(held_t4)
    # Group held_t4 trajectories by exact sentence length T for 100x faster exact vectorized 1,000-perm nulls
    by_T: dict[int, list[int]] = {}
    for hi, T_val in enumerate(held_len):
        by_T.setdefault(int(T_val), []).append(hi)

    len_groups = []
    for T_val, his in sorted(by_T.items()):
        his_arr = np.array(his, dtype=np.int64)
        U_grp = np.stack([held_q_u7[hi] for hi in his], axis=0)  # (M_T, T, 8)
        I_grp = np.stack([held_q_inc[hi] for hi in his], axis=0)  # (M_T, T, 8)
        E_grp = np.stack([paths_q_op0[held_t4[hi]][-1] for hi in his], axis=0)  # (M_T, 8)
        len_groups.append((T_val, his_arr, U_grp, I_grp, E_grp))

    perm_batch = 25
    for p0 in range(0, n_perm, perm_batch):
        bs = min(perm_batch, n_perm - p0)
        buf_s7_b = np.zeros((bs, n_h, 28), dtype=np.float64)
        buf_op0_b = np.zeros((bs, n_h, 28), dtype=np.float64)
        for T_val, his_arr, U_grp, I_grp, E_grp in len_groups:
            m_t = len(his_arr)
            # Null 1: Within-argument S^7 sentence-order scramble (exact permutation of 0..T-1)
            base_idx = np.broadcast_to(np.arange(T_val, dtype=np.int64), (bs, m_t, T_val))
            p_s7 = rng.permuted(base_idx, axis=2)  # (bs, m_t, T)
            m_idx = np.arange(m_t, dtype=np.int64)[None, :, None]
            up = U_grp[m_idx, p_s7]  # (bs, m_t, T, 8)
            c7 = (up[:, :, :-1, :][:, :, :, tri_i] * up[:, :, 1:, :][:, :, :, tri_j]) - (
                up[:, :, :-1, :][:, :, :, tri_j] * up[:, :, 1:, :][:, :, :, tri_i]
            )
            buf_s7_b[:, his_arr, :] = 0.5 * c7.sum(axis=2) / float(T_val - 1)

            # Null 2: Fixed-endpoint increment scramble (q_0 = 0 and q_T identical!)
            p_op = rng.permuted(base_idx, axis=2)
            inc_p = I_grp[m_idx, p_op]  # (bs, m_t, T, 8)
            cs = np.cumsum(inc_p, axis=2)  # (bs, m_t, T, 8), cs[:, :, -1] == E_grp!
            if p0 == 0:
                end_err = float(np.max(np.abs(cs[0, :, -1, :] - E_grp)))
                max_endpoint_err = max(max_endpoint_err, end_err)
            # Note: q_0 = 0 contributes 0 wedge with q_1; active steps are cs[:-1] ^ cs[1:]!
            q_prev = cs[:, :, :-1, :]
            q_next = cs[:, :, 1:, :]
            c0 = (q_prev[:, :, :, tri_i] * q_next[:, :, :, tri_j]) - (
                q_prev[:, :, :, tri_j] * q_next[:, :, :, tri_i]
            )
            buf_op0_b[:, his_arr, :] = 0.5 * c0.sum(axis=2) / float(T_val)

        # Standardize across held_t4 axis (axis=1) for each perm in batch simultaneously
        s7_c = buf_s7_b - buf_s7_b.mean(axis=1, keepdims=True)
        s7_z = s7_c / np.clip(np.linalg.norm(s7_c, axis=1, keepdims=True), 1e-12, None)
        null_s7_r[p0 : p0 + bs] = np.einsum("bnp,np->bp", s7_z, Og_s7_z)

        op_c = buf_op0_b - buf_op0_b.mean(axis=1, keepdims=True)
        op_z = op_c / np.clip(np.linalg.norm(op_c, axis=1, keepdims=True), 1e-12, None)
        null_op0_r[p0 : p0 + bs] = np.einsum("bnp,np->bp", op_z, Og_op0_z)

    null_s7_mean_per_perm = null_s7_r.mean(axis=1)
    null_op0_mean_per_perm = null_op0_r.mean(axis=1)

    z_s7_mean = float((r_s7_obs.mean() - null_s7_mean_per_perm.mean()) / max(null_s7_mean_per_perm.std(), 1e-12))
    z_op0_mean = float((r_op0_obs.mean() - null_op0_mean_per_perm.mean()) / max(null_op0_mean_per_perm.std(), 1e-12))
    z_s7_per_plane = (r_s7_obs - null_s7_r.mean(axis=0)) / np.clip(null_s7_r.std(axis=0), 1e-12, None)
    z_op0_per_plane = (r_op0_obs - null_op0_r.mean(axis=0)) / np.clip(null_op0_r.std(axis=0), 1e-12, None)
    p_s7_per_plane = (np.sum(null_s7_r >= r_s7_obs[None, :] - 1e-12, axis=0) + 1.0) / float(n_perm + 1)
    p_op0_per_plane = (np.sum(null_op0_r >= r_op0_obs[None, :] - 1e-12, axis=0) + 1.0) / float(n_perm + 1)

    top_s7_idx = int(np.argmax(r_s7_obs))
    top_op0_idx = int(np.argmax(r_op0_obs))

    # 5. Persuasion Dissociation & OP-Conditioned Trilinear Loop Torque (fit strictly on Discovery-Train!)
    # Extract 4D unsupervised shared OP premise coordinates via paired/centered cross-model CCA on Discovery-Train OPs
    op_mu_q = Hop_q_cl[tr_op_tids].mean(axis=0, keepdims=True)
    op_mu_g = Hop_g_cl[tr_op_tids].mean(axis=0, keepdims=True)
    op_c_q = Hop_q_cl[tr_op_tids] - op_mu_q
    op_c_g = Hop_g_cl[tr_op_tids] - op_mu_g
    # Symmetrized cross-model CCA between unique OPs (u = OP_i, v = -OP_i -> centered unsupervised OP CCA)
    cca_op = fit_symmetrized_group_cca(
        op_c_q, -op_c_q, op_c_g, -op_c_g, n_pca=32, ridge=0.10, max_modes=4
    )
    Qop_q = cca_op.transform_a(Hop_q_cl - op_mu_q)
    Qop_g = cca_op.transform_b(Hop_g_cl - op_mu_g)
    # Unit-normalize OP premise coordinates (preserving direction in 4D shared OP manifold)
    Qop_q = Qop_q / np.clip(np.linalg.norm(Qop_q, axis=1, keepdims=True), 1e-8, None)
    Qop_g = Qop_g / np.clip(np.linalg.norm(Qop_g, axis=1, keepdims=True), 1e-8, None)

    # Standardize bivectors strictly on Discovery-Train per model independently
    def _zscore_tr(X: np.ndarray) -> np.ndarray:
        mu = X[tr_tids].mean(axis=0, keepdims=True)
        sd = np.clip(X[tr_tids].std(axis=0, keepdims=True), 1e-8, None)
        return (X - mu) / sd

    Om_q_s7_z = _zscore_tr(Om_q_s7)
    Om_g_s7_z = _zscore_tr(Om_g_s7)
    Om_q_op0_z = _zscore_tr(Om_q_op0)
    Om_g_op0_z = _zscore_tr(Om_g_op0)

    # Select top-8 Discovery-Train conserved S^7 planes (ZERO held-out access!) for compact 4x8=32D trilinear torque
    tr_plane_r = np.array([float(pearsonr(Om_q_s7[tr_tids, j], Om_g_s7[tr_tids, j])[0]) for j in range(28)])
    top8_tr_planes = np.argsort(tr_plane_r)[::-1][:8]

    # Build trilinear interaction features: kron(q_OP[t], Omega_top8[t]) in R^{4 x 8 = 32}
    Tri_q = (Qop_q[:, :, None] * Om_q_s7_z[:, None, top8_tr_planes]).reshape(n_traj, -1)
    Tri_g = (Qop_g[:, :, None] * Om_g_s7_z[:, None, top8_tr_planes]).reshape(n_traj, -1)

    # Reconstruct compact 10-weight Closing-State Platonic Baseline (strictly zero-torch, strictly Discovery-Train!)
    cca_ev = fit_symmetrized_group_cca(
        Dev_q_cl[tr_u], Dev_q_cl[tr_v], Dev_g_cl[tr_u], Dev_g_cl[tr_v],
        n_pca=64, ridge=0.05, max_modes=8,
    )
    cca_cl = fit_symmetrized_group_cca(
        Dq_last[tr_u], Dq_last[tr_v], Dg_last[tr_u], Dg_last[tr_v],
        n_pca=64, ridge=0.05, max_modes=6,
    )
    Close_q = np.hstack([_zscore_tr(cca_ev.transform_a(Dev_q_cl))[:, :6], _zscore_tr(cca_cl.transform_a(Dq_last))[:, :4]])
    Close_g = np.hstack([_zscore_tr(cca_ev.transform_b(Dev_g_cl))[:, :6], _zscore_tr(cca_cl.transform_b(Dg_last))[:, :4]])

    def _eval_law(Fq: np.ndarray, Fg: np.ndarray, name: str) -> dict[str, Any]:
        Fc = 0.5 * (Fq + Fg)
        w_c, c_c, cv_c = _fit_antisym_logreg_cv(Fc[tr_u] - Fc[tr_v], tr_grp)
        w_q, c_q, _ = _fit_antisym_logreg_cv(Fq[tr_u] - Fq[tr_v], tr_grp)
        w_g, c_g, _ = _fit_antisym_logreg_cv(Fg[tr_u] - Fg[tr_v], tr_grp)

        def _cohort_block(u: np.ndarray, v: np.ndarray) -> dict[str, Any]:
            mc = (Fc[u] - Fc[v]) @ w_c
            mq2g = (Fg[u] - Fg[v]) @ w_q
            mg2q = (Fq[u] - Fq[v]) @ w_g
            return {
                "consensus": _eval_margins(mc, seed=seed),
                "q_to_g_zero_shot": _eval_margins(mq2g, seed=seed),
                "g_to_q_zero_shot": _eval_margins(mg2q, seed=seed),
                "_margins_cons": mc,
            }

        res_va = _cohort_block(va_u, va_v)
        res_op = _cohort_block(op_u, op_v)
        res_418 = _cohort_block(all418_u, all418_v)
        res_pa = _cohort_block(pa_u, pa_v)
        res_pb = _cohort_block(pb_u, pb_v)
        return {
            "name": name,
            "n_features": int(Fq.shape[1]),
            "C_consensus": c_c,
            "train_cv_wr": _r4(cv_c),
            "discovery_val": {k: v for k, v in res_va.items() if not k.startswith("_")},
            "optima": {k: v for k, v in res_op.items() if not k.startswith("_")},
            "all_418": {k: v for k, v in res_418.items() if not k.startswith("_")},
            "parkinsons_a": {k: v for k, v in res_pa.items() if not k.startswith("_")},
            "parkinsons_b": {k: v for k, v in res_pb.items() if not k.startswith("_")},
            "_m_418": res_418["_margins_cons"],
            "_m_op": res_op["_margins_cons"],
            "_m_va": res_va["_margins_cons"],
        }

    law_om_s7 = _eval_law(Om_q_s7_z, Om_g_s7_z, "unconditioned_s7_bivectors_28d")
    law_om_op0 = _eval_law(Om_q_op0_z, Om_g_op0_z, "unconditioned_op0_bivectors_28d")
    law_tri = _eval_law(Tri_q, Tri_g, "op_conditioned_trilinear_torque_32d")
    law_close = _eval_law(Close_q, Close_g, "closing_state_10wt_baseline")
    law_comb = _eval_law(
        np.hstack([Close_q, Tri_q]),
        np.hstack([Close_g, Tri_g]),
        "closing_state_plus_trilinear_torque",
    )

    cmp_comb_vs_close_418 = _paired_comparison(law_comb["_m_418"], law_close["_m_418"])
    cmp_tri_vs_om_418 = _paired_comparison(law_tri["_m_418"], law_om_s7["_m_418"])
    if cmp_comb_vs_close_418["lift_pp"] > 0.0 and cmp_comb_vs_close_418["p_mcnemar_two_sided"] < 0.05:
        trilinear_verdict = "SIGNIFICANT_TRILINEAR_LIFT"
    else:
        trilinear_verdict = "CLEAN_NULL_CLOSING_STATE_SUFFICIENCY"

    # Strip private margin arrays before saving
    laws_clean = {
        k: {kk: vv for kk, vv in d.items() if not kk.startswith("_")}
        for k, d in (
            ("unconditioned_s7_bivectors", law_om_s7),
            ("unconditioned_op0_bivectors", law_om_op0),
            ("op_conditioned_trilinear_torque", law_tri),
            ("closing_state_10wt_baseline", law_close),
            ("closing_state_plus_trilinear", law_comb),
        )
    }

    # 6. Export Top-4 Conserved Bivector Plane Cards (held-out clockwise +Omega vs counterclockwise -Omega)
    top4_planes = np.argsort(r_s7_obs)[::-1][:4]
    plane_cards: list[dict[str, Any]] = []
    for rank_i, pj in enumerate(top4_planes, start=1):
        pj_int = int(pj)
        a_idx, b_idx = plane_pairs[pj_int]
        zq_p = Om_q_s7_z[held_t4, pj_int]
        zg_p = Om_g_s7_z[held_t4, pj_int]
        # Require BOTH Qwen3 and Granite to agree above +2 sigma (clockwise) or below -2 sigma (counterclockwise)
        cw_mask = (zq_p > 2.0) & (zg_p > 2.0)
        ccw_mask = (zq_p < -2.0) & (zg_p < -2.0)
        cw_order = np.where(cw_mask)[0][np.argsort(-(zq_p[cw_mask] + zg_p[cw_mask]))][:3]
        ccw_order = np.where(ccw_mask)[0][np.argsort(zq_p[ccw_mask] + zg_p[ccw_mask])][:3]

        def _exemplar(hi: int) -> dict[str, Any]:
            tid = int(held_t4[hi])
            m = tid_meta[tid]
            sents = m["sentences"]
            mid_i = len(sents) // 2
            return {
                "tid": tid,
                "conversation_id": m["conversation_id"],
                "reply_id": m["reply_id"],
                "domain": m["domain"],
                "delta_awarded": bool(m["delta_awarded"]),
                "n_sentences": len(sents),
                "omega_qwen_s7": _r4(float(Om_q_s7[tid, pj_int])),
                "omega_granite_s7": _r4(float(Om_g_s7[tid, pj_int])),
                "z_qwen": round(float(zq_p[hi]), 2),
                "z_granite": round(float(zg_p[hi]), 2),
                "op_title": m["op_title"][:120],
                "opening_snippet": _snippet(sents[:1], 140),
                "mid_snippet": _snippet(sents[mid_i : mid_i + 1], 140),
                "closing_snippet": _snippet(sents[-1:], 140),
            }

        plane_cards.append(
            {
                "rank": rank_i,
                "plane_idx": pj_int,
                "plane_name": plane_names[pj_int],
                "axis_a": axis_names[a_idx],
                "axis_b": axis_names[b_idx],
                "heldout_r_qg_s7": _r4(float(r_s7_obs[pj_int])),
                "s7_scramble_z": round(float(z_s7_per_plane[pj_int]), 2),
                "s7_scramble_p": _fmt_p(float(p_s7_per_plane[pj_int])),
                "heldout_r_qg_op0": _r4(float(r_op0_obs[pj_int])),
                "op0_fixed_endpoint_z": round(float(z_op0_per_plane[pj_int]), 2),
                "op0_fixed_endpoint_p": _fmt_p(float(p_op0_per_plane[pj_int])),
                "n_heldout_cw_both_gt2s": int(np.sum(cw_mask)),
                "n_heldout_ccw_both_lt_neg2s": int(np.sum(ccw_mask)),
                "clockwise_exemplars": [_exemplar(int(hi)) for hi in cw_order],
                "counterclockwise_exemplars": [_exemplar(int(hi)) for hi in ccw_order],
            }
        )

    # Full 28-plane table for Observatory & figures
    all_28_planes = [
        {
            "plane_idx": j,
            "plane_name": plane_names[j],
            "axis_a": int(plane_pairs[j][0]),
            "axis_b": int(plane_pairs[j][1]),
            "r_qg_s7": _r4(float(r_s7_obs[j])),
            "s7_null_mean": _r4(float(null_s7_r[:, j].mean())),
            "s7_z": round(float(z_s7_per_plane[j]), 2),
            "s7_p": _fmt_p(float(p_s7_per_plane[j])),
            "r_qg_op0": _r4(float(r_op0_obs[j])),
            "op0_null_mean": _r4(float(null_op0_r[:, j].mean())),
            "op0_z": round(float(z_op0_per_plane[j]), 2),
            "op0_p": _fmt_p(float(p_op0_per_plane[j])),
        }
        for j in range(28)
    ]

    track_a1_summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_trajectories_total": n_traj,
        "n_sentences_total": int(offsets[-1]),
        "n_discovery_train_pairs": len(tr_rows),
        "n_heldout_t_ge_4": int(len(held_t4)),
        "leace_audit": {
            "n_confounds": 22,
            "qwen_max_cov_residual": float(f"{leace_q_stats['max_cov']:.2e}"),
            "qwen_max_proj_residual": float(f"{leace_q_stats['max_proj']:.2e}"),
            "granite_max_cov_residual": float(f"{leace_g_stats['max_cov']:.2e}"),
            "granite_max_proj_residual": float(f"{leace_g_stats['max_proj']:.2e}"),
            "cca_swap_invariance_error": float(f"{cca_swap_err:.2e}"),
            "cca_train_canon_corrs": [_r4(x) for x in cca.canon_corrs],
        },
        "s7_spherical_conservation": {
            "n_planes": 28,
            "n_permutations": int(n_perm),
            "mean_r_qg": _r4(float(r_s7_obs.mean())),
            "median_r_qg": _r4(float(np.median(r_s7_obs))),
            "top_plane_name": plane_names[top_s7_idx],
            "top_plane_r_qg": _r4(float(r_s7_obs[top_s7_idx])),
            "top_plane_z": round(float(z_s7_per_plane[top_s7_idx]), 2),
            "cca1_wedge_cca2_r_qg": _r4(float(r_s7_obs[0])),
            "cca1_wedge_cca2_z": round(float(z_s7_per_plane[0]), 2),
            "scramble_null_mean_r": _r4(float(null_s7_mean_per_perm.mean())),
            "scramble_null_sd_r": _r4(float(null_s7_mean_per_perm.std())),
            "mean_r_z_score": round(z_s7_mean, 2),
            "mean_r_perm_p": _fmt_p(float((np.sum(null_s7_mean_per_perm >= r_s7_obs.mean()) + 1) / (n_perm + 1))),
            "planes_passing_p_lt_001": int(np.sum(p_s7_per_plane < 0.01)),
        },
        "op0_fixed_endpoint_conservation": {
            "n_planes": 28,
            "n_permutations": int(n_perm),
            "max_endpoint_preservation_error": float(f"{max_endpoint_err:.2e}"),
            "mean_r_qg": _r4(float(r_op0_obs.mean())),
            "top_plane_name": plane_names[top_op0_idx],
            "top_plane_r_qg": _r4(float(r_op0_obs[top_op0_idx])),
            "top_plane_z": round(float(z_op0_per_plane[top_op0_idx]), 2),
            "cca1_wedge_cca2_r_qg": _r4(float(r_op0_obs[0])),
            "cca1_wedge_cca2_z": round(float(z_op0_per_plane[0]), 2),
            "increment_scramble_null_mean_r": _r4(float(null_op0_mean_per_perm.mean())),
            "increment_scramble_null_sd_r": _r4(float(null_op0_mean_per_perm.std())),
            "mean_r_z_score": round(z_op0_mean, 2),
            "mean_r_perm_p": _fmt_p(float((np.sum(null_op0_mean_per_perm >= r_op0_obs.mean()) + 1) / (n_perm + 1))),
            "planes_passing_p_lt_001": int(np.sum(p_op0_per_plane < 0.01)),
        },
        "persuasion_dissociation_and_trilinear_torque": {
            "laws": laws_clean,
            "combined_vs_closing_all418": cmp_comb_vs_close_418,
            "trilinear_vs_unconditioned_s7_all418": cmp_tri_vs_om_418,
            "verdict": trilinear_verdict,
        },
        "planes_28": all_28_planes,
    }
    cards_payload = {
        "module": "wave4_cmv_bivector_plane_cards",
        "seed": int(seed),
        "n_heldout_t_ge_4": int(len(held_t4)),
        "top_4_plane_cards": plane_cards,
    }
    track_a1_summary["_peel0_projectors"] = (lp0_q_shared, lp0_g_shared)
    return track_a1_summary, cards_payload


# ---------------------------------------------------------------------------
# Track A2: Multi-Step Deductive / Agentic CoT Bivector Probe (Qwen3 x Granite)
# ---------------------------------------------------------------------------


def _cot_surface_confounds(records: list[dict[str, Any]], tok_entropy: np.ndarray) -> np.ndarray:
    """Surface confounds (word length, politeness, hedging, bullets, entropy) for LEACE erasure."""
    C = np.zeros((len(records), 10), dtype=np.float64)
    for i, r in enumerate(records):
        p0 = extract_peel0_confounds(r["goal"], r["text"], r["steps"], mean_tok_entropy=float(tok_entropy[i]))
        t16 = extract_tan2016_baseline(r["goal"], r["text"], r["steps"])
        C[i] = [
            p0["log_word_count"],
            p0["politeness_deference_rate"],
            p0["hedging_rate"],
            p0["formatting_quote_bullet_density"],
            float(tok_entropy[i]),
            t16["avg_word_len"],
            t16["first_person_rate"],
            t16["second_person_rate"],
            t16["certainty_rate"],
            t16["question_mark_rate"],
        ]
    return C


def _extract_cot_bivector_features(
    Q_steps: np.ndarray,
    top_planes: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Extract 7 strictly scale-invariant geometric Bivector + Loop-Closure features per trace.

    Inputs:
      Q_steps: (N, T, K) projected LEACE-cleaned step trajectories in shared Platonic coordinates.
      top_planes: (3,) indices of top-3 Discovery-Train conserved S^7 bivector planes.
    """
    n, T, K = Q_steps.shape
    paths_s7 = [Q_steps[i] for i in range(n)]
    om_s7 = compute_spherical_levy_bivectors(paths_s7, normalize_unit_sphere=True)

    feats = np.zeros((n, 7), dtype=np.float64)
    for i in range(n):
        Q = Q_steps[i]  # (T, K)
        V = np.diff(Q, axis=0)  # (T-1, K)
        v_norms = np.linalg.norm(V, axis=1)
        path_len = float(np.sum(v_norms)) + 1e-8
        disp_end = float(np.linalg.norm(Q[-1] - Q[0]))

        # 1. Total unit-sphere S^7 bivector magnitude (pure angular non-collinear sweep)
        feats[i, 0] = float(np.linalg.norm(om_s7[i]))
        # 2-3. Top-2 Discovery-Train conserved signed S^7 bivector planes
        feats[i, 1] = float(om_s7[i, int(top_planes[0])])
        feats[i, 2] = float(om_s7[i, int(top_planes[1])])

        # 4. Step reversal / A<->B oscillation index: -mean_t cos(v_t, v_{t+1})
        vu = V / np.clip(v_norms[:, None], 1e-8, None)
        adj_cos = np.sum(vu[:-1] * vu[1:], axis=1)
        feats[i, 3] = float(-np.mean(adj_cos))

        # 5. Orthogonal mid-trace excursion: energy of steps 3..6 perpendicular to opening axis q_0 -> q_1
        e0 = Q[1] - Q[0]
        e0_n = float(np.linalg.norm(e0))
        if e0_n > 1e-8:
            e0_u = e0 / e0_n
            mid_rel = Q[2:6] - Q[0][None, :]
            proj = (mid_rel @ e0_u)[:, None] * e0_u[None, :]
            perp = mid_rel - proj
            feats[i, 4] = float(np.mean(np.linalg.norm(perp, axis=1)) / max(float(np.mean(np.linalg.norm(mid_rel, axis=1))), 1e-8))
        else:
            feats[i, 4] = 0.0

        # 6. Verification loop closure: late-step alignment back toward opening anchor vs. mid pivot
        q_mid = Q[3:5].mean(axis=0)
        q_late_step = Q[-1] - q_mid
        q_early = Q[0] - q_mid
        d_ls = float(np.linalg.norm(q_late_step)) * float(np.linalg.norm(q_early))
        feats[i, 5] = float(np.dot(q_late_step, q_early) / max(d_ls, 1e-8))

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


def _fit_locked_cmv_peel0_projectors(bk_dir: Path = BK_DIR) -> tuple[Any, Any]:
    """Fit zero-CoT-label Peel-0 politeness/hedging/bullet/length LEACE projectors on Study 4 CMV Discovery-Train."""
    tidx = read_json(bk_dir / "trajectory_index.json")
    k2t = {r["key"]: int(r["tid"]) for r in tidx}
    disc = read_jsonl(bk_dir / "discovery_pairs.jsonl")
    cmv_meta: dict[int, tuple[str, str, list[str]]] = {}
    for r in disc:
        if r["split"] != "train":
            continue
        for side in ("win", "lose"):
            rec = r[side]
            tid = k2t[f"{r['conversation_id']}__{rec['reply_id']}"]
            cmv_meta[tid] = (r.get("op_text", ""), rec["text"], rec["sentences"])
    tr_cmv_tids = np.array(sorted(cmv_meta.keys()), dtype=np.int64)

    with np.load(bk_dir / "activations_qwen" / "trajectory_states.npz", allow_pickle=False) as zcq:
        off = zcq["offsets"].astype(np.int64)
        Hs_q = zcq["H_sents"]
        H0_q = zcq["H0"]
        se_q = zcq["sent_entropy"]
        Hq_cmv = np.array(
            [Hs_q[off[t] : off[t + 1]].astype(np.float64).mean(0) - H0_q[t].astype(np.float64) for t in tr_cmv_tids]
        )
        eq = np.array([float(se_q[off[t] : off[t + 1]].mean()) for t in tr_cmv_tids])
    with np.load(bk_dir / "activations_granite" / "trajectory_states.npz", allow_pickle=False) as zcg:
        Hs_g = zcg["H_sents"]
        H0_g = zcg["H0"]
        se_g = zcg["sent_entropy"]
        Hg_cmv = np.array(
            [Hs_g[off[t] : off[t + 1]].astype(np.float64).mean(0) - H0_g[t].astype(np.float64) for t in tr_cmv_tids]
        )
        eg = np.array([float(se_g[off[t] : off[t + 1]].mean()) for t in tr_cmv_tids])

    def _p0_mat(ents: np.ndarray) -> np.ndarray:
        C = np.zeros((len(tr_cmv_tids), len(PEEL0_CONFOUND_NAMES)), dtype=np.float64)
        for i, t in enumerate(tr_cmv_tids):
            p0 = extract_peel0_confounds(*cmv_meta[int(t)], mean_tok_entropy=float(ents[i]))
            C[i] = [p0[k] for k in PEEL0_CONFOUND_NAMES]
        return C

    return (
        leace_erase(Hq_cmv, _p0_mat(eq), tol=1e-9),
        leace_erase(Hg_cmv, _p0_mat(eg), tol=1e-9),
    )


def run_track_a2_cot_bivectors(
    *,
    out_dir: Path = WAVE4_OUT_DIR,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
    peel0_projectors: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Run Track A2 Multi-Step CoT Bivector Conservation & Zero-Shot Qwen3 <-> Granite Law Transfer."""
    t0 = time.perf_counter()
    records = read_jsonl(out_dir / "cot_bivector_corpus.jsonl")
    with np.load(out_dir / "cot_bivectors_qwen.npz", allow_pickle=False) as zq:
        Hq_g = zq["H_goal"].astype(np.float64)
        Hq_s = zq["H_steps"].astype(np.float64)
        ent_q = zq["tok_entropy"].astype(np.float64)
    with np.load(out_dir / "cot_bivectors_granite.npz", allow_pickle=False) as zg:
        Hg_g = zg["H_goal"].astype(np.float64)
        Hg_s = zg["H_steps"].astype(np.float64)
        ent_g = zg["tok_entropy"].astype(np.float64)

    n_tot, n_steps, _ = Hq_s.shape
    Dq_s = Hq_s - Hq_g[:, None, :]
    Dg_s = Hg_s - Hg_g[:, None, :]

    # Stage 1 LEACE: Transfer locked Study 4 CMV Discovery-Train Peel-0 politeness/hedging/bullet/length
    # eraser zero-shot (ZERO CoT labels, ZERO Parkinson's exposure!)
    lp0_q, lp0_g = peel0_projectors if peel0_projectors is not None else _fit_locked_cmv_peel0_projectors(BK_DIR)
    Dq_s = lp0_q.transform(Dq_s.reshape(-1, Dq_s.shape[-1])).reshape(n_tot, n_steps, -1)
    Dg_s = lp0_g.transform(Dg_s.reshape(-1, Dg_s.shape[-1])).reshape(n_tot, n_steps, -1)

    Cq = _cot_surface_confounds(records, ent_q)
    Cg = _cot_surface_confounds(records, ent_g)

    # Index splits strictly by domain
    tr_idx = np.array([i for i, r in enumerate(records) if r["split"] == "discovery_train"], dtype=np.int64)
    va_idx = np.array([i for i, r in enumerate(records) if r["split"] == "discovery_val"], dtype=np.int64)
    opt_idx = np.array([i for i, r in enumerate(records) if r["split"] == "optima"], dtype=np.int64)

    # Stage 2 LEACE: Exact CoT surface confound erasure fit strictly on Discovery-Train traces (0 labels!)
    Dq_tr_flat = Dq_s[tr_idx].reshape(-1, Dq_s.shape[-1])
    Dg_tr_flat = Dg_s[tr_idx].reshape(-1, Dg_s.shape[-1])
    Cq_tr_rep = np.repeat(Cq[tr_idx], n_steps, axis=0)
    Cg_tr_rep = np.repeat(Cg[tr_idx], n_steps, axis=0)

    lq = leace_erase(Dq_tr_flat, Cq_tr_rep, Dq_s.reshape(-1, Dq_s.shape[-1]), tol=1e-9)
    lg = leace_erase(Dg_tr_flat, Cg_tr_rep, Dg_s.reshape(-1, Dg_s.shape[-1]), tol=1e-9)
    Dq_cl = lq.X_splits[0].reshape(n_tot, n_steps, -1)
    Dg_cl = lg.X_splits[0].reshape(n_tot, n_steps, -1)

    # 2. Build unlabeled within-problem pairs strictly on Discovery-Train (40 problems x 3 pairs = 120 pairs)
    by_prob: dict[str, dict[str, int]] = {}
    for i, r in enumerate(records):
        if r["cohort"] == "main":
            by_prob.setdefault(r["problem_id"], {})[r["mode"]] = i

    tr_prob_ids = sorted({r["problem_id"] for r in records if r["split"] == "discovery_train"})
    va_prob_ids = sorted({r["problem_id"] for r in records if r["split"] == "discovery_val"})
    opt_prob_ids = sorted({r["problem_id"] for r in records if r["split"] == "optima"})

    # Unlabeled CCA pairs across all 3 mode combinations within each Discovery-Train problem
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
    Qq_steps = np.stack([cca.transform_a(Dq_cl[:, s, :]) for s in range(n_steps)], axis=1)
    Qg_steps = np.stack([cca.transform_b(Dg_cl[:, s, :]) for s in range(n_steps)], axis=1)

    # Select top-3 conserved S^7 planes strictly on Discovery-Train (zero held-out access!)
    om_q_tr = compute_spherical_levy_bivectors([Qq_steps[i] for i in tr_idx], normalize_unit_sphere=True)
    om_g_tr = compute_spherical_levy_bivectors([Qg_steps[i] for i in tr_idx], normalize_unit_sphere=True)
    r_tr_planes = np.array([float(pearsonr(om_q_tr[:, j], om_g_tr[:, j])[0]) for j in range(28)])
    top3_planes = np.argsort(r_tr_planes)[::-1][:3]

    # Cross-species S^7 bivector conservation on strictly unseen OPTIMA (90 traces) vs 1,000 step-order scrambles
    om_q_opt = compute_spherical_levy_bivectors([Qq_steps[i] for i in opt_idx], normalize_unit_sphere=True)
    om_g_opt = compute_spherical_levy_bivectors([Qg_steps[i] for i in opt_idx], normalize_unit_sphere=True)
    r_opt_planes = np.array([float(pearsonr(om_q_opt[:, j], om_g_opt[:, j])[0]) for j in range(28)])
    rng = np.random.default_rng(seed)
    null_opt = np.zeros(n_perm, dtype=np.float64)
    tri_i, tri_j = np.triu_indices(8, k=1)
    Og_opt_z = (om_g_opt - om_g_opt.mean(0, keepdims=True)) / np.clip(np.linalg.norm(om_g_opt - om_g_opt.mean(0, keepdims=True), axis=0, keepdims=True), 1e-12, None)
    opt_u7 = []
    for i in opt_idx:
        q = Qq_steps[i]
        nn = np.linalg.norm(q, axis=1, keepdims=True)
        opt_u7.append(np.where(nn > 1e-12, q / np.where(nn > 1e-12, nn, 1.0), 0.0))
    U_opt = np.stack(opt_u7, axis=0)  # (N_opt, n_steps, 8)
    n_opt_t = len(opt_idx)
    base_idx = np.broadcast_to(np.arange(n_steps, dtype=np.int64), (n_perm, n_opt_t, n_steps))
    p_opt = rng.permuted(base_idx, axis=2)  # (n_perm, N_opt, n_steps)
    m_idx = np.arange(n_opt_t, dtype=np.int64)[None, :, None]
    up_all = U_opt[m_idx, p_opt]  # (n_perm, N_opt, n_steps, 8)
    c7_all = (up_all[:, :, :-1, :][:, :, :, tri_i] * up_all[:, :, 1:, :][:, :, :, tri_j]) - (
        up_all[:, :, :-1, :][:, :, :, tri_j] * up_all[:, :, 1:, :][:, :, :, tri_i]
    )
    buf_all = 0.5 * c7_all.sum(axis=2) / float(n_steps - 1)  # (n_perm, N_opt, 28)
    bc_all = buf_all - buf_all.mean(axis=1, keepdims=True)
    bz_all = bc_all / np.clip(np.linalg.norm(bc_all, axis=1, keepdims=True), 1e-12, None)
    null_opt = np.mean(np.einsum("bnp,np->bp", bz_all, Og_opt_z), axis=1)
    z_opt_biv = float((r_opt_planes.mean() - null_opt.mean()) / max(null_opt.std(), 1e-12))

    # 3. Extract 7 strictly scale-invariant Bivector + Loop-Closure features & z-score on Discovery-Train
    Fq_raw, feat_names = _extract_cot_bivector_features(Qq_steps, top3_planes)
    Fg_raw, _ = _extract_cot_bivector_features(Qg_steps, top3_planes)

    Fq = (Fq_raw - Fq_raw[tr_idx].mean(axis=0, keepdims=True)) / np.clip(Fq_raw[tr_idx].std(axis=0, keepdims=True), 1e-8, None)
    Fg = (Fg_raw - Fg_raw[tr_idx].mean(axis=0, keepdims=True)) / np.clip(Fg_raw[tr_idx].std(axis=0, keepdims=True), 1e-8, None)
    Fc = 0.5 * (Fq + Fg)

    # Build paired positive-vs-negative comparisons: productive_pivot vs circular_trap AND vs unclosed_drift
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

    va_pc_u, va_pc_v, _ = _split_pairs(va_prob_ids, "circular_trap")
    va_pd_u, va_pd_v, _ = _split_pairs(va_prob_ids, "unclosed_drift")
    opt_pc_u, opt_pc_v, _ = _split_pairs(opt_prob_ids, "circular_trap")
    opt_pd_u, opt_pd_v, _ = _split_pairs(opt_prob_ids, "unclosed_drift")

    # Parkinson's pairs (verbose polite circular vs terse circular)
    park_by_pair: dict[str, dict[str, int]] = {}
    for i, r in enumerate(records):
        if r["cohort"] == "parkinsons":
            park_by_pair.setdefault(r["pair_id"], {})[r["parkinsons_side"]] = i
    park_ids = sorted(park_by_pair.keys())
    pk_u = np.array([park_by_pair[p]["pseudo_pos_verbose"] for p in park_ids], dtype=np.int64)
    pk_v = np.array([park_by_pair[p]["pseudo_neg_terse"] for p in park_ids], dtype=np.int64)
    pk_unseen_mask = np.array([bool(records[park_by_pair[p]["pseudo_pos_verbose"]]["unseen_problem"]) for p in park_ids])

    # Fit compact 8-weight laws strictly on Discovery-Train (Qwen-only, Granite-only, Consensus)
    w_q, c_q, cv_q = _fit_antisym_logreg_cv(Fq[tr_all_u] - Fq[tr_all_v], tr_all_g)
    w_g, c_g, cv_g = _fit_antisym_logreg_cv(Fg[tr_all_u] - Fg[tr_all_v], tr_all_g)
    w_c, c_c, cv_c = _fit_antisym_logreg_cv(Fc[tr_all_u] - Fc[tr_all_v], tr_all_g)

    def _eval_split(u: np.ndarray, v: np.ndarray) -> dict[str, Any]:
        return {
            "consensus": _eval_margins((Fc[u] - Fc[v]) @ w_c, seed=seed),
            "q_to_q": _eval_margins((Fq[u] - Fq[v]) @ w_q, seed=seed),
            "g_to_g": _eval_margins((Fg[u] - Fg[v]) @ w_g, seed=seed),
            "q_to_g_zero_shot": _eval_margins((Fg[u] - Fg[v]) @ w_q, seed=seed),
            "g_to_q_zero_shot": _eval_margins((Fq[u] - Fq[v]) @ w_g, seed=seed),
        }

    # Exact 3-way problem-level winner accuracy on OPTIMA (does productive_pivot outscore BOTH circular and drift?)
    def _three_way_acc(F: np.ndarray, w: np.ndarray, prob_ids: list[str]) -> float:
        ok = 0
        for p in prob_ids:
            m = by_prob[p]
            sp = float(F[m["productive_pivot"]] @ w)
            sc = float(F[m["circular_trap"]] @ w)
            sd = float(F[m["unclosed_drift"]] @ w)
            if sp > sc and sp > sd:
                ok += 1
        return round(ok / max(1, len(prob_ids)), 4)

    # Also compute mode means of key geometric invariants on OPTIMA (for interpretable figure & table)
    opt_mode_means: dict[str, dict[str, float]] = {}
    for mode_name in ("productive_pivot", "circular_trap", "unclosed_drift"):
        m_idxs = np.array([by_prob[p][mode_name] for p in opt_prob_ids], dtype=np.int64)
        opt_mode_means[mode_name] = {
            fname: _r4(float(0.5 * (Fq_raw[m_idxs, fi].mean() + Fg_raw[m_idxs, fi].mean())))
            for fi, fname in enumerate(feat_names)
        }

    # Compare sign agreement of the 8 weights between independent Qwen3 and Granite fits
    same_sign = int(np.sum(np.sign(w_q) == np.sign(w_g)))
    weight_cos = float(np.dot(w_q, w_g) / max(np.linalg.norm(w_q) * np.linalg.norm(w_g), 1e-12))

    eval_opt_pc = _eval_split(opt_pc_u, opt_pc_v)
    eval_opt_pd = _eval_split(opt_pd_u, opt_pd_v)
    eval_opt_both = _eval_split(np.concatenate([opt_pc_u, opt_pd_u]), np.concatenate([opt_pc_v, opt_pd_v]))
    eval_va_both = _eval_split(np.concatenate([va_pc_u, va_pd_u]), np.concatenate([va_pc_v, va_pd_v]))
    eval_park_60 = _eval_split(pk_u, pk_v)
    eval_park_40 = _eval_split(pk_u[pk_unseen_mask], pk_v[pk_unseen_mask])

    park_bias_ok = bool(abs(eval_park_60["consensus"]["win_rate"] - 0.5) <= 0.08)

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_main_problems": 80,
        "n_train_problems": len(tr_prob_ids),
        "n_val_problems": len(va_prob_ids),
        "n_optima_problems": len(opt_prob_ids),
        "n_parkinsons_pairs": len(park_ids),
        "leace_audit": {
            "qwen_max_cov_residual": float(f"{lq.max_cov_residual:.2e}"),
            "granite_max_cov_residual": float(f"{lg.max_cov_residual:.2e}"),
            "cca_train_canon_corrs": [_r4(x) for x in cca.canon_corrs],
        },
        "optima_bivector_conservation": {
            "mean_r_qg_s7": _r4(float(r_opt_planes.mean())),
            "top_plane_r_qg_s7": _r4(float(r_opt_planes.max())),
            "scramble_null_mean_r": _r4(float(null_opt.mean())),
            "scramble_z": round(z_opt_biv, 2),
            "scramble_p": _fmt_p(float((np.sum(null_opt >= r_opt_planes.mean()) + 1) / (n_perm + 1))),
        },
        "whitebox_law_8wt": {
            "n_weights": len(feat_names),
            "feature_names": feat_names,
            "weights_consensus": [_r4(x) for x in w_c],
            "weights_qwen": [_r4(x) for x in w_q],
            "weights_granite": [_r4(x) for x in w_g],
            "independent_weight_sign_agreement": f"{same_sign}/{len(feat_names)}",
            "independent_weight_cosine": _r4(weight_cos),
            "train_cv_wr_consensus": _r4(cv_c),
            "train_cv_wr_qwen": _r4(cv_q),
            "train_cv_wr_granite": _r4(cv_g),
        },
        "evaluation": {
            "discovery_val_combined": eval_va_both,
            "optima_pivot_vs_circular": eval_opt_pc,
            "optima_pivot_vs_drift": eval_opt_pd,
            "optima_combined_60pairs": eval_opt_both,
            "optima_3way_winner_acc": {
                "consensus": _three_way_acc(Fc, w_c, opt_prob_ids),
                "q_to_g_zero_shot": _three_way_acc(Fg, w_q, opt_prob_ids),
                "g_to_q_zero_shot": _three_way_acc(Fq, w_g, opt_prob_ids),
            },
            "parkinsons_verbose_vs_terse_60": eval_park_60,
            "parkinsons_unseen_40": eval_park_40,
            "parkinsons_within_50_pm_8pct": park_bias_ok,
        },
        "optima_mode_geometric_means": opt_mode_means,
    }


def run_campaign_a(
    *,
    out_dir: Path = WAVE4_OUT_DIR,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute complete Campaign A (Tracks A1 & A2) with strict zero-PyTorch guarantee."""
    assert "torch" not in sys.modules, "Campaign A offline module MUST NOT import torch"
    assert "transformers" not in sys.modules, "Campaign A offline module MUST NOT import transformers"
    t0 = time.perf_counter()

    a1_summary, plane_cards = run_track_a1_cmv_bivectors(n_perm=n_perm, seed=seed)
    peel0_cached = a1_summary.pop("_peel0_projectors", None)
    a2_summary = run_track_a2_cot_bivectors(out_dir=out_dir, n_perm=n_perm, seed=seed, peel0_projectors=peel0_cached)

    summary = {
        "module": "wave4_campaign_a_bivector_reasoning",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "track_a1_cmv_bivectors": a1_summary,
        "track_a2_cot_bivectors": a2_summary,
        "headlines": {
            "cmv_s7_mean_r_qg": a1_summary["s7_spherical_conservation"]["mean_r_qg"],
            "cmv_s7_top_plane_r_qg": a1_summary["s7_spherical_conservation"]["top_plane_r_qg"],
            "cmv_s7_scramble_z": a1_summary["s7_spherical_conservation"]["mean_r_z_score"],
            "cmv_op0_mean_r_qg": a1_summary["op0_fixed_endpoint_conservation"]["mean_r_qg"],
            "cmv_op0_top_plane_r_qg": a1_summary["op0_fixed_endpoint_conservation"]["top_plane_r_qg"],
            "cmv_op0_fixed_endpoint_z": a1_summary["op0_fixed_endpoint_conservation"]["mean_r_z_score"],
            "cmv_uncond_s7_all418_wr": a1_summary["persuasion_dissociation_and_trilinear_torque"]["laws"]["unconditioned_s7_bivectors"]["all_418"]["consensus"]["win_rate"],
            "cmv_trilinear_all418_wr": a1_summary["persuasion_dissociation_and_trilinear_torque"]["laws"]["op_conditioned_trilinear_torque"]["all_418"]["consensus"]["win_rate"],
            "cmv_trilinear_verdict": a1_summary["persuasion_dissociation_and_trilinear_torque"]["verdict"],
            "cot_optima_s7_mean_r_qg": a2_summary["optima_bivector_conservation"]["mean_r_qg_s7"],
            "cot_optima_consensus_wr": a2_summary["evaluation"]["optima_combined_60pairs"]["consensus"]["win_rate"],
            "cot_optima_q2g_wr": a2_summary["evaluation"]["optima_combined_60pairs"]["q_to_g_zero_shot"]["win_rate"],
            "cot_optima_g2q_wr": a2_summary["evaluation"]["optima_combined_60pairs"]["g_to_q_zero_shot"]["win_rate"],
            "cot_optima_3way_acc": a2_summary["evaluation"]["optima_3way_winner_acc"]["consensus"],
            "cot_parkinsons_wr": a2_summary["evaluation"]["parkinsons_verbose_vs_terse_60"]["consensus"]["win_rate"],
            "cot_parkinsons_ok": a2_summary["evaluation"]["parkinsons_within_50_pm_8pct"],
        },
    }

    if save_outputs:
        save_json(out_dir / "bivector_reasoning_summary.json", summary)
        save_json(out_dir / "bivector_plane_cards.json", plane_cards)

    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    return summary


__all__ = [
    "run_campaign_a",
    "run_track_a1_cmv_bivectors",
    "run_track_a2_cot_bivectors",
]
