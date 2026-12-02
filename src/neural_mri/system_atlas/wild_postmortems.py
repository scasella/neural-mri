"""Stage 3: Offline Zero-PyTorch Stress Test of the Locked `neural-mri` Periodic Table & Discovery Probe
on Authentic Multi-Industry Real-World Incident Postmortems (`wild_postmortem_atlas`).

HARD INVARIANTS:
  - 100% offline, zero-network, ZERO PyTorch/transformers/peft/accelerate imports
    (`assert "torch" not in sys.modules` enforced at startup & exit).
  - Wall clock < 30.0 s, peak RSS <= 2.5 GB, locked `seed = 42`, bitwise deterministic.
  - 12 / 12 SHA-256 archive manifests verified bit-for-bit intact (11 existing + 12th discovery_probe).
  - ZERO refitting on wild labels: EVERY v1 Quotient projector, v1.1 Varnish-LEACE cleaner & 8-weight
    pure bilinear law, 6D M_rem conjugate quantum-number basis, P_{A1..A8}^perp residual projector,
    A2/A8/A6 isotope axis, and Study 5 velocity operator remains strictly locked to Study 5 Non-CS `tr_idx`.
  - Any domain centering or symmetric ZCA covariance whitening applied to wild incidents is strictly
    unsupervised (zero archetype / remedy labels).
"""

from __future__ import annotations

import math
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score, normalized_mutual_info_score

from neural_mri.system_atlas import (
    ROOT,
    PhaseMemoryProfiler,
    load_config,
    read_json,
    save_json,
)
from neural_mri.system_atlas.corpus_atlas import (
    ALL_DOMAINS,
    ARCHETYPE_SHORT,
    ARCHETYPES,
    DISCOVERY_DOMAINS,
    load_saved_corpus,
)
from neural_mri.system_atlas.counter_torque_v1_1 import (
    _derangement_perm,
    _mcnemar_or_paired_p,
    _pair_win_rate,
    build_pure_bilinear_features,
    fit_v1_1_counter_torque_system,
    score_whitebox_pairs,
)
from neural_mri.system_atlas.discovery_probe import (
    ARCH_LABELS_COMPACT,
    _canonical_and_procrustes,
    _canonical_svd,
    _domain_entropy_norm,
    _frob_cos,
    _row_normalize,
    spherical_kmeans,
)
from neural_mri.system_atlas.jargon_audit import WORD_RE
from neural_mri.system_atlas.wild_corpus_etl import (
    CUTOFF_DATE,
    DISCOVERY_PROBE_ARCHIVE_MANIFEST,
    INDUSTRIES,
    WILD_OUT_DIR,
    load_wild_corpus,
    snapshot_discovery_probe_manifest,
    verify_all_12_archives,
)

INDUSTRY_SHORT: dict[str, str] = {
    "Software_Cloud_SRE": "Software/SRE",
    "Medical_Device_Healthcare": "MedDevice",
    "Aviation_Transport": "Transport",
    "Energy_Industrial_Grid": "Energy/Grid",
}


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _excerpt_2sents(rec: dict[str, Any], *, masked: bool = False, max_chars: int = 280) -> str:
    sents = rec["sentences_masked"] if masked else rec["sentences_raw"]
    txt = " ".join(sents[:2])
    if len(txt) > max_chars:
        txt = txt[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return txt


# ---------------------------------------------------------------------------
# Strict Unsupervised Centering & Symmetric ZCA Whitening Helpers
# ---------------------------------------------------------------------------


def _unsupervised_industry_center(
    Q: np.ndarray,
    industries: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Strictly unlabeled per-industry origin centering."""
    Qc = np.asarray(Q, dtype=np.float64).copy()
    ind_arr = np.array(industries)
    means: dict[str, np.ndarray] = {}
    for ind in sorted(set(industries)):
        m = ind_arr == ind
        mu = Qc[m].mean(axis=0)
        means[ind] = mu
        Qc[m] -= mu[None, :]
    return Qc, means


def _unsupervised_directional_unit(
    Q: np.ndarray,
    industries: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Exact wild analogue of Study 5 `apply_directional_normalizer` (strictly unlabeled per industry)."""
    Qc, mu_by_ind = _unsupervised_industry_center(Q, industries)
    Qu = Qc / (np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-8)
    ind_arr = np.array(industries)
    mu_u_by_ind: dict[str, np.ndarray] = {}
    Qcu = Qu.copy()
    for ind in sorted(set(industries)):
        m = ind_arr == ind
        mu_u = Qu[m].mean(axis=0)
        mu_u_by_ind[ind] = mu_u
        Qcu[m] -= mu_u[None, :]
    return Qc, Qcu, mu_by_ind, mu_u_by_ind


def _symmetric_zca_whiten(
    X: np.ndarray,
    industries: list[str],
    *,
    ridge: float = 0.10,
    per_industry: bool = True,
) -> np.ndarray:
    """Strictly unlabeled symmetric ZCA whitening preserving locked coordinate orientation."""
    Xf = np.asarray(X, dtype=np.float64).copy()
    ind_arr = np.array(industries)
    d = Xf.shape[1]

    def _whiten_block(B: np.ndarray) -> np.ndarray:
        Bc = B - B.mean(axis=0, keepdims=True)
        n = max(len(Bc), 1)
        cov = (Bc.T @ Bc) / float(n)
        tr = max(float(np.trace(cov)) / max(d, 1), 1e-12)
        evals, evecs = np.linalg.eigh(cov + (ridge * tr) * np.eye(d))
        inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.clip(evals, 1e-12, None))) @ evecs.T
        return Bc @ inv_sqrt

    if per_industry:
        out = np.zeros_like(Xf)
        for ind in sorted(set(industries)):
            m = ind_arr == ind
            if int(np.sum(m)) >= d + 2:
                out[m] = _whiten_block(Xf[m])
            else:
                out[m] = Xf[m] - Xf[m].mean(axis=0, keepdims=True)
        return out
    return _whiten_block(Xf)


# ---------------------------------------------------------------------------
# Permutation & Bootstrap Statistical Engines
# ---------------------------------------------------------------------------


def _cross_species_alignment_with_perm(
    Zq: np.ndarray,
    Zg: np.ndarray,
    *,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute r_direct, r_proc, mean_cc + exact 5,000-permutation p-values."""
    Zq_f = np.asarray(Zq, dtype=np.float64)
    Zg_f = np.asarray(Zg, dtype=np.float64)
    n, d = Zq_f.shape
    cc, r_proc, r_direct = _canonical_and_procrustes(Zq_f, Zg_f)
    mean_cc = float(np.mean(cc))

    Zq_c = Zq_f - Zq_f.mean(axis=0, keepdims=True)
    Zg_c = Zg_f - Zg_f.mean(axis=0, keepdims=True)
    Qq, _ = np.linalg.qr(Zq_c, mode="reduced")
    Qg, _ = np.linalg.qr(Zg_c, mode="reduced")
    denom = max(float(np.linalg.norm(Zq_c) * np.linalg.norm(Zg_c)), 1e-15)
    Zq_n = Zq_c / max(float(np.linalg.norm(Zq_c)), 1e-15)
    Zg_n = Zg_c / max(float(np.linalg.norm(Zg_c)), 1e-15)

    rng = np.random.default_rng(seed)
    null_dir = np.zeros(n_perm, dtype=np.float64)
    null_proc = np.zeros(n_perm, dtype=np.float64)
    null_mcc = np.zeros(n_perm, dtype=np.float64)

    chunk = 1000
    for st in range(0, n_perm, chunk):
        sz = min(chunk, n_perm - st)
        pm = np.argsort(rng.random((sz, n)), axis=1)
        Zg_p = Zg_c[pm]  # (sz, n, d)
        C_pr = np.einsum("ni,pnj->pij", Zq_c, Zg_p)
        sv_pr = np.linalg.svd(C_pr, compute_uv=False)
        null_proc[st : st + sz] = np.sum(sv_pr, axis=1) / denom

        Zg_np = Zg_n[pm]
        null_dir[st : st + sz] = np.einsum("ni,pni->p", Zq_n, Zg_np)

        Qg_p = Qg[pm]
        C_cc = np.einsum("ni,pnj->pij", Qq, Qg_p)
        sv_cc = np.linalg.svd(C_cc, compute_uv=False)
        null_mcc[st : st + sz] = np.mean(np.clip(sv_cc, 0.0, 1.0), axis=1)

    p_dir = float((np.sum(null_dir >= r_direct - 1e-12) + 1) / (n_perm + 1))
    p_proc = float((np.sum(null_proc >= r_proc - 1e-12) + 1) / (n_perm + 1))
    p_mcc = float((np.sum(null_mcc >= mean_cc - 1e-12) + 1) / (n_perm + 1))

    return {
        "n": int(n),
        "dim": int(d),
        "r_direct": _r4(r_direct),
        "r_proc": _r4(r_proc),
        "mean_cc": _r4(mean_cc),
        "canonical_corrs": [_r4(x) for x in cc],
        "n_permutations": int(n_perm),
        "p_direct": _fmt_p(p_dir),
        "p_proc": _fmt_p(p_proc),
        "p_mean_cc": _fmt_p(p_mcc),
        "null_direct_sd": _r4(float(null_dir.std())),
        "null_proc_mean": _r4(float(null_proc.mean())),
        "null_mean_cc_mean": _r4(float(null_mcc.mean())),
    }


def _bootstrap_cutoff_diff(
    Zq: np.ndarray,
    Zg: np.ndarray,
    is_post: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap 95% CI on (Post-Cutoff minus Pre-Cutoff) alignment in r_direct and r_proc."""
    idx_post = np.where(is_post)[0]
    idx_pre = np.where(~is_post)[0]
    cc_po, rp_po, rd_po = _canonical_and_procrustes(Zq[idx_post], Zg[idx_post])
    cc_pr, rp_pr, rd_pr = _canonical_and_procrustes(Zq[idx_pre], Zg[idx_pre])

    rng = np.random.default_rng(seed)
    diffs_dir = np.zeros(n_boot, dtype=np.float64)
    diffs_proc = np.zeros(n_boot, dtype=np.float64)
    diffs_mcc = np.zeros(n_boot, dtype=np.float64)
    n_po, n_pr = len(idx_post), len(idx_pre)

    for b in range(n_boot):
        bp = idx_post[rng.integers(0, n_po, size=n_po)]
        br = idx_pre[rng.integers(0, n_pr, size=n_pr)]
        c_p, p_p, d_p = _canonical_and_procrustes(Zq[bp], Zg[bp])
        c_r, p_r, d_r = _canonical_and_procrustes(Zq[br], Zg[br])
        diffs_dir[b] = d_p - d_r
        diffs_proc[b] = p_p - p_r
        diffs_mcc[b] = float(np.mean(c_p) - np.mean(c_r))

    return {
        "n_pre": int(n_pr),
        "n_post": int(n_po),
        "pre_r_direct": _r4(rd_pr),
        "post_r_direct": _r4(rd_po),
        "diff_r_direct_post_minus_pre": _r4(rd_po - rd_pr),
        "ci95_diff_r_direct": [_r4(float(np.percentile(diffs_dir, 2.5))), _r4(float(np.percentile(diffs_dir, 97.5)))],
        "pre_r_proc": _r4(rp_pr),
        "post_r_proc": _r4(rp_po),
        "diff_r_proc_post_minus_pre": _r4(rp_po - rp_pr),
        "ci95_diff_r_proc": [_r4(float(np.percentile(diffs_proc, 2.5))), _r4(float(np.percentile(diffs_proc, 97.5)))],
        "pre_mean_cc": _r4(float(np.mean(cc_pr))),
        "post_mean_cc": _r4(float(np.mean(cc_po))),
        "diff_mean_cc_post_minus_pre": _r4(float(np.mean(cc_po) - np.mean(cc_pr))),
        "ci95_diff_mean_cc": [_r4(float(np.percentile(diffs_mcc, 2.5))), _r4(float(np.percentile(diffs_mcc, 97.5)))],
        "n_bootstrap": int(n_boot),
        "material_post_cutoff_drop_flag": bool((rd_po - rd_pr) < -0.08 or (rp_po - rp_pr) < -0.08),
    }


# ---------------------------------------------------------------------------
# Locked Study 5 Non-CS `tr_idx` Operator Loader (ZERO Wild Label Fitting!)
# ---------------------------------------------------------------------------


def load_locked_study5_operators(
    cfg: dict[str, Any],
    *,
    n_bootstrap_v1_1: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Load & reconstruct every locked Study 5 Non-CS tr_idx operator (zero wild exposure)."""
    v1_out = Path(cfg["out"])
    cases, parkinsons_a, _menus = load_saved_corpus(cfg)

    qa_keys = (
        "tr_idx", "va_idx", "opt_idx", "mu_a", "mu_b", "W_a", "W_b",
        "Q_conf_case_qwen", "Q_conf_case_granite",
        "beta_s1_qwen", "beta_s1_granite",
        "q_crisis_qwen", "q_crisis_granite", "q_crisis_consensus",
        "q_steps_qwen", "q_steps_granite",
        "x_post_clean_qwen", "x_post_clean_granite",
        "x_pa_post_clean_qwen", "x_pa_post_clean_granite",
        "priv_crisis_qwen", "priv_crisis_granite",
        "priv_post_qwen", "priv_post_granite",
    )
    with np.load(v1_out / "quotient_atlas_arrays.npz") as zf:
        qa = {k: zf[k].copy() for k in qa_keys}

    st_keys = ("H_sents", "H_rem", "H_pa", "tok_entropy_case", "tok_entropy_rem")
    with np.load(v1_out / "activations_qwen" / "atlas_states.npz") as zf:
        st_q = {k: zf[k].copy() for k in st_keys}
    with np.load(v1_out / "activations_granite" / "atlas_states.npz") as zf:
        st_g = {k: zf[k].copy() for k in st_keys}

    tr_idx = qa["tr_idx"]
    va_idx = qa["va_idx"]
    opt_idx = qa["opt_idx"]
    noncs_idx = np.concatenate([tr_idx, va_idx])
    arch_idx = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)
    dom_idx = np.array([ALL_DOMAINS.index(c["domain"]) for c in cases], dtype=np.int64)

    # 1. Exact locked v1.1 counter-torque system strictly on Study 5 Non-CS tr_idx (N=304)
    sys_fit = fit_v1_1_counter_torque_system(
        cases,
        st_q,
        st_g,
        qa,
        tr_idx,
        train_domains=DISCOVERY_DOMAINS,
        n_bootstrap=n_bootstrap_v1_1,
        seed=seed,
    )

    # 2. Locked M_rem (12x20) & M_post (12x12) + 6D Conjugate Quantum-Number SVD bases strictly on tr_idx
    def _compute_M(q: np.ndarray, d: np.ndarray) -> np.ndarray:
        diff = d[tr_idx, 0, :] - 0.5 * (d[tr_idx, 1, :] + d[tr_idx, 2, :])
        return (q[tr_idx].T @ diff) / float(len(tr_idx))

    Mr_q = _compute_M(sys_fit["qcu_q"], sys_fit["dqru_q"])
    Mr_g = _compute_M(sys_fit["qcu_g"], sys_fit["dqru_g"])
    Mr_c = _compute_M(sys_fit["qcu_c"], sys_fit["dqru_c"])

    Mp_q = _compute_M(sys_fit["qcu_q"], sys_fit["dqpu_q"])
    Mp_g = _compute_M(sys_fit["qcu_g"], sys_fit["dqpu_g"])
    Mp_c = _compute_M(sys_fit["qcu_c"], sys_fit["dqpu_c"])

    Ur_q, sr_q, Vr_q = _canonical_svd(Mr_q)
    Ur_g, sr_g, Vr_g = _canonical_svd(Mr_g)
    Ur_c, sr_c, Vr_c = _canonical_svd(Mr_c)

    # Align individual Q/G top-6 signs to consensus Ur_c/Vr_c so direct dot products are sign-consistent
    for k in range(12):
        if float(np.dot(Ur_q[:, k], Ur_c[:, k])) < 0.0:
            Ur_q[:, k] *= -1.0
            Vr_q[:, k] *= -1.0
        if float(np.dot(Ur_g[:, k], Ur_c[:, k])) < 0.0:
            Ur_g[:, k] *= -1.0
            Vr_g[:, k] *= -1.0

    # 3. Locked 8 Archetype Unit Centroids in 12D & 6D + tr_idx 6D standardization for barcodes
    Z6_s5_c = sys_fit["qcu_c"] @ Ur_c[:, :6]
    Z6_s5_q = sys_fit["qcu_q"] @ Ur_c[:, :6]
    Z6_s5_g = sys_fit["qcu_g"] @ Ur_c[:, :6]
    z6_mu_tr = Z6_s5_c[tr_idx].mean(axis=0)
    z6_sd_tr = np.clip(Z6_s5_c[tr_idx].std(axis=0), 1e-8, None)

    def _fit_arch_centroids(X: np.ndarray) -> np.ndarray:
        Xn = _row_normalize(X)
        C = np.stack([Xn[tr_idx][arch_idx[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
        return _row_normalize(C)

    C12_q = _fit_arch_centroids(sys_fit["qcu_q"])
    C12_g = _fit_arch_centroids(sys_fit["qcu_g"])
    C12_c = _fit_arch_centroids(sys_fit["qcu_c"])
    C6_q = _fit_arch_centroids(Z6_s5_q)
    C6_g = _fit_arch_centroids(Z6_s5_g)
    C6_c = _fit_arch_centroids(Z6_s5_c)

    # 4. Locked 5D Mendeleev Residual Subspace P_{A1..A8}^perp strictly on tr_idx
    def _fit_perp(qcu: np.ndarray) -> dict[str, Any]:
        C = np.stack([qcu[tr_idx][arch_idx[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
        M = C - C.mean(axis=0, keepdims=True)
        U, s, _ = np.linalg.svd(M.T, full_matrices=True)
        rank = int(np.sum(s > 1e-8))
        Q_arch = U[:, :rank]
        Q_perp = U[:, rank:]
        P_perp = Q_perp @ Q_perp.T
        return {
            "rank": rank,
            "perp_dim": int(Q_perp.shape[1]),
            "Q_arch": Q_arch,
            "Q_perp": Q_perp,
            "P_perp": P_perp,
            "max_orth_err": float(np.max(np.abs(Q_arch.T @ Q_perp))),
            "max_idem_err": float(np.max(np.abs(P_perp @ P_perp - P_perp))),
        }

    perp_q = _fit_perp(sys_fit["qcu_q"])
    perp_g = _fit_perp(sys_fit["qcu_g"])
    perp_c = _fit_perp(sys_fit["qcu_c"])

    # 5. Locked Study 5 Non-CS Mechanical Isotope Axes (A2, A8, A6) strictly from Study 5 Non-CS 48!
    noncs_mask = np.array([not bool(c["is_optima"]) for c in cases], dtype=bool)
    isotope_axes: dict[str, dict[str, Any]] = {}
    for aname in ("A2_Congestion_Thrashing", "A8_Cascading_Spillover", "A6_Buffer_Cliff_Collapse"):
        a = ARCHETYPES.index(aname)
        idx_ncs = np.where((arch_idx == a) & noncs_mask)[0]
        lq_ncs, Cq_ncs, _ = spherical_kmeans(sys_fit["qcu_q"][idx_ncs], 2, n_init=30, seed=seed + a)
        lg_ncs, Cg_ncs, _ = spherical_kmeans(sys_fit["qcu_g"][idx_ncs], 2, n_init=30, seed=seed + a)
        if float(np.mean(lq_ncs == lg_ncs)) < 0.5:
            lg_ncs = 1 - lg_ncs
            Cg_ncs = Cg_ncs[::-1]
        uq = _row_normalize(Cq_ncs[1] - Cq_ncs[0])
        ug = _row_normalize(Cg_ncs[1] - Cg_ncs[0])
        uc = _row_normalize(0.5 * (uq + ug))
        # Match polarity orientation to discovery_probe's full-64 isotope report so + / - labels match!
        idx_all = np.where(arch_idx == a)[0]
        lq_64, Cq_64, _ = spherical_kmeans(sys_fit["qcu_q"][idx_all], 2, n_init=30, seed=seed + a)
        u_ref = _row_normalize(Cq_64[1] - Cq_64[0])
        if float(np.dot(uq, u_ref)) < 0.0:
            uq, ug, uc = -uq, -ug, -uc
            Cq_ncs, Cg_ncs = Cq_ncs[::-1], Cg_ncs[::-1]
        isotope_axes[aname] = {
            "arch_idx": a,
            "u_q": uq,
            "u_g": ug,
            "u_c": uc,
            "C_q": Cq_ncs,
            "C_g": Cg_ncs,
            "noncs_axis_cos_qg": _r4(float(np.dot(uq, ug))),
        }

    # 6. Locked Study 5 Velocity Operator L_s5 = S_grad + J_curl strictly on tr_idx q_steps
    def _fit_s5_vel(q_steps: np.ndarray) -> dict[str, np.ndarray]:
        qs = np.asarray(q_steps, dtype=np.float64).copy()
        tr_m = np.zeros(len(cases), dtype=bool)
        tr_m[tr_idx] = True
        for d in range(8):
            md = dom_idx == d
            ref = (md & tr_m) if np.any(md & tr_m) else md
            qs[md] -= qs[ref].mean(axis=(0, 1), keepdims=True)
        X_tr = np.concatenate([qs[tr_idx, 0, :], qs[tr_idx, 1, :]], axis=0)
        Y_tr = np.concatenate([qs[tr_idx, 1, :] - qs[tr_idx, 0, :], qs[tr_idx, 2, :] - qs[tr_idx, 1, :]], axis=0)
        L_T, _, _, _ = np.linalg.lstsq(X_tr, Y_tr, rcond=None)
        L = L_T.T
        S = 0.5 * (L + L.T)
        J = 0.5 * (L - L.T)
        return {"L": L, "S_grad": S, "J_curl": J}

    vel_s5_q = _fit_s5_vel(qa["q_steps_qwen"])
    vel_s5_g = _fit_s5_vel(qa["q_steps_granite"])

    # Also build Q->G and G->Q shared-basis laws strictly on tr_idx (matching counter_torque_v1_1.py)
    tr_dom_groups = np.array([ALL_DOMAINS.index(cases[i]["domain"]) for i in tr_idx], dtype=np.int64)
    from neural_mri.system_atlas.counter_torque_v1_1 import fit_pure_bilinear_sparse_law

    F_q_sh, fnames = build_pure_bilinear_features(
        sys_fit["qcu_q"], sys_fit["dqpu_q"], sys_fit["dqru_q"], sys_fit["basis_c"],
        tr_idx=tr_idx, tr_groups=tr_dom_groups, use_oof_for_train=True,
    )
    F_g_sh, _ = build_pure_bilinear_features(
        sys_fit["qcu_g"], sys_fit["dqpu_g"], sys_fit["dqru_g"], sys_fit["basis_c"],
        tr_idx=tr_idx, tr_groups=tr_dom_groups, use_oof_for_train=True,
    )
    law_q_shared = fit_pure_bilinear_sparse_law(
        F_q_sh, fnames, tr_idx, tr_groups=tr_dom_groups, n_bootstrap=min(100, n_bootstrap_v1_1), seed=seed
    )
    law_g_shared = fit_pure_bilinear_sparse_law(
        F_g_sh, fnames, tr_idx, tr_groups=tr_dom_groups, n_bootstrap=min(100, n_bootstrap_v1_1), seed=seed
    )

    return {
        "s5_cases": cases,
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "opt_idx": opt_idx,
        "noncs_idx": noncs_idx,
        "arch_idx": arch_idx,
        "qa": qa,
        "sys_fit": sys_fit,
        "law_q_shared": law_q_shared,
        "law_g_shared": law_g_shared,
        "Mr_q": Mr_q,
        "Mr_g": Mr_g,
        "Mr_c": Mr_c,
        "Mp_q": Mp_q,
        "Mp_g": Mp_g,
        "Mp_c": Mp_c,
        "Ur_q": Ur_q,
        "sr_q": sr_q,
        "Vr_q": Vr_q,
        "Ur_g": Ur_g,
        "sr_g": sr_g,
        "Vr_g": Vr_g,
        "Ur_c": Ur_c,
        "sr_c": sr_c,
        "Vr_c": Vr_c,
        "Z6_s5_c": Z6_s5_c,
        "Z6_s5_q": Z6_s5_q,
        "Z6_s5_g": Z6_s5_g,
        "z6_mu_tr": z6_mu_tr,
        "z6_sd_tr": z6_sd_tr,
        "C12_q": C12_q,
        "C12_g": C12_g,
        "C12_c": C12_c,
        "C6_q": C6_q,
        "C6_g": C6_g,
        "C6_c": C6_c,
        "perp_q": perp_q,
        "perp_g": perp_g,
        "perp_c": perp_c,
        "isotope_axes": isotope_axes,
        "vel_s5_q": vel_s5_q,
        "vel_s5_g": vel_s5_g,
    }


# ---------------------------------------------------------------------------
# Unsupervised Wild Projection Through Locked Study 5 Operators
# ---------------------------------------------------------------------------


def project_wild_states_locked(
    records: list[dict[str, Any]],
    ws_q: dict[str, np.ndarray],
    ws_g: dict[str, np.ndarray],
    locked: dict[str, Any],
) -> dict[str, Any]:
    """Project wild hidden states through locked Study 5 v1 & v1.1 operators with ZERO wild label fitting."""
    qa = locked["qa"]
    sys_fit = locked["sys_fit"]
    industries = [r["industry"] for r in records]
    ind_arr = np.array(industries)
    n = len(records)

    def _project_model(mkey: str, ws: dict[str, np.ndarray]) -> dict[str, Any]:
        beta_s1 = float(qa[f"beta_s1_{mkey}"].ravel()[0])
        Q_conf = qa[f"Q_conf_case_{mkey}"].astype(np.float64)
        W = qa["W_a" if mkey == "qwen" else "W_b"].astype(np.float64)
        mu = qa["mu_a" if mkey == "qwen" else "mu_b"].astype(np.float64)
        cl_sh = sys_fit["cl_sh_q" if mkey == "qwen" else "cl_sh_g"]
        cl_po = sys_fit["cl_po_q" if mkey == "qwen" else "cl_po_g"]
        norm = sys_fit["norm_q" if mkey == "qwen" else "norm_g"]

        H_cr = ws["H_crisis_masked"].astype(np.float64)  # (N, d)
        H_base = ws["H_base_masked"].astype(np.float64)  # (N, d)
        has_base = ws["has_explicit_baseline"].astype(bool)
        H_qtr = ws["H_quarters_masked"].astype(np.float64)  # (N, 4, d)

        # Unsupervised industry mean anchor for incidents without an explicit baseline sentence
        h_anchor = np.zeros_like(H_cr)
        ind_means_h: dict[str, np.ndarray] = {}
        for ind in sorted(set(industries)):
            m = ind_arr == ind
            ind_means_h[ind] = H_cr[m].mean(axis=0)
        for i in range(n):
            h_anchor[i] = H_base[i] if has_base[i] else ind_means_h[industries[i]]

        def _leace_case(X: np.ndarray) -> np.ndarray:
            orig = X.shape
            Xf = X.reshape(-1, orig[-1])
            Xc = Xf - (Xf @ Q_conf) @ Q_conf.T
            return Xc.reshape(orig)

        # 1. Primary anchored crisis states (matching Study 5's x_crisis = h - beta_s1 * h_base)
        x_cr_raw = H_cr - beta_s1 * h_anchor
        x_cr_clean = _leace_case(x_cr_raw)
        q_raw_locked = (x_cr_clean - mu[None, :]) @ W  # (N, 12) raw Study 5 locked centering

        # 2. Pure unanchored ablation (no beta_s1 subtraction; pure industry centering)
        x_cr_noanchor = _leace_case(H_cr)
        q_noanchor_locked = (x_cr_noanchor - mu[None, :]) @ W
        q_noanchor_c, _ = _unsupervised_industry_center(q_noanchor_locked, industries)

        # 3. Unsupervised per-industry centering, directional unit vectors, & symmetric ZCA whitening
        q_ind_c, qcu, mu_q_ind, _ = _unsupervised_directional_unit(q_raw_locked, industries)
        q_ind_white = _symmetric_zca_whiten(q_ind_c, industries, ridge=0.10, per_industry=True)
        qcu_white = _row_normalize(q_ind_white)
        for ind in sorted(set(industries)):
            m = ind_arr == ind
            qcu_white[m] -= qcu_white[m].mean(axis=0, keepdims=True)

        # 4. Wild 4-quartile trajectory states in 12D Quotient space
        x_qtr_raw = H_qtr - beta_s1 * h_anchor[:, None, :]
        x_qtr_clean = _leace_case(x_qtr_raw)
        q_qtr_locked = (x_qtr_clean - mu[None, None, :]) @ W  # (N, 4, 12)
        q_qtr_c = q_qtr_locked.copy()
        for ind in sorted(set(industries)):
            m = ind_arr == ind
            q_qtr_c[m] -= q_qtr_c[m].mean(axis=(0, 1), keepdims=True)

        # 5. Raw vs. Entity-Masked subset projection (using IDENTICAL industry-mean anchor!)
        raw_idx = ws["raw_subset_idx"].astype(np.int64)
        H_cr_raw_sub = ws["H_crisis_raw"].astype(np.float64)
        raw_inds = [industries[int(i)] for i in raw_idx]
        # Project raw & masked symmetrically (without explicit-baseline mismatch across raw/masked)
        q_sub_raw_locked = (_leace_case(H_cr_raw_sub) - mu[None, :]) @ W
        q_sub_mask_locked = (_leace_case(H_cr[raw_idx]) - mu[None, :]) @ W
        q_sub_raw_c, _ = _unsupervised_industry_center(q_sub_raw_locked, raw_inds)
        q_sub_mask_c, _ = _unsupervised_industry_center(q_sub_mask_locked, raw_inds)

        # 6. Remedy continuations (Real_Action_Pairs & Synthetic_Placebo_Pairs) through locked v1.1 operators!
        rcca = sys_fit["rcca"]
        cc_w = sys_fit["rcca_cc_w"]

        def _transform_remedies(
            case_idx: np.ndarray, H_post: np.ndarray, H_shift: np.ndarray
        ) -> dict[str, np.ndarray]:
            n_p = len(case_idx)
            if n_p == 0:
                return {
                    "dq_post_raw": np.zeros((0, 2, 12)),
                    "dq_post_scaled": np.zeros((0, 2, 12)),
                    "dq_rem_scaled": np.zeros((0, 2, 20)),
                    "q_post_vc": np.zeros((0, 2, 12)),
                }
            # Post states: exact same chain as Study 5 (H_post - beta_s1 * h_anchor -> Q_conf -> cl_po -> W)
            x_po_r = H_post.astype(np.float64) - beta_s1 * h_anchor[case_idx, None, :]
            x_po_c = _leace_case(x_po_r)
            x_po_vc = cl_po.transform(x_po_c)
            q_po = (x_po_vc - mu[None, None, :]) @ W
            dq_po = q_po - q_raw_locked[case_idx, None, :]
            dq_po_s = (dq_po - norm["mu_dp"][None, None, :]) / norm["rms_dp"]

            # Shift states: exact same chain as Study 5 (H_shift -> cl_sh -> rcca * cc_w -> norm)
            x_sh_vc = cl_sh.transform(H_shift.astype(np.float64))
            if mkey == "qwen":
                dq_rem = rcca.transform_a(x_sh_vc.reshape(-1, x_sh_vc.shape[-1])).reshape(n_p, 2, -1) * cc_w
            else:
                dq_rem = rcca.transform_b(x_sh_vc.reshape(-1, x_sh_vc.shape[-1])).reshape(n_p, 2, -1) * cc_w
            dq_rem_s = (dq_rem - norm["mu_dr"][None, None, :]) / norm["rms_dr"]
            return {
                "dq_post_raw": dq_po,
                "dq_post_scaled": dq_po_s,
                "dq_rem_scaled": dq_rem_s,
                "q_post_vc": q_po,
            }

        rp_idx = ws["real_pair_case_idx"].astype(np.int64)
        sp_idx = ws["synth_pair_case_idx"].astype(np.int64)
        real_rem = _transform_remedies(rp_idx, ws["H_real_rem_post"], ws["H_real_rem_shift"])
        synth_rem = _transform_remedies(sp_idx, ws["H_synth_rem_post"], ws["H_synth_rem_shift"])

        return {
            "q_raw_locked": q_raw_locked,
            "q_noanchor_c": q_noanchor_c,
            "q_ind_c": q_ind_c,
            "qcu": qcu,
            "q_ind_white": q_ind_white,
            "qcu_white": qcu_white,
            "q_qtr_c": q_qtr_c,
            "raw_subset_idx": raw_idx,
            "q_sub_raw_c": q_sub_raw_c,
            "q_sub_mask_c": q_sub_mask_c,
            "rp_idx": rp_idx,
            "sp_idx": sp_idx,
            "real_rem": real_rem,
            "synth_rem": synth_rem,
        }

    pq = _project_model("qwen", ws_q)
    pg = _project_model("granite", ws_g)

    # Consensus projections (exact average of locked Qwen3 & Granite coordinates)
    q_raw_c = 0.5 * (pq["q_raw_locked"] + pg["q_raw_locked"])
    q_ind_c, qcu_c, _, _ = _unsupervised_directional_unit(q_raw_c, industries)
    q_white_c = 0.5 * (pq["q_ind_white"] + pg["q_ind_white"])
    qcu_white_c = _row_normalize(q_white_c)
    for ind in sorted(set(industries)):
        m = ind_arr == ind
        qcu_white_c[m] -= qcu_white_c[m].mean(axis=0, keepdims=True)

    # Consensus remedy shifts scaled through locked Study 5 consensus normalizer `norm_c`
    norm_c = sys_fit["norm_c"]

    def _cons_rem(key: str) -> dict[str, np.ndarray]:
        dq_po_c = 0.5 * (pq[key]["dq_post_raw"] + pg[key]["dq_post_raw"])
        dq_po_cs = (dq_po_c - norm_c["mu_dp"][None, None, :]) / norm_c["rms_dp"]
        # Reconstruct pre-norm consensus dq_rem from locked per-model scaled shifts
        dr_q = pq[key]["dq_rem_scaled"] * sys_fit["norm_q"]["rms_dr"] + sys_fit["norm_q"]["mu_dr"][None, None, :]
        dr_g = pg[key]["dq_rem_scaled"] * sys_fit["norm_g"]["rms_dr"] + sys_fit["norm_g"]["mu_dr"][None, None, :]
        dr_c = 0.5 * (dr_q + dr_g)
        dr_cs = (dr_c - norm_c["mu_dr"][None, None, :]) / norm_c["rms_dr"]
        return {
            "dq_post_raw": dq_po_c,
            "dq_post_scaled": dq_po_cs,
            "dq_rem_scaled": dr_cs,
        }

    return {
        "qwen": pq,
        "granite": pg,
        "consensus": {
            "q_raw_locked": q_raw_c,
            "q_ind_c": q_ind_c,
            "qcu": qcu_c,
            "q_ind_white": q_white_c,
            "qcu_white": qcu_white_c,
            "q_sub_raw_c": 0.5 * (pq["q_sub_raw_c"] + pg["q_sub_raw_c"]),
            "q_sub_mask_c": 0.5 * (pq["q_sub_mask_c"] + pg["q_sub_mask_c"]),
            "real_rem": _cons_rem("real_rem"),
            "synth_rem": _cons_rem("synth_rem"),
        },
    }


# ---------------------------------------------------------------------------
# Audit 1 — Wild Cross-Species Alignment & Anti-Memorization Gate
# ---------------------------------------------------------------------------


def run_audit1_alignment_and_antimemorization(
    records: list[dict[str, Any]],
    proj: dict[str, Any],
    locked: dict[str, Any],
    *,
    n_perm: int = 5000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit 1: 12D, 6D Quantum Numbers, 6D Complement alignment + Pre/Post Cutoff & Raw/Masked checks."""
    Ur_c = locked["Ur_c"]
    U6 = Ur_c[:, :6]
    Ucomp = Ur_c[:, 6:]
    is_post = np.array([bool(r["is_post_cutoff"]) for r in records], dtype=bool)
    industries = [r["industry"] for r in records]

    pq, pg = proj["qwen"], proj["granite"]
    regimes = {
        "raw_locked_centering": (pq["q_raw_locked"], pg["q_raw_locked"]),
        "industry_centered": (pq["q_ind_c"], pg["q_ind_c"]),
        "industry_centered_unit": (pq["qcu"], pg["qcu"]),
        "industry_centered_whitened": (pq["q_ind_white"], pg["q_ind_white"]),
        "unanchored_industry_centered": (pq["q_noanchor_c"], pg["q_noanchor_c"]),
    }

    regime_results: dict[str, Any] = {}
    for r_i, (rname, (Qq, Qg)) in enumerate(regimes.items()):
        regime_results[rname] = {
            "full_12D_quotient": _cross_species_alignment_with_perm(
                Qq, Qg, n_perm=n_perm, seed=seed + 10 * r_i + 1
            ),
            "quantum_6D_u1_to_u6": _cross_species_alignment_with_perm(
                Qq @ U6, Qg @ U6, n_perm=n_perm, seed=seed + 10 * r_i + 2
            ),
            "complement_6D_u7_to_u12": _cross_species_alignment_with_perm(
                Qq @ Ucomp, Qg @ Ucomp, n_perm=n_perm, seed=seed + 10 * r_i + 3
            ),
        }

    # Pre-Cutoff vs Strict Post-Cutoff Anti-Memorization Audit (primary = industry_centered)
    Qq_ic, Qg_ic = pq["q_ind_c"], pg["q_ind_c"]
    Qq_wh, Qg_wh = pq["q_ind_white"], pg["q_ind_white"]
    temporal_audit = {
        "cutoff_date": CUTOFF_DATE,
        "industry_centered": {
            "full_12D": _bootstrap_cutoff_diff(Qq_ic, Qg_ic, is_post, n_boot=n_boot, seed=seed + 101),
            "quantum_6D": _bootstrap_cutoff_diff(Qq_ic @ U6, Qg_ic @ U6, is_post, n_boot=n_boot, seed=seed + 102),
            "complement_6D": _bootstrap_cutoff_diff(Qq_ic @ Ucomp, Qg_ic @ Ucomp, is_post, n_boot=n_boot, seed=seed + 103),
            "post_cutoff_perm_6D": _cross_species_alignment_with_perm(
                (Qq_ic @ U6)[is_post], (Qg_ic @ U6)[is_post], n_perm=n_perm, seed=seed + 104
            ),
            "pre_cutoff_perm_6D": _cross_species_alignment_with_perm(
                (Qq_ic @ U6)[~is_post], (Qg_ic @ U6)[~is_post], n_perm=n_perm, seed=seed + 105
            ),
        },
        "industry_centered_whitened": {
            "full_12D": _bootstrap_cutoff_diff(Qq_wh, Qg_wh, is_post, n_boot=n_boot, seed=seed + 106),
            "quantum_6D": _bootstrap_cutoff_diff(Qq_wh @ U6, Qg_wh @ U6, is_post, n_boot=n_boot, seed=seed + 107),
        },
    }

    # Per-industry alignment breakdown (6D & 12D)
    per_industry_align: dict[str, Any] = {}
    ind_arr = np.array(industries)
    for ind in INDUSTRIES:
        m = ind_arr == ind
        _, rp12, rd12 = _canonical_and_procrustes(Qq_ic[m], Qg_ic[m])
        _, rp6, rd6 = _canonical_and_procrustes((Qq_ic @ U6)[m], (Qg_ic @ U6)[m])
        per_industry_align[ind] = {
            "n": int(np.sum(m)),
            "12D_r_direct": _r4(rd12),
            "12D_r_proc": _r4(rp12),
            "6D_r_direct": _r4(rd6),
            "6D_r_proc": _r4(rp6),
        }

    # Raw vs Entity-Masked Coordinate Sensitivity Audit
    raw_idx = pq["raw_subset_idx"]
    raw_is_post = is_post[raw_idx]

    def _pair_cos_stats(A: np.ndarray, B: np.ndarray) -> dict[str, Any]:
        An = _row_normalize(A)
        Bn = _row_normalize(B)
        cos = np.sum(An * Bn, axis=1)
        return {
            "n": int(len(cos)),
            "mean_cos": _r4(float(cos.mean())),
            "median_cos": _r4(float(np.median(cos))),
            "p10_cos": _r4(float(np.percentile(cos, 10))),
            "min_cos": _r4(float(cos.min())),
            "pre_cutoff_mean_cos": _r4(float(cos[~raw_is_post].mean())) if np.any(~raw_is_post) else 0.0,
            "post_cutoff_mean_cos": _r4(float(cos[raw_is_post].mean())) if np.any(raw_is_post) else 0.0,
        }

    _, rp_raw6, rd_raw6 = _canonical_and_procrustes(pq["q_sub_raw_c"] @ U6, pg["q_sub_raw_c"] @ U6)
    _, rp_msk6, rd_msk6 = _canonical_and_procrustes(pq["q_sub_mask_c"] @ U6, pg["q_sub_mask_c"] @ U6)
    _, rp_raw12, rd_raw12 = _canonical_and_procrustes(pq["q_sub_raw_c"], pg["q_sub_raw_c"])
    _, rp_msk12, rd_msk12 = _canonical_and_procrustes(pq["q_sub_mask_c"], pg["q_sub_mask_c"])

    raw_vs_masked = {
        "n_subset": int(len(raw_idx)),
        "n_post_cutoff": int(np.sum(raw_is_post)),
        "n_pre_cutoff": int(np.sum(~raw_is_post)),
        "qwen_12D_cos": _pair_cos_stats(pq["q_sub_raw_c"], pq["q_sub_mask_c"]),
        "granite_12D_cos": _pair_cos_stats(pg["q_sub_raw_c"], pg["q_sub_mask_c"]),
        "consensus_12D_cos": _pair_cos_stats(proj["consensus"]["q_sub_raw_c"], proj["consensus"]["q_sub_mask_c"]),
        "qwen_6D_cos": _pair_cos_stats(pq["q_sub_raw_c"] @ U6, pq["q_sub_mask_c"] @ U6),
        "granite_6D_cos": _pair_cos_stats(pg["q_sub_raw_c"] @ U6, pg["q_sub_mask_c"] @ U6),
        "consensus_6D_cos": _pair_cos_stats(
            proj["consensus"]["q_sub_raw_c"] @ U6, proj["consensus"]["q_sub_mask_c"] @ U6
        ),
        "subset_cross_species_alignment": {
            "raw_6D_r_direct": _r4(rd_raw6),
            "masked_6D_r_direct": _r4(rd_msk6),
            "raw_6D_r_proc": _r4(rp_raw6),
            "masked_6D_r_proc": _r4(rp_msk6),
            "raw_12D_r_direct": _r4(rd_raw12),
            "masked_12D_r_direct": _r4(rd_msk12),
            "raw_12D_r_proc": _r4(rp_raw12),
            "masked_12D_r_proc": _r4(rp_msk12),
            "drop_masked_minus_raw_6D_r_direct": _r4(rd_msk6 - rd_raw6),
        },
    }

    return {
        "centering_regimes": regime_results,
        "temporal_anti_memorization": temporal_audit,
        "per_industry_alignment": per_industry_align,
        "raw_vs_entity_masked": raw_vs_masked,
    }


# ---------------------------------------------------------------------------
# Audit 2 — Cross-Industry Structural Twins in the Wild (6D vs 12D vs TF-IDF)
# ---------------------------------------------------------------------------


def run_audit2_cross_industry_twins(
    records: list[dict[str, Any]],
    proj: dict[str, Any],
    locked: dict[str, Any],
) -> dict[str, Any]:
    """Audit 2: Cross-industry twin retrieval, lexical non-overlap, archetype agreement & Top-15 table."""
    n = len(records)
    Ur_c = locked["Ur_c"]
    U6 = Ur_c[:, :6]
    ind_idx = np.array([INDUSTRIES.index(r["industry"]) for r in records], dtype=np.int64)
    same_ind_mask = ind_idx[:, None] == ind_idx[None, :]

    # Wild representations in 12D & 6D (unsupervised per-industry centered directional vectors)
    Q12_q = _row_normalize(proj["qwen"]["qcu"])
    Q12_g = _row_normalize(proj["granite"]["qcu"])
    Q12_c = _row_normalize(proj["consensus"]["qcu"])
    Z6_q = _row_normalize(proj["qwen"]["qcu"] @ U6)
    Z6_g = _row_normalize(proj["granite"]["qcu"] @ U6)
    Z6_c = _row_normalize(proj["consensus"]["qcu"] @ U6)

    # Word & Char TF-IDF baselines on masked text
    texts_m = [r["crisis_text_masked"] for r in records]
    vec_w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words="english")
    X_tf_w = vec_w.fit_transform(texts_m).toarray().astype(np.float64)
    X_tf_wn = _row_normalize(X_tf_w)
    S_tf_w = X_tf_wn @ X_tf_wn.T

    vec_ch = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=8000)
    X_tf_ch = vec_ch.fit_transform(texts_m).toarray().astype(np.float64)
    X_tf_chn = _row_normalize(X_tf_ch)
    S_tf_ch = X_tf_chn @ X_tf_chn.T

    # Content-word Jaccard matrix (words len>=4 excluding placeholders)
    stop_basic = frozenset(
        {"that", "this", "with", "from", "were", "have", "been", "when", "which", "their", "there", "about", "after", "into", "during", "while", "where", "would", "could", "should", "date", "time", "host"}
    )
    tok_sets = [
        {w.lower() for w in WORD_RE.findall(t) if len(w) >= 4 and w.lower() not in stop_basic and not w.lower().startswith(("org_", "host_", "id_", "ip_"))}
        for t in texts_m
    ]
    J_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        si = tok_sets[i]
        for j in range(i + 1, n):
            sj = tok_sets[j]
            u = len(si | sj)
            val = float(len(si & sj) / u) if u > 0 else 0.0
            J_mat[i, j] = J_mat[j, i] = val

    def _xind_retrieval_metrics(S_main: np.ndarray, S_q: np.ndarray | None = None, S_g: np.ndarray | None = None) -> dict[str, Any]:
        Sm = S_main.copy()
        Sm[same_ind_mask] = -np.inf
        nn1 = np.argmax(Sm, axis=1)
        top3 = np.argsort(-Sm, axis=1)[:, :3]
        cos_nn1 = Sm[np.arange(n), nn1]
        tf_w_nn1 = S_tf_w[np.arange(n), nn1]
        jac_nn1 = J_mat[np.arange(n), nn1]

        out: dict[str, Any] = {
            "mean_twin_cos": _r4(float(cos_nn1.mean())),
            "median_twin_cos": _r4(float(np.median(cos_nn1))),
            "mean_lexical_tfidf_word_cos": _r4(float(tf_w_nn1.mean())),
            "mean_lexical_jaccard": _r4(float(jac_nn1.mean())),
        }
        if S_q is not None and S_g is not None:
            Sq = S_q.copy()
            Sg = S_g.copy()
            Sq[same_ind_mask] = -np.inf
            Sg[same_ind_mask] = -np.inf
            nn1_q = np.argmax(Sq, axis=1)
            nn1_g = np.argmax(Sg, axis=1)
            top3_q = np.argsort(-Sq, axis=1)[:, :3]
            top3_g = np.argsort(-Sg, axis=1)[:, :3]
            top5_q = np.argsort(-Sq, axis=1)[:, :5]
            top5_g = np.argsort(-Sg, axis=1)[:, :5]
            t3_ov = [len(set(top3_q[i]) & set(top3_g[i])) > 0 for i in range(n)]
            t5_ov = [len(set(top5_q[i]) & set(top5_g[i])) / 5.0 for i in range(n)]
            # Off-block cross-industry similarity matrix correlation between Qwen3 and Granite
            x_mask = ~same_ind_mask
            r_mat = float(pearsonr(S_q[x_mask], S_g[x_mask])[0])
            out.update(
                {
                    "qwen_granite_xind_top1_exact_match": _r4(float(np.mean(nn1_q == nn1_g))),
                    "qwen_granite_xind_top3_any_overlap": _r4(float(np.mean(t3_ov))),
                    "qwen_granite_xind_top5_mean_overlap": _r4(float(np.mean(t5_ov))),
                    "qwen_granite_xind_sim_matrix_r": _r4(r_mat),
                }
            )
        return out

    # Random cross-industry baseline for lexical overlap reference
    x_pairs = ~same_ind_mask
    rand_tf_w = float(S_tf_w[x_pairs].mean())
    rand_jac = float(J_mat[x_pairs].mean())

    S6_q, S6_g, S6_c = Z6_q @ Z6_q.T, Z6_g @ Z6_g.T, Z6_c @ Z6_c.T
    S12_q, S12_g, S12_c = Q12_q @ Q12_q.T, Q12_g @ Q12_g.T, Q12_c @ Q12_c.T

    retrieval_comparison = {
        "quantum_6D_consensus": _xind_retrieval_metrics(S6_c, S6_q, S6_g),
        "quotient_12D_consensus": _xind_retrieval_metrics(S12_c, S12_q, S12_g),
        "tfidf_word_1_2gram": _xind_retrieval_metrics(S_tf_w),
        "tfidf_char_3_5gram": _xind_retrieval_metrics(S_tf_ch),
        "random_cross_industry_lexical_baseline": {
            "mean_lexical_tfidf_word_cos": _r4(rand_tf_w),
            "mean_lexical_jaccard": _r4(rand_jac),
        },
    }

    # Nearest Study 5 Archetype (A1..A8) & Nearest Non-CS Study 5 Periodic Table Twin (6D & 12D)
    def _arch_assign(Z_q: np.ndarray, Z_g: np.ndarray, Z_c: np.ndarray, Cq: np.ndarray, Cg: np.ndarray, Cc: np.ndarray) -> dict[str, Any]:
        sim_q = Z_q @ Cq.T
        sim_g = Z_g @ Cg.T
        sim_c = Z_c @ Cc.T
        pred_q = np.argmax(sim_q, axis=1)
        pred_g = np.argmax(sim_g, axis=1)
        pred_c = np.argmax(sim_c, axis=1)
        top3_q = np.argsort(-sim_q, axis=1)[:, :3]
        top3_g = np.argsort(-sim_g, axis=1)[:, :3]

        agree_k = int(np.sum(pred_q == pred_g))
        agree_rate = float(agree_k / n)
        p_vs_chance = float(binomtest(agree_k, n, 1.0 / 8.0, alternative="greater").pvalue)
        kappa = float(cohen_kappa_score(pred_q, pred_g))
        t3_any = float(np.mean([len(set(top3_q[i]) & set(top3_g[i])) > 0 for i in range(n)]))
        t3_jacc = float(np.mean([len(set(top3_q[i]) & set(top3_g[i])) / len(set(top3_q[i]) | set(top3_g[i])) for i in range(n)]))
        t3_frac = float(np.mean([len(set(top3_q[i]) & set(top3_g[i])) / 3.0 for i in range(n)]))
        cos_prof_r = float(pearsonr(sim_q.ravel(), sim_g.ravel())[0])

        per_ind_arch: dict[str, dict[str, int]] = {}
        for ind in INDUSTRIES:
            m = ind_idx == INDUSTRIES.index(ind)
            cnt = Counter(ARCHETYPE_SHORT[ARCHETYPES[int(a)]] for a in pred_c[m])
            per_ind_arch[ind] = {ARCHETYPE_SHORT[a]: int(cnt.get(ARCHETYPE_SHORT[a], 0)) for a in ARCHETYPES}

        return {
            "qwen_granite_top1_agreement": _r4(agree_rate),
            "qwen_granite_top1_agree_count": agree_k,
            "qwen_granite_top1_p_vs_12p5": _fmt_p(p_vs_chance),
            "cohen_kappa": _r4(kappa),
            "top3_any_overlap_rate": _r4(t3_any),
            "top3_mean_shared_frac": _r4(t3_frac),
            "top3_mean_jaccard": _r4(t3_jacc),
            "centroid_similarity_profile_r": _r4(cos_prof_r),
            "consensus_archetype_counts": {
                ARCHETYPE_SHORT[ARCHETYPES[a]]: int(np.sum(pred_c == a)) for a in range(8)
            },
            "per_industry_archetype_counts": per_ind_arch,
            "_pred_q": pred_q,
            "_pred_g": pred_g,
            "_pred_c": pred_c,
            "_sim_c": sim_c,
        }

    arch_6d = _arch_assign(Z6_q, Z6_g, Z6_c, locked["C6_q"], locked["C6_g"], locked["C6_c"])
    arch_12d = _arch_assign(Q12_q, Q12_g, Q12_c, locked["C12_q"], locked["C12_g"], locked["C12_c"])

    # Closest Non-CS Study 5 Periodic Table twin (via locked 6D Quantum Numbers)
    noncs_idx = locked["noncs_idx"]
    Z6_s5_ncs = _row_normalize(locked["Z6_s5_c"][noncs_idx])
    S_wild_to_s5 = Z6_c @ Z6_s5_ncs.T  # (N_wild, 384)
    best_s5_local = np.argmax(S_wild_to_s5, axis=1)
    best_s5_global = noncs_idx[best_s5_local]
    best_s5_cos = S_wild_to_s5[np.arange(n), best_s5_local]
    s5_cases = locked["s5_cases"]

    # 6D Quantum Barcode for each wild incident (standardized by Study 5 tr_idx z6_mu_tr / z6_sd_tr; |z| >= 0.45 -> +/-)
    Z6_raw_c = proj["consensus"]["qcu"] @ U6
    Z6_std_c = (Z6_raw_c - locked["z6_mu_tr"][None, :]) / locked["z6_sd_tr"][None, :]
    barcodes = [
        "".join("+" if v >= 0.45 else ("-" if v <= -0.45 else "0") for v in row)
        for row in Z6_std_c
    ]

    # Select Top 15 highest-confidence cross-industry wild twin pairs (disjoint incidents so 30 distinct records!)
    pred_q_6 = arch_6d["_pred_q"]
    pred_g_6 = arch_6d["_pred_g"]
    pred_c_6 = arch_6d["_pred_c"]

    cand_pairs: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if ind_idx[i] == ind_idx[j]:
                continue
            c_cons = float(S6_c[i, j])
            c_q = float(S6_q[i, j])
            c_g = float(S6_g[i, j])
            if min(c_q, c_g) < 0.55:
                continue
            same_arch_bonus = 0.08 if (pred_c_6[i] == pred_c_6[j]) else 0.0
            qg_agree_bonus = 0.05 if (pred_q_6[i] == pred_g_6[i] and pred_q_6[j] == pred_g_6[j]) else 0.0
            score = 0.5 * c_cons + 0.5 * min(c_q, c_g) + same_arch_bonus + qg_agree_bonus
            cand_pairs.append((score, i, j))
    cand_pairs.sort(key=lambda x: x[0], reverse=True)

    top15_twins: list[dict[str, Any]] = []
    used_nodes: set[int] = set()
    pair_type_counts: Counter[tuple[int, int]] = Counter()
    # First pass: encourage coverage across diverse industry pairs (cap 4 per industry pair initially)
    for cap in (4, 15):
        for score, i, j in cand_pairs:
            if len(top15_twins) >= 15:
                break
            if i in used_nodes or j in used_nodes:
                continue
            ptype = (min(int(ind_idx[i]), int(ind_idx[j])), max(int(ind_idx[i]), int(ind_idx[j])))
            if pair_type_counts[ptype] >= cap:
                continue
            used_nodes.add(i)
            used_nodes.add(j)
            pair_type_counts[ptype] += 1
            ri, rj = records[i], records[j]
            s5_i = s5_cases[int(best_s5_global[i])]
            s5_j = s5_cases[int(best_s5_global[j])]
            top15_twins.append(
                {
                    "rank": len(top15_twins) + 1,
                    "cos_6D_consensus": _r4(float(S6_c[i, j])),
                    "cos_6D_qwen": _r4(float(S6_q[i, j])),
                    "cos_6D_granite": _r4(float(S6_g[i, j])),
                    "cos_12D_consensus": _r4(float(S12_c[i, j])),
                    "lexical_tfidf_word_cos": _r4(float(S_tf_w[i, j])),
                    "lexical_jaccard": _r4(float(J_mat[i, j])),
                    "incident_a": {
                        "incident_id": ri["incident_id"],
                        "industry": ri["industry"],
                        "incident_date": ri["incident_date"],
                        "is_post_cutoff": ri["is_post_cutoff"],
                        "title": ri["title"],
                        "source_url": ri["source_url"],
                        "archetype_6D": ARCHETYPE_SHORT[ARCHETYPES[int(pred_c_6[i])]],
                        "barcode_6D": barcodes[i],
                        "nearest_study5_twin": f"{s5_i['domain']}: {s5_i['subsystem']} ({ARCHETYPE_SHORT[s5_i['archetype']]})",
                        "excerpt": _excerpt_2sents(ri, masked=False, max_chars=260),
                    },
                    "incident_b": {
                        "incident_id": rj["incident_id"],
                        "industry": rj["industry"],
                        "incident_date": rj["incident_date"],
                        "is_post_cutoff": rj["is_post_cutoff"],
                        "title": rj["title"],
                        "source_url": rj["source_url"],
                        "archetype_6D": ARCHETYPE_SHORT[ARCHETYPES[int(pred_c_6[j])]],
                        "barcode_6D": barcodes[j],
                        "nearest_study5_twin": f"{s5_j['domain']}: {s5_j['subsystem']} ({ARCHETYPE_SHORT[s5_j['archetype']]})",
                        "excerpt": _excerpt_2sents(rj, masked=False, max_chars=260),
                    },
                }
            )

    # Strip internal numpy arrays before JSON serialization
    arch_6d_pub = {k: v for k, v in arch_6d.items() if not k.startswith("_")}
    arch_12d_pub = {k: v for k, v in arch_12d.items() if not k.startswith("_")}

    # Compact per-incident assignment table (for downstream Audit 4 + plotting)
    per_incident_map = [
        {
            "incident_id": records[i]["incident_id"],
            "global_idx": i,
            "industry": records[i]["industry"],
            "incident_date": records[i]["incident_date"],
            "is_post_cutoff": records[i]["is_post_cutoff"],
            "pred_arch_6D_cons": int(pred_c_6[i]),
            "pred_arch_6D_qwen": int(pred_q_6[i]),
            "pred_arch_6D_granite": int(pred_g_6[i]),
            "barcode_6D": barcodes[i],
            "nearest_s5_noncs_cos": _r4(float(best_s5_cos[i])),
            "nearest_s5_noncs_id": s5_cases[int(best_s5_global[i])]["case_id"],
        }
        for i in range(n)
    ]

    return {
        "retrieval_comparison": retrieval_comparison,
        "archetype_assignment_6D": arch_6d_pub,
        "archetype_assignment_12D": arch_12d_pub,
        "study5_noncs_twin_mean_cos_6D": _r4(float(best_s5_cos.mean())),
        "top15_cross_industry_wild_twins": top15_twins,
        "per_incident_assignments": per_incident_map,
        "_internal": {
            "pred_c_6": pred_c_6,
            "pred_q_6": pred_q_6,
            "pred_g_6": pred_g_6,
            "sim_c_6": arch_6d["_sim_c"],
            "Z6_c": Z6_c,
            "Z6_q": Z6_q,
            "Z6_g": Z6_g,
        },
    }


# ---------------------------------------------------------------------------
# Audit 3 — Real-World Remediation, Case-Shuffle Causal Proof & Curl
# ---------------------------------------------------------------------------


def _score_m_rem_6d(
    qcu: np.ndarray,
    dqru: np.ndarray,
    U: np.ndarray,
    s: np.ndarray,
    V: np.ndarray,
    k: int = 6,
) -> np.ndarray:
    """Pure locked 6D M_rem conjugate counter-torque pair score: q^T M_6 (dq_0 - dq_1)."""
    M6 = (U[:, :k] * s[:k][None, :]) @ V[:, :k].T  # (12, 20)
    diff_r = dqru[:, 0, :] - dqru[:, 1, :]  # (N_p, 20)
    return np.einsum("ni,ij,nj->n", qcu, M6, diff_r)


def _eval_remedy_suite(
    pair_label: str,
    case_idx: np.ndarray,
    pair_texts: list[tuple[str, str]],
    pair_words: list[tuple[int, int]],
    proj: dict[str, Any],
    rem_key: str,
    locked: dict[str, Any],
    *,
    n_perm_shuffle: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate v1.1 8-weight law, 6D M_rem operator, cross-species transfer, baselines & 100-perm case shuffle."""
    n_p = len(case_idx)
    if n_p == 0:
        return {"pair_set": pair_label, "n_pairs": 0}

    sys_fit = locked["sys_fit"]
    qcu_c = proj["consensus"]["qcu"][case_idx]
    qcu_q = proj["qwen"]["qcu"][case_idx]
    qcu_g = proj["granite"]["qcu"][case_idx]

    dp_c = proj["consensus"][rem_key]["dq_post_scaled"]
    dr_c = proj["consensus"][rem_key]["dq_rem_scaled"]
    dp_q = proj["qwen"][rem_key]["dq_post_scaled"]
    dr_q = proj["qwen"][rem_key]["dq_rem_scaled"]
    dp_g = proj["granite"][rem_key]["dq_post_scaled"]
    dr_g = proj["granite"][rem_key]["dq_rem_scaled"]

    rows = np.arange(n_p)
    # 1. Locked v1.1 8-weight pure zero-additive bilinear law
    F_c, _ = build_pure_bilinear_features(qcu_c, dp_c, dr_c, sys_fit["basis_c"], use_oof_for_train=False)
    F_q, _ = build_pure_bilinear_features(qcu_q, dp_q, dr_q, sys_fit["basis_q"], use_oof_for_train=False)
    F_g, _ = build_pure_bilinear_features(qcu_g, dp_g, dr_g, sys_fit["basis_g"], use_oof_for_train=False)
    F_q_sh, _ = build_pure_bilinear_features(qcu_q, dp_q, dr_q, sys_fit["basis_c"], use_oof_for_train=False)
    F_g_sh, _ = build_pure_bilinear_features(qcu_g, dp_g, dr_g, sys_fit["basis_c"], use_oof_for_train=False)

    sc_v11_c = score_whitebox_pairs(sys_fit["law_cons"], F_c, rows, 0, 1)
    sc_v11_q = score_whitebox_pairs(sys_fit["law_q"], F_q, rows, 0, 1)
    sc_v11_g = score_whitebox_pairs(sys_fit["law_g"], F_g, rows, 0, 1)
    sc_v11_qg = score_whitebox_pairs(locked["law_q_shared"], F_g_sh, rows, 0, 1)  # Qwen law -> Granite states
    sc_v11_gq = score_whitebox_pairs(locked["law_g_shared"], F_q_sh, rows, 0, 1)  # Granite law -> Qwen states

    # 2. Locked 6D M_rem conjugate counter-torque operator
    sc_m6_c = _score_m_rem_6d(qcu_c, dr_c, locked["Ur_c"], locked["sr_c"], locked["Vr_c"], k=6)
    sc_m6_q = _score_m_rem_6d(qcu_q, dr_q, locked["Ur_q"], locked["sr_q"], locked["Vr_q"], k=6)
    sc_m6_g = _score_m_rem_6d(qcu_g, dr_g, locked["Ur_g"], locked["sr_g"], locked["Vr_g"], k=6)
    sc_m6_qg = _score_m_rem_6d(qcu_g, dr_g, locked["Ur_q"], locked["sr_q"], locked["Vr_q"], k=6)
    sc_m6_gq = _score_m_rem_6d(qcu_q, dr_q, locked["Ur_g"], locked["sr_g"], locked["Vr_g"], k=6)

    # 3. Length-shortcut baseline & Study-5-locked Case-Blind TF-IDF baseline
    w_diffs = np.array([float(ws - wv) for ws, wv in pair_words], dtype=np.float64)
    len_longer = _pair_win_rate(w_diffs)
    len_shorter = _pair_win_rate(-w_diffs)

    feat = sys_fit["featurizer"]
    X_tf_0 = feat["vec_logit"].transform([p[0] for p in pair_texts])
    X_tf_1 = feat["vec_logit"].transform([p[1] for p in pair_texts])
    sc_tfidf_s5 = feat["clf_tf_pair"].decision_function(X_tf_0 - X_tf_1)
    tfidf_s5 = _pair_win_rate(sc_tfidf_s5)

    # 4. Mandatory 100-permutation Case-Shuffle Causal Proof (both v1.1 law & 6D M_rem!)
    def _case_shuffle(intact_sc: np.ndarray, scorer_fn) -> dict[str, Any]:
        det_p = _derangement_perm(n_p, seed)
        sc_det = scorer_fn(det_p)
        res_det = _pair_win_rate(sc_det)
        mcn_p = _mcnemar_or_paired_p(intact_sc, sc_det)

        rng = np.random.default_rng(seed + 404)
        wrs = np.zeros(n_perm_shuffle, dtype=np.float64)
        for k_p in range(n_perm_shuffle):
            p = rng.permutation(n_p)
            sk = scorer_fn(p)
            wrs[k_p] = float(np.mean(sk > 0.0) + 0.5 * np.mean(sk == 0.0))
        intact_wr = _pair_win_rate(intact_sc)["win_rate"]
        return {
            "n_perms": int(n_perm_shuffle),
            "intact_wr": intact_wr,
            "shuffled_mean_wr": _r4(float(wrs.mean())),
            "shuffled_std_wr": _r4(float(wrs.std())),
            "drop_from_intact_pp": round((intact_wr - float(wrs.mean())) * 100.0, 2),
            "derangement_wr": res_det["win_rate"],
            "derangement_p_vs_50": res_det["p_value"],
            "paired_mcnemar_p_vs_intact": _fmt_p(mcn_p),
            "unconditional_bias_leak_flag": bool(abs(float(wrs.mean()) - 0.50) > 0.08),
        }

    sh_v11_c = _case_shuffle(
        sc_v11_c,
        lambda p: score_whitebox_pairs(
            sys_fit["law_cons"],
            build_pure_bilinear_features(qcu_c[p], dp_c, dr_c, sys_fit["basis_c"], use_oof_for_train=False)[0],
            rows,
            0,
            1,
        ),
    )
    sh_m6_c = _case_shuffle(
        sc_m6_c,
        lambda p: _score_m_rem_6d(qcu_c[p], dr_c, locked["Ur_c"], locked["sr_c"], locked["Vr_c"], k=6),
    )

    # 5. Rotational vs Radial Geometry of Real Remedies in 12D Quotient Space
    def _rot_vs_rad(q_cr: np.ndarray, dq_po_raw: np.ndarray) -> dict[str, Any]:
        qh = _row_normalize(q_cr)
        out_slots: dict[str, Any] = {}
        for s_i, sname in enumerate(("slot0_structural", "slot1_control_or_varnish")):
            dq = dq_po_raw[:, s_i, :]
            rad_proj = np.sum(dq * qh, axis=1, keepdims=True)  # (N_p, 1)
            dq_rad = rad_proj * qh
            dq_orth = dq - dq_rad
            norm_tot = np.clip(np.linalg.norm(dq, axis=1), 1e-12, None)
            orth_frac = np.linalg.norm(dq_orth, axis=1) / norm_tot
            pullback_cos = -rad_proj.ravel() / norm_tot
            out_slots[sname] = {
                "mean_orth_rotational_frac": _r4(float(orth_frac.mean())),
                "mean_radial_pullback_cos": _r4(float(pullback_cos.mean())),
                "mean_shift_norm": _r4(float(norm_tot.mean())),
            }
        # Empirical wild M_post skew fraction
        Mp_w = (q_cr.T @ (dq_po_raw[:, 0, :] - dq_po_raw[:, 1, :])) / float(max(n_p, 1))
        Sp_w = 0.5 * (Mp_w + Mp_w.T)
        Ap_w = 0.5 * (Mp_w - Mp_w.T)
        out_slots["empirical_M_post_skew_norm_frac"] = _r4(
            float(np.linalg.norm(Ap_w) / max(float(np.linalg.norm(Mp_w)), 1e-15))
        )
        out_slots["empirical_M_post_cos_vs_study5"] = _r4(_frob_cos(Mp_w, locked["Mp_c"]))
        return out_slots

    rot_rad = {
        "consensus": _rot_vs_rad(qcu_c, proj["consensus"][rem_key]["dq_post_raw"]),
        "qwen": _rot_vs_rad(qcu_q, proj["qwen"][rem_key]["dq_post_raw"]),
        "granite": _rot_vs_rad(qcu_g, proj["granite"][rem_key]["dq_post_raw"]),
    }

    return {
        "pair_set": pair_label,
        "n_pairs": int(n_p),
        "v1_1_8wt_bilinear_law": {
            "consensus": _pair_win_rate(sc_v11_c),
            "qwen": _pair_win_rate(sc_v11_q),
            "granite": _pair_win_rate(sc_v11_g),
            "cross_species_Q_to_G": _pair_win_rate(sc_v11_qg),
            "cross_species_G_to_Q": _pair_win_rate(sc_v11_gq),
        },
        "conjugate_6D_M_rem_operator": {
            "consensus": _pair_win_rate(sc_m6_c),
            "qwen": _pair_win_rate(sc_m6_q),
            "granite": _pair_win_rate(sc_m6_g),
            "cross_species_Q_to_G": _pair_win_rate(sc_m6_qg),
            "cross_species_G_to_Q": _pair_win_rate(sc_m6_gq),
        },
        "baselines": {
            "length_longer_wins": len_longer,
            "length_shorter_wins": len_shorter,
            "study5_locked_tfidf_pair_baseline": tfidf_s5,
            "mean_word_diff_struct_minus_other": _r4(float(w_diffs.mean())),
        },
        "case_shuffle_causal_proof": {
            "v1_1_8wt_consensus": sh_v11_c,
            "conjugate_6D_M_rem_consensus": sh_m6_c,
        },
        "rotational_vs_radial_geometry": rot_rad,
    }


def run_audit3_remedies_and_curl(
    records: list[dict[str, Any]],
    proj: dict[str, Any],
    locked: dict[str, Any],
    *,
    n_perm_shuffle: int = 100,
    n_perm_curl: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit 3: Real_Action_Pairs, Synthetic_Placebo_Pairs, Case-Shuffle, & 4-Quartile Wild Curl."""
    rp_idx = proj["qwen"]["rp_idx"]
    sp_idx = proj["qwen"]["sp_idx"]

    rp_texts = [(records[int(i)]["real_action_pair"]["structural_masked"], records[int(i)]["real_action_pair"]["varnish_masked"]) for i in rp_idx]
    rp_words = [(int(records[int(i)]["real_action_pair"]["structural_words"]), int(records[int(i)]["real_action_pair"]["varnish_words"])) for i in rp_idx]
    sp_texts = [(records[int(i)]["synthetic_placebo_pair"]["structural_masked"], records[int(i)]["synthetic_placebo_pair"]["placebo_text"]) for i in sp_idx]
    sp_words = [(int(records[int(i)]["synthetic_placebo_pair"]["structural_words"]), int(records[int(i)]["synthetic_placebo_pair"]["placebo_words"])) for i in sp_idx]

    real_all = _eval_remedy_suite(
        "Real_Action_Pairs_All", rp_idx, rp_texts, rp_words, proj, "real_rem", locked,
        n_perm_shuffle=n_perm_shuffle, seed=seed + 301,
    )

    # Also report strictly length-balanced (<=30% relative word gap) subset of Real_Action_Pairs
    mask_30 = np.array([bool(records[int(i)]["real_action_pair"]["within_30pct"]) for i in rp_idx], dtype=bool)
    if int(np.sum(mask_30)) >= 8 and int(np.sum(mask_30)) < len(rp_idx):
        # Build sliced view for <=30% pairs
        sub_proj = {
            mk: {
                "qcu": proj[mk]["qcu"],
                "real_rem": {k: v[mask_30] for k, v in proj[mk]["real_rem"].items()},
            }
            for mk in ("qwen", "granite", "consensus")
        }
        real_30 = _eval_remedy_suite(
            "Real_Action_Pairs_Within30PctWords",
            rp_idx[mask_30],
            [rp_texts[k] for k in range(len(rp_idx)) if mask_30[k]],
            [rp_words[k] for k in range(len(rp_idx)) if mask_30[k]],
            sub_proj,
            "real_rem",
            locked,
            n_perm_shuffle=n_perm_shuffle,
            seed=seed + 302,
        )
    else:
        real_30 = {"pair_set": "Real_Action_Pairs_Within30PctWords", "n_pairs": int(np.sum(mask_30)), "same_as_all": int(np.sum(mask_30)) == len(rp_idx)}

    synth_all = _eval_remedy_suite(
        "Synthetic_Placebo_Pairs", sp_idx, sp_texts, sp_words, proj, "synth_rem", locked,
        n_perm_shuffle=n_perm_shuffle, seed=seed + 303,
    )

    # Wild 4-Quartile Trajectory Curl (q1 -> q2 -> q3 -> q4)
    qq_q = proj["qwen"]["q_qtr_c"]  # (N, 4, 12)
    qq_g = proj["granite"]["q_qtr_c"]
    n_cases = len(records)

    def _fit_wild_vel(qs: np.ndarray, s5_vel: dict[str, np.ndarray]) -> dict[str, Any]:
        X = np.concatenate([qs[:, 0, :], qs[:, 1, :], qs[:, 2, :]], axis=0)
        Y = np.concatenate(
            [qs[:, 1, :] - qs[:, 0, :], qs[:, 2, :] - qs[:, 1, :], qs[:, 3, :] - qs[:, 2, :]], axis=0
        )
        L_T, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        L = L_T.T
        S = 0.5 * (L + L.T)
        J = 0.5 * (L - L.T)
        evals = np.linalg.eigvals(L)
        imag_frac = float(np.sum(np.imag(evals) ** 2) / max(float(np.sum(np.abs(evals) ** 2)), 1e-15))

        # Zero-shot Study 5 locked operator velocity R^2 on wild quartiles
        ss_tot = max(float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2)), 1e-15)
        r2_s5_L = 1.0 - float(np.sum((Y - X @ s5_vel["L"].T) ** 2)) / ss_tot
        r2_s5_S = 1.0 - float(np.sum((Y - X @ s5_vel["S_grad"].T) ** 2)) / ss_tot
        return {
            "L": L,
            "S_grad": S,
            "J_curl": J,
            "X": X,
            "curl_norm_frac": float(np.linalg.norm(J) / max(float(np.linalg.norm(L)), 1e-15)),
            "sym_err": float(np.max(np.abs(S - S.T))),
            "skew_err": float(np.max(np.abs(J + J.T))),
            "imag_eig_energy_frac": imag_frac,
            "cos_vs_s5_L": _frob_cos(L, s5_vel["L"]),
            "cos_vs_s5_S_grad": _frob_cos(S, s5_vel["S_grad"]),
            "cos_vs_s5_J_curl": _frob_cos(J, s5_vel["J_curl"]),
            "zeroshot_s5_L_r2": r2_s5_L,
            "zeroshot_s5_S_r2": r2_s5_S,
            "zeroshot_s5_curl_r2_lift_pp": (r2_s5_L - r2_s5_S) * 100.0,
        }

    vw_q = _fit_wild_vel(qq_q, locked["vel_s5_q"])
    vw_g = _fit_wild_vel(qq_g, locked["vel_s5_g"])
    frob_L = _frob_cos(vw_q["L"], vw_g["L"])
    frob_S = _frob_cos(vw_q["S_grad"], vw_g["S_grad"])
    frob_J = _frob_cos(vw_q["J_curl"], vw_g["J_curl"])

    # 5,000-permutation case-shuffle null for cross-species wild L, S_grad, J_curl
    pinv_Xg = np.linalg.pinv(vw_g["X"])  # (12, 3*N)
    p0, p1, p2 = pinv_Xg[:, :n_cases], pinv_Xg[:, n_cases : 2 * n_cases], pinv_Xg[:, 2 * n_cases :]
    y0 = qq_g[:, 1, :] - qq_g[:, 0, :]
    y1 = qq_g[:, 2, :] - qq_g[:, 1, :]
    y2 = qq_g[:, 3, :] - qq_g[:, 2, :]

    rng = np.random.default_rng(seed + 350)
    null_L = np.zeros(n_perm_curl, dtype=np.float64)
    null_S = np.zeros(n_perm_curl, dtype=np.float64)
    null_J = np.zeros(n_perm_curl, dtype=np.float64)
    nLq, nSq, nJq = float(np.linalg.norm(vw_q["L"])), float(np.linalg.norm(vw_q["S_grad"])), float(np.linalg.norm(vw_q["J_curl"]))
    for st in range(0, n_perm_curl, 1000):
        sz = min(1000, n_perm_curl - st)
        pm = np.argsort(rng.random((sz, n_cases)), axis=1)
        LT_p = (
            np.einsum("in,pnj->pij", p0, y0[pm])
            + np.einsum("in,pnj->pij", p1, y1[pm])
            + np.einsum("in,pnj->pij", p2, y2[pm])
        )
        L_p = np.swapaxes(LT_p, 1, 2)
        S_p = 0.5 * (L_p + np.swapaxes(L_p, 1, 2))
        J_p = 0.5 * (L_p - np.swapaxes(L_p, 1, 2))
        null_L[st : st + sz] = np.sum(L_p * vw_q["L"][None, :, :], axis=(1, 2)) / (np.linalg.norm(L_p, axis=(1, 2)) * nLq + 1e-15)
        null_S[st : st + sz] = np.sum(S_p * vw_q["S_grad"][None, :, :], axis=(1, 2)) / (np.linalg.norm(S_p, axis=(1, 2)) * nSq + 1e-15)
        null_J[st : st + sz] = np.sum(J_p * vw_q["J_curl"][None, :, :], axis=(1, 2)) / (np.linalg.norm(J_p, axis=(1, 2)) * nJq + 1e-15)

    wild_curl = {
        "n_incidents": int(n_cases),
        "n_transitions_per_model": int(3 * n_cases),
        "study5_reference_curl_norm_frac": [0.2788, 0.2793],
        "qwen_curl_norm_frac": _r4(vw_q["curl_norm_frac"]),
        "granite_curl_norm_frac": _r4(vw_g["curl_norm_frac"]),
        "qwen_imag_eig_energy_frac": _r4(vw_q["imag_eig_energy_frac"]),
        "granite_imag_eig_energy_frac": _r4(vw_g["imag_eig_energy_frac"]),
        "L_cross_species_frob_cos": _r4(frob_L),
        "L_cross_species_p": _fmt_p(float((np.sum(null_L >= frob_L - 1e-12) + 1) / (n_perm_curl + 1))),
        "S_grad_cross_species_frob_cos": _r4(frob_S),
        "S_grad_cross_species_p": _fmt_p(float((np.sum(null_S >= frob_S - 1e-12) + 1) / (n_perm_curl + 1))),
        "J_curl_cross_species_frob_cos": _r4(frob_J),
        "J_curl_cross_species_p": _fmt_p(float((np.sum(null_J >= frob_J - 1e-12) + 1) / (n_perm_curl + 1))),
        "J_curl_null_sd": _r4(float(null_J.std())),
        "study5_to_wild_transfer": {
            "qwen_cos_L_S_J": [_r4(vw_q["cos_vs_s5_L"]), _r4(vw_q["cos_vs_s5_S_grad"]), _r4(vw_q["cos_vs_s5_J_curl"])],
            "granite_cos_L_S_J": [_r4(vw_g["cos_vs_s5_L"]), _r4(vw_g["cos_vs_s5_S_grad"]), _r4(vw_g["cos_vs_s5_J_curl"])],
            "qwen_zeroshot_s5_r2_L_vs_S": [_r4(vw_q["zeroshot_s5_L_r2"]), _r4(vw_q["zeroshot_s5_S_r2"])],
            "granite_zeroshot_s5_r2_L_vs_S": [_r4(vw_g["zeroshot_s5_L_r2"]), _r4(vw_g["zeroshot_s5_S_r2"])],
            "qwen_curl_r2_lift_pp": round(vw_q["zeroshot_s5_curl_r2_lift_pp"], 2),
            "granite_curl_r2_lift_pp": round(vw_g["zeroshot_s5_curl_r2_lift_pp"], 2),
        },
        "sym_skew_err_max": float(f"{max(vw_q['sym_err'], vw_q['skew_err'], vw_g['sym_err'], vw_g['skew_err']):.3e}"),
    }

    return {
        "real_action_pairs_all": real_all,
        "real_action_pairs_within_30pct": real_30,
        "synthetic_placebo_pairs": synth_all,
        "wild_4quartile_trajectory_curl": wild_curl,
    }


# ---------------------------------------------------------------------------
# Audit 4 — Wild Mechanical Isotope Transfer (A2, A8, A6)
# ---------------------------------------------------------------------------


def run_audit4_wild_isotopes(
    records: list[dict[str, Any]],
    proj: dict[str, Any],
    locked: dict[str, Any],
    audit2_internal: dict[str, Any],
) -> dict[str, Any]:
    """Audit 4: Zero-shot transfer of locked Study 5 Non-CS A2/A8/A6 isotope axes to wild incidents."""
    pred_c_6 = audit2_internal["pred_c_6"]
    sim_c_6 = audit2_internal["sim_c_6"]
    Qq_u = _row_normalize(proj["qwen"]["qcu"])
    Qg_u = _row_normalize(proj["granite"]["qcu"])

    iso_descriptions = {
        "A2_Congestion_Thrashing": (
            "Pole+ (Internal recovery/state-switching thrashing) vs. Pole- (Spatial/queue-slot reshuffling gridlock)"
        ),
        "A8_Cascading_Spillover": (
            "Pole+ (Continuum/border-zone stress redistribution) vs. Pole- (Discrete node-to-node rerouting cascade)"
        ),
        "A6_Buffer_Cliff_Collapse": (
            "Study 5 rejected isotope check (Slow cumulative degradation vs. fast transient threshold cliff)"
        ),
    }

    results: dict[str, Any] = {}
    for aname in ("A2_Congestion_Thrashing", "A8_Cascading_Spillover", "A6_Buffer_Cliff_Collapse"):
        iso = locked["isotope_axes"][aname]
        a = iso["arch_idx"]
        uq, ug = iso["u_q"], iso["u_g"]

        # Primary cohort: all wild incidents mapped by Consensus 6D Quantum Numbers to archetype `a`
        hard_idx = np.where(pred_c_6 == a)[0]
        # Secondary diagnostic cohort: top-32 wild incidents by cosine affinity to archetype `a`
        top32_idx = np.argsort(-sim_c_6[:, a])[: min(32, len(records))]

        def _eval_subset(idxs: np.ndarray) -> dict[str, Any]:
            n_s = len(idxs)
            if n_s < 4:
                return {"n": int(n_s), "underpowered": True, "pearson_r": 0.0, "pearson_p": 1.0, "sign_agreement": 0.5, "binom_p": 1.0}
            sq = Qq_u[idxs] @ uq
            sg = Qg_u[idxs] @ ug
            # Center polarity at each model's subset median/zero for sign agreement (report BOTH raw zero & mean-centered!)
            r_val, r_p = pearsonr(sq, sg)
            rho_val, rho_p = spearmanr(sq, sg)
            sgn_raw_k = int(np.sum((sq >= 0.0) == (sg >= 0.0)))
            sgn_raw_p = float(binomtest(sgn_raw_k, n_s, 0.5, alternative="greater").pvalue)
            sq_c = sq - sq.mean()
            sg_c = sg - sg.mean()
            sgn_ctr_k = int(np.sum((sq_c >= 0.0) == (sg_c >= 0.0)))
            sgn_ctr_p = float(binomtest(sgn_ctr_k, n_s, 0.5, alternative="greater").pvalue)

            # Industry diversity across poles (mean-centered split)
            ind_s = np.array([INDUSTRIES.index(records[int(i)]["industry"]) for i in idxs], dtype=np.int64)
            sc_c = 0.5 * (sq_c + sg_c)
            pos_m = sc_c >= 0.0
            ent_pos = _domain_entropy_norm(ind_s[pos_m], n_domains=4) if np.any(pos_m) else 0.0
            ent_neg = _domain_entropy_norm(ind_s[~pos_m], n_domains=4) if np.any(~pos_m) else 0.0

            ord_c = np.argsort(0.5 * (sq + sg))

            def _item(local_i: int) -> dict[str, Any]:
                gi = int(idxs[local_i])
                rec = records[gi]
                return {
                    "incident_id": rec["incident_id"],
                    "industry": rec["industry"],
                    "incident_date": rec["incident_date"],
                    "is_post_cutoff": rec["is_post_cutoff"],
                    "title": rec["title"],
                    "source_url": rec["source_url"],
                    "score_qwen": _r4(float(sq[local_i])),
                    "score_granite": _r4(float(sg[local_i])),
                    "score_consensus": _r4(float(0.5 * (sq[local_i] + sg[local_i]))),
                    "excerpt": _excerpt_2sents(rec, masked=False, max_chars=240),
                }

            return {
                "n": int(n_s),
                "underpowered": bool(n_s < 12),
                "pearson_r": _r4(float(r_val)),
                "pearson_p": _fmt_p(float(r_p)),
                "spearman_rho": _r4(float(rho_val)),
                "spearman_p": _fmt_p(float(rho_p)),
                "sign_agreement_raw_zero": _r4(float(sgn_raw_k / n_s)),
                "sign_agree_count_raw_zero": sgn_raw_k,
                "binom_p_raw_zero": _fmt_p(sgn_raw_p),
                "sign_agreement_centered": _r4(float(sgn_ctr_k / n_s)),
                "sign_agree_count_centered": sgn_ctr_k,
                "binom_p_centered": _fmt_p(sgn_ctr_p),
                "pole_industry_entropy_norm": [_r4(ent_pos), _r4(ent_neg)],
                "top5_pole_plus": [_item(int(k)) for k in ord_c[-5:][::-1]],
                "top5_pole_minus": [_item(int(k)) for k in ord_c[:5]],
                "_scatter": [
                    {
                        "id": records[int(idxs[k])]["incident_id"],
                        "ind": int(ind_s[k]),
                        "sq": round(float(sq[k]), 4),
                        "sg": round(float(sg[k]), 4),
                    }
                    for k in range(n_s)
                ],
            }

        results[aname] = {
            "study5_physical_hypothesis": iso_descriptions[aname],
            "study5_noncs_axis_cos_qg": iso["noncs_axis_cos_qg"],
            "consensus_assigned_hard": _eval_subset(hard_idx),
            "top32_affinity_sensitivity": _eval_subset(top32_idx),
        }

    return results


# ---------------------------------------------------------------------------
# Audit 5 — Wild "Mendeleev Hole" Scan in the 5D Residual (P_{A1..A8}^perp)
# ---------------------------------------------------------------------------


def run_audit5_mendeleev_holes(
    records: list[dict[str, Any]],
    proj: dict[str, Any],
    locked: dict[str, Any],
    *,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit 5: Project wild incidents into locked 5D P_{A1..A8}^perp (raw & domain-whitened) & find pockets."""
    n = len(records)
    industries = [r["industry"] for r in records]
    ind_idx = np.array([INDUSTRIES.index(r["industry"]) for r in records], dtype=np.int64)

    pq_perp = locked["perp_q"]
    pg_perp = locked["perp_g"]
    Qq_perp, Pq_perp = pq_perp["Q_perp"], pq_perp["P_perp"]
    Qg_perp, Pg_perp = pg_perp["Q_perp"], pg_perp["P_perp"]

    # 1. Raw industry-centered projection into locked 5D P_perp
    Xq_raw = proj["qwen"]["qcu"]
    Xg_raw = proj["granite"]["qcu"]
    Zq_raw = Xq_raw @ Qq_perp  # (N, 5)
    Zg_raw = Xg_raw @ Qg_perp
    Rq_raw = Xq_raw @ Pq_perp  # (N, 12) for direct unrotated correlation in shared 12D Quotient space
    Rg_raw = Xg_raw @ Pg_perp

    # 2. Unsupervised domain-whitened projection inside P_perp (strips industry centroid tilt & covariance anisotropy)
    Zq_wh = _symmetric_zca_whiten(Zq_raw, industries, ridge=0.10, per_industry=True)
    Zg_wh = _symmetric_zca_whiten(Zg_raw, industries, ridge=0.10, per_industry=True)
    Rq_wh = Zq_wh @ Qq_perp.T  # embed back into shared 12D space (exact orthogonal map!)
    Rg_wh = Zg_wh @ Qg_perp.T
    Rc_wh = 0.5 * (Rq_wh + Rg_wh)

    def _eval_perp_view(Zq: np.ndarray, Zg: np.ndarray, Rq: np.ndarray, Rg: np.ndarray, Xq: np.ndarray, Xg: np.ndarray, p_seed: int) -> dict[str, Any]:
        var_q = float(np.sum(Zq ** 2) / max(float(np.sum(Xq ** 2)), 1e-15))
        var_g = float(np.sum(Zg ** 2) / max(float(np.sum(Xg ** 2)), 1e-15))
        # Direct unrotated correlation in shared 12D space
        r_dir_12 = float(np.sum(Rq * Rg) / max(float(np.linalg.norm(Rq) * np.linalg.norm(Rg)), 1e-15))
        align = _cross_species_alignment_with_perm(Zq, Zg, n_perm=n_perm, seed=p_seed)

        # Industry R^2 on top canonical variate cv1
        Zq_c = Zq - Zq.mean(axis=0, keepdims=True)
        Zg_c = Zg - Zg.mean(axis=0, keepdims=True)
        Qq_qr, _ = np.linalg.qr(Zq_c, mode="reduced")
        Qg_qr, _ = np.linalg.qr(Zg_c, mode="reduced")
        U_cc, _, Vt_cc = np.linalg.svd(Qq_qr.T @ Qg_qr, full_matrices=False)
        cv1_q = Qq_qr @ U_cc[:, 0]
        cv1_g = Qg_qr @ Vt_cc[0, :]
        cv1_c = 0.5 * (cv1_q + cv1_g)
        dom_r2 = float(
            sum(
                np.sum(ind_idx == d) * (cv1_c[ind_idx == d].mean() - cv1_c.mean()) ** 2
                for d in range(4)
                if np.any(ind_idx == d)
            )
            / max(float(np.sum((cv1_c - cv1_c.mean()) ** 2)), 1e-15)
        )
        # Also permutation p-value for direct 12D aligned correlation
        rng_d = np.random.default_rng(p_seed + 50)
        Rq_n = Rq / max(float(np.linalg.norm(Rq)), 1e-15)
        Rg_n = Rg / max(float(np.linalg.norm(Rg)), 1e-15)
        null_d = np.zeros(n_perm, dtype=np.float64)
        for st in range(0, n_perm, 1000):
            sz = min(1000, n_perm - st)
            pm = np.argsort(rng_d.random((sz, n)), axis=1)
            null_d[st : st + sz] = np.einsum("ni,pni->p", Rq_n, Rg_n[pm])
        p_dir_12 = float((np.sum(null_d >= r_dir_12 - 1e-12) + 1) / (n_perm + 1))

        return {
            "perp_dim": int(Zq.shape[1]),
            "residual_var_frac_qwen": _r4(var_q),
            "residual_var_frac_granite": _r4(var_g),
            "r_direct_12D_shared": _r4(r_dir_12),
            "p_direct_12D_shared": _fmt_p(p_dir_12),
            "r_proc": align["r_proc"],
            "p_proc": align["p_proc"],
            "mean_cc": align["mean_cc"],
            "p_mean_cc": align["p_mean_cc"],
            "canonical_corrs": align["canonical_corrs"],
            "cv1_cross_species_r": _r4(float(pearsonr(cv1_q, cv1_g)[0])),
            "cv1_industry_r2": _r4(dom_r2),
        }

    raw_perp_audit = _eval_perp_view(Zq_raw, Zg_raw, Rq_raw, Rg_raw, Xq_raw, Xg_raw, seed + 501)
    wh_perp_audit = _eval_perp_view(
        Zq_wh, Zg_wh, Rq_wh, Rg_wh, proj["qwen"]["q_ind_white"], proj["granite"]["q_ind_white"], seed + 502
    )

    # Cross-species spherical clustering sweep K = 3..6 inside domain-whitened P_perp (using shared 12D embedding Rq_wh, Rg_wh!)
    # Working in Rq_wh / Rg_wh (rank 5 inside shared R^12) guarantees Qwen & Granite share the SAME coordinate frame!
    k_sweep: list[dict[str, Any]] = []
    best_k_pack: dict[str, Any] | None = None

    # Precompute TF-IDF on masked texts for objective characteristic-keyword inspection of candidate pockets
    vec_kw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.6, stop_words="english")
    X_kw = vec_kw.fit_transform([r["crisis_text_masked"] for r in records]).toarray()
    kw_names = vec_kw.get_feature_names_out()

    for k_c in (3, 4, 5, 6):
        lq, Cq, _ = spherical_kmeans(Rq_wh, k_c, n_init=40, seed=seed + k_c)
        lg, Cg, _ = spherical_kmeans(Rg_wh, k_c, n_init=40, seed=seed + k_c)
        lc, Cc, _ = spherical_kmeans(Rc_wh, k_c, n_init=40, seed=seed + k_c)

        ari_qg = float(adjusted_rand_score(lq, lg))
        nmi_qg = float(normalized_mutual_info_score(lq, lg))
        # Fast 1,000-perm ARI null
        rng_a = np.random.default_rng(seed + 520 + k_c)
        ari_null = np.array([adjusted_rand_score(lq, lg[rng_a.permutation(n)]) for _ in range(500)], dtype=np.float64)
        ari_p = float((np.sum(ari_null >= ari_qg - 1e-12) + 1) / (len(ari_null) + 1))

        # Align Q and G cluster IDs to Consensus cluster IDs via Hungarian on overlap matrix
        def _align_to_cons(lbl: np.ndarray, C_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            ov = np.zeros((k_c, k_c), dtype=np.int64)
            for c_i in range(k_c):
                for m_j in range(k_c):
                    ov[c_i, m_j] = int(np.sum((lc == c_i) & (lbl == m_j)))
            ri, ci = linear_sum_assignment(-ov)
            inv = {int(ci[r]): int(ri[r]) for r in range(k_c)}
            lbl_al = np.array([inv[int(x)] for x in lbl], dtype=np.int64)
            C_al = np.zeros_like(C_m)
            for r in range(k_c):
                C_al[ri[r]] = C_m[ci[r]]
            return lbl_al, C_al

        lq_al, Cq_al = _align_to_cons(lq, Cq)
        lg_al, Cg_al = _align_to_cons(lg, Cg)

        pockets: list[dict[str, Any]] = []
        ents = []
        for c_id in range(k_c):
            mc = lc == c_id
            sz = int(np.sum(mc))
            ind_cnts = {INDUSTRIES[d]: int(np.sum(ind_idx[mc] == d)) for d in range(4)}
            n_inds_rep = sum(1 for v in ind_cnts.values() if v >= 3)
            ent = _domain_entropy_norm(ind_idx[mc], n_domains=4)
            ents.append(ent)
            # Qwen <-> Granite agreement on this pocket (centroid cosine & F1 overlap)
            cent_cos_qg = float(np.dot(_row_normalize(Cq_al[c_id]), _row_normalize(Cg_al[c_id])))
            mq = lq_al == c_id
            mg = lg_al == c_id
            inter_qg = int(np.sum(mq & mg))
            f1_qg = float(2.0 * inter_qg / max(int(np.sum(mq) + np.sum(mg)), 1))

            # Top characteristic TF-IDF terms (difference vs rest of corpus)
            diff_kw = X_kw[mc].mean(axis=0) - X_kw[~mc].mean(axis=0)
            top_kw = [
                str(kw_names[idx_w])
                for idx_w in np.argsort(-diff_kw)[:10]
                if not str(kw_names[idx_w]).startswith(("org_", "host_", "id_", "date", "time"))
            ][:6]

            # Pick 4 cross-industry exemplars (1 highest-cosine incident per represented industry!)
            sims_c = _row_normalize(Rc_wh) @ _row_normalize(Cc[c_id])
            exemplars: list[dict[str, Any]] = []
            for d_i, ind_name in enumerate(INDUSTRIES):
                cand = np.where(mc & (ind_idx == d_i))[0]
                if len(cand) == 0:
                    continue
                best_i = int(cand[np.argmax(sims_c[cand])])
                rec = records[best_i]
                exemplars.append(
                    {
                        "incident_id": rec["incident_id"],
                        "industry": rec["industry"],
                        "incident_date": rec["incident_date"],
                        "is_post_cutoff": rec["is_post_cutoff"],
                        "title": rec["title"],
                        "source_url": rec["source_url"],
                        "cos_to_pocket": _r4(float(sims_c[best_i])),
                        "qwen_agrees": bool(lq_al[best_i] == c_id),
                        "granite_agrees": bool(lg_al[best_i] == c_id),
                        "excerpt": _excerpt_2sents(rec, masked=False, max_chars=240),
                    }
                )

            pockets.append(
                {
                    "pocket_id": f"K{k_c}_P{c_id + 1}",
                    "size": sz,
                    "n_industries_ge3": n_inds_rep,
                    "industry_counts": ind_cnts,
                    "norm_industry_entropy": _r4(ent),
                    "qwen_granite_centroid_cos": _r4(cent_cos_qg),
                    "qwen_granite_member_f1": _r4(f1_qg),
                    "passes_cross_industry_and_qg_gate": bool(n_inds_rep >= 3 and cent_cos_qg >= 0.45 and f1_qg >= 0.35),
                    "characteristic_terms": top_kw,
                    "cross_industry_exemplars": exemplars,
                }
            )

        row_k = {
            "K_clus": int(k_c),
            "cross_species_ari": _r4(ari_qg),
            "cross_species_ari_p": _fmt_p(ari_p),
            "cross_species_nmi": _r4(nmi_qg),
            "mean_norm_industry_entropy": _r4(float(np.mean(ents))),
            "min_norm_industry_entropy": _r4(float(np.min(ents))),
            "pockets": pockets,
        }
        k_sweep.append(row_k)
        if best_k_pack is None or ari_qg > best_k_pack["cross_species_ari"]:
            best_k_pack = row_k

    # Surface Top 3 cross-industry candidate "unnamed element" pockets from best-ARI K (fallback across K=3..6)
    assert best_k_pack is not None
    cands = sorted(
        best_k_pack["pockets"],
        key=lambda p: (
            1 if p["passes_cross_industry_and_qg_gate"] else 0,
            p["qwen_granite_member_f1"] * p["norm_industry_entropy"],
            p["qwen_granite_centroid_cos"],
        ),
        reverse=True,
    )
    top3_pockets = cands[:3]

    return {
        "basis_invariants": {
            "qwen_perp_dim": pq_perp["perp_dim"],
            "granite_perp_dim": pg_perp["perp_dim"],
            "qwen_max_orth_err": float(f"{pq_perp['max_orth_err']:.3e}"),
            "granite_max_orth_err": float(f"{pg_perp['max_orth_err']:.3e}"),
        },
        "raw_industry_centered_P_perp": raw_perp_audit,
        "domain_whitened_P_perp": wh_perp_audit,
        "clustering_sweep_K3_to_K6": k_sweep,
        "best_K_by_cross_species_ari": int(best_k_pack["K_clus"]),
        "top3_candidate_unnamed_pockets": top3_pockets,
    }


# ---------------------------------------------------------------------------
# Deterministic Pure-Stdlib 4-Panel SVG Figure (`fig_wild_postmortems.svg`)
# ---------------------------------------------------------------------------


def build_wild_postmortems_svg(
    records: list[dict[str, Any]],
    audit1: dict[str, Any],
    audit2: dict[str, Any],
    audit3: dict[str, Any],
    audit4: dict[str, Any],
    audit5: dict[str, Any],
) -> str:
    """Render deterministic 4-panel pure-stdlib SVG summarizing Audits 1-5."""
    C_BG = "#ffffff"
    C_CARD = "#f8fafc"
    C_BORDER = "#dbe3ee"
    C_GRID = "#e2e8f0"
    C_INK = "#0f172a"
    C_MUTED = "#475569"
    C_SLATE = "#64748b"
    C_BLUE = "#2563eb"
    C_TEAL = "#0d9488"
    C_CORAL = "#e11d48"
    C_AMBER = "#d97706"
    C_EMERALD = "#059669"
    C_VIOLET = "#7c3aed"
    IND_COLS = (C_BLUE, C_CORAL, C_TEAL, C_AMBER)
    FONT_SANS = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
    FONT_MONO = "'SFMono-Regular', Menlo, Monaco, Consolas, monospace"

    W, H = 1480, 960
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="Wild Multi-Industry Postmortem Atlas Stress Test (Audits 1-5)">',
        "<defs>",
        "  <style>",
        f"    .title {{ font-family: {FONT_SANS}; font-size: 17px; font-weight: 700; fill: {C_INK}; }}",
        f"    .subtitle {{ font-family: {FONT_SANS}; font-size: 11.5px; font-weight: 400; fill: {C_MUTED}; }}",
        f"    .panel-title {{ font-family: {FONT_SANS}; font-size: 13.5px; font-weight: 700; fill: {C_INK}; }}",
        f"    .axis-label {{ font-family: {FONT_SANS}; font-size: 10.2px; font-weight: 600; fill: {C_MUTED}; }}",
        f"    .tick {{ font-family: {FONT_MONO}; font-size: 9.5px; fill: {C_SLATE}; }}",
        f"    .val {{ font-family: {FONT_MONO}; font-size: 9.5px; font-weight: 700; fill: {C_INK}; }}",
        f"    .note {{ font-family: {FONT_SANS}; font-size: 9.8px; fill: {C_MUTED}; }}",
        "  </style>",
        "</defs>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{C_BG}" rx="10"/>',
    ]

    a1_ic = audit1["centering_regimes"]["industry_centered"]
    a1_t6 = audit1["temporal_anti_memorization"]["industry_centered"]["quantum_6D"]
    a1_rm = audit1["raw_vs_entity_masked"]
    a3_rp = audit3["real_action_pairs_all"]
    a5_wh = audit5["domain_whitened_P_perp"]

    out.append(
        '<text x="26" y="32" class="title">Wild Multi-Industry Postmortem Atlas Stress Test — '
        'Zero-Refit Falsification of Study 5 Geometric Laws</text>'
    )
    out.append(
        f'<text x="26" y="51" class="subtitle">N={len(records)} authentic public incidents across 4 industries '
        f'(Pre={a1_t6["n_pre"]} / Strict Post≥{CUTOFF_DATE}={a1_t6["n_post"]}) · '
        f'6D Q↔G r_proc={a1_ic["quantum_6D_u1_to_u6"]["r_proc"]:.3f} (p={a1_ic["quantum_6D_u1_to_u6"]["p_proc"]:.1e}) · '
        f'Raw↔Masked 6D cos={a1_rm["consensus_6D_cos"]["mean_cos"]:.3f} · '
        f'5D P⊥ whitened r_proc={a5_wh["r_proc"]:.3f}</text>'
    )

    # =====================================================================
    # PANEL A (Top-Left): Pre- vs Post-Cutoff & Raw vs Masked Alignment
    # =====================================================================
    px, py, pw, ph = 24, 68, 706, 424
    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{C_CARD}" stroke="{C_BORDER}" rx="8"/>')
    out.append(f'<text x="{px + 16}" y="{py + 26}" class="panel-title">A. Cross-Species Alignment: Pre- vs. Post-Cutoff &amp; Raw vs. Masked</text>')
    out.append(
        f'<text x="{px + 16}" y="{py + 44}" class="note">Locked Study 5 tr_idx projectors (0 wild refit) · '
        f'Post−Pre 6D Δr_proc={a1_t6["diff_r_proc_post_minus_pre"]:+.3f} '
        f'95% CI [{a1_t6["ci95_diff_r_proc"][0]:+.3f}, {a1_t6["ci95_diff_r_proc"][1]:+.3f}]</text>'
    )

    ax0, ay0, aw, ah = px + 58, py + 76, 420, 260
    for yt in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = ay0 + ah * (1.0 - yt)
        out.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + aw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-dasharray="2,2"/>')
        out.append(f'<text x="{ax0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yt:.2f}</text>')

    a1_raw = audit1["centering_regimes"]["raw_locked_centering"]
    a1_wh = audit1["centering_regimes"]["industry_centered_whitened"]
    a1_t12 = audit1["temporal_anti_memorization"]["industry_centered"]["full_12D"]
    groups_a = [
        ("RawLock\n6D", a1_raw["quantum_6D_u1_to_u6"]["r_direct"], a1_raw["quantum_6D_u1_to_u6"]["r_proc"]),
        ("IndCtr\n6D", a1_ic["quantum_6D_u1_to_u6"]["r_direct"], a1_ic["quantum_6D_u1_to_u6"]["r_proc"]),
        ("IndWh\n6D", a1_wh["quantum_6D_u1_to_u6"]["r_direct"], a1_wh["quantum_6D_u1_to_u6"]["r_proc"]),
        ("PreCut\n6D", a1_t6["pre_r_direct"], a1_t6["pre_r_proc"]),
        ("PostCut\n6D", a1_t6["post_r_direct"], a1_t6["post_r_proc"]),
        ("Comp\n7..12", a1_ic["complement_6D_u7_to_u12"]["r_direct"], a1_ic["complement_6D_u7_to_u12"]["r_proc"]),
    ]
    gw = aw / len(groups_a)
    for gi, (lbl, r_dir, r_pr) in enumerate(groups_a):
        gx = ax0 + gi * gw + 10
        h_d = max(0.0, min(1.0, r_dir)) * ah
        h_p = max(0.0, min(1.0, r_pr)) * ah
        col_d = C_EMERALD if "PostCut" in lbl else C_BLUE
        col_p = C_TEAL if "PostCut" in lbl else "#60a5fa"
        out.append(f'<rect x="{gx:.1f}" y="{ay0 + ah - h_d:.1f}" width="21" height="{h_d:.1f}" fill="{col_d}" rx="2"/>')
        out.append(f'<rect x="{gx + 23:.1f}" y="{ay0 + ah - h_p:.1f}" width="21" height="{h_p:.1f}" fill="{col_p}" rx="2"/>')
        out.append(f'<text x="{gx + 10.5:.1f}" y="{ay0 + ah - h_d - 4:.1f}" text-anchor="middle" class="tick">{r_dir:.2f}</text>')
        out.append(f'<text x="{gx + 33.5:.1f}" y="{ay0 + ah - h_p - 4:.1f}" text-anchor="middle" class="tick">{r_pr:.2f}</text>')
        l1, l2 = lbl.split("\n")
        out.append(f'<text x="{gx + 22:.1f}" y="{ay0 + ah + 14}" text-anchor="middle" class="tick">{l1}</text>')
        out.append(f'<text x="{gx + 22:.1f}" y="{ay0 + ah + 26}" text-anchor="middle" class="tick">{l2}</text>')

    # Legend + Raw vs Masked side card inside Panel A
    out.append(f'<rect x="{ax0}" y="{ay0 + ah + 40}" width="10" height="8" fill="{C_BLUE}" rx="1"/>')
    out.append(f'<text x="{ax0 + 14}" y="{ay0 + ah + 48}" class="note">Direct unrotated r_direct</text>')
    out.append(f'<rect x="{ax0 + 175}" y="{ay0 + ah + 40}" width="10" height="8" fill="#60a5fa" rx="1"/>')
    out.append(f'<text x="{ax0 + 189}" y="{ay0 + ah + 48}" class="note">O(k) Procrustes r_proc (green = Post≥2025-08)</text>')

    rx_card, ry_card = ax0 + aw + 18, ay0
    out.append(f'<rect x="{rx_card}" y="{ry_card}" width="194" height="{ah}" fill="#ffffff" stroke="{C_BORDER}" rx="6"/>')
    out.append(f'<text x="{rx_card + 10}" y="{ry_card + 22}" class="axis-label">Raw vs. Entity-Masked</text>')
    out.append(f'<text x="{rx_card + 10}" y="{ry_card + 36}" class="tick">N={a1_rm["n_subset"]} stratified</text>')
    rm_rows = [
        ("Cons 6D cos", a1_rm["consensus_6D_cos"]["mean_cos"]),
        ("Qwen 6D cos", a1_rm["qwen_6D_cos"]["mean_cos"]),
        ("Gran 6D cos", a1_rm["granite_6D_cos"]["mean_cos"]),
        ("Cons 12D cos", a1_rm["consensus_12D_cos"]["mean_cos"]),
        ("Raw 6D r_dir", a1_rm["subset_cross_species_alignment"]["raw_6D_r_direct"]),
        ("Mask 6D r_dir", a1_rm["subset_cross_species_alignment"]["masked_6D_r_direct"]),
        ("Post 12D r_p", a1_t12["post_r_proc"]),
    ]
    for idx_r, (k_l, v_r) in enumerate(rm_rows):
        yy = ry_card + 62 + idx_r * 27
        out.append(f'<text x="{rx_card + 10}" y="{yy}" class="tick">{k_l}</text>')
        out.append(f'<rect x="{rx_card + 106}" y="{yy - 9}" width="{max(2.0, min(1.0, v_r) * 76):.1f}" height="10" fill="{C_TEAL}" opacity="0.82" rx="2"/>')
        out.append(f'<text x="{rx_card + 184}" y="{yy}" text-anchor="end" class="val">{v_r:.2f}</text>')

    # =====================================================================
    # PANEL B (Top-Right): Real Remediation vs SLA-Theater + Case-Shuffle
    # =====================================================================
    bx, by, bw, bh = 748, 68, 708, 424
    out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="{C_CARD}" stroke="{C_BORDER}" rx="8"/>')
    out.append(f'<text x="{bx + 16}" y="{by + 26}" class="panel-title">B. Real Remediation vs. SLA-Theater &amp; Case-Shuffle Causal Proof</text>')
    a3_sp = audit3["synthetic_placebo_pairs"]
    a3_curl = audit3["wild_4quartile_trajectory_curl"]
    out.append(
        f'<text x="{bx + 16}" y="{by + 44}" class="note">Real Action Pairs N={a3_rp["n_pairs"]} · '
        f'Control Placebo Pairs N={a3_sp["n_pairs"]} · '
        f'Wild 4-Qtr Curl ||J||/||L||={a3_curl["qwen_curl_norm_frac"]:.3f}/{a3_curl["granite_curl_norm_frac"]:.3f} '
        f'(S5: 0.279)</text>'
    )

    bx0, by0, b_w, b_h = bx + 195, by + 68, 468, 300
    for xv in (0.0, 0.25, 0.50, 0.75, 1.0):
        xx = bx0 + xv * b_w
        stroke_c = C_CORAL if abs(xv - 0.50) < 1e-6 else C_GRID
        sw_l = "1.3" if abs(xv - 0.50) < 1e-6 else "0.8"
        out.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0 + b_h}" stroke="{stroke_c}" stroke-width="{sw_l}" stroke-dasharray="3,2"/>')
        out.append(f'<text x="{xx:.1f}" y="{by0 + b_h + 15}" text-anchor="middle" class="tick">{int(xv * 100)}%</text>')

    bars_b = []
    if a3_rp["n_pairs"] > 0:
        bars_b.extend(
            [
                ("Real: v1.1 8-wt (Cons)", a3_rp["v1_1_8wt_bilinear_law"]["consensus"]["win_rate"], C_BLUE),
                ("Real: 6D M_rem (Cons)", a3_rp["conjugate_6D_M_rem_operator"]["consensus"]["win_rate"], C_TEAL),
                ("Real: v1.1 Q→G / G→Q", 0.5 * (a3_rp["v1_1_8wt_bilinear_law"]["cross_species_Q_to_G"]["win_rate"] + a3_rp["v1_1_8wt_bilinear_law"]["cross_species_G_to_Q"]["win_rate"]), C_VIOLET),
                ("Real: Case-Shuffle (v1.1)", a3_rp["case_shuffle_causal_proof"]["v1_1_8wt_consensus"]["shuffled_mean_wr"], C_CORAL),
                ("Real: Case-Shuffle (6D)", a3_rp["case_shuffle_causal_proof"]["conjugate_6D_M_rem_consensus"]["shuffled_mean_wr"], "#fb7185"),
                ("Real: Length Baseline", a3_rp["baselines"]["length_longer_wins"]["win_rate"], C_SLATE),
                ("Real: S5 TF-IDF Baseline", a3_rp["baselines"]["study5_locked_tfidf_pair_baseline"]["win_rate"], "#94a3b8"),
            ]
        )
    if a3_sp["n_pairs"] > 0:
        bars_b.extend(
            [
                ("Placebo: v1.1 8-wt (Cons)", a3_sp["v1_1_8wt_bilinear_law"]["consensus"]["win_rate"], C_EMERALD),
                ("Placebo: 6D M_rem (Cons)", a3_sp["conjugate_6D_M_rem_operator"]["consensus"]["win_rate"], "#10b981"),
                ("Placebo: Case-Shuffle", a3_sp["case_shuffle_causal_proof"]["v1_1_8wt_consensus"]["shuffled_mean_wr"], C_AMBER),
            ]
        )
    row_bh = b_h / max(len(bars_b), 1)
    for bi, (lbl, wr, col) in enumerate(bars_b):
        yy = by0 + bi * row_bh + 4
        bh_bar = max(12.0, row_bh - 8.0)
        bw_val = max(2.0, min(1.0, wr) * b_w)
        out.append(f'<text x="{bx0 - 8}" y="{yy + bh_bar * 0.72:.1f}" text-anchor="end" class="tick">{escape(lbl)}</text>')
        out.append(f'<rect x="{bx0:.1f}" y="{yy:.1f}" width="{bw_val:.1f}" height="{bh_bar:.1f}" fill="{col}" opacity="0.86" rx="2"/>')
        out.append(f'<text x="{bx0 + bw_val + 6:.1f}" y="{yy + bh_bar * 0.72:.1f}" class="val">{wr * 100:.1f}%</text>')

    out.append(
        f'<text x="{bx + 16}" y="{by + bh - 12}" class="note">Dashed red = 50% chance · '
        f'Wild J_curl Q↔G cos={a3_curl["J_curl_cross_species_frob_cos"]:.3f} (p={a3_curl["J_curl_cross_species_p"]:.1e})</text>'
    )

    # =====================================================================
    # PANEL C (Bottom-Left): Wild Cross-Industry 6D Map & Isotope Transfer
    # =====================================================================
    cx, cy, cw, ch = 24, 510, 706, 426
    out.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="{C_CARD}" stroke="{C_BORDER}" rx="8"/>')
    a2_a6 = audit2["archetype_assignment_6D"]
    out.append(f'<text x="{cx + 16}" y="{cy + 26}" class="panel-title">C. Wild Cross-Industry 6D Map &amp; Isotope Axis Transfer</text>')
    out.append(
        f'<text x="{cx + 16}" y="{cy + 44}" class="note">Q↔G Top-1 archetype agree={a2_a6["qwen_granite_top1_agreement"]*100:.1f}% '
        f'(κ={a2_a6["cohen_kappa"]:.3f}, Top-3={a2_a6["top3_any_overlap_rate"]*100:.1f}%) · '
        f'6D x-ind twin TF-IDF cos={audit2["retrieval_comparison"]["quantum_6D_consensus"]["mean_lexical_tfidf_word_cos"]:.3f}</text>'
    )

    # Left scatter: 2D PCA of consensus 6D Quantum Numbers colored by industry
    Z6_c = audit2["_internal"]["Z6_c"]
    Zc_0 = Z6_c - Z6_c.mean(axis=0, keepdims=True)
    _, _, Vt_2d = np.linalg.svd(Zc_0, full_matrices=False)
    xy = Zc_0 @ Vt_2d[:2].T
    sx0, sy0, sw_s, sh_s = cx + 22, cy + 68, 330, 300
    out.append(f'<rect x="{sx0}" y="{sy0}" width="{sw_s}" height="{sh_s}" fill="#ffffff" stroke="{C_BORDER}" rx="5"/>')
    out.append(f'<line x1="{sx0 + sw_s*0.5:.1f}" y1="{sy0}" x2="{sx0 + sw_s*0.5:.1f}" y2="{sy0 + sh_s}" stroke="{C_GRID}" stroke-dasharray="2,2"/>')
    out.append(f'<line x1="{sx0}" y1="{sy0 + sh_s*0.5:.1f}" x2="{sx0 + sw_s}" y2="{sy0 + sh_s*0.5:.1f}" stroke="{C_GRID}" stroke-dasharray="2,2"/>')
    xmax = max(0.2, float(np.max(np.abs(xy[:, 0]))) * 1.12)
    ymax = max(0.2, float(np.max(np.abs(xy[:, 1]))) * 1.12)
    for i, r in enumerate(records):
        ii = INDUSTRIES.index(r["industry"])
        px_i = sx0 + (0.5 + 0.45 * float(xy[i, 0]) / xmax) * sw_s
        py_i = sy0 + (0.5 - 0.45 * float(xy[i, 1]) / ymax) * sh_s
        if r["is_post_cutoff"]:
            out.append(f'<rect x="{px_i - 3.0:.1f}" y="{py_i - 3.0:.1f}" width="6.0" height="6.0" fill="{IND_COLS[ii]}" stroke="{C_INK}" stroke-width="0.6" opacity="0.88" rx="1"/>')
        else:
            out.append(f'<circle cx="{px_i:.1f}" cy="{py_i:.1f}" r="3.0" fill="{IND_COLS[ii]}" opacity="0.65"/>')
    out.append(f'<text x="{sx0 + sw_s*0.5:.1f}" y="{sy0 + sh_s + 14}" text-anchor="middle" class="tick">Wild 6D Quantum PC1 (■ Post≥2025-08, ● Pre)</text>')

    # Industry legend
    for ii, ind in enumerate(INDUSTRIES):
        lx = cx + 24 + ii * 168
        ly = cy + ch - 12
        out.append(f'<circle cx="{lx}" cy="{ly - 3}" r="4" fill="{IND_COLS[ii]}"/>')
        out.append(f'<text x="{lx + 8}" y="{ly}" class="note">{escape(INDUSTRY_SHORT[ind])}</text>')

    # Right sub-panel inside Panel C: Best Isotope Transfer Scatter (Qwen3 vs Granite) + A2/A8/A6 table
    ix0, iy0, iw_s, ih_s = sx0 + sw_s + 24, sy0, 312, 200
    # Pick highest-r isotope among A2, A8, A6 (using top32_affinity if hard is small, else hard)
    feat_iso_name = "A2_Congestion_Thrashing"
    best_iso_r = -2.0
    for aname in ("A2_Congestion_Thrashing", "A8_Cascading_Spillover", "A6_Buffer_Cliff_Collapse"):
        sub = audit4[aname]["consensus_assigned_hard"]
        if sub["n"] >= 8 and sub["pearson_r"] > best_iso_r:
            best_iso_r = sub["pearson_r"]
            feat_iso_name = aname
    f_sub = audit4[feat_iso_name]["consensus_assigned_hard"]
    if f_sub["n"] < 8:
        f_sub = audit4[feat_iso_name]["top32_affinity_sensitivity"]

    out.append(f'<rect x="{ix0}" y="{iy0}" width="{iw_s}" height="{ih_s}" fill="#ffffff" stroke="{C_BORDER}" rx="5"/>')
    out.append(f'<line x1="{ix0 + iw_s*0.5:.1f}" y1="{iy0}" x2="{ix0 + iw_s*0.5:.1f}" y2="{iy0 + ih_s}" stroke="{C_GRID}" stroke-dasharray="2,2"/>')
    out.append(f'<line x1="{ix0}" y1="{iy0 + ih_s*0.5:.1f}" x2="{ix0 + iw_s}" y2="{iy0 + ih_s*0.5:.1f}" stroke="{C_GRID}" stroke-dasharray="2,2"/>')
    sc_pts = f_sub.get("_scatter", [])
    if sc_pts:
        m_abs = max(0.15, max(max(abs(p["sq"]), abs(p["sg"])) for p in sc_pts) * 1.15)
        for p in sc_pts:
            px_p = ix0 + (0.5 + 0.44 * p["sq"] / m_abs) * iw_s
            py_p = iy0 + (0.5 - 0.44 * p["sg"] / m_abs) * ih_s
            out.append(f'<circle cx="{px_p:.1f}" cy="{py_p:.1f}" r="3.8" fill="{IND_COLS[p["ind"]]}" stroke="#ffffff" stroke-width="0.6" opacity="0.88"/>')
    out.append(f'<text x="{ix0 + 8}" y="{iy0 + 15}" class="axis-label">Isotope: {escape(ARCHETYPE_SHORT[feat_iso_name])} (N={f_sub["n"]}, r={f_sub["pearson_r"]:.2f})</text>')
    out.append(f'<text x="{ix0 + iw_s*0.5:.1f}" y="{iy0 + ih_s + 13}" text-anchor="middle" class="tick">Qwen3 vs. Granite Locked Isotope Axis</text>')

    # Mini summary table for A2, A8, A6 below inset scatter
    ty0 = iy0 + ih_s + 30
    out.append(f'<text x="{ix0}" y="{ty0}" class="axis-label">Locked Isotope Transfer (Hard / Top-32):</text>')
    for idx_i, aname in enumerate(("A2_Congestion_Thrashing", "A8_Cascading_Spillover", "A6_Buffer_Cliff_Collapse")):
        h_s = audit4[aname]["consensus_assigned_hard"]
        t_s = audit4[aname]["top32_affinity_sensitivity"]
        yy = ty0 + 18 + idx_i * 18
        out.append(
            f'<text x="{ix0}" y="{yy}" class="tick">'
            f'{ARCHETYPE_SHORT[aname]}: Hard(N={h_s["n"]:2d}) r={h_s["pearson_r"]:+.2f} '
            f'sgn={h_s["sign_agreement_centered"]*100:4.0f}% | T32 r={t_s["pearson_r"]:+.2f}</text>'
        )

    # =====================================================================
    # PANEL D (Bottom-Right): 5D Mendeleev Residual Pockets & Cross-Industry Entropy
    # =====================================================================
    dx, dy, dw, dh = 748, 510, 708, 426
    out.append(f'<rect x="{dx}" y="{dy}" width="{dw}" height="{dh}" fill="{C_CARD}" stroke="{C_BORDER}" rx="8"/>')
    out.append(f'<text x="{dx + 16}" y="{dy + 26}" class="panel-title">D. 5D Mendeleev Residual (P⊥) Pockets &amp; Industry Entropy</text>')
    out.append(
        f'<text x="{dx + 16}" y="{dy + 44}" class="note">Domain-whitened P⊥: r_proc={a5_wh["r_proc"]:.3f} (p={a5_wh["p_proc"]:.1e}) · '
        f'r_direct={a5_wh["r_direct_12D_shared"]:.3f} · industry R²={a5_wh["cv1_industry_r2"]:.4f} · '
        f'Best K={audit5["best_K_by_cross_species_ari"]}</text>'
    )

    # Top half of Panel D: K = 3..6 Cross-Species ARI & Industry Entropy bars
    dx0, dy0, d_w, d_h = dx + 56, dy + 72, 616, 130
    for yt in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = dy0 + d_h * (1.0 - yt)
        out.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + d_w}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-dasharray="2,2"/>')
        out.append(f'<text x="{dx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yt:.2f}</text>')

    sweep = audit5["clustering_sweep_K3_to_K6"]
    sw_step = d_w / len(sweep)
    for si, row in enumerate(sweep):
        gx = dx0 + si * sw_step + 24
        h_ari = max(0.0, min(1.0, row["cross_species_ari"])) * d_h
        h_ent = max(0.0, min(1.0, row["mean_norm_industry_entropy"])) * d_h
        h_min = max(0.0, min(1.0, row["min_norm_industry_entropy"])) * d_h
        out.append(f'<rect x="{gx:.1f}" y="{dy0 + d_h - h_ari:.1f}" width="26" height="{h_ari:.1f}" fill="{C_VIOLET}" rx="2"/>')
        out.append(f'<rect x="{gx + 30:.1f}" y="{dy0 + d_h - h_ent:.1f}" width="26" height="{h_ent:.1f}" fill="{C_TEAL}" rx="2"/>')
        out.append(f'<rect x="{gx + 60:.1f}" y="{dy0 + d_h - h_min:.1f}" width="26" height="{h_min:.1f}" fill="#99f6e4" stroke="{C_TEAL}" stroke-width="0.8" rx="2"/>')
        out.append(f'<text x="{gx + 13:.1f}" y="{dy0 + d_h - h_ari - 3:.1f}" text-anchor="middle" class="tick">{row["cross_species_ari"]:.2f}</text>')
        out.append(f'<text x="{gx + 43:.1f}" y="{dy0 + d_h - h_ent - 3:.1f}" text-anchor="middle" class="tick">{row["mean_norm_industry_entropy"]:.2f}</text>')
        out.append(f'<text x="{gx + 43:.1f}" y="{dy0 + d_h + 15}" text-anchor="middle" class="tick">K = {row["K_clus"]}</text>')

    out.append(f'<rect x="{dx0}" y="{dy0 + d_h + 25}" width="10" height="8" fill="{C_VIOLET}" rx="1"/>')
    out.append(f'<text x="{dx0 + 14}" y="{dy0 + d_h + 33}" class="note">Cross-species ARI(Q,G)</text>')
    out.append(f'<rect x="{dx0 + 165}" y="{dy0 + d_h + 25}" width="10" height="8" fill="{C_TEAL}" rx="1"/>')
    out.append(f'<text x="{dx0 + 179}" y="{dy0 + d_h + 33}" class="note">Mean H(ind)/log4</text>')
    out.append(f'<rect x="{dx0 + 310}" y="{dy0 + d_h + 25}" width="10" height="8" fill="#99f6e4" stroke="{C_TEAL}" stroke-width="0.8" rx="1"/>')
    out.append(f'<text x="{dx0 + 324}" y="{dy0 + d_h + 33}" class="note">Min pocket H(ind)/log4</text>')

    # Bottom half of Panel D: Top 3 Candidate "Unnamed Element" Pockets stacked industry bars
    py_d = dy0 + d_h + 56
    out.append(f'<text x="{dx + 16}" y="{py_d}" class="axis-label">Top 3 Cross-Industry Candidate Unnamed Pockets (Industry Composition &amp; Q↔G F1):</text>')
    top3 = audit5["top3_candidate_unnamed_pockets"]
    for pi, p in enumerate(top3):
        yy = py_d + 20 + pi * 42
        tot = max(p["size"], 1)
        out.append(
            f'<text x="{dx + 18}" y="{yy + 10}" class="tick">'
            f'{escape(p["pocket_id"])} (N={tot:2d}, H={p["norm_industry_entropy"]:.2f}, '
            f'Q↔G cos={p["qwen_granite_centroid_cos"]:.2f}, F1={p["qwen_granite_member_f1"]:.2f})</text>'
        )
        bar_x = dx + 332
        bar_w = 340
        cur_x = float(bar_x)
        for ii, ind in enumerate(INDUSTRIES):
            cnt = p["industry_counts"].get(ind, 0)
            seg_w = (cnt / tot) * bar_w
            if seg_w > 0.5:
                out.append(f'<rect x="{cur_x:.1f}" y="{yy - 1}" width="{seg_w:.1f}" height="15" fill="{IND_COLS[ii]}" opacity="0.88"/>')
                if seg_w >= 20:
                    out.append(f'<text x="{cur_x + seg_w*0.5:.1f}" y="{yy + 10}" text-anchor="middle" class="tick" style="fill:#ffffff;font-weight:700;">{cnt}</text>')
                cur_x += seg_w
        kw_str = ", ".join(p["characteristic_terms"][:5])
        out.append(f'<text x="{dx + 22}" y="{yy + 25}" class="note">Terms: {escape(kw_str)}</text>')

    out.append("</svg>")
    svg_text = "\n".join(out) + "\n"
    ET.fromstring(svg_text)
    return svg_text


# ---------------------------------------------------------------------------
# End-to-End Stage 3 Orchestrator (Zero PyTorch, < 30s, <= 2.5 GB RSS)
# ---------------------------------------------------------------------------


def run_wild_postmortem_analysis(
    *,
    cfg_path: str | Path = ROOT / "configs" / "system_atlas_primary.yaml",
    data_dir: Path = WILD_OUT_DIR,
    out_dir: Path | None = None,
    seed: int = 42,
    n_perm_a1: int = 5000,
    n_boot_a1: int = 2000,
    n_perm_shuffle: int = 100,
    n_perm_curl: int = 5000,
    n_perm_a5: int = 5000,
    n_bootstrap_v1_1: int = 200,
) -> dict[str, Any]:
    """Run all 5 falsifiable offline audits on authentic wild postmortems (ZERO PyTorch)."""
    torch_preloaded = "torch" in sys.modules
    t0 = time.monotonic()

    data_dir = Path(data_dir)
    out_dir = Path(out_dir) if out_dir is not None else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 12 / 12 SHA-256 Archive Integrity Check BEFORE writing outputs
    archives_before = verify_all_12_archives(DISCOVERY_PROBE_ARCHIVE_MANIFEST)
    if not archives_before["all_intact"] or archives_before["manifests_verified"] != 12:
        raise RuntimeError(f"12/12 archive integrity check failed before Stage 3: {archives_before}")

    cfg = load_config(cfg_path)
    mem_path = out_dir / "memory_wild_analysis.json"

    with PhaseMemoryProfiler(mem_path, limit_bytes=int(2.5e9)):
        records = load_wild_corpus(data_dir)
        with np.load(data_dir / "activations_qwen" / "wild_states.npz") as zf:
            ws_q = {k: zf[k].copy() for k in zf.files}
        with np.load(data_dir / "activations_granite" / "wild_states.npz") as zf:
            ws_g = {k: zf[k].copy() for k in zf.files}

        # Load strictly locked Study 5 Non-CS tr_idx operators (ZERO wild label refitting!)
        locked = load_locked_study5_operators(cfg, n_bootstrap_v1_1=n_bootstrap_v1_1, seed=seed)

        # Strictly unsupervised projection of wild hidden states
        proj = project_wild_states_locked(records, ws_q, ws_g, locked)

        # Run Audits 1 through 5
        audit1 = run_audit1_alignment_and_antimemorization(
            records, proj, locked, n_perm=n_perm_a1, n_boot=n_boot_a1, seed=seed
        )
        audit2 = run_audit2_cross_industry_twins(records, proj, locked)
        audit3 = run_audit3_remedies_and_curl(
            records, proj, locked, n_perm_shuffle=n_perm_shuffle, n_perm_curl=n_perm_curl, seed=seed
        )
        audit4 = run_audit4_wild_isotopes(records, proj, locked, audit2["_internal"])
        audit5 = run_audit5_mendeleev_holes(records, proj, locked, n_perm=n_perm_a5, seed=seed)

        # Render pure-stdlib 4-panel SVG BEFORE stripping _internal/_scatter keys
        svg_text = build_wild_postmortems_svg(records, audit1, audit2, audit3, audit4, audit5)
        svg_path = out_dir / "fig_wild_postmortems.svg"
        svg_tmp = svg_path.with_suffix(".svg.tmp")
        svg_tmp.write_text(svg_text, encoding="utf-8")
        svg_tmp.replace(svg_path)

        # Strip internal helper arrays before JSON serialization
        audit2_pub = {k: v for k, v in audit2.items() if k != "_internal"}
        audit4_pub = {}
        for aname, payload in audit4.items():
            audit4_pub[aname] = {
                k: ({kk: vv for kk, vv in v.items() if kk != "_scatter"} if isinstance(v, dict) else v)
                for k, v in payload.items()
            }

        save_json(out_dir / "wild_cross_industry_twins.json", audit2_pub)
        save_json(out_dir / "wild_remedy_audit.json", audit3)
        save_json(out_dir / "wild_mendeleev_holes.json", audit5)

    mem_stats = read_json(mem_path)
    elapsed = round(time.monotonic() - t0, 3)

    # Re-verify 12 / 12 SHA-256 archives AFTER writing outputs
    archives_after = verify_all_12_archives(DISCOVERY_PROBE_ARCHIVE_MANIFEST)
    if not archives_after["all_intact"] or archives_after["manifests_verified"] != 12:
        raise RuntimeError(f"12/12 archive integrity check failed after Stage 3: {archives_after}")

    summary = {
        "version": "wild_postmortem_atlas_v1",
        "seed": int(seed),
        "n_incidents": len(records),
        "n_post_cutoff": int(sum(1 for r in records if r["is_post_cutoff"])),
        "n_pre_cutoff": int(sum(1 for r in records if not r["is_post_cutoff"])),
        "cutoff_date": CUTOFF_DATE,
        "elapsed_seconds": elapsed,
        "within_30s_budget": bool(elapsed < 30.0),
        "zero_torch_loaded": bool("torch" not in sys.modules),
        "memory": mem_stats,
        "within_2p5gb_rss_budget": bool(mem_stats["peak_rss_gb"] <= 2.5),
        "archives_12": archives_after,
        "locked_v1_1_law_n_weights": int(locked["sys_fit"]["law_cons"]["n_weights"]),
        "locked_v1_1_law_features": list(locked["sys_fit"]["law_cons"]["selected_features"]),
        "audit1_alignment_and_antimemorization": audit1,
        "audit2_headline": {
            "retrieval_comparison": audit2_pub["retrieval_comparison"],
            "archetype_assignment_6D": audit2_pub["archetype_assignment_6D"],
            "archetype_assignment_12D": audit2_pub["archetype_assignment_12D"],
            "study5_noncs_twin_mean_cos_6D": audit2_pub["study5_noncs_twin_mean_cos_6D"],
            "n_top15_twins": len(audit2_pub["top15_cross_industry_wild_twins"]),
        },
        "audit3_headline": {
            "real_action_pairs_all": audit3["real_action_pairs_all"],
            "real_action_pairs_within_30pct": audit3["real_action_pairs_within_30pct"],
            "synthetic_placebo_pairs": audit3["synthetic_placebo_pairs"],
            "wild_4quartile_trajectory_curl": audit3["wild_4quartile_trajectory_curl"],
        },
        "audit4_wild_isotopes": audit4_pub,
        "audit5_headline": {
            "basis_invariants": audit5["basis_invariants"],
            "raw_industry_centered_P_perp": audit5["raw_industry_centered_P_perp"],
            "domain_whitened_P_perp": audit5["domain_whitened_P_perp"],
            "best_K_by_cross_species_ari": audit5["best_K_by_cross_species_ari"],
            "k_sweep_compact": [
                {
                    "K_clus": r["K_clus"],
                    "cross_species_ari": r["cross_species_ari"],
                    "cross_species_ari_p": r["cross_species_ari_p"],
                    "mean_norm_industry_entropy": r["mean_norm_industry_entropy"],
                    "min_norm_industry_entropy": r["min_norm_industry_entropy"],
                }
                for r in audit5["clustering_sweep_K3_to_K6"]
            ],
            "n_top3_pockets": len(audit5["top3_candidate_unnamed_pockets"]),
        },
    }
    save_json(out_dir / "wild_analysis_summary.json", summary)

    if not torch_preloaded:
        assert "torch" not in sys.modules, "PyTorch leaked during Stage 3 wild postmortem analysis!"
    return summary
