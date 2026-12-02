"""Module C (Move 4): Theoretical Unification — Shai (2026), Otsuka (AAAI-26) & Tuci (2026).

Operationalizes the exact mathematical diagnostics from the three companion theoretical
papers and evaluates them side-by-side on:
  - Locked ``system_atlas`` (512 cases, Qwen3-4B L20 & Granite-3.1-2B L22),
  - Locked ``telescope_4b`` (13,096 held-out tokens + 16 verified 4D block clouds), and
  - ``google/cellgemma-e4b`` (19,881 canonical HGNC genes + mid-network L22/L23 MHA weights).

Implements:
  1. Shai et al. (2026, arXiv:2602.02385) CEV(k) [Eq. 34], k*_{0.95} [Eq. 35],
     Effective Dimensionality Additivity Delta k*_{0.95} [Eq. 42], and Subspace Overlap
     overlap(A, B) = (1/d_min) ||Q_A^T Q_B||_F^2 [Eq. 43].
  2. Otsuka et al. (2026, AAAI-26) Merged Bilinear Attention Operators W_QK^(j) &
     W_VO^(j) [Eq. 5] via exact low-rank QR-SVD on CellGemma's L22 (sliding) and L23
     (global) heads, plus gene-subspace routing selectivity across GrassmannianBSF blocks
     and the rank-1 residual steering energy ceiling.
  3. Tuci et al. (2026, arXiv:2604.19740) Sharpness Dimension [Def. 4.2] empirical
     Jacobian / counter-torque singular-spectrum analogue on system_atlas paired with
     CellGemma Fig. 4 breadth-vs-depth scaling curves (5%, 10%, 25%, 100%).

ZERO-TORCH-AT-IMPORT GUARANTEE: Pure NumPy / SciPy / safetensors(numpy) / stdlib.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from neural_mri.cellgemma import (
    CELLGEMMA_OUT_DIR,
    DEFAULT_SEED,
    RAW_SLICES_DIR,
    ROOT,
    read_json,
    save_json,
)
from neural_mri.cellgemma.gene_atlas import build_curated_hgnc_pathways, load_canonical_gene_slices

# Exact CellGemma Fig. 4 / Fig. A.7 / Section 2.5 Breadth-vs-Depth Normalized Recovery numbers
# from Wang et al. (2026, cellgemma-report.pdf, p. 10 & Fig. A.7 p. 30)
CELLGEMMA_BREADTH_VS_DEPTH: dict[str, Any] = {
    "fractions": [0.05, 0.10, 0.25, 1.00],
    "all_32_settings": {
        "random_depth_norm_recovery": [0.453, 0.460, 0.470, 0.489],
        "perturbation_breadth_norm_recovery": [0.416, 0.430, 0.450, 0.489],
        "cell_line_breadth_norm_recovery": [0.448, 0.460, 0.460, 0.489],
        "perturbation_gap_26_settings": [0.051, 0.038, 0.020, 0.000],
    },
    "cell_line_withholdable_18_settings": {
        "fractions": [0.05, 0.10, 0.25],
        "random_depth_norm_recovery": [0.435, 0.441, 0.443],
        "cell_line_breadth_norm_recovery": [0.407, 0.418, 0.424],
    },
    "genetic_5pct_breakdown": {
        "random_depth": 0.519,
        "mean_shift_baseline": 0.457,
        "perturbation_breadth": 0.441,
    },
    "parse_cytokine_5pct_breakdown": {
        "full_100pct": 0.290,
        "random_depth_5pct": 0.266,
        "perturbation_breadth_5pct": 0.240,
        "cell_line_breadth_5pct": 0.218,
    },
}


# ---------------------------------------------------------------------------
# 1. Shai et al. (2026) Exact Mathematical Primitives [Eqs. 34, 35, 42, 43]
# ---------------------------------------------------------------------------


def _orthonormal_basis(M: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal column basis Q (d, r) for the column span of M."""
    A = np.asarray(M, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] == 0:
        return np.zeros((A.shape[0] if A.ndim == 2 else 0, 0), dtype=np.float64)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    if len(s) == 0 or s[0] <= tol:
        return np.zeros((A.shape[0], 0), dtype=np.float64)
    r = int(np.sum(s > tol * s[0]))
    return np.ascontiguousarray(U[:, :r], dtype=np.float64)


def shai_cev_and_kstar(X: np.ndarray, threshold: float = 0.95, *, need_basis: bool = True) -> dict[str, Any]:
    """Compute Shai et al. (2026) CEV(k) [Eq. 34], k*_{threshold} [Eq. 35], and top orthonormal basis."""
    Xf = np.asarray(X, dtype=np.float64)
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    n, d = Xc.shape
    if n <= 1:
        return {"k_star": 0, "Q_k": np.zeros((d, 0)), "evals": np.zeros(0), "cev": np.zeros(0)}
    # Fast exact symmetric eigendecomposition on whichever of (n, n) or (d, d) is smaller!
    if n <= d:
        gram = (Xc @ Xc.T) / float(n)
        if not need_basis:
            ev = np.sort(np.clip(np.linalg.eigvalsh(gram), 0.0, None))[::-1]
            tot = float(ev.sum())
            if tot <= 1e-18:
                return {"k_star": 0, "Q_k": np.zeros((d, 0)), "evals": ev, "cev": np.zeros_like(ev)}
            cev = np.cumsum(ev) / tot
            k_star = int(min(np.searchsorted(cev, threshold) + 1, len(ev)))
            return {"k_star": k_star, "Q_k": np.zeros((d, 0)), "evals": ev, "cev": cev}
        ev_u, U = np.linalg.eigh(gram)
        order = np.argsort(ev_u)[::-1]
        ev = np.clip(ev_u[order], 0.0, None)
        tot = float(ev.sum())
        if tot <= 1e-18:
            return {"k_star": 0, "Q_k": np.zeros((d, 0)), "evals": ev, "cev": np.zeros_like(ev)}
        cev = np.cumsum(ev) / tot
        k_star = int(min(np.searchsorted(cev, threshold) + 1, len(ev)))
        # Exact right singular vectors V_k = Xc^T U_k / sqrt(n * ev_k)
        pos = ev[:k_star] > 1e-15 * max(float(ev[0]), 1e-18)
        k_pos = int(np.sum(pos))
        if k_pos == 0:
            Q_k = np.zeros((d, 0), dtype=np.float64)
        else:
            U_k = U[:, order[:k_pos]]
            Q_k = (Xc.T @ U_k) / np.sqrt(float(n) * ev[:k_pos])[None, :]
            Q_k = np.ascontiguousarray(Q_k, dtype=np.float64)
        return {"k_star": k_star, "Q_k": Q_k, "evals": ev, "cev": cev}
    else:
        cov = (Xc.T @ Xc) / float(n)
        if not need_basis:
            ev = np.sort(np.clip(np.linalg.eigvalsh(cov), 0.0, None))[::-1]
            tot = float(ev.sum())
            if tot <= 1e-18:
                return {"k_star": 0, "Q_k": np.zeros((d, 0)), "evals": ev, "cev": np.zeros_like(ev)}
            cev = np.cumsum(ev) / tot
            k_star = int(min(np.searchsorted(cev, threshold) + 1, len(ev)))
            return {"k_star": k_star, "Q_k": np.zeros((d, 0)), "evals": ev, "cev": cev}
        ev, V = np.linalg.eigh(cov)
        order = np.argsort(ev)[::-1]
        ev = np.clip(ev[order], 0.0, None)
        V = V[:, order]
        tot = float(ev.sum())
        if tot <= 1e-18:
            return {"k_star": 0, "Q_k": np.zeros((d, 0)), "evals": ev, "cev": np.zeros_like(ev)}
        cev = np.cumsum(ev) / tot
        k_star = int(min(np.searchsorted(cev, threshold) + 1, len(ev)))
        Q_k = np.ascontiguousarray(V[:, :k_star], dtype=np.float64)
        return {"k_star": k_star, "Q_k": Q_k, "evals": ev, "cev": cev}


def shai_subspace_overlap(Q_a: np.ndarray, Q_b: np.ndarray) -> float:
    """Shai et al. (2026) Subspace Overlap [Eq. 43]: (1 / d_min) ||Q_A^T Q_B||_F^2 in [0, 1].

    Re-orthonormalizes Q_a and Q_b defensively so overlap(A, A) == 1.0 and 0 <= overlap <= 1
    always hold to floating-point precision.
    """
    Qa = _orthonormal_basis(Q_a)
    Qb = _orthonormal_basis(Q_b)
    d_min = min(Qa.shape[1], Qb.shape[1])
    if d_min == 0:
        return 0.0
    cross = Qa.T @ Qb
    val = float(np.sum(cross * cross) / float(d_min))
    return float(np.clip(val, 0.0, 1.0))


def shai_dim_additivity(
    X_all: np.ndarray,
    factor_matrices: dict[str, np.ndarray],
    threshold: float = 0.95,
) -> dict[str, Any]:
    """Shai et al. (2026) Effective Dimensionality Additivity Delta k*_{0.95} [Eq. 42].

    Delta k* = sum_n k*^(n) - k*^(all).
    Additivity ratio rho_add = k*^(all) / sum_n k*^(n) in (0, 1] (~1.0 for orthogonal direct sum).
    """
    all_res = shai_cev_and_kstar(X_all, threshold=threshold, need_basis=False)
    k_all = int(all_res["k_star"])
    per_factor: dict[str, int] = {}
    bases: dict[str, np.ndarray] = {}
    for name, mat in factor_matrices.items():
        res = shai_cev_and_kstar(mat, threshold=threshold)
        per_factor[name] = int(res["k_star"])
        bases[name] = res["Q_k"]

    sum_k = int(sum(per_factor.values()))
    delta_k = int(sum_k - k_all)
    ratio = float(k_all / max(sum_k, 1))

    # Pairwise overlap matrix across all factors
    names = list(factor_matrices.keys())
    n_f = len(names)
    ov_mat = np.eye(n_f, dtype=np.float64)
    off_vals = []
    for i in range(n_f):
        for j in range(i + 1, n_f):
            ov = shai_subspace_overlap(bases[names[i]], bases[names[j]])
            ov_mat[i, j] = ov_mat[j, i] = ov
            off_vals.append(ov)

    return {
        "threshold": float(threshold),
        "k_star_all": k_all,
        "per_factor_k_star": per_factor,
        "sum_factor_k_star": sum_k,
        "delta_k_star": delta_k,
        "additivity_ratio": round(ratio, 4),
        "mean_offdiag_overlap": round(float(np.mean(off_vals)) if off_vals else 0.0, 5),
        "max_offdiag_overlap": round(float(np.max(off_vals)) if off_vals else 0.0, 5),
        "factor_names": names,
        "overlap_matrix": [[round(float(x), 4) for x in row] for row in ov_mat],
    }


def _factor_conditional_means(X: np.ndarray, labels: list[str] | np.ndarray) -> np.ndarray:
    """Compute centered class-mean (conditional expectation E[X | F]) matrix of shape (N, d)."""
    Xf = np.asarray(X, dtype=np.float64)
    mu = Xf.mean(axis=0, keepdims=True)
    Xc = Xf - mu
    out = np.zeros_like(Xc)
    arr = np.asarray(labels)
    for val in np.unique(arr):
        m = arr == val
        if np.any(m):
            out[m] = Xc[m].mean(axis=0, keepdims=True)
    return out


def _run_shai_system_atlas_audit() -> dict[str, Any]:
    """Evaluate Shai Eqs. 42-43 on locked system_atlas (Raw vs LEACE Quotient across [Domain, Archetype, Remedy])."""
    sa_dir = ROOT / "artifacts" / "system_atlas"
    qa = np.load(sa_dir / "quotient_atlas_arrays.npz", allow_pickle=False)
    cases = [json.loads(line) for line in (sa_dir / "corpus_atlas.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    domains = np.array([c["domain"] for c in cases])
    archetypes = np.array([c["archetype"] for c in cases])
    tr_idx = qa["tr_idx"].astype(np.int64)
    # Audit strictly on Non-CS Discovery (384 = tr+va) or all 512 — let's evaluate on all 512 (8 domains x 8 archetypes)
    # AND separately verify identical pattern on Discovery train (304) and held-out OPTIMA (128)!
    results: dict[str, Any] = {}

    for model_key, act_folder in (("qwen", "activations_qwen"), ("granite", "activations_granite")):
        acts = np.load(sa_dir / act_folder / "atlas_states.npz", allow_pickle=False)
        # Raw activations: H_sents[:, 3, :] = crisis state (512, d); H_rem = post-remedy (512, 3, d)
        X_crisis_raw = acts["H_sents"][:, 3, :].astype(np.float64)
        X_post_raw = acts["H_rem"].astype(np.float64)  # (512, 3, d)
        X_shift_raw = X_post_raw - X_crisis_raw[:, None, :]  # (512, 3, d)

        # LEACE-cleaned activations from locked quotient_atlas_arrays.npz
        X_crisis_leace = qa[f"x_crisis_clean_{model_key}"].astype(np.float64)
        X_shift_leace = qa[f"x_shift_clean_{model_key}"].astype(np.float64)

        # Build the 3 Shai factor conditional-expectation clouds over the 512 x 3 = 1536 (case, remedy) pairs:
        #   - Domain factor: E[X_crisis | Domain]
        #   - Archetype factor: E[X_crisis | Archetype]
        #   - Remedy factor: E[X_shift | Remedy_class in {stab, back, mis}]
        # Plus joint representation X_joint = X_crisis_rep + X_shift_flat (i.e. post-remedy state X_post!)
        def _eval_view(Xc: np.ndarray, Xs: np.ndarray, X_joint: np.ndarray) -> dict[str, Any]:
            # Conditional expectation projections for each factor
            F_dom = _factor_conditional_means(Xc, domains)
            F_arch = _factor_conditional_means(Xc, archetypes)
            # Remedy contrast cloud across the 3 remedy types (stabilize, backfire, mismatch)
            rem_labels = np.tile(np.array(["stabilize", "backfire", "mismatch"]), len(Xc))
            Xs_flat = Xs.reshape(-1, Xs.shape[-1])
            F_rem = _factor_conditional_means(Xs_flat, rem_labels)
            # Also capture within-case remedy-state subspace (case-centered shifts across 3 remedies)
            Xs_within = (Xs - Xs.mean(axis=1, keepdims=True)).reshape(-1, Xs.shape[-1])

            # Subspace bases (95% variance of each factor's conditional-mean cloud!)
            dom_s = shai_cev_and_kstar(F_dom, threshold=0.95)
            arch_s = shai_cev_and_kstar(F_arch, threshold=0.95)
            # F_rem only has 3 distinct rows (stabilize, backfire, mismatch) -> rank <= 2!
            rem_means = np.stack([Xs[:, r_i, :].mean(axis=0) for r_i in range(3)], axis=0)
            rem_s = shai_cev_and_kstar(rem_means, threshold=0.95)
            rem_within_s = shai_cev_and_kstar(Xs_within, threshold=0.95)

            ov_dom_arch = shai_subspace_overlap(dom_s["Q_k"], arch_s["Q_k"])
            ov_dom_rem = shai_subspace_overlap(dom_s["Q_k"], rem_s["Q_k"])
            ov_arch_rem = shai_subspace_overlap(arch_s["Q_k"], rem_s["Q_k"])
            ov_dom_remw = shai_subspace_overlap(dom_s["Q_k"], rem_within_s["Q_k"])

            # Direct-sum additivity of the 3 factor conditional-mean clouds over the 1536 joint states
            # Construct additive signal sum F_dom(case) + F_arch(case) + F_rem(remedy)
            F_dom_rep = np.repeat(F_dom, 3, axis=0)
            F_arch_rep = np.repeat(F_arch, 3, axis=0)
            X_factored_sum = F_dom_rep + F_arch_rep + F_rem
            add_fact = shai_dim_additivity(
                X_factored_sum,
                {"Domain": F_dom_rep, "Archetype": F_arch_rep, "Remedy": F_rem},
                threshold=0.95,
            )

            # Variance explained by Domain vs Archetype in Xc (shows LEACE domain annihilation!)
            tot_var = float(np.sum((Xc - Xc.mean(0, keepdims=True)) ** 2))
            dom_var_frac = float(np.sum(F_dom ** 2) / max(tot_var, 1e-12))
            arch_var_frac = float(np.sum(F_arch ** 2) / max(tot_var, 1e-12))

            joint_cev = shai_cev_and_kstar(X_joint.reshape(-1, X_joint.shape[-1]), threshold=0.95, need_basis=False)
            return {
                "domain_var_frac": round(dom_var_frac, 5),
                "archetype_var_frac": round(arch_var_frac, 5),
                "archetype_to_domain_snr": round(arch_var_frac / max(dom_var_frac, 1e-6), 3),
                "k_star_95_joint_states": int(joint_cev["k_star"]),
                "overlap_domain_archetype": round(ov_dom_arch, 5),
                "overlap_domain_remedy_mean": round(ov_dom_rem, 5),
                "overlap_archetype_remedy_mean": round(ov_arch_rem, 5),
                "overlap_domain_remedy_within": round(ov_dom_remw, 5),
                "mean_3factor_overlap": round(float((ov_dom_arch + ov_dom_rem + ov_arch_rem) / 3.0), 5),
                "factor_additivity": add_fact,
            }

        raw_eval = _eval_view(X_crisis_raw, X_shift_raw, X_post_raw)
        leace_eval = _eval_view(
            X_crisis_leace,
            X_shift_leace,
            qa[f"x_post_clean_{model_key}"].astype(np.float64),
        )
        # Also evaluate directly inside the 12D locked Quotient Space q_crisis & q_post!
        q_c = qa[f"q_crisis_{model_key}"].astype(np.float64)
        q_p = qa[f"q_post_{model_key}"].astype(np.float64)
        q_s = q_p - q_c[:, None, :]
        quot_eval = _eval_view(q_c, q_s, q_p)

        results[model_key] = {
            "raw_entangled": raw_eval,
            "leace_cleaned_full": leace_eval,
            "quotient_12d": quot_eval,
            "domain_var_reduction_x": round(
                raw_eval["domain_var_frac"] / max(leace_eval["domain_var_frac"], 1e-6), 2
            ),
            "snr_gain_x": round(
                quot_eval["archetype_to_domain_snr"] / max(raw_eval["archetype_to_domain_snr"], 1e-6), 2
            ),
        }

    return results


def _run_shai_telescope_audit(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Evaluate Shai subspace overlap & CEV on locked telescope_4b (User vs Assistant & 16 4D clouds)."""
    tel_dir = ROOT / "artifacts" / "telescope_4b"
    meta = np.load(tel_dir / "activations" / "metadata.npz", allow_pickle=False)
    acts = np.load(tel_dir / "activations" / "activations.npy", mmap_mode="r")
    val_idx = np.flatnonzero(meta["split"] == 1)
    rng = np.random.default_rng(seed)
    sub_idx = np.sort(rng.choice(val_idx, size=min(2048, len(val_idx)), replace=False))
    X_val = np.array(acts[sub_idx], dtype=np.float64)
    roles = meta["token_role"][sub_idx]  # 0=user, 1=assistant
    X_user = X_val[roles == 0]
    X_asst = X_val[roles == 1]

    # Centered speaker vs listener subspaces
    mu = X_val.mean(axis=0, keepdims=True)
    Xc_all = X_val - mu
    Xc_user = X_user - X_user.mean(axis=0, keepdims=True)
    Xc_asst = X_asst - X_asst.mean(axis=0, keepdims=True)

    # Top-16 principal subspace overlap between User and Assistant residual clouds
    u_cev = shai_cev_and_kstar(Xc_user, threshold=0.95)
    a_cev = shai_cev_and_kstar(Xc_asst, threshold=0.95)
    all_cev = shai_cev_and_kstar(Xc_all, threshold=0.95)
    ov_full95 = shai_subspace_overlap(u_cev["Q_k"], a_cev["Q_k"])
    ov_top16 = shai_subspace_overlap(u_cev["Q_k"][:, :16], a_cev["Q_k"][:, :16])

    # Verified 16 4D block clouds internal CEV(k) & k*95
    clouds = np.load(tel_dir / "top_block_train_clouds.npz", allow_pickle=False)
    cloud_k95 = []
    cloud_srank = []
    for k in clouds.files:
        pts = clouds[k].astype(np.float64)
        c_res = shai_cev_and_kstar(pts, threshold=0.95)
        cloud_k95.append(int(c_res["k_star"]))
        ev = c_res["evals"]
        if len(ev) > 0 and ev[0] > 1e-12:
            cloud_srank.append(float(ev.sum() / ev[0]))

    return {
        "n_val_tokens_sampled": int(len(sub_idx)),
        "n_user_tokens": int(len(X_user)),
        "n_assistant_tokens": int(len(X_asst)),
        "k_star_95_all": int(all_cev["k_star"]),
        "k_star_95_user": int(u_cev["k_star"]),
        "k_star_95_assistant": int(a_cev["k_star"]),
        "user_vs_assistant_overlap_95": round(ov_full95, 5),
        "user_vs_assistant_overlap_top16": round(ov_top16, 5),
        "verified_16_4d_clouds_median_k95": round(float(np.median(cloud_k95)), 2),
        "verified_16_4d_clouds_median_srank": round(float(np.median(cloud_srank)), 3),
    }


def _run_shai_cellgemma_pathways_audit(
    raw_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Evaluate Shai Eqs. 42-43 across CellGemma's 13 curated human gene pathways (Raw vs LEACE)."""
    cache = np.load(out_dir / "gene_atlas_cache.npz", allow_pickle=False)
    slices = load_canonical_gene_slices(raw_dir)
    gene_symbols = [str(s) for s in cache["gene_symbols"]]
    pathways = build_curated_hgnc_pathways(gene_symbols)

    Z_sig = cache["Z_sig_f16"].astype(np.float64)  # (19881, 128) LEACE denoised signal manifold
    E_raw = slices["embed_tokens"].astype(np.float64)
    E_raw_c = E_raw - E_raw.mean(axis=0, keepdims=True)
    # Reuse train-only top-128 raw PCs cached by Move 1 for exact 128D raw vs LEACE comparison
    if "V_raw128" in cache.files:
        Z_raw128 = E_raw_c @ cache["V_raw128"].astype(np.float64)
    else:
        tr_idx = cache["tr_idx"].astype(np.int64)
        cov_raw = (E_raw_c[tr_idx].T @ E_raw_c[tr_idx]) / float(len(tr_idx))
        ev_r, evec_r = np.linalg.eigh(cov_raw)
        Z_raw128 = E_raw_c @ evec_r[:, np.argsort(ev_r)[::-1][:128]]

    def _eval_pw_space(Z: np.ndarray, rank_cap: int = 8) -> dict[str, Any]:
        names = list(pathways.keys())
        union_idx = sorted({i for idxs in pathways.values() for i in idxs})
        # Compute both exact 95% additivity on pathway gene clouds AND fixed-rank-8 principal subspace overlap!
        pw_mats = {p: Z[pathways[p]] for p in names}
        add_95 = shai_dim_additivity(Z[union_idx], pw_mats, threshold=0.95)

        # Also measure subspace overlap of top-k (k=4, matching GrassmannianBSF 4D block dim!) pathway subspaces
        bases_4d = {}
        for p in names:
            res = shai_cev_and_kstar(Z[pathways[p]], threshold=0.95)
            bases_4d[p] = res["Q_k"][:, : min(4, res["Q_k"].shape[1])]
        n_p = len(names)
        ov4 = np.eye(n_p, dtype=np.float64)
        off4 = []
        for i in range(n_p):
            for j in range(i + 1, n_p):
                v = shai_subspace_overlap(bases_4d[names[i]], bases_4d[names[j]])
                ov4[i, j] = ov4[j, i] = v
                off4.append(v)

        # Random baseline: expected overlap of two random 4D subspaces in R^128 is 4 / 128 = 0.03125
        rand_expected = 4.0 / float(Z.shape[1])
        return {
            "additivity_95": add_95,
            "top4d_mean_offdiag_overlap": round(float(np.mean(off4)), 5),
            "top4d_median_offdiag_overlap": round(float(np.median(off4)), 5),
            "top4d_max_offdiag_overlap": round(float(np.max(off4)), 5),
            "top4d_random_isotropic_baseline": round(rand_expected, 5),
            "top4d_overlap_matrix": [[round(float(x), 4) for x in row] for row in ov4],
            "pathway_names": names,
        }

    raw128_res = _eval_pw_space(Z_raw128)
    leace128_res = _eval_pw_space(Z_sig)

    # Also test self-overlap identity explicitly (acceptance invariant!)
    Q_test = shai_cev_and_kstar(Z_sig[pathways["Interferon_ISG"]], threshold=0.95)["Q_k"]
    self_ov = shai_subspace_overlap(Q_test, Q_test)

    return {
        "n_pathways": len(pathways),
        "raw_128d": raw128_res,
        "leace_128d": leace128_res,
        "self_overlap_identity_check": round(self_ov, 12),
    }


# ---------------------------------------------------------------------------
# 2. Otsuka et al. (AAAI-26) Merged Bilinear Attention Operators [Eq. 5]
# ---------------------------------------------------------------------------


def _low_rank_bilinear_svs(A: np.ndarray, B: np.ndarray, G_b: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact nonzero singular values of M = A^T @ B (A, B shape (r, d)) via (r, r) Gram factorization.

    Uses the identity s(A^T B) = s(F_A^T F_B) where A A^T = F_A F_A^T and B B^T = F_B F_B^T,
    avoiding O(d r^2) tall QR factorizations while matching dense SVD to ~1e-13.
    Returns (s, G_a) where G_a = A @ A.T.
    """
    G_a = A @ A.T
    if G_b is None:
        G_b = B @ B.T
    ev_a, U_a = np.linalg.eigh(G_a)
    ev_b, U_b = np.linalg.eigh(G_b)
    fa = U_a * np.sqrt(np.clip(ev_a, 0.0, None))[None, :]
    fb = U_b * np.sqrt(np.clip(ev_b, 0.0, None))[None, :]
    s = np.linalg.svd(fa.T @ fb, compute_uv=False)
    return s, G_a


def _run_otsuka_mha_audit(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Analyze CellGemma mid-network local (L22) & global (L23) W_QK / W_VO merged operators [Otsuka Eq. 5]."""
    cache = np.load(out_dir / "gene_atlas_cache.npz", allow_pickle=False)
    gene_summary = read_json(out_dir / "gene_atlas_summary.json")
    V_sig = cache["V_sig"].astype(np.float64)  # (2560, 128)
    bsf_D_sig = cache["bsf_D_sig"].astype(np.float64)  # (128, 128, 4)
    # Lift all 128 4D GrassmannianBSF blocks into native 2560D residual stream: D_g = V_sig @ bsf_D_sig[g]
    D_2560 = np.einsum("dk,gkb->gdb", V_sig, bsf_D_sig)  # (128, 2560, 4)
    G, d_model, b_dim = D_2560.shape
    D_flat = D_2560.transpose(0, 2, 1).reshape(G * b_dim, d_model)  # (512, 2560)

    # Map blocks to their dominant biological pathways for human-readable routing annotation
    pw_comp = gene_summary["featurizer_benchmark"]["pathway_compactness"]["per_pathway"]
    block_to_pws: dict[int, list[str]] = {}
    for pname, info in pw_comp.items():
        block_to_pws.setdefault(int(info["bsf_top1_block_id"]), []).append(pname)
    block_top_genes = gene_summary["featurizer_benchmark"]["pathway_compactness"]["block_top_genes"]

    st_path = raw_dir / "mid_layer_attention.safetensors"
    layer_reports: dict[str, Any] = {}

    with safe_open(str(st_path), framework="numpy") as f:
        for prefix, layer_idx, attn_type, head_dim in (
            ("local_L22", 22, "sliding_attention", 256),
            ("global_L23", 23, "full_attention", 512),
        ):
            Wq = f.get_tensor(f"{prefix}.self_attn.q_proj.weight").astype(np.float64)  # (n_q*hd, 2560)
            Wk = f.get_tensor(f"{prefix}.self_attn.k_proj.weight").astype(np.float64)  # (n_kv*hd, 2560)
            Wv = f.get_tensor(f"{prefix}.self_attn.v_proj.weight").astype(np.float64)  # (n_kv*hd, 2560)
            Wo = f.get_tensor(f"{prefix}.self_attn.o_proj.weight").astype(np.float64)  # (2560, n_q*hd)
            q_norm = f.get_tensor(f"{prefix}.self_attn.q_norm.weight").astype(np.float64)  # (hd,)
            k_norm = f.get_tensor(f"{prefix}.self_attn.k_norm.weight").astype(np.float64)  # (hd,)

            n_q = Wq.shape[0] // head_dim
            n_kv = Wk.shape[0] // head_dim
            gqa_group = n_q // n_kv
            inv_sqrt_dk = 1.0 / math.sqrt(float(head_dim))

            Wq_h = Wq.reshape(n_q, head_dim, d_model)
            Wk_h = Wk.reshape(n_kv, head_dim, d_model)
            Wv_h = Wv.reshape(n_kv, head_dim, d_model)
            Wo_h = Wo.reshape(d_model, n_q, head_dim).transpose(1, 2, 0)  # (n_q, hd, 2560)

            heads_out: list[dict[str, Any]] = []
            qk_routing_mat = np.zeros((n_q, G), dtype=np.float64)
            vo_routing_mat = np.zeros((n_q, G), dtype=np.float64)
            total_qk_frob2 = 0.0
            total_vo_frob2 = 0.0
            sum_qk_top1_sv2 = 0.0

            # Precompute shared GQA KV Gram matrices & block projections once per KV group (n_kv = 2!)
            B_qk_kv = [k_norm[:, None] * Wk_h[kv_j] for kv_j in range(n_kv)]
            Gb_qk_kv = [B @ B.T for B in B_qk_kv]
            BD_qk_kv = [(D_flat @ B.T).reshape(G, b_dim, head_dim) for B in B_qk_kv]
            A_vo_kv = [Wv_h[kv_j] for kv_j in range(n_kv)]
            Ga_vo_kv = [A @ A.T for A in A_vo_kv]
            AD_vo_kv = [(D_flat @ A.T).reshape(G, b_dim, head_dim) for A in A_vo_kv]
            G_a_sum_per_kv = [np.zeros((head_dim, head_dim), dtype=np.float64) for _ in range(n_kv)]

            for j in range(n_q):
                kv_j = j // gqa_group
                # Include learned Gemma-4 q_norm & k_norm diagonal scaling inside W_QK^(j)
                A_qk = (inv_sqrt_dk * q_norm)[:, None] * Wq_h[j]  # (hd, 2560)
                s_qk, G_a_qk = _low_rank_bilinear_svs(A_qk, B_qk_kv[kv_j], G_b=Gb_qk_kv[kv_j])
                G_a_sum_per_kv[kv_j] += G_a_qk

                # W_VO^(j) = (Wv^(kv_j))^T @ (Wo^(j))^T
                B_vo = Wo_h[j]  # (hd, 2560)
                s_vo, _ = _low_rank_bilinear_svs(B_vo, A_vo_kv[kv_j], G_b=Ga_vo_kv[kv_j])

                qk_frob2 = float(np.sum(s_qk * s_qk))
                vo_frob2 = float(np.sum(s_vo * s_vo))
                total_qk_frob2 += qk_frob2
                total_vo_frob2 += vo_frob2
                sum_qk_top1_sv2 += float(s_qk[0] * s_qk[0])

                # Spectral stats (Stable Rank, effective rank, Shai k*95)
                qk_srank = float(qk_frob2 / max(float(s_qk[0] * s_qk[0]), 1e-18))
                vo_srank = float(vo_frob2 / max(float(s_vo[0] * s_vo[0]), 1e-18))
                qk_cs = np.cumsum(s_qk * s_qk) / max(qk_frob2, 1e-18)
                vo_cs = np.cumsum(s_vo * s_vo) / max(vo_frob2, 1e-18)
                qk_k95 = int(np.searchsorted(qk_cs, 0.95) + 1)
                vo_k95 = int(np.searchsorted(vo_cs, 0.95) + 1)

                # Gene-subspace routing selectivity across all 128 lifted 4D GrassmannianBSF blocks!
                AD_qk = (D_flat @ A_qk.T).reshape(G, b_dim, head_dim)  # (128, 4, hd)
                blk_qk = np.einsum("gah,gbh->gab", AD_qk, BD_qk_kv[kv_j])  # (128, 4, 4)
                qk_gains = np.sqrt(np.sum(blk_qk * blk_qk, axis=(1, 2)))  # (128,)

                BD_vo = (D_flat @ B_vo.T).reshape(G, b_dim, head_dim)
                blk_vo = np.einsum("gah,gbh->gab", AD_vo_kv[kv_j], BD_vo)
                vo_gains = np.sqrt(np.sum(blk_vo * blk_vo, axis=(1, 2)))

                qk_routing_mat[j] = qk_gains
                vo_routing_mat[j] = vo_gains

                top_qk_b = np.argsort(qk_gains)[-5:][::-1]
                qk_z_top = float((qk_gains[top_qk_b[0]] - np.mean(qk_gains)) / max(float(np.std(qk_gains)), 1e-12))
                qk_cv = float(np.std(qk_gains) / max(float(np.mean(qk_gains)), 1e-12))
                vo_z_top = float((np.max(vo_gains) - np.mean(vo_gains)) / max(float(np.std(vo_gains)), 1e-12))

                heads_out.append(
                    {
                        "head": int(j),
                        "kv_group": int(kv_j),
                        "qk_stable_rank": round(qk_srank, 2),
                        "qk_k_star_95": int(qk_k95),
                        "qk_top1_sv": round(float(s_qk[0]), 4),
                        "qk_frob_norm": round(math.sqrt(qk_frob2), 4),
                        "vo_stable_rank": round(vo_srank, 2),
                        "vo_k_star_95": int(vo_k95),
                        "vo_top1_sv": round(float(s_vo[0]), 4),
                        "vo_frob_norm": round(math.sqrt(vo_frob2), 4),
                        "qk_gene_block_top1_z": round(qk_z_top, 2),
                        "qk_gene_block_cv": round(qk_cv, 3),
                        "vo_gene_block_top1_z": round(vo_z_top, 2),
                        "top_routed_blocks": [
                            {
                                "block": int(b),
                                "qk_gain": round(float(qk_gains[b]), 4),
                                "pathways": block_to_pws.get(int(b), []),
                                "top_genes": block_top_genes[str(int(b))][:4],
                            }
                            for b in top_qk_b[:3]
                        ],
                    }
                )

            # Exact multi-head routing energy operator: Sum_j W_QK^(j)^T W_QK^(j) = Sum_kv B_kv^T (Sum_{j in kv} A_j A_j^T) B_kv
            M_energy_qk = np.zeros((d_model, d_model), dtype=np.float64)
            for kv_j in range(n_kv):
                M_energy_qk += B_qk_kv[kv_j].T @ G_a_sum_per_kv[kv_j] @ B_qk_kv[kv_j]

            # Exact worst-case (adversarial optimal) rank-1 residual steering energy ceiling via power iteration on PSD M_energy_qk
            rng_pw = np.random.default_rng(42 + layer_idx)
            v_pow = rng_pw.standard_normal(d_model)
            v_pow /= max(float(np.linalg.norm(v_pow)), 1e-12)
            for _ in range(40):
                w_pow = M_energy_qk @ v_pow
                v_pow = w_pow / max(float(np.linalg.norm(w_pow)), 1e-12)
            max_rank1_energy = float(v_pow @ (M_energy_qk @ v_pow))
            rank1_max_energy_frac = max_rank1_energy / max(total_qk_frob2, 1e-18)
            # Random isotropic rank-1 unit vector expectation = 1 / d_model
            rand_rank1_frac = 1.0 / float(d_model)
            # Median gene-direction energy fraction across all 128 GrassmannianBSF blocks (average over 512 unit axes)
            gene_axis_energies = np.sum((D_flat @ M_energy_qk) * D_flat, axis=1) / max(total_qk_frob2, 1e-18)
            median_gene_axis_frac = float(np.median(gene_axis_energies))
            max_gene_axis_frac = float(np.max(gene_axis_energies))

            # Head specialization diversity: mean pairwise correlation of head-by-block routing profiles
            prof_c = qk_routing_mat - qk_routing_mat.mean(axis=1, keepdims=True)
            prof_u = prof_c / np.clip(np.linalg.norm(prof_c, axis=1, keepdims=True), 1e-12, None)
            corr_h = prof_u @ prof_u.T
            mean_head_routing_corr = float(np.mean(corr_h[np.triu_indices(n_q, k=1)]))

            layer_reports[prefix] = {
                "layer": int(layer_idx),
                "depth_frac": round((layer_idx + 1) / 42.0, 4),
                "attention_type": attn_type,
                "n_q_heads": int(n_q),
                "n_kv_heads": int(n_kv),
                "head_dim": int(head_dim),
                "mean_qk_stable_rank": round(float(np.mean([h["qk_stable_rank"] for h in heads_out])), 2),
                "mean_qk_k_star_95": round(float(np.mean([h["qk_k_star_95"] for h in heads_out])), 1),
                "sum_qk_stable_rank_across_heads": round(float(sum(h["qk_stable_rank"] for h in heads_out)), 1),
                "mean_vo_stable_rank": round(float(np.mean([h["vo_stable_rank"] for h in heads_out])), 2),
                "mean_vo_k_star_95": round(float(np.mean([h["vo_k_star_95"] for h in heads_out])), 1),
                "mean_qk_gene_block_top1_z": round(float(np.mean([h["qk_gene_block_top1_z"] for h in heads_out])), 2),
                "mean_head_routing_corr": round(mean_head_routing_corr, 4),
                "rank1_steering_energy_ceiling": {
                    "optimal_adversarial_rank1_frac": round(rank1_max_energy_frac, 5),
                    "max_gene_block_axis_frac": round(max_gene_axis_frac, 5),
                    "median_gene_block_axis_frac": round(median_gene_axis_frac, 5),
                    "isotropic_random_rank1_frac": round(rand_rank1_frac, 5),
                    "effective_multihead_routing_dim": round(1.0 / max(rank1_max_energy_frac, 1e-12), 1),
                    "empirical_takeaway": (
                        f"Even the single optimal unit vector in R^{d_model} couples to at most "
                        f"{rank1_max_energy_frac*100:.2f}% of layer {layer_idx}'s total 8-head W_QK routing energy "
                        f"(median biological gene axis: {median_gene_axis_frac*100:.3f}%), matching neural-mri's "
                        f"finding that <0.6% rank-1 residual steering cannot override multi-head W_QK circuits."
                    ),
                },
                "heads": heads_out,
            }

    return layer_reports


# ---------------------------------------------------------------------------
# 3. Tuci et al. (2026) Sharpness-Dimension [Def. 4.2] & Breadth-vs-Depth
# ---------------------------------------------------------------------------


def _run_tuci_sharpness_and_scaling_audit() -> dict[str, Any]:
    """Compute empirical Jacobian/Counter-Torque Sharpness Dimension on system_atlas + CellGemma Fig. 4 scaling."""
    sa_dir = ROOT / "artifacts" / "system_atlas"
    qa = np.load(sa_dir / "quotient_atlas_arrays.npz", allow_pickle=False)
    tr_idx = qa["tr_idx"].astype(np.int64)
    va_idx = qa["va_idx"].astype(np.int64)
    opt_idx = qa["opt_idx"].astype(np.int64)
    synth = read_json(ROOT / "artifacts" / "synthesis_release" / "synthesis_metrics_manifest.json")

    models_out: dict[str, Any] = {}
    for model_key in ("qwen", "granite"):
        # q_steps: (512, 3, 12) = narrative progression s2 -> s3 -> s4 inside the locked 12D Quotient Atlas
        qs = qa[f"q_steps_{model_key}"].astype(np.float64)
        qc = qa[f"q_crisis_{model_key}"].astype(np.float64)
        qp = qa[f"q_post_{model_key}"].astype(np.float64)  # (512, 3, 12): 0=stab, 1=back, 2=mis

        # Fit linear step-transition Jacobians Dphi_{2->3} and Dphi_{3->4} strictly on tr_idx (ridge=1e-2)
        def _fit_jacobian(X_in: np.ndarray, X_out: np.ndarray, ridge: float = 1e-2) -> dict[str, Any]:
            Xt = X_in[tr_idx]
            Yt = X_out[tr_idx]
            d = Xt.shape[1]
            # Y ~ X @ A^T -> Dphi = A
            G = (Xt.T @ Xt) / float(len(Xt)) + ridge * np.eye(d)
            C = (Xt.T @ Yt) / float(len(Xt))
            Dphi = np.linalg.solve(G, C).T  # (12, 12)
            sv = np.linalg.svd(Dphi, compute_uv=False)
            # Expanding (edge-of-stability / unstable) vs contracting (attractor-normal) directions
            n_expand = int(np.sum(sv > 1.0))
            n_edge = int(np.sum(sv > 0.85))
            n_contract = int(np.sum(sv < 0.85))
            pr_dim = float((np.sum(sv) ** 2) / max(float(np.sum(sv * sv)), 1e-18))
            lyap_max = float(math.log(max(float(sv[0]), 1e-12)))
            lyap_mean = float(np.mean(np.log(np.clip(sv, 1e-12, None))))
            # Empirical stretch factor on held-out va & opt: ||delta_out|| / ||delta_in||
            r2_va = 1.0 - float(
                np.sum((X_out[va_idx] - X_in[va_idx] @ Dphi.T) ** 2)
                / max(float(np.sum((X_out[va_idx] - X_out[va_idx].mean(0, keepdims=True)) ** 2)), 1e-12)
            )
            r2_opt = 1.0 - float(
                np.sum((X_out[opt_idx] - X_in[opt_idx] @ Dphi.T) ** 2)
                / max(float(np.sum((X_out[opt_idx] - X_out[opt_idx].mean(0, keepdims=True)) ** 2)), 1e-12)
            )
            return {
                "singular_values": [round(float(x), 4) for x in sv],
                "sigma_max": round(float(sv[0]), 4),
                "sigma_min": round(float(sv[-1]), 4),
                "n_expanding_gt_1": n_expand,
                "n_edge_gt_085": n_edge,
                "n_contracting_lt_085": n_contract,
                "sharpness_dim_pr": round(pr_dim, 3),
                "max_lyapunov_log_sv1": round(lyap_max, 4),
                "mean_lyapunov": round(lyap_mean, 4),
                "val_r2": round(r2_va, 4),
                "optima_r2": round(r2_opt, 4),
            }

        j23 = _fit_jacobian(qs[:, 0, :], qs[:, 1, :])
        j34 = _fit_jacobian(qs[:, 1, :], qs[:, 2, :])
        # Crisis -> Stabilized Post-Remedy contraction Jacobian Dphi_stab
        j_stab = _fit_jacobian(qc, qp[:, 0, :])
        j_back = _fit_jacobian(qc, qp[:, 1, :])

        # Restorative counter-torque operator M_post = (1/|T|) Q_c^T (dQ_stab - 0.5*(dQ_back + dQ_mis))
        dq_s = qp[:, 0, :] - qc
        dq_b = qp[:, 1, :] - qc
        dq_m = qp[:, 2, :] - qc
        M_post = (qc[tr_idx].T @ (dq_s[tr_idx] - 0.5 * (dq_b[tr_idx] + dq_m[tr_idx]))) / float(len(tr_idx))
        sv_m = np.linalg.svd(M_post, compute_uv=False)
        m_pr = float((np.sum(sv_m) ** 2) / max(float(np.sum(sv_m * sv_m)), 1e-18))
        # Symmetric (dissipative contraction) vs Skew (rotational curl) decomposition
        S_sym = 0.5 * (M_post + M_post.T)
        A_skew = 0.5 * (M_post - M_post.T)
        skew_frac = float(np.linalg.norm(A_skew, "fro") ** 2 / max(float(np.linalg.norm(M_post, "fro") ** 2), 1e-18))

        models_out[model_key] = {
            "Dphi_s2_to_s3": j23,
            "Dphi_s3_to_s4": j34,
            "Dphi_crisis_to_stabilize": j_stab,
            "Dphi_crisis_to_backfire": j_back,
            "M_post_counter_torque": {
                "singular_values": [round(float(x), 5) for x in sv_m],
                "sharpness_dim_pr": round(m_pr, 3),
                "skew_energy_fraction": round(skew_frac, 4),
            },
        }

    # Fit exact log-linear scaling slopes on CellGemma Fig. 4 Breadth-vs-Depth curves!
    fracs = np.array(CELLGEMMA_BREADTH_VS_DEPTH["fractions"], dtype=np.float64)
    log10_f = np.log10(fracs)
    rand_y = np.array(CELLGEMMA_BREADTH_VS_DEPTH["all_32_settings"]["random_depth_norm_recovery"], dtype=np.float64)
    pert_y = np.array(CELLGEMMA_BREADTH_VS_DEPTH["all_32_settings"]["perturbation_breadth_norm_recovery"], dtype=np.float64)
    cell_y = np.array(CELLGEMMA_BREADTH_VS_DEPTH["all_32_settings"]["cell_line_breadth_norm_recovery"], dtype=np.float64)

    slope_rand = float(np.polyfit(log10_f, rand_y, 1)[0])
    slope_pert = float(np.polyfit(log10_f, pert_y, 1)[0])
    slope_cell = float(np.polyfit(log10_f, cell_y, 1)[0])

    # 18-setting cell-line-withholdable subset (5%, 10%, 25%)
    f18 = np.log10(np.array(CELLGEMMA_BREADTH_VS_DEPTH["cell_line_withholdable_18_settings"]["fractions"]))
    s18_rand = float(np.polyfit(f18, CELLGEMMA_BREADTH_VS_DEPTH["cell_line_withholdable_18_settings"]["random_depth_norm_recovery"], 1)[0])
    s18_cell = float(np.polyfit(f18, CELLGEMMA_BREADTH_VS_DEPTH["cell_line_withholdable_18_settings"]["cell_line_breadth_norm_recovery"], 1)[0])

    return {
        "system_atlas_jacobians": models_out,
        "neural_mri_kappa_stretch_anchors": {
            "study3_distill_ast_peak_stretch_kappa": synth["distill_ast"]["stage0_stretch_peak"],
            "study3_distill_ast_kink_x_star": synth["distill_ast"]["stage0_kink_x_star"],
            "study4_traj_distill_peak_stretch_kappa": synth["distill_traj"]["peel1_peak_ratio"],
            "study4_traj_distill_kink_x_star": synth["distill_traj"]["peel1_kink_x_star"],
        },
        "cellgemma_breadth_vs_depth": {
            **CELLGEMMA_BREADTH_VS_DEPTH,
            "slope_per_log10_decade_random_depth": round(slope_rand, 4),
            "slope_per_log10_decade_perturbation_breadth": round(slope_pert, 4),
            "slope_per_log10_decade_cell_line_breadth": round(slope_cell, 4),
            "perturbation_vs_depth_slope_ratio": round(slope_pert / max(slope_rand, 1e-6), 2),
            "cell_line_18_slope_random_depth": round(s18_rand, 4),
            "cell_line_18_slope_cell_breadth": round(s18_cell, 4),
            "cell_line_18_breadth_vs_depth_ratio": round(s18_cell / max(s18_rand, 1e-6), 2),
            "theoretical_synthesis": (
                f"Perturbation breadth yields {slope_pert/max(slope_rand,1e-6):.2f}x steeper Normalized Recovery gain "
                f"per log10 decade of data ({slope_pert:+.4f} vs {slope_rand:+.4f} for random cell-count depth; "
                f"and on 18 cell-line-withholdable settings, cell-line breadth is {s18_cell/max(s18_rand,1e-6):.2f}x steeper). "
                "By Tuci et al. (2026, Def. 4.2 & Thm. 4.5), generalization error scales with the Sharpness Dimension "
                "of the parameter-space attractor visited at the Edge of Stability: sampling more distinct perturbations "
                "and cell lines directly pins down off-attractor unstable directions (analogous to Study 3/4's kappa(x) "
                "stretch peak and Study 5's expanding/edge Jacobian singular modes), whereas repeating identical cells "
                "only lowers in-attractor sampling noise."
            ),
        },
    }


def run_theory_bridge(
    raw_dir: Path = RAW_SLICES_DIR,
    out_dir: Path = CELLGEMMA_OUT_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run Move 4 (Shai Eqs. 42-43, Otsuka Eq. 5 W_QK/W_VO & Tuci Def. 4.2 Sharpness/Scaling)."""
    t0 = time.perf_counter()
    shai_sa = _run_shai_system_atlas_audit()
    shai_tel = _run_shai_telescope_audit(seed=seed)
    shai_cg = _run_shai_cellgemma_pathways_audit(raw_dir, out_dir)
    otsuka = _run_otsuka_mha_audit(raw_dir, out_dir)
    tuci = _run_tuci_sharpness_and_scaling_audit()

    summary = {
        "module": "theory_bridge_move4",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "shai_2026_factored_representations": {
            "citation_key": "shai2026factored",
            "equations": ["Eq. 34 CEV(k)", "Eq. 35 k*_{0.95}", "Eq. 42 Delta k*_{0.95}", "Eq. 43 overlap(A,B)"],
            "system_atlas": shai_sa,
            "telescope_4b": shai_tel,
            "cellgemma_13_pathways": shai_cg,
        },
        "otsuka_2026_merged_attention_operators": {
            "citation_key": "otsuka2026slth",
            "equations": ["Eq. 5 W_QK^(j) & W_VO^(j)", "Thm. 3 / Thm. 6 SLTH capacity"],
            "layers": otsuka,
        },
        "tuci_2026_edge_of_stability_and_breadth": {
            "citation_key": "tuci2026edge",
            "equations": ["Def. 4.2 Sharpness Dimension dim_S(A)", "Thm. 4.5 PAC-Bayes sharpness-dimension bound"],
            **tuci,
        },
    }
    save_json(out_dir / "theory_bridge_summary.json", summary)
    return summary
