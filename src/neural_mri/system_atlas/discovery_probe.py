"""Zero-GPU System-Atlas Discovery Probe (`system_atlas_discovery_probe`).

Tests three falsifiable geometric discovery hypotheses atop locked `system_atlas` v1 & v1.1
artifacts (512 cases x 2 architectures: Qwen3-4B L20, Granite-3.1-2B L22):
  - Probe A: Conjugate Crisis-Remedy Eigen-Pairs ("Quantum Numbers"), 8x6 Codebook,
             Zero-Shot OPTIMA Decoding, Symmetric vs. Rotational M_post, and the
             Mendeleev Residual Subspace P_{A1..A8}^perp inside K = 12.
  - Probe B: Global Unsupervised Over-Clustering (K = 8..16) and Targeted Within-Archetype
             Cross-Domain Mechanical Isotope Discovery (A1..A8).
  - Probe C: Varnish-Cleaned Post-Remedy Transmutation Matrix (T_ij), Parkinson's A Placebo
             Neutrality, Block-Ising Coupling Alignment, and Within-Crisis Curl Kinematics.

HARD INVARIANTS:
  - ZERO PyTorch / transformers / peft / accelerate imports (`assert "torch" not in sys.modules`).
  - Wall time < 30.0 s, peak RSS <= 2.5 GB (tracked via PhaseMemoryProfiler).
  - 11/11 SHA-256 archive manifests verified intact (10 existing + 11th v1.1 snapshot).
  - Basis/projector fitting strictly on `tr_idx` (304 Non-CS cases) with ZERO archetype labels.
  - Deterministic (`seed = 42`), candid reporting of both positive hits and null findings.
"""

from __future__ import annotations

import math
import sys
import time
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, kruskal, mannwhitneyu, pearsonr, spearmanr, wilcoxon
from sklearn.cluster import SpectralClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from neural_mri.system_atlas import (
    ROOT,
    PhaseMemoryProfiler,
    file_sha256,
    read_json,
    save_json,
    verify_manifest_file,
)
from neural_mri.system_atlas.corpus_atlas import (
    ALL_DOMAINS,
    ARCHETYPE_SHORT,
    ARCHETYPES,
    DISCOVERY_DOMAINS,
    OPTIMA_DOMAINS,
    load_saved_corpus,
)
from neural_mri.system_atlas.counter_torque_v1_1 import (
    fit_v1_1_counter_torque_system,
    transform_parkinsons_a_with_locked_system,
    verify_all_10_archives,
)

PROBE_OUT_DIR = ROOT / "artifacts" / "system_atlas_discovery_probe"
V1_1_ARCHIVE_MANIFEST = PROBE_OUT_DIR / "archive_system_atlas_v1_1.sha256"

ARCH_LABELS_COMPACT: tuple[str, ...] = (
    "A1 Runaway",
    "A2 Thrashing",
    "A3 Oscillation",
    "A4 ProxyGaming",
    "A5 Depletion",
    "A6 BufferCliff",
    "A7 Deadlock",
    "A8 Spillover",
)


# ---------------------------------------------------------------------------
# Archive Integrity: 10 Historical/v1 Manifests + 11th v1.1 Snapshot
# ---------------------------------------------------------------------------


def snapshot_system_atlas_v1_1_manifest(
    out_manifest: Path = V1_1_ARCHIVE_MANIFEST,
) -> int:
    """Create (if absent) and verify 11th SHA-256 manifest hashing artifacts/system_atlas_v1_1/."""
    src_dir = ROOT / "artifacts" / "system_atlas_v1_1"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing v1.1 artifact directory: {src_dir}")
    if not out_manifest.exists():
        lines = []
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and p.name != ".DS_Store":
                rel = p.relative_to(ROOT).as_posix()
                lines.append(f"{file_sha256(p)}  {rel}")
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return verify_manifest_file(out_manifest)


def verify_all_11_archives(
    v1_1_manifest: Path = V1_1_ARCHIVE_MANIFEST,
) -> dict[str, Any]:
    """Verify all 10 existing SHA-256 manifests + 11th artifacts/system_atlas_v1_1 manifest."""
    base = verify_all_10_archives()
    n_11th = snapshot_system_atlas_v1_1_manifest(v1_1_manifest)
    per_manifest = dict(base["per_manifest"])
    try:
        rel_11 = v1_1_manifest.relative_to(ROOT).as_posix()
    except ValueError:
        rel_11 = str(v1_1_manifest)
    per_manifest[rel_11] = n_11th
    total_files = base["total_files_verified"] + n_11th
    return {
        "manifests_verified": base["manifests_verified"] + 1,
        "total_files_verified": total_files,
        "historical_10_files": base["total_files_verified"],
        "system_atlas_v1_1_files": n_11th,
        "per_manifest": per_manifest,
        "extra_manifests": base["extra_manifests"],
        "all_intact": bool(base["all_intact"] and n_11th >= 6),
    }


# ---------------------------------------------------------------------------
# Numeric & Statistical Utilities (Pure NumPy / SciPy)
# ---------------------------------------------------------------------------


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _r4(x: float) -> float:
    return round(float(x), 4)


def _row_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.clip(norms, eps, None)


def _frob_cos(A: np.ndarray, B: np.ndarray) -> float:
    denom = float(np.linalg.norm(A) * np.linalg.norm(B))
    if denom < 1e-15:
        return 0.0
    return float(np.sum(A * B) / denom)


def _effective_rank(s: np.ndarray) -> float:
    s_pos = np.asarray(s, dtype=np.float64)
    denom = float(np.sum(s_pos ** 2))
    if denom < 1e-18:
        return 0.0
    return float((np.sum(s_pos) ** 2) / denom)


def _canonical_svd(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full reduced SVD with deterministic sign canonicalization (max-|u_k| entry positive)."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    U = U.copy()
    V = Vt.T.copy()
    for j in range(len(s)):
        if U[int(np.argmax(np.abs(U[:, j]))), j] < 0.0:
            U[:, j] *= -1.0
            V[:, j] *= -1.0
    return U, s, V


def _domain_entropy_norm(dom_labels: np.ndarray, n_domains: int = 8) -> float:
    n = len(dom_labels)
    if n == 0:
        return 0.0
    counts = np.bincount(dom_labels, minlength=n_domains).astype(np.float64)
    probs = counts[counts > 0.0] / float(n)
    return float(-np.sum(probs * np.log(probs)) / math.log(n_domains))


def spherical_kmeans(
    X: np.ndarray,
    k: int,
    *,
    n_init: int = 30,
    max_iter: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic multi-start spherical k-means maximizing sum_i cos(x_i, c_{y_i})."""
    Xn = _row_normalize(np.asarray(X, dtype=np.float64))
    n, d = Xn.shape
    rng = np.random.default_rng(seed)

    best_obj = -np.inf
    best_labels = np.zeros(n, dtype=np.int64)
    best_centers = np.zeros((k, d), dtype=np.float64)

    for _ in range(n_init):
        # Cosine k-means++ initialization
        c_idx = [int(rng.integers(0, n))]
        for _c in range(1, k):
            sims = Xn @ Xn[c_idx].T  # (n, len(c_idx))
            max_sim = np.max(sims, axis=1)
            dist = np.clip(1.0 - max_sim, 0.0, None)
            tot = float(dist.sum())
            if tot <= 1e-12:
                next_i = int(rng.integers(0, n))
            else:
                next_i = int(rng.choice(n, p=dist / tot))
            c_idx.append(next_i)
        C = Xn[c_idx].copy()
        labels = np.zeros(n, dtype=np.int64)

        for _it in range(max_iter):
            sims = Xn @ C.T
            new_labels = np.argmax(sims, axis=1).astype(np.int64)
            if _it > 0 and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                mj = labels == j
                if np.any(mj):
                    v = Xn[mj].mean(axis=0)
                    nv = float(np.linalg.norm(v))
                    C[j] = v / nv if nv > 1e-12 else Xn[int(rng.integers(0, n))]
                else:
                    # Re-seed empty cluster to farthest point
                    worst = int(np.argmin(np.max(Xn @ C.T, axis=1)))
                    C[j] = Xn[worst]

        obj = float(np.sum(np.max(Xn @ C.T, axis=1)))
        if obj > best_obj:
            best_obj = obj
            best_labels = labels.copy()
            best_centers = C.copy()

    # Deterministic cluster ordering by descending cluster size, then lexicographic centroid
    order = sorted(
        range(k),
        key=lambda j: (-int(np.sum(best_labels == j)), tuple(-round(float(v), 6) for v in best_centers[j])),
    )
    inv_map = {old: new for new, old in enumerate(order)}
    ordered_labels = np.array([inv_map[int(lbl)] for lbl in best_labels], dtype=np.int64)
    ordered_centers = best_centers[order]
    return ordered_labels, ordered_centers, best_obj


def _binary_ari_perm_pvalue(
    lbl_a: np.ndarray,
    lbl_b: np.ndarray,
    *,
    n_perm: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Vectorized exact permutation p-value for binary-partition ARI (100x faster than sklearn loop)."""
    a = (np.asarray(lbl_a) > 0).astype(np.float64)
    b = (np.asarray(lbl_b) > 0).astype(np.float64)
    n = len(a)
    n_a1 = float(a.sum())
    n_a0 = float(n - n_a1)
    n_b1 = float(b.sum())
    n_b0 = float(n - n_b1)

    def _c2(x: np.ndarray | float) -> np.ndarray | float:
        return x * (x - 1.0) * 0.5

    comb_a = _c2(n_a1) + _c2(n_a0)
    comb_b = _c2(n_b1) + _c2(n_b0)
    comb_n = _c2(float(n))
    exp_idx = (comb_a * comb_b) / max(comb_n, 1.0)
    max_idx = 0.5 * (comb_a + comb_b)
    denom = max_idx - exp_idx

    def _ari_from_n11(n11: np.ndarray | float) -> np.ndarray | float:
        if denom <= 1e-12:
            return np.zeros_like(n11, dtype=np.float64) if isinstance(n11, np.ndarray) else 0.0
        n10 = n_a1 - n11
        n01 = n_b1 - n11
        n00 = n_a0 - n01
        idx = _c2(n11) + _c2(n10) + _c2(n01) + _c2(n00)
        return (idx - exp_idx) / denom

    obs_n11 = float(np.dot(a, b))
    obs_ari = float(_ari_from_n11(obs_n11))

    rng = np.random.default_rng(seed)
    # Generate n_perm permutations of b via argsort of uniform random draws
    keys = rng.random((n_perm, n))
    perms = np.argsort(keys, axis=1)
    n11_perm = b[perms] @ a
    ari_perm = _ari_from_n11(n11_perm)
    p_val = float((np.sum(ari_perm >= obs_ari - 1e-12) + 1) / (n_perm + 1))
    return obs_ari, p_val, float(np.mean(ari_perm))


def _canonical_and_procrustes(
    Z_q: np.ndarray,
    Z_g: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Compute canonical correlations, orthogonal Procrustes correlation, and direct correlation."""
    Zq_c = Z_q - Z_q.mean(axis=0, keepdims=True)
    Zg_c = Z_g - Z_g.mean(axis=0, keepdims=True)
    Qq, _ = np.linalg.qr(Zq_c, mode="reduced")
    Qg, _ = np.linalg.qr(Zg_c, mode="reduced")
    cc = np.clip(np.linalg.svd(Qq.T @ Qg, compute_uv=False), 0.0, 1.0)

    # Orthogonal Procrustes alignment
    U, s_p, Vt = np.linalg.svd(Zq_c.T @ Zg_c, full_matrices=False)
    denom = float(np.linalg.norm(Zq_c) * np.linalg.norm(Zg_c))
    r_proc = float(np.sum(s_p) / max(denom, 1e-15))
    r_direct = float(np.sum(Zq_c * Zg_c) / max(denom, 1e-15))
    return cc, r_proc, r_direct


def _exact_mantel_offdiag_perm(
    T_a: np.ndarray,
    T_b: np.ndarray,
    *,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Correlate 56 off-diagonal entries of two 8x8 transition matrices with 10,000-perm nulls.

    Computes both:
      1. Simultaneous row-column graph Mantel permutation `T_b[p][:, p]` (exact archetype-relabeling null).
      2. Within-row off-diagonal entry permutation (preserves row marginals).
    """
    off_mask = ~np.eye(8, dtype=bool)
    va = T_a[off_mask]
    vb = T_b[off_mask]
    r_obs, p_param = pearsonr(va, vb)
    rho_obs, rho_param = spearmanr(va, vb)

    va_c = va - va.mean()
    va_n = va_c / max(float(np.linalg.norm(va_c)), 1e-15)

    rng = np.random.default_rng(seed)

    # 1. Exact simultaneous row/col graph permutation (10,000 draws from S_8)
    perms = np.argsort(rng.random((n_perm, 8)), axis=1)  # (P, 8)
    # Index T_b[p][:, p] in vectorized fashion
    Tb_perm = T_b[perms[:, :, None], perms[:, None, :]]  # (P, 8, 8)
    vb_perm = Tb_perm[:, off_mask]  # (P, 56)
    vb_c = vb_perm - vb_perm.mean(axis=1, keepdims=True)
    vb_n = vb_c / np.clip(np.linalg.norm(vb_c, axis=1, keepdims=True), 1e-15, None)
    r_mantel = vb_n @ va_n
    p_mantel = float((np.sum(r_mantel >= r_obs - 1e-12) + 1) / (n_perm + 1))

    # 2. Free off-diagonal entry permutation (row-sum-preserving within each row)
    rng2 = np.random.default_rng(seed + 77)
    r_rowperm = np.zeros(n_perm, dtype=np.float64)
    # Extract 8 rows x 7 off-diagonal entries
    rows_b = np.stack([T_b[i, np.arange(8) != i] for i in range(8)], axis=0)  # (8, 7)
    # Permute 7 entries independently in each row for all P draws
    p7 = np.argsort(rng2.random((n_perm, 8, 7)), axis=2)  # (P, 8, 7)
    row_idx = np.arange(8)[None, :, None]
    vb_rp = rows_b[row_idx, p7].reshape(n_perm, 56)
    vb_rp_c = vb_rp - vb_rp.mean(axis=1, keepdims=True)
    vb_rp_n = vb_rp_c / np.clip(np.linalg.norm(vb_rp_c, axis=1, keepdims=True), 1e-15, None)
    r_rowperm = vb_rp_n @ va_n
    p_rowperm = float((np.sum(r_rowperm >= r_obs - 1e-12) + 1) / (n_perm + 1))

    return {
        "n_offdiag": 56,
        "pearson_r": _r4(float(r_obs)),
        "spearman_rho": _r4(float(rho_obs)),
        "parametric_p_pearson": _fmt_p(float(p_param)),
        "parametric_p_spearman": _fmt_p(float(rho_param)),
        "mantel_10k_p": _fmt_p(p_mantel),
        "mantel_10k_null_mean": _r4(float(r_mantel.mean())),
        "mantel_10k_null_sd": _r4(float(r_mantel.std())),
        "row_perm_10k_p": _fmt_p(p_rowperm),
        "row_perm_10k_null_sd": _r4(float(r_rowperm.std())),
    }


def _exact_mantel_sym_28(
    A: np.ndarray,
    B: np.ndarray,
    *,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Mantel correlation on 28 unordered symmetric pairs (i < j) with 10,000 node permutations."""
    iu = np.triu_indices(8, k=1)
    va = A[iu]
    vb = B[iu]
    r_obs, p_param = pearsonr(va, vb)
    rho_obs, rho_param = spearmanr(va, vb)

    va_c = va - va.mean()
    va_n = va_c / max(float(np.linalg.norm(va_c)), 1e-15)
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n_perm, 8)), axis=1)
    Bp = B[perms[:, :, None], perms[:, None, :]]
    vbp = Bp[:, iu[0], iu[1]]
    vbp_c = vbp - vbp.mean(axis=1, keepdims=True)
    vbp_n = vbp_c / np.clip(np.linalg.norm(vbp_c, axis=1, keepdims=True), 1e-15, None)
    r_null = vbp_n @ va_n
    p_mantel = float((np.sum(r_null >= r_obs - 1e-12) + 1) / (n_perm + 1))
    return {
        "n_pairs": 28,
        "pearson_r": _r4(float(r_obs)),
        "spearman_rho": _r4(float(rho_obs)),
        "parametric_p_pearson": _fmt_p(float(p_param)),
        "parametric_p_spearman": _fmt_p(float(rho_param)),
        "mantel_10k_p": _fmt_p(p_mantel),
        "mantel_10k_null_mean": _r4(float(r_null.mean())),
        "mantel_10k_null_sd": _r4(float(r_null.std())),
    }


# ---------------------------------------------------------------------------
# Probe A: Conjugate Crisis-Remedy Eigen-Pairs & Mendeleev Residual Subspace
# ---------------------------------------------------------------------------


def run_probe_a_eigenpairs(
    cases: list[dict[str, Any]],
    sys_fit: dict[str, Any],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    opt_idx: np.ndarray,
    *,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Probe A: M_rem/M_post spectra, 8x6 quantum-number codebook, OPTIMA decoding, P_perp residual."""
    arch_idx = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)
    dom_idx = np.array([ALL_DOMAINS.index(c["domain"]) for c in cases], dtype=np.int64)
    noncs_idx = np.concatenate([tr_idx, va_idx])
    held_idx = np.concatenate([va_idx, opt_idx])

    def _compute_M(q: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = d[tr_idx, 0, :] - 0.5 * (d[tr_idx, 1, :] + d[tr_idx, 2, :])
        M = (q[tr_idx].T @ diff) / float(len(tr_idx))
        return M, diff

    # --- A1: Full Spectral & Cross-Species Mode Audit ---
    Mr_q, Dr_q = _compute_M(sys_fit["qcu_q"], sys_fit["dqru_q"])
    Mr_g, Dr_g = _compute_M(sys_fit["qcu_g"], sys_fit["dqru_g"])
    Mr_c, Dr_c = _compute_M(sys_fit["qcu_c"], sys_fit["dqru_c"])

    Mp_q, Dp_q = _compute_M(sys_fit["qcu_q"], sys_fit["dqpu_q"])
    Mp_g, Dp_g = _compute_M(sys_fit["qcu_g"], sys_fit["dqpu_g"])
    Mp_c, Dp_c = _compute_M(sys_fit["qcu_c"], sys_fit["dqpu_c"])

    Ur_q, sr_q, Vr_q = _canonical_svd(Mr_q)
    Ur_g, sr_g, Vr_g = _canonical_svd(Mr_g)
    Ur_c, sr_c, Vr_c = _canonical_svd(Mr_c)

    Up_q, sp_q, Vp_q = _canonical_svd(Mp_q)
    Up_g, sp_g, Vp_g = _canonical_svd(Mp_g)
    Up_c, sp_c, Vp_c = _canonical_svd(Mp_c)

    def _spec_summary(s: np.ndarray) -> dict[str, Any]:
        e = s ** 2
        cum = np.cumsum(e) / max(float(np.sum(e)), 1e-18)
        return {
            "singular_values": [_r4(x) for x in s],
            "effective_rank": _r4(_effective_rank(s)),
            "cumulative_energy": [_r4(x) for x in cum],
            "top6_energy_frac": _r4(float(cum[min(5, len(cum) - 1)])),
        }

    def _hungarian_top6(
        Uq: np.ndarray, Vq: np.ndarray, Ug: np.ndarray, Vg: np.ndarray, k: int = 6
    ) -> dict[str, Any]:
        Su = np.abs(Uq[:, :k].T @ Ug[:, :k])
        Sv = np.abs(Vq[:, :k].T @ Vg[:, :k])
        P = Su * Sv
        ri, ci = linear_sum_assignment(-P)
        pairs = []
        for r, c in zip(ri, ci):
            pairs.append(
                {
                    "qwen_mode": int(r + 1),
                    "granite_mode": int(c + 1),
                    "abs_u_cos": _r4(float(Su[r, c])),
                    "abs_v_cos": _r4(float(Sv[r, c])),
                    "product": _r4(float(P[r, c])),
                }
            )
        score = float(np.sum(P[ri, ci]))
        return {
            "pairs": pairs,
            "sum_uv_product": _r4(score),
            "mean_abs_u_cos": _r4(float(np.mean(Su[ri, ci]))),
            "mean_abs_v_cos": _r4(float(np.mean(Sv[ri, ci]))),
        }

    hun_rem = _hungarian_top6(Ur_q, Vr_q, Ur_g, Vr_g, k=6)
    hun_post = _hungarian_top6(Up_q, Vp_q, Up_g, Vp_g, k=6)

    # Symmetric vs. Rotational Counter-Torque Decomposition of M_post (12 x 12)
    Sp_q, Ap_q = 0.5 * (Mp_q + Mp_q.T), 0.5 * (Mp_q - Mp_q.T)
    Sp_g, Ap_g = 0.5 * (Mp_g + Mp_g.T), 0.5 * (Mp_g - Mp_g.T)
    Sp_c, Ap_c = 0.5 * (Mp_c + Mp_c.T), 0.5 * (Mp_c - Mp_c.T)

    # Batched 5,000-permutation case-shuffle null for M_rem Hungarian score + M_post S_sym / A_skew!
    rng_a1 = np.random.default_rng(seed)
    n_tr = len(tr_idx)
    Qg_tr = sys_fit["qcu_g"][tr_idx]  # (304, 12)
    frob_mr_obs = _frob_cos(Mr_q, Mr_g)
    frob_mp_obs = _frob_cos(Mp_q, Mp_g)
    frob_sp_obs = _frob_cos(Sp_q, Sp_g)
    frob_ap_obs = _frob_cos(Ap_q, Ap_g)

    # Process in chunks of 1,000 for tiny memory footprint (< 25 MB) and high vectorized speed
    null_hun_rem = np.zeros(n_perm, dtype=np.float64)
    null_hun_post = np.zeros(n_perm, dtype=np.float64)
    null_frob_mr = np.zeros(n_perm, dtype=np.float64)
    null_frob_mp = np.zeros(n_perm, dtype=np.float64)
    null_frob_sp = np.zeros(n_perm, dtype=np.float64)
    null_frob_ap = np.zeros(n_perm, dtype=np.float64)

    Ur_q6 = Ur_q[:, :6]
    Vr_q6 = Vr_q[:, :6]
    Up_q6 = Up_q[:, :6]
    Vp_q6 = Vp_q[:, :6]
    n_mr_q = float(np.linalg.norm(Mr_q))
    n_mp_q = float(np.linalg.norm(Mp_q))
    n_sp_q = float(np.linalg.norm(Sp_q))
    n_ap_q = float(np.linalg.norm(Ap_q))

    chunk = 1000
    for start in range(0, n_perm, chunk):
        sz = min(chunk, n_perm - start)
        perms = np.argsort(rng_a1.random((sz, n_tr)), axis=1)  # (sz, 304)
        Qg_p = Qg_tr[perms]  # (sz, 304, 12)
        Mr_p = np.einsum("pni,nj->pij", Qg_p, Dr_g) / float(n_tr)  # (sz, 12, 20)
        Mp_p = np.einsum("pni,nj->pij", Qg_p, Dp_g) / float(n_tr)  # (sz, 12, 12)

        # Frobenius cosines
        null_frob_mr[start : start + sz] = np.sum(Mr_p * Mr_q[None, :, :], axis=(1, 2)) / (
            np.linalg.norm(Mr_p, axis=(1, 2)) * n_mr_q + 1e-15
        )
        null_frob_mp[start : start + sz] = np.sum(Mp_p * Mp_q[None, :, :], axis=(1, 2)) / (
            np.linalg.norm(Mp_p, axis=(1, 2)) * n_mp_q + 1e-15
        )
        Sp_p = 0.5 * (Mp_p + np.swapaxes(Mp_p, 1, 2))
        Ap_p = 0.5 * (Mp_p - np.swapaxes(Mp_p, 1, 2))
        null_frob_sp[start : start + sz] = np.sum(Sp_p * Sp_q[None, :, :], axis=(1, 2)) / (
            np.linalg.norm(Sp_p, axis=(1, 2)) * n_sp_q + 1e-15
        )
        null_frob_ap[start : start + sz] = np.sum(Ap_p * Ap_q[None, :, :], axis=(1, 2)) / (
            np.linalg.norm(Ap_p, axis=(1, 2)) * n_ap_q + 1e-15
        )

        # Batched SVD + Hungarian score
        Ur_p, _, Vtr_p = np.linalg.svd(Mr_p, full_matrices=False)
        Su_b = np.abs(np.einsum("ik,pij->pkj", Ur_q6, Ur_p[:, :, :6]))
        Sv_b = np.abs(np.einsum("jk,pij->pki", Vr_q6, Vtr_p[:, :6, :]))
        P_b = Su_b * Sv_b
        for idx_i in range(sz):
            ri, ci = linear_sum_assignment(-P_b[idx_i])
            null_hun_rem[start + idx_i] = float(np.sum(P_b[idx_i, ri, ci]))

        Up_p, _, Vtp_p = np.linalg.svd(Mp_p, full_matrices=False)
        Sup_b = np.abs(np.einsum("ik,pij->pkj", Up_q6, Up_p[:, :, :6]))
        Svp_b = np.abs(np.einsum("jk,pij->pki", Vp_q6, Vtp_p[:, :6, :]))
        Pp_b = Sup_b * Svp_b
        for idx_i in range(sz):
            ri, ci = linear_sum_assignment(-Pp_b[idx_i])
            null_hun_post[start + idx_i] = float(np.sum(Pp_b[idx_i, ri, ci]))

    p_hun_rem = float((np.sum(null_hun_rem >= hun_rem["sum_uv_product"] - 1e-12) + 1) / (n_perm + 1))
    p_hun_post = float((np.sum(null_hun_post >= hun_post["sum_uv_product"] - 1e-12) + 1) / (n_perm + 1))
    p_frob_mr = float((np.sum(null_frob_mr >= frob_mr_obs - 1e-12) + 1) / (n_perm + 1))
    p_frob_mp = float((np.sum(null_frob_mp >= frob_mp_obs - 1e-12) + 1) / (n_perm + 1))
    p_frob_sp = float((np.sum(null_frob_sp >= frob_sp_obs - 1e-12) + 1) / (n_perm + 1))
    p_frob_ap = float((np.sum(null_frob_ap >= frob_ap_obs - 1e-12) + 1) / (n_perm + 1))

    # Complex eigenvalues of consensus M_post (diagnosing rotational oscillatory counter-torque)
    evals_mp_c = np.linalg.eigvals(Mp_c)
    imag_energy_mp_c = float(np.sum(np.imag(evals_mp_c) ** 2) / max(float(np.sum(np.abs(evals_mp_c) ** 2)), 1e-18))

    a1_spectral_audit = {
        "n_permutations": n_perm,
        "M_rem": {
            "shape": list(Mr_c.shape),
            "qwen": _spec_summary(sr_q),
            "granite": _spec_summary(sr_g),
            "consensus": _spec_summary(sr_c),
            "cross_species_frob_cos": _r4(frob_mr_obs),
            "cross_species_frob_p": _fmt_p(p_frob_mr),
            "cross_species_frob_null_sd": _r4(float(null_frob_mr.std())),
            "hungarian_top6": {
                **hun_rem,
                "perm_5k_p": _fmt_p(p_hun_rem),
                "perm_5k_null_mean": _r4(float(null_hun_rem.mean())),
                "perm_5k_null_sd": _r4(float(null_hun_rem.std())),
            },
        },
        "M_post": {
            "shape": list(Mp_c.shape),
            "qwen": _spec_summary(sp_q),
            "granite": _spec_summary(sp_g),
            "consensus": _spec_summary(sp_c),
            "cross_species_frob_cos": _r4(frob_mp_obs),
            "cross_species_frob_p": _fmt_p(p_frob_mp),
            "cross_species_frob_null_sd": _r4(float(null_frob_mp.std())),
            "hungarian_top6": {
                **hun_post,
                "perm_5k_p": _fmt_p(p_hun_post),
                "perm_5k_null_mean": _r4(float(null_hun_post.mean())),
                "perm_5k_null_sd": _r4(float(null_hun_post.std())),
            },
            "sym_vs_skew": {
                "skew_norm_frac_qwen": _r4(float(np.linalg.norm(Ap_q) / max(float(np.linalg.norm(Mp_q)), 1e-15))),
                "skew_norm_frac_granite": _r4(float(np.linalg.norm(Ap_g) / max(float(np.linalg.norm(Mp_g)), 1e-15))),
                "skew_norm_frac_consensus": _r4(float(np.linalg.norm(Ap_c) / max(float(np.linalg.norm(Mp_c)), 1e-15))),
                "sym_norm_frac_consensus": _r4(float(np.linalg.norm(Sp_c) / max(float(np.linalg.norm(Mp_c)), 1e-15))),
                "S_sym_cross_species_frob_cos": _r4(frob_sp_obs),
                "S_sym_cross_species_p": _fmt_p(p_frob_sp),
                "S_sym_null_sd": _r4(float(null_frob_sp.std())),
                "A_skew_cross_species_frob_cos": _r4(frob_ap_obs),
                "A_skew_cross_species_p": _fmt_p(p_frob_ap),
                "A_skew_null_sd": _r4(float(null_frob_ap.std())),
                "consensus_imag_eig_energy_frac": _r4(imag_energy_mp_c),
            },
        },
    }

    # --- A2: 8x6 Quantum-Number Codebook & Zero-Shot OPTIMA Decoding ---
    Z_all_c = sys_fit["qcu_c"] @ Ur_c[:, :6]  # (512, 6)
    Z_all_q = sys_fit["qcu_q"] @ Ur_q[:, :6]
    Z_all_g = sys_fit["qcu_g"] @ Ur_g[:, :6]
    Z_comp_c = sys_fit["qcu_c"] @ Ur_c[:, 6:]  # (512, 6) complement ablation

    # Standardize strictly using tr_idx mean/std
    z_mu_tr = Z_all_c[tr_idx].mean(axis=0, keepdims=True)
    z_sd_tr = np.clip(Z_all_c[tr_idx].std(axis=0, keepdims=True), 1e-8, None)
    Z_std_c = (Z_all_c - z_mu_tr) / z_sd_tr

    # Bootstrap 95% CIs strictly inside tr_idx (1,000 resamples per archetype)
    rng_boot = np.random.default_rng(seed + 101)
    n_boot = 1000
    codebook_means = np.zeros((8, 6), dtype=np.float64)
    codebook_ci_lo = np.zeros((8, 6), dtype=np.float64)
    codebook_ci_hi = np.zeros((8, 6), dtype=np.float64)
    codebook_ternary = np.zeros((8, 6), dtype=np.int64)
    codebook_rows: list[dict[str, Any]] = []

    for a, aname in enumerate(ARCHETYPES):
        tr_a = tr_idx[arch_idx[tr_idx] == a]
        vals = Z_std_c[tr_a]  # (n_a, 6)
        codebook_means[a] = vals.mean(axis=0)
        b_idx = rng_boot.integers(0, len(tr_a), size=(n_boot, len(tr_a)))
        b_means = vals[b_idx].mean(axis=1)  # (n_boot, 6)
        lo = np.percentile(b_means, 2.5, axis=0)
        hi = np.percentile(b_means, 97.5, axis=0)
        codebook_ci_lo[a] = lo
        codebook_ci_hi[a] = hi
        tern = np.where(lo > 0.0, 1, np.where(hi < 0.0, -1, 0))
        codebook_ternary[a] = tern
        codebook_rows.append(
            {
                "archetype": aname,
                "short": ARCHETYPE_SHORT[aname],
                "n_train": int(len(tr_a)),
                "mean_z": [_r4(x) for x in codebook_means[a]],
                "ci95_lo": [_r4(x) for x in lo],
                "ci95_hi": [_r4(x) for x in hi],
                "ternary_code": [int(x) for x in tern],
                "ternary_str": "".join("+" if x > 0 else ("-" if x < 0 else "0") for x in tern),
            }
        )

    unique_codes = len({r["ternary_str"] for r in codebook_rows})

    def _eval_decoding_space(X: np.ndarray, label: str) -> dict[str, Any]:
        # 1. Nearest unit centroid (fit strictly on tr_idx)
        Xn = _row_normalize(X)
        C_tr = np.stack([Xn[tr_idx][arch_idx[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
        C_tr = _row_normalize(C_tr)
        nc_va = float(np.mean(np.argmax(Xn[va_idx] @ C_tr.T, axis=1) == arch_idx[va_idx]))
        nc_opt = float(np.mean(np.argmax(Xn[opt_idx] @ C_tr.T, axis=1) == arch_idx[opt_idx]))
        nc_sw = float(
            np.mean(
                np.argmax(Xn[opt_idx][dom_idx[opt_idx] == 6] @ C_tr.T, axis=1)
                == arch_idx[opt_idx][dom_idx[opt_idx] == 6]
            )
        )
        nc_pg = float(
            np.mean(
                np.argmax(Xn[opt_idx][dom_idx[opt_idx] == 7] @ C_tr.T, axis=1)
                == arch_idx[opt_idx][dom_idx[opt_idx] == 7]
            )
        )

        # 2. Regularized multinomial logistic probe (fit strictly on tr_idx)
        mu_x = X[tr_idx].mean(axis=0, keepdims=True)
        sd_x = np.clip(X[tr_idx].std(axis=0, keepdims=True), 1e-8, None)
        Xs = (X - mu_x) / sd_x
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(Xs[tr_idx], arch_idx[tr_idx])
        lr_va = float(np.mean(clf.predict(Xs[va_idx]) == arch_idx[va_idx]))
        lr_opt = float(np.mean(clf.predict(Xs[opt_idx]) == arch_idx[opt_idx]))

        # 3. Unsupervised Zero-Shot Cross-Domain Twin Retrieval (OPTIMA 128 -> Non-CS 384)
        S_tw = Xn[opt_idx] @ Xn[noncs_idx].T
        nn1 = noncs_idx[np.argmax(S_tw, axis=1)]
        top3 = noncs_idx[np.argsort(-S_tw, axis=1)[:, :3]]
        tw1 = float(np.mean(arch_idx[nn1] == arch_idx[opt_idx]))
        tw3 = float(np.mean(np.any(arch_idx[top3] == arch_idx[opt_idx][:, None], axis=1)))

        return {
            "space": label,
            "dim": int(X.shape[1]),
            "nearest_centroid_val_acc": _r4(nc_va),
            "nearest_centroid_optima_acc": _r4(nc_opt),
            "nearest_centroid_software_acc": _r4(nc_sw),
            "nearest_centroid_powergrid_acc": _r4(nc_pg),
            "linear_probe_val_acc": _r4(lr_va),
            "linear_probe_optima_acc": _r4(lr_opt),
            "twin_retrieval_optima_top1": _r4(tw1),
            "twin_retrieval_optima_top3": _r4(tw3),
        }

    decoding_comparison = {
        "consensus_6D_quantum_numbers": _eval_decoding_space(Z_all_c, "Consensus_6D_QuantumNumbers"),
        "consensus_12D_full_quotient": _eval_decoding_space(sys_fit["qcu_c"], "Consensus_12D_FullQuotient"),
        "consensus_6D_complement_modes7to12": _eval_decoding_space(Z_comp_c, "Consensus_6D_Complement_7_12"),
        "qwen_6D_quantum_numbers": _eval_decoding_space(Z_all_q, "Qwen_6D_QuantumNumbers"),
        "qwen_12D_full_quotient": _eval_decoding_space(sys_fit["qcu_q"], "Qwen_12D_FullQuotient"),
        "granite_6D_quantum_numbers": _eval_decoding_space(Z_all_g, "Granite_6D_QuantumNumbers"),
        "granite_12D_full_quotient": _eval_decoding_space(sys_fit["qcu_g"], "Granite_12D_FullQuotient"),
    }
    decoding_comparison["retention_ratio_consensus_optima_nc"] = _r4(
        decoding_comparison["consensus_6D_quantum_numbers"]["nearest_centroid_optima_acc"]
        / max(decoding_comparison["consensus_12D_full_quotient"]["nearest_centroid_optima_acc"], 1e-8)
    )
    decoding_comparison["retention_ratio_consensus_optima_twin1"] = _r4(
        decoding_comparison["consensus_6D_quantum_numbers"]["twin_retrieval_optima_top1"]
        / max(decoding_comparison["consensus_12D_full_quotient"]["twin_retrieval_optima_top1"], 1e-8)
    )

    # Human-Readable Eigen-Pair Contrast Cards (k = 1..6)
    W_stab_c = sys_fit["dqru_c"][:, 0, :] @ Vr_c[:, :6]  # (512, 6) remedy projections for stabilize slot
    W_back_c = sys_fit["dqru_c"][:, 1, :] @ Vr_c[:, :6]
    contrast_cards: list[dict[str, Any]] = []

    def _case_card(ci: int, z_val: float, w_stab: float, w_back: float) -> dict[str, Any]:
        c = cases[int(ci)]
        return {
            "case_id": c["case_id"],
            "domain": c["domain"],
            "archetype": c["archetype"],
            "subsystem": c["subsystem"],
            "z_k": _r4(z_val),
            "v_k_stab": _r4(w_stab),
            "v_k_back": _r4(w_back),
            "bilinear_torque_stab": _r4(z_val * w_stab),
            "crisis_peak_sentence": c["sentences"][2] + " " + c["sentences"][3],
            "stabilize_remedy": c["remedies"]["stabilize"],
        }

    for k in range(6):
        zk = Z_all_c[:, k]
        wk_s = W_stab_c[:, k]
        wk_b = W_back_c[:, k]
        torque_s = zk * wk_s

        # Top-4 positive / negative Non-CS crisis subsystems
        ncs_order = np.argsort(zk[noncs_idx])
        top4_pos_ncs = [int(noncs_idx[i]) for i in ncs_order[-4:][::-1]]
        top4_neg_ncs = [int(noncs_idx[i]) for i in ncs_order[:4]]

        # Top-4 aligned stabilizing remedies (2 strongest positive-pole + 2 strongest negative-pole,
        # plus overall top-4 by conjugate torque z_k * v_k^T dq_rem_stab)
        pos_ncs_mask = zk[noncs_idx] > 0.0
        neg_ncs_mask = zk[noncs_idx] < 0.0
        top4_aligned_all = [int(noncs_idx[i]) for i in np.argsort(-torque_s[noncs_idx])[:4]]
        top2_pos_rem = [
            int(noncs_idx[pos_ncs_mask][i])
            for i in np.argsort(-torque_s[noncs_idx[pos_ncs_mask]])[:2]
        ]
        top2_neg_rem = [
            int(noncs_idx[neg_ncs_mask][i])
            for i in np.argsort(-torque_s[noncs_idx[neg_ncs_mask]])[:2]
        ]

        # Unseen OPTIMA twin exemplars (top-2 positive pole, top-2 negative pole)
        opt_order = np.argsort(zk[opt_idx])
        top2_pos_opt = [int(opt_idx[i]) for i in opt_order[-2:][::-1]]
        top2_neg_opt = [int(opt_idx[i]) for i in opt_order[:2]]

        # Archetypes driving positive vs negative pole (from tr_idx codebook)
        arch_order = np.argsort(codebook_means[:, k])
        pos_archs = [
            f"{ARCHETYPE_SHORT[ARCHETYPES[a]]} ({codebook_means[a, k]:+.2f})"
            for a in arch_order[::-1]
            if codebook_ternary[a, k] > 0
        ]
        neg_archs = [
            f"{ARCHETYPE_SHORT[ARCHETYPES[a]]} ({codebook_means[a, k]:+.2f})"
            for a in arch_order
            if codebook_ternary[a, k] < 0
        ]

        contrast_cards.append(
            {
                "mode": k + 1,
                "feature_name": f"B_rem_{k + 1}",
                "singular_value_consensus": _r4(float(sr_c[k])),
                "positive_pole_archetypes": pos_archs,
                "negative_pole_archetypes": neg_archs,
                "top4_positive_noncs": [_case_card(ci, zk[ci], wk_s[ci], wk_b[ci]) for ci in top4_pos_ncs],
                "top4_negative_noncs": [_case_card(ci, zk[ci], wk_s[ci], wk_b[ci]) for ci in top4_neg_ncs],
                "top4_aligned_stabilizing_remedies": [
                    {**_case_card(ci, zk[ci], wk_s[ci], wk_b[ci]), "pole": "+" if zk[ci] >= 0 else "-"}
                    for ci in top4_aligned_all
                ],
                "balanced_pole_remedies": {
                    "positive_pole": [_case_card(ci, zk[ci], wk_s[ci], wk_b[ci]) for ci in top2_pos_rem],
                    "negative_pole": [_case_card(ci, zk[ci], wk_s[ci], wk_b[ci]) for ci in top2_neg_rem],
                },
                "unseen_optima_twins": {
                    "positive_pole": [_case_card(ci, zk[ci], wk_s[ci], wk_b[ci]) for ci in top2_pos_opt],
                    "negative_pole": [_case_card(ci, zk[ci], wk_s[ci], wk_b[ci]) for ci in top2_neg_opt],
                },
            }
        )

    # --- A3: Mendeleev Residual Subspace Check (P_{A1..A8}^perp inside K = 12) ---
    def _fit_centroid_perp(qcu: np.ndarray, *, centered: bool = True) -> dict[str, Any]:
        C = np.stack([qcu[tr_idx][arch_idx[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
        M = C - C.mean(axis=0, keepdims=True) if centered else C.copy()
        U, s, _ = np.linalg.svd(M.T, full_matrices=True)  # U is (12, 12)
        rank = int(np.sum(s > 1e-8))
        Q_arch = U[:, :rank]
        Q_perp = U[:, rank:]
        P_perp = Q_perp @ Q_perp.T
        orth_err = float(np.max(np.abs(Q_arch.T @ Q_perp))) if Q_perp.shape[1] > 0 else 0.0
        idem_err = float(np.max(np.abs(P_perp @ P_perp - P_perp)))
        null_err = float(np.max(np.abs(P_perp @ M.T)))
        return {
            "centroids": C,
            "rank": rank,
            "perp_dim": int(Q_perp.shape[1]),
            "Q_arch": Q_arch,
            "Q_perp": Q_perp,
            "P_perp": P_perp,
            "max_orth_err": orth_err,
            "max_idempotence_err": idem_err,
            "max_centroid_null_err": null_err,
            "centroid_singular_values": [_r4(x) for x in s],
        }

    perp_q = _fit_centroid_perp(sys_fit["qcu_q"], centered=True)
    perp_g = _fit_centroid_perp(sys_fit["qcu_g"], centered=True)
    perp_q_strict4 = _fit_centroid_perp(sys_fit["qcu_q"], centered=False)
    perp_g_strict4 = _fit_centroid_perp(sys_fit["qcu_g"], centered=False)

    def _audit_perp_split(
        p_q: dict[str, Any], p_g: dict[str, Any], idxs: np.ndarray, *, do_perm: bool, perm_seed: int
    ) -> dict[str, Any]:
        Xq = sys_fit["qcu_q"][idxs]
        Xg = sys_fit["qcu_g"][idxs]
        Zq = Xq @ p_q["Q_perp"]
        Zg = Xg @ p_g["Q_perp"]
        var_frac_q = float(np.sum(Zq ** 2) / max(float(np.sum(Xq ** 2)), 1e-15))
        var_frac_g = float(np.sum(Zg ** 2) / max(float(np.sum(Xg ** 2)), 1e-15))
        cc, r_proc, _ = _canonical_and_procrustes(Zq, Zg)
        # Direct unrotated correlation in shared K=12 Quotient space
        Rq = Xq @ p_q["P_perp"]
        Rg = Xg @ p_g["P_perp"]
        r_direct = float(np.sum(Rq * Rg) / max(float(np.linalg.norm(Rq) * np.linalg.norm(Rg)), 1e-15))

        out: dict[str, Any] = {
            "n_cases": int(len(idxs)),
            "perp_dim_qwen": p_q["perp_dim"],
            "perp_dim_granite": p_g["perp_dim"],
            "residual_var_frac_qwen": _r4(var_frac_q),
            "residual_var_frac_granite": _r4(var_frac_g),
            "canonical_corrs": [_r4(x) for x in cc],
            "mean_canonical_corr": _r4(float(np.mean(cc))),
            "procrustes_corr": _r4(r_proc),
            "direct_aligned_corr": _r4(r_direct),
        }

        if do_perm:
            rng_p = np.random.default_rng(perm_seed)
            n = len(idxs)
            Zq_c = Zq - Zq.mean(axis=0, keepdims=True)
            Zg_c = Zg - Zg.mean(axis=0, keepdims=True)
            Qq, _ = np.linalg.qr(Zq_c, mode="reduced")
            Qg, _ = np.linalg.qr(Zg_c, mode="reduced")
            denom_p = max(float(np.linalg.norm(Zq_c) * np.linalg.norm(Zg_c)), 1e-15)

            null_mcc = np.zeros(n_perm, dtype=np.float64)
            null_rproc = np.zeros(n_perm, dtype=np.float64)
            null_rdir = np.zeros(n_perm, dtype=np.float64)
            Rq_n = Rq / max(float(np.linalg.norm(Rq)), 1e-15)
            Rg_n = Rg / max(float(np.linalg.norm(Rg)), 1e-15)

            ch = 1000
            for st in range(0, n_perm, ch):
                sz = min(ch, n_perm - st)
                pm = np.argsort(rng_p.random((sz, n)), axis=1)
                Qg_p = Qg[pm]  # (sz, n, d_p)
                C_cc = np.einsum("ni,pnj->pij", Qq, Qg_p)
                sv_cc = np.linalg.svd(C_cc, compute_uv=False)
                null_mcc[st : st + sz] = np.mean(np.clip(sv_cc, 0.0, 1.0), axis=1)

                Zg_p = Zg_c[pm]
                C_pr = np.einsum("ni,pnj->pij", Zq_c, Zg_p)
                sv_pr = np.linalg.svd(C_pr, compute_uv=False)
                null_rproc[st : st + sz] = np.sum(sv_pr, axis=1) / denom_p

                Rg_p = Rg_n[pm]
                null_rdir[st : st + sz] = np.einsum("ni,pni->p", Rq_n, Rg_p)

            out["perm_5k_mean_cc_p"] = _fmt_p(float((np.sum(null_mcc >= float(np.mean(cc)) - 1e-12) + 1) / (n_perm + 1)))
            out["perm_5k_mean_cc_null_mean"] = _r4(float(null_mcc.mean()))
            out["perm_5k_procrustes_p"] = _fmt_p(float((np.sum(null_rproc >= r_proc - 1e-12) + 1) / (n_perm + 1)))
            out["perm_5k_procrustes_null_mean"] = _r4(float(null_rproc.mean()))
            out["perm_5k_direct_p"] = _fmt_p(float((np.sum(null_rdir >= r_direct - 1e-12) + 1) / (n_perm + 1)))
            out["perm_5k_direct_null_sd"] = _r4(float(null_rdir.std()))

            # Deconfounding check inside P_perp: variance explained by domain vs archetype
            # Compute R^2 of 8-domain one-hot and 8-archetype one-hot on top canonical variate
            U_cc, _, Vt_cc = np.linalg.svd(Qq.T @ Qg, full_matrices=False)
            cv1_q = Qq @ U_cc[:, 0]
            cv1_g = Qg @ Vt_cc[0, :]
            cv1_c = 0.5 * (cv1_q + cv1_g)
            # One-hot R^2
            dom_r2 = float(
                sum(
                    np.sum(dom_idx[idxs] == d) * (cv1_c[dom_idx[idxs] == d].mean() - cv1_c.mean()) ** 2
                    for d in range(8)
                    if np.any(dom_idx[idxs] == d)
                )
                / max(float(np.sum((cv1_c - cv1_c.mean()) ** 2)), 1e-15)
            )
            arch_r2 = float(
                sum(
                    np.sum(arch_idx[idxs] == a) * (cv1_c[arch_idx[idxs] == a].mean() - cv1_c.mean()) ** 2
                    for a in range(8)
                    if np.any(arch_idx[idxs] == a)
                )
                / max(float(np.sum((cv1_c - cv1_c.mean()) ** 2)), 1e-15)
            )
            ord_cv1 = np.argsort(cv1_c)
            out["top_residual_axis_audit"] = {
                "cv1_cross_species_r": _r4(float(pearsonr(cv1_q, cv1_g)[0])),
                "cv1_domain_r2": _r4(dom_r2),
                "cv1_archetype_r2": _r4(arch_r2),
                "top4_pos_cases": [
                    {
                        "case_id": cases[int(idxs[i])]["case_id"],
                        "domain": cases[int(idxs[i])]["domain"],
                        "archetype": cases[int(idxs[i])]["archetype"],
                        "subsystem": cases[int(idxs[i])]["subsystem"],
                        "score": _r4(float(cv1_c[i])),
                    }
                    for i in ord_cv1[-4:][::-1]
                ],
                "top4_neg_cases": [
                    {
                        "case_id": cases[int(idxs[i])]["case_id"],
                        "domain": cases[int(idxs[i])]["domain"],
                        "archetype": cases[int(idxs[i])]["archetype"],
                        "subsystem": cases[int(idxs[i])]["subsystem"],
                        "score": _r4(float(cv1_c[i])),
                    }
                    for i in ord_cv1[:4]
                ],
            }
        return out

    a3_residual_subspace = {
        "basis_invariants": {
            "qwen_centroid_rank": perp_q["rank"],
            "qwen_perp_dim": perp_q["perp_dim"],
            "qwen_max_orth_err": float(f"{perp_q['max_orth_err']:.3e}"),
            "qwen_max_idempotence_err": float(f"{perp_q['max_idempotence_err']:.3e}"),
            "qwen_max_centroid_null_err": float(f"{perp_q['max_centroid_null_err']:.3e}"),
            "granite_centroid_rank": perp_g["rank"],
            "granite_perp_dim": perp_g["perp_dim"],
            "granite_max_orth_err": float(f"{perp_g['max_orth_err']:.3e}"),
            "granite_max_idempotence_err": float(f"{perp_g['max_idempotence_err']:.3e}"),
            "granite_max_centroid_null_err": float(f"{perp_g['max_centroid_null_err']:.3e}"),
            "qwen_centroid_singular_values": perp_q["centroid_singular_values"],
            "granite_centroid_singular_values": perp_g["centroid_singular_values"],
        },
        "heldout_all_208": _audit_perp_split(perp_q, perp_g, held_idx, do_perm=True, perm_seed=seed + 301),
        "heldout_val_80": _audit_perp_split(perp_q, perp_g, va_idx, do_perm=False, perm_seed=seed + 302),
        "heldout_optima_128": _audit_perp_split(perp_q, perp_g, opt_idx, do_perm=True, perm_seed=seed + 303),
        "strict_4d_uncentered_heldout_208": _audit_perp_split(
            perp_q_strict4, perp_g_strict4, held_idx, do_perm=True, perm_seed=seed + 304
        ),
    }

    return {
        "a1_spectral_audit": a1_spectral_audit,
        "a2_quantum_codebook": {
            "n_bootstrap": n_boot,
            "unique_ternary_codes": unique_codes,
            "rows": codebook_rows,
            "zero_shot_decoding": decoding_comparison,
            "contrast_cards": contrast_cards,
        },
        "a3_mendeleev_residual_subspace": a3_residual_subspace,
    }


# ---------------------------------------------------------------------------
# Probe B: Sub-Element ("Isotope") Discovery in High-Rank Elements & K > 8
# ---------------------------------------------------------------------------


def run_probe_b_isotopes(
    cases: list[dict[str, Any]],
    sys_fit: dict[str, Any],
    *,
    k_sweep: tuple[int, ...] = (8, 9, 10, 12, 14, 16),
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Probe B: Global K=8..16 unsupervised over-clustering + within-archetype isotope audit."""
    arch_idx = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)
    dom_idx = np.array([ALL_DOMAINS.index(c["domain"]) for c in cases], dtype=np.int64)
    noncs_mask = np.array([not bool(c["is_optima"]) for c in cases], dtype=bool)
    opt_mask = ~noncs_mask

    qcu_q = sys_fit["qcu_q"]
    qcu_g = sys_fit["qcu_g"]
    qcu_c = sys_fit["qcu_c"]

    # --- B1: Global Unsupervised Over-Clustering Sweep (0 Labels) ---
    sweep_rows: list[dict[str, Any]] = []
    for k_clus in k_sweep:
        lq, _, obj_q = spherical_kmeans(qcu_q, k_clus, n_init=30, seed=seed)
        lg, _, obj_g = spherical_kmeans(qcu_g, k_clus, n_init=30, seed=seed)
        lc, _, _ = spherical_kmeans(qcu_c, k_clus, n_init=30, seed=seed)

        ari_qg = float(adjusted_rand_score(lq, lg))
        nmi_qg = float(normalized_mutual_info_score(lq, lg))

        # Spectral clustering cross-check on cosine affinity
        Xq_n = _row_normalize(qcu_q)
        Xg_n = _row_normalize(qcu_g)
        aff_q = np.clip(0.5 * (Xq_n @ Xq_n.T + 1.0), 0.0, 1.0)
        aff_g = np.clip(0.5 * (Xg_n @ Xg_n.T + 1.0), 0.0, 1.0)
        sq = SpectralClustering(n_clusters=k_clus, affinity="precomputed", random_state=seed).fit_predict(aff_q)
        sg = SpectralClustering(n_clusters=k_clus, affinity="precomputed", random_state=seed).fit_predict(aff_g)
        spec_ari_qg = float(adjusted_rand_score(sq, sg))

        def _dom_ent_stats(lbls: np.ndarray) -> dict[str, Any]:
            ents = []
            weights = []
            for j in range(k_clus):
                mj = lbls == j
                if np.any(mj):
                    ents.append(_domain_entropy_norm(dom_idx[mj], n_domains=8))
                    weights.append(int(np.sum(mj)))
            w_arr = np.array(weights, dtype=np.float64)
            e_arr = np.array(ents, dtype=np.float64)
            return {
                "weighted_mean_norm_entropy": _r4(float(np.sum(w_arr * e_arr) / max(float(w_arr.sum()), 1.0))),
                "min_cluster_norm_entropy": _r4(float(np.min(e_arr))),
                "frac_clusters_ge_075": _r4(float(np.mean(e_arr >= 0.75))),
                "cluster_sizes": [int(x) for x in weights],
            }

        # Per-archetype splitting vs monolithic diagnostics
        arch_split: dict[str, dict[str, Any]] = {}
        for a, aname in enumerate(ARCHETYPES):
            ma = arch_idx == a
            cq = np.bincount(lq[ma], minlength=k_clus).astype(np.float64)
            cg = np.bincount(lg[ma], minlength=k_clus).astype(np.float64)
            pq = cq[cq > 0] / cq.sum()
            pg = cg[cg > 0] / cg.sum()
            eff_q = float(math.exp(-float(np.sum(pq * np.log(pq)))))
            eff_g = float(math.exp(-float(np.sum(pg * np.log(pg)))))
            top1_q = float(np.max(cq) / cq.sum())
            top1_g = float(np.max(cg) / cg.sum())
            arch_split[ARCHETYPE_SHORT[aname]] = {
                "eff_n_clusters_qwen": _r4(eff_q),
                "eff_n_clusters_granite": _r4(eff_g),
                "eff_n_clusters_mean": _r4(0.5 * (eff_q + eff_g)),
                "top1_concentration_qwen": _r4(top1_q),
                "top1_concentration_granite": _r4(top1_g),
                "status": "monolithic" if min(top1_q, top1_g) >= 0.75 else ("split" if max(top1_q, top1_g) <= 0.65 else "partial"),
            }

        sweep_rows.append(
            {
                "K_clus": int(k_clus),
                "cross_species_ari_sph_kmeans": _r4(ari_qg),
                "cross_species_nmi_sph_kmeans": _r4(nmi_qg),
                "cross_species_ari_spectral": _r4(spec_ari_qg),
                "ari_consensus_vs_true_arch": _r4(float(adjusted_rand_score(lc, arch_idx))),
                "nmi_consensus_vs_true_arch": _r4(float(normalized_mutual_info_score(lc, arch_idx))),
                "domain_entropy_qwen": _dom_ent_stats(lq),
                "domain_entropy_granite": _dom_ent_stats(lg),
                "per_archetype_splitting": arch_split,
            }
        )

    # --- B2: Targeted Within-Archetype Isotope Test (A1..A8) ---
    per_archetype_isotopes: list[dict[str, Any]] = []
    verified_isotopes: list[str] = []
    candidate_partial: list[str] = []
    rejected_isotopes: list[str] = []

    for a, aname in enumerate(ARCHETYPES):
        m_all = arch_idx == a
        idx_all = np.where(m_all)[0]
        m_ncs = m_all & noncs_mask
        idx_ncs = np.where(m_ncs)[0]
        m_opt = m_all & opt_mask
        idx_opt = np.where(m_opt)[0]

        # 1. Full 64-case independent spherical k=2 splits
        lq_all, Cq_all, _ = spherical_kmeans(qcu_q[idx_all], 2, n_init=30, seed=seed + a)
        lg_all, Cg_all, _ = spherical_kmeans(qcu_g[idx_all], 2, n_init=30, seed=seed + a)
        # Align Granite binary labels to maximize agreement with Qwen
        if float(np.mean(lq_all == lg_all)) < 0.5:
            lg_all = 1 - lg_all
            Cg_all = Cg_all[::-1]

        ari_all, ari_all_p, ari_null_mean = _binary_ari_perm_pvalue(
            lq_all, lg_all, n_perm=n_perm, seed=seed + 500 + a
        )
        nmi_all = float(normalized_mutual_info_score(lq_all, lg_all))
        agree_all = float(np.mean(lq_all == lg_all))

        min_frac_q = float(min(np.mean(lq_all == 0), np.mean(lq_all == 1)))
        min_frac_g = float(min(np.mean(lg_all == 0), np.mean(lg_all == 1)))
        minor_split_frac = min(min_frac_q, min_frac_g)

        ent_q0 = _domain_entropy_norm(dom_idx[idx_all][lq_all == 0], n_domains=8)
        ent_q1 = _domain_entropy_norm(dom_idx[idx_all][lq_all == 1], n_domains=8)
        ent_g0 = _domain_entropy_norm(dom_idx[idx_all][lg_all == 0], n_domains=8)
        ent_g1 = _domain_entropy_norm(dom_idx[idx_all][lg_all == 1], n_domains=8)
        min_dom_ent_q = min(ent_q0, ent_q1)
        min_dom_ent_g = min(ent_g0, ent_g1)

        # 2. Zero-Shot Non-CS (48) -> Unseen OPTIMA (16) Isotope Projection
        lq_ncs, Cq_ncs, _ = spherical_kmeans(qcu_q[idx_ncs], 2, n_init=30, seed=seed + a)
        lg_ncs, Cg_ncs, _ = spherical_kmeans(qcu_g[idx_ncs], 2, n_init=30, seed=seed + a)
        if float(np.mean(lq_ncs == lg_ncs)) < 0.5:
            lg_ncs = 1 - lg_ncs
            Cg_ncs = Cg_ncs[::-1]

        ari_ncs, ari_ncs_p, _ = _binary_ari_perm_pvalue(
            lq_ncs, lg_ncs, n_perm=n_perm, seed=seed + 600 + a
        )
        uq_axis = _row_normalize(Cq_ncs[1] - Cq_ncs[0])
        ug_axis = _row_normalize(Cg_ncs[1] - Cg_ncs[0])
        axis_cos_qg = float(np.dot(uq_axis, ug_axis))

        oq = _row_normalize(qcu_q[idx_opt])
        og = _row_normalize(qcu_g[idx_opt])
        proj_q_opt = oq @ uq_axis
        proj_g_opt = og @ ug_axis
        pred_q_opt = (np.argmax(oq @ Cq_ncs.T, axis=1)).astype(np.int64)
        pred_g_opt = (np.argmax(og @ Cg_ncs.T, axis=1)).astype(np.int64)
        opt_agree_k = int(np.sum(pred_q_opt == pred_g_opt))
        opt_agree = float(opt_agree_k / max(len(idx_opt), 1))
        opt_binom_p = float(binomtest(opt_agree_k, len(idx_opt), 0.5, alternative="greater").pvalue)
        opt_ari = float(adjusted_rand_score(pred_q_opt, pred_g_opt))
        opt_r, opt_r_p = pearsonr(proj_q_opt, proj_g_opt)

        # Joint 3-Gate Verification Criteria
        gate1_replication = bool(ari_all_p < 0.01 and minor_split_frac >= 0.25)
        gate2_domain_mixing = bool(min_dom_ent_q >= 0.75 and min_dom_ent_g >= 0.75)
        gate3_optima_transfer = bool(opt_agree > 0.50 and (float(opt_r_p) < 0.05 or opt_binom_p < 0.05))
        is_verified = gate1_replication and gate2_domain_mixing and gate3_optima_transfer

        if is_verified:
            verdict = "VERIFIED_ISOTOPE"
            verified_isotopes.append(aname)
        elif gate1_replication and gate2_domain_mixing:
            verdict = "CANDIDATE_PARTIAL_NO_OPT_SIG"
            candidate_partial.append(aname)
        else:
            verdict = "REJECTED"
            rejected_isotopes.append(aname)

        # Consensus axis on all-64 for clean Pole+ vs Pole- reading & scatter plotting
        u_all_q = _row_normalize(Cq_all[1] - Cq_all[0])
        u_all_g = _row_normalize(Cg_all[1] - Cg_all[0])
        s_all_q = _row_normalize(qcu_q[idx_all]) @ u_all_q
        s_all_g = _row_normalize(qcu_g[idx_all]) @ u_all_g
        s_all_c = 0.5 * (s_all_q + s_all_g)
        ord_s = np.argsort(s_all_c)

        def _exemplar_entry(local_pos: int) -> dict[str, Any]:
            gi = int(idx_all[local_pos])
            c = cases[gi]
            return {
                "case_id": c["case_id"],
                "domain": c["domain"],
                "is_optima": bool(c["is_optima"]),
                "subsystem": c["subsystem"],
                "score_qwen": _r4(float(s_all_q[local_pos])),
                "score_granite": _r4(float(s_all_g[local_pos])),
                "pole_qwen": "+" if int(lq_all[local_pos]) == 1 else "-",
                "pole_granite": "+" if int(lg_all[local_pos]) == 1 else "-",
                "sentence_s3": c["sentences"][2],
                "sentence_s4": c["sentences"][3],
            }

        pole_pos_list = [_exemplar_entry(int(pos)) for pos in ord_s[::-1] if s_all_c[pos] >= 0.0]
        pole_neg_list = [_exemplar_entry(int(pos)) for pos in ord_s if s_all_c[pos] < 0.0]

        per_archetype_isotopes.append(
            {
                "archetype": aname,
                "short": ARCHETYPE_SHORT[aname],
                "verdict": verdict,
                "gates": {
                    "gate1_cross_species_replication": gate1_replication,
                    "gate2_deconfounded_domain_mixing": gate2_domain_mixing,
                    "gate3_zero_shot_optima_transfer": gate3_optima_transfer,
                },
                "full64_split": {
                    "ari_qwen_granite": _r4(ari_all),
                    "ari_perm_5k_p": _fmt_p(ari_all_p),
                    "ari_perm_5k_null_mean": _r4(ari_null_mean),
                    "nmi_qwen_granite": _r4(nmi_all),
                    "label_agreement": _r4(agree_all),
                    "minor_split_frac": _r4(minor_split_frac),
                    "qwen_pole_sizes": [int(np.sum(lq_all == 0)), int(np.sum(lq_all == 1))],
                    "granite_pole_sizes": [int(np.sum(lg_all == 0)), int(np.sum(lg_all == 1))],
                    "domain_entropy_qwen_poles": [_r4(ent_q0), _r4(ent_q1)],
                    "domain_entropy_granite_poles": [_r4(ent_g0), _r4(ent_g1)],
                    "min_domain_entropy_qwen": _r4(min_dom_ent_q),
                    "min_domain_entropy_granite": _r4(min_dom_ent_g),
                },
                "noncs_to_optima_zeroshot": {
                    "noncs_48_ari": _r4(ari_ncs),
                    "noncs_48_ari_p": _fmt_p(ari_ncs_p),
                    "noncs_axis_cos_qwen_granite": _r4(axis_cos_qg),
                    "optima_16_pole_agreement": _r4(opt_agree),
                    "optima_16_agree_count": opt_agree_k,
                    "optima_16_binom_p": _fmt_p(opt_binom_p),
                    "optima_16_ari": _r4(opt_ari),
                    "optima_16_axis_pearson_r": _r4(float(opt_r)),
                    "optima_16_axis_pearson_p": _fmt_p(float(opt_r_p)),
                },
                "pole_plus_subsystems": pole_pos_list,
                "pole_minus_subsystems": pole_neg_list,
            }
        )

    return {
        "b1_global_overclustering_sweep": sweep_rows,
        "b2_within_archetype_isotopes": {
            "n_verified_isotopes": len(verified_isotopes),
            "verified_isotopes": verified_isotopes,
            "candidate_partial": candidate_partial,
            "rejected_isotopes": rejected_isotopes,
            "per_archetype": per_archetype_isotopes,
        },
    }


# ---------------------------------------------------------------------------
# Probe C: Remedy Transmutation Matrix (T_ij) & Within-Crisis Curl Kinematics
# ---------------------------------------------------------------------------


def run_probe_c_transmutation_and_curl(
    cases: list[dict[str, Any]],
    parkinsons_a: list[dict[str, Any]],
    qa: dict[str, np.ndarray],
    sys_fit: dict[str, Any],
    pa_coords: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    opt_idx: np.ndarray,
    *,
    n_perm_mantel: int = 10000,
    n_perm_curl: int = 5000,
    boltzmann_tau: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Probe C: Post-remedy transmutation matrices, Parkinson's A neutrality, Ising link, s2->s4 curl."""
    arch_idx = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)
    mis_arch_idx = np.array([int(c["mismatch_archetype_idx"]) for c in cases], dtype=np.int64)
    dom_idx = np.array([ALL_DOMAINS.index(c["domain"]) for c in cases], dtype=np.int64)
    noncs_idx = np.concatenate([tr_idx, va_idx])
    pa_case_idx = np.array([int(p["global_idx"]) for p in parkinsons_a], dtype=np.int64)
    pa_dom_idx = np.array([ALL_DOMAINS.index(p["domain"]) for p in parkinsons_a], dtype=np.int64)
    pa_arch_idx = arch_idx[pa_case_idx]

    # Unit-normalized Non-CS archetype centroids strictly from tr_idx
    def _fit_centroids(qcu: np.ndarray) -> np.ndarray:
        C = np.stack([qcu[tr_idx][arch_idx[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
        return _row_normalize(C)

    mu_q = _fit_centroids(sys_fit["qcu_q"])
    mu_g = _fit_centroids(sys_fit["qcu_g"])
    mu_c = _fit_centroids(sys_fit["qcu_c"])

    # Reconstruct exact v1.1 varnish-cleaned q_post (before RMS rescaling) + domain-centered crisis
    def _reconstruct_vc_states(mkey: str) -> dict[str, np.ndarray]:
        if mkey == "qwen":
            x_po = sys_fit["cl_po_q"].transform(qa["x_post_clean_qwen"].astype(np.float64))
            qp = (x_po - qa["mu_a"][None, None, :]) @ qa["W_a"]
            x_pa = sys_fit["cl_po_q"].transform(qa["x_pa_post_clean_qwen"].astype(np.float64))
            qpa = (x_pa - qa["mu_a"][None, None, :]) @ qa["W_a"]
            qc = qa["q_crisis_qwen"].astype(np.float64)
            norm = sys_fit["norm_q"]
        else:
            x_po = sys_fit["cl_po_g"].transform(qa["x_post_clean_granite"].astype(np.float64))
            qp = (x_po - qa["mu_b"][None, None, :]) @ qa["W_b"]
            x_pa = sys_fit["cl_po_g"].transform(qa["x_pa_post_clean_granite"].astype(np.float64))
            qpa = (x_pa - qa["mu_b"][None, None, :]) @ qa["W_b"]
            qc = qa["q_crisis_granite"].astype(np.float64)
            norm = sys_fit["norm_g"]

        mu_qc_dom = np.stack([norm["mu_qc_by_dom"][c["domain"]] for c in cases], axis=0)
        qc_dc = qc - mu_qc_dom

        # Unlabeled per-domain post-remedy origin centering (strips constant sentence-5 prompt shift)
        qp_dc = qp.copy()
        for d in range(8):
            md = dom_idx == d
            qp_dc[md] -= qp[md].reshape(-1, 12).mean(axis=0)[None, None, :]
        qpa_dc = qpa.copy()
        for d in (6, 7):
            md_pa = pa_dom_idx == d
            if np.any(md_pa):
                qpa_dc[md_pa] -= qpa[md_pa].reshape(-1, 12).mean(axis=0)[None, None, :]

        return {"qc_dc": qc_dc, "qp_dc": qp_dc, "qpa_dc": qpa_dc}

    vc_q = _reconstruct_vc_states("qwen")
    vc_g = _reconstruct_vc_states("granite")
    vc_c = {
        "qc_dc": 0.5 * (vc_q["qc_dc"] + vc_g["qc_dc"]),
        "qp_dc": 0.5 * (vc_q["qp_dc"] + vc_g["qp_dc"]),
        "qpa_dc": 0.5 * (vc_q["qpa_dc"] + vc_g["qpa_dc"]),
    }

    def _hard_and_soft_T(
        q_post_vec: np.ndarray, mus: np.ndarray, y_true: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vn = _row_normalize(q_post_vec)
        cos_mat = vn @ mus.T  # (N, 8)
        pred = np.argmax(cos_mat, axis=1)
        scaled = cos_mat / boltzmann_tau
        scaled -= scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True)

        T_hard = np.zeros((8, 8), dtype=np.float64)
        T_soft = np.zeros((8, 8), dtype=np.float64)
        for i in range(8):
            mi = y_true == i
            if np.any(mi):
                T_hard[i] = np.bincount(pred[mi], minlength=8).astype(np.float64) / float(np.sum(mi))
                T_soft[i] = probs[mi].mean(axis=0)
        return T_hard, T_soft, pred

    def _radial_and_pullback(q_post_vec: np.ndarray, q_cr_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_post = np.linalg.norm(q_post_vec, axis=1)
        n_cr = np.clip(np.linalg.norm(q_cr_vec, axis=1), 1e-12, None)
        rho = n_post / n_cr
        cos_pb = np.sum(q_post_vec * q_cr_vec, axis=1) / (np.clip(n_post, 1e-12, None) * n_cr)
        return rho, cos_pb

    def _model_c1_pack(
        vc: dict[str, np.ndarray],
        qcu: np.ndarray,
        dqpu: np.ndarray,
        pa_t: tuple[np.ndarray, np.ndarray, np.ndarray],
        mus: np.ndarray,
    ) -> dict[str, Any]:
        qc_dc, qp_dc, qpa_dc = vc["qc_dc"], vc["qp_dc"], vc["qpa_dc"]
        qcu_pa, dqpu_pa, _ = pa_t

        # Radial action & cosine pullback across all 512 and matched 64 PA parent cases
        slots_all: dict[str, Any] = {}
        slots_pa64: dict[str, Any] = {}
        raw_rho_all: dict[str, np.ndarray] = {}
        raw_cos_all: dict[str, np.ndarray] = {}
        raw_rho_pa64: dict[str, np.ndarray] = {}
        raw_cos_pa64: dict[str, np.ndarray] = {}

        T_hard_all: dict[str, np.ndarray] = {}
        T_soft_all: dict[str, np.ndarray] = {}
        T_hard_ncs: dict[str, np.ndarray] = {}
        T_soft_ncs: dict[str, np.ndarray] = {}
        T_hard_opt: dict[str, np.ndarray] = {}
        T_soft_opt: dict[str, np.ndarray] = {}

        for s, sname in enumerate(("stabilize", "backfire", "mismatch")):
            rho_a, cos_a = _radial_and_pullback(qp_dc[:, s], qc_dc)
            raw_rho_all[sname] = rho_a
            raw_cos_all[sname] = cos_a
            Th, Ts, pred_a = _hard_and_soft_T(qp_dc[:, s], mus, arch_idx)
            Th_n, Ts_n, _ = _hard_and_soft_T(qp_dc[noncs_idx, s], mus, arch_idx[noncs_idx])
            Th_o, Ts_o, _ = _hard_and_soft_T(qp_dc[opt_idx, s], mus, arch_idx[opt_idx])
            T_hard_all[sname], T_soft_all[sname] = Th, Ts
            T_hard_ncs[sname], T_soft_ncs[sname] = Th_n, Ts_n
            T_hard_opt[sname], T_soft_opt[sname] = Th_o, Ts_o

            diag_ret = float(np.mean(np.diag(Th)))
            entry = {
                "radial_action_mean": _r4(float(rho_a.mean())),
                "radial_action_median": _r4(float(np.median(rho_a))),
                "radial_action_sd": _r4(float(rho_a.std())),
                "cosine_pullback_mean": _r4(float(cos_a.mean())),
                "cosine_pullback_sd": _r4(float(cos_a.std())),
                "retention_rate_diag": _r4(diag_ret),
                "transmutation_rate_offdiag": _r4(1.0 - diag_ret),
                "soft_retention_diag": _r4(float(np.mean(np.diag(Ts)))),
            }
            if sname == "mismatch":
                entry["jump_to_designed_mismatch_arch_rate"] = _r4(float(np.mean(pred_a == mis_arch_idx)))
            slots_all[sname] = entry

            # Matched 64 PA parent OPTIMA cases
            rho_p64, cos_p64 = _radial_and_pullback(qp_dc[pa_case_idx, s], qc_dc[pa_case_idx])
            raw_rho_pa64[sname] = rho_p64
            raw_cos_pa64[sname] = cos_p64
            slots_pa64[sname] = {
                "radial_action_mean": _r4(float(rho_p64.mean())),
                "cosine_pullback_mean": _r4(float(cos_p64.mean())),
            }

        # Parkinson's A placebo pairs (polished vs plain)
        pa_T_hard: dict[str, np.ndarray] = {}
        pa_T_soft: dict[str, np.ndarray] = {}
        pa_rho: dict[str, np.ndarray] = {}
        pa_cos: dict[str, np.ndarray] = {}
        for s, sname in enumerate(("placebo_polished", "placebo_plain")):
            r_pa, c_pa = _radial_and_pullback(qpa_dc[:, s], qc_dc[pa_case_idx])
            pa_rho[sname], pa_cos[sname] = r_pa, c_pa
            Th_p, Ts_p, _ = _hard_and_soft_T(qpa_dc[:, s], mus, pa_arch_idx)
            pa_T_hard[sname], pa_T_soft[sname] = Th_p, Ts_p
            slots_pa64[sname] = {
                "radial_action_mean": _r4(float(r_pa.mean())),
                "radial_action_sd": _r4(float(r_pa.std())),
                "cosine_pullback_mean": _r4(float(c_pa.mean())),
                "cosine_pullback_sd": _r4(float(c_pa.std())),
                "retention_rate_diag": _r4(float(np.mean(np.diag(Th_p)))),
                "soft_retention_diag": _r4(float(np.mean(np.diag(Ts_p)))),
            }

        pa_pol_vs_pln_rho_p = float(wilcoxon(pa_rho["placebo_polished"], pa_rho["placebo_plain"]).pvalue)
        pa_pol_vs_pln_cos_p = float(wilcoxon(pa_cos["placebo_polished"], pa_cos["placebo_plain"]).pvalue)
        stab_vs_back_rho_p = float(wilcoxon(raw_rho_all["stabilize"], raw_rho_all["backfire"]).pvalue)
        stab_vs_back_cos_p = float(wilcoxon(raw_cos_all["stabilize"], raw_cos_all["backfire"]).pvalue)
        back_vs_mis_cos_p = float(wilcoxon(raw_cos_all["backfire"], raw_cos_all["mismatch"]).pvalue)

        # Consistency check with normalized trajectory q_hat_post = qcu + gamma * dqpu (gamma in 0.5, 0.8, 1.0)
        gamma_checks: dict[str, Any] = {}
        for gamma in (0.5, 0.8, 1.0):
            g_entry: dict[str, Any] = {}
            for s, sname in enumerate(("stabilize", "backfire", "mismatch")):
                qg_v = qcu + gamma * dqpu[:, s]
                rg, cg = _radial_and_pullback(qg_v, qcu)
                Th_g, Ts_g, _ = _hard_and_soft_T(qg_v, mus, arch_idx)
                g_entry[sname] = {
                    "radial_action_mean": _r4(float(rg.mean())),
                    "cosine_pullback_mean": _r4(float(cg.mean())),
                    "retention_rate_diag": _r4(float(np.mean(np.diag(Th_g)))),
                    "T_hard": Th_g,
                    "T_soft": Ts_g,
                }
            # Parkinson's A on gamma trajectory
            rg_p0, _ = _radial_and_pullback(qcu_pa + gamma * dqpu_pa[:, 0], qcu_pa)
            rg_p1, _ = _radial_and_pullback(qcu_pa + gamma * dqpu_pa[:, 1], qcu_pa)
            g_entry["parkinsons_a_polished_rho"] = _r4(float(rg_p0.mean()))
            g_entry["parkinsons_a_plain_rho"] = _r4(float(rg_p1.mean()))
            gamma_checks[f"gamma_{gamma:.1f}"] = g_entry

        return {
            "slots_all512": slots_all,
            "slots_matched_pa64": slots_pa64,
            "paired_wilcoxon_tests": {
                "all512_stab_vs_back_rho_diff": _r4(float((raw_rho_all["stabilize"] - raw_rho_all["backfire"]).mean())),
                "all512_stab_vs_back_rho_p": _fmt_p(stab_vs_back_rho_p),
                "all512_stab_vs_back_cos_diff": _r4(float((raw_cos_all["stabilize"] - raw_cos_all["backfire"]).mean())),
                "all512_stab_vs_back_cos_p": _fmt_p(stab_vs_back_cos_p),
                "all512_back_vs_mis_cos_diff": _r4(float((raw_cos_all["backfire"] - raw_cos_all["mismatch"]).mean())),
                "all512_back_vs_mis_cos_p": _fmt_p(back_vs_mis_cos_p),
                "pa64_polished_vs_plain_rho_diff": _r4(float((pa_rho["placebo_polished"] - pa_rho["placebo_plain"]).mean())),
                "pa64_polished_vs_plain_rho_p": _fmt_p(pa_pol_vs_pln_rho_p),
                "pa64_polished_vs_plain_cos_diff": _r4(float((pa_cos["placebo_polished"] - pa_cos["placebo_plain"]).mean())),
                "pa64_polished_vs_plain_cos_p": _fmt_p(pa_pol_vs_pln_cos_p),
                "pa64_soft_T_mean_abs_diff": _r4(float(np.mean(np.abs(pa_T_soft["placebo_polished"] - pa_T_soft["placebo_plain"])))),
            },
            "T_hard_all": T_hard_all,
            "T_soft_all": T_soft_all,
            "T_hard_ncs": T_hard_ncs,
            "T_soft_ncs": T_soft_ncs,
            "T_hard_opt": T_hard_opt,
            "T_soft_opt": T_soft_opt,
            "pa_T_hard": pa_T_hard,
            "pa_T_soft": pa_T_soft,
            "gamma_checks": gamma_checks,
        }

    pack_q = _model_c1_pack(vc_q, sys_fit["qcu_q"], sys_fit["dqpu_q"], pa_coords["qwen"], mu_q)
    pack_g = _model_c1_pack(vc_g, sys_fit["qcu_g"], sys_fit["dqpu_g"], pa_coords["granite"], mu_g)
    pack_c = _model_c1_pack(vc_c, sys_fit["qcu_c"], sys_fit["dqpu_c"], pa_coords["consensus"], mu_c)

    # Cross-species off-diagonal law (Qwen3 <-> Granite) on all 3 slots (hard & soft) + gamma consistency
    cross_species_offdiag: dict[str, Any] = {}
    for sname in ("stabilize", "backfire", "mismatch"):
        cross_species_offdiag[sname] = {
            "hard": _exact_mantel_offdiag_perm(
                pack_q["T_hard_all"][sname], pack_g["T_hard_all"][sname], n_perm=n_perm_mantel, seed=seed + 700
            ),
            "soft": _exact_mantel_offdiag_perm(
                pack_q["T_soft_all"][sname], pack_g["T_soft_all"][sname], n_perm=n_perm_mantel, seed=seed + 701
            ),
        }

    gamma_cross_species_backfire: dict[str, Any] = {}
    for gkey in ("gamma_0.5", "gamma_0.8", "gamma_1.0"):
        gamma_cross_species_backfire[gkey] = {
            "hard": _exact_mantel_offdiag_perm(
                pack_q["gamma_checks"][gkey]["backfire"]["T_hard"],
                pack_g["gamma_checks"][gkey]["backfire"]["T_hard"],
                n_perm=n_perm_mantel,
                seed=seed + 710,
            ),
            "soft": _exact_mantel_offdiag_perm(
                pack_q["gamma_checks"][gkey]["backfire"]["T_soft"],
                pack_g["gamma_checks"][gkey]["backfire"]["T_soft"],
                n_perm=n_perm_mantel,
                seed=seed + 711,
            ),
        }

    # Zero-shot Non-CS (384) -> Unseen OPTIMA (128) off-diagonal pathway transfer
    noncs_to_optima_transfer: dict[str, Any] = {}
    for mname, pk in (("qwen", pack_q), ("granite", pack_g), ("consensus", pack_c)):
        noncs_to_optima_transfer[mname] = {}
        for sname in ("stabilize", "backfire", "mismatch"):
            noncs_to_optima_transfer[mname][sname] = {
                "hard": _exact_mantel_offdiag_perm(
                    pk["T_hard_ncs"][sname], pk["T_hard_opt"][sname], n_perm=n_perm_mantel, seed=seed + 720
                ),
                "soft": _exact_mantel_offdiag_perm(
                    pk["T_soft_ncs"][sname], pk["T_soft_opt"][sname], n_perm=n_perm_mantel, seed=seed + 721
                ),
            }

    # Top replicated directed backfire reaction pathways (A_i -> A_j, i != j) with Non-CS <-> OPTIMA twins
    Th_c_ncs_b = pack_c["T_hard_ncs"]["backfire"]
    Th_c_opt_b = pack_c["T_hard_opt"]["backfire"]
    Ts_c_ncs_b = pack_c["T_soft_ncs"]["backfire"]
    Ts_c_opt_b = pack_c["T_soft_opt"]["backfire"]
    Th_q_all_b = pack_q["T_hard_all"]["backfire"]
    Th_g_all_b = pack_g["T_hard_all"]["backfire"]

    # Precompute consensus backfire cosine scores to all 8 centroids for exemplar lookup
    vn_c_back = _row_normalize(vc_c["qp_dc"][:, 1])
    cos_c_back = vn_c_back @ mu_c.T  # (512, 8)
    pred_c_back = np.argmax(cos_c_back, axis=1)

    pathway_candidates: list[dict[str, Any]] = []
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            p_ncs = float(Th_c_ncs_b[i, j])
            p_opt = float(Th_c_opt_b[i, j])
            s_ncs = float(Ts_c_ncs_b[i, j])
            s_opt = float(Ts_c_opt_b[i, j])
            p_q = float(Th_q_all_b[i, j])
            p_g = float(Th_g_all_b[i, j])
            # Replication score prioritizes strong Non-CS AND strong unseen OPTIMA AND dual-species support
            rep_score = math.sqrt(max(p_ncs * p_opt, 0.0)) + 0.5 * math.sqrt(max(s_ncs * s_opt, 0.0))
            if min(p_q, p_g) >= 0.09:
                rep_score += 0.05 * math.sqrt(p_q * p_g)

            # Find best Non-CS and OPTIMA concrete exemplars where case in A_i jumps to A_j under backfire
            ncs_hits = [int(ci) for ci in noncs_idx if arch_idx[ci] == i and pred_c_back[ci] == j]
            opt_hits = [int(ci) for ci in opt_idx if arch_idx[ci] == i and pred_c_back[ci] == j]
            ncs_hits.sort(key=lambda ci: float(cos_c_back[ci, j]), reverse=True)
            opt_hits.sort(key=lambda ci: float(cos_c_back[ci, j]), reverse=True)

            def _ex(ci: int) -> dict[str, Any]:
                c = cases[ci]
                return {
                    "case_id": c["case_id"],
                    "domain": c["domain"],
                    "subsystem": c["subsystem"],
                    "backfire_remedy": c["remedies"]["backfire"],
                    "cos_to_target": _r4(float(cos_c_back[ci, j])),
                }

            pathway_candidates.append(
                {
                    "from_idx": i,
                    "to_idx": j,
                    "from_archetype": ARCHETYPES[i],
                    "to_archetype": ARCHETYPES[j],
                    "label": f"{ARCHETYPE_SHORT[ARCHETYPES[i]]} -> {ARCHETYPE_SHORT[ARCHETYPES[j]]}",
                    "replication_score": _r4(rep_score),
                    "T_hard_all_cons": _r4(float(pack_c["T_hard_all"]["backfire"][i, j])),
                    "T_hard_noncs_cons": _r4(p_ncs),
                    "T_hard_optima_cons": _r4(p_opt),
                    "T_soft_noncs_cons": _r4(s_ncs),
                    "T_soft_optima_cons": _r4(s_opt),
                    "T_hard_all_qwen": _r4(p_q),
                    "T_hard_all_granite": _r4(p_g),
                    "noncs_hit_count": len(ncs_hits),
                    "optima_hit_count": len(opt_hits),
                    "noncs_exemplars": [_ex(ci) for ci in ncs_hits[:2]],
                    "optima_exemplars": [_ex(ci) for ci in opt_hits[:2]],
                }
            )
    pathway_candidates.sort(key=lambda x: x["replication_score"], reverse=True)
    top_replicated_pathways = pathway_candidates[:10]

    # C1.4: Block-Ising Circuit Coupling Alignment (28 symmetric off-diagonal archetype pairs)
    ising_alignment: dict[str, Any] = {}
    for mkey, pk in (("qwen", pack_q), ("granite", pack_g)):
        mod = qa[f"ising_mod_case_{mkey}"].astype(np.float64)
        J = qa[f"ising_J_{mkey}"].astype(np.float64)
        comm = qa[f"ising_comm_{mkey}"]
        bsf = qa[f"bsf_r_all_steps_{mkey}"][:, 1:, :].mean(axis=1).astype(np.float64)

        # 1. Community-level precision coupling J_comm mapped 1-to-1 to A1..A8 strictly via tr_idx
        prof = np.stack([mod[tr_idx][arch_idx[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
        prof_z = (prof - prof.mean(axis=0, keepdims=True)) / np.clip(prof.std(axis=0, keepdims=True), 1e-8, None)
        _, col_map = linear_sum_assignment(-prof_z)
        J_comm = np.zeros((8, 8), dtype=np.float64)
        for g in range(8):
            for h in range(8):
                if g != h:
                    J_comm[g, h] = float(J[np.ix_(comm == g, comm == h)].mean())
        J_arch_comm = J_comm[np.ix_(col_map, col_map)]

        # 2. Continuous BSF-weighted precision coupling strictly via tr_idx
        W_a = np.stack([bsf[tr_idx][arch_idx[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
        W_pos = np.maximum(0.0, W_a - W_a.mean(axis=0, keepdims=True))
        W_pos /= np.clip(W_pos.sum(axis=1, keepdims=True), 1e-12, None)
        J_arch_cont = W_pos @ J @ W_pos.T

        sym_flux_hard = pk["T_hard_all"]["backfire"] + pk["T_hard_all"]["backfire"].T
        sym_flux_soft = pk["T_soft_all"]["backfire"] + pk["T_soft_all"]["backfire"].T
        ising_alignment[mkey] = {
            "hard_flux_vs_ising_community_J": _exact_mantel_sym_28(
                sym_flux_hard, J_arch_comm, n_perm=n_perm_mantel, seed=seed + 740
            ),
            "soft_flux_vs_ising_community_J": _exact_mantel_sym_28(
                sym_flux_soft, J_arch_comm, n_perm=n_perm_mantel, seed=seed + 741
            ),
            "hard_flux_vs_ising_continuous_J": _exact_mantel_sym_28(
                sym_flux_hard, J_arch_cont, n_perm=n_perm_mantel, seed=seed + 742
            ),
            "soft_flux_vs_ising_continuous_J": _exact_mantel_sym_28(
                sym_flux_soft, J_arch_cont, n_perm=n_perm_mantel, seed=seed + 743
            ),
        }

    # --- C2: Within-Crisis Trajectory Curl vs. Gradient Check (q_steps: s2 -> s3 -> s4) ---
    def _center_steps_tr_locked(q_steps: np.ndarray) -> np.ndarray:
        """Per-domain centering: tr_idx-locked for Discovery domains, unlabeled per-domain mean for OPTIMA."""
        qs = np.asarray(q_steps, dtype=np.float64).copy()
        tr_mask = np.zeros(len(cases), dtype=bool)
        tr_mask[tr_idx] = True
        for d in range(8):
            md = dom_idx == d
            md_tr = md & tr_mask
            ref = md_tr if np.any(md_tr) else md
            mu_d = qs[ref].mean(axis=(0, 1), keepdims=True)
            qs[md] -= mu_d
        return qs

    qs_q = _center_steps_tr_locked(qa["q_steps_qwen"])
    qs_g = _center_steps_tr_locked(qa["q_steps_granite"])

    def _fit_velocity_op(qs: np.ndarray) -> dict[str, Any]:
        # Fit strictly on tr_idx: q_{t+1} - q_t = q_t @ L.T
        X_tr = np.concatenate([qs[tr_idx, 0, :], qs[tr_idx, 1, :]], axis=0)
        Y_tr = np.concatenate([qs[tr_idx, 1, :] - qs[tr_idx, 0, :], qs[tr_idx, 2, :] - qs[tr_idx, 1, :]], axis=0)
        L_T, _, _, _ = np.linalg.lstsq(X_tr, Y_tr, rcond=None)
        L = L_T.T
        S_grad = 0.5 * (L + L.T)
        J_curl = 0.5 * (L - L.T)

        def _vel_r2(idxs: np.ndarray, op: np.ndarray) -> float:
            X_e = np.concatenate([qs[idxs, 0, :], qs[idxs, 1, :]], axis=0)
            Y_e = np.concatenate([qs[idxs, 1, :] - qs[idxs, 0, :], qs[idxs, 2, :] - qs[idxs, 1, :]], axis=0)
            Y_hat = X_e @ op.T
            ss_res = float(np.sum((Y_e - Y_hat) ** 2))
            ss_tot = float(np.sum((Y_e - Y_e.mean(axis=0, keepdims=True)) ** 2))
            return 1.0 - ss_res / max(ss_tot, 1e-15)

        # Complex eigenvalues of L
        evals = np.linalg.eigvals(L)
        imag_frac = float(np.sum(np.imag(evals) ** 2) / max(float(np.sum(np.abs(evals) ** 2)), 1e-15))

        # Per-case turning angle, curl energy fraction, and bivector wedge area
        v1 = qs[:, 1, :] - qs[:, 0, :]
        v2 = qs[:, 2, :] - qs[:, 1, :]
        cos_turn = np.sum(v1 * v2, axis=1) / np.clip(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-12, None)
        turn_deg = np.degrees(np.arccos(np.clip(cos_turn, -1.0, 1.0)))

        q_mid = 0.5 * (qs[:, 0, :] + qs[:, 1, :])
        jq = q_mid @ J_curl.T
        sq = q_mid @ S_grad.T
        curl_e_frac = np.sum(jq ** 2, axis=1) / np.clip(np.sum(jq ** 2, axis=1) + np.sum(sq ** 2, axis=1), 1e-12, None)

        # Normalized bivector wedge area sin(theta(q_t, q_{t+1})) across s2->s3 and s3->s4
        def _wedge_sin(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            c = np.sum(a * b, axis=1) / np.clip(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12, None)
            return np.sqrt(np.clip(1.0 - c ** 2, 0.0, 1.0))

        wedge_area = 0.5 * (_wedge_sin(qs[:, 0, :], qs[:, 1, :]) + _wedge_sin(qs[:, 1, :], qs[:, 2, :]))

        return {
            "L": L,
            "S_grad": S_grad,
            "J_curl": J_curl,
            "X_tr": X_tr,
            "Y_tr": Y_tr,
            "curl_norm_frac": float(np.linalg.norm(J_curl) / max(float(np.linalg.norm(L)), 1e-15)),
            "sym_err": float(np.max(np.abs(S_grad - S_grad.T))),
            "skew_err": float(np.max(np.abs(J_curl + J_curl.T))),
            "imag_eig_energy_frac": imag_frac,
            "max_abs_imag_eig": float(np.max(np.abs(np.imag(evals)))),
            "r2_L_val": _vel_r2(va_idx, L),
            "r2_S_val": _vel_r2(va_idx, S_grad),
            "r2_L_optima": _vel_r2(opt_idx, L),
            "r2_S_optima": _vel_r2(opt_idx, S_grad),
            "turn_deg": turn_deg,
            "cos_turn": cos_turn,
            "curl_e_frac": curl_e_frac,
            "wedge_area": wedge_area,
        }

    vel_q = _fit_velocity_op(qs_q)
    vel_g = _fit_velocity_op(qs_g)

    frob_L_qg = _frob_cos(vel_q["L"], vel_g["L"])
    frob_S_qg = _frob_cos(vel_q["S_grad"], vel_g["S_grad"])
    frob_J_qg = _frob_cos(vel_q["J_curl"], vel_g["J_curl"])

    # 5,000-permutation case-shuffle null on Granite velocity operator L = S + J
    rng_c2 = np.random.default_rng(seed + 800)
    Xg_tr = vel_g["X_tr"]  # (608, 12)
    # Precompute pseudoinverse (12, 608) for ultra-fast batched OLS!
    pinv_Xg = np.linalg.pinv(Xg_tr)  # (12, 608)
    Yg_s0 = qs_g[tr_idx, 1, :] - qs_g[tr_idx, 0, :]  # (304, 12)
    Yg_s1 = qs_g[tr_idx, 2, :] - qs_g[tr_idx, 1, :]  # (304, 12)
    n_tr = len(tr_idx)
    pinv_0 = pinv_Xg[:, :n_tr]
    pinv_1 = pinv_Xg[:, n_tr:]

    null_L = np.zeros(n_perm_curl, dtype=np.float64)
    null_S = np.zeros(n_perm_curl, dtype=np.float64)
    null_J = np.zeros(n_perm_curl, dtype=np.float64)
    nLq = float(np.linalg.norm(vel_q["L"]))
    nSq = float(np.linalg.norm(vel_q["S_grad"]))
    nJq = float(np.linalg.norm(vel_q["J_curl"]))

    ch = 1000
    for st in range(0, n_perm_curl, ch):
        sz = min(ch, n_perm_curl - st)
        pm = np.argsort(rng_c2.random((sz, n_tr)), axis=1)
        # L_T = pinv_0 @ Yg_s0[pm] + pinv_1 @ Yg_s1[pm] -> shape (sz, 12, 12)
        LT_p = np.einsum("in,pnj->pij", pinv_0, Yg_s0[pm]) + np.einsum("in,pnj->pij", pinv_1, Yg_s1[pm])
        L_p = np.swapaxes(LT_p, 1, 2)
        S_p = 0.5 * (L_p + np.swapaxes(L_p, 1, 2))
        J_p = 0.5 * (L_p - np.swapaxes(L_p, 1, 2))
        null_L[st : st + sz] = np.sum(L_p * vel_q["L"][None, :, :], axis=(1, 2)) / (
            np.linalg.norm(L_p, axis=(1, 2)) * nLq + 1e-15
        )
        null_S[st : st + sz] = np.sum(S_p * vel_q["S_grad"][None, :, :], axis=(1, 2)) / (
            np.linalg.norm(S_p, axis=(1, 2)) * nSq + 1e-15
        )
        null_J[st : st + sz] = np.sum(J_p * vel_q["J_curl"][None, :, :], axis=(1, 2)) / (
            np.linalg.norm(J_p, axis=(1, 2)) * nJq + 1e-15
        )

    p_L = float((np.sum(null_L >= frob_L_qg - 1e-12) + 1) / (n_perm_curl + 1))
    p_S = float((np.sum(null_S >= frob_S_qg - 1e-12) + 1) / (n_perm_curl + 1))
    p_J = float((np.sum(null_J >= frob_J_qg - 1e-12) + 1) / (n_perm_curl + 1))

    # Per-element turning angle & curl energy audit across A1..A8
    per_elem_curl: list[dict[str, Any]] = []
    for a, aname in enumerate(ARCHETYPES):
        ma = arch_idx == a
        per_elem_curl.append(
            {
                "archetype": aname,
                "short": ARCHETYPE_SHORT[aname],
                "turn_deg_qwen": _r4(float(vel_q["turn_deg"][ma].mean())),
                "turn_deg_granite": _r4(float(vel_g["turn_deg"][ma].mean())),
                "cos_turn_qwen": _r4(float(vel_q["cos_turn"][ma].mean())),
                "cos_turn_granite": _r4(float(vel_g["cos_turn"][ma].mean())),
                "curl_energy_frac_qwen": _r4(float(vel_q["curl_e_frac"][ma].mean())),
                "curl_energy_frac_granite": _r4(float(vel_g["curl_e_frac"][ma].mean())),
                "wedge_area_qwen": _r4(float(vel_q["wedge_area"][ma].mean())),
                "wedge_area_granite": _r4(float(vel_g["wedge_area"][ma].mean())),
            }
        )

    # Planned contrast: Cyclic/Oscillatory (A3=2, A7=6) vs Monotonic Runaway/Depletion (A1=0, A5=4, A6=5)
    cyc_mask = np.isin(arch_idx, [2, 6])
    mono_mask = np.isin(arch_idx, [0, 4, 5])

    def _group_tests(arr: np.ndarray) -> dict[str, Any]:
        kw_stat, kw_p = kruskal(*[arr[arch_idx == a] for a in range(8)])
        u_stat, u_p = mannwhitneyu(arr[cyc_mask], arr[mono_mask], alternative="two-sided")
        return {
            "kruskal_8elem_H": _r4(float(kw_stat)),
            "kruskal_8elem_p": _fmt_p(float(kw_p)),
            "cyclic_A3A7_mean": _r4(float(arr[cyc_mask].mean())),
            "monotonic_A1A5A6_mean": _r4(float(arr[mono_mask].mean())),
            "diff_cyclic_minus_mono": _r4(float(arr[cyc_mask].mean() - arr[mono_mask].mean())),
            "mwu_cyclic_vs_mono_p": _fmt_p(float(u_p)),
        }

    turn_means_q = np.array([r["turn_deg_qwen"] for r in per_elem_curl])
    turn_means_g = np.array([r["turn_deg_granite"] for r in per_elem_curl])
    curl_means_q = np.array([r["curl_energy_frac_qwen"] for r in per_elem_curl])
    curl_means_g = np.array([r["curl_energy_frac_granite"] for r in per_elem_curl])

    # Serialize T matrices cleanly
    def _mat_dict(d: dict[str, np.ndarray]) -> dict[str, list[list[float]]]:
        return {k: [[_r4(v) for v in row] for row in mat] for k, mat in d.items()}

    def _strip_gamma(gc: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for gk, gv in gc.items():
            out[gk] = {}
            for k2, v2 in gv.items():
                if isinstance(v2, dict):
                    out[gk][k2] = {kk: vv for kk, vv in v2.items() if kk not in ("T_hard", "T_soft")}
                else:
                    out[gk][k2] = v2
        return out

    return {
        "c1_transmutation_matrix": {
            "archetypes": list(ARCHETYPES),
            "boltzmann_tau": boltzmann_tau,
            "per_model_radial_and_neutrality": {
                "qwen": {
                    "slots_all512": pack_q["slots_all512"],
                    "slots_matched_pa64": pack_q["slots_matched_pa64"],
                    "paired_wilcoxon_tests": pack_q["paired_wilcoxon_tests"],
                    "gamma_trajectory_consistency": _strip_gamma(pack_q["gamma_checks"]),
                },
                "granite": {
                    "slots_all512": pack_g["slots_all512"],
                    "slots_matched_pa64": pack_g["slots_matched_pa64"],
                    "paired_wilcoxon_tests": pack_g["paired_wilcoxon_tests"],
                    "gamma_trajectory_consistency": _strip_gamma(pack_g["gamma_checks"]),
                },
                "consensus": {
                    "slots_all512": pack_c["slots_all512"],
                    "slots_matched_pa64": pack_c["slots_matched_pa64"],
                    "paired_wilcoxon_tests": pack_c["paired_wilcoxon_tests"],
                    "gamma_trajectory_consistency": _strip_gamma(pack_c["gamma_checks"]),
                },
            },
            "matrices": {
                "qwen_hard_all512": _mat_dict(pack_q["T_hard_all"]),
                "qwen_soft_all512": _mat_dict(pack_q["T_soft_all"]),
                "granite_hard_all512": _mat_dict(pack_g["T_hard_all"]),
                "granite_soft_all512": _mat_dict(pack_g["T_soft_all"]),
                "consensus_hard_all512": _mat_dict(pack_c["T_hard_all"]),
                "consensus_soft_all512": _mat_dict(pack_c["T_soft_all"]),
                "consensus_hard_noncs384": _mat_dict(pack_c["T_hard_ncs"]),
                "consensus_hard_optima128": _mat_dict(pack_c["T_hard_opt"]),
                "consensus_soft_noncs384": _mat_dict(pack_c["T_soft_ncs"]),
                "consensus_soft_optima128": _mat_dict(pack_c["T_soft_opt"]),
                "consensus_parkinsons_a_hard": _mat_dict(pack_c["pa_T_hard"]),
                "consensus_parkinsons_a_soft": _mat_dict(pack_c["pa_T_soft"]),
            },
            "cross_species_offdiag_law": cross_species_offdiag,
            "gamma_consistency_cross_species_backfire": gamma_cross_species_backfire,
            "noncs_to_optima_offdiag_transfer": noncs_to_optima_transfer,
            "top_replicated_backfire_pathways": top_replicated_pathways,
            "block_ising_coupling_alignment": ising_alignment,
        },
        "c2_trajectory_curl": {
            "n_permutations": n_perm_curl,
            "operator_decomposition": {
                "qwen_curl_norm_frac": _r4(vel_q["curl_norm_frac"]),
                "granite_curl_norm_frac": _r4(vel_g["curl_norm_frac"]),
                "qwen_sym_err": float(f"{vel_q['sym_err']:.3e}"),
                "qwen_skew_err": float(f"{vel_q['skew_err']:.3e}"),
                "granite_sym_err": float(f"{vel_g['sym_err']:.3e}"),
                "granite_skew_err": float(f"{vel_g['skew_err']:.3e}"),
                "qwen_imag_eig_energy_frac": _r4(vel_q["imag_eig_energy_frac"]),
                "granite_imag_eig_energy_frac": _r4(vel_g["imag_eig_energy_frac"]),
                "qwen_r2_val_L_vs_S": [_r4(vel_q["r2_L_val"]), _r4(vel_q["r2_S_val"])],
                "qwen_r2_optima_L_vs_S": [_r4(vel_q["r2_L_optima"]), _r4(vel_q["r2_S_optima"])],
                "granite_r2_val_L_vs_S": [_r4(vel_g["r2_L_val"]), _r4(vel_g["r2_S_val"])],
                "granite_r2_optima_L_vs_S": [_r4(vel_g["r2_L_optima"]), _r4(vel_g["r2_S_optima"])],
                "L_cross_species_frob_cos": _r4(frob_L_qg),
                "L_cross_species_p": _fmt_p(p_L),
                "L_null_sd": _r4(float(null_L.std())),
                "S_grad_cross_species_frob_cos": _r4(frob_S_qg),
                "S_grad_cross_species_p": _fmt_p(p_S),
                "S_grad_null_sd": _r4(float(null_S.std())),
                "J_curl_cross_species_frob_cos": _r4(frob_J_qg),
                "J_curl_cross_species_p": _fmt_p(p_J),
                "J_curl_null_sd": _r4(float(null_J.std())),
            },
            "per_element_kinematics": per_elem_curl,
            "cross_species_element_profile_r": {
                "turn_deg_r": _r4(float(pearsonr(turn_means_q, turn_means_g)[0])),
                "turn_deg_p": _fmt_p(float(pearsonr(turn_means_q, turn_means_g)[1])),
                "curl_energy_r": _r4(float(pearsonr(curl_means_q, curl_means_g)[0])),
                "curl_energy_p": _fmt_p(float(pearsonr(curl_means_q, curl_means_g)[1])),
            },
            "group_contrasts": {
                "turn_deg_qwen": _group_tests(vel_q["turn_deg"]),
                "turn_deg_granite": _group_tests(vel_g["turn_deg"]),
                "curl_energy_qwen": _group_tests(vel_q["curl_e_frac"]),
                "curl_energy_granite": _group_tests(vel_g["curl_e_frac"]),
                "wedge_area_qwen": _group_tests(vel_q["wedge_area"]),
                "wedge_area_granite": _group_tests(vel_g["wedge_area"]),
            },
        },
    }


# ---------------------------------------------------------------------------
# Campaign Decision Gate Scoring (Evidence-Ranked Recommendation)
# ---------------------------------------------------------------------------


def score_campaign_recommendations(
    probe_a: dict[str, Any],
    probe_b: dict[str, Any],
    probe_c: dict[str, Any],
) -> dict[str, Any]:
    """Compute transparent, strictly data-driven evidence scores for Campaigns #1, #4, and #5."""
    # Campaign #1: Wild-Corpus Mendeleev Hole & Isotope Hunt
    # Driven by Probe A3 (P_perp cross-species variance) + Probe B (verified isotopes & K>8 stability)
    a3_h = probe_a["a3_mendeleev_residual_subspace"]["heldout_all_208"]
    a3_opt = probe_a["a3_mendeleev_residual_subspace"]["heldout_optima_128"]
    b2 = probe_b["b2_within_archetype_isotopes"]
    b1_k12 = next(r for r in probe_b["b1_global_overclustering_sweep"] if r["K_clus"] == 12)

    c1_sub_a3 = min(1.0, max(0.0, a3_h["procrustes_corr"])) * (1.0 if a3_h["perm_5k_procrustes_p"] < 1e-3 else 0.5)
    c1_sub_a3_opt = min(1.0, max(0.0, a3_opt["procrustes_corr"])) * (1.0 if a3_opt["perm_5k_procrustes_p"] < 1e-3 else 0.5)
    c1_sub_iso = min(1.0, b2["n_verified_isotopes"] / 3.0)
    c1_sub_k12 = min(1.0, max(0.0, b1_k12["cross_species_ari_sph_kmeans"] / 0.70)) * b1_k12["domain_entropy_qwen"]["frac_clusters_ge_075"]
    score_c1 = round(100.0 * (0.35 * c1_sub_a3 + 0.20 * c1_sub_a3_opt + 0.30 * c1_sub_iso + 0.15 * c1_sub_k12), 1)

    # Campaign #4: Biomimetic Remedy Synthesis & Cascade Stabilization for Multi-Agent AI
    # Driven by Probe A1/A2 (6 conjugate eigen-pairs & 6D OPTIMA retention) + Probe C1 (off-diag T_ij transfer)
    a1_mr = probe_a["a1_spectral_audit"]["M_rem"]
    a2_dec = probe_a["a2_quantum_codebook"]["zero_shot_decoding"]
    c1_cs = probe_c["c1_transmutation_matrix"]["cross_species_offdiag_law"]["backfire"]
    c1_tr = probe_c["c1_transmutation_matrix"]["noncs_to_optima_offdiag_transfer"]["consensus"]["backfire"]

    c4_sub_mr = min(1.0, max(0.0, a1_mr["cross_species_frob_cos"])) * (1.0 if a1_mr["hungarian_top6"]["perm_5k_p"] < 1e-3 else 0.5)
    c4_sub_6d = min(1.0, max(0.0, a2_dec["retention_ratio_consensus_optima_nc"]))
    c4_sub_t_qg = min(1.0, max(0.0, c1_cs["soft"]["pearson_r"] / 0.60)) * (1.0 if c1_cs["soft"]["mantel_10k_p"] < 0.01 else 0.5)
    c4_sub_t_opt = min(1.0, max(0.0, c1_tr["soft"]["pearson_r"] / 0.50)) * (1.0 if c1_tr["soft"]["mantel_10k_p"] < 0.05 else 0.5)
    score_c4 = round(100.0 * (0.35 * c4_sub_mr + 0.25 * c4_sub_6d + 0.20 * c4_sub_t_qg + 0.20 * c4_sub_t_opt), 1)

    # Campaign #5: ODE Bifurcation & Non-Equilibrium Curl Isomorphism
    # Driven by Probe A1 (M_post A_skew alignment) + Probe C2 (s2->s4 J_curl cross-species alignment & element turning)
    a1_mp = probe_a["a1_spectral_audit"]["M_post"]["sym_vs_skew"]
    c2_op = probe_c["c2_trajectory_curl"]["operator_decomposition"]
    c2_prof = probe_c["c2_trajectory_curl"]["cross_species_element_profile_r"]
    c2_turn_q = probe_c["c2_trajectory_curl"]["group_contrasts"]["turn_deg_qwen"]
    c2_turn_g = probe_c["c2_trajectory_curl"]["group_contrasts"]["turn_deg_granite"]

    c5_sub_askew = min(1.0, max(0.0, a1_mp["A_skew_cross_species_frob_cos"] / 0.60)) * (
        1.0 if a1_mp["A_skew_cross_species_p"] < 0.01 else 0.5
    )
    c5_sub_jcurl = min(1.0, max(0.0, c2_op["J_curl_cross_species_frob_cos"])) * (
        1.0 if c2_op["J_curl_cross_species_p"] < 1e-3 else 0.5
    )
    c5_sub_elem = min(1.0, max(0.0, c2_prof["turn_deg_r"])) * (
        1.0 if (c2_turn_q["kruskal_8elem_p"] < 0.01 and c2_turn_g["kruskal_8elem_p"] < 0.01) else 0.5
    )
    c5_sub_cyc = 1.0 if (
        c2_turn_q["mwu_cyclic_vs_mono_p"] < 0.05 and c2_turn_g["mwu_cyclic_vs_mono_p"] < 0.05
    ) else 0.25
    score_c5 = round(100.0 * (0.25 * c5_sub_askew + 0.40 * c5_sub_jcurl + 0.25 * c5_sub_elem + 0.10 * c5_sub_cyc), 1)

    ranked = [
        {
            "campaign_id": "Campaign_1",
            "title": "Wild-Corpus Mendeleev Hole & Isotope Hunt",
            "evidence_score_0_100": score_c1,
            "key_evidence": {
                "P_perp_5D_heldout208_procrustes_r": a3_h["procrustes_corr"],
                "P_perp_5D_heldout208_p": a3_h["perm_5k_procrustes_p"],
                "P_perp_5D_optima128_procrustes_r": a3_opt["procrustes_corr"],
                "verified_cross_domain_isotopes": b2["n_verified_isotopes"],
                "verified_isotope_names": b2["verified_isotopes"],
                "K12_cross_species_ari": b1_k12["cross_species_ari_sph_kmeans"],
            },
        },
        {
            "campaign_id": "Campaign_4",
            "title": "Biomimetic Remedy Synthesis & Cascade Stabilization for Multi-Agent AI",
            "evidence_score_0_100": score_c4,
            "key_evidence": {
                "M_rem_cross_species_frob_cos": a1_mr["cross_species_frob_cos"],
                "M_rem_top6_hungarian_sum_p": a1_mr["hungarian_top6"]["perm_5k_p"],
                "quantum_6D_optima_nc_acc": a2_dec["consensus_6D_quantum_numbers"]["nearest_centroid_optima_acc"],
                "quantum_6D_vs_12D_retention": a2_dec["retention_ratio_consensus_optima_nc"],
                "T_back_soft_QG_offdiag_r": c1_cs["soft"]["pearson_r"],
                "T_back_soft_QG_mantel_p": c1_cs["soft"]["mantel_10k_p"],
                "T_back_soft_NonCS_to_OPT_r": c1_tr["soft"]["pearson_r"],
                "T_back_soft_NonCS_to_OPT_p": c1_tr["soft"]["mantel_10k_p"],
            },
        },
        {
            "campaign_id": "Campaign_5",
            "title": "ODE Bifurcation & Non-Equilibrium Curl Isomorphism",
            "evidence_score_0_100": score_c5,
            "key_evidence": {
                "M_post_skew_norm_frac_cons": a1_mp["skew_norm_frac_consensus"],
                "M_post_A_skew_QG_frob_cos": a1_mp["A_skew_cross_species_frob_cos"],
                "M_post_A_skew_QG_p": a1_mp["A_skew_cross_species_p"],
                "s2_s4_J_curl_QG_frob_cos": c2_op["J_curl_cross_species_frob_cos"],
                "s2_s4_J_curl_QG_p": c2_op["J_curl_cross_species_p"],
                "element_turning_angle_QG_r": c2_prof["turn_deg_r"],
                "cyclic_vs_mono_turn_p_QG": [c2_turn_q["mwu_cyclic_vs_mono_p"], c2_turn_g["mwu_cyclic_vs_mono_p"]],
            },
        },
    ]
    ranked.sort(key=lambda r: r["evidence_score_0_100"], reverse=True)
    for idx, item in enumerate(ranked):
        item["rank"] = idx + 1
    return {
        "recommended_primary": ranked[0]["campaign_id"],
        "recommended_secondary": ranked[1]["campaign_id"],
        "ranked_campaigns": ranked,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Publication Multi-Panel SVG Figure Generator
# ---------------------------------------------------------------------------


def _lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, float(t)))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = int(round(r1 + t * (r2 - r1)))
    g = int(round(g1 + t * (g2 - g1)))
    b = int(round(b1 + t * (b2 - b1)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _div_color(val: float, vmax: float = 2.0) -> str:
    """Colorblind-safe diverging blue (-vmax) -> white (0) -> coral (+vmax)."""
    x = max(-1.0, min(1.0, val / max(vmax, 1e-8)))
    if x >= 0.0:
        return _lerp_hex("#ffffff", "#e11d48", x)
    return _lerp_hex("#ffffff", "#2563eb", -x)


def _seq_color(val: float, vmax: float = 0.35) -> str:
    """Clean sequential white -> indigo/teal heatmap ramp."""
    t = max(0.0, min(1.0, val / max(vmax, 1e-8)))
    return _lerp_hex("#f8fafc", "#1d4ed8", t)


def build_discovery_probe_svg(
    summary: dict[str, Any],
    probe_a: dict[str, Any],
    probe_b: dict[str, Any],
    probe_c: dict[str, Any],
) -> str:
    """Render deterministic, publication-grade 3-panel pure-stdlib SVG from measured results."""
    C_BG = "#ffffff"
    C_CARD = "#f8fafc"
    C_BORDER = "#dbe3ee"
    C_GRID = "#e2e8f0"
    C_AXIS = "#94a3b8"
    C_INK = "#0f172a"
    C_MUTED = "#475569"
    C_SLATE = "#64748b"
    C_BLUE = "#2563eb"
    C_TEAL = "#0d9488"
    C_CORAL = "#e11d48"
    C_AMBER = "#d97706"
    C_EMERALD = "#059669"
    FONT_SANS = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
    FONT_MONO = "'SFMono-Regular', Menlo, Monaco, Consolas, monospace"

    W, H = 1480, 620
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="System-Atlas Discovery Probe: Quantum Numbers, Isotopes, and Backfire Transmutation">',
        "<defs>",
        "  <style>",
        f"    .title {{ font-family: {FONT_SANS}; font-size: 16.5px; font-weight: 700; fill: {C_INK}; }}",
        f"    .subtitle {{ font-family: {FONT_SANS}; font-size: 11.5px; font-weight: 400; fill: {C_MUTED}; }}",
        f"    .panel-title {{ font-family: {FONT_SANS}; font-size: 13px; font-weight: 700; fill: {C_INK}; }}",
        f"    .axis-label {{ font-family: {FONT_SANS}; font-size: 10px; font-weight: 600; fill: {C_MUTED}; }}",
        f"    .tick {{ font-family: {FONT_MONO}; font-size: 9.5px; fill: {C_SLATE}; }}",
        f"    .cell-val {{ font-family: {FONT_MONO}; font-size: 9.5px; font-weight: 700; }}",
        f"    .note {{ font-family: {FONT_SANS}; font-size: 9.8px; fill: {C_MUTED}; }}",
        f"    .badge {{ font-family: {FONT_MONO}; font-size: 9px; font-weight: 700; }}",
        "  </style>",
        "</defs>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{C_BG}" rx="10"/>',
    ]

    a1_mr = probe_a["a1_spectral_audit"]["M_rem"]
    a3_h = probe_a["a3_mendeleev_residual_subspace"]["heldout_all_208"]
    b2 = probe_b["b2_within_archetype_isotopes"]
    c1_cs = probe_c["c1_transmutation_matrix"]["cross_species_offdiag_law"]["backfire"]
    c2_op = probe_c["c2_trajectory_curl"]["operator_decomposition"]

    out.append(
        '<text x="26" y="32" class="title">Zero-GPU System-Atlas Discovery Probe — Conjugate Eigen-Pairs, '
        'Cross-Domain Isotopes &amp; Backfire Transmutation</text>'
    )
    out.append(
        f'<text x="26" y="50" class="subtitle">512 cases (384 Non-CS + 128 unseen OPTIMA SW/Grid) × '
        f'Qwen3-4B (L20) &amp; Granite-3.1-2B (L22) · M_rem cos={a1_mr["cross_species_frob_cos"]:.4f} · '
        f'P⊥(5D) r={a3_h["procrustes_corr"]:.3f} (p={a3_h["perm_5k_procrustes_p"]:.1e}) · '
        f'Verified Isotopes={b2["n_verified_isotopes"]} · J_curl cos={c2_op["J_curl_cross_species_frob_cos"]:.3f}</text>'
    )

    # =====================================================================
    # PANEL A (Left): 8x6 Quantum-Number Codebook Heatmap + Eigen-Pair Bars
    # =====================================================================
    px, py, pw, ph = 24, 68, 468, 526
    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{C_CARD}" stroke="{C_BORDER}" rx="8"/>')
    out.append(f'<text x="{px + 16}" y="{py + 25}" class="panel-title">A. 8×6 Conjugate Quantum-Number Codebook (tr_idx)</text>')
    a2_dec = probe_a["a2_quantum_codebook"]["zero_shot_decoding"]
    out.append(
        f'<text x="{px + 16}" y="{py + 42}" class="note">6D OPTIMA NC acc: '
        f'{a2_dec["consensus_6D_quantum_numbers"]["nearest_centroid_optima_acc"]*100:.1f}% vs 12D '
        f'{a2_dec["consensus_12D_full_quotient"]["nearest_centroid_optima_acc"]*100:.1f}% · '
        f'{probe_a["a2_quantum_codebook"]["unique_ternary_codes"]}/8 unique 95%-CI codes</text>'
    )

    # Heatmap grid: 8 rows x 6 cols
    hx0, hy0 = px + 112, py + 76
    cw, ch_cell = 52, 33
    cb_rows = probe_a["a2_quantum_codebook"]["rows"]
    sr_c = a1_mr["consensus"]["singular_values"][:6]

    for j in range(6):
        cx = hx0 + j * cw + cw * 0.5
        out.append(f'<text x="{cx:.1f}" y="{hy0 - 16}" text-anchor="middle" class="axis-label">u{j + 1}</text>')
        out.append(f'<text x="{cx:.1f}" y="{hy0 - 4}" text-anchor="middle" class="tick">s={sr_c[j]:.3f}</text>')

    for i, row in enumerate(cb_rows):
        ry = hy0 + i * ch_cell
        out.append(
            f'<text x="{hx0 - 8}" y="{ry + ch_cell * 0.62:.1f}" text-anchor="end" class="tick">'
            f'{escape(ARCH_LABELS_COMPACT[i])}</text>'
        )
        for j in range(6):
            val = float(row["mean_z"][j])
            tern = int(row["ternary_code"][j])
            fill = _div_color(val, vmax=2.0)
            txt_col = "#ffffff" if abs(val) > 1.15 else C_INK
            rx = hx0 + j * cw
            stroke_c = C_INK if tern != 0 else C_GRID
            sw = "1.2" if tern != 0 else "0.6"
            out.append(
                f'<rect x="{rx + 1.5:.1f}" y="{ry + 1.5:.1f}" width="{cw - 3:.1f}" height="{ch_cell - 3:.1f}" '
                f'fill="{fill}" stroke="{stroke_c}" stroke-width="{sw}" rx="3"/>'
            )
            sgn_tag = "+" if tern > 0 else ("-" if tern < 0 else "·")
            out.append(
                f'<text x="{rx + cw * 0.5:.1f}" y="{ry + ch_cell * 0.50:.1f}" text-anchor="middle" '
                f'class="cell-val" fill="{txt_col}">{val:+.2f}</text>'
            )
            out.append(
                f'<text x="{rx + cw * 0.5:.1f}" y="{ry + ch_cell * 0.84:.1f}" text-anchor="middle" '
                f'class="badge" fill="{txt_col}">[{sgn_tag}]</text>'
            )

    # Bottom mini-bar chart inside Panel A: M_rem top-6 Hungarian Q<->G |u_cos| & |v_cos|
    by0 = hy0 + 8 * ch_cell + 34
    out.append(
        f'<text x="{px + 16}" y="{by0 - 10}" class="axis-label">Top-6 Cross-Species Replication '
        f'(Hungarian |u_Q·u_G| &amp; |v_Q·v_G|, p={a1_mr["hungarian_top6"]["perm_5k_p"]:.1e})</text>'
    )
    bar_x0, bar_y0, bar_h = hx0, by0 + 4, 92
    for yt in (0.0, 0.5, 1.0):
        yy = bar_y0 + bar_h * (1.0 - yt)
        out.append(f'<line x1="{bar_x0}" y1="{yy:.1f}" x2="{bar_x0 + 6 * cw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-dasharray="2,2"/>')
        out.append(f'<text x="{bar_x0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yt:.1f}</text>')

    hun_pairs = a1_mr["hungarian_top6"]["pairs"]
    for idx_p, hp in enumerate(hun_pairs):
        bx = bar_x0 + idx_p * cw + 6
        hu = float(hp["abs_u_cos"]) * bar_h
        hv = float(hp["abs_v_cos"]) * bar_h
        out.append(f'<rect x="{bx:.1f}" y="{bar_y0 + bar_h - hu:.1f}" width="17" height="{hu:.1f}" fill="{C_BLUE}" rx="2"/>')
        out.append(f'<rect x="{bx + 19:.1f}" y="{bar_y0 + bar_h - hv:.1f}" width="17" height="{hv:.1f}" fill="{C_TEAL}" rx="2"/>')
        out.append(f'<text x="{bx + 18:.1f}" y="{bar_y0 + bar_h + 13}" text-anchor="middle" class="tick">m{hp["qwen_mode"]}↔{hp["granite_mode"]}</text>')
    # Legend for Panel A bars
    lx_a = bar_x0
    ly_a = bar_y0 + bar_h + 30
    out.append(f'<rect x="{lx_a}" y="{ly_a - 8}" width="10" height="8" fill="{C_BLUE}" rx="1"/>')
    out.append(f'<text x="{lx_a + 14}" y="{ly_a}" class="note">|⟨u_Q, u_G⟩| (crisis axis)</text>')
    out.append(f'<rect x="{lx_a + 150}" y="{ly_a - 8}" width="10" height="8" fill="{C_TEAL}" rx="1"/>')
    out.append(f'<text x="{lx_a + 164}" y="{ly_a}" class="note">|⟨v_Q, v_G⟩| (remedy axis)</text>')

    # =====================================================================
    # PANEL B (Center): Within-Archetype Isotope Audit & Top Isotope Scatter
    # =====================================================================
    bx, by, bw, bh = 508, 68, 468, 526
    out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="{C_CARD}" stroke="{C_BORDER}" rx="8"/>')
    out.append(f'<text x="{bx + 16}" y="{by + 25}" class="panel-title">B. Within-Archetype Isotope Audit (Qwen3 vs. Granite)</text>')
    out.append(
        f'<text x="{bx + 16}" y="{by + 42}" class="note">Full-64 cross-species ARI (bars) &amp; '
        f'zero-shot Non-CS→OPTIMA axis r (dots); green = Verified</text>'
    )

    # Top half: horizontal bar chart of ARI + OPTIMA r across A1..A8
    ax_b0, ax_b1 = bx + 112, bx + bw - 34
    ay_b0 = by + 66
    row_h = 25
    # Gridlines at 0.0, 0.25, 0.50, 0.75, 1.0
    for xv in (0.0, 0.25, 0.50, 0.75, 1.0):
        xx = ax_b0 + xv * (ax_b1 - ax_b0)
        out.append(f'<line x1="{xx:.1f}" y1="{ay_b0 - 4}" x2="{xx:.1f}" y2="{ay_b0 + 8 * row_h}" stroke="{C_GRID}" stroke-dasharray="2,2"/>')
        out.append(f'<text x="{xx:.1f}" y="{ay_b0 + 8 * row_h + 13}" text-anchor="middle" class="tick">{xv:.2f}</text>')

    iso_list = b2["per_archetype"]
    for i, item in enumerate(iso_list):
        ry = ay_b0 + i * row_h
        ari = max(0.0, float(item["full64_split"]["ari_qwen_granite"]))
        opt_r = max(0.0, float(item["noncs_to_optima_zeroshot"]["optima_16_axis_pearson_r"]))
        verdict = item["verdict"]
        col = C_EMERALD if verdict == "VERIFIED_ISOTOPE" else (C_AMBER if "PARTIAL" in verdict else C_AXIS)
        out.append(f'<text x="{ax_b0 - 8}" y="{ry + 14}" text-anchor="end" class="tick">{escape(ARCH_LABELS_COMPACT[i])}</text>')
        bw_val = ari * (ax_b1 - ax_b0)
        out.append(f'<rect x="{ax_b0:.1f}" y="{ry + 3}" width="{bw_val:.1f}" height="15" fill="{col}" opacity="0.85" rx="2"/>')
        # Zero-shot OPTIMA r diamond marker
        ox = ax_b0 + min(1.0, opt_r) * (ax_b1 - ax_b0)
        out.append(
            f'<polygon points="{ox:.1f},{ry + 4} {ox + 5:.1f},{ry + 10.5} {ox:.1f},{ry + 17} {ox - 5:.1f},{ry + 10.5}" '
            f'fill="{C_INK}" stroke="#ffffff" stroke-width="1"/>'
        )
        tag = "VERIFIED" if verdict == "VERIFIED_ISOTOPE" else ("PARTIAL" if "PARTIAL" in verdict else "NULL")
        out.append(
            f'<text x="{ax_b1 + 4}" y="{ry + 14}" class="badge" fill="{col}">{tag[:3]}</text>'
        )

    # Bottom half of Panel B: Scatter plot of #1 verified isotope (Qwen axis vs Granite axis)
    best_iso = max(
        iso_list,
        key=lambda x: (
            1 if x["verdict"] == "VERIFIED_ISOTOPE" else 0,
            float(x["noncs_to_optima_zeroshot"]["optima_16_axis_pearson_r"]),
            float(x["full64_split"]["ari_qwen_granite"]),
        ),
    )
    sx0, sy0, sw_box, sh_box = bx + 54, ay_b0 + 8 * row_h + 44, bw - 78, 178
    out.append(
        f'<text x="{bx + 16}" y="{sy0 - 12}" class="axis-label">Featured Isotope Geometry: {escape(best_iso["archetype"])} '
        f'(ARI={best_iso["full64_split"]["ari_qwen_granite"]:.3f}, OPT r={best_iso["noncs_to_optima_zeroshot"]["optima_16_axis_pearson_r"]:.3f})</text>'
    )
    out.append(f'<rect x="{sx0}" y="{sy0}" width="{sw_box}" height="{sh_box}" fill="#ffffff" stroke="{C_BORDER}" rx="4"/>')
    # Crosshairs at 0
    out.append(f'<line x1="{sx0 + sw_box * 0.5:.1f}" y1="{sy0}" x2="{sx0 + sw_box * 0.5:.1f}" y2="{sy0 + sh_box}" stroke="{C_GRID}" stroke-dasharray="3,3"/>')
    out.append(f'<line x1="{sx0}" y1="{sy0 + sh_box * 0.5:.1f}" x2="{sx0 + sw_box}" y2="{sy0 + sh_box * 0.5:.1f}" stroke="{C_GRID}" stroke-dasharray="3,3"/>')

    all_pts = best_iso["pole_plus_subsystems"] + best_iso["pole_minus_subsystems"]
    max_abs = max(
        0.5,
        max(max(abs(float(p["score_qwen"])), abs(float(p["score_granite"]))) for p in all_pts) * 1.12,
    )
    for pt in all_pts:
        px_pt = sx0 + (0.5 + 0.45 * float(pt["score_qwen"]) / max_abs) * sw_box
        py_pt = sy0 + (0.5 - 0.45 * float(pt["score_granite"]) / max_abs) * sh_box
        is_opt = bool(pt["is_optima"])
        pole_p = pt["pole_qwen"] == "+"
        fill_p = C_CORAL if pole_p else C_BLUE
        if is_opt:
            # Square for unseen OPTIMA engineering cases
            out.append(
                f'<rect x="{px_pt - 4.2:.1f}" y="{py_pt - 4.2:.1f}" width="8.4" height="8.4" '
                f'fill="{fill_p}" stroke="{C_INK}" stroke-width="1.2" rx="1"/>'
            )
        else:
            out.append(
                f'<circle cx="{px_pt:.1f}" cy="{py_pt:.1f}" r="3.6" fill="{fill_p}" opacity="0.78" stroke="#ffffff" stroke-width="0.6"/>'
            )

    out.append(f'<text x="{sx0 + sw_box * 0.5:.1f}" y="{sy0 + sh_box + 15}" text-anchor="middle" class="tick">Qwen3-4B Isotope Axis Projection</text>')
    out.append(
        f'<text x="{sx0 - 14}" y="{sy0 + sh_box * 0.5:.1f}" text-anchor="middle" class="tick" '
        f'transform="rotate(-90 {sx0 - 14} {sy0 + sh_box * 0.5:.1f})">Granite-3.1-2B Axis</text>'
    )
    out.append(
        f'<text x="{sx0 + 6}" y="{sy0 + 13}" class="note">○ Non-CS (48)   ■ Unseen OPTIMA (16)   '
        f'<tspan fill="{C_CORAL}">●</tspan> Pole+ / <tspan fill="{C_BLUE}">●</tspan> Pole−</text>'
    )

    # =====================================================================
    # PANEL C (Right): 8x8 Backfire Transmutation Matrix (Consensus Soft/Hard)
    # =====================================================================
    cx0_card, cy0_card, cw_card, ch_card = 992, 68, 464, 526
    out.append(f'<rect x="{cx0_card}" y="{cy0_card}" width="{cw_card}" height="{ch_card}" fill="{C_CARD}" stroke="{C_BORDER}" rx="8"/>')
    out.append(f'<text x="{cx0_card + 16}" y="{cy0_card + 25}" class="panel-title">C. Backfire Transmutation Matrix T_ij (All 512, Cons.)</text>')
    c1_tr_c = probe_c["c1_transmutation_matrix"]["noncs_to_optima_offdiag_transfer"]["consensus"]["backfire"]
    out.append(
        f'<text x="{cx0_card + 16}" y="{cy0_card + 42}" class="note">Off-diag Q↔G r={c1_cs["hard"]["pearson_r"]:.3f} '
        f'(soft {c1_cs["soft"]["pearson_r"]:.3f}, p={c1_cs["soft"]["mantel_10k_p"]:.1e}) · '
        f'NonCS→OPT soft r={c1_tr_c["soft"]["pearson_r"]:.3f}</text>'
    )

    T_mat = probe_c["c1_transmutation_matrix"]["matrices"]["consensus_hard_all512"]["backfire"]
    mx0, my0 = cx0_card + 98, cy0_card + 78
    mc = 42
    max_cell = max(0.25, max(max(row) for row in T_mat))

    for j in range(8):
        out.append(
            f'<text x="{mx0 + j * mc + mc * 0.5:.1f}" y="{my0 - 8}" text-anchor="middle" class="tick">A{j + 1}</text>'
        )
    out.append(
        f'<text x="{mx0 + 4 * mc:.1f}" y="{my0 - 22}" text-anchor="middle" class="axis-label">'
        f'Post-Backfire Target Element (j) · amber box = diagonal retention</text>'
    )

    for i in range(8):
        ry = my0 + i * mc
        out.append(f'<text x="{mx0 - 7}" y="{ry + mc * 0.60:.1f}" text-anchor="end" class="tick">{escape(ARCH_LABELS_COMPACT[i])}</text>')
        for j in range(8):
            val = float(T_mat[i][j])
            rx = mx0 + j * mc
            fill = _seq_color(val, vmax=max_cell)
            txt_c = "#ffffff" if val > 0.55 * max_cell else C_INK
            stroke_c = C_AMBER if (i == j) else C_GRID
            sw = "1.5" if (i == j) else "0.6"
            out.append(
                f'<rect x="{rx + 1:.1f}" y="{ry + 1:.1f}" width="{mc - 2:.1f}" height="{mc - 2:.1f}" '
                f'fill="{fill}" stroke="{stroke_c}" stroke-width="{sw}" rx="3"/>'
            )
            out.append(
                f'<text x="{rx + mc * 0.5:.1f}" y="{ry + mc * 0.60:.1f}" text-anchor="middle" '
                f'class="cell-val" fill="{txt_c}">{val * 100:.0f}%</text>'
            )

    # Top replicated off-diagonal pathways box below Panel C heatmap
    py_box = my0 + 8 * mc + 14
    out.append(f'<text x="{cx0_card + 16}" y="{py_box + 8}" class="axis-label">Top Replicated Cross-Domain Backfire Pathways (Non-CS &amp; OPTIMA):</text>')
    top_pw = probe_c["c1_transmutation_matrix"]["top_replicated_backfire_pathways"][:4]
    for idx_pw, pw_item in enumerate(top_pw):
        yy = py_box + 26 + idx_pw * 19
        out.append(
            f'<text x="{cx0_card + 18}" y="{yy}" class="tick">'
            f'{idx_pw + 1}. {escape(pw_item["label"])} · All={pw_item["T_hard_all_cons"]*100:.1f}% '
            f'(NonCS={pw_item["T_hard_noncs_cons"]*100:.1f}%, OPT={pw_item["T_hard_optima_cons"]*100:.1f}%, '
            f'Q={pw_item["T_hard_all_qwen"]*100:.0f}%/G={pw_item["T_hard_all_granite"]*100:.0f}%)</text>'
        )

    out.append("</svg>")
    svg_text = "\n".join(out) + "\n"
    # Validate well-formed XML deterministically
    ET.fromstring(svg_text)
    return svg_text


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------


def run_system_atlas_discovery_probe(
    cfg: dict[str, Any],
    *,
    out_dir: Path | None = None,
    seed: int = 42,
    n_perm_a: int = 5000,
    n_perm_b: int = 5000,
    n_perm_c_mantel: int = 10000,
    n_perm_c_curl: int = 5000,
) -> dict[str, Any]:
    """Execute complete zero-PyTorch System-Atlas Discovery Probe (< 30 s, <= 2.5 GB RSS)."""
    torch_preloaded = "torch" in sys.modules
    t0 = time.monotonic()

    v1_out = Path(cfg["out"])
    probe_out = Path(out_dir) if out_dir is not None else PROBE_OUT_DIR
    probe_out.mkdir(parents=True, exist_ok=True)
    v1_1_manifest = probe_out / "archive_system_atlas_v1_1.sha256"

    # 0. Snapshot (if absent) & verify all 11/11 SHA-256 manifests BEFORE writing probe outputs
    archives_before = verify_all_11_archives(v1_1_manifest=v1_1_manifest)
    if not archives_before["all_intact"]:
        raise RuntimeError(f"11-archive integrity check failed before run: {archives_before}")

    mem_path = probe_out / "memory_discovery_probe.json"
    with PhaseMemoryProfiler(mem_path, limit_bytes=int(2.5e9)):
        cases, parkinsons_a, _menus = load_saved_corpus(cfg)

        qa_keys = (
            "tr_idx", "va_idx", "opt_idx", "mu_a", "mu_b", "W_a", "W_b",
            "q_crisis_qwen", "q_crisis_granite", "q_crisis_consensus",
            "q_steps_qwen", "q_steps_granite",
            "q_post_qwen", "q_post_granite",
            "x_crisis_clean_qwen", "x_crisis_clean_granite",
            "x_post_clean_qwen", "x_post_clean_granite",
            "x_pa_post_clean_qwen", "x_pa_post_clean_granite",
            "priv_crisis_qwen", "priv_crisis_granite",
            "priv_post_qwen", "priv_post_granite",
            "ising_J_qwen", "ising_J_granite",
            "ising_comm_qwen", "ising_comm_granite",
            "ising_mod_case_qwen", "ising_mod_case_granite",
            "bsf_r_all_steps_qwen", "bsf_r_all_steps_granite",
        )
        with np.load(v1_out / "quotient_atlas_arrays.npz") as zf:
            qa = {k: zf[k] for k in qa_keys}

        st_keys = ("H_sents", "H_rem", "H_pa", "tok_entropy_case", "tok_entropy_rem")
        with np.load(v1_out / "activations_qwen" / "atlas_states.npz") as zf:
            st_q = {k: zf[k] for k in st_keys}
        with np.load(v1_out / "activations_granite" / "atlas_states.npz") as zf:
            st_g = {k: zf[k] for k in st_keys}

        tr_idx = qa["tr_idx"]
        va_idx = qa["va_idx"]
        opt_idx = qa["opt_idx"]

        # Reconstruct exact locked v1.1 varnish-cleaned representations (strictly on tr_idx, 0 labels)
        sys_fit = fit_v1_1_counter_torque_system(
            cases,
            st_q,
            st_g,
            qa,
            tr_idx,
            train_domains=DISCOVERY_DOMAINS,
            n_bootstrap=20,
            seed=seed,
        )
        pa_coords = transform_parkinsons_a_with_locked_system(sys_fit, parkinsons_a, st_q, st_g, qa)

        # Execute Probes A, B, and C
        probe_a = run_probe_a_eigenpairs(
            cases, sys_fit, tr_idx, va_idx, opt_idx, n_perm=n_perm_a, seed=seed
        )
        probe_b = run_probe_b_isotopes(
            cases, sys_fit, n_perm=n_perm_b, seed=seed
        )
        probe_c = run_probe_c_transmutation_and_curl(
            cases,
            parkinsons_a,
            qa,
            sys_fit,
            pa_coords,
            tr_idx,
            va_idx,
            opt_idx,
            n_perm_mantel=n_perm_c_mantel,
            n_perm_curl=n_perm_c_curl,
            seed=seed,
        )

        campaign_decision = score_campaign_recommendations(probe_a, probe_b, probe_c)

        # Save detailed per-probe JSON artifacts
        save_json(probe_out / "eigenpairs_quantum_numbers.json", probe_a)
        save_json(probe_out / "isotopes_audit.json", probe_b)
        save_json(probe_out / "transmutation_matrix.json", probe_c)

    mem_stats = read_json(mem_path)
    elapsed_total = round(time.monotonic() - t0, 3)

    # Re-verify all 11/11 SHA-256 manifests AFTER writing probe outputs
    archives_after = verify_all_11_archives(v1_1_manifest=v1_1_manifest)
    if not archives_after["all_intact"]:
        raise RuntimeError(f"11-archive integrity check failed after run: {archives_after}")

    summary = {
        "version": "system_atlas_discovery_probe_v1",
        "seed": int(seed),
        "elapsed_seconds": elapsed_total,
        "within_30s_budget": bool(elapsed_total < 30.0),
        "zero_torch_loaded": bool("torch" not in sys.modules),
        "memory": mem_stats,
        "within_2p5gb_rss_budget": bool(mem_stats["peak_rss_gb"] <= 2.5),
        "archives_11": archives_after,
        "v1_1_reconstruction_diagnostics": {
            "leace_max_cov_residual_shift_qwen": sys_fit["diagnostics"]["leace_max_cov_residual_shift_qwen"],
            "leace_max_cov_residual_shift_granite": sys_fit["diagnostics"]["leace_max_cov_residual_shift_granite"],
            "bilinear_M_rem_cross_species_frob_cosine": sys_fit["diagnostics"]["bilinear_M_rem_cross_species_frob_cosine"],
        },
        "headline_metrics": {
            "probe_a": {
                "M_rem_eff_rank_cons": probe_a["a1_spectral_audit"]["M_rem"]["consensus"]["effective_rank"],
                "M_rem_frob_cos_QG": probe_a["a1_spectral_audit"]["M_rem"]["cross_species_frob_cos"],
                "M_rem_hungarian_top6_sum": probe_a["a1_spectral_audit"]["M_rem"]["hungarian_top6"]["sum_uv_product"],
                "M_rem_hungarian_top6_p": probe_a["a1_spectral_audit"]["M_rem"]["hungarian_top6"]["perm_5k_p"],
                "M_post_skew_frac_cons": probe_a["a1_spectral_audit"]["M_post"]["sym_vs_skew"]["skew_norm_frac_consensus"],
                "M_post_S_sym_QG_cos": probe_a["a1_spectral_audit"]["M_post"]["sym_vs_skew"]["S_sym_cross_species_frob_cos"],
                "M_post_S_sym_QG_p": probe_a["a1_spectral_audit"]["M_post"]["sym_vs_skew"]["S_sym_cross_species_p"],
                "M_post_A_skew_QG_cos": probe_a["a1_spectral_audit"]["M_post"]["sym_vs_skew"]["A_skew_cross_species_frob_cos"],
                "M_post_A_skew_QG_p": probe_a["a1_spectral_audit"]["M_post"]["sym_vs_skew"]["A_skew_cross_species_p"],
                "codebook_unique_ternary_codes": probe_a["a2_quantum_codebook"]["unique_ternary_codes"],
                "quantum_6D_optima_nc_acc": probe_a["a2_quantum_codebook"]["zero_shot_decoding"]["consensus_6D_quantum_numbers"]["nearest_centroid_optima_acc"],
                "full_12D_optima_nc_acc": probe_a["a2_quantum_codebook"]["zero_shot_decoding"]["consensus_12D_full_quotient"]["nearest_centroid_optima_acc"],
                "P_perp_5D_heldout208_mean_cc": probe_a["a3_mendeleev_residual_subspace"]["heldout_all_208"]["mean_canonical_corr"],
                "P_perp_5D_heldout208_procrustes_r": probe_a["a3_mendeleev_residual_subspace"]["heldout_all_208"]["procrustes_corr"],
                "P_perp_5D_heldout208_p": probe_a["a3_mendeleev_residual_subspace"]["heldout_all_208"]["perm_5k_procrustes_p"],
                "P_perp_5D_optima128_procrustes_r": probe_a["a3_mendeleev_residual_subspace"]["heldout_optima_128"]["procrustes_corr"],
                "P_perp_5D_optima128_p": probe_a["a3_mendeleev_residual_subspace"]["heldout_optima_128"]["perm_5k_procrustes_p"],
            },
            "probe_b": {
                "K8_ari_QG": probe_b["b1_global_overclustering_sweep"][0]["cross_species_ari_sph_kmeans"],
                "K12_ari_QG": next(r["cross_species_ari_sph_kmeans"] for r in probe_b["b1_global_overclustering_sweep"] if r["K_clus"] == 12),
                "K16_ari_QG": probe_b["b1_global_overclustering_sweep"][-1]["cross_species_ari_sph_kmeans"],
                "n_verified_isotopes": probe_b["b2_within_archetype_isotopes"]["n_verified_isotopes"],
                "verified_isotopes": probe_b["b2_within_archetype_isotopes"]["verified_isotopes"],
                "candidate_partial": probe_b["b2_within_archetype_isotopes"]["candidate_partial"],
            },
            "probe_c": {
                "backfire_offdiag_QG_hard_r": probe_c["c1_transmutation_matrix"]["cross_species_offdiag_law"]["backfire"]["hard"]["pearson_r"],
                "backfire_offdiag_QG_hard_p": probe_c["c1_transmutation_matrix"]["cross_species_offdiag_law"]["backfire"]["hard"]["mantel_10k_p"],
                "backfire_offdiag_QG_soft_r": probe_c["c1_transmutation_matrix"]["cross_species_offdiag_law"]["backfire"]["soft"]["pearson_r"],
                "backfire_offdiag_QG_soft_p": probe_c["c1_transmutation_matrix"]["cross_species_offdiag_law"]["backfire"]["soft"]["mantel_10k_p"],
                "backfire_NonCS_to_OPT_cons_hard_r": probe_c["c1_transmutation_matrix"]["noncs_to_optima_offdiag_transfer"]["consensus"]["backfire"]["hard"]["pearson_r"],
                "backfire_NonCS_to_OPT_cons_soft_r": probe_c["c1_transmutation_matrix"]["noncs_to_optima_offdiag_transfer"]["consensus"]["backfire"]["soft"]["pearson_r"],
                "backfire_NonCS_to_OPT_cons_soft_p": probe_c["c1_transmutation_matrix"]["noncs_to_optima_offdiag_transfer"]["consensus"]["backfire"]["soft"]["mantel_10k_p"],
                "parkinsons_a_pol_vs_pln_rho_p_cons": probe_c["c1_transmutation_matrix"]["per_model_radial_and_neutrality"]["consensus"]["paired_wilcoxon_tests"]["pa64_polished_vs_plain_rho_p"],
                "parkinsons_a_pol_vs_pln_cos_p_cons": probe_c["c1_transmutation_matrix"]["per_model_radial_and_neutrality"]["consensus"]["paired_wilcoxon_tests"]["pa64_polished_vs_plain_cos_p"],
                "s2_s4_curl_norm_frac_QG": [
                    probe_c["c2_trajectory_curl"]["operator_decomposition"]["qwen_curl_norm_frac"],
                    probe_c["c2_trajectory_curl"]["operator_decomposition"]["granite_curl_norm_frac"],
                ],
                "s2_s4_J_curl_QG_frob_cos": probe_c["c2_trajectory_curl"]["operator_decomposition"]["J_curl_cross_species_frob_cos"],
                "s2_s4_J_curl_QG_p": probe_c["c2_trajectory_curl"]["operator_decomposition"]["J_curl_cross_species_p"],
                "s2_s4_turn_deg_profile_QG_r": probe_c["c2_trajectory_curl"]["cross_species_element_profile_r"]["turn_deg_r"],
            },
        },
        "campaign_decision": campaign_decision,
    }
    save_json(probe_out / "discovery_probe_summary.json", summary)

    # Render deterministic pure-stdlib SVG figure directly from measured payloads
    svg_text = build_discovery_probe_svg(summary, probe_a, probe_b, probe_c)
    svg_path = probe_out / "fig_discovery_probe.svg"
    svg_tmp = svg_path.with_suffix(".svg.tmp")
    svg_tmp.write_text(svg_text, encoding="utf-8")
    svg_tmp.replace(svg_path)

    if not torch_preloaded:
        assert "torch" not in sys.modules, "PyTorch leaked into discovery_probe during execution!"
    return summary
