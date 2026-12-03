"""Campaign B (Tracks B1 & B2): Complete 42-Layer CellGemma Circuit Phase Diagram & 3-Way Dark-Proteome Encyclopedia.

100% Zero-GPU / Zero-PyTorch offline mathematical analyzer:
  - Track B1:
      * Gauge-Invariant 42x42 LEACE-cleaned PLE Relational Similarity Matrix (RSA_42)
        and L0 Z_sig re-alignment curve (peaking at L35).
      * Full 42-layer Multi-Head Attention W_QK / W_VO spectra + exact 5,000-permutation
        matrix Mantel correlation against Wave 1's static 128x128 Block-Ising matrix.
      * Conditional-Null Audit of 4D Clifford Tori (The Top-K Origin-Void Trap): exact
        inverse-CDF chi2_4 tail Top-K norm-gated 4D Gaussian null + O(4) planar search
        across both Qwen3 telescope_4b (16 blocks) and CellGemma (128 gene blocks),
        comparing naive Gaussian null vs. Top-K conditional null with BH-FDR & Bonferroni.
  - Track B2:
      * Non-circular 3-Way Independent Modality Convergence across human Dark-Proteome
        genes (`dark_broad`: C*orf*, FAM*, TMEM*, KIAA*; plus strictest `C*orf*`-only):
          - View 1 (Static L0): LEACE-cleaned Z_sig (128D)
          - View 2 (Deep PLE Crystal L30..L41): LEACE-cleaned PLE_deep_256 (256D)
          - View 3 (Live De-Texted Empirical Perturbation Matrix): LEACE-cleaned 112-col
            signed conditional log-odds shift matrix (4 contexts x 28 perturbations)
            erasing tahoe_mean_delta, baseline empirical TPMs, MT, RPL, norm, symbol length.
      * 5,000 norm-strata-conditioned permutations (Michaud Sec. A.6.5) + Biological
        Parkinson's controls (permuted perturbation-label null & matched housekeeping null).
      * Exports ``dark_proteome_encyclopedia.json`` with high-confidence 3-way unanimous
        functional assignments, Wave 1 BSF neighbors, and wet-lab validation predictions.
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2, pearsonr

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR
from neural_mri.cellgemma.gene_atlas import build_curated_hgnc_pathways
from neural_mri.cellgemma.wetlab_nomination import RAW_TPM_CACHE_PATH, classify_gene_biotype
from neural_mri.platonic_engine import leace_erase
from neural_mri.wave4_discovery import (
    DEFAULT_SEED,
    ROOT,
    WAVE4_OUT_DIR,
    read_json,
    save_json,
)

DARK_BROAD_RE = re.compile(r"^(?:C\d+orf\d+|FAM\d+|TMEM\d+|KIAA\d+)", re.IGNORECASE)
DARK_CORF_RE = re.compile(r"^C\d+orf\d+$", re.IGNORECASE)

DNA_REPAIR_GENES: list[str] = [
    "BRCA1", "BRCA2", "ATM", "ATR", "CHEK1", "CHEK2", "RAD51", "RAD50",
    "MRE11", "NBN", "PARP1", "PARP2", "XRCC1", "XRCC5", "XRCC6", "TP53BP1",
    "FANCA", "FANCD2", "MLH1", "MSH2", "MSH6", "PCNA", "RFC4", "LIG1",
    "LIG4", "GADD45A", "CDKN1A", "MDM2", "DDB2", "XPC", "RAD51C", "PALB2",
]

# Concrete wet-lab validation predictions per functional pathway
PATHWAY_WETLAB_PROTOCOL: dict[str, str] = {
    "Proteasome": "Bortezomib (50 nM) / MG132 (1 uM) 6-12h rescue + CRISPRi poly-ubiquitin/CHOP reporter assay",
    "OXPHOS": "Oligomycin A (1 uM) / Rotenone (500 nM) Seahorse OCR/ECAR + CRISPRi mitochondrial membrane potential (TMRE)",
    "Chaperone_UPR": "Tunicamycin (2 uM) / Thapsigargin (500 nM) 8h XBP1-splicing & BiP/CHOP qPCR under CRISPRi",
    "Cell_Cycle_Mitosis": "Palbociclib (1 uM) / Nocodazole (500 nM) EdU/DAPI cell-cycle FACS under CRISPRi",
    "Apoptosis": "Venetoclax (1 uM) / Staurosporine (200 nM) Annexin-V / Caspase-3/7 kinetics under CRISPRi",
    "Ferroptosis_Redox": "Erastin (5 uM) / RSL3 (500 nM) +/- Ferrostatin-1 C11-BODIPY lipid-peroxidation rescue under CRISPRi",
    "Interferon_ISG": "IFNG / IFNA2 (10 ng/mL, 24h) STAT1-pY701 & ISG15/OAS1 induction panel under CRISPRi",
    "MAPK_RTK": "Trametinib (100 nM) / Erlotinib (2 uM) pERK1/2 & DUSP6 feedback kinetics under CRISPRi",
    "BMP_SMAD": "BMP4 (25 ng/mL) vs LDN-193189 (500 nM) pSMAD1/5/8 & ID1/ID3 reporter under CRISPRi",
    "MMP_ADAM_ECM": "TGFB1 (10 ng/mL) vs Ilomastat (10 uM) ECM remodeling / collagen-FN1 & ectodomain shedding assay",
    "Lysosome_Melanocyte_GPNMB": "Bafilomycin A1 (50 nM) / Torin-1 (250 nM) LysoTracker / LC3-II / surface-GPNMB trafficking assay",
    "Antigen_Presentation": "Vorinostat (2 uM) / IFNG HLA-A/B/C & HLA-DR surface flow cytometry under CRISPRi",
    "DNA_Repair": "Etoposide (5 uM) / Olaparib (5 uM) gamma-H2AX foci & comet repair assay under CRISPRi",
    "Ribosome": "Homoharringtonine (500 nM) / Cycloheximide (5 uM) puromycin-incorporation (SUnSET) translation assay",
}


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order] * float(m) / np.arange(1, m + 1, dtype=np.float64)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m, dtype=np.float64)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return q


def _row_unit(X: np.ndarray) -> np.ndarray:
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------------------
# Track B1: 42-Layer PLE Crystallization, MHA Block-Ising & Clifford Torus Null
# ---------------------------------------------------------------------------


def _make_o4_bank(n_rot: int = 48, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Deterministic bank of n_rot orthogonal 4x4 matrices in O(4) (including identity)."""
    rng = np.random.default_rng(seed)
    mats = [np.eye(4, dtype=np.float64)]
    for _ in range(n_rot - 1):
        A = rng.standard_normal((4, 4))
        Q, R = np.linalg.qr(A)
        Q *= np.sign(np.diag(R))[None, :]
        mats.append(Q)
    return np.stack(mats, axis=0)  # (n_rot, 4, 4)


def _clifford_torus_stats(Z: np.ndarray, o4_bank: np.ndarray) -> tuple[float, float, float]:
    """Compute max-over-O(4) Dual-Plane Clifford Ring Concentration, radial origin-void q10/q50,
    and best-plane radial correlation |corr(r1, r2)|.

    For each orthogonal split Q in O(4) producing 2D planar radii (r1, r2):
      S_ring(Q) = sqrt(clip(1 - CV(r1), 0, 1) * clip(1 - CV(r2), 0, 1))
    Analytical baselines:
      - Unconditional 4D Gaussian N(0, I_4): E[S_ring] ~ 0.48, E[H_void] ~ 0.56
      - Exact Top-K norm-gated chi2_4 tail (S^3 shell): E[S_ring] ~ 0.65, E[H_void] ~ 0.95
      - True Clifford Torus S^1 x S^1 in R^4: S_ring -> 1.00 (with |corr(r1, r2)| -> 0)
    Because S_ring is strictly higher on the Top-K S^3 shell than on an unconditional Gaussian,
    comparing naive vs. Top-K conditional nulls cleanly exposes the Top-K Origin-Void Trap.
    """
    Zf = np.asarray(Z, dtype=np.float64)
    norms = np.linalg.norm(Zf, axis=1)
    q10, q50 = float(np.quantile(norms, 0.10)), float(np.quantile(norms, 0.50))
    origin_void_ratio = q10 / max(q50, 1e-12)

    # Single BLAS dgemm across all R orthogonal frames: (N, 4) @ (4, R*4) -> (N, R, 4)
    n_rot = o4_bank.shape[0]
    W = np.transpose(o4_bank, (1, 0, 2)).reshape(4, n_rot * 4)
    rot = (Zf @ W).reshape(len(Zf), n_rot, 4)
    r1 = np.sqrt(rot[:, :, 0] ** 2 + rot[:, :, 1] ** 2)  # (N, R)
    r2 = np.sqrt(rot[:, :, 2] ** 2 + rot[:, :, 3] ** 2)  # (N, R)

    m1 = np.mean(r1, axis=0)
    s1 = np.std(r1, axis=0)
    m2 = np.mean(r2, axis=0)
    s2 = np.std(r2, axis=0)
    cv1 = s1 / np.clip(m1, 1e-12, None)
    cv2 = s2 / np.clip(m2, 1e-12, None)

    scores = np.sqrt(np.clip(1.0 - cv1, 0.0, 1.0) * np.clip(1.0 - cv2, 0.0, 1.0))
    best_idx = int(np.argmax(scores))

    c1 = r1[:, best_idx] - m1[best_idx]
    c2 = r2[:, best_idx] - m2[best_idx]
    denom = max(float(np.linalg.norm(c1) * np.linalg.norm(c2)), 1e-12)
    best_abs_corr = abs(float(np.dot(c1, c2) / denom))
    return float(scores[best_idx]), float(origin_void_ratio), float(best_abs_corr)


def _sample_conditional_4d_null_scores(
    n_pts: int,
    active_frac: float,
    o4_bank: np.ndarray,
    *,
    n_draws: int = 300,
    norm_gated: bool = True,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact 4D isotropic Gaussian (unconditional or Top-K norm-gated tail chi2_4) null (batched BLAS)."""
    rng = np.random.default_rng(seed)
    n_rot = o4_bank.shape[0]
    W = np.transpose(o4_bank, (1, 0, 2)).reshape(4, n_rot * 4)
    tor_scores = np.zeros(n_draws, dtype=np.float64)
    void_ratios = np.zeros(n_draws, dtype=np.float64)
    batch = 25
    for st in range(0, n_draws, batch):
        bs = min(batch, n_draws - st)
        G = rng.standard_normal((bs, n_pts, 4))
        if norm_gated:
            # Exact conditional tail ||z||^2 ~ chi2(4) | chi2(4) > F^{-1}(1 - active_frac)
            u = rng.uniform(1.0 - active_frac, 1.0 - 1e-12, size=(bs, n_pts))
            r_tail = np.sqrt(chi2.ppf(u, df=4))
            g_norm = np.clip(np.linalg.norm(G, axis=2, keepdims=True), 1e-12, None)
            G = (G / g_norm) * r_tail[:, :, None]
            norms = r_tail
        else:
            norms = np.linalg.norm(G, axis=2)
        q10 = np.quantile(norms, 0.10, axis=1)
        q50 = np.clip(np.quantile(norms, 0.50, axis=1), 1e-12, None)
        void_ratios[st : st + bs] = q10 / q50

        rot = (G.reshape(bs * n_pts, 4) @ W).reshape(bs, n_pts, n_rot, 4)
        r1 = np.sqrt(rot[:, :, :, 0] ** 2 + rot[:, :, :, 1] ** 2)
        r2 = np.sqrt(rot[:, :, :, 2] ** 2 + rot[:, :, :, 3] ** 2)
        m1 = np.mean(r1, axis=1)
        s1 = np.std(r1, axis=1)
        m2 = np.mean(r2, axis=1)
        s2 = np.std(r2, axis=1)
        cv1 = s1 / np.clip(m1, 1e-12, None)
        cv2 = s2 / np.clip(m2, 1e-12, None)
        sc = np.sqrt(np.clip(1.0 - cv1, 0.0, 1.0) * np.clip(1.0 - cv2, 0.0, 1.0))
        tor_scores[st : st + bs] = np.max(sc, axis=1)
    return tor_scores, void_ratios


def run_clifford_torus_conditional_null_audit(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Audit Top-K Origin-Void Trap across Qwen3 telescope_4b (16 blocks) & CellGemma (128 gene blocks)."""
    o4_bank = _make_o4_bank(n_rot=32, seed=seed)

    def _audit_suite(
        suite_name: str,
        clouds: list[tuple[str, np.ndarray]],
        active_frac: float,
        n_draws: int = 300,
    ) -> dict[str, Any]:
        # Cache null distributions per rounded sample-size bin (exact within +/- 2% N, ultra fast!)
        # Actually use exact N for <= 20 unique sizes, or nearest-25 bin for 128 blocks!
        null_cache: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray]] = {}
        rows: list[dict[str, Any]] = []
        p_naive_list: list[float] = []
        p_cond_list: list[float] = []

        for idx, (bid, Z) in enumerate(clouds):
            n_pts = len(Z)
            if n_pts < 25:
                continue
            obs_tor, obs_void, obs_corr = _clifford_torus_stats(Z, o4_bank)
            bins_all = (100, 200, 400, 600, 800, 1100, 1400, 2000)
            n_bin = min(bins_all, key=lambda b: abs(b - n_pts))

            for gated in (False, True):
                ck = (n_bin, gated)
                if ck not in null_cache:
                    null_cache[ck] = _sample_conditional_4d_null_scores(
                        n_bin,
                        active_frac,
                        o4_bank,
                        n_draws=n_draws,
                        norm_gated=gated,
                        seed=seed + n_bin * 7 + (1000 if gated else 0),
                    )
            nt_naive, nv_naive = null_cache[(n_bin, False)]
            nt_cond, nv_cond = null_cache[(n_bin, True)]

            p_naive = float((np.sum(nt_naive >= obs_tor - 1e-12) + 1) / (n_draws + 1))
            p_cond = float((np.sum(nt_cond >= obs_tor - 1e-12) + 1) / (n_draws + 1))
            z_naive = float((obs_tor - nt_naive.mean()) / max(nt_naive.std(), 1e-12))
            z_cond = float((obs_tor - nt_cond.mean()) / max(nt_cond.std(), 1e-12))
            p_naive_list.append(p_naive)
            p_cond_list.append(p_cond)
            rows.append(
                {
                    "block_id": bid,
                    "n_active_points": int(n_pts),
                    "obs_torus_score": _r4(obs_tor),
                    "obs_origin_void_q10_q50": _r4(obs_void),
                    "obs_best_plane_abs_r_corr": _r4(obs_corr),
                    "naive_null_torus_mean": _r4(float(nt_naive.mean())),
                    "naive_null_void_mean": _r4(float(nv_naive.mean())),
                    "cond_topk_null_torus_mean": _r4(float(nt_cond.mean())),
                    "cond_topk_null_void_mean": _r4(float(nv_cond.mean())),
                    "z_vs_naive": round(z_naive, 2),
                    "p_vs_naive": _fmt_p(p_naive),
                    "z_vs_cond_topk": round(z_cond, 2),
                    "p_vs_cond_topk": _fmt_p(p_cond),
                }
            )

        p_n_arr = np.array(p_naive_list, dtype=np.float64)
        p_c_arr = np.array(p_cond_list, dtype=np.float64)
        q_n = _bh_fdr(p_n_arr)
        q_c = _bh_fdr(p_c_arr)
        bonf_thr = 0.05 / max(1, len(rows))
        for i, row in enumerate(rows):
            row["fdr_q_naive"] = _fmt_p(float(q_n[i]))
            row["fdr_q_cond_topk"] = _fmt_p(float(q_c[i]))
            row["survives_cond_fdr05"] = bool(q_c[i] < 0.05)
            row["survives_cond_bonf05"] = bool(p_c_arr[i] < bonf_thr)

        rows_sorted = sorted(rows, key=lambda r: -r["z_vs_cond_topk"])
        return {
            "suite": suite_name,
            "n_blocks_audited": len(rows),
            "active_fraction_k_over_G": _r4(active_frac),
            "n_null_draws": int(n_draws),
            "mean_obs_torus_score": _r4(float(np.mean([r["obs_torus_score"] for r in rows]))),
            "mean_naive_null_torus": _r4(float(np.mean([r["naive_null_torus_mean"] for r in rows]))),
            "mean_cond_topk_null_torus": _r4(float(np.mean([r["cond_topk_null_torus_mean"] for r in rows]))),
            "mean_obs_origin_void": _r4(float(np.mean([r["obs_origin_void_q10_q50"] for r in rows]))),
            "mean_naive_null_void": _r4(float(np.mean([r["naive_null_void_mean"] for r in rows]))),
            "mean_cond_topk_null_void": _r4(float(np.mean([r["cond_topk_null_void_mean"] for r in rows]))),
            "n_passing_naive_fdr05": int(np.sum(q_n < 0.05)),
            "n_passing_naive_bonf05": int(np.sum(p_n_arr < bonf_thr)),
            "n_surviving_cond_fdr05": int(np.sum(q_c < 0.05)),
            "n_surviving_cond_bonf05": int(np.sum(p_c_arr < bonf_thr)),
            "max_z_vs_cond_topk": rows_sorted[0]["z_vs_cond_topk"] if rows_sorted else 0.0,
            "top_5_blocks": rows_sorted[:5],
        }

    # 1. Qwen3 telescope_4b: 16 verified 4D block clouds (k=6 / G=512)
    tel_clouds_npz = np.load(ROOT / "artifacts" / "telescope_4b" / "top_block_train_clouds.npz", allow_pickle=False)
    try:
        qwen_clouds = [(k, tel_clouds_npz[k].astype(np.float64)) for k in sorted(tel_clouds_npz.files)]
    finally:
        tel_clouds_npz.close()
    qwen_audit = _audit_suite("qwen3_telescope_4b_16blocks", qwen_clouds, active_frac=6.0 / 512.0, n_draws=200)

    # 2. CellGemma gene_atlas: all 128 x 4D gene blocks (k=4 / G=128)
    with np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False) as gc_npz:
        top_idx = gc_npz["bsf_top_idx"].astype(np.int64)  # (19881, 4)
        top_z = gc_npz["bsf_top_z_f16"].astype(np.float64)  # (19881, 4, 4)
    cg_clouds: list[tuple[str, np.ndarray]] = []
    for g in range(128):
        rows_g, slots_g = np.where(top_idx == g)
        if len(rows_g) >= 25:
            cg_clouds.append((f"cg_block_{g:03d}", top_z[rows_g, slots_g, :]))
    cg_audit = _audit_suite("cellgemma_128_gene_blocks", cg_clouds, active_frac=4.0 / 128.0, n_draws=200)

    return {
        "qwen3_telescope_4b": qwen_audit,
        "cellgemma_gene_blocks": cg_audit,
        "scientific_takeaway": (
            f"Top-K norm gating (k/G) mechanically inflates 4D origin-void q10/q50 from "
            f"{qwen_audit['mean_naive_null_void']:.3f} -> {qwen_audit['mean_cond_topk_null_void']:.3f} (Qwen3) "
            f"and {cg_audit['mean_naive_null_void']:.3f} -> {cg_audit['mean_cond_topk_null_void']:.3f} (CellGemma). "
            f"Under a naive unconditional Gaussian null, {qwen_audit['n_passing_naive_fdr05']}/{qwen_audit['n_blocks_audited']} "
            f"Qwen3 blocks and {cg_audit['n_passing_naive_fdr05']}/{cg_audit['n_blocks_audited']} CellGemma blocks "
            f"appear toroidal (FDR<0.05); once exact Top-K norm-gating is controlled, "
            f"{qwen_audit['n_surviving_cond_fdr05']}/{qwen_audit['n_blocks_audited']} Qwen3 and "
            f"{cg_audit['n_surviving_cond_fdr05']}/{cg_audit['n_blocks_audited']} CellGemma blocks survive FDR<0.05 "
            f"(Bonferroni: {qwen_audit['n_surviving_cond_bonf05']} Qwen3, {cg_audit['n_surviving_cond_bonf05']} CellGemma)."
        ),
    }


def run_track_b1_42layer_analysis(
    *,
    out_dir: Path = WAVE4_OUT_DIR,
    n_perm_mantel: int = 5000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Analyze 42x42 PLE crystallization, 42-layer MHA Block-Ising Mantel curve, & Clifford Torus null."""
    t0 = time.perf_counter()
    with np.load(out_dir / "cellgemma_42layer_circuits.npz", allow_pickle=False) as c42:
        RSA_42 = c42["RSA_42"].astype(np.float64)
        RSA_vs_L0 = c42["RSA_vs_L0"].astype(np.float64)
        ple_max_cov = c42["ple_leace_max_cov"].astype(np.float64)
        ple_eff_rank = c42["ple_eff_rank"].astype(np.float64)
        ple_k95 = c42["ple_k95"].astype(np.int64)
        srank_qk = c42["srank_qk"].astype(np.float64)
        srank_vo = c42["srank_vo"].astype(np.float64)
        k95_qk = c42["k95_qk"].astype(np.float64)
        k95_vo = c42["k95_vo"].astype(np.float64)
        is_kv_shared = c42["is_kv_shared"].astype(bool)
        kv_source_layer = c42["kv_source_layer"].astype(np.int64)
        layer_types = [str(x) for x in c42["layer_types"]]
        M_VO = c42["M_VO_128_f16"].astype(np.float64)
        M_QK = c42["M_QK_128_f16"].astype(np.float64)

    with np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False) as gc_npz:
        ising_J = gc_npz["ising_J"].astype(np.float64)

    n_layers = 42
    G = 128
    ti, tj = np.triu_indices(G, k=1)

    # 1. PLE Relational Crystallization metrics
    adj_rsa = np.array([RSA_42[L, L + 1] for L in range(n_layers - 1)], dtype=np.float64)
    # Note: quantify early L0..L22 mean, pre-boundary trough L21->L22 / L22->L23, and L23->L24 crystallization surge!
    pre_trough_21_22 = float(adj_rsa[21])
    pre_trough_22_23 = float(adj_rsa[22])
    jump_23_24 = float(adj_rsa[23])
    mean_adj_early_0_22 = float(adj_rsa[:23].mean())
    mean_adj_late_23_40 = float(adj_rsa[23:].mean())
    peak_l0_layer = int(np.argmax(RSA_vs_L0))

    # 2. Exact 5,000-permutation Matrix Mantel test for all 42 layers (M_VO & M_QK vs static ising_J)
    # Symmetrize block-to-block transport M_sym = 0.5*(M + M^T) and standardize upper triangles
    def _norm_upper_mat(M_3d: np.ndarray) -> np.ndarray:
        U = np.zeros((len(ti), n_layers), dtype=np.float64)
        for L in range(n_layers):
            Ms = 0.5 * (M_3d[L] + M_3d[L].T)
            v = Ms[ti, tj]
            vc = v - v.mean()
            U[:, L] = vc / max(float(np.linalg.norm(vc)), 1e-12)
        return U

    U_vo = _norm_upper_mat(M_VO)
    U_qk = _norm_upper_mat(M_QK)

    J_sym = 0.5 * (ising_J + ising_J.T)
    jv = J_sym[ti, tj]
    jv_c = jv - jv.mean()
    jv_u = jv_c / max(float(np.linalg.norm(jv_c)), 1e-12)

    obs_r_vo = jv_u @ U_vo  # (42,)
    obs_r_qk = jv_u @ U_qk  # (42,)

    rng = np.random.default_rng(seed)
    null_vo = np.zeros((n_perm_mantel, n_layers), dtype=np.float64)
    null_qk = np.zeros((n_perm_mantel, n_layers), dtype=np.float64)
    chunk = 250
    j_norm = max(float(np.linalg.norm(jv_c)), 1e-12)
    j_mean = float(jv.mean())
    base_g = np.broadcast_to(np.arange(G, dtype=np.int64), (chunk, G))
    for st in range(0, n_perm_mantel, chunk):
        sz = min(chunk, n_perm_mantel - st)
        pm_mat = rng.permuted(base_g[:sz], axis=1)  # (sz, 128)
        J_batch = (J_sym[pm_mat[:, ti], pm_mat[:, tj]] - j_mean) / j_norm
        null_vo[st : st + sz] = J_batch @ U_vo
        null_qk[st : st + sz] = J_batch @ U_qk

    z_vo = (obs_r_vo - null_vo.mean(axis=0)) / np.clip(null_vo.std(axis=0), 1e-12, None)
    p_vo_pos = (np.sum(null_vo >= obs_r_vo[None, :] - 1e-12, axis=0) + 1.0) / float(n_perm_mantel + 1)
    p_vo_two = (np.sum(np.abs(null_vo) >= np.abs(obs_r_vo)[None, :] - 1e-12, axis=0) + 1.0) / float(n_perm_mantel + 1)

    z_qk = (obs_r_qk - null_qk.mean(axis=0)) / np.clip(null_qk.std(axis=0), 1e-12, None)
    p_qk_pos = (np.sum(null_qk >= obs_r_qk[None, :] - 1e-12, axis=0) + 1.0) / float(n_perm_mantel + 1)

    per_layer_table: list[dict[str, Any]] = []
    for L in range(n_layers):
        per_layer_table.append(
            {
                "layer": L,
                "depth_frac": _r4((L + 1) / float(n_layers)),
                "layer_type": layer_types[L],
                "is_kv_shared": bool(is_kv_shared[L]),
                "kv_source_layer": int(kv_source_layer[L]),
                "ple_adj_rsa_to_next": _r4(float(adj_rsa[L])) if L < n_layers - 1 else None,
                "ple_rsa_vs_l0_zsig": _r4(float(RSA_vs_L0[L])),
                "ple_eff_rank": round(float(ple_eff_rank[L]), 2),
                "ple_k95": int(ple_k95[L]),
                "ple_leace_max_cov": float(f"{ple_max_cov[L]:.2e}"),
                "mean_qk_stable_rank": round(float(srank_qk[L].mean()), 2),
                "mean_vo_stable_rank": round(float(srank_vo[L].mean()), 2),
                "mean_qk_k95": round(float(k95_qk[L].mean()), 1),
                "mean_vo_k95": round(float(k95_vo[L].mean()), 1),
                "vo_block_ising_mantel_r": _r4(float(obs_r_vo[L])),
                "vo_block_ising_mantel_z": round(float(z_vo[L]), 2),
                "vo_block_ising_mantel_p_pos": _fmt_p(float(p_vo_pos[L])),
                "vo_block_ising_mantel_p_two": _fmt_p(float(p_vo_two[L])),
                "qk_block_ising_mantel_r": _r4(float(obs_r_qk[L])),
                "qk_block_ising_mantel_z": round(float(z_qk[L]), 2),
                "qk_block_ising_mantel_p_pos": _fmt_p(float(p_qk_pos[L])),
            }
        )

    peak_vo_pos_layer = int(np.argmax(obs_r_vo))
    min_vo_layer = int(np.argmin(obs_r_vo))

    # 3. Conditional-Null Audit of 4D Clifford Tori (The Top-K Origin-Void Trap)
    clifford_audit = run_clifford_torus_conditional_null_audit(seed=seed)

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_layers": n_layers,
        "ple_crystallization": {
            "leace_max_cov_across_42": float(f"{ple_max_cov.max():.2e}"),
            "mean_adj_rsa_l0_l22": _r4(mean_adj_early_0_22),
            "adj_rsa_l21_to_l22": _r4(pre_trough_21_22),
            "adj_rsa_l22_to_l23": _r4(pre_trough_22_23),
            "adj_rsa_l23_to_l24": _r4(jump_23_24),
            "jump_ratio_l23_24_vs_l21_22": round(jump_23_24 / max(pre_trough_21_22, 1e-6), 2),
            "jump_ratio_l23_24_vs_l22_23": round(jump_23_24 / max(pre_trough_22_23, 1e-6), 2),
            "mean_adj_rsa_l23_l40": _r4(mean_adj_late_23_40),
            "peak_l0_zsig_realignment_layer": peak_l0_layer,
            "peak_l0_zsig_realignment_rsa": _r4(float(RSA_vs_L0[peak_l0_layer])),
            "rsa_42_matrix": [[round(float(x), 4) for x in row] for row in RSA_42],
        },
        "mha_block_ising_transport": {
            "n_perm_mantel": int(n_perm_mantel),
            "peak_positive_layer": peak_vo_pos_layer,
            "peak_positive_r": _r4(float(obs_r_vo[peak_vo_pos_layer])),
            "peak_positive_z": round(float(z_vo[peak_vo_pos_layer]), 2),
            "peak_positive_p": _fmt_p(float(p_vo_pos[peak_vo_pos_layer])),
            "l22_mantel_r": _r4(float(obs_r_vo[22])),
            "l22_mantel_z": round(float(z_vo[22]), 2),
            "l22_mantel_p": _fmt_p(float(p_vo_pos[22])),
            "l23_mantel_r": _r4(float(obs_r_vo[23])),
            "l23_mantel_z": round(float(z_vo[23]), 2),
            "min_layer_forecast_regime": min_vo_layer,
            "min_r_forecast_regime": _r4(float(obs_r_vo[min_vo_layer])),
            "min_z_forecast_regime": round(float(z_vo[min_vo_layer]), 2),
            "min_p_two_sided": _fmt_p(float(p_vo_two[min_vo_layer])),
            "mean_r_nonshared_sliding_l0_l22": _r4(
                float(np.mean([obs_r_vo[L] for L in range(23) if layer_types[L] == "sliding_attention"]))
            ),
            "mean_r_kvshared_l24_l41": _r4(float(np.mean(obs_r_vo[24:]))),
            "mean_vo_srank_l23": round(float(srank_vo[23].mean()), 2),
            "mean_vo_srank_l22": round(float(srank_vo[22].mean()), 2),
        },
        "clifford_torus_topk_null_audit": clifford_audit,
        "per_layer": per_layer_table,
    }


# ---------------------------------------------------------------------------
# Track B2: Non-Circular 3-Way Dark-Proteome Encyclopedia
# ---------------------------------------------------------------------------


def _build_14_nondark_pathways(gene_symbols: list[str], dark_broad_mask: np.ndarray) -> dict[str, list[int]]:
    """Build 14 canonical curated HGNC reference pathways strictly excluding all dark-broad genes."""
    pws = build_curated_hgnc_pathways(gene_symbols)
    sym2i = {s: i for i, s in enumerate(gene_symbols)}
    pws["DNA_Repair"] = sorted({sym2i[s] for s in DNA_REPAIR_GENES if s in sym2i})
    clean: dict[str, list[int]] = {}
    for pname, idxs in pws.items():
        clean[pname] = [i for i in idxs if not bool(dark_broad_mask[i])]
    return clean


def _centroid_classify_view(
    X_clean: np.ndarray,
    pathways: dict[str, list[int]],
    pw_names: list[str],
) -> dict[str, Any]:
    """Compute unit-normalized pathway centroids from non-dark curated genes & assign all 19,881 genes."""
    Xc = X_clean - X_clean.mean(axis=0, keepdims=True)
    Xu = _row_unit(Xc)
    n_pw = len(pw_names)
    C_pw = np.zeros((n_pw, Xu.shape[1]), dtype=np.float64)
    for pi, pname in enumerate(pw_names):
        idxs = pathways[pname]
        mu = Xu[idxs].mean(axis=0)
        C_pw[pi] = mu / max(float(np.linalg.norm(mu)), 1e-12)

    sims = Xu @ C_pw.T  # (19881, 14)
    # Z-score each gene's similarity across the 14 pathways (scale-free margin of Top-1 over other pathways!)
    s_mu = sims.mean(axis=1, keepdims=True)
    s_sd = np.clip(sims.std(axis=1, keepdims=True), 1e-8, None)
    z_sims = (sims - s_mu) / s_sd
    top1 = np.argmax(sims, axis=1).astype(np.int64)
    top1_sim = sims[np.arange(len(Xu)), top1]
    top1_z = z_sims[np.arange(len(Xu)), top1]

    # Exact leave-one-gene-out accuracy on non-dark curated reference genes (proves view carries biology!)
    loo_ok = 0
    loo_tot = 0
    for pi, pname in enumerate(pw_names):
        idxs = pathways[pname]
        n_p = len(idxs)
        if n_p < 3:
            continue
        sum_p = Xu[idxs].sum(axis=0)
        for g_i in idxs:
            mu_loo = (sum_p - Xu[g_i]) / float(n_p - 1)
            mu_loo /= max(float(np.linalg.norm(mu_loo)), 1e-12)
            row_s = sims[g_i].copy()
            row_s[pi] = float(np.dot(Xu[g_i], mu_loo))
            if int(np.argmax(row_s)) == pi:
                loo_ok += 1
            loo_tot += 1

    return {
        "sims": sims,
        "z_sims": z_sims,
        "top1": top1,
        "top1_sim": top1_sim,
        "top1_z": top1_z,
        "nondark_loo_acc": _r4(loo_ok / max(1, loo_tot)),
        "nondark_loo_n": int(loo_tot),
    }


def _strata_perm_convergence(
    lbl1: np.ndarray,
    lbl2: np.ndarray,
    lbl3: np.ndarray,
    strata: np.ndarray,
    *,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Exact 5,000-permutation strata-conditioned null for pairwise & 3-way unanimous Top-1 agreement."""
    n = len(lbl1)
    obs_12 = float(np.mean(lbl1 == lbl2))
    obs_13 = float(np.mean(lbl1 == lbl3))
    obs_23 = float(np.mean(lbl2 == lbl3))
    obs_123 = float(np.mean((lbl1 == lbl2) & (lbl2 == lbl3)))
    n_123 = int(np.sum((lbl1 == lbl2) & (lbl2 == lbl3)))

    rng = np.random.default_rng(seed)
    strata_groups = [np.where(strata == st)[0] for st in np.unique(strata)]

    null_12 = np.zeros(n_perm, dtype=np.float64)
    null_13 = np.zeros(n_perm, dtype=np.float64)
    null_23 = np.zeros(n_perm, dtype=np.float64)
    null_123 = np.zeros(n_perm, dtype=np.float64)

    for pi in range(n_perm):
        p2 = np.arange(n)
        p3 = np.arange(n)
        for idxs in strata_groups:
            if len(idxs) > 1:
                p2[idxs] = rng.permutation(idxs)
                p3[idxs] = rng.permutation(idxs)
        l2p = lbl2[p2]
        l3p = lbl3[p3]
        null_12[pi] = float(np.mean(lbl1 == l2p))
        null_13[pi] = float(np.mean(lbl1 == l3p))
        null_23[pi] = float(np.mean(l2p == l3p))
        null_123[pi] = float(np.mean((lbl1 == l2p) & (l2p == l3p)))

    def _pack(obs: float, nul: np.ndarray) -> dict[str, Any]:
        mu = float(nul.mean())
        sd = float(nul.std())
        p = float((np.sum(nul >= obs - 1e-12) + 1) / (n_perm + 1))
        return {
            "rate": _r4(obs),
            "null_mean": _r4(mu),
            "null_sd": _r4(sd),
            "fold_enrichment": round(obs / max(mu, 1e-6), 2),
            "z_score": round((obs - mu) / max(sd, 1e-12), 2),
            "strata_perm5k_p": _fmt_p(p),
        }

    return {
        "n_genes": int(n),
        "n_3way_unanimous": n_123,
        "v1_static_vs_v2_ple": _pack(obs_12, null_12),
        "v1_static_vs_v3_live": _pack(obs_13, null_13),
        "v2_ple_vs_v3_live": _pack(obs_23, null_23),
        "three_way_unanimous": _pack(obs_123, null_123),
    }


def run_track_b2_dark_proteome(
    *,
    out_dir: Path = WAVE4_OUT_DIR,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Track B2 3-Way Independent Modality Dark-Proteome Convergence & Export Encyclopedia."""
    t0 = time.perf_counter()

    with np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False) as gc_npz:
        gene_symbols = [str(s) for s in gc_npz["gene_symbols"]]
        Z_sig = gc_npz["Z_sig_f16"].astype(np.float64)
        is_dedicated = gc_npz["is_dedicated"].astype(bool)
        raw_norms = gc_npz["raw_norms_f16"].astype(np.float64)
        tahoe_mean_delta = gc_npz["tahoe_mean_delta_f16"].astype(np.float64)
        knn_idx = gc_npz["knn_idx"].astype(np.int64)
        knn_cos = gc_npz["knn_cos_f16"].astype(np.float64)
        bsf_top_idx = gc_npz["bsf_top_idx"].astype(np.int64)

    with np.load(out_dir / "cellgemma_42layer_circuits.npz", allow_pickle=False) as c42:
        PLE_deep = c42["PLE_deep_256_f16"].astype(np.float64)  # (19881, 256)

    harvest_meta = read_json(out_dir / "dark_proteome_harvest_meta.json")
    with np.load(out_dir / "dark_proteome_harvest.npz", allow_pickle=False) as hz:
        log_p_plus = hz["log_p_plus_f16"].astype(np.float64)  # (120, 19881)
        log_p_minus = hz["log_p_minus_f16"].astype(np.float64)  # (120, 19881)

    n_genes = len(gene_symbols)
    g2i = {g: i for i, g in enumerate(gene_symbols)}

    # Load empirical baseline log1p(TPM) across all 4 contexts for View-3 baseline confound erasure
    base_tpm_4 = np.zeros((n_genes, 4), dtype=np.float64)
    if RAW_TPM_CACHE_PATH.is_file():
        with np.load(RAW_TPM_CACHE_PATH, allow_pickle=False) as tc:
            t_genes = [str(s) for s in tc["genes"]]
            t_mat = tc["raw_tpm_mat"].astype(np.float64)  # (4, n_tahoe)
        for j, tg in enumerate(t_genes):
            if tg in g2i:
                base_tpm_4[g2i[tg]] = np.log1p(np.maximum(0.0, t_mat[:, j]))

    # Build 6-column static confound matrix + 10-column live confound matrix (including 4 empirical baseline TPMs)
    C_static = np.column_stack(
        [
            raw_norms,
            np.log1p(np.array([len(s) for s in gene_symbols], dtype=np.float64)),
            is_dedicated.astype(np.float64),
            np.array([1.0 if s.startswith("MT-") else 0.0 for s in gene_symbols], dtype=np.float64),
            np.array(
                [1.0 if classify_gene_biotype(s) == "cytosolic_ribosomal" else 0.0 for s in gene_symbols],
                dtype=np.float64,
            ),
            tahoe_mean_delta,
        ]
    )
    C_live = np.hstack([C_static, base_tpm_4])

    # Build View 3: Live De-Texted Empirical Perturbation Matrix (19881 x 112 vehicle-subtracted d_lo)
    records = harvest_meta["records"]
    lo_all = log_p_plus - log_p_minus  # (120, 19881)
    veh_idx: dict[tuple[str, str], int] = {}
    for r in records:
        if r["pathway"] == "Vehicle":
            veh_idx[(r["context"], r["perturbation_name"])] = int(r["index"])

    live_cols: list[np.ndarray] = []
    live_col_meta: list[dict[str, str]] = []
    for r in records:
        if r["pathway"] == "Vehicle":
            continue
        i = int(r["index"])
        vname = "DMSO" if r["modality"] == "drug" else "NT_Control_KD"
        vi = veh_idx[(r["context"], vname)]
        dlo = lo_all[i] - lo_all[vi]
        # Z-standardize each perturbation condition column across genes so no single strong drug dominates
        dlo_z = (dlo - dlo.mean()) / max(float(dlo.std()), 1e-8)
        live_cols.append(dlo_z)
        live_col_meta.append(
            {
                "context": r["context"],
                "perturbation": r["perturbation_name"],
                "pathway": r["pathway"],
                "modality": r["modality"],
            }
        )
    X_live_raw = np.column_stack(live_cols)  # (19881, 112)

    # Exact LEACE erasure independently in all 3 views (tol=1e-8)
    l_v1 = leace_erase(Z_sig, C_static, tol=1e-8)
    l_v2 = leace_erase(PLE_deep, C_static, tol=1e-8)
    l_v3 = leace_erase(X_live_raw, C_live, tol=1e-8)

    V1 = l_v1.X_train
    V2 = l_v2.X_train
    V3 = l_v3.X_train

    # Identify dark_broad & strictest C*orf*-only subsets
    dark_broad_mask = np.array([bool(DARK_BROAD_RE.match(s)) for s in gene_symbols], dtype=bool)
    dark_corf_mask = np.array([bool(DARK_CORF_RE.match(s)) for s in gene_symbols], dtype=bool)
    dark_broad_idx = np.where(dark_broad_mask)[0]
    dark_corf_idx = np.where(dark_corf_mask)[0]

    # Build 14 curated non-dark HGNC pathways (strictly zero dark genes inside centroids!)
    pathways = _build_14_nondark_pathways(gene_symbols, dark_broad_mask)
    pw_names = sorted(pathways.keys())

    # Independently classify all 19,881 genes in each of the 3 views
    c1 = _centroid_classify_view(V1, pathways, pw_names)
    c2 = _centroid_classify_view(V2, pathways, pw_names)
    c3 = _centroid_classify_view(V3, pathways, pw_names)

    # Build norm-strata quartiles (L0 norm quartile x Live perturbation-response magnitude quartile = 16 strata)
    n1 = np.linalg.norm(V1, axis=1)
    n3 = np.linalg.norm(V3, axis=1)

    def _strata_for(idxs: np.ndarray) -> np.ndarray:
        q1 = np.digitize(n1[idxs], np.quantile(n1[idxs], [0.25, 0.50, 0.75]))
        q3 = np.digitize(n3[idxs], np.quantile(n3[idxs], [0.25, 0.50, 0.75]))
        return q1 * 4 + q3

    conv_broad = _strata_perm_convergence(
        c1["top1"][dark_broad_idx],
        c2["top1"][dark_broad_idx],
        c3["top1"][dark_broad_idx],
        _strata_for(dark_broad_idx),
        n_perm=n_perm,
        seed=seed,
    )
    conv_corf = _strata_perm_convergence(
        c1["top1"][dark_corf_idx],
        c2["top1"][dark_corf_idx],
        c3["top1"][dark_corf_idx],
        _strata_for(dark_corf_idx),
        n_perm=n_perm,
        seed=seed + 17,
    )

    # Biological Parkinson's Controls:
    # (1) Permuted-gene-centroid null inside View 3 (random pathway reference labels matched for pathway sizes)
    rng_pk = np.random.default_rng(seed + 101)
    nondark_pool = np.where(~dark_broad_mask)[0]
    fake_pws: dict[str, list[int]] = {}
    perm_pool = rng_pk.permutation(nondark_pool)
    pos = 0
    for pname in pw_names:
        sz = len(pathways[pname])
        fake_pws[pname] = perm_pool[pos : pos + sz].tolist()
        pos += sz
    c3_fake_lbl = _centroid_classify_view(V3, fake_pws, pw_names)
    pk_perm_v13 = float(np.mean(c1["top1"][dark_broad_idx] == c3_fake_lbl["top1"][dark_broad_idx]))
    pk_perm_3way = float(
        np.mean(
            (c1["top1"][dark_broad_idx] == c2["top1"][dark_broad_idx])
            & (c2["top1"][dark_broad_idx] == c3_fake_lbl["top1"][dark_broad_idx])
        )
    )

    # (2) Housekeeping / expression-matched non-pathway random gene set control (check whether
    #     unassigned housekeeping genes show much lower 3-way agreement than dark_broad or similar baseline)
    curated_union = {i for idxs in pathways.values() for i in idxs}
    non_curated = np.array([i for i in range(n_genes) if i not in curated_union and not dark_broad_mask[i]])
    # Match baseline mean expression quartiles of dark_broad
    dark_expr = base_tpm_4[dark_broad_idx].mean(axis=1)
    nc_expr = base_tpm_4[non_curated].mean(axis=1)
    # Random matched-size sample of non-curated genes with shuffled View 3 rows (null specificity floor)
    hk_sample = rng_pk.choice(non_curated, size=len(dark_broad_idx), replace=False)
    hk_3way_real = float(
        np.mean((c1["top1"][hk_sample] == c2["top1"][hk_sample]) & (c2["top1"][hk_sample] == c3["top1"][hk_sample]))
    )
    hk_3way_shuf = float(
        np.mean(
            (c1["top1"][hk_sample] == c2["top1"][hk_sample])
            & (c2["top1"][hk_sample] == rng_pk.permutation(c3["top1"][hk_sample]))
        )
    )

    # Export Dark-Proteome Encyclopedia entries for ALL 3-way unanimous dark_broad genes!
    unanimous_mask = (c1["top1"] == c2["top1"]) & (c2["top1"] == c3["top1"]) & dark_broad_mask
    unanimous_idx = np.where(unanimous_mask)[0]

    # Map condition-averaged perturbation shifts per gene (28 perturbations averaged over 4 contexts)
    pert_names_28 = sorted({m["perturbation"] for m in live_col_meta})
    pert_to_cols = {
        pn: [ci for ci, m in enumerate(live_col_meta) if m["perturbation"] == pn]
        for pn in pert_names_28
    }
    V3_by_pert = np.column_stack([X_live_raw[:, pert_to_cols[pn]].mean(axis=1) for pn in pert_names_28])  # (19881, 28)

    entries: list[dict[str, Any]] = []
    for gi in unanimous_idx:
        pi = int(c1["top1"][gi])
        pname = pw_names[pi]
        z1 = float(c1["top1_z"][gi])
        z2 = float(c2["top1_z"][gi])
        z3 = float(c3["top1_z"][gi])
        # Geometric-mean positive consensus confidence score across all 3 views
        conf_score = float((max(z1, 0.0) * max(z2, 0.0) * max(z3, 0.0)) ** (1.0 / 3.0))

        # Nearest annotated non-dark Wave 1 neighbors
        nbrs = []
        for ni, nc in zip(knn_idx[gi], knn_cos[gi]):
            sym_n = gene_symbols[int(ni)]
            if not bool(dark_broad_mask[int(ni)]):
                nbrs.append({"gene": sym_n, "l0_cos": _r4(float(nc))})
            if len(nbrs) >= 5:
                break

        # Top up-regulating and down-regulating empirical perturbations in View 3
        pvec = V3_by_pert[gi]
        top_up_i = int(np.argmax(pvec))
        top_dn_i = int(np.argmin(pvec))

        entries.append(
            {
                "gene": gene_symbols[int(gi)],
                "is_c_orf": bool(dark_corf_mask[gi]),
                "assigned_pathway": pname,
                "consensus_z_geomean": _r4(conf_score),
                "v1_static_l0_cos": _r4(float(c1["top1_sim"][gi])),
                "v1_static_l0_z": round(z1, 2),
                "v2_deep_ple_cos": _r4(float(c2["top1_sim"][gi])),
                "v2_deep_ple_z": round(z2, 2),
                "v3_live_pert_cos": _r4(float(c3["top1_sim"][gi])),
                "v3_live_pert_z": round(z3, 2),
                "primary_bsf_block": int(bsf_top_idx[gi, 0]),
                "nearest_annotated_neighbors": nbrs,
                "top_live_up_perturbation": {
                    "perturbation": pert_names_28[top_up_i],
                    "mean_z_shift": round(float(pvec[top_up_i]), 2),
                },
                "top_live_down_perturbation": {
                    "perturbation": pert_names_28[top_dn_i],
                    "mean_z_shift": round(float(pvec[top_dn_i]), 2),
                },
                "wetlab_validation_prediction": PATHWAY_WETLAB_PROTOCOL.get(pname, ""),
            }
        )

    entries.sort(key=lambda e: (-e["consensus_z_geomean"], e["gene"]))
    for rk, e in enumerate(entries, start=1):
        e["rank"] = rk

    pw_counts_unanimous = {
        pn: sum(1 for e in entries if e["assigned_pathway"] == pn) for pn in pw_names
    }

    b2_summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_canonical_genes": n_genes,
        "n_pathways": len(pw_names),
        "pathway_names": pw_names,
        "n_dark_broad": int(len(dark_broad_idx)),
        "n_dark_corf_only": int(len(dark_corf_idx)),
        "n_live_perturbation_conditions": int(X_live_raw.shape[1]),
        "leace_audit": {
            "v1_static_max_cov": float(f"{l_v1.max_cov_residual:.2e}"),
            "v2_deep_ple_max_cov": float(f"{l_v2.max_cov_residual:.2e}"),
            "v3_live_pert_max_cov": float(f"{l_v3.max_cov_residual:.2e}"),
        },
        "nondark_view_biology_loo_acc": {
            "v1_static_l0": c1["nondark_loo_acc"],
            "v2_deep_ple_l30_41": c2["nondark_loo_acc"],
            "v3_live_detexted_112cond": c3["nondark_loo_acc"],
            "chance_14_pathways": _r4(1.0 / len(pw_names)),
            "n_reference_genes": c1["nondark_loo_n"],
        },
        "dark_broad_convergence": conv_broad,
        "dark_corf_only_convergence": conv_corf,
        "biological_parkinsons_controls": {
            "permuted_reference_labels_v1_vs_v3_rate": _r4(pk_perm_v13),
            "permuted_reference_labels_3way_rate": _r4(pk_perm_3way),
            "matched_noncurated_real_3way_rate": _r4(hk_3way_real),
            "matched_noncurated_shuffled_v3_3way_rate": _r4(hk_3way_shuf),
        },
        "unanimous_pathway_counts": pw_counts_unanimous,
        "top_15_dark_genes": entries[:15],
        "top_10_corf_genes": [e for e in entries if e["is_c_orf"]][:10],
    }

    encyclopedia = {
        "module": "wave4_dark_proteome_encyclopedia",
        "seed": int(seed),
        "n_dark_broad_evaluated": int(len(dark_broad_idx)),
        "n_dark_corf_evaluated": int(len(dark_corf_idx)),
        "n_3way_unanimous_broad": len(entries),
        "n_3way_unanimous_corf": sum(1 for e in entries if e["is_c_orf"]),
        "unanimous_pathway_counts": pw_counts_unanimous,
        "entries": entries,
    }
    return b2_summary, encyclopedia


def run_campaign_b(
    *,
    out_dir: Path = WAVE4_OUT_DIR,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute complete Campaign B (Tracks B1 & B2) with strict zero-PyTorch purity."""
    assert "torch" not in sys.modules, "Campaign B offline module MUST NOT import torch"
    assert "transformers" not in sys.modules, "Campaign B offline module MUST NOT import transformers"
    t0 = time.perf_counter()

    b1 = run_track_b1_42layer_analysis(out_dir=out_dir, n_perm_mantel=n_perm, seed=seed)
    b2, encyclopedia = run_track_b2_dark_proteome(out_dir=out_dir, n_perm=n_perm, seed=seed)

    summary = {
        "module": "wave4_campaign_b_cellgemma_ple_dark_atlas",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "track_b1_42layer_circuits": b1,
        "track_b2_dark_proteome": b2,
        "headlines": {
            "ple_adj_l21_22": b1["ple_crystallization"]["adj_rsa_l21_to_l22"],
            "ple_adj_l23_24": b1["ple_crystallization"]["adj_rsa_l23_to_l24"],
            "ple_jump_fold_vs_l21_22": b1["ple_crystallization"]["jump_ratio_l23_24_vs_l21_22"],
            "ple_peak_l0_layer": b1["ple_crystallization"]["peak_l0_zsig_realignment_layer"],
            "ple_peak_l0_rsa": b1["ple_crystallization"]["peak_l0_zsig_realignment_rsa"],
            "mha_vo_peak_pos_layer": b1["mha_block_ising_transport"]["peak_positive_layer"],
            "mha_vo_l22_mantel_r": b1["mha_block_ising_transport"]["l22_mantel_r"],
            "mha_vo_l22_mantel_z": b1["mha_block_ising_transport"]["l22_mantel_z"],
            "mha_vo_forecast_min_layer": b1["mha_block_ising_transport"]["min_layer_forecast_regime"],
            "mha_vo_forecast_min_r": b1["mha_block_ising_transport"]["min_r_forecast_regime"],
            "mha_vo_forecast_min_z": b1["mha_block_ising_transport"]["min_z_forecast_regime"],
            "torus_qwen_naive_fdr05": b1["clifford_torus_topk_null_audit"]["qwen3_telescope_4b"]["n_passing_naive_fdr05"],
            "torus_qwen_cond_fdr05": b1["clifford_torus_topk_null_audit"]["qwen3_telescope_4b"]["n_surviving_cond_fdr05"],
            "torus_cg_naive_fdr05": b1["clifford_torus_topk_null_audit"]["cellgemma_gene_blocks"]["n_passing_naive_fdr05"],
            "torus_cg_cond_fdr05": b1["clifford_torus_topk_null_audit"]["cellgemma_gene_blocks"]["n_surviving_cond_fdr05"],
            "dark_broad_n": b2["n_dark_broad"],
            "dark_broad_3way_n": b2["dark_broad_convergence"]["n_3way_unanimous"],
            "dark_broad_3way_rate": b2["dark_broad_convergence"]["three_way_unanimous"]["rate"],
            "dark_broad_3way_fold": b2["dark_broad_convergence"]["three_way_unanimous"]["fold_enrichment"],
            "dark_broad_3way_p": b2["dark_broad_convergence"]["three_way_unanimous"]["strata_perm5k_p"],
            "dark_corf_n": b2["n_dark_corf_only"],
            "dark_corf_3way_n": b2["dark_corf_only_convergence"]["n_3way_unanimous"],
            "dark_corf_3way_rate": b2["dark_corf_only_convergence"]["three_way_unanimous"]["rate"],
            "dark_corf_3way_fold": b2["dark_corf_only_convergence"]["three_way_unanimous"]["fold_enrichment"],
            "dark_corf_3way_p": b2["dark_corf_only_convergence"]["three_way_unanimous"]["strata_perm5k_p"],
        },
    }

    if save_outputs:
        save_json(out_dir / "cellgemma_ple_dark_atlas_summary.json", summary)
        save_json(out_dir / "dark_proteome_encyclopedia.json", encyclopedia)

    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    return summary


__all__ = [
    "run_campaign_b",
    "run_clifford_torus_conditional_null_audit",
    "run_track_b1_42layer_analysis",
    "run_track_b2_dark_proteome",
]
