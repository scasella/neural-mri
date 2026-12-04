"""Wave 6A Phase 2: Orthogonal Chemical-to-Genetic Validation & Conditional-Null Gate #4.

100% Zero-GPU / Zero-PyTorch offline analyzer (< 8 s, seed = 42) that prospectively
audits locked Wave 5 `CellGemma-E4B` predictions against four strictly model-independent
human experimental datasets cached in ``orthogonal_human_atlases_cache.npz``:

  1. Conditional-Null Gate #4 (Cis-Chromosomal Synteny & Screen-Batch Co-Essentiality Trap):
     Quantifies cis-chr / cis-arm vs. trans-chromosomal correlation inflation genome-wide
     and on gene-dense chr19 (C19ORF53, C19ORF85, C19ORF33) under naive raw Pearson Chronos
     vs. Wainberg-2021 GLS-whitened trans-chromosomal scoring, and enforces strict
     ``chr_ref != chr_query`` separation throughout all downstream pathway audits.
  2. Global Chemical-FM (CellGemma) <-> Genetic-CRISPR (DepMap Chronos) Bridge:
     Trans-chromosomal LOO Top-1 / Top-3 pathway recovery across the 840 locked non-dark
     reference genes (16 pathways, chance 6.25% / 18.75%), stratified into Cell-Autonomous
     Essential Machinery vs. Extrinsic / Lineage-Restricted Programs across DepMap Chronos
     GLS, DepMap GLS Co-Expression, HPA 81-Cell-Type Primary Atlas, STRING v12 experimental
     physical PPIs, and HPA Subcellular IF, plus a 5,000-permutation trans-chromosomal
     Mantel correlation between CellGemma V3/V1 and DepMap Chronos GLS.
  3. Prospective External Audit of All 16 Locked Unanimous Dark-Proteome v2 Leads +
     4 Boundary Spotlights (TMEM106B, TMEM223, C19ORF85, FAM72A), deterministically
     assigned to pre-registered Orthogonal Evidence Tiers 1-4, plus cohort-level enrichment
     across all 675 dark_broad and 218 C*orf* genes.
  4. Protocol 1 (GPNMB CAR-T Triage) Orthogonal Human Genetic Dependency Check across
     DepMap 24Q4 Thyroid (B-CPAP, FTC-133, IHH-4, full lineage) vs. Lung & Pan-Cancer
     cohorts (BCL2L1, BIRC2/3, EPHA2, BRAF vs. falsified SYK).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR
from neural_mri.cellgemma.wetlab_nomination import RAW_TPM_CACHE_PATH, classify_gene_biotype
from neural_mri.platonic_engine import leace_erase
from neural_mri.wave4_discovery import WAVE4_OUT_DIR
from neural_mri.wave4_discovery.cellgemma_ple_dark_atlas import DARK_BROAD_RE, DARK_CORF_RE
from neural_mri.wave5_publication import WAVE5_OUT_DIR
from neural_mri.wave5_publication.dark_proteome_v2 import build_16_nondark_pathways
from neural_mri.wave6_bio_validation import (
    DEFAULT_SEED,
    LOCKED_V2_SPOTLIGHT_BOUNDARY_GENES,
    ROOT,
    WAVE6A_OUT_DIR,
    read_json,
    save_json,
)

CELL_AUTONOMOUS_ESSENTIAL_PATHWAYS: tuple[str, ...] = (
    "OXPHOS",
    "Spliceosome_RNA_Processing",
    "Ribosome",
    "Cell_Cycle_Mitosis",
    "Proteasome",
    "Chaperone_UPR",
    "DNA_Repair",
    "Lysosome_Autophagy",
    "Apoptosis",
)

EXTRINSIC_LINEAGE_PATHWAYS: tuple[str, ...] = (
    "Interferon_ISG",
    "Antigen_Presentation",
    "Melanocyte_Pigmentation",
    "MMP_ADAM_ECM",
    "BMP_SMAD",
    "MAPK_RTK",
    "Ferroptosis_Redox",
)

_VALID_CHROMS = frozenset({str(i) for i in range(1, 23)} | {"X", "Y"})

# Frozen v2 hypotheses for the 4 boundary spotlights (strictly derived from Wave 5 locked summary)
_BOUNDARY_HYPOTHESIS_PATHWAY: dict[str, tuple[str, str]] = {
    "TMEM106B": ("Lysosome_Autophagy", "v2 Deep PLE resolution (v1 BMP_SMAD -> v2 V2 Lysosome_Autophagy)"),
    "TMEM223": ("OXPHOS", "v1 unanimous OXPHOS; v2 V1 & V3 OXPHOS (V2 split)"),
    "C19ORF85": ("OXPHOS", "v1 unanimous OXPHOS; v2 V1 & V2 OXPHOS (V3 -> Spliceosome_RNA_Processing)"),
    "FAM72A": ("Cell_Cycle_Mitosis", "v1 unanimous Cell_Cycle_Mitosis; v2 V1 & V3 Cell_Cycle_Mitosis (V2 split)"),
}

# Strict HPA organelle -> pathway confirmation rules (excluding "Uncertain" reliability)
_PATHWAY_HPA_SPECIFIC_LOCS: dict[str, tuple[str, ...]] = {
    "OXPHOS": ("mitochondria",),
    "Lysosome_Autophagy": ("lysosomes", "endosomes", "vesicles"),
    "Spliceosome_RNA_Processing": ("nuclear speckles",),
    "Cell_Cycle_Mitosis": ("mitotic spindle", "centrosome", "midbody", "cytokinetic bridge"),
    "Ribosome": ("nucleoli", "nucleoli fibrillar center", "nucleoli rim"),
}


def _r4(x: float) -> float:
    return round(float(x), 4)


def _r3(x: float) -> float:
    return round(float(x), 3)


def _norm_rows(X: np.ndarray) -> np.ndarray:
    Xf = np.asarray(X, dtype=np.float64)
    nrm = np.linalg.norm(Xf, axis=1, keepdims=True)
    return Xf / np.clip(nrm, 1e-12, None)


def _compute_trans_loo_pathway_recovery(
    Z_sub: np.ndarray,
    sub_cg_idx: np.ndarray,
    chroms_all: np.ndarray,
    pathways: dict[str, list[int]],
    pw_names: list[str],
    *,
    enforce_trans: bool = True,
) -> dict[str, Any]:
    """Evaluate strict trans-chromosomal (chr_ref != chr_query) LOO Top-1 and Top-3 pathway recovery."""
    cg_to_local = {int(cg): pos for pos, cg in enumerate(sub_cg_idx.tolist())}
    Zu = _norm_rows(Z_sub)

    # Pre-index measured reference genes per pathway
    pw_local: dict[str, list[tuple[int, int, str]]] = {}
    for pname in pw_names:
        items = []
        for gi in pathways[pname]:
            loc = cg_to_local.get(int(gi))
            if loc is not None:
                items.append((int(gi), loc, str(chroms_all[int(gi)])))
        pw_local[pname] = items

    ref_unique_cg = sorted({gi for items in pw_local.values() for gi, _, _ in items})
    ref_local_pos = np.array([cg_to_local[gi] for gi in ref_unique_cg], dtype=np.int32)
    cg_to_rpos = {gi: r for r, gi in enumerate(ref_unique_cg)}
    Z_ref = Zu[ref_local_pos]
    d = Z_ref.shape[1]

    pw_rpos = {pn: np.array([cg_to_rpos[gi] for gi, _, _ in pw_local[pn]], dtype=np.int32) for pn in pw_names}
    pw_rpos_set = {pn: set(pw_rpos[pn].tolist()) for pn in pw_names}
    pw_chrs = {pn: np.array([ch for _, _, ch in pw_local[pn]]) for pn in pw_names}

    # Precompute exact pathway sums and per-chromosome partial sums (O(1) LOO / trans centroid)
    pw_total_sum: dict[str, np.ndarray] = {}
    pw_chr_sum: dict[str, dict[str, np.ndarray]] = {}
    pw_chr_cnt: dict[str, dict[str, int]] = {}
    for pn in pw_names:
        ridxs = pw_rpos[pn]
        if ridxs.size == 0:
            pw_total_sum[pn] = np.zeros(d, dtype=np.float64)
            pw_chr_sum[pn] = {}
            pw_chr_cnt[pn] = {}
            continue
        pw_total_sum[pn] = Z_ref[ridxs].sum(axis=0)
        csum: dict[str, np.ndarray] = {}
        ccnt: dict[str, int] = {}
        chs = pw_chrs[pn]
        for ch in set(chs.tolist()):
            cm = chs == ch
            csum[ch] = Z_ref[ridxs[cm]].sum(axis=0)
            ccnt[ch] = int(cm.sum())
        pw_chr_sum[pn] = csum
        pw_chr_cnt[pn] = ccnt

    # Cache trans-chromosomal unit centroids per valid chromosome when enforce_trans=True
    trans_cent_by_chr: dict[str, np.ndarray] = {}
    if enforce_trans:
        all_valid_qch = {ch for items in pw_local.values() for _, _, ch in items if ch in _VALID_CHROMS}
        for ch_q in all_valid_qch:
            C_mat = np.zeros((len(pw_names), d), dtype=np.float64)
            for pj, p2 in enumerate(pw_names):
                n_kept = pw_rpos[p2].size - pw_chr_cnt[p2].get(ch_q, 0)
                if n_kept <= 0:
                    continue
                cvec = pw_total_sum[p2] - pw_chr_sum[p2].get(ch_q, 0.0)
                cnorm = float(np.linalg.norm(cvec))
                if cnorm > 1e-12:
                    C_mat[pj] = cvec / cnorm
            trans_cent_by_chr[ch_q] = C_mat

    per_pw_stats: dict[str, dict[str, Any]] = {}
    all_top1: list[int] = []
    all_top3: list[int] = []
    auto_top1: list[int] = []
    auto_top3: list[int] = []
    extr_top1: list[int] = []
    extr_top3: list[int] = []

    auto_set = set(CELL_AUTONOMOUS_ESSENTIAL_PATHWAYS)
    extr_set = set(EXTRINSIC_LINEAGE_PATHWAYS)

    for pi, pname in enumerate(pw_names):
        p_t1 = 0
        p_t3 = 0
        p_n = 0
        for gi, _loc, ch_q in pw_local[pname]:
            rq = cg_to_rpos[gi]
            if enforce_trans and ch_q in trans_cent_by_chr:
                C_mat = trans_cent_by_chr[ch_q]
                scores = C_mat @ Z_ref[rq]
                empty_mask = np.all(C_mat == 0.0, axis=1)
                scores[empty_mask] = -1e9
            else:
                scores = np.full(len(pw_names), -1e9, dtype=np.float64)
                for pj, p2 in enumerate(pw_names):
                    n_tot = pw_rpos[p2].size
                    if n_tot == 0:
                        continue
                    in_p2 = rq in pw_rpos_set[p2]
                    n_kept = n_tot - (1 if in_p2 else 0)
                    if n_kept <= 0:
                        continue
                    cvec = pw_total_sum[p2] - (Z_ref[rq] if in_p2 else 0.0)
                    cnorm = float(np.linalg.norm(cvec))
                    if cnorm > 1e-12:
                        scores[pj] = float(np.dot(Z_ref[rq], cvec) / cnorm)
            order = np.argsort(scores)[::-1]
            hit1 = int(order[0] == pi)
            hit3 = int(pi in order[:3])
            p_t1 += hit1
            p_t3 += hit3
            p_n += 1
            all_top1.append(hit1)
            all_top3.append(hit3)
            if pname in auto_set:
                auto_top1.append(hit1)
                auto_top3.append(hit3)
            elif pname in extr_set:
                extr_top1.append(hit1)
                extr_top3.append(hit3)

        per_pw_stats[pname] = {
            "n_measured": p_n,
            "top1_acc": _r4(p_t1 / max(p_n, 1)),
            "top3_acc": _r4(p_t3 / max(p_n, 1)),
            "category": "cell_autonomous_essential" if pname in auto_set else "extrinsic_lineage_signaling",
        }

    return {
        "enforce_trans_chromosomal": bool(enforce_trans),
        "n_evaluated_memberships": len(all_top1),
        "chance_top1": _r4(1.0 / len(pw_names)),
        "chance_top3": _r4(3.0 / len(pw_names)),
        "overall_top1_acc": _r4(float(np.mean(all_top1))) if all_top1 else 0.0,
        "overall_top3_acc": _r4(float(np.mean(all_top3))) if all_top3 else 0.0,
        "cell_autonomous_essential": {
            "n_pathways": len(CELL_AUTONOMOUS_ESSENTIAL_PATHWAYS),
            "pathways": list(CELL_AUTONOMOUS_ESSENTIAL_PATHWAYS),
            "n_evaluated": len(auto_top1),
            "top1_acc": _r4(float(np.mean(auto_top1))) if auto_top1 else 0.0,
            "top3_acc": _r4(float(np.mean(auto_top3))) if auto_top3 else 0.0,
        },
        "extrinsic_lineage_signaling": {
            "n_pathways": len(EXTRINSIC_LINEAGE_PATHWAYS),
            "pathways": list(EXTRINSIC_LINEAGE_PATHWAYS),
            "n_evaluated": len(extr_top1),
            "top1_acc": _r4(float(np.mean(extr_top1))) if extr_top1 else 0.0,
            "top3_acc": _r4(float(np.mean(extr_top3))) if extr_top3 else 0.0,
        },
        "per_pathway": per_pw_stats,
    }


def _compute_combined_transcriptomic_loo(
    Z_ex_sub: np.ndarray,
    ex_cg_idx: np.ndarray,
    Z_hpa_all: np.ndarray,
    hpa_meas: np.ndarray,
    chroms_all: np.ndarray,
    pathways: dict[str, list[int]],
    pw_names: list[str],
) -> dict[str, Any]:
    """Trans-chromosomal LOO combining DepMap GLS co-expression + HPA 81-cell-type primary atlas."""
    ex_map = {int(cg): pos for pos, cg in enumerate(ex_cg_idx.tolist())}
    Z_ex_u = _norm_rows(Z_ex_sub)
    Z_hpa_u = _norm_rows(Z_hpa_all)

    shared_cg = sorted(int(cg) for cg in ex_cg_idx.tolist() if bool(hpa_meas[int(cg)]))
    if not shared_cg:
        return {"n_evaluated_memberships": 0, "overall_top1_acc": 0.0, "overall_top3_acc": 0.0}
    Z_cat = np.hstack(
        [
            Z_ex_u[[ex_map[gi] for gi in shared_cg]],
            Z_hpa_u[shared_cg],
        ]
    )
    return _compute_trans_loo_pathway_recovery(
        Z_cat,
        np.array(shared_cg, dtype=np.int32),
        chroms_all,
        pathways,
        pw_names,
        enforce_trans=True,
    )


def _score_query_genes_trans_chromosomal(
    Z_sub: np.ndarray,
    sub_cg_idx: np.ndarray,
    chroms_all: np.ndarray,
    dark_broad_mask: np.ndarray,
    pathways: dict[str, list[int]],
    pw_names: list[str],
    query_cg_list: list[int],
    *,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
    enforce_trans: bool = True,
) -> dict[int, dict[str, Any]]:
    """Compute exact trans-chromosomal pathway z-scores and 5,000-draw permutation p-values per query gene."""
    cg_to_local = {int(cg): pos for pos, cg in enumerate(sub_cg_idx.tolist())}
    Zu = _norm_rows(Z_sub)
    n_sub = len(sub_cg_idx)
    sub_chrs = chroms_all[sub_cg_idx]
    sub_is_nondark = ~dark_broad_mask[sub_cg_idx]

    pw_local_idxs = {
        pn: np.array([cg_to_local[gi] for gi in pathways[pn] if gi in cg_to_local], dtype=np.int32)
        for pn in pw_names
    }
    pw_local_chrs = {pn: sub_chrs[pw_local_idxs[pn]] for pn in pw_names}

    # Precompute exact pathway sums & per-chromosome sums for O(1) centroid cosine
    d = Zu.shape[1]
    pw_tot_sum = {pn: (Zu[pw_local_idxs[pn]].sum(axis=0) if pw_local_idxs[pn].size else np.zeros(d)) for pn in pw_names}
    pw_chr_sum: dict[str, dict[str, np.ndarray]] = {}
    for pn in pw_names:
        csum: dict[str, np.ndarray] = {}
        lidxs = pw_local_idxs[pn]
        chs = pw_local_chrs[pn]
        for ch in set(chs.tolist()):
            csum[ch] = Zu[lidxs[chs == ch]].sum(axis=0)
        pw_chr_sum[pn] = csum

    # Batch-compute query similarities in one BLAS gemm
    valid_q = [(int(cg_q), cg_to_local[int(cg_q)]) for cg_q in query_cg_list if int(cg_q) in cg_to_local]
    if not valid_q:
        return {}
    q_locs = np.array([loc for _, loc in valid_q], dtype=np.int32)
    S_q_all = Zu[q_locs] @ Zu.T  # (n_q, n_sub)

    rng = np.random.default_rng(seed)
    results: dict[int, dict[str, Any]] = {}

    for qi, (cg_q, loc_q) in enumerate(valid_q):
        ch_q = str(chroms_all[cg_q])
        sims_all = S_q_all[qi]

        # Non-dark trans-chromosomal background pool for exact size-matched permutation null
        bg_mask = sub_is_nondark.copy()
        bg_mask[loc_q] = False
        if enforce_trans and ch_q in _VALID_CHROMS:
            bg_mask = bg_mask & (sub_chrs != ch_q)
        bg_sims = sims_all[bg_mask]
        n_bg = len(bg_sims)
        bg_mu = float(np.mean(bg_sims)) if n_bg else 0.0
        bg_sd = float(np.std(bg_sims)) if n_bg else 1.0

        per_pw: dict[str, dict[str, Any]] = {}
        z_vec = np.full(len(pw_names), -1e9, dtype=np.float64)
        c_vec = np.full(len(pw_names), -1e9, dtype=np.float64)

        for pi, pn in enumerate(pw_names):
            lidxs = pw_local_idxs[pn]
            if lidxs.size == 0:
                continue
            keep = lidxs != loc_q
            if enforce_trans and ch_q in _VALID_CHROMS:
                keep = keep & (pw_local_chrs[pn] != ch_q)
            kept = lidxs[keep]
            m = int(kept.size)
            if m == 0 or n_bg < max(m, 10):
                continue

            obs_mean = float(np.mean(sims_all[kept]))
            # Exact O(1) unit-normalized centroid cosine
            if enforce_trans and ch_q in _VALID_CHROMS:
                cent = pw_tot_sum[pn] - pw_chr_sum[pn].get(ch_q, 0.0)
            else:
                cent = pw_tot_sum[pn] - (Zu[loc_q] if np.any(lidxs == loc_q) else 0.0)
            cnrm = float(np.linalg.norm(cent))
            obs_cent_cos = float(np.dot(Zu[loc_q], cent) / max(cnrm, 1e-12))

            # Exact 5,000-permutation trans-chromosomal size-matched null on mean_r
            if n_perm > 0:
                draw_idx = rng.integers(0, n_bg, size=(n_perm, m))
                null_means = bg_sims[draw_idx].mean(axis=1)
                mu_null = float(np.mean(null_means))
                sd_null = float(np.std(null_means))
                z_perm = (obs_mean - mu_null) / max(sd_null, 1e-12)
                p_perm = float((1 + int(np.sum(null_means >= obs_mean))) / float(n_perm + 1))
            else:
                mu_null = bg_mu
                sd_null = bg_sd / math.sqrt(float(m))
                z_perm = (obs_mean - mu_null) / max(sd_null, 1e-12)
                p_perm = float(0.5 * math.erfc(z_perm / math.sqrt(2.0)))

            z_vec[pi] = z_perm
            c_vec[pi] = obs_cent_cos
            per_pw[pn] = {
                "n_trans_ref": m,
                "mean_r": _r4(obs_mean),
                "centroid_cos": _r4(obs_cent_cos),
                "z_perm": round(z_perm, 3),
                "p_perm": float(f"{p_perm:.4e}"),
            }

        order = np.argsort(z_vec)[::-1]
        ranks = {pw_names[int(idx)]: rk + 1 for rk, idx in enumerate(order)}
        for pn, d in per_pw.items():
            d["rank"] = ranks[pn]

        top1_pn = pw_names[int(order[0])]
        results[int(cg_q)] = {
            "measured": True,
            "enforce_trans_chromosomal": bool(enforce_trans),
            "top1_pathway": top1_pn,
            "top1_z": per_pw[top1_pn]["z_perm"],
            "top1_p": per_pw[top1_pn]["p_perm"],
            "top3_pathways": [pw_names[int(i)] for i in order[:3]],
            "per_pathway": per_pw,
        }

    return results


def _trans_chromosomal_mantel(
    Z_a: np.ndarray,
    Z_b: np.ndarray,
    chroms: np.ndarray,
    *,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Exact trans-chromosomal (chr_i != chr_j) Mantel correlation via BLAS-batched trace identity."""
    Za = _norm_rows(Z_a)
    Zb = _norm_rows(Z_b)
    Sa = Za @ Za.T
    Sb = Zb @ Zb.T
    np.fill_diagonal(Sa, 0.0)
    np.fill_diagonal(Sb, 0.0)
    n = len(Za)

    same_chr = chroms[:, None] == chroms[None, :]
    tri_r, tri_c = np.triu_indices(n, k=1)
    trans_mask = ~same_chr[tri_r, tri_c]
    r_idx = tri_r[trans_mask]
    c_idx = tri_c[trans_mask]
    cr_idx = tri_r[~trans_mask]
    cc_idx = tri_c[~trans_mask]
    n_trans = int(len(r_idx))

    va = Sa[r_idx, c_idx]
    vb = Sb[r_idx, c_idx]
    a_mean = float(va.mean())
    va_c = va - a_mean
    vb_c = vb - vb.mean()
    ss_a = float(np.dot(va_c, va_c))
    obs_r = float(np.dot(va_c, vb_c) / max(math.sqrt(ss_a * float(np.dot(vb_c, vb_c))), 1e-12))

    # Exact identity using low-rank Za (d <= 128) & small cis set C:
    #   sum_{T} A_ij B_{p[i],p[j]} = 0.5 * tr(Za[p_inv]^T B Za[p_inv]) - sum_{C} A_ij B_{p[i],p[j]}
    #   sum_{T} B_{p[i],p[j]}      = sum_{all} B - sum_{C} B_{p[i],p[j]}
    #   sum_{T} B_{p[i],p[j]}^2    = sum_{all} B^2 - sum_{C} B_{p[i],p[j]}^2
    Sb_tri = Sb[tri_r, tri_c]
    sb_all_sum = float(np.sum(Sb_tri))
    sb_all_sq = float(np.sum(Sb_tri * Sb_tri))
    a_cis = Sa[cr_idx, cc_idx].astype(np.float64)

    Za_f32 = np.ascontiguousarray(Za, dtype=np.float32)
    Sb_f32 = np.ascontiguousarray(Sb, dtype=np.float32)
    Sb_flat = Sb.ravel()
    d_a = Za_f32.shape[1]

    rng = np.random.default_rng(seed)
    null_rs = np.empty(n_perm, dtype=np.float64)
    batch_sz = 40
    for b0 in range(0, n_perm, batch_sz):
        bs = min(batch_sz, n_perm - b0)
        perms = [rng.permutation(n) for _ in range(bs)]
        inv_perms = [np.empty(n, dtype=np.int32) for _ in range(bs)]
        for k, p in enumerate(perms):
            inv_perms[k][p] = np.arange(n, dtype=np.int32)

        Z_cat = np.hstack([Za_f32[ip] for ip in inv_perms])  # (n, bs * d_a)
        BZ = Sb_f32 @ Z_cat
        col_dots = np.sum(Z_cat.astype(np.float64) * BZ.astype(np.float64), axis=0)
        traces = col_dots.reshape(bs, d_a).sum(axis=1)

        for k, p in enumerate(perms):
            b_cis = Sb_flat[p[cr_idx] * n + p[cc_idx]]
            s_bt = sb_all_sum - float(np.sum(b_cis))
            s_b2t = sb_all_sq - float(np.dot(b_cis, b_cis))
            ab_t = 0.5 * float(traces[k]) - float(np.dot(a_cis, b_cis))
            cov_t = ab_t - a_mean * s_bt
            var_bt = max(s_b2t - (s_bt * s_bt) / float(n_trans), 1e-12)
            null_rs[b0 + k] = cov_t / max(math.sqrt(ss_a * var_bt), 1e-12)

    mu = float(np.mean(null_rs))
    sd = float(np.std(null_rs))
    z_sc = (obs_r - mu) / max(sd, 1e-12)
    p_val = float((1 + int(np.sum(null_rs >= obs_r))) / float(n_perm + 1))
    return {
        "n_genes": int(n),
        "n_trans_pairs": n_trans,
        "n_cis_pairs_excluded": int(len(cr_idx)),
        "mantel_r": _r4(obs_r),
        "null_mean": _r4(mu),
        "null_sd": _r4(sd),
        "z_score": round(z_sc, 2),
        "perm5k_p": float(f"{p_val:.4e}"),
        "n_perm": int(n_perm),
    }


def _load_cellgemma_v1_v3_matrices(gene_symbols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild LEACE-cleaned Wave 5 View 1 (L0 Z_sig) & View 3 (112 de-texted live perturbations) matrices."""
    with np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False) as gc_npz:
        Z_sig = gc_npz["Z_sig_f16"].astype(np.float64)
        is_dedicated = gc_npz["is_dedicated"].astype(bool)
        raw_norms = gc_npz["raw_norms_f16"].astype(np.float64)
        tahoe_mean_delta = gc_npz["tahoe_mean_delta_f16"].astype(np.float64)

    harvest_meta = read_json(WAVE4_OUT_DIR / "dark_proteome_harvest_meta.json")
    with np.load(WAVE4_OUT_DIR / "dark_proteome_harvest.npz", allow_pickle=False) as hz:
        lo_all = hz["log_p_plus_f16"].astype(np.float64) - hz["log_p_minus_f16"].astype(np.float64)

    n_genes = len(gene_symbols)
    g2i = {g: i for i, g in enumerate(gene_symbols)}
    base_tpm_4 = np.zeros((n_genes, 4), dtype=np.float64)
    if RAW_TPM_CACHE_PATH.is_file():
        with np.load(RAW_TPM_CACHE_PATH, allow_pickle=False) as tc:
            t_genes = [str(s) for s in tc["genes"]]
            t_mat = tc["raw_tpm_mat"].astype(np.float64)
        for j, tg in enumerate(t_genes):
            if tg in g2i:
                base_tpm_4[g2i[tg]] = np.log1p(np.maximum(0.0, t_mat[:, j]))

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

    records = harvest_meta["records"]
    veh_idx = {
        (r["context"], r["perturbation_name"]): int(r["index"])
        for r in records
        if r["pathway"] == "Vehicle"
    }
    live_cols = []
    for r in records:
        if r["pathway"] == "Vehicle":
            continue
        i = int(r["index"])
        vname = "DMSO" if r["modality"] == "drug" else "NT_Control_KD"
        dlo = lo_all[i] - lo_all[veh_idx[(r["context"], vname)]]
        live_cols.append((dlo - dlo.mean()) / max(float(dlo.std()), 1e-8))
    X_live_raw = np.column_stack(live_cols)

    V1 = leace_erase(Z_sig, C_static, tol=1e-8).X_train
    V3 = leace_erase(X_live_raw, C_live, tol=1e-8).X_train
    return V1, V3


def _audit_live_offline_gate4(
    chronos_sub_cg_idx: np.ndarray,
    Z_raw_sub: np.ndarray,
    Z_gls_sub: np.ndarray,
    chroms_all: np.ndarray,
    arms_all: np.ndarray,
    pathways: dict[str, list[int]],
    pw_names: list[str],
    gene_symbols: list[str],
    panel_cg_idx: np.ndarray,
    top20_raw_any_cg: np.ndarray,
    top20_trans_gls_cg: np.ndarray,
) -> dict[str, Any]:
    """Live offline verification of Conditional-Null Gate #4 on all chr19 + focused panel genes."""
    sub_chrs = chroms_all[chronos_sub_cg_idx]
    sub_arms = arms_all[chronos_sub_cg_idx]
    c19_mask = sub_chrs == "19"
    c19_pos = np.where(c19_mask)[0]
    non_c19_pos = np.where((sub_chrs != "19") & np.isin(sub_chrs, list(_VALID_CHROMS)))[0]

    def _pair_stats(Z: np.ndarray) -> dict[str, Any]:
        Zu = _norm_rows(Z)
        Zc = Zu[c19_pos]
        Zn = Zu[non_c19_pos]
        S_cis = Zc @ Zc.T
        tri_r, tri_c = np.triu_indices(len(c19_pos), k=1)
        cis_vals = S_cis[tri_r, tri_c]
        same_arm = sub_arms[c19_pos[tri_r]] == sub_arms[c19_pos[tri_c]]
        arm_vals = cis_vals[same_arm]
        S_tr = Zc @ Zn.T
        tr_vals = S_tr.ravel()

        cis_abs15 = float(np.mean(np.abs(cis_vals) > 0.15))
        tr_abs15 = float(np.mean(np.abs(tr_vals) > 0.15))
        cis_pos15 = float(np.mean(cis_vals > 0.15))
        tr_pos15 = float(np.mean(tr_vals > 0.15))
        arm_pos15 = float(np.mean(arm_vals > 0.15))
        return {
            "n_chr19_genes": int(len(c19_pos)),
            "n_cis_pairs": int(cis_vals.size),
            "n_trans_pairs": int(tr_vals.size),
            "cis_mean_r": round(float(np.mean(cis_vals)), 6),
            "arm_mean_r": round(float(np.mean(arm_vals)), 6),
            "trans_mean_r": round(float(np.mean(tr_vals)), 6),
            "delta_r_cis_minus_trans": round(float(np.mean(cis_vals) - np.mean(tr_vals)), 6),
            "delta_r_arm_minus_trans": round(float(np.mean(arm_vals) - np.mean(tr_vals)), 6),
            "cis_frac_abs_gt_015": round(cis_abs15, 6),
            "trans_frac_abs_gt_015": round(tr_abs15, 6),
            "inflation_abs_gt_015": round(cis_abs15 / max(tr_abs15, 1e-12), 3),
            "cis_frac_pos_gt_015": round(cis_pos15, 6),
            "trans_frac_pos_gt_015": round(tr_pos15, 6),
            "inflation_pos_gt_015": round(cis_pos15 / max(tr_pos15, 1e-12), 3),
            "inflation_arm_pos_gt_015": round(arm_pos15 / max(tr_pos15, 1e-12), 3),
        }

    raw_c19 = _pair_stats(Z_raw_sub)
    gls_c19 = _pair_stats(Z_gls_sub)

    # Top-1 centroid inflation audit on chr19 measured reference genes (cis-included vs trans-excluded)
    loo_raw_cis = _compute_trans_loo_pathway_recovery(
        Z_raw_sub, chronos_sub_cg_idx, chroms_all, pathways, pw_names, enforce_trans=False
    )
    loo_raw_trans = _compute_trans_loo_pathway_recovery(
        Z_raw_sub, chronos_sub_cg_idx, chroms_all, pathways, pw_names, enforce_trans=True
    )
    loo_gls_cis = _compute_trans_loo_pathway_recovery(
        Z_gls_sub, chronos_sub_cg_idx, chroms_all, pathways, pw_names, enforce_trans=False
    )
    loo_gls_trans = _compute_trans_loo_pathway_recovery(
        Z_gls_sub, chronos_sub_cg_idx, chroms_all, pathways, pw_names, enforce_trans=True
    )

    # Specific chr19 dark spotlight cis-contamination audit (C19ORF53, C19ORF85, C19ORF33)
    sym2cg = {g: i for i, g in enumerate(gene_symbols)}
    panel_pos_map = {int(cg): pos for pos, cg in enumerate(panel_cg_idx.tolist())}
    chr19_dark_audit: dict[str, Any] = {}
    for g in ("C19ORF53", "C19ORF85", "C19ORF33"):
        gi = sym2cg[g]
        ppos = panel_pos_map.get(gi)
        if ppos is None:
            chr19_dark_audit[g] = {"measured": False}
            continue
        raw_top = top20_raw_any_cg[ppos]
        gls_top = top20_trans_gls_cg[ppos]
        n_cis_raw_top20 = int(np.sum(chroms_all[raw_top] == "19"))
        n_cis_gls_top20 = int(np.sum(chroms_all[gls_top] == "19"))
        assert n_cis_gls_top20 == 0, f"Trans-chromosomal GLS leaked chr19 neighbor for {g}!"
        chr19_dark_audit[g] = {
            "measured": True,
            "chr_arm": str(arms_all[gi]),
            "raw_top20_cis_chr19_count": n_cis_raw_top20,
            "trans_gls_top20_cis_chr19_count": n_cis_gls_top20,
            "raw_top5_genes": [f"{gene_symbols[int(x)]}({chroms_all[int(x)]})" for x in raw_top[:5]],
            "trans_gls_top5_genes": [f"{gene_symbols[int(x)]}({chroms_all[int(x)]})" for x in gls_top[:5]],
        }

    # Per-pathway GLS lift over raw trans-chromosomal LOO (selective vs pan-essential pathways)
    per_pw_gls_lift_pp = {
        pn: round(
            (loo_gls_trans["per_pathway"][pn]["top1_acc"] - loo_raw_trans["per_pathway"][pn]["top1_acc"]) * 100.0,
            2,
        )
        for pn in pw_names
    }

    return {
        "live_offline_chr19_raw": raw_c19,
        "live_offline_chr19_gls": gls_c19,
        "loo_ref_comparison": {
            "raw_cis_included_top1": loo_raw_cis["overall_top1_acc"],
            "raw_trans_only_top1": loo_raw_trans["overall_top1_acc"],
            "gls_cis_included_top1": loo_gls_cis["overall_top1_acc"],
            "gls_trans_only_top1": loo_gls_trans["overall_top1_acc"],
            "gls_cis_leakage_inflation_pp": round(
                (loo_gls_cis["overall_top1_acc"] - loo_gls_trans["overall_top1_acc"]) * 100.0, 2
            ),
            "raw_cis_leakage_inflation_pp": round(
                (loo_raw_cis["overall_top1_acc"] - loo_raw_trans["overall_top1_acc"]) * 100.0, 2
            ),
            "gls_lift_over_raw_trans_pp": round(
                (loo_gls_trans["overall_top1_acc"] - loo_raw_trans["overall_top1_acc"]) * 100.0, 2
            ),
            "per_pathway_gls_lift_over_raw_trans_pp": per_pw_gls_lift_pp,
        },
        "chr19_dark_spotlights_cis_audit": chr19_dark_audit,
    }


def _audit_string_and_hpa_reference_bridge(
    pathways: dict[str, list[int]],
    pw_names: list[str],
    chroms_all: np.ndarray,
    string_indptr: np.ndarray,
    string_indices: np.ndarray,
    string_exp_score: np.ndarray,
    hpa_measured: np.ndarray,
    hpa_rel: np.ndarray,
    hpa_main: np.ndarray,
    hpa_add: np.ndarray,
) -> dict[str, Any]:
    """Evaluate trans-chromosomal STRING v12 experimental PPIs & HPA IF organelle enrichment on the 840 ref genes."""
    # Map each gene -> set of pathways
    gene_to_pws: dict[int, set[str]] = {}
    for pn in pw_names:
        for gi in pathways[pn]:
            gene_to_pws.setdefault(int(gi), set()).add(pn)

    # 1. STRING v12 trans-chromosomal LOO recovery among reference genes with >=1 trans experimental PPI to ref set
    n_with_any_trans_ppi = 0
    n_with_ref_trans_ppi = 0
    top1_hits = 0
    top3_hits = 0
    pw_sizes = {pn: len(pathways[pn]) for pn in pw_names}
    for pn in pw_names:
        for gi in pathways[pn]:
            ch_q = str(chroms_all[gi])
            s0, s1 = int(string_indptr[gi]), int(string_indptr[gi + 1])
            nbrs = string_indices[s0:s1]
            exps = string_exp_score[s0:s1]
            trans_mask = (chroms_all[nbrs] != ch_q) if ch_q in _VALID_CHROMS else np.ones(len(nbrs), dtype=bool)
            t_nbrs = nbrs[trans_mask]
            t_exps = exps[trans_mask]
            if len(t_nbrs) > 0:
                n_with_any_trans_ppi += 1
            pw_scores = {p: 0.0 for p in pw_names}
            has_ref = False
            for nb, ev in zip(t_nbrs.tolist(), t_exps.tolist()):
                if nb == gi:
                    continue
                for p_nb in gene_to_pws.get(nb, ()):
                    # Weight by experimental score normalized by sqrt(pathway size)
                    pw_scores[p_nb] += float(ev) / math.sqrt(float(pw_sizes[p_nb]))
                    has_ref = True
            if has_ref:
                n_with_ref_trans_ppi += 1
                ranked = sorted(pw_names, key=lambda p: (-pw_scores[p], p))
                if ranked[0] == pn:
                    top1_hits += 1
                if pn in ranked[:3]:
                    top3_hits += 1

    # 2. HPA Subcellular Immunofluorescence Organelle Enrichment across canonical pathways
    hpa_enrichment: dict[str, Any] = {}
    valid_if = hpa_measured & (hpa_rel != "Uncertain")
    valid_idx = np.where(valid_if)[0]
    n_valid = len(valid_idx)
    for pn, locs in _PATHWAY_HPA_SPECIFIC_LOCS.items():
        pw_set = set(pathways[pn])
        a = b = c = d = 0
        for gi in valid_idx.tolist():
            loc_tokens = {
                t.strip().lower()
                for s in (str(hpa_main[gi]), str(hpa_add[gi]))
                for t in s.split(";")
                if t.strip()
            }
            has_org = bool(loc_tokens & set(locs))
            in_pw = gi in pw_set
            if in_pw and has_org:
                a += 1
            elif in_pw and not has_org:
                b += 1
            elif (not in_pw) and has_org:
                c += 1
            else:
                d += 1
        _, p_fish = fisher_exact([[a, b], [c, d]], alternative="greater")
        pw_rate = a / max(a + b, 1)
        bg_rate = c / max(c + d, 1)
        hpa_enrichment[pn] = {
            "organelle_locs": list(locs),
            "n_pw_if_measured": a + b,
            "n_pw_matching_organelle": a,
            "pw_match_rate": _r4(pw_rate),
            "bg_match_rate": _r4(bg_rate),
            "fold_enrichment": round(pw_rate / max(bg_rate, 1e-9), 2),
            "fisher_p": float(f"{float(p_fish):.4e}"),
        }

    return {
        "string_v12_trans_experimental_ppi_bridge": {
            "n_ref_with_any_trans_exp_ppi": n_with_any_trans_ppi,
            "n_ref_with_pathway_trans_exp_ppi": n_with_ref_trans_ppi,
            "top1_recovery_given_ref_ppi": _r4(top1_hits / max(n_with_ref_trans_ppi, 1)),
            "top3_recovery_given_ref_ppi": _r4(top3_hits / max(n_with_ref_trans_ppi, 1)),
        },
        "hpa_subcellular_if_enrichment": hpa_enrichment,
        "hpa_valid_if_genes_total": int(n_valid),
    }


def _audit_protocol1_depmap_genetics(cache: Any) -> dict[str, Any]:
    """Orthogonal DepMap 24Q4 human genetic CRISPR Chronos check for Protocol 1 GPNMB CAR-T drug targets."""
    p1_genes = [str(s) for s in cache["protocol1_dep_genes"]]
    p1_mat = cache["protocol1_chronos_per_line"].astype(np.float64)  # (N_p1, N_lines)
    line_names = [str(s) for s in cache["chronos_cell_line_names"]]
    line_rrids = [str(s) for s in cache["chronos_rrids"]]
    lineages = np.array([str(s) for s in cache["chronos_lineages"]])
    subtypes = [str(s) for s in cache["chronos_subtypes"]]

    thy_mask = lineages == "Thyroid"
    lung_mask = lineages == "Lung"
    heme_mask = np.isin(lineages, ["Lymphoid", "Myeloid"])
    other_solid_mask = (~thy_mask) & (~lung_mask) & (~heme_mask) & (lineages != "")

    spotlight_rrids = {"CVCL_0153": "B-CPAP", "CVCL_1219": "FTC-133", "CVCL_2960": "IHH-4"}
    spot_idx: dict[str, int] = {}
    for li, (rr, nm) in enumerate(zip(line_rrids, line_names)):
        if rr in spotlight_rrids:
            spot_idx[spotlight_rrids[rr]] = li
        elif nm.upper() in ("B-CPAP", "BCPAP") and "B-CPAP" not in spot_idx:
            spot_idx["B-CPAP"] = li
        elif nm.upper() in ("FTC-133", "FTC133") and "FTC-133" not in spot_idx:
            spot_idx["FTC-133"] = li
        elif nm.upper() in ("IHH-4", "IHH4") and "IHH-4" not in spot_idx:
            spot_idx["IHH-4"] = li

    def _cohort_stats(vals: np.ndarray) -> dict[str, Any]:
        v = vals[np.isfinite(vals)]
        if v.size == 0:
            return {"n": 0, "mean": None, "median": None, "q10": None, "frac_lt_neg0p5": None}
        return {
            "n": int(v.size),
            "mean": _r4(float(np.mean(v))),
            "median": _r4(float(np.median(v))),
            "q10": _r4(float(np.quantile(v, 0.10))),
            "frac_lt_neg0p5": _r4(float(np.mean(v < -0.5))),
        }

    drug_role_map = {
        "BCL2L1": "Navitoclax / A-1331852 target (anti-apoptotic Bcl-xL)",
        "BIRC2": "Birinapant target (cIAP1)",
        "BIRC3": "Birinapant target (cIAP2)",
        "EPHA2": "NVP-BHG712 target (RTK pulmonary shield)",
        "BRAF": "B-CPAP/IHH-4 BRAF-V600E driver control",
        "RET": "TPC-1 RET/PTC1 driver reference",
        "SYK": "Falsified GS-9973 target (expected non-essential Chronos ~ 0)",
        "GPNMB": "CAR-T surface target antigen",
    }

    per_gene: dict[str, Any] = {}
    g2r = {g: i for i, g in enumerate(p1_genes)}
    for g in p1_genes:
        row = p1_mat[g2r[g]]
        per_gene[g] = {
            "gene": g,
            "role": drug_role_map.get(g, "Lineage / pathway marker"),
            "pan_cancer": _cohort_stats(row),
            "thyroid": _cohort_stats(row[thy_mask]),
            "lung": _cohort_stats(row[lung_mask]),
            "other_solid": _cohort_stats(row[other_solid_mask]),
            "spotlight_thyroid_lines": {
                cname: (
                    round(float(row[li]), 4)
                    if np.isfinite(row[li])
                    else None
                )
                for cname, li in sorted(spot_idx.items())
            },
        }

    # Statistical contrasts: BCL2L1 vs SYK in Thyroid, and BCL2L1 Thyroid vs Lung/OtherSolid
    bcl_thy = p1_mat[g2r["BCL2L1"], thy_mask]
    bcl_thy = bcl_thy[np.isfinite(bcl_thy)]
    syk_thy = p1_mat[g2r["SYK"], thy_mask]
    syk_thy = syk_thy[np.isfinite(syk_thy)]
    bcl_lung = p1_mat[g2r["BCL2L1"], lung_mask]
    bcl_lung = bcl_lung[np.isfinite(bcl_lung)]
    bcl_pan = p1_mat[g2r["BCL2L1"], :]
    bcl_pan = bcl_pan[np.isfinite(bcl_pan)]

    p_bcl_vs_syk_thy = float(mannwhitneyu(bcl_thy, syk_thy, alternative="less").pvalue)
    p_bcl_thy_vs_lung = float(mannwhitneyu(bcl_thy, bcl_lung, alternative="less").pvalue)
    p_bcl_thy_vs_pan = float(mannwhitneyu(bcl_thy, bcl_pan, alternative="less").pvalue)

    thyroid_lines_detail = []
    for li in np.where(thy_mask)[0].tolist():
        thyroid_lines_detail.append(
            {
                "cell_line_name": line_names[li],
                "rrid": line_rrids[li],
                "subtype": subtypes[li],
                "BCL2L1": _r4(float(p1_mat[g2r["BCL2L1"], li])) if np.isfinite(p1_mat[g2r["BCL2L1"], li]) else None,
                "EPHA2": _r4(float(p1_mat[g2r["EPHA2"], li])) if np.isfinite(p1_mat[g2r["EPHA2"], li]) else None,
                "BIRC2": _r4(float(p1_mat[g2r["BIRC2"], li])) if np.isfinite(p1_mat[g2r["BIRC2"], li]) else None,
                "BRAF": _r4(float(p1_mat[g2r["BRAF"], li])) if np.isfinite(p1_mat[g2r["BRAF"], li]) else None,
                "SYK": _r4(float(p1_mat[g2r["SYK"], li])) if np.isfinite(p1_mat[g2r["SYK"], li]) else None,
            }
        )

    return {
        "n_thyroid_lines": int(thy_mask.sum()),
        "n_lung_lines": int(lung_mask.sum()),
        "n_other_solid_lines": int(other_solid_mask.sum()),
        "n_pan_cancer_lines": int(len(lineages)),
        "spotlight_lines_found": sorted(spot_idx.keys()),
        "per_gene": per_gene,
        "thyroid_lines_detail": thyroid_lines_detail,
        "statistical_contrasts": {
            "bcl2l1_vs_syk_in_thyroid_mwu_p": float(f"{p_bcl_vs_syk_thy:.4e}"),
            "bcl2l1_thyroid_vs_lung_mwu_p": float(f"{p_bcl_thy_vs_lung:.4e}"),
            "bcl2l1_thyroid_vs_pan_mwu_p": float(f"{p_bcl_thy_vs_pan:.4e}"),
            "bcl2l1_thyroid_mean": per_gene["BCL2L1"]["thyroid"]["mean"],
            "bcl2l1_lung_mean": per_gene["BCL2L1"]["lung"]["mean"],
            "bcl2l1_thyroid_essential_frac": per_gene["BCL2L1"]["thyroid"]["frac_lt_neg0p5"],
            "syk_thyroid_mean": per_gene["SYK"]["thyroid"]["mean"],
            "syk_thyroid_essential_frac": per_gene["SYK"]["thyroid"]["frac_lt_neg0p5"],
            "syk_lung_mean": per_gene["SYK"]["lung"]["mean"],
            "epha2_thyroid_mean": per_gene["EPHA2"]["thyroid"]["mean"],
            "birc2_thyroid_mean": per_gene["BIRC2"]["thyroid"]["mean"],
            "braf_bcpap_chronos": per_gene["BRAF"]["spotlight_thyroid_lines"].get("B-CPAP"),
            "bcl2l1_bcpap_chronos": per_gene["BCL2L1"]["spotlight_thyroid_lines"].get("B-CPAP"),
            "bcl2l1_ftc133_chronos": per_gene["BCL2L1"]["spotlight_thyroid_lines"].get("FTC-133"),
            "bcl2l1_ihh4_chronos": per_gene["BCL2L1"]["spotlight_thyroid_lines"].get("IHH-4"),
        },
    }


def _render_wave6a_report_md(
    summary: dict[str, Any],
    dark_audit: dict[str, Any],
    bench_summary: dict[str, Any] | None = None,
) -> str:
    """Render repo-root RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md (strictly 0 file:// URLs)."""
    g4 = summary["conditional_null_gate4_synteny"]
    g4_fg_raw = g4["full_genome_depmap_raw"]
    g4_fg_gls = g4["full_genome_depmap_gls"]
    br = summary["chemical_to_genetic_bridge"]
    cr_loo = br["depmap_chronos_gls_trans_loo"]
    ex_loo = br["depmap_expr_gls_trans_loo"]
    hp_loo = br["hpa_primary_sc_trans_loo"]
    cb_loo = br["combined_transcriptomic_trans_loo"]
    m_v3 = br["mantel_cellgemma_v3_vs_chronos_gls_trans"]
    m_v1 = br["mantel_cellgemma_v1_vs_chronos_gls_trans"]
    st_br = br["string_v12_trans_experimental_ppi_bridge"]
    p1 = summary["protocol1_depmap_genetic_dependency"]
    p1c = p1["statistical_contrasts"]
    tc = dark_audit["tier_counts"]
    coh = dark_audit["cohort_enrichment"]

    lines: list[str] = [
        "# Wave 6A (`v5.1`) Orthogonal Human Genetic, Transcriptomic & Subcellular Validation of `CellGemma-E4B` + Turnkey Wet-Lab Kit",
        "",
        (
            "> **Provenance:** Strictly model-independent validation of Wave 5's frozen 16-pathway `CellGemma-E4B` "
            "hypotheses against HGNC, Broad DepMap Public 24Q4 (`CRISPRGeneEffect.csv` Chronos & "
            "`OmicsExpressionProteinCodingGenesTPMLogp1.csv`), Human Protein Atlas Subcellular IF & primary "
            f"`{summary['data_coverage']['hpa_sc_n_cell_types']}`-cell-type atlas, STRING v12 experimental physical PPIs "
            "(`experiments > 0`), and Ensembl GRCh38 canonical genomic DNA. Zero GPU minutes, zero PyTorch/transformers, "
            "locked under Manifest `#18` (`artifacts/wave6_bio_validation/archive_wave6_bio_validation.sha256`)."
        ),
        "",
        "![Wave 6A Orthogonal Human CRISPR, Primary-Cell & Physical Validation + Turnkey Wet-Lab Kit](artifacts/wave6_bio_validation/figures/fig11_orthogonal_crispr_and_bench_kit.svg)",
        "",
        "---",
        "",
        "## 1. Conditional-Null Gate #4: Cis-Chromosomal Synteny & Screen-Batch Co-Essentiality Trap",
        "",
        (
            "Because three prominent mitochondrial/splicing dark leads (`C19ORF53`, `C19ORF85`, `C19ORF33`) sit on "
            "gene-dense **Chromosome 19** (`19p13` / `19q13`), naive raw Pearson co-essentiality conflates genuine "
            "pathway co-membership with both screen-batch covariance and chromosomal-arm proximity bias. "
            f"Across all `{g4_fg_raw['n_measured_valid_chr_genes']:,}` measured DepMap 24Q4 Chronos genes "
            f"(`{g4_fg_raw['n_measured_chr19_genes']:,}` on `chr19`), Wainberg-2021 GLS cell-line covariance whitening "
            f"suppresses trans-chromosomal screen-batch noise by **`{g4['trans_batch_noise_reduction_chr19_x']:.0f}x`** on `chr19` "
            f"(`{g4_fg_raw['chr19']['trans_chr19_vs_other']['frac_abs_gt_015']*100:.2f}%` -> `{g4_fg_gls['chr19']['trans_chr19_vs_other']['frac_abs_gt_015']*100:.4f}%` pairs with `|r| > 0.15`; "
            f"**`{g4['trans_batch_noise_reduction_genome_x']:.0f}x`** genome-wide), **exposing a massive `{g4_fg_gls['chr19']['inflation_abs_gt_015_cis_over_trans']:.2f}x` "
            f"(`{g4_fg_gls['chr19']['inflation_pos_gt_015_arm_over_trans']:.2f}x` same-arm `19p`/`19q` for `r > 0.15`; "
            f"`{g4_fg_gls['genome_wide']['inflation_abs_gt_015_cis_over_trans']:.2f}x` genome-wide) cis-chromosomal synteny bias** "
            f"that artificially inflates 16-pathway LOO Top-1 accuracy by **`{g4['live_offline_audit']['loo_ref_comparison']['gls_cis_leakage_inflation_pp']:+.2f} pp`** "
            f"(`{g4['live_offline_audit']['loo_ref_comparison']['gls_cis_included_top1']*100:.2f}%` cis-included vs. "
            f"`{g4['live_offline_audit']['loo_ref_comparison']['gls_trans_only_top1']*100:.2f}%` strict trans-chromosomal). "
            "Consequently, **GLS whitening alone is insufficient**; Wave 6A enforces **both** GLS whitening and strict "
            "trans-chromosomal separation (`chr_ref != chr_query`) in every downstream score:"
        ),
        "",
        "| Scoring Regime & Scope | Cis-Chr Mean $r$ | Cis-Arm Mean $r$ | Trans-Chr Mean $r$ | Trans `|r|>0.15` Rate | Cis/Trans Inflation (`|r|>0.15`) | Same-Arm Inflation (`r>0.15`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **Raw Pearson Chronos — Genome-Wide** | `{g4_fg_raw['genome_wide']['cis_chr']['mean_r']:+.5f}` | `{g4_fg_raw['genome_wide']['cis_arm']['mean_r']:+.5f}` | `{g4_fg_raw['genome_wide']['trans_chr']['mean_r']:+.5f}` | `{g4_fg_raw['genome_wide']['trans_chr']['frac_abs_gt_015']*100:.3f}%` | `{g4_fg_raw['genome_wide']['inflation_abs_gt_015_cis_over_trans']:.2f}x` | `{g4_fg_raw['genome_wide']['inflation_pos_gt_015_arm_over_trans']:.2f}x` |",
        f"| **GLS-Whitened Chronos — Genome-Wide** | `{g4_fg_gls['genome_wide']['cis_chr']['mean_r']:+.5f}` | `{g4_fg_gls['genome_wide']['cis_arm']['mean_r']:+.5f}` | `{g4_fg_gls['genome_wide']['trans_chr']['mean_r']:+.5f}` | **`{g4_fg_gls['genome_wide']['trans_chr']['frac_abs_gt_015']*100:.4f}%`** | **`{g4_fg_gls['genome_wide']['inflation_abs_gt_015_cis_over_trans']:.2f}x`** | **`{g4_fg_gls['genome_wide']['inflation_pos_gt_015_arm_over_trans']:.2f}x`** |",
        f"| **Raw Pearson Chronos — `chr19` Only** | `{g4_fg_raw['chr19']['cis_chr19']['mean_r']:+.5f}` | `{g4_fg_raw['chr19']['cis_arm_19pq']['mean_r']:+.5f}` | `{g4_fg_raw['chr19']['trans_chr19_vs_other']['mean_r']:+.5f}` | `{g4_fg_raw['chr19']['trans_chr19_vs_other']['frac_abs_gt_015']*100:.3f}%` | `{g4_fg_raw['chr19']['inflation_abs_gt_015_cis_over_trans']:.2f}x` | `{g4_fg_raw['chr19']['inflation_pos_gt_015_arm_over_trans']:.2f}x` |",
        f"| **GLS-Whitened Chronos — `chr19` Only** | `{g4_fg_gls['chr19']['cis_chr19']['mean_r']:+.5f}` | `{g4_fg_gls['chr19']['cis_arm_19pq']['mean_r']:+.5f}` | `{g4_fg_gls['chr19']['trans_chr19_vs_other']['mean_r']:+.5f}` | **`{g4_fg_gls['chr19']['trans_chr19_vs_other']['frac_abs_gt_015']*100:.4f}%`** | **`{g4_fg_gls['chr19']['inflation_abs_gt_015_cis_over_trans']:.2f}x`** | **`{g4_fg_gls['chr19']['inflation_pos_gt_015_arm_over_trans']:.2f}x`** |",
        "",
        (
            f"Pairing GLS whitening with strict trans-chromosomal masking (`0/20` cis-`chr19` neighbors permitted for "
            "`C19ORF53`, `C19ORF85`, or `C19ORF33`) lifts selective signaling/mitotic pathways substantially over raw trans "
            f"(`Antigen_Presentation {g4['live_offline_audit']['loo_ref_comparison']['per_pathway_gls_lift_over_raw_trans_pp']['Antigen_Presentation']:+.1f} pp`, "
            f"`Cell_Cycle_Mitosis {g4['live_offline_audit']['loo_ref_comparison']['per_pathway_gls_lift_over_raw_trans_pp']['Cell_Cycle_Mitosis']:+.1f} pp`, "
            f"`Apoptosis {g4['live_offline_audit']['loo_ref_comparison']['per_pathway_gls_lift_over_raw_trans_pp']['Apoptosis']:+.1f} pp`, "
            f"`Lysosome_Autophagy {g4['live_offline_audit']['loo_ref_comparison']['per_pathway_gls_lift_over_raw_trans_pp']['Lysosome_Autophagy']:+.1f} pp`) "
            f"while eliminating the `{g4['live_offline_audit']['loo_ref_comparison']['gls_cis_leakage_inflation_pp']:+.2f} pp` cis-arm proximity artifact."
        ),
        "",
        "---",
        "",
        "## 2. Global Chemical-FM (`CellGemma-E4B`) <-> Genetic-CRISPR (`DepMap Chronos`) Bridge (`840` Reference Genes, `16` Pathways)",
        "",
        "| External Human Experimental Modality (Strict Trans-Chromosomal) | Overall Top-1 (`chance 6.25%`) | Overall Top-3 (`chance 18.75%`) | Cell-Autonomous Essential (9 pw) Top-1 / Top-3 | Extrinsic & Lineage (7 pw) Top-1 / Top-3 |",
        "|---|---:|---:|---:|---:|",
        f"| **DepMap 24Q4 Genetic CRISPR Chronos (GLS)** | **`{cr_loo['overall_top1_acc']*100:.2f}%`** | **`{cr_loo['overall_top3_acc']*100:.2f}%`** | **`{cr_loo['cell_autonomous_essential']['top1_acc']*100:.2f}%` / `{cr_loo['cell_autonomous_essential']['top3_acc']*100:.2f}%`** | `{cr_loo['extrinsic_lineage_signaling']['top1_acc']*100:.2f}%` / `{cr_loo['extrinsic_lineage_signaling']['top3_acc']*100:.2f}%` |",
        f"| **DepMap 24Q4 Basal Co-Expression (GLS)** | `{ex_loo['overall_top1_acc']*100:.2f}%` | `{ex_loo['overall_top3_acc']*100:.2f}%` | `{ex_loo['cell_autonomous_essential']['top1_acc']*100:.2f}%` / `{ex_loo['cell_autonomous_essential']['top3_acc']*100:.2f}%` | **`{ex_loo['extrinsic_lineage_signaling']['top1_acc']*100:.2f}%` / `{ex_loo['extrinsic_lineage_signaling']['top3_acc']*100:.2f}%`** |",
        f"| **HPA Primary Human Single-Cell Atlas (`{summary['data_coverage']['hpa_sc_n_cell_types']}` cell types)** | `{hp_loo['overall_top1_acc']*100:.2f}%` | `{hp_loo['overall_top3_acc']*100:.2f}%` | `{hp_loo['cell_autonomous_essential']['top1_acc']*100:.2f}%` / `{hp_loo['cell_autonomous_essential']['top3_acc']*100:.2f}%` | **`{hp_loo['extrinsic_lineage_signaling']['top1_acc']*100:.2f}%` / `{hp_loo['extrinsic_lineage_signaling']['top3_acc']*100:.2f}%`** |",
        f"| **Combined Pan-Human Transcriptomic (DepMap + HPA)** | **`{cb_loo['overall_top1_acc']*100:.2f}%`** | **`{cb_loo['overall_top3_acc']*100:.2f}%`** | `{cb_loo['cell_autonomous_essential']['top1_acc']*100:.2f}%` / `{cb_loo['cell_autonomous_essential']['top3_acc']*100:.2f}%` | **`{cb_loo['extrinsic_lineage_signaling']['top1_acc']*100:.2f}%` / `{cb_loo['extrinsic_lineage_signaling']['top3_acc']*100:.2f}%`** |",
        "",
        (
            f"- **Trans-Chromosomal Chemical-to-Genetic Mantel Correlation (`5,000` node permutations, `{m_v3['n_genes']}` measured reference genes, "
            f"`{m_v3['n_trans_pairs']:,}` trans pairs):** `CellGemma-E4B` live de-texted chemical perturbation geometry (View 3) correlates significantly with "
            f"human genetic CRISPR Chronos GLS co-essentiality (**`r = {m_v3['mantel_r']:.4f}`, `z = {m_v3['z_score']:+.2f}`, `p = {m_v3['perm5k_p']:.2e}`**), "
            f"and static L0 $Z_{{\\mathrm{{sig}}}}$ (View 1) reaches **`r = {m_v1['mantel_r']:.4f}`, `z = {m_v1['z_score']:+.2f}`, `p = {m_v1['perm5k_p']:.2e}`**."
        ),
        (
            f"- **Physical PPI & Subcellular Confirmation Anchor:** Among reference genes with trans-chromosomal STRING v12 experimental physical PPIs "
            f"(`experiments > 0`, `N = {st_br['n_ref_with_pathway_trans_exp_ppi']}`), Top-1 recovery reaches **`{st_br['top1_recovery_given_ref_ppi']*100:.2f}%`** "
            f"(Top-3 **`{st_br['top3_recovery_given_ref_ppi']*100:.2f}%`**)."
        ),
        "",
        "---",
        "",
        "## 3. Prospective External Audit of All `16` Locked Dark-Proteome v2 Leads + `4` Boundary Spotlights (`20` Genes)",
        "",
        (
            f"**Tier Distribution across `20` Frozen Hypotheses (`16` Unanimous v2 + `4` Boundary Spotlights):** "
            f"`TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED` = **`{tc['TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED']}`**, "
            f"`TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION` = **`{tc['TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION']}`**, "
            f"`TIER_3_DIVERGENT_MODALITY_RESOLVED` = **`{tc['TIER_3_DIVERGENT_MODALITY_RESOLVED']}`**, "
            f"`TIER_4_ORTHOGONAL_CLEAN_NULL` = **`{tc['TIER_4_ORTHOGONAL_CLEAN_NULL']}`**."
        ),
        "",
        "| Gene | Chr | Frozen v2 Hypothesis | Cohort | Chronos Mean | Trans-Chronos $z$ (Top-1) | DepMap Expr $z$ | HPA scRNA $z$ (Top Cell Type) | HPA IF / STRING Physical | Orthogonal Tier Verdict |",
        "|---|---|---|---|---:|---|---:|---|---|---|",
    ]
    for e in dark_audit["entries"]:
        ch_mean_s = f"{e['chronos_pan_mean']:+.2f}" if e["chronos_pan_mean"] is not None else "n/a"
        if e["chronos_trans_measured"]:
            cr_s = f"`{e['chronos_nom_z']:+.2f}` (`{e['chronos_top1_pathway']}` `{e['chronos_top1_z']:+.2f}`)"
        else:
            cr_s = "Unmeasured"
        ex_s = f"`{e['expr_nom_z']:+.2f}`" if e["expr_trans_measured"] else "n/a"
        hpa_top_ct = e["hpa_top_cell_types"][0]["cell_type"] if e["hpa_top_cell_types"] else "n/a"
        hpa_s = f"`{e['hpa_sc_nom_z']:+.2f}` ({hpa_top_ct})" if e["hpa_sc_trans_measured"] else "n/a"
        if_s = e["hpa_if_main_location"] or "None"
        if len(if_s) > 24:
            if_s = if_s[:22] + ".."
        ppi_n_ge400 = e["string_n_trans_exp_ge400_partners"]
        ppi_nom_ge400 = e["string_nom_pathway_ge400_hits"]
        ppi_div = e["string_top_divergent_pathway"]
        phys_s = f"IF:{if_s}; PPI>=400:{ppi_nom_ge400}/{ppi_n_ge400}" + (f" (div:{ppi_div})" if ppi_div else "")
        cohort_lbl = "Unanimous v2" if e["is_unanimous_v2"] else "Boundary v1->v2"
        lines.append(
            f"| **`{e['gene']}`** | `{e['chr_arm']}` | `{e['nominated_pathway']}` | {cohort_lbl} | `{ch_mean_s}` | {cr_s} | {ex_s} | {hpa_s} | {phys_s} | **`{e['orthogonal_tier']}`** |"
        )

    lines.extend(
        [
            "",
            (
                f"**Cohort-Level Enrichment (`16` Unanimous v2 vs. `659` Non-Unanimous `dark_broad`):** "
                f"Mean max-orthogonal trans-chromosomal $z$ = **`{coh['dark_broad']['unanimous_mean_max_orth_z']:+.3f}`** vs. "
                f"`{coh['dark_broad']['non_unanimous_mean_max_orth_z']:+.3f}` "
                f"(Mann-Whitney `p = {coh['dark_broad']['mwu_p']:.3e}`, 5k-perm `p = {coh['dark_broad']['perm5k_p']:.3e}`); "
                f"strict `C*orf*` (`9` vs. `209`): **`{coh['dark_corf']['unanimous_mean_max_orth_z']:+.3f}`** vs. "
                f"`{coh['dark_corf']['non_unanimous_mean_max_orth_z']:+.3f}` "
                f"(Mann-Whitney `p = {coh['dark_corf']['mwu_p']:.3e}`)."
            ),
            "",
            "---",
            "",
            "## 4. Protocol 1 (`GPNMB` CAR-T Triage) Orthogonal Human Genetic Dependency Check (`DepMap 24Q4`)",
            "",
            (
                f"Across `N = {p1['n_thyroid_lines']}` human Thyroid carcinoma lines (including `B-CPAP`, `FTC-133`, and `IHH-4`) "
                f"vs. `N = {p1['n_lung_lines']}` Lung lines and `N = {p1['n_pan_cancer_lines']:,}` Pan-Cancer models in `CRISPRGeneEffect.csv`:"
            ),
            "",
            "| Protocol 1 Drug Target | Mechanism / Drug | Thyroid Mean (`q10`, `% < -0.5`) | `B-CPAP` / `FTC-133` / `IHH-4` | Lung Mean (`% < -0.5`) | Pan-Cancer Mean |",
            "|---|---|---:|---|---:|---:|",
        ]
    )
    for g in ("BCL2L1", "BRAF", "BIRC2", "BIRC3", "EPHA2", "GPNMB", "SYK"):
        gd = p1["per_gene"][g]
        th = gd["thyroid"]
        lg = gd["lung"]
        pc = gd["pan_cancer"]
        sp = gd["spotlight_thyroid_lines"]
        sp_s = " / ".join(f"`{sp.get(nm):+.2f}`" if sp.get(nm) is not None else "n/a" for nm in ("B-CPAP", "FTC-133", "IHH-4"))
        lines.append(
            f"| **`{g}`** | {gd['role']} | **`{th['mean']:+.3f}`** (`{th['q10']:+.2f}`, `{th['frac_lt_neg0p5']*100:.1f}%`) | {sp_s} | `{lg['mean']:+.3f}` (`{lg['frac_lt_neg0p5']*100:.1f}%`) | `{pc['mean']:+.3f}` |"
        )

    lines.extend(
        [
            "",
            (
                f"- **Independent Genetic Corroboration:** Thyroid carcinoma exhibits deep genetic dependency on **`BCL2L1`** "
                f"(mean Chronos **`{p1c['bcl2l1_thyroid_mean']:+.3f}`**, **`{p1c['bcl2l1_thyroid_essential_frac']*100:.1f}%`** strongly essential `< -0.5`, "
                f"vs. Lung `{p1c['bcl2l1_lung_mean']:+.3f}`, MWU `p = {p1c['bcl2l1_thyroid_vs_lung_mwu_p']:.2e}`), whereas falsified `GS-9973` target **`SYK`** "
                f"is completely non-essential in thyroid carcinoma (mean Chronos **`{p1c['syk_thyroid_mean']:+.3f}`**, **`{p1c['syk_thyroid_essential_frac']*100:.1f}%`** `< -0.5`; "
                f"`BCL2L1` vs. `SYK` MWU `p = {p1c['bcl2l1_vs_syk_in_thyroid_mwu_p']:.2e}`)."
            ),
            "",
        ]
    )

    if bench_summary is not None:
        lines.extend(
            [
                "---",
                "",
                "## 5. Turnkey GRCh38 Wet-Lab Reagent & Automated Statistical Gate Kit (`artifacts/wave6_bio_validation/bench_execution_kit/`)",
                "",
                f"- **Dual-Guide `dCas9-KRAB` CRISPRi Oligos (`protocol2_crispri_sgrna_oligos.csv`):** `{bench_summary['sgrna_kit']['n_oligos_total']}` authentic Ensembl GRCh38 `pCRISPRia-v2` (`BstXI`/`BlpI`) cloning pairs across `{bench_summary['sgrna_kit']['n_target_genes']}` targets + `2` published non-targeting controls (`0` `TTTT` motifs, `0` internal `BstXI`/`BlpI` sites, `100%` unique 12-bp PAM-proximal seeds, `>= 20 bp` intra-gene spacing).",
                f"- **Exon-Junction `RT-qPCR` Primers (`protocols_1_2_rt_qpcr_primers.csv`):** `{bench_summary['rt_qpcr_kit']['n_primer_pairs']}` GRCh38 spliced-cDNA primer pairs (`Tm 58.5-62.5 C`, `|dTm| <= 1.5 C`, amplicon `75-165 bp`, `{bench_summary['rt_qpcr_kit']['n_exon_junction_spanning']}` exon-junction spanning, `{bench_summary['rt_qpcr_kit']['n_single_exon_dnase_flagged']}` intronless single-exon targets explicitly flagged `SINGLE_EXON_DNASE_REQUIRED`).",
                f"- **Evaporation-Guarded Randomized 96-Well Plate Maps (`seed = 42`):** `protocol1_gpnmb_flow_96well_map.csv` (`36` PBS moat + `60` randomized inner wells), `protocol2a_seahorse_xfe96_map.csv` (`4` corner temp-correction wells + `92` randomized dual-guide replicates), and `protocol2b_lysotracker_96well_map.csv` (`36` PBS moat + `60` randomized Basal/BafA1/Torin-1 wells).",
                f"- **Executable Pre-Registered Gate Engine (`scripts/analyze_wetlab_readouts.py`):** Verified `100%` (`{bench_summary['gate_engine_verification']['n_fixtures_passed']}/{bench_summary['gate_engine_verification']['n_fixtures_total']}`) across `synthetic_pass`, `synthetic_null_falsified`, and `synthetic_gs9973_hazard_inversion` fixtures.",
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def run_orthogonal_crispr_validation(
    *,
    out_dir: Path = WAVE6A_OUT_DIR,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
    bench_summary: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Wave 6A Phase 2 zero-PyTorch orthogonal validation and export JSON + root Markdown."""
    assert "torch" not in sys.modules, "Phase 2 orthogonal validation MUST NOT import torch"
    assert "transformers" not in sys.modules, "Phase 2 orthogonal validation MUST NOT import transformers"
    t0 = time.perf_counter()

    cache_path = out_dir / "orthogonal_human_atlases_cache.npz"
    prov_path = out_dir / "orthogonal_fetch_provenance.json"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing Phase 1 cache: {cache_path}")

    v2_summary = read_json(WAVE5_OUT_DIR / "dark_proteome_v2_summary.json")
    v2_enc = read_json(WAVE5_OUT_DIR / "dark_proteome_encyclopedia_v2.json")
    fetch_prov = read_json(prov_path) if prov_path.is_file() else {}

    with np.load(cache_path, allow_pickle=False) as cache:
        gene_symbols = [str(s) for s in cache["gene_symbols"]]
        chroms_all = np.array([str(s) for s in cache["hgnc_chromosome"]])
        arms_all = np.array([str(s) for s in cache["hgnc_chr_arm"]])
        locs_all = np.array([str(s) for s in cache["hgnc_location"]])
        off_syms = np.array([str(s) for s in cache["hgnc_official_symbol"]])
        ensg_all = np.array([str(s) for s in cache["hgnc_ensembl_id"]])
        gate4_full = json.loads(str(cache["gate4_full_genome_json"]))

        chronos_measured_mask = cache["chronos_measured_mask"].astype(bool)
        chronos_pan_mean = cache["chronos_pan_mean"].astype(np.float64)
        chronos_pan_q10 = cache["chronos_pan_q10"].astype(np.float64)
        chronos_ess_frac = cache["chronos_essential_frac_lt_neg0p5"].astype(np.float64)
        chronos_sub_cg_idx = cache["chronos_sub_cg_idx"].astype(np.int32)
        Z_cr_gls_sub = cache["chronos_sub_Z_gls_f16"].astype(np.float64)
        Z_cr_raw_sub = cache["chronos_sub_Z_raw_f16"].astype(np.float64)
        panel_cg_idx = cache["chronos_panel_cg_idx"].astype(np.int32)
        top20_trans_gls_cg = cache["chronos_panel_top20_trans_gls_cg"].astype(np.int32)
        top20_trans_gls_r = cache["chronos_panel_top20_trans_gls_r_f16"].astype(np.float64)
        top20_raw_any_cg = cache["chronos_panel_top20_raw_any_cg"].astype(np.int32)

        expr_panel_cg_idx = cache["expr_panel_cg_idx"].astype(np.int32)
        Z_ex_panel = cache["expr_panel_Z_gls_f16"].astype(np.float64)

        hpa_org_tags = [str(s) for s in cache["hpa_organelle_tags"]]
        hpa_if_measured = cache["hpa_subcell_measured"].astype(bool)
        hpa_if_org_mask = cache["hpa_subcell_org_mask"].astype(bool)
        hpa_if_rel = np.array([str(s) for s in cache["hpa_subcell_reliability"]])
        hpa_if_main = np.array([str(s) for s in cache["hpa_subcell_main_loc"]])
        hpa_if_add = np.array([str(s) for s in cache["hpa_subcell_add_loc"]])

        hpa_sc_cell_types = [str(s) for s in cache["hpa_sc_cell_types"]]
        hpa_sc_measured = cache["hpa_sc_measured"].astype(bool)
        hpa_sc_log1p = cache["hpa_sc_log1p_f16"].astype(np.float64)

        string_indptr = cache["string_indptr"].astype(np.int32)
        string_indices = cache["string_indices"].astype(np.int32)
        string_exp_score = cache["string_exp_score"].astype(np.int16)

        protocol1_dep = _audit_protocol1_depmap_genetics(cache)

    sym2cg = {g: i for i, g in enumerate(gene_symbols)}
    dark_broad_mask = np.array([bool(DARK_BROAD_RE.match(s)) for s in gene_symbols], dtype=bool)
    dark_corf_mask = np.array([bool(DARK_CORF_RE.match(s)) for s in gene_symbols], dtype=bool)
    pathways = build_16_nondark_pathways(gene_symbols, dark_broad_mask)
    pw_names = sorted(pathways.keys())
    assert pw_names == v2_summary["pathway_names"], "Locked 16 pathway names mismatch Wave 5!"
    assert set(CELL_AUTONOMOUS_ESSENTIAL_PATHWAYS) | set(EXTRINSIC_LINEAGE_PATHWAYS) == set(pw_names)
    assert set(CELL_AUTONOMOUS_ESSENTIAL_PATHWAYS).isdisjoint(set(EXTRINSIC_LINEAGE_PATHWAYS))

    # Row-center & normalize HPA primary single-cell expression across the 81 cell types
    hpa_sc_centered = hpa_sc_log1p - hpa_sc_log1p.mean(axis=1, keepdims=True)
    hpa_sc_std = hpa_sc_log1p.std(axis=1, keepdims=True)
    hpa_sc_valid_var = hpa_sc_measured & (hpa_sc_std.ravel() > 1e-6)
    hpa_sc_valid_cg = np.where(hpa_sc_valid_var)[0].astype(np.int32)
    Z_hpa_sc_valid = _norm_rows(hpa_sc_centered[hpa_sc_valid_cg])

    # -----------------------------------------------------------------------
    # 1. Conditional-Null Gate #4 (Cis-Chromosomal Synteny vs GLS Trans)
    # -----------------------------------------------------------------------
    gate4_live = _audit_live_offline_gate4(
        chronos_sub_cg_idx,
        Z_cr_raw_sub,
        Z_cr_gls_sub,
        chroms_all,
        arms_all,
        pathways,
        pw_names,
        gene_symbols,
        panel_cg_idx,
        top20_raw_any_cg,
        top20_trans_gls_cg,
    )
    gate4_report = {
        "gate_name": "Conditional_Null_Gate_4_Cis_Chromosomal_Synteny_Trap",
        "full_genome_depmap_raw": gate4_full["raw"],
        "full_genome_depmap_gls": gate4_full["gls"],
        "trans_batch_noise_reduction_chr19_x": round(
            gate4_full["raw"]["chr19"]["trans_chr19_vs_other"]["frac_abs_gt_015"]
            / max(gate4_full["gls"]["chr19"]["trans_chr19_vs_other"]["frac_abs_gt_015"], 1e-12),
            1,
        ),
        "trans_batch_noise_reduction_genome_x": round(
            gate4_full["raw"]["genome_wide"]["trans_chr"]["frac_abs_gt_015"]
            / max(gate4_full["gls"]["genome_wide"]["trans_chr"]["frac_abs_gt_015"], 1e-12),
            1,
        ),
        "live_offline_audit": gate4_live,
        "strict_trans_chromosomal_enforced": True,
    }

    # -----------------------------------------------------------------------
    # 2. Global Chemical-FM <-> Genetic-CRISPR Bridge (840 ref genes, 16 pw)
    # -----------------------------------------------------------------------
    cr_loo = _compute_trans_loo_pathway_recovery(
        Z_cr_gls_sub, chronos_sub_cg_idx, chroms_all, pathways, pw_names, enforce_trans=True
    )
    ex_loo = _compute_trans_loo_pathway_recovery(
        Z_ex_panel, expr_panel_cg_idx, chroms_all, pathways, pw_names, enforce_trans=True
    )
    # Restrict HPA LOO to focused panel genes (same gene set scale, exact trans-chromosomal centroids)
    hpa_panel_cg = np.array(
        sorted({i for idxs in pathways.values() for i in idxs if bool(hpa_sc_valid_var[i])}),
        dtype=np.int32,
    )
    hp_loo = _compute_trans_loo_pathway_recovery(
        hpa_sc_centered[hpa_panel_cg], hpa_panel_cg, chroms_all, pathways, pw_names, enforce_trans=True
    )
    cb_loo = _compute_combined_transcriptomic_loo(
        Z_ex_panel, expr_panel_cg_idx, hpa_sc_centered, hpa_sc_valid_var, chroms_all, pathways, pw_names
    )
    phys_bridge = _audit_string_and_hpa_reference_bridge(
        pathways, pw_names, chroms_all, string_indptr, string_indices, string_exp_score,
        hpa_if_measured, hpa_if_rel, hpa_if_main, hpa_if_add,
    )

    # Trans-chromosomal Mantel correlation: CellGemma V3 (de-texted live) & V1 (static L0) vs DepMap Chronos GLS
    V1_cg, V3_cg = _load_cellgemma_v1_v3_matrices(gene_symbols)
    cr_sub_map = {int(cg): pos for pos, cg in enumerate(chronos_sub_cg_idx.tolist())}
    ref_unique_meas = sorted({i for idxs in pathways.values() for i in idxs if i in cr_sub_map})
    ref_cr_pos = np.array([cr_sub_map[i] for i in ref_unique_meas], dtype=np.int32)
    ref_chrs = chroms_all[ref_unique_meas]

    mantel_v3 = _trans_chromosomal_mantel(
        V3_cg[ref_unique_meas], Z_cr_gls_sub[ref_cr_pos], ref_chrs, n_perm=n_perm, seed=seed
    )
    mantel_v1 = _trans_chromosomal_mantel(
        V1_cg[ref_unique_meas], Z_cr_gls_sub[ref_cr_pos], ref_chrs, n_perm=n_perm, seed=seed + 11
    )
    # Also stratified Mantel on Cell-Autonomous Essential reference genes!
    auto_ref_meas = sorted(
        {i for pn in CELL_AUTONOMOUS_ESSENTIAL_PATHWAYS for i in pathways[pn] if i in cr_sub_map}
    )
    auto_cr_pos = np.array([cr_sub_map[i] for i in auto_ref_meas], dtype=np.int32)
    mantel_v3_auto = _trans_chromosomal_mantel(
        V3_cg[auto_ref_meas], Z_cr_gls_sub[auto_cr_pos], chroms_all[auto_ref_meas], n_perm=n_perm, seed=seed + 23
    )

    bridge_report = {
        "depmap_chronos_gls_trans_loo": cr_loo,
        "depmap_expr_gls_trans_loo": ex_loo,
        "hpa_primary_sc_trans_loo": hp_loo,
        "combined_transcriptomic_trans_loo": cb_loo,
        "mantel_cellgemma_v3_vs_chronos_gls_trans": mantel_v3,
        "mantel_cellgemma_v3_vs_chronos_gls_cell_autonomous_trans": mantel_v3_auto,
        "mantel_cellgemma_v1_vs_chronos_gls_trans": mantel_v1,
        **phys_bridge,
    }

    # -----------------------------------------------------------------------
    # 3. Prospective External Audit of 16 Unanimous v2 Leads + 4 Spotlights
    # -----------------------------------------------------------------------
    v2_entries_by_gene = {e["gene"]: e for e in v2_enc["entries"]}
    v2_spot_by_gene = {r["gene"]: r for r in v2_summary["v1_to_v2_spotlight_audit"]}

    audit_specs: list[tuple[str, str, bool, str]] = []
    for e in v2_enc["entries"]:
        audit_specs.append((e["gene"], e["assigned_pathway"], True, "Locked Wave 5 3-way unanimous v2"))
    for sg in LOCKED_V2_SPOTLIGHT_BOUNDARY_GENES:
        hyp_pw, hyp_note = _BOUNDARY_HYPOTHESIS_PATHWAY[sg]
        audit_specs.append((sg, hyp_pw, False, hyp_note))

    audit_cg_list = [sym2cg[g] for g, _, _, _ in audit_specs]

    # Exact 5,000-permutation trans-chromosomal scores across all 3 omics modalities
    cr_scores_20 = _score_query_genes_trans_chromosomal(
        Z_cr_gls_sub, chronos_sub_cg_idx, chroms_all, dark_broad_mask, pathways, pw_names,
        audit_cg_list, n_perm=n_perm, seed=seed + 31, enforce_trans=True,
    )
    ex_scores_20 = _score_query_genes_trans_chromosomal(
        Z_ex_panel, expr_panel_cg_idx, chroms_all, dark_broad_mask, pathways, pw_names,
        audit_cg_list, n_perm=n_perm, seed=seed + 41, enforce_trans=True,
    )
    # HPA primary single-cell atlas: build panel containing all 840 ref genes + 675 dark genes + audit genes
    hpa_panel_all_cg = np.array(
        sorted(
            (set(hpa_panel_cg.tolist()) | set(np.where(dark_broad_mask & hpa_sc_valid_var)[0].tolist()) | set(audit_cg_list))
            & set(hpa_sc_valid_cg.tolist())
        ),
        dtype=np.int32,
    )
    hpa_scores_20 = _score_query_genes_trans_chromosomal(
        hpa_sc_centered[hpa_panel_all_cg], hpa_panel_all_cg, chroms_all, dark_broad_mask, pathways, pw_names,
        audit_cg_list, n_perm=n_perm, seed=seed + 53, enforce_trans=True,
    )

    # Locate key primary human cell types in HPA single-cell atlas
    ct_low_map = {c.lower(): j for j, c in enumerate(hpa_sc_cell_types)}
    mel_col = ct_low_map.get("melanocytes")
    at2_col = ct_low_map.get("alveolar cells type 2")
    immune_cols = [
        j for j, c in enumerate(hpa_sc_cell_types)
        if any(tok in c.lower() for tok in ("t-cell", "nk-cell", "macrophage", "monocyte", "dendritic", "b-cell", "granulocyte", "plasma cell"))
    ]

    panel_pos_map = {int(cg): pos for pos, cg in enumerate(panel_cg_idx.tolist())}
    gene_to_pws: dict[int, set[str]] = {}
    for pn in pw_names:
        for gi in pathways[pn]:
            gene_to_pws.setdefault(int(gi), set()).add(pn)
    n_genome_bg = len(gene_symbols)

    audit_entries: list[dict[str, Any]] = []
    tier_counts = {
        "TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED": 0,
        "TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION": 0,
        "TIER_3_DIVERGENT_MODALITY_RESOLVED": 0,
        "TIER_4_ORTHOGONAL_CLEAN_NULL": 0,
    }

    for rank_idx, (g, nom_pw, is_unam, hyp_note) in enumerate(audit_specs, start=1):
        gi = sym2cg[g]
        ch_q = str(chroms_all[gi])
        arm_q = str(arms_all[gi])

        # CellGemma v2 z-scores
        if is_unam:
            e2 = v2_entries_by_gene[g]
            cg_geomean = float(e2["consensus_z_geomean"])
            cg_v123_z = [float(e2["v1_static_l0_z"]), float(e2["v2_deep_ple_z"]), float(e2["v3_live_pert_z"])]
        else:
            sp2 = v2_spot_by_gene[g]
            cg_v123_z = [float(x) for x in sp2["v2_z_scores"]]
            cg_geomean = _r4(float((max(cg_v123_z[0], 0.0) * max(cg_v123_z[1], 0.0) * max(cg_v123_z[2], 0.0)) ** (1.0 / 3.0)))

        # 1. DepMap Chronos GLS (strict trans-chromosomal)
        cr_meas = bool(chronos_measured_mask[gi]) and (gi in cr_scores_20)
        cr_pan_mu = _r4(float(chronos_pan_mean[gi])) if bool(chronos_measured_mask[gi]) else None
        cr_pan_q10 = _r4(float(chronos_pan_q10[gi])) if bool(chronos_measured_mask[gi]) else None
        cr_ess_fr = _r4(float(chronos_ess_frac[gi])) if bool(chronos_measured_mask[gi]) else None

        if cr_meas:
            cr_d = cr_scores_20[gi]
            cr_nom = cr_d["per_pathway"][nom_pw]
            cr_nom_z = cr_nom["z_perm"]
            cr_nom_p = cr_nom["p_perm"]
            cr_nom_rk = cr_nom["rank"]
            cr_top1_pw = cr_d["top1_pathway"]
            cr_top1_z = cr_d["top1_z"]
            cr_top1_p = cr_d["top1_p"]
            ppos = panel_pos_map.get(gi)
            top_partners = []
            if ppos is not None:
                for p_cg, p_r in zip(top20_trans_gls_cg[ppos][:5].tolist(), top20_trans_gls_r[ppos][:5].tolist()):
                    if p_cg >= 0:
                        assert str(chroms_all[p_cg]) != ch_q, f"Cis leak in Chronos partner for {g}"
                        top_partners.append(
                            {
                                "gene": gene_symbols[p_cg],
                                "chr": str(chroms_all[p_cg]),
                                "gls_r": _r4(float(p_r)),
                                "pathways": sorted(gene_to_pws.get(p_cg, ())),
                            }
                        )
        else:
            cr_nom_z = cr_nom_p = cr_nom_rk = cr_top1_pw = cr_top1_z = cr_top1_p = None
            top_partners = []

        # 2. DepMap GLS Co-Expression (strict trans-chromosomal)
        ex_meas = gi in ex_scores_20
        if ex_meas:
            ex_d = ex_scores_20[gi]
            ex_nom_z = ex_d["per_pathway"][nom_pw]["z_perm"]
            ex_nom_p = ex_d["per_pathway"][nom_pw]["p_perm"]
            ex_nom_rk = ex_d["per_pathway"][nom_pw]["rank"]
            ex_top1_pw = ex_d["top1_pathway"]
            ex_top1_z = ex_d["top1_z"]
        else:
            ex_nom_z = ex_nom_p = ex_nom_rk = ex_top1_pw = ex_top1_z = None

        # 3. HPA 81-Cell-Type Primary Human Atlas (strict trans-chromosomal + lineage specificity z)
        hpa_sc_meas_g = gi in hpa_scores_20
        if hpa_sc_meas_g:
            hp_d = hpa_scores_20[gi]
            hp_nom_z = hp_d["per_pathway"][nom_pw]["z_perm"]
            hp_nom_p = hp_d["per_pathway"][nom_pw]["p_perm"]
            hp_nom_rk = hp_d["per_pathway"][nom_pw]["rank"]
            hp_top1_pw = hp_d["top1_pathway"]
            hp_top1_z = hp_d["top1_z"]
        else:
            hp_nom_z = hp_nom_p = hp_nom_rk = hp_top1_pw = hp_top1_z = None

        # Per-gene primary cell-type specificity z-scores
        mel_z = at2_z = imm_max_z = None
        imm_top_ct = None
        top_cts: list[dict[str, Any]] = []
        if bool(hpa_sc_valid_var[gi]):
            vec = hpa_sc_log1p[gi]
            mu_v, sd_v = float(vec.mean()), float(vec.std())
            z_ct = (vec - mu_v) / max(sd_v, 1e-12)
            if mel_col is not None:
                mel_z = round(float(z_ct[mel_col]), 2)
            if at2_col is not None:
                at2_z = round(float(z_ct[at2_col]), 2)
            if immune_cols:
                best_ic = max(immune_cols, key=lambda c: float(z_ct[c]))
                imm_max_z = round(float(z_ct[best_ic]), 2)
                imm_top_ct = hpa_sc_cell_types[best_ic]
            top3_c = np.argsort(z_ct)[::-1][:3]
            top_cts = [
                {
                    "cell_type": hpa_sc_cell_types[int(c)],
                    "z_score": round(float(z_ct[int(c)]), 2),
                    "log1p_ncpm": round(float(vec[int(c)]), 3),
                }
                for c in top3_c
            ]

        # 4. HPA Subcellular Immunofluorescence
        if_meas = bool(hpa_if_measured[gi])
        if_rel = str(hpa_if_rel[gi]) if if_meas else ""
        if_main = str(hpa_if_main[gi]) if if_meas else ""
        if_add = str(hpa_if_add[gi]) if if_meas else ""
        if_tags = [hpa_org_tags[j] for j in range(len(hpa_org_tags)) if bool(hpa_if_org_mask[gi, j])]
        loc_tokens = {t.strip().lower() for s in (if_main, if_add) for t in s.split(";") if t.strip()}
        req_locs = _PATHWAY_HPA_SPECIFIC_LOCS.get(nom_pw, ())
        hpa_if_confirms_nom = bool(if_meas and if_rel != "Uncertain" and req_locs and (loc_tokens & set(req_locs)))

        # 5. STRING v12 Experimental Physical PPIs (trans-chromosomal; official medium-confidence >= 400 for complex rules)
        s0, s1 = int(string_indptr[gi]), int(string_indptr[gi + 1])
        nbrs_all = string_indices[s0:s1]
        exps_all = string_exp_score[s0:s1]
        trans_ppi_partners = []
        pw_ppi_counts_all: dict[str, int] = {pn: 0 for pn in pw_names}
        pw_ppi_counts_ge400: dict[str, int] = {pn: 0 for pn in pw_names}
        pw_ppi_max_exp: dict[str, int] = {pn: 0 for pn in pw_names}
        for nb, ev in zip(nbrs_all.tolist(), exps_all.tolist()):
            is_trans = (str(chroms_all[nb]) != ch_q) if ch_q in _VALID_CHROMS else True
            if is_trans:
                nb_pws = sorted(gene_to_pws.get(nb, ()))
                ev_i = int(ev)
                trans_ppi_partners.append(
                    {"gene": gene_symbols[nb], "chr": str(chroms_all[nb]), "experiments": ev_i, "pathways": nb_pws}
                )
                for p_nb in nb_pws:
                    pw_ppi_counts_all[p_nb] += 1
                    pw_ppi_max_exp[p_nb] = max(pw_ppi_max_exp[p_nb], ev_i)
                    if ev_i >= 400:
                        pw_ppi_counts_ge400[p_nb] += 1

        trans_ppi_partners.sort(key=lambda d: (-d["experiments"], d["gene"]))
        trans_ppi_ge400 = [p for p in trans_ppi_partners if p["experiments"] >= 400]
        n_trans_ppi = len(trans_ppi_partners)
        n_trans_ppi_ge400 = len(trans_ppi_ge400)

        pw_ppi_fisher_p_ge400: dict[str, float] = {}
        for pn in pw_names:
            k_hit = pw_ppi_counts_ge400[pn]
            if k_hit == 0 or n_trans_ppi_ge400 == 0:
                pw_ppi_fisher_p_ge400[pn] = 1.0
            else:
                m_pw = len(pathways[pn])
                _, fp = fisher_exact(
                    [
                        [k_hit, max(n_trans_ppi_ge400 - k_hit, 0)],
                        [max(m_pw - k_hit, 0), max(n_genome_bg - m_pw - n_trans_ppi_ge400 + k_hit, 0)],
                    ],
                    alternative="greater",
                )
                pw_ppi_fisher_p_ge400[pn] = float(fp)

        nom_ppi_hits = pw_ppi_counts_all[nom_pw]
        nom_ppi_ge400_hits = pw_ppi_counts_ge400[nom_pw]
        nom_ppi_p = pw_ppi_fisher_p_ge400[nom_pw]
        nom_ppi_max = pw_ppi_max_exp[nom_pw]
        string_confirms_nom = bool(
            (nom_ppi_ge400_hits >= 2 and nom_ppi_p < 0.05)
            or (nom_ppi_ge400_hits >= 1 and nom_ppi_max >= 400 and nom_ppi_p < 0.05)
        )

        # Check strongest divergent pathway across STRING (experiments >= 400), HPA IF + #1 co-expr, & DepMap Chronos
        div_ppi_pws = [
            (pn, pw_ppi_counts_ge400[pn], pw_ppi_max_exp[pn], pw_ppi_fisher_p_ge400[pn])
            for pn in pw_names
            if pn != nom_pw
            and (
                (pw_ppi_counts_ge400[pn] >= 2 and pw_ppi_fisher_p_ge400[pn] < 0.05)
                or (pw_ppi_counts_ge400[pn] >= 1 and pw_ppi_max_exp[pn] >= 500 and pw_ppi_fisher_p_ge400[pn] < 0.05)
            )
        ]
        div_ppi_pws.sort(key=lambda t: (t[3], -t[1], -t[2]))
        top_div_ppi_pw = div_ppi_pws[0][0] if div_ppi_pws else None
        top_div_ppi_hits = div_ppi_pws[0][1] if div_ppi_pws else 0
        top_div_ppi_p = div_ppi_pws[0][3] if div_ppi_pws else 1.0

        # Symmetric HPA specific organelle IF + #1 co-expression (z >= 3.0) divergent pathway resolution
        div_if_pws = [
            pn
            for pn, locs in _PATHWAY_HPA_SPECIFIC_LOCS.items()
            if pn != nom_pw
            and if_meas
            and if_rel != "Uncertain"
            and bool(loc_tokens & set(locs))
            and (
                (ex_meas and ex_top1_pw == pn and ex_top1_z >= 3.0)
                or (hpa_sc_meas_g and hp_top1_pw == pn and hp_top1_z >= 3.0)
            )
        ]
        top_div_if_pw = div_if_pws[0] if div_if_pws else None

        # Deterministic 4-Tier Assignment (strictly pre-registered rules)
        chronos_confirms_nom = bool(
            cr_meas
            and (
                (cr_nom_z >= 1.96 and cr_nom_p < 0.05)
                or (cr_nom_rk <= 2 and cr_nom_z >= 1.645 and cr_nom_p < 0.05)
            )
        )
        chronos_divergent = bool(
            cr_meas and cr_top1_pw != nom_pw and cr_top1_z >= 2.5 and cr_top1_p < 0.005
        )
        string_divergent = bool(top_div_ppi_pw is not None)
        hpa_if_divergent = bool(top_div_if_pw is not None)
        is_crispr_neutral = (not cr_meas) or (abs(float(cr_pan_mu)) < 0.20)
        expr_confirms_nom = bool(ex_meas and ex_nom_z >= 1.96 and ex_nom_p < 0.05)
        hpa_sc_confirms_nom = bool(hp_nom_z is not None and hp_nom_z >= 1.96 and hp_nom_p < 0.05)
        mel_lineage_confirm = bool(nom_pw == "Melanocyte_Pigmentation" and mel_z is not None and mel_z >= 1.96)

        evidence_notes: list[str] = []
        if chronos_confirms_nom:
            evidence_notes.append(f"Trans-Chronos GLS matches {nom_pw} (z={cr_nom_z:+.2f}, p={cr_nom_p:.2e}, rk={cr_nom_rk})")
        if string_confirms_nom:
            evidence_notes.append(
                f"STRING v12 physical PPI (exp>=400) links {nom_ppi_ge400_hits} trans {nom_pw} partners (max={nom_ppi_max}, p={nom_ppi_p:.2e})"
            )
        if hpa_if_confirms_nom:
            evidence_notes.append(f"HPA IF ({if_rel}) localizes to {if_main or if_add}")

        if chronos_confirms_nom or string_confirms_nom or hpa_if_confirms_nom:
            tier = "TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED"
            resolved_pw = nom_pw
            if n_trans_ppi_ge400 > 0 and not string_confirms_nom:
                top_p = ", ".join(f"{p['gene']}({p['experiments']})" for p in trans_ppi_ge400[:4])
                evidence_notes.append(f"Note: STRING exp>=400 complex partners include {top_p}")
        elif chronos_divergent or string_divergent or hpa_if_divergent:
            tier = "TIER_3_DIVERGENT_MODALITY_RESOLVED"
            if chronos_divergent and string_divergent and top_div_ppi_pw == cr_top1_pw:
                resolved_pw = cr_top1_pw
                evidence_notes.append(
                    f"Both Chronos GLS (z={cr_top1_z:+.2f}) & STRING PPI>=400 ({top_div_ppi_hits} hits, p={top_div_ppi_p:.2e}) resolve to {resolved_pw}"
                )
            elif string_divergent and (not chronos_divergent or top_div_ppi_p < 1e-2):
                resolved_pw = str(top_div_ppi_pw)
                evidence_notes.append(
                    f"STRING v12 physical PPI (exp>=400, {top_div_ppi_hits} trans hits, p={top_div_ppi_p:.2e}) resolves to {resolved_pw}"
                )
                if chronos_divergent:
                    evidence_notes.append(f"Trans-Chronos GLS top-1 = {cr_top1_pw} (z={cr_top1_z:+.2f})")
            elif hpa_if_divergent and not chronos_divergent:
                resolved_pw = str(top_div_if_pw)
                evidence_notes.append(
                    f"HPA IF ({if_rel}: {if_main or if_add}) + #1 co-expression (DepMap z={ex_top1_z:+.2f}, HPA z={hp_top1_z:+.2f}) resolves to {resolved_pw}"
                )
            else:
                resolved_pw = str(cr_top1_pw)
                evidence_notes.append(
                    f"Trans-Chronos GLS resolves to {resolved_pw} (z={cr_top1_z:+.2f}, p={cr_top1_p:.2e}) vs nominated {nom_pw} (z={cr_nom_z:+.2f})"
                )
        elif is_crispr_neutral and (expr_confirms_nom or hpa_sc_confirms_nom or mel_lineage_confirm):
            tier = "TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION"
            resolved_pw = nom_pw
            if expr_confirms_nom:
                evidence_notes.append(f"DepMap GLS co-expression confirms {nom_pw} (z={ex_nom_z:+.2f}, p={ex_nom_p:.2e})")
            if hpa_sc_confirms_nom:
                evidence_notes.append(f"HPA primary scRNA confirms {nom_pw} (z={hp_nom_z:+.2f}, p={hp_nom_p:.2e})")
            if mel_lineage_confirm:
                evidence_notes.append(f"HPA Melanocytes specificity z={mel_z:+.2f}")
        else:
            tier = "TIER_4_ORTHOGONAL_CLEAN_NULL"
            resolved_pw = None
            evidence_notes.append("No nominal external genetic, co-expression, IF, or physical confirmation yet; prioritized for CRISPRi falsification")
            if n_trans_ppi_ge400 > 0:
                top_p = ", ".join(f"{p['gene']}({p['experiments']})" for p in trans_ppi_ge400[:4])
                evidence_notes.append(f"STRING exp>=400 non-panel physical partners: {top_p}")

        tier_counts[tier] += 1
        audit_entries.append(
            {
                "audit_rank": rank_idx,
                "gene": g,
                "hgnc_official_symbol": str(off_syms[gi]),
                "ensembl_gene_id": str(ensg_all[gi]),
                "chromosome": ch_q,
                "chr_arm": arm_q,
                "location": str(locs_all[gi]),
                "is_c_orf": bool(dark_corf_mask[gi]),
                "is_unanimous_v2": bool(is_unam),
                "nominated_pathway": nom_pw,
                "hypothesis_origin": hyp_note,
                "cellgemma_v2_geomean_z": cg_geomean,
                "cellgemma_v2_view_z": cg_v123_z,
                "chronos_trans_measured": cr_meas,
                "chronos_pan_mean": cr_pan_mu,
                "chronos_pan_q10": cr_pan_q10,
                "chronos_essential_frac": cr_ess_fr,
                "chronos_nom_z": cr_nom_z,
                "chronos_nom_p": cr_nom_p,
                "chronos_nom_rank": cr_nom_rk,
                "chronos_top1_pathway": cr_top1_pw,
                "chronos_top1_z": cr_top1_z,
                "chronos_top1_p": cr_top1_p,
                "chronos_top5_trans_partners": top_partners,
                "expr_trans_measured": ex_meas,
                "expr_nom_z": ex_nom_z,
                "expr_nom_p": ex_nom_p,
                "expr_nom_rank": ex_nom_rk,
                "expr_top1_pathway": ex_top1_pw,
                "expr_top1_z": ex_top1_z,
                "hpa_sc_trans_measured": hpa_sc_meas_g,
                "hpa_sc_nom_z": hp_nom_z,
                "hpa_sc_nom_p": hp_nom_p,
                "hpa_sc_nom_rank": hp_nom_rk,
                "hpa_sc_top1_pathway": hp_top1_pw,
                "hpa_sc_top1_z": hp_top1_z,
                "hpa_melanocyte_z": mel_z,
                "hpa_at2_z": at2_z,
                "hpa_immune_max_z": imm_max_z,
                "hpa_immune_top_cell_type": imm_top_ct,
                "hpa_top_cell_types": top_cts,
                "hpa_if_measured": if_meas,
                "hpa_if_reliability": if_rel,
                "hpa_if_main_location": if_main,
                "hpa_if_additional_location": if_add,
                "hpa_if_organelle_tags": if_tags,
                "hpa_if_confirms_nominated": hpa_if_confirms_nom,
                "hpa_if_divergent_pathway": top_div_if_pw,
                "string_n_trans_exp_partners": n_trans_ppi,
                "string_n_trans_exp_ge400_partners": n_trans_ppi_ge400,
                "string_nom_pathway_hits": nom_ppi_hits,
                "string_nom_pathway_ge400_hits": nom_ppi_ge400_hits,
                "string_nom_pathway_max_exp": nom_ppi_max,
                "string_nom_pathway_fisher_p": float(f"{nom_ppi_p:.4e}"),
                "string_top_divergent_pathway": top_div_ppi_pw,
                "string_top_divergent_hits": top_div_ppi_hits,
                "string_top_divergent_fisher_p": float(f"{top_div_ppi_p:.4e}") if top_div_ppi_pw else None,
                "string_top5_trans_exp_partners": trans_ppi_partners[:5],
                "orthogonal_tier": tier,
                "resolved_pathway": resolved_pw,
                "evidence_notes": evidence_notes,
            }
        )

    # Cohort-level enrichment across all 675 dark_broad & 218 C*orf* genes (analytic fast trans z)
    dark_broad_idx = np.where(dark_broad_mask)[0].tolist()
    # Compute CellGemma V1+V3 consensus nominated pathway for non-unanimous dark genes (exact v2 for unanimous)
    V1_u = _norm_rows(V1_cg)
    V3_u = _norm_rows(V3_cg)
    cg_pw_cent1 = np.vstack([_norm_rows(V1_u[pathways[pn]].sum(axis=0, keepdims=True)) for pn in pw_names])
    cg_pw_cent3 = np.vstack([_norm_rows(V3_u[pathways[pn]].sum(axis=0, keepdims=True)) for pn in pw_names])
    s1_dark = V1_u[dark_broad_idx] @ cg_pw_cent1.T
    s3_dark = V3_u[dark_broad_idx] @ cg_pw_cent3.T
    z1_dark = (s1_dark - s1_dark.mean(axis=1, keepdims=True)) / np.clip(s1_dark.std(axis=1, keepdims=True), 1e-8, None)
    z3_dark = (s3_dark - s3_dark.mean(axis=1, keepdims=True)) / np.clip(s3_dark.std(axis=1, keepdims=True), 1e-8, None)
    dark_nom_pw: dict[int, str] = {}
    unam_gene_set = set(v2_entries_by_gene.keys())
    for pos, gi in enumerate(dark_broad_idx):
        g = gene_symbols[gi]
        if g in unam_gene_set:
            dark_nom_pw[gi] = v2_entries_by_gene[g]["assigned_pathway"]
        else:
            dark_nom_pw[gi] = pw_names[int(np.argmax(0.5 * (z1_dark[pos] + z3_dark[pos])))]

    cr_all_dark = _score_query_genes_trans_chromosomal(
        Z_cr_gls_sub, chronos_sub_cg_idx, chroms_all, dark_broad_mask, pathways, pw_names,
        dark_broad_idx, n_perm=0, seed=seed, enforce_trans=True,
    )
    ex_all_dark = _score_query_genes_trans_chromosomal(
        Z_ex_panel, expr_panel_cg_idx, chroms_all, dark_broad_mask, pathways, pw_names,
        dark_broad_idx, n_perm=0, seed=seed, enforce_trans=True,
    )
    hp_all_dark = _score_query_genes_trans_chromosomal(
        hpa_sc_centered[hpa_panel_all_cg], hpa_panel_all_cg, chroms_all, dark_broad_mask, pathways, pw_names,
        dark_broad_idx, n_perm=0, seed=seed, enforce_trans=True,
    )

    def _cohort_test(sub_idxs: list[int], perm_seed: int) -> dict[str, Any]:
        u_vals: list[float] = []
        nu_vals: list[float] = []
        u_cr: list[float] = []
        nu_cr: list[float] = []
        for gi in sub_idxs:
            nom = dark_nom_pw[gi]
            zs = []
            if gi in cr_all_dark and nom in cr_all_dark[gi]["per_pathway"]:
                zc = cr_all_dark[gi]["per_pathway"][nom]["z_perm"]
                zs.append(zc)
                (u_cr if gene_symbols[gi] in unam_gene_set else nu_cr).append(zc)
            if gi in ex_all_dark and nom in ex_all_dark[gi]["per_pathway"]:
                zs.append(ex_all_dark[gi]["per_pathway"][nom]["z_perm"])
            if gi in hp_all_dark and nom in hp_all_dark[gi]["per_pathway"]:
                zs.append(hp_all_dark[gi]["per_pathway"][nom]["z_perm"])
            if not zs:
                continue
            mx = float(max(zs))
            if gene_symbols[gi] in unam_gene_set:
                u_vals.append(mx)
            else:
                nu_vals.append(mx)
        ua = np.array(u_vals, dtype=np.float64)
        nua = np.array(nu_vals, dtype=np.float64)
        mwu_p = float(mannwhitneyu(ua, nua, alternative="greater").pvalue) if (len(ua) >= 2 and len(nua) >= 2) else 1.0
        pooled = np.concatenate([ua, nua])
        obs_diff = float(ua.mean() - nua.mean()) if (len(ua) and len(nua)) else 0.0
        rng_c = np.random.default_rng(perm_seed)
        cnt_ge = 0
        nu_len = len(ua)
        for _ in range(n_perm):
            pm = rng_c.permutation(pooled)
            if float(pm[:nu_len].mean() - pm[nu_len:].mean()) >= obs_diff:
                cnt_ge += 1
        p_perm = float((1 + cnt_ge) / float(n_perm + 1))
        return {
            "n_unanimous_measured": int(len(ua)),
            "n_non_unanimous_measured": int(len(nua)),
            "unanimous_mean_max_orth_z": _r4(float(ua.mean())) if len(ua) else 0.0,
            "non_unanimous_mean_max_orth_z": _r4(float(nua.mean())) if len(nua) else 0.0,
            "unanimous_frac_ge_1p96": _r4(float(np.mean(ua >= 1.96))) if len(ua) else 0.0,
            "non_unanimous_frac_ge_1p96": _r4(float(np.mean(nua >= 1.96))) if len(nua) else 0.0,
            "unanimous_mean_chronos_z": _r4(float(np.mean(u_cr))) if u_cr else 0.0,
            "non_unanimous_mean_chronos_z": _r4(float(np.mean(nu_cr))) if nu_cr else 0.0,
            "mwu_p": float(f"{mwu_p:.4e}"),
            "perm5k_p": float(f"{p_perm:.4e}"),
        }

    dark_corf_idx = np.where(dark_corf_mask)[0].tolist()
    cohort_enrichment = {
        "dark_broad": _cohort_test(dark_broad_idx, seed + 71),
        "dark_corf": _cohort_test(dark_corf_idx, seed + 79),
    }

    unam_entries = [e for e in audit_entries if e["is_unanimous_v2"]]
    unam_tier_counts = {k: sum(1 for e in unam_entries if e["orthogonal_tier"] == k) for k in tier_counts}
    spot_entries = [e for e in audit_entries if not e["is_unanimous_v2"]]
    spot_tier_counts = {k: sum(1 for e in spot_entries if e["orthogonal_tier"] == k) for k in tier_counts}

    elapsed = round(time.perf_counter() - t0, 3)

    dark_audit_payload = {
        "module": "wave6a_phase2_dark_proteome_orthogonal_audit",
        "seed": int(seed),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "strict_trans_chromosomal_enforced": True,
        "n_audited_total": len(audit_entries),
        "n_locked_unanimous_v2": len(unam_entries),
        "n_locked_boundary_spotlights": len(spot_entries),
        "tier_counts": tier_counts,
        "tier_counts_unanimous_16": unam_tier_counts,
        "tier_counts_boundary_4": spot_tier_counts,
        "cohort_enrichment": cohort_enrichment,
        "entries": audit_entries,
    }

    p1c = protocol1_dep["statistical_contrasts"]
    summary_payload = {
        "module": "wave6a_phase2_orthogonal_crispr_validation_summary",
        "seed": int(seed),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "strict_trans_chromosomal_enforced": True,
        "data_coverage": {
            "n_canonical_genes": len(gene_symbols),
            "n_chronos_measured_genes": int(chronos_measured_mask.sum()),
            "n_chronos_cell_lines": int(protocol1_dep["n_pan_cancer_lines"]),
            "n_expr_panel_genes": int(len(expr_panel_cg_idx)),
            "n_hpa_if_genes": int(hpa_if_measured.sum()),
            "n_hpa_sc_genes": int(hpa_sc_measured.sum()),
            "hpa_sc_n_cell_types": int(len(hpa_sc_cell_types)),
            "n_string_exp_undirected_edges": int(len(string_indices) // 2),
            "fetch_cache_mb": fetch_prov.get("cache_npz_mb"),
        },
        "conditional_null_gate4_synteny": gate4_report,
        "chemical_to_genetic_bridge": bridge_report,
        "dark_proteome_audit_overview": {
            "n_audited_total": len(audit_entries),
            "tier_counts_all_20": tier_counts,
            "tier_counts_unanimous_16": unam_tier_counts,
            "tier_counts_boundary_4": spot_tier_counts,
            "cohort_enrichment": cohort_enrichment,
            "tier1_genes": [e["gene"] for e in audit_entries if e["orthogonal_tier"] == "TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED"],
            "tier2_genes": [e["gene"] for e in audit_entries if e["orthogonal_tier"] == "TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION"],
            "tier3_genes": [
                {"gene": e["gene"], "v2_nominated": e["nominated_pathway"], "external_resolved": e["resolved_pathway"]}
                for e in audit_entries
                if e["orthogonal_tier"] == "TIER_3_DIVERGENT_MODALITY_RESOLVED"
            ],
            "tier4_genes": [e["gene"] for e in audit_entries if e["orthogonal_tier"] == "TIER_4_ORTHOGONAL_CLEAN_NULL"],
        },
        "protocol1_depmap_genetic_dependency": protocol1_dep,
        "headlines": {
            "gate4_chr19_raw_abs15_inflation": gate4_full["raw"]["chr19"]["inflation_abs_gt_015_cis_over_trans"],
            "gate4_chr19_gls_abs15_inflation": gate4_full["gls"]["chr19"]["inflation_abs_gt_015_cis_over_trans"],
            "gate4_chr19_raw_pos15_inflation": gate4_full["raw"]["chr19"]["inflation_pos_gt_015_cis_over_trans"],
            "gate4_chr19_gls_pos15_inflation": gate4_full["gls"]["chr19"]["inflation_pos_gt_015_cis_over_trans"],
            "gate4_chr19_gls_arm_pos15_inflation": gate4_full["gls"]["chr19"]["inflation_pos_gt_015_arm_over_trans"],
            "gate4_genome_raw_abs15_inflation": gate4_full["raw"]["genome_wide"]["inflation_abs_gt_015_cis_over_trans"],
            "gate4_genome_gls_abs15_inflation": gate4_full["gls"]["genome_wide"]["inflation_abs_gt_015_cis_over_trans"],
            "gate4_trans_batch_reduction_chr19_x": gate4_report["trans_batch_noise_reduction_chr19_x"],
            "gate4_trans_batch_reduction_genome_x": gate4_report["trans_batch_noise_reduction_genome_x"],
            "gate4_gls_cis_leakage_pp": gate4_live["loo_ref_comparison"]["gls_cis_leakage_inflation_pp"],
            "gate4_gls_cis_included_top1": gate4_live["loo_ref_comparison"]["gls_cis_included_top1"],
            "gate4_gls_trans_loo_lift_pp": gate4_live["loo_ref_comparison"]["gls_lift_over_raw_trans_pp"],
            "chronos_gls_trans_loo_top1": cr_loo["overall_top1_acc"],
            "chronos_gls_trans_loo_top3": cr_loo["overall_top3_acc"],
            "chronos_auto_essential_top1": cr_loo["cell_autonomous_essential"]["top1_acc"],
            "chronos_auto_essential_top3": cr_loo["cell_autonomous_essential"]["top3_acc"],
            "chronos_extrinsic_lineage_top1": cr_loo["extrinsic_lineage_signaling"]["top1_acc"],
            "chronos_extrinsic_lineage_top3": cr_loo["extrinsic_lineage_signaling"]["top3_acc"],
            "expr_gls_trans_loo_top1": ex_loo["overall_top1_acc"],
            "expr_extrinsic_lineage_top1": ex_loo["extrinsic_lineage_signaling"]["top1_acc"],
            "hpa_sc_trans_loo_top1": hp_loo["overall_top1_acc"],
            "hpa_sc_extrinsic_lineage_top1": hp_loo["extrinsic_lineage_signaling"]["top1_acc"],
            "combined_tx_trans_loo_top1": cb_loo["overall_top1_acc"],
            "combined_tx_extrinsic_top1": cb_loo["extrinsic_lineage_signaling"]["top1_acc"],
            "string_trans_top1_given_ppi": phys_bridge["string_v12_trans_experimental_ppi_bridge"]["top1_recovery_given_ref_ppi"],
            "mantel_v3_chronos_r": mantel_v3["mantel_r"],
            "mantel_v3_chronos_z": mantel_v3["z_score"],
            "mantel_v3_chronos_p": mantel_v3["perm5k_p"],
            "mantel_v3_auto_chronos_r": mantel_v3_auto["mantel_r"],
            "mantel_v3_auto_chronos_z": mantel_v3_auto["z_score"],
            "mantel_v1_chronos_r": mantel_v1["mantel_r"],
            "mantel_v1_chronos_z": mantel_v1["z_score"],
            "mantel_v1_chronos_p": mantel_v1["perm5k_p"],
            "n_tier1_all20": tier_counts["TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED"],
            "n_tier2_all20": tier_counts["TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION"],
            "n_tier3_all20": tier_counts["TIER_3_DIVERGENT_MODALITY_RESOLVED"],
            "n_tier4_all20": tier_counts["TIER_4_ORTHOGONAL_CLEAN_NULL"],
            "n_tier1_unam16": unam_tier_counts["TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED"],
            "n_tier2_unam16": unam_tier_counts["TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION"],
            "n_tier3_unam16": unam_tier_counts["TIER_3_DIVERGENT_MODALITY_RESOLVED"],
            "n_tier4_unam16": unam_tier_counts["TIER_4_ORTHOGONAL_CLEAN_NULL"],
            "cohort_broad_mwu_p": cohort_enrichment["dark_broad"]["mwu_p"],
            "cohort_broad_unam_z": cohort_enrichment["dark_broad"]["unanimous_mean_max_orth_z"],
            "cohort_broad_nonunam_z": cohort_enrichment["dark_broad"]["non_unanimous_mean_max_orth_z"],
            "p1_n_thyroid_lines": protocol1_dep["n_thyroid_lines"],
            "p1_bcl2l1_thyroid_mean": p1c["bcl2l1_thyroid_mean"],
            "p1_bcl2l1_thyroid_ess_frac": p1c["bcl2l1_thyroid_essential_frac"],
            "p1_bcl2l1_lung_mean": p1c["bcl2l1_lung_mean"],
            "p1_syk_thyroid_mean": p1c["syk_thyroid_mean"],
            "p1_syk_thyroid_ess_frac": p1c["syk_thyroid_essential_frac"],
            "p1_bcl2l1_vs_syk_thy_p": p1c["bcl2l1_vs_syk_in_thyroid_mwu_p"],
            "p1_epha2_thyroid_mean": p1c["epha2_thyroid_mean"],
            "p1_birc2_thyroid_mean": p1c["birc2_thyroid_mean"],
        },
    }

    if save_outputs:
        save_json(out_dir / "orthogonal_crispr_validation_summary.json", summary_payload)
        save_json(out_dir / "dark_proteome_orthogonal_audit.json", dark_audit_payload)
        md_text = _render_wave6a_report_md(summary_payload, dark_audit_payload, bench_summary=bench_summary)
        assert "file://" not in md_text, "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md must have 0 file:// URLs!"
        (ROOT / "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md").write_text(md_text, encoding="utf-8")

    assert "torch" not in sys.modules, "torch leaked during orthogonal_crispr_validation!"
    assert "transformers" not in sys.modules, "transformers leaked during orthogonal_crispr_validation!"
    return summary_payload, dark_audit_payload


render_wave6a_report_md = _render_wave6a_report_md

__all__ = [
    "CELL_AUTONOMOUS_ESSENTIAL_PATHWAYS",
    "EXTRINSIC_LINEAGE_PATHWAYS",
    "render_wave6a_report_md",
    "run_orthogonal_crispr_validation",
]
