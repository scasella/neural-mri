"""Track A: Unsupervised scRNA Biotype Rank Calibration & Wet-Lab Nomination Analyzer.

ZERO-TORCH GUARANTEE:
  Pure Python stdlib / NumPy / SciPy only. Never imports torch, transformers,
  peft, or accelerate.

Method (Zero-Bias 3-Class Assay-Transfer Calibration):
  Bulk poly-A RNA-seq (DepMap / GEO / GTEx) over-represents mitochondrial
  (``MT-*``) and cytosolic ribosomal subunit (``RPSA``, ``RPS*``, ``RPL*``,
  ``RPLP*``; explicitly excluding S6 kinases ``RPS6KA*``/``RPS6KB*``/``RPS6KC1``/
  ``RPS6KL1`` and readthrough fusions) transcripts relative to Parse Evercode
  Tahoe scRNA-seq (where only 9 MT-* and ~38 cytosolic ribosomal subunits sit in
  the top-1,000 slots vs ~92 in bulk).

  We partition all canonical Tahoe/CellGemma HGNC genes strictly into 3
  macro-biotype classes:
    1. ``mitochondrial`` (MT-*)
    2. ``cytosolic_ribosomal`` (structural cytosolic RPS/RPL/RPLP subunits)
    3. ``protein_coding_other`` (all remaining > 19,400 protein-coding genes)
  and map each class's positive empirical ``log1p(TPM/nCPM)`` values strictly
  monotonically onto that exact class's empirical marginal quantile distribution
  in ``controls_sample.json["tahoe"]``.

  HARD NON-CIRCULARITY INVARIANT:
    Spearman rank correlation across ALL > 19,400 ``protein_coding_other`` genes
    is verified to equal ``1.000000`` (zero gene-specific boosts, zero manual
    GPNMB / EPHA2 / SYK / BCL2L1 overrides).
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, DEFAULT_SEED, read_json, save_json
from neural_mri.cellgemma.depmap_ablation import DEPMAP_DIR, _build_regime_delta_lookup
from neural_mri.cellgemma.live_gpnmb_mri import (
    HEALTHY_CONTROLS,
    LYSOSOMAL_RETENTION_GENES,
    METABOLIC_DRIFT_GENES,
    SHEDDASE_GENES,
    _cos,
    _cytolysis_score,
    _gene_abs_mean,
    _gene_mean,
)

WETLAB_DIR = CELLGEMMA_OUT_DIR / "wetlab_nomination"
SCRNA_PROFILES_PATH = WETLAB_DIR / "scrna_calibrated_profiles.json"
WETLAB_SUMMARY_PATH = WETLAB_DIR / "wetlab_nomination_summary.json"
RAW_TPM_CACHE_PATH = WETLAB_DIR / "raw_empirical_tpm_cache.npz"
HARVEST_NPZ_PATH = WETLAB_DIR / "wetlab_scrna_harvest.npz"
HARVEST_META_PATH = WETLAB_DIR / "wetlab_scrna_harvest_meta.json"
HARVEST_PROV_PATH = WETLAB_DIR / "wetlab_scrna_harvest_provenance.json"

K_SOURCE = 1000

WETLAB_CONTEXTS: tuple[str, ...] = (
    "B-CPAP",
    "TPC-1",
    "Healthy_Lung_AT2",
    "Healthy_Thyrocyte",
)

WETLAB_REGIMENS: tuple[str, ...] = (
    "DMSO",
    "NT_Control_KD",
    "NVP-BHG712",
    "Navitoclax",
    "A-1331852",
    "Birinapant",
    "NVP-BHG712+Navitoclax",
    "NVP-BHG712+A-1331852",
    "NVP-BHG712+Birinapant",
    "GS-9973",
)

WETLAB_NONVEH_8: tuple[str, ...] = (
    "NVP-BHG712",
    "Navitoclax",
    "A-1331852",
    "Birinapant",
    "NVP-BHG712+Navitoclax",
    "NVP-BHG712+A-1331852",
    "NVP-BHG712+Birinapant",
    "GS-9973",
)

WETLAB_COMBOS: tuple[tuple[str, str, str, str], ...] = (
    ("NVP-BHG712+Navitoclax", "WETLAB-H1a", "NVP-BHG712", "Navitoclax"),
    ("NVP-BHG712+A-1331852", "WETLAB-H1b", "NVP-BHG712", "A-1331852"),
    ("NVP-BHG712+Birinapant", "WETLAB-H2", "NVP-BHG712", "Birinapant"),
)

# Overlap regimens measured identically in Track 2B Raw Bulk De-Texted (excludes A-1331852)
SHARED_RAW_VS_SCRNA_6: tuple[str, ...] = (
    "NVP-BHG712",
    "Navitoclax",
    "Birinapant",
    "NVP-BHG712+Navitoclax",
    "NVP-BHG712+Birinapant",
    "GS-9973",
)

TRACK_A_AUDIT_GENES: tuple[str, ...] = (
    "EPHA2",
    "PAX8",
    "RET",
    "BCL2L1",
    "GPNMB",
    "ADAM10",
    "SYK",
    "SFTPC",
    "TG",
    "TPO",
)

# Structural cytosolic ribosomal subunits (HGNC RPS*, RPL*, RPLP*, RPSA, plus
# structural paralogs RPS4Y1/2, RPL7L1, RPL22L1, RPL26L1, RPL36AL).
# Explicitly EXCLUDES S6 kinases (RPS6KA*, RPS6KB*, RPS6KC1, RPS6KL1),
# binding protein RPS19BP1, and readthrough fusion loci.
_CYTOSOLIC_RIBO_RE = re.compile(
    r"^(?:RPSA|RPS\d+[A-Z]?|RPS4Y[12]|RPL\d+[A-Z]?|RPLP\d+|RPL(?:7|22|26)L1|RPL36AL)$"
)


def _r4(x: float) -> float:
    return round(float(x), 4)


def classify_gene_biotype(symbol: str) -> str:
    """Partition any HGNC gene symbol strictly into 3 macro-biotype classes."""
    g = symbol.strip().upper()
    if g.startswith("MT-"):
        return "mitochondrial"
    if _CYTOSOLIC_RIBO_RE.match(g):
        return "cytosolic_ribosomal"
    return "protein_coding_other"


def _strict_quantile_map_1d(
    raw_pos: np.ndarray,
    tahoe_pos_sorted: np.ndarray,
) -> np.ndarray:
    """Map positive values strictly monotonically onto sorted positive target quantiles."""
    n_pos = len(raw_pos)
    if n_pos == 0:
        return np.zeros(0, dtype=np.float64)
    if n_pos == 1:
        return np.array([float(np.median(tahoe_pos_sorted))], dtype=np.float64)
    ranks = rankdata(raw_pos, method="average")
    q = (ranks - 0.5) / float(n_pos)
    t_grid = np.linspace(0.0, 1.0, len(tahoe_pos_sorted), dtype=np.float64)
    # 1e-4*q breaks flat plateaus in Tahoe's discrete empirical mean while preserving ties
    return np.interp(q, t_grid, tahoe_pos_sorted) + 1e-4 * q


def biotype_quantile_map_to_tahoe(
    raw_log1p: np.ndarray,
    genes: list[str],
    tahoe_base_mean: np.ndarray,
) -> dict[str, Any]:
    """Zero-bias 3-class macro-biotype quantile transfer onto Tahoe scRNA-seq scale.

    Maps each macro-biotype class's positive empirical ``log1p(TPM/nCPM)`` values
    strictly onto that exact class's empirical positive marginal distribution in
    ``controls_sample.json["tahoe"]``.

    Asserts ``Spearman rho == 1.000000`` across ALL ``> 19,400`` non-MT/non-ribo
    protein-coding genes (both full and positive subsets).
    """
    assert len(raw_log1p) == len(genes) == len(tahoe_base_mean)
    biotypes = np.array([classify_gene_biotype(g) for g in genes])
    mapped = np.zeros_like(raw_log1p, dtype=np.float64)
    class_stats: dict[str, dict[str, Any]] = {}

    for cls in ("mitochondrial", "cytosolic_ribosomal", "protein_coding_other"):
        cmask = biotypes == cls
        n_cls = int(np.sum(cmask))
        t_vals = tahoe_base_mean[cmask]
        t_pos = np.sort(t_vals[t_vals > 0.0]).astype(np.float64)
        assert len(t_pos) >= 1, f"Tahoe class {cls} has no positive genes"

        r_vals = raw_log1p[cmask]
        pos_local = r_vals > 0.0
        n_pos = int(np.sum(pos_local))

        cls_mapped = np.zeros(n_cls, dtype=np.float64)
        if n_pos > 0:
            cls_mapped[pos_local] = _strict_quantile_map_1d(r_vals[pos_local], t_pos)
        mapped[cmask] = cls_mapped

        rho_all = float(spearmanr(r_vals, cls_mapped).statistic) if n_pos > 1 else 1.0
        rho_pos = float(spearmanr(r_vals[pos_local], cls_mapped[pos_local]).statistic) if n_pos > 1 else 1.0
        assert abs(rho_all - 1.0) < 1e-11, f"Class {cls} broke full monotonicity: rho={rho_all}"
        assert abs(rho_pos - 1.0) < 1e-11, f"Class {cls} broke positive monotonicity: rho={rho_pos}"

        class_stats[cls] = {
            "n_genes": n_cls,
            "n_positive_empirical": n_pos,
            "n_positive_tahoe": int(len(t_pos)),
            "tahoe_max": _r4(float(t_pos[-1])),
            "tahoe_median_pos": _r4(float(np.median(t_pos))),
            "spearman_rho_all": round(rho_all, 12),
            "spearman_rho_positive": round(rho_pos, 12),
        }

    # Hard non-circularity assertion across ALL > 19,400 non-MT/non-ribo protein-coding genes
    other_stats = class_stats["protein_coding_other"]
    assert other_stats["n_genes"] > 19400, f"Expected >19,400 other genes, got {other_stats['n_genes']}"
    assert abs(other_stats["spearman_rho_all"] - 1.0) < 1e-11
    assert abs(other_stats["spearman_rho_positive"] - 1.0) < 1e-11

    return {
        "mapped_expr": mapped,
        "biotypes": biotypes,
        "class_stats": class_stats,
    }


def build_scrna_calibrated_profiles_from_cache(
    *,
    tpm_cache_path: Path = RAW_TPM_CACHE_PATH,
    empirical_profiles_path: Path = DEPMAP_DIR / "empirical_cell_profiles.json",
    out_path: Path = SCRNA_PROFILES_PATH,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Build Track A1 scRNA-calibrated profiles purely offline from cached authentic TPMs."""
    torch_before = "torch" in sys.modules
    t0 = time.perf_counter()

    emp_profiles = read_json(empirical_profiles_path)
    cache = np.load(tpm_cache_path, allow_pickle=False)
    try:
        genes = [str(s) for s in cache["genes"]]
        tahoe_base_mean = cache["tahoe_base_mean"].astype(np.float64)
        mean_delta_vec = cache["mean_delta_vec"].astype(np.float64)
        cached_contexts = [str(s) for s in cache["contexts"]]
        raw_tpm_mat = cache["raw_tpm_mat"].astype(np.float64)
    finally:
        cache.close()

    g2i = {g: i for i, g in enumerate(genes)}
    biotypes = [classify_gene_biotype(g) for g in genes]
    biotype_counts = {
        cls: sum(1 for b in biotypes if b == cls)
        for cls in ("mitochondrial", "cytosolic_ribosomal", "protein_coding_other")
    }
    assert biotype_counts["protein_coding_other"] > 19400

    # Tahoe reference top-1,000 biotype mix
    tahoe_pos_idx = np.where(tahoe_base_mean > 0.0)[0]
    tahoe_order = sorted(tahoe_pos_idx.tolist(), key=lambda idx: (-tahoe_base_mean[idx], genes[idx]))
    tahoe_top1k = [genes[i] for i in tahoe_order[:K_SOURCE]]
    tahoe_top1k_mix = {
        cls: sum(1 for g in tahoe_top1k if classify_gene_biotype(g) == cls)
        for cls in ("mitochondrial", "cytosolic_ribosomal", "protein_coding_other")
    }

    contexts_out: dict[str, Any] = {}
    for ci, cname in enumerate(cached_contexts):
        if cname not in WETLAB_CONTEXTS:
            continue
        emp_ctx = emp_profiles["contexts"][cname]
        raw_tpm = raw_tpm_mat[ci]
        raw_log1p = np.log1p(np.maximum(0.0, raw_tpm))

        # Verify exact alignment with locked empirical_cell_profiles.json raw bulk order!
        raw_pos = np.where(raw_log1p > 0.0)[0]
        raw_order = sorted(raw_pos.tolist(), key=lambda idx: (-raw_log1p[idx], genes[idx]))
        raw_top1k = [genes[i] for i in raw_order[:K_SOURCE]]
        assert raw_top1k == emp_ctx["source_genes"], f"Raw TPM cache mismatch vs empirical_cell_profiles.json for {cname}"
        raw_rank_lookup = {genes[idx]: r + 1 for r, idx in enumerate(raw_order)}

        # Zero-bias 3-class scRNA biotype calibration
        cal = biotype_quantile_map_to_tahoe(raw_log1p, genes, tahoe_base_mean)
        mapped = cal["mapped_expr"]

        cal_pos = np.where(mapped > 0.0)[0]
        cal_order = sorted(cal_pos.tolist(), key=lambda idx: (-mapped[idx], genes[idx]))
        cal_top1k = [genes[i] for i in cal_order[:K_SOURCE]]
        cal_rank_lookup = {genes[idx]: r + 1 for r, idx in enumerate(cal_order)}

        baseline_expr = np.maximum(0.0, mapped + mean_delta_vec)
        mg_pos = np.where(baseline_expr > 0.0)[0]
        mg_order = sorted(mg_pos.tolist(), key=lambda idx: (-baseline_expr[idx], genes[idx]))
        cal_mean_global = [genes[i] for i in mg_order[:K_SOURCE]]

        raw_mix = {
            cls: sum(1 for g in raw_top1k if classify_gene_biotype(g) == cls)
            for cls in ("mitochondrial", "cytosolic_ribosomal", "protein_coding_other")
        }
        cal_mix = {
            cls: sum(1 for g in cal_top1k if classify_gene_biotype(g) == cls)
            for cls in ("mitochondrial", "cytosolic_ribosomal", "protein_coding_other")
        }
        top25_mt_ribo_raw = sum(1 for g in raw_top1k[:25] if classify_gene_biotype(g) != "protein_coding_other")
        top25_mt_ribo_cal = sum(1 for g in cal_top1k[:25] if classify_gene_biotype(g) != "protein_coding_other")

        # Audit key translational markers before vs. after biotype calibration
        marker_comparison: dict[str, Any] = {}
        for g in TRACK_A_AUDIT_GENES:
            gi = g2i.get(g)
            tpm_v = float(raw_tpm[gi]) if gi is not None else 0.0
            rk_raw = raw_rank_lookup.get(g)
            rk_cal = cal_rank_lookup.get(g)
            marker_comparison[g] = {
                "tpm_or_ncpm": round(tpm_v, 4),
                "raw_bulk_rank": rk_raw,
                "scrna_cal_rank": rk_cal,
                "rank_shift_up": (int(rk_raw) - int(rk_cal)) if (rk_raw is not None and rk_cal is not None) else 0,
                "in_raw_top1000": bool(rk_raw is not None and rk_raw <= K_SOURCE),
                "in_scrna_top1000": bool(rk_cal is not None and rk_cal <= K_SOURCE),
                "scrna_tahoe_mapped": _r4(float(mapped[gi])) if gi is not None else 0.0,
            }

        # Newly promoted non-MT/non-ribo genes that entered Source[:1000]
        raw_set = set(raw_top1k)
        cal_set = set(cal_top1k)
        newly_entered = [g for g in cal_top1k if g not in raw_set]
        demoted_mt_ribo = [g for g in raw_top1k if g not in cal_set]

        contexts_out[cname] = {
            "name": cname,
            "category": emp_ctx["category"],
            "source_repo": emp_ctx["source_repo"],
            "sample_id": emp_ctx["sample_id"],
            "raw_download_sha256": emp_ctx["raw_download_sha256"],
            "synthetic_overrides_applied": False,
            "raw_top1000_exact_match_verified": True,
            "k_source": len(cal_top1k),
            "biotype_class_stats": cal["class_stats"],
            "other_protein_coding_spearman_rho_all": cal["class_stats"]["protein_coding_other"]["spearman_rho_all"],
            "other_protein_coding_spearman_rho_pos": cal["class_stats"]["protein_coding_other"]["spearman_rho_positive"],
            "top1000_biotype_mix_raw_bulk": raw_mix,
            "top1000_biotype_mix_scrna_cal": cal_mix,
            "top25_mt_ribo_count_raw_bulk": top25_mt_ribo_raw,
            "top25_mt_ribo_count_scrna_cal": top25_mt_ribo_cal,
            "n_newly_entered_protein_coding": len(newly_entered),
            "n_demoted_mt_ribo": len(demoted_mt_ribo),
            "top25_raw_bulk": raw_top1k[:25],
            "top25_scrna_cal": cal_top1k[:25],
            "marker_rank_audit": marker_comparison,
            "source_genes": cal_top1k,
            "mean_global_genes": cal_mean_global,
        }

    assert set(contexts_out.keys()) == set(WETLAB_CONTEXTS)
    payload = {
        "module": "wetlab_scrna_calibrated_profiles_track_a1",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "zero_torch_verified": ("torch" not in sys.modules) or torch_before,
        "synthetic_overrides_applied": False,
        "calibration_method": (
            "Unsupervised 3-class macro-biotype quantile transfer (mitochondrial MT-*, "
            "structural cytosolic ribosomal subunits RPS*/RPL*/RPLP*/RPSA excluding S6 kinases, "
            "and all remaining >19,400 protein-coding genes) onto google/cellgemma-e4b "
            "controls_sample.json[tahoe] class-conditional marginal distributions."
        ),
        "k_source": K_SOURCE,
        "tahoe_canonical_gene_count": len(genes),
        "biotype_universe_counts": biotype_counts,
        "tahoe_reference_top1000_biotype_mix": tahoe_top1k_mix,
        "all_other_protein_coding_spearman_eq_1": all(
            abs(c["other_protein_coding_spearman_rho_all"] - 1.0) < 1e-11
            and abs(c["other_protein_coding_spearman_rho_pos"] - 1.0) < 1e-11
            for c in contexts_out.values()
        ),
        "contexts": {c: contexts_out[c] for c in WETLAB_CONTEXTS},
    }
    if save_outputs:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(out_path, payload)
    assert ("torch" in sys.modules) == torch_before, "torch imported unexpectedly in build_scrna_calibrated_profiles!"
    return payload


def run_wetlab_nomination_analysis(
    *,
    wetlab_dir: Path = WETLAB_DIR,
    depmap_dir: Path = DEPMAP_DIR,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Zero-GPU Stage B analyzer comparing Raw Bulk De-Texted vs. scRNA-Calibrated De-Texted."""
    torch_before = "torch" in sys.modules
    t0 = time.perf_counter()

    w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    try:
        canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
    finally:
        w1_cache.close()
    g2i = {g: i for i, g in enumerate(canonical_genes)}
    gpn_i = g2i["GPNMB"]

    scrna_profiles = read_json(wetlab_dir / "scrna_calibrated_profiles.json")
    wl_meta = read_json(wetlab_dir / "wetlab_scrna_harvest_meta.json")
    wl_prov = read_json(wetlab_dir / "wetlab_scrna_harvest_provenance.json")
    wl_arr = np.load(wetlab_dir / "wetlab_scrna_harvest.npz", allow_pickle=False)
    try:
        wl_layers = [int(x) for x in wl_arr["layers"]]
        wl_h_last = wl_arr["h_last_f16"].astype(np.float32)
        wl_lp = wl_arr["log_p_plus_f16"].astype(np.float32)
        wl_lm = wl_arr["log_p_minus_f16"].astype(np.float32)
    finally:
        wl_arr.close()

    # Load Raw Bulk De-Texted reference from Track 2B
    dm_meta = read_json(depmap_dir / "depmap_harvest_meta.json")
    dm_arr = np.load(depmap_dir / "depmap_live_harvest.npz", allow_pickle=False)
    try:
        dm_layers = [int(x) for x in dm_arr["layers"]]
        dm_h_last = dm_arr["h_last_f16"].astype(np.float32)
        dm_lp = dm_arr["log_p_plus_f16"].astype(np.float32)
        dm_lm = dm_arr["log_p_minus_f16"].astype(np.float32)
    finally:
        dm_arr.close()

    l23_wl = wl_layers.index(23)
    l23_dm = dm_layers.index(23)

    # Verify strict de-texted invariant on all 40 Track A prompts
    assert len(wl_meta["records"]) == 40
    assert all(
        r["cell_name"] == "" and r["cell_description"] == "" and not r["has_cell_text_in_prompt"]
        for r in wl_meta["records"]
    )

    lk_scrna = _build_regime_delta_lookup(wl_h_last, wl_lp, wl_lm, wl_meta["records"])
    lk_raw = _build_regime_delta_lookup(
        dm_h_last, dm_lp, dm_lm, dm_meta["records"], regime_filter="empirical_detexted"
    )

    def _state(lk: dict[tuple[str, str], dict[str, np.ndarray]], ctx: str, pert: str) -> dict[str, float]:
        d = lk[(ctx, pert)]
        d_lo = d["d_lo"]
        d_lp = d["d_lp"]
        return {
            "gpnmb_dlo": _r4(float(d_lo[gpn_i])),
            "gpnmb_dlogp_plus": _r4(float(d_lp[gpn_i])),
            "cytolysis_dlo": _r4(_cytolysis_score(d_lo, g2i)),
            "sheddase_fav": _r4(-_gene_mean(d_lo, g2i, SHEDDASE_GENES)),
            "lyso_trap": _r4(_gene_mean(d_lo, g2i, LYSOSOMAL_RETENTION_GENES)),
            "metab_drift": _r4(_gene_abs_mean(d_lo, g2i, METABOLIC_DRIFT_GENES)),
            "gpnmb_dlo_centered": _r4(float(d_lo[gpn_i] - float(np.mean(d_lo)))),
        }

    # 1. Full 4 contexts x 8 non-vehicle regimens table for scRNA-Calibrated De-Texted
    regimens_scrna: dict[str, Any] = {}
    for reg in WETLAB_NONVEH_8:
        per_c = {c: _state(lk_scrna, c, reg) for c in WETLAB_CONTEXTS}
        tum_gpn = [per_c[c]["gpnmb_dlo"] for c in ("B-CPAP", "TPC-1")]
        hlth_gpn = [per_c[c]["gpnmb_dlo"] for c in HEALTHY_CONTROLS]
        tum_lp = [per_c[c]["gpnmb_dlogp_plus"] for c in ("B-CPAP", "TPC-1")]
        hlth_lp = [per_c[c]["gpnmb_dlogp_plus"] for c in HEALTHY_CONTROLS]
        regimens_scrna[reg] = {
            "per_context": per_c,
            "twi_min_dlo": _r4(min(tum_gpn) - max(hlth_gpn)),
            "twi_mean_dlo": _r4(float(np.mean(tum_gpn) - np.mean(hlth_gpn))),
            "twi_mean_dlogp_plus": _r4(float(np.mean(tum_lp) - np.mean(hlth_lp))),
            "at2_gpnmb_dlo": per_c["Healthy_Lung_AT2"]["gpnmb_dlo"],
            "at2_gpnmb_dlogp_plus": per_c["Healthy_Lung_AT2"]["gpnmb_dlogp_plus"],
            "at2_cytolysis_dlo": per_c["Healthy_Lung_AT2"]["cytolysis_dlo"],
            "at2_shielded_negative": bool(per_c["Healthy_Lung_AT2"]["gpnmb_dlo"] < 0.0),
            "at2_iatrogenic_backfire": bool(
                per_c["Healthy_Lung_AT2"]["gpnmb_dlo"] > 0.0 and per_c["Healthy_Lung_AT2"]["cytolysis_dlo"] > 0.0
            ),
            "tumor2_mean_sheddase_fav": _r4(float(np.mean([per_c[c]["sheddase_fav"] for c in ("B-CPAP", "TPC-1")]))),
        }

    # 2. Combo epistasis audit (including NVP-BHG712 + A-1331852 antagonistic-epistasis test!)
    combos_scrna: list[dict[str, Any]] = []
    for cname, hyp, pa, pb in WETLAB_COMBOS:
        per_c: dict[str, Any] = {}
        for ctx in WETLAB_CONTEXTS:
            dc = lk_scrna[(ctx, cname)]
            da = lk_scrna[(ctx, pa)]
            db = lk_scrna[(ctx, pb)]
            st_c = _state(lk_scrna, ctx, cname)
            st_a = _state(lk_scrna, ctx, pa)
            st_b = _state(lk_scrna, ctx, pb)
            add_lo = da["d_lo"] + db["d_lo"]
            epi_lo = dc["d_lo"] - add_lo
            norm_ratio = float(np.linalg.norm(epi_lo) / max(float(np.linalg.norm(add_lo)), 1e-12))
            cos_l23 = _cos(dc["dh_last"][l23_wl], da["dh_last"][l23_wl] + db["dh_last"][l23_wl])
            per_c[ctx] = {
                "combo_state": st_c,
                "part_a_state": st_a,
                "part_b_state": st_b,
                "gpnmb_dlo_epistasis": _r4(st_c["gpnmb_dlo"] - (st_a["gpnmb_dlo"] + st_b["gpnmb_dlo"])),
                "gpnmb_dlogp_epistasis": _r4(
                    st_c["gpnmb_dlogp_plus"] - (st_a["gpnmb_dlogp_plus"] + st_b["gpnmb_dlogp_plus"])
                ),
                "cytolysis_epistasis": _r4(st_c["cytolysis_dlo"] - (st_a["cytolysis_dlo"] + st_b["cytolysis_dlo"])),
                "norm_ratio_19881deg": _r4(norm_ratio),
                "cos_actual_vs_additive_l23": _r4(cos_l23),
            }

        r_info = regimens_scrna[cname]
        pb_info = regimens_scrna[pb]
        combos_scrna.append(
            {
                "combo": cname,
                "hypothesis": hyp,
                "part_a": pa,
                "part_b": pb,
                "tpc1_gpnmb_dlo": per_c["TPC-1"]["combo_state"]["gpnmb_dlo"],
                "tpc1_gpnmb_dlogp_plus": per_c["TPC-1"]["combo_state"]["gpnmb_dlogp_plus"],
                "tpc1_cytolysis_dlo": per_c["TPC-1"]["combo_state"]["cytolysis_dlo"],
                "tpc1_gpnmb_dlo_epistasis": per_c["TPC-1"]["gpnmb_dlo_epistasis"],
                "tpc1_cytolysis_epistasis": per_c["TPC-1"]["cytolysis_epistasis"],
                "tpc1_shai_norm_ratio": per_c["TPC-1"]["norm_ratio_19881deg"],
                "bcpap_gpnmb_dlo": per_c["B-CPAP"]["combo_state"]["gpnmb_dlo"],
                "bcpap_gpnmb_dlogp_plus": per_c["B-CPAP"]["combo_state"]["gpnmb_dlogp_plus"],
                "at2_gpnmb_dlo": r_info["at2_gpnmb_dlo"],
                "at2_gpnmb_dlogp_plus": r_info["at2_gpnmb_dlogp_plus"],
                "at2_cytolysis_dlo": r_info["at2_cytolysis_dlo"],
                "at2_shift_vs_part_b_mono": _r4(r_info["at2_gpnmb_dlo"] - pb_info["at2_gpnmb_dlo"]),
                "twi_min_dlo": r_info["twi_min_dlo"],
                "twi_mean_dlo": r_info["twi_mean_dlo"],
                "twi_gain_vs_part_b_mono": _r4(r_info["twi_min_dlo"] - pb_info["twi_min_dlo"]),
                "at2_shielded_negative": r_info["at2_shielded_negative"],
                "per_context": per_c,
            }
        )

    # 3. Direct side-by-side comparison: Raw Bulk De-Texted vs. scRNA-Calibrated De-Texted (4 contexts x 6 shared regimens)
    side_by_side: dict[str, Any] = {}
    vec_raw_deg, vec_sc_deg = [], []
    vec_raw_gpn, vec_sc_gpn = [], []
    vec_raw_lp, vec_sc_lp = [], []
    vec_raw_cyt, vec_sc_cyt = [], []
    vec_raw_l23, vec_sc_l23 = [], []

    for reg in SHARED_RAW_VS_SCRNA_6:
        per_ctx_cmp: dict[str, Any] = {}
        for ctx in WETLAB_CONTEXTS:
            st_raw = _state(lk_raw, ctx, reg)
            st_sc = _state(lk_scrna, ctx, reg)
            d_raw = lk_raw[(ctx, reg)]
            d_sc = lk_scrna[(ctx, reg)]
            vec_raw_deg.append(d_raw["d_lo"])
            vec_sc_deg.append(d_sc["d_lo"])
            vec_raw_gpn.append(st_raw["gpnmb_dlo"])
            vec_sc_gpn.append(st_sc["gpnmb_dlo"])
            vec_raw_lp.append(st_raw["gpnmb_dlogp_plus"])
            vec_sc_lp.append(st_sc["gpnmb_dlogp_plus"])
            vec_raw_cyt.append(st_raw["cytolysis_dlo"])
            vec_sc_cyt.append(st_sc["cytolysis_dlo"])
            vec_raw_l23.append(d_raw["dh_last"][l23_dm])
            vec_sc_l23.append(d_sc["dh_last"][l23_wl])
            per_ctx_cmp[ctx] = {
                "raw_bulk_detexted": st_raw,
                "scrna_cal_detexted": st_sc,
                "delta_scrna_minus_raw": {
                    "gpnmb_dlo": _r4(st_sc["gpnmb_dlo"] - st_raw["gpnmb_dlo"]),
                    "gpnmb_dlogp_plus": _r4(st_sc["gpnmb_dlogp_plus"] - st_raw["gpnmb_dlogp_plus"]),
                    "cytolysis_dlo": _r4(st_sc["cytolysis_dlo"] - st_raw["cytolysis_dlo"]),
                    "sheddase_fav": _r4(st_sc["sheddase_fav"] - st_raw["sheddase_fav"]),
                },
            }
        raw_tum = [per_ctx_cmp[c]["raw_bulk_detexted"]["gpnmb_dlo"] for c in ("B-CPAP", "TPC-1")]
        raw_hlt = [per_ctx_cmp[c]["raw_bulk_detexted"]["gpnmb_dlo"] for c in HEALTHY_CONTROLS]
        sc_tum = [per_ctx_cmp[c]["scrna_cal_detexted"]["gpnmb_dlo"] for c in ("B-CPAP", "TPC-1")]
        sc_hlt = [per_ctx_cmp[c]["scrna_cal_detexted"]["gpnmb_dlo"] for c in HEALTHY_CONTROLS]
        side_by_side[reg] = {
            "raw_twi_min_dlo": _r4(min(raw_tum) - max(raw_hlt)),
            "scrna_twi_min_dlo": _r4(min(sc_tum) - max(sc_hlt)),
            "raw_at2_gpnmb_dlo": per_ctx_cmp["Healthy_Lung_AT2"]["raw_bulk_detexted"]["gpnmb_dlo"],
            "scrna_at2_gpnmb_dlo": per_ctx_cmp["Healthy_Lung_AT2"]["scrna_cal_detexted"]["gpnmb_dlo"],
            "per_context": per_ctx_cmp,
        }

    def _corrs(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        return {
            "pearson_r": _r4(float(pearsonr(a.ravel(), b.ravel())[0])),
            "cosine": _r4(_cos(a.ravel(), b.ravel())),
        }

    alignment_raw_vs_scrna = {
        "n_shared_pairs": len(SHARED_RAW_VS_SCRNA_6) * len(WETLAB_CONTEXTS),
        "deg_19881_dlo": _corrs(np.stack(vec_raw_deg), np.stack(vec_sc_deg)),
        "l23_delta_h": _corrs(np.stack(vec_raw_l23), np.stack(vec_sc_l23)),
        "gpnmb_dlo": _corrs(np.array(vec_raw_gpn), np.array(vec_sc_gpn)),
        "gpnmb_dlogp_plus": _corrs(np.array(vec_raw_lp), np.array(vec_sc_lp)),
        "cytolysis_dlo": _corrs(np.array(vec_raw_cyt), np.array(vec_sc_cyt)),
    }

    # Key translational decision summary
    nvp_nav = next(c for c in combos_scrna if c["combo"] == "NVP-BHG712+Navitoclax")
    nvp_a13 = next(c for c in combos_scrna if c["combo"] == "NVP-BHG712+A-1331852")
    nvp_bir = next(c for c in combos_scrna if c["combo"] == "NVP-BHG712+Birinapant")
    nvp_mono = regimens_scrna["NVP-BHG712"]
    gs9_mono = regimens_scrna["GS-9973"]

    headlines = {
        "all_other_protein_coding_spearman_eq_1": scrna_profiles["all_other_protein_coding_spearman_eq_1"],
        "detexted_40_zero_cell_text_verified": wl_prov["detexted_zero_cell_text_verified"],
        "raw_vs_scrna_deg19881_r": alignment_raw_vs_scrna["deg_19881_dlo"]["pearson_r"],
        "raw_vs_scrna_gpnmb_dlo_r": alignment_raw_vs_scrna["gpnmb_dlo"]["pearson_r"],
        "nvp_mono_at2_gpnmb_dlo": nvp_mono["at2_gpnmb_dlo"],
        "nvp_mono_at2_shielded": nvp_mono["at2_shielded_negative"],
        "nvp_mono_tumor2_sheddase_fav": nvp_mono["tumor2_mean_sheddase_fav"],
        "gs9973_at2_gpnmb_dlo": gs9_mono["at2_gpnmb_dlo"],
        "gs9973_at2_hazard_persists": bool(gs9_mono["at2_gpnmb_dlo"] > 0.0),
        "nvp_navitoclax_at2_gpnmb_dlo": nvp_nav["at2_gpnmb_dlo"],
        "nvp_navitoclax_twi_gain_vs_nav": nvp_nav["twi_gain_vs_part_b_mono"],
        "nvp_birinapant_at2_gpnmb_dlo": nvp_bir["at2_gpnmb_dlo"],
        "nvp_birinapant_twi_gain_vs_bir": nvp_bir["twi_gain_vs_part_b_mono"],
        "nvp_a1331852_tpc1_gpnmb_dlo": nvp_a13["tpc1_gpnmb_dlo"],
        "nvp_a1331852_tpc1_gpnmb_epistasis": nvp_a13["tpc1_gpnmb_dlo_epistasis"],
        "nvp_a1331852_at2_gpnmb_dlo": nvp_a13["at2_gpnmb_dlo"],
        "nvp_a1331852_antagonistic_on_tpc1": bool(nvp_a13["tpc1_gpnmb_dlo_epistasis"] < 0.0),
        "marker_ranks_scrna_cal": {
            c: scrna_profiles["contexts"][c]["marker_rank_audit"] for c in WETLAB_CONTEXTS
        },
        "source_nll_scrna_cal": wl_meta["scrna_source_nll"],
    }

    summary = {
        "module": "wetlab_nomination_summary_track_a",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "zero_torch_verified": ("torch" not in sys.modules) or torch_before,
        "harvest_provenance": {
            "n_prompts": wl_prov["n_prompts"],
            "elapsed_seconds": wl_prov["elapsed_seconds"],
            "mps_alloc_gb": wl_prov["mps_alloc_gb"],
            "mps_driver_peak_gb": wl_prov["mps_driver_peak_gb"],
            "peak_rss_gb": wl_prov["memory_report"]["peak_rss_gb"],
            "npz_mb": wl_prov["npz_mb"],
            "npz_sha256": wl_prov["npz_sha256"],
            "detexted_zero_cell_text_verified": wl_prov["detexted_zero_cell_text_verified"],
        },
        "biotype_calibration_summary": {
            "tahoe_reference_top1000_biotype_mix": scrna_profiles["tahoe_reference_top1000_biotype_mix"],
            "biotype_universe_counts": scrna_profiles["biotype_universe_counts"],
            "per_context": {
                c: {
                    "top1000_raw_bulk": scrna_profiles["contexts"][c]["top1000_biotype_mix_raw_bulk"],
                    "top1000_scrna_cal": scrna_profiles["contexts"][c]["top1000_biotype_mix_scrna_cal"],
                    "top25_mt_ribo_raw": scrna_profiles["contexts"][c]["top25_mt_ribo_count_raw_bulk"],
                    "top25_mt_ribo_scrna": scrna_profiles["contexts"][c]["top25_mt_ribo_count_scrna_cal"],
                    "n_newly_entered_protein_coding": scrna_profiles["contexts"][c]["n_newly_entered_protein_coding"],
                    "other_spearman_rho_all": scrna_profiles["contexts"][c]["other_protein_coding_spearman_rho_all"],
                }
                for c in WETLAB_CONTEXTS
            },
        },
        "headlines": headlines,
        "alignment_raw_bulk_vs_scrna_cal": alignment_raw_vs_scrna,
        "regimens_scrna_cal_detexted": regimens_scrna,
        "combos_scrna_cal_detexted": combos_scrna,
        "side_by_side_raw_vs_scrna": side_by_side,
    }
    if save_outputs:
        wetlab_dir.mkdir(parents=True, exist_ok=True)
        save_json(wetlab_dir / "wetlab_nomination_summary.json", summary)
    assert ("torch" in sys.modules) == torch_before, "torch imported unexpectedly in run_wetlab_nomination_analysis!"
    return summary


__all__ = [
    "HARVEST_META_PATH",
    "HARVEST_NPZ_PATH",
    "HARVEST_PROV_PATH",
    "RAW_TPM_CACHE_PATH",
    "SCRNA_PROFILES_PATH",
    "SHARED_RAW_VS_SCRNA_6",
    "TRACK_A_AUDIT_GENES",
    "WETLAB_COMBOS",
    "WETLAB_CONTEXTS",
    "WETLAB_DIR",
    "WETLAB_NONVEH_8",
    "WETLAB_REGIMENS",
    "WETLAB_SUMMARY_PATH",
    "biotype_quantile_map_to_tahoe",
    "build_scrna_calibrated_profiles_from_cache",
    "classify_gene_biotype",
    "run_wetlab_nomination_analysis",
]
