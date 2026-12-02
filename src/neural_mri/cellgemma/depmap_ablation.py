"""Track 2C + Michaud et al. (2026) Addendum: Zero-GPU 2x2 Empirical De-Texted Attribution,
Coordinate->Forecast Depth Reorganization & Strata-Conditioned Centroid Nulls.

ZERO-TORCH GUARANTEE:
  Pure NumPy / SciPy / scikit-learn / stdlib only. Reads ONLY cached Stage A harvests
  (``depmap_live_harvest.npz``, ``move2_live_harvest.npz``, ``move3_live_harvest.npz``)
  and locked Wave 1/Wave 2 JSONs. NEVER mutates any file in the 14/14 archive chain.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.decomposition import PCA

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, DEFAULT_SEED, ROOT, read_json, save_json
from neural_mri.cellgemma.live_gpnmb_mri import (
    ALL_CONTEXTS,
    HEALTHY_CONTROLS,
    LYSOSOMAL_RETENTION_GENES,
    METABOLIC_DRIFT_GENES,
    SHEDDASE_GENES,
    TUMOR_LINES,
    _auroc,
    _cos,
    _cytolysis_score,
    _eff_rank,
    _gene_abs_mean,
    _gene_mean,
)
from neural_mri.cellgemma.wave2_prompts import LINEAGES, TABLE_A21_COMPOUNDS, WAVE2_DIR
from neural_mri.platonic_engine import leace_erase
from neural_mri.system_atlas.corpus_atlas import ARCHETYPES, load_saved_corpus
from neural_mri.system_atlas.counter_torque_v1_1 import fit_v1_1_counter_torque_system

DEPMAP_DIR = CELLGEMMA_OUT_DIR / "depmap_ablation"

TRACK2_TESTED_5: tuple[str, ...] = ("NVP-BHG712", "Tesaglitazar", "TGX-221", "Marimastat", "DMH-1")
TRACK2_A21_6: tuple[str, ...] = ("NVP-BHG712", "Tesaglitazar", "TGX-221", "Marimastat", "DMH-1", "GS-9973")
TRACK2_SINGLES: tuple[str, ...] = ("NVP-BHG712", "GS-9973", "Navitoclax", "Birinapant", "IFNG")
TRACK2_COMBOS: tuple[tuple[str, str, str, str], ...] = (
    ("NVP-BHG712+Navitoclax", "TPC1-H1a", "NVP-BHG712", "Navitoclax"),
    ("NVP-BHG712+Birinapant", "TPC1-H2", "NVP-BHG712", "Birinapant"),
    ("GS-9973+IFNG", "GS9973-H3", "GS-9973", "IFNG"),
)
TRACK2_NONVEH_12: tuple[str, ...] = (
    "NVP-BHG712",
    "Tesaglitazar",
    "TGX-221",
    "Marimastat",
    "DMH-1",
    "GS-9973",
    "Navitoclax",
    "Birinapant",
    "IFNG",
    "NVP-BHG712+Navitoclax",
    "NVP-BHG712+Birinapant",
    "GS-9973+IFNG",
)
COMBO_CTX_4: tuple[str, ...] = ("TPC-1", "B-CPAP", "Healthy_Lung_AT2", "Healthy_Thyrocyte")


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _row_norm(X: np.ndarray) -> np.ndarray:
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def _exact_mwu_one_sided_p(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 1.0
    res = mannwhitneyu(pos, neg, alternative="greater", method="exact")
    return float(res.pvalue)


def _build_regime_delta_lookup(
    h_last: np.ndarray,
    log_p_plus: np.ndarray,
    log_p_minus: np.ndarray,
    records: list[dict[str, Any]],
    *,
    regime_filter: str | None = None,
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Build (context, perturbation_name) -> {dh_last, d_lo, d_lp, lo_raw, h_raw} stripping pos-0 + bias."""
    filtered = [r for r in records if (regime_filter is None or r.get("regime") == regime_filter)]
    key_to_idx: dict[tuple[str, str], int] = {
        (r["context"], r["perturbation_name"]): int(r["index"]) for r in filtered
    }
    lo_cond = log_p_plus.astype(np.float64) - log_p_minus.astype(np.float64)
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for r in filtered:
        i = int(r["index"])
        c = r["context"]
        p = r["perturbation_name"]
        mod = r["modality"]
        veh_name = "DMSO" if mod in ("drug", "combo_drug") else "NT_Control_KD"
        vi = key_to_idx[(c, veh_name)]
        out[(c, p)] = {
            "h_raw": h_last[i].astype(np.float64),
            "dh_last": h_last[i].astype(np.float64) - h_last[vi].astype(np.float64),
            "lo_raw": lo_cond[i],
            "d_lo": lo_cond[i] - lo_cond[vi],
            "d_lp": log_p_plus[i].astype(np.float64) - log_p_plus[vi].astype(np.float64),
        }
    return out


def _eval_table_a21_regime(
    lookup: dict[tuple[str, str], dict[str, np.ndarray]],
    g2i: dict[str, int],
) -> dict[str, Any]:
    """Test 2.1: Table A.21 surface-trafficking & safety axes on a single regime."""
    a21_meta = {c["drug"]: c for c in TABLE_A21_COMPOUNDS}
    gpn_i = g2i["GPNMB"]

    drugs_out: list[dict[str, Any]] = []
    for drug in TRACK2_A21_6:
        meta = a21_meta[drug]
        per_ctx: dict[str, dict[str, float]] = {}
        for ctx in ALL_CONTEXTS:
            d = lookup[(ctx, drug)]
            d_lo = d["d_lo"]
            d_lp = d["d_lp"]
            g_mean = float(np.mean(d_lo))
            per_ctx[ctx] = {
                "gpnmb_dlo": _r4(float(d_lo[gpn_i])),
                "gpnmb_dlo_centered": _r4(float(d_lo[gpn_i] - g_mean)),
                "gpnmb_dlogp_plus": _r4(float(d_lp[gpn_i])),
                "cytolysis_dlo": _r4(_cytolysis_score(d_lo, g2i)),
                "sheddase_fav": _r4(-_gene_mean(d_lo, g2i, SHEDDASE_GENES)),
                "lyso_trap": _r4(_gene_mean(d_lo, g2i, LYSOSOMAL_RETENTION_GENES)),
                "metab_drift": _r4(_gene_abs_mean(d_lo, g2i, METABOLIC_DRIFT_GENES)),
            }

        tum_gpn = [per_ctx[c]["gpnmb_dlo"] for c in TUMOR_LINES]
        tum_gpn_c = [per_ctx[c]["gpnmb_dlo_centered"] for c in TUMOR_LINES]
        hlth_gpn = [per_ctx[c]["gpnmb_dlo"] for c in HEALTHY_CONTROLS]
        hlth_gpn_c = [per_ctx[c]["gpnmb_dlo_centered"] for c in HEALTHY_CONTROLS]
        twi_min = float(min(tum_gpn) - max(hlth_gpn))
        twi_mean = float(np.mean(tum_gpn) - np.mean(hlth_gpn))
        twi_min_c = float(min(tum_gpn_c) - max(hlth_gpn_c))
        at2_backfire = bool(per_ctx["Healthy_Lung_AT2"]["gpnmb_dlo"] > 0.0 and per_ctx["Healthy_Lung_AT2"]["cytolysis_dlo"] > 0.0)

        drugs_out.append(
            {
                "drug": drug,
                "primary_target": meta["primary_target"],
                "conc_um": float(meta["conc_um"]),
                "wetlab_status_posthoc": meta["wetlab_status"],
                "tumor3_mean_gpnmb_dlo": _r4(float(np.mean(tum_gpn))),
                "tumor3_mean_gpnmb_dlogp_plus": _r4(float(np.mean([per_ctx[c]["gpnmb_dlogp_plus"] for c in TUMOR_LINES]))),
                "tumor3_mean_sheddase_fav": _r4(float(np.mean([per_ctx[c]["sheddase_fav"] for c in TUMOR_LINES]))),
                "tumor3_mean_lyso_trap": _r4(float(np.mean([per_ctx[c]["lyso_trap"] for c in TUMOR_LINES]))),
                "tumor3_mean_metab_drift": _r4(float(np.mean([per_ctx[c]["metab_drift"] for c in TUMOR_LINES]))),
                "twi_min": _r4(twi_min),
                "twi_mean": _r4(twi_mean),
                "twi_min_centered": _r4(twi_min_c),
                "at2_gpnmb_dlo": per_ctx["Healthy_Lung_AT2"]["gpnmb_dlo"],
                "thy_gpnmb_dlo": per_ctx["Healthy_Thyrocyte"]["gpnmb_dlo"],
                "iatrogenic_lung_backfire": at2_backfire,
                "per_context": per_ctx,
            }
        )

    # Exact post-hoc AUROC on the 5 wet-lab tested drugs (3 hits vs 2 FPs = 6 ordered pairs)
    tested = [d for d in drugs_out if d["drug"] in TRACK2_TESTED_5]
    y_true = [1 if d["wetlab_status_posthoc"] == "validated_hit" else 0 for d in tested]
    axis_specs = [
        ("anti_lysosomal_trap_neg_retention", lambda d: -d["tumor3_mean_lyso_trap"]),
        ("anti_metabolic_drift", lambda d: -d["tumor3_mean_metab_drift"]),
        ("sheddase_suppression_fav", lambda d: d["tumor3_mean_sheddase_fav"]),
        ("twi_min", lambda d: d["twi_min"]),
        ("twi_min_centered", lambda d: d["twi_min_centered"]),
        ("twi_mean", lambda d: d["twi_mean"]),
        ("tumor3_mean_gpnmb_dlo", lambda d: d["tumor3_mean_gpnmb_dlo"]),
        ("tumor3_mean_gpnmb_dlogp_plus", lambda d: d["tumor3_mean_gpnmb_dlogp_plus"]),
    ]
    auroc_breakdown: dict[str, dict[str, Any]] = {}
    for aname, fn in axis_specs:
        sc = [float(fn(d)) for d in tested]
        au = _auroc(sc, y_true)
        p_mwu = _exact_mwu_one_sided_p(sc, y_true)
        hits_m = float(np.mean([s for s, y in zip(sc, y_true) if y == 1]))
        fps_m = float(np.mean([s for s, y in zip(sc, y_true) if y == 0]))
        auroc_breakdown[aname] = {
            "auroc_3hits_vs_2fps": _r4(au),
            "exact_mwu_onesided_p": _r4(p_mwu),
            "mean_hits": _r4(hits_m),
            "mean_fps": _r4(fps_m),
        }

    return {
        "compounds": drugs_out,
        "tested_5_auroc_breakdown": auroc_breakdown,
    }


def _eval_tpc1_epistasis_regime(
    lookup: dict[tuple[str, str], dict[str, np.ndarray]],
    g2i: dict[str, int],
    l23_idx: int,
) -> dict[str, Any]:
    """Test 2.2: TPC-1 sensitization & Healthy_Lung_AT2 pulmonary-shielding epistasis."""
    gpn_i = g2i["GPNMB"]

    def _state(ctx: str, pert: str) -> dict[str, float]:
        d = lookup[(ctx, pert)]
        return {
            "gpnmb_dlo": _r4(float(d["d_lo"][gpn_i])),
            "gpnmb_dlogp_plus": _r4(float(d["d_lp"][gpn_i])),
            "cytolysis_dlo": _r4(_cytolysis_score(d["d_lo"], g2i)),
        }

    singles_out: dict[str, dict[str, Any]] = {}
    for sname in TRACK2_SINGLES:
        per_c = {c: _state(c, sname) for c in COMBO_CTX_4}
        tum_vals = [per_c[c]["gpnmb_dlo"] for c in ("TPC-1", "B-CPAP")]
        hlth_vals = [per_c[c]["gpnmb_dlo"] for c in HEALTHY_CONTROLS]
        singles_out[sname] = {
            "per_context": per_c,
            "twi_min_4ctx": _r4(min(tum_vals) - max(hlth_vals)),
            "twi_mean_4ctx": _r4(float(np.mean(tum_vals) - np.mean(hlth_vals))),
            "at2_iatrogenic_backfire": bool(
                per_c["Healthy_Lung_AT2"]["gpnmb_dlo"] > 0.0 and per_c["Healthy_Lung_AT2"]["cytolysis_dlo"] > 0.0
            ),
        }

    combos_out: list[dict[str, Any]] = []
    for cname, hyp, pa, pb in TRACK2_COMBOS:
        per_c: dict[str, Any] = {}
        for ctx in COMBO_CTX_4:
            dc = lookup[(ctx, cname)]
            da = lookup[(ctx, pa)]
            db = lookup[(ctx, pb)]
            st_c = _state(ctx, cname)
            st_a = _state(ctx, pa)
            st_b = _state(ctx, pb)
            add_lo = da["d_lo"] + db["d_lo"]
            epi_lo = dc["d_lo"] - add_lo
            norm_ratio = float(np.linalg.norm(epi_lo) / max(float(np.linalg.norm(add_lo)), 1e-12))
            cos_l23 = _cos(dc["dh_last"][l23_idx], da["dh_last"][l23_idx] + db["dh_last"][l23_idx])
            per_c[ctx] = {
                "combo_state": st_c,
                "part_a_state": st_a,
                "part_b_state": st_b,
                "gpnmb_epistasis": _r4(st_c["gpnmb_dlo"] - (st_a["gpnmb_dlo"] + st_b["gpnmb_dlo"])),
                "cytolysis_epistasis": _r4(st_c["cytolysis_dlo"] - (st_a["cytolysis_dlo"] + st_b["cytolysis_dlo"])),
                "norm_ratio_19881deg": _r4(norm_ratio),
                "cos_actual_vs_additive_l23": _r4(cos_l23),
            }

        tum_vals = [per_c[c]["combo_state"]["gpnmb_dlo"] for c in ("TPC-1", "B-CPAP")]
        hlth_vals = [per_c[c]["combo_state"]["gpnmb_dlo"] for c in HEALTHY_CONTROLS]
        twi_min = float(min(tum_vals) - max(hlth_vals))
        twi_mean = float(np.mean(tum_vals) - np.mean(hlth_vals))
        tpc_st = per_c["TPC-1"]["combo_state"]
        at2_st = per_c["Healthy_Lung_AT2"]["combo_state"]
        pb_at2 = per_c["Healthy_Lung_AT2"]["part_b_state"]
        pb_twi = singles_out[pb]["twi_min_4ctx"]

        combos_out.append(
            {
                "combo": cname,
                "hypothesis": hyp,
                "part_a": pa,
                "part_b": pb,
                "tpc1_gpnmb_dlo": tpc_st["gpnmb_dlo"],
                "tpc1_cytolysis_dlo": tpc_st["cytolysis_dlo"],
                "tpc1_upper_right_sensitized": bool(tpc_st["gpnmb_dlo"] > 0.0 and tpc_st["cytolysis_dlo"] > 0.0),
                "at2_gpnmb_dlo": at2_st["gpnmb_dlo"],
                "at2_cytolysis_dlo": at2_st["cytolysis_dlo"],
                "at2_shift_vs_part_b_mono": _r4(at2_st["gpnmb_dlo"] - pb_at2["gpnmb_dlo"]),
                "twi_min_4ctx": _r4(twi_min),
                "twi_mean_4ctx": _r4(twi_mean),
                "twi_gain_vs_part_b_mono": _r4(twi_min - pb_twi),
                "at2_shielded_negative": bool(at2_st["gpnmb_dlo"] < 0.0),
                "differential_lung_shielding": bool(
                    at2_st["gpnmb_dlo"] < 0.0 and float(np.mean(tum_vals)) > 0.0
                ),
                "tpc1_gpnmb_epistasis": per_c["TPC-1"]["gpnmb_epistasis"],
                "tpc1_cytolysis_epistasis": per_c["TPC-1"]["cytolysis_epistasis"],
                "tpc1_shai_norm_ratio": per_c["TPC-1"]["norm_ratio_19881deg"],
                "tpc1_cos_add_l23": per_c["TPC-1"]["cos_actual_vs_additive_l23"],
                "per_context": per_c,
            }
        )

    return {"singles": singles_out, "combos": combos_out}


def _eq_m2_decompose(T: np.ndarray) -> dict[str, Any]:
    """Exact two-way Eq. M.2 ANOVA decomposition on (C, P) or (C, P, D) tensor."""
    arr = np.asarray(T, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    mu = arr.mean(axis=(0, 1), keepdims=True)
    mc = arr.mean(axis=1, keepdims=True) - mu
    mp = arr.mean(axis=0, keepdims=True) - mu
    inter = arr - mu - mc - mp
    tot_ss = float(np.sum((arr - mu) ** 2))
    c_ss = float(np.sum(mc ** 2) * arr.shape[1])
    p_ss = float(np.sum(mp ** 2) * arr.shape[0])
    i_ss = float(np.sum(inter ** 2))
    err = abs((c_ss + p_ss + i_ss) - tot_ss) / max(tot_ss, 1e-12)
    mat_i = inter.reshape(arr.shape[0], -1)
    sv = np.linalg.svd(mat_i, compute_uv=False)
    e = sv ** 2
    tot_e = max(float(np.sum(e)), 1e-18)
    return {
        "var_cell_main_frac": _r4(c_ss / max(tot_ss, 1e-12)),
        "var_pert_main_frac": _r4(p_ss / max(tot_ss, 1e-12)),
        "var_interaction_ctx_frac": _r4(i_ss / max(tot_ss, 1e-12)),
        "anova_sum_err": _fmt_p(err),
        "interaction_effective_rank": _r4(_eff_rank(sv)),
        "interaction_top2_energy_frac": _r4(float(np.sum(e[:2]) / tot_e)),
        "interaction_tensor": inter,
    }


def _eval_2x2_variance_attribution(
    lk_w2: dict[tuple[str, str], dict[str, np.ndarray]],
    lk_emp_txt: dict[tuple[str, str], dict[str, np.ndarray]],
    lk_emp_detxt: dict[tuple[str, str], dict[str, np.ndarray]],
    g2i: dict[str, int],
    l23_w2: int,
    l23_dm: int,
) -> dict[str, Any]:
    """Test 2.3: Exact attribution of M_ctx interaction to Source: transcriptome vs. Cell line description: text."""
    gpn_i = g2i["GPNMB"]

    def _build_tensors(
        lk: dict[tuple[str, str], dict[str, np.ndarray]],
        ctxs: tuple[str, ...],
        perts: tuple[str, ...],
        l23_i: int,
    ) -> dict[str, np.ndarray]:
        C, P = len(ctxs), len(perts)
        T_l23 = np.zeros((C, P, 2560), dtype=np.float64)
        T_deg = np.zeros((C, P, len(g2i)), dtype=np.float64)
        T_gpn = np.zeros((C, P), dtype=np.float64)
        T_cyt = np.zeros((C, P), dtype=np.float64)
        for ci, c in enumerate(ctxs):
            for pi, p in enumerate(perts):
                d = lk[(c, p)]
                T_l23[ci, pi] = d["dh_last"][l23_i]
                T_deg[ci, pi] = d["d_lo"]
                T_gpn[ci, pi] = float(d["d_lo"][gpn_i])
                T_cyt[ci, pi] = _cytolysis_score(d["d_lo"], g2i)
        return {"l23": T_l23, "deg": T_deg, "gpn": T_gpn, "cyt": T_cyt}

    def _sign_flips(mat: np.ndarray) -> int:
        return int(sum(1 for j in range(mat.shape[1]) if (np.any(mat[:, j] > 0.0) and np.any(mat[:, j] < 0.0))))

    def _pair_align(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
        r_val = float(pearsonr(A.ravel(), B.ravel())[0])
        cos_val = _cos(A.ravel(), B.ravel())
        # Variance fraction of B explained linearly by A (R^2 of optimal scalar projection alpha*A onto B)
        denom = max(float(np.sum(A ** 2)), 1e-12)
        alpha = float(np.sum(A * B) / denom)
        r2_proj = 1.0 - float(np.sum((B - alpha * A) ** 2)) / max(float(np.sum(B ** 2)), 1e-12)
        return {
            "pearson_r": _r4(r_val),
            "cosine": _r4(cos_val),
            "r2_explained_by_source_alone": _r4(r2_proj),
        }

    # 1. Full 6 contexts x 12 non-vehicle perturbations (Empirical_With_Text vs Empirical_DeTexted)
    t_et_6x12 = _build_tensors(lk_emp_txt, ALL_CONTEXTS, TRACK2_NONVEH_12, l23_dm)
    t_ed_6x12 = _build_tensors(lk_emp_detxt, ALL_CONTEXTS, TRACK2_NONVEH_12, l23_dm)

    anova_6x12: dict[str, Any] = {}
    for reg_name, tdict in (("empirical_with_text", t_et_6x12), ("empirical_detexted", t_ed_6x12)):
        rec: dict[str, Any] = {
            "gpnmb_sign_flips": _sign_flips(tdict["gpn"]),
            "cytolysis_sign_flips": _sign_flips(tdict["cyt"]),
            "n_perts": len(TRACK2_NONVEH_12),
        }
        for key in ("l23", "deg", "gpn", "cyt"):
            dec = _eq_m2_decompose(tdict[key])
            rec[key] = {k: v for k, v in dec.items() if k != "interaction_tensor"}
        anova_6x12[reg_name] = rec

    # Direct text-stripping attribution on 6x12 (holding empirical Source: identical!)
    text_strip_6x12: dict[str, Any] = {}
    for key in ("l23", "deg", "gpn", "cyt"):
        inter_detxt = _eq_m2_decompose(t_ed_6x12[key])["interaction_tensor"]
        inter_txt = _eq_m2_decompose(t_et_6x12[key])["interaction_tensor"]
        text_strip_6x12[key] = {
            "raw_response_alignment": _pair_align(t_ed_6x12[key], t_et_6x12[key]),
            "mctx_interaction_alignment": _pair_align(inter_detxt, inter_txt),
            "interaction_norm_ratio_detexted_over_withtext": _r4(
                float(np.linalg.norm(inter_detxt) / max(float(np.linalg.norm(inter_txt)), 1e-12))
            ),
        }

    # 2. Full 3-way matched 4 contexts x 12 non-vehicle perturbations (Wave2 vs Empirical_With_Text vs Empirical_DeTexted)
    t_w2_4x12 = _build_tensors(lk_w2, COMBO_CTX_4, TRACK2_NONVEH_12, l23_w2)
    t_et_4x12 = _build_tensors(lk_emp_txt, COMBO_CTX_4, TRACK2_NONVEH_12, l23_dm)
    t_ed_4x12 = _build_tensors(lk_emp_detxt, COMBO_CTX_4, TRACK2_NONVEH_12, l23_dm)

    three_way_4x12: dict[str, Any] = {"per_regime": {}, "pairwise_attribution": {}}
    for rnm, td in (
        ("wave2_semisynthetic_text", t_w2_4x12),
        ("empirical_with_text", t_et_4x12),
        ("empirical_detexted", t_ed_4x12),
    ):
        three_way_4x12["per_regime"][rnm] = {
            "gpnmb_sign_flips": _sign_flips(td["gpn"]),
            "cytolysis_sign_flips": _sign_flips(td["cyt"]),
            **{
                k: {kk: vv for kk, vv in _eq_m2_decompose(td[k]).items() if kk != "interaction_tensor"}
                for k in ("l23", "deg", "gpn", "cyt")
            },
        }
    for pname, ta, tb in (
        ("empirical_detexted_vs_empirical_with_text__PURE_TEXT_EFFECT", t_ed_4x12, t_et_4x12),
        ("wave2_template_vs_empirical_with_text__PURE_SOURCE_EFFECT", t_w2_4x12, t_et_4x12),
        ("wave2_template_vs_empirical_detexted__TOTAL_SHIFT", t_w2_4x12, t_ed_4x12),
    ):
        three_way_4x12["pairwise_attribution"][pname] = {
            k: {
                "raw_response": _pair_align(ta[k], tb[k]),
                "mctx_interaction": _pair_align(
                    _eq_m2_decompose(ta[k])["interaction_tensor"],
                    _eq_m2_decompose(tb[k])["interaction_tensor"],
                ),
            }
            for k in ("l23", "deg", "gpn", "cyt")
        }

    # 3. Matched 6 contexts x 6 Table A.21 drugs across ALL 3 regimes
    t_w2_6x6 = _build_tensors(lk_w2, ALL_CONTEXTS, TRACK2_A21_6, l23_w2)
    t_et_6x6 = _build_tensors(lk_emp_txt, ALL_CONTEXTS, TRACK2_A21_6, l23_dm)
    t_ed_6x6 = _build_tensors(lk_emp_detxt, ALL_CONTEXTS, TRACK2_A21_6, l23_dm)
    matched_6x6_a21 = {
        "detexted_vs_withtext_gpnmb": _pair_align(t_ed_6x6["gpn"], t_et_6x6["gpn"]),
        "wave2_vs_withtext_gpnmb": _pair_align(t_w2_6x6["gpn"], t_et_6x6["gpn"]),
        "wave2_vs_detexted_gpnmb": _pair_align(t_w2_6x6["gpn"], t_ed_6x6["gpn"]),
        "detexted_vs_withtext_deg19881": _pair_align(t_ed_6x6["deg"], t_et_6x6["deg"]),
        "wave2_vs_withtext_deg19881": _pair_align(t_w2_6x6["deg"], t_et_6x6["deg"]),
        "wave2_vs_detexted_deg19881": _pair_align(t_w2_6x6["deg"], t_ed_6x6["deg"]),
    }

    return {
        "empirical_6x12_anova": anova_6x12,
        "empirical_6x12_text_stripping_attribution": text_strip_6x12,
        "three_way_4x12_attribution": three_way_4x12,
        "matched_6x6_a21_alignment": matched_6x6_a21,
    }


def _cv_ridge_multitarget_r2(X: np.ndarray, Y: np.ndarray, n_folds: int = 6, rel_alpha: float = 0.05) -> float:
    """Scale-invariant dual Ridge K-fold CV R^2 (normalizes penalty by tr(K)/N across cone layers)."""
    n = len(X)
    Yt = Y[:, None] if Y.ndim == 1 else Y.astype(np.float64)
    Y_hat = np.zeros_like(Yt, dtype=np.float64)
    folds = np.arange(n) % n_folds
    for f in range(n_folds):
        te = folds == f
        tr = ~te
        mu_x = X[tr].mean(axis=0, keepdims=True)
        mu_y = Yt[tr].mean(axis=0, keepdims=True)
        Xtr = X[tr] - mu_x
        Xte = X[te] - mu_x
        Ytr = Yt[tr] - mu_y
        K = Xtr @ Xtr.T
        k_scale = max(float(np.trace(K)) / max(len(Xtr), 1), 1e-12)
        dual = np.linalg.solve(K + (rel_alpha * k_scale) * np.eye(len(Xtr)), Ytr)
        Y_hat[te] = (Xte @ Xtr.T) @ dual + mu_y
    ss_res = float(np.sum((Yt - Y_hat) ** 2))
    ss_tot = float(np.sum((Yt - Yt.mean(axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _eval_coordinate_to_forecast_cellgemma(
    h_dm: np.ndarray,
    lo_dm: np.ndarray,
    records_dm: list[dict[str, Any]],
    layers_dm: list[int],
    g2i: dict[str, int],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Michaud et al. (2026, Sec. 5.5.4) Coordinate -> Forecast Depth Reorganization across L17..L41."""
    # A) Track 2B Empirical De-Texted (84 prompts = 6 empirical contexts x 14 perturbations)
    det_recs = [r for r in records_dm if r["regime"] == "empirical_detexted"]
    det_idx = np.array([int(r["index"]) for r in det_recs], dtype=np.int64)
    ctx_list = sorted({r["context"] for r in det_recs})
    pert_list = sorted({r["perturbation_name"] for r in det_recs})
    ctx_to_i = {c: i for i, c in enumerate(ctx_list)}
    pert_to_i = {p: i for i, p in enumerate(pert_list)}

    Y_ctx = np.zeros((len(det_recs), len(ctx_list)), dtype=np.float64)
    Y_pert = np.zeros((len(det_recs), len(pert_list)), dtype=np.float64)
    for k, r in enumerate(det_recs):
        Y_ctx[k, ctx_to_i[r["context"]]] = 1.0
        Y_pert[k, pert_to_i[r["perturbation_name"]]] = 1.0
    Y_coord = np.hstack([Y_ctx, Y_pert])  # Input identity coordinates (cell_context + perturbation)

    # Output forecast targets: top-16 PCA modes of predicted 19,881-gene conditional log-odds + (GPNMB, Cytolysis)
    LO_det = lo_dm[det_idx].astype(np.float64)
    pca_out = PCA(n_components=16, random_state=seed)
    Y_fcast_deg16 = pca_out.fit_transform(LO_det)
    Y_fcast_deg16_std = Y_fcast_deg16 / np.clip(Y_fcast_deg16.std(axis=0, keepdims=True), 1e-6, None)
    gpn_i = g2i["GPNMB"]
    y_gpn_cyt = np.column_stack(
        [
            LO_det[:, gpn_i],
            np.array([_cytolysis_score(LO_det[k], g2i) for k in range(len(det_recs))], dtype=np.float64),
        ]
    )
    y_gpn_cyt_std = (y_gpn_cyt - y_gpn_cyt.mean(axis=0, keepdims=True)) / np.clip(
        y_gpn_cyt.std(axis=0, keepdims=True), 1e-6, None
    )

    detexted_layers: list[dict[str, Any]] = []
    for li, lnum in enumerate(layers_dm):
        X_l = _row_norm(h_dm[det_idx, li, :].astype(np.float64))
        r2_ctx = _cv_ridge_multitarget_r2(X_l, Y_ctx, n_folds=6, rel_alpha=0.05)
        r2_pert = _cv_ridge_multitarget_r2(X_l, Y_pert, n_folds=6, rel_alpha=0.05)
        r2_coord = _cv_ridge_multitarget_r2(X_l, Y_coord, n_folds=6, rel_alpha=0.05)
        r2_fcast16 = _cv_ridge_multitarget_r2(X_l, Y_fcast_deg16_std, n_folds=6, rel_alpha=0.05)
        r2_fcast_gpn = _cv_ridge_multitarget_r2(X_l, y_gpn_cyt_std, n_folds=6, rel_alpha=0.05)
        detexted_layers.append(
            {
                "layer": int(lnum),
                "depth_frac": _r4((lnum + 1) / 42.0),
                "coord_cell_r2": _r4(r2_ctx),
                "coord_pert_r2": _r4(r2_pert),
                "coord_joint_r2": _r4(r2_coord),
                "forecast_deg16_r2": _r4(r2_fcast16),
                "forecast_gpnmb_cyto_r2": _r4(r2_fcast_gpn),
                "forecast_minus_coord_r2": _r4(r2_fcast16 - r2_coord),
            }
        )

    # B) Move 3 Biological Atlas (64 s4 crisis states across L17..L41)
    m3_meta = read_json(WAVE2_DIR / "move3_harvest_meta.json")
    bio_atlas = read_json(WAVE2_DIR / "bio_perturbation_atlas_64.json")
    m3_arr = np.load(WAVE2_DIR / "move3_live_harvest.npz", allow_pickle=False)
    try:
        m3_layers = [int(x) for x in m3_arr["layers"]]
        m3_h_last = m3_arr["h_last_f16"].astype(np.float64)
        m3_lo = m3_arr["log_odds_f16"].astype(np.float64)
    finally:
        m3_arr.close()

    # Extract 64 s4 crisis states and 64 s1 healthy states
    s4_idx = np.zeros(64, dtype=np.int64)
    s1_idx = np.zeros(64, dtype=np.int64)
    for r in m3_meta["records"]:
        if r["slot"] == "s4":
            s4_idx[int(r["case_index"])] = int(r["index"])
        elif r["slot"] == "s1":
            s1_idx[int(r["case_index"])] = int(r["index"])

    arch_to_i = {a: i for i, a in enumerate(ARCHETYPES)}
    lin_to_i = {l: i for i, l in enumerate(LINEAGES)}
    arch_y = np.array([arch_to_i[c["archetype"]] for c in bio_atlas["cases"]], dtype=np.int64)
    lin_y = np.array([lin_to_i[c["lineage"]] for c in bio_atlas["cases"]], dtype=np.int64)
    Y_m3_lin = np.eye(len(LINEAGES), dtype=np.float64)[lin_y]
    Y_m3_arch = np.eye(len(ARCHETYPES), dtype=np.float64)[arch_y]
    Y_m3_coord = np.hstack([Y_m3_lin, Y_m3_arch])

    LO_m3_s4 = m3_lo[s4_idx]
    Y_m3_fcast = PCA(n_components=16, random_state=seed).fit_transform(LO_m3_s4)
    Y_m3_fcast_std = Y_m3_fcast / np.clip(Y_m3_fcast.std(axis=0, keepdims=True), 1e-6, None)

    move3_layers: list[dict[str, Any]] = []
    for li, lnum in enumerate(m3_layers):
        X_s4 = _row_norm(m3_h_last[s4_idx, li, :])
        r2_lin = _cv_ridge_multitarget_r2(X_s4, Y_m3_lin, n_folds=4, rel_alpha=0.05)
        r2_arch = _cv_ridge_multitarget_r2(X_s4, Y_m3_arch, n_folds=4, rel_alpha=0.05)
        r2_crd = _cv_ridge_multitarget_r2(X_s4, Y_m3_coord, n_folds=4, rel_alpha=0.05)
        r2_fc = _cv_ridge_multitarget_r2(X_s4, Y_m3_fcast_std, n_folds=4, rel_alpha=0.05)
        move3_layers.append(
            {
                "layer": int(lnum),
                "depth_frac": _r4((lnum + 1) / 42.0),
                "coord_lineage_r2": _r4(r2_lin),
                "coord_archetype_r2": _r4(r2_arch),
                "coord_joint_r2": _r4(r2_crd),
                "forecast_deg16_r2": _r4(r2_fc),
                "forecast_minus_coord_r2": _r4(r2_fc - r2_crd),
            }
        )

    # C) Strata-Conditioned Permutation Null on Move 3 L23 8x8 Centroid Alignment (Michaud et al. Sec. A.6.5)
    # Reconstruct exact L23 OOF consensus predictions (zero mutation of locked Wave 2 files!)
    cases, _, _ = load_saved_corpus({"out": ROOT / "artifacts" / "system_atlas"})
    qa = np.load(ROOT / "artifacts/system_atlas/quotient_atlas_arrays.npz", allow_pickle=False)
    act_q = np.load(ROOT / "artifacts/system_atlas/activations_qwen/atlas_states.npz", allow_pickle=False)
    act_g = np.load(ROOT / "artifacts/system_atlas/activations_granite/atlas_states.npz", allow_pickle=False)
    try:
        sys_fit = fit_v1_1_counter_torque_system(
            cases=cases,
            st_q=dict(act_q),
            st_g=dict(act_g),
            qa=dict(qa),
            tr_idx=qa["tr_idx"].astype(np.int64),
            n_bootstrap=20,
            seed=seed,
        )
        bio_prose_idx = np.array([i for i, c in enumerate(cases) if c["domain"] == "Biology_Physiology"], dtype=np.int64)
        Q_c = sys_fit["qcu_c"].astype(np.float64)[bio_prose_idx]  # (64, 12)
    finally:
        qa.close()
        act_q.close()
        act_g.close()

    l23_m3_i = m3_layers.index(23)
    X_delta_23 = m3_h_last[s4_idx, l23_m3_i, :] - m3_h_last[s1_idx, l23_m3_i, :]
    cv_folds = np.array(bio_atlas["cv_folds"], dtype=np.int64)
    Y_oof = np.zeros_like(Q_c, dtype=np.float64)
    for fold in range(4):
        f_te = np.where(cv_folds == fold)[0]
        f_tr = np.where(cv_folds != fold)[0]
        C_f = np.zeros((len(f_tr), len(LINEAGES) + 1), dtype=np.float64)
        for k, idx in enumerate(f_tr):
            C_f[k, int(lin_y[idx])] = 1.0
        C_f[:, -1] = np.linalg.norm(X_delta_23[f_tr], axis=1)
        l_f = leace_erase(X_delta_23[f_tr], C_f, X_delta_23[f_te], tol=1e-9)
        pf = PCA(n_components=12, random_state=seed)
        ztr = pf.fit_transform(l_f.X_train)
        zte = pf.transform(l_f.X_splits[0])
        mx = ztr.mean(axis=0, keepdims=True)
        my = Q_c[f_tr].mean(axis=0, keepdims=True)
        W = np.linalg.solve((ztr - mx).T @ (ztr - mx) + 2.5 * np.eye(12), (ztr - mx).T @ (Q_c[f_tr] - my))
        Y_oof[f_te] = (zte - mx) @ W + my

    # Exact observed 8x8 centroid diagonal cosine
    def _centroid_diag_cos(Y_pred: np.ndarray, Y_true: np.ndarray, labels: np.ndarray) -> float:
        C1 = _row_norm(np.stack([Y_pred[labels == a].mean(axis=0) for a in range(8)], axis=0))
        C2 = _row_norm(np.stack([Y_true[labels == a].mean(axis=0) for a in range(8)], axis=0))
        return float(np.mean(np.sum(C1 * C2, axis=1)))

    obs_diag = _centroid_diag_cos(Y_oof, Q_c, arch_y)

    # Strata-conditioned 5,000-perm null: permute archetype labels strictly within matched L23 activation-norm quartiles!
    norms_23 = np.linalg.norm(X_delta_23, axis=1)
    norm_q = np.digitize(norms_23, np.quantile(norms_23, [0.25, 0.5, 0.75]))
    strata_norm = [np.where(norm_q == q)[0] for q in range(4)]
    strata_lin = [np.where(lin_y == l)[0] for l in range(len(LINEAGES))]

    rng_s = np.random.default_rng(seed + 404)
    n_p = 5000
    null_uncond = np.zeros(n_p, dtype=np.float64)
    null_norm_q = np.zeros(n_p, dtype=np.float64)
    null_lin_st = np.zeros(n_p, dtype=np.float64)

    for pi in range(n_p):
        # 1. Case-level unconditional label permutation
        p_u = rng_s.permutation(64)
        null_uncond[pi] = _centroid_diag_cos(Y_oof, Q_c, arch_y[p_u])
        # 2. Activation-norm quartile strata-conditioned permutation
        p_n = np.arange(64)
        for idxs in strata_norm:
            p_n[idxs] = rng_s.permutation(idxs)
        null_norm_q[pi] = _centroid_diag_cos(Y_oof, Q_c, arch_y[p_n])
        # 3. Within-lineage strata-conditioned permutation
        p_l = np.arange(64)
        for idxs in strata_lin:
            p_l[idxs] = rng_s.permutation(idxs)
        null_lin_st[pi] = _centroid_diag_cos(Y_oof, Q_c, arch_y[p_l])

    strata_null_move3 = {
        "observed_l23_8x8_centroid_diag_cos": _r4(obs_diag),
        "n_perm": n_p,
        "unconditional_case_perm5k_p": _fmt_p(float((np.sum(null_uncond >= obs_diag - 1e-12) + 1) / (n_p + 1))),
        "unconditional_null_mean": _r4(float(np.mean(null_uncond))),
        "norm_quartile_strata_perm5k_p": _fmt_p(float((np.sum(null_norm_q >= obs_diag - 1e-12) + 1) / (n_p + 1))),
        "norm_quartile_strata_null_mean": _r4(float(np.mean(null_norm_q))),
        "lineage_strata_perm5k_p": _fmt_p(float((np.sum(null_lin_st >= obs_diag - 1e-12) + 1) / (n_p + 1))),
        "lineage_strata_null_mean": _r4(float(np.mean(null_lin_st))),
    }

    # Summarize peak Coordinate vs peak Forecast layer cleanly
    peak_coord_det = max(detexted_layers, key=lambda r: r["coord_joint_r2"])
    peak_fcast_det = max(detexted_layers, key=lambda r: r["forecast_deg16_r2"])
    peak_coord_m3 = max(move3_layers, key=lambda r: r["coord_joint_r2"])
    peak_fcast_m3 = max(move3_layers, key=lambda r: r["forecast_deg16_r2"])

    return {
        "empirical_detexted_move2_layers": detexted_layers,
        "move3_bio64_layers": move3_layers,
        "headlines": {
            "detexted_peak_coord_layer": peak_coord_det["layer"],
            "detexted_peak_coord_r2": peak_coord_det["coord_joint_r2"],
            "detexted_peak_forecast_layer": peak_fcast_det["layer"],
            "detexted_peak_forecast_r2": peak_fcast_det["forecast_deg16_r2"],
            "detexted_l17_to_l41_coord_delta": _r4(detexted_layers[-1]["coord_joint_r2"] - detexted_layers[0]["coord_joint_r2"]),
            "detexted_l17_to_l41_forecast_delta": _r4(detexted_layers[-1]["forecast_deg16_r2"] - detexted_layers[0]["forecast_deg16_r2"]),
            "move3_peak_coord_layer": peak_coord_m3["layer"],
            "move3_peak_forecast_layer": peak_fcast_m3["layer"],
        },
        "move3_strata_conditioned_centroid_null": strata_null_move3,
    }


def run_depmap_ablation_analysis(
    depmap_dir: Path = DEPMAP_DIR,
    wave2_dir: Path = WAVE2_DIR,
    *,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute Track 2C 2x2 Attribution + Michaud et al. Depth & Strata Audits (zero-torch)."""
    torch_before = "torch" in sys.modules
    t0 = time.perf_counter()

    # Load canonical 19,881 HGNC genes
    w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    try:
        canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
    finally:
        w1_cache.close()
    g2i = {g: i for i, g in enumerate(canonical_genes)}

    emp_profiles = read_json(depmap_dir / "empirical_cell_profiles.json")
    dm_meta = read_json(depmap_dir / "depmap_harvest_meta.json")
    dm_prov = read_json(depmap_dir / "depmap_harvest_provenance.json")
    dm_arr = np.load(depmap_dir / "depmap_live_harvest.npz", allow_pickle=False)
    try:
        dm_layers = [int(x) for x in dm_arr["layers"]]
        dm_h_last = dm_arr["h_last_f16"].astype(np.float32)
        dm_lp = dm_arr["log_p_plus_f16"].astype(np.float32)
        dm_lm = dm_arr["log_p_minus_f16"].astype(np.float32)
    finally:
        dm_arr.close()

    w2_meta = read_json(wave2_dir / "move2_harvest_meta.json")
    w2_arr = np.load(wave2_dir / "move2_live_harvest.npz", allow_pickle=False)
    try:
        w2_layers = [int(x) for x in w2_arr["layers"]]
        w2_h_last = w2_arr["h_last_f16"].astype(np.float32)
        w2_lp = w2_arr["log_p_plus_f16"].astype(np.float32)
        w2_lm = w2_arr["log_p_minus_f16"].astype(np.float32)
    finally:
        w2_arr.close()

    l23_dm = dm_layers.index(23)
    l23_w2 = w2_layers.index(23)

    # Verify strict de-texted invariant on all 84 empirical_detexted prompts
    det_recs = [r for r in dm_meta["records"] if r["regime"] == "empirical_detexted"]
    assert len(det_recs) == 84
    assert all(r["cell_name"] == "" and r["cell_description"] == "" and not r["has_cell_text_in_prompt"] for r in det_recs)

    lk_w2 = _build_regime_delta_lookup(w2_h_last, w2_lp, w2_lm, w2_meta["records"])
    lk_emp_txt = _build_regime_delta_lookup(dm_h_last, dm_lp, dm_lm, dm_meta["records"], regime_filter="empirical_with_text")
    lk_emp_detxt = _build_regime_delta_lookup(dm_h_last, dm_lp, dm_lm, dm_meta["records"], regime_filter="empirical_detexted")

    # Test 2.1: Table A.21 trafficking & safety across all 3 regimes
    test2_1 = {
        "wave2_semisynthetic_text": _eval_table_a21_regime(lk_w2, g2i),
        "empirical_with_text": _eval_table_a21_regime(lk_emp_txt, g2i),
        "empirical_detexted": _eval_table_a21_regime(lk_emp_detxt, g2i),
    }

    # Test 2.2: TPC-1 sensitization & Healthy_Lung_AT2 pulmonary-shielding epistasis across all 3 regimes
    test2_2 = {
        "wave2_semisynthetic_text": _eval_tpc1_epistasis_regime(lk_w2, g2i, l23_w2),
        "empirical_with_text": _eval_tpc1_epistasis_regime(lk_emp_txt, g2i, l23_dm),
        "empirical_detexted": _eval_tpc1_epistasis_regime(lk_emp_detxt, g2i, l23_dm),
    }

    # Test 2.3: Exact 2x2 variance attribution (Source: vs Cell line description: text)
    test2_3 = _eval_2x2_variance_attribution(lk_w2, lk_emp_txt, lk_emp_detxt, g2i, l23_w2, l23_dm)

    # Addendum: Michaud et al. (2026) Coordinate -> Forecast depth audit & Move 3 strata null
    dm_lo_cond = dm_lp.astype(np.float64) - dm_lm.astype(np.float64)
    michaud_audit = _eval_coordinate_to_forecast_cellgemma(
        dm_h_last, dm_lo_cond, dm_meta["records"], dm_layers, g2i, seed=seed
    )

    # Compact empirical provenance summary for downstream reports & UI
    emp_prov_summary: dict[str, Any] = {}
    for cname in ALL_CONTEXTS:
        c = emp_profiles["contexts"][cname]
        emp_prov_summary[cname] = {
            "source_repo": c["source_repo"],
            "sample_id": c["sample_id"],
            "n_measured_canonical_hgnc": c["n_measured_canonical_hgnc_19881"],
            "spearman_rho_quantile_map": c["quantile_map_spearman_rho_all"],
            "gpnmb_tpm": c["gpnmb_empirical"]["tpm_or_ntpm"],
            "gpnmb_rank": c["gpnmb_empirical"]["empirical_rank"],
            "gpnmb_percentile": c["gpnmb_empirical"]["empirical_percentile"],
            "gpnmb_in_top1000": c["gpnmb_empirical"]["in_top1000_source"],
            "top8_genes": c["top25_source_genes"][:8],
            "unperturbed_source_nll": dm_meta["empirical_source_nll"].get(cname),
            "key_markers": {
                m: c["marker_sanity_audit"][m]["tpm_or_ntpm"]
                for m in ("GPNMB", "PAX8", "RET", "BRAF", "SFTPC", "SFTPB", "TG", "TPO", "BCL2L1", "EPHA2", "SYK")
                if m in c["marker_sanity_audit"]
            },
        }

    summary = {
        "module": "depmap_empirical_detexted_ablation_track2c",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "empirical_profiles_summary": emp_prov_summary,
        "harvest_provenance": dm_prov,
        "test2_1_table_a21_trafficking_and_safety": test2_1,
        "test2_2_tpc1_and_lung_shielding_epistasis": test2_2,
        "test2_3_2x2_variance_attribution": test2_3,
        "michaud_2026_coord_to_forecast_and_strata_null": michaud_audit,
    }

    if not torch_before:
        assert "torch" not in sys.modules, "Track 2C analyzer MUST NOT import torch"
    if save_outputs:
        depmap_dir.mkdir(parents=True, exist_ok=True)
        save_json(depmap_dir / "depmap_ablation_summary.json", summary)
    return summary


__all__ = ["DEPMAP_DIR", "run_depmap_ablation_analysis"]
