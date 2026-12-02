"""Move 2 (Zero-GPU Stage B): Live GPNMB CAR-T Perturbation MRI, Non-Circular Table A.21
Resolution, TPC-1 Survival-Shield Counter-Torque & Healthy-Tissue Therapeutic Window.

ZERO-TORCH GUARANTEE:
  Pure NumPy / SciPy / stdlib. Reads ONLY Stage A cached ``move2_live_harvest.npz``,
  ``move2_harvest_meta.json``, ``wave2_cell_contexts.json`` and locked Wave 1
  ``gene_atlas_cache.npz``.

NON-CIRCULARITY INVARIANT:
  ``compute_noncircular_table_a21_scores(...)`` NEVER reads or touches wet-lab
  ``wetlab_status`` or ``wetlab_surface_fold`` labels. Passing shuffled or masked
  wet-lab status fields yields bitwise identical predictions (verified by pytest).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, DEFAULT_SEED, read_json, save_json
from neural_mri.cellgemma.gene_atlas import build_curated_hgnc_pathways
from neural_mri.cellgemma.gpnmb_scout import (
    CART_ANTI_APOPTOSIS,
    CART_PRO_CYTOLYSIS,
    GPNMB_ANTIGEN_AXIS,
)
from neural_mri.cellgemma.wave2_prompts import TABLE_A21_COMPOUNDS, WAVE2_DIR
from neural_mri.platonic_engine import leace_erase

TUMOR_LINES: tuple[str, ...] = ("B-CPAP", "IHH-4", "TPC-1")
HEALTHY_CONTROLS: tuple[str, ...] = ("Healthy_Lung_AT2", "Healthy_Thyrocyte")
ALL_CONTEXTS: tuple[str, ...] = (
    "B-CPAP",
    "IHH-4",
    "TPC-1",
    "FTC-133",
    "Healthy_Thyrocyte",
    "Healthy_Lung_AT2",
)

MITF_TFEB_MODULE = ("MITF", "TFEB", "CD36", "ACP5")
SHEDDASE_GENES = ("ADAM10", "ADAM17", "MMP2")
LYSOSOMAL_RETENTION_GENES = ("LAMP1", "LAMP2", "CTSD", "CTSB", "SQSTM1")
METABOLIC_DRIFT_GENES = (
    "CPT1A", "ACOX1", "PDK4", "FABP4", "ACACA", "FASN", "SREBF1", "HK2", "LDHA", "PPARGC1A",
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - float(np.mean(a))
    bb = b - float(np.mean(b))
    return _cos(aa, bb)


def _auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return float(wins / float(len(pos) * len(neg)))


def _zscore_dict(vals: dict[str, float]) -> dict[str, float]:
    arr = np.array(list(vals.values()), dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd < 1e-12:
        return {k: 0.0 for k in vals}
    return {k: float((v - mu) / sd) for k, v in vals.items()}


def _gene_mean(vec: np.ndarray, g2i: dict[str, int], genes: tuple[str, ...] | list[str]) -> float:
    idxs = [g2i[g] for g in genes if g in g2i]
    if not idxs:
        return 0.0
    return float(np.mean(vec[idxs]))


def _gene_abs_mean(vec: np.ndarray, g2i: dict[str, int], genes: tuple[str, ...] | list[str]) -> float:
    idxs = [g2i[g] for g in genes if g in g2i]
    if not idxs:
        return 0.0
    return float(np.mean(np.abs(vec[idxs])))


def _eff_rank(s: np.ndarray) -> float:
    """Roy-Vetterli spectral effective rank exp(H(s^2 / sum s^2))."""
    e = np.asarray(s, dtype=np.float64) ** 2
    tot = float(np.sum(e))
    if tot <= 1e-18:
        return 0.0
    p = e / tot
    p = p[p > 1e-18]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _cytolysis_score(delta_lo: np.ndarray, g2i: dict[str, int]) -> float:
    """Extrinsic CAR-T cytolysis / apoptosis axis minus anti-apoptotic survival shield."""
    pro = _gene_mean(delta_lo, g2i, CART_PRO_CYTOLYSIS)
    anti = _gene_mean(delta_lo, g2i, CART_ANTI_APOPTOSIS)
    return float(pro - anti)


def _antigen_module_score(delta_lo: np.ndarray, g2i: dict[str, int]) -> float:
    return _gene_mean(delta_lo, g2i, GPNMB_ANTIGEN_AXIS)


def _build_delta_maps(
    h_last: np.ndarray,
    log_odds: np.ndarray,
    log_p_plus: np.ndarray,
    log_p_minus: np.ndarray,
    records: list[dict[str, Any]],
) -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute matched-vehicle deltas (drug - DMSO; genetic/cytokine - NT_Control_KD)."""
    pid_to_idx = {r["prompt_id"]: int(r["index"]) for r in records}
    n = len(records)
    dh_last = np.zeros_like(h_last, dtype=np.float64)
    d_lo = np.zeros_like(log_odds, dtype=np.float64)
    d_lp = np.zeros_like(log_p_plus, dtype=np.float64)
    d_lm = np.zeros_like(log_p_minus, dtype=np.float64)

    for r in records:
        i = int(r["index"])
        c = r["context"]
        mod = r["modality"]
        veh_id = f"veh_dmso__{c}" if mod in ("drug", "combo_drug") else f"veh_ntkd__{c}"
        vi = pid_to_idx[veh_id]
        dh_last[i] = h_last[i].astype(np.float64) - h_last[vi].astype(np.float64)
        d_lo[i] = log_odds[i].astype(np.float64) - log_odds[vi].astype(np.float64)
        d_lp[i] = log_p_plus[i].astype(np.float64) - log_p_plus[vi].astype(np.float64)
        d_lm[i] = log_p_minus[i].astype(np.float64) - log_p_minus[vi].astype(np.float64)

    return pid_to_idx, dh_last, d_lo, d_lp, d_lm


def fit_live_bio_leace(
    dh_layer: np.ndarray,
    d_lo: np.ndarray,
    records: list[dict[str, Any]],
    g2i: dict[str, int],
    pathways: dict[str, list[int]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Non-circular Biological Parkinson's A LEACE erasing generic stress/metabolic drift.

    Fit strictly on non-vehicle live perturbation shifts using ONLY unsupervised
    housekeeping/stress/metabolic confound signatures (zero wet-lab labels!).
    """
    non_veh = [int(r["index"]) for r in records if r["group"] != "vehicle"]
    X_fit = dh_layer[non_veh].astype(np.float64)

    # Strictly unsupervised biological confounds computed from each perturbation's own response
    ox_idx = pathways.get("OXPHOS", [])
    ribo_idx = pathways.get("Ribosome", [])
    upr_idx = pathways.get("Chaperone_UPR", [])
    cc_idx = pathways.get("Cell_Cycle", [])

    C = np.zeros((len(non_veh), 6), dtype=np.float64)
    for k, idx in enumerate(non_veh):
        v = d_lo[idx]
        C[k, 0] = float(np.linalg.norm(dh_layer[idx]))
        C[k, 1] = float(np.mean(v[ox_idx])) if ox_idx else 0.0
        C[k, 2] = float(np.mean(v[ribo_idx])) if ribo_idx else 0.0
        C[k, 3] = float(np.mean(v[upr_idx])) if upr_idx else 0.0
        C[k, 4] = float(np.mean(v[cc_idx])) if cc_idx else 0.0
        C[k, 5] = float(np.mean(v))

    res = leace_erase(X_fit, C, dh_layer.astype(np.float64), tol=1e-9)
    X_all_clean = res.X_splits[0]
    # Verify exact idempotence P_perp(P_perp(X)) == P_perp(X)
    X_twice = res.transform(X_all_clean)
    idemp_err = float(np.max(np.abs(X_twice - X_all_clean)))
    audit = {
        "n_perturbations_fit": len(non_veh),
        "confounds_erased": [
            "live_shift_norm",
            "OXPHOS_mean_delta_logodds",
            "Ribosome_mean_delta_logodds",
            "Chaperone_UPR_mean_delta_logodds",
            "Cell_Cycle_mean_delta_logodds",
            "global_all_gene_mean_shift",
        ],
        "leace_rank": int(res.rank),
        "max_proj_residual": float(f"{res.max_proj_residual:.3e}"),
        "max_cov_residual": float(f"{res.max_cov_residual:.3e}"),
        "idempotence_error": float(f"{idemp_err:.3e}"),
    }
    return X_all_clean, audit


def compute_noncircular_table_a21_scores(
    compounds: list[dict[str, Any]],
    *,
    pid_to_idx: dict[str, int],
    dh_l23_raw: np.ndarray,
    dh_l23_clean: np.ndarray,
    dh_l41_raw: np.ndarray,
    d_lo: np.ndarray,
    d_lp: np.ndarray,
    rollouts: dict[str, Any],
    g2i: dict[str, int],
) -> list[dict[str, Any]]:
    """Strictly zero-label live predictor for Table A.21 compounds.

    INVARIANT: Reads ONLY ``drug``, ``primary_target``, ``companion_targets``, ``rank``,
    and ``conc_um`` from ``compounds`` — NEVER inspects ``wetlab_status`` or
    ``wetlab_surface_fold``.
    """
    gpnmb_i = g2i["GPNMB"]
    raw_rows: list[dict[str, Any]] = []

    for comp in compounds:
        drug = str(comp["drug"])
        tgt = str(comp["primary_target"])
        rank_orig = int(comp["rank"])
        conc_um = float(comp["conc_um"])

        per_ctx: dict[str, dict[str, Any]] = {}
        for c in ALL_CONTEXTS:
            di = pid_to_idx[f"a21_drug__{drug}__{c}"]
            ki = pid_to_idx[f"a21_kd__{tgt}__{c}"]

            l23_conc_raw = _cos(dh_l23_raw[di], dh_l23_raw[ki])
            l23_conc_leace = _cos(dh_l23_clean[di], dh_l23_clean[ki])
            l41_conc_raw = _cos(dh_l41_raw[di], dh_l41_raw[ki])
            deg_conc = _pearson(d_lo[di], d_lo[ki])

            gpnmb_dlo = float(d_lo[di, gpnmb_i])
            gpnmb_dlp = float(d_lp[di, gpnmb_i])
            kd_gpnmb_dlo = float(d_lo[ki, gpnmb_i])
            mitf_tfeb = _gene_mean(d_lo[di], g2i, MITF_TFEB_MODULE)
            sheddase_fav = -_gene_mean(d_lo[di], g2i, SHEDDASE_GENES)
            lyso_ret = _gene_mean(d_lo[di], g2i, LYSOSOMAL_RETENTION_GENES)
            met_drift = _gene_abs_mean(d_lo[di], g2i, METABOLIC_DRIFT_GENES)
            cyto = _cytolysis_score(d_lo[di], g2i)
            ant_mod = _antigen_module_score(d_lo[di], g2i)

            # Companion KD concordance where harvested (ACVR1 for DMH-1, ADAM10 for Marimastat)
            comp_conc = None
            for cg in ("ACVR1", "ADAM10"):
                if cg in comp.get("companion_targets", []) and f"a21_comp_kd__{cg}__{c}" in pid_to_idx:
                    ci = pid_to_idx[f"a21_comp_kd__{cg}__{c}"]
                    comp_conc = {
                        "companion_gene": cg,
                        "l23_conc_leace": round(_cos(dh_l23_clean[di], dh_l23_clean[ci]), 4),
                        "deg_conc": round(_pearson(d_lo[di], d_lo[ci]), 4),
                        "kd_gpnmb_dlo": round(float(d_lo[ci, gpnmb_i]), 4),
                    }

            rkey = f"a21_drug__{drug}__{c}"
            rinfo = rollouts.get(rkey)
            per_ctx[c] = {
                "l23_conc_raw": round(l23_conc_raw, 4),
                "l23_conc_leace": round(l23_conc_leace, 4),
                "l41_conc_raw": round(l41_conc_raw, 4),
                "deg_conc_19881": round(deg_conc, 4),
                "gpnmb_delta_log_odds": round(gpnmb_dlo, 4),
                "gpnmb_delta_log_p_plus": round(gpnmb_dlp, 4),
                "kd_gpnmb_delta_log_odds": round(kd_gpnmb_dlo, 4),
                "antigen_module_dlo": round(ant_mod, 4),
                "mitf_tfeb_dlo": round(mitf_tfeb, 4),
                "sheddase_favorable_shift": round(sheddase_fav, 4),
                "lysosomal_retention_dlo": round(lyso_ret, 4),
                "metabolic_drift_abs": round(met_drift, 4),
                "cytolysis_axis_dlo": round(cyto, 4),
                "companion_kd": comp_conc,
                "rollout_gpnmb_lfc_mean": rinfo["gpnmb_lfc_mean"] if rinfo else None,
                "rollout_gpnmb_t_stat": rinfo["gpnmb_t_stat"] if rinfo else None,
                "rollout_gpnmb_lfc_greedy": rinfo["gpnmb_lfc_greedy"] if rinfo else None,
                "rollout_n_up_mean": rinfo["stochastic_mean_n_up"] if rinfo else None,
                "rollout_n_down_mean": rinfo["stochastic_mean_n_down"] if rinfo else None,
            }

        # Aggregate strictly over the 3 tumor lines (B-CPAP, IHH-4, TPC-1)
        mean_l23_raw = float(np.mean([per_ctx[c]["l23_conc_raw"] for c in TUMOR_LINES]))
        mean_l23_leace = float(np.mean([per_ctx[c]["l23_conc_leace"] for c in TUMOR_LINES]))
        mean_deg_conc = float(np.mean([per_ctx[c]["deg_conc_19881"] for c in TUMOR_LINES]))
        mean_gpnmb_dlo = float(np.mean([per_ctx[c]["gpnmb_delta_log_odds"] for c in TUMOR_LINES]))
        mean_kd_gpnmb_dlo = float(np.mean([per_ctx[c]["kd_gpnmb_delta_log_odds"] for c in TUMOR_LINES]))
        mean_sheddase = float(np.mean([per_ctx[c]["sheddase_favorable_shift"] for c in TUMOR_LINES]))
        mean_lyso = float(np.mean([per_ctx[c]["lysosomal_retention_dlo"] for c in TUMOR_LINES]))
        mean_drift = float(np.mean([per_ctx[c]["metabolic_drift_abs"] for c in TUMOR_LINES]))
        mean_mitf = float(np.mean([per_ctx[c]["mitf_tfeb_dlo"] for c in TUMOR_LINES]))
        mean_cyto = float(np.mean([per_ctx[c]["cytolysis_axis_dlo"] for c in TUMOR_LINES]))

        # Therapeutic Window Index (TWI) — min tumor minus max healthy
        min_tumor_gpnmb = float(min(per_ctx[c]["gpnmb_delta_log_odds"] for c in TUMOR_LINES))
        max_healthy_gpnmb = float(max(per_ctx[h]["gpnmb_delta_log_odds"] for h in HEALTHY_CONTROLS))
        twi_min = min_tumor_gpnmb - max_healthy_gpnmb
        twi_mean = mean_gpnmb_dlo - max_healthy_gpnmb

        # Context selectivity: B-CPAP minus mean(IHH-4, TPC-1)
        bcpap_sel = per_ctx["B-CPAP"]["gpnmb_delta_log_odds"] - 0.5 * (
            per_ctx["IHH-4"]["gpnmb_delta_log_odds"] + per_ctx["TPC-1"]["gpnmb_delta_log_odds"]
        )

        # Rollout summary over tumor lines
        r_lfcs = [per_ctx[c]["rollout_gpnmb_lfc_mean"] for c in TUMOR_LINES if per_ctx[c]["rollout_gpnmb_lfc_mean"] is not None]
        r_tstats = [per_ctx[c]["rollout_gpnmb_t_stat"] for c in TUMOR_LINES if per_ctx[c]["rollout_gpnmb_t_stat"] is not None]

        raw_rows.append(
            {
                "table_a21_rank": rank_orig,
                "drug": drug,
                "primary_target": tgt,
                "conc_um": conc_um,
                "tumor3_mean_l23_conc_raw": round(mean_l23_raw, 4),
                "tumor3_mean_l23_conc_leace": round(mean_l23_leace, 4),
                "tumor3_mean_deg_conc_19881": round(mean_deg_conc, 4),
                "tumor3_mean_gpnmb_dlo": round(mean_gpnmb_dlo, 4),
                "tumor3_mean_kd_gpnmb_dlo": round(mean_kd_gpnmb_dlo, 4),
                "tumor3_mean_mitf_tfeb_dlo": round(mean_mitf, 4),
                "tumor3_mean_sheddase_favorable": round(mean_sheddase, 4),
                "tumor3_mean_lysosomal_retention": round(mean_lyso, 4),
                "tumor3_mean_metabolic_drift": round(mean_drift, 4),
                "tumor3_mean_cytolysis_dlo": round(mean_cyto, 4),
                "bcpap_selectivity_gpnmb_dlo": round(float(bcpap_sel), 4),
                "rollout_tumor3_mean_gpnmb_lfc": round(float(np.mean(r_lfcs)), 5) if r_lfcs else None,
                "rollout_tumor3_peak_t_stat": round(float(np.max(r_tstats)), 4) if r_tstats else None,
                "twi_min_tumor_minus_max_healthy": round(float(twi_min), 4),
                "twi_mean_tumor_minus_max_healthy": round(float(twi_mean), 4),
                "healthy_lung_at2_gpnmb_dlo": per_ctx["Healthy_Lung_AT2"]["gpnmb_delta_log_odds"],
                "healthy_thyrocyte_gpnmb_dlo": per_ctx["Healthy_Thyrocyte"]["gpnmb_delta_log_odds"],
                "healthy_lung_at2_cytolysis_dlo": per_ctx["Healthy_Lung_AT2"]["cytolysis_axis_dlo"],
                "healthy_thyrocyte_cytolysis_dlo": per_ctx["Healthy_Thyrocyte"]["cytolysis_axis_dlo"],
                "per_context": per_ctx,
            }
        )

    # Strictly zero-label standardized composite live score (z-scored across the 10 compounds)
    z_l23 = _zscore_dict({r["drug"]: r["tumor3_mean_l23_conc_leace"] for r in raw_rows})
    z_deg = _zscore_dict({r["drug"]: r["tumor3_mean_deg_conc_19881"] for r in raw_rows})
    z_gpn = _zscore_dict({r["drug"]: r["tumor3_mean_gpnmb_dlo"] for r in raw_rows})
    z_shd = _zscore_dict({r["drug"]: r["tumor3_mean_sheddase_favorable"] for r in raw_rows})
    z_drf = _zscore_dict({r["drug"]: r["tumor3_mean_metabolic_drift"] for r in raw_rows})

    for r in raw_rows:
        d = r["drug"]
        # Equal-weight mechanistic live composite: target-drug alignment + GPNMB shift + sheddase preservation - metabolic drift
        comp_score = 0.30 * z_l23[d] + 0.20 * z_deg[d] + 0.25 * z_gpn[d] + 0.15 * z_shd[d] - 0.10 * z_drf[d]
        r["noncircular_live_score"] = round(float(comp_score), 4)
        r["score_components_z"] = {
            "z_l23_conc_leace": round(z_l23[d], 4),
            "z_deg_conc": round(z_deg[d], 4),
            "z_gpnmb_dlo": round(z_gpn[d], 4),
            "z_sheddase_fav": round(z_shd[d], 4),
            "z_neg_metabolic_drift": round(-z_drf[d], 4),
        }

    return raw_rows


def _evaluate_table_a21_posthoc(
    scored_rows: list[dict[str, Any]],
    compounds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Post-hoc evaluation against Wang et al. Table A.21 wet-lab outcomes (NEVER used during scoring)."""
    meta_by_drug = {c["drug"]: c for c in compounds}
    tested = []
    untested = []
    for r in scored_rows:
        m = meta_by_drug[r["drug"]]
        st = m["wetlab_status"]
        r["wetlab_status_posthoc"] = st
        r["wetlab_surface_fold_posthoc"] = m["wetlab_surface_fold"]
        if st in ("validated_hit", "false_positive"):
            tested.append((r, 1 if st == "validated_hit" else 0))
        else:
            untested.append(r)

    metrics = [
        "noncircular_live_score",
        "tumor3_mean_l23_conc_raw",
        "tumor3_mean_l23_conc_leace",
        "tumor3_mean_deg_conc_19881",
        "tumor3_mean_gpnmb_dlo",
        "tumor3_mean_kd_gpnmb_dlo",
        "tumor3_mean_sheddase_favorable",
        "tumor3_mean_lysosomal_retention",
        "tumor3_mean_metabolic_drift",
        "twi_min_tumor_minus_max_healthy",
    ]
    auroc_table: dict[str, Any] = {}
    labels = [y for _, y in tested]
    for k in metrics:
        vals = [float(r[k]) for r, _ in tested]
        au = _auroc(vals, labels)
        hits_m = float(np.mean([v for v, y in zip(vals, labels) if y == 1]))
        fps_m = float(np.mean([v for v, y in zip(vals, labels) if y == 0]))
        auroc_table[k] = {
            "auroc_3hits_vs_2fps": round(au, 4),
            "hits_mean": round(hits_m, 4),
            "fps_mean": round(fps_m, 4),
            "hits_minus_fps": round(hits_m - fps_m, 4),
        }
    # Explicitly report surface-trafficking & low-drift directions (anti-lysosomal trap = -lysosomal_retention, low-drift = -metabolic_drift)
    auroc_table["anti_lysosomal_trap_neg_retention"] = {
        "auroc_3hits_vs_2fps": round(1.0 - auroc_table["tumor3_mean_lysosomal_retention"]["auroc_3hits_vs_2fps"], 4),
        "hits_mean": round(-auroc_table["tumor3_mean_lysosomal_retention"]["hits_mean"], 4),
        "fps_mean": round(-auroc_table["tumor3_mean_lysosomal_retention"]["fps_mean"], 4),
        "hits_minus_fps": round(-auroc_table["tumor3_mean_lysosomal_retention"]["hits_minus_fps"], 4),
    }
    auroc_table["low_metabolic_drift_neg_drift"] = {
        "auroc_3hits_vs_2fps": round(1.0 - auroc_table["tumor3_mean_metabolic_drift"]["auroc_3hits_vs_2fps"], 4),
        "hits_mean": round(-auroc_table["tumor3_mean_metabolic_drift"]["hits_mean"], 4),
        "fps_mean": round(-auroc_table["tumor3_mean_metabolic_drift"]["fps_mean"], 4),
        "hits_minus_fps": round(-auroc_table["tumor3_mean_metabolic_drift"]["hits_minus_fps"], 4),
    }

    # Cell-line context selectivity correlation across all 5 tested drugs x 3 lines = 15 wet-lab flow cytometry points
    obs_folds = []
    pred_dlo = []
    pred_lfc = []
    for r, _ in tested:
        folds = r["wetlab_surface_fold_posthoc"]
        for c in TUMOR_LINES:
            obs_folds.append(float(folds[c]))
            pred_dlo.append(float(r["per_context"][c]["gpnmb_delta_log_odds"]))
            rlfc = r["per_context"][c]["rollout_gpnmb_lfc_mean"]
            pred_lfc.append(float(rlfc) if rlfc is not None else 0.0)

    rho_dlo, p_dlo = spearmanr(obs_folds, pred_dlo) if np.std(pred_dlo) > 1e-12 else (0.0, 1.0)
    rho_lfc, p_lfc = spearmanr(obs_folds, pred_lfc) if np.std(pred_lfc) > 1e-12 else (0.0, 1.0)

    # Untested leads ranked strictly by non-circular live score
    untested_ranked = sorted(untested, key=lambda x: x["noncircular_live_score"], reverse=True)
    return {
        "tested_5_auroc_breakdown": auroc_table,
        "context_selectivity_15pts": {
            "n_drug_line_pairs": len(obs_folds),
            "spearman_rho_log_odds_vs_wetlab_fold": round(float(rho_dlo) if np.isfinite(rho_dlo) else 0.0, 4),
            "spearman_p_log_odds": float(f"{float(p_dlo):.3e}") if np.isfinite(p_dlo) else 1.0,
            "spearman_rho_stage2_lfc_vs_wetlab_fold": round(float(rho_lfc) if np.isfinite(rho_lfc) else 0.0, 4),
            "spearman_p_stage2_lfc": float(f"{float(p_lfc):.3e}") if np.isfinite(p_lfc) else 1.0,
        },
        "untested_5_ranked_live": [
            {
                "live_rank": i + 1,
                "table_a21_rank": r["table_a21_rank"],
                "drug": r["drug"],
                "primary_target": r["primary_target"],
                "noncircular_live_score": r["noncircular_live_score"],
                "tumor3_mean_l23_conc_leace": r["tumor3_mean_l23_conc_leace"],
                "tumor3_mean_gpnmb_dlo": r["tumor3_mean_gpnmb_dlo"],
                "twi_min": r["twi_min_tumor_minus_max_healthy"],
                "healthy_lung_at2_gpnmb_dlo": r["healthy_lung_at2_gpnmb_dlo"],
            }
            for i, r in enumerate(untested_ranked)
        ],
    }


def _analyze_dose_titrations(
    pid_to_idx: dict[str, int],
    d_lo: np.ndarray,
    g2i: dict[str, int],
) -> dict[str, Any]:
    gpnmb_i = g2i["GPNMB"]
    out: dict[str, Any] = {}
    for comp in TABLE_A21_COMPOUNDS:
        if len(comp["titration_doses_um"]) <= 1:
            continue
        drug = comp["drug"]
        rows = []
        for dose in comp["titration_doses_um"]:
            by_line = {}
            for c in TUMOR_LINES:
                if abs(dose - comp["conc_um"]) < 1e-6:
                    pid = f"a21_drug__{drug}__{c}"
                else:
                    pid = f"dose__{drug}_{dose:g}uM__{c}"
                idx = pid_to_idx[pid]
                by_line[c] = {
                    "gpnmb_dlo": round(float(d_lo[idx, gpnmb_i]), 4),
                    "cytolysis_dlo": round(_cytolysis_score(d_lo[idx], g2i), 4),
                }
            mean_g = float(np.mean([by_line[c]["gpnmb_dlo"] for c in TUMOR_LINES]))
            rows.append({"conc_um": float(dose), "tumor3_mean_gpnmb_dlo": round(mean_g, 4), "per_line": by_line})
        doses = [r["conc_um"] for r in rows]
        means = [r["tumor3_mean_gpnmb_dlo"] for r in rows]
        rho, pval = spearmanr(doses, means)
        out[drug] = {
            "doses": rows,
            "dose_response_spearman_rho": round(float(rho) if np.isfinite(rho) else 0.0, 4),
            "dose_response_p": float(f"{float(pval):.3e}") if np.isfinite(pval) else 1.0,
        }
    return out


def _analyze_tpc1_combos_and_epistasis(
    pid_to_idx: dict[str, int],
    dh_l23_clean: np.ndarray,
    dh_l41_raw: np.ndarray,
    d_lo: np.ndarray,
    rollouts: dict[str, Any],
    g2i: dict[str, int],
    w1_embed_2d_basis: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate Move 2B: TPC-1 single agents vs combinations, 2D Antigen/Cytolysis rotation & Shai epistasis."""
    gpnmb_i = g2i["GPNMB"]

    # Map every perturbation name -> prompt_id template
    def _pid(name: str, ctx: str) -> str:
        if name in ("NVP-BHG712", "GS-9973", "Marimastat", "DMH-1"):
            return f"a21_drug__{name}__{ctx}"
        if name in ("Navitoclax", "A-1331852", "Birinapant", "IFNG"):
            return f"tpc1_single__{name}__{ctx}"
        if name.startswith("KD_EPHA2+KD_"):
            g = name.split("KD_")[-1]
            return f"tpc1_dual_kd__EPHA2+{g}__{ctx}"
        if name == "KD_EPHA2":
            return f"a21_kd__EPHA2__{ctx}"
        if name.startswith("KD_"):
            g = name[3:]
            return f"tpc1_gkd__{g}__{ctx}"
        return f"tpc1_combo__{name}__{ctx}"

    # Build orthonormal 2D (Antigen, Cytolysis) readout in 19,881-gene space
    v_ant = np.zeros(d_lo.shape[1], dtype=np.float64)
    for g in GPNMB_ANTIGEN_AXIS:
        if g in g2i:
            v_ant[g2i[g]] = 1.0
    v_ant[gpnmb_i] = 2.0  # anchor GPNMB strongly while preserving module
    v_ant /= np.linalg.norm(v_ant)

    v_cyt_raw = np.zeros(d_lo.shape[1], dtype=np.float64)
    for g in CART_PRO_CYTOLYSIS:
        if g in g2i:
            v_cyt_raw[g2i[g]] = 1.0 / len(CART_PRO_CYTOLYSIS)
    for g in CART_ANTI_APOPTOSIS:
        if g in g2i:
            v_cyt_raw[g2i[g]] = -1.0 / len(CART_ANTI_APOPTOSIS)
    # Gram-Schmidt orthogonalize cytolysis axis strictly against antigen axis
    v_cyt = v_cyt_raw - float(np.dot(v_cyt_raw, v_ant)) * v_ant
    v_cyt /= np.linalg.norm(v_cyt)
    orth_residual = abs(float(np.dot(v_ant, v_cyt)))

    # Project single agents and combinations across TPC-1, B-CPAP, Healthy_Lung_AT2, Healthy_Thyrocyte
    drug_combos = [
        ("NVP-BHG712+Navitoclax", "TPC1-H1a", "NVP-BHG712", "Navitoclax"),
        ("NVP-BHG712+A-1331852", "TPC1-H1b", "NVP-BHG712", "A-1331852"),
        ("NVP-BHG712+Birinapant", "TPC1-H2", "NVP-BHG712", "Birinapant"),
        ("NVP-BHG712+IFNG", "TPC1-H3", "NVP-BHG712", "IFNG"),
        ("GS-9973+A-1331852", "GS9973-H1b", "GS-9973", "A-1331852"),
        ("GS-9973+IFNG", "GS9973-H3", "GS-9973", "IFNG"),
    ]
    genetic_combos = [
        ("KD_EPHA2+KD_BCL2L1", "GEN-H1", "KD_EPHA2", "KD_BCL2L1"),
        ("KD_EPHA2+KD_XIAP", "GEN-H2a", "KD_EPHA2", "KD_XIAP"),
        ("KD_EPHA2+KD_BIRC2", "GEN-H2b", "KD_EPHA2", "KD_BIRC2"),
    ]

    def _summarize_state(name: str, ctx: str) -> dict[str, Any]:
        pid = _pid(name, ctx)
        idx = pid_to_idx[pid]
        gpn = float(d_lo[idx, gpnmb_i])
        ant_proj = float(np.dot(d_lo[idx], v_ant))
        cyt_proj = float(np.dot(d_lo[idx], v_cyt))
        cyt_raw = _cytolysis_score(d_lo[idx], g2i)
        bcl2l1_dlo = float(d_lo[idx, g2i["BCL2L1"]]) if "BCL2L1" in g2i else 0.0
        fas_dlo = float(d_lo[idx, g2i["FAS"]]) if "FAS" in g2i else 0.0
        icam1_dlo = float(d_lo[idx, g2i["ICAM1"]]) if "ICAM1" in g2i else 0.0
        casp8_dlo = float(d_lo[idx, g2i["CASP8"]]) if "CASP8" in g2i else 0.0
        rinfo = rollouts.get(pid)
        return {
            "prompt_id": pid,
            "gpnmb_dlo": round(gpn, 4),
            "antigen_proj": round(ant_proj, 4),
            "cytolysis_proj": round(cyt_proj, 4),
            "cytolysis_axis_dlo": round(cyt_raw, 4),
            "upper_right_sensitized": bool(gpn > 0.0 and cyt_raw > 0.0),
            "key_genes_dlo": {
                "GPNMB": round(gpn, 4),
                "BCL2L1": round(bcl2l1_dlo, 4),
                "FAS": round(fas_dlo, 4),
                "ICAM1": round(icam1_dlo, 4),
                "CASP8": round(casp8_dlo, 4),
            },
            "rollout_gpnmb_lfc_mean": rinfo["gpnmb_lfc_mean"] if rinfo else None,
            "rollout_gpnmb_t_stat": rinfo["gpnmb_t_stat"] if rinfo else None,
        }

    singles_tpc1 = {
        nm: _summarize_state(nm, "TPC-1")
        for nm in ("NVP-BHG712", "GS-9973", "Navitoclax", "A-1331852", "Birinapant", "IFNG", "KD_EPHA2", "KD_BCL2L1", "KD_XIAP", "KD_BIRC2")
    }
    singles_bcpap = {
        nm: _summarize_state(nm, "B-CPAP")
        for nm in ("NVP-BHG712", "GS-9973", "Navitoclax", "A-1331852", "Birinapant", "IFNG")
    }

    def _eval_combo(cname: str, tag: str, pa: str, pb: str, contexts_eval: list[str]) -> dict[str, Any]:
        per_ctx: dict[str, Any] = {}
        for ctx in contexts_eval:
            ia = pid_to_idx[_pid(pa, ctx)]
            ib = pid_to_idx[_pid(pb, ctx)]
            iab = pid_to_idx[_pid(cname, ctx)]

            # Shai additive baseline vs actual combo in 19,881-gene log-odds and L23/L41 hidden states
            add_lo = d_lo[ia] + d_lo[ib]
            epi_lo = d_lo[iab] - add_lo
            add_l23 = dh_l23_clean[ia] + dh_l23_clean[ib]
            epi_l23 = dh_l23_clean[iab] - add_l23
            add_l41 = dh_l41_raw[ia] + dh_l41_raw[ib]
            epi_l41 = dh_l41_raw[iab] - add_l41

            epi_norm_ratio_lo = float(np.linalg.norm(epi_lo) / max(np.linalg.norm(add_lo), 1e-12))
            epi_norm_ratio_l23 = float(np.linalg.norm(epi_l23) / max(np.linalg.norm(add_l23), 1e-12))
            epi_norm_ratio_l41 = float(np.linalg.norm(epi_l41) / max(np.linalg.norm(add_l41), 1e-12))
            cos_combo_vs_add_l23 = _cos(dh_l23_clean[iab], add_l23)
            cos_combo_vs_add_lo = _cos(d_lo[iab], add_lo)

            st_ab = _summarize_state(cname, ctx)
            st_a = _summarize_state(pa, ctx)
            st_b = _summarize_state(pb, ctx)
            epi_gpnmb = float(epi_lo[gpnmb_i])
            epi_cyto = _cytolysis_score(epi_lo, g2i)
            # Rotation angle in 2D (GPNMB, Cytolysis) plane from single A -> combo AB
            ang_a = math.degrees(math.atan2(st_a["cytolysis_axis_dlo"], st_a["gpnmb_dlo"]))
            ang_ab = math.degrees(math.atan2(st_ab["cytolysis_axis_dlo"], st_ab["gpnmb_dlo"]))

            per_ctx[ctx] = {
                "combo_state": st_ab,
                "single_a_state": st_a,
                "single_b_state": st_b,
                "epistasis": {
                    "norm_ratio_19881deg": round(epi_norm_ratio_lo, 4),
                    "norm_ratio_l23_leace": round(epi_norm_ratio_l23, 4),
                    "norm_ratio_l41": round(epi_norm_ratio_l41, 4),
                    "cos_actual_vs_additive_l23": round(cos_combo_vs_add_l23, 4),
                    "cos_actual_vs_additive_deg": round(cos_combo_vs_add_lo, 4),
                    "gpnmb_epistasis_dlo": round(epi_gpnmb, 4),
                    "cytolysis_epistasis_dlo": round(epi_cyto, 4),
                    "angle_single_a_deg": round(ang_a, 2),
                    "angle_combo_deg": round(ang_ab, 2),
                },
            }

        row: dict[str, Any] = {
            "combo": cname,
            "hypothesis": tag,
            "part_a": pa,
            "part_b": pb,
            "per_context": per_ctx,
        }
        if "TPC-1" in per_ctx and "Healthy_Lung_AT2" in per_ctx and "Healthy_Thyrocyte" in per_ctx:
            tpc_g = per_ctx["TPC-1"]["combo_state"]["gpnmb_dlo"]
            tpc_c = per_ctx["TPC-1"]["combo_state"]["cytolysis_axis_dlo"]
            bcp_g = per_ctx["B-CPAP"]["combo_state"]["gpnmb_dlo"]
            at2_g = per_ctx["Healthy_Lung_AT2"]["combo_state"]["gpnmb_dlo"]
            at2_c = per_ctx["Healthy_Lung_AT2"]["combo_state"]["cytolysis_axis_dlo"]
            thy_g = per_ctx["Healthy_Thyrocyte"]["combo_state"]["gpnmb_dlo"]
            thy_c = per_ctx["Healthy_Thyrocyte"]["combo_state"]["cytolysis_axis_dlo"]
            max_h_g = max(at2_g, thy_g)
            twi = min(tpc_g, bcp_g) - max_h_g
            iatrogenic_flag = bool((at2_g > 0.0 and at2_c > 0.0) or (thy_g > 0.0 and thy_c > 0.0))
            row["tpc1_summary"] = {
                "tpc1_gpnmb_dlo": tpc_g,
                "tpc1_cytolysis_dlo": tpc_c,
                "tpc1_upper_right_sensitized": bool(tpc_g > 0.0 and tpc_c > 0.0),
                "twi_tpc1_bcpap_minus_max_healthy": round(float(twi), 4),
                "healthy_lung_at2_gpnmb_dlo": at2_g,
                "healthy_lung_at2_cytolysis_dlo": at2_c,
                "healthy_thyrocyte_gpnmb_dlo": thy_g,
                "healthy_thyrocyte_cytolysis_dlo": thy_c,
                "iatrogenic_off_tumor_backfire_flag": iatrogenic_flag,
            }
        return row

    drug_combo_rows = [
        _eval_combo(cn, tg, pa, pb, ["TPC-1", "B-CPAP", "Healthy_Lung_AT2", "Healthy_Thyrocyte"])
        for cn, tg, pa, pb in drug_combos
    ]
    genetic_combo_rows = [
        _eval_combo(cn, tg, pa, pb, ["TPC-1", "B-CPAP"])
        for cn, tg, pa, pb in genetic_combos
    ]

    return {
        "axis_orthogonality_residual": float(f"{orth_residual:.3e}"),
        "singles_tpc1": singles_tpc1,
        "singles_bcpap": singles_bcpap,
        "drug_combinations": drug_combo_rows,
        "genetic_dual_kds": genetic_combo_rows,
    }


def _analyze_therapeutic_window_and_shielding(
    table_a21_rows: list[dict[str, Any]],
    combo_analysis: dict[str, Any],
    pid_to_idx: dict[str, int],
    d_lo: np.ndarray,
    records: list[dict[str, Any]],
    g2i: dict[str, int],
) -> dict[str, Any]:
    """Move 2C: Full Tumor vs Healthy_Lung_AT2 / Healthy_Thyrocyte TWI & Differential Shielding Scan."""
    gpnmb_i = g2i["GPNMB"]

    # Collect every perturbation evaluated across at least B-CPAP, TPC-1, Healthy_Lung_AT2, Healthy_Thyrocyte
    by_pert: dict[str, dict[str, int]] = {}
    for r in records:
        if r["group"] == "vehicle":
            continue
        by_pert.setdefault(r["perturbation_name"], {})[r["context"]] = int(r["index"])

    twi_rows: list[dict[str, Any]] = []
    shielding_candidates: list[dict[str, Any]] = []
    for pname, cmap in sorted(by_pert.items()):
        if not ("Healthy_Lung_AT2" in cmap and "Healthy_Thyrocyte" in cmap):
            continue
        tumor_present = [c for c in TUMOR_LINES if c in cmap]
        if not tumor_present:
            continue
        t_vals = {c: float(d_lo[cmap[c], gpnmb_i]) for c in tumor_present}
        at2_g = float(d_lo[cmap["Healthy_Lung_AT2"], gpnmb_i])
        thy_g = float(d_lo[cmap["Healthy_Thyrocyte"], gpnmb_i])
        at2_c = _cytolysis_score(d_lo[cmap["Healthy_Lung_AT2"]], g2i)
        thy_c = _cytolysis_score(d_lo[cmap["Healthy_Thyrocyte"]], g2i)
        t_c_mean = float(np.mean([_cytolysis_score(d_lo[cmap[c]], g2i) for c in tumor_present]))

        min_t = float(min(t_vals.values()))
        mean_t = float(np.mean(list(t_vals.values())))
        max_h = float(max(at2_g, thy_g))
        twi_min = min_t - max_h
        twi_mean = mean_t - max_h
        backfire_lung = bool(at2_g > 0.0 and at2_c > 0.0)
        backfire_thy = bool(thy_g > 0.0 and thy_c > 0.0)

        entry = {
            "perturbation": pname,
            "n_tumor_lines": len(tumor_present),
            "tumor_min_gpnmb_dlo": round(min_t, 4),
            "tumor_mean_gpnmb_dlo": round(mean_t, 4),
            "tumor_mean_cytolysis_dlo": round(t_c_mean, 4),
            "healthy_lung_at2_gpnmb_dlo": round(at2_g, 4),
            "healthy_thyrocyte_gpnmb_dlo": round(thy_g, 4),
            "healthy_lung_at2_cytolysis_dlo": round(at2_c, 4),
            "healthy_thyrocyte_cytolysis_dlo": round(thy_c, 4),
            "twi_min": round(twi_min, 4),
            "twi_mean": round(twi_mean, 4),
            "iatrogenic_lung_backfire": backfire_lung,
            "iatrogenic_thyroid_backfire": backfire_thy,
            "differential_lung_shielding": bool(at2_g < 0.0 and mean_t > at2_g),
        }
        twi_rows.append(entry)
        if at2_g < 0.0 and mean_t > 0.0:
            shielding_candidates.append(entry)

    twi_rows.sort(key=lambda x: x["twi_min"], reverse=True)
    shielding_candidates.sort(key=lambda x: x["twi_mean"], reverse=True)

    return {
        "n_perturbations_screened": len(twi_rows),
        "ranked_by_twi_min": twi_rows,
        "differential_antigen_shielding_hits": shielding_candidates,
        "n_iatrogenic_lung_backfire": sum(1 for r in twi_rows if r["iatrogenic_lung_backfire"]),
        "n_iatrogenic_thyroid_backfire": sum(1 for r in twi_rows if r["iatrogenic_thyroid_backfire"]),
    }


def _analyze_context_bilinear_operator(
    *,
    h_last_l23: np.ndarray,
    dh_l23_raw: np.ndarray,
    dh_l23_clean: np.ndarray,
    log_odds_raw: np.ndarray,
    d_lo: np.ndarray,
    records: list[dict[str, Any]],
    pid_to_idx: dict[str, int],
    g2i: dict[str, int],
) -> dict[str, Any]:
    """Move 2D: Context-Dependent Bilinear Operator Audit (M_ctx across Cell x Perturbation).

    Directly mirrors Wang et al. Eq. M.2 additive-plus-interaction decomposition and tests
    why context-free perturbation rules fail when intervention outcomes depend on baseline
    cell state (B-CPAP vs. IHH-4/TPC-1, TPC-1 survival shield, and Tumor vs. Healthy Lung AT2).
    """
    gpnmb_i = g2i["GPNMB"]

    # Map perturbation_name -> {context: record_index} excluding vehicles
    by_pert: dict[str, dict[str, int]] = {}
    for r in records:
        if r["group"] == "vehicle":
            continue
        by_pert.setdefault(r["perturbation_name"], {})[r["context"]] = int(r["index"])

    # 1) Complete 6-context rectangular panel (ALL_CONTEXTS = 6 x P6 perturbations)
    ctxs6 = list(ALL_CONTEXTS)
    perts6 = sorted(p for p, cmap in by_pert.items() if all(c in cmap for c in ctxs6))
    n_c6, n_p6 = len(ctxs6), len(perts6)

    # Assemble tensors: (6, P6, D)
    H_clean_t = np.zeros((n_c6, n_p6, dh_l23_clean.shape[1]), dtype=np.float64)
    H_raw_t = np.zeros((n_c6, n_p6, dh_l23_raw.shape[1]), dtype=np.float64)
    LO_t = np.zeros((n_c6, n_p6, d_lo.shape[1]), dtype=np.float64)
    G_mat = np.zeros((n_c6, n_p6), dtype=np.float64)  # GPNMB delta log-odds
    Y_mat = np.zeros((n_c6, n_p6), dtype=np.float64)  # CAR-T cytolysis delta log-odds

    for ci, c in enumerate(ctxs6):
        for pi, p in enumerate(perts6):
            idx = by_pert[p][c]
            H_clean_t[ci, pi] = dh_l23_clean[idx]
            H_raw_t[ci, pi] = dh_l23_raw[idx]
            LO_t[ci, pi] = d_lo[idx]
            G_mat[ci, pi] = float(d_lo[idx, gpnmb_i])
            Y_mat[ci, pi] = _cytolysis_score(d_lo[idx], g2i)

    def _anova_and_svd(T: np.ndarray) -> dict[str, Any]:
        """Exact two-way Eq. M.2 decomposition T(c,p) = mu + mu_c + mu_p + delta_ctx(c,p)."""
        grand = T.mean(axis=(0, 1), keepdims=True)
        mu_c = T.mean(axis=1, keepdims=True) - grand
        mu_p = T.mean(axis=0, keepdims=True) - grand
        delta_ctx = T - grand - mu_c - mu_p

        tot_ss = max(float(np.sum((T - grand) ** 2)), 1e-18)
        cell_ss = float(np.sum(np.broadcast_to(mu_c, T.shape) ** 2))
        pert_ss = float(np.sum(np.broadcast_to(mu_p, T.shape) ** 2))
        int_ss = float(np.sum(delta_ctx ** 2))
        decomp_err = abs((cell_ss + pert_ss + int_ss) / tot_ss - 1.0)

        # Exact singular values of mode-1 context unfolding delta_ctx via (C x C) Gram matrix
        C_n = T.shape[0]
        M_flat = delta_ctx.reshape(C_n, -1)
        gram = M_flat @ M_flat.T
        evals = np.clip(np.linalg.eigvalsh(gram)[::-1], 0.0, None)
        # Drop the guaranteed zero mode (row sum = 0 across contexts -> rank <= C - 1)
        svals = np.sqrt(evals[: max(C_n - 1, 1)])
        e_tot = max(float(np.sum(svals ** 2)), 1e-18)
        top1_f = float((svals[0] ** 2) / e_tot) if len(svals) >= 1 else 0.0
        top2_f = float(np.sum(svals[:2] ** 2) / e_tot) if len(svals) >= 2 else top1_f
        return {
            "shape": list(T.shape),
            "var_cell_main_frac": round(cell_ss / tot_ss, 4),
            "var_pert_main_frac": round(pert_ss / tot_ss, 4),
            "var_interaction_ctx_frac": round(int_ss / tot_ss, 4),
            "anova_sum_err": float(f"{decomp_err:.3e}"),
            "interaction_singular_values": [round(float(x), 4) for x in svals],
            "interaction_effective_rank": round(_eff_rank(svals), 4),
            "interaction_top1_energy_frac": round(top1_f, 4),
            "interaction_top2_energy_frac": round(top2_f, 4),
        }

    decomp_l23_clean = _anova_and_svd(H_clean_t)
    decomp_l23_raw = _anova_and_svd(H_raw_t)
    decomp_lo_19881 = _anova_and_svd(LO_t)
    decomp_gpnmb = _anova_and_svd(G_mat[:, :, None])
    decomp_cyto = _anova_and_svd(Y_mat[:, :, None])

    # 2) Also decompose the 4-context panel including TPC-1 drug combinations (B-CPAP, TPC-1, Healthy_Lung_AT2, Healthy_Thyrocyte)
    ctxs4 = ["B-CPAP", "TPC-1", "Healthy_Lung_AT2", "Healthy_Thyrocyte"]
    perts4 = sorted(p for p, cmap in by_pert.items() if all(c in cmap for c in ctxs4))
    G_mat4 = np.zeros((4, len(perts4)), dtype=np.float64)
    Y_mat4 = np.zeros((4, len(perts4)), dtype=np.float64)
    for ci, c in enumerate(ctxs4):
        for pi, p in enumerate(perts4):
            idx = by_pert[p][c]
            G_mat4[ci, pi] = float(d_lo[idx, gpnmb_i])
            Y_mat4[ci, pi] = _cytolysis_score(d_lo[idx], g2i)
    decomp_4ctx_gpnmb = _anova_and_svd(G_mat4[:, :, None])
    decomp_4ctx_cyto = _anova_and_svd(Y_mat4[:, :, None])

    # 3) Leave-One-Cell-Out (LOCO) Context-Free Additive vs. Context-Conditioned Bilinear Operator M_ctx
    # Strictly unsupervised baseline cell features extracted ONLY from the DMSO vehicle prompt!
    veh_l23 = np.stack([h_last_l23[pid_to_idx[f"veh_dmso__{c}"]].astype(np.float64) for c in ctxs6], axis=0)  # (6, 2560)
    veh_bio2 = np.array(
        [
            [
                float(log_odds_raw[pid_to_idx[f"veh_dmso__{c}"], gpnmb_i]),
                _cytolysis_score(log_odds_raw[pid_to_idx[f"veh_dmso__{c}"]].astype(np.float64), g2i),
            ]
            for c in ctxs6
        ],
        dtype=np.float64,
    )  # (6, 2)

    def _loco_eval(M_obs: np.ndarray) -> dict[str, Any]:
        pred_free = np.zeros_like(M_obs)
        pred_bilin_l23 = np.zeros_like(M_obs)
        pred_bilin_bio = np.zeros_like(M_obs)
        for ci in range(n_c6):
            tr = [j for j in range(n_c6) if j != ci]
            Y_tr = M_obs[tr]  # (5, P)
            mu_p = Y_tr.mean(axis=0)  # context-free perturbation main effect
            pred_free[ci] = mu_p
            R_tr = Y_tr - mu_p[None, :]  # (5, P) context residual

            # Bilinear M_ctx from baseline L23 vehicle representation (top-2 PCs fit strictly on 5 training cells)
            V_tr = veh_l23[tr]
            v_mu = V_tr.mean(axis=0, keepdims=True)
            Vc = V_tr - v_mu
            _, _, Vt = np.linalg.svd(Vc, full_matrices=False)
            B_tr = Vc @ Vt[:2].T  # (5, 2)
            b_te = (veh_l23[ci : ci + 1] - v_mu) @ Vt[:2].T  # (1, 2)
            # Ridge solve B_tr -> R_tr
            W_l23 = np.linalg.solve(B_tr.T @ B_tr + 1.0 * np.eye(2), B_tr.T @ R_tr)
            pred_bilin_l23[ci] = mu_p + (b_te @ W_l23).ravel()

            # Bilinear M_ctx from observable 2D vehicle baseline state (baseline GPNMB & Cytolysis log-odds)
            F_tr = veh_bio2[tr]
            f_mu = F_tr.mean(axis=0, keepdims=True)
            f_sd = np.clip(F_tr.std(axis=0, keepdims=True), 1e-6, None)
            Fn_tr = (F_tr - f_mu) / f_sd
            fn_te = (veh_bio2[ci : ci + 1] - f_mu) / f_sd
            W_bio = np.linalg.solve(Fn_tr.T @ Fn_tr + 1.0 * np.eye(2), Fn_tr.T @ R_tr)
            pred_bilin_bio[ci] = mu_p + (fn_te @ W_bio).ravel()

        def _metrics(pred: np.ndarray) -> dict[str, Any]:
            ss_res = float(np.sum((M_obs - pred) ** 2))
            ss_tot = max(float(np.sum((M_obs - M_obs.mean()) ** 2)), 1e-18)
            r2 = 1.0 - ss_res / ss_tot
            r_p = _pearson(M_obs.ravel(), pred.ravel())
            nz = np.abs(M_obs.ravel()) > 1e-6
            sign_acc = float(np.mean(np.sign(M_obs.ravel()[nz]) == np.sign(pred.ravel()[nz]))) if np.any(nz) else 0.5
            # Per-context correlation across perturbations
            per_ctx_r = {ctxs6[ci]: round(_pearson(M_obs[ci], pred[ci]), 4) for ci in range(n_c6)}
            return {
                "loco_r2": round(r2, 4),
                "loco_pearson_r": round(r_p, 4),
                "loco_sign_concordance": round(sign_acc, 4),
                "per_context_r": per_ctx_r,
            }

        m_free = _metrics(pred_free)
        m_l23 = _metrics(pred_bilin_l23)
        m_bio = _metrics(pred_bilin_bio)
        return {
            "context_free_additive": m_free,
            "bilinear_mctx_l23_vehicle": m_l23,
            "bilinear_mctx_baseline_state": m_bio,
            "delta_r2_l23_over_free": round(m_l23["loco_r2"] - m_free["loco_r2"], 4),
            "delta_r2_bio_over_free": round(m_bio["loco_r2"] - m_free["loco_r2"], 4),
            "delta_sign_l23_over_free": round(m_l23["loco_sign_concordance"] - m_free["loco_sign_concordance"], 4),
        }

    loco_gpnmb = _loco_eval(G_mat)
    loco_cyto = _loco_eval(Y_mat)

    # 4) Explicit Context-Dependent Sign & Magnitude Flips Catalog
    sign_flips_gpnmb: list[dict[str, Any]] = []
    sign_flips_cyto: list[dict[str, Any]] = []
    a21_names = {c["drug"] for c in TABLE_A21_COMPOUNDS}
    bcp_i, ihh_i, tpc_i = ctxs6.index("B-CPAP"), ctxs6.index("IHH-4"), ctxs6.index("TPC-1")
    at2_i, thy_i = ctxs6.index("Healthy_Lung_AT2"), ctxs6.index("Healthy_Thyrocyte")

    for pi, p in enumerate(perts6):
        g_row = G_mat[:, pi]
        y_row = Y_mat[:, pi]
        g_flip = bool(np.min(g_row) < 0.0 < np.max(g_row))
        y_flip = bool(np.min(y_row) < 0.0 < np.max(y_row))
        tum_mean_g = float(np.mean([g_row[bcp_i], g_row[ihh_i], g_row[tpc_i]]))
        bcp_vs_ihh_tpc = float(g_row[bcp_i] - 0.5 * (g_row[ihh_i] + g_row[tpc_i]))
        entry_g = {
            "perturbation": p,
            "is_table_a21": p in a21_names,
            "B-CPAP": round(float(g_row[bcp_i]), 4),
            "IHH-4": round(float(g_row[ihh_i]), 4),
            "TPC-1": round(float(g_row[tpc_i]), 4),
            "Healthy_Lung_AT2": round(float(g_row[at2_i]), 4),
            "Healthy_Thyrocyte": round(float(g_row[thy_i]), 4),
            "bcpap_minus_ihh4_tpc1": round(bcp_vs_ihh_tpc, 4),
            "tumor_minus_at2": round(tum_mean_g - float(g_row[at2_i]), 4),
            "range_max_minus_min": round(float(np.max(g_row) - np.min(g_row)), 4),
            "sign_flip_across_contexts": g_flip,
        }
        if g_flip or p in ("Marimastat", "DMH-1", "NVP-BHG712", "GS-9973", "Tesaglitazar", "TGX-221"):
            sign_flips_gpnmb.append(entry_g)
        if y_flip:
            sign_flips_cyto.append(
                {
                    "perturbation": p,
                    "is_table_a21": p in a21_names,
                    "B-CPAP": round(float(y_row[bcp_i]), 4),
                    "IHH-4": round(float(y_row[ihh_i]), 4),
                    "TPC-1": round(float(y_row[tpc_i]), 4),
                    "Healthy_Lung_AT2": round(float(y_row[at2_i]), 4),
                    "Healthy_Thyrocyte": round(float(y_row[thy_i]), 4),
                    "range_max_minus_min": round(float(np.max(y_row) - np.min(y_row)), 4),
                }
            )

    sign_flips_gpnmb.sort(key=lambda x: x["range_max_minus_min"], reverse=True)
    sign_flips_cyto.sort(key=lambda x: x["range_max_minus_min"], reverse=True)

    return {
        "contexts_6": ctxs6,
        "n_perturbations_6ctx": n_p6,
        "perturbations_6ctx": perts6,
        "n_perturbations_4ctx_with_combos": len(perts4),
        "eq_m2_decomposition": {
            "l23_leace_hidden_2560d": decomp_l23_clean,
            "l23_raw_hidden_2560d": decomp_l23_raw,
            "deg_log_odds_19881d": decomp_lo_19881,
            "gpnmb_scalar_6xP": decomp_gpnmb,
            "cytolysis_scalar_6xP": decomp_cyto,
            "gpnmb_4ctx_with_combos": decomp_4ctx_gpnmb,
            "cytolysis_4ctx_with_combos": decomp_4ctx_cyto,
        },
        "loco_context_free_vs_bilinear": {
            "gpnmb": loco_gpnmb,
            "cytolysis": loco_cyto,
        },
        "n_gpnmb_sign_flips_6ctx": int(sum(1 for pi in range(n_p6) if np.min(G_mat[:, pi]) < 0.0 < np.max(G_mat[:, pi]))),
        "n_cytolysis_sign_flips_6ctx": int(len(sign_flips_cyto)),
        "notable_gpnmb_context_flips": sign_flips_gpnmb,
        "notable_cytolysis_context_flips": sign_flips_cyto[:10],
    }


def run_live_gpnmb_mri(
    wave2_dir: Path = WAVE2_DIR,
    out_dir: Path = WAVE2_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full Move 2 zero-GPU live GPNMB MRI analysis from Stage A cached harvest."""
    assert "torch" not in sys.modules, "Move 2 Stage B analyzer must never import torch"
    t0 = time.perf_counter()

    w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
    w1_cache.close()
    g2i = {g: i for i, g in enumerate(canonical_genes)}
    pathways = build_curated_hgnc_pathways(canonical_genes)

    meta = read_json(wave2_dir / "move2_harvest_meta.json")
    ctx_meta = read_json(wave2_dir / "wave2_cell_contexts.json")
    arr = np.load(wave2_dir / "move2_live_harvest.npz", allow_pickle=False)
    try:
        layers = [int(x) for x in arr["layers"]]
        h_last = arr["h_last_f16"].astype(np.float32)
        log_p_plus = arr["log_p_plus_f16"].astype(np.float32)
        log_p_minus = arr["log_p_minus_f16"].astype(np.float32)
        # Use exact gene-conditional signed log-odds: log P(g | prompt, "+") - log P(g | prompt, "-").
        # This strips out the position-0 syntax ordering constant log P("+"|pos=0) - log P("-"|pos=0)
        # (which is +11..+31 identical across all 19,881 genes because CellGemma always emits '+' first).
        log_odds_raw_with_syntax = arr["log_odds_f16"].astype(np.float32)
        log_odds = (log_p_plus - log_p_minus).astype(np.float32)
        syntax_offset_std = float(np.std((log_odds_raw_with_syntax - log_odds).mean(axis=1)))
    finally:
        arr.close()

    records = meta["records"]
    rollouts = meta["rollouts"]
    l23_pos = layers.index(23)
    l41_pos = layers.index(41)

    pid_to_idx, dh_last, d_lo, d_lp, d_lm = _build_delta_maps(
        h_last, log_odds, log_p_plus, log_p_minus, records
    )
    dh_l23_raw = dh_last[:, l23_pos, :]
    dh_l41_raw = dh_last[:, l41_pos, :]

    # Non-circular live Biological Parkinson's A LEACE at L23
    dh_l23_clean, bio_leace_audit = fit_live_bio_leace(
        dh_l23_raw, d_lo, records, g2i, pathways
    )

    # Strictly zero-label Table A.21 scoring (strip wet-lab columns defensively before passing!)
    blind_compounds = [
        {k: v for k, v in c.items() if not k.startswith("wetlab_")}
        for c in TABLE_A21_COMPOUNDS
    ]
    a21_scored = compute_noncircular_table_a21_scores(
        blind_compounds,
        pid_to_idx=pid_to_idx,
        dh_l23_raw=dh_l23_raw,
        dh_l23_clean=dh_l23_clean,
        dh_l41_raw=dh_l41_raw,
        d_lo=d_lo,
        d_lp=d_lp,
        rollouts=rollouts,
        g2i=g2i,
    )
    a21_posthoc = _evaluate_table_a21_posthoc(a21_scored, TABLE_A21_COMPOUNDS)
    dose_titrations = _analyze_dose_titrations(pid_to_idx, d_lo, g2i)
    tpc1_combos = _analyze_tpc1_combos_and_epistasis(
        pid_to_idx, dh_l23_clean, dh_l41_raw, d_lo, rollouts, g2i
    )
    twi_report = _analyze_therapeutic_window_and_shielding(
        a21_scored, tpc1_combos, pid_to_idx, d_lo, records, g2i
    )
    ctx_bilinear = _analyze_context_bilinear_operator(
        h_last_l23=h_last[:, l23_pos, :],
        dh_l23_raw=dh_l23_raw,
        dh_l23_clean=dh_l23_clean,
        log_odds_raw=log_odds,
        d_lo=d_lo,
        records=records,
        pid_to_idx=pid_to_idx,
        g2i=g2i,
    )

    summary = {
        "module": "live_gpnmb_mri_move2",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "n_prompts_analyzed": len(records),
        "n_rollout_pairs": len(rollouts),
        "harvest_layers": layers,
        "log_odds_definition": "conditional_log_p_plus_minus_log_p_minus (position-0 '+' syntax constant removed)",
        "removed_position0_syntax_offset_std": round(syntax_offset_std, 4),
        "cell_contexts": ctx_meta,
        "live_bio_leace_audit": bio_leace_audit,
        "move2a_table_a21_live": {
            "compounds": a21_scored,
            "posthoc_wetlab_evaluation": a21_posthoc,
            "dose_titrations": dose_titrations,
        },
        "move2b_tpc1_combinations": tpc1_combos,
        "move2c_therapeutic_window": twi_report,
        "move2d_context_bilinear_operator": ctx_bilinear,
    }
    save_json(out_dir / "live_gpnmb_mri_summary.json", summary)
    return summary


__all__ = [
    "TUMOR_LINES",
    "HEALTHY_CONTROLS",
    "ALL_CONTEXTS",
    "fit_live_bio_leace",
    "compute_noncircular_table_a21_scores",
    "run_live_gpnmb_mri",
]
