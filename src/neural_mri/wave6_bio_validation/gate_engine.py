"""Executable Pre-Registered Wet-Lab Statistical Gate Engine (Protocols 1, 2A, 2B).

ZERO-TORCH GUARANTEE: Pure Python stdlib + NumPy + SciPy only.
Implements the exact pre-registered statistical pass & falsification gates locked in
``artifacts/wave5_publication/wetlab_assay_protocols.md`` (Manifest #17):

  - Protocol 1 (GPNMB CAR-T Pulmonary Safety Shield):
      Exact Holm-Sidak step-down adjusted Welch t-tests across NVP-BHG712 monotherapy
      and combination arms in primary human AT2 pneumocytes (MFI drop >= 30%,
      Holm-Sidak p < 0.01, AT2 viability >= 85%, |log2FC| < 0.5 on SFTPC/LAMP3,
      tumor cytolysis >= 80% of sensitizer monotherapy, and MFI(NVP) < MFI(GS-9973)
      at Holm-Sidak p < 0.01). Explicitly flags ``FALSIFIED_GS9973_HAZARD_INVERSION``
      when GS-9973 reduces AT2 GPNMB MFI more than NVP-BHG712.
  - Protocol 2A (Dark-Proteome OXPHOS Dual-Guide CRISPRi):
      Exact Dunnett many-to-one test (``scipy.stats.dunnett``) vs. pooled NT_Control_KD
      requiring BOTH independent sgRNAs to achieve >= 70% RT-qPCR knockdown AND
      (>= 20% reduction in basal or ATP-linked OCR OR >= 25% galactose/glucose fitness
      deficit at Dunnett p < 0.01), concordant with positive controls while off-pathway
      control TMEM140 stays within +/- 10%. Classifies < 15% shifts despite >= 70% KD
      as ``FALSIFIED_MANIFOLD_FALSE_POSITIVE``.
  - Protocol 2B (Endolysosomal Lysosome_Autophagy Dual-Guide CRISPRi):
      Exact Dunnett many-to-one test vs. pooled NT_Control_KD across Basal,
      Bafilomycin_A1_50nM, and Torin1_250nM conditions requiring BOTH independent sgRNAs
      (>= 70% KD) to shift LysoTracker MFI or LC3-II flux ratio by >= 25% (Dunnett p < 0.01),
      classifying < 15% shifts as ``FALSIFIED_MANIFOLD_FALSE_POSITIVE``.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import dunnett, ttest_ind


def _assert_zero_torch() -> None:
    assert "torch" not in sys.modules, "Wet-lab gate engine MUST NOT import torch"
    assert "transformers" not in sys.modules, "Wet-lab gate engine MUST NOT import transformers"


def _r4(x: float) -> float:
    return round(float(x), 4)


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() in ("NA", "NAN", "NONE", "NULL"):
        return None
    out = float(s)
    return out if math.isfinite(out) else None


def _extract_non_null(recs: Sequence[dict[str, Any]], col: str) -> tuple[np.ndarray, int]:
    """Extract all finite non-None numeric values without falsy-zero coercion."""
    vals: list[float] = []
    n_missing = 0
    for r in recs:
        v = _to_float(r.get(col))
        if v is None:
            n_missing += 1
        else:
            vals.append(v)
    return np.array(vals, dtype=np.float64), n_missing


def load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def holm_sidak_adjust(pvals: Sequence[float]) -> list[float]:
    """Exact step-down Holm-Sidak family-wise error adjustment."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(np.clip(p, 0.0, 1.0)) for p in pvals), key=lambda t: t[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        rem = m - rank
        # Use expm1/log1p for high precision when p is tiny
        p_hs = float(-math.expm1(rem * math.log1p(-min(p, 1.0 - 1e-16)))) if p < 1.0 else 1.0
        running_max = max(running_max, min(max(p_hs, 0.0), 1.0))
        adj[orig_i] = running_max
    return adj


def _welch_p(x: np.ndarray, y: np.ndarray, *, alternative: str = "less") -> float:
    if len(x) < 2 or len(y) < 2:
        return 1.0
    if float(np.std(x)) == 0.0 and float(np.std(y)) == 0.0:
        mx, my = float(np.mean(x)), float(np.mean(y))
        if alternative == "less":
            return 0.0 if mx < my else 1.0
        if alternative == "greater":
            return 0.0 if mx > my else 1.0
        return 0.0 if mx != my else 1.0
    res = ttest_ind(x, y, equal_var=False, alternative=alternative)
    p = float(res.pvalue)
    return 1.0 if not math.isfinite(p) else float(np.clip(p, 0.0, 1.0))


def _run_dunnett_map(
    control_vals: np.ndarray,
    group_map: dict[str, np.ndarray],
    *,
    alternative: str = "two-sided",
    seed: int = 42,
) -> dict[str, float]:
    """Exact deterministic scipy.stats.dunnett across named treatment groups."""
    keys = sorted(k for k, v in group_map.items() if len(v) >= 2)
    if not keys or len(control_vals) < 2:
        return {k: 1.0 for k in group_map}
    samples = [np.asarray(group_map[k], dtype=np.float64) for k in keys]
    ctrl = np.asarray(control_vals, dtype=np.float64)
    # Guard against literal zero pooled variance across all groups
    all_std = max([float(np.std(ctrl))] + [float(np.std(s)) for s in samples])
    if all_std < 1e-12:
        ctrl_m = float(np.mean(ctrl))
        out_zero: dict[str, float] = {}
        for k in keys:
            sm = float(np.mean(group_map[k]))
            if alternative == "less":
                out_zero[k] = 0.0 if sm < ctrl_m else 1.0
            elif alternative == "greater":
                out_zero[k] = 0.0 if sm > ctrl_m else 1.0
            else:
                out_zero[k] = 0.0 if abs(sm - ctrl_m) > 1e-12 else 1.0
        return out_zero
    res = dunnett(*samples, control=ctrl, alternative=alternative, rng=np.random.default_rng(seed))
    pvals = np.atleast_1d(res.pvalue)
    out = {k: float(np.clip(p, 0.0, 1.0)) if math.isfinite(float(p)) else 1.0 for k, p in zip(keys, pvals)}
    for k in group_map:
        out.setdefault(k, 1.0)
    return out


# ---------------------------------------------------------------------------
# Protocol 1: GPNMB CAR-T Pulmonary Safety Shield
# ---------------------------------------------------------------------------


def analyze_protocol1_readouts(
    rows_or_path: Sequence[dict[str, Any]] | Path,
) -> dict[str, Any]:
    """Evaluate Protocol 1 AT2 GPNMB shield, lineage safety, tumor cytolysis & GS-9973 inversion."""
    _assert_zero_torch()
    rows = load_csv_rows(rows_or_path) if isinstance(rows_or_path, Path) else list(rows_or_path)
    if not rows:
        raise ValueError("Protocol 1 readout table is empty")

    # Filter AT2 48h primary evaluation slice (fallback to all AT2 rows if no 48h column)
    at2_all = [r for r in rows if str(r.get("cell_system", "AT2")).strip().upper() in ("AT2", "HEALTHY_LUNG_AT2")]
    at2_48 = [r for r in at2_all if _to_float(r.get("timepoint_h")) in (48.0, None)]
    at2_rows = at2_48 if at2_48 else at2_all
    if not at2_rows:
        raise ValueError("No AT2 rows found in Protocol 1 readouts")

    # Optional isotype background subtraction
    iso_vals = [_to_float(r.get("gpnmb_mfi")) for r in at2_rows if "ISOTYPE" in str(r.get("arm", "")).upper()]
    iso_clean = [v for v in iso_vals if v is not None]
    isotype_bg = float(np.mean(iso_clean)) if iso_clean else 0.0

    by_arm_at2: dict[str, list[dict[str, Any]]] = {}
    for r in at2_rows:
        arm = str(r.get("arm", "")).strip()
        if not arm or "ISOTYPE" in arm.upper() or "MOAT" in arm.upper():
            continue
        by_arm_at2.setdefault(arm, []).append(r)

    dmso_key = next((k for k in by_arm_at2 if k.upper().startswith("DMSO")), None)
    if dmso_key is None:
        raise ValueError("Protocol 1 readouts missing DMSO vehicle arm")

    incomplete_reasons: list[str] = []

    dmso_raw, dmso_miss = _extract_non_null(by_arm_at2[dmso_key], "gpnmb_mfi")
    if dmso_miss > 0 or dmso_raw.size < 2:
        incomplete_reasons.append("missing_dmso_gpnmb_mfi")
    if dmso_raw.size == 0:
        raise ValueError("Protocol 1 DMSO arm has zero valid gpnmb_mfi values")
    dmso_mfi = np.maximum(0.0, dmso_raw - isotype_bg)
    dmso_mean = float(np.mean(dmso_mfi))
    if dmso_mean <= 0.0:
        raise ValueError("DMSO net GPNMB MFI must be positive")

    # Identify NVP-BHG712 arms and GS-9973 hazard control arms
    nvp_arms = sorted(k for k in by_arm_at2 if "NVP-BHG712" in k.upper())
    gs_arms = sorted(k for k in by_arm_at2 if "GS-9973" in k.upper())
    if not nvp_arms:
        raise ValueError("Protocol 1 readouts missing NVP-BHG712 arms")

    if not any("+" in arm for arm in nvp_arms):
        incomplete_reasons.append("missing_combination_arm")

    # Pool GS-9973 comparator replicates without falsy-zero coercion
    gs_parts: list[np.ndarray] = []
    for ga in gs_arms:
        ga_raw, ga_miss = _extract_non_null(by_arm_at2[ga], "gpnmb_mfi")
        if ga_miss > 0:
            incomplete_reasons.append("missing_gs9973_gpnmb_mfi")
        if ga_raw.size > 0:
            gs_parts.append(np.maximum(0.0, ga_raw - isotype_bg))
    gs_all_mfi = np.concatenate(gs_parts) if gs_parts else np.array([], dtype=np.float64)
    has_valid_gs = gs_all_mfi.size >= 2
    if not has_valid_gs:
        incomplete_reasons.append("missing_gs9973_comparator")
    gs_mean_mfi = float(np.mean(gs_all_mfi)) if gs_all_mfi.size else float("nan")
    gs_pct_drop = float(100.0 * (1.0 - gs_mean_mfi / dmso_mean)) if gs_all_mfi.size else 0.0

    # Tumor cytolysis reference keyed by (cell_system, arm) with replicate completeness
    tumor_rows = [
        r for r in rows if str(r.get("cell_system", "")).strip().upper() in ("B-CPAP", "TPC-1")
    ]
    tumor_cyto_by_cs_arm: dict[tuple[str, str], list[float]] = {}
    tumor_miss_by_cs_arm: dict[tuple[str, str], int] = {}
    for r in tumor_rows:
        cs = str(r.get("cell_system", "")).strip().upper()
        arm = str(r.get("arm", "")).strip()
        if not arm:
            continue
        cv = _to_float(r.get("tumor_cytolysis_pct"))
        if cv is not None:
            tumor_cyto_by_cs_arm.setdefault((cs, arm), []).append(cv)
        else:
            tumor_miss_by_cs_arm[(cs, arm)] = tumor_miss_by_cs_arm.get((cs, arm), 0) + 1

    all_tumor_cs = sorted({cs for (cs, _) in set(tumor_cyto_by_cs_arm) | set(tumor_miss_by_cs_arm)})

    def _eval_combo_cyto(arm_name: str) -> tuple[float | None, bool, bool]:
        """Return (min_rel_pct_across_all_tumor_lines, complete_inputs, passes_ge80)."""
        up = arm_name.upper()
        partner_tag = next((p for p in ("BIRINAPANT", "NAVITOCLAX", "A-1331852") if p in up), None)
        if partner_tag is None or not all_tumor_cs:
            return None, False, False
        rels: list[float] = []
        for cs in all_tumor_cs:
            vals = tumor_cyto_by_cs_arm.get((cs, arm_name), [])
            miss = tumor_miss_by_cs_arm.get((cs, arm_name), 0)
            if miss > 0 or len(vals) < 2:
                return None, False, False
            mono_k = next(
                (
                    a for (c2, a) in tumor_cyto_by_cs_arm
                    if c2 == cs and partner_tag in a.upper() and "+" not in a
                ),
                None,
            )
            if mono_k is None:
                return None, False, False
            ref_vals = tumor_cyto_by_cs_arm.get((cs, mono_k), [])
            ref_miss = tumor_miss_by_cs_arm.get((cs, mono_k), 0)
            if ref_miss > 0 or len(ref_vals) < 2:
                return None, False, False
            ref_mu = float(np.mean(ref_vals))
            if ref_mu <= 0.0:
                return None, False, False
            rels.append(float(100.0 * float(np.mean(vals)) / ref_mu))
        min_rel = float(min(rels))
        return min_rel, True, bool(min_rel >= 80.0)

    def _eval_mono_cyto(arm_name: str) -> tuple[float | None, bool]:
        """Optional monotherapy tumor cytolysis check when tumor rows are supplied for arm."""
        matching_cs = sorted({cs for (cs, a) in set(tumor_cyto_by_cs_arm) | set(tumor_miss_by_cs_arm) if a == arm_name})
        if not matching_cs:
            return None, True
        rels: list[float] = []
        for cs in matching_cs:
            vals = tumor_cyto_by_cs_arm.get((cs, arm_name), [])
            miss = tumor_miss_by_cs_arm.get((cs, arm_name), 0)
            if miss > 0 or len(vals) < 2:
                return None, False
            dmso_k = next((a for (c2, a) in tumor_cyto_by_cs_arm if c2 == cs and a.upper().startswith("DMSO")), None)
            if dmso_k is not None and len(tumor_cyto_by_cs_arm[(cs, dmso_k)]) >= 2 and tumor_miss_by_cs_arm.get((cs, dmso_k), 0) == 0:
                ref_mu = float(np.mean(tumor_cyto_by_cs_arm[(cs, dmso_k)]))
                rels.append(float(100.0 * float(np.mean(vals)) / ref_mu) if ref_mu > 0.0 else 0.0)
            else:
                rels.append(float(np.mean(vals)))
        min_rel = float(min(rels))
        return min_rel, bool(min_rel >= 80.0)

    # Raw Welch p-values across all NVP arms (vs DMSO and vs GS-9973)
    raw_p_dmso: list[float] = []
    raw_p_gs: list[float] = []
    arm_data: dict[str, dict[str, Any]] = {}
    arm_completeness: dict[str, dict[str, bool]] = {}

    for arm in nvp_arms:
        recs = by_arm_at2[arm]
        mfi_raw, miss_mfi = _extract_non_null(recs, "gpnmb_mfi")
        viab, miss_viab = _extract_non_null(recs, "viability_pct")
        sftpc, miss_sftpc = _extract_non_null(recs, "sftpc_log2fc")
        lamp3, miss_lamp3 = _extract_non_null(recs, "lamp3_log2fc")

        mfi_ok = (miss_mfi == 0 and mfi_raw.size >= 2)
        viab_ok = (miss_viab == 0 and viab.size == len(recs) and viab.size > 0)
        sftpc_ok = (miss_sftpc == 0 and sftpc.size == len(recs) and sftpc.size > 0)
        lamp3_ok = (miss_lamp3 == 0 and lamp3.size == len(recs) and lamp3.size > 0)

        if not mfi_ok:
            incomplete_reasons.append("missing_nvp_gpnmb_mfi")
        if not viab_ok:
            incomplete_reasons.append("missing_at2_viability")
        if not sftpc_ok:
            incomplete_reasons.append("missing_at2_sftpc_log2fc")
        if not lamp3_ok:
            incomplete_reasons.append("missing_at2_lamp3_log2fc")

        mfi = np.maximum(0.0, mfi_raw - isotype_bg)
        p_dmso = _welch_p(mfi, dmso_mfi, alternative="less") if (mfi.size >= 2 and dmso_mfi.size >= 2) else 1.0
        p_gs = _welch_p(mfi, gs_all_mfi, alternative="less") if (mfi.size >= 2 and has_valid_gs) else 1.0
        raw_p_dmso.append(p_dmso)
        raw_p_gs.append(p_gs)

        mean_mfi = float(np.mean(mfi)) if mfi.size > 0 else None
        pct_drop = float(100.0 * (1.0 - mean_mfi / dmso_mean)) if mean_mfi is not None else None
        mean_viab = float(np.mean(viab)) if viab.size > 0 else None
        mean_sftpc = float(np.mean(sftpc)) if sftpc.size > 0 else None
        mean_lamp3 = float(np.mean(lamp3)) if lamp3.size > 0 else None

        is_combo = "+" in arm
        if is_combo:
            cyto_rel_pct, combo_cyto_complete, cyto_pass = _eval_combo_cyto(arm)
            if not combo_cyto_complete:
                incomplete_reasons.append("missing_combo_tumor_cytolysis")
        else:
            cyto_rel_pct, cyto_pass = _eval_mono_cyto(arm)

        arm_completeness[arm] = {
            "mfi_ok": mfi_ok,
            "viab_ok": viab_ok,
            "sftpc_ok": sftpc_ok,
            "lamp3_ok": lamp3_ok,
        }
        arm_data[arm] = {
            "arm": arm,
            "is_combo": is_combo,
            "n_replicates": int(len(recs)),
            "mean_net_gpnmb_mfi": _r4(mean_mfi) if mean_mfi is not None else None,
            "sd_net_gpnmb_mfi": _r4(float(np.std(mfi, ddof=1))) if len(mfi) > 1 else 0.0,
            "at2_mfi_reduction_pct": _r4(pct_drop) if pct_drop is not None else None,
            "mean_viability_pct": _r4(mean_viab) if mean_viab is not None else None,
            "mean_sftpc_log2fc": _r4(mean_sftpc) if mean_sftpc is not None else None,
            "mean_lamp3_log2fc": _r4(mean_lamp3) if mean_lamp3 is not None else None,
            "tumor_cytolysis_rel_pct": _r4(cyto_rel_pct) if cyto_rel_pct is not None else None,
            "p_raw_vs_dmso": float(f"{p_dmso:.6e}"),
            "p_raw_vs_gs9973": float(f"{p_gs:.6e}"),
            "gate_tumor_cytolysis_ge80": bool(cyto_pass),
        }

    adj_p_dmso = holm_sidak_adjust(raw_p_dmso)
    adj_p_gs = holm_sidak_adjust(raw_p_gs)

    passing_mono: list[str] = []
    passing_combo: list[str] = []
    any_viab_fail = False
    hazard_inversion_arms: list[str] = []

    for arm, p_hs_d, p_hs_g in zip(nvp_arms, adj_p_dmso, adj_p_gs):
        d = arm_data[arm]
        comp = arm_completeness[arm]
        d["p_holm_sidak_vs_dmso"] = float(f"{p_hs_d:.6e}")
        d["p_holm_sidak_vs_gs9973"] = float(f"{p_hs_g:.6e}")

        g_drop = bool(
            comp["mfi_ok"]
            and d["at2_mfi_reduction_pct"] is not None
            and d["at2_mfi_reduction_pct"] >= 30.0
            and p_hs_d < 0.01
        )
        g_viab = bool(
            comp["viab_ok"]
            and d["mean_viability_pct"] is not None
            and d["mean_viability_pct"] >= 85.0
        )
        g_lin = bool(
            comp["sftpc_ok"]
            and comp["lamp3_ok"]
            and d["mean_sftpc_log2fc"] is not None
            and d["mean_lamp3_log2fc"] is not None
            and abs(d["mean_sftpc_log2fc"]) < 0.5
            and abs(d["mean_lamp3_log2fc"]) < 0.5
        )
        g_gs = bool(
            has_valid_gs
            and comp["mfi_ok"]
            and d["mean_net_gpnmb_mfi"] is not None
            and d["mean_net_gpnmb_mfi"] < gs_mean_mfi
            and p_hs_g < 0.01
        )
        g_all = bool(g_drop and g_viab and g_lin and g_gs and d["gate_tumor_cytolysis_ge80"])

        if d["mean_viability_pct"] is not None and d["mean_viability_pct"] < 75.0:
            any_viab_fail = True
        if has_valid_gs and d["mean_net_gpnmb_mfi"] is not None and gs_mean_mfi <= d["mean_net_gpnmb_mfi"]:
            hazard_inversion_arms.append(arm)

        d["gates"] = {
            "at2_mfi_drop_ge30_and_hs_p_lt001": bool(g_drop),
            "at2_viability_ge85": bool(g_viab),
            "at2_lineage_sftpc_lamp3_lt0p5": bool(g_lin),
            "beats_gs9973_hs_p_lt001": bool(g_gs),
            "tumor_cytolysis_ge80": bool(d["gate_tumor_cytolysis_ge80"]),
            "all_gates_pass": g_all,
        }
        if g_all:
            if d["is_combo"]:
                passing_combo.append(arm)
            else:
                passing_mono.append(arm)

    valid_drops = [
        float(d["at2_mfi_reduction_pct"])
        for d in arm_data.values()
        if d["at2_mfi_reduction_pct"] is not None
    ]
    max_nvp_drop = max(valid_drops) if valid_drops else float("-inf")
    gs_beats_best_nvp = bool(has_valid_gs and valid_drops and gs_pct_drop >= max_nvp_drop)
    unique_incomplete = sorted(set(incomplete_reasons))

    if gs_beats_best_nvp or (has_valid_gs and len(hazard_inversion_arms) == len(nvp_arms)):
        verdict = "FALSIFIED_GS9973_HAZARD_INVERSION"
    elif any_viab_fail or (valid_drops and max_nvp_drop < 15.0):
        verdict = "FALSIFIED_SHIELD_REJECTED"
    elif unique_incomplete:
        verdict = "INCOMPLETE_ASSAY_INPUTS"
    elif passing_mono and passing_combo:
        verdict = "PASS_PULMONARY_SHIELD_CONFIRMED"
    else:
        verdict = "INCONCLUSIVE_BORDERLINE"

    _assert_zero_torch()
    return {
        "protocol": "1_GPNMB_CART_Pulmonary_Shield",
        "zero_torch_verified": True,
        "verdict": verdict,
        "incomplete_reasons": unique_incomplete,
        "isotype_background_mfi": _r4(isotype_bg),
        "dmso_mean_net_mfi": _r4(dmso_mean),
        "gs9973_arms": gs_arms,
        "gs9973_mean_net_mfi": _r4(gs_mean_mfi) if math.isfinite(gs_mean_mfi) else None,
        "gs9973_mfi_reduction_pct": _r4(gs_pct_drop),
        "gs9973_hazard_inversion_detected": bool(gs_beats_best_nvp or len(hazard_inversion_arms) > 0),
        "n_nvp_arms_evaluated": len(nvp_arms),
        "passing_mono_arms": passing_mono,
        "passing_combo_arms": passing_combo,
        "arm_results": [arm_data[a] for a in nvp_arms],
    }


# ---------------------------------------------------------------------------
# Protocol 2A: Dark-Proteome OXPHOS Dual-Guide CRISPRi
# ---------------------------------------------------------------------------


def analyze_protocol2a_readouts(
    rows_or_path: Sequence[dict[str, Any]] | Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Protocol 2A dual-guide OXPHOS CRISPRi via exact Dunnett tests & 2-sgRNA concordance."""
    _assert_zero_torch()
    rows = load_csv_rows(rows_or_path) if isinstance(rows_or_path, Path) else list(rows_or_path)
    if not rows:
        raise ValueError("Protocol 2A readout table is empty")

    nt_rows = [
        r for r in rows
        if str(r.get("gene", "")).strip().upper().startswith("NT_CONTROL")
        or str(r.get("role", "")).strip().lower() == "negative_ctrl"
    ]
    if len(nt_rows) < 2:
        raise ValueError("Protocol 2A requires >= 2 NT_Control_KD replicate rows")

    by_sg: dict[str, list[dict[str, Any]]] = {}
    sg_to_gene: dict[str, str] = {}
    sg_to_role: dict[str, str] = {}
    for r in rows:
        g = str(r.get("gene", "")).strip().upper()
        sg = str(r.get("sgrna_id", "")).strip()
        role = str(r.get("role", "")).strip().lower()
        if not g or not sg or g.startswith("NT_CONTROL") or role == "negative_ctrl" or "BACKGROUND" in g:
            continue
        by_sg.setdefault(sg, []).append(r)
        sg_to_gene[sg] = g
        sg_to_role[sg] = role or "dark_nomination"

    def _extract_col(recs: list[dict[str, Any]], col: str) -> np.ndarray:
        vals = [_to_float(r.get(col)) for r in recs]
        return np.array([v for v in vals if v is not None], dtype=np.float64)

    metrics = ("basal_ocr", "atp_linked_ocr", "gal_glu_fitness_ratio", "tmre_mfi")
    nt_means: dict[str, float] = {}
    dunnett_less: dict[str, dict[str, float]] = {}
    dunnett_two: dict[str, dict[str, float]] = {}

    for col in metrics:
        ctrl_v = _extract_col(nt_rows, col)
        if ctrl_v.size < 2:
            nt_means[col] = float("nan")
            dunnett_less[col] = {sg: 1.0 for sg in by_sg}
            dunnett_two[col] = {sg: 1.0 for sg in by_sg}
            continue
        nt_means[col] = float(np.mean(ctrl_v))
        gmap = {sg: _extract_col(recs, col) for sg, recs in by_sg.items()}
        gmap_valid = {sg: v for sg, v in gmap.items() if v.size >= 2}
        dunnett_less[col] = _run_dunnett_map(ctrl_v, gmap_valid, alternative="less", seed=seed)
        dunnett_two[col] = _run_dunnett_map(ctrl_v, gmap_valid, alternative="two-sided", seed=seed)

    # Evaluate each sgRNA
    sg_results: dict[str, dict[str, Any]] = {}
    by_gene_sgs: dict[str, list[str]] = {}
    for sg in sorted(by_sg):
        recs = by_sg[sg]
        g = sg_to_gene[sg]
        by_gene_sgs.setdefault(g, []).append(sg)
        kd_vals, kd_miss = _extract_non_null(recs, "kd_efficiency_pct")
        kd_complete = (kd_miss == 0 and kd_vals.size == len(recs) and kd_vals.size > 0)
        kd_mean = float(np.mean(kd_vals)) if kd_vals.size else 0.0
        kd_pass = bool(kd_complete and kd_mean >= 70.0)

        def _drop_pct(col: str) -> tuple[float | None, bool]:
            arr, miss = _extract_non_null(recs, col)
            mu0 = nt_means[col]
            if miss > 0 or arr.size < 2 or not math.isfinite(mu0) or abs(mu0) < 1e-12:
                return None, False
            return float(100.0 * (1.0 - float(np.mean(arr)) / mu0)), True

        basal_drop, basal_ok = _drop_pct("basal_ocr")
        atp_drop, atp_ok = _drop_pct("atp_linked_ocr")
        gal_drop, gal_ok = _drop_pct("gal_glu_fitness_ratio")
        tmre_drop, tmre_ok = _drop_pct("tmre_mfi")

        p_basal = dunnett_less["basal_ocr"].get(sg, 1.0)
        p_atp = dunnett_less["atp_linked_ocr"].get(sg, 1.0)
        p_gal = dunnett_less["gal_glu_fitness_ratio"].get(sg, 1.0)
        p_tmre = dunnett_less["tmre_mfi"].get(sg, 1.0)

        ocr_pass = (basal_ok and basal_drop is not None and basal_drop >= 20.0 and p_basal < 0.01) or (
            atp_ok and atp_drop is not None and atp_drop >= 20.0 and p_atp < 0.01
        )
        gal_pass = bool(gal_ok and gal_drop is not None and gal_drop >= 25.0 and p_gal < 0.01)
        primary_measured = bool(basal_ok and atp_ok and gal_ok)
        all_offpathway_measured = bool(basal_ok and atp_ok and gal_ok)
        measured_drops = [
            abs(v) for v in (basal_drop, atp_drop, gal_drop, tmre_drop) if v is not None
        ]
        max_abs_shift = max(measured_drops) if measured_drops else None

        sg_results[sg] = {
            "sgrna_id": sg,
            "gene": g,
            "role": sg_to_role[sg],
            "n_replicates": int(len(recs)),
            "kd_efficiency_pct": _r4(kd_mean) if kd_vals.size else None,
            "kd_pass_ge70": kd_pass,
            "has_measured_outcomes": primary_measured,
            "basal_ocr_drop_pct": _r4(basal_drop) if basal_drop is not None else None,
            "atp_ocr_drop_pct": _r4(atp_drop) if atp_drop is not None else None,
            "gal_glu_drop_pct": _r4(gal_drop) if gal_drop is not None else None,
            "tmre_drop_pct": _r4(tmre_drop) if tmre_drop is not None else None,
            "dunnett_p_basal_ocr": float(f"{p_basal:.6e}"),
            "dunnett_p_atp_ocr": float(f"{p_atp:.6e}"),
            "dunnett_p_gal_glu": float(f"{p_gal:.6e}"),
            "dunnett_p_tmre": float(f"{p_tmre:.6e}"),
            "guide_passes_oxphos_gate": bool(kd_pass and (ocr_pass or gal_pass)),
            "guide_max_abs_shift_pct": _r4(max_abs_shift) if max_abs_shift is not None else None,
            "guide_within_10pct_offpathway": bool(
                all_offpathway_measured
                and basal_drop is not None
                and atp_drop is not None
                and gal_drop is not None
                and abs(basal_drop) <= 10.0
                and abs(atp_drop) <= 10.0
                and abs(gal_drop) <= 10.0
            ),
        }

    # Gene-level dual-guide verdicts & QC checks
    gene_verdicts: list[dict[str, Any]] = []
    pos_ctrl_results: list[dict[str, Any]] = []
    off_pathway_ok = True
    off_pathway_genes: list[str] = []

    for g in sorted(by_gene_sgs):
        sgs = by_gene_sgs[g]
        g_rows = [sg_results[sg] for sg in sgs]
        role = g_rows[0]["role"]
        n_kd_ok = sum(1 for r in g_rows if r["kd_pass_ge70"])
        n_pass = sum(1 for r in g_rows if r["guide_passes_oxphos_gate"])
        valid_shifts = [r["guide_max_abs_shift_pct"] for r in g_rows if r["guide_max_abs_shift_pct"] is not None]
        max_shift_any = max(valid_shifts) if len(valid_shifts) == len(g_rows) else None
        all_kd_ok = len(g_rows) >= 2 and n_kd_ok == len(g_rows)
        all_meas_ok = len(g_rows) >= 2 and all(r["has_measured_outcomes"] for r in g_rows)

        if role == "off_pathway_ctrl" or g == "TMEM140":
            within10 = all(r["guide_within_10pct_offpathway"] for r in g_rows)
            off_this_ok = bool(all_kd_ok and within10)
            off_pathway_ok = off_pathway_ok and off_this_ok
            off_pathway_genes.append(g)
            verdict = "PASS_OFF_PATHWAY_SPECIFICITY" if off_this_ok else "QC_FAIL_OFF_PATHWAY_DRIFT"
        elif not all_kd_ok:
            verdict = "QC_FAIL_INSUFFICIENT_KNOCKDOWN"
        elif not all_meas_ok or max_shift_any is None:
            verdict = "QC_FAIL_MISSING_OUTCOME_MEASUREMENTS"
        elif n_pass == len(g_rows):
            verdict = "CONFIRMED_OXPHOS_HIT"
        elif max_shift_any < 15.0:
            verdict = "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
        else:
            verdict = "PARTIAL_OR_SINGLE_GUIDE_DISCORDANT"

        rec = {
            "gene": g,
            "role": role,
            "n_sgrnas": len(g_rows),
            "n_kd_ge70": n_kd_ok,
            "n_sgrnas_passing_gate": n_pass,
            "max_abs_shift_pct": _r4(max_shift_any) if max_shift_any is not None else None,
            "verdict": verdict,
            "guides": g_rows,
        }
        gene_verdicts.append(rec)
        if role == "positive_ctrl":
            pos_ctrl_results.append(rec)

    pos_ctrl_pass = bool(len(pos_ctrl_results) >= 1 and all(r["verdict"] == "CONFIRMED_OXPHOS_HIT" for r in pos_ctrl_results))
    if len(off_pathway_genes) == 0:
        off_pathway_ok = False
    nom_verdicts = [
        r for r in gene_verdicts if r["role"] in ("dark_nomination", "dark_boundary_spotlight")
    ]
    n_confirmed = sum(1 for r in nom_verdicts if r["verdict"] == "CONFIRMED_OXPHOS_HIT")
    n_falsified = sum(1 for r in nom_verdicts if r["verdict"] == "FALSIFIED_MANIFOLD_FALSE_POSITIVE")

    if not pos_ctrl_pass:
        assay_verdict = "QC_FAIL_POSITIVE_CONTROL"
    elif not off_pathway_ok:
        assay_verdict = "QC_FAIL_OFF_PATHWAY_SPECIFICITY"
    elif nom_verdicts and n_confirmed == len(nom_verdicts):
        assay_verdict = "PASS_ALL_NOMINATIONS_CONFIRMED"
    elif nom_verdicts and n_falsified == len(nom_verdicts):
        assay_verdict = "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
    elif n_confirmed > 0:
        assay_verdict = "PARTIAL_CONFIRMATION"
    else:
        assay_verdict = "INCONCLUSIVE_OR_QC_FAIL"

    _assert_zero_torch()
    return {
        "protocol": "2A_Dark_Proteome_OXPHOS_CRISPRi",
        "zero_torch_verified": True,
        "assay_verdict": assay_verdict,
        "positive_controls_passed": pos_ctrl_pass,
        "off_pathway_control_within_10pct": off_pathway_ok,
        "off_pathway_control_genes": off_pathway_genes,
        "nt_control_means": {k: (_r4(v) if math.isfinite(v) else None) for k, v in nt_means.items()},
        "n_dark_nominations": len(nom_verdicts),
        "n_confirmed_hits": n_confirmed,
        "n_falsified_false_positives": n_falsified,
        "gene_verdicts": gene_verdicts,
    }


# ---------------------------------------------------------------------------
# Protocol 2B: Endolysosomal (Lysosome_Autophagy) Dual-Guide CRISPRi
# ---------------------------------------------------------------------------


def analyze_protocol2b_readouts(
    rows_or_path: Sequence[dict[str, Any]] | Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Protocol 2B Lysosome_Autophagy CRISPRi via exact Dunnett tests & 2-sgRNA concordance."""
    _assert_zero_torch()
    rows = load_csv_rows(rows_or_path) if isinstance(rows_or_path, Path) else list(rows_or_path)
    if not rows:
        raise ValueError("Protocol 2B readout table is empty")

    conditions = sorted({str(r.get("condition", "Basal")).strip() for r in rows if str(r.get("condition", "")).strip()})
    if not conditions:
        conditions = ["Basal"]

    sg_cond_stats: dict[str, dict[str, Any]] = {}
    sg_to_gene: dict[str, str] = {}
    sg_to_role: dict[str, str] = {}
    sg_kd_vals: dict[str, list[float]] = {}
    sg_kd_missing: dict[str, int] = {}

    for cond in conditions:
        c_rows = [r for r in rows if str(r.get("condition", "Basal")).strip() == cond]
        nt_c = [
            r for r in c_rows
            if str(r.get("gene", "")).strip().upper().startswith("NT_CONTROL")
            or str(r.get("role", "")).strip().lower() == "negative_ctrl"
        ]
        if len(nt_c) < 2:
            continue
        by_sg_c: dict[str, list[dict[str, Any]]] = {}
        for r in c_rows:
            g = str(r.get("gene", "")).strip().upper()
            sg = str(r.get("sgrna_id", "")).strip()
            role = str(r.get("role", "")).strip().lower()
            if not g or not sg or g.startswith("NT_CONTROL") or role == "negative_ctrl" or "MOAT" in g:
                continue
            by_sg_c.setdefault(sg, []).append(r)
            sg_to_gene[sg] = g
            sg_to_role[sg] = role or "dark_nomination"
            kv = _to_float(r.get("kd_efficiency_pct"))
            if kv is not None:
                sg_kd_vals.setdefault(sg, []).append(kv)
            else:
                sg_kd_missing[sg] = sg_kd_missing.get(sg, 0) + 1

        for metric in ("lysotracker_mfi", "lc3_flux_ratio"):
            ctrl_v = np.array([v for v in (_to_float(r.get(metric)) for r in nt_c) if v is not None], dtype=np.float64)
            if ctrl_v.size < 2:
                continue
            ctrl_mu = float(np.mean(ctrl_v))
            gmap: dict[str, np.ndarray] = {}
            gmiss: dict[str, int] = {}
            for sg, recs in by_sg_c.items():
                vals_m, miss_m = _extract_non_null(recs, metric)
                gmap[sg] = vals_m
                gmiss[sg] = miss_m
            p_two = _run_dunnett_map(
                ctrl_v,
                {k: v for k, v in gmap.items() if v.size >= 2 and gmiss.get(k, 0) == 0},
                alternative="two-sided",
                seed=seed,
            )
            for sg, arr in gmap.items():
                if arr.size < 2 or gmiss.get(sg, 0) > 0 or abs(ctrl_mu) < 1e-12:
                    continue
                pct_shift = float(100.0 * (float(np.mean(arr)) - ctrl_mu) / ctrl_mu)
                sg_cond_stats.setdefault(sg, {})[f"{cond}:{metric}"] = {
                    "condition": cond,
                    "metric": metric,
                    "pct_shift_vs_nt": _r4(pct_shift),
                    "abs_pct_shift": _r4(abs(pct_shift)),
                    "dunnett_p_two_sided": float(f"{p_two.get(sg, 1.0):.6e}"),
                    "passes_ge25_p001": bool(abs(pct_shift) >= 25.0 and p_two.get(sg, 1.0) < 0.01),
                }

    basal_conds = [c for c in conditions if "BASAL" in c.upper()]
    flux_conds = [c for c in conditions if any(t in c.upper() for t in ("BAFILOMYCIN", "TORIN"))]

    by_gene_sgs: dict[str, list[str]] = {}
    sg_results: dict[str, dict[str, Any]] = {}
    for sg in sorted(sg_to_gene):
        g = sg_to_gene[sg]
        by_gene_sgs.setdefault(g, []).append(sg)
        kd_list = sg_kd_vals.get(sg, [])
        kd_complete = (len(kd_list) > 0 and sg_kd_missing.get(sg, 0) == 0)
        kd_m = float(np.mean(kd_list)) if kd_list else 0.0
        kd_pass = bool(kd_complete and kd_m >= 70.0)
        cstats = sg_cond_stats.get(sg, {})
        # Primary pass: Basal lysotracker OR Bafilomycin/Torin LC3-II flux >= 25% at Dunnett p < 0.01
        primary_hits = [
            k for k, v in cstats.items()
            if v["passes_ge25_p001"]
            and (
                (v["metric"] == "lysotracker_mfi" and "BASAL" in v["condition"].upper())
                or (v["metric"] == "lc3_flux_ratio" and any(t in v["condition"].upper() for t in ("BAFILOMYCIN", "TORIN")))
                or len(conditions) == 1
            )
        ]
        basal_ok_2b = bool(basal_conds) and all(f"{c}:lysotracker_mfi" in cstats for c in basal_conds)
        flux_ok_2b = bool(flux_conds) and all(f"{c}:lc3_flux_ratio" in cstats for c in flux_conds)
        has_outcomes = bool(len(cstats) > 0 and basal_ok_2b and flux_ok_2b)
        max_abs = max((v["abs_pct_shift"] for v in cstats.values())) if has_outcomes else None
        sg_results[sg] = {
            "sgrna_id": sg,
            "gene": g,
            "role": sg_to_role[sg],
            "kd_efficiency_pct": _r4(kd_m) if kd_list else None,
            "kd_pass_ge70": kd_pass,
            "has_measured_outcomes": has_outcomes,
            "primary_passing_readouts": primary_hits,
            "guide_passes_lyso_gate": bool(kd_pass and len(primary_hits) > 0),
            "guide_max_abs_shift_pct": _r4(max_abs) if max_abs is not None else None,
            "condition_metrics": cstats,
        }

    gene_verdicts: list[dict[str, Any]] = []
    pos_ctrls: list[dict[str, Any]] = []
    for g in sorted(by_gene_sgs):
        g_rows = [sg_results[sg] for sg in by_gene_sgs[g]]
        role = g_rows[0]["role"]
        n_kd = sum(1 for r in g_rows if r["kd_pass_ge70"])
        n_pass = sum(1 for r in g_rows if r["guide_passes_lyso_gate"])
        valid_shifts_2b = [r["guide_max_abs_shift_pct"] for r in g_rows if r["guide_max_abs_shift_pct"] is not None]
        max_shift = max(valid_shifts_2b) if len(valid_shifts_2b) == len(g_rows) else None
        all_kd = len(g_rows) >= 2 and n_kd == len(g_rows)
        all_meas_2b = len(g_rows) >= 2 and all(r["has_measured_outcomes"] for r in g_rows)

        # Require directional sign concordance on at least one shared primary passing readout
        concordant_primary: list[str] = []
        if len(g_rows) >= 2 and n_pass == len(g_rows):
            shared_keys = set(g_rows[0]["primary_passing_readouts"])
            for r in g_rows[1:]:
                shared_keys &= set(r["primary_passing_readouts"])
            for k in sorted(shared_keys):
                shifts = [float(r["condition_metrics"][k]["pct_shift_vs_nt"]) for r in g_rows]
                if all(s > 0.0 for s in shifts) or all(s < 0.0 for s in shifts):
                    concordant_primary.append(k)
        directional_concordant = len(concordant_primary) > 0

        if not all_kd:
            verdict = "QC_FAIL_INSUFFICIENT_KNOCKDOWN"
        elif not all_meas_2b or max_shift is None:
            verdict = "QC_FAIL_MISSING_OUTCOME_MEASUREMENTS"
        elif n_pass == len(g_rows) and directional_concordant:
            verdict = "CONFIRMED_LYSOSOME_AUTOPHAGY_HIT"
        elif max_shift < 15.0:
            verdict = "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
        else:
            verdict = "PARTIAL_OR_SINGLE_GUIDE_DISCORDANT"

        rec = {
            "gene": g,
            "role": role,
            "n_sgrnas": len(g_rows),
            "n_kd_ge70": n_kd,
            "n_sgrnas_passing_gate": n_pass,
            "directional_concordant": directional_concordant,
            "concordant_primary_readouts": concordant_primary,
            "max_abs_shift_pct": _r4(max_shift) if max_shift is not None else None,
            "verdict": verdict,
            "guides": g_rows,
        }
        gene_verdicts.append(rec)
        if role == "positive_ctrl":
            pos_ctrls.append(rec)

    pos_ok = bool(len(pos_ctrls) >= 1 and all(r["verdict"] == "CONFIRMED_LYSOSOME_AUTOPHAGY_HIT" for r in pos_ctrls))
    noms = [r for r in gene_verdicts if r["role"] in ("dark_nomination", "dark_boundary_spotlight")]
    n_conf = sum(1 for r in noms if r["verdict"] == "CONFIRMED_LYSOSOME_AUTOPHAGY_HIT")
    n_fals = sum(1 for r in noms if r["verdict"] == "FALSIFIED_MANIFOLD_FALSE_POSITIVE")

    if not pos_ok:
        assay_verdict = "QC_FAIL_POSITIVE_CONTROL"
    elif noms and n_conf == len(noms):
        assay_verdict = "PASS_ALL_NOMINATIONS_CONFIRMED"
    elif noms and n_fals == len(noms):
        assay_verdict = "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
    elif n_conf > 0:
        assay_verdict = "PARTIAL_CONFIRMATION"
    else:
        assay_verdict = "INCONCLUSIVE_OR_QC_FAIL"

    _assert_zero_torch()
    return {
        "protocol": "2B_Dark_Proteome_Lysosome_Autophagy_CRISPRi",
        "zero_torch_verified": True,
        "assay_verdict": assay_verdict,
        "positive_controls_passed": pos_ok,
        "conditions_evaluated": conditions,
        "n_dark_nominations": len(noms),
        "n_confirmed_hits": n_conf,
        "n_falsified_false_positives": n_fals,
        "gene_verdicts": gene_verdicts,
    }


__all__ = [
    "analyze_protocol1_readouts",
    "analyze_protocol2a_readouts",
    "analyze_protocol2b_readouts",
    "holm_sidak_adjust",
    "load_csv_rows",
]
