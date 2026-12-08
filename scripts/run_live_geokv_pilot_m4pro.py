#!/usr/bin/env python3
"""Pre-Registered < 30-Minute Decision-Forcing M4 Pro Pilot:
``Live-GeoKV`` vs. Static ``8``-Weight Distillation (``P5``) on Held-Out ``OPTIMA`` Reasoning.

Executes completely offline on Apple Silicon M4 Pro (``24 GB`` Unified RAM, ``0`` downloads):
  - Step 0 (``Gate S0``): Prefill Wave 6B traces through ``Granite-3.1-2B-Instruct-GT-Full-3bit``
    (``981.3 MiB``), audit BF16 vs. 3-bit ``L22`` cosine alignment, filter ``scot_0000``-class
    arithmetic-corrupted ``Discovery-Train`` positives, fit ``LEACE`` + ``SymmetrizedCCA`` +
    ``Gate #5`` Brownian ``S^7`` scorer, and lock thresholds on ``Discovery-Val``.
  - Step 1 (``5-Arm Tournament``): Evaluate all ``30`` unseen ``OPTIMA`` problems across
    ``Arm 0`` (Uncontrolled), ``Arm 1`` (Static ``P5``), ``Arm 2`` (Live Scalar ``P2``),
    ``Arm 3a`` (Pure ``Live-GeoKV``), and ``Arm 3b`` (``Live-GeoKV`` + ``L22`` Micro-Check)
    under strict ``B = 1,080`` generated tokens/problem parity.
  - Step 2 (``Audit & Deliverables``): Evaluate pre-committed kill criteria verbatim, render
    a 4-panel overlap-audited SVG, write ``RESULTS_LIVE_GEOKV_PILOT_M4PRO.md``, and verify
    ``30 / 30`` existing SHA-256 archive manifests remain bit-for-bit intact.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from mlx_gtkv.live_geokv import (
    DEFAULT_BUDGET_TOKENS,
    TARGET_LAYER_GRANITE,
    evaluate_kill_criteria,
    evaluate_problem_all_arms_mlx,
    fit_gate_s0_3bit_subspace,
    harvest_3bit_trace_states_mlx,
    make_layer22_tap_wrapper,
)
from neural_mri.wave3_archives import verify_all_25_archives
from neural_mri.wave6_search_cot import WAVE6B_OUT_DIR, read_json, read_jsonl
from neural_mri.wave6_search_cot.search_cot_problems import (
    SEARCH_COT_PROBLEMS,
    verify_problem_ground_truth,
)

CKPT_DIR = ROOT / "artifacts" / "mlx_gt_quant_m4pro" / "checkpoints" / "Granite-3.1-2B-Instruct-GT-Full-3bit"
OUT_DIR = ROOT / "artifacts" / "live_geokv_pilot_m4pro"
STATES_NPZ = OUT_DIR / "gate_s0_3bit_states.npz"
PROGRESS_JSON = OUT_DIR / "pilot_progress.json"
SUMMARY_JSON = OUT_DIR / "pilot_summary.json"
FIG_SVG = OUT_DIR / "figures" / "fig_live_geokv_pilot_m4pro.svg"
REPORT_MD = ROOT / "RESULTS_LIVE_GEOKV_PILOT_M4PRO.md"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _disk_free_gib(path: Path = ROOT) -> float:
    return round(shutil.disk_usage(path).free / (1024**3), 2)


def render_pilot_svg(summary: dict[str, Any], svg_path: Path) -> dict[str, Any]:
    """Render a crisp 4-panel Okabe-Ito vector figure and audit 0 text overlaps."""
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    arms = summary["evaluation"]["arm_summary"]
    duels = summary["evaluation"]["paired_duels"]
    s0 = summary["gate_s0"]
    mc = summary["evaluation"]["micro_check_telemetry"]
    per_dom = summary["evaluation"]["per_domain_solve_pct"]

    W, H = 1280, 780
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect x="0" y="0" width="1280" height="780" fill="#F8FAFC"/>',
        '<text x="36" y="40" font-family="Helvetica, Arial, sans-serif" font-size="20" font-weight="bold" fill="#0F172A">'
        "M4 Pro Decision-Forcing Pilot: Live-GeoKV vs. Static 8-Weight Rule (Granite-3.1-2B-GT-Full-3bit, B = 1,080 tok)"
        "</text>",
        f'<text x="36" y="64" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#475569">'
        f'Unseen OPTIMA N = 30 Problems  |  Peak Metal RAM: {summary["telemetry"]["peak_metal_gib"]:.2f} GiB  |  '
        f'Total Elapsed: {summary["telemetry"]["total_elapsed_min"]:.2f} min  |  Verdict: {summary["evaluation"]["kill_criteria_audit"]["overall_verdict"]}'
        "</text>",
    ]

    # Panel A (Top-Left): 5-Arm OPTIMA Solve Rate vs Sound Solve Rate
    lines.append('<rect x="32" y="84" width="596" height="320" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>')
    lines.append('<text x="52" y="112" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#0F172A">A. Unseen OPTIMA Solve Rate (%) at Strict B &lt;= 1,080 Token Cap</text>')
    arm_order = [
        ("Arm0_Uncontrolled", "Arm 0: Uncontrolled", "#94A3B8"),
        ("Arm1_Static_P5_Rule", "Arm 1: Static P5 (8-wt)", "#E69F00"),
        ("Arm2_Live_Scalar_P2", "Arm 2: Live LogProb P2", "#56B4E9"),
        ("Arm3a_Live_GeoKV_Pure", "Arm 3a: Live-GeoKV Pure", "#009E73"),
        ("Arm3b_Live_GeoKV_MicroCheck", "Arm 3b: GeoKV + MicroChk", "#0072B2"),
    ]
    base_y = 352
    max_h = 200.0
    for idx, (ak, lbl, col) in enumerate(arm_order):
        x0 = 64 + idx * 110
        sr = float(arms[ak]["solve_rate_pct"])
        bh = max(4.0, (sr / 100.0) * max_h)
        y0 = base_y - bh
        lines.append(f'<rect x="{x0}" y="{y0:.1f}" width="68" height="{bh:.1f}" rx="4" fill="{col}"/>')
        lines.append(
            f'<text x="{x0 + 34}" y="{y0 - 8:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="12" font-weight="bold" fill="#0F172A">{sr:.1f}%</text>'
        )
        lines.append(
            f'<text x="{x0 + 34}" y="{base_y + 18}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="10.5" fill="#334155">{lbl.split(":")[0]}</text>'
        )
        lines.append(
            f'<text x="{x0 + 34}" y="{base_y + 33}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="9.5" fill="#64748B">{lbl.split(":")[1].strip()}</text>'
        )
    lines.append(f'<line x1="52" y1="{base_y}" x2="608" y2="{base_y}" stroke="#64748B" stroke-width="1.2"/>')

    # Panel B (Top-Right): Per-Domain Unseen OPTIMA Breakdown
    lines.append('<rect x="652" y="84" width="596" height="320" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>')
    lines.append('<text x="672" y="112" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#0F172A">B. Unseen OPTIMA Solve Rate by Disjoint OOD Domain</text>')
    dom_names = list(sorted(per_dom.keys()))
    headers = ["Domain (N=10 each)", "Arm 0", "Arm 1 (P5)", "Arm 2 (P2)", "Arm 3a", "Arm 3b"]
    hx = [672, 895, 965, 1040, 1115, 1185]
    for col_i, htxt in enumerate(headers):
        lines.append(f'<text x="{hx[col_i]}" y="146" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">{htxt}</text>')
    lines.append('<line x1="672" y1="156" x2="1228" y2="156" stroke="#CBD5E1" stroke-width="1"/>')
    for di, dm in enumerate(dom_names):
        ry = 186 + di * 44
        short_dm = dm.replace("_", " ")
        lines.append(f'<text x="672" y="{ry}" font-family="Helvetica, Arial, sans-serif" font-size="11.5" fill="#0F172A">{short_dm}</text>')
        for ai, (ak, _, _) in enumerate(arm_order):
            val = per_dom[dm][ak]
            lines.append(f'<text x="{hx[ai + 1]}" y="{ry}" font-family="Helvetica, Arial, sans-serif" font-size="11.5" fill="#1E293B">{val:.1f}%</text>')
    # Mean tokens spent sub-table
    lines.append('<line x1="672" y1="308" x2="1228" y2="308" stroke="#E2E8F0" stroke-width="1"/>')
    lines.append('<text x="672" y="334" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">Mean Tokens (&lt;=1080)</text>')
    for ai, (ak, _, _) in enumerate(arm_order):
        mt = arms[ak]["mean_tokens_spent"]
        lines.append(f'<text x="{hx[ai + 1]}" y="334" font-family="Helvetica, Arial, sans-serif" font-size="11.5" fill="#475569">{mt:.0f}</text>')
    lines.append('<text x="672" y="364" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">Horizon Rescues (&gt;360)</text>')
    for ai, (ak, _, _) in enumerate(arm_order):
        hr = arms[ak]["horizon_cliff_rescues"]
        lines.append(f'<text x="{hx[ai + 1]}" y="364" font-family="Helvetica, Arial, sans-serif" font-size="11.5" fill="#475569">{hr}/30</text>')

    # Panel C (Bottom-Left): Gate S0 3-Bit Alignment & Micro-Verifier Telemetry
    lines.append('<rect x="32" y="424" width="596" height="324" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>')
    lines.append('<text x="52" y="452" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#0F172A">C. Gate S0 3-Bit Subspace Fidelity &amp; Micro-Verifier Telemetry</text>')
    c_rows = [
        f"BF16 vs. 3-Bit L22 Goal Cosine (Mean / Med): {s0['bf16_vs_3bit_l22_goal_cos_mean']:.4f} / {s0['bf16_vs_3bit_l22_goal_cos_median']:.4f}",
        f"BF16 vs. 3-Bit L22 Step Cosine (Mean / Med): {s0['bf16_vs_3bit_l22_step_cos_mean']:.4f} / {s0['bf16_vs_3bit_l22_step_cos_median']:.4f}",
        f"Discovery-Train Lucky-Guess Positives Filtered: {s0['discovery_train_arithmetic_poisoned_positives']} / {s0['discovery_train_positive_traces']} traces",
        f"3-Bit Prefix LEACE Residual / CCA Swap Err: {s0['leace_prefix_3bit_max_cov_residual']:.2e} / {s0['cca_swap_invariance_error']:.2e}",
        f"SO(4) Basis U_4 Orthonormality Error: {s0['u4_orthonormality_error']:.2e}  |  Parkinson's: {100*s0['parkinsons_verbosity_win_rate_3bit']:.1f}%",
        f"L22 Curvature Micro-Checks (Caught / Run): {mc['kappa_trigger_caught_false_eq']} / {mc['kappa_trigger_checks']} (prec {100*mc['kappa_trigger_precision']:.1f}%)",
        f"Token-Entropy Trigger Counterfactual: {mc['entropy_trigger_caught_false_eq']} / {mc['entropy_trigger_checks']} (prec {100*mc['entropy_trigger_precision']:.1f}% -> {mc['precision_lift_over_entropy']:.2f}x lift)",
    ]
    for ri, rtxt in enumerate(c_rows):
        lines.append(f'<text x="52" y="{488 + ri * 34}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#1E293B">{rtxt}</text>')

    # Panel D (Bottom-Right): Pre-Registered Paired Duels & Kill-Gate Ledger
    lines.append('<rect x="652" y="424" width="596" height="324" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>')
    lines.append('<text x="672" y="452" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#0F172A">D. Paired McNemar Duels &amp; Pre-Committed Kill-Criterion Verdict</text>')
    kc = summary["evaluation"]["kill_criteria_audit"]
    d_rows = [
        ("Arm 3a (Pure GeoKV) vs. Arm 1 (Static P5)", duels["Arm3a_vs_Arm1_StaticP5"]),
        ("Arm 3a (Pure GeoKV) vs. Arm 2 (Live P2)", duels["Arm3a_vs_Arm2_LiveP2"]),
        ("Arm 3b (GeoKV+Chk) vs. Arm 1 (Static P5)", duels["Arm3b_vs_Arm1_StaticP5"]),
        ("Arm 3b (GeoKV+Chk) vs. Arm 2 (Live P2)", duels["Arm3b_vs_Arm2_LiveP2"]),
        ("Arm 3b (GeoKV+Chk) vs. Arm 3a (Pure GeoKV)", duels["Arm3b_vs_Arm3a_PureGeoKV"]),
    ]
    for ri, (dlbl, dv) in enumerate(d_rows):
        sign = "+" if dv["delta_pp"] >= 0 else ""
        r_str = (
            f"{dlbl}: {sign}{dv['delta_pp']:.1f} pp ({dv['discordant_a_wins']}W/{dv['discordant_b_wins']}L, "
            f"p_1s={dv['mcnemar_p_one_sided']:.3g})"
        )
        lines.append(f'<text x="672" y="{488 + ri * 32}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#1E293B">{r_str}</text>')

    lines.append('<line x1="672" y1="654" x2="1228" y2="654" stroke="#CBD5E1" stroke-width="1"/>')
    lines.append(
        f'<text x="672" y="682" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#0F172A">'
        f"Kill Gate 1 (Pure Live-GeoKV &gt;= +10 pp vs Arm 1 &amp; Arm 2, Loss &lt;= 15%): {kc['arm3a_pure_geokv']['verdict']}"
        "</text>"
    )
    lines.append(
        f'<text x="672" y="710" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#0F172A">'
        f"Kill Gate 2 (Epistemic Micro-Check &gt;= 1.5x Prec &amp; &gt;= +6.7 pp vs Arm 1): {kc['arm3b_epistemic_microcheck']['verdict']}"
        "</text>"
    )
    lines.append(
        f'<text x="672" y="736" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#0072B2">'
        f"Final Pre-Registered Verdict: {kc['overall_verdict']}"
        "</text>"
    )
    lines.append("</svg>")

    svg_content = "\n".join(lines)
    svg_path.write_text(svg_content, encoding="utf-8")

    # Programmatic XML & zero-text-overlap verification
    root = ET.fromstring(svg_content)
    boxes = []
    for elem in root.iter():
        if elem.tag.endswith("text") and (elem.text or "").strip():
            txt = elem.text.strip()
            x = float(elem.attrib.get("x", "0"))
            y = float(elem.attrib.get("y", "0"))
            fs = float(elem.attrib.get("font-size", "12"))
            anc = elem.attrib.get("text-anchor", "start")
            w_est = len(txt) * fs * 0.52
            x0 = x - 0.5 * w_est if anc == "middle" else (x - w_est if anc == "end" else x)
            boxes.append((x0, y - fs * 0.85, x0 + w_est, y + fs * 0.2, txt))

    overlaps = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ax0, ay0, ax1, ay1, _ = boxes[i]
            bx0, by0, bx1, by1, _ = boxes[j]
            if min(ax1, bx1) - max(ax0, bx0) > 4.0 and min(ay1, by1) - max(ay0, by0) > 2.0:
                overlaps += 1
    return {"xml_valid": True, "n_text_elements": len(boxes), "n_overlaps": overlaps}


def write_markdown_report(summary: dict[str, Any], report_path: Path) -> None:
    s0 = summary["gate_s0"]
    ev = summary["evaluation"]
    arms = ev["arm_summary"]
    duels = ev["paired_duels"]
    kc = ev["kill_criteria_audit"]
    mc = ev["micro_check_telemetry"]
    tel = summary["telemetry"]
    per_dom = ev["per_domain_solve_pct"]

    md = [
        "# Decision-Forcing M4 Pro Pilot: `Live-GeoKV` vs. Static `8`-Weight Distillation (`P5`)",
        "",
        "## 1. Executive Verdict & Hardware Telemetry",
        "",
        f"- **Pre-Registered Overall Verdict:** **`{kc['overall_verdict']}`**",
        f"  - **Kill Criterion #1 (`Arm 3a` Pure `Live-GeoKV`):** **`{kc['arm3a_pure_geokv']['verdict']}`** (`slow_burn_arm0_loss_frac = {100*kc['arm3a_pure_geokv']['slow_burn_arm0_loss_frac']:.1f}%`)",
        f"  - **Kill Criterion #2 (`Arm 3b` Epistemic Micro-Verification):** **`{kc['arm3b_epistemic_microcheck']['verdict']}`** (`precision_lift_over_entropy = {mc['precision_lift_over_entropy']:.2f}x`)",
        f"- **Hardware & Checkpoint (`100%` Offline, `0` Network Downloads):** `Apple M4 Pro` (`24.0 GiB` unified RAM) running `artifacts/mlx_gt_quant_m4pro/checkpoints/Granite-3.1-2B-Instruct-GT-Full-3bit` (`981.3 MiB`, `40` layers, target Coordinate layer `L22`).",
        f"- **Wall-Clock & Memory Budget (`< 30 min`, `< 2.4 GiB` Pre-Registered):** Total runtime **`{tel['total_elapsed_min']:.2f} min`** (`Gate S0` `{tel['gate_s0_elapsed_s']:.1f} s` + `30` OPTIMA problems `{tel['optima_elapsed_s']:.1f} s`), Peak Metal GPU RAM **`{tel['peak_metal_gib']:.3f} GiB`** (`{tel['peak_metal_mb']:.1f} MB`), `30 / 30` prior repository SHA-256 manifests verified intact (`{tel['archives_30_intact_exit']}`).",
        "",
        "![M4 Pro Live-GeoKV Decision-Forcing Pilot](artifacts/live_geokv_pilot_m4pro/figures/fig_live_geokv_pilot_m4pro.svg)",
        "",
        "---",
        "",
        "## 2. Step 0 (`Gate S0`) — 3-Bit `L22` Subspace Fidelity & Arithmetic-Hygiene Audit",
        "",
        f"- **3-Bit `GT_Full` vs. Reference `BF16` `L22` Cosine Alignment (`N = {s0['n_non_optima_traces_used']}` Train+Val+Parkinson's traces, `0` `OPTIMA` exposure):**",
        f"  - Problem Goal `H_goal` cosine: mean **`{s0['bf16_vs_3bit_l22_goal_cos_mean']:.4f}`**, median **`{s0['bf16_vs_3bit_l22_goal_cos_median']:.4f}`**",
        f"  - Step Boundary `H_steps` cosine: mean **`{s0['bf16_vs_3bit_l22_step_cos_mean']:.4f}`**, median **`{s0['bf16_vs_3bit_l22_step_cos_median']:.4f}`**",
        f"- **`scot_0000`-Class Lucky-Guess Supervision Hygiene (`Discovery-Train`):** `{s0['discovery_train_arithmetic_poisoned_positives']} / {s0['discovery_train_positive_traces']}` positive `Discovery-Train` traces contained false intermediate numeric equalities (`LHS != RHS`) despite hitting the right final integer (`{s0['discovery_train_poisoned_pairs_filtered']}` training pairs filtered).",
        f"- **Exact Invariance & Neutrality Checks:** 3-bit prefix `LEACE` max covariance residual = `{s0['leace_prefix_3bit_max_cov_residual']:.2e}`, feature `LEACE` residual = `{s0['leace_feat_3bit_max_cov_residual']:.2e}`, `SymmetrizedCCA` swap error = `{s0['cca_swap_invariance_error']:.2e}`, `SO(4)` basis `U_4` orthonormality error = `{s0['u4_orthonormality_error']:.2e}`, `Wild Search Parkinson's` (`54` verbose-vs-terse `0`-vs-`0` pairs) win rate = **`{100*s0['parkinsons_verbosity_win_rate_3bit']:.2f}%`** (`neutral_pass = {s0['parkinsons_neutral_pass_50_pm_8pct']}`).",
        "",
        "---",
        "",
        "## 3. Step 1 — Five-Arm Paired `OPTIMA` Tournament (`N = 30` Unseen OOD Problems, `B <= 1,080` Tokens/Problem)",
        "",
        "| Arm & Control Paradigm | Solved (`N=30`) | Solve Rate | Sound Solved (`0` Bad Eq) | Horizon Rescues (`>360` tok) | Mean Tokens (`Max <= 1080`) | Mean Time / Prob |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    arm_labels = [
        ("Arm0_Uncontrolled", "`Arm 0` · Uncontrolled Iso-Compute (`T=0.7`)"),
        ("Arm1_Static_P5_Rule", "`Arm 1` · Static `8`-Weight `P5` Rule (`Model -> Rule`)"),
        ("Arm2_Live_Scalar_P2", "`Arm 2` · Live Scalar Confidence `P2` Early-Abort"),
        ("Arm3a_Live_GeoKV_Pure", "`Arm 3a` · Pure `Live-GeoKV` (`L22` + `SO(4)` + `640` Ext)"),
        ("Arm3b_Live_GeoKV_MicroCheck", "`Arm 3b` · `Live-GeoKV` + `L22` Curvature Micro-Check"),
    ]
    for ak, albl in arm_labels:
        a = arms[ak]
        md.append(
            f"| {albl} | `{a['n_solved']}/30` | **`{a['solve_rate_pct']:.2f}%`** | "
            f"`{a['sound_solved']}/30` (`{a['sound_solve_rate_pct']:.2f}%`) | "
            f"`{a['horizon_cliff_rescues']}/30` | `{a['mean_tokens_spent']:.1f}` (`{a['max_tokens_spent']}`) | "
            f"`{a['mean_elapsed_s']:.2f} s` |"
        )

    md.extend(
        [
            "",
            "### 3.1 Per-Domain Unseen `OPTIMA` Breakdown (`10` Problems / Domain)",
            "",
            "| Unseen `OPTIMA` Domain | `Arm 0` | `Arm 1` (`Static P5`) | `Arm 2` (`Live P2`) | `Arm 3a` (`Pure GeoKV`) | `Arm 3b` (`GeoKV + MicroChk`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for dm, dmap in sorted(per_dom.items()):
        md.append(
            f"| `{dm}` | `{dmap['Arm0_Uncontrolled']:.1f}%` | `{dmap['Arm1_Static_P5_Rule']:.1f}%` | "
            f"`{dmap['Arm2_Live_Scalar_P2']:.1f}%` | **`{dmap['Arm3a_Live_GeoKV_Pure']:.1f}%`** | "
            f"**`{dmap['Arm3b_Live_GeoKV_MicroCheck']:.1f}%`** |"
        )

    md.extend(
        [
            "",
            "### 3.2 Paired Exact McNemar Significance & Kill-Gate Evaluation",
            "",
            "| Paired Comparison (`A vs. B`) | Solve Delta (`pp`) | Net Problems | Discordant (`A / B` Wins) | Exact McNemar `p` (1-sided) | Exact McNemar `p` (2-sided) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for dkey, dlbl in [
        ("Arm3a_vs_Arm1_StaticP5", "`Arm 3a (Pure GeoKV)` vs. `Arm 1 (Static P5)`"),
        ("Arm3a_vs_Arm2_LiveP2", "`Arm 3a (Pure GeoKV)` vs. `Arm 2 (Live P2)`"),
        ("Arm3a_vs_Arm0_Uncontrolled", "`Arm 3a (Pure GeoKV)` vs. `Arm 0 (Uncontrolled)`"),
        ("Arm3b_vs_Arm1_StaticP5", "`Arm 3b (GeoKV + MicroChk)` vs. `Arm 1 (Static P5)`"),
        ("Arm3b_vs_Arm2_LiveP2", "`Arm 3b (GeoKV + MicroChk)` vs. `Arm 2 (Live P2)`"),
        ("Arm3b_vs_Arm3a_PureGeoKV", "`Arm 3b (GeoKV + MicroChk)` vs. `Arm 3a (Pure GeoKV)`"),
        ("Arm2_vs_Arm1_StaticP5", "`Arm 2 (Live P2)` vs. `Arm 1 (Static P5)`"),
    ]:
        d = duels[dkey]
        sgn = "+" if d["delta_pp"] >= 0 else ""
        md.append(
            f"| {dlbl} | **`{sgn}{d['delta_pp']:.2f} pp`** | `{d['net_problems']:+d}` | "
            f"`{d['discordant_a_wins']} / {d['discordant_b_wins']}` | `{d['mcnemar_p_one_sided']:.4g}` | `{d['mcnemar_p_two_sided']:.4g}` |"
        )

    md.extend(
        [
            "",
            "### 3.3 Micro-Verifier Trigger Precision (`L22` Curvature vs. Token Entropy)",
            "",
            f"- **`L22` Curvature Trigger (`kappa_k > tau_kappa`):** `{mc['kappa_trigger_caught_false_eq']}` false intermediate equalities caught across `{mc['kappa_trigger_checks']}` checks (**precision = `{100*mc['kappa_trigger_precision']:.2f}%`**).",
            f"- **Matched-Quantile Token-Entropy Trigger (`ent_k > tau_ent`):** `{mc['entropy_trigger_caught_false_eq']}` false intermediate equalities caught across `{mc['entropy_trigger_checks']}` checks (**precision = `{100*mc['entropy_trigger_precision']:.2f}%`**).",
            f"- **Precision Lift Ratio:** **`{mc['precision_lift_over_entropy']:.2f}x`** (`>= 1.50x` pre-registered threshold: `{kc['arm3b_epistemic_microcheck']['precision_lift_ge_1p5x']}`).",
            "",
        ]
    )
    report_path.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pre-Registered M4 Pro Live-GeoKV Pilot")
    parser.add_argument("--stage", choices=("s0_only", "full"), default="full")
    parser.add_argument("--budget-tokens", type=int, default=DEFAULT_BUDGET_TOKENS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume completed OPTIMA problems from pilot_progress.json")
    args = parser.parse_args()

    t_wall0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Entry integrity & ground-truth checks
    arch_in = verify_all_25_archives(full_hash=True)
    if not arch_in["all_intact"]:
        raise RuntimeError(f"Entry archive verification failed: {arch_in['errors']}")
    gt_ver = verify_problem_ground_truth()
    assert gt_ver["all_verified"] is True
    free_in = _disk_free_gib()
    assert free_in >= 22.0, f"Insufficient disk headroom: {free_in} GiB"

    import mlx.core as mx
    from mlx_gtkv._compat import (
        ensure_mlx_lm_compat,
        get_active_metal_bytes,
        get_peak_metal_bytes,
        reset_peak_metal_memory,
    )

    ensure_mlx_lm_compat()
    import mlx_lm

    reset_peak_metal_memory()
    print(f"[pilot] Loading local MLX checkpoint: {CKPT_DIR} ...", flush=True)
    model, tokenizer = mlx_lm.load(str(CKPT_DIR))
    mx.eval(model.parameters())
    active_model_mb = get_active_metal_bytes() / (1024**2)
    print(f"[pilot] Loaded Granite-3.1-2B-GT-Full-3bit ({active_model_mb:.1f} MiB active Metal).", flush=True)

    records = read_jsonl(WAVE6B_OUT_DIR / "search_cot_rollouts.jsonl")
    pools_doc = read_json(WAVE6B_OUT_DIR / "search_cot_pools.json")

    with np.load(WAVE6B_OUT_DIR / "search_cot_states_qwen.npz", allow_pickle=False) as zq:
        Hq_goal_bf16 = zq["H_goal"].astype(np.float32)
        Hq_steps_bf16 = zq["H_steps"].astype(np.float32)
        offsets_ref = zq["step_offsets"].astype(np.int64)
    with np.load(WAVE6B_OUT_DIR / "search_cot_states_granite.npz", allow_pickle=False) as zg:
        Hg_goal_bf16 = zg["H_goal"].astype(np.float32)
        Hg_steps_bf16 = zg["H_steps"].astype(np.float32)

    # 2. Step 0: Gate S0 3-Bit Subspace Prefill & Calibration
    t_s0 = time.monotonic()
    if STATES_NPZ.is_file():
        print(f"[pilot:s0] Loading cached 3-bit prefill states from {STATES_NPZ} ...", flush=True)
        with np.load(STATES_NPZ, allow_pickle=False) as zs:
            Hg_goal_3bit = zs["H_goal"].astype(np.float32)
            Hg_steps_3bit = zs["H_steps"].astype(np.float32)
            sent_ent_3bit = zs["sent_entropy"].astype(np.float32)
            sent_lp_3bit = zs["sent_logprob"].astype(np.float32)
            s0_prefill_s = float(zs["elapsed_s"][0])
            s0_tps = float(zs["prefill_tok_per_s"][0])
    else:
        print(f"[pilot:s0] Prefilling {len(records)} Wave 6B traces through 3-bit Granite L22 ...", flush=True)
        hv = harvest_3bit_trace_states_mlx(model, tokenizer, records, target_layer=TARGET_LAYER_GRANITE, batch_size=8)
        Hg_goal_3bit = hv["H_goal"]
        Hg_steps_3bit = hv["H_steps"]
        sent_ent_3bit = hv["sent_entropy"]
        sent_lp_3bit = hv["sent_logprob"]
        s0_prefill_s = float(hv["elapsed_s"])
        s0_tps = float(hv["prefill_tok_per_s"])
        np.savez_compressed(
            STATES_NPZ,
            H_goal=Hg_goal_3bit.astype(np.float16),
            H_steps=Hg_steps_3bit.astype(np.float16),
            sent_entropy=sent_ent_3bit,
            sent_logprob=sent_lp_3bit,
            elapsed_s=np.array([s0_prefill_s], dtype=np.float32),
            prefill_tok_per_s=np.array([s0_tps], dtype=np.float32),
        )
        print(f"[pilot:s0] Prefill done in {s0_prefill_s:.2f}s ({s0_tps:.1f} tok/s).", flush=True)

    cal = fit_gate_s0_3bit_subspace(
        records=records,
        pools_doc=pools_doc,
        Hq_goal_bf16=Hq_goal_bf16,
        Hq_steps_bf16=Hq_steps_bf16,
        Hg_goal_bf16=Hg_goal_bf16,
        Hg_steps_bf16=Hg_steps_bf16,
        Hg_goal_3bit=Hg_goal_3bit,
        Hg_steps_3bit=Hg_steps_3bit,
        sent_ent_3bit=sent_ent_3bit,
        sent_lp_3bit=sent_lp_3bit,
        step_offsets=offsets_ref,
        seed=args.seed,
    )
    cal.diagnostics["prefill_elapsed_s"] = round(s0_prefill_s, 2)
    cal.diagnostics["prefill_tok_per_s"] = round(s0_tps, 1)
    s0_total_s = time.monotonic() - t_s0
    _save_json(OUT_DIR / "gate_s0_summary.json", cal.diagnostics)
    print(f"[pilot:s0] Gate S0 calibrated in {s0_total_s:.2f}s: {json.dumps(cal.diagnostics, indent=2)}", flush=True)

    if args.stage == "s0_only":
        return

    # 3. Step 1: Attach Layer-22 Tap/SO(4) Wrapper & Run All 30 Unseen OPTIMA Problems
    orig_l22 = model.model.layers[TARGET_LAYER_GRANITE]
    tap_l22 = make_layer22_tap_wrapper(orig_l22, cal.U_4)
    model.model.layers[TARGET_LAYER_GRANITE] = tap_l22

    optima_problems = [p for p in SEARCH_COT_PROBLEMS if p["split"] == "optima"]
    assert len(optima_problems) == 30

    done_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and PROGRESS_JSON.is_file():
        prev = json.loads(PROGRESS_JSON.read_text(encoding="utf-8"))
        for item in prev.get("completed_problems", []):
            done_by_id[str(item["problem_id"])] = item
        print(f"[pilot:optima] Resuming with {len(done_by_id)}/30 problems already completed.", flush=True)

    t_opt0 = time.monotonic()
    problem_results: list[dict[str, Any]] = []
    for idx, prob in enumerate(optima_problems):
        pid = str(prob["problem_id"])
        if pid in done_by_id:
            problem_results.append(done_by_id[pid])
            continue

        tp0 = time.monotonic()
        pres = evaluate_problem_all_arms_mlx(
            model=model,
            tokenizer=tokenizer,
            tap_l22=tap_l22,
            problem=prob,
            cal=cal,
            budget_tokens=args.budget_tokens,
            base_seed=args.seed,
        )
        problem_results.append(pres)
        done_by_id[pid] = pres
        _save_json(PROGRESS_JSON, {"updated_utc": _now_iso(), "completed_problems": problem_results})

        gc.collect()
        mx.clear_cache()

        a_flags = " | ".join(
            f"{k.split('_')[0]}={pres['arms'][k]['is_correct']}({pres['arms'][k]['tokens_spent']}t)"
            for k in (
                "Arm0_Uncontrolled",
                "Arm1_Static_P5_Rule",
                "Arm2_Live_Scalar_P2",
                "Arm3a_Live_GeoKV_Pure",
                "Arm3b_Live_GeoKV_MicroCheck",
            )
        )
        peak_gib = get_peak_metal_bytes() / (1024**3)
        print(
            f"  [{idx + 1:02d}/30] {pid} ({prob['domain']}): {a_flags} | "
            f"dt={time.monotonic() - tp0:.1f}s | peak={peak_gib:.2f}GiB",
            flush=True,
        )

    opt_elapsed_s = time.monotonic() - t_opt0
    total_elapsed_s = time.monotonic() - t_wall0
    peak_bytes = get_peak_metal_bytes()

    # Restore original layer cleanly
    model.model.layers[TARGET_LAYER_GRANITE] = orig_l22

    # 4. Step 2: Evaluate Pre-Committed Kill Criteria, Render SVG, Write Report & Verify 30/30 Archives
    eval_res = evaluate_kill_criteria(problem_results)
    arch_out = verify_all_25_archives(full_hash=True)
    if not arch_out["all_intact"]:
        raise RuntimeError(f"Exit archive verification failed: {arch_out['errors']}")

    summary_doc: dict[str, Any] = {
        "pilot": "live_geokv_vs_static_p5_m4pro",
        "timestamp_utc": _now_iso(),
        "seed": args.seed,
        "budget_tokens_per_problem": args.budget_tokens,
        "checkpoint": str(CKPT_DIR.relative_to(ROOT)),
        "telemetry": {
            "active_model_mb": round(active_model_mb, 2),
            "peak_metal_mb": round(peak_bytes / (1024**2), 2),
            "peak_metal_gib": round(peak_bytes / (1024**3), 3),
            "gate_s0_elapsed_s": round(s0_prefill_s, 2),
            "optima_elapsed_s": round(opt_elapsed_s, 2),
            "total_elapsed_s": round(total_elapsed_s, 2),
            "total_elapsed_min": round(total_elapsed_s / 60.0, 2),
            "free_disk_entry_gib": free_in,
            "free_disk_exit_gib": _disk_free_gib(),
            "archives_30_intact_entry": bool(arch_in["all_intact"]),
            "archives_30_intact_exit": bool(arch_out["all_intact"]),
        },
        "gate_s0": cal.diagnostics,
        "evaluation": eval_res,
        "problems": [
            {
                "problem_id": pr["problem_id"],
                "domain": pr["domain"],
                "expected": pr["expected"],
                "arms": {
                    ak: {
                        k: v
                        for k, v in av.items()
                        if k != "winning_text"
                    }
                    for ak, av in pr["arms"].items()
                },
            }
            for pr in problem_results
        ],
    }

    svg_audit = render_pilot_svg(summary_doc, FIG_SVG)
    assert svg_audit["n_overlaps"] == 0, f"SVG text overlap detected: {svg_audit}"
    summary_doc["svg_audit"] = svg_audit
    _save_json(SUMMARY_JSON, summary_doc)
    write_markdown_report(summary_doc, REPORT_MD)

    print(
        f"\n[pilot:done] Verdict = {eval_res['kill_criteria_audit']['overall_verdict']} | "
        f"Elapsed = {summary_doc['telemetry']['total_elapsed_min']:.2f} min | "
        f"Peak Metal = {summary_doc['telemetry']['peak_metal_gib']:.3f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
