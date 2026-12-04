"""Deterministic Okabe-Ito Publication Vector SVG Figure for Wave 6B (fig12).

ZERO-TORCH GUARANTEE: Pure Python stdlib + xml.etree.ElementTree validation.
Generates ``artifacts/wave6_search_cot/figures/fig12_within_model_search_and_abort_control.svg``:
  - Panel (a): 100% Within-Model Search CoT Benchmark (Unseen OPTIMA & Wild Search Parkinson's:
    TF-IDF collapse once cross-generator confound is eliminated vs. Platonic Search Topology Law
    Consensus / Q->G / G->Q + Conditional-Null Gate #5 step-scaling de-confounding).
  - Panel (b): Online Prefix Early-Abort Compute Pareto Curve (tau in {0.25, 0.50, 0.75, 1.00}:
    % Reasoning Tokens Saved vs. Unseen OPTIMA Solve Accuracy across P0-P5).
  - Panel (c): Bilateral Zero-Shot Cross-Species Online Guard (Q->G and G->Q prefix early-abort
    within-pool AUROC & Iso-Compute Solve Rate at matched token budget B = 2x).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

from neural_mri.cellgemma import file_sha256
from neural_mri.wave6_search_cot import WAVE6B_OUT_DIR

OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_DARK = "#0F172A"
OI_SLATE = "#64748B"
OI_GRID = "#E2E8F0"
OI_BG = "#FFFFFF"
OI_CARD = "#F8FAFC"


def _write_and_validate_svg(out_path: Path, svg_text: str) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_text, encoding="utf-8")
    raw = out_path.read_bytes()
    root = ET.fromstring(raw)
    if not root.tag.endswith("svg"):
        raise RuntimeError(f"Invalid SVG root in {out_path}: {root.tag}")
    return {
        "path": str(out_path),
        "bytes": len(raw),
        "sha256": file_sha256(out_path),
        "xml_valid": True,
    }


def generate_fig12_within_model_search_and_abort_control(
    control_summary: dict[str, Any],
    *,
    out_path: Path = WAVE6B_OUT_DIR / "figures" / "fig12_within_model_search_and_abort_control.svg",
) -> dict[str, Any]:
    """Generate deterministic XML-valid Okabe-Ito Figure 12 SVG."""
    W, H = 1440, 560
    hl = control_summary["headlines"]
    g5 = control_summary["part1_conditional_null_gate5"]
    a3a = control_summary["part3_causal_online_early_abort"]["assay3a_pareto_by_tau"]
    a3b = control_summary["part3_causal_online_early_abort"]["assay3b_iso_compute_tau050"]

    title = "Figure 12: 100% Within-Model Search CoT Topology, Conditional-Null Gate #5 & Online Early-Abort Control"
    subtitle = (
        f"100.0% Same-Generator Pairs (N={hl['n_optima_pairs']} Unseen OPTIMA, N={hl['n_parkinsons_pairs']} Parkinson's, "
        f"N={hl['n_optima_pools']} OPTIMA Pools) | S7 Bivector r_QG={hl['optima_s7_mean_r']:.3f} (z={hl['optima_s7_z']:+.1f}) | "
        f"Gate #5 Raw Park {hl['gate5_raw_all_park_wr']*100:.1f}% -> LEACE+S7 {hl['gate5_clean_s7_park_wr']*100:.1f}% | "
        f"tau=0.50 Saves {hl['abort50_tokens_saved_pct']:.1f}% Tokens"
    )

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  .title { font: 700 17px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sub { font: 400 11px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .panel-title { font: 700 12.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sec-title { font: 700 10.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #1E293B; }",
        "  .lbl { font: 500 10px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #334155; }",
        "  .val { font: 700 9.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .tiny { font: 500 8.8px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{OI_BG}" />',
        f'<text x="20" y="28" class="title">{escape(title)}</text>',
        f'<text x="20" y="46" class="sub">{escape(subtitle)}</text>',
    ]

    def _card(x: int, y: int, w: int, h: int, heading: str) -> None:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
        out.append(f'<text x="{x + 12}" y="{y + 21}" class="panel-title">{escape(heading)}</text>')

    # =========================================================================
    # PANEL A: 100% Within-Model Search CoT & Gate #5 De-Confounding
    # =========================================================================
    _card(18, 60, 466, 482, "(a) 100% Within-Model Search CoT & Gate #5")

    ax_x0, ax_w = 152, 276
    out.append(f'<text x="30" y="99" class="sec-title">Unseen OPTIMA (N={hl["n_optima_pairs"]}) vs. Wild Search Parkinson\'s (N={hl["n_parkinsons_pairs"]})</text>')
    # Legend pills
    out.append(f'<rect x="30" y="108" width="11" height="9" rx="2" fill="{OI_BLUE}" />')
    out.append('<text x="45" y="116" class="tiny">Unseen OPTIMA Win-Rate (%)</text>')
    out.append(f'<rect x="205" y="108" width="11" height="9" rx="2" fill="{OI_ORANGE}" />')
    out.append('<text x="220" y="116" class="tiny">Parkinson\'s Bias (Ideal 50%)</text>')

    rows_a = [
        ("TF-IDF (1-2g)", hl["tfidf_optima_wr"] * 100.0, hl["tfidf_park_wr"] * 100.0, OI_SLATE),
        ("Surface (8-wt)", hl["surf_optima_wr"] * 100.0, hl["surf_park_wr"] * 100.0, OI_VERMILION),
        ("Endpoint (q_T)", hl["end_optima_wr"] * 100.0, hl["end_park_wr"] * 100.0, OI_SKY),
        ("Prefix-50 Topo", hl["topo50_optima_cons_wr"] * 100.0, hl["topo50_park_wr"] * 100.0, OI_BLUE),
        ("Prefix-50 Both-C", hl["topo50_optima_bc_wr"] * 100.0, hl["topo50_park_wr"] * 100.0, OI_GREEN),
        ("Prefix-75 Topo", hl["topo75_optima_cons_wr"] * 100.0, hl["topo75_park_wr"] * 100.0, OI_PURPLE),
        ("Full Topo (1.0)", hl["topo100_optima_cons_wr"] * 100.0, hl["topo100_park_wr"] * 100.0, OI_SKY),
    ]

    # 50% dashed reference line
    x50 = ax_x0 + 0.50 * ax_w
    y_top_a = 128
    row_h_a = 33
    out.append(f'<line x1="{x50:.1f}" y1="{y_top_a - 4}" x2="{x50:.1f}" y2="{y_top_a + len(rows_a) * row_h_a + 4}" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="3,3" />')
    out.append(f'<text x="{x50:.1f}" y="{y_top_a + len(rows_a) * row_h_a + 16}" text-anchor="middle" class="tiny">50% Chance</text>')

    for idx, (lbl, opt_v, pk_v, col) in enumerate(rows_a):
        ry = y_top_a + idx * row_h_a
        out.append(f'<text x="144" y="{ry + 15}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        w_opt = max(2.0, min(100.0, opt_v) / 100.0 * ax_w)
        w_pk = max(2.0, min(100.0, pk_v) / 100.0 * ax_w)
        out.append(f'<rect x="{ax_x0}" y="{ry + 1}" width="{w_opt:.1f}" height="10" rx="2" fill="{col}" />')
        out.append(f'<text x="{ax_x0 + w_opt + 5:.1f}" y="{ry + 10}" class="val">{opt_v:.1f}%</text>')
        out.append(f'<rect x="{ax_x0}" y="{ry + 13}" width="{w_pk:.1f}" height="8" rx="2" fill="{OI_ORANGE}" opacity="0.85" />')
        out.append(f'<text x="{ax_x0 + w_pk + 5:.1f}" y="{ry + 21}" class="tiny">{pk_v:.1f}%</text>')

    # Gate #5 callout box at bottom of Panel A
    g5_y = 392
    out.append(f'<rect x="28" y="{g5_y}" width="444" height="136" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.1" />')
    out.append(f'<text x="38" y="{g5_y + 18}" class="sec-title">Conditional-Null Gate #5: Prefix Step-Count Scaling Trap</text>')
    g5_rows = [
        ("Raw All-Pairs O(m^2)", g5["full_trace"]["raw_allpairs_r_vs_steps"], g5["full_trace"]["raw_allpairs_parkinsons"]["win_rate"] * 100.0, OI_VERMILION),
        ("Naive 1/(m-1) S7 (Over-Div)", g5["full_trace"]["naive_1_over_m_s7_r_vs_steps"], g5["full_trace"]["naive_1_over_m_s7_parkinsons"]["win_rate"] * 100.0, OI_ORANGE),
        ("Gate #5 Brownian S7+LEACE", g5["full_trace"]["brownian_leace_r_vs_steps"], g5["full_trace"]["brownian_leace_parkinsons"]["win_rate"] * 100.0, OI_GREEN),
        ("Gate #5 Prefix (tau=0.50)", g5["prefix_tau_050"]["brownian_leace_r_vs_steps"], g5["prefix_tau_050"]["brownian_leace_parkinsons"]["win_rate"] * 100.0, OI_GREEN),
    ]
    out.append(f'<text x="38" y="{g5_y + 36}" class="tiny">Formulation</text>')
    out.append(f'<text x="278" y="{g5_y + 36}" text-anchor="end" class="tiny">r(||Omega||, steps)</text>')
    out.append(f'<text x="458" y="{g5_y + 36}" text-anchor="end" class="tiny">Parkinson\'s (Ideal 50%)</text>')
    for gi, (glbl, rv, pkv, gcol) in enumerate(g5_rows):
        gy = g5_y + 54 + gi * 18
        out.append(f'<text x="38" y="{gy}" class="lbl">{escape(glbl)}</text>')
        out.append(f'<text x="278" y="{gy}" text-anchor="end" class="val" fill="{gcol}">{rv:+.3f}</text>')
        out.append(f'<text x="458" y="{gy}" text-anchor="end" class="val" fill="{gcol}">{pkv:.1f}%</text>')
    out.append(f'<text x="38" y="{g5_y + 128}" class="tiny">LEACE 8-confound max_cov: Q={hl["leace_qwen_max_cov"]:.1e}, G={hl["leace_granite_max_cov"]:.1e} (&lt; 1e-14)</text>')

    # =========================================================================
    # PANEL B: Online Prefix Early-Abort Compute Pareto Curve (tau sweep)
    # =========================================================================
    _card(496, 60, 466, 482, "(b) Online Early-Abort Compute Pareto (Assay 3A)")
    out.append(f'<text x="510" y="99" class="sec-title">Tokens Saved (%) vs. Unseen OPTIMA Top-1 Solve Rate (N={hl["n_optima_pools"]} pools)</text>')

    px0, py0, pw, ph = 556, 140, 386, 305
    out.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1" />')

    # Determine dynamic y-range cleanly spanning all policies
    taus = [("tau_025", "0.25"), ("tau_050", "0.50"), ("tau_075", "0.75"), ("tau_100", "1.00")]
    pol_defs = [
        ("P5_Platonic_Bivector_Kink_Guard", "P5 Bivector+Kink (Cons.)", OI_BLUE, "none", 2.6),
        ("P5_Single_Encoder_Self", "P5 Single-Encoder Self", OI_GREEN, "5,3", 2.1),
        ("P4_Platonic_Prefix_State_Guard", "P4 Prefix State q_tau", OI_PURPLE, "3,2", 1.8),
        ("P2_Confidence_Entropy_LogProb_Guard", "P2 Confidence (Ent/LP)", OI_VERMILION, "6,3", 1.9),
        ("P3_Surface_Length_Repetition_Guard", "P3 Surface Len/Rep", OI_ORANGE, "2,2", 1.7),
        ("P1_Random_Abort", "P1 Random Abort", OI_SLATE, "4,4", 1.6),
    ]
    all_y = [a3a["tau_050"]["P0_Unpruned_Baseline"]["top1_solve_rate"] * 100.0]
    all_x = [0.0]
    for tk, _ in taus:
        for pk, _, _, _, _ in pol_defs:
            all_y.append(a3a[tk][pk]["top1_solve_rate"] * 100.0)
            all_x.append(a3a[tk][pk]["tokens_saved_pct"])

    y_min = max(0.0, math.floor((min(all_y) - 6.0) / 5.0) * 5.0)
    y_max = min(100.0, math.ceil((max(all_y) + 8.0) / 5.0) * 5.0)
    if y_max - y_min < 20.0:
        y_max = min(100.0, y_min + 25.0)
    x_max = max(40.0, math.ceil((max(all_x) + 5.0) / 10.0) * 10.0)

    def _sx(x: float) -> float:
        return px0 + (x / max(x_max, 1.0)) * pw

    def _sy(y: float) -> float:
        return py0 + ph - ((y - y_min) / max(y_max - y_min, 1.0)) * ph

    # Grid lines
    for xv in range(0, int(x_max) + 1, 10):
        gx = _sx(float(xv))
        out.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="#F1F5F9" stroke-width="1" />')
        out.append(f'<text x="{gx:.1f}" y="{py0 + ph + 14}" text-anchor="middle" class="tiny">{xv}%</text>')
    y_step = 5 if (y_max - y_min) <= 35 else 10
    yv = int(y_min)
    while yv <= int(y_max):
        gy = _sy(float(yv))
        out.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="#F1F5F9" stroke-width="1" />')
        out.append(f'<text x="{px0 - 6}" y="{gy + 3:.1f}" text-anchor="end" class="tiny">{yv}%</text>')
        yv += y_step

    # Unpruned P0 horizontal baseline
    p0_y = a3a["tau_050"]["P0_Unpruned_Baseline"]["top1_solve_rate"] * 100.0
    out.append(f'<line x1="{px0}" y1="{_sy(p0_y):.1f}" x2="{px0 + pw}" y2="{_sy(p0_y):.1f}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="3,3" />')
    out.append(f'<text x="{px0 + pw - 4}" y="{_sy(p0_y) - 4:.1f}" text-anchor="end" class="tiny">P0 Unpruned ({p0_y:.1f}%)</text>')

    for pk, plbl, pcol, pdash, plw in pol_defs:
        pts = []
        for tk, tstr in taus:
            xv = a3a[tk][pk]["tokens_saved_pct"]
            yv_ = a3a[tk][pk]["top1_solve_rate"] * 100.0
            pts.append((_sx(xv), _sy(yv_), tstr))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        dash_attr = f' stroke-dasharray="{pdash}"' if pdash != "none" else ""
        out.append(f'<polyline fill="none" stroke="{pcol}" stroke-width="{plw}"{dash_attr} points="{poly}" />')
        for x, y, tstr in pts:
            r = 4.2 if pk == "P5_Platonic_Bivector_Kink_Guard" else 3.2
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{pcol}" stroke="#FFFFFF" stroke-width="0.9" />')
            if pk == "P5_Platonic_Bivector_Kink_Guard" and tstr in ("0.25", "0.50", "0.75"):
                out.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" class="tiny" fill="{OI_BLUE}">tau={tstr}</text>')

    out.append(f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 30}" text-anchor="middle" class="lbl">Reasoning Tokens Saved vs. Unpruned (%)</text>')
    out.append(f'<text x="514" y="{py0 + ph / 2:.1f}" text-anchor="middle" class="lbl" transform="rotate(-90 514 {py0 + ph / 2:.1f})">Top-1 Solve Rate (%)</text>')

    # Legend below plot in 2 columns
    for li, (_, plbl, pcol, pdash, _) in enumerate(pol_defs):
        col_i = li % 2
        row_i = li // 2
        lx = 512 + col_i * 222
        ly = 492 + row_i * 16
        dash_attr = f' stroke-dasharray="{pdash}"' if pdash != "none" else ""
        out.append(f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 18}" y2="{ly - 3}" stroke="{pcol}" stroke-width="2.2"{dash_attr} />')
        out.append(f'<text x="{lx + 24}" y="{ly}" class="tiny">{escape(plbl)}</text>')

    # =========================================================================
    # PANEL C: Bilateral Zero-Shot Online Guard & Iso-Compute Solve Lift (B=2x)
    # =========================================================================
    _card(974, 60, 448, 482, "(c) Bilateral 0-Shot Online Guard & Iso-Compute")

    # Top block: Assay 3A Prefix AUROC (tau=0.50) across policies & Q->G / G->Q
    out.append('<text x="988" y="99" class="sec-title">Prefix Early-Abort Ranking AUROC at tau = 0.50 (Within-Pool)</text>')
    auroc_rows = [
        ("P2 Confidence (Ent/LP)", hl["abort50_p2_auroc"], OI_VERMILION),
        ("P3 Surface (Len/Rep)", hl["abort50_p3_auroc"], OI_ORANGE),
        ("P4 Prefix State (q_tau)", hl["abort50_p4_auroc"], OI_PURPLE),
        ("P5 Bivector+Kink Cons.", hl["abort50_p5_auroc"], OI_BLUE),
        ("P5 Single-Encoder Self", hl["abort50_p5_self_auroc"], OI_GREEN),
        ("P5 0-Shot Q -> G", hl["abort50_p5_q2g_auroc"], OI_SKY),
        ("P5 0-Shot G -> Q", hl["abort50_p5_g2q_auroc"], OI_SKY),
    ]
    cx0, cw = 1138, 224
    cx50 = cx0 + 0.50 * cw
    y_au = 114
    out.append(f'<line x1="{cx50:.1f}" y1="{y_au - 2}" x2="{cx50:.1f}" y2="{y_au + len(auroc_rows) * 24 + 2}" stroke="#94A3B8" stroke-width="1" stroke-dasharray="3,3" />')
    for idx, (lbl, av, col) in enumerate(auroc_rows):
        ry = y_au + idx * 24
        bw = max(2.0, min(1.0, av) * cw)
        out.append(f'<text x="{cx0 - 8}" y="{ry + 12}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        out.append(f'<rect x="{cx0}" y="{ry + 2}" width="{bw:.1f}" height="13" rx="2" fill="{col}" />')
        out.append(f'<text x="{cx0 + bw + 5:.1f}" y="{ry + 12}" class="val">{av:.3f}</text>')

    # Bottom block: Assay 3B Iso-Compute Solve Rate (B = 2.0x matched tokens)
    y_iso_hdr = 310
    out.append(f'<text x="988" y="{y_iso_hdr}" class="sec-title">Assay 3B: Iso-Compute Solve Rate @ Matched Budget B = 2x</text>')
    iso_rows = [
        ("P0 Unpruned Baseline", a3b["P0_Unpruned_Baseline"]["iso_compute_solve_rate"] * 100.0, OI_SLATE),
        ("P1 Random Abort", a3b["P1_Random_Abort"]["iso_compute_solve_rate"] * 100.0, OI_SLATE),
        ("P2 Confidence Guard", a3b["P2_Confidence_Entropy_LogProb_Guard"]["iso_compute_solve_rate"] * 100.0, OI_VERMILION),
        ("P3 Surface Guard", a3b["P3_Surface_Length_Repetition_Guard"]["iso_compute_solve_rate"] * 100.0, OI_ORANGE),
        ("P4 Prefix State Guard", a3b["P4_Platonic_Prefix_State_Guard"]["iso_compute_solve_rate"] * 100.0, OI_PURPLE),
        ("P5 Bivector+Kink Cons.", a3b["P5_Platonic_Bivector_Kink_Guard"]["iso_compute_solve_rate"] * 100.0, OI_BLUE),
        ("P5 Single-Encoder Self", a3b["P5_Single_Encoder_Self"]["iso_compute_solve_rate"] * 100.0, OI_GREEN),
        ("P5 0-Shot Q->G / G->Q", 0.5 * (a3b["P5_Q_to_G_Zero_Shot_All"]["iso_compute_solve_rate"] + a3b["P5_G_to_Q_Zero_Shot_All"]["iso_compute_solve_rate"]) * 100.0, OI_SKY),
    ]
    y_is = 326
    for idx, (lbl, sv, col) in enumerate(iso_rows):
        ry = y_is + idx * 24
        bw = max(2.0, min(100.0, sv) / 100.0 * cw)
        out.append(f'<text x="{cx0 - 8}" y="{ry + 12}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        out.append(f'<rect x="{cx0}" y="{ry + 2}" width="{bw:.1f}" height="13" rx="2" fill="{col}" />')
        out.append(f'<text x="{cx0 + bw + 5:.1f}" y="{ry + 12}" class="val">{sv:.1f}%</text>')

    out.append(
        f'<text x="988" y="530" class="tiny">Iso-compute P5 vs P0 lift: {hl["iso_p5_vs_p0_pp"]:+.2f} pp (Wilcoxon p={hl["iso_p5_vs_p0_p"]:.2e}) | Verdict: {escape(hl["verdict"])}</text>'
    )
    out.append("</svg>")
    return _write_and_validate_svg(out_path, "\n".join(out) + "\n")


__all__ = ["generate_fig12_within_model_search_and_abort_control"]
