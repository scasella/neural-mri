"""Deterministic Okabe-Ito Publication Vector SVG Figure for Wave 5 (fig10).

ZERO-TORCH GUARANTEE: Pure Python stdlib + xml.etree.ElementTree validation.
Generates ``artifacts/wave5_publication/figures/fig10_wild_cot_triad_and_dark_v2.svg``:
  - Panel A: Wild Free-Form CoT Rollouts (Qwen3 x Granite conservation + Bivector/Loop vs
    Adversarial TF-IDF & Wild Parkinson's, alongside Wave 4 Steps 1-7 prefix-truncation proof).
  - Panel B: Signed 3-Regime ODE Order-Asymmetry Triad (Recency Overwrite vs Nonlinear
    Interaction Hysteresis vs First-Action Cliff Primacy across 240 RK4 episodes).
  - Panel C: 16-Pathway Split Dark-Proteome v2 Convergence & v1 -> v2 De-Confounding
    (5,000-perm norm-strata enrichment & TMEM106B / C*orf* resolution).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

from neural_mri.cellgemma import file_sha256
from neural_mri.wave5_publication import WAVE5_OUT_DIR

OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_DARK = "#1E293B"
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


def generate_fig10_wild_cot_triad_and_dark_v2(
    wild_cot: dict[str, Any],
    ode_triad: dict[str, Any],
    dark_v2: dict[str, Any],
    *,
    out_path: Path = WAVE5_OUT_DIR / "figures" / "fig10_wild_cot_triad_and_dark_v2.svg",
) -> dict[str, Any]:
    """Generate deterministic XML-valid Okabe-Ito Figure 10 SVG."""
    W, H = 1320, 490
    hw = wild_cot["headlines"]
    ho = ode_triad["headlines"]
    hd = dark_v2["headlines"]
    cb = dark_v2["dark_broad_convergence"]
    cc = dark_v2["dark_corf_only_convergence"]

    title = "Figure 10: Wild Free-Form CoT Bivectors, Signed ODE Primacy/Recency Triad & 16-Pathway Dark-Proteome v2"
    subtitle = (
        f"Wild CoT S^7 r={hw['wild_optima_s7_mean_r']:.3f} (z={hw['wild_optima_s7_z']:+.1f}) | "
        f"ODE Triad: bio {ho['bio_ode_recency_pct']:.1f}% rec, svc {ho['service_sim_interaction_pct']:.1f}% inter, "
        f"grid {ho['grid_ode_recency_pct']:.1f}% rec / {ho['grid_ode_primacy_pct']:.1f}% prim / {ho['grid_ode_interaction_pct']:.1f}% inter | "
        f"16-pw Dark C*orf* {hd['dark_corf_3way_n']}/218 ({hd['dark_corf_3way_fold']:.2f}x, p={hd['dark_corf_3way_p']:.1e})"
    )

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  .title { font: 700 17.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sub { font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .panel-title { font: 700 13px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .lbl { font: 500 10.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #334155; }",
        "  .val { font: 700 10.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .wval { font: 700 10.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #FFFFFF; }",
        "  .tiny { font: 500 9.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{OI_BG}" />',
        f'<text x="22" y="30" class="title">{escape(title)}</text>',
        f'<text x="22" y="48" class="sub">{escape(subtitle)}</text>',
    ]

    def _card(x: int, y: int, w: int, h: int, heading: str) -> None:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
        out.append(f'<text x="{x + 14}" y="{y + 22}" class="panel-title">{escape(heading)}</text>')

    # -------------------------------------------------------------------------
    # Panel A: Wild Free-Form CoT vs Adversarial TF-IDF & Steps 1-7 Truncation
    # -------------------------------------------------------------------------
    px, py, pw, ph = 20, 64, 435, 406
    _card(px, py, pw, ph, "A. Wild Free-Form CoT & Steps 1-7 Audit (OPTIMA vs Park.)")
    gx0, gy0, gw = px + 132, py + 44, 240
    a_bars = [
        ("W4 S1-7 3-wt OPT", hw["w4_steps17_pure3_optima_wr"] * 100.0, OI_BLUE),
        ("W4 S1-7 Park.", hw["w4_steps17_pure3_park_wr"] * 100.0, OI_SKY),
        ("Wild TF-IDF OPT", hw["wild_tfidf_optima_wr"] * 100.0, OI_SLATE),
        ("Wild TF-IDF Park.", hw["wild_tfidf_park_wr"] * 100.0, OI_VERMILION),
        ("Wild End-qT OPT", hw["wild_endpoint_optima_wr"] * 100.0, OI_ORANGE),
        ("Wild Biv-7 OPT", hw["wild_biv7_optima_cons_wr"] * 100.0, OI_GREEN),
        ("Wild Comb-8 OPT", hw["wild_comb8_optima_cons_wr"] * 100.0, "#0F766E"),
        ("Wild Biv-7 Park.", hw["wild_biv7_park_wr"] * 100.0, OI_PURPLE),
    ]
    row_h = 33
    # Neutral 42-58% band + 50% line
    x42 = gx0 + 0.42 * gw
    x50 = gx0 + 0.50 * gw
    x58 = gx0 + 0.58 * gw
    out.append(f'<rect x="{x42:.1f}" y="{gy0 - 6}" width="{x58 - x42:.1f}" height="{len(a_bars) * row_h + 6}" fill="#DCFCE7" opacity="0.55" />')
    out.append(f'<line x1="{x50:.1f}" y1="{gy0 - 6}" x2="{x50:.1f}" y2="{gy0 + len(a_bars) * row_h}" stroke="{OI_DARK}" stroke-dasharray="4,3" stroke-width="1.1" />')
    for tick in (0, 25, 50, 75, 100):
        tx = gx0 + (tick / 100.0) * gw
        out.append(f'<line x1="{tx:.1f}" y1="{gy0 - 4}" x2="{tx:.1f}" y2="{gy0 + len(a_bars) * row_h}" stroke="{OI_GRID}" stroke-width="0.8" />')
        out.append(f'<text x="{tx:.1f}" y="{gy0 + len(a_bars) * row_h + 14}" text-anchor="middle" class="tiny">{tick}%</text>')

    for idx, (lbl, val, col) in enumerate(a_bars):
        ry = gy0 + idx * row_h
        bw = max(1.0, (val / 100.0) * gw)
        out.append(f'<text x="{gx0 - 8}" y="{ry + 15}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        out.append(f'<rect x="{gx0}" y="{ry + 3}" width="{bw:.1f}" height="19" rx="3" fill="{col}" />')
        out.append(f'<text x="{gx0 + bw + 5:.1f}" y="{ry + 16}" class="val">{val:.1f}%</text>')

    # Callout footer inside Panel A
    ay_foot = gy0 + len(a_bars) * row_h + 30
    out.append(f'<rect x="{px + 14}" y="{ay_foot}" width="{pw - 28}" height="52" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(
        f'<text x="{px + 22}" y="{ay_foot + 17}" class="val">Wild OPTIMA Cross-Species Conservation (T &gt;= 4, 1k Scrambles):</text>'
    )
    out.append(
        f'<text x="{px + 22}" y="{ay_foot + 33}" class="tiny">S^7 Mean r_QG = {hw["wild_optima_s7_mean_r"]:.3f} (top {hw["wild_optima_s7_top_r"]:.3f}, z = {hw["wild_optima_s7_z"]:+.2f}) | OP0 Fixed-End r = {hw["wild_optima_op0_mean_r"]:.3f} (z = {hw["wild_optima_op0_z"]:+.2f})</text>'
    )
    out.append(
        f'<text x="{px + 22}" y="{ay_foot + 46}" class="tiny">Wave 4 Fixed-Scaffolding TF-IDF = {hw["w4_tfidf_full_optima_wr"]*100:.1f}% vs. Wild Free-Form TF-IDF = {hw["wild_tfidf_optima_wr"]*100:.1f}%</text>'
    )

    # -------------------------------------------------------------------------
    # Panel B: Signed 3-Regime ODE Order-Asymmetry Triad (240 RK4 Episodes)
    # -------------------------------------------------------------------------
    px2, py2, pw2, ph2 = 470, 64, 405, 406
    _card(px2, py2, pw2, ph2, "B. Signed 3-Regime ODE Triad (3,600 Pairs)")
    bx0, by0, bw2, bh2 = px2 + 52, py2 + 48, 326, 226
    for tick in (0, 25, 50, 75, 100):
        ty = by0 + bh2 - (tick / 100.0) * bh2
        out.append(f'<line x1="{bx0}" y1="{ty:.1f}" x2="{bx0 + bw2}" y2="{ty:.1f}" stroke="{OI_GRID}" stroke-width="0.9" />')
        out.append(f'<text x="{bx0 - 6}" y="{ty + 3.5:.1f}" text-anchor="end" class="tiny">{tick}%</text>')

    dom_specs = [
        ("bio_ode", "Overdamped", ho["bio_ode_r"], ho["bio_ode_recency_pct"], ho["bio_ode_interaction_pct"], ho["bio_ode_primacy_pct"]),
        ("service_sim", "Queue Cliff", ho["service_sim_r"], ho["service_sim_recency_pct"], ho["service_sim_interaction_pct"], ho["service_sim_primacy_pct"]),
        ("grid_ode", "Swing Primacy", ho["grid_ode_r"], ho["grid_ode_recency_pct"], ho["grid_ode_interaction_pct"], ho["grid_ode_primacy_pct"]),
    ]
    bar_w = 70
    gap = (bw2 - 3 * bar_w) / 4.0
    for i, (dname, sub_lbl, r_val, rec_p, int_p, pri_p) in enumerate(dom_specs):
        x_b = bx0 + gap + i * (bar_w + gap)
        y_cur = by0 + bh2
        segs = [
            (rec_p, OI_VERMILION, f"{rec_p:.1f}%"),
            (int_p, OI_GREEN, f"{int_p:.1f}%"),
            (pri_p, OI_BLUE, f"{pri_p:.1f}%"),
        ]
        for pct, col, txt_lbl in segs:
            if pct <= 0.05:
                continue
            sh = (pct / 100.0) * bh2
            y_cur -= sh
            out.append(f'<rect x="{x_b:.1f}" y="{y_cur:.1f}" width="{bar_w}" height="{sh:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="0.8" />')
            if sh >= 18:
                out.append(f'<text x="{x_b + bar_w / 2:.1f}" y="{y_cur + sh / 2 + 4:.1f}" text-anchor="middle" class="wval">{txt_lbl}</text>')
        out.append(f'<text x="{x_b + bar_w / 2:.1f}" y="{by0 + bh2 + 16}" text-anchor="middle" class="val">{dname}</text>')
        out.append(f'<text x="{x_b + bar_w / 2:.1f}" y="{by0 + bh2 + 29}" text-anchor="middle" class="tiny">{sub_lbl} (r={r_val:+.3f})</text>')

    # Legend + Triad summary box
    ly_b = by0 + bh2 + 44
    leg_items = [
        (OI_VERMILION, "Recency max(0,-r)^2"),
        (OI_GREEN, "Interaction (1-r^2)"),
        (OI_BLUE, "Primacy max(0,+r)^2"),
    ]
    lx = px2 + 18
    for col, txt in leg_items:
        out.append(f'<rect x="{lx}" y="{ly_b}" width="11" height="11" rx="2" fill="{col}" />')
        out.append(f'<text x="{lx + 15}" y="{ly_b + 9.5}" class="tiny">{txt}</text>')
        lx += 124

    out.append(f'<rect x="{px2 + 14}" y="{ly_b + 20}" width="{pw2 - 28}" height="46" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{px2 + 22}" y="{ly_b + 37}" class="val">Sign-Gated Variance Correction (grid_ode r = +0.5270 &gt; 0):</text>')
    out.append(f'<text x="{px2 + 22}" y="{ly_b + 54}" class="tiny">grid_ode has 0.0% recency &amp; 100.0% non-recency path dependence (27.8% primacy + 72.2% cliff).</text>')

    # -------------------------------------------------------------------------
    # Panel C: 16-Pathway Split Dark-Proteome v2 Convergence & De-Confounding
    # -------------------------------------------------------------------------
    px3, py3, pw3, ph3 = 890, 64, 410, 406
    _card(px3, py3, pw3, ph3, "C. 16-Pathway Dark-Proteome v2 (5k Strata Null)")
    cx0, cy0, cw = px3 + 114, py3 + 48, 222
    c_bars = [
        ("Broad V1<->V2", cb["v1_static_vs_v2_ple"]["rate"] * 100.0, cb["v1_static_vs_v2_ple"]["null_mean"] * 100.0, cb["v1_static_vs_v2_ple"]["fold_enrichment"], OI_BLUE),
        ("Broad V1<->V3", cb["v1_static_vs_v3_live"]["rate"] * 100.0, cb["v1_static_vs_v3_live"]["null_mean"] * 100.0, cb["v1_static_vs_v3_live"]["fold_enrichment"], OI_SKY),
        ("Broad V2<->V3", cb["v2_ple_vs_v3_live"]["rate"] * 100.0, cb["v2_ple_vs_v3_live"]["null_mean"] * 100.0, cb["v2_ple_vs_v3_live"]["fold_enrichment"], OI_ORANGE),
        ("Broad 3-Way", cb["three_way_unanimous"]["rate"] * 100.0, cb["three_way_unanimous"]["null_mean"] * 100.0, cb["three_way_unanimous"]["fold_enrichment"], OI_GREEN),
        ("C*orf* 3-Way", cc["three_way_unanimous"]["rate"] * 100.0, cc["three_way_unanimous"]["null_mean"] * 100.0, cc["three_way_unanimous"]["fold_enrichment"], OI_VERMILION),
    ]
    c_row_h = 44
    max_pct = 24.0
    for tick in (0, 5, 10, 15, 20):
        tx = cx0 + (tick / max_pct) * cw
        out.append(f'<line x1="{tx:.1f}" y1="{cy0 - 4}" x2="{tx:.1f}" y2="{cy0 + len(c_bars) * c_row_h}" stroke="{OI_GRID}" stroke-width="0.8" />')
        out.append(f'<text x="{tx:.1f}" y="{cy0 + len(c_bars) * c_row_h + 14}" text-anchor="middle" class="tiny">{tick}%</text>')

    for idx, (lbl, obs, nul, fold, col) in enumerate(c_bars):
        ry = cy0 + idx * c_row_h
        bo = max(1.0, (obs / max_pct) * cw)
        bn = max(1.0, (nul / max_pct) * cw)
        out.append(f'<text x="{cx0 - 8}" y="{ry + 18}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        out.append(f'<rect x="{cx0}" y="{ry + 4}" width="{bo:.1f}" height="14" rx="2.5" fill="{col}" />')
        out.append(f'<rect x="{cx0}" y="{ry + 20}" width="{bn:.1f}" height="10" rx="2" fill="{OI_SLATE}" opacity="0.45" />')
        out.append(f'<text x="{cx0 + bo + 5:.1f}" y="{ry + 15}" class="val">{obs:.2f}% ({fold:.2f}x)</text>')

    cy_foot = cy0 + len(c_bars) * c_row_h + 26
    out.append(f'<rect x="{px3 + 14}" y="{cy_foot}" width="{pw3 - 28}" height="82" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(
        f'<text x="{px3 + 22}" y="{cy_foot + 17}" class="val">16-Pathway Split (Lysosome vs Melanocyte + Spliceosome):</text>'
    )
    out.append(
        f'<text x="{px3 + 22}" y="{cy_foot + 33}" class="tiny">Broad: {hd["dark_broad_3way_n"]}/675 ({hd["dark_broad_3way_fold"]:.2f}x, z=+{hd["dark_broad_3way_z"]:.2f}, p={hd["dark_broad_3way_p"]:.1e}) | Perm ctrl: {hd["parkinsons_perm_3way_rate"]*100:.2f}%</text>'
    )
    out.append(
        f'<text x="{px3 + 22}" y="{cy_foot + 48}" class="tiny">C*orf*-only: {hd["dark_corf_3way_n"]}/218 ({hd["dark_corf_3way_fold"]:.2f}x, z=+{hd["dark_corf_3way_z"]:.2f}, p={hd["dark_corf_3way_p"]:.1e}) — up from 3.59x in v1</text>'
    )
    out.append(
        f'<text x="{px3 + 22}" y="{cy_foot + 63}" class="tiny">TMEM106B V2 Deep PLE resolves to Lysosome_Autophagy (breaks false v1 BMP_SMAD);</text>'
    )
    out.append(
        f'<text x="{px3 + 22}" y="{cy_foot + 76}" class="tiny">TMEM14C, TMEM258, TMEM140, TMEM158 &amp; C19ORF53 hold 3-way unanimous.</text>'
    )

    out.append("</svg>\n")
    return _write_and_validate_svg(out_path, "\n".join(out))


__all__ = ["generate_fig10_wild_cot_triad_and_dark_v2"]
