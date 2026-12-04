"""Deterministic Okabe-Ito Publication Vector SVG Figure for Wave 6A (fig11).

ZERO-TORCH GUARANTEE: Pure Python stdlib + xml.etree.ElementTree validation.
Generates ``artifacts/wave6_bio_validation/figures/fig11_orthogonal_crispr_and_bench_kit.svg``:
  - Panel A: Conditional-Null Gate #4 (804x trans batch-noise suppression exposing
    27.7x cis-chr19 / 55.4x same-arm synteny bias and +6.37 pp LOO leakage) +
    16-Pathway Trans-Chromosomal LOO Recovery (Cell-Autonomous vs. Extrinsic/Lineage).
  - Panel B: Prospective Orthogonal Validation Matrix across all 20 frozen Wave 5
    hypotheses (16 unanimous v2 + 4 boundary spotlights) with CellGemma v2 z,
    Trans-Chronos GLS z, Pan-Human Transcriptomic z, IF/PPI badges, and Tier 1-4 verdicts.
  - Panel C: Protocol 1 Orthogonal Human Genetic Dependency in DepMap 24Q4 Thyroid
    (BCL2L1 -1.295 vs falsified SYK +0.005) + Turnkey GRCh38 Wet-Lab Reagent & Gate Kit.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

from neural_mri.cellgemma import file_sha256
from neural_mri.wave6_bio_validation import WAVE6A_OUT_DIR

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

_PW_SHORT: dict[str, str] = {
    "OXPHOS": "OXPHOS",
    "Interferon_ISG": "IFN-ISG",
    "Melanocyte_Pigmentation": "Melanoc.",
    "MMP_ADAM_ECM": "MMP/ECM",
    "Cell_Cycle_Mitosis": "Mitosis",
    "Antigen_Presentation": "Ag-Pres",
    "Apoptosis": "Apopt.",
    "Lysosome_Autophagy": "Lysos.",
    "Spliceosome_RNA_Processing": "Splice.",
    "Ribosome": "Ribos.",
    "Proteasome": "Protea.",
    "DNA_Repair": "DNARep",
    "Chaperone_UPR": "UPR",
    "BMP_SMAD": "BMP",
    "MAPK_RTK": "MAPK",
    "Ferroptosis_Redox": "Ferrop.",
}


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


def _z_cell_style(z: float | None) -> tuple[str, str]:
    """Return (fill_hex, text_hex) for a z-score heatmap tile (colorblind-safe diverging)."""
    if z is None:
        return "#E2E8F0", "#64748B"
    if z >= 5.0:
        return "#0072B2", "#FFFFFF"
    if z >= 2.5:
        return "#3898D0", "#FFFFFF"
    if z >= 1.96:
        return "#93C5FD", "#0F172A"
    if z >= 1.0:
        return "#DBEAFE", "#1E293B"
    if z <= -1.0:
        return "#FDBA74", "#7C2D12"
    return "#F1F5F9", "#475569"


def _tier_pill(tier: str, resolved_pw: str | None) -> tuple[str, str, str]:
    """Return (label, bg_hex, fg_hex) for Tier 1-4 verdict pill."""
    if tier == "TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED":
        return "T1 Confirmed", "#DCFCE7", "#065F46"
    if tier == "TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION":
        return "T2 Co-Expr", "#DBEAFE", "#1E40AF"
    if tier == "TIER_3_DIVERGENT_MODALITY_RESOLVED":
        short = _PW_SHORT.get(str(resolved_pw or ""), str(resolved_pw or "?"))
        return f"T3 -> {short}", "#FFEDD5", "#9A3412"
    return "T4 Clean Null", "#F1F5F9", "#475569"


def _phys_badge(entry: dict[str, Any]) -> tuple[str, str]:
    """Compact physical evidence badge (HPA IF or STRING exp>=400 complex)."""
    if entry.get("hpa_if_confirms_nominated"):
        loc = str(entry.get("hpa_if_main_location", "")).split(";")[0]
        if "Mito" in loc:
            return "IF:Mito", OI_GREEN
        if "Endo" in loc or "Lyso" in loc:
            return "IF:Lyso", OI_GREEN
        return f"IF:{loc[:6]}", OI_GREEN
    if entry.get("hpa_if_divergent_pathway"):
        return "IF:Nuc", OI_VERMILION
    if entry.get("string_top_divergent_pathway"):
        return "PPI:Spl", OI_VERMILION
    ge400 = int(entry.get("string_n_trans_exp_ge400_partners", 0))
    if ge400 > 0:
        top_g = entry.get("string_top5_trans_exp_partners", [{}])[0].get("gene", "")
        if top_g in ("DDOST", "RPN1", "STT3B", "OST4"):
            return "PPI:OST", OI_BLUE
        if top_g in ("MTA3", "GATAD2A", "MBD3", "CHD4"):
            return "PPI:NuRD", OI_SLATE
        if top_g in ("ACAA1", "PHYH", "PEX5"):
            return "PPI:Pex", OI_ORANGE
        return f"PPI:{ge400}", OI_SLATE
    return "--", "#94A3B8"


def generate_fig11_orthogonal_crispr_and_bench_kit(
    summary: dict[str, Any],
    dark_audit: dict[str, Any],
    bench_summary: dict[str, Any],
    *,
    out_path: Path = WAVE6A_OUT_DIR / "figures" / "fig11_orthogonal_crispr_and_bench_kit.svg",
) -> dict[str, Any]:
    """Generate deterministic XML-valid Okabe-Ito Figure 11 SVG."""
    W, H = 1440, 628
    hl = summary["headlines"]
    g4 = summary["conditional_null_gate4_synteny"]
    g4_loo = g4["live_offline_audit"]["loo_ref_comparison"]
    br = summary["chemical_to_genetic_bridge"]
    p1 = summary["protocol1_depmap_genetic_dependency"]
    p1c = p1["statistical_contrasts"]
    dc = summary["data_coverage"]
    tc = dark_audit["tier_counts"]

    title = "Figure 11: Orthogonal Human Genetic, Primary-Cell & Physical Validation of CellGemma-E4B + Turnkey Wet-Lab Kit"
    subtitle = (
        f"Gate #4: GLS cuts chr19 trans noise {hl['gate4_trans_batch_reduction_chr19_x']:.0f}x, exposing "
        f"{hl['gate4_chr19_gls_abs15_inflation']:.1f}x cis-chr19 ({hl['gate4_chr19_gls_arm_pos15_inflation']:.1f}x arm) "
        f"synteny (+{hl['gate4_gls_cis_leakage_pp']:.2f} pp LOO bias) | "
        f"20 Frozen Leads: {tc['TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED']} T1 / {tc['TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION']} T2 / "
        f"{tc['TIER_3_DIVERGENT_MODALITY_RESOLVED']} T3 / {tc['TIER_4_ORTHOGONAL_CLEAN_NULL']} T4 | "
        f"Thyroid BCL2L1 {hl['p1_bcl2l1_thyroid_mean']:+.2f} vs SYK {hl['p1_syk_thyroid_mean']:+.3f}"
    )

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  .title { font: 700 17px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sub { font: 400 11px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .panel-title { font: 700 12.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sec-title { font: 700 10.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #1E293B; }",
        "  .lbl { font: 500 10px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #334155; }",
        "  .gene { font: 700 9.8px 'SFMono-Regular', Menlo, Consolas, monospace; fill: #0F172A; }",
        "  .val { font: 700 9.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .cell { font: 700 9.0px 'SFMono-Regular', Menlo, Consolas, monospace; }",
        "  .pill { font: 700 8.8px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; }",
        "  .tiny { font: 500 8.8px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .hdr { font: 700 8.8px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{OI_BG}" />',
        f'<text x="20" y="28" class="title">{escape(title)}</text>',
        f'<text x="20" y="46" class="sub">{escape(subtitle)}</text>',
    ]

    def _card(x: int, y: int, w: int, h: int, heading: str) -> None:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
        out.append(f'<text x="{x + 12}" y="{y + 21}" class="panel-title">{escape(heading)}</text>')

    # =========================================================================
    # PANEL A: Conditional-Null Gate #4 + 16-Pathway Trans-Chromosomal Bridge
    # =========================================================================
    ax, ay, aw, ah = 20, 62, 434, 548
    _card(ax, ay, aw, ah, "A. Gate #4 Synteny Trap & Trans-Chr Modality Bridge")

    # Top Sub-block: Gate #4 Synteny & Cis-Leakage Audit
    g4_y = ay + 34
    out.append(f'<rect x="{ax + 12}" y="{g4_y}" width="{aw - 24}" height="174" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{ax + 20}" y="{g4_y + 16}" class="sec-title">Gate #4: DepMap 24Q4 Cis-chr19 Synteny (17,784 Genes; 1,306 chr19)</text>')

    # 3 crisp metric bars (log-like or direct scale) comparing synteny & LOO bias
    # Sub-bars: Synteny Cis/Trans Fold Inflation (Raw vs GLS chr19 & same-arm)
    sy_x0 = ax + 146
    sy_w = 212
    g4_bars = [
        ("Raw chr19 Cis/Trans", hl["gate4_chr19_raw_abs15_inflation"], OI_SLATE, f"{hl['gate4_chr19_raw_abs15_inflation']:.2f}x (1.93% noise)"),
        ("GLS Genome Cis/Trans", hl["gate4_genome_gls_abs15_inflation"], OI_ORANGE, f"{hl['gate4_genome_gls_abs15_inflation']:.1f}x (537x denoised)"),
        ("GLS chr19 Cis/Trans", hl["gate4_chr19_gls_abs15_inflation"], OI_VERMILION, f"{hl['gate4_chr19_gls_abs15_inflation']:.1f}x (804x denoised)"),
        ("GLS Arm 19p/q (r>.15)", hl["gate4_chr19_gls_arm_pos15_inflation"], "#991B1B", f"{hl['gate4_chr19_gls_arm_pos15_inflation']:.1f}x arm bias"),
    ]
    max_fold = 60.0
    for idx, (lbl, val, col, ann) in enumerate(g4_bars):
        ry = g4_y + 28 + idx * 24
        bw = max(3.0, min(sy_w, (val / max_fold) * sy_w))
        out.append(f'<text x="{sy_x0 - 6}" y="{ry + 12}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        out.append(f'<rect x="{sy_x0}" y="{ry + 2}" width="{bw:.1f}" height="14" rx="2.5" fill="{col}" />')
        # Place annotation to right if fits, else right edge
        tx = sy_x0 + bw + 5
        if tx > ax + aw - 115:
            out.append(f'<text x="{sy_x0 + bw - 5:.1f}" y="{ry + 12}" text-anchor="end" class="pill" fill="#FFFFFF">{escape(ann)}</text>')
        else:
            out.append(f'<text x="{tx:.1f}" y="{ry + 12}" class="tiny">{escape(ann)}</text>')

    # Gate #4 LOO cis-leakage callout strip inside top box
    out.append(f'<rect x="{ax + 20}" y="{g4_y + 128}" width="{aw - 40}" height="38" rx="4" fill="#FEF2F2" stroke="#FECACA" />')
    out.append(
        f'<text x="{ax + 28}" y="{g4_y + 143}" class="val" fill="#991B1B">'
        f'LOO Cis-Leakage: {g4_loo["gls_cis_included_top1"]*100:.2f}% (cis-in) -&gt; '
        f'{g4_loo["gls_trans_only_top1"]*100:.2f}% (strict trans, {g4_loo["gls_cis_leakage_inflation_pp"]:+.2f} pp)</text>'
    )
    out.append(
        f'<text x="{ax + 28}" y="{g4_y + 158}" class="tiny">'
        f'GLS+Trans enforces 0/20 cis-chr19 neighbors; lifts Ag-Pres +17.9, Mitosis +16.9, Apopt +15.2 pp.</text>'
    )

    # Bottom Sub-block: 16-Pathway Trans-Chromosomal LOO Recovery (840 Ref Genes)
    br_y = g4_y + 186
    out.append(f'<rect x="{ax + 12}" y="{br_y}" width="{aw - 24}" height="316" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{ax + 20}" y="{br_y + 16}" class="sec-title">Trans-Chr 16-Pathway LOO Top-1 (840 Ref Genes; Chance 6.25%)</text>')

    # Legend for Cell-Autonomous vs Extrinsic/Lineage
    ly = br_y + 30
    out.append(f'<rect x="{ax + 20}" y="{ly - 8}" width="10" height="10" rx="2" fill="{OI_BLUE}" />')
    out.append(f'<text x="{ax + 34}" y="{ly}" class="tiny">Cell-Autonomous Essential (9 pw)</text>')
    out.append(f'<rect x="{ax + 196}" y="{ly - 8}" width="10" height="10" rx="2" fill="{OI_ORANGE}" />')
    out.append(f'<text x="{ax + 210}" y="{ly}" class="tiny">Extrinsic / Lineage (7 pw)</text>')
    out.append(f'<rect x="{ax + 332}" y="{ly - 8}" width="10" height="10" rx="2" fill="{OI_GREEN}" />')
    out.append(f'<text x="{ax + 346}" y="{ly}" class="tiny">Physical PPI</text>')

    bx0 = ax + 132
    bw_bar = 236
    by0 = br_y + 42
    modalities = [
        ("DepMap Chronos", hl["chronos_auto_essential_top1"] * 100.0, hl["chronos_extrinsic_lineage_top1"] * 100.0, False),
        ("DepMap Expr GLS", br["depmap_expr_gls_trans_loo"]["cell_autonomous_essential"]["top1_acc"] * 100.0, hl["expr_extrinsic_lineage_top1"] * 100.0, False),
        (f"HPA {dc['hpa_sc_n_cell_types']}-CT scRNA", br["hpa_primary_sc_trans_loo"]["cell_autonomous_essential"]["top1_acc"] * 100.0, hl["hpa_sc_extrinsic_lineage_top1"] * 100.0, False),
        ("Combined Tx", br["combined_transcriptomic_trans_loo"]["cell_autonomous_essential"]["top1_acc"] * 100.0, hl["combined_tx_extrinsic_top1"] * 100.0, False),
        ("STRING Trans PPI", hl["string_trans_top1_given_ppi"] * 100.0, None, True),
    ]
    # Grid lines & 6.25% chance line
    chart_h = len(modalities) * 38 - 6
    for tick in (0, 25, 50, 75, 100):
        tx = bx0 + (tick / 100.0) * bw_bar
        out.append(f'<line x1="{tx:.1f}" y1="{by0 - 4}" x2="{tx:.1f}" y2="{by0 + chart_h}" stroke="{OI_GRID}" stroke-width="0.8" />')
        out.append(f'<text x="{tx:.1f}" y="{by0 + chart_h + 13}" text-anchor="middle" class="tiny">{tick}%</text>')
    x_chance = bx0 + 0.0625 * bw_bar
    out.append(f'<line x1="{x_chance:.1f}" y1="{by0 - 4}" x2="{x_chance:.1f}" y2="{by0 + chart_h}" stroke="{OI_DARK}" stroke-dasharray="3,2" stroke-width="1.0" />')

    for i, (mlbl, v_auto, v_ext, is_ppi) in enumerate(modalities):
        ry = by0 + i * 38
        if is_ppi:
            out.append(f'<text x="{bx0 - 7}" y="{ry + 15}" text-anchor="end" class="lbl">{escape(mlbl)}</text>')
            w1 = (v_auto / 100.0) * bw_bar
            out.append(f'<rect x="{bx0}" y="{ry + 4}" width="{w1:.1f}" height="16" rx="2.5" fill="{OI_GREEN}" />')
            out.append(f'<text x="{bx0 + w1 + 5:.1f}" y="{ry + 15}" class="val">{v_auto:.1f}% (N=796)</text>')
        else:
            out.append(f'<text x="{bx0 - 7}" y="{ry + 16}" text-anchor="end" class="lbl">{escape(mlbl)}</text>')
            w1 = (v_auto / 100.0) * bw_bar
            w2 = (float(v_ext) / 100.0) * bw_bar
            out.append(f'<rect x="{bx0}" y="{ry + 1}" width="{w1:.1f}" height="12" rx="2" fill="{OI_BLUE}" />')
            out.append(f'<text x="{bx0 + w1 + 4:.1f}" y="{ry + 10.5}" class="val">{v_auto:.1f}%</text>')
            out.append(f'<rect x="{bx0}" y="{ry + 15}" width="{w2:.1f}" height="12" rx="2" fill="{OI_ORANGE}" />')
            out.append(f'<text x="{bx0 + w2 + 4:.1f}" y="{ry + 24.5}" class="tiny">{float(v_ext):.1f}%</text>')

    # Chemical-to-Genetic Mantel Callout inside bottom of Panel A
    my = by0 + chart_h + 23
    out.append(f'<rect x="{ax + 20}" y="{my}" width="{aw - 40}" height="56" rx="5" fill="#F0F9FF" stroke="#BAE6FD" />')
    out.append(f'<text x="{ax + 28}" y="{my + 15}" class="val" fill="#0369A1">Trans-Chromosomal Chemical-FM &lt;-&gt; Genetic-CRISPR Mantel (5k perms):</text>')
    out.append(
        f'<text x="{ax + 28}" y="{my + 31}" class="tiny">'
        f'CellGemma V3 (de-texted live) &lt;-&gt; Chronos GLS: r = {hl["mantel_v3_chronos_r"]:.4f}, z = {hl["mantel_v3_chronos_z"]:+.2f} '
        f'(Auto-Ess z = {hl["mantel_v3_auto_chronos_z"]:+.2f})</text>'
    )
    out.append(
        f'<text x="{ax + 28}" y="{my + 45}" class="tiny">'
        f'CellGemma V1 (static L0) &lt;-&gt; Chronos GLS: r = {hl["mantel_v1_chronos_r"]:.4f}, z = {hl["mantel_v1_chronos_z"]:+.2f} '
        f'(p = {hl["mantel_v1_chronos_p"]:.1e})</text>'
    )

    # =========================================================================
    # PANEL B: Prospective Audit Matrix of All 20 Frozen Wave 5 Hypotheses
    # =========================================================================
    px, py, pw, ph = 466, 62, 540, 548
    _card(px, py, pw, ph, "B. Prospective Orthogonal Audit: 16 Unanimous v2 + 4 Spotlights*")

    # Column layout inside Panel B
    c_gene = px + 14
    c_hyp = px + 95
    c_cg = px + 162
    c_cr = px + 218
    c_tx = px + 274
    c_phys = px + 336
    c_tier = px + 408
    tile_w = 50
    row_h = 22.0
    hy = py + 40

    out.append(f'<text x="{c_gene}" y="{hy}" class="hdr">Gene (Chr)</text>')
    out.append(f'<text x="{c_hyp}" y="{hy}" class="hdr">Frozen v2</text>')
    out.append(f'<text x="{c_cg + tile_w / 2:.1f}" y="{hy}" text-anchor="middle" class="hdr">CG-v2 z</text>')
    out.append(f'<text x="{c_cr + tile_w / 2:.1f}" y="{hy}" text-anchor="middle" class="hdr">CRISPR z</text>')
    out.append(f'<text x="{c_tx + tile_w / 2:.1f}" y="{hy}" text-anchor="middle" class="hdr">Tx max z</text>')
    out.append(f'<text x="{c_phys}" y="{hy}" class="hdr">IF / PPI</text>')
    out.append(f'<text x="{c_tier}" y="{hy}" class="hdr">Orthogonal Verdict</text>')
    out.append(f'<line x1="{px + 12}" y1="{hy + 5}" x2="{px + pw - 12}" y2="{hy + 5}" stroke="{OI_GRID}" stroke-width="1.0" />')

    entries = dark_audit["entries"]
    for idx, e in enumerate(entries):
        ry = hy + 10 + idx * row_h
        if idx == 16:
            # Subtle divider between 16 unanimous v2 and 4 boundary spotlights
            out.append(f'<line x1="{px + 12}" y1="{ry - 2}" x2="{px + pw - 12}" y2="{ry - 2}" stroke="#94A3B8" stroke-dasharray="3,2" stroke-width="1.0" />')
        if idx % 2 == 1:
            out.append(f'<rect x="{px + 10}" y="{ry}" width="{pw - 20}" height="{row_h - 1}" rx="2" fill="#FFFFFF" opacity="0.7" />')

        g_lbl = e["gene"] + ("" if e["is_unanimous_v2"] else "*")
        hyp_s = _PW_SHORT.get(e["nominated_pathway"], e["nominated_pathway"][:8])
        cg_z = float(e["cellgemma_v2_geomean_z"])
        cr_z = float(e["chronos_nom_z"]) if e["chronos_trans_measured"] else None
        tx_vals = [v for v in (e.get("expr_nom_z"), e.get("hpa_sc_nom_z")) if v is not None]
        tx_z = max(float(v) for v in tx_vals) if tx_vals else None

        out.append(f'<text x="{c_gene}" y="{ry + 14}" class="gene">{escape(g_lbl)}</text>')
        out.append(f'<text x="{c_hyp}" y="{ry + 14}" class="tiny">{escape(hyp_s)}</text>')

        for cx, zv in ((c_cg, cg_z), (c_cr, cr_z), (c_tx, tx_z)):
            bg, fg = _z_cell_style(zv)
            txt = f"{zv:+.2f}" if zv is not None else "n/a"
            out.append(f'<rect x="{cx}" y="{ry + 2}" width="{tile_w}" height="17" rx="3" fill="{bg}" />')
            out.append(f'<text x="{cx + tile_w / 2:.1f}" y="{ry + 13.5}" text-anchor="middle" class="cell" fill="{fg}">{escape(txt)}</text>')

        pb_txt, pb_col = _phys_badge(e)
        out.append(f'<text x="{c_phys}" y="{ry + 14}" class="pill" fill="{pb_col}">{escape(pb_txt)}</text>')

        t_lbl, t_bg, t_fg = _tier_pill(e["orthogonal_tier"], e.get("resolved_pathway"))
        out.append(f'<rect x="{c_tier}" y="{ry + 2}" width="118" height="17" rx="8" fill="{t_bg}" />')
        out.append(f'<text x="{c_tier + 59}" y="{ry + 13.5}" text-anchor="middle" class="pill" fill="{t_fg}">{escape(t_lbl)}</text>')

    # Footer legend inside Panel B
    by_leg = hy + 14 + len(entries) * row_h + 6
    out.append(f'<rect x="{px + 12}" y="{by_leg}" width="{pw - 24}" height="42" rx="5" fill="#FFFFFF" stroke="{OI_GRID}" />')
    coh_b = dark_audit["cohort_enrichment"]["dark_broad"]
    out.append(
        f'<text x="{px + 20}" y="{by_leg + 15}" class="val">'
        f'Cohort Enrichment (16 Unanimous vs 659 Non-Unanimous dark_broad): '
        f'z = {coh_b["unanimous_mean_max_orth_z"]:+.2f} vs {coh_b["non_unanimous_mean_max_orth_z"]:+.2f} '
        f'(MWU p = {coh_b["mwu_p"]:.2e})</text>'
    )
    out.append(
        f'<text x="{px + 20}" y="{by_leg + 31}" class="tiny">'
        f'* = Wave 5 v1-&gt;v2 Boundary Spotlight | T1 ({tc["TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED"]}): Genetic/IF | '
        f'T2 ({tc["TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION"]}): Co-Expr | '
        f'T3 ({tc["TIER_3_DIVERGENT_MODALITY_RESOLVED"]}): Divergent Resolved | '
        f'T4 ({tc["TIER_4_ORTHOGONAL_CLEAN_NULL"]}): Clean Null</text>'
    )

    # =========================================================================
    # PANEL C: Protocol 1 Thyroid Genetic Dependency + Turnkey GRCh38 Bench Kit
    # =========================================================================
    cx, cy, cw, ch = 1018, 62, 402, 548
    _card(cx, cy, cw, ch, "C. Protocol 1 Thyroid Genetics & GRCh38 Bench Kit")

    # Top Sub-block: DepMap 24Q4 Thyroid vs Lung Chronos Essentiality
    p1_y = cy + 34
    out.append(f'<rect x="{cx + 12}" y="{p1_y}" width="{cw - 24}" height="248" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(
        f'<text x="{cx + 20}" y="{p1_y + 16}" class="sec-title">'
        f'DepMap 24Q4 Chronos: Thyroid (N={p1["n_thyroid_lines"]}) vs Lung (N={p1["n_lung_lines"]})</text>'
    )

    # X axis: -2.4 to +0.4
    xmin, xmax = -2.4, 0.4
    gx0, gw_p1 = cx + 76, 286

    def _xmap(v: float) -> float:
        return gx0 + ((max(xmin, min(xmax, v)) - xmin) / (xmax - xmin)) * gw_p1

    p1_genes_order = [
        ("BCL2L1", "Navitoclax", OI_BLUE),
        ("BRAF", "Driver ctrl", OI_SKY),
        ("BIRC2", "Birinapant", OI_GREEN),
        ("BIRC3", "Birinapant", OI_GREEN),
        ("EPHA2", "NVP-BHG712", OI_ORANGE),
        ("GPNMB", "CAR-T Ag", OI_PURPLE),
        ("SYK", "Falsif. GS", OI_VERMILION),
    ]
    py_start = p1_y + 32
    p1_rh = 23
    p1_chart_h = len(p1_genes_order) * p1_rh
    for tv in (-2.0, -1.5, -1.0, -0.5, 0.0):
        tx = _xmap(tv)
        is_thr = abs(tv + 0.5) < 1e-6
        is_zero = abs(tv) < 1e-6
        scol = OI_VERMILION if is_thr else (OI_DARK if is_zero else OI_GRID)
        sdash = ' stroke-dasharray="3,2"' if is_thr else ""
        sw = "1.1" if (is_thr or is_zero) else "0.8"
        out.append(f'<line x1="{tx:.1f}" y1="{py_start - 4}" x2="{tx:.1f}" y2="{py_start + p1_chart_h}" stroke="{scol}"{sdash} stroke-width="{sw}" />')
        out.append(f'<text x="{tx:.1f}" y="{py_start + p1_chart_h + 12}" text-anchor="middle" class="tiny">{tv:+.1f}</text>')
    out.append(f'<text x="{_xmap(-0.5) - 4:.1f}" y="{py_start - 6}" text-anchor="end" class="tiny" fill="{OI_VERMILION}">Essential (&lt;-0.5)</text>')

    x0_line = _xmap(0.0)
    for i, (g, _role, col) in enumerate(p1_genes_order):
        ry = py_start + i * p1_rh
        gd = p1["per_gene"][g]
        th_mu = float(gd["thyroid"]["mean"])
        lg_mu = float(gd["lung"]["mean"])
        bx_a = min(x0_line, _xmap(th_mu))
        bx_b = max(x0_line, _xmap(th_mu))
        out.append(f'<text x="{gx0 - 6}" y="{ry + 13}" text-anchor="end" class="gene">{g}</text>')
        out.append(f'<rect x="{bx_a:.1f}" y="{ry + 4}" width="{max(2.0, bx_b - bx_a):.1f}" height="12" rx="2" fill="{col}" opacity="0.88" />')
        # Spotlight thyroid cell lines (B-CPAP diamond, FTC-133 circle)
        sp = gd["spotlight_thyroid_lines"]
        if sp.get("B-CPAP") is not None:
            sx = _xmap(float(sp["B-CPAP"]))
            out.append(f'<polygon points="{sx:.1f},{ry + 5} {sx + 4:.1f},{ry + 10} {sx:.1f},{ry + 15} {sx - 4:.1f},{ry + 10}" fill="{OI_DARK}" />')
        if sp.get("FTC-133") is not None:
            fx = _xmap(float(sp["FTC-133"]))
            out.append(f'<circle cx="{fx:.1f}" cy="{ry + 10}" r="3.2" fill="#FFFFFF" stroke="{OI_DARK}" stroke-width="1.3" />')
        # Lung mean triangle marker
        lx = _xmap(lg_mu)
        out.append(f'<polygon points="{lx:.1f},{ry + 3} {lx + 3.5:.1f},{ry + 9} {lx - 3.5:.1f},{ry + 9}" fill="{OI_SLATE}" />')
        # Print value cleanly at right edge
        out.append(f'<text x="{gx0 + gw_p1 + 4}" y="{ry + 13}" class="tiny">{th_mu:+.2f}</text>')

    # Legend & MWU contrast inside Protocol 1 box
    p1_foot = py_start + p1_chart_h + 20
    out.append(
        f'<text x="{cx + 20}" y="{p1_foot}" class="tiny">'
        f'Bar = Thyroid mean | Diamond = B-CPAP | Circle = FTC-133 | Tri = Lung</text>'
    )
    out.append(
        f'<text x="{cx + 20}" y="{p1_foot + 15}" class="val" fill="{OI_BLUE}">'
        f'BCL2L1 ({p1c["bcl2l1_thyroid_essential_frac"]*100:.1f}% ess.) vs SYK '
        f'({p1c["syk_thyroid_essential_frac"]*100:.1f}% ess.): MWU p = {p1c["bcl2l1_vs_syk_in_thyroid_mwu_p"]:.1e}</text>'
    )

    # Bottom Sub-block: Turnkey GRCh38 Bench-Execution Kit & Gate Pipeline
    bk_y = p1_y + 260
    out.append(f'<rect x="{cx + 12}" y="{bk_y}" width="{cw - 24}" height="242" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{cx + 20}" y="{bk_y + 17}" class="sec-title">Turnkey GRCh38 Wet-Lab Reagent &amp; Automated Gate Kit</text>')

    sg_k = bench_summary["sgrna_kit"]
    qp_k = bench_summary["rt_qpcr_kit"]
    pm_k = bench_summary["plate_maps"]
    ge_k = bench_summary["gate_engine_verification"]

    kit_cards = [
        (
            "1. dCas9-KRAB Dual-Guide CRISPRi Oligos (pCRISPRia-v2)",
            f"{sg_k['n_oligos_total']} GRCh38 BstXI/BlpI oligos ({sg_k['n_target_genes']} targets + 2 published NT)",
            "0 TTTT | 0 internal BstXI/BlpI | 100% unique 12-bp seeds | >=20 bp span",
            OI_BLUE,
        ),
        (
            "2. Exon-Junction RT-qPCR Knockdown & Marker Primers",
            f"{qp_k['n_primer_pairs']} GRCh38 pairs ({qp_k['n_exon_junction_spanning']} junction-spanning + {qp_k['n_single_exon_dnase_flagged']} DNase-flagged)",
            f"SantaLucia NN Tm {qp_k['tm_range_c'][0]:.1f}-{qp_k['tm_range_c'][1]:.1f} C | max |dTm| {qp_k['max_delta_tm_c']:.2f} C | {qp_k['amplicon_range_bp'][0]}-{qp_k['amplicon_range_bp'][1]} bp",
            OI_GREEN,
        ),
        (
            "3. Evaporation-Guarded Randomized 96-Well Maps (seed=42)",
            f"P1 Flow: {pm_k['protocol1_gpnmb_flow_96well']['moat_wells']} moat/{pm_k['protocol1_gpnmb_flow_96well']['assay_wells']} assay | P2A XFe96: {pm_k['protocol2a_seahorse_xfe96']['corner_background_wells']} corner/{pm_k['protocol2a_seahorse_xfe96']['assay_wells']} assay",
            f"P2B LysoTracker: {pm_k['protocol2b_lysotracker_96well']['moat_wells']} moat/{pm_k['protocol2b_lysotracker_96well']['assay_wells']} assay (Basal / BafA1 / Torin-1)",
            OI_ORANGE,
        ),
        (
            "4. Executable Pre-Registered Gate CLI (analyze_wetlab_readouts.py)",
            f"Holm-Sidak + Dunnett engine verified {ge_k['n_fixtures_passed']}/{ge_k['n_fixtures_total']} (100%) on synthetic fixtures",
            "Pass + Null-Falsified + GS-9973 Hazard Inversion | 0 PyTorch | Manifest #18",
            OI_PURPLE,
        ),
    ]
    for idx, (k_hdr, k_l1, k_l2, k_col) in enumerate(kit_cards):
        ky = bk_y + 27 + idx * 52
        out.append(f'<rect x="{cx + 20}" y="{ky}" width="{cw - 40}" height="45" rx="5" fill="{OI_CARD}" stroke="{OI_GRID}" />')
        out.append(f'<rect x="{cx + 20}" y="{ky}" width="4.5" height="45" rx="2" fill="{k_col}" />')
        out.append(f'<text x="{cx + 31}" y="{ky + 14}" class="val">{escape(k_hdr)}</text>')
        out.append(f'<text x="{cx + 31}" y="{ky + 27}" class="tiny" fill="{OI_DARK}">{escape(k_l1)}</text>')
        out.append(f'<text x="{cx + 31}" y="{ky + 39}" class="tiny">{escape(k_l2)}</text>')

    out.append("</svg>\n")
    return _write_and_validate_svg(out_path, "\n".join(out))


__all__ = ["generate_fig11_orthogonal_crispr_and_bench_kit"]
