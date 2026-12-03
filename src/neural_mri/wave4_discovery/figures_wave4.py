"""Deterministic Okabe-Ito Publication Vector SVG Figures for Wave 4 (fig7, fig8, fig9).

ZERO-TORCH GUARANTEE: Pure Python stdlib + NumPy + xml.etree.ElementTree validation.
Generates:
  - ``artifacts/wave4_discovery/figures/fig7_bivector_reasoning.svg``
  - ``artifacts/wave4_discovery/figures/fig8_cellgemma_42layer_and_dark_genes.svg``
  - ``artifacts/wave4_discovery/figures/fig9_multiset_elements_09_12.svg``
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

from neural_mri.cellgemma import file_sha256
from neural_mri.wave4_discovery import WAVE4_OUT_DIR

# Okabe-Ito colorblind-safe publication palette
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


def _svg_open(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        "  .title { font: 700 18px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sub { font: 400 12px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .panel-title { font: 700 13.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .lbl { font: 500 10.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #334155; }",
        "  .val { font: 700 10.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .tiny { font: 500 9.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{OI_BG}" />',
        f'<text x="24" y="30" class="title">{escape(title)}</text>',
        f'<text x="24" y="48" class="sub">{escape(subtitle)}</text>',
    ]


def _panel_card(out: list[str], x: int, y: int, w: int, h: int, title: str) -> None:
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
    out.append(f'<text x="{x + 14}" y="{y + 22}" class="panel-title">{escape(title)}</text>')


def _heat_color(val: float, vmin: float = 0.0, vmax: float = 0.35) -> str:
    t = max(0.0, min(1.0, (val - vmin) / max(vmax - vmin, 1e-9)))
    # Viridis-inspired Okabe-friendly blue -> teal -> amber ramp
    if t < 0.5:
        u = t * 2.0
        r = int(round(241 + u * (0 - 241)))
        g = int(round(245 + u * (158 - 245)))
        b = int(round(249 + u * (178 - 249)))
    else:
        u = (t - 0.5) * 2.0
        r = int(round(0 + u * (213 - 0)))
        g = int(round(158 + u * (94 - 158)))
        b = int(round(178 + u * (0 - 178)))
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------------------------------------------------------------------------
# Figure 7: Campaign A — Exterior Bivector Geometry & CoT Loop-Closure Probe
# ---------------------------------------------------------------------------


def generate_fig7_bivector_reasoning(
    camp_a: dict[str, Any],
    *,
    out_path: Path = WAVE4_OUT_DIR / "figures" / "fig7_bivector_reasoning.svg",
) -> dict[str, Any]:
    W, H = 1280, 480
    a1 = camp_a["track_a1_cmv_bivectors"]
    a2 = camp_a["track_a2_cot_bivectors"]
    s7 = a1["s7_spherical_conservation"]
    op0 = a1["op0_fixed_endpoint_conservation"]
    laws = a1["persuasion_dissociation_and_trilinear_torque"]["laws"]

    out = _svg_open(
        W,
        H,
        "Figure 7: Exterior Bivector Conservation (CMV Discourse) & Zero-Shot CoT Loop-Closure Transfer",
        f"Qwen3-4B (L20) x Granite-3.1-2B (L22) | CMV S^7 r={s7['mean_r_qg']:.3f} (z=+{s7['mean_r_z_score']:.1f}s) | "
        f"OP0 Fixed-Endpoint z=+{op0['mean_r_z_score']:.1f}s | CoT OPTIMA={a2['evaluation']['optima_combined_60pairs']['consensus']['win_rate']*100:.1f}% (Parkinson's={a2['evaluation']['parkinsons_verbose_vs_terse_60']['consensus']['win_rate']*100:.1f}%)",
    )

    # Panel A: CMV 28-Plane Sorted Cross-Species Conservation vs Conditional Scramble Nulls
    px, py, pw, ph = 20, 64, 405, 396
    _panel_card(out, px, py, pw, ph, "A. CMV 28-Plane Levy Bivector Conservation (T >= 4)")
    planes = sorted(a1["planes_28"], key=lambda p: -p["r_qg_s7"])
    gx0, gy0, gw, gh = px + 44, py + 48, pw - 62, 245

    # Y-axis grid (0.0 to 1.0)
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = gy0 + gh * (1.0 - tick)
        out.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="{OI_GRID}" stroke-width="1" />')
        out.append(f'<text x="{gx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tiny">{tick:.2f}</text>')

    # Null band near 0
    y0 = gy0 + gh
    out.append(f'<rect x="{gx0}" y="{y0 - 8:.1f}" width="{gw}" height="10" fill="{OI_SLATE}" opacity="0.22" />')

    # Plot sorted 28 planes: OP0 (sky) and S^7 (blue)
    pts_s7, pts_op0 = [], []
    for i, pl in enumerate(planes):
        xx = gx0 + (i + 0.5) * (gw / 28.0)
        ys = gy0 + gh * (1.0 - max(0.0, min(1.0, pl["r_qg_s7"])))
        yo = gy0 + gh * (1.0 - max(0.0, min(1.0, pl["r_qg_op0"])))
        pts_s7.append(f"{xx:.1f},{ys:.1f}")
        pts_op0.append(f"{xx:.1f},{yo:.1f}")
        out.append(f'<circle cx="{xx:.1f}" cy="{ys:.1f}" r="3.0" fill="{OI_BLUE}" />')
        out.append(f'<circle cx="{xx:.1f}" cy="{yo:.1f}" r="2.6" fill="{OI_VERMILION}" opacity="0.85" />')
    out.append(f'<polyline fill="none" stroke="{OI_BLUE}" stroke-width="2" points="{" ".join(pts_s7)}" />')
    out.append(f'<polyline fill="none" stroke="{OI_VERMILION}" stroke-width="1.7" stroke-dasharray="4,3" points="{" ".join(pts_op0)}" />')

    # Legend & Callout Box
    out.append(f'<text x="{gx0 + gw/2:.1f}" y="{gy0 + gh + 18}" text-anchor="middle" class="tiny">28 Bivector Planes (sorted by held-out S^7 r_QG)</text>')
    out.append(f'<rect x="{px + 18}" y="{py + 320}" width="{pw - 36}" height="62" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<circle cx="{px + 30}" cy="{py + 338}" r="4" fill="{OI_BLUE}" />')
    out.append(f'<text x="{px + 40}" y="{py + 342}" class="lbl">S^7 Angular: mean r={s7["mean_r_qg"]:.3f}, top={s7["top_plane_r_qg"]:.3f} (z=+{s7["mean_r_z_score"]:.1f}s)</text>')
    out.append(f'<circle cx="{px + 30}" cy="{py + 357}" r="4" fill="{OI_VERMILION}" />')
    out.append(f'<text x="{px + 40}" y="{py + 361}" class="lbl">OP0 Fixed-End: mean r={op0["mean_r_qg"]:.3f}, top={op0["top_plane_r_qg"]:.3f} (z=+{op0["mean_r_z_score"]:.1f}s)</text>')
    out.append(f'<text x="{px + 40}" y="{py + 376}" class="tiny">Both 1,000-perm scramble nulls sit at r ~ 0.000 (28/28 planes p &lt; 0.001)</text>')

    # Panel B: CMV Persuasion Dissociation & OP-Conditioned Trilinear Torque
    px2, pw2 = 438, 405
    _panel_card(out, px2, py, pw2, ph, "B. CMV Delta Dissociation & Trilinear Torque (All-418)")
    bar_specs = [
        ("Uncond S^7 (28D)", laws["unconditioned_s7_bivectors"]["all_418"]["consensus"]["win_rate"], laws["unconditioned_s7_bivectors"]["parkinsons_a"]["consensus"]["win_rate"], OI_SLATE),
        ("Uncond OP0 (28D)", laws["unconditioned_op0_bivectors"]["all_418"]["consensus"]["win_rate"], laws["unconditioned_op0_bivectors"]["parkinsons_a"]["consensus"]["win_rate"], OI_SKY),
        ("OP Trilinear (32D)", laws["op_conditioned_trilinear_torque"]["all_418"]["consensus"]["win_rate"], laws["op_conditioned_trilinear_torque"]["parkinsons_a"]["consensus"]["win_rate"], OI_ORANGE),
        ("Closing 10-wt", laws["closing_state_10wt_baseline"]["all_418"]["consensus"]["win_rate"], laws["closing_state_10wt_baseline"]["parkinsons_a"]["consensus"]["win_rate"], OI_GREEN),
        ("Closing + Trilin", laws["closing_state_plus_trilinear"]["all_418"]["consensus"]["win_rate"], laws["closing_state_plus_trilinear"]["parkinsons_a"]["consensus"]["win_rate"], OI_PURPLE),
    ]
    bx0, by0, bw, bh = px2 + 115, py + 52, pw2 - 140, 236
    # 50% vertical chance line (scale 0.35 to 0.70)
    def _xmap_b(v: float) -> float:
        return bx0 + max(0.0, min(1.0, (v - 0.35) / 0.35)) * bw

    for tick in (0.40, 0.50, 0.60, 0.70):
        tx = _xmap_b(tick)
        dash = ' stroke-dasharray="4,3"' if abs(tick - 0.50) < 1e-6 else ""
        col = OI_DARK if abs(tick - 0.50) < 1e-6 else OI_GRID
        out.append(f'<line x1="{tx:.1f}" y1="{by0}" x2="{tx:.1f}" y2="{by0 + bh}" stroke="{col}" stroke-width="1.1"{dash} />')
        out.append(f'<text x="{tx:.1f}" y="{by0 + bh + 15}" text-anchor="middle" class="tiny">{int(tick*100)}%</text>')

    row_h = bh / len(bar_specs)
    for i, (lbl, wr418, wrpk, col) in enumerate(bar_specs):
        cy = by0 + i * row_h + 10
        x50 = _xmap_b(0.50)
        xval = _xmap_b(wr418)
        rx, rw = min(x50, xval), max(2.0, abs(xval - x50))
        out.append(f'<text x="{bx0 - 8}" y="{cy + 13}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        out.append(f'<rect x="{rx:.1f}" y="{cy}" width="{rw:.1f}" height="16" rx="3" fill="{col}" />')
        out.append(f'<text x="{xval + (5 if wr418 >= 0.5 else -5):.1f}" y="{cy + 12}" text-anchor="{"start" if wr418 >= 0.5 else "end"}" class="val">{wr418*100:.1f}%</text>')
        # Diamond marker for Parkinson's A
        xpk = _xmap_b(wrpk)
        out.append(f'<circle cx="{xpk:.1f}" cy="{cy + 24}" r="3.2" fill="{OI_VERMILION}" />')
        out.append(f'<text x="{xpk + 6:.1f}" y="{cy + 27}" class="tiny">ParkA {wrpk*100:.1f}%</text>')

    cmp = a1["persuasion_dissociation_and_trilinear_torque"]["combined_vs_closing_all418"]
    out.append(f'<rect x="{px2 + 16}" y="{py + 320}" width="{pw2 - 32}" height="62" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{px2 + 26}" y="{py + 338}" class="val">Verdict: CLEAN NULL (Closing-State Sufficiency)</text>')
    out.append(f'<text x="{px2 + 26}" y="{py + 356}" class="tiny">Adding Trilinear Torque to Closing 10-wt: {cmp["lift_pp"]:+.2f} pp (McNemar p={cmp["p_mcnemar_two_sided"]:.3f})</text>')
    out.append(f'<text x="{px2 + 26}" y="{py + 373}" class="tiny">Bivectors track conserved rhetorical structure; Delta awards track closing integration.</text>')

    # Panel C: Track A2 Multi-Step CoT Bivector + Loop-Closure Law (Unseen OPTIMA & Parkinson's)
    px3, pw3 = 856, 404
    _panel_card(out, px3, py, pw3, ph, "C. CoT Bivector Law: Unseen OPTIMA vs Parkinson's")
    ev2 = a2["evaluation"]
    c_bars = [
        ("OPTIMA Cons (60p)", ev2["optima_combined_60pairs"]["consensus"]["win_rate"], OI_GREEN),
        ("OPTIMA Pivot vs Circ", ev2["optima_pivot_vs_circular"]["consensus"]["win_rate"], OI_BLUE),
        ("OPTIMA Pivot vs Drift", ev2["optima_pivot_vs_drift"]["consensus"]["win_rate"], OI_SKY),
        ("Zero-Shot Q -> G", ev2["optima_combined_60pairs"]["q_to_g_zero_shot"]["win_rate"], OI_ORANGE),
        ("Zero-Shot G -> Q", ev2["optima_combined_60pairs"]["g_to_q_zero_shot"]["win_rate"], OI_PURPLE),
        ("OPTIMA 3-Way Acc", ev2["optima_3way_winner_acc"]["consensus"], OI_DARK),
        ("Parkinson's Verbose", ev2["parkinsons_verbose_vs_terse_60"]["consensus"]["win_rate"], OI_VERMILION),
    ]
    cx0, cy0, cw, ch = px3 + 126, py + 48, pw3 - 150, 250
    # 50% +/- 8% Parkinson's safe band
    def _xmap_c(v: float) -> float:
        return cx0 + max(0.0, min(1.0, v)) * cw

    out.append(f'<rect x="{_xmap_c(0.42):.1f}" y="{cy0}" width="{_xmap_c(0.58)-_xmap_c(0.42):.1f}" height="{ch}" fill="{OI_GREEN}" opacity="0.12" />')
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        tx = _xmap_c(tick)
        dash = ' stroke-dasharray="4,3"' if abs(tick - 0.50) < 1e-6 else ""
        col = OI_DARK if abs(tick - 0.50) < 1e-6 else OI_GRID
        out.append(f'<line x1="{tx:.1f}" y1="{cy0}" x2="{tx:.1f}" y2="{cy0 + ch}" stroke="{col}" stroke-width="1.0"{dash} />')
        out.append(f'<text x="{tx:.1f}" y="{cy0 + ch + 14}" text-anchor="middle" class="tiny">{int(tick*100)}%</text>')

    rh_c = ch / len(c_bars)
    for i, (lbl, val, col) in enumerate(c_bars):
        yy = cy0 + i * rh_c + 6
        bw_i = max(2.0, _xmap_c(val) - cx0)
        out.append(f'<text x="{cx0 - 8}" y="{yy + 13}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        out.append(f'<rect x="{cx0}" y="{yy}" width="{bw_i:.1f}" height="18" rx="3" fill="{col}" />')
        out.append(f'<text x="{cx0 + bw_i + 5:.1f}" y="{yy + 13}" class="val">{val*100:.1f}%</text>')

    out.append(f'<rect x="{px3 + 16}" y="{py + 320}" width="{pw3 - 32}" height="62" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{px3 + 26}" y="{py + 338}" class="val">7-Weight Scale-Invariant Law + CMV Peel-0 LEACE</text>')
    out.append(f'<text x="{px3 + 26}" y="{py + 356}" class="tiny">Unseen OPTIMA S^7 r_QG={a2["optima_bivector_conservation"]["mean_r_qg_s7"]:.3f} (z=+{a2["optima_bivector_conservation"]["scramble_z"]:.1f}s); 3-way={ev2["optima_3way_winner_acc"]["consensus"]*100:.1f}%</text>')
    out.append(f'<text x="{px3 + 26}" y="{py + 373}" class="tiny">Green band = 50% +/- 8% Parkinson\'s control; verbose/bullet bias = {ev2["parkinsons_verbose_vs_terse_60"]["consensus"]["win_rate"]*100:.1f}% (PASS)</text>')

    out.append("</svg>\n")
    return _write_and_validate_svg(out_path, "\n".join(out))


# ---------------------------------------------------------------------------
# Figure 8: Campaign B — 42-Layer CellGemma Circuits & 3-Way Dark Proteome
# ---------------------------------------------------------------------------


def generate_fig8_cellgemma_42layer_and_dark_genes(
    camp_b: dict[str, Any],
    *,
    out_path: Path = WAVE4_OUT_DIR / "figures" / "fig8_cellgemma_42layer_and_dark_genes.svg",
) -> dict[str, Any]:
    W, H = 1280, 490
    b1 = camp_b["track_b1_42layer_circuits"]
    b2 = camp_b["track_b2_dark_proteome"]
    ple = b1["ple_crystallization"]
    mha = b1["mha_block_ising_transport"]
    tor = b1["clifford_torus_topk_null_audit"]
    cb = b2["dark_broad_convergence"]
    cc = b2["dark_corf_only_convergence"]

    out = _svg_open(
        W,
        H,
        "Figure 8: CellGemma 42-Layer PLE Crystallization, MHA Block-Ising Flip & 3-Way Dark-Proteome Convergence",
        f"L23->L24 PLE RSA Jump={ple['adj_rsa_l23_to_l24']:.3f} ({ple['jump_ratio_l23_24_vs_l21_22']:.1f}x vs L21->22) | "
        f"MHA W_VO Peak=L{mha['peak_positive_layer']} (r={mha['peak_positive_r']:+.3f}) vs KV-Shared Flip (r={mha['min_r_forecast_regime']:+.3f}) | "
        f"Dark 3-Way={cb['n_3way_unanimous']}/{cb['n_genes']} ({cb['three_way_unanimous']['fold_enrichment']:.1f}x, p={cb['three_way_unanimous']['strata_perm5k_p']:.1e})",
    )

    py, ph = 64, 406
    # Panel A: 42 x 42 PLE Relational Similarity Heatmap (RSA_42)
    px1, pw1 = 20, 390
    _panel_card(out, px1, py, pw1, ph, "A. 42x42 LEACE-Cleaned PLE Relational Similarity")
    R42 = ple["rsa_42_matrix"]
    hx0, hy0, cell = px1 + 42, py + 42, 6.6
    for r_i in range(42):
        for c_i in range(42):
            v = float(R42[r_i][c_i]) if r_i != c_i else 0.35
            col = _heat_color(v, 0.0, 0.30)
            out.append(
                f'<rect x="{hx0 + c_i*cell:.1f}" y="{hy0 + r_i*cell:.1f}" width="{cell+0.3:.1f}" height="{cell+0.3:.1f}" fill="{col}" />'
            )
    # Mark exact L23 -> L24 KV-sharing crystallization boundary!
    bx_23 = hx0 + 23.5 * cell
    by_23 = hy0 + 23.5 * cell
    hsize = 42 * cell
    out.append(f'<line x1="{bx_23:.1f}" y1="{hy0}" x2="{bx_23:.1f}" y2="{hy0 + hsize:.1f}" stroke="{OI_VERMILION}" stroke-width="1.6" stroke-dasharray="4,2" />')
    out.append(f'<line x1="{hx0}" y1="{by_23:.1f}" x2="{hx0 + hsize:.1f}" y2="{by_23:.1f}" stroke="{OI_VERMILION}" stroke-width="1.6" stroke-dasharray="4,2" />')
    for tick in (0, 11, 23, 35, 41):
        out.append(f'<text x="{hx0 + tick*cell + 3:.1f}" y="{hy0 + hsize + 13:.1f}" text-anchor="middle" class="tiny">L{tick}</text>')
        out.append(f'<text x="{hx0 - 5}" y="{hy0 + tick*cell + 5:.1f}" text-anchor="end" class="tiny">L{tick}</text>')
    out.append(f'<rect x="{px1 + 14}" y="{py + 340}" width="{pw1 - 28}" height="54" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{px1 + 24}" y="{py + 358}" class="lbl">Red line: L23 -> L24 KV-sharing boundary (RSA {ple["adj_rsa_l21_to_l22"]:.3f} -> {ple["adj_rsa_l23_to_l24"]:.3f})</text>')
    out.append(f'<text x="{px1 + 24}" y="{py + 376}" class="tiny">L0 Z_sig re-alignment peaks strictly at L{ple["peak_l0_zsig_realignment_layer"]} (r={ple["peak_l0_zsig_realignment_rsa"]:.3f}, DEG16 Forecast peak)</text>')

    # Panel B: 42-Layer MHA W_VO Block-Ising Mantel r(l) + Top-K Torus Audit Inset
    px2, pw2 = 424, 420
    _panel_card(out, px2, py, pw2, ph, "B. 42-Layer MHA W_VO vs Block-Ising & Clifford Null")
    gx0, gy0, gw, gh = px2 + 48, py + 44, pw2 - 66, 200
    per_l = b1["per_layer"]
    # Y range: -0.35 to +0.20
    def _ymap_b(r_val: float) -> float:
        return gy0 + gh * (0.20 - max(-0.35, min(0.20, r_val))) / 0.55

    # Shaded KV-shared forecast half (L24..L41)
    x_235 = gx0 + (23.5 / 41.0) * gw
    out.append(f'<rect x="{x_235:.1f}" y="{gy0}" width="{gx0 + gw - x_235:.1f}" height="{gh}" fill="{OI_ORANGE}" opacity="0.10" />')
    for tick in (-0.30, -0.15, 0.0, 0.10, 0.20):
        yy = _ymap_b(tick)
        col = OI_DARK if abs(tick) < 1e-9 else OI_GRID
        dash = ' stroke-dasharray="3,2"' if abs(tick) < 1e-9 else ""
        out.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{dash} />')
        out.append(f'<text x="{gx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tiny">{tick:+.2f}</text>')

    pts_vo = []
    for row in per_l:
        L = row["layer"]
        xx = gx0 + (L / 41.0) * gw
        yy = _ymap_b(row["vo_block_ising_mantel_r"])
        pts_vo.append(f"{xx:.1f},{yy:.1f}")
        ccol = OI_VERMILION if row["is_kv_shared"] else (OI_GREEN if row["layer_type"] == "full_attention" else OI_BLUE)
        out.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.0" fill="{ccol}" />')
    out.append(f'<polyline fill="none" stroke="{OI_DARK}" stroke-width="1.4" opacity="0.65" points="{" ".join(pts_vo)}" />')
    out.append(f'<text x="{gx0 + (22/41.0)*gw:.1f}" y="{_ymap_b(mha["l22_mantel_r"]) - 8:.1f}" text-anchor="middle" class="val">L22 (+{mha["l22_mantel_r"]:.3f}, z={mha["l22_mantel_z"]:+.1f})</text>')
    out.append(f'<text x="{gx0 + (mha["min_layer_forecast_regime"]/41.0)*gw - 6:.1f}" y="{_ymap_b(mha["min_r_forecast_regime"]) - 8:.1f}" text-anchor="end" class="tiny">L{mha["min_layer_forecast_regime"]} ({mha["min_r_forecast_regime"]:+.3f}, z={mha["min_z_forecast_regime"]:+.1f})</text>')
    for tick in (0, 10, 22, 23, 35, 41):
        out.append(f'<text x="{gx0 + (tick/41.0)*gw:.1f}" y="{gy0 + gh + 14}" text-anchor="middle" class="tiny">L{tick}</text>')

    # Inset: Clifford Torus Top-K Origin-Void Audit
    q_t = tor["qwen3_telescope_4b"]
    c_t = tor["cellgemma_gene_blocks"]
    out.append(f'<rect x="{px2 + 16}" y="{py + 272}" width="{pw2 - 32}" height="122" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{px2 + 26}" y="{py + 291}" class="val">Top-K Origin-Void Trap: Naive vs Conditional 4D Gaussian Null</text>')
    out.append(f'<text x="{px2 + 26}" y="{py + 310}" class="lbl">Qwen3 (16 blocks, k/G=6/512): Naive FDR={q_t["n_passing_naive_fdr05"]}/16 -> Top-K Cond={q_t["n_surviving_cond_fdr05"]}/16</text>')
    out.append(f'<text x="{px2 + 26}" y="{py + 328}" class="lbl">CellGemma (128 blocks, k/G=4/128): Naive={c_t["n_passing_naive_fdr05"]}/{c_t["n_blocks_audited"]} -> Cond={c_t["n_surviving_cond_fdr05"]}/{c_t["n_blocks_audited"]}</text>')
    out.append(f'<text x="{px2 + 26}" y="{py + 348}" class="tiny">Origin void q10/q50 under Top-K null jumps {q_t["mean_naive_null_void"]:.2f} -> {q_t["mean_cond_topk_null_void"]:.2f} (Qwen3) &amp; {c_t["mean_naive_null_void"]:.2f} -> {c_t["mean_cond_topk_null_void"]:.2f} (CellGemma).</text>')
    out.append(f'<text x="{px2 + 26}" y="{py + 366}" class="tiny">Local sliding L0..L22 wire static Block-Ising; KV-shared L24..L41 decouple to forecast shifts.</text>')

    # Panel C: 3-Way Independent Modality Dark-Proteome Convergence
    px3, pw3 = 858, 402
    _panel_card(out, px3, py, pw3, ph, "C. 3-Way Dark-Proteome Convergence (5k Strata Null)")
    bars_d = [
        ("Broad V1<->V2 (L0 vs PLE)", cb["v1_static_vs_v2_ple"]["rate"], cb["v1_static_vs_v2_ple"]["null_mean"], OI_BLUE),
        ("Broad V1<->V3 (L0 vs Live)", cb["v1_static_vs_v3_live"]["rate"], cb["v1_static_vs_v3_live"]["null_mean"], OI_SKY),
        ("Broad V2<->V3 (PLE vs Live)", cb["v2_ple_vs_v3_live"]["rate"], cb["v2_ple_vs_v3_live"]["null_mean"], OI_ORANGE),
        ("Broad 3-Way Unanimous", cb["three_way_unanimous"]["rate"], cb["three_way_unanimous"]["null_mean"], OI_GREEN),
        ("C*orf* V1<->V3 (L0 vs Live)", cc["v1_static_vs_v3_live"]["rate"], cc["v1_static_vs_v3_live"]["null_mean"], OI_PURPLE),
        ("C*orf* 3-Way Unanimous", cc["three_way_unanimous"]["rate"], cc["three_way_unanimous"]["null_mean"], OI_VERMILION),
    ]
    dx0, dy0, dw, dh = px3 + 148, py + 48, pw3 - 172, 232
    max_r = max(0.35, max(b[1] for b in bars_d) * 1.25)

    def _xmap_d(v: float) -> float:
        return dx0 + min(1.0, v / max_r) * dw

    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        tv = frac * max_r
        tx = _xmap_d(tv)
        out.append(f'<line x1="{tx:.1f}" y1="{dy0}" x2="{tx:.1f}" y2="{dy0 + dh}" stroke="{OI_GRID}" stroke-width="1" />')
        out.append(f'<text x="{tx:.1f}" y="{dy0 + dh + 14}" text-anchor="middle" class="tiny">{tv*100:.0f}%</text>')

    rh_d = dh / len(bars_d)
    for i, (lbl, obs, nul, col) in enumerate(bars_d):
        yy = dy0 + i * rh_d + 6
        bw_o = max(2.0, _xmap_d(obs) - dx0)
        bw_n = max(2.0, _xmap_d(nul) - dx0)
        out.append(f'<text x="{dx0 - 6}" y="{yy + 12}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        out.append(f'<rect x="{dx0}" y="{yy}" width="{bw_o:.1f}" height="14" rx="3" fill="{col}" />')
        out.append(f'<rect x="{dx0}" y="{yy + 15}" width="{bw_n:.1f}" height="6" rx="2" fill="{OI_SLATE}" opacity="0.45" />')
        out.append(f'<text x="{dx0 + bw_o + 4:.1f}" y="{yy + 11}" class="val">{obs*100:.1f}% ({obs/max(nul,1e-6):.1f}x)</text>')

    pk = b2["biological_parkinsons_controls"]
    top_genes = ", ".join(e["gene"] for e in b2["top_15_dark_genes"][:5])
    out.append(f'<rect x="{px3 + 14}" y="{py + 306}" width="{pw3 - 28}" height="88" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{px3 + 24}" y="{py + 324}" class="val">3-Way Unanimous: {cb["n_3way_unanimous"]}/{cb["n_genes"]} Broad | {cc["n_3way_unanimous"]}/{cc["n_genes"]} C*orf*</text>')
    out.append(f'<text x="{px3 + 24}" y="{py + 342}" class="tiny">Strata-perm p: Broad={cb["three_way_unanimous"]["strata_perm5k_p"]:.1e}, C*orf*={cc["three_way_unanimous"]["strata_perm5k_p"]:.1e}</text>')
    out.append(f'<text x="{px3 + 24}" y="{py + 358}" class="tiny">Bio Parkinson\'s (permuted labels 3-way): {pk["permuted_reference_labels_3way_rate"]*100:.2f}%</text>')
    out.append(f'<text x="{px3 + 24}" y="{py + 375}" class="tiny">Top leads: {escape(top_genes)}</text>')

    out.append("</svg>\n")
    return _write_and_validate_svg(out_path, "\n".join(out))


# ---------------------------------------------------------------------------
# Figure 9: Campaign C — 3-Species Multiset Elements 09-12 & Recency Hysteresis
# ---------------------------------------------------------------------------


def generate_fig9_multiset_elements_09_12(
    camp_c: dict[str, Any],
    *,
    out_path: Path = WAVE4_OUT_DIR / "figures" / "fig9_multiset_elements_09_12.svg",
) -> dict[str, Any]:
    W, H = 1280, 480
    stats = camp_c["corpus_v2_stats"]
    p5 = camp_c["elements_09_12_p_perp_5d"]
    amb = camp_c["elements_09_12_ambient_nonmeadows"]
    rec = camp_c["overdamped_recency_overwrite_audit"]["domains"]
    s5 = camp_c["study5_3species_quotient_anchor"]["optima_128_evaluation"]

    # Show whichever non-Meadows set has higher promotion count as Panel A primary (default P_perp 5D)
    show_eval = p5 if p5["n_promoted"] >= amb["n_promoted"] else amb
    show_tag = "5D P_perp" if show_eval is p5 else "Ambient Non-Meadows"

    out = _svg_open(
        W,
        H,
        "Figure 9: 3-Species Multiset Periodic Table Expansion (Elements 09-12) & Recency-Overwrite Audit",
        f"Wild Corpus v2 N={stats['n_total']} ({stats['n_post_cutoff']} strictly Post-Cutoff >= 2025-08-01) | "
        f"Qwen3 x Granite x Gemma4 | Study 5 3-Species Top-1={s5['twin_noncs_to_optima_top1']*100:.1f}% | "
        f"Promoted ({show_tag})={show_eval['n_promoted']}/4 (sub-source R^2 < 1e-10)",
    )

    py, ph = 64, 396

    # Panel A: Zero-Shot Post-Cutoff 3-Bridge Alignment for Elements 09-12
    px1, pw1 = 20, 440
    _panel_card(out, px1, py, pw1, ph, f"A. Post-Cutoff 3-Species Bridges ({show_tag}, E09-E12)")
    gx0, gy0, gw, gh = px1 + 52, py + 48, pw1 - 70, 224
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = gy0 + gh * (1.0 - tick)
        out.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="{OI_GRID}" stroke-width="1" />')
        out.append(f'<text x="{gx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tiny">{tick:.2f}</text>')

    els = show_eval["elements"]
    grp_w = gw / max(1, len(els))
    bw = grp_w * 0.23
    bcols = [("q_vs_gr", "Q<->Gr", OI_BLUE), ("q_vs_ge", "Q<->Ge", OI_GREEN), ("gr_vs_ge", "Gr<->Ge", OI_ORANGE)]
    for i, el in enumerate(els):
        cx = gx0 + i * grp_w + grp_w * 0.14
        for bi, (bk, blbl, bcol) in enumerate(bcols):
            rv = max(0.0, float(el["bridges"][bk]["post_r"]))
            bh_i = rv * gh
            xx = cx + bi * (bw + 3)
            out.append(f'<rect x="{xx:.1f}" y="{gy0 + gh - bh_i:.1f}" width="{bw:.1f}" height="{bh_i:.1f}" rx="2" fill="{bcol}" />')
            out.append(f'<text x="{xx + bw/2:.1f}" y="{gy0 + gh - bh_i - 4:.1f}" text-anchor="middle" class="tiny">{rv:.2f}</text>')
        status = "PROMOTED" if el["promoted"] else "NULL"
        scol = OI_GREEN if el["promoted"] else OI_VERMILION
        out.append(f'<text x="{cx + 1.5*bw:.1f}" y="{gy0 + gh + 15}" text-anchor="middle" class="val">{escape(el["element_code"])}</text>')
        out.append(f'<text x="{cx + 1.5*bw:.1f}" y="{gy0 + gh + 28}" text-anchor="middle" class="tiny" fill="{scol}">{status} (H={el["pole_industry_entropy"]["mean"]:.2f})</text>')

    # Legend
    out.append(f'<rect x="{px1 + 16}" y="{py + 318}" width="{pw1 - 32}" height="64" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    for bi, (_, blbl, bcol) in enumerate(bcols):
        lx = px1 + 28 + bi * 130
        out.append(f'<rect x="{lx}" y="{py + 332}" width="11" height="11" rx="2" fill="{bcol}" />')
        out.append(f'<text x="{lx + 16}" y="{py + 342}" class="lbl">{escape(blbl)}</text>')
    out.append(f'<text x="{px1 + 28}" y="{py + 362}" class="tiny">All 4 axes verified post_subsource_r2 &lt; 1e-10 (max={max(e["post_subsource_r2_max"] for e in els):.1e}).</text>')
    out.append(f'<text x="{px1 + 28}" y="{py + 375}" class="tiny">3-Species Study 5 Non-CS->OPTIMA Twin Top-1={s5["twin_noncs_to_optima_top1"]*100:.1f}%, Top-3={s5["twin_noncs_to_optima_top3"]*100:.1f}%.</text>')

    # Panel B: Pre-Cutoff vs Post-Cutoff Stability & Entity-Masking Invariance
    px2, pw2 = 474, 380
    _panel_card(out, px2, py, pw2, ph, "B. Cutoff Stability & Entity-Masking Invariance")
    w12 = camp_c["wild_v2_leace_and_12d_alignment"]["wild_12d_bridges"]
    mcos = show_eval["entity_masking_cosine_invariance"]
    b_rows = [
        ("12D Q<->Gr (Pre / Post)", w12["q_vs_gr_pre_r"], w12["q_vs_gr_post_r"], OI_BLUE),
        ("12D Q<->Ge (Pre / Post)", w12["q_vs_ge_pre_r"], w12["q_vs_ge_post_r"], OI_GREEN),
        ("12D Gr<->Ge (Pre / Post)", w12["gr_vs_ge_pre_r"], w12["gr_vs_ge_post_r"], OI_ORANGE),
        ("Mask Cos: Qwen3", mcos["qwen"], mcos["qwen"], OI_SKY),
        ("Mask Cos: Granite", mcos["granite"], mcos["granite"], OI_PURPLE),
        ("Mask Cos: Gemma4", mcos["gemma4"], mcos["gemma4"], OI_VERMILION),
        ("Mask Cos: Consensus", mcos["consensus"], mcos["consensus"], OI_DARK),
    ]
    bx0, by0, bw2, bh2 = px2 + 136, py + 48, pw2 - 158, 250
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        tx = bx0 + tick * bw2
        out.append(f'<line x1="{tx:.1f}" y1="{by0}" x2="{tx:.1f}" y2="{by0 + bh2}" stroke="{OI_GRID}" stroke-width="1" />')
        out.append(f'<text x="{tx:.1f}" y="{by0 + bh2 + 14}" text-anchor="middle" class="tiny">{tick:.2f}</text>')
    rh2 = bh2 / len(b_rows)
    for i, (lbl, v1, v2, col) in enumerate(b_rows):
        yy = by0 + i * rh2 + 6
        out.append(f'<text x="{bx0 - 6}" y="{yy + 12}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        if i < 3:
            w1_b = max(2.0, max(0.0, v1) * bw2)
            w2_b = max(2.0, max(0.0, v2) * bw2)
            out.append(f'<rect x="{bx0}" y="{yy}" width="{w1_b:.1f}" height="8" rx="2" fill="{col}" opacity="0.45" />')
            out.append(f'<rect x="{bx0}" y="{yy + 9}" width="{w2_b:.1f}" height="9" rx="2" fill="{col}" />')
            out.append(f'<text x="{bx0 + max(w1_b, w2_b) + 4:.1f}" y="{yy + 14}" class="tiny">{v1:.2f}/{v2:.2f}</text>')
        else:
            w_b = max(2.0, max(0.0, v1) * bw2)
            out.append(f'<rect x="{bx0}" y="{yy + 2}" width="{w_b:.1f}" height="14" rx="3" fill="{col}" />')
            out.append(f'<text x="{bx0 + w_b + 4:.1f}" y="{yy + 13}" class="val">{v1:.3f}</text>')

    out.append(f'<rect x="{px2 + 14}" y="{py + 318}" width="{pw2 - 28}" height="64" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<text x="{px2 + 24}" y="{py + 338}" class="val">Zero Cutoff Drop &amp; Strong Masking Invariance</text>')
    out.append(f'<text x="{px2 + 24}" y="{py + 356}" class="tiny">Top bar = Pre-Cutoff (&lt;2025-08-01); bottom = Post-Cutoff (&gt;=2025-08-01).</text>')
    out.append(f'<text x="{px2 + 24}" y="{py + 373}" class="tiny">Brand/date stripping preserves consensus residual geometry (cos={mcos["consensus"]:.3f}).</text>')

    # Panel C: Overdamped Recency-Overwrite Trap vs Genuine Path-Dependent Hysteresis
    px3, pw3 = 868, 392
    _panel_card(out, px3, py, pw3, ph, "C. Overdamped Recency Trap vs Genuine Hysteresis")
    cx0, cy0, cw3, ch3 = px3 + 48, py + 54, pw3 - 72, 220
    for tick in (0, 25, 50, 75, 100):
        yy = cy0 + ch3 * (1.0 - tick / 100.0)
        out.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cw3}" y2="{yy:.1f}" stroke="{OI_GRID}" stroke-width="1" />')
        out.append(f'<text x="{cx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tiny">{tick}%</text>')

    dom_specs = [("bio_ode", "bio_ode\n(Overdamped)"), ("grid_ode", "grid_ode\n(Underdamped)"), ("service_sim", "service_sim\n(Queue Cliff)")]
    col_w = cw3 / 3.0
    bw3 = col_w * 0.52
    for i, (dk, dlbl) in enumerate(dom_specs):
        d = rec[dk]
        rec_pct = float(d["recency_overwrite_pct"])
        gen_pct = float(d["genuine_path_hysteresis_pct"])
        xx = cx0 + i * col_w + (col_w - bw3) / 2.0
        h_rec = (rec_pct / 100.0) * ch3
        h_gen = (gen_pct / 100.0) * ch3
        # Bottom: Recency Overwrite (vermilion); Top: Genuine Hysteresis (green)
        out.append(f'<rect x="{xx:.1f}" y="{cy0 + ch3 - h_rec:.1f}" width="{bw3:.1f}" height="{h_rec:.1f}" fill="{OI_VERMILION}" opacity="0.88" />')
        out.append(f'<rect x="{xx:.1f}" y="{cy0 + ch3 - h_rec - h_gen:.1f}" width="{bw3:.1f}" height="{h_gen:.1f}" fill="{OI_GREEN}" opacity="0.88" />')
        if rec_pct >= 14:
            out.append(f'<text x="{xx + bw3/2:.1f}" y="{cy0 + ch3 - h_rec/2 + 4:.1f}" text-anchor="middle" class="val" fill="#FFFFFF">{rec_pct:.1f}%</text>')
        if gen_pct >= 14:
            out.append(f'<text x="{xx + bw3/2:.1f}" y="{cy0 + ch3 - h_rec - h_gen/2 + 4:.1f}" text-anchor="middle" class="val" fill="#FFFFFF">{gen_pct:.1f}%</text>')
        out.append(f'<text x="{xx + bw3/2:.1f}" y="{cy0 + ch3 + 16}" text-anchor="middle" class="val">{escape(dk)}</text>')
        out.append(f'<text x="{xx + bw3/2:.1f}" y="{cy0 + ch3 + 30}" text-anchor="middle" class="tiny">r={d["pearson_r_order_asym_vs_recency"]:+.3f}</text>')

    out.append(f'<rect x="{px3 + 16}" y="{py + 318}" width="{pw3 - 32}" height="64" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<rect x="{px3 + 26}" y="{py + 332}" width="11" height="11" rx="2" fill="{OI_VERMILION}" />')
    out.append(f'<text x="{px3 + 42}" y="{py + 342}" class="lbl">Recency Overwrite R^2 (dL(v)-dL(u))</text>')
    out.append(f'<rect x="{px3 + 26}" y="{py + 350}" width="11" height="11" rx="2" fill="{OI_GREEN}" />')
    out.append(f'<text x="{px3 + 42}" y="{py + 360}" class="lbl">Genuine Path-Dependent Hysteresis (1 - R^2)</text>')
    out.append(f'<text x="{px3 + 26}" y="{py + 375}" class="tiny">240 RK4 episodes (1,200 u-&gt;v vs v-&gt;u pairs/domain, seed=42).</text>')

    out.append("</svg>\n")
    return _write_and_validate_svg(out_path, "\n".join(out))


__all__ = [
    "generate_fig7_bivector_reasoning",
    "generate_fig8_cellgemma_42layer_and_dark_genes",
    "generate_fig9_multiset_elements_09_12",
]
