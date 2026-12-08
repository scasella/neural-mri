"""Publication-Grade Lossless 2D Tomographic SVG Generators for Wave 11 (Zero-PyTorch / Zero-UMAP).

Generates three deterministic, XML-validated Okabe-Ito colorblind-safe SVGs in
``artifacts/wave11_hyperdim_8d_12d/figures/``:
  1. ``fig_wave11_pilotA_epistasis_hypercubes.svg``
  2. ``fig_wave11_pilotB_octonionic_associator_tiers.svg``
  3. ``fig_wave11_pilotC_12d_wilson_3cycles_xenocards.svg``
"""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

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


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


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
        "sha256": _sha256_bytes(raw),
        "xml_valid": True,
    }


def _svg_header(W: int, H: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  .title { font: 700 16.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sub { font: 400 10.8px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .panel-title { font: 700 12.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sec-title { font: 700 10.4px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #1E293B; }",
        "  .lbl { font: 500 9.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #334155; }",
        "  .val { font: 700 9.4px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .tiny { font: 500 8.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .mono { font: 600 8.8px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #0F172A; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{OI_BG}" />',
        f'<text x="20" y="27" class="title">{escape(title)}</text>',
        f'<text x="20" y="45" class="sub">{escape(subtitle)}</text>',
    ]


def _card(out: list[str], x: int, y: int, w: int, h: int, heading: str) -> None:
    out.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />'
    )
    out.append(f'<text x="{x + 12}" y="{y + 21}" class="panel-title">{escape(heading)}</text>')


def _tier_color(tier: str) -> str:
    if tier == "TIER_1_UNIVERSAL_CROSS_SUBSTRATE":
        return OI_GREEN
    if tier == "TIER_2_ATTENTION_SPECIFIC_CIRCUIT":
        return OI_BLUE
    return OI_VERMILION


def _tier_short(tier: str) -> str:
    if tier == "TIER_1_UNIVERSAL_CROSS_SUBSTRATE":
        return "TIER 1"
    if tier == "TIER_2_ATTENTION_SPECIFIC_CIRCUIT":
        return "TIER 2"
    return "NULL/REJ"


def _heat_color_div(v: float, vmax: float) -> str:
    """Diverging Okabe-Ito Blue (-) <-> White (0) <-> Vermilion (+) color."""
    t = max(-1.0, min(1.0, float(v) / max(float(vmax), 1e-12)))
    if t >= 0.0:
        r = int(round(248 + (213 - 248) * t))
        g = int(round(250 + (94 - 250) * t))
        b = int(round(252 + (0 - 252) * t))
    else:
        u = -t
        r = int(round(248 + (0 - 248) * u))
        g = int(round(250 + (114 - 250) * u))
        b = int(round(252 + (178 - 252) * u))
    return f"#{r:02x}{g:02x}{b:02x}"


def _heat_color_seq(v: float, vmax: float) -> str:
    """Sequential white -> sky -> blue -> dark slate heat scale."""
    t = max(0.0, min(1.0, float(v) / max(float(vmax), 1e-12)))
    r = int(round(241 + (0 - 241) * t))
    g = int(round(245 + (114 - 245) * t))
    b = int(round(249 + (178 - 249) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------------------------------------------------------------------------
# Figure A: Pilot A — Biological Epistasis Hypercubes (GB1 + HIS7/GFP)
# ---------------------------------------------------------------------------


def generate_fig_pilot_a(pilot_a: dict[str, Any], out_path: Path) -> dict[str, Any]:
    W, H = 1480, 560
    summary = pilot_a["summary"]
    title = "Wave 11 Pilot A: 8D & 12D Protein Epistasis Hypercubes (ESM-2 Bidirectional vs. ProtGPT2 Causal)"
    subtitle = (
        f"GB1 Wu-2016 Allele-Disjoint 150 Tesseracts (600 2^3 Cubes, 11/4/4 alleles) + "
        f"External OPTIMA ({summary['n_external_cubes']} HIS7/GFP 2^3 Cubes) | "
        f"0 Norm Gating | Offline Gate #8 & Gate #9 Audit"
    )
    out = _svg_header(W, H, title, subtitle)

    # Panel (a): Gate #9 Held-Out Lift across GB1 OPTIMA-Allele & HIS7/GFP OPTIMA-External
    _card(out, 18, 58, 480, 484, "(a) Gate #9 Held-Out Lift Over Best 1D-4D Ensemble")
    bars = pilot_a["figure_data"]["gate9_bars"]
    out.append(f'<rect x="32" y="90" width="10" height="9" rx="2" fill="{OI_SLATE}" />')
    out.append('<text x="46" y="98" class="tiny">Best 1D-4D Ensemble</text>')
    out.append(f'<rect x="166" y="90" width="10" height="9" rx="2" fill="{OI_BLUE}" />')
    out.append('<text x="180" y="98" class="tiny">+8D/12D Combined</text>')
    out.append(f'<rect x="295" y="90" width="10" height="9" rx="2" fill="{OI_GREEN}" />')
    out.append('<text x="309" y="98" class="tiny">Gate #9 PASS (R2_lo&lt;0.02, p&lt;0.005)</text>')

    y0 = 118
    row_h = 62
    ax_x0, ax_w = 188, 255
    max_val = max([0.5] + [max(abs(b["lower"]), abs(b["combined"])) for b in bars])
    max_val = min(1.0, max(0.35, max_val * 1.15))

    for idx, b in enumerate(bars[:6]):
        yc = y0 + idx * row_h
        out.append(f'<text x="30" y="{yc + 12}" class="lbl">{escape(b["label"])}</text>')
        out.append(
            f'<text x="30" y="{yc + 25}" class="tiny">{escape(b["metric"])} | R2_lo={b["r2_lower"]:.3f} | p={b["p_lift"]:.1e}</text>'
        )
        tcol = OI_GREEN if b["passed"] else OI_VERMILION
        out.append(
            f'<text x="30" y="{yc + 37}" class="tiny" fill="{tcol}">{escape(b["tag"])}</text>'
        )
        # Baseline bar
        lo_clamped = max(0.0, float(b["lower"]))
        co_clamped = max(0.0, float(b["combined"]))
        w_lo = (lo_clamped / max_val) * ax_w
        w_co = (co_clamped / max_val) * ax_w
        out.append(f'<rect x="{ax_x0}" y="{yc + 2}" width="{w_lo:.1f}" height="12" rx="2" fill="{OI_SLATE}" opacity="0.80" />')
        out.append(f'<text x="{ax_x0 + w_lo + 5:.1f}" y="{yc + 11}" class="tiny">{b["lower"]:+.3f}</text>')
        bar_col = OI_GREEN if b["passed"] else OI_BLUE
        out.append(f'<rect x="{ax_x0}" y="{yc + 18}" width="{w_co:.1f}" height="12" rx="2" fill="{bar_col}" />')
        lift_str = f'{b["combined"]:+.3f} (d={b["lift"]:+.3f})'
        out.append(f'<text x="{ax_x0 + w_co + 5:.1f}" y="{yc + 27}" class="val">{escape(lift_str)}</text>')
        out.append(f'<line x1="28" y1="{yc + 48}" x2="486" y2="{yc + 48}" stroke="{OI_GRID}" stroke-width="0.8" />')

    # Panel (b): Tier 1 vs Tier 2 Contact-Range Curve (Local 39-40-41 vs Long-Range beta-Sheet x 54)
    _card(out, 512, 58, 468, 484, "(b) Tier 1 vs. Tier 2 Contact-Range Dissociation")
    cr = pilot_a["figure_data"]["contact_range_curve"]
    px0, py0, pw, ph = 568, 126, 384, 210
    out.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="{OI_GRID}" />')
    # Y gridlines (r or AUROC 0.0 -> 1.0)
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        yt = py0 + ph * (1.0 - tick)
        out.append(f'<line x1="{px0}" y1="{yt:.1f}" x2="{px0 + pw}" y2="{yt:.1f}" stroke="{OI_GRID}" stroke-dasharray="3,3" />')
        out.append(f'<text x="{px0 - 34}" y="{yt + 3:.1f}" class="tiny">{tick:.2f}</text>')

    cats = cr["categories"]
    n_c = max(1, len(cats))
    series = [
        ("ESM-2 L16 (Bidirectional)", cr["esm2_vals"], OI_BLUE),
        ("ProtGPT2 L18 (Causal)", cr["protgpt2_vals"], OI_VERMILION),
        ("ESM-2 x ProtGPT2 CCA (Tier 1)", cr["cca_vals"], OI_GREEN),
    ]
    xs = [px0 + 42 + i * ((pw - 84) / max(1, n_c - 1)) for i in range(n_c)]
    for i, cname in enumerate(cats):
        out.append(f'<text x="{xs[i]:.1f}" y="{py0 + ph + 16}" text-anchor="middle" class="lbl">{escape(cname)}</text>')

    for s_idx, (sname, vals, scol) in enumerate(series):
        pts = []
        for i, val in enumerate(vals):
            v_c = max(0.0, min(1.0, float(val)))
            yv = py0 + ph * (1.0 - v_c)
            pts.append((xs[i], yv, val))
        if len(pts) >= 2:
            d_path = " ".join([f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y, _) in enumerate(pts)])
            out.append(f'<path d="{d_path}" fill="none" stroke="{scol}" stroke-width="2.4" />')
        for x, y, v in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{scol}" stroke="#FFFFFF" stroke-width="1.2" />')
            if v < 0.08:
                dy = -9 - s_idx * 10
            else:
                dy = -9 if s_idx == 0 else (14 if s_idx == 1 else -18)
            out.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" class="tiny" style="fill:{scol}">{v:.3f}</text>')

    # Legend
    ly = 374
    for j, (sname, _, scol) in enumerate(series):
        out.append(f'<rect x="{532}" y="{ly + j * 19}" width="12" height="9" rx="2" fill="{scol}" />')
        out.append(f'<text x="{550}" y="{ly + j * 19 + 8}" class="lbl">{escape(sname)}</text>')

    # Gate #8 summary box inside Panel (b)
    g8_box = pilot_a["figure_data"]["gate8_summary"]
    out.append(f'<rect x="528" y="438" width="436" height="88" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append('<text x="538" y="455" class="sec-title">Gate #8 Irreducibility (O(8)/O(12) Cayley + 1,000 Brick Shuffles)</text>')
    for j, line in enumerate(g8_box[:4]):
        out.append(f'<text x="538" y="{471 + j * 14}" class="mono">{escape(line)}</text>')

    # Panel (c): Lossless 8D Cartan Spectrum & Top OPTIMA Rescue Cube Tomogram
    _card(out, 994, 58, 468, 484, "(c) Lossless 8D Cartan Ladder & Rescue Cube Tomogram")
    cart = pilot_a["figure_data"]["cartan_spectrum"]
    out.append('<text x="1008" y="96" class="sec-title">Mean 8D Bianchi Twist Cartan Frequencies (lambda_1..lambda_4)</text>')
    cx0, cy0, cw, ch = 1032, 110, 404, 130
    out.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="#FFFFFF" stroke="{OI_GRID}" />')
    lam_max = max([1e-6] + cart["esm2"] + cart["protgpt2"]) * 1.15
    for k_idx in range(4):
        gx = cx0 + 28 + k_idx * 94
        for m_i, (vals, col, dx) in enumerate(((cart["esm2"], OI_BLUE, 0), (cart["protgpt2"], OI_VERMILION, 30))):
            v = vals[k_idx] if k_idx < len(vals) else 0.0
            bh = (v / lam_max) * (ch - 28)
            by = cy0 + ch - 12 - bh
            out.append(f'<rect x="{gx + dx}" y="{by:.1f}" width="24" height="{bh:.1f}" rx="2" fill="{col}" />')
            out.append(f'<text x="{gx + dx + 12}" y="{by - 4:.1f}" text-anchor="middle" class="tiny">{v:.3f}</text>')
        out.append(f'<text x="{gx + 27}" y="{cy0 + ch + 13}" text-anchor="middle" class="lbl">lambda_{k_idx + 1}</text>')

    # Tuning-Fork 8-Row Rescue Cube Table
    tf = pilot_a["figure_data"]["top_rescue_cube"]
    out.append(f'<text x="1008" y="276" class="sec-title">Top Unseen-Allele OPTIMA Rescue Cube ({escape(tf["cube_label"])})</text>')
    out.append(
        f'<text x="1008" y="291" class="tiny">y_ABC={tf["y_abc"]:+.3f} | ||delta_ABC||={tf["norm_dabc"]:.3f} | '
        f'||Bianchi||={tf["norm_bianchi"]:.3f} | chi_8D={tf["chi_8d"]:+.3f}</text>'
    )
    out.append(f'<rect x="1008" y="300" width="440" height="226" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append('<text x="1018" y="317" class="val">Corner</text>')
    out.append('<text x="1084" y="317" class="val">Genotype</text>')
    out.append('<text x="1164" y="317" class="val">Exp. Fitness</text>')
    out.append('<text x="1256" y="317" class="val">||z_8D - z_WT||</text>')
    out.append('<text x="1364" y="317" class="val">Role</text>')
    out.append(f'<line x1="1014" y1="323" x2="1442" y2="323" stroke="{OI_GRID}" />')
    for ri, row in enumerate(tf["rows"][:8]):
        ry = 340 + ri * 23
        bg = "#FEF3C7" if row["bits"] == "111" else ("#FEE2E2" if row["bits"] == "110" else "none")
        if bg != "none":
            out.append(f'<rect x="1012" y="{ry - 13}" width="432" height="20" rx="3" fill="{bg}" />')
        out.append(f'<text x="1018" y="{ry}" class="mono">{escape(row["bits"])}</text>')
        out.append(f'<text x="1084" y="{ry}" class="mono">{escape(row["geno"])}</text>')
        out.append(f'<text x="1164" y="{ry}" class="mono">{row["fitness"]:+.4f}</text>')
        out.append(f'<text x="1256" y="{ry}" class="mono">{row["dist_8d"]:.4f}</text>')
        out.append(f'<text x="1364" y="{ry}" class="tiny">{escape(row["role"])}</text>')

    out.append("</svg>")
    return _write_and_validate_svg(out_path, "\n".join(out))


# ---------------------------------------------------------------------------
# Figure B: Pilot B — 8D Non-Associative Trees & Hopf SU(2) Tiers
# ---------------------------------------------------------------------------


def generate_fig_pilot_b(pilot_b: dict[str, Any], out_path: Path) -> dict[str, Any]:
    W, H = 1480, 560
    fd = pilot_b["figure_data"]
    title = "Wave 11 Pilot B: 8D Non-Associative Tree Associator & Quaternionic-Hopf SU(2) Holonomy (Attention vs. Mamba SSM)"
    subtitle = (
        f"N=480 Minimal Quartets (1,920 Passes, 6 Disjoint Domains, 160 Unseen OPTIMA) + 144 (12x12) Unconditional Hopf Sweep | "
        f"Exact Token-Count Parity | 0 Chat Templates | Parkinson's Neutrality Band 50% +- 8%"
    )
    out = _svg_header(W, H, title, subtitle)

    # Panel (a): Attention vs Pure Mamba SSM 8D Associator & Parkinson's Neutrality
    _card(out, 18, 58, 490, 484, "(a) 8D Tree Associator (OPTIMA) vs. Parkinson's Q4 Control")
    out.append(f'<rect x="32" y="90" width="10" height="9" rx="2" fill="{OI_BLUE}" />')
    out.append('<text x="46" y="98" class="tiny">OPTIMA Q1 vs Q2 AUROC</text>')
    out.append(f'<rect x="178" y="90" width="10" height="9" rx="2" fill="{OI_ORANGE}" />')
    out.append('<text x="192" y="98" class="tiny">Parkinson\'s Q4 Assoc. AUROC (Ideal 0.50)</text>')

    ax_x0, ax_w = 186, 266
    # Shaded Parkinson's neutrality band [0.42, 0.58]
    bx0 = ax_x0 + 0.42 * ax_w
    bw = 0.16 * ax_w
    rows_b = fd["substrate_rows"]
    y_top = 118
    row_h = 62
    out.append(f'<rect x="{bx0:.1f}" y="{y_top - 4}" width="{bw:.1f}" height="{len(rows_b) * row_h + 6}" fill="#FEF3C7" opacity="0.65" />')
    x50 = ax_x0 + 0.50 * ax_w
    out.append(f'<line x1="{x50:.1f}" y1="{y_top - 4}" x2="{x50:.1f}" y2="{y_top + len(rows_b) * row_h + 2}" stroke="#94A3B8" stroke-dasharray="3,3" />')

    for i, r in enumerate(rows_b[:6]):
        yc = y_top + i * row_h
        out.append(f'<text x="30" y="{yc + 12}" class="lbl">{escape(r["label"])}</text>')
        out.append(
            f'<text x="30" y="{yc + 25}" class="tiny">cos={r["assoc_cos"]:+.3f} | norm_cv={r["norm_cv"]:.3f}</text>'
        )
        tcol = _tier_color(r["tier"])
        out.append(f'<text x="30" y="{yc + 38}" class="tiny" fill="{tcol}">{_tier_short(r["tier"])} | G9 p={r["g9_p"]:.1e}</text>')
        w_opt = max(0.0, min(1.0, r["optima_auc"])) * ax_w
        w_pk = max(0.0, min(1.0, r["park_auc"])) * ax_w
        out.append(f'<rect x="{ax_x0}" y="{yc + 2}" width="{w_opt:.1f}" height="12" rx="2" fill="{OI_BLUE}" />')
        out.append(f'<text x="{ax_x0 + w_opt + 5:.1f}" y="{yc + 11}" class="val">{r["optima_auc"]:.3f}</text>')
        pk_ok = abs(r["park_auc"] - 0.50) <= 0.08
        out.append(f'<rect x="{ax_x0}" y="{yc + 18}" width="{w_pk:.1f}" height="12" rx="2" fill="{OI_GREEN if pk_ok else OI_ORANGE}" />')
        out.append(f'<text x="{ax_x0 + w_pk + 5:.1f}" y="{yc + 27}" class="tiny">{r["park_auc"]:.3f}</text>')
        out.append(f'<line x1="28" y1="{yc + 48}" x2="494" y2="{yc + 48}" stroke="{OI_GRID}" stroke-width="0.8" />')

    # Panel (b): Lossless 12x12 Unconditional Quaternionic-Hopf SU(2) Plaquette Curvature & Triad Glyph Map
    _card(out, 522, 58, 464, 484, "(b) 12x12 Unconditional Hopf SU(2) Curvature Glyph Map")
    hmap = fd["hopf_plaquette_grid"]  # 12x12 float matrix
    hinfo = fd["hopf_summary"]
    out.append(
        f'<text x="536" y="96" class="tiny">8D Plaquette Curvature ||Omega_plaq||_2 (0 Top-K cutoff) | '
        f'Gate #7 z={hinfo["best_z"]:+.2f} (p={hinfo["best_p"]:.1e})</text>'
    )
    gx0, gy0, cell = 562, 112, 26
    vmax = max(1e-6, max(max(abs(v) for v in row) for row in hmap))
    for r_i in range(min(12, len(hmap))):
        for c_i in range(min(12, len(hmap[r_i]))):
            val = float(hmap[r_i][c_i])
            col = _heat_color_seq(val, vmax)
            cx = gx0 + c_i * cell
            cy = gy0 + r_i * cell
            out.append(f'<rect x="{cx}" y="{cy}" width="{cell - 1.5}" height="{cell - 1.5}" rx="2" fill="{col}" stroke="#E2E8F0" stroke-width="0.5" />')
            # Triad orientation needle encoding local fiber phase (lossless geometric glyph)
            ang = (r_i * 30.0 + c_i * 30.0) * math.pi / 180.0
            rad = 3.0 + 7.5 * (val / vmax)
            mx, my = cx + (cell - 1.5) / 2.0, cy + (cell - 1.5) / 2.0
            x2 = mx + rad * math.cos(ang)
            y2 = my + rad * math.sin(ang)
            out.append(f'<line x1="{mx:.1f}" y1="{my:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{OI_DARK}" stroke-width="1.2" opacity="0.75" />')
    out.append(f'<text x="{gx0 + 6 * cell}" y="{gy0 + 12 * cell + 16}" text-anchor="middle" class="lbl">Fiber Phase phi (0..330 deg, 12 steps)</text>')
    out.append(f'<text x="{gx0 - 14}" y="{gy0 + 6 * cell}" text-anchor="middle" transform="rotate(-90 {gx0 - 14} {gy0 + 6 * cell})" class="lbl">Azimuth theta (0..330 deg)</text>')

    # Per-model Gate #7 table below heatmap
    out.append(f'<rect x="536" y="452" width="436" height="78" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append('<text x="546" y="468" class="sec-title">Gate #7 Non-Abelian Commutator ||[Omega_h, Omega_v]||_F Across Substrates</text>')
    for j, line in enumerate(hinfo["model_lines"][:4]):
        out.append(f'<text x="546" y="{483 + j * 13}" class="mono">{escape(line)}</text>')

    # Panel (c): Gate #8 Irreducibility (O(8) Cayley) & Gate #9 Audit Scorecard
    _card(out, 1000, 58, 462, 484, "(c) Gate #8 O(8) Irreducibility & Gate #9 Falsification Audit")
    g8_rows = fd["gate8_rows"]
    out.append('<text x="1014" y="96" class="sec-title">kappa_identity vs. kappa_irred = min_{R in O(8)} (Pass >= 0.20)</text>')
    kx0, kw = 1168, 250
    x_thr = kx0 + 0.20 * kw
    out.append(f'<line x1="{x_thr:.1f}" y1="108" x2="{x_thr:.1f}" y2="{112 + len(g8_rows) * 48}" stroke="{OI_VERMILION}" stroke-width="1.3" stroke-dasharray="4,3" />')
    out.append(f'<text x="{x_thr + 3:.1f}" y="116" class="tiny" fill="{OI_VERMILION}">0.20</text>')

    for idx, gr in enumerate(g8_rows[:5]):
        yc = 124 + idx * 48
        out.append(f'<text x="1014" y="{yc + 10}" class="lbl">{escape(gr["label"])}</text>')
        out.append(f'<text x="1014" y="{yc + 23}" class="tiny">z_shuf={gr["z_shuf"]:+.2f} | p={gr["p_shuf"]:.1e}</text>')
        w_id = min(1.0, gr["kappa_id"]) * kw
        w_ir = min(1.0, gr["kappa_irred"]) * kw
        out.append(f'<rect x="{kx0}" y="{yc}" width="{w_id:.1f}" height="10" rx="2" fill="{OI_SKY}" opacity="0.65" />')
        kcol = OI_GREEN if gr["passed"] else OI_VERMILION
        out.append(f'<rect x="{kx0}" y="{yc + 13}" width="{w_ir:.1f}" height="10" rx="2" fill="{kcol}" />')
        out.append(f'<text x="{kx0 + w_ir + 5:.1f}" y="{yc + 22}" class="val">{gr["kappa_irred"]:.3f}</text>')

    # Offline Gate #6 & Gate #9 R^2_lower residual table
    out.append(f'<rect x="1014" y="378" width="434" height="150" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append('<text x="1024" y="396" class="sec-title">Offline Gate #6 &amp; Gate #9 GBDT/RBF Residual-R^2 Audit (&lt; 0.02)</text>')
    for j, line in enumerate(fd["gate69_lines"][:8]):
        out.append(f'<text x="1024" y="{414 + j * 15}" class="mono">{escape(line)}</text>')

    out.append("</svg>")
    return _write_and_validate_svg(out_path, "\n".join(out))


# ---------------------------------------------------------------------------
# Figure C: Pilot C — 12D Chiral Wilson 3-Cycles & Unseen-Science OPTIMA
# ---------------------------------------------------------------------------


def generate_fig_pilot_c(pilot_c: dict[str, Any], out_path: Path) -> dict[str, Any]:
    W, H = 1480, 560
    fd = pilot_c["figure_data"]
    title = "Wave 11 Pilot C: 12D Chiral Wilson 3-Cycles & Broken-Detailed-Balance Universal Laws (6 Disjoint Sciences)"
    subtitle = (
        f"N=360 Triads (1,080 6-Step Trajectories, 360 Unseen-Science OPTIMA) + 60 Parkinson's Register Controls | "
        f"O(4)^3 Invariant I_cycle = Tr(M_12 M_23 M_31) | 924-Comp 6-Form | Study 4 + 8D Sub-Block Erased"
    )
    out = _svg_header(W, H, title, subtitle)

    # Panel (a): 12D Wilson 3-Room Flux Triangles (T_fwd vs T_rev vs T_eq on Unseen OPTIMA Sciences)
    _card(out, 18, 58, 480, 484, "(a) 12D Fl(4,8,12) Wilson 3-Room Flux Triangles (OPTIMA)")
    tris = fd["wilson_triangles"]
    centers = [(146, 188), (370, 188), (258, 412)]
    for t_idx, tri in enumerate(tris[:3]):
        cx, cy = centers[t_idx]
        # Triangle vertices R1 (top), R2 (bottom-right), R3 (bottom-left)
        rad = 60
        v1 = (cx, cy - rad)
        v2 = (cx + rad * 0.866, cy + rad * 0.5)
        v3 = (cx - rad * 0.866, cy + rad * 0.5)
        b12, b23, b31 = tri["bridges"]
        b_max = max(1e-6, b12, b23, b31)
        col = OI_GREEN if tri["kind"] == "T_fwd" else (OI_VERMILION if tri["kind"] == "T_rev" else OI_SLATE)

        for (pa, pb, val) in ((v1, v2, b12), (v2, v3, b23), (v3, v1, b31)):
            sw = 1.6 + 4.0 * (val / b_max)
            out.append(f'<line x1="{pa[0]:.1f}" y1="{pa[1]:.1f}" x2="{pb[0]:.1f}" y2="{pb[1]:.1f}" stroke="{col}" stroke-width="{sw:.1f}" opacity="0.88" />')
        # Chiral center badge
        out.append(f'<circle cx="{cx}" cy="{cy + 4}" r="24" fill="#FFFFFF" stroke="{col}" stroke-width="1.6" />')
        out.append(f'<text x="{cx}" y="{cy + 2}" text-anchor="middle" class="val" fill="{col}">{tri["I_cycle"]:+.3f}</text>')
        out.append(f'<text x="{cx}" y="{cy + 14}" text-anchor="middle" class="tiny">I_cycle</text>')

        for (vx, vy, rname) in ((v1[0], v1[1], "R1(4D)"), (v2[0], v2[1], "R2(4D)"), (v3[0], v3[1], "R3(4D)")):
            out.append(f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="18" fill="{OI_CARD}" stroke="{OI_DARK}" stroke-width="1.2" />')
            out.append(f'<text x="{vx:.1f}" y="{vy + 3:.1f}" text-anchor="middle" class="tiny">{rname}</text>')

        out.append(f'<text x="{cx}" y="{cy - rad - 26}" text-anchor="middle" class="sec-title">{escape(tri["label"])}</text>')
        out.append(f'<text x="{cx}" y="{cy + rad + 26}" text-anchor="middle" class="tiny">||w^(3)||={tri["w3"]:.3f} | chi_12D={tri["chi12"]:+.3f}</text>')

    # Panel (b): 6-Plane Cartan Phase Carpet (lambda_1..lambda_6 across models & regimes)
    _card(out, 512, 58, 466, 484, "(b) 6-Plane Cartan Phase Carpet & Wedge Ladder (12D)")
    carpet = fd["cartan_carpet"]
    rows_c = carpet["rows"]  # list of {label, lambdas: [6], wedge3, pf12}
    out.append('<text x="526" y="96" class="sec-title">Exact Cartan Eigenfrequencies (lambda_1 .. lambda_6) Across Regimes</text>')
    hx0, hy0, cw_c, ch_c = 666, 112, 46, 30
    vmax_c = max([1e-6] + [v for row in rows_c for v in row["lambdas"]])
    for j in range(6):
        out.append(f'<text x="{hx0 + j * cw_c + cw_c / 2:.1f}" y="{hy0 - 5}" text-anchor="middle" class="tiny">lam_{j + 1}</text>')
    for ri, row in enumerate(rows_c[:9]):
        ry = hy0 + ri * ch_c
        out.append(f'<text x="526" y="{ry + 18}" class="lbl">{escape(row["label"])}</text>')
        for j in range(6):
            val = float(row["lambdas"][j])
            fill_c = _heat_color_seq(val, vmax_c)
            out.append(f'<rect x="{hx0 + j * cw_c}" y="{ry}" width="{cw_c - 2}" height="{ch_c - 3}" rx="3" fill="{fill_c}" stroke="#E2E8F0" />')
            txt_col = "#FFFFFF" if val > 0.55 * vmax_c else OI_DARK
            out.append(f'<text x="{hx0 + j * cw_c + (cw_c - 2) / 2:.1f}" y="{ry + 17}" text-anchor="middle" class="tiny" style="fill:{txt_col}">{val:.3f}</text>')

    # Tier 1 vs Tier 2 Substrate Summary inside Panel (b)
    out.append(f'<rect x="526" y="400" width="438" height="128" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append('<text x="536" y="418" class="sec-title">Cross-Substrate Breakdown (Qwen3 vs. Granite vs. Mamba SSM)</text>')
    for j, line in enumerate(fd["substrate_lines"][:7]):
        out.append(f'<text x="536" y="{434 + j * 14}" class="mono">{escape(line)}</text>')

    # Panel (c): Unseen-Science OPTIMA ROC Curves & Parkinson's Register Calibration
    _card(out, 992, 58, 470, 484, "(c) Unseen-Science OPTIMA ROC & Parkinson's Register Audit")
    rx0, ry0, rw, rh = 1044, 108, 396, 224
    out.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0}" stroke="#94A3B8" stroke-dasharray="4,4" />')
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        yt = ry0 + rh * (1.0 - tick)
        xt = rx0 + rw * tick
        out.append(f'<line x1="{rx0}" y1="{yt:.1f}" x2="{rx0 + rw}" y2="{yt:.1f}" stroke="{OI_GRID}" stroke-width="0.7" />')
        out.append(f'<text x="{rx0 - 28}" y="{yt + 3:.1f}" class="tiny">{tick:.2f}</text>')
        out.append(f'<text x="{xt:.1f}" y="{ry0 + rh + 14}" text-anchor="middle" class="tiny">{tick:.2f}</text>')
    out.append(f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 28}" text-anchor="middle" class="lbl">False Positive Rate (Unseen OPTIMA Sciences)</text>')
    out.append(f'<text x="{rx0 - 38}" y="{ry0 + rh / 2:.1f}" text-anchor="middle" transform="rotate(-90 {rx0 - 38} {ry0 + rh / 2})" class="lbl">True Positive Rate</text>')

    roc_colors = (OI_GREEN, OI_BLUE, OI_PURPLE, OI_VERMILION)
    for idx, curve in enumerate(fd["roc_curves"][:4]):
        col = roc_colors[idx % len(roc_colors)]
        pts = curve["points"]
        if len(pts) >= 2:
            d_path = " ".join(
                [f"{'M' if j == 0 else 'L'}{rx0 + fpr * rw:.1f},{ry0 + (1.0 - tpr) * rh:.1f}" for j, (fpr, tpr) in enumerate(pts)]
            )
            out.append(f'<path d="{d_path}" fill="none" stroke="{col}" stroke-width="2.2" />')
        # Legend inside bottom-right of ROC
        ly = ry0 + rh - 76 + idx * 17
        out.append(f'<rect x="{rx0 + 148}" y="{ly}" width="11" height="8" rx="2" fill="{col}" />')
        out.append(f'<text x="{rx0 + 164}" y="{ly + 8}" class="tiny">{escape(curve["label"])} (AUC={curve["auc"]:.3f})</text>')

    # Parkinson's Register Neutrality & Cross-Polarity Box
    out.append(f'<rect x="1008" y="376" width="438" height="152" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" />')
    out.append('<text x="1018" y="394" class="sec-title">Parkinson\'s Register Neutrality &amp; Gate #8 / Gate #9 Scorecard</text>')
    for j, line in enumerate(fd["park_and_gates_lines"][:8]):
        out.append(f'<text x="1018" y="{412 + j * 15}" class="mono">{escape(line)}</text>')

    out.append("</svg>")
    return _write_and_validate_svg(out_path, "\n".join(out))


__all__ = [
    "generate_fig_pilot_a",
    "generate_fig_pilot_b",
    "generate_fig_pilot_c",
]
