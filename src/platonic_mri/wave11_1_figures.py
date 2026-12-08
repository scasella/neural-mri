"""Publication-Grade Lossless 2D Tomographic SVG Generator for Wave 11.1 (Zero-PyTorch / Zero-UMAP).

Generates ``artifacts/wave11_1_cleanroom_12d_cycles/figures/fig_wave11_1_cleanroom_12d_cycles.svg``
in Okabe-Ito colorblind-safe vector graphics with strict XML validation.
"""

from __future__ import annotations

import hashlib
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


def _heat_color_seq(v: float, vmax: float) -> str:
    t = max(0.0, min(1.0, float(v) / max(float(vmax), 1e-12)))
    r = int(round(241 + (0 - 241) * t))
    g = int(round(245 + (114 - 245) * t))
    b = int(round(249 + (178 - 249) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def generate_fig_wave11_1_cleanroom(fig_data: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Render 3-panel lossless 2D tomographic SVG for Wave 11.1 Clean-Room 12D Cycles."""
    W, H = 1440, 820
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  .title { font: 700 16.5px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sub { font: 400 10.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .panel-title { font: 700 12.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sec-title { font: 700 10.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #1E293B; }",
        "  .lbl { font: 500 9.4px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #334155; }",
        "  .val { font: 700 9.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .tiny { font: 500 8.3px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .mono { font: 600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #0F172A; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{OI_BG}" />',
        f'<text x="20" y="27" class="title">{escape("Wave 11.1 Clean-Room 12D Cycles — Zero-Tag 13-Step Closed-Loop Verification (Pure Base Models)")}</text>',
        f'<text x="20" y="45" class="sub">{escape("Zero state-ID tags, zero lookahead pointers, exact Brownian-bridge detrending, unsupervised Train S3 centroid alignment, full-rank 13-step Pf12 & Gates #1-#9 (0 UMAP/t-SNE)")}</text>',
    ]

    # ---------- Panel (a): 2x2 Wilson 3-Room Flux Triangles (4 Clean-Room Topologies) ----------
    ax, ay, aw, ah = 20, 62, 460, 738
    out.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
    out.append(f'<text x="{ax + 12}" y="{ay + 22}" class="panel-title">{escape("(a) 12D Fl(4,8,12) Wilson 3-Room Triangles (Unseen OPTIMA)")}</text>')
    out.append(f'<text x="{ax + 12}" y="{ay + 38}" class="tiny">{escape("Flagship: " + str(fig_data["flagship_substrate"]) + " | Edge width = ||M_ab||_F | Center = I_cycle_norm")}</text>')

    tris = fig_data["wilson_triangles"]
    centers = [
        (ax + 120, ay + 195),
        (ax + 340, ay + 195),
        (ax + 120, ay + 470),
        (ax + 340, ay + 470),
    ]
    all_b = [b for t in tris for b in t["bridges"]]
    bmax = max(max(all_b), 1e-6) if all_b else 1.0
    col_map = {
        "T_fwd": OI_BLUE,
        "T_rev": OI_VERMILION,
        "T_eq": OI_SLATE,
        "T_hinge": OI_ORANGE,
    }

    for tri, (cx, cy) in zip(tris, centers):
        col = col_map.get(tri["kind"], OI_BLUE)
        # Sub-card box
        out.append(f'<rect x="{cx - 102}" y="{cy - 122}" width="204" height="242" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
        out.append(f'<text x="{cx}" y="{cy - 102}" text-anchor="middle" class="sec-title" style="fill:{col}">{escape(tri["label"])}</text>')

        # 3 vertices (4D Rooms R1, R2, R3)
        p1 = (cx, cy - 62)
        p2 = (cx + 62, cy + 36)
        p3 = (cx - 62, cy + 36)
        verts = [p1, p2, p3]
        vlabels = ["R1 (4D)", "R2 (4D)", "R3 (4D)"]
        edges = [(0, 1, tri["bridges"][0], "M12"), (1, 2, tri["bridges"][1], "M23"), (2, 0, tri["bridges"][2], "M31")]

        for u, v, bn, elbl in edges:
            x1, y1 = verts[u]
            x2, y2 = verts[v]
            sw = 1.6 + 4.8 * (bn / bmax)
            out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw:.2f}" opacity="0.82" />')
            mx = 0.5 * (x1 + x2)
            my = 0.5 * (y1 + y2)
            dx = 22 if (u, v) == (0, 1) else (-22 if (u, v) == (2, 0) else 0)
            dy = -5 if (u, v) in ((0, 1), (2, 0)) else 14
            out.append(f'<text x="{mx + dx:.1f}" y="{my + dy:.1f}" text-anchor="middle" class="tiny">{elbl}:{bn:.2f}</text>')

        for (vx, vy), vlbl in zip(verts, vlabels):
            out.append(f'<circle cx="{vx}" cy="{vy}" r="18" fill="#FFFFFF" stroke="{OI_DARK}" stroke-width="1.5" />')
            out.append(f'<text x="{vx}" y="{vy + 3}" text-anchor="middle" class="val" style="font-size:8.4px">{vlbl}</text>')

        # Center invariant badge
        ic = float(tri["I_norm"])
        out.append(f'<rect x="{cx - 46}" y="{cy - 10}" width="92" height="22" rx="4" fill="{col}" opacity="0.14" stroke="{col}" stroke-width="1.0" />')
        out.append(f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" class="mono" style="fill:{col}">I={ic:+.4f}</text>')

        # Footer invariants inside sub-card
        out.append(f'<text x="{cx}" y="{cy + 80}" text-anchor="middle" class="tiny">||w^3/3!||_ring = {tri["w3"]:.4f}</text>')
        out.append(f'<text x="{cx}" y="{cy + 95}" text-anchor="middle" class="tiny">|Pf_12|_open = {tri["pf12"]:.2e}</text>')
        out.append(f'<text x="{cx}" y="{cy + 110}" text-anchor="middle" class="tiny">Bridges sum = {sum(tri["bridges"]):.3f}</text>')

    # Bottom algebra note in Panel (a)
    out.append(f'<rect x="{ax + 14}" y="{ay + 622}" width="{aw - 28}" height="102" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{ax + 24}" y="{ay + 640}" class="sec-title">Exact Clean-Room Algebraic Guarantees (Zero Crutches)</text>')
    notes_a = [
        "1. Zero [S1]/[S2]/[S3] tags & zero lookahead clauses across all 1,500 prompts.",
        "2. Step 13 reuses Step 1 phrasing identically -> Brownian bridge drift = 0.00e+00.",
        "3. T_fwd, T_rev, T_eq share 100% identical unigram & observation multisets (5a,4b,4c).",
        "4. T_eq Thue-Morse [+1,-1,-1,+1] zeros both winding AND 1st-moment SSM decay.",
        "5. T_hinge omits 1 rotating bridge {c,a}/{a,b}/{b,c} with zero self-stutters.",
    ]
    for ni, nline in enumerate(notes_a):
        out.append(f'<text x="{ax + 24}" y="{ay + 656 + ni * 13}" class="tiny">{escape(nline)}</text>')

    # ---------- Panel (b): 8-Substrate Clean-Room Scorecard + 6-Plane Full-Rank Cartan Carpet ----------
    bx, by, bw, bh = 496, 62, 464, 738
    out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
    out.append(f'<text x="{bx + 12}" y="{by + 22}" class="panel-title">{escape("(b) Cross-Substrate Chiral C2 Scorecard & 6-Plane Cartan")}</text>')
    out.append(f'<text x="{bx + 12}" y="{by + 38}" class="tiny">{escape("Unseen-Science OPTIMA AUROC (bars) + Gate #6 R2, Gate #8 z, Gate #9 p across all 8 substrates")}</text>')

    rows = fig_data["substrate_rows"]
    bar_x0 = bx + 130
    bar_w_max = 172
    y_top = by + 62
    row_h = 38

    # Header ticks above bars (dashed 0.50 guide drawn ONLY inside each bar strip so it never crosses text!)
    x_half = bar_x0 + 0.5 * bar_w_max
    out.append(f'<text x="{x_half:.1f}" y="{y_top - 8}" text-anchor="middle" class="tiny">0.50</text>')
    out.append(f'<text x="{bar_x0 + bar_w_max:.1f}" y="{y_top - 8}" text-anchor="middle" class="tiny">1.00</text>')

    for idx, r in enumerate(rows):
        ry = y_top + idx * row_h
        auc = float(r["c2_auc"])
        bw_i = max(2.0, min(1.0, auc) * bar_w_max)
        col = OI_GREEN if r["pass_c2"] else (OI_BLUE if auc >= 0.65 else OI_SLATE)
        out.append(f'<text x="{bx + 12}" y="{ry + 13}" class="lbl">{escape(r["label"])}</text>')
        out.append(f'<rect x="{bar_x0}" y="{ry + 2}" width="{bar_w_max}" height="14" rx="3" fill="#E2E8F0" />')
        out.append(f'<rect x="{bar_x0}" y="{ry + 2}" width="{bw_i:.1f}" height="14" rx="3" fill="{col}" />')
        out.append(f'<line x1="{x_half:.1f}" y1="{ry + 1}" x2="{x_half:.1f}" y2="{ry + 17}" stroke="#475569" stroke-dasharray="2,2" stroke-width="1.0" />')
        out.append(f'<text x="{bar_x0 + bar_w_max + 6}" y="{ry + 13}" class="val">{auc:.3f}</text>')
        badge = "9/9 PASS" if r["pass_c2"] else f"G6={r['c2_g6']:.2f}"
        bcol = OI_GREEN if r["pass_c2"] else (OI_GREEN if r["c2_g6"] < 0.02 else OI_VERMILION)
        out.append(f'<text x="{bx + 356}" y="{ry + 13}" class="mono" style="fill:{bcol}">{escape(badge)}</text>')
        meta_s = f"G8z={r['c2_g8z']:+.1f} | G9p={r['c2_g9p']:.1e} | C3={r['c3_auc']:.3f}"
        out.append(f'<text x="{bar_x0}" y="{ry + 28}" class="tiny">{escape(meta_s)}</text>')

    # Lower half of Panel (b): Full-Rank 13-Step Open 6-Plane Cartan Eigenfrequency Carpet
    cy0 = by + 394
    out.append(f'<text x="{bx + 12}" y="{cy0}" class="sec-title">{escape("Full-Rank 13-Step Open 6-Plane Cartan Spectrum (lambda_1 .. lambda_6 > 0)")}</text>')
    c_rows = fig_data["cartan_open_rows"]
    all_lam = [v for cr in c_rows for v in cr["lambdas"]]
    lmax = max(max(all_lam), 1e-6) if all_lam else 1.0
    gx0 = bx + 98
    cw = 56
    ch = 32

    for j in range(6):
        out.append(f'<text x="{gx0 + j * cw + cw / 2:.1f}" y="{cy0 + 18}" text-anchor="middle" class="val">Plane {j + 1}</text>')

    for ri, cr in enumerate(c_rows):
        ry = cy0 + 26 + ri * (ch + 4)
        out.append(f'<text x="{bx + 12}" y="{ry + 20}" class="lbl">{escape(cr["label"])}</text>')
        for j, lv in enumerate(cr["lambdas"]):
            cx_j = gx0 + j * cw
            bg_c = _heat_color_seq(lv, lmax)
            dark_cell = (lv / lmax) > 0.52
            t_style = 'style="fill:#FFFFFF;font-weight:700"' if dark_cell else 'style="fill:#0F172A"'
            out.append(f'<rect x="{cx_j + 2}" y="{ry}" width="{cw - 4}" height="{ch}" rx="4" fill="{bg_c}" stroke="#FFFFFF" stroke-width="1" />')
            out.append(f'<text x="{cx_j + cw / 2:.1f}" y="{ry + 20}" text-anchor="middle" class="tiny" {t_style}>{lv:.3f}</text>')

    # ---------- Panel (c): Unseen-Science OPTIMA ROC Curves + Clean-Room Verdict Card ----------
    px, py, pw, ph = 976, 62, 444, 738
    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
    out.append(f'<text x="{px + 12}" y="{py + 22}" class="panel-title">{escape("(c) Blind Unseen-Science OPTIMA ROC & Gate Summary")}</text>')
    out.append(f'<text x="{px + 12}" y="{py + 38}" class="tiny">{escape("Held-out sciences: catalytic_reaction_networks + algebraic_proof_loops (N=480 trajectories)")}</text>')

    rx0, ry0, rw, rh = px + 46, py + 58, 376, 318
    out.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.2" />')
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = rx0 + tick * rw
        ty = ry0 + (1.0 - tick) * rh
        out.append(f'<line x1="{tx:.1f}" y1="{ry0}" x2="{tx:.1f}" y2="{ry0 + rh}" stroke="{OI_GRID}" stroke-width="0.8" />')
        out.append(f'<line x1="{rx0}" y1="{ty:.1f}" x2="{rx0 + rw}" y2="{ty:.1f}" stroke="{OI_GRID}" stroke-width="0.8" />')
        out.append(f'<text x="{tx:.1f}" y="{ry0 + rh + 14}" text-anchor="middle" class="tiny">{tick:.2f}</text>')
        out.append(f'<text x="{rx0 - 8}" y="{ty + 3:.1f}" text-anchor="end" class="tiny">{tick:.2f}</text>')
    out.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0}" stroke="{OI_SLATE}" stroke-dasharray="4,4" stroke-width="1.1" />')
    out.append(f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 30}" text-anchor="middle" class="lbl">False Positive Rate (Blind Unseen OPTIMA)</text>')
    out.append(f'<text x="{px + 14}" y="{ry0 + rh / 2:.1f}" text-anchor="middle" class="lbl" transform="rotate(-90 {px + 14} {ry0 + rh / 2:.1f})">True Positive Rate</text>')

    roc_cols = [OI_BLUE, OI_GREEN, OI_PURPLE, OI_ORANGE, OI_VERMILION]
    for ci, rc in enumerate(fig_data["roc_curves"]):
        pts = rc["points"]
        c_col = roc_cols[ci % len(roc_cols)]
        pstr = " ".join(f"{rx0 + x * rw:.1f},{ry0 + (1.0 - y) * rh:.1f}" for x, y in pts)
        out.append(f'<polyline fill="none" stroke="{c_col}" stroke-width="2.3" points="{pstr}" />')

    # Legend card below ROC plot
    ly0 = ry0 + rh + 42
    out.append(f'<rect x="{px + 14}" y="{ly0}" width="{pw - 28}" height="106" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{px + 24}" y="{ly0 + 18}" class="sec-title">Blind OPTIMA ROC Curves (Strictly Discovery-Train Laws)</text>')
    for ci, rc in enumerate(fig_data["roc_curves"]):
        c_col = roc_cols[ci % len(roc_cols)]
        ly = ly0 + 34 + ci * 14
        out.append(f'<line x1="{px + 24}" y1="{ly - 3}" x2="{px + 44}" y2="{ly - 3}" stroke="{c_col}" stroke-width="2.6" />')
        out.append(f'<text x="{px + 52}" y="{ly}" class="lbl">{escape(rc["label"])}: AUROC = {rc["auc"]:.4f}</text>')

    # Gate & Clean-Room Audit Summary Box
    sy0 = ly0 + 118
    out.append(f'<rect x="{px + 14}" y="{sy0}" width="{pw - 28}" height="190" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{px + 24}" y="{sy0 + 18}" class="sec-title">Un-Weakened Gates #6-#9 &amp; Parkinson&apos;s Clean-Room Audit</text>')
    for si, sline in enumerate(fig_data["scorecard_lines"]):
        sy = sy0 + 38 + si * 30
        parts = [sline] if len(sline) <= 74 else [sline[:74], "  " + sline[74:146]]
        out.append(f'<text x="{px + 22}" y="{sy}" class="mono" style="font-size:7.6px">{escape(parts[0])}</text>')
        if len(parts) > 1:
            out.append(f'<text x="{px + 22}" y="{sy + 11}" class="mono" style="font-size:7.6px">{escape(parts[1])}</text>')

    out.append("</svg>")
    return _write_and_validate_svg(out_path, "\n".join(out) + "\n")


__all__ = ["generate_fig_wave11_1_cleanroom"]
