"""Publication-Grade 4-Panel Lossless 2D Tomographic SVG Generator for Wave 10 (Zero-PyTorch / Zero-UMAP).

Generates ``artifacts/wave10_base_dark_geometry/figures/fig_wave10_base_dark_geometry.svg``
in Okabe-Ito colorblind-safe vector graphics with strict XML validation and zero text overlap:
  - Panel (a): Pillar 1 3-Species (Qwen3 x Granite x Mamba) 4D Dark-Concept Alignment,
               12-Field Entropy, Gate #8 2D+2D Irreducibility, & 4-Pole Tomographic Projection.
  - Panel (b): Assay 2A 9-Layer Depth Crystallization Phase Diagram (Attention vs 64L Mamba
               CCA alignment, 4D Stable Rank SR(z), |chi_Hodge^(4D)(z)|, & kappa_irred(z)).
  - Panel (c): Assays 2B & 2C Clean-Room Gauge Topology Scorecard (9-step 4D Berry Plaquettes +
               Terminal Memory + Fibonacci-Hopf Linking vs Flat Clifford Torus vs Gate #7/#8/#9 Nulls).
  - Panel (d): Pillar 3 Real ProteinGym Unseen-Protein LODO Distal Epistasis (Gate #6-clean
               ESM-2, ProtGPT2, CCA, Qwen3 Bridge, & Zero-Shot Transfer vs Gate #9 Baselines).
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


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def generate_fig_wave10_base_dark_geometry(
    summary: dict[str, Any],
    ledger: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Render lossless 4-panel 2D tomographic SVG for Wave 10."""
    W, H = 1560, 1020
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  .title { font: 700 17px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sub { font: 400 10.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .panel-title { font: 700 12.6px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .sec-title { font: 700 10.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #1E293B; }",
        "  .lbl { font: 500 9.4px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #334155; }",
        "  .val { font: 700 9.2px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }",
        "  .tiny { font: 500 8.3px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; fill: #475569; }",
        "  .mono { font: 600 8.2px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #0F172A; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{OI_BG}" />',
    ]

    cnt = ledger["promotion_counts"]
    hdr_sub = (
        f"5 Ungated Pure Base Models (Qwen3-4B, Granite-3.1-2B, Pure Mamba-2.8B [0 Attn], ESM-2 650M, ProtGPT2) | "
        f"0 .generate(), 0 Top-K Cutoff, Un-Weakened Gates #1-#9 | "
        f"Verdicts: Tier1={cnt['TIER_1_UNIVERSAL_CROSS_SUBSTRATE']}, Tier2={cnt['TIER_2_ATTENTION_SPECIFIC_CIRCUIT']}, "
        f"Rejected={cnt['REJECTED_REDUCIBLE_OR_NULL']}"
    )
    out.append(f'<text x="20" y="28" class="title">{escape("Wave 10: Clean-Room Discovery & Falsification of 4D Dark Geometry in Pure Pre-Trained Base Models")}</text>')
    out.append(f'<text x="20" y="46" class="sub">{escape(hdr_sub)}</text>')

    # =========================================================================
    # PANEL (a): Pillar 1 — 3-Species 4D Dark Concepts + 4-Pole Tomographic Slice
    # =========================================================================
    ax, ay, aw, ah = 20, 62, 750, 464
    out.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
    out.append(f'<text x="{ax + 14}" y="{ay + 22}" class="panel-title">{escape("(a) Pillar 1: Unnamed 4D Dark Concepts (960 Passages, 3 Unseen OPTIMA Sciences)")}</text>')
    out.append(f'<text x="{ax + 14}" y="{ay + 38}" class="tiny">{escape("Train-only LEACE + Nonlinear Erasure (TF-IDF/Meadows/NLL) | Bars: Unseen-Field CCA r & Gate #8 | Right: Linear Plane-1 & Plane-2 Tomography")}</text>')

    p1 = summary["pillar1_dark_concepts"]
    t1_rooms = p1["tier1_rooms"]
    t2_rooms = p1["tier2_rooms"]

    # Left half of Panel (a): Room scorecard bars (Tier 1 R1-R4 + Tier 2 R1-R2)
    bx0 = ax + 14
    by0 = ay + 54
    out.append(f'<rect x="{bx0}" y="{by0}" width="372" height="394" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{bx0 + 10}" y="{by0 + 18}" class="sec-title">Unseen-Field 4D Room Audit (0 Top-K, Gates #6/#8/#9)</text>')
    bar_x = bx0 + 82
    bar_w = 112
    row_items = [
        ("T1 R1 (QGM)", t1_rooms[0], OI_BLUE),
        ("T1 R2 (QGM)", t1_rooms[1], OI_BLUE),
        ("T1 R3 (QGM)", t1_rooms[2], OI_BLUE),
        ("T1 R4 (QGM)", t1_rooms[3], OI_BLUE),
        ("T2 R1 (Q-G)", t2_rooms[0], OI_ORANGE),
        ("T2 R2 (Q-G)", t2_rooms[1], OI_ORANGE),
        ("T2 R3 (Q-G)", t2_rooms[2], OI_ORANGE),
        ("T2 R4 (Q-G)", t2_rooms[3], OI_ORANGE),
    ]
    for ri, (rlbl, rm, col) in enumerate(row_items):
        ry = by0 + 34 + ri * 44
        r_val = _clamp(rm["min_cross_species_r"], 0.0, 1.0)
        bw_i = max(2.0, r_val * bar_w)
        out.append(f'<text x="{bx0 + 10}" y="{ry + 12}" class="lbl">{escape(rlbl)}</text>')
        out.append(f'<rect x="{bar_x}" y="{ry + 2}" width="{bar_w}" height="12" rx="3" fill="#E2E8F0" />')
        out.append(f'<rect x="{bar_x}" y="{ry + 2}" width="{bw_i:.1f}" height="12" rx="3" fill="{col}" />')
        out.append(f'<text x="{bar_x + bar_w + 6}" y="{ry + 12}" class="val">r={rm["min_cross_species_r"]:.2f}</text>')
        g8_ok = rm["gate8"]["passed"]
        g6_ok = rm["gate6"]["passed"]
        bcol = OI_GREEN if (g8_ok and g6_ok and rm["gate9"]["passed"]) else (OI_BLUE if g6_ok else OI_VERMILION)
        badge = "ALL PASS" if (g8_ok and g6_ok and rm["gate9"]["passed"]) else ("G8 FAIL" if not g8_ok else ("G9 FAIL" if not rm["gate9"]["passed"] else "G6 FAIL"))
        out.append(f'<text x="{bx0 + 258}" y="{ry + 12}" class="mono" style="fill:{bcol}">{badge}</text>')
        meta_l = (
            f"SR={rm['stable_rank_optima']:.2f} H12={rm['field_entropy_12_heldout']:.2f} "
            f"|chi4|={rm['mean_abs_chi_hodge_4d']:.2f} k8={rm['gate8']['kappa_irred']:.2f}(z={rm['gate8']['z_brick_shuffle']:+.1f}) "
            f"G6={rm['gate6']['max_nonlinear_r2']:.3f}"
        )
        out.append(f'<text x="{bx0 + 10}" y="{ry + 27}" class="tiny">{escape(meta_l)}</text>')

    # Right half of Panel (a): Exact Linear 4-Pole Tomographic Projection of Tier 1 R1 (Plane 1 & Plane 2)
    tx0 = ax + 398
    ty0 = ay + 54
    tw = 338
    out.append(f'<rect x="{tx0}" y="{ty0}" width="{tw}" height="394" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{tx0 + 10}" y="{ty0 + 18}" class="sec-title">Tier 1 Room R1 Exact Linear 4D Tomography (0 UMAP)</text>')

    pts_r1 = t1_rooms[0]["tomographic_optima_points"]
    f_cols = {
        "Power_Grid_Dynamics": OI_BLUE,
        "Chemical_Kinetics": OI_VERMILION,
        "Infectious_Epidemiology": OI_GREEN,
    }
    for sub_i, (pl_key, pl_title, py_off) in enumerate(
        [("p1", "Plane 1 (Modes 0 vs 1) — Unseen Sciences", 30), ("p2", "Plane 2 (Modes 2 vs 3) — Orthogonal Slice", 206)]
    ):
        px_c = tx0 + 24
        py_c = ty0 + py_off + 14
        pw_c = tw - 48
        ph_c = 138
        out.append(f'<text x="{tx0 + 12}" y="{ty0 + py_off + 8}" class="lbl">{escape(pl_title)}</text>')
        out.append(f'<rect x="{px_c}" y="{py_c}" width="{pw_c}" height="{ph_c}" fill="#F8FAFC" stroke="{OI_GRID}" stroke-width="1" />')
        # Zero axes
        out.append(f'<line x1="{px_c}" y1="{py_c + ph_c/2:.1f}" x2="{px_c + pw_c}" y2="{py_c + ph_c/2:.1f}" stroke="#CBD5E1" stroke-dasharray="3,3" stroke-width="0.9" />')
        out.append(f'<line x1="{px_c + pw_c/2:.1f}" y1="{py_c}" x2="{px_c + pw_c/2:.1f}" y2="{py_c + ph_c}" stroke="#CBD5E1" stroke-dasharray="3,3" stroke-width="0.9" />')

        xs = [pt[pl_key][0] for pt in pts_r1]
        ys = [pt[pl_key][1] for pt in pts_r1]
        lim = max(max(abs(v) for v in xs + ys) if xs else 1.0, 1e-3) * 1.15
        for pt in pts_r1:
            cx = px_c + (0.5 + 0.46 * (pt[pl_key][0] / lim)) * pw_c
            cy = py_c + (0.5 - 0.46 * (pt[pl_key][1] / lim)) * ph_c
            col = f_cols.get(pt["field"], OI_SLATE)
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{col}" opacity="0.72" />')

    # Legend at bottom of right sub-card
    leg_y = ty0 + 378
    for li, (fnm, fcol) in enumerate(
        [("Power Grid", OI_BLUE), ("Chem Kinetics", OI_VERMILION), ("Epidemiology", OI_GREEN)]
    ):
        lx = tx0 + 16 + li * 106
        out.append(f'<circle cx="{lx}" cy="{leg_y - 3}" r="4" fill="{fcol}" />')
        out.append(f'<text x="{lx + 8}" y="{leg_y}" class="tiny">{fnm}</text>')

    # =========================================================================
    # PANEL (b): Assay 2A — 9-Layer Depth Crystallization Phase Diagram
    # =========================================================================
    bx, by, bw, bh = 790, 62, 750, 464
    out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
    out.append(f'<text x="{bx + 14}" y="{by + 22}" class="panel-title">{escape("(b) Assay 2A: 9-Depth Crystallization Phase Diagram (Attention vs 64L Pure Mamba SSM)")}</text>')
    out.append(f'<text x="{bx + 14}" y="{by + 38}" class="tiny">{escape("Unseen-field OPTIMA (N=180 passages x 5 steps) across z in {0.0, 0.125, ..., 1.0} | Left: Alignment & SR | Right: 4D Chirality & Gate #8")}</text>')

    p2a = summary["pillar2a_depth_sweep"]
    drows = p2a["depths"]
    zvals = [r["z_frac"] for r in drows]

    def _plot_depth_chart(
        cx0: float, cy0: float, cw: float, ch: float, title: str,
        ymin: float, ymax: float, yticks: list[float],
        series: list[tuple[str, list[float], str, str]],
        guide_y: float | None = None,
    ) -> None:
        out.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
        out.append(f'<text x="{cx0 + 10}" y="{cy0 + 18}" class="sec-title">{escape(title)}</text>')
        px0, py0, pw, ph = cx0 + 42, cy0 + 30, cw - 58, ch - 94
        out.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="{OI_GRID}" stroke-width="1" />')
        for yt in yticks:
            frac = (yt - ymin) / max(ymax - ymin, 1e-12)
            yy = py0 + (1.0 - frac) * ph
            out.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{OI_GRID}" stroke-width="0.8" />')
            out.append(f'<text x="{px0 - 6}" y="{yy + 3:.1f}" text-anchor="end" class="tiny">{yt:.2f}</text>')
        for xi, zf in enumerate(zvals):
            xx = px0 + zf * pw
            out.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" stroke="{OI_GRID}" stroke-width="0.7" />')
            if xi % 2 == 0:
                out.append(f'<text x="{xx:.1f}" y="{py0 + ph + 13}" text-anchor="middle" class="tiny">{zf:.2f}</text>')
        out.append(f'<text x="{px0 + pw/2:.1f}" y="{py0 + ph + 26}" text-anchor="middle" class="tiny">Relative Network Depth z = L / L_max</text>')
        if guide_y is not None:
            gy = py0 + (1.0 - (guide_y - ymin) / max(ymax - ymin, 1e-12)) * ph
            out.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{OI_SLATE}" stroke-dasharray="4,3" stroke-width="1.0" />')

        for si, (slbl, svals, scol, dash) in enumerate(series):
            pts = []
            for zf, sv in zip(zvals, svals):
                xx = px0 + zf * pw
                yy = py0 + (1.0 - _clamp((sv - ymin) / max(ymax - ymin, 1e-12), 0.0, 1.0)) * ph
                pts.append((xx, yy))
            pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<polyline fill="none" stroke="{scol}" stroke-width="2.2"{d_attr} points="{pstr}" />')
            for xx, yy in pts:
                out.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.1" fill="{scol}" />')

        # 2-column legend cleanly below x-axis label
        for si, (slbl, _, scol, dash) in enumerate(series):
            lx = cx0 + 14 + (si % 2) * 168
            ly = cy0 + ch - 26 + (si // 2) * 14
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 18}" y2="{ly - 3}" stroke="{scol}" stroke-width="2.2"{d_attr} />')
            out.append(f'<text x="{lx + 23}" y="{ly}" class="tiny">{escape(slbl)}</text>')

    _plot_depth_chart(
        bx + 14, by + 54, 354, 394,
        "4D CCA Alignment & Normalized Stable Rank SR/4",
        0.0, 1.0, [0.0, 0.25, 0.5, 0.75, 1.0],
        [
            ("Attn Q<->G CCA r", [r["cca_r_QG_optima"] for r in drows], OI_BLUE, ""),
            ("SSM (Q,G)<->M CCA r", [r["cca_r_SSM_mean_optima"] for r in drows], OI_VERMILION, ""),
            ("Attn Q-G SR(z)/4", [r["attn_QG_sr"] / 4.0 for r in drows], OI_SKY, "4,2"),
            ("Mamba Solo SR(z)/4", [r["solo"]["mamba"]["sr"] / 4.0 for r in drows], OI_ORANGE, "4,2"),
        ],
        guide_y=2.6 / 4.0,
    )
    _plot_depth_chart(
        bx + 382, by + 54, 354, 394,
        "4D |chi_Hodge(z)| & Gate #8 kappa_irred(z)",
        0.0, 0.8, [0.0, 0.2, 0.4, 0.6, 0.8],
        [
            ("Attn Q-G |chi4|", [r["attn_QG_abs_chi4"] for r in drows], OI_BLUE, ""),
            ("Univ QGM |chi4|", [r["univ_QGM_abs_chi4"] for r in drows], OI_GREEN, ""),
            ("Attn Q-G kappa_irred", [r["attn_QG_kappa_irred"] for r in drows], OI_PURPLE, "4,2"),
            ("Mamba Solo kappa_irred", [r["solo"]["mamba"]["kappa_irred"] for r in drows], OI_VERMILION, "4,2"),
        ],
        guide_y=0.20,
    )

    # =========================================================================
    # PANEL (c): Assays 2B & 2C — Clean-Room Gauge Topology Scorecard
    # =========================================================================
    cx, cy, cw_p, ch_p = 20, 542, 750, 458
    out.append(f'<rect x="{cx}" y="{cy}" width="{cw_p}" height="{ch_p}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
    out.append(f'<text x="{cx + 14}" y="{cy + 22}" class="panel-title">{escape("(c) Assays 2B & 2C: Clean-Room Berry Memory, 9-Step 4D Plaquettes & Hopf vs Torus")}</text>')
    out.append(f'<text x="{cx + 14}" y="{cy + 38}" class="tiny">{escape("Zero tags, zero lookahead, zero Top-K cutoff | Left: 2B Berry & 9-Step Plaquettes | Right: 2C Exact Gauss |Link| & Topology Discrimination")}</text>')

    p2bc = summary["pillar2bc_gauge_topologies"]
    b2i = p2bc["assay_2b_i_berry_memory"]
    b2ii = p2bc["assay_2b_ii_9step_4d_plaquettes"]["substrates"]
    c2 = p2bc["assay_2c_fibonacci_hopf_vs_torus"]

    # Left sub-card: Assay 2B-i Berry Terminal Memory + Assay 2B-ii 9-Step 4D Plaquettes
    lx0, ly0 = cx + 14, cy + 52
    out.append(f'<rect x="{lx0}" y="{ly0}" width="368" height="390" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{lx0 + 10}" y="{ly0 + 18}" class="sec-title">2B-i Terminal Berry Memory (Unseen Domains, 40 Pairs)</text>')

    berry_rows = [
        ("T1 Q<->G", b2i["tier1_QGM"]["Q_vs_G"], OI_BLUE),
        ("T1 Q<->M", b2i["tier1_QGM"]["Q_vs_M"], OI_GREEN),
        ("T1 G<->M", b2i["tier1_QGM"]["G_vs_M"], OI_PURPLE),
        ("T2 Q<->G", b2i["tier2_QG_Attn"]["Q_vs_G"], OI_ORANGE),
    ]
    for bi, (blbl, bd, bcol) in enumerate(berry_rows):
        ry = ly0 + 30 + bi * 25
        cval = _clamp(max(0.0, bd["mean_pair_cos"]), 0.0, 1.0)
        out.append(f'<text x="{lx0 + 10}" y="{ry + 11}" class="lbl">{escape(blbl)}</text>')
        out.append(f'<rect x="{lx0 + 74}" y="{ry + 2}" width="118" height="11" rx="3" fill="#E2E8F0" />')
        out.append(f'<rect x="{lx0 + 74}" y="{ry + 2}" width="{max(2.0, cval * 118):.1f}" height="11" rx="3" fill="{bcol}" />')
        out.append(f'<text x="{lx0 + 198}" y="{ry + 11}" class="mono">cos={bd["mean_pair_cos"]:+.3f} z={bd["z_perm_pair"]:+.1f}</text>')

    out.append(f'<line x1="{lx0 + 10}" y1="{ly0 + 136}" x2="{lx0 + 358}" y2="{ly0 + 136}" stroke="{OI_GRID}" stroke-width="1" />')
    out.append(f'<text x="{lx0 + 10}" y="{ly0 + 154}" class="sec-title">2B-ii 9-Step 4D Plaquettes (Unseen OPTIMA, Full Rank 4)</text>')

    pl_show = [
        ("T1 QGM", b2ii["Tier1_QGM_4D"]),
        ("T2 Q-G", b2ii["Tier2_QG_Attn_4D"]),
        ("Qwen3", b2ii["solo_qwen3_4D"]),
        ("Granite", b2ii["solo_granite_4D"]),
        ("Mamba", b2ii["solo_mamba_4D"]),
    ]
    for pi, (plbl, pd) in enumerate(pl_show):
        ry = ly0 + 168 + pi * 42
        c_ch = pd["candidates"]["W10_2B_Chiral"]
        c_ar = pd["candidates"]["W10_2B_PlaquetteArea"]
        auc_c = c_ch["optima_auroc_clean"]
        auc_a = c_ar["optima_auroc_clean"]
        out.append(f'<text x="{lx0 + 10}" y="{ry + 11}" class="lbl">{escape(plbl)}</text>')
        # Two stacked mini bars: Chiral AUC (blue) & Area AUC (orange)
        out.append(f'<rect x="{lx0 + 66}" y="{ry + 1}" width="110" height="8" rx="2" fill="#E2E8F0" />')
        out.append(f'<rect x="{lx0 + 66}" y="{ry + 1}" width="{max(2.0, _clamp(auc_c,0,1)*110):.1f}" height="8" rx="2" fill="{OI_BLUE}" />')
        out.append(f'<line x1="{lx0 + 121}" y1="{ry}" x2="{lx0 + 121}" y2="{ry + 10}" stroke="#475569" stroke-dasharray="2,1" stroke-width="0.9" />')
        out.append(f'<text x="{lx0 + 182}" y="{ry + 9}" class="mono">Chiral={auc_c:.3f} | Area={auc_a:.3f}</text>')
        g_line = (
            f"G7z={pd['gate7_loop_shuffle']['z_chi4']:+.1f} "
            f"G8(k={pd['gate8_2d_plus_2d']['kappa_irred']:.2f},z={pd['gate8_2d_plus_2d']['z_brick_shuffle']:+.1f}) "
            f"G9p={c_ch['gate9']['lift_p_value']:.1e}"
        )
        out.append(f'<text x="{lx0 + 66}" y="{ry + 25}" class="tiny">{escape(g_line)}</text>')

    # Right sub-card: Assay 2C Exact Gauss Linking |Link| & Topology Discrimination
    rx0, ry0 = cx + 394, cy + 52
    out.append(f'<rect x="{rx0}" y="{ry0}" width="342" height="390" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{rx0 + 10}" y="{ry0 + 18}" class="sec-title">2C Pole-Free 256-Grid: |Link| vs Analytic Benchmarks</text>')

    arefs = c2["analytic_references"]
    hsubs = c2["substrates"]
    link_rows = [
        ("Analytic Hopf", arefs["analytic_hopf_S3_to_S2"]["mean_abs_link"], OI_GREEN, f"RSA={arefs['analytic_hopf_S3_to_S2']['hopf_mantel_r']:.2f} G7z={arefs['analytic_hopf_S3_to_S2']['gate7_z']:+.1f}"),
        ("Analytic S2+S1", arefs["analytic_direct_sum_S2_plus_S1"]["mean_abs_link"], OI_SLATE, f"k8={arefs['analytic_direct_sum_S2_plus_S1']['gate8_kappa_irred']:.2f} (Unlinked)"),
        ("Analytic Torus", arefs["analytic_flat_clifford_torus"]["mean_abs_link"], OI_SLATE, f"k8={arefs['analytic_flat_clifford_torus']['gate8_kappa_irred']:.2f} (Flat U1xU1)"),
    ]
    for sname, slbl, scol in (
        ("Tier1_QGM_4D", "T1 QGM", OI_BLUE),
        ("Tier2_QG_Attn_4D", "T2 Q-G", OI_ORANGE),
        ("solo_qwen3_4D", "Qwen3", OI_SKY),
        ("solo_granite_4D", "Granite", OI_PURPLE),
        ("solo_mamba_4D", "Mamba", OI_VERMILION),
    ):
        hs = hsubs[sname]
        link_rows.append(
            (
                slbl,
                hs["gauss_linking"]["mean_abs_link"],
                scol,
                f"S2={hs['direct_sum_diagnostics']['linear_S2_base_rsa']:.2f} S1={hs['direct_sum_diagnostics']['linear_S1_phase_rsa']:.2f} k8={hs['gate8_2d_plus_2d']['kappa_irred']:.2f} {hs['topology_classification'][:14]}",
            )
        )

    for li, (llbl, lval, lcol, lmeta) in enumerate(link_rows):
        ry = ry0 + 34 + li * 43
        bw_l = max(2.0, _clamp(lval, 0.0, 1.0) * 140.0)
        out.append(f'<text x="{rx0 + 10}" y="{ry + 11}" class="lbl">{escape(llbl)}</text>')
        out.append(f'<rect x="{rx0 + 96}" y="{ry + 2}" width="140" height="11" rx="3" fill="#E2E8F0" />')
        out.append(f'<rect x="{rx0 + 96}" y="{ry + 2}" width="{bw_l:.1f}" height="11" rx="3" fill="{lcol}" />')
        out.append(f'<text x="{rx0 + 242}" y="{ry + 11}" class="val">|Lk|={lval:.3f}</text>')
        out.append(f'<text x="{rx0 + 10}" y="{ry + 26}" class="tiny">{escape(lmeta)}</text>')

    # =========================================================================
    # PANEL (d): Pillar 3 — Real ProteinGym LODO Distal Epistasis
    # =========================================================================
    dx, dy, dw, dh = 790, 542, 750, 458
    out.append(f'<rect x="{dx}" y="{dy}" width="{dw}" height="{dh}" rx="8" fill="{OI_CARD}" stroke="{OI_GRID}" stroke-width="1.2" />')
    out.append(f'<text x="{dx + 14}" y="{dy + 22}" class="panel-title">{escape("(d) Pillar 3: Real ProteinGym Unseen-Protein LODO Distal Epistasis (|i - j| >= 10)")}</text>')
    p3 = summary["pillar3_protein_epistasis"]
    p3_sub_hdr = (
        f"N={p3['n_quartets_total']} quartets | LODO Distal OPTIMA N={p3['n_lodo_optima_distal']} "
        f"({len(p3['lodo_optima_proteins'])} unseen proteins) | Erased {p3['n_confounds_c_bio']} linear+nonlinear C_bio confounds"
    )
    out.append(f'<text x="{dx + 14}" y="{dy + 38}" class="tiny">{escape(p3_sub_hdr)}</text>')

    # Upper card in Panel (d): Sign-Epistasis Rescue AUROC & |Epistasis| Spearman across substrates vs Gate #9 Lower-Order Baseline
    px_d, py_d = dx + 14, dy + 52
    out.append(f'<rect x="{px_d}" y="{py_d}" width="722" height="252" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{px_d + 10}" y="{py_d + 18}" class="sec-title">LODO Distal |i-j|>=10 Scorecard: Gate #6-Clean 4D Diamond vs Gate #9 Lower-Order Baseline</text>')

    p3_subs = p3["substrates"]
    p3_order = [
        ("CCA_ESM2_x_ProtGPT2_R1", "CCA ESM2xProtGPT2 R1", OI_BLUE),
        ("CCA_ESM2_x_ProtGPT2_R2", "CCA ESM2xProtGPT2 R2", OI_SKY),
        ("ESM2_L16_4D", "ESM-2 650M (L16)", OI_GREEN),
        ("ProtGPT2_L18_4D", "ProtGPT2 (L18 BPE)", OI_ORANGE),
        ("Qwen3_TextBridge_4D", "Qwen3-4B Text Bridge", OI_PURPLE),
    ]
    bar_x_d = px_d + 156
    bar_w_d = 150
    out.append(f'<text x="{bar_x_d + bar_w_d/2:.1f}" y="{py_d + 34}" text-anchor="middle" class="tiny">Sign-Rescue AUROC (dashed 0.50)</text>')
    out.append(f'<text x="{px_d + 412}" y="{py_d + 34}" class="tiny">|Epi| rho / Gate #6 / Gate #8 / Gate #9 Lift</text>')

    for idx_s, (sk, slbl, scol) in enumerate(p3_order):
        sd = p3_subs[sk]
        t_reg = sd["tasks"]["distal_abs_epistasis_reg"]
        t_cls = sd["tasks"]["distal_sign_epistasis_cls"]
        ry = py_d + 44 + idx_s * 40
        auc_hi = t_cls["metrics"]["lodo_distal_auroc"]
        auc_lo = t_cls["gate9"]["lower_only_eval_metric"]
        out.append(f'<text x="{px_d + 10}" y="{ry + 12}" class="lbl">{escape(slbl)}</text>')
        # Higher-order 4D clean bar + lower-order baseline marker
        out.append(f'<rect x="{bar_x_d}" y="{ry + 2}" width="{bar_w_d}" height="12" rx="3" fill="#E2E8F0" />')
        out.append(f'<rect x="{bar_x_d}" y="{ry + 2}" width="{max(2.0, _clamp(auc_hi, 0, 1) * bar_w_d):.1f}" height="12" rx="3" fill="{scol}" />')
        out.append(f'<line x1="{bar_x_d + 0.5*bar_w_d:.1f}" y1="{ry + 1}" x2="{bar_x_d + 0.5*bar_w_d:.1f}" y2="{ry + 15}" stroke="#475569" stroke-dasharray="2,2" stroke-width="0.9" />')
        # Marker diamond for Gate #9 lower-only AUROC
        lx_lo = bar_x_d + _clamp(auc_lo, 0, 1) * bar_w_d
        out.append(f'<circle cx="{lx_lo:.1f}" cy="{ry + 8}" r="3.4" fill="#FFFFFF" stroke="{OI_DARK}" stroke-width="1.3" />')
        out.append(f'<text x="{bar_x_d + bar_w_d + 6}" y="{ry + 12}" class="val">{auc_hi:.3f}</text>')

        g6_r2 = max(t_reg["gate6"]["max_nonlinear_r2"], t_cls["gate6"]["max_nonlinear_r2"])
        g8_k = sd["gate8_2d_plus_2d"]["kappa_irred"]
        g8_z = sd["gate8_2d_plus_2d"]["z_brick_shuffle"]
        rho = t_reg["metrics"]["lodo_distal_spearman_rho"]
        lift_c = t_cls["gate9"]["heldout_lift"]
        p_c = t_cls["gate9"]["lift_p_value"]
        stat_s = f"rho={rho:+.3f} | G6={g6_r2:.3f} | G8=({g8_k:.2f},z={g8_z:+.1f}) | G9: lo={auc_lo:.3f} d={lift_c:+.3f}(p={p_c:.1e})"
        out.append(f'<text x="{px_d + 362}" y="{ry + 12}" class="mono" style="font-size:7.6px">{escape(stat_s)}</text>')
        reg_line = (
            f"Reg G9: lo_R2={t_reg['gate9']['lower_only_eval_metric']:+.3f} -> "
            f"comb={t_reg['gate9']['combined_eval_metric']:+.3f} "
            f"(p={t_reg['gate9']['lift_p_value']:.1e}) | G7_fro_z={sd['gate7_corner_scramble']['z_diamond_fro']:+.1f}"
        )
        out.append(f'<text x="{px_d + 10}" y="{ry + 27}" class="tiny">{escape(reg_line)}</text>')

    # Lower card in Panel (d): Zero-Shot ESM-2 -> ProtGPT2 Transfer & Cross-Modal Alignment Summary
    by_d = py_d + 264
    out.append(f'<rect x="{px_d}" y="{by_d}" width="722" height="126" rx="6" fill="#FFFFFF" stroke="{OI_GRID}" stroke-width="1.0" />')
    out.append(f'<text x="{px_d + 10}" y="{by_d + 18}" class="sec-title">Cross-Species Protein Alignment, Zero-Shot ESM-2 -&gt; ProtGPT2 Transfer &amp; Qwen3 Text Bridge</text>')
    ep_al = p3["esm2_vs_protgpt2_mobius_align_lodo_distal"]
    eq_al = p3["esm2_vs_qwen3_textbridge_mobius_align_lodo_distal"]
    zs = p3["zero_shot_esm2_to_protgpt2_transfer"]
    short_prots = ", ".join(p.split("_")[0] + "_" + p.split("_")[1] for p in p3["lodo_optima_proteins"])
    lines_d = [
        f"1. Unseen LODO Proteins ({short_prots}): N={p3['n_lodo_optima_distal']} distal (|i-j|>=10), {p3['n_sign_rescue_lodo_distal']} sign-rescue.",
        f"2. Cross-Species Mobius Alignment (ESM-2 <-> ProtGPT2): r={ep_al['pearson_r']:+.4f} (z={ep_al['z_perm']:+.2f}, p={ep_al['p_perm']:.2e}).",
        f"3. Cross-Modal Protein <-> Text (ESM-2 <-> Qwen3-4B): r={eq_al['pearson_r']:+.4f} (z={eq_al['z_perm']:+.2f}, p={eq_al['p_perm']:.2e}).",
        f"4. Zero-Shot ESM-2 -> ProtGPT2 (0% fit): |Epi| r={zs['reg_lodo_distal_pearson_r']:+.4f} (rho={zs['reg_lodo_distal_spearman_rho']:+.4f}, p={zs['reg_lodo_distal_p']:.2e}) | Rescue AUC={zs['cls_lodo_distal_auroc']:.4f}.",
        "5. Markers: hollow circle = Gate #9 lower-order 1D+2D+C_bio baseline; colored bar = Gate #6-clean 4D diamond law.",
    ]
    for li, ln in enumerate(lines_d):
        out.append(f'<text x="{px_d + 12}" y="{by_d + 38 + li * 17}" class="mono" style="font-size:7.6px">{escape(ln)}</text>')

    out.append("</svg>")
    return _write_and_validate_svg(out_path, "\n".join(out) + "\n")


__all__ = ["generate_fig_wave10_base_dark_geometry"]
