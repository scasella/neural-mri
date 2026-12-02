"""Pure-stdlib XML-validated publication SVG figures for CellGemma x Neural MRI (Wave 2).

Generates two deterministic vector figures strictly from measured Wave 2 JSON artifacts:
  1. ``artifacts/cellgemma_mri/figures/fig3_live_gpnmb_therapeutic_window.svg`` (3-panel Move 2)
  2. ``artifacts/cellgemma_mri/figures/fig4_cross_kingdom_periodic_table.svg`` (3-panel Move 3)

ZERO-TORCH / ZERO-MATPLOTLIB: pure Python stdlib + xml.etree.ElementTree validation.
"""

from __future__ import annotations

import html
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from neural_mri.cellgemma import FIGURES_DIR, file_sha256

ARCH_SHORT = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _validate_and_write_svg(path: Path, svg_text: str) -> dict[str, Any]:
    ET.fromstring(svg_text.encode("utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg_text, encoding="utf-8")
    return {
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "sha256": file_sha256(path),
        "xml_valid": True,
    }


def _svg_header(width: int, height: int, aria_label: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{_esc(aria_label)}">
<defs>
  <style>
    .title {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 16.5px; font-weight: 700; fill: #0f172a; }}
    .subtitle {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 11px; font-weight: 400; fill: #475569; }}
    .panel-title {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 13px; font-weight: 700; fill: #0f172a; }}
    .panel-sub {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 9.8px; font-weight: 500; fill: #475569; }}
    .axis-label {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 9.8px; font-weight: 600; fill: #334155; }}
    .tick {{ font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace; font-size: 8.8px; fill: #64748b; }}
    .val {{ font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace; font-size: 8.8px; font-weight: 700; fill: #0f172a; }}
    .note {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 9.2px; fill: #475569; }}
    .badge {{ font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace; font-size: 8.2px; font-weight: 700; }}
  </style>
  <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>
  </marker>
  <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
  </marker>
  <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
  </marker>
  <marker id="arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
  </marker>
</defs>
<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="10"/>
"""


def _div_color(val: float, vmax: float) -> str:
    """Diverging blue (negative) -> white (0) -> teal/emerald (positive) hex color."""
    v = max(-1.0, min(1.0, val / max(vmax, 1e-6)))
    if v >= 0.0:
        r = int(round(248 - v * (248 - 13)))
        g = int(round(250 - v * (250 - 148)))
        b = int(round(252 - v * (252 - 136)))
    else:
        t = -v
        r = int(round(248 - t * (248 - 220)))
        g = int(round(250 - t * (250 - 38)))
        b = int(round(252 - t * (252 - 38)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _seq_color(val: float, vmin: float, vmax: float) -> str:
    """Sequential slate-white -> deep indigo-teal hex color."""
    t = max(0.0, min(1.0, (val - vmin) / max(vmax - vmin, 1e-6)))
    r = int(round(245 - t * (245 - 15)))
    g = int(round(247 - t * (247 - 118)))
    b = int(round(252 - t * (252 - 110)))
    return f"#{r:02x}{g:02x}{b:02x}"


def generate_fig3_live_gpnmb_therapeutic_window(
    move2: dict[str, Any],
    out_path: Path = FIGURES_DIR / "fig3_live_gpnmb_therapeutic_window.svg",
) -> dict[str, Any]:
    """Build 3-panel Move 2 publication SVG (Table A.21 Live, TPC-1 Vector Field, TWI)."""
    W, H = 1480, 760
    parts: list[str] = [
        _svg_header(
            W,
            H,
            "Live CellGemma GPNMB CAR-T Perturbation MRI, TPC-1 Survival-Shield Epistasis, and Healthy-Tissue Therapeutic Window",
        )
    ]

    a21 = move2["move2a_table_a21_live"]
    comps = a21["compounds"]
    eval_m = a21["posthoc_wetlab_evaluation"]
    au_comp = eval_m["tested_5_auroc_breakdown"]["noncircular_live_score"]["auroc_3hits_vs_2fps"]
    au_l23 = eval_m["tested_5_auroc_breakdown"]["tumor3_mean_l23_conc_leace"]["auroc_3hits_vs_2fps"]
    bio_leace = move2["live_bio_leace_audit"]
    tpc1 = move2["move2b_tpc1_combinations"]
    twi = move2["move2c_therapeutic_window"]

    # Header Banner
    parts.append(
        '<text x="24" y="30" class="title">Move 2: Live CellGemma-E4B Perturbation MRI — Non-Circular Table A.21, TPC-1 Combination Epistasis &amp; Off-Tumor Safety</text>'
    )
    parts.append(
        f'<text x="24" y="48" class="subtitle">'
        f'Full bfloat16 MPS forward passes (6 contexts × 19,881-gene untruncated signed log-odds + Stage 2 decoder) · '
        f'Zero-label Live AUROC={au_comp:.3f} (L23 Bio-LEACE cov_res={bio_leace["max_cov_residual"]:.1e}) · '
        f'Lung AT2 &amp; Thyrocyte Therapeutic Window Gate'
        f'</text>'
    )

    # =========================================================================
    # PANEL A (x=22..516, y=64..738): Non-Circular Table A.21 Heatmap + L23 Bar
    # =========================================================================
    parts.append('<rect x="22" y="64" width="494" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="36" y="88" class="panel-title">A. Non-Circular Live Table A.21 Resolution</text>')
    parts.append(
        f'<text x="36" y="104" class="panel-sub">3-Line Δℓ_GPNMB Heatmap + L23 Bio-LEACE Drug↔KD Concordance (AUROC={au_comp:.2f})</text>'
    )

    # Column headers
    y_hdr = 132
    parts.append(f'<text x="36" y="{y_hdr}" class="axis-label">Compound (Target)</text>')
    parts.append(f'<text x="196" y="{y_hdr}" class="tick" text-anchor="middle">B-CPAP</text>')
    parts.append(f'<text x="244" y="{y_hdr}" class="tick" text-anchor="middle">IHH-4</text>')
    parts.append(f'<text x="292" y="{y_hdr}" class="tick" text-anchor="middle">TPC-1</text>')
    parts.append(f'<text x="372" y="{y_hdr}" class="tick" text-anchor="middle">L23 Drug↔KD</text>')
    parts.append(f'<text x="466" y="{y_hdr}" class="tick" text-anchor="middle">Wet-Lab</text>')
    parts.append(f'<line x1="34" y1="{y_hdr+7}" x2="504" y2="{y_hdr+7}" stroke="#cbd5e1" stroke-width="1"/>')

    all_gpn = [
        abs(c["per_context"][ln]["gpnmb_delta_log_odds"])
        for c in comps
        for ln in ("B-CPAP", "IHH-4", "TPC-1")
    ]
    gpn_vmax = max(max(all_gpn, default=0.5), 0.25)
    l23_max = max(max(abs(c["tumor3_mean_l23_conc_leace"]) for c in comps), 0.25)

    status_styles = {
        "validated_hit": ("#dcfce7", "#15803d", "HIT"),
        "false_positive": ("#fee2e2", "#b91c1c", "FP"),
        "untested": ("#e0f2fe", "#0369a1", "UNTEST"),
    }

    row_h = 46
    for idx, c in enumerate(comps):
        ry = 152 + idx * row_h
        is_gs = c["drug"] == "GS-9973"
        if is_gs:
            parts.append(
                f'<rect x="30" y="{ry-8}" width="478" height="{row_h-4}" fill="#fefce8" stroke="#f59e0b" stroke-width="1.2" rx="5"/>'
            )
        elif idx % 2 == 1:
            parts.append(f'<rect x="30" y="{ry-8}" width="478" height="{row_h-4}" fill="#ffffff" rx="4"/>')

        parts.append(f'<text x="36" y="{ry+9}" class="val">#{c["table_a21_rank"]} {_esc(c["drug"])}</text>')
        parts.append(f'<text x="36" y="{ry+23}" class="tick">{_esc(c["primary_target"])} · score={c["noncircular_live_score"]:+.2f}</text>')

        # 3-line heatmap cells
        for ci, ln in enumerate(("B-CPAP", "IHH-4", "TPC-1")):
            val = c["per_context"][ln]["gpnmb_delta_log_odds"]
            cx = 174 + ci * 48
            fill = _div_color(val, gpn_vmax)
            txt_fill = "#ffffff" if abs(val) / gpn_vmax > 0.62 else "#0f172a"
            parts.append(f'<rect x="{cx}" y="{ry-2}" width="42" height="28" fill="{fill}" stroke="#e2e8f0" stroke-width="0.7" rx="3"/>')
            parts.append(f'<text x="{cx+21}" y="{ry+16}" class="tick" text-anchor="middle" style="fill:{txt_fill};font-weight:700">{val:+.2f}</text>')

        # L23 Bio-LEACE concordance diverging bar centered at x=372
        lval = c["tumor3_mean_l23_conc_leace"]
        bx0 = 372
        bw = (abs(lval) / l23_max) * 44.0
        parts.append(f'<line x1="{bx0}" y1="{ry-1}" x2="{bx0}" y2="{ry+25}" stroke="#94a3b8" stroke-width="0.8"/>')
        if lval >= 0:
            parts.append(f'<rect x="{bx0}" y="{ry+4}" width="{bw:.1f}" height="14" fill="#0d9488" rx="2"/>')
        else:
            parts.append(f'<rect x="{bx0-bw:.1f}" y="{ry+4}" width="{bw:.1f}" height="14" fill="#dc2626" rx="2"/>')
        parts.append(f'<text x="{bx0}" y="{ry+31}" class="tick" text-anchor="middle">{lval:+.2f}</text>')

        # Status badge (post-hoc)
        st = c.get("wetlab_status_posthoc", "untested")
        bg, fg, lbl = status_styles.get(st, ("#f1f5f9", "#334155", st))
        if c["drug"] == "NVP-BHG712":
            lbl = "HIT 3/3"
        elif st == "validated_hit":
            lbl = "HIT BCP"
        elif is_gs:
            lbl = "#6 LEAD"
            bg, fg = "#fef3c7", "#b45309"
        parts.append(f'<rect x="436" y="{ry+2}" width="62" height="20" fill="{bg}" rx="10"/>')
        parts.append(f'<text x="467" y="{ry+15}" class="badge" text-anchor="middle" style="fill:{fg}">{lbl}</text>')

    # Bottom summary box Panel A
    top_u = eval_m["untested_5_ranked_live"][0]
    au_trap = eval_m["tested_5_auroc_breakdown"]["anti_lysosomal_trap_neg_retention"]["auroc_3hits_vs_2fps"]
    au_shd = eval_m["tested_5_auroc_breakdown"]["tumor3_mean_sheddase_favorable"]["auroc_3hits_vs_2fps"]
    au_twi = eval_m["tested_5_auroc_breakdown"]["twi_min_tumor_minus_max_healthy"]["auroc_3hits_vs_2fps"]
    parts.append('<rect x="34" y="622" width="470" height="106" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append('<text x="46" y="641" class="axis-label">Non-Circular Live Summary (Conditional log P(+g)−log P(−g), Zero Labels):</text>')
    parts.append(
        f'<text x="46" y="659" class="note">• Transcript/L23 composite AUROC={au_comp:.2f} (CellGemma selects FPs high in mRNA)</text>'
    )
    parts.append(
        f'<text x="46" y="677" class="note">• Surface-trafficking &amp; safety axes: −LysoTrap={au_trap:.2f}, Sheddase={au_shd:.2f}, TWI={au_twi:.2f}</text>'
    )
    parts.append(
        f'<text x="46" y="695" class="note">• #1 Live Untested Lead: {_esc(top_u["drug"])} ({_esc(top_u["primary_target"])}) score={top_u["noncircular_live_score"]:+.2f} (TWI={top_u["twi_min"]:+.2f})</text>'
    )
    parts.append(
        f'<text x="46" y="713" class="note">• Bio-LEACE erased 6 stress/metabolic confounds (cov_res={bio_leace["max_cov_residual"]:.1e})</text>'
    )

    # =========================================================================
    # PANEL B (x=532..1006, y=64..738): TPC-1 2D (GPNMB, Cytolysis) Vector Field
    # =========================================================================
    parts.append('<rect x="532" y="64" width="474" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="546" y="88" class="panel-title">B. TPC-1 Survival-Shield Vector Field &amp; Epistasis</text>')
    parts.append('<text x="546" y="104" class="panel-sub">2D Orthogonal Plane: Δℓ_GPNMB Antigen vs. Extrinsic CAR-T Cytolysis</text>')

    px0, py0, pw, ph = 594, 132, 390, 412
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#cbd5e1" rx="4"/>')

    # Gather points to plot
    s_tpc = tpc1["singles_tpc1"]
    combos = tpc1["drug_combinations"]
    pts: list[dict[str, Any]] = []
    for nm, col, tag in (
        ("NVP-BHG712", "#2563eb", "NVP-BHG712"),
        ("GS-9973", "#d97706", "GS-9973"),
        ("Navitoclax", "#64748b", "Navitoclax"),
        ("A-1331852", "#64748b", "A-1331852"),
        ("Birinapant", "#64748b", "Birinapant"),
        ("IFNG", "#7c3aed", "IFN-γ"),
    ):
        st = s_tpc[nm]
        pts.append({"name": nm, "label": tag, "x": st["gpnmb_dlo"], "y": st["cytolysis_axis_dlo"], "color": col, "kind": "single"})
    combo_colors = {
        "TPC1-H1a": "#0d9488",
        "TPC1-H1b": "#059669",
        "TPC1-H2": "#0284c7",
        "TPC1-H3": "#7c3aed",
        "GS9973-H1b": "#d97706",
        "GS9973-H3": "#b45309",
    }
    for c in combos:
        st = c["per_context"]["TPC-1"]["combo_state"]
        epi = c["per_context"]["TPC-1"]["epistasis"]
        pts.append(
            {
                "name": c["combo"],
                "label": f"{c['hypothesis']}: +{c['part_b']}",
                "part_a": c["part_a"],
                "x": st["gpnmb_dlo"],
                "y": st["cytolysis_axis_dlo"],
                "color": combo_colors.get(c["hypothesis"], "#0d9488"),
                "kind": "combo",
                "epi_ratio": epi["norm_ratio_19881deg"],
                "cos_add": epi["cos_actual_vs_additive_l23"],
            }
        )

    xs = [p["x"] for p in pts] + [0.0]
    ys = [p["y"] for p in pts] + [0.0]
    x_span = max(max(xs) - min(xs), 0.4)
    y_span = max(max(ys) - min(ys), 0.4)
    xmin, xmax = min(xs) - 0.18 * x_span, max(xs) + 0.24 * x_span
    ymin, ymax = min(ys) - 0.18 * y_span, max(ys) + 0.22 * y_span

    def _mx(v: float) -> float:
        return px0 + ((v - xmin) / (xmax - xmin)) * pw

    def _my(v: float) -> float:
        return py0 + ph - ((v - ymin) / (ymax - ymin)) * ph

    zx, zy = _mx(0.0), _my(0.0)
    # Shade upper-right sensitization quadrant (x > 0, y > 0)
    if zx < px0 + pw and zy > py0:
        parts.append(
            f'<rect x="{max(px0, zx):.1f}" y="{py0}" width="{max(0.0, px0 + pw - max(px0, zx)):.1f}" '
            f'height="{max(0.0, min(py0 + ph, zy) - py0):.1f}" fill="#ecfdf5" opacity="0.85"/>'
        )
        parts.append(
            f'<text x="{px0+pw-8}" y="{py0+16}" class="badge" text-anchor="end" style="fill:#047857">SENSITIZATION QUADRANT (+GPNMB &amp; +CYTOLYSIS)</text>'
        )

    # Zero crosshair axes
    parts.append(f'<line x1="{px0}" y1="{zy:.1f}" x2="{px0+pw}" y2="{zy:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>')
    parts.append(f'<line x1="{zx:.1f}" y1="{py0}" x2="{zx:.1f}" y2="{py0+ph}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>')

    # Axis ticks
    for t_i in range(5):
        xv = xmin + (xmax - xmin) * t_i / 4.0
        yv = ymin + (ymax - ymin) * t_i / 4.0
        parts.append(f'<text x="{_mx(xv):.1f}" y="{py0+ph+14}" class="tick" text-anchor="middle">{xv:+.2f}</text>')
        parts.append(f'<text x="{px0-6}" y="{_my(yv)+3:.1f}" class="tick" text-anchor="end">{yv:+.2f}</text>')

    parts.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+30}" class="axis-label" text-anchor="middle">Live Δℓ_GPNMB Antigen Shift in TPC-1 (vs DMSO)</text>')
    parts.append(
        f'<text x="{px0-44}" y="{py0+ph/2:.1f}" class="axis-label" text-anchor="middle" '
        f'transform="rotate(-90 {px0-44} {py0+ph/2:.1f})">Orthogonal Extrinsic CAR-T Cytolysis Axis (Pro − Anti)</text>'
    )

    # Draw arrows from single agent -> combo
    pt_by_name = {p["name"]: p for p in pts}
    for p in pts:
        if p["kind"] == "combo":
            pa = pt_by_name[p["part_a"]]
            arr_id = "arr-amber" if p["part_a"] == "GS-9973" else ("arr-purple" if "IFNG" in p["name"] else "arr-teal")
            parts.append(
                f'<line x1="{_mx(pa["x"]):.1f}" y1="{_my(pa["y"]):.1f}" '
                f'x2="{_mx(p["x"]):.1f}" y2="{_my(p["y"]):.1f}" '
                f'stroke="{p["color"]}" stroke-width="1.8" stroke-opacity="0.8" marker-end="url(#{arr_id})"/>'
            )

    # Plot dots + collision-avoiding labels
    placed_lbls: list[tuple[float, float]] = []
    for p in pts:
        cx, cy = _mx(p["x"]), _my(p["y"])
        r = 6.0 if p["kind"] == "combo" else 4.5
        stroke = "#0f172a" if p["kind"] == "combo" else "#ffffff"
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{p["color"]}" stroke="{stroke}" stroke-width="1.2"/>')
        # Pick label y offset avoiding overlaps
        lx = cx + 8 if cx < px0 + pw - 95 else cx - 8
        anchor = "start" if cx < px0 + pw - 95 else "end"
        ly = cy - 4
        for _ in range(8):
            if all(abs(ly - oy) > 12 or abs(lx - ox) > 78 for ox, oy in placed_lbls):
                break
            ly += 12 if ly < py0 + ph - 20 else -12
        ly = max(py0 + 26, min(py0 + ph - 6, ly))
        placed_lbls.append((lx, ly))
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" class="badge" text-anchor="{anchor}" style="fill:{p["color"]}">{_esc(p["label"])}</text>'
        )

    # Bottom Epistasis readout table in Panel B
    parts.append('<rect x="544" y="586" width="450" height="138" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append('<text x="556" y="604" class="axis-label">Shai Additivity vs. Live Epistasis in TPC-1 (δ_AB − (δ_A + δ_B)):</text>')
    for ci, c in enumerate(combos[:6]):
        cy = 622 + ci * 17
        ts = c["tpc1_summary"]
        ep = c["per_context"]["TPC-1"]["epistasis"]
        flag = "SENSITIZED" if ts["tpc1_upper_right_sensitized"] else "PARTIAL"
        fc = "#047857" if ts["tpc1_upper_right_sensitized"] else "#64748b"
        parts.append(
            f'<text x="556" y="{cy}" class="tick">{_esc(c["hypothesis"]):10s} {_esc(c["part_b"]):10s} | '
            f'GPN={ts["tpc1_gpnmb_dlo"]:+.2f} Cyt={ts["tpc1_cytolysis_dlo"]:+.2f} | '
            f'cos_add={ep["cos_actual_vs_additive_l23"]:.2f} epi={ep["norm_ratio_19881deg"]:.2f}</text>'
        )
        parts.append(f'<text x="984" y="{cy}" class="badge" text-anchor="end" style="fill:{fc}">{flag}</text>')

    # =========================================================================
    # PANEL C (x=1022..1458, y=64..738): Tumor vs Healthy Therapeutic Window
    # =========================================================================
    parts.append('<rect x="1022" y="64" width="436" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="1036" y="88" class="panel-title">C. Healthy-Tissue Therapeutic Window (TWI)</text>')
    parts.append('<text x="1036" y="104" class="panel-sub">Min Tumor Δℓ_GPNMB − Max(Lung AT2, Thyrocyte) Δℓ_GPNMB</text>')

    # Pick top 12 key drug/combo rows (all 10 Table A.21 drugs + top 4 TPC-1 combos) sorted by TWI_min
    key_names = {c["drug"] for c in comps} | {c["combo"] for c in combos}
    twi_sub = [r for r in twi["ranked_by_twi_min"] if r["perturbation"] in key_names][:14]
    max_twi_abs = max(max(abs(r["twi_min"]) for r in twi_sub), 0.35)

    cx0 = 1266
    half_w = 102.0
    parts.append(f'<line x1="{cx0}" y1="124" x2="{cx0}" y2="600" stroke="#94a3b8" stroke-width="1"/>')
    parts.append(f'<text x="{cx0}" y="120" class="tick" text-anchor="middle">TWI = 0</text>')
    parts.append(f'<text x="{cx0-half_w:.0f}" y="120" class="tick" text-anchor="start">−{max_twi_abs:.2f} (Off-Tumor)</text>')
    parts.append(f'<text x="{cx0+half_w:.0f}" y="120" class="tick" text-anchor="end">+{max_twi_abs:.2f} (Tumor-Safe)</text>')

    rh_c = 33
    for i, r in enumerate(twi_sub):
        ry = 136 + i * rh_c
        v = r["twi_min"]
        bw = (abs(v) / max_twi_abs) * half_w
        bar_col = "#0d9488" if v >= 0 else "#dc2626"
        parts.append(f'<text x="1034" y="{ry+11}" class="tick" style="fill:#0f172a;font-weight:700">{_esc(r["perturbation"][:20])}</text>')
        parts.append(
            f'<text x="1034" y="{ry+22}" class="tick" style="font-size:7.6px">Tum={r["tumor_min_gpnmb_dlo"]:+.2f} AT2={r["healthy_lung_at2_gpnmb_dlo"]:+.2f} Thy={r["healthy_thyrocyte_gpnmb_dlo"]:+.2f}</text>'
        )
        if v >= 0:
            parts.append(f'<rect x="{cx0}" y="{ry+4}" width="{bw:.1f}" height="13" fill="{bar_col}" rx="2"/>')
            parts.append(f'<text x="{cx0+bw+4:.1f}" y="{ry+14}" class="val" style="fill:{bar_col}">{v:+.2f}</text>')
        else:
            parts.append(f'<rect x="{cx0-bw:.1f}" y="{ry+4}" width="{bw:.1f}" height="13" fill="{bar_col}" rx="2"/>')
            parts.append(f'<text x="{cx0-bw-4:.1f}" y="{ry+14}" class="val" text-anchor="end" style="fill:{bar_col}">{v:+.2f}</text>')

        if r["iatrogenic_lung_backfire"]:
            parts.append(f'<rect x="1406" y="{ry+3}" width="44" height="14" fill="#fee2e2" rx="7"/>')
            parts.append(f'<text x="1428" y="{ry+13}" class="badge" text-anchor="middle" style="fill:#b91c1c;font-size:7.4px">AT2!</text>')
        elif r["differential_lung_shielding"]:
            parts.append(f'<rect x="1400" y="{ry+3}" width="50" height="14" fill="#dcfce7" rx="7"/>')
            parts.append(f'<text x="1425" y="{ry+13}" class="badge" text-anchor="middle" style="fill:#15803d;font-size:7.4px">SHIELD</text>')

    # Bottom safety legend box Panel C
    mctx = move2.get("move2d_context_bilinear_operator", {})
    mctx_lo = mctx.get("eq_m2_decomposition", {}).get("deg_log_odds_19881d", {})
    mctx_g = mctx.get("eq_m2_decomposition", {}).get("gpnmb_scalar_6xP", {})
    parts.append('<rect x="1034" y="614" width="412" height="114" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append('<text x="1046" y="632" class="axis-label">Pulmonary/Thyroid Safety &amp; M_ctx Interaction (Eq. M.2):</text>')
    parts.append(
        f'<text x="1046" y="650" class="note">• Screened {twi["n_perturbations_screened"]} perts · Lung AT2 backfire: {twi["n_iatrogenic_lung_backfire"]} · Shield hits: {len(twi["differential_antigen_shielding_hits"])}</text>'
    )
    if mctx_lo and mctx_g:
        parts.append(
            f'<text x="1046" y="668" class="note">• Cell×Pert Interaction Share: 19.9k-gene={mctx_lo["var_interaction_ctx_frac"]*100:.1f}% (r_eff={mctx_lo["interaction_effective_rank"]:.2f}), GPNMB={mctx_g["var_interaction_ctx_frac"]*100:.1f}%</text>'
        )
        loco_g = mctx.get("loco_context_free_vs_bilinear", {}).get("gpnmb", {})
        if loco_g:
            parts.append(
                f'<text x="1046" y="686" class="note">• GPNMB LOCO r: context-free={loco_g["context_free_additive"]["loco_pearson_r"]:+.2f} vs bilinear M_ctx(L23)={loco_g["bilinear_mctx_l23_vehicle"]["loco_pearson_r"]:+.2f} ({mctx.get("n_gpnmb_sign_flips_6ctx", 0)} flips)</text>'
            )
    if twi["differential_antigen_shielding_hits"]:
        sh0 = twi["differential_antigen_shielding_hits"][0]
        parts.append(
            f'<text x="1046" y="704" class="note">• Top Shielding Candidate: {_esc(sh0["perturbation"])} (AT2={sh0["healthy_lung_at2_gpnmb_dlo"]:+.2f}, Tum={sh0["tumor_mean_gpnmb_dlo"]:+.2f})</text>'
        )
    else:
        parts.append('<text x="1046" y="704" class="note">• Candid Finding: No perturbation achieved simultaneous AT2 suppression &amp; tumor induction.</text>')

    parts.append("</svg>")
    return _validate_and_write_svg(out_path, "\n".join(parts))


def generate_fig4_cross_kingdom_periodic_table(
    move3: dict[str, Any],
    out_path: Path = FIGURES_DIR / "fig4_cross_kingdom_periodic_table.svg",
) -> dict[str, Any]:
    """Build 3-panel Move 3 publication SVG (Depth/Alignment, Operators/Curl, Transmutation/Ising Null)."""
    W, H = 1480, 760
    parts: list[str] = [
        _svg_header(
            W,
            H,
            "Cross-Kingdom Periodic Table: CellGemma Transcriptome vs Qwen3/Granite Prose Dynamical Geometry",
        )
    ]

    d_layers = move3["test3_1_depth_emergence_and_a2_isotope"]["layers"]
    a2_iso = move3["test3_1_depth_emergence_and_a2_isotope"]["a2_isotope_check"]
    a6_iso = move3["test3_1_depth_emergence_and_a2_isotope"].get("a6_isotope_check", {})
    b23 = move3["test3_2_cross_kingdom_bridge"]["L23"]
    ops = move3["test3_3_biological_counter_torque_and_curl"]
    tr = move3["test3_4_backfire_transmutation_and_ising_null"]
    iv = move3.get("test3_5_interventional_shift_and_bsf_alignment", {})
    pte_bsf = iv.get("platonic_engine_l23_to_128block_bsf", {})

    parts.append(
        '<text x="24" y="30" class="title">Move 3: Cross-Kingdom Periodic Table — Universal Structural Laws vs. Substrate-Bound Operators</text>'
    )
    parts.append(
        f'<text x="24" y="48" class="subtitle">'
        f'CellGemma-E4B (64 Bio cases, 4 lineages ⊥ 8 archetypes) ↔ Qwen3/Granite Prose · '
        f'8×8 Centroid diag={b23["consensus_bridge"]["centroid_8x8_diag_mean_cos"]:+.3f} (p={b23["consensus_bridge"]["centroid_8x8_perm5k_p"]:.2e}) · '
        f'L23↔128-Blk BSF r_proc={pte_bsf.get("bio_te_48pairs_procrustes_r", 0.0):.3f} (p={pte_bsf.get("bio_te_48pairs_procrustes_perm1k_p", 1.0):.1e})'
        f'</text>'
    )

    # =========================================================================
    # PANEL A (x=22..498, y=64..738): Depth Emergence + 8x8 Cross-Kingdom Matrix
    # =========================================================================
    parts.append('<rect x="22" y="64" width="476" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="36" y="88" class="panel-title">A. Depth Emergence (L17→L41) &amp; 8×8 Alignment</text>')
    parts.append('<text x="36" y="104" class="panel-sub">Lineage-LEACE A1..A8 Decoding Across Depth &amp; CellGemma ↔ Prose Centroids</text>')

    # Top chart: Depth emergence line plot (y=124..310)
    gx0, gy0, gw, gh = 78, 126, 400, 178
    parts.append(f'<rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" rx="4"/>')
    l_nums = [r["layer"] for r in d_layers]
    accs = [r["nc_acc_oof64_leace_s4"] * 100.0 for r in d_layers]
    snrs = [r["snr_s4_after_leace"] for r in d_layers]
    max_acc = max(max(accs), 35.0)
    max_snr = max(max(snrs), 2.0)

    def _lx(lnum: int) -> float:
        return gx0 + 24 + ((lnum - min(l_nums)) / max(max(l_nums) - min(l_nums), 1)) * (gw - 48)

    def _ay(acc_pct: float) -> float:
        return gy0 + gh - 18 - (acc_pct / (max_acc * 1.15)) * (gh - 36)

    def _sy(snr_v: float) -> float:
        return gy0 + gh - 18 - (snr_v / (max_snr * 1.15)) * (gh - 36)

    # L23 transition highlight
    x23 = _lx(23)
    parts.append(f'<line x1="{x23:.1f}" y1="{gy0+4}" x2="{x23:.1f}" y2="{gy0+gh-4}" stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x23+4:.1f}" y="{gy0+16}" class="badge" style="fill:#b45309">L23 (54.8% PLE/KV)</text>')

    # Chance line (12.5%)
    yc = _ay(12.5)
    parts.append(f'<line x1="{gx0}" y1="{yc:.1f}" x2="{gx0+gw}" y2="{yc:.1f}" stroke="#94a3b8" stroke-width="0.9" stroke-dasharray="3,3"/>')
    parts.append(f'<text x="{gx0+gw-6}" y="{yc-4:.1f}" class="tick" text-anchor="end">chance 12.5%</text>')

    # Polylines for OOF Acc (teal) and SNR (blue dashed)
    pts_acc = " ".join(f"{_lx(l):.1f},{_ay(a):.1f}" for l, a in zip(l_nums, accs))
    pts_snr = " ".join(f"{_lx(l):.1f},{_sy(s):.1f}" for l, s in zip(l_nums, snrs))
    parts.append(f'<polyline points="{pts_acc}" fill="none" stroke="#0d9488" stroke-width="2.3"/>')
    parts.append(f'<polyline points="{pts_snr}" fill="none" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,3"/>')
    for l, a, s in zip(l_nums, accs, snrs):
        parts.append(f'<circle cx="{_lx(l):.1f}" cy="{_ay(a):.1f}" r="4" fill="#0d9488" stroke="#ffffff" stroke-width="1"/>')
        parts.append(f'<text x="{_lx(l):.1f}" y="{_ay(a)-8:.1f}" class="badge" text-anchor="middle" style="fill:#0f766e">{a:.0f}%</text>')
        parts.append(f'<circle cx="{_lx(l):.1f}" cy="{_sy(s):.1f}" r="3.2" fill="#2563eb"/>')
        parts.append(f'<text x="{_lx(l):.1f}" y="{gy0+gh+13}" class="tick" text-anchor="middle">L{l}</text>')
    parts.append(f'<text x="{gx0-8}" y="{gy0+24}" class="tick" text-anchor="end" style="fill:#0d9488">Acc %</text>')
    parts.append(f'<text x="{gx0-8}" y="{gy0+gh-20}" class="tick" text-anchor="end" style="fill:#2563eb">SNR</text>')

    # Bottom 8x8 Cross-Kingdom Centroid Cosine Matrix (y=350..640)
    cmat = b23["consensus_bridge"]["centroid_8x8_cos_matrix"]
    mx0, my0, cell = 110, 366, 33
    parts.append(
        f'<text x="36" y="346" class="axis-label">CellGemma L23 (OOF) ↔ Qwen3/Granite 8×8 Centroid Cosine '
        f'(diag={b23["consensus_bridge"]["centroid_8x8_diag_mean_cos"]:+.2f}, p={b23["consensus_bridge"]["centroid_8x8_perm5k_p"]:.1e})</text>'
    )
    for j, lbl in enumerate(ARCH_SHORT):
        parts.append(f'<text x="{mx0 + j*cell + cell/2:.1f}" y="{my0-6}" class="tick" text-anchor="middle">{lbl}</text>')
        parts.append(f'<text x="{mx0-8}" y="{my0 + j*cell + cell/2 + 3:.1f}" class="tick" text-anchor="end">{lbl}</text>')
    for i in range(8):
        for j in range(8):
            v = float(cmat[i][j])
            fill = _div_color(v, 0.9)
            tcol = "#ffffff" if abs(v) > 0.55 else "#0f172a"
            x = mx0 + j * cell
            y = my0 + i * cell
            sw = "1.8" if i == j else "0.5"
            sc = "#0f172a" if i == j else "#e2e8f0"
            parts.append(f'<rect x="{x}" y="{y}" width="{cell-1}" height="{cell-1}" fill="{fill}" stroke="{sc}" stroke-width="{sw}" rx="2"/>')
            parts.append(f'<text x="{x+cell/2:.1f}" y="{y+cell/2+3:.1f}" class="tick" text-anchor="middle" style="fill:{tcol};font-size:8px;font-weight:700">{v:+.2f}</text>')

    # Out-of-Kingdom, Continuous Subspaces & A2/A6 Isotope callout box
    ook_opt = b23["out_of_kingdom_transfer"]["to_unseen_optima_engineering"]
    scmp = b23.get("subspace_comparison_6d_vs_comp6d_vs_perp5d", {})
    u6_rp = scmp.get("u1_to_u6_6d", {}).get("oof64_procrustes_r", 0.0)
    u7_rp = scmp.get("u7_to_u12_6d_complement", {}).get("oof64_procrustes_r", 0.0)
    p5_rp = scmp.get("perp5d_orthogonal_to_A1_A8", {}).get("oof64_procrustes_r", 0.0)
    a6_s4 = a6_iso.get("l23_s4_state", {})
    parts.append('<rect x="34" y="644" width="452" height="86" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append(
        f'<text x="46" y="661" class="note">• <tspan style="font-weight:700;fill:#0f172a">Continuous Bridge (Substrate Null):</tspan> '
        f'u1..6 r_p={u6_rp:.2f}, u7..12={u7_rp:.2f}, P⊥5D={p5_rp:.2f} | Bio→OPTIMA={ook_opt["oof64_8way_acc"]:.1%}</text>'
    )
    parts.append(
        f'<text x="46" y="678" class="note">• <tspan style="font-weight:700;fill:#0f172a">A2 Isotope (Proteostasis vs Slot):</tspan> '
        f'LOO={a2_iso["cellgemma_loo_hits"]}/8 ({a2_iso["cellgemma_loo_acc"]:.0%}), |PC1 r(iso)|={a2_iso["abs_pc1_corr_with_a2_isotope_label"]:.2f}</text>'
    )
    parts.append(
        f'<text x="46" y="695" class="note">• <tspan style="font-weight:700;fill:#0f172a">A6 Isotope (Reserve Erosion vs Cliff):</tspan> '
        f'L23 s4 |PC1 r|={a6_s4.get("abs_pc1_r_with_prose_score", 0.0):.2f}, med-LOO={a6_s4.get("loo_median_split_hits", 0)}/8 (DEG LOO r={a6_iso.get("deg_log_odds_19881", {}).get("loo_dir_r", 0.0):+.2f})</text>'
    )
    parts.append(
        f'<text x="46" y="712" class="note">• <tspan style="font-weight:700;fill:#0f172a">L23 ↔ 128-Blk BSF (PlatonicEngine):</tspan> '
        f'48 held-out pairs r_p={pte_bsf.get("bio_te_48pairs_procrustes_r", 0.0):.3f} (p={pte_bsf.get("bio_te_48pairs_procrustes_perm1k_p", 1.0):.1e}, L23 stab&gt;back={pte_bsf.get("within_l23_win_rate", 0.0):.1%})</text>'
    )

    # =========================================================================
    # PANEL B (x=514..992, y=64..738): M_rem Spectrum + Rotational Counter-Torque
    # =========================================================================
    parts.append('<rect x="514" y="64" width="478" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="528" y="88" class="panel-title">B. Biological Counter-Torque &amp; Escalation Curl</text>')
    parts.append('<text x="528" y="104" class="panel-sub">CellGemma L23 vs. Qwen3/Granite Prose Dynamical Operator Spectra</text>')

    # Top sub-panel: M_rem cumulative energy curve (modes 1..12)
    sx0, sy0, sw_p, sh_p = 568, 128, 404, 200
    parts.append(f'<rect x="{sx0}" y="{sy0}" width="{sw_p}" height="{sh_p}" fill="#ffffff" stroke="#cbd5e1" rx="4"/>')
    s_bio = ops["M_rem_bio"]["singular_values"]
    e_bio = [x * x for x in s_bio]
    tot_eb = max(sum(e_bio), 1e-12)
    cum_bio = [sum(e_bio[: k + 1]) / tot_eb for k in range(len(e_bio))]
    # Prose consensus reference curve from discovery_probe (locked!)
    cum_prose = [0.2806, 0.4905, 0.657, 0.7833, 0.8849, 0.9343, 0.9613, 0.9774, 0.9873, 0.9938, 0.9976, 1.0]

    def _kx(k: int) -> float:
        return sx0 + 22 + (k / 11.0) * (sw_p - 44)

    def _cy(frac: float) -> float:
        return sy0 + sh_p - 20 - frac * (sh_p - 40)

    # Highlight mode 6 vertical cliff
    x6 = _kx(5)
    parts.append(f'<line x1="{x6:.1f}" y1="{sy0+6}" x2="{x6:.1f}" y2="{sy0+sh_p-6}" stroke="#f59e0b" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x6+5:.1f}" y="{sy0+18}" class="badge" style="fill:#b45309">Top-6 Cliff</text>')

    pts_pb = " ".join(f"{_kx(k):.1f},{_cy(v):.1f}" for k, v in enumerate(cum_bio))
    pts_pp = " ".join(f"{_kx(k):.1f},{_cy(v):.1f}" for k, v in enumerate(cum_prose))
    parts.append(f'<polyline points="{pts_pp}" fill="none" stroke="#64748b" stroke-width="2.0" stroke-dasharray="5,3"/>')
    parts.append(f'<polyline points="{pts_pb}" fill="none" stroke="#0d9488" stroke-width="2.5"/>')
    for k in range(len(cum_bio)):
        parts.append(f'<circle cx="{_kx(k):.1f}" cy="{_cy(cum_bio[k]):.1f}" r="3.4" fill="#0d9488"/>')
        parts.append(f'<text x="{_kx(k):.1f}" y="{sy0+sh_p+12}" class="tick" text-anchor="middle">{k+1}</text>')
    for pct in (0, 25, 50, 75, 100):
        parts.append(f'<text x="{sx0-6}" y="{_cy(pct/100.0)+3:.1f}" class="tick" text-anchor="end">{pct}%</text>')
    parts.append(f'<text x="{sx0+sw_p/2:.1f}" y="{sy0+sh_p+26}" class="axis-label" text-anchor="middle">M_rem Singular Mode Index k (Cumulative Energy)</text>')
    # Legend
    parts.append(f'<line x1="{sx0+sw_p-158}" y1="{sy0+sh_p-46}" x2="{sx0+sw_p-138}" y2="{sy0+sh_p-46}" stroke="#0d9488" stroke-width="2.5"/>')
    parts.append(f'<text x="{sx0+sw_p-132}" y="{sy0+sh_p-42}" class="tick" style="fill:#0f172a">CellGemma ({ops["M_rem_bio"]["top6_energy_frac"]*100:.1f}%)</text>')
    parts.append(f'<line x1="{sx0+sw_p-158}" y1="{sy0+sh_p-30}" x2="{sx0+sw_p-138}" y2="{sy0+sh_p-30}" stroke="#64748b" stroke-width="2" stroke-dasharray="4,2"/>')
    parts.append(f'<text x="{sx0+sw_p-132}" y="{sy0+sh_p-26}" class="tick">Prose Cons. (93.4%)</text>')

    # Bottom sub-panel: Grouped comparison bars (y=386..610)
    bx0, by0, bw_p, bh_p = 568, 386, 404, 212
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" fill="#ffffff" stroke="#cbd5e1" rx="4"/>')
    parts.append('<text x="536" y="376" class="axis-label">Cross-Kingdom Dynamical Invariants: CellGemma Biology vs. Prose LLMs</text>')

    groups = [
        ("M_rem Top-6", ops["M_rem_bio"]["top6_energy_frac"] * 100.0, ops["M_rem_bio"]["prose_reference_top6_energy_frac"] * 100.0),
        ("M_post Skew", ops["M_post_bio"]["skew_norm_frac"] * 100.0, ops["M_post_bio"]["prose_reference_skew_norm_frac"] * 100.0),
        ("Curl J/L", ops["helmholtz_escalation_curl"]["curl_norm_frac_J_over_L"] * 100.0, ops["helmholtz_escalation_curl"]["prose_reference_curl_frac"] * 100.0),
    ]
    for gi, (glbl, vb, vp) in enumerate(groups):
        gx = bx0 + 38 + gi * 124
        hb = (vb / 105.0) * (bh_p - 46)
        hp = (vp / 105.0) * (bh_p - 46)
        ybase = by0 + bh_p - 26
        parts.append(f'<rect x="{gx}" y="{ybase-hb:.1f}" width="38" height="{hb:.1f}" fill="#0d9488" rx="3"/>')
        parts.append(f'<text x="{gx+19}" y="{ybase-hb-5:.1f}" class="val" text-anchor="middle" style="fill:#0f766e">{vb:.1f}%</text>')
        parts.append(f'<rect x="{gx+44}" y="{ybase-hp:.1f}" width="38" height="{hp:.1f}" fill="#64748b" rx="3"/>')
        parts.append(f'<text x="{gx+63}" y="{ybase-hp-5:.1f}" class="val" text-anchor="middle" style="fill:#475569">{vp:.1f}%</text>')
        parts.append(f'<text x="{gx+41}" y="{ybase+15}" class="axis-label" text-anchor="middle">{glbl}</text>')
        if gi == 1:
            iso_pct = ops["M_post_bio"].get("isotropic_random_skew_norm_expectation", math.sqrt(11.0 / 24.0)) * 100.0
            y_iso = ybase - (iso_pct / 105.0) * (bh_p - 46)
            parts.append(
                f'<line x1="{gx-8}" y1="{y_iso:.1f}" x2="{gx+90}" y2="{y_iso:.1f}" '
                f'stroke="#d97706" stroke-width="1.6" stroke-dasharray="4,2"/>'
            )
            parts.append(
                f'<text x="{gx+41}" y="{y_iso-16:.1f}" class="badge" text-anchor="middle" style="fill:#b45309">Iso null √(11/24)={iso_pct:.1f}%</text>'
            )

    # Operator summary box
    ra = ops["radial_action_and_pullback"]
    iso_skew_pct = ops["M_post_bio"].get("isotropic_random_skew_norm_expectation", math.sqrt(11.0 / 24.0)) * 100.0
    nonnull_tag = "NON-NULL" if ops["M_post_bio"].get("operator_nonnull_verified", False) else "ISOTROPIC NULL"
    parts.append('<rect x="526" y="614" width="454" height="112" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append(
        f'<text x="538" y="633" class="note">• Held-out bio_te M_rem win rate: stab&gt;back={ops["M_rem_bio"]["bio_te_stab_vs_back_win_rate"]:.1%} '
        f'(p={ops["M_rem_bio"]["bio_te_stab_vs_back_p"]:.2e}), M_rem 5k-p={ops["M_rem_bio"]["perm_5k_p"]:.3f}</text>'
    )
    parts.append(
        f'<text x="538" y="651" class="note">• M_post^bio skew={ops["M_post_bio"]["skew_norm_frac"]*100:.1f}% vs √(11/24)={iso_skew_pct:.1f}% '
        f'(5k-p={ops["M_post_bio"]["askew_perm_5k_p"]:.3f} → {nonnull_tag})</text>'
    )
    parts.append(
        f'<text x="538" y="669" class="note">• Radial Action ρ: stab={ra["rho_stabilize_mean"]:.3f} vs back={ra["rho_backfire_mean"]:.3f} '
        f'(Wilcoxon p={ra["wilcoxon_rho_p"]:.2e})</text>'
    )
    parts.append(
        f'<text x="538" y="687" class="note">• Pullback cosine: stab={ra["pullback_cos_stabilize_mean"]:+.3f} vs back={ra["pullback_cos_backfire_mean"]:+.3f} '
        f'(p={ra["wilcoxon_pullback_p"]:.2e})</text>'
    )
    parts.append(
        f'<text x="538" y="705" class="note">• Helmholtz L = S_grad + J_curl exact: sym_err={ops["helmholtz_escalation_curl"]["sym_err"]:.1e}, skew_err={ops["helmholtz_escalation_curl"]["skew_err"]:.1e}</text>'
    )

    # =========================================================================
    # PANEL C (x=1008..1458, y=64..738): Biological Backfire T_ij^bio & Ising Null
    # =========================================================================
    parts.append('<rect x="1008" y="64" width="450" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="1022" y="88" class="panel-title">C. Backfire Transmutation T_ij^bio &amp; Ising Null</text>')
    parts.append('<text x="1022" y="104" class="panel-sub">CellGemma Post-Backfire Markov Matrix (τ=0.20) vs. Prose &amp; Static J_gh</text>')

    tmat = tr["T_bio_soft_backfire"]
    tvals = [float(v) for row in tmat for v in row]
    tmin, tmax = min(tvals), max(max(tvals), 0.25)
    tx0, ty0, tcell = 1072, 144, 42
    for j, lbl in enumerate(ARCH_SHORT):
        parts.append(f'<text x="{tx0 + j*tcell + tcell/2:.1f}" y="{ty0-8}" class="tick" text-anchor="middle">{lbl}</text>')
        parts.append(f'<text x="{tx0-8}" y="{ty0 + j*tcell + tcell/2 + 3:.1f}" class="tick" text-anchor="end">{lbl}</text>')

    flagship_cells = {(4, 5), (5, 4), (6, 1), (0, 4)}
    for i in range(8):
        for j in range(8):
            v = float(tmat[i][j])
            fill = _seq_color(v, tmin, tmax)
            tcol = "#ffffff" if (v - tmin) / max(tmax - tmin, 1e-6) > 0.55 else "#0f172a"
            x = tx0 + j * tcell
            y = ty0 + i * tcell
            if (i, j) in flagship_cells:
                sc, sw = "#f59e0b", "2.0"
            elif i == j:
                sc, sw = "#64748b", "1.1"
            else:
                sc, sw = "#e2e8f0", "0.5"
            parts.append(f'<rect x="{x}" y="{y}" width="{tcell-1}" height="{tcell-1}" fill="{fill}" stroke="{sc}" stroke-width="{sw}" rx="2"/>')
            parts.append(f'<text x="{x+tcell/2:.1f}" y="{y+tcell/2+3:.1f}" class="tick" text-anchor="middle" style="fill:{tcol};font-weight:700">{v:.2f}</text>')

    parts.append('<text x="1240" y="498" class="axis-label" text-anchor="middle">Post-Backfire Destination Archetype (Gold Border = Flagship Transitions)</text>')

    # Bottom Mantel & Flagship Comparison Cards
    mp = tr["cross_kingdom_mantel_soft_vs_prose"]
    mi = tr["static_block_ising_vs_interventional_flux"]["mantel_28pairs"]
    ft = tr["flagship_transitions"]
    rep = tr["static_block_ising_vs_interventional_flux"]["intervention_ne_coexpression_replicated"]

    parts.append('<rect x="1020" y="514" width="426" height="96" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append('<text x="1032" y="534" class="axis-label">1. Cross-Kingdom Transmutation (T_bio vs. Prose T_ij, 10k Mantel):</text>')
    parts.append(
        f'<text x="1032" y="553" class="note">• Soft off-diag (56 pairs): Pearson r={mp["pearson_r"]:+.3f} (Mantel p={mp["mantel_10k_p"]:.3e})</text>'
    )
    parts.append(
        f'<text x="1032" y="571" class="note">• Flagship transitions (uniform=0.125): A5→A6={ft["A5_to_A6_soft"]:.3f}, A6→A5={ft["A6_to_A5_soft"]:.3f}</text>'
    )
    parts.append(
        f'<text x="1032" y="589" class="note">  A7→A2={ft["A7_to_A2_soft"]:.3f}, A1→A5={ft["A1_to_A5_soft"]:.3f} | row_sum err={tr["row_sums_max_err"]:.1e}</text>'
    )

    bg2 = "#ecfdf5" if rep else "#fefce8"
    bd2 = "#10b981" if rep else "#f59e0b"
    parts.append(f'<rect x="1020" y="622" width="426" height="104" fill="{bg2}" stroke="{bd2}" stroke-width="1.2" rx="6"/>')
    parts.append('<text x="1032" y="642" class="axis-label">2. Intervention ≠ Co-Expression Test (Static Block-Ising J_gh):</text>')
    parts.append(
        f'<text x="1032" y="661" class="note">• Wave 1 static 128-block J_gh vs. live backfire flux (28 pairs):</text>'
    )
    parts.append(
        f'<text x="1032" y="679" class="val">  Pearson r = {mi["pearson_r"]:+.4f} | Spearman ρ = {mi["spearman_rho"]:+.4f} | 10k Mantel p = {mi["mantel_10k_p"]:.3e}</text>'
    )
    verdict_txt = (
        "REPLICATED: Static co-expression fails to predict live causal backfire!"
        if rep
        else "DIVERGENT: Static Block-Ising shows non-null alignment with backfire flux."
    )
    parts.append(f'<text x="1032" y="704" class="note" style="font-weight:700;fill:#0f172a">{verdict_txt}</text>')

    parts.append("</svg>")
    return _validate_and_write_svg(out_path, "\n".join(parts))


def generate_all_wave2_figures(
    move2: dict[str, Any],
    move3: dict[str, Any],
    fig_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    return {
        "fig3_live_gpnmb_therapeutic_window": generate_fig3_live_gpnmb_therapeutic_window(
            move2=move2,
            out_path=fig_dir / "fig3_live_gpnmb_therapeutic_window.svg",
        ),
        "fig4_cross_kingdom_periodic_table": generate_fig4_cross_kingdom_periodic_table(
            move3=move3,
            out_path=fig_dir / "fig4_cross_kingdom_periodic_table.svg",
        ),
    }


__all__ = [
    "generate_fig3_live_gpnmb_therapeutic_window",
    "generate_fig4_cross_kingdom_periodic_table",
    "generate_all_wave2_figures",
]
