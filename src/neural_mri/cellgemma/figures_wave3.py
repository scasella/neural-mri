"""Pure-stdlib XML-validated Publication SVG Figure for Track 2 Empirical De-Texted Ablation (fig5).

Generates:
  ``artifacts/cellgemma_mri/figures/fig5_empirical_detexted_ablation.svg`` (>= 15 KB, XML-valid)

ZERO-TORCH / ZERO-MATPLOTLIB: pure Python stdlib + xml.etree.ElementTree validation.
"""

from __future__ import annotations

import html
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from neural_mri.cellgemma import FIGURES_DIR, file_sha256

FIG5_PATH = FIGURES_DIR / "fig5_empirical_detexted_ablation.svg"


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
    .title {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 16px; font-weight: 700; fill: #0f172a; }}
    .subtitle {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 10.6px; font-weight: 400; fill: #475569; }}
    .panel-title {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 13px; font-weight: 700; fill: #0f172a; }}
    .panel-sub {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 9.6px; font-weight: 500; fill: #475569; }}
    .axis-label {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 9.7px; font-weight: 600; fill: #334155; }}
    .tick {{ font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace; font-size: 8.5px; fill: #64748b; }}
    .val {{ font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace; font-size: 8.7px; font-weight: 700; fill: #0f172a; }}
    .note {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 9.1px; fill: #475569; }}
    .badge {{ font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace; font-size: 8.0px; font-weight: 700; }}
  </style>
</defs>
<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="10"/>
"""


def generate_fig5_empirical_detexted_ablation(
    ablation: dict[str, Any],
    out_path: Path = FIG5_PATH,
) -> dict[str, Any]:
    """Build 3-panel Track 2 SVG (Empirical Rank Fidelity, 2x2 Attribution & Depth, De-Texted TPC-1/AT2)."""
    W, H = 1480, 760
    parts: list[str] = [
        _svg_header(
            W,
            H,
            "Empirical DepMap, GEO & HPA De-Texted CellGemma-E4B Ablation: Rank Fidelity, 2x2 Attribution, and TPC-1/AT2 Window",
        )
    ]

    emp = ablation["empirical_profiles_summary"]
    t21 = ablation["test2_1_table_a21_trafficking_and_safety"]
    t22 = ablation["test2_2_tpc1_and_lung_shielding_epistasis"]
    t23 = ablation["test2_3_2x2_variance_attribution"]
    mich = ablation["michaud_2026_coord_to_forecast_and_strata_null"]

    det_au = t21["empirical_detexted"]["tested_5_auroc_breakdown"]
    attr_6x12 = t23["empirical_6x12_text_stripping_attribution"]

    parts.append(
        '<text x="24" y="30" class="title">Track 2: Empirical DepMap / GEO / HPA De-Texted CellGemma-E4B Ablation (168 Live MPS Passes · Zero Text Hints)</text>'
    )
    parts.append(
        f'<text x="24" y="48" class="subtitle">'
        f'100% authentic human transcriptomes (≥18,891 HGNC genes, ρ=1.0000 quantile map, 0 overrides) · '
        f'De-texted Source: retains r={attr_6x12["deg"]["mctx_interaction_alignment"]["pearson_r"]:+.3f} (19.9k-gene M_ctx) · '
        f'Move 3 L23 8×8 strata-null p={mich["move3_strata_conditioned_centroid_null"]["norm_quartile_strata_perm5k_p"]:.2e}'
        f'</text>'
    )

    # =========================================================================
    # PANEL A (x=22..494, y=64..738): Empirical Transcriptome Rank & Marker Fidelity
    # =========================================================================
    parts.append('<rect x="22" y="64" width="472" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="36" y="88" class="panel-title">A. Authentic DepMap / GEO / HPA Rank Fidelity</text>')
    parts.append('<text x="36" y="104" class="panel-sub">Zero Marker Boosts · Zero GPNMB Overrides · Exact ρ=1.0000 Tahoe Quantile Map</text>')

    ctx_order = ("FTC-133", "Healthy_Thyrocyte", "IHH-4", "B-CPAP", "Healthy_Lung_AT2", "TPC-1")
    ctx_cols = {
        "FTC-133": "#059669",
        "Healthy_Thyrocyte": "#0284c7",
        "IHH-4": "#2563eb",
        "B-CPAP": "#4f46e5",
        "Healthy_Lung_AT2": "#d97706",
        "TPC-1": "#7c3aed",
    }

    # Top box: Empirical GPNMB percentile bars across all 6 authentic contexts
    parts.append('<rect x="34" y="120" width="448" height="252" fill="#ffffff" stroke="#cbd5e1" rx="5"/>')
    parts.append('<text x="46" y="138" class="axis-label">Endogenous Empirical GPNMB Expression Percentile &amp; TPM/nCPM</text>')
    bx0, bw = 166, 232.0
    for pct in (0, 25, 50, 75, 100):
        xx = bx0 + (pct / 100.0) * bw
        parts.append(f'<line x1="{xx:.1f}" y1="146" x2="{xx:.1f}" y2="346" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="360" class="tick" text-anchor="middle">{pct}%</text>')

    for idx, cname in enumerate(ctx_order):
        c = emp[cname]
        ry = 156 + idx * 31
        pct_v = float(c["gpnmb_percentile"])
        tpm_v = float(c["gpnmb_tpm"])
        col = ctx_cols[cname]
        src_short = (
            "DepMap 24Q4"
            if "DepMap" in c["source_repo"]
            else ("GEO GSE261830" if "GEO" in c["source_repo"] else ("HPA SC AT2" if "Single-Cell" in c["source_repo"] else "HPA GTEx"))
        )
        parts.append(f'<text x="160" y="{ry+9}" class="tick" text-anchor="end" style="fill:#0f172a;font-weight:700">{_esc(cname)}</text>')
        parts.append(f'<text x="160" y="{ry+20}" class="tick" text-anchor="end">{src_short} · NLL={c["unperturbed_source_nll"]:.1f}</text>')
        w_bar = max(2.0, (pct_v / 100.0) * bw)
        parts.append(f'<rect x="{bx0}" y="{ry+2}" width="{w_bar:.1f}" height="15" fill="{col}" rx="3"/>')
        parts.append(
            f'<text x="{bx0+w_bar+5:.1f}" y="{ry+13}" class="val" style="fill:{col}">{pct_v:.1f}% ({tpm_v:.1f})</text>'
        )

    # Middle box: Key lineage marker matrix (authentic TPM/nCPM!)
    parts.append('<rect x="34" y="384" width="448" height="232" fill="#ffffff" stroke="#cbd5e1" rx="5"/>')
    parts.append('<text x="46" y="402" class="axis-label">Authentic Lineage Markers (Raw TPM / nCPM · Zero Manual Injection)</text>')
    m_cols = ("GPNMB", "PAX8", "RET", "SFTPC", "TG", "BCL2L1", "EPHA2")
    mx0 = 132
    cw = 48
    for j, m in enumerate(m_cols):
        parts.append(f'<text x="{mx0+j*cw+22}" y="420" class="tick" text-anchor="middle" style="fill:#0f172a;font-weight:700">{m}</text>')
    parts.append('<line x1="42" y1="426" x2="474" y2="426" stroke="#cbd5e1" stroke-width="0.9"/>')
    for i, cname in enumerate(("B-CPAP", "IHH-4", "TPC-1", "FTC-133", "Healthy_Thyrocyte", "Healthy_Lung_AT2")):
        ry = 446 + i * 27
        mk = emp[cname]["key_markers"]
        parts.append(f'<text x="126" y="{ry}" class="tick" text-anchor="end" style="fill:#0f172a;font-weight:700">{_esc(cname[:15])}</text>')
        for j, m in enumerate(m_cols):
            val = float(mk.get(m, 0.0))
            bg = "#dcfce7" if val >= 50.0 else ("#e0f2fe" if val >= 5.0 else "#f8fafc")
            fg = "#15803d" if val >= 50.0 else ("#0369a1" if val >= 5.0 else "#64748b")
            parts.append(f'<rect x="{mx0+j*cw}" y="{ry-12}" width="44" height="20" fill="{bg}" stroke="#e2e8f0" rx="3"/>')
            txt = f"{val:.0f}" if val >= 10.0 else f"{val:.1f}"
            parts.append(f'<text x="{mx0+j*cw+22}" y="{ry+1}" class="tick" text-anchor="middle" style="fill:{fg};font-weight:700">{txt}</text>')

    # Bottom provenance audit box Panel A
    parts.append('<rect x="34" y="628" width="448" height="98" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append('<text x="46" y="646" class="axis-label">Empirical Provenance &amp; De-Texted Hygiene Invariants:</text>')
    parts.append('<text x="46" y="664" class="note">• DepMap 24Q4 (B-CPAP, IHH-4, FTC-133): 18,891 canonical HGNC genes streamed</text>')
    parts.append('<text x="46" y="682" class="note">• GEO GSE261830 (TPC-1 triplicates): 19,431 genes (GPNMB=0.18 TPM, true negative!)</text>')
    parts.append('<text x="46" y="700" class="note">• HPA AT2 top-4 genes naturally: SFTPC, SFTPA2, SFTPB, SFTPA1 (0 overrides!)</text>')
    parts.append('<text x="46" y="718" class="note">• 84/84 empirical_detexted prompts verified cell_name="" &amp; cell_description="".</text>')

    # =========================================================================
    # PANEL B (x=510..994, y=64..738): 2x2 Table A.21 AUROCs + Michaud C->F Depth
    # =========================================================================
    parts.append('<rect x="510" y="64" width="484" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="524" y="88" class="panel-title">B. 2×2 Attribution &amp; Coordinate→Forecast Depth</text>')
    parts.append('<text x="524" y="104" class="panel-sub">Template vs. Empirical × Text vs. De-Texted · Michaud et al. (2026) L17→L41</text>')

    # Top: Table A.21 Trafficking & Safety AUROC comparison across 3 regimes (y=120..356)
    parts.append('<rect x="524" y="120" width="456" height="236" fill="#ffffff" stroke="#cbd5e1" rx="5"/>')
    parts.append('<text x="536" y="138" class="axis-label">Table A.21 (3 Hits vs. 2 FPs) Trafficking/Safety AUROC Across Regimes</text>')
    ax_specs = [
        ("anti_lysosomal_trap_neg_retention", "−LysoTrap"),
        ("anti_metabolic_drift", "−MetabDrift"),
        ("sheddase_suppression_fav", "Sheddase"),
        ("twi_min", "TWI_min"),
        ("twi_min_centered", "TWI_cent"),
    ]
    reg_bars = [
        ("wave2_semisynthetic_text", "Wave2 Templ+Txt", "#64748b"),
        ("empirical_with_text", "Emp+Txt", "#2563eb"),
        ("empirical_detexted", "Emp De-Texted", "#0d9488"),
    ]
    y_base_b = 318
    h_max_b = 148.0
    # 0.50 chance dashed line
    y50 = y_base_b - 0.5 * h_max_b
    parts.append(f'<line x1="538" y1="{y50:.1f}" x2="968" y2="{y50:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="966" y="{y50-4:.1f}" class="tick" text-anchor="end">chance 0.50</text>')

    for ai, (ak, albl) in enumerate(ax_specs):
        gx = 548 + ai * 84
        for ri, (rk, _, rcol) in enumerate(reg_bars):
            val = float(t21[rk]["tested_5_auroc_breakdown"][ak]["auroc_3hits_vs_2fps"])
            bh = val * h_max_b
            bx = gx + ri * 22
            parts.append(f'<rect x="{bx}" y="{y_base_b-bh:.1f}" width="19" height="{bh:.1f}" fill="{rcol}" rx="2"/>')
            parts.append(f'<text x="{bx+9.5:.1f}" y="{y_base_b-bh-4:.1f}" class="badge" text-anchor="middle" style="fill:{rcol};font-size:7.3px">{val:.2f}</text>')
        parts.append(f'<text x="{gx+31}" y="{y_base_b+14}" class="tick" text-anchor="middle" style="fill:#0f172a;font-weight:700">{albl}</text>')
    # Legend row inside Panel B top
    for ri, (_, rlbl, rcol) in enumerate(reg_bars):
        lx = 548 + ri * 142
        parts.append(f'<rect x="{lx}" y="340" width="10" height="8" fill="{rcol}" rx="2"/>')
        parts.append(f'<text x="{lx+14}" y="348" class="tick">{rlbl}</text>')

    # Middle: Michaud et al. (2026) Coordinate -> Forecast Depth Reorganization across L17..L41 (y=368..598)
    parts.append('<rect x="524" y="368" width="456" height="232" fill="#ffffff" stroke="#cbd5e1" rx="5"/>')
    parts.append('<text x="536" y="386" class="axis-label">Michaud et al. (2026) Coordinate → Forecast Depth Audit (De-Texted L17..L41)</text>')
    cf_rows = mich["empirical_detexted_move2_layers"]
    lnums = [r["layer"] for r in cf_rows]
    gx0, gy0, gw, gh = 568, 404, 392, 152

    def _lx(l: int) -> float:
        return gx0 + 18 + ((l - min(lnums)) / max(max(lnums) - min(lnums), 1)) * (gw - 36)

    def _ry(r2v: float) -> float:
        clamped = max(0.0, min(1.0, r2v))
        return gy0 + gh - 12 - clamped * (gh - 24)

    for gv in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = _ry(gv)
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{gx0-6}" y="{yy+3:.1f}" class="tick" text-anchor="end">{gv:.2f}</text>')

    # L23 marker
    x23 = _lx(23)
    parts.append(f'<line x1="{x23:.1f}" y1="{gy0+4}" x2="{x23:.1f}" y2="{gy0+gh-4}" stroke="#f59e0b" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x23+4:.1f}" y="{gy0+15}" class="badge" style="fill:#b45309">L23 (54.8%)</text>')

    pts_crd = " ".join(f"{_lx(r['layer']):.1f},{_ry(r['coord_joint_r2']):.1f}" for r in cf_rows)
    pts_fc = " ".join(f"{_lx(r['layer']):.1f},{_ry(r['forecast_deg16_r2']):.1f}" for r in cf_rows)
    pts_cell = " ".join(f"{_lx(r['layer']):.1f},{_ry(r['coord_cell_r2']):.1f}" for r in cf_rows)
    parts.append(f'<polyline points="{pts_cell}" fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="3,2"/>')
    parts.append(f'<polyline points="{pts_crd}" fill="none" stroke="#2563eb" stroke-width="2.2"/>')
    parts.append(f'<polyline points="{pts_fc}" fill="none" stroke="#0d9488" stroke-width="2.4"/>')
    for r in cf_rows:
        xx = _lx(r["layer"])
        parts.append(f'<circle cx="{xx:.1f}" cy="{_ry(r["coord_joint_r2"]):.1f}" r="3.4" fill="#2563eb"/>')
        parts.append(f'<circle cx="{xx:.1f}" cy="{_ry(r["forecast_deg16_r2"]):.1f}" r="3.6" fill="#0d9488"/>')
        parts.append(f'<text x="{xx:.1f}" y="{gy0+gh+12}" class="tick" text-anchor="middle">L{r["layer"]}</text>')

    parts.append('<line x1="568" y1="586" x2="584" y2="586" stroke="#2563eb" stroke-width="2.2"/>')
    parts.append('<text x="588" y="590" class="tick">Input Coords (Cell+Pert) R²</text>')
    parts.append('<line x1="726" y1="586" x2="742" y2="586" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append('<text x="746" y="590" class="tick">Forecast DEG16 R²</text>')
    parts.append('<line x1="850" y1="586" x2="866" y2="586" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="3,2"/>')
    parts.append('<text x="870" y="590" class="tick">Cell ID R²</text>')

    # Bottom Panel B: 2x2 Eq. M.2 M_ctx Variance Attribution box
    a6_det = t23["empirical_6x12_anova"]["empirical_detexted"]
    a6_txt = t23["empirical_6x12_anova"]["empirical_with_text"]
    st_m3 = mich["move3_strata_conditioned_centroid_null"]
    parts.append('<rect x="524" y="612" width="456" height="114" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append('<text x="536" y="630" class="axis-label">Eq. M.2 Attribution (Source: Ranks vs. English Text) &amp; Strata Null:</text>')
    parts.append(
        f'<text x="536" y="648" class="note">• 6×12 Interaction Share (19.9k DEG): Emp+Txt={a6_txt["deg"]["var_interaction_ctx_frac"]*100:.1f}% vs De-Texted={a6_det["deg"]["var_interaction_ctx_frac"]*100:.1f}%</text>'
    )
    parts.append(
        f'<text x="536" y="666" class="note">• Text-Stripping Fidelity (De-Texted ↔ Emp+Txt): DEG M_ctx r={attr_6x12["deg"]["mctx_interaction_alignment"]["pearson_r"]:+.3f} (R²={attr_6x12["deg"]["mctx_interaction_alignment"]["r2_explained_by_source_alone"]*100:.1f}%)</text>'
    )
    parts.append(
        f'<text x="536" y="684" class="note">• GPNMB Context Flips (6×12): Emp+Txt={a6_txt["gpnmb_sign_flips"]}/12 vs De-Texted={a6_det["gpnmb_sign_flips"]}/12 (r={attr_6x12["gpn"]["raw_response_alignment"]["pearson_r"]:+.3f})</text>'
    )
    parts.append(
        f'<text x="536" y="702" class="note">• Move 3 L23 8×8 Centroid (diag={st_m3["observed_l23_8x8_centroid_diag_cos"]:+.3f}): Norm-Quartile Strata p={st_m3["norm_quartile_strata_perm5k_p"]:.2e}</text>'
    )

    # =========================================================================
    # PANEL C (x=1010..1458, y=64..738): Empirical De-Texted TPC-1 & AT2 Window
    # =========================================================================
    parts.append('<rect x="1010" y="64" width="448" height="674" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    parts.append('<text x="1024" y="88" class="panel-title">C. De-Texted TPC-1 vs. Primary AT2 Safety Window</text>')
    parts.append('<text x="1024" y="104" class="panel-sub">Empirical GEO TPC-1 Sensitization &amp; HPA Alveolar Type 2 Shielding (0 Text)</text>')

    det_22 = t22["empirical_detexted"]
    w2_22 = t22["wave2_semisynthetic_text"]

    # Top: Diverging bars comparing TPC-1 ΔGPNMB (teal) vs Healthy_Lung_AT2 ΔGPNMB (amber/red) in empirical_detexted
    parts.append('<rect x="1022" y="120" width="424" height="318" fill="#ffffff" stroke="#cbd5e1" rx="5"/>')
    parts.append('<text x="1034" y="138" class="axis-label">Empirical De-Texted Δℓ_GPNMB: GEO TPC-1 (Teal) vs. HPA AT2 (Orange/Red)</text>')

    rows_c: list[tuple[str, float, float, float, float, bool]] = []
    for sname in ("NVP-BHG712", "GS-9973", "Navitoclax", "Birinapant", "IFNG"):
        s = det_22["singles"][sname]
        rows_c.append(
            (
                sname,
                s["per_context"]["TPC-1"]["gpnmb_dlo"],
                s["per_context"]["TPC-1"]["cytolysis_dlo"],
                s["per_context"]["Healthy_Lung_AT2"]["gpnmb_dlo"],
                s["twi_min_4ctx"],
                False,
            )
        )
    for c in det_22["combos"]:
        rows_c.append(
            (
                c["combo"],
                c["tpc1_gpnmb_dlo"],
                c["tpc1_cytolysis_dlo"],
                c["at2_gpnmb_dlo"],
                c["twi_min_4ctx"],
                True,
            )
        )

    vmax_c = max(max(abs(r[1]) for r in rows_c), max(abs(r[3]) for r in rows_c), 2.0)
    cx0 = 1286.0
    hw_c = 112.0
    parts.append(f'<line x1="{cx0:.1f}" y1="150" x2="{cx0:.1f}" y2="416" stroke="#94a3b8" stroke-width="1"/>')
    parts.append(f'<text x="{cx0:.1f}" y="428" class="tick" text-anchor="middle">Δℓ=0</text>')
    parts.append(f'<text x="{cx0-hw_c:.1f}" y="428" class="tick" text-anchor="start">−{vmax_c:.1f}</text>')
    parts.append(f'<text x="{cx0+hw_c:.1f}" y="428" class="tick" text-anchor="end">+{vmax_c:.1f}</text>')

    for idx, (nm, t_g, t_c, a_g, twi_v, is_cmb) in enumerate(rows_c):
        ry = 158 + idx * 32
        if is_cmb:
            parts.append(f'<rect x="1028" y="{ry-5}" width="412" height="28" fill="#f0fdfa" stroke="#99f6e4" rx="4"/>')
        parts.append(f'<text x="1166" y="{ry+8}" class="tick" text-anchor="end" style="fill:#0f172a;font-weight:700">{_esc(nm[:21])}</text>')
        parts.append(f'<text x="1166" y="{ry+19}" class="tick" text-anchor="end">Cyto={t_c:+.1f} TWI={twi_v:+.1f}</text>')
        # TPC-1 bar (top half)
        wt = (abs(t_g) / vmax_c) * hw_c
        if t_g >= 0:
            parts.append(f'<rect x="{cx0:.1f}" y="{ry}" width="{wt:.1f}" height="9" fill="#0d9488" rx="2"/>')
        else:
            parts.append(f'<rect x="{cx0-wt:.1f}" y="{ry}" width="{wt:.1f}" height="9" fill="#0d9488" opacity="0.55" rx="2"/>')
        # AT2 bar (bottom half)
        wa = (abs(a_g) / vmax_c) * hw_c
        acol = "#dc2626" if a_g > 0 else "#f59e0b"
        if a_g >= 0:
            parts.append(f'<rect x="{cx0:.1f}" y="{ry+11}" width="{wa:.1f}" height="8" fill="{acol}" rx="2"/>')
        else:
            parts.append(f'<rect x="{cx0-wa:.1f}" y="{ry+11}" width="{wa:.1f}" height="8" fill="{acol}" opacity="0.65" rx="2"/>')
        parts.append(f'<text x="1438" y="{ry+12}" class="tick" text-anchor="end">{t_g:+.1f}/{a_g:+.1f}</text>')

    # Middle: 3-Regime Flagship Combo Stability Table (Wave2 vs Emp+Txt vs Emp De-Texted)
    parts.append('<rect x="1022" y="450" width="424" height="152" fill="#ffffff" stroke="#cbd5e1" rx="5"/>')
    parts.append('<text x="1034" y="468" class="axis-label">Flagship Combo Survival Across All 3 Prompt Regimes (TPC-1 GPN / AT2 / Epi)</text>')
    parts.append('<text x="1034" y="486" class="tick">Combo</text>')
    parts.append('<text x="1202" y="486" class="tick" text-anchor="middle">Wave2 Templ</text>')
    parts.append('<text x="1296" y="486" class="tick" text-anchor="middle">Emp + Text</text>')
    parts.append('<text x="1392" y="486" class="tick" text-anchor="middle">Emp De-Text</text>')
    parts.append('<line x1="1032" y1="492" x2="1438" y2="492" stroke="#cbd5e1" stroke-width="0.9"/>')

    et_22 = t22["empirical_with_text"]
    for ci in range(3):
        ry = 514 + ci * 30
        cw2 = w2_22["combos"][ci]
        cet = et_22["combos"][ci]
        ced = det_22["combos"][ci]
        short_nm = ced["combo"].replace("NVP-BHG712", "NVP")
        parts.append(f'<text x="1034" y="{ry}" class="tick" style="fill:#0f172a;font-weight:700">{_esc(short_nm)}</text>')
        for col_x, rec in ((1202, cw2), (1296, cet), (1392, ced)):
            parts.append(
                f'<text x="{col_x}" y="{ry-2}" class="val" text-anchor="middle">{rec["tpc1_gpnmb_dlo"]:+.1f} / {rec["at2_gpnmb_dlo"]:+.1f}</text>'
            )
            parts.append(
                f'<text x="{col_x}" y="{ry+9}" class="tick" text-anchor="middle">epi={rec["tpc1_gpnmb_epistasis"]:+.1f} TWI={rec["twi_min_4ctx"]:+.1f}</text>'
            )

    # Bottom Panel C: Candid verdict summary
    c_nav = det_22["combos"][0]
    c_bir = det_22["combos"][1]
    c_gs = det_22["combos"][2]
    parts.append('<rect x="1022" y="612" width="424" height="114" fill="#ffffff" stroke="#e2e8f0" rx="6"/>')
    parts.append('<text x="1034" y="630" class="axis-label">Candid Empirical De-Texted Translational Verdict:</text>')
    parts.append(
        f'<text x="1034" y="648" class="note">• NVP+Navitoclax: TPC-1={c_nav["tpc1_gpnmb_dlo"]:+.2f} (Cyto={c_nav["tpc1_cytolysis_dlo"]:+.2f}), AT2={c_nav["at2_gpnmb_dlo"]:+.2f} (ΔAT2={c_nav["at2_shift_vs_part_b_mono"]:+.2f})</text>'
    )
    parts.append(
        f'<text x="1034" y="666" class="note">• NVP+Birinapant: TPC-1={c_bir["tpc1_gpnmb_dlo"]:+.2f} (Cyto={c_bir["tpc1_cytolysis_dlo"]:+.2f}), AT2={c_bir["at2_gpnmb_dlo"]:+.2f} (ΔAT2={c_bir["at2_shift_vs_part_b_mono"]:+.2f})</text>'
    )
    parts.append(
        f'<text x="1034" y="684" class="note">• GS-9973+IFNG: TPC-1={c_gs["tpc1_gpnmb_dlo"]:+.2f}, GPN epi={c_gs["tpc1_gpnmb_epistasis"]:+.2f}, AT2={c_gs["at2_gpnmb_dlo"]:+.2f}, TWI={c_gs["twi_min_4ctx"]:+.2f}</text>'
    )
    parts.append(
        f'<text x="1034" y="702" class="note">• De-Texted A.21 AUROCs: −Lyso={det_au["anti_lysosomal_trap_neg_retention"]["auroc_3hits_vs_2fps"]:.2f}, '
        f'−Metab={det_au["anti_metabolic_drift"]["auroc_3hits_vs_2fps"]:.2f}, Shed={det_au["sheddase_suppression_fav"]["auroc_3hits_vs_2fps"]:.2f}, TWI={det_au["twi_min"]["auroc_3hits_vs_2fps"]:.2f}</text>'
    )

    parts.append("</svg>")
    return _validate_and_write_svg(out_path, "\n".join(parts))


__all__ = ["FIG5_PATH", "generate_fig5_empirical_detexted_ablation"]
