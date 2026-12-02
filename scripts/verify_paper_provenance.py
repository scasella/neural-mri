#!/usr/bin/env python3
"""Automated Numeric, Link & SHA-256 Provenance Auditor for PAPER_MODEL_TO_RULE.md, README.md & SVGs.

Re-derives ground-truth metrics directly from locked JSON artifacts on disk and asserts:
  1. 100% exact equality with artifacts/synthesis_release/synthesis_metrics_manifest.json.
  2. 100% presence of every canonical headline metric in PAPER_MODEL_TO_RULE.md, README.md, and SVGs.
  3. Zero broken relative Markdown links or embedded image paths in PAPER_MODEL_TO_RULE.md and README.md.
  4. Valid XML parsing and > 4 KB size for all 3 deterministic SVG figures.
  5. 9/9 historical SHA-256 archive manifests intact (optional full bit-for-bit hash verification).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_synthesis_figures import build_metrics_manifest  # noqa: E402
from neural_mri.observatory_hub import verify_all_9_archives  # noqa: E402
from neural_mri.wave3_archives import verify_all_15_archives  # noqa: E402

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _audit_markdown_links(md_path: Path) -> list[dict[str, str]]:
    text = md_path.read_text(encoding="utf-8")
    # Strip fenced code blocks so code examples aren't misparsed as markdown links
    clean = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    broken: list[dict[str, str]] = []
    for match in LINK_RE.finditer(clean):
        raw_target = match.group(1).strip()
        if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_no_anchor = raw_target.split("#", 1)[0].strip()
        if not target_no_anchor:
            continue
        resolved = (md_path.parent / target_no_anchor).resolve()
        if not resolved.exists():
            broken.append({"file": str(md_path.relative_to(ROOT)), "link": raw_target})
    return broken


def _check_tokens(
    doc_name: str,
    text: str,
    checks: list[tuple[str, str]],
) -> list[dict[str, str]]:
    misses: list[dict[str, str]] = []
    for metric_key, expected_token in checks:
        if expected_token not in text:
            misses.append({"document": doc_name, "metric": metric_key, "expected": expected_token})
    return misses


def run_provenance_audit(full_hash: bool = True) -> dict[str, Any]:
    live_manifest = build_metrics_manifest()
    manifest_path = ROOT / "artifacts" / "synthesis_release" / "synthesis_metrics_manifest.json"
    discrepancies: list[dict[str, Any]] = []

    if not manifest_path.is_file():
        discrepancies.append({"type": "missing_manifest", "path": str(manifest_path)})
        saved_manifest = {}
    else:
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved_manifest != live_manifest:
            discrepancies.append(
                {"type": "manifest_drift", "detail": "synthesis_metrics_manifest.json differs from live locked JSONs"}
            )

    m = live_manifest
    v23 = m["v23_mri"]
    tel = m["concept_telescope"]
    ast_m = m["distill_ast"]
    trj = m["distill_traj"]
    bk = m["belief_kinematics"]
    pw = m["platonic_whitebox"]

    paper_path = ROOT / "PAPER_MODEL_TO_RULE.md"
    readme_path = ROOT / "README.md"
    paper_text = paper_path.read_text(encoding="utf-8") if paper_path.is_file() else ""
    readme_text = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""

    # Canonical exact numeric checks derived directly from locked JSON artifacts
    paper_checks: list[tuple[str, str]] = [
        ("v23.epi_peak", f"{v23['epi_peak_agreement']:.4f}"),
        ("v23.body_peak", f"{v23['body_peak_agreement']:.4f}"),
        ("v23.detector_auroc", f"{v23['detector_auroc']:.4f}"),
        ("v23.mode2_invented", f"{v23['mode2_invented_correct']}/{v23['mode2_invented_n']}"),
        ("v23.mode2_reviewer", f"{v23['mode2_reviewer_correct']}/{v23['mode2_reviewer_n']}"),
        ("telescope.bsf_fve", f"{tel['bsf_val_fve']:.4f}"),
        ("telescope.sae_fve", f"{tel['sae_val_fve']:.4f}"),
        ("telescope.multidim", f"{tel['n_eligible_multidim']}/512"),
        ("telescope.verified", f"{tel['n_verified']}/{tel['n_evaluated']}"),
        ("telescope.blind_acc", f"{tel['aggregate_blind_accuracy'] * 100:.1f}%"),
        ("telescope.speaker_blocks", str(tel["n_speaker_blocks"])),
        ("telescope.weirdchat_cut", f"{tel['weirdchat_mid_doff_reduction'] * 100:.1f}%"),
        ("telescope.wheel_cut", f"{tel['wheel_mid_doff_reduction'] * 100:.1f}%"),
        ("ast.stage0_stretch", f"{ast_m['stage0_stretch_peak']:.3f}x"),
        ("ast.optima_ast", f"{ast_m['optima_ast_auroc']:.4f}"),
        ("ast.optima_lit", f"{ast_m['optima_lit_auroc']:.4f}"),
        ("ast.optima_teacher", f"{ast_m['optima_teacher_auroc']:.4f}"),
        ("ast.parkinsons_ast", f"{ast_m['parkinsons_ast_auroc']:.4f}"),
        ("ast.parkinsons_lit", f"{ast_m['parkinsons_lit_auroc']:.4f}"),
        ("ast.fp_reduction", f"{ast_m['parkinsons_fp_reduction_x']:.2f}x"),
        ("ast.latency_us", f"{ast_m['latency_us']:.1f} µs"),
        ("traj.l20_val", f"{trj['layer20_val_auroc']:.4f}"),
        ("traj.l16_val", f"{trj['layer16_val_auroc']:.4f}"),
        ("traj.l24_val", f"{trj['layer24_val_auroc']:.4f}"),
        ("traj.kink_x_star", f"{trj['peel1_kink_x_star']:.4f}"),
        ("traj.peak_ratio", f"{trj['peel1_peak_ratio']:.2f}x"),
        ("traj.optima_pleiades", f"{trj['optima_pleiades_auroc']:.4f}"),
        ("traj.optima_hw", f"{trj['optima_hw_auroc']:.4f}"),
        ("traj.optima_teacher", f"{trj['optima_teacher_auroc']:.4f}"),
        ("traj.gain_vs_median", f"+{trj['optima_gain_vs_median'] * 100:.2f} pp"),
        ("traj.parkinsons_pleiades", f"{trj['parkinsons_pleiades_auroc']:.4f}"),
        ("traj.parkinsons_hw", f"{trj['parkinsons_hw_auroc']:.4f}"),
        ("traj.conan_blindspot", f"{trj['conan_pleiades_auroc']:.4f}"),
        ("traj.latency_us", f"{trj['latency_us']:.1f} µs"),
        ("bk.qwen_cancel", f"{bk['qwen_topic_cancel_ratio']:.4f}x"),
        ("bk.granite_cancel", f"{bk['granite_topic_cancel_ratio']:.4f}x"),
        ("bk.platonic_blocks", str(bk["n_platonic_blocks"])),
        ("bk.law3_qwen", f"{bk['law3_qwen_retention'] * 100:.2f}%"),
        ("bk.law3_granite", f"{bk['law3_granite_retention'] * 100:.2f}%"),
        ("bk.regex_val", f"{bk['regex_val_wr'] * 100:.2f}%"),
        ("bk.regex_optima", f"{bk['regex_optima_wr'] * 100:.2f}%"),
        ("bk.latency_us", f"{bk['latency_us']:.1f} µs"),
        ("pw.tier2_val", f"{pw['tier2_cons_val_wr'] * 100:.2f}%"),
        ("pw.tier2_optima", f"{pw['tier2_cons_optima_wr'] * 100:.2f}%"),
        ("pw.tier2_all418", f"{pw['tier2_cons_all418_wr'] * 100:.2f}%"),
        ("pw.teacher_retention", f"{pw['teacher_retention_all418'] * 100:.1f}%"),
        ("pw.q2g_wr", f"{pw['q2g_platonic_wr'] * 100:.2f}%"),
        ("pw.g2q_wr", f"{pw['g2q_platonic_wr'] * 100:.2f}%"),
        ("pw.q2g_nonplat", f"{pw['q2g_nonplat_wr'] * 100:.2f}%"),
        ("pw.q2g_diff", f"+{pw['q2g_vs_nonplat_diff_pp']:.2f} pp"),
        ("pw.park_a", f"{pw['tier2_cons_parkinsons_a_wr'] * 100:.2f}%"),
        ("pw.park_b", f"{pw['tier2_cons_parkinsons_b_wr'] * 100:.2f}%"),
        ("pw.shared_terms", f"{pw['shared_same_sign']} / {pw['shared_independent_terms']}"),
    ]

    readme_checks: list[tuple[str, str]] = [
        ("v23.epi_peak", f"{v23['epi_peak_agreement']:.4f}"),
        ("v23.body_peak", f"{v23['body_peak_agreement']:.4f}"),
        ("telescope.multidim", f"{tel['n_eligible_multidim']}/512"),
        ("telescope.verified", f"{tel['n_verified']}/{tel['n_evaluated']}"),
        ("ast.optima_ast", f"{ast_m['optima_ast_auroc']:.4f}"),
        ("ast.latency_us", f"{ast_m['latency_us']:.1f} µs"),
        ("traj.kink_x_star", f"{trj['peel1_kink_x_star']:.4f}"),
        ("traj.optima_pleiades", f"{trj['optima_pleiades_auroc']:.4f}"),
        ("traj.latency_us", f"{trj['latency_us']:.1f} µs"),
        ("pw.tier2_all418", f"{pw['tier2_cons_all418_wr'] * 100:.2f}%"),
        ("pw.q2g_wr", f"{pw['q2g_platonic_wr'] * 100:.2f}%"),
        ("pw.q2g_diff", f"+{pw['q2g_vs_nonplat_diff_pp']:.2f} pp"),
        ("pw.g2q_wr", f"{pw['g2q_platonic_wr'] * 100:.2f}%"),
        ("pw.shared_terms", f"{pw['shared_same_sign']}/{pw['shared_independent_terms']}"),
    ]

    discrepancies.extend(_check_tokens("PAPER_MODEL_TO_RULE.md", paper_text, paper_checks))
    discrepancies.extend(_check_tokens("README.md", readme_text, readme_checks))

    # SVG validation & numeric cross-check
    fig_dir = ROOT / "artifacts" / "synthesis_release" / "figures"
    svg_expectations = {
        "fig1_compilation_taxonomy.svg": [
            f"{ast_m['optima_ast_auroc']:.3f}",
            f"{trj['optima_pleiades_auroc']:.3f}",
            f"{pw['tier2_cons_all418_wr']:.3f}",
            f"{ast_m['parkinsons_lit_auroc']:.3f}",
            f"{trj['parkinsons_hw_auroc']:.3f}",
            f"{bk['surface_tone_parkinsons_b_wr']:.3f}",
        ],
        "fig2_geometry_and_kinks.svg": [
            f"L{v23['epi_peak_layer']}: {v23['epi_peak_agreement']:.3f}",
            f"Body L{v23['body_peak_layer']}: {v23['body_peak_agreement']:.3f}",
            f"{trj['peel1_kink_x_star']:.4f}",
            f"{trj['peel1_peak_ratio']:.2f}",
            f"{tel['wheel_mid_doff_reduction'] * 100:.1f}%",
        ],
        "fig3_platonic_transfer.svg": [
            f"{pw['q2g_platonic_wr'] * 100:.1f}%",
            f"{pw['q2g_nonplat_wr'] * 100:.1f}%",
            f"+{pw['q2g_vs_nonplat_diff_pp']:.2f} pp",
            f"{pw['tier2_cons_all418_wr'] * 100:.2f}%",
            "eval_cca_03",
            "M_P003_to_P004",
        ],
    }

    svg_status: dict[str, Any] = {}
    for fname, expected_vals in svg_expectations.items():
        fp = fig_dir / fname
        if not fp.is_file():
            discrepancies.append({"document": fname, "error": "missing_svg"})
            svg_status[fname] = {"exists": False}
            continue
        raw = fp.read_text(encoding="utf-8")
        n_bytes = len(raw.encode("utf-8"))
        xml_ok = True
        try:
            ET.fromstring(raw)
        except ET.ParseError as exc:
            xml_ok = False
            discrepancies.append({"document": fname, "error": f"xml_parse_error: {exc}"})
        if n_bytes <= 4096:
            discrepancies.append({"document": fname, "error": f"svg_too_small: {n_bytes} bytes"})
        misses = _check_tokens(fname, raw, [(f"svg.{i}", tok) for i, tok in enumerate(expected_vals)])
        discrepancies.extend(misses)
        svg_status[fname] = {
            "exists": True,
            "bytes": n_bytes,
            "xml_valid": xml_ok,
            "numeric_checks_passed": len(expected_vals) - len(misses),
            "numeric_checks_total": len(expected_vals),
        }

    # Also verify Study 5 (Periodic Table v1 + v1.1) metrics & new artifacts/paper_figures/*.svg
    v1_qa_p = ROOT / "artifacts" / "system_atlas" / "quotient_atlas_summary.json"
    v11_p = ROOT / "artifacts" / "system_atlas_v1_1" / "counter_torque_v1_1_summary.json"
    v11_report_path = ROOT / "RESULTS_PERIODIC_TABLE_V1_1.md"
    paper_fig_status: dict[str, Any] = {}
    if v1_qa_p.is_file() and v11_p.is_file():
        v1_qa = json.loads(v1_qa_p.read_text(encoding="utf-8"))
        v11 = json.loads(v11_p.read_text(encoding="utf-8"))
        c11 = v11["benchmark"]["v1_1_PureVarnishFree_Bilinear_Consensus"]
        sh11 = v11["benchmark"]["v1_1_CaseShuffled_Control"]
        dt11 = v11["double_transfer_matrix"]
        op11 = v11["open_pool_twin_audit"]
        s5_checks = [
            ("s5.twin_top1", f"{v1_qa['twin_retrieval']['quotient_consensus']['top1_acc'] * 100:.2f}%"),
            ("s5.ising_r", f"{v1_qa['block_ising']['cross_species_alignment']['ising_edge_pearson_r']:.4f}"),
            ("s5.v11_optima", f"{c11['optima_primary']['win_rate'] * 100:.2f}%"),
            ("s5.v11_lodo", f"{v11['lodo_8fold_v1_1']['mean_primary_wr'] * 100:.2f}%"),
            ("s5.v11_pb", f"{c11['parkinsons_b_mismatch']['win_rate'] * 100:.2f}%"),
            ("s5.v11_pa", f"{c11['parkinsons_a_placebo']['win_rate'] * 100:.2f}%"),
            ("s5.v11_q2g", f"{dt11['qwen_to_granite']['win_rate'] * 100:.2f}%"),
            ("s5.v11_g2q", f"{dt11['granite_to_qwen']['win_rate'] * 100:.2f}%"),
            ("s5.v11_q2g_gain", f"+{dt11['q2g_gain_over_nonplatonic_pp']:.2f} pp"),
            ("s5.v11_shuf_opt", f"{sh11['optima_primary']['win_rate'] * 100:.2f}%"),
            ("s5.v11_shuf_pb", f"{sh11['parkinsons_b_mismatch']['win_rate'] * 100:.2f}%"),
            ("s5.v11_open_q", f"+{op11['cross_domain_top1_gain_pp']['qwen_all512']:.2f}"),
            ("s5.v11_frob_cos", f"{v11['diagnostics']['bilinear_M_rem_cross_species_frob_cosine']:.4f}"),
        ]
        s5_readme_checks = [
            ("s5.twin_top1", f"{v1_qa['twin_retrieval']['quotient_consensus']['top1_acc'] * 100:.2f}%"),
            ("s5.ising_r", f"{v1_qa['block_ising']['cross_species_alignment']['ising_edge_pearson_r']:.4f}"),
            ("s5.v11_optima", f"{c11['optima_primary']['win_rate'] * 100:.2f}%"),
            ("s5.v11_lodo", f"{v11['lodo_8fold_v1_1']['mean_primary_wr'] * 100:.2f}%"),
            ("s5.v11_pb", f"{c11['parkinsons_b_mismatch']['win_rate'] * 100:.2f}%"),
            ("s5.v11_pa", f"{c11['parkinsons_a_placebo']['win_rate'] * 100:.2f}%"),
            ("s5.v11_q2g_gain", f"+{dt11['q2g_gain_over_nonplatonic_pp']:.2f} pp"),
        ]
        discrepancies.extend(_check_tokens("PAPER_MODEL_TO_RULE.md", paper_text, s5_checks))
        discrepancies.extend(_check_tokens("README.md", readme_text, s5_readme_checks))
        if v11_report_path.is_file():
            v11_text = v11_report_path.read_text(encoding="utf-8")
            discrepancies.extend(_check_tokens("RESULTS_PERIODIC_TABLE_V1_1.md", v11_text, s5_checks[2:]))

        pfig_dir = ROOT / "artifacts" / "paper_figures"
        for fname in (
            "fig1_depth_and_substrates.svg",
            "fig2_cross_species_transfer.svg",
            "fig3_periodic_table_and_counter_torque.svg",
        ):
            fp = pfig_dir / fname
            if not fp.is_file():
                discrepancies.append({"document": f"paper_figures/{fname}", "error": "missing_svg"})
                paper_fig_status[fname] = {"exists": False}
                continue
            raw = fp.read_text(encoding="utf-8")
            n_bytes = len(raw.encode("utf-8"))
            xml_ok = True
            try:
                ET.fromstring(raw)
            except ET.ParseError as exc:
                xml_ok = False
                discrepancies.append({"document": f"paper_figures/{fname}", "error": f"xml_parse_error: {exc}"})
            if n_bytes <= 4096:
                discrepancies.append({"document": f"paper_figures/{fname}", "error": f"svg_too_small: {n_bytes}"})
            paper_fig_status[fname] = {"exists": True, "bytes": n_bytes, "xml_valid": xml_ok}

    # v3.0 Campaigns: Discovery Probe, Wild Postmortems, CellGemma Waves 1-3 + Track A Wet-Lab, Closed-Loop ODEs
    v3_checks: list[tuple[str, str]] = []
    v3_readme_checks: list[tuple[str, str]] = []
    dp_p = ROOT / "artifacts" / "system_atlas_discovery_probe" / "discovery_probe_summary.json"
    wild_p = ROOT / "artifacts" / "wild_postmortem_atlas" / "wild_analysis_summary.json"
    wrem_p = ROOT / "artifacts" / "wild_postmortem_atlas" / "wild_remedy_audit.json"
    cg1_p = ROOT / "artifacts" / "cellgemma_mri" / "cellgemma_wave1_summary.json"
    dm_p = ROOT / "artifacts" / "cellgemma_mri" / "depmap_ablation" / "depmap_ablation_summary.json"
    wl_p = ROOT / "artifacts" / "cellgemma_mri" / "wetlab_nomination" / "wetlab_nomination_summary.json"
    cl_p = ROOT / "artifacts" / "wave3_validation" / "closed_loop_tournament_summary.json"
    if all(p.is_file() for p in (dp_p, wild_p, wrem_p, cg1_p, dm_p, wl_p, cl_p)):
        dp = json.loads(dp_p.read_text(encoding="utf-8"))
        wild = json.loads(wild_p.read_text(encoding="utf-8"))
        wrem = json.loads(wrem_p.read_text(encoding="utf-8"))
        cg1 = json.loads(cg1_p.read_text(encoding="utf-8"))
        dm = json.loads(dm_p.read_text(encoding="utf-8"))
        wl = json.loads(wl_p.read_text(encoding="utf-8"))
        cl = json.loads(cl_p.read_text(encoding="utf-8"))

        w_ic = wild["audit1_alignment_and_antimemorization"]["centering_regimes"]["industry_centered"]
        w_tmp = wild["audit1_alignment_and_antimemorization"]["temporal_anti_memorization"]["industry_centered"]
        w_a4 = wild["audit4_wild_isotopes"]
        dm_deg = dm["test2_3_2x2_variance_attribution"]["empirical_6x12_text_stripping_attribution"]["deg"]
        cl_p5 = cl["pooled_unseen_60_policies"]["P5_LEACE_Context_Bilinear"]
        cl_p1 = cl["pooled_unseen_60_policies"]["P1_Static_Precision_Ising"]
        cl_p3 = cl["pooled_unseen_60_policies"]["P3_Context_Free_Marginal"]

        v3_checks = [
            ("v3.dp_quant6", f"{dp['headline_metrics']['probe_a']['quantum_6D_optima_nc_acc'] * 100:.2f}%"),
            ("v3.dp_pperp", f"{dp['headline_metrics']['probe_a']['P_perp_5D_heldout208_procrustes_r']:.4f}"),
            ("v3.dp_jcurl", f"{dp['headline_metrics']['probe_c']['s2_s4_J_curl_QG_frob_cos']:.4f}"),
            ("v3.wild_12d", f"{w_ic['full_12D_quotient']['r_proc']:.4f}"),
            ("v3.wild_delta", f"{w_tmp['quantum_6D']['diff_r_proc_post_minus_pre']:+.4f}"),
            ("v3.wild_a2", f"{w_a4['A2_Congestion_Thrashing']['consensus_assigned_hard']['pearson_r']:.4f}"),
            ("v3.wild_a6", f"{w_a4['A6_Buffer_Cliff_Collapse']['consensus_assigned_hard']['pearson_r']:.4f}"),
            ("v3.wild_rem_real", f"{wrem['real_action_pairs_all']['v1_1_8wt_bilinear_law']['consensus']['win_rate'] * 100:.2f}%"),
            ("v3.cg_frag", f"{cg1['headline_metrics']['mean_fragmentation_ratio_sae_over_bsf']:.2f}x"),
            ("v3.cg_detext_r", f"{dm_deg['raw_response_alignment']['pearson_r']:.4f}"),
            ("v3.cg_detext_var", f"{dm_deg['raw_response_alignment']['r2_explained_by_source_alone'] * 100:.1f}%"),
            ("v3.wl_nvp_at2", f"{wl['headlines']['nvp_mono_at2_gpnmb_dlo']:+.2f}"),
            ("v3.wl_gs_at2", f"{wl['headlines']['gs9973_at2_gpnmb_dlo']:+.2f}"),
            ("v3.wl_nav_twi", f"{wl['headlines']['nvp_navitoclax_twi_gain_vs_nav']:+.2f}"),
            ("v3.cl_p5_stab", f"{cl_p5['top1_stabilization_rate'] * 100:.1f}%"),
            ("v3.cl_p5_bf", f"{cl_p5['iatrogenic_backfire_rate'] * 100:.1f}%"),
            ("v3.cl_p1_stab", f"{cl_p1['top1_stabilization_rate'] * 100:.1f}%"),
            ("v3.cl_p3_stab", f"{cl_p3['top1_stabilization_rate'] * 100:.1f}%"),
            ("v3.cl_lodo_k0", f"{cl['lodo_platonic_transfer']['mean_lodo_zero_shot_stab_rate'] * 100:.1f}%"),
            ("v3.cl_lodo_k16", f"{cl['lodo_platonic_transfer']['mean_k16_few_shot_stab_rate'] * 100:.1f}%"),
        ]
        v3_readme_checks = [
            ("v3.wild_12d", f"{w_ic['full_12D_quotient']['r_proc']:.4f}"),
            ("v3.wild_a6", f"{w_a4['A6_Buffer_Cliff_Collapse']['consensus_assigned_hard']['pearson_r']:.4f}"),
            ("v3.wild_rem_real", f"{wrem['real_action_pairs_all']['v1_1_8wt_bilinear_law']['consensus']['win_rate'] * 100:.2f}%"),
            ("v3.cg_frag", f"{cg1['headline_metrics']['mean_fragmentation_ratio_sae_over_bsf']:.2f}x"),
            ("v3.cg_detext_var", f"{dm_deg['raw_response_alignment']['r2_explained_by_source_alone'] * 100:.1f}%"),
            ("v3.wl_nvp_at2", f"{wl['headlines']['nvp_mono_at2_gpnmb_dlo']:+.2f}"),
            ("v3.cl_p5_stab", f"{cl_p5['top1_stabilization_rate'] * 100:.1f}%"),
            ("v3.cl_p3_stab", f"{cl_p3['top1_stabilization_rate'] * 100:.1f}%"),
        ]
        discrepancies.extend(_check_tokens("PAPER_MODEL_TO_RULE.md", paper_text, v3_checks))
        discrepancies.extend(_check_tokens("README.md", readme_text, v3_readme_checks))

    # Audit relative markdown links & images
    broken_links = _audit_markdown_links(paper_path) + _audit_markdown_links(readme_path)
    if v11_report_path.is_file():
        broken_links += _audit_markdown_links(v11_report_path)
    wetlab_brief_path = ROOT / "WETLAB_NOMINATION_BRIEF_GPNMB_CART.md"
    if wetlab_brief_path.is_file():
        broken_links += _audit_markdown_links(wetlab_brief_path)
    archives = verify_all_9_archives(ROOT, full_hash=full_hash)
    archives_15 = verify_all_15_archives(ROOT, full_hash=full_hash)

    all_passed = (
        len(discrepancies) == 0
        and len(broken_links) == 0
        and bool(archives["all_intact"])
        and bool(archives_15["all_intact"])
        and archives_15["manifests_verified"] == 15
    )

    return {
        "all_passed": all_passed,
        "paper_checks_total": len(paper_checks) + (len(s5_checks) if paper_fig_status else 0) + len(v3_checks),
        "readme_checks_total": len(readme_checks) + (len(s5_readme_checks) if paper_fig_status else 0) + len(v3_readme_checks),
        "n_discrepancies": len(discrepancies),
        "discrepancies": discrepancies,
        "n_broken_links": len(broken_links),
        "broken_links": broken_links,
        "svgs": svg_status,
        "paper_figures": paper_fig_status,
        "archives": archives,
        "archives_15": archives_15,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify numeric, link & SHA-256 provenance across the synthesis release.")
    parser.add_argument("--fast", action="store_true", help="Check archive file presence instead of full bit-for-bit SHA-256")
    args = parser.parse_args(argv)
    report = run_provenance_audit(full_hash=not args.fast)
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
