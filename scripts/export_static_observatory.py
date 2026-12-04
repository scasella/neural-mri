#!/usr/bin/env python3
"""Deterministic Zero-PyTorch Static GitHub Pages Observatory Exporter (scripts/export_static_observatory.py -> docs/).

Compiles locked Neural MRI v6.0 artifacts into a self-contained, zero-CDN, zero-backend
interactive static web application under ``docs/`` (<= 14.0 MB, 100% relative asset URLs,
offline-capable via ``python3 -m http.server -d docs 8080`` and live on GitHub Pages).

Invariants enforced at entry and exit:
  1. Zero PyTorch / Hugging Face imports (``assert "torch" not in sys.modules``).
  2. All 19/19 immutable SHA-256 archive manifests (1,082 locked files) bit-for-bit intact.
  3. >= 14.0 GiB free disk headroom before and after export.
  4. Zero ``file://`` URLs anywhere inside ``docs/``.
  5. Total exported ``docs/`` size <= 14.0 MB.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.wave3_archives import verify_all_19_archives  # noqa: E402

DOCS_DIR = ROOT / "docs"
MIN_FREE_BYTES = 14 * (1024**3)
MAX_DOCS_BYTES = 14 * (1024**2)

PDF_SOURCES: tuple[tuple[str, str], ...] = (
    ("paper/venue_ml_geometry/ml_geometry_main.pdf", "ml_geometry_main.pdf"),
    ("paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf", "cellgemma_mri_main.pdf"),
    ("paper/main.pdf", "main.pdf"),
)

SVG_SOURCES: tuple[tuple[str, str], ...] = (
    ("artifacts/paper_figures/fig1_depth_and_substrates.svg", "fig1_depth_and_substrates.svg"),
    ("artifacts/paper_figures/fig2_cross_species_transfer.svg", "fig2_cross_species_transfer.svg"),
    ("artifacts/paper_figures/fig3_periodic_table_and_counter_torque.svg", "fig3_periodic_table_and_counter_torque.svg"),
    ("artifacts/cellgemma_mri/figures/fig4_cross_kingdom_periodic_table.svg", "fig4_cross_kingdom_periodic_table.svg"),
    ("artifacts/cellgemma_mri/figures/fig5_empirical_detexted_ablation.svg", "fig5_empirical_detexted_ablation.svg"),
    ("artifacts/wave3_validation/figures/fig6_closed_loop_counter_torque.svg", "fig6_closed_loop_counter_torque.svg"),
    ("artifacts/wave4_discovery/figures/fig7_bivector_reasoning.svg", "fig7_bivector_reasoning.svg"),
    ("artifacts/wave4_discovery/figures/fig8_cellgemma_42layer_and_dark_genes.svg", "fig8_cellgemma_42layer_and_dark_genes.svg"),
    ("artifacts/wave4_discovery/figures/fig9_multiset_elements_09_12.svg", "fig9_multiset_elements_09_12.svg"),
    ("artifacts/wave5_publication/figures/fig10_wild_cot_triad_and_dark_v2.svg", "fig10_wild_cot_triad_and_dark_v2.svg"),
    ("artifacts/wave6_bio_validation/figures/fig11_orthogonal_crispr_and_bench_kit.svg", "fig11_orthogonal_crispr_and_bench_kit.svg"),
    ("artifacts/wave6_search_cot/figures/fig12_within_model_search_and_abort_control.svg", "fig12_within_model_search_and_abort_control.svg"),
    ("artifacts/wild_postmortem_atlas/fig_wild_postmortems.svg", "fig_wild_postmortems.svg"),
)

BENCH_CSV_SOURCES: tuple[str, ...] = (
    "protocol2_crispri_sgrna_oligos.csv",
    "protocols_1_2_rt_qpcr_primers.csv",
    "protocol1_gpnmb_flow_96well_map.csv",
    "protocol2a_seahorse_xfe96_map.csv",
    "protocol2b_lysotracker_96well_map.csv",
)


def _assert_invariants(stage: str) -> dict[str, Any]:
    assert "torch" not in sys.modules, f"[{stage}] torch must NEVER be imported!"
    assert "transformers" not in sys.modules, f"[{stage}] transformers must NEVER be imported!"
    free_b = shutil.disk_usage(ROOT).free
    if free_b < MIN_FREE_BYTES:
        raise RuntimeError(f"[{stage}] Low disk space: {free_b / (1024**3):.2f} GiB < 14.0 GiB")
    arch = verify_all_19_archives(ROOT, full_hash=True)
    if not arch["all_intact"]:
        raise RuntimeError(f"[{stage}] Archive verification failed: {arch['errors']}")
    return arch


def _read_json(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _build_observatory_bundle(arch: dict[str, Any]) -> dict[str, Any]:
    synth = _read_json("artifacts/synthesis_release/synthesis_metrics_manifest.json")
    v11 = _read_json("artifacts/system_atlas_v1_1/counter_torque_v1_1_summary.json")
    enc8 = _read_json("artifacts/system_atlas/encyclopedia_elements.json")
    cl_sim = _read_json("artifacts/wave3_validation/closed_loop_tournament_summary.json")
    w4_ple = _read_json("artifacts/wave4_discovery/cellgemma_ple_dark_atlas_summary.json")
    w4_pt = _read_json("artifacts/wave4_discovery/periodic_table_expansion_summary.json")
    w5_triad = _read_json("artifacts/wave5_publication/ode_primacy_recency_triad.json")
    w6a_sum = _read_json("artifacts/wave6_bio_validation/orthogonal_crispr_validation_summary.json")
    w6a_aud = _read_json("artifacts/wave6_bio_validation/dark_proteome_orthogonal_audit.json")
    w6a_kit = _read_json("artifacts/wave6_bio_validation/bench_execution_kit/bench_execution_kit_summary.json")
    w6b_sum = _read_json("artifacts/wave6_search_cot/search_cot_control_summary.json")

    kit_dir = ROOT / "artifacts" / "wave6_bio_validation" / "bench_execution_kit"
    sgrna_rows = _read_csv_rows(kit_dir / "protocol2_crispri_sgrna_oligos.csv")
    qpcr_rows = _read_csv_rows(kit_dir / "protocols_1_2_rt_qpcr_primers.csv")

    # Compact 20-gene dark-proteome audit entries
    dark_entries = []
    for e in w6a_aud["entries"]:
        top_ct = ""
        if e.get("hpa_top_cell_types"):
            top_ct = str(e["hpa_top_cell_types"][0].get("cell_type", ""))
        top_ppi = [
            f"{p['gene']}({p['experiments']})"
            for p in (e.get("string_top5_trans_exp_partners") or [])[:3]
        ]
        dark_entries.append(
            {
                "rank": e["audit_rank"],
                "gene": e["gene"],
                "chr_arm": e.get("chr_arm", ""),
                "location": e.get("location", ""),
                "cohort": "Unanimous v2" if e.get("is_unanimous_v2") else "Boundary v1->v2",
                "nominated_pathway": e["nominated_pathway"],
                "resolved_pathway": e.get("resolved_pathway", e["nominated_pathway"]),
                "tier": e["orthogonal_tier"],
                "cellgemma_geomean_z": e.get("cellgemma_v2_geomean_z"),
                "chronos_measured": bool(e.get("chronos_trans_measured")),
                "chronos_pan_mean": e.get("chronos_pan_mean"),
                "chronos_nom_z": e.get("chronos_nom_z"),
                "chronos_top1_pathway": e.get("chronos_top1_pathway"),
                "chronos_top1_z": e.get("chronos_top1_z"),
                "expr_nom_z": e.get("expr_nom_z"),
                "hpa_sc_nom_z": e.get("hpa_sc_nom_z"),
                "hpa_top_cell_type": top_ct,
                "hpa_if_main": e.get("hpa_if_main_location") or "None",
                "hpa_if_rel": e.get("hpa_if_reliability") or "",
                "string_ge400": e.get("string_n_trans_exp_ge400_partners", 0),
                "string_div_pw": e.get("string_top_divergent_pathway"),
                "string_top_partners": ", ".join(top_ppi),
                "notes": e.get("evidence_notes", []),
            }
        )

    # Compact E01-E08 + E09-E12 catalog
    elements_catalog = []
    for el in enc8.get("elements", []):
        elements_catalog.append(
            {
                "code": f"E{int(el['atomic_number']):02d}",
                "symbol": el.get("symbol", ""),
                "name": el.get("short_title", el.get("archetype", "")),
                "family": el.get("family", "Meadows Quotient (v1/v1.1)"),
                "status": "CANONICAL_E01_E08",
                "metric_label": f"Q<->G cos={el.get('qwen_granite_centroid_cosine', 0):.3f} | Twin Top-1={el.get('twin_retrieval_top1_consensus', 0)*100:.1f}%",
                "summary": el.get("law_summary", ""),
            }
        )
    for el in w4_pt["elements_09_12_p_perp_5d"].get("elements", []):
        br = el.get("bridges", {})
        qgr = float(br.get("q_vs_gr", {}).get("post_r", 0.0))
        qge = float(br.get("q_vs_ge", {}).get("post_r", 0.0))
        gge = float(br.get("gr_vs_ge", {}).get("post_r", 0.0))
        ent = el.get("pole_industry_entropy", {})
        h_val = float(ent.get("min", ent.get("mean", 0.0))) if isinstance(ent, dict) else float(ent)
        pos_ex = [str(x.get("title", x))[:60] if isinstance(x, dict) else str(x)[:60] for x in (el.get("positive_pole_exemplars") or [])[:2]]
        neg_ex = [str(x.get("title", x))[:60] if isinstance(x, dict) else str(x)[:60] for x in (el.get("negative_pole_exemplars") or [])[:2]]
        elements_catalog.append(
            {
                "code": el["element_code"],
                "symbol": el["element_code"],
                "name": f"Post-Cutoff 5D P_perp Axis {el['axis_index']}",
                "family": "3-Species Post-Cutoff Wild v2 (N=520)",
                "status": "PROMOTED_3_SPECIES" if el.get("promoted") else "GENERALIST_2_SPECIES",
                "metric_label": f"Q<->Gr={qgr:.3f} | Q<->Ge={qge:.3f} | Gr<->Ge={gge:.3f} | H_min={h_val:.3f} | sub-src R2<1e-31",
                "summary": f"+Pole: {'; '.join(pos_ex)}  ||  -Pole: {'; '.join(neg_ex)}",
            }
        )

    # Compact 5 Conditional-Null Gates payload
    b1_tor = w4_ple["track_b1_42layer_circuits"]["clifford_torus_topk_null_audit"]
    g4_hl = w6a_sum["headlines"]
    g5_hl = w6b_sum["headlines"]
    g5_p1 = w6b_sum["part1_conditional_null_gate5"]
    tri_hl = w5_triad["headlines"]

    gates_cards = [
        {
            "id": "Gate #1",
            "title": "Top-K chi2_4-Tail Clifford Torus Origin-Void Trap",
            "naive": f"{b1_tor['cellgemma_gene_blocks']['n_passing_naive_fdr05']}/128 CellGemma & {b1_tor['qwen3_telescope_4b']['n_passing_naive_fdr05']}/16 Qwen3 blocks pass naive 4D Gaussian FDR<0.05",
            "conditional": f"0/128 CellGemma & 0/16 Qwen3 survive exact Top-K chi2_4-tail norm gating (origin void q10/q50 mechanically inflates 0.56 -> 0.94-0.96)",
            "remedy": "Always condition sparse 4D dictionary clouds on ||z||^2 ~ chi2_4 | chi2_4 > F^{-1}(1 - k/G) before claiming toroidal topology.",
            "snippet": "from platonic_mri import gates\nres = gates.audit_gate1_topk_clifford_torus(Z_4d, k_active=4, n_total_blocks=128)\nprint(res.n_passing_naive_fdr05, '->', res.n_surviving_cond_fdr05, res.verdict)",
        },
        {
            "id": "Gate #2",
            "title": "Isotropic Random-Matrix Skew Trap",
            "naive": "Biological post-perturbation operator M_post skew Frobenius share = 67.9% (> 50% looks strongly non-conservative)",
            "conditional": "Exact d=12 isotropic random-matrix baseline is sqrt(11/24) = 67.70%; action-permutation p = 0.869 (NULL in CellGemma, NON-NULL p <= 2e-4 in RK4 ODEs)",
            "remedy": "Compare ||M_skew||_F / ||M||_F against sqrt((d-1)/(2d)) and run paired action-label permutations.",
            "snippet": "from platonic_mri import gates\nres = gates.audit_gate2_isotropic_skew(M_op, U_left=Q_ctx, V_right=dQ_act, n_perm=1000)\nprint(res.skew_frobenius_share, 'vs iso', res.isotropic_skew_baseline, res.verdict)",
        },
        {
            "id": "Gate #3",
            "title": "Signed 3-Regime Sequential Order-Asymmetry Triad",
            "naive": "Squaring unsigned r^2 conflates last-action recency overwrite (r < 0) with opposite first-action cliff primacy (r > 0)",
            "conditional": f"bio_ode: {tri_hl['bio_ode_recency_pct']:.2f}% recency (r={tri_hl['bio_ode_r']:+.3f}); service_sim: {tri_hl['service_sim_interaction_pct']:.2f}% queue hysteresis; grid_ode: {tri_hl['grid_ode_recency_pct']:.2f}% recency / {tri_hl['grid_ode_primacy_pct']:.2f}% cliff primacy / {tri_hl['grid_ode_interaction_pct']:.2f}% interaction (r={tri_hl['grid_ode_r']:+.3f})",
            "remedy": "Sign-gate variance shares into max(0,-r)^2 (recency), max(0,+r)^2 (primacy), and 1-r^2 (nonlinear interaction).",
            "snippet": "from platonic_mri import gates\nres = gates.audit_gate3_signed_order_triad(loss_uv, loss_vu, benefit_u, benefit_v)\nprint(res.regime_classification, res.recency_overwrite_share, res.cliff_primacy_share)",
        },
        {
            "id": "Gate #4",
            "title": "Wainberg GLS & Cis-Chromosomal Synteny Trap (chr19)",
            "naive": "Raw DepMap Chronos Pearson is swamped by screen-batch noise; GLS whitening alone still retains huge same-chromosome proximity bias",
            "conditional": f"GLS cuts chr19 trans batch noise {g4_hl['gate4_trans_batch_reduction_chr19_x']:.0f}x while exposing {g4_hl['gate4_chr19_gls_abs15_inflation']:.2f}x cis-chr19 ({g4_hl['gate4_chr19_gls_arm_pos15_inflation']:.2f}x same-arm) synteny (+{g4_hl['gate4_gls_cis_leakage_pp']:.2f} pp LOO bias)",
            "remedy": "Enforce BOTH Wainberg GLS whitening (Sigma^{-1/2}) AND strict trans-chromosomal masking (chr_ref != chr_query).",
            "snippet": "from platonic_mri import gates\nres = gates.audit_gate4_trans_chromosomal_gls(X_chronos, chroms)\nZ_safe = res.Z_gls  # pair with chr_i != chr_j masking",
        },
        {
            "id": "Gate #5",
            "title": "Two-Sided Step-Count & Path-Length Brownian Bivector Scaling Trap",
            "naive": f"Raw all-pairs wedges scale O(m^2) ({g5_p1['full_trace']['raw_allpairs_parkinsons']['win_rate']*100:.1f}% Park.); naive 1/(m-1) over-divides diffusive paths O(1/sqrt(m-1)) ({g5_p1['full_trace']['naive_1_over_m_s7_parkinsons']['win_rate']*100:.1f}% Park.)",
            "conditional": f"Brownian 1/sqrt(m-1) spherical S^7 scaling + two-stage unlabeled causal LEACE (max_cov < 1e-14) restores O(1) neutrality ({g5_p1['prefix_tau_050']['brownian_leace_parkinsons']['win_rate']*100:.1f}% Park. at tau=0.50; {g5_hl['topo50_optima_bc_wr']*100:.1f}% both-completed OPTIMA)",
            "remedy": "Scale spherical exterior bivectors by 1/sqrt(m-1) and erase [m, log m, sqrt(m-1)] with locked causal LEACE.",
            "snippet": "from platonic_mri import gates\nres = gates.audit_gate5_brownian_bivector_scaling(paths, parkinsons_pairs=pairs)\nprint(res.verdict, res.leace_max_cov_residual)",
        },
    ]

    # Compact decision matrix
    decision_matrix = [
        {
            "regime": "I-A. Formal Syntax (Python AST)",
            "pipeline": "L20 onion-peel -> pure-stdlib ast rule + refactor Parkinson's control",
            "footprint": f"Zero-AI pure stdlib ({synth['distill_ast']['latency_us']:.1f} us/fn, {int(round(synth['distill_ast']['speedup_x'])):,}x)",
            "outcome": f"{synth['distill_ast']['optima_ast_auroc']:.4f} OPTIMA (beats {synth['distill_ast']['optima_lit_auroc']:.4f} lit & {synth['distill_ast']['optima_teacher_auroc']:.4f} teacher); {synth['distill_ast']['parkinsons_fp_reduction_x']:.2f}x lower refactor FP",
        },
        {
            "regime": "I-B. Action Traces (SWE-Gym)",
            "pipeline": f"L20 BSF + kappa_1(x) kink (x*={synth['distill_traj']['peel1_kink_x_star']:.4f}) -> {synth['distill_traj']['n_weights']}-wt stdlib guard",
            "footprint": f"Zero-AI pure stdlib ({synth['distill_traj']['latency_us']:.1f} us/traj, {int(round(synth['distill_traj']['speedup_x'])):,}x)",
            "outcome": f"{synth['distill_traj']['optima_pleiades_auroc']:.4f} OPTIMA (+{synth['distill_traj']['optima_gain_vs_median']*100:.2f} pp vs q50=1.0); 0.000 debug FP",
        },
        {
            "regime": "II. Open Prose & Search CoT",
            "pipeline": "Orthogonal cross-covariance projection + swap-invariant CCA + Gate #5 Brownian 1/sqrt(m-1) bivectors",
            "footprint": "Frozen encoder + 8-10 white-box weights (zero state lookahead)",
            "outcome": f"CMV {synth['platonic_whitebox']['tier2_cons_all418_wr']*100:.2f}% (+{synth['platonic_whitebox']['q2g_vs_nonplat_diff_pp']:.2f} pp Q->G); 100% same-gen search tau=0.50 {g5_hl['topo50_optima_cons_wr']*100:.1f}% ({g5_hl['topo50_optima_bc_wr']*100:.1f}% B-C); {g5_hl['abort50_tokens_saved_pct']:.1f}% tokens saved",
        },
        {
            "regime": "III-A. Static Failure Atlases",
            "pipeline": "Unlabeled baseline + LEACE Quotient (K=12) + 8-wt pure zero-additive bilinear law",
            "footprint": "Frozen encoder + 8 bilinear weights (zero-shot double transfer)",
            "outcome": f"76.56% unseen twins; {v11['benchmark']['v1_1_PureVarnishFree_Bilinear_Consensus']['optima_primary']['win_rate']*100:.2f}% OPTIMA, {v11['benchmark']['v1_1_PureVarnishFree_Bilinear_Consensus']['parkinsons_a_placebo']['win_rate']*100:.2f}% placebo; wild N=520 (2/4 3-species, R2<1e-31)",
        },
        {
            "regime": "III-B. Closed-Loop & Perturbation Control",
            "pipeline": "LEACE + context-bilinear M_ctx + k=8-16 local polarity calibration + signed ODE triad",
            "footprint": "Low-rank M_ctx + 4-gate statistical audit (zero PyTorch offline)",
            "outcome": f"{cl_sim['pooled_unseen_60_policies']['P5_LEACE_Context_Bilinear']['top1_stabilization_rate']*100:.1f}% RK4 stab ({cl_sim['pooled_unseen_60_policies']['P5_LEACE_Context_Bilinear']['iatrogenic_backfire_rate']*100:.1f}% BF) vs {cl_sim['pooled_unseen_60_policies']['P1_Static_Precision_Ising']['top1_stabilization_rate']*100:.1f}% Ising; CellGemma AT2 shield + DepMap BCL2L1",
        },
    ]

    # Compact RK4 tournament table
    rk4_rows = []
    for k, label in (
        ("P1_Static_Precision_Ising", "P1: Static Precision / Block-Ising"),
        ("P2_Raw_Uncleaned_Bilinear", "P2: Raw Context-Bilinear (No LEACE)"),
        ("P3_Context_Free_Marginal", "P3: Context-Free Marginal Remedy"),
        ("P4_LEACE_Crisis_Bilinear", "P4: LEACE + Crisis-Only Bilinear"),
        ("P5_LEACE_Context_Bilinear", "P5: LEACE + Context-Bilinear (M_ctx)"),
    ):
        d = cl_sim["pooled_unseen_60_policies"][k]
        rk4_rows.append(
            {
                "policy": label,
                "stab_pct": round(float(d["top1_stabilization_rate"]) * 100.0, 1),
                "backfire_pct": round(float(d["iatrogenic_backfire_rate"]) * 100.0, 1),
                "auroc": round(float(d["mean_stab_vs_back_auroc"]), 4),
            }
        )

    # Compact Wave 6B Pareto & showcase pools
    p3 = w6b_sum["part3_causal_online_early_abort"]
    pareto_by_tau = {}
    for tk, pmap in p3["assay3a_pareto_by_tau"].items():
        pareto_by_tau[tk] = {}
        for pol in (
            "P0_Unpruned_Baseline",
            "P1_Random_Abort",
            "P2_Confidence_Entropy_LogProb_Guard",
            "P3_Surface_Length_Repetition_Guard",
            "P4_Platonic_Prefix_State_Guard",
            "P5_Platonic_Bivector_Kink_Guard",
            "P5_Single_Encoder_Self",
            "P5_Q_to_G_Zero_Shot",
            "P5_G_to_Q_Zero_Shot",
        ):
            if pol in pmap:
                pareto_by_tau[tk][pol] = {
                    "top1_pct": round(float(pmap[pol]["top1_solve_rate"]) * 100.0, 1),
                    "maj_pct": round(float(pmap[pol]["survivor_majority_solve_rate"]) * 100.0, 1),
                    "auroc": round(float(pmap[pol]["within_pool_auroc"]), 4),
                    "saved_pct": round(float(pmap[pol]["tokens_saved_pct"]), 2),
                }

    iso_rows = []
    iso_map = p3["assay3b_iso_compute_tau050"]
    for pol in (
        "P0_Unpruned_Baseline",
        "P1_Random_Abort",
        "P2_Confidence_Entropy_LogProb_Guard",
        "P3_Surface_Length_Repetition_Guard",
        "P4_Platonic_Prefix_State_Guard",
        "P5_Platonic_Bivector_Kink_Guard",
        "P5_Single_Encoder_Self",
        "P5_Q_to_G_Zero_Shot",
        "P5_G_to_Q_Zero_Shot",
    ):
        if pol in iso_map:
            iso_rows.append(
                {
                    "policy": pol,
                    "iso_solve_pct": round(float(iso_map[pol]["iso_compute_solve_rate"]) * 100.0, 1),
                }
            )

    return {
        "meta": {
            "version": "6.0.0",
            "author": "Stephen Casella",
            "repo_url": "https://github.com/scasella/neural-mri",
            "doi_ml": "10.5281/zenodo.24849287",
            "doi_compbio": "10.5281/zenodo.24849374",
            "pages_url": "https://scasella.github.io/neural-mri/",
            "manifests_verified": arch["manifests_verified"],
            "manifests_total": arch["manifests_total"],
            "files_verified": arch["total_files_verified"],
            "all_intact": arch["all_intact"],
        },
        "decision_matrix": decision_matrix,
        "gates": gates_cards,
        "bio_validation": {
            "tier_counts": w6a_aud["tier_counts"],
            "headlines": w6a_sum["headlines"],
            "kit_counts": {
                "n_sgrna_oligos": w6a_kit["sgrna_kit"]["n_oligos_total"],
                "n_sgrna_targets": w6a_kit["sgrna_kit"]["n_target_genes"],
                "n_qpcr_pairs": w6a_kit["rt_qpcr_kit"]["n_primer_pairs"],
                "n_qpcr_junction": w6a_kit["rt_qpcr_kit"]["n_exon_junction_spanning"],
                "n_qpcr_single_exon": w6a_kit["rt_qpcr_kit"]["n_single_exon_dnase_flagged"],
            },
            "dark_entries": dark_entries,
            "sgrna_rows": [
                {
                    "sgrna_id": r["sgrna_id"],
                    "gene": r["gene"],
                    "protocol_arm": r["protocol_arm"],
                    "role": r["role"],
                    "grch38_coord": r["grch38_coord"],
                    "tss_offset_bp": r["tss_offset_bp"],
                    "pam": r["pam"],
                    "protospacer": r["protospacer_20nt_5to3"],
                    "gc_pct": r["gc_pct"],
                    "top_oligo": r["top_oligo_pcrispria_v2_5to3"],
                }
                for r in sgrna_rows
            ],
            "qpcr_rows": [
                {
                    "gene": r["gene"],
                    "assay_group": r["assay_group"],
                    "fwd": r["fwd_primer_5to3"],
                    "fwd_tm": r["fwd_tm_c"],
                    "rev": r["rev_primer_5to3"],
                    "rev_tm": r["rev_tm_c"],
                    "amplicon_bp": r["amplicon_bp"],
                    "junction_mode": r["junction_span_mode"],
                    "dnase_flag": r["single_exon_dnase_required"],
                }
                for r in qpcr_rows
            ],
        },
        "search_cot": {
            "verdict": w6b_sum["verdict"],
            "headlines": w6b_sum["headlines"],
            "pareto_by_tau": pareto_by_tau,
            "iso_compute": iso_rows,
            "showcase_pools": p3.get("showcase_optima_pools", []),
        },
        "periodic_and_ode": {
            "elements": elements_catalog,
            "rk4_policies": rk4_rows,
            "lodo": {
                "k0": round(float(cl_sim["lodo_platonic_transfer"]["mean_lodo_zero_shot_stab_rate"]) * 100.0, 1),
                "k8": round(float(cl_sim["lodo_platonic_transfer"]["mean_k8_few_shot_stab_rate"]) * 100.0, 1),
                "k16": round(float(cl_sim["lodo_platonic_transfer"]["mean_k16_few_shot_stab_rate"]) * 100.0, 1),
                "k60": round(float(cl_sim["lodo_platonic_transfer"]["mean_k60_full_local_stab_rate"]) * 100.0, 1),
            },
            "ode_triad": w5_triad["headlines"],
        },
    }


STYLES_CSS = """/* Neural MRI v6.0 Static Observatory — Light Scholarly Okabe-Ito Palette (Zero External CDNs) */
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-alt: #f1f5f9;
  --ink: #0f172a;
  --muted: #475569;
  --border: #cbd5e1;
  --blue: #0072B2;
  --navy: #004C78;
  --teal: #009E73;
  --vermilion: #D55E00;
  --orange: #E69F00;
  --purple: #CC79A7;
  --sky: #56B4E9;
  --radius: 10px;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.07);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.55;
  font-size: 14.5px;
}
code, pre {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.site-header {
  background: linear-gradient(135deg, #0b2545 0%, #004c78 65%, #0f766e 100%);
  color: #ffffff;
  padding: 24px 20px 16px;
  border-bottom: 3px solid var(--orange);
}
.wrap {
  max-width: 1240px;
  margin: 0 auto;
  padding: 0 18px;
}
.hero-top {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
}
.hero-title h1 {
  margin: 0 0 6px;
  font-size: 1.55rem;
  letter-spacing: -0.015em;
}
.hero-title p {
  margin: 0;
  color: #dbeafe;
  max-width: 780px;
  font-size: 0.94rem;
}
.badges {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.28);
  color: #ffffff;
  text-decoration: none;
}
.badge.ok {
  background: rgba(0, 158, 115, 0.28);
  border-color: #34d399;
}
.tabs-bar {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 20;
  box-shadow: var(--shadow);
}
.tabs-nav {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 8px 0;
}
.tab-btn {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted);
  font-weight: 600;
  font-size: 0.87rem;
  padding: 8px 14px;
  border-radius: 8px;
  cursor: pointer;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}
.tab-btn:hover {
  background: var(--surface-alt);
  color: var(--ink);
}
.tab-btn.active {
  background: #e0f2fe;
  color: var(--navy);
  border-color: #7dd3fc;
}
main {
  padding: 22px 0 46px;
}
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow);
  margin-bottom: 16px;
}
.card h2 {
  margin: 0 0 10px;
  font-size: 1.12rem;
  color: var(--navy);
}
.card h3 {
  margin: 0 0 8px;
  font-size: 0.98rem;
  color: var(--ink);
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 10px;
  margin-bottom: 16px;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 4px solid var(--blue);
  border-radius: 8px;
  padding: 10px 12px;
}
.kpi.teal { border-left-color: var(--teal); }
.kpi.vermilion { border-left-color: var(--vermilion); }
.kpi.orange { border-left-color: var(--orange); }
.kpi .val { font-size: 1.25rem; font-weight: 700; color: var(--ink); }
.kpi .lbl { font-size: 0.77rem; color: var(--muted); }
.btn-row { display: flex; flex-wrap: wrap; gap: 10px; margin: 10px 0 6px; }
.btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 14px;
  border-radius: 8px;
  font-weight: 600;
  font-size: 0.85rem;
  text-decoration: none;
  border: 1px solid var(--blue);
  background: var(--blue);
  color: #ffffff;
  cursor: pointer;
}
.btn.secondary {
  background: var(--surface);
  color: var(--navy);
  border-color: var(--border);
}
.btn.secondary:hover { background: var(--surface-alt); }
.btn:hover { opacity: 0.92; }
pre.code-box {
  background: #0f172a;
  color: #e2e8f0;
  padding: 12px 14px;
  border-radius: 8px;
  overflow-x: auto;
  font-size: 0.82rem;
  margin: 8px 0 0;
  position: relative;
}
.copy-btn {
  float: right;
  font-size: 0.75rem;
  padding: 3px 9px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--navy);
  cursor: pointer;
}
.copy-btn:hover { background: #e0f2fe; }
table.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
}
table.data-table th, table.data-table td {
  padding: 7px 9px;
  border-bottom: 1px solid #e2e8f0;
  text-align: left;
  vertical-align: top;
}
table.data-table th {
  background: var(--surface-alt);
  color: var(--navy);
  font-weight: 700;
  position: sticky;
  top: 0;
}
.table-scroll {
  overflow-x: auto;
  max-height: 460px;
  overflow-y: auto;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
}
.controls-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  margin-bottom: 10px;
}
input[type="search"], select {
  padding: 7px 10px;
  border: 1px solid var(--border);
  border-radius: 7px;
  font-size: 0.85rem;
  background: #ffffff;
  color: var(--ink);
}
.pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.73rem;
  font-weight: 700;
  white-space: nowrap;
}
.pill.t1 { background: #dcfce7; color: #166534; }
.pill.t2 { background: #dbeafe; color: #1e40af; }
.pill.t3 { background: #ffedd5; color: #9a3412; }
.pill.t4 { background: #f1f5f9; color: #475569; }
.pill.ok { background: #dcfce7; color: #166534; }
.pill.bad { background: #fee2e2; color: #991b1b; }
.fig-frame {
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px;
  text-align: center;
}
.fig-frame img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
}
.fig-caption {
  font-size: 0.8rem;
  color: var(--muted);
  margin-top: 6px;
  text-align: left;
}
.gate-card {
  border-left: 4px solid var(--vermilion);
}
.gate-compare {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  margin: 8px 0;
}
.gate-box {
  padding: 9px 11px;
  border-radius: 7px;
  font-size: 0.82rem;
}
.gate-box.naive { background: #fff7ed; border: 1px solid #fed7aa; }
.gate-box.cond { background: #ecfdf5; border: 1px solid #a7f3d0; }
.snippet-cell {
  max-width: 380px;
  font-size: 0.78rem;
  color: #334155;
}
footer {
  border-top: 1px solid var(--border);
  background: var(--surface);
  padding: 18px 0;
  color: var(--muted);
  font-size: 0.82rem;
}
@media (max-width: 720px) {
  .gate-compare { grid-template-columns: 1fr; }
}
"""

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Neural MRI v6.0 — Interactive Platonic Geometry &amp; CellGemma Observatory</title>
  <link rel="stylesheet" href="./assets/styles.css" />
</head>
<body>
  <header class="site-header">
    <div class="wrap">
      <div class="hero-top">
        <div class="hero-title">
          <h1>Neural MRI v6.0 — Platonic Geometry &amp; CellGemma Observatory</h1>
          <p>Zero-backend interactive science portal by <strong>Stephen Casella</strong> spanning frozen <code>Qwen3-4B</code> (L20), <code>Granite-3.1-2B</code> (L22), and Google DeepMind <code>CellGemma-E4B</code> (42 layers, 19,881 HGNC genes).</p>
        </div>
        <div class="badges">
          <span class="badge ok" id="archive-badge">19/19 SHA-256 Archives Intact (1,082 Files)</span>
          <a class="badge" href="https://doi.org/10.5281/zenodo.24849287" target="_blank" rel="noopener">ML Preprint DOI: 10.5281/zenodo.24849287</a>
          <a class="badge" href="https://doi.org/10.5281/zenodo.24849374" target="_blank" rel="noopener">CellGemma DOI: 10.5281/zenodo.24849374</a>
          <a class="badge" href="https://github.com/scasella/neural-mri" target="_blank" rel="noopener">GitHub Repository</a>
          <span class="badge">Zero-PyTorch SDK: platonic_mri v6.0</span>
        </div>
      </div>
    </div>
  </header>

  <nav class="tabs-bar" aria-label="Observatory Sections">
    <div class="wrap tabs-nav" role="tablist">
      <button class="tab-btn active" data-tab="overview" role="tab" aria-selected="true">1. Overview &amp; Papers</button>
      <button class="tab-btn" data-tab="gates" role="tab" aria-selected="false">2. 5 Conditional-Null Gates</button>
      <button class="tab-btn" data-tab="cellgemma" role="tab" aria-selected="false">3. CellGemma, Dark Proteome &amp; Bench Kit</button>
      <button class="tab-btn" data-tab="search-cot" role="tab" aria-selected="false">4. Exterior Bivectors &amp; Search CoT</button>
      <button class="tab-btn" data-tab="periodic" role="tab" aria-selected="false">5. Periodic Table (E01-E12) &amp; RK4 ODEs</button>
    </div>
  </nav>

  <main class="wrap">
    <!-- TAB 1: OVERVIEW & COMPILATION MATRIX -->
    <section id="tab-overview" class="tab-panel active">
      <div class="kpi-strip">
        <div class="kpi teal"><div class="val">19 / 19</div><div class="lbl">Immutable SHA-256 Manifests (1,082 files)</div></div>
        <div class="kpi"><div class="val">158-163 &mu;s</div><div class="lbl">Zero-AI Pure-Stdlib AST &amp; SWE Rules</div></div>
        <div class="kpi orange"><div class="val">56.48&times;</div><div class="lbl">CellGemma L23&rarr;L24 PLE Crystal Jump</div></div>
        <div class="kpi teal"><div class="val">72.2%</div><div class="lbl">Same-Gen Search CoT &tau;=0.50 (Both-Comp.)</div></div>
        <div class="kpi vermilion"><div class="val">93.3%</div><div class="lbl">LEACE+M_ctx RK4 Control (vs 60% Ising)</div></div>
      </div>

      <div class="card">
        <h2>Publication Suite — One-Click PDF Downloads</h2>
        <p style="margin:0 0 8px;color:var(--muted);">Every figure and metric across all three manuscripts is programmatically verified against locked JSON artifacts with 0 hardcoded drift.</p>
        <div class="btn-row">
          <a class="btn" href="./papers/ml_geometry_main.pdf" target="_blank">Download ML / Geometry Paper (PDF)</a>
          <a class="btn secondary" href="https://doi.org/10.5281/zenodo.24849287" target="_blank" rel="noopener">Zenodo Record (ML)</a>
          <a class="btn" href="./papers/cellgemma_mri_main.pdf" target="_blank">Download CompBio CellGemma Paper (PDF)</a>
          <a class="btn secondary" href="https://doi.org/10.5281/zenodo.24849374" target="_blank" rel="noopener">Zenodo Record (CompBio)</a>
          <a class="btn secondary" href="./papers/main.pdf" target="_blank">Download 47p Archival Monograph (PDF)</a>
        </div>
      </div>

      <div class="card">
        <h2>Substrate-Dependent Compilation Decision Matrix</h2>
        <div class="table-scroll">
          <table class="data-table" id="decision-matrix-table">
            <thead><tr><th>Substrate &amp; Regime</th><th>Recommended Pipeline</th><th>Runtime Footprint</th><th>Verified Outcome &amp; Specificity</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>Standalone Zero-PyTorch <code>platonic_mri</code> Quickstart</h2>
          <button class="copy-btn" data-copy="quickstart-code">Copy</button>
          <p style="margin:0 0 6px;color:var(--muted);">Core package installs with only <code>numpy</code>, <code>scipy</code>, <code>scikit-learn</code>, and <code>pyyaml</code> (zero PyTorch).</p>
          <pre class="code-box" id="quickstart-code">pip install neural-mri   # zero-PyTorch core (platonic_mri + 5 gates)
python -m platonic_mri selftest

# Call LEACE, swap-invariant CCA, and all 5 conditional-null gates:
import platonic_mri
from platonic_mri import gates

le = platonic_mri.leace_erase(X_train, C_confounds)
g1 = gates.audit_gate1_topk_clifford_torus(Z_4d, k_active=4, n_total_blocks=128)
g4 = gates.audit_gate4_trans_chromosomal_gls(X_chronos, chroms)
g5 = gates.audit_gate5_brownian_bivector_scaling(paths)</pre>
        </div>
        <div class="card">
          <h2>Overview Figure: Depth Emergence &amp; Compilation Substrates</h2>
          <div class="fig-frame">
            <img src="./figures/fig1_depth_and_substrates.svg" alt="Depth emergence and compilation taxonomy" />
            <div class="fig-caption"><strong>Fig. 1.</strong> Mid-network epistemic peak (L20) vs. somatotopy (L33) and substrate-dependent compilation taxonomy across Regimes I--III.</div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: 5 CONDITIONAL-NULL AUDIT GATES -->
    <section id="tab-gates" class="tab-panel">
      <div class="card">
        <h2>Five Mandatory Conditional-Null Statistical Falsification Gates</h2>
        <p style="margin:0;color:var(--muted);">Each gate exposes a major false-discovery trap in geometric interpretability or functional genomics and ships as an executable function in <code>platonic_mri.gates</code>.</p>
      </div>
      <div id="gates-container"></div>
    </section>

    <!-- TAB 3: CELLGEMMA, DARK PROTEOME V2 & BENCH KIT -->
    <section id="tab-cellgemma" class="tab-panel">
      <div class="card">
        <h2>CellGemma-E4B Figures: 42-Layer Phase Diagram, 16-Pathway Dark v2 &amp; Wave 6A Validation</h2>
        <div class="controls-row">
          <label for="bio-fig-select"><strong>Select Figure:</strong></label>
          <select id="bio-fig-select">
            <option value="./figures/fig8_cellgemma_42layer_and_dark_genes.svg">Fig. 8 — 42-Layer PLE Crystal, MHA W_VO Flip &amp; Top-K Clifford Null</option>
            <option value="./figures/fig10_wild_cot_triad_and_dark_v2.svg">Fig. 10 — 16-Pathway Dark-Proteome v2 &amp; Signed ODE Triad</option>
            <option value="./figures/fig11_orthogonal_crispr_and_bench_kit.svg">Fig. 11 — Wave 6A DepMap/HPA/STRING Validation, Gate #4 &amp; GRCh38 Kit</option>
            <option value="./figures/fig5_empirical_detexted_ablation.svg">Fig. 5 — Strictly De-Texted Empirical Attribution (DepMap/GEO/HPA)</option>
          </select>
        </div>
        <div class="fig-frame">
          <img id="bio-fig-img" src="./figures/fig8_cellgemma_42layer_and_dark_genes.svg" alt="CellGemma publication figure" />
        </div>
      </div>

      <div class="card">
        <h2>Prospective Orthogonal Audit of All 20 Frozen Dark-Proteome v2 Leads (DepMap 24Q4, HPA, STRING v12)</h2>
        <div class="controls-row">
          <input type="search" id="dark-search" placeholder="Search gene, pathway, chr, IF, PPI..." />
          <select id="dark-tier-filter">
            <option value="ALL">All Tiers (20 genes)</option>
            <option value="TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED">Tier 1: Genetic / Physical Confirmed (3)</option>
            <option value="TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION">Tier 2: Lineage / Extrinsic Co-Expression (6)</option>
            <option value="TIER_3_DIVERGENT_MODALITY_RESOLVED">Tier 3: Divergent Modality Resolved (5)</option>
            <option value="TIER_4_ORTHOGONAL_CLEAN_NULL">Tier 4: Orthogonal Clean Null (6)</option>
          </select>
          <span id="dark-count" style="color:var(--muted);font-size:0.83rem;"></span>
        </div>
        <div class="table-scroll">
          <table class="data-table" id="dark-table">
            <thead>
              <tr>
                <th>Gene</th><th>Chr</th><th>Frozen v2 Call</th><th>Cohort</th>
                <th>CellGemma z</th><th>Trans-Chronos z (Top-1)</th><th>DepMap Expr z</th>
                <th>HPA scRNA z (Top CT)</th><th>HPA IF / STRING PPI</th><th>Orthogonal Tier</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>Turnkey Ensembl GRCh38 Wet-Lab Reagent &amp; Plate Kit (CRO CSV Downloads)</h2>
        <div class="btn-row">
          <a class="btn" href="./bench_kit/protocol2_crispri_sgrna_oligos.csv" download>Download 38 dCas9-KRAB sgRNAs (CSV)</a>
          <a class="btn" href="./bench_kit/protocols_1_2_rt_qpcr_primers.csv" download>Download 34 RT-qPCR Primer Pairs (CSV)</a>
          <a class="btn secondary" href="./bench_kit/protocol1_gpnmb_flow_96well_map.csv" download>Protocol 1 96-Well Map (CSV)</a>
          <a class="btn secondary" href="./bench_kit/protocol2a_seahorse_xfe96_map.csv" download>Protocol 2A Seahorse Map (CSV)</a>
          <a class="btn secondary" href="./bench_kit/protocol2b_lysotracker_96well_map.csv" download>Protocol 2B LysoTracker Map (CSV)</a>
        </div>
        <div class="controls-row" style="margin-top:12px;">
          <select id="kit-table-select">
            <option value="sgrna">38 GRCh38 dCas9-KRAB CRISPRi sgRNA Oligos</option>
            <option value="qpcr">34 GRCh38 Exon-Junction RT-qPCR Primer Pairs</option>
          </select>
          <input type="search" id="kit-search" placeholder="Filter reagent by gene, arm, sequence..." />
          <span id="kit-count" style="color:var(--muted);font-size:0.83rem;"></span>
        </div>
        <div class="table-scroll">
          <table class="data-table" id="kit-table"><thead></thead><tbody></tbody></table>
        </div>
      </div>
    </section>

    <!-- TAB 4: EXTERIOR BIVECTORS & 100% WITHIN-MODEL SEARCH COT -->
    <section id="tab-search-cot" class="tab-panel">
      <div class="grid-2">
        <div class="card">
          <h2>Fig. 12 — Wave 6B Within-Model Search CoT &amp; Early-Abort Control</h2>
          <div class="fig-frame">
            <img src="./figures/fig12_within_model_search_and_abort_control.svg" alt="Wave 6B search CoT and early-abort control" />
          </div>
        </div>
        <div class="card">
          <h2>Fig. 7 — Wave 4 CMV 28-Plane Bivectors &amp; CoT Loop-Closure</h2>
          <div class="fig-frame">
            <img src="./figures/fig7_bivector_reasoning.svg" alt="Wave 4 CMV exterior bivectors" />
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Causal Online Prefix Early-Abort Pareto Across Horizon &tau; (33 Unseen OPTIMA Pools)</h2>
        <div class="controls-row">
          <label for="tau-select"><strong>Prefix Horizon &tau;:</strong></label>
          <select id="tau-select">
            <option value="tau_025">&tau; = 0.25 (Early 25% prefix)</option>
            <option value="tau_050" selected>&tau; = 0.50 (Mid-Search 50% prefix — Optimal)</option>
            <option value="tau_075">&tau; = 0.75 (Late 75% prefix)</option>
            <option value="tau_100">&tau; = 1.00 (Full completed trace)</option>
          </select>
        </div>
        <div class="table-scroll">
          <table class="data-table" id="pareto-table">
            <thead><tr><th>Causal Online Policy</th><th>Assay 3A Top-1 Solve</th><th>Survivor Majority</th><th>Within-Pool AUROC</th><th>Tokens Saved</th><th>Assay 3B Iso-Compute (2&times;)</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>Unseen OPTIMA Multi-Rollout Pool Inspector (Real Qwen3 &amp; Granite Search Prefixes)</h2>
        <div class="controls-row">
          <label for="pool-select"><strong>Select OPTIMA Pool:</strong></label>
          <select id="pool-select"></select>
          <span id="pool-meta" style="color:var(--muted);font-size:0.83rem;"></span>
        </div>
        <div class="table-scroll">
          <table class="data-table" id="pool-table">
            <thead><tr><th>Trace ID</th><th>Outcome</th><th>Ans</th><th>Steps (Prefix &tau;=0.50)</th><th>Tokens (Prefix)</th><th>P5 Bivector</th><th>P2 Conf.</th><th>Opening Search Prefix Snippet</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 5: PERIODIC TABLE (E01-E12), WILD POSTMORTEMS & CLOSED-LOOP RK4 -->
    <section id="tab-periodic" class="tab-panel">
      <div class="card">
        <h2>System-Mechanics, Post-Cutoff Wild Postmortems &amp; Closed-Loop Figures</h2>
        <div class="controls-row">
          <label for="pt-fig-select"><strong>Select Figure:</strong></label>
          <select id="pt-fig-select">
            <option value="./figures/fig3_periodic_table_and_counter_torque.svg">Fig. 3 — Periodic Table (E01-E08) &amp; v1.1 Varnish-Free Bilinear Counter-Torque</option>
            <option value="./figures/fig9_multiset_elements_09_12.svg">Fig. 9 — 3-Species Post-Cutoff Elements (E09-E12) &amp; Entropy Gate</option>
            <option value="./figures/fig6_closed_loop_counter_torque.svg">Fig. 6 — 240-Episode Nonlinear RK4 Counter-Torque Tournament</option>
            <option value="./figures/fig_wild_postmortems.svg">Wild Postmortems — N=280 Temporal Anti-Memorization &amp; Wild Isotopes</option>
            <option value="./figures/fig2_cross_species_transfer.svg">Fig. 2 — Study 4 Zero-Shot Cross-Species Platonic Transfer</option>
          </select>
        </div>
        <div class="fig-frame">
          <img id="pt-fig-img" src="./figures/fig3_periodic_table_and_counter_torque.svg" alt="Periodic table figure" />
        </div>
      </div>

      <div class="card">
        <h2>12-Element System-Mechanics Catalog (E01-E08 Meadows Quotient + E09-E12 3-Species Post-Cutoff)</h2>
        <div class="controls-row">
          <input type="search" id="el-search" placeholder="Search element E01-E12, archetype, pole..." />
          <span id="el-count" style="color:var(--muted);font-size:0.83rem;"></span>
        </div>
        <div class="table-scroll">
          <table class="data-table" id="elements-table">
            <thead><tr><th>Code</th><th>Element / Axis</th><th>Family</th><th>Status</th><th>Cross-Species Metrics</th><th>Mechanistic Summary / Poles</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>240-Episode Coupled 16D RK4 Tournament (Pooled Unseen N=60)</h2>
          <table class="data-table" id="rk4-table">
            <thead><tr><th>Observable-Only Policy</th><th>Top-1 Stab.</th><th>Backfire</th><th>AUROC</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
        <div class="card">
          <h2>Signed 3-Regime ODE Triad (3,600 Action Pairs) &amp; LODO Budget</h2>
          <div id="ode-triad-summary"></div>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <div class="wrap">
      Neural MRI <code>v6.0</code> Static Observatory &middot; Stephen Casella &middot; MIT License &middot;
      Regenerate locally via <code>.venv/bin/python scripts/export_static_observatory.py</code> &middot;
      Serve offline via <code>python3 -m http.server -d docs 8080</code>.
    </div>
  </footer>

  <script src="./data/observatory_bundle.js"></script>
  <script src="./assets/app.js"></script>
</body>
</html>
"""

APP_JS = """(function () {
  "use strict";

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtZ(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "n/a";
    const n = Number(v);
    return (n >= 0 ? "+" : "") + n.toFixed(2);
  }

  function tierPill(tier) {
    if (tier.startsWith("TIER_1")) return '<span class="pill t1">Tier 1 Confirmed</span>';
    if (tier.startsWith("TIER_2")) return '<span class="pill t2">Tier 2 Co-Expr</span>';
    if (tier.startsWith("TIER_3")) return '<span class="pill t3">Tier 3 Divergent</span>';
    return '<span class="pill t4">Tier 4 Clean Null</span>';
  }

  function initTabs() {
    const btns = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");
    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        btns.forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        panels.forEach((p) => p.classList.toggle("active", p.id === "tab-" + target));
      });
    });
  }

  function initCopyButtons() {
    document.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".copy-btn");
      if (!btn) return;
      const id = btn.getAttribute("data-copy");
      const el = document.getElementById(id);
      if (!el) return;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(el.textContent || "").then(() => {
          const old = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => (btn.textContent = old), 1200);
        });
      }
    });
  }

  function renderAll(bundle) {
    // Archive badge
    const m = bundle.meta;
    const badge = document.getElementById("archive-badge");
    if (badge) {
      badge.textContent = `${m.manifests_verified}/${m.manifests_total} SHA-256 Archives Intact (${m.files_verified.toLocaleString()} Files)`;
    }

    // Tab 1: Decision Matrix
    const dmBody = document.querySelector("#decision-matrix-table tbody");
    dmBody.innerHTML = bundle.decision_matrix
      .map(
        (r) =>
          `<tr><td><strong>${esc(r.regime)}</strong></td><td>${esc(r.pipeline)}</td><td><code>${esc(r.footprint)}</code></td><td>${esc(r.outcome)}</td></tr>`
      )
      .join("");

    // Tab 2: 5 Conditional-Null Gates
    const gWrap = document.getElementById("gates-container");
    gWrap.innerHTML = bundle.gates
      .map((g, i) => {
        const cid = `gate-code-${i}`;
        return `
        <div class="card gate-card">
          <h3>${esc(g.id)}: ${esc(g.title)}</h3>
          <div class="gate-compare">
            <div class="gate-box naive"><strong>Naive Trap:</strong> ${esc(g.naive)}</div>
            <div class="gate-box cond"><strong>Exact Conditional Null:</strong> ${esc(g.conditional)}</div>
          </div>
          <p style="margin:6px 0 6px;font-size:0.86rem;"><strong>Remedy:</strong> ${esc(g.remedy)}</p>
          <button class="copy-btn" data-copy="${cid}">Copy Python</button>
          <pre class="code-box" id="${cid}">${esc(g.snippet)}</pre>
        </div>`;
      })
      .join("");

    // Tab 3: Bio figures + 20-gene Dark Proteome table + GRCh38 Bench Kit tables
    const bioFigSel = document.getElementById("bio-fig-select");
    const bioFigImg = document.getElementById("bio-fig-img");
    bioFigSel.addEventListener("change", () => {
      bioFigImg.src = bioFigSel.value;
    });

    const darkEntries = bundle.bio_validation.dark_entries;
    const darkSearch = document.getElementById("dark-search");
    const darkTier = document.getElementById("dark-tier-filter");
    const darkBody = document.querySelector("#dark-table tbody");
    const darkCount = document.getElementById("dark-count");

    function renderDark() {
      const q = (darkSearch.value || "").trim().toLowerCase();
      const tf = darkTier.value;
      const rows = darkEntries.filter((e) => {
        if (tf !== "ALL" && e.tier !== tf) return false;
        if (!q) return true;
        const hay = `${e.gene} ${e.chr_arm} ${e.nominated_pathway} ${e.resolved_pathway} ${e.hpa_if_main} ${e.hpa_top_cell_type} ${e.string_top_partners} ${e.tier}`.toLowerCase();
        return hay.includes(q);
      });
      darkCount.textContent = `Showing ${rows.length} of ${darkEntries.length} frozen hypotheses`;
      darkBody.innerHTML = rows
        .map((e) => {
          const cr = e.chronos_measured
            ? `${fmtZ(e.chronos_nom_z)} (${esc(e.chronos_top1_pathway)} ${fmtZ(e.chronos_top1_z)})`
            : "Unmeasured";
          const ifPpi = `IF: ${esc(e.hpa_if_main)}; PPI&ge;400: ${e.string_ge400}${e.string_div_pw ? " (div: " + esc(e.string_div_pw) + ")" : ""}`;
          return `<tr>
            <td><strong><code>${esc(e.gene)}</code></strong></td>
            <td><code>${esc(e.chr_arm)}</code></td>
            <td><code>${esc(e.nominated_pathway)}</code></td>
            <td>${esc(e.cohort)}</td>
            <td>${fmtZ(e.cellgemma_geomean_z)}</td>
            <td>${cr}</td>
            <td>${fmtZ(e.expr_nom_z)}</td>
            <td>${fmtZ(e.hpa_sc_nom_z)} <span style="color:var(--muted);">(${esc(e.hpa_top_cell_type)})</span></td>
            <td>${ifPpi}</td>
            <td>${tierPill(e.tier)}</td>
          </tr>`;
        })
        .join("");
    }
    darkSearch.addEventListener("input", renderDark);
    darkTier.addEventListener("change", renderDark);
    renderDark();

    // Bench kit switcher
    const kitSel = document.getElementById("kit-table-select");
    const kitSearch = document.getElementById("kit-search");
    const kitHead = document.querySelector("#kit-table thead");
    const kitBody = document.querySelector("#kit-table tbody");
    const kitCount = document.getElementById("kit-count");

    function renderKit() {
      const mode = kitSel.value;
      const q = (kitSearch.value || "").trim().toLowerCase();
      if (mode === "sgrna") {
        const src = bundle.bio_validation.sgrna_rows;
        const rows = src.filter((r) => !q || JSON.stringify(r).toLowerCase().includes(q));
        kitCount.textContent = `${rows.length} / ${src.length} CRISPRi sgRNA oligos`;
        kitHead.innerHTML = "<tr><th>sgRNA ID</th><th>Gene</th><th>Arm</th><th>Role</th><th>GRCh38 Coord</th><th>TSS Off</th><th>PAM</th><th>20-nt Protospacer (5'-3')</th><th>GC%</th></tr>";
        kitBody.innerHTML = rows
          .map(
            (r) =>
              `<tr><td><code>${esc(r.sgrna_id)}</code></td><td><strong>${esc(r.gene)}</strong></td><td>${esc(r.protocol_arm)}</td><td>${esc(r.role)}</td><td><code>${esc(r.grch38_coord)}</code></td><td>${esc(r.tss_offset_bp)}</td><td><code>${esc(r.pam)}</code></td><td><code>${esc(r.protospacer)}</code></td><td>${esc(r.gc_pct)}</td></tr>`
          )
          .join("");
      } else {
        const src = bundle.bio_validation.qpcr_rows;
        const rows = src.filter((r) => !q || JSON.stringify(r).toLowerCase().includes(q));
        kitCount.textContent = `${rows.length} / ${src.length} RT-qPCR primer pairs`;
        kitHead.innerHTML = "<tr><th>Gene</th><th>Assay Group</th><th>Forward Primer (5'-3')</th><th>Tm (&deg;C)</th><th>Reverse Primer (5'-3')</th><th>Tm (&deg;C)</th><th>Amp (bp)</th><th>Junction Mode</th></tr>";
        kitBody.innerHTML = rows
          .map(
            (r) =>
              `<tr><td><strong>${esc(r.gene)}</strong></td><td>${esc(r.assay_group)}</td><td><code>${esc(r.fwd)}</code></td><td>${esc(r.fwd_tm)}</td><td><code>${esc(r.rev)}</code></td><td>${esc(r.rev_tm)}</td><td>${esc(r.amplicon_bp)}</td><td>${esc(r.junction_mode)}</td></tr>`
          )
          .join("");
      }
    }
    kitSel.addEventListener("change", renderKit);
    kitSearch.addEventListener("input", renderKit);
    renderKit();

    // Tab 4: Wave 6B Pareto & Showcase OPTIMA Pools
    const tauSel = document.getElementById("tau-select");
    const paretoBody = document.querySelector("#pareto-table tbody");
    const isoLookup = {};
    (bundle.search_cot.iso_compute || []).forEach((x) => {
      isoLookup[x.policy] = x.iso_solve_pct;
    });

    function renderPareto() {
      const tk = tauSel.value;
      const pmap = bundle.search_cot.pareto_by_tau[tk] || {};
      paretoBody.innerHTML = Object.keys(pmap)
        .map((pol) => {
          const d = pmap[pol];
          const iso = tk === "tau_050" && isoLookup[pol] !== undefined ? `${isoLookup[pol].toFixed(1)}%` : "—";
          const hi = pol === "P5_Platonic_Bivector_Kink_Guard" ? ' style="background:#f0fdf4;font-weight:700;"' : "";
          return `<tr${hi}><td><code>${esc(pol)}</code></td><td>${d.top1_pct.toFixed(1)}%</td><td>${d.maj_pct.toFixed(1)}%</td><td>${d.auroc.toFixed(4)}</td><td>${d.saved_pct.toFixed(2)}%</td><td>${iso}</td></tr>`;
        })
        .join("");
    }
    tauSel.addEventListener("change", renderPareto);
    renderPareto();

    const pools = bundle.search_cot.showcase_pools || [];
    const poolSel = document.getElementById("pool-select");
    const poolMeta = document.getElementById("pool-meta");
    const poolBody = document.querySelector("#pool-table tbody");
    poolSel.innerHTML = pools
      .map(
        (p, idx) =>
          `<option value="${idx}">${esc(p.problem_id)} [${esc(p.generator_model)}] — ${esc(p.domain)} (${p.n_correct}/${p.k_pool} correct)</option>`
      )
      .join("");

    function renderPool() {
      const p = pools[Number(poolSel.value) || 0];
      if (!p) return;
      poolMeta.textContent = `Domain: ${p.domain} | Generator: ${p.generator_model} | Expected: ${p.expected_answer} | ${p.n_correct}/${p.k_pool} correct`;
      const sorted = [...(p.rollouts || [])].sort((a, b) => Number(b.p5_score_tau50) - Number(a.p5_score_tau50));
      poolBody.innerHTML = sorted
        .map(
          (r) => `<tr>
            <td><code>${esc(r.trace_id)}</code></td>
            <td>${r.is_correct ? '<span class="pill ok">CORRECT</span>' : '<span class="pill bad">WRONG</span>'}</td>
            <td><code>${esc(r.extracted_answer)}</code></td>
            <td>${r.n_steps} (m=${r.prefix_steps_tau50})</td>
            <td>${r.n_gen_tokens} (${r.prefix_tokens_tau50})</td>
            <td><strong>${fmtZ(r.p5_score_tau50)}</strong></td>
            <td>${fmtZ(r.p2_conf_tau50)}</td>
            <td class="snippet-cell">${esc(r.opening_snippet)}</td>
          </tr>`
        )
        .join("");
    }
    poolSel.addEventListener("change", renderPool);
    renderPool();

    // Tab 5: Periodic Table E01-E12 & RK4
    const ptFigSel = document.getElementById("pt-fig-select");
    const ptFigImg = document.getElementById("pt-fig-img");
    ptFigSel.addEventListener("change", () => {
      ptFigImg.src = ptFigSel.value;
    });

    const elements = bundle.periodic_and_ode.elements;
    const elSearch = document.getElementById("el-search");
    const elBody = document.querySelector("#elements-table tbody");
    const elCount = document.getElementById("el-count");

    function renderElements() {
      const q = (elSearch.value || "").trim().toLowerCase();
      const rows = elements.filter((e) => !q || JSON.stringify(e).toLowerCase().includes(q));
      elCount.textContent = `Showing ${rows.length} of ${elements.length} elements`;
      elBody.innerHTML = rows
        .map((e) => {
          const stPill =
            e.status === "PROMOTED_3_SPECIES"
              ? '<span class="pill t1">3-Species Promoted</span>'
              : e.status === "CANONICAL_E01_E08"
              ? '<span class="pill t2">Canonical E01-E08</span>'
              : '<span class="pill t3">Generalist 2-Sp.</span>';
          return `<tr>
            <td><strong><code>${esc(e.code)}</code></strong></td>
            <td><strong>${esc(e.name)}</strong></td>
            <td>${esc(e.family)}</td>
            <td>${stPill}</td>
            <td><code>${esc(e.metric_label)}</code></td>
            <td>${esc(e.summary)}</td>
          </tr>`;
        })
        .join("");
    }
    elSearch.addEventListener("input", renderElements);
    renderElements();

    const rk4Body = document.querySelector("#rk4-table tbody");
    rk4Body.innerHTML = bundle.periodic_and_ode.rk4_policies
      .map((r) => {
        const hi = r.policy.startsWith("P5") ? ' style="background:#f0fdf4;font-weight:700;"' : "";
        return `<tr${hi}><td>${esc(r.policy)}</td><td>${r.stab_pct.toFixed(1)}%</td><td>${r.backfire_pct.toFixed(1)}%</td><td>${r.auroc.toFixed(4)}</td></tr>`;
      })
      .join("");

    const tr = bundle.periodic_and_ode.ode_triad;
    const ld = bundle.periodic_and_ode.lodo;
    document.getElementById("ode-triad-summary").innerHTML = `
      <table class="data-table">
        <thead><tr><th>ODE Domain</th><th>r(h, r_&Delta;)</th><th>Recency</th><th>Primacy</th><th>Interact.</th><th>Regime</th></tr></thead>
        <tbody>
          <tr><td><code>bio_ode</code></td><td>${fmtZ(tr.bio_ode_r)}</td><td><strong>${tr.bio_ode_recency_pct.toFixed(2)}%</strong></td><td>${tr.bio_ode_primacy_pct.toFixed(2)}%</td><td>${tr.bio_ode_interaction_pct.toFixed(2)}%</td><td>Overdamped Recency</td></tr>
          <tr><td><code>service_sim</code></td><td>${fmtZ(tr.service_sim_r)}</td><td>${tr.service_sim_recency_pct.toFixed(2)}%</td><td>${tr.service_sim_primacy_pct.toFixed(2)}%</td><td><strong>${tr.service_sim_interaction_pct.toFixed(2)}%</strong></td><td>Queue Hysteresis</td></tr>
          <tr><td><code>grid_ode</code></td><td><strong>${fmtZ(tr.grid_ode_r)}</strong></td><td><strong>${tr.grid_ode_recency_pct.toFixed(2)}%</strong></td><td><strong>${tr.grid_ode_primacy_pct.toFixed(2)}%</strong></td><td><strong>${tr.grid_ode_interaction_pct.toFixed(2)}%</strong></td><td>Cliff Primacy (100% Non-Rec.)</td></tr>
        </tbody>
      </table>
      <p style="margin:10px 0 0;font-size:0.84rem;color:var(--muted);">
        <strong>LODO Actuator Polarity Calibration:</strong> k=0 zero-shot <code>${ld.k0.toFixed(1)}%</code> &rarr;
        k=8 <code>${ld.k8.toFixed(1)}%</code> &rarr; k=16 <code>${ld.k16.toFixed(1)}%</code> &rarr; k=60 <code>${ld.k60.toFixed(1)}%</code>.
      </p>`;
  }

  initTabs();
  initCopyButtons();

  if (window.__NEURAL_MRI_BUNDLE__) {
    renderAll(window.__NEURAL_MRI_BUNDLE__);
  } else {
    fetch("./data/observatory_bundle.json")
      .then((r) => r.json())
      .then(renderAll)
      .catch((err) => {
        console.error("Failed to load Observatory bundle:", err);
      });
  }
})();
"""


def export_static_observatory(*, docs_dir: Path = DOCS_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    arch_pre = _assert_invariants("export_static_observatory:entry")

    assets_dir = docs_dir / "assets"
    data_dir = docs_dir / "data"
    figures_dir = docs_dir / "figures"
    papers_dir = docs_dir / "papers"
    bench_dir = docs_dir / "bench_kit"

    for d in (docs_dir, assets_dir, data_dir, figures_dir, papers_dir, bench_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Disable Jekyll on GitHub Pages
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    # 2. Copy all 3 freshly compiled publication PDFs
    pdfs_copied: list[str] = []
    for rel_src, dst_name in PDF_SOURCES:
        src = ROOT / rel_src
        if not src.is_file():
            raise FileNotFoundError(f"Missing compiled PDF: {src}")
        shutil.copy2(src, papers_dir / dst_name)
        pdfs_copied.append(dst_name)

    # 3. Copy publication SVG figures (fig1..fig12 + wild)
    svgs_copied: list[str] = []
    for rel_src, dst_name in SVG_SOURCES:
        src = ROOT / rel_src
        if not src.is_file():
            raise FileNotFoundError(f"Missing publication SVG: {src}")
        shutil.copy2(src, figures_dir / dst_name)
        if dst_name == "fig12_within_model_search_and_abort_control.svg":
            svg_fp = figures_dir / dst_name
            svg_txt = svg_fp.read_text(encoding="utf-8")
            svg_txt = svg_txt.replace(
                "(b) Online Early-Abort Compute Pareto (Assay 3A)",
                "(b) Retrospective Prefix-Replay Pareto (Assay 3A)",
            ).replace(
                "Tokens Saved (%) vs. Unseen OPTIMA Top-1 Solve Rate (N=33 pools)",
                "Est. Prefix Tokens Saved (%) vs. Unseen OPTIMA Top-1 (N=33 pools)",
            )
            svg_fp.write_text(svg_txt, encoding="utf-8")
        svgs_copied.append(dst_name)

    # 4. Copy turnkey GRCh38 bench CSV downloads
    csvs_copied: list[str] = []
    kit_src = ROOT / "artifacts" / "wave6_bio_validation" / "bench_execution_kit"
    for fname in BENCH_CSV_SOURCES:
        src = kit_src / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing bench kit CSV: {src}")
        shutil.copy2(src, bench_dir / fname)
        csvs_copied.append(fname)

    # 5. Compile compact JSON + JS data payloads
    bundle = _build_observatory_bundle(arch_pre)
    bundle_json = json.dumps(bundle, indent=2) + "\n"
    (data_dir / "observatory_bundle.json").write_text(bundle_json, encoding="utf-8")
    (data_dir / "observatory_bundle.js").write_text(
        "window.__NEURAL_MRI_BUNDLE__ = " + json.dumps(bundle, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )

    # Also write standalone topic JSONs for direct programmatic consumption
    (data_dir / "gates_summary.json").write_text(
        json.dumps(bundle["gates"], indent=2) + "\n", encoding="utf-8"
    )
    (data_dir / "dark_proteome_audit.json").write_text(
        json.dumps(bundle["bio_validation"]["dark_entries"], indent=2) + "\n", encoding="utf-8"
    )

    # 6. Write static HTML / CSS / JS
    (assets_dir / "styles.css").write_text(STYLES_CSS, encoding="utf-8")
    (assets_dir / "app.js").write_text(APP_JS, encoding="utf-8")
    (docs_dir / "index.html").write_text(INDEX_HTML, encoding="utf-8")

    # 7. Verify zero file:// URLs inside docs/ and <= 14.0 MB footprint
    total_bytes = 0
    file_count = 0
    for fp in sorted(docs_dir.rglob("*")):
        if not fp.is_file():
            continue
        file_count += 1
        total_bytes += fp.stat().st_size
        if fp.suffix.lower() in {".html", ".css", ".js", ".json", ".csv", ".md", ".svg"}:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if "file://" in txt:
                raise RuntimeError(f"Forbidden file:// URL detected in {fp}")

    if total_bytes > MAX_DOCS_BYTES:
        raise RuntimeError(
            f"Exported docs/ exceeds 14.0 MB cap: {total_bytes / (1024**2):.2f} MB"
        )

    arch_post = _assert_invariants("export_static_observatory:exit")
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "passed": True,
        "docs_dir": str(docs_dir),
        "n_files": file_count,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024**2), 2),
        "pdfs_copied": pdfs_copied,
        "svgs_copied": len(svgs_copied),
        "csvs_copied": csvs_copied,
        "archives_intact": arch_post["all_intact"],
        "manifests_verified": arch_post["manifests_verified"],
        "files_verified": arch_post["total_files_verified"],
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    report = export_static_observatory()
    print(
        f"[export_static_observatory] Exported {report['n_files']} files "
        f"({report['total_mb']:.2f} MB <= 14.0 MB) -> {report['docs_dir']} in {report['elapsed_seconds']:.2f}s | "
        f"archives={report['manifests_verified']}/19 ({report['files_verified']} files, intact={report['archives_intact']}) | "
        f"zero_torch={report['zero_torch_verified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
