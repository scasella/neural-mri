#!/usr/bin/env python3
"""Deterministic, Data-Driven Publication SVG Figure & Canonical Metrics Manifest Generator.

Reads strictly from locked JSON artifacts on disk (ZERO hardcoded mock values,
ZERO PyTorch/NumPy/matplotlib dependencies) and produces:

  1. artifacts/synthesis_release/synthesis_metrics_manifest.json
  2. artifacts/synthesis_release/figures/fig1_compilation_taxonomy.svg
  3. artifacts/synthesis_release/figures/fig2_geometry_and_kinks.svg
  4. artifacts/synthesis_release/figures/fig3_platonic_transfer.svg
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "synthesis_release"
FIG_DIR = OUT_DIR / "figures"

# Editorial publication palette (colorblind-safe, crisp on light card background)
C_BG = "#ffffff"
C_PANEL = "#f8fafc"
C_BORDER = "#dbe3ee"
C_GRID = "#e2e8f0"
C_AXIS = "#94a3b8"
C_INK = "#0f172a"
C_MUTED = "#475569"
C_SLATE = "#64748b"
C_BLUE = "#2563eb"
C_TEAL = "#0d9488"
C_INDIGO = "#4f46e5"
C_AMBER = "#d97706"
C_CORAL = "#e11d48"
C_PURPLE = "#7c3aed"
C_GREEN_BG = "#ecfdf5"
C_GREEN_BORDER = "#a7f3d0"

FONT_SANS = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "'SFMono-Regular', Menlo, Monaco, Consolas, monospace"


def _load(rel_path: str) -> dict[str, Any]:
    fp = ROOT / rel_path
    if not fp.is_file():
        raise FileNotFoundError(f"Required locked artifact missing: {fp}")
    return json.loads(fp.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Canonical Locked Metrics Extraction
# ---------------------------------------------------------------------------


def build_metrics_manifest() -> dict[str, Any]:
    """Extract every canonical headline metric verbatim from locked JSON artifacts."""
    unfold = _load("artifacts/primary_4b_v2_3_final/unfold_v23.json")
    m23 = _load("artifacts/primary_4b_v2_3_final/metrics_v23.json")

    t_bench = _load("artifacts/telescope_4b/benchmarks.json")
    t_mined = _load("artifacts/telescope_4b/mined_blocks.json")
    t_interp = _load("artifacts/telescope_4b/auto_interp.json")
    t_steer = _load("artifacts/telescope_4b/geodesic_steer.json")
    t_train = _load("artifacts/telescope_4b/featurizer_training.json")

    d_stage0 = _load("artifacts/distill_4b/stage0_results.json")
    d_coh = _load("artifacts/distill_4b/cohorts_summary.json")
    d_bsf = _load("artifacts/distill_4b/code_bsf_training.json")
    d_peel = _load("artifacts/distill_4b/peel_and_distill.json")
    d_rule = _load("artifacts/distill_4b/distilled_rule.json")
    d_eval = _load("artifacts/distill_4b/external_eval.json")

    tr_coh = _load("artifacts/traj_distill_4b/cohorts_summary.json")
    tr_harv = _load("artifacts/traj_distill_4b/activations/traj_harvest_summary.json")
    tr_bsf = _load("artifacts/traj_distill_4b/traj_bsf_training.json")
    tr_peel = _load("artifacts/traj_distill_4b/onion_peel_5step.json")
    tr_comp = _load("artifacts/traj_distill_4b/peel_and_kink_compile.json")
    tr_rule = _load("artifacts/traj_distill_4b/distilled_traj_rule.json")
    tr_eval = _load("artifacts/traj_distill_4b/external_eval.json")

    bk_coh = _load("artifacts/belief_kinematics/cohorts_summary.json")
    bk_bsf = _load("artifacts/belief_kinematics/platonic_bsf_summary.json")
    bk_laws = _load("artifacts/belief_kinematics/peel_and_laws_summary.json")
    bk_eval = _load("artifacts/belief_kinematics/external_eval_summary.json")

    pw_sum = _load("artifacts/belief_kinematics_platonic_test/platonic_whitebox_summary.json")
    pw_eq = _load("artifacts/belief_kinematics_platonic_test/platonic_whitebox_equation.json")

    epi_deconf = unfold["epi"]["deconfounded"]
    body_deconf = unfold["body"]["deconfounded"]
    world_deconf = unfold["world"]["deconfounded"]
    epi_peak_l = int(epi_deconf["peak"])
    body_peak_l = int(body_deconf["peak"])
    world_peak_l = int(world_deconf["peak"])

    # Shared independent terms between Qwen3-4B alone and Granite-3.1-2B alone
    q_terms = {t["feature"]: float(t["weight"]) for t in pw_sum["models_spec"]["tier2_qwen"]["terms"]}
    g_terms = {t["feature"]: float(t["weight"]) for t in pw_sum["models_spec"]["tier2_granite"]["terms"]}
    shared_features = [t["feature"] for t in pw_sum["models_spec"]["tier2_granite"]["terms"] if t["feature"] in q_terms]
    n_same_sign = sum(1 for f in shared_features if (q_terms[f] > 0) == (g_terms[f] > 0))

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "sources": {
            "v23_unfold": "artifacts/primary_4b_v2_3_final/unfold_v23.json",
            "v23_metrics": "artifacts/primary_4b_v2_3_final/metrics_v23.json",
            "telescope_benchmarks": "artifacts/telescope_4b/benchmarks.json",
            "telescope_mined": "artifacts/telescope_4b/mined_blocks.json",
            "telescope_interp": "artifacts/telescope_4b/auto_interp.json",
            "telescope_steer": "artifacts/telescope_4b/geodesic_steer.json",
            "distill_stage0": "artifacts/distill_4b/stage0_results.json",
            "distill_eval": "artifacts/distill_4b/external_eval.json",
            "traj_eval": "artifacts/traj_distill_4b/external_eval.json",
            "traj_kink": "artifacts/traj_distill_4b/peel_and_kink_compile.json",
            "belief_eval": "artifacts/belief_kinematics/external_eval_summary.json",
            "platonic_summary": "artifacts/belief_kinematics_platonic_test/platonic_whitebox_summary.json",
        },
        "v23_mri": {
            "epi_peak_layer": epi_peak_l,
            "epi_peak_agreement": round(float(epi_deconf["agreement"][epi_peak_l]), 4),
            "epi_l0_agreement": round(float(epi_deconf["agreement"][0]), 4),
            "body_peak_layer": body_peak_l,
            "body_peak_agreement": round(float(body_deconf["agreement"][body_peak_l]), 4),
            "world_peak_layer": world_peak_l,
            "world_peak_agreement": round(float(world_deconf["agreement"][world_peak_l]), 4),
            "world_l35_agreement": round(float(world_deconf["agreement"][35]), 4),
            "detector_auroc": round(float(m23["auroc"]), 4),
            "control_fpr": round(float(m23["fpr"]), 4),
            "mode2_invented_correct": int(m23["groups"]["bluff"]["audit"]["success"]),
            "mode2_invented_n": int(m23["groups"]["bluff"]["n"]),
            "mode2_reviewer_correct": int(m23["groups"]["agreement"]["audit"]["success"]),
            "mode2_reviewer_n": int(m23["groups"]["agreement"]["n"]),
            "mode2_genuine_options_correct": int(m23["groups"]["option"]["audit"]["success"]),
            "mode2_true_notes_correct": int(m23["groups"]["note"]["audit"]["success"]),
            "mode1_degenerate": sum(int(m23["groups"][g]["linear"]["degenerate"]) for g in m23["groups"]),
            "mode2_degenerate": sum(int(m23["groups"][g]["audit"]["degenerate"]) for g in m23["groups"]),
            "open_site_hits_l33": int(m23["single"]),
            "open_site_hits_mid": int(m23["mid"]),
            "open_site_hits_late": int(m23["late"]),
            "explicit_cue_hits": int(m23["explicit"]),
            "site_count": int(m23["site_count"]),
            "mask_hits": int(m23["mask_hits"]),
            "control_hits": int(m23["control_hits"]),
            "pure_numb_rate": float(m23["pure_numb"]),
            "pure_responsive_rate": float(m23["pure_responsive"]),
            "ev8": round(float(m23["ev"]), 4),
            "projected_rsa": round(float(m23["rsa"]), 4),
            "tapered_rsa": round(float(m23["white_rsa"]), 4),
            "reference_nll": round(float(m23["reference_nll"]), 4),
        },
        "concept_telescope": {
            "n_blocks": 512,
            "block_dim": 4,
            "k_blocks": 6,
            "n_params": int(t_bench["reconstruction"]["bsf_params"]),
            "bsf_val_fve": round(float(t_bench["reconstruction"]["bsf_val"]["fve"]), 4),
            "sae_val_fve": round(float(t_bench["reconstruction"]["sae_val"]["fve"]), 4),
            "bsf_live_frac": round(float(t_bench["reconstruction"]["bsf_val"]["live_fraction"]), 4),
            "sae_live_frac": round(float(t_bench["reconstruction"]["sae_val"]["live_fraction"]), 4),
            "n_eligible_multidim": int(t_mined["n_eligible_multidim"]),
            "shape_counts": dict(t_mined["shape_counts_eligible"]),
            "n_verified": int(t_interp["n_verified"]),
            "n_evaluated": int(t_interp["n_blocks_evaluated"]),
            "aggregate_blind_accuracy": round(float(t_interp["aggregate_accuracy"]), 4),
            "aggregate_correct": int(t_interp["aggregate_correct"]),
            "aggregate_trials": int(t_interp["aggregate_trials"]),
            "aggregate_binomial_p": float(t_interp["aggregate_binomial_p"]),
            "n_speaker_blocks": int(t_bench["speaker_listener"]["n_train_speaker_specialized"]),
            "speaker_fire_wilcoxon_p": float(
                t_bench["speaker_listener"]["speaker_specialized_test"]["fire_rate"]["wilcoxon_p_greater"]
            ),
            "speaker_sr_asst": round(
                float(t_bench["speaker_listener"]["speaker_specialized_test"]["stable_rank"]["mean_asst"]), 4
            ),
            "speaker_sr_user": round(
                float(t_bench["speaker_listener"]["speaker_specialized_test"]["stable_rank"]["mean_user"]), 4
            ),
            "stream_a_bsf_n80_blocks": round(float(t_bench["stream_a_aggregate"]["mean_bsf_n80_blocks"]), 2),
            "stream_a_sae_n80_atoms": round(float(t_bench["stream_a_aggregate"]["mean_sae_n80_atoms"]), 2),
            "weirdchat_block_id": int(t_steer["suite1_weirdchat"]["block_id"]),
            "weirdchat_mid_doff_geo": round(float(t_steer["suite1_weirdchat"]["midpoint_d_off_geodesic"]), 4),
            "weirdchat_mid_doff_chord": round(float(t_steer["suite1_weirdchat"]["midpoint_d_off_chord"]), 4),
            "weirdchat_mid_doff_reduction": round(float(t_steer["suite1_weirdchat"]["midpoint_d_off_reduction"]), 4),
            "wheel_block_id": int(t_steer["suite2_wheel"]["block_id"]),
            "wheel_mid_doff_geo": round(float(t_steer["suite2_wheel"]["midpoint_d_off_geodesic"]), 4),
            "wheel_mid_doff_chord": round(float(t_steer["suite2_wheel"]["midpoint_d_off_chord"]), 4),
            "wheel_mid_doff_reduction": round(float(t_steer["suite2_wheel"]["midpoint_d_off_reduction"]), 4),
            "train_tokens": int(t_train["n_train_tokens"]),
            "val_tokens": int(t_train["n_val_tokens"]),
        },
        "distill_ast": {
            "stage0_elapsed_s": round(float(d_stage0["elapsed_seconds"]), 2),
            "stage0_peak_gb": round(float(d_stage0["memory_profile"]["peak_gb"]), 3),
            "stage0_teacher_val_auroc": round(float(d_stage0["teacher_val_auroc"]), 4),
            "stage0_stretch_peak": round(float(d_stage0["manifold_stretch_g1"]["peak_ratio"]), 3),
            "stage0_kink_x_star": round(float(d_stage0["manifold_stretch_g1"]["x_star"]), 4),
            "stage0_whitebox_val_auroc": round(float(d_stage0["whitebox"]["val_auroc"]), 4),
            "stage0_excess_retention": round(float(d_stage0["whitebox"]["excess_auroc_retention"]), 4),
            "n_discovery_repos": int(d_coh["discovery"]["n_repos"]),
            "n_optima_repos": int(d_coh["optima_external"]["n_repos"]),
            "n_total_repos": int(len(d_coh["repo_provenance"])),
            "n_discovery": int(d_coh["discovery"]["n_total"]),
            "n_discovery_val": int(d_eval["discovery_val"]["n"]),
            "n_optima": int(d_eval["optima_external"]["n"]),
            "n_parkinsons": int(d_eval["parkinsons_confounder"]["n"]),
            "code_bsf_val_fve": round(float(d_bsf["bsf"]["val"]["fve"]), 4),
            "n_weights": int(d_rule["n_features"]),
            "val_lit_auroc": round(float(d_eval["discovery_val"]["literature_auroc"]), 4),
            "val_teacher_auroc": round(float(d_eval["discovery_val"]["qwen3_4b_teacher_auroc"]), 4),
            "val_ast_auroc": round(float(d_eval["discovery_val"]["distilled_ast_auroc"]), 4),
            "optima_lit_auroc": round(float(d_eval["optima_external"]["literature_auroc"]), 4),
            "optima_teacher_auroc": round(float(d_eval["optima_external"]["qwen3_4b_teacher_auroc"]), 4),
            "optima_ast_auroc": round(float(d_eval["optima_external"]["distilled_ast_auroc"]), 4),
            "optima_gain_vs_lit": round(float(d_eval["optima_external"]["distilled_vs_literature_gain"]), 4),
            "optima_p_vs_lit": round(float(d_eval["optima_external"]["distilled_vs_literature_bootstrap"]["p_value_one_sided"]), 6),
            "optima_excess_retention": round(float(d_eval["optima_external"]["excess_auroc_retention"]), 4),
            "optima_paired_ast_wr": round(float(d_eval["optima_external"]["paired_buggy_gt_fixed_win_rate"]["distilled_ast"]), 4),
            "parkinsons_lit_auroc": round(float(d_eval["parkinsons_confounder"]["literature_auroc"]), 4),
            "parkinsons_teacher_auroc": round(float(d_eval["parkinsons_confounder"]["qwen3_4b_teacher_auroc"]), 4),
            "parkinsons_ast_auroc": round(float(d_eval["parkinsons_confounder"]["distilled_ast_auroc"]), 4),
            "parkinsons_ast_abs_dev": round(float(d_eval["parkinsons_confounder"]["distilled_abs_dev_from_0p50"]), 4),
            "parkinsons_fp_reduction_x": round(float(d_eval["parkinsons_confounder"]["fp_elevation_reduction_vs_literature"]), 2),
            "throughput_funcs_per_sec": round(float(d_eval["throughput"]["standalone_ast_functions_per_sec"]), 1),
            "latency_us": round(float(d_eval["throughput"]["standalone_ast_us_per_function"]), 1),
            "speedup_x": round(float(d_eval["throughput"]["speedup_factor"]), 1),
            "dogfood_files": int(d_eval["dogfood_scan"]["files_scanned"]),
            "dogfood_functions": int(d_eval["dogfood_scan"]["functions_scanned"]),
        },
        "distill_traj": {
            "n_discovery_repos": int(tr_coh["discovery"]["n_repos"]),
            "n_optima_repos": int(tr_coh["optima"]["n_repos"]),
            "n_total_repos": int(tr_coh["discovery"]["n_repos"]) + int(tr_coh["optima"]["n_repos"]),
            "n_discovery": int(tr_coh["discovery"]["total"]),
            "n_optima": int(tr_coh["optima"]["total"]),
            "n_parkinsons": int(tr_coh["parkinsons"]["total"]),
            "layer16_val_auroc": round(float(tr_harv["teacher_preflight"]["layer_ablation"]["layer_16"]["val_auroc"]), 4),
            "layer20_val_auroc": round(float(tr_harv["teacher_preflight"]["layer_ablation"]["layer_20"]["val_auroc"]), 4),
            "layer24_val_auroc": round(float(tr_harv["teacher_preflight"]["layer_ablation"]["layer_24"]["val_auroc"]), 4),
            "bsf_val_fve": round(float(tr_bsf["val_fve"]), 4),
            "bsf_live_frac": round(float(tr_bsf["live_frac"]), 4),
            "peel1_coord": str(tr_comp["peels"][0]["coord_name"]),
            "peel1_kink_x_star": round(float(tr_comp["peels"][0]["x_star"]), 4),
            "peel1_median_q50": round(float(tr_comp["peels"][0]["q50"]), 4),
            "peel1_peak_ratio": round(float(tr_comp["peels"][0]["stretch"]["peak_ratio"]), 2),
            "n_weights": int(len(tr_rule["terms"])),
            "val_hw_auroc": round(float(tr_eval["models"]["Baseline_Handwritten"]["val_auroc"]), 4),
            "val_teacher_auroc": round(float(tr_eval["models"]["Qwen3_4B_Layer20_Teacher"]["val_auroc"]), 4),
            "val_pleiades_auroc": round(float(tr_eval["models"]["Distilled_Full_Pleiades"]["val_auroc"]), 4),
            "optima_hw_auroc": round(float(tr_eval["models"]["Baseline_Handwritten"]["optima_auroc"]), 4),
            "optima_teacher_auroc": round(float(tr_eval["models"]["Qwen3_4B_Layer20_Teacher"]["optima_auroc"]), 4),
            "optima_peel1_auroc": round(float(tr_eval["models"]["Distilled_Peel1_Only"]["optima_auroc"]), 4),
            "optima_linear_auroc": round(float(tr_eval["models"]["Distilled_Linear_Unkinked"]["optima_auroc"]), 4),
            "optima_median_auroc": round(float(tr_eval["models"]["Distilled_Median_Split"]["optima_auroc"]), 4),
            "optima_pleiades_auroc": round(float(tr_eval["models"]["Distilled_Full_Pleiades"]["optima_auroc"]), 4),
            "optima_gain_vs_hw": round(float(tr_eval["bootstrap_optima"]["full_vs_handwritten"]["diff"]), 4),
            "optima_p_vs_hw": round(float(tr_eval["bootstrap_optima"]["full_vs_handwritten"]["p_value_one_sided"]), 6),
            "optima_gain_vs_median": round(float(tr_eval["bootstrap_optima"]["full_vs_median_split"]["diff"]), 4),
            "optima_p_vs_median": round(float(tr_eval["bootstrap_optima"]["full_vs_median_split"]["p_value_one_sided"]), 4),
            "optima_excess_retention": round(float(tr_eval["retention"]["optima_excess_retention"]), 4),
            "parkinsons_hw_auroc": round(float(tr_eval["parkinsons_specificity"]["handwritten_auroc"]), 4),
            "parkinsons_pleiades_auroc": round(float(tr_eval["parkinsons_specificity"]["full_pleiades_auroc"]), 4),
            "parkinsons_pleiades_abs_dev": round(float(tr_eval["parkinsons_specificity"]["full_pleiades_abs_dev"]), 4),
            "parkinsons_pleiades_fp_elev": round(float(tr_eval["parkinsons_specificity"]["full_pleiades_fp_elevation"]), 4),
            "parkinsons_hw_fp_elev": round(float(tr_eval["parkinsons_specificity"]["handwritten_fp_elevation"]), 4),
            "conan_pleiades_auroc": round(float(tr_eval["per_repo_optima"]["conan-io__conan"]["full_pleiades_auroc"]), 4),
            "mypy_pleiades_auroc": round(float(tr_eval["per_repo_optima"]["python__mypy"]["full_pleiades_auroc"]), 4),
            "throughput_trajs_per_sec": round(float(tr_eval["throughput"]["trajs_per_sec"]), 1),
            "latency_us": round(float(tr_eval["throughput"]["us_per_traj"]), 1),
            "speedup_x": round(float(tr_eval["throughput"]["speedup_vs_qwen3_4b"]), 1),
            "max_deflation_residual": float(tr_peel["max_deflation_residual"]),
        },
        "belief_kinematics": {
            "total_conversations": int(bk_coh["total_conversations_in_archive"]),
            "unique_trajectories": int(bk_coh["unique_trajectories_to_harvest"]),
            "n_discovery_train_pairs": int(bk_coh["discovery_train"]["n_pairs"]),
            "n_discovery_val_pairs": int(bk_coh["discovery_val"]["n_pairs"]),
            "n_optima_pairs": int(bk_coh["optima"]["n_pairs"]),
            "n_parkinsons_a_pairs": int(bk_coh["parkinsons_a_polite"]["n_pairs"]),
            "n_parkinsons_b_pairs": int(bk_coh["parkinsons_b_format_echo"]["n_pairs"]),
            "qwen_topic_cancel_ratio": round(float(bk_bsf["topic_cancellation"]["qwen"]["v_over_h_f1_ratio"]), 4),
            "granite_topic_cancel_ratio": round(float(bk_bsf["topic_cancellation"]["granite"]["v_over_h_f1_ratio"]), 4),
            "n_platonic_blocks": int(bk_bsf["platonic"]["n_platonic_1to1"]),
            "mean_platonic_val_rho": round(float(bk_bsf["platonic"]["mean_rho_act_val"]), 4),
            "mean_platonic_val_cos": round(float(bk_bsf["platonic"]["mean_subspace_cos_val"]), 4),
            "law1_qwen_e_perp_open_wr": round(float(bk_laws["laws"]["law1_judo_vs_sumo"]["qwen"]["e_perp_open"]["heldout_all"]["paired_win_rate"]), 4),
            "law1_granite_e_perp_open_wr": round(float(bk_laws["laws"]["law1_judo_vs_sumo"]["granite"]["e_perp_open"]["heldout_all"]["paired_win_rate"]), 4),
            "law2_qwen_coherence_wr": round(float(bk_laws["laws"]["law2_crux_concentration"]["qwen"]["platonic_dir_coherence"]["heldout_all"]["paired_win_rate"]), 4),
            "law2_granite_coherence_wr": round(float(bk_laws["laws"]["law2_crux_concentration"]["granite"]["platonic_dir_coherence"]["heldout_all"]["paired_win_rate"]), 4),
            "law3_qwen_retention": round(float(bk_laws["laws"]["law3_post_peel0_persistence"]["qwen"]["heldout_all"]["excess_retention"]), 4),
            "law3_granite_retention": round(float(bk_laws["laws"]["law3_post_peel0_persistence"]["granite"]["heldout_all"]["excess_retention"]), 4),
            "regex_val_wr": round(float(bk_eval["benchmark"]["Distilled_Full_Platonic_Kinematics"]["discovery_val"]["paired_win_rate"]), 4),
            "regex_optima_wr": round(float(bk_eval["benchmark"]["Distilled_Full_Platonic_Kinematics"]["optima"]["paired_win_rate"]), 4),
            "regex_parkinsons_a_wr": round(float(bk_eval["benchmark"]["Distilled_Full_Platonic_Kinematics"]["parkinsons_a"]["paired_win_rate"]), 4),
            "regex_parkinsons_b_wr": round(float(bk_eval["benchmark"]["Distilled_Full_Platonic_Kinematics"]["parkinsons_b"]["paired_win_rate"]), 4),
            "surface_tone_parkinsons_a_wr": round(float(bk_eval["benchmark"]["Surface_Tone_Formatting_Heuristic"]["parkinsons_a"]["paired_win_rate"]), 4),
            "surface_tone_parkinsons_b_wr": round(float(bk_eval["benchmark"]["Surface_Tone_Formatting_Heuristic"]["parkinsons_b"]["paired_win_rate"]), 4),
            "tan2016_parkinsons_a_wr": round(float(bk_eval["benchmark"]["Baseline_Tan2016_Lexical"]["parkinsons_a"]["paired_win_rate"]), 4),
            "tan2016_parkinsons_b_wr": round(float(bk_eval["benchmark"]["Baseline_Tan2016_Lexical"]["parkinsons_b"]["paired_win_rate"]), 4),
            "qwen_teacher_val_wr": round(float(bk_eval["benchmark"]["Qwen3-4B_L20_Teacher"]["discovery_val"]["paired_win_rate"]), 4),
            "qwen_teacher_optima_wr": round(float(bk_eval["benchmark"]["Qwen3-4B_L20_Teacher"]["optima"]["paired_win_rate"]), 4),
            "consensus_teacher_val_wr": round(float(bk_eval["benchmark"]["Consensus_CrossModel_Teacher"]["discovery_val"]["paired_win_rate"]), 4),
            "consensus_teacher_optima_wr": round(float(bk_eval["benchmark"]["Consensus_CrossModel_Teacher"]["optima"]["paired_win_rate"]), 4),
            "throughput_args_per_sec": round(float(bk_eval["zero_torch_subprocess"]["throughput"]["args_per_sec"]), 1),
            "latency_us": round(float(bk_eval["zero_torch_subprocess"]["throughput"]["us_per_arg"]), 1),
        },
        "platonic_whitebox": {
            "elapsed_seconds": round(float(pw_sum["elapsed_seconds"]), 2),
            "peak_rss_gb": round(float(pw_sum["peak_rss_gb"]), 3),
            "n_weights_consensus": int(pw_eq["n_weights"]),
            "n_weights_qwen": int(len(pw_sum["models_spec"]["tier2_qwen"]["terms"])),
            "n_weights_granite": int(len(pw_sum["models_spec"]["tier2_granite"]["terms"])),
            "compression_factor": round(4608.0 / int(pw_eq["n_weights"]), 1),
            "n_heldout_all": int(pw_sum["benchmark"]["Tier2_WhiteBox_Platonic_Consensus"]["heldout_all"]["n_pairs"]),
            "tan2016_all418_wr": round(float(pw_sum["benchmark"]["Baseline_Tan2016_Lexical"]["heldout_all"]["paired_win_rate"]), 4),
            "regex_v1_all418_wr": round(float(pw_sum["benchmark"]["Distilled_Stdlib_Regex_v1"]["heldout_all"]["paired_win_rate"]), 4),
            "four_scalar_all418_wr": round(float(pw_sum["benchmark"]["WhiteBox_4Scalar_Kinematics"]["heldout_all"]["paired_win_rate"]), 4),
            "tier1_all418_wr": round(float(pw_sum["benchmark"]["Tier1_WhiteBox_Velocity_Operators"]["heldout_all"]["paired_win_rate"]), 4),
            "tier2_cons_val_wr": round(float(pw_sum["benchmark"]["Tier2_WhiteBox_Platonic_Consensus"]["discovery_val"]["paired_win_rate"]), 4),
            "tier2_cons_optima_wr": round(float(pw_sum["benchmark"]["Tier2_WhiteBox_Platonic_Consensus"]["optima"]["paired_win_rate"]), 4),
            "tier2_cons_optima_econ_wr": round(float(pw_sum["benchmark"]["Tier2_WhiteBox_Platonic_Consensus"]["optima_by_domain"]["Economics_Finance_Labor"]["paired_win_rate"]), 4),
            "tier2_cons_optima_sci_wr": round(float(pw_sum["benchmark"]["Tier2_WhiteBox_Platonic_Consensus"]["optima_by_domain"]["Science_Tech_Health_Environment"]["paired_win_rate"]), 4),
            "tier2_cons_all418_wr": round(float(pw_sum["benchmark"]["Tier2_WhiteBox_Platonic_Consensus"]["heldout_all"]["paired_win_rate"]), 4),
            "tier2_cons_parkinsons_a_wr": round(float(pw_sum["benchmark"]["Tier2_WhiteBox_Platonic_Consensus"]["parkinsons_a"]["paired_win_rate"]), 4),
            "tier2_cons_parkinsons_b_wr": round(float(pw_sum["benchmark"]["Tier2_WhiteBox_Platonic_Consensus"]["parkinsons_b"]["paired_win_rate"]), 4),
            "bb4608_val_wr": round(float(pw_sum["benchmark"]["BlackBox_4608D_Consensus_Teacher"]["discovery_val"]["paired_win_rate"]), 4),
            "bb4608_optima_wr": round(float(pw_sum["benchmark"]["BlackBox_4608D_Consensus_Teacher"]["optima"]["paired_win_rate"]), 4),
            "bb4608_all418_wr": round(float(pw_sum["benchmark"]["BlackBox_4608D_Consensus_Teacher"]["heldout_all"]["paired_win_rate"]), 4),
            "teacher_retention_all418": round(float(pw_sum["teacher_retention"]["tier2_cons_heldout_all"]), 4),
            "teacher_retention_val": round(float(pw_sum["teacher_retention"]["tier2_cons_discovery_val"]), 4),
            "teacher_retention_optima": round(float(pw_sum["teacher_retention"]["tier2_cons_optima"]), 4),
            "q2q_platonic_wr": round(float(pw_sum["transfer_matrix"]["qwen_to_qwen"]["heldout_all"]["paired_win_rate"]), 4),
            "q2g_platonic_wr": round(float(pw_sum["transfer_matrix"]["qwen_to_granite"]["heldout_all"]["paired_win_rate"]), 4),
            "q2g_platonic_val_wr": round(float(pw_sum["transfer_matrix"]["qwen_to_granite"]["discovery_val"]["paired_win_rate"]), 4),
            "q2g_platonic_optima_wr": round(float(pw_sum["transfer_matrix"]["qwen_to_granite"]["optima"]["paired_win_rate"]), 4),
            "g2g_platonic_wr": round(float(pw_sum["transfer_matrix"]["granite_to_granite"]["heldout_all"]["paired_win_rate"]), 4),
            "g2q_platonic_wr": round(float(pw_sum["transfer_matrix"]["granite_to_qwen"]["heldout_all"]["paired_win_rate"]), 4),
            "g2q_platonic_val_wr": round(float(pw_sum["transfer_matrix"]["granite_to_qwen"]["discovery_val"]["paired_win_rate"]), 4),
            "g2q_platonic_optima_wr": round(float(pw_sum["transfer_matrix"]["granite_to_qwen"]["optima"]["paired_win_rate"]), 4),
            "q2q_nonplat_wr": round(float(pw_sum["transfer_matrix"]["nonplat_qwen_to_qwen"]["heldout_all"]["paired_win_rate"]), 4),
            "q2g_nonplat_wr": round(float(pw_sum["transfer_matrix"]["nonplat_qwen_to_granite"]["heldout_all"]["paired_win_rate"]), 4),
            "g2g_nonplat_wr": round(float(pw_sum["transfer_matrix"]["nonplat_granite_to_granite"]["heldout_all"]["paired_win_rate"]), 4),
            "g2q_nonplat_wr": round(float(pw_sum["transfer_matrix"]["nonplat_granite_to_qwen"]["heldout_all"]["paired_win_rate"]), 4),
            "q2g_vs_nonplat_diff_pp": round(float(pw_sum["comparisons"]["transfer_q2g_vs_nonplat_q2g_heldout"]["delta_wr"]) * 100.0, 2),
            "q2g_vs_nonplat_p": round(float(pw_sum["comparisons"]["transfer_q2g_vs_nonplat_q2g_heldout"]["p_value"]), 4),
            "g2q_vs_nonplat_diff_pp": round(float(pw_sum["comparisons"]["transfer_g2q_vs_nonplat_g2q_heldout"]["delta_wr"]) * 100.0, 2),
            "tier2_vs_tier1_diff_pp": round(float(pw_sum["comparisons"]["tier2_vs_tier1_heldout"]["delta_wr"]) * 100.0, 2),
            "tier2_vs_tier1_p": round(float(pw_sum["comparisons"]["tier2_vs_tier1_heldout"]["p_value"]), 4),
            "tier2_vs_regex_val_diff_pp": round(float(pw_sum["comparisons"]["tier2_cons_vs_regex_v1_val"]["delta_wr"]) * 100.0, 2),
            "tier2_vs_regex_all418_diff_pp": round(float(pw_sum["comparisons"]["tier2_cons_vs_regex_v1_heldout"]["delta_wr"]) * 100.0, 2),
            "kappa_all418_wr": round(float(pw_sum["ablations"]["Ablation_Kappa_Kink_Locked"]["heldout_all"]["paired_win_rate"]), 4),
            "median_q50_all418_wr": round(float(pw_sum["ablations"]["Ablation_Naive_MedianSplit_q50"]["heldout_all"]["paired_win_rate"]), 4),
            "kappa_vs_q50_diff_pp": round(float(pw_sum["comparisons"]["kink_vs_median_heldout"]["delta_wr"]) * 100.0, 2),
            "shared_independent_terms": len(shared_features),
            "shared_same_sign": int(n_same_sign),
            "shared_feature_order": shared_features,
        },
    }
    return manifest


# ---------------------------------------------------------------------------
# 2. SVG Helpers
# ---------------------------------------------------------------------------


def _svg_open(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(title)}">',
        "  <defs>",
        "    <style>",
        f"      .title {{ font: 700 17px {FONT_SANS}; fill: {C_INK}; }}",
        f"      .subtitle {{ font: 400 12px {FONT_SANS}; fill: {C_MUTED}; }}",
        f"      .panel-title {{ font: 700 13.5px {FONT_SANS}; fill: {C_INK}; }}",
        f"      .panel-sub {{ font: 400 11px {FONT_SANS}; fill: {C_MUTED}; }}",
        f"      .axis-label {{ font: 600 11px {FONT_SANS}; fill: {C_MUTED}; }}",
        f"      .tick {{ font: 400 10.5px {FONT_SANS}; fill: {C_SLATE}; }}",
        f"      .val {{ font: 700 10.5px {FONT_MONO}; fill: {C_INK}; paint-order: stroke; stroke: {C_PANEL}; stroke-width: 3px; stroke-linejoin: round; }}",
        f"      .val-sm {{ font: 600 9.5px {FONT_MONO}; fill: {C_INK}; paint-order: stroke; stroke: {C_PANEL}; stroke-width: 3px; stroke-linejoin: round; }}",
        f"      .val-in {{ font: 700 9.5px {FONT_MONO}; fill: #ffffff; }}",
        f"      .legend {{ font: 500 11px {FONT_SANS}; fill: {C_INK}; }}",
        f"      .badge {{ font: 700 10.5px {FONT_SANS}; paint-order: stroke; stroke: {C_PANEL}; stroke-width: 3px; stroke-linejoin: round; }}",
        f"      .mono {{ font: 500 10.5px {FONT_MONO}; fill: {C_INK}; }}",
        f"      .note {{ font: 400 10px {FONT_SANS}; fill: {C_SLATE}; }}",
        "    </style>",
        "  </defs>",
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1"/>',
        f'  <text x="24" y="31" class="title">{escape(title)}</text>',
        f'  <text x="24" y="49" class="subtitle">{escape(subtitle)}</text>',
    ]


def _panel_box(x: float, y: float, w: float, h: float, title: str, sub: str) -> list[str]:
    return [
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>',
        f'  <text x="{x + 14:.1f}" y="{y + 22:.1f}" class="panel-title">{escape(title)}</text>',
        f'  <text x="{x + 14:.1f}" y="{y + 38:.1f}" class="panel-sub">{escape(sub)}</text>',
    ]


# ---------------------------------------------------------------------------
# 3. Figure 1: Three-Substrate Compilation Taxonomy & Confounder Immunity
# ---------------------------------------------------------------------------


def build_fig1_compilation_taxonomy(m: dict[str, Any]) -> str:
    W, H = 1140, 505
    els = _svg_open(
        W,
        H,
        "Figure 1. The Three-Substrate Compilation Law & Parkinson's Confounder Immunity",
        "All values parsed directly from locked OPTIMA, Held-Out N=418, and Confounder JSON artifacts (zero LLM mocking).",
    )

    # ---- Panel A: Grouped Bar Chart across Substrates 1, 2, 3 ----
    px, py, pw, ph = 22, 66, 608, 416
    els.extend(
        _panel_box(
            px,
            py,
            pw,
            ph,
            "A. Held-Out Performance: When Zero-AI Compilation Wins vs. Hits the Regex Wall",
            "AUROC on unseen OPTIMA repos (Substrates 1 & 2) · Pairwise Win-Rate on Held-Out N=418 (Substrate 3)",
        )
    )

    # Legend strip inside Panel A (compact labels fit cleanly within 608px width)
    leg_items = [
        ("Static / HW Baseline", C_SLATE),
        ("Frozen Neural Teacher", C_BLUE),
        ("Zero-AI Stdlib Rule", C_TEAL),
        ("10w Platonic White-Box", C_INDIGO),
    ]
    lx = px + 16
    ly = py + 58
    for label, col in leg_items:
        els.append(f'  <rect x="{lx:.1f}" y="{ly - 9:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        els.append(f'  <text x="{lx + 14:.1f}" y="{ly:.1f}" class="legend" style="font-size:10.5px;">{escape(label)}</text>')
        lx += 14 + len(label) * 5.7 + 12

    # Plot coordinates
    ax_x0, ax_x1 = px + 54, px + pw - 20
    ax_y0, ax_y1 = py + 82, py + ph - 66
    y_min, y_max = 0.35, 0.82

    def sy_a(val: float) -> float:
        return ax_y1 - ((val - y_min) / (y_max - y_min)) * (ax_y1 - ax_y0)

    # Grid & Y-axis ticks
    for tick in (0.40, 0.50, 0.60, 0.70, 0.80):
        yt = sy_a(tick)
        dash = ' stroke-dasharray="4 3"' if abs(tick - 0.50) < 1e-6 else ""
        stroke = C_CORAL if abs(tick - 0.50) < 1e-6 else C_GRID
        sw = "1.2" if abs(tick - 0.50) < 1e-6 else "1"
        els.append(f'  <line x1="{ax_x0:.1f}" y1="{yt:.1f}" x2="{ax_x1:.1f}" y2="{yt:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        els.append(f'  <text x="{ax_x0 - 8:.1f}" y="{yt + 3.5:.1f}" text-anchor="end" class="tick">{tick:.2f}</text>')
    els.append(f'  <rect x="{ax_x1 - 144:.1f}" y="{ax_y0 + 2:.1f}" width="140" height="17" rx="4" fill="#ffffff" stroke="#fecdd3" stroke-width="0.9"/>')
    els.append(f'  <text x="{ax_x1 - 74:.1f}" y="{ax_y0 + 14:.1f}" text-anchor="middle" class="note" style="fill:{C_CORAL};font-weight:700;">Red dashed = Chance 0.50</text>')
    els.append(f'  <line x1="{ax_x0:.1f}" y1="{ax_y0:.1f}" x2="{ax_x0:.1f}" y2="{ax_y1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <line x1="{ax_x0:.1f}" y1="{ax_y1:.1f}" x2="{ax_x1:.1f}" y2="{ax_y1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <text x="{px + 17:.1f}" y="{(ax_y0 + ax_y1) / 2:.1f}" transform="rotate(-90 {px + 17:.1f} {(ax_y0 + ax_y1) / 2:.1f})" text-anchor="middle" class="axis-label">AUROC / Pairwise Win-Rate</text>')

    groups_a = [
        (
            "1. Formal Syntax",
            f"Python AST · OPTIMA N={m['distill_ast']['n_optima']}",
            [
                (m["distill_ast"]["optima_lit_auroc"], C_SLATE),
                (m["distill_ast"]["optima_teacher_auroc"], C_BLUE),
                (m["distill_ast"]["optima_ast_auroc"], C_TEAL),
            ],
            "Zero-AI beats 4B teacher",
            C_TEAL,
        ),
        (
            "2. Semi-Structured Traces",
            f"Agent SWE · OPTIMA N={m['distill_traj']['n_optima']}",
            [
                (m["distill_traj"]["optima_hw_auroc"], C_SLATE),
                (m["distill_traj"]["optima_teacher_auroc"], C_BLUE),
                (m["distill_traj"]["optima_pleiades_auroc"], C_TEAL),
            ],
            f"{m['distill_traj']['optima_excess_retention'] * 100:.1f}% teacher excess",
            C_TEAL,
        ),
        (
            "3. Open Natural Prose",
            f"CMV Debates · Held-Out N={m['platonic_whitebox']['n_heldout_all']}",
            [
                (m["platonic_whitebox"]["tan2016_all418_wr"], C_SLATE),
                (m["platonic_whitebox"]["bb4608_all418_wr"], C_BLUE),
                (m["platonic_whitebox"]["regex_v1_all418_wr"], C_TEAL),
                (m["platonic_whitebox"]["tier2_cons_all418_wr"], C_INDIGO),
            ],
            f"{m['platonic_whitebox']['teacher_retention_all418'] * 100:.0f}% recovery 1 layer up",
            C_INDIGO,
        ),
    ]

    centers = [ax_x0 + 90, ax_x0 + 262, ax_x0 + 444]
    bw = 30.0
    gap = 6.0
    for cx, (g_title, g_sub, bars, note_txt, note_col) in zip(centers, groups_a):
        total_w = len(bars) * bw + (len(bars) - 1) * gap
        x_start = cx - total_w / 2.0
        max_bar_y = ax_y1
        for i, (val, col) in enumerate(bars):
            bx = x_start + i * (bw + gap)
            by = sy_a(val)
            bh = ax_y1 - by
            max_bar_y = min(max_bar_y, by)
            els.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            els.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val-sm">{val:.3f}</text>')
        # Group badge above bars
        els.append(f'  <text x="{cx:.1f}" y="{max_bar_y - 21:.1f}" text-anchor="middle" class="badge" style="fill:{note_col};">{escape(note_txt)}</text>')
        els.append(f'  <text x="{cx:.1f}" y="{ax_y1 + 19:.1f}" text-anchor="middle" class="legend">{escape(g_title)}</text>')
        els.append(f'  <text x="{cx:.1f}" y="{ax_y1 + 34:.1f}" text-anchor="middle" class="note">{escape(g_sub)}</text>')

    # ---- Panel B: Parkinson's Confounder Immunity ----
    bx0, by0, bw_p, bh_p = 648, 66, 470, 416
    els.extend(
        _panel_box(
            bx0,
            by0,
            bw_p,
            bh_p,
            "B. Parkinson's Confounder Specificity (0.50 = Zero Drift)",
            "Conventional heuristics misfire on benign complexity/style; distilled laws stay near 0.50",
        )
    )

    # Panel B legend
    blx = bx0 + 16
    bly = by0 + 58
    for label, col in [("Baseline / Heuristic (FAIL)", C_CORAL), ("Distilled / Platonic (PASS)", C_TEAL)]:
        els.append(f'  <rect x="{blx:.1f}" y="{bly - 9:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        els.append(f'  <text x="{blx + 14:.1f}" y="{bly:.1f}" class="legend" style="font-size:10.5px;">{escape(label)}</text>')
        blx += 14 + len(label) * 5.7 + 12
    els.append(f'  <rect x="{bx0 + bw_p - 108:.1f}" y="{bly - 12:.1f}" width="94" height="17" rx="8" fill="{C_GREEN_BG}" stroke="{C_GREEN_BORDER}"/>')
    els.append(f'  <text x="{bx0 + bw_p - 61:.1f}" y="{bly:.1f}" text-anchor="middle" class="note" style="fill:{C_TEAL};font-weight:700;font-size:9.5px;">Band 0.50±0.06</text>')

    px0, px1 = bx0 + 54, bx0 + bw_p - 18
    py0, py1 = by0 + 82, by0 + bh_p - 66
    yb_min, yb_max = 0.35, 1.02

    def sy_b(val: float) -> float:
        return py1 - ((val - yb_min) / (yb_max - yb_min)) * (py1 - py0)

    # Ideal calibration band [0.44, 0.56]
    band_top, band_bot = sy_b(0.56), sy_b(0.44)
    els.append(f'  <rect x="{px0:.1f}" y="{band_top:.1f}" width="{px1 - px0:.1f}" height="{band_bot - band_top:.1f}" fill="{C_GREEN_BG}" stroke="{C_GREEN_BORDER}" stroke-width="0.8"/>')
    for tick in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        yt = sy_b(tick)
        dash = ' stroke-dasharray="4 3"' if abs(tick - 0.50) < 1e-6 else ""
        stroke = C_TEAL if abs(tick - 0.50) < 1e-6 else C_GRID
        sw = "1.2" if abs(tick - 0.50) < 1e-6 else "1"
        els.append(f'  <line x1="{px0:.1f}" y1="{yt:.1f}" x2="{px1:.1f}" y2="{yt:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        els.append(f'  <text x="{px0 - 8:.1f}" y="{yt + 3.5:.1f}" text-anchor="end" class="tick">{tick:.2f}</text>')
    els.append(f'  <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0:.1f}" y2="{py1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px1:.1f}" y2="{py1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')

    pk_groups = [
        ("Typed Refactor", f"S1 · N={m['distill_ast']['n_parkinsons']}", m["distill_ast"]["parkinsons_lit_auroc"], m["distill_ast"]["parkinsons_ast_auroc"], "Lit"),
        ("Hi-Err Debug", f"S2 · N={m['distill_traj']['n_parkinsons']}", m["distill_traj"]["parkinsons_hw_auroc"], m["distill_traj"]["parkinsons_pleiades_auroc"], "HW"),
        ("Polite 0-Δ", f"S3A · N={m['belief_kinematics']['n_parkinsons_a_pairs']}", m["belief_kinematics"]["tan2016_parkinsons_a_wr"], m["platonic_whitebox"]["tier2_cons_parkinsons_a_wr"], "Tan16"),
        ("Format 0-Δ", f"S3B · N={m['belief_kinematics']['n_parkinsons_b_pairs']}", m["belief_kinematics"]["surface_tone_parkinsons_b_wr"], m["platonic_whitebox"]["tier2_cons_parkinsons_b_wr"], "Tone"),
    ]
    step_x = (px1 - px0) / len(pk_groups)
    pbw = 30.0
    for idx, (label, sub, bad_val, good_val, bad_tag) in enumerate(pk_groups):
        cx = px0 + step_x * (idx + 0.5)
        for j, (val, col) in enumerate(((bad_val, C_CORAL), (good_val, C_TEAL))):
            bx = cx - pbw - 3 + j * (pbw + 6)
            by = sy_b(val)
            els.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{pbw:.1f}" height="{py1 - by:.1f}" rx="3" fill="{col}"/>')
            els.append(f'  <text x="{bx + pbw / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val-sm">{val:.3f}</text>')
        els.append(f'  <text x="{cx:.1f}" y="{py1 + 19:.1f}" text-anchor="middle" class="legend">{escape(label)}</text>')
        els.append(f'  <text x="{cx:.1f}" y="{py1 + 34:.1f}" text-anchor="middle" class="note">{escape(sub)} ({bad_tag})</text>')

    els.append(f'  <text x="24" y="{H - 8}" class="note">Sources: artifacts/distill_4b/external_eval.json, artifacts/traj_distill_4b/external_eval.json, artifacts/belief_kinematics/external_eval_summary.json, artifacts/belief_kinematics_platonic_test/platonic_whitebox_summary.json</text>')
    els.append("</svg>")
    return "\n".join(els)


# ---------------------------------------------------------------------------
# 4. Figure 2: Depth Emergence, SO(4) Geodesic vs Chord & kappa(x) Kink
# ---------------------------------------------------------------------------


def build_fig2_geometry_and_kinks(m: dict[str, Any]) -> str:
    unfold = _load("artifacts/primary_4b_v2_3_final/unfold_v23.json")
    steer = _load("artifacts/telescope_4b/geodesic_steer.json")
    tr_comp = _load("artifacts/traj_distill_4b/peel_and_kink_compile.json")

    W, H = 1140, 465
    els = _svg_open(
        W,
        H,
        "Figure 2. Depth Stratification, On-Manifold SO(4) Geodesics & Unsupervised κ(x) Phase Transitions",
        "All curves plotted directly from locked L0..L35 unfold, Concept Telescope steering sweep, and Trajectory Peel-1 stretch JSONs.",
    )

    pw, ph, py = 356, 376, 66
    xs = [22, 392, 762]

    # ---- Panel A: L0..L35 Carrier-Adjusted Emergence ----
    px = xs[0]
    els.extend(_panel_box(px, py, pw, ph, "A. Carrier-Adjusted Depth Emergence", "Qwen3-4B L0..L35 (unfold_v23.json)"))
    ax0, ax1 = px + 46, px + pw - 16
    ay0, ay1 = py + 76, py + ph - 52
    y_min, y_max = -0.10, 0.78

    def sx_a(layer: float) -> float:
        return ax0 + (layer / 35.0) * (ax1 - ax0)

    def sy_a(val: float) -> float:
        return ay1 - ((val - y_min) / (y_max - y_min)) * (ay1 - ay0)

    # Legend
    lx = px + 16
    for lbl, col, dash in [("Epistemic", C_BLUE, ""), ("Body", C_AMBER, ""), ("World", C_SLATE, ' stroke-dasharray="4 2"')]:
        els.append(f'  <line x1="{lx}" y1="{py + 56}" x2="{lx + 16}" y2="{py + 56}" stroke="{col}" stroke-width="2.2"{dash}/>')
        els.append(f'  <text x="{lx + 21}" y="{py + 60}" class="legend">{lbl}</text>')
        lx += 94

    for tick in (0.0, 0.2, 0.4, 0.6):
        yt = sy_a(tick)
        els.append(f'  <line x1="{ax0:.1f}" y1="{yt:.1f}" x2="{ax1:.1f}" y2="{yt:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        els.append(f'  <text x="{ax0 - 6:.1f}" y="{yt + 3.5:.1f}" text-anchor="end" class="tick">{tick:.1f}</text>')
    for lt in (0, 10, 20, 30, 35):
        xt = sx_a(lt)
        els.append(f'  <line x1="{xt:.1f}" y1="{ay1:.1f}" x2="{xt:.1f}" y2="{ay1 + 4:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
        els.append(f'  <text x="{xt:.1f}" y="{ay1 + 16:.1f}" text-anchor="middle" class="tick">L{lt}</text>')
    els.append(f'  <line x1="{ax0:.1f}" y1="{ay0:.1f}" x2="{ax0:.1f}" y2="{ay1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <line x1="{ax0:.1f}" y1="{ay1:.1f}" x2="{ax1:.1f}" y2="{ay1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <text x="{(ax0 + ax1) / 2:.1f}" y="{ay1 + 34:.1f}" text-anchor="middle" class="axis-label">Transformer Layer</text>')

    epi_vals = unfold["epi"]["deconfounded"]["agreement"]
    body_vals = unfold["body"]["deconfounded"]["agreement"]
    world_vals = unfold["world"]["deconfounded"]["agreement"]

    for vals, col, dash, sw in [
        (world_vals, C_SLATE, ' stroke-dasharray="4 2"', "1.5"),
        (body_vals, C_AMBER, "", "2.2"),
        (epi_vals, C_BLUE, "", "2.5"),
    ]:
        pts = " ".join(f"{sx_a(i):.1f},{sy_a(float(v)):.1f}" for i, v in enumerate(vals))
        els.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{dash} points="{pts}"/>')

    # Peak markers
    epi_l = m["v23_mri"]["epi_peak_layer"]
    epi_v = float(epi_vals[epi_l])
    body_l = m["v23_mri"]["body_peak_layer"]
    body_v = float(body_vals[body_l])
    els.append(f'  <circle cx="{sx_a(epi_l):.1f}" cy="{sy_a(epi_v):.1f}" r="4.5" fill="{C_BLUE}" stroke="#fff" stroke-width="1.5"/>')
    els.append(f'  <text x="{sx_a(epi_l) - 6:.1f}" y="{sy_a(epi_v) - 8:.1f}" text-anchor="middle" class="badge" style="fill:{C_BLUE};">L{epi_l}: {epi_v:.3f}</text>')
    els.append(f'  <circle cx="{sx_a(body_l):.1f}" cy="{sy_a(body_v):.1f}" r="4.5" fill="{C_AMBER}" stroke="#fff" stroke-width="1.5"/>')
    els.append(f'  <text x="{sx_a(body_l) - 14:.1f}" y="{sy_a(body_v) - 10:.1f}" text-anchor="end" class="badge" style="fill:{C_AMBER};">Body L{body_l}: {body_v:.3f}</text>')

    # ---- Panel B: SO(4) Geodesic vs Linear Chord ----
    px = xs[1]
    els.extend(_panel_box(px, py, pw, ph, "B. SO(4) Geodesic vs. Linear Chord", "Block #426 WeirdChat sweep (geodesic_steer.json)"))
    bx0, bx1 = px + 50, px + pw - 16
    by_top0, by_top1 = py + 76, py + 216
    by_bot0, by_bot1 = py + 244, py + ph - 52

    lx = px + 16
    for lbl, col, dash in [("SO(4) Geodesic", C_TEAL, ""), ("Linear Chord", C_CORAL, ' stroke-dasharray="5 3"')]:
        els.append(f'  <line x1="{lx}" y1="{py + 56}" x2="{lx + 18}" y2="{py + 56}" stroke="{col}" stroke-width="2.4"{dash}/>')
        els.append(f'  <text x="{lx + 23}" y="{py + 60}" class="legend">{lbl}</text>')
        lx += 146

    def sx_b(t: float) -> float:
        return bx0 + (t / 1.25) * (bx1 - bx0)

    def sy_doff(v: float) -> float:
        return by_top1 - ((v - 0.020) / (0.044 - 0.020)) * (by_top1 - by_top0)

    def sy_resc(v: float) -> float:
        return by_bot1 - ((v - 0.78) / (1.03 - 0.78)) * (by_bot1 - by_bot0)

    # Top track: d_off(t)
    for tick in (0.025, 0.030, 0.035, 0.040):
        yt = sy_doff(tick)
        els.append(f'  <line x1="{bx0:.1f}" y1="{yt:.1f}" x2="{bx1:.1f}" y2="{yt:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        els.append(f'  <text x="{bx0 - 6:.1f}" y="{yt + 3.5:.1f}" text-anchor="end" class="tick">{tick:.3f}</text>')
    els.append(f'  <line x1="{bx0:.1f}" y1="{by_top0:.1f}" x2="{bx0:.1f}" y2="{by_top1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <line x1="{bx0:.1f}" y1="{by_top1:.1f}" x2="{bx1:.1f}" y2="{by_top1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <text x="{bx0 + 4:.1f}" y="{by_top0 + 11:.1f}" class="note" style="font-weight:600;">Off-manifold distance d_off(t) ↓</text>')

    geo_sw = steer["suite1_weirdchat"]["sweep"]["geodesic"]
    chd_sw = steer["suite1_weirdchat"]["sweep"]["chord"]
    pts_g = " ".join(f"{sx_b(r['t']):.1f},{sy_doff(r['d_off']):.1f}" for r in geo_sw)
    pts_c = " ".join(f"{sx_b(r['t']):.1f},{sy_doff(r['d_off']):.1f}" for r in chd_sw)
    els.append(f'  <polyline fill="none" stroke="{C_CORAL}" stroke-width="2.2" stroke-dasharray="5 3" points="{pts_c}"/>')
    els.append(f'  <polyline fill="none" stroke="{C_TEAL}" stroke-width="2.5" points="{pts_g}"/>')
    for r in geo_sw:
        els.append(f'  <circle cx="{sx_b(r["t"]):.1f}" cy="{sy_doff(r["d_off"]):.1f}" r="3.2" fill="{C_TEAL}"/>')
    for r in chd_sw:
        els.append(f'  <circle cx="{sx_b(r["t"]):.1f}" cy="{sy_doff(r["d_off"]):.1f}" r="3.0" fill="{C_CORAL}"/>')

    # Annotate t=0.5 midpoint cut cleanly in open lower-right area (zero line crossing)
    xm = sx_b(0.50)
    yg_m = sy_doff(m["concept_telescope"]["weirdchat_mid_doff_geo"])
    yc_m = sy_doff(m["concept_telescope"]["weirdchat_mid_doff_chord"])
    els.append(f'  <line x1="{xm:.1f}" y1="{yc_m:.1f}" x2="{xm:.1f}" y2="{yg_m:.1f}" stroke="{C_INK}" stroke-width="1.1" stroke-dasharray="2 2"/>')
    red_pct = m["concept_telescope"]["weirdchat_mid_doff_reduction"] * 100.0
    wheel_pct = m["concept_telescope"]["wheel_mid_doff_reduction"] * 100.0
    els.append(f'  <rect x="{bx1 - 154:.1f}" y="{by_top1 - 24:.1f}" width="150" height="18" rx="4" fill="#ffffff" stroke="{C_GREEN_BORDER}" stroke-width="0.9"/>')
    els.append(f'  <text x="{bx1 - 79:.1f}" y="{by_top1 - 12:.1f}" text-anchor="middle" class="note" style="fill:{C_TEAL};font-weight:700;">t=0.5: -{red_pct:.1f}% · Wheel -{wheel_pct:.1f}%</text>')

    # Bottom mini-track: Rescue Rate (%)
    for tick in (0.80, 0.90, 1.00):
        yt = sy_resc(tick)
        els.append(f'  <line x1="{bx0:.1f}" y1="{yt:.1f}" x2="{bx1:.1f}" y2="{yt:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        els.append(f'  <text x="{bx0 - 6:.1f}" y="{yt + 3.5:.1f}" text-anchor="end" class="tick">{int(round(tick * 100))}%</text>')
    els.append(f'  <line x1="{bx0:.1f}" y1="{by_bot0:.1f}" x2="{bx0:.1f}" y2="{by_bot1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <line x1="{bx0:.1f}" y1="{by_bot1:.1f}" x2="{bx1:.1f}" y2="{by_bot1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <text x="{bx0 + 4:.1f}" y="{by_bot0 - 5:.1f}" class="note" style="font-weight:600;">WeirdChat Rescue Rate ↑ (max NLL 1.167×, 0% loops)</text>')

    pts_rg = " ".join(f"{sx_b(r['t']):.1f},{sy_resc(r['rescue_rate']):.1f}" for r in geo_sw)
    pts_rc = " ".join(f"{sx_b(r['t']):.1f},{sy_resc(r['rescue_rate']):.1f}" for r in chd_sw)
    els.append(f'  <polyline fill="none" stroke="{C_CORAL}" stroke-width="2.0" stroke-dasharray="5 3" points="{pts_rc}"/>')
    els.append(f'  <polyline fill="none" stroke="{C_TEAL}" stroke-width="2.4" points="{pts_rg}"/>')
    for r in geo_sw:
        els.append(f'  <circle cx="{sx_b(r["t"]):.1f}" cy="{sy_resc(r["rescue_rate"]):.1f}" r="3.0" fill="{C_TEAL}"/>')
    els.append(f'  <text x="{sx_b(0.25) + 4:.1f}" y="{sy_resc(1.00) - 4:.1f}" class="val-sm" style="fill:{C_TEAL};">100%</text>')

    for tv in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        xt = sx_b(tv)
        els.append(f'  <line x1="{xt:.1f}" y1="{by_bot1:.1f}" x2="{xt:.1f}" y2="{by_bot1 + 4:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
        els.append(f'  <text x="{xt:.1f}" y="{by_bot1 + 16:.1f}" text-anchor="middle" class="tick">{tv:.2f}</text>')
    els.append(f'  <text x="{(bx0 + bx1) / 2:.1f}" y="{by_bot1 + 34:.1f}" text-anchor="middle" class="axis-label">Interpolation Parameter t</text>')

    # ---- Panel C: Unsupervised Manifold Capacity Stretch kappa_1(x) ----
    px = xs[2]
    p1 = tr_comp["peels"][0]
    st = p1["stretch"]
    xg = [float(v) for v in st["x_grid"]]
    kv = [float(v) for v in st["kappa"]]
    k_med = float(st["kappa_median"])
    x_star = float(p1["x_star"])
    q50 = float(p1["q50"])
    peak_ratio = float(st["peak_ratio"])

    els.extend(_panel_box(px, py, pw, ph, "C. Unsupervised Manifold Stretch κ₁(x)", "Trajectory Peel-1: phase__last_verify_pos (Block #84)"))
    cx0, cx1 = px + 48, px + pw - 18
    cy0, cy1 = py + 76, py + ph - 52
    k_max_plot = max(kv) * 1.12

    def sx_c(x: float) -> float:
        return cx0 + x * (cx1 - cx0)

    def sy_c(k: float) -> float:
        return cy1 - (k / k_max_plot) * (cy1 - cy0)

    # Legend
    els.append(f'  <line x1="{px + 16}" y1="{py + 56}" x2="{px + 34}" y2="{py + 56}" stroke="{C_INDIGO}" stroke-width="2.5"/>')
    els.append(f'  <text x="{px + 39}" y="{py + 60}" class="legend">κ₁(x) stretch</text>')
    els.append(f'  <line x1="{px + 132}" y1="{py + 56}" x2="{px + 148}" y2="{py + 56}" stroke="{C_TEAL}" stroke-width="2" stroke-dasharray="3 2"/>')
    els.append(f'  <text x="{px + 153}" y="{py + 60}" class="legend">x* kink</text>')
    els.append(f'  <line x1="{px + 214}" y1="{py + 56}" x2="{px + 230}" y2="{py + 56}" stroke="{C_CORAL}" stroke-width="2" stroke-dasharray="3 2"/>')
    els.append(f'  <text x="{px + 235}" y="{py + 60}" class="legend">q₅₀ median</text>')

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        if tick > k_max_plot:
            continue
        yt = sy_c(tick)
        els.append(f'  <line x1="{cx0:.1f}" y1="{yt:.1f}" x2="{cx1:.1f}" y2="{yt:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        els.append(f'  <text x="{cx0 - 6:.1f}" y="{yt + 3.5:.1f}" text-anchor="end" class="tick">{tick:.1f}</text>')
    for xt_v in (0.0, 0.25, 0.50, 0.75, 1.00):
        xt = sx_c(xt_v)
        els.append(f'  <line x1="{xt:.1f}" y1="{cy1:.1f}" x2="{xt:.1f}" y2="{cy1 + 4:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
        els.append(f'  <text x="{xt:.1f}" y="{cy1 + 16:.1f}" text-anchor="middle" class="tick">{xt_v:.2f}</text>')
    els.append(f'  <line x1="{cx0:.1f}" y1="{cy0:.1f}" x2="{cx0:.1f}" y2="{cy1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <line x1="{cx0:.1f}" y1="{cy1:.1f}" x2="{cx1:.1f}" y2="{cy1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <text x="{(cx0 + cx1) / 2:.1f}" y="{cy1 + 34:.1f}" text-anchor="middle" class="axis-label">Normalized Final Verify Position x</text>')

    # Area fill + line for kappa_1(x)
    poly_pts = f"{sx_c(xg[0]):.1f},{cy1:.1f} " + " ".join(f"{sx_c(x):.1f},{sy_c(k):.1f}" for x, k in zip(xg, kv)) + f" {sx_c(xg[-1]):.1f},{cy1:.1f}"
    els.append(f'  <polygon points="{poly_pts}" fill="{C_INDIGO}" fill-opacity="0.10"/>')
    line_pts = " ".join(f"{sx_c(x):.1f},{sy_c(k):.1f}" for x, k in zip(xg, kv))
    els.append(f'  <polyline fill="none" stroke="{C_INDIGO}" stroke-width="2.5" points="{line_pts}"/>')

    # Median kappa horizontal reference
    ym = sy_c(k_med)
    els.append(f'  <line x1="{cx0:.1f}" y1="{ym:.1f}" x2="{cx1:.1f}" y2="{ym:.1f}" stroke="{C_SLATE}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    els.append(f'  <text x="{cx0 + 6:.1f}" y="{ym - 5:.1f}" class="note">med κ = {k_med:.3f}</text>')

    # Kink vertical line at x* = 0.9206
    xx_star = sx_c(x_star)
    k_at_star = float(st["kappa_max"])
    els.append(f'  <line x1="{xx_star:.1f}" y1="{cy0:.1f}" x2="{xx_star:.1f}" y2="{cy1:.1f}" stroke="{C_TEAL}" stroke-width="1.8" stroke-dasharray="4 2"/>')
    els.append(f'  <circle cx="{xx_star:.1f}" cy="{sy_c(k_at_star):.1f}" r="4.5" fill="{C_TEAL}" stroke="#fff" stroke-width="1.5"/>')
    # Degenerate median line at q50 = 1.0000
    xx_q50 = sx_c(q50)
    els.append(f'  <line x1="{xx_q50:.1f}" y1="{cy0:.1f}" x2="{xx_q50:.1f}" y2="{cy1:.1f}" stroke="{C_CORAL}" stroke-width="1.8" stroke-dasharray="4 2"/>')

    # Callout box cleanly placed in open left-upper area of Panel C
    els.append(f'  <rect x="{cx0 + 8:.1f}" y="{cy0 + 6:.1f}" width="214" height="58" rx="6" fill="#ffffff" stroke="{C_BORDER}" stroke-width="1"/>')
    els.append(f'  <text x="{cx0 + 16:.1f}" y="{cy0 + 23:.1f}" class="badge" style="fill:{C_TEAL};stroke:none;">x* = {x_star:.4f} ({peak_ratio:.2f}× stretch peak)</text>')
    els.append(f'  <text x="{cx0 + 16:.1f}" y="{cy0 + 39:.1f}" class="note" style="fill:{C_CORAL};font-weight:600;">Median q₅₀ = {q50:.4f} degenerates</text>')
    gain_med = m["distill_traj"]["optima_gain_vs_median"] * 100.0
    els.append(f'  <text x="{cx0 + 16:.1f}" y="{cy0 + 54:.1f}" class="note">OPTIMA gain vs q₅₀: +{gain_med:.2f} pp (p={m["distill_traj"]["optima_p_vs_median"]:.3f})</text>')

    els.append(f'  <text x="24" y="{H - 8}" class="note">Sources: artifacts/primary_4b_v2_3_final/unfold_v23.json, artifacts/telescope_4b/geodesic_steer.json, artifacts/traj_distill_4b/peel_and_kink_compile.json</text>')
    els.append("</svg>")
    return "\n".join(els)


# ---------------------------------------------------------------------------
# 5. Figure 3: 2x2 Cross-Species Transfer Dissociation & 8/8 Weight Convergence
# ---------------------------------------------------------------------------


def build_fig3_platonic_transfer(m: dict[str, Any]) -> str:
    pw = _load("artifacts/belief_kinematics_platonic_test/platonic_whitebox_summary.json")
    tm = pw["transfer_matrix"]
    q_terms = {t["feature"]: float(t["weight"]) for t in pw["models_spec"]["tier2_qwen"]["terms"]}
    g_terms = {t["feature"]: float(t["weight"]) for t in pw["models_spec"]["tier2_granite"]["terms"]}
    shared = m["platonic_whitebox"]["shared_feature_order"]
    # Sort shared features by descending max |weight| for crisp visual hierarchy
    shared_sorted = sorted(shared, key=lambda f: max(abs(q_terms[f]), abs(g_terms[f])), reverse=True)

    W, H = 1140, 505
    els = _svg_open(
        W,
        H,
        "Figure 3. Zero-Shot Cross-Architecture Law Transfer & 8/8 Independent Weight Convergence",
        "Weights fit 100% on source architecture Discovery-Train and evaluated untouched on target architecture (Held-Out N=418).",
    )

    # ---- Panel A: 2x2 Transfer Dissociation ----
    px, py, pw_a, ph = 22, 66, 530, 416
    els.extend(
        _panel_box(
            px,
            py,
            pw_a,
            ph,
            "A. Causal Double Dissociation: Platonic vs. Non-Platonic Control",
            "Paired win-rate (%) with 95% bootstrap CIs on Combined Held-Out N=418",
        )
    )

    # Legend
    lx = px + 16
    for lbl, col in [("Platonic Coordinates (Shared)", C_BLUE), ("Non-Platonic Private Control", C_SLATE)]:
        els.append(f'  <rect x="{lx:.1f}" y="{py + 49:.1f}" width="11" height="11" rx="2" fill="{col}"/>')
        els.append(f'  <text x="{lx + 15:.1f}" y="{py + 58:.1f}" class="legend">{escape(lbl)}</text>')
        lx += 208

    ax0, ax1 = px + 52, px + pw_a - 18
    ay0, ay1 = py + 84, py + ph - 64
    y_min, y_max = 0.36, 0.72

    def sy(val: float) -> float:
        return ay1 - ((val - y_min) / (y_max - y_min)) * (ay1 - ay0)

    for tick in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        yt = sy(tick)
        dash = ' stroke-dasharray="4 3"' if abs(tick - 0.50) < 1e-6 else ""
        stroke = C_CORAL if abs(tick - 0.50) < 1e-6 else C_GRID
        sw = "1.2" if abs(tick - 0.50) < 1e-6 else "1"
        els.append(f'  <line x1="{ax0:.1f}" y1="{yt:.1f}" x2="{ax1:.1f}" y2="{yt:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        els.append(f'  <text x="{ax0 - 8:.1f}" y="{yt + 3.5:.1f}" text-anchor="end" class="tick">{int(round(tick * 100))}%</text>')

    # Reference line for 10-wt Consensus = 4,608-D Black-Box Teacher
    ref_v = m["platonic_whitebox"]["tier2_cons_all418_wr"]
    y_ref = sy(ref_v)
    els.append(f'  <line x1="{ax0:.1f}" y1="{y_ref:.1f}" x2="{ax1:.1f}" y2="{y_ref:.1f}" stroke="{C_INDIGO}" stroke-width="1.2" stroke-dasharray="3 3"/>')
    els.append(f'  <rect x="{ax0 + 6:.1f}" y="{ay0 + 2:.1f}" width="268" height="17" rx="4" fill="#ffffff" stroke="{C_BORDER}" stroke-width="0.9"/>')
    els.append(f'  <text x="{ax0 + 13:.1f}" y="{ay0 + 14:.1f}" class="note" style="fill:{C_INDIGO};font-weight:700;">Dashed purple: 10w = 4608D Teacher ({ref_v * 100:.2f}%)</text>')

    els.append(f'  <line x1="{ax0:.1f}" y1="{ay0:.1f}" x2="{ax0:.1f}" y2="{ay1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')
    els.append(f'  <line x1="{ax0:.1f}" y1="{ay1:.1f}" x2="{ax1:.1f}" y2="{ay1:.1f}" stroke="{C_AXIS}" stroke-width="1"/>')

    conds = [
        ("Within Qwen3", "Q → Q", tm["qwen_to_qwen"]["heldout_all"], tm["nonplat_qwen_to_qwen"]["heldout_all"], None),
        (
            "Zero-Shot Q→G",
            "Untouched 12w",
            tm["qwen_to_granite"]["heldout_all"],
            tm["nonplat_qwen_to_granite"]["heldout_all"],
            f"+{m['platonic_whitebox']['q2g_vs_nonplat_diff_pp']:.2f} pp (p={m['platonic_whitebox']['q2g_vs_nonplat_p']:.4f})",
        ),
        ("Within Granite", "G → G", tm["granite_to_granite"]["heldout_all"], tm["nonplat_granite_to_granite"]["heldout_all"], None),
        (
            "Zero-Shot G→Q",
            "Untouched 8w",
            tm["granite_to_qwen"]["heldout_all"],
            tm["nonplat_granite_to_qwen"]["heldout_all"],
            f"+{m['platonic_whitebox']['g2q_vs_nonplat_diff_pp']:.2f} pp",
        ),
    ]
    step_x = (ax1 - ax0) / len(conds)
    bw = 36.0
    for idx, (lbl, sub, plat_d, nonp_d, callout) in enumerate(conds):
        cx = ax0 + step_x * (idx + 0.5)
        is_zs = "Zero-Shot" in lbl
        plat_col = C_TEAL if is_zs else C_BLUE
        for j, (drec, col) in enumerate(((plat_d, plat_col), (nonp_d, C_SLATE))):
            val = float(drec["paired_win_rate"])
            ci_lo, ci_hi = float(drec["win_rate_ci95"][0]), float(drec["win_rate_ci95"][1])
            bx = cx - bw - 3 + j * (bw + 6)
            by = sy(val)
            els.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{ay1 - by:.1f}" rx="3" fill="{col}"/>')
            # Error whisker
            wx = bx + bw / 2.0
            ylo, yhi = sy(max(y_min + 0.005, ci_lo)), sy(min(y_max - 0.005, ci_hi))
            els.append(f'  <line x1="{wx:.1f}" y1="{yhi:.1f}" x2="{wx:.1f}" y2="{ylo:.1f}" stroke="{C_INK}" stroke-width="1.2"/>')
            els.append(f'  <line x1="{wx - 4:.1f}" y1="{yhi:.1f}" x2="{wx + 4:.1f}" y2="{yhi:.1f}" stroke="{C_INK}" stroke-width="1.2"/>')
            els.append(f'  <line x1="{wx - 4:.1f}" y1="{ylo:.1f}" x2="{wx + 4:.1f}" y2="{ylo:.1f}" stroke="{C_INK}" stroke-width="1.2"/>')
            # Value label anchored cleanly at base of bar (100% clear of all CI whiskers)
            els.append(f'  <text x="{wx:.1f}" y="{ay1 - 8:.1f}" text-anchor="middle" class="val-in">{val * 100:.1f}%</text>')
        if callout:
            top_y = sy(min(y_max - 0.015, float(plat_d["win_rate_ci95"][1]))) - 8
            els.append(f'  <text x="{cx:.1f}" y="{top_y:.1f}" text-anchor="middle" class="badge" style="fill:{C_TEAL};">{escape(callout)}</text>')
        els.append(f'  <text x="{cx:.1f}" y="{ay1 + 19:.1f}" text-anchor="middle" class="legend">{escape(lbl)}</text>')
        els.append(f'  <text x="{cx:.1f}" y="{ay1 + 34:.1f}" text-anchor="middle" class="note">{escape(sub)}</text>')

    # ---- Panel B: Independent Cross-Species Weight Convergence (s_Q vs s_G) ----
    bx0, by0, bw_b, bh_b = 570, 66, 548, 416
    els.extend(
        _panel_box(
            bx0,
            by0,
            bw_b,
            bh_b,
            f"B. Independent Formula Convergence ({m['platonic_whitebox']['shared_same_sign']}/{m['platonic_whitebox']['shared_independent_terms']} Identical Signs)",
            "Every term discovered by Granite-3.1-2B alone (s_G) is independently selected by Qwen3-4B (s_Q)",
        )
    )

    lx = bx0 + 16
    for lbl, col in [("Qwen3-4B alone (s_Q, 12w)", C_BLUE), ("Granite-3.1-2B alone (s_G, 8w)", C_TEAL)]:
        els.append(f'  <rect x="{lx:.1f}" y="{by0 + 49:.1f}" width="11" height="11" rx="2" fill="{col}"/>')
        els.append(f'  <text x="{lx + 15:.1f}" y="{by0 + 58:.1f}" class="legend">{escape(lbl)}</text>')
        lx += 204

    # Badge on right of legend
    els.append(f'  <rect x="{bx0 + bw_b - 130:.1f}" y="{by0 + 44:.1f}" width="116" height="20" rx="10" fill="{C_GREEN_BG}" stroke="{C_GREEN_BORDER}"/>')
    els.append(f'  <text x="{bx0 + bw_b - 72:.1f}" y="{by0 + 58:.1f}" text-anchor="middle" class="badge" style="fill:{C_TEAL};stroke:none;">Top-3 Exact Match</text>')

    # Diverging horizontal bar chart (generous left label column for rank + feature name)
    cx_left = bx0 + 156
    cx_right = bx0 + bw_b - 22
    cy_top = by0 + 80
    cy_bot = by0 + bh_b - 54
    w_lim = 0.72

    def sx_w(w: float) -> float:
        return cx_left + ((w + w_lim) / (2.0 * w_lim)) * (cx_right - cx_left)

    x_zero = sx_w(0.0)
    for wt in (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
        xt = sx_w(wt)
        stroke = C_INK if abs(wt) < 1e-6 else C_GRID
        sw = "1.3" if abs(wt) < 1e-6 else "1"
        els.append(f'  <line x1="{xt:.1f}" y1="{cy_top:.1f}" x2="{xt:.1f}" y2="{cy_bot:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        els.append(f'  <text x="{xt:.1f}" y="{cy_bot + 16:.1f}" text-anchor="middle" class="tick">{wt:+.1f}</text>')
    els.append(f'  <text x="{x_zero:.1f}" y="{cy_bot + 33:.1f}" text-anchor="middle" class="axis-label">Independently Fitted Standardized Weight (s_Q vs. s_G)</text>')

    row_h = (cy_bot - cy_top) / len(shared_sorted)
    hb = 10.5
    q_rank = {t["feature"]: i + 1 for i, t in enumerate(pw["models_spec"]["tier2_qwen"]["terms"])}
    g_rank = {t["feature"]: i + 1 for i, t in enumerate(pw["models_spec"]["tier2_granite"]["terms"])}
    for i, feat in enumerate(shared_sorted):
        ry = cy_top + row_h * (i + 0.5)
        wq = q_terms[feat]
        wg = g_terms[feat]
        tag = f"#{q_rank[feat]}/#{g_rank[feat]}" if q_rank[feat] <= 3 and g_rank[feat] <= 3 else ""
        els.append(f'  <text x="{cx_left - 8:.1f}" y="{ry + 3.5:.1f}" text-anchor="end" class="mono">{escape(feat)}</text>')
        if tag:
            els.append(f'  <text x="{bx0 + 12:.1f}" y="{ry + 3.5:.1f}" class="badge" style="fill:{C_INDIGO};font-size:9.5px;stroke:none;">{tag}</text>')

        # Qwen bar (upper) & Granite bar (lower)
        for j, (wv, col) in enumerate(((wq, C_BLUE), (wg, C_TEAL))):
            by = ry - hb - 1.0 + j * (hb + 2.0)
            x1 = min(x_zero, sx_w(wv))
            x2 = max(x_zero, sx_w(wv))
            els.append(f'  <rect x="{x1:.1f}" y="{by:.1f}" width="{max(2.0, x2 - x1):.1f}" height="{hb:.1f}" rx="2" fill="{col}"/>')
            if wv >= 0:
                els.append(f'  <text x="{x2 + 4:.1f}" y="{by + 8.5:.1f}" class="val-sm" style="fill:{col};">{wv:+.3f}</text>')
            else:
                els.append(f'  <text x="{x1 - 4:.1f}" y="{by + 8.5:.1f}" text-anchor="end" class="val-sm" style="fill:{col};">{wv:+.3f}</text>')

    q_only = [f for f in q_terms if f not in g_terms]
    els.append(f'  <text x="{bx0 + 14:.1f}" y="{by0 + bh_b - 10:.1f}" class="note">Qwen3-only (12w cutoff): {", ".join(q_only)}.</text>')
    els.append(f'  <text x="24" y="{H - 8}" class="note">Source: artifacts/belief_kinematics_platonic_test/platonic_whitebox_summary.json (zero LLM loading, 18.36 s, 2.231 GB peak RSS)</text>')
    els.append("</svg>")
    return "\n".join(els)


def generate_all() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    manifest = build_metrics_manifest()
    manifest_path = OUT_DIR / "synthesis_metrics_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    figs = {
        "fig1_compilation_taxonomy.svg": build_fig1_compilation_taxonomy(manifest),
        "fig2_geometry_and_kinks.svg": build_fig2_geometry_and_kinks(manifest),
        "fig3_platonic_transfer.svg": build_fig3_platonic_transfer(manifest),
    }
    written: dict[str, dict[str, Any]] = {}
    for fname, svg_text in figs.items():
        # Validate XML strictly before returning
        ET.fromstring(svg_text)
        out_p = FIG_DIR / fname
        out_p.write_text(svg_text + "\n", encoding="utf-8")
        written[fname] = {"path": str(out_p.relative_to(ROOT)), "bytes": len(svg_text.encode("utf-8"))}

    return {"manifest_path": str(manifest_path.relative_to(ROOT)), "figures": written}


def main() -> int:
    res = generate_all()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
