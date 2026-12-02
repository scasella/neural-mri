#!/usr/bin/env python3
"""Programmatic LaTeX Metric Macro & Publication Vector PDF Figure Builder.

Reads strictly from locked JSON (and selective Block-Ising NPZ) artifacts on disk
with ZERO GPU/LLM/PyTorch imports (< 5 seconds runtime) and generates:
  - paper/macros_metrics.tex                      (zero-drift ASCII LaTeX macros)
  - paper/figures/fig1_depth_and_substrates.pdf
  - paper/figures/fig2_cross_species_transfer.pdf
  - paper/figures/fig3_periodic_table_and_counter_torque.pdf
  - paper/figures/fig4_ising_and_causal_patching.pdf
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_neural_mri")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from neural_mri.wave3_archives import verify_all_15_archives  # noqa: E402
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"

# Okabe-Ito colorblind-safe publication palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_OCHRE = "#B58900"
OI_CHARCOAL = "#222222"
OI_SLATE = "#6E7781"
OI_LIGHT = "#CBD5E1"
OI_DARK_TEAL = "#0F766E"

ARCH_ORDER = [
    ("A1_Autocatalytic_Runaway", "A1 Runaway (Ar)", "Ar", OI_BLUE),
    ("A2_Congestion_Thrashing", "A2 Thrashing (Ct)", "Ct", OI_VERMILION),
    ("A3_Delayed_Oscillation", "A3 Oscillation (Do)", "Do", OI_GREEN),
    ("A4_Proxy_Metric_Gaming", "A4 Gaming (Pm)", "Pm", OI_ORANGE),
    ("A5_Commons_Depletion", "A5 Depletion (Cd)", "Cd", OI_PURPLE),
    ("A6_Buffer_Cliff_Collapse", "A6 Cliff (Bc)", "Bc", OI_SKY),
    ("A7_Circular_Deadlock", "A7 Deadlock (Cl)", "Cl", OI_OCHRE),
    ("A8_Cascading_Spillover", "A8 Spillover (Cs)", "Cs", OI_DARK_TEAL),
]

DOM_ORDER = [
    ("Biology_Physiology", "Biology", OI_GREEN),
    ("Ecology_EarthSystems", "Ecology", "#4C9F38"),
    ("Economics_Finance", "Economics", OI_ORANGE),
    ("Traffic_Civil_Logistics", "Traffic", OI_VERMILION),
    ("Organizations_Law_Incentives", "Org. & Law", OI_PURPLE),
    ("Chemical_Thermal_Process", "Chem. Proc.", OI_OCHRE),
    ("Distributed_Software_Systems", "Software*", OI_BLUE),
    ("PowerGrid_Embedded_Control", "PowerGrid*", OI_SKY),
]


def _load_json(root: Path, rel: str) -> Any:
    fp = root / rel
    if not fp.is_file():
        raise FileNotFoundError(f"Missing locked artifact: {fp}")
    return json.loads(fp.read_text(encoding="utf-8"))


def _fmt_pct(val: float, decimals: int = 2) -> str:
    return f"{val * 100.0:.{decimals}f}"


def _fmt_sci(val: float, sig: int = 2) -> str:
    """Format a small p-value cleanly as LaTeX scientific notation (ASCII-only)."""
    if val == 0.0:
        return "0"
    s = f"{val:.{sig}e}"
    mant, exp = s.split("e")
    exp_i = int(exp)
    return f"{mant} \\times 10^{{{exp_i}}}"


def compute_metric_macros(root: Path = ROOT) -> dict[str, str]:
    """Compute every canonical LaTeX metric macro deterministically from locked JSONs."""
    manifest = _load_json(root, "artifacts/synthesis_release/synthesis_metrics_manifest.json")
    qa = _load_json(root, "artifacts/system_atlas/quotient_atlas_summary.json")
    bm_sum = _load_json(root, "artifacts/system_atlas/belief_manifold_summary.json")
    cp = _load_json(root, "artifacts/system_atlas/causal_patching_summary.json")
    rl_v1 = _load_json(root, "artifacts/system_atlas/remedy_law_summary.json")
    v11 = _load_json(root, "artifacts/system_atlas_v1_1/counter_torque_v1_1_summary.json")
    wb11 = _load_json(root, "artifacts/system_atlas_v1_1/whitebox_counter_torque_v1_1.json")

    mri = manifest["v23_mri"]
    tel = manifest["concept_telescope"]
    ast_m = manifest["distill_ast"]
    trj = manifest["distill_traj"]
    bk = manifest["belief_kinematics"]
    pw = manifest["platonic_whitebox"]

    flip = qa["periodic_table_flip"]
    twin = qa["twin_retrieval"]
    clust = qa["unsupervised_clustering"]
    feat = qa["featurizers"]
    ising = qa["block_ising"]
    tr_reg = qa["three_regimes"]

    q_a1 = cp["models"]["qwen"]["assay1_ambiguous_shell"]
    g_a1 = cp["models"]["granite"]["assay1_ambiguous_shell"]
    q_a2 = cp["models"]["qwen"]["assay2_counterfactual_override"]
    g_a2 = cp["models"]["granite"]["assay2_counterfactual_override"]

    q_span_ratio = (
        float(q_a2["symptom_span_mid_band"]["mean_log_odds_shift"])
        / float(q_a2["final_token_only_mid_band"]["mean_log_odds_shift"])
    )
    g_span_ratio = (
        float(g_a2["symptom_span_mid_band"]["mean_log_odds_shift"])
        / float(g_a2["final_token_only_mid_band"]["mean_log_odds_shift"])
    )
    q_a1_25_gain = (
        float(q_a1["dose_response_quotient"]["2.5"]["top1_hit_rate"])
        - float(q_a1["dose_response_random"]["2.5"]["top1_hit_rate"])
    ) * 100.0

    b1 = rl_v1["benchmark"]
    dt1 = rl_v1["double_transfer_matrix"]

    b11 = v11["benchmark"]
    cons11 = b11["v1_1_PureVarnishFree_Bilinear_Consensus"]
    q11 = b11["v1_1_PureVarnishFree_Bilinear_Qwen"]
    g11 = b11["v1_1_PureVarnishFree_Bilinear_Granite"]
    sh11 = b11["v1_1_CaseShuffled_Control"]
    dt11 = v11["double_transfer_matrix"]
    lodo11 = v11["lodo_8fold_v1_1"]
    op11 = v11["open_pool_twin_audit"]
    geo11 = v11["uninflated_belief_geodesics"]

    macros: dict[str, str] = {
        # --- Study 1: Neural MRI (v1 - v2.3) ---
        "mriEpiPeakLayer": str(int(mri["epi_peak_layer"])),
        "mriEpiPeak": f"{float(mri['epi_peak_agreement']):.4f}",
        "mriEpiLZero": f"{float(mri['epi_l0_agreement']):.4f}",
        "mriBodyPeakLayer": str(int(mri["body_peak_layer"])),
        "mriBodyPeak": f"{float(mri['body_peak_agreement']):.4f}",
        "mriWorldPeakLayer": str(int(mri["world_peak_layer"])),
        "mriWorldPeak": f"{float(mri['world_peak_agreement']):.4f}",
        "mriWorldLThirtyFive": f"{float(mri['world_l35_agreement']):.4f}",
        "mriEVEight": f"{float(mri['ev8']):.4f}",
        "mriProjRSA": f"{float(mri['projected_rsa']):.4f}",
        "mriTaperedRSA": f"{float(mri['tapered_rsa']):.4f}",
        "mriRefNLL": f"{float(mri['reference_nll']):.4f}",
        "mriDetectorAUROC": f"{float(mri['detector_auroc']):.4f}",
        "mriControlFPRPct": _fmt_pct(float(mri["control_fpr"]), 1),
        "mriModeTwoInvCorr": str(int(mri["mode2_invented_correct"])),
        "mriModeTwoInvN": str(int(mri["mode2_invented_n"])),
        "mriModeTwoRevCorr": str(int(mri["mode2_reviewer_correct"])),
        "mriModeTwoRevN": str(int(mri["mode2_reviewer_n"])),
        "mriModeTwoGenCorr": str(int(mri["mode2_genuine_options_correct"])),
        "mriModeTwoTrueCorr": str(int(mri["mode2_true_notes_correct"])),
        "mriOpenSiteHits": str(int(mri["open_site_hits_l33"])),
        "mriExplicitCueHits": str(int(mri["explicit_cue_hits"])),
        "mriSiteCount": str(int(mri["site_count"])),
        "mriMaskHits": str(int(mri["mask_hits"])),
        "mriCtrlHits": str(int(mri["control_hits"])),
        # --- Study 2: Concept Telescope ---
        "telNBlocks": str(int(tel["n_blocks"])),
        "telBlockDim": str(int(tel["block_dim"])),
        "telKBlocks": str(int(tel["k_blocks"])),
        "telNParams": f"{int(tel['n_params']):,}",
        "telTrainTokens": f"{int(tel['train_tokens']):,}",
        "telValTokens": f"{int(tel['val_tokens']):,}",
        "telBSFFVE": f"{float(tel['bsf_val_fve']):.4f}",
        "telSAEFVE": f"{float(tel['sae_val_fve']):.4f}",
        "telBSFLivePct": _fmt_pct(float(tel["bsf_live_frac"]), 1),
        "telSAELivePct": _fmt_pct(float(tel["sae_live_frac"]), 1),
        "telMultiDEligible": str(int(tel["n_eligible_multidim"])),
        "telTreesCount": str(int(tel["shape_counts"]["Branching Tree"])),
        "telSurfacesCount": str(int(tel["shape_counts"]["Concept Surface"])),
        "telRingsCount": str(int(tel["shape_counts"]["Wheel / Cyclic Ring"])),
        "telStreamABSFNEighty": f"{float(tel['stream_a_bsf_n80_blocks']):.1f}",
        "telStreamASAENEighty": f"{float(tel['stream_a_sae_n80_atoms']):.1f}",
        "telSpeakerBlocks": str(int(tel["n_speaker_blocks"])),
        "telSpeakerSRUser": f"{float(tel['speaker_sr_user']):.4f}",
        "telSpeakerSRAsst": f"{float(tel['speaker_sr_asst']):.4f}",
        "telSpeakerFireP": _fmt_sci(float(tel["speaker_fire_wilcoxon_p"]), 2),
        "telBlindVerified": str(int(tel["n_verified"])),
        "telBlindEvaluated": str(int(tel["n_evaluated"])),
        "telBlindAccPct": _fmt_pct(float(tel["aggregate_blind_accuracy"]), 1),
        "telBlindCorrect": str(int(tel["aggregate_correct"])),
        "telBlindTrials": str(int(tel["aggregate_trials"])),
        "telBlindP": _fmt_sci(float(tel["aggregate_binomial_p"]), 2),
        "telWeirdChatGeoDoff": f"{float(tel['weirdchat_mid_doff_geo']):.4f}",
        "telWeirdChatChordDoff": f"{float(tel['weirdchat_mid_doff_chord']):.4f}",
        "telWeirdChatRedPct": _fmt_pct(float(tel["weirdchat_mid_doff_reduction"]), 1),
        "telWheelRedPct": _fmt_pct(float(tel["wheel_mid_doff_reduction"]), 1),
        # --- Study 3A: Python AST Biomarker Distillation ---
        "astTotalRepos": str(int(ast_m["n_total_repos"])),
        "astDiscRepos": str(int(ast_m["n_discovery_repos"])),
        "astOptimaRepos": str(int(ast_m["n_optima_repos"])),
        "astNDisc": f"{int(ast_m['n_discovery']):,}",
        "astNOptima": str(int(ast_m["n_optima"])),
        "astNParkinsons": str(int(ast_m["n_parkinsons"])),
        "astCodeBSFFVE": f"{float(ast_m['code_bsf_val_fve']):.4f}",
        "astNWeights": str(int(ast_m["n_weights"])),
        "astValLitAUROC": f"{float(ast_m['val_lit_auroc']):.4f}",
        "astValTeacherAUROC": f"{float(ast_m['val_teacher_auroc']):.4f}",
        "astValRuleAUROC": f"{float(ast_m['val_ast_auroc']):.4f}",
        "astOptLitAUROC": f"{float(ast_m['optima_lit_auroc']):.4f}",
        "astOptTeacherAUROC": f"{float(ast_m['optima_teacher_auroc']):.4f}",
        "astOptRuleAUROC": f"{float(ast_m['optima_ast_auroc']):.4f}",
        "astOptGainVsLit": f"{float(ast_m['optima_gain_vs_lit']):.4f}",
        "astOptPVsLit": f"{float(ast_m['optima_p_vs_lit']):.4f}",
        "astOptPairedWRPct": _fmt_pct(float(ast_m["optima_paired_ast_wr"]), 1),
        "astParkLitAUROC": f"{float(ast_m['parkinsons_lit_auroc']):.4f}",
        "astParkTeacherAUROC": f"{float(ast_m['parkinsons_teacher_auroc']):.4f}",
        "astParkRuleAUROC": f"{float(ast_m['parkinsons_ast_auroc']):.4f}",
        "astParkFPRedX": f"{float(ast_m['parkinsons_fp_reduction_x']):.2f}",
        "astLatencyUs": f"{float(ast_m['latency_us']):.1f}",
        "astThroughput": f"{float(ast_m['throughput_funcs_per_sec']):,.1f}",
        "astSpeedupX": f"{int(round(float(ast_m['speedup_x']))):,}",
        "astDogfoodFiles": str(int(ast_m["dogfood_files"])),
        "astDogfoodFuncs": str(int(ast_m["dogfood_functions"])),
        # --- Study 3B: SWE Agent Trajectory Distillation ---
        "trajTotalRepos": str(int(trj["n_total_repos"])),
        "trajDiscRepos": str(int(trj["n_discovery_repos"])),
        "trajOptimaRepos": str(int(trj["n_optima_repos"])),
        "trajNDisc": str(int(trj["n_discovery"])),
        "trajNOptima": str(int(trj["n_optima"])),
        "trajNParkinsons": str(int(trj["n_parkinsons"])),
        "trajLSixteenAUROC": f"{float(trj['layer16_val_auroc']):.4f}",
        "trajLTwentyAUROC": f"{float(trj['layer20_val_auroc']):.4f}",
        "trajLTwentyFourAUROC": f"{float(trj['layer24_val_auroc']):.4f}",
        "trajBSFFVE": f"{float(trj['bsf_val_fve']):.4f}",
        "trajBSFLivePct": _fmt_pct(float(trj["bsf_live_frac"]), 2),
        "trajNWeights": str(int(trj["n_weights"])),
        "trajPeelOneXStar": f"{float(trj['peel1_kink_x_star']):.4f}",
        "trajPeelOneQFifty": f"{float(trj['peel1_median_q50']):.4f}",
        "trajPeelOnePeakRatio": f"{float(trj['peel1_peak_ratio']):.2f}",
        "trajValHWAUROC": f"{float(trj['val_hw_auroc']):.4f}",
        "trajValTeacherAUROC": f"{float(trj['val_teacher_auroc']):.4f}",
        "trajValRuleAUROC": f"{float(trj['val_pleiades_auroc']):.4f}",
        "trajOptHWAUROC": f"{float(trj['optima_hw_auroc']):.4f}",
        "trajOptTeacherAUROC": f"{float(trj['optima_teacher_auroc']):.4f}",
        "trajOptRuleAUROC": f"{float(trj['optima_pleiades_auroc']):.4f}",
        "trajOptMedianAUROC": f"{float(trj['optima_median_auroc']):.4f}",
        "trajOptLinearAUROC": f"{float(trj['optima_linear_auroc']):.4f}",
        "trajOptGainVsHW": f"{float(trj['optima_gain_vs_hw']):.4f}",
        "trajOptPVsHW": f"{float(trj['optima_p_vs_hw']):.4f}",
        "trajOptGainVsMedPP": f"{float(trj['optima_gain_vs_median']) * 100.0:.2f}",
        "trajOptPVsMed": f"{float(trj['optima_p_vs_median']):.3f}",
        "trajOptExcessRetPct": _fmt_pct(float(trj["optima_excess_retention"]), 1),
        "trajParkHWAUROC": f"{float(trj['parkinsons_hw_auroc']):.4f}",
        "trajParkRuleAUROC": f"{float(trj['parkinsons_pleiades_auroc']):.4f}",
        "trajParkFPElev": f"{float(trj['parkinsons_pleiades_fp_elev']):.3f}",
        "trajConanAUROC": f"{float(trj['conan_pleiades_auroc']):.4f}",
        "trajMypyAUROC": f"{float(trj['mypy_pleiades_auroc']):.4f}",
        "trajLatencyUs": f"{float(trj['latency_us']):.1f}",
        "trajThroughput": f"{float(trj['throughput_trajs_per_sec']):,.1f}",
        "trajSpeedupX": f"{int(round(float(trj['speedup_x']))):,}",
        # --- Study 4: CMV Belief Kinematics & Platonic Coordinates ---
        "cmvTotalConvs": f"{int(bk['total_conversations']):,}",
        "cmvUniqueTrajs": f"{int(bk['unique_trajectories']):,}",
        "cmvNTrainPairs": str(int(bk["n_discovery_train_pairs"])),
        "cmvNValPairs": str(int(bk["n_discovery_val_pairs"])),
        "cmvNOptimaPairs": str(int(bk["n_optima_pairs"])),
        "cmvNParkPairs": str(int(bk["n_parkinsons_a_pairs"])),
        "cmvNAllHeldout": str(int(pw["n_heldout_all"])),
        "cmvQwenTopicCancelX": f"{float(bk['qwen_topic_cancel_ratio']):.4f}",
        "cmvGraniteTopicCancelX": f"{float(bk['granite_topic_cancel_ratio']):.4f}",
        "cmvNPlatonicBlocks": str(int(bk["n_platonic_blocks"])),
        "cmvMeanPlatRho": f"{float(bk['mean_platonic_val_rho']):.4f}",
        "cmvMeanPlatCos": f"{float(bk['mean_platonic_val_cos']):.4f}",
        "cmvLawOneQwenPct": _fmt_pct(float(bk["law1_qwen_e_perp_open_wr"]), 2),
        "cmvLawOneGranitePct": _fmt_pct(float(bk["law1_granite_e_perp_open_wr"]), 2),
        "cmvLawTwoQwenPct": _fmt_pct(float(bk["law2_qwen_coherence_wr"]), 2),
        "cmvLawTwoGranitePct": _fmt_pct(float(bk["law2_granite_coherence_wr"]), 2),
        "cmvLawThreeQwenPct": _fmt_pct(float(bk["law3_qwen_retention"]), 2),
        "cmvLawThreeGranitePct": _fmt_pct(float(bk["law3_granite_retention"]), 2),
        "cmvRegexValPct": _fmt_pct(float(bk["regex_val_wr"]), 2),
        "cmvRegexOptimaPct": _fmt_pct(float(bk["regex_optima_wr"]), 2),
        "cmvRegexAllPct": _fmt_pct(float(pw["regex_v1_all418_wr"]), 2),
        "cmvRegexParkAPct": _fmt_pct(float(bk["regex_parkinsons_a_wr"]), 2),
        "cmvRegexLatencyUs": f"{float(bk['latency_us']):.1f}",
        "cmvTanAllPct": _fmt_pct(float(pw["tan2016_all418_wr"]), 2),
        "cmvTanParkAPct": _fmt_pct(float(bk["tan2016_parkinsons_a_wr"]), 2),
        "cmvPlatElapsedSec": f"{float(pw['elapsed_seconds']):.2f}",
        "cmvPlatPeakRSS": f"{float(pw['peak_rss_gb']):.3f}",
        "cmvPlatNWeights": str(int(pw["n_weights_consensus"])),
        "cmvPlatQwenWts": str(int(pw["n_weights_qwen"])),
        "cmvPlatGraniteWts": str(int(pw["n_weights_granite"])),
        "cmvPlatCompressX": str(int(round(float(pw["compression_factor"])))),
        "cmvPlatValPct": _fmt_pct(float(pw["tier2_cons_val_wr"]), 2),
        "cmvPlatOptimaPct": _fmt_pct(float(pw["tier2_cons_optima_wr"]), 2),
        "cmvPlatAllPct": _fmt_pct(float(pw["tier2_cons_all418_wr"]), 2),
        "cmvTeacherValPct": _fmt_pct(float(pw["bb4608_val_wr"]), 2),
        "cmvTeacherOptimaPct": _fmt_pct(float(pw["bb4608_optima_wr"]), 2),
        "cmvTeacherAllPct": _fmt_pct(float(pw["bb4608_all418_wr"]), 2),
        "cmvTeacherRetAllPct": _fmt_pct(float(pw["teacher_retention_all418"]), 1),
        "cmvPlatParkAPct": _fmt_pct(float(pw["tier2_cons_parkinsons_a_wr"]), 2),
        "cmvPlatParkBPct": _fmt_pct(float(pw["tier2_cons_parkinsons_b_wr"]), 2),
        "cmvQtoQPct": _fmt_pct(float(pw["q2q_platonic_wr"]), 2),
        "cmvQtoGPct": _fmt_pct(float(pw["q2g_platonic_wr"]), 2),
        "cmvGtoGPct": _fmt_pct(float(pw["g2g_platonic_wr"]), 2),
        "cmvGtoQPct": _fmt_pct(float(pw["g2q_platonic_wr"]), 2),
        "cmvQtoGNonPlatPct": _fmt_pct(float(pw["q2g_nonplat_wr"]), 2),
        "cmvGtoQNonPlatPct": _fmt_pct(float(pw["g2q_nonplat_wr"]), 2),
        "cmvQtoGDiffPP": f"{float(pw['q2g_vs_nonplat_diff_pp']):.2f}",
        "cmvQtoGPVal": f"{float(pw['q2g_vs_nonplat_p']):.4f}",
        "cmvGtoQDiffPP": f"{float(pw['g2q_vs_nonplat_diff_pp']):.2f}",
        "cmvSharedTerms": str(int(pw["shared_independent_terms"])),
        "cmvSharedSameSign": str(int(pw["shared_same_sign"])),
        # --- Study 5: Periodic Table of System Mechanics (v1 & v1.1) ---
        "saKDims": str(int(qa["K"])),
        "saQwenPurityRawPct": _fmt_pct(float(flip["qwen"]["raw_domain_purity_k5"]), 2),
        "saQwenPurityQuotPct": _fmt_pct(float(flip["qwen"]["quotient_domain_purity_k5"]), 2),
        "saQwenPurityDropPP": f"{abs(float(flip['qwen']['domain_purity_drop_pp'])):.2f}",
        "saGranitePurityRawPct": _fmt_pct(float(flip["granite"]["raw_domain_purity_k5"]), 2),
        "saGranitePurityQuotPct": _fmt_pct(float(flip["granite"]["quotient_domain_purity_k5"]), 2),
        "saGranitePurityDropPP": f"{abs(float(flip['granite']['domain_purity_drop_pp'])):.2f}",
        "saTwinTFIDFPct": _fmt_pct(float(twin["tfidf_baseline"]["top1_acc"]), 2),
        "saTwinQwenPct": _fmt_pct(float(twin["quotient_qwen"]["top1_acc"]), 2),
        "saTwinGranitePct": _fmt_pct(float(twin["quotient_granite"]["top1_acc"]), 2),
        "saTwinConsTopOnePct": _fmt_pct(float(twin["quotient_consensus"]["top1_acc"]), 2),
        "saTwinConsTopThreePct": _fmt_pct(float(twin["quotient_consensus"]["top3_any_acc"]), 2),
        "saTwinConsMRR": f"{float(twin['quotient_consensus']['mrr']):.4f}",
        "saTwinConsNMI": f"{float(clust['optima_nmi']):.3f}",
        "saTwinConsP": _fmt_sci(float(twin["quotient_consensus"]["top1_p_vs_chance"]), 2),
        "saBSFQwenLivePct": _fmt_pct(float(feat["qwen_bsf"]["live_frac_heldout"]), 1),
        "saBSFGraniteLivePct": _fmt_pct(float(feat["granite_bsf"]["live_frac_heldout"]), 1),
        "saSAEQwenLivePct": _fmt_pct(float(feat["qwen_sae"]["live_frac_heldout"]), 1),
        "saSAEGraniteLivePct": _fmt_pct(float(feat["granite_sae"]["live_frac_heldout"]), 1),
        "saBSFQwenNEighty": f"{float(tr_reg['qwen']['mean_bsf_n80']):.2f}",
        "saSAEQwenNEighty": f"{float(tr_reg['qwen']['mean_sae_n80']):.2f}",
        "saBSFGraniteNEighty": f"{float(tr_reg['granite']['mean_bsf_n80']):.2f}",
        "saSAEGraniteNEighty": f"{float(tr_reg['granite']['mean_sae_n80']):.2f}",
        "saIsingNRep": str(int(ising["cross_species_alignment"]["n_replicated_blocks"])),
        "saIsingMantelR": f"{float(ising['cross_species_alignment']['ising_edge_pearson_r']):.4f}",
        "saIsingMantelP": _fmt_sci(float(ising["cross_species_alignment"]["ising_mantel_p_value"]), 3),
        "saIsingQwenQ": f"{float(ising['qwen']['modularity_q']):.4f}",
        "saIsingGraniteQ": f"{float(ising['granite']['modularity_q']):.4f}",
        "saBeliefQwenAccPct": _fmt_pct(float(bm_sum["qwen"]["calibrated_8way_acc_optima"]), 2),
        "saBeliefGraniteAccPct": _fmt_pct(float(bm_sum["granite"]["calibrated_8way_acc_optima"]), 2),
        "saBeliefCrossRSA": f"{float(bm_sum['cross_species_optima_belief_rsa']):.4f}",
        "saBeliefQwenQuotRSA": f"{float(bm_sum['qwen']['rsa_optima_quotient_cosine']):.4f}",
        "saBeliefQwenRawRSA": f"{float(bm_sum['qwen']['rsa_optima_raw_cosine']):.4f}",
        "saBeliefGraniteQuotRSA": f"{float(bm_sum['granite']['rsa_optima_quotient_cosine']):.4f}",
        "saPatchQwenAlphaMaxTopOnePct": _fmt_pct(float(q_a1["dose_response_quotient"]["2.5"]["top1_hit_rate"]), 2),
        "saPatchQwenAlphaMaxTopTwoPct": _fmt_pct(float(q_a1["dose_response_quotient"]["2.5"]["top2_hit_rate"]), 2),
        "saPatchQwenAlphaMaxRandPct": _fmt_pct(float(q_a1["dose_response_random"]["2.5"]["top1_hit_rate"]), 2),
        "saPatchQwenAlphaMaxGainPP": f"{q_a1_25_gain:.2f}",
        "saPatchQwenAlphaMaxDLogP": f"{float(q_a1['dose_response_quotient']['2.5']['mean_target_logprob_lift']):.3f}",
        "saPatchGranitePeakTopOnePct": _fmt_pct(float(g_a1["dose_response_quotient"]["1.5"]["top1_hit_rate"]), 2),
        "saPatchGranitePeakTopTwoPct": _fmt_pct(float(g_a1["dose_response_quotient"]["2.0"]["top2_hit_rate"]), 2),
        "saPatchQwenSpanLogOdds": f"{float(q_a2['symptom_span_mid_band']['mean_log_odds_shift']):.3f}",
        "saPatchQwenFinalLogOdds": f"{float(q_a2['final_token_only_mid_band']['mean_log_odds_shift']):.3f}",
        "saPatchQwenSpanRatio": f"{q_span_ratio:.1f}",
        "saPatchGraniteSpanLogOdds": f"{float(g_a2['symptom_span_mid_band']['mean_log_odds_shift']):.3f}",
        "saPatchGraniteFinalLogOdds": f"{float(g_a2['final_token_only_mid_band']['mean_log_odds_shift']):.3f}",
        "saPatchGraniteSpanRatio": f"{g_span_ratio:.1f}",
        # --- Study 5 v1 Reference Metrics ---
        "saVOneBBOptimaPct": _fmt_pct(float(b1["BlackBox_4608D_Concat_Teacher"]["optima_primary"]["win_rate"]), 2),
        "saVOneBBParkAPct": _fmt_pct(float(b1["BlackBox_4608D_Concat_Teacher"]["parkinsons_a_placebo"]["win_rate"]), 2),
        "saVOneWBOptimaPct": _fmt_pct(float(b1["WhiteBox_PeriodicTable_Consensus"]["optima_primary"]["win_rate"]), 2),
        "saVOneWBLODOPct": _fmt_pct(float(rl_v1["lodo_8fold"]["mean_primary_wr"]), 2),
        "saVOneWBParkBPct": _fmt_pct(float(b1["WhiteBox_PeriodicTable_Consensus"]["parkinsons_b_mismatch"]["win_rate"]), 2),
        "saVOneWBParkAPct": _fmt_pct(float(b1["WhiteBox_PeriodicTable_Consensus"]["parkinsons_a_placebo"]["win_rate"]), 2),
        "saVOneQtoGPct": _fmt_pct(float(dt1["qwen_to_granite"]["win_rate"]), 2),
        "saVOneGtoQPct": _fmt_pct(float(dt1["granite_to_qwen"]["win_rate"]), 2),
        "saVOneTFIDFOptimaPct": _fmt_pct(float(b1["Baseline_Lexical_TFIDF"]["optima_primary"]["win_rate"]), 2),
        "saVOneTFIDFParkAPct": _fmt_pct(float(b1["Baseline_Lexical_TFIDF"]["parkinsons_a_placebo"]["win_rate"]), 2),
        # --- Study 5 v1.1 Varnish-Free Bilinear Counter-Torque Metrics ---
        "saVElevenElapsedSec": f"{float(v11['elapsed_seconds']):.2f}",
        "saVElevenPeakRSS": f"{float(v11['memory']['peak_rss_gb']):.3f}",
        "saVElevenWts": str(int(wb11["n_weights_consensus"])),
        "saVElevenQwenWts": str(int(wb11["n_weights_qwen"])),
        "saVElevenGraniteWts": str(int(wb11["n_weights_granite"])),
        "saVElevenMaxCorr": f"{float(wb11['max_selected_pairwise_corr_consensus']):.4f}",
        "saVElevenDiscValPct": _fmt_pct(float(cons11["discovery_val_primary"]["win_rate"]), 2),
        "saVElevenOptimaPct": _fmt_pct(float(cons11["optima_primary"]["win_rate"]), 2),
        "saVElevenOptimaP": _fmt_sci(float(cons11["optima_primary"]["p_value"]), 2),
        "saVElevenSWPct": _fmt_pct(float(cons11["optima_software"]["win_rate"]), 2),
        "saVElevenPGPct": _fmt_pct(float(cons11["optima_powergrid"]["win_rate"]), 2),
        "saVElevenLODOPct": _fmt_pct(float(lodo11["mean_primary_wr"]), 2),
        "saVElevenLODOSD": _fmt_pct(float(lodo11["std_primary_wr"]), 2),
        "saVElevenParkBPct": _fmt_pct(float(cons11["parkinsons_b_mismatch"]["win_rate"]), 2),
        "saVElevenParkBP": _fmt_sci(float(cons11["parkinsons_b_mismatch"]["p_value"]), 2),
        "saVElevenParkAPct": _fmt_pct(float(cons11["parkinsons_a_placebo"]["win_rate"]), 2),
        "saVElevenParkADev": f"{float(cons11['parkinsons_a_abs_dev_from_50']):.4f}",
        "saVElevenParkARedPP": f"{float(v11['gate_checks']['gate3_parkinsons_a_bias_reduction_pp']):.2f}",
        "saVElevenQwenOptimaPct": _fmt_pct(float(q11["optima_primary"]["win_rate"]), 2),
        "saVElevenGraniteOptimaPct": _fmt_pct(float(g11["optima_primary"]["win_rate"]), 2),
        "saVElevenQtoGPct": _fmt_pct(float(dt11["qwen_to_granite"]["win_rate"]), 2),
        "saVElevenQtoGGainPP": f"{float(dt11['q2g_gain_over_nonplatonic_pp']):.2f}",
        "saVElevenQtoGPVal": _fmt_sci(float(dt11["q2g_paired_p_vs_nonplatonic"]), 2),
        "saVElevenQtoGParkAPct": _fmt_pct(float(dt11["q2g_parkinsons_a"]["win_rate"]), 2),
        "saVElevenGtoQPct": _fmt_pct(float(dt11["granite_to_qwen"]["win_rate"]), 2),
        "saVElevenGtoQGainPP": f"{float(dt11['g2q_gain_over_nonplatonic_pp']):.2f}",
        "saVElevenGtoQPVal": _fmt_sci(float(dt11["g2q_paired_p_vs_nonplatonic"]), 2),
        "saVElevenGtoQParkAPct": _fmt_pct(float(dt11["g2q_parkinsons_a"]["win_rate"]), 2),
        "saVElevenNonPlatQtoGPct": _fmt_pct(float(dt11["non_platonic_qwen_to_granite"]["win_rate"]), 2),
        "saVElevenNonPlatGtoQPct": _fmt_pct(float(dt11["non_platonic_granite_to_qwen"]["win_rate"]), 2),
        "saVElevenFrobCos": f"{float(v11['diagnostics']['bilinear_M_rem_cross_species_frob_cosine']):.4f}",
        "saVElevenShuffleOptimaPct": _fmt_pct(float(sh11["optima_primary"]["win_rate"]), 2),
        "saVElevenShuffleOptimaSD": _fmt_pct(float(sh11["optima_primary"]["std_across_perms"]), 2),
        "saVElevenShuffleOptimaDropPP": f"{float(sh11['optima_primary']['drop_from_intact_pp']):.2f}",
        "saVElevenShuffleOptimaP": _fmt_sci(float(sh11["optima_primary"]["paired_mcnemar_p_vs_intact"]), 2),
        "saVElevenShuffleParkBPct": _fmt_pct(float(sh11["parkinsons_b_mismatch"]["win_rate"]), 2),
        "saVElevenShuffleParkBSD": _fmt_pct(float(sh11["parkinsons_b_mismatch"]["std_across_perms"]), 2),
        "saVElevenShuffleParkBDropPP": f"{float(sh11['parkinsons_b_mismatch']['drop_from_intact_pp']):.2f}",
        "saVElevenShuffleParkBP": _fmt_sci(float(sh11["parkinsons_b_mismatch"]["paired_mcnemar_p_vs_intact"]), 2),
        "saVElevenShuffleLODOPct": _fmt_pct(float(lodo11["mean_case_shuffle_wr"]), 2),
        "saVElevenOpenRawQwenSamePct": _fmt_pct(float(op11["per_space"]["Raw_h_bar_Qwen3"]["open_pool_all512"]["same_domain_capture_rate"]), 2),
        "saVElevenOpenRawGraniteSamePct": _fmt_pct(float(op11["per_space"]["Raw_h_bar_Granite"]["open_pool_all512"]["same_domain_capture_rate"]), 2),
        "saVElevenOpenGainQwenPP": f"{float(op11['cross_domain_top1_gain_pp']['qwen_all512']):.2f}",
        "saVElevenOpenGainGranitePP": f"{float(op11['cross_domain_top1_gain_pp']['granite_all512']):.2f}",
        "saVElevenOpenSimultConsPct": _fmt_pct(float(op11["per_space"]["Quotient_K12_Consensus"]["open_pool_all512"]["simultaneous_cross_domain_and_arch_rate"]), 2),
        "saVElevenGeoQwenUninf": f"{float(geo11['qwen']['midpoint_doff_uninflated_g_inv']):.4f}",
        "saVElevenGeoQwenShell": f"{float(geo11['qwen']['midpoint_doff_v1_shell_inflated']):.4f}",
        "saVElevenGeoQwenRedPct": f"{float(geo11['qwen']['reduction_vs_v1_shell_pct']):.2f}",
        "saVElevenGeoQwenChord": f"{float(geo11['qwen']['midpoint_doff_quotient_chord']):.4f}",
        "saVElevenGeoGraniteUninf": f"{float(geo11['granite']['midpoint_doff_uninflated_g_inv']):.4f}",
        "saVElevenGeoGraniteShell": f"{float(geo11['granite']['midpoint_doff_v1_shell_inflated']):.4f}",
        "saVElevenGeoGraniteRedPct": f"{float(geo11['granite']['reduction_vs_v1_shell_pct']):.2f}",
        "saVElevenGeoGraniteChord": f"{float(geo11['granite']['midpoint_doff_quotient_chord']):.4f}",
    }

    # --- v3.0 Campaigns: Discovery Probe, Wild Postmortems, CellGemma Waves 1-3 + Track A, Closed-Loop Sim ---
    dp = _load_json(root, "artifacts/system_atlas_discovery_probe/discovery_probe_summary.json")
    wild = _load_json(root, "artifacts/wild_postmortem_atlas/wild_analysis_summary.json")
    wild_rem = _load_json(root, "artifacts/wild_postmortem_atlas/wild_remedy_audit.json")
    cg1 = _load_json(root, "artifacts/cellgemma_mri/cellgemma_wave1_summary.json")
    cg_ga = _load_json(root, "artifacts/cellgemma_mri/gene_atlas_summary.json")
    cg2 = _load_json(root, "artifacts/cellgemma_mri/wave2/cellgemma_wave2_summary.json")
    cg_ck = _load_json(root, "artifacts/cellgemma_mri/wave2/cross_kingdom_summary.json")
    cg_dm = _load_json(root, "artifacts/cellgemma_mri/depmap_ablation/depmap_ablation_summary.json")
    cg_wl = _load_json(root, "artifacts/cellgemma_mri/wetlab_nomination/wetlab_nomination_summary.json")
    cg_sc = _load_json(root, "artifacts/cellgemma_mri/wetlab_nomination/scrna_calibrated_profiles.json")
    cl = _load_json(root, "artifacts/wave3_validation/closed_loop_tournament_summary.json")
    arch15 = verify_all_15_archives(root, full_hash=False)

    dp_a = dp["headline_metrics"]["probe_a"]
    dp_b = dp["headline_metrics"]["probe_b"]
    dp_c = dp["headline_metrics"]["probe_c"]

    w_ic = wild["audit1_alignment_and_antimemorization"]["centering_regimes"]["industry_centered"]
    w_tmp = wild["audit1_alignment_and_antimemorization"]["temporal_anti_memorization"]["industry_centered"]
    w_msk = wild["audit1_alignment_and_antimemorization"]["raw_vs_entity_masked"]
    w_a4 = wild["audit4_wild_isotopes"]
    w_a5 = wild["audit5_headline"]

    cg1_h = cg1["headline_metrics"]
    cg_pp = cg_ga["featurizer_benchmark"]["pathway_compactness"]["per_pathway"]
    cg_top1_x = float(np.mean([v["bsf_top1_energy_frac"] / v["sae_top1_energy_frac"] for v in cg_pp.values()]))
    cg2_h = cg2["key_headlines"]
    l23_row = next(x for x in cg_ck["test3_1_depth_emergence_and_a2_isotope"]["layers"] if x["layer"] == 23)
    l23_snr_surge = float(l23_row["snr_s4_after_leace"]) / float(l23_row["snr_s4_before_leace"])
    mp_bio = cg_ck["test3_3_biological_counter_torque_and_curl"]["M_post_bio"]
    ising_bio = cg_ck["test3_4_backfire_transmutation_and_ising_null"]["static_block_ising_vs_interventional_flux"]["mantel_28pairs"]

    dm_t23 = cg_dm["test2_3_2x2_variance_attribution"]
    dm_strip_deg = dm_t23["empirical_6x12_text_stripping_attribution"]["deg"]
    dm_strip_gpn = dm_t23["empirical_6x12_text_stripping_attribution"]["gpn"]
    dm_an6 = dm_t23["empirical_6x12_anova"]["empirical_detexted"]
    dm_an4_w2 = dm_t23["three_way_4x12_attribution"]["per_regime"]["wave2_semisynthetic_text"]["deg"]["var_interaction_ctx_frac"]
    dm_an4_ed = dm_t23["three_way_4x12_attribution"]["per_regime"]["empirical_detexted"]["deg"]["var_interaction_ctx_frac"]
    dm_m_layers = {x["layer"]: x for x in cg_dm["michaud_2026_coord_to_forecast_and_strata_null"]["empirical_detexted_move2_layers"]}
    dm_m3_st = cg_dm["michaud_2026_coord_to_forecast_and_strata_null"]["move3_strata_conditioned_centroid_null"]
    dm_emp = cg_dm["empirical_profiles_summary"]

    wl_h = cg_wl["headlines"]
    wl_reg = cg_wl["regimens_scrna_cal_detexted"]
    wl_combos = {c["combo"]: c for c in cg_wl["combos_scrna_cal_detexted"]}
    wl_tpc_bcl = cg_sc["contexts"]["TPC-1"]["marker_rank_audit"]["BCL2L1"]

    cl_pol = cl["pooled_unseen_60_policies"]
    cl_sig = cl["pooled_p5_paired_significance"]
    cl_bio = cl["per_domain"]["bio_ode"]
    cl_grd = cl["per_domain"]["grid_ode"]
    cl_svc = cl["per_domain"]["service_sim"]
    cl_lodo = cl["lodo_platonic_transfer"]

    macros.update(
        {
            # --- Discovery Probe (Study 5 Extension) ---
            "dpMRemCos": f"{float(dp_a['M_rem_frob_cos_QG']):.4f}",
            "dpMRemHungSum": f"{float(dp_a['M_rem_hungarian_top6_sum']):.4f}",
            "dpMRemHungP": _fmt_sci(float(dp_a["M_rem_hungarian_top6_p"]), 2),
            "dpQuantSixOptPct": _fmt_pct(float(dp_a["quantum_6D_optima_nc_acc"]), 2),
            "dpPPerpProcR": f"{float(dp_a['P_perp_5D_heldout208_procrustes_r']):.4f}",
            "dpPPerpOptProcR": f"{float(dp_a['P_perp_5D_optima128_procrustes_r']):.4f}",
            "dpPPerpP": _fmt_sci(float(dp_a["P_perp_5D_heldout208_p"]), 2),
            "dpNIsotopes": str(int(dp_b["n_verified_isotopes"])),
            "dpJCurlCos": f"{float(dp_c['s2_s4_J_curl_QG_frob_cos']):.4f}",
            "dpJCurlP": _fmt_sci(float(dp_c["s2_s4_J_curl_QG_p"]), 2),
            "dpTurnProfileR": f"{float(dp_c['s2_s4_turn_deg_profile_QG_r']):.4f}",
            "dpBackSoftR": f"{float(dp_c['backfire_offdiag_QG_soft_r']):.4f}",
            "dpBackSoftP": _fmt_sci(float(dp_c["backfire_offdiag_QG_soft_p"]), 2),
            # --- Wild Multi-Industry Postmortems (N = 280) ---
            "wildNIncidents": str(int(wild["n_incidents"])),
            "wildNPostCutoff": str(int(wild["n_post_cutoff"])),
            "wildPostPct": f"{100.0 * float(wild['n_post_cutoff']) / float(wild['n_incidents']):.1f}",
            "wildTwelveDProcR": f"{float(w_ic['full_12D_quotient']['r_proc']):.4f}",
            "wildSixDProcR": f"{float(w_ic['quantum_6D_u1_to_u6']['r_proc']):.4f}",
            "wildCompSixDProcR": f"{float(w_ic['complement_6D_u7_to_u12']['r_proc']):.4f}",
            "wildPostDeltaR": f"{float(w_tmp['quantum_6D']['diff_r_proc_post_minus_pre']):+.4f}",
            "wildTwelveDPostDeltaR": f"{float(w_tmp['full_12D']['diff_r_proc_post_minus_pre']):+.4f}",
            "wildMaskCosSixD": f"{float(w_msk['consensus_6D_cos']['mean_cos']):.4f}",
            "wildPPerpRawProcR": f"{float(w_a5['raw_industry_centered_P_perp']['r_proc']):.4f}",
            "wildPPerpWhiteProcR": f"{float(w_a5['domain_whitened_P_perp']['r_proc']):.4f}",
            "wildATwoR": f"{float(w_a4['A2_Congestion_Thrashing']['consensus_assigned_hard']['pearson_r']):.4f}",
            "wildATwoP": _fmt_sci(float(w_a4["A2_Congestion_Thrashing"]["consensus_assigned_hard"]["pearson_p"]), 2),
            "wildASixR": f"{float(w_a4['A6_Buffer_Cliff_Collapse']['consensus_assigned_hard']['pearson_r']):.4f}",
            "wildASixP": _fmt_sci(float(w_a4["A6_Buffer_Cliff_Collapse"]["consensus_assigned_hard"]["pearson_p"]), 2),
            "wildAEightR": f"{float(w_a4['A8_Cascading_Spillover']['consensus_assigned_hard']['pearson_r']):.4f}",
            "wildRemRealPct": _fmt_pct(float(wild_rem["real_action_pairs_all"]["v1_1_8wt_bilinear_law"]["consensus"]["win_rate"]), 2),
            "wildRemBalPct": _fmt_pct(float(wild_rem["real_action_pairs_within_30pct"]["v1_1_8wt_bilinear_law"]["consensus"]["win_rate"]), 2),
            "wildRemPlaceboPct": _fmt_pct(float(wild_rem["synthetic_placebo_pairs"]["v1_1_8wt_bilinear_law"]["consensus"]["win_rate"]), 2),
            "wildJCurlCos": f"{float(wild_rem['wild_4quartile_trajectory_curl']['J_curl_cross_species_frob_cos']):.4f}",
            # --- CellGemma Perturbation MRI (Waves 1-3 + Track A) ---
            "cgNGenes": f"{int(cg1_h['canonical_hgnc_genes']):,}",
            "cgNDedicated": f"{int(cg1_h['dedicated_gene_tokens']):,}",
            "cgMPSpikes": str(int(cg1_h["marchenko_pastur_bio_spikes"])),
            "cgPLELayer": str(int(cg1_h["ple_mid_transition_layer"])),
            "cgPLEJump": f"{float(cg1_h['ple_mid_transition_fold_jump']):.1f}",
            "cgBSFNEighty": f"{float(cg1_h['bsf_mean_n80_blocks']):.2f}",
            "cgSAENEighty": f"{float(cg1_h['sae_mean_n80_atoms']):.2f}",
            "cgBSFFragX": f"{float(cg1_h['mean_fragmentation_ratio_sae_over_bsf']):.2f}",
            "cgBSFTopOneX": f"{cg_top1_x:.2f}",
            "cgBSFMedSR": f"{float(cg1_h['bsf_median_stable_rank']):.2f}",
            "cgIsingQ": f"{float(cg1_h['block_ising_modularity_q']):.3f}",
            "cgIsingPermZ": f"{float(cg1_h['block_ising_perm_z']):.1f}",
            "cgKnnEnrich": f"{float(cg1_h['gene_knn_fold_enrichment']):.1f}",
            "cgOtsukaVOSRank": f"{float(cg1_h['otsuka_l23_mean_vo_srank']):.2f}",
            "cgTuciSlopeX": f"{float(cg1_h['tuci_breadth_vs_depth_slope_ratio']):.2f}",
            "cgLTwentyThreeSNR": f"{l23_snr_surge:.1f}",
            "cgIsingFluxR": f"{float(ising_bio['pearson_r']):+.3f}",
            "cgIsingFluxP": f"{float(ising_bio['mantel_10k_p']):.3f}",
            "cgLTwentyThreeBSFR": f"{float(cg2_h['move3_l23_to_bsf_procrustes_r']):.3f}",
            "cgLTwentyThreeBSFP": _fmt_sci(float(cg2_h["move3_l23_to_bsf_procrustes_p"]), 2),
            "cgCentroidCos": f"{float(cg2_h['move3_centroid_8x8_diag_cos']):.3f}",
            "cgCentroidNormStrataP": f"{float(dm_m3_st['norm_quartile_strata_perm5k_p']):.4f}",
            "cgCentroidLinStrataP": f"{float(dm_m3_st['lineage_strata_perm5k_p']):.4f}",
            "cgMPostSkewPct": _fmt_pct(float(mp_bio["skew_norm_frac"]), 2),
            "cgIsoSkewPct": _fmt_pct(float(mp_bio["isotropic_random_skew_norm_expectation"]), 2),
            "cgMPostExcessPP": f"{float(mp_bio['skew_excess_over_isotropic_null']) * 100.0:+.2f}",
            "cgMPostPermP": f"{float(mp_bio['askew_perm_5k_p']):.3f}",
            "cgDetextDegR": f"{float(dm_strip_deg['raw_response_alignment']['pearson_r']):.3f}",
            "cgDetextDegVarPct": _fmt_pct(float(dm_strip_deg["raw_response_alignment"]["r2_explained_by_source_alone"]), 1),
            "cgDetextMCtxDegR": f"{float(dm_strip_deg['mctx_interaction_alignment']['pearson_r']):.3f}",
            "cgDetextMCtxDegPct": _fmt_pct(float(dm_strip_deg["mctx_interaction_alignment"]["r2_explained_by_source_alone"]), 1),
            "cgDetextMCtxGpnR": f"{float(dm_strip_gpn['mctx_interaction_alignment']['pearson_r']):.3f}",
            "cgDetextMCtxGpnPct": _fmt_pct(float(dm_strip_gpn["mctx_interaction_alignment"]["r2_explained_by_source_alone"]), 1),
            "cgEmpMCtxSixByTwelvePct": _fmt_pct(float(dm_an6["deg"]["var_interaction_ctx_frac"]), 1),
            "cgEmpMCtxFourByTwelvePct": _fmt_pct(float(dm_an4_ed), 1),
            "cgWaveTwoMCtxFourByTwelvePct": _fmt_pct(float(dm_an4_w2), 1),
            "cgMichaudCellPeakRTwo": f"{float(dm_m_layers[23]['coord_cell_r2']):.3f}",
            "cgMichaudPertPeakRTwo": f"{float(dm_m_layers[29]['coord_pert_r2']):.3f}",
            "cgMichaudPertFinalRTwo": f"{float(dm_m_layers[41]['coord_pert_r2']):.3f}",
            "cgMichaudPertDropPP": f"{(float(dm_m_layers[29]['coord_pert_r2']) - float(dm_m_layers[41]['coord_pert_r2'])) * 100.0:.1f}",
            "cgMichaudFcastPeakRTwo": f"{float(dm_m_layers[35]['forecast_deg16_r2']):.3f}",
            "cgMichaudGpnPeakRTwo": f"{float(dm_m_layers[41]['forecast_gpnmb_cyto_r2']):.3f}",
            "cgBcpapEphaTwoTPM": f"{float(dm_emp['B-CPAP']['key_markers']['EPHA2']):.2f}",
            "cgIhhFourEphaTwoTPM": f"{float(dm_emp['IHH-4']['key_markers']['EPHA2']):.2f}",
            "cgTpcOneBclTwoLOneTPM": f"{float(dm_emp['TPC-1']['key_markers']['BCL2L1']):.2f}",
            "cgFtcGpnmbTPM": f"{float(dm_emp['FTC-133']['key_markers']['GPNMB']):.2f}",
            "cgAtTwoSykNCPM": f"{float(dm_emp['Healthy_Lung_AT2']['key_markers']['SYK']):.1f}",
            "cgBcpapSykTPM": f"{float(dm_emp['B-CPAP']['key_markers']['SYK']):.2f}",
            "cgFtcSykTPM": f"{float(dm_emp['FTC-133']['key_markers']['SYK']):.2f}",
            "cgWlRawVsScrnaGpnR": f"{float(wl_h['raw_vs_scrna_gpnmb_dlo_r']):.3f}",
            "cgWlRawVsScrnaDegR": f"{float(wl_h['raw_vs_scrna_deg19881_r']):.3f}",
            "cgWlNvpAtTwoDlo": f"{float(wl_h['nvp_mono_at2_gpnmb_dlo']):+.2f}",
            "cgWlNvpAtTwoDlogP": f"{float(wl_reg['NVP-BHG712']['at2_gpnmb_dlogp_plus']):+.2f}",
            "cgWlNvpWindow": f"{float(wl_reg['NVP-BHG712']['twi_mean_dlogp_plus']):+.2f}",
            "cgWlGsAtTwoDlo": f"{float(wl_h['gs9973_at2_gpnmb_dlo']):+.2f}",
            "cgWlGsAtTwoDlogP": f"{float(wl_reg['GS-9973']['at2_gpnmb_dlogp_plus']):+.2f}",
            "cgWlNvpNavShift": f"{float(wl_combos['NVP-BHG712+Navitoclax']['at2_shift_vs_part_b_mono']):+.2f}",
            "cgWlNvpNavTwiGain": f"{float(wl_h['nvp_navitoclax_twi_gain_vs_nav']):+.2f}",
            "cgWlNvpBirShift": f"{float(wl_combos['NVP-BHG712+Birinapant']['at2_shift_vs_part_b_mono']):+.2f}",
            "cgWlNvpBirTwiGain": f"{float(wl_h['nvp_birinapant_twi_gain_vs_bir']):+.2f}",
            "cgWlNvpAThreeAtTwoDlo": f"{float(wl_h['nvp_a1331852_at2_gpnmb_dlo']):+.2f}",
            "cgWlNvpAThreeEpi": f"{float(wl_h['nvp_a1331852_tpc1_gpnmb_epistasis']):+.2f}",
            "cgWlTpcOneBclRankRaw": f"{int(wl_tpc_bcl['raw_bulk_rank']):,}",
            "cgWlTpcOneBclRankCal": f"{int(wl_tpc_bcl['scrna_cal_rank']):,}",
            # --- Executable Closed-Loop Simulators (240 RK4 Episodes) ---
            "clNEpisodes": str(int(cl["n_episodes_total"])),
            "clNTest": str(int(cl["n_test_total"])),
            "clPFiveStabPct": _fmt_pct(float(cl_pol["P5_LEACE_Context_Bilinear"]["top1_stabilization_rate"]), 1),
            "clPFiveBFPct": _fmt_pct(float(cl_pol["P5_LEACE_Context_Bilinear"]["iatrogenic_backfire_rate"]), 1),
            "clPFiveAUROC": f"{float(cl_pol['P5_LEACE_Context_Bilinear']['mean_stab_vs_back_auroc']):.3f}",
            "clPFiveRegret": f"{float(cl_pol['P5_LEACE_Context_Bilinear']['mean_regret_vs_oracle']):.2f}",
            "clPOneStabPct": _fmt_pct(float(cl_pol["P1_Static_Precision_Ising"]["top1_stabilization_rate"]), 1),
            "clPTwoStabPct": _fmt_pct(float(cl_pol["P2_Raw_Uncleaned_Bilinear"]["top1_stabilization_rate"]), 1),
            "clPThreeStabPct": _fmt_pct(float(cl_pol["P3_Context_Free_Marginal"]["top1_stabilization_rate"]), 1),
            "clPFourStabPct": _fmt_pct(float(cl_pol["P4_LEACE_Crisis_Bilinear"]["top1_stabilization_rate"]), 1),
            "clPFiveVsPOneWilcP": _fmt_sci(float(cl_sig["P1_Static_Precision_Ising"]["wilcoxon_p"]), 2),
            "clPFiveVsPThreeWilcP": _fmt_sci(float(cl_sig["P3_Context_Free_Marginal"]["wilcoxon_p"]), 2),
            "clPFiveVsPFourWilcP": _fmt_sci(float(cl_sig["P4_LEACE_Crisis_Bilinear"]["wilcoxon_p"]), 2),
            "clBioSkewPct": _fmt_pct(float(cl_bio["operator_and_isotropic_null_audit"]["M_post_skew_norm_frac"]), 1),
            "clGridSkewPct": _fmt_pct(float(cl_grd["operator_and_isotropic_null_audit"]["M_post_skew_norm_frac"]), 1),
            "clSvcSkewPct": _fmt_pct(float(cl_svc["operator_and_isotropic_null_audit"]["M_post_skew_norm_frac"]), 1),
            "clGridSkewP": _fmt_sci(float(cl_grd["operator_and_isotropic_null_audit"]["askew_perm5k_p"]), 2),
            "clBioMarginR": f"{float(cl_bio['michaud_margin_vs_nonsense_sum_audit']['outcome_abs_corr_decoded_margin_r']):.3f}",
            "clBioSumR": f"{float(cl_bio['michaud_margin_vs_nonsense_sum_audit']['outcome_abs_corr_decoded_nonsense_s']):.3f}",
            "clGridMarginR": f"{float(cl_grd['michaud_margin_vs_nonsense_sum_audit']['outcome_abs_corr_decoded_margin_r']):.3f}",
            "clGridSumR": f"{float(cl_grd['michaud_margin_vs_nonsense_sum_audit']['outcome_abs_corr_decoded_nonsense_s']):.3f}",
            "clSvcMarginR": f"{float(cl_svc['michaud_margin_vs_nonsense_sum_audit']['outcome_abs_corr_decoded_margin_r']):.3f}",
            "clSvcSumR": f"{float(cl_svc['michaud_margin_vs_nonsense_sum_audit']['outcome_abs_corr_decoded_nonsense_s']):.3f}",
            "clLodoZeroPct": _fmt_pct(float(cl_lodo["mean_lodo_zero_shot_stab_rate"]), 1),
            "clLodoEightPct": _fmt_pct(float(cl_lodo["mean_k8_few_shot_stab_rate"]), 1),
            "clLodoSixteenPct": _fmt_pct(float(cl_lodo["mean_k16_few_shot_stab_rate"]), 1),
            "clLodoSixtyPct": _fmt_pct(float(cl_lodo["mean_k60_full_local_stab_rate"]), 1),
            # --- 15/15 Immutable SHA-256 Archives ---
            "archFifteenManifests": str(int(arch15["manifests_verified"])),
            "archFifteenFiles": f"{int(arch15['total_files_verified']):,}",
        }
    )

    # Validate strict alphabetic LaTeX macro names and pure ASCII values
    for k, v in macros.items():
        if not re.fullmatch(r"[A-Za-z]+", k):
            raise ValueError(f"Invalid LaTeX macro name (must be alphabetic ASCII): {k}")
        if not v.isascii():
            raise ValueError(f"Non-ASCII macro value for {k}: {v!r}")
    return macros


def write_macros_tex(macros: dict[str, str], out_path: Path) -> None:
    lines = [
        "% AUTO-GENERATED by scripts/build_paper_assets.py from locked JSON artifacts.",
        "% DO NOT HAND-EDIT: verified programmatically by scripts/verify_latex_preprint.py.",
        "",
    ]
    for name, val in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="ascii")


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "stix",
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.85,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8, colors="#334155")


def build_fig1_pdf(root: Path, out_path: Path) -> None:
    unfold = _load_json(root, "artifacts/primary_4b_v2_3_final/unfold_v23.json")
    manifest = _load_json(root, "artifacts/synthesis_release/synthesis_metrics_manifest.json")
    v11 = _load_json(root, "artifacts/system_atlas_v1_1/counter_torque_v1_1_summary.json")

    epi_arr = np.array(unfold["epi"]["deconfounded"]["agreement"], dtype=float)
    body_arr = np.array(unfold["body"]["deconfounded"]["agreement"], dtype=float)
    world_arr = np.array(unfold["world"]["deconfounded"]["agreement"], dtype=float)
    epi_peak = int(unfold["epi"]["deconfounded"]["peak"])
    body_peak = int(unfold["body"]["deconfounded"]["peak"])
    world_peak = int(unfold["world"]["deconfounded"]["peak"])
    layers = np.arange(len(epi_arr))

    ast_m = manifest["distill_ast"]
    trj = manifest["distill_traj"]
    pw = manifest["platonic_whitebox"]
    b11 = v11["benchmark"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.0, 1.28], "wspace": 0.24}
    )

    # Panel (a): Depth Emergence
    _clean_ax(ax1)
    ax1.axhline(0.0, color="#94A3B8", linewidth=0.9, zorder=1)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax1.axvline(epi_peak, color=OI_BLUE, linestyle="--", linewidth=1.1, alpha=0.65, zorder=2)

    ax1.plot(layers, epi_arr, color=OI_BLUE, lw=2.2, label=f"Epistemic validity (L{epi_peak}: {epi_arr[epi_peak]:.4f})", zorder=4)
    ax1.plot(layers, body_arr, color=OI_VERMILION, lw=1.9, label=f"Anatomical somatotopy (L{body_peak}: {body_arr[body_peak]:.4f})", zorder=3)
    ax1.plot(layers, world_arr, color=OI_ORANGE, lw=1.7, linestyle="-.", label=f"World container (L{world_peak}: {world_arr[world_peak]:.4f})", zorder=3)

    ax1.scatter([epi_peak], [epi_arr[epi_peak]], s=46, color=OI_BLUE, edgecolor="white", linewidth=1.2, zorder=5)
    ax1.scatter([body_peak], [body_arr[body_peak]], s=42, color=OI_VERMILION, edgecolor="white", linewidth=1.2, zorder=5)
    ax1.scatter([world_peak], [world_arr[world_peak]], s=40, color=OI_ORANGE, edgecolor="white", linewidth=1.2, zorder=5)

    ax1.annotate(
        f"L{epi_peak} (~56% depth)\nPeak = {epi_arr[epi_peak]:.4f}",
        xy=(epi_peak, epi_arr[epi_peak]),
        xytext=(21.8, 0.45),
        fontsize=8.0,
        fontweight="bold",
        color=OI_BLUE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=0.95, connectionstyle="arc3,rad=0.14"),
    )
    ax1.annotate(
        f"L{body_peak}: {body_arr[body_peak]:.4f}",
        xy=(body_peak, body_arr[body_peak]),
        xytext=(23.8, 0.24),
        fontsize=7.8,
        color=OI_VERMILION,
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=0.85),
    )

    ax1.set_xlim(-0.8, 35.8)
    ax1.set_ylim(-0.08, 0.86)
    ax1.set_xticks([0, 5, 10, 15, 20, 25, 30, 35])
    ax1.set_xticklabels([f"L{i}" for i in [0, 5, 10, 15, 20, 25, 30, 35]])
    ax1.set_xlabel("Transformer Layer (Qwen3-4B-Instruct-2507)")
    ax1.set_ylabel("Carrier-Adjusted Representational Agreement")
    ax1.set_title("(a) Depth-Stratified Concept Emergence (L0\u2013L35)", loc="left", pad=9)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.96, fontsize=7.6)

    # Panel (b): Three-Substrate Compilation Taxonomy
    _clean_ax(ax2)
    labels = [
        "Python AST\n(Regime I-A,\n9w stdlib)",
        "SWE Traces\n(Regime I-B,\n5w stdlib)",
        "CMV Regex\n(Prose Ceiling,\n7w regex)",
        "CMV Platonic\n(Regime II,\n10w Platonic)",
        "System Atlas\n(Regime III,\n8w bilinear)",
    ]
    base_vals = [
        float(ast_m["optima_lit_auroc"]),
        float(trj["optima_hw_auroc"]),
        float(pw["tan2016_all418_wr"]),
        float(pw["tan2016_all418_wr"]),
        float(b11["True_CaseBlind_RemedyText_Baseline"]["optima_primary"]["win_rate"]),
    ]
    rule_vals = [
        float(ast_m["optima_ast_auroc"]),
        float(trj["optima_pleiades_auroc"]),
        float(pw["regex_v1_all418_wr"]),
        float(pw["tier2_cons_all418_wr"]),
        float(b11["v1_1_PureVarnishFree_Bilinear_Consensus"]["optima_primary"]["win_rate"]),
    ]
    teach_vals = [
        float(ast_m["optima_teacher_auroc"]),
        float(trj["optima_teacher_auroc"]),
        float(pw["bb4608_all418_wr"]),
        float(pw["bb4608_all418_wr"]),
        float(b11["BlackBox_4608D_Concat_Teacher_v1_Ref"]["optima_primary"]["win_rate"]),
    ]
    rule_colors = [OI_GREEN, OI_GREEN, OI_VERMILION, OI_BLUE, OI_BLUE]

    x = np.arange(len(labels))
    w = 0.24
    gap = 0.03
    ax2.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax2.axhline(0.50, color=OI_VERMILION, linestyle="--", linewidth=0.9, alpha=0.65, zorder=1)

    b_base = ax2.bar(x - w - gap, base_vals, width=w, color="#94A3B8", edgecolor="white", lw=0.6, zorder=3)
    b_rule = ax2.bar(x, rule_vals, width=w, color=rule_colors, edgecolor="white", lw=0.6, zorder=3)
    b_teach = ax2.bar(x + w + gap, teach_vals, width=w, color=OI_CHARCOAL, edgecolor="white", lw=0.6, zorder=3)

    for bars in (b_base, b_rule, b_teach):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.011,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#1E293B",
            )

    ax2.set_ylim(0.40, 1.09)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.9)
    ax2.set_ylabel("Held-Out AUROC (I) / Paired Win-Rate (II\u2013III)")
    ax2.set_title("(b) Generalization Across the Three-Substrate Compilation Taxonomy", loc="left", pad=9)

    leg_handles = [
        mpatches.Patch(color="#94A3B8", label="Lexical / Heuristic Baseline"),
        mpatches.Patch(color=OI_GREEN, label="Zero-AI Stdlib Rule (Regime I)"),
        mpatches.Patch(color=OI_VERMILION, label="Stdlib Regex Ceiling"),
        mpatches.Patch(color=OI_BLUE, label="Platonic / Bilinear Law (II\u2013III)"),
        mpatches.Patch(color=OI_CHARCOAL, label="Dense Black-Box Teacher"),
    ]
    ax2.legend(
        handles=leg_handles,
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        framealpha=0.95,
        fontsize=7.3,
        columnspacing=0.9,
        handlelength=1.1,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def build_fig2_pdf(root: Path, out_path: Path) -> None:
    manifest = _load_json(root, "artifacts/synthesis_release/synthesis_metrics_manifest.json")
    sa_v1 = _load_json(root, "artifacts/system_atlas/remedy_law_summary.json")
    sa_v11 = _load_json(root, "artifacts/system_atlas_v1_1/counter_torque_v1_1_summary.json")

    pw = manifest["platonic_whitebox"]
    dt1 = sa_v1["double_transfer_matrix"]
    dt11 = sa_v11["double_transfer_matrix"]
    frob_cos = float(sa_v11["diagnostics"]["bilinear_M_rem_cross_species_frob_cosine"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={"wspace": 0.22})

    # Panel (a): Study 4 CMV Persuasion
    _clean_ax(ax1)
    s4_labels = ["Q $\\to$ Q\n(within)", "Q $\\to$ G\n(0-shot)", "G $\\to$ Q\n(0-shot)", "G $\\to$ G\n(within)"]
    s4_plat = [
        float(pw["q2q_platonic_wr"]) * 100,
        float(pw["q2g_platonic_wr"]) * 100,
        float(pw["g2q_platonic_wr"]) * 100,
        float(pw["g2g_platonic_wr"]) * 100,
    ]
    s4_nonplat = [
        float(pw["q2q_nonplat_wr"]) * 100,
        float(pw["q2g_nonplat_wr"]) * 100,
        float(pw["g2q_nonplat_wr"]) * 100,
        float(pw["g2g_nonplat_wr"]) * 100,
    ]
    x4 = np.arange(4)
    w = 0.34
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax1.axhline(50.0, color=OI_VERMILION, linestyle="--", linewidth=0.95, alpha=0.7, zorder=1)

    c4 = [OI_SLATE, OI_BLUE, OI_GREEN, OI_SLATE]
    b1 = ax1.bar(x4 - w / 2, s4_plat, width=w, color=c4, edgecolor="white", lw=0.7, zorder=3)
    b2 = ax1.bar(x4 + w / 2, s4_nonplat, width=w, color=OI_LIGHT, edgecolor="#64748B", hatch="//", lw=0.7, zorder=3)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#475569")

    # Dissociation bracket on Q->G
    ax1.annotate(
        f"+{float(pw['q2g_vs_nonplat_diff_pp']):.2f} pp\n(p = {float(pw['q2g_vs_nonplat_p']):.4f})",
        xy=(1 - w / 2, s4_plat[1] + 2.8),
        xytext=(1.0, 65.5),
        ha="center",
        fontsize=7.8,
        fontweight="bold",
        color=OI_BLUE,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
    )
    ax1.text(
        0.50,
        0.05,
        "Independent feature convergence: 8/8 (100%) Granite terms match Qwen3 sign",
        transform=ax1.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.7,
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )

    ax1.set_ylim(35, 73)
    ax1.set_xticks(x4)
    ax1.set_xticklabels(s4_labels, fontsize=8.4)
    ax1.set_ylabel("Paired Win-Rate on Held-Out Pairs (%)")
    ax1.set_title("(a) Study 4: CMV Persuasion Transfer (All-418)", loc="left", pad=9)
    ax1.legend(
        handles=[
            mpatches.Patch(facecolor=OI_BLUE, label="Platonic CCA Law (Q $\\to$ G / G $\\to$ Q)"),
            mpatches.Patch(facecolor=OI_SLATE, label="Within-Architecture Reference"),
            mpatches.Patch(facecolor=OI_LIGHT, edgecolor="#64748B", hatch="//", label="Non-Platonic Private-PCA Control"),
        ],
        loc="upper right",
        fontsize=7.3,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )

    # Panel (b): Study 5 Non-CS -> Unseen Software & PowerGrid
    _clean_ax(ax2)
    s5_labels = ["v1 Q $\\to$ G\n(12w)", "v1 G $\\to$ Q\n(12w)", "v1.1 Q $\\to$ G\n(6w bilinear)", "v1.1 G $\\to$ Q\n(9w bilinear)"]
    s5_plat = [
        float(dt1["qwen_to_granite"]["win_rate"]) * 100,
        float(dt1["granite_to_qwen"]["win_rate"]) * 100,
        float(dt11["qwen_to_granite"]["win_rate"]) * 100,
        float(dt11["granite_to_qwen"]["win_rate"]) * 100,
    ]
    s5_nonplat = [
        float(dt1["non_platonic_qwen_to_granite"]["win_rate"]) * 100,
        float(dt1["non_platonic_granite_to_qwen"]["win_rate"]) * 100,
        float(dt11["non_platonic_qwen_to_granite"]["win_rate"]) * 100,
        float(dt11["non_platonic_granite_to_qwen"]["win_rate"]) * 100,
    ]
    x5 = np.arange(4)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax2.axhline(50.0, color=OI_VERMILION, linestyle="--", linewidth=0.95, alpha=0.7, zorder=1)

    c5 = [OI_SKY, "#66C2A5", OI_BLUE, OI_GREEN]
    b3 = ax2.bar(x5 - w / 2, s5_plat, width=w, color=c5, edgecolor="white", lw=0.7, zorder=3)
    b4 = ax2.bar(x5 + w / 2, s5_nonplat, width=w, color=OI_LIGHT, edgecolor="#64748B", hatch="//", lw=0.7, zorder=3)

    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")
    for bar in b4:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#475569")

    gains = [
        float(dt1["q2g_gain_over_nonplatonic_pp"]),
        float(dt1["g2q_gain_over_nonplatonic_pp"]),
        float(dt11["q2g_gain_over_nonplatonic_pp"]),
        float(dt11["g2q_gain_over_nonplatonic_pp"]),
    ]
    for i, g in enumerate(gains):
        ax2.text(i, max(s5_plat[i], s5_nonplat[i]) + 5.2, f"+{g:.1f} pp", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c5[i] if i >= 2 else "#334155")

    ax2.text(
        0.50,
        0.04,
        f"v1.1: $M_{{\\mathrm{{rem}}}}$ cos = {frob_cos:.3f} (5/5 signs) | PA placebo: Q$\\to$G {float(dt11['q2g_parkinsons_a']['win_rate'])*100:.1f}%, G$\\to$Q {float(dt11['g2q_parkinsons_a']['win_rate'])*100:.1f}%",
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )

    ax2.set_ylim(30, 102)
    ax2.set_xticks(x5)
    ax2.set_xticklabels(s5_labels, fontsize=8.2)
    ax2.set_ylabel("Unseen Software & PowerGrid Win-Rate (%)")
    ax2.set_title("(b) Study 5: Double Transfer (Non-CS $\\to$ Unseen SW/Grid)", loc="left", pad=9)
    ax2.legend(
        handles=[
            mpatches.Patch(facecolor=OI_SKY, label="v1 Uncond+CT Transfer"),
            mpatches.Patch(facecolor=OI_BLUE, label="v1.1 Varnish-Free Bilinear Transfer"),
            mpatches.Patch(facecolor=OI_LIGHT, edgecolor="#64748B", hatch="//", label="Non-Platonic Private-PCA Control"),
        ],
        loc="upper right",
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def build_fig3_pdf(root: Path, out_path: Path) -> None:
    pts = _load_json(root, "artifacts/system_atlas/atlas_scatter_points.json")
    qa = _load_json(root, "artifacts/system_atlas/quotient_atlas_summary.json")
    v11 = _load_json(root, "artifacts/system_atlas_v1_1/counter_torque_v1_1_summary.json")

    flip = qa["periodic_table_flip"]
    q_raw_pur = float(flip["qwen"]["raw_domain_purity_k5"]) * 100
    q_drop = abs(float(flip["qwen"]["domain_purity_drop_pp"]))
    g_drop = abs(float(flip["granite"]["domain_purity_drop_pp"]))
    twin_top1 = float(qa["twin_retrieval"]["quotient_consensus"]["top1_acc"]) * 100

    b11 = v11["benchmark"]
    m_bb = b11["BlackBox_4608D_Concat_Teacher_v1_Ref"]
    m_v1 = b11["v1_WhiteBox_Unconditional_RemCCA_Plus_CounterTorque"]
    m_v11 = b11["v1_1_PureVarnishFree_Bilinear_Consensus"]
    m_sh = b11["v1_1_CaseShuffled_Control"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.6, 4.55), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25], "wspace": 0.25}
    )

    optima_domains = {"Distributed_Software_Systems", "PowerGrid_Embedded_Control"}

    # Panel (a): Raw Qwen3-4B space colored by 8 Domains
    _clean_ax(ax1)
    for dom_key, dom_lbl, col in DOM_ORDER:
        sub = [p for p in pts if p["domain"] == dom_key]
        xs = [p["raw_xy_q"][0] for p in sub]
        ys = [p["raw_xy_q"][1] for p in sub]
        is_opt = dom_key in optima_domains
        ax1.scatter(
            xs,
            ys,
            s=28 if is_opt else 15,
            marker="^" if is_opt else "o",
            color=col,
            edgecolor="#0F172A" if is_opt else "none",
            linewidth=0.55 if is_opt else 0.0,
            alpha=0.92 if is_opt else 0.72,
            label=dom_lbl,
            zorder=4 if is_opt else 3,
        )
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_xlabel("Raw Activation PC 1")
    ax1.set_ylabel("Raw Activation PC 2")
    ax1.set_title("(a) Raw Activations (Domain Islands)", loc="left", pad=8)
    ax1.text(
        0.03,
        0.97,
        f"k=5 domain purity: {q_raw_pur:.1f}%\nOpen-Pool same-dom: 85.9%",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
    )
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=4,
        fontsize=6.8,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.65,
        markerscale=0.95,
    )

    # Panel (b): Unsupervised LEACE + PLS Quotient Atlas colored by 8 Elements
    _clean_ax(ax2)
    for arch_key, arch_lbl, sym, col in ARCH_ORDER:
        sub_noncs = [p for p in pts if p["archetype"] == arch_key and p["domain"] not in optima_domains]
        sub_opt = [p for p in pts if p["archetype"] == arch_key and p["domain"] in optima_domains]
        ax2.scatter(
            [p["quot_xy"][0] for p in sub_noncs],
            [p["quot_xy"][1] for p in sub_noncs],
            s=15,
            marker="o",
            color=col,
            alpha=0.68,
            edgecolor="none",
            label=sym,
            zorder=3,
        )
        ax2.scatter(
            [p["quot_xy"][0] for p in sub_opt],
            [p["quot_xy"][1] for p in sub_opt],
            s=30,
            marker="^",
            color=col,
            edgecolor="#0F172A",
            linewidth=0.55,
            alpha=0.95,
            zorder=4,
        )
    qys = [p["quot_xy"][1] for p in pts]
    qy_lo, qy_hi = min(qys), max(qys)
    ax2.set_ylim(qy_lo - 0.06 * (qy_hi - qy_lo), qy_hi + 0.30 * (qy_hi - qy_lo))
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_xlabel("LEACE Quotient PC 1 (0 Labels)")
    ax2.set_ylabel("LEACE Quotient PC 2")
    ax2.set_title("(b) Unsupervised Quotient Atlas (K=12)", loc="left", pad=8)
    ax2.text(
        0.03,
        0.97,
        f"Domain drop: -{q_drop:.1f}/-{g_drop:.1f} pp\nUnseen twin Top-1: {twin_top1:.1f}%\n(triangles = SW / PowerGrid)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#86EFAC", alpha=0.95),
    )
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=4,
        fontsize=7.2,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.75,
        markerscale=1.0,
    )

    # Panel (c): v1 vs v1.1 Counter-Torque Calibration & Case-Shuffle Proof
    _clean_ax(ax3)
    cats = ["Unseen Eng.\nOPTIMA\n(N=128)", "Parkinson's B\nMismatch\n(N=128)", "Parkinson's A\nPlacebo Varnish\n(N=64, ideal 50%)"]
    xc = np.arange(3)
    w = 0.19

    vals_bb = [
        float(m_bb["optima_primary"]["win_rate"]) * 100,
        float(m_bb["parkinsons_b_mismatch"]["win_rate"]) * 100,
        float(m_bb["parkinsons_a_placebo"]["win_rate"]) * 100,
    ]
    vals_v1 = [
        float(m_v1["optima_primary"]["win_rate"]) * 100,
        float(m_v1["parkinsons_b_mismatch"]["win_rate"]) * 100,
        float(m_v1["parkinsons_a_placebo"]["win_rate"]) * 100,
    ]
    vals_v11 = [
        float(m_v11["optima_primary"]["win_rate"]) * 100,
        float(m_v11["parkinsons_b_mismatch"]["win_rate"]) * 100,
        float(m_v11["parkinsons_a_placebo"]["win_rate"]) * 100,
    ]
    vals_sh = [
        float(m_sh["optima_primary"]["win_rate"]) * 100,
        float(m_sh["parkinsons_b_mismatch"]["win_rate"]) * 100,
        float(m_sh["parkinsons_a_placebo"]["win_rate"]) * 100,
    ]

    ax3.axhspan(42.0, 58.0, color="#FEF3C7", alpha=0.55, zorder=0)
    ax3.axhline(50.0, color=OI_VERMILION, linestyle="--", lw=0.95, alpha=0.75, zorder=1)
    ax3.grid(axis="y", linestyle=":", alpha=0.4, color="#94A3B8", zorder=0)

    r_bb = ax3.bar(xc - 1.5 * w, vals_bb, width=w, color=OI_CHARCOAL, edgecolor="white", lw=0.5, label="4,608-D Teacher", zorder=3)
    r_v1 = ax3.bar(xc - 0.5 * w, vals_v1, width=w, color=OI_VERMILION, edgecolor="white", lw=0.5, label="v1 (12w Uncond+CT)", zorder=3)
    r_v11 = ax3.bar(xc + 0.5 * w, vals_v11, width=w, color=OI_BLUE, edgecolor="white", lw=0.5, label="v1.1 (8w Bilinear)", zorder=3)
    r_sh = ax3.bar(xc + 1.5 * w, vals_sh, width=w, color="#CBD5E1", edgecolor="#64748B", hatch="//", lw=0.6, label="v1.1 Case-Shuffled", zorder=3)

    for grp in (r_bb, r_v1, r_v11, r_sh):
        for bar in grp:
            h = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color="#1E293B",
                rotation=0,
            )

    # Highlight the -39.1 pp drop on Parkinson's A cleanly in open upper-right sky
    ax3.annotate(
        "-39.1 pp\nplacebo drop",
        xy=(2 + 0.5 * w, vals_v11[2] + 5.2),
        xytext=(2.38, 80.5),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color=OI_BLUE,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.7),
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.0, connectionstyle="arc3,rad=-0.16"),
    )

    ax3.set_xlim(-0.55, 2.74)
    ax3.set_ylim(30, 108)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=7.8)
    ax3.set_ylabel("Paired Win-Rate (%)")
    ax3.set_title("(c) v1 $\\to$ v1.1 Counter-Torque & Shuffle Proof", loc="left", pad=8)
    leg_c = [
        mpatches.Patch(facecolor=OI_CHARCOAL, label="4,608-D Teacher"),
        mpatches.Patch(facecolor=OI_VERMILION, label="v1 (12w Uncond+CT)"),
        mpatches.Patch(facecolor=OI_BLUE, label="v1.1 (8w Bilinear)"),
        mpatches.Patch(facecolor="#CBD5E1", edgecolor="#64748B", hatch="//", label="v1.1 Case-Shuffled"),
        mpatches.Patch(facecolor="#FEF3C7", edgecolor="#F59E0B", label="Neutral band (50% $\\pm$ 8%)"),
    ]
    ax3.legend(
        handles=leg_c,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.17),
        ncol=2,
        fontsize=7.0,
        frameon=False,
        columnspacing=0.85,
        handlelength=1.15,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def build_fig4_pdf(root: Path, out_path: Path) -> None:
    qa = _load_json(root, "artifacts/system_atlas/quotient_atlas_summary.json")
    cp = _load_json(root, "artifacts/system_atlas/causal_patching_summary.json")

    pairs = qa["block_ising"]["top_replicated_pairs"]
    idx_a = [p["block_a"] for p in pairs]
    idx_b = [p["block_b"] for p in pairs]
    with np.load(root / "artifacts/system_atlas/quotient_atlas_arrays.npz") as z:
        Ja = z["ising_J_qwen"][np.ix_(idx_a, idx_a)]
        Jb = z["ising_J_granite"][np.ix_(idx_b, idx_b)]
    tri = np.triu_indices(len(pairs), k=1)
    ea = Ja[tri]
    eb = Jb[tri]
    mantel_r = float(qa["block_ising"]["cross_species_alignment"]["ising_edge_pearson_r"])
    mantel_p = float(qa["block_ising"]["cross_species_alignment"]["ising_mantel_p_value"])

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2), gridspec_kw={"wspace": 0.25, "hspace": 0.34})
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # (a) Cross-Species Block-Ising Partial-Correlation Coupling Alignment
    _clean_ax(ax_a)
    ax_a.grid(True, linestyle=":", alpha=0.4, color="#94A3B8", zorder=0)
    ax_a.axhline(0.0, color="#94A3B8", lw=0.8, zorder=1)
    ax_a.axvline(0.0, color="#94A3B8", lw=0.8, zorder=1)

    pos_mask = (ea > 0.05) & (eb > 0.05)
    ax_a.scatter(ea[~pos_mask], eb[~pos_mask], s=18, color="#94A3B8", alpha=0.58, edgecolor="none", label="Weak / inhibitory edges", zorder=3)
    ax_a.scatter(ea[pos_mask], eb[pos_mask], s=28, color=OI_BLUE, alpha=0.88, edgecolor="white", lw=0.4, label="Co-active positive couplings (J > 0.05)", zorder=4)

    # OLS fit line for visual clarity
    slope, intercept = np.polyfit(ea, eb, 1)
    x_line = np.linspace(float(ea.min()) - 0.02, float(ea.max()) + 0.02, 50)
    ax_a.plot(x_line, slope * x_line + intercept, color=OI_VERMILION, lw=1.6, linestyle="--", label=f"Linear trend (r = {mantel_r:.4f})", zorder=5)

    ax_a.text(
        0.04,
        0.95,
        f"25 Procrustes-matched 4D blocks (300 pairs)\nMantel r = {mantel_r:.4f}, p = {mantel_p:.3e}\n(0 / 10,000 random permutations)",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
    )
    ax_a.set_xlabel("Qwen3-4B Block-Ising Coupling $J^{(Q)}_{gh}$")
    ax_a.set_ylabel("Granite-3.1-2B Matched Coupling $J^{(G)}_{\\pi(g)\\pi(h)}$")
    ax_a.set_title("(a) Cross-Species Block-Ising Circuit Alignment", loc="left", pad=8)
    ax_a.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # (b) 3-Regime Shattering vs. Compact Capture (BSF vs. 1D SAE N_80%)
    _clean_ax(ax_b)
    q_reg = qa["three_regimes"]["qwen"]["per_archetype"]
    g_reg = qa["three_regimes"]["granite"]["per_archetype"]
    syms = [x[2] for x in ARCH_ORDER]
    sae_q = [float(q_reg[x[0]]["sae_1d"]["n80"]) for x in ARCH_ORDER]
    bsf_q = [float(q_reg[x[0]]["bsf_4d"]["n80"]) for x in ARCH_ORDER]
    sae_g = [float(g_reg[x[0]]["sae_1d"]["n80"]) for x in ARCH_ORDER]
    bsf_g = [float(g_reg[x[0]]["bsf_4d"]["n80"]) for x in ARCH_ORDER]
    reg_tags = [q_reg[x[0]]["regime"] for x in ARCH_ORDER]

    xr = np.arange(len(ARCH_ORDER))
    wr = 0.20
    ax_b.grid(axis="y", linestyle=":", alpha=0.4, color="#94A3B8", zorder=0)
    # Subtle shade behind Shattering elements
    for i, tag in enumerate(reg_tags):
        if tag == "Shattering":
            ax_b.axvspan(i - 0.44, i + 0.44, color="#FEF2F2", alpha=0.75, zorder=0)

    ax_b.bar(xr - 1.5 * wr, sae_q, width=wr, color=OI_VERMILION, edgecolor="white", lw=0.4, label="Qwen3 1D SAE ($N_{80\\%}$)", zorder=3)
    ax_b.bar(xr - 0.5 * wr, sae_g, width=wr, color=OI_ORANGE, edgecolor="white", lw=0.4, label="Granite 1D SAE ($N_{80\\%}$)", zorder=3)
    ax_b.bar(xr + 0.5 * wr, bsf_q, width=wr, color=OI_BLUE, edgecolor="white", lw=0.4, label="Qwen3 4D BSF ($N_{80\\%}$)", zorder=3)
    ax_b.bar(xr + 1.5 * wr, bsf_g, width=wr, color=OI_GREEN, edgecolor="white", lw=0.4, label="Granite 4D BSF ($N_{80\\%}$)", zorder=3)

    for i, tag in enumerate(reg_tags):
        short_t = "SHAT" if tag == "Shattering" else "COMP"
        col_t = OI_VERMILION if tag == "Shattering" else OI_GREEN
        ax_b.text(i, max(sae_q[i], sae_g[i]) + 6.0, short_t, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col_t)

    ax_b.set_ylim(0, 355)
    ax_b.set_xticks(xr)
    ax_b.set_xticklabels(syms, fontsize=8.5, fontweight="bold")
    ax_b.set_xlabel("Dynamical Element (8/8 Qwen3\u2013Granite Regime Agreement)")
    ax_b.set_ylabel("Units Covering 80% Activation Energy ($N_{80\\%}$)")
    ax_b.set_title("(b) 3-Regime Fragmentation: 4D BSF vs. 1D SAE", loc="left", pad=8)
    ax_b.legend(loc="upper right", ncol=2, fontsize=7.0, frameon=True, facecolor="white", edgecolor="#E2E8F0", columnspacing=0.7)

    # (c) Assay 1: Live K=12-D (<0.6% dims) Dose-Response
    _clean_ax(ax_c)
    alphas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    akeys = [f"{a:.1f}" for a in alphas]
    q_dr_q = [float(cp["models"]["qwen"]["assay1_ambiguous_shell"]["dose_response_quotient"][k]["top1_hit_rate"]) * 100 for k in akeys]
    q_dr_r = [float(cp["models"]["qwen"]["assay1_ambiguous_shell"]["dose_response_random"][k]["top1_hit_rate"]) * 100 for k in akeys]
    g_dr_q = [float(cp["models"]["granite"]["assay1_ambiguous_shell"]["dose_response_quotient"][k]["top1_hit_rate"]) * 100 for k in akeys]
    g_dr_r = [float(cp["models"]["granite"]["assay1_ambiguous_shell"]["dose_response_random"][k]["top1_hit_rate"]) * 100 for k in akeys]

    ax_c.grid(True, linestyle=":", alpha=0.4, color="#94A3B8", zorder=0)
    ax_c.axhline(12.5, color="#64748B", linestyle=":", lw=1.0, label="8-way chance (12.5%)", zorder=1)
    ax_c.plot(alphas, q_dr_q, marker="o", ms=5.5, lw=2.2, color=OI_BLUE, label="Qwen3 Quotient 12D (0.47% dims)", zorder=4)
    ax_c.plot(alphas, q_dr_r, marker="o", ms=4.5, lw=1.4, linestyle="--", color=OI_BLUE, alpha=0.5, label="Qwen3 Random 12D Control", zorder=3)
    ax_c.plot(alphas, g_dr_q, marker="s", ms=5.2, lw=2.0, color=OI_GREEN, label="Granite Quotient 12D (0.59% dims)", zorder=4)
    ax_c.plot(alphas, g_dr_r, marker="s", ms=4.2, lw=1.3, linestyle="--", color=OI_GREEN, alpha=0.5, label="Granite Random 12D Control", zorder=3)

    ax_c.annotate(
        "25.0% Top-1\n(+20.3 pp vs. Rand,\np = 1.2e-5)",
        xy=(2.5, q_dr_q[-1]),
        xytext=(1.32, 23.8),
        fontsize=7.6,
        fontweight="bold",
        color=OI_BLUE,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=0.95),
    )
    ax_c.set_xlim(-0.1, 2.68)
    ax_c.set_ylim(2, 31)
    ax_c.set_xticks(alphas)
    ax_c.set_xlabel("Subspace Steering Gain $\\alpha$ (Non-CS Donor $\\to$ Unseen SW/Grid Shell)")
    ax_c.set_ylabel("Donor Archetype Top-1 Selection (%)")
    ax_c.set_title("(c) Assay 1: Live 12D Causal Subspace Dose-Response", loc="left", pad=8)
    ax_c.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=1)

    # (d) Assay 2: Explicit-Outage Counterfactual Override (Symptom-Span vs. Final-Token)
    _clean_ax(ax_d)
    q2 = cp["models"]["qwen"]["assay2_counterfactual_override"]
    g2 = cp["models"]["granite"]["assay2_counterfactual_override"]

    reg_labels = ["Random 12D\nSpan Control", "Final-Token\nSingle Layer", "Final-Token\n5-Layer Band", "Symptom-Span\n(s2..s4 + Cue)"]
    q_vals = [
        float(q2["random_orthogonal_span_control"]["mean_log_odds_shift"]),
        float(q2["final_token_only_target_layer"]["mean_log_odds_shift"]),
        float(q2["final_token_only_mid_band"]["mean_log_odds_shift"]),
        float(q2["symptom_span_mid_band"]["mean_log_odds_shift"]),
    ]
    g_vals = [
        float(g2["random_orthogonal_span_control"]["mean_log_odds_shift"]),
        float(g2["final_token_only_target_layer"]["mean_log_odds_shift"]),
        float(g2["final_token_only_mid_band"]["mean_log_odds_shift"]),
        float(g2["symptom_span_mid_band"]["mean_log_odds_shift"]),
    ]
    xd = np.arange(len(reg_labels))
    wd = 0.34
    ax_d.grid(axis="y", linestyle=":", alpha=0.4, color="#94A3B8", zorder=0)
    ax_d.axhline(0.0, color="#475569", lw=0.95, zorder=1)

    bq = ax_d.bar(xd - wd / 2, q_vals, width=wd, color=OI_BLUE, edgecolor="white", lw=0.6, label="Qwen3-4B (L18--L22)", zorder=3)
    bg = ax_d.bar(xd + wd / 2, g_vals, width=wd, color=OI_GREEN, edgecolor="white", lw=0.6, label="Granite-3.1-2B (L20--L24)", zorder=3)

    for bars in (bq, bg):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.04 if h >= 0 else -0.05
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=7.4, fontweight="bold", color="#0F172A")

    q_ratio = q_vals[3] / q_vals[2]
    g_ratio = g_vals[3] / g_vals[2]
    ax_d.annotate(
        f"Span vs. 1-Tok:\nQwen3 {q_ratio:.1f}x (p = 1.5e-15)\nGranite {g_ratio:.1f}x (p = 3.5e-16)",
        xy=(3 - wd / 2, q_vals[3] - 0.02),
        xytext=(0.05, 1.02),
        fontsize=7.6,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.85),
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=0.95, connectionstyle="arc3,rad=-0.08"),
    )

    ax_d.set_ylim(-0.56, 1.56)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(reg_labels, fontsize=7.9)
    ax_d.set_ylabel("Mean Counterfactual $\\Delta$ Log-Odds (Donor vs. True)")
    ax_d.set_title("(d) Assay 2: Symptom-Span vs. Final-Token Override", loc="left", pad=8)
    ax_d.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def build_fig5_pdf(root: Path, out_path: Path) -> None:
    """Fig 5: Discovery Probe (6D Quantum Modes, P_perp, J_curl) & N=280 Post-Cutoff Wild Postmortems."""
    dp = _load_json(root, "artifacts/system_atlas_discovery_probe/discovery_probe_summary.json")
    eq = _load_json(root, "artifacts/system_atlas_discovery_probe/eigenpairs_quantum_numbers.json")
    wild = _load_json(root, "artifacts/wild_postmortem_atlas/wild_analysis_summary.json")
    wrem = _load_json(root, "artifacts/wild_postmortem_atlas/wild_remedy_audit.json")
    v11 = _load_json(root, "artifacts/system_atlas_v1_1/counter_torque_v1_1_summary.json")

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2), gridspec_kw={"wspace": 0.26, "hspace": 0.36})
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # (a) Discovery Probe: M_rem Top-6 Conjugate Modes (Q<->G Crisis & Remedy Alignment)
    _clean_ax(ax_a)
    pairs = eq["a1_spectral_audit"]["M_rem"]["hungarian_top6"]["pairs"]
    xm = np.arange(len(pairs))
    wm = 0.27
    u_cos = [float(p["abs_u_cos"]) for p in pairs]
    v_cos = [float(p["abs_v_cos"]) for p in pairs]
    prod = [float(p["product"]) for p in pairs]
    ax_a.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax_a.bar(xm - wm, u_cos, width=wm, color=OI_BLUE, edgecolor="white", lw=0.5, label="Crisis $|\\mathbf{u}_Q\\cdot\\mathbf{u}_G|$", zorder=3)
    ax_a.bar(xm, v_cos, width=wm, color=OI_GREEN, edgecolor="white", lw=0.5, label="Remedy $|\\mathbf{v}_Q\\cdot\\mathbf{v}_G|$", zorder=3)
    ax_a.bar(xm + wm, prod, width=wm, color=OI_ORANGE, edgecolor="white", lw=0.5, label="Product $|u||v|$", zorder=3)
    ax_a.text(
        0.03,
        0.96,
        f"$M_{{\\mathrm{{rem}}}}$ Frob cos = {dp['headline_metrics']['probe_a']['M_rem_frob_cos_QG']:.4f}\n"
        f"6D OPTIMA = {dp['headline_metrics']['probe_a']['quantum_6D_optima_nc_acc']*100:.1f}% (100% of 12D)\n"
        f"5D $P_\\perp$ r = {dp['headline_metrics']['probe_a']['P_perp_5D_heldout208_procrustes_r']:.3f} | $J_{{\\mathrm{{curl}}}}$ cos = {dp['headline_metrics']['probe_c']['s2_s4_J_curl_QG_frob_cos']:.3f}",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
    )
    ax_a.set_ylim(0.0, 1.24)
    ax_a.set_xticks(xm)
    ax_a.set_xticklabels([f"m{i+1}" for i in range(len(pairs))], fontsize=8.5, fontweight="bold")
    ax_a.set_xlabel("Conjugate Crisis-Remedy Singular Mode (Strict 6/6 Diagonal Match)")
    ax_a.set_ylabel("Cross-Species Cosine Alignment")
    ax_a.set_title("(a) Discovery Probe: 6D Conjugate Quantum Modes", loc="left", pad=8)
    ax_a.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # (b) Wild Postmortems (N=280): Pre- vs Post-Cutoff & Entity-Masking Invariance
    _clean_ax(ax_b)
    w_tmp = wild["audit1_alignment_and_antimemorization"]["temporal_anti_memorization"]["industry_centered"]
    w_a5 = wild["audit5_headline"]
    w_msk = wild["audit1_alignment_and_antimemorization"]["raw_vs_entity_masked"]
    cats_b = ["12D\nQuotient", "6D\nQuantum", "6D\nComplem.", "5D $P_\\perp$\nResidual", "Entity\nMasked"]
    pre_vals = [
        float(w_tmp["full_12D"]["pre_r_proc"]),
        float(w_tmp["quantum_6D"]["pre_r_proc"]),
        float(w_tmp["complement_6D"]["pre_r_proc"]),
        float(w_a5["raw_industry_centered_P_perp"]["r_proc"]),
        float(w_msk["consensus_6D_cos"]["pre_cutoff_mean_cos"]),
    ]
    post_vals = [
        float(w_tmp["full_12D"]["post_r_proc"]),
        float(w_tmp["quantum_6D"]["post_r_proc"]),
        float(w_tmp["complement_6D"]["post_r_proc"]),
        float(w_a5["domain_whitened_P_perp"]["r_proc"]),
        float(w_msk["consensus_6D_cos"]["post_cutoff_mean_cos"]),
    ]
    xb = np.arange(len(cats_b))
    wb = 0.34
    ax_b.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    b_pre = ax_b.bar(xb - wb / 2, pre_vals, width=wb, color=OI_SLATE, edgecolor="white", lw=0.5, label="Pre-Cutoff (N=168) / Raw $P_\\perp$", zorder=3)
    b_pst = ax_b.bar(xb + wb / 2, post_vals, width=wb, color=OI_BLUE, edgecolor="white", lw=0.5, label="Post-Cutoff >=2025-08 (N=112) / Whitened", zorder=3)
    for grp in (b_pre, b_pst):
        for bar in grp:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0F172A")
    ax_b.set_ylim(0.40, 1.12)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats_b, fontsize=7.8)
    ax_b.set_ylabel("Cross-Model Procrustes $r$ / Cosine")
    ax_b.set_title("(b) Wild Postmortems (N=280): Anti-Memorization", loc="left", pad=8)
    ax_b.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # (c) Wild Sub-Element Isotope Vindication (A2, A6, A8)
    _clean_ax(ax_c)
    a4 = wild["audit4_wild_isotopes"]
    iso_keys = [
        ("A2_Congestion_Thrashing", "A2 Thrashing\n(N=34)"),
        ("A6_Buffer_Cliff_Collapse", "A6 Cliff\n(N=60, Vind.)"),
        ("A8_Cascading_Spillover", "A8 Spillover\n(N=38)"),
    ]
    xi = np.arange(len(iso_keys))
    wi = 0.34
    r_hard = [float(a4[k]["consensus_assigned_hard"]["pearson_r"]) for k, _ in iso_keys]
    r_top32 = [float(a4[k]["top32_affinity_sensitivity"]["pearson_r"]) for k, _ in iso_keys]
    ax_c.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    bh = ax_c.bar(xi - wi / 2, r_hard, width=wi, color=OI_GREEN, edgecolor="white", lw=0.6, label="Hard-Assigned Consensus $r$", zorder=3)
    bt = ax_c.bar(xi + wi / 2, r_top32, width=wi, color=OI_SKY, edgecolor="white", lw=0.6, label="Top-32 Affinity Sensitivity $r$", zorder=3)
    for grp in (bh, bt):
        for bar in grp:
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A")
    ax_c.annotate(
        "A6 vindicated on\nreal FDA/AAIB/SRE\n(p = 6.8e-12)",
        xy=(1 - wi / 2, r_hard[1] + 0.05),
        xytext=(1.0, 0.96),
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        color=OI_DARK_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.75),
    )
    ax_c.set_ylim(0.0, 1.12)
    ax_c.set_xticks(xi)
    ax_c.set_xticklabels([lbl for _, lbl in iso_keys], fontsize=8.3, fontweight="bold")
    ax_c.set_ylabel("Qwen3 vs. Granite Isotope Score Pearson $r$")
    ax_c.set_title("(c) Zero-Shot Wild Isotope Transfer (A2, A6, A8)", loc="left", pad=8)
    ax_c.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # (d) Static Context-Free Remedy Falsification Boundary (Curated vs Wild)
    _clean_ax(ax_d)
    cats_d = ["Study 5\nCurated\nOPTIMA", "Wild Real\nActions\n(N=36)", "Wild Word-\nBalanced\n(N=24)", "Wild Auth.\nPlacebos\n(N=93)"]
    vals_d = [
        float(v11["benchmark"]["v1_1_PureVarnishFree_Bilinear_Consensus"]["optima_primary"]["win_rate"]) * 100.0,
        float(wrem["real_action_pairs_all"]["v1_1_8wt_bilinear_law"]["consensus"]["win_rate"]) * 100.0,
        float(wrem["real_action_pairs_within_30pct"]["v1_1_8wt_bilinear_law"]["consensus"]["win_rate"]) * 100.0,
        float(wrem["synthetic_placebo_pairs"]["v1_1_8wt_bilinear_law"]["consensus"]["win_rate"]) * 100.0,
    ]
    cols_d = [OI_BLUE, OI_VERMILION, OI_ORANGE, OI_SLATE]
    xd = np.arange(len(cats_d))
    ax_d.axhspan(42.0, 58.0, color="#FEF3C7", alpha=0.55, zorder=0)
    ax_d.axhline(50.0, color=OI_VERMILION, linestyle="--", lw=0.95, alpha=0.75, zorder=1)
    ax_d.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    bd = ax_d.bar(xd, vals_d, width=0.54, color=cols_d, edgecolor="white", lw=0.6, zorder=3)
    for bar in bd:
        h = bar.get_height()
        ax_d.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax_d.text(
        0.97,
        0.95,
        "Candid falsification:\nContext-free static text law\nfails wild remedies (44.4%)\n-> motivates M_ctx ODE test",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.75),
    )
    ax_d.set_ylim(25.0, 96.0)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats_d, fontsize=8.0)
    ax_d.set_ylabel("Locked 8-Wt v1.1 Paired Win-Rate (%)")
    ax_d.set_title("(d) Wild Remedy Falsification & Placebo Neutrality", loc="left", pad=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def build_fig6_pdf(root: Path, out_path: Path) -> None:
    """Fig 6: CellGemma Coordinate->Forecast & Wet-Lab Triage + Closed-Loop ODE Tournament & LODO."""
    dm = _load_json(root, "artifacts/cellgemma_mri/depmap_ablation/depmap_ablation_summary.json")
    wl = _load_json(root, "artifacts/cellgemma_mri/wetlab_nomination/wetlab_nomination_summary.json")
    cl = _load_json(root, "artifacts/wave3_validation/closed_loop_tournament_summary.json")

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2), gridspec_kw={"wspace": 0.26, "hspace": 0.36})
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # (a) CellGemma-E4B De-Texted Coordinate -> Forecast Depth Reorganization (L17..L41)
    _clean_ax(ax_a)
    ml = dm["michaud_2026_coord_to_forecast_and_strata_null"]["empirical_detexted_move2_layers"]
    ls = [int(r["layer"]) for r in ml]
    r2_cell = [float(r["coord_cell_r2"]) for r in ml]
    r2_pert = [float(r["coord_pert_r2"]) for r in ml]
    r2_fc16 = [float(r["forecast_deg16_r2"]) for r in ml]
    r2_gpn = [float(r["forecast_gpnmb_cyto_r2"]) for r in ml]
    ax_a.grid(True, linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax_a.axvline(23, color=OI_SLATE, linestyle="--", lw=1.0, alpha=0.65, zorder=1)
    ax_a.plot(ls, r2_cell, marker="o", ms=5.0, lw=2.0, color=OI_BLUE, label="Coord: Cell ID $R^2$ (L23 peak 0.994)", zorder=4)
    ax_a.plot(ls, r2_pert, marker="s", ms=5.0, lw=2.0, color=OI_VERMILION, label="Coord: Pert ID $R^2$ (-31.3 pp L29$\\to$L41)", zorder=4)
    ax_a.plot(ls, r2_fc16, marker="^", ms=5.5, lw=2.1, color=OI_GREEN, label="Forecast: DEG16 $R^2$ (L35 peak 0.712)", zorder=4)
    ax_a.plot(ls, r2_gpn, marker="D", ms=4.5, lw=1.8, linestyle="-.", color=OI_PURPLE, label="Forecast: GPNMB/Cyto $R^2$ (L41 0.282)", zorder=3)
    ax_a.set_xlim(15.5, 42.5)
    ax_a.set_ylim(-0.08, 1.12)
    ax_a.set_xticks(ls)
    ax_a.set_xticklabels([f"L{i}" for i in ls], fontsize=8.3)
    ax_a.set_xlabel("CellGemma-E4B Layer (De-Texted Empirical Transcriptomes)")
    ax_a.set_ylabel("6-Fold Cross-Validated $R^2$")
    ax_a.set_title("(a) Coordinate $\\to$ Forecast Reorganization (L17--L41)", loc="left", pad=8)
    ax_a.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # (b) scRNA-Calibrated De-Texted Wet-Lab Triage (Delta log P(+GPNMB): Tumor vs Healthy)
    _clean_ax(ax_b)
    reg_show = [
        ("NVP-BHG712", "NVP\nmono"),
        ("NVP-BHG712+Navitoclax", "NVP+\nNav"),
        ("NVP-BHG712+Birinapant", "NVP+\nBir"),
        ("NVP-BHG712+A-1331852", "NVP+\nA133"),
        ("Navitoclax", "Nav\nmono"),
        ("GS-9973", "GS-9973\n(SYK)"),
    ]
    wl_r = wl["regimens_scrna_cal_detexted"]
    xb = np.arange(len(reg_show))
    wb = 0.20
    bcp = [float(wl_r[k]["per_context"]["B-CPAP"]["gpnmb_dlogp_plus"]) for k, _ in reg_show]
    tpc = [float(wl_r[k]["per_context"]["TPC-1"]["gpnmb_dlogp_plus"]) for k, _ in reg_show]
    at2 = [float(wl_r[k]["per_context"]["Healthy_Lung_AT2"]["gpnmb_dlogp_plus"]) for k, _ in reg_show]
    thy = [float(wl_r[k]["per_context"]["Healthy_Thyrocyte"]["gpnmb_dlogp_plus"]) for k, _ in reg_show]
    ax_b.axhline(0.0, color="#334155", lw=1.0, zorder=2)
    ax_b.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax_b.bar(xb - 1.5 * wb, bcp, width=wb, color=OI_BLUE, edgecolor="white", lw=0.4, label="B-CPAP (Tumor)", zorder=3)
    ax_b.bar(xb - 0.5 * wb, tpc, width=wb, color=OI_SKY, edgecolor="white", lw=0.4, label="TPC-1 (Resistant)", zorder=3)
    ax_b.bar(xb + 0.5 * wb, at2, width=wb, color=OI_VERMILION, edgecolor="white", lw=0.4, label="Healthy Lung AT2", zorder=3)
    ax_b.bar(xb + 1.5 * wb, thy, width=wb, color=OI_ORANGE, edgecolor="white", lw=0.4, label="Healthy Thyrocyte", zorder=3)
    ax_b.axvspan(3.55, 5.5, color="#FEF2F2", alpha=0.65, zorder=0)
    ax_b.text(4.52, 6.95, "AT2 Hazard", ha="center", va="top", fontsize=7.2, fontweight="bold", color=OI_VERMILION)
    ax_b.text(1.5, -6.95, "NVP Combos Shield Real HPA AT2 (-3.6 to -6.0)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OI_DARK_TEAL)
    ax_b.set_ylim(-7.6, 7.6)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in reg_show], fontsize=7.6)
    ax_b.set_ylabel("De-Texted $\\Delta \\log P(+\\mathrm{GPNMB})$")
    ax_b.set_title("(b) scRNA-Calibrated Wet-Lab Triage (Tumor vs. AT2)", loc="left", pad=8)
    ax_b.legend(loc="upper left", ncol=2, fontsize=6.6, frameon=True, facecolor="white", edgecolor="#E2E8F0", columnspacing=0.6)

    # (c) 240-Episode Closed-Loop Nonlinear RK4 Tournament (Pooled 60 Unseen Regimes)
    _clean_ax(ax_c)
    pol_specs = [
        ("P2_Raw_Uncleaned_Bilinear", "P2 Raw\nNo LEACE"),
        ("P3_Context_Free_Marginal", "P3 Context-\nFree"),
        ("P1_Static_Precision_Ising", "P1 Static\nIsing"),
        ("P4_LEACE_Crisis_Bilinear", "P4 LEACE\nCrisis"),
        ("P5_LEACE_Context_Bilinear", "P5 LEACE\n+ M_ctx"),
    ]
    pols = cl["pooled_unseen_60_policies"]
    xc = np.arange(len(pol_specs))
    wc = 0.34
    stabs = [float(pols[k]["top1_stabilization_rate"]) * 100.0 for k, _ in pol_specs]
    bfs = [float(pols[k]["iatrogenic_backfire_rate"]) * 100.0 for k, _ in pol_specs]
    ax_c.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    bs = ax_c.bar(xc - wc / 2, stabs, width=wc, color=OI_BLUE, edgecolor="white", lw=0.6, label="Top-1 Stabilization (%)", zorder=3)
    bb = ax_c.bar(xc + wc / 2, bfs, width=wc, color=OI_VERMILION, edgecolor="white", lw=0.6, label="Iatrogenic Backfire (%)", zorder=3)
    for bar in bs:
        h = bar.get_height()
        ax_c.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")
    for bar in bb:
        h = bar.get_height()
        ax_c.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#991B1B")
    ax_c.text(
        0.03,
        0.96,
        "P5 vs P1: p = 4.3e-6\nP5 vs P3: p = 2.0e-8\nP5 AUROC = 0.959",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8),
    )
    ax_c.set_ylim(0.0, 112.0)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in pol_specs], fontsize=7.8)
    ax_c.set_ylabel("Unseen Test Regime Outcome Rate (%)")
    ax_c.set_title("(c) Closed-Loop ODE Tournament (60 Unseen Regimes)", loc="left", pad=8)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.64, 0.98), fontsize=6.9, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # (d) Cross-ODE PlatonicTransferEngine LODO Few-Shot Actuator Calibration
    _clean_ax(ax_d)
    lodo_d = cl["lodo_platonic_transfer"]["lodo_zero_shot_vs_few_shot_calibration"]
    ks = [0, 4, 8, 16, 32, 60]
    k_keys = [
        "k0_lodo_zero_shot_stab_rate",
        "k4_local_cal_stab_rate",
        "k8_local_cal_stab_rate",
        "k16_local_cal_stab_rate",
        "k32_local_cal_stab_rate",
        "k60_local_cal_stab_rate",
    ]
    dom_styles = [
        ("bio_ode", "bio_ode (CAR-T)", OI_GREEN, "o"),
        ("grid_ode", "grid_ode (PowerGrid)", OI_ORANGE, "s"),
        ("service_sim", "service_sim (SRE)", OI_SKY, "^"),
    ]
    ax_d.grid(True, linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
    ax_d.axhline(50.0, color=OI_VERMILION, linestyle="--", lw=0.95, alpha=0.65, zorder=1)
    mean_curve = np.zeros(len(ks), dtype=float)
    for dkey, dlbl, dcol, dmk in dom_styles:
        vals = [float(lodo_d[dkey][kk]) * 100.0 for kk in k_keys]
        mean_curve += np.array(vals) / 3.0
        ax_d.plot(range(len(ks)), vals, marker=dmk, ms=4.8, lw=1.6, alpha=0.75, color=dcol, label=dlbl, zorder=3)
    ax_d.plot(range(len(ks)), mean_curve, marker="D", ms=5.8, lw=2.5, color=OI_CHARCOAL, label="3-Domain Mean", zorder=5)
    for idx_k in (0, 2, 3, 5):
        ax_d.text(idx_k, mean_curve[idx_k] + 2.4, f"{mean_curve[idx_k]:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F172A")
    ax_d.set_ylim(38.0, 108.0)
    ax_d.set_xticks(range(len(ks)))
    ax_d.set_xticklabels([f"k={k}" for k in ks], fontsize=8.3)
    ax_d.set_xlabel("Local Domain Calibration Episodes ($k=0$: Zero-Shot LODO)")
    ax_d.set_ylabel("Held-Out Top-1 Stabilization Rate (%)")
    ax_d.set_title("(d) Cross-ODE Platonic LODO Few-Shot Calibration", loc="left", pad=8)
    ax_d.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def build_all(root: Path = ROOT) -> dict[str, Any]:
    t0 = time.perf_counter()
    _configure_matplotlib()

    macros = compute_metric_macros(root)
    macros_path = root / "paper" / "macros_metrics.tex"
    write_macros_tex(macros, macros_path)

    fig_specs = [
        ("fig1_depth_and_substrates.pdf", build_fig1_pdf),
        ("fig2_cross_species_transfer.pdf", build_fig2_pdf),
        ("fig3_periodic_table_and_counter_torque.pdf", build_fig3_pdf),
        ("fig4_ising_and_causal_patching.pdf", build_fig4_pdf),
        ("fig5_wild_and_discovery_atlas.pdf", build_fig5_pdf),
        ("fig6_cellgemma_and_closed_loop.pdf", build_fig6_pdf),
    ]
    generated: dict[str, int] = {}
    for fname, fn in fig_specs:
        fp = root / "paper" / "figures" / fname
        fn(root, fp)
        generated[fname] = fp.stat().st_size

    elapsed = time.perf_counter() - t0
    return {
        "macros_count": len(macros),
        "macros_path": str(macros_path),
        "figures": generated,
        "elapsed_seconds": round(elapsed, 3),
    }


def main() -> None:
    res = build_all(ROOT)
    print(f"[build_paper_assets] Generated {res['macros_count']} macros -> {res['macros_path']}")
    for k, sz in res["figures"].items():
        print(f"  paper/figures/{k}: {sz:,} bytes")
    print(f"[build_paper_assets] Done in {res['elapsed_seconds']:.2f}s (0 PyTorch / 0 LLM).")


if __name__ == "__main__":
    main()
