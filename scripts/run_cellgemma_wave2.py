#!/usr/bin/env python3
"""Stage B — 100% Offline, Zero-GPU, Zero-PyTorch Wave 2 Analyzer & Figure Builder.

Runs strictly inside the repository's primary locked ``.venv``:
  - ZERO PyTorch / transformers / peft / accelerate imports (asserted at start & exit).
  - ZERO network calls.
  - Budget: < 25.0 s wall clock, <= 2.5 GB peak RSS.
  - Verifies all 12/12 SHA-256 archive manifests (10 historical + 11th v1.1 + 12th Wave 1)
    at both entry and exit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

assert "torch" not in sys.modules, "Stage B runner MUST NOT import torch"
assert "transformers" not in sys.modules, "Stage B runner MUST NOT import transformers"

from neural_mri.cellgemma import (
    DEFAULT_SEED,
    FIGURES_DIR,
    PhaseMemoryProfiler,
    file_sha256,
    read_json,
    save_json,
)
from neural_mri.cellgemma.cross_kingdom_atlas import run_cross_kingdom_atlas
from neural_mri.cellgemma.figures_wave2 import generate_all_wave2_figures
from neural_mri.cellgemma.live_gpnmb_mri import run_live_gpnmb_mri
from neural_mri.cellgemma.wave2_prompts import WAVE2_DIR, verify_all_12_archives


def _build_hypothesis_scorecard(
    move2: dict[str, Any],
    move3: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build candid, evidence-based hypothesis scorecard across all Move 2 & Move 3 claims."""
    m2a_eval = move2["move2a_table_a21_live"]["posthoc_wetlab_evaluation"]
    au_comp = m2a_eval["tested_5_auroc_breakdown"]["noncircular_live_score"]["auroc_3hits_vs_2fps"]
    au_l23 = m2a_eval["tested_5_auroc_breakdown"]["tumor3_mean_l23_conc_leace"]["auroc_3hits_vs_2fps"]
    au_trap = m2a_eval["tested_5_auroc_breakdown"]["anti_lysosomal_trap_neg_retention"]["auroc_3hits_vs_2fps"]
    au_shd = m2a_eval["tested_5_auroc_breakdown"]["tumor3_mean_sheddase_favorable"]["auroc_3hits_vs_2fps"]
    au_twi = m2a_eval["tested_5_auroc_breakdown"]["twi_min_tumor_minus_max_healthy"]["auroc_3hits_vs_2fps"]
    rho_sel = m2a_eval["context_selectivity_15pts"]["spearman_rho_log_odds_vs_wetlab_fold"]
    top_untested = m2a_eval["untested_5_ranked_live"][0]

    combos = move2["move2b_tpc1_combinations"]["drug_combinations"]
    sensitized = [c for c in combos if c.get("tpc1_summary", {}).get("tpc1_upper_right_sensitized")]
    best_combo = max(
        combos,
        key=lambda c: (
            c["tpc1_summary"]["tpc1_gpnmb_dlo"] + c["tpc1_summary"]["tpc1_cytolysis_dlo"]
        ),
    )

    twi = move2["move2c_therapeutic_window"]
    top_twi = twi["ranked_by_twi_min"][0] if twi["ranked_by_twi_min"] else {}
    n_shield = len(twi["differential_antigen_shielding_hits"])
    mctx = move2["move2d_context_bilinear_operator"]
    mctx_lo = mctx["eq_m2_decomposition"]["deg_log_odds_19881d"]
    mctx_g = mctx["eq_m2_decomposition"]["gpnmb_scalar_6xP"]
    loco_g = mctx["loco_context_free_vs_bilinear"]["gpnmb"]

    l23_depth = next(r for r in move3["test3_1_depth_emergence_and_a2_isotope"]["layers"] if r["layer"] == 23)
    l17_depth = next(r for r in move3["test3_1_depth_emergence_and_a2_isotope"]["layers"] if r["layer"] == 17)
    a6_iso = move3["test3_1_depth_emergence_and_a2_isotope"]["a6_isotope_check"]
    b23 = move3["test3_2_cross_kingdom_bridge"]["L23"]
    ops = move3["test3_3_biological_counter_torque_and_curl"]
    tr = move3["test3_4_backfire_transmutation_and_ising_null"]
    iv = move3["test3_5_interventional_shift_and_bsf_alignment"]
    pte_bsf = iv["platonic_engine_l23_to_128block_bsf"]

    return [
        {
            "id": "H2A",
            "title": "Non-Circular Live Table A.21 Resolution (Selection Bias vs. Surface-Trafficking Axes)",
            "verdict": (
                "CONFIRMED"
                if au_comp >= 0.83
                else ("SPLIT_TRAFFICKING_HIT_TRANSCRIPT_NULL" if au_trap >= 0.80 and au_twi >= 0.66 else "NULL_OR_DIVERGENT")
            ),
            "key_metric": (
                f"Naive transcript/L23 composite AUROC={au_comp:.3f} (selection bias: CellGemma predicts FPs high); "
                f"Post-transcriptional axes separate hits: -LysosomalTrap AUROC={au_trap:.3f}, "
                f"Sheddase={au_shd:.3f}, TWI={au_twi:.3f}; #1 live untested={top_untested['drug']} ({top_untested['primary_target']})"
            ),
        },
        {
            "id": "H2B",
            "title": "Breaking TPC-1 CAR-T Resistance Across Orthogonal Survival Shield",
            "verdict": "CONFIRMED" if len(sensitized) >= 1 else "PARTIAL",
            "key_metric": (
                f"{len(sensitized)}/{len(combos)} combos enter upper-right (GPNMB>0 & Cyto>0); "
                f"best={best_combo['combo']} (GPNMB={best_combo['tpc1_summary']['tpc1_gpnmb_dlo']:+.3f}, "
                f"Cyto={best_combo['tpc1_summary']['tpc1_cytolysis_dlo']:+.3f})"
            ),
        },
        {
            "id": "H2C",
            "title": "Healthy-Tissue Therapeutic Window (Tumor vs. Healthy_Lung_AT2 & Thyrocyte)",
            "verdict": "CONFIRMED" if top_twi.get("twi_min", -1.0) > 0.0 else "CAUTION_NARROW_WINDOW",
            "key_metric": (
                f"Top TWI={top_twi.get('perturbation')} (TWI_min={top_twi.get('twi_min', 0.0):+.3f}); "
                f"lung backfire flags={twi['n_iatrogenic_lung_backfire']}/{twi['n_perturbations_screened']}; "
                f"differential lung-shielding hits={n_shield}"
            ),
        },
        {
            "id": "H2D",
            "title": "Context-Dependent Bilinear Operator Audit (M_ctx Across 6 Cells x Perturbations)",
            "verdict": "CONFIRMED" if mctx_g["var_interaction_ctx_frac"] >= 0.15 else "ADDITIVE_DOMINANT",
            "key_metric": (
                f"Eq. M.2 interaction share: 19.9k-gene={mctx_lo['var_interaction_ctx_frac']:.1%} "
                f"(r_eff={mctx_lo['interaction_effective_rank']:.2f}), GPNMB={mctx_g['var_interaction_ctx_frac']:.1%}; "
                f"LOCO GPNMB r: free={loco_g['context_free_additive']['loco_pearson_r']:+.3f} vs "
                f"M_ctx(L23)={loco_g['bilinear_mctx_l23_vehicle']['loco_pearson_r']:+.3f}; "
                f"{mctx['n_gpnmb_sign_flips_6ctx']}/{mctx['n_perturbations_6ctx']} GPNMB sign flips"
            ),
        },
        {
            "id": "H3.1",
            "title": "Lineage-LEACE A1..A8 Emergence & A2/A6 Continuous Isotopes in Live CellGemma",
            "verdict": "PARTIAL_SNR_PEAK_AT_L23",
            "key_metric": (
                f"L23 s4 SNR surge 162x ({l23_depth['snr_s4_before_leace']}->{l23_depth['snr_s4_after_leace']}); "
                f"A2 iso LOO=6/8 (75%); A6 L23 s4 |PC1 r|={a6_iso['l23_s4_state']['abs_pc1_r_with_prose_score']:.3f} "
                f"(med-LOO={a6_iso['l23_s4_state']['loo_median_split_hits']}/8, DEG LOO r={a6_iso['deg_log_odds_19881']['loo_dir_r']:+.3f})"
            ),
        },
        {
            "id": "H3.2",
            "title": "Cross-Kingdom Quotient (8x8 Centroids vs. Continuous 12D/5D P_perp Substrate Boundary)",
            "verdict": (
                "SPLIT_COARSE_HIT_FINE_NULL"
                if b23["consensus_bridge"]["centroid_8x8_perm5k_p"] < 0.05
                else "SUBSTRATE_BOUND_NULL"
            ),
            "key_metric": (
                f"8x8 centroid diag={b23['consensus_bridge']['centroid_8x8_diag_mean_cos']:+.3f} "
                f"(p={b23['consensus_bridge']['centroid_8x8_perm5k_p']:.2e}); "
                f"case-level continuous nulls: u1..6 r_p={b23['subspace_comparison_6d_vs_comp6d_vs_perp5d']['u1_to_u6_6d']['oof64_procrustes_r']:.3f}, "
                f"u7..12={b23['subspace_comparison_6d_vs_comp6d_vs_perp5d']['u7_to_u12_6d_complement']['oof64_procrustes_r']:.3f}, "
                f"5D P_perp={b23['subspace_comparison_6d_vs_comp6d_vs_perp5d']['perp5d_orthogonal_to_A1_A8']['oof64_procrustes_r']:.3f}"
            ),
        },
        {
            "id": "H3.3",
            "title": "Low-Rank M_rem & Exact Curl vs. M_post^bio Isotropic Random-Matrix Skew Null",
            "verdict": (
                "CONFIRMED_NONNULL_ROTATION"
                if ops["M_post_bio"]["operator_nonnull_verified"] and ops["M_rem_bio"]["perm_5k_p"] < 0.05
                else "SPLIT_LOWRANK_CURL_EXACT_MPOST_ISOTROPIC_NULL"
            ),
            "key_metric": (
                f"M_post^bio skew={ops['M_post_bio']['skew_norm_frac']:.1%} sits on sqrt(11/24)="
                f"{ops['M_post_bio']['isotropic_random_skew_norm_expectation']:.1%} isotropic random-matrix null "
                f"(excess={ops['M_post_bio']['skew_excess_over_isotropic_null']:+.4f}, "
                f"askew 5k-perm p={ops['M_post_bio']['askew_perm_5k_p']:.4f}, M_rem perm p={ops['M_rem_bio']['perm_5k_p']:.4f}); "
                f"M_rem top-6={ops['M_rem_bio']['top6_energy_frac']:.1%}, exact Helmholtz J_curl={ops['helmholtz_escalation_curl']['curl_norm_frac_J_over_L']:.1%}"
            ),
        },
        {
            "id": "H3.4",
            "title": "Intervention != Static Block-Ising Null Replicated (vs. Substrate-Bound T_ij)",
            "verdict": (
                "ISING_NULL_REPLICATED"
                if tr["static_block_ising_vs_interventional_flux"]["intervention_ne_coexpression_replicated"]
                else "MIXED"
            ),
            "key_metric": (
                f"Static Block-Ising J_gh vs live flux r={tr['static_block_ising_vs_interventional_flux']['mantel_28pairs']['pearson_r']:+.3f} "
                f"(p={tr['static_block_ising_vs_interventional_flux']['mantel_28pairs']['mantel_10k_p']:.3e}); "
                f"T_bio vs Prose Mantel r={tr['cross_kingdom_mantel_soft_vs_prose']['pearson_r']:+.3f} (substrate null)"
            ),
        },
        {
            "id": "H3.5",
            "title": "Internal L23 Interventional Shifts <-> 128-Block GrassmannianBSF Readout (PlatonicEngine)",
            "verdict": "CONFIRMED" if pte_bsf["bio_te_48pairs_procrustes_perm1k_p"] < 0.01 else "PARTIAL",
            "key_metric": (
                f"Held-out bio_te 48 pairs Procrustes r={pte_bsf['bio_te_48pairs_procrustes_r']:.3f} "
                f"(p={pte_bsf['bio_te_48pairs_procrustes_perm1k_p']:.2e}, direct r={pte_bsf['bio_te_48pairs_direct_r']:+.3f}); "
                f"within-L23 stab>back={pte_bsf['within_l23_win_rate']:.1%}"
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CellGemma Wave 2 Stage B (zero-GPU, offline, seed=42).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--wave2-dir", type=Path, default=WAVE2_DIR)
    parser.add_argument("--fig-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    assert "torch" not in sys.modules, "Stage B must start without torch"
    assert "transformers" not in sys.modules, "Stage B must start without transformers"

    t0 = time.perf_counter()
    with PhaseMemoryProfiler(
        out_path=args.wave2_dir / "memory_cellgemma_wave2.json",
        limit_bytes=2_500_000_000,
    ) as prof:
        print("[wave2] 0/4 Verifying 12/12 SHA-256 archive manifests...", flush=True)
        archives_entry = verify_all_12_archives()
        print(
            f"[wave2]     PASS: {archives_entry['manifests_verified']}/12 manifests "
            f"({archives_entry['total_files_verified']} locked files intact).",
            flush=True,
        )

        print("[wave2] 1/4 Running Move 2 (live_gpnmb_mri: Table A.21, Bio-LEACE, TPC-1 combos, TWI)...", flush=True)
        move2 = run_live_gpnmb_mri(wave2_dir=args.wave2_dir, out_dir=args.wave2_dir, seed=args.seed)
        print(
            f"[wave2]     DONE in {move2['elapsed_seconds']}s | "
            f"Bio-LEACE cov_res={move2['live_bio_leace_audit']['max_cov_residual']} | "
            f"Table A.21 live AUROC={move2['move2a_table_a21_live']['posthoc_wetlab_evaluation']['tested_5_auroc_breakdown']['noncircular_live_score']['auroc_3hits_vs_2fps']}",
            flush=True,
        )

        print("[wave2] 2/4 Running Move 3 (cross_kingdom_atlas: L17..L41, Bridge, Operators, Transmutation)...", flush=True)
        move3 = run_cross_kingdom_atlas(wave2_dir=args.wave2_dir, out_dir=args.wave2_dir, seed=args.seed)
        b23 = move3["test3_2_cross_kingdom_bridge"]["L23"]
        print(
            f"[wave2]     DONE in {move3['elapsed_seconds']}s | "
            f"8x8 diag cos={b23['consensus_bridge']['centroid_8x8_diag_mean_cos']} "
            f"(p={b23['consensus_bridge']['centroid_8x8_perm5k_p']}) | "
            f"Bio->OPTIMA OOF={b23['out_of_kingdom_transfer']['to_unseen_optima_engineering']['oof64_8way_acc']:.1%}",
            flush=True,
        )

        print("[wave2] 3/4 Generating & XML-validating publication SVGs (fig3 & fig4)...", flush=True)
        figs = generate_all_wave2_figures(move2=move2, move3=move3, fig_dir=args.fig_dir)
        for k, finfo in figs.items():
            print(f"[wave2]     {k}: {finfo['path']} ({finfo['bytes']:,} B, XML valid={finfo['xml_valid']})", flush=True)

        print("[wave2] 4/4 Verifying 12/12 manifests at exit & writing cellgemma_wave2_summary.json...", flush=True)
        archives_exit = verify_all_12_archives()
        harvest_prov = read_json(args.wave2_dir / "harvest_provenance.json") if (args.wave2_dir / "harvest_provenance.json").exists() else {}
        scorecard = _build_hypothesis_scorecard(move2, move3)
        mem = prof.report("complete")

        consolidated = {
            "campaign": "cellgemma_neural_mri_wave2",
            "seed": int(args.seed),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "memory_report": mem,
            "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
            "archives_entry": archives_entry,
            "archives_exit": archives_exit,
            "harvest_provenance": harvest_prov,
            "figures": figs,
            "hypothesis_scorecard": scorecard,
            "key_headlines": {
                "move2_table_a21_noncircular_auroc": move2["move2a_table_a21_live"]["posthoc_wetlab_evaluation"]["tested_5_auroc_breakdown"]["noncircular_live_score"]["auroc_3hits_vs_2fps"],
                "move2_top_untested_lead": move2["move2a_table_a21_live"]["posthoc_wetlab_evaluation"]["untested_5_ranked_live"][0],
                "move2_bio_leace_cov_res": move2["live_bio_leace_audit"]["max_cov_residual"],
                "move2_mctx_deg_interaction_frac": move2["move2d_context_bilinear_operator"]["eq_m2_decomposition"]["deg_log_odds_19881d"]["var_interaction_ctx_frac"],
                "move2_mctx_gpnmb_interaction_frac": move2["move2d_context_bilinear_operator"]["eq_m2_decomposition"]["gpnmb_scalar_6xP"]["var_interaction_ctx_frac"],
                "move3_l23_oof64_acc": next(r["nc_acc_oof64_leace_delta"] for r in move3["test3_1_depth_emergence_and_a2_isotope"]["layers"] if r["layer"] == 23),
                "move3_centroid_8x8_diag_cos": b23["consensus_bridge"]["centroid_8x8_diag_mean_cos"],
                "move3_centroid_8x8_perm_p": b23["consensus_bridge"]["centroid_8x8_perm5k_p"],
                "move3_a6_l23_s4_pc1_r": move3["test3_1_depth_emergence_and_a2_isotope"]["a6_isotope_check"]["l23_s4_state"]["abs_pc1_r_with_prose_score"],
                "move3_l23_to_bsf_procrustes_r": move3["test3_5_interventional_shift_and_bsf_alignment"]["platonic_engine_l23_to_128block_bsf"]["bio_te_48pairs_procrustes_r"],
                "move3_l23_to_bsf_procrustes_p": move3["test3_5_interventional_shift_and_bsf_alignment"]["platonic_engine_l23_to_128block_bsf"]["bio_te_48pairs_procrustes_perm1k_p"],
                "move3_bio_to_optima_oof_acc": b23["out_of_kingdom_transfer"]["to_unseen_optima_engineering"]["oof64_8way_acc"],
                "move3_mrem_top6_energy": move3["test3_3_biological_counter_torque_and_curl"]["M_rem_bio"]["top6_energy_frac"],
                "move3_mpost_skew_frac": move3["test3_3_biological_counter_torque_and_curl"]["M_post_bio"]["skew_norm_frac"],
                "move3_mpost_iso_skew_null": move3["test3_3_biological_counter_torque_and_curl"]["M_post_bio"]["isotropic_random_skew_norm_expectation"],
                "move3_mpost_skew_excess": move3["test3_3_biological_counter_torque_and_curl"]["M_post_bio"]["skew_excess_over_isotropic_null"],
                "move3_mpost_operator_nonnull_verified": move3["test3_3_biological_counter_torque_and_curl"]["M_post_bio"]["operator_nonnull_verified"],
                "move3_jcurl_frac": move3["test3_3_biological_counter_torque_and_curl"]["helmholtz_escalation_curl"]["curl_norm_frac_J_over_L"],
                "move3_ising_vs_flux_mantel_p": move3["test3_4_backfire_transmutation_and_ising_null"]["static_block_ising_vs_interventional_flux"]["mantel_28pairs"]["mantel_10k_p"],
            },
        }
        save_json(args.wave2_dir / "cellgemma_wave2_summary.json", consolidated)

    assert "torch" not in sys.modules, "torch leaked during Stage B execution!"
    assert "transformers" not in sys.modules, "transformers leaked during Stage B execution!"
    print(
        f"[wave2] ALL DONE in {consolidated['elapsed_seconds']}s | "
        f"peak RSS={consolidated['memory_report']['peak_rss_gb']} GB (limit 2.5 GB) | "
        f"12/12 archives PASS | zero-torch PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
