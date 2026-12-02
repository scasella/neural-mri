#!/usr/bin/env python3
"""100% Offline Deterministic Wave 1 Runner: CellGemma x Neural MRI (Moves 1, 4, 5 + GPNMB Scout).

Runs strictly offline from cached slices under ``artifacts/cellgemma_mri/raw_slices/``
and locked ``neural-mri`` archives:
  1. Verifies all 11 historical SHA-256 archive manifests bit-for-bit (zero mutations!).
  2. Runs Module A (``gene_atlas.py`` — 19,881-gene manifold, PLE depth, BSF vs SAE, Block-Ising).
  3. Runs Module B (``gpnmb_scout.py`` — Table A.21 GPNMB convergence, Bio-LEACE, TPC-1 & Wave 2 readiness).
  4. Runs Module C (``theory_bridge.py`` — Shai Eqs. 42-43, Otsuka Eq. 5, Tuci Def. 4.2 & Fig. 4).
  5. Generates & XML-validates both pure-stdlib SVGs under ``artifacts/cellgemma_mri/figures/``.
  6. Writes consolidated ``artifacts/cellgemma_mri/cellgemma_wave1_summary.json`` with RSS & runtime telemetry.

Hard budgets: < 45.0 s wall clock, <= 3.5 GB peak RSS, seed = 42, zero network calls.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import time
from pathlib import Path
from typing import Any

from neural_mri.cellgemma import (
    CELLGEMMA_OUT_DIR,
    DEFAULT_SEED,
    RAW_SLICES_DIR,
    ROOT,
    PhaseMemoryProfiler,
    file_sha256,
    read_json,
    save_json,
)
from neural_mri.cellgemma.figures import generate_all_wave1_figures
from neural_mri.cellgemma.gene_atlas import run_gene_atlas
from neural_mri.cellgemma.gpnmb_scout import run_gpnmb_scout
from neural_mri.cellgemma.theory_bridge import run_theory_bridge
from neural_mri.system_atlas.counter_torque_v1_1 import verify_all_10_archives

ELEVENTH_MANIFEST = ROOT / "artifacts" / "system_atlas_discovery_probe" / "archive_system_atlas_v1_1.sha256"


def verify_all_11_archives() -> dict[str, Any]:
    """Verify all 10 historical manifests + 11th system_atlas_v1_1 manifest bit-for-bit."""
    res10 = verify_all_10_archives()
    n11 = 0
    if ELEVENTH_MANIFEST.exists():
        for raw_line in ELEVENTH_MANIFEST.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            expected, rel = line.split("  ", 1)
            target = ROOT / rel
            if not target.exists():
                raise FileNotFoundError(f"11th manifest missing file: {target}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f"11th manifest checksum mismatch for {rel}: {actual} != {expected}")
            n11 += 1
    return {
        "manifests_verified": int(res10["manifests_verified"]) + (1 if ELEVENTH_MANIFEST.exists() else 0),
        "total_files_verified": int(res10["total_files_verified"]) + n11,
        "historical_10_files": int(res10["total_files_verified"]),
        "eleventh_manifest_files": n11,
        "all_intact": bool(res10["all_intact"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CellGemma x Neural MRI Wave 1 (100% offline, seed=42).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--raw-dir", type=Path, default=RAW_SLICES_DIR)
    parser.add_argument("--out-dir", type=Path, default=CELLGEMMA_OUT_DIR)
    args = parser.parse_args()

    t_start = time.perf_counter()
    with PhaseMemoryProfiler(
        out_path=args.out_dir / "memory_cellgemma_wave1.json",
        limit_bytes=3_500_000_000,
    ) as prof:
        print("[wave1] 0/5 Verifying 11/11 historical SHA-256 archive manifests...", flush=True)
        archives = verify_all_11_archives()
        print(
            f"[wave1]     PASS: {archives['manifests_verified']} manifests / "
            f"{archives['total_files_verified']} locked files intact.",
            flush=True,
        )

        print("[wave1] 1/5 Running Module A (gene_atlas: 19,881 genes, PLE depth, BSF vs SAE, Block-Ising)...", flush=True)
        gene_summary = run_gene_atlas(raw_dir=args.raw_dir, out_dir=args.out_dir, seed=args.seed)
        gc.collect()
        print(
            f"[wave1]     DONE in {gene_summary['elapsed_seconds']}s | "
            f"BSF/SAE frag={gene_summary['featurizer_benchmark']['pathway_compactness']['mean_fragmentation_ratio']:.2f}x | "
            f"Block-Ising z=+{gene_summary['block_ising_interactome']['permutation_enrichment']['block_ising_total_coupling']['z_score']:.1f}",
            flush=True,
        )

        print("[wave1] 2/5 Running Module B (gpnmb_scout: Table A.21, Bio-LEACE, TPC-1 & Wave 2 readiness)...", flush=True)
        gpnmb_summary = run_gpnmb_scout(raw_dir=args.raw_dir, out_dir=args.out_dir, seed=args.seed)
        gc.collect()
        print(
            f"[wave1]     DONE in {gpnmb_summary['elapsed_seconds']}s | "
            f"#1 predicted untested={gpnmb_summary['untested_leads_ranked_predictions'][0]['drug']} "
            f"({gpnmb_summary['untested_leads_ranked_predictions'][0]['target']}) | "
            f"antigen⊥cytolysis={gpnmb_summary['cart_cytolysis_orthogonal_axis']['raw_antigen_vs_cytolysis_angle_deg']:.1f} deg",
            flush=True,
        )

        print("[wave1] 3/5 Running Module C (theory_bridge: Shai Eqs. 42-43, Otsuka Eq. 5, Tuci Def. 4.2)...", flush=True)
        theory_summary = run_theory_bridge(raw_dir=args.raw_dir, out_dir=args.out_dir, seed=args.seed)
        print(
            f"[wave1]     DONE in {theory_summary['elapsed_seconds']}s | "
            f"L23 VO srank={theory_summary['otsuka_2026_merged_attention_operators']['layers']['global_L23']['mean_vo_stable_rank']} | "
            f"Breadth/Depth={theory_summary['tuci_2026_edge_of_stability_and_breadth']['cellgemma_breadth_vs_depth']['perturbation_vs_depth_slope_ratio']}x",
            flush=True,
        )

        print("[wave1] 4/5 Generating pure-stdlib XML-validated publication SVGs...", flush=True)
        figs = generate_all_wave1_figures(out_dir=args.out_dir)
        print(
            f"[wave1]     DONE: fig1={figs['fig1_why_4b_cellgemma_works']['bytes']}B, "
            f"fig2={figs['fig2_gpnmb_gene_mri']['bytes']}B",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t_start, 2)
    mem_rep = prof.report("complete")
    prov = read_json(args.raw_dir / "fetch_provenance.json")

    consolidated = {
        "schema_version": "cellgemma_wave1_v1",
        "seed": int(args.seed),
        "offline_run": True,
        "elapsed_seconds": elapsed,
        "within_45s_budget": bool(elapsed < 45.0),
        "memory": mem_rep,
        "within_3p5gb_rss_budget": bool(mem_rep["within_budget"]),
        "archives_11": archives,
        "slice_provenance": {
            "repo_id": prov.get("repo_id"),
            "commit_sha": prov.get("commit_sha"),
        },
        "figures": figs,
        "figure_sha256": {
            "fig1_why_4b_cellgemma_works.svg": file_sha256(args.out_dir / "figures" / "fig1_why_4b_cellgemma_works.svg"),
            "fig2_gpnmb_gene_mri.svg": file_sha256(args.out_dir / "figures" / "fig2_gpnmb_gene_mri.svg"),
        },
        "headline_metrics": {
            "canonical_hgnc_genes": gene_summary["vocab_audit"]["canonical_hgnc_genes"],
            "dedicated_gene_tokens": gene_summary["vocab_audit"]["dedicated_added_tokens"],
            "base_vocab_gene_tokens": gene_summary["vocab_audit"]["base_vocab_hgnc_tokens"],
            "base_gemma4_cone_cos": gene_summary["cone_opening_audit"]["base_gemma4_tokens_512"]["mean_cos"],
            "raw_gene_cone_cos": gene_summary["cone_opening_audit"]["raw_19881_genes"]["mean_cos"],
            "leace_gene_cone_cos": gene_summary["cone_opening_audit"]["leace_cleaned_19881_genes"]["mean_cos"],
            "leace_max_proj_residual": gene_summary["cone_opening_audit"]["leace_max_proj_residual"],
            "leace_max_cov_residual": gene_summary["cone_opening_audit"]["leace_max_cov_residual"],
            "marchenko_pastur_bio_spikes": gene_summary["spectral_factoredness"]["marchenko_pastur_bulk_audit"]["n_supercritical_spikes"],
            "ple_mid_transition_layer": gene_summary["ple_depth_emergence"]["mid_network_transition_layer"],
            "ple_mid_transition_fold_jump": gene_summary["ple_depth_emergence"]["mid_transition_fold_jump"],
            "bsf_val_fve": gene_summary["featurizer_benchmark"]["bsf"]["val_fve"],
            "sae_val_fve": gene_summary["featurizer_benchmark"]["sae"]["val_fve"],
            "bsf_max_orth_error": gene_summary["featurizer_benchmark"]["bsf"]["max_orth_error"],
            "bsf_lifted_2560d_orth_error": gene_summary["featurizer_benchmark"]["bsf"]["lifted_2560d_max_orth_error"],
            "bsf_live_frac_val": gene_summary["featurizer_benchmark"]["bsf"]["live_frac_val"],
            "sae_live_frac_val": gene_summary["featurizer_benchmark"]["sae"]["live_frac_val"],
            "bsf_mean_n80_blocks": gene_summary["featurizer_benchmark"]["pathway_compactness"]["mean_bsf_n80"],
            "sae_mean_n80_atoms": gene_summary["featurizer_benchmark"]["pathway_compactness"]["mean_sae_n80"],
            "mean_fragmentation_ratio_sae_over_bsf": gene_summary["featurizer_benchmark"]["pathway_compactness"]["mean_fragmentation_ratio"],
            "bsf_median_stable_rank": gene_summary["featurizer_benchmark"]["pathway_compactness"]["global_block_stable_rank_median"],
            "block_ising_modularity_q": gene_summary["block_ising_interactome"]["modularity_q"],
            "block_ising_perm_z": gene_summary["block_ising_interactome"]["permutation_enrichment"]["block_ising_total_coupling"]["z_score"],
            "gene_knn_fold_enrichment": gene_summary["block_ising_interactome"]["permutation_enrichment"]["gene_knn_same_pathway_rate"]["fold_enrichment"],
            "gpnmb_top_predicted_untested_drug": gpnmb_summary["untested_leads_ranked_predictions"][0]["drug"],
            "gpnmb_top_predicted_untested_target": gpnmb_summary["untested_leads_ranked_predictions"][0]["target"],
            "gpnmb_fp_shared_hub_blocks": gpnmb_summary["biological_parkinsons_a_leace"]["fp_shared_hub_blocks"],
            "gpnmb_antigen_vs_cytolysis_angle_deg": gpnmb_summary["cart_cytolysis_orthogonal_axis"]["raw_antigen_vs_cytolysis_angle_deg"],
            "epha2_bcl2l1_signal_cos": gpnmb_summary["cart_cytolysis_orthogonal_axis"]["epha2_bcl2l1_colocalization"]["signal_cos"],
            "shai_cellgemma_raw_4d_overlap": theory_summary["shai_2026_factored_representations"]["cellgemma_13_pathways"]["raw_128d"]["top4d_mean_offdiag_overlap"],
            "shai_cellgemma_leace_4d_overlap": theory_summary["shai_2026_factored_representations"]["cellgemma_13_pathways"]["leace_128d"]["top4d_mean_offdiag_overlap"],
            "shai_qwen_snr_gain_x": theory_summary["shai_2026_factored_representations"]["system_atlas"]["qwen"]["snr_gain_x"],
            "shai_granite_snr_gain_x": theory_summary["shai_2026_factored_representations"]["system_atlas"]["granite"]["snr_gain_x"],
            "otsuka_l22_mean_qk_srank": theory_summary["otsuka_2026_merged_attention_operators"]["layers"]["local_L22"]["mean_qk_stable_rank"],
            "otsuka_l23_mean_vo_srank": theory_summary["otsuka_2026_merged_attention_operators"]["layers"]["global_L23"]["mean_vo_stable_rank"],
            "otsuka_l23_median_gene_axis_energy_frac": theory_summary["otsuka_2026_merged_attention_operators"]["layers"]["global_L23"]["rank1_steering_energy_ceiling"]["median_gene_block_axis_frac"],
            "tuci_breadth_vs_depth_slope_ratio": theory_summary["tuci_2026_edge_of_stability_and_breadth"]["cellgemma_breadth_vs_depth"]["perturbation_vs_depth_slope_ratio"],
        },
        "module_files": {
            "gene_atlas": "artifacts/cellgemma_mri/gene_atlas_summary.json",
            "gpnmb_scout": "artifacts/cellgemma_mri/gpnmb_scout_summary.json",
            "theory_bridge": "artifacts/cellgemma_mri/theory_bridge_summary.json",
            "wave2_readiness": "artifacts/cellgemma_mri/wave2_readiness.json",
            "memory": "artifacts/cellgemma_mri/memory_cellgemma_wave1.json",
        },
    }
    save_json(args.out_dir / "cellgemma_wave1_summary.json", consolidated)
    print(
        f"[wave1] 5/5 COMPLETE in {elapsed:.2f}s (budget <45s: {consolidated['within_45s_budget']}) | "
        f"Peak RSS {mem_rep['peak_rss_gb']:.3f} GB (budget <=3.5 GB: {mem_rep['within_budget']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
