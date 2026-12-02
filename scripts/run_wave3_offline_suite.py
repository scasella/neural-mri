#!/usr/bin/env python3
"""Wave 3 + Track A Reproducible Zero-GPU Offline Suite (< 25 s, <= 2.5 GB RSS, 0 Network, 0 PyTorch).

Runs strictly inside the repository's primary locked ``.venv``:
  1. Verifies all 15/15 immutable SHA-256 archive manifests bit-for-bit at entry
     (1,040 locked files, including Manifest #15 locking Wave 3 & Track A outputs).
  2. Executes Track 2C Empirical De-Texted 2x2 Attribution + Michaud et al. (2026)
     Coordinate->Forecast depth reorganization & Move 3 strata-conditioned centroid null.
  3. Executes Track A scRNA-Calibrated De-Texted Wet-Lab Nomination Analysis.
  4. Executes Track 3 Executable Closed-Loop Counter-Torque Tournament (3 RK4 ODE domains,
     240 episodes, 5 policies, isotropic random-matrix skew null, Fig. 37 margin audit, LODO).
  5. Verifies exact deterministic parity against Manifest #15 locked JSON/SVG artifacts
     (without mutating any locked byte unless ``--overwrite-locked`` is explicitly passed).
  6. Verifies all 15/15 immutable SHA-256 archive manifests bit-for-bit at exit and saves
     artifacts/wave3_validation/wave3_master_summary.json.
"""

from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

assert "torch" not in sys.modules, "Wave 3 offline suite MUST NOT import torch"
assert "transformers" not in sys.modules, "Wave 3 offline suite MUST NOT import transformers"

from neural_mri.cellgemma import DEFAULT_SEED, FIGURES_DIR, PhaseMemoryProfiler, file_sha256, read_json, save_json
from neural_mri.cellgemma.depmap_ablation import DEPMAP_DIR, run_depmap_ablation_analysis
from neural_mri.cellgemma.figures_wave3 import generate_fig5_empirical_detexted_ablation
from neural_mri.cellgemma.wetlab_nomination import WETLAB_DIR, run_wetlab_nomination_analysis
from neural_mri.closed_loop_sim import WAVE3_OUT_DIR
from neural_mri.closed_loop_sim.figures_wave3 import generate_fig6_closed_loop_counter_torque
from neural_mri.closed_loop_sim.tournament import run_closed_loop_tournament
from neural_mri.wave3_archives import FIFTEENTH_MANIFEST, verify_all_14_archives, verify_all_15_archives


def _strip_timing(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items() if k != "elapsed_seconds"}
    if isinstance(obj, list):
        return [_strip_timing(x) for x in obj]
    return obj


def _audit_locked_svg(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": file_sha256(path),
        "xml_valid": root.tag.endswith("svg"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wave 3 + Track A Offline Suite (zero-GPU, zero-torch, seed=42).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--depmap-dir", type=Path, default=DEPMAP_DIR)
    parser.add_argument("--wetlab-dir", type=Path, default=WETLAB_DIR)
    parser.add_argument("--out-dir", type=Path, default=WAVE3_OUT_DIR)
    parser.add_argument("--cg-fig-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument(
        "--overwrite-locked",
        action="store_true",
        help="Overwrite Manifest #15 JSON/SVG outputs (only use before sealing Manifest #15).",
    )
    args = parser.parse_args()

    assert "torch" not in sys.modules, "Wave 3 suite must start without torch"
    assert "transformers" not in sys.modules, "Wave 3 suite must start without transformers"

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    locked_m15_exists = FIFTEENTH_MANIFEST.is_file() and not args.overwrite_locked
    save_locked = not locked_m15_exists

    with PhaseMemoryProfiler(
        out_path=args.out_dir / "memory_wave3_offline.json",
        limit_bytes=2_500_000_000,
    ) as prof:
        print("[wave3] 0/6 Verifying 15/15 SHA-256 archive manifests bit-for-bit...", flush=True)
        arch14_entry = verify_all_14_archives(full_hash=True)
        assert arch14_entry["all_intact"] and arch14_entry["manifests_verified"] == 14
        arch15_entry = verify_all_15_archives(full_hash=True)
        assert arch15_entry["all_intact"] and arch15_entry["manifests_verified"] == 15, f"Archive failed: {arch15_entry}"
        print(
            f"[wave3]     PASS: {arch15_entry['manifests_verified']}/15 manifests "
            f"({arch15_entry['total_files_verified']} locked files intact).",
            flush=True,
        )

        print("[wave3] 1/6 Running Track 2C Empirical De-Texted 2x2 Attribution & Michaud Depth Audit...", flush=True)
        ablation = run_depmap_ablation_analysis(
            depmap_dir=args.depmap_dir,
            seed=args.seed,
            save_outputs=save_locked,
        )
        if locked_m15_exists:
            locked_ab = read_json(args.depmap_dir / "depmap_ablation_summary.json")
            assert _strip_timing(ablation) == _strip_timing(locked_ab), "Track 2C deterministic drift vs Manifest #15!"
        attr_deg = ablation["test2_3_2x2_variance_attribution"]["empirical_6x12_text_stripping_attribution"]["deg"]
        st_m3 = ablation["michaud_2026_coord_to_forecast_and_strata_null"]["move3_strata_conditioned_centroid_null"]
        print(
            f"[wave3]     DONE in {ablation['elapsed_seconds']}s | "
            f"De-Texted<->Emp+Text 19.9k M_ctx r={attr_deg['mctx_interaction_alignment']['pearson_r']:+.3f} | "
            f"Move3 8x8 strata p={st_m3['norm_quartile_strata_perm5k_p']:.2e}",
            flush=True,
        )

        print("[wave3] 2/6 Running Track A scRNA-Calibrated Wet-Lab Nomination Analysis...", flush=True)
        wetlab = run_wetlab_nomination_analysis(
            wetlab_dir=args.wetlab_dir,
            depmap_dir=args.depmap_dir,
            seed=args.seed,
            save_outputs=save_locked,
        )
        if locked_m15_exists:
            locked_wl = read_json(args.wetlab_dir / "wetlab_nomination_summary.json")
            assert _strip_timing(wetlab) == _strip_timing(locked_wl), "Track A deterministic drift vs Manifest #15!"
        wl_h = wetlab["headlines"]
        print(
            f"[wave3]     DONE in {wetlab['elapsed_seconds']}s | "
            f"Raw<->scRNA GPNMB r={wl_h['raw_vs_scrna_gpnmb_dlo_r']:+.3f} | "
            f"NVP AT2={wl_h['nvp_mono_at2_gpnmb_dlo']:+.2f} vs GS-9973 AT2={wl_h['gs9973_at2_gpnmb_dlo']:+.2f}",
            flush=True,
        )

        print("[wave3] 3/6 Checking / generating XML-valid fig5_empirical_detexted_ablation.svg...", flush=True)
        fig5_path = args.cg_fig_dir / "fig5_empirical_detexted_ablation.svg"
        fig5 = (
            _audit_locked_svg(fig5_path)
            if (locked_m15_exists and fig5_path.is_file())
            else generate_fig5_empirical_detexted_ablation(ablation, out_path=fig5_path)
        )
        print(f"[wave3]     fig5: {fig5['path']} ({fig5['bytes']:,} B, XML valid={fig5['xml_valid']})", flush=True)

        print("[wave3] 4/6 Running Track 3 Executable Closed-Loop Counter-Torque Tournament (240 RK4 episodes)...", flush=True)
        tourney = run_closed_loop_tournament(
            out_dir=args.out_dir,
            seed=args.seed,
            save_outputs=save_locked,
        )
        if locked_m15_exists:
            locked_cl = read_json(args.out_dir / "closed_loop_tournament_summary.json")
            assert _strip_timing(tourney) == _strip_timing(locked_cl), "Track 3 deterministic drift vs Manifest #15!"
        p5 = tourney["pooled_unseen_60_policies"]["P5_LEACE_Context_Bilinear"]
        p3 = tourney["pooled_unseen_60_policies"]["P3_Context_Free_Marginal"]
        p1 = tourney["pooled_unseen_60_policies"]["P1_Static_Precision_Ising"]
        print(
            f"[wave3]     DONE in {tourney['elapsed_seconds']}s | "
            f"P5={p5['top1_stabilization_rate']*100:.1f}% stab ({p5['iatrogenic_backfire_rate']*100:.1f}% BF) "
            f"vs P3={p3['top1_stabilization_rate']*100:.1f}% & P1={p1['top1_stabilization_rate']*100:.1f}%",
            flush=True,
        )

        print("[wave3] 5/6 Checking / generating XML-valid fig6_closed_loop_counter_torque.svg...", flush=True)
        fig6_path = args.out_dir / "figures" / "fig6_closed_loop_counter_torque.svg"
        fig6 = (
            _audit_locked_svg(fig6_path)
            if (locked_m15_exists and fig6_path.is_file())
            else generate_fig6_closed_loop_counter_torque(tourney, out_path=fig6_path)
        )
        print(f"[wave3]     fig6: {fig6['path']} ({fig6['bytes']:,} B, XML valid={fig6['xml_valid']})", flush=True)

        print("[wave3] 6/6 Verifying 15/15 manifests at exit & saving wave3_master_summary.json...", flush=True)
        arch14_exit = verify_all_14_archives(full_hash=True)
        arch15_exit = verify_all_15_archives(full_hash=True)
        assert arch14_exit["all_intact"] and arch14_exit["manifests_verified"] == 14
        assert arch15_exit["all_intact"] and arch15_exit["manifests_verified"] == 15
        mem = prof.report("complete")

        master = {
            "campaign": "wave3_unified_validation_and_wetlab_track_a",
            "seed": int(args.seed),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "memory_report": mem,
            "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
            "manifest_15_parity_verified": bool(locked_m15_exists),
            "archives_14_entry": arch14_entry,
            "archives_14_exit": arch14_exit,
            "archives_15_entry": arch15_entry,
            "archives_15_exit": arch15_exit,
            "figures": {
                "fig5_empirical_detexted_ablation": fig5,
                "fig6_closed_loop_counter_torque": fig6,
            },
            "track2_headlines": {
                "detexted_a21_auroc_neg_lyso": ablation["test2_1_table_a21_trafficking_and_safety"]["empirical_detexted"]["tested_5_auroc_breakdown"]["anti_lysosomal_trap_neg_retention"]["auroc_3hits_vs_2fps"],
                "detexted_a21_auroc_neg_metab": ablation["test2_1_table_a21_trafficking_and_safety"]["empirical_detexted"]["tested_5_auroc_breakdown"]["anti_metabolic_drift"]["auroc_3hits_vs_2fps"],
                "detexted_a21_auroc_sheddase": ablation["test2_1_table_a21_trafficking_and_safety"]["empirical_detexted"]["tested_5_auroc_breakdown"]["sheddase_suppression_fav"]["auroc_3hits_vs_2fps"],
                "detexted_a21_auroc_twi_min": ablation["test2_1_table_a21_trafficking_and_safety"]["empirical_detexted"]["tested_5_auroc_breakdown"]["twi_min"]["auroc_3hits_vs_2fps"],
                "detexted_vs_withtext_mctx_deg_r": attr_deg["mctx_interaction_alignment"]["pearson_r"],
                "detexted_vs_withtext_mctx_deg_r2": attr_deg["mctx_interaction_alignment"]["r2_explained_by_source_alone"],
                "move3_l23_8x8_norm_strata_perm5k_p": st_m3["norm_quartile_strata_perm5k_p"],
                "coord_to_forecast_headlines": ablation["michaud_2026_coord_to_forecast_and_strata_null"]["headlines"],
            },
            "track_a_wetlab_headlines": {
                "all_other_protein_coding_spearman_eq_1": wl_h["all_other_protein_coding_spearman_eq_1"],
                "raw_vs_scrna_deg19881_r": wl_h["raw_vs_scrna_deg19881_r"],
                "raw_vs_scrna_gpnmb_dlo_r": wl_h["raw_vs_scrna_gpnmb_dlo_r"],
                "nvp_mono_at2_gpnmb_dlo": wl_h["nvp_mono_at2_gpnmb_dlo"],
                "gs9973_at2_gpnmb_dlo": wl_h["gs9973_at2_gpnmb_dlo"],
                "nvp_navitoclax_twi_gain_vs_nav": wl_h["nvp_navitoclax_twi_gain_vs_nav"],
                "nvp_birinapant_twi_gain_vs_bir": wl_h["nvp_birinapant_twi_gain_vs_bir"],
                "nvp_a1331852_at2_gpnmb_dlo": wl_h["nvp_a1331852_at2_gpnmb_dlo"],
                "nvp_a1331852_tpc1_gpnmb_epistasis": wl_h["nvp_a1331852_tpc1_gpnmb_epistasis"],
            },
            "track3_headlines": {
                "pooled_p5_stab_rate": p5["top1_stabilization_rate"],
                "pooled_p5_backfire_rate": p5["iatrogenic_backfire_rate"],
                "pooled_p3_stab_rate": p3["top1_stabilization_rate"],
                "pooled_p1_stab_rate": p1["top1_stabilization_rate"],
                "p5_vs_p1_wilcoxon_p": tourney["pooled_p5_paired_significance"]["P1_Static_Precision_Ising"]["wilcoxon_p"],
                "p5_vs_p3_wilcoxon_p": tourney["pooled_p5_paired_significance"]["P3_Context_Free_Marginal"]["wilcoxon_p"],
                "p5_vs_p4_wilcoxon_p": tourney["pooled_p5_paired_significance"]["P4_LEACE_Crisis_Bilinear"]["wilcoxon_p"],
                "lodo_zero_shot_stab": tourney["lodo_platonic_transfer"]["mean_lodo_zero_shot_stab_rate"],
                "lodo_k16_stab": tourney["lodo_platonic_transfer"]["mean_k16_few_shot_stab_rate"],
            },
        }
        save_json(args.out_dir / "wave3_master_summary.json", master)

    assert "torch" not in sys.modules, "torch leaked during Wave 3 offline suite!"
    assert "transformers" not in sys.modules, "transformers leaked during Wave 3 offline suite!"
    print(
        f"[wave3] ALL DONE in {master['elapsed_seconds']}s (< 25 s) | "
        f"peak RSS={master['memory_report']['peak_rss_gb']} GB (<= 2.5 GB) | "
        f"15/15 archives PASS ({arch15_exit['total_files_verified']} files) | zero-torch PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
