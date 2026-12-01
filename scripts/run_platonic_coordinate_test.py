#!/usr/bin/env python3
"""Fast (< 30s, zero LLM loading) runner for the Platonic-Coordinate White-Box Test."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.belief_kinematics.platonic_whitebox import (
    PLATONIC_TEST_OUT,
    run_platonic_coordinate_experiment,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Platonic-Coordinate White-Box Test & Zero-Shot Transfer")
    ap.add_argument("--config", default=str(ROOT / "configs" / "belief_kinematics_primary.yaml"))
    ap.add_argument("--out", default=str(PLATONIC_TEST_OUT))
    args = ap.parse_args()

    res = run_platonic_coordinate_experiment(args.config, args.out)

    print(
        f"\n[platonic_test] Completed in {res['elapsed_seconds']:.2f}s | "
        f"Peak RSS = {res['peak_rss_gb']:.3f} GB | Zero LLM loaded = {res['zero_llm_loaded']} | "
        f"Archives verified = {len(res['archives_verified'])} manifests ({sum(res['archives_verified'].values())} files)"
    )
    print(
        f"[platonic_test] Peel-0 max residuals: "
        f"Qwen(vel={res['peel0_residuals']['qwen']['vel_max_resid']:.2e}, "
        f"disp={res['peel0_residuals']['qwen']['disp_max_resid']:.2e}, "
        f"eval={res['peel0_residuals']['qwen']['eval_max_resid']:.2e}) | "
        f"Granite(vel={res['peel0_residuals']['granite']['vel_max_resid']:.2e}, "
        f"disp={res['peel0_residuals']['granite']['disp_max_resid']:.2e}, "
        f"eval={res['peel0_residuals']['granite']['eval_max_resid']:.2e})"
    )
    cb = res["coordinate_bank"]
    print(
        f"[platonic_test] Unsupervised Platonic Bank: total={cb['n_total_features']} | "
        f"Tier1_elig={cb['n_tier1_eligible']} | Tier2_elig={cb['n_tier2_eligible']} | "
        f"eval_CCA_kept={cb['n_eval_cca_kept']} | close_CCA_kept={cb['n_close_cca_kept']} | "
        f"PC1_train_corr(min={cb['pc1_train_corr_min']:.3f}, mean={cb['pc1_train_corr_mean']:.3f})"
    )

    print("\n=== 9-MODEL BENCHMARK (Same-OP Paired Win-Rate & Unpaired AUC) ===")
    hdr = f"{'Model':38s} | {'W':>4s} | {'Val WR (AUC)':>14s} | {'OPTIMA WR (AUC)':>15s} | {'All418 WR':>9s} | {'ParkA':>6s} | {'ParkB':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for mname, row in res["benchmark"].items():
        print(
            f"{mname:38s} | {row['n_weights']:4d} | "
            f"{row['discovery_val']['paired_win_rate']:6.4f} ({row['discovery_val']['unpaired_auroc']:.3f}) | "
            f"{row['optima']['paired_win_rate']:6.4f} ({row['optima']['unpaired_auroc']:.3f})  | "
            f"{row['heldout_all']['paired_win_rate']:9.4f} | "
            f"{row['parkinsons_a']['paired_win_rate']:6.4f} | "
            f"{row['parkinsons_b']['paired_win_rate']:6.4f}"
        )

    print("\n=== SUB-ABLATIONS & NON-PLATONIC CONTROLS (Held-Out All N=418 / OPTIMA N=246) ===")
    for mname, row in res["ablations"].items():
        print(
            f"{mname:38s} | {row['n_weights']:4d} | "
            f"Val={row['discovery_val']['paired_win_rate']:.4f} | "
            f"OPT={row['optima']['paired_win_rate']:.4f} | "
            f"All418={row['heldout_all']['paired_win_rate']:.4f} (pW={row['heldout_all']['p_wilcoxon']:.2e}) | "
            f"PA={row['parkinsons_a']['paired_win_rate']:.4f} PB={row['parkinsons_b']['paired_win_rate']:.4f}"
        )

    print("\n=== KEY CONTRASTS & TEACHER RETENTION ===")
    for k, v in res["comparisons"].items():
        print(f"  {k:40s}: delta={v['delta_wr']:+.4f} CI95={v['ci95']} p={v['p_value']:.4f}")
    print("  Teacher excess retention:", res["teacher_retention"])

    print("\n=== EXPORTED WHITE-BOX TIER-2 CONSENSUS EQUATION ===")
    print(" ", res["equations"]["tier2_consensus"])
    print("\n=== OPERATOR CARDS (TIER 2 CONSENSUS) ===")
    for c in res["operator_cards_tier2"]:
        print(
            f"  T{c['term_idx']:02d} [{c['family']:18s}] w={c['weight']:+.4f} "
            f"stab={c['bootstrap_sign_stability']:.2f} r_val_AB={c['val_ab_corr']:+.3f} "
            f"kappa={c['kappa_peak_ratio']:.2f}x | {c['feature']} -> {c['human_name']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
