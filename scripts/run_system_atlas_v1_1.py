#!/usr/bin/env python3
"""Zero-LLM runner for system_atlas v1.1 Pure Bilinear Counter-Torque Refinement (< 20s, <= 2.5 GB RSS)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas import load_config  # noqa: E402
from neural_mri.system_atlas.counter_torque_v1_1 import run_system_atlas_v1_1  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run zero-LLM system_atlas v1.1 refinement.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "system_atlas_primary.yaml"),
        help="Path to system_atlas config YAML",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    res = run_system_atlas_v1_1(cfg, seed=args.seed)

    b = res["benchmark"]
    c = b["v1_1_PureVarnishFree_Bilinear_Consensus"]
    v1 = b["v1_WhiteBox_Unconditional_RemCCA_Plus_CounterTorque"]
    sh = b["v1_1_CaseShuffled_Control"]
    dt = res["double_transfer_matrix"]
    op = res["open_pool_twin_audit"]
    ug = res["uninflated_belief_geodesics"]

    print(
        f"[v1.1] Done in {res['elapsed_seconds']:.2f}s | peak_rss={res['memory']['peak_rss_gb']:.3f} GB | "
        f"archives={res['archives_10']['manifests_verified']}/10 ({res['archives_10']['total_files_verified']} files, intact={res['archives_10']['all_intact']})"
    )
    print(f"[v1.1] Consensus ({res['equation']['n_weights_consensus']} wts): {res['equation']['formula_consensus']}")
    print(
        f"[v1.1] Disc-Val: {c['discovery_val_primary']['win_rate']*100:.2f}% | "
        f"OPTIMA: {c['optima_primary']['win_rate']*100:.2f}% (SW={c['optima_software']['win_rate']*100:.2f}%, PG={c['optima_powergrid']['win_rate']*100:.2f}%) | "
        f"8-Fold LODO: {res['lodo_8fold_v1_1']['mean_primary_wr']*100:.2f}%"
    )
    print(
        f"[v1.1] Parkinson's B (Mismatch): {c['parkinsons_b_mismatch']['win_rate']*100:.2f}% (p={c['parkinsons_b_mismatch']['p_value']:.2e}) | "
        f"Parkinson's A (Placebo): v1={v1['parkinsons_a_placebo']['win_rate']*100:.2f}% -> v1.1={c['parkinsons_a_placebo']['win_rate']*100:.2f}% "
        f"(|dev|={c['parkinsons_a_abs_dev_from_50']:.4f}, -{res['gate_checks']['gate3_parkinsons_a_bias_reduction_pp']:.2f} pp)"
    )
    print(
        f"[v1.1] Double Transfer: Q->G={dt['qwen_to_granite']['win_rate']*100:.2f}% (+{dt['q2g_gain_over_nonplatonic_pp']:.2f} pp vs NonPlat, PA={dt['q2g_parkinsons_a']['win_rate']*100:.2f}%) | "
        f"G->Q={dt['granite_to_qwen']['win_rate']*100:.2f}% (+{dt['g2q_gain_over_nonplatonic_pp']:.2f} pp vs NonPlat, PA={dt['g2q_parkinsons_a']['win_rate']*100:.2f}%)"
    )
    print(
        f"[v1.1] Case-Shuffle Control: OPTIMA Primary={sh['optima_primary']['win_rate']*100:.2f}% (drop {sh['optima_primary']['drop_from_intact_pp']:.2f} pp, p={sh['optima_primary']['paired_mcnemar_p_vs_intact']:.2e}) | "
        f"Parkinson's B={sh['parkinsons_b_mismatch']['win_rate']*100:.2f}% (drop {sh['parkinsons_b_mismatch']['drop_from_intact_pp']:.2f} pp, p={sh['parkinsons_b_mismatch']['paired_mcnemar_p_vs_intact']:.2e})"
    )
    print(
        f"[v1.1] Open-Pool Twin Cross-Domain Gain (All 512): Qwen=+{op['cross_domain_top1_gain_pp']['qwen_all512']:.2f} pp, "
        f"Granite=+{op['cross_domain_top1_gain_pp']['granite_all512']:.2f} pp"
    )
    print(
        f"[v1.1] Uninflated G_inv Midpoint d_off: Qwen={ug['qwen']['midpoint_doff_uninflated_g_inv']:.4f} "
        f"(vs v1 shell {ug['qwen']['midpoint_doff_v1_shell_inflated']:.4f}, raw chord {ug['qwen']['midpoint_doff_raw_chord']:.4f}) | "
        f"Granite={ug['granite']['midpoint_doff_uninflated_g_inv']:.4f} "
        f"(vs v1 shell {ug['granite']['midpoint_doff_v1_shell_inflated']:.4f}, raw chord {ug['granite']['midpoint_doff_raw_chord']:.4f})"
    )
    print("[v1.1] Gate checks:", res["gate_checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
