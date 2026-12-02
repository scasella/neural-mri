#!/usr/bin/env python3
"""Stage 3 CLI: Offline Zero-PyTorch Stress Test of Study 5 Geometric Laws on Wild Postmortems."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

assert "torch" not in sys.modules, "Stage 3 CLI must start with zero PyTorch loaded!"

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas.wild_corpus_etl import WILD_OUT_DIR
from neural_mri.system_atlas.wild_postmortems import run_wild_postmortem_analysis


def main(argv: list[str] | None = None) -> int:
    assert "torch" not in sys.modules, "PyTorch leaked during Stage 3 imports!"
    parser = argparse.ArgumentParser(
        description="Stage 3: Offline Zero-PyTorch stress test of Study 5 Periodic Table on wild postmortems."
    )
    parser.add_argument("--data-dir", type=Path, default=WILD_OUT_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-perm", type=int, default=5000)
    args = parser.parse_args(argv)

    summary = run_wild_postmortem_analysis(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        n_perm_a1=args.n_perm,
        n_perm_curl=args.n_perm,
        n_perm_a5=args.n_perm,
    )
    assert "torch" not in sys.modules, "PyTorch leaked during Stage 3 execution!"
    a1 = summary["audit1_alignment_and_antimemorization"]["centering_regimes"]["industry_centered"]
    a3 = summary["audit3_headline"]["real_action_pairs_all"]
    a5 = summary["audit5_headline"]["domain_whitened_P_perp"]
    print(
        f"[stage3] DONE in {summary['elapsed_seconds']}s | RSS={summary['memory']['peak_rss_gb']:.3f} GB | "
        f"zero_torch={summary['zero_torch_loaded']} | archives={summary['archives_12']['manifests_verified']}/12\n"
        f"  Audit 1 (IndCtr 6D): r_dir={a1['quantum_6D_u1_to_u6']['r_direct']}, r_proc={a1['quantum_6D_u1_to_u6']['r_proc']} "
        f"(p={a1['quantum_6D_u1_to_u6']['p_proc']})\n"
        f"  Audit 2 (6D Arch Q↔G): top1={summary['audit2_headline']['archetype_assignment_6D']['qwen_granite_top1_agreement']}, "
        f"kappa={summary['audit2_headline']['archetype_assignment_6D']['cohen_kappa']}\n"
        f"  Audit 3 (Real Pairs N={a3['n_pairs']}): v1.1={a3.get('v1_1_8wt_bilinear_law', {}).get('consensus', {}).get('win_rate')}, "
        f"shuffle={a3.get('case_shuffle_causal_proof', {}).get('v1_1_8wt_consensus', {}).get('shuffled_mean_wr')}\n"
        f"  Audit 5 (5D P_perp whitened): r_proc={a5['r_proc']} (p={a5['p_proc']}), ind_R2={a5['cv1_industry_r2']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
