#!/usr/bin/env python3
"""Unified CLI orchestrator for the Periodic Table of Universal System Mechanics pipeline.

Subcommands:
  corpus       - Build 512-case corpus and run Gate 2 zero-jargon + adversarial TF-IDF audit
  harvest      - Run strictly subprocess-isolated Qwen3-4B (L20) & Granite-3.1-2B (L22) harvests
  atlas        - Run Phase 2A/2B zero-LLM Quotient Atlas, Dual BSF/SAE, Block-Ising & Belief Manifold
  remedy       - Run Phase 2C <=12-weight Conjugate Restorative Law, Double Transfer & 8-Fold LODO
  causal_patch - Run Phase 3A/3B subprocess-isolated live K-D Quotient Subspace causal patching
  encyclopedia - Compile ENCYCLOPEDIA_SYSTEM_MECHANICS.md + encyclopedia_elements.json
  serve        - Launch interactive /periodic-table Observatory server (zero GPU at startup)
  all          - Run the complete pipeline end-to-end with archive verification
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas import (  # noqa: E402
    load_config,
    save_json,
    verify_all_system_atlas_archives,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Periodic Table of Universal System Mechanics CLI.")
    parser.add_argument(
        "command",
        choices=["corpus", "harvest", "atlas", "remedy", "causal_patch", "encyclopedia", "serve", "all"],
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "system_atlas_primary.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument("--force", action="store_true", help="Recompute cached artifacts")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    t_start = time.monotonic()

    if args.command == "serve":
        import uvicorn
        from neural_mri.system_atlas.api import create_system_atlas_app

        app = create_system_atlas_app(cfg)
        print(f"Periodic Table Observatory ready -> http://{args.host}:{args.port}/periodic-table")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0

    if args.command in ("corpus", "all"):
        arch = verify_all_system_atlas_archives()
        print(f"[archives] Verified {arch['manifests_verified']}/9 manifests ({arch['total_files_verified']} files), intact={arch['all_intact']}")
        from neural_mri.system_atlas.corpus_atlas import build_and_audit_corpus

        res = build_and_audit_corpus(cfg, force=args.force)
        g2 = res["gate2_audit"]
        print(
            f"[corpus] n_cases={res['n_cases']}, splits={res['split_counts']}, "
            f"jargon_hits={g2['jargon_and_lengths']['n_jargon_hits']}, "
            f"len_violations={g2['jargon_and_lengths']['n_length_violations']}, "
            f"passes_gate2={g2['passes_gate2']}"
        )
        for cname, cval in g2["adversarial_tfidf"]["classifiers"].items():
            print(
                f"  [tfidf:{cname}] arch_8way={cval['optima_archetype_acc_8way']*100:.2f}% "
                f"(<=22%), rem_wr={cval['optima_remedy_wr_primary']*100:.2f}% (<=56%), pass={cval['passes_both']}"
            )
        if not g2["passes_gate2"]:
            print("[corpus] ERROR: Gate 2 FAILED — aborting before GPU harvest!")
            return 2

    if args.command in ("harvest", "all"):
        from neural_mri.system_atlas.dual_atlas_harvest import run_dual_harvest_isolated

        hres = run_dual_harvest_isolated(args.config, force=args.force)
        print(
            f"[harvest] Complete in {hres['total_elapsed_seconds']}s | "
            f"peak_rss_plus_mps={hres['peak_rss_plus_mps_gb']:.2f} GB"
        )

    if args.command in ("atlas", "all"):
        from neural_mri.system_atlas.belief_manifold import run_belief_manifold_phase
        from neural_mri.system_atlas.quotient_atlas import run_quotient_atlas_phase

        qa = run_quotient_atlas_phase(cfg, force=args.force)
        print(
            f"[atlas] K={qa['K']}, flip_drop_pp=(Q:{qa['periodic_table_flip']['qwen']['domain_purity_drop_pp']}, "
            f"G:{qa['periodic_table_flip']['granite']['domain_purity_drop_pp']}), "
            f"twin_top1=(Q:{qa['twin_retrieval']['quotient_qwen']['top1_acc']*100:.1f}%, "
            f"G:{qa['twin_retrieval']['quotient_granite']['top1_acc']*100:.1f}%, "
            f"TFIDF:{qa['twin_retrieval']['tfidf_baseline']['top1_acc']*100:.1f}%), "
            f"gate4={qa['gate4_pass']}"
        )
        bm = run_belief_manifold_phase(cfg, force=args.force)
        print(
            f"[belief] OPTIMA RSA=(Q:{bm['qwen']['rsa_optima_quotient_cosine']:.3f} vs raw {bm['qwen']['rsa_optima_raw_cosine']:.3f}, "
            f"G:{bm['granite']['rsa_optima_quotient_cosine']:.3f} vs raw {bm['granite']['rsa_optima_raw_cosine']:.3f}), "
            f"inv_doff_red=(Q:{bm['qwen']['midpoint_doff_reduction_vs_raw_pct']:.1f}%, G:{bm['granite']['midpoint_doff_reduction_vs_raw_pct']:.1f}%)"
        )

    if args.command in ("remedy", "all"):
        from neural_mri.system_atlas.remedy_law import run_remedy_law_phase

        rl = run_remedy_law_phase(cfg, force=args.force)
        b = rl["benchmark"]
        print(
            f"[remedy] OPTIMA WR: WhiteBox={b['WhiteBox_PeriodicTable_Consensus']['optima_primary']['win_rate']*100:.1f}%, "
            f"Teacher4608={b['BlackBox_4608D_Concat_Teacher']['optima_primary']['win_rate']*100:.1f}%, "
            f"TFIDF={b['Baseline_Lexical_TFIDF']['optima_primary']['win_rate']*100:.1f}%, "
            f"LODO={rl['lodo_8fold']['mean_primary_wr']*100:.1f}%, "
            f"Q->G={b['ZeroShot_DoubleTransfer_QwenNonCS_to_GraniteEng']['optima_primary']['win_rate']*100:.1f}%, "
            f"G->Q={b['ZeroShot_DoubleTransfer_GraniteNonCS_to_QwenEng']['optima_primary']['win_rate']*100:.1f}%, "
            f"ParkA_dev={rl['parkinsons_a_max_abs_dev']:.3f}, ParkB={b['WhiteBox_PeriodicTable_Consensus']['parkinsons_b_mismatch']['win_rate']*100:.1f}%, "
            f"gate6={rl['gate6_pass']}, gate7={rl['gate7_pass']}"
        )

    if args.command in ("causal_patch", "all"):
        from neural_mri.system_atlas.causal_calculator import run_causal_patching_isolated

        cp = run_causal_patching_isolated(args.config, force=args.force)
        print(
            f"[causal_patch] Complete in {cp['total_elapsed_seconds']}s | "
            f"peak_rss_plus_mps={cp['peak_rss_plus_mps_gb']:.2f} GB | gate8={cp['gate8_pass']}"
        )

    if args.command in ("encyclopedia", "all"):
        from neural_mri.system_atlas.encyclopedia import compile_encyclopedia

        enc = compile_encyclopedia(cfg, force=args.force)
        print(f"[encyclopedia] Compiled {enc['n_elements']} elements -> ENCYCLOPEDIA_SYSTEM_MECHANICS.md")

    if args.command == "all":
        arch_end = verify_all_system_atlas_archives()
        total_s = round(time.monotonic() - t_start, 2)
        save_json(
            Path(cfg["out"]) / "pipeline_timing_summary.json",
            {"total_elapsed_seconds": total_s, "archives_after": arch_end},
        )
        print(f"[all] Finished full pipeline in {total_s:.1f}s | archives_intact={arch_end['all_intact']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
