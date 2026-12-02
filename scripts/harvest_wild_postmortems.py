#!/usr/bin/env python3
"""Stage 2 CLI: Subprocess-isolated dual-model MPS activation harvest for wild_postmortem_atlas."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas.wild_corpus_etl import WILD_OUT_DIR
from neural_mri.system_atlas.wild_harvest import run_wild_dual_harvest_isolated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2: Run subprocess-isolated Qwen3-4B (L20) & Granite-3.1-2B (L22) MPS harvest."
    )
    parser.add_argument("--out-dir", type=Path, default=WILD_OUT_DIR)
    parser.add_argument("--models", nargs="+", default=["qwen", "granite"], choices=["qwen", "granite"])
    parser.add_argument("--memory-limit-gb", type=float, default=14.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    summary = run_wild_dual_harvest_isolated(
        out_dir=args.out_dir,
        models=tuple(args.models),
        memory_limit_gb=args.memory_limit_gb,
        seed=args.seed,
        force=args.force,
    )
    print(
        f"[stage2] DONE in {summary['total_elapsed_seconds']}s | "
        f"peak RSS+MPS={summary['peak_rss_plus_mps_gb']:.2f} GB | "
        f"within_budget={summary['all_within_budget']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
