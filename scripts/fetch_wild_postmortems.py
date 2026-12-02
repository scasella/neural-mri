#!/usr/bin/env python3
"""Stage 1 CLI: Fetch authentic real-world multi-industry incident postmortems & build wild_corpus.jsonl."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas.wild_corpus_etl import WILD_OUT_DIR, build_wild_corpus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1: Fetch authentic multi-industry postmortems.")
    parser.add_argument("--out-dir", type=Path, default=WILD_OUT_DIR)
    parser.add_argument("--per-industry", type=int, default=70)
    parser.add_argument("--per-industry-post", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    assert "torch" not in sys.modules, "Stage 1 ETL must never import torch!"
    build_wild_corpus(
        out_dir=args.out_dir,
        per_industry_target=args.per_industry,
        per_industry_post_target=args.per_industry_post,
        seed=args.seed,
    )
    assert "torch" not in sys.modules, "Stage 1 ETL must never import torch!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
