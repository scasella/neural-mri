#!/usr/bin/env python3
"""Executable Pre-Registered Wet-Lab Statistical Gate CLI (Protocols 1, 2A, 2B).

ZERO-TORCH GUARANTEE: Pure Python stdlib + NumPy + SciPy only.
Usage:
  .venv/bin/python scripts/analyze_wetlab_readouts.py --protocol 1  --input readouts.csv --output verdict.json
  .venv/bin/python scripts/analyze_wetlab_readouts.py --protocol 2a --input readouts.csv --output verdict.json
  .venv/bin/python scripts/analyze_wetlab_readouts.py --protocol 2b --input readouts.csv --output verdict.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

assert "torch" not in sys.modules, "analyze_wetlab_readouts.py MUST NOT import torch"
assert "transformers" not in sys.modules, "analyze_wetlab_readouts.py MUST NOT import transformers"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.wave6_bio_validation.gate_engine import (  # noqa: E402
    analyze_protocol1_readouts,
    analyze_protocol2a_readouts,
    analyze_protocol2b_readouts,
)


def main(argv: list[str] | None = None) -> int:
    assert "torch" not in sys.modules, "torch imported unexpectedly"
    assert "transformers" not in sys.modules, "transformers imported unexpectedly"

    parser = argparse.ArgumentParser(
        description="Evaluate pre-registered Wave 5/6A wet-lab readouts (Holm-Sidak / Dunnett gates)."
    )
    parser.add_argument("--protocol", required=True, choices=["1", "2a", "2b"], help="Assay protocol arm")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV plate readout file")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON statistical verdict file")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for Dunnett test")
    args = parser.parse_args(argv)

    if args.protocol == "1":
        result = analyze_protocol1_readouts(args.input)
    elif args.protocol == "2a":
        result = analyze_protocol2a_readouts(args.input, seed=args.seed)
    else:
        result = analyze_protocol2b_readouts(args.input, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    assert "torch" not in sys.modules, "torch leaked during wet-lab gate evaluation"
    assert "transformers" not in sys.modules, "transformers leaked during wet-lab gate evaluation"
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
