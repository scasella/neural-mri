#!/usr/bin/env python3
"""Standalone Zero-AI Pure-Stdlib Python AST Bug Biomarker Scanner.

Usage:
  python scripts/ast_biomarker_scan.py <path> [--top 15] [--rule artifacts/distill_4b/distilled_rule.json] [--json]

Guarantees zero neural network / PyTorch / NumPy runtime dependency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly without installing package or touching torch/numpy
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DISTILL_DIR = _REPO_ROOT / "src" / "neural_mri" / "distill"
if str(_DISTILL_DIR) not in sys.path:
    sys.path.insert(0, str(_DISTILL_DIR))

import standalone_rule as sr  # noqa: E402

assert "torch" not in sys.modules, "Zero-PyTorch invariant violated!"
assert "numpy" not in sys.modules, "Zero-NumPy invariant violated!"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-AI pure-stdlib Python AST Bug Biomarker Scanner (< 200 us/func)"
    )
    parser.add_argument("target", help="Python file or directory to scan")
    parser.add_argument(
        "--rule",
        default=str(sr.DEFAULT_RULE_PATH),
        help="Path to distilled_rule.json",
    )
    parser.add_argument("--top", type=int, default=15, help="Number of highest-risk functions to display")
    parser.add_argument("--min-loc", type=int, default=6, help="Minimum function LOC to inspect")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit full JSON report")
    args = parser.parse_args(argv)

    rule = sr.load_distilled_rule(args.rule)
    report = sr.scan_path(args.target, rule, min_loc=args.min_loc)

    assert "torch" not in sys.modules, "Zero-PyTorch invariant violated!"
    assert "numpy" not in sys.modules, "Zero-NumPy invariant violated!"

    if args.as_json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"AST Biomarker Scanner (0 neural weights, pure stdlib) | "
        f"target={report['target']} | files={report['files_scanned']} | "
        f"functions={report['functions_scanned']} | "
        f"elapsed={report['elapsed_seconds']:.3f}s ({report['functions_per_sec']:.0f} funcs/sec)"
    )
    print("-" * 100)
    top_items = report["findings"][: args.top]
    for rank, item in enumerate(top_items, 1):
        rel = item["file"]
        try:
            rel = Path(item["file"]).resolve().relative_to(_REPO_ROOT).as_posix()
        except Exception:
            pass
        print(
            f"#{rank:2d} [{item['risk_tier']:8s} p={item['probability']:.3f}] "
            f"{rel}:{item['lineno']}-{item['end_lineno']}  {item['qualname']} (LOC={item['loc']})"
        )
        for bio in item["top_biomarkers"]:
            lines_str = ",".join(str(x) for x in bio["lines"]) if bio["lines"] else "fn"
            print(
                f"      +{bio['logit_contribution']:.3f}  {bio['feature']}={bio['value']:.3f} "
                f"(L{lines_str}) — {bio['description']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
