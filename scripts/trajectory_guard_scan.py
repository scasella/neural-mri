#!/usr/bin/env python3
"""Zero-AI Multi-Turn Trajectory Biomarker Guardrail CLI.

100% Python standard library ONLY (zero torch, zero numpy, zero scipy, zero sklearn).
Usage:
  python scripts/trajectory_guard_scan.py artifacts/traj_distill_4b/optima_trajectories.jsonl
  python scripts/trajectory_guard_scan.py <jsonl_or_dir> --rule artifacts/traj_distill_4b/distilled_traj_rule.json --top 15
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.traj_distill.standalone_traj_guard import (
    load_distilled_traj_guard,
    scan_jsonl_file,
)


def main(argv: list[str] | None = None) -> int:
    # Hard architectural isolation assertion
    assert "torch" not in sys.modules, "PyTorch must NEVER be imported by trajectory_guard_scan.py"
    assert "numpy" not in sys.modules, "NumPy must NEVER be imported by trajectory_guard_scan.py"

    parser = argparse.ArgumentParser(
        description="Zero-AI stdlib multi-turn agent trajectory biomarker scanner (< 150 us/trajectory)."
    )
    parser.add_argument(
        "target",
        type=str,
        help="Path to a .jsonl trajectory file or directory containing .jsonl files.",
    )
    parser.add_argument(
        "--rule",
        type=str,
        default=str(ROOT / "artifacts" / "traj_distill_4b" / "distilled_traj_rule.json"),
        help="Path to exported distilled_traj_rule.json",
    )
    parser.add_argument("--top", type=int, default=15, help="Number of highest-risk trajectories to display.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    guard = load_distilled_traj_guard(args.rule)
    target = Path(args.target)
    files = sorted(target.rglob("*.jsonl")) if target.is_dir() else [target]
    all_rows = []
    for fp in files:
        if fp.is_file():
            rows = scan_jsonl_file(guard, fp)
            for r in rows:
                r["file"] = str(fp)
            all_rows.extend(rows)

    elapsed = time.perf_counter() - t0
    all_rows.sort(key=lambda r: r["risk_prob"], reverse=True)
    n_flagged = sum(1 for r in all_rows if r["flagged"])

    assert "torch" not in sys.modules and "numpy" not in sys.modules

    if args.as_json:
        print(
            json.dumps(
                {
                    "zero_torch": True,
                    "zero_numpy": True,
                    "n_files": len(files),
                    "n_trajectories": len(all_rows),
                    "n_flagged": n_flagged,
                    "elapsed_seconds": round(elapsed, 4),
                    "trajs_per_sec": round(len(all_rows) / max(elapsed, 1e-9), 1),
                    "top_findings": all_rows[: args.top],
                },
                indent=2,
            )
        )
        return 0

    tps = len(all_rows) / max(elapsed, 1e-9)
    print(
        f"Trajectory Biomarker Guardrail (0 PyTorch, 0 NumPy) | "
        f"Scanned {len(all_rows)} trajectories across {len(files)} file(s) in {elapsed:.3f}s "
        f"({tps:,.0f} trajs/sec) | Flagged: {n_flagged}/{len(all_rows)} (tau={guard.threshold:.3f})"
    )
    print("-" * 108)
    print(f"{'RISK':>7s}  {'FLAG':>4s}  {'TURNS':>5s}  {'REPO':26s}  {'TRAJ_ID':28s}  {'TOP BIOMARKER TERM'}")
    print("-" * 108)
    for r in all_rows[: args.top]:
        flag = "WARN" if r["flagged"] else " ok "
        print(
            f"{r['risk_prob']:7.3f}  {flag:>4s}  {r['n_turns']:5d}  "
            f"{str(r['repo'])[:26]:26s}  {str(r['traj_id'])[:28]:28s}  "
            f"{r['top_term'][:34]} ({r['top_contribution']:+.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
