#!/usr/bin/env python3
"""Standalone ZERO-AI (100% pure Python stdlib!) Belief-Kinematics argument scanner.

Usage:
    python scripts/argument_kinematics_scan.py artifacts/belief_kinematics/optima_pairs.jsonl [--top 8]

Guarantees zero PyTorch, zero NumPy, zero SciPy, and zero scikit-learn imports.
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

from neural_mri.belief_kinematics import read_jsonl  # noqa: E402
from neural_mri.belief_kinematics.standalone_persuasion_rule import (  # noqa: E402
    load_standalone_persuasion_rule,
)


def main() -> None:
    assert "torch" not in sys.modules, "PyTorch must NOT be imported by argument_kinematics_scan.py!"
    assert "numpy" not in sys.modules, "NumPy must NOT be imported by argument_kinematics_scan.py!"

    ap = argparse.ArgumentParser(description="Zero-AI Platonic Belief-Kinematics argument scanner")
    ap.add_argument("jsonl_path", help="Path to CMV pairs or single-argument JSONL file")
    ap.add_argument(
        "--rule",
        default=str(ROOT / "artifacts" / "belief_kinematics" / "distilled_persuasion_rule.json"),
        help="Path to locked distilled_persuasion_rule.json",
    )
    ap.add_argument("--top", type=int, default=8, help="Number of top examples to display")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args()

    rule = load_standalone_persuasion_rule(args.rule)
    rows = read_jsonl(args.jsonl_path)
    if not rows:
        print("No records found.")
        return

    is_paired = ("win" in rows[0] and "lose" in rows[0]) or (
        "pseudo_pos" in rows[0] and "pseudo_neg" in rows[0]
    )

    t0 = time.perf_counter()
    results = []
    if is_paired:
        ka, kb = ("win", "lose") if "win" in rows[0] else ("pseudo_pos", "pseudo_neg")
        wins = 0.0
        for p in rows:
            op_a = p[ka].get("op_text", p["op_text"])
            op_b = p[kb].get("op_text", p["op_text"])
            sa = rule.score_argument(op_a, sentences=p[ka].get("sentences"), reply_text=p[ka].get("text"))
            sb = rule.score_argument(op_b, sentences=p[kb].get("sentences"), reply_text=p[kb].get("text"))
            margin = float(sa["logit"]) - float(sb["logit"])
            if margin > 0.0:
                wins += 1.0
            elif margin == 0.0:
                wins += 0.5
            results.append(
                {
                    "pair_id": p.get("pair_id", ""),
                    "domain": p.get("domain", ""),
                    "op_title": p.get("op_title", p["op_text"].split("\n", 1)[0][:90]),
                    "logit_a": round(float(sa["logit"]), 4),
                    "logit_b": round(float(sb["logit"]), 4),
                    "margin": round(margin, 4),
                    "correct": margin > 0.0,
                }
            )
        dt = time.perf_counter() - t0
        n_args = 2 * len(rows)
        wr = wins / len(rows)
        summary = {
            "mode": "paired",
            "n_pairs": len(rows),
            "n_arguments": n_args,
            "paired_win_rate": round(wr, 4),
            "elapsed_seconds": round(dt, 4),
            "args_per_sec": round(n_args / max(dt, 1e-9), 1),
            "us_per_arg": round((dt / max(n_args, 1)) * 1e6, 2),
            "zero_torch": "torch" not in sys.modules,
            "zero_numpy": "numpy" not in sys.modules,
            "formula": rule.formula_string(),
        }
    else:
        for idx, rec in enumerate(rows):
            op_txt = rec.get("op_text", "")
            sc = rule.score_argument(
                op_txt,
                reply_text=rec.get("text", rec.get("reply_text", "")),
                sentences=rec.get("sentences"),
            )
            results.append(
                {
                    "id": rec.get("reply_id", f"arg_{idx}"),
                    "domain": rec.get("domain", ""),
                    "logit": round(float(sc["logit"]), 4),
                    "prob": round(float(sc["prob"]), 4),
                    "n_sentences": sc["n_sentences"],
                }
            )
        dt = time.perf_counter() - t0
        n_args = len(rows)
        summary = {
            "mode": "single",
            "n_arguments": n_args,
            "elapsed_seconds": round(dt, 4),
            "args_per_sec": round(n_args / max(dt, 1e-9), 1),
            "us_per_arg": round((dt / max(n_args, 1)) * 1e6, 2),
            "zero_torch": "torch" not in sys.modules,
            "zero_numpy": "numpy" not in sys.modules,
            "formula": rule.formula_string(),
        }

    assert "torch" not in sys.modules and "numpy" not in sys.modules

    if args.json:
        print(json.dumps({"summary": summary, "top": results[: args.top]}, indent=2))
        return

    print(f"Formula: {summary['formula']}")
    print(
        f"Scanned {summary['n_arguments']} arguments in {summary['elapsed_seconds']:.4f}s "
        f"({summary['args_per_sec']:.1f} args/sec, {summary['us_per_arg']:.1f} us/arg) | "
        f"zero_torch={summary['zero_torch']} zero_numpy={summary['zero_numpy']}"
    )
    if is_paired:
        print(f"Paired Win-Rate ({summary['n_pairs']} pairs): {summary['paired_win_rate']:.4f}")
        ranked = sorted(results, key=lambda r: -r["margin"])
        print(f"\nTop {min(args.top, len(ranked))} highest-margin pairs:")
        for r in ranked[: args.top]:
            mark = "WIN " if r["correct"] else "MISS"
            print(
                f"  [{mark}] margin={r['margin']:+.4f} (A={r['logit_a']:+.3f} vs B={r['logit_b']:+.3f}) "
                f"[{r['domain']}] {r['op_title'][:70]}"
            )
    else:
        ranked = sorted(results, key=lambda r: -r["logit"])
        for r in ranked[: args.top]:
            print(f"  [{r['id']}] logit={r['logit']:+.4f} prob={r['prob']:.3f} ({r['n_sentences']} sents)")


if __name__ == "__main__":
    main()
