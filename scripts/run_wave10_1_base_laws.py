#!/usr/bin/env python3
"""Stage B 100% Offline Zero-PyTorch Wave 10.1 Architectural-Law Registration Runner.

Runs deterministically (`seed = 42`) on local CPU in `< 15.0 s` and `<= 1.5 GB` peak RSS
with ZERO PyTorch and ZERO Hugging Face transformers imports (`assert "torch" not in sys.modules`),
producing:
  - artifacts/wave10_1_base_architectural_laws/two_tier_wave10_1_ledger.json
  - artifacts/wave10_1_base_architectural_laws/wave10_1_summary.json
  - artifacts/wave10_1_base_architectural_laws/figures/fig_wave10_1_base_architectural_laws.svg
"""

from __future__ import annotations

import os

# Eliminate OpenMP threadpool contention on small matrices & guarantee bit-exact determinism
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from platonic_mri.wave10_1_figures import generate_fig_wave10_1_base_architectural_laws  # noqa: E402
from platonic_mri.wave10_1_suite import run_wave10_1_offline_suite  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 10.1 Stage B 100% Offline Zero-PyTorch Suite")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "artifacts" / "wave10_1_base_architectural_laws"),
    )
    parser.add_argument(
        "--w10-dir",
        type=str,
        default=str(ROOT / "artifacts" / "wave10_base_dark_geometry"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    w10_dir = Path(args.w10_dir)
    res = run_wave10_1_offline_suite(out_dir=out_dir, w10_dir=w10_dir, seed=int(args.seed))
    assert "torch" not in sys.modules, "torch must NEVER be imported in Wave 10.1 Stage B!"
    assert "transformers" not in sys.modules, "transformers must NEVER be imported in Wave 10.1 Stage B!"

    fig_path = out_dir / "figures" / "fig_wave10_1_base_architectural_laws.svg"
    fig_meta = generate_fig_wave10_1_base_architectural_laws(res["summary"], res["ledger"], fig_path)
    res["summary"]["figure_meta"] = fig_meta
    (out_dir / "wave10_1_summary.json").write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")

    s = res["summary"]
    print(
        f"[Wave 10.1 Stage B] DONE in {s['elapsed_s']}s (<15s={s['within_15s_budget']}) | "
        f"RSS={s['peak_rss_gb']} GB (<=1.5GB={s['within_1_5gb_rss']}) | zero_torch={s['zero_torch']}"
    )
    print(f"[Wave 10.1 Stage B] Promotion Counts: {s['promotion_counts']}")
    for c in res["ledger"]["candidates"]:
        print(
            f"  {c['id']:10s} | {c['verdict']:33s} | q={c['bh_fdr_q']:.2e} | "
            f"G6={c['gate6_max_r2']:.4f}({c['gate6_pass']}) | {c['primary_metric_value']}"
        )
    print(f"[Wave 10.1 Stage B] SVG: {fig_meta['path']} ({fig_meta['bytes']} bytes, xml_valid={fig_meta['xml_valid']})")


if __name__ == "__main__":
    main()
