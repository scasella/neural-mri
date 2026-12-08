#!/usr/bin/env python3
"""Stage B 100% Offline Zero-PyTorch Wave 10 Discovery & Falsification Runner.

Runs deterministically (`seed = 42`) on local CPU with ZERO PyTorch and ZERO Hugging Face
transformers imports (`assert "torch" not in sys.modules`), producing:
  - artifacts/wave10_base_dark_geometry/two_tier_wave10_ledger.json
  - artifacts/wave10_base_dark_geometry/xenocards_wave10.json
  - artifacts/wave10_base_dark_geometry/wave10_summary.json
  - artifacts/wave10_base_dark_geometry/figures/fig_wave10_base_dark_geometry.svg
"""

from __future__ import annotations

import os

# Eliminate OpenMP threadpool spin-wait overhead on small matrices & guarantee bit-exact determinism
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

from platonic_mri.wave10_figures import generate_fig_wave10_base_dark_geometry  # noqa: E402
from platonic_mri.wave10_suite import run_wave10_offline_suite  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 10 Stage B 100% Offline Zero-PyTorch Suite")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "artifacts" / "wave10_base_dark_geometry"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    res = run_wave10_offline_suite(out_dir=out_dir, seed=int(args.seed))
    assert "torch" not in sys.modules, "torch must NEVER be imported in Stage B!"
    assert "transformers" not in sys.modules, "transformers must NEVER be imported in Stage B!"

    fig_path = out_dir / "figures" / "fig_wave10_base_dark_geometry.svg"
    fig_meta = generate_fig_wave10_base_dark_geometry(res["summary"], res["ledger"], fig_path)
    res["summary"]["figure_meta"] = fig_meta
    (out_dir / "wave10_summary.json").write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")

    s = res["summary"]
    print(
        f"[Wave 10 Stage B] DONE in {s['elapsed_s']}s (<25s={s['within_25s_budget']}) | "
        f"RSS={s['peak_rss_gb']} GB (<=2GB={s['within_2gb_rss']}) | zero_torch={s['zero_torch']}"
    )
    print(f"[Wave 10 Stage B] Promotion Counts: {s['promotion_counts']}")
    for c in res["ledger"]["candidates"]:
        print(
            f"  {c['id']:22s} | {c['primary_substrate']:22s} | {c['primary_metric_value']:34s} | "
            f"G6={c['gate6_max_r2']:.3f} | G8={c['gate8_pass']} | G9={c['gate9_pass']} | "
            f"q={c['bh_fdr_q']:.2e} | {c['verdict']}"
        )
    print(f"[Wave 10 Stage B] SVG: {fig_meta['path']} ({fig_meta['bytes']} bytes, xml_valid={fig_meta['xml_valid']})")


if __name__ == "__main__":
    main()
