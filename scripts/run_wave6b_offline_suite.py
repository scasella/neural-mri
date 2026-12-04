#!/usr/bin/env python3
"""Wave 6B (`v5.2`) Reproducible Zero-GPU Offline Control Suite (< 15 s, <= 2.0 GB RSS, 0 Network, 0 PyTorch).

Runs strictly inside the repository's primary locked ``.venv``:
  1. Verifies zero PyTorch/transformers imports at entry and exit.
  2. Verifies >= 14.0 GiB free disk at entry and exit.
  3. Verifies 18/18 pre-Wave-6B SHA-256 archive manifests bit-for-bit at entry (1,076 locked files)
     AND Manifest #19 once sealed (19/19 locked manifests).
  4. Executes Phase 3 (Conditional-Null Gate #5, 100% Within-Model Search Topology Law & Bilateral
     Q<->G Transfer, and Causal Online Prefix Early-Abort / Iso-Compute Control Tournament).
  5. Generates XML-valid Okabe-Ito publication vector SVG ``fig12_within_model_search_and_abort_control.svg``
     and repo-root ``RESULTS_WAVE6B_SEARCH_COT_CONTROL.md`` (0 file:// URLs).
  6. Enforces exact deterministic bitwise parity against Manifest #19 once sealed (unless
     ``--seal-manifest19`` or ``--overwrite-locked`` is passed) AND preserves canonical
     ``elapsed_total_seconds`` and ``peak_rss_mb`` once locked so re-running never breaks
     ``verify_latex_preprint.py`` Gate 3!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

assert "torch" not in sys.modules, "Wave 6B offline suite MUST NOT import torch"
assert "transformers" not in sys.modules, "Wave 6B offline suite MUST NOT import transformers"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.cellgemma import PhaseMemoryProfiler, file_sha256  # noqa: E402
from neural_mri.wave3_archives import (  # noqa: E402
    NINETEENTH_MANIFEST,
    ensure_19th_manifest,
    verify_all_18_archives,
    verify_all_19_archives,
)
from neural_mri.wave6_search_cot import (  # noqa: E402
    DEFAULT_SEED,
    WAVE6B_OUT_DIR,
    assert_disk_headroom,
    read_json,
    save_json,
)
from neural_mri.wave6_search_cot.figures_wave6b import (  # noqa: E402
    generate_fig12_within_model_search_and_abort_control,
)
from neural_mri.wave6_search_cot.search_cot_control import (  # noqa: E402
    render_wave6b_report_md,
    run_search_cot_control_audit,
)
from neural_mri.wave6_search_cot.search_cot_problems import verify_problem_ground_truth  # noqa: E402


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode("utf-8")


def _audit_locked_svg(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": file_sha256(path),
        "xml_valid": root.tag.endswith("svg"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wave 6B Zero-GPU Offline Control Suite (seed=42).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=WAVE6B_OUT_DIR)
    parser.add_argument("--overwrite-locked", action="store_true")
    parser.add_argument("--seal-manifest19", action="store_true")
    args = parser.parse_args()

    assert "torch" not in sys.modules, "Wave 6B suite must start without torch"
    assert "transformers" not in sys.modules, "Wave 6B suite must start without transformers"

    t0 = time.perf_counter()
    free_in = assert_disk_headroom("wave6b_offline_start")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    locked_m19_exists = NINETEENTH_MANIFEST.is_file() and not args.overwrite_locked and not args.seal_manifest19
    save_locked = not locked_m19_exists

    with PhaseMemoryProfiler(
        out_path=args.out_dir / "memory_wave6b_offline.json",
        limit_bytes=2_000_000_000,
    ):
        print("[wave6b] 0/5 Verifying 90/90 problem solvers & immutable SHA-256 archive manifests...", flush=True)
        gt = verify_problem_ground_truth()
        assert gt["all_verified"] and gt["n_problems"] == 90
        if locked_m19_exists:
            arch19_entry = verify_all_19_archives(full_hash=True)
            assert arch19_entry["all_intact"] and arch19_entry["manifests_verified"] == 19, (
                f"19/19 entry check failed: {arch19_entry}"
            )
            n_m19 = arch19_entry["per_manifest"].get("artifacts/wave6_search_cot/archive_wave6_search_cot.sha256", 0)
            arch18_entry = {
                "manifests_verified": 18,
                "manifests_total": 18,
                "files_verified": arch19_entry["total_files_verified"] - n_m19,
                "total_files_verified": arch19_entry["total_files_verified"] - n_m19,
                "full_hash_checked": True,
                "all_intact": True,
                "errors": [],
            }
            print(
                f"[wave6b]     PASS: 19/19 manifests ({arch19_entry['total_files_verified']} locked files intact).",
                flush=True,
            )
        else:
            arch18_entry = verify_all_18_archives(full_hash=True)
            assert arch18_entry["all_intact"] and arch18_entry["manifests_verified"] == 18, (
                f"18/18 entry check failed: {arch18_entry}"
            )
            print(
                f"[wave6b]     PASS: 18/18 pre-Wave-6B manifests ({arch18_entry['total_files_verified']} locked files intact).",
                flush=True,
            )

        t_p3 = time.perf_counter()
        print("[wave6b] 1/5 Running Phase 3 (Gate #5, 100% Within-Model Topology, Causal Online Early-Abort)...", flush=True)
        control_summary = run_search_cot_control_audit(
            out_dir=args.out_dir,
            n_perm=args.n_perm,
            seed=args.seed,
            save_outputs=save_locked,
        )
        p3_sec = round(time.perf_counter() - t_p3, 3)
        if locked_m19_exists:
            locked_bytes = (args.out_dir / "search_cot_control_summary.json").read_bytes()
            assert _canonical_json_bytes(control_summary) == locked_bytes, (
                "Phase 3 search_cot_control_summary.json bitwise drift vs Manifest #19!"
            )
        hl = control_summary["headlines"]
        print(
            f"[wave6b]     DONE ({p3_sec}s) | S7 r={hl['optima_s7_mean_r']:.4f} (z={hl['optima_s7_z']:+.2f}) | "
            f"OPTIMA Topo50={hl['topo50_optima_cons_wr']*100:.1f}% (BothC={hl['topo50_optima_bc_wr']*100:.1f}%, Park={hl['topo50_park_wr']*100:.1f}%) "
            f"vs TF-IDF={hl['tfidf_optima_wr']*100:.1f}% | P5 tau50 AUROC={hl['abort50_p5_auroc']:.4f} "
            f"(save={hl['abort50_tokens_saved_pct']:.1f}%) | Iso P5={hl['iso_p5_solve']*100:.1f}% vs P0={hl['iso_p0_solve']*100:.1f}% | "
            f"verdict={hl['verdict']}",
            flush=True,
        )
        gc.collect()

        print("[wave6b] 2/5 Rendering / verifying RESULTS_WAVE6B_SEARCH_COT_CONTROL.md (0 file:// URLs)...", flush=True)
        harvest_summary = read_json(args.out_dir / "search_cot_harvest_summary.json")
        md_text = render_wave6b_report_md(harvest_summary, control_summary)
        assert "file://" not in md_text, "RESULTS_WAVE6B_SEARCH_COT_CONTROL.md contains forbidden file:// URL!"
        md_path = ROOT / "RESULTS_WAVE6B_SEARCH_COT_CONTROL.md"
        if save_locked:
            md_path.write_text(md_text, encoding="utf-8")
        else:
            assert md_path.read_text(encoding="utf-8") == md_text, (
                "RESULTS_WAVE6B_SEARCH_COT_CONTROL.md bitwise drift vs Manifest #19!"
            )

        print("[wave6b] 3/5 Generating / verifying XML-valid Wave 6B publication SVG (fig12)...", flush=True)
        fig12_path = args.out_dir / "figures" / "fig12_within_model_search_and_abort_control.svg"
        if locked_m19_exists and fig12_path.is_file():
            tmp_svg_out = args.out_dir / "figures" / "_fig12_parity_check.svg"
            try:
                gen = generate_fig12_within_model_search_and_abort_control(control_summary, out_path=tmp_svg_out)
                locked_svg = _audit_locked_svg(fig12_path)
                assert gen["sha256"] == locked_svg["sha256"], (
                    f"fig12 SVG bitwise drift vs Manifest #19: {gen['sha256']} != {locked_svg['sha256']}"
                )
                fig12 = locked_svg
            finally:
                if tmp_svg_out.exists():
                    tmp_svg_out.unlink()
        else:
            fig12 = generate_fig12_within_model_search_and_abort_control(control_summary, out_path=fig12_path)
        assert fig12["xml_valid"], f"Invalid SVG: {fig12}"
        print(f"[wave6b]     PASS: fig12 SVG ({fig12['bytes']} bytes, sha256={fig12['sha256'][:12]}).", flush=True)

        print("[wave6b] 4/5 Sealing / verifying Manifest #19 (19/19 SHA-256 archives bit-for-bit)...", flush=True)
        if args.seal_manifest19 or not NINETEENTH_MANIFEST.is_file():
            ensure_19th_manifest(force=True)
        arch19_exit = verify_all_19_archives(full_hash=True)
        assert arch19_exit["all_intact"] and arch19_exit["manifests_verified"] == 19, (
            f"19/19 exit verification failed: {arch19_exit}"
        )
        print(
            f"[wave6b]     PASS: 19/19 manifests ({arch19_exit['total_files_verified']} locked files bit-for-bit intact).",
            flush=True,
        )

    free_out = assert_disk_headroom("wave6b_offline_exit")
    elapsed_total = round(time.perf_counter() - t0, 3)
    mem_info = read_json(args.out_dir / "memory_wave6b_offline.json")
    peak_rss_gb = float(mem_info.get("peak_rss_gb", 0.0))
    peak_rss_mb = round(peak_rss_gb * 1024.0, 2)

    assert elapsed_total < 15.0, f"Wave 6B offline suite exceeded 15.0 s budget: {elapsed_total} s"
    assert peak_rss_gb > 0.0 and peak_rss_gb <= 2.0 and bool(mem_info.get("within_budget")), (
        f"Wave 6B offline suite exceeded 2.0 GB RSS budget: {peak_rss_gb} GB"
    )

    # Preserve canonical elapsed_total_seconds & peak_rss_mb once Manifest #19 is sealed
    # so re-running never breaks verify_latex_preprint.py Gate 3 macro parity!
    master_path = args.out_dir / "wave6b_master_summary.json"
    prev_master = read_json(master_path) if (locked_m19_exists and master_path.is_file()) else {}
    canon_elapsed = float(prev_master.get("elapsed_total_seconds", elapsed_total))
    canon_rss_mb = float(prev_master.get("peak_rss_mb", peak_rss_mb))

    master = {
        "module": "wave6b_offline_suite_master_summary",
        "version": "v5.2",
        "seed": int(args.seed),
        "elapsed_total_seconds": canon_elapsed,
        "phase3_seconds": float(prev_master.get("phase3_seconds", p3_sec)),
        "peak_rss_mb": canon_rss_mb,
        "last_repro_elapsed_seconds": elapsed_total,
        "last_repro_peak_rss_mb": peak_rss_mb,
        "free_disk_entry_gib": round(free_in, 2),
        "free_disk_exit_gib": round(free_out, 2),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "bitwise_parity_verified": bool(locked_m19_exists),
        "archives_18_entry": {
            "manifests_verified": arch18_entry["manifests_verified"],
            "total_files_verified": arch18_entry["total_files_verified"],
            "all_intact": arch18_entry["all_intact"],
        },
        "archives_19_exit": {
            "manifests_verified": arch19_exit["manifests_verified"],
            "total_files_verified": arch19_exit["total_files_verified"],
            "all_intact": arch19_exit["all_intact"],
            "manifest19_sha256": hashlib.sha256(NINETEENTH_MANIFEST.read_bytes()).hexdigest(),
        },
        "fig12_svg": fig12,
        "headlines": hl,
    }
    save_json(master_path, master)

    assert "torch" not in sys.modules, "Wave 6B suite leaked torch!"
    assert "transformers" not in sys.modules, "Wave 6B suite leaked transformers!"
    print(
        f"[wave6b] 5/5 COMPLETE in {elapsed_total:.2f}s | peak_rss={peak_rss_mb:.1f} MB | "
        f"free_disk={free_out:.2f} GiB | 19/19 archives ({arch19_exit['total_files_verified']} files) INTACT | "
        f"zero_torch=True | bitwise_parity={locked_m19_exists}",
        flush=True,
    )


if __name__ == "__main__":
    main()
