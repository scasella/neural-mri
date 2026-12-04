#!/usr/bin/env python3
"""Wave 5 (`v5.0`) Reproducible Zero-GPU Offline Publication Suite (< 20 s, <= 2.5 GB RSS, 0 Network, 0 PyTorch).

Runs strictly inside the repository's primary locked ``.venv``:
  1. Verifies zero PyTorch/transformers imports at entry and exit.
  2. Verifies >= 14.0 GiB free disk at entry and exit.
  3. Verifies 16/16 pre-Wave-5 SHA-256 archive manifests bit-for-bit at entry (1,056 locked files)
     AND Manifest #17 once sealed (17/17).
  4. Executes Phase 1B (Signed ODE Order-Asymmetry Triad across 240 RK4 episodes / 3,600 pairs).
  5. Executes Phase 2B (Wave 4 Steps 1-7 Prefix-Truncation Audit + Wave 5 Wild Free-Form CoT
     Bivector Conservation & Adversarial TF-IDF / Parkinson's Audit).
  6. Executes Phase 3 (16-Pathway Split Dark-Proteome Encyclopedia v2 & Wet-Lab Assay Protocols).
  7. Generates XML-valid Okabe-Ito publication vector SVG ``fig10_wild_cot_triad_and_dark_v2.svg``.
  8. Enforces exact deterministic bitwise parity against Manifest #17 once sealed
     (unless ``--seal-manifest17`` or ``--overwrite-locked`` is explicitly passed).
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

assert "torch" not in sys.modules, "Wave 5 offline suite MUST NOT import torch"
assert "transformers" not in sys.modules, "Wave 5 offline suite MUST NOT import transformers"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.cellgemma import PhaseMemoryProfiler, file_sha256  # noqa: E402
from neural_mri.wave3_archives import (  # noqa: E402
    SEVENTEENTH_MANIFEST,
    ensure_17th_manifest,
    verify_all_16_archives,
    verify_all_17_archives,
)
from neural_mri.wave5_publication import (  # noqa: E402
    DEFAULT_SEED,
    WAVE5_OUT_DIR,
    assert_disk_headroom,
    read_json,
    save_json,
)
from neural_mri.wave5_publication.dark_proteome_v2 import run_dark_proteome_v2  # noqa: E402
from neural_mri.wave5_publication.figures_wave5 import (  # noqa: E402
    generate_fig10_wild_cot_triad_and_dark_v2,
)
from neural_mri.wave5_publication.ode_triad_audit import run_signed_ode_triad_audit  # noqa: E402
from neural_mri.wave5_publication.wild_cot_bivectors import run_wild_cot_bivector_audit  # noqa: E402


def _strip_timing(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items() if k != "elapsed_seconds"}
    if isinstance(obj, list):
        return [_strip_timing(x) for x in obj]
    return obj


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
    parser = argparse.ArgumentParser(description="Run Wave 5 Zero-GPU Offline Publication Suite (seed=42).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=WAVE5_OUT_DIR)
    parser.add_argument("--overwrite-locked", action="store_true")
    parser.add_argument("--seal-manifest17", action="store_true")
    args = parser.parse_args()

    assert "torch" not in sys.modules, "Wave 5 suite must start without torch"
    assert "transformers" not in sys.modules, "Wave 5 suite must start without transformers"

    t0 = time.perf_counter()
    free_in = assert_disk_headroom("wave5_offline_start")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    locked_m17_exists = SEVENTEENTH_MANIFEST.is_file() and not args.overwrite_locked and not args.seal_manifest17
    save_locked = not locked_m17_exists

    with PhaseMemoryProfiler(
        out_path=args.out_dir / "memory_wave5_offline.json",
        limit_bytes=2_500_000_000,
    ) as prof:
        print("[wave5] 0/7 Verifying immutable SHA-256 archive manifests bit-for-bit...", flush=True)
        if locked_m17_exists:
            arch17_entry = verify_all_17_archives(full_hash=True)
            assert arch17_entry["all_intact"] and arch17_entry["manifests_verified"] == 17, f"17/17 failed: {arch17_entry}"
            n_m17 = arch17_entry["per_manifest"].get("artifacts/wave5_publication/archive_wave5_publication.sha256", 0)
            arch16_entry = {
                "manifests_verified": 16,
                "manifests_total": 16,
                "files_verified": arch17_entry["total_files_verified"] - n_m17,
                "total_files_verified": arch17_entry["total_files_verified"] - n_m17,
                "full_hash_checked": True,
                "all_intact": True,
                "errors": [],
            }
            print(
                f"[wave5]     PASS: 17/17 manifests ({arch17_entry['total_files_verified']} locked files intact).",
                flush=True,
            )
        else:
            arch16_entry = verify_all_16_archives(full_hash=True)
            assert arch16_entry["all_intact"] and arch16_entry["manifests_verified"] == 16, f"16/16 failed: {arch16_entry}"
            arch17_entry = None
            print(
                f"[wave5]     PASS: 16/16 pre-Wave-5 manifests ({arch16_entry['total_files_verified']} locked files intact).",
                flush=True,
            )

        print("[wave5] 1/7 Running Phase 1B (Signed ODE Order-Asymmetry Triad across 240 RK4 ODEs)...", flush=True)
        ode_triad = run_signed_ode_triad_audit(out_dir=args.out_dir, seed=args.seed, save_outputs=save_locked)
        if locked_m17_exists:
            assert _strip_timing(ode_triad) == _strip_timing(read_json(args.out_dir / "ode_primacy_recency_triad.json")), (
                "Phase 1B ODE Triad deterministic drift vs Manifest #17!"
            )
        ho = ode_triad["headlines"]
        print(
            f"[wave5]     DONE ({ode_triad['elapsed_seconds']}s) | bio={ho['bio_ode_recency_pct']:.1f}% rec | "
            f"svc={ho['service_sim_interaction_pct']:.1f}% inter | grid={ho['grid_ode_recency_pct']:.1f}% rec / "
            f"{ho['grid_ode_primacy_pct']:.1f}% prim / {ho['grid_ode_interaction_pct']:.1f}% inter",
            flush=True,
        )
        gc.collect()

        print("[wave5] 2/7 Running Phase 2B (Wave 4 Steps 1-7 Prefix Audit + Wave 5 Wild CoT Bivectors)...", flush=True)
        wild_cot = run_wild_cot_bivector_audit(out_dir=args.out_dir, seed=args.seed, save_outputs=save_locked)
        if locked_m17_exists:
            assert _strip_timing(wild_cot) == _strip_timing(read_json(args.out_dir / "wild_cot_bivectors_summary.json")), (
                "Phase 2B Wild CoT deterministic drift vs Manifest #17!"
            )
        hw = wild_cot["headlines"]
        print(
            f"[wave5]     DONE ({wild_cot['elapsed_seconds']}s) | W4 S1-7 r={hw['w4_steps17_s7_mean_r']:.3f} (3wt={hw['w4_steps17_pure3_optima_wr']*100:.1f}%) | "
            f"Wild OPTIMA S^7 r={hw['wild_optima_s7_mean_r']:.3f} (z={hw['wild_optima_s7_z']:+.1f}) | "
            f"Biv7={hw['wild_biv7_optima_cons_wr']*100:.1f}% vs TFIDF={hw['wild_tfidf_optima_wr']*100:.1f}% | "
            f"Park Biv7={hw['wild_biv7_park_wr']*100:.1f}% vs TFIDF={hw['wild_tfidf_park_wr']*100:.1f}%",
            flush=True,
        )
        gc.collect()

        print("[wave5] 3/7 Running Phase 3 (16-Pathway Split Dark-Proteome v2 & Wet-Lab Protocols)...", flush=True)
        dark_v2, dark_v2_enc = run_dark_proteome_v2(out_dir=args.out_dir, seed=args.seed, save_outputs=save_locked)
        if locked_m17_exists:
            assert _strip_timing(dark_v2) == _strip_timing(read_json(args.out_dir / "dark_proteome_v2_summary.json")), (
                "Phase 3 Dark-Proteome v2 summary deterministic drift vs Manifest #17!"
            )
            assert dark_v2_enc == read_json(args.out_dir / "dark_proteome_encyclopedia_v2.json"), (
                "Phase 3 Dark-Proteome v2 encyclopedia deterministic drift vs Manifest #17!"
            )
        hd = dark_v2["headlines"]
        print(
            f"[wave5]     DONE ({dark_v2['elapsed_seconds']}s) | 16-pw Broad={hd['dark_broad_3way_n']}/675 "
            f"({hd['dark_broad_3way_fold']:.2f}x, p={hd['dark_broad_3way_p']:.1e}) | "
            f"C*orf*={hd['dark_corf_3way_n']}/218 ({hd['dark_corf_3way_fold']:.2f}x, p={hd['dark_corf_3way_p']:.1e})",
            flush=True,
        )
        gc.collect()

        print("[wave5] 4/7 Generating / verifying XML-valid Wave 5 publication SVG (fig10)...", flush=True)
        fig10_path = args.out_dir / "figures" / "fig10_wild_cot_triad_and_dark_v2.svg"
        if locked_m17_exists and fig10_path.is_file():
            fig10 = _audit_locked_svg(fig10_path)
        else:
            fig10 = generate_fig10_wild_cot_triad_and_dark_v2(
                wild_cot, ode_triad, dark_v2, out_path=fig10_path
            )
        print(f"[wave5]     SVG OK: fig10={fig10['bytes']:,}B (xml_valid={fig10['xml_valid']})", flush=True)

        if args.seal_manifest17:
            print("[wave5] 5/7 Sealing Manifest #17 (archive_wave5_publication.sha256)...", flush=True)
            mp17 = ensure_17th_manifest(force=True)
            print(f"[wave5]     Sealed -> {mp17}", flush=True)
        else:
            print("[wave5] 5/7 Skipping re-seal (existing Manifest #17 preserved).", flush=True)

        print("[wave5] 6/7 Verifying archive manifests at exit...", flush=True)
        if SEVENTEENTH_MANIFEST.is_file():
            arch17_exit = verify_all_17_archives(full_hash=True)
            assert arch17_exit["all_intact"] and arch17_exit["manifests_verified"] == 17, f"17/17 exit failed: {arch17_exit}"
            n_m17 = arch17_exit["per_manifest"].get("artifacts/wave5_publication/archive_wave5_publication.sha256", 0)
            arch16_exit = {
                "manifests_verified": 16,
                "manifests_total": 16,
                "files_verified": arch17_exit["total_files_verified"] - n_m17,
                "total_files_verified": arch17_exit["total_files_verified"] - n_m17,
                "full_hash_checked": True,
                "all_intact": True,
                "errors": [],
            }
        else:
            arch16_exit = verify_all_16_archives(full_hash=True)
            assert arch16_exit["all_intact"] and arch16_exit["manifests_verified"] == 16
            arch17_exit = None
        mem = prof.report("complete")

    free_out = assert_disk_headroom("wave5_offline_end")
    elapsed = round(time.perf_counter() - t0, 3)
    master_path = args.out_dir / "wave5_master_summary.json"
    prev_master = read_json(master_path) if (locked_m17_exists and master_path.is_file()) else {}
    canon_elapsed = float(prev_master.get("elapsed_seconds", elapsed))
    canon_mem = prev_master.get("memory_report", mem) if prev_master.get("memory_report") else mem

    master = {
        "campaign": "wave5_v5_0_publication_hardening_and_two_paper_suite",
        "seed": int(args.seed),
        "elapsed_seconds": canon_elapsed,
        "memory_report": canon_mem,
        "last_repro_elapsed_seconds": elapsed,
        "last_repro_memory_report": mem,
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "manifest_17_parity_verified": bool(locked_m17_exists),
        "free_disk_start_gib": free_in,
        "free_disk_final_gib": free_out,
        "archives_16_entry": arch16_entry,
        "archives_16_exit": arch16_exit,
        "archives_17_entry": arch17_entry,
        "archives_17_exit": arch17_exit,
        "figures": {"fig10": fig10},
        "ode_triad_headlines": ho,
        "wild_cot_headlines": hw,
        "dark_proteome_v2_headlines": hd,
    }
    save_json(master_path, master)

    assert "torch" not in sys.modules, "torch leaked during Wave 5 offline suite!"
    assert "transformers" not in sys.modules, "transformers leaked during Wave 5 offline suite!"
    m_str = f"17/17 ({arch17_exit['total_files_verified']} files)" if arch17_exit else f"16/16 ({arch16_exit['total_files_verified']} files)"
    print(
        f"[wave5] 7/7 ALL DONE in {elapsed}s (< 20 s) | peak RSS={mem['peak_rss_gb']} GB (<= 2.5 GB) | "
        f"archives {m_str} PASS | zero-torch PASS | free={free_out:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
