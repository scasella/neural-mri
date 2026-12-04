#!/usr/bin/env python3
"""Wave 6A (`v5.1`) Reproducible Zero-GPU Offline Validation Suite (< 12 s, <= 2.0 GB RSS, 0 Network, 0 PyTorch).

Runs strictly inside the repository's primary locked ``.venv``:
  1. Verifies zero PyTorch/transformers imports at entry and exit.
  2. Verifies >= 14.0 GiB free disk at entry and exit.
  3. Verifies 17/17 pre-Wave-6A SHA-256 archive manifests bit-for-bit at entry (1,064 locked files)
     AND Manifest #18 once sealed (18/18, 1,076 locked files).
  4. Executes Phase 2 (Conditional-Null Gate #4, Chemical-to-Genetic Bridge, Prospective 20-Gene
     Dark-Proteome Audit & Protocol 1 DepMap Thyroid Dependency Check).
  5. Executes Phase 3 (Turnkey GRCh38 dCas9-KRAB CRISPRi Oligos, Exon-Junction RT-qPCR Primers,
     3 Randomized 96-Well Plate Maps & 7/7 Synthetic Gate Engine Verification).
  6. Generates XML-valid Okabe-Ito publication vector SVG ``fig11_orthogonal_crispr_and_bench_kit.svg``
     and repo-root ``RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md`` (0 file:// URLs).
  7. Enforces exact deterministic bitwise parity against Manifest #18 once sealed
     (unless ``--seal-manifest18`` or ``--overwrite-locked`` is explicitly passed).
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

assert "torch" not in sys.modules, "Wave 6A offline suite MUST NOT import torch"
assert "transformers" not in sys.modules, "Wave 6A offline suite MUST NOT import transformers"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.cellgemma import PhaseMemoryProfiler, file_sha256  # noqa: E402
from neural_mri.wave3_archives import (  # noqa: E402
    EIGHTEENTH_MANIFEST,
    ensure_18th_manifest,
    verify_all_17_archives,
    verify_all_18_archives,
)
from neural_mri.wave6_bio_validation import (  # noqa: E402
    BENCH_KIT_DIR,
    DEFAULT_SEED,
    WAVE6A_OUT_DIR,
    assert_disk_headroom,
    read_json,
    save_json,
)
from neural_mri.wave6_bio_validation.bench_execution_kit import build_bench_execution_kit  # noqa: E402
from neural_mri.wave6_bio_validation.figures_wave6a import (  # noqa: E402
    generate_fig11_orthogonal_crispr_and_bench_kit,
)
from neural_mri.wave6_bio_validation.orthogonal_crispr_validation import (  # noqa: E402
    render_wave6a_report_md,
    run_orthogonal_crispr_validation,
)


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
    parser = argparse.ArgumentParser(description="Run Wave 6A Zero-GPU Offline Validation Suite (seed=42).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=WAVE6A_OUT_DIR)
    parser.add_argument("--overwrite-locked", action="store_true")
    parser.add_argument("--seal-manifest18", action="store_true")
    args = parser.parse_args()

    assert "torch" not in sys.modules, "Wave 6A suite must start without torch"
    assert "transformers" not in sys.modules, "Wave 6A suite must start without transformers"

    t0 = time.perf_counter()
    free_in = assert_disk_headroom("wave6a_offline_start")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    locked_m18_exists = EIGHTEENTH_MANIFEST.is_file() and not args.overwrite_locked and not args.seal_manifest18
    save_locked = not locked_m18_exists

    with PhaseMemoryProfiler(
        out_path=args.out_dir / "memory_wave6a_offline.json",
        limit_bytes=2_000_000_000,
    ) as prof:
        print("[wave6a] 0/6 Verifying immutable SHA-256 archive manifests bit-for-bit...", flush=True)
        if locked_m18_exists:
            arch18_entry = verify_all_18_archives(full_hash=True)
            assert arch18_entry["all_intact"] and arch18_entry["manifests_verified"] == 18, (
                f"18/18 entry check failed: {arch18_entry}"
            )
            n_m18 = arch18_entry["per_manifest"].get("artifacts/wave6_bio_validation/archive_wave6_bio_validation.sha256", 0)
            arch17_entry = {
                "manifests_verified": 17,
                "manifests_total": 17,
                "files_verified": arch18_entry["total_files_verified"] - n_m18,
                "total_files_verified": arch18_entry["total_files_verified"] - n_m18,
                "full_hash_checked": True,
                "all_intact": True,
                "errors": [],
            }
            print(
                f"[wave6a]     PASS: 18/18 manifests ({arch18_entry['total_files_verified']} locked files intact).",
                flush=True,
            )
        else:
            arch17_entry = verify_all_17_archives(full_hash=True)
            assert arch17_entry["all_intact"] and arch17_entry["manifests_verified"] == 17, (
                f"17/17 entry check failed: {arch17_entry}"
            )
            arch18_entry = None
            print(
                f"[wave6a]     PASS: 17/17 pre-Wave-6A manifests ({arch17_entry['total_files_verified']} locked files intact).",
                flush=True,
            )

        t_p2 = time.perf_counter()
        print("[wave6a] 1/6 Running Phase 2 (Gate #4, Chemical-to-Genetic Bridge, 20-Gene Audit, P1 Genetics)...", flush=True)
        summary, dark_audit = run_orthogonal_crispr_validation(
            out_dir=args.out_dir,
            seed=args.seed,
            save_outputs=save_locked,
        )
        p2_sec = round(time.perf_counter() - t_p2, 3)
        if locked_m18_exists:
            locked_sum_bytes = (args.out_dir / "orthogonal_crispr_validation_summary.json").read_bytes()
            locked_aud_bytes = (args.out_dir / "dark_proteome_orthogonal_audit.json").read_bytes()
            assert _canonical_json_bytes(summary) == locked_sum_bytes, (
                "Phase 2 orthogonal_crispr_validation_summary.json bitwise drift vs Manifest #18!"
            )
            assert _canonical_json_bytes(dark_audit) == locked_aud_bytes, (
                "Phase 2 dark_proteome_orthogonal_audit.json bitwise drift vs Manifest #18!"
            )
        hl = summary["headlines"]
        print(
            f"[wave6a]     DONE ({p2_sec}s) | Gate4 chr19={hl['gate4_chr19_gls_abs15_inflation']:.1f}x "
            f"(+{hl['gate4_gls_cis_leakage_pp']:.2f}pp) | Chronos Auto={hl['chronos_auto_essential_top1']*100:.1f}% | "
            f"Tiers={hl['n_tier1_all20']}/{hl['n_tier2_all20']}/{hl['n_tier3_all20']}/{hl['n_tier4_all20']} | "
            f"BCL2L1={hl['p1_bcl2l1_thyroid_mean']:+.2f} vs SYK={hl['p1_syk_thyroid_mean']:+.3f}",
            flush=True,
        )
        gc.collect()

        t_p3 = time.perf_counter()
        print("[wave6a] 2/6 Running Phase 3 (GRCh38 CRISPRi Oligos, Exon-Junction RT-qPCR, 96-Well Maps, Gate Engine)...", flush=True)
        bench_summary = build_bench_execution_kit(
            out_dir=args.out_dir,
            kit_dir=BENCH_KIT_DIR,
            dark_audit=dark_audit,
            seed=args.seed,
            save_outputs=save_locked,
        )
        p3_sec = round(time.perf_counter() - t_p3, 3)
        if locked_m18_exists:
            locked_bk = read_json(BENCH_KIT_DIR / "bench_execution_kit_summary.json")
            # Compare everything except files_written (populated only when save_outputs=True)
            for k in ("module", "seed", "zero_torch_verified", "assembly", "sgrna_kit", "rt_qpcr_kit", "plate_maps", "gate_engine_verification"):
                assert bench_summary[k] == locked_bk[k], (
                    f"Phase 3 bench_execution_kit_summary.json[{k}] bitwise drift vs Manifest #18!"
                )
        print(
            f"[wave6a]     DONE ({p3_sec}s) | sgRNAs={bench_summary['sgrna_kit']['n_oligos_total']} | "
            f"RT-qPCR={bench_summary['rt_qpcr_kit']['n_primer_pairs']} "
            f"({bench_summary['rt_qpcr_kit']['n_exon_junction_spanning']} jxn, {bench_summary['rt_qpcr_kit']['n_single_exon_dnase_flagged']} DNase) | "
            f"Gates={bench_summary['gate_engine_verification']['n_fixtures_passed']}/{bench_summary['gate_engine_verification']['n_fixtures_total']}",
            flush=True,
        )

        print("[wave6a] 3/6 Rendering / verifying RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md (0 file:// URLs)...", flush=True)
        md_text = render_wave6a_report_md(summary, dark_audit, bench_summary=bench_summary)
        assert "file://" not in md_text, "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md contains forbidden file:// URL!"
        md_path = ROOT / "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md"
        if save_locked:
            md_path.write_text(md_text, encoding="utf-8")
        else:
            assert md_path.read_text(encoding="utf-8") == md_text, (
                "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md bitwise drift vs Manifest #18!"
            )

        print("[wave6a] 4/6 Generating / verifying XML-valid Wave 6A publication SVG (fig11)...", flush=True)
        fig11_path = args.out_dir / "figures" / "fig11_orthogonal_crispr_and_bench_kit.svg"
        if locked_m18_exists and fig11_path.is_file():
            # Verify generated SVG is bit-for-bit identical in memory!
            tmp_svg_out = args.out_dir / "figures" / "_fig11_parity_check.svg"
            try:
                gen = generate_fig11_orthogonal_crispr_and_bench_kit(
                    summary, dark_audit, bench_summary, out_path=tmp_svg_out
                )
                locked_svg = _audit_locked_svg(fig11_path)
                assert gen["sha256"] == locked_svg["sha256"], (
                    f"fig11 SVG bitwise drift vs Manifest #18: {gen['sha256']} != {locked_svg['sha256']}"
                )
                fig11 = locked_svg
            finally:
                if tmp_svg_out.exists():
                    tmp_svg_out.unlink()
        else:
            fig11 = generate_fig11_orthogonal_crispr_and_bench_kit(
                summary, dark_audit, bench_summary, out_path=fig11_path
            )
        assert fig11["xml_valid"], f"Invalid SVG: {fig11}"
        print(f"[wave6a]     PASS: fig11 SVG ({fig11['bytes']} bytes, sha256={fig11['sha256'][:12]}).", flush=True)

        print("[wave6a] 5/6 Sealing / verifying Manifest #18 (18/18 SHA-256 archives bit-for-bit)...", flush=True)
        if args.seal_manifest18 or not EIGHTEENTH_MANIFEST.is_file():
            ensure_18th_manifest(force=True)
        arch18_exit = verify_all_18_archives(full_hash=True)
        assert arch18_exit["all_intact"] and arch18_exit["manifests_verified"] == 18, (
            f"18/18 exit verification failed: {arch18_exit}"
        )
        print(
            f"[wave6a]     PASS: 18/18 manifests ({arch18_exit['total_files_verified']} locked files bit-for-bit intact).",
            flush=True,
        )

    free_out = assert_disk_headroom("wave6a_offline_exit")
    elapsed_total = round(time.perf_counter() - t0, 3)
    mem_info = read_json(args.out_dir / "memory_wave6a_offline.json")
    peak_rss_gb = float(mem_info.get("peak_rss_gb", 0.0))
    peak_rss_mb = round(peak_rss_gb * 1024.0, 2)

    assert elapsed_total < 12.0, f"Wave 6A offline suite exceeded 12.0 s budget: {elapsed_total} s"
    assert peak_rss_gb > 0.0 and peak_rss_gb <= 2.0 and bool(mem_info.get("within_budget")), (
        f"Wave 6A offline suite exceeded 2.0 GB RSS budget: {peak_rss_gb} GB"
    )

    master_path = args.out_dir / "wave6a_master_summary.json"
    prev_master = read_json(master_path) if (locked_m18_exists and master_path.is_file()) else {}
    canon_elapsed = float(prev_master.get("elapsed_total_seconds", elapsed_total))
    canon_rss_mb = float(prev_master.get("peak_rss_mb", peak_rss_mb))

    master = {
        "module": "wave6a_offline_suite_master_summary",
        "version": "v5.1",
        "seed": int(args.seed),
        "elapsed_total_seconds": canon_elapsed,
        "phase2_seconds": float(prev_master.get("phase2_seconds", p2_sec)),
        "phase3_seconds": float(prev_master.get("phase3_seconds", p3_sec)),
        "peak_rss_mb": canon_rss_mb,
        "last_repro_elapsed_seconds": elapsed_total,
        "last_repro_peak_rss_mb": peak_rss_mb,
        "free_disk_entry_gib": round(free_in, 2),
        "free_disk_exit_gib": round(free_out, 2),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "bitwise_parity_verified": bool(locked_m18_exists),
        "archives_17_entry": {
            "manifests_verified": arch17_entry["manifests_verified"],
            "total_files_verified": arch17_entry["total_files_verified"],
            "all_intact": arch17_entry["all_intact"],
        },
        "archives_18_exit": {
            "manifests_verified": arch18_exit["manifests_verified"],
            "total_files_verified": arch18_exit["total_files_verified"],
            "all_intact": arch18_exit["all_intact"],
            "manifest18_sha256": hashlib.sha256(EIGHTEENTH_MANIFEST.read_bytes()).hexdigest(),
        },
        "fig11_svg": fig11,
        "headlines": hl,
    }
    save_json(master_path, master)

    assert "torch" not in sys.modules, "Wave 6A suite leaked torch!"
    assert "transformers" not in sys.modules, "Wave 6A suite leaked transformers!"
    print(
        f"[wave6a] 6/6 COMPLETE in {elapsed_total:.2f}s | peak_rss={peak_rss_mb:.1f} MB | "
        f"free_disk={free_out:.2f} GiB | 18/18 archives ({arch18_exit['total_files_verified']} files) INTACT | "
        f"zero_torch=True | bitwise_parity={locked_m18_exists}",
        flush=True,
    )


if __name__ == "__main__":
    main()
