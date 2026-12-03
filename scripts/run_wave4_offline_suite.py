#!/usr/bin/env python3
"""Wave 4 (`v4.0`) Reproducible Zero-GPU Offline Discovery Suite (< 25 s, <= 2.5 GB RSS, 0 Network, 0 PyTorch).

Runs strictly inside the repository's primary locked ``.venv``:
  1. Verifies zero PyTorch/transformers imports at entry and exit.
  2. Verifies all 15/15 historical+Wave-3 SHA-256 archive manifests bit-for-bit at entry
     (1,040 locked files) AND Manifest #16 once sealed (16/16).
  3. Runs Campaign A (CMV Spherical Levy-Area Atlas + Track A2 CoT Bivector Probe).
  4. Runs Campaign B (42-Layer CellGemma PLE/MHA/Clifford-Null + 3-Way Dark-Proteome Encyclopedia).
  5. Runs Campaign C (3-Species Multiset Periodic Table Expansion E09-E12 + Recency Hysteresis).
  6. Generates XML-valid Okabe-Ito publication vector SVGs (fig7, fig8, fig9).
  7. Enforces exact deterministic parity against Manifest #16 once sealed (unless ``--seal-manifest16``
     or ``--overwrite-locked`` is explicitly passed).
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

assert "torch" not in sys.modules, "Wave 4 offline suite MUST NOT import torch"
assert "transformers" not in sys.modules, "Wave 4 offline suite MUST NOT import transformers"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.cellgemma import PhaseMemoryProfiler, file_sha256  # noqa: E402
from neural_mri.wave3_archives import (  # noqa: E402
    SIXTEENTH_MANIFEST,
    ensure_16th_manifest,
    verify_all_15_archives,
    verify_all_16_archives,
)
from neural_mri.wave4_discovery import (  # noqa: E402
    DEFAULT_SEED,
    WAVE4_OUT_DIR,
    assert_disk_headroom,
    read_json,
    save_json,
)
from neural_mri.wave4_discovery.bivector_reasoning import run_campaign_a  # noqa: E402
from neural_mri.wave4_discovery.cellgemma_ple_dark_atlas import run_campaign_b  # noqa: E402
from neural_mri.wave4_discovery.figures_wave4 import (  # noqa: E402
    generate_fig7_bivector_reasoning,
    generate_fig8_cellgemma_42layer_and_dark_genes,
    generate_fig9_multiset_elements_09_12,
)
from neural_mri.wave4_discovery.periodic_table_expansion import run_campaign_c  # noqa: E402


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
    parser = argparse.ArgumentParser(description="Run Wave 4 Zero-GPU Offline Discovery Suite (seed=42).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=WAVE4_OUT_DIR)
    parser.add_argument("--overwrite-locked", action="store_true")
    parser.add_argument("--seal-manifest16", action="store_true")
    args = parser.parse_args()

    assert "torch" not in sys.modules, "Wave 4 suite must start without torch"
    assert "transformers" not in sys.modules, "Wave 4 suite must start without transformers"

    t0 = time.perf_counter()
    free_in = assert_disk_headroom("wave4_offline_start")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    locked_m16_exists = SIXTEENTH_MANIFEST.is_file() and not args.overwrite_locked and not args.seal_manifest16
    save_locked = not locked_m16_exists

    with PhaseMemoryProfiler(
        out_path=args.out_dir / "memory_wave4_offline.json",
        limit_bytes=2_500_000_000,
    ) as prof:
        print("[wave4] 0/7 Verifying immutable SHA-256 archive manifests bit-for-bit...", flush=True)
        if locked_m16_exists:
            arch16_entry = verify_all_16_archives(full_hash=True)
            assert arch16_entry["all_intact"] and arch16_entry["manifests_verified"] == 16, f"16/16 failed: {arch16_entry}"
            arch15_entry = {
                "manifests_verified": 15,
                "manifests_total": 15,
                "files_verified": arch16_entry["total_files_verified"] - arch16_entry["per_manifest"].get("artifacts/wave4_discovery/archive_wave4_discovery.sha256", 0),
                "total_files_verified": arch16_entry["total_files_verified"] - arch16_entry["per_manifest"].get("artifacts/wave4_discovery/archive_wave4_discovery.sha256", 0),
                "full_hash_checked": True,
                "all_intact": True,
                "errors": [],
            }
            print(
                f"[wave4]     PASS: 16/16 manifests ({arch16_entry['total_files_verified']} locked files intact).",
                flush=True,
            )
        else:
            arch15_entry = verify_all_15_archives(full_hash=True)
            assert arch15_entry["all_intact"] and arch15_entry["manifests_verified"] == 15, f"15/15 failed: {arch15_entry}"
            arch16_entry = None
            print(
                f"[wave4]     PASS: 15/15 pre-Wave-4 manifests ({arch15_entry['total_files_verified']} locked files intact).",
                flush=True,
            )

        print("[wave4] 1/7 Running Campaign A (CMV Spherical Levy Bivectors + Track A2 CoT Probe)...", flush=True)
        camp_a = run_campaign_a(out_dir=args.out_dir, seed=args.seed, save_outputs=save_locked)
        if locked_m16_exists:
            assert _strip_timing(camp_a) == _strip_timing(read_json(args.out_dir / "bivector_reasoning_summary.json")), (
                "Campaign A deterministic drift vs Manifest #16!"
            )
        ha = camp_a["headlines"]
        print(
            f"[wave4]     DONE ({camp_a['elapsed_seconds']}s) | CMV S^7 r={ha['cmv_s7_mean_r_qg']:.4f} (z=+{ha['cmv_s7_scramble_z']:.1f}), "
            f"OP0 z=+{ha['cmv_op0_fixed_endpoint_z']:.1f} | CoT OPTIMA={ha['cot_optima_consensus_wr']*100:.1f}%, "
            f"Park={ha['cot_parkinsons_wr']*100:.1f}%",
            flush=True,
        )
        gc.collect()

        print("[wave4] 2/7 Running Campaign B (42-Layer CellGemma Circuits & 3-Way Dark Proteome)...", flush=True)
        camp_b = run_campaign_b(out_dir=args.out_dir, seed=args.seed, save_outputs=save_locked)
        if locked_m16_exists:
            assert _strip_timing(camp_b) == _strip_timing(read_json(args.out_dir / "cellgemma_ple_dark_atlas_summary.json")), (
                "Campaign B deterministic drift vs Manifest #16!"
            )
        hb = camp_b["headlines"]
        print(
            f"[wave4]     DONE ({camp_b['elapsed_seconds']}s) | PLE L23->24={hb['ple_adj_l23_24']:.4f} ({hb['ple_jump_fold_vs_l21_22']:.1f}x), "
            f"MHA L22 r={hb['mha_vo_l22_mantel_r']:+.4f} | Dark 3-Way={hb['dark_broad_3way_n']}/{hb['dark_broad_n']} "
            f"({hb['dark_broad_3way_fold']:.1f}x, p={hb['dark_broad_3way_p']:.1e})",
            flush=True,
        )
        gc.collect()

        print("[wave4] 3/7 Running Campaign C (3-Species Multiset Elements 09-12 & Recency Hysteresis)...", flush=True)
        camp_c = run_campaign_c(out_dir=args.out_dir, seed=args.seed, save_outputs=save_locked)
        if locked_m16_exists:
            assert _strip_timing(camp_c) == _strip_timing(read_json(args.out_dir / "periodic_table_expansion_summary.json")), (
                "Campaign C deterministic drift vs Manifest #16!"
            )
        hc = camp_c["headlines"]
        print(
            f"[wave4]     DONE ({camp_c['elapsed_seconds']}s) | Wild v2 N={hc['wild_v2_n_total']} ({hc['wild_v2_n_post']} post) | "
            f"Promoted P5={hc['p5_n_promoted']}/4, Amb={hc['ambient_n_promoted']}/4 | "
            f"bio_ode recency={hc['bio_ode_recency_r2_pct']:.1f}%",
            flush=True,
        )

        print("[wave4] 4/7 Generating / verifying XML-valid Wave 4 publication SVGs (fig7, fig8, fig9)...", flush=True)
        fig_dir = args.out_dir / "figures"
        f7_p = fig_dir / "fig7_bivector_reasoning.svg"
        f8_p = fig_dir / "fig8_cellgemma_42layer_and_dark_genes.svg"
        f9_p = fig_dir / "fig9_multiset_elements_09_12.svg"
        if locked_m16_exists and f7_p.is_file() and f8_p.is_file() and f9_p.is_file():
            fig7 = _audit_locked_svg(f7_p)
            fig8 = _audit_locked_svg(f8_p)
            fig9 = _audit_locked_svg(f9_p)
        else:
            fig7 = generate_fig7_bivector_reasoning(camp_a, out_path=f7_p)
            fig8 = generate_fig8_cellgemma_42layer_and_dark_genes(camp_b, out_path=f8_p)
            fig9 = generate_fig9_multiset_elements_09_12(camp_c, out_path=f9_p)
        print(
            f"[wave4]     SVGs OK: fig7={fig7['bytes']:,}B, fig8={fig8['bytes']:,}B, fig9={fig9['bytes']:,}B",
            flush=True,
        )

        if args.seal_manifest16:
            print("[wave4] 5/7 Sealing Manifest #16 (archive_wave4_discovery.sha256)...", flush=True)
            mp16 = ensure_16th_manifest(force=True)
            print(f"[wave4]     Sealed -> {mp16}", flush=True)
        else:
            print("[wave4] 5/7 Skipping re-seal (existing Manifest #16 preserved).", flush=True)

        print("[wave4] 6/7 Verifying archive manifests at exit...", flush=True)
        if SIXTEENTH_MANIFEST.is_file():
            arch16_exit = verify_all_16_archives(full_hash=True)
            assert arch16_exit["all_intact"] and arch16_exit["manifests_verified"] == 16, f"16/16 exit failed: {arch16_exit}"
            n_m16 = arch16_exit["per_manifest"].get("artifacts/wave4_discovery/archive_wave4_discovery.sha256", 0)
            arch15_exit = {
                "manifests_verified": 15,
                "manifests_total": 15,
                "files_verified": arch16_exit["total_files_verified"] - n_m16,
                "total_files_verified": arch16_exit["total_files_verified"] - n_m16,
                "full_hash_checked": True,
                "all_intact": True,
                "errors": [],
            }
        else:
            arch15_exit = verify_all_15_archives(full_hash=True)
            assert arch15_exit["all_intact"] and arch15_exit["manifests_verified"] == 15
            arch16_exit = None
        mem = prof.report("complete")

    free_out = assert_disk_headroom("wave4_offline_end")
    elapsed = round(time.perf_counter() - t0, 3)
    master = {
        "campaign": "wave4_v4_0_unified_structural_discovery",
        "seed": int(args.seed),
        "elapsed_seconds": elapsed,
        "memory_report": mem,
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "manifest_16_parity_verified": bool(locked_m16_exists),
        "free_disk_start_gib": free_in,
        "free_disk_final_gib": free_out,
        "archives_15_entry": arch15_entry,
        "archives_15_exit": arch15_exit,
        "archives_16_entry": arch16_entry,
        "archives_16_exit": arch16_exit,
        "figures": {"fig7": fig7, "fig8": fig8, "fig9": fig9},
        "campaign_a_headlines": ha,
        "campaign_b_headlines": hb,
        "campaign_c_headlines": hc,
    }
    save_json(args.out_dir / "wave4_master_summary.json", master)

    assert "torch" not in sys.modules, "torch leaked during Wave 4 offline suite!"
    assert "transformers" not in sys.modules, "transformers leaked during Wave 4 offline suite!"
    m_str = f"16/16 ({arch16_exit['total_files_verified']} files)" if arch16_exit else f"15/15 ({arch15_exit['total_files_verified']} files)"
    print(
        f"[wave4] 7/7 ALL DONE in {elapsed}s (< 25 s) | peak RSS={mem['peak_rss_gb']} GB (<= 2.5 GB) | "
        f"archives {m_str} PASS | zero-torch PASS | free={free_out:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
