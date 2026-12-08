"""Unified 14/14 through 25/25 Public Immutable SHA-256 Archive Manifest Verifier (Zero-GPU / Pure Stdlib).

Covers the public Neural MRI open-science arc without breaking any backward-compatible
14..24-archive verifiers:
  - 1..19 : v6.0.0 studies (v2.1 through Wave 6B search CoT & early-abort control)
  - 20    : Wave 11 8D-12D Hyperdimensional Geometry (archive_wave11_hyperdim.sha256)
  - 21    : Wave 11.1 Clean-Room 13-Step 12D Cycles (archive_wave11_1_cleanroom.sha256)
  - 22    : Wave 10 4D Pure-Pretraining Base Dark Geometry (archive_wave10_base_dark_geometry.sha256)
  - 23    : Wave 10.1 Pure-Pretraining Architectural Laws (archive_wave10_1_base_laws.sha256)
  - 24    : M4 Pro MLX Mixed {2, 3, 4}-Bit Quantized Benchmark Showcase (archive_mlx_gt_quant_m4pro.sha256)
  - 25    : M4 Pro Live-GeoKV vs. Static P5 Control Pilot (archive_live_geokv_pilot_m4pro.sha256)
"""

from __future__ import annotations

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WAVE3_OUT_DIR = ROOT / "artifacts" / "wave3_validation"
WAVE4_OUT_DIR = ROOT / "artifacts" / "wave4_discovery"
WAVE5_OUT_DIR = ROOT / "artifacts" / "wave5_publication"
WAVE6A_OUT_DIR = ROOT / "artifacts" / "wave6_bio_validation"
WAVE6B_OUT_DIR = ROOT / "artifacts" / "wave6_search_cot"
WAVE11_OUT_DIR = ROOT / "artifacts" / "wave11_hyperdim_8d_12d"
WAVE11_1_OUT_DIR = ROOT / "artifacts" / "wave11_1_cleanroom_12d_cycles"
WAVE10_OUT_DIR = ROOT / "artifacts" / "wave10_base_dark_geometry"
WAVE10_1_OUT_DIR = ROOT / "artifacts" / "wave10_1_base_architectural_laws"
MLX_GT_QUANT_OUT_DIR = ROOT / "artifacts" / "mlx_gt_quant_m4pro"
LIVE_GEOKV_PILOT_OUT_DIR = ROOT / "artifacts" / "live_geokv_pilot_m4pro"

FOURTEENTH_MANIFEST = WAVE3_OUT_DIR / "archive_wave2_and_wild.sha256"
FIFTEENTH_MANIFEST = WAVE3_OUT_DIR / "archive_wave3_and_wetlab.sha256"
SIXTEENTH_MANIFEST = WAVE4_OUT_DIR / "archive_wave4_discovery.sha256"
SEVENTEENTH_MANIFEST = WAVE5_OUT_DIR / "archive_wave5_publication.sha256"
EIGHTEENTH_MANIFEST = WAVE6A_OUT_DIR / "archive_wave6_bio_validation.sha256"
NINETEENTH_MANIFEST = WAVE6B_OUT_DIR / "archive_wave6_search_cot.sha256"
TWENTIETH_MANIFEST = WAVE11_OUT_DIR / "archive_wave11_hyperdim.sha256"
TWENTY_FIRST_MANIFEST = WAVE11_1_OUT_DIR / "archive_wave11_1_cleanroom.sha256"
TWENTY_SECOND_MANIFEST = WAVE10_OUT_DIR / "archive_wave10_base_dark_geometry.sha256"
TWENTY_THIRD_MANIFEST = WAVE10_1_OUT_DIR / "archive_wave10_1_base_laws.sha256"
TWENTY_FOURTH_MANIFEST = MLX_GT_QUANT_OUT_DIR / "archive_mlx_gt_quant_m4pro.sha256"
TWENTY_FIFTH_MANIFEST = LIVE_GEOKV_PILOT_OUT_DIR / "archive_live_geokv_pilot_m4pro.sha256"

ALL_14_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    "artifacts/primary_4b_v2_1/archive_before.sha256",
    "artifacts/primary_4b_v2_2_frozen/archive_v2_1.sha256",
    "artifacts/primary_4b_v2_3_final/archive_v2_2_frozen.sha256",
    "artifacts/telescope_4b/archive_v2_3_final.sha256",
    "artifacts/distill_4b/archive_telescope_4b.sha256",
    "artifacts/traj_distill_4b/archive_distill_4b.sha256",
    "artifacts/belief_kinematics/archive_traj_distill_4b.sha256",
    "artifacts/belief_kinematics_platonic_test/archive_belief_kinematics.sha256",
    "artifacts/synthesis_release/archive_platonic_test.sha256",
    "artifacts/system_atlas_v1_1/archive_system_atlas_v1.sha256",
    "artifacts/system_atlas_discovery_probe/archive_system_atlas_v1_1.sha256",
    "artifacts/wild_postmortem_atlas/archive_discovery_probe.sha256",
    "artifacts/cellgemma_mri/wave2/archive_cellgemma_wave1.sha256",
    "artifacts/wave3_validation/archive_wave2_and_wild.sha256",
)

ALL_15_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_14_ARCHIVE_MANIFESTS,
    "artifacts/wave3_validation/archive_wave3_and_wetlab.sha256",
)

ALL_16_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_15_ARCHIVE_MANIFESTS,
    "artifacts/wave4_discovery/archive_wave4_discovery.sha256",
)

ALL_17_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_16_ARCHIVE_MANIFESTS,
    "artifacts/wave5_publication/archive_wave5_publication.sha256",
)

ALL_18_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_17_ARCHIVE_MANIFESTS,
    "artifacts/wave6_bio_validation/archive_wave6_bio_validation.sha256",
)

ALL_19_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_18_ARCHIVE_MANIFESTS,
    "artifacts/wave6_search_cot/archive_wave6_search_cot.sha256",
)

ALL_20_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_19_ARCHIVE_MANIFESTS,
    "artifacts/wave11_hyperdim_8d_12d/archive_wave11_hyperdim.sha256",
)

ALL_21_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_20_ARCHIVE_MANIFESTS,
    "artifacts/wave11_1_cleanroom_12d_cycles/archive_wave11_1_cleanroom.sha256",
)

ALL_22_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_21_ARCHIVE_MANIFESTS,
    "artifacts/wave10_base_dark_geometry/archive_wave10_base_dark_geometry.sha256",
)

ALL_23_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_22_ARCHIVE_MANIFESTS,
    "artifacts/wave10_1_base_architectural_laws/archive_wave10_1_base_laws.sha256",
)

ALL_24_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_23_ARCHIVE_MANIFESTS,
    "artifacts/mlx_gt_quant_m4pro/archive_mlx_gt_quant_m4pro.sha256",
)

ALL_25_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    *ALL_24_ARCHIVE_MANIFESTS,
    "artifacts/live_geokv_pilot_m4pro/archive_live_geokv_pilot_m4pro.sha256",
)

MANIFEST_14_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wild_postmortem_atlas/fig_wild_postmortems.svg",
    "artifacts/wild_postmortem_atlas/memory_harvest_granite.json",
    "artifacts/wild_postmortem_atlas/memory_harvest_qwen.json",
    "artifacts/wild_postmortem_atlas/memory_wild_analysis.json",
    "artifacts/wild_postmortem_atlas/wild_analysis_summary.json",
    "artifacts/wild_postmortem_atlas/wild_corpus.jsonl",
    "artifacts/wild_postmortem_atlas/wild_corpus_audit.json",
    "artifacts/wild_postmortem_atlas/wild_cross_industry_twins.json",
    "artifacts/wild_postmortem_atlas/wild_harvest_summary.json",
    "artifacts/wild_postmortem_atlas/wild_mendeleev_holes.json",
    "artifacts/wild_postmortem_atlas/wild_remedy_audit.json",
    "artifacts/cellgemma_mri/wave2/bio_perturbation_atlas_64.json",
    "artifacts/cellgemma_mri/wave2/cellgemma_wave2_summary.json",
    "artifacts/cellgemma_mri/wave2/cross_kingdom_summary.json",
    "artifacts/cellgemma_mri/wave2/harvest_provenance.json",
    "artifacts/cellgemma_mri/wave2/live_gpnmb_mri_summary.json",
    "artifacts/cellgemma_mri/wave2/memory_cellgemma_wave2.json",
    "artifacts/cellgemma_mri/wave2/memory_harvest_wave2.json",
    "artifacts/cellgemma_mri/wave2/move2_harvest_meta.json",
    "artifacts/cellgemma_mri/wave2/move3_harvest_meta.json",
    "artifacts/cellgemma_mri/wave2/sanity_gate.json",
    "artifacts/cellgemma_mri/wave2/wave2_cell_contexts.json",
    "artifacts/cellgemma_mri/figures/fig3_live_gpnmb_therapeutic_window.svg",
    "artifacts/cellgemma_mri/figures/fig4_cross_kingdom_periodic_table.svg",
)

MANIFEST_15_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/cellgemma_mri/depmap_ablation/empirical_cell_profiles.json",
    "artifacts/cellgemma_mri/depmap_ablation/depmap_harvest_meta.json",
    "artifacts/cellgemma_mri/depmap_ablation/depmap_harvest_provenance.json",
    "artifacts/cellgemma_mri/depmap_ablation/memory_depmap_harvest.json",
    "artifacts/cellgemma_mri/depmap_ablation/depmap_ablation_summary.json",
    "artifacts/wave3_validation/closed_loop_tournament_summary.json",
    "artifacts/cellgemma_mri/figures/fig5_empirical_detexted_ablation.svg",
    "artifacts/wave3_validation/figures/fig6_closed_loop_counter_torque.svg",
    "artifacts/cellgemma_mri/wetlab_nomination/scrna_calibrated_profiles.json",
    "artifacts/cellgemma_mri/wetlab_nomination/wetlab_scrna_harvest_meta.json",
    "artifacts/cellgemma_mri/wetlab_nomination/wetlab_scrna_harvest_provenance.json",
    "artifacts/cellgemma_mri/wetlab_nomination/memory_wetlab_harvest.json",
    "artifacts/cellgemma_mri/wetlab_nomination/wetlab_nomination_summary.json",
)

MANIFEST_16_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wave4_discovery/cot_bivector_corpus.jsonl",
    "artifacts/wave4_discovery/cot_harvest_summary.json",
    "artifacts/wave4_discovery/bivector_reasoning_summary.json",
    "artifacts/wave4_discovery/bivector_plane_cards.json",
    "artifacts/wave4_discovery/cellgemma_42layer_circuits_meta.json",
    "artifacts/wave4_discovery/dark_proteome_harvest_meta.json",
    "artifacts/wave4_discovery/dark_proteome_harvest_provenance.json",
    "artifacts/wave4_discovery/cellgemma_ple_dark_atlas_summary.json",
    "artifacts/wave4_discovery/dark_proteome_encyclopedia.json",
    "artifacts/wave4_discovery/wild_v2/wild_corpus_v2.jsonl",
    "artifacts/wave4_discovery/wild_v2/wild_corpus_v2_audit.json",
    "artifacts/wave4_discovery/wild_v2/wild_v2_harvest_summary.json",
    "artifacts/wave4_discovery/periodic_table_expansion_summary.json",
    "artifacts/wave4_discovery/figures/fig7_bivector_reasoning.svg",
    "artifacts/wave4_discovery/figures/fig8_cellgemma_42layer_and_dark_genes.svg",
    "artifacts/wave4_discovery/figures/fig9_multiset_elements_09_12.svg",
)

MANIFEST_17_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wave5_publication/ode_primacy_recency_triad.json",
    "artifacts/wave5_publication/wild_cot_rollouts.jsonl",
    "artifacts/wave5_publication/wild_cot_harvest_summary.json",
    "artifacts/wave5_publication/wild_cot_bivectors_summary.json",
    "artifacts/wave5_publication/dark_proteome_v2_summary.json",
    "artifacts/wave5_publication/dark_proteome_encyclopedia_v2.json",
    "artifacts/wave5_publication/wetlab_assay_protocols.md",
    "artifacts/wave5_publication/figures/fig10_wild_cot_triad_and_dark_v2.svg",
)

MANIFEST_18_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wave6_bio_validation/orthogonal_fetch_provenance.json",
    "artifacts/wave6_bio_validation/wetlab_grch38_sequences.json",
    "artifacts/wave6_bio_validation/orthogonal_crispr_validation_summary.json",
    "artifacts/wave6_bio_validation/dark_proteome_orthogonal_audit.json",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocol2_crispri_sgrna_oligos.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocols_1_2_rt_qpcr_primers.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocol1_gpnmb_flow_96well_map.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocol2a_seahorse_xfe96_map.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocol2b_lysotracker_96well_map.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/bench_execution_kit_summary.json",
    "artifacts/wave6_bio_validation/figures/fig11_orthogonal_crispr_and_bench_kit.svg",
    "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md",
)

MANIFEST_19_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wave6_search_cot/search_cot_rollouts.jsonl",
    "artifacts/wave6_search_cot/search_cot_pools.json",
    "artifacts/wave6_search_cot/search_cot_harvest_summary.json",
    "artifacts/wave6_search_cot/search_cot_control_summary.json",
    "artifacts/wave6_search_cot/figures/fig12_within_model_search_and_abort_control.svg",
    "RESULTS_WAVE6B_SEARCH_COT_CONTROL.md",
)

MANIFEST_20_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wave11_hyperdim_8d_12d/stageA_harvest_provenance.json",
    "artifacts/wave11_hyperdim_8d_12d/two_tier_hyperdim_ledger.json",
    "artifacts/wave11_hyperdim_8d_12d/xenocards_8d_12d.json",
    "artifacts/wave11_hyperdim_8d_12d/wave11_suite_summary.json",
    "artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotA_epistasis_hypercubes.svg",
    "artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotB_octonionic_associator_tiers.svg",
    "artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotC_12d_wilson_3cycles_xenocards.svg",
    "RESULTS_WAVE11_HYPERDIM_8D_12D.md",
)

MANIFEST_21_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wave11_1_cleanroom_12d_cycles/stageA_provenance.json",
    "artifacts/wave11_1_cleanroom_12d_cycles/two_tier_cleanroom_ledger.json",
    "artifacts/wave11_1_cleanroom_12d_cycles/xenocards_wave11_1.json",
    "artifacts/wave11_1_cleanroom_12d_cycles/wave11_1_summary.json",
    "artifacts/wave11_1_cleanroom_12d_cycles/figures/fig_wave11_1_cleanroom_12d_cycles.svg",
    "RESULTS_WAVE11_1_CLEANROOM_12D.md",
)

MANIFEST_22_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wave10_base_dark_geometry/stageA_provenance.json",
    "artifacts/wave10_base_dark_geometry/pillar1_corpus_960.jsonl",
    "artifacts/wave10_base_dark_geometry/pillar1_parkinsons_80.jsonl",
    "artifacts/wave10_base_dark_geometry/pillar3_proteins_meta.json",
    "artifacts/wave10_base_dark_geometry/two_tier_wave10_ledger.json",
    "artifacts/wave10_base_dark_geometry/xenocards_wave10.json",
    "artifacts/wave10_base_dark_geometry/wave10_summary.json",
    "artifacts/wave10_base_dark_geometry/figures/fig_wave10_base_dark_geometry.svg",
    "RESULTS_WAVE10_BASE_DARK_GEOMETRY.md",
)

MANIFEST_23_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/wave10_1_base_architectural_laws/two_tier_wave10_1_ledger.json",
    "artifacts/wave10_1_base_architectural_laws/wave10_1_summary.json",
    "artifacts/wave10_1_base_architectural_laws/figures/fig_wave10_1_base_architectural_laws.svg",
    "RESULTS_WAVE10_1_BASE_ARCHITECTURAL_LAWS.md",
)

MANIFEST_24_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/mlx_gt_quant_m4pro/m4pro_gt_quant_benchmark.json",
    "artifacts/mlx_gt_quant_m4pro/figures/fig_m4pro_mlx_gt_quant.svg",
    "RESULTS_MLX_GT_QUANT_M4PRO.md",
)

MANIFEST_25_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/live_geokv_pilot_m4pro/gate_s0_summary.json",
    "artifacts/live_geokv_pilot_m4pro/pilot_summary.json",
    "artifacts/live_geokv_pilot_m4pro/figures/fig_live_geokv_pilot_m4pro.svg",
    "RESULTS_LIVE_GEOKV_PILOT_M4PRO.md",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_manifest(
    locked_files: tuple[str, ...],
    default_rel: str,
    root: Path = ROOT,
    manifest_path: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    mp = manifest_path or (root / default_rel)
    if force or not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for rel in locked_files:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing file for manifest {mp.name}: {fp}")
            lines.append(f"{sha256_file(fp)}  {rel}")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def ensure_14th_manifest(root: Path = ROOT, manifest_path: Path | None = None) -> Path:
    return _write_manifest(MANIFEST_14_LOCKED_FILES, "artifacts/wave3_validation/archive_wave2_and_wild.sha256", root, manifest_path)


def ensure_15th_manifest(root: Path = ROOT, manifest_path: Path | None = None) -> Path:
    return _write_manifest(MANIFEST_15_LOCKED_FILES, "artifacts/wave3_validation/archive_wave3_and_wetlab.sha256", root, manifest_path)


def ensure_16th_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_16_LOCKED_FILES, "artifacts/wave4_discovery/archive_wave4_discovery.sha256", root, manifest_path, force=force)


def ensure_17th_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_17_LOCKED_FILES, "artifacts/wave5_publication/archive_wave5_publication.sha256", root, manifest_path, force=force)


def ensure_18th_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_18_LOCKED_FILES, "artifacts/wave6_bio_validation/archive_wave6_bio_validation.sha256", root, manifest_path, force=force)


def ensure_19th_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_19_LOCKED_FILES, "artifacts/wave6_search_cot/archive_wave6_search_cot.sha256", root, manifest_path, force=force)


def ensure_20th_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_20_LOCKED_FILES, "artifacts/wave11_hyperdim_8d_12d/archive_wave11_hyperdim.sha256", root, manifest_path, force=force)


def ensure_21st_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_21_LOCKED_FILES, "artifacts/wave11_1_cleanroom_12d_cycles/archive_wave11_1_cleanroom.sha256", root, manifest_path, force=force)


def ensure_22nd_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_22_LOCKED_FILES, "artifacts/wave10_base_dark_geometry/archive_wave10_base_dark_geometry.sha256", root, manifest_path, force=force)


def ensure_23rd_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_23_LOCKED_FILES, "artifacts/wave10_1_base_architectural_laws/archive_wave10_1_base_laws.sha256", root, manifest_path, force=force)


def ensure_24th_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_24_LOCKED_FILES, "artifacts/mlx_gt_quant_m4pro/archive_mlx_gt_quant_m4pro.sha256", root, manifest_path, force=force)


def ensure_25th_manifest(root: Path = ROOT, manifest_path: Path | None = None, *, force: bool = False) -> Path:
    return _write_manifest(MANIFEST_25_LOCKED_FILES, "artifacts/live_geokv_pilot_m4pro/archive_live_geokv_pilot_m4pro.sha256", root, manifest_path, force=force)


def _resolve_git_common_root(root: Path) -> Path | None:
    """When executing inside a git worktree, locate the common repository root for gitignored v1-v2.3 caches."""
    try:
        raw = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None
    if not raw:
        return None
    cdir = Path(raw)
    if not cdir.is_absolute():
        cdir = (root / cdir).resolve()
    parent = cdir.parent
    return parent if parent.is_dir() and parent.resolve() != root.resolve() else None


def _verify_manifests(
    manifests: tuple[str, ...],
    root: Path = ROOT,
    *,
    full_hash: bool = True,
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    total_files = 0
    errors: list[str] = []
    entries: list[tuple[str, str, str, Path]] = []
    fallback_root = _resolve_git_common_root(root)

    for rel_m in manifests:
        mp = root / rel_m
        if not mp.is_file() and fallback_root is not None:
            cand_m = fallback_root / rel_m
            if cand_m.is_file():
                mp = cand_m
        if not mp.is_file():
            errors.append(f"Missing manifest: {rel_m}")
            counts[rel_m] = 0
            continue
        counts[rel_m] = 0
        for raw_line in mp.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                errors.append(f"Malformed line in {rel_m}: {line}")
                continue
            expected_hex, rel_file = parts[0].strip(), parts[1].strip()
            fp = root / rel_file
            if not fp.is_file() and fallback_root is not None:
                cand_f = fallback_root / rel_file
                if cand_f.is_file():
                    fp = cand_f
            if not fp.is_file():
                errors.append(f"Missing archived file ({rel_m}): {rel_file}")
                continue
            entries.append((rel_m, expected_hex, rel_file, fp))

    if full_hash and entries:
        uniq_fps = sorted({e[3] for e in entries})
        with ThreadPoolExecutor(max_workers=6) as ex:
            hashes = dict(zip(uniq_fps, ex.map(sha256_file, uniq_fps)))
        for rel_m, expected_hex, rel_file, fp in entries:
            actual_hex = hashes[fp]
            if actual_hex != expected_hex:
                errors.append(
                    f"SHA-256 mismatch ({rel_m}) for {rel_file}: {actual_hex} != {expected_hex}"
                )
                continue
            counts[rel_m] += 1
            total_files += 1
    else:
        for rel_m, _, _, _ in entries:
            counts[rel_m] += 1
            total_files += 1

    manifests_ok = len([k for k, v in counts.items() if v > 0])
    all_intact = len(errors) == 0 and manifests_ok == len(manifests)
    return {
        "manifests_verified": manifests_ok,
        "manifests_total": len(manifests),
        "files_verified": total_files,
        "total_files_verified": total_files,
        "full_hash_checked": bool(full_hash),
        "all_intact": all_intact,
        "per_manifest": counts,
        "errors": errors,
    }


def verify_all_14_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_14_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_15_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_15_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_16_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_16_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_17_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_17_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_18_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_18_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_19_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_19_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_20_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_20_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_21_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_21_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_22_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_22_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_23_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_23_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_24_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_24_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_25_archives(root: Path = ROOT, *, full_hash: bool = True) -> dict[str, Any]:
    return _verify_manifests(ALL_25_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


__all__ = [
    "ALL_14_ARCHIVE_MANIFESTS",
    "ALL_15_ARCHIVE_MANIFESTS",
    "ALL_16_ARCHIVE_MANIFESTS",
    "ALL_17_ARCHIVE_MANIFESTS",
    "ALL_18_ARCHIVE_MANIFESTS",
    "ALL_19_ARCHIVE_MANIFESTS",
    "ALL_20_ARCHIVE_MANIFESTS",
    "ALL_21_ARCHIVE_MANIFESTS",
    "ALL_22_ARCHIVE_MANIFESTS",
    "ALL_23_ARCHIVE_MANIFESTS",
    "ALL_24_ARCHIVE_MANIFESTS",
    "ALL_25_ARCHIVE_MANIFESTS",
    "EIGHTEENTH_MANIFEST",
    "FIFTEENTH_MANIFEST",
    "FOURTEENTH_MANIFEST",
    "LIVE_GEOKV_PILOT_OUT_DIR",
    "MANIFEST_14_LOCKED_FILES",
    "MANIFEST_15_LOCKED_FILES",
    "MANIFEST_16_LOCKED_FILES",
    "MANIFEST_17_LOCKED_FILES",
    "MANIFEST_18_LOCKED_FILES",
    "MANIFEST_19_LOCKED_FILES",
    "MANIFEST_20_LOCKED_FILES",
    "MANIFEST_21_LOCKED_FILES",
    "MANIFEST_22_LOCKED_FILES",
    "MANIFEST_23_LOCKED_FILES",
    "MANIFEST_24_LOCKED_FILES",
    "MANIFEST_25_LOCKED_FILES",
    "MLX_GT_QUANT_OUT_DIR",
    "NINETEENTH_MANIFEST",
    "SEVENTEENTH_MANIFEST",
    "SIXTEENTH_MANIFEST",
    "TWENTIETH_MANIFEST",
    "TWENTY_FIRST_MANIFEST",
    "TWENTY_SECOND_MANIFEST",
    "TWENTY_THIRD_MANIFEST",
    "TWENTY_FOURTH_MANIFEST",
    "TWENTY_FIFTH_MANIFEST",
    "WAVE3_OUT_DIR",
    "WAVE4_OUT_DIR",
    "WAVE5_OUT_DIR",
    "WAVE6A_OUT_DIR",
    "WAVE6B_OUT_DIR",
    "WAVE10_OUT_DIR",
    "WAVE10_1_OUT_DIR",
    "WAVE11_OUT_DIR",
    "WAVE11_1_OUT_DIR",
    "ensure_14th_manifest",
    "ensure_15th_manifest",
    "ensure_16th_manifest",
    "ensure_17th_manifest",
    "ensure_18th_manifest",
    "ensure_19th_manifest",
    "ensure_20th_manifest",
    "ensure_21st_manifest",
    "ensure_22nd_manifest",
    "ensure_23rd_manifest",
    "ensure_24th_manifest",
    "ensure_25th_manifest",
    "sha256_file",
    "verify_all_14_archives",
    "verify_all_15_archives",
    "verify_all_16_archives",
    "verify_all_17_archives",
    "verify_all_18_archives",
    "verify_all_19_archives",
    "verify_all_20_archives",
    "verify_all_21_archives",
    "verify_all_22_archives",
    "verify_all_23_archives",
    "verify_all_24_archives",
    "verify_all_25_archives",
]
