"""Unified 14/14 through 19/19 Immutable SHA-256 Archive Manifest Verifier (Zero-GPU / Pure Stdlib).

Covers the entire Neural MRI research arc without breaking any backward-compatible
9/10/11/12/14/15/16/17/18-archive verifiers:
  - 1..9  : Historical studies (v2.1 through synthesis_release)
  - 10    : system_atlas v1 (archive_system_atlas_v1.sha256)
  - 11    : system_atlas v1.1 (archive_system_atlas_v1_1.sha256)
  - 12    : system_atlas_discovery_probe (archive_discovery_probe.sha256)
  - 13    : cellgemma_mri Wave 1 (archive_cellgemma_wave1.sha256)
  - 14    : wild_postmortem_atlas + patched cellgemma_mri Wave 2 (archive_wave2_and_wild.sha256)
  - 15    : Wave 3 (depmap_ablation, closed_loop_sim, fig5, fig6) + Track A wetlab_nomination
            (archive_wave3_and_wetlab.sha256)
  - 16    : Wave 4 Unified Three-Campaign Structural Discovery Release
            (archive_wave4_discovery.sha256)
  - 17    : Wave 5 Publication Hardening, Wild Free-Form CoT Rollouts,
            16-Pathway Dark-Proteome v2 & Wet-Lab Protocols
            (archive_wave5_publication.sha256)
  - 18    : Wave 6A Orthogonal Human Genetic, Transcriptomic & Subcellular Validation
            + Turnkey GRCh38 Wet-Lab Reagent & Automated Gate Kit
            (archive_wave6_bio_validation.sha256)
  - 19    : Wave 6B 100% Within-Model Search/Backtracking CoT Topology, Conditional-Null
            Gate #5 & Causal Online Prefix Early-Abort Compute Control
            (archive_wave6_search_cot.sha256)
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WAVE3_OUT_DIR = ROOT / "artifacts" / "wave3_validation"
WAVE4_OUT_DIR = ROOT / "artifacts" / "wave4_discovery"
WAVE5_OUT_DIR = ROOT / "artifacts" / "wave5_publication"
WAVE6A_OUT_DIR = ROOT / "artifacts" / "wave6_bio_validation"
WAVE6B_OUT_DIR = ROOT / "artifacts" / "wave6_search_cot"
FOURTEENTH_MANIFEST = WAVE3_OUT_DIR / "archive_wave2_and_wild.sha256"
FIFTEENTH_MANIFEST = WAVE3_OUT_DIR / "archive_wave3_and_wetlab.sha256"
SIXTEENTH_MANIFEST = WAVE4_OUT_DIR / "archive_wave4_discovery.sha256"
SEVENTEENTH_MANIFEST = WAVE5_OUT_DIR / "archive_wave5_publication.sha256"
EIGHTEENTH_MANIFEST = WAVE6A_OUT_DIR / "archive_wave6_bio_validation.sha256"
NINETEENTH_MANIFEST = WAVE6B_OUT_DIR / "archive_wave6_search_cot.sha256"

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

MANIFEST_14_LOCKED_FILES: tuple[str, ...] = (
    # Tracked Wild Postmortem Atlas JSON/JSONL/SVG outputs (11 files)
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
    # Patched CellGemma Wave 2 tracked JSON & SVG outputs (13 files)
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
    # Tracked Wave 3 DepMap/GEO/HPA Empirical De-Texted Ablation JSONs (5 files)
    "artifacts/cellgemma_mri/depmap_ablation/empirical_cell_profiles.json",
    "artifacts/cellgemma_mri/depmap_ablation/depmap_harvest_meta.json",
    "artifacts/cellgemma_mri/depmap_ablation/depmap_harvest_provenance.json",
    "artifacts/cellgemma_mri/depmap_ablation/memory_depmap_harvest.json",
    "artifacts/cellgemma_mri/depmap_ablation/depmap_ablation_summary.json",
    # Tracked Wave 3 Closed-Loop Counter-Torque & Publication SVGs (3 files)
    "artifacts/wave3_validation/closed_loop_tournament_summary.json",
    "artifacts/cellgemma_mri/figures/fig5_empirical_detexted_ablation.svg",
    "artifacts/wave3_validation/figures/fig6_closed_loop_counter_torque.svg",
    # Tracked Track A scRNA-Calibrated Wet-Lab Nomination JSONs (5 files)
    "artifacts/cellgemma_mri/wetlab_nomination/scrna_calibrated_profiles.json",
    "artifacts/cellgemma_mri/wetlab_nomination/wetlab_scrna_harvest_meta.json",
    "artifacts/cellgemma_mri/wetlab_nomination/wetlab_scrna_harvest_provenance.json",
    "artifacts/cellgemma_mri/wetlab_nomination/memory_wetlab_harvest.json",
    "artifacts/cellgemma_mri/wetlab_nomination/wetlab_nomination_summary.json",
)

MANIFEST_16_LOCKED_FILES: tuple[str, ...] = (
    # Campaign A: CMV Spherical Levy-Area Atlas + Multi-Step CoT Bivector Probe
    "artifacts/wave4_discovery/cot_bivector_corpus.jsonl",
    "artifacts/wave4_discovery/cot_harvest_summary.json",
    "artifacts/wave4_discovery/bivector_reasoning_summary.json",
    "artifacts/wave4_discovery/bivector_plane_cards.json",
    # Campaign B: 42-Layer CellGemma Circuit Phase Diagram & 3-Way Dark-Proteome Encyclopedia
    "artifacts/wave4_discovery/cellgemma_42layer_circuits_meta.json",
    "artifacts/wave4_discovery/dark_proteome_harvest_meta.json",
    "artifacts/wave4_discovery/dark_proteome_harvest_provenance.json",
    "artifacts/wave4_discovery/cellgemma_ple_dark_atlas_summary.json",
    "artifacts/wave4_discovery/dark_proteome_encyclopedia.json",
    # Campaign C: Expanded Wild Corpus v2, 3-Species Multiset Elements 09-12 & Recency Hysteresis
    "artifacts/wave4_discovery/wild_v2/wild_corpus_v2.jsonl",
    "artifacts/wave4_discovery/wild_v2/wild_corpus_v2_audit.json",
    "artifacts/wave4_discovery/wild_v2/wild_v2_harvest_summary.json",
    "artifacts/wave4_discovery/periodic_table_expansion_summary.json",
    # Wave 4 Publication Vector Figures (3 SVGs)
    "artifacts/wave4_discovery/figures/fig7_bivector_reasoning.svg",
    "artifacts/wave4_discovery/figures/fig8_cellgemma_42layer_and_dark_genes.svg",
    "artifacts/wave4_discovery/figures/fig9_multiset_elements_09_12.svg",
)

MANIFEST_17_LOCKED_FILES: tuple[str, ...] = (
    # Phase 1B: Signed ODE Order-Asymmetry Triad (Recency vs. Hysteresis vs. Cliff Primacy)
    "artifacts/wave5_publication/ode_primacy_recency_triad.json",
    # Phase 2: Authentic Wild Free-Form CoT Rollout Benchmark & Adversarial TF-IDF Audit
    "artifacts/wave5_publication/wild_cot_rollouts.jsonl",
    "artifacts/wave5_publication/wild_cot_harvest_summary.json",
    "artifacts/wave5_publication/wild_cot_bivectors_summary.json",
    # Phase 3: 16-Pathway Split Dark-Proteome Encyclopedia v2 & Bench-Ready Wet-Lab Protocols
    "artifacts/wave5_publication/dark_proteome_v2_summary.json",
    "artifacts/wave5_publication/dark_proteome_encyclopedia_v2.json",
    "artifacts/wave5_publication/wetlab_assay_protocols.md",
    # Phase 4: Wave 5 Publication Vector Figure (fig10 SVG)
    "artifacts/wave5_publication/figures/fig10_wild_cot_triad_and_dark_v2.svg",
)

MANIFEST_18_LOCKED_FILES: tuple[str, ...] = (
    # Phase 1: Orthogonal Human Functional Genomics Fetch Provenance & Ensembl GRCh38 Sequences
    "artifacts/wave6_bio_validation/orthogonal_fetch_provenance.json",
    "artifacts/wave6_bio_validation/wetlab_grch38_sequences.json",
    # Phase 2: Conditional-Null Gate #4, Chemical-to-Genetic Bridge & Prospective 20-Gene Audit
    "artifacts/wave6_bio_validation/orthogonal_crispr_validation_summary.json",
    "artifacts/wave6_bio_validation/dark_proteome_orthogonal_audit.json",
    # Phase 3: Turnkey GRCh38 Wet-Lab Reagent Tables, Randomized 96-Well Plate Maps & Gate Summary
    "artifacts/wave6_bio_validation/bench_execution_kit/protocol2_crispri_sgrna_oligos.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocols_1_2_rt_qpcr_primers.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocol1_gpnmb_flow_96well_map.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocol2a_seahorse_xfe96_map.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/protocol2b_lysotracker_96well_map.csv",
    "artifacts/wave6_bio_validation/bench_execution_kit/bench_execution_kit_summary.json",
    # Phase 4: Wave 6A Publication Vector Figure (fig11 SVG) & Root Markdown Report
    "artifacts/wave6_bio_validation/figures/fig11_orthogonal_crispr_and_bench_kit.svg",
    "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md",
)

MANIFEST_19_LOCKED_FILES: tuple[str, ...] = (
    # Phase 2: 100% Within-Model Search CoT Rollouts, Candidate Pools & Harvest Summary
    "artifacts/wave6_search_cot/search_cot_rollouts.jsonl",
    "artifacts/wave6_search_cot/search_cot_pools.json",
    "artifacts/wave6_search_cot/search_cot_harvest_summary.json",
    # Phase 3: Conditional-Null Gate #5, 100% Within-Model Topology & Online Early-Abort Summary
    "artifacts/wave6_search_cot/search_cot_control_summary.json",
    # Phase 4: Wave 6B Publication Vector Figure (fig12 SVG) & Root Markdown Report
    "artifacts/wave6_search_cot/figures/fig12_within_model_search_and_abort_control.svg",
    "RESULTS_WAVE6B_SEARCH_COT_CONTROL.md",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_14th_manifest(
    root: Path = ROOT,
    manifest_path: Path | None = None,
) -> Path:
    """Create Manifest #14 (if absent) locking all tracked wild_postmortem & patched Wave 2 outputs."""
    mp = manifest_path or (root / "artifacts" / "wave3_validation" / "archive_wave2_and_wild.sha256")
    if not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for rel in MANIFEST_14_LOCKED_FILES:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing file for Manifest #14: {fp}")
            lines.append(f"{sha256_file(fp)}  {rel}")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def ensure_15th_manifest(
    root: Path = ROOT,
    manifest_path: Path | None = None,
) -> Path:
    """Create Manifest #15 (if absent) locking all tracked Wave 3 & Track A wet-lab outputs."""
    mp = manifest_path or (root / "artifacts" / "wave3_validation" / "archive_wave3_and_wetlab.sha256")
    if not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for rel in MANIFEST_15_LOCKED_FILES:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing file for Manifest #15: {fp}")
            lines.append(f"{sha256_file(fp)}  {rel}")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def ensure_16th_manifest(
    root: Path = ROOT,
    manifest_path: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Create Manifest #16 (if absent or force=True) locking all tracked Wave 4 outputs."""
    mp = manifest_path or (root / "artifacts" / "wave4_discovery" / "archive_wave4_discovery.sha256")
    if force or not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for rel in MANIFEST_16_LOCKED_FILES:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing file for Manifest #16: {fp}")
            lines.append(f"{sha256_file(fp)}  {rel}")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def ensure_17th_manifest(
    root: Path = ROOT,
    manifest_path: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Create Manifest #17 (if absent or force=True) locking all tracked Wave 5 outputs."""
    mp = manifest_path or (root / "artifacts" / "wave5_publication" / "archive_wave5_publication.sha256")
    if force or not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for rel in MANIFEST_17_LOCKED_FILES:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing file for Manifest #17: {fp}")
            lines.append(f"{sha256_file(fp)}  {rel}")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def ensure_18th_manifest(
    root: Path = ROOT,
    manifest_path: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Create Manifest #18 (if absent or force=True) locking all tracked Wave 6A outputs."""
    mp = manifest_path or (root / "artifacts" / "wave6_bio_validation" / "archive_wave6_bio_validation.sha256")
    if force or not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for rel in MANIFEST_18_LOCKED_FILES:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing file for Manifest #18: {fp}")
            lines.append(f"{sha256_file(fp)}  {rel}")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def ensure_19th_manifest(
    root: Path = ROOT,
    manifest_path: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Create Manifest #19 (if absent or force=True) locking all tracked Wave 6B outputs."""
    mp = manifest_path or (root / "artifacts" / "wave6_search_cot" / "archive_wave6_search_cot.sha256")
    if force or not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for rel in MANIFEST_19_LOCKED_FILES:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing file for Manifest #19: {fp}")
            lines.append(f"{sha256_file(fp)}  {rel}")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def _verify_manifests(
    manifests: tuple[str, ...],
    root: Path = ROOT,
    *,
    full_hash: bool = True,
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    total_files = 0
    errors: list[str] = []
    # Collect all (rel_m, expected_hex, rel_file, fp) pairs and hash in parallel (GIL-free OpenSSL SHA-256)
    entries: list[tuple[str, str, str, Path]] = []
    for rel_m in manifests:
        mp = root / rel_m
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


def verify_all_14_archives(
    root: Path = ROOT,
    *,
    full_hash: bool = True,
) -> dict[str, Any]:
    """Verify all 14 SHA-256 archive manifests (backward-compatible verifier)."""
    return _verify_manifests(ALL_14_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_15_archives(
    root: Path = ROOT,
    *,
    full_hash: bool = True,
) -> dict[str, Any]:
    """Verify all 15 SHA-256 archive manifests (existence fast-path or bit-for-bit SHA-256)."""
    return _verify_manifests(ALL_15_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_16_archives(
    root: Path = ROOT,
    *,
    full_hash: bool = True,
) -> dict[str, Any]:
    """Verify all 16 SHA-256 archive manifests including Wave 4 Manifest #16."""
    return _verify_manifests(ALL_16_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_17_archives(
    root: Path = ROOT,
    *,
    full_hash: bool = True,
) -> dict[str, Any]:
    """Verify all 17 SHA-256 archive manifests including Wave 5 Manifest #17."""
    return _verify_manifests(ALL_17_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_18_archives(
    root: Path = ROOT,
    *,
    full_hash: bool = True,
) -> dict[str, Any]:
    """Verify all 18 SHA-256 archive manifests including Wave 6A Manifest #18."""
    return _verify_manifests(ALL_18_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


def verify_all_19_archives(
    root: Path = ROOT,
    *,
    full_hash: bool = True,
) -> dict[str, Any]:
    """Verify all 19 SHA-256 archive manifests including Wave 6B Manifest #19."""
    return _verify_manifests(ALL_19_ARCHIVE_MANIFESTS, root=root, full_hash=full_hash)


__all__ = [
    "ALL_14_ARCHIVE_MANIFESTS",
    "ALL_15_ARCHIVE_MANIFESTS",
    "ALL_16_ARCHIVE_MANIFESTS",
    "ALL_17_ARCHIVE_MANIFESTS",
    "ALL_18_ARCHIVE_MANIFESTS",
    "ALL_19_ARCHIVE_MANIFESTS",
    "EIGHTEENTH_MANIFEST",
    "FIFTEENTH_MANIFEST",
    "FOURTEENTH_MANIFEST",
    "MANIFEST_14_LOCKED_FILES",
    "MANIFEST_15_LOCKED_FILES",
    "MANIFEST_16_LOCKED_FILES",
    "MANIFEST_17_LOCKED_FILES",
    "MANIFEST_18_LOCKED_FILES",
    "MANIFEST_19_LOCKED_FILES",
    "NINETEENTH_MANIFEST",
    "SEVENTEENTH_MANIFEST",
    "SIXTEENTH_MANIFEST",
    "WAVE3_OUT_DIR",
    "WAVE4_OUT_DIR",
    "WAVE5_OUT_DIR",
    "WAVE6A_OUT_DIR",
    "WAVE6B_OUT_DIR",
    "ensure_14th_manifest",
    "ensure_15th_manifest",
    "ensure_16th_manifest",
    "ensure_17th_manifest",
    "ensure_18th_manifest",
    "ensure_19th_manifest",
    "sha256_file",
    "verify_all_14_archives",
    "verify_all_15_archives",
    "verify_all_16_archives",
    "verify_all_17_archives",
    "verify_all_18_archives",
    "verify_all_19_archives",
]
