"""Wave 6A (`v5.1`) Orthogonal Human Genetic, Transcriptomic & Subcellular Validation + Wet-Lab Kit.

100% Zero-PyTorch / Zero-Transformers package validating locked Wave 5 `CellGemma-E4B`
hypotheses prospectively against four strictly model-independent human experimental atlases
(HGNC, Broad DepMap Public 24Q4 Chronos CRISPR + Basal Expression, Human Protein Atlas
Subcellular IF & 81-Cell-Type Primary Atlas, and STRING v12 Experimental Physical PPIs)
and generating a turnkey GRCh38 wet-lab reagent & automated statistical gate kit:

  - ``orthogonal_crispr_validation``: Phase 2 Conditional-Null Gate #4 (cis-chr19 synteny vs.
    GLS-whitened trans-chromosomal Chronos), Chemical-to-Genetic bridge across 16 pathways,
    prospective Tier 1-4 audit of all 16 unanimous v2 dark leads + 4 boundary spotlights, and
    Protocol 1 DepMap thyroid vs. lung genetic dependency check.
  - ``bench_execution_kit``: Phase 3 GRCh38 dCas9-KRAB dual-guide CRISPRi oligos, exon-junction
    RT-qPCR primers, evaporation-guarded randomized 96-well plate maps, and synthetic fixture
    verification of the pre-registered Holm-Sidak / Dunnett gate engine.
  - ``figures_wave6a``: Phase 4 deterministic Okabe-Ito publication vector SVG (fig11).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
WAVE6A_OUT_DIR = ROOT / "artifacts" / "wave6_bio_validation"
BENCH_KIT_DIR = WAVE6A_OUT_DIR / "bench_execution_kit"
DEFAULT_SEED = 42
MIN_FREE_DISK_GIB = 14.0

LOCKED_V2_SPOTLIGHT_BOUNDARY_GENES: tuple[str, ...] = (
    "TMEM106B",
    "TMEM223",
    "C19ORF85",
    "FAM72A",
)

WETLAB_GRCH38_TARGET_GENES: tuple[str, ...] = (
    # Protocol 2 dark-proteome leads & spotlights (including all 9 C*orf* + boundary + positive/negative controls)
    "C19ORF53",
    "C19ORF85",
    "C19ORF33",
    "C9ORF78",
    "C20ORF203",
    "C4ORF51",
    "C2ORF15",
    "C4ORF33",
    "C17ORF58",
    "C6ORF226",
    "TMEM106B",
    "TMEM38B",
    "TMEM14C",
    "TMEM223",
    "TMEM258",
    "TMEM140",
    "TMEM158",
    "FAM72A",
    "FAM177B",
    "TMEM123",
    "FAM219A",
    # Canonical positive / splicing controls
    "NDUFS8",
    "ATP5F1A",
    "ATP6V1A",
    "LAMP1",
    "SF3B1",
    # Protocol 1 GPNMB CAR-T & lineage / housekeeping markers
    "GPNMB",
    "SFTPC",
    "LAMP3",
    "AGER",
    "TG",
    "TPO",
    "RPLP0",
    "ACTB",
)

PROTOCOL1_GENETIC_DEP_GENES: tuple[str, ...] = (
    "BCL2L1",
    "BIRC2",
    "BIRC3",
    "EPHA2",
    "BRAF",
    "RET",
    "SYK",
    "GPNMB",
    "MCL1",
    "BCL2",
    "XIAP",
    "ADAM10",
    "ADAM17",
    "MITF",
    "PAX8",
    "SFTPC",
    "LAMP3",
    "AGER",
    "TG",
    "TPO",
)


def assert_disk_headroom(stage: str, *, min_gib: float = MIN_FREE_DISK_GIB) -> float:
    """Assert >= 14.0 GiB free disk space on the repository volume."""
    free_gib = shutil.disk_usage(ROOT).free / float(1024**3)
    if free_gib < min_gib:
        raise RuntimeError(
            f"Disk headroom guard tripped at {stage}: {free_gib:.2f} GiB < {min_gib:.2f} GiB"
        )
    return round(free_gib, 3)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


__all__ = [
    "BENCH_KIT_DIR",
    "DEFAULT_SEED",
    "LOCKED_V2_SPOTLIGHT_BOUNDARY_GENES",
    "MIN_FREE_DISK_GIB",
    "PROTOCOL1_GENETIC_DEP_GENES",
    "ROOT",
    "WAVE6A_OUT_DIR",
    "WETLAB_GRCH38_TARGET_GENES",
    "assert_disk_headroom",
    "read_json",
    "save_json",
]
