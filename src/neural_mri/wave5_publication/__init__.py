"""Wave 5 (`v5.0`) Publication Hardening, Wild Free-Form CoT Rollout Validation & 16-Pathway Dark-Proteome v2.

100% Zero-PyTorch / Zero-Transformers offline package:
  - ``ode_triad_audit``: Phase 1B Signed ODE Order-Asymmetry Triad across 240 RK4 episodes
    (Overdamped Recency Overwrite vs. Mixed Queue Hysteresis vs. Irreversible Cliff Primacy).
  - ``wild_cot_problems``: Phase 2A deterministic 75-problem, 10-disjoint-domain benchmark
    with exact ground-truth Python answer verifiers.
  - ``wild_cot_bivectors``: Phase 2B Wave 4 Steps 1-7 prefix-truncation audit + Wave 5 Wild
    Free-Form CoT cross-species bivector conservation & adversarial TF-IDF / Parkinson's audit.
  - ``dark_proteome_v2``: Phase 3 16-pathway split Dark-Proteome Encyclopedia v2
    (decoupling Lysosome_Autophagy vs. Melanocyte_Pigmentation and adding Spliceosome_RNA_Processing)
    + pre-registered bench-ready wet-lab protocols.
  - ``figures_wave5``: Phase 4 deterministic Okabe-Ito publication vector SVG (fig10).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from neural_mri.wave3_archives import WAVE5_OUT_DIR

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEED = 42
MIN_FREE_DISK_GIB = 14.0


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


__all__ = [
    "DEFAULT_SEED",
    "MIN_FREE_DISK_GIB",
    "ROOT",
    "WAVE5_OUT_DIR",
    "assert_disk_headroom",
    "read_json",
    "read_jsonl",
    "save_json",
    "save_jsonl",
]
