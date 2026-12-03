"""Wave 4 (`v4.0`) Unified Three-Campaign Structural Discovery Package (Zero-PyTorch Offline Core).

Modules:
  - ``cot_corpus``: Deterministic 240-trace + 60-pair Parkinson's multi-step reasoning benchmark.
  - ``bivector_reasoning``: Campaign A — CMV Spherical Levy-Area Atlas, OP-Conditioned Trilinear
    Loop Torque, and CoT Bivector + Loop-Closure cross-species transfer.
  - ``cellgemma_ple_dark_atlas``: Campaign B — Complete 42-Layer CellGemma PLE Crystallization,
    MHA Block-Ising Transport, Top-K 4D Clifford Torus Null Audit, and 3-Way Dark-Proteome Encyclopedia.
  - ``periodic_table_expansion``: Campaign C — 3-Species (Qwen3 x Granite x Gemma4) Multiset
    Periodic Table Expansion (Elements 09-12) & Overdamped Recency-Overwrite Audit.
  - ``figures_wave4``: Deterministic Okabe-Ito publication vector figures (fig7, fig8, fig9).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from neural_mri.wave3_archives import WAVE4_OUT_DIR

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
    "WAVE4_OUT_DIR",
    "assert_disk_headroom",
    "read_json",
    "read_jsonl",
    "save_json",
    "save_jsonl",
]
