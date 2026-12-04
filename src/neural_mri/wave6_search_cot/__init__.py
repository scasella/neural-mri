"""Wave 6B (`v5.2`) 100% Within-Model Search/Backtracking CoT Topology, Conditional-Null Gate #5 & Online Prefix Early-Abort Control.

100% Zero-PyTorch / Zero-Transformers offline package:
  - ``search_cot_problems``: Phase 1 deterministic 90-problem, 9-disjoint-domain multi-branch
    search, backtracking, and constraint-satisfaction benchmark verified by independent brute-force
    Python solvers (48 Discovery-Train / 12 Discovery-Val / 30 Unseen OPTIMA).
  - ``search_cot_control``: Phase 3 Conditional-Null Gate #5 (step-count & path-length scaling trap
    in prefix bivectors), 100% within-model search trajectory audit with bilateral Q<->G transfer,
    and causal online prefix early-abort / iso-compute rerouting tournament (tau in {0.25, 0.50, 0.75}).
  - ``figures_wave6b``: Phase 4 deterministic Okabe-Ito publication vector SVG (fig12).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
WAVE6B_OUT_DIR = ROOT / "artifacts" / "wave6_search_cot"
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
    "WAVE6B_OUT_DIR",
    "assert_disk_headroom",
    "read_json",
    "read_jsonl",
    "save_json",
    "save_jsonl",
]
