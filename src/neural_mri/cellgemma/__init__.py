"""CellGemma x Neural MRI (Wave 1): Factored Gene Atlas, GPNMB Scout, Theory Bridge & Zero-GPU Observatory.

ZERO-TORCH-AT-IMPORT GUARANTEE:
  Importing ``neural_mri.cellgemma`` or ``neural_mri.cellgemma.api`` NEVER imports
  ``torch``, ``transformers``, ``peft``, or ``accelerate``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[3]
CELLGEMMA_OUT_DIR = ROOT / "artifacts" / "cellgemma_mri"
RAW_SLICES_DIR = CELLGEMMA_OUT_DIR / "raw_slices"
FIGURES_DIR = CELLGEMMA_OUT_DIR / "figures"
REPO_ID = "google/cellgemma-e4b"
DEFAULT_SEED = 42


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PhaseMemoryProfiler:
    """Lightweight RSS memory & wall-clock profiler (pure stdlib + psutil, zero torch)."""

    def __init__(self, out_path: Path | None = None, limit_bytes: int = 3_500_000_000, poll_s: float = 0.05):
        self.out_path = out_path
        self.limit_bytes = int(limit_bytes)
        self.poll_s = float(poll_s)
        self._proc = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t0 = 0.0
        self.peak_rss = 0
        self.start_rss = 0

    def _poll(self) -> None:
        while not self._stop.is_set():
            rss = self._proc.memory_info().rss
            if rss > self.peak_rss:
                self.peak_rss = rss
            self._stop.wait(self.poll_s)

    def __enter__(self) -> "PhaseMemoryProfiler":
        self.t0 = time.perf_counter()
        self.start_rss = self._proc.memory_info().rss
        self.peak_rss = self.start_rss
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        end_rss = self._proc.memory_info().rss
        if end_rss > self.peak_rss:
            self.peak_rss = end_rss
        if self.out_path is not None:
            save_json(self.out_path, self.report("complete"))

    def report(self, status: str = "running") -> dict[str, Any]:
        elapsed = round(time.perf_counter() - self.t0, 3)
        return {
            "status": status,
            "elapsed_seconds": elapsed,
            "start_rss_gb": round(self.start_rss / 1e9, 4),
            "peak_rss_gb": round(self.peak_rss / 1e9, 4),
            "limit_rss_gb": round(self.limit_bytes / 1e9, 4),
            "within_budget": bool(self.peak_rss <= self.limit_bytes),
        }


__all__ = [
    "ROOT",
    "CELLGEMMA_OUT_DIR",
    "RAW_SLICES_DIR",
    "FIGURES_DIR",
    "REPO_ID",
    "DEFAULT_SEED",
    "read_json",
    "save_json",
    "file_sha256",
    "PhaseMemoryProfiler",
]
