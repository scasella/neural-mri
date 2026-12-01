"""Concept Telescope: Grassmannian Block-Sparse Featurizers, Blind Manifold Mining & SO(4) Geodesic Steering."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import psutil
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]

HISTORICAL_MANIFESTS = [
    "artifacts/primary_4b_v2_1/archive_before.sha256",
    "artifacts/primary_4b_v2_2_frozen/archive_v2_1.sha256",
    "artifacts/primary_4b_v2_3_final/archive_v2_2_frozen.sha256",
]


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["config_path"] = str(Path(path).resolve())
    out = ROOT / "artifacts" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    cfg["out"] = out
    return cfg


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_manifest_file(manifest_path: Path) -> int:
    count = 0
    for line in manifest_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel_name = line.split("  ", 1)
        actual = file_sha256(ROOT / rel_name)
        if actual != digest:
            raise ValueError(f"Archived file modified: {rel_name}")
        count += 1
    return count


def snapshot_v23_manifest(out_manifest: Path) -> int:
    """Create (if absent) and return file count of a read-only SHA-256 manifest for primary_4b_v2_3_final."""
    v23_dir = ROOT / "artifacts" / "primary_4b_v2_3_final"
    if not v23_dir.is_dir():
        return 0
    if not out_manifest.exists():
        lines = []
        for p in sorted(v23_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(ROOT).as_posix()
                lines.append(f"{file_sha256(p)}  {rel}")
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text("\n".join(lines) + "\n")
    return verify_manifest_file(out_manifest)


def verify_all_archives(v23_manifest: Path | None = None) -> dict[str, int]:
    """Verify v1, v2, v2.1, v2.2_frozen, and (when present) v2.3_final SHA-256 manifests."""
    counts: dict[str, int] = {}
    for rel in HISTORICAL_MANIFESTS:
        p = ROOT / rel
        if p.is_file():
            counts[rel] = verify_manifest_file(p)
    if v23_manifest is not None:
        v23_dir = ROOT / "artifacts" / "primary_4b_v2_3_final"
        if v23_dir.is_dir():
            counts[v23_manifest.relative_to(ROOT).as_posix()] = snapshot_v23_manifest(
                v23_manifest
            )
    return counts


class PhaseMemoryProfiler:
    """Samples RSS + MPS allocated bytes every 50 ms without hard-killing valid processes."""

    def __init__(self, path: Path, limit_bytes: int = 11_500_000_000):
        self.path = path
        self.limit_bytes = limit_bytes
        self.proc = psutil.Process()
        self.peak_total = 0
        self.rss_at_peak = 0
        self.mps_at_peak = 0
        self.start = time.monotonic()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def sample(self) -> int:
        mps_alloc = (
            torch.mps.current_allocated_memory()
            if torch.backends.mps.is_available()
            else 0
        )
        rss = self.proc.memory_info().rss
        total = rss + mps_alloc
        if total >= self.peak_total:
            self.peak_total = total
            self.rss_at_peak = rss
            self.mps_at_peak = mps_alloc
        return total

    def _watch(self) -> None:
        while not self.done.wait(0.05):
            self.sample()

    def report(self, status: str = "complete") -> dict[str, Any]:
        return {
            "peak_bytes": int(self.peak_total),
            "peak_gb": round(self.peak_total / 1e9, 4),
            "rss_at_peak_bytes": int(self.rss_at_peak),
            "mps_at_peak_bytes": int(self.mps_at_peak),
            "limit_bytes": int(self.limit_bytes),
            "within_limit": bool(self.peak_total <= self.limit_bytes),
            "seconds": round(time.monotonic() - self.start, 3),
            "status": status,
        }

    def __enter__(self) -> "PhaseMemoryProfiler":
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.done.set()
        self.thread.join()
        self.sample()
        save_json(self.path, self.report("complete" if exc_type is None else str(exc_val)))
