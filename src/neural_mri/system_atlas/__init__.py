"""Periodic Table of Universal System Mechanics — Unsupervised Quotient Atlas,
Block-Ising Circuits, Shared-Calculator Causal Patching & 8-Element Encyclopedia.

Import hygiene: this __init__.py imports ONLY Python stdlib at top level so zero-LLM
consumers (FastAPI server, encyclopedia renderer, tests) never eagerly import PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[3]

HISTORICAL_8_MANIFESTS: tuple[str, ...] = (
    "artifacts/primary_4b_v2_1/archive_before.sha256",
    "artifacts/primary_4b_v2_2_frozen/archive_v2_1.sha256",
    "artifacts/primary_4b_v2_3_final/archive_v2_2_frozen.sha256",
    "artifacts/telescope_4b/archive_v2_3_final.sha256",
    "artifacts/distill_4b/archive_telescope_4b.sha256",
    "artifacts/traj_distill_4b/archive_distill_4b.sha256",
    "artifacts/belief_kinematics/archive_traj_distill_4b.sha256",
    "artifacts/belief_kinematics_platonic_test/archive_belief_kinematics.sha256",
)

PLATONIC_COORDINATES_MANIFEST = (
    ROOT / "artifacts" / "system_atlas" / "archive_platonic_coordinates.sha256"
)
SYNTHESIS_PLATONIC_MANIFEST = (
    ROOT / "artifacts" / "synthesis_release" / "archive_platonic_test.sha256"
)


def load_config(path: str | Path) -> dict[str, Any]:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["config_path"] = str(Path(path).resolve())
    out = ROOT / "artifacts" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    cfg["out"] = out
    return cfg


def save_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(p)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_manifest_file(manifest_path: Path) -> int:
    count = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel_name = line.split(None, 1)
        rel_name = rel_name.strip()
        actual = file_sha256(ROOT / rel_name)
        if actual != digest:
            raise ValueError(f"Archived file modified: {rel_name}")
        count += 1
    return count


def snapshot_platonic_coordinates_manifest(
    out_manifest: Path = PLATONIC_COORDINATES_MANIFEST,
) -> int:
    """Create (if absent) and verify SHA-256 manifest for artifacts/belief_kinematics_platonic_test."""
    src_dir = ROOT / "artifacts" / "belief_kinematics_platonic_test"
    if not src_dir.is_dir():
        return 0
    if not out_manifest.exists():
        lines = []
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and p.name != ".DS_Store":
                rel = p.relative_to(ROOT).as_posix()
                lines.append(f"{file_sha256(p)}  {rel}")
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return verify_manifest_file(out_manifest)


def verify_all_system_atlas_archives(
    platonic_manifest: Path = PLATONIC_COORDINATES_MANIFEST,
) -> dict[str, Any]:
    """Verify all 8 historical manifests (946 files) + 9th platonic_coordinates manifest (+ synthesis)."""
    counts: dict[str, int] = {}
    for rel in HISTORICAL_8_MANIFESTS:
        mp = ROOT / rel
        if not mp.is_file():
            raise FileNotFoundError(f"Missing historical manifest: {rel}")
        counts[rel] = verify_manifest_file(mp)

    n_9th = snapshot_platonic_coordinates_manifest(platonic_manifest)
    counts[platonic_manifest.relative_to(ROOT).as_posix()] = n_9th

    extra_counts: dict[str, int] = {}
    if SYNTHESIS_PLATONIC_MANIFEST.is_file():
        extra_counts[SYNTHESIS_PLATONIC_MANIFEST.relative_to(ROOT).as_posix()] = (
            verify_manifest_file(SYNTHESIS_PLATONIC_MANIFEST)
        )

    historical_8_files = sum(counts[r] for r in HISTORICAL_8_MANIFESTS)
    total_9_files = sum(counts.values())
    return {
        "historical_8_manifests": len(HISTORICAL_8_MANIFESTS),
        "historical_8_files": historical_8_files,
        "manifests_verified": len(counts),
        "total_files_verified": total_9_files,
        "per_manifest": counts,
        "extra_manifests": extra_counts,
        "all_intact": len(counts) == 9 and historical_8_files == 946 and n_9th >= 7,
    }


def _current_rss_bytes() -> int:
    """Current resident set size in bytes (macOS `ru_maxrss` is bytes; use psutil if available)."""
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return rss if sys.platform == "darwin" else rss * 1024


def _current_mps_bytes() -> int:
    if "torch" not in sys.modules:
        return 0
    torch = sys.modules["torch"]
    try:
        if torch.backends.mps.is_available():
            return int(torch.mps.current_allocated_memory())
    except Exception:
        pass
    return 0


class PhaseMemoryProfiler:
    """Lightweight background RSS + Metal MPS memory & runtime profiler."""

    def __init__(self, out_path: Path, limit_bytes: int = int(9.8e9), poll_s: float = 0.25):
        self.out_path = Path(out_path)
        self.limit_bytes = int(limit_bytes)
        self.poll_s = float(poll_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t0 = 0.0
        self.peak_rss = 0
        self.peak_mps = 0
        self.peak_total = 0
        self.samples = 0

    def _sample(self) -> None:
        rss = _current_rss_bytes()
        mps = _current_mps_bytes()
        # On Apple Silicon unified memory, RSS includes CPU + mmap; Metal driver_allocated_memory
        # tracks GPU buffers. Report max(rss, mps) and rss + mps conservatively, checking peak RSS+MPS.
        self.peak_rss = max(self.peak_rss, rss)
        self.peak_mps = max(self.peak_mps, mps)
        self.peak_total = max(self.peak_total, rss + mps)
        self.samples += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.poll_s)

    def __enter__(self) -> "PhaseMemoryProfiler":
        self.t0 = time.monotonic()
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample()
        elapsed = time.monotonic() - self.t0
        payload = {
            "elapsed_seconds": round(elapsed, 3),
            "peak_rss_gb": round(self.peak_rss / 1e9, 4),
            "peak_mps_gb": round(self.peak_mps / 1e9, 4),
            "peak_rss_plus_mps_gb": round(self.peak_total / 1e9, 4),
            "limit_gb": round(self.limit_bytes / 1e9, 2),
            "within_budget": bool(self.peak_total <= self.limit_bytes),
            "samples": self.samples,
        }
        save_json(self.out_path, payload)
