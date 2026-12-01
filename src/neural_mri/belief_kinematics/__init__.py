"""Platonic Kinematics of Belief Revision: Cross-Model Velocity GrassmannianBSF, Peel-0 Deflation & Zero-AI Laws.

Import hygiene: this __init__.py imports ONLY Python stdlib at top level so that
`neural_mri.belief_kinematics.standalone_persuasion_rule`, `kinematic_grammar`,
and `sentence_aligner` never transitively import `torch`, `numpy`, `scipy`, or `sklearn`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[3]

HISTORICAL_MANIFESTS = [
    "artifacts/primary_4b_v2_1/archive_before.sha256",
    "artifacts/primary_4b_v2_2_frozen/archive_v2_1.sha256",
    "artifacts/primary_4b_v2_3_final/archive_v2_2_frozen.sha256",
    "artifacts/telescope_4b/archive_v2_3_final.sha256",
    "artifacts/distill_4b/archive_telescope_4b.sha256",
    "artifacts/traj_distill_4b/archive_distill_4b.sha256",
]
TRAJ_DISTILL_4B_MANIFEST = (
    ROOT / "artifacts" / "belief_kinematics" / "archive_traj_distill_4b.sha256"
)


def load_config(path: str | Path) -> dict[str, Any]:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text())
    cfg["config_path"] = str(Path(path).resolve())
    out = ROOT / "artifacts" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    cfg["out"] = out
    return cfg


def save_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(p)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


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


def snapshot_traj_distill_manifest(
    out_manifest: Path = TRAJ_DISTILL_4B_MANIFEST,
) -> int:
    """Create (if absent) and verify a read-only SHA-256 manifest for artifacts/traj_distill_4b."""
    td_dir = ROOT / "artifacts" / "traj_distill_4b"
    if not td_dir.is_dir():
        return 0
    if not out_manifest.exists():
        lines = []
        for p in sorted(td_dir.rglob("*")):
            if p.is_file() and p.name != ".DS_Store":
                rel = p.relative_to(ROOT).as_posix()
                lines.append(f"{file_sha256(p)}  {rel}")
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text("\n".join(lines) + "\n")
    return verify_manifest_file(out_manifest)


def verify_belief_kinematics_archives(
    traj_manifest: Path = TRAJ_DISTILL_4B_MANIFEST,
) -> dict[str, int]:
    """Verify all historical SHA-256 manifests (v1..traj_distill_4b)."""
    counts: dict[str, int] = {}
    for rel in HISTORICAL_MANIFESTS:
        p = ROOT / rel
        if p.is_file():
            counts[rel] = verify_manifest_file(p)
    td_dir = ROOT / "artifacts" / "traj_distill_4b"
    if td_dir.is_dir():
        rel_key = traj_manifest.resolve().relative_to(ROOT).as_posix()
        counts[rel_key] = snapshot_traj_distill_manifest(traj_manifest)
    return counts


def __getattr__(name: str) -> Any:
    if name == "PhaseMemoryProfiler":
        from neural_mri.telescope import PhaseMemoryProfiler

        return PhaseMemoryProfiler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ROOT",
    "HISTORICAL_MANIFESTS",
    "TRAJ_DISTILL_4B_MANIFEST",
    "PhaseMemoryProfiler",
    "file_sha256",
    "load_config",
    "read_json",
    "read_jsonl",
    "save_json",
    "save_jsonl",
    "snapshot_traj_distill_manifest",
    "verify_belief_kinematics_archives",
    "verify_manifest_file",
]
