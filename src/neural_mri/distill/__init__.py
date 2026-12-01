"""Model-to-Rule Distillation: Onion-Peeling Deflation, Manifold Stretch & Pure-AST Biomarkers.

Import hygiene: this __init__.py imports ONLY Python stdlib at top level so that
`import neural_mri.distill.standalone_rule` and `import neural_mri.distill.ast_primitives`
never transitively import `torch` or `numpy`.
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
]
TELESCOPE_V23_MANIFEST = ROOT / "artifacts" / "telescope_4b" / "archive_v2_3_final.sha256"
DISTILL_TELESCOPE_MANIFEST = ROOT / "artifacts" / "distill_4b" / "archive_telescope_4b.sha256"


def load_config(path: str | Path) -> dict[str, Any]:
    import yaml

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


def snapshot_telescope_manifest(out_manifest: Path = DISTILL_TELESCOPE_MANIFEST) -> int:
    """Create (if absent) and verify a read-only SHA-256 manifest for artifacts/telescope_4b."""
    t4b_dir = ROOT / "artifacts" / "telescope_4b"
    if not t4b_dir.is_dir():
        return 0
    if not out_manifest.exists():
        lines = []
        for p in sorted(t4b_dir.rglob("*")):
            if p.is_file() and p.name != ".DS_Store":
                rel = p.relative_to(ROOT).as_posix()
                lines.append(f"{file_sha256(p)}  {rel}")
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text("\n".join(lines) + "\n")
    return verify_manifest_file(out_manifest)


def verify_distill_archives(
    telescope_manifest: Path = DISTILL_TELESCOPE_MANIFEST,
) -> dict[str, int]:
    """Verify v1, v2, v2.1, v2.2_frozen, v2.3_final, and telescope_4b SHA-256 manifests (zero torch!)."""
    counts: dict[str, int] = {}
    for rel in HISTORICAL_MANIFESTS:
        p = ROOT / rel
        if p.is_file():
            counts[rel] = verify_manifest_file(p)
    if TELESCOPE_V23_MANIFEST.is_file():
        counts[TELESCOPE_V23_MANIFEST.relative_to(ROOT).as_posix()] = verify_manifest_file(
            TELESCOPE_V23_MANIFEST
        )
    t4b_dir = ROOT / "artifacts" / "telescope_4b"
    if t4b_dir.is_dir():
        rel_key = telescope_manifest.resolve().relative_to(ROOT).as_posix()
        counts[rel_key] = snapshot_telescope_manifest(telescope_manifest)
    return counts


def __getattr__(name: str) -> Any:
    if name == "PhaseMemoryProfiler":
        from neural_mri.telescope import PhaseMemoryProfiler

        return PhaseMemoryProfiler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ROOT",
    "PhaseMemoryProfiler",
    "TELESCOPE_V23_MANIFEST",
    "DISTILL_TELESCOPE_MANIFEST",
    "file_sha256",
    "load_config",
    "read_json",
    "save_json",
    "snapshot_telescope_manifest",
    "verify_distill_archives",
    "verify_manifest_file",
]
