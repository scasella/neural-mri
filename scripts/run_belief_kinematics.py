#!/usr/bin/env python3
"""CLI orchestrator for Platonic Kinematics of Belief Revision.

Subcommands:
    cohorts | harvest | platonic_peel | laws_and_distill | eval | serve | all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.belief_kinematics import (  # noqa: E402
    load_config,
    read_json,
    save_json,
    verify_belief_kinematics_archives,
)


def _run_cohorts(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    from neural_mri.belief_kinematics.cmv_cohorts import build_cmv_cohorts

    return build_cmv_cohorts(cfg, force=force)


def _run_harvest(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    from neural_mri.belief_kinematics.dual_harvest import harvest_all_models

    return harvest_all_models(cfg, force=force)


def _run_platonic_peel(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    out = Path(cfg["out"])
    cmd_bsf = [
        sys.executable,
        "-m",
        "neural_mri.belief_kinematics.platonic_bsf",
        "--config",
        str(cfg["config_path"]),
    ]
    if force:
        cmd_bsf.append("--force")
    subprocess.run(cmd_bsf, check=True)
    return read_json(out / "platonic_bsf_summary.json")


def _run_laws_and_distill(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    from neural_mri.belief_kinematics.kink_distiller import run_kink_distillation
    from neural_mri.belief_kinematics.peel_and_laws import run_peel_and_laws

    laws = run_peel_and_laws(cfg, force=force)
    dist = run_kink_distillation(cfg, force=force)
    return {"laws": laws, "distill": dist}


def _run_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    out = Path(cfg["out"])
    ev = read_json(out / "external_eval_summary.json")
    print(json.dumps(ev["benchmark"], indent=2))
    print(json.dumps(ev["comparisons"], indent=2))
    print(json.dumps(ev["zero_torch_subprocess"], indent=2))
    return ev


def _run_serve(cfg: dict[str, Any]) -> None:
    import uvicorn

    from neural_mri.belief_kinematics.api import belief_kinematics_app

    app = belief_kinematics_app(cfg)
    srv = cfg.get("server", {})
    uvicorn.run(
        app,
        host=str(srv.get("host", "127.0.0.1")),
        port=int(srv.get("port", 8000)),
        log_level="info",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Platonic Kinematics of Belief Revision pipeline")
    ap.add_argument(
        "stage",
        choices=["cohorts", "harvest", "platonic_peel", "laws_and_distill", "eval", "serve", "all"],
    )
    ap.add_argument("--config", default="configs/belief_kinematics_primary.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    t0 = time.monotonic()

    if args.stage != "serve":
        archives_before = verify_belief_kinematics_archives()
        print(f"[archives] Verified {len(archives_before)} manifests ({sum(archives_before.values())} files) intact.")

    if args.stage == "cohorts":
        _run_cohorts(cfg, force=args.force)
    elif args.stage == "harvest":
        _run_harvest(cfg, force=args.force)
    elif args.stage == "platonic_peel":
        _run_platonic_peel(cfg, force=args.force)
    elif args.stage == "laws_and_distill":
        _run_laws_and_distill(cfg, force=args.force)
    elif args.stage == "eval":
        _run_eval(cfg)
    elif args.stage == "serve":
        _run_serve(cfg)
        return
    elif args.stage == "all":
        _run_cohorts(cfg, force=args.force)
        _run_harvest(cfg, force=args.force)
        _run_platonic_peel(cfg, force=args.force)
        _run_laws_and_distill(cfg, force=args.force)
        _run_eval(cfg)

    archives_after = verify_belief_kinematics_archives()
    elapsed = time.monotonic() - t0
    save_json(
        Path(cfg["out"]) / "pipeline_telemetry.json",
        {
            "stage": args.stage,
            "elapsed_seconds": round(elapsed, 2),
            "archives_verified": archives_after,
            "total_archived_files": sum(archives_after.values()),
        },
    )
    print(
        f"[done] stage={args.stage} completed in {elapsed:.1f}s | "
        f"archives={len(archives_after)} manifests ({sum(archives_after.values())} files) intact."
    )


if __name__ == "__main__":
    main()
