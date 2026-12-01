#!/usr/bin/env python3
"""Run isolated phases so training and server memory never overlap."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=["discover", "train", "eval", "serve", "verify", "all"]
    )
    parser.add_argument("--config", default="configs/smoke_0p6b.yaml")
    parser.add_argument(
        "--model",
        help="Use an explicit alternative checkpoint with its own artifact directory",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    os.chdir(ROOT)
    command = [sys.executable, str(Path(__file__).resolve())]
    opts = ["--config", args.config, "--port", str(args.port)]
    if args.model:
        opts += ["--model", args.model]
    if args.phase == "all":
        started = time.monotonic()
        for phase in ("discover", "train", "eval", "verify"):
            subprocess.run(command + [phase, *opts], check=True)
        import json
        import yaml
        from neural_mri.eval.report import publish

        folder = (
            Path("artifacts") / yaml.safe_load(Path(args.config).read_text())["name"]
        )
        if args.model:
            folder = folder / args.model.replace("/", "--")
        (folder / "run.json").write_text(
            json.dumps(dict(wall_seconds=time.monotonic() - started))
        )
        publish(args.config, args.model)
        return
    if args.phase == "verify":
        from neural_mri.server.verify import verify

        verify(command + ["serve", *opts], args)
        return
    from neural_mri.models.loader import (
        Backbone,
        MemoryGuard,
        cleanup,
        config,
        seed_all,
    )
    from threadpoolctl import threadpool_limits

    cfg = config(args.config)
    if args.model:
        cfg.update(model=args.model, out=cfg["out"] / args.model.replace("/", "--"))
        cfg["out"].mkdir(parents=True, exist_ok=True)
    seed_all(cfg["seed"])
    with (
        MemoryGuard(cfg["out"] / f"profile_{args.phase}.json"),
        threadpool_limits(limits=2),
    ):
        bb = Backbone(cfg)
        if args.phase == "discover":
            from neural_mri.discovery.experiment import run

            run(bb, cfg)
        elif args.phase == "train":
            from neural_mri.training.trainer import train

            train(bb, cfg)
        elif args.phase == "eval":
            from neural_mri.eval.benchmark import evaluate

            evaluate(bb, cfg)
        else:
            import uvicorn
            from neural_mri.server.app import app_for

            uvicorn.run(
                app_for(bb, cfg), host="127.0.0.1", port=args.port, log_level="warning"
            )
        del bb
        cleanup()


if __name__ == "__main__":
    main()
