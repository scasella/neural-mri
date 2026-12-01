#!/usr/bin/env python3
"""Isolate model lifetimes and measure cumulative wall time, including server verification."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main():
    phase_start = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase",
        choices=(
            "all",
            "preflight",
            "resume",
            "fit",
            "body",
            "anesthesia",
            "room",
            "epistemic",
            "pairs",
            "train",
            "eval",
            "refine",
            "serve",
            "verify",
            "report",
        ),
    )
    p.add_argument("--config", default="configs/smoke_0p6b_v2.yaml")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    from neural_mri.models.config_v2 import read_config

    cfg = read_config(a.config)
    cfg["out"].mkdir(exist_ok=True, parents=True)
    if cfg.get("revision") == 23:
        from neural_mri.eval.final_pipeline import run

        return run(cfg, a.phase, a.port, phase_start)
    if cfg.get("revision") == 22:
        if a.phase == "all":
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--junitxml",
                    str(cfg["out"] / "properties.xml"),
                ],
                cwd=ROOT,
                check=True,
            )
        if cfg.get("isolate_stages") and a.phase in ("all", "eval"):
            from neural_mri.eval.frozen_cycle import execute_cycle

            return execute_cycle(cfg, a.phase, a.port, phase_start)
        from neural_mri.eval.frozen_pipeline import run

        return run(cfg, a.phase, a.port, phase_start)
    if a.phase in ("fit", "body", "anesthesia", "room", "epistemic", "pairs"):
        p.error("fit requires a frozen configuration")
    cmd = [sys.executable, str(Path(__file__).resolve())]
    opts = ["--config", str(Path(a.config).resolve()), "--port", str(a.port)]
    modern_primary = cfg.get("revision") == 21 and cfg["name"].startswith("primary")
    policy = cfg["out"] / "intervention_policy.json"
    if a.phase == "serve" and policy.exists():
        cfg.update(json.loads(policy.read_text()))
    if a.phase == "all":
        start = time.monotonic()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--junitxml",
                str(cfg["out"] / "properties.xml"),
            ],
            cwd=ROOT,
            check=True,
        )
        if modern_primary and (cfg["out"] / "first_pass").exists():
            # Keep the evidence from each independent training run.
            archive = cfg["out"] / f"previous_refinement_{time.time_ns()}"
            archive.mkdir()
            for name in (
                "first_pass",
                "refined_trials",
                "intervention_policy.json",
                "development_tuning.json",
                "adapter_development.json",
                "scaled_geometry.json",
                "v21_scaled.npz",
                "unfold_v21_scaled.json",
                "profile_refine.json",
            ):
                prior = cfg["out"] / name
                if prior.exists():
                    prior.rename(archive / name)
        phases = ["train", "eval", "verify"]
        if cfg.get("revision") == 21 and cfg["name"].startswith("primary"):
            phases.insert(0, "preflight")
        for phase in phases:
            subprocess.run(cmd + [phase] + opts, check=True)
        (cfg["out"] / "run.json").write_text(
            json.dumps({"seconds": time.monotonic() - start})
        )
    if a.phase in ("all", "report"):
        from neural_mri.eval.report_v2 import publish

        if cfg.get("revision") == 21:
            from neural_mri.eval.report_v21 import publish
        publish(cfg)
        if a.phase == "all" and modern_primary:
            gates = json.loads((cfg["out"] / "gates.json").read_text())
            if any(not gates[str(i)]["passed"] for i in (3, 5, 6, 7, 9, 10)):
                subprocess.run(cmd + ["refine"] + opts, check=True)
        return
    if a.phase == "verify":
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/verify_ui_v2_headless.py"), *opts],
            check=True,
        )
        return
    if a.phase == "preflight":
        from neural_mri.eval.preflight import signature

        proof = cfg["out"] / "preflight.json"
        if proof.exists():
            record = json.loads(proof.read_text())
            if record.get("passed") and record.get("signature") == signature(cfg):
                print("Verified frozen-base preflight retained", flush=True)
                return
    if modern_primary and a.phase in ("train", "eval") and policy.exists():
        # A fresh set of weights or a new first-pass benchmark supersedes the
        # derived policy. Keep the prior audit trail so retries cannot mix runs.
        archive = cfg["out"] / "history" / str(time.time_ns())
        archive.mkdir(parents=True)
        for path in cfg["out"].glob("source_spans_*.npz"):
            path.rename(archive / path.name)
        for name in (
            "first_pass",
            "refined_trials",
            "intervention_policy.json",
            "development_tuning.json",
            "adapter_development.json",
            "scaled_geometry.json",
            "v21_scaled.npz",
            "unfold_v21_scaled.json",
            "profile_refine.json",
            "RESULTS_V2_1.md",
        ):
            path = cfg["out"] / name
            if path.exists():
                path.rename(archive / name)
    from threadpoolctl import threadpool_limits

    from neural_mri.models.loader import Backbone, MemoryGuard, cleanup, seed_all
    from neural_mri.training.trainer_v2 import load_cal, saved, train

    seed_all(cfg["seed"])
    with (
        MemoryGuard(cfg["out"] / f"profile_{a.phase}.json", limit=14_000_000_000),
        threadpool_limits(limits=2),
    ):
        bb = Backbone(cfg)
        weights = next(bb.model.parameters())
        if weights.device.type != "mps" or str(weights.dtype) != "torch.bfloat16":
            raise RuntimeError("The benchmark requires bfloat16 base weights on Metal")
        model_record = cfg["out"] / "model.json"
        if a.phase == "train" or not model_record.exists():
            model_record.write_text(
                json.dumps(
                    dict(
                        model=cfg["model"],
                        snapshot=bb.source,
                        parameters=bb.base_parameters,
                        tensor_bytes=bb.base_tensor_bytes,
                        device=str(weights.device),
                        dtype=str(weights.dtype),
                        band=bb.band,
                        reg=bb.reg,
                        configuration={k: v for k, v in cfg.items() if k != "out"},
                    ),
                    indent=2,
                )
            )
        if a.phase == "preflight":
            from neural_mri.eval.preflight import run

            if not run(bb, cfg)["passed"]:
                raise RuntimeError(
                    "Frozen-base capability or stress calibration missed its pre-training gate"
                )
            return
        if a.phase == "train":
            train(bb, cfg)
        else:
            bank = saved(bb, cfg)
            if a.phase == "refine":
                if not modern_primary:
                    raise ValueError("Refinement requires the primary v2.1 benchmark")
                from neural_mri.eval.refine_v21 import refine

                refine(bb, cfg, bank)
            elif a.phase == "eval":
                from neural_mri.eval.benchmark_v2 import evaluate

                if cfg.get("revision") == 21:
                    from neural_mri.eval.benchmark_v21 import evaluate
                evaluate(bb, cfg, bank)
            else:
                import uvicorn

                from neural_mri.models.runtime_v2 import Observatory
                from neural_mri.server.app_v2 import app_for

                cals = {
                    k: load_cal(cfg, k)
                    for k in ("base", "v1", "v2", "v21")
                    if (cfg["out"] / f"{k}.npz").exists()
                }
                uvicorn.run(
                    app_for(Observatory(bb, cfg, bank, cals)),
                    host="127.0.0.1",
                    port=a.port,
                    log_level="warning",
                )
        del bb
        cleanup()

    if a.phase == "refine":
        from neural_mri.eval.report_v21 import publish

        subprocess.run(cmd + ["verify"] + opts, check=True)
        run = json.loads((cfg["out"] / "first_pass" / "run.json").read_text())
        run["seconds"] += time.monotonic() - phase_start
        (cfg["out"] / "run.json").write_text(json.dumps(run))
        publish(cfg)


if __name__ == "__main__":
    main()
