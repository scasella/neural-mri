"""Time the full Metal cycle across bounded model lifetimes."""

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STAGES = ("body", "anesthesia", "room", "epistemic", "pairs")


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def execute_cycle(cfg, phase, port, started):
    out = cfg["out"]
    stages = STAGES
    import subprocess, sys

    phases = (["fit"] if phase == "all" else []) + list(stages)
    profiles = {}

    def execute(which):
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_pipeline_v2.py"),
                which,
                "--config",
                str(ROOT / "configs" / cfg["config_file"]),
                "--port",
                str(port),
            ],
            cwd=ROOT,
            check=True,
        )
        profiles[which] = json.loads((out / f"profile_{which}.json").read_text())

    for which in phases:
        execute(which)
    metrics = {}
    trials = []
    for which in stages:
        packet = json.loads((out / f"assay_{which}.json").read_text())
        metrics.update(packet["metrics"])
        trials.extend(packet["trials"])
    dump(out / "metrics_v22.json", metrics)
    dump(out / "trials_v22.json", trials)
    if phase == "all":
        execute("verify")
    measured = dict(
        seconds=time.monotonic() - started,
        peak_bytes=max(p["peak_bytes"] for p in profiles.values()),
    )
    measured.update({which: p["seconds"] for which, p in profiles.items()})
    dump(out / f"timing_{phase}.json", measured)
    dump(
        out / f"profile_{phase}.json",
        dict(**measured, status="complete", sample_ms=50),
    )
    from neural_mri.eval.frozen_report import publish

    return publish(cfg)
