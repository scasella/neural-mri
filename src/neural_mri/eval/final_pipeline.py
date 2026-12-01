"""Single-resident Metal fit, evaluation, archive audit and live HTTP/WebSocket verification."""

import json
import time
import sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from neural_mri.models.loader import MemoryGuard, Backbone, seed_all
from neural_mri.models.metal_memory import release_inference_memory
from neural_mri.models.steering_v2_2 import fingerprint
from neural_mri.eval.frozen_pipeline import dump
from neural_mri.eval.final_fit import fit, load
from neural_mri.eval.frozen_report import verify_manifest
from neural_mri.models.epistemic_mri_v2_3 import lookahead
from neural_mri.schemas.panels_frozen import development

ROOT = Path(__file__).resolve().parents[3]


def archives():
    paths = [
        "primary_4b_v2_1/archive_before.sha256",
        "primary_4b_v2_2_frozen/archive_v2_1.sha256",
        "primary_4b_v2_3_final/archive_v2_2_frozen.sha256",
    ]
    return {p: verify_manifest(ROOT / "artifacts" / p) for p in paths}


def smoke_ready():
    out = ROOT / "artifacts/smoke_0p6b_v2_3_final"
    m = json.loads((out / "metrics_v23.json").read_text())
    latency = json.loads((out / "calibration.json").read_text())["latency"]
    if np.median(latency) >= 0.150 or any(
        g[mode]["degenerate"]
        for g in m["groups"].values()
        for mode in ("linear", "audit")
    ):
        raise RuntimeError(
            "Smoke precondition failed: check measured latency and both guard modes."
        )


def run(cfg, phase, port, start):
    from neural_mri.server.final import FinalObservatory
    from neural_mri.server.frozen import serve
    from neural_mri.eval.frozen_assays import assess
    from neural_mri.eval.final_assays import (
        room,
        masks,
        guard_assay,
        paired,
        historical_panel,
    )
    from neural_mri.eval.final_report import publish

    out = cfg["out"]
    cfg["recover"] = phase == "resume"
    if phase == "report":
        return publish(cfg)
    if phase not in ("fit", "eval", "all", "serve", "verify", "resume"):
        raise ValueError("v2.3 supports all, fit, eval, verify, report and serve")
    if phase == "all":
        import subprocess

        proof = ROOT / "artifacts" / "primary_4b_v2_3_final" / "properties.xml"
        if not proof.exists():
            proof.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--junitxml", str(proof)],
                cwd=ROOT,
                check=True,
            )
    if phase == "all" and cfg["name"].startswith("primary"):
        smoke_ready()
    before_archives = archives()
    seed_all(cfg["seed"])
    timings = {}

    def stage(name, fn):
        t = time.monotonic()
        print(name, flush=True)
        r = fn()
        release_inference_memory()
        timings[name] = time.monotonic() - t
        dump(out / ("stages_" + phase + ".json"), timings)
        return r

    with (
        MemoryGuard(
            out / f"profile_{phase}.json", 10_500_000_000, allocator_reserve=0
        ) as monitor,
        threadpool_limits(2),
    ):
        bb = stage("load", lambda: Backbone(cfg))
        if (
            next(bb.model.parameters()).device.type != "mps"
            or next(bb.model.parameters()).dtype != torch.bfloat16
        ):
            raise RuntimeError("Expected frozen native BF16 Metal weights")
        params = list(bb.model.named_parameters())
        if phase not in ("verify", "serve"):
            before = stage("sha_before", lambda: fingerprint(params))
            old = json.loads(
                (out.parent / cfg["frozen_prior"] / "backbone.json").read_text()
            )
            if before != old["sha256_after"]:
                raise ValueError(
                    "Resident backbone differs from the previous verified checkpoint"
                )
            dump(
                out / f"backbone_entry_{phase}.json",
                dict(sha256=before, snapshot=bb.source),
            )
        dec, g, policy = stage(
            "fit_or_load",
            lambda: fit(bb, cfg) if phase in ("all", "fit") else load(bb, cfg),
        )
        rt = FinalObservatory(dec, g, policy, cfg)
        if phase in ("all", "eval", "resume"):
            ps = [development()[0]["prompt"]]

            def equivalence():
                a = lookahead(bb, ps, retain=True)
                b = lookahead(bb, ps, cached=False, retain=True)
                native = lookahead(bb, ps, fused=False, retain=True)
                gap = (a.logits.float() - b.logits.float()).abs()
                return dict(
                    native_cache_logits_equal=torch.equal(a.logits, native.logits),
                    native_cache_ids_equal=torch.equal(a.ids, native.ids),
                    native_cache_max_abs=float(
                        (a.logits.float() - native.logits.float()).abs().max()
                    ),
                    ids_equal=torch.equal(a.ids, b.ids),
                    logits_equal=torch.equal(a.logits, b.logits),
                    max_abs=float(gap.max()),
                    fraction_equal=float((gap == 0).float().mean()),
                )

            m = dict(cache_check=stage("cache_equivalence", equivalence))
            for s in ("body", "anesthesia"):
                if phase == "resume" and (out / f"assay_{s}.json").exists():
                    m.update(
                        json.loads((out / f"assay_{s}.json").read_text())["metrics"]
                    )
                else:
                    m.update(stage(s, lambda: assess(dec, cfg, g, policy, s)))
            m.update(stage("mask_triggers", lambda: masks(dec, cfg)))
            # Bound the number of Metal graph shapes across the longer decode panels.
            # All six checkpoints use the same left padding and identical token masks.
            bb.batch_alignment = 32 if cfg["name"].startswith("primary") else None
            if phase == "resume" and (out / "room.json").exists():
                rr = json.loads((out / "room.json").read_text())
                m.update(
                    {
                        "room_" + q: np.mean(
                            [r["correct"] for r in rr if r["query"] == q]
                        )
                        for q in ("agent", "world")
                    }
                )
            else:
                m.update(stage("room", lambda: room(dec, cfg)))
            m.update(stage("epistemic", lambda: guard_assay(dec, g, policy, cfg)))
            m["pairs"] = stage("pairs", lambda: paired(dec, cfg, g))
            dump(out / "metrics_v23.json", m)
            stage("six_checkpoint_panel", lambda: historical_panel(rt, cfg))
        if phase in ("verify", "serve", "all", "resume"):
            stage(
                "ui",
                lambda: serve(
                    dec, g, policy, cfg, port, verify=phase != "serve", rt=rt
                ),
            )
        if phase not in ("verify", "serve"):
            after = stage("sha_after", lambda: fingerprint(params))
            if before != after:
                raise RuntimeError("Backbone SHA changed")
            dump(
                out / "backbone.json",
                dict(
                    before=before,
                    after=after,
                    snapshot=bb.source,
                    parameters=bb.base_parameters,
                ),
            )
        proof = archives()
        assert proof == before_archives
        dump(out / "archives.json", proof)
        monitor.sample()
        dump(
            out / f"timing_{phase}.json",
            dict(
                seconds=time.monotonic() - start,
                peak_bytes=monitor.peak,
                stages=timings,
            ),
        )
    if phase == "all":
        publish(cfg)
