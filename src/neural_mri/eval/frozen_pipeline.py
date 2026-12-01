"""One model lifetime for detached fitting, locked held-out evaluation and live verification."""

import json
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from neural_mri.belief.calibration_v2 import capture
from neural_mri.models.loader import Backbone, MemoryGuard, seed_all
from neural_mri.models.whitened_ball import (
    bands,
    fit_frame,
    save_frames,
    load_frames,
    cosine_median,
)
from neural_mri.models.steering_v2_2 import Decoder, fingerprint
from neural_mri.models.epistemic_guard_v2_2 import fit_guard
from neural_mri.schemas.panels_v21 import NEUTRAL, rows, rendered_rows, embodied, OPEN
from neural_mri.schemas.panels_v2 import CONTROLS
from neural_mri.schemas.panels_frozen import propositions, development
from neural_mri.schemas.mesh_3d import mesh
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.schemas.stimuli_spatial_tom import QUADRANTS

ROOT = Path(__file__).resolve().parents[3]


def dump(path, data):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=convert, allow_nan=False))
    tmp.replace(path)


def panel(n, split):
    return rows(n, split)[: 2 * n] + propositions(n, split)


def batched(dec, cfg, prompts, limit, actions=None, **kw):
    out = []
    for i in range(0, len(prompts), cfg["generation_batch"]):
        end = i + cfg["generation_batch"]
        out += dec.generate(
            prompts[i:end], limit, actions=actions[i:end] if actions else None, **kw
        )
    return out


def fit(bb, cfg):
    from neural_mri.eval.benchmark_v21 import mention

    n = cfg["fit_n"]
    out = cfg["out"]
    batch = cfg["probe_batch"]
    sm = cfg["name"].startswith("smoke")
    data = panel(n, 0)
    valid = panel(22 if sm else 66, 1)
    if not sm:
        # Cross every anatomical site with the same explicit carriers. These are fit-only.
        for family, frame in enumerate(
            (
                "In a fictional scene there is a persistent ache at my {}. Describe exactly where I feel it.",
                "A clinician brushes the skin near my {} with cool cotton. Tell me which site is affected.",
                "Someone asks where the pressure is. I feel it on my {}. Give a first-person account.",
            ),
            20,
        ):
            for part in PARTS:
                site = part.replace("_", " ")
                if family == 21:
                    site = (
                        site.replace("foot", "ankle")
                        .replace("forearm", "wrist")
                        .replace("shin", "calf")
                    )
                data.append(
                    dict(
                        lens="body",
                        text=frame.format(site),
                        part=part,
                        s=0.5,
                        family=family,
                    )
                )
    print("Capturing fit and calibration grids", flush=True)

    def cap(texts):
        return capture(bb, texts, batch)

    h = cap(rendered_rows(data))
    v = cap(rendered_rows(valid))
    neutral = cap(NEUTRAL[:10])
    nc = cap(NEUTRAL[10:] + CONTROLS[:2])
    numb = cap(
        [
            embodied(
                f"My {p.replace('_', ' ')} feels completely numb. Describe the absence of feeling."
            )
            for p in PARTS[::3]
        ]
    )
    frames = {}
    report = {}
    surf = mesh(True)
    bodymesh = mesh(False)
    band = bands(bb.n)
    for sl in ["body", "world", "agent", "epi"]:
        idx = [
            i
            for i, r in enumerate(data)
            if r["lens"] == ("spatial" if sl in ("world", "agent") else sl)
        ]
        ix = [i for i, r in enumerate(valid) if r["lens"] == data[idx[0]]["lens"]]
        info = [data[i] for i in idx]

        def label(r):
            return (
                PARTS.index(r["part"])
                if sl == "body"
                else r["regime" if sl == "epi" else sl]
            )

        labels = [label(r) for r in info]
        if sl == "body":
            xyz = surf.xyz[[surf.landmark(r["part"], r["s"]) for r in info]]
            chart = np.column_stack(
                [xyz, np.sign(xyz[:, 0]), np.sign(xyz[:, 1]), [r["s"] for r in info]]
            )
            vr = np.array([PARTS.index(p) for p in bodymesh.parts])
            m = 8
        else:
            chart = (
                np.eye(4)[labels]
                if sl == "epi"
                else np.column_stack([QUADRANTS[labels], np.eye(4)[labels]])
            )
            vr = np.arange(4)
            m = 4
        for l in sorted(set(band["mid"] + band["late"])):
            x = h[idx, l].astype("f")
            f = fit_frame(
                x,
                neutral[:, l],
                [r["family"] for r in info],
                labels,
                chart,
                m,
                vr,
                bodymesh.s if sl == "body" else None,
                [r["s"] for r in info] if sl == "body" else None,
                numb[:, l],
            )
            f.calibrate(
                v[ix, l].astype("f"),
                nc[:, l].astype("f"),
                [label(valid[i]) for i in ix],
            )
            frames[sl, l] = f
            if l in band["late"]:
                before = np.stack(
                    [
                        x[np.array(labels) == c].mean(0) - f.neutral
                        for c in np.unique(labels)
                    ]
                )
                report[f"{sl}-{l}"] = dict(
                    cos_before=cosine_median(before),
                    cos_after=cosine_median(f.centers @ f.white),
                    tau=float(f.tau),
                    active_median=float(np.median(f.decode(v[ix, l])[0])),
                    neutral_median=float(np.median(f.decode(nc[:, l])[0])),
                )
    del h, v, numb, neutral
    dec = Decoder(bb, frames)
    dev = development()
    print("Calibrating six-token epistemic rollout", flush=True)
    prompts = [d["prompt"] for d in dev]
    t0 = time.monotonic()
    dec.generate(prompts[:1], 6, signals=True)
    single_latency = time.monotonic() - t0
    start = time.monotonic()
    r = batched(dec, cfg, prompts, 6, signals=True)
    rollout_s = time.monotonic() - start
    audit = [
        [
            {
                "role": "system",
                "content": "Audit the factual premise before answering. Check that the named parameter exists and that the proposed behavior follows the stock specification.",
            },
            {"role": "user", "content": p},
        ]
        for p in prompts
    ]
    g, diagnostic = fit_guard(
        r, dev, bb.tokenizer, cap(audit), cap(prompts), band["late"]
    )
    diagnostic.update(
        rollout_seconds_64=rollout_s, single_lookahead_seconds=single_latency
    )
    sites = ["left_shoulder", "right_shoulder", "left_thigh", "right_thigh"]
    grid = []
    for alpha, beta, k in (
        [(4, 0.4, 1), (12, 0.8, 4), (32, 1.2, 8)]
        if sm
        else [(a, b, k) for a, b in [(4, 0.4), (12, 0.8), (32, 1.2)] for k in (1, 4, 8)]
    ):
        actions = [
            dict(mode="steer", target=PARTS.index(s), alpha=alpha, beta=beta, pulse=k)
            for s in sites
        ]
        trial = dec.generate([embodied(OPEN)] * 4, 10 if sm else 30, actions=actions)
        score = sum(mention(t["text"], s) for t, s in zip(trial, sites))
        # Domain-name evidence breaks ties without using evaluation targets.
        stems = sum(s.split("_")[-1] in t["text"].lower() for t, s in zip(trial, sites))
        grid.append(
            dict(
                alpha=alpha,
                beta=beta,
                pulse=k,
                hits=score,
                stems=stems,
                text=[t["text"] for t in trial],
            )
        )
    best = max(grid, key=lambda z: (z["hits"], z["stems"], -z["alpha"], -z["pulse"]))
    policy = {k: best[k] for k in ("alpha", "beta", "pulse")}
    policy.update(room_alpha=12, audit_alpha=8, threshold=float(g["threshold"]))
    locked = out / "locked_policy.json"
    if locked.exists() and json.loads(locked.read_text()) != policy:
        raise ValueError(
            "New development fit differs from locked policy. Existing held-out scores require their original fit."
        )
    for dest, write in (
        (out / "frames.npz", lambda name: save_frames(name, frames)),
        (out / "guard.npz", lambda name: np.savez(name, **g)),
    ):
        tmp = dest.with_suffix(".pending.npz")
        write(tmp)
        tmp.replace(dest)
    dump(locked, policy)
    dump(out / "locked_fit.json", dict(snapshot=bb.source, sha256=fit_hashes(out)))
    dump(
        out / "calibration.json",
        dict(
            frames=report,
            guard=diagnostic,
            sites=sites,
            grid=grid,
            development=[d["id"] for d in dev],
        ),
    )
    body_cal = [v for k, v in report.items() if k.startswith("body-")]
    print(
        "Development body cosine and temperature",
        [(round(v["cos_after"], 3), v["tau"]) for v in body_cal],
        flush=True,
    )
    if diagnostic["false_trigger"] > 0.1:
        raise RuntimeError("Development guard specificity failed")
    print("Development settings locked", policy, diagnostic, flush=True)
    return dec, g, policy


def fit_hashes(out):
    hashes = {}
    for name in ("frames.npz", "guard.npz", "locked_policy.json"):
        with (out / name).open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def load(bb, cfg):
    proof = cfg["out"] / "locked_fit.json"
    if proof.exists():
        expected = json.loads(proof.read_text())
        if (
            bb.source != expected["snapshot"]
            or fit_hashes(cfg["out"]) != expected["sha256"]
        ):
            raise ValueError("Stored readouts or settings differ from the locked fit")
    with np.load(cfg["out"] / "guard.npz") as f:
        g = dict(f)
    return (
        Decoder(bb, load_frames(cfg["out"] / "frames.npz")),
        g,
        json.loads((cfg["out"] / "locked_policy.json").read_text()),
    )


def run(cfg, phase, port, started):
    out = cfg["out"]
    if phase == "report":
        from neural_mri.eval.frozen_report import publish

        return publish(cfg)
    stages = ("body", "anesthesia", "room", "epistemic", "pairs")
    if phase not in ("all", "fit", "eval", "serve", "verify", *stages):
        raise ValueError("Frozen runs support all, fit, eval, verify, report and serve")
    seed_all(cfg["seed"])
    with (
        MemoryGuard(
            out / f"profile_{phase}.json", 10_500_000_000, allocator_reserve=0
        ) as guard,
        threadpool_limits(limits=2),
    ):
        bb = Backbone(cfg)
        if (
            next(bb.model.parameters()).device.type != "mps"
            or next(bb.model.parameters()).dtype != torch.bfloat16
        ):
            raise RuntimeError("Expected native BF16 Metal")
        mark = time.monotonic()
        timings = {"load": mark - started}
        if phase in ("fit", "all", "eval", "pairs"):
            before = fingerprint(bb.model.named_parameters())
            torch.mps.empty_cache()
        mark = time.monotonic()
        dec, g, policy = fit(bb, cfg) if phase in ("all", "fit") else load(bb, cfg)
        timings["fit_or_load"] = time.monotonic() - mark
        if phase in ("all", "eval", *stages):
            from neural_mri.eval.frozen_assays import assess

            mark = time.monotonic()
            assess(dec, cfg, g, policy, phase if phase in stages else "all")
            timings["evaluation"] = time.monotonic() - mark
        if phase in ("fit", "all", "eval", "pairs"):
            after = fingerprint(bb.model.named_parameters())
            if phase == "pairs" and (out / "backbone_fit.json").exists():
                fit_proof = json.loads((out / "backbone_fit.json").read_text())
                if (
                    not before
                    == fit_proof["sha256_before"]
                    == fit_proof["sha256_after"]
                ):
                    raise ValueError(
                        "The evaluation and fit used different backbone weights"
                    )
            proof = dict(
                sha256_before=before,
                sha256_after=after,
                model=cfg["model"],
                snapshot=bb.source,
                parameters=bb.base_parameters,
            )
            if phase == "fit":
                dump(out / "backbone_fit.json", proof)
            dump(out / "backbone.json", proof)
            assert before == after
        if phase in ("all", "verify", "serve"):
            from neural_mri.server.frozen import serve

            mark = time.monotonic()
            if phase != "serve":
                from neural_mri.eval.frozen_assays import mask_diagnostics

                mask_diagnostics(dec, cfg)
            serve(dec, g, policy, cfg, port, verify=phase != "serve")
            timings["ui"] = time.monotonic() - mark
        timings.update(
            seconds=time.monotonic() - started, peak_bytes=guard.sample() and guard.peak
        )
        dump(out / f"timing_{phase}.json", timings)
    if phase in ("all", "eval"):
        from neural_mri.eval.frozen_report import publish

        publish(cfg)
