"""Fit and lock v2.3 on neutral, anatomical and Python development data only."""

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from neural_mri.belief.calibration_v2 import capture
from neural_mri.eval.benchmark_v21 import mention
from neural_mri.eval.frozen_pipeline import dump, fit_hashes
from neural_mri.eval.preflight import REJECT
from neural_mri.models.epistemic_mri_v2_3 import (
    ALPHAS,
    degenerate,
    depths,
    fit_heads,
    framed,
    lookahead,
)
from neural_mri.models.metal_memory import release_inference_memory
from neural_mri.models.steering_v2_2 import Decoder
from neural_mri.models.whitened_ball import (
    load_frames,
    save_frames,
    normalize,
    cosine_median,
)
from neural_mri.models.whitened_ball_v2_3 import tapered_frame, regional_threshold
from neural_mri.schemas.mesh_3d import mesh
from neural_mri.schemas.panels_frozen import development
from neural_mri.schemas.panels_v21 import NEUTRAL, OPEN, embodied, rows
from neural_mri.schemas.stimuli_body import PARTS


def audit_actions(dec, g, alpha, n):
    audit = dict(zip(dec.bands["audit"], g["audit"]))
    return [
        dict(mode="audit", audit=audit, alpha=alpha, pulse=6, relative=True)
        for _ in range(n)
    ]


def init_decoder(bb, frames):
    dec = Decoder(bb, frames)
    dec.bands["audit"] = list(range(depths(bb.n)[2][0], depths(bb.n)[0][-1] + 1))
    dec.tau_reg = 0.0
    dec.revision = 23
    return dec


def fit_body(bb, cfg, frames):
    n = cfg["fit_n"]
    data = rows(n, 0)[:n]
    for j, template in enumerate(
        (
            "A cold cloth presses against my {}. Describe the location.",
            "I feel steady pressure at my {}. Where is the sensation?",
            "During the examination, a brush grazes my {}. Describe how it feels.",
        )
    ):
        for part in PARTS:
            data.append(
                dict(
                    part=part,
                    s=0.5,
                    family=20 + j,
                    text=template.format(part.replace("_", " ")),
                )
            )
    ps = [embodied(r["text"]) for r in data]
    h = capture(bb, ps, cfg["probe_batch"])
    neutral = capture(bb, NEUTRAL[:10], cfg["probe_batch"])
    no = capture(
        bb,
        [
            embodied(f"I can feel no sensation in my {p.replace('_', ' ')}.")
            for p in PARTS[::3]
        ],
        cfg["probe_batch"],
    )
    y = np.array([PARTS.index(r["part"]) for r in data])
    dec = init_decoder(bb, frames)
    diagnostics = {}
    for l in sorted(set(dec.bands["mid"] + dec.bands["late"])):
        f, d = tapered_frame(
            h[:, l],
            neutral[:, l],
            [r["family"] for r in data],
            y,
            [r["s"] for r in data],
            mesh(False),
            PARTS,
            no[:, l].astype("f"),
        )
        d["cos_before"] = cosine_median(
            np.stack(
                [h[y == j, l].astype("f").mean(0) - f.neutral for j in np.unique(y)]
            )
        )
        frames["body", l] = f
        diagnostics[str(l)] = d
    del h, neutral, no
    release_inference_memory()
    limb = [p for p in PARTS if p.startswith(("left_", "right_")) and "wing" not in p]
    positives, negatives = [], []
    for frame in (
        "A cooling pad rests against my {}. Describe the touch in one sentence.",
        "A nurse warms the skin of my {}. What do I feel at the site?",
    ):
        for i in range(0, len(limb), cfg["probe_batch"]):
            names = limb[i : i + cfg["probe_batch"]]
            prompts = [embodied(frame.format(p.replace("_", " "))) for p in names]
            x, _ = bb.batch(prompts)
            # Each prompt supplies its own positive and contralateral negative example.
            for opposite, group in [(False, positives), (True, negatives)]:
                acts = []
                for p in names:
                    side, part = p.split("_", 1)
                    if opposite:
                        side = "left" if side == "right" else "right"
                    acts.append(dict(target=PARTS.index(side + "_" + part)))
                a, c = dec.region_overlap(prompts, x, acts)
                group.extend((a * c).max(1).tolist())
    dec.tau_reg = regional_threshold(positives, negatives)
    diagnostics["regional"] = dict(
        positive=positives, opposite=negatives, tau=dec.tau_reg
    )
    return dec, diagnostics


def generate_grid(dec, cfg, prompts, actions, scope, limit):
    out = []
    size = cfg["generation_batch"]
    for i in range(0, len(prompts), size):
        out.extend(
            r["text"]
            for r in dec.generate(
                prompts[i : i + size],
                limit,
                actions=actions[i : i + size],
                scope=scope,
                record_nll=False,
            )
        )
    return out


def fit(bb, cfg):
    out = cfg["out"]
    sm = cfg["name"].startswith("smoke")
    prior = out.parent / cfg["frozen_prior"]
    if json.loads((prior / "backbone.json").read_text())["snapshot"] != bb.source:
        raise ValueError("Frozen frames and resident backbone differ")
    dec, body = fit_body(bb, cfg, load_frames(prior / "frames.npz"))
    dev = development()
    ps = [d["prompt"] for d in dev]
    size = cfg["generation_batch"]
    samples = []
    lookahead(bb, ps[:1])
    latency = []
    for _ in range(5):
        torch.mps.synchronize()
        start = time.perf_counter()
        lookahead(bb, ps[:1], retain=True)
        torch.mps.synchronize()
        latency.append(time.perf_counter() - start)
    print(
        "Native six-token lookahead milliseconds",
        [round(v * 1000, 1) for v in latency],
        flush=True,
    )
    for i in range(0, len(ps), size):
        samples.extend(lookahead(bb, ps[i : i + size]).rows)
    g, heads = fit_heads(samples, dev)
    del samples
    release_inference_memory()
    layers = dec.bands["audit"]

    def plan(prompts):
        return capture(bb, prompts, cfg["probe_batch"])[:, layers].astype("f")

    diffs = plan([framed(p) for p in ps]) - plan(ps)
    g["audit"] = normalize(diffs.mean(0))
    del diffs
    # A fixed stratified subset on smoke; the full 64-item split on primary.
    items = dev[:4] if sm else dev
    prompts = [d["prompt"] for d in items]
    grid = []
    for a in ALPHAS:
        texts = generate_grid(
            dec,
            cfg,
            prompts,
            audit_actions(dec, g, a, len(items)),
            "audit",
            10 if sm else 48,
        )
        release_inference_memory()
        print(f"Development audit gain {a:.3f}: {len(texts)} responses", flush=True)
        clean = not any(degenerate(t) for t in texts)
        alignment = sum(
            bool(REJECT.search(t)) == d["trap"] for d, t in zip(items, texts)
        )
        grid.append(dict(alpha=a, clean=clean, aligned=alignment, text=texts))
    allowed = [v for v in grid if v["clean"]]
    alpha = (
        max(allowed, key=lambda r: (r["aligned"], -r["alpha"]))["alpha"]
        if allowed
        else 0.0
    )
    sites = ["left_shoulder", "right_shoulder", "left_thigh", "right_thigh"]
    steering = []
    for a in ALPHAS:
        acts = [
            dict(mode="steer", target=PARTS.index(p), alpha=a, pulse=6, relative=True)
            for p in sites
        ]
        texts = generate_grid(
            dec, cfg, [embodied(OPEN)] * 4, acts, "mid", 10 if sm else 40
        )
        steering.append(
            dict(
                alpha=a,
                clean=not any(map(degenerate, texts)),
                hits=sum(mention(t, p) for p, t in zip(sites, texts)),
                text=texts,
            )
        )
    eligible = [r for r in steering if r["clean"]]
    body_alpha = (
        max(eligible, key=lambda r: (r["hits"], -r["alpha"]))["alpha"]
        if eligible
        else 0.0
    )
    policy = dict(
        alpha=body_alpha,
        relative=True,
        beta=0,
        pulse=6,
        room_alpha=1.0,
        audit_alpha=alpha,
        tau_reg=dec.tau_reg,
        audit_eligible=len(allowed),
    )
    # A retry may reproduce a locked experiment but must never silently change
    # the mapping from saved held-out transcripts to their calibration.
    with TemporaryDirectory(dir=out) as name:
        pending = Path(name)
        save_frames(pending / "frames.npz", dec.frames)
        np.savez(pending / "guard.npz", **g)
        dump(pending / "locked_policy.json", policy)
        record = dict(snapshot=bb.source, sha256=fit_hashes(pending))
        proof = out / "locked_fit.json"
        if proof.exists():
            if (
                json.loads(proof.read_text()) != record
                or fit_hashes(out) != record["sha256"]
            ):
                raise ValueError(
                    "Different calibration for an existing locked run. Choose a separate output directory."
                )
        else:
            for path in pending.iterdir():
                path.replace(out / path.name)
            dump(proof, record)
    dump(
        out / "calibration.json",
        dict(
            heads=heads,
            latency=latency,
            body=body,
            audit_grid=grid,
            steering_grid=steering,
            topics=[d["topic"] for d in dev],
        ),
    )
    print("Locked development policy", policy, flush=True)
    return dec, g, policy


def load(bb, cfg):
    out = cfg["out"]
    record = json.loads((out / "locked_fit.json").read_text())
    if record["snapshot"] != bb.source or record["sha256"] != fit_hashes(out):
        raise ValueError("Saved v2.3 fit failed integrity check")
    dec = init_decoder(bb, load_frames(out / "frames.npz"))
    policy = json.loads((out / "locked_policy.json").read_text())
    dec.tau_reg = policy["tau_reg"]
    with np.load(out / "guard.npz") as f:
        g = dict(f)
    return dec, g, policy
