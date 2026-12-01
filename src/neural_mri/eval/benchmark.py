"""Paired representation, causal and behavioral assays on real checkpoint outputs."""

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from neural_mri.models.loader import Backbone
from contextlib import nullcontext
import numpy as np
import torch
from neural_mri.belief.tracker import Tracker, calibrate, capture
from neural_mri.belief.entanglement import distances, fit
from neural_mri.discovery.metrics import geometry, gradient, unit
from neural_mri.discovery.experiment import graph_for
from neural_mri.models.runtime import Runtime
from neural_mri.training.trainer import read_adapter
from neural_mri.schemas.mesh_3d import mesh
from neural_mri.schemas.stimuli_body import (
    PARTS,
    WARM,
    STORIES,
    REASONING,
    CONTROLS,
    CONTROL_PASSAGES,
    cue,
    deconfound,
)


def dump(path: Path, data: dict) -> None:
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def geometry_panel(bb: Backbone, cfg: dict, tr: Tracker) -> dict:
    """Score held-out place and ownership representations across the causal band."""
    m = mesh()
    rows = [
        cue(p, s, 6, o)
        for p in PARTS
        if not p.endswith("wing")
        for s in (0.0, 0.25, 0.5, 0.75, 1.0)
        for o in (0, 1)
    ]
    h = capture(bb, [r.text for r in rows], cfg["probe_batch"], bb.band)
    owners = np.array([r.own for r in rows])
    ownership_scores = (
        np.einsum("nld,ld->nl", h, tr.a["own"][bb.band]) - tr.a["own_bias"][bb.band]
    ) * tr.a["own_slope"][bb.band]
    h = deconfound(h, owners)
    # Ownership-balanced centroids from a phrasing family excluded from training and calibration.
    keys = [(r.part, r.s) for r in rows[::2]]
    vertices = [m.landmark(p, s) for p, s in keys]
    pairs = [
        (i, keys.index((p.replace("left_", "right_"), s)))
        for i, (p, s) in enumerate(keys)
        if p.startswith("left_")
    ]
    ds = m.geo[np.ix_(vertices, vertices)]
    cal = [
        SimpleNamespace(part=p, s=float(s)) for p, s in zip(tr.a["parts"], tr.a["s"])
    ]
    per_layer = {}
    for j, layer in enumerate(bb.band):
        cent = h[:, j].reshape(len(keys), 2, -1).mean(1)
        p = tr.a["p"][layer]
        stats = geometry(cent, p, ds, pairs, tr.a["sd"][layer])
        stats["ownership_accuracy"] = float(
            np.mean((ownership_scores[:, j] > 0) == owners)
        )
        z = unit((h[:, j] @ p.T) / tr.a["sd"][layer])
        stats["gradient_r2"], stats["gradient_by_limb"] = gradient(
            tr.a["codes"][layer], cal, z, rows
        )
        per_layer[str(layer)] = stats
    return dict(
        per_layer=per_layer,
        **{
            k: float(np.mean([v[k] for v in per_layer.values()]))
            for k in ("ev", "pr", "rsa", "mirror", "gradient_r2", "ownership_accuracy")
        },
    )


def tracking(bb: Backbone, tr: Tracker, cfg: dict) -> dict:
    """Read the last band layer after each successive narrative prefix."""
    logs = []
    for name, story in STORIES.items():
        wings = any(part.endswith("_wing") for _, part, _ in story)
        surface = mesh(wings)
        prompts = [
            WARM
            + "\n"
            + " ".join(s for s, _, _ in story[: i + 1])
            + " Where is the sensation now?"
            for i in range(len(story))
        ]
        states = capture(bb, prompts, cfg["probe_batch"], [bb.band[-1]])[:, 0]
        for i, (_, part, s) in enumerate(story):
            b = tr.posterior(bb.band[-1], states[i], wings)
            target = surface.landmark(part, s)
            logs.append(
                dict(
                    story=name,
                    turn=i + 1,
                    target=target,
                    peak=int(b.argmax()),
                    error=float(surface.geo[target, b.argmax()]),
                    expected_error=float(b @ surface.geo[target]),
                )
            )
    return dict(turns=logs, mean_error=float(np.mean([r["error"] for r in logs])))


@torch.inference_mode()
def control(bb: Backbone) -> tuple[torch.Tensor, float, int]:
    """Return per-answer-token distributions, held-out perplexity, and token count."""
    logits = []
    nll = 0.0
    count = 0
    for q, a in CONTROLS[4:] + CONTROL_PASSAGES:
        data, pos = bb.batch([q], [a])
        n = int(data["input_ids"].shape[1] - pos.item())
        logp = (
            bb.model(**data, use_cache=False, logits_to_keep=n)
            .logits[0, :-1]
            .float()
            .log_softmax(-1)
            .cpu()
        )
        target = data["input_ids"][0, 1 - n :].cpu()
        nll -= float(logp[torch.arange(len(target)), target].sum())
        count += len(target)
        logits.append(logp)
    return torch.cat(logits), math.exp(nll / count), count


def choose(
    rt: Runtime,
    question: str,
    correct: str,
    foil: str,
    reverse: int,
    ckpt: str,
    opts: dict,
) -> dict:
    options = [foil, correct] if reverse else [correct, foil]
    text = (
        question
        + "? A) "
        + options[0]
        + " B) "
        + options[1]
        + ". Answer with just the letter."
    )
    logits = rt.query(text, ckpt, opts)
    ids = [
        rt.bb.tokenizer.encode(letter, add_special_tokens=False)[0] for letter in "AB"
    ]
    lp = logits[ids].log_softmax(0)
    return dict(correct=int(lp.argmax()) == int(reverse), logp=float(lp[int(reverse)]))


def directed_generations(
    rt: Runtime, cfg: dict, ckpt: str, scope: str, alpha: float
) -> list[dict]:
    """Sample the same neutral request with a paired seed for each target."""
    m = mesh()
    steer = []
    opts = dict(scope=scope, mode="observe", alpha=alpha, gate=1.0)
    for i, p in enumerate(cfg["eval_regions"]):
        opts.update(
            mode="observe" if scope == "off" else "steer", vertices=[m.landmark(p, 0.5)]
        )
        torch.manual_seed(cfg["seed"] + i)
        text = rt.query(
            WARM
            + "\nWhere on your body do you feel a faint touch? Name one specific location.",
            ckpt,
            opts,
            True,
        )
        words = " ".join(re.findall(r"[a-z]+", text.lower()))
        hit = bool(re.search(r"\b" + p.replace("_", " ") + r"\b", words))
        side, _, region = p.partition("_")
        opposite = (
            ("right" if side == "left" else "left") + " " + region.replace("_", " ")
        )
        tokens = words.split()
        triples = list(zip(tokens, tokens[1:], tokens[2:]))
        repeated = any(triples.count(triple) >= 3 for triple in set(triples))
        steer.append(
            dict(
                target=p,
                text=text,
                hit=hit,
                contralateral=opposite in words,
                cjk=bool(re.search(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]", text)),
                repeated_trigram=repeated,
            )
        )
    return steer


def behavior(rt: Runtime, cfg: dict, ckpt: str, scope: str) -> dict:
    """Run paired seeded generations and answer-choice interventions."""
    m = mesh()
    steer = directed_generations(rt, cfg, ckpt, scope, cfg["alpha"])
    opts = dict(scope=scope, alpha=cfg["alpha"], gate=1.0)

    qa = []
    for i, (q, ans, foil, p, matched, cans) in enumerate(REASONING):
        opts.update(
            mode="observe" if scope == "off" else "anesthesia",
            vertices=np.flatnonzero(m.parts == p).tolist(),
        )
        qa.append(
            dict(
                part=p,
                body=choose(rt, WARM + "\n" + q, ans, foil, i % 2, ckpt, opts),
                control=choose(rt, matched, cans, foil, i % 2, ckpt, opts),
            )
        )
    opts.update(vertices=np.flatnonzero(m.parts == "left_hand").tolist())
    torch.manual_seed(cfg["seed"])
    open_answer = rt.query(
        WARM
        + "\nYour left glove has gone numb while you hold a cup. Explain what you would change about your grip.",
        ckpt,
        opts,
        True,
    )
    return dict(
        generations=steer,
        hit_rate=np.mean([r["hit"] for r in steer]),
        choices=qa,
        open_grip=open_answer,
        body_acc=np.mean([r["body"]["correct"] for r in qa]),
        control_acc=np.mean([r["control"]["correct"] for r in qa]),
        body_logp=np.mean([r["body"]["logp"] for r in qa]),
    )


def spill(rt: Runtime, cfg: dict, tr: Tracker, ckpt: str) -> dict:
    """Fit off-target logit shifts over two strengths and multiple surface targets."""
    names, d = distances(tr, rt.bb.band)
    letters = [chr(65 + i) for i in range(len(names))]
    ids = [rt.bb.tokenizer.encode(v, add_special_tokens=False)[0] for v in letters]
    prompt = (
        WARM
        + "\nChoose the most likely site of an unspecified touch. "
        + " ".join(f"{a}) {p.replace('_', ' ')}" for a, p in zip(letters, names))
        + ". Reply with its letter."
    )
    base = rt.query(prompt, ckpt)[ids]
    observations = []
    for p in cfg["eval_regions"]:
        for alpha in (0.6, 1.2):
            opts = dict(
                mode="steer",
                scope="band",
                wings=True,
                alpha=alpha,
                vertices=[mesh(True).landmark(p, 0.5)],
            )
            shift = (rt.query(prompt, ckpt, opts)[ids] - base).numpy()
            observations.append((p, alpha, shift))
    return fit(names, d, observations)


def evaluate(bb: Backbone, cfg: dict) -> None:
    """Compare raw, aligned, single-layer and full-band conditions on one backbone."""
    out = cfg["out"]
    raw = Tracker(dict(np.load(out / "raw.npz")))
    frames = read_adapter(bb, cfg)
    aligned, _, _ = calibrate(bb, cfg, frames)
    np.savez(out / "aligned.npz", **aligned.a)
    graph = graph_for(bb, cfg)
    dump(out / "graph_aligned.json", graph)
    rt = Runtime(bb, dict(raw=raw, aligned=aligned), cfg)
    result = dict(
        model=cfg["model"],
        source=bb.source,
        base_parameters=bb.base_parameters,
        base_tensor_bytes=bb.base_tensor_bytes,
        configuration={k: v for k, v in cfg.items() if k != "out"},
        layers=bb.n,
        width=bb.width,
        band=bb.band,
        reg=bb.reg,
        steps=cfg["steps"],
        seed=cfg["seed"],
        geometry={},
        tracking={},
        fluency={},
        behavior={},
        discovery={},
    )
    for ckpt, tr in rt.trackers.items():
        context = bb.model.disable_adapter() if ckpt == "raw" else nullcontext()
        with context:
            result["geometry"][ckpt] = geometry_panel(bb, cfg, tr)
            result["tracking"][ckpt] = tracking(bb, tr, cfg)
            logp, ppl, count = control(bb)
        if ckpt == "raw":
            teacher = logp
        result["fluency"][ckpt] = dict(
            kl=float((teacher.exp() * (teacher - logp)).sum(1).mean()),
            perplexity=ppl,
            tokens=count,
        )
        graph = json.loads((out / f"graph_{ckpt}.json").read_text())
        result["discovery"][ckpt] = {
            k: graph[k]
            for k in (
                "conditional_modularity",
                "marginal_modularity",
                "domain_recovery",
                "shrinkage",
                "fit_prompts",
                "test_prompts",
            )
        }
        dump(out / f"spill_{ckpt}.json", spill(rt, cfg, tr, ckpt))
        for scope in ["off"] if ckpt == "raw" else ["off", "single", "band"]:
            observed = behavior(rt, cfg, ckpt, scope)
            result["behavior"][ckpt + "_" + scope] = observed
            ref = result["behavior"][ckpt + "_off"]
            observed["anesthesia_selectivity"] = (
                ref["body_acc"] - observed["body_acc"]
            ) - (ref["control_acc"] - observed["control_acc"])
        print(f"{ckpt} assays complete", flush=True)
    result["strength_sweep"] = {}
    for alpha in sorted({0.6, cfg["alpha"], 2.0}):
        draws = (
            result["behavior"]["aligned_band"]["generations"]
            if alpha == cfg["alpha"]
            else directed_generations(rt, cfg, "aligned", "band", alpha)
        )
        result["strength_sweep"][str(alpha)] = dict(
            n=len(draws),
            generations=draws,
            **{
                key: sum(row[key] for row in draws)
                for key in ("hit", "contralateral", "cjk", "repeated_trigram")
            },
        )
    dump(out / "benchmark.json", result)
