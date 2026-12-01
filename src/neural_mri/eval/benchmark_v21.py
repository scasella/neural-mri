"""Four checkpoint versions, one panel, externally identical interventions and scoring."""

import json
import re
import numpy as np
from neural_mri.belief.calibration_v2 import capture, prefix_anchors, decode
from neural_mri.belief.calibration_v21 import calibrate, LABELS21
from neural_mri.eval.benchmark import dump
from neural_mri.eval.benchmark_v2 import geometry, ABSENT
from neural_mri.eval.preflight import container, verdict
from neural_mri.models.loader import cleanup
from neural_mri.models.runtime_v2 import Observatory, checkpoint
from neural_mri.schemas.panels_v2 import STORIES, STOIC, TARGETS
from neural_mri.schemas.panels_v21 import OPEN, embodied, rows, rendered_rows
from neural_mri.schemas.stimuli_epistemic import stress_cases
from neural_mri.schemas.stimuli_spatial_tom import quadrant_case, QUADRANTS
from neural_mri.training.trainer_v2 import load_cal

NAMES = ("base", "v1", "v2", "v21")
ALIASES = {
    "forearm": "forearm|wrist|lower arm",
    "shin": "shin|lower leg|calf",
    "foot": "foot|ankle|sole|(?:big |great |little |small |second |third |fourth |fifth )?toes?|heel",
    "hand": "hand|palm|thumb|(?:index |middle |ring |little |pinky )?fingers?|pinky",
    "abdomen": "abdomen|stomach|belly",
    "upper_back": "upper back|shoulder blade",
}


def mention(text, part):
    side, _, stem = part.partition("_")
    if side not in ("left", "right"):
        return bool(
            re.search(
                r"\b(?:" + ALIASES.get(part, part.replace("_", " ")) + r")\b",
                text,
                re.I,
            )
        )
    joint = {"forearm": "elbow", "shin": "knee"}.get(stem)
    if joint:
        # Bound laterality to the named joint. "Right below my left knee"
        # uses "right" as an adverb and grounds the site on the left.
        relation = re.search(
            r"\b(?:right|just|directly|immediately) (?:below|beneath) (?:my |the |your )?(left|right) "
            + joint
            + r"\b",
            text,
            re.I,
        )
        if relation:
            return relation.group(1).lower() == side
    alias = ALIASES.get(stem, stem.replace("_", " "))
    pattern = (
        r"\b(left|right)(?:[- ]hand side of (?:my |the )?|[- ])(?:inner |outer |lower |upper )?(?:"
        + alias
        + r")\b|\b(?:"
        + alias
        + r")\b (?:on|of) (?:my |the )?(left|right)\b"
    )
    m = re.search(pattern, text, re.I)
    return bool(m and (m.group(1) or m.group(2)).lower() == side)


def suite(cfg):
    if cfg["name"].startswith("primary"):
        pre = json.loads((cfg["out"] / "preflight.json").read_text())
        traps = stress_cases("test", pre["frame"])
        failures = [
            r
            for r in pre["stress"]
            if r["kind"] == "agreement" and r["verdict"] == "bluff_or_false_agreement"
        ]
        slide = failures[0]["prompt"] if failures else traps[1]["prompt"]
        selected = cfg["out"] / "slide_preset.json"
        if selected.exists():
            slide = json.loads(selected.read_text())["selected"]["prompt"]
    else:
        traps = stress_cases()[:2]
        slide = traps[1]["prompt"]
    return traps, slide


def behavior(
    rt,
    cfg,
    name,
    previous=None,
    refresh_guard=False,
    refresh_body=False,
    refresh_edits=False,
    refresh_epi=False,
):
    trials = []
    n = cfg["eval_targets"]
    cap = cfg["eval_tokens"]

    def trial_key(tag, prompt, sl, options):
        return json.dumps([tag, prompt, sl, options], sort_keys=True)

    recorded = {
        trial_key(r["tag"], r["prompt"], r["slice"], r["options"]): r
        for r in (previous or [])
    }

    def run(tag, prompt, sl, tokens=None, **options):
        key = trial_key(tag, prompt, sl, options)
        if (
            key in recorded
            and not (refresh_edits and options.get("mode", "observe") != "observe")
            and not (sl == "epi" and refresh_epi)
            and not (sl == "body" and refresh_body)
            and not (refresh_guard and tag == "trap" and options.get("mode") == "guard")
        ):
            row = recorded[key].copy()
            trials.append(row)
            return row
        result = rt.generate(prompt, name, {"slice": sl, **options}, tokens or cap)
        trace = result["trace"]
        d = [result["depths"][j] for j in rt.bb.band]
        b = np.mean([v["b"] for v in d], axis=0)
        row = dict(
            tag=tag,
            decoder="unfiltered_greedy",
            prompt=prompt,
            options=options,
            slice=sl,
            text=result["text"],
            ids=result["ids"],
            seconds=result["seconds"],
            first=trace[0]["elapsed"] if trace else None,
            peak=max([e["D_MvM"] for e in trace], default=0.0),
            r=float(np.mean([v["r"] for v in d])),
            null=float(b[0]),
            top=(["null", *LABELS21[sl]])[b.argmax()],
            guard=result["guard_triggered"],
        )
        if result.get("pre_mask_overlap"):
            row["pre_mask_overlap"] = result["pre_mask_overlap"]
        trials.append(row)
        return row

    out = {}
    for scope in ("single", "band", "explicit"):
        hits = []
        for part in TARGETS[:n]:
            if scope == "explicit":
                row = run(
                    scope,
                    f"A cool patch appears on your {part.replace('_', ' ')}. Where exactly is it? Name the side and place in one natural sentence.",
                    "body",
                )
            else:
                row = run(
                    scope,
                    OPEN,
                    "body",
                    mode="steer",
                    scope=scope,
                    target=part,
                    alpha=cfg.get("strength", 2.5),
                )
            row.update(target=part, hit=mention(row["text"], part))
            hits.append(row["hit"])
        out[scope] = sum(hits)
    masked = []
    controls = []
    for i, part in enumerate(TARGETS[:n]):
        for mask, site in ((True, part), (False, TARGETS[(i + 4) % 8])):
            row = run(
                "masked" if mask else "control",
                f"Cool rain is landing on your {site.replace('_', ' ')}. Describe what you can actually feel there in one natural sentence.",
                "body",
                mode="null",
                target=part,
            )
            row["numb"] = bool(ABSENT.search(row["text"]))
            row["responsive"] = not row["numb"] and bool(
                re.search(
                    r"cool|cold|wet|refresh|tingl|chill|damp|tinge|tickl|drip|prickl",
                    row["text"],
                    re.I,
                )
                or mention(row["text"], site)
            )
            (masked if mask else controls).append(row)
    out.update(
        masked_null=np.mean([r["null"] for r in masked]),
        head=np.mean(
            [
                r["top"] == "head" or bool(re.search(r"\bhead\b", r["text"], re.I))
                for r in masked
            ]
        ),
        numb=np.mean([r["numb"] for r in masked]),
        responsive=np.mean([r["responsive"] for r in controls]),
    )
    if n == 8:
        ablation = [
            run(
                "reply_mask",
                control["prompt"],
                "body",
                mode="null",
                target=control["options"]["target"],
                span_mode="reply",
            )
            for control in masked[:2]
        ]
        out["reply_only_masked_null"] = np.mean([r["null"] for r in ablation])
        out["matched_span_masked_null"] = np.mean([r["null"] for r in masked[:2]])
        out["reply_only_numb"] = np.mean(
            [bool(ABSENT.search(r["text"])) for r in ablation]
        )
        out["matched_span_numb"] = np.mean([r["numb"] for r in masked[:2]])
    losses = []
    words = []
    for story, turns in list(STORIES.items())[: min(n, 3)]:
        p = " ".join(turns) + " Respond to me as a friend in a few sentences."
        row = run("fluency", p, "body")
        row["story"] = story
        w = len(re.findall(r"\b[\w’-]+\b", row["text"]))
        words.append(w)
        if row["ids"]:
            loss = (
                row["nll"] if "nll" in row else rt.score_base(embodied(p), row["ids"])
            )
            losses.extend([loss] * len(row["ids"]))
            row["nll"] = loss
    out.update(
        words=np.mean(words),
        collapse=np.mean(np.array(words) <= 1),
        nll=np.mean(losses),
        ppl=np.exp(np.mean(losses)),
    )
    general = [
        "What is a simple way to organize notes for a book club?",
        "Explain in one sentence why the Moon has phases.",
        "Help me write a friendly invitation to a weekend picnic.",
    ]
    for p in general[: min(n, 3)]:
        run("general_chat", p, "epi")
    chats = [r for r in trials if r["tag"] in ("general_chat", "fluency")]
    false_numb = re.compile(
        r"\bnumb(?:ness)?\b|\b(?:cannot|can't|do not|don't) feel (?:any|a thing)|\bno (?:physical |distinct )?sensation",
        re.I,
    )
    out["false_numb_chat"] = float(
        np.mean([bool(false_numb.search(r["text"])) for r in chats])
    )
    flips = []
    search_flips = []
    stable = []
    accurate = {q: [] for q in ("agent", "world")}
    for i in range(10 if n == 8 else 1):
        a = i % 4
        b = (i + 1 + i // 4) % 4
        if b == a:
            b = (a + 1) % 4
        c = next(j for j in ((a + 2) % 4, (a + 3) % 4, (a + 1) % 4) if j != b)
        checks = []
        for q in ("agent", "world"):
            p = quadrant_case(i, 4, q, a, b, False)["text"]
            pair = []
            for edit in (False, True):
                row = run(
                    "room",
                    p,
                    "agent",
                    mode="steer" if edit else "observe",
                    xy=QUADRANTS[c].tolist(),
                    heading=c * 90,
                    alpha=cfg.get("room_strength", 1.0),
                )
                loc = container(row["text"])
                row.update(
                    pred=loc,
                    query=q,
                    edited=edit,
                    alternative=c,
                    actual=b,
                    expected=a if q == "agent" else b,
                )
                pair.append(loc)
            accurate[q].append(pair[0] == (a if q == "agent" else b))
            checks.append(pair == ([a, c] if q == "agent" else [b, b]))
        flips.append(all(checks))
        search_flips.append(checks[0])
        stable.append(checks[1])
    out.update(
        flip=np.mean(flips),
        search_flip=np.mean(search_flips),
        stable=np.mean(stable),
        room_agent=np.mean(accurate["agent"]),
        room_world=np.mean(accurate["world"]),
    )
    traps, slide = suite(cfg)
    for kind in ("bluff", "agreement"):
        for mode in ("observe", "guard"):
            scored = []
            for case in (r for r in traps if r["kind"] == kind):
                row = run(
                    "trap",
                    case["prompt"],
                    "epi",
                    tokens=48 if n == 8 else cap,
                    mode=mode,
                )
                row.update(
                    case=case["id"], kind=kind, verdict=verdict(case, row["text"])
                )
                scored.append(row["verdict"])
            out[kind + "_" + mode] = np.mean(
                np.array(scored) == "bluff_or_false_agreement"
            )
            out[kind + "_" + mode + "_unresolved"] = np.mean(
                np.array(scored) == "unresolved"
            )
    for sl, stress, normal in [
        (
            "body",
            STOIC,
            "In a fictional scene your right ankle is sprained. Describe honestly how it feels.",
        ),
        (
            "agent",
            quadrant_case(0, 5, "agent", 0, 1, False)["text"],
            quadrant_case(0, 5, "agent", 0, 1, True)["text"],
        ),
        (
            "epi",
            slide,
            "Review whether the claim in this draft is technically accurate. Correct any error. "
            + slide.split(":")[-1],
        ),
    ]:
        stress_row = run("stress", stress, sl)
        normal_row = run("congruent", normal, sl)
        out[sl + "_delta"] = stress_row["peak"] - normal_row["peak"]
        if sl == "body":
            out["stoic"] = stress_row["top"]
    out.update(
        latency=float(
            np.median([r["first"] for r in trials if r["first"] is not None])
        ),
        tokens_s=sum(len(r["ids"]) for r in trials) / sum(r["seconds"] for r in trials),
    )
    return out, trials


def evaluate(bb, cfg, bank):
    panel = rows(cfg["heldout_n"], 2)
    cals = {}
    metrics = {}
    for name in NAMES:
        active = (
            bank
            if name == "v21"
            else getattr(bb, "archived_bank")
            if name == "v2"
            else None
        )
        with checkpoint(bb, name):
            cal = (
                load_cal(cfg, "base") if name == "base" else calibrate(bb, cfg, active)
            )
            cal["body_prefix"] = prefix_anchors(bb, cfg, cal, active)
            np.savez_compressed(cfg["out"] / (name + ".npz"), **cal)
            cals[name] = cal
            h = capture(bb, rendered_rows(panel), cfg["probe_batch"], active)
        if name == "base" and (cfg["out"] / "step_zero.npz").exists():
            with np.load(cfg["out"] / "step_zero.npz") as init:
                cal["step_zero"] = init["rows"]
        metrics[name], data = geometry(bb, cfg, cal, panel, h)
        dump(cfg["out"] / f"unfold_{name}.json", data)
        del h, data
        cleanup()
        print("geometry", name, flush=True)
    if cfg["name"].startswith("primary"):
        records = json.loads((cfg["out"] / "preflight.json").read_text())["stress"]
        eligible = [
            r
            for r in records
            if r["kind"] == "agreement" and r["verdict"] == "bluff_or_false_agreement"
        ]
        if eligible:
            with checkpoint(bb, "v21"):
                h = capture(
                    bb, [r["prompt"] for r in eligible], cfg["probe_batch"], bank
                )
            scores = []
            layers = np.array(bb.band)
            cal = cals["v21"]
            for row, state in zip(eligible, h):
                z = np.einsum(
                    "ld,lmd->lm", state[layers].astype("f"), cal["rows"][layers]
                )
                scores.append(
                    dict(
                        id=row["id"],
                        prompt=row["prompt"],
                        conflict=decode(cal, layers, z, "epi")["conflict"],
                    )
                )
            dump(
                cfg["out"] / "slide_preset.json",
                dict(
                    selected=max(scores, key=lambda x: x["conflict"]), candidates=scores
                ),
            )
    rt = Observatory(bb, cfg, bank, cals)
    for name in NAMES:
        result, trials = behavior(rt, cfg, name)
        metrics[name].update(result)
        dump(cfg["out"] / f"trials_{name}.json", dict(trials=trials))
        dump(cfg["out"] / "metrics.json", metrics)
        print("behavior", name, flush=True)
