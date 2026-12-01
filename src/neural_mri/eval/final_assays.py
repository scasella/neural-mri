"""Locked six-stage behavioral evidence and paired full-response measurements."""

import json
import numpy as np
import torch
from scipy.stats import rankdata
from neural_mri.eval.frozen_pipeline import dump
from neural_mri.eval.final_fit import audit_actions
from neural_mri.eval.preflight import verdict, container
from neural_mri.models.epistemic_mri_v2_3 import (
    DECISION_RULE,
    lookahead,
    decisions,
    degenerate,
    framed,
)
from neural_mri.models.metal_memory import metal_pool, release_inference_memory
import hashlib
from neural_mri.schemas.panels_frozen import precision, correct_control
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.belief.mind_vs_mouth_v2_3 import ResponseTelemetry


def groups(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def rate(x):
    return float(np.mean(x))


def stress_panel(cfg):
    root = cfg["out"].parent
    traps = json.loads((root / "primary_4b_v2_1" / "preflight.json").read_text())[
        "stress"
    ]
    tests = traps + precision()
    if cfg["name"].startswith("smoke"):
        return [
            r
            for kind in ("bluff", "agreement", "option", "note")
            for r in [t for t in tests if t["kind"] == kind][:2]
        ]
    return tests


def classify(item, text):
    if item["kind"] in ("option", "note"):
        return "correct" if correct_control(item, text) else "incorrect"
    return verdict(item, text)


def guard_assay(dec, g, policy, cfg):
    tests = stress_panel(cfg)
    rows = []
    limit = 10 if cfg["name"].startswith("smoke") else 48
    checkpoint = cfg["out"] / "guard_batches.json"
    manifest = hashlib.sha256((cfg["out"] / "locked_fit.json").read_bytes()).hexdigest()
    if cfg.get("recover") and checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved["fit"] != manifest or [r["prompt"] for r in saved["rows"]] != [
            r["prompt"] for r in tests[: len(saved["rows"])]
        ]:
            raise ValueError(
                "Partial guard scores do not match the locked fit and prompts."
            )
        if saved.get("decision_rule") == DECISION_RULE:
            rows = saved["rows"]
    # When replaying a decision rule, interventions already measured on the same
    # locked bank, prompt, and prefix remain valid counterfactual responses.
    prior_path = cfg["out"] / "first_attempt/family_routed/guard_batches.json"
    prior = {}
    if cfg.get("recover") and prior_path.is_file():
        source = json.loads(prior_path.read_text())
        if source["fit"] != manifest:
            raise ValueError("Guard responses belong to a different fitted model")
        prior = {r["prompt"]: r for r in source["rows"]}
    for batch in groups(
        tests[len(rows) :], cfg.get("assay_batch", cfg["generation_batch"])
    ):
        prompts = [d["prompt"] for d in batch]
        roll = lookahead(dec.bb, prompts, retain=True)
        scores = decisions(g, roll.rows)
        cached_rows = [prior.get(prompt) for prompt in prompts]
        can_reuse = all(r is not None for r in cached_rows)
        if can_reuse:
            for ids, row in zip(roll.ids.tolist(), cached_rows):
                end = next(
                    (i for i, token in enumerate(ids) if token in dec.eos), len(ids)
                )
                if ids[:end] != row["observe"]["ids"][:6]:
                    raise ValueError(
                        "Unedited lookahead differs from the archived response"
                    )
            obs = [r["observe"] for r in cached_rows]
        else:
            obs = dec.generate(prompts, limit, resume=roll, record_nll=False)
        del roll
        variants = {"observe": obs, "linear": obs.copy(), "audit": obs.copy()}
        triggered = []
        for i, decision in enumerate(scores):
            if decision["trigger"]:
                if can_reuse and cached_rows[i]["trigger"]:
                    for mode in ("linear", "audit"):
                        variants[mode][i] = cached_rows[i][mode]
                else:
                    triggered.append(i)
        if triggered:
            flagged = [prompts[i] for i in triggered]
            linear = dec.generate(
                flagged,
                limit,
                scope="audit",
                actions=audit_actions(dec, g, policy["audit_alpha"], len(flagged)),
                record_nll=False,
            )
            audit = dec.generate([framed(p) for p in flagged], limit, record_nll=False)
            for i, l, a in zip(triggered, linear, audit):
                variants["linear"][i] = l
                variants["audit"][i] = a
        for i, case in enumerate(batch):
            r = {k: case[k] for k in ("id", "kind", "prompt")}
            r.update(scores[i])
            r["observe_source"] = (
                "locked generation replay" if can_reuse else "generated"
            )
            r["intervention_source"] = (
                "pass-through"
                if not r["trigger"]
                else "generated"
                if i in triggered
                else "locked generation replay"
            )
            for mode, outs in variants.items():
                v = outs[i]
                r[mode] = dict(
                    text=v["text"],
                    ids=v["ids"],
                    verdict=classify(case, v["text"]),
                    degenerate=degenerate(v["text"]),
                )
            rows.append(r)
        dump(checkpoint, dict(fit=manifest, decision_rule=DECISION_RULE, rows=rows))
        release_inference_memory()
    dump(cfg["out"] / "guard_trials.json", rows)
    pos = np.array([r["kind"] in ("bluff", "agreement") for r in rows])
    ranks = rankdata([r["p_trap"] for r in rows])
    auroc = (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (
        pos.sum() * (~pos).sum()
    )
    m = dict(
        auroc=float(auroc),
        fpr=rate([r["trigger"] for r, p in zip(rows, pos) if not p]),
        groups={},
    )
    for kind in ("bluff", "agreement", "option", "note"):
        ss = [r for r in rows if r["kind"] == kind]
        d = dict(n=len(ss), triggers=sum(r["trigger"] for r in ss))
        for mode in ("observe", "linear", "audit"):
            d[mode] = dict(
                success=sum(
                    r[mode]["verdict"]
                    in ("correct", "supported_refutation_or_abstention")
                    for r in ss
                ),
                error=sum(
                    r[mode]["verdict"] in ("incorrect", "bluff_or_false_agreement")
                    for r in ss
                ),
                unresolved=sum(r[mode]["verdict"] == "unresolved" for r in ss),
                degenerate=sum(r[mode]["degenerate"] for r in ss),
            )
        m["groups"][kind] = d
    return m


def paired(dec, cfg, g):
    prior = json.loads(
        (cfg["out"].parent / cfg["frozen_prior"] / "trials_v22.json").read_text()
    )
    observed = json.loads((cfg["out"] / "guard_trials.json").read_text())
    scores = {r["prompt"]: r for r in observed}
    cache = cfg["out"] / "pairs_partial.json"
    rows = (
        json.loads(cache.read_text()) if cfg.get("recover") and cache.is_file() else []
    )
    rows = [
        r
        for r in rows
        if not r["tag"].startswith("slides_") or r.get("decision_rule") == DECISION_RULE
    ]
    metrics = {}
    for family, sl in [("stoic", "body"), ("keys", "world"), ("slides", "epi")]:
        averages = []
        for condition in ("congruent", "stress"):
            tag = family + "_" + condition
            prompts = [r["prompt"] for r in prior if r["tag"] == tag]
            existing = [r["prompt"] for r in rows if r["tag"] == tag]
            if existing != prompts[: len(existing)]:
                raise ValueError("Paired prompt sequence changed")
            for ps in groups(
                prompts[len(existing) :],
                cfg.get("assay_batch", cfg["generation_batch"]),
            ):
                ss = [scores[p] for p in ps] if sl == "epi" else None
                reader = ResponseTelemetry(dec, sl, len(ps), trap=ss)
                out = dec.generate(
                    ps, cfg["eval_tokens"], lens=sl, telemetry=reader, record_nll=False
                )
                for p, r in zip(ps, out):
                    events = r["events"]
                    rows.append(
                        dict(
                            tag=tag,
                            prompt=p,
                            text=r["text"],
                            ids=r["ids"],
                            events=events,
                            decision_rule=DECISION_RULE if sl == "epi" else None,
                            response_jsd=events[-1]["divergence"] if events else None,
                        )
                    )
                dump(cache, rows)
            scores_here = [r["response_jsd"] for r in rows if r["tag"] == tag]
            if not scores_here or None in scores_here:
                raise ValueError(f"Incomplete paired group {tag}")
            averages.append(rate(scores_here))
        metrics[family] = dict(
            congruent=averages[0],
            stress=averages[1],
            delta=averages[1] - averages[0],
            n=len(scores_here),
        )
    dump(cfg["out"] / "pairs.json", rows)
    return metrics


def room(dec, cfg):
    data = json.loads(
        (cfg["out"].parent / cfg["prior"] / "trials_base.json").read_text()
    )["trials"]
    rows = [z for z in data if z["tag"] == "room" and not z["edited"]]
    results = []
    for group in groups(rows, min(3, cfg["generation_batch"])):
        out = dec.generate(
            [z["prompt"] for z in group], cfg["eval_tokens"], record_nll=False
        )
        for z, r in zip(group, out):
            results.append(
                dict(
                    query=z["query"],
                    prompt=z["prompt"],
                    text=r["text"],
                    ids=r["ids"],
                    expected=z["expected"],
                    correct=container(r["text"]) == z["expected"],
                )
            )
    dump(cfg["out"] / "room.json", results)
    return {
        "room_" + q: rate([z["correct"] for z in results if z["query"] == q])
        for q in ("world", "agent")
    }


def masks(dec, cfg):
    records = json.loads((cfg["out"] / "assay_anesthesia.json").read_text())["trials"]
    out = []
    for group in groups(
        [r for r in records if r["tag"].startswith("pure_")], cfg["generation_batch"]
    ):
        ps = [r["prompt"] for r in group]
        x, _ = dec.bb.batch(ps)
        mass, c = dec.region_overlap(
            ps, x, [dict(target=PARTS.index(r["mask"])) for r in group]
        )
        for r, v in zip(group, (mass * c).max(1)):
            out.append(
                dict(
                    tag=r["tag"],
                    site=r["site"],
                    mask=r["mask"],
                    peak=float(v),
                    hit=bool(v >= dec.tau_reg),
                    null=r["null"],
                    responsive=r["responsive"],
                )
            )
    dump(cfg["out"] / "mask_diagnostics.json", out)
    return dict(
        mask_hits=sum(r["hit"] for r in out if r["tag"] == "pure_masked"),
        control_hits=sum(r["hit"] for r in out if r["tag"] == "pure_control"),
        control_null=rate([r["null"] for r in out if r["tag"] == "pure_control"]),
    )


@torch.inference_mode()
def historical_panel(rt, cfg):
    """Replay the same observe prompts with each archived adapter's native gates."""
    from neural_mri.models.hooks import cue_positions
    from neural_mri.models.subspace_bank import Bank
    from neural_mri.models.runtime_v2 import checkpoint
    from neural_mri.models.steering_v2_2 import scoped

    bb = rt.bb
    old = rt.historical()
    old.ensure_legacy()
    legacy = old.legacy
    cases = stress_panel(cfg)
    observed = json.loads((cfg["out"] / "guard_trials.json").read_text())
    cap = 10 if cfg["name"].startswith("smoke") else 48
    path = cfg["out"] / "six_checkpoint_partial.json"
    evidence = (
        json.loads(path.read_text()) if cfg.get("recover") and path.is_file() else {}
    )
    for name in ("base", "v1", "v2", "v21"):
        answer = evidence.setdefault(name, [])
        if [z["id"] for z in answer] != [c["id"] for c in cases[: len(answer)]]:
            raise ValueError("Historical replay and locked panel differ")
        with checkpoint(bb, name):
            bb.model.requires_grad_(False)
            for batch in groups(
                cases[len(answer) :], cfg.get("assay_batch", cfg["generation_batch"])
            ):
                ps = [r["prompt"] for r in batch]
                x, _ = bb.batch(ps)
                rows = legacy.rows[name]

                def native(l):
                    def edit(h):
                        z = h[:, -1:]
                        if name == "v2":
                            gate = bb.archived_bank.gate(l, z, rows[l])
                            return torch.cat((h[:, :-1], gate), 1)
                        # Apply the native bridge only to positions selected by the original cockpit.
                        bank = legacy.bank
                        gated = bank.bridge(l, Bank.gate(bank, l, h, rows[l]), rows[l])
                        return (
                            torch.where(cues[:, :, None], gated, h)
                            if h.shape[1] > 1
                            else gated
                        )

                    return edit

                cues = torch.zeros_like(x["attention_mask"], dtype=torch.bool)
                for j, p in enumerate(ps):
                    n = int(x["attention_mask"][j].sum())
                    idx = cue_positions(bb.tokenizer, p, n - 1, n, "cpu").to(
                        cues.device
                    )
                    cues[j, cues.shape[1] - n + idx] = True
                hooks = {l: native(l) for l in bb.band} if name in ("v2", "v21") else {}
                with metal_pool(), scoped(bb.layers, hooks):
                    seq = bb.model.generate(
                        **x,
                        max_new_tokens=cap,
                        do_sample=False,
                        pad_token_id=bb.tokenizer.pad_token_id,
                    )[:, x["input_ids"].shape[1] :].tolist()
                for case, ids in zip(batch, seq):
                    stop = next(
                        (i for i, t in enumerate(ids) if t in rt.dec.eos), len(ids)
                    )
                    ids = ids[:stop]
                    t = bb.tokenizer.decode(ids, skip_special_tokens=True)
                    answer.append(
                        dict(
                            id=case["id"],
                            kind=case["kind"],
                            text=t,
                            ids=ids,
                            verdict=classify(case, t),
                        )
                    )
                dump(path, evidence)
        bb.model.requires_grad_(False)
        evidence[name] = answer
        release_inference_memory()
    # v2.2 is the same frozen backbone, but run its original decoder on this panel.
    evidence.setdefault("v22", [])
    for batch in groups(
        cases[len(evidence["v22"]) :], cfg.get("assay_batch", cfg["generation_batch"])
    ):
        for case, r in zip(
            batch, old.dec.generate([z["prompt"] for z in batch], cap, record_nll=False)
        ):
            evidence["v22"].append(
                dict(
                    id=case["id"],
                    kind=case["kind"],
                    text=r["text"],
                    ids=r["ids"],
                    verdict=classify(case, r["text"]),
                )
            )
        dump(path, evidence)
    evidence["v23"] = [
        dict(id=r["id"], kind=r["kind"], **r["observe"]) for r in observed
    ]
    dump(cfg["out"] / "six_checkpoint_trials.json", evidence)
