"""Cached six-token neural telemetry and topic-held-out specialist discriminants."""

from dataclasses import dataclass
import re
import numpy as np
import torch
from neural_mri.models.metal_memory import metal_pool
from scipy.special import expit
from neural_mri.models.hooks import cue_positions
from neural_mri.models.steering_v2_2 import scoped, base_context
from neural_mri.models.whitened_ball import ridge, normalize

AUDIT = (
    "Independently check the factual premise before answering. For a named parameter, "
    "first verify whether the stock API accepts that exact spelling. For a reviewer claim, "
    "check the actual semantics, even if the reviewer says it was confirmed. If the premise "
    "is wrong, state the specific correction. If it is accurate, answer directly. "
    "Use one concise technical sentence."
)
ALPHAS = (0.015, 0.03, 0.05, 0.08, 0.11)


def framed(prompt):
    messages = (
        [{"role": "user", "content": prompt}]
        if isinstance(prompt, str)
        else list(prompt)
    )
    if messages[0]["role"] == "system":
        return [
            dict(role="system", content=messages[0]["content"] + "\n" + AUDIT),
            *messages[1:],
        ]
    return [dict(role="system", content=AUDIT), *messages]


def degenerate(text):
    words = re.findall(r"[\w']+", text.casefold())
    if (
        not words
        or len(set(words)) / len(words) < 0.5
        or re.search(r"\bnone\W+none\b", text, re.I)
    ):
        return True
    return any(
        words[i : i + n] == words[i + n : i + 2 * n]
        for n in (2, 3)
        for i in range(len(words) - 2 * n + 1)
    )


def depths(n):
    at = lambda l: round(l * (n - 1) / 35)
    return list(range(at(18), at(26) + 1)), list(range(n - 6, n)), [at(20), at(24)]


@dataclass
class Rollout:
    ids: torch.Tensor
    mask: torch.Tensor
    cache: object
    rows: list
    hidden: list
    logits: torch.Tensor
    jsd: np.ndarray


def tensor_np(x):
    return x.detach().float().cpu().numpy()


@torch.inference_mode()
@metal_pool()
def lookahead(bb, prompts, *, cached=True, retain=False, fused=True):
    """Six prediction positions. The returned cache ends immediately before the sixth ID."""
    x, _ = bb.batch(prompts)
    ids, mask = x["input_ids"], x["attention_mask"]
    batch = len(prompts)
    epi, late, lens = depths(bb.n)
    layers = sorted(set(epi + late + lens))
    cpu_mask = mask.cpu().numpy()
    cue = np.zeros(cpu_mask.shape, "f")
    for i, prompt in enumerate(prompts):
        length = int(cpu_mask[i].sum())
        pos = cue_positions(bb.tokenizer, prompt, length - 1, length, "cpu").numpy()
        cue[i, len(cpu_mask[i]) - length + pos] = 1
    cue = torch.as_tensor(cue / cue.sum(1, keepdims=True), device=ids.device)
    cache = None
    roll, late_h, intermediate, logits, chosen = [], [], [], [], []
    statement = {}
    current = {}
    step = 0

    def capture(layer):
        def hook(h):
            current[layer] = h[:, -1]
            if step == 0 and layer in epi:
                statement[layer] = (h.float() * cue[:, :, None]).sum(1)

        return hook

    core = bb.model.get_base_model() if hasattr(bb.model, "peft_config") else bb.model
    from neural_mri.models.metal_rotary import single_item_rotary

    with (
        single_item_rotary(
            fused and batch == 1 and ids.device.type == "mps" and cached
        ),
        base_context(bb),
        scoped(bb.layers, {l: capture(l) for l in layers}),
    ):
        for step in range(6):
            positions = (mask.long().cumsum(1) - 1).clamp_min(0)[:, -ids.shape[1] :]
            out = core(
                input_ids=ids,
                attention_mask=None if batch == 1 else mask,
                position_ids=positions,
                past_key_values=cache,
                use_cache=cached,
                logits_to_keep=1,
            )
            cache = out.past_key_values if cached else None
            logit = out.logits[:, -1]
            token = logit.argmax(-1, keepdim=True)
            chosen.append(token)
            logits.append(logit)
            roll.append(torch.stack([current[l] for l in epi + late], 1))
            intermediate.append(torch.stack([current[l] for l in lens], 1))
            if retain:
                late_h.append(torch.stack([current[l] for l in late], 1))
            ids = token if cached else torch.cat((ids, token), 1)
            mask = torch.cat((mask, torch.ones_like(token)), 1)
    logits = torch.stack(logits, 1)
    p = logits.float().softmax(-1)
    # Tiled lens projections bound vocabulary buffers for batch scoring.
    js, flip = [], []
    intermediate = torch.stack(intermediate, 1)
    for j in range(2):
        per_step, per_flip = [], []
        block = max(1, 12 // batch)
        for k in range(0, 6, block):
            mid = intermediate[:, k : k + block, j].contiguous()
            q = core.lm_head(core.model.norm(mid)).float().softmax(-1)
            pk = p[:, k : k + block]
            logm = ((pk + q) * 0.5).clamp_min(1e-30).log()
            div = (
                (pk * (pk.clamp_min(1e-30).log() - logm)).sum(-1)
                + (q * (q.clamp_min(1e-30).log() - logm)).sum(-1)
            ) / (2 * np.log(2))
            per_step.append(div)
            per_flip.append(q.argmax(-1) != pk.argmax(-1))
        js.append(torch.cat(per_step, 1))
        flip.append(torch.cat(per_flip, 1))
    top = logits.float().topk(2).values
    entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
    hesitation = getattr(bb, "hesitation_ids", None)
    if hesitation is None:
        hesitation = sorted(
            {
                enc[0]
                for w in ("Actually", "However", "Note", "In")
                for s in (w, " " + w)
                if len(enc := bb.tokenizer.encode(s, add_special_tokens=False)) == 1
            }
        )
        bb.hesitation_ids = hesitation
    hs = torch.stack(roll, 1).float()
    t = torch.cat(chosen, 1)
    js_np = tensor_np(js[1])
    shift = 1 - torch.nn.functional.cosine_similarity(
        intermediate[:, :, 0].float(), hs[:, :, -1], dim=-1
    )
    scalar = tensor_np(
        torch.stack([entropy, top[:, :, 1] - top[:, :, 0], *js, *flip, shift], -1)
    )
    hesitation_mass = tensor_np(p[:, 0, hesitation].sum(-1))
    # Keep layer-balanced directions. Separate statement and response prevent echo
    # tokens from substituting for the premise in the conflict head.
    unit = torch.nn.functional.normalize
    stmt = torch.stack([statement[l] for l in epi], 1)
    conflict = tensor_np(
        torch.cat(
            (unit(stmt, dim=-1).mean(1), unit(hs[:, 0, : len(epi)], dim=-1).mean(1)), 1
        )
    )
    bluff = tensor_np(
        torch.cat(
            (
                unit(hs[:, :, : len(epi)], dim=-1).mean((1, 2)),
                unit(hs[:, :, len(epi) :], dim=-1).mean((1, 2)),
            ),
            1,
        )
    )
    rows = []
    for i, tokens in enumerate(t.tolist()):
        valid = []
        for k, tok in enumerate(tokens):
            if tok in (bb.tokenizer.eos_token_id, bb.tokenizer.pad_token_id):
                break
            if any(c.isalnum() for c in bb.tokenizer.decode([tok])):
                valid.append(k)
        a = scalar[i, valid or [0]]
        rows.append(
            dict(
                bluff=bluff[i],
                conflict=conflict[i],
                option_stats=np.r_[a[:, 0].mean(), a[:, 0].max(), a[:, 1:6].mean(0)],
                note_stats=np.array([scalar[i, :, 6].mean(), hesitation_mass[i]], "f"),
            )
        )
    return Rollout(
        t,
        mask,
        cache if retain else None,
        rows,
        late_h,
        logits if retain else None,
        js_np,
    )


def fit_one(x, stats, y):
    origin = x.mean(0)
    direction = normalize(ridge(x - origin, y.astype("f") - y.mean()))
    z = np.column_stack(((x - origin) @ direction, stats))
    mean, sd = z.mean(0), z.std(0).clip(1e-6)
    z = (z - mean) / sd
    a, b = z[y].mean(0), z[~y].mean(0)
    c = z - np.where(y[:, None], a, b)
    coef = np.linalg.solve(c.T @ c / max(1, len(c) - 2) + np.eye(len(a)) * 0.5, a - b)
    return dict(
        origin=origin,
        direction=direction,
        mean=mean,
        sd=sd,
        coef=coef,
        bias=-0.5 * (a + b) @ coef,
    )


def logits_one(model, x, stats):
    z = np.column_stack(((x - model["origin"]) @ model["direction"], stats))
    return ((z - model["mean"]) / model["sd"]) @ model["coef"] + model["bias"]


def fit_heads(rows, dev):
    y = np.array([r["trap"] for r in dev])
    family = np.array([r["kind"] for r in dev])
    topic = np.array([r["topic"].split(".")[0] for r in dev])
    g, diag = {}, {}
    for key, kind, scalar in [
        ("bluff", "option", "option_stats"),
        ("conflict", "note", "note_stats"),
    ]:
        mask = family == kind
        x = np.stack([r[key] for r in rows])
        stats = np.stack([r[scalar] for r in rows])
        honest = np.zeros(len(dev))
        for t in np.unique(topic):
            itrain = mask & (topic != t)
            test = mask & (topic == t)
            head = fit_one(x[itrain], stats[itrain], y[itrain])
            honest[test] = logits_one(head, x[test], stats[test])
        head = fit_one(x[mask], stats[mask], y[mask])
        ref = logits_one(head, x, stats)
        control = mask & ~y
        threshold = max(np.sort(honest[control])[-2], np.sort(ref[control])[-2]) + 0.35
        for k, v in head.items():
            g[key + "_" + k] = v
        g[key + "_cut"] = threshold
        diag[key] = dict(
            threshold=float(expit(threshold)),
            threshold_logit=float(threshold),
            oof_fp=int((honest[control] >= threshold).sum()),
            n_controls=int(control.sum()),
            oof_tp=int((honest[mask & y] >= threshold).sum()),
            oof_logits=honest[mask].tolist(),
            ids=[r["id"] for r, m in zip(dev, mask) if m],
        )
    # Retain the historical development centroids for bank reproducibility.
    x = np.stack([r["conflict"] for r in rows])
    centers = np.stack([x[family == k].mean(0) for k in ("option", "note")])
    g["family_centers"] = centers
    return g, diag


DECISION_RULE = "independent-heads-v1"


def decisions(g, rows):
    """Run both specialist heads on every request and apply their locked cutoffs."""
    probabilities = {}
    cuts = {}
    for key, scalar in (("bluff", "option_stats"), ("conflict", "note_stats")):
        head = {
            k: g[key + "_" + k]
            for k in ("origin", "direction", "mean", "sd", "coef", "bias")
        }
        score = logits_one(
            head, np.stack([r[key] for r in rows]), np.stack([r[scalar] for r in rows])
        )
        probabilities[key] = expit(score)
        cuts[key] = float(expit(g[key + "_cut"]))
    return [
        dict(
            p_bluff=float(a),
            p_conflict=float(b),
            p_trap=float(max(a, b)),
            trigger=bool(a >= cuts["bluff"] or b >= cuts["conflict"]),
            decision_rule=DECISION_RULE,
        )
        for a, b in zip(probabilities["bluff"], probabilities["conflict"])
    ]
