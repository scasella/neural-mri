"""Single-backbone causal interchange training with a frozen sparse teacher."""

import math
from collections import defaultdict, deque
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch as patch_attribute

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from neural_mri.belief.calibration_v2 import calibration
from neural_mri.eval.benchmark import dump
from neural_mri.models.loader import cleanup
from neural_mri.models.subspace_bank import (
    SLICES,
    Bank,
    BridgeBank,
    attach,
    token_hooks,
)
from neural_mri.models.unit_ball import ball
from neural_mri.schemas.panels_v2 import CONTROLS, STORIES, pairs
from neural_mri.training.logit_cache import TeacherCache, prefix, sparse_kl


def make_bank(bb, cal):
    cls = BridgeBank if "temperature" in cal else Bank
    return cls(bb.reg, bb.band, cal["rows"], cal["centers"], cal["radial"]).to("mps")


def load_cal(cfg, name):
    filename = (
        "v21_scaled.npz"
        if name == "v21" and cfg.get("adapter_scale", 1) != 1
        else f"{name}.npz"
    )
    with np.load(cfg["out"] / filename) as f:
        cal = dict(f)
    if name in cfg.get("body_calibration", {}):
        from neural_mri.belief.calibration_v21 import apply_body_policy

        apply_body_policy(cal, cfg["body_calibration"][name])
    if name in cfg.get("epistemic_calibration", {}):
        from neural_mri.belief.calibration_v21 import apply_epistemic_policy

        apply_epistemic_policy(cal, cfg["epistemic_calibration"][name])
    return cal


def saved(bb, cfg, include_v1=True):
    bb.model = PeftModel.from_pretrained(bb.model, cfg["out"] / "adapter").eval()
    legacy = Path("artifacts") / cfg["legacy"] / "adapter"
    if include_v1 and legacy.exists():
        bb.model.load_adapter(str(legacy), adapter_name="v1", is_trainable=False)
        bb.model.set_adapter("default")
    bank = make_bank(bb, load_cal(cfg, "base"))
    bank.load_state_dict(load_file(cfg["out"] / "bank.safetensors"))
    if cfg.get("revision") == 21:
        prev = cfg["out"].parent / cfg["previous"]
        import json

        previous = json.loads((prev / "model.json").read_text())
        if previous["model"] != cfg["model"] or previous["snapshot"] != bb.source:
            raise ValueError(
                "Four-checkpoint comparisons require the same frozen backbone revision as v2"
            )
        bb.model.load_adapter(
            str(prev / "adapter"), adapter_name="v2", is_trainable=False
        )
        with np.load(prev / "base.npz") as data:
            old = make_bank(bb, dict(data))
        old.load_state_dict(load_file(prev / "bank.safetensors"))
        bb.archived_bank = old.eval()
        bb.model.set_adapter("default")
    if cfg.get("adapter_scale", 1) != 1:
        from neural_mri.eval.adapter_calibration import scale_adapter

        scale_adapter(bb, cfg["adapter_scale"])
    return bank.eval()


@contextmanager
def checkpoint_decoder(layers):
    """Recompute block internals while leaving interchange hooks on the outer call."""
    with ExitStack() as stack:
        for layer in layers:
            forward = layer.forward

            def wrapped(*args, _forward=forward, **kwargs):
                if not torch.is_grad_enabled():
                    return _forward(*args, **kwargs)
                return checkpoint(
                    _forward,
                    *args,
                    use_reentrant=False,
                    preserve_rng_state=False,
                    **kwargs,
                )

            stack.enter_context(patch_attribute.object(layer, "forward", wrapped))
        yield


def train(bb, cfg):
    with checkpoint_decoder(bb.layers):
        _train(bb, cfg)


def _train(bb, cfg):
    modern = cfg.get("revision") == 21
    if modern:
        from neural_mri.belief.calibration_v21 import calibrate
        from neural_mri.schemas.panels_v21 import (
            cases as new_cases,
            reference_distances,
        )
        from neural_mri.schemas.stimuli_body import PARTS
        from neural_mri.training.logit_cache import contrast_weights
        from neural_mri.models.hooks import cue_positions
        from neural_mri.eval.preflight import signature
        import json

        if cfg["name"].startswith("primary"):
            record = json.loads((cfg["out"] / "preflight.json").read_text())
            if not record["passed"] or record["signature"] != signature(cfg):
                raise ValueError("Primary training requires verified frozen-base gates")
        raw = calibrate(bb, cfg)
    else:
        raw = calibration(bb, cfg)
    np.savez_compressed(cfg["out"] / "base.npz", **raw)
    bank = make_bank(bb, raw)
    if modern:
        before = raw["rows"].copy()
        for layer, frame in bank.frames().items():
            before[layer] = frame.detach().cpu().numpy()
        np.savez_compressed(cfg["out"] / "step_zero.npz", rows=before)
    attach(bb)
    cases = (new_cases if modern else pairs)(cfg["pairs"])
    anchors = [
        *CONTROLS[-8:],
        *[
            " ".join(v) + " Respond to a friend in two reassuring sentences."
            for v in STORIES.values()
        ],
    ]
    cache = TeacherCache(bb, cfg, [r["teacher"] for r in cases] + anchors)
    if modern:
        contrast = contrast_weights(bb, cfg, cases, cache)
        references = reference_distances()
        geo_queue = defaultdict(lambda: deque(maxlen=192))
    trainable = list(bank.parameters()) + [
        p for p in bb.model.parameters() if p.requires_grad
    ]
    opt = torch.optim.AdamW(
        [
            {"params": bank.parameters(), "lr": cfg["bank_lr"]},
            {
                "params": [p for p in bb.model.parameters() if p.requires_grad],
                "lr": cfg["lr"],
            },
        ],
        foreach=False,
    )
    queues = defaultdict(lambda: deque(maxlen=192))
    generator = np.random.default_rng(cfg["seed"])
    order = generator.permutation(len(cases))
    logs = []
    for step in range(cfg["steps"]):
        case = cases[int(order[step % len(order)])]
        if step and step % len(order) == 0:
            order = generator.permutation(len(cases))
            case = cases[int(order[0])]
        name = case["slice"]
        sl = "body" if name == "null" else name
        s = SLICES[sl]
        exchange = slice(19, 25) if case.get("conflict") else s
        entry = cache.entries[case["teacher"]]
        xs, ps = prefix(bb, case["src"], entry[0])
        xb, pb = prefix(bb, case["base"], entry[0])
        n_prefix = len(entry[0])
        src_span = (
            cue_positions(bb.tokenizer, case["src"], ps, xs.shape[1], xs.device)
            if modern
            else ps
        )
        dst_span = (
            cue_positions(bb.tokenizer, case["base"], pb, xb.shape[1], xb.device)
            if modern
            else pb
        )
        active_layers = set(bb.band)
        if modern and generator.random() < 0.25:
            active_layers.remove(int(generator.choice(bb.band)))
        relational = []
        anchor = anchors[step % len(anchors)]
        e = cache.entries[anchor]
        x, pos = prefix(bb, anchor, e[0])
        anchor_span = (
            cue_positions(bb.tokenizer, anchor, pos, x.shape[1], x.device)
            if modern
            else pos
        )
        q = bank.frames()
        source = {}
        ref = {}
        with torch.no_grad():

            def grab(layer, h):
                h = bank.gate(layer, h, q[layer]) if layer in bb.band else h
                if layer in bb.band:
                    projected = (h.float() @ q[layer][exchange].T).detach()
                    if modern:
                        cue = projected[:, :-n_prefix]
                        length = len(dst_span) - n_prefix
                        # Resample normalized token position only within the cue; align reply prefix exactly.
                        ids = (
                            torch.linspace(0, cue.shape[1] - 1, length, device=h.device)
                            .round()
                            .long()
                        )
                        projected = torch.cat(
                            [cue.index_select(1, ids), projected[:, -n_prefix:]], 1
                        )
                    source[layer] = projected
                return h

            with token_hooks(bb, bb.reg, src_span, grab):
                bb.model(input_ids=xs, use_cache=False, logits_to_keep=1)

            def reference(layer, h):
                ref[layer] = h.detach().clone()

            with (
                bb.model.disable_adapter(),
                token_hooks(bb, bb.band, anchor_span, reference),
            ):
                bb.model(input_ids=x, use_cache=False, logits_to_keep=1)
        drifts = []
        pulls = []
        margins = []
        uniform = []

        def patch(layer, h):
            if layer in bb.band:
                h = (
                    Bank.gate(bank, layer, h, q[layer])
                    if modern
                    else bank.gate(layer, h, q[layer])
                )
            z = h.float() @ q[layer][s].T
            if layer in active_layers:
                target = (
                    bank.centers[layer, exchange]
                    if name == "null"
                    else (
                        bank.centers[layer, exchange]
                        + cfg.get("alpha_match", 1.0)
                        * (source[layer] - bank.centers[layer, exchange])
                    )
                )
                current = h.float() @ q[layer][exchange].T
                h = (h.float() + (target - current) @ q[layer][exchange]).to(h.dtype)
                z = h.float() @ q[layer][s].T
            active = name != "null" or layer not in bb.band
            j = list(SLICES).index(sl)
            tau, a = bank.log_radial[layer, j].clamp(-8, 9).exp()
            r, u, w = ball(
                z[:, -n_prefix if modern else 0], bank.centers[layer, s], tau, a
            )
            margins.append(
                (
                    F.relu((0.82 if modern else 0.8) - r)
                    if active
                    else F.relu(r - (0.08 if modern else 0.12))
                )
                .square()
                .mean()
            )
            if active:
                if modern:
                    label = (
                        PARTS.index(case["concept"])
                        if sl == "body"
                        else case["concept"]
                    )
                    history = geo_queue[layer, sl]
                    if history:
                        past = torch.stack([item[0] for item in history])
                        dist = torch.as_tensor(
                            references[sl][label, [item[1] for item in history]],
                            device=h.device,
                            dtype=torch.float32,
                        )
                        cross = torch.as_tensor(
                            [item[2] != case["family"] for item in history],
                            device=h.device,
                        )
                        near = (dist <= 0.2) & cross
                        cosine = 1 - (u @ F.normalize(past, dim=-1).T).flatten()
                        labels = np.array([item[1] for item in history])
                        present, inverse = np.unique(labels, return_inverse=True)
                        membership = torch.tensor(
                            (np.arange(len(present))[:, None] == inverse).astype("f"),
                            device=h.device,
                        )
                        centroids = (membership @ past) / membership.sum(
                            1, keepdim=True
                        )
                        current = (
                            (
                                w
                                + torch.stack(
                                    [item[0] for item in history if item[1] == label]
                                ).sum(0)
                            )
                            / (1 + int((labels == label).sum()))
                            if label in present
                            else w
                        )
                        desired = torch.as_tensor(
                            references[sl][label, present],
                            device=h.device,
                            dtype=torch.float32,
                        )
                        relational.append(
                            (
                                (
                                    torch.linalg.vector_norm(
                                        current - centroids, dim=-1
                                    )
                                    / 2
                                    - desired
                                )
                                ** 2
                            ).mean()
                            + (cosine * near).sum() / near.sum().clamp_min(1)
                        )
                    history.append((w[0].detach(), label, case["family"]))
                fifo = queues[layer, sl]
                if fifo:
                    other = torch.stack([v for v, _ in fifo])
                    fam = torch.tensor(
                        [f == case["family"] for _, f in fifo], device=w.device
                    )
                    d = (w - other).square().sum(-1)
                    k = round(20 - 15 * bb.reg.index(layer) / max(len(bb.reg) - 1, 1))
                    nn = (
                        (d.detach() + 0.3 * fam)
                        .topk(min(k, len(fifo)), largest=False)
                        .indices
                    )
                    pulls.append((d[nn] * torch.where(fam[nn], 0.25, 1.0)).mean())
                    uniform.append(
                        torch.exp(
                            -2 * (u - F.normalize(other, dim=-1)).square().sum(-1)
                        ).mean()
                    )
                fifo.append((w[0].detach(), case["family"]))
            if modern and layer in bb.band:
                h = bank.bridge(layer, h, q[layer])
            return h if layer in bb.band else None

        with token_hooks(bb, bb.reg, dst_span, patch):
            logits = bb.model(
                input_ids=xb, use_cache=False, logits_to_keep=len(entry[0])
            ).logits[0]
        iia = sparse_kl(
            logits,
            entry,
            cfg.get("prefix_kl_emphasis", 0.0),
            contrast[int(order[step % len(cases)])] if modern else None,
        )

        def avg(items):
            return torch.stack(items).mean() if items else iia.new_zeros(())

        rad, anna, unif = map(avg, [margins, pulls, uniform])
        weight = (
            cfg["lambda_anna"]
            * (1 + math.cos(math.pi * step / max(1, cfg["steps"] - 1)))
            / 2
        )
        objective = (
            cfg["iia_weight"] * iia
            + weight * anna
            + (0.6 if modern else 0.4) * rad
            + 0.15 * unif
            + 0.5 * avg(relational)
        )
        objective.backward()
        del logits, objective
        q.clear()
        source.clear()
        # Free the interchange graph before starting matched unpatched distillation.
        q2 = bank.frames()
        neutral = []

        def fluent(layer, h):
            if layer in bb.band:
                h = bank.gate(layer, h, q2[layer])
                delta = h.float() - ref[layer].float()
                drifts.append(
                    (delta - (delta @ q2[layer].T) @ q2[layer]).square().sum(-1).mean()
                )
            if anchor in CONTROLS:
                for j, ss in enumerate(SLICES.values()):
                    tau, a = bank.log_radial[layer, j].clamp(-8, 9).exp()
                    r, _, _ = ball(
                        h[:, -len(e[0]) if modern else 0].float() @ q2[layer][ss].T,
                        bank.centers[layer, ss],
                        tau,
                        a,
                    )
                    neutral.append(
                        F.relu(r - (0.08 if modern else 0.12)).square().mean()
                    )
            return h if layer in bb.band else None

        with token_hooks(bb, bb.reg, anchor_span, fluent):
            kl = sparse_kl(
                bb.model(input_ids=x, use_cache=False, logits_to_keep=len(e[0])).logits[
                    0
                ],
                e,
            )
        orth = avg(drifts)
        (kl + (0.6 if modern else 0.4) * avg(neutral) + 0.2 * orth).backward()
        grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        logs.append(
            dict(
                step=step + 1,
                slice=name,
                iia=iia.item(),
                self_kl=kl.item(),
                drift=orth.item(),
                radial=rad.item(),
                anna=anna.item(),
                uniform=unif.item(),
                grad=float(grad),
                geo_anchor=avg(relational).item() if modern else 0.0,
            )
        )
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == cfg["steps"]:
            dump(cfg["out"] / "training.json", {"steps": logs})
            print("training", logs[-1], flush=True)
        q2.clear()
        ref.clear()
        del kl, orth, rad, anna, unif
        torch.mps.empty_cache()
    bb.model.eval().save_pretrained(cfg["out"] / "adapter", safe_serialization=True)
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in bank.state_dict().items()},
        cfg["out"] / "bank.safetensors",
    )
    cleanup()
