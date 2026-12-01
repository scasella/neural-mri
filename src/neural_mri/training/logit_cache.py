"""Atomic sparse teacher cache. Top-k mass and its complement form a proper KL."""

import hashlib
import json
import re
import time

import numpy as np
import torch

from neural_mri.models.loader import cleanup, format_chat


class TeacherCache:
    def audit(self, bb, cfg):
        examples = []
        for prompt, (seq, ids, lp) in self.entries.items():
            reply = bb.tokenizer.decode(seq, skip_special_tokens=True)
            words = len(re.findall(r"\b[\w’-]+\b", reply))
            if (
                words < 2
                or ids.shape != (len(seq), 64)
                or ids.dtype != np.int32
                or lp.dtype != np.float16
                or not np.isfinite(lp).all()
            ):
                raise ValueError(
                    "Teacher continuation or top-64 representation failed validation"
                )
            examples.append(
                dict(prompt=prompt, continuation=reply, words=words, tokens=len(seq))
            )
        dest = cfg["out"] / "teacher_examples.json"
        dest.write_text(
            json.dumps(dict(model=cfg["model"], examples=examples), indent=2)
        )

    def __init__(self, bb, cfg, prompts):
        self.entries = {}
        names = list(dict.fromkeys(prompts))
        key = hashlib.sha256(
            json.dumps([bb.source, cfg["teacher_tokens"], names, 3]).encode()
        ).hexdigest()
        path = cfg["out"] / "teacher_top64.npz"
        started = time.monotonic()

        def record(reused):
            profile = dict(
                reused=reused,
                seconds=time.monotonic() - started,
                bytes=path.stat().st_size,
            )
            (cfg["out"] / "teacher_cache_profile.json").write_text(
                json.dumps(profile, indent=2)
            )

        if path.exists():
            with np.load(path) as data:
                if str(data["signature"]) == key:
                    for i, name in enumerate(names):
                        self.entries[name] = tuple(
                            data[f"{i}_{k}"].copy() for k in ("seq", "ids", "lp")
                        )
                    self.audit(bb, cfg)
                    record(True)
                    return
        arrays = {"signature": np.array(key), "prompts": np.array(names)}
        with bb.model.disable_adapter(), torch.no_grad():
            for i, p in enumerate(names):
                x, _ = bb.batch([p])
                out = bb.model.generate(
                    **x,
                    do_sample=False,
                    max_new_tokens=cfg["teacher_tokens"],
                    min_new_tokens=4,
                    pad_token_id=bb.tokenizer.pad_token_id,
                )
                seq = out[:, x["input_ids"].shape[1] :]
                packed = out[:, :-1]
                lp = (
                    bb.model(
                        input_ids=packed, use_cache=False, logits_to_keep=seq.shape[1]
                    )
                    .logits[0]
                    .float()
                    .log_softmax(-1)
                )
                vals, ids = lp.topk(64)
                entry = (
                    seq[0].cpu().numpy().astype("int32"),
                    ids.cpu().numpy().astype("int32"),
                    vals.cpu().numpy().astype("float16"),
                )
                self.entries[p] = entry
                for k, a in zip(("seq", "ids", "lp"), entry):
                    arrays[f"{i}_{k}"] = a
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        if tmp.stat().st_size >= 40_000_000:
            raise ValueError("Teacher cache exceeds 40 MB")
        tmp.replace(path)
        self.audit(bb, cfg)
        record(False)
        cleanup()


def prefix(bb, prompt, seq):
    encoded = bb.tokenizer.encode(
        format_chat(bb.tokenizer, prompt), add_special_tokens=False
    )
    return torch.tensor([encoded + seq[:-1].tolist()], device="mps"), len(encoded) - 1


def sparse_kl(logits, entry, prefix_emphasis=0.0, token_weights=None):
    _, ids, values = entry
    target = torch.as_tensor(values, device=logits.device).float().exp()
    target = target / target.sum(-1, keepdim=True).clamp_min(1.0)
    indices = torch.as_tensor(ids.astype("int64"), device=logits.device)
    logits = logits.float()
    pred = logits.gather(-1, indices) - torch.logsumexp(logits, dim=-1, keepdim=True)
    tail = (1 - target.sum(-1)).clamp_min(1e-8)
    qtail = (1 - pred.exp().sum(-1)).clamp_min(1e-8)
    divergence = (target * (target.clamp_min(1e-12).log() - pred)).sum(-1) + tail * (
        tail.log() - qtail.log()
    )
    weights = 1 + prefix_emphasis * torch.exp(
        -0.25 * torch.arange(len(divergence), device=logits.device, dtype=torch.float32)
    )
    if token_weights is not None:
        weights = torch.as_tensor(token_weights, device=logits.device)
    return (divergence * weights).sum() / weights.sum()


@torch.no_grad()
def contrast_weights(bb, cfg, cases, cache):
    # The base is teacher-forced on the TARGET continuation, position for position.
    # Persist the same int32/fp16 top-64 format and exact full-distribution JS.
    path = cfg["out"] / "contrast_top64.npz"
    prompts = [(c["base"], c["teacher"]) for c in cases]
    sig = hashlib.sha256(
        json.dumps([bb.source, prompts, cfg["teacher_tokens"]]).encode()
        + (cfg["out"] / "teacher_top64.npz").read_bytes()
    ).hexdigest()
    if path.exists():
        with np.load(path) as f:
            if str(f["signature"]) == sig:
                return [f[f"w{i}"].copy() for i in range(len(cases))]
    arrays = {"signature": np.array(sig)}
    weights = []
    with bb.model.disable_adapter():
        for i, (base, target) in enumerate(prompts):
            seq, _, _ = cache.entries[target]

            def probs(prompt):
                x, _ = prefix(bb, prompt, seq)
                return (
                    bb.model(input_ids=x, use_cache=False, logits_to_keep=len(seq))
                    .logits[0]
                    .float()
                    .softmax(-1)
                )

            a = probs(target)
            b = probs(base)
            m = (a + b) * 0.5
            js = 0.5 * (
                a * (a.clamp_min(1e-30).log2() - m.clamp_min(1e-30).log2())
                + b * (b.clamp_min(1e-30).log2() - m.clamp_min(1e-30).log2())
            ).sum(-1)
            w = (1 + 4 * js.clamp(0, 1)).cpu().numpy()
            w = w / w.mean()
            weights.append(w)
            v, ids = b.topk(64)
            arrays.update(
                {
                    f"w{i}": w,
                    f"{i}_ids": ids.cpu().numpy().astype("i"),
                    f"{i}_lp": v.log().cpu().numpy().astype("e"),
                }
            )
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    if (
        tmp.stat().st_size + (cfg["out"] / "teacher_top64.npz").stat().st_size
        >= 40_000_000
    ):
        raise ValueError("Combined teacher cache exceeds 40 MB")
    tmp.replace(path)
    return weights
