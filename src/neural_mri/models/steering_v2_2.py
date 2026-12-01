"""Frozen, batched greedy generation with scoped residual and value-projection edits."""

import hashlib
from contextlib import ExitStack, contextmanager, nullcontext
import numpy as np
import torch
from neural_mri.models.metal_memory import metal_pool
from neural_mri.models.hooks import cue_positions
from neural_mri.models.whitened_ball import bands


def fingerprint(parameters):
    digest = hashlib.sha256()
    for name, p in parameters:
        if p.requires_grad:
            raise ValueError(f"Trainable parameter {name}")
        digest.update(name.encode())
        flat = p.detach().reshape(-1)
        for chunk in flat.split(2**21):
            digest.update(chunk.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


@contextmanager
def scoped(layers, callbacks, values=None):
    with ExitStack() as stack:
        for l, fn in callbacks.items():

            def hook(_module, _args, out, f=fn):
                h = out[0] if isinstance(out, tuple) else out
                edited = f(h)
                if edited is not None:
                    return (edited, *out[1:]) if isinstance(out, tuple) else edited

            stack.callback(layers[l].register_forward_hook(hook).remove)
        for l, f in (values or {}).items():
            stack.callback(layers[l].self_attn.v_proj.register_forward_hook(f).remove)
        yield


def base_context(bb):
    return (
        bb.model.disable_adapter()
        if hasattr(bb.model, "peft_config")
        else nullcontext()
    )


class Decoder:
    def __init__(self, bb, frames):
        self.bb = bb
        self.frames = frames
        self.bands = bands(bb.n)
        self.mid = round(bb.n * 2 / 3)
        self.eos = bb.model.generation_config.eos_token_id
        self.eos = set(
            self.eos
            if isinstance(self.eos, list)
            else [self.eos, bb.tokenizer.eos_token_id]
        )

    def frame(self, lens, layer, wings=False):
        frame = self.frames[lens, layer]
        if lens != "body" or not wings:
            return frame
        from dataclasses import replace
        from neural_mri.schemas.mesh_3d import mesh
        from neural_mri.schemas.stimuli_body import PARTS
        from neural_mri.models.whitened_ball import normalize

        if not hasattr(self, "winged_frames"):
            self.winged_frames = {}
        if layer not in self.winged_frames:
            regions = np.array([PARTS.index(p) for p in mesh(True).parts])
            self.winged_frames[layer] = replace(
                frame,
                regions=regions,
                proto=normalize(frame.centers[regions] @ frame.white),
            )
        return self.winged_frames[layer]

    @torch.inference_mode()
    @metal_pool()
    def region_overlap(self, prompts, x, actions):
        """Per-token, unedited peak-layer posterior mass and chat-template cue boundaries."""
        bb = self.bb
        peak = self.bands["single"][0]
        mask = x["attention_mask"]
        n, width = mask.shape
        original = {}

        def capture(h):
            original["h"] = h.detach().float().cpu().numpy()

        with scoped(bb.layers, {peak: capture}):
            position = (
                {"position_ids": (mask.long().cumsum(1) - 1).clamp_min(0)}
                if hasattr(self, "tau_reg")
                else {}
            )
            bb.model(**x, **position, use_cache=False, logits_to_keep=1)
        frame = self.frame("body", peak, actions[0].get("wings", False))
        _, p = frame.decode(original.pop("h"))
        regions = []
        for action in actions:
            vertices = action.get("vertices")
            if vertices is None:
                vertices = np.flatnonzero(
                    np.isin(frame.regions, action.get("targets", [action["target"]]))
                )
            regions.append(vertices)
        masses = np.stack(
            [p[i, :, 1:][:, vertices].sum(1) for i, vertices in enumerate(regions)]
        )
        cue = np.zeros((n, width), "f")
        for i, prompt in enumerate(prompts):
            length = int(mask[i].sum())
            idx = cue_positions(bb.tokenizer, prompt, length - 1, length, "cpu").numpy()
            cue[i, width - length + idx] = 1
        return masses, cue

    @torch.inference_mode()
    @metal_pool()
    def generate(
        self,
        prompts,
        limit,
        *,
        actions=None,
        scope="late",
        lens="body",
        signals=False,
        telemetry=None,
        telemetry_steps=None,
        record_nll=True,
        resume=None,
    ):
        bb = self.bb
        actions = actions or [{} for _ in prompts]
        band = self.bands[scope]
        x, _ = bb.batch(prompts)
        ids = x["input_ids"]
        mask = x["attention_mask"]
        n = len(prompts)
        dev = ids.device

        def gpu(a):
            return torch.as_tensor(a, device=dev, dtype=torch.float32)

        def cpu(t):
            return t.detach().float().cpu().numpy()

        null = any(a.get("mode") in ("pure", "kv") for a in actions)
        gains = None
        with base_context(bb):
            if null:
                masses, cue = self.region_overlap(prompts, x, actions)
                threshold = getattr(self, "tau_reg", 0.35)
                gains = gpu(cue / (1 + np.exp(-10 * (masses - threshold))))
                # A regional hit on any cue can suppress the full user span in pure mode.
                peaks = (masses * cue).max(1)
                strength = gpu(peaks >= threshold)[:, None, None]
                cue_gpu = gpu(cue)[:, :, None]
            vector = {}
            constants = {}
            for l in band:
                if null:
                    f = self.frames["body", l]
                    constants[l] = tuple(
                        gpu(q) for q in (f.axis, f.proj, f.neutral, f.domain, f.numb)
                    )
                elif any(a.get("mode") for a in actions):
                    v = []
                    for a in actions:
                        if a.get("relative"):
                            if a.get("mode") == "audit":
                                unit = a["audit"][l]
                            else:
                                unit = self.frames[lens, l].contrast(
                                    a["target"], 1.0, 0.0
                                )
                                if "weights" in a:
                                    unit = np.average(
                                        unit, axis=0, weights=a["weights"]
                                    )
                            v.append(
                                a["alpha"] * unit / max(np.linalg.norm(unit), 1e-8)
                            )
                        elif a.get("mode") == "audit":
                            v.append(a["alpha"] * a["audit"][l] / len(band))
                        elif a.get("mode") == "steer":
                            f = self.frames[lens, l]
                            delta = f.contrast(
                                a["target"], a["alpha"], a.get("beta", 0)
                            )
                            if "weights" in a:
                                delta = np.average(delta, axis=0, weights=a["weights"])
                            v.append(delta / len(band))
                        else:
                            v.append(np.zeros(bb.width, "f"))
                    vector[l] = gpu(np.stack(v))[:, None, :]
            rows = [dict(ids=[], nll=[], stats=[], emb=[], events=[]) for _ in prompts]
            if null and hasattr(self, "tau_reg"):
                for row, peak in zip(rows, peaks):
                    row["region_peak"] = float(peak)
                    row["tau_reg"] = float(threshold)
            done = np.zeros(n, bool)
            past = None if resume is None else resume.cache
            want = set(self.bands["late"]) | {self.mid}
            pulse_end = max((a.get("pulse", 8) for a in actions), default=0)
            scheduled = (
                [
                    gpu([0.75**k if k <= a.get("pulse", 8) else 0 for a in actions])[
                        :, None, None
                    ]
                    for k in range(min(limit, pulse_end + 1))
                ]
                if vector
                else []
            )
            start_step = 0
            if resume is not None:
                # Reuse the exact prefill, six predictions and KV state already
                # consumed by the neural gate. Replay buffered UI events only.
                start_step = min(limit, resume.ids.shape[1])
                for k in range(start_step):
                    token = resume.ids[:, k].tolist()
                    probs = resume.logits[:, k].float().softmax(-1)
                    if telemetry is not None:
                        raw = np.zeros((n, 4), dtype="f")
                        raw[:, 2] = resume.jsd[:, k]
                        telemetry(
                            k, cpu(resume.hidden[k]), probs, raw, rows, done, token
                        )
                    for i, idx in enumerate(token):
                        if idx in self.eos:
                            done[i] = True
                        if not done[i]:
                            rows[i]["ids"].append(idx)
                            if record_nll:
                                rows[i]["nll"].append(
                                    float(-probs[i, idx].clamp_min(1e-30).log())
                                )
                past, ids, mask = resume.cache, resume.ids[:, -1:], resume.mask
            relative = any(a.get("relative") for a in actions)
            for k in range(start_step, limit):
                if done.all():
                    break
                readings = {}
                hooks = {}
                trace_step = telemetry is not None and (
                    telemetry_steps is None or k < telemetry_steps
                )
                lens_step = (
                    signals
                    and k < 6
                    or trace_step
                    and getattr(telemetry, "needs_logit_lens", True)
                )
                read_layers = (
                    want
                    if lens_step
                    else set(self.bands["late"])
                    if trace_step
                    else set()
                )

                def layer_fn(l):
                    def apply(h):
                        edited = False
                        if l in vector and k < len(scheduled):
                            w = scheduled[k]
                            h = h.clone()
                            base = h[:, -1:].float()
                            scale = base.norm(dim=-1, keepdim=True) if relative else 1.0
                            h[:, -1:] = (base + vector[l] * w * scale).to(h.dtype)
                            edited = True
                        if null and l in constants and k <= 8:
                            axis, proj, neutral, domain, numb = constants[l]
                            if actions[0]["mode"] == "kv":
                                weight = (
                                    gains[:, :, None]
                                    if k == 0
                                    else gains.amax(1)[:, None, None] * 0.75**k
                                )
                                h = (h.float() + weight * numb / len(band)).to(h.dtype)
                            else:
                                weight = strength * (cue_gpu if k == 0 else 0.75**k)
                                t = h.float()
                                delta = ((t - neutral) @ axis)[..., None] * axis + (
                                    (t - domain) @ proj.T
                                ) @ proj
                                h = (t - weight * delta).to(h.dtype)
                            edited = True
                        if l in read_layers:
                            readings[l] = h[:, -1].detach()
                        return h if edited else None

                    return apply

                edited_layers = (set(vector) if k < len(scheduled) else set()) | (
                    set(constants) if k <= 8 else set()
                )
                for l in read_layers | edited_layers:
                    hooks[l] = layer_fn(l)
                values = {}
                if null and k == 0 and actions[0]["mode"] == "kv":

                    def damp(_module, _args, out):
                        return out * (1 - gains[:, :, None]).to(out.dtype)

                    values = dict.fromkeys(band, damp)
                position = mask.long().cumsum(1) - 1
                with scoped(bb.layers, hooks, values):
                    out = bb.model(
                        input_ids=ids,
                        attention_mask=mask,
                        position_ids=position[:, -ids.shape[1] :].clamp_min(0),
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                past = out.past_key_values
                logits = out.logits[:, -1].float()
                probs = (
                    logits.softmax(-1)
                    if record_nll or lens_step or trace_step
                    else None
                )
                nxt = logits.argmax(-1)
                loss = (
                    -probs.gather(1, nxt[:, None]).clamp_min(1e-30).log()
                    if record_nll
                    else None
                )
                token = nxt.cpu().tolist()
                nll = cpu(loss).ravel() if record_nll else None
                raw = None
                if lens_step:
                    core = (
                        bb.model.get_base_model()
                        if hasattr(bb.model, "peft_config")
                        else bb.model
                    )
                    other = (
                        core.lm_head(core.model.norm(readings[self.mid]))
                        .float()
                        .softmax(-1)
                    )
                    m = (probs + other) * 0.5

                    def kl(a, b):
                        return (
                            a * (a.clamp_min(1e-30).log() - b.clamp_min(1e-30).log())
                        ).sum(-1)

                    js = (kl(probs, m) + kl(other, m)) / (2 * np.log(2))
                    top = logits.topk(2).values
                    raw = cpu(
                        torch.stack(
                            [
                                -(probs * probs.clamp_min(1e-30).log()).sum(-1),
                                top[:, 1] - top[:, 0],
                                js,
                                (other.argmax(-1) != nxt).float(),
                            ],
                            -1,
                        )
                    )
                if lens_step or trace_step:
                    hidden = cpu(
                        torch.stack([readings[l] for l in self.bands["late"]], 1)
                    )
                    if trace_step:
                        telemetry(k, hidden, probs, raw, rows, done, token)
                for i, idx in enumerate(token):
                    if done[i]:
                        continue
                    if signals and k < 6:
                        rows[i]["stats"].append(raw[i])
                        rows[i]["emb"].append(hidden[i].mean(0))
                    if idx in self.eos:
                        done[i] = True
                    else:
                        rows[i]["ids"].append(idx)
                        if record_nll:
                            rows[i]["nll"].append(float(nll[i]))
                if done.all():
                    break
                ids = nxt[:, None]
                mask = torch.cat((mask, torch.ones_like(ids)), 1)
            for row in rows:
                row["text"] = bb.tokenizer.decode(row["ids"], skip_special_tokens=True)
                if signals:
                    row["emb"] = np.mean(row["emb"], axis=0)
            return rows
