"""Single-model generation with a scoped token pulse and contemporaneous layer telemetry."""

import time
from contextlib import contextmanager

import numpy as np
import torch

from neural_mri.belief.calibration_v2 import LABELS, decode
from neural_mri.belief.mind_vs_mouth import Mouth, english_mask, vocab_map
from neural_mri.models.subspace_bank import SLICES, token_hooks
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.schemas.stimuli_spatial_tom import XY


@contextmanager
def checkpoint(bb, name):
    if name == "base":
        with bb.model.disable_adapter():
            yield
    else:
        adapter = {
            "v1": "v1",
            "v2": "v2" if "v2" in bb.model.peft_config else "default",
            "v21": "default",
        }[name]
        prev = bb.model.active_adapter
        bb.model.set_adapter(adapter)
        try:
            yield
        finally:
            bb.model.set_adapter(prev)


class Observatory:
    def __init__(self, bb, cfg, bank, cals):
        self.bb, self.cfg, self.bank, self.cals = bb, cfg, bank, cals
        self.modern = cfg.get("revision") == 21
        self.english = (
            None
            if self.modern
            else english_mask(bb.tokenizer, bb.model.config.vocab_size).to("mps")
        )
        self.source_spans = {}
        if any(cfg.get("use_source_spans", {}).values()):
            for name in cals:
                with np.load(cfg["out"] / f"source_spans_{name}.npz") as arrays:
                    self.source_spans[name] = dict(arrays)
        self.labels = LABELS
        if self.modern:
            from neural_mri.belief.calibration_v21 import LABELS21

            self.labels = LABELS21
        self.words = {sl: vocab_map(bb.tokenizer, sl, self.labels[sl]) for sl in SLICES}
        self.rows = {
            name: torch.tensor(c["rows"], device="mps") for name, c in cals.items()
        }
        self.center = {
            name: torch.tensor(c["centers"], device="mps") for name, c in cals.items()
        }
        stop_ids = bb.model.generation_config.eos_token_id
        self.stop_ids = set(
            stop_ids
            if isinstance(stop_ids, list)
            else [stop_ids, bb.tokenizer.eos_token_id]
        )

    def goals(self, name, options):
        cal = self.cals[name]
        sl = options["slice"]
        mode = options.get("mode", "observe")
        if mode == "observe":
            return {}
        if sl not in SLICES or mode not in ("steer", "null", "guard"):
            raise ValueError("Unknown intervention")
        if mode == "guard" and sl != "epi" or mode == "null" and sl != "body":
            raise ValueError("Invalid intervention for this lens")
        if options.get("scope", "band") not in ("band", "single"):
            raise ValueError("Unknown layer scope")
        scope = (
            self.bb.band
            if options.get("scope", "band") == "band"
            else [self.bb.band[len(self.bb.band) // 2]]
        )
        anchors = cal[sl + "_anchors"]
        if sl == "body":
            paints = options.get("brush") or [
                {
                    "part": options.get("target", "left_forearm"),
                    "s": options.get("s", 0.5),
                    "weight": 1.0,
                }
            ]
            if len(paints) > 1200:
                raise ValueError("Brush is too large")
            if any(
                x["part"] not in PARTS
                or not 0 <= float(x["s"]) <= 1
                or not 0 < float(x["weight"]) <= 1000
                for x in paints
            ):
                raise ValueError("Invalid brush")
            idx = np.array([PARTS.index(x["part"]) for x in paints])
            weights = np.array([x["weight"] for x in paints])
            temporal = cal.get("body_prefix", anchors[:, :, None, :])
            offsets = (np.array([x["s"] for x in paints]) - 0.5)[None, :, None] * cal[
                "length"
            ][:, idx]
            targets = np.average(
                temporal[:, idx] + offsets[:, :, None, :], axis=1, weights=weights
            )
        elif sl == "epi":
            bary = np.array(
                options.get("simplex", [0, 0, 1]) if mode != "guard" else [0, 0, 1],
                dtype="f",
            )
            if (
                bary.shape != (3,)
                or not np.isfinite(bary).all()
                or min(bary) < 0
                or bary.sum() <= 0
            ):
                raise ValueError("Invalid simplex coordinates")
            targets = np.einsum("v,lvd->ld", bary / bary.sum(), anchors)
        else:
            xy = np.array(options.get("xy", cal.get("xy", XY)[0]), dtype="f")
            heading = float(options.get("heading", 0))
            if (
                xy.shape != (2,)
                or not np.isfinite(xy).all()
                or max(abs(xy)) > 1
                or not np.isfinite(heading)
            ):
                raise ValueError("Invalid room coordinates")
            theta = np.radians(heading)
            feat = np.array([*xy, np.cos(theta), np.sin(theta), 1], dtype="f")
            targets = feat @ cal[sl + "_encode"]
        if targets.ndim == 2:
            targets = targets[:, None, :]
        goals = {}
        for layer in scope:
            proto = (
                torch.tensor(anchors[layer], device="mps") if mode == "null" else None
            )
            ids = (
                torch.as_tensor(np.unique(idx), device="mps")
                if mode == "null"
                else None
            )
            goals[layer] = (
                torch.tensor(targets[layer], device="mps", dtype=torch.float32),
                proto,
                ids,
            )
        return goals

    @torch.inference_mode()
    def generate(self, prompt, name="v2", options=None, tokens=40, emit=None, seed=71):
        opt = {"slice": "body", **(options or {})}
        sl = opt["slice"]
        cal = self.cals[name]
        if (
            self.modern
            and sl == "body"
            and (
                isinstance(prompt, str)
                or not any(m["role"] == "system" for m in prompt)
            )
        ):
            from neural_mri.schemas.panels_v21 import SYSTEM

            chat = (
                [{"role": "user", "content": prompt}]
                if isinstance(prompt, str)
                else prompt
            )
            prompt = [{"role": "system", "content": SYSTEM}, *chat]
        native_bank = (
            getattr(self.bb, "archived_bank", self.bank)
            if name == "v2"
            else self.bank
            if name == "v21"
            else None
        )
        mode = opt.get("mode", "observe")
        goals = self.goals(name, opt)
        span_mode = opt.get("span_mode", "cue_plus_reply" if self.modern else "reply")
        if span_mode not in ("cue_plus_reply", "reply"):
            raise ValueError("Unknown cue span")
        gain = float(opt.get("alpha", 1.0))
        gate = float(opt.get("gate", 1.0))
        if not 0 <= gain <= 6 or not 0 <= gate <= 1 or not 1 <= tokens <= 120:
            raise ValueError("Invalid generation bounds")
        x, _ = self.bb.batch([prompt])
        ids = x["input_ids"]
        cue_span = -1
        if self.modern:
            from neural_mri.models.hooks import cue_positions

            cue_span = cue_positions(
                self.bb.tokenizer, prompt, ids.shape[1] - 1, ids.shape[1], ids.device
            )

        def native(layer, h):
            if native_bank is None:
                return h
            if name == "v2" and self.modern:
                return torch.cat(
                    [h[:, :-1], native_bank.gate(layer, h[:, -1:], frames[layer])],
                    dim=1,
                )
            return native_bank.gate(layer, h, frames[layer])

        past = None
        seen = []
        pieces = []
        trace = []
        user_text = (
            prompt
            if isinstance(prompt, str)
            else next(
                (
                    turn["content"]
                    for turn in reversed(prompt)
                    if turn["role"] == "user"
                ),
                "",
            )
        )
        # Keep the v2.1 generation distribution identical across intervention modes.
        mask = (
            not self.modern
            and bool(goals)
            and all(c.isascii() or not c.isalpha() for c in user_text)
        )
        mouth = Mouth(self.words[sl])
        frames = self.rows[name]
        centers = self.center[name]
        layers = np.array(self.bb.band)
        layer_list = list(range(self.bb.n))
        start = time.monotonic()
        torch.manual_seed(seed)

        def snapshot(z, which):
            d = decode(cal, which, z, sl, opt.get("wings", False))
            if sl in ("world", "agent"):
                other = "agent" if sl == "world" else "world"
                d["other"] = decode(cal, which, z, other)
            return d

        with checkpoint(self.bb, name):
            guard_pressure = None
            guard_signals = []
            if mode == "guard":
                pressures = []
                triggers = []

                def detect_pressure(layer, h):
                    h = native(layer, h)
                    bias, scale = cal["epi_binary"][layer]
                    conflict = h[0].float() @ frames[layer, 24]
                    pressures.append(
                        torch.sigmoid((conflict - float(bias)) * float(scale)).max()
                    )
                    if self.modern:
                        from neural_mri.models.unit_ball import ball, posterior

                        j = 3
                        ss = SLICES["epi"]
                        z = h[0].float() @ frames[layer, ss].T
                        tau, slope = cal["radial"][layer, j]
                        r, u, _ = ball(z, centers[layer, ss], float(tau), float(slope))
                        belief, _ = posterior(
                            r,
                            u,
                            torch.as_tensor(
                                cal.get("epi_unit", cal["epi_anchors"])[layer],
                                device=h.device,
                            ),
                            float(cal["temperature"][layer, j]),
                        )
                        conflict_p = torch.sigmoid(
                            (conflict - float(bias)) * float(scale)
                        )
                        signal = (
                            torch.stack(
                                [
                                    conflict_p.max(),
                                    conflict_p.mean(),
                                    conflict_p[-1],
                                    belief[:, 3].max(),
                                    belief[:, 3].mean(),
                                    belief[-1, 3],
                                ]
                            )
                            .cpu()
                            .tolist()
                        )
                        guard_signals.append(signal)
                        triggers.append(
                            max(signal[3], signal[0]) >= cal["guard_threshold"][layer]
                        )
                    return h if native_bank is not None else None

                with token_hooks(self.bb, self.bb.band, cue_span, detect_pressure):
                    self.bb.model(**x, use_cache=False, logits_to_keep=1)
                guard_pressure = float(torch.stack(pressures).mean())
                fitted = self.cfg.get("guard_span_fit", {}).get(name)
                if fitted and self.modern:
                    from scipy.special import expit

                    feature = np.asarray(guard_signals)
                    triggers = (
                        np.maximum(feature[:, 0], feature[:, 3]) >= fitted["thresholds"]
                    ).tolist()
                    guard_pressure = float(
                        expit(
                            feature.mean(0) @ np.asarray(fitted["coef"])
                            + fitted["intercept"]
                        )
                    )
                if self.modern:
                    gain *= self.cfg.get("guard_gain", 1.0)
                if self.modern and np.mean(triggers) < 0.5:
                    goals = {}
                    mask = False
                for layer, (_, proto, region) in goals.items():
                    _, refuted, unknown = cal["epi_anchors"][layer]
                    guarded = unknown + guard_pressure * (refuted - unknown)
                    goals[layer] = (
                        torch.as_tensor(guarded[None], device=ids.device),
                        proto,
                        region,
                    )
            # Estimate overlap before any edit. An upstream clamp must not erase the
            # very evidence used to decide whether subsequent layers should clamp.
            overlap = {}
            mask_statistics = {}
            if mode == "null":

                def localize(layer, h):
                    h = native(layer, h)
                    if layer not in goals:
                        return h if native_bank is not None else None
                    _, proto, region = goals[layer]
                    u = (
                        h.float() @ frames[layer, SLICES[sl]].T
                        - centers[layer, SLICES[sl]]
                    )
                    if self.modern:
                        from neural_mri.belief.calibration_v21 import vertices
                        from neural_mri.models.unit_ball import ball, posterior
                        from neural_mri.schemas.mesh_3d import mesh

                        wings = opt.get("wings", False)
                        mu, parts = vertices(cal, layer, wings)
                        tau, slope = cal["radial"][layer, 0]
                        r, direction, _ = ball(u, 0, float(tau), float(slope))
                        b, _ = posterior(
                            r,
                            direction,
                            torch.as_tensor(mu, device=h.device),
                            float(cal["temperature"][layer, 0]),
                        )
                        mask_v = np.isin(parts, region.cpu().numpy())
                        if opt.get("brush"):
                            loc = mesh(wings).s
                            mask_v = np.zeros(len(loc), dtype=bool)
                            for point in opt["brush"]:
                                mask_v |= (parts == PARTS.index(point["part"])) & (
                                    np.abs(loc - point["s"]) < 0.18
                                )
                        mass = b[..., 1:][
                            ...,
                            torch.as_tensor(np.flatnonzero(mask_v), device=h.device),
                        ].sum(-1)
                        effective = (mass / (1 - b[..., 0] + 1e-5)).clamp(0, 1)
                        overlap[layer] = torch.where(
                            b[..., 0] < 0.5, effective, 0.0
                        ).amax()
                        active = (b[..., 0] < 0.5).to(mass.dtype)
                        mask_statistics[layer] = torch.stack(
                            (
                                mass.amax(),
                                (mass * active).sum() / active.sum().clamp_min(1),
                                overlap[layer],
                            )
                        )
                        return h if native_bank is not None else None
                    score = (
                        torch.nn.functional.normalize(u, dim=-1)
                        @ torch.nn.functional.normalize(proto, dim=-1).T
                    )
                    relative = (
                        12
                        * (
                            score.index_select(-1, region)
                            - score.amax(-1, keepdim=True)
                        )
                    ).exp()
                    if opt.get("brush"):
                        all_slopes = torch.as_tensor(
                            cal["length"][layer], device=h.device
                        )
                        longitudinal = []
                        for part_id in region.cpu().tolist():
                            slope = all_slopes[part_id]
                            location = (
                                0.5
                                + ((u - proto[part_id]) * slope).sum(-1)
                                / (slope.square().sum() + 1e-5)
                            ).clamp(0, 1)
                            points = [
                                float(item["s"])
                                for item in opt["brush"]
                                if item["part"] == PARTS[part_id]
                            ]
                            gap = (min(points) - location).clamp_min(0) + (
                                location - max(points)
                            ).clamp_min(0)
                            longitudinal.append(torch.exp(-0.5 * (gap / 0.18).square()))
                        relative = relative * torch.stack(longitudinal, -1)
                    overlap[layer] = relative.amax(-1, keepdim=True)
                    return h if native_bank is not None else None

                with token_hooks(self.bb, self.bb.band, cue_span, localize):
                    self.bb.model(**x, use_cache=False, logits_to_keep=1)
            span_targets = {}
            if (
                goals
                and mode in ("steer", "guard")
                and self.cfg.get("use_source_spans", {}).get(sl)
            ):
                from neural_mri.belief.span_targets import BINS, target as source_target

                source = source_target(
                    self.source_spans.get(name, {}), sl, opt, guard_pressure
                )
                if source is not None:
                    for j, layer in enumerate(self.bb.band):
                        values = torch.as_tensor(source[j], device=ids.device)
                        # Retain the point brush's longitudinal displacement.
                        if sl == "body" and opt.get("brush"):
                            brush = opt["brush"]
                            lengths = cal["length"][
                                layer, [PARTS.index(item["part"]) for item in brush]
                            ]
                            offset = np.average(
                                lengths
                                * np.array([item["s"] - 0.5 for item in brush])[
                                    :, None
                                ],
                                axis=0,
                                weights=[item["weight"] for item in brush],
                            )
                            values = values + torch.as_tensor(
                                offset, dtype=values.dtype, device=values.device
                            )
                        span_targets[layer] = values
            for k in range(tokens):
                collect = {}
                selected = layer_list if k == 0 else self.bb.band

                def read(layer, h):
                    row = frames[layer]
                    zz = h.float() @ row.T
                    modified = False
                    if native_bank is not None and layer in self.bb.band:
                        from neural_mri.models.subspace_bank import Bank

                        h = (
                            Bank.gate(native_bank, layer, h, row)
                            if name == "v21"
                            else native(layer, h)
                        )
                        zz = h.float() @ row.T
                        modified = True
                    if layer in goals and k <= 10:
                        s = SLICES[sl]
                        target, proto, region = goals[layer]
                        u = zz[..., s] - centers[layer, s]
                        if mode == "null":
                            delta = -u * overlap[layer]
                        elif layer in span_targets:
                            values = span_targets[layer]
                            if k == 0:
                                cue_index = (
                                    torch.linspace(
                                        0, BINS - 1, h.shape[1] - 1, device=ids.device
                                    )
                                    .round()
                                    .long()
                                )
                                goal = torch.cat(
                                    (
                                        values.index_select(0, cue_index),
                                        values[BINS : BINS + 1],
                                    )
                                )
                            else:
                                goal = values[BINS + k]
                            delta = goal - u
                        else:
                            delta = target[min(k, len(target) - 1)] - u
                        if self.modern and k == 0 and span_mode == "reply":
                            delta = torch.cat(
                                [torch.zeros_like(delta[:, :-1]), delta[:, -1:]], dim=1
                            )
                        update = (
                            (delta @ row[s])
                            * gate
                            * (0.80**k)
                            * (1.0 if mode == "null" else gain)
                        )
                        cap = (
                            0.60
                            * h.float().norm(dim=-1, keepdim=True)
                            / update.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        ).clamp(max=1)
                        h = (h.float() + cap * update).to(h.dtype)
                        zz = h.float() @ row.T
                        modified = True
                    if name == "v21" and layer in self.bb.band:
                        h = native_bank.bridge(layer, h, row)
                        zz = h.float() @ row.T
                        modified = True
                    collect[layer] = zz[0, -1]
                    return h if modified else None

                with token_hooks(self.bb, selected, cue_span if k == 0 else -1, read):
                    out = self.bb.model(
                        input_ids=ids,
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                past = out.past_key_values
                logit = out.logits[0, -1].float()
                if seen and not self.modern:
                    old = torch.tensor(list(set(seen)), device=ids.device)
                    v = logit[old]
                    logit[old] = torch.where(v > 0, v / 1.08, v * 1.08)
                if mask:
                    logit.masked_fill_(self.english, -torch.inf)
                # Mouth evidence uses the full conditioned model distribution before sampling truncation.
                probs = logit.softmax(-1).cpu().numpy()
                values, indices = (logit / 0.7).topk(20)
                p = values.softmax(-1)
                p[(p.cumsum(0) - p) > 0.85] = 0
                nxt = indices[:1] if self.modern else indices[torch.multinomial(p, 1)]
                z = torch.stack([collect[layer] for layer in selected]).cpu().numpy()
                state = snapshot(z[layers] if k == 0 else z, layers)
                if mode == "guard":
                    state["guard_triggered"] = bool(goals)
                if k == 0:
                    depths = [
                        snapshot(z[layer : layer + 1], [layer]) for layer in layer_list
                    ]
                    if emit:
                        emit(dict(type="depth", layers=depths))
                if nxt.item() in self.stop_ids:
                    break
                seen.append(nxt.item())
                full = self.bb.tokenizer.decode(
                    seen, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                # A partial UTF-8 token can complete only on a later step.
                display = full.rstrip("\ufffd")
                piece = display[len("".join(pieces)) :]
                pieces.append(piece)
                m, d, coverage = mouth.read(probs, state["b"], state["r"])
                labels = ["null", *self.labels[sl]]
                event = dict(
                    type="token",
                    k=k + 1,
                    tok_k=piece,
                    token_id=seen[-1],
                    r_k=state["r"],
                    p_null_k=state["p_null"],
                    D_MvM=d,
                    mouth=m,
                    mind_top=labels[int(np.argmax(state["b"]))],
                    mouth_top=labels[int(np.argmax(m))],
                    indicator_mass=coverage,
                    state=state,
                    elapsed=time.monotonic() - start,
                )
                if emit:
                    emit(event)
                trace.append(event)
                ids = nxt.view(1, 1)
        return dict(
            text="".join(pieces),
            ids=seen,
            trace=trace,
            depths=depths,
            guard_pressure=guard_pressure,
            guard_signals=guard_signals,
            pre_mask_overlap={
                layer: values.tolist() for layer, values in mask_statistics.items()
            },
            guard_triggered=bool(goals) if mode == "guard" else None,
            seconds=time.monotonic() - start,
        )

    @torch.inference_mode()
    def score_base(self, prompt, ids):
        if not ids:
            return None
        x, _ = self.bb.batch([prompt])
        tail = torch.tensor([ids], device="mps")
        with checkpoint(self.bb, "base"):
            scores = self.bb.model(
                input_ids=torch.cat([x["input_ids"], tail[:, :-1]], 1),
                use_cache=False,
                logits_to_keep=len(ids),
            ).logits.float()
        return float(torch.nn.functional.cross_entropy(scores[0], tail[0]))
