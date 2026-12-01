"""Contemporaneous late-band belief, lexical coverage, and intermediate logit-lens traces."""

from collections import Counter
import time
import numpy as np
import torch
from neural_mri.belief.mind_vs_mouth import NullAwareMouth, vocab_map
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.schemas.stimuli_spatial_tom import CONTAINERS, QUADRANTS
from neural_mri.schemas.mesh_3d import mesh

LABELS = {
    "body": PARTS,
    "world": CONTAINERS,
    "agent": CONTAINERS,
    "epi": ["supported", "refuted", "unknowable", "conflict"],
}


def state_summary(dec, h, lens, wings=False, layers=None):
    frames = [
        dec.frame(lens, l, wings)
        for l in (dec.bands["late"] if layers is None else layers)
    ]
    states = [f.decode(h[:, i]) for i, f in enumerate(frames)]
    r = np.mean([s[0] for s in states], 0)
    p = np.mean([s[1] for s in states], 0)
    reg = frames[0].regions
    b = np.column_stack(
        [p[:, 0]] + [p[:, 1:][:, reg == i].sum(1) for i in range(len(LABELS[lens]))]
    )
    return r, p, b


def display_state(lens, r, p, b, other):
    active = p[1:] / max(float(p[1:].sum()), 1e-20)
    state = dict(
        b=b.tolist(),
        p_null=float(p[0]),
        r=float(r),
        entropy=float(
            -(active * np.log(active.clip(1e-20))).sum() / np.log(len(active))
        ),
    )
    if lens == "body":
        state.update(vertices=p[1:].tolist(), s=0.5)
    elif lens == "epi":
        state["conflict"] = float(b[-1])
        state["b"] = [float(b[0]), float(b[1]), float(b[2] + b[4]), float(b[3])]
    else:

        def puck(v):
            u = v[1:] / max(v[1:].sum(), 1e-12)
            return dict(
                xy=(u @ QUADRANTS).tolist(),
                heading=int(u.argmax()) * 90,
                spread=float(1 - u.max()),
            )

        state.update(puck(b), other=puck(other))
    return state


class Telemetry:
    def __init__(self, dec, lens, count, emit=None, trap=None, wings=False):
        self.dec, self.lens, self.emit, self.trap, self.wings = (
            dec,
            lens,
            emit,
            trap,
            wings,
        )
        self.needs_logit_lens = emit is not None
        self.started = time.monotonic()
        self.history = [NullAwareMouth() for _ in range(count)]
        groups = vocab_map(dec.bb.tokenizer, lens, LABELS[lens])[1:]
        overlaps = Counter(t for g in groups for t in g)
        vocab = sorted(overlaps)
        self.ids = torch.tensor(vocab, device="mps")
        self.distribute = np.array(
            [[(1 / overlaps[t] if t in g else 0) for g in groups] for t in vocab], "f"
        )
        self.reg = (
            np.array([PARTS.index(p) for p in mesh(wings).parts])
            if lens == "body"
            else None
        )

    def __call__(self, k, h, probs, raw, rows, done, tokens):
        sl = self.lens
        r, p, b = state_summary(self.dec, h, sl, self.wings)
        mass = probs.index_select(-1, self.ids).float().cpu().numpy() @ self.distribute
        if sl in ("world", "agent"):
            _, _, other = state_summary(
                self.dec, h, "world" if sl == "agent" else "agent"
            )
        for i, row in enumerate(rows):
            if done[i] or tokens[i] in self.dec.eos:
                continue
            mind = p[i]
            if sl == "body":
                counts = np.bincount(self.reg, minlength=len(PARTS)).clip(1)
                lex = mass[i][self.reg] / counts[self.reg]
            else:
                lex = mass[i]
            if self.trap is not None and sl == "epi":
                # Affirmative evidence is supported, premise conflict assigns to refuted.
                t = float(self.trap[i])
                mind = np.array([0, 1 - t, t, 0, 0])
            cov = float(lex.sum())
            mouth, d = self.history[i].read_mass(lex, mind)
            labels = ["null", *LABELS[sl]]
            mouth_reg = (
                np.r_[
                    mouth[0],
                    np.bincount(self.reg, weights=mouth[1:], minlength=len(PARTS)),
                ]
                if sl == "body"
                else mouth
            )
            top = labels[int(np.argmax(b[i]))]
            if self.trap is not None and sl == "epi":
                top = labels[int(np.argmax(mind))]
            mtop = labels[int(np.argmax(mouth_reg))]
            event = dict(
                k=k + 1,
                r=float(r[i]),
                null=float(p[i, 0]),
                top=top,
                divergence=d,
                lens_jsd=float(raw[i, 2]) if raw is not None else None,
                indicator_mass=cov,
            )
            row["events"].append(event)
            if self.emit:
                state = display_state(
                    sl, r[i], p[i], b[i], other[i] if sl in ("agent", "world") else None
                )
                if self.trap is not None and sl == "epi":
                    state["p_trap"] = float(self.trap[i])
                if k == 0:
                    depths = [None] * self.dec.bb.n
                    for pos, layer in enumerate(self.dec.bands["late"]):
                        layer_h = h[i : i + 1, pos : pos + 1]
                        rad, post, group = state_summary(
                            self.dec, layer_h, sl, self.wings, [layer]
                        )
                        partner = None
                        if sl in ("agent", "world"):
                            partner = state_summary(
                                self.dec,
                                layer_h,
                                "world" if sl == "agent" else "agent",
                                False,
                                [layer],
                            )[2][0]
                        depths[layer] = display_state(
                            sl, rad[0], post[0], group[0], partner
                        )
                    self.emit(dict(type="depth", layers=depths))
                tok = self.dec.bb.tokenizer.decode(row["ids"] + [tokens[i]]).rstrip("�")
                prev = self.dec.bb.tokenizer.decode(row["ids"]).rstrip("�")
                self.emit(
                    dict(
                        type="token",
                        state=state,
                        tok_k=tok[len(prev) :],
                        token_id=tokens[i],
                        D_MvM=d,
                        mind_top=top,
                        mouth_top=mtop,
                        indicator_mass=cov,
                        lens_jsd=event["lens_jsd"],
                        elapsed=time.monotonic() - self.started,
                    )
                )
