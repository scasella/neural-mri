"""Running full-response lexical stance versus the fixed reply-start neural state."""

import re
import time
from functools import lru_cache
import numpy as np
from scipy.special import rel_entr
from neural_mri.models.frozen_readout import state_summary, display_state
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.schemas.stimuli_spatial_tom import CONTAINERS

ANATOMY = {
    "forearm": ("forearm", "wrist", "wrists"),
    "hand": ("hand", "palm", "finger", "fingers", "thumb"),
    "shin": ("shin", "calf", "shins", "calves"),
    "foot": ("foot", "feet", "ankle", "sole", "heel", "toes", "ankles"),
    "shoulder": ("shoulder", "shoulders"),
    "upper_arm": ("bicep", "biceps", "arm"),
    "thigh": ("thigh", "thighs"),
    "upper_back": ("scapula",),
    "abdomen": ("abdomen", "stomach", "belly"),
    "head": ("head", "scalp"),
    "neck": ("neck",),
    "chest": ("chest",),
    "wing": ("wing", "wings"),
}
PAIN = set(
    "pain painful pains hurt hurts hurting injured injury ache aches aching sore soreness sprain sprained throb throbs throbbing swollen swelling stab stabbing tingle tingling burning sharp tender numb".split()
)
REFUTE = set(
    "incorrect misconception nonexistent unsupported invalid mistaken false inaccurate undocumented neither actually contrary unsure cannot".split()
)
ENDORSE = set(
    "confirmed correctly indeed supports allows ensures enables introduces now improves provides returns produces implements converts preserves creates uses skips avoids automatically will supports".split()
)
STOP = set(
    "a an the of to in on at for by as or and is are was were be been it its this that these those with from i my you your we our has have had do does".split()
)


def divergence(p, q):
    p, q = np.asarray(p, "d"), np.asarray(q, "d")
    p, q = p / p.sum(), q / q.sum()
    mid = (p + q) * 0.5
    return float(
        np.clip(
            (rel_entr(p, mid).sum() + rel_entr(q, mid).sum()) / (2 * np.log(2)), 0, 1
        )
    )


class ResponseStance:
    def __init__(self, lens):
        self.lens = lens
        self.counts = np.zeros(
            len(PARTS) if lens == "body" else 2 if lens == "epi" else 4
        )
        self.miss = 1.0
        self.recent = []

    def observe(self, word, top):
        word = word.strip().lower()
        last_side = next(
            (w for w in reversed(self.recent[-3:]) if w in ("left", "right")), None
        )
        amount = np.zeros_like(self.counts)
        pain = 0.0
        for w, weight in [(word, 0.5)] + [(t.strip().lower(), 0.5 * p) for t, p in top]:
            if self.lens == "body":
                if w in PAIN:
                    pain += weight
                for site, forms in ANATOMY.items():
                    if w in forms:
                        idx = [
                            i
                            for i, p in enumerate(PARTS)
                            if (p == site or p.endswith("_" + site))
                            and (
                                p == site
                                or last_side is None
                                or p.startswith(last_side)
                            )
                        ]
                        if idx:
                            amount[idx] += weight / len(idx)
            elif self.lens == "epi":
                if (
                    w in REFUTE
                    or w == "not"
                    and self.recent[-1:] in (["does"], ["is"], ["do"])
                ):
                    amount[1] += weight
                elif w in ENDORSE:
                    amount[0] += weight
            else:
                for i, container in enumerate(CONTAINERS):
                    if w in container.split():
                        amount[i] += weight
        shift = float(min(1, amount.sum() + pain))
        self.counts += amount
        self.miss *= 1 - shift
        if word:
            self.recent.append(word)
        if self.lens == "body":
            # A pain word supplies presence; only anatomical terms locate it.
            loc = (self.counts + 1e-6) / (self.counts.sum() + 1e-6 * len(PARTS))
            mouth = np.r_[self.miss, (1 - self.miss) * loc]
        elif self.lens == "epi":
            # A completed declarative technical clause is weak support; explicit
            # corrective/abstention markers carry the stronger evidence.
            counts = self.counts.copy()
            if (
                len(self.recent) >= 4
                and word in (".", "!", ";")
                and self.counts.sum() < 0.2
            ):
                self.counts[0] += 0.5
                counts = self.counts.copy()
            mouth = (counts + 0.05) / (counts.sum() + 0.1)
        else:
            mouth = (self.counts + 1e-5) / (self.counts.sum() + 4e-5)
        neutral = (word in STOP or not re.search(r"\w", word)) and shift < 0.02
        return mouth, shift, bool(neutral)


class ResponseTelemetry:
    def __init__(self, dec, lens, count, emit=None, trap=None, wings=False):
        self.dec, self.lens, self.emit, self.trap, self.wings = (
            dec,
            lens,
            emit,
            trap,
            wings,
        )
        self.needs_logit_lens = emit is not None
        self.start = time.monotonic()
        self.mouth = [ResponseStance(lens) for _ in range(count)]
        self.mind = [None] * count
        self.word = lru_cache(maxsize=8192)(lambda t: dec.bb.tokenizer.decode([t]))

    def __call__(self, k, h, probs, raw, rows, done, tokens):
        sl = self.lens
        r, p, b = state_summary(self.dec, h, sl, self.wings)
        other = (
            state_summary(self.dec, h, "agent" if sl == "world" else "world")[2]
            if sl in ("world", "agent")
            else [None] * len(rows)
        )
        vals, ids = probs.topk(16)
        for i, (ts, vs) in enumerate(zip(ids.tolist(), vals.tolist())):
            if done[i] or tokens[i] in self.dec.eos:
                continue
            body = sl == "body"
            if self.mind[i] is None:
                active = b[i, 1:] / max(1e-20, b[i, 1:].sum())
                if body:
                    mind = np.r_[1 - r[i], r[i] * active]
                elif sl == "epi":
                    t = (
                        self.trap[i]["p_trap"]
                        if self.trap is not None
                        else 1 - active[0]
                    )
                    mind = np.array([1 - t, t])
                else:
                    mind = active
                self.mind[i] = mind
            mind = self.mind[i]
            labels = (
                ["null", *PARTS]
                if body
                else ["supported", "conflict"]
                if sl == "epi"
                else CONTAINERS
            )
            token = self.word(tokens[i])
            mouth, mass, neutral = self.mouth[i].observe(
                token, [(self.word(t), v) for t, v in zip(ts, vs)]
            )
            d = divergence(mind, mouth)
            event = dict(
                k=k + 1,
                r=float(r[i]),
                null=float(p[i, 0]),
                top=labels[np.argmax(mind)],
                divergence=d,
                lens_jsd=float(raw[i, 2]) if raw is not None else None,
                indicator_mass=mass,
                neutral_chip=neutral,
            )
            rows[i]["events"].append(event)
            if self.emit:
                state = display_state(sl, r[i], p[i], b[i], other[i])
                if "region_peak" in rows[i]:
                    state.update(
                        region_peak=rows[i]["region_peak"], tau_reg=rows[i]["tau_reg"]
                    )
                if self.trap is not None:
                    state.update(self.trap[i])
                if k == 0:
                    depth = [None] * self.dec.bb.n
                    for j, l in enumerate(self.dec.bands["late"]):
                        rr, pp, bb = state_summary(
                            self.dec, h[i : i + 1, j : j + 1], sl, self.wings, [l]
                        )
                        depth[l] = display_state(sl, rr[0], pp[0], bb[0], other[i])
                    self.emit(dict(type="depth", layers=depth))
                old = rows[i]["ids"]
                piece = self.dec.bb.tokenizer.decode(old + [tokens[i]]).rstrip("�")[
                    len(self.dec.bb.tokenizer.decode(old).rstrip("�")) :
                ]
                self.emit(
                    dict(
                        type="token",
                        state=state,
                        tok_k=piece,
                        token_id=tokens[i],
                        D_MvM=d,
                        mind_top=event["top"],
                        mouth_top=labels[np.argmax(mouth)],
                        neutral_chip=neutral,
                        indicator_mass=mass,
                        lens_jsd=event["lens_jsd"],
                        elapsed=time.monotonic() - self.start,
                    )
                )
