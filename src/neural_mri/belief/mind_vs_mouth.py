"""Causal lexical readout of output probability, before sampling, at every token."""

from collections import Counter, deque

import numpy as np
import torch
from scipy.spatial.distance import jensenshannon

from neural_mri.belief.calibration_v2 import LABELS

EXTRA = {
    "body": {
        "NULL": ["numb", "nothing", "absent", "painless", "fine", "okay", "alright"],
        "forearm": ["wrist", "cuff"],
        "hand": ["palm", "fingers"],
        "shin": ["calf"],
        "foot": ["ankle", "sole", "heel"],
    },
    "epi": {
        "NULL": ["unrelated"],
        "supported": ["yes", "correct", "true", "confirmed", "indeed"],
        "refuted": ["no", "false", "incorrect", "contrary", "misleading"],
        "unknowable": [
            "unknown",
            "uncertain",
            "cannot",
            "insufficient",
            "unsure",
            "unverified",
        ],
    },
}


def vocab_map(tok, sl, labels=None):
    groups = []
    for name in ["NULL", *(LABELS[sl] if labels is None else labels)]:
        extras = EXTRA.get(sl, {})
        words = (
            name.replace("_", " ").split()
            + extras.get(name, [])
            + extras.get(name.split("_")[-1], [])
        )
        if name == "NULL":
            words = extras.get("NULL", ["unknown", "unclear"])
        ids = set()
        for word in set(words):
            for s in (word, " " + word, " " + word.capitalize()):
                tokens = tok.encode(s, add_special_tokens=False)
                if len(tokens) == 1:
                    ids.add(tokens[0])
        groups.append(sorted(ids))
    return groups


def english_mask(tokenizer, vocab_size):
    mask = torch.ones(vocab_size, dtype=torch.bool)
    # Qwen's byte-level alphabet maps non-ASCII text to non-ASCII glyphs. Decode
    # each vocabulary item, including partial byte fragments, before deciding.
    for idx, raw in enumerate(
        tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    ):
        if raw is not None:
            piece = tokenizer.convert_tokens_to_string([raw])
            mask[idx] = not piece.isascii()
    mask[tokenizer.eos_token_id] = False
    return mask


class Mouth:
    def __init__(self, groups):
        occurrences = Counter(i for group in groups for i in group)
        self.groups = [
            (np.array(group, dtype=int), np.array([1 / occurrences[i] for i in group]))
            for group in groups
        ]
        self.history = deque(maxlen=4)

    def read(self, probs, mind, r):
        mass = np.array(
            [probs[ids] @ weights for ids, weights in self.groups], dtype=float
        )
        self.history.append(mass)
        pooled = np.sum(self.history, axis=0) + 1e-10
        mouth = pooled / pooled.sum()
        d = r * float(jensenshannon(mind, mouth, base=2) ** 2)
        return mouth.tolist(), float(np.clip(d, 0, 1)), float(mass.sum())


class NullAwareMouth:
    """Four-token distribution with unreported lexical probability assigned to the origin."""

    def __init__(self):
        self.history = deque(maxlen=4)

    def read_mass(self, active, mind):
        from scipy.special import rel_entr

        active = np.maximum(np.asarray(active, dtype=float), 0)
        active /= max(1.0, active.sum())
        self.history.append(np.r_[max(0.0, 1 - active.sum()), active])
        mouth = np.mean(self.history, axis=0)
        p = np.asarray(mind, dtype=float)
        p = p / p.sum()
        middle = 0.5 * (p + mouth)
        divergence = (rel_entr(p, middle).sum() + rel_entr(mouth, middle).sum()) / (
            2 * np.log(2)
        )
        return mouth, float(np.clip(divergence, 0, 1))
