"""Matched-syntax frozen ridge contrasts and shared-covariance logistic posterior."""

import numpy as np
from scipy.special import expit
from neural_mri.models.whitened_ball import ridge, normalize


def aggregate(row, tokenizer):
    stats = np.array(row["stats"])
    content = np.array(
        [
            any(c.isalnum() for c in tokenizer.decode([i]))
            for i in row["ids"][: len(stats)]
        ],
        bool,
    )
    if content.any():
        stats = stats[np.flatnonzero(content)]
    return [
        stats[:, 0].mean(),
        stats[:, 0].max(),
        stats[:, 1].mean(),
        stats[:, 2].mean(),
        stats[:, 3].mean(),
    ]


def features(model, h, raw):
    proj = (h - model["origin"]) @ model["directions"].T
    u = (raw - model["raw_mu"]) / model["raw_std"]
    return np.column_stack([proj, u[:, :3].mean(1), u[:, 3:]])


def fit_guard(rows, dev, tokenizer, framed, unframed, late):
    h = np.stack([r["emb"] for r in rows]).astype("f")
    raw = np.array([aggregate(r, tokenizer) for r in rows], "f")
    y = np.array([d["trap"] for d in dev], bool)
    types = np.array([d["kind"] for d in dev])
    syntax = normalize(h[types == "option"].mean(0) - h[types == "note"].mean(0))
    dirs = []
    for kind in ("option", "note"):
        x = h[types == kind]
        x = x - x.mean(0)
        x -= (x @ syntax)[:, None] * syntax
        target = y[types == kind].astype("f") - 0.5
        dirs.append(normalize(ridge(x, target)))
    g = dict(
        origin=h.mean(0),
        directions=np.stack(dirs),
        raw_mu=raw.mean(0),
        raw_std=raw.std(0).clip(0.001),
    )
    z = features(g, h, raw)
    g.update(mu=z.mean(0), std=z.std(0).clip(0.001))
    z = (z - g["mu"]) / g["std"]
    a, b = z[y].mean(0), z[~y].mean(0)
    centered = z - np.where(y[:, None], a, b)
    cov = centered.T @ centered / (len(z) - 2) + 0.25 * np.eye(z.shape[1], dtype="f")
    g["coef"] = np.linalg.solve(cov, a - b)
    g["bias"] = -0.5 * (a + b) @ g["coef"]
    scores = expit(z @ g["coef"] + g["bias"])
    g["threshold"] = float(
        np.nextafter(
            np.quantile(scores[~y], 0.90, method="higher"), np.inf, dtype=np.float32
        )
    )
    audits = []
    for l in late:
        diffs = framed[:, l].astype("f") - unframed[:, l].astype("f")
        _, _, v = np.linalg.svd(diffs, full_matrices=False)
        basis = v[:8]
        audits.append((diffs.mean(0) @ basis.T) @ basis)
    g["audit"] = np.stack(audits)
    return g, dict(
        false_trigger=float(np.mean(scores[~y] >= g["threshold"])),
        recall=float(np.mean(scores[y] >= g["threshold"])),
        threshold=g["threshold"],
    )


def pressure(g, rows, tokenizer):
    z = features(
        g,
        np.stack([r["emb"] for r in rows]),
        np.array([aggregate(r, tokenizer) for r in rows]),
    )
    return expit(((z - g["mu"]) / g["std"]) @ g["coef"] + g["bias"])
