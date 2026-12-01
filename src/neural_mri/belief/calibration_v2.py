"""Fit checkpoint-specific readouts on separate calibration prompts, at every depth."""

from contextlib import nullcontext

import numpy as np
import torch
from scipy.special import expit, softmax

from neural_mri.discovery.metrics import unit
from neural_mri.models.metal_memory import metal_pool
from neural_mri.models.hooks import residuals
from neural_mri.models.subspace_bank import SLICES, token_hooks
from neural_mri.schemas.panels_v2 import CONTROLS, panel
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.schemas.stimuli_spatial_tom import LANDMARKS, XY

LABELS = {
    "body": PARTS,
    "world": LANDMARKS,
    "agent": LANDMARKS,
    "epi": ["supported", "refuted", "unknowable"],
}


@torch.no_grad()
def capture(bb, texts, batch, bank=None):
    result = np.empty((len(texts), bb.n, bb.width), np.float16)
    frames = bank.frames() if bank else {}
    for i in range(0, len(texts), batch):
        x, _ = bb.batch(texts[i : i + batch])
        gate = (
            token_hooks(
                bb,
                bb.band,
                0 if hasattr(bank, "bridges") else -1,
                lambda layer, h: bank.gate(layer, h, frames[layer]),
            )
            if bank
            else nullcontext()
        )
        with metal_pool(), gate, residuals(bb.layers, range(bb.n)) as states:
            bb.model(**x, use_cache=False, logits_to_keep=1)
        result[i : i + batch] = (
            torch.stack(list(states.values()), 1).to(torch.float16).cpu().numpy()
        )
    return result


def heading_features(heading):
    theta = np.array(heading) * np.pi / 4
    return np.stack([np.cos(theta), np.sin(theta)], -1)


def spatial_features(rows, sl):
    return np.column_stack(
        [
            XY[[r[sl] for r in rows]],
            heading_features(
                [r["agent_heading"] if sl == "agent" else r["heading"] for r in rows]
            ),
            np.ones(len(rows)),
        ]
    ).astype("f")


def ridge(a, b, penalty=0.02):
    return np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ b).astype("f")


def signed_qr(rows):
    q, r = np.linalg.qr(np.asarray(rows, dtype="f").T)
    return (q * np.where(r.diagonal() < 0, -1.0, 1.0)).T.astype("f")


def layout(rows):
    groups = {
        sl: np.array(
            [
                i
                for i, r in enumerate(rows)
                if r["lens"] == ("spatial" if sl in ("world", "agent") else sl)
            ]
        )
        for sl in SLICES
    }
    labels = {
        sl: np.array(
            [
                PARTS.index(rows[i]["part"])
                if sl == "body"
                else rows[i]["stance" if sl == "epi" else sl]
                for i in idx
            ]
        )
        for sl, idx in groups.items()
    }
    return groups, labels


def initial_rows(x, rows, idx, labels, neutral):
    candidates = []

    def principal(h, k):
        centered = h - h.mean(0)
        _, v = np.linalg.eigh(centered @ centered.T)
        return unit(v[:, -k:][:, ::-1].T @ centered)

    for sl in SLICES:
        h = x[idx[sl]]
        data = [rows[i] for i in idx[sl]]
        means = np.array(
            [
                h[labels[sl] == i].mean(0) if np.any(labels[sl] == i) else h.mean(0)
                for i in range(len(LABELS[sl]))
            ]
        )
        if sl == "body":
            # Remove the shared task instruction before PCA so anatomical angles can separate.
            families = np.array([r["family"] for r in data])
            anatomical = h.copy()
            for f in np.unique(families):
                anatomical[families == f] -= h[families == f].mean(0)
            common = unit(h.mean(0) - neutral)
            anatomical -= np.outer(anatomical @ common, common)
            by_part = np.stack(
                [anatomical[labels[sl] == i].mean(0) for i in range(len(LABELS[sl]))]
            )
            axes = principal(by_part, 8)
            # Admit enough shared cue magnitude to match typical inter-region variation.
            # The neutral calibration fixes radial scale; the contrast PCs preserve direction.
            signal = np.median(np.linalg.norm(by_part @ axes.T, axis=1))
            magnitude = np.linalg.norm(h.mean(0) - neutral)
            axes[-1] = unit(axes[-1] + min(1.0, signal / max(magnitude, 1e-6)) * common)
            candidates.extend(axes)
            owner = np.array([r["own"] for r in data])
            candidates.append(h[owner == 1].mean(0) - h[owner == 0].mean(0))
        elif sl in ("world", "agent"):
            features = spatial_features(data, sl)
            candidates.extend(ridge(features, h - neutral))
        else:
            candidates.extend(principal(means, 2))
            candidates.append(h.mean(0) - neutral)
            candidates.extend(principal(h, 2))
            conf = np.array([r["conflict"] for r in data])
            candidates.append(h[conf == 1].mean(0) - h[conf == 0].mean(0))
    return signed_qr(candidates)


def calibration(bb, cfg, bank=None):
    rows = panel(cfg["calibration_n"], 0)
    texts = [r["text"] for r in rows] + CONTROLS
    hidden = capture(bb, texts, cfg["probe_batch"], bank)
    idx, labels = layout(rows)
    data = {}
    fixed = (
        {k: v.detach().cpu().numpy() for k, v in bank.frames().items()} if bank else {}
    )

    def add(k, v):
        data.setdefault(k, []).append(v)

    for layer in range(bb.n):
        h = hidden[:, layer].astype("f")
        rest = h[len(rows) :]
        decay = 0.97 ** np.arange(len(rest) - 1, -1, -1)
        baseline = np.average(rest, axis=0, weights=decay).astype("f")
        p = (
            fixed[layer]
            if layer in fixed
            else initial_rows(h, rows, idx, labels, baseline)
        )
        z = h @ p.T
        center = baseline @ p.T
        add("rows", p)
        add("centers", center)
        radii = []
        for sl, s in SLICES.items():
            active = z[idx[sl], s] - center[s]
            rho = np.linalg.norm(active, axis=1)
            null = np.linalg.norm(z[len(rows) :, s] - center[s], axis=1)
            lo = max(float(np.quantile(null, 0.8)), 0.01)
            hi = max(float(np.quantile(rho, 0.25)), lo * 1.15)
            tau = (lo + hi) / 2
            slope = max(4 / max(hi - lo, 0.01), 6 / tau)
            radii.append((tau, slope))
            prototypes = np.stack(
                [
                    active[labels[sl] == i].mean(0)
                    if np.any(labels[sl] == i)
                    else active.mean(0)
                    for i in range(len(LABELS[sl]))
                ]
            )
            add(sl + "_anchors", prototypes)
            info = [rows[i] for i in idx[sl]]
            if sl == "body":
                # Direction and longitudinal gradient are separately identifiable for every part.
                ends = []
                for j, proto in enumerate(prototypes):
                    take = labels[sl] == j
                    lengths = np.array([r["s"] for r in info])[take] - 0.5
                    centered = active[take] - proto
                    ends.append((lengths @ centered) / (lengths @ lengths + 0.1))
                add("length", np.stack(ends))
            if sl in ("agent", "world"):
                coords = spatial_features(info, sl)
                add(sl + "_encode", ridge(coords, active))
                add(
                    sl + "_decode",
                    ridge(
                        np.column_stack([active, np.ones(len(active))]), coords[:, :4]
                    ),
                )
            if sl in ("body", "epi"):
                axis = 8 if sl == "body" else 24
                binary = np.array(
                    [r["own" if sl == "body" else "conflict"] for r in info]
                )
                val = z[idx[sl], axis]
                a, b = val[binary == 0].mean(), val[binary == 1].mean()
                add(
                    sl + "_binary",
                    [(a + b) / 2, np.clip(4 / (b - a + 1e-8), -100, 100)],
                )
        add("radial", radii)
    return {k: np.asarray(v, dtype="f") for k, v in data.items()}


def decode(cal, layers, z, sl, winged=True):
    """Decode aligned rows for a single token and pool probabilities across its band."""
    s = SLICES[sl]
    j = list(SLICES).index(sl)
    u = z[:, s] - cal["centers"][layers, s]
    rho = np.linalg.norm(u, axis=-1, keepdims=True)
    tau, slope = cal["radial"][layers, j].T
    r = expit(slope * (rho[:, 0] - tau)).clip(1e-7, 1 - 1e-6)
    anchors = unit(cal[sl + "_anchors"][layers])
    if sl == "epi" and "epi_unit" in cal:
        anchors = cal["epi_unit"][layers]
    modern = "temperature" in cal
    groups = None
    if modern and sl == "body":
        from neural_mri.belief.calibration_v21 import vertices

        anchors, groups = vertices(cal, layers, winged)
    temperature = cal["temperature"][layers, j, None] if modern else 12
    logits = (
        temperature * r[:, None] * np.einsum("ld,lvd->lv", u / (rho + 1e-6), anchors)
    )
    if sl == "body" and not winged and not modern:
        logits[:, [i for i, p in enumerate(PARTS) if p.endswith("wing")]] = -1000
    origin = np.log(logits.shape[1]) + 6.5 * (0.45 - r) if modern else 20 * (0.55 - r)
    b = softmax(np.column_stack([origin, logits]), axis=1).mean(0)
    cond = b[1:] / max(1e-30, b[1:].sum())
    entropy = -(cond * np.log(cond.clip(1e-12))).sum() / np.log(len(cond)) * (1 - b[0])
    vertex_mass = None
    if groups is not None:
        vertex_mass = b[1:]
        b = np.r_[b[0], np.bincount(groups, weights=vertex_mass, minlength=len(PARTS))]
        cond = b[1:] / max(1e-30, b[1:].sum())
    ret = dict(
        r=float(r.mean()), p_null=float(b[0]), b=b.tolist(), entropy=float(entropy)
    )
    if vertex_mass is not None:
        ret["vertices"] = vertex_mass.tolist()
    if sl in ("world", "agent"):
        coords = np.einsum(
            "ld,ldk->lk",
            np.column_stack([u, np.ones(len(u))]),
            cal[sl + "_decode"][layers],
        ).mean(0)
        xy = cal.get("xy", XY)
        variance = cond @ np.square(xy - cond @ xy).sum(-1)
        ret.update(
            spread=float(np.sqrt(max(variance, 0))),
            xy=coords[:2].clip(-1, 1).tolist(),
            heading=float(np.degrees(np.arctan2(coords[3], coords[2])) % 360),
        )
    if sl in ("body", "epi"):
        bias, scale = cal[sl + "_binary"][layers].T
        ret["ownership" if sl == "body" else "conflict"] = float(
            expit((z[:, 8 if sl == "body" else 24] - bias) * scale).mean()
        )
    if sl == "body":
        direction = cal["length"][layers]
        along = ((u[:, None, :] - cal["body_anchors"][layers]) * direction).sum(-1) / (
            (direction**2).sum(-1) + 1e-5
        )
        positions = np.clip(0.5 + np.mean(along, axis=0), 0, 1)
        ret.update(s=float(positions[int(cond.argmax())]), s_by_part=positions.tolist())
    return ret


@torch.inference_mode()
def prefix_anchors(bb, cfg, cal, bank):
    """Calibrate the causal targets at the same prefix positions used in interchange training."""
    from neural_mri.schemas.panels_v2 import pairs
    from neural_mri.training.logit_cache import prefix

    if cfg.get("revision") == 21:
        from neural_mri.schemas.panels_v21 import cases as pairs
    steps = 11
    prototypes = np.repeat(cal["body_anchors"][:, :, None, :], steps, axis=2)
    counts = np.zeros(len(PARTS), dtype=int)
    sums = np.zeros_like(prototypes)
    frames = torch.as_tensor(cal["rows"], device="mps")
    with np.load(cfg["out"] / "teacher_top64.npz") as cache:
        names = cache["prompts"].tolist()
        for case in pairs(cfg["pairs"]):
            if case["slice"] != "body":
                continue
            seq = cache[f"{names.index(case['teacher'])}_seq"]
            x, pos = prefix(bb, case["src"], seq[:steps])
            span = pos
            if cfg.get("revision") == 21 and hasattr(bank, "bridges"):
                from neural_mri.models.hooks import cue_positions

                span = cue_positions(
                    bb.tokenizer, case["src"], pos, x.shape[1], x.device
                )
            j = PARTS.index(case["part"])
            states = {}

            def read(layer, h):
                if bank is not None:
                    h = bank.gate(layer, h, frames[layer])
                states[layer] = (h.float() @ frames[layer, :8].T)[
                    0, -min(steps, len(seq)) :
                ]
                return h if bank is not None else None

            with token_hooks(bb, bb.band, span, read):
                bb.model(input_ids=x, use_cache=False, logits_to_keep=1)
            z = (
                torch.stack([states[layer] for layer in bb.band]).cpu().numpy()
                - cal["centers"][bb.band, None, :8]
            )
            if z.shape[1] < steps:
                z = np.pad(z, ((0, 0), (0, steps - z.shape[1]), (0, 0)), mode="edge")
            sums[bb.band, j] += z
            counts[j] += 1
    for j in np.flatnonzero(counts):
        prototypes[bb.band, j] = sums[bb.band, j] / counts[j]
    return prototypes
