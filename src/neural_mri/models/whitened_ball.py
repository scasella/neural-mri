"""Detached CPU estimation of presence, anatomical contrasts and centroid whitening."""

from dataclasses import dataclass
import numpy as np
from scipy.special import expit, softmax
from neural_mri.discovery.intrinsic_unfold import remove_carriers


def bands(n):
    return dict(
        single=[n - 3],
        mid=list(range(round(0.60 * n), round(0.76 * n) + 1)),
        late=list(range(n - 6, n)),
    )


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def cosine_median(rows):
    u = normalize(rows)
    return float(np.median((u @ u.T)[np.triu_indices(len(u), 1)]))


def ridge(x, y):
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += max(float(np.trace(gram) / len(x)) * 0.025, 1e-5)
    return x.T @ np.linalg.solve(gram, y)


@dataclass
class Frame:
    neutral: np.ndarray
    domain: np.ndarray
    axis: np.ndarray
    proj: np.ndarray
    white: np.ndarray
    centers: np.ndarray
    proto: np.ndarray
    regions: np.ndarray
    radial: np.ndarray
    scale: np.ndarray
    tau: np.ndarray
    numb: np.ndarray

    def decode(self, h, tau=None):
        h = np.asarray(h, dtype="f")
        r = expit(((h - self.neutral) @ self.axis - self.radial[0]) * self.radial[1])
        u = normalize(((h - self.domain) @ self.proj.T) @ self.white)
        active = (u @ self.proto.T) * (
            r[..., None] * (self.tau if tau is None else tau)
        )
        origin = np.log(len(self.proto)) + 6.5 * (0.45 - r)
        return r, softmax(np.concatenate([origin[..., None], active], axis=-1), axis=-1)

    def contrast(self, idx, alpha, beta):
        return beta * self.scale * self.axis + alpha * (
            (self.centers[idx] - self.centers.mean(0)) @ self.proj
        )

    def calibrate(self, active, neutral, labels):
        a = np.median((active - self.neutral) @ self.axis)
        b = np.median((neutral - self.neutral) @ self.axis)
        if a > b:
            slope = (3.2 + 3.2) / (a - b)
            self.radial = np.array([(a + b) / 2, slope], dtype="f")

        def loss(t):
            _, p = self.decode(active, t)
            mass = np.stack([p[:, 1:][:, self.regions == k].sum(-1) for k in labels])
            present = np.isin(labels, self.regions)
            nll = -np.log(mass.diagonal()[present].clip(1e-12)).mean()
            if len(self.proto) < 15:
                return nll
            cond = p[:, 1:] / p[:, 1:].sum(-1, keepdims=True).clip(1e-20)
            entropy = -(cond * np.log(cond.clip(1e-30))).sum(1).mean() / np.log(
                len(self.proto)
            )
            top = np.partition(cond, -15, axis=-1)[:, -15:].sum(1).mean()
            return nll + 5 * max(0.0, entropy - 0.42) + 3 * max(0.0, 0.70 - top)

        self.tau = np.float32(min(range(10, 37, 2), key=loss))


def fit_frame(
    active,
    neutral,
    family,
    labels,
    chart,
    m,
    vertex_region,
    vertex_s=None,
    position=None,
    numb=None,
):
    h, n = np.asarray(active, "f"), np.asarray(neutral, "f")
    labels = np.asarray(labels)
    domain, origin = h.mean(0), n.mean(0)
    axis = normalize(domain - origin)
    x = h - domain
    x = remove_carriers(x - (x @ axis)[:, None] * axis, family)
    classes = np.arange(max(labels) + 1)
    if set(classes) != set(labels):
        raise ValueError("Every coordinate anchor needs fit examples")
    cent = np.stack([x[labels == c].mean(0) for c in classes])
    y = np.asarray(chart, "f")
    y = (y - y.mean(0)) / y.std(0).clip(0.001)
    dirs = ridge(x, y).T
    basis = [axis]
    for v in np.concatenate([dirs, np.linalg.svd(cent, full_matrices=False)[2], x]):
        q = v.copy()
        for _ in range(2):
            old = np.stack(basis)
            q -= (old @ q) @ old
        if np.linalg.norm(q) < max(1e-6, np.linalg.norm(v) * 1e-4):
            continue
        q = normalize(q)
        basis.append(q if q[np.argmax(abs(q))] >= 0 else -q)
        if len(basis) == m + 1:
            break
    if len(basis) != m + 1:
        raise ValueError("Insufficient rank for the requested frame")
    proj = np.stack(basis[1:])
    coords = cent @ proj.T
    cov = coords.T @ coords / max(1, len(coords) - 1)
    val, vec = np.linalg.eigh(cov)
    white = (vec / np.sqrt(val.clip(0) + max(0.025 * val.mean(), 1e-6))) @ vec.T
    vr = np.asarray(vertex_region)
    verts = coords[vr].copy()
    if position is not None:
        for c in classes:
            ix = labels == c
            t = np.asarray(position)[ix]
            tc = t - t.mean()
            slope = tc @ (x[ix] @ proj.T) / (tc @ tc + 0.15)
            verts[vr == c] += (np.asarray(vertex_s)[vr == c, None] - t.mean()) * slope
    s = (h - origin) @ axis
    a = float(np.median(s))
    radial = np.array([a / 2, 6.4 / max(a, 1e-5)], "f")
    diff = (np.asarray(numb, "f").mean(0) if numb is not None else origin) - domain
    return Frame(
        origin,
        domain,
        axis,
        proj,
        white,
        coords,
        normalize(verts @ white),
        vr,
        radial,
        np.float32(s.std()),
        np.float32(24),
        (diff @ axis) * axis + (diff @ proj.T) @ proj,
    )


def save_frames(path, frames):
    np.savez(
        path,
        **{
            f"{sl}.{l}.{k}": v
            for (sl, l), f in frames.items()
            for k, v in vars(f).items()
        },
    )


def load_frames(path):
    grouped = {}
    with np.load(path) as data:
        for key in data.files:
            sl, l, k = key.split(".")
            grouped.setdefault((sl, int(l)), {})[k] = data[key]
    return {key: Frame(**values) for key, values in grouped.items()}
