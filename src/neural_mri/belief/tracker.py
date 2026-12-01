"""Depth-specific empirical calibration and posterior geometry on a surface."""

from __future__ import annotations
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neural_mri.models.loader import Backbone
    from neural_mri.models.subspace import Frames
    from neural_mri.schemas.mesh_3d import Mesh
    from neural_mri.schemas.stimuli_body import Stimulus
import numpy as np
import torch
from scipy.special import softmax, expit
from sklearn.linear_model import Ridge
from neural_mri.discovery.metrics import unit
from neural_mri.schemas.mesh_3d import mesh


def rbf(surface: Mesh, vertices: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Interpolate unit prototypes using the intrinsic surface metric."""
    distances = surface.geo[:, vertices]
    # Subtract per-vertex maximum before exponentiation, including wing tips.
    weights = softmax(-np.square(distances / 0.16), axis=1)
    return unit(weights @ codes)


class Tracker:
    """Read one checkpoint using independent per-depth calibration arrays."""

    def __init__(self, arrays: dict):
        self.a = arrays

    def project(
        self, layer: int, h: np.ndarray, family: int | None = None
    ) -> np.ndarray:
        a = self.a
        bias = a["bias"][layer] if family is None else a["family_bias"][layer, family]
        return unit((h @ a["p"][layer].T - bias) / a["sd"][layer])

    @lru_cache(maxsize=96)
    def prototypes(self, layer: int, wings: bool) -> np.ndarray:
        m = mesh(wings)
        rows = [
            (i, m.landmark(str(p), float(s)))
            for i, (p, s) in enumerate(zip(self.a["parts"], self.a["s"]))
            if wings or not str(p).endswith("wing")
        ]
        indices, vertices = np.array(rows).T
        return rbf(m, vertices, self.a["codes"][layer, indices])

    def posterior(self, layer: int, h: np.ndarray, wings: bool) -> np.ndarray:
        return softmax(
            self.a["tau"][layer]
            * (self.project(layer, h) @ self.prototypes(layer, wings).T),
            axis=-1,
        )

    def read(self, layer: int, h: np.ndarray, wings: bool) -> dict:
        m = mesh(wings)
        b = self.posterior(layer, h, wings)
        peak = int(b.argmax())
        a = self.a
        own = expit(
            (h @ a["own"][layer] - a["own_bias"][layer]) * a["own_slope"][layer]
        )
        affect = np.clip(h @ a["affect_w"][layer].T + a["affect_b"][layer], -1, 1)
        return dict(
            layer=layer,
            mass=b.tolist(),
            vertex=peak,
            region=str(m.parts[peak]),
            centroid=(b @ m.xyz).tolist(),
            radius=float(np.sqrt(b @ m.geo[peak] ** 2)),
            entropy=float(-(b * np.log(np.maximum(b, 1e-30))).sum() / np.log(len(b))),
            ownership=float(own),
            affect=affect.tolist(),
        )


@torch.inference_mode()
def capture(
    bb: Backbone, texts: list[str], batch: int, layers: list[int] | None = None
) -> np.ndarray:
    """Collect post-block reply-start states with no retained gradient graph."""
    from neural_mri.models.hooks import residuals

    layers = list(range(bb.n)) if layers is None else layers
    output = []
    for i in range(0, len(texts), batch):
        inputs, _ = bb.batch(texts[i : i + batch])
        with residuals(bb.layers, layers) as states:
            bb.model(**inputs, use_cache=False, logits_to_keep=1)
        output.append(
            torch.stack([states[layer] for layer in layers], 1).float().cpu().numpy()
        )
    return np.concatenate(output)


def principal_rows(x: np.ndarray, own: np.ndarray, m: int = 8) -> np.ndarray:
    x = x - (x @ own)[:, None] * own
    vals, vectors = np.linalg.eigh(x @ x.T)
    rows = vectors[:, -m:].T @ x / np.sqrt(vals[-m:].clip(1e-8))[:, None]
    return np.linalg.qr(np.vstack((rows[::-1], own)).T)[0].T.copy()


def calibrate(
    bb: Backbone, cfg: dict, frames: Frames | None = None
) -> tuple[Tracker, list[Stimulus], np.ndarray]:
    """Fit frames, template offsets, place prototypes, temperature and auxiliary probes."""
    from neural_mri.schemas.stimuli_body import PARTS, panel, deconfound, GENERAL
    from neural_mri.schemas.stimuli_affect import AFFECT

    rows = panel(PARTS, cfg["calibration_positions"], [0, 3, 5])
    h = capture(bb, [r.text for r in rows], cfg["probe_batch"])
    fam = np.array([r.family for r in rows])
    de = deconfound(h, fam)
    owns = np.array([r.own for r in rows], bool)
    keys = list(dict.fromkeys((r.part, r.s) for r in rows))
    groups = [[i for i, r in enumerate(rows) if (r.part, r.s) == key] for key in keys]
    centroids = de[groups].mean(1)
    affect = [item for story in AFFECT for item in story]
    extra = capture(bb, [s for s, _ in affect] + GENERAL, cfg["probe_batch"])
    arrays = {}
    for layer in range(bb.n):
        direction = unit(de[owns, layer].mean(0) - de[~owns, layer].mean(0))
        q = principal_rows(centroids[:, layer], direction)
        p, own = q[:-1], q[-1]
        if frames is not None and layer in bb.reg:
            p_t, u_t = frames(layer)
            p, own = p_t.detach().cpu().numpy(), u_t.detach().cpu().numpy()
        projected = h[:, layer] @ p.T
        bias = projected.mean(0)
        fb = np.stack(
            [
                projected[fam == f].mean(0) if np.any(fam == f) else bias
                for f in range(7)
            ]
        )
        sd = (projected - fb[fam]).std(0).clip(1e-4)
        z = unit((projected - fb[fam]) / sd)
        codes = unit(z[groups].mean(1))
        # Leave one phrasing out of each prototype while selecting inverse temperature.
        target = np.array([keys.index((r.part, r.s)) for r in rows])
        logits, targets = [], []
        for f in np.unique(fam):
            anchors = unit(
                np.stack([z[[i for i in g if fam[i] != f]].mean(0) for g in groups])
            )
            logits.append(z[fam == f] @ anchors.T)
            targets.append(target[fam == f])
        scores, y = np.concatenate(logits), np.concatenate(targets)
        tau = min(
            (2.0, 4.0, 8.0, 12.0, 16.0),
            key=lambda t: (
                -np.log(
                    softmax(scores * t, axis=1)[np.arange(len(y)), y].clip(1e-12)
                ).mean()
            ),
        )
        ownership = h[:, layer] @ own
        difference = ownership[owns].mean() - ownership[~owns].mean()
        affect_probe = Ridge(alpha=2.0).fit(
            extra[: len(affect), layer], np.array([v for _, v in affect], np.float32)
        )
        vals = dict(
            p=p,
            own=own,
            bias=bias,
            family_bias=fb,
            sd=sd,
            codes=codes,
            tau=tau,
            own_bias=(ownership[owns].mean() + ownership[~owns].mean()) / 2,
            own_slope=difference / max(ownership.var(), 1e-6),
            radius=np.median(np.linalg.norm(projected, axis=1)),
            neutral=(extra[len(affect) :, layer] @ p.T).mean(0),
            affect_w=affect_probe.coef_,
            affect_b=affect_probe.intercept_,
        )
        for k, v in vals.items():
            arrays.setdefault(k, []).append(v)
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
    arrays.update(
        parts=np.array([p for p, _ in keys]),
        s=np.array([s for _, s in keys], np.float32),
    )
    return Tracker(arrays), rows, h
