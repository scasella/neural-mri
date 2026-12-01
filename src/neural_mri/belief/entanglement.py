"""Fit measured off-target changes to strength and concept distance."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neural_mri.belief.tracker import Tracker
    from neural_mri.schemas.mesh_3d import Mesh
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression


def distances(tracker: Tracker, band: list[int]) -> tuple[list[str], np.ndarray]:
    names = sorted(set(tracker.a["parts"].tolist()))
    matrices = []
    for layer in band:
        codes = tracker.a["codes"][layer]
        centers = np.stack([codes[tracker.a["parts"] == p].mean(0) for p in names])
        matrices.append(cdist(centers, centers))
    # Per-layer coordinates can rotate independently.
    return names, np.mean(matrices, axis=0)


def fit(
    names: list[str], d: np.ndarray, observations: list[tuple[str, float, np.ndarray]]
) -> dict:
    """Estimate absolute spillover and cross-validate by complete intervention target."""
    x, y, ds = [], [], []
    for source, alpha, shift in observations:
        i = names.index(source)
        for j, value in enumerate(shift):
            if j != i:
                x.append([alpha, alpha * d[i, j]])
                y.append(abs(value))
                ds.append(d[i, j])
    # Leave complete target regions out when estimating predictive error.
    groups = np.repeat([p for p, _, _ in observations], len(names) - 1)
    x, y = np.array(x), np.array(y)
    predictions = np.zeros_like(y)
    for name in set(groups):
        test = groups == name
        predictions[test] = (
            LinearRegression(fit_intercept=False)
            .fit(x[~test], y[~test])
            .predict(x[test])
        )
    reg = LinearRegression(fit_intercept=False).fit(x, y)
    by_strength = {}
    for a in np.unique(x[:, 0]):
        sel = x[:, 0] == a
        by_strength[str(a)] = (
            float(pearsonr(np.array(ds)[sel], y[sel]).statistic)
            if y[sel].std() > 0
            else None
        )
    return dict(
        names=names,
        d=d.tolist(),
        coef=reg.coef_.tolist(),
        distance_r=by_strength,
        heldout_mae=float(abs(y - predictions.clip(0)).mean()),
        n=len(y),
        observations=[
            dict(target=p, alpha=a, delta=list(map(float, v)))
            for p, a, v in observations
        ],
    )


def predict(fit_result: dict, surface: Mesh, vertex: int, alpha: float) -> dict:
    part = str(surface.parts[vertex])
    i = fit_result["names"].index(part)
    b0, b1 = fit_result["coef"]
    shifts = {
        p: max(0.0, alpha * (b0 + b1 * d))
        for p, d in zip(fit_result["names"], fit_result["d"][i])
    }
    # The displayed geodesic radius covers region landmarks above 0.25 absolute logits.
    landmarks = [
        surface.landmark(p, 0.5)
        for p, s in shifts.items()
        if p != part and p in surface.parts and s >= 0.25
    ]
    radius = float(max((surface.geo[vertex, j] for j in landmarks), default=0.0))
    segments = []
    if radius:
        ds = surface.geo[vertex]
        tri = surface.faces
        active = tri[(ds[tri].min(1) < radius) & (ds[tri].max(1) >= radius)]
        for face in active:
            crossings = []
            for a, b in zip(face, np.roll(face, -1)):
                if (ds[a] < radius) != (ds[b] < radius):
                    t = (radius - ds[a]) / (ds[b] - ds[a])
                    crossings.append(
                        ((1 - t) * surface.xyz[a] + t * surface.xyz[b]).tolist()
                    )
            if len(crossings) == 2:
                segments.extend(crossings)
    return dict(
        region=part, shifts=shifts, radius=radius, ring=segments, threshold=0.25
    )
