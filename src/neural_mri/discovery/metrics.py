"""Geometry statistics computed on detached CPU features."""

from typing import Protocol
import numpy as np


from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


class Landmark(Protocol):
    part: str
    s: float


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def geometry(
    centroids: np.ndarray,
    p: np.ndarray,
    distances: np.ndarray,
    pairs: list,
    scale: np.ndarray,
) -> dict:
    h = centroids - centroids.mean(0)
    energy = np.linalg.eigvalsh(h @ h.T).clip(0)
    z = h @ p.T
    rsa = spearmanr(
        pdist(unit(z / scale)), squareform(distances, checks=False)
    ).statistic
    # Fit the Householder normal on half the pairs, test the other half.
    left, right = np.array(pairs).T
    fit_left, fit_right = z[left[::2]], z[right[::2]]
    center = (fit_left + fit_right).mean(0) / 2
    cross = (fit_left - center).T @ (fit_right - center)
    # Householder squared error is constant + 4 n.T @ cross @ n.
    # The smallest eigenvector therefore gives the least-squares reflection.
    normal = np.linalg.eigh((cross + cross.T) / 2)[1][:, 0]
    a, b = z[left[1::2]] - center, z[right[1::2]] - center
    reflected = a - 2 * (a @ normal)[:, None] * normal
    return dict(
        ev=float(np.square(z).sum() / np.maximum(energy.sum(), 1e-12)),
        pr=float(energy.sum() ** 2 / np.maximum(energy @ energy, 1e-12)),
        rsa=float(rsa),
        mirror=float((unit(reflected) * unit(b)).sum(1).mean()),
    )


def gradient(
    train_z: np.ndarray,
    train_rows: list[Landmark],
    test_z: np.ndarray,
    test_rows: list[Landmark],
) -> tuple[float, dict]:
    """Score within-limb ridge on novel phrasing with position-grouped holdout folds."""
    results = {}
    for part in sorted(
        {
            r.part
            for r in test_rows
            if "_" in r.part and r.part.startswith(("right", "left"))
        }
    ):
        a = [i for i, r in enumerate(train_rows) if r.part == part]
        b = [i for i, r in enumerate(test_rows) if r.part == part]
        if len(b) < 2:
            continue
        targets = np.array([test_rows[i].s for i in b])
        estimates = np.empty(len(b))
        # Hold out the entire test position from the calibration set in each fold.
        for position in np.unique(targets):
            fit = [i for i in a if not np.isclose(train_rows[i].s, position)]
            probe = Ridge(alpha=0.25).fit(train_z[fit], [train_rows[i].s for i in fit])
            fold = targets == position
            estimates[fold] = probe.predict(test_z[np.array(b)[fold]])
        results[part] = float(r2_score(targets, estimates))
    return float(np.mean(list(results.values()))), results
