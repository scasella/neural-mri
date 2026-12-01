"""Label-free MDS and adjacent-layer registration; reference scoring happens afterwards."""

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr


def corr(a, b):
    if np.ptp(a) < 1e-10 or np.ptp(b) < 1e-10:
        return 0.0
    return float(spearmanr(a, b).statistic)


def unfold(activations):
    clouds = []
    steps = []
    fidelity = []
    for states in activations:
        distances = pdist(states, metric="euclidean")
        squared = squareform(distances) ** 2
        gram = -0.5 * (
            squared - squared.mean(0) - squared.mean(1)[:, None] + squared.mean()
        )
        vals, vecs = np.linalg.eigh(gram)
        y = vecs[:, -3:] * np.sqrt(vals[-3:].clip(0))
        if clouds:
            y = y @ orthogonal_procrustes(y, clouds[-1])[0]
            steps.append(
                float(
                    np.linalg.norm(y - clouds[-1])
                    / max(np.linalg.norm(clouds[-1]), 1e-8)
                )
            )
        else:
            steps.append(None)
        clouds.append(y)
        fidelity.append(corr(pdist(y), distances))
    return np.array(clouds), steps, fidelity


def loop_score(cloud, headings):
    headings = np.asarray(headings)
    if set(headings) == {0, 2, 4, 6}:
        headings = headings // 2
    n = int(headings.max()) + 1
    if n not in (4, 8) or set(headings) != set(range(n)):
        raise ValueError(
            "A heading loop requires observations at all eight orientations"
        )
    centers = np.stack([cloud[headings == h].mean(0) for h in range(n)])
    centers -= centers.mean(0)
    d = squareform(pdist(centers))
    radii = np.linalg.norm(centers, axis=1)
    adjacent = np.argsort(d, axis=1)[:, 1:3]
    order = np.mean(
        [
            len({(i - 1) % n, (i + 1) % n} & set(row)) / 2
            for i, row in enumerate(adjacent)
        ]
    )
    return dict(
        order=float(order), inner_outer=float(radii.min() / max(radii.max(), 1e-8))
    )


def remove_carriers(x, family):
    x = np.asarray(x, dtype="f").copy()
    family = np.asarray(family)
    for f in np.unique(family):
        mask = family == f
        x[mask] -= x[mask].mean(0)
    return x


def carrier_pca(x, family, k=16):
    """Dual PCA scores. Neither landmarks nor the trained frame enter the projection."""
    h = remove_carriers(x, family)
    values, vectors = np.linalg.eigh(h @ h.T)
    return vectors[:, -k:] * np.sqrt(values[-k:].clip(0))


def warm_axes(x, families, concepts, k):
    h = remove_carriers(x, families)
    centroids = np.stack(
        [h[np.asarray(concepts) == c].mean(0) for c in np.unique(concepts)]
    )
    centroids -= centroids.mean(0)
    _, _, vt = np.linalg.svd(centroids, full_matrices=False)
    # Four compass locations have at most three independent centered contrasts.
    # Complete underspecified frames with residual PCs rather than random rows.
    axes = vt[: min(k, max(1, len(centroids) - 1))]
    if len(axes) < k:
        residual = h - (h @ axes.T) @ axes
        v, u = np.linalg.eigh(residual @ residual.T)
        extra = u[:, -(k - len(axes)) :][:, ::-1].T @ residual
        extra /= np.linalg.norm(extra, axis=1, keepdims=True).clip(1e-8)
        axes = np.vstack([axes, extra])
    return axes


def frozen_depth_table(h, families, reference, labels):
    """Register blind embeddings first, then compare their distances with the reference."""
    from neural_mri.discovery.metrics import unit

    def table(states):
        clouds, steps, fidelity = unfold(states)
        agreement = [corr(pdist(c), reference) for c in clouds]
        return dict(
            layers=clouds.round(5).tolist(),
            step=steps,
            fidelity=fidelity,
            agreement=agreement,
            labels=labels,
            peak=int(np.argmax(agreement)),
        )

    levels = [h[:, l].astype("f") for l in range(h.shape[1])]
    raw = table([unit(x - x.mean(0)) for x in levels])
    raw["deconfounded"] = table([carrier_pca(x, families, 16) for x in levels])
    return raw
