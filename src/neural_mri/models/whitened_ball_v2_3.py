"""Carrier-adjusted centroid PCA with truncated whitening and regional calibration."""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from neural_mri.discovery.intrinsic_unfold import remove_carriers, corr
from neural_mri.models.whitened_ball import Frame, normalize, cosine_median


def centroid_axes(h, neutral, family, labels, dim=8):
    h = np.asarray(h, "f")
    origin, domain = np.asarray(neutral, "f").mean(0), h.mean(0)
    axis = normalize(domain - origin)
    x = h - domain
    x = remove_carriers(x - (x @ axis)[:, None] * axis, family)
    cent = np.stack([x[labels == i].mean(0) for i in range(max(labels) + 1)])
    cent -= cent.mean(0)
    _, sigma, vt = np.linalg.svd(cent, full_matrices=False)
    proj = vt[:dim].copy()
    proj *= np.where(proj[np.arange(dim), np.abs(proj).argmax(1)] < 0, -1, 1)[:, None]
    return (
        origin,
        domain,
        axis,
        x,
        cent @ proj.T,
        proj,
        sigma[:dim] ** 2 / (len(cent) - 1),
    )


def tapered_frame(h, neutral, family, labels, position, mesh, parts, numb):
    labels = np.asarray(labels)
    origin, domain, axis, x, cent, proj, var = centroid_axes(h, neutral, family, labels)
    regions = np.array([parts.index(p) for p in mesh.parts])
    vertices = cent[regions].copy()
    for i in np.unique(regions):
        ix = labels == i
        t = np.asarray(position)[ix]
        t0 = t - t.mean()
        slope = t0 @ (x[ix] @ proj.T) / (t0 @ t0 + 0.15)
        vertices[regions == i] += (mesh.s[regions == i, None] - t.mean()) * slope
    loc = [mesh.landmark(p, 0.5) for p in parts if p in mesh.parts]
    available = np.unique(regions)
    dist = squareform(mesh.geo[np.ix_(loc, loc)], checks=False)
    radial_values = (np.asarray(h, "f") - origin) @ axis
    med = np.median(radial_values)
    displacement = numb.mean(0) - domain
    frame = Frame(
        origin,
        domain,
        axis,
        proj,
        None,
        cent,
        None,
        regions,
        np.array([med / 2, 6.4 / max(1e-5, med)], "f"),
        np.float32(radial_values.std()),
        np.float32(0),
        (displacement @ axis) * axis + (displacement @ proj.T) @ proj,
    )
    best = None
    for k in (3, 4):
        for rel in (0.01, 0.1, 1.0):
            lam = max(var[k - 1] * rel, 1e-8)
            scale = np.full(8, 0.2 / np.sqrt(max(var[k - 1], 1e-8)), dtype="f")
            scale[:k] = 1 / np.sqrt(var[:k] + lam)
            frame.white = np.diag(scale)
            frame.proto = normalize(vertices * scale)
            cs = cosine_median(cent * scale)
            rsa = float(corr(pdist(normalize(cent[available] * scale)), dist))
            for tau in (12, 18, 24, 30, 36):
                _, p = frame.decode(h, tau)
                cond = p[:, 1:] / p[:, 1:].sum(1, keepdims=True)
                top = float(np.partition(cond, -15, axis=1)[:, -15:].sum(1).mean())
                merit = (abs(cs) <= 0.25, rsa + top)
                if best is None or merit > best[0]:
                    best = (
                        merit,
                        frame.white.copy(),
                        frame.proto.copy(),
                        tau,
                        dict(
                            k=k,
                            lam=float(lam),
                            tau=tau,
                            cosine=cs,
                            fit_rsa=rsa,
                            fit_top15=top,
                        ),
                    )
    _, frame.white, frame.proto, tau, diag = best
    frame.tau = np.float32(tau)
    return frame, diag


def regional_threshold(positive, opposite):
    positive, opposite = np.asarray(positive), np.asarray(opposite)
    candidates = np.r_[
        positive, opposite, np.nextafter(max(positive.max(), opposite.max()), np.inf)
    ]
    scores = [
        (np.mean(positive >= t) - np.mean(opposite >= t), -np.mean(opposite >= t), t)
        for t in candidates
        if np.mean(opposite >= t) < 0.10
    ]
    return float(max(scores)[-1])
