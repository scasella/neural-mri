"""Zero-label Unsupervised Manifold Miner for GrassmannianBSF blocks.

Operates strictly on training activations (`split == 0`) and unlabeled token metadata.
Never reads `corpus_audit.json` or any ground-truth stream/concept labels.
Computes Stable Rank, Lexical Entropy, Topological Shape (Wheel/Dial/Tree/Surface),
cross-prompt k-NN smoothness, ranks all blocks, selects the Top-16, and locks
4 geometric poles per block strictly on training geometry.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from neural_mri.telescope import read_json, save_json
from neural_mri.telescope.featurizers import GrassmannianBSF, load_trained_featurizers
from neural_mri.telescope.harvest import render_snippet


def lexical_entropy_bits(token_ids: np.ndarray) -> float:
    """Shannon entropy (bits) of the surface token distribution."""
    if len(token_ids) == 0:
        return 0.0
    _, counts = np.unique(token_ids, return_counts=True)
    p = counts.astype(np.float64) / float(counts.sum())
    return float(-np.sum(p * np.log2(np.clip(p, 1e-12, 1.0))))


def stable_rank(Z: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (stable_rank, eigenvalues_desc, mean_vec, pca_components_rows)."""
    Z64 = np.asarray(Z, dtype=np.float64)
    mean = Z64.mean(axis=0)
    Zc = Z64 - mean
    cov = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)
    eigvecs = eigvecs[:, order]  # columns are PCs
    # Deterministic sign convention on eigenvectors
    for j in range(eigvecs.shape[1]):
        idx = int(np.argmax(np.abs(eigvecs[:, j])))
        if eigvecs[idx, j] < 0:
            eigvecs[:, j] *= -1.0
    s1 = float(eigvals.sum())
    s2 = float((eigvals * eigvals).sum())
    sr = float((s1 * s1) / s2) if s2 > 1e-18 else 1.0
    return sr, eigvals, mean, eigvecs.T  # components: (4, 4), rows are PC1..PC4


def gromov_delta_hyperbolicity(
    Z: np.ndarray, max_points: int = 80, n_quads: int = 4000, seed: int = 42
) -> tuple[float, float]:
    """Normalized Gromov 4-point delta-hyperbolicity (mean_delta_rel, q90_delta_rel)."""
    rng = np.random.default_rng(seed)
    n = len(Z)
    if n < 8:
        return 0.5, 0.5
    if n > max_points:
        sel = rng.choice(n, size=max_points, replace=False)
        pts = Z[sel].astype(np.float64)
    else:
        pts = Z.astype(np.float64)
    D = squareform(pdist(pts, metric="euclidean"))
    diam = float(D.max())
    if diam <= 1e-12:
        return 0.5, 0.5
    m = len(pts)
    quads = rng.integers(0, m, size=(n_quads, 4))
    a, b, c, d = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    s1 = D[a, b] + D[c, d]
    s2 = D[a, c] + D[b, d]
    s3 = D[a, d] + D[b, c]
    stacked = np.sort(np.stack([s1, s2, s3], axis=1), axis=1)  # ascending
    deltas = 0.5 * (stacked[:, 2] - stacked[:, 1]) / diam
    return float(deltas.mean()), float(np.quantile(deltas, 0.95))


def classify_topology(
    Z: np.ndarray,
    prompt_ids: np.ndarray,
    sr: float,
    mean_vec: np.ndarray,
    pca_rows: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Classify block geometry into Wheel/Ring, Curved Dial, Branching Tree, or Concept Surface."""
    rng = np.random.default_rng(seed)
    Z64 = Z.astype(np.float64)
    Zc = Z64 - mean_vec
    P = Zc @ pca_rows.T  # (N, 4)
    p2d = P[:, :2]
    r2d = np.linalg.norm(p2d, axis=1)
    angles = np.arctan2(p2d[:, 1], p2d[:, 0])  # [-pi, pi]

    # 1. Wheel / Cyclic Ring metrics (rejecting isotropic 2D Gaussian blobs where core_to_rim ~ 1.75 & hole_ratio ~ 0.48)
    oct_bins = np.floor(((angles + math.pi) / (2.0 * math.pi)) * 8.0).astype(int) % 8
    oct_counts = np.bincount(oct_bins, minlength=8).astype(np.float64)
    oct_p = oct_counts / max(oct_counts.sum(), 1.0)
    oct_ent = float(-np.sum(oct_p * np.log2(np.clip(oct_p, 1e-12, 1.0))) / 3.0)  # [0, 1]
    min_oct_frac = float(oct_p.min())
    q15 = float(np.quantile(r2d, 0.15))
    q50 = float(np.quantile(r2d, 0.50))
    hole_ratio = float(q15 / max(q50, 1e-12))

    # Area-normalized core-to-rim density ratio: ~1.75 for 2D Gaussian, < 0.70 for true hollow ring
    n_core = float((r2d < 0.45 * q50).sum())
    n_rim = float(((r2d >= 0.75 * q50) & (r2d <= 1.25 * q50)).sum())
    core_to_rim = (n_core / (0.45 ** 2)) / max(n_rim / (1.25 ** 2 - 0.75 ** 2), 1e-6)

    # Also evaluate uncentered Top-K shell ringness around the true origin void ||z|| < r_min
    norms_orig = np.linalg.norm(Z64, axis=1)
    un_z = Z64 / np.clip(norms_orig[:, None], 1e-8, None)
    _, _, Vt_un = np.linalg.svd(un_z, full_matrices=False)
    p2_un = Z64 @ Vt_un[:2].T
    r2_un = np.linalg.norm(p2_un, axis=1)
    ang_un = np.arctan2(p2_un[:, 1], p2_un[:, 0])
    oct_un = np.bincount(
        np.floor(((ang_un + math.pi) / (2.0 * math.pi)) * 8.0).astype(int) % 8,
        minlength=8,
    ).astype(np.float64)
    oct_un_p = oct_un / max(oct_un.sum(), 1.0)
    oct_un_ent = float(-np.sum(oct_un_p * np.log2(np.clip(oct_un_p, 1e-12, 1.0))) / 3.0)
    min_oct_un = float(oct_un_p.min())
    q15_un = float(np.quantile(r2_un, 0.15))
    q50_un = float(np.quantile(r2_un, 0.50))
    hole_un = float(q15_un / max(q50_un, 1e-12))
    n_core_un = float((r2_un < 0.45 * q50_un).sum())
    n_rim_un = float(((r2_un >= 0.75 * q50_un) & (r2_un <= 1.25 * q50_un)).sum())
    core_to_rim_un = (n_core_un / (0.45 ** 2)) / max(n_rim_un / (1.25 ** 2 - 0.75 ** 2), 1e-6)

    # Subsample up to 400 points for k-NN & clustering metrics
    n_sub = min(len(Z64), 400)
    sub_idx = rng.choice(len(Z64), size=n_sub, replace=False) if len(Z64) > n_sub else np.arange(len(Z64))
    Z_sub = Zc[sub_idx]
    ang_sub = angles[sub_idx]
    ang_un_sub = ang_un[sub_idx]
    pid_sub = prompt_ids[sub_idx]

    D_sub = squareform(pdist(Z_sub, metric="euclidean"))
    np.fill_diagonal(D_sub, np.inf)
    k_nn = min(10, max(2, n_sub - 1))
    nn_idx = np.argpartition(D_sub, kth=k_nn - 1, axis=1)[:, :k_nn]

    # Cyclic angular consistency of k-NN neighbors in R^4
    ang_diff = np.abs(ang_sub[:, None] - ang_sub[nn_idx])
    ang_diff = np.minimum(ang_diff, 2.0 * math.pi - ang_diff)
    cyclic_knn_c = float((ang_diff <= (math.pi / 4.0)).mean())

    ang_diff_un = np.abs(ang_un_sub[:, None] - ang_un_sub[nn_idx])
    ang_diff_un = np.minimum(ang_diff_un, 2.0 * math.pi - ang_diff_un)
    cyclic_knn_un = float((ang_diff_un <= (math.pi / 4.0)).mean())

    # Cross-prompt k-NN generalization & local coherence
    cross_prompt_knn = float((pid_sub[:, None] != pid_sub[nn_idx]).mean())
    nn_dists = np.take_along_axis(D_sub, nn_idx, axis=1)
    med_nn = float(np.median(nn_dists))
    med_all = float(np.median(D_sub[np.isfinite(D_sub)]))
    local_coherence = float(np.clip(1.0 - med_nn / max(med_all, 1e-12), 0.0, 1.0))

    # Top-2D PCA variance share (wheels/rings live mainly in a 2D plane, not 4D isotropic noise)
    var_all = np.var(P, axis=0)
    var2_share = float((var_all[0] + var_all[1]) / max(float(var_all.sum()), 1e-12))

    is_wheel_c = (
        (hole_ratio >= 0.50)
        and (core_to_rim <= 0.72)
        and (oct_ent >= 0.85)
        and (min_oct_frac >= 0.03)
        and (cyclic_knn_c >= 0.55)
        and (var2_share >= 0.58)
    )
    is_wheel_un = (
        (hole_un >= 0.52)
        and (core_to_rim_un <= 0.72)
        and (oct_un_ent >= 0.85)
        and (min_oct_un >= 0.03)
        and (cyclic_knn_un >= 0.55)
        and (sr <= 3.15)
    )
    is_wheel = is_wheel_c or is_wheel_un
    best_hole = max(hole_ratio if is_wheel_c else 0.0, hole_un if is_wheel_un else 0.0, hole_ratio)
    best_core = min(core_to_rim, core_to_rim_un)
    cyclic_knn = max(cyclic_knn_c, cyclic_knn_un)
    wheel_score = float(
        np.clip(best_hole / 0.65, 0.0, 1.15)
        * np.clip((1.1 - best_core) / 0.8, 0.0, 1.15)
        * max(oct_ent, oct_un_ent)
        * cyclic_knn
    )

    # 2. Curved Continuum / Threshold Dial metrics
    # Order by PC1 rank parameter s in [0, 1], fit smooth cubic curve in R^4
    order_s = np.argsort(P[:, 0])
    s_param = np.empty(len(P), dtype=np.float64)
    s_param[order_s] = np.linspace(0.0, 1.0, len(P))
    coeffs = [np.polyfit(s_param, Zc[:, dim], deg=3) for dim in range(Zc.shape[1])]
    pred_curve = np.stack([np.polyval(c, s_param) for c in coeffs], axis=1)
    ss_res = float(np.sum((Zc - pred_curve) ** 2))
    ss_tot = float(np.sum(Zc ** 2))
    curve_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    grid_s = np.linspace(0.05, 0.95, 100)
    grid_pts = np.stack([np.polyval(c, grid_s) for c in coeffs], axis=1)
    arc_len = float(np.linalg.norm(np.diff(grid_pts, axis=0), axis=1).sum())
    chord_len = float(np.linalg.norm(grid_pts[-1] - grid_pts[0]))
    curvature_ratio = float(arc_len / max(chord_len, 1e-8))
    dial_score = float(
        (np.clip(curve_r2, 0.0, 1.0) ** 2)
        * np.clip((curvature_ratio - 1.0) / 0.40, 0.0, 1.15)
    )
    is_dial = (curve_r2 > 0.70) and (curvature_ratio > 1.12) and (sr >= 1.75)

    # 3. Branching Hierarchy / Tree metrics
    best_sil = -1.0
    if n_sub >= 16:
        for k_cl in (3, 4):
            km = KMeans(n_clusters=k_cl, n_init=5, random_state=seed)
            lbl = km.fit_predict(Z_sub)
            if len(np.unique(lbl)) >= 2:
                sil = float(silhouette_score(Z_sub, lbl))
                if sil > best_sil:
                    best_sil = sil
    delta_mean, delta_q95 = gromov_delta_hyperbolicity(Z_sub, seed=seed)
    tree_score = float(
        np.clip(best_sil / 0.55, 0.0, 1.25)
        * np.clip((0.28 - delta_q95) / 0.24, 0.0, 1.15)
    )
    is_tree = (best_sil > 0.25) and (delta_q95 < 0.28) and (not is_wheel)

    # 4. Concept Surface baseline score
    surface_score = float(np.clip((sr - 1.4) / 2.2, 0.0, 1.0))

    # Choose primary topological shape (Wheel takes priority if closed 8-octant void ring; Dial vs Tree compete by fit score)
    if is_wheel:
        shape, peak_shape_score = "Wheel / Cyclic Ring", wheel_score
    elif is_dial and is_tree:
        if dial_score >= tree_score:
            shape, peak_shape_score = "Curved Dial", dial_score
        else:
            shape, peak_shape_score = "Branching Tree", tree_score
    elif is_dial:
        shape, peak_shape_score = "Curved Dial", dial_score
    elif is_tree:
        shape, peak_shape_score = "Branching Tree", tree_score
    else:
        shape = "Concept Surface"
        peak_shape_score = max(surface_score, wheel_score * 0.8, dial_score * 0.8, tree_score * 0.8)

    return {
        "shape": shape,
        "peak_shape_score": round(float(peak_shape_score), 4),
        "wheel_score": round(wheel_score, 4),
        "dial_score": round(dial_score, 4),
        "tree_score": round(tree_score, 4),
        "surface_score": round(surface_score, 4),
        "octant_uniformity": round(max(oct_ent, oct_un_ent), 4),
        "hole_ratio": round(best_hole, 4),
        "core_to_rim_density": round(best_core, 4),
        "cyclic_knn": round(cyclic_knn, 4),
        "curve_r2": round(curve_r2, 4),
        "curvature_ratio": round(curvature_ratio, 4),
        "silhouette": round(best_sil, 4),
        "gromov_delta_rel": round(delta_q95, 4),
        "gromov_delta_mean": round(delta_mean, 4),
        "cross_prompt_knn": round(cross_prompt_knn, 4),
        "local_coherence": round(local_coherence, 4),
    }


def fit_geometric_poles(
    Z: np.ndarray,
    shape: str,
    mean_vec: np.ndarray,
    pca_rows: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition training block activations into 4 locked geometric poles (Pole 0..3)."""
    Z64 = Z.astype(np.float64)
    Zc = Z64 - mean_vec
    P = Zc @ pca_rows.T  # (N, 4)

    norms_z = np.linalg.norm(Z64, axis=1)
    rms_z = float(np.sqrt(np.mean(norms_z ** 2))) + 1e-8
    mean_ratio = float(np.linalg.norm(mean_vec)) / rms_z

    if shape == "Curved Dial":
        pole_mode = "arc_quartile"
        pc1 = P[:, 0]
        edges = np.quantile(pc1, [0.0, 0.25, 0.50, 0.75, 1.0])
        # Assign quartiles strictly
        pole_ids = np.clip(np.searchsorted(edges[1:4], pc1, side="right"), 0, 3)
        rule = {"mode": pole_mode, "pc1_edges": edges.tolist()}
    elif mean_ratio < 0.65:
        # Origin-wrapping multi-D manifold: slice into 4 clean 90-degree angular quadrants
        # in the top-2D uncentered unit-sphere plane so opposing poles span ~110-165 deg
        # around the Top-K origin void with balanced shell radii (zero radial-outlier collapse).
        pole_mode = "spherical_quadrant"
        un_z = Z64 / np.clip(norms_z[:, None], 1e-8, None)
        _, _, Vt = np.linalg.svd(un_z, full_matrices=False)
        svd_u2 = Vt[:2].copy()
        for j in range(2):
            idx = int(np.argmax(np.abs(svd_u2[j])))
            if svd_u2[j, idx] < 0:
                svd_u2[j] *= -1.0
        P_un = un_z @ svd_u2.T
        angles = np.arctan2(P_un[:, 1], P_un[:, 0])
        shifted = (angles + math.pi / 4.0) % (2.0 * math.pi)
        pole_ids = np.floor(shifted / (math.pi / 2.0)).astype(int) % 4
        rule = {"mode": pole_mode, "svd_u2": svd_u2.tolist()}
    elif shape == "Branching Tree":
        pole_mode = "kmeans"
        km = KMeans(n_clusters=4, n_init=10, random_state=seed)
        raw_lbl = km.fit_predict(Zc)
        centers = km.cluster_centers_  # (4, 4) in centered space
        # Deterministic ordering along PC1
        pc1_c = centers @ pca_rows[0]
        order = np.argsort(pc1_c)
        inv = np.empty(4, dtype=int)
        for new_q, old_q in enumerate(order):
            inv[old_q] = new_q
        pole_ids = inv[raw_lbl]
        ordered_centers = centers[order]
        rule = {"mode": pole_mode, "centers_centered": ordered_centers.tolist()}
    else:
        pole_mode = "quadrant"
        angles = np.arctan2(P[:, 1], P[:, 0])
        shifted = (angles + math.pi / 4.0) % (2.0 * math.pi)
        pole_ids = np.floor(shifted / (math.pi / 2.0)).astype(int) % 4
        rule = {"mode": pole_mode}

    poles: list[dict[str, Any]] = []
    global_r80 = float(np.quantile(np.linalg.norm(Z64, axis=1), 0.80))
    global_r60 = float(np.quantile(np.linalg.norm(Z64, axis=1), 0.60))
    for q in range(4):
        mask = pole_ids == q
        pts = Z64[mask]
        if len(pts) == 0:
            mean_q = mean_vec.copy()
            r80 = global_r80
            r60 = global_r60
            r50 = global_r60 * 0.9
        else:
            mean_q = pts.mean(axis=0)
            norms = np.linalg.norm(pts, axis=1)
            r80 = float(np.quantile(norms, 0.80))
            r60 = float(np.quantile(norms, 0.60))
            r50 = float(np.quantile(norms, 0.50))
        norm_m = float(np.linalg.norm(mean_q))
        unit_q = (mean_q / max(norm_m, 1e-8)).tolist()
        poles.append(
            {
                "pole_id": q,
                "count_train": int(mask.sum()),
                "mean_z": [round(float(v), 6) for v in mean_q],
                "unit_dir": [round(float(v), 6) for v in unit_q],
                "mean_norm": round(norm_m, 5),
                "r50": round(r50, 5),
                "r60": round(r60, 5),
                "r80": round(r80, 5),
            }
        )

    # Also build empirical 16-bin angular 80th-percentile shell radii in the top-2D PCA plane
    angles_all = np.arctan2(P[:, 1], P[:, 0])
    norms_all = np.linalg.norm(Z64, axis=1)
    bins = np.floor(((angles_all + math.pi) / (2.0 * math.pi)) * 16.0).astype(int) % 16
    shell_r80_16: list[float] = []
    for bi in range(16):
        bm = bins == bi
        if bm.sum() >= 5:
            shell_r80_16.append(round(float(np.quantile(norms_all[bm], 0.80)), 5))
        else:
            shell_r80_16.append(round(global_r80, 5))

    return {
        "pole_rule": rule,
        "poles": poles,
        "global_r80": round(global_r80, 5),
        "shell_r80_16": shell_r80_16,
        "train_pole_ids": pole_ids,
    }


def assign_poles_locked(block_geom: dict[str, Any], Z: np.ndarray) -> np.ndarray:
    """Deterministically assign any Z in R^(N x 4) to locked training poles 0..3."""
    Z64 = np.asarray(Z, dtype=np.float64)
    single = Z64.ndim == 1
    if single:
        Z64 = Z64[None, :]
    mean_vec = np.asarray(block_geom["pca_mean"], dtype=np.float64)
    pca_rows = np.asarray(block_geom["pca_components"], dtype=np.float64)
    Zc = Z64 - mean_vec
    P = Zc @ pca_rows.T
    rule = block_geom["pole_rule"]
    mode = rule["mode"]
    if mode == "arc_quartile":
        edges = np.asarray(rule["pc1_edges"], dtype=np.float64)
        ids = np.clip(np.searchsorted(edges[1:4], P[:, 0], side="right"), 0, 3)
    elif mode == "kmeans":
        centers = np.asarray(rule["centers_centered"], dtype=np.float64)
        dists = cdist(Zc, centers, metric="euclidean")
        ids = np.argmin(dists, axis=1)
    elif mode == "spherical_quadrant":
        svd_u2 = np.asarray(rule["svd_u2"], dtype=np.float64)
        norms = np.clip(np.linalg.norm(Z64, axis=1, keepdims=True), 1e-8, None)
        P_un = (Z64 / norms) @ svd_u2.T
        angles = np.arctan2(P_un[:, 1], P_un[:, 0])
        shifted = (angles + math.pi / 4.0) % (2.0 * math.pi)
        ids = np.floor(shifted / (math.pi / 2.0)).astype(int) % 4
    else:
        angles = np.arctan2(P[:, 1], P[:, 0])
        shifted = (angles + math.pi / 4.0) % (2.0 * math.pi)
        ids = np.floor(shifted / (math.pi / 2.0)).astype(int) % 4
    return int(ids[0]) if single else ids.astype(np.int32)


def _select_default_steering_pair(
    poles: list[dict[str, Any]], Z_train: np.ndarray
) -> dict[str, Any]:
    """Pick the best opposing pole pair (angle > 105 deg) and intermediate pole m whose SO(4) a->m->b arc rides the populated shell."""
    unit_dirs = [np.asarray(p["unit_dir"], dtype=np.float64) for p in poles]
    r_shells = [float(p.get("r60", p["r50"])) for p in poles]
    best_pair = None
    best_score = -1e9
    Z64 = Z_train.astype(np.float64)

    for a in range(4):
        for b in range(a + 1, 4):
            dot = float(np.clip(np.dot(unit_dirs[a], unit_dirs[b]), -1.0, 1.0))
            angle_deg = math.degrees(math.acos(dot))
            z_chord_mid = 0.5 * (r_shells[a] * unit_dirs[a] + r_shells[b] * unit_dirs[b])
            d_chord = float(np.sort(np.linalg.norm(Z64 - z_chord_mid, axis=1))[:5].mean())
            for m in range(4):
                if m in (a, b):
                    continue
                z_geo_mid = r_shells[m] * unit_dirs[m]
                d_geo = float(np.sort(np.linalg.norm(Z64 - z_geo_mid, axis=1))[:5].mean())
                reduction = (d_chord - d_geo) / max(d_chord, 1e-8)
                max_r = max(r_shells[a], r_shells[b], r_shells[m])
                rad_pen = 0.0 if max_r <= 0.36 else -0.8
                bonus = 1.4 if angle_deg > 110.0 else (0.7 if angle_deg > 105.0 else -2.5)
                score = bonus + 2.2 * reduction + rad_pen + 0.002 * angle_deg
                if score > best_score:
                    best_score = score
                    best_pair = {
                        "pole_a": a,
                        "pole_mid": m,
                        "pole_b": b,
                        "angle_deg": round(angle_deg, 2),
                        "train_geo_mid_dist": round(d_geo, 5),
                        "train_chord_mid_dist": round(d_chord, 5),
                        "train_mid_reduction": round(reduction, 4),
                    }

    if best_pair is None:
        best_pair = {
            "pole_a": 0,
            "pole_mid": 1,
            "pole_b": 2,
            "angle_deg": 120.0,
            "train_geo_mid_dist": 0.0,
            "train_chord_mid_dist": 0.0,
            "train_mid_reduction": 0.0,
        }
    return best_pair


@torch.no_grad()
def _collect_block_activations(
    bsf: GrassmannianBSF,
    act_mmap: np.ndarray,
    indices: np.ndarray,
    mu_t: torch.Tensor,
    rho: float,
    device: torch.device,
    batch_size: int = 2048,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Collect active (global_token_idx, z4, norm) arrays per block g."""
    G = bsf.n_blocks
    idx_lists: list[list[np.ndarray]] = [[] for _ in range(G)]
    z_lists: list[list[np.ndarray]] = [[] for _ in range(G)]
    r_lists: list[list[np.ndarray]] = [[] for _ in range(G)]

    for i in range(0, len(indices), batch_size):
        g_idx = indices[i : i + batch_size]
        x = (
            torch.from_numpy(np.array(act_mmap[g_idx], dtype=np.float16))
            .to(device=device, dtype=torch.float32)
            .sub_(mu_t)
            .div_(rho)
        )
        z, _, _, top_idx = bsf.encode(x)
        # Gather active z values efficiently: (B, k, b)
        k = bsf.k_blocks
        b = bsf.block_size
        z_act = torch.gather(
            z, 1, top_idx.unsqueeze(-1).expand(-1, -1, b)
        ).cpu().numpy()  # (B, k, b)
        r_act = np.linalg.norm(z_act, axis=-1)  # (B, k)
        top_np = top_idx.cpu().numpy()  # (B, k)

        flat_blocks = top_np.reshape(-1)
        flat_gidx = np.repeat(g_idx, k)
        flat_z = z_act.reshape(-1, b)
        flat_r = r_act.reshape(-1)

        order = np.argsort(flat_blocks)
        sorted_b = flat_blocks[order]
        uniq_b, starts, counts = np.unique(sorted_b, return_index=True, return_counts=True)
        for ub, st, cnt in zip(uniq_b, starts, counts):
            sl = order[st : st + cnt]
            idx_lists[int(ub)].append(flat_gidx[sl])
            z_lists[int(ub)].append(flat_z[sl])
            r_lists[int(ub)].append(flat_r[sl])

    out_idx: list[np.ndarray] = []
    out_z: list[np.ndarray] = []
    out_r: list[np.ndarray] = []
    for g in range(G):
        if idx_lists[g]:
            out_idx.append(np.concatenate(idx_lists[g]))
            out_z.append(np.concatenate(z_lists[g], axis=0))
            out_r.append(np.concatenate(r_lists[g]))
        else:
            out_idx.append(np.empty(0, dtype=np.int64))
            out_z.append(np.empty((0, bsf.block_size), dtype=np.float32))
            out_r.append(np.empty(0, dtype=np.float32))
    return out_idx, out_z, out_r


def run_mine(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Unsupervised ranking and topology mining across all G blocks strictly on training data."""
    out = Path(cfg["out"])
    mined_path = out / "mined_blocks.json"
    clouds_path = out / "block_clouds.json"
    if mined_path.exists() and clouds_path.exists() and not force:
        return read_json(mined_path)

    mcfg = cfg["miner"]
    min_prompts = int(mcfg.get("min_prompts", 30))
    min_lex_ent = float(mcfg.get("min_lex_entropy", 2.8))
    min_sr = float(mcfg.get("min_stable_rank", 1.75))
    top_k = int(mcfg.get("top_k", 16))
    max_active = int(mcfg.get("max_active_tokens", 2500))
    seed = int(cfg.get("seed", 42))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    bsf, _, mu_np, rho = load_trained_featurizers(out, device=device)
    mu_t = torch.from_numpy(mu_np).to(device=device, dtype=torch.float32)

    act_dir = out / "activations"
    act_mmap = np.load(act_dir / "activations.npy", mmap_mode="r")
    meta_npz = np.load(act_dir / "metadata.npz")
    prompt_ids_all = meta_npz["prompt_id"]
    seq_pos_all = meta_npz["seq_pos"]
    token_ids_all = meta_npz["token_id"]
    roles_all = meta_npz["token_role"]
    splits_all = meta_npz["split"]

    sequences = read_json(act_dir / "sequences.json")
    vocab_cache = read_json(act_dir / "vocab_cache.json")
    window = int(cfg["harvest"].get("snippet_window", 10))

    # Speaker-vs-listener lookup if benchmarks already ran (purely role=0 vs role=1 telemetry, zero labels)
    sl_path = out / "speaker_listener.json"
    sl_by_block: dict[int, dict[str, Any]] = {}
    if sl_path.exists():
        for rec in read_json(sl_path)["per_block"]:
            sl_by_block[int(rec["block_id"])] = rec

    train_idx = np.flatnonzero(splits_all == 0)
    val_idx = np.flatnonzero(splits_all == 1)

    tr_gidx, tr_z, tr_r = _collect_block_activations(
        bsf, act_mmap, train_idx, mu_t, rho, device=device
    )
    va_gidx, va_z, va_r = _collect_block_activations(
        bsf, act_mmap, val_idx, mu_t, rho, device=device
    )

    all_block_stats: list[dict[str, Any]] = []
    eligible_blocks: list[dict[str, Any]] = []
    dedup_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for g in range(bsf.n_blocks):
        g_idx = tr_gidx[g]
        if len(g_idx) < 10:
            all_block_stats.append(
                {
                    "block_id": g,
                    "n_active_train": int(len(g_idx)),
                    "n_prompts": 0,
                    "lexical_entropy": 0.0,
                    "stable_rank": 1.0,
                    "eligible": False,
                }
            )
            continue

        z_all = tr_z[g]
        r_all = tr_r[g]
        pids = prompt_ids_all[g_idx]
        tids = token_ids_all[g_idx]
        n_prompts = int(len(np.unique(pids)))
        h_lex = lexical_entropy_bits(tids)

        # Sort by descending block norm and deduplicate by (prompt_id, token_id)
        order = np.argsort(r_all)[::-1]
        seen_pt: set[tuple[int, int]] = set()
        keep_local: list[int] = []
        for pos in order:
            key = (int(pids[pos]), int(tids[pos]))
            if key not in seen_pt:
                seen_pt.add(key)
                keep_local.append(int(pos))
                if len(keep_local) >= max_active:
                    break
        keep_arr = np.asarray(keep_local, dtype=np.int64)
        z_dedup = z_all[keep_arr]
        r_dedup = r_all[keep_arr]
        gidx_dedup = g_idx[keep_arr]
        pids_dedup = prompt_ids_all[gidx_dedup]

        sr, eigvals, mean_vec, pca_rows = stable_rank(z_dedup)
        eligible = (
            n_prompts >= min_prompts
            and h_lex >= min_lex_ent
            and sr >= min_sr
            and len(z_dedup) >= 40
        )

        stat: dict[str, Any] = {
            "block_id": g,
            "n_active_train": int(len(g_idx)),
            "n_active_val": int(len(va_gidx[g])),
            "n_dedup_train": int(len(z_dedup)),
            "n_prompts": n_prompts,
            "lexical_entropy": round(h_lex, 4),
            "stable_rank": round(sr, 4),
            "eigenvalues": [round(float(v), 6) for v in eigvals],
            "eligible": bool(eligible),
        }

        if eligible:
            topo = classify_topology(
                z_dedup, pids_dedup, sr, mean_vec, pca_rows, seed=seed + g
            )
            # Composite unsupervised score: favor structured 2D/3D manifolds (SR ~ 1.8-3.0, high local coherence,
            # decisive active radius, strong topology, and opposing-pole shell geometry when present).
            sr_term = float(math.exp(-0.5 * ((sr - 2.35) / 0.78) ** 2))
            mean_rad = float(np.mean(r_dedup))
            # Reward crisp activations while penalizing extreme single-cone outlier norm spikes (>0.38)
            rad_term = float(np.clip(mean_rad / 0.22, 0.55, 1.05)) * (
                0.78 if mean_rad > 0.38 else 1.0
            )
            div_term = float(np.clip(math.log1p(n_prompts) / math.log1p(180.0), 0.35, 1.08))
            lex_term = float(np.clip(h_lex / 6.0, 0.50, 1.10))
            coh_term = (0.35 + 0.65 * topo["cross_prompt_knn"]) * (
                0.25 + 0.75 * topo["local_coherence"]
            )
            # Unsupervised bonus for blocks wrapping around the Top-K origin void (true multi-pole geometry!)
            rms_z = float(np.sqrt(np.mean(r_dedup ** 2))) + 1e-8
            origin_wrap = float(np.clip(1.0 - float(np.linalg.norm(mean_vec)) / rms_z, 0.0, 1.0))
            wrap_term = 0.70 + 0.75 * origin_wrap
            shape_bonus = (
                1.35
                if topo["shape"] in ("Wheel / Cyclic Ring", "Curved Dial")
                else (1.10 if topo["shape"] == "Branching Tree" else 1.00)
            )
            shape_term = shape_bonus * (0.55 + 0.45 * topo["peak_shape_score"])
            val_term = 1.0 if len(va_gidx[g]) >= 16 else 0.70
            composite = (
                sr_term * rad_term * div_term * lex_term * coh_term * wrap_term * shape_term * val_term
            )

            stat.update(topo)
            stat["composite_score"] = round(float(composite), 5)
            stat["pca_mean"] = [round(float(v), 6) for v in mean_vec]
            stat["pca_components"] = [
                [round(float(v), 6) for v in row] for row in pca_rows
            ]
            eligible_blocks.append(stat)
            dedup_cache[g] = (gidx_dedup, z_dedup, r_dedup)
        else:
            stat["composite_score"] = 0.0

        all_block_stats.append(stat)

    eligible_blocks.sort(key=lambda x: x["composite_score"], reverse=True)
    top_blocks = eligible_blocks[:top_k]

    # Fit locked 4 geometric poles, default opposing steering pair, and compact UI clouds for Top-16
    block_clouds: dict[str, Any] = {}
    for rank_i, blk in enumerate(top_blocks):
        g = int(blk["block_id"])
        blk["rank"] = rank_i + 1
        gidx_dedup, z_dedup, r_dedup = dedup_cache[g]
        mean_vec = np.asarray(blk["pca_mean"], dtype=np.float64)
        pca_rows = np.asarray(blk["pca_components"], dtype=np.float64)

        pole_fit = fit_geometric_poles(
            z_dedup, blk["shape"], mean_vec, pca_rows, seed=seed + g
        )
        train_pole_ids = pole_fit.pop("train_pole_ids")
        blk.update(pole_fit)

        # Attach Speaker-vs-Listener role telemetry (purely role=1 vs role=0)
        if g in sl_by_block:
            sl = sl_by_block[g]
            blk["speaker_listener"] = {
                "fire_rate_user": sl["fire_rate_user"],
                "fire_rate_asst": sl["fire_rate_asst"],
                "active_norm_user": sl["active_norm_user"],
                "active_norm_asst": sl["active_norm_asst"],
                "asymmetry_active_norm": sl["asymmetry_active_norm"],
                "asymmetry_uncond_norm": sl["asymmetry_uncond_norm"],
                "asymmetry_fire_rate": sl["asymmetry_fire_rate"],
            }
        else:
            tr_roles = roles_all[gidx_dedup]
            u_m = tr_roles == 0
            a_m = tr_roles == 1
            ru = float(r_dedup[u_m].mean()) if u_m.any() else 0.0
            ra = float(r_dedup[a_m].mean()) if a_m.any() else 0.0
            blk["speaker_listener"] = {
                "active_norm_user": round(ru, 5),
                "active_norm_asst": round(ra, 5),
                "asymmetry_active_norm": round((ra - ru) / (ra + ru + 1e-8), 4),
            }

        blk["default_steering_pair"] = _select_default_steering_pair(
            blk["poles"], z_dedup
        )

        # Build compact 3D/2D point cloud (up to 360 points stratified across 4 poles, train + val)
        Zc = z_dedup.astype(np.float64) - mean_vec
        P3 = Zc @ pca_rows[:3].T
        angles = np.degrees(np.arctan2(P3[:, 1], P3[:, 0]))

        cloud_pts: list[dict[str, Any]] = []
        per_pole_cap = 90
        for q in range(4):
            q_local = np.flatnonzero(train_pole_ids == q)
            # Pick highest-radius diverse prompts in pole q
            seen_p: set[int] = set()
            chosen_q: list[int] = []
            # q_local is already sorted roughly by descending r_dedup
            for loc in q_local:
                pid = int(prompt_ids_all[gidx_dedup[loc]])
                if pid not in seen_p or len(chosen_q) < 12:
                    seen_p.add(pid)
                    chosen_q.append(int(loc))
                    if len(chosen_q) >= per_pole_cap:
                        break
            for loc in chosen_q:
                gi = int(gidx_dedup[loc])
                pid = int(prompt_ids_all[gi])
                spos = int(seq_pos_all[gi])
                snip, trig = render_snippet(
                    sequences[str(pid)]["token_ids"], spos, vocab_cache, window=window
                )
                cloud_pts.append(
                    {
                        "x": round(float(P3[loc, 0]), 4),
                        "y": round(float(P3[loc, 1]), 4),
                        "z": round(float(P3[loc, 2]), 4),
                        "z4": [round(float(v), 4) for v in z_dedup[loc]],
                        "pole": int(q),
                        "angle_deg": round(float(angles[loc]), 1),
                        "radius": round(float(r_dedup[loc]), 4),
                        "role": int(roles_all[gi]),
                        "split": "train",
                        "prompt_id": pid,
                        "snippet": snip,
                        "trigger": trig,
                    }
                )

        # Also project pole centroids into PCA 3D space
        pole_xyz = []
        for p in blk["poles"]:
            mz = np.asarray(p["mean_z"], dtype=np.float64)
            px = (mz - mean_vec) @ pca_rows[:3].T
            pole_xyz.append([round(float(v), 4) for v in px])

        # Also store top-5 representative training snippets per pole for auto_interp & UI
        pole_examples: list[list[dict[str, Any]]] = [[] for _ in range(4)]
        for q in range(4):
            q_pts = [pt for pt in cloud_pts if pt["pole"] == q]
            # Sort by radius descending, distinct prompts
            q_pts.sort(key=lambda pt: pt["radius"], reverse=True)
            used_pids: set[int] = set()
            for pt in q_pts:
                if pt["prompt_id"] in used_pids:
                    continue
                used_pids.add(pt["prompt_id"])
                pole_examples[q].append(
                    {
                        "prompt_id": pt["prompt_id"],
                        "radius": pt["radius"],
                        "role": pt["role"],
                        "snippet": pt["snippet"],
                        "trigger": pt["trigger"],
                    }
                )
                if len(pole_examples[q]) >= 8:
                    break

        # Store held-out validation points for this block (for blind red-teaming in auto_interp.py)
        val_points: list[dict[str, Any]] = []
        if len(va_gidx[g]) > 0:
            va_order = np.argsort(va_r[g])[::-1]
            va_poles = assign_poles_locked(blk, va_z[g])
            seen_val_pt: set[tuple[int, int]] = set()
            for loc in va_order:
                gi = int(va_gidx[g][loc])
                pid = int(prompt_ids_all[gi])
                tid = int(token_ids_all[gi])
                if (pid, tid) in seen_val_pt:
                    continue
                seen_val_pt.add((pid, tid))
                spos = int(seq_pos_all[gi])
                snip, trig = render_snippet(
                    sequences[str(pid)]["token_ids"], spos, vocab_cache, window=window
                )
                val_points.append(
                    {
                        "prompt_id": pid,
                        "pole": int(va_poles[loc]),
                        "radius": round(float(va_r[g][loc]), 4),
                        "role": int(roles_all[gi]),
                        "snippet": snip,
                        "trigger": trig,
                    }
                )
                if len(val_points) >= 120:
                    break

        block_clouds[str(g)] = {
            "block_id": g,
            "points": cloud_pts,
            "pole_xyz": pole_xyz,
            "pole_train_examples": pole_examples,
            "val_points": val_points,
        }

    # Summarize topological shape counts across eligible blocks
    shape_counts: dict[str, int] = {}
    for blk in eligible_blocks:
        sh = blk["shape"]
        shape_counts[sh] = shape_counts.get(sh, 0) + 1

    mined_payload = {
        "n_blocks_total": bsf.n_blocks,
        "n_eligible_multidim": len(eligible_blocks),
        "criteria": {
            "min_prompts": min_prompts,
            "min_lex_entropy": min_lex_ent,
            "min_stable_rank": min_sr,
        },
        "shape_counts_eligible": shape_counts,
        "top_blocks": top_blocks,
        "all_blocks_summary": [
            {
                "block_id": s["block_id"],
                "n_prompts": s["n_prompts"],
                "lexical_entropy": s["lexical_entropy"],
                "stable_rank": s["stable_rank"],
                "eligible": s["eligible"],
                "shape": s.get("shape", "Filtered"),
                "composite_score": s.get("composite_score", 0.0),
            }
            for s in all_block_stats
        ],
    }

    save_json(mined_path, mined_payload)
    save_json(clouds_path, block_clouds)
    # Save compact uniformly-subsampled active training Z clouds for Top-16 blocks (~1 MB)
    # so Phase 3 geodesic_steer never needs to fault the full 430 MB activations.npy into RSS!
    uniform_train_clouds: dict[str, np.ndarray] = {}
    for blk in top_blocks:
        g = int(blk["block_id"])
        Z_full = tr_z[g]
        if len(Z_full) > 2500:
            sel = np.random.default_rng(seed + g).choice(len(Z_full), size=2500, replace=False)
            Z_sub = Z_full[sel].astype(np.float32)
        else:
            Z_sub = Z_full.astype(np.float32)
        uniform_train_clouds[f"b_{g}"] = Z_sub
    np.savez(out / "top_block_train_clouds.npz", **uniform_train_clouds)
    return mined_payload
