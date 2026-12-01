"""A symmetric connected quad skin, smoothed and triangulated before edge Dijkstra."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


@dataclass
class Mesh:
    xyz: np.ndarray
    faces: np.ndarray
    parts: np.ndarray
    s: np.ndarray
    mirror: np.ndarray
    geo: np.ndarray

    def landmark(self, part: str, s: float) -> int:
        if part.startswith("right_"):
            return int(self.mirror[self.landmark("left_" + part[6:], s)])
        ix = np.flatnonzero(self.parts == part)
        # Prefer the anterior surface for reproducible tactile landmarks.
        score = abs(self.s[ix] - s) - 0.001 * self.xyz[ix, 2]
        return int(ix[score.argmin()])

    def payload(self) -> dict:
        return {
            k: getattr(self, k).tolist()
            for k in ("xyz", "faces", "parts", "s", "mirror")
        }


def segments(wings: bool) -> list:
    limbs = [
        ("shoulder", (0.21, 0.55, 0), (0.34, 0.50, 0), (0.115, 0.115, 0.13)),
        ("upper_arm", (0.34, 0.48, 0), (0.45, 0.17, 0), (0.094, 0.09, 0.095)),
        ("forearm", (0.45, 0.16, 0), (0.56, -0.13, 0.025), (0.077, 0.09, 0.083)),
        ("hand", (0.56, -0.15, 0.025), (0.60, -0.31, 0.045), (0.072, 0.08, 0.072)),
        ("thigh", (0.14, -0.19, 0), (0.15, -0.60, 0), (0.131, 0.13, 0.14)),
        ("shin", (0.15, -0.63, 0), (0.16, -1.02, 0), (0.086, 0.10, 0.09)),
        ("foot", (0.16, -1.08, -0.015), (0.16, -1.10, 0.16), (0.10, 0.07, 0.09)),
    ]
    if wings:
        limbs.append(
            ("wing", (0.15, 0.40, -0.13), (0.76, 0.67, -0.36), (0.105, 0.10, 0.055))
        )
    items = [
        ("head", (0, 0.76, 0), (0, 0.91, 0), (0.15, 0.14, 0.14)),
        ("neck", (0, 0.59, 0), (0, 0.68, 0), (0.092, 0.09, 0.09)),
        ("chest", (0, 0.22, 0), (0, 0.46, 0), (0.26, 0.14, 0.155)),
        ("abdomen", (0, -0.16, 0), (0, 0.17, 0), (0.228, 0.14, 0.146)),
    ]
    for sign, side in [(1, "left"), (-1, "right")]:
        for part, a, b, r in limbs:
            items.append(
                (
                    side + "_" + part,
                    np.array(a) * [sign, 1, 1],
                    np.array(b) * [sign, 1, 1],
                    r,
                )
            )
    return items


def fields(points: np.ndarray, items: list) -> tuple:
    distances, positions = [], []
    for region, a, b, r in items:
        axis = (np.array(b) - a) / r
        rel = (points - a) / r
        t = np.clip((rel @ axis) / np.dot(axis, axis), 0, 1)
        offset = rel - t[:, None] * axis
        if region.endswith("_wing"):
            # A broad dorsal root narrows into a flat, swept tip.
            taper = 1.45 - 1.12 * t
            offset[:, 1] /= taper
            offset[:, 2] /= 0.9 - 0.3 * t
        distances.append(np.linalg.norm(offset, axis=1))
        positions.append(t)
    return np.stack(distances, 1), np.stack(positions, 1)


@lru_cache(maxsize=2)
def mesh(wings: bool = False) -> Mesh:
    step = 0.083
    cells = np.array(list(product(range(-13, 13), range(-16, 15), range(-8, 6))))
    items = segments(wings)
    dist, _ = fields((cells + 0.5) * step, items)
    solid = set(map(tuple, cells[dist.min(1) < 1]))
    # A diagonal contact between two occupied cells would give a mesh edge four
    # incident faces. Fill the nearer of the two possible bridge cells before
    # extracting the boundary. Tied candidates preserve bilateral symmetry.
    field = dict(zip(map(tuple, cells), dist.min(1)))
    axes = np.eye(3, dtype=int)
    while True:
        bridges = set()
        for cell in solid:
            for i, j in ((0, 1), (1, 2), (0, 2)):
                for sign in (-1, 1):
                    a = tuple(cell + axes[i])
                    b = tuple(cell + sign * axes[j])
                    diagonal = tuple(cell + axes[i] + sign * axes[j])
                    if diagonal in solid and a not in solid and b not in solid:
                        low = min(field[a], field[b])
                        bridges.update(q for q in (a, b) if field[q] <= low + 1e-10)
        if not bridges:
            break
        solid.update(bridges)
    vertices, index, quads = [], {}, []
    for cell in sorted(solid):
        for axis, sign in product(range(3), (-1, 1)):
            normal = np.eye(3, dtype=int)[axis] * sign
            if tuple(cell + normal) in solid:
                continue
            base = np.array(cell) + np.maximum(normal, 0)
            u, v = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
            corners = [base, base + u, base + u + v, base + v]
            if sign < 0:
                corners.reverse()
            quad = []
            for corner in corners:
                key = tuple(corner)
                if key not in index:
                    index[key] = len(vertices)
                    vertices.append(corner)
                quad.append(index[key])
            quads.append(quad)
    xyz = np.array(vertices) * step
    mirror = cKDTree(xyz).query(xyz * [-1, 1, 1])[1]
    neighbors = [set() for _ in xyz]
    faces = []
    for q in quads:
        for a, b in zip(q, q[1:] + q[:1]):
            neighbors[a].add(b)
            neighbors[b].add(a)
        # Choose diagonals by their reflected coordinates to preserve intrinsic symmetry.
        canonical = xyz[q].copy()
        canonical[:, 0] = abs(canonical[:, 0])
        k = min(range(4), key=lambda i: tuple(canonical[i]))
        a, b, c, d = q[k:] + q[:k]
        faces.extend(((a, b, c), (a, c, d)))
    for _ in range(3):
        xyz = 0.48 * xyz + 0.52 * np.array(
            [xyz[sorted(ns)].mean(0) for ns in neighbors]
        )
    faces = np.array(faces)
    edges = np.unique(
        np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    lengths = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
    graph = coo_matrix((lengths, edges.T), shape=(len(xyz), len(xyz))).tocsr()
    geo = dijkstra(graph + graph.T, directed=False).astype("float32")
    if not np.isfinite(geo).all():
        raise ValueError("Disconnected surface")
    dist, pos = fields(xyz, items)
    labels = dist.argmin(1)
    parts = np.array([items[i][0] for i in labels], dtype="U24")
    parts[(parts == "chest") & (xyz[:, 2] < 0)] = "upper_back"
    parts[(parts == "abdomen") & (xyz[:, 2] < 0)] = "lower_back"
    s = pos[np.arange(len(xyz)), labels]
    for region in np.unique(parts):
        selected = parts == region
        coordinates = s[selected]
        span = coordinates.max() - coordinates.min()
        if span > 1e-8:
            s[selected] = (coordinates - coordinates.min()) / span
    return Mesh(xyz.astype("float32"), faces, parts, s.astype("float32"), mirror, geo)
