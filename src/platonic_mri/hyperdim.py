"""Zero-PyTorch Hyperdimensional Exterior Geometry & Non-Associative Algebra Primitives (Wave 11).

Pure ``float64`` NumPy / SciPy implementations with ZERO PyTorch, Hugging Face, or
scikit-learn dependencies, engineered for cross-BLAS determinism (OpenBLAS Linux vs.
Accelerate macOS):

  0. Cross-BLAS Deterministic Sign Canonicalization:
     - ``canonicalize_column_signs``, ``canonical_eigh``, ``canonical_svd``, ``canonical_skew_schur``
  1. Exact Exterior Wedge & Hodge Star Hierarchy (``k = 4, 8, 12``):
     - ``compute_exterior_wedge_hierarchy`` (Cartan eigenfrequencies, elementary symmetric
       wedge norms ``e_m(lambda^2)``, exact 70-component 8D 4-form ``omega^(2) = omega^omega/2!``
       split into ``35+35`` self-dual/anti-self-dual, exact 924-component 12D 6-form
       ``omega^(3) = omega^3/3!`` split into ``462+462``, Pfaffians ``Pf_4, Pf_8, Pf_12``,
       and Hodge chiralities ``chi_Hodge^{(4D/8D/12D)}``).
  2. 12D Flag Manifold ``Fl(4, 8, 12)`` Wilson 3-Cycle Holonomy:
     - ``compute_wilson_triangle_holonomy`` (exact ``O(4) x O(4) x O(4)`` gauge-invariant
       chiral cycle trace ``I_cycle = Tr(M_12 M_23 M_31)``, skew circulation, and singular values).
  3. Boolean Hypercube ``2^3`` & Tesseract ``2^4`` Möbius / Bianchi Interaction Tensors:
     - ``compute_boolean_cube_mobius_tensor`` (exact 1st/2nd/3rd/4th-order Möbius interaction
       residuals ``delta_ABC``, ``delta_ABCD``, pairwise diamond bivectors, and Bianchi
       parallel-transported face-holonomy twists ``Delta Omega_{AB|C}``).
  4. 8D Bilinear Composition & Non-Associative Trilinear Tree Associator:
     - ``fit_bilinear_associator_8d``, ``octonion_multiplication_tensor``,
       ``quaternion_pair_multiplication_tensor``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.linalg import schur
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# 0. Cross-BLAS Deterministic Sign Canonicalization
# ---------------------------------------------------------------------------


def _clean_neg_zero(arr: np.ndarray) -> np.ndarray:
    """Canonicalize IEEE-754 ``-0.0`` to ``+0.0``."""
    return np.where(arr == 0.0, 0.0, arr)


def canonicalize_column_signs(
    V: np.ndarray,
    *,
    tie_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically orient each column ``v`` of ``V`` so ``v[idx] > 0``.

    ``idx`` is the smallest row index whose magnitude is within ``tie_tol`` of
    ``max(|v|)``, guaranteeing cross-BLAS reproducibility between Linux OpenBLAS
    and macOS Accelerate even on symmetric / near-tied eigenvectors.
    """
    arr = np.asarray(V, dtype=np.float64)
    squeeze = arr.ndim == 1
    M = arr[:, None].copy() if squeeze else arr.copy()
    if M.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    n_rows, n_cols = M.shape
    signs = np.ones(n_cols, dtype=np.float64)
    if n_rows > 0:
        for j in range(n_cols):
            col = M[:, j]
            abs_col = np.abs(col)
            mx = float(np.max(abs_col))
            if mx <= 0.0:
                continue
            cand = np.flatnonzero(abs_col >= mx - float(tie_tol))
            idx = int(cand[0])
            if col[idx] < 0.0:
                signs[j] = -1.0
                M[:, j] = -col
    M = _clean_neg_zero(M)
    if squeeze:
        return M[:, 0], signs
    return M, signs


def canonical_eigh(
    A: np.ndarray,
    *,
    tie_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric eigendecomposition with deterministic cross-BLAS eigenvector signs."""
    Af = np.asarray(A, dtype=np.float64)
    Af = 0.5 * (Af + Af.T)
    evals, evecs = np.linalg.eigh(Af)
    evecs_c, _ = canonicalize_column_signs(evecs, tie_tol=tie_tol)
    return _clean_neg_zero(evals), evecs_c


def canonical_svd(
    A: np.ndarray,
    *,
    full_matrices: bool = False,
    tie_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SVD with deterministic cross-BLAS column signs anchored on ``U``."""
    Af = np.asarray(A, dtype=np.float64)
    U, s, Vt = np.linalg.svd(Af, full_matrices=full_matrices)
    k = len(s)
    U_c = U.copy()
    Vt_c = Vt.copy()
    if k > 0:
        U_lead, signs = canonicalize_column_signs(U_c[:, :k], tie_tol=tie_tol)
        U_c[:, :k] = U_lead
        Vt_c[:k, :] = _clean_neg_zero(Vt_c[:k, :] * signs[:, None])
    if U_c.shape[1] > k:
        U_c[:, k:], _ = canonicalize_column_signs(U_c[:, k:], tie_tol=tie_tol)
    if Vt_c.shape[0] > k:
        Vt_tail, _ = canonicalize_column_signs(Vt_c[k:, :].T, tie_tol=tie_tol)
        Vt_c[k:, :] = Vt_tail.T
    return _clean_neg_zero(U_c), _clean_neg_zero(s), _clean_neg_zero(Vt_c)


def canonical_skew_schur(
    Omega: np.ndarray,
    *,
    tie_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical real skew-symmetric Schur decomposition ``Q^T Omega Q = block_diag(lam_a J_2)``.

    Parameters
    ----------
    Omega:
        Square skew-symmetric matrix of shape ``(k, k)`` (antisymmetrized defensively).
    tie_tol:
        Deterministic tie-breaking tolerance for cross-BLAS gauge fixing.

    Returns
    -------
    Q:
        Orthogonal matrix ``(k, k)`` with canonical ``SO(2)`` phase per 2-plane.
    T:
        Canonical block-diagonal matrix ``bigoplus_{a=1}^{floor(k/2)} lam_a J_2``
        with ``lam_1 >= lam_2 >= ... >= 0`` and ``J_2 = [[0, 1], [-1, 0]]``.
    lambdas:
        Sorted nonnegative Cartan eigenfrequencies of shape ``(floor(k/2),)``.
    """
    Om = np.asarray(Omega, dtype=np.float64)
    if Om.ndim != 2 or Om.shape[0] != Om.shape[1] or Om.shape[0] < 2:
        raise ValueError(f"Expected square matrix (k, k) with k >= 2, got {Om.shape}")
    k = int(Om.shape[0])
    Om = 0.5 * (Om - Om.T)

    T_raw, Z_raw = schur(Om, output="real")

    # Parse 2x2 rotational blocks and 1x1 zero blocks
    blocks: list[tuple[float, np.ndarray, np.ndarray]] = []
    zero_cols: list[np.ndarray] = []
    i = 0
    while i < k:
        if i + 1 < k and abs(float(T_raw[i + 1, i])) > 1e-13 * max(1.0, float(np.linalg.norm(Om))):
            b = float(T_raw[i, i + 1])
            u = Z_raw[:, i].copy()
            v = Z_raw[:, i + 1].copy()
            if b < 0.0:
                # Swapping columns flips [[0, b], [-b, 0]] -> [[0, -b], [b, 0]]
                u, v = v, u
                b = -b
            # Fix SO(2) gauge inside the 2-plane deterministically across BLAS backends:
            # r_row = sqrt(u_row^2 + v_row^2) is strictly SO(2)-invariant.
            r = np.hypot(u, v)
            mx = float(np.max(r))
            if mx > 0.0:
                cand = np.flatnonzero(r >= mx - float(tie_tol))
                idx = int(cand[0])
                c = float(u[idx] / r[idx])
                s = float(v[idx] / r[idx])
                u_new = c * u + s * v
                v_new = -s * u + c * v
                u, v = u_new, v_new
            blocks.append((b, u, v))
            i += 2
        else:
            z_col, _ = canonicalize_column_signs(Z_raw[:, i], tie_tol=tie_tol)
            zero_cols.append(z_col)
            i += 1

    # Pair zero columns into 2x2 zero blocks (leaving at most 1 trailing column for odd k)
    while len(zero_cols) >= 2:
        u = zero_cols.pop(0)
        v = zero_cols.pop(0)
        blocks.append((0.0, u, v))

    # Deterministic descending sort by lambda (breaking ties by largest index of u)
    blocks.sort(key=lambda item: (-item[0], -float(np.argmax(np.abs(item[1])))))

    r_pairs = k // 2
    Q = np.zeros((k, k), dtype=np.float64)
    T = np.zeros((k, k), dtype=np.float64)
    lambdas = np.zeros(r_pairs, dtype=np.float64)

    for a, (lam, u, v) in enumerate(blocks[:r_pairs]):
        Q[:, 2 * a] = u
        Q[:, 2 * a + 1] = v
        lambdas[a] = lam
        T[2 * a, 2 * a + 1] = lam
        T[2 * a + 1, 2 * a] = -lam

    if k % 2 == 1 and zero_cols:
        Q[:, -1] = zero_cols[0]

    # Exact QR polish only if numerical orthogonality drifted (preserves orientation)
    orth_err = float(np.max(np.abs(Q.T @ Q - np.eye(k))))
    if orth_err > 1e-11:
        Q_qr, R_qr = np.linalg.qr(Q)
        diag_s = np.where(np.diag(R_qr) < 0.0, -1.0, 1.0)
        Q = Q_qr * diag_s[None, :]

    return _clean_neg_zero(Q), _clean_neg_zero(T), _clean_neg_zero(lambdas)


# ---------------------------------------------------------------------------
# 1. Exterior Algebra Conversions, Hodge Star & Wedge Hierarchy (k = 4, 8, 12)
# ---------------------------------------------------------------------------


def _infer_dim_from_n_planes(n_planes: int) -> int:
    # Solve k*(k-1)/2 = n_planes
    disc = 1 + 8 * int(n_planes)
    root = int(round(math.sqrt(disc)))
    if root * root != disc or (1 + root) % 2 != 0:
        raise ValueError(f"n_planes={n_planes} is not a valid C(k, 2) binomial coefficient")
    k = (1 + root) // 2
    if k < 2:
        raise ValueError(f"Inferred dimension k={k} < 2")
    return k


def bivector_to_skew_matrix(omega: np.ndarray, *, k: int | None = None) -> tuple[np.ndarray, bool]:
    """Convert upper-triangular 2-forms ``(..., C(k, 2))`` or skew matrices ``(..., k, k)`` to ``(N, k, k)``.

    Returns ``(Omega_batch, was_single)``.
    """
    arr = np.asarray(omega, dtype=np.float64)
    if arr.ndim == 1:
        dim = _infer_dim_from_n_planes(arr.shape[0]) if k is None else int(k)
        if arr.shape[0] != dim * (dim - 1) // 2:
            raise ValueError(f"1D omega length {arr.shape[0]} != C({dim}, 2)")
        tri_i, tri_j = np.triu_indices(dim, k=1)
        M = np.zeros((1, dim, dim), dtype=np.float64)
        M[0, tri_i, tri_j] = arr
        M[0, tri_j, tri_i] = -arr
        return M, True

    if arr.ndim == 2:
        if k is not None and arr.shape == (k, k):
            M = 0.5 * (arr - arr.T)
            return M[None, :, :], True
        if k is None and arr.shape[0] == arr.shape[1] and arr.shape[0] in (2, 4, 6, 8, 10, 12, 16):
            # Disambiguate square skew matrix vs (N=C(k,2), C(k,2)):
            # check antisymmetry with zero diagonal.
            if float(np.max(np.abs(arr + arr.T))) <= 1e-8 * max(1.0, float(np.max(np.abs(arr)))):
                M = 0.5 * (arr - arr.T)
                return M[None, :, :], True
        dim = _infer_dim_from_n_planes(arr.shape[1]) if k is None else int(k)
        if arr.shape[1] != dim * (dim - 1) // 2:
            raise ValueError(f"2D omega shape {arr.shape} incompatible with k={dim}")
        n = arr.shape[0]
        tri_i, tri_j = np.triu_indices(dim, k=1)
        M = np.zeros((n, dim, dim), dtype=np.float64)
        M[:, tri_i, tri_j] = arr
        M[:, tri_j, tri_i] = -arr
        return M, False

    if arr.ndim == 3:
        if arr.shape[1] != arr.shape[2]:
            raise ValueError(f"3D omega must have shape (N, k, k), got {arr.shape}")
        if k is not None and arr.shape[1] != k:
            raise ValueError(f"Expected k={k}, got {arr.shape[1]}")
        M = 0.5 * (arr - np.swapaxes(arr, 1, 2))
        return M, False

    raise ValueError(f"Unsupported omega ndim={arr.ndim}, shape={arr.shape}")


def skew_matrix_to_bivector(Omega: np.ndarray) -> np.ndarray:
    """Extract upper-triangular 2-form components ``(..., C(k, 2))`` from ``(..., k, k)`` skew matrices."""
    arr = np.asarray(Omega, dtype=np.float64)
    if arr.ndim == 2:
        k = arr.shape[0]
        tri_i, tri_j = np.triu_indices(k, k=1)
        M = 0.5 * (arr - arr.T)
        return M[tri_i, tri_j]
    if arr.ndim == 3:
        k = arr.shape[1]
        tri_i, tri_j = np.triu_indices(k, k=1)
        M = 0.5 * (arr - np.swapaxes(arr, 1, 2))
        return M[:, tri_i, tri_j]
    raise ValueError(f"Expected 2D or 3D skew matrix array, got {arr.shape}")


def _perm_sign(seq: tuple[int, ...]) -> float:
    """Parity (+1.0 or -1.0) of a permutation of 0..n-1."""
    inv = 0
    n = len(seq)
    for a in range(n):
        sa = seq[a]
        for b in range(a + 1, n):
            if sa > seq[b]:
                inv += 1
    return -1.0 if (inv % 2 == 1) else 1.0


@lru_cache(maxsize=8)
def _hodge_mid_tables(k: int) -> dict[str, Any]:
    """Precompute exact multi-index and Hodge star tables for ``Lambda^{k/2}(R^k)``."""
    if k % 2 != 0 or k < 4:
        raise ValueError(f"Middle-degree Hodge star requires even k >= 4, got {k}")
    p = k // 2
    full = set(range(k))
    combos = list(itertools.combinations(range(k), p))
    idx_of = {c: i for i, c in enumerate(combos)}
    n_c = len(combos)

    comp_idx = np.empty(n_c, dtype=np.int64)
    comp_sgn = np.empty(n_c, dtype=np.float64)
    pair_left: list[int] = []
    pair_right: list[int] = []
    pair_sgn: list[float] = []

    for i, c in enumerate(combos):
        comp = tuple(sorted(full - set(c)))
        j = idx_of[comp]
        sgn = _perm_sign(c + comp)
        comp_idx[i] = j
        comp_sgn[i] = sgn
        if i < j:
            pair_left.append(i)
            pair_right.append(j)
            pair_sgn.append(sgn)

    table: dict[str, Any] = {
        "k": k,
        "p": p,
        "combos": np.array(combos, dtype=np.int64),
        "n_comp": n_c,
        "comp_idx": comp_idx,
        "comp_sgn": comp_sgn,
        "pair_left": np.array(pair_left, dtype=np.int64),
        "pair_right": np.array(pair_right, dtype=np.int64),
        "pair_sgn": np.array(pair_sgn, dtype=np.float64),
    }

    if k == 12:
        # Precompute 4-combo lookup so 6x6 sub-Pfaffians expand via 5 exact 4x4 sub-Pfaffians
        combos4 = list(itertools.combinations(range(12), 4))
        idx4 = {c: i for i, c in enumerate(combos4)}
        c4_arr = np.array(combos4, dtype=np.int64)
        sub_row0 = np.empty((n_c, 5), dtype=np.int64)
        sub_colt = np.empty((n_c, 5), dtype=np.int64)
        sub_pf4 = np.empty((n_c, 5), dtype=np.int64)
        sub_sign = np.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)
        for ci, c6 in enumerate(combos):
            i0 = c6[0]
            for t in range(1, 6):
                it = c6[t]
                rem4 = tuple(x for x in c6[1:] if x != it)
                sub_row0[ci, t - 1] = i0
                sub_colt[ci, t - 1] = it
                sub_pf4[ci, t - 1] = idx4[rem4]
        table["combos4"] = c4_arr
        table["sub_row0"] = sub_row0
        table["sub_colt"] = sub_colt
        table["sub_pf4"] = sub_pf4
        table["sub_sign"] = sub_sign

    return table


def _elementary_symmetric_polynomials(x: np.ndarray) -> np.ndarray:
    """Compute ``e_1(x), ..., e_r(x)`` for ``x`` of shape ``(N, r)`` via Newton / DP recurrence."""
    xf = np.asarray(x, dtype=np.float64)
    n, r = xf.shape
    dp = np.zeros((n, r + 1), dtype=np.float64)
    dp[:, 0] = 1.0
    for j in range(r):
        xj = xf[:, j]
        for m in range(j + 1, 0, -1):
            dp[:, m] = dp[:, m] + dp[:, m - 1] * xj
    return dp[:, 1:]


@dataclass
class ExteriorWedgeHierarchyResult:
    """Exact Cartan-Schur exterior wedge & middle-degree Hodge star decomposition."""

    dim: int
    n_samples: int
    cartan_freqs: np.ndarray  # (N, k//2) descending >= 0
    wedge_norms_sq: np.ndarray  # (N, k//2): ||omega^{\wedge m} / m!||_2^2 = e_m(lambda^2)
    wedge_norms: np.ndarray  # (N, k//2)
    pfaffian: np.ndarray  # (N,) exact Pf_k(Omega)
    hodge_chirality: np.ndarray  # (N,) in [-1, +1]
    mid_form: np.ndarray  # (N, C(k, k//2))
    mid_form_self_dual: np.ndarray  # (N, C(k, k//2))
    mid_form_anti_self_dual: np.ndarray  # (N, C(k, k//2))
    self_dual_coords: np.ndarray  # (N, C(k, k//2)//2): 3 (4D), 35 (8D), 462 (12D)
    anti_self_dual_coords: np.ndarray  # (N, C(k, k//2)//2)
    self_dual_norm_sq: np.ndarray  # (N,)
    anti_self_dual_norm_sq: np.ndarray  # (N,)
    schur_Q: np.ndarray  # (N, k, k)
    was_single: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "dim": int(self.dim),
            "n_samples": int(self.n_samples),
            "mean_cartan_freqs": [round(float(x), 6) for x in np.mean(self.cartan_freqs, axis=0)],
            "mean_wedge_norms": [round(float(x), 6) for x in np.mean(self.wedge_norms, axis=0)],
            "mean_abs_pfaffian": round(float(np.mean(np.abs(self.pfaffian))), 6),
            "mean_hodge_chirality": round(float(np.mean(self.hodge_chirality)), 6),
            "mean_abs_hodge_chirality": round(float(np.mean(np.abs(self.hodge_chirality))), 6),
            "mid_form_dim": int(self.mid_form.shape[1]),
            "self_dual_dim": int(self.self_dual_coords.shape[1]),
        }


def compute_exterior_wedge_hierarchy(
    omega_2form: np.ndarray,
    *,
    k: int | None = None,
    tie_tol: float = 1e-9,
) -> ExteriorWedgeHierarchyResult:
    """Compute exact Cartan-Schur wedge ladder and Euclidean Hodge star chirality (``k = 4, 8, 12``).

    Parameters
    ----------
    omega_2form:
        Skew-symmetric 2-form(s) as ``(C(k, 2),)``, ``(N, C(k, 2))``, ``(k, k)``, or ``(N, k, k)``.
    k:
        Optional explicit ambient dimension (inferred automatically when unambiguous).
    tie_tol:
        Cross-BLAS canonical Schur tie-breaking tolerance.
    """
    Om, was_single = bivector_to_skew_matrix(omega_2form, k=k)
    n, dim, _ = Om.shape
    if dim not in (4, 8, 12):
        raise ValueError(f"compute_exterior_wedge_hierarchy supports k in (4, 8, 12), got k={dim}")

    r = dim // 2
    cartan = np.zeros((n, r), dtype=np.float64)
    schur_Q = np.zeros((n, dim, dim), dtype=np.float64)
    pf_schur = np.zeros(n, dtype=np.float64)

    for i in range(n):
        Qi, _, lami = canonical_skew_schur(Om[i], tie_tol=tie_tol)
        schur_Q[i] = Qi
        cartan[i] = lami
        det_q = float(np.linalg.det(Qi))
        # det(Q) in {-1, +1}
        det_sgn = -1.0 if det_q < 0.0 else 1.0
        pf_schur[i] = det_sgn * float(np.prod(lami))

    wedge_sq = np.maximum(_elementary_symmetric_polynomials(cartan ** 2), 0.0)
    wedge_norms = np.sqrt(wedge_sq)

    tbl = _hodge_mid_tables(dim)
    if dim == 4:
        # Middle degree p=2: 6 components = upper triangular entries
        c2 = tbl["combos"]
        mid_form = Om[:, c2[:, 0], c2[:, 1]]
        pf_scale = 2.0  # C(2, 1)
    elif dim == 8:
        # Exact 70-component 4-form omega^(2) = (1/2!) omega ^ omega via 4x4 sub-Pfaffians
        c4 = tbl["combos"]
        i0, i1, i2, i3 = c4[:, 0], c4[:, 1], c4[:, 2], c4[:, 3]
        mid_form = (
            Om[:, i0, i1] * Om[:, i2, i3]
            - Om[:, i0, i2] * Om[:, i1, i3]
            + Om[:, i0, i3] * Om[:, i1, i2]
        )
        pf_scale = 6.0  # C(4, 2)
    else:
        # dim == 12: exact 924-component 6-form omega^(3) = (1/3!) omega^{\wedge 3}
        c4 = tbl["combos4"]
        j0, j1, j2, j3 = c4[:, 0], c4[:, 1], c4[:, 2], c4[:, 3]
        pf4_all = (
            Om[:, j0, j1] * Om[:, j2, j3]
            - Om[:, j0, j2] * Om[:, j1, j3]
            + Om[:, j0, j3] * Om[:, j1, j2]
        )  # (N, 495)
        sr0 = tbl["sub_row0"]  # (924, 5)
        sct = tbl["sub_colt"]  # (924, 5)
        spf = tbl["sub_pf4"]  # (924, 5)
        ssg = tbl["sub_sign"]  # (5,)
        mid_form = np.sum(
            Om[:, sr0, sct] * pf4_all[:, spf] * ssg[None, None, :],
            axis=2,
        )
        pf_scale = 20.0  # C(6, 3)

    # Apply Euclidean Hodge star (*^2 = +I for p = 2, 4, 6)
    star_mid = mid_form[:, tbl["comp_idx"]] * tbl["comp_sgn"][None, :]
    mid_plus = 0.5 * (mid_form + star_mid)
    mid_minus = 0.5 * (mid_form - star_mid)

    pl = tbl["pair_left"]
    pr = tbl["pair_right"]
    ps = tbl["pair_sgn"][None, :]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    sd_coords = inv_sqrt2 * (mid_form[:, pl] + ps * mid_form[:, pr])
    asd_coords = inv_sqrt2 * (mid_form[:, pl] - ps * mid_form[:, pr])

    sd_sq = np.sum(sd_coords * sd_coords, axis=1)
    asd_sq = np.sum(asd_coords * asd_coords, axis=1)
    tot_sq = sd_sq + asd_sq
    chirality = np.where(tot_sq > 1e-24, (sd_sq - asd_sq) / np.where(tot_sq > 1e-24, tot_sq, 1.0), 0.0)
    chirality = np.clip(chirality, -1.0, 1.0)

    # Exact exterior Pfaffian Pf_k = *(omega^{\wedge r} / r!) = <mid_form, *mid_form> / C(r, r/2)
    pf_exact = np.sum(mid_form * star_mid, axis=1) / pf_scale
    # Use pf_exact (polynomial in Omega, smooth at rank-deficient degeneracies)
    pf_out = _clean_neg_zero(pf_exact)

    return ExteriorWedgeHierarchyResult(
        dim=dim,
        n_samples=n,
        cartan_freqs=_clean_neg_zero(cartan),
        wedge_norms_sq=_clean_neg_zero(wedge_sq),
        wedge_norms=_clean_neg_zero(wedge_norms),
        pfaffian=pf_out,
        hodge_chirality=_clean_neg_zero(chirality),
        mid_form=_clean_neg_zero(mid_form),
        mid_form_self_dual=_clean_neg_zero(mid_plus),
        mid_form_anti_self_dual=_clean_neg_zero(mid_minus),
        self_dual_coords=_clean_neg_zero(sd_coords),
        anti_self_dual_coords=_clean_neg_zero(asd_coords),
        self_dual_norm_sq=_clean_neg_zero(sd_sq),
        anti_self_dual_norm_sq=_clean_neg_zero(asd_sq),
        schur_Q=_clean_neg_zero(schur_Q),
        was_single=was_single,
    )


# ---------------------------------------------------------------------------
# 2. 12D Flag Manifold Fl(4, 8, 12) Wilson Triangle Holonomy
# ---------------------------------------------------------------------------


@dataclass
class WilsonTriangleHolonomyResult:
    """O(4) x O(4) x O(4) gauge-invariant 12D chiral 3-cycle Wilson holonomy."""

    n_samples: int
    wilson_matrix: np.ndarray  # (N, 4, 4): M_12 @ M_23 @ M_31
    cycle_trace: np.ndarray  # (N,): I_cycle = Tr(W_123), odd under Omega -> -Omega
    normalized_cycle_trace: np.ndarray  # (N,)
    skew_circulation: np.ndarray  # (N,): ||skew(W_123)||_F
    sym_norm: np.ndarray  # (N,): ||sym(W_123)||_F
    wilson_fro_norm: np.ndarray  # (N,): ||W_123||_F
    singular_values: np.ndarray  # (N, 4) descending
    room_fro_norms: np.ndarray  # (N, 3): ||Omega_11||_F, ||Omega_22||_F, ||Omega_33||_F
    bridge_fro_norms: np.ndarray  # (N, 3): ||M_12||_F, ||M_23||_F, ||M_31||_F
    off_block_energy_share: np.ndarray  # (N,)
    was_single: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_samples": int(self.n_samples),
            "mean_cycle_trace": round(float(np.mean(self.cycle_trace)), 6),
            "mean_abs_cycle_trace": round(float(np.mean(np.abs(self.cycle_trace))), 6),
            "mean_skew_circulation": round(float(np.mean(self.skew_circulation)), 6),
            "mean_wilson_fro_norm": round(float(np.mean(self.wilson_fro_norm)), 6),
            "mean_off_block_energy_share": round(float(np.mean(self.off_block_energy_share)), 6),
            "mean_singular_values": [round(float(x), 6) for x in np.mean(self.singular_values, axis=0)],
        }


def compute_wilson_triangle_holonomy(omega_12d: np.ndarray) -> WilsonTriangleHolonomyResult:
    """Compute exact ``O(4)^3``-invariant Wilson triangle holonomy on ``Fl(4, 8, 12)``.

    Partitions ``Omega in so(12)`` into three 4D rooms ``(Omega_11, Omega_22, Omega_33)`` and
    three cyclic 4x4 cross-transport blocks ``M_12 = Omega[0:4, 4:8]``,
    ``M_23 = Omega[4:8, 8:12]``, ``M_31 = Omega[8:12, 0:4]`` (``= -M_13^T``), then forms
    ``W_123 = M_12 @ M_23 @ M_31``.
    """
    Om, was_single = bivector_to_skew_matrix(omega_12d, k=12)
    n = Om.shape[0]

    O11 = Om[:, 0:4, 0:4]
    O22 = Om[:, 4:8, 4:8]
    O33 = Om[:, 8:12, 8:12]
    M12 = Om[:, 0:4, 4:8]
    M23 = Om[:, 4:8, 8:12]
    M31 = Om[:, 8:12, 0:4]

    W = np.einsum("nij,njk,nkl->nil", M12, M23, M31)
    tr = np.einsum("nii->n", W)
    W_skew = 0.5 * (W - np.swapaxes(W, 1, 2))
    W_sym = 0.5 * (W + np.swapaxes(W, 1, 2))
    skew_circ = np.linalg.norm(W_skew, axis=(1, 2))
    sym_n = np.linalg.norm(W_sym, axis=(1, 2))
    fro_n = np.linalg.norm(W, axis=(1, 2))
    sv = np.linalg.svd(W, compute_uv=False)

    r_norms = np.column_stack(
        [
            np.linalg.norm(O11, axis=(1, 2)),
            np.linalg.norm(O22, axis=(1, 2)),
            np.linalg.norm(O33, axis=(1, 2)),
        ]
    )
    b_norms = np.column_stack(
        [
            np.linalg.norm(M12, axis=(1, 2)),
            np.linalg.norm(M23, axis=(1, 2)),
            np.linalg.norm(M31, axis=(1, 2)),
        ]
    )
    denom_prod = np.maximum(b_norms[:, 0] * b_norms[:, 1] * b_norms[:, 2], 1e-12)
    norm_tr = tr / denom_prod

    tot_sq = np.sum(Om * Om, axis=(1, 2))
    off_sq = 2.0 * np.sum(b_norms * b_norms, axis=1)
    off_share = np.where(tot_sq > 1e-24, off_sq / np.where(tot_sq > 1e-24, tot_sq, 1.0), 0.0)

    return WilsonTriangleHolonomyResult(
        n_samples=n,
        wilson_matrix=_clean_neg_zero(W),
        cycle_trace=_clean_neg_zero(tr),
        normalized_cycle_trace=_clean_neg_zero(norm_tr),
        skew_circulation=_clean_neg_zero(skew_circ),
        sym_norm=_clean_neg_zero(sym_n),
        wilson_fro_norm=_clean_neg_zero(fro_n),
        singular_values=_clean_neg_zero(sv),
        room_fro_norms=_clean_neg_zero(r_norms),
        bridge_fro_norms=_clean_neg_zero(b_norms),
        off_block_energy_share=_clean_neg_zero(off_share),
        was_single=was_single,
    )


# ---------------------------------------------------------------------------
# 3. Boolean Hypercube (2^3) & Tesseract (2^4) Möbius & Bianchi Tensors
# ---------------------------------------------------------------------------


def _wedge_pair_vec(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute exterior 2-form ``u ^ v`` in upper-triangular order ``(N, C(k, 2))``."""
    k = u.shape[-1]
    tri_i, tri_j = np.triu_indices(k, k=1)
    return u[..., tri_i] * v[..., tri_j] - u[..., tri_j] * v[..., tri_i]


def _diamond_bivector(z00: np.ndarray, z10: np.ndarray, z11: np.ndarray, z01: np.ndarray) -> np.ndarray:
    """Exact oriented Stokes area bivector of closed loop ``00 -> 10 -> 11 -> 01 -> 00``."""
    return 0.5 * _wedge_pair_vec(z10 - z01, z11 - z00)


@dataclass
class BooleanCubeMobiusResult:
    """Exact Möbius & Walsh-Hadamard interaction tensor + Bianchi face-holonomy twists."""

    order: int  # 3 for 2^3 cube, 4 for 2^4 tesseract
    n_samples: int
    dim: int
    delta_1st: dict[str, np.ndarray]  # A, B, C (, D)
    delta_2nd: dict[str, np.ndarray]  # AB, BC, AC (, AD, BD, CD)
    delta_3rd: dict[str, np.ndarray]  # ABC (, ABD, ACD, BCD)
    delta_ABC: np.ndarray  # primary 3rd-order interaction (N, k)
    delta_ABCD: np.ndarray | None  # (N, k) if order == 4 else None
    omega_diamond_0: dict[str, np.ndarray]  # AB, BC, AC diamond bivectors at third bit = 0
    omega_diamond_1: dict[str, np.ndarray]  # AB, BC, AC diamond bivectors at third bit = 1
    omega_epi_2nd: dict[str, np.ndarray]  # 0.5 * (z10 - z01) ^ delta_ij
    bianchi_twist: dict[str, np.ndarray]  # AB|C, BC|A, AC|B face-holonomy twists
    bianchi_twist_4th: np.ndarray | None  # AB|CD twist difference if order == 4
    walsh_order_var_fracs: np.ndarray  # (N, order): exact orthogonal variance fractions by order
    hodge_chirality_8d: np.ndarray | None  # (N,) if dim == 8 else None
    wedge2_norm_8d: np.ndarray | None  # (N,) if dim == 8 else None
    was_single: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "order": int(self.order),
            "n_samples": int(self.n_samples),
            "dim": int(self.dim),
            "mean_norm_delta_ABC": round(float(np.mean(np.linalg.norm(self.delta_ABC, axis=1))), 6),
            "mean_norm_bianchi_AB_given_C": round(
                float(np.mean(np.linalg.norm(self.bianchi_twist["AB|C"], axis=1))), 6
            ),
            "mean_walsh_order_var_fracs": [
                round(float(x), 6) for x in np.mean(self.walsh_order_var_fracs, axis=0)
            ],
        }
        if self.delta_ABCD is not None:
            out["mean_norm_delta_ABCD"] = round(
                float(np.mean(np.linalg.norm(self.delta_ABCD, axis=1))), 6
            )
        if self.hodge_chirality_8d is not None:
            out["mean_abs_hodge_chirality_8d"] = round(
                float(np.mean(np.abs(self.hodge_chirality_8d))), 6
            )
        return out


def _walsh_hadamard_order_fractions(Z: np.ndarray, order: int) -> np.ndarray:
    """Compute exact orthogonal Walsh-Hadamard variance fractions by interaction order ``1..order``."""
    n, n_corners, _ = Z.shape
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(order):
        H = np.block([[H, H], [H, -H]])
    H /= float(n_corners)
    # coeffs: (N, 2^order, k)
    coeffs = np.einsum("ij,njk->nik", H, Z)
    energies = np.sum(coeffs * coeffs, axis=2)  # (N, 2^order)
    popcounts = np.array([bin(mask).count("1") for mask in range(n_corners)], dtype=np.int64)
    by_order = np.zeros((n, order), dtype=np.float64)
    for m in range(1, order + 1):
        by_order[:, m - 1] = np.sum(energies[:, popcounts == m], axis=1)
    tot = np.sum(by_order, axis=1, keepdims=True)
    return np.where(tot > 1e-24, by_order / np.where(tot > 1e-24, tot, 1.0), 0.0)


def compute_boolean_cube_mobius_tensor(cube_states: np.ndarray) -> BooleanCubeMobiusResult:
    """Decompose ``2^3`` Boolean cubes or ``2^4`` tesseracts into exact Möbius & Bianchi tensors.

    Corner indexing follows standard binary bitmask order:
      - ``2^3`` cube (``8`` corners): index ``b = 4*a + 2*b_bit + c``
        (``0:000, 1:001(C), 2:010(B), 3:011(BC), 4:100(A), 5:101(AC), 6:110(AB), 7:111(ABC)``).
      - ``2^4`` tesseract (``16`` corners): index ``b = 8*a + 4*b_bit + 2*c + d``
        (``0:0000 ... 15:1111``).
    """
    arr = np.asarray(cube_states, dtype=np.float64)
    if arr.ndim == 2:
        Z = arr[None, :, :]
        was_single = True
    elif arr.ndim == 3:
        Z = arr
        was_single = False
    else:
        raise ValueError(f"Expected 2D (8|16, k) or 3D (N, 8|16, k), got {arr.shape}")

    n, n_corners, dim = Z.shape
    if n_corners == 8:
        order = 3
        z000, z001, z010, z011, z100, z101, z110, z111 = [Z[:, i, :] for i in range(8)]

        delta_1st = {
            "A": _clean_neg_zero(z100 - z000),
            "B": _clean_neg_zero(z010 - z000),
            "C": _clean_neg_zero(z001 - z000),
        }
        delta_2nd = {
            "AB": _clean_neg_zero(z110 - z100 - z010 + z000),
            "BC": _clean_neg_zero(z011 - z010 - z001 + z000),
            "AC": _clean_neg_zero(z101 - z100 - z001 + z000),
        }
        delta_ABC = _clean_neg_zero(
            z111 - (z110 + z101 + z011) + (z100 + z010 + z001) - z000
        )
        delta_3rd = {"ABC": delta_ABC}
        delta_ABCD = None

        om0 = {
            "AB": _clean_neg_zero(_diamond_bivector(z000, z100, z110, z010)),
            "BC": _clean_neg_zero(_diamond_bivector(z000, z010, z011, z001)),
            "AC": _clean_neg_zero(_diamond_bivector(z000, z100, z101, z001)),
        }
        om1 = {
            "AB": _clean_neg_zero(_diamond_bivector(z001, z101, z111, z011)),
            "BC": _clean_neg_zero(_diamond_bivector(z100, z110, z111, z101)),
            "AC": _clean_neg_zero(_diamond_bivector(z010, z110, z111, z011)),
        }
        om_epi = {
            "AB": _clean_neg_zero(0.5 * _wedge_pair_vec(z100 - z010, delta_2nd["AB"])),
            "BC": _clean_neg_zero(0.5 * _wedge_pair_vec(z010 - z001, delta_2nd["BC"])),
            "AC": _clean_neg_zero(0.5 * _wedge_pair_vec(z100 - z001, delta_2nd["AC"])),
        }
        bianchi = {
            "AB|C": _clean_neg_zero(om1["AB"] - om0["AB"]),
            "BC|A": _clean_neg_zero(om1["BC"] - om0["BC"]),
            "AC|B": _clean_neg_zero(om1["AC"] - om0["AC"]),
        }
        bianchi_4th = None

    elif n_corners == 16:
        order = 4
        # Helper indexing by 4-bit tuple (a, b, c, d)
        def _z(a: int, b: int, c: int, d: int) -> np.ndarray:
            return Z[:, 8 * a + 4 * b + 2 * c + d, :]

        z0 = _z(0, 0, 0, 0)
        delta_1st = {
            "A": _clean_neg_zero(_z(1, 0, 0, 0) - z0),
            "B": _clean_neg_zero(_z(0, 1, 0, 0) - z0),
            "C": _clean_neg_zero(_z(0, 0, 1, 0) - z0),
            "D": _clean_neg_zero(_z(0, 0, 0, 1) - z0),
        }
        delta_2nd = {
            "AB": _clean_neg_zero(_z(1, 1, 0, 0) - _z(1, 0, 0, 0) - _z(0, 1, 0, 0) + z0),
            "AC": _clean_neg_zero(_z(1, 0, 1, 0) - _z(1, 0, 0, 0) - _z(0, 0, 1, 0) + z0),
            "AD": _clean_neg_zero(_z(1, 0, 0, 1) - _z(1, 0, 0, 0) - _z(0, 0, 0, 1) + z0),
            "BC": _clean_neg_zero(_z(0, 1, 1, 0) - _z(0, 1, 0, 0) - _z(0, 0, 1, 0) + z0),
            "BD": _clean_neg_zero(_z(0, 1, 0, 1) - _z(0, 1, 0, 0) - _z(0, 0, 0, 1) + z0),
            "CD": _clean_neg_zero(_z(0, 0, 1, 1) - _z(0, 0, 1, 0) - _z(0, 0, 0, 1) + z0),
        }
        delta_ABC = _clean_neg_zero(
            _z(1, 1, 1, 0)
            - (_z(1, 1, 0, 0) + _z(1, 0, 1, 0) + _z(0, 1, 1, 0))
            + (_z(1, 0, 0, 0) + _z(0, 1, 0, 0) + _z(0, 0, 1, 0))
            - z0
        )
        delta_ABD = _clean_neg_zero(
            _z(1, 1, 0, 1)
            - (_z(1, 1, 0, 0) + _z(1, 0, 0, 1) + _z(0, 1, 0, 1))
            + (_z(1, 0, 0, 0) + _z(0, 1, 0, 0) + _z(0, 0, 0, 1))
            - z0
        )
        delta_ACD = _clean_neg_zero(
            _z(1, 0, 1, 1)
            - (_z(1, 0, 1, 0) + _z(1, 0, 0, 1) + _z(0, 0, 1, 1))
            + (_z(1, 0, 0, 0) + _z(0, 0, 1, 0) + _z(0, 0, 0, 1))
            - z0
        )
        delta_BCD = _clean_neg_zero(
            _z(0, 1, 1, 1)
            - (_z(0, 1, 1, 0) + _z(0, 1, 0, 1) + _z(0, 0, 1, 1))
            + (_z(0, 1, 0, 0) + _z(0, 0, 1, 0) + _z(0, 0, 0, 1))
            - z0
        )
        delta_3rd = {"ABC": delta_ABC, "ABD": delta_ABD, "ACD": delta_ACD, "BCD": delta_BCD}

        signs4 = np.array(
            [1.0 if ((4 - bin(m).count("1")) % 2 == 0) else -1.0 for m in range(16)],
            dtype=np.float64,
        )
        delta_ABCD = _clean_neg_zero(np.einsum("m,nmk->nk", signs4, Z))

        om0 = {
            "AB": _clean_neg_zero(_diamond_bivector(_z(0, 0, 0, 0), _z(1, 0, 0, 0), _z(1, 1, 0, 0), _z(0, 1, 0, 0))),
            "BC": _clean_neg_zero(_diamond_bivector(_z(0, 0, 0, 0), _z(0, 1, 0, 0), _z(0, 1, 1, 0), _z(0, 0, 1, 0))),
            "AC": _clean_neg_zero(_diamond_bivector(_z(0, 0, 0, 0), _z(1, 0, 0, 0), _z(1, 0, 1, 0), _z(0, 0, 1, 0))),
        }
        om1 = {
            "AB": _clean_neg_zero(_diamond_bivector(_z(0, 0, 1, 0), _z(1, 0, 1, 0), _z(1, 1, 1, 0), _z(0, 1, 1, 0))),
            "BC": _clean_neg_zero(_diamond_bivector(_z(1, 0, 0, 0), _z(1, 1, 0, 0), _z(1, 1, 1, 0), _z(1, 0, 1, 0))),
            "AC": _clean_neg_zero(_diamond_bivector(_z(0, 1, 0, 0), _z(1, 1, 0, 0), _z(1, 1, 1, 0), _z(0, 1, 1, 0))),
        }
        om_epi = {
            "AB": _clean_neg_zero(0.5 * _wedge_pair_vec(_z(1, 0, 0, 0) - _z(0, 1, 0, 0), delta_2nd["AB"])),
            "BC": _clean_neg_zero(0.5 * _wedge_pair_vec(_z(0, 1, 0, 0) - _z(0, 0, 1, 0), delta_2nd["BC"])),
            "AC": _clean_neg_zero(0.5 * _wedge_pair_vec(_z(1, 0, 0, 0) - _z(0, 0, 1, 0), delta_2nd["AC"])),
        }
        bianchi_d0 = _clean_neg_zero(om1["AB"] - om0["AB"])
        om_ab_c0_d1 = _diamond_bivector(_z(0, 0, 0, 1), _z(1, 0, 0, 1), _z(1, 1, 0, 1), _z(0, 1, 0, 1))
        om_ab_c1_d1 = _diamond_bivector(_z(0, 0, 1, 1), _z(1, 0, 1, 1), _z(1, 1, 1, 1), _z(0, 1, 1, 1))
        bianchi_d1 = om_ab_c1_d1 - om_ab_c0_d1
        bianchi = {
            "AB|C": bianchi_d0,
            "BC|A": _clean_neg_zero(om1["BC"] - om0["BC"]),
            "AC|B": _clean_neg_zero(om1["AC"] - om0["AC"]),
            "AB|C(D=1)": _clean_neg_zero(bianchi_d1),
        }
        bianchi_4th = _clean_neg_zero(bianchi_d1 - bianchi_d0)
    else:
        raise ValueError(f"cube_states must have 8 (2^3) or 16 (2^4) corners, got {n_corners}")

    walsh_fracs = _walsh_hadamard_order_fractions(Z, order)

    hodge_8d: np.ndarray | None = None
    wedge2_8d: np.ndarray | None = None
    if dim == 8:
        # Combine all three cyclic Bianchi face twists into a single 8D 2-form per cube
        om_tot = bianchi["AB|C"] + bianchi["BC|A"] + bianchi["AC|B"]
        hier = compute_exterior_wedge_hierarchy(om_tot, k=8)
        hodge_8d = hier.hodge_chirality
        wedge2_8d = hier.wedge_norms[:, 1]

    return BooleanCubeMobiusResult(
        order=order,
        n_samples=n,
        dim=dim,
        delta_1st=delta_1st,
        delta_2nd=delta_2nd,
        delta_3rd=delta_3rd,
        delta_ABC=delta_ABC,
        delta_ABCD=delta_ABCD,
        omega_diamond_0=om0,
        omega_diamond_1=om1,
        omega_epi_2nd=om_epi,
        bianchi_twist=bianchi,
        bianchi_twist_4th=bianchi_4th,
        walsh_order_var_fracs=_clean_neg_zero(walsh_fracs),
        hodge_chirality_8d=hodge_8d,
        wedge2_norm_8d=wedge2_8d,
        was_single=was_single,
    )


# ---------------------------------------------------------------------------
# 4. 8D Bilinear Composition & Non-Associative Trilinear Tree Associator
# ---------------------------------------------------------------------------


def quaternion_pair_multiplication_tensor() -> np.ndarray:
    """Exact ``8 x 8 x 8`` associative bilinear tensor for ``H (+) H`` (two decoupled 4D quaternions)."""
    q_rules = [
        # (i, j, k, sign) for H basis {0:1, 1:i, 2:j, 3:k}
        (0, 0, 0, 1.0), (0, 1, 1, 1.0), (0, 2, 2, 1.0), (0, 3, 3, 1.0),
        (1, 0, 1, 1.0), (1, 1, 0, -1.0), (1, 2, 3, 1.0), (1, 3, 2, -1.0),
        (2, 0, 2, 1.0), (2, 1, 3, -1.0), (2, 2, 0, -1.0), (2, 3, 1, 1.0),
        (3, 0, 3, 1.0), (3, 1, 2, 1.0), (3, 2, 1, -1.0), (3, 3, 0, -1.0),
    ]
    B = np.zeros((8, 8, 8), dtype=np.float64)
    for off in (0, 4):
        for i, j, k, s in q_rules:
            B[off + i, off + j, off + k] = s
    return B


def octonion_multiplication_tensor() -> np.ndarray:
    """Exact ``8 x 8 x 8`` Cayley-Dickson octonion ``O`` multiplication tensor (normed, non-associative).

    Uses the standard Fano-plane oriented triples:
    ``(1,2,3), (1,4,5), (1,7,6), (2,4,6), (2,5,7), (3,4,7), (3,6,5)``.
    Satisfies ``||x * y|| == ||x|| * ||y||`` identically and ``[e_i, e_j, e_k] != 0`` off associative lines.
    """
    B = np.zeros((8, 8, 8), dtype=np.float64)
    # Unit element e_0
    for i in range(8):
        B[0, i, i] = 1.0
        B[i, 0, i] = 1.0
    for i in range(1, 8):
        B[i, i, 0] = -1.0
    fano_triples = [
        (1, 2, 3),
        (1, 4, 5),
        (1, 7, 6),
        (2, 4, 6),
        (2, 5, 7),
        (3, 4, 7),
        (3, 6, 5),
    ]
    for a, b, c in fano_triples:
        # Cyclic positive, anticyclic negative
        B[a, b, c] = 1.0
        B[b, c, a] = 1.0
        B[c, a, b] = 1.0
        B[b, a, c] = -1.0
        B[c, b, a] = -1.0
        B[a, c, b] = -1.0
    return B


def _r2_multioutput(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-24:
        return 1.0 if ss_res < 1e-24 else 0.0
    return float(1.0 - ss_res / ss_tot)


@dataclass
class BilinearAssociatorResult:
    """Fitted 8D (or k-D) ridge-regularized bilinear algebra & trilinear tree associator."""

    dim: int
    tensor: np.ndarray  # (k, k, k): B(u, v)_c = sum_{a,b} u_a v_b tensor[a, b, c]
    ridge: float
    fit_mode: str
    norm_preservation_ratio_mean: float
    norm_preservation_ratio_cv: float
    commutator_norm_mean: float
    associator_norm_mean: float
    associator_relative_norm: float
    train_r2_left: float
    train_r2_right: float
    train_r2_associator: float

    def compose(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Evaluate bilinear product ``B(u, v)``."""
        uf = np.asarray(u, dtype=np.float64)
        vf = np.asarray(v, dtype=np.float64)
        return np.einsum("...a,...b,abc->...c", uf, vf, self.tensor)

    def commutator(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Evaluate commutator ``[u, v]_B = B(u, v) - B(v, u)``."""
        return self.compose(u, v) - self.compose(v, u)

    def associator(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Evaluate trilinear associator ``[x, y, z]_B = B(B(x, y), z) - B(x, B(y, z))``."""
        return self.compose(self.compose(x, y), z) - self.compose(x, self.compose(y, z))

    def evaluate(
        self,
        X_left: np.ndarray,
        Y_mid: np.ndarray,
        Z_right: np.ndarray,
        tree_left_states: np.ndarray,
        tree_right_states: np.ndarray,
    ) -> dict[str, Any]:
        """Strictly out-of-sample evaluation on held-out ``Discovery-Val`` or ``OPTIMA`` trees."""
        X = np.asarray(X_left, dtype=np.float64)
        Y = np.asarray(Y_mid, dtype=np.float64)
        Z = np.asarray(Z_right, dtype=np.float64)
        L = np.asarray(tree_left_states, dtype=np.float64)
        R = np.asarray(tree_right_states, dtype=np.float64)

        xy = self.compose(X, Y)
        yz = self.compose(Y, Z)
        L_hat = self.compose(xy, Z)
        R_hat = self.compose(X, yz)
        assoc_hat = L_hat - R_hat
        assoc_obs = L - R
        comm_xy = self.commutator(X, Y)

        nx = np.linalg.norm(X, axis=1)
        ny = np.linalg.norm(Y, axis=1)
        nxy = np.linalg.norm(xy, axis=1)
        denom = nx * ny
        valid = denom > 1e-12
        ratios = nxy[valid] / denom[valid] if np.any(valid) else np.zeros(1, dtype=np.float64)
        r_mean = float(np.mean(ratios))
        r_cv = float(np.std(ratios) / max(r_mean, 1e-12))

        assoc_norms = np.linalg.norm(assoc_hat, axis=1)
        tree_scale = 0.5 * (np.linalg.norm(L_hat, axis=1) + np.linalg.norm(R_hat, axis=1))
        rel_assoc = float(np.mean(assoc_norms) / max(float(np.mean(tree_scale)), 1e-12))

        # Vector cosine between predicted associator [x, y, z]_B and observed (L - R)
        dot_lr = np.sum(assoc_hat * assoc_obs, axis=1)
        denom_lr = np.linalg.norm(assoc_hat, axis=1) * np.linalg.norm(assoc_obs, axis=1)
        cos_lr = float(np.mean(np.where(denom_lr > 1e-12, dot_lr / np.where(denom_lr > 1e-12, denom_lr, 1.0), 0.0)))

        return {
            "n_trees": int(X.shape[0]),
            "r2_left": round(_r2_multioutput(L, L_hat), 6),
            "r2_right": round(_r2_multioutput(R, R_hat), 6),
            "r2_associator": round(_r2_multioutput(assoc_obs, assoc_hat), 6),
            "associator_cosine": round(cos_lr, 6),
            "norm_preservation_ratio_mean": round(r_mean, 6),
            "norm_preservation_ratio_cv": round(r_cv, 6),
            "commutator_norm_mean": round(float(np.mean(np.linalg.norm(comm_xy, axis=1))), 6),
            "associator_norm_mean": round(float(np.mean(assoc_norms)), 6),
            "associator_relative_norm": round(rel_assoc, 6),
            "pred_associator": assoc_hat,
        }

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "dim": int(self.dim),
            "ridge": float(self.ridge),
            "fit_mode": self.fit_mode,
            "norm_preservation_ratio_mean": round(self.norm_preservation_ratio_mean, 6),
            "norm_preservation_ratio_cv": round(self.norm_preservation_ratio_cv, 6),
            "commutator_norm_mean": round(self.commutator_norm_mean, 6),
            "associator_norm_mean": round(self.associator_norm_mean, 6),
            "associator_relative_norm": round(self.associator_relative_norm, 6),
            "train_r2_left": round(self.train_r2_left, 6),
            "train_r2_right": round(self.train_r2_right, 6),
            "train_r2_associator": round(self.train_r2_associator, 6),
        }


def fit_bilinear_associator_8d(
    X_left: np.ndarray,
    Y_op_or_mid: np.ndarray,
    Z_right: np.ndarray,
    tree_left_states: np.ndarray,
    tree_right_states: np.ndarray,
    *,
    xy_states: np.ndarray | None = None,
    yz_states: np.ndarray | None = None,
    ridge: float = 1e-2,
    max_iter: int = 250,
    n_restarts: int = 2,
    seed: int = 42,
) -> BilinearAssociatorResult:
    """Fit a ridge-regularized bilinear composition ``B: R^k x R^k -> R^k`` strictly on train data.

    When intermediate binary states ``xy_states`` (and optionally ``yz_states``) are supplied,
    uses exact closed-form ridge regression over Kronecker products ``u (x) v``.
    When only ternary trees ``((X, Y), Z) -> L`` and ``(X, (Y, Z)) -> R`` are supplied,
    optimizes the exact analytical-gradient ternary objective via L-BFGS-B.
    """
    X = np.asarray(X_left, dtype=np.float64)
    Y = np.asarray(Y_op_or_mid, dtype=np.float64)
    Z = np.asarray(Z_right, dtype=np.float64)
    L = np.asarray(tree_left_states, dtype=np.float64)
    R = np.asarray(tree_right_states, dtype=np.float64)
    if not (X.ndim == Y.ndim == Z.ndim == L.ndim == R.ndim == 2):
        raise ValueError("All inputs must be 2D arrays of shape (N, k)")
    if not (X.shape == Y.shape == Z.shape == L.shape == R.shape):
        raise ValueError(
            f"All inputs must share shape (N, k), got {X.shape}, {Y.shape}, {Z.shape}, {L.shape}, {R.shape}"
        )
    n, k = X.shape
    lam = float(ridge)

    if xy_states is not None:
        XY = np.asarray(xy_states, dtype=np.float64)
        if XY.shape != (n, k):
            raise ValueError(f"xy_states shape {XY.shape} != {(n, k)}")
        U_blocks = [X, XY]
        V_blocks = [Y, Z]
        T_blocks = [XY, L]
        if yz_states is not None:
            YZ = np.asarray(yz_states, dtype=np.float64)
            if YZ.shape != (n, k):
                raise ValueError(f"yz_states shape {YZ.shape} != {(n, k)}")
            U_blocks.extend([Y, X])
            V_blocks.extend([Z, YZ])
            T_blocks.extend([YZ, R])
        U_all = np.vstack(U_blocks)
        V_all = np.vstack(V_blocks)
        T_all = np.vstack(T_blocks)
        Phi = (U_all[:, :, None] * V_all[:, None, :]).reshape(U_all.shape[0], k * k)
        A_sys = (Phi.T @ Phi) / float(U_all.shape[0]) + lam * np.eye(k * k, dtype=np.float64)
        rhs = (Phi.T @ T_all) / float(U_all.shape[0])
        W = np.linalg.solve(A_sys, rhs)  # (k*k, k)
        B_fit = W.reshape(k, k, k)
        fit_mode = "closed_form_binary_ridge"
    else:
        # Direct ternary tree optimization via exact analytical gradient + L-BFGS-B
        inv_n = 1.0 / float(max(1, n))

        def _obj_and_grad(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
            B = w_flat.reshape(k, k, k)
            xy = np.einsum("na,nb,abc->nc", X, Y, B)
            yz = np.einsum("nb,nc,bcd->nd", Y, Z, B)
            L_hat = np.einsum("na,nb,abc->nc", xy, Z, B)
            R_hat = np.einsum("na,nb,abc->nc", X, yz, B)

            eL = L_hat - L
            eR = R_hat - R
            loss = inv_n * (float(np.sum(eL * eL)) + float(np.sum(eR * eR))) + lam * float(np.sum(B * B))

            # dL / dB (outer + chain through xy)
            gB = 2.0 * inv_n * (
                np.einsum("na,nb,nc->abc", xy, Z, eL)
                + np.einsum("na,nb,nc->abc", X, yz, eR)
            )
            g_xy = 2.0 * inv_n * np.einsum("nc,nb,abc->na", eL, Z, B)
            g_yz = 2.0 * inv_n * np.einsum("nc,na,abc->nb", eR, X, B)
            gB += np.einsum("na,nb,nc->abc", X, Y, g_xy)
            gB += np.einsum("na,nb,nc->abc", Y, Z, g_yz)
            gB += 2.0 * lam * B
            return loss, gB.ravel()

        rng = np.random.default_rng(seed)
        best_loss = float("inf")
        best_B = np.zeros((k, k, k), dtype=np.float64)
        # Warm start 0: identity-like multiplicative seed (e_0 unit) + tiny symmetry break
        init_list = []
        B0 = np.zeros((k, k, k), dtype=np.float64)
        for i in range(k):
            B0[0, i, i] = 0.5
            B0[i, 0, i] = 0.5
        init_list.append(B0 + 0.05 * rng.standard_normal((k, k, k)))
        for _ in range(max(1, int(n_restarts))):
            init_list.append(0.15 * rng.standard_normal((k, k, k)) / math.sqrt(k))

        for B_init in init_list:
            res = minimize(
                _obj_and_grad,
                B_init.ravel(),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8},
            )
            if float(res.fun) < best_loss:
                best_loss = float(res.fun)
                best_B = res.x.reshape(k, k, k)
        B_fit = best_B
        fit_mode = "ternary_lbfgs_ridge"

    # Build result object and compute train diagnostics
    tmp = BilinearAssociatorResult(
        dim=k,
        tensor=_clean_neg_zero(B_fit),
        ridge=lam,
        fit_mode=fit_mode,
        norm_preservation_ratio_mean=0.0,
        norm_preservation_ratio_cv=0.0,
        commutator_norm_mean=0.0,
        associator_norm_mean=0.0,
        associator_relative_norm=0.0,
        train_r2_left=0.0,
        train_r2_right=0.0,
        train_r2_associator=0.0,
    )
    ev = tmp.evaluate(X, Y, Z, L, R)
    return BilinearAssociatorResult(
        dim=k,
        tensor=_clean_neg_zero(B_fit),
        ridge=lam,
        fit_mode=fit_mode,
        norm_preservation_ratio_mean=float(ev["norm_preservation_ratio_mean"]),
        norm_preservation_ratio_cv=float(ev["norm_preservation_ratio_cv"]),
        commutator_norm_mean=float(ev["commutator_norm_mean"]),
        associator_norm_mean=float(ev["associator_norm_mean"]),
        associator_relative_norm=float(ev["associator_relative_norm"]),
        train_r2_left=float(ev["r2_left"]),
        train_r2_right=float(ev["r2_right"]),
        train_r2_associator=float(ev["r2_associator"]),
    )


__all__ = [
    "canonicalize_column_signs",
    "canonical_eigh",
    "canonical_svd",
    "canonical_skew_schur",
    "bivector_to_skew_matrix",
    "skew_matrix_to_bivector",
    "ExteriorWedgeHierarchyResult",
    "compute_exterior_wedge_hierarchy",
    "WilsonTriangleHolonomyResult",
    "compute_wilson_triangle_holonomy",
    "BooleanCubeMobiusResult",
    "compute_boolean_cube_mobius_tensor",
    "quaternion_pair_multiplication_tensor",
    "octonion_multiplication_tensor",
    "BilinearAssociatorResult",
    "fit_bilinear_associator_8d",
]
