"""Reusable PlatonicTransferEngine: Orthogonal Cross-Covariance Projection + Symmetrized CCA + O(b) Procrustes.

Pure NumPy / SciPy / scikit-learn implementation with ZERO PyTorch or Hugging Face
dependencies. Encapsulates the cross-architecture white-box discovery machinery
validated across Qwen3-4B-Instruct-2507 (L20) and Granite-3.1-2B-Instruct (L22):

  1. ``leace_erase`` — Orthogonal cross-covariance subspace projection
     ``X_clean = X - (X Q) Q^T`` (inspired by LEACE, Belrose et al. 2023; exact empirical
     cross-covariance zeroing without ``Sigma_{XX}^{-1/2}`` oblique amplification).
  2. ``fit_symmetrized_group_cca`` / ``fit_multiset_symmetrized_cca`` — Label-blind
     within-group topic-cancelled ridge-whitened CCA / MAXVAR generalized CCA
     (Kettenring 1971) over canonically oriented symmetric differences with
     canonical ``+0.0`` zero normalization for exact ``u <-> v`` swap invariance.
  3. ``align_procrustes_blocks`` — Unsupervised ``O(b)`` Orthogonal Procrustes
     alignment + consensus principal-axis orientation across ``b``-dimensional
     block-sparse subspaces.
  4. ``PlatonicTransferEngine`` — End-to-end estimator combining unsupervised
     alignment, bootstrap-stable antisymmetric sparse law fitting (``<= 12``
     weights), and zero-shot cross-architecture transfer evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest, norm, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


# ---------------------------------------------------------------------------
# 0. Cross-BLAS Deterministic Sign Canonicalization (OpenBLAS vs Accelerate)
# ---------------------------------------------------------------------------


def _canonicalize_column_signs(
    V: np.ndarray,
    *,
    tie_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically orient each column v so v[idx] > 0 (smallest index within tie_tol of max)."""
    arr = np.asarray(V, dtype=np.float64)
    squeeze = arr.ndim == 1
    M = arr[:, None].copy() if squeeze else arr.copy()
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
    M = np.where(M == 0.0, 0.0, M)
    return (M[:, 0], signs) if squeeze else (M, signs)


def _canonical_eigh(A: np.ndarray, *, tie_tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh(0.5 * (A + A.T))
    evecs_c, _ = _canonicalize_column_signs(evecs, tie_tol=tie_tol)
    return np.where(evals == 0.0, 0.0, evals), evecs_c


def _canonical_svd(
    A: np.ndarray,
    *,
    full_matrices: bool = False,
    tie_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    U, s, Vt = np.linalg.svd(A, full_matrices=full_matrices)
    k = len(s)
    U_c = U.copy()
    Vt_c = Vt.copy()
    if k > 0:
        U_lead, signs = _canonicalize_column_signs(U_c[:, :k], tie_tol=tie_tol)
        U_c[:, :k] = U_lead
        Vt_c[:k, :] = np.where(Vt_c[:k, :] * signs[:, None] == 0.0, 0.0, Vt_c[:k, :] * signs[:, None])
    return np.where(U_c == 0.0, 0.0, U_c), np.where(s == 0.0, 0.0, s), np.where(Vt_c == 0.0, 0.0, Vt_c)


# ---------------------------------------------------------------------------
# 1. Orthogonal Cross-Covariance Projection (QR Cross-Covariance Annihilation)
# ---------------------------------------------------------------------------


@dataclass
class LEACEResult:
    """Result of exact orthogonal cross-covariance erasure."""

    X_train: np.ndarray
    X_splits: tuple[np.ndarray, ...]
    Q: np.ndarray
    x_mean: np.ndarray
    c_mean: np.ndarray
    c_std: np.ndarray
    max_proj_residual: float
    max_cov_residual: float
    rank: int

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project out the erased confound subspace ``Q`` from new representations."""
        Xf = np.asarray(X, dtype=np.float64)
        if self.Q.shape[1] == 0:
            return Xf.copy()
        return Xf - (Xf @ self.Q) @ self.Q.T


def leace_erase(
    X_train: np.ndarray,
    C_train: np.ndarray,
    *X_splits: np.ndarray,
    tol: float = 1e-5,
) -> LEACEResult:
    """Orthogonal cross-covariance subspace projection (inspired by LEACE, Belrose et al. 2023).

    Computes the QR-reorthogonalized left singular basis ``Q`` spanning the empirical
    cross-covariance ``Sigma_XC = Cov(X_train, C_train_z)`` and applies the symmetric
    orthogonal projector ``X_clean = X - (X Q) Q^T`` to ``X_train`` and every split in
    ``X_splits``. This zeroes empirical training cross-covariance without ``Sigma_{XX}^{-1/2}``
    amplification (noting that non-trivial projection can alter pairwise cosines, and differs
    from minimum-distortion oblique LEACE when ``Sigma_{XX}`` is anisotropic).

    Parameters
    ----------
    X_train:
        Training representations of shape ``(n_train, d)``.
    C_train:
        Confound matrix of shape ``(n_train, k)`` or ``(n_train,)``.
    *X_splits:
        Zero or more held-out representation matrices of shape ``(n_split, d)`` to
        transform with the exact same locked projector ``I - Q Q^T``.
    tol:
        Hard numerical verification ceiling on projection and covariance residuals.
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    if X_tr.ndim != 2:
        raise ValueError(f"X_train must be 2D (n, d), got shape {X_tr.shape}")
    C_tr = np.asarray(C_train, dtype=np.float64)
    if C_tr.ndim == 1:
        C_tr = C_tr[:, None]
    if C_tr.shape[0] != X_tr.shape[0]:
        raise ValueError(f"Row mismatch: X_train has {X_tr.shape[0]} rows, C_train has {C_tr.shape[0]}")

    n, d = X_tr.shape
    x_mean = X_tr.mean(axis=0, keepdims=True)
    c_mean = C_tr.mean(axis=0, keepdims=True)
    c_std = C_tr.std(axis=0, keepdims=True)
    valid_cols = (c_std.ravel() > 1e-12)
    c_std_safe = np.where(c_std > 1e-12, c_std, 1.0)
    Cz = (C_tr - c_mean) / c_std_safe

    if not np.any(valid_cols):
        Q = np.zeros((d, 0), dtype=np.float64)
        X_tr_clean = X_tr.copy()
        cleaned_splits = tuple(np.asarray(Xs, dtype=np.float64).copy() for Xs in X_splits)
        return LEACEResult(
            X_train=X_tr_clean,
            X_splits=cleaned_splits,
            Q=Q,
            x_mean=x_mean,
            c_mean=c_mean,
            c_std=c_std_safe,
            max_proj_residual=0.0,
            max_cov_residual=0.0,
            rank=0,
        )

    Cz_valid = Cz[:, valid_cols]
    Xc = X_tr - x_mean
    # Cross-covariance Sigma_XC in R^{d x k_valid}
    sigma_xc = (Xc.T @ Cz_valid) / max(1, n)
    # SVD extracts an exact orthonormal basis Q for col(Sigma_XC) even if confounds are collinear
    U, s, _ = _canonical_svd(sigma_xc, full_matrices=False)
    rank = int(np.sum(s > 1e-12 * max(float(s[0]) if len(s) else 0.0, 1.0)))
    Q = np.ascontiguousarray(U[:, :rank], dtype=np.float64)
    # Re-orthonormalize via reduced QR for tightest float64 numerical residual
    if rank > 0:
        Q, _ = np.linalg.qr(Q, mode="reduced")
        Q, _ = _canonicalize_column_signs(Q)

    X_tr_clean = X_tr - (X_tr @ Q) @ Q.T
    cleaned_splits = tuple(
        np.asarray(Xs, dtype=np.float64) - (np.asarray(Xs, dtype=np.float64) @ Q) @ Q.T
        for Xs in X_splits
    )

    max_proj = float(np.max(np.abs(X_tr_clean @ Q))) if rank > 0 else 0.0
    for Xs_c in cleaned_splits:
        if rank > 0 and len(Xs_c) > 0:
            max_proj = max(max_proj, float(np.max(np.abs(Xs_c @ Q))))

    Xc_clean = X_tr_clean - X_tr_clean.mean(axis=0, keepdims=True)
    cov_after = (Xc_clean.T @ Cz_valid) / max(1, n)
    max_cov = float(np.max(np.abs(cov_after))) if cov_after.size else 0.0

    if max_proj >= tol or max_cov >= tol:
        raise RuntimeError(
            f"LEACE erasure failed tolerance {tol:.1e}: "
            f"max_proj={max_proj:.2e}, max_cov={max_cov:.2e}"
        )

    return LEACEResult(
        X_train=X_tr_clean,
        X_splits=cleaned_splits,
        Q=Q,
        x_mean=x_mean,
        c_mean=c_mean,
        c_std=c_std_safe,
        max_proj_residual=max_proj,
        max_cov_residual=max_cov,
        rank=rank,
    )


# ---------------------------------------------------------------------------
# 2. Label-Blind Symmetrized Within-Group Regularized CCA (0.00e+00 Swap Inv.)
# ---------------------------------------------------------------------------


def _canonicalize_pair_diffs(
    XA_u: np.ndarray,
    XA_v: np.ndarray,
    XB_u: np.ndarray,
    XB_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build canonically oriented within-pair differences bitwise invariant to ``u <-> v`` swaps.

    In IEEE-754 arithmetic, ``(u - v) == -(v - u)`` bit-for-bit. Choosing a deterministic
    sign from the first nonzero coordinate of ``(XA_u - XA_v)`` (falling back to ``XB``)
    forces every row ``i`` of ``(dA, dB)`` to be bit-for-bit identical whether pair ``i``
    is supplied as ``(u, v)`` or ``(v, u)``.
    """
    dA = 0.5 * (XA_u - XA_v)
    dB = 0.5 * (XB_u - XB_v)
    n = dA.shape[0]
    signs = np.ones(n, dtype=np.float64)
    for i in range(n):
        nz_a = np.flatnonzero(dA[i] != 0.0)
        if nz_a.size > 0:
            if dA[i, nz_a[0]] < 0.0:
                signs[i] = -1.0
        else:
            nz_b = np.flatnonzero(dB[i] != 0.0)
            if nz_b.size > 0 and dB[i, nz_b[0]] < 0.0:
                signs[i] = -1.0
    outA = dA * signs[:, None]
    outB = dB * signs[:, None]
    # Canonicalize IEEE-754 negative zero (-0.0 -> +0.0) for bit-exact swap invariance
    outA = np.where(outA == 0.0, 0.0, outA)
    outB = np.where(outB == 0.0, 0.0, outB)
    return outA, outB


@dataclass
class SymmetrizedCCAResult:
    """Unsupervised within-group Regularized CCA alignment between two model spaces."""

    A_axes: np.ndarray
    B_axes: np.ndarray
    mu_a: np.ndarray
    mu_b: np.ndarray
    canon_corrs: np.ndarray
    n_modes: int
    n_pca_a: int
    n_pca_b: int
    ridge: float

    def transform_a(self, X_A: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X_A, dtype=np.float64)
        return (Xf - self.mu_a) @ self.A_axes

    def transform_b(self, X_B: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X_B, dtype=np.float64)
        return (Xf - self.mu_b) @ self.B_axes

    def transform(self, X_A: np.ndarray, X_B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.transform_a(X_A), self.transform_b(X_B)


def fit_symmetrized_group_cca(
    XA_u: np.ndarray,
    XA_v: np.ndarray,
    XB_u: np.ndarray,
    XB_v: np.ndarray,
    n_pca: int = 64,
    ridge: float = 5e-2,
    max_modes: int = 24,
) -> SymmetrizedCCAResult:
    """Fit label-blind within-group topic-cancelled Regularized CCA between Model A and Model B.

    Constructs the exact symmetrized difference cloud ``[+d_canon, -d_canon]`` where
    ``d_canon = sign_i * (u_i - v_i) / 2``, cancelling static group/topic baselines while
    maintaining literal ``0.00e+00`` bitwise invariance under any subset of ``u_i <-> v_i``
    swaps.
    """
    Au = np.asarray(XA_u, dtype=np.float64)
    Av = np.asarray(XA_v, dtype=np.float64)
    Bu = np.asarray(XB_u, dtype=np.float64)
    Bv = np.asarray(XB_v, dtype=np.float64)
    if not (Au.shape == Av.shape and Bu.shape == Bv.shape and Au.shape[0] == Bu.shape[0]):
        raise ValueError(
            f"Incompatible shapes: XA_u={Au.shape}, XA_v={Av.shape}, XB_u={Bu.shape}, XB_v={Bv.shape}"
        )

    # Commutative pair midpoints -> bit-for-bit identical under u <-> v swaps
    mu_a = (0.5 * (Au + Av)).mean(axis=0, keepdims=True)
    mu_b = (0.5 * (Bu + Bv)).mean(axis=0, keepdims=True)

    # Canonically oriented symmetric difference clouds (A_sym^T A_sym / (2n) == d^T d / n)
    dA, dB = _canonicalize_pair_diffs(Au, Av, Bu, Bv)
    n_p = dA.shape[0]

    def _fast_whitener(D: np.ndarray, k_max: int) -> tuple[np.ndarray, int]:
        n_r, d_c = D.shape
        k = min(int(k_max), n_r, d_c)
        if n_r < d_c:
            evals, evecs = _canonical_eigh(D @ D.T)
            order = np.argsort(evals)[::-1][:k]
            ev_top = np.maximum(evals[order], 0.0)
            s_top = np.sqrt(ev_top)
            U_top = evecs[:, order]
            valid = s_top > 1e-12
            V = np.zeros((d_c, k), dtype=np.float64)
            if np.any(valid):
                V[:, valid] = (D.T @ U_top[:, valid]) / s_top[valid][None, :]
                V[:, valid], _ = _canonicalize_column_signs(V[:, valid])
            lam = ev_top / max(1, n_r)
        else:
            _, S, Vt = _canonical_svd(D, full_matrices=False)
            V, _ = _canonicalize_column_signs(Vt[:k].T)
            lam = (S[:k] ** 2) / max(1, n_r)
        reg = float(ridge) * max(float(np.mean(lam)), 1e-12)
        return V / np.sqrt(lam + reg)[None, :], k

    W_a, k_a = _fast_whitener(dA, n_pca)
    W_b, k_b = _fast_whitener(dB, n_pca)

    Za = dA @ W_a
    Zb = dB @ W_b
    C_ab = (Za.T @ Zb) / max(1, n_p)
    U, sig, Vt = _canonical_svd(C_ab, full_matrices=False)

    k_keep = min(int(max_modes), len(sig))
    A_axes = W_a @ U[:, :k_keep]
    B_axes = W_b @ Vt[:k_keep].T

    # Standardize each canonical mode to unit RMS on the symmetric difference cloud
    # and deterministically orient each mode's sign from its largest-magnitude loading on A.
    corrs = np.zeros(k_keep, dtype=np.float64)
    for k in range(k_keep):
        pa = dA @ A_axes[:, k]
        pb = dB @ B_axes[:, k]
        na = float(np.sqrt(np.mean(pa * pa) + 1e-12))
        nb = float(np.sqrt(np.mean(pb * pb) + 1e-12))
        A_axes[:, k] /= na
        B_axes[:, k] /= nb
        pa /= na
        pb /= nb
        r = float(np.dot(pa, pb) / max(np.linalg.norm(pa) * np.linalg.norm(pb), 1e-12))
        if r < 0.0:
            B_axes[:, k] = -B_axes[:, k]
            r = -r
        # Canonical sign anchor on A_axes[:, k] with deterministic 1e-9 near-tie smallest-index rule
        _, s_anchor = _canonicalize_column_signs(A_axes[:, k])
        if float(s_anchor[0]) < 0.0:
            A_axes[:, k] = -A_axes[:, k]
            B_axes[:, k] = -B_axes[:, k]
        corrs[k] = r

    return SymmetrizedCCAResult(
        A_axes=A_axes,
        B_axes=B_axes,
        mu_a=mu_a,
        mu_b=mu_b,
        canon_corrs=corrs,
        n_modes=k_keep,
        n_pca_a=k_a,
        n_pca_b=k_b,
        ridge=float(ridge),
    )


# ---------------------------------------------------------------------------
# 2B. Multiset (M >= 2) Symmetrized MAXVAR CCA (0.00e+00 Swap Invariant)
# ---------------------------------------------------------------------------


def _canonicalize_multiset_pair_diffs(
    views_u: Sequence[np.ndarray],
    views_v: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Canonically orient within-pair differences across M >= 2 views with 0.00e+00 swap invariance.

    Determines each pair's deterministic sign from the first nonzero coordinate in view 0
    (falling back sequentially to views 1 .. M-1) and applies that shared sign across all M
    views simultaneously so swapping (u_i, v_i) across all M views yields bit-for-bit identical
    rows in every view.
    """
    diffs = [0.5 * (u - v) for u, v in zip(views_u, views_v)]
    n = diffs[0].shape[0]
    signs = np.ones(n, dtype=np.float64)
    for i in range(n):
        for d_view in diffs:
            nz = np.flatnonzero(d_view[i] != 0.0)
            if nz.size > 0:
                if d_view[i, nz[0]] < 0.0:
                    signs[i] = -1.0
                break
    out: list[np.ndarray] = []
    for d in diffs:
        scaled = d * signs[:, None]
        # Canonicalize IEEE-754 negative zero (-0.0 -> +0.0) for bit-exact swap invariance
        out.append(np.where(scaled == 0.0, 0.0, scaled))
    return out


@dataclass
class MultisetCCAResult:
    """Unsupervised M-species symmetrized MAXVAR Regularized CCA alignment."""

    axes: tuple[np.ndarray, ...]
    means: tuple[np.ndarray, ...]
    maxvar_eigenvalues: np.ndarray
    pairwise_corrs: np.ndarray  # (n_modes, M, M)
    mean_pairwise_corrs: np.ndarray  # (n_modes,)
    n_views: int
    n_modes: int
    n_pca_per_view: tuple[int, ...]
    ridge: float

    def transform_view(self, view_idx: int, X: np.ndarray) -> np.ndarray:
        """Project representations from view ``view_idx`` into the shared K-D canonical space."""
        Xf = np.asarray(X, dtype=np.float64)
        return (Xf - self.means[view_idx]) @ self.axes[view_idx]

    def transform_all(self, views: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Project all M views into the shared K-D canonical space."""
        if len(views) != self.n_views:
            raise ValueError(f"Expected {self.n_views} views, got {len(views)}")
        return [self.transform_view(m, X) for m, X in enumerate(views)]

    def consensus(self, views: Sequence[np.ndarray]) -> np.ndarray:
        """Compute the equal-weighted M-species consensus coordinates."""
        proj = self.transform_all(views)
        return np.mean(np.stack(proj, axis=0), axis=0)


def fit_multiset_symmetrized_cca(
    views_u: Sequence[np.ndarray],
    views_v: Sequence[np.ndarray],
    n_pca: int = 64,
    ridge: float = 5e-2,
    max_modes: int = 16,
) -> MultisetCCAResult:
    """Fit M >= 2 ridge-whitened symmetrized MAXVAR generalized CCA (Kettenring 1971).

    Reduces to classical 2-view Hotelling CCA as ``ridge -> 0`` and achieves exact swap
    invariance under ``(u_i, v_i) <-> (v_i, u_i)`` via canonical ``+0.0`` difference
    normalization and distinct retained singular values.

    Parameters
    ----------
    views_u, views_v:
        Sequences of M >= 2 paired representation matrices ``[(N, d_1), ..., (N, d_M)]``.
    n_pca:
        Maximum PCA subspace dimension retained per view prior to ridge whitening.
    ridge:
        Scale-consistent ridge regularization factor relative to each view's mean PCA eigenvalue.
    max_modes:
        Maximum number of shared canonical coordinates extracted from the MAXVAR SVD.
    """
    if len(views_u) != len(views_v) or len(views_u) < 2:
        raise ValueError(
            f"views_u and views_v must be equal-length sequences with M >= 2 views, "
            f"got {len(views_u)} and {len(views_v)}"
        )

    M = len(views_u)
    Us = [np.asarray(u, dtype=np.float64) for u in views_u]
    Vs = [np.asarray(v, dtype=np.float64) for v in views_v]
    n = Us[0].shape[0]
    for m in range(M):
        if Us[m].ndim != 2 or Vs[m].ndim != 2 or Us[m].shape != Vs[m].shape or Us[m].shape[0] != n:
            raise ValueError(
                f"Incompatible shape at view {m}: u={Us[m].shape}, v={Vs[m].shape}, expected n={n}"
            )

    # Commutative pair midpoints -> literal 0.00e+00 bitwise invariance under u <-> v swaps
    means = tuple((0.5 * (u + v)).mean(axis=0, keepdims=True) for u, v in zip(Us, Vs))

    # Canonically oriented symmetric difference clouds (A_sym = [+d_canon; -d_canon] has
    # identical second-moment spectrum A_sym^T A_sym / (2n) == d_canon^T d_canon / n)
    diffs = _canonicalize_multiset_pair_diffs(Us, Vs)

    W_list: list[np.ndarray] = []
    Z_list: list[np.ndarray] = []
    k_dims: list[int] = []
    for m in range(M):
        D = diffs[m]
        d_m = D.shape[1]
        k_m = min(int(n_pca), n, d_m)
        if n < d_m:
            # Fast exact Gram eigendecomposition (n x n) instead of wide (2n x d_m) SVD
            G = D @ D.T
            evals, evecs = _canonical_eigh(G)
            order = np.argsort(evals)[::-1][:k_m]
            ev_top = np.maximum(evals[order], 0.0)
            s_top = np.sqrt(ev_top)
            U_top = evecs[:, order]
            valid = s_top > 1e-12
            V_m = np.zeros((d_m, k_m), dtype=np.float64)
            if np.any(valid):
                V_m[:, valid] = (D.T @ U_top[:, valid]) / s_top[valid][None, :]
                V_m[:, valid], _ = _canonicalize_column_signs(V_m[:, valid])
            lam_m = ev_top / max(1, n)
        else:
            _, S_m, Vt_m = _canonical_svd(D, full_matrices=False)
            V_m, _ = _canonicalize_column_signs(Vt_m[:k_m].T)
            lam_m = (S_m[:k_m] ** 2) / max(1, n)
        reg_m = float(ridge) * max(float(np.mean(lam_m)), 1e-12)
        W_m = V_m / np.sqrt(lam_m + reg_m)[None, :]
        Z_m = D @ W_m
        W_list.append(W_m)
        Z_list.append(Z_m)
        k_dims.append(k_m)

    # Exact ridge-regularized MAXVAR via thin SVD of concatenated whitened matrix [Z_1, ..., Z_M]
    Z_cat = np.hstack(Z_list)
    _, s_cat, Vt_cat = _canonical_svd(Z_cat / math.sqrt(max(1, n)), full_matrices=False)

    k_keep = min(int(max_modes), len(s_cat), min(k_dims))
    maxvar_evals = (s_cat[:k_keep] ** 2).astype(np.float64)

    # Slice view-specific canonical projection blocks back into ambient spaces
    axes_list: list[np.ndarray] = []
    col_off = 0
    for m in range(M):
        k_m = k_dims[m]
        U_m = Vt_cat[:k_keep, col_off : col_off + k_m].T  # (k_m, k_keep)
        axes_list.append((W_list[m] @ U_m).copy())
        col_off += k_m

    # Standardize each canonical mode to unit per-model RMS on d_canon, align view signs to view 0,
    # and anchor overall mode sign deterministically on view 0's largest-magnitude loading.
    pairwise_corrs = np.zeros((k_keep, M, M), dtype=np.float64)
    mean_pw = np.zeros(k_keep, dtype=np.float64)

    for k in range(k_keep):
        projs: list[np.ndarray] = []
        for m in range(M):
            pm = diffs[m] @ axes_list[m][:, k]
            rms_m = float(np.sqrt(np.mean(pm * pm) + 1e-12))
            axes_list[m][:, k] /= rms_m
            projs.append(pm / rms_m)

        # Align views 1..M-1 positively with view 0 on the canonical difference cloud
        p0 = projs[0]
        n0 = max(float(np.linalg.norm(p0)), 1e-12)
        for m in range(1, M):
            nm = max(float(np.linalg.norm(projs[m])), 1e-12)
            r0m = float(np.dot(p0, projs[m]) / (n0 * nm))
            if r0m < 0.0:
                axes_list[m][:, k] = -axes_list[m][:, k]
                projs[m] = -projs[m]

        # Deterministic sign anchor on view 0's largest-magnitude coordinate loading (1e-9 tie rule)
        _, s_anchor = _canonicalize_column_signs(axes_list[0][:, k])
        if float(s_anchor[0]) < 0.0:
            for m in range(M):
                axes_list[m][:, k] = -axes_list[m][:, k]
                projs[m] = -projs[m]

        # Record exact pairwise canonical correlations across all M views
        off_vals: list[float] = []
        for i in range(M):
            pairwise_corrs[k, i, i] = 1.0
            ni = max(float(np.linalg.norm(projs[i])), 1e-12)
            for j in range(i + 1, M):
                nj = max(float(np.linalg.norm(projs[j])), 1e-12)
                rij = float(np.dot(projs[i], projs[j]) / (ni * nj))
                pairwise_corrs[k, i, j] = rij
                pairwise_corrs[k, j, i] = rij
                off_vals.append(rij)
        mean_pw[k] = float(np.mean(off_vals)) if off_vals else 0.0

    return MultisetCCAResult(
        axes=tuple(axes_list),
        means=means,
        maxvar_eigenvalues=maxvar_evals,
        pairwise_corrs=pairwise_corrs,
        mean_pairwise_corrs=mean_pw,
        n_views=M,
        n_modes=k_keep,
        n_pca_per_view=tuple(k_dims),
        ridge=float(ridge),
    )


# ---------------------------------------------------------------------------
# 2C. Exact Spherical & Unnormalized Lévy-Area Exterior Bivectors (2-Forms)
# ---------------------------------------------------------------------------


def levy_bivector_pairs(k: int) -> list[tuple[int, int]]:
    """Return canonical upper-triangular plane indices (a, b) with 0 <= a < b < k."""
    if k < 2:
        raise ValueError(f"Exterior bivectors require dimension k >= 2, got {k}")
    return [(a, b) for a in range(k) for b in range(a + 1, k)]


def levy_bivector_plane_names(axis_names: Sequence[str]) -> list[str]:
    """Return canonical plane names ``a^b`` matching ``compute_spherical_levy_bivectors`` columns."""
    k = len(axis_names)
    return [f"{axis_names[a]}^{axis_names[b]}" for a, b in levy_bivector_pairs(k)]


def compute_spherical_levy_bivectors(
    paths: Sequence[np.ndarray] | np.ndarray,
    *,
    normalize_unit_sphere: bool = True,
) -> np.ndarray:
    """Compute exact upper-triangular Lévy-area exterior 2-form Omega in R^{N x C(K, 2)}.

    For each trajectory ``Q_i`` of shape ``(T_i, K)``, optionally row-normalized onto the unit
    sphere ``S^{K-1}`` (leaving exact zero rows untouched), evaluates:

        Omega_{i,(a,b)} = (1 / (2 * max(T_i - 1, 1))) *
                          sum_{t=0}^{T_i - 2} (u_{t,a} u_{t+1,b} - u_{t,b} u_{t+1,a})

    for all ``0 <= a < b < K``. Satisfies collinear 1D annihilation (``Omega == 0``) and
    exact time-reversal antisymmetry (``Omega(U[::-1]) == -Omega(U)``) to ``< 1e-15``.
    """
    path_list = [np.asarray(p, dtype=np.float64) for p in paths]
    n = len(path_list)
    if n == 0:
        raise ValueError("paths must contain at least one trajectory")
    if path_list[0].ndim != 2:
        raise ValueError(f"Each trajectory must be 2D (T_i, K), got shape {path_list[0].shape}")
    k = int(path_list[0].shape[1])
    if k < 2:
        raise ValueError(f"Trajectory dimension K must be >= 2, got {k}")

    tri_i, tri_j = np.triu_indices(k, k=1)
    n_planes = len(tri_i)
    omega = np.zeros((n, n_planes), dtype=np.float64)

    for idx, q in enumerate(path_list):
        if q.ndim != 2 or q.shape[1] != k:
            raise ValueError(f"Trajectory {idx} has shape {q.shape}, expected (*, {k})")
        T = int(q.shape[0])
        if T < 2:
            continue
        if normalize_unit_sphere:
            norms = np.linalg.norm(q, axis=1, keepdims=True)
            u = np.where(norms > 1e-12, q / np.where(norms > 1e-12, norms, 1.0), 0.0)
        else:
            u = q
        u_curr = u[:-1]
        u_next = u[1:]
        cross = (u_curr[:, tri_i] * u_next[:, tri_j]) - (u_curr[:, tri_j] * u_next[:, tri_i])
        omega[idx] = 0.5 * np.sum(cross, axis=0) / float(max(T - 1, 1))

    return omega


# ---------------------------------------------------------------------------
# 3. Unsupervised O(b) Orthogonal Procrustes Block Alignment
# ---------------------------------------------------------------------------


@dataclass
class ProcrustesBlockAlignment:
    """Unsupervised O(b) Procrustes rotation & consensus PC1 orientation for P blocks."""

    Q_blocks: np.ndarray  # (P, b, b)
    mu_a: np.ndarray  # (1, P, b)
    mu_b: np.ndarray  # (1, P, b)
    rms_a: np.ndarray  # (P,)
    rms_b: np.ndarray  # (P,)
    W_pc1: np.ndarray  # (P, b)
    pc1_sign_b: np.ndarray  # (P,) in {+1, -1}
    subspace_cosines: np.ndarray  # (P,)
    pc1_corrs: np.ndarray  # (P,)
    block_dim: int

    def _normalize_3d(self, Z: np.ndarray) -> np.ndarray:
        Zf = np.asarray(Z, dtype=np.float64)
        if Zf.ndim == 2:
            return Zf[:, None, :]
        if Zf.ndim != 3:
            raise ValueError(f"Expected 2D (N, b) or 3D (N, P, b) block array, got {Zf.shape}")
        return Zf

    def transform_a(self, ZA: np.ndarray) -> dict[str, np.ndarray]:
        Z3 = self._normalize_3d(ZA)
        Zc = Z3 - self.mu_a
        Z_rot = np.einsum("npk,pkl->npl", Zc, self.Q_blocks) / self.rms_a[None, :, None]
        signed = np.einsum("npk,pk->np", Z_rot, self.W_pc1)
        energy = np.linalg.norm(Z_rot, axis=2)
        return {"aligned": Z_rot, "signed": signed, "energy": energy}

    def transform_b(self, ZB: np.ndarray) -> dict[str, np.ndarray]:
        Z3 = self._normalize_3d(ZB)
        Z_norm = (Z3 - self.mu_b) / self.rms_b[None, :, None]
        signed = np.einsum("npk,pk->np", Z_norm, self.W_pc1) * self.pc1_sign_b[None, :]
        energy = np.linalg.norm(Z_norm, axis=2)
        return {"aligned": Z_norm, "signed": signed, "energy": energy}


def align_procrustes_blocks(
    ZA_train: np.ndarray,
    ZB_train: np.ndarray,
) -> ProcrustesBlockAlignment:
    """Solve exact unsupervised ``O(b)`` Orthogonal Procrustes alignment across ``P`` blocks.

    Accepts either 3D tensors ``(N, P, b)`` or single-block 2D arrays ``(N, b)``.
    For each block ``p``, finds ``Q_p = argmin_{Q in O(b)} ||Z_{A,p} Q - Z_{B,p}||_F``,
    normalizes per-block RMS scale, and extracts the consensus principal axis ``w_p`` in ``S^{b-1}``.
    """
    A3 = np.asarray(ZA_train, dtype=np.float64)
    B3 = np.asarray(ZB_train, dtype=np.float64)
    if A3.ndim == 2:
        A3 = A3[:, None, :]
    if B3.ndim == 2:
        B3 = B3[:, None, :]
    if A3.shape != B3.shape or A3.ndim != 3:
        raise ValueError(f"ZA_train and ZB_train must share shape (N, P, b), got {A3.shape} vs {B3.shape}")

    n, P, b = A3.shape
    mu_a = A3.mean(axis=0, keepdims=True)
    mu_b = B3.mean(axis=0, keepdims=True)
    Ac = A3 - mu_a
    Bc = B3 - mu_b

    Q_blocks = np.zeros((P, b, b), dtype=np.float64)
    subspace_cosines = np.zeros(P, dtype=np.float64)
    A_rot = np.zeros_like(Ac)
    for p in range(P):
        M = Ac[:, p, :].T @ Bc[:, p, :]
        U, _, Vt = _canonical_svd(M, full_matrices=False)
        Q = U @ Vt
        Q_blocks[p] = Q
        Ap_rot = Ac[:, p, :] @ Q
        A_rot[:, p, :] = Ap_rot
        denom = float(np.linalg.norm(Ap_rot) * np.linalg.norm(Bc[:, p, :]))
        subspace_cosines[p] = float(np.sum(Ap_rot * Bc[:, p, :]) / max(denom, 1e-12))

    rms_a = np.sqrt(np.mean(np.sum(A_rot * A_rot, axis=2), axis=0) + 1e-12)
    rms_b = np.sqrt(np.mean(np.sum(Bc * Bc, axis=2), axis=0) + 1e-12)
    An = A_rot / rms_a[None, :, None]
    Bn = Bc / rms_b[None, :, None]

    W_pc1 = np.zeros((P, b), dtype=np.float64)
    pc1_sign_b = np.ones(P, dtype=np.float64)
    pc1_corrs = np.zeros(P, dtype=np.float64)
    for p in range(P):
        Z_cons = 0.5 * (An[:, p, :] + Bn[:, p, :])
        cov = (Z_cons.T @ Z_cons) / max(1, n)
        _, eigvecs = _canonical_eigh(cov)
        w = eigvecs[:, -1]
        sa = An[:, p, :] @ w
        sb = Bn[:, p, :] @ w
        r = float(np.corrcoef(sa, sb)[0, 1]) if (np.std(sa) > 1e-12 and np.std(sb) > 1e-12) else 0.0
        if r < 0.0:
            pc1_sign_b[p] = -1.0
            r = -r
        W_pc1[p] = w
        pc1_corrs[p] = r

    return ProcrustesBlockAlignment(
        Q_blocks=Q_blocks,
        mu_a=mu_a,
        mu_b=mu_b,
        rms_a=rms_a,
        rms_b=rms_b,
        W_pc1=W_pc1,
        pc1_sign_b=pc1_sign_b,
        subspace_cosines=subspace_cosines,
        pc1_corrs=pc1_corrs,
        block_dim=b,
    )


# ---------------------------------------------------------------------------
# 4. Sparse Antisymmetric White-Box Law & PlatonicTransferEngine
# ---------------------------------------------------------------------------


@dataclass
class SparseAntisymmetricLaw:
    """Compact (<= 12 weights) zero-intercept antisymmetric scoring law ``s(A) - s(B)``."""

    feature_names: list[str]
    feature_indices: list[int]
    weights: np.ndarray
    bootstrap_stability: np.ndarray
    C: float
    cv_win_rate: float
    source: str = "consensus"

    @property
    def n_weights(self) -> int:
        return int(len(self.weights))

    def score_items(self, Z: np.ndarray) -> np.ndarray:
        """Compute individual item score ``s(x)`` from Platonic coordinates ``Z``."""
        Zf = np.asarray(Z, dtype=np.float64)
        return Zf[:, self.feature_indices] @ self.weights

    def score_pairs(self, Z_u: np.ndarray, Z_v: np.ndarray) -> np.ndarray:
        """Compute exact antisymmetric pairwise margin ``s(u) - s(v)``."""
        return self.score_items(Z_u) - self.score_items(Z_v)

    def formula_string(self) -> str:
        parts = [f"{w:+.4f}*{name}" for name, w in zip(self.feature_names, self.weights)]
        return "s(x) = " + " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "n_weights": self.n_weights,
            "C": float(self.C),
            "cv_win_rate": round(float(self.cv_win_rate), 4),
            "formula": self.formula_string(),
            "terms": [
                {
                    "feature": name,
                    "index": int(idx),
                    "weight": round(float(w), 6),
                    "bootstrap_stability": round(float(st), 4),
                }
                for name, idx, w, st in zip(
                    self.feature_names, self.feature_indices, self.weights, self.bootstrap_stability
                )
            ],
        }


def _evaluate_pair_margins(
    margins: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate paired margins ``s(win) - s(lose)`` with exact antisymmetry & statistical CIs."""
    m = np.asarray(margins, dtype=np.float64)
    n = len(m)
    wins = float(np.sum(m > 0.0) + 0.5 * np.sum(m == 0.0))
    wr = wins / max(1, n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_m = m[idx]
    boot_wr = (np.sum(boot_m > 0.0, axis=1) + 0.5 * np.sum(boot_m == 0.0, axis=1)) / max(1, n)
    ci_lo, ci_hi = float(np.quantile(boot_wr, 0.025)), float(np.quantile(boot_wr, 0.975))

    nz = m[m != 0.0]
    p_w = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else 1.0
    n_pos = int(np.sum(m > 0.0))
    n_nz = int(np.sum(m != 0.0))
    p_b = float(binomtest(n_pos, max(1, n_nz), p=0.5, alternative="greater").pvalue) if n_nz > 0 else 1.0

    return {
        "n_pairs": int(n),
        "paired_win_rate": round(wr, 4),
        "win_rate_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "p_wilcoxon": p_w,
        "p_binom": p_b,
        "abs_dev_from_50": round(abs(wr - 0.5), 4),
    }


@dataclass
class PlatonicTransferEngine:
    """Unified unsupervised Platonic alignment + zero-shot cross-architecture transfer engine.

    Typical 15-line workflow::

        engine = PlatonicTransferEngine(n_pca=32, max_cca_modes=16, max_weights=10)
        engine.fit_unsupervised(XA_u, XA_v, XB_u, XB_v, C_A_u=CA_u, C_A_v=CA_v, C_B_u=CB_u, C_B_v=CB_v)
        law_A = engine.fit_sparse_antisymmetric_law(XA_win, XA_lose, source="A")
        law_B = engine.fit_sparse_antisymmetric_law(XB_win, XB_lose, source="B")
        report = engine.evaluate_zero_shot_transfer(XA_te_u, XA_te_v, XB_te_u, XB_te_v, law_A=law_A, law_B=law_B)
    """

    n_pca: int = 64
    cca_ridge: float = 5e-2
    max_cca_modes: int = 24
    min_r_ab: float = 0.0
    leace_tol: float = 1e-5
    max_weights: int = 12
    max_corr: float = 0.50
    n_boot: int = 200
    c_grid: tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
    seed: int = 42

    # Fitted state (strictly unsupervised)
    leace_A: LEACEResult | None = field(default=None, init=False, repr=False)
    leace_B: LEACEResult | None = field(default=None, init=False, repr=False)
    cca: SymmetrizedCCAResult | None = field(default=None, init=False, repr=False)
    procrustes: ProcrustesBlockAlignment | None = field(default=None, init=False, repr=False)
    feature_names: list[str] = field(default_factory=list, init=False)
    kept_indices: list[int] = field(default_factory=list, init=False)
    r_ab_train: np.ndarray = field(default_factory=lambda: np.zeros(0), init=False, repr=False)
    mu_z_A: np.ndarray = field(default_factory=lambda: np.zeros(0), init=False, repr=False)
    sd_z_A: np.ndarray = field(default_factory=lambda: np.ones(0), init=False, repr=False)
    mu_z_B: np.ndarray = field(default_factory=lambda: np.zeros(0), init=False, repr=False)
    sd_z_B: np.ndarray = field(default_factory=lambda: np.ones(0), init=False, repr=False)
    is_fitted: bool = field(default=False, init=False)

    def fit_unsupervised(
        self,
        XA_u: np.ndarray,
        XA_v: np.ndarray,
        XB_u: np.ndarray,
        XB_v: np.ndarray,
        *,
        C_A_u: np.ndarray | None = None,
        C_A_v: np.ndarray | None = None,
        C_B_u: np.ndarray | None = None,
        C_B_v: np.ndarray | None = None,
        ZA_u: np.ndarray | None = None,
        ZA_v: np.ndarray | None = None,
        ZB_u: np.ndarray | None = None,
        ZB_v: np.ndarray | None = None,
    ) -> "PlatonicTransferEngine":
        """Fit orthogonal cross-covariance erasure, symmetrized CCA, Procrustes blocks, and scalers.

        Strictly unsupervised: uses ZERO outcome labels. Canonical pair ordering prior to
        stacking keeps nuisance erasure, CCA projections, and Procrustes blocks invariant
        to swapping ``(u_i, v_i)`` on any subset of pairs.
        """
        Au = np.asarray(XA_u, dtype=np.float64)
        Av = np.asarray(XA_v, dtype=np.float64)
        Bu = np.asarray(XB_u, dtype=np.float64)
        Bv = np.asarray(XB_v, dtype=np.float64)

        # Deterministic per-pair swap mask across all paired inputs (activations + optional
        # confounds + optional block tensors) so stacked matrices [first; second] have
        # identical row order and IEEE-754 +0.0 bits even when activation pairs tie.
        n_rows = Au.shape[0]
        CA_u_f: np.ndarray | None = None
        CA_v_f: np.ndarray | None = None
        if C_A_u is not None and C_A_v is not None:
            CA_u_f = np.asarray(C_A_u, dtype=np.float64)
            CA_v_f = np.asarray(C_A_v, dtype=np.float64)
            if CA_u_f.ndim == 1:
                CA_u_f = CA_u_f[:, None]
                CA_v_f = CA_v_f[:, None]

        CB_u_f: np.ndarray | None = None
        CB_v_f: np.ndarray | None = None
        if C_B_u is not None and C_B_v is not None:
            CB_u_f = np.asarray(C_B_u, dtype=np.float64)
            CB_v_f = np.asarray(C_B_v, dtype=np.float64)
            if CB_u_f.ndim == 1:
                CB_u_f = CB_u_f[:, None]
                CB_v_f = CB_v_f[:, None]

        ZA_u_f: np.ndarray | None = None
        ZA_v_f: np.ndarray | None = None
        ZB_u_f: np.ndarray | None = None
        ZB_v_f: np.ndarray | None = None
        if ZA_u is not None and ZA_v is not None and ZB_u is not None and ZB_v is not None:
            ZA_u_f = np.asarray(ZA_u, dtype=np.float64)
            ZA_v_f = np.asarray(ZA_v, dtype=np.float64)
            ZB_u_f = np.asarray(ZB_u, dtype=np.float64)
            ZB_v_f = np.asarray(ZB_v, dtype=np.float64)

        diff_seq: list[np.ndarray] = [Au - Av, Bu - Bv]
        if CA_u_f is not None and CA_v_f is not None:
            diff_seq.append(CA_u_f - CA_v_f)
        if CB_u_f is not None and CB_v_f is not None:
            diff_seq.append(CB_u_f - CB_v_f)
        if ZA_u_f is not None and ZA_v_f is not None and ZB_u_f is not None and ZB_v_f is not None:
            diff_seq.append((ZA_u_f - ZA_v_f).reshape(n_rows, -1))
            diff_seq.append((ZB_u_f - ZB_v_f).reshape(n_rows, -1))

        swap_mask = np.zeros(n_rows, dtype=bool)
        for i in range(n_rows):
            for d_mat in diff_seq:
                nz = np.flatnonzero(d_mat[i] != 0.0)
                if nz.size > 0:
                    swap_mask[i] = bool(d_mat[i, nz[0]] < 0.0)
                    break

        def _canon_stack(U_arr: np.ndarray, V_arr: np.ndarray) -> np.ndarray:
            sel = swap_mask.reshape((n_rows,) + (1,) * (U_arr.ndim - 1))
            first = np.where(sel, V_arr, U_arr)
            second = np.where(sel, U_arr, V_arr)
            stacked = np.concatenate([first, second], axis=0)
            return np.where(stacked == 0.0, 0.0, stacked)

        # 1. Optional orthogonal cross-covariance erasure (fitted on canonically ordered stack)
        if CA_u_f is not None and CA_v_f is not None:
            XA_stack = _canon_stack(Au, Av)
            CA_stack = _canon_stack(CA_u_f, CA_v_f)
            self.leace_A = leace_erase(XA_stack, CA_stack, tol=self.leace_tol)
            Au = self.leace_A.transform(Au)
            Av = self.leace_A.transform(Av)
        else:
            self.leace_A = None

        if CB_u_f is not None and CB_v_f is not None:
            XB_stack = _canon_stack(Bu, Bv)
            CB_stack = _canon_stack(CB_u_f, CB_v_f)
            self.leace_B = leace_erase(XB_stack, CB_stack, tol=self.leace_tol)
            Bu = self.leace_B.transform(Bu)
            Bv = self.leace_B.transform(Bv)
        else:
            self.leace_B = None

        # 2. Label-blind symmetrized within-group CCA
        self.cca = fit_symmetrized_group_cca(
            Au, Av, Bu, Bv, n_pca=self.n_pca, ridge=self.cca_ridge, max_modes=self.max_cca_modes
        )

        # 3. Optional O(b) Procrustes alignment on block-sparse subspaces
        if ZA_u_f is not None and ZA_v_f is not None and ZB_u_f is not None and ZB_v_f is not None:
            ZA_stack = _canon_stack(ZA_u_f, ZA_v_f)
            ZB_stack = _canon_stack(ZB_u_f, ZB_v_f)
            self.procrustes = align_procrustes_blocks(ZA_stack, ZB_stack)
        else:
            self.procrustes = None

        # 4. Build raw unsupervised coordinates & symmetric per-model z-scalers
        raw_Au, raw_names = self._raw_coords("A", Au, ZA_u, already_erased=True)
        raw_Av, _ = self._raw_coords("A", Av, ZA_v, already_erased=True)
        raw_Bu, _ = self._raw_coords("B", Bu, ZB_u, already_erased=True)
        raw_Bv, _ = self._raw_coords("B", Bv, ZB_v, already_erased=True)

        # Symmetric mean & variance across {u, v} (exact swap invariance)
        mu_a = (0.5 * (raw_Au + raw_Av)).mean(axis=0, keepdims=True)
        mu_b = (0.5 * (raw_Bu + raw_Bv)).mean(axis=0, keepdims=True)
        var_a = (0.5 * ((raw_Au - mu_a) ** 2 + (raw_Av - mu_a) ** 2)).mean(axis=0, keepdims=True)
        var_b = (0.5 * ((raw_Bu - mu_b) ** 2 + (raw_Bv - mu_b) ** 2)).mean(axis=0, keepdims=True)
        sd_a = np.sqrt(np.clip(var_a, 1e-12, None))
        sd_b = np.sqrt(np.clip(var_b, 1e-12, None))

        # Cross-model unlabeled within-pair correlation per coordinate
        dA = (raw_Au - raw_Av) / sd_a
        dB = (raw_Bu - raw_Bv) / sd_b
        r_ab = np.zeros(len(raw_names), dtype=np.float64)
        for j in range(len(raw_names)):
            na = float(np.linalg.norm(dA[:, j]))
            nb = float(np.linalg.norm(dB[:, j]))
            r_ab[j] = float(np.dot(dA[:, j], dB[:, j]) / max(na * nb, 1e-12))

        kept = [j for j, r in enumerate(r_ab) if r >= self.min_r_ab]
        if not kept:
            kept = list(range(len(raw_names)))

        self.kept_indices = kept
        self.feature_names = [raw_names[j] for j in kept]
        self.r_ab_train = r_ab[kept]
        self.mu_z_A = mu_a[:, kept]
        self.sd_z_A = sd_a[:, kept]
        self.mu_z_B = mu_b[:, kept]
        self.sd_z_B = sd_b[:, kept]
        self.is_fitted = True
        return self

    def _raw_coords(
        self,
        model: str,
        X: np.ndarray,
        Z_blocks: np.ndarray | None = None,
        *,
        already_erased: bool = False,
    ) -> tuple[np.ndarray, list[str]]:
        assert self.cca is not None, "Call fit_unsupervised() before transforming."
        Xf = np.asarray(X, dtype=np.float64)
        if not already_erased:
            if model == "A" and self.leace_A is not None:
                Xf = self.leace_A.transform(Xf)
            elif model == "B" and self.leace_B is not None:
                Xf = self.leace_B.transform(Xf)

        parts: list[np.ndarray] = []
        names: list[str] = []
        z_cca = self.cca.transform_a(Xf) if model == "A" else self.cca.transform_b(Xf)
        parts.append(z_cca)
        names.extend([f"cca_{k + 1:02d}" for k in range(z_cca.shape[1])])

        if self.procrustes is not None and Z_blocks is not None:
            blk = (
                self.procrustes.transform_a(Z_blocks)
                if model == "A"
                else self.procrustes.transform_b(Z_blocks)
            )
            parts.append(blk["signed"])
            parts.append(blk["energy"])
            P = blk["signed"].shape[1]
            names.extend([f"blk_{p + 1:03d}_s" for p in range(P)])
            names.extend([f"blk_{p + 1:03d}_r" for p in range(P)])

        return np.hstack(parts), names

    def transform_model(
        self,
        model: str,
        X: np.ndarray,
        Z_blocks: np.ndarray | None = None,
    ) -> np.ndarray:
        """Project raw embeddings from Model ``'A'`` or ``'B'`` into standardized Platonic coordinates."""
        if not self.is_fitted:
            raise RuntimeError("PlatonicTransferEngine must be fitted via fit_unsupervised() first.")
        if model not in ("A", "B"):
            raise ValueError(f"model must be 'A' or 'B', got {model!r}")
        raw, _ = self._raw_coords(model, X, Z_blocks, already_erased=False)
        raw_kept = raw[:, self.kept_indices]
        if model == "A":
            return (raw_kept - self.mu_z_A) / self.sd_z_A
        return (raw_kept - self.mu_z_B) / self.sd_z_B

    def fit_sparse_antisymmetric_law(
        self,
        XA_win: np.ndarray | None = None,
        XA_lose: np.ndarray | None = None,
        XB_win: np.ndarray | None = None,
        XB_lose: np.ndarray | None = None,
        *,
        source: str = "consensus",
        ZA_win: np.ndarray | None = None,
        ZA_lose: np.ndarray | None = None,
        ZB_win: np.ndarray | None = None,
        ZB_lose: np.ndarray | None = None,
        groups: Sequence[Any] | None = None,
        max_weights: int | None = None,
    ) -> SparseAntisymmetricLaw:
        """Fit a bootstrap-stable, exact-antisymmetric sparse law (``<= max_weights`` terms).

        Parameters
        ----------
        source:
            ``'A'`` (fit 100% on Model A), ``'B'`` (fit 100% on Model B), or
            ``'consensus'`` (fit on averaged ``0.5 * (Z_A + Z_B)`` Platonic coordinates).
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit_unsupervised() before fit_sparse_antisymmetric_law().")

        if source == "A":
            if XA_win is None or XA_lose is None:
                raise ValueError("source='A' requires XA_win and XA_lose")
            Z_w = self.transform_model("A", XA_win, ZA_win)
            Z_l = self.transform_model("A", XA_lose, ZA_lose)
        elif source == "B":
            if XB_win is None or XB_lose is None:
                raise ValueError("source='B' requires XB_win and XB_lose")
            Z_w = self.transform_model("B", XB_win, ZB_win)
            Z_l = self.transform_model("B", XB_lose, ZB_lose)
        elif source == "consensus":
            if XA_win is None or XA_lose is None or XB_win is None or XB_lose is None:
                raise ValueError("source='consensus' requires XA_win, XA_lose, XB_win, XB_lose")
            Z_w = 0.5 * (self.transform_model("A", XA_win, ZA_win) + self.transform_model("B", XB_win, ZB_win))
            Z_l = 0.5 * (self.transform_model("A", XA_lose, ZA_lose) + self.transform_model("B", XB_lose, ZB_lose))
        else:
            raise ValueError(f"source must be 'A', 'B', or 'consensus', got {source!r}")

        D = Z_w - Z_l
        n_pairs, M = D.shape
        max_k = min(int(max_weights or self.max_weights), M)
        rng = np.random.default_rng(self.seed)

        # 1. Group-aware bootstrap sign-stability ranking
        if groups is None:
            g_arr = np.arange(n_pairs)
        else:
            g_arr = np.asarray(groups)
        uniq_g = np.unique(g_arr)
        t_boot = np.zeros((self.n_boot, M), dtype=np.float64)
        if len(uniq_g) == n_pairs:
            for b in range(self.n_boot):
                idx = rng.integers(0, n_pairs, size=n_pairs)
                Db = D[idx]
                sb = np.clip(Db.std(axis=0, ddof=1), 1e-8, None)
                t_boot[b] = Db.mean(axis=0) / (sb / math.sqrt(n_pairs))
        else:
            g_rows = [np.where(g_arr == g)[0] for g in uniq_g]
            for b in range(self.n_boot):
                chosen = rng.integers(0, len(g_rows), size=len(g_rows))
                idx = np.concatenate([g_rows[c] for c in chosen])
                Db = D[idx]
                sb = np.clip(Db.std(axis=0, ddof=1), 1e-8, None)
                t_boot[b] = Db.mean(axis=0) / (sb / math.sqrt(len(idx)))

        mean_t = t_boot.mean(axis=0)
        sign_stab = np.maximum(np.mean(t_boot > 0.0, axis=0), np.mean(t_boot < 0.0, axis=0))
        rank_score = np.abs(mean_t) * (sign_stab ** 2)
        order = np.argsort(-rank_score)

        # 2. Correlation redundancy pruning (|r| <= max_corr)
        selected_pool: list[int] = []
        for j in order:
            j_int = int(j)
            if not selected_pool:
                selected_pool.append(j_int)
            else:
                ok = True
                for s in selected_pool:
                    r = float(np.corrcoef(D[:, j_int], D[:, s])[0, 1]) if (np.std(D[:, j_int]) > 1e-12 and np.std(D[:, s]) > 1e-12) else 0.0
                    if abs(r) > self.max_corr:
                        ok = False
                        break
                if ok:
                    selected_pool.append(j_int)
            if len(selected_pool) >= max_k:
                break

        # 3. Group-KFold CV over cardinality k and L2 shrinkage C (exact antisymmetry via fit_intercept=False on [D, -D])
        n_splits = min(5, len(uniq_g))
        gkf = GroupKFold(n_splits=max(2, n_splits))
        splits = list(gkf.split(D, groups=g_arr))

        k_candidates = sorted(set([min(k, len(selected_pool)) for k in (4, 6, 8, 10, max_k) if k >= 1]))
        best_score = -1.0
        best_cfg = (len(selected_pool), self.c_grid[0])
        for k_try in k_candidates:
            cols = selected_pool[:k_try]
            Dk = D[:, cols]
            for c_val in self.c_grid:
                oof_wins = 0.0
                oof_n = 0
                for tr_i, va_i in splits:
                    X_tr_sym = np.vstack([Dk[tr_i], -Dk[tr_i]])
                    y_tr_sym = np.concatenate([np.ones(len(tr_i)), np.zeros(len(tr_i))])
                    clf = LogisticRegression(C=float(c_val), fit_intercept=False, max_iter=1000)
                    clf.fit(X_tr_sym, y_tr_sym)
                    w = clf.coef_.ravel()
                    m_va = Dk[va_i] @ w
                    oof_wins += float(np.sum(m_va > 0.0) + 0.5 * np.sum(m_va == 0.0))
                    oof_n += len(va_i)
                cv_wr = oof_wins / max(1, oof_n)
                # Slight parsimony preference on ties
                if cv_wr > best_score + 1e-6 or (abs(cv_wr - best_score) <= 1e-6 and k_try < best_cfg[0]):
                    best_score = cv_wr
                    best_cfg = (k_try, float(c_val))

        k_best, c_best = best_cfg
        final_cols = selected_pool[:k_best]
        Df = D[:, final_cols]
        X_all_sym = np.vstack([Df, -Df])
        y_all_sym = np.concatenate([np.ones(n_pairs), np.zeros(n_pairs)])
        clf = LogisticRegression(C=c_best, fit_intercept=False, max_iter=1000)
        clf.fit(X_all_sym, y_all_sym)
        w_final = clf.coef_.ravel().astype(np.float64)

        return SparseAntisymmetricLaw(
            feature_names=[self.feature_names[j] for j in final_cols],
            feature_indices=final_cols,
            weights=w_final,
            bootstrap_stability=sign_stab[final_cols],
            C=c_best,
            cv_win_rate=best_score,
            source=source,
        )

    def score_pairs(
        self,
        law: SparseAntisymmetricLaw,
        X_u: np.ndarray,
        X_v: np.ndarray,
        *,
        model: str = "A",
        Z_u_blocks: np.ndarray | None = None,
        Z_v_blocks: np.ndarray | None = None,
    ) -> np.ndarray:
        """Score raw pairs ``(X_u, X_v)`` from ``model`` using a locked ``SparseAntisymmetricLaw``."""
        Zu = self.transform_model(model, X_u, Z_u_blocks)
        Zv = self.transform_model(model, X_v, Z_v_blocks)
        return law.score_pairs(Zu, Zv)

    def evaluate_zero_shot_transfer(
        self,
        XA_win: np.ndarray,
        XA_lose: np.ndarray,
        XB_win: np.ndarray,
        XB_lose: np.ndarray,
        *,
        law_A: SparseAntisymmetricLaw | None = None,
        law_B: SparseAntisymmetricLaw | None = None,
        law_consensus: SparseAntisymmetricLaw | None = None,
        ZA_win: np.ndarray | None = None,
        ZA_lose: np.ndarray | None = None,
        ZB_win: np.ndarray | None = None,
        ZB_lose: np.ndarray | None = None,
        n_boot: int = 1000,
    ) -> dict[str, Any]:
        """Evaluate within-architecture and zero-shot cross-architecture law transfer."""
        Za_w = self.transform_model("A", XA_win, ZA_win)
        Za_l = self.transform_model("A", XA_lose, ZA_lose)
        Zb_w = self.transform_model("B", XB_win, ZB_win)
        Zb_l = self.transform_model("B", XB_lose, ZB_lose)
        Zc_w = 0.5 * (Za_w + Zb_w)
        Zc_l = 0.5 * (Za_l + Zb_l)

        out: dict[str, Any] = {}
        if law_A is not None:
            m_aa = law_A.score_pairs(Za_w, Za_l)
            m_ab = law_A.score_pairs(Zb_w, Zb_l)
            m_ab_rev = law_A.score_pairs(Zb_l, Zb_w)
            out["A_to_A"] = _evaluate_pair_margins(m_aa, n_boot=n_boot, seed=self.seed)
            out["A_to_B_zero_shot"] = _evaluate_pair_margins(m_ab, n_boot=n_boot, seed=self.seed)
            out["A_to_B_zero_shot"]["max_antisym_error"] = float(np.max(np.abs(m_ab + m_ab_rev)))
        if law_B is not None:
            m_bb = law_B.score_pairs(Zb_w, Zb_l)
            m_ba = law_B.score_pairs(Za_w, Za_l)
            m_ba_rev = law_B.score_pairs(Za_l, Za_w)
            out["B_to_B"] = _evaluate_pair_margins(m_bb, n_boot=n_boot, seed=self.seed)
            out["B_to_A_zero_shot"] = _evaluate_pair_margins(m_ba, n_boot=n_boot, seed=self.seed)
            out["B_to_A_zero_shot"]["max_antisym_error"] = float(np.max(np.abs(m_ba + m_ba_rev)))
        if law_consensus is not None:
            m_cc = law_consensus.score_pairs(Zc_w, Zc_l)
            m_cc_rev = law_consensus.score_pairs(Zc_l, Zc_w)
            out["consensus"] = _evaluate_pair_margins(m_cc, n_boot=n_boot, seed=self.seed)
            out["consensus"]["max_antisym_error"] = float(np.max(np.abs(m_cc + m_cc_rev)))
        return out


__all__ = [
    "LEACEResult",
    "leace_erase",
    "SymmetrizedCCAResult",
    "fit_symmetrized_group_cca",
    "MultisetCCAResult",
    "fit_multiset_symmetrized_cca",
    "levy_bivector_pairs",
    "levy_bivector_plane_names",
    "compute_spherical_levy_bivectors",
    "ProcrustesBlockAlignment",
    "align_procrustes_blocks",
    "SparseAntisymmetricLaw",
    "PlatonicTransferEngine",
]
