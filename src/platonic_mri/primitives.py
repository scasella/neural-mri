"""Core zero-PyTorch mathematical primitives for Platonic alignment and exterior geometry.

Re-exports and extends the exact NumPy / SciPy / scikit-learn primitives validated across
Neural MRI v1--v6 with ZERO PyTorch or Hugging Face imports:
  - ``leace_erase``, ``LEACEResult``: orthogonal cross-covariance subspace projection
    ``X_clean = X - (X Q) Q^T`` (zeroes empirical cross-covariance via a symmetric
    orthogonal projector without ``Sigma_{XX}^{-1/2}`` oblique rescaling).
  - ``fit_symmetrized_group_cca``, ``SymmetrizedCCAResult``: 2-view ridge-whitened
    cross-covariance SVD (reduces to classical Hotelling CCA on the retained PCA subspaces
    as ``ridge -> 0``).
  - ``fit_multiset_symmetrized_cca``, ``MultisetSymmetrizedCCAResult`` (alias ``MultisetCCAResult``):
    ``M``-view concatenated ridge-whitened MAXVAR generalized CCA (Kettenring 1971),
    reducing to classical Hotelling 2-view CCA on the retained PCA subspaces as ``ridge -> 0``
    with swap invariance under canonical ``+0.0`` handling and distinct singular values.
  - ``align_procrustes_blocks``, ``ProcrustesBlockAlignment``
  - ``compute_spherical_levy_bivectors``, ``compute_brownian_spherical_bivector``,
    ``levy_bivector_pairs``, ``levy_bivector_plane_names``
  - ``SparseAntisymmetricLaw``, ``PlatonicTransferEngine``
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from neural_mri.platonic_engine import (
    LEACEResult,
    MultisetCCAResult,
    PlatonicTransferEngine,
    ProcrustesBlockAlignment,
    SparseAntisymmetricLaw,
    SymmetrizedCCAResult,
    align_procrustes_blocks,
    compute_spherical_levy_bivectors,
    fit_multiset_symmetrized_cca,
    fit_symmetrized_group_cca,
    leace_erase,
    levy_bivector_pairs,
    levy_bivector_plane_names,
)

# Canonical public alias matching the v6.0 SDK specification
MultisetSymmetrizedCCAResult = MultisetCCAResult


def compute_brownian_spherical_bivector(
    paths: np.ndarray | Sequence[np.ndarray],
    *,
    normalize_unit_sphere: bool = True,
) -> np.ndarray:
    """Gate #5 second-moment (RMS) stabilized Brownian spherical exterior bivector.

    Evaluates:

        Omega_brownian(Q) = (1 / (2 * sqrt(max(m - 1, 1)))) *
                            sum_{t=0}^{m-2} (u_t ^ u_{t+1})

    Whereas raw all-pairs wedges have deterministic upper bound ``O(m^2)`` (and RMS
    ``Theta(m)`` under centered i.i.d. draws on ``S^{K-1}``) and raw adjacent wedges grow in
    RMS as ``Theta(sqrt(m - 1))``, naive ``1 / (m - 1)`` per-step averaging decays in RMS as
    ``Theta(1 / sqrt(m - 1))``. Scaling by ``1 / sqrt(m - 1)`` stabilizes second-moment
    (RMS) variance at ``Theta(1)`` across variable step counts ``m``.

    Parameters
    ----------
    paths:
        Either a single 2D trajectory array of shape ``(m, K)`` (returns shape ``(C(K, 2),)``)
        or a 3D array / sequence of 2D trajectory arrays ``[(m_i, K), ...]`` (returns shape
        ``(N, C(K, 2))``).
    normalize_unit_sphere:
        If ``True`` (default), row-normalize nonzero trajectory states onto ``S^{K-1}``.
    """
    if isinstance(paths, np.ndarray) and paths.ndim == 2:
        q = np.asarray(paths, dtype=np.float64)
        m = int(q.shape[0])
        om_step = compute_spherical_levy_bivectors(
            [q], normalize_unit_sphere=normalize_unit_sphere
        )[0]
        return om_step * math.sqrt(max(1.0, float(m - 1)))

    path_list = [np.asarray(p, dtype=np.float64) for p in paths]
    if not path_list:
        raise ValueError("paths must contain at least one trajectory")
    om_steps = compute_spherical_levy_bivectors(
        path_list, normalize_unit_sphere=normalize_unit_sphere
    )
    scales = np.array(
        [math.sqrt(max(1.0, float(int(p.shape[0]) - 1))) for p in path_list],
        dtype=np.float64,
    )
    return om_steps * scales[:, None]


__all__ = [
    "LEACEResult",
    "leace_erase",
    "SymmetrizedCCAResult",
    "fit_symmetrized_group_cca",
    "MultisetCCAResult",
    "MultisetSymmetrizedCCAResult",
    "fit_multiset_symmetrized_cca",
    "ProcrustesBlockAlignment",
    "align_procrustes_blocks",
    "levy_bivector_pairs",
    "levy_bivector_plane_names",
    "compute_spherical_levy_bivectors",
    "compute_brownian_spherical_bivector",
    "SparseAntisymmetricLaw",
    "PlatonicTransferEngine",
]
