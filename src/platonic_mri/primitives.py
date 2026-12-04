"""Core zero-PyTorch mathematical primitives for Platonic alignment and exterior geometry.

Re-exports and extends the exact NumPy / SciPy / scikit-learn primitives validated across
Neural MRI v1--v6 with ZERO PyTorch or Hugging Face imports:
  - ``leace_erase``, ``LEACEResult``
  - ``fit_symmetrized_group_cca``, ``SymmetrizedCCAResult``
  - ``fit_multiset_symmetrized_cca``, ``MultisetSymmetrizedCCAResult`` (alias ``MultisetCCAResult``)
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
    """Gate #5 variance-stabilized Brownian spherical exterior bivector (O(1) in step count m).

    Evaluates:

        Omega_brownian(Q) = (1 / (2 * sqrt(max(m - 1, 1)))) *
                            sum_{t=0}^{m-2} (u_t ^ u_{t+1})

    Whereas raw all-pairs wedges scale as ``O(m^2)`` and raw adjacent wedges scale diffusively
    as ``O(sqrt(m - 1))``, naive ``1 / (m - 1)`` per-step averaging over-divides diffusive paths
    as ``O(1 / sqrt(m - 1))``. Scaling by ``1 / sqrt(m - 1)`` stabilizes diffusive variance
    across variable step counts ``m``.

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
