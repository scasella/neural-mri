"""platonic_mri: Standalone Zero-PyTorch Platonic Geometry & 5-Gate Falsification Toolkit.

Installable with pure NumPy / SciPy / scikit-learn (zero PyTorch, zero Hugging Face):

    >>> import platonic_mri
    >>> from platonic_mri import gates
    >>> res = platonic_mri.leace_erase(X_train, C_train)
    >>> g5 = gates.audit_gate5_brownian_bivector_scaling(paths)
"""

from __future__ import annotations

from platonic_mri import gates, hyperdim
from platonic_mri.hyperdim import (
    BilinearAssociatorResult,
    BooleanCubeMobiusResult,
    ExteriorWedgeHierarchyResult,
    WilsonTriangleHolonomyResult,
    bivector_to_skew_matrix,
    canonical_eigh,
    canonical_skew_schur,
    canonical_svd,
    canonicalize_column_signs,
    compute_boolean_cube_mobius_tensor,
    compute_exterior_wedge_hierarchy,
    compute_wilson_triangle_holonomy,
    fit_bilinear_associator_8d,
    octonion_multiplication_tensor,
    quaternion_pair_multiplication_tensor,
    skew_matrix_to_bivector,
)
from platonic_mri.primitives import (
    LEACEResult,
    MultisetCCAResult,
    MultisetSymmetrizedCCAResult,
    PlatonicTransferEngine,
    ProcrustesBlockAlignment,
    SparseAntisymmetricLaw,
    SymmetrizedCCAResult,
    align_procrustes_blocks,
    compute_brownian_spherical_bivector,
    compute_spherical_levy_bivectors,
    fit_multiset_symmetrized_cca,
    fit_symmetrized_group_cca,
    leace_erase,
    levy_bivector_pairs,
    levy_bivector_plane_names,
)

__version__ = "6.0.0"

__all__ = [
    "__version__",
    "gates",
    "hyperdim",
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
