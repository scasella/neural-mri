"""Track 3: Executable Multi-Domain Closed-Loop Counter-Torque Simulator Benchmark.

Pure NumPy / SciPy / scikit-learn / stdlib (ZERO PyTorch / ZERO GPU / ZERO LLM).
Implements three coupled 16D nonlinear dynamical systems (bio_ode, grid_ode,
service_sim) integrated via deterministic RK4, plus a 5-policy closed-loop
counter-torque tournament, isotropic random-matrix skew audit, Michaud et al.
(2026) Coordinate->Forecast & strata-conditioned margin/null controls, and
cross-simulator PlatonicTransferEngine LODO evaluation.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WAVE3_OUT_DIR = ROOT / "artifacts" / "wave3_validation"
DEFAULT_SEED = 42

__all__ = ["DEFAULT_SEED", "ROOT", "WAVE3_OUT_DIR"]
