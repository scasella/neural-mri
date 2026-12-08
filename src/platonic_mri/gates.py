"""Nine Mandatory Conditional-Null Statistical Falsification Gates (Zero-PyTorch).

Self-contained NumPy + SciPy + scikit-learn audit suite exposing Gates #1--#5 (v4--v6)
plus Wave 11 hyperdimensional falsification Gates #6--#9:

  1. ``audit_gate1_topk_clifford_torus`` — Quantile-threshold ``chi2_4``-tail conditional
     surrogate (``||z||^2 > F^{-1}_{chi2_4}(1 - k/G)``) vs. naive unconditional 4D Gaussian
     null (exposes the Top-K Origin-Void Clifford Torus Trap).
  2. ``audit_gate2_isotropic_skew`` — Operator antisymmetric Frobenius share ``||M_skew||_F / ||M||_F``
     against the analytical RMS skew share ``sqrt((d - 1) / (2d))`` plus paired row-permutation
     or isotropic Gaussian Monte Carlo testing.
  3. ``audit_gate3_signed_order_triad`` — Sign-gated sequential order-asymmetry decomposition
     partitioning linear ``r^2`` by sign into ``recency_overwrite = max(0, -r)^2`` and
     ``cliff_primacy = max(0, +r)^2`` plus non-additive / unexplained order residual
     ``1 - r^2``, with episode-cluster bootstrap confidence intervals.
  4. ``audit_gate4_trans_chromosomal_gls`` — Wainberg-style GLS sample-covariance whitening
     (``Sigma^{-1/2}``) and cis-chromosome vs. trans-chromosome tail inflation audit.
  5. ``audit_gate5_brownian_bivector_scaling`` — Two-sided variable-length exterior bivector
     scaling audit contrasting raw all-pairs, adjacent ``Theta(sqrt(m-1))``, naive ``1/(m-1)``
     ``Theta(1/sqrt(m-1))`` decay, and Brownian ``1/sqrt(m-1)`` + orthogonal cross-covariance
     erasure.
  6. ``audit_gate6_nonlinear_nuisance_residual`` — Strictly offline GBDT & RBF residual-R^2
     audit verifying zero nonlinear confound leakage after Discovery-Train LEACE erasure.
  7. ``audit_gate7_hopf_loop_holonomy`` — Unconditional (0 norm gating) closed-loop
     non-abelian SU(2) / Quaternionic-Hopf holonomy curvature audit vs. loop-shuffle nulls.
  8. ``audit_gate8_irreducibility_null`` — Riemannian/Cayley O(k) block-separability
     minimization (``kappa_irred``) plus 1,000 Independent-Brick Shuffle surrogates.
  9. ``audit_gate9_pairwise_sufficiency`` — Discovery-Train LEACE + offline GBDT/RBF audit
     of 1D+2D+4D lower-order predictability (``R^2_lower < 0.02``) and held-out lift over
     the strongest 1D+2D+4D pairwise ensemble (``p < 0.005``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator, Sequence

import numpy as np
from scipy.stats import chi2, pearsonr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.svm import SVC

from platonic_mri.hyperdim import (
    bivector_to_skew_matrix,
    canonical_eigh,
    canonical_svd,
    compute_exterior_wedge_hierarchy,
    compute_wilson_triangle_holonomy,
)
from platonic_mri.primitives import (
    compute_brownian_spherical_bivector,
    compute_spherical_levy_bivectors,
    leace_erase,
)


class _DictAccessMixin:
    """Allows both structured attribute access and dict-like key lookup on gate results."""

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def keys(self) -> list[str]:
        return list(self.__dataclass_fields__.keys())  # type: ignore[attr-defined]

    def items(self) -> list[tuple[str, Any]]:
        return [(k, getattr(self, k)) for k in self.keys()]

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def to_dict(self) -> dict[str, Any]:
        return _json_sanitize(asdict(self))  # type: ignore[arg-type]


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _r4(x: float) -> float:
    return round(float(x), 4)


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order] * float(m) / np.arange(1, m + 1, dtype=np.float64)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m, dtype=np.float64)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return q


def _safe_pearsonr(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if len(af) < 2 or float(np.std(af)) < 1e-12 or float(np.std(bf)) < 1e-12:
        return 0.0
    r = float(pearsonr(af, bf)[0])
    return 0.0 if math.isnan(r) else r


# ---------------------------------------------------------------------------
# Gate 1: Top-K chi2_4-Tail Conditional Null Clifford Torus Audit
# ---------------------------------------------------------------------------


def _make_o4_bank(n_rot: int = 32, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mats = [np.eye(4, dtype=np.float64)]
    for _ in range(max(0, int(n_rot) - 1)):
        A = rng.standard_normal((4, 4))
        Q, R = np.linalg.qr(A)
        Q *= np.sign(np.diag(R))[None, :]
        mats.append(Q)
    return np.stack(mats, axis=0)


def _clifford_torus_stats(Z: np.ndarray, o4_bank: np.ndarray) -> tuple[float, float, float]:
    Zf = np.asarray(Z, dtype=np.float64)
    norms = np.linalg.norm(Zf, axis=1)
    q10 = float(np.quantile(norms, 0.10))
    q50 = float(np.quantile(norms, 0.50))
    origin_void = q10 / max(q50, 1e-12)

    n_rot = o4_bank.shape[0]
    W = np.transpose(o4_bank, (1, 0, 2)).reshape(4, n_rot * 4)
    rot = (Zf @ W).reshape(len(Zf), n_rot, 4)
    r1 = np.sqrt(rot[:, :, 0] ** 2 + rot[:, :, 1] ** 2)
    r2 = np.sqrt(rot[:, :, 2] ** 2 + rot[:, :, 3] ** 2)

    m1 = np.mean(r1, axis=0)
    s1 = np.std(r1, axis=0)
    m2 = np.mean(r2, axis=0)
    s2 = np.std(r2, axis=0)
    cv1 = s1 / np.clip(m1, 1e-12, None)
    cv2 = s2 / np.clip(m2, 1e-12, None)

    scores = np.sqrt(np.clip(1.0 - cv1, 0.0, 1.0) * np.clip(1.0 - cv2, 0.0, 1.0))
    best_idx = int(np.argmax(scores))

    c1 = r1[:, best_idx] - m1[best_idx]
    c2 = r2[:, best_idx] - m2[best_idx]
    denom = max(float(np.linalg.norm(c1) * np.linalg.norm(c2)), 1e-12)
    best_abs_corr = abs(float(np.dot(c1, c2) / denom))
    return float(scores[best_idx]), float(origin_void), float(best_abs_corr)


def _sample_4d_null_scores(
    n_pts: int,
    active_frac: float,
    o4_bank: np.ndarray,
    *,
    n_draws: int,
    norm_gated: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_rot = o4_bank.shape[0]
    W = np.transpose(o4_bank, (1, 0, 2)).reshape(4, n_rot * 4)
    tor_scores = np.zeros(n_draws, dtype=np.float64)
    void_ratios = np.zeros(n_draws, dtype=np.float64)
    batch = 25
    lo_u = float(np.clip(1.0 - active_frac, 1e-9, 1.0 - 1e-9))
    for st in range(0, n_draws, batch):
        bs = min(batch, n_draws - st)
        G = rng.standard_normal((bs, n_pts, 4))
        if norm_gated:
            u = rng.uniform(lo_u, 1.0 - 1e-12, size=(bs, n_pts))
            r_tail = np.sqrt(chi2.ppf(u, df=4))
            g_norm = np.clip(np.linalg.norm(G, axis=2, keepdims=True), 1e-12, None)
            G = (G / g_norm) * r_tail[:, :, None]
            norms = r_tail
        else:
            norms = np.linalg.norm(G, axis=2)
        q10 = np.quantile(norms, 0.10, axis=1)
        q50 = np.clip(np.quantile(norms, 0.50, axis=1), 1e-12, None)
        void_ratios[st : st + bs] = q10 / q50

        rot = (G.reshape(bs * n_pts, 4) @ W).reshape(bs, n_pts, n_rot, 4)
        r1 = np.sqrt(rot[:, :, :, 0] ** 2 + rot[:, :, :, 1] ** 2)
        r2 = np.sqrt(rot[:, :, :, 2] ** 2 + rot[:, :, :, 3] ** 2)
        m1 = np.mean(r1, axis=1)
        s1 = np.std(r1, axis=1)
        m2 = np.mean(r2, axis=1)
        s2 = np.std(r2, axis=1)
        cv1 = s1 / np.clip(m1, 1e-12, None)
        cv2 = s2 / np.clip(m2, 1e-12, None)
        sc = np.sqrt(np.clip(1.0 - cv1, 0.0, 1.0) * np.clip(1.0 - cv2, 0.0, 1.0))
        tor_scores[st : st + bs] = np.max(sc, axis=1)
    return tor_scores, void_ratios


@dataclass
class Gate1CliffordTorusResult(_DictAccessMixin):
    """Structured audit report for Gate #1 (Top-K chi2_4-tail Clifford Torus trap)."""

    gate: str
    k_active: int
    n_total_blocks: int
    active_fraction: float
    n_blocks_audited: int
    n_null_draws: int
    mean_obs_torus_score: float
    mean_naive_null_torus: float
    mean_cond_topk_null_torus: float
    mean_obs_origin_void: float
    mean_naive_null_void: float
    mean_cond_topk_null_void: float
    n_passing_naive_fdr05: int
    n_surviving_cond_fdr05: int
    n_surviving_cond_bonf05: int
    max_z_vs_naive: float
    max_z_vs_cond_topk: float
    verdict: str
    per_block: list[dict[str, Any]] = field(default_factory=list)


def audit_gate1_topk_clifford_torus(
    Z_4d: np.ndarray | Sequence[np.ndarray],
    k_active: int,
    n_total_blocks: int,
    *,
    n_null_draws: int = 500,
    n_o4_rotations: int = 32,
    seed: int = 42,
) -> Gate1CliffordTorusResult:
    """Gate #1: Audit 4D feature clouds against naive Gaussian and quantile-threshold chi2_4-tail surrogates.

    Uses the quantile-threshold conditional surrogate ``||z||^2 > F^{-1}_{chi2_4}(1 - k/G)``
    with Benjamini-Hochberg FDR control.

    Parameters
    ----------
    Z_4d:
        Either a single ``(N, 4)`` cloud, a ``(G, N, 4)`` array of ``G`` block clouds, or a
        sequence of variable-length ``(N_g, 4)`` arrays.
    k_active:
        Number of active Top-K blocks selected per token/sample.
    n_total_blocks:
        Total number of 4D blocks ``G`` in the dictionary (``0 < k_active <= n_total_blocks``).
    n_null_draws:
        Number of Monte Carlo draws for both naive and conditional ``chi2_4``-tail nulls.
    n_o4_rotations:
        Size of the deterministic ``O(4)`` rotation bank for dual-plane ring concentration.
    seed:
        Fixed RNG seed for reproducibility.
    """
    if k_active <= 0 or n_total_blocks <= 0 or k_active > n_total_blocks:
        raise ValueError(
            f"Require 0 < k_active <= n_total_blocks, got k_active={k_active}, n_total_blocks={n_total_blocks}"
        )

    if isinstance(Z_4d, np.ndarray):
        if Z_4d.ndim == 2:
            if Z_4d.shape[1] != 4:
                raise ValueError(f"Expected shape (N, 4), got {Z_4d.shape}")
            clouds = [np.asarray(Z_4d, dtype=np.float64)]
        elif Z_4d.ndim == 3:
            if Z_4d.shape[2] != 4:
                raise ValueError(f"Expected shape (G, N, 4), got {Z_4d.shape}")
            clouds = [np.asarray(Z_4d[g], dtype=np.float64) for g in range(Z_4d.shape[0])]
        else:
            raise ValueError(f"Z_4d must be 2D (N, 4) or 3D (G, N, 4), got shape {Z_4d.shape}")
    else:
        clouds = [np.asarray(c, dtype=np.float64) for c in Z_4d]
        if not clouds:
            raise ValueError("Z_4d sequence must be non-empty")
        for idx, c in enumerate(clouds):
            if c.ndim != 2 or c.shape[1] != 4:
                raise ValueError(f"Cloud {idx} must have shape (N, 4), got {c.shape}")

    active_frac = float(k_active) / float(n_total_blocks)
    o4_bank = _make_o4_bank(n_rot=n_o4_rotations, seed=seed)
    null_cache: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray]] = {}

    rows: list[dict[str, Any]] = []
    p_naive_list: list[float] = []
    p_cond_list: list[float] = []
    for idx, cloud in enumerate(clouds):
        n_pts = int(cloud.shape[0])
        if n_pts < 5:
            raise ValueError(f"Cloud {idx} has too few points ({n_pts} < 5)")
        obs_tor, obs_void, obs_corr = _clifford_torus_stats(cloud, o4_bank)

        for gated in (False, True):
            ck = (n_pts, gated)
            if ck not in null_cache:
                null_cache[ck] = _sample_4d_null_scores(
                    n_pts,
                    active_frac,
                    o4_bank,
                    n_draws=int(n_null_draws),
                    norm_gated=gated,
                    seed=int(seed) + n_pts * 7 + (1000 if gated else 0),
                )
        nt_naive, nv_naive = null_cache[(n_pts, False)]
        nt_cond, nv_cond = null_cache[(n_pts, True)]

        p_naive = float((np.sum(nt_naive >= obs_tor - 1e-12) + 1) / (n_null_draws + 1))
        p_cond = float((np.sum(nt_cond >= obs_tor - 1e-12) + 1) / (n_null_draws + 1))
        z_naive = float((obs_tor - float(nt_naive.mean())) / max(float(nt_naive.std()), 1e-12))
        z_cond = float((obs_tor - float(nt_cond.mean())) / max(float(nt_cond.std()), 1e-12))
        p_naive_list.append(p_naive)
        p_cond_list.append(p_cond)
        rows.append(
            {
                "block_index": idx,
                "n_active_points": n_pts,
                "obs_torus_score": _r4(obs_tor),
                "obs_origin_void_q10_q50": _r4(obs_void),
                "obs_best_plane_abs_r_corr": _r4(obs_corr),
                "naive_null_torus_mean": _r4(float(nt_naive.mean())),
                "naive_null_void_mean": _r4(float(nv_naive.mean())),
                "cond_topk_null_torus_mean": _r4(float(nt_cond.mean())),
                "cond_topk_null_void_mean": _r4(float(nv_cond.mean())),
                "z_vs_naive": round(z_naive, 3),
                "p_vs_naive": float(f"{p_naive:.4e}"),
                "z_vs_cond_topk": round(z_cond, 3),
                "p_vs_cond_topk": float(f"{p_cond:.4e}"),
            }
        )

    p_n_arr = np.array(p_naive_list, dtype=np.float64)
    p_c_arr = np.array(p_cond_list, dtype=np.float64)
    q_n = _bh_fdr(p_n_arr)
    q_c = _bh_fdr(p_c_arr)
    bonf_thr = 0.05 / max(1, len(rows))
    for i, row in enumerate(rows):
        row["fdr_q_naive"] = float(f"{float(q_n[i]):.4e}")
        row["fdr_q_cond_topk"] = float(f"{float(q_c[i]):.4e}")
        row["survives_cond_fdr05"] = bool(q_c[i] < 0.05)
        row["survives_cond_bonf05"] = bool(p_c_arr[i] < bonf_thr)

    n_naive = int(np.sum(q_n < 0.05))
    n_cond = int(np.sum(q_c < 0.05))
    n_bonf = int(np.sum(p_c_arr < bonf_thr))
    verdict = "GENUINE_TOROIDAL_SIGNAL" if n_cond > 0 else "TOPK_ORIGIN_VOID_NULL"
    return Gate1CliffordTorusResult(
        gate="gate1_topk_clifford_torus",
        k_active=int(k_active),
        n_total_blocks=int(n_total_blocks),
        active_fraction=_r4(active_frac),
        n_blocks_audited=len(rows),
        n_null_draws=int(n_null_draws),
        mean_obs_torus_score=_r4(float(np.mean([r["obs_torus_score"] for r in rows]))),
        mean_naive_null_torus=_r4(float(np.mean([r["naive_null_torus_mean"] for r in rows]))),
        mean_cond_topk_null_torus=_r4(float(np.mean([r["cond_topk_null_torus_mean"] for r in rows]))),
        mean_obs_origin_void=_r4(float(np.mean([r["obs_origin_void_q10_q50"] for r in rows]))),
        mean_naive_null_void=_r4(float(np.mean([r["naive_null_void_mean"] for r in rows]))),
        mean_cond_topk_null_void=_r4(float(np.mean([r["cond_topk_null_void_mean"] for r in rows]))),
        n_passing_naive_fdr05=n_naive,
        n_surviving_cond_fdr05=n_cond,
        n_surviving_cond_bonf05=n_bonf,
        max_z_vs_naive=round(float(max(r["z_vs_naive"] for r in rows)), 3),
        max_z_vs_cond_topk=round(float(max(r["z_vs_cond_topk"] for r in rows)), 3),
        verdict=verdict,
        per_block=rows,
    )


# ---------------------------------------------------------------------------
# Gate 2: Isotropic Random-Matrix Skew Audit
# ---------------------------------------------------------------------------


@dataclass
class Gate2IsotropicSkewResult(_DictAccessMixin):
    """Structured audit report for Gate #2 (Isotropic Random-Matrix Skew trap)."""

    gate: str
    dim: int
    total_frobenius_norm: float
    skew_frobenius_norm: float
    sym_frobenius_norm: float
    skew_frobenius_share: float
    sym_frobenius_share: float
    isotropic_skew_baseline: float
    isotropic_sym_baseline: float
    excess_skew_over_isotropic: float
    perm_test_mode: str
    n_perm: int
    perm_p_value: float
    perm_p_skew_share: float
    null_mean_skew_share: float
    exceeds_isotropic_null: bool
    verdict: str


def audit_gate2_isotropic_skew(
    M: np.ndarray,
    *,
    U_left: np.ndarray | None = None,
    V_right: np.ndarray | None = None,
    obs_scores: np.ndarray | None = None,
    n_perm: int = 1000,
    seed: int = 42,
) -> Gate2IsotropicSkewResult:
    """Gate #2: Audit operator skew share ``||M_skew||_F / ||M||_F`` against analytical RMS share ``sqrt((d-1)/(2d))``.

    Parameters
    ----------
    M:
        Square ``(d, d)`` operator matrix.
    U_left, V_right:
        Optional paired factor matrices of shape ``(N, d)`` whose cross-moment generated ``M``
        (optionally weighted by ``obs_scores`` of shape ``(N,)``). When supplied, performs exact
        row-permutation null testing on ``||M_skew||_F`` and skew share.
    obs_scores:
        Optional length-``N`` scalar weights when forming ``(U_left * w[:, None]).T @ V_right / N``.
    n_perm:
        Number of permutation or isotropic Gaussian Monte Carlo draws.
    seed:
        Fixed RNG seed.
    """
    Mf = np.asarray(M, dtype=np.float64)
    if Mf.ndim != 2 or Mf.shape[0] != Mf.shape[1] or Mf.shape[0] < 2:
        raise ValueError(f"M must be a square (d, d) matrix with d >= 2, got {Mf.shape}")

    d = int(Mf.shape[0])
    M_sym = 0.5 * (Mf + Mf.T)
    M_skew = 0.5 * (Mf - Mf.T)
    tot_norm = float(np.linalg.norm(Mf, ord="fro"))
    skew_norm = float(np.linalg.norm(M_skew, ord="fro"))
    sym_norm = float(np.linalg.norm(M_sym, ord="fro"))
    denom = max(tot_norm, 1e-12)
    skew_share = skew_norm / denom
    sym_share = sym_norm / denom
    iso_skew = math.sqrt(float(d - 1) / float(2 * d))
    iso_sym = math.sqrt(float(d + 1) / float(2 * d))

    rng = np.random.default_rng(seed)
    n_perm_i = max(1, int(n_perm))

    if U_left is not None and V_right is not None:
        U = np.asarray(U_left, dtype=np.float64)
        V = np.asarray(V_right, dtype=np.float64)
        if U.ndim != 2 or V.ndim != 2 or U.shape != V.shape or U.shape[1] != d:
            raise ValueError(f"U_left and V_right must have shape (N, {d}), got {U.shape} and {V.shape}")
        n = U.shape[0]
        if obs_scores is not None:
            w = np.asarray(obs_scores, dtype=np.float64).ravel()
            if len(w) != n:
                raise ValueError(f"obs_scores length {len(w)} != N={n}")
            U_eff = U * w[:, None]
        else:
            U_eff = U
        obs_emp = (U_eff.T @ V) / float(max(1, n))
        obs_emp_skew_norm = float(np.linalg.norm(0.5 * (obs_emp - obs_emp.T), ord="fro"))
        obs_emp_skew_share = obs_emp_skew_norm / max(float(np.linalg.norm(obs_emp, ord="fro")), 1e-12)

        null_norms = np.empty(n_perm_i, dtype=np.float64)
        null_shares = np.empty(n_perm_i, dtype=np.float64)
        for i in range(n_perm_i):
            perm = rng.permutation(n)
            Mp = (U_eff.T @ V[perm]) / float(max(1, n))
            sn = float(np.linalg.norm(0.5 * (Mp - Mp.T), ord="fro"))
            tn = max(float(np.linalg.norm(Mp, ord="fro")), 1e-12)
            null_norms[i] = sn
            null_shares[i] = sn / tn
        p_norm = float((int(np.sum(null_norms >= obs_emp_skew_norm - 1e-12)) + 1) / (n_perm_i + 1))
        p_share = float((int(np.sum(null_shares >= obs_emp_skew_share - 1e-12)) + 1) / (n_perm_i + 1))
        mode = "paired_row_permutation"
        exceeds = bool(p_norm < 0.05)
    else:
        # Calibrated isotropic i.i.d. Gaussian random-matrix baseline
        null_shares = np.empty(n_perm_i, dtype=np.float64)
        G_all = rng.standard_normal((n_perm_i, d, d))
        G_skew = 0.5 * (G_all - np.swapaxes(G_all, 1, 2))
        sn_all = np.linalg.norm(G_skew, axis=(1, 2))
        tn_all = np.clip(np.linalg.norm(G_all, axis=(1, 2)), 1e-12, None)
        null_shares = sn_all / tn_all
        p_share = float((int(np.sum(null_shares >= skew_share - 1e-12)) + 1) / (n_perm_i + 1))
        p_norm = p_share
        mode = "isotropic_gaussian_mc"
        exceeds = bool(p_share < 0.05 and skew_share > iso_skew)

    verdict = "NON_CONSERVATIVE_CURL_CONFIRMED" if exceeds else "ISOTROPIC_SKEW_NULL"
    return Gate2IsotropicSkewResult(
        gate="gate2_isotropic_skew",
        dim=d,
        total_frobenius_norm=_r4(tot_norm),
        skew_frobenius_norm=_r4(skew_norm),
        sym_frobenius_norm=_r4(sym_norm),
        skew_frobenius_share=_r4(skew_share),
        sym_frobenius_share=_r4(sym_share),
        isotropic_skew_baseline=_r4(iso_skew),
        isotropic_sym_baseline=_r4(iso_sym),
        excess_skew_over_isotropic=_r4(skew_share - iso_skew),
        perm_test_mode=mode,
        n_perm=n_perm_i,
        perm_p_value=float(f"{p_norm:.4e}"),
        perm_p_skew_share=float(f"{p_share:.4e}"),
        null_mean_skew_share=_r4(float(np.mean(null_shares))),
        exceeds_isotropic_null=exceeds,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Gate 3: Sign-Gated Sequential Order-Asymmetry Triad Audit
# ---------------------------------------------------------------------------


@dataclass
class Gate3SignedOrderTriadResult(_DictAccessMixin):
    """Structured audit report for Gate #3 (Signed 3-Regime Order-Asymmetry Triad)."""

    gate: str
    n_pairs: int
    n_clusters: int
    pearson_r: float
    pearson_r_ci95: list[float]
    recency_overwrite_share: float
    cliff_primacy_share: float
    nonlinear_interaction_share: float
    total_non_recency_share: float
    share_sum_error: float
    first_action_primacy_win_frac: float
    second_action_recency_win_frac: float
    recency_ci95: list[float]
    primacy_ci95: list[float]
    interaction_ci95: list[float]
    regime_classification: str


def audit_gate3_signed_order_triad(
    loss_uv: np.ndarray,
    loss_vu: np.ndarray,
    benefit_u: np.ndarray,
    benefit_v: np.ndarray,
    *,
    episode_ids: Sequence[Any] | np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> Gate3SignedOrderTriadResult:
    """Gate #3: Sign-gated sequential order-asymmetry triad decomposition.

    Defines ``h = loss_uv - loss_vu`` and ``r_delta = benefit_v - benefit_u`` and partitions
    linear ``r^2`` by sign alongside the non-additive / unexplained order residual ``1 - r^2``
    (summing to ``1.0`` within ``< 1e-12``):
      - ``recency_overwrite_share     = max(0, -r)^2``
      - ``cliff_primacy_share         = max(0, +r)^2``
      - ``nonlinear_interaction_share = 1 - r^2`` (non-additive / unexplained order residual)
    """
    l_uv = np.asarray(loss_uv, dtype=np.float64).ravel()
    l_vu = np.asarray(loss_vu, dtype=np.float64).ravel()
    b_u = np.asarray(benefit_u, dtype=np.float64).ravel()
    b_v = np.asarray(benefit_v, dtype=np.float64).ravel()
    n = len(l_uv)
    if not (len(l_vu) == len(b_u) == len(b_v) == n) or n < 3:
        raise ValueError(
            f"All inputs must share length >= 3, got lengths ({len(l_uv)}, {len(l_vu)}, {len(b_u)}, {len(b_v)})"
        )

    h = l_uv - l_vu
    r_delta = b_v - b_u
    r = _safe_pearsonr(h, r_delta)

    recency = float(max(0.0, -r) ** 2)
    primacy = float(max(0.0, r) ** 2)
    interaction = float(1.0 - r * r)
    non_recency = float(1.0 - recency)
    sum_err = abs((recency + primacy + interaction) - 1.0)
    assert sum_err < 1e-12, f"Triad variance shares must sum to 1.0, err={sum_err:.2e}"

    if recency >= 0.80:
        regime = "OVERDAMPED_RECENCY_OVERWRITE"
    elif primacy >= 0.15 and recency == 0.0:
        regime = "IRREVERSIBLE_CLIFF_PRIMACY"
    else:
        regime = "MIXED_QUEUE_HYSTERESIS"

    # Cluster bootstrap over episode_ids (or pair-level if omitted)
    rng = np.random.default_rng(seed)
    n_boot_i = max(10, int(n_boot))
    if episode_ids is None:
        n_clusters = n
        cluster_rows = None
    else:
        ep_arr = np.asarray(episode_ids)
        if len(ep_arr) != n:
            raise ValueError(f"episode_ids length {len(ep_arr)} != n_pairs {n}")
        uniq = np.unique(ep_arr)
        n_clusters = len(uniq)
        cluster_rows = [np.where(ep_arr == u)[0] for u in uniq]

    boot_r = np.zeros(n_boot_i, dtype=np.float64)
    for b in range(n_boot_i):
        if cluster_rows is None:
            idx = rng.integers(0, n, size=n)
        else:
            chosen = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([cluster_rows[c] for c in chosen])
        boot_r[b] = _safe_pearsonr(h[idx], r_delta[idx])

    boot_rec = np.maximum(0.0, -boot_r) ** 2
    boot_pri = np.maximum(0.0, boot_r) ** 2
    boot_int = 1.0 - boot_r ** 2

    first_wins = float(np.mean((h * r_delta) > 0.0))
    second_wins = float(np.mean((h * r_delta) < 0.0))
    return Gate3SignedOrderTriadResult(
        gate="gate3_signed_order_triad",
        n_pairs=n,
        n_clusters=int(n_clusters),
        pearson_r=_r4(r),
        pearson_r_ci95=[_r4(float(np.quantile(boot_r, 0.025))), _r4(float(np.quantile(boot_r, 0.975)))],
        recency_overwrite_share=_r4(recency),
        cliff_primacy_share=_r4(primacy),
        nonlinear_interaction_share=_r4(interaction),
        total_non_recency_share=_r4(non_recency),
        share_sum_error=float(sum_err),
        first_action_primacy_win_frac=_r4(first_wins),
        second_action_recency_win_frac=_r4(second_wins),
        recency_ci95=[_r4(float(np.quantile(boot_rec, 0.025))), _r4(float(np.quantile(boot_rec, 0.975)))],
        primacy_ci95=[_r4(float(np.quantile(boot_pri, 0.025))), _r4(float(np.quantile(boot_pri, 0.975)))],
        interaction_ci95=[_r4(float(np.quantile(boot_int, 0.025))), _r4(float(np.quantile(boot_int, 0.975)))],
        regime_classification=regime,
    )


# ---------------------------------------------------------------------------
# Gate 4: Wainberg GLS Whitening & Cis-Chromosomal Synteny Inflation Audit
# ---------------------------------------------------------------------------


@dataclass
class Gate4TransChromosomalGLSResult(_DictAccessMixin):
    """Structured audit report for Gate #4 (GLS whitening & cis-chromosomal synteny)."""

    gate: str
    n_genes: int
    n_samples: int
    n_chromosomes: int
    ridge_frac: float
    r_thresh: float
    raw_stats: dict[str, float]
    gls_stats: dict[str, float]
    cis_trans_inflation_raw: float
    cis_trans_inflation_gls: float
    batch_noise_reduction_x: float
    requires_trans_masking: bool
    verdict: str
    Z_raw: np.ndarray = field(repr=False)
    Z_gls: np.ndarray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate,
            "n_genes": self.n_genes,
            "n_samples": self.n_samples,
            "n_chromosomes": self.n_chromosomes,
            "ridge_frac": self.ridge_frac,
            "r_thresh": self.r_thresh,
            "raw_stats": dict(self.raw_stats),
            "gls_stats": dict(self.gls_stats),
            "cis_trans_inflation_raw": self.cis_trans_inflation_raw,
            "cis_trans_inflation_gls": self.cis_trans_inflation_gls,
            "batch_noise_reduction_x": self.batch_noise_reduction_x,
            "requires_trans_masking": self.requires_trans_masking,
            "verdict": self.verdict,
            "Z_raw_shape": list(self.Z_raw.shape),
            "Z_gls_shape": list(self.Z_gls.shape),
        }


def audit_gate4_trans_chromosomal_gls(
    X_gene_by_sample: np.ndarray,
    chroms: Sequence[Any] | np.ndarray,
    *,
    ridge_frac: float = 1e-2,
    r_thresh: float = 0.15,
) -> Gate4TransChromosomalGLSResult:
    """Gate #4: Wainberg-style GLS whitening (Sigma^{-1/2}) and cis-vs-trans synteny audit.

    Parameters
    ----------
    X_gene_by_sample:
        Matrix of shape ``(n_genes, n_samples)`` (e.g. CRISPR Chronos or expression profiles).
        NaNs are mean-imputed per gene prior to centering.
    chroms:
        Sequence of length ``n_genes`` giving each gene's chromosome label.
    ridge_frac:
        Ridge shrinkage fraction relative to mean sample-covariance eigenvalue.
    r_thresh:
        Absolute correlation threshold ``|r| > r_thresh`` used to quantify cis/trans tail inflation.
    """
    X = np.asarray(X_gene_by_sample, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 2:
        raise ValueError(f"Expected 2D matrix (n_genes>=4, n_samples>=2), got {X.shape}")
    ch = np.asarray([str(c) for c in chroms])
    n_genes, n_samples = X.shape
    if len(ch) != n_genes:
        raise ValueError(f"chroms length {len(ch)} != n_genes {n_genes}")

    nan_mask = np.isnan(X)
    if np.any(nan_mask):
        gene_means = np.nanmean(X, axis=1, keepdims=True)
        gene_means = np.where(np.isnan(gene_means), 0.0, gene_means)
        X = np.where(nan_mask, gene_means, X)

    G = X - X.mean(axis=1, keepdims=True)
    Z_raw = G / np.clip(np.linalg.norm(G, axis=1, keepdims=True), 1e-12, None)

    Sigma = (G.T @ G) / float(max(n_genes, 1))
    lam = float(ridge_frac) * float(np.trace(Sigma)) / float(max(n_samples, 1))
    Sigma_reg = Sigma + max(lam, 1e-12) * np.eye(n_samples, dtype=np.float64)
    evals, evecs = canonical_eigh(Sigma_reg)
    inv_sqrt = (evecs * (1.0 / np.sqrt(np.maximum(evals, 1e-12)))[None, :]) @ evecs.T
    G_gls = G @ inv_sqrt
    Z_gls = G_gls / np.clip(np.linalg.norm(G_gls, axis=1, keepdims=True), 1e-12, None)

    tri_r, tri_c = np.triu_indices(n_genes, k=1)
    is_cis = ch[tri_r] == ch[tri_c]
    is_trans = ~is_cis
    if not np.any(is_cis) or not np.any(is_trans):
        raise ValueError("chroms must contain at least one cis-chromosome pair and one trans-chromosome pair")

    def _pair_summary(Z: np.ndarray) -> dict[str, float]:
        S = Z @ Z.T
        vals = S[tri_r, tri_c]
        cis_v = vals[is_cis]
        tr_v = vals[is_trans]
        cis_abs = float(np.mean(np.abs(cis_v) > r_thresh))
        tr_abs = float(np.mean(np.abs(tr_v) > r_thresh))
        cis_pos = float(np.mean(cis_v > r_thresh))
        tr_pos = float(np.mean(tr_v > r_thresh))
        return {
            "cis_mean_r": round(float(np.mean(cis_v)), 6),
            "trans_mean_r": round(float(np.mean(tr_v)), 6),
            "cis_tail_abs_rate": round(cis_abs, 6),
            "trans_tail_abs_rate": round(tr_abs, 6),
            "cis_tail_pos_rate": round(cis_pos, 6),
            "trans_tail_pos_rate": round(tr_pos, 6),
            "cis_trans_abs_inflation": round(cis_abs / max(tr_abs, 1e-12), 3),
            "cis_trans_pos_inflation": round(cis_pos / max(tr_pos, 1e-12), 3),
        }

    raw_stats = _pair_summary(Z_raw)
    gls_stats = _pair_summary(Z_gls)
    infl_raw = raw_stats["cis_trans_abs_inflation"]
    infl_gls = gls_stats["cis_trans_abs_inflation"]
    batch_cut = round(raw_stats["trans_tail_abs_rate"] / max(gls_stats["trans_tail_abs_rate"], 1e-12), 3)
    req_trans = bool(infl_gls >= 2.0 or (gls_stats["cis_mean_r"] - gls_stats["trans_mean_r"]) >= 0.02)
    verdict = "CIS_SYNTENY_MASKING_REQUIRED" if req_trans else "TRANS_CHROMOSOMAL_CLEAN"

    return Gate4TransChromosomalGLSResult(
        gate="gate4_trans_chromosomal_gls",
        n_genes=n_genes,
        n_samples=n_samples,
        n_chromosomes=int(len(set(ch.tolist()))),
        ridge_frac=float(ridge_frac),
        r_thresh=float(r_thresh),
        raw_stats=raw_stats,
        gls_stats=gls_stats,
        cis_trans_inflation_raw=infl_raw,
        cis_trans_inflation_gls=infl_gls,
        batch_noise_reduction_x=batch_cut,
        requires_trans_masking=req_trans,
        verdict=verdict,
        Z_raw=Z_raw,
        Z_gls=Z_gls,
    )


# ---------------------------------------------------------------------------
# Gate 5: Two-Sided Step-Count & Path-Length Brownian Bivector Scaling Audit
# ---------------------------------------------------------------------------


def _raw_allpairs_bivector(Q: np.ndarray) -> np.ndarray:
    m, k = Q.shape
    tri_i, tri_j = np.triu_indices(k, k=1)
    if m < 2:
        return np.zeros(len(tri_i), dtype=np.float64)
    cs = np.cumsum(Q[:-1], axis=0)
    cross = (cs[:, tri_i] * Q[1:, tri_j]) - (cs[:, tri_j] * Q[1:, tri_i])
    return np.sum(cross, axis=0)


def _raw_adjacent_bivector(Q: np.ndarray) -> np.ndarray:
    m, k = Q.shape
    tri_i, tri_j = np.triu_indices(k, k=1)
    if m < 2:
        return np.zeros(len(tri_i), dtype=np.float64)
    cross = (Q[:-1, tri_i] * Q[1:, tri_j]) - (Q[:-1, tri_j] * Q[1:, tri_i])
    return 0.5 * np.sum(cross, axis=0)


@dataclass
class Gate5BrownianBivectorResult(_DictAccessMixin):
    """Structured audit report for Gate #5 (Two-Sided Brownian Bivector Scaling trap)."""

    gate: str
    n_paths: int
    ambient_dim: int
    n_planes: int
    step_count_range: list[int]
    regimes: dict[str, dict[str, Any]]
    leace_max_cov_residual: float
    two_sided_trap_detected: bool
    verdict: str
    brownian_bivectors: np.ndarray = field(repr=False)
    brownian_leace_features: np.ndarray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate,
            "n_paths": self.n_paths,
            "ambient_dim": self.ambient_dim,
            "n_planes": self.n_planes,
            "step_count_range": list(self.step_count_range),
            "regimes": _json_sanitize(self.regimes),
            "leace_max_cov_residual": self.leace_max_cov_residual,
            "two_sided_trap_detected": self.two_sided_trap_detected,
            "verdict": self.verdict,
        }


def audit_gate5_brownian_bivector_scaling(
    paths: Sequence[np.ndarray],
    step_counts: Sequence[int] | np.ndarray | None = None,
    *,
    parkinsons_pairs: Sequence[tuple[int, int]] | None = None,
    confounds: np.ndarray | None = None,
    seed: int = 42,
) -> Gate5BrownianBivectorResult:
    """Gate #5: Audit variable-length trajectory bivectors across raw, naive 1/(m-1), and Brownian 1/sqrt(m-1) + LEACE.

    Parameters
    ----------
    paths:
        Sequence of ``N`` 2D trajectory arrays ``[(m_i, K), ...]`` with ``m_i >= 2, K >= 2``.
    step_counts:
        Optional explicit step counts per trajectory (defaults to ``[len(p) for p in paths]``).
    parkinsons_pairs:
        Optional list of ``(idx_verbose, idx_terse)`` index pairs to evaluate verbosity neutrality
        (ideal win rate ``0.50``).
    confounds:
        Optional ``(N, c)`` additional nuisance covariate matrix erased alongside step-length terms.
    seed:
        Reserved seed parameter for deterministic API symmetry.
    """
    _ = seed
    path_list = [np.asarray(p, dtype=np.float64) for p in paths]
    n = len(path_list)
    if n < 4:
        raise ValueError(f"Expected at least 4 paths, got {n}")
    k = int(path_list[0].shape[1])
    if k < 2:
        raise ValueError(f"Trajectory dimension K must be >= 2, got {k}")
    for idx, p in enumerate(path_list):
        if p.ndim != 2 or p.shape[1] != k or p.shape[0] < 2:
            raise ValueError(f"Path {idx} must have shape (m>=2, {k}), got {p.shape}")

    steps = (
        np.array([int(p.shape[0]) for p in path_list], dtype=np.float64)
        if step_counts is None
        else np.asarray(step_counts, dtype=np.float64).ravel()
    )
    if len(steps) != n:
        raise ValueError(f"step_counts length {len(steps)} != n_paths {n}")

    raw_ap = np.vstack([_raw_allpairs_bivector(p) for p in path_list])
    raw_adj = np.vstack([_raw_adjacent_bivector(p) for p in path_list])
    naive_s7 = compute_spherical_levy_bivectors(path_list, normalize_unit_sphere=True)
    brown_s7 = compute_brownian_spherical_bivector(path_list, normalize_unit_sphere=True)

    norms_ap = np.linalg.norm(raw_ap, axis=1)
    norms_adj = np.linalg.norm(raw_adj, axis=1)
    norms_naive = np.linalg.norm(naive_s7, axis=1)
    norms_brown = np.linalg.norm(brown_s7, axis=1)

    # Exact closed-form LEACE erasure of [m, log(m), sqrt(m-1)] (+ user confounds) on Brownian features
    C_step = np.column_stack(
        [
            steps,
            np.log(np.maximum(steps, 1.0)),
            np.sqrt(np.maximum(steps - 1.0, 1.0)),
        ]
    )
    if confounds is not None:
        C_u = np.asarray(confounds, dtype=np.float64)
        if C_u.ndim == 1:
            C_u = C_u[:, None]
        if C_u.shape[0] != n:
            raise ValueError(f"confounds rows {C_u.shape[0]} != n_paths {n}")
        C_all = np.hstack([C_step, C_u])
    else:
        C_all = C_step

    X_brown_aug = np.column_stack([norms_brown, brown_s7])
    leace_res = leace_erase(X_brown_aug, C_all, tol=1e-8)
    clean_norm_score = leace_res.X_train[:, 0]

    def _eval_regime(score_vec: np.ndarray) -> dict[str, Any]:
        r_steps = _safe_pearsonr(score_vec, steps)
        out: dict[str, Any] = {
            "r_vs_steps": _r4(r_steps),
            "abs_r_vs_steps": _r4(abs(r_steps)),
            "mean_score": _r4(float(np.mean(score_vec))),
            "std_score": _r4(float(np.std(score_vec))),
        }
        if parkinsons_pairs:
            wins = 0.0
            for iv, it in parkinsons_pairs:
                diff = float(score_vec[int(iv)] - score_vec[int(it)])
                if diff > 1e-12:
                    wins += 1.0
                elif abs(diff) <= 1e-12:
                    wins += 0.5
            wr = wins / float(len(parkinsons_pairs))
            out["parkinsons_win_rate"] = _r4(wr)
            out["parkinsons_abs_dev_from_50"] = _r4(abs(wr - 0.5))
        return out

    regimes = {
        "raw_allpairs_O_m2": _eval_regime(norms_ap),
        "raw_adjacent_O_sqrt_m": _eval_regime(norms_adj),
        "naive_1_over_m_s7_O_inv_sqrt_m": _eval_regime(norms_naive),
        "brownian_1_over_sqrt_m_s7": _eval_regime(norms_brown),
        "brownian_s7_plus_leace": _eval_regime(clean_norm_score),
    }

    r_ap = regimes["raw_allpairs_O_m2"]["r_vs_steps"]
    r_naive = regimes["naive_1_over_m_s7_O_inv_sqrt_m"]["r_vs_steps"]
    r_clean = regimes["brownian_s7_plus_leace"]["abs_r_vs_steps"]
    two_sided = bool(r_ap > 0.25 and r_naive < -0.20)
    verdict = (
        "BROWNIAN_LEACE_NEUTRAL_PASS"
        if r_clean < 1e-6 and leace_res.max_cov_residual < 1e-12
        else "RESIDUAL_LENGTH_DRIFT"
    )

    return Gate5BrownianBivectorResult(
        gate="gate5_brownian_bivector_scaling",
        n_paths=n,
        ambient_dim=k,
        n_planes=int(brown_s7.shape[1]),
        step_count_range=[int(np.min(steps)), int(np.max(steps))],
        regimes=regimes,
        leace_max_cov_residual=float(leace_res.max_cov_residual),
        two_sided_trap_detected=two_sided,
        verdict=verdict,
        brownian_bivectors=brown_s7,
        brownian_leace_features=leace_res.X_train,
    )


# ---------------------------------------------------------------------------
# Gate 6: Offline Nonlinear Nuisance Residual-R^2 Audit (GBDT & RBF)
# ---------------------------------------------------------------------------


def _standardize_train_eval(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean/std strictly on Discovery-Train and apply identically to eval."""
    tr = np.asarray(X_tr, dtype=np.float64)
    ev = np.asarray(X_ev, dtype=np.float64)
    if tr.ndim == 1:
        tr = tr[:, None]
    if ev.ndim == 1:
        ev = ev[:, None]
    mu = np.mean(tr, axis=0, keepdims=True)
    sd = np.std(tr, axis=0, keepdims=True)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    return (tr - mu) / sd_safe, (ev - mu) / sd_safe


def _fit_offline_nonlinear_r2(
    X_tr_z: np.ndarray,
    y_tr: np.ndarray,
    X_ev_z: np.ndarray,
    y_ev: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, float]:
    """Strictly offline nonlinear residual-R^2 audit (Ridge, RBF KernelRidge, HistGBDT)."""
    yt = np.asarray(y_tr, dtype=np.float64)
    ye = np.asarray(y_ev, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
    if ye.ndim == 1:
        ye = ye[:, None]
    n_tr, d = X_tr_z.shape
    n_targets = yt.shape[1]

    lin_r2s: list[float] = []
    rbf_r2s: list[float] = []
    gbdt_r2s: list[float] = []

    gamma_grid = (1.0 / max(1.0, float(d)), 0.25 / max(1.0, float(d)))
    alpha_grid = (0.1, 1.0, 10.0)
    kf = KFold(n_splits=min(3, max(2, n_tr // 12)), shuffle=True, random_state=int(seed))

    # Precompute pairwise squared Euclidean distances once across all targets and (alpha, gamma) configs
    xx_tr = np.sum(X_tr_z * X_tr_z, axis=1)
    D2_tr = np.maximum(0.0, xx_tr[:, None] + xx_tr[None, :] - 2.0 * (X_tr_z @ X_tr_z.T))
    xx_ev = np.sum(X_ev_z * X_ev_z, axis=1)
    D2_ev = np.maximum(0.0, xx_ev[:, None] + xx_tr[None, :] - 2.0 * (X_ev_z @ X_tr_z.T))
    cv_splits = list(kf.split(X_tr_z)) if n_tr >= 12 else []
    K_by_g = {g: np.exp(-g * D2_tr) for g in gamma_grid}
    K_ev_by_g = {g: np.exp(-g * D2_ev) for g in gamma_grid}

    for col in range(n_targets):
        yc_tr = yt[:, col]
        yc_ev = ye[:, col]
        if float(np.std(yc_ev)) < 1e-12 or float(np.std(yc_tr)) < 1e-12:
            lin_r2s.append(0.0)
            rbf_r2s.append(0.0)
            gbdt_r2s.append(0.0)
            continue

        # Linear Ridge
        lin = Ridge(alpha=1.0)
        lin.fit(X_tr_z, yc_tr)
        lin_r2s.append(float(r2_score(yc_ev, lin.predict(X_ev_z))))

        # Exact RBF KernelRidge (hyperparameters chosen strictly via Train-only CV, reusing precomputed K)
        best_rbf_cv = -1e18
        best_rbf_cfg = (1.0, gamma_grid[0])
        if cv_splits:
            for g in gamma_grid:
                Kg = K_by_g[g]
                for a in alpha_grid:
                    fold_scores = []
                    for i_tr, i_va in cv_splits:
                        K_sub = Kg[np.ix_(i_tr, i_tr)].copy()
                        K_sub[np.diag_indices_from(K_sub)] += a
                        coef = np.linalg.solve(K_sub, yc_tr[i_tr])
                        pred_va = Kg[np.ix_(i_va, i_tr)] @ coef
                        fold_scores.append(float(r2_score(yc_tr[i_va], pred_va)))
                    sc = float(np.mean(fold_scores))
                    if sc > best_rbf_cv:
                        best_rbf_cv = sc
                        best_rbf_cfg = (a, g)
        a_best, g_best = best_rbf_cfg
        K_fin = K_by_g[g_best].copy()
        K_fin[np.diag_indices_from(K_fin)] += a_best
        coef_fin = np.linalg.solve(K_fin, yc_tr)
        rbf_r2s.append(float(r2_score(yc_ev, K_ev_by_g[g_best] @ coef_fin)))

        # HistGradientBoostingRegressor (strictly offline audit)
        gbdt = HistGradientBoostingRegressor(
            max_iter=45,
            max_depth=3,
            learning_rate=0.06,
            min_samples_leaf=max(5, min(20, n_tr // 12)),
            l2_regularization=1.0,
            random_state=int(seed) + col,
        )
        gbdt.fit(X_tr_z, yc_tr)
        gbdt_r2s.append(float(r2_score(yc_ev, gbdt.predict(X_ev_z))))

    lin_max = max(0.0, float(np.max(lin_r2s)))
    rbf_max = max(0.0, float(np.max(rbf_r2s)))
    gbdt_max = max(0.0, float(np.max(gbdt_r2s)))
    return {
        "linear_r2": lin_max,
        "rbf_r2": rbf_max,
        "gbdt_r2": gbdt_max,
        "max_nonlinear_r2": max(lin_max, rbf_max, gbdt_max),
        "raw_linear_r2": float(np.max(lin_r2s)),
        "raw_rbf_r2": float(np.max(rbf_r2s)),
        "raw_gbdt_r2": float(np.max(gbdt_r2s)),
    }


@dataclass
class Gate6NonlinearNuisanceResult(_DictAccessMixin):
    """Structured audit report for Gate #6 (Offline GBDT & RBF Nonlinear Nuisance Residual-R^2)."""

    gate: str
    n_train: int
    n_eval: int
    n_nuisance_features: int
    r2_threshold: float
    linear_r2: float
    rbf_r2: float
    gbdt_r2: float
    max_nonlinear_r2: float
    passed: bool
    verdict: str


def audit_gate6_nonlinear_nuisance_residual(
    target_train: np.ndarray,
    nuisance_train: np.ndarray,
    target_eval: np.ndarray,
    nuisance_eval: np.ndarray,
    *,
    r2_thresh: float = 0.02,
    seed: int = 42,
) -> Gate6NonlinearNuisanceResult:
    """Gate #6: Strictly offline GBDT & RBF residual-R^2 audit against nuisance covariates.

    Fits Ridge, RBF KernelRidge, and HistGradientBoostingRegressor strictly on
    ``(nuisance_train, target_train)`` and verifies that held-out ``target_eval`` cannot
    be nonlinearly reconstructed from ``nuisance_eval`` above ``r2_thresh`` (default ``0.02``).
    """
    C_tr_z, C_ev_z = _standardize_train_eval(nuisance_train, nuisance_eval)
    y_tr = np.asarray(target_train, dtype=np.float64)
    y_ev = np.asarray(target_eval, dtype=np.float64)
    if y_tr.shape[0] != C_tr_z.shape[0] or y_ev.shape[0] != C_ev_z.shape[0]:
        raise ValueError("Row mismatch between target and nuisance matrices")

    res = _fit_offline_nonlinear_r2(C_tr_z, y_tr, C_ev_z, y_ev, seed=seed)
    passed = bool(res["max_nonlinear_r2"] < float(r2_thresh))
    verdict = "NONLINEAR_NUISANCE_CLEAN" if passed else "NONLINEAR_NUISANCE_LEAK"
    return Gate6NonlinearNuisanceResult(
        gate="gate6_nonlinear_nuisance_residual",
        n_train=int(C_tr_z.shape[0]),
        n_eval=int(C_ev_z.shape[0]),
        n_nuisance_features=int(C_tr_z.shape[1]),
        r2_threshold=float(r2_thresh),
        linear_r2=_r4(res["linear_r2"]),
        rbf_r2=_r4(res["rbf_r2"]),
        gbdt_r2=_r4(res["gbdt_r2"]),
        max_nonlinear_r2=_r4(res["max_nonlinear_r2"]),
        passed=passed,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Gate 7: Unconditional Closed-Loop Quaternionic-Hopf SU(2) Holonomy Audit
# ---------------------------------------------------------------------------


@dataclass
class Gate7HopfLoopHolonomyResult(_DictAccessMixin):
    """Structured audit report for Gate #7 (Unconditional Closed-Loop SU(2) Hopf Holonomy)."""

    gate: str
    grid_shape: list[int]
    ambient_dim: int
    n_perm: int
    obs_commutator_norm: float
    null_commutator_mean: float
    null_commutator_std: float
    z_commutator: float
    p_commutator: float
    obs_plaquette_wedge2_norm: float
    obs_hodge_chirality_8d: float
    norm_gating_applied: bool
    passed: bool
    verdict: str


def _grid_loop_holonomy_stats(U_grid: np.ndarray) -> tuple[float, float, float]:
    """Compute scale-invariant normalized non-abelian commutator ratio
    ``sqrt(sum_{r,c} ||[Omega_h(r), Omega_v(c)]||_F^2 / (sum_r ||Omega_h(r)||_F^2 * sum_c ||Omega_v(c)||_F^2))``
    and 8D plaquette wedge invariants on ``S^{k-1}`` (zero norm gating)."""
    m1, m2, k = U_grid.shape
    # Per-row horizontal closed-loop bivectors Omega_h(r) in so(k): shape (m1, k, k)
    U_h_next = np.roll(U_grid, -1, axis=1)
    h_cross = np.einsum("rci,rcj->rij", U_grid, U_h_next)
    Oh_rows = 0.5 * (h_cross - np.swapaxes(h_cross, 1, 2)) / math.sqrt(float(m2))

    # Per-col vertical closed-loop bivectors Omega_v(c) in so(k): shape (m2, k, k)
    U_v_next = np.roll(U_grid, -1, axis=0)
    v_cross = np.einsum("rci,rcj->cij", U_grid, U_v_next)
    Ov_cols = 0.5 * (v_cross - np.swapaxes(v_cross, 1, 2)) / math.sqrt(float(m1))

    # Pairwise non-abelian commutator RMS (0 identically on abelian U(1)xU(1) tori, large on coherent SU(2) loops!)
    prod_hv = np.einsum("rij,cjk->rcik", Oh_rows, Ov_cols)
    comm_all = prod_hv - np.swapaxes(prod_hv, 2, 3)
    comm_rms = float(np.sqrt(np.mean(np.sum(comm_all * comm_all, axis=(2, 3)))))

    # Per-plaquette 2x2 closed-loop bivectors
    u10 = np.roll(U_grid, -1, axis=0)
    u11 = np.roll(u10, -1, axis=1)
    u01 = np.roll(U_grid, -1, axis=1)
    a = (u10 - u01).reshape(-1, k)
    b = (u11 - U_grid).reshape(-1, k)
    plaq_all = 0.5 * (a[:, :, None] * b[:, None, :] - b[:, :, None] * a[:, None, :])

    if k in (4, 8, 12):
        hier = compute_exterior_wedge_hierarchy(plaq_all, k=k)
        w2 = float(np.mean(hier.wedge_norms[:, 1])) if hier.wedge_norms.shape[1] >= 2 else float(np.mean(hier.wedge_norms[:, 0]))
        chi = float(np.mean(np.abs(hier.hodge_chirality)))
    else:
        w2 = float(np.mean(np.linalg.norm(plaq_all, axis=(1, 2))))
        chi = 0.0
    return comm_rms, w2, chi


def audit_gate7_hopf_loop_holonomy(
    Z_grid: np.ndarray,
    *,
    n_perm: int = 1000,
    z_thresh: float = 3.5,
    p_thresh: float = 0.01,
    seed: int = 42,
) -> Gate7HopfLoopHolonomyResult:
    """Gate #7: Unconditional closed-loop non-abelian ``SU(2)`` / Hopf holonomy audit.

    Projects 100% of ``(M1, M2, k)`` grid points unconditionally onto ``S^{k-1}``
    (zero Top-K norm cutoff!) and tests whether the RMS non-abelian loop holonomy commutator
    ``sqrt(mean_{r,c} ||[Omega_h(r), Omega_v(c)]||_F^2)`` exceeds ``n_perm`` grid-order
    permutation surrogates preserving the exact marginal on ``S^{k-1}``.
    """
    Z = np.asarray(Z_grid, dtype=np.float64)
    if Z.ndim != 3 or Z.shape[0] < 3 or Z.shape[1] < 3 or Z.shape[2] < 4:
        raise ValueError(f"Expected 3D grid (M1>=3, M2>=3, k>=4), got {Z.shape}")
    m1, m2, k = Z.shape
    norms = np.linalg.norm(Z, axis=2, keepdims=True)
    U = np.where(norms > 1e-12, Z / np.where(norms > 1e-12, norms, 1.0), 0.0)

    obs_comm_exact, obs_w2, obs_chi = _grid_loop_holonomy_stats(U)
    rng = np.random.default_rng(seed)
    n_p = max(10, int(n_perm))
    flat = U.reshape(m1 * m2, k)
    null_comm = np.empty(n_p, dtype=np.float64)
    inv_sm2 = 0.5 / math.sqrt(float(m2))
    inv_sm1 = 0.5 / math.sqrt(float(m1))
    for i in range(n_p):
        perm = rng.permutation(m1 * m2)
        U_sh = flat[perm].reshape(m1, m2, k)
        hc = np.matmul(U_sh.transpose(0, 2, 1), np.roll(U_sh, -1, axis=1))
        Oh_r = inv_sm2 * (hc - np.swapaxes(hc, 1, 2))
        U_sh_c = U_sh.transpose(1, 0, 2)
        vc = np.matmul(U_sh_c.transpose(0, 2, 1), np.roll(U_sh_c, -1, axis=1))
        Ov_c = inv_sm1 * (vc - np.swapaxes(vc, 1, 2))
        phv = np.matmul(Oh_r[:, None, :, :], Ov_c[None, :, :, :])
        cm = phv - np.swapaxes(phv, 2, 3)
        null_comm[i] = float(np.sqrt(np.mean(np.sum(cm * cm, axis=(2, 3)))))

    mu_null = float(np.mean(null_comm))
    sd_null = float(np.std(null_comm))
    z_val = float((obs_comm_exact - mu_null) / max(sd_null, 1e-12))
    p_val = float((int(np.sum(null_comm >= obs_comm_exact - 1e-12)) + 1) / (n_p + 1))
    passed = bool(z_val >= float(z_thresh) and p_val < float(p_thresh))
    verdict = "NON_ABELIAN_HOPF_HOLONOMY_CONFIRMED" if passed else "ABELIAN_OR_LOOP_SHUFFLE_NULL"

    return Gate7HopfLoopHolonomyResult(
        gate="gate7_hopf_loop_holonomy",
        grid_shape=[int(m1), int(m2)],
        ambient_dim=int(k),
        n_perm=n_p,
        obs_commutator_norm=_r4(obs_comm_exact),
        null_commutator_mean=_r4(mu_null),
        null_commutator_std=_r4(sd_null),
        z_commutator=round(z_val, 3),
        p_commutator=float(f"{p_val:.4e}"),
        obs_plaquette_wedge2_norm=_r4(obs_w2),
        obs_hodge_chirality_8d=_r4(obs_chi),
        norm_gating_applied=False,
        passed=passed,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Gate 8: Irreducibility & Independent-Brick Shuffle Null (O(k) Cayley Opt.)
# ---------------------------------------------------------------------------


def _off_block_mask(k: int, block_dim: int) -> np.ndarray:
    idx = np.arange(k) // int(block_dim)
    return (idx[:, None] != idx[None, :]).astype(np.float64)


def _optimize_block_partition_cayley(
    basis_mats: np.ndarray,
    weights: np.ndarray,
    block_dim: int,
    *,
    n_restarts: int = 8,
    max_iter: int = 120,
    seed: int = 42,
) -> tuple[float, np.ndarray, float]:
    """Minimize ``f(R) = sum_r w_r ||P_off(R^T E_r R)||_F^2 / sum_r w_r ||E_r||_F^2`` over ``R in O(k)``."""
    m, k, _ = basis_mats.shape
    M_off = _off_block_mask(k, block_dim)
    total_energy = float(np.sum(weights * np.sum(basis_mats * basis_mats, axis=(1, 2))))
    if total_energy <= 1e-24:
        return 0.0, np.eye(k, dtype=np.float64), 0.0

    w_norm = weights / total_energy
    E_T = np.swapaxes(basis_mats, 1, 2)

    def _eval_and_grad(R: np.ndarray) -> tuple[float, np.ndarray]:
        # B[r] = R^T @ E[r] @ R using direct BLAS batched matmul
        ER = basis_mats @ R
        B = R.T @ ER
        C = B * M_off[None, :, :]
        val = float(np.sum(w_norm * np.sum(C * C, axis=(1, 2))))
        # G = 2 * sum_r w_r * (E_r R C_r^T + E_r^T R C_r)
        wC = w_norm[:, None, None] * C
        G = 2.0 * (
            np.sum(ER @ np.swapaxes(wC, 1, 2), axis=0)
            + np.sum((E_T @ R) @ wC, axis=0)
        )
        return val, G

    kappa_identity, _ = _eval_and_grad(np.eye(k, dtype=np.float64))
    best_val = kappa_identity
    best_R = np.eye(k, dtype=np.float64)

    rng = np.random.default_rng(seed)
    I_k = np.eye(k, dtype=np.float64)
    starts = [I_k]
    for _ in range(max(1, int(n_restarts) - 1)):
        Q, R_qr = np.linalg.qr(rng.standard_normal((k, k)))
        Q *= np.where(np.diag(R_qr) < 0.0, -1.0, 1.0)[None, :]
        starts.append(Q)

    for R0 in starts:
        R = R0.copy()
        val, G = _eval_and_grad(R)
        step = 1.0
        for _ in range(int(max_iter)):
            A = G @ R.T - R @ G.T
            grad_norm_sq = 0.5 * float(np.sum(A * A))
            if grad_norm_sq < 1e-16:
                break
            # Armijo backtracking with exact Cayley retraction on O(k)
            alpha = step
            accepted = False
            for _bt in range(12):
                lhs = I_k + 0.5 * alpha * A
                rhs = (I_k - 0.5 * alpha * A) @ R
                R_try = np.linalg.solve(lhs, rhs)
                val_try, G_try = _eval_and_grad(R_try)
                if val_try <= val - 1e-4 * alpha * grad_norm_sq:
                    R, val, G = R_try, val_try, G_try
                    step = min(4.0, alpha * 1.4)
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
        # Re-orthogonalize best R cleanly
        U_p, _, Vt_p = canonical_svd(R, full_matrices=False)
        R = U_p @ Vt_p
        val, _ = _eval_and_grad(R)
        if val < best_val:
            best_val = val
            best_R = R

    return float(max(0.0, best_val)), best_R, float(max(0.0, kappa_identity))


def _compress_matrix_ensemble(mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compress ``(N, k, k)`` matrix ensemble into exact Gram-equivalent basis ``(m, k, k)`` + weights."""
    n, k, _ = mats.shape
    flat = mats.reshape(n, k * k)
    _, s, Vt = canonical_svd(flat, full_matrices=False)
    valid = s > 1e-13 * max(float(s[0]) if len(s) else 0.0, 1.0)
    if not np.any(valid):
        return np.zeros((1, k, k), dtype=np.float64), np.zeros(1, dtype=np.float64)
    basis = Vt[valid].reshape(-1, k, k)
    weights = (s[valid] ** 2).astype(np.float64)
    return basis, weights


@dataclass
class Gate8IrreducibilityResult(_DictAccessMixin):
    """Structured audit report for Gate #8 (Irreducibility & Independent-Brick Shuffle Null)."""

    gate: str
    ambient_dim: int
    block_dim: int
    n_bricks: int
    n_samples: int
    n_shuffles: int
    kappa_identity: float
    kappa_irred: float
    kappa_threshold: float
    obs_invariant: float
    brick_shuffle_null_mean: float
    brick_shuffle_null_std: float
    z_brick_shuffle: float
    p_brick_shuffle: float
    z_threshold: float
    passed_kappa: bool
    passed_brick_shuffle: bool
    passed: bool
    verdict: str
    R_opt: np.ndarray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.pop("R_opt", None)
        return d


def audit_gate8_irreducibility_null(
    Z_eval: np.ndarray,
    *,
    omega_eval: np.ndarray | None = None,
    block_dim: int = 4,
    invariant_fn: Callable[[np.ndarray], float] | None = None,
    n_shuffles: int = 1000,
    kappa_thresh: float = 0.20,
    z_thresh: float = 3.5,
    p_thresh: float = 0.01,
    n_restarts: int = 8,
    seed: int = 42,
) -> Gate8IrreducibilityResult:
    """Gate #8: Riemannian/Cayley ``O(k)`` block-separability audit + 1,000 Independent-Brick Shuffles.

    Tests whether an ``8D`` (``4+4``) or ``12D`` (``4+4+4``) structure is genuinely irreducible:
      1. Minimizes off-block energy fraction ``kappa_irred = min_{R in O(k)} ||P_off(R^T Omega R)||_F^2 / ||Omega||_F^2``
         over ``O(k)`` via exact Cayley retraction steps (catches hidden rotated ``4D (+) 4D``
         and ``4D (+) 4D (+) 4D`` reducible traps where ``kappa_irred -> 0``).
      2. Rotates ``Z_eval`` into the best block-aligned coordinates ``Z_rot = Z_eval @ R_opt``,
         then runs ``n_shuffles`` (default ``1,000``) **Independent-Brick Shuffle Surrogates**
         ``(z_1^(i), z_2^(pi_2(i)), ...)`` preserving 100% of every individual 4D brick's
         internal distribution and internal 4D holonomy while breaking cross-brick alignment.
    """
    Z = np.asarray(Z_eval, dtype=np.float64)
    if Z.ndim not in (2, 3):
        raise ValueError(f"Z_eval must be 2D (N, k) or 3D (N, T, k), got {Z.shape}")
    k = int(Z.shape[-1])
    b_dim = int(block_dim)
    if k % b_dim != 0 or k < 2 * b_dim:
        raise ValueError(f"Ambient dim k={k} must be a multiple >= 2x of block_dim={b_dim}")
    n_bricks = k // b_dim
    n_samples = int(Z.shape[0])
    if n_samples < 6:
        raise ValueError(f"Need at least 6 samples for Gate #8, got {n_samples}")

    # 1. Build skew-bivector / cross-moment matrix ensemble for O(k) block-separability audit
    if omega_eval is not None:
        Om_ens, _ = bivector_to_skew_matrix(omega_eval, k=k)
    elif Z.ndim == 3:
        bv = compute_brownian_spherical_bivector([Z[i] for i in range(n_samples)], normalize_unit_sphere=True)
        Om_ens, _ = bivector_to_skew_matrix(bv, k=k)
    else:
        # 2D cloud (N, k): build centered local pair bivectors across consecutive pairs & covariance
        Zc = Z - np.mean(Z, axis=0, keepdims=True)
        norms = np.linalg.norm(Zc, axis=1, keepdims=True)
        Zu = np.where(norms > 1e-12, Zc / np.where(norms > 1e-12, norms, 1.0), 0.0)
        u0 = Zu[:-1]
        u1 = Zu[1:]
        Om_ens = 0.5 * (u0[:, :, None] * u1[:, None, :] - u1[:, :, None] * u0[:, None, :])

    basis_mats, weights = _compress_matrix_ensemble(Om_ens)
    kappa_irred, R_opt, kappa_id = _optimize_block_partition_cayley(
        basis_mats,
        weights,
        b_dim,
        n_restarts=n_restarts,
        seed=seed,
    )

    # Rotate Z into best adversarial block-aligned frame R_opt before brick shuffling
    Z_rot = Z @ R_opt

    # 2. Define target hyperdimensional invariant for Independent-Brick Shuffles
    if invariant_fn is None:
        if Z.ndim == 3:
            def _default_traj_inv(Z_arr: np.ndarray) -> float:
                # Center per-timestep means across samples so static step offsets cannot mimic
                # cross-brick coupling, then evaluate coherent ensemble off-block / Wilson 3-cycle!
                Zc = Z_arr - np.mean(Z_arr, axis=0, keepdims=True)
                norms = np.linalg.norm(Zc, axis=2, keepdims=True)
                U = np.where(norms > 1e-12, Zc / np.where(norms > 1e-12, norms, 1.0), 0.0)
                m_steps = U.shape[1]
                scale = 0.5 / math.sqrt(max(1.0, float(m_steps - 1)))
                cross = np.einsum("nti,ntj->ij", U[:, :-1, :], U[:, 1:, :]) / float(U.shape[0])
                Om_bar = scale * (cross - cross.T)
                if k == 12:
                    M12 = Om_bar[0:4, 4:8]
                    M23 = Om_bar[4:8, 8:12]
                    M31 = Om_bar[8:12, 0:4]
                    W = M12 @ M23 @ M31
                    return float(abs(np.trace(W)) + np.linalg.norm(0.5 * (W - W.T), ord="fro"))
                M_off = _off_block_mask(k, b_dim)
                return float(np.linalg.norm(Om_bar * M_off, ord="fro"))
            inv_fn = _default_traj_inv
        else:
            def _default_cloud_inv(Z_arr: np.ndarray) -> float:
                Zc = Z_arr - np.mean(Z_arr, axis=0, keepdims=True)
                sd = np.std(Zc, axis=0, keepdims=True)
                Zz = np.where(sd > 1e-12, Zc / np.where(sd > 1e-12, sd, 1.0), 0.0)
                corr = (Zz.T @ Zz) / float(max(1, Zz.shape[0]))
                M_off = _off_block_mask(k, b_dim)
                return float(np.sum((corr * M_off) ** 2))
            inv_fn = _default_cloud_inv
    else:
        inv_fn = invariant_fn

    obs_inv = float(inv_fn(Z_rot))
    rng = np.random.default_rng(int(seed) + 17)
    n_sh = max(20, int(n_shuffles))
    null_vals = np.empty(n_sh, dtype=np.float64)
    Z_shuf = np.empty_like(Z_rot)
    Z_shuf[..., 0:b_dim] = Z_rot[..., 0:b_dim]
    for s_idx in range(n_sh):
        for b_idx in range(1, n_bricks):
            perm = rng.permutation(n_samples)
            c0 = b_idx * b_dim
            c1 = c0 + b_dim
            Z_shuf[..., c0:c1] = Z_rot[perm, ..., c0:c1]
        null_vals[s_idx] = float(inv_fn(Z_shuf))

    mu_null = float(np.mean(null_vals))
    sd_null = float(np.std(null_vals))
    z_shuf = float((obs_inv - mu_null) / max(sd_null, 1e-12))
    p_shuf = float((int(np.sum(null_vals >= obs_inv - 1e-12)) + 1) / (n_sh + 1))

    pass_kappa = bool(kappa_irred >= float(kappa_thresh))
    pass_shuf = bool(z_shuf >= float(z_thresh) and p_shuf < float(p_thresh))
    passed = bool(pass_kappa and pass_shuf)
    verdict = (
        "IRREDUCIBLE_HYPERDIM_CONFIRMED"
        if passed
        else ("REDUCIBLE_BLOCK_DECOMPOSABLE" if not pass_kappa else "BRICK_SHUFFLE_NULL")
    )

    return Gate8IrreducibilityResult(
        gate="gate8_irreducibility_null",
        ambient_dim=k,
        block_dim=b_dim,
        n_bricks=n_bricks,
        n_samples=n_samples,
        n_shuffles=n_sh,
        kappa_identity=_r4(kappa_id),
        kappa_irred=_r4(kappa_irred),
        kappa_threshold=float(kappa_thresh),
        obs_invariant=round(obs_inv, 6),
        brick_shuffle_null_mean=round(mu_null, 6),
        brick_shuffle_null_std=round(sd_null, 6),
        z_brick_shuffle=round(z_shuf, 3),
        p_brick_shuffle=float(f"{p_shuf:.4e}"),
        z_threshold=float(z_thresh),
        passed_kappa=pass_kappa,
        passed_brick_shuffle=pass_shuf,
        passed=passed,
        verdict=verdict,
        R_opt=R_opt,
    )


# ---------------------------------------------------------------------------
# Gate 9: Lower-Order 1D-4D Sufficiency Erasure & Held-Out Lift Audit
# ---------------------------------------------------------------------------


@dataclass
class Gate9PairwiseSufficiencyResult(_DictAccessMixin):
    """Structured audit report for Gate #9 (Lower-Order 1D-4D Sufficiency Erasure)."""

    gate: str
    task: str
    n_train: int
    n_eval: int
    n_lower_features: int
    n_higher_features: int
    leace_max_cov_residual: float
    r2_lower_linear_on_higher_pred: float
    r2_lower_rbf_on_higher_pred: float
    r2_lower_gbdt_on_higher_pred: float
    max_r2_lower_on_higher_pred: float
    r2_lower_threshold: float
    metric_name: str
    lower_only_eval_metric: float
    higher_only_eval_metric: float
    combined_eval_metric: float
    heldout_lift: float
    lift_p_value: float
    p_lift_threshold: float
    passed_erasure: bool
    passed_lift: bool
    passed: bool
    verdict: str


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()
    if len(np.unique(yt)) < 2 or float(np.std(sc)) < 1e-12:
        return 0.5
    return float(roc_auc_score(yt, sc))


def _fast_auc_batch(y_bin: np.ndarray, scores_2d: np.ndarray) -> np.ndarray:
    """Vectorized exact Mann-Whitney AUROC across (n_perm, n) score matrix (20x faster than sklearn loop)."""
    pos = y_bin > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_bin) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.full(scores_2d.shape[0], 0.5, dtype=np.float64)
    order = np.argsort(scores_2d, axis=1, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    rows = np.arange(scores_2d.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores_2d.shape[1] + 1, dtype=np.float64)[None, :]
    sum_pos = np.sum(ranks[:, pos], axis=1)
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def audit_gate9_pairwise_sufficiency(
    X_lower_train: np.ndarray,
    X_higher_train: np.ndarray,
    y_train: np.ndarray,
    X_lower_eval: np.ndarray,
    X_higher_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    task: str = "regression",
    groups_train: Sequence[Any] | np.ndarray | None = None,
    r2_lower_thresh: float = 0.02,
    p_lift_thresh: float = 0.005,
    n_perm: int = 1000,
    seed: int = 42,
) -> Gate9PairwiseSufficiencyResult:
    """Gate #9: Lower-order 1D--4D sufficiency erasure & held-out lift audit.

    All standardization, LEACE erasure, lower-order ensemble weights, and higher-order
    linear/logistic predictors are fitted **100% strictly on Discovery-Train**.
    When ``groups_train`` is provided (strictly inside Discovery-Train), uses ``GroupKFold``
    for OOF stacking so in-domain lower-order memorization cannot drown out cross-domain
    higher-order invariants. ``HistGradientBoostingRegressor`` and ``RBF`` kernels are used
    strictly offline to (a) build the strongest possible lower-order ``1D+2D+4D`` baseline
    ensemble, and (b) audit whether the erased higher-order predictor ``s_higher`` can still
    be nonlinearly reconstructed from ``X_lower`` (pass requires ``R^2_lower < 0.02`` AND
    statistically significant held-out lift ``p < 0.005``).
    """
    if task not in ("regression", "classification"):
        raise ValueError(f"task must be 'regression' or 'classification', got {task!r}")

    Xl_tr, Xl_ev = _standardize_train_eval(X_lower_train, X_lower_eval)
    Xh_tr_raw, Xh_ev_raw = _standardize_train_eval(X_higher_train, X_higher_eval)
    yt = np.asarray(y_train, dtype=np.float64).ravel()
    ye = np.asarray(y_eval, dtype=np.float64).ravel()
    n_tr, d_lo = Xl_tr.shape
    n_ev, d_hi = Xh_ev_raw.shape
    if not (len(yt) == n_tr and Xh_tr_raw.shape[0] == n_tr and len(ye) == n_ev and Xl_ev.shape[0] == n_ev):
        raise ValueError("Sample count mismatch across train/eval arrays in Gate #9")

    # 1. Strictly Discovery-Train exact linear cross-covariance erasure of X_lower from X_higher
    Xl_tr_c = Xl_tr - np.mean(Xl_tr, axis=0, keepdims=True)
    Xh_tr_c = Xh_tr_raw - np.mean(Xh_tr_raw, axis=0, keepdims=True)
    Xl_ev_c = Xl_ev - np.mean(Xl_tr, axis=0, keepdims=True)
    Xh_ev_c = Xh_ev_raw - np.mean(Xh_tr_raw, axis=0, keepdims=True)
    B_erase, _, _, _ = np.linalg.lstsq(Xl_tr_c, Xh_tr_c, rcond=1e-10)
    Xh_tr = Xh_tr_c - Xl_tr_c @ B_erase
    Xh_ev = Xh_ev_c - Xl_ev_c @ B_erase
    cov_after = (Xh_tr.T @ Xl_tr_c) / float(max(1, n_tr))
    leace_cov_res = float(np.max(np.abs(cov_after))) if cov_after.size else 0.0

    # 2. Build strongest Discovery-Train lower-order (1D+2D+4D) ensemble via train-only OOF
    splits: list[tuple[np.ndarray, np.ndarray]]
    if groups_train is not None:
        g_arr = np.asarray(groups_train).ravel()
        n_uniq_g = len(np.unique(g_arr))
        if n_uniq_g >= 2:
            gkf = GroupKFold(n_splits=min(3, n_uniq_g))
            splits = list(gkf.split(Xl_tr, yt, groups=g_arr))
        else:
            groups_train = None
    if groups_train is None:
        n_splits = min(3, max(2, n_tr // 15))
        if task == "classification":
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
            splits = list(splitter.split(Xl_tr, yt.astype(int)))
        else:
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
            splits = list(splitter.split(Xl_tr))

    oof_lo = np.zeros((n_tr, 3), dtype=np.float64)

    def _fit_lower_triple(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        out = np.zeros((Xte.shape[0], 3), dtype=np.float64)
        gamma_val = 1.0 / max(1.0, float(Xtr.shape[1]))
        if task == "regression":
            m0 = Ridge(alpha=1.0).fit(Xtr, ytr)
            m1 = KernelRidge(alpha=1.0, kernel="rbf", gamma=gamma_val).fit(Xtr, ytr)
            m2 = HistGradientBoostingRegressor(
                max_iter=40,
                max_depth=3,
                learning_rate=0.08,
                min_samples_leaf=max(5, min(20, len(ytr) // 12)),
                l2_regularization=1.0,
                random_state=int(seed),
            ).fit(Xtr, ytr)
            out[:, 0] = m0.predict(Xte)
            out[:, 1] = m1.predict(Xte)
            out[:, 2] = m2.predict(Xte)
        else:
            yint = ytr.astype(int)
            m0 = LogisticRegression(C=0.5, max_iter=1000).fit(Xtr, yint)
            m1 = SVC(C=1.0, kernel="rbf", gamma="scale").fit(Xtr, yint)
            m2 = HistGradientBoostingClassifier(
                max_iter=40,
                max_depth=3,
                learning_rate=0.08,
                min_samples_leaf=max(5, min(20, len(ytr) // 12)),
                l2_regularization=1.0,
                random_state=int(seed),
            ).fit(Xtr, yint)
            out[:, 0] = m0.decision_function(Xte)
            out[:, 1] = m1.decision_function(Xte)
            out[:, 2] = m2.decision_function(Xte)
        return out

    for i_tr, i_va in splits:
        oof_lo[i_va] = _fit_lower_triple(Xl_tr[i_tr], yt[i_tr], Xl_tr[i_va])
    ev_lo = _fit_lower_triple(Xl_tr, yt, Xl_ev)

    if task == "regression":
        blend_lo = Ridge(alpha=1.0).fit(oof_lo, yt)
        oof_lo_best = blend_lo.predict(oof_lo)
        ev_lo_best = blend_lo.predict(ev_lo)
        cand_oof = [oof_lo[:, 0], oof_lo[:, 1], oof_lo[:, 2], oof_lo_best]
        cand_ev = [ev_lo[:, 0], ev_lo[:, 1], ev_lo[:, 2], ev_lo_best]
        best_idx = int(np.argmax([float(r2_score(yt, c)) for c in cand_oof]))
        lo_oof_pred = cand_oof[best_idx]
        lo_ev_pred = cand_ev[best_idx]
    else:
        blend_lo = LogisticRegression(C=0.5, max_iter=1000).fit(oof_lo, yt.astype(int))
        oof_lo_best = blend_lo.decision_function(oof_lo)
        ev_lo_best = blend_lo.decision_function(ev_lo)
        cand_oof = [oof_lo[:, 0], oof_lo[:, 1], oof_lo[:, 2], oof_lo_best]
        cand_ev = [ev_lo[:, 0], ev_lo[:, 1], ev_lo[:, 2], ev_lo_best]
        best_idx = int(np.argmax([_safe_auc(yt, c) for c in cand_oof]))
        lo_oof_pred = cand_oof[best_idx]
        lo_ev_pred = cand_ev[best_idx]

    # 3. Live linear/logistic higher-order predictor fitted strictly on erased X_higher_train
    oof_hi = np.zeros(n_tr, dtype=np.float64)
    if task == "regression":
        for i_tr, i_va in splits:
            mh = Ridge(alpha=1.0).fit(Xh_tr[i_tr], yt[i_tr] - lo_oof_pred[i_tr])
            oof_hi[i_va] = mh.predict(Xh_tr[i_va])
        mh_full = Ridge(alpha=1.0).fit(Xh_tr, yt - lo_oof_pred)
        s_hi_tr = mh_full.predict(Xh_tr)
        s_hi_ev = mh_full.predict(Xh_ev)
    else:
        for i_tr, i_va in splits:
            mh = LogisticRegression(C=0.5, max_iter=1000).fit(Xh_tr[i_tr], yt[i_tr].astype(int))
            oof_hi[i_va] = mh.decision_function(Xh_tr[i_va])
        mh_full = LogisticRegression(C=0.5, max_iter=1000).fit(Xh_tr, yt.astype(int))
        s_hi_tr = mh_full.decision_function(Xh_tr)
        s_hi_ev = mh_full.decision_function(Xh_ev)

    # 4. Offline nonlinear residual-R^2 audit: can GBDT or RBF predict s_hi_eval from X_lower_eval?
    nl_audit = _fit_offline_nonlinear_r2(Xl_tr, s_hi_tr, Xl_ev, s_hi_ev, seed=seed)

    # 5. Strictly Discovery-Train standardized stacking of lower_best + higher_pred, evaluated blind on Eval
    stack_oof_raw = np.column_stack([lo_oof_pred, oof_hi])
    stack_ev_raw = np.column_stack([lo_ev_pred, s_hi_ev])
    stack_oof, stack_ev = _standardize_train_eval(stack_oof_raw, stack_ev_raw)

    if task == "regression":
        stack_model = Ridge(alpha=1.0).fit(stack_oof_raw, yt)
        comb_ev_pred = stack_model.predict(stack_ev_raw)
        metric_name = "r2"
        m_lo = float(r2_score(ye, lo_ev_pred))
        m_hi = float(r2_score(ye, s_hi_ev))
        m_comb = float(r2_score(ye, comb_ev_pred))
        lift = m_comb - m_lo

        sq_lo = (ye - lo_ev_pred) ** 2
        sq_comb = (ye - comb_ev_pred) ** 2
        obs_diff = float(np.mean(sq_lo - sq_comb))
        rng = np.random.default_rng(int(seed) + 31)
        n_p = max(100, int(n_perm))
        d_vec = sq_lo - sq_comb
        signs = rng.choice([-1.0, 1.0], size=(n_p, n_ev))
        null_diffs = np.mean(signs * d_vec[None, :], axis=1)
        p_lift = float((int(np.sum(null_diffs >= obs_diff - 1e-12)) + 1) / (n_p + 1))
    else:
        stack_model = LogisticRegression(C=0.5, max_iter=1000).fit(stack_oof, yt.astype(int))
        comb_ev_pred = stack_model.decision_function(stack_ev)
        metric_name = "auroc"
        m_lo = _safe_auc(ye, lo_ev_pred)
        m_hi = _safe_auc(ye, s_hi_ev)
        m_comb = _safe_auc(ye, comb_ev_pred)
        lift = m_comb - m_lo

        rng = np.random.default_rng(int(seed) + 31)
        n_p = max(100, int(n_perm))
        w_lo = float(stack_model.coef_[0, 0])
        w_hi = float(stack_model.coef_[0, 1])
        b_st = float(stack_model.intercept_[0])
        base_part = w_lo * stack_ev[:, 0] + b_st
        hi_col = stack_ev[:, 1]
        perms = np.empty((n_p, n_ev), dtype=np.float64)
        for i in range(n_p):
            perms[i] = base_part + w_hi * hi_col[rng.permutation(n_ev)]
        null_aucs = _fast_auc_batch(ye, perms)
        p_lift = float((int(np.sum(null_aucs >= m_comb - 1e-12)) + 1) / (n_p + 1))

    pass_erasure = bool(nl_audit["max_nonlinear_r2"] < float(r2_lower_thresh))
    pass_lift = bool(lift > 0.0 and p_lift < float(p_lift_thresh))
    passed = bool(pass_erasure and pass_lift)
    verdict = (
        "IRREDUCIBLE_HIGHER_ORDER_LIFT"
        if passed
        else ("LOWER_ORDER_LEAK_DETECTED" if not pass_erasure else "PAIRWISE_SUFFICIENT_NULL")
    )

    return Gate9PairwiseSufficiencyResult(
        gate="gate9_pairwise_sufficiency",
        task=task,
        n_train=n_tr,
        n_eval=n_ev,
        n_lower_features=d_lo,
        n_higher_features=d_hi,
        leace_max_cov_residual=leace_cov_res,
        r2_lower_linear_on_higher_pred=_r4(nl_audit["linear_r2"]),
        r2_lower_rbf_on_higher_pred=_r4(nl_audit["rbf_r2"]),
        r2_lower_gbdt_on_higher_pred=_r4(nl_audit["gbdt_r2"]),
        max_r2_lower_on_higher_pred=_r4(nl_audit["max_nonlinear_r2"]),
        r2_lower_threshold=float(r2_lower_thresh),
        metric_name=metric_name,
        lower_only_eval_metric=_r4(m_lo),
        higher_only_eval_metric=_r4(m_hi),
        combined_eval_metric=_r4(m_comb),
        heldout_lift=_r4(lift),
        lift_p_value=float(f"{p_lift:.4e}"),
        p_lift_threshold=float(p_lift_thresh),
        passed_erasure=pass_erasure,
        passed_lift=pass_lift,
        passed=passed,
        verdict=verdict,
    )


__all__ = [
    "Gate1CliffordTorusResult",
    "audit_gate1_topk_clifford_torus",
    "Gate2IsotropicSkewResult",
    "audit_gate2_isotropic_skew",
    "Gate3SignedOrderTriadResult",
    "audit_gate3_signed_order_triad",
    "Gate4TransChromosomalGLSResult",
    "audit_gate4_trans_chromosomal_gls",
    "Gate5BrownianBivectorResult",
    "audit_gate5_brownian_bivector_scaling",
    "Gate6NonlinearNuisanceResult",
    "audit_gate6_nonlinear_nuisance_residual",
    "Gate7HopfLoopHolonomyResult",
    "audit_gate7_hopf_loop_holonomy",
    "Gate8IrreducibilityResult",
    "audit_gate8_irreducibility_null",
    "Gate9PairwiseSufficiencyResult",
    "audit_gate9_pairwise_sufficiency",
]
