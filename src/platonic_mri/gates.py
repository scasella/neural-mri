"""Five Mandatory Conditional-Null Statistical Falsification Gates (Zero-PyTorch).

Self-contained NumPy + SciPy audit suite exposing all five statistical falsification gates
developed across Neural MRI v4--v6:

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
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Sequence

import numpy as np
from scipy.stats import chi2, pearsonr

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
    evals, evecs = np.linalg.eigh(Sigma_reg)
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
]
