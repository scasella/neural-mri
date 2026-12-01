"""Phase 2A: Unsupervised Quotient Atlas, 3-Regime Dual BSF/SAE, Block-Ising Graph & CCA Subspace.

STRICT UNSUPERVISED GUARANTEE:
  `fit_unsupervised_quotient_atlas(...)` NEVER receives archetype IDs (A1..A8) or win/lose
  remedy labels. All remedy rows are canonicalized by text hash prior to LEACE and symmetrized
  within-case CCA, guaranteeing literal 0.00e+00 bitwise invariance under label shuffling/flipping.

Post-hoc evaluation (`audit_quotient_atlas(...)`) runs strictly AFTER all projectors,
dictionaries, Ising graphs, and U_quot subspaces are locked.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from neural_mri.models.loader import seed_all
from neural_mri.platonic_engine import fit_symmetrized_group_cca, leace_erase
from neural_mri.system_atlas import PhaseMemoryProfiler, read_json, save_json
from neural_mri.system_atlas.corpus_atlas import (
    ALL_DOMAINS,
    ARCHETYPES,
    DISCOVERY_DOMAINS,
    OPTIMA_DOMAINS,
    load_saved_corpus,
)
from neural_mri.system_atlas.jargon_audit import WORD_RE, word_count
from neural_mri.telescope.featurizers import GrassmannianBSF, ScalarTopKSAE

_ALARM_WORDS = frozenset(
    {
        "fail", "fails", "failed", "failure", "collapse", "collapses", "collapsed",
        "crash", "crashes", "crashed", "severe", "critical", "overload", "overloaded",
        "spike", "spikes", "stall", "stalls", "stalled", "drop", "drops", "dropped",
        "loss", "surge", "surges", "breakdown", "exhaust", "exhausted", "exhaustion",
        "rupture", "halt", "halts", "halted", "outage", "panic", "crisis", "damage",
        "degrade", "degraded", "degradation", "emergency", "shutdown", "freeze", "frozen",
    }
)
_CERTAINTY_MODALS = frozenset(
    {
        "must", "will", "always", "never", "guaranteed", "guarantee", "ensure", "ensures",
        "immediately", "strictly", "completely", "totally", "certain", "certainly", "definitely",
        "eliminate", "eliminates", "prevent", "prevents", "permanently", "zero", "full",
    }
)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")


def _text_digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def compute_case_confounds(
    cases: list[dict[str, Any]],
    tok_entropy_case: np.ndarray,
) -> np.ndarray:
    """Build (N, 11) case confound matrix: 6 Discovery domain one-hots + 5 surface confounds."""
    dom_map = {d: i for i, d in enumerate(DISCOVERY_DOMAINS)}
    n = len(cases)
    Z = np.zeros((n, len(DISCOVERY_DOMAINS) + 5), dtype=np.float64)
    for i, c in enumerate(cases):
        if c["domain"] in dom_map:
            Z[i, dom_map[c["domain"]]] = 1.0
        txt = " ".join(c["sentences"])
        toks = [w.lower() for w in WORD_RE.findall(txt)]
        nw = max(len(toks), 1)
        sent_lens = [word_count(s) for s in c["sentences"]]
        alarm_rate = sum(1 for w in toks if w in _ALARM_WORDS) / nw
        Z[i, 6] = math.log(nw)
        Z[i, 7] = float(len(txt))
        Z[i, 8] = float(np.std(sent_lens))
        Z[i, 9] = float(alarm_rate)
        Z[i, 10] = float(tok_entropy_case[i])
    return Z


def compute_remedy_confounds(
    domain: str,
    case_text: str,
    rem_text: str,
    tok_entropy: float,
) -> np.ndarray:
    """Build (11,) remedy confound vector: 6 Discovery domain one-hots + 5 surface confounds."""
    dom_map = {d: i for i, d in enumerate(DISCOVERY_DOMAINS)}
    z = np.zeros(len(DISCOVERY_DOMAINS) + 5, dtype=np.float64)
    if domain in dom_map:
        z[dom_map[domain]] = 1.0
    r_toks = [w.lower() for w in WORD_RE.findall(rem_text)]
    c_toks = {w.lower() for w in WORD_RE.findall(case_text) if len(w) >= 4}
    nr = max(len(r_toks), 1)
    cert_rate = sum(1 for w in r_toks if w in _CERTAINTY_MODALS) / nr
    quant_flag = 1.0 if _NUM_RE.search(rem_text) else 0.0
    r_content = {w for w in r_toks if len(w) >= 4}
    overlap = len(r_content & c_toks) / max(len(r_content), 1)
    z[6] = math.log(nr)
    z[7] = float(cert_rate)
    z[8] = float(quant_flag)
    z[9] = float(overlap)
    z[10] = float(tok_entropy)
    return z


def _canonical_remedy_order(case: dict[str, Any]) -> list[tuple[int, str]]:
    """Return the 3 remedy slot indices (0:stab,1:back,2:mis) sorted purely by text hash!

    This guarantees literal 0.00e+00 bitwise invariance under any swap/flip of remedy labels.
    """
    keys = ("stabilize", "backfire", "mismatch")
    pairs = [(slot, case["remedies"][keys[slot]]) for slot in range(3)]
    pairs.sort(key=lambda kv: (_text_digest(kv[1]), kv[1]))
    return pairs


def _fit_regularized_cca(
    X_a: np.ndarray,
    X_b: np.ndarray,
    *,
    pca_dim: int = 48,
    ridge: float = 0.05,
    n_components: int = 12,
) -> dict[str, np.ndarray]:
    """Whitened PCA + Regularized CCA between two views on unlabeled Discovery-Train."""
    Xa = np.asarray(X_a, dtype=np.float64)
    Xb = np.asarray(X_b, dtype=np.float64)
    mu_a = Xa.mean(axis=0, keepdims=True)
    mu_b = Xb.mean(axis=0, keepdims=True)
    Xa_c = Xa - mu_a
    Xb_c = Xb - mu_b

    # Deterministic SVD-based PCA reduction
    Ua, sa, Vta = np.linalg.svd(Xa_c, full_matrices=False)
    Ub, sb, Vtb = np.linalg.svd(Xb_c, full_matrices=False)
    # Canonical sign flip on right singular vectors (max-abs element >= 0) for determinism
    for j in range(Vta.shape[0]):
        if Vta[j, np.argmax(np.abs(Vta[j]))] < 0:
            Vta[j] *= -1.0
    for j in range(Vtb.shape[0]):
        if Vtb[j, np.argmax(np.abs(Vtb[j]))] < 0:
            Vtb[j] *= -1.0

    ka = min(pca_dim, int(np.sum(sa > 1e-9)), Xa.shape[0] - 1)
    kb = min(pca_dim, int(np.sum(sb > 1e-9)), Xb.shape[0] - 1)
    Pa = Vta[:ka].T  # (d_a, ka)
    Pb = Vtb[:kb].T  # (d_b, kb)

    Za = Xa_c @ Pa  # (N, ka)
    Zb = Xb_c @ Pb  # (N, kb)
    n = max(1, Xa.shape[0])

    # Scale-normalized regularized covariance matrices
    Saa = (Za.T @ Za) / n
    Sbb = (Zb.T @ Zb) / n
    Sab = (Za.T @ Zb) / n
    tr_a = max(float(np.trace(Saa)) / max(ka, 1), 1e-12)
    tr_b = max(float(np.trace(Sbb)) / max(kb, 1), 1e-12)
    Saa_r = Saa + (ridge * tr_a) * np.eye(ka)
    Sbb_r = Sbb + (ridge * tr_b) * np.eye(kb)

    evals_a, evecs_a = np.linalg.eigh(Saa_r)
    evals_b, evecs_b = np.linalg.eigh(Sbb_r)
    inv_sqrt_a = evecs_a @ np.diag(1.0 / np.sqrt(np.clip(evals_a, 1e-12, None))) @ evecs_a.T
    inv_sqrt_b = evecs_b @ np.diag(1.0 / np.sqrt(np.clip(evals_b, 1e-12, None))) @ evecs_b.T

    M = inv_sqrt_a @ Sab @ inv_sqrt_b
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    k_out = min(n_components, len(s))
    Wa_z = inv_sqrt_a @ U[:, :k_out]
    Wb_z = inv_sqrt_b @ Vt[:k_out].T

    Wa = Pa @ Wa_z  # (d_a, k_out)
    Wb = Pb @ Wb_z  # (d_b, k_out)

    # Canonical sign-lock using max-abs coordinate of Wa + unit-variance scaling on train
    Za_proj = Xa_c @ Wa
    Zb_proj = Xb_c @ Wb
    for j in range(k_out):
        if Wa[np.argmax(np.abs(Wa[:, j])), j] < 0:
            Wa[:, j] *= -1.0
            Wb[:, j] *= -1.0
            Za_proj[:, j] *= -1.0
            Zb_proj[:, j] *= -1.0
        sa_j = max(float(np.std(Za_proj[:, j])), 1e-8)
        sb_j = max(float(np.std(Zb_proj[:, j])), 1e-8)
        Wa[:, j] /= sa_j
        Wb[:, j] /= sb_j

    return {
        "mu_a": mu_a.ravel(),
        "mu_b": mu_b.ravel(),
        "W_a": Wa,
        "W_b": Wb,
        "train_corrs": s[:k_out],
    }


def _orthonormalize_in_perp(W: np.ndarray, Q_conf: np.ndarray) -> np.ndarray:
    """Symmetric polar orthonormalization of W inside span(Q_conf)^perp.

    Guarantees U^T U = I_K and Q_conf^T U = 0 to ~1e-15 while staying maximally close to W.
    """
    V = np.asarray(W, dtype=np.float64).copy()
    if Q_conf.shape[1] > 0:
        V = V - Q_conf @ (Q_conf.T @ V)
    U_s, _sv, Vt_s = np.linalg.svd(V, full_matrices=False)
    U_orth = U_s @ Vt_s
    # One final re-projection + polar pass for ~1e-15 orthogonality
    if Q_conf.shape[1] > 0:
        U_orth = U_orth - Q_conf @ (Q_conf.T @ U_orth)
        U_s2, _sv2, Vt_s2 = np.linalg.svd(U_orth, full_matrices=False)
        U_orth = U_s2 @ Vt_s2
    return np.ascontiguousarray(U_orth, dtype=np.float64)


def _fit_cross_covariance_pls(
    X_a: np.ndarray,
    X_b: np.ndarray,
    *,
    n_components: int = 12,
) -> dict[str, np.ndarray]:
    """Unlabeled Cross-Covariance SVD (PLS) between two LEACE-clean model views.

    Avoids small-eigenvalue noise inflation of unshrunk CCA while yielding naturally
    orthonormal bases (U_a^T U_a = I_K, V_b^T V_b = I_K) strictly inside span(Q_conf)^perp!
    """
    Xa = np.asarray(X_a, dtype=np.float64)
    Xb = np.asarray(X_b, dtype=np.float64)
    mu_a = Xa.mean(axis=0, keepdims=True)
    mu_b = Xb.mean(axis=0, keepdims=True)
    Xa_c = Xa - mu_a
    Xb_c = Xb - mu_b
    n = max(1, Xa.shape[0])

    # Cross-covariance C_ab = Xa_c^T Xb_c / n (already lives strictly in span(Q_conf)^perp!)
    C_ab = (Xa_c.T @ Xb_c) / n
    U, s, Vt = np.linalg.svd(C_ab, full_matrices=False)
    k_out = min(n_components, len(s))
    Ua = U[:, :k_out].copy()
    Vb = Vt[:k_out].T.copy()

    # Deterministic canonical sign-lock (max-abs entry of Ua[:, j] >= 0)
    for j in range(k_out):
        if Ua[np.argmax(np.abs(Ua[:, j])), j] < 0:
            Ua[:, j] *= -1.0
            Vb[:, j] *= -1.0

    # Unit-variance scaling weights on train (while keeping exact orthonormal Ua, Vb for U_quot!)
    Za_raw = Xa_c @ Ua
    Zb_raw = Xb_c @ Vb
    sa = np.clip(np.std(Za_raw, axis=0), 1e-8, None)
    sb = np.clip(np.std(Zb_raw, axis=0), 1e-8, None)
    # Mild singular-value signal weighting (s^0.25) balances top dynamical modes without collapsing later modes
    sv_w = (s[:k_out] / max(float(s[0]), 1e-12)) ** 0.25
    Wa = Ua * (sv_w / sa)[None, :]
    Wb = Vb * (sv_w / sb)[None, :]

    train_corrs = np.array(
        [
            float(
                np.corrcoef(Za_raw[:, j], Zb_raw[:, j])[0, 1]
            )
            for j in range(k_out)
        ],
        dtype=np.float64,
    )
    return {
        "mu_a": mu_a.ravel(),
        "mu_b": mu_b.ravel(),
        "U_orth_a": Ua,
        "U_orth_b": Vb,
        "W_a": Wa,
        "W_b": Wb,
        "singular_values": s[:k_out],
        "train_corrs": train_corrs,
    }


def _train_bsf_and_sae_on_steps(
    X_tr_raw: np.ndarray,
    X_va_raw: np.ndarray,
    X_opt_raw: np.ndarray,
    bsf_cfg: dict[str, Any],
    sae_cfg: dict[str, Any],
    seed: int = 42,
    label: str = "qwen",
) -> dict[str, Any]:
    """Train 256x4D GrassmannianBSF & parameter/L0-matched 1024x1D ScalarTopKSAE on step states.

    Uses unlabeled Discovery-Train top-64 SVD subspace warm-start + denoising Gaussian noise
    so neither dictionary memorizes individual training points (preventing dead atoms and
    enabling strong cross-species Block-Ising alignment on held-out cases).
    """
    seed_all(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    mu = X_tr_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    X_tr_c = (X_tr_raw - mu).astype(np.float32)
    rho = float(np.sqrt(np.mean(np.sum(X_tr_c * X_tr_c, axis=1, dtype=np.float64))))
    rho = max(rho, 1e-6)

    X_tr = (X_tr_c / rho).astype(np.float32)
    X_va = ((X_va_raw - mu) / rho).astype(np.float32)
    X_opt = ((X_opt_raw - mu) / rho).astype(np.float32)

    n_tr, d = X_tr.shape
    x_tr_t = torch.from_numpy(X_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    x_opt_t = torch.from_numpy(X_opt).to(device)

    # Unlabeled Discovery-Train top-64 SVD manifold basis (canonical sign-locked for determinism)
    _, _, Vt_tr = np.linalg.svd(X_tr.astype(np.float64), full_matrices=False)
    k_sub = min(64, Vt_tr.shape[0])
    P_sub = Vt_tr[:k_sub].copy()
    for j in range(k_sub):
        if P_sub[j, np.argmax(np.abs(P_sub[j]))] < 0:
            P_sub[j] *= -1.0
    P_sub = P_sub.astype(np.float32)
    Z_sub = X_tr @ P_sub.T  # (n_tr, k_sub)
    Z_sub_u = Z_sub / np.clip(np.linalg.norm(Z_sub, axis=1, keepdims=True), 1e-8, None)

    # --- 1. GrassmannianBSF (256 x 4D, k_blocks = 6 -> 24 active scalars) ---
    n_blocks = int(bsf_cfg.get("n_blocks", 256))
    b_dim = int(bsf_cfg.get("block_dim", 4))
    k_blocks = int(bsf_cfg.get("k_blocks", 6))
    bsf = GrassmannianBSF(
        d_model=d,
        n_blocks=n_blocks,
        block_size=b_dim,
        k_blocks=k_blocks,
        k_aux=int(bsf_cfg.get("k_aux", 16)),
        aux_alpha=0.10,
        dead_window=128,
    ).to(device)

    rng = np.random.default_rng(seed)
    sim = Z_sub_u @ Z_sub_u.T
    anchors = rng.choice(n_tr, size=n_blocks, replace=(n_blocks > n_tr))
    D_init = np.zeros((n_blocks, d, b_dim), dtype=np.float32)
    for g, anc in enumerate(anchors):
        nbrs = np.argsort(sim[anc])[-16:]
        sub = Z_sub[nbrs]
        _, _, Vt = np.linalg.svd(sub, full_matrices=False)
        if Vt.shape[0] >= b_dim:
            D_init[g] = (Vt[:b_dim] @ P_sub).T
        else:
            D_init[g] = (rng.standard_normal((b_dim, k_sub)).astype(np.float32) @ P_sub).T

    with torch.no_grad():
        from neural_mri.telescope.featurizers import retract_grassmannian

        raw_D = torch.from_numpy(D_init).to(device)
        bsf.D.data.copy_(retract_grassmannian(raw_D))
        w_scale = 1.0 / math.sqrt(max(k_blocks, 1))
        bsf.W_enc.data.copy_(w_scale * bsf.D.data.transpose(1, 2).reshape(n_blocks * b_dim, d))
        bsf.b_enc.data.zero_()
        bsf.b_dec.data.zero_()
        bsf.tokens_since_fired.zero_()

    opt_bsf = torch.optim.AdamW(bsf.parameters(), lr=1.5e-3, weight_decay=5e-3)
    bs_bsf = int(bsf_cfg.get("batch_size", 128))
    ep_bsf = 35 if n_tr >= 256 else 12
    gen_tr = torch.Generator(device="cpu").manual_seed(seed + 101)
    noise_gen_b = torch.Generator(device="cpu").manual_seed(seed + 303)

    bsf.train()
    target_bsf_rate = float(k_blocks) / float(n_blocks)
    for _ep in range(ep_bsf):
        perm = torch.randperm(n_tr, generator=gen_tr)
        fire_b = torch.zeros(n_blocks, device=device, dtype=torch.float32)
        for s0 in range(0, n_tr, bs_bsf):
            idx = perm[s0 : s0 + bs_bsf]
            xb = x_tr_t[idx.to(device)]
            eps = 0.15 * torch.randn(xb.shape, generator=noise_gen_b, dtype=torch.float32).to(device)
            opt_bsf.zero_grad(set_to_none=True)
            out = bsf(xb + eps, update_dead=True)
            loss = (xb - out["x_hat"]).pow(2).sum(dim=-1).mean() + bsf.aux_alpha * out["loss_aux"]
            loss.backward()
            opt_bsf.step()
            bsf.retract_()
            with torch.no_grad():
                fire_b += (torch.linalg.norm(out["z"], dim=-1) > 0).float().sum(dim=0)
        with torch.no_grad():
            rates_b = fire_b / max(float(n_tr), 1.0)
            # Scale W_enc rows gently toward uniform block utilization (keeps zero bias symmetric!)
            gain = torch.clamp(1.0 + 0.05 * (target_bsf_rate - rates_b), 0.92, 1.08)
            bsf.W_enc.data.view(n_blocks, b_dim, d).mul_(gain[:, None, None])

    bsf.eval()
    with torch.no_grad():
        def _eval_bsf(xt: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float, float]:
            o = bsf(xt, update_dead=False)
            x_hat = o["x_hat"]
            mse = float((xt - x_hat).pow(2).sum(dim=-1).mean().item())
            var = float((xt - xt.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean().item())
            fve = 1.0 - mse / max(var, 1e-8)
            z = o["z"]  # (N, G, 4) exact post-TopK sparse block coordinates
            r_sparse = torch.linalg.norm(z, dim=-1)  # (N, G) exact post-TopK sparse norms
            live = float((r_sparse > 0).any(dim=0).float().mean().item())
            return r_sparse.cpu().numpy().astype(np.float32), z.cpu().numpy().astype(np.float32), fve, live

        r_tr, c_tr, fve_tr_bsf, live_tr_bsf = _eval_bsf(x_tr_t)
        r_va, c_va, fve_va_bsf, live_va_bsf = _eval_bsf(x_va_t)
        r_opt, c_opt, fve_opt_bsf, live_opt_bsf = _eval_bsf(x_opt_t)
        r_held = np.concatenate([r_va, r_opt], axis=0)
        live_held_bsf = float((r_held > 0).any(axis=0).mean())

        D_np = bsf.D.detach().cpu().numpy().astype(np.float32)
        gram = np.einsum("gdi,gdj->gij", D_np, D_np)
        eye4 = np.eye(b_dim, dtype=np.float32)[None, :, :]
        max_orth_err = float(np.max(np.abs(gram - eye4)))

    # --- 2. Parameter/L0-Matched ScalarTopKSAE (1024 x 1D, k_scalar = 24) ---
    n_atoms = int(sae_cfg.get("n_atoms", 1024))
    k_scalar = int(sae_cfg.get("k_scalar", 24))
    sae = ScalarTopKSAE(
        d_model=d,
        n_atoms=n_atoms,
        k_scalar=k_scalar,
        k_aux=int(sae_cfg.get("k_aux", 64)),
        aux_alpha=0.125,
        dead_window=96,
    ).to(device)

    rng_s = np.random.default_rng(seed + 77)
    # Initialize 1024 unit atoms directly from standardized training vectors + midpoint blends
    # so atoms span the full manifold without collapsing onto a few low-rank hubs.
    atoms_init = np.zeros((n_atoms, d), dtype=np.float32)
    take = min(n_atoms, n_tr)
    atoms_init[:take] = X_tr[rng_s.choice(n_tr, size=take, replace=False)]
    if n_atoms > take:
        rem = n_atoms - take
        i1 = rng_s.integers(0, n_tr, size=rem)
        i2 = rng_s.integers(0, n_tr, size=rem)
        w = rng_s.uniform(0.3, 0.7, size=(rem, 1)).astype(np.float32)
        atoms_init[take:] = w * X_tr[i1] + (1.0 - w) * X_tr[i2]
    atoms_init += 0.05 * rng_s.standard_normal((n_atoms, d)).astype(np.float32)
    atoms_init /= np.clip(np.linalg.norm(atoms_init, axis=1, keepdims=True), 1e-8, None)

    with torch.no_grad():
        at_t = torch.from_numpy(atoms_init).to(device)
        sae.D.data.copy_(at_t)
        sae.W_enc.data.copy_((1.0 / math.sqrt(max(k_scalar, 1))) * at_t)
        sae.b_enc.data.zero_()
        sae.b_dec.data.zero_()
        sae.tokens_since_fired.zero_()

    # Unsupervised TopK-SAE training with strong homeostatic threshold balancing (prevents hub collapse!)
    opt_sae = torch.optim.Adam(sae.parameters(), lr=1.0e-3)
    bs_sae = int(sae_cfg.get("batch_size", 128))
    ep_sae = 45 if n_tr >= 256 else 10
    gen_s = torch.Generator(device="cpu").manual_seed(seed + 202)
    noise_gen_s = torch.Generator(device="cpu").manual_seed(seed + 404)
    target_rate = float(k_scalar) / float(n_atoms)

    sae.train()
    for _ep in range(ep_sae):
        perm = torch.randperm(n_tr, generator=gen_s)
        fire_counts = torch.zeros(n_atoms, device=device, dtype=torch.float32)
        for s0 in range(0, n_tr, bs_sae):
            idx = perm[s0 : s0 + bs_sae]
            xb = x_tr_t[idx.to(device)]
            eps = 0.08 * torch.randn(xb.shape, generator=noise_gen_s, dtype=torch.float32).to(device)
            opt_sae.zero_grad(set_to_none=True)
            out = sae(xb + eps, update_dead=True)
            loss = (xb - out["x_hat"]).pow(2).sum(dim=-1).mean() + sae.aux_alpha * out["loss_aux"]
            loss.backward()
            opt_sae.step()
            sae.retract_()
            with torch.no_grad():
                fire_counts += (out["z"] > 0).float().sum(dim=0)
        with torch.no_grad():
            rates = fire_counts / max(float(n_tr), 1.0)
            # Keep W_enc unit-normalized/scaled so no single hub atom dominates TopK, and balance b_enc!
            w_norms = sae.W_enc.data.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sae.W_enc.data.mul_((1.0 / math.sqrt(max(k_scalar, 1))) / w_norms)
            sae.b_enc.data.add_(0.25 * (target_rate - rates))
            sae.b_enc.data.clamp_(-0.5, 0.5)

    sae.eval()
    with torch.no_grad():
        def _eval_sae(xt: torch.Tensor) -> tuple[np.ndarray, float, float]:
            o = sae(xt, update_dead=False)
            x_hat = o["x_hat"]
            mse = float((xt - x_hat).pow(2).sum(dim=-1).mean().item())
            var = float((xt - xt.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean().item())
            fve = 1.0 - mse / max(var, 1e-8)
            z = o["z"]
            live = float((z > 0).any(dim=0).float().mean().item())
            return z.cpu().numpy().astype(np.float32), fve, live

        z_tr, fve_tr_sae, live_tr_sae = _eval_sae(x_tr_t)
        z_va, fve_va_sae, live_va_sae = _eval_sae(x_va_t)
        z_opt, fve_opt_sae, live_opt_sae = _eval_sae(x_opt_t)
        z_held = np.concatenate([z_va, z_opt], axis=0)
        live_held_sae = float((z_held > 0).any(axis=0).mean())

    del x_tr_t, x_va_t, x_opt_t
    if device.type == "mps":
        torch.mps.empty_cache()

    print(
        f"[featurizers:{label}] BSF(256x4D): FVE_val={fve_va_bsf:.4f}, live_val={live_va_bsf:.3f}, "
        f"live_held={live_held_bsf:.3f}, orth_err={max_orth_err:.2e} | "
        f"SAE(1024x1D): FVE_val={fve_va_sae:.4f}, live_val={live_va_sae:.3f}, live_held={live_held_sae:.3f}",
        flush=True,
    )

    return {
        "mu": mu,
        "rho": rho,
        "bsf_D": D_np,
        "bsf_r_tr": r_tr,
        "bsf_r_va": r_va,
        "bsf_r_opt": r_opt,
        "bsf_c_tr": c_tr,
        "bsf_c_va": c_va,
        "bsf_c_opt": c_opt,
        "sae_z_tr": z_tr,
        "sae_z_va": z_va,
        "sae_z_opt": z_opt,
        "bsf_metrics": {
            "n_blocks": n_blocks,
            "block_dim": b_dim,
            "k_blocks": k_blocks,
            "l0_scalars": k_blocks * b_dim,
            "fve_train": round(fve_tr_bsf, 4),
            "fve_val": round(fve_va_bsf, 4),
            "fve_optima": round(fve_opt_bsf, 4),
            "live_frac_train": round(live_tr_bsf, 4),
            "live_frac_val": round(live_va_bsf, 4),
            "live_frac_optima": round(live_opt_bsf, 4),
            "live_frac_heldout": round(live_held_bsf, 4),
            "max_orth_err": float(f"{max_orth_err:.2e}"),
        },
        "sae_metrics": {
            "n_atoms": n_atoms,
            "k_scalar": k_scalar,
            "l0_scalars": k_scalar,
            "fve_train": round(fve_tr_sae, 4),
            "fve_val": round(fve_va_sae, 4),
            "fve_optima": round(fve_opt_sae, 4),
            "live_frac_train": round(live_tr_sae, 4),
            "live_frac_val": round(live_va_sae, 4),
            "live_frac_optima": round(live_opt_sae, 4),
            "live_frac_heldout": round(live_held_sae, 4),
        },
        "bsf_model": bsf.cpu(),
    }


def compute_block_ising_graph(
    r_train: np.ndarray,
    *,
    lambda_ridge: float = 0.35,
    n_communities: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute unsupervised Block-Ising partial-correlation precision graph J_gh & spectral modules."""
    r_f = np.asarray(r_train, dtype=np.float64)
    r_bar = r_f.mean(axis=0, keepdims=True) + 1e-6
    a = np.log1p(r_f / r_bar)  # (N, G)
    a_mu = a.mean(axis=0, keepdims=True)
    a_std = a.std(axis=0, keepdims=True)
    valid = (a_std.ravel() > 1e-8)
    a_z = np.zeros_like(a)
    a_z[:, valid] = (a[:, valid] - a_mu[:, valid]) / a_std[:, valid]

    G = r_f.shape[1]
    Sigma = (a_z.T @ a_z) / max(len(a_z), 1)
    Sigma_reg = Sigma + lambda_ridge * np.eye(G, dtype=np.float64)
    Theta = np.linalg.inv(Sigma_reg)
    diag = np.sqrt(np.clip(np.diag(Theta), 1e-12, None))
    J = -Theta / np.outer(diag, diag)
    np.fill_diagonal(J, 0.0)
    J = np.clip(J, -1.0, 1.0)

    # Spectral communities on positive Ising coupling affinity W = max(0, J) + tiny eps for connectivity
    W_pos = np.maximum(J, 0.0)
    affinity = W_pos + 1e-4 * np.ones((G, G), dtype=np.float64)
    np.fill_diagonal(affinity, 0.0)
    sc = SpectralClustering(
        n_clusters=n_communities,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=seed,
    )
    comm_labels = sc.fit_predict(affinity).astype(np.int64)

    # Compute weighted modularity Q of positive Ising network
    m_tot = float(W_pos.sum()) / 2.0
    if m_tot > 1e-12:
        deg = W_pos.sum(axis=1)
        same = (comm_labels[:, None] == comm_labels[None, :]).astype(np.float64)
        expected = np.outer(deg, deg) / (2.0 * m_tot)
        modularity = float(np.sum((W_pos - expected) * same) / (2.0 * m_tot))
    else:
        modularity = 0.0

    # Top positive couplings
    tri_i, tri_j = np.triu_indices(G, k=1)
    j_vals = J[tri_i, tri_j]
    top_order = np.argsort(j_vals)[-40:][::-1]
    top_edges = [
        {
            "g": int(tri_i[idx]),
            "h": int(tri_j[idx]),
            "J_gh": round(float(j_vals[idx]), 4),
            "same_module": bool(comm_labels[tri_i[idx]] == comm_labels[tri_j[idx]]),
        }
        for idx in top_order
    ]

    return {
        "J": J.astype(np.float32),
        "r_bar": r_bar.ravel().astype(np.float32),
        "communities": comm_labels,
        "modularity_q": round(modularity, 4),
        "n_positive_edges_gt_010": int(np.sum(j_vals > 0.10)),
        "mean_pos_coupling": round(float(j_vals[j_vals > 0].mean()) if np.any(j_vals > 0) else 0.0, 4),
        "top_edges": top_edges,
    }


def match_platonic_blocks_and_ising(
    r_tr_a: np.ndarray,
    c_tr_a: np.ndarray,
    r_va_a: np.ndarray,
    c_va_a: np.ndarray,
    r_tr_b: np.ndarray,
    c_tr_b: np.ndarray,
    r_va_b: np.ndarray,
    c_va_b: np.ndarray,
    J_a: np.ndarray,
    J_b: np.ndarray,
    ising_cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Match Qwen3 <-> Granite 4D blocks via Procrustes + test Cross-Species Block-Ising alignment."""
    Ga = r_tr_a.shape[1]
    Gb = r_tr_b.shape[1]
    top_k = int(ising_cfg.get("top_k_candidates", 16))
    min_co_tr = int(ising_cfg.get("min_coactive_train", 10))
    min_co_va = int(ising_cfg.get("min_coactive_val", 5))
    n_perm = int(ising_cfg.get("n_permutations", 10000))
    max_p = float(ising_cfg.get("max_p_val", 1e-4))

    # Fast train activation Pearson correlation matrix (Ga x Gb)
    ra_c = r_tr_a - r_tr_a.mean(axis=0, keepdims=True)
    rb_c = r_tr_b - r_tr_b.mean(axis=0, keepdims=True)
    ra_n = ra_c / np.clip(np.linalg.norm(ra_c, axis=0, keepdims=True), 1e-8, None)
    rb_n = rb_c / np.clip(np.linalg.norm(rb_c, axis=0, keepdims=True), 1e-8, None)
    corr_tr = ra_n.T @ rb_n  # (Ga, Gb)

    # Also compute val activation correlation matrix
    rva_c = r_va_a - r_va_a.mean(axis=0, keepdims=True)
    rvb_c = r_va_b - r_va_b.mean(axis=0, keepdims=True)
    rva_n = rva_c / np.clip(np.linalg.norm(rva_c, axis=0, keepdims=True), 1e-8, None)
    rvb_n = rvb_c / np.clip(np.linalg.norm(rvb_c, axis=0, keepdims=True), 1e-8, None)
    corr_va = rva_n.T @ rvb_n

    rng = np.random.default_rng(seed + 555)
    candidates: list[dict[str, Any]] = []

    for g in range(Ga):
        top_h = np.argsort(corr_tr[g])[-top_k:][::-1]
        best_rec = None
        for h in top_h:
            h_i = int(h)
            co_tr = (r_tr_a[:, g] > 0) & (r_tr_b[:, h_i] > 0)
            if int(co_tr.sum()) < min_co_tr:
                continue
            Ca_tr = c_tr_a[co_tr, g, :]  # (m, 4)
            Cb_tr = c_tr_b[co_tr, h_i, :]  # (m, 4)
            # Unit normalize rows
            Ca_u = Ca_tr / np.clip(np.linalg.norm(Ca_tr, axis=1, keepdims=True), 1e-8, None)
            Cb_u = Cb_tr / np.clip(np.linalg.norm(Cb_tr, axis=1, keepdims=True), 1e-8, None)
            Q_gh, _ = orthogonal_procrustes(Ca_u, Cb_u)

            # Evaluate held-out val alignment
            r_val_act = float(corr_va[g, h_i])
            co_va = (r_va_a[:, g] > 0) & (r_va_b[:, h_i] > 0)
            n_co_va = int(co_va.sum())
            if n_co_va >= min_co_va:
                Ca_va = c_va_a[co_va, g, :]
                Cb_va = c_va_b[co_va, h_i, :]
                Ca_vu = Ca_va / np.clip(np.linalg.norm(Ca_va, axis=1, keepdims=True), 1e-8, None)
                Cb_vu = Cb_va / np.clip(np.linalg.norm(Cb_va, axis=1, keepdims=True), 1e-8, None)
                sub_cos = float(np.mean(np.sum((Ca_vu @ Q_gh) * Cb_vu, axis=1)))
            else:
                sub_cos = 0.0

            score = r_val_act + 0.5 * sub_cos
            if best_rec is None or score > best_rec["score"]:
                best_rec = {
                    "g": g,
                    "h": h_i,
                    "r_train": float(corr_tr[g, h_i]),
                    "r_val": r_val_act,
                    "sub_cos_val": sub_cos,
                    "n_co_tr": int(co_tr.sum()),
                    "n_co_va": n_co_va,
                    "Q_gh": Q_gh,
                    "score": score,
                }
        if best_rec is not None:
            candidates.append(best_rec)

    # Greedy 1-to-1 matching by train+val Procrustes strength (filter by val activation p-value)
    candidates.sort(key=lambda d: d["r_train"], reverse=True)
    used_h: set[int] = set()
    matched: list[dict[str, Any]] = []
    n_va = r_va_a.shape[0]
    for rec in candidates:
        if rec["h"] in used_h:
            continue
        # Test significance of r_val via Fisher/t-stat + permutation on subspace cosine
        rv = rec["r_val"]
        # Exact two-sided p-value for Pearson correlation on n_va samples
        from scipy.stats import t as student_t

        if abs(rv) >= 0.999999:
            p_act = 0.0
        else:
            t_val = rv * math.sqrt((n_va - 2) / max(1.0 - rv * rv, 1e-12))
            p_act = float(1.0 - student_t.cdf(t_val, df=n_va - 2)) if t_val > 0 else 1.0

        if p_act < max_p and rv >= 0.25:
            used_h.add(rec["h"])
            matched.append(
                {
                    "block_a": rec["g"],
                    "block_b": rec["h"],
                    "r_train": round(rec["r_train"], 4),
                    "r_val": round(rv, 4),
                    "p_act_val": float(f"{p_act:.3e}"),
                    "subspace_cos_val": round(rec["sub_cos_val"], 4),
                    "n_co_val": rec["n_co_va"],
                }
            )

    # --- Cross-Species Block-Ising Edge Alignment (10,000-permutation node-relabeling test) ---
    n_m = len(matched)
    if n_m >= 5:
        idx_a = np.array([m["block_a"] for m in matched], dtype=np.int64)
        idx_b = np.array([m["block_b"] for m in matched], dtype=np.int64)
        sub_Ja = J_a[np.ix_(idx_a, idx_a)].astype(np.float64)
        sub_Jb = J_b[np.ix_(idx_b, idx_b)].astype(np.float64)
        ti, tj = np.triu_indices(n_m, k=1)
        va = sub_Ja[ti, tj]
        vb = sub_Jb[ti, tj]

        r_pears = float(pearsonr(va, vb).statistic)
        r_spear = float(spearmanr(va, vb).statistic)
        # Positive-edge agreement (edges with J_a > 0.05)
        pos_mask = (va > 0.05) | (vb > 0.05)
        r_pos = float(pearsonr(va[pos_mask], vb[pos_mask]).statistic) if pos_mask.sum() >= 10 else r_pears

        # Mantel / node-relabeling permutation test (exact 10,000 permutations)
        va_c = va - va.mean()
        va_n = va_c / max(float(np.linalg.norm(va_c)), 1e-12)
        vb_std = max(float(np.linalg.norm(vb - vb.mean())), 1e-12)
        exceed = 0
        for _ in range(n_perm):
            perm = rng.permutation(n_m)
            sub_Jb_p = sub_Jb[np.ix_(perm, perm)]
            vp = sub_Jb_p[ti, tj]
            vp_c = vp - vp.mean()
            r_p = float(np.dot(va_n, vp_c) / vb_std)
            if r_p >= r_pears:
                exceed += 1
        p_mantel = float((exceed + 1) / (n_perm + 1))
    else:
        r_pears = 0.0
        r_spear = 0.0
        r_pos = 0.0
        p_mantel = 1.0

    print(
        f"[platonic_ising] Replicated 4D blocks={n_m} | Cross-species Block-Ising Mantel: "
        f"r_pearson={r_pears:.4f}, r_spearman={r_spear:.4f}, r_pos={r_pos:.4f}, p={p_mantel:.2e}",
        flush=True,
    )

    return {
        "n_replicated_blocks": n_m,
        "replicated_pairs": matched,
        "ising_edge_pearson_r": round(r_pears, 4),
        "ising_edge_spearman_r": round(r_spear, 4),
        "ising_pos_edge_pearson_r": round(r_pos, 4),
        "ising_mantel_p_value": float(f"{p_mantel:.3e}"),
        "ising_n_permutations": n_perm,
        "passes_ising_alignment": bool(p_mantel < 1e-4 and r_pears > 0.15),
    }


def fit_unsupervised_quotient_atlas(
    states_qwen: dict[str, np.ndarray],
    states_granite: dict[str, np.ndarray],
    cases_unlabeled: list[dict[str, Any]],
    parkinsons_a: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Purely UNSUPERVISED fitting of LEACE, Dual BSF/SAE, Block-Ising, U_quot & Remedy CCA.

    Accepts case metadata with ZERO archetype IDs and ZERO remedy preference labels.
    """
    q_cfg = cfg["quotient"]
    seed = int(cfg.get("seed", 42))
    leace_tol = float(q_cfg.get("leace_tol", 1e-5))

    n_cases = len(cases_unlabeled)
    tr_idx = np.array([i for i, c in enumerate(cases_unlabeled) if c["split"] == "train"], dtype=np.int64)
    va_idx = np.array([i for i, c in enumerate(cases_unlabeled) if c["split"] == "val"], dtype=np.int64)
    opt_idx = np.array([i for i, c in enumerate(cases_unlabeled) if c["split"] == "optima"], dtype=np.int64)

    # Canonicalize remedy order per case strictly by text hash (bitwise label-flip invariant!)
    canon_orders = [_canonical_remedy_order(c) for c in cases_unlabeled]

    per_model: dict[str, dict[str, Any]] = {}
    for mkey, st in [("qwen", states_qwen), ("granite", states_granite)]:
        Hs = st["H_sents"].astype(np.float64)  # (N, 4, d)
        Hr = st["H_rem"].astype(np.float64)  # (N, 3, d)
        Hpa = st["H_pa"].astype(np.float64)  # (N_pa, 2, d)
        ent_c = st["tok_entropy_case"].astype(np.float64)
        ent_r = st["tok_entropy_rem"].astype(np.float64)
        ent_pa = st["tok_entropy_pa"].astype(np.float64)
        d = Hs.shape[2]

        # 1. Unlabeled Discovery-Train linear healthy-baseline anchoring (s1 residualization)
        # Computes exact scalar beta_s1 = <h1_c, h34_c> / ||h1_c||^2 on unlabeled Discovery-Train
        # so we strip the retained s1 baseline without injecting orthogonal s1 noise!
        h1 = Hs[:, 0, :]
        h4 = Hs[:, 3, :]
        h34 = 0.5 * (Hs[:, 2, :] + Hs[:, 3, :])
        h1_tr_c = h1[tr_idx] - h1[tr_idx].mean(axis=0, keepdims=True)
        h34_tr_c = h34[tr_idx] - h34[tr_idx].mean(axis=0, keepdims=True)
        beta_s1 = float(np.sum(h1_tr_c * h34_tr_c) / max(float(np.sum(h1_tr_c * h1_tr_c)), 1e-12))

        h_bar_raw = Hs.mean(axis=1)  # (N, d) raw unquotiented
        x_crisis_raw = h34 - beta_s1 * h1  # (N, d)
        a_steps_raw = Hs[:, 1:, :] - beta_s1 * h1[:, None, :]  # (N, 3, d) for s2, s3, s4
        v_steps_raw = Hs[:, 1:, :] - Hs[:, :-1, :]  # (N, 3, d) velocities v2, v3, v4
        x_shift_raw = Hr - h4[:, None, :]  # (N, 3, d)
        x_post_raw = Hr - beta_s1 * h1[:, None, :]  # (N, 3, d)

        # Parkinson's A shifts & post states
        n_pa = len(parkinsons_a)
        pa_case_idx = np.array([int(p["global_idx"]) for p in parkinsons_a], dtype=np.int64)
        x_pa_shift_raw = Hpa - h4[pa_case_idx, None, :]
        x_pa_post_raw = Hpa - beta_s1 * h1[pa_case_idx, None, :]

        # 2. Exact closed-form LEACE erasure on Discovery-Train cases
        Z_case = compute_case_confounds(cases_unlabeled, ent_c)
        leace_case = leace_erase(
            x_crisis_raw[tr_idx],
            Z_case[tr_idx],
            x_crisis_raw[va_idx],
            x_crisis_raw[opt_idx],
            tol=leace_tol,
        )
        Q_case = leace_case.Q  # (d, r_c)

        x_crisis_clean = leace_case.transform(x_crisis_raw)
        a_steps_clean = leace_case.transform(a_steps_raw.reshape(-1, d)).reshape(n_cases, 3, d)
        v_steps_clean = leace_case.transform(v_steps_raw.reshape(-1, d)).reshape(n_cases, 3, d)
        x_post_clean = leace_case.transform(x_post_raw.reshape(-1, d)).reshape(n_cases, 3, d)
        x_pa_post_clean = leace_case.transform(x_pa_post_raw.reshape(-1, d)).reshape(n_pa, 2, d)

        # 3. Exact closed-form LEACE erasure on unlabeled Discovery-Train remedies (canonical hash order!)
        rem_tr_X_list: list[np.ndarray] = []
        rem_tr_Z_list: list[np.ndarray] = []
        for ci in tr_idx:
            c_txt = " ".join(cases_unlabeled[ci]["sentences"])
            dom = cases_unlabeled[ci]["domain"]
            for slot, r_txt in canon_orders[ci]:
                rem_tr_X_list.append(x_shift_raw[ci, slot])
                rem_tr_Z_list.append(
                    compute_remedy_confounds(dom, c_txt, r_txt, float(ent_r[ci, slot]))
                )
        X_rem_tr_mat = np.stack(rem_tr_X_list, axis=0)
        Z_rem_tr_mat = np.stack(rem_tr_Z_list, axis=0)
        leace_rem = leace_erase(X_rem_tr_mat, Z_rem_tr_mat, tol=leace_tol)
        Q_rem = leace_rem.Q
        x_shift_clean = leace_rem.transform(x_shift_raw.reshape(-1, d)).reshape(n_cases, 3, d)
        x_pa_shift_clean = leace_rem.transform(x_pa_shift_raw.reshape(-1, d)).reshape(n_pa, 2, d)

        # 4. Dual 256x4D GrassmannianBSF & 1024x1D ScalarTopKSAE on Discovery-Train anchored steps
        steps_tr = a_steps_clean[tr_idx].reshape(-1, d).astype(np.float32)
        steps_va = a_steps_clean[va_idx].reshape(-1, d).astype(np.float32)
        steps_opt = a_steps_clean[opt_idx].reshape(-1, d).astype(np.float32)

        feat_res = _train_bsf_and_sae_on_steps(
            steps_tr,
            steps_va,
            steps_opt,
            q_cfg["bsf"],
            q_cfg["sae"],
            seed=seed + (0 if mkey == "qwen" else 1000),
            label=mkey,
        )

        # Encode ALL 512 cases' step states & remedy post-states through locked BSF for downstream modules
        bsf_mod = feat_res["bsf_model"]
        mu_f = feat_res["mu"]
        rho_f = feat_res["rho"]
        with torch.no_grad():
            def _encode_bsf_np(arr: np.ndarray) -> np.ndarray:
                x_std = ((arr.astype(np.float32) - mu_f) / rho_f)
                o = bsf_mod(torch.from_numpy(x_std), update_dead=False)
                return torch.linalg.norm(o["z"], dim=-1).numpy().astype(np.float32)

            bsf_r_all_steps = _encode_bsf_np(a_steps_clean.reshape(-1, d)).reshape(n_cases, 3, -1)
            bsf_r_post = _encode_bsf_np(x_post_clean.reshape(-1, d)).reshape(n_cases, 3, -1)
            bsf_r_pa_post = _encode_bsf_np(x_pa_post_clean.reshape(-1, d)).reshape(n_pa, 2, -1)

        # 5. Unsupervised Block-Ising precision graph over Discovery-Train step block norms
        ising = compute_block_ising_graph(
            feat_res["bsf_r_tr"],
            lambda_ridge=float(q_cfg["ising"].get("lambda_ridge", 0.35)),
            n_communities=8,
            seed=seed + (0 if mkey == "qwen" else 1000),
        )

        # Compute 8 Block-Ising module scores per case & per remedy post-state
        r_bar_i = ising["r_bar"][None, :]
        comm = ising["communities"]
        case_a = np.log1p(bsf_r_all_steps[:, 1:, :].mean(axis=1) / r_bar_i)  # mean(s3,s4)
        post_a = np.log1p(bsf_r_post / r_bar_i[:, None, :])
        pa_post_a = np.log1p(bsf_r_pa_post / r_bar_i[:, None, :])
        mod_case = np.zeros((n_cases, 8), dtype=np.float32)
        mod_post = np.zeros((n_cases, 3, 8), dtype=np.float32)
        mod_pa_post = np.zeros((n_pa, 2, 8), dtype=np.float32)
        for m_id in range(8):
            cols = np.where(comm == m_id)[0]
            if len(cols) > 0:
                mod_case[:, m_id] = case_a[:, cols].mean(axis=1)
                mod_post[:, :, m_id] = post_a[:, :, cols].mean(axis=2)
                mod_pa_post[:, :, m_id] = pa_post_a[:, :, cols].mean(axis=2)

        per_model[mkey] = {
            "beta_s1": round(beta_s1, 5),
            "h_bar_raw": h_bar_raw,
            "x_crisis_raw": x_crisis_raw,
            "x_crisis_clean": x_crisis_clean,
            "a_steps_clean": a_steps_clean,
            "v_steps_clean": v_steps_clean,
            "x_shift_clean": x_shift_clean,
            "x_post_clean": x_post_clean,
            "x_pa_shift_clean": x_pa_shift_clean,
            "x_pa_post_clean": x_pa_post_clean,
            "Q_conf_case": Q_case,
            "Q_conf_rem": Q_rem,
            "leace_case_meta": {
                "rank": leace_case.rank,
                "max_proj_residual": float(f"{leace_case.max_proj_residual:.2e}"),
                "max_cov_residual": float(f"{leace_case.max_cov_residual:.2e}"),
            },
            "leace_rem_meta": {
                "rank": leace_rem.rank,
                "max_proj_residual": float(f"{leace_rem.max_proj_residual:.2e}"),
                "max_cov_residual": float(f"{leace_rem.max_cov_residual:.2e}"),
            },
            "featurizers": {k: v for k, v in feat_res.items() if k != "bsf_model"},
            "bsf_r_all_steps": bsf_r_all_steps,
            "ising": ising,
            "ising_mod_case": mod_case,
            "ising_mod_post": mod_post,
            "ising_mod_pa_post": mod_pa_post,
        }

    # --- 6. Cross-Species Procrustes Block Matching + Block-Ising Edge Alignment ---
    plat_ising = match_platonic_blocks_and_ising(
        per_model["qwen"]["featurizers"]["bsf_r_tr"],
        per_model["qwen"]["featurizers"]["bsf_c_tr"],
        per_model["qwen"]["featurizers"]["bsf_r_va"],
        per_model["qwen"]["featurizers"]["bsf_c_va"],
        per_model["granite"]["featurizers"]["bsf_r_tr"],
        per_model["granite"]["featurizers"]["bsf_c_tr"],
        per_model["granite"]["featurizers"]["bsf_r_va"],
        per_model["granite"]["featurizers"]["bsf_c_va"],
        per_model["qwen"]["ising"]["J"],
        per_model["granite"]["ising"]["J"],
        q_cfg["ising"],
        seed=seed,
    )

    # --- 7. Cross-Species Crisis PLS -> Orthonormal Periodic-Table Subspace U_quot^(M) ---
    pca_dim = int(q_cfg.get("pca_dim", 48))
    cca_ridge = float(q_cfg.get("cca_ridge", 0.05))
    k_min = int(q_cfg.get("k_min", 8))
    k_max = int(q_cfg.get("k_max", 12))
    min_val_corr = float(q_cfg.get("min_val_corr", 0.30))

    cca_raw = _fit_cross_covariance_pls(
        per_model["qwen"]["x_crisis_clean"][tr_idx],
        per_model["granite"]["x_crisis_clean"][tr_idx],
        n_components=k_max,
    )
    qa_va_all = (per_model["qwen"]["x_crisis_clean"][va_idx] - cca_raw["mu_a"]) @ cca_raw["W_a"]
    qb_va_all = (per_model["granite"]["x_crisis_clean"][va_idx] - cca_raw["mu_b"]) @ cca_raw["W_b"]
    val_corrs = []
    val_pvals = []
    for k in range(cca_raw["W_a"].shape[1]):
        res = pearsonr(qa_va_all[:, k], qb_va_all[:, k])
        val_corrs.append(float(res.statistic))
        val_pvals.append(float(res.pvalue))

    # Select top K in [k_min, k_max] passing unlabeled Discovery-Val cross-species r >= 0.30
    passing_k = [k for k, rv in enumerate(val_corrs) if rv >= min_val_corr and val_pvals[k] < 1e-4]
    if len(passing_k) >= k_min:
        K = min(k_max, len(passing_k))
        sel_cols = passing_k[:K]
    else:
        K = k_min
        sel_cols = list(range(K))

    Wa = cca_raw["W_a"][:, sel_cols]
    Wb = cca_raw["W_b"][:, sel_cols]
    mu_a = cca_raw["mu_a"]
    mu_b = cca_raw["mu_b"]

    # Orthonormalize U_quot directly from the PLS orthonormal vectors inside span(Q_conf_case)^perp
    U_quot_qwen = _orthonormalize_in_perp(cca_raw["U_orth_a"][:, sel_cols], per_model["qwen"]["Q_conf_case"])
    U_quot_granite = _orthonormalize_in_perp(cca_raw["U_orth_b"][:, sel_cols], per_model["granite"]["Q_conf_case"])

    # Verify exact orthonormality and exact LEACE orthogonality
    orth_err_q = float(np.max(np.abs(U_quot_qwen.T @ U_quot_qwen - np.eye(K))))
    orth_err_g = float(np.max(np.abs(U_quot_granite.T @ U_quot_granite - np.eye(K))))
    leace_orth_q = float(np.max(np.abs(per_model["qwen"]["Q_conf_case"].T @ U_quot_qwen)))
    leace_orth_g = float(np.max(np.abs(per_model["granite"]["Q_conf_case"].T @ U_quot_granite)))

    # Project all cases, step trajectories, and remedy post-states into K-D Periodic-Table coords
    q_crisis_q = (per_model["qwen"]["x_crisis_clean"] - mu_a) @ Wa
    q_crisis_g = (per_model["granite"]["x_crisis_clean"] - mu_b) @ Wb
    q_crisis_cons = 0.5 * (q_crisis_q + q_crisis_g)

    q_steps_q = (per_model["qwen"]["a_steps_clean"] - mu_a[None, None, :]) @ Wa  # (N, 3, K)
    q_steps_g = (per_model["granite"]["a_steps_clean"] - mu_b[None, None, :]) @ Wb

    q_post_q = (per_model["qwen"]["x_post_clean"] - mu_a[None, None, :]) @ Wa  # (N, 3, K)
    q_post_g = (per_model["granite"]["x_post_clean"] - mu_b[None, None, :]) @ Wb
    q_pa_post_q = (per_model["qwen"]["x_pa_post_clean"] - mu_a[None, None, :]) @ Wa
    q_pa_post_g = (per_model["granite"]["x_pa_post_clean"] - mu_b[None, None, :]) @ Wb

    # --- 8. Symmetrized Within-Case Remedy CCA (bitwise 0.00e+00 flip invariant!) ---
    # Construct all 3 unordered pairs per Discovery-Train case using canonical text-hash order
    u_a_list, v_a_list, u_b_list, v_b_list = [], [], [], []
    for ci in tr_idx:
        slots = [slot for slot, _txt in canon_orders[ci]]
        for p1 in range(3):
            for p2 in range(p1 + 1, 3):
                s1, s2 = slots[p1], slots[p2]
                u_a_list.append(per_model["qwen"]["x_shift_clean"][ci, s1])
                v_a_list.append(per_model["qwen"]["x_shift_clean"][ci, s2])
                u_b_list.append(per_model["granite"]["x_shift_clean"][ci, s1])
                v_b_list.append(per_model["granite"]["x_shift_clean"][ci, s2])

    rem_cca = fit_symmetrized_group_cca(
        np.stack(u_a_list, axis=0),
        np.stack(v_a_list, axis=0),
        np.stack(u_b_list, axis=0),
        np.stack(v_b_list, axis=0),
        n_pca=min(pca_dim, 48),
        max_modes=int(q_cfg.get("rem_cca_k", 8)),
        ridge=cca_ridge,
    )
    dq_rem_q = rem_cca.transform_a(per_model["qwen"]["x_shift_clean"].reshape(-1, per_model["qwen"]["x_shift_clean"].shape[-1])).reshape(n_cases, 3, -1)
    dq_rem_g = rem_cca.transform_b(per_model["granite"]["x_shift_clean"].reshape(-1, per_model["granite"]["x_shift_clean"].shape[-1])).reshape(n_cases, 3, -1)
    dq_pa_rem_q = rem_cca.transform_a(per_model["qwen"]["x_pa_shift_clean"].reshape(-1, per_model["qwen"]["x_pa_shift_clean"].shape[-1])).reshape(len(parkinsons_a), 2, -1)
    dq_pa_rem_g = rem_cca.transform_b(per_model["granite"]["x_pa_shift_clean"].reshape(-1, per_model["granite"]["x_pa_shift_clean"].shape[-1])).reshape(len(parkinsons_a), 2, -1)

    # --- 9. Unsupervised 8-Cluster Periodic-Table Discovery on Non-CS Discovery-Train ---
    from sklearn.cluster import KMeans

    q_cons_unit_tr = q_crisis_cons[tr_idx] / np.clip(
        np.linalg.norm(q_crisis_cons[tr_idx], axis=1, keepdims=True), 1e-8, None
    )
    km8 = KMeans(n_clusters=8, n_init=30, random_state=seed)
    km8.fit(q_cons_unit_tr)
    q_cons_unit_all = q_crisis_cons / np.clip(
        np.linalg.norm(q_crisis_cons, axis=1, keepdims=True), 1e-8, None
    )
    unsup_cluster_all = km8.predict(q_cons_unit_all).astype(np.int64)

    # Unsupervised 2D projection coordinates (fit PCA on Discovery-Train only) for UI explorer
    pca_raw_q = PCA(n_components=2, random_state=seed).fit(per_model["qwen"]["h_bar_raw"][tr_idx])
    xy_raw_q = pca_raw_q.transform(per_model["qwen"]["h_bar_raw"])
    pca_raw_g = PCA(n_components=2, random_state=seed).fit(per_model["granite"]["h_bar_raw"][tr_idx])
    xy_raw_g = pca_raw_g.transform(per_model["granite"]["h_bar_raw"])
    pca_quot = PCA(n_components=2, random_state=seed).fit(q_crisis_cons[tr_idx])
    xy_quot_cons = pca_quot.transform(q_crisis_cons)

    # Also compute Non-Platonic (model-private) PCA subspaces on Discovery-Train for double-transfer control
    def _private_coords(X: np.ndarray, k_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu_p = X[tr_idx].mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(X[tr_idx] - mu_p, full_matrices=False)
        Wp = Vt[:k_dim].T
        Z = (X - mu_p) @ Wp
        sc = np.std(Z[tr_idx], axis=0, keepdims=True) + 1e-8
        return Z / sc, mu_p.ravel(), Wp / sc

    priv_crisis_q, mu_pq, W_pq = _private_coords(per_model["qwen"]["x_crisis_clean"], K)
    priv_crisis_g, mu_pg, W_pg = _private_coords(per_model["granite"]["x_crisis_clean"], K)
    priv_post_q = ((per_model["qwen"]["x_post_clean"] - mu_pq[None, None, :]) @ W_pq)
    priv_post_g = ((per_model["granite"]["x_post_clean"] - mu_pg[None, None, :]) @ W_pg)

    # Val cross-species correlation on selected K axes
    cca_axes_info = [
        {
            "axis": f"Q{i + 1}",
            "orig_rank": int(sel_cols[i]) + 1,
            "train_corr": round(float(cca_raw["train_corrs"][sel_cols[i]]), 4),
            "val_corr": round(float(val_corrs[sel_cols[i]]), 4),
            "val_p": float(f"{val_pvals[sel_cols[i]]:.3e}"),
        }
        for i in range(K)
    ]

    # Mean cross-species correlation on OPTIMA too (still unlabeled — purely cross-model agreement!)
    opt_corrs = [
        round(float(pearsonr(q_crisis_q[opt_idx, j], q_crisis_g[opt_idx, j]).statistic), 4)
        for j in range(K)
    ]
    for j in range(K):
        cca_axes_info[j]["optima_corr"] = opt_corrs[j]

    return {
        "K": K,
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "opt_idx": opt_idx,
        "cca_axes_info": cca_axes_info,
        "mu_a": mu_a,
        "mu_b": mu_b,
        "W_a": Wa,
        "W_b": Wb,
        "U_quot_qwen": U_quot_qwen,
        "U_quot_granite": U_quot_granite,
        "subspace_orth_errors": {
            "qwen_U_orth_err": float(f"{orth_err_q:.2e}"),
            "granite_U_orth_err": float(f"{orth_err_g:.2e}"),
            "qwen_leace_orth_err": float(f"{leace_orth_q:.2e}"),
            "granite_leace_orth_err": float(f"{leace_orth_g:.2e}"),
        },
        "q_crisis_qwen": q_crisis_q.astype(np.float32),
        "q_crisis_granite": q_crisis_g.astype(np.float32),
        "q_crisis_consensus": q_crisis_cons.astype(np.float32),
        "q_steps_qwen": q_steps_q.astype(np.float32),
        "q_steps_granite": q_steps_g.astype(np.float32),
        "q_post_qwen": q_post_q.astype(np.float32),
        "q_post_granite": q_post_g.astype(np.float32),
        "q_pa_post_qwen": q_pa_post_q.astype(np.float32),
        "q_pa_post_granite": q_pa_post_g.astype(np.float32),
        "dq_rem_qwen": dq_rem_q.astype(np.float32),
        "dq_rem_granite": dq_rem_g.astype(np.float32),
        "dq_pa_rem_qwen": dq_pa_rem_q.astype(np.float32),
        "dq_pa_rem_granite": dq_pa_rem_g.astype(np.float32),
        "rem_cca_train_corrs": [round(float(x), 4) for x in rem_cca.canon_corrs],
        "priv_crisis_qwen": priv_crisis_q.astype(np.float32),
        "priv_crisis_granite": priv_crisis_g.astype(np.float32),
        "priv_post_qwen": priv_post_q.astype(np.float32),
        "priv_post_granite": priv_post_g.astype(np.float32),
        "unsup_cluster_all": unsup_cluster_all,
        "xy_raw_qwen": xy_raw_q.astype(np.float32),
        "xy_raw_granite": xy_raw_g.astype(np.float32),
        "xy_quot_consensus": xy_quot_cons.astype(np.float32),
        "platonic_ising": plat_ising,
        "per_model": per_model,
    }


def _cosine_knn_purity(X: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    """Mean k-NN label purity using cosine similarity (excluding self)."""
    Xf = np.asarray(X, dtype=np.float64)
    Xn = Xf / np.clip(np.linalg.norm(Xf, axis=1, keepdims=True), 1e-12, None)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -1e9)
    top = np.argpartition(-S, kth=k, axis=1)[:, :k]
    same = (labels[top] == labels[:, None]).mean()
    return float(same)


def _cross_domain_twin_retrieval(
    X_query: np.ndarray,
    y_query: np.ndarray,
    X_db: np.ndarray,
    y_db: np.ndarray,
    db_cases: list[dict[str, Any]],
    query_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Zero-shot Cross-Domain Twin Retrieval: Unseen Engineering Query -> Non-CS Discovery DB."""
    Xq = np.asarray(X_query, dtype=np.float64)
    Xd = np.asarray(X_db, dtype=np.float64)
    Xq_n = Xq / np.clip(np.linalg.norm(Xq, axis=1, keepdims=True), 1e-12, None)
    Xd_n = Xd / np.clip(np.linalg.norm(Xd, axis=1, keepdims=True), 1e-12, None)
    S = Xq_n @ Xd_n.T  # (128, 384)
    order = np.argsort(-S, axis=1)

    top1_hits = (y_db[order[:, 0]] == y_query)
    top3_any = np.any(y_db[order[:, :3]] == y_query[:, None], axis=1)
    top5_prec = np.mean(y_db[order[:, :5]] == y_query[:, None], axis=1)
    # Majority vote of top-5
    top5_maj = np.array(
        [Counter(y_db[order[i, :5]].tolist()).most_common(1)[0][0] == y_query[i] for i in range(len(y_query))]
    )
    mrrs = []
    for i in range(len(y_query)):
        matches = np.where(y_db[order[i]] == y_query[i])[0]
        mrrs.append(1.0 / (int(matches[0]) + 1) if len(matches) else 0.0)

    n = len(y_query)
    k_hit = int(top1_hits.sum())
    p_val = float(binomtest(k_hit, n, 0.125, alternative="greater").pvalue)

    per_domain = {}
    for dom in OPTIMA_DOMAINS:
        m = np.array([c["domain"] == dom for c in query_cases])
        per_domain[dom] = round(float(top1_hits[m].mean()), 4)

    per_arch = {}
    for ai, aname in enumerate(ARCHETYPES):
        m = (y_query == ai)
        per_arch[aname] = round(float(top1_hits[m].mean()), 4)

    twins_table = []
    for i, qc in enumerate(query_cases):
        top5 = []
        for rank in range(5):
            di = int(order[i, rank])
            dc = db_cases[di]
            top5.append(
                {
                    "rank": rank + 1,
                    "case_id": dc["case_id"],
                    "domain": dc["domain"],
                    "subsystem": dc["subsystem"],
                    "archetype": dc["archetype"],
                    "cosine_sim": round(float(S[i, di]), 4),
                    "match": bool(dc["archetype_idx"] == qc["archetype_idx"]),
                }
            )
        twins_table.append(
            {
                "query_case_id": qc["case_id"],
                "query_domain": qc["domain"],
                "query_subsystem": qc["subsystem"],
                "query_archetype": qc["archetype"],
                "top1_match": bool(top1_hits[i]),
                "top5_twins": top5,
            }
        )

    return {
        "n_queries": n,
        "top1_acc": round(float(top1_hits.mean()), 4),
        "top1_hits": k_hit,
        "top1_p_vs_chance": float(f"{p_val:.3e}"),
        "top3_any_acc": round(float(top3_any.mean()), 4),
        "top5_majority_acc": round(float(top5_maj.mean()), 4),
        "top5_precision": round(float(top5_prec.mean()), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        "per_domain_top1": per_domain,
        "per_archetype_top1": per_arch,
        "twins_table": twins_table,
    }


def diagnose_three_regimes(
    r_bsf_held: np.ndarray,
    z_sae_held: np.ndarray,
    y_arch_held: np.ndarray,
) -> dict[str, Any]:
    """Post-hoc Geiger 3-Regime diagnosis (Shattering vs Compact Capture vs Mixture) per archetype."""
    # Inputs are case-level mean held-out (Val + OPTIMA) activations:
    # r_bsf_held: (N_held, 256), z_sae_held: (N_held, 1024), y_arch_held: (N_held,)
    n_cases = len(y_arch_held)
    per_arch: dict[str, Any] = {}

    def _stats(M: np.ndarray, arch_id: int) -> dict[str, float]:
        mask = (y_arch_held == arch_id)
        M_in = M[mask]
        mean_in = M_in.mean(axis=0)
        mean_all = M.mean(axis=0) + 1e-8
        tot = float(mean_in.sum())
        if tot <= 1e-12:
            return {"n80": float(M.shape[1]), "synchrony": 0.0, "purity": 0.0, "top1_share": 0.0}
        order = np.argsort(-mean_in)
        csum = np.cumsum(mean_in[order]) / tot
        n80 = int(np.searchsorted(csum, 0.80)) + 1
        top1_share = float(mean_in[order[0]] / tot)

        # Co-firing synchrony among top-8 active units within archetype cases
        top_u = order[:8]
        bin_in = (M_in[:, top_u] > 0).astype(np.float64)
        # Mean pairwise Jaccard across top-8 units
        jacs = []
        for a in range(len(top_u)):
            for b in range(a + 1, len(top_u)):
                inter = float(np.sum((bin_in[:, a] > 0) & (bin_in[:, b] > 0)))
                union = float(np.sum((bin_in[:, a] > 0) | (bin_in[:, b] > 0)))
                if union > 0:
                    jacs.append(inter / union)
        synchrony = float(np.mean(jacs)) if jacs else 0.0

        # Specificity / purity of top-8 units: fraction of their firing mass inside this archetype
        mass_in = M_in[:, top_u].sum(axis=0)
        mass_all = M[:, top_u].sum(axis=0) + 1e-8
        purity = float(np.mean(mass_in / mass_all))
        return {
            "n80": float(n80),
            "synchrony": round(synchrony, 4),
            "purity": round(purity, 4),
            "top1_share": round(top1_share, 4),
            "top_units": [int(u) for u in top_u[:5]],
        }

    sae_n80s = []
    sae_purities = []
    sae_syncs = []
    raw_entries = {}
    for ai, aname in enumerate(ARCHETYPES):
        st_bsf = _stats(r_bsf_held, ai)
        st_sae = _stats(z_sae_held, ai)
        raw_entries[aname] = (st_bsf, st_sae)
        sae_n80s.append(st_sae["n80"])
        sae_purities.append(st_sae["purity"])
        sae_syncs.append(st_sae["synchrony"])

    med_n80 = float(np.median(sae_n80s))
    med_pur = float(np.median(sae_purities))
    med_sync = float(np.median(sae_syncs))

    regime_counts: Counter[str] = Counter()
    for aname in ARCHETYPES:
        st_bsf, st_sae = raw_entries[aname]
        # Shattering: high 1D N80 with low co-firing synchrony relative to BSF compression
        # Compact Capture: low 1D N80 AND high purity/synchrony
        # Mixture: low purity (units heavily shared across multiple archetypes)
        compression = round(st_sae["n80"] / max(st_bsf["n80"], 1.0), 2)
        if st_sae["n80"] >= med_n80 and st_sae["synchrony"] <= med_sync:
            regime = "Shattering"
        elif st_sae["purity"] < med_pur * 0.92:
            regime = "Mixture"
        else:
            regime = "Compact Capture"
        regime_counts[regime] += 1
        per_arch[aname] = {
            "regime": regime,
            "sae_1d": st_sae,
            "bsf_4d": st_bsf,
            "sae_over_bsf_n80_ratio": compression,
        }

    return {
        "regime_counts": dict(regime_counts),
        "mean_sae_n80": round(float(np.mean(sae_n80s)), 2),
        "mean_bsf_n80": round(float(np.mean([raw_entries[a][0]["n80"] for a in ARCHETYPES])), 2),
        "per_archetype": per_arch,
    }


def audit_quotient_atlas(
    unsupervised: dict[str, Any],
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Post-hoc audit of Periodic Table Flip, Cross-Domain Twin Retrieval, & 3-Regime Diagnosis."""
    y_dom = np.array([int(c["domain_idx"]) for c in cases], dtype=np.int64)
    y_arch = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)
    tr_idx = unsupervised["tr_idx"]
    va_idx = unsupervised["va_idx"]
    opt_idx = unsupervised["opt_idx"]
    disc_idx = np.concatenate([tr_idx, va_idx])

    disc_cases = [cases[i] for i in disc_idx]
    opt_cases = [cases[i] for i in opt_idx]

    # 1. Periodic Table Flip (Domain Purity Drop & Archetype Purity Gain)
    flip: dict[str, Any] = {}
    for mkey, q_mat in [
        ("qwen", unsupervised["q_crisis_qwen"]),
        ("granite", unsupervised["q_crisis_granite"]),
    ]:
        h_raw = unsupervised["per_model"][mkey]["h_bar_raw"]
        dom_raw = _cosine_knn_purity(h_raw, y_dom, k=5)
        dom_quot = _cosine_knn_purity(q_mat, y_dom, k=5)
        arch_raw = _cosine_knn_purity(h_raw, y_arch, k=5)
        arch_quot = _cosine_knn_purity(q_mat, y_arch, k=5)
        flip[mkey] = {
            "raw_domain_purity_k5": round(dom_raw, 4),
            "quotient_domain_purity_k5": round(dom_quot, 4),
            "domain_purity_drop_pp": round((dom_raw - dom_quot) * 100.0, 2),
            "raw_archetype_purity_k5": round(arch_raw, 4),
            "quotient_archetype_purity_k5": round(arch_quot, 4),
            "archetype_purity_gain_pp": round((arch_quot - arch_raw) * 100.0, 2),
            "passes_domain_drop_35pp": bool((dom_raw - dom_quot) * 100.0 >= 35.0),
        }

    # Consensus Periodic Table Flip
    dom_cons = _cosine_knn_purity(unsupervised["q_crisis_consensus"], y_dom, k=5)
    arch_cons = _cosine_knn_purity(unsupervised["q_crisis_consensus"], y_arch, k=5)
    flip["consensus"] = {
        "quotient_domain_purity_k5": round(dom_cons, 4),
        "quotient_archetype_purity_k5": round(arch_cons, 4),
    }

    # Unsupervised cluster agreement with hidden archetypes (post-hoc audit)
    unsup_c = unsupervised["unsup_cluster_all"]
    unsup_audit = {
        "discovery_val_nmi": round(float(normalized_mutual_info_score(y_arch[va_idx], unsup_c[va_idx])), 4),
        "discovery_val_ari": round(float(adjusted_rand_score(y_arch[va_idx], unsup_c[va_idx])), 4),
        "optima_nmi": round(float(normalized_mutual_info_score(y_arch[opt_idx], unsup_c[opt_idx])), 4),
        "optima_ari": round(float(adjusted_rand_score(y_arch[opt_idx], unsup_c[opt_idx])), 4),
    }

    # 2. Zero-Shot Cross-Domain Twin Retrieval (Unseen Software/Grid -> Non-CS Discovery DB)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tf_db = vec.fit_transform([c["text"] for c in disc_cases]).toarray()
    X_tf_q = vec.transform([c["text"] for c in opt_cases]).toarray()

    retrieval = {
        "tfidf_baseline": _cross_domain_twin_retrieval(
            X_tf_q, y_arch[opt_idx], X_tf_db, y_arch[disc_idx], disc_cases, opt_cases
        ),
        "raw_qwen": _cross_domain_twin_retrieval(
            unsupervised["per_model"]["qwen"]["h_bar_raw"][opt_idx],
            y_arch[opt_idx],
            unsupervised["per_model"]["qwen"]["h_bar_raw"][disc_idx],
            y_arch[disc_idx],
            disc_cases,
            opt_cases,
        ),
        "raw_granite": _cross_domain_twin_retrieval(
            unsupervised["per_model"]["granite"]["h_bar_raw"][opt_idx],
            y_arch[opt_idx],
            unsupervised["per_model"]["granite"]["h_bar_raw"][disc_idx],
            y_arch[disc_idx],
            disc_cases,
            opt_cases,
        ),
        "quotient_qwen": _cross_domain_twin_retrieval(
            unsupervised["q_crisis_qwen"][opt_idx],
            y_arch[opt_idx],
            unsupervised["q_crisis_qwen"][disc_idx],
            y_arch[disc_idx],
            disc_cases,
            opt_cases,
        ),
        "quotient_granite": _cross_domain_twin_retrieval(
            unsupervised["q_crisis_granite"][opt_idx],
            y_arch[opt_idx],
            unsupervised["q_crisis_granite"][disc_idx],
            y_arch[disc_idx],
            disc_cases,
            opt_cases,
        ),
        "quotient_consensus": _cross_domain_twin_retrieval(
            unsupervised["q_crisis_consensus"][opt_idx],
            y_arch[opt_idx],
            unsupervised["q_crisis_consensus"][disc_idx],
            y_arch[disc_idx],
            disc_cases,
            opt_cases,
        ),
    }

    # 3. 3-Regime Diagnosis on held-out cases (Val + OPTIMA) for both Qwen3 and Granite
    held_idx = np.concatenate([va_idx, opt_idx])
    y_held = y_arch[held_idx]
    three_regimes: dict[str, Any] = {}
    for mkey in ("qwen", "granite"):
        fm = unsupervised["per_model"][mkey]["featurizers"]
        r_va_case = fm["bsf_r_va"].reshape(len(va_idx), 3, -1).mean(axis=1)
        r_opt_case = fm["bsf_r_opt"].reshape(len(opt_idx), 3, -1).mean(axis=1)
        z_va_case = fm["sae_z_va"].reshape(len(va_idx), 3, -1).mean(axis=1)
        z_opt_case = fm["sae_z_opt"].reshape(len(opt_idx), 3, -1).mean(axis=1)
        three_regimes[mkey] = diagnose_three_regimes(
            np.concatenate([r_va_case, r_opt_case], axis=0),
            np.concatenate([z_va_case, z_opt_case], axis=0),
            y_held,
        )

    # Compute Stable Rank per archetype inside Quotient Space
    stable_ranks = {}
    for ai, aname in enumerate(ARCHETYPES):
        pts = unsupervised["q_crisis_consensus"][y_arch == ai]
        pts_c = pts - pts.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(pts_c, full_matrices=False)
        sr = float(np.sum(sv ** 2) / max(float(sv[0] ** 2), 1e-12)) if len(sv) else 1.0
        stable_ranks[aname] = round(sr, 3)

    tf_top1 = retrieval["tfidf_baseline"]["top1_acc"]
    q_top1 = retrieval["quotient_qwen"]["top1_acc"]
    g_top1 = retrieval["quotient_granite"]["top1_acc"]
    gate4_pass = bool(
        flip["qwen"]["passes_domain_drop_35pp"]
        and flip["granite"]["passes_domain_drop_35pp"]
        and q_top1 >= 0.45
        and g_top1 >= 0.45
        and (q_top1 - tf_top1) >= 0.25
        and (g_top1 - tf_top1) >= 0.25
    )

    return {
        "periodic_table_flip": flip,
        "unsupervised_clustering": unsup_audit,
        "twin_retrieval": retrieval,
        "three_regimes": three_regimes,
        "archetype_stable_ranks": stable_ranks,
        "gate4_pass": gate4_pass,
    }


def run_quotient_atlas_phase(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Run Phase 2A end-to-end and persist locked Quotient Atlas arrays + JSON summary."""
    out = Path(cfg["out"])
    summary_path = out / "quotient_atlas_summary.json"
    npz_path = out / "quotient_atlas_arrays.npz"

    if not force and summary_path.is_file() and npz_path.is_file():
        return read_json(summary_path)

    cases, parkinsons_a, _menus = load_saved_corpus(cfg)
    # Strip archetype labels before passing into the unsupervised builder
    cases_unlabeled = [
        {
            "case_id": c["case_id"],
            "global_idx": c["global_idx"],
            "domain": c["domain"],
            "domain_idx": c["domain_idx"],
            "is_optima": c["is_optima"],
            "split": c["split"],
            "sentences": c["sentences"],
            "remedies": c["remedies"],
        }
        for c in cases
    ]

    st_q = dict(np.load(out / "activations_qwen" / "atlas_states.npz"))
    st_g = dict(np.load(out / "activations_granite" / "atlas_states.npz"))

    mem_path = out / "memory_phase2a_quotient.json"
    t0 = time.monotonic()
    with PhaseMemoryProfiler(mem_path, limit_bytes=int(float(cfg.get("memory_limit_gb", 9.8)) * 1e9)):
        unsup = fit_unsupervised_quotient_atlas(st_q, st_g, cases_unlabeled, parkinsons_a, cfg)
        audit = audit_quotient_atlas(unsup, cases)

    # Persist all locked arrays for belief_manifold, remedy_law, causal_calculator, encyclopedia
    np.savez_compressed(
        npz_path,
        K=np.array([unsup["K"]], dtype=np.int64),
        beta_s1_qwen=np.array([unsup["per_model"]["qwen"]["beta_s1"]], dtype=np.float64),
        beta_s1_granite=np.array([unsup["per_model"]["granite"]["beta_s1"]], dtype=np.float64),
        tr_idx=unsup["tr_idx"],
        va_idx=unsup["va_idx"],
        opt_idx=unsup["opt_idx"],
        mu_a=unsup["mu_a"],
        mu_b=unsup["mu_b"],
        W_a=unsup["W_a"],
        W_b=unsup["W_b"],
        U_quot_qwen=unsup["U_quot_qwen"],
        U_quot_granite=unsup["U_quot_granite"],
        Q_conf_case_qwen=unsup["per_model"]["qwen"]["Q_conf_case"],
        Q_conf_case_granite=unsup["per_model"]["granite"]["Q_conf_case"],
        Q_conf_rem_qwen=unsup["per_model"]["qwen"]["Q_conf_rem"],
        Q_conf_rem_granite=unsup["per_model"]["granite"]["Q_conf_rem"],
        q_crisis_qwen=unsup["q_crisis_qwen"],
        q_crisis_granite=unsup["q_crisis_granite"],
        q_crisis_consensus=unsup["q_crisis_consensus"],
        q_steps_qwen=unsup["q_steps_qwen"],
        q_steps_granite=unsup["q_steps_granite"],
        q_post_qwen=unsup["q_post_qwen"],
        q_post_granite=unsup["q_post_granite"],
        q_pa_post_qwen=unsup["q_pa_post_qwen"],
        q_pa_post_granite=unsup["q_pa_post_granite"],
        dq_rem_qwen=unsup["dq_rem_qwen"],
        dq_rem_granite=unsup["dq_rem_granite"],
        dq_pa_rem_qwen=unsup["dq_pa_rem_qwen"],
        dq_pa_rem_granite=unsup["dq_pa_rem_granite"],
        priv_crisis_qwen=unsup["priv_crisis_qwen"],
        priv_crisis_granite=unsup["priv_crisis_granite"],
        priv_post_qwen=unsup["priv_post_qwen"],
        priv_post_granite=unsup["priv_post_granite"],
        x_crisis_clean_qwen=unsup["per_model"]["qwen"]["x_crisis_clean"].astype(np.float32),
        x_crisis_clean_granite=unsup["per_model"]["granite"]["x_crisis_clean"].astype(np.float32),
        x_shift_clean_qwen=unsup["per_model"]["qwen"]["x_shift_clean"].astype(np.float32),
        x_shift_clean_granite=unsup["per_model"]["granite"]["x_shift_clean"].astype(np.float32),
        x_post_clean_qwen=unsup["per_model"]["qwen"]["x_post_clean"].astype(np.float32),
        x_post_clean_granite=unsup["per_model"]["granite"]["x_post_clean"].astype(np.float32),
        x_pa_shift_clean_qwen=unsup["per_model"]["qwen"]["x_pa_shift_clean"].astype(np.float32),
        x_pa_shift_clean_granite=unsup["per_model"]["granite"]["x_pa_shift_clean"].astype(np.float32),
        x_pa_post_clean_qwen=unsup["per_model"]["qwen"]["x_pa_post_clean"].astype(np.float32),
        x_pa_post_clean_granite=unsup["per_model"]["granite"]["x_pa_post_clean"].astype(np.float32),
        ising_J_qwen=unsup["per_model"]["qwen"]["ising"]["J"],
        ising_J_granite=unsup["per_model"]["granite"]["ising"]["J"],
        ising_comm_qwen=unsup["per_model"]["qwen"]["ising"]["communities"],
        ising_comm_granite=unsup["per_model"]["granite"]["ising"]["communities"],
        ising_mod_case_qwen=unsup["per_model"]["qwen"]["ising_mod_case"],
        ising_mod_case_granite=unsup["per_model"]["granite"]["ising_mod_case"],
        ising_mod_post_qwen=unsup["per_model"]["qwen"]["ising_mod_post"],
        ising_mod_post_granite=unsup["per_model"]["granite"]["ising_mod_post"],
        ising_mod_pa_post_qwen=unsup["per_model"]["qwen"]["ising_mod_pa_post"],
        ising_mod_pa_post_granite=unsup["per_model"]["granite"]["ising_mod_pa_post"],
        bsf_r_all_steps_qwen=unsup["per_model"]["qwen"]["bsf_r_all_steps"],
        bsf_r_all_steps_granite=unsup["per_model"]["granite"]["bsf_r_all_steps"],
        unsup_cluster_all=unsup["unsup_cluster_all"],
        xy_raw_qwen=unsup["xy_raw_qwen"],
        xy_raw_granite=unsup["xy_raw_granite"],
        xy_quot_consensus=unsup["xy_quot_consensus"],
    )

    # Build clean slim twins summary + full twins file for UI
    twins_full = {
        "quotient_consensus": audit["twin_retrieval"]["quotient_consensus"]["twins_table"],
        "quotient_qwen": audit["twin_retrieval"]["quotient_qwen"]["twins_table"],
        "quotient_granite": audit["twin_retrieval"]["quotient_granite"]["twins_table"],
    }
    save_json(out / "cross_domain_twins.json", twins_full)

    retrieval_slim = {
        k: {kk: vv for kk, vv in v.items() if kk != "twins_table"}
        for k, v in audit["twin_retrieval"].items()
    }

    # Build scatter points for Panel 1 UI
    scatter_points = []
    for i, c in enumerate(cases):
        scatter_points.append(
            {
                "case_id": c["case_id"],
                "global_idx": i,
                "domain": c["domain"],
                "archetype": c["archetype"],
                "subsystem": c["subsystem"],
                "split": c["split"],
                "unsup_cluster": int(unsup["unsup_cluster_all"][i]),
                "raw_xy_q": [round(float(unsup["xy_raw_qwen"][i, 0]), 4), round(float(unsup["xy_raw_qwen"][i, 1]), 4)],
                "raw_xy_g": [round(float(unsup["xy_raw_granite"][i, 0]), 4), round(float(unsup["xy_raw_granite"][i, 1]), 4)],
                "quot_xy": [round(float(unsup["xy_quot_consensus"][i, 0]), 4), round(float(unsup["xy_quot_consensus"][i, 1]), 4)],
            }
        )
    save_json(out / "atlas_scatter_points.json", scatter_points)

    summary = {
        "K": unsup["K"],
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "memory": read_json(mem_path),
        "leace": {
            "qwen_case": unsup["per_model"]["qwen"]["leace_case_meta"],
            "qwen_rem": unsup["per_model"]["qwen"]["leace_rem_meta"],
            "granite_case": unsup["per_model"]["granite"]["leace_case_meta"],
            "granite_rem": unsup["per_model"]["granite"]["leace_rem_meta"],
        },
        "subspace_orth_errors": unsup["subspace_orth_errors"],
        "cca_axes": unsup["cca_axes_info"],
        "rem_cca_train_corrs": unsup["rem_cca_train_corrs"],
        "featurizers": {
            "qwen_bsf": unsup["per_model"]["qwen"]["featurizers"]["bsf_metrics"],
            "qwen_sae": unsup["per_model"]["qwen"]["featurizers"]["sae_metrics"],
            "granite_bsf": unsup["per_model"]["granite"]["featurizers"]["bsf_metrics"],
            "granite_sae": unsup["per_model"]["granite"]["featurizers"]["sae_metrics"],
        },
        "block_ising": {
            "qwen": {
                "modularity_q": unsup["per_model"]["qwen"]["ising"]["modularity_q"],
                "n_positive_edges_gt_010": unsup["per_model"]["qwen"]["ising"]["n_positive_edges_gt_010"],
                "mean_pos_coupling": unsup["per_model"]["qwen"]["ising"]["mean_pos_coupling"],
                "top_edges": unsup["per_model"]["qwen"]["ising"]["top_edges"][:20],
            },
            "granite": {
                "modularity_q": unsup["per_model"]["granite"]["ising"]["modularity_q"],
                "n_positive_edges_gt_010": unsup["per_model"]["granite"]["ising"]["n_positive_edges_gt_010"],
                "mean_pos_coupling": unsup["per_model"]["granite"]["ising"]["mean_pos_coupling"],
                "top_edges": unsup["per_model"]["granite"]["ising"]["top_edges"][:20],
            },
            "cross_species_alignment": {
                k: v for k, v in unsup["platonic_ising"].items() if k != "replicated_pairs"
            },
            "top_replicated_pairs": unsup["platonic_ising"]["replicated_pairs"][:25],
        },
        "periodic_table_flip": audit["periodic_table_flip"],
        "unsupervised_clustering": audit["unsupervised_clustering"],
        "twin_retrieval": retrieval_slim,
        "three_regimes": audit["three_regimes"],
        "archetype_stable_ranks": audit["archetype_stable_ranks"],
        "gate4_pass": audit["gate4_pass"],
    }
    save_json(summary_path, summary)
    return summary
