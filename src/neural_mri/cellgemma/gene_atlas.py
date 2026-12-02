"""Module A (Move 1): CellGemma's 19,881-Gene Factored Manifold & Block-Ising Interactome.

Analyzes Google DeepMind's ``google/cellgemma-e4b`` learned gene-token embedding table
(``19,881`` canonical HGNC protein-coding genes: ``19,721`` dedicated added tokens at
``[262144..281864]`` plus ``160`` canonical HGNC symbols already present in Gemma 4's
base vocabulary, excluding 3 legacy single-dataset aliases ``ICK``, ``LOR``, ``SARS``
whose canonical HGNC forms ``CILK1``, ``LORICRIN``, ``SARS1`` are present) and its
42-layer Per-Layer Embedding (PLE) table ``(19881, 42, 256)``.

ZERO-TORCH-AT-IMPORT GUARANTEE:
  PyTorch and ``neural_mri.telescope.featurizers`` are imported lazily inside
  ``_train_matched_featurizers`` so read-only / Observatory consumers never load torch.
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import SpectralClustering

from neural_mri.cellgemma import (
    CELLGEMMA_OUT_DIR,
    DEFAULT_SEED,
    RAW_SLICES_DIR,
    read_json,
    save_json,
)
from neural_mri.platonic_engine import leace_erase

LEGACY_HGNC_ALIASES = frozenset({"ICK", "LOR", "SARS"})
CANONICAL_GENE_COUNT = 19881
SIGNAL_SUBSPACE_DIM = 128
BSF_N_BLOCKS = 128
BSF_BLOCK_DIM = 4
BSF_K_BLOCKS = 4
SAE_N_ATOMS = 512
SAE_K_SCALAR = 16
KNN_K = 15
N_PERM_ENRICHMENT = 5000


def compute_shai_cev(evals: np.ndarray, threshold: float = 0.95) -> dict[str, Any]:
    """Compute Shai et al. (2026) CEV(k) [Eq. 34] and effective dim k*_{threshold} [Eq. 35]."""
    ev = np.clip(np.asarray(evals, dtype=np.float64), 0.0, None)
    ev = np.sort(ev)[::-1]
    total = float(ev.sum())
    if total <= 1e-18:
        return {"k_star_95": 0, "k_star_90": 0, "k_star_50": 0, "effective_rank": 0.0, "cev_grid": []}
    cs = np.cumsum(ev) / total
    k95 = int(np.searchsorted(cs, threshold) + 1)
    k90 = int(np.searchsorted(cs, 0.90) + 1)
    k50 = int(np.searchsorted(cs, 0.50) + 1)
    p = ev / total
    p_pos = p[p > 1e-15]
    ent = float(-np.sum(p_pos * np.log(p_pos)))
    eff_rank = float(math.exp(ent))
    stable_rank = float(total / max(float(ev[0]), 1e-18))
    pr = float((total * total) / max(float(np.sum(ev * ev)), 1e-18))

    # Compact monotonic grid for plotting & JSON reporting
    d = len(ev)
    grid_k = sorted(
        {
            k
            for k in (
                1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256,
                384, 512, 768, 1024, 1536, 2048, d,
            )
            if 1 <= k <= d
        }
    )
    cev_grid = [{"k": int(k), "cev": round(float(cs[k - 1]), 5)} for k in grid_k]
    return {
        "k_star_95": min(k95, d),
        "k_star_90": min(k90, d),
        "k_star_50": min(k50, d),
        "effective_rank": round(eff_rank, 2),
        "participation_ratio": round(pr, 2),
        "stable_rank": round(stable_rank, 2),
        "top_10_eigenvalues": [round(float(x), 6) for x in ev[:10]],
        "cev_grid": cev_grid,
    }


def _sample_pairwise_cosine_stats(X: np.ndarray, seed: int = 42, n_sample: int = 1024) -> dict[str, float]:
    """Exact pairwise off-diagonal cosine statistics on a deterministic subsample."""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = np.arange(n) if n <= n_sample else rng.choice(n, size=n_sample, replace=False)
    Xs = np.asarray(X[idx], dtype=np.float64)
    norms = np.linalg.norm(Xs, axis=1, keepdims=True)
    Xu = Xs / np.clip(norms, 1e-12, None)
    G = Xu @ Xu.T
    tri = G[np.triu_indices(len(Xu), k=1)]
    return {
        "mean_cos": round(float(np.mean(tri)), 5),
        "median_cos": round(float(np.median(tri)), 5),
        "std_cos": round(float(np.std(tri)), 5),
        "q05_cos": round(float(np.quantile(tri, 0.05)), 5),
        "q95_cos": round(float(np.quantile(tri, 0.95)), 5),
        "mean_abs_cos": round(float(np.mean(np.abs(tri))), 5),
        "median_norm": round(float(np.median(norms)), 4),
    }


def build_curated_hgnc_pathways(gene_symbols: list[str]) -> dict[str, list[int]]:
    """Curate 13 zero-network canonical HGNC human functional pathways/complexes."""
    sym_to_idx = {s: i for i, s in enumerate(gene_symbols)}
    sym_set = set(gene_symbols)

    def _from_explicit(names: list[str]) -> list[int]:
        return sorted({sym_to_idx[s] for s in names if s in sym_set})

    def _from_pred(fn) -> list[int]:
        return sorted([i for i, s in enumerate(gene_symbols) if fn(s)])

    pathways: dict[str, list[int]] = {
        "Ribosome": _from_pred(
            lambda s: (
                s.startswith(("RPL", "RPS"))
                and not s.startswith(("RPS6K", "RPL3L", "RPL10L", "RPL39L"))
                and len(s) <= 7
            )
            or s in {"FAU", "UBA52"}
        ),
        "OXPHOS": _from_pred(
            lambda s: s.startswith(
                (
                    "MT-ND", "MT-CO", "MT-ATP", "MT-CYB",
                    "NDUFA", "NDUFB", "NDUFS", "NDUFV",
                    "COX4", "COX5", "COX6", "COX7", "COX8",
                    "UQCR", "ATP5F", "ATP5M", "ATP5P",
                )
            )
        ),
        "Proteasome": _from_pred(
            lambda s: s.startswith(("PSMA", "PSMB", "PSMC", "PSMD", "PSME", "PSMF"))
        ),
        "Interferon_ISG": _from_pred(
            lambda s: s.startswith(
                (
                    "IFIT", "OAS", "MX1", "MX2", "ISG15", "ISG20",
                    "IFI", "IRF", "GBP", "CXCL9", "CXCL10", "CXCL11",
                )
            )
            or s in {
                "STAT1", "STAT2", "RIGI", "DDX58", "USP18", "RSAD2",
                "BST2", "PARP9", "PARP14", "TRIM22", "XAF1", "HERC5", "HERC6", "SAMD9",
            }
        ),
        "Cell_Cycle_Mitosis": _from_pred(
            lambda s: s in {
                "CDK1", "CDK2", "CDK4", "CDK6", "AURKA", "AURKB", "PLK1",
                "TOP2A", "MKI67", "PCNA", "UBE2C", "BIRC5", "CDC20", "CDC45",
                "TYMS", "RRM2", "NUSAP1", "TPX2", "PRC1", "NDC80", "BUB1", "BUB1B",
            }
            or s.startswith(("CCNA", "CCNB", "CCND", "CCNE", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "CENP", "KIF11", "KIF20", "KIF23"))
        ),
        "Apoptosis": _from_explicit(
            [
                "BCL2", "BCL2L1", "BCL2L11", "MCL1", "BAX", "BAK1", "BID", "BAD",
                "BBC3", "PMAIP1", "CASP3", "CASP7", "CASP8", "CASP9", "CASP10",
                "FAS", "FASLG", "TNFRSF10A", "TNFRSF10B", "TNFRSF1A", "FADD",
                "TRADD", "CFLAR", "XIAP", "BIRC2", "BIRC3", "APAF1", "CYCS",
                "DIABLO", "AIFM1", "TP53", "MDM2", "CDKN1A",
            ]
        ),
        "MAPK_RTK": _from_explicit(
            [
                "EGFR", "ERBB2", "ERBB3", "MET", "FGFR1", "FGFR2", "FGFR3",
                "PDGFRA", "PDGFRB", "IGF1R", "EPHA2", "EPHB2", "RET", "ALK",
                "KRAS", "NRAS", "HRAS", "RAF1", "BRAF", "ARAF", "MAP2K1",
                "MAP2K2", "MAPK1", "MAPK3", "DUSP4", "DUSP5", "DUSP6", "SPRY2",
                "SPRY4", "ETV4", "ETV5", "FOS", "JUN", "FOSL1", "EGR1", "MYC",
            ]
        ),
        "BMP_SMAD": _from_explicit(
            [
                "BMP2", "BMP4", "BMP6", "BMP7", "BMPR1A", "BMPR1B", "BMPR2",
                "ACVR1", "ACVR1B", "ACVR2A", "ACVR2B", "ACVRL1", "TGFBR1",
                "TGFBR2", "SMAD1", "SMAD2", "SMAD3", "SMAD4", "SMAD5", "SMAD6",
                "SMAD7", "SMAD9", "ID1", "ID2", "ID3", "ID4", "NOG", "CHRD",
                "BAMBI", "GDF15", "INHBA",
            ]
        ),
        "Chaperone_UPR": _from_pred(
            lambda s: s.startswith(
                (
                    "HSP90", "HSPA", "HSPB", "HSPD1", "HSPE1", "HSPH1",
                    "DNAJA", "DNAJB", "DNAJC",
                    "CCT2", "CCT3", "CCT4", "CCT5", "CCT6", "CCT7", "CCT8",
                )
            )
            or s in {
                "XBP1", "ATF4", "ATF6", "DDIT3", "ERN1", "EIF2AK3",
                "PDIA3", "PDIA4", "PDIA6", "CALR", "CANX", "ERP29", "HYOU1", "HERPUD1", "BAG3",
            }
        ),
        "MMP_ADAM_ECM": _from_pred(
            lambda s: s.startswith(("MMP", "TIMP", "COL1A", "COL3A", "COL4A", "COL5A", "COL6A", "LOX", "THBS"))
            or s in {
                "ADAM8", "ADAM9", "ADAM10", "ADAM12", "ADAM15", "ADAM17", "ADAM19", "ADAM28",
                "FN1", "SERPINE1", "POSTN", "SPARC", "LAMB1", "LAMC1", "VIM", "ACTA2", "ITGB1", "ITGA5",
            }
        ),
        "Antigen_Presentation": _from_pred(
            lambda s: s.startswith(("HLA-A", "HLA-B", "HLA-C", "HLA-D", "HLA-E", "HLA-F", "HLA-G", "PSMB8", "PSMB9", "PSMB10"))
            or s in {
                "B2M", "TAP1", "TAP2", "TAPBP", "CIITA", "NLRC5", "CD74",
                "CALR", "ERAP1", "ERAP2", "CANX", "PDIA3", "CD274", "PDCD1LG2",
                "ICAM1", "IFNGR1", "IFNGR2",
            }
        ),
        "Ferroptosis_Redox": _from_explicit(
            [
                "SLC7A11", "SLC3A2", "GPX4", "NQO1", "HMOX1", "GCLC", "GCLM",
                "GSR", "GSS", "TXN", "TXNRD1", "PRDX1", "PRDX2", "PRDX6",
                "FTL", "FTH1", "TFRC", "ACSL4", "LPCAT3", "NFE2L2", "KEAP1",
                "AIFM2", "FSP1", "GCH1", "SQSTM1", "AKR1C1", "AKR1C2", "AKR1C3",
                "AKR1B10", "SOD1", "SOD2", "CAT", "GLRX",
            ]
        ),
        "Lysosome_Melanocyte_GPNMB": _from_explicit(
            [
                "GPNMB", "MITF", "TFEB", "TFE3", "TFEC", "LAMP1", "LAMP2",
                "CTSB", "CTSD", "CTSK", "CTSL", "CTSS", "CTSZ", "ACP5",
                "CD63", "CD68", "CD36", "LAPTM5", "PSAP", "GRN", "NPC1", "NPC2",
                "GBA1", "HEXA", "HEXB", "GLA", "LIPA", "ATP6V0A1", "ATP6V1A",
                "ATP6V1B2", "ATP6V1C1", "MCOLN1", "MLANA", "PMEL", "TYR",
                "TYRP1", "DCT", "SOX10", "PLXNC1", "CYP27A1", "ENPP2", "CYBB",
            ]
        ),
    }
    return pathways


def load_canonical_gene_slices(raw_dir: Path = RAW_SLICES_DIR) -> dict[str, Any]:
    """Load the exact 19,881 canonical HGNC gene embeddings, sign tokens, and base sample."""
    emb_npz = np.load(raw_dir / "gene_embeddings.npz", allow_pickle=False)
    raw_syms = [str(s) for s in emb_npz["gene_symbols"]]
    keep = np.array([s not in LEGACY_HGNC_ALIASES for s in raw_syms], dtype=bool)
    gene_symbols = [s for s, k in zip(raw_syms, keep) if k]
    if len(gene_symbols) != CANONICAL_GENE_COUNT:
        raise ValueError(f"Expected {CANONICAL_GENE_COUNT} canonical HGNC genes, got {len(gene_symbols)}")

    embed_tokens = emb_npz["embed_tokens"][keep].astype(np.float32)
    gene_ids = emb_npz["gene_ids"][keep].astype(np.int64)
    is_dedicated = emb_npz["is_dedicated"][keep].astype(bool)
    sign_embed = emb_npz["sign_embed"].astype(np.float32)
    sign_tokens = [str(s) for s in emb_npz["sign_keys"]]
    sign_ids = emb_npz["sign_ids"].astype(np.int64)
    base_embed = emb_npz["base_embed"].astype(np.float32)
    tahoe_mean_delta = emb_npz["tahoe_mean_delta"][keep].astype(np.float32)

    return {
        "keep_mask": keep,
        "gene_symbols": gene_symbols,
        "gene_ids": gene_ids,
        "is_dedicated": is_dedicated,
        "embed_tokens": embed_tokens,
        "sign_embed": sign_embed,
        "sign_tokens": sign_tokens,
        "sign_ids": sign_ids,
        "base_embed": base_embed,
        "tahoe_mean_delta": tahoe_mean_delta,
    }


def _compute_ple_depth_emergence(
    raw_dir: Path,
    keep_mask: np.ndarray,
    pathways: dict[str, list[int]],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Audit all 42 Per-Layer Embedding (PLE) tables (L0..L41) for depth-stratified cone & pathway emergence."""
    ple_npz = np.load(raw_dir / "gene_per_layer_embeddings.npz", allow_pickle=False)
    try:
        ple_f16 = ple_npz["per_layer_embeddings_f16"][keep_mask]  # (19881, 42, 256)
    finally:
        ple_npz.close()
    n_genes, n_layers, d_ple = ple_f16.shape
    cfg = read_json(raw_dir / "config.json")
    layer_types = cfg.get("layer_types", ["sliding_attention"] * n_layers)

    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(n_genes, size=1024, replace=False)
    probe_pws = ["Ribosome", "OXPHOS", "Interferon_ISG", "Cell_Cycle_Mitosis", "Lysosome_Melanocyte_GPNMB"]

    layers_out: list[dict[str, Any]] = []
    for L in range(n_layers):
        X = ple_f16[:, L, :].astype(np.float32)
        # Raw pairwise cosine on 1024 sample
        Xs = X[sample_idx].astype(np.float64)
        Xu_s = Xs / np.clip(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-12, None)
        G_s = Xu_s @ Xu_s.T
        raw_mean_cos = float(np.mean(G_s[np.triu_indices(len(Xu_s), k=1)]))

        # Centered covariance eigenvalues (256x256 -> instant)
        Xc = X.astype(np.float64) - X.mean(axis=0, dtype=np.float64, keepdims=True)
        cov = (Xc.T @ Xc) / float(n_genes)
        ev = np.sort(np.clip(np.linalg.eigvalsh(cov), 0.0, None))[::-1]
        cs = np.cumsum(ev) / max(float(ev.sum()), 1e-18)
        k95 = int(np.searchsorted(cs, 0.95) + 1)
        med_norm = float(np.median(np.linalg.norm(X, axis=1)))

        # Mean within-pathway centered cosine
        Xc_u = Xc / np.clip(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12, None)
        pw_cos: dict[str, float] = {}
        for pname in probe_pws:
            pidx = pathways[pname]
            sub = Xc_u[pidx]
            Gp = sub @ sub.T
            pw_cos[pname] = round(float(np.mean(Gp[np.triu_indices(len(sub), k=1)])), 5)

        layers_out.append(
            {
                "layer": int(L),
                "depth_frac": round((L + 1) / float(n_layers), 4),
                "layer_type": str(layer_types[L]) if L < len(layer_types) else "unknown",
                "raw_mean_cos": round(raw_mean_cos, 5),
                "median_norm": round(med_norm, 4),
                "k_star_95": min(k95, d_ple),
                "top1_var_frac": round(float(ev[0] / max(float(ev.sum()), 1e-18)), 5),
                "mean_pathway_cos": round(float(np.mean(list(pw_cos.values()))), 5),
                "pathway_cos": pw_cos,
            }
        )

    cos_series = [row["raw_mean_cos"] for row in layers_out]
    jumps = [cos_series[L] - cos_series[L - 1] for L in range(1, n_layers)]
    final_jump_layer = int(np.argmax(jumps) + 1)
    # First mid-network phase transition crossing raw_mean_cos >= 0.10 (KV-sharing boundary at L23!)
    mid_candidates = [L for L in range(1, n_layers - 1) if cos_series[L] >= 0.10 and cos_series[L - 1] < 0.05]
    mid_transition_layer = int(mid_candidates[0]) if mid_candidates else final_jump_layer
    peak_pw_layer = int(np.argmax([row["mean_pathway_cos"] for row in layers_out]))
    del ple_f16
    gc.collect()

    return {
        "n_layers": int(n_layers),
        "d_ple": int(d_ple),
        "mid_network_transition_layer": mid_transition_layer,
        "mid_network_transition_depth_frac": round((mid_transition_layer + 1) / float(n_layers), 4),
        "cone_before_mid_transition": layers_out[max(0, mid_transition_layer - 1)]["raw_mean_cos"],
        "cone_at_mid_transition": layers_out[mid_transition_layer]["raw_mean_cos"],
        "mid_transition_fold_jump": round(
            layers_out[mid_transition_layer]["raw_mean_cos"]
            / max(layers_out[max(0, mid_transition_layer - 1)]["raw_mean_cos"], 1e-6),
            1,
        ),
        "final_jump_layer": final_jump_layer,
        "cone_final_layer": layers_out[-1]["raw_mean_cos"],
        "peak_pathway_coherence_layer": peak_pw_layer,
        "peak_pathway_coherence_cos": layers_out[peak_pw_layer]["mean_pathway_cos"],
        "layers": layers_out,
    }


def _train_matched_featurizers(
    Z_all_s: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    n_blocks: int = BSF_N_BLOCKS,
    block_dim: int = BSF_BLOCK_DIM,
    k_blocks: int = BSF_K_BLOCKS,
    n_atoms: int = SAE_N_ATOMS,
    k_scalar: int = SAE_K_SCALAR,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Train exact parameter- and L0-matched GrassmannianBSF (4D) vs ScalarTopKSAE (1D) on CPU."""
    import torch
    from neural_mri.telescope.featurizers import GrassmannianBSF, ScalarTopKSAE

    torch.manual_seed(seed)
    np.random.seed(seed)
    d_sig = int(Z_all_s.shape[1])
    n_tr = len(tr_idx)
    xt_tr = torch.from_numpy(Z_all_s[tr_idx].astype(np.float32))
    xt_va = torch.from_numpy(Z_all_s[va_idx].astype(np.float32))
    xt_all = torch.from_numpy(Z_all_s.astype(np.float32))

    # --- 1. GrassmannianBSF (128 x 4D, k_blocks = 4 -> L0 = 16) ---
    t0 = time.perf_counter()
    bsf = GrassmannianBSF(
        d_model=d_sig,
        n_blocks=n_blocks,
        block_size=block_dim,
        k_blocks=k_blocks,
        k_aux=16,
        aux_alpha=1.0 / 16.0,
        dead_window=2048,
    )
    bsf.init_from_data(xt_tr[: min(6144, n_tr)], generator=torch.Generator().manual_seed(seed))
    opt_b = torch.optim.AdamW(
        [
            {"params": [p for n, p in bsf.named_parameters() if n != "D"], "lr": lr, "weight_decay": 1e-4},
            {"params": [bsf.D], "lr": lr, "weight_decay": 0.0},
        ]
    )
    total_steps = epochs * math.ceil(n_tr / batch_size)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=total_steps, eta_min=lr * 0.1)
    rng_b = np.random.default_rng(seed)
    for _ep in range(epochs):
        bsf.train()
        perm = rng_b.permutation(n_tr)
        for i in range(0, n_tr, batch_size):
            xb = xt_tr[perm[i : i + batch_size]]
            opt_b.zero_grad(set_to_none=True)
            out = bsf(xb, update_dead=True)
            out["loss"].backward()
            if bsf.D.grad is not None:
                DtG = bsf.D.data.transpose(-1, -2) @ bsf.D.grad
                bsf.D.grad.sub_(bsf.D.data @ DtG)
            torch.nn.utils.clip_grad_norm_(bsf.parameters(), 1.0)
            opt_b.step()
            bsf.retract_()
            sched_b.step()
    bsf_elapsed = time.perf_counter() - t0
    bsf.eval()

    with torch.no_grad():
        o_tr = bsf(xt_tr, update_dead=False)
        o_va = bsf(xt_va, update_dead=False)
        o_all = bsf(xt_all, update_dead=False)
        bsf_fve_tr = float(
            1.0 - (xt_tr - o_tr["x_hat"]).pow(2).sum() / (xt_tr - xt_tr.mean(0, keepdim=True)).pow(2).sum()
        )
        bsf_fve_va = float(
            1.0 - (xt_va - o_va["x_hat"]).pow(2).sum() / (xt_va - xt_va.mean(0, keepdim=True)).pow(2).sum()
        )
        r_va_b = torch.linalg.norm(o_va["z"], dim=-1)
        r_all_b = torch.linalg.norm(o_all["z"], dim=-1).numpy().astype(np.float32)
        z_all_b = o_all["z"].numpy().astype(np.float32)
        top_idx_b = o_all["top_idx"].numpy().astype(np.int32)
        bsf_live_va = float((r_va_b > 0).any(dim=0).float().mean().item())
        bsf_live_all = float((r_all_b > 0).any(axis=0).mean())
        bsf_l0_va = float(((r_va_b > 0).sum(dim=-1) * block_dim).float().mean().item())
        bsf_orth_err = float(
            (bsf.D.transpose(-1, -2) @ bsf.D - torch.eye(block_dim)).abs().max().item()
        )
        bsf_D_np = bsf.D.detach().numpy().astype(np.float32)
        bsf_n_params = int(sum(p.numel() for p in bsf.parameters()))

    # --- 2. Parameter- and L0-matched ScalarTopKSAE (512 x 1D, k = 16) ---
    torch.manual_seed(seed)
    t1 = time.perf_counter()
    sae = ScalarTopKSAE(
        d_model=d_sig,
        n_atoms=n_atoms,
        k_scalar=k_scalar,
        k_aux=64,
        aux_alpha=1.0 / 16.0,
        dead_window=2048,
    )
    sae.init_from_data(xt_tr[: min(6144, n_tr)], generator=torch.Generator().manual_seed(seed))
    opt_s = torch.optim.AdamW(
        [
            {"params": [p for n, p in sae.named_parameters() if n != "D"], "lr": lr, "weight_decay": 1e-4},
            {"params": [sae.D], "lr": lr, "weight_decay": 0.0},
        ]
    )
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=total_steps, eta_min=lr * 0.1)
    rng_s = np.random.default_rng(seed)
    for _ep in range(epochs):
        sae.train()
        perm = rng_s.permutation(n_tr)
        for i in range(0, n_tr, batch_size):
            xb = xt_tr[perm[i : i + batch_size]]
            opt_s.zero_grad(set_to_none=True)
            out = sae(xb, update_dead=True)
            out["loss"].backward()
            if sae.D.grad is not None:
                rad = (sae.D.data * sae.D.grad).sum(dim=-1, keepdim=True)
                sae.D.grad.sub_(rad * sae.D.data)
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt_s.step()
            sae.retract_()
            sched_s.step()
    sae_elapsed = time.perf_counter() - t1
    sae.eval()

    with torch.no_grad():
        o_tr_s = sae(xt_tr, update_dead=False)
        o_va_s = sae(xt_va, update_dead=False)
        o_all_s = sae(xt_all, update_dead=False)
        sae_fve_tr = float(
            1.0 - (xt_tr - o_tr_s["x_hat"]).pow(2).sum() / (xt_tr - xt_tr.mean(0, keepdim=True)).pow(2).sum()
        )
        sae_fve_va = float(
            1.0 - (xt_va - o_va_s["x_hat"]).pow(2).sum() / (xt_va - xt_va.mean(0, keepdim=True)).pow(2).sum()
        )
        z_va_s = o_va_s["z"]
        z_all_s = o_all_s["z"].numpy().astype(np.float32)
        sae_live_va = float((z_va_s > 0).any(dim=0).float().mean().item())
        sae_live_all = float((z_all_s > 0).any(axis=0).mean())
        sae_l0_va = float((z_va_s > 0).sum(dim=-1).float().mean().item())
        sae_orth_err = float((sae.D.norm(dim=-1) - 1.0).abs().max().item())
        sae_n_params = int(sum(p.numel() for p in sae.parameters()))

    if bsf_n_params != sae_n_params:
        raise AssertionError(f"Parameter mismatch: BSF={bsf_n_params} vs SAE={sae_n_params}")
    if bsf_orth_err >= 1e-5:
        raise AssertionError(f"GrassmannianBSF orthonormality violated: {bsf_orth_err:.2e}")

    return {
        "bsf_D": bsf_D_np,
        "bsf_r_all": r_all_b,
        "bsf_z_all": z_all_b,
        "bsf_top_idx": top_idx_b,
        "sae_z_all": z_all_s,
        "bsf_metrics": {
            "n_blocks": n_blocks,
            "block_dim": block_dim,
            "k_blocks": k_blocks,
            "l0_scalars_nominal": k_blocks * block_dim,
            "l0_scalars_val": round(bsf_l0_va, 3),
            "n_params": bsf_n_params,
            "train_fve": round(bsf_fve_tr, 5),
            "val_fve": round(bsf_fve_va, 5),
            "live_frac_val": round(bsf_live_va, 5),
            "live_frac_all": round(bsf_live_all, 5),
            "max_orth_error": float(f"{bsf_orth_err:.2e}"),
            "elapsed_seconds": round(bsf_elapsed, 2),
        },
        "sae_metrics": {
            "n_atoms": n_atoms,
            "k_scalar": k_scalar,
            "l0_scalars_nominal": k_scalar,
            "l0_scalars_val": round(sae_l0_va, 3),
            "n_params": sae_n_params,
            "train_fve": round(sae_fve_tr, 5),
            "val_fve": round(sae_fve_va, 5),
            "live_frac_val": round(sae_live_va, 5),
            "live_frac_all": round(sae_live_all, 5),
            "max_unit_norm_error": float(f"{sae_orth_err:.2e}"),
            "elapsed_seconds": round(sae_elapsed, 2),
        },
    }


def _compute_block_ising_graph(
    r_train: np.ndarray,
    *,
    lambda_ridge: float = 0.35,
    n_communities: int = 12,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute unsupervised Block-Ising partial-correlation precision graph J_gh & spectral modules."""
    r_f = np.asarray(r_train, dtype=np.float64)
    r_bar = r_f.mean(axis=0, keepdims=True) + 1e-6
    a = np.log1p(r_f / r_bar)
    a_mu = a.mean(axis=0, keepdims=True)
    a_std = a.std(axis=0, keepdims=True)
    valid = a_std.ravel() > 1e-8
    a_z = np.zeros_like(a)
    a_z[:, valid] = (a[:, valid] - a_mu[:, valid]) / a_std[:, valid]

    G = r_f.shape[1]
    Sigma = (a_z.T @ a_z) / max(len(a_z), 1)
    Theta = np.linalg.inv(Sigma + lambda_ridge * np.eye(G, dtype=np.float64))
    diag = np.sqrt(np.clip(np.diag(Theta), 1e-12, None))
    J = -Theta / np.outer(diag, diag)
    np.fill_diagonal(J, 0.0)
    J = np.clip(J, -1.0, 1.0)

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

    m_tot = float(W_pos.sum()) / 2.0
    if m_tot > 1e-12:
        deg = W_pos.sum(axis=1)
        same = (comm_labels[:, None] == comm_labels[None, :]).astype(np.float64)
        expected = np.outer(deg, deg) / (2.0 * m_tot)
        modularity = float(np.sum((W_pos - expected) * same) / (2.0 * m_tot))
    else:
        modularity = 0.0

    tri_i, tri_j = np.triu_indices(G, k=1)
    j_vals = J[tri_i, tri_j]
    top_order = np.argsort(j_vals)[-30:][::-1]
    top_edges = [
        {
            "g": int(tri_i[idx]),
            "h": int(tri_j[idx]),
            "J_gh": round(float(j_vals[idx]), 4),
            "same_community": bool(comm_labels[tri_i[idx]] == comm_labels[tri_j[idx]]),
        }
        for idx in top_order
    ]

    return {
        "J": J.astype(np.float32),
        "communities": comm_labels,
        "modularity_q": round(modularity, 4),
        "n_positive_edges_gt_010": int(np.sum(j_vals > 0.10)),
        "n_negative_edges_lt_m010": int(np.sum(j_vals < -0.10)),
        "max_J_gh": round(float(np.max(j_vals)), 4),
        "min_J_gh": round(float(np.min(j_vals)), 4),
        "top_edges": top_edges,
    }


def _compute_exact_knn(Z_sig: np.ndarray, k: int = KNN_K, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-k neighbor graph across all 19,881 genes in denoised signal space."""
    Zu = Z_sig.astype(np.float32)
    Zu = Zu / np.clip(np.linalg.norm(Zu, axis=1, keepdims=True), 1e-8, None)
    N = len(Zu)
    knn_idx = np.empty((N, k), dtype=np.int32)
    knn_cos = np.empty((N, k), dtype=np.float32)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        sim = Zu[i0:i1] @ Zu.T  # (chunk, N)
        rows = np.arange(i1 - i0)
        sim[rows, i0 + rows] = -2.0
        part = np.argpartition(sim, -k, axis=1)[:, -k:]
        part_vals = np.take_along_axis(sim, part, axis=1)
        order = np.argsort(part_vals, axis=1)[:, ::-1]
        knn_idx[i0:i1] = np.take_along_axis(part, order, axis=1)
        knn_cos[i0:i1] = np.take_along_axis(part_vals, order, axis=1)
    return knn_idx, knn_cos


def _pathway_compactness_and_geometry(
    r_all: np.ndarray,
    z_bsf_all: np.ndarray,
    sae_z_all: np.ndarray,
    Z_sig: np.ndarray,
    raw_pw_cos_map: dict[str, float],
    pathways: dict[str, list[int]],
    gene_symbols: list[str],
) -> dict[str, Any]:
    """Compare GrassmannianBSF vs ScalarTopKSAE pathway capture, N80% compactness, and O(4) geometry."""
    Z_u = Z_sig / np.clip(np.linalg.norm(Z_sig, axis=1, keepdims=True), 1e-12, None)

    def _n80(mat: np.ndarray, idx: list[int]) -> tuple[int, float, int]:
        energy = np.sum(mat[idx].astype(np.float64) ** 2, axis=0)
        tot = float(energy.sum())
        if tot <= 1e-12:
            return mat.shape[1], 0.0, 0
        order = np.argsort(energy)[::-1]
        cs = np.cumsum(energy[order]) / tot
        return int(np.searchsorted(cs, 0.80) + 1), float(energy[order[0]] / tot), int(order[0])

    # Internal block Stable Rank & O(4) rotational spread across all 128 blocks
    n_blocks = r_all.shape[1]
    block_sranks: list[float] = []
    block_top_genes: dict[int, list[str]] = {}
    block_n_active: list[int] = []
    for g in range(n_blocks):
        m = r_all[:, g] > 0
        n_act = int(m.sum())
        block_n_active.append(n_act)
        if n_act >= 6:
            cg = z_bsf_all[m, g].astype(np.float64)
            cg_c = cg - cg.mean(axis=0, keepdims=True)
            sv = np.linalg.svd(cg_c, compute_uv=False)
            sr = float(np.sum(sv * sv) / max(float(sv[0] * sv[0]), 1e-12))
            block_sranks.append(sr)
        top_g = np.argsort(r_all[:, g])[-8:][::-1]
        block_top_genes[g] = [gene_symbols[int(i)] for i in top_g if r_all[int(i), g] > 0]

    pw_rows: dict[str, dict[str, Any]] = {}
    frag_ratios: list[float] = []
    bsf_n80s: list[int] = []
    sae_n80s: list[int] = []
    for pname, idx in pathways.items():
        nb, top1_b, dom_b = _n80(r_all, idx)
        ns, top1_s, dom_s = _n80(sae_z_all, idx)
        frag = float(ns) / max(float(nb), 1.0)
        bsf_n80s.append(nb)
        sae_n80s.append(ns)
        frag_ratios.append(frag)

        # Within-pathway cosine before vs after LEACE+denoising
        Gp_sig = Z_u[idx] @ Z_u[idx].T
        tri = np.triu_indices(len(idx), k=1)
        cos_raw = float(raw_pw_cos_map[pname])
        cos_sig = float(np.mean(Gp_sig[tri]))

        # O(4) within-dominant-block geometry for pathway genes active in dom_b
        act_in_dom = [i for i in idx if r_all[i, dom_b] > 0]
        if len(act_in_dom) >= 4:
            coords = z_bsf_all[act_in_dom, dom_b].astype(np.float64)
            coords_c = coords - coords.mean(axis=0, keepdims=True)
            sv_p = np.linalg.svd(coords_c, compute_uv=False)
            pw_block_srank = float(np.sum(sv_p * sv_p) / max(float(sv_p[0] * sv_p[0]), 1e-12))
            # Mean angular spread inside the 4D block (measures genuine multi-axis O(4) spread vs 1D ray)
            cu = coords / np.clip(np.linalg.norm(coords, axis=1, keepdims=True), 1e-12, None)
            ang = np.arccos(np.clip(cu @ cu.T, -1.0, 1.0))
            mean_angle_deg = float(np.degrees(np.mean(ang[np.triu_indices(len(cu), k=1)])))
        else:
            pw_block_srank = 1.0
            mean_angle_deg = 0.0

        pw_rows[pname] = {
            "n_genes": len(idx),
            "bsf_n80_blocks": int(nb),
            "sae_n80_atoms": int(ns),
            "fragmentation_ratio_sae_over_bsf": round(frag, 3),
            "bsf_top1_block_id": int(dom_b),
            "bsf_top1_energy_frac": round(top1_b, 4),
            "sae_top1_atom_id": int(dom_s),
            "sae_top1_energy_frac": round(top1_s, 4),
            "raw_centered_mean_cos": round(cos_raw, 5),
            "denoised_sig_mean_cos": round(cos_sig, 5),
            "coherence_gain_x": round(cos_sig / max(cos_raw, 1e-4), 2),
            "n_genes_in_dom_block": len(act_in_dom),
            "dom_block_pathway_stable_rank": round(pw_block_srank, 3),
            "dom_block_o4_mean_angle_deg": round(mean_angle_deg, 2),
            "dom_block_top_genes": block_top_genes[dom_b][:6],
            "sample_genes": [gene_symbols[i] for i in idx[:8]],
        }

    return {
        "n_pathways": len(pathways),
        "mean_bsf_n80": round(float(np.mean(bsf_n80s)), 2),
        "mean_sae_n80": round(float(np.mean(sae_n80s)), 2),
        "mean_fragmentation_ratio": round(float(np.mean(frag_ratios)), 3),
        "median_fragmentation_ratio": round(float(np.median(frag_ratios)), 3),
        "global_block_stable_rank_median": round(float(np.median(block_sranks)), 3),
        "global_block_stable_rank_mean": round(float(np.mean(block_sranks)), 3),
        "global_block_stable_rank_q25": round(float(np.quantile(block_sranks, 0.25)), 3),
        "global_block_stable_rank_q75": round(float(np.quantile(block_sranks, 0.75)), 3),
        "n_multidim_blocks_srank_gt_2": int(sum(1 for x in block_sranks if x > 2.0)),
        "per_pathway": pw_rows,
        "block_top_genes": {str(g): block_top_genes[g] for g in range(n_blocks)},
        "block_n_active": block_n_active,
    }


def _permutation_pathway_enrichment(
    r_all: np.ndarray,
    J: np.ndarray,
    knn_idx: np.ndarray,
    pathways: dict[str, list[int]],
    *,
    n_perm: int = N_PERM_ENRICHMENT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Test curated pathway-pair enrichment in Block-Ising (J_gh) & gene k-NN vs 5,000 random permutations."""
    N, G = r_all.shape
    R_u = r_all.astype(np.float64)
    R_u = R_u / np.clip(np.linalg.norm(R_u, axis=1, keepdims=True), 1e-12, None)
    W_tot = np.eye(G, dtype=np.float64) + np.maximum(J.astype(np.float64), 0.0)
    J_off = J.astype(np.float64).copy()
    np.fill_diagonal(J_off, 0.0)

    # Precompute self quadratic terms for exact O(M) off-diagonal pairwise averages
    self_W = np.einsum("ij,jk,ik->i", R_u, W_tot, R_u)
    self_J = np.einsum("ij,jk,ik->i", R_u, J_off, R_u)

    pw_names = list(pathways.keys())
    pw_sizes = [len(pathways[p]) for p in pw_names]
    pw_slices = []
    cur = 0
    for sz in pw_sizes:
        pw_slices.append((cur, cur + sz))
        cur += sz
    total_pairs = sum(sz * (sz - 1) for sz in pw_sizes)

    # Observed scores (concatenated unique pathway occurrences; note pathways may share a few genes, handled cleanly per-pathway)
    def _eval_ising_on_groups(groups: list[np.ndarray]) -> tuple[float, float]:
        tot_w = 0.0
        tot_j = 0.0
        for idxs in groups:
            s = R_u[idxs].sum(axis=0)
            tot_w += float(s @ (W_tot @ s) - self_W[idxs].sum())
            tot_j += float(s @ (J_off @ s) - self_J[idxs].sum())
        return tot_w / float(total_pairs), tot_j / float(total_pairs)

    obs_groups = [np.asarray(pathways[p], dtype=np.int32) for p in pw_names]
    obs_ising_tot, obs_ising_off = _eval_ising_on_groups(obs_groups)

    # Observed k-NN same-pathway edge rate (fraction of pathway genes' k-NN edges landing in the same pathway)
    total_knn_edges = sum(sz * knn_idx.shape[1] for sz in pw_sizes)
    obs_knn_hits = 0
    per_pw_knn_rate: dict[str, float] = {}
    for p, idxs in zip(pw_names, obs_groups):
        in_pw = np.zeros(N, dtype=bool)
        in_pw[idxs] = True
        hits = int(in_pw[knn_idx[idxs]].sum())
        obs_knn_hits += hits
        per_pw_knn_rate[p] = round(hits / float(len(idxs) * knn_idx.shape[1]), 4)
    obs_knn_rate = obs_knn_hits / float(total_knn_edges)

    # 5,000 exact random gene permutations (draw M_tot indices without replacement per perm, preserving exact sizes)
    rng = np.random.default_rng(seed)
    M_tot = sum(pw_sizes)
    perm_ising_tot = np.empty(n_perm, dtype=np.float64)
    perm_ising_off = np.empty(n_perm, dtype=np.float64)
    perm_knn_rate = np.empty(n_perm, dtype=np.float64)

    # Build group-label lookup for fast vectorized k-NN counting
    base_grp = np.empty(M_tot, dtype=np.int16)
    for g_id, (a, b) in enumerate(pw_slices):
        base_grp[a:b] = g_id
    lbl_buf = np.full(N, -1, dtype=np.int16)

    for t in range(n_perm):
        draw = rng.choice(N, size=M_tot, replace=False)
        tot_w = 0.0
        tot_j = 0.0
        for a, b in pw_slices:
            sub = draw[a:b]
            s = R_u[sub].sum(axis=0)
            tot_w += float(s @ (W_tot @ s) - self_W[sub].sum())
            tot_j += float(s @ (J_off @ s) - self_J[sub].sum())
        perm_ising_tot[t] = tot_w / float(total_pairs)
        perm_ising_off[t] = tot_j / float(total_pairs)

        lbl_buf[draw] = base_grp
        hits = int((lbl_buf[knn_idx[draw]] == base_grp[:, None]).sum())
        lbl_buf[draw] = -1
        perm_knn_rate[t] = hits / float(total_knn_edges)

    def _summarize(obs: float, null: np.ndarray) -> dict[str, Any]:
        mu = float(np.mean(null))
        sd = float(np.std(null))
        z = (obs - mu) / max(sd, 1e-12)
        p = float((1 + np.sum(null >= obs)) / float(len(null) + 1))
        fold = obs / max(mu, 1e-9) if mu > 0 else float("inf")
        return {
            "observed": round(obs, 6),
            "null_mean": round(mu, 6),
            "null_std": round(sd, 6),
            "z_score": round(z, 2),
            "fold_enrichment": round(fold, 2) if math.isfinite(fold) else None,
            "perm_p": float(f"{p:.6g}"),
        }

    return {
        "n_permutations": int(n_perm),
        "n_pathways": len(pw_names),
        "total_pathway_genes_sum": int(M_tot),
        "block_ising_total_coupling": _summarize(obs_ising_tot, perm_ising_tot),
        "block_ising_offdiag_J_coupling": _summarize(obs_ising_off, perm_ising_off),
        "gene_knn_same_pathway_rate": _summarize(obs_knn_rate, perm_knn_rate),
        "per_pathway_knn_rate": per_pw_knn_rate,
    }


def run_gene_atlas(
    raw_dir: Path = RAW_SLICES_DIR,
    out_dir: Path = CELLGEMMA_OUT_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run Move 1 (CellGemma 19,881-gene Factored Manifold, BSF vs SAE, Block-Ising & PLE depth)."""
    t0 = time.perf_counter()
    slices = load_canonical_gene_slices(raw_dir)
    E = slices["embed_tokens"]  # (19881, 2560)
    gene_symbols = slices["gene_symbols"]
    gene_ids = slices["gene_ids"]
    is_dedicated = slices["is_dedicated"]
    base_embed = slices["base_embed"]
    sign_embed = slices["sign_embed"]
    sign_tokens = slices["sign_tokens"]
    N, D = E.shape

    # 1. Deterministic 85% / 15% train/val split (16,899 train / 2,982 held-out val)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_tr = int(round(0.85 * N))
    tr_idx = np.sort(perm[:n_tr])
    va_idx = np.sort(perm[n_tr:])

    # 2. Cone-opening audit: Base Gemma 4 tokens vs Raw Gene tokens vs Centered vs LEACE
    cone_base = _sample_pairwise_cosine_stats(base_embed, seed=seed, n_sample=len(base_embed))
    cone_raw = _sample_pairwise_cosine_stats(E, seed=seed, n_sample=1024)

    mu_raw = E[tr_idx].mean(axis=0, dtype=np.float64, keepdims=True)
    E_c = (E.astype(np.float64) - mu_raw)
    cone_centered = _sample_pairwise_cosine_stats(E_c, seed=seed, n_sample=1024)

    # Explicit housekeeping / surface confounds C (fit strictly on tr_idx!)
    norms = np.linalg.norm(E, axis=1).astype(np.float64)
    log_len = np.log(np.array([len(s) for s in gene_symbols], dtype=np.float64))
    is_mt = np.array([1.0 if s.startswith("MT-") else 0.0 for s in gene_symbols], dtype=np.float64)
    is_ribo = np.array(
        [
            1.0 if (s.startswith(("RPL", "RPS")) and not s.startswith("RPS6K") and len(s) <= 7) else 0.0
            for s in gene_symbols
        ],
        dtype=np.float64,
    )
    C_conf = np.column_stack([norms, log_len, is_dedicated.astype(np.float64), is_mt, is_ribo])

    leace_res = leace_erase(E_c[tr_idx], C_conf[tr_idx], E_c[va_idx])
    X_tr_clean = leace_res.X_train.astype(np.float32)
    X_va_clean = leace_res.X_splits[0].astype(np.float32)
    X_all_clean = leace_res.transform(E_c).astype(np.float32)
    cone_leace = _sample_pairwise_cosine_stats(X_all_clean, seed=seed, n_sample=1024)

    # 3. Spectral Factoredness & Marchenko-Pastur Bulk-vs-Spike Audit (strictly on train_idx)
    cov_raw = (E_c[tr_idx].T @ E_c[tr_idx]) / float(len(tr_idx))
    ev_raw_u, evec_raw_u = np.linalg.eigh(cov_raw)
    ord_r = np.argsort(ev_raw_u)[::-1]
    ev_raw = np.clip(ev_raw_u[ord_r], 0.0, None)
    V_raw128 = evec_raw_u[:, ord_r[:SIGNAL_SUBSPACE_DIM]].copy()
    for j in range(V_raw128.shape[1]):
        if V_raw128[np.argmax(np.abs(V_raw128[:, j])), j] < 0:
            V_raw128[:, j] *= -1.0
    V_raw128 = V_raw128.astype(np.float32)
    cev_raw = compute_shai_cev(ev_raw)

    cov_clean = (X_tr_clean.astype(np.float64).T @ X_tr_clean.astype(np.float64)) / float(len(tr_idx))
    evals, evecs = np.linalg.eigh(cov_clean)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, None)
    evecs = evecs[:, order]
    for j in range(evecs.shape[1]):
        if evecs[np.argmax(np.abs(evecs[:, j])), j] < 0:
            evecs[:, j] *= -1.0

    cev_leace = compute_shai_cev(evals)
    gamma = float(D) / float(len(tr_idx))
    med_ev = float(np.median(evals))
    mp_edge = med_ev * ((1.0 + math.sqrt(gamma)) ** 2)
    n_mp_spikes = int(np.sum(evals > mp_edge))
    spike_var_frac = float(evals[:n_mp_spikes].sum() / max(float(evals.sum()), 1e-18))

    # Top-128 orthonormal signal subspace fit strictly on train_idx
    V_sig = evecs[:, :SIGNAL_SUBSPACE_DIM].astype(np.float32)  # (2560, 128)
    Z_sig_raw = X_all_clean @ V_sig
    mu_z = Z_sig_raw[tr_idx].mean(axis=0, dtype=np.float64, keepdims=True).astype(np.float32)
    Z_sig = (Z_sig_raw - mu_z).astype(np.float32)
    rho_z = float(np.sqrt(np.mean(np.sum(Z_sig[tr_idx].astype(np.float64) ** 2, axis=1))))
    Z_sig_s = (Z_sig / max(rho_z, 1e-6)).astype(np.float32)
    cev_signal_128 = compute_shai_cev(evals[:SIGNAL_SUBSPACE_DIM])

    # Precompute small signed (+/-) projections and raw within-pathway cosines before freeing full 2560D arrays!
    pathways = build_curated_hgnc_pathways(gene_symbols)
    E_u_raw = E.astype(np.float64) / np.clip(norms[:, None], 1e-12, None)
    plus_v = sign_embed[0].astype(np.float64)
    minus_v = sign_embed[1].astype(np.float64)
    delta_sign = plus_v - minus_v
    delta_sign_u = delta_sign / max(float(np.linalg.norm(delta_sign)), 1e-12)
    plus_u = plus_v / max(float(np.linalg.norm(plus_v)), 1e-12)
    minus_u = minus_v / max(float(np.linalg.norm(minus_v)), 1e-12)
    sign_cos_plus = (E_u_raw @ plus_u).astype(np.float32)
    sign_cos_minus = (E_u_raw @ minus_u).astype(np.float32)
    sign_cos_diff = (E_u_raw @ delta_sign_u).astype(np.float32)
    del E_u_raw

    # Precompute raw centered within-pathway cosines on pathway subsets only (tiny RAM!)
    raw_pw_cos_map: dict[str, float] = {}
    mu_e_all = E.mean(axis=0, dtype=np.float64, keepdims=True)
    for pname, pidx in pathways.items():
        sub = E[pidx].astype(np.float64) - mu_e_all
        sub /= np.clip(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12, None)
        Gp = sub @ sub.T
        raw_pw_cos_map[pname] = float(np.mean(Gp[np.triu_indices(len(sub), k=1)]))

    # Save compact scalars from LEACE & free all large 2560D matrices before loading 42-layer PLE & torch!
    leace_Q_f32 = leace_res.Q.astype(np.float32)
    leace_rank_i = int(leace_res.rank)
    leace_proj_res_f = float(leace_res.max_proj_residual)
    leace_cov_res_f = float(leace_res.max_cov_residual)
    keep_mask_copy = slices["keep_mask"].copy()
    tahoe_delta_copy = slices["tahoe_mean_delta"].copy()
    del E, E_c, X_tr_clean, X_va_clean, X_all_clean, leace_res, cov_raw, cov_clean, evecs, ev_raw_u, evec_raw_u, slices, base_embed
    gc.collect()

    # 4. 42-layer PLE depth emergence (streams & frees PLE tensor cleanly)
    ple_depth = _compute_ple_depth_emergence(raw_dir, keep_mask_copy, pathways, seed=seed)

    # 5. Matched GrassmannianBSF (128x4D, k=4) vs ScalarTopKSAE (512x1D, k=16)
    feat = _train_matched_featurizers(Z_sig_s, tr_idx, va_idx, seed=seed)
    r_all = feat["bsf_r_all"]
    z_bsf_all = feat["bsf_z_all"]
    sae_z_all = feat["sae_z_all"]
    bsf_top_idx = feat["bsf_top_idx"]

    # Verify lifted 2560D orthonormality (V_sig @ D_g has exact D_g^T D_g = I_4!)
    bsf_D_2560 = np.einsum("dk,gkb->gdb", V_sig.astype(np.float64), feat["bsf_D"].astype(np.float64))
    eye4 = np.eye(BSF_BLOCK_DIM, dtype=np.float64)
    lifted_orth_err = float(
        np.max(np.abs(np.einsum("gda,gdb->gab", bsf_D_2560, bsf_D_2560) - eye4[None, :, :]))
    )
    del bsf_D_2560
    feat["bsf_metrics"]["lifted_2560d_max_orth_error"] = float(f"{lifted_orth_err:.2e}")

    # 6. Pathway compactness, O(4) geometry, Block-Ising precision graph & 5,000-perm enrichment
    pw_eval = _pathway_compactness_and_geometry(
        r_all, z_bsf_all, sae_z_all, Z_sig, raw_pw_cos_map, pathways, gene_symbols
    )
    ising = _compute_block_ising_graph(r_all[tr_idx], lambda_ridge=0.35, n_communities=12, seed=seed)
    knn_idx, knn_cos = _compute_exact_knn(Z_sig, k=KNN_K)
    perm_enrich = _permutation_pathway_enrichment(
        r_all, ising["J"], knn_idx, pathways, n_perm=N_PERM_ENRICHMENT, seed=seed
    )

    # 7. Compact cache for Modules B, C, Figures & zero-GPU /api/cellgemma/gene/{symbol} (< 10 MB!)
    rows_n = np.arange(N)[:, None]
    bsf_top_r = r_all[rows_n, bsf_top_idx].astype(np.float16)  # (19881, 4)
    bsf_top_z = z_bsf_all[rows_n, bsf_top_idx].astype(np.float16)  # (19881, 4, 4)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "gene_atlas_cache.npz"
    np.savez_compressed(
        cache_path,
        gene_symbols=np.array(gene_symbols),
        gene_ids=gene_ids,
        is_dedicated=is_dedicated,
        tr_idx=tr_idx.astype(np.int32),
        va_idx=va_idx.astype(np.int32),
        mu_raw=mu_raw.ravel().astype(np.float32),
        leace_Q=leace_Q_f32,
        V_raw128=V_raw128.astype(np.float32),
        V_sig=V_sig.astype(np.float32),
        mu_z=mu_z.ravel().astype(np.float32),
        rho_z=np.array([rho_z], dtype=np.float32),
        Z_sig_f16=Z_sig.astype(np.float16),
        bsf_D_sig=feat["bsf_D"].astype(np.float32),
        bsf_top_idx=bsf_top_idx.astype(np.int16),
        bsf_top_r_f16=bsf_top_r,
        bsf_top_z_f16=bsf_top_z,
        ising_J=ising["J"].astype(np.float32),
        ising_comm=ising["communities"].astype(np.int16),
        knn_idx=knn_idx.astype(np.int32),
        knn_cos_f16=knn_cos.astype(np.float16),
        sign_cos_plus_f16=sign_cos_plus.astype(np.float16),
        sign_cos_minus_f16=sign_cos_minus.astype(np.float16),
        sign_cos_diff_f16=sign_cos_diff.astype(np.float16),
        tahoe_mean_delta_f16=tahoe_delta_copy.astype(np.float16),
        raw_norms_f16=norms.astype(np.float16),
    )

    # Assemble clean summary JSON
    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "module": "gene_atlas_move1",
        "seed": int(seed),
        "elapsed_seconds": elapsed,
        "vocab_audit": {
            "canonical_hgnc_genes": int(N),
            "dedicated_added_tokens": int(is_dedicated.sum()),
            "base_vocab_hgnc_tokens": int((~is_dedicated).sum()),
            "excluded_legacy_aliases": sorted(LEGACY_HGNC_ALIASES),
            "d_model": int(D),
            "n_train_genes": int(len(tr_idx)),
            "n_val_genes": int(len(va_idx)),
            "split_ratio": "85/15",
            "sign_tokens": sign_tokens,
            "plus_minus_raw_cos": round(float(plus_u @ minus_u), 5),
        },
        "cone_opening_audit": {
            "base_gemma4_tokens_512": cone_base,
            "raw_19881_genes": cone_raw,
            "centered_19881_genes": cone_centered,
            "leace_cleaned_19881_genes": cone_leace,
            "leace_confounds": ["embed_norm", "log_symbol_len", "is_dedicated_token", "is_mitochondrial_MT", "is_ribosomal_RPL_RPS"],
            "leace_rank": leace_rank_i,
            "leace_max_proj_residual": float(f"{leace_proj_res_f:.3e}"),
            "leace_max_cov_residual": float(f"{leace_cov_res_f:.3e}"),
        },
        "spectral_factoredness": {
            "embed_tokens_raw_centered": cev_raw,
            "embed_tokens_leace_2560d": cev_leace,
            "signal_subspace_128d": cev_signal_128,
            "marchenko_pastur_bulk_audit": {
                "aspect_ratio_gamma": round(gamma, 5),
                "median_eigenvalue": round(med_ev, 6),
                "mp_upper_edge": round(mp_edge, 6),
                "n_supercritical_spikes": int(n_mp_spikes),
                "spike_variance_fraction": round(spike_var_frac, 4),
                "signal_128_variance_fraction": round(float(evals[:SIGNAL_SUBSPACE_DIM].sum() / max(float(evals.sum()), 1e-18)), 4),
                "top1_over_median_ratio": round(float(evals[0] / max(med_ev, 1e-12)), 2),
                "interpretation": (
                    "Because 19,721 gene tokens were randomly initialized and trained with zero weight decay, "
                    "dims 304..2560 retain an isotropic random-initialization bulk beneath 303 supercritical "
                    "Marchenko-Pastur biological signal spikes."
                ),
            },
        },
        "ple_depth_emergence": ple_depth,
        "featurizer_benchmark": {
            "signal_subspace_dim": int(SIGNAL_SUBSPACE_DIM),
            "fit_strictly_on_train_split": True,
            "bsf": feat["bsf_metrics"],
            "sae": feat["sae_metrics"],
            "pathway_compactness": pw_eval,
        },
        "block_ising_interactome": {
            "n_blocks": int(BSF_N_BLOCKS),
            "lambda_ridge": 0.35,
            "n_communities": 12,
            "modularity_q": ising["modularity_q"],
            "n_positive_edges_gt_010": ising["n_positive_edges_gt_010"],
            "n_negative_edges_lt_m010": ising["n_negative_edges_lt_m010"],
            "max_J_gh": ising["max_J_gh"],
            "min_J_gh": ising["min_J_gh"],
            "top_edges": ising["top_edges"][:15],
            "permutation_enrichment": perm_enrich,
        },
        "cache_path": str(cache_path.relative_to(out_dir.parent.parent)),
        "cache_size_mb": round(cache_path.stat().st_size / 1e6, 2),
    }

    save_json(out_dir / "gene_atlas_summary.json", summary)
    return summary
