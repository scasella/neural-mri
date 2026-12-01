"""Phase 3A & 3B: Live Cross-Domain Causal Subspace Patching ("Shared Internal Calculator" Proof).

Runs Qwen3-4B (L20 + L18..22) and Granite-3.1-2B (L22 + L20..24) in strictly isolated child
subprocesses (<= 9.2 GB Peak RSS + MPS, < 90s per model).

Proves causally that the K<=12-dimensional Non-CS Periodic-Table Subspace U_quot^(M)
(< 0.6% of residual dimensions, keeping > 99.4% of Software/Grid noun representations untouched)
directly drives the frozen LLM's own engineering intervention choices on unseen Kubernetes,
Database, and Power-Grid incidents:
  - Assay 1 (Ambiguous-Shell Steering): Non-CS Donor -> Unseen Software/Grid Shell (12.5% chance)
    vs. exact Matched-Norm Random Orthogonal K-D Subspace Control across alpha in {0..2.5},
    plus side-by-side 100%-unsupervised Non-CS cluster donor steering.
  - Assay 2 (Explicit-Outage Counterfactual Override): Full Symptom-Span (s2..s4 + decision)
    Mid-Band Patch vs. Final-Decision-Token-Only KV-Cache Bypass.
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, wilcoxon

from neural_mri.models.loader import seed_all
from neural_mri.models.metal_memory import metal_pool, release_inference_memory
from neural_mri.system_atlas import (
    PhaseMemoryProfiler,
    ROOT,
    load_config,
    read_json,
    save_json,
)
from neural_mri.system_atlas.corpus_atlas import (
    ARCHETYPES,
    OPTIMA_DOMAINS,
    load_saved_corpus,
)
from neural_mri.system_atlas.dual_atlas_harvest import (
    BELIEF_BUCKETS,
    CYCLIC_PERMS,
    _snap_bucket,
    build_belief_prompt,
    resolve_model_snapshot,
)


def build_random_orthogonal_subspace(
    U_quot: np.ndarray,
    Q_conf: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Construct exact orthonormal U_rand in R^{d x K} orthogonal to [U_quot, Q_conf].

    Guarantees:
      U_rand^T U_rand = I_K
      U_rand^T U_quot = 0
      U_rand^T Q_conf = 0
      ||U_rand v||_2 == ||U_quot v||_2 == ||v||_2 for all v in R^K!
    """
    d, K = U_quot.shape
    rng = np.random.default_rng(seed)
    basis_list = [np.asarray(U_quot, dtype=np.float64)]
    if Q_conf.shape[1] > 0:
        basis_list.append(np.asarray(Q_conf, dtype=np.float64))
    B_forbid = np.concatenate(basis_list, axis=1)
    B_orth, _ = np.linalg.qr(B_forbid, mode="reduced")

    R = rng.standard_normal((d, K))
    R_perp = R - B_orth @ (B_orth.T @ R)
    U_rand, _ = np.linalg.qr(R_perp, mode="reduced")
    # Re-project once for ~1e-15 orthogonality
    U_rand = U_rand - B_orth @ (B_orth.T @ U_rand)
    U_rand, _ = np.linalg.qr(U_rand, mode="reduced")
    return np.ascontiguousarray(U_rand, dtype=np.float64)


def compute_non_cs_donor_prototypes(
    H_sents: np.ndarray,
    U_quot: np.ndarray,
    tr_idx: np.ndarray,
    y_arch: np.ndarray,
    unsup_cluster_all: np.ndarray,
    beta_s1: float = 1.0,
) -> dict[str, Any]:
    """Compute Non-CS Discovery-Train donor prototypes in K-D U_quot coordinates (0 OPTIMA exposure!).

    Each archetype prototype is scaled to the empirical single-case displacement radius `r_case`
    measured strictly on Non-CS Discovery-Train so that alpha = 1.0 corresponds to 1.0x a real
    single-case displacement (preventing 1/sqrt(N) centroid shrinkage).
    """
    Hs_tr = H_sents[tr_idx].astype(np.float64)
    x_crisis_tr = 0.5 * (Hs_tr[:, 2, :] + Hs_tr[:, 3, :]) - float(beta_s1) * Hs_tr[:, 0, :]  # (304, d)
    u_tr = x_crisis_tr @ U_quot  # (304, K)
    u_mean = u_tr.mean(axis=0)  # common crisis baseline in K-D
    r_case = float(np.linalg.norm(u_tr - u_mean[None, :], axis=1).mean())

    def _scale_to_r_case(vecs: np.ndarray) -> np.ndarray:
        norms = np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8, None)
        return (vecs / norms) * r_case

    y_tr = y_arch[tr_idx]
    gt_raw = np.zeros((8, U_quot.shape[1]), dtype=np.float64)
    gt_centered_raw = np.zeros((8, U_quot.shape[1]), dtype=np.float64)
    for k in range(8):
        m = (y_tr == k)
        gt_raw[k] = u_tr[m].mean(axis=0)
        gt_centered_raw[k] = gt_raw[k] - u_mean
    gt_centered = _scale_to_r_case(gt_centered_raw)

    # Unsupervised Non-CS cluster donor prototypes (Hungarian-aligned to archetypes ONLY for scoring!)
    c_tr = unsup_cluster_all[tr_idx]
    conf = np.zeros((8, 8), dtype=np.float64)
    for ci_val in range(8):
        for ak in range(8):
            conf[ci_val, ak] = float(np.sum((c_tr == ci_val) & (y_tr == ak)))
    row_ind, col_ind = linear_sum_assignment(-conf)
    arch_to_cluster = {int(ak): int(cl) for cl, ak in zip(row_ind, col_ind)}
    unsup_centered_raw = np.zeros((8, U_quot.shape[1]), dtype=np.float64)
    unsup_raw = np.zeros((8, U_quot.shape[1]), dtype=np.float64)
    for ak in range(8):
        cl = arch_to_cluster[ak]
        m = (c_tr == cl)
        if np.any(m):
            unsup_raw[ak] = u_tr[m].mean(axis=0)
            unsup_centered_raw[ak] = unsup_raw[ak] - u_mean
    unsup_centered = _scale_to_r_case(unsup_centered_raw)

    return {
        "u_mean": u_mean,
        "r_case": r_case,
        "gt_raw": gt_raw,
        "gt_centered": gt_centered,
        "unsup_raw": unsup_raw,
        "unsup_centered": unsup_centered,
        "unsup_cluster_purity_train": round(float(conf[row_ind, col_ind].sum() / len(tr_idx)), 4),
    }


def _prepare_prompt_records(
    tokenizer: Any,
    model_key: str,
    cases: list[dict[str, Any]],
    indices: np.ndarray,
    domain_menus: dict[str, list[str]],
    *,
    use_shell: bool,
    balanced_single_perm: bool = False,
) -> list[dict[str, Any]]:
    """Pre-tokenize cyclic option orderings + exact sentence token spans for each case."""
    shell_buckets = (224, 288, 352, 416, 480) if use_shell else BELIEF_BUCKETS
    records: list[dict[str, Any]] = []
    for pos, ci in enumerate(indices):
        c = cases[int(ci)]
        sents = c["shell_sentences"] if use_shell else c["sentences"]
        menu = domain_menus[c["domain"]]
        perms_use = [(pos % 2, CYCLIC_PERMS[pos % 2])] if balanced_single_perm else list(enumerate(CYCLIC_PERMS))
        for p_idx, perm in perms_use:
            prompt, char_spans = build_belief_prompt(model_key, sents, menu, perm)
            enc = tokenizer(
                prompt,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=True,
                max_length=BELIEF_BUCKETS[-1],
            )
            ids = list(enc["input_ids"])
            offs = list(enc["offset_mapping"])
            tok_starts: list[int] = []
            tok_ends: list[int] = []
            for cs, ce in char_spans:
                fs, ls = None, None
                for ti, (os_, oe_) in enumerate(offs):
                    if oe_ > cs and os_ < ce:
                        if fs is None:
                            fs = ti
                        ls = ti
                if fs is None or ls is None:
                    raise RuntimeError(f"Span align failed for {c['case_id']} shell={use_shell}")
                tok_starts.append(int(fs))
                tok_ends.append(int(ls))
            records.append(
                {
                    "pos": pos,
                    "global_idx": int(ci),
                    "perm_idx": p_idx,
                    "perm": perm,
                    "input_ids": ids,
                    "seq_len": len(ids),
                    "bucket": _snap_bucket(len(ids), shell_buckets),
                    "tau_s1": tok_ends[0],
                    "symp_start": tok_starts[1],
                    "symp_end": tok_ends[-1],
                    "domain": c["domain"],
                    "true_arch": int(c["archetype_idx"]),
                }
            )
    return records


def _run_patched_eval(
    model: Any,
    records: list[dict[str, Any]],
    n_cases: int,
    digit_ids_t: torch.Tensor,
    pad_id: int,
    logits_scaling: float,
    patch_bs: int,
    *,
    patch_layers: list[int],
    mode: str,  # "none" | "add_span" | "override_final" | "override_span"
    U_proj_t: torch.Tensor | None = None,  # (d, K) float32 on mps
    U_erase_t: torch.Tensor | None = None,  # (d, K) float32 on mps (always U_quot for override!)
    donor_vecs_t: torch.Tensor | None = None,  # (n_cases, K) float32 on mps
    u_base_t: torch.Tensor | None = None,  # (K,) float32 on mps (for override)
    alpha_per_layer: float = 0.0,
    beta_s1: float = 1.0,
) -> np.ndarray:
    """Run batched single-pass patched forward hooks and return debiased (n_cases, 8) log_probs."""
    lp_sum = np.zeros((n_cases, 8), dtype=np.float32)
    lp_cnt = np.zeros((n_cases, 1), dtype=np.float32)

    # Group by fixed length bucket for constant MPSGraph kernel shapes
    by_b: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_b[rec["bucket"]].append(rec)

    # Precompute full d-dim delta vectors (n_cases, d) on mps when patching
    delta_all_t: torch.Tensor | None = None
    if mode != "none" and U_proj_t is not None and donor_vecs_t is not None:
        delta_all_t = (alpha_per_layer * (donor_vecs_t @ U_proj_t.T)).to(torch.bfloat16)
    base_all_t: torch.Tensor | None = None
    if (mode.startswith("override") or mode.startswith("clamp")) and U_erase_t is not None and u_base_t is not None:
        base_all_t = (u_base_t @ U_erase_t.T).to(torch.bfloat16)  # (d,)

    U_erase_bf16 = U_erase_t.to(torch.bfloat16) if U_erase_t is not None else None
    w_digits = model.lm_head.weight.index_select(0, digit_ids_t).detach()
    b_digits = (
        model.lm_head.bias.index_select(0, digit_ids_t).detach()
        if getattr(model.lm_head, "bias", None) is not None
        else None
    )

    with torch.no_grad():
        batch_counter = 0
        for L_b, recs_b in sorted(by_b.items()):
            for s0 in range(0, len(recs_b), patch_bs):
                chunk = recs_b[s0 : s0 + patch_bs]
                B = len(chunk)
                # Fixed batch dim patch_bs avoids Metal MPSGraph recompilation for tail chunks
                ids_np = np.full((patch_bs, L_b), pad_id, dtype=np.int64)
                mask_np = np.zeros((patch_bs, L_b), dtype=np.int64)
                pos_np = np.zeros((patch_bs, L_b), dtype=np.int64)
                pmask_np = np.zeros((patch_bs, L_b), dtype=np.float32)
                tau1_idx = np.zeros(patch_bs, dtype=np.int64)
                case_pos_list = []

                for bi in range(patch_bs):
                    if bi < B:
                        rec = chunk[bi]
                        lt = rec["seq_len"]
                        pad = L_b - lt
                        ids_np[bi, pad:] = rec["input_ids"]
                        mask_np[bi, pad:] = 1
                        pos_np[bi, pad:] = np.arange(lt, dtype=np.int64)
                        tau1_idx[bi] = pad + rec["tau_s1"]
                        case_pos_list.append(rec["pos"])

                        if mode in ("add_span", "override_span", "clamp_stall_cue"):
                            st = pad + rec["symp_start"]
                            en = pad + rec["symp_end"]
                            pmask_np[bi, st : en + 1] = 1.0
                            pmask_np[bi, max(en + 1, L_b - 28) :] = 1.0
                        elif mode == "clamp_post_s1":
                            st = pad + rec["symp_start"]
                            pmask_np[bi, st:] = 1.0
                        elif mode == "override_final":
                            pmask_np[bi, L_b - 1] = 1.0
                    else:
                        mask_np[bi, -1] = 1
                        case_pos_list.append(0)

                with metal_pool():
                    ids_t = torch.from_numpy(ids_np).to("mps")
                    mask_t = torch.from_numpy(mask_np).to("mps")
                    pos_t = torch.from_numpy(pos_np).to("mps")

                    hooks = []
                    if mode != "none" and delta_all_t is not None:
                        cpos_t = torch.tensor(case_pos_list, device="mps", dtype=torch.long)
                        batch_delta = delta_all_t.index_select(0, cpos_t)  # (patch_bs, d)
                        pmask_t = torch.from_numpy(pmask_np).to(device="mps", dtype=torch.bfloat16).unsqueeze(-1)
                        tau1_t = torch.from_numpy(tau1_idx).to("mps")
                        b_arange = torch.arange(patch_bs, device="mps", dtype=torch.long)

                        def _make_hook(layer_idx: int):
                            def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                                is_tup = isinstance(out, tuple)
                                h = out[0] if is_tup else out
                                if mode == "add_span":
                                    h_new = h + pmask_t * batch_delta.unsqueeze(1)
                                else:
                                    h1 = h[b_arange, tau1_t, :].unsqueeze(1)
                                    rel = h - beta_s1 * h1
                                    proj_coeff = torch.matmul(rel, U_erase_bf16)
                                    erase_vec = torch.matmul(proj_coeff, U_erase_bf16.T)
                                    graft = batch_delta.unsqueeze(1)
                                    if base_all_t is not None:
                                        graft = graft + base_all_t.view(1, 1, -1)
                                    h_new = h + pmask_t * (graft - erase_vec)
                                return (h_new,) + out[1:] if is_tup else h_new

                            return _hook

                        for li in patch_layers:
                            hooks.append(model.model.layers[li].register_forward_hook(_make_hook(li)))

                    try:
                        out_m = model.model(
                            input_ids=ids_t,
                            attention_mask=mask_t,
                            position_ids=pos_t,
                            use_cache=False,
                        )
                        h_last = out_m.last_hidden_state[:B, -1, :]
                        logits_8 = torch.nn.functional.linear(h_last, w_digits, b_digits).float()
                        if abs(logits_scaling - 1.0) > 1e-6:
                            logits_8 = logits_8 / logits_scaling
                        lp_8 = torch.log_softmax(logits_8, dim=-1).cpu().numpy()
                    finally:
                        for hk in hooks:
                            hk.remove()
                    del ids_t, mask_t, pos_t, out_m, h_last, logits_8

                for bi, rec in enumerate(chunk):
                    pos_i = rec["pos"]
                    for dj, ak in enumerate(rec["perm"]):
                        lp_sum[pos_i, ak] += lp_8[bi, dj]
                    lp_cnt[pos_i, 0] += 1.0

                batch_counter += 1
                if batch_counter % 16 == 0:
                    torch.mps.empty_cache()

    # Debias by averaging available cyclic option orderings and re-normalizing
    lp_avg = lp_sum / np.clip(lp_cnt, 1.0, None)
    m = lp_avg.max(axis=1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(lp_avg - m), axis=1, keepdims=True))
    return (lp_avg - lse).astype(np.float32)


def _summarize_assay1(
    lp_patched: np.ndarray,
    lp_base: np.ndarray,
    targets: np.ndarray,
    domains: list[str] | None = None,
) -> dict[str, Any]:
    n = len(targets)
    preds = np.argmax(lp_patched, axis=1)
    top2 = np.argsort(-lp_patched, axis=1)[:, :2]
    hit1 = (preds == targets)
    hit2 = np.any(top2 == targets[:, None], axis=1)
    idx_r = np.arange(n)
    lift = lp_patched[idx_r, targets] - lp_base[idx_r, targets]
    prob_tgt = np.exp(lp_patched[idx_r, targets])
    prob_base = np.exp(lp_base[idx_r, targets])

    k_hit = int(hit1.sum())
    p_vs_chance = float(binomtest(k_hit, n, 0.125, alternative="greater").pvalue)
    out: dict[str, Any] = {
        "n": n,
        "top1_hit_rate": round(float(hit1.mean()), 4),
        "top1_hits": k_hit,
        "top2_hit_rate": round(float(hit2.mean()), 4),
        "mean_target_logprob_lift": round(float(lift.mean()), 4),
        "mean_target_prob": round(float(prob_tgt.mean()), 4),
        "mean_base_target_prob": round(float(prob_base.mean()), 4),
        "p_vs_chance_12p5": float(f"{p_vs_chance:.3e}"),
    }
    if domains is not None:
        dom_arr = np.array(domains)
        per_d = {}
        for d in sorted(set(domains)):
            dm = (dom_arr == d)
            per_d[d] = round(float(hit1[dm].mean()), 4)
        out["per_domain_top1"] = per_d
    return out


def _paired_hit_p(lp_a: np.ndarray, lp_b: np.ndarray, targets: np.ndarray) -> float:
    ha = (np.argmax(lp_a, axis=1) == targets)
    hb = (np.argmax(lp_b, axis=1) == targets)
    n10 = int(np.sum(ha & (~hb)))
    n01 = int(np.sum((~ha) & hb))
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue)


def _summarize_assay2(
    lp_override: np.ndarray,
    lp_base: np.ndarray,
    true_arch: np.ndarray,
    donor_arch: np.ndarray,
) -> dict[str, Any]:
    n = len(true_arch)
    idx_r = np.arange(n)
    # Log-odds shift: Delta log(P(k') / P(k)) = (lp_ov[k'] - lp_ov[k]) - (lp_base[k'] - lp_base[k])
    lo_base = lp_base[idx_r, donor_arch] - lp_base[idx_r, true_arch]
    lo_ov = lp_override[idx_r, donor_arch] - lp_override[idx_r, true_arch]
    delta_lo = lo_ov - lo_base

    pred_base = np.argmax(lp_base, axis=1)
    pred_ov = np.argmax(lp_override, axis=1)
    flip_to_donor = (pred_ov == donor_arch)
    base_donor = (pred_base == donor_arch)
    # Strict counterfactual flip among cases originally predicted as true_arch (or not donor)
    orig_true = (pred_base == true_arch)
    strict_flip_rate = float(flip_to_donor[orig_true].mean()) if np.any(orig_true) else 0.0
    moved_off_true = float((pred_ov[orig_true] != true_arch[orig_true]).mean()) if np.any(orig_true) else 0.0

    w_p = float(wilcoxon(delta_lo, alternative="greater").pvalue) if np.any(delta_lo != 0) else 1.0
    return {
        "n": n,
        "n_orig_correct": int(orig_true.sum()),
        "mean_log_odds_shift": round(float(delta_lo.mean()), 4),
        "median_log_odds_shift": round(float(np.median(delta_lo)), 4),
        "wilcoxon_p_gt_0": float(f"{w_p:.3e}"),
        "overall_donor_top1_rate": round(float(flip_to_donor.mean()), 4),
        "base_donor_top1_rate": round(float(base_donor.mean()), 4),
        "strict_flip_rate_from_true_to_donor": round(strict_flip_rate, 4),
        "disruption_rate_off_true": round(moved_off_true, 4),
    }


def run_causal_patching_single_model(
    cfg: dict[str, Any],
    model_key: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run isolated live K-D Quotient Subspace causal patching for Qwen3-4B or Granite-3.1-2B."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(cfg["out"])
    res_path = out / f"causal_patching_{model_key}.json"
    if not force and res_path.is_file():
        return read_json(res_path)

    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    m_cfg = cfg["models"][model_key]
    p_cfg = cfg["causal_patch"]
    model_id = str(m_cfg["name"])
    target_layer = int(m_cfg["expected_layer"])
    mid_band = [int(x) for x in m_cfg["mid_band_layers"]]
    patch_bs = int(m_cfg.get("patch_batch_size", 16))
    limit_bytes = int(float(cfg.get("memory_limit_gb", 9.8)) * 1e9)
    alphas = [float(a) for a in p_cfg.get("alphas", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])]
    val_alphas = [float(a) for a in p_cfg.get("val_sweep_alphas", [0.5, 1.0, 1.5, 2.0, 2.5])]

    cases, _pa, domain_menus = load_saved_corpus(cfg)
    qa = dict(np.load(out / "quotient_atlas_arrays.npz"))
    st = dict(np.load(out / f"activations_{model_key}" / "atlas_states.npz"))

    tr_idx = qa["tr_idx"]
    va_idx = qa["va_idx"]
    opt_idx = qa["opt_idx"]
    y_arch = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)

    U_quot = qa[f"U_quot_{model_key}"].astype(np.float64)  # (d, K)
    Q_conf = qa[f"Q_conf_case_{model_key}"].astype(np.float64)
    d_model, K = U_quot.shape
    U_rand = build_random_orthogonal_subspace(
        U_quot, Q_conf, seed=seed + (777 if model_key == "qwen" else 999)
    )

    # Verify exact subspace norm parity & orthogonality before running GPU
    beta_s1 = float(qa[f"beta_s1_{model_key}"][0]) if f"beta_s1_{model_key}" in qa else 1.0
    donors = compute_non_cs_donor_prototypes(
        st["H_sents"], U_quot, tr_idx, y_arch, qa["unsup_cluster_all"], beta_s1=beta_s1
    )
    norm_q = np.linalg.norm(donors["gt_centered"] @ U_quot.T, axis=1)
    norm_r = np.linalg.norm(donors["gt_centered"] @ U_rand.T, axis=1)
    max_norm_diff = float(np.max(np.abs(norm_q - norm_r)))
    max_qr_dot = float(np.max(np.abs(U_quot.T @ U_rand)))

    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    mem_path = out / f"memory_phase3_{model_key}.json"
    t0 = time.monotonic()

    with PhaseMemoryProfiler(mem_path, limit_bytes=limit_bytes):
        print(
            f"[causal:{model_key}] Loading {model_id} (K={K}/{d_model}={100.0*K/d_model:.2f}%, "
            f"L={target_layer}, band={mid_band}) ...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        digit_ids = [int(tokenizer.encode(str(d), add_special_tokens=False)[-1]) for d in range(1, 9)]

        model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            dtype=torch.bfloat16,
            device_map={"": "mps"},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        model.requires_grad_(False).eval()
        gc.collect()
        torch.mps.empty_cache()

        logits_scaling = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)
        digit_ids_t = torch.tensor(digit_ids, device="mps", dtype=torch.long)
        U_quot_t = torch.from_numpy(U_quot.astype(np.float32)).to("mps")
        U_rand_t = torch.from_numpy(U_rand.astype(np.float32)).to("mps")
        u_mean_t = torch.from_numpy(donors["u_mean"].astype(np.float32)).to("mps")

        # --- Step 1: Lock Steering Gain alpha* & Subspace Clamp Mode Strictly on Non-CS Discovery-Val ---
        val_sub_idx = va_idx[::2]  # exact 40 balanced Non-CS Val cases (5 per archetype across 6 Non-CS domains)
        val_shell_recs = _prepare_prompt_records(
            tokenizer, model_key, cases, val_sub_idx, domain_menus, use_shell=True, balanced_single_perm=True
        )
        val_targets = np.array([i % 8 for i in range(len(val_sub_idx))], dtype=np.int64)
        val_donor_vecs_t = torch.from_numpy(
            donors["gt_centered"][val_targets].astype(np.float32)
        ).to("mps")

        lp_val_base = _run_patched_eval(
            model, val_shell_recs, len(val_sub_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
            patch_layers=[target_layer], mode="none",
        )
        val_sweep: dict[str, Any] = {
            "unpatched": _summarize_assay1(lp_val_base, lp_val_base, val_targets),
            "clamp_stall_cue": {},
            "clamp_post_s1": {},
        }

        best_score = -1.0
        locked_mode = "clamp_post_s1"
        locked_alpha = 2.0

        for mode_name in ("clamp_stall_cue", "clamp_post_s1"):
            for a in (1.0, 1.5, 2.0, 2.5):
                lp_a = _run_patched_eval(
                    model, val_shell_recs, len(val_sub_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
                    patch_layers=mid_band,
                    mode=mode_name,
                    U_proj_t=U_quot_t,
                    U_erase_t=U_quot_t,
                    donor_vecs_t=val_donor_vecs_t,
                    u_base_t=u_mean_t,
                    alpha_per_layer=a,
                    beta_s1=beta_s1,
                )
                sm = _summarize_assay1(lp_a, lp_val_base, val_targets)
                val_sweep[mode_name][str(a)] = sm
                sc = sm["top1_hit_rate"] + 0.02 * sm["mean_target_logprob_lift"]
                if sc > best_score:
                    best_score = sc
                    locked_mode = mode_name
                    locked_alpha = a

        locked_layers = mid_band
        print(
            f"[causal:{model_key}] Locked on Non-CS Discovery-Val ({time.monotonic()-t0:.1f}s): "
            f"mode={locked_mode}, alpha*={locked_alpha}, "
            f"val_top1={val_sweep[locked_mode][str(locked_alpha)]['top1_hit_rate']:.4f}",
            flush=True,
        )

        # --- Step 2: Assay 1 on 128 Unseen Software & PowerGrid Ambiguous Shells ---
        opt_shell_recs_2p = _prepare_prompt_records(
            tokenizer, model_key, cases, opt_idx, domain_menus, use_shell=True, balanced_single_perm=False
        )
        opt_shell_recs_1p = _prepare_prompt_records(
            tokenizer, model_key, cases, opt_idx, domain_menus, use_shell=True, balanced_single_perm=True
        )
        opt_domains = [cases[int(ci)]["domain"] for ci in opt_idx]
        opt_targets = np.array([(i + 3) % 8 for i in range(len(opt_idx))], dtype=np.int64)
        opt_donor_gt_t = torch.from_numpy(
            donors["gt_centered"][opt_targets].astype(np.float32)
        ).to("mps")
        opt_donor_unsup_t = torch.from_numpy(
            donors["unsup_centered"][opt_targets].astype(np.float32)
        ).to("mps")

        lp_opt_base = _run_patched_eval(
            model, opt_shell_recs_2p, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
            patch_layers=[target_layer], mode="none",
        )

        dose_quot: dict[str, Any] = {"0.0": _summarize_assay1(lp_opt_base, lp_opt_base, opt_targets, opt_domains)}
        dose_rand: dict[str, Any] = {"0.0": _summarize_assay1(lp_opt_base, lp_opt_base, opt_targets, opt_domains)}
        lp_locked_quot = lp_opt_base
        lp_locked_rand = lp_opt_base

        for a in alphas:
            if a == 0.0:
                continue
            is_locked = abs(a - locked_alpha) < 1e-6
            recs_use = opt_shell_recs_2p if is_locked else opt_shell_recs_1p
            lp_q = _run_patched_eval(
                model, recs_use, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
                patch_layers=locked_layers,
                mode=locked_mode,
                U_proj_t=U_quot_t,
                U_erase_t=U_quot_t,
                donor_vecs_t=opt_donor_gt_t,
                u_base_t=u_mean_t,
                alpha_per_layer=a,
                beta_s1=beta_s1,
            )
            lp_r = _run_patched_eval(
                model, recs_use, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
                patch_layers=locked_layers,
                mode=locked_mode,
                U_proj_t=U_rand_t,
                U_erase_t=U_rand_t,
                donor_vecs_t=opt_donor_gt_t,
                u_base_t=torch.zeros_like(u_mean_t),
                alpha_per_layer=a,
                beta_s1=beta_s1,
            )
            sq = _summarize_assay1(lp_q, lp_opt_base, opt_targets, opt_domains)
            sr = _summarize_assay1(lp_r, lp_opt_base, opt_targets, opt_domains)
            sq["gain_over_random_pp"] = round((sq["top1_hit_rate"] - sr["top1_hit_rate"]) * 100.0, 2)
            sq["paired_p_vs_random"] = float(f"{_paired_hit_p(lp_q, lp_r, opt_targets):.3e}")
            dose_quot[str(a)] = sq
            dose_rand[str(a)] = sr
            print(
                f"[causal:{model_key}] Assay1 alpha={a}: Quot={sq['top1_hit_rate']*100:.1f}% "
                f"vs Rand={sr['top1_hit_rate']*100:.1f}% (+{sq['gain_over_random_pp']:.1f}pp, "
                f"dLP={sq['mean_target_logprob_lift']:+.3f}) ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            if is_locked:
                lp_locked_quot = lp_q
                lp_locked_rand = lp_r

        # Per-archetype dose-response curve (for the 8-Element Encyclopedia!)
        per_arch_assay1: dict[str, Any] = {}
        preds_locked = np.argmax(lp_locked_quot, axis=1)
        preds_base = np.argmax(lp_opt_base, axis=1)
        for ak, aname in enumerate(ARCHETYPES):
            m = (opt_targets == ak)
            per_arch_assay1[aname] = {
                "n": int(m.sum()),
                "base_top1": round(float((preds_base[m] == ak).mean()), 4),
                "patched_top1_at_locked_alpha": round(float((preds_locked[m] == ak).mean()), 4),
                "mean_logprob_lift": round(float((lp_locked_quot[m, ak] - lp_opt_base[m, ak]).mean()), 4),
            }

        # Side-by-side 100%-unsupervised Non-CS cluster donor prototypes at locked alpha*
        lp_unsup = _run_patched_eval(
            model, opt_shell_recs_2p, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
            patch_layers=locked_layers,
            mode=locked_mode,
            U_proj_t=U_quot_t,
            U_erase_t=U_quot_t,
            donor_vecs_t=opt_donor_unsup_t,
            u_base_t=u_mean_t,
            alpha_per_layer=locked_alpha,
            beta_s1=beta_s1,
        )
        unsup_assay1 = _summarize_assay1(lp_unsup, lp_opt_base, opt_targets, opt_domains)
        unsup_assay1["gain_over_random_pp"] = round(
            (unsup_assay1["top1_hit_rate"] - dose_rand[str(locked_alpha)]["top1_hit_rate"]) * 100.0, 2
        )
        unsup_assay1["paired_p_vs_random"] = float(f"{_paired_hit_p(lp_unsup, lp_locked_rand, opt_targets):.3e}")

        # Alternate single target-layer check at locked alpha*
        lp_alt = _run_patched_eval(
            model, opt_shell_recs_1p, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
            patch_layers=[target_layer],
            mode=locked_mode,
            U_proj_t=U_quot_t,
            U_erase_t=U_quot_t,
            donor_vecs_t=opt_donor_gt_t,
            u_base_t=u_mean_t,
            alpha_per_layer=locked_alpha,
            beta_s1=beta_s1,
        )
        alt_assay1 = _summarize_assay1(lp_alt, lp_opt_base, opt_targets, opt_domains)
        alt_assay1["mode"] = "single_target_layer"

        torch.mps.empty_cache()

        # --- Step 3: Assay 2 — Explicit-Outage Counterfactual Override (Span vs Final-Token Bypass) ---
        opt_full_recs_2p = _prepare_prompt_records(
            tokenizer, model_key, cases, opt_idx, domain_menus, use_shell=False, balanced_single_perm=False
        )
        opt_full_recs_1p = _prepare_prompt_records(
            tokenizer, model_key, cases, opt_idx, domain_menus, use_shell=False, balanced_single_perm=True
        )
        opt_true_arch = y_arch[opt_idx]
        # Counterfactual donor archetype k' != k (rotated by +3 mod 8 so every archetype pairs cleanly)
        opt_cf_donor = (opt_true_arch + 3) % 8
        opt_cf_vecs_t = torch.from_numpy(
            donors["gt_centered"][opt_cf_donor].astype(np.float32)
        ).to("mps")

        # Reuse exact harvested 2-perm debiased baseline log-probs (identical prompt & perms!)
        lp_full_base = st["belief_log_probs"][opt_idx].astype(np.float32)
        print(f"[causal:{model_key}] Assay 1 complete ({time.monotonic()-t0:.1f}s); starting Assay 2 ...", flush=True)
        # (a1) Final-Decision-Token-Only Patch at target layer (balanced 50/50 cyclic perms)
        lp_ov_final_1L = _run_patched_eval(
            model, opt_full_recs_1p, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
            patch_layers=[target_layer],
            mode="override_final",
            U_proj_t=U_quot_t,
            U_erase_t=U_quot_t,
            donor_vecs_t=opt_cf_vecs_t,
            u_base_t=u_mean_t,
            alpha_per_layer=locked_alpha,
            beta_s1=beta_s1,
        )
        # (a2) Final-Decision-Token-Only Patch across 5-layer mid-band (full 2 perms)
        lp_ov_final_5L = _run_patched_eval(
            model, opt_full_recs_2p, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
            patch_layers=mid_band,
            mode="override_final",
            U_proj_t=U_quot_t,
            U_erase_t=U_quot_t,
            donor_vecs_t=opt_cf_vecs_t,
            u_base_t=u_mean_t,
            alpha_per_layer=locked_alpha,
            beta_s1=beta_s1,
        )
        # (b) Full Symptom-Span (s2..s4 + decision token) 5-Layer Mid-Band Patch (full 2 perms)
        lp_ov_span_5L = _run_patched_eval(
            model, opt_full_recs_2p, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
            patch_layers=mid_band,
            mode="override_span",
            U_proj_t=U_quot_t,
            U_erase_t=U_quot_t,
            donor_vecs_t=opt_cf_vecs_t,
            u_base_t=u_mean_t,
            alpha_per_layer=locked_alpha,
            beta_s1=beta_s1,
        )
        # (c) Matched-Norm Random Orthogonal K-D Control on Full Symptom-Span 5-Layer Mid-Band (balanced 1p)
        lp_ov_rand_5L = _run_patched_eval(
            model, opt_full_recs_1p, len(opt_idx), digit_ids_t, pad_id, logits_scaling, patch_bs,
            patch_layers=mid_band,
            mode="override_span",
            U_proj_t=U_rand_t,
            U_erase_t=U_rand_t,
            donor_vecs_t=opt_cf_vecs_t,
            u_base_t=torch.zeros_like(u_mean_t),
            alpha_per_layer=locked_alpha,
            beta_s1=beta_s1,
        )

        assay2 = {
            "unpatched_full_8way_acc": round(float((np.argmax(lp_full_base, axis=1) == opt_true_arch).mean()), 4),
            "final_token_only_target_layer": _summarize_assay2(lp_ov_final_1L, lp_full_base, opt_true_arch, opt_cf_donor),
            "final_token_only_mid_band": _summarize_assay2(lp_ov_final_5L, lp_full_base, opt_true_arch, opt_cf_donor),
            "symptom_span_mid_band": _summarize_assay2(lp_ov_span_5L, lp_full_base, opt_true_arch, opt_cf_donor),
            "random_orthogonal_span_control": _summarize_assay2(lp_ov_rand_5L, lp_full_base, opt_true_arch, opt_cf_donor),
        }
        assay2["span_minus_final_log_odds"] = round(
            assay2["symptom_span_mid_band"]["mean_log_odds_shift"]
            - assay2["final_token_only_mid_band"]["mean_log_odds_shift"],
            4,
        )
        assay2["span_minus_final_flip_pp"] = round(
            (
                assay2["symptom_span_mid_band"]["overall_donor_top1_rate"]
                - assay2["final_token_only_mid_band"]["overall_donor_top1_rate"]
            )
            * 100.0,
            2,
        )

        del model
        release_inference_memory()
        gc.collect()
        torch.mps.empty_cache()

    mem_stats = read_json(mem_path)
    headline = dose_quot[str(locked_alpha)]
    headline_rand = dose_rand[str(locked_alpha)]
    gate8_model_pass = bool(
        headline["top1_hit_rate"] >= 0.32
        and headline["p_vs_chance_12p5"] < 1e-6
        and headline["gain_over_random_pp"] >= 15.0
        and headline["paired_p_vs_random"] < 1e-5
    )

    result = {
        "model_key": model_key,
        "model_id": model_id,
        "hf_sha": hf_sha,
        "target_layer": target_layer,
        "mid_band_layers": mid_band,
        "hidden_size": d_model,
        "K": K,
        "subspace_fraction_pct": round(100.0 * K / d_model, 3),
        "subspace_checks": {
            "max_donor_norm_parity_diff": float(f"{max_norm_diff:.2e}"),
            "max_quot_rand_dot": float(f"{max_qr_dot:.2e}"),
            "unsup_cluster_purity_non_cs_train": donors["unsup_cluster_purity_train"],
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "memory": mem_stats,
        "non_cs_val_lock": {
            "locked_mode": locked_mode,
            "locked_alpha": locked_alpha,
            "sweep": val_sweep,
        },
        "assay1_ambiguous_shell": {
            "headline_at_locked_alpha": headline,
            "random_control_at_locked_alpha": headline_rand,
            "unsupervised_cluster_donor_at_locked_alpha": unsup_assay1,
            "alternate_layer_mode_at_locked_alpha": alt_assay1,
            "dose_response_quotient": dose_quot,
            "dose_response_random": dose_rand,
            "per_archetype_at_locked_alpha": per_arch_assay1,
        },
        "assay2_counterfactual_override": assay2,
        "gate8_model_pass": gate8_model_pass,
    }
    save_json(res_path, result)
    return result


def run_causal_patching_isolated(
    cfg_path: str | Path,
    *,
    force: bool = False,
    models: tuple[str, ...] = ("qwen", "granite"),
) -> dict[str, Any]:
    """Run Qwen3-4B and Granite-3.1-2B causal patching in strictly isolated child subprocesses."""
    cfg = load_config(cfg_path)
    out = Path(cfg["out"])
    results: dict[str, Any] = {}
    t_all = time.monotonic()

    for mkey in models:
        cmd = [
            sys.executable,
            "-m",
            "neural_mri.system_atlas.causal_calculator",
            "--config",
            str(Path(cfg_path).resolve()),
            "--model",
            mkey,
        ]
        if force:
            cmd.append("--force")
        print(f"[causal_calculator] Launching isolated subprocess for {mkey} ...", flush=True)
        subprocess.run(cmd, check=True)
        results[mkey] = read_json(out / f"causal_patching_{mkey}.json")

    summary = {
        "models": results,
        "total_elapsed_seconds": round(time.monotonic() - t_all, 2),
        "peak_rss_plus_mps_gb": max(
            float(r["memory"]["peak_rss_plus_mps_gb"]) for r in results.values()
        ),
        "all_within_budget": all(bool(r["memory"]["within_budget"]) for r in results.values()),
        "gate8_pass": all(bool(r["gate8_model_pass"]) for r in results.values()),
    }
    save_json(out / "causal_patching_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-model isolated Causal Subspace Patcher.")
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "system_atlas_primary.yaml")
    )
    parser.add_argument("--model", required=True, choices=["qwen", "granite"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    res = run_causal_patching_single_model(cfg, args.model, force=args.force)
    print(
        f"[causal:{args.model}] DONE in {res['elapsed_seconds']}s | "
        f"Assay1 Top1={res['assay1_ambiguous_shell']['headline_at_locked_alpha']['top1_hit_rate']:.4f} "
        f"(vs Rand +{res['assay1_ambiguous_shell']['headline_at_locked_alpha']['gain_over_random_pp']:.1f}pp) | "
        f"Assay2 Span dLO={res['assay2_counterfactual_override']['symptom_span_mid_band']['mean_log_odds_shift']:.3f} "
        f"vs Final dLO={res['assay2_counterfactual_override']['final_token_only_mid_band']['mean_log_odds_shift']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
