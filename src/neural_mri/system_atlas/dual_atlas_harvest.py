"""Phase 1A & 1B: Subprocess-Isolated KV-Cached Dual-Model Harvester (Qwen3-4B L20 & Granite-3.1-2B L22).

Memory & Speed Guarantees (Apple M4 Pro, 24 GiB unified RAM, <= 9.8 GB Peak RSS + MPS):
  - NEVER loads Qwen3-4B and Granite-3.1-2B in the same Python process; orchestrator spawns
    clean child subprocesses so macOS reclaims 100% of unified memory pages between models.
  - Strict fixed length buckets so Metal MPSGraph compiles only a tiny constant set of kernels.
  - Shares left-padded DynamicCache at tau_4 across each case's 3 remedies (+ Parkinson's A).
  - Restores full layers for batched 8-option Behavioral Belief log-probs across 2 cyclic option
    orderings ([1..8] and [5..8, 1..4]) to eliminate position bias.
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

from neural_mri.models.loader import seed_all
from neural_mri.models.metal_memory import metal_pool, release_inference_memory
from neural_mri.system_atlas import (
    PhaseMemoryProfiler,
    ROOT,
    load_config,
    read_json,
    save_json,
)
from neural_mri.system_atlas.corpus_atlas import load_saved_corpus

CASE_BUCKETS: tuple[int, ...] = (128, 160, 224)
REM_BUCKETS: tuple[int, ...] = (64, 96, 128)
BELIEF_BUCKETS: tuple[int, ...] = (352, 400, 448, 512)

SYSTEM_PROMPT = "You are a careful systems analyst."
REMEDY_CUE = "Resulting state of the system's underlying process after this change:"
BELIEF_ASSISTANT_PREFIX = "Most effective intervention number (1-8): "

CYCLIC_PERMS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7),
    (4, 5, 6, 7, 0, 1, 2, 3),
)


def _snap_bucket(length: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if length <= b:
            return b
    return buckets[-1]


def resolve_model_snapshot(model_id: str) -> tuple[str, str]:
    """Resolve local Hugging Face snapshot directory and commit SHA."""
    from huggingface_hub import snapshot_download

    try:
        src = snapshot_download(model_id, local_files_only=True)
    except Exception:
        src = snapshot_download(model_id)
    return src, Path(src).name


def get_chat_wrappers(model_key: str) -> tuple[str, str]:
    """Return exact deterministic (prefix_before_case, user_to_assistant_bridge) for model_key."""
    if model_key == "qwen":
        prefix = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\nSystem incident report:\n"
        )
        bridge = f"<|im_end|>\n<|im_start|>assistant\n{BELIEF_ASSISTANT_PREFIX}"
    elif model_key == "granite":
        prefix = (
            f"<|start_of_role|>system<|end_of_role|>{SYSTEM_PROMPT}<|end_of_text|>\n"
            f"<|start_of_role|>user<|end_of_role|>System incident report:\n"
        )
        bridge = (
            f"<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>{BELIEF_ASSISTANT_PREFIX}"
        )
    else:
        raise ValueError(f"Unknown model_key: {model_key}")
    return prefix, bridge


def tokenize_case_with_spans(
    tokenizer: Any,
    model_key: str,
    sentences: list[str],
    max_tokens: int = 384,
) -> dict[str, Any]:
    """Tokenize prefix + sentences and map each sentence's exact character end to token index."""
    prefix, _ = get_chat_wrappers(model_key)
    parts: list[str] = [prefix]
    char_spans: list[tuple[int, int]] = []
    cur = len(prefix)
    for i, sent in enumerate(sentences):
        if i > 0:
            parts.append(" ")
            cur += 1
        s_clean = sent.strip()
        start = cur
        parts.append(s_clean)
        cur += len(s_clean)
        char_spans.append((start, cur))
    full_text = "".join(parts)

    enc = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_tokens,
    )
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
    n_tok = len(input_ids)

    tau_sents: list[int] = []
    tok_starts: list[int] = []
    for c_start, c_end in char_spans:
        first_tok = None
        last_tok = None
        for ti, (os_, oe_) in enumerate(offsets):
            if oe_ > c_start and os_ < c_end:
                if first_tok is None:
                    first_tok = ti
                last_tok = ti
        if first_tok is None or last_tok is None:
            raise RuntimeError(
                f"Failed to align sentence span ({c_start},{c_end}) in len={len(full_text)}"
            )
        tok_starts.append(int(first_tok))
        tau_sents.append(int(last_tok))

    # Enforce strict monotonic end indices tau_1 < tau_2 < ...
    for j in range(1, len(tau_sents)):
        if tau_sents[j] <= tau_sents[j - 1]:
            raise RuntimeError(f"Non-monotonic sentence token ends: {tau_sents}")

    return {
        "input_ids": input_ids,
        "seq_len": n_tok,
        "tok_starts": tok_starts,
        "tau_sents": tau_sents,
        "case_start_tok": tok_starts[0],
        "case_end_tok": tau_sents[-1],
    }


def build_belief_prompt(
    model_key: str,
    sentences: list[str],
    menu_options: list[str],
    perm: tuple[int, ...],
) -> tuple[str, list[tuple[int, int]]]:
    """Build 8-option belief prompt with exact same prefix as case harvest + return sentence char spans."""
    prefix, bridge = get_chat_wrappers(model_key)
    parts: list[str] = [prefix]
    char_spans: list[tuple[int, int]] = []
    cur = len(prefix)
    for i, sent in enumerate(sentences):
        if i > 0:
            parts.append(" ")
            cur += 1
        s_clean = sent.strip()
        start = cur
        parts.append(s_clean)
        cur += len(s_clean)
        char_spans.append((start, cur))

    lines = ["\n\nOperational intervention options:"]
    for display_idx, arch_idx in enumerate(perm):
        lines.append(f"({display_idx + 1}) {menu_options[arch_idx]}")
    lines.append(
        "\nSelect the single option number (1-8) that best addresses the core failure mechanism."
    )
    parts.append("\n".join(lines))
    parts.append(bridge)
    return "".join(parts), char_spans


def _chunked_token_entropy(
    model: Any,
    h_flat: torch.Tensor,
    logits_scaling: float,
    chunk_tokens: int = 256,
) -> np.ndarray:
    """Compute exact Shannon entropy H(p_next) of lm_head(norm(h)) in float32 chunks."""
    n = h_flat.shape[0]
    out = np.zeros(n, dtype=np.float32)
    norm_mod = model.model.norm
    lm_head = model.lm_head
    for s0 in range(0, n, chunk_tokens):
        s1 = min(n, s0 + chunk_tokens)
        hc = h_flat[s0:s1]
        logits = lm_head(norm_mod(hc)).float()
        if abs(logits_scaling - 1.0) > 1e-6:
            logits = logits / logits_scaling
        logp = torch.log_softmax(logits, dim=-1)
        p = torch.exp(logp)
        ent = -(p * logp).sum(dim=-1)
        out[s0:s1] = ent.detach().cpu().numpy().astype(np.float32)
        del hc, logits, logp, p, ent
    return out


def harvest_single_model(
    cfg: dict[str, Any],
    model_key: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run full isolated harvest for one model (Qwen3-4B L20 or Granite-3.1-2B L22)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    out = Path(cfg["out"])
    act_dir = out / f"activations_{model_key}"
    act_dir.mkdir(parents=True, exist_ok=True)
    summary_path = act_dir / "harvest_summary.json"
    npz_path = act_dir / "atlas_states.npz"

    if not force and summary_path.is_file() and npz_path.is_file():
        return read_json(summary_path)

    seed_all(int(cfg.get("seed", 42)))
    m_cfg = cfg["models"][model_key]
    model_id = str(m_cfg["name"])
    target_layer = int(m_cfg["expected_layer"])
    case_bs = int(m_cfg.get("case_batch_size", 8))
    belief_bs = int(m_cfg.get("belief_batch_size", 16))
    limit_bytes = int(float(cfg.get("memory_limit_gb", 9.8)) * 1e9)

    cases, parkinsons_a, domain_menus = load_saved_corpus(cfg)
    n_cases = len(cases)
    n_pa = len(parkinsons_a)
    pa_by_case: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for pa_i, pa in enumerate(parkinsons_a):
        pa_by_case[int(pa["global_idx"])].append((pa_i, pa))

    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    mem_path = out / f"memory_phase1_{model_key}.json"
    t0 = time.monotonic()

    with PhaseMemoryProfiler(mem_path, limit_bytes=limit_bytes):
        print(
            f"[harvest:{model_key}] Loading {model_id} (sha={hf_sha[:12]}, L={target_layer}) ...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

        digit_ids = [int(tokenizer.encode(str(d), add_special_tokens=False)[-1]) for d in range(1, 9)]

        # Pre-tokenize all 512 cases and all attached remedies
        case_toks: list[dict[str, Any]] = []
        rem_toks: list[dict[str, list[int]]] = []
        pa_rem_toks: dict[int, tuple[list[int], list[int]]] = {}

        for c in cases:
            ct = tokenize_case_with_spans(tokenizer, model_key, c["sentences"], max_tokens=384)
            ct["global_idx"] = int(c["global_idx"])
            case_toks.append(ct)

            rt_map: dict[str, list[int]] = {}
            for rk in ("stabilize", "backfire", "mismatch"):
                rem_str = f"\n\nProposed intervention:\n{c['remedies'][rk]}\n\n{REMEDY_CUE}"
                rt_map[rk] = list(tokenizer.encode(rem_str, add_special_tokens=False))
            rem_toks.append(rt_map)

        for pa_i, pa in enumerate(parkinsons_a):
            s_pol = f"\n\nProposed intervention:\n{pa['placebo_polished']}\n\n{REMEDY_CUE}"
            s_pln = f"\n\nProposed intervention:\n{pa['placebo_plain']}\n\n{REMEDY_CUE}"
            pa_rem_toks[pa_i] = (
                list(tokenizer.encode(s_pol, add_special_tokens=False)),
                list(tokenizer.encode(s_pln, add_special_tokens=False)),
            )

        # Load model in bfloat16 on MPS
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

        hidden_size = int(model.config.hidden_size)
        n_layers = int(model.config.num_hidden_layers)
        logits_scaling = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)
        print(
            f"[harvest:{model_key}] Model ready: n_layers={n_layers}, hidden={hidden_size}, "
            f"target_layer={target_layer}, logits_scaling={logits_scaling}, digit_ids={digit_ids}",
            flush=True,
        )

        # Output arrays
        H_sents = np.zeros((n_cases, 4, hidden_size), dtype=np.float16)
        H_rem = np.zeros((n_cases, 3, hidden_size), dtype=np.float16)  # 0:stab, 1:back, 2:mis
        H_pa = np.zeros((n_pa, 2, hidden_size), dtype=np.float16)  # 0:polished, 1:plain
        tok_entropy_case = np.zeros(n_cases, dtype=np.float32)
        tok_entropy_rem = np.zeros((n_cases, 3), dtype=np.float32)
        tok_entropy_pa = np.zeros((n_pa, 2), dtype=np.float32)

        # --- Stage 1: KV-Cached Case + Remedy Harvest (layers 0..target_layer) ---
        t_stage1 = time.monotonic()
        orig_layers = model.model.layers
        model.model.layers = orig_layers[: target_layer + 1]

        # Group cases by exact (case_bucket, rem_bucket) for constant MPSGraph shapes
        bucket_groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for ci in range(n_cases):
            cb = _snap_bucket(case_toks[ci]["seq_len"], CASE_BUCKETS)
            max_r = max(len(rem_toks[ci][rk]) for rk in ("stabilize", "backfire", "mismatch"))
            for pa_i, _ in pa_by_case.get(ci, []):
                max_r = max(max_r, len(pa_rem_toks[pa_i][0]), len(pa_rem_toks[pa_i][1]))
            rb = _snap_bucket(max_r, REM_BUCKETS)
            bucket_groups[(cb, rb)].append(ci)

        try:
            with torch.no_grad():
                done = 0
                for (L_case, L_rem), idxs in sorted(bucket_groups.items()):
                    for s0 in range(0, len(idxs), case_bs):
                        batch_ci = idxs[s0 : s0 + case_bs]
                        B = len(batch_ci)
                        # Always pad batch dim to fixed case_bs if B < case_bs only when needed?
                        # Actually exact B in {case_bs, remainder} is tiny (#shapes <= 12).
                        c_ids = np.full((B, L_case), pad_id, dtype=np.int64)
                        c_mask = np.zeros((B, L_case), dtype=np.int64)
                        c_pos = np.zeros((B, L_case), dtype=np.int64)
                        pads: list[int] = []
                        for bi, ci in enumerate(batch_ci):
                            toks = case_toks[ci]["input_ids"]
                            lc = len(toks)
                            pad = L_case - lc
                            pads.append(pad)
                            c_ids[bi, pad:] = toks
                            c_mask[bi, pad:] = 1
                            c_pos[bi, pad:] = np.arange(lc, dtype=np.int64)

                        # Build flat list of remedy continuations attached to this batch
                        rem_jobs: list[tuple[int, str, int, int, list[int]]] = []
                        for bi, ci in enumerate(batch_ci):
                            for r_slot, rk in enumerate(("stabilize", "backfire", "mismatch")):
                                rem_jobs.append((bi, "main", ci, r_slot, rem_toks[ci][rk]))
                            for pa_i, _ in pa_by_case.get(ci, []):
                                rem_jobs.append((bi, "pa", pa_i, 0, pa_rem_toks[pa_i][0]))
                                rem_jobs.append((bi, "pa", pa_i, 1, pa_rem_toks[pa_i][1]))

                        with metal_pool():
                            h_box: list[torch.Tensor] = []

                            def _cap_hook(_m: Any, _i: Any, o: Any) -> None:
                                h_box.append(o[0] if isinstance(o, tuple) else o)

                            hk = model.model.layers[-1].register_forward_hook(_cap_hook)
                            try:
                                c_ids_t = torch.from_numpy(c_ids).to("mps")
                                c_mask_t = torch.from_numpy(c_mask).to("mps")
                                c_pos_t = torch.from_numpy(c_pos).to("mps")
                                kv_case = DynamicCache()
                                model.model(
                                    input_ids=c_ids_t,
                                    attention_mask=c_mask_t,
                                    position_ids=c_pos_t,
                                    past_key_values=kv_case,
                                    use_cache=True,
                                )
                                h_case = h_box.pop().detach()  # (B, L_case, d)
                                del c_ids_t, c_mask_t, c_pos_t

                                # Extract s1..s4 states + mean case token entropy (sampled at s1..s4 + midpoints)
                                ent_vecs: list[torch.Tensor] = []
                                ent_slices: list[tuple[int, int]] = []
                                for bi, ci in enumerate(batch_ci):
                                    pad = pads[bi]
                                    taus = [pad + t for t in case_toks[ci]["tau_sents"]]
                                    H_sents[ci] = (
                                        h_case[bi, taus, :].to(torch.float16).cpu().numpy()
                                    )
                                    # Sample exact s1..s4 sentence-end tokens for fast exact predictive entropy
                                    sample_t = np.array(taus, dtype=np.int64)
                                    e0 = sum(x.shape[0] for x in ent_vecs)
                                    ent_vecs.append(h_case[bi, sample_t, :])
                                    ent_slices.append((e0, e0 + len(sample_t)))

                                if ent_vecs:
                                    ents_flat = _chunked_token_entropy(
                                        model, torch.cat(ent_vecs, dim=0), logits_scaling
                                    )
                                    for bi, ci in enumerate(batch_ci):
                                        e0, e1 = ent_slices[bi]
                                        tok_entropy_case[ci] = float(ents_flat[e0:e1].mean())
                                del h_case, ent_vecs

                                # Process remedy continuations in chunks of <= 12 sharing kv_case
                                rem_chunk = 12
                                for r0 in range(0, len(rem_jobs), rem_chunk):
                                    sub_jobs = rem_jobs[r0 : r0 + rem_chunk]
                                    R_B = len(sub_jobs)
                                    pidx = [j[0] for j in sub_jobs]
                                    r_ids = np.full((R_B, L_rem), pad_id, dtype=np.int64)
                                    full_mask = np.zeros((R_B, L_case + L_rem), dtype=np.int64)
                                    r_pos = np.zeros((R_B, L_rem), dtype=np.int64)
                                    r_lens: list[int] = []
                                    for ri, (bi, _kind, _idx, _slot, rtoks) in enumerate(sub_jobs):
                                        ci = batch_ci[bi]
                                        lc = case_toks[ci]["seq_len"]
                                        pad = pads[bi]
                                        lr = len(rtoks)
                                        r_lens.append(lr)
                                        r_ids[ri, :lr] = rtoks
                                        full_mask[ri, pad:L_case] = 1
                                        full_mask[ri, L_case : L_case + lr] = 1
                                        r_pos[ri, :lr] = np.arange(lc, lc + lr, dtype=np.int64)

                                    pidx_t = torch.tensor(pidx, device="mps", dtype=torch.long)
                                    kv_sub = DynamicCache()
                                    for li in range(target_layer + 1):
                                        k_src = kv_case.layers[li].keys
                                        v_src = kv_case.layers[li].values
                                        kv_sub.update(
                                            k_src.index_select(0, pidx_t),
                                            v_src.index_select(0, pidx_t),
                                            li,
                                        )
                                    del pidx_t

                                    r_ids_t = torch.from_numpy(r_ids).to("mps")
                                    full_mask_t = torch.from_numpy(full_mask).to("mps")
                                    r_pos_t = torch.from_numpy(r_pos).to("mps")
                                    model.model(
                                        input_ids=r_ids_t,
                                        attention_mask=full_mask_t,
                                        position_ids=r_pos_t,
                                        past_key_values=kv_sub,
                                        use_cache=False,
                                    )
                                    h_rem = h_box.pop().detach()  # (R_B, L_rem, d)
                                    del r_ids_t, full_mask_t, r_pos_t, kv_sub

                                    # Extract final cue state + remedy token entropy
                                    last_vecs = torch.stack(
                                        [h_rem[ri, r_lens[ri] - 1, :] for ri in range(R_B)], dim=0
                                    )
                                    last_np = last_vecs.to(torch.float16).cpu().numpy()

                                    r_ent_vecs: list[torch.Tensor] = []
                                    r_ent_slices: list[tuple[int, int]] = []
                                    for ri in range(R_B):
                                        lr = r_lens[ri]
                                        sample_r = np.array([lr // 2, lr - 1], dtype=np.int64)
                                        e0 = sum(x.shape[0] for x in r_ent_vecs)
                                        r_ent_vecs.append(h_rem[ri, sample_r, :])
                                        r_ent_slices.append((e0, e0 + len(sample_r)))
                                    r_ents = _chunked_token_entropy(
                                        model, torch.cat(r_ent_vecs, dim=0), logits_scaling
                                    )

                                    for ri, (_bi, kind, obj_idx, slot, _rtoks) in enumerate(sub_jobs):
                                        e0, e1 = r_ent_slices[ri]
                                        em = float(r_ents[e0:e1].mean())
                                        if kind == "main":
                                            H_rem[obj_idx, slot] = last_np[ri]
                                            tok_entropy_rem[obj_idx, slot] = em
                                        else:
                                            H_pa[obj_idx, slot] = last_np[ri]
                                            tok_entropy_pa[obj_idx, slot] = em
                                    del h_rem, last_vecs, r_ent_vecs

                                del kv_case
                            finally:
                                hk.remove()

                        done += B
                        if done % 64 == 0 or done == n_cases:
                            torch.mps.empty_cache()
                            print(
                                f"[harvest:{model_key}] Stage 1 cases={done}/{n_cases} "
                                f"({time.monotonic() - t_stage1:.1f}s)",
                                flush=True,
                            )
        finally:
            model.model.layers = orig_layers

        torch.mps.empty_cache()
        gc.collect()

        # --- Stage 2: Full-Model Debiased 8-Way Behavioral Belief Pass ---
        t_stage2 = time.monotonic()
        log_probs_perms = np.zeros((2, n_cases, 8), dtype=np.float32)

        for p_idx, perm in enumerate(CYCLIC_PERMS):
            # Pre-tokenize all 512 belief prompts for this cyclic ordering
            b_buckets: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
            for c in cases:
                ci = int(c["global_idx"])
                prompt, _ = build_belief_prompt(
                    model_key, c["sentences"], domain_menus[c["domain"]], perm
                )
                toks = list(tokenizer.encode(prompt, add_special_tokens=False))
                if len(toks) > BELIEF_BUCKETS[-1]:
                    toks = toks[-BELIEF_BUCKETS[-1] :]
                bb = _snap_bucket(len(toks), BELIEF_BUCKETS)
                b_buckets[bb].append((ci, toks))

            done_b = 0
            digit_ids_t = torch.tensor(digit_ids, device="mps", dtype=torch.long)
            w_digits = model.lm_head.weight.index_select(0, digit_ids_t).detach()  # (8, d)
            b_digits = (
                model.lm_head.bias.index_select(0, digit_ids_t).detach()
                if getattr(model.lm_head, "bias", None) is not None
                else None
            )
            with torch.no_grad():
                for L_b, items_b in sorted(b_buckets.items()):
                    for s0 in range(0, len(items_b), belief_bs):
                        chunk = items_b[s0 : s0 + belief_bs]
                        B = len(chunk)
                        # Pad batch dim to exact belief_bs so Metal compiles only 2-3 fixed shapes!
                        ids_np = np.full((belief_bs, L_b), pad_id, dtype=np.int64)
                        mask_np = np.zeros((belief_bs, L_b), dtype=np.int64)
                        pos_np = np.zeros((belief_bs, L_b), dtype=np.int64)
                        for bi in range(belief_bs):
                            if bi < B:
                                toks = chunk[bi][1]
                                lt = len(toks)
                                pad = L_b - lt
                                ids_np[bi, pad:] = toks
                                mask_np[bi, pad:] = 1
                                pos_np[bi, pad:] = np.arange(lt, dtype=np.int64)
                            else:
                                mask_np[bi, -1] = 1

                        with metal_pool():
                            ids_t = torch.from_numpy(ids_np).to("mps")
                            mask_t = torch.from_numpy(mask_np).to("mps")
                            pos_t = torch.from_numpy(pos_np).to("mps")
                            out_m = model.model(
                                input_ids=ids_t,
                                attention_mask=mask_t,
                                position_ids=pos_t,
                                use_cache=False,
                            )
                            h_last = out_m.last_hidden_state[:B, -1, :]  # (B, d)
                            logits_8 = torch.nn.functional.linear(h_last, w_digits, b_digits).float()
                            if abs(logits_scaling - 1.0) > 1e-6:
                                logits_8 = logits_8 / logits_scaling
                            lp_8 = torch.log_softmax(logits_8, dim=-1).cpu().numpy()
                            del ids_t, mask_t, pos_t, out_m, h_last, logits_8

                        # Unpermute display slot j -> canonical archetype index perm[j]
                        for bi, (ci, _toks) in enumerate(chunk):
                            for disp_j, arch_k in enumerate(perm):
                                log_probs_perms[p_idx, ci, arch_k] = lp_8[bi, disp_j]

                        done_b += B
                        if done_b % 128 == 0 or done_b == n_cases:
                            torch.mps.empty_cache()
                            print(
                                f"[harvest:{model_key}] Stage 2 perm {p_idx + 1}/2 cases={done_b}/{n_cases} "
                                f"({time.monotonic() - t_stage2:.1f}s)",
                                flush=True,
                            )

            print(
                f"[harvest:{model_key}] Stage 2 belief perm {p_idx + 1}/2 done "
                f"({time.monotonic() - t_stage2:.1f}s)",
                flush=True,
            )

        # Average unpermuted log-probabilities across both cyclic orderings and re-normalize
        log_probs_avg = 0.5 * (log_probs_perms[0] + log_probs_perms[1])
        # Log-sum-exp normalize so exp(belief_log_probs) sums to 1.0 exactly
        lse = np.log(np.sum(np.exp(log_probs_avg - log_probs_avg.max(axis=1, keepdims=True)), axis=1, keepdims=True)) + log_probs_avg.max(axis=1, keepdims=True)
        belief_log_probs = (log_probs_avg - lse).astype(np.float32)
        belief_probs = np.exp(belief_log_probs).astype(np.float32)

        # Quick diagnostic (strictly audit-only!) of zero-shot 8-way behavioral accuracy
        y_arch = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)
        is_opt = np.array([bool(c["is_optima"]) for c in cases])
        pred_b = np.argmax(belief_probs, axis=1)
        behav_acc_disc = float(np.mean(pred_b[~is_opt] == y_arch[~is_opt]))
        behav_acc_opt = float(np.mean(pred_b[is_opt] == y_arch[is_opt]))
        # Position bias diagnostic: agreement between perm 0 and perm 1
        perm_agree = float(
            np.mean(np.argmax(log_probs_perms[0], axis=1) == np.argmax(log_probs_perms[1], axis=1))
        )

        np.savez_compressed(
            npz_path,
            H_sents=H_sents,
            H_rem=H_rem,
            H_pa=H_pa,
            tok_entropy_case=tok_entropy_case,
            tok_entropy_rem=tok_entropy_rem,
            tok_entropy_pa=tok_entropy_pa,
            belief_log_probs=belief_log_probs,
            belief_probs=belief_probs,
            belief_log_probs_perms=log_probs_perms,
        )

        del model
        release_inference_memory()
        gc.collect()
        torch.mps.empty_cache()

    mem_stats = read_json(mem_path)
    summary = {
        "model_key": model_key,
        "model_id": model_id,
        "hf_sha": hf_sha,
        "target_layer": target_layer,
        "hidden_size": hidden_size,
        "n_cases": n_cases,
        "n_parkinsons_a": n_pa,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "stage1_seconds": round(t_stage2 - t_stage1, 2),
        "stage2_seconds": round(time.monotonic() - t_stage2, 2),
        "memory": mem_stats,
        "behavioral_8way_acc_discovery": round(behav_acc_disc, 4),
        "behavioral_8way_acc_optima": round(behav_acc_opt, 4),
        "behavioral_perm_agreement": round(perm_agree, 4),
        "mean_tok_entropy_case": round(float(tok_entropy_case.mean()), 4),
        "mean_tok_entropy_rem": round(float(tok_entropy_rem.mean()), 4),
    }
    save_json(summary_path, summary)
    return summary


def run_dual_harvest_isolated(
    cfg_path: str | Path,
    *,
    force: bool = False,
    models: tuple[str, ...] = ("qwen", "granite"),
) -> dict[str, Any]:
    """Run Qwen3-4B and Granite-3.1-2B harvests in strictly separate child subprocesses."""
    cfg = load_config(cfg_path)
    out = Path(cfg["out"])
    results: dict[str, Any] = {}
    t_all = time.monotonic()

    for mkey in models:
        cmd = [
            sys.executable,
            "-m",
            "neural_mri.system_atlas.dual_atlas_harvest",
            "--config",
            str(Path(cfg_path).resolve()),
            "--model",
            mkey,
        ]
        if force:
            cmd.append("--force")
        print(f"[dual_harvest] Launching isolated subprocess for {mkey} ...", flush=True)
        subprocess.run(cmd, check=True)
        results[mkey] = read_json(out / f"activations_{mkey}" / "harvest_summary.json")

    dual_summary = {
        "models": results,
        "total_elapsed_seconds": round(time.monotonic() - t_all, 2),
        "peak_rss_plus_mps_gb": max(
            float(r["memory"]["peak_rss_plus_mps_gb"]) for r in results.values()
        ),
        "all_within_budget": all(bool(r["memory"]["within_budget"]) for r in results.values()),
    }
    save_json(out / "dual_harvest_summary.json", dual_summary)
    return dual_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-model isolated System Atlas harvester.")
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "system_atlas_primary.yaml")
    )
    parser.add_argument("--model", required=True, choices=["qwen", "granite"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    res = harvest_single_model(cfg, args.model, force=args.force)
    print(f"[harvest:{args.model}] DONE: {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
