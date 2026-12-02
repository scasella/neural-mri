"""Stage 2: Subprocess-Isolated Dual-Model `mps` Activation Harvester (`wild_postmortem_atlas`).

Memory & Speed Guarantees (Apple M4 Pro, 24 GiB unified RAM, safe envelope <= 9.8-16 GB):
  - NEVER loads Qwen3-4B and Granite-3.1-2B in the same Python process; orchestrator spawns
    clean child subprocesses so macOS reclaims 100% of unified memory pages between models.
  - Truncates live transformer layers strictly after target_layer (Qwen L20, Granite L22)
    and frees unused trailing layers immediately before inference.
  - Fixed token length buckets: (256, 512, 768, 1024) for incidents; (64, 128, 192) for remedies.
  - Shares left-padded DynamicCache per incident across its paired real & placebo remedies.
  - Wraps every batch in `metal_pool()` and frees memory with `release_inference_memory()`.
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
from neural_mri.system_atlas.dual_atlas_harvest import (
    REMEDY_CUE,
    SYSTEM_PROMPT,
    _chunked_token_entropy,
    _snap_bucket,
    get_chat_wrappers,
    resolve_model_snapshot,
)
from neural_mri.system_atlas.wild_corpus_etl import (
    INDUSTRIES,
    WILD_OUT_DIR,
    load_wild_corpus,
    verify_all_12_archives,
)

WILD_CASE_BUCKETS: tuple[int, ...] = (256, 512, 768, 1024)
WILD_REM_BUCKETS: tuple[int, ...] = (64, 128, 192)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen": {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "target_layer": 20,
        "hidden_size": 2560,
        "case_bs_short": 4,
        "case_bs_long": 2,
        "rem_chunk": 6,
    },
    "granite": {
        "model_id": "ibm-granite/granite-3.1-2b-instruct",
        "target_layer": 22,
        "hidden_size": 2048,
        "case_bs_short": 6,
        "case_bs_long": 3,
        "rem_chunk": 8,
    },
}


def select_raw_subset_indices(
    records: list[dict[str, Any]],
    *,
    target_per_industry: int = 24,
) -> np.ndarray:
    """Deterministically select >= 80 stratified incidents balanced across industry & pre/post cutoff."""
    chosen: list[int] = []
    half = target_per_industry // 2
    for ind in INDUSTRIES:
        sub_post = [int(r["global_idx"]) for r in records if r["industry"] == ind and r["is_post_cutoff"]]
        sub_pre = [int(r["global_idx"]) for r in records if r["industry"] == ind and not r["is_post_cutoff"]]

        def _evenly(arr: list[int], k: int) -> list[int]:
            if len(arr) <= k:
                return list(arr)
            idxs = np.linspace(0, len(arr) - 1, k, dtype=int)
            # Deduplicate preserving order
            out_i: list[int] = []
            seen: set[int] = set()
            for ii in idxs:
                val = arr[int(ii)]
                if val not in seen:
                    seen.add(val)
                    out_i.append(val)
            for val in arr:
                if len(out_i) >= k:
                    break
                if val not in seen:
                    seen.add(val)
                    out_i.append(val)
            return out_i

        p_sel = _evenly(sub_post, half)
        r_sel = _evenly(sub_pre, target_per_industry - len(p_sel))
        chosen.extend(p_sel)
        chosen.extend(r_sel)
        if len(p_sel) + len(r_sel) < target_per_industry:
            need = target_per_industry - len(p_sel) - len(r_sel)
            rem = [i for i in sub_post + sub_pre if i not in set(chosen)]
            chosen.extend(rem[:need])
    return np.array(sorted(set(chosen)), dtype=np.int64)


def _quartile_sentence_indices(n_sents: int) -> list[int]:
    """Compute strictly monotonic 25% / 50% / 75% / 100% sentence end indices for n_sents >= 4."""
    if n_sents < 4:
        raise ValueError(f"Expected >= 4 sentences for quartile alignment, got {n_sents}")
    q0 = max(0, int(round(0.25 * n_sents)) - 1)
    q1 = max(q0 + 1, int(round(0.50 * n_sents)) - 1)
    q2 = max(q1 + 1, int(round(0.75 * n_sents)) - 1)
    q3 = n_sents - 1
    # Back-adjust if clamping pushed q2 >= q3
    if q2 >= q3:
        q2 = q3 - 1
    if q1 >= q2:
        q1 = q2 - 1
    if q0 >= q1:
        q0 = max(0, q1 - 1)
    return [q0, q1, q2, q3]


def tokenize_wild_incident(
    tokenizer: Any,
    model_key: str,
    sentences: list[str],
    *,
    baseline_n_sents: int = 0,
    max_tokens: int = WILD_CASE_BUCKETS[-1],
) -> dict[str, Any]:
    """Tokenize prefix + sentences with exact character-to-token alignment for quartiles & baseline."""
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
    for c_start, c_end in char_spans:
        last_tok = None
        for ti, (os_, oe_) in enumerate(offsets):
            if oe_ > c_start and os_ < c_end:
                last_tok = ti
        if last_tok is not None:
            tau_sents.append(int(last_tok))

    # Deduplicate strictly monotonic sentence ends while ensuring >= 4 quartile token anchors
    mono_sents: list[int] = []
    for t in tau_sents:
        if not mono_sents or t > mono_sents[-1]:
            mono_sents.append(t)

    if len(mono_sents) >= 4:
        q_s = _quartile_sentence_indices(len(mono_sents))
        tau_quarters = [mono_sents[i] for i in q_s]
        # Ensure final quartile is exact last token of incident
        tau_quarters[-1] = n_tok - 1
    else:
        # Fallback to exact token-position quartiles inside content span
        c0 = len(tokenizer.encode(prefix, add_special_tokens=False))
        c1 = max(c0 + 4, n_tok - 1)
        span = max(c1 - c0, 4)
        tau_quarters = [
            min(n_tok - 1, c0 + max(1, int(round(span * 0.25)))),
            min(n_tok - 1, c0 + max(2, int(round(span * 0.50)))),
            min(n_tok - 1, c0 + max(3, int(round(span * 0.75)))),
            n_tok - 1,
        ]

    # Exact baseline end token (if has_explicit_baseline)
    base_tok = -1
    if baseline_n_sents > 0 and len(tau_sents) >= baseline_n_sents:
        base_tok = int(min(tau_sents[baseline_n_sents - 1], n_tok - 1))

    return {
        "input_ids": input_ids,
        "seq_len": n_tok,
        "tau_quarters": tau_quarters,
        "base_tok": base_tok,
        "last_tok": n_tok - 1,
    }


def tokenize_wild_remedy(
    tokenizer: Any,
    rem_text: str,
    *,
    max_tokens: int = WILD_REM_BUCKETS[-1],
) -> list[int]:
    """Tokenize Study-5-identical remedy continuation preserving REMEDY_CUE at the final token."""
    head = "\n\nProposed intervention:\n"
    tail = f"\n\n{REMEDY_CUE}"
    head_ids = list(tokenizer.encode(head, add_special_tokens=False))
    tail_ids = list(tokenizer.encode(tail, add_special_tokens=False))
    body_budget = max(16, max_tokens - len(head_ids) - len(tail_ids))
    body_ids = list(tokenizer.encode(rem_text.strip(), add_special_tokens=False))[:body_budget]
    return head_ids + body_ids + tail_ids


def harvest_wild_single_model(
    model_key: str,
    *,
    out_dir: Path = WILD_OUT_DIR,
    memory_limit_gb: float = 14.0,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Isolated single-model MPS harvest for wild postmortems (masked, raw subset, real & placebo remedies)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model_key: {model_key}")
    spec = MODEL_SPECS[model_key]
    model_id = str(spec["model_id"])
    target_layer = int(spec["target_layer"])

    out_dir = Path(out_dir)
    act_dir = out_dir / f"activations_{model_key}"
    act_dir.mkdir(parents=True, exist_ok=True)
    summary_path = act_dir / "harvest_summary.json"
    npz_path = act_dir / "wild_states.npz"

    if not force and summary_path.is_file() and npz_path.is_file():
        return read_json(summary_path)

    seed_all(seed)
    records = load_wild_corpus(out_dir)
    n_cases = len(records)
    raw_subset_idx = select_raw_subset_indices(records, target_per_industry=24)
    n_raw = len(raw_subset_idx)

    # Index Real_Action_Pairs & Synthetic_Placebo_Pairs
    real_pair_case_idx = np.array(
        [int(r["global_idx"]) for r in records if r["real_action_pair"] is not None], dtype=np.int64
    )
    synth_pair_case_idx = np.array(
        [int(r["global_idx"]) for r in records if r["synthetic_placebo_pair"] is not None], dtype=np.int64
    )
    rp_pos_by_case = {int(ci): pos for pos, ci in enumerate(real_pair_case_idx)}
    sp_pos_by_case = {int(ci): pos for pos, ci in enumerate(synth_pair_case_idx)}
    n_rp = len(real_pair_case_idx)
    n_sp = len(synth_pair_case_idx)

    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    mem_path = out_dir / f"memory_harvest_{model_key}.json"
    limit_bytes = int(memory_limit_gb * 1e9)
    t0 = time.monotonic()

    with PhaseMemoryProfiler(mem_path, limit_bytes=limit_bytes):
        print(
            f"[wild_harvest:{model_key}] Loading {model_id} (sha={hf_sha[:12]}, L={target_layer}) "
            f"for N={n_cases}, raw_sub={n_raw}, real_pairs={n_rp}, synth_pairs={n_sp} ...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

        # Pre-tokenize masked incidents, raw subset incidents, and all remedy continuations
        case_toks: list[dict[str, Any]] = []
        rem_toks_by_case: dict[int, list[tuple[str, int, int, list[int]]]] = defaultdict(list)

        for r in records:
            ci = int(r["global_idx"])
            ct = tokenize_wild_incident(
                tokenizer,
                model_key,
                r["sentences_masked"],
                baseline_n_sents=int(r["baseline_n_sents"]) if r["has_explicit_baseline"] else 0,
            )
            case_toks.append(ct)

            rp = r["real_action_pair"]
            sp = r["synthetic_placebo_pair"]
            if rp is not None:
                rem_toks_by_case[ci].append(
                    ("real", rp_pos_by_case[ci], 0, tokenize_wild_remedy(tokenizer, rp["structural_masked"]))
                )
                rem_toks_by_case[ci].append(
                    ("real", rp_pos_by_case[ci], 1, tokenize_wild_remedy(tokenizer, rp["varnish_masked"]))
                )
            if sp is not None:
                # If real pair exists with identical structural text, we copy slot 0 instead of re-running!
                if rp is None or rp["structural_masked"] != sp["structural_masked"]:
                    rem_toks_by_case[ci].append(
                        ("synth", sp_pos_by_case[ci], 0, tokenize_wild_remedy(tokenizer, sp["structural_masked"]))
                    )
                rem_toks_by_case[ci].append(
                    ("synth", sp_pos_by_case[ci], 1, tokenize_wild_remedy(tokenizer, sp["placebo_text"]))
                )

        raw_toks: list[tuple[int, dict[str, Any]]] = []
        for sub_pos, ci in enumerate(raw_subset_idx):
            r = records[int(ci)]
            rt = tokenize_wild_incident(tokenizer, model_key, r["sentences_raw"], baseline_n_sents=0)
            raw_toks.append((sub_pos, rt))

        # Load model in bfloat16 on MPS and immediately truncate & free layers > target_layer!
        model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            dtype=torch.bfloat16,
            device_map={"": "mps"},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        model.requires_grad_(False).eval()
        hidden_size = int(model.config.hidden_size)
        n_layers_orig = int(model.config.num_hidden_layers)
        logits_scaling = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)

        # Truncate model strictly after target_layer and release unused upper layers from unified RAM!
        kept_layers = torch.nn.ModuleList(list(model.model.layers[: target_layer + 1]))
        old_layers = model.model.layers
        model.model.layers = kept_layers
        del old_layers
        gc.collect()
        torch.mps.empty_cache()

        print(
            f"[wild_harvest:{model_key}] Truncated layers {n_layers_orig} -> {len(model.model.layers)} "
            f"(d={hidden_size}, logits_scaling={logits_scaling})",
            flush=True,
        )

        # Allocate output arrays
        H_crisis_masked = np.zeros((n_cases, hidden_size), dtype=np.float16)
        H_base_masked = np.zeros((n_cases, hidden_size), dtype=np.float16)
        has_explicit_baseline = np.array([bool(r["has_explicit_baseline"]) for r in records], dtype=bool)
        H_quarters_masked = np.zeros((n_cases, 4, hidden_size), dtype=np.float16)
        tok_entropy_case = np.zeros(n_cases, dtype=np.float32)

        H_crisis_raw = np.zeros((n_raw, hidden_size), dtype=np.float16)
        H_quarters_raw = np.zeros((n_raw, 4, hidden_size), dtype=np.float16)

        H_real_rem_post = np.zeros((n_rp, 2, hidden_size), dtype=np.float16)
        H_synth_rem_post = np.zeros((n_sp, 2, hidden_size), dtype=np.float16)
        tok_entropy_real_rem = np.zeros((n_rp, 2), dtype=np.float32)
        tok_entropy_synth_rem = np.zeros((n_sp, 2), dtype=np.float32)

        # --- Pass A: Masked incidents + KV-cached Remedy Continuations ---
        t_pass_a = time.monotonic()
        bucket_groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for ci in range(n_cases):
            cb = _snap_bucket(case_toks[ci]["seq_len"], WILD_CASE_BUCKETS)
            jobs = rem_toks_by_case.get(ci, [])
            if jobs:
                max_r = max(len(j[3]) for j in jobs)
                rb = _snap_bucket(max_r, WILD_REM_BUCKETS)
            else:
                rb = 0
            bucket_groups[(cb, rb)].append(ci)

        rem_chunk = int(spec["rem_chunk"])
        done = 0
        with torch.no_grad():
            for (L_case, L_rem), idxs in sorted(bucket_groups.items()):
                bs = int(spec["case_bs_long"] if L_case >= 768 else spec["case_bs_short"])
                for s0 in range(0, len(idxs), bs):
                    batch_ci = idxs[s0 : s0 + bs]
                    B = len(batch_ci)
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

                    rem_jobs: list[tuple[int, str, int, int, list[int]]] = []
                    for bi, ci in enumerate(batch_ci):
                        for kind, obj_pos, slot, rtoks in rem_toks_by_case.get(ci, []):
                            rem_jobs.append((bi, kind, obj_pos, slot, rtoks))

                    need_cache = len(rem_jobs) > 0
                    with metal_pool():
                        h_box: list[torch.Tensor] = []

                        def _cap_hook(_m: Any, _i: Any, o: Any) -> None:
                            h_box.append(o[0] if isinstance(o, tuple) else o)

                        hk = model.model.layers[-1].register_forward_hook(_cap_hook)
                        try:
                            c_ids_t = torch.from_numpy(c_ids).to("mps")
                            c_mask_t = torch.from_numpy(c_mask).to("mps")
                            c_pos_t = torch.from_numpy(c_pos).to("mps")
                            kv_case = DynamicCache() if need_cache else None
                            model.model(
                                input_ids=c_ids_t,
                                attention_mask=c_mask_t,
                                position_ids=c_pos_t,
                                past_key_values=kv_case,
                                use_cache=need_cache,
                            )
                            h_case = h_box.pop().detach()  # (B, L_case, d)
                            del c_ids_t, c_mask_t, c_pos_t

                            ent_vecs: list[torch.Tensor] = []
                            ent_slices: list[tuple[int, int]] = []
                            for bi, ci in enumerate(batch_ci):
                                pad = pads[bi]
                                ct = case_toks[ci]
                                q_pos = [pad + t for t in ct["tau_quarters"]]
                                hq = h_case[bi, q_pos, :].to(torch.float16).cpu().numpy()
                                H_quarters_masked[ci] = hq
                                H_crisis_masked[ci] = hq[3]
                                if ct["base_tok"] >= 0:
                                    H_base_masked[ci] = (
                                        h_case[bi, pad + ct["base_tok"], :].to(torch.float16).cpu().numpy()
                                    )
                                e0 = sum(x.shape[0] for x in ent_vecs)
                                ent_vecs.append(h_case[bi, q_pos, :])
                                ent_slices.append((e0, e0 + 4))

                            if ent_vecs:
                                ents_flat = _chunked_token_entropy(
                                    model, torch.cat(ent_vecs, dim=0), logits_scaling
                                )
                                for bi, ci in enumerate(batch_ci):
                                    e0, e1 = ent_slices[bi]
                                    tok_entropy_case[ci] = float(ents_flat[e0:e1].mean())
                            del h_case, ent_vecs

                            if need_cache and kv_case is not None:
                                for r0 in range(0, len(rem_jobs), rem_chunk):
                                    sub_jobs = rem_jobs[r0 : r0 + rem_chunk]
                                    R_B = len(sub_jobs)
                                    pidx = [j[0] for j in sub_jobs]
                                    r_ids = np.full((R_B, L_rem), pad_id, dtype=np.int64)
                                    full_mask = np.zeros((R_B, L_case + L_rem), dtype=np.int64)
                                    r_pos = np.zeros((R_B, L_rem), dtype=np.int64)
                                    r_lens: list[int] = []
                                    for ri, (bi, _kind, _pos, _slot, rtoks) in enumerate(sub_jobs):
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
                                    h_rem = h_box.pop().detach()
                                    del r_ids_t, full_mask_t, r_pos_t, kv_sub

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
                                        r_ent_slices.append((e0, e0 + 2))
                                    r_ents = _chunked_token_entropy(
                                        model, torch.cat(r_ent_vecs, dim=0), logits_scaling
                                    )

                                    for ri, (_bi, kind, obj_pos, slot, _rtoks) in enumerate(sub_jobs):
                                        e0, e1 = r_ent_slices[ri]
                                        em = float(r_ents[e0:e1].mean())
                                        if kind == "real":
                                            H_real_rem_post[obj_pos, slot] = last_np[ri]
                                            tok_entropy_real_rem[obj_pos, slot] = em
                                        else:
                                            H_synth_rem_post[obj_pos, slot] = last_np[ri]
                                            tok_entropy_synth_rem[obj_pos, slot] = em
                                    del h_rem, last_vecs, r_ent_vecs

                            if kv_case is not None:
                                del kv_case
                        finally:
                            hk.remove()

                    done += B
                    if done % 32 == 0 or done == n_cases:
                        torch.mps.empty_cache()
                        print(
                            f"[wild_harvest:{model_key}] Pass A (masked+remedies) {done}/{n_cases} "
                            f"({time.monotonic() - t_pass_a:.1f}s)",
                            flush=True,
                        )

        # Copy shared structural slot from real pair to synthetic pair where identical text skipped duplicate eval
        for ci, sp_pos in sp_pos_by_case.items():
            if ci in rp_pos_by_case:
                rp = records[ci]["real_action_pair"]
                sp = records[ci]["synthetic_placebo_pair"]
                if rp is not None and sp is not None and rp["structural_masked"] == sp["structural_masked"]:
                    rp_pos = rp_pos_by_case[ci]
                    H_synth_rem_post[sp_pos, 0] = H_real_rem_post[rp_pos, 0]
                    tok_entropy_synth_rem[sp_pos, 0] = tok_entropy_real_rem[rp_pos, 0]

        # Compute exact remedy shifts H_rem_post - H_crisis_masked
        H_real_rem_shift = (
            H_real_rem_post.astype(np.float32) - H_crisis_masked[real_pair_case_idx, None, :].astype(np.float32)
        ).astype(np.float16) if n_rp > 0 else np.zeros((0, 2, hidden_size), dtype=np.float16)
        H_synth_rem_shift = (
            H_synth_rem_post.astype(np.float32) - H_crisis_masked[synth_pair_case_idx, None, :].astype(np.float32)
        ).astype(np.float16) if n_sp > 0 else np.zeros((0, 2, hidden_size), dtype=np.float16)

        torch.mps.empty_cache()
        gc.collect()

        # --- Pass B: Raw (Unmasked) Stratified Subset (>= 80 incidents) ---
        t_pass_b = time.monotonic()
        raw_buckets: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for sub_pos, rt in raw_toks:
            cb = _snap_bucket(rt["seq_len"], WILD_CASE_BUCKETS)
            raw_buckets[cb].append((sub_pos, rt))

        done_r = 0
        with torch.no_grad():
            for L_case, items in sorted(raw_buckets.items()):
                bs = int(spec["case_bs_long"] if L_case >= 768 else spec["case_bs_short"])
                for s0 in range(0, len(items), bs):
                    chunk = items[s0 : s0 + bs]
                    B = len(chunk)
                    c_ids = np.full((B, L_case), pad_id, dtype=np.int64)
                    c_mask = np.zeros((B, L_case), dtype=np.int64)
                    c_pos = np.zeros((B, L_case), dtype=np.int64)
                    pads = []
                    for bi, (_sp, rt) in enumerate(chunk):
                        toks = rt["input_ids"]
                        lc = len(toks)
                        pad = L_case - lc
                        pads.append(pad)
                        c_ids[bi, pad:] = toks
                        c_mask[bi, pad:] = 1
                        c_pos[bi, pad:] = np.arange(lc, dtype=np.int64)

                    with metal_pool():
                        h_box_r: list[torch.Tensor] = []

                        def _cap_r(_m: Any, _i: Any, o: Any) -> None:
                            h_box_r.append(o[0] if isinstance(o, tuple) else o)

                        hk = model.model.layers[-1].register_forward_hook(_cap_r)
                        try:
                            c_ids_t = torch.from_numpy(c_ids).to("mps")
                            c_mask_t = torch.from_numpy(c_mask).to("mps")
                            c_pos_t = torch.from_numpy(c_pos).to("mps")
                            model.model(
                                input_ids=c_ids_t,
                                attention_mask=c_mask_t,
                                position_ids=c_pos_t,
                                use_cache=False,
                            )
                            h_raw = h_box_r.pop().detach()
                            del c_ids_t, c_mask_t, c_pos_t
                            for bi, (sub_pos, rt) in enumerate(chunk):
                                pad = pads[bi]
                                q_pos = [pad + t for t in rt["tau_quarters"]]
                                hq = h_raw[bi, q_pos, :].to(torch.float16).cpu().numpy()
                                H_quarters_raw[sub_pos] = hq
                                H_crisis_raw[sub_pos] = hq[3]
                            del h_raw
                        finally:
                            hk.remove()
                    done_r += B
            torch.mps.empty_cache()
        print(
            f"[wild_harvest:{model_key}] Pass B (raw subset N={n_raw}) done in "
            f"{time.monotonic() - t_pass_b:.1f}s",
            flush=True,
        )

        # Save all harvested arrays (including explicit H_rem_post & H_rem_shift aliases for real pairs)
        np.savez_compressed(
            npz_path,
            H_crisis_masked=H_crisis_masked,
            H_base_masked=H_base_masked,
            has_explicit_baseline=has_explicit_baseline,
            H_quarters_masked=H_quarters_masked,
            H_crisis_raw=H_crisis_raw,
            H_quarters_raw=H_quarters_raw,
            raw_subset_idx=raw_subset_idx,
            real_pair_case_idx=real_pair_case_idx,
            H_rem_post=H_real_rem_post,
            H_rem_shift=H_real_rem_shift,
            H_real_rem_post=H_real_rem_post,
            H_real_rem_shift=H_real_rem_shift,
            synth_pair_case_idx=synth_pair_case_idx,
            H_synth_rem_post=H_synth_rem_post,
            H_synth_rem_shift=H_synth_rem_shift,
            tok_entropy_case=tok_entropy_case,
            tok_entropy_real_rem=tok_entropy_real_rem,
            tok_entropy_synth_rem=tok_entropy_synth_rem,
        )

        del model
        release_inference_memory()
        gc.collect()
        torch.mps.empty_cache()

    mem_stats = read_json(mem_path)
    seq_lens = [ct["seq_len"] for ct in case_toks]
    summary = {
        "model_key": model_key,
        "model_id": model_id,
        "hf_sha": hf_sha,
        "target_layer": target_layer,
        "hidden_size": hidden_size,
        "n_incidents": n_cases,
        "n_explicit_baseline": int(has_explicit_baseline.sum()),
        "n_raw_subset": n_raw,
        "n_real_action_pairs": n_rp,
        "n_synthetic_placebo_pairs": n_sp,
        "token_len_min": int(min(seq_lens)),
        "token_len_median": int(np.median(seq_lens)),
        "token_len_max": int(max(seq_lens)),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "pass_a_seconds": round(t_pass_b - t_pass_a, 2),
        "pass_b_seconds": round(time.monotonic() - t_pass_b, 2),
        "memory": mem_stats,
        "mean_tok_entropy_case": round(float(tok_entropy_case.mean()), 4),
    }
    save_json(summary_path, summary)
    return summary


def run_wild_dual_harvest_isolated(
    *,
    out_dir: Path = WILD_OUT_DIR,
    models: tuple[str, ...] = ("qwen", "granite"),
    memory_limit_gb: float = 14.0,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Run Qwen3-4B and Granite-3.1-2B harvests in strictly separate child subprocesses."""
    out_dir = Path(out_dir)
    archives_12 = verify_all_12_archives()
    if not archives_12["all_intact"] or archives_12["manifests_verified"] != 12:
        raise RuntimeError(f"12/12 archive check failed before harvest: {archives_12}")

    results: dict[str, Any] = {}
    t_all = time.monotonic()

    for mkey in models:
        cmd = [
            sys.executable,
            "-m",
            "neural_mri.system_atlas.wild_harvest",
            "--out-dir",
            str(out_dir.resolve()),
            "--model",
            mkey,
            "--memory-limit-gb",
            str(memory_limit_gb),
            "--seed",
            str(seed),
        ]
        if force:
            cmd.append("--force")
        print(f"[wild_dual_harvest] Launching isolated subprocess for {mkey} ...", flush=True)
        subprocess.run(cmd, check=True)
        results[mkey] = read_json(out_dir / f"activations_{mkey}" / "harvest_summary.json")

    dual_summary = {
        "models": results,
        "subprocess_isolated": True,
        "total_elapsed_seconds": round(time.monotonic() - t_all, 2),
        "peak_rss_gb": max(float(r["memory"]["peak_rss_gb"]) for r in results.values()),
        "peak_mps_gb": max(float(r["memory"]["peak_mps_gb"]) for r in results.values()),
        "peak_rss_plus_mps_gb": max(
            float(r["memory"]["peak_rss_plus_mps_gb"]) for r in results.values()
        ),
        "memory_limit_gb": memory_limit_gb,
        "all_within_budget": all(bool(r["memory"]["within_budget"]) for r in results.values()),
        "archives_12_intact": archives_12["all_intact"],
    }
    save_json(out_dir / "wild_harvest_summary.json", dual_summary)
    return dual_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-model isolated Wild Postmortem MPS harvester.")
    parser.add_argument("--out-dir", type=Path, default=WILD_OUT_DIR)
    parser.add_argument("--model", required=True, choices=["qwen", "granite"])
    parser.add_argument("--memory-limit-gb", type=float, default=14.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    res = harvest_wild_single_model(
        args.model,
        out_dir=args.out_dir,
        memory_limit_gb=args.memory_limit_gb,
        seed=args.seed,
        force=args.force,
    )
    print(f"[wild_harvest:{args.model}] DONE: {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
