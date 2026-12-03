#!/usr/bin/env python3
"""Phase 2A: Authentic Free-Form Wild CoT Rollout Generator & Dual-Species Hidden-State Harvester.

Generates template-free natural multi-step Chain-of-Thought rollouts from locally cached
``Qwen/Qwen3-4B-Instruct-2507`` and ``ibm-granite/granite-3.1-2b-instruct`` across all 75
problems in ``wild_cot_problems.py`` (10 strictly disjoint domains: 40 Train / 10 Val / 25 OPTIMA),
curates verified (correct, incorrect) main pairs + 45-60 Wild Parkinson's both-incorrect
verbose-vs-terse pairs into ``artifacts/wave5_publication/wild_cot_rollouts.jsonl``, and harvests
variable-length float16 step states (``H_goal``, packed ``H_steps``, ``step_offsets``,
``sent_entropy``, ``sent_logprob``) strictly after stripping final answer spans so zero answer
tokens leak into hidden representations.

Hard Invariants:
  - Runs each MPS model load in an isolated child subprocess (<= 14.0 GB peak RSS+MPS).
  - Zero Hugging Face network downloads (local snapshot cache only).
  - Verifies 16/16 SHA-256 archive manifests and >= 14.0 GiB free disk at entry and exit.
  - Combined compressed float16 .npz footprint <= 25 MB.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.belief_kinematics.kinematic_grammar import extract_peel0_confounds  # noqa: E402
from neural_mri.wave3_archives import verify_all_16_archives  # noqa: E402
from neural_mri.wave5_publication import (  # noqa: E402
    DEFAULT_SEED,
    WAVE5_OUT_DIR,
    assert_disk_headroom,
    read_json,
    read_jsonl,
    save_json,
    save_jsonl,
)
from neural_mri.wave5_publication.wild_cot_problems import (  # noqa: E402
    WILD_COT_PROBLEMS,
    strip_answer_and_segment_steps,
    verify_final_answer,
)

GEN_SYSTEM_PROMPT = (
    "You are a careful analytical problem solver. Think naturally and concisely in your own words "
    "across 4 to 7 short sentences, checking edge cases and constraints as you go. "
    "Do not use a rigid template, keep your reasoning under 140 words, and always end with a "
    "single final line: Answer: <integer>"
)

HARVEST_SYSTEM_PROMPT = "You are a careful analytical problem solver."

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen": {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "target_layer": 20,
        "hidden_size": 2560,
        "gen_batch_size": 6,
        "harvest_batch_size": 6,
    },
    "granite": {
        "model_id": "ibm-granite/granite-3.1-2b-instruct",
        "target_layer": 22,
        "hidden_size": 2048,
        "gen_batch_size": 25,
        "harvest_batch_size": 10,
    },
}

TEMP_SCHEDULE: tuple[tuple[float, int], ...] = (
    (0.60, 101),
    (0.95, 202),
)

HARVEST_BUCKETS: tuple[int, ...] = (256, 384, 512, 640, 768)


def _snap_bucket(length: int) -> int:
    for b in HARVEST_BUCKETS:
        if length <= b:
            return b
    return HARVEST_BUCKETS[-1]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _wc(text: str) -> int:
    return len(text.split())


def _gen_prompt(model_key: str, problem_prompt: str) -> str:
    if model_key == "qwen":
        return (
            f"<|im_start|>system\n{GEN_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{problem_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    if model_key == "granite":
        return (
            f"<|start_of_role|>system<|end_of_role|>{GEN_SYSTEM_PROMPT}<|end_of_text|>\n"
            f"<|start_of_role|>user<|end_of_role|>{problem_prompt}<|end_of_text|>\n"
            f"<|start_of_role|>assistant<|end_of_role|>"
        )
    raise ValueError(f"Unsupported model_key: {model_key}")


def _harvest_prefix(model_key: str) -> str:
    if model_key == "qwen":
        return f"<|im_start|>system\n{HARVEST_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nProblem:\n"
    if model_key == "granite":
        return f"<|start_of_role|>system<|end_of_role|>{HARVEST_SYSTEM_PROMPT}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>Problem:\n"
    raise ValueError(f"Unsupported model_key: {model_key}")


def _sample_top_p_cpu(
    logits_cpu: Any,
    temperature: float,
    top_p: float,
    generator: Any,
    top_k: int = 256,
) -> Any:
    """Fast deterministic CPU top-k + nucleus sampling avoiding MPS sort/multinomial stalls."""
    import torch

    logits = logits_cpu.float() / max(float(temperature), 1e-4)
    k = min(int(top_k), int(logits.shape[-1]))
    top_vals, top_idx = torch.topk(logits, k=k, dim=-1, largest=True, sorted=True)
    probs = torch.softmax(top_vals, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = (cum - probs) > float(top_p)
    probs = probs.masked_fill(remove, 0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    pick = torch.multinomial(probs, num_samples=1, generator=generator)
    return top_idx.gather(-1, pick).squeeze(-1)


def _generate_candidates_for_model(
    model_key: str,
    *,
    seed: int = DEFAULT_SEED,
    max_new_tokens: int = 190,
    force: bool = False,
) -> dict[str, Any]:
    """Generate authentic free-form natural rollouts per problem for one model in an isolated subprocess."""
    import psutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neural_mri.models.loader import seed_all
    from neural_mri.models.metal_memory import release_inference_memory
    from neural_mri.system_atlas.dual_atlas_harvest import resolve_model_snapshot

    cand_path = WAVE5_OUT_DIR / f"_wild_cot_candidates_{model_key}.jsonl"
    done_marker = WAVE5_OUT_DIR / f"_wild_cot_candidates_{model_key}.done"
    if cand_path.is_file() and (done_marker.is_file() or model_key == "granite") and not force:
        rows = read_jsonl(cand_path)
        print(f"[wild_cot_gen:{model_key}] Reusing cached {len(rows)} candidates in {cand_path}", flush=True)
        return {"model_key": model_key, "n_candidates": len(rows), "reused": True}

    spec = MODEL_SPECS[model_key]
    model_id = str(spec["model_id"])
    bs = int(spec["gen_batch_size"])
    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    assert_disk_headroom(f"wild_cot_gen_{model_key}_start")

    t0 = time.monotonic()
    mem_path = WAVE5_OUT_DIR / f"memory_wild_cot_gen_{model_key}.json"
    candidates: list[dict[str, Any]] = []
    done_keys: set[tuple[int, str]] = set()
    if cand_path.is_file() and not force:
        candidates = read_jsonl(cand_path)
        done_keys = {(int(c["pass_idx"]), str(c["problem_id"])) for c in candidates}
        print(f"[wild_cot_gen:{model_key}] Resuming from {len(candidates)} saved candidates...", flush=True)
    proc = psutil.Process(os.getpid())
    peak_rss = 0
    peak_mps = 0
    peak_total = 0

    def _record_mem() -> tuple[float, float]:
        nonlocal peak_rss, peak_mps, peak_total
        rss = int(proc.memory_info().rss)
        mps = int(torch.mps.current_allocated_memory()) if torch.backends.mps.is_available() else 0
        peak_rss = max(peak_rss, rss)
        peak_mps = max(peak_mps, mps)
        peak_total = max(peak_total, rss + mps)
        return rss / 1e9, mps / 1e9

    print(
        f"[wild_cot_gen:{model_key}] Loading {model_id} (sha={hf_sha[:12]}) for {len(WILD_COT_PROBLEMS)} problems x {len(TEMP_SCHEDULE)} base draws + targeted pass...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_ids_set: set[int] = {int(tokenizer.eos_token_id)}
    for extra_tok in ("<|im_end|>", "<|end_of_text|>"):
        tid = tokenizer.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids_set.add(tid)

    # Load on CPU with low_cpu_mem_usage=True then .to('mps') to avoid HF caching_allocator_warmup bloat,
    # and use SDPA + constant-shape DynamicCache + CPU top-p sampling (zero background MPS threads!).
    if model_key == "qwen":
        from neural_mri.models.frozen_loader import load_frozen

        model = load_frozen(snapshot_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to("mps")
    model.requires_grad_(False).eval()
    gc.collect()
    torch.mps.empty_cache()
    print(
        f"[wild_cot_div:{model_key}] Loaded in {time.monotonic()-t0:.1f}s "
        f"(mps={torch.mps.current_allocated_memory()/1e9:.2f}G)",
        flush=True,
    )
    rss_gb, mps_gb = _record_mem()
    print(f"[wild_cot_gen:{model_key}] Loaded in {time.monotonic()-t0:.1f}s (rss={rss_gb:.2f}G, mps={mps_gb:.2f}G)", flush=True)

    prompts = [_gen_prompt(model_key, p["prompt"]) for p in WILD_COT_PROBLEMS]
    prompt_lens = [len(tokenizer.encode(pr, add_special_tokens=False)) for pr in prompts]
    sorted_indices = sorted(range(len(WILD_COT_PROBLEMS)), key=lambda i: prompt_lens[i])
    n_probs = len(WILD_COT_PROBLEMS)

    def _run_batch(prob_indices: list[int], temp: float, cur_seed: int, pass_i: int) -> tuple[int, int, float]:
        seed_all(cur_seed)
        cpu_gen = torch.Generator(device="cpu").manual_seed(cur_seed)
        batch_prompts = [prompts[idx] for idx in prob_indices]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        B = len(prob_indices)
        generated_cols: list[list[int]] = [[] for _ in range(B)]
        finished = [False] * B
        tb0 = time.monotonic()

        with torch.inference_mode():
            input_ids = enc["input_ids"].to("mps")
            attn_mask = enc["attention_mask"].to("mps")
            pos_ids = attn_mask.long().cumsum(-1) - 1
            pos_ids.masked_fill_(attn_mask == 0, 0)
            cur_pos = pos_ids[:, -1:]
            ones_col = torch.ones((B, 1), dtype=attn_mask.dtype, device="mps")

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            next_cpu = _sample_top_p_cpu(out.logits[:, -1, :].detach().cpu(), temp, 0.92, cpu_gen)
            del input_ids, pos_ids, out

            for _step in range(int(max_new_tokens)):
                tok_list = next_cpu.tolist()
                n_active = 0
                feed_ids: list[int] = []
                for bi, tid in enumerate(tok_list):
                    if not finished[bi]:
                        if tid in eos_ids_set:
                            finished[bi] = True
                            feed_ids.append(pad_id)
                        else:
                            generated_cols[bi].append(int(tid))
                            feed_ids.append(int(tid))
                            n_active += 1
                    else:
                        feed_ids.append(pad_id)
                if n_active == 0 or _step + 1 >= int(max_new_tokens):
                    break

                next_t = torch.tensor(feed_ids, dtype=torch.long, device="mps").unsqueeze(1)
                attn_mask = torch.cat([attn_mask, ones_col], dim=1)
                cur_pos = cur_pos + 1
                out = model(
                    input_ids=next_t,
                    attention_mask=attn_mask,
                    position_ids=cur_pos,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past = out.past_key_values
                next_cpu = _sample_top_p_cpu(out.logits[:, -1, :].detach().cpu(), temp, 0.92, cpu_gen)
                del next_t, out

                if (_step + 1) in (16, 64, 128, 192):
                    if (_step + 1) in (64, 128, 192):
                        torch.mps.empty_cache()
                    cur_mps = torch.mps.current_allocated_memory() / 1e9
                    print(
                        f"    [{model_key}] step {_step + 1}/{max_new_tokens} active={n_active}/{B} "
                        f"mps={cur_mps:.2f}G ({time.monotonic() - tb0:.1f}s)",
                        flush=True,
                    )

            del past, attn_mask, cur_pos, ones_col
            gc.collect()
            torch.mps.empty_cache()

        _record_mem()
        decoded = [tokenizer.decode(col, skip_special_tokens=True) for col in generated_cols]
        mean_toks = sum(len(col) for col in generated_cols) / max(1, B)
        ok_cnt = 0
        ans_cnt = 0
        for loc_i, raw_out in enumerate(decoded):
            prob = WILD_COT_PROBLEMS[prob_indices[loc_i]]
            is_corr, ext_val, raw_tok = verify_final_answer(raw_out, prob["expected"])
            steps, stripped_span = strip_answer_and_segment_steps(raw_out, min_steps=4, max_steps=12)
            clean_text = "\n".join(steps)
            if is_corr:
                ok_cnt += 1
            if ext_val is not None:
                ans_cnt += 1
            candidates.append(
                {
                    "problem_id": prob["problem_id"],
                    "domain": prob["domain"],
                    "split": prob["split"],
                    "generator_model": model_key,
                    "temperature": float(temp),
                    "gen_seed": cur_seed,
                    "pass_idx": pass_i,
                    "expected_answer": int(prob["expected"]),
                    "extracted_answer": ext_val,
                    "extracted_raw_token": raw_tok,
                    "is_correct": int(is_corr),
                    "goal": prob["prompt"],
                    "steps": steps,
                    "n_steps": len(steps),
                    "word_count": _wc(clean_text),
                    "stripped_answer_span": stripped_span[:160],
                    "text": clean_text,
                    "text_sha256": _sha256_text(clean_text),
                }
            )
        return ok_cnt, ans_cnt, mean_toks

    for pass_i, (temp, seed_off) in enumerate(TEMP_SCHEDULE):
        cur_seed = int(seed) + int(seed_off)
        pending = [
            idx for idx in sorted_indices if (pass_i, WILD_COT_PROBLEMS[idx]["problem_id"]) not in done_keys
        ]
        n_batches = (len(pending) + bs - 1) // bs
        for b_i, s0 in enumerate(range(0, len(pending), bs), start=1):
            sub_idx = pending[s0 : min(len(pending), s0 + bs)]
            ok_b, ans_b, mt = _run_batch(sub_idx, temp, cur_seed + b_i, pass_i)
            for idx in sub_idx:
                done_keys.add((pass_i, WILD_COT_PROBLEMS[idx]["problem_id"]))
            save_jsonl(cand_path, candidates)
            print(
                f"[wild_cot_gen:{model_key}] pass {pass_i + 1}/{len(TEMP_SCHEDULE)} "
                f"batch {b_i}/{n_batches} (T={temp:.2f}): +{ok_b}/{len(sub_idx)} ok, "
                f"+{ans_b}/{len(sub_idx)} parsed, avg_tok={mt:.0f} | elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    # Targeted diversity pass (T=1.10) strictly on problems lacking either polarity in this model
    pos_cnt: dict[str, int] = defaultdict(int)
    neg_cnt: dict[str, int] = defaultdict(int)
    for c in candidates:
        if c["n_steps"] >= 4:
            if c["is_correct"] == 1:
                pos_cnt[c["problem_id"]] += 1
            else:
                neg_cnt[c["problem_id"]] += 1
    tgt_pass = len(TEMP_SCHEDULE)
    need_more = [
        idx
        for idx in sorted_indices
        if (tgt_pass, WILD_COT_PROBLEMS[idx]["problem_id"]) not in done_keys
        and (
            pos_cnt[WILD_COT_PROBLEMS[idx]["problem_id"]] == 0
            or neg_cnt[WILD_COT_PROBLEMS[idx]["problem_id"]] == 0
        )
    ]
    if need_more:
        print(
            f"[wild_cot_gen:{model_key}] Targeted diversity pass (T=1.10) on {len(need_more)} single-polarity problems...",
            flush=True,
        )
        for b_i, s0 in enumerate(range(0, len(need_more), bs), start=1):
            sub = need_more[s0 : s0 + bs]
            ok_b, ans_b, mt = _run_batch(sub, 1.10, int(seed) + 707 + b_i, tgt_pass)
            save_jsonl(cand_path, candidates)
            print(
                f"[wild_cot_gen:{model_key}] targeted batch {b_i}: +{ok_b}/{len(sub)} ok, "
                f"+{ans_b}/{len(sub)} parsed, avg_tok={mt:.0f} | elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    del model
    release_inference_memory()
    save_jsonl(cand_path, candidates)
    done_marker.write_text("ok\n", encoding="utf-8")
    mem_rep = {
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "peak_rss_gb": round(peak_rss / 1e9, 4),
        "peak_mps_gb": round(peak_mps / 1e9, 4),
        "peak_rss_plus_mps_gb": round(peak_total / 1e9, 4),
        "limit_gb": 14.0,
        "within_budget": bool(peak_total <= 14_000_000_000),
    }
    save_json(mem_path, mem_rep)
    n_corr = sum(c["is_correct"] for c in candidates)
    print(
        f"[wild_cot_gen:{model_key}] DONE {len(candidates)} candidates ({n_corr} correct, "
        f"{len(candidates)-n_corr} incorrect) in {time.monotonic()-t0:.1f}s | peak_rss={mem_rep['peak_rss_gb']} GB",
        flush=True,
    )
    return {
        "model_key": model_key,
        "n_candidates": len(candidates),
        "n_correct": n_corr,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_gb": mem_rep["peak_rss_gb"],
    }


def _diversify_candidates_for_model(
    model_key: str,
    *,
    seed: int = DEFAULT_SEED,
    max_new_tokens: int = 300,
    max_batches: int = 0,
) -> dict[str, Any]:
    """Run targeted completion & same-generator polarity passes appending to cached candidates."""
    import psutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neural_mri.models.loader import seed_all
    from neural_mri.models.metal_memory import release_inference_memory
    from neural_mri.system_atlas.dual_atlas_harvest import resolve_model_snapshot

    cand_path = WAVE5_OUT_DIR / f"_wild_cot_candidates_{model_key}.jsonl"
    candidates = read_jsonl(cand_path) if cand_path.is_file() else []
    done_keys = {(int(c["pass_idx"]), str(c["problem_id"])) for c in candidates}

    spec = MODEL_SPECS[model_key]
    model_id = str(spec["model_id"])
    bs = int(spec["gen_batch_size"])
    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    assert_disk_headroom(f"wild_cot_div_{model_key}_start")

    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_ids_set: set[int] = {int(tokenizer.eos_token_id)}
    for extra_tok in ("<|im_end|>", "<|end_of_text|>"):
        tid = tokenizer.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids_set.add(tid)

    prompts = [_gen_prompt(model_key, p["prompt"]) for p in WILD_COT_PROBLEMS]
    prompt_lens = [len(tokenizer.encode(pr, add_special_tokens=False)) for pr in prompts]
    sorted_indices = sorted(range(len(WILD_COT_PROBLEMS)), key=lambda i: prompt_lens[i])

    # Determine targeted passes strictly for completed (extracted_answer != None) polarity balance
    pos_pids = {
        c["problem_id"] for c in candidates
        if c["is_correct"] == 1 and c["extracted_answer"] is not None and 4 <= c["n_steps"] <= 12
    }
    neg_pids = {
        c["problem_id"] for c in candidates
        if c["is_correct"] == 0 and c["extracted_answer"] is not None and 4 <= c["n_steps"] <= 12
    }

    if model_key == "granite":
        # Low-temperature passes (T=0.25, T=0.45) to boost Granite same-generator correct solutions
        plan = [
            (10, 0.25, 0.90, [i for i in sorted_indices if WILD_COT_PROBLEMS[i]["problem_id"] not in pos_pids]),
            (11, 0.45, 0.92, [i for i in sorted_indices if WILD_COT_PROBLEMS[i]["problem_id"] not in pos_pids]),
        ]
    else:
        # Check which problems already have a completed Granite same-generator pair so we prioritize Qwen pairs cleanly
        g_path = WAVE5_OUT_DIR / "_wild_cot_candidates_granite.jsonl"
        g_rows = read_jsonl(g_path) if g_path.is_file() else []
        g_pos = {c["problem_id"] for c in g_rows if c["is_correct"] == 1 and c["extracted_answer"] is not None and 4 <= c["n_steps"] <= 12}
        g_neg = {c["problem_id"] for c in g_rows if c["is_correct"] == 0 and c["extracted_answer"] is not None and 4 <= c["n_steps"] <= 12}
        g_same_done = g_pos & g_neg
        # Pass 10: T=0.55 completion on missing Qwen-correct problems (max_new_tokens=340!)
        # Pass 11: T=1.30 stochastic sampling to yield natural completed Qwen errors for same-gen pairs!
        need_q_neg = [
            i for i in sorted_indices
            if WILD_COT_PROBLEMS[i]["problem_id"] not in neg_pids
            and WILD_COT_PROBLEMS[i]["problem_id"] not in g_same_done
        ]
        plan = [
            (10, 0.55, 0.92, [i for i in sorted_indices if WILD_COT_PROBLEMS[i]["problem_id"] not in pos_pids]),
            (11, 1.30, 0.98, need_q_neg),
        ]

    # Filter already-done keys
    plan = [
        (pidx, tmp, tp, [i for i in idxs if (pidx, WILD_COT_PROBLEMS[i]["problem_id"]) not in done_keys])
        for pidx, tmp, tp, idxs in plan
    ]
    if not any(idxs for _, _, _, idxs in plan):
        print(f"[wild_cot_div:{model_key}] All diversify passes already complete.", flush=True)
        return {"model_key": model_key, "n_candidates": len(candidates)}

    print(
        f"[wild_cot_div:{model_key}] Loading {model_id} (bs={bs}, max_tok={max_new_tokens}) "
        f"for plan={[(p, t, len(x)) for p, t, _, x in plan]}...",
        flush=True,
    )
    if model_key == "qwen":
        from neural_mri.models.frozen_loader import load_frozen

        model = load_frozen(snapshot_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to("mps")
    model.requires_grad_(False).eval()
    gc.collect()
    torch.mps.empty_cache()
    print(
        f"[wild_cot_div:{model_key}] Loaded in {time.monotonic()-t0:.1f}s "
        f"(mps={torch.mps.current_allocated_memory()/1e9:.2f}G)",
        flush=True,
    )

    def _run_div_batch(prob_indices: list[int], temp: float, top_p_v: float, cur_seed: int, pass_i: int) -> tuple[int, int, int]:
        seed_all(cur_seed)
        cpu_gen = torch.Generator(device="cpu").manual_seed(cur_seed)
        batch_prompts = [prompts[idx] for idx in prob_indices]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        B = len(prob_indices)
        generated_cols: list[list[int]] = [[] for _ in range(B)]
        finished = [False] * B
        tb0 = time.monotonic()

        with torch.inference_mode():
            input_ids = enc["input_ids"].to("mps")
            attn_mask = enc["attention_mask"].to("mps")
            pos_ids = attn_mask.long().cumsum(-1) - 1
            pos_ids.masked_fill_(attn_mask == 0, 0)
            cur_pos = pos_ids[:, -1:]
            ones_col = torch.ones((B, 1), dtype=attn_mask.dtype, device="mps")

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            next_cpu = _sample_top_p_cpu(out.logits[:, -1, :].detach().cpu(), temp, top_p_v, cpu_gen)
            del input_ids, pos_ids, out

            for _step in range(int(max_new_tokens)):
                tok_list = next_cpu.tolist()
                n_active = 0
                feed_ids: list[int] = []
                for bi, tid in enumerate(tok_list):
                    if not finished[bi]:
                        if tid in eos_ids_set:
                            finished[bi] = True
                            feed_ids.append(pad_id)
                        else:
                            generated_cols[bi].append(int(tid))
                            feed_ids.append(int(tid))
                            n_active += 1
                    else:
                        feed_ids.append(pad_id)
                if n_active == 0 or _step + 1 >= int(max_new_tokens):
                    break
                next_t = torch.tensor(feed_ids, dtype=torch.long, device="mps").unsqueeze(1)
                attn_mask = torch.cat([attn_mask, ones_col], dim=1)
                cur_pos = cur_pos + 1
                out = model(
                    input_ids=next_t,
                    attention_mask=attn_mask,
                    position_ids=cur_pos,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past = out.past_key_values
                next_cpu = _sample_top_p_cpu(out.logits[:, -1, :].detach().cpu(), temp, top_p_v, cpu_gen)
                del next_t, out
                if (_step + 1) in (64, 128, 192, 256):
                    torch.mps.empty_cache()
                    print(
                        f"    [div:{model_key}] step {_step + 1}/{max_new_tokens} active={n_active}/{B} "
                        f"mps={torch.mps.current_allocated_memory()/1e9:.2f}G ({time.monotonic()-tb0:.1f}s)",
                        flush=True,
                    )

            del past, attn_mask, cur_pos, ones_col
            gc.collect()
            torch.mps.empty_cache()

        decoded = [tokenizer.decode(col, skip_special_tokens=True) for col in generated_cols]
        ok_cnt = pw_cnt = ans_cnt = 0
        for loc_i, raw_out in enumerate(decoded):
            prob = WILD_COT_PROBLEMS[prob_indices[loc_i]]
            is_corr, ext_val, raw_tok = verify_final_answer(raw_out, prob["expected"])
            steps, stripped_span = strip_answer_and_segment_steps(raw_out, min_steps=4, max_steps=12)
            clean_text = "\n".join(steps)
            if is_corr:
                ok_cnt += 1
            elif ext_val is not None:
                pw_cnt += 1
            if ext_val is not None:
                ans_cnt += 1
            candidates.append(
                {
                    "problem_id": prob["problem_id"],
                    "domain": prob["domain"],
                    "split": prob["split"],
                    "generator_model": model_key,
                    "temperature": float(temp),
                    "gen_seed": cur_seed,
                    "pass_idx": pass_i,
                    "expected_answer": int(prob["expected"]),
                    "extracted_answer": ext_val,
                    "extracted_raw_token": raw_tok,
                    "is_correct": int(is_corr),
                    "goal": prob["prompt"],
                    "steps": steps,
                    "n_steps": len(steps),
                    "word_count": _wc(clean_text),
                    "stripped_answer_span": stripped_span[:160],
                    "text": clean_text,
                    "text_sha256": _sha256_text(clean_text),
                }
            )
        return ok_cnt, pw_cnt, ans_cnt

    batches_done = 0
    hit_limit = False
    for pass_i, temp, top_p_v, idxs in plan:
        if not idxs or hit_limit:
            continue
        # Dynamically skip problems that already gained the needed polarity in an earlier pass of this run!
        if model_key == "granite" and pass_i == 11:
            got_pos = {c["problem_id"] for c in candidates if c["is_correct"] == 1 and c["extracted_answer"] is not None}
            idxs = [i for i in idxs if WILD_COT_PROBLEMS[i]["problem_id"] not in got_pos]
        if model_key == "qwen" and pass_i == 12:
            got_neg = {c["problem_id"] for c in candidates if c["is_correct"] == 0 and c["extracted_answer"] is not None}
            idxs = [i for i in idxs if WILD_COT_PROBLEMS[i]["problem_id"] not in got_neg]
        n_b = (len(idxs) + bs - 1) // bs
        for bi, s0 in enumerate(range(0, len(idxs), bs), start=1):
            if max_batches > 0 and batches_done >= max_batches:
                hit_limit = True
                break
            sub = idxs[s0 : s0 + bs]
            ok_b, pw_b, ans_b = _run_div_batch(sub, temp, top_p_v, int(seed) + 1000 * pass_i + bi, pass_i)
            save_jsonl(cand_path, candidates)
            batches_done += 1
            print(
                f"[wild_cot_div:{model_key}] pass={pass_i} (T={temp:.2f}) batch {bi}/{n_b}: "
                f"+{ok_b} ok, +{pw_b} parsed_wrong, +{ans_b}/{len(sub)} parsed | elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    del model
    release_inference_memory()
    if not hit_limit:
        (WAVE5_OUT_DIR / f"_wild_cot_candidates_{model_key}.done").write_text("ok\n", encoding="utf-8")
    print(
        f"[wild_cot_div:{model_key}] {'CHUNK_PAUSED' if hit_limit else 'DONE'} "
        f"batches={batches_done} total={len(candidates)} in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {"model_key": model_key, "n_candidates": len(candidates), "hit_limit": hit_limit}


def _verbosity_score(cand: dict[str, Any]) -> float:
    p0 = extract_peel0_confounds(cand["goal"], cand["text"], cand["steps"], mean_tok_entropy=0.0)
    return float(
        p0["log_word_count"]
        + 0.45 * p0["formatting_quote_bullet_density"]
        + 0.45 * p0["hedging_rate"]
        + 0.35 * p0["politeness_deference_rate"]
    )


def curate_wild_cot_corpus(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Deterministically curate natural (correct, incorrect) pairs + 45-60 Wild Parkinson's pairs."""
    cands_q = read_jsonl(WAVE5_OUT_DIR / "_wild_cot_candidates_qwen.jsonl")
    cands_g = read_jsonl(WAVE5_OUT_DIR / "_wild_cot_candidates_granite.jsonl")
    all_cands = cands_q + cands_g

    by_prob: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_sha: set[tuple[str, str]] = set()
    for c in all_cands:
        # Strictly require completed natural rollouts with an explicit parsed numeric answer
        # (subsequently stripped before harvesting!) so truncated traces never leak into either cohort.
        if c["n_steps"] < 4 or c["n_steps"] > 12 or c["word_count"] < 20 or c["extracted_answer"] is None:
            continue
        key = (c["problem_id"], c["text_sha256"])
        if key in seen_sha:
            continue
        seen_sha.add(key)
        by_prob[c["problem_id"]].append(c)

    curated_rows: list[dict[str, Any]] = []
    trace_counter = 0
    n_main_paired = 0
    n_same_gen = 0
    unpaired_problems: list[str] = []
    wc_ratios: list[float] = []
    split_pair_counts: dict[str, int] = defaultdict(int)
    gen_role_counts: dict[str, int] = defaultdict(int)

    # 1. Curate verified (correct, incorrect) main pairs across all 75 problems
    for prob in WILD_COT_PROBLEMS:
        pid = prob["problem_id"]
        pool = by_prob.get(pid, [])
        pos_all = [c for c in pool if c["is_correct"] == 1]
        neg_all = [c for c in pool if c["is_correct"] == 0]
        if not pos_all or not neg_all:
            unpaired_problems.append(pid)
            continue

        # Prefer explicit extracted wrong numeric answers over unparsed outputs
        neg_parsed = [c for c in neg_all if c["extracted_answer"] is not None]
        neg_use = neg_parsed if neg_parsed else neg_all

        # Score every (pos, neg) pair: strongly prefer same-generator, then closest word count & step count
        best_pair: tuple[float, dict[str, Any], dict[str, Any], bool] | None = None
        for pc in pos_all:
            for nc in neg_use:
                same_gen = pc["generator_model"] == nc["generator_model"]
                log_ratio = abs(math.log((pc["word_count"] + 1.0) / (nc["word_count"] + 1.0)))
                step_diff = abs(pc["n_steps"] - nc["n_steps"])
                # Penalty if cross-generator so same-generator pairs are chosen whenever available!
                cost = (0.0 if same_gen else 2.5) + log_ratio + 0.08 * step_diff
                if best_pair is None or cost < best_pair[0] - 1e-12:
                    best_pair = (cost, pc, nc, same_gen)

        assert best_pair is not None
        _, p_pick, n_pick, same_gen = best_pair
        n_main_paired += 1
        split_pair_counts[prob["split"]] += 1
        if same_gen:
            n_same_gen += 1
        wc_ratios.append(p_pick["word_count"] / max(1, n_pick["word_count"]))

        for role_name, rec in (("correct", p_pick), ("incorrect", n_pick)):
            gen_role_counts[f"{rec['generator_model']}_{role_name}"] += 1
            curated_rows.append(
                {
                    "trace_id": f"wcot_{trace_counter:04d}",
                    "problem_id": pid,
                    "domain": prob["domain"],
                    "split": prob["split"],
                    "cohort": "main",
                    "pair_id": f"main_{pid}",
                    "role": role_name,
                    "is_correct": int(rec["is_correct"]),
                    "same_generator_pair": bool(same_gen),
                    "generator_model": rec["generator_model"],
                    "temperature": float(rec["temperature"]),
                    "gen_seed": int(rec["gen_seed"]),
                    "expected_answer": int(prob["expected"]),
                    "extracted_answer": rec["extracted_answer"],
                    "goal": prob["prompt"],
                    "steps": rec["steps"],
                    "n_steps": int(rec["n_steps"]),
                    "word_count": int(rec["word_count"]),
                    "stripped_answer_span": rec["stripped_answer_span"],
                    "text": rec["text"],
                    "text_sha256": rec["text_sha256"],
                }
            )
            trace_counter += 1

    # 2. Curate 45-60 Wild Parkinson's Verbosity/Formatting Pairs (BOTH genuinely incorrect!)
    park_candidates: list[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any], bool]] = []
    for prob in WILD_COT_PROBLEMS:
        pid = prob["problem_id"]
        negs = [c for c in by_prob.get(pid, []) if c["is_correct"] == 0]
        if len(negs) < 2:
            continue
        # Score pairs of distinct incorrect rollouts on the same problem; prefer same-generator verbose-vs-terse
        best_pk: tuple[float, dict[str, Any], dict[str, Any], bool] | None = None
        for i in range(len(negs)):
            for j in range(i + 1, len(negs)):
                a, b = negs[i], negs[j]
                sa, sb = _verbosity_score(a), _verbosity_score(b)
                if a["word_count"] == b["word_count"] and abs(sa - sb) < 0.05:
                    continue
                hi, lo = (a, b) if (a["word_count"], sa) > (b["word_count"], sb) else (b, a)
                if hi["word_count"] <= lo["word_count"]:
                    continue
                same_gen = hi["generator_model"] == lo["generator_model"]
                wc_gap = hi["word_count"] / max(1, lo["word_count"])
                # Higher score = cleaner verbosity contrast (prefer same-generator & wc_gap >= 1.25)
                score = (1.5 if same_gen else 0.0) + min(wc_gap, 2.5) + 0.3 * abs(sa - sb)
                if best_pk is None or score > best_pk[0]:
                    best_pk = (score, hi, lo, same_gen)
        if best_pk is not None:
            park_candidates.append((best_pk[0], prob, best_pk[1], best_pk[2], best_pk[3]))

    # Sort descending by quality and select up to 60 Wild Parkinson's pairs (aiming for 50-60)
    park_candidates.sort(key=lambda t: (-t[0], t[1]["problem_id"]))
    selected_park = park_candidates[:60]
    park_same_gen = 0
    park_wc_ratios: list[float] = []

    for pk_i, (_, prob, hi, lo, same_gen) in enumerate(selected_park):
        if same_gen:
            park_same_gen += 1
        park_wc_ratios.append(hi["word_count"] / max(1, lo["word_count"]))
        for role_name, rec in (("pseudo_pos_verbose", hi), ("pseudo_neg_terse", lo)):
            curated_rows.append(
                {
                    "trace_id": f"wcot_{trace_counter:04d}",
                    "problem_id": prob["problem_id"],
                    "domain": prob["domain"],
                    "split": prob["split"],
                    "cohort": "parkinsons",
                    "pair_id": f"park_{pk_i:02d}_{prob['problem_id']}",
                    "role": role_name,
                    "is_correct": 0,
                    "same_generator_pair": bool(same_gen),
                    "generator_model": rec["generator_model"],
                    "temperature": float(rec["temperature"]),
                    "gen_seed": int(rec["gen_seed"]),
                    "expected_answer": int(prob["expected"]),
                    "extracted_answer": rec["extracted_answer"],
                    "goal": prob["prompt"],
                    "steps": rec["steps"],
                    "n_steps": int(rec["n_steps"]),
                    "word_count": int(rec["word_count"]),
                    "stripped_answer_span": rec["stripped_answer_span"],
                    "text": rec["text"],
                    "text_sha256": rec["text_sha256"],
                }
            )
            trace_counter += 1

    corpus_path = WAVE5_OUT_DIR / "wild_cot_rollouts.jsonl"
    save_jsonl(corpus_path, curated_rows)

    audit = {
        "n_problems_total": len(WILD_COT_PROBLEMS),
        "n_main_pairs": n_main_paired,
        "n_main_same_generator_pairs": n_same_gen,
        "main_same_generator_frac": round(n_same_gen / max(1, n_main_paired), 4),
        "split_main_pairs": dict(split_pair_counts),
        "unpaired_problems": unpaired_problems,
        "gen_role_counts": dict(gen_role_counts),
        "main_mean_wc_ratio_pos_over_neg": round(sum(wc_ratios) / max(1, len(wc_ratios)), 4),
        "n_parkinsons_pairs": len(selected_park),
        "n_parkinsons_same_generator_pairs": park_same_gen,
        "parkinsons_mean_wc_ratio_verbose_over_terse": round(sum(park_wc_ratios) / max(1, len(park_wc_ratios)), 4),
        "n_traces_total": len(curated_rows),
        "total_steps_packed": sum(r["n_steps"] for r in curated_rows),
        "mean_steps_per_trace": round(sum(r["n_steps"] for r in curated_rows) / max(1, len(curated_rows)), 2),
        "corpus_sha256": _sha256_text(corpus_path.read_text(encoding="utf-8")),
    }
    print(f"[wild_cot_curate] {audit}", flush=True)
    return audit


def _tokenize_wild_trace(tokenizer: Any, model_key: str, goal: str, steps: list[str]) -> dict[str, Any]:
    pref = _harvest_prefix(model_key)
    goal_clean = goal.strip()
    bridge = "\n\nReasoning:\n"

    parts: list[str] = [pref, goal_clean, bridge]
    goal_span = (len(pref), len(pref) + len(goal_clean))
    cur = len(pref) + len(goal_clean) + len(bridge)

    step_spans: list[tuple[int, int]] = []
    for i, s in enumerate(steps):
        if i > 0:
            parts.append("\n")
            cur += 1
        sc = s.strip()
        start = cur
        parts.append(sc)
        cur += len(sc)
        step_spans.append((start, cur))

    full_text = "".join(parts)
    enc = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=HARVEST_BUCKETS[-1],
    )
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])

    def _span_toks(c0: int, c1: int) -> tuple[int, int]:
        first, last = None, None
        for ti, (os_, oe_) in enumerate(offsets):
            if oe_ > c0 and os_ < c1:
                if first is None:
                    first = ti
                last = ti
        if first is None or last is None:
            # Truncated tail fallback: clamp to last token
            return len(input_ids) - 1, len(input_ids) - 1
        return int(first), int(last)

    _, goal_tok = _span_toks(*goal_span)
    step_starts: list[int] = []
    step_ends: list[int] = []
    for a, b in step_spans:
        st, en = _span_toks(a, b)
        step_starts.append(st)
        step_ends.append(en)

    return {
        "input_ids": input_ids,
        "seq_len": len(input_ids),
        "goal_tok": goal_tok,
        "step_starts": step_starts,
        "step_ends": step_ends,
    }


def harvest_hidden_states_for_model(model_key: str, *, seed: int = DEFAULT_SEED, force: bool = False) -> dict[str, Any]:
    """Harvest variable-length float16 H_goal, H_steps, step_offsets, sent_entropy, sent_logprob for one model."""
    import numpy as np
    import psutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neural_mri.models.loader import seed_all
    from neural_mri.models.metal_memory import release_inference_memory
    from neural_mri.system_atlas import file_sha256
    from neural_mri.system_atlas.dual_atlas_harvest import resolve_model_snapshot

    spec = MODEL_SPECS[model_key]
    model_id = str(spec["model_id"])
    target_layer = int(spec["target_layer"])
    bs = int(spec["harvest_batch_size"])

    corpus_path = WAVE5_OUT_DIR / "wild_cot_rollouts.jsonl"
    records = read_jsonl(corpus_path)
    n_traces = len(records)

    npz_path = WAVE5_OUT_DIR / f"wild_cot_states_{model_key}.npz"
    meta_path = WAVE5_OUT_DIR / f"_wild_cot_harvest_{model_key}_meta.json"
    mem_path = WAVE5_OUT_DIR / f"memory_wild_cot_harvest_{model_key}.json"
    if not force and npz_path.is_file() and meta_path.is_file():
        print(f"[wild_cot_harvest:{model_key}] Reusing cached {npz_path}", flush=True)
        return read_json(meta_path)

    seed_all(seed)
    free_before = assert_disk_headroom(f"wild_cot_harvest_{model_key}_start")
    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    t0 = time.monotonic()

    step_offsets = np.zeros(n_traces + 1, dtype=np.int64)
    for i, r in enumerate(records):
        step_offsets[i + 1] = step_offsets[i] + int(r["n_steps"])
    n_total_steps = int(step_offsets[-1])

    proc = psutil.Process(os.getpid())
    peak_rss = 0
    peak_mps = 0
    peak_total = 0

    def _rec_mem() -> None:
        nonlocal peak_rss, peak_mps, peak_total
        rss = int(proc.memory_info().rss)
        mps = int(torch.mps.current_allocated_memory()) if torch.backends.mps.is_available() else 0
        peak_rss = max(peak_rss, rss)
        peak_mps = max(peak_mps, mps)
        peak_total = max(peak_total, rss + mps)

    print(
        f"[wild_cot_harvest:{model_key}] Loading {model_id} (sha={hf_sha[:12]}, L={target_layer}) "
        f"for {n_traces} traces ({n_total_steps} steps)...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    toks = [_tokenize_wild_trace(tokenizer, model_key, r["goal"], r["steps"]) for r in records]
    max_len = max(tk["seq_len"] for tk in toks)

    # Load on CPU first, truncate strictly after target_layer (L20 / L22), then move to MPS
    # so unused upper layers never touch Metal memory.
    model = AutoModelForCausalLM.from_pretrained(
        snapshot_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    hidden_size = int(model.config.hidden_size)
    n_layers_orig = int(model.config.num_hidden_layers)
    logits_scaling = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)

    kept_layers = torch.nn.ModuleList(list(model.model.layers[: target_layer + 1]))
    old_layers = model.model.layers
    model.model.layers = kept_layers
    del old_layers
    gc.collect()

    model = model.to("mps")
    model.requires_grad_(False).eval()
    gc.collect()
    torch.mps.empty_cache()
    _rec_mem()

    H_goal = np.zeros((n_traces, hidden_size), dtype=np.float16)
    H_steps = np.zeros((n_total_steps, hidden_size), dtype=np.float16)
    sent_entropy = np.zeros(n_total_steps, dtype=np.float32)
    sent_logprob = np.zeros(n_total_steps, dtype=np.float32)

    buckets: dict[int, list[int]] = defaultdict(list)
    for i, tk in enumerate(toks):
        buckets[_snap_bucket(tk["seq_len"])].append(i)

    norm_mod = model.model.norm
    lm_head = model.lm_head

    done = 0
    with torch.inference_mode():
        for L_b, idxs in sorted(buckets.items()):
            for s0 in range(0, len(idxs), bs):
                batch_i = idxs[s0 : s0 + bs]
                B = len(batch_i)
                c_ids = np.full((B, L_b), pad_id, dtype=np.int64)
                c_mask = np.zeros((B, L_b), dtype=np.int64)
                c_pos = np.zeros((B, L_b), dtype=np.int64)
                pads: list[int] = []
                for bi, idx in enumerate(batch_i):
                    ids = toks[idx]["input_ids"]
                    lc = len(ids)
                    pad = L_b - lc
                    pads.append(pad)
                    c_ids[bi, pad:] = ids
                    c_mask[bi, pad:] = 1
                    c_pos[bi, pad:] = np.arange(lc, dtype=np.int64)

                h_box: list[torch.Tensor] = []

                def _cap_hook(_m: Any, _i: Any, o: Any) -> None:
                    h_box.append(o[0] if isinstance(o, tuple) else o)

                hk = model.model.layers[-1].register_forward_hook(_cap_hook)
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
                    h_out = h_box.pop().detach()
                    del c_ids_t, c_mask_t, c_pos_t

                    end_vecs: list[torch.Tensor] = []
                    next_tok_ids: list[int] = []
                    step_write_indices: list[int] = []

                    for bi, idx in enumerate(batch_i):
                        pad = pads[bi]
                        tk = toks[idx]
                        ids = tk["input_ids"]
                        H_goal[idx] = h_out[bi, pad + tk["goal_tok"], :].to(torch.float16).cpu().numpy()
                        st_base = int(step_offsets[idx])
                        spos = [pad + p for p in tk["step_ends"]]
                        H_steps[st_base : st_base + len(spos)] = (
                            h_out[bi, spos, :].to(torch.float16).cpu().numpy()
                        )
                        for loc_s, p_rel in enumerate(tk["step_ends"]):
                            p_prev = max(0, p_rel - 1)
                            end_vecs.append(h_out[bi, pad + p_prev, :])
                            next_tok_ids.append(int(ids[p_rel]))
                            step_write_indices.append(st_base + loc_s)

                    H_flat = torch.stack(end_vecs, dim=0)
                    t_ids = torch.tensor(next_tok_ids, dtype=torch.long, device="mps")
                    n_ev = H_flat.shape[0]
                    ent_arr = np.zeros(n_ev, dtype=np.float32)
                    lp_arr = np.zeros(n_ev, dtype=np.float32)
                    for c0 in range(0, n_ev, 128):
                        c1 = min(n_ev, c0 + 128)
                        logits = lm_head(norm_mod(H_flat[c0:c1])).float()
                        if abs(logits_scaling - 1.0) > 1e-6:
                            logits = logits / logits_scaling
                        logp = torch.log_softmax(logits, dim=-1)
                        p = torch.exp(logp)
                        ent = -(p * logp).sum(dim=-1)
                        tgt_lp = logp.gather(1, t_ids[c0:c1].unsqueeze(1)).squeeze(1)
                        ent_arr[c0:c1] = ent.detach().cpu().numpy().astype(np.float32)
                        lp_arr[c0:c1] = tgt_lp.detach().cpu().numpy().astype(np.float32)
                        del logits, logp, p, ent, tgt_lp

                    for wi, e_val, lp_val in zip(step_write_indices, ent_arr, lp_arr):
                        sent_entropy[wi] = e_val
                        sent_logprob[wi] = lp_val
                    del h_out, H_flat, t_ids, end_vecs
                finally:
                    hk.remove()
                torch.mps.empty_cache()
                _rec_mem()

                done += B
                if done % 60 == 0 or done == n_traces:
                    print(
                        f"[wild_cot_harvest:{model_key}] {done:3d}/{n_traces} | bucket={L_b} | "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )

    WAVE5_OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        H_goal=H_goal,
        H_steps=H_steps,
        step_offsets=step_offsets,
        sent_entropy=sent_entropy,
        sent_logprob=sent_logprob,
    )
    npz_bytes = int(npz_path.stat().st_size)
    npz_sha = file_sha256(npz_path)

    del model
    release_inference_memory()

    mem_rep = {
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "peak_rss_gb": round(peak_rss / 1e9, 4),
        "peak_mps_gb": round(peak_mps / 1e9, 4),
        "peak_rss_plus_mps_gb": round(peak_total / 1e9, 4),
        "limit_gb": 14.0,
        "within_budget": bool(peak_total <= 14_000_000_000),
    }
    save_json(mem_path, mem_rep)
    free_after = assert_disk_headroom(f"wild_cot_harvest_{model_key}_end")
    meta = {
        "model_key": model_key,
        "model_id": model_id,
        "hf_sha": hf_sha,
        "target_layer": target_layer,
        "n_layers_orig": n_layers_orig,
        "hidden_size": hidden_size,
        "n_traces": n_traces,
        "n_total_steps": n_total_steps,
        "max_seq_len": max_len,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "npz_path": str(npz_path),
        "npz_bytes": npz_bytes,
        "npz_mb": round(npz_bytes / (1024**2), 3),
        "npz_sha256": npz_sha,
        "peak_rss_gb": mem_rep["peak_rss_gb"],
        "free_disk_before_gib": free_before,
        "free_disk_after_gib": free_after,
    }
    save_json(meta_path, meta)
    print(
        f"[wild_cot_harvest:{model_key}] DONE in {meta['elapsed_seconds']}s | "
        f"npz={meta['npz_mb']:.2f} MB | peak_rss={meta['peak_rss_gb']} GB | free={free_after:.2f} GiB",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 5 Phase 2A Wild Free-Form CoT Rollout Generator & Harvester.")
    parser.add_argument("--stage", choices=["all", "generate", "diversify", "diversify-chunked", "curate", "harvest"], default="all")
    parser.add_argument("--model", choices=["qwen", "granite", "both"], default="both")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    arch_in = verify_all_16_archives(full_hash=True)
    assert arch_in["all_intact"] and arch_in["manifests_verified"] == 16
    assert_disk_headroom("wild_cot_main_start")
    WAVE5_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "generate":
        assert args.model in ("qwen", "granite")
        _generate_candidates_for_model(args.model, seed=args.seed, max_new_tokens=args.max_new_tokens, force=args.force)
        return
    if args.stage == "diversify":
        assert args.model in ("qwen", "granite")
        _diversify_candidates_for_model(
            args.model, seed=args.seed, max_new_tokens=args.max_new_tokens, max_batches=args.max_batches
        )
        return
    if args.stage == "diversify-chunked":
        assert args.model in ("qwen", "granite")
        mb = args.max_batches if args.max_batches > 0 else 2
        done_marker = WAVE5_OUT_DIR / f"_wild_cot_candidates_{args.model}.done"
        if done_marker.is_file() and args.force:
            done_marker.unlink()
        chunk_i = 0
        while not done_marker.is_file():
            chunk_i += 1
            if chunk_i > 1:
                # Allow macOS APFS a brief pause to reclaim swapfiles after child exit
                import shutil

                for _w in range(6):
                    if shutil.disk_usage("/").free / (1024**3) >= 14.2:
                        break
                    time.sleep(5)
            print(f"[wild_cot_div_chunked:{args.model}] Spawning fresh subprocess chunk #{chunk_i} (max_batches={mb})...", flush=True)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage",
                "diversify",
                "--model",
                args.model,
                "--seed",
                str(args.seed),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--max-batches",
                str(mb),
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Chunk #{chunk_i} failed for {args.model} (exit={proc.returncode})")
            if chunk_i > 20:
                raise RuntimeError("Exceeded max chunks safety bound")
        return
    if args.stage == "curate":
        curate_wild_cot_corpus(seed=args.seed)
        return
    if args.stage == "harvest":
        assert args.model in ("qwen", "granite")
        harvest_hidden_states_for_model(args.model, seed=args.seed, force=args.force)
        return

    # Full orchestrated pipeline via isolated child subprocesses!
    t0 = time.monotonic()
    for mk in ("qwen", "granite"):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "generate",
            "--model",
            mk,
            "--seed",
            str(args.seed),
            "--max-new-tokens",
            str(args.max_new_tokens),
        ]
        if args.force:
            cmd.append("--force")
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Wild CoT generation failed for {mk} (exit={proc.returncode})")

    corpus_audit = curate_wild_cot_corpus(seed=args.seed)

    for mk in ("qwen", "granite"):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "harvest",
            "--model",
            mk,
            "--seed",
            str(args.seed),
        ]
        if args.force:
            cmd.append("--force")
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Wild CoT harvest failed for {mk} (exit={proc.returncode})")

    m_q = read_json(WAVE5_OUT_DIR / "_wild_cot_harvest_qwen_meta.json")
    m_g = read_json(WAVE5_OUT_DIR / "_wild_cot_harvest_granite_meta.json")
    total_npz_mb = round(float(m_q["npz_mb"]) + float(m_g["npz_mb"]), 3)
    assert total_npz_mb <= 25.0, f"Wild CoT .npz footprint {total_npz_mb} MB exceeded 25 MB budget!"

    # Clean up temporary intermediate candidate & per-model meta files
    for tmp in (
        WAVE5_OUT_DIR / "_wild_cot_candidates_qwen.jsonl",
        WAVE5_OUT_DIR / "_wild_cot_candidates_granite.jsonl",
        WAVE5_OUT_DIR / "_wild_cot_candidates_qwen.done",
        WAVE5_OUT_DIR / "_wild_cot_candidates_granite.done",
        WAVE5_OUT_DIR / "_wild_cot_harvest_qwen_meta.json",
        WAVE5_OUT_DIR / "_wild_cot_harvest_granite_meta.json",
    ):
        if tmp.is_file():
            tmp.unlink()

    arch_out = verify_all_16_archives(full_hash=True)
    assert arch_out["all_intact"] and arch_out["manifests_verified"] == 16
    free_end = assert_disk_headroom("wild_cot_main_end")

    summary = {
        "module": "wave5_phase2a_wild_cot_rollout_harvest",
        "seed": int(args.seed),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "max_new_tokens": int(args.max_new_tokens),
        "temperatures": [t for t, _ in TEMP_SCHEDULE],
        "corpus_audit": corpus_audit,
        "models": {"qwen": m_q, "granite": m_g},
        "total_npz_mb": total_npz_mb,
        "free_disk_final_gib": free_end,
        "archives_16_entry": arch_in["all_intact"],
        "archives_16_exit": arch_out["all_intact"],
    }
    save_json(WAVE5_OUT_DIR / "wild_cot_harvest_summary.json", summary)
    print(
        f"[wild_cot_harvest] ALL DONE in {summary['elapsed_seconds']}s | "
        f"main_pairs={corpus_audit['n_main_pairs']}/75 (same_gen={corpus_audit['n_main_same_generator_pairs']}) | "
        f"park_pairs={corpus_audit['n_parkinsons_pairs']} | total_npz={total_npz_mb:.2f} MB | "
        f"free={free_end:.2f} GiB | 16/16 archives PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
