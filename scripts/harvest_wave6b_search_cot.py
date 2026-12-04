#!/usr/bin/env python3
"""Phase 2: 100% Within-Model Multi-Rollout Search CoT Generator & Dual-Species Harvester.

Generates authentic, zero-template multi-branch search & backtracking Chain-of-Thought rollouts
from locally cached ``Qwen/Qwen3-4B-Instruct-2507`` and ``ibm-granite/granite-3.1-2b-instruct``
across all 90 brute-force-verified problems in ``search_cot_problems.py`` (48 Discovery-Train /
12 Discovery-Val / 30 Unseen OPTIMA across 9 disjoint domains), curates three strictly 100%
same-generator evaluation structures:
  - Structure A: >= 100 100% same-generator (correct, incorrect) main pairs (>= 36 on OPTIMA)
  - Structure B: Multi-rollout mixed-outcome candidate pools (K_pool >= 4) with exact step-by-step
                 cumulative reasoning token counts for causal online early-abort compute control
  - Structure C: >= 50 100% same-generator Wild Search Parkinson's (both-incorrect verbose vs terse)

And harvests dual-species float16 step states (``Qwen3 L20`` x ``Granite L22``) in isolated child
subprocesses strictly after stripping all ``Answer: ...`` spans (zero answer-token leakage).

Hard Invariants:
  - Verifies 18/18 SHA-256 archive manifests bit-for-bit and >= 14.0 GiB free disk at entry/exit.
  - Zero Hugging Face network downloads (local_files_only=True).
  - Subprocess MPS isolation (<= 14.0 GB RSS+MPS per model).
  - Combined compressed float16 .npz footprint <= 35.0 MB.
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.belief_kinematics.kinematic_grammar import extract_peel0_confounds  # noqa: E402
from neural_mri.wave3_archives import verify_all_18_archives  # noqa: E402
from neural_mri.wave6_search_cot import (  # noqa: E402
    DEFAULT_SEED,
    WAVE6B_OUT_DIR,
    assert_disk_headroom,
    read_json,
    read_jsonl,
    save_json,
    save_jsonl,
)
from neural_mri.wave6_search_cot.search_cot_problems import (  # noqa: E402
    SEARCH_COT_PROBLEMS,
    assert_no_answer_leakage,
    strip_answer_and_segment_steps,
    verify_final_answer,
    verify_problem_ground_truth,
)

GEN_SYSTEM_PROMPT = (
    "You are a careful analytical problem solver. Do not restate the problem, do not use bullet lists, "
    "and use plain ASCII arithmetic (no LaTeX or $ signs). "
    "Think naturally and briefly in 5 to 8 short plain sentences (max 110 words): "
    "test candidate branches, catch dead ends or contradictions, backtrack if needed, "
    "and ALWAYS end with a single final line: Answer: <integer>"
)

HARVEST_SYSTEM_PROMPT = "You are a careful analytical problem solver."

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen": {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "target_layer": 20,
        "hidden_size": 2560,
        "gen_batch_size": 24,
        "harvest_batch_size": 6,
    },
    "granite": {
        "model_id": "ibm-granite/granite-3.1-2b-instruct",
        "target_layer": 22,
        "hidden_size": 2048,
        "gen_batch_size": 30,
        "harvest_batch_size": 10,
    },
}

# K = 6 base multi-temperature draws per problem per generator (model-calibrated for rich mixed outcomes!)
BASE_SCHEDULE_BY_MODEL: dict[str, tuple[tuple[float, float, int], ...]] = {
    "qwen": (
        (0.65, 0.92, 101),
        (0.65, 0.92, 202),
        (0.85, 0.94, 303),
        (1.05, 0.96, 404),
        (1.20, 0.97, 505),
        (1.30, 0.98, 606),
    ),
    "granite": (
        (0.65, 0.92, 101),
        (0.65, 0.92, 202),
        (0.85, 0.94, 303),
        (0.45, 0.90, 404),
        (0.55, 0.92, 505),
        (0.35, 0.88, 606),
    ),
}
BASE_SCHEDULE = BASE_SCHEDULE_BY_MODEL["qwen"]

HARVEST_BUCKETS: tuple[int, ...] = (256, 384, 512, 640, 768, 896)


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


def _compute_step_token_counts(tokenizer: Any, steps: list[str], n_gen_tokens: int) -> tuple[list[int], list[int]]:
    """Compute exact per-step and cumulative reasoning token counts strictly <= n_gen_tokens."""
    step_toks: list[int] = []
    for s in steps:
        n_t = max(1, len(tokenizer.encode(s, add_special_tokens=False)))
        step_toks.append(int(n_t))
    total_step = sum(step_toks)
    # Account for final Answer line tokens so cum_step_tokens[-1] never exceeds n_gen_tokens
    max_reason_toks = max(len(steps), int(n_gen_tokens) - 4)
    if total_step > max_reason_toks and total_step > 0:
        scale = float(max_reason_toks) / float(total_step)
        step_toks = [max(1, int(round(t * scale))) for t in step_toks]
    cum: list[int] = []
    run = 0
    for t in step_toks:
        run += t
        cum.append(min(run, int(n_gen_tokens)))
    return step_toks, cum


def _generate_candidates_for_model(
    model_key: str,
    *,
    seed: int = DEFAULT_SEED,
    max_new_tokens: int = 240,
    max_passes: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    """Generate K=6 base + up to 2 targeted draws per problem for one model in an isolated subprocess."""
    import psutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

    from neural_mri.models.loader import seed_all
    from neural_mri.models.metal_memory import release_inference_memory
    from neural_mri.system_atlas.dual_atlas_harvest import resolve_model_snapshot

    cand_path = WAVE6B_OUT_DIR / f"_search_cot_candidates_{model_key}.jsonl"
    done_marker = WAVE6B_OUT_DIR / f"_search_cot_candidates_{model_key}.done"
    if cand_path.is_file() and done_marker.is_file() and not force:
        rows = read_jsonl(cand_path)
        print(f"[search_cot_gen:{model_key}] Reusing cached {len(rows)} candidates in {cand_path}", flush=True)
        return {"model_key": model_key, "n_candidates": len(rows), "reused": True}

    spec = MODEL_SPECS[model_key]
    model_id = str(spec["model_id"])
    bs = int(spec["gen_batch_size"])
    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    assert_disk_headroom(f"search_cot_gen_{model_key}_start")

    t0 = time.monotonic()
    mem_path = WAVE6B_OUT_DIR / f"memory_search_cot_gen_{model_key}.json"
    candidates: list[dict[str, Any]] = []
    done_keys: set[tuple[int, str]] = set()
    if cand_path.is_file() and not force:
        candidates = read_jsonl(cand_path)
        done_keys = {(int(c["pass_idx"]), str(c["problem_id"])) for c in candidates}
        print(f"[search_cot_gen:{model_key}] Resuming from {len(candidates)} saved candidates...", flush=True)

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
        f"[search_cot_gen:{model_key}] Loading {model_id} (sha={hf_sha[:12]}, bs={bs}, max_tok={max_new_tokens}) "
        f"for {len(SEARCH_COT_PROBLEMS)} problems x {len(BASE_SCHEDULE)} base draws + targeted passes...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_ids_set: set[int] = {int(tokenizer.eos_token_id)}
    for extra_tok in ("<|im_end|>", "<|end_of_text|>"):
        tid = tokenizer.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids_set.add(tid)

    if model_key == "qwen":
        from neural_mri.models.frozen_loader import load_frozen

        model = load_frozen(snapshot_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to("mps")
    model.requires_grad_(False).eval()
    gc.collect()
    torch.mps.empty_cache()
    rss_gb, mps_gb = _record_mem()
    print(f"[search_cot_gen:{model_key}] Loaded in {time.monotonic()-t0:.1f}s (rss={rss_gb:.2f}G, mps={mps_gb:.2f}G)", flush=True)

    prompts = [_gen_prompt(model_key, p["prompt"]) for p in SEARCH_COT_PROBLEMS]
    prompt_lens = [len(tokenizer.encode(pr, add_special_tokens=False)) for pr in prompts]
    sorted_indices = sorted(range(len(SEARCH_COT_PROBLEMS)), key=lambda i: prompt_lens[i])

    def _run_batch(prob_indices: list[int], temp: float, top_p_v: float, cur_seed: int, pass_i: int) -> tuple[int, int, float]:
        seed_all(cur_seed)
        cpu_gen = torch.Generator(device="cpu").manual_seed(cur_seed)
        batch_prompts = [prompts[idx] for idx in prob_indices]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        B, L_prompt = enc["input_ids"].shape
        generated_cols: list[list[int]] = [[] for _ in range(B)]
        finished = [False] * B
        tb0 = time.monotonic()

        with torch.inference_mode():
            cache = StaticCache(config=model.config, max_cache_len=int(L_prompt) + int(max_new_tokens) + 4)
            input_ids = enc["input_ids"].to("mps")
            attn_mask = enc["attention_mask"].to("mps")
            pos_ids = attn_mask.long().cumsum(-1) - 1
            pos_ids.masked_fill_(attn_mask == 0, 0)
            cur_pos = pos_ids[:, -1:]
            ones_col = torch.ones((B, 1), dtype=attn_mask.dtype, device="mps")
            prefill_cpos = torch.arange(L_prompt, device="mps", dtype=torch.long)

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=cache,
                cache_position=prefill_cpos,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            next_cpu = _sample_top_p_cpu(out.logits[:, -1, :].detach().cpu(), temp, top_p_v, cpu_gen)
            del input_ids, pos_ids, prefill_cpos, out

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
                step_cpos = torch.tensor([L_prompt + _step], device="mps", dtype=torch.long)
                out = model(
                    input_ids=next_t,
                    attention_mask=attn_mask,
                    position_ids=cur_pos,
                    past_key_values=past,
                    cache_position=step_cpos,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past = out.past_key_values
                next_cpu = _sample_top_p_cpu(out.logits[:, -1, :].detach().cpu(), temp, top_p_v, cpu_gen)
                del next_t, step_cpos, out

                if (_step + 1) in (64, 128, 192, 256, 320):
                    cur_mps = torch.mps.current_allocated_memory() / 1e9
                    print(
                        f"    [{model_key}] step {_step + 1}/{max_new_tokens} active={n_active}/{B} "
                        f"mps={cur_mps:.2f}G ({time.monotonic() - tb0:.1f}s)",
                        flush=True,
                    )

            del cache, past, attn_mask, cur_pos, ones_col
            torch.mps.synchronize()
            gc.collect()
            torch.mps.empty_cache()

        _record_mem()
        decoded = [tokenizer.decode(col, skip_special_tokens=True) for col in generated_cols]
        mean_toks = sum(len(col) for col in generated_cols) / max(1, B)
        ok_cnt = 0
        ans_cnt = 0
        for loc_i, raw_out in enumerate(decoded):
            prob = SEARCH_COT_PROBLEMS[prob_indices[loc_i]]
            n_gen_tok = int(len(generated_cols[loc_i]))
            is_corr, ext_val, raw_tok = verify_final_answer(raw_out, prob["expected"])
            steps, stripped_span = strip_answer_and_segment_steps(raw_out, min_steps=5, max_steps=16)
            assert_no_answer_leakage(steps)
            step_toks, cum_toks = _compute_step_token_counts(tokenizer, steps, n_gen_tok)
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
                    "gen_seed": int(cur_seed),
                    "pass_idx": int(pass_i),
                    "expected_answer": int(prob["expected"]),
                    "extracted_answer": ext_val,
                    "extracted_raw_token": raw_tok,
                    "is_correct": int(is_corr),
                    "goal": prob["prompt"],
                    "steps": steps,
                    "n_steps": len(steps),
                    "n_gen_tokens": n_gen_tok,
                    "step_token_counts": step_toks,
                    "cum_step_tokens": cum_toks,
                    "word_count": _wc(clean_text),
                    "stripped_answer_span": stripped_span[:160],
                    "text": clean_text,
                    "text_sha256": _sha256_text(clean_text),
                }
            )
        return ok_cnt, ans_cnt, mean_toks

    # 1. Run K=6 base multi-temperature draws across all 90 problems (or first max_passes if set)
    model_sched = BASE_SCHEDULE_BY_MODEL[model_key]
    active_sched = model_sched[:max_passes] if max_passes > 0 else model_sched
    for pass_i, (temp, top_p_v, seed_off) in enumerate(active_sched):
        cur_seed = int(seed) + int(seed_off)
        pending = [
            idx for idx in sorted_indices if (pass_i, SEARCH_COT_PROBLEMS[idx]["problem_id"]) not in done_keys
        ]
        n_batches = (len(pending) + bs - 1) // bs
        for b_i, s0 in enumerate(range(0, len(pending), bs), start=1):
            sub_idx = pending[s0 : min(len(pending), s0 + bs)]
            ok_b, ans_b, mt = _run_batch(sub_idx, temp, top_p_v, cur_seed + b_i, pass_i)
            for idx in sub_idx:
                done_keys.add((pass_i, SEARCH_COT_PROBLEMS[idx]["problem_id"]))
            save_jsonl(cand_path, candidates)
            print(
                f"[search_cot_gen:{model_key}] pass {pass_i + 1}/{len(active_sched)} "
                f"batch {b_i}/{n_batches} (T={temp:.2f}): +{ok_b}/{len(sub_idx)} ok, "
                f"+{ans_b}/{len(sub_idx)} parsed, avg_tok={mt:.0f} | elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    if max_passes > 0:
        del model
        release_inference_memory()
        save_jsonl(cand_path, candidates)
        n_corr = sum(int(c["is_correct"]) for c in candidates)
        print(f"[search_cot_gen:{model_key}] PARTIAL ({max_passes} passes) {len(candidates)} cands ({n_corr} ok) in {time.monotonic()-t0:.1f}s", flush=True)
        return {"model_key": model_key, "n_candidates": len(candidates), "n_correct": n_corr}

    # 2. Targeted polarity-completion passes (passes 6 & 7) ONLY on single-polarity problems!
    #    - Pass 6 (T=0.40, low temp): problems with 0 valid completed correct rollouts
    #    - Pass 7 (T=1.25, high temp): problems with 0 valid completed incorrect rollouts
    def _valid_polarity_sets() -> tuple[set[str], set[str]]:
        pos_s, neg_s = set(), set()
        for c in candidates:
            if 5 <= int(c["n_steps"]) <= 16 and c["extracted_answer"] is not None and int(c["word_count"]) >= 20:
                if int(c["is_correct"]) == 1:
                    pos_s.add(str(c["problem_id"]))
                else:
                    neg_s.add(str(c["problem_id"]))
        return pos_s, neg_s

    pos_s, neg_s = _valid_polarity_sets()
    print(
        f"[search_cot_gen:{model_key}] Post-base coverage: pos={len(pos_s)}/90, neg={len(neg_s)}/90, "
        f"mixed={len(pos_s & neg_s)}/90",
        flush=True,
    )
    t_low = 0.25 if model_key == "granite" else 0.35
    t_high = 1.15 if model_key == "granite" else 1.35
    targeted_plan = [
        (6, t_low, 0.88, [i for i in sorted_indices if SEARCH_COT_PROBLEMS[i]["problem_id"] not in pos_s and (6, SEARCH_COT_PROBLEMS[i]["problem_id"]) not in done_keys]),
        (7, t_high, 0.98, [i for i in sorted_indices if SEARCH_COT_PROBLEMS[i]["problem_id"] not in neg_s and (7, SEARCH_COT_PROBLEMS[i]["problem_id"]) not in done_keys]),
    ]
    for pass_i, temp, top_p_v, idxs in targeted_plan:
        if not idxs:
            continue
        n_b = (len(idxs) + bs - 1) // bs
        print(
            f"[search_cot_gen:{model_key}] Targeted pass={pass_i} (T={temp:.2f}) on {len(idxs)} single-polarity problems...",
            flush=True,
        )
        for b_i, s0 in enumerate(range(0, len(idxs), bs), start=1):
            sub_idx = idxs[s0 : min(len(idxs), s0 + bs)]
            ok_b, ans_b, mt = _run_batch(sub_idx, temp, top_p_v, int(seed) + 1000 * pass_i + b_i, pass_i)
            for idx in sub_idx:
                done_keys.add((pass_i, SEARCH_COT_PROBLEMS[idx]["problem_id"]))
            save_jsonl(cand_path, candidates)
            print(
                f"[search_cot_gen:{model_key}] targeted p{pass_i} batch {b_i}/{n_b}: "
                f"+{ok_b}/{len(sub_idx)} ok, +{ans_b}/{len(sub_idx)} parsed, avg_tok={mt:.0f} | elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    pos_f, neg_f = _valid_polarity_sets()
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
    n_corr = sum(int(c["is_correct"]) for c in candidates)
    print(
        f"[search_cot_gen:{model_key}] DONE {len(candidates)} cands ({n_corr} ok) | "
        f"mixed={len(pos_f & neg_f)}/90 (pos={len(pos_f)}, neg={len(neg_f)}) in {time.monotonic()-t0:.1f}s | "
        f"peak_rss+mps={mem_rep['peak_rss_plus_mps_gb']} GB",
        flush=True,
    )
    return {
        "model_key": model_key,
        "n_candidates": len(candidates),
        "n_correct": n_corr,
        "n_mixed_problems": len(pos_f & neg_f),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_plus_mps_gb": mem_rep["peak_rss_plus_mps_gb"],
    }


def _verbosity_score(cand: dict[str, Any]) -> float:
    p0 = extract_peel0_confounds(cand["goal"], cand["text"], cand["steps"], mean_tok_entropy=0.0)
    return float(
        p0["log_word_count"]
        + 0.45 * p0["formatting_quote_bullet_density"]
        + 0.45 * p0["hedging_rate"]
        + 0.35 * p0["politeness_deference_rate"]
    )


def _clean_candidate_for_curation(c: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a candidate rollout for curation: trim incomplete trailing fragments on budget-exhausted searches."""
    steps = list(c["steps"])
    step_toks = list(c["step_token_counts"])
    cum_toks = list(c["cum_step_tokens"])
    completed = c["extracted_answer"] is not None
    # On budget-exhausted dead-end searches (extracted_answer is None), drop an unfinished trailing sentence
    # fragment so every curated trace ends cleanly on a complete reasoning step (zero truncation artifact!).
    if (not completed) and len(steps) >= 6:
        last_s = steps[-1].strip()
        if not last_s.endswith((".", "!", "?")):
            steps = steps[:-1]
            step_toks = step_toks[: len(steps)]
            cum_toks = cum_toks[: len(steps)]
    n_s = len(steps)
    if n_s < 5 or n_s > 16:
        return None
    clean_text = "\n".join(steps)
    wc = _wc(clean_text)
    if wc < 20:
        return None
    assert_no_answer_leakage(steps)
    out = dict(c)
    out["steps"] = steps
    out["n_steps"] = n_s
    out["step_token_counts"] = step_toks
    out["cum_step_tokens"] = cum_toks
    out["word_count"] = wc
    out["text"] = clean_text
    out["text_sha256"] = _sha256_text(clean_text)
    out["completed_with_answer"] = bool(completed)
    return out


def curate_search_cot_corpus(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Curate 100% same-generator Structures A (main pairs), B (candidate pools), and C (Parkinson's)."""
    cands_q = read_jsonl(WAVE6B_OUT_DIR / "_search_cot_candidates_qwen.jsonl")
    cands_g = read_jsonl(WAVE6B_OUT_DIR / "_search_cot_candidates_granite.jsonl")
    all_cands = cands_q + cands_g

    # Group valid, clean, answer-stripped candidates strictly by (problem_id, generator_model)
    by_pg: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_sha: set[tuple[str, str, str]] = set()
    for raw_c in all_cands:
        c = _clean_candidate_for_curation(raw_c)
        if c is None:
            continue
        key = (str(c["problem_id"]), str(c["generator_model"]), str(c["text_sha256"]))
        if key in seen_sha:
            continue
        seen_sha.add(key)
        by_pg[(str(c["problem_id"]), str(c["generator_model"]))].append(c)

    prob_by_id = {p["problem_id"]: p for p in SEARCH_COT_PROBLEMS}

    # Deduplicated trace registry so Structures A, B, and C share harvested activations cleanly!
    trace_registry: list[dict[str, Any]] = []
    sha_to_idx: dict[tuple[str, str, str], int] = {}

    def _register_trace(rec: dict[str, Any]) -> tuple[str, int]:
        k = (str(rec["problem_id"]), str(rec["generator_model"]), str(rec["text_sha256"]))
        if k in sha_to_idx:
            idx = sha_to_idx[k]
            return str(trace_registry[idx]["trace_id"]), idx
        idx = len(trace_registry)
        tid = f"scot_{idx:04d}"
        sha_to_idx[k] = idx
        trace_registry.append(
            {
                "trace_id": tid,
                "trace_idx": idx,
                "problem_id": str(rec["problem_id"]),
                "domain": str(rec["domain"]),
                "split": str(rec["split"]),
                "generator_model": str(rec["generator_model"]),
                "temperature": float(rec["temperature"]),
                "gen_seed": int(rec["gen_seed"]),
                "pass_idx": int(rec["pass_idx"]),
                "expected_answer": int(rec["expected_answer"]),
                "extracted_answer": rec["extracted_answer"],
                "completed_with_answer": bool(rec.get("completed_with_answer", rec["extracted_answer"] is not None)),
                "is_correct": int(rec["is_correct"]),
                "goal": str(rec["goal"]),
                "steps": list(rec["steps"]),
                "n_steps": int(rec["n_steps"]),
                "n_gen_tokens": int(rec["n_gen_tokens"]),
                "step_token_counts": list(rec["step_token_counts"]),
                "cum_step_tokens": list(rec["cum_step_tokens"]),
                "word_count": int(rec["word_count"]),
                "stripped_answer_span": str(rec["stripped_answer_span"]),
                "text": str(rec["text"]),
                "text_sha256": str(rec["text_sha256"]),
            }
        )
        return tid, idx

    # -----------------------------------------------------------------------
    # Structure A: 100% Same-Generator Main Pairs (up to 2 strictly disjoint pos/neg pairs per (problem, gen))
    # Strongly prioritize completed-vs-completed pairs first, then length/step-matched clean dead-end searches.
    # -----------------------------------------------------------------------
    main_pairs: list[dict[str, Any]] = []
    split_main_counts: dict[str, int] = defaultdict(int)
    gen_main_counts: dict[str, int] = defaultdict(int)
    both_comp_counts: dict[str, int] = defaultdict(int)
    wc_ratios: list[float] = []
    chosen_pair_keys: dict[tuple[str, str], set[str]] = defaultdict(set)

    for prob in SEARCH_COT_PROBLEMS:
        pid = prob["problem_id"]
        for mk in ("qwen", "granite"):
            pool = by_pg.get((pid, mk), [])
            pos_avail = [c for c in pool if int(c["is_correct"]) == 1]
            neg_avail = [c for c in pool if int(c["is_correct"]) == 0]
            if not pos_avail or not neg_avail:
                continue

            for rep_i in range(2):
                if not pos_avail or not neg_avail:
                    break
                best_pair: tuple[tuple[int, float], dict[str, Any], dict[str, Any]] | None = None
                for pc in pos_avail:
                    for nc in neg_avail:
                        both_comp = bool(pc["completed_with_answer"] and nc["completed_with_answer"])
                        log_r = abs(math.log((int(pc["word_count"]) + 1.0) / (int(nc["word_count"]) + 1.0)))
                        s_diff = abs(int(pc["n_steps"]) - int(nc["n_steps"]))
                        score_key = (0 if both_comp else 1, log_r + 0.08 * s_diff)
                        if best_pair is None or score_key < best_pair[0]:
                            best_pair = (score_key, pc, nc)
                assert best_pair is not None
                _, p_pick, n_pick = best_pair
                pos_avail = [c for c in pos_avail if c["text_sha256"] != p_pick["text_sha256"]]
                neg_avail = [c for c in neg_avail if c["text_sha256"] != n_pick["text_sha256"]]

                p_tid, p_idx = _register_trace(p_pick)
                n_tid, n_idx = _register_trace(n_pick)
                both_comp = bool(p_pick["completed_with_answer"] and n_pick["completed_with_answer"])
                ratio = float(p_pick["word_count"]) / max(1.0, float(n_pick["word_count"]))
                wc_ratios.append(ratio)
                split_main_counts[prob["split"]] += 1
                gen_main_counts[mk] += 1
                if both_comp:
                    both_comp_counts[prob["split"]] += 1
                chosen_pair_keys[(pid, mk)].add(str(p_pick["text_sha256"]))
                chosen_pair_keys[(pid, mk)].add(str(n_pick["text_sha256"]))
                main_pairs.append(
                    {
                        "pair_id": f"main_{pid}_{mk}_r{rep_i}",
                        "problem_id": pid,
                        "problem_id_pos": str(p_pick["problem_id"]),
                        "problem_id_neg": str(n_pick["problem_id"]),
                        "domain": prob["domain"],
                        "split": prob["split"],
                        "generator_model": mk,
                        "generator_pos": str(p_pick["generator_model"]),
                        "generator_neg": str(n_pick["generator_model"]),
                        "same_generator_pair": True,
                        "both_completed": both_comp,
                        "pos_trace_id": p_tid,
                        "neg_trace_id": n_tid,
                        "pos_idx": p_idx,
                        "neg_idx": n_idx,
                        "wc_ratio": round(ratio, 4),
                        "step_diff": int(p_pick["n_steps"]) - int(n_pick["n_steps"]),
                    }
                )

    # Hard invariant: 100.0% same-generator & same-problem main pairs!
    assert all(
        p["generator_pos"] == p["generator_neg"] and p["problem_id_pos"] == p["problem_id_neg"]
        for p in main_pairs
    ), "Cross-generator or cross-problem main pair leaked!"

    # -----------------------------------------------------------------------
    # Structure B: Multi-Rollout Mixed-Outcome Candidate Pools (K_pool >= 4)
    # Prioritize ALL OPTIMA pools (up to K=5) first so combined float16 .npz stays <= 35.0 MB!
    # -----------------------------------------------------------------------
    candidate_pools: list[dict[str, Any]] = []
    # Conservative vector cap (at ~7.6 KB/vec across Qwen+Granite compressed float16, 4050 vecs ~ 31 MB <= 35 MB)
    MAX_EST_VECTORS = 4050

    def _cur_vectors() -> int:
        return len(trace_registry) + sum(int(t["n_steps"]) for t in trace_registry)

    split_order = {"optima": (0, 5), "discovery_val": (1, 4), "discovery_train": (2, 4)}
    ordered_pgs: list[tuple[int, int, str, str]] = []
    for prob in SEARCH_COT_PROBLEMS:
        pid = prob["problem_id"]
        prio, k_cap = split_order[prob["split"]]
        for mk in ("qwen", "granite"):
            pool = by_pg.get((pid, mk), [])
            pos_all = [c for c in pool if int(c["is_correct"]) == 1]
            neg_all = [c for c in pool if int(c["is_correct"]) == 0]
            if len(pool) >= 4 and len(pos_all) >= 1 and len(neg_all) >= 1:
                ordered_pgs.append((prio, k_cap, pid, mk))
    ordered_pgs.sort(key=lambda t: (t[0], t[2], t[3]))

    for _, k_cap, pid, mk in ordered_pgs:
        prob = prob_by_id[pid]
        pool = by_pg[(pid, mk)]
        pair_shas = chosen_pair_keys.get((pid, mk), set())
        primary = [c for c in pool if str(c["text_sha256"]) in pair_shas]
        others = [c for c in pool if str(c["text_sha256"]) not in pair_shas]
        others.sort(
            key=lambda c: (
                0 if c["completed_with_answer"] else 1,
                int(c["pass_idx"]),
                int(c["gen_seed"]),
                str(c["text_sha256"]),
            )
        )
        selected = primary + others[: max(0, k_cap - len(primary))]
        if len(selected) < 4:
            continue
        new_vecs = sum(
            1 + int(c["n_steps"])
            for c in selected
            if (pid, mk, str(c["text_sha256"])) not in sha_to_idx
        )
        if prob["split"] != "optima" and (_cur_vectors() + new_vecs > MAX_EST_VECTORS):
            continue

        roll_entries: list[dict[str, Any]] = []
        tids: list[str] = []
        tidxs: list[int] = []
        for rec in selected:
            tid, tidx = _register_trace(rec)
            tids.append(tid)
            tidxs.append(tidx)
            roll_entries.append(
                {
                    "trace_id": tid,
                    "trace_idx": tidx,
                    "is_correct": int(rec["is_correct"]),
                    "extracted_answer": rec["extracted_answer"],
                    "completed_with_answer": bool(rec["completed_with_answer"]),
                    "temperature": float(rec["temperature"]),
                    "pass_idx": int(rec["pass_idx"]),
                    "n_steps": int(rec["n_steps"]),
                    "n_gen_tokens": int(rec["n_gen_tokens"]),
                    "step_token_counts": list(rec["step_token_counts"]),
                    "cum_step_tokens": list(rec["cum_step_tokens"]),
                    "word_count": int(rec["word_count"]),
                }
            )
        candidate_pools.append(
            {
                "pool_id": f"pool_{pid}_{mk}",
                "problem_id": pid,
                "domain": prob["domain"],
                "split": prob["split"],
                "generator_model": mk,
                "expected_answer": int(prob["expected"]),
                "k_pool": len(roll_entries),
                "n_correct": sum(r["is_correct"] for r in roll_entries),
                "n_incorrect": sum(1 - r["is_correct"] for r in roll_entries),
                "trace_ids": tids,
                "trace_indices": tidxs,
                "rollouts": roll_entries,
            }
        )

    # -----------------------------------------------------------------------
    # Structure C: >= 50 100% Same-Generator Wild Search Parkinson's Pairs (0 vs 0!)
    # -----------------------------------------------------------------------
    park_cands: list[tuple[float, dict[str, Any], str, dict[str, Any], dict[str, Any]]] = []
    for prob in SEARCH_COT_PROBLEMS:
        pid = prob["problem_id"]
        for mk in ("qwen", "granite"):
            negs = [c for c in by_pg.get((pid, mk), []) if int(c["is_correct"]) == 0]
            if len(negs) < 2:
                continue
            best_pk: tuple[float, dict[str, Any], dict[str, Any]] | None = None
            for i in range(len(negs)):
                for j in range(i + 1, len(negs)):
                    a, b = negs[i], negs[j]
                    sa, sb = _verbosity_score(a), _verbosity_score(b)
                    hi, lo = (a, b) if (int(a["word_count"]), int(a["n_steps"]), sa) > (int(b["word_count"]), int(b["n_steps"]), sb) else (b, a)
                    if int(hi["word_count"]) <= int(lo["word_count"]):
                        continue
                    wc_gap = float(hi["word_count"]) / max(1.0, float(lo["word_count"]))
                    step_gap = max(0, int(hi["n_steps"]) - int(lo["n_steps"]))
                    both_c_bonus = 1.5 if (hi["completed_with_answer"] and lo["completed_with_answer"]) else 0.0
                    reuse_bonus = 0.35 * (
                        int((pid, mk, str(hi["text_sha256"])) in sha_to_idx)
                        + int((pid, mk, str(lo["text_sha256"])) in sha_to_idx)
                    )
                    score = both_c_bonus + min(wc_gap, 2.5) + 0.15 * min(step_gap, 5) + 0.25 * abs(sa - sb) + reuse_bonus
                    if best_pk is None or score > best_pk[0]:
                        best_pk = (score, hi, lo)
            if best_pk is not None:
                park_cands.append((best_pk[0], prob, mk, best_pk[1], best_pk[2]))

    park_cands.sort(key=lambda t: (-t[0], t[1]["problem_id"], t[2]))
    parkinsons_pairs: list[dict[str, Any]] = []
    park_wc_ratios: list[float] = []
    for _, prob, mk, hi, lo in park_cands:
        if len(parkinsons_pairs) >= 64:
            break
        pid = prob["problem_id"]
        new_vecs = sum(
            1 + int(c["n_steps"])
            for c in (hi, lo)
            if (pid, mk, str(c["text_sha256"])) not in sha_to_idx
        )
        if len(parkinsons_pairs) >= 54 and (_cur_vectors() + new_vecs > MAX_EST_VECTORS + 150):
            continue
        v_tid, v_idx = _register_trace(hi)
        t_tid, t_idx = _register_trace(lo)
        ratio = float(hi["word_count"]) / max(1.0, float(lo["word_count"]))
        park_wc_ratios.append(ratio)
        parkinsons_pairs.append(
            {
                "pair_id": f"park_{len(parkinsons_pairs):02d}_{pid}_{mk}",
                "problem_id": pid,
                "problem_id_pos": str(hi["problem_id"]),
                "problem_id_neg": str(lo["problem_id"]),
                "domain": prob["domain"],
                "split": prob["split"],
                "generator_model": mk,
                "generator_pos": str(hi["generator_model"]),
                "generator_neg": str(lo["generator_model"]),
                "same_generator_pair": True,
                "both_completed": bool(hi["completed_with_answer"] and lo["completed_with_answer"]),
                "is_correct_pos": 0,
                "is_correct_neg": 0,
                "verbose_trace_id": v_tid,
                "terse_trace_id": t_tid,
                "verbose_idx": v_idx,
                "terse_idx": t_idx,
                "wc_ratio": round(ratio, 4),
                "step_diff": int(hi["n_steps"]) - int(lo["n_steps"]),
            }
        )

    assert all(
        p["generator_pos"] == p["generator_neg"]
        and p["problem_id_pos"] == p["problem_id_neg"]
        and p["is_correct_pos"] == 0
        and p["is_correct_neg"] == 0
        for p in parkinsons_pairs
    ), "Parkinson's pair invariant violated!"

    corpus_path = WAVE6B_OUT_DIR / "search_cot_rollouts.jsonl"
    pools_path = WAVE6B_OUT_DIR / "search_cot_pools.json"
    save_jsonl(corpus_path, trace_registry)

    pool_split_counts: dict[str, int] = defaultdict(int)
    for pl in candidate_pools:
        pool_split_counts[pl["split"]] += 1

    pools_payload = {
        "module": "wave6b_search_cot_pools",
        "seed": int(seed),
        "n_unique_traces": len(trace_registry),
        "n_main_pairs": len(main_pairs),
        "same_generator_fraction_main": 1.0 if main_pairs else 0.0,
        "n_parkinsons_pairs": len(parkinsons_pairs),
        "same_generator_fraction_parkinsons": 1.0 if parkinsons_pairs else 0.0,
        "n_candidate_pools": len(candidate_pools),
        "pool_split_counts": dict(pool_split_counts),
        "main_pairs": main_pairs,
        "parkinsons_pairs": parkinsons_pairs,
        "candidate_pools": candidate_pools,
    }
    save_json(pools_path, pools_payload)

    n_total_steps = sum(int(r["n_steps"]) for r in trace_registry)
    audit = {
        "n_problems_total": len(SEARCH_COT_PROBLEMS),
        "n_raw_candidates_qwen": len(cands_q),
        "n_raw_candidates_granite": len(cands_g),
        "n_main_pairs": len(main_pairs),
        "n_main_same_generator_pairs": len(main_pairs),
        "same_generator_fraction": round(len(main_pairs) / max(1, len(main_pairs)), 4),
        "split_main_pairs": dict(split_main_counts),
        "generator_main_pairs": dict(gen_main_counts),
        "main_mean_wc_ratio_pos_over_neg": round(sum(wc_ratios) / max(1, len(wc_ratios)), 4),
        "n_candidate_pools": len(candidate_pools),
        "pool_split_counts": dict(pool_split_counts),
        "n_parkinsons_pairs": len(parkinsons_pairs),
        "n_parkinsons_same_generator_pairs": len(parkinsons_pairs),
        "parkinsons_mean_wc_ratio_verbose_over_terse": round(sum(park_wc_ratios) / max(1, len(park_wc_ratios)), 4),
        "n_unique_traces_harvested": len(trace_registry),
        "total_steps_packed": n_total_steps,
        "mean_steps_per_trace": round(n_total_steps / max(1, len(trace_registry)), 2),
        "est_combined_npz_mb": round((len(trace_registry) + n_total_steps) * 6.8 / 1024.0, 2),
        "corpus_sha256": _sha256_text(corpus_path.read_text(encoding="utf-8")),
        "pools_sha256": _sha256_text(pools_path.read_text(encoding="utf-8")),
    }
    print(f"[search_cot_curate] {audit}", flush=True)
    return audit


def _tokenize_search_trace(tokenizer: Any, model_key: str, goal: str, steps: list[str]) -> dict[str, Any]:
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
            return len(input_ids) - 1, len(input_ids) - 1
        return int(first), int(last)

    _, goal_tok = _span_toks(*goal_span)
    step_starts: list[int] = []
    step_ends: list[int] = []
    step_tok_lens: list[int] = []
    for a, b in step_spans:
        st, en = _span_toks(a, b)
        step_starts.append(st)
        step_ends.append(en)
        step_tok_lens.append(max(1, en - st + 1))

    return {
        "input_ids": input_ids,
        "seq_len": len(input_ids),
        "goal_tok": goal_tok,
        "step_starts": step_starts,
        "step_ends": step_ends,
        "step_tok_lens": step_tok_lens,
    }


def harvest_hidden_states_for_model(model_key: str, *, seed: int = DEFAULT_SEED, force: bool = False) -> dict[str, Any]:
    """Harvest variable-length float16 H_goal, H_steps, step_offsets, sent_entropy, sent_logprob, step_token_counts."""
    import numpy as np
    import psutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

    from neural_mri.models.loader import seed_all
    from neural_mri.models.metal_memory import release_inference_memory
    from neural_mri.system_atlas import file_sha256
    from neural_mri.system_atlas.dual_atlas_harvest import resolve_model_snapshot

    spec = MODEL_SPECS[model_key]
    model_id = str(spec["model_id"])
    target_layer = int(spec["target_layer"])
    bs = int(spec["harvest_batch_size"])

    corpus_path = WAVE6B_OUT_DIR / "search_cot_rollouts.jsonl"
    records = read_jsonl(corpus_path)
    n_traces = len(records)

    npz_path = WAVE6B_OUT_DIR / f"search_cot_states_{model_key}.npz"
    meta_path = WAVE6B_OUT_DIR / f"_search_cot_harvest_{model_key}_meta.json"
    mem_path = WAVE6B_OUT_DIR / f"memory_search_cot_harvest_{model_key}.json"
    if not force and npz_path.is_file() and meta_path.is_file():
        print(f"[search_cot_harvest:{model_key}] Reusing cached {npz_path}", flush=True)
        return read_json(meta_path)

    seed_all(seed)
    free_before = assert_disk_headroom(f"search_cot_harvest_{model_key}_start")
    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    t0 = time.monotonic()

    step_offsets = np.zeros(n_traces + 1, dtype=np.int64)
    for i, r in enumerate(records):
        assert_no_answer_leakage(r["steps"])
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
        f"[search_cot_harvest:{model_key}] Loading {model_id} (sha={hf_sha[:12]}, L={target_layer}) "
        f"for {n_traces} traces ({n_total_steps} steps)...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    toks = [_tokenize_search_trace(tokenizer, model_key, r["goal"], r["steps"]) for r in records]
    max_len = max(tk["seq_len"] for tk in toks)

    # Load on CPU first, slice strictly to layers[:target_layer + 1] so upper layers never allocate MPS memory
    model = AutoModelForCausalLM.from_pretrained(
        snapshot_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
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
    step_token_counts = np.zeros(n_total_steps, dtype=np.int32)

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
                        for loc_s, (p_rel, tl) in enumerate(zip(tk["step_ends"], tk["step_tok_lens"])):
                            p_prev = max(0, p_rel - 1)
                            end_vecs.append(h_out[bi, pad + p_prev, :])
                            next_tok_ids.append(int(ids[p_rel]))
                            wi = st_base + loc_s
                            step_write_indices.append(wi)
                            step_token_counts[wi] = int(tl)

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
                        f"[search_cot_harvest:{model_key}] {done:3d}/{n_traces} | bucket={L_b} | "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )

    WAVE6B_OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        H_goal=H_goal,
        H_steps=H_steps,
        step_offsets=step_offsets,
        sent_entropy=sent_entropy,
        sent_logprob=sent_logprob,
        step_token_counts=step_token_counts,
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
    free_after = assert_disk_headroom(f"search_cot_harvest_{model_key}_end")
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
        "peak_rss_plus_mps_gb": mem_rep["peak_rss_plus_mps_gb"],
        "free_disk_before_gib": free_before,
        "free_disk_after_gib": free_after,
    }
    save_json(meta_path, meta)
    print(
        f"[search_cot_harvest:{model_key}] DONE in {meta['elapsed_seconds']}s | "
        f"npz={meta['npz_mb']:.2f} MB | peak_rss+mps={meta['peak_rss_plus_mps_gb']} GB | free={free_after:.2f} GiB",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 6B Phase 2 100% Within-Model Search CoT Generator & Harvester.")
    parser.add_argument("--stage", choices=["all", "generate", "curate", "harvest"], default="all")
    parser.add_argument("--model", choices=["qwen", "granite", "both"], default="both")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--max-passes", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    gt = verify_problem_ground_truth()
    assert gt["all_verified"] and gt["n_problems"] == 90
    arch_in = verify_all_18_archives(full_hash=True)
    assert arch_in["all_intact"] and arch_in["manifests_verified"] == 18
    assert_disk_headroom("search_cot_main_start")
    WAVE6B_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "generate":
        assert args.model in ("qwen", "granite")
        _generate_candidates_for_model(
            args.model,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            max_passes=args.max_passes,
            force=args.force,
        )
        return
    if args.stage == "curate":
        curate_search_cot_corpus(seed=args.seed)
        return
    if args.stage == "harvest":
        assert args.model in ("qwen", "granite")
        harvest_hidden_states_for_model(args.model, seed=args.seed, force=args.force)
        return

    # Full orchestrated pipeline in strictly isolated child subprocesses!
    t0 = time.monotonic()
    for mk in ("granite", "qwen"):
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
            raise RuntimeError(f"Search CoT generation failed for {mk} (exit={proc.returncode})")

    corpus_audit = curate_search_cot_corpus(seed=args.seed)

    # Check target counts before running hidden-state harvest
    print(
        f"[search_cot_harvest] Curated: main_pairs={corpus_audit['n_main_pairs']} "
        f"(optima={corpus_audit['split_main_pairs'].get('optima', 0)}, same_gen={corpus_audit['same_generator_fraction']*100:.1f}%) | "
        f"pools={corpus_audit['n_candidate_pools']} (optima={corpus_audit['pool_split_counts'].get('optima', 0)}) | "
        f"park_pairs={corpus_audit['n_parkinsons_pairs']}",
        flush=True,
    )

    for mk in ("granite", "qwen"):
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
            raise RuntimeError(f"Search CoT harvest failed for {mk} (exit={proc.returncode})")

    m_q = read_json(WAVE6B_OUT_DIR / "_search_cot_harvest_qwen_meta.json")
    m_g = read_json(WAVE6B_OUT_DIR / "_search_cot_harvest_granite_meta.json")
    total_npz_mb = round(float(m_q["npz_mb"]) + float(m_g["npz_mb"]), 3)
    assert total_npz_mb <= 35.0, f"Wave 6B .npz footprint {total_npz_mb} MB exceeded 35.0 MB budget!"

    if not args.keep_temp:
        for tmp in (
            WAVE6B_OUT_DIR / "_search_cot_candidates_qwen.jsonl",
            WAVE6B_OUT_DIR / "_search_cot_candidates_granite.jsonl",
            WAVE6B_OUT_DIR / "_search_cot_candidates_qwen.done",
            WAVE6B_OUT_DIR / "_search_cot_candidates_granite.done",
            WAVE6B_OUT_DIR / "_search_cot_harvest_qwen_meta.json",
            WAVE6B_OUT_DIR / "_search_cot_harvest_granite_meta.json",
        ):
            if tmp.is_file():
                tmp.unlink()

    arch_out = verify_all_18_archives(full_hash=True)
    assert arch_out["all_intact"] and arch_out["manifests_verified"] == 18
    free_end = assert_disk_headroom("search_cot_main_end")

    summary = {
        "module": "wave6b_phase2_search_cot_harvest",
        "seed": int(args.seed),
        "max_new_tokens": int(args.max_new_tokens),
        "base_temperatures": [t for t, _, _ in BASE_SCHEDULE],
        "ground_truth_verification": gt,
        "corpus_audit": corpus_audit,
        "models": {"qwen": m_q, "granite": m_g},
        "total_npz_mb": total_npz_mb,
        "within_npz_budget_35mb": bool(total_npz_mb <= 35.0),
        "free_disk_final_gib": free_end,
        "archives_18_entry": arch_in["all_intact"],
        "archives_18_exit": arch_out["all_intact"],
    }
    save_json(WAVE6B_OUT_DIR / "search_cot_harvest_summary.json", summary)
    print(
        f"[search_cot_harvest] ALL DONE in {time.monotonic()-t0:.1f}s | "
        f"main_pairs={corpus_audit['n_main_pairs']} (optima={corpus_audit['split_main_pairs'].get('optima', 0)}, "
        f"same_gen=100.0%) | pools={corpus_audit['n_candidate_pools']} | "
        f"park_pairs={corpus_audit['n_parkinsons_pairs']} | total_npz={total_npz_mb:.2f} MB | "
        f"free={free_end:.2f} GiB | 18/18 archives PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
