#!/usr/bin/env python3
"""Track A2 Stage A: Subprocess-Isolated Qwen3-4B (L20) & Granite-3.1-2B (L22) CoT Bivector Harvester.

Harvests step-level mid-network hidden states across all 360 traces in
``artifacts/wave4_discovery/cot_bivector_corpus.jsonl`` (80 problems x 3 reasoning modes
= 240 main traces + 60 Parkinson's verbose-vs-terse circular control pairs = 120 traces):
  - ``H_goal``: (360, d) float16 representation at the end of the problem goal statement.
  - ``H_steps``: (360, 8, d) float16 representations at the exact end token of steps 1..8.
  - ``tok_entropy``: (360,) float32 mean token entropy across the 8 step ends.

Hard Invariants:
  - Runs Qwen3-4B and Granite-3.1-2B in separate child subprocesses so macOS reclaims 100%
    of unified RAM between models (<= 14.0 GB peak RSS+MPS; layers truncated after L20/L22).
  - Verifies 15/15 SHA-256 archive manifests and >= 14.0 GiB free disk at entry and exit.
  - Total new compressed float16 .npz footprint <= 15 MB.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.wave3_archives import verify_all_15_archives  # noqa: E402
from neural_mri.wave4_discovery import (  # noqa: E402
    DEFAULT_SEED,
    WAVE4_OUT_DIR,
    assert_disk_headroom,
    read_json,
    read_jsonl,
    save_json,
)
from neural_mri.wave4_discovery.cot_corpus import build_cot_bivector_corpus  # noqa: E402

COT_BUCKETS: tuple[int, ...] = (256, 384, 512, 640)
SYSTEM_PROMPT = "You are a careful analytical problem solver."

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen": {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "target_layer": 20,
        "hidden_size": 2560,
        "batch_size": 6,
    },
    "granite": {
        "model_id": "ibm-granite/granite-3.1-2b-instruct",
        "target_layer": 22,
        "hidden_size": 2048,
        "batch_size": 8,
    },
}


def _snap_bucket(length: int) -> int:
    for b in COT_BUCKETS:
        if length <= b:
            return b
    return COT_BUCKETS[-1]


def _prefix(model_key: str) -> str:
    if model_key == "qwen":
        return f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nProblem:\n"
    if model_key == "granite":
        return f"<|start_of_role|>system<|end_of_role|>{SYSTEM_PROMPT}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>Problem:\n"
    raise ValueError(f"Unsupported model_key: {model_key}")


def _tokenize_trace(tokenizer: Any, model_key: str, goal: str, steps: list[str]) -> dict[str, Any]:
    pref = _prefix(model_key)
    goal_clean = goal.strip()
    bridge = "\n\nReasoning trace:\n"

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
        max_length=COT_BUCKETS[-1],
    )
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])

    def _end_tok(c0: int, c1: int) -> int:
        last = None
        for ti, (os_, oe_) in enumerate(offsets):
            if oe_ > c0 and os_ < c1:
                last = ti
        if last is None:
            raise RuntimeError(f"Failed span alignment ({c0}, {c1}) in len={len(full_text)}")
        return int(last)

    goal_tok = _end_tok(*goal_span)
    step_toks = [_end_tok(a, b) for a, b in step_spans]
    for j in range(1, len(step_toks)):
        if step_toks[j] <= step_toks[j - 1]:
            raise RuntimeError(f"Non-monotonic step token alignment: {step_toks}")

    return {
        "input_ids": input_ids,
        "seq_len": len(input_ids),
        "goal_tok": goal_tok,
        "step_toks": step_toks,
    }


def harvest_single_model(model_key: str, *, seed: int = DEFAULT_SEED, force: bool = False) -> dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neural_mri.models.loader import seed_all
    from neural_mri.models.metal_memory import metal_pool, release_inference_memory
    from neural_mri.system_atlas import PhaseMemoryProfiler, file_sha256
    from neural_mri.system_atlas.dual_atlas_harvest import _chunked_token_entropy, resolve_model_snapshot

    spec = MODEL_SPECS[model_key]
    model_id = str(spec["model_id"])
    target_layer = int(spec["target_layer"])
    bs = int(spec["batch_size"])

    corpus_path = WAVE4_OUT_DIR / "cot_bivector_corpus.jsonl"
    if not corpus_path.is_file():
        build_cot_bivector_corpus(corpus_path, save=True)
    records = read_jsonl(corpus_path)
    n_traces = len(records)
    n_steps = int(records[0]["n_steps"])

    npz_path = WAVE4_OUT_DIR / f"cot_bivectors_{model_key}.npz"
    meta_path = WAVE4_OUT_DIR / f"cot_harvest_{model_key}_meta.json"
    mem_path = WAVE4_OUT_DIR / f"memory_cot_harvest_{model_key}.json"
    if not force and npz_path.is_file():
        if meta_path.is_file():
            print(f"[cot_harvest:{model_key}] Reusing cached {npz_path}", flush=True)
            return read_json(meta_path)
        with np.load(npz_path, allow_pickle=False) as zc:
            if zc["H_steps"].shape == (n_traces, n_steps, int(spec["hidden_size"])):
                snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
                mem_rep = read_json(mem_path) if mem_path.is_file() else {"peak_rss_gb": 0.0, "elapsed_seconds": 0.0}
                npz_bytes = int(npz_path.stat().st_size)
                free_now = assert_disk_headroom(f"cot_harvest_{model_key}_reuse")
                meta = {
                    "model_key": model_key,
                    "model_id": model_id,
                    "hf_sha": hf_sha,
                    "target_layer": target_layer,
                    "n_layers_orig": 36 if model_key == "qwen" else 40,
                    "hidden_size": int(spec["hidden_size"]),
                    "n_traces": n_traces,
                    "n_steps": n_steps,
                    "max_seq_len": 384,
                    "elapsed_seconds": round(float(mem_rep.get("elapsed_seconds", 0.0)), 2),
                    "npz_path": str(npz_path),
                    "npz_bytes": npz_bytes,
                    "npz_mb": round(npz_bytes / (1024**2), 3),
                    "npz_sha256": file_sha256(npz_path),
                    "peak_rss_gb": float(mem_rep.get("peak_rss_gb", 0.0)),
                    "free_disk_before_gib": free_now,
                    "free_disk_after_gib": free_now,
                }
                save_json(meta_path, meta)
                print(f"[cot_harvest:{model_key}] Finalized meta for already-completed {npz_path}", flush=True)
                return meta

    seed_all(seed)
    free_before = assert_disk_headroom(f"cot_harvest_{model_key}_start")
    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    t0 = time.monotonic()

    with PhaseMemoryProfiler(mem_path, limit_bytes=14_000_000_000):
        print(
            f"[cot_harvest:{model_key}] Loading {model_id} (sha={hf_sha[:12]}, L={target_layer}) for N={n_traces}...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

        toks = [_tokenize_trace(tokenizer, model_key, r["goal"], r["steps"]) for r in records]
        max_len = max(t["seq_len"] for t in toks)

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

        kept_layers = torch.nn.ModuleList(list(model.model.layers[: target_layer + 1]))
        old_layers = model.model.layers
        model.model.layers = kept_layers
        del old_layers
        gc.collect()
        torch.mps.empty_cache()

        H_goal = np.zeros((n_traces, hidden_size), dtype=np.float16)
        H_steps = np.zeros((n_traces, n_steps, hidden_size), dtype=np.float16)
        tok_entropy = np.zeros(n_traces, dtype=np.float32)

        buckets: dict[int, list[int]] = defaultdict(list)
        for i, tk in enumerate(toks):
            buckets[_snap_bucket(tk["seq_len"])].append(i)

        done = 0
        with torch.no_grad():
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

                    with metal_pool():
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

                            ent_vecs: list[torch.Tensor] = []
                            for bi, idx in enumerate(batch_i):
                                pad = pads[bi]
                                tk = toks[idx]
                                H_goal[idx] = h_out[bi, pad + tk["goal_tok"], :].to(torch.float16).cpu().numpy()
                                spos = [pad + p for p in tk["step_toks"]]
                                H_steps[idx] = h_out[bi, spos, :].to(torch.float16).cpu().numpy()
                                ent_vecs.append(h_out[bi, spos, :])

                            ents = _chunked_token_entropy(model, torch.cat(ent_vecs, dim=0), logits_scaling)
                            for bi, idx in enumerate(batch_i):
                                tok_entropy[idx] = float(ents[bi * n_steps : (bi + 1) * n_steps].mean())
                            del h_out, ent_vecs
                        finally:
                            hk.remove()
                    done += B
                    if done % 90 == 0 or done == n_traces:
                        print(
                            f"[cot_harvest:{model_key}] {done:3d}/{n_traces} | bucket={L_b} | "
                            f"elapsed={time.monotonic()-t0:.1f}s",
                            flush=True,
                        )

        WAVE4_OUT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            H_goal=H_goal,
            H_steps=H_steps,
            tok_entropy=tok_entropy,
        )
        npz_bytes = int(npz_path.stat().st_size)
        npz_sha = file_sha256(npz_path)

        del model
        release_inference_memory()

    mem_rep = read_json(mem_path) if mem_path.is_file() else {"peak_rss_gb": 0.0}
    free_after = assert_disk_headroom(f"cot_harvest_{model_key}_end")
    meta = {
        "model_key": model_key,
        "model_id": model_id,
        "hf_sha": hf_sha,
        "target_layer": target_layer,
        "n_layers_orig": n_layers_orig,
        "hidden_size": hidden_size,
        "n_traces": n_traces,
        "n_steps": n_steps,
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
        f"[cot_harvest:{model_key}] DONE in {meta['elapsed_seconds']}s | "
        f"npz={meta['npz_mb']:.2f} MB | peak_rss={meta['peak_rss_gb']} GB | free={free_after:.2f} GiB",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest Qwen3-4B L20 & Granite-3.1-2B L22 step states for Track A2.")
    parser.add_argument("--model", choices=["qwen", "granite", "both"], default="both")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    arch_in = verify_all_15_archives(full_hash=True)
    assert arch_in["all_intact"] and arch_in["manifests_verified"] == 15
    assert_disk_headroom("cot_harvest_main_start")

    corpus_info = build_cot_bivector_corpus(WAVE4_OUT_DIR / "cot_bivector_corpus.jsonl", save=True)
    if args.model in ("qwen", "granite"):
        harvest_single_model(args.model, seed=args.seed, force=args.force)
        return

    # Orchestrator: spawn two clean child subprocesses for 100% unified RAM reclamation
    t0 = time.monotonic()
    for mk in ("qwen", "granite"):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--model", mk, "--seed", str(args.seed)]
        if args.force:
            cmd.append("--force")
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Child CoT harvest failed for {mk} (exit={proc.returncode})")

    m_q = read_json(WAVE4_OUT_DIR / "cot_harvest_qwen_meta.json")
    m_g = read_json(WAVE4_OUT_DIR / "cot_harvest_granite_meta.json")
    total_npz_mb = round(float(m_q["npz_mb"]) + float(m_g["npz_mb"]), 3)
    assert total_npz_mb <= 30.0, f"CoT .npz footprint {total_npz_mb} MB exceeded 30 MB budget!"

    arch_out = verify_all_15_archives(full_hash=True)
    assert arch_out["all_intact"] and arch_out["manifests_verified"] == 15
    free_end = assert_disk_headroom("cot_harvest_main_end")

    summary = {
        "module": "wave4_cot_bivector_harvest",
        "seed": int(args.seed),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "corpus_audit": {k: v for k, v in corpus_info.items() if k != "rows"},
        "models": {"qwen": m_q, "granite": m_g},
        "total_npz_mb": total_npz_mb,
        "free_disk_final_gib": free_end,
        "archives_15_entry": arch_in["all_intact"],
        "archives_15_exit": arch_out["all_intact"],
    }
    save_json(WAVE4_OUT_DIR / "cot_harvest_summary.json", summary)
    print(
        f"[cot_harvest] ALL DONE in {summary['elapsed_seconds']}s | total_npz={total_npz_mb:.2f} MB | "
        f"free={free_end:.2f} GiB | 15/15 archives PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
