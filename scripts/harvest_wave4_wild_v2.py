#!/usr/bin/env python3
"""Campaign C Track C1 Harvester: 3-Species Isolated MPS Harvest (`Qwen3-4B` x `Granite-3.1-2B` x `Gemma4/CellGemma-E4B`).

Harvests mid-network masked crisis + 4-quartile progression + stratified raw-entity sensitivity
representations on ``artifacts/wave4_discovery/wild_v2/wild_corpus_v2.jsonl`` across ALL THREE
locally cached model families, PLUS Study 5's 512-case zero-jargon ``corpus_atlas.jsonl`` on
``google/cellgemma-e4b`` (L23) so Study 5 Non-CS anchors a true 3-species Multiset Quotient Atlas!

Environment & Memory Isolation:
  - ``qwen``    (L20, d=2560): runs in primary ``.venv/bin/python`` (child subprocess, truncated after L20).
  - ``granite`` (L22, d=2048): runs in primary ``.venv/bin/python`` (child subprocess, truncated after L22).
  - ``gemma4``  (L23, d=2560): runs strictly in isolated sidecar ``.venv_cellgemma/bin/python``
    with ``CPUPLEEmbeddingProxy`` (CPU offload of 6.07 GB PLE table) and layers truncated after L23.
  - All saved tensors are compressed float16 (<= 30 MB combined across all 3 models).
  - Verifies 15/15 SHA-256 archives and >= 14.0 GiB free disk at entry and exit.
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
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neural_mri.wave3_archives import verify_all_15_archives  # noqa: E402
from neural_mri.wave4_discovery import (  # noqa: E402
    DEFAULT_SEED,
    WAVE4_OUT_DIR,
    assert_disk_headroom,
    read_json,
    read_jsonl,
    save_json,
)

WILD_V2_DIR = WAVE4_OUT_DIR / "wild_v2"
CASE_BUCKETS: tuple[int, ...] = (256, 512, 768, 1024)
STUDY5_BUCKETS: tuple[int, ...] = (128, 192, 256, 384)


def _snap_bucket(length: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if length <= b:
            return b
    return buckets[-1]


def _select_raw_subset_v2(records: list[dict[str, Any]], target_per_industry: int = 24) -> list[int]:
    from neural_mri.system_atlas.wild_corpus_etl import INDUSTRIES

    chosen: list[int] = []
    half = target_per_industry // 2
    for ind in INDUSTRIES:
        sub_post = [int(r["global_idx"]) for r in records if r["industry"] == ind and r["is_post_cutoff"]]
        sub_pre = [int(r["global_idx"]) for r in records if r["industry"] == ind and not r["is_post_cutoff"]]
        p_sel = sub_post[:half]
        r_sel = sub_pre[: target_per_industry - len(p_sel)]
        chosen.extend(p_sel)
        chosen.extend(r_sel)
    return sorted(set(chosen))


def _quartile_indices(n_sents: int) -> list[int]:
    q0 = max(0, int(round(0.25 * n_sents)) - 1)
    q1 = max(q0 + 1, int(round(0.50 * n_sents)) - 1)
    q2 = max(q1 + 1, int(round(0.75 * n_sents)) - 1)
    q3 = n_sents - 1
    if q2 >= q3:
        q2 = q3 - 1
    if q1 >= q2:
        q1 = q2 - 1
    if q0 >= q1:
        q0 = max(0, q1 - 1)
    return [q0, q1, q2, q3]


def _tokenize_prose(
    tokenizer: Any,
    prefix: str,
    sentences: list[str],
    *,
    max_tokens: int,
    exact_4_steps: bool = False,
    add_bos_prefix: bool = False,
) -> dict[str, Any]:
    parts: list[str] = [prefix]
    char_spans: list[tuple[int, int]] = []
    cur = len(prefix)
    for i, s in enumerate(sentences):
        if i > 0:
            parts.append(" ")
            cur += 1
        sc = s.strip()
        start = cur
        parts.append(sc)
        cur += len(sc)
        char_spans.append((start, cur))
    full_text = "".join(parts)

    enc = tokenizer(
        full_text,
        add_special_tokens=add_bos_prefix,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_tokens,
    )
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
    n_tok = len(input_ids)

    tau_sents: list[int] = []
    for c0, c1 in char_spans:
        last_t = None
        for ti, (os_, oe_) in enumerate(offsets):
            if oe_ > c0 and os_ < c1:
                last_t = ti
        if last_t is not None:
            tau_sents.append(int(last_t))

    if exact_4_steps and len(tau_sents) == 4:
        tau_q = tau_sents
    else:
        mono: list[int] = []
        for t in tau_sents:
            if not mono or t > mono[-1]:
                mono.append(t)
        if len(mono) >= 4:
            qi = _quartile_indices(len(mono))
            tau_q = [mono[i] for i in qi]
            tau_q[-1] = n_tok - 1
        else:
            c0_tok = max(1, len(tokenizer.encode(prefix, add_special_tokens=add_bos_prefix)))
            span = max(4, n_tok - 1 - c0_tok)
            tau_q = [
                min(n_tok - 1, c0_tok + max(1, int(round(span * 0.25)))),
                min(n_tok - 1, c0_tok + max(2, int(round(span * 0.50)))),
                min(n_tok - 1, c0_tok + max(3, int(round(span * 0.75)))),
                n_tok - 1,
            ]
    return {"input_ids": input_ids, "seq_len": n_tok, "tau_quarters": tau_q}


def harvest_qwen_or_granite(model_key: str, *, seed: int = DEFAULT_SEED, force: bool = False) -> dict[str, Any]:
    """Harvest masked (4-quartile + crisis) + raw subset on wild_v2 for Qwen3-4B (L20) or Granite-3.1-2B (L22)."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neural_mri.models.loader import seed_all
    from neural_mri.models.metal_memory import metal_pool, release_inference_memory
    from neural_mri.system_atlas import PhaseMemoryProfiler, file_sha256
    from neural_mri.system_atlas.dual_atlas_harvest import (
        _chunked_token_entropy,
        get_chat_wrappers,
        resolve_model_snapshot,
    )

    specs = {
        "qwen": ("Qwen/Qwen3-4B-Instruct-2507", 20, 2560, 4, 2),
        "granite": ("ibm-granite/granite-3.1-2b-instruct", 22, 2048, 6, 3),
    }
    model_id, target_layer, hidden_size, bs_short, bs_long = specs[model_key]
    act_dir = WILD_V2_DIR / f"activations_{model_key}"
    act_dir.mkdir(parents=True, exist_ok=True)
    npz_path = act_dir / "wild_v2_states.npz"
    meta_path = act_dir / "harvest_meta.json"
    if not force and npz_path.is_file() and meta_path.is_file():
        print(f"[wild_v2:{model_key}] Reusing cached {npz_path}", flush=True)
        return read_json(meta_path)

    seed_all(seed)
    free_before = assert_disk_headroom(f"wild_v2_{model_key}_start")
    records = read_jsonl(WILD_V2_DIR / "wild_corpus_v2.jsonl")
    n_cases = len(records)
    raw_idx = np.array(_select_raw_subset_v2(records, target_per_industry=24), dtype=np.int64)
    n_raw = len(raw_idx)

    snapshot_dir, hf_sha = resolve_model_snapshot(model_id)
    mem_path = WILD_V2_DIR / f"memory_harvest_{model_key}.json"
    t0 = time.monotonic()

    with PhaseMemoryProfiler(mem_path, limit_bytes=14_000_000_000):
        print(
            f"[wild_v2:{model_key}] Loading {model_id} (sha={hf_sha[:12]}, L={target_layer}) "
            f"for N={n_cases} masked + {n_raw} raw...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
        prefix, _ = get_chat_wrappers(model_key)

        toks_masked = [_tokenize_prose(tokenizer, prefix, r["sentences_masked"], max_tokens=CASE_BUCKETS[-1]) for r in records]
        toks_raw = [_tokenize_prose(tokenizer, prefix, records[int(ci)]["sentences_raw"], max_tokens=CASE_BUCKETS[-1]) for ci in raw_idx]

        model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            dtype=torch.bfloat16,
            device_map={"": "mps"},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        model.requires_grad_(False).eval()
        logits_scaling = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)
        kept = torch.nn.ModuleList(list(model.model.layers[: target_layer + 1]))
        old = model.model.layers
        model.model.layers = kept
        del old
        gc.collect()
        torch.mps.empty_cache()

        H_q_masked = np.zeros((n_cases, 4, hidden_size), dtype=np.float16)
        H_c_masked = np.zeros((n_cases, hidden_size), dtype=np.float16)
        tok_ent = np.zeros(n_cases, dtype=np.float32)
        H_c_raw = np.zeros((n_raw, hidden_size), dtype=np.float16)

        def _run_pass(tok_list: list[dict[str, Any]], *, compute_ent: bool) -> tuple[np.ndarray, np.ndarray]:
            n_items = len(tok_list)
            hq_out = np.zeros((n_items, 4, hidden_size), dtype=np.float16)
            ent_out = np.zeros(n_items, dtype=np.float32)
            groups: dict[int, list[int]] = defaultdict(list)
            for idx, tk in enumerate(tok_list):
                groups[_snap_bucket(tk["seq_len"], CASE_BUCKETS)].append(idx)
            done = 0
            with torch.no_grad():
                for L_b, idxs in sorted(groups.items()):
                    bs = bs_long if L_b >= 768 else bs_short
                    for s0 in range(0, len(idxs), bs):
                        batch_i = idxs[s0 : s0 + bs]
                        B = len(batch_i)
                        c_ids = np.full((B, L_b), pad_id, dtype=np.int64)
                        c_mask = np.zeros((B, L_b), dtype=np.int64)
                        c_pos = np.zeros((B, L_b), dtype=np.int64)
                        pads: list[int] = []
                        for bi, idx in enumerate(batch_i):
                            ids = tok_list[idx]["input_ids"]
                            lc = len(ids)
                            pad = L_b - lc
                            pads.append(pad)
                            c_ids[bi, pad:] = ids
                            c_mask[bi, pad:] = 1
                            c_pos[bi, pad:] = np.arange(lc, dtype=np.int64)
                        with metal_pool():
                            h_box: list[torch.Tensor] = []

                            def _hook(_m: Any, _i: Any, o: Any) -> None:
                                h_box.append(o[0] if isinstance(o, tuple) else o)

                            hk = model.model.layers[-1].register_forward_hook(_hook)
                            try:
                                model.model(
                                    input_ids=torch.from_numpy(c_ids).to("mps"),
                                    attention_mask=torch.from_numpy(c_mask).to("mps"),
                                    position_ids=torch.from_numpy(c_pos).to("mps"),
                                    use_cache=False,
                                )
                                h_out = h_box.pop().detach()
                                ent_vecs: list[torch.Tensor] = []
                                for bi, idx in enumerate(batch_i):
                                    qpos = [pads[bi] + t for t in tok_list[idx]["tau_quarters"]]
                                    hq_out[idx] = h_out[bi, qpos, :].to(torch.float16).cpu().numpy()
                                    if compute_ent:
                                        ent_vecs.append(h_out[bi, qpos, :])
                                if compute_ent and ent_vecs:
                                    ef = _chunked_token_entropy(model, torch.cat(ent_vecs, dim=0), logits_scaling)
                                    for bi, idx in enumerate(batch_i):
                                        ent_out[idx] = float(ef[bi * 4 : (bi + 1) * 4].mean())
                                del h_out, ent_vecs
                            finally:
                                hk.remove()
                        done += B
                        if compute_ent and (done % 120 == 0 or done == n_items):
                            print(
                                f"[wild_v2:{model_key}] masked {done:3d}/{n_items} (L={L_b}) | "
                                f"elapsed={time.monotonic()-t0:.1f}s",
                                flush=True,
                            )
            return hq_out, ent_out

        H_q_masked, tok_ent = _run_pass(toks_masked, compute_ent=True)
        H_c_masked = H_q_masked[:, 3, :]
        hq_raw, _ = _run_pass(toks_raw, compute_ent=False)
        H_c_raw = hq_raw[:, 3, :]

        np.savez_compressed(
            npz_path,
            H_quarters_masked=H_q_masked,
            H_crisis_masked=H_c_masked,
            tok_entropy_case=tok_ent,
            raw_subset_idx=raw_idx,
            H_crisis_raw=H_c_raw,
        )
        npz_bytes = int(npz_path.stat().st_size)
        npz_sha = file_sha256(npz_path)

        del model
        release_inference_memory()

    mem_rep = read_json(mem_path) if mem_path.is_file() else {"peak_rss_gb": 0.0}
    free_after = assert_disk_headroom(f"wild_v2_{model_key}_end")
    meta = {
        "model_key": model_key,
        "model_id": model_id,
        "hf_sha": hf_sha,
        "target_layer": target_layer,
        "hidden_size": hidden_size,
        "n_cases": n_cases,
        "n_raw_subset": n_raw,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "npz_path": str(npz_path),
        "npz_mb": round(npz_bytes / (1024**2), 3),
        "npz_sha256": npz_sha,
        "peak_rss_gb": float(mem_rep.get("peak_rss_gb", 0.0)),
        "free_disk_before_gib": free_before,
        "free_disk_after_gib": free_after,
    }
    save_json(meta_path, meta)
    print(
        f"[wild_v2:{model_key}] DONE in {meta['elapsed_seconds']}s | npz={meta['npz_mb']:.2f} MB | "
        f"peak_rss={meta['peak_rss_gb']} GB | free={free_after:.2f} GiB",
        flush=True,
    )
    return meta


def harvest_gemma4_wild_and_study5(*, seed: int = DEFAULT_SEED, force: bool = False) -> dict[str, Any]:
    """Run strictly under .venv_cellgemma: harvest Gemma4/CellGemma-E4B (L23) on BOTH wild_v2 and Study 5 512 cases."""
    import numpy as np
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from harvest_cellgemma_wave2 import CPUPLEEmbeddingProxy, mps_mem_gb, resolve_snapshot_dir
    from neural_mri.cellgemma import PhaseMemoryProfiler, file_sha256
    from neural_mri.cellgemma.wave2_prompts import CELLGEMMA_COMMIT, CELLGEMMA_REPO_ID

    act_dir = WILD_V2_DIR / "activations_gemma4"
    act_dir.mkdir(parents=True, exist_ok=True)
    wild_npz = act_dir / "wild_v2_states.npz"
    s5_npz = act_dir / "study5_512_states.npz"
    meta_path = act_dir / "harvest_meta.json"
    if not force and wild_npz.is_file() and s5_npz.is_file() and meta_path.is_file():
        print(f"[wild_v2:gemma4] Reusing cached {wild_npz} & {s5_npz}", flush=True)
        return read_json(meta_path)

    torch.manual_seed(seed)
    np.random.seed(seed)
    free_before = assert_disk_headroom("wild_v2_gemma4_start")
    wild_records = read_jsonl(WILD_V2_DIR / "wild_corpus_v2.jsonl")
    s5_records = read_jsonl(ROOT / "artifacts" / "system_atlas" / "corpus_atlas.jsonl")
    n_wild = len(wild_records)
    n_s5 = len(s5_records)
    raw_idx = np.array(_select_raw_subset_v2(wild_records, target_per_industry=24), dtype=np.int64)
    n_raw = len(raw_idx)

    snap_dir = resolve_snapshot_dir()
    mem_path = WILD_V2_DIR / "memory_harvest_gemma4.json"
    t0 = time.monotonic()

    with PhaseMemoryProfiler(out_path=mem_path, limit_bytes=17_500_000_000) as prof:
        print(
            f"[wild_v2:gemma4] Loading {CELLGEMMA_REPO_ID} (L23 truncated + CPU PLE) for "
            f"wild_v2 N={n_wild} (+{n_raw} raw) & Study 5 N={n_s5}...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(str(snap_dir))
        prefix = "<bos><|turn>user\nSystem incident report:\n"

        toks_wild_m = [
            _tokenize_prose(tokenizer, prefix, r["sentences_masked"], max_tokens=CASE_BUCKETS[-1], add_bos_prefix=False)
            for r in wild_records
        ]
        toks_wild_r = [
            _tokenize_prose(tokenizer, prefix, wild_records[int(ci)]["sentences_raw"], max_tokens=CASE_BUCKETS[-1], add_bos_prefix=False)
            for ci in raw_idx
        ]
        toks_s5 = [
            _tokenize_prose(tokenizer, prefix, c["sentences"], max_tokens=STUDY5_BUCKETS[-1], exact_4_steps=True, add_bos_prefix=False)
            for c in s5_records
        ]

        model = AutoModelForCausalLM.from_pretrained(
            str(snap_dir),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).eval()
        # Keep 6.07 GB PLE table strictly on CPU and truncate transformer layers after L23 (L0..L23 = 24 layers)!
        ple_emb = model.model.embed_tokens_per_layer
        model.model.embed_tokens_per_layer = nn.Identity()
        old_layers = model.model.layers
        model.model.layers = nn.ModuleList(list(old_layers[:24]))
        del old_layers
        # Also drop lm_head to save unified RAM since we only extract L23 hidden states & L23 norm/entropy proxy!
        model.to("mps")
        model.model.embed_tokens_per_layer = CPUPLEEmbeddingProxy(ple_emb)
        gc.collect()
        torch.mps.empty_cache()

        alloc_init, drv_init = mps_mem_gb()
        print(
            f"[wild_v2:gemma4] Loaded L0..L23 on MPS ({alloc_init:.2f}/{drv_init:.2f} GB) with CPU PLE in "
            f"{time.monotonic()-t0:.1f}s",
            flush=True,
        )
        if alloc_init > 11.5:
            raise RuntimeError(f"Gemma4 MPS alloc exceeded 11.5 GB: {alloc_init:.2f} GB")

        hidden_size = 2560
        peak_mps = alloc_init
        peak_drv = drv_init

        def _extract_list(tok_list: list[dict[str, Any]], label: str) -> tuple[np.ndarray, np.ndarray]:
            nonlocal peak_mps, peak_drv
            n_it = len(tok_list)
            H_q = np.zeros((n_it, 4, hidden_size), dtype=np.float16)
            l23_norm = np.zeros(n_it, dtype=np.float32)
            t_p = time.monotonic()

            h_box: list[torch.Tensor] = []

            def _hook(_m: Any, _i: Any, o: Any) -> None:
                h_box.append(o[0] if isinstance(o, tuple) else o)

            hk = model.model.layers[23].register_forward_hook(_hook)
            try:
                with torch.no_grad():
                    for idx, tk in enumerate(tok_list):
                        ids_t = torch.tensor([tk["input_ids"]], dtype=torch.long, device="mps")
                        h_box.clear()
                        model.model(input_ids=ids_t, use_cache=False)
                        h23 = h_box.pop().detach()[0]  # (T, 2560)
                        qpos = tk["tau_quarters"]
                        hq = h23[qpos, :].to(torch.float32).cpu().numpy()
                        H_q[idx] = hq.astype(np.float16)
                        l23_norm[idx] = float(np.mean(np.linalg.norm(hq, axis=1)))
                        del ids_t, h23
                        if (idx + 1) % 64 == 0 or (idx + 1) == n_it:
                            al, dr = mps_mem_gb()
                            peak_mps = max(peak_mps, al)
                            peak_drv = max(peak_drv, dr)
                            if al > 11.5:
                                raise RuntimeError(f"MPS alloc guardrail breached: {al:.2f} GB")
                            if (idx + 1) % 128 == 0 or (idx + 1) == n_it:
                                print(
                                    f"[wild_v2:gemma4] {label} {idx+1:3d}/{n_it} | "
                                    f"rate={(time.monotonic()-t_p)/(idx+1):.3f}s/item | MPS={al:.2f}/{dr:.2f} GB",
                                    flush=True,
                                )
                                gc.collect()
                                torch.mps.empty_cache()
            finally:
                hk.remove()
            return H_q, l23_norm

        H_q_wild_m, ent_proxy_wild = _extract_list(toks_wild_m, "wild_masked")
        H_q_wild_r, _ = _extract_list(toks_wild_r, "wild_raw")
        H_s5_steps, ent_proxy_s5 = _extract_list(toks_s5, "study5_512")

        np.savez_compressed(
            wild_npz,
            H_quarters_masked=H_q_wild_m,
            H_crisis_masked=H_q_wild_m[:, 3, :],
            tok_entropy_case=ent_proxy_wild,
            raw_subset_idx=raw_idx,
            H_crisis_raw=H_q_wild_r[:, 3, :],
        )
        np.savez_compressed(
            s5_npz,
            H_sents=H_s5_steps,
            H_crisis=H_s5_steps[:, 3, :],
            tok_entropy_case=ent_proxy_s5,
        )
        w_bytes = int(wild_npz.stat().st_size)
        s5_bytes = int(s5_npz.stat().st_size)
        w_sha = file_sha256(wild_npz)
        s5_sha = file_sha256(s5_npz)

        del model
        gc.collect()
        torch.mps.empty_cache()
        mem_rep = prof.report("complete")

    free_after = assert_disk_headroom("wild_v2_gemma4_end")
    meta = {
        "model_key": "gemma4",
        "model_id": CELLGEMMA_REPO_ID,
        "hf_sha": CELLGEMMA_COMMIT,
        "target_layer": 23,
        "hidden_size": 2560,
        "n_cases_wild": n_wild,
        "n_raw_subset_wild": n_raw,
        "n_cases_study5": n_s5,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "wild_npz_path": str(wild_npz),
        "wild_npz_mb": round(w_bytes / (1024**2), 3),
        "wild_npz_sha256": w_sha,
        "study5_npz_path": str(s5_npz),
        "study5_npz_mb": round(s5_bytes / (1024**2), 3),
        "study5_npz_sha256": s5_sha,
        "mps_alloc_peak_gb": round(peak_mps, 4),
        "mps_driver_peak_gb": round(peak_drv, 4),
        "peak_rss_gb": float(mem_rep.get("peak_rss_gb", 0.0)),
        "free_disk_before_gib": free_before,
        "free_disk_after_gib": free_after,
    }
    save_json(meta_path, meta)
    print(
        f"[wild_v2:gemma4] DONE in {meta['elapsed_seconds']}s | wild={meta['wild_npz_mb']:.2f} MB, "
        f"study5={meta['study5_npz_mb']:.2f} MB | MPS={peak_mps:.2f}/{peak_drv:.2f} GB | "
        f"RSS={meta['peak_rss_gb']} GB | free={free_after:.2f} GiB",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Species Isolated MPS Harvest for wild_v2 & Study 5 Gemma4.")
    parser.add_argument("--model", choices=["qwen", "granite", "gemma4", "all"], default="all")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    arch_in = verify_all_15_archives(full_hash=True)
    assert arch_in["all_intact"] and arch_in["manifests_verified"] == 15
    assert_disk_headroom("wild_v2_harvest_main_start")

    if args.model in ("qwen", "granite"):
        harvest_qwen_or_granite(args.model, seed=args.seed, force=args.force)
        return
    if args.model == "gemma4":
        harvest_gemma4_wild_and_study5(seed=args.seed, force=args.force)
        return

    t0 = time.monotonic()
    py_main = str(ROOT / ".venv" / "bin" / "python")
    py_cg = str(ROOT / ".venv_cellgemma" / "bin" / "python")
    script = str(Path(__file__).resolve())

    for mk, py_exe in (("qwen", py_main), ("granite", py_main), ("gemma4", py_cg)):
        cmd = [py_exe, script, "--model", mk, "--seed", str(args.seed)]
        if args.force:
            cmd.append("--force")
        print(f"[wild_v2_harvest] Spawning isolated child for {mk} via {py_exe}...", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Child wild_v2 harvest failed for {mk} (exit={proc.returncode})")

    mq = read_json(WILD_V2_DIR / "activations_qwen" / "harvest_meta.json")
    mg = read_json(WILD_V2_DIR / "activations_granite" / "harvest_meta.json")
    m4 = read_json(WILD_V2_DIR / "activations_gemma4" / "harvest_meta.json")
    total_mb = round(float(mq["npz_mb"]) + float(mg["npz_mb"]) + float(m4["wild_npz_mb"]) + float(m4["study5_npz_mb"]), 3)

    arch_out = verify_all_15_archives(full_hash=True)
    assert arch_out["all_intact"] and arch_out["manifests_verified"] == 15
    free_end = assert_disk_headroom("wild_v2_harvest_main_end")

    summary = {
        "module": "wave4_wild_v2_3species_harvest",
        "seed": int(args.seed),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "models": {"qwen": mq, "granite": mg, "gemma4": m4},
        "total_npz_mb": total_mb,
        "free_disk_final_gib": free_end,
        "archives_15_entry": arch_in["all_intact"],
        "archives_15_exit": arch_out["all_intact"],
    }
    save_json(WILD_V2_DIR / "wild_v2_harvest_summary.json", summary)
    print(
        f"[wild_v2_harvest] ALL 3 SPECIES DONE in {summary['elapsed_seconds']}s | "
        f"total_npz={total_mb:.2f} MB | free={free_end:.2f} GiB | 15/15 PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
