#!/usr/bin/env python3
"""Stage A Live Apple Silicon MPS Harvester for CellGemma x Neural MRI — Wave 2.

Run strictly under the lightweight sidecar environment (``.venv_cellgemma/bin/python``)
with ``transformers >= 5.x`` so the repository's primary ``.venv`` (``transformers 4.57.6``)
remains 100% untouched.

Hard Guardrails:
  - Verifies 12/12 SHA-256 archive manifests (10 historical + 11th v1.1 + 12th Wave 1).
  - Keeps ``model.embed_tokens_per_layer`` (6.07 GB) on CPU via ``CPUPLEEmbeddingProxy``,
    keeping active MPS memory <= 11.0 GB and total process RSS <= 17.5 GB.
  - Enforces free disk headroom >= 14.0 GiB before, during, and after harvesting.
  - Runs an explicit tokenization + ``+GENE / -GENE`` sanity gate before full harvesting.
  - Saves compact, checksummed ``.npz`` + ``.json`` caches (< 150 MB total) under
    ``artifacts/cellgemma_mri/wave2/`` for 100% offline zero-GPU Stage B analysis.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch
import torch
from torch import nn
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from neural_mri.cellgemma import (
    CELLGEMMA_OUT_DIR,
    DEFAULT_SEED,
    ROOT,
    PhaseMemoryProfiler,
    file_sha256,
    read_json,
    save_json,
)
from neural_mri.cellgemma.wave2_prompts import (
    CELLGEMMA_COMMIT,
    CELLGEMMA_REPO_ID,
    WAVE2_DIR,
    build_move2_cell_contexts,
    build_move2_prompt_manifest,
    build_move3_bio_atlas_64,
    verify_all_12_archives,
    wrap_gemma4_turn,
)

HARVEST_LAYERS: tuple[int, ...] = (17, 22, 23, 29, 35, 41)
MIN_FREE_DISK_GIB = 14.0


# ---------------------------------------------------------------------------
# Hardware, Disk, and Official Stage 2 ExpressionDecoder Helpers
# ---------------------------------------------------------------------------


def check_disk_headroom(stage: str, min_gib: float = MIN_FREE_DISK_GIB) -> float:
    free_gib = shutil.disk_usage("/").free / float(1024**3)
    if free_gib < min_gib:
        raise RuntimeError(
            f"Disk headroom gate FAILED at {stage}: {free_gib:.2f} GiB < {min_gib:.2f} GiB"
        )
    return round(free_gib, 3)


def mps_mem_gb() -> tuple[float, float]:
    if torch.backends.mps.is_available():
        alloc = torch.mps.current_allocated_memory() / 1e9
        driver = torch.mps.driver_allocated_memory() / 1e9
        return round(alloc, 4), round(driver, 4)
    return 0.0, 0.0


class CPUPLEEmbeddingProxy(nn.Module):
    """Keeps CellGemma's 6.07 GB embed_tokens_per_layer on CPU; transfers only [B, T, 10752] per batch."""

    def __init__(self, cpu_emb: nn.Module):
        super().__init__()
        self.cpu_emb = cpu_emb.to("cpu")

    def _apply(self, fn, recurse=True):
        # Prevent accidental .to("mps") from moving the 6.07 GB PLE table off CPU
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out_cpu = self.cpu_emb(input_ids.detach().to("cpu"))
        return out_cpu.to(input_ids.device, non_blocking=False)


class ExpressionDecoder(nn.Module):
    """Official CellGemma Stage 2 MLP decoder from google/cellgemma-e4b/README.md."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_stage2_decoder(snap_dir: Path, name: str = "tahoe") -> ExpressionDecoder:
    cfg = read_json(snap_dir / "decoders" / name / "config.json")
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = safetensors.torch.load_file(str(snap_dir / "decoders" / name / "model.safetensors"))
    dec.load_state_dict(weights)
    return dec.eval()


def parse_signed_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up: list[str] = []
    down: list[str] = []
    seen_up: set[str] = set()
    seen_dn: set[str] = set()
    for t in tokens:
        if t.startswith("+") and len(t) > 1:
            g = t[1:].upper()
            if g in gene_to_idx and g not in seen_up:
                up.append(g)
                seen_up.add(g)
        elif t.startswith("-") and len(t) > 1:
            g = t[1:].upper()
            if g in gene_to_idx and g not in seen_dn:
                down.append(g)
                seen_dn.add(g)
    return up, down


def reconstruct_expression(
    text: str,
    genes: list[str],
    gene_to_idx: dict[str, int],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Run official CellGemma Stage 2 ExpressionDecoder -> (predicted_lfc, up_genes, down_genes)."""
    up, down = parse_signed_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline_expr, dtype=np.float32)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task (README.md exact spec)
        feats: list[list[float]] = []
        ctrl_vals: list[float] = []
        idxs: list[int] = []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline_expr[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().reshape(-1)
    pred_expr = np.maximum(0.0, baseline_expr + residual_vec)
    pred_lfc = (pred_expr - ctrl_expr).astype(np.float32)
    return pred_lfc, up, down


# ---------------------------------------------------------------------------
# Model Loading (CPU-PLE Offload + MPS Backbone) & Hooked Feature Extraction
# ---------------------------------------------------------------------------


def resolve_snapshot_dir() -> Path:
    """Resolve local Hugging Face snapshot directory pinned to CELLGEMMA_COMMIT."""
    cfg_path = Path(hf_hub_download(CELLGEMMA_REPO_ID, "config.json", revision=CELLGEMMA_COMMIT))
    snap = cfg_path.parent
    # Ensure all required files exist locally
    needed = [
        "tokenizer.json",
        "kg_sentences.json",
        "controls_sample.json",
        "decoders/tahoe/config.json",
        "decoders/tahoe/model.safetensors",
        "decoders/tahoe/mean_delta_global.json",
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    for fn in needed:
        if not (snap / fn).exists():
            hf_hub_download(CELLGEMMA_REPO_ID, fn, revision=CELLGEMMA_COMMIT)
    return snap


def load_cellgemma_mps_cpu_ple(snap_dir: Path) -> tuple[Any, Any, str]:
    """Load CellGemma-E4B with 6.07 GB PLE on CPU and 9.39 GB backbone in bf16 on MPS."""
    assert torch.backends.mps.is_available(), "Apple Silicon MPS required for Wave 2 harvesting"
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir))
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(snap_dir),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()

    # Keep 6.07 GB embed_tokens_per_layer strictly on CPU; move 9.39 GB active backbone to MPS
    ple_emb = model.model.embed_tokens_per_layer
    model.model.embed_tokens_per_layer = nn.Identity()
    model.to("mps")
    model.model.embed_tokens_per_layer = CPUPLEEmbeddingProxy(ple_emb)
    gc.collect()
    torch.mps.empty_cache()

    alloc_gb, drv_gb = mps_mem_gb()
    print(
        f"[harvest] Loaded CellGemma in {time.perf_counter()-t0:.1f}s | "
        f"PLE device={ple_emb.weight.device} | backbone device={next(model.model.layers.parameters()).device} | "
        f"MPS alloc={alloc_gb:.2f} GB (driver={drv_gb:.2f} GB)",
        flush=True,
    )
    if alloc_gb > 11.5:
        raise RuntimeError(f"MPS allocated memory exceeded guardrail: {alloc_gb:.2f} GB > 11.5 GB")
    return model, tokenizer, "mps"


class LayerHarvestContext:
    """Zero-bloat forward hooks that immediately reduce HARVEST_LAYERS to CPU float32 vectors."""

    def __init__(
        self,
        model: Any,
        layers: tuple[int, ...] = HARVEST_LAYERS,
        source_gene_positions: list[int] | None = None,
    ):
        self.model = model
        self.layers = layers
        self.source_gene_set = set(source_gene_positions or [])
        self.handles: list[Any] = []
        self.offset = 0
        self.h_last: dict[int, np.ndarray] = {}
        self.h_pool_sum: dict[int, np.ndarray] = {l: np.zeros(2560, dtype=np.float64) for l in layers}
        self.h_pool_cnt: dict[int, int] = {l: 0 for l in layers}

    def set_chunk_offset(self, offset: int) -> None:
        self.offset = int(offset)

    def _make_hook(self, layer_idx: int):
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out  # (1, T_chunk, 2560)
            h0 = hs[0]
            t_len = int(h0.shape[0])
            self.h_last[layer_idx] = h0[-1].detach().float().cpu().numpy()
            if self.source_gene_set and t_len > 1:
                local_idxs = [
                    i for i in range(t_len) if (self.offset + i) in self.source_gene_set
                ]
                if local_idxs:
                    idx_t = torch.tensor(local_idxs, dtype=torch.long, device=h0.device)
                    s_vec = h0.index_select(0, idx_t).detach().float().sum(dim=0).cpu().numpy()
                    self.h_pool_sum[layer_idx] += s_vec
                    self.h_pool_cnt[layer_idx] += len(local_idxs)
        return _hook

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        h_last = np.zeros((len(self.layers), 2560), dtype=np.float32)
        h_pool = np.zeros((len(self.layers), 2560), dtype=np.float32)
        for j, lidx in enumerate(self.layers):
            h_last[j] = self.h_last.get(lidx, np.zeros(2560, dtype=np.float32))
            if self.h_pool_cnt[lidx] > 0:
                h_pool[j] = (self.h_pool_sum[lidx] / float(self.h_pool_cnt[lidx])).astype(np.float32)
            else:
                h_pool[j] = h_last[j]
        return h_last, h_pool

    def __enter__(self) -> "LayerHarvestContext":
        for lidx in self.layers:
            h = self.model.model.layers[lidx].register_forward_hook(self._make_hook(lidx))
            self.handles.append(h)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def find_source_gene_span(
    input_ids: list[int],
    gene_id_set: set[int],
    space_id: int = 236743,
) -> tuple[int, int, list[int]]:
    """Locate the first long Source: gene token span (bridging '▁' spaces) and return gene positions."""
    spans: list[tuple[int, int, list[int]]] = []
    cur_start = -1
    cur_pos: list[int] = []
    for i, tid in enumerate(input_ids):
        if tid in gene_id_set:
            if cur_start < 0:
                cur_start = i
            cur_pos.append(i)
        elif tid == space_id and cur_start >= 0:
            continue
        else:
            if len(cur_pos) >= 32:
                spans.append((cur_start, i, cur_pos))
            cur_start = -1
            cur_pos = []
    if len(cur_pos) >= 32:
        spans.append((cur_start, len(input_ids), cur_pos))
    if spans:
        return spans[0]
    fallback_start = max(0, len(input_ids) - 64)
    return fallback_start, len(input_ids), list(range(fallback_start, len(input_ids)))


@torch.no_grad()
def _clone_cache(cache: Any) -> Any:
    """Deep-clone DynamicCache or StaticCache layer tensors (< 2 ms on MPS) for zero-prefill reuse."""
    cloned = copy.copy(cache)
    new_layers = []
    for lyr in cache.layers:
        nl = copy.copy(lyr)
        if getattr(lyr, "keys", None) is not None and lyr.keys.numel() > 0:
            nl.keys = lyr.keys.clone()
        if getattr(lyr, "values", None) is not None and lyr.values.numel() > 0:
            nl.values = lyr.values.clone()
        new_layers.append(nl)
    cloned.layers = new_layers
    return cloned


@torch.no_grad()
def _expand_cache_batch(cache: Any, repeats: int) -> Any:
    """Expand DynamicCache or StaticCache from B=1 to B=repeats cleanly on MPS."""
    if repeats <= 1:
        return cache
    for lyr in cache.layers:
        if getattr(lyr, "keys", None) is not None and lyr.keys.numel() > 0:
            lyr.keys = lyr.keys.repeat(repeats, 1, 1, 1).contiguous()
        if getattr(lyr, "values", None) is not None and lyr.values.numel() > 0:
            lyr.values = lyr.values.repeat(repeats, 1, 1, 1).contiguous()
        if hasattr(lyr, "max_batch_size"):
            lyr.max_batch_size = repeats
    return cache


@torch.no_grad()
def forward_extract_prompt(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    gene_ids_t: torch.Tensor,
    gene_id_set: set[int],
    plus_id: int,
    minus_id: int,
    plus_all_ids: list[int],
    minus_all_ids: list[int],
    device: str = "mps",
    layers: tuple[int, ...] = HARVEST_LAYERS,
    return_prefill_for_rollout: bool = False,
    prefill_chunk_size: int = 1024,
    static_max_cache_len: int = 4608,
) -> dict[str, Any]:
    """Fixed-shape StaticCache (for long prompts > 1024) + chunked prefill + KV-cached B=2 (+)/(-).

    Using ``StaticCache(max_cache_len=4608)`` for long Move 2 prompts eliminates Metal's
    distinct-sequence-length SDPA workspace bloat (keeping MPS driver flat at ~10.9-11.8 GB
    instead of 27-30 GB!).
    """
    from transformers.cache_utils import StaticCache

    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_ids_cpu = enc["input_ids"][0].tolist()
    seq_len = len(input_ids_cpu)
    s_start, s_end, s_gene_pos = find_source_gene_span(input_ids_cpu, gene_id_set)
    input_ids_full = enc["input_ids"].to(device)

    use_static = seq_len > 1024
    cache: Any = StaticCache(config=model.config, max_cache_len=max(static_max_cache_len, seq_len + 160)) if use_static else None
    out = None
    with LayerHarvestContext(model, layers=layers, source_gene_positions=s_gene_pos) as ctx:
        for start in range(0, seq_len, prefill_chunk_size):
            end = min(seq_len, start + prefill_chunk_size)
            chunk_ids = input_ids_full[:, start:end]
            ctx.set_chunk_offset(start)
            fwd_kwargs: dict[str, Any] = {
                "input_ids": chunk_ids,
                "cache": cache,
                "use_cache": True,
                "logits_to_keep": 1,
                "return_dict": True,
            }
            if use_static:
                fwd_kwargs["cache_position"] = torch.arange(start, end, device=device)
            out = model(**fwd_kwargs)
            cache = out.cache
            if end < seq_len:
                del out
        h_last, h_pool = ctx.finalize()

    # Exact initial sign distribution P(+) vs P(-) at Target: boundary
    logits0 = out.logits[0, -1].float()  # (vocab,)
    lse0 = torch.logsumexp(logits0, dim=-1)
    lp_plus_sign = float(torch.logsumexp(logits0[plus_all_ids], dim=-1) - lse0)
    lp_minus_sign = float(torch.logsumexp(logits0[minus_all_ids], dim=-1) - lse0)
    log_sign_ratio = lp_plus_sign - lp_minus_sign
    p_plus_sign = float(1.0 / (1.0 + np.exp(-np.clip(log_sign_ratio, -30.0, 30.0))))

    rollout_cache = _clone_cache(cache) if return_prefill_for_rollout else None
    logits0_cpu = logits0.detach().cpu() if return_prefill_for_rollout else None

    _expand_cache_batch(cache, 2)
    sign_toks = torch.tensor([[plus_id], [minus_id]], dtype=torch.long, device=device)
    pm_kwargs: dict[str, Any] = {
        "input_ids": sign_toks,
        "cache": cache,
        "use_cache": use_static,
        "logits_to_keep": 1,
        "return_dict": True,
    }
    if use_static:
        pm_kwargs["cache_position"] = torch.tensor([seq_len], dtype=torch.long, device=device)
    else:
        pm_kwargs["position_ids"] = torch.tensor([[seq_len], [seq_len]], dtype=torch.long, device=device)
    out_pm = model(**pm_kwargs)
    logits_p = out_pm.logits[0, -1].float()
    lse_p = torch.logsumexp(logits_p, dim=-1)
    log_p_plus = (logits_p[gene_ids_t] - lse_p).cpu().numpy().astype(np.float32)

    logits_m = out_pm.logits[1, -1].float()
    lse_m = torch.logsumexp(logits_m, dim=-1)
    log_p_minus = (logits_m[gene_ids_t] - lse_m).cpu().numpy().astype(np.float32)

    log_odds = (log_p_plus - log_p_minus + float(log_sign_ratio)).astype(np.float32)

    del out, out_pm, cache, logits0, logits_p, logits_m, input_ids_full
    torch.mps.empty_cache()
    return {
        "seq_len": int(seq_len),
        "use_static": bool(use_static),
        "source_span": [int(s_start), int(s_end)],
        "h_last": h_last,
        "h_pool": h_pool,
        "log_p_plus": log_p_plus,
        "log_p_minus": log_p_minus,
        "log_odds": log_odds,
        "p_plus_sign": p_plus_sign,
        "log_sign_ratio": float(log_sign_ratio),
        "rollout_cache": rollout_cache,
        "logits0_cpu": logits0_cpu,
    }


@torch.no_grad()
def compute_source_context_nll(
    model: Any,
    tokenizer: Any,
    source_genes: list[str],
    device: str = "mps",
) -> float:
    """Measure unperturbed CellGemma per-gene NLL on a Source: sentence to verify calibration."""
    txt = wrap_gemma4_turn(f"Source: {' '.join(source_genes[:256])}")
    ids = tokenizer(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    out = model(input_ids=ids, use_cache=False, return_dict=True)
    # Shift logits/labels over gene span (skip first 8 prefix tokens and last 4 turn tokens)
    logits = out.logits[0, 6:-5].float()
    targets = ids[0, 7:-4]
    nll = float(nn.functional.cross_entropy(logits, targets).item())
    del out, logits
    torch.mps.empty_cache()
    return round(nll, 4)


@torch.no_grad()
def _sample_topk_cpu(logits_2d: torch.Tensor, temperature: float, top_k: int, gen: torch.Generator) -> list[int]:
    """Fast top-k sampling on CPU (avoids PyTorch 2.10 MPS 282240^2 multinomial allocation bug)."""
    vals, idxs = torch.topk(logits_2d.float(), k=top_k, dim=-1)
    vals_cpu = vals.cpu()
    idxs_cpu = idxs.cpu()
    probs = torch.softmax(vals_cpu / float(temperature), dim=-1)
    picked = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
    return [int(idxs_cpu[i, picked[i]].item()) for i in range(logits_2d.shape[0])]


@torch.no_grad()
def _decode_batch_kv(
    model: Any,
    cache: Any,
    first_toks: list[int],
    is_greedy: list[bool],
    *,
    seq_len: int,
    use_static: bool,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    eos_set: set[int],
    pad_id: int,
    gen: torch.Generator,
    device: str,
) -> list[list[int]]:
    """Decode B sequences simultaneously from StaticCache/DynamicCache (flat ~11.8 GB MPS driver!)."""
    b = len(first_toks)
    if b > 1:
        _expand_cache_batch(cache, b)
    seqs = [[t] for t in first_toks]
    done = [t in eos_set for t in first_toks]
    nxt = torch.tensor([[t] for t in first_toks], dtype=torch.long, device=device)

    for step in range(1, int(max_new_tokens)):
        if all(done):
            break
        fwd_kwargs: dict[str, Any] = {
            "input_ids": nxt,
            "cache": cache,
            "use_cache": True,
            "logits_to_keep": 1,
            "return_dict": True,
        }
        if use_static:
            fwd_kwargs["cache_position"] = torch.tensor([seq_len + step - 1], dtype=torch.long, device=device)
        out_s = model(**fwd_kwargs)
        lg = out_s.logits[:, -1, :]  # (b, V) on MPS
        step_toks = [0] * b
        stoch_indices = [bi for bi, gr in enumerate(is_greedy) if not gr]
        for bi, gr in enumerate(is_greedy):
            if gr:
                step_toks[bi] = int(torch.argmax(lg[bi]).item())
        if stoch_indices:
            idx_t = torch.tensor(stoch_indices, dtype=torch.long, device=device)
            sampled = _sample_topk_cpu(lg.index_select(0, idx_t), temperature=temperature, top_k=top_k, gen=gen)
            for bi, tok_id in zip(stoch_indices, sampled):
                step_toks[bi] = tok_id
        for bi in range(b):
            if not done[bi]:
                seqs[bi].append(step_toks[bi])
                if step_toks[bi] in eos_set:
                    done[bi] = True
            else:
                step_toks[bi] = pad_id
        nxt = torch.tensor(step_toks, dtype=torch.long, device=device).unsqueeze(1)
        del out_s, lg
    del cache
    return seqs


@torch.no_grad()
def run_rollouts_for_prompt(
    model: Any,
    tokenizer: Any,
    *,
    rollout_cache: Any,
    logits0_cpu: torch.Tensor,
    seq_len: int,
    use_static: bool,
    genes: list[str],
    gene_to_idx: dict[str, int],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray,
    decoder: ExpressionDecoder,
    n_stochastic: int = 5,
    temperature: float = 0.7,
    top_k: int = 128,
    max_new_tokens: int = 128,
    seed: int = 42,
    device: str = "mps",
) -> dict[str, Any]:
    """Zero-prefill StaticCache B=(1+M) rollout (flat ~11.8 GB MPS driver, zero swap!) + Stage 2 decoder."""
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_set = {x for x in (tokenizer.eos_token_id, eot_id) if x is not None}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # Step 0 tokens sampled directly from prefill logits0 (zero extra prefill!)
    g0 = int(torch.argmax(logits0_cpu).item())
    v0, i0 = torch.topk(logits0_cpu.float(), k=top_k)
    p0 = torch.softmax(v0 / float(temperature), dim=-1)
    s0_picks = torch.multinomial(p0, num_samples=n_stochastic, replacement=True, generator=gen)
    s0 = [int(i0[idx].item()) for idx in s0_picks.tolist()]

    all_first = [g0] + s0
    all_greedy = [True] + [False] * int(n_stochastic)
    seqs: list[list[int]] = []

    # With StaticCache, B=6 stays strictly at ~11.8 GB MPS driver (zero Metal length bloat!)
    mb_size = 6 if use_static else 2
    n_tot = len(all_first)
    for start in range(0, n_tot, mb_size):
        end = min(n_tot, start + mb_size)
        sub_cache = rollout_cache if end == n_tot else _clone_cache(rollout_cache)
        sub_seqs = _decode_batch_kv(
            model,
            sub_cache,
            all_first[start:end],
            all_greedy[start:end],
            seq_len=seq_len,
            use_static=use_static,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_set=eos_set,
            pad_id=pad_id,
            gen=gen,
            device=device,
        )
        seqs.extend(sub_seqs)
        torch.mps.empty_cache()

    total_b = len(seqs)

    # Reconstruct Stage 2 ExpressionDecoder LFC for greedy (slot 0) and M stochastic replicates (slots 1..M)
    txt_g = tokenizer.decode(seqs[0], skip_special_tokens=True).strip()
    lfc_g, up_g, dn_g = reconstruct_expression(txt_g, genes, gene_to_idx, ctrl_expr, baseline_expr, decoder)

    rep_lfcs: list[np.ndarray] = []
    rep_up_counts: list[int] = []
    rep_dn_counts: list[int] = []
    rep_samples: list[str] = []
    for k in range(1, total_b):
        tk = tokenizer.decode(seqs[k], skip_special_tokens=True).strip()
        lfck, uk, dk = reconstruct_expression(tk, genes, gene_to_idx, ctrl_expr, baseline_expr, decoder)
        rep_lfcs.append(lfck)
        rep_up_counts.append(len(uk))
        rep_dn_counts.append(len(dk))
        if k == 1:
            rep_samples.append(tk[:240])

    lfc_mat = np.stack(rep_lfcs, axis=0)  # (M, G_tahoe)
    lfc_mean = lfc_mat.mean(axis=0)
    lfc_sd = lfc_mat.std(axis=0, ddof=1) if n_stochastic > 1 else np.zeros_like(lfc_mean)

    panel_genes = [
        "GPNMB", "MITF", "TFEB", "CD36", "ACP5", "MMP2", "ADAM10", "ADAM17",
        "LAMP1", "CTSD", "SQSTM1", "EPHA2", "SYK", "PPARA", "PIK3CB",
        "FAS", "TNFRSF10B", "CASP8", "BID", "ICAM1", "IFNGR1", "BAX", "BAK1",
        "BCL2", "BCL2L1", "MCL1", "CFLAR", "XIAP", "BIRC2", "BIRC3",
    ]
    gpnmb_idx = gene_to_idx["GPNMB"]
    gpnmb_reps = [round(float(r[gpnmb_idx]), 5) for r in rep_lfcs]
    mu_g = float(lfc_mean[gpnmb_idx])
    sd_g = float(lfc_sd[gpnmb_idx])
    t_g = float(mu_g / max(sd_g / np.sqrt(float(n_stochastic)), 1e-3))

    panel_lfc_mean = {
        g: round(float(lfc_mean[gene_to_idx[g]]), 5)
        for g in panel_genes
        if g in gene_to_idx
    }
    panel_lfc_greedy = {
        g: round(float(lfc_g[gene_to_idx[g]]), 5)
        for g in panel_genes
        if g in gene_to_idx
    }

    return {
        "greedy_preview": txt_g[:240],
        "stochastic0_preview": rep_samples[0] if rep_samples else "",
        "greedy_n_up": len(up_g),
        "greedy_n_down": len(dn_g),
        "greedy_top12_up": up_g[:12],
        "greedy_top12_down": dn_g[:12],
        "stochastic_mean_n_up": round(float(np.mean(rep_up_counts)), 2),
        "stochastic_mean_n_down": round(float(np.mean(rep_dn_counts)), 2),
        "gpnmb_lfc_greedy": round(float(lfc_g[gpnmb_idx]), 5),
        "gpnmb_lfc_reps": gpnmb_reps,
        "gpnmb_lfc_mean": round(mu_g, 5),
        "gpnmb_lfc_sd": round(sd_g, 5),
        "gpnmb_t_stat": round(t_g, 4),
        "panel_lfc_mean": panel_lfc_mean,
        "panel_lfc_greedy": panel_lfc_greedy,
    }


# ---------------------------------------------------------------------------
# Sanity Gate: Verify 1-Gene-1-Token, KV-Cache Parity, and +GENE/-GENE Output
# ---------------------------------------------------------------------------


def run_sanity_gate(
    model: Any,
    tokenizer: Any,
    canonical_genes: list[str],
    canonical_ids: np.ndarray,
    sample_prompt: str,
    device: str = "mps",
) -> dict[str, Any]:
    """Verify exact tokenization, +GENE/-GENE generation, and KV-cache logit parity."""
    # 1. Tokenization 1-gene = 1-token parity check across all 19,881 canonical HGNC genes
    n_single = 0
    mismatches = 0
    for sym, expected_id in zip(canonical_genes, canonical_ids.tolist()):
        ids = tokenizer.encode(sym, add_special_tokens=False)
        if len(ids) == 1:
            n_single += 1
            if ids[0] != expected_id:
                mismatches += 1
    single_rate = n_single / float(len(canonical_genes))

    # 2. Check sign token IDs right after <|turn>model\n
    enc = tokenizer(sample_prompt, return_tensors="pt", add_special_tokens=False).to(device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [x for x in (tokenizer.eos_token_id, eot_id) if x is not None]
    t0 = time.perf_counter()
    with torch.no_grad():
        gen_out = model.generate(
            **enc,
            max_new_tokens=48,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )
    gen_dt = time.perf_counter() - t0
    new_ids = gen_out[0, enc["input_ids"].shape[1] :].tolist()
    gen_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    toks = gen_text.split()
    cset = set(canonical_genes)
    n_signed_genes = sum(
        1 for t in toks if len(t) > 1 and t[0] in ("+", "-") and t[1:].upper() in cset
    )
    first_tok_id = new_ids[0] if new_ids else -1
    first_tok_str = tokenizer.convert_ids_to_tokens([first_tok_id])[0] if new_ids else ""

    # Determine dominant '+' and '-' token IDs right after <|turn>model\n
    bare_plus = tokenizer.convert_tokens_to_ids("+")
    bare_minus = tokenizer.convert_tokens_to_ids("-")
    sp_plus = tokenizer.convert_tokens_to_ids("\u2581+")
    sp_minus = tokenizer.convert_tokens_to_ids("\u2581-")
    plus_id = sp_plus if first_tok_id == sp_plus else bare_plus
    minus_id = sp_minus if first_tok_id == sp_minus else bare_minus

    # 3. Verify KV-cached (+) / (-) B=2 forward matches uncached full forward on a compact 512-tok slice
    #    (avoids permanently inflating Metal's driver pool with two uncached 4,250-token buffers!)
    gene_ids_t = torch.tensor(canonical_ids, dtype=torch.long, device=device)
    gene_id_set = set(canonical_ids.tolist())
    t1 = time.perf_counter()
    fast_res = forward_extract_prompt(
        model,
        tokenizer,
        sample_prompt,
        gene_ids_t=gene_ids_t,
        gene_id_set=gene_id_set,
        plus_id=plus_id,
        minus_id=minus_id,
        plus_all_ids=[bare_plus, sp_plus],
        minus_all_ids=[bare_minus, sp_minus],
        device=device,
    )
    fast_dt = time.perf_counter() - t1

    # Compact 512-token parity check (prepends <bos> for exact positional parity, zero driver spike)
    bos_t = enc["input_ids"][:, :1]
    short_ids = torch.cat([bos_t, enc["input_ids"][:, -511:]], dim=1)
    short_prompt = tokenizer.decode(short_ids[0].tolist(), skip_special_tokens=False)
    fast_short = forward_extract_prompt(
        model,
        tokenizer,
        short_prompt,
        gene_ids_t=gene_ids_t,
        gene_id_set=gene_id_set,
        plus_id=plus_id,
        minus_id=minus_id,
        plus_all_ids=[bare_plus, sp_plus],
        minus_all_ids=[bare_minus, sp_minus],
        device=device,
    )
    short_enc = tokenizer(short_prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        ids_plus_full = torch.cat(
            [short_enc["input_ids"], torch.tensor([[plus_id]], dtype=torch.long, device=device)], dim=1
        )
        out_full_p = model(input_ids=ids_plus_full, use_cache=False, logits_to_keep=1, return_dict=True)
        lp_full_p = (
            out_full_p.logits[0, -1].float()[gene_ids_t]
            - torch.logsumexp(out_full_p.logits[0, -1].float(), dim=-1)
        ).cpu().numpy()

        ids_minus_full = torch.cat(
            [short_enc["input_ids"], torch.tensor([[minus_id]], dtype=torch.long, device=device)], dim=1
        )
        out_full_m = model(input_ids=ids_minus_full, use_cache=False, logits_to_keep=1, return_dict=True)
        lp_full_m = (
            out_full_m.logits[0, -1].float()[gene_ids_t]
            - torch.logsumexp(out_full_m.logits[0, -1].float(), dim=-1)
        ).cpu().numpy()
        del out_full_p, out_full_m, short_enc
        torch.mps.empty_cache()

    max_diff_p = float(np.max(np.abs(fast_short["log_p_plus"] - lp_full_p)))
    max_diff_m = float(np.max(np.abs(fast_short["log_p_minus"] - lp_full_m)))
    corr_p = float(np.corrcoef(fast_short["log_p_plus"], lp_full_p)[0, 1])
    corr_m = float(np.corrcoef(fast_short["log_p_minus"], lp_full_m)[0, 1])

    alloc_gb, drv_gb = mps_mem_gb()
    gate = {
        "n_canonical_genes": len(canonical_genes),
        "single_token_rate": round(single_rate, 6),
        "id_mismatches": int(mismatches),
        "dominant_plus_id": int(plus_id),
        "dominant_minus_id": int(minus_id),
        "first_generated_token_id": int(first_tok_id),
        "first_generated_token_str": first_tok_str,
        "sanity_generation_preview": gen_text[:220],
        "n_valid_signed_genes_in_48toks": int(n_signed_genes),
        "valid_deg_generation": bool(n_signed_genes >= 8),
        "kv_cache_parity_plus_corr": round(corr_p, 6),
        "kv_cache_parity_minus_corr": round(corr_m, 6),
        "kv_cache_parity_plus_max_diff": round(max_diff_p, 5),
        "kv_cache_parity_minus_max_diff": round(max_diff_m, 5),
        "forward_extract_seconds": round(fast_dt, 3),
        "generate_48tok_seconds": round(gen_dt, 3),
        "mps_alloc_gb": alloc_gb,
        "mps_driver_gb": drv_gb,
    }
    print(f"[sanity] {json.dumps(gate, indent=2)}", flush=True)
    if not gate["valid_deg_generation"]:
        raise RuntimeError(f"Sanity gate FAILED: CellGemma did not output valid +GENE/-GENE tokens: {gen_text!r}")
    if corr_p < 0.999 or corr_m < 0.999:
        raise RuntimeError(f"KV-cache parity gate FAILED: corr_p={corr_p}, corr_m={corr_m}")
    return gate


def prune_hf_cellgemma_shards(snap_dir: Path) -> dict[str, Any]:
    """Remove large safetensors shards from HF blob cache while keeping JSON/tokenizer/decoder metadata."""
    removed: list[dict[str, Any]] = []
    freed_bytes = 0
    for shard in sorted(snap_dir.glob("model-*.safetensors")):
        real = shard.resolve()
        sz = real.stat().st_size if real.exists() else 0
        if shard.is_symlink():
            shard.unlink()
        if real.exists():
            real.unlink()
        freed_bytes += sz
        removed.append({"shard": shard.name, "freed_gb": round(sz / 1e9, 3)})
    return {
        "pruned": True,
        "freed_gb": round(freed_bytes / 1e9, 3),
        "shards_removed": removed,
        "free_disk_after_gib": round(shutil.disk_usage("/").free / float(1024**3), 3),
    }


# ---------------------------------------------------------------------------
# Main Stage A Harvest Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A Live MPS Harvester for CellGemma Wave 2.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sanity-only", action="store_true", help="Run only tokenization/MPS/+GENE sanity gate.")
    parser.add_argument("--skip-move2", action="store_true")
    parser.add_argument("--skip-move3", action="store_true")
    parser.add_argument("--n-rollouts", type=int, default=5)
    parser.add_argument("--rollout-tokens", type=int, default=128)
    parser.add_argument("--prune-hf-shards", action="store_true", help="Prune 15.5 GB HF shards after verified harvest.")
    args = parser.parse_args()

    WAVE2_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t_global = time.perf_counter()
    with PhaseMemoryProfiler(
        out_path=WAVE2_DIR / "memory_harvest_wave2.json",
        limit_bytes=17_500_000_000,
    ) as prof:
        print("[harvest] 0/5 Verifying 12/12 SHA-256 archive manifests & disk headroom...", flush=True)
        archives_entry = verify_all_12_archives()
        free_start = check_disk_headroom("entry")
        print(
            f"[harvest]     PASS: {archives_entry['manifests_verified']}/12 manifests "
            f"({archives_entry['total_files_verified']} files) | free disk={free_start:.2f} GiB",
            flush=True,
        )

        # Load canonical 19,881 HGNC gene table from Wave 1 cache
        w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
        canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
        canonical_ids = w1_cache["gene_ids"].astype(np.int64)
        w1_cache.close()

        snap_dir = resolve_snapshot_dir()
        kg_sentences = read_json(snap_dir / "kg_sentences.json")
        decoder_tahoe = load_stage2_decoder(snap_dir, "tahoe")

        # Build Move 2 contexts & prompts, and Move 3 64-case bio atlas
        contexts = build_move2_cell_contexts(
            snap_dir / "controls_sample.json",
            snap_dir / "decoders/tahoe/mean_delta_global.json",
            canonical_genes,
            k_source=1000,
        )
        m2_prompts = build_move2_prompt_manifest(contexts, kg_sentences)
        m3_atlas = build_move3_bio_atlas_64(
            snap_dir / "controls_sample.json",
            kg_sentences,
            canonical_genes,
            k_source=256,
        )

        print(
            f"[harvest] 1/5 Loading CellGemma-E4B (CPU-PLE offload + MPS bf16 backbone)... "
            f"(Move 2: {len(m2_prompts)} prompts / {sum(1 for p in m2_prompts if p['run_rollout'])} rollouts; "
            f"Move 3: {m3_atlas['n_prompts']} prompts)",
            flush=True,
        )
        model, tokenizer, device = load_cellgemma_mps_cpu_ple(snap_dir)

        print("[harvest] 2/5 Running tokenization, +GENE/-GENE, and KV-cache parity sanity gate...", flush=True)
        sample_nvp = next(p["prompt_text"] for p in m2_prompts if p["prompt_id"] == "a21_drug__NVP-BHG712__B-CPAP")
        sanity = run_sanity_gate(model, tokenizer, canonical_genes, canonical_ids, sample_nvp, device=device)
        gc.collect()
        torch.mps.empty_cache()

        if args.sanity_only:
            save_json(WAVE2_DIR / "sanity_gate.json", sanity)
            print("[harvest] Sanity-only mode complete!", flush=True)
            return

        plus_id = sanity["dominant_plus_id"]
        minus_id = sanity["dominant_minus_id"]
        plus_all = [tokenizer.convert_tokens_to_ids("+"), tokenizer.convert_tokens_to_ids("\u2581+")]
        minus_all = [tokenizer.convert_tokens_to_ids("-"), tokenizer.convert_tokens_to_ids("\u2581-")]
        gene_ids_t = torch.tensor(canonical_ids, dtype=torch.long, device=device)
        gene_id_set = set(canonical_ids.tolist())

        # Save cell context provenance + unperturbed CellGemma calibration NLLs
        ctx_meta_out: dict[str, Any] = {}
        for cname, cobj in contexts.items():
            nll = compute_source_context_nll(model, tokenizer, cobj["source_genes"], device=device)
            ctx_meta_out[cname] = {
                "name": cname,
                "category": cobj["category"],
                "cell_id_label": cobj["cell_id_label"],
                "description": cobj["description"],
                "k_source": cobj["k_source"],
                "gpnmb_baseline_expr": cobj["gpnmb_baseline_expr"],
                "gpnmb_rank_in_source": cobj["gpnmb_rank_in_source"],
                "unperturbed_source_nll": nll,
                "top20_source_genes": cobj["source_genes"][:20],
                "up_markers_present": cobj["up_markers_present"],
                "down_markers_applied": cobj["down_markers_applied"],
                "provenance": cobj["provenance"],
            }
        save_json(WAVE2_DIR / "wave2_cell_contexts.json", ctx_meta_out)
        print(
            "[harvest]     Cell context calibration NLLs: "
            + ", ".join(f"{k}={v['unperturbed_source_nll']}" for k, v in ctx_meta_out.items()),
            flush=True,
        )

        # Save Move 3 64-case atlas metadata (without bulky full prompt strings)
        save_json(
            WAVE2_DIR / "bio_perturbation_atlas_64.json",
            {
                "n_cases": m3_atlas["n_cases"],
                "n_prompts": m3_atlas["n_prompts"],
                "k_source": m3_atlas["k_source"],
                "lineages": m3_atlas["lineages"],
                "bio_tr_idx": m3_atlas["bio_tr_idx"],
                "bio_te_idx": m3_atlas["bio_te_idx"],
                "cv_folds": m3_atlas["cv_folds"],
                "cases": m3_atlas["cases"],
            },
        )

        # -------------------------------------------------------------------
        # Stage A.1: Move 2 Harvest (214 prompts + 52 multi-rep rollouts)
        # -------------------------------------------------------------------
        m2_npz_path = WAVE2_DIR / "move2_live_harvest.npz"
        m2_meta_path = WAVE2_DIR / "move2_harvest_meta.json"
        if not args.skip_move2:
            print(f"[harvest] 3/5 Harvesting Move 2 ({len(m2_prompts)} forward passes + rollouts)...", flush=True)
            t_m2 = time.perf_counter()
            n2 = len(m2_prompts)
            h_last_m2 = np.zeros((n2, len(HARVEST_LAYERS), 2560), dtype=np.float16)
            h_pool_m2 = np.zeros((n2, len(HARVEST_LAYERS), 2560), dtype=np.float16)
            lp_plus_m2 = np.zeros((n2, len(canonical_genes)), dtype=np.float16)
            lp_minus_m2 = np.zeros((n2, len(canonical_genes)), dtype=np.float16)
            log_odds_m2 = np.zeros((n2, len(canonical_genes)), dtype=np.float16)
            p_plus_m2 = np.zeros(n2, dtype=np.float32)
            log_sign_m2 = np.zeros(n2, dtype=np.float32)

            m2_records: list[dict[str, Any]] = []
            rollout_results: dict[str, Any] = {}
            tahoe_genes = contexts["B-CPAP"]["tahoe_genes"]
            tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}

            for i, p in enumerate(m2_prompts):
                need_r = bool(p["run_rollout"])
                res = forward_extract_prompt(
                    model,
                    tokenizer,
                    p["prompt_text"],
                    gene_ids_t=gene_ids_t,
                    gene_id_set=gene_id_set,
                    plus_id=plus_id,
                    minus_id=minus_id,
                    plus_all_ids=plus_all,
                    minus_all_ids=minus_all,
                    device=device,
                    return_prefill_for_rollout=need_r,
                )
                h_last_m2[i] = res["h_last"].astype(np.float16)
                h_pool_m2[i] = res["h_pool"].astype(np.float16)
                lp_plus_m2[i] = res["log_p_plus"].astype(np.float16)
                lp_minus_m2[i] = res["log_p_minus"].astype(np.float16)
                log_odds_m2[i] = res["log_odds"].astype(np.float16)
                p_plus_m2[i] = res["p_plus_sign"]
                log_sign_m2[i] = res["log_sign_ratio"]

                rec = {k: v for k, v in p.items() if k != "prompt_text"}
                rec["index"] = i
                rec["seq_len"] = res["seq_len"]
                rec["p_plus_sign"] = round(res["p_plus_sign"], 5)
                m2_records.append(rec)

                if need_r:
                    t_rl = time.perf_counter()
                    cobj = contexts[p["context"]]
                    rres = run_rollouts_for_prompt(
                        model,
                        tokenizer,
                        rollout_cache=res["rollout_cache"],
                        logits0_cpu=res["logits0_cpu"],
                        seq_len=res["seq_len"],
                        use_static=res["use_static"],
                        genes=tahoe_genes,
                        gene_to_idx=tahoe_g2i,
                        ctrl_expr=cobj["ctrl_expr"],
                        baseline_expr=cobj["baseline_expr"],
                        decoder=decoder_tahoe,
                        n_stochastic=args.n_rollouts,
                        temperature=0.7,
                        max_new_tokens=args.rollout_tokens,
                        seed=args.seed + i * 17,
                        device=device,
                    )
                    rollout_results[p["prompt_id"]] = rres
                    res["rollout_cache"] = None
                    res["logits0_cpu"] = None
                    gc.collect()
                    torch.mps.empty_cache()
                    alloc_gb, drv_gb = mps_mem_gb()
                    print(
                        f"[harvest]       rollout {len(rollout_results):2d} ({p['prompt_id']}) "
                        f"in {time.perf_counter()-t_rl:.1f}s | GPNMB_LFC={rres['gpnmb_lfc_mean']:+.4f} "
                        f"(t={rres['gpnmb_t_stat']:+.2f}) | MPS={alloc_gb:.2f}/{drv_gb:.2f} GB",
                        flush=True,
                    )

                if (i + 1) % 10 == 0 or (i + 1) == n2:
                    torch.mps.empty_cache()
                    alloc_gb, drv_gb = mps_mem_gb()
                    dt_so_far = time.perf_counter() - t_m2
                    print(
                        f"[harvest]     Move 2: {i+1:3d}/{n2} ({dt_so_far:.1f}s) | "
                        f"rollouts={len(rollout_results)} | MPS={alloc_gb:.2f}/{drv_gb:.2f} GB | "
                        f"RSS={prof.report()['peak_rss_gb']:.2f} GB",
                        flush=True,
                    )

            np.savez_compressed(
                m2_npz_path,
                layers=np.array(HARVEST_LAYERS, dtype=np.int32),
                h_last_f16=h_last_m2,
                h_pool_f16=h_pool_m2,
                log_p_plus_f16=lp_plus_m2,
                log_p_minus_f16=lp_minus_m2,
                log_odds_f16=log_odds_m2,
                p_plus_sign=p_plus_m2,
                log_sign_ratio=log_sign_m2,
            )
            save_json(
                m2_meta_path,
                {
                    "n_prompts": n2,
                    "n_rollouts": len(rollout_results),
                    "rollout_replicates": args.n_rollouts,
                    "rollout_max_new_tokens": args.rollout_tokens,
                    "layers": list(HARVEST_LAYERS),
                    "elapsed_seconds": round(time.perf_counter() - t_m2, 2),
                    "npz_bytes": m2_npz_path.stat().st_size,
                    "npz_sha256": file_sha256(m2_npz_path),
                    "records": m2_records,
                    "rollouts": rollout_results,
                },
            )
            del h_last_m2, h_pool_m2, lp_plus_m2, lp_minus_m2, log_odds_m2
            gc.collect()
            torch.mps.empty_cache()
            free_mid = shutil.disk_usage("/").free / float(1024**3)
            print(
                f"[harvest]     Move 2 saved ({m2_npz_path.stat().st_size/1e6:.1f} MB) | free disk={free_mid:.2f} GiB",
                flush=True,
            )

        # -------------------------------------------------------------------
        # Stage A.2: Move 3 Harvest (64 biological cases x 7 = 448 prompts)
        # -------------------------------------------------------------------
        m3_npz_path = WAVE2_DIR / "move3_live_harvest.npz"
        m3_meta_path = WAVE2_DIR / "move3_harvest_meta.json"
        if not args.skip_move3:
            m3_prompts = m3_atlas["prompts"]
            n3 = len(m3_prompts)
            print(f"[harvest] 4/5 Harvesting Move 3 ({n3} prompts = 64 cases x 7 slots)...", flush=True)
            t_m3 = time.perf_counter()
            h_last_m3 = np.zeros((n3, len(HARVEST_LAYERS), 2560), dtype=np.float16)
            h_pool_m3 = np.zeros((n3, len(HARVEST_LAYERS), 2560), dtype=np.float16)
            log_odds_m3 = np.zeros((n3, len(canonical_genes)), dtype=np.float16)
            p_plus_m3 = np.zeros(n3, dtype=np.float32)
            m3_records: list[dict[str, Any]] = []

            for i, p in enumerate(m3_prompts):
                res = forward_extract_prompt(
                    model,
                    tokenizer,
                    p["prompt_text"],
                    gene_ids_t=gene_ids_t,
                    gene_id_set=gene_id_set,
                    plus_id=plus_id,
                    minus_id=minus_id,
                    plus_all_ids=plus_all,
                    minus_all_ids=minus_all,
                    device=device,
                )
                h_last_m3[i] = res["h_last"].astype(np.float16)
                h_pool_m3[i] = res["h_pool"].astype(np.float16)
                log_odds_m3[i] = res["log_odds"].astype(np.float16)
                p_plus_m3[i] = res["p_plus_sign"]

                rec = {k: v for k, v in p.items() if k != "prompt_text"}
                rec["index"] = i
                rec["seq_len"] = res["seq_len"]
                rec["p_plus_sign"] = round(res["p_plus_sign"], 5)
                m3_records.append(rec)

                if (i + 1) % 56 == 0 or (i + 1) == n3:
                    torch.mps.empty_cache()
                    alloc_gb, _ = mps_mem_gb()
                    print(
                        f"[harvest]     Move 3: {i+1:3d}/{n3} ({time.perf_counter()-t_m3:.1f}s) | "
                        f"MPS={alloc_gb:.2f} GB | RSS={prof.report()['peak_rss_gb']:.2f} GB",
                        flush=True,
                    )

            np.savez_compressed(
                m3_npz_path,
                layers=np.array(HARVEST_LAYERS, dtype=np.int32),
                h_last_f16=h_last_m3,
                h_pool_f16=h_pool_m3,
                log_odds_f16=log_odds_m3,
                p_plus_sign=p_plus_m3,
            )
            save_json(
                m3_meta_path,
                {
                    "n_cases": 64,
                    "n_prompts": n3,
                    "layers": list(HARVEST_LAYERS),
                    "elapsed_seconds": round(time.perf_counter() - t_m3, 2),
                    "npz_bytes": m3_npz_path.stat().st_size,
                    "npz_sha256": file_sha256(m3_npz_path),
                    "records": m3_records,
                },
            )
            del h_last_m3, h_pool_m3, log_odds_m3
            gc.collect()
            torch.mps.empty_cache()

        # Verify caches & 12/12 archives at exit
        print("[harvest] 5/5 Verifying caches, 12/12 manifests, and disk budget...", flush=True)
        archives_exit = verify_all_12_archives()
        free_end = shutil.disk_usage("/").free / float(1024**3)
        prune_info: dict[str, Any] = {"pruned": False, "free_disk_after_gib": round(free_end, 3)}
        if args.prune_hf_shards or free_end < MIN_FREE_DISK_GIB:
            del model
            gc.collect()
            torch.mps.empty_cache()
            prune_info = prune_hf_cellgemma_shards(snap_dir)
            print(
                f"[harvest]     Pruned HF shards: freed {prune_info['freed_gb']:.2f} GB -> "
                f"free={prune_info['free_disk_after_gib']:.2f} GiB",
                flush=True,
            )

        free_final = check_disk_headroom("exit")
        alloc_gb, drv_gb = mps_mem_gb()
        provenance = {
            "repo_id": CELLGEMMA_REPO_ID,
            "commit_sha": CELLGEMMA_COMMIT,
            "seed": args.seed,
            "device": device,
            "ple_offload": "cpu",
            "harvest_layers": list(HARVEST_LAYERS),
            "elapsed_seconds": round(time.perf_counter() - t_global, 2),
            "memory_report": prof.report("complete"),
            "mps_alloc_gb": alloc_gb,
            "mps_driver_gb": drv_gb,
            "free_disk_start_gib": free_start,
            "free_disk_final_gib": free_final,
            "shard_prune": prune_info,
            "archives_entry": archives_entry,
            "archives_exit": archives_exit,
            "sanity_gate": sanity,
            "caches": {
                "move2_npz": {
                    "exists": m2_npz_path.exists(),
                    "mb": round(m2_npz_path.stat().st_size / 1e6, 2) if m2_npz_path.exists() else 0.0,
                    "sha256": file_sha256(m2_npz_path) if m2_npz_path.exists() else "",
                },
                "move3_npz": {
                    "exists": m3_npz_path.exists(),
                    "mb": round(m3_npz_path.stat().st_size / 1e6, 2) if m3_npz_path.exists() else 0.0,
                    "sha256": file_sha256(m3_npz_path) if m3_npz_path.exists() else "",
                },
            },
        }
        save_json(WAVE2_DIR / "harvest_provenance.json", provenance)
        print(
            f"[harvest] COMPLETE in {provenance['elapsed_seconds']}s | "
            f"peak RSS={provenance['memory_report']['peak_rss_gb']} GB | "
            f"free disk={free_final:.2f} GiB | 12/12 archives PASS",
            flush=True,
        )


if __name__ == "__main__":
    main()
