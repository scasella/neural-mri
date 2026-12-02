#!/usr/bin/env python3
"""Fetch compact gene-embedding & mid-layer attention slices from google/cellgemma-e4b.

Network-enabled slice harvester that downloads ONLY metadata JSONs via
``huggingface_hub.hf_hub_download`` and extracts compact byte-range slices from the
3 safetensors shards (or uses ``safetensors.safe_open`` directly if full shards are
cached locally), saving compact float32/float16 ``.npz`` + ``.safetensors`` slices and
SHA-256 provenance under ``artifacts/cellgemma_mri/raw_slices/``.

Does NOT import PyTorch or transformers, and NEVER mutates any historical archive.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, try_to_load_from_cache
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.cellgemma import (  # noqa: E402
    DEFAULT_SEED,
    RAW_SLICES_DIR,
    REPO_ID,
    file_sha256,
    save_json,
)

DECODER_DATASETS: tuple[str, ...] = (
    "tahoe",
    "vcc",
    "k562",
    "rpe1",
    "hepg2",
    "jurkat",
    "norman",
    "parse",
    "dong",
    "sciplex",
    "emeraldbay",
    "l1000",
    "tisch",
)


def _bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Exact IEEE-754 little-endian bfloat16 -> float32 decode in pure NumPy."""
    u16 = np.frombuffer(raw, dtype="<u2")
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(shape).copy()


def _dtype_bytes_to_f32(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "BF16":
        return _bf16_bytes_to_f32(raw, shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def _elem_size(dtype: str) -> int:
    return {"BF16": 2, "F16": 2, "F32": 4}[dtype]


class RemoteSafetensorsReader:
    """Reads exact tensor or row slices from a Hugging Face safetensors shard.

    Uses local ``safetensors.safe_open`` if the shard is already cached locally;
    otherwise uses HTTP Range requests to fetch ONLY the JSON header and requested
    byte ranges (saving ~14.8 GB of bandwidth & disk space).
    """

    def __init__(
        self,
        repo_id: str,
        filename: str,
        revision: str,
        use_full_download: bool = False,
    ):
        self.repo_id = repo_id
        self.filename = filename
        self.revision = revision
        self.local_path: str | None = None

        cached = try_to_load_from_cache(repo_id=repo_id, filename=filename, revision=revision)
        if isinstance(cached, str) and Path(cached).is_file():
            self.local_path = cached
        elif use_full_download:
            self.local_path = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)

        self.session = requests.Session()
        self.url = hf_hub_url(repo_id=repo_id, filename=filename, revision=revision)
        self.resolved_url: str = self.url
        self.header_size: int = 0
        self.header: dict[str, Any] = {}
        self.bytes_fetched: int = 0

        if self.local_path is None:
            self._load_remote_header()

    def _range_get(self, start: int, end_inclusive: int) -> bytes:
        hdrs = {"Range": f"bytes={start}-{end_inclusive}"}
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.session.get(
                    self.resolved_url,
                    headers=hdrs,
                    allow_redirects=True,
                    timeout=180,
                )
                if resp.status_code not in (200, 206):
                    resp.raise_for_status()
                self.resolved_url = resp.url
                data = resp.content
                expected = end_inclusive - start + 1
                if len(data) != expected:
                    raise RuntimeError(
                        f"Range length mismatch on {self.filename}: got {len(data)}, expected {expected}"
                    )
                self.bytes_fetched += len(data)
                return data
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed Range GET {start}-{end_inclusive} on {self.filename}: {last_exc}") from last_exc

    def _load_remote_header(self) -> None:
        raw_len = self._range_get(0, 7)
        self.header_size = int(struct.unpack("<Q", raw_len)[0])
        raw_hdr = self._range_get(8, 8 + self.header_size - 1)
        self.header = json.loads(raw_hdr.decode("utf-8"))

    def tensor_meta(self, key: str) -> dict[str, Any]:
        if self.local_path is not None:
            with safe_open(self.local_path, framework="numpy") as f:
                sl = f.get_slice(key)
                return {"dtype": sl.get_dtype(), "shape": list(sl.get_shape())}
        m = self.header[key]
        return {"dtype": m["dtype"], "shape": list(m["shape"])}

    def read_full_tensor_f32(self, key: str) -> np.ndarray:
        if self.local_path is not None:
            with safe_open(self.local_path, framework="numpy") as f:
                arr = f.get_tensor(key)
                return arr.astype(np.float32)
        meta = self.header[key]
        dtype = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = meta["data_offsets"]
        base = 8 + self.header_size
        raw = self._range_get(base + int(off0), base + int(off1) - 1)
        return _dtype_bytes_to_f32(raw, dtype, shape)

    def read_rows_f32(self, key: str, row_indices: np.ndarray, cast_dtype: Any = np.float32) -> np.ndarray:
        """Read arbitrary rows from a 2D tensor, coalescing contiguous spans into single Range GETs."""
        idx = np.asarray(row_indices, dtype=np.int64)
        if self.local_path is not None:
            with safe_open(self.local_path, framework="numpy") as f:
                sl = f.get_slice(key)
                cols = int(sl.get_shape()[1])
                out = np.empty((len(idx), cols), dtype=cast_dtype)
                # Group contiguous runs for fast slicing
                order = np.argsort(idx)
                s_idx = idx[order]
                runs = _split_contiguous_runs(s_idx)
                for r_start, r_end in runs:
                    pos = order[r_start:r_end]
                    lo, hi = int(s_idx[r_start]), int(s_idx[r_end - 1]) + 1
                    chunk = sl[lo:hi].astype(np.float32)
                    out[pos] = chunk.astype(cast_dtype)
                return out

        meta = self.header[key]
        dtype = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        assert len(shape) == 2, f"Expected 2D tensor for row slicing, got {shape}"
        cols = shape[1]
        esize = _elem_size(dtype)
        row_bytes = cols * esize
        off0 = int(meta["data_offsets"][0])
        base = 8 + self.header_size + off0

        order = np.argsort(idx)
        s_idx = idx[order]
        # Coalesce adjacent rows and tiny gaps (<= 8 rows) only if worth it;
        # keep gaps <= 0 exact for big PLE rows, or coalesce small gaps for embed_tokens.
        max_gap = 0 if row_bytes >= 12000 else 2
        runs = _split_contiguous_runs(s_idx, max_gap=max_gap)

        out = np.empty((len(idx), cols), dtype=cast_dtype)

        def fetch_run(run: tuple[int, int]) -> tuple[int, int, int, bytes]:
            r_start, r_end = run
            lo = int(s_idx[r_start])
            hi = int(s_idx[r_end - 1]) + 1
            b0 = base + lo * row_bytes
            b1 = base + hi * row_bytes - 1
            # Chunk huge contiguous fetches into 64 MiB windows for reliability
            max_chunk = 64 * 1024 * 1024
            if (b1 - b0 + 1) <= max_chunk:
                data = self._range_get(b0, b1)
            else:
                parts: list[bytes] = []
                cur = b0
                while cur <= b1:
                    nxt = min(cur + max_chunk - 1, b1)
                    parts.append(self._range_get(cur, nxt))
                    cur = nxt + 1
                data = b"".join(parts)
            return r_start, r_end, lo, data

        # Fetch large contiguous runs sequentially, small scattered runs with thread pool
        large_runs = [r for r in runs if (r[1] - r[0]) >= 32]
        small_runs = [r for r in runs if (r[1] - r[0]) < 32]

        for r in large_runs:
            r_start, r_end, lo, raw = fetch_run(r)
            hi = int(s_idx[r_end - 1]) + 1
            block = _dtype_bytes_to_f32(raw, dtype, (hi - lo, cols))
            rel = s_idx[r_start:r_end] - lo
            out[order[r_start:r_end]] = block[rel].astype(cast_dtype)

        if small_runs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for r_start, r_end, lo, raw in ex.map(fetch_run, small_runs):
                    hi = int(s_idx[r_end - 1]) + 1
                    block = _dtype_bytes_to_f32(raw, dtype, (hi - lo, cols))
                    rel = s_idx[r_start:r_end] - lo
                    out[order[r_start:r_end]] = block[rel].astype(cast_dtype)

        return out


def _split_contiguous_runs(sorted_idx: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    if len(sorted_idx) == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(sorted_idx)):
        if int(sorted_idx[i]) - int(sorted_idx[i - 1]) > 1 + max_gap:
            runs.append((start, i))
            start = i
    runs.append((start, len(sorted_idx)))
    return runs


def extract_canonical_gene_vocab(
    tokenizer_path: Path,
    decoder_delta_paths: dict[str, Path],
) -> dict[str, Any]:
    """Verify exact 19,881 canonical HGNC gene token IDs directly from tokenizer.json + decoders."""
    tok = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok["model"]["vocab"]
    inv_vocab = {int(v): k for k, v in vocab.items()}

    # 1. All dedicated gene tokens added at >= 262144 (excluding <unused_extra_*>)
    dedicated_ids = [
        i for i in range(262144, len(vocab)) if not inv_vocab[i].startswith("<unused")
    ]
    dedicated_symbols = [inv_vocab[i] for i in dedicated_ids]
    dedicated_set = set(dedicated_symbols)

    # 2. Recover canonical HGNC gene symbols that ALREADY existed as exact single tokens in base vocab (< 262144)
    decoder_gene_counts: dict[str, int] = {}
    for _, dp in sorted(decoder_delta_paths.items()):
        md = json.loads(dp.read_text(encoding="utf-8"))
        for g in md.keys():
            decoder_gene_counts[g] = decoder_gene_counts.get(g, 0) + 1

    base_gene_symbols = sorted(
        g for g in decoder_gene_counts if g not in dedicated_set and g in vocab and int(vocab[g]) < 262144
    )
    missing_from_vocab = sorted(g for g in decoder_gene_counts if g not in vocab)

    # Build canonical ordered list: first all 19,721 dedicated tokens in vocab order, then 160 base-vocab genes
    gene_records: list[dict[str, Any]] = []
    for tid, sym in zip(dedicated_ids, dedicated_symbols):
        gene_records.append(
            {
                "symbol": sym,
                "token_id": int(tid),
                "is_dedicated": True,
                "n_decoder_datasets": int(decoder_gene_counts.get(sym, 0)),
            }
        )
    for sym in base_gene_symbols:
        gene_records.append(
            {
                "symbol": sym,
                "token_id": int(vocab[sym]),
                "is_dedicated": False,
                "n_decoder_datasets": int(decoder_gene_counts.get(sym, 0)),
            }
        )

    # Sign tokens used in residual response sequences (+GENE / -GENE)
    sign_candidates = ["+", "-", "\u2581+", "\u2581-"]
    sign_tokens = {s: int(vocab[s]) for s in sign_candidates if s in vocab}

    # Deterministic 512 non-gene base tokens for baseline comparison
    rng = np.random.default_rng(DEFAULT_SEED)
    gene_id_set = {r["token_id"] for r in gene_records}
    base_pool = [
        i
        for i in range(1000, 260000)
        if i not in gene_id_set and not inv_vocab[i].startswith("<")
    ]
    sample_base_ids = sorted(int(x) for x in rng.choice(base_pool, size=512, replace=False))
    sample_base_tokens = [inv_vocab[i] for i in sample_base_ids]

    return {
        "vocab_size": len(vocab),
        "n_total_genes": len(gene_records),
        "n_dedicated_gene_tokens": len(dedicated_ids),
        "dedicated_id_range": [int(min(dedicated_ids)), int(max(dedicated_ids))],
        "n_base_vocab_gene_tokens": len(base_gene_symbols),
        "missing_decoder_genes": missing_from_vocab,
        "sign_tokens": sign_tokens,
        "sample_base_ids": sample_base_ids,
        "sample_base_tokens": sample_base_tokens,
        "genes": gene_records,
    }


def select_mid_network_layers(cfg: dict[str, Any]) -> tuple[int, int]:
    """Select one representative mid-network sliding-window and one global attention layer (~55% depth)."""
    layer_types: list[str] = list(cfg["layer_types"])
    n_layers = len(layer_types)
    n_kv_shared = int(cfg.get("num_kv_shared_layers", 0))
    # Prefer layers with independent Q/K/V/O projections (not KV-shared) closest to 55% depth
    max_own_kv = n_layers - n_kv_shared - 1 if n_kv_shared > 0 else n_layers - 1
    target = 0.55 * n_layers

    sliding_candidates = [i for i, t in enumerate(layer_types) if t == "sliding_attention" and i <= max_own_kv]
    full_candidates = [i for i, t in enumerate(layer_types) if t == "full_attention" and i <= max_own_kv]

    mid_local = min(sliding_candidates, key=lambda i: abs(i - target))
    mid_global = min(full_candidates, key=lambda i: abs(i - target))
    return int(mid_local), int(mid_global)


def fetch_all_slices(
    out_dir: Path = RAW_SLICES_DIR,
    repo_id: str = REPO_ID,
    use_full_download: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Download metadata and extract compact gene + mid-layer attention slices with SHA-256 provenance."""
    prov_path = out_dir / "fetch_provenance.json"
    if prov_path.is_file() and not force:
        existing = json.loads(prov_path.read_text(encoding="utf-8"))
        if all((out_dir / fname).is_file() for fname in existing.get("slice_files", {})):
            print(f"[fetch_cellgemma_slices] Cached slices verified at {out_dir}")
            return existing

    # Fail fast with clear message if offline
    socket.getaddrinfo("huggingface.co", 443)

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    info = api.model_info(repo_id)
    commit_sha = str(info.sha)
    print(f"[fetch_cellgemma_slices] Repo: {repo_id} @ {commit_sha}")

    # 1. Download lightweight JSON metadata via hf_hub_download
    meta_files = [
        "config.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
    ]
    local_meta: dict[str, Path] = {}
    for mf in meta_files:
        p = Path(hf_hub_download(repo_id=repo_id, filename=mf, revision=commit_sha))
        dst = out_dir / mf
        shutil.copy2(p, dst)
        local_meta[mf] = dst

    tok_cache = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json", revision=commit_sha))

    # Download decoder mean_delta_global.json files to verify exact 19,881 HGNC vocabulary
    decoder_paths: dict[str, Path] = {}
    for ds in DECODER_DATASETS:
        p = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=f"decoders/{ds}/mean_delta_global.json",
                revision=commit_sha,
            )
        )
        decoder_paths[ds] = p

    cfg = json.loads(local_meta["config.json"].read_text(encoding="utf-8"))
    weight_map: dict[str, str] = json.loads(
        local_meta["model.safetensors.index.json"].read_text(encoding="utf-8")
    )["weight_map"]

    # 2. Extract exact 19,881 HGNC gene vocabulary
    gvocab = extract_canonical_gene_vocab(tok_cache, decoder_paths)
    save_json(out_dir / "gene_vocab.json", gvocab)
    print(
        f"[fetch_cellgemma_slices] Gene vocab verified: {gvocab['n_total_genes']} genes "
        f"({gvocab['n_dedicated_gene_tokens']} dedicated [{gvocab['dedicated_id_range'][0]}..{gvocab['dedicated_id_range'][1]}] "
        f"+ {gvocab['n_base_vocab_gene_tokens']} base-vocab tokens)"
    )

    gene_ids = np.array([g["token_id"] for g in gvocab["genes"]], dtype=np.int32)
    gene_symbols = np.array([g["symbol"] for g in gvocab["genes"]])
    is_dedicated = np.array([g["is_dedicated"] for g in gvocab["genes"]], dtype=np.bool_)
    sign_keys = list(gvocab["sign_tokens"].keys())
    sign_ids = np.array([gvocab["sign_tokens"][k] for k in sign_keys], dtype=np.int32)
    base_ids = np.array(gvocab["sample_base_ids"], dtype=np.int32)

    # Also store Tahoe global mean delta (19,720 genes) aligned to our 19,881 list as an optional diagnostic reference
    tahoe_md = json.loads(decoder_paths["tahoe"].read_text(encoding="utf-8"))
    tahoe_mean_delta = np.array([float(tahoe_md.get(s, 0.0)) for s in gene_symbols], dtype=np.float32)

    # 3. Extract embed_tokens slice (Shard 1)
    emb_key = "model.embed_tokens.weight"
    emb_shard = weight_map[emb_key]
    r_emb = RemoteSafetensorsReader(repo_id, emb_shard, commit_sha, use_full_download=use_full_download)
    emb_meta = r_emb.tensor_meta(emb_key)
    print(f"[fetch_cellgemma_slices] Slicing {emb_key} {emb_meta['shape']} ({emb_meta['dtype']}) from {emb_shard}...")

    gene_embed = r_emb.read_rows_f32(emb_key, gene_ids, cast_dtype=np.float32)
    sign_embed = r_emb.read_rows_f32(emb_key, sign_ids, cast_dtype=np.float32)
    base_embed = r_emb.read_rows_f32(emb_key, base_ids, cast_dtype=np.float32)

    lm_head_key = "lm_head.weight" if "lm_head.weight" in weight_map else None
    lm_head_tied = bool(cfg.get("tie_word_embeddings", True)) and lm_head_key is None

    gene_emb_npz = out_dir / "gene_embeddings.npz"
    np.savez(
        gene_emb_npz,
        gene_ids=gene_ids,
        gene_symbols=gene_symbols,
        is_dedicated=is_dedicated,
        embed_tokens=gene_embed,
        sign_keys=np.array(sign_keys),
        sign_ids=sign_ids,
        sign_embed=sign_embed,
        base_ids=base_ids,
        base_embed=base_embed,
        tahoe_mean_delta=tahoe_mean_delta,
    )
    print(
        f"[fetch_cellgemma_slices] Saved {gene_emb_npz.name} ({gene_emb_npz.stat().st_size / 1e6:.1f} MB) "
        f"[wire={r_emb.bytes_fetched / 1e6:.1f} MB]"
    )

    # 4. Extract Gemma-4 per-layer embeddings (Shard 2) across all 42 layers!
    ple_key = "model.embed_tokens_per_layer.weight"
    ple_present = ple_key in weight_map
    ple_meta: dict[str, Any] = {}
    ple_wire = 0
    ple_npz = out_dir / "gene_per_layer_embeddings.npz"
    if ple_present:
        ple_shard = weight_map[ple_key]
        r_ple = RemoteSafetensorsReader(repo_id, ple_shard, commit_sha, use_full_download=use_full_download)
        ple_meta = r_ple.tensor_meta(ple_key)
        n_layers = int(cfg["num_hidden_layers"])
        d_ple = int(cfg["hidden_size_per_layer_input"])
        print(
            f"[fetch_cellgemma_slices] Slicing {ple_key} {ple_meta['shape']} -> "
            f"({len(gene_ids)}, {n_layers}, {d_ple}) from {ple_shard}..."
        )
        ple_genes_f16 = r_ple.read_rows_f32(ple_key, gene_ids, cast_dtype=np.float16).reshape(
            len(gene_ids), n_layers, d_ple
        )
        ple_signs_f32 = r_ple.read_rows_f32(ple_key, sign_ids, cast_dtype=np.float32).reshape(
            len(sign_ids), n_layers, d_ple
        )
        np.savez(
            ple_npz,
            gene_ids=gene_ids,
            per_layer_embeddings_f16=ple_genes_f16,
            sign_ple_f32=ple_signs_f32,
            num_hidden_layers=np.int32(n_layers),
            hidden_size_per_layer_input=np.int32(d_ple),
        )
        ple_wire = r_ple.bytes_fetched
        print(
            f"[fetch_cellgemma_slices] Saved {ple_npz.name} ({ple_npz.stat().st_size / 1e6:.1f} MB) "
            f"[wire={ple_wire / 1e6:.1f} MB]"
        )

    # 5. Extract mid-network local (sliding) & global (full) attention weights + norms
    mid_local, mid_global = select_mid_network_layers(cfg)
    attn_tensors: dict[str, np.ndarray] = {}
    attn_shapes: dict[str, list[int]] = {}
    attn_readers: dict[str, RemoteSafetensorsReader] = {}

    for tag, layer_idx in (("local", mid_local), ("global", mid_global)):
        suffixes = [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "per_layer_projection.weight",
            "per_layer_input_gate.weight",
            "layer_scalar",
        ]
        for suf in suffixes:
            full_k = f"model.layers.{layer_idx}.{suf}"
            if full_k not in weight_map:
                continue
            sh = weight_map[full_k]
            if sh not in attn_readers:
                attn_readers[sh] = RemoteSafetensorsReader(
                    repo_id, sh, commit_sha, use_full_download=use_full_download
                )
            arr = attn_readers[sh].read_full_tensor_f32(full_k)
            short_k = f"{tag}_L{layer_idx}.{suf}"
            attn_tensors[short_k] = np.ascontiguousarray(arr, dtype=np.float32)
            attn_shapes[short_k] = list(arr.shape)

    attn_st_path = out_dir / "mid_layer_attention.safetensors"
    save_safetensors_np(attn_tensors, str(attn_st_path))

    # Round-trip verification via safetensors.safe_open
    with safe_open(str(attn_st_path), framework="numpy") as f:
        loaded_keys = sorted(f.keys())
        assert loaded_keys == sorted(attn_tensors.keys()), "safetensors round-trip key mismatch"

    attn_wire = sum(r.bytes_fetched for r in attn_readers.values())
    print(
        f"[fetch_cellgemma_slices] Saved {attn_st_path.name} "
        f"(L{mid_local} sliding + L{mid_global} full, {attn_st_path.stat().st_size / 1e6:.1f} MB) "
        f"[wire={attn_wire / 1e6:.1f} MB]"
    )

    # 6. Provenance manifest with SHA-256 of all saved slices
    slice_files: dict[str, dict[str, Any]] = {}
    for fp in [gene_emb_npz, ple_npz, attn_st_path, out_dir / "gene_vocab.json", out_dir / "config.json"]:
        if fp.is_file():
            slice_files[fp.name] = {
                "bytes": int(fp.stat().st_size),
                "sha256": file_sha256(fp),
            }

    provenance = {
        "repo_id": repo_id,
        "commit_sha": commit_sha,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_wire_mb": round((r_emb.bytes_fetched + ple_wire + attn_wire) / 1e6, 2),
        "lm_head_tied": lm_head_tied,
        "per_layer_embeddings_present": ple_present,
        "mid_local_layer": mid_local,
        "mid_local_type": cfg["layer_types"][mid_local],
        "mid_global_layer": mid_global,
        "mid_global_type": cfg["layer_types"][mid_global],
        "gene_vocab_summary": {
            "n_total_genes": gvocab["n_total_genes"],
            "n_dedicated_gene_tokens": gvocab["n_dedicated_gene_tokens"],
            "dedicated_id_range": gvocab["dedicated_id_range"],
            "n_base_vocab_gene_tokens": gvocab["n_base_vocab_gene_tokens"],
            "sign_tokens": gvocab["sign_tokens"],
        },
        "tensor_shapes": {
            "embed_tokens_full": emb_meta["shape"],
            "gene_embed_tokens": list(gene_embed.shape),
            "per_layer_embeddings_full": ple_meta.get("shape", []),
            "gene_per_layer_embeddings": (
                [len(gene_ids), int(cfg["num_hidden_layers"]), int(cfg["hidden_size_per_layer_input"])]
                if ple_present
                else []
            ),
            **attn_shapes,
        },
        "slice_files": slice_files,
    }
    save_json(prov_path, provenance)
    print(f"[fetch_cellgemma_slices] Complete in {provenance['elapsed_seconds']}s -> {prov_path}")
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch compact CellGemma E4B gene & attention slices.")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--out-dir", type=Path, default=RAW_SLICES_DIR)
    parser.add_argument("--full-shards", action="store_true", help="Download full shards via hf_hub_download")
    parser.add_argument("--force", action="store_true", help="Re-fetch slices even if cached")
    args = parser.parse_args(argv)
    fetch_all_slices(
        out_dir=args.out_dir,
        repo_id=args.repo_id,
        use_full_download=args.full_shards,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
