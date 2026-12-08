"""Self-contained FastAPI Observatory & Live M4 Pro Generation Race Server for ``mlx-gtkv``.

Packaged directly inside ``mlx_gtkv`` so ``mlx-gtkv-demo`` works identically from both
an editable repository checkout and a standalone wheel install (``site-packages/mlx_gtkv``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

from mlx_gtkv.config import LOCKED_LAW_SHA256
from mlx_gtkv.web_ui import export_demo_snapshot, render_gui_html

ALLOWED_GTKV_RACE_VARIANTS = (
    "MLX_GTKV_4D_Parity",
    "MLX_GTKV_4D_Ultra",
    "MLX_GTKV_v1_2_16bit",
    "MLX_GTKV",
)


def _discover_repo_root() -> Optional[Path]:
    """Locate repository root when running from a source checkout, else ``None``."""
    for cand in (Path.cwd(), *Path(__file__).resolve().parents):
        if (cand / "artifacts" / "mlx_gtkv_v1_3").is_dir() or (cand / "artifacts" / "mlx_gtkv_m4pro").is_dir():
            return cand
    return None


def _default_benchmark_json() -> Path:
    root = _discover_repo_root()
    base = root if root is not None else Path.cwd()
    return base / "artifacts" / "mlx_gtkv_v1_3" / "m4pro_v1_3_benchmark_results.json"


def _fallback_v1_2_json() -> Path:
    root = _discover_repo_root()
    base = root if root is not None else Path.cwd()
    return base / "artifacts" / "mlx_gtkv_m4pro" / "m4pro_benchmark_results.json"


def _builtin_minimal_telemetry() -> dict[str, Any]:
    """Compact verified v1.3 M4 Pro summary served when running from a standalone wheel outside the repo."""
    return {
        "benchmark": "mlx_gtkv_v1_3_m4pro_dual_regime",
        "version": "1.3.1",
        "model_id": "mlx-community/Qwen3-4B-Instruct-2507-6bit",
        "locked_law_sha256": LOCKED_LAW_SHA256,
        "hardware": {
            "device_name": "Apple M4 Pro",
            "memory_size_gib": 24.0,
            "max_recommended_working_set_gb": 19.07,
        },
        "so4_smoothing_audit": {
            "summary": {
                "K_crest_raw_p95": 6.5667,
                "K_crest_so4_p95": 2.9828,
                "K_kurt_raw_mean": 14.0986,
                "K_kurt_so4_mean": -0.5242,
                "K_mse_reduction_pct": 61.27,
                "K_snr_raw_db": 17.71,
                "K_snr_so4_db": 22.15,
                "V_crest_raw_p95": 4.3742,
                "V_crest_so4_p95": 3.2144,
                "V_kurt_raw_mean": 1.1008,
                "V_kurt_so4_mean": -0.1285,
                "V_mse_reduction_pct": 20.65,
                "V_snr_raw_db": 19.85,
                "V_snr_so4_db": 20.90,
            },
            "per_layer": [],
        },
        "scaling_runs": {},
        "regime1_recall_runs": {},
        "regime2_dense_runs": {},
        "kl_audit": {"16384": {}, "32768": {}},
        "xray_snapshots": {},
        "dense_xray_snapshots": {},
        "bundle_catalog": {},
        "aggregates": {"regime1": {}, "regime2": {}},
    }


class _LiveMLXRuntime:
    """Lazy-loaded offline MLX Qwen3 runtime guarded by a single-GPU asyncio lock."""

    def __init__(self) -> None:
        self.model: Any = None
        self.tokenizer: Any = None
        self.sources: Any = None
        self.incidents: Any = None
        self.bundle_cache: dict[tuple[str, int], Any] = {}
        self.lock = asyncio.Lock()

    def ensure_loaded(self) -> None:
        if self.model is not None:
            return
        from mlx_gtkv import load_local_qwen3
        from mlx_gtkv.corpus import load_real_repo_sources

        self.model, self.tokenizer, _ = load_local_qwen3()
        repo_root = _discover_repo_root()
        self.sources, self.incidents = load_real_repo_sources(root=repo_root)

    def get_bundle(self, mode: str, length: int) -> Any:
        self.ensure_loaded()
        key = (mode, int(length))
        if key not in self.bundle_cache:
            if not self.sources:
                raise RuntimeError(
                    "Preset/Dense repo corpus requires a manifold-anna checkout; use mode='folder' on any local directory."
                )
            if mode == "dense":
                from mlx_gtkv.corpus import build_dense_unique_benchmark

                self.bundle_cache[key] = build_dense_unique_benchmark(
                    self.tokenizer,
                    target_tokens=int(length),
                    context_idx=0,
                    sources=self.sources,
                    incidents=self.incidents,
                )
            else:
                from mlx_gtkv.corpus import build_repo_audit_bundle

                self.bundle_cache[key] = build_repo_audit_bundle(
                    self.tokenizer,
                    target_tokens=int(length),
                    context_idx=0,
                    sources=self.sources,
                    incidents=self.incidents,
                )
        return self.bundle_cache[key]


def create_app(benchmark_json: Optional[Path] = None) -> Any:
    from fastapi import FastAPI, Query
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    from mlx_gtkv import __version__

    target_json = benchmark_json if benchmark_json is not None else _default_benchmark_json()
    fallback_json = _fallback_v1_2_json()

    app = FastAPI(title="MLX-GTKV M4 Pro Observatory", version=__version__)
    runtime = _LiveMLXRuntime()

    def _resolve_bench_path() -> Optional[Path]:
        if target_json.is_file():
            return target_json
        if benchmark_json is None and fallback_json.is_file():
            return fallback_json
        return None

    def _load_bench() -> dict[str, Any]:
        p = _resolve_bench_path()
        if p is not None and p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        return _builtin_minimal_telemetry()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(render_gui_html(snapshot_data=None))

    @app.get("/api/health")
    async def health() -> JSONResponse:
        resolved = _resolve_bench_path()
        return JSONResponse(
            {
                "status": "ok",
                "version": __version__,
                "benchmark_ready": resolved is not None,
                "benchmark_source": str(resolved) if resolved is not None else "builtin_minimal",
                "model_loaded": runtime.model is not None,
            }
        )

    @app.get("/api/benchmark")
    async def get_benchmark() -> JSONResponse:
        return JSONResponse(_load_bench())

    @app.get("/api/race")
    async def run_live_race(
        mode: str = Query("preset", pattern="^(preset|dense|folder)$"),
        length: int = Query(16384, ge=4096, le=65536),
        question_idx: int = Query(0, ge=0, le=4),
        custom_question: str = Query(""),
        folder: str = Query("src/platonic_mri"),
        max_tokens: int = Query(16384, ge=2048, le=65536),
        max_new_tokens: int = Query(48, ge=8, le=128),
        gtkv_policy: str = Query("MLX_GTKV_4D_Parity"),
    ) -> StreamingResponse:
        chosen_gtkv = gtkv_policy if gtkv_policy in ALLOWED_GTKV_RACE_VARIANTS else "MLX_GTKV_4D_Parity"
        race_policies = ("MLX_RotatingKVCache", "Chunked_SnapKV", chosen_gtkv)

        async def event_stream() -> AsyncGenerator[str, None]:
            def _sse(payload: dict[str, Any]) -> str:
                return f"data: {json.dumps(payload)}\n\n"

            async with runtime.lock:
                try:
                    await asyncio.to_thread(runtime.ensure_loaded)
                except Exception as exc:
                    yield _sse({"type": "error", "message": f"Failed to load local MLX Qwen3: {exc}"})
                    return

                from mlx_gtkv import (
                    clear_metal_memory,
                    extract_xray_telemetry,
                    generate_greedy_stream,
                    prefill_prefix,
                    prefill_query_turn,
                    resolve_policy_config,
                )
                from mlx_gtkv.corpus import (
                    build_folder_context_bundle,
                    format_audit_query_prompt,
                    score_answer_exact,
                )

                try:
                    target_meta: dict[str, Any] | None = None
                    ground_truth: str | None = None
                    evidence_snippet = ""
                    if mode in ("preset", "dense"):
                        eff_len = min(int(length), 32768) if mode == "dense" else int(length)
                        bundle = await asyncio.to_thread(runtime.get_bundle, mode, eff_len)
                        prefix_ids = bundle.prefix_token_ids
                        file_spans = bundle.file_spans
                        q_obj = bundle.questions[min(question_idx, len(bundle.questions) - 1)]
                        q_text = custom_question.strip() or q_obj.question
                        if not custom_question.strip() or custom_question.strip() == q_obj.question.strip():
                            ground_truth = q_obj.answer
                            evidence_snippet = q_obj.evidence_snippet
                            target_meta = q_obj.to_dict()
                    else:
                        target_folder = Path(folder).expanduser()
                        if not target_folder.is_absolute():
                            base_dir = _discover_repo_root() or Path.cwd()
                            target_folder = (base_dir / target_folder).resolve()
                        prefix_ids, file_spans = await asyncio.to_thread(
                            build_folder_context_bundle,
                            target_folder,
                            runtime.tokenizer,
                            max_tokens=int(max_tokens),
                        )
                        q_text = custom_question.strip() or "Summarize the core architecture and key classes in this folder."
                except Exception as exc:
                    yield _sse({"type": "error", "message": str(exc)})
                    return

                q_ids = runtime.tokenizer.encode(format_audit_query_prompt(q_text), add_special_tokens=False)

                for pol in race_policies:
                    cfg = resolve_policy_config(pol, None)  # type: ignore[arg-type]
                    yield _sse({"type": "policy_start", "policy": pol, "total_tokens": len(prefix_ids)})

                    loop = asyncio.get_running_loop()
                    q_events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

                    def _on_chunk(ev: dict[str, Any]) -> None:
                        loop.call_soon_threadsafe(q_events.put_nowait, {"type": "chunk", **ev})

                    def _run_prefill() -> tuple[Any, Any]:
                        cache, _, pstats = prefill_prefix(
                            runtime.model,
                            prefix_ids,
                            pol,  # type: ignore[arg-type]
                            config=cfg,
                            reset_peak=True,
                            on_chunk=_on_chunk,
                        )
                        return cache, pstats

                    prefill_task = asyncio.create_task(asyncio.to_thread(_run_prefill))
                    while not prefill_task.done() or not q_events.empty():
                        try:
                            ev = await asyncio.wait_for(q_events.get(), timeout=0.05)
                            yield _sse(ev)
                        except asyncio.TimeoutError:
                            continue

                    cache, pstats = await prefill_task

                    xray = await asyncio.to_thread(
                        extract_xray_telemetry,
                        cache,
                        total_prefix_tokens=len(prefix_ids),
                        file_spans=file_spans,
                        target_spans=[target_meta] if target_meta else None,
                    )

                    yield _sse(
                        {
                            "type": "decode_start",
                            "policy": pol,
                            "prefill_sec": pstats["prefill_sec"],
                            "kv_cache_mb": pstats["kv_cache_mb"],
                            "peak_metal_gb": pstats["peak_metal_gb"],
                        }
                    )

                    wc, q_logits, _ = await asyncio.to_thread(
                        prefill_query_turn,
                        runtime.model,
                        cache,
                        q_ids,
                        pol,  # type: ignore[arg-type]
                        config=cfg,
                        clone=False,
                    )

                    tok_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
                    final_gen: dict[str, Any] = {}

                    def _run_decode() -> None:
                        nonlocal final_gen
                        gen = generate_greedy_stream(
                            runtime.model,
                            runtime.tokenizer,
                            wc,
                            q_logits,
                            max_new_tokens=int(max_new_tokens),
                            stop_on_eos=True,
                        )
                        try:
                            while True:
                                step_ev = next(gen)
                                loop.call_soon_threadsafe(tok_queue.put_nowait, {"type": "token", "policy": pol, **step_ev})
                        except StopIteration as stop:
                            final_gen = dict(stop.value)
                        finally:
                            loop.call_soon_threadsafe(tok_queue.put_nowait, None)

                    dec_task = asyncio.create_task(asyncio.to_thread(_run_decode))
                    while True:
                        tev = await tok_queue.get()
                        if tev is None:
                            break
                        yield _sse(tev)
                    await dec_task

                    pred_text = str(final_gen.get("text", "")).strip()
                    has_gt = ground_truth is not None
                    is_ok = score_answer_exact(pred_text, ground_truth) if has_gt and ground_truth else None
                    t_span = xray["target_spans"][0] if xray.get("target_spans") else None

                    yield _sse(
                        {
                            "type": "policy_done",
                            "policy": pol,
                            "text": pred_text,
                            "has_ground_truth": has_gt,
                            "ground_truth": ground_truth,
                            "correct": is_ok,
                            "evidence_snippet": evidence_snippet,
                            "kv_cache_mb": pstats["kv_cache_mb"],
                            "peak_metal_gb": pstats["peak_metal_gb"],
                            "prefill_sec": pstats["prefill_sec"],
                            "total_compaction_ms": pstats["total_compaction_ms"],
                            "decode_tok_per_sec": final_gen.get("decode_tok_per_sec", 0.0),
                            "target_retained_density": t_span["retained_density"] if t_span else None,
                            "target_coord_density": t_span["coord_density"] if t_span else None,
                            "target_survived": t_span["survived"] if t_span else None,
                        }
                    )

                    del wc, cache
                    clear_metal_memory()

                yield _sse({"type": "race_complete"})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    from mlx_gtkv import __version__

    parser = argparse.ArgumentParser(description="Launch the MLX-GTKV Interactive M4 Pro Observatory GUI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--benchmark-json", type=Path, default=None)
    parser.add_argument("--export-snapshot", type=Path, default=None, help="Export standalone HTML snapshot and exit")
    args = parser.parse_args(argv)

    bench_path = args.benchmark_json if args.benchmark_json is not None else _default_benchmark_json()
    if args.export_snapshot is not None:
        out = export_demo_snapshot(bench_path, args.export_snapshot)
        print(f"Exported standalone snapshot -> {out}")
        return 0

    t0 = time.perf_counter()
    app = create_app(benchmark_json=args.benchmark_json)
    dt = time.perf_counter() - t0
    print(f"MLX-GTKV v{__version__} Observatory ready in {dt:.2f}s (lazy MLX boot) -> http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0
