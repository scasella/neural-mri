"""FastAPI backend for the Biomarker Distillation ('Pleiades Mode') interactive observatory tab.

Provides:
  - GET  /distill            -> Interactive Biomarker Distillation cockpit UI
  - GET  /api/distill/summary -> Stage 0, cohorts, 6-step onion-peeling + kappa(x), ROC/bar benchmarks, scorecard & presets
  - POST /api/distill/scan    -> Live zero-AI pure-AST scanner (< 200 us) side-by-side with Literature Baseline & Qwen3-4B
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from neural_mri.distill import ROOT, load_config, read_json
from neural_mri.distill.ast_primitives import (
    compute_literature_baselines,
    parse_single_function,
)
from neural_mri.distill.standalone_rule import (
    load_distilled_rule,
    score_function_source,
)

STATIC_DIR = Path(__file__).resolve().parents[1] / "server" / "static"


class ScanRequest(BaseModel):
    code: str
    run_qwen: bool = True


class DistillRuntime:
    """Serves precomputed distillation artifacts + ultra-fast pure-AST scanner + optional live Qwen3-4B teacher."""

    def __init__(
        self,
        cfg: dict[str, Any],
        bb: Any | None = None,
        load_qwen: bool = False,
    ):
        self.cfg = cfg
        self.out = Path(cfg["out"])
        self.owns_bb = False
        self.bb = bb
        if self.bb is None and load_qwen:
            from neural_mri.models.loader import Backbone

            self.bb = Backbone(cfg)
            self.owns_bb = True

        self.rule = load_distilled_rule(self.out / "distilled_rule.json")
        self.lit_model = read_json(self.out / "locked_literature_baseline.json")
        self.stage0 = (
            read_json(self.out / "stage0_results.json")
            if (self.out / "stage0_results.json").exists()
            else {}
        )
        self.cohorts = (
            read_json(self.out / "cohorts_summary.json")
            if (self.out / "cohorts_summary.json").exists()
            else {}
        )
        self.harvest = (
            read_json(self.out / "code_activations" / "code_harvest_summary.json")
            if (self.out / "code_activations" / "code_harvest_summary.json").exists()
            else {}
        )
        self.bsf_train = (
            read_json(self.out / "code_bsf_training.json")
            if (self.out / "code_bsf_training.json").exists()
            else {}
        )
        self.peel = (
            read_json(self.out / "peel_and_distill.json")
            if (self.out / "peel_and_distill.json").exists()
            else {}
        )
        self.eval = (
            read_json(self.out / "external_eval.json")
            if (self.out / "external_eval.json").exists()
            else {}
        )

        # Load locked teacher linear probe weights for live Qwen3-4B comparison
        probe_path = self.out / "locked_teacher_probe.npz"
        if probe_path.exists():
            pr = np.load(probe_path)
            self.teacher_w = pr["w"].astype(np.float64)
            self.teacher_b = float(pr["b"][0])
            self.teacher_view_keys = [str(x) for x in pr["view_keys"].tolist()]
            self.teacher_view_mus = [pr["view_mus"][i].astype(np.float64) for i in range(len(self.teacher_view_keys))]
            self.teacher_view_rhos = [float(pr["view_rhos"][i]) for i in range(len(self.teacher_view_keys))]
            self.teacher_layers = [int(x) for x in pr["layers"].tolist()]
        else:
            self.teacher_w = None
            self.teacher_b = 0.0
            self.teacher_view_keys = []
            self.teacher_view_mus = []
            self.teacher_view_rhos = []
            self.teacher_layers = [int(cfg.get("target_layer", 20))]

        # Cache precomputed Qwen3-4B probabilities for curated held-out examples by code hash
        self.cached_qwen_by_hash: dict[str, float] = {}
        for ex in self.eval.get("ui_examples", []):
            h = hashlib.sha256(ex["code"].strip().encode("utf-8")).hexdigest()[:16]
            self.cached_qwen_by_hash[h] = float(ex["qwen3_4b_prob"])

    def _score_literature(self, code: str) -> tuple[float, dict[str, float]]:
        fn, clean = parse_single_function(code)
        lit = compute_literature_baselines(fn, clean)
        x = np.asarray([lit[k] for k in self.lit_model["feature_names"]], dtype=np.float64)
        mu = np.asarray(self.lit_model["scaler_mean"], dtype=np.float64)
        sc = np.asarray(self.lit_model["scaler_scale"], dtype=np.float64)
        w = np.asarray(self.lit_model["weights"], dtype=np.float64)
        b = float(self.lit_model["intercept"])
        logit = float(((x - mu) / np.where(np.abs(sc) > 1e-12, sc, 1.0)) @ w + b)
        prob = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -35.0, 35.0))))
        return prob, lit

    def _score_live_qwen(self, code: str) -> tuple[float | None, float | None, str]:
        """Score a single Python function via live Qwen3-4B forward pass (or cached held-out score if bb unloaded)."""
        code_hash = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()[:16]
        if self.bb is None or self.teacher_w is None:
            if code_hash in self.cached_qwen_by_hash:
                return self.cached_qwen_by_hash[code_hash], None, "cached_heldout_forward"
            return None, None, "qwen_unloaded"

        import torch
        from neural_mri.distill.code_harvest import (
            _pool_function_views,
            _prepare_tokenized_item,
        )
        from neural_mri.models.metal_memory import metal_pool

        t0 = time.perf_counter()
        _, clean_code = parse_single_function(code)
        ti = _prepare_tokenized_item(
            self.bb.tokenizer,
            clean_code,
            max_seq_tokens=int(self.cfg.get("harvest", {}).get("max_seq_tokens", 256)),
            compute_ast_spans=False,
        )
        device = next(self.bb.model.parameters()).device
        backbone_core = self.bb.model.model if hasattr(self.bb.model, "model") else self.bb.model
        input_ids = torch.tensor([ti["input_ids"]], dtype=torch.long, device=device)

        max_layer = max(self.teacher_layers)
        captured: dict[int, torch.Tensor] = {}
        hooks = []

        class _EarlyStop(Exception):
            pass

        def _make_hook(layer_idx: int):
            def _hook(_m, _i, o):
                h = o[0] if isinstance(o, tuple) else o
                captured[layer_idx] = h.detach()
                if layer_idx == max_layer:
                    raise _EarlyStop()
            return _hook

        for L in self.teacher_layers:
            hooks.append(self.bb.layers[L].register_forward_hook(_make_hook(L)))

        try:
            with torch.no_grad(), metal_pool():
                try:
                    backbone_core(
                        input_ids=input_ids,
                        attention_mask=None,
                        use_cache=False,
                        output_hidden_states=False,
                    )
                except _EarlyStop:
                    pass
            view_map: dict[str, np.ndarray] = {}
            for L in self.teacher_layers:
                h_seq = captured[L][0].to(device="cpu", dtype=torch.float32).numpy()
                mv, pv, rv = _pool_function_views(h_seq, ti["code_positions"], ti["reply_pos"])
                view_map[f"L{L}_mean"] = mv.astype(np.float64)
                view_map[f"L{L}_p90"] = pv.astype(np.float64)
                view_map[f"L{L}_reply"] = rv.astype(np.float64)
            parts = [
                (view_map[vk] - self.teacher_view_mus[i]) / self.teacher_view_rhos[i]
                for i, vk in enumerate(self.teacher_view_keys)
            ]
            feat = np.concatenate(parts, axis=0)
            logit = float(feat @ self.teacher_w + self.teacher_b)
            prob = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -35.0, 35.0))))
        finally:
            for h in hooks:
                h.remove()
            captured.clear()

        dt_us = (time.perf_counter() - t0) * 1e6
        return round(prob, 5), round(dt_us, 1), "live_qwen3_4b_mps"

    def scan_code(self, code: str, run_qwen: bool = True) -> dict[str, Any]:
        """Run zero-AI pure-AST scanner + Literature baseline + optional Qwen3-4B comparison."""
        t0 = time.perf_counter()
        ast_res = score_function_source(code, self.rule, return_evidence=True)
        ast_us = round((time.perf_counter() - t0) * 1e6, 2)

        lit_prob, lit_metrics = self._score_literature(code)

        qwen_prob = None
        qwen_us = None
        qwen_mode = "skipped"
        if run_qwen:
            qwen_prob, qwen_us, qwen_mode = self._score_live_qwen(code)

        # Collect highlighted offending lines from positive-contributing biomarkers
        offending_lines: dict[int, list[str]] = {}
        for c in ast_res["contributions"]:
            if c["logit_contribution"] > 0.02:
                for ln in c["lines"]:
                    offending_lines.setdefault(int(ln), []).append(c["feature"])

        return {
            "ast_rule": {
                "probability": ast_res["probability"],
                "logit": ast_res["logit"],
                "risk_tier": ast_res["risk_tier"],
                "elapsed_us": ast_us,
                "contributions": ast_res["contributions"],
                "offending_lines": offending_lines,
                "zero_neural_weights": True,
            },
            "literature_baseline": {
                "probability": round(lit_prob, 5),
                "metrics": lit_metrics,
            },
            "qwen3_4b_teacher": {
                "probability": round(qwen_prob, 5) if qwen_prob is not None else None,
                "elapsed_us": qwen_us,
                "mode": qwen_mode,
                "layers": self.teacher_layers,
            },
        }

    def summary_payload(self) -> dict[str, Any]:
        return {
            "model": self.cfg.get("model", "Qwen/Qwen3-4B-Instruct-2507"),
            "target_layer": int(self.cfg.get("target_layer", 20)),
            "live_qwen_loaded": self.bb is not None,
            "stage0": self.stage0,
            "cohorts": self.cohorts,
            "harvest": self.harvest,
            "bsf_training": {
                "val_fve": self.bsf_train.get("bsf", {}).get("val", {}).get("fve"),
                "val_live_fraction": self.bsf_train.get("bsf", {}).get("val", {}).get("live_fraction"),
                "n_train_tokens": self.bsf_train.get("n_train_tokens"),
                "n_val_tokens": self.bsf_train.get("n_val_tokens"),
            },
            "peel_and_distill": self.peel,
            "distilled_rule": self.rule,
            "external_eval": self.eval,
        }


def build_distill_router(rt: DistillRuntime, lock: asyncio.Lock) -> APIRouter:
    router = APIRouter()

    @router.get("/distill")
    def distill_page():
        return FileResponse(STATIC_DIR / "distill.html")

    @router.get("/api/distill/summary")
    def distill_summary():
        return rt.summary_payload()

    @router.post("/api/distill/scan")
    async def distill_scan(req: ScanRequest):
        code = req.code.strip()
        if not code or len(code) > 20000:
            raise HTTPException(400, "Provide a Python function between 1 and 20,000 characters.")
        try:
            ast.parse(code)
        except SyntaxError as exc:
            raise HTTPException(400, f"Invalid Python syntax: {exc}") from exc

        async with lock:
            try:
                return await asyncio.to_thread(rt.scan_code, code, req.run_qwen)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

    return router


def create_distill_app(
    cfg: dict[str, Any],
    bb: Any | None = None,
    load_qwen: bool = False,
) -> tuple[FastAPI, DistillRuntime]:
    """Create a FastAPI app serving the Biomarker Distillation cockpit (and mounting Concept Telescope if present)."""
    app = FastAPI(title="Model-to-Rule Biomarker Distillation Observatory")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    lock = asyncio.Lock()
    rt = DistillRuntime(cfg, bb=bb, load_qwen=load_qwen)

    @app.get("/")
    def root_index():
        return FileResponse(STATIC_DIR / "distill.html")

    app.include_router(build_distill_router(rt, lock))

    # Optionally mount Concept Telescope routes if its artifacts exist (non-destructive)
    try:
        from neural_mri.telescope.api import maybe_mount_on_observatory as mount_telescope

        if rt.bb is not None:
            mount_telescope(app, rt.bb, lock)
    except Exception:
        pass

    try:
        from neural_mri.traj_distill.api import mount_traj_distill_if_available

        mount_traj_distill_if_available(app)
    except Exception:
        pass

    return app, rt


def maybe_mount_on_observatory(app: FastAPI, bb: Any | None, lock: asyncio.Lock) -> bool:
    """Non-destructively mount Biomarker Distillation onto the existing Neural MRI v2 or Telescope observatory."""
    cfg_path = ROOT / "configs" / "distill_primary_4b.yaml"
    rule_path = ROOT / "artifacts" / "distill_4b" / "distilled_rule.json"
    if not (cfg_path.is_file() and rule_path.is_file()):
        return False
    cfg = load_config(cfg_path)
    rt = DistillRuntime(cfg, bb=bb, load_qwen=False)
    app.include_router(build_distill_router(rt, lock))
    app.state.distill_runtime = rt
    return True
