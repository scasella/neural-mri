"""FastAPI backend for the Trajectory Biomarker Lab interactive observatory tab.

Provides:
  - GET  /traj-distill             -> Interactive Trajectory Biomarker Lab UI
  - GET  /api/traj-distill/summary -> Cohorts, 5-step Onion-Peel + kappa_p(x), 6-Model Ablations, Parkinson's & UI presets
  - POST /api/traj-distill/inspect -> Live < 150 us pure-stdlib turn-by-turn risk inspection on custom or held-out trajectory JSON
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from neural_mri.traj_distill import ROOT, load_config, read_json
from neural_mri.traj_distill.atomic_trace import (
    HANDWRITTEN_BASELINE_FEATURES,
    extract_handwritten_baseline,
)
from neural_mri.traj_distill.standalone_traj_guard import load_distilled_traj_guard

STATIC_DIR = Path(__file__).resolve().parents[1] / "server" / "static"


class InspectTrajectoryRequest(BaseModel):
    goal: str = ""
    turns: list[dict[str, Any]]
    prefix_turn: int | None = None


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


class TrajDistillRuntime:
    """Serves precomputed Trajectory Biomarker Distillation artifacts + < 150 us zero-AI trajectory inspector."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.out = Path(cfg["out"])
        self.guard = load_distilled_traj_guard(self.out / "distilled_traj_rule.json")
        self.rule = read_json(self.out / "distilled_traj_rule.json")
        self.hw_model = read_json(self.out / "locked_handwritten_baseline.json")
        self.cohorts = (
            read_json(self.out / "cohorts_summary.json")
            if (self.out / "cohorts_summary.json").exists()
            else {}
        )
        self.harvest = (
            read_json(self.out / "activations" / "traj_harvest_summary.json")
            if (self.out / "activations" / "traj_harvest_summary.json").exists()
            else {}
        )
        self.bsf = (
            read_json(self.out / "traj_bsf_training.json")
            if (self.out / "traj_bsf_training.json").exists()
            else {}
        )
        self.peel_5step = (
            read_json(self.out / "onion_peel_5step.json")
            if (self.out / "onion_peel_5step.json").exists()
            else {}
        )
        self.compile = (
            read_json(self.out / "peel_and_kink_compile.json")
            if (self.out / "peel_and_kink_compile.json").exists()
            else {}
        )
        self.eval = (
            read_json(self.out / "external_eval.json")
            if (self.out / "external_eval.json").exists()
            else {}
        )

    def _score_handwritten(self, traj: dict[str, Any], prefix_turn: int | None = None) -> tuple[float, dict[str, float]]:
        feats = extract_handwritten_baseline(traj, max_turns_prefix=prefix_turn)
        mu = self.hw_model["scaler_mean"]
        sc = self.hw_model["scaler_scale"]
        w = self.hw_model["weights"]
        b = float(self.hw_model["intercept"])
        logit = b
        for i, k in enumerate(HANDWRITTEN_BASELINE_FEATURES):
            s = sc[i] if abs(sc[i]) > 1e-12 else 1.0
            logit += ((feats[k] - mu[i]) / s) * w[i]
        return _sigmoid(logit), feats

    def summary_payload(self) -> dict[str, Any]:
        return {
            "model": self.cfg.get("model", "Qwen/Qwen3-4B-Instruct-2507"),
            "target_layer": int(self.cfg.get("target_layer", 20)),
            "cohorts": self.cohorts,
            "harvest": self.harvest,
            "bsf": {
                "val_fve": self.bsf.get("val_fve"),
                "live_blocks": self.bsf.get("live_blocks"),
                "live_frac": self.bsf.get("live_frac"),
                "block_orth_error": self.bsf.get("block_orth_error"),
                "train_seconds": self.bsf.get("train_seconds"),
            },
            "peel_5step": self.peel_5step,
            "compile": self.compile,
            "rule": self.rule,
            "eval": self.eval,
        }

    def inspect_trajectory(self, req: InspectTrajectoryRequest) -> dict[str, Any]:
        traj = {"goal": req.goal, "turns": req.turns}
        if not req.turns:
            raise HTTPException(400, "Trajectory must contain at least 1 turn.")
        t0 = time.perf_counter()
        scored = self.guard.score_trajectory(
            traj,
            max_turns_prefix=req.prefix_turn,
            include_details=True,
            fast_mode=False,
        )
        guard_us = (time.perf_counter() - t0) * 1e6
        hw_prob, hw_feats = self._score_handwritten(traj, prefix_turn=req.prefix_turn)
        curve = self.guard.score_trajectory_prefix_curve(traj)
        return {
            "guard_us": round(guard_us, 2),
            "pleiades": scored,
            "handwritten_prob": round(hw_prob, 5),
            "handwritten_features": {k: round(v, 4) for k, v in hw_feats.items()},
            "prefix_curve": curve,
        }


def make_traj_distill_router(rt: TrajDistillRuntime) -> APIRouter:
    router = APIRouter()

    @router.get("/traj-distill")
    def traj_distill_page():
        return FileResponse(STATIC_DIR / "traj_distill.html")

    @router.get("/api/traj-distill/summary")
    def traj_distill_summary():
        return rt.summary_payload()

    @router.post("/api/traj-distill/inspect")
    def traj_distill_inspect(req: InspectTrajectoryRequest):
        return rt.inspect_trajectory(req)

    return router


def mount_traj_distill_if_available(
    app: FastAPI,
    config_path: str | Path | None = None,
) -> TrajDistillRuntime | None:
    """Non-destructively mount Trajectory Biomarker Lab into an existing FastAPI observatory."""
    cfg_p = Path(config_path) if config_path else (ROOT / "configs" / "traj_distill_primary_4b.yaml")
    if not cfg_p.is_file():
        return None
    cfg = load_config(cfg_p)
    out = Path(cfg["out"])
    if not (out / "distilled_traj_rule.json").is_file():
        return None
    rt = TrajDistillRuntime(cfg)
    app.include_router(make_traj_distill_router(rt))
    return rt


def traj_distill_app(cfg: dict[str, Any]) -> FastAPI:
    """Standalone FastAPI app for `run_traj_distillation.py serve`."""
    app = FastAPI(title="Trajectory Biomarker Lab — Pleiades Distillation")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    rt = TrajDistillRuntime(cfg)
    app.include_router(make_traj_distill_router(rt))

    @app.get("/")
    def root_redirect():
        return FileResponse(STATIC_DIR / "traj_distill.html")

    return app
