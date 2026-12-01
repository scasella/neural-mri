"""FastAPI backend for the Belief Kinematics Lab interactive observatory view.

Provides:
  - GET  /belief-kinematics              -> Interactive Belief Kinematics Lab UI
  - GET  /api/belief-kinematics/summary  -> Cohorts, Platonic alignment, 3 Cognitive Laws, 5 Peels + kappa(x), 7-Model Benchmark & UI presets
  - POST /api/belief-kinematics/inspect  -> Live < 200 us pure-stdlib single-argument or Same-OP pair kinematic inspection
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
from pydantic import BaseModel, Field

from neural_mri.belief_kinematics import ROOT, load_config, read_json
from neural_mri.belief_kinematics.kinematic_grammar import (
    TAN2016_BASELINE_FEATURES,
    extract_tan2016_baseline,
)
from neural_mri.belief_kinematics.sentence_aligner import clean_reddit_text, split_sentences
from neural_mri.belief_kinematics.standalone_persuasion_rule import (
    load_standalone_persuasion_rule,
)

STATIC_DIR = Path(__file__).resolve().parents[1] / "server" / "static"


class InspectArgumentRequest(BaseModel):
    op_text: str = Field(..., min_length=5, max_length=12000)
    reply_a: str = Field(..., min_length=5, max_length=12000)
    reply_b: str | None = Field(default=None, max_length=12000)


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


class BeliefKinematicsRuntime:
    """Serves precomputed Platonic Belief Kinematics artifacts + < 200 us zero-AI scorer."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.out = Path(cfg["out"])
        self.rule = load_standalone_persuasion_rule(self.out / "distilled_persuasion_rule.json")
        self.rule_spec = read_json(self.out / "distilled_persuasion_rule.json")
        self.tan_model = (
            read_json(self.out / "locked_tan2016_baseline.json")
            if (self.out / "locked_tan2016_baseline.json").is_file()
            else {}
        )
        self.cohorts = (
            read_json(self.out / "cohorts_summary.json")
            if (self.out / "cohorts_summary.json").is_file()
            else {}
        )
        self.harvest = (
            read_json(self.out / "dual_harvest_summary.json")
            if (self.out / "dual_harvest_summary.json").is_file()
            else {}
        )
        self.platonic = (
            read_json(self.out / "platonic_bsf_summary.json")
            if (self.out / "platonic_bsf_summary.json").is_file()
            else {}
        )
        self.peel_laws = (
            read_json(self.out / "peel_and_laws_summary.json")
            if (self.out / "peel_and_laws_summary.json").is_file()
            else {}
        )
        self.eval = (
            read_json(self.out / "external_eval_summary.json")
            if (self.out / "external_eval_summary.json").is_file()
            else {}
        )
        pw_path = ROOT / "artifacts" / "belief_kinematics_platonic_test" / "platonic_whitebox_summary.json"
        self.platonic_whitebox = read_json(pw_path) if pw_path.is_file() else {}

    def _score_tan2016(self, op_text: str, reply_text: str, sents: list[str]) -> tuple[float, dict[str, float]]:
        feats = extract_tan2016_baseline(op_text, reply_text, sents)
        if not self.tan_model:
            return 0.0, feats
        mu = self.tan_model["scaler_mean"]
        sc = self.tan_model["scaler_scale"]
        w = self.tan_model["weights"]
        logit = 0.0
        for i, k in enumerate(TAN2016_BASELINE_FEATURES):
            s = sc[i] if abs(sc[i]) > 1e-12 else 1.0
            logit += ((feats[k] - mu[i]) / s) * w[i]
        return logit, feats

    def summary_payload(self) -> dict[str, Any]:
        # Slim platonic pairs for crisp UI payload (top 40 aligned blocks)
        plat_raw = self.platonic.get("platonic", {})
        plat_slim = {
            k: v for k, v in plat_raw.items() if k not in ("platonic_pairs", "non_platonic_blocks_a")
        }
        plat_slim["top_pairs"] = [
            {
                "block_a": r["block_a"],
                "block_b": r["block_b"],
                "rho_act_val": r["rho_act_val"],
                "subspace_cos_val": r["subspace_cos_val"],
                "subspace_z_val": r["subspace_z_val"],
                "p_sub_val": r["p_sub_val"],
                "n_coactive_val": r["n_coactive_val"],
            }
            for r in plat_raw.get("platonic_pairs", [])[:40]
        ]

        return {
            "cohorts": self.cohorts,
            "harvest": self.harvest,
            "topic_cancellation": self.platonic.get("topic_cancellation", {}),
            "bsf_qwen": self.platonic.get("bsf_qwen", {}),
            "bsf_granite": self.platonic.get("bsf_granite", {}),
            "platonic": plat_slim,
            "teachers": self.peel_laws.get("teachers", {}),
            "laws": self.peel_laws.get("laws", {}),
            "platonic_peels": self.peel_laws.get("platonic_peels", {}),
            "ui_polar_traces": self.peel_laws.get("ui_polar_traces", []),
            "bound_platonic_peels": self.eval.get("bound_platonic_peels", []),
            "rule": self.rule_spec,
            "formula": self.rule.formula_string(),
            "benchmark": self.eval.get("benchmark", {}),
            "comparisons": self.eval.get("comparisons", {}),
            "teacher_excess_retention": self.eval.get("teacher_excess_retention", {}),
            "zero_torch_subprocess": self.eval.get("zero_torch_subprocess", {}),
            "ui_optima_presets": self.eval.get("ui_optima_presets", []),
            "platonic_whitebox": self.platonic_whitebox,
        }

    def inspect_arguments(self, req: InspectArgumentRequest) -> dict[str, Any]:
        op_clean = clean_reddit_text(req.op_text, keep_formatting=True)
        ra_clean = clean_reddit_text(req.reply_a, keep_formatting=True)
        sents_a = split_sentences(ra_clean)
        if not sents_a:
            raise HTTPException(400, "Reply A must contain at least one substantive sentence.")

        t0 = time.perf_counter()
        scored_a = self.rule.score_argument(op_clean, sentences=sents_a, include_details=True)
        us_a = (time.perf_counter() - t0) * 1e6
        curve_a = self.rule.score_prefix_curve(op_clean, sents_a)
        tan_a, tan_feats_a = self._score_tan2016(op_clean, ra_clean, sents_a)

        out: dict[str, Any] = {
            "scorer_us": round(us_a, 2),
            "argument_a": {
                "kinematics": scored_a,
                "prefix_curve": curve_a,
                "tan2016_logit": round(tan_a, 4),
                "tan2016_features": {k: round(v, 4) for k, v in tan_feats_a.items()},
            },
        }

        if req.reply_b and req.reply_b.strip():
            rb_clean = clean_reddit_text(req.reply_b, keep_formatting=True)
            sents_b = split_sentences(rb_clean)
            if sents_b:
                t1 = time.perf_counter()
                scored_b = self.rule.score_argument(op_clean, sentences=sents_b, include_details=True)
                us_b = (time.perf_counter() - t1) * 1e6
                curve_b = self.rule.score_prefix_curve(op_clean, sents_b)
                tan_b, tan_feats_b = self._score_tan2016(op_clean, rb_clean, sents_b)
                margin = float(scored_a["logit"]) - float(scored_b["logit"])
                out["scorer_us"] = round(0.5 * (us_a + us_b), 2)
                out["argument_b"] = {
                    "kinematics": scored_b,
                    "prefix_curve": curve_b,
                    "tan2016_logit": round(tan_b, 4),
                    "tan2016_features": {k: round(v, 4) for k, v in tan_feats_b.items()},
                }
                out["comparison"] = {
                    "kinematics_margin": round(margin, 4),
                    "kinematics_win_prob_a": round(_sigmoid(margin), 4),
                    "kinematics_winner": "A" if margin > 0 else ("B" if margin < 0 else "tie"),
                    "tan2016_margin": round(tan_a - tan_b, 4),
                    "tan2016_winner": "A" if tan_a > tan_b else ("B" if tan_a < tan_b else "tie"),
                }
        return out


def make_belief_kinematics_router(rt: BeliefKinematicsRuntime) -> APIRouter:
    router = APIRouter()

    @router.get("/belief-kinematics")
    def belief_kinematics_page():
        return FileResponse(STATIC_DIR / "belief_kinematics.html")

    @router.get("/api/belief-kinematics/summary")
    def belief_kinematics_summary():
        return rt.summary_payload()

    @router.get("/api/belief-kinematics/platonic-whitebox")
    def belief_kinematics_platonic_whitebox():
        return rt.platonic_whitebox

    @router.post("/api/belief-kinematics/inspect")
    def belief_kinematics_inspect(req: InspectArgumentRequest):
        return rt.inspect_arguments(req)

    return router


def mount_belief_kinematics_if_available(
    app: FastAPI,
    config_path: str | Path | None = None,
) -> BeliefKinematicsRuntime | None:
    """Non-destructively mount Belief Kinematics Lab into an existing FastAPI observatory."""
    cfg_p = Path(config_path) if config_path else (ROOT / "configs" / "belief_kinematics_primary.yaml")
    if not cfg_p.is_file():
        return None
    cfg = load_config(cfg_p)
    out = Path(cfg["out"])
    if not (out / "distilled_persuasion_rule.json").is_file():
        return None
    rt = BeliefKinematicsRuntime(cfg)
    app.include_router(make_belief_kinematics_router(rt))
    return rt


def belief_kinematics_app(cfg: dict[str, Any]) -> FastAPI:
    """Standalone FastAPI app for `run_belief_kinematics.py serve`."""
    app = FastAPI(title="Belief Kinematics Lab — Platonic Kinematics of Belief Revision")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    rt = BeliefKinematicsRuntime(cfg)
    app.include_router(make_belief_kinematics_router(rt))

    @app.get("/")
    def root_redirect():
        return FileResponse(STATIC_DIR / "belief_kinematics.html")

    return app
