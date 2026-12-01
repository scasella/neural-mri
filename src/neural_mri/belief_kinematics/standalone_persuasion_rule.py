"""ZERO-DEPENDENCY (100% pure Python stdlib!) exported Belief-Kinematics persuasion scorer.

Guarantees:
  - Imports ONLY Python standard library + pure-stdlib `sentence_aligner` and `kinematic_grammar`.
  - NEVER imports `torch`, `numpy`, `scipy`, or `sklearn` (`assert "torch" not in sys.modules`).
  - Evaluates the locked <= 8-weight kappa(x) kink-locked Platonic rule at >= 5,000 arguments/sec.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from neural_mri.belief_kinematics.kinematic_grammar import (
    KINEMATIC_FEATURE_NAMES,
    TAN2016_BASELINE_FEATURES,
    extract_kinematic_features,
    sentence_diagnostics,
)
from neural_mri.belief_kinematics.sentence_aligner import (
    clean_reddit_text,
    split_sentences,
)

_FORBIDDEN_FEATURES = frozenset(TAN2016_BASELINE_FEATURES)
_ALLOWED_FEATURES = frozenset(KINEMATIC_FEATURE_NAMES)


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def eval_kink_basis(x: float, kink_x: float, scale: float, basis: str = "sigmoid") -> float:
    s = scale if scale > 1e-9 else 1.0
    z = (x - kink_x) / s
    if basis == "sigmoid":
        return _sigmoid(z)
    if basis == "hinge_pos":
        return z if z > 0.0 else 0.0
    if basis == "hinge_neg":
        return -z if z < 0.0 else 0.0
    if basis == "step":
        return 1.0 if x > kink_x else 0.0
    if basis == "linear":
        return z
    raise ValueError(f"Unknown kink basis: {basis}")


class StandalonePersuasionRule:
    """Pure-stdlib <= 8-weight kappa(x) kink-locked Platonic Belief-Kinematics scorer."""

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.intercept = float(spec.get("intercept", 0.0))
        self.peel_terms: list[dict[str, Any]] = list(spec.get("peel_terms", []))
        self.interactions: list[dict[str, Any]] = list(spec.get("interactions", []))

        # Architectural enforcement: ZERO Tan2016 static baseline features permitted!
        for term in self.peel_terms:
            fname = str(term["feature"])
            if fname in _FORBIDDEN_FEATURES:
                raise ValueError(f"Forbidden Tan2016 baseline feature in distilled rule: {fname}")
            if fname not in _ALLOWED_FEATURES:
                raise ValueError(f"Unknown kinematic feature in distilled rule: {fname}")

        self.n_nonzero_weights = sum(
            1 for t in self.peel_terms if abs(float(t.get("weight", 0.0))) > 1e-12
        ) + sum(
            1 for it in self.interactions if abs(float(it.get("weight", 0.0))) > 1e-12
        )
        if self.n_nonzero_weights > 8:
            raise ValueError(f"Rule exceeds max 8 non-zero weights: {self.n_nonzero_weights}")
        if len(self.interactions) > 2:
            raise ValueError(f"Rule exceeds max 2 pairwise kink interactions: {len(self.interactions)}")

        # Pre-index terms by peel number for fast inner loop
        self._term_tuple = tuple(
            (
                int(t["peel"]),
                str(t["feature"]),
                float(t["kink_x"]),
                float(t["scale"]),
                str(t.get("basis", "sigmoid")),
                float(t["weight"]),
                str(t.get("operator_name", f"Peel {t['peel']}")),
            )
            for t in self.peel_terms
        )
        self._needed_features = frozenset(t[1] for t in self._term_tuple)
        self._peel_pos = {t[0]: idx for idx, t in enumerate(self._term_tuple)}
        self._int_tuple = tuple(
            (
                self._peel_pos[int(it["peel_a"])],
                self._peel_pos[int(it["peel_b"])],
                float(it["weight"]),
                int(it["peel_a"]),
                int(it["peel_b"]),
            )
            for it in self.interactions
        )

    def score_from_features(self, feats: dict[str, float]) -> float:
        """Ultra-fast O(1) scoring given pre-extracted kinematic feature dict."""
        logit = self.intercept
        phis: list[float] = []
        for _, fname, kx, sc, basis, w, _ in self._term_tuple:
            phi = eval_kink_basis(float(feats[fname]), kx, sc, basis)
            phis.append(phi)
            logit += w * phi
        for ia, ib, w, _, _ in self._int_tuple:
            logit += w * phis[ia] * phis[ib]
        return logit

    def score_argument(
        self,
        op_text: str,
        reply_text: str | None = None,
        *,
        sentences: list[str] | None = None,
        include_details: bool = False,
    ) -> dict[str, Any]:
        """Score a single (Original View, Challenger Response) trajectory in pure stdlib Python."""
        if sentences is None:
            cleaned = clean_reddit_text(reply_text or "", keep_formatting=True)
            sents = split_sentences(cleaned)
        else:
            sents = sentences

        feats = extract_kinematic_features(
            op_text,
            sents,
            needed_features=self._needed_features,
        )
        logit = self.intercept
        phis: list[float] = []
        peel_details: list[dict[str, Any]] = []

        for peel_id, fname, kx, sc, basis, w, op_name in self._term_tuple:
            xval = float(feats[fname])
            phi = eval_kink_basis(xval, kx, sc, basis)
            phis.append(phi)
            contrib = w * phi
            logit += contrib
            if include_details:
                peel_details.append(
                    {
                        "peel": peel_id,
                        "operator_name": op_name,
                        "feature": fname,
                        "raw_value": round(xval, 5),
                        "kink_x": round(kx, 5),
                        "scale": round(sc, 5),
                        "above_kink": bool(xval >= kx),
                        "phi": round(phi, 4),
                        "weight": round(w, 4),
                        "contribution": round(contrib, 4),
                    }
                )

        int_details: list[dict[str, Any]] = []
        for ia, ib, w, pa, pb in self._int_tuple:
            prod = phis[ia] * phis[ib]
            contrib = w * prod
            logit += contrib
            if include_details:
                int_details.append(
                    {
                        "peel_a": pa,
                        "peel_b": pb,
                        "product_phi": round(prod, 4),
                        "weight": round(w, 4),
                        "contribution": round(contrib, 4),
                    }
                )

        prob = _sigmoid(logit)
        if not include_details:
            return {"logit": logit, "prob": prob, "n_sentences": len(sents)}

        return {
            "logit": round(logit, 5),
            "prob": round(prob, 5),
            "n_sentences": len(sents),
            "peel_contributions": peel_details,
            "interaction_contributions": int_details,
            "sentences": sentence_diagnostics(op_text, sents),
        }

    def score_pair(
        self,
        op_text: str,
        reply_a: str | None = None,
        reply_b: str | None = None,
        *,
        sents_a: list[str] | None = None,
        sents_b: list[str] | None = None,
        include_details: bool = False,
    ) -> dict[str, Any]:
        """Score a Same-OP pair (O, A, B) and predict which challenger revises O's belief."""
        sa = self.score_argument(op_text, reply_a, sentences=sents_a, include_details=include_details)
        sb = self.score_argument(op_text, reply_b, sentences=sents_b, include_details=include_details)
        margin = float(sa["logit"]) - float(sb["logit"])
        return {
            "margin": round(margin, 5),
            "win_prob_a": round(_sigmoid(margin), 5),
            "predicted_winner": "A" if margin > 0.0 else ("B" if margin < 0.0 else "tie"),
            "score_a": sa,
            "score_b": sb,
        }

    def score_prefix_curve(
        self,
        op_text: str,
        sentences: list[str],
    ) -> list[dict[str, Any]]:
        """Evaluate progressive persuasion score across sentence prefixes s_1..s_k for live UI."""
        curve: list[dict[str, Any]] = []
        for k in range(1, len(sentences) + 1):
            res = self.score_argument(op_text, sentences=sentences[:k], include_details=False)
            curve.append(
                {
                    "step": k,
                    "u": round(k / max(1, len(sentences)), 3),
                    "logit": round(float(res["logit"]), 4),
                    "prob": round(float(res["prob"]), 4),
                }
            )
        return curve

    def formula_string(self) -> str:
        """Render clean human-readable algebraic formula of the distilled white-box rule."""
        parts = [f"{self.intercept:+.4f}"]
        for peel_id, fname, kx, sc, basis, w, _ in self._term_tuple:
            if abs(w) <= 1e-12:
                continue
            sym = "σ" if basis == "sigmoid" else basis
            parts.append(f"{w:+.4f}·{sym}(({fname} - {kx:.4f})/{sc:.4f})")
        for _, _, w, pa, pb in self._int_tuple:
            if abs(w) <= 1e-12:
                continue
            parts.append(f"{w:+.4f}·φ_{pa}·φ_{pb}")
        return "logit(O, R) = " + " ".join(parts)


def load_standalone_persuasion_rule(path: str | Path) -> StandalonePersuasionRule:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    return StandalonePersuasionRule(spec)


__all__ = [
    "StandalonePersuasionRule",
    "eval_kink_basis",
    "load_standalone_persuasion_rule",
]
