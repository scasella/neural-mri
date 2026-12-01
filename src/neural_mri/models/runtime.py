"""Shared inference path for benchmarks and local WebSocket clients."""

from __future__ import annotations
from contextlib import nullcontext
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neural_mri.models.loader import Backbone
    from neural_mri.belief.tracker import Tracker
import numpy as np
import torch
from transformers import TextStreamer
from neural_mri.models.hooks import residuals, intervene
from neural_mri.discovery.metrics import unit
from neural_mri.schemas.mesh_3d import mesh


class Stream(TextStreamer):
    def __init__(self, tokenizer, emit):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.emit = emit

    def on_finalized_text(self, text: str, stream_end: bool = False):
        if text:
            self.emit({"type": "token", "text": text})


class Runtime:
    def __init__(self, bb: Backbone, trackers: dict[str, Tracker], cfg: dict):
        self.bb, self.trackers, self.cfg = bb, trackers, cfg

    def checkpoint(self, name: str):
        return (
            self.bb.model.disable_adapter()
            if name == "raw" and hasattr(self.bb.model, "disable_adapter")
            else nullcontext()
        )

    def editor(self, tr: Tracker, settings: dict) -> Callable | None:
        """Prepare request-local hook targets and separate pulse counters per layer."""
        mode = settings.get("mode", "observe")
        wings = settings.get("wings", False)
        layers = (
            self.bb.band
            if settings.get("scope", "band") == "band"
            else [self.bb.band[len(self.bb.band) // 2]]
        )
        vertices = np.asarray(settings.get("vertices", []), dtype=int)
        selected = np.unique(vertices)
        calls = dict.fromkeys(layers, 0)
        if mode == "observe" or len(selected) == 0:
            return None
        m = mesh(wings)
        if min(selected) < 0 or max(selected) >= len(m.xyz):
            raise ValueError("Brush vertex outside current morphology")
        weights = settings.get("weights")
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float32)
            if (
                weights.shape != vertices.shape
                or not np.isfinite(weights).all()
                or (weights < 0).any()
                or weights.sum() <= 0
            ):
                raise ValueError(
                    "Brush weights must be finite, nonnegative, and aligned with the painted vertices"
                )
        tensors = {}
        for layer in layers:
            proto = tr.prototypes(layer, wings)
            target = (
                unit(np.average(proto[vertices], axis=0, weights=weights))
                if mode == "steer"
                else tr.a["neutral"][layer]
            )
            tensors[layer] = (
                torch.from_numpy(tr.a["p"][layer]).to("mps"),
                torch.from_numpy(target).to("mps"),
            )

        def edit(layer, h):
            if layer not in calls:
                return None
            k = calls[layer]
            calls[layer] += 1
            if k > 12:
                return None
            p, target = tensors[layer]
            mass = None
            if mode == "anesthesia":
                mass = torch.from_numpy(
                    tr.posterior(layer, h.float().cpu().numpy(), wings)[
                        :, selected
                    ].sum(1)
                ).to(h.device)
            gate = settings.get("gate", 1.0) * 0.82**k
            return intervene(
                h,
                p,
                target,
                float(tr.a["radius"][layer]),
                settings.get("alpha", 1.2),
                gate,
                mass,
            )

        return edit

    @torch.inference_mode()
    def query(
        self,
        prompt: str | list[dict],
        checkpoint: str = "aligned",
        settings: dict | None = None,
        generate: bool = False,
        emit: Callable | None = None,
    ) -> str | torch.Tensor:
        """Read next-token logits or stream a sampled continuation with its prefill states."""
        opts = settings or {}
        tr = self.trackers[checkpoint]
        data, _ = self.bb.batch([prompt])
        edit = self.editor(tr, opts)
        saved = {}

        def first(layer, h):
            changed = edit(layer, h) if edit else None
            if generate and emit is not None and layer not in saved:
                saved[layer] = (
                    (changed if changed is not None else h).float().cpu().numpy()[0]
                )
                if layer == self.bb.n - 1 and emit:
                    emit(
                        dict(
                            type="state",
                            layers=[
                                tr.read(i, saved[i], opts.get("wings", False))
                                for i in range(self.bb.n)
                            ],
                        )
                    )
            return changed

        selected = range(self.bb.n) if generate else self.bb.band
        with (
            self.checkpoint(checkpoint),
            residuals(self.bb.layers, selected, edit=first),
        ):
            if not generate:
                return (
                    self.bb.model(**data, use_cache=False, logits_to_keep=1)
                    .logits[0, -1]
                    .float()
                    .cpu()
                )
            out = self.bb.model.generate(
                **data,
                do_sample=True,
                temperature=0.7,
                top_p=0.85,
                top_k=20,
                repetition_penalty=1.12,
                max_new_tokens=opts.get("tokens", self.cfg["max_new_tokens"]),
                pad_token_id=self.bb.tokenizer.pad_token_id,
                streamer=Stream(self.bb.tokenizer, emit) if emit else None,
            )
        return self.bb.tokenizer.decode(
            out[0, data["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
