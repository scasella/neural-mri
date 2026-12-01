"""Train LoRA and retracted frames with reply-start geometry and control KL."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neural_mri.models.loader import Backbone
import json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from peft import PeftModel
from neural_mri.models.subspace import Frames, attach
from neural_mri.models.hooks import residuals
from neural_mri.schemas.stimuli_body import PARTS, CONTROLS, cue
from neural_mri.training.anna_loss import Alignment, neighbors, strength


def read_adapter(bb: Backbone, cfg: dict) -> Frames:
    """Attach a saved adapter and restore its trainable subspace parameters."""
    bb.model = PeftModel.from_pretrained(bb.model, cfg["out"] / "adapter").eval()
    frames = Frames(bb.reg, bb.width).to("mps")
    frames.load_state_dict(load_file(cfg["out"] / "frames.safetensors"))
    return frames.eval()


def train(bb: Backbone, cfg: dict) -> None:
    """Optimize task, alignment, uniformity, ownership and general-prompt KL losses."""
    base = np.load(cfg["out"] / "raw.npz")
    rng = np.random.default_rng(cfg["seed"])
    ctrl = CONTROLS[:4]
    control_inputs = [bb.batch([q])[0] for q, _ in ctrl]
    with torch.no_grad():
        teacher = [
            bb.model(**x, logits_to_keep=1, use_cache=False)
            .logits[:, -1]
            .float()
            .softmax(-1)
            .detach()
            for x in control_inputs
        ]
    attach(bb)
    frames = Frames(bb.reg, bb.width)
    with torch.no_grad():
        for layer in bb.reg:
            rows = np.vstack((base["p"][layer], base["own"][layer]))
            if base["own_slope"][layer] < 0:
                rows[-1] *= -1
            frames.weight[str(layer)].copy_(torch.from_numpy(rows))
    frames.to("mps")
    trainables = [p for p in bb.model.parameters() if p.requires_grad] + list(
        frames.parameters()
    )
    optimizer = torch.optim.AdamW(trainables, lr=cfg["lr"], foreach=False)
    # Checkpoint decoder blocks so batch 16 fits alongside the 4B base.
    bb.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    bb.model.train()
    fifo = Alignment()
    logs = []
    for step in range(cfg["steps"]):
        # Matched places and ownership across two phrasings give the batch meaningful neighbors.
        rows = []
        for i in range(cfg["batch"] // 2):
            part = str(rng.choice(PARTS))
            s = float(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]))
            f, g = rng.choice(6, 2, replace=False)
            owner = int(rng.integers(2))
            rows.extend((cue(part, s, int(f), owner), cue(part, s, int(g), 1 - owner)))
        fam = torch.tensor([r.family for r in rows], device="mps")
        owns = torch.tensor(
            [2 * r.own - 1 for r in rows], device="mps", dtype=torch.float32
        )
        answers = [r.part.replace("_", " ") + bb.tokenizer.eos_token for r in rows]
        data, pos = bb.batch([r.text for r in rows], answers)
        keep = int((data["input_ids"].shape[1] - pos).max())
        with residuals(bb.layers, bb.reg, full=True) as blocks:
            logits = (
                bb.model(**data, use_cache=False, logits_to_keep=keep)
                .logits[:, :-1]
                .float()
            )
        hidden = {
            layer: x[torch.arange(len(pos), device=pos.device), pos]
            for layer, x in blocks.items()
        }
        blocks.clear()
        labels = data["input_ids"][:, 1 - keep :].clone()
        offsets = torch.arange(1 - keep, 0, device="mps") + data["input_ids"].shape[1]
        labels.masked_fill_(offsets[None, :] <= pos[:, None], -100)
        task = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.flatten())
        terms = []
        for layer in bb.reg:
            p, u = frames(layer)
            h = hidden[layer].float()
            # Within-family residual means retain the overall batch offset; singletons use
            # the pooled mean so their individual place signal is preserved.
            z = h @ p.T
            centered = z.clone()
            for f in sorted({r.family for r in rows}):
                sel = fam == f
                if sum(r.family == f for r in rows) > 1:
                    centered[sel] = z[sel] - z[sel].mean(0) + z.mean(0)
            pull, uniform = fifo.loss(layer, centered, fam, neighbors(layer, bb.reg))
            ownership = F.relu(1 - owns * ((h - h.mean(0)) @ u)).mean()
            terms.append(
                strength(step, cfg["steps"], cfg["lambda_max"]) * pull
                + cfg["uniformity"] * uniform
                + cfg["ownership"] * ownership
            )
        objective = task + torch.stack(terms).mean()
        objective.backward()
        c = step % len(ctrl)
        logq = (
            bb.model(**control_inputs[c], use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
            .log_softmax(-1)
        )
        kl = F.kl_div(logq, teacher[c], reduction="batchmean")
        (cfg["anchor_kl"] * kl).backward()
        norm = torch.nn.utils.clip_grad_norm_(trainables, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        logs.append(
            dict(
                step=step + 1,
                task=task.item(),
                kl=kl.item(),
                objective=objective.item(),
                grad_norm=norm.item(),
            )
        )
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == cfg["steps"]:
            print(json.dumps(logs[-1]), flush=True)
            (cfg["out"] / "training.json").write_text(json.dumps(logs, allow_nan=False))
    bb.model.gradient_checkpointing_disable()
    bb.model.eval().save_pretrained(cfg["out"] / "adapter", safe_serialization=True)
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in frames.state_dict().items()},
        cfg["out"] / "frames.safetensors",
    )
