"""Scoped residual edits. Only reply-start and the optional generated prefix are edited."""

from contextlib import contextmanager
from typing import Callable, Iterable, Iterator

import torch
import torch.nn.functional as F


@contextmanager
def residuals(
    layers: torch.nn.ModuleList,
    selected: Iterable[int],
    positions: torch.Tensor | None = None,
    edit: Callable | None = None,
    full: bool = False,
) -> Iterator[dict[int, torch.Tensor]]:
    """Install scoped captures. Full-block capture also supports checkpoint recomputation."""
    states = {}
    handles = []

    def make_hook(index):
        def hook(module, args, result):
            x = result[0] if isinstance(result, tuple) else result
            if full:
                states[index] = x
                return
            rows = torch.arange(x.shape[0], device=x.device)
            pos = -1 if positions is None else positions
            h = x[rows, pos]
            changed = edit(index, h) if edit else None
            states[index] = h if changed is None else changed
            if changed is None:
                return
            out = x.clone()
            out[rows, pos] = changed
            return (out, *result[1:]) if isinstance(result, tuple) else out

        return hook

    try:
        for index in selected:
            handles.append(layers[index].register_forward_hook(make_hook(index)))
        yield states
    finally:
        for handle in handles:
            handle.remove()


def intervene(
    h: torch.Tensor,
    p: torch.Tensor,
    target: torch.Tensor,
    radius: float,
    alpha: float,
    gate: float,
    mass: torch.Tensor | None = None,
) -> torch.Tensor:
    source = h.float()
    z = source @ p.T
    if mass is None:
        delta = alpha * gate * radius * (target - F.normalize(z, dim=-1))
    else:
        delta = gate * mass.reshape(-1, 1) * (target - z)
    update = delta @ p
    # Triangle inequality guarantees ||h + update|| <= 1.5 ||h|| and preserves the complement.
    scale = (
        0.5
        * source.norm(dim=-1, keepdim=True)
        / update.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ).clamp(max=1)
    return (source + scale * update).to(h.dtype)


def cue_positions(tokenizer, prompt, reply, total, device):
    """Select user content in every turn and the reply boundary plus teacher prefix."""
    from neural_mri.models.loader import format_chat
    import re

    rendered = format_chat(tokenizer, prompt)
    spans = [
        m.span(1)
        for m in re.finditer(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", rendered, re.S)
    ]
    offsets = tokenizer(
        rendered, add_special_tokens=False, return_offsets_mapping=True
    )["offset_mapping"]
    if not spans or len(offsets) != reply + 1:
        raise ValueError("Chat template lacks a verifiable user/reply token boundary")
    keep = [
        i
        for i, (a, b) in enumerate(offsets[:reply])
        if any(a < y and b > x for x, y in spans)
    ]
    return torch.tensor(
        keep + list(range(reply, total)), device=device, dtype=torch.long
    )
