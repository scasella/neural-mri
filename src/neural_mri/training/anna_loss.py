"""Cross-phrasing nearest-neighbour alignment with a detached, bounded FIFO."""

import math
import torch
import torch.nn.functional as F


def neighbors(layer: int, reg: list[int]) -> int:
    ratio = (layer - reg[0]) / max(1, reg[-1] - reg[0])
    return round(24 * (5 / 24) ** ratio)


def strength(step: int, steps: int, maximum: float) -> float:
    warm = max(1, round(0.15 * steps))
    if step < warm:
        return maximum * (step + 1) / warm
    progress = (step - warm + 1) / max(1, steps - warm)
    return maximum * (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)


class Alignment:
    """Per-layer projected activation memory with gradient flow only through the current batch."""

    def __init__(self, capacity: int = 192):
        self.capacity = capacity
        self.queue = {}

    def loss(
        self, layer: int, z: torch.Tensor, families: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = z.float()
        # Standardize current and FIFO in the same coordinate system at each step.
        old, old_ids = self.queue.get(layer, (z.detach()[:0], families[:0]))
        pool = torch.cat((z, old))
        labels = torch.cat((families, old_ids))
        directions = F.normalize(
            (pool - pool.mean(0)) / (pool.var(0, unbiased=False) + 1e-5).sqrt(),
            dim=-1,
            eps=1e-6,
        )
        squared_norm = directions.any(dim=-1).float()
        dist = (
            squared_norm[: len(z), None]
            + squared_norm[None, :]
            - 2 * directions[: len(z)] @ directions.T
        ).clamp_min(0)
        mask = torch.eye(len(z), len(pool), device=z.device, dtype=torch.bool)
        rank = (dist.detach() + 0.3 * (families[:, None] == labels)).masked_fill(
            mask, torch.inf
        )
        idx = rank.topk(min(k, len(pool) - 1), largest=False).indices
        weights = torch.where(families[:, None] == labels[idx], 0.25, 1.0)
        attraction = (dist.gather(1, idx) * weights).sum() / weights.sum()
        other = dist[:, : len(z)][~mask[:, : len(z)]]
        uniformity = (-2 * other).logsumexp(0) - math.log(other.numel())
        self.queue[layer] = (
            torch.cat((old, z.detach()))[-self.capacity :],
            torch.cat((old_ids, families))[-self.capacity :],
        )
        return attraction, uniformity
