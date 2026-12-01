"""Radial salience and an explicit origin for an angular concept atlas."""

import math

import torch
import torch.nn.functional as F


def ball(z, center, threshold, slope):
    u = z.float() - center
    rho = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    r = torch.sigmoid(slope * (rho - threshold)).clamp(1e-7, 1 - 1e-6)
    direction = u / (rho + 1e-6)
    return r, direction, r * direction


def posterior(
    r,
    direction,
    prototypes,
    temperature=12.0,
    null_temperature=6.5,
    r0=0.45,
    compensate=True,
):
    active = temperature * r * (direction @ F.normalize(prototypes, dim=-1).T)
    prob = torch.cat(
        (
            (math.log(active.shape[-1]) if compensate else 0.0)
            + null_temperature * (r0 - r),
            active,
        ),
        -1,
    ).softmax(-1)
    conditional = active.softmax(-1)
    entropy = -(conditional * conditional.clamp_min(1e-12).log()).sum(-1) / math.log(
        active.shape[-1]
    )
    return prob, entropy * (1 - prob[..., 0])
