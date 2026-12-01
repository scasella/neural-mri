"""A single signed frame per block, a low-rank write gate and scoped token hooks."""

from contextlib import contextmanager

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

SLICES = {
    "body": slice(0, 8),
    "world": slice(9, 14),
    "agent": slice(14, 19),
    "epi": slice(19, 24),
}


def retract(weight):
    q, r = torch.linalg.qr(weight.float().T.cpu(), mode="reduced")
    return (q * torch.where(r.diagonal() < 0, -1.0, 1.0)).T.to(weight.device)


class Bank(nn.Module):
    def __init__(self, reg, band, rows, centers, radial):
        super().__init__()
        self.reg, self.band = list(reg), list(band)
        self.weights = nn.ParameterDict(
            {
                str(layer): nn.Parameter(torch.as_tensor(rows[layer]).float().clone())
                for layer in reg
            }
        )
        self.gains = nn.ParameterDict(
            {str(layer): nn.Parameter(torch.zeros(25)) for layer in band}
        )
        self.register_buffer("centers", torch.as_tensor(centers).float())
        self.log_radial = nn.Parameter(
            torch.as_tensor(radial).float().clamp_min(0.001).log()
        )

    def frames(self):
        return {layer: retract(self.weights[str(layer)]) for layer in self.reg}

    def gate(self, layer, h, q):
        z = h.float() @ q.T
        return (
            h.float() + ((z - self.centers[layer]) * self.gains[str(layer)].tanh()) @ q
        ).to(h.dtype)


def attach(bb):
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "down_proj"],
        layers_pattern="layers",
        layers_to_transform=list(range(bb.band[-1] + 1)),
    )
    bb.model = get_peft_model(bb.model, lora)


@contextmanager
def token_hooks(bb, layers, start, function):
    """Hook the reply-start through end of prefix, preserving tuple block outputs."""
    handles = []

    def hook_for(layer):
        def hook(_, args, result):
            x = result[0] if isinstance(result, tuple) else result
            indexed = isinstance(start, torch.Tensor)
            h = x.index_select(1, start) if indexed else x[:, start:, :]
            replacement = function(layer, h)
            if replacement is None:
                return None
            out = (
                x.index_copy(1, start, replacement)
                if indexed
                else torch.cat((x[:, :start, :], replacement), dim=1)
            )
            return (out, *result[1:]) if isinstance(result, tuple) else out

        return hook

    try:
        for layer in layers:
            handles.append(bb.layers[layer].register_forward_hook(hook_for(layer)))
        yield
    finally:
        for handle in handles:
            handle.remove()


class ManifoldReadoutGate(nn.Module):
    """Only the ball state and its null coordinate enter this bridge."""

    def __init__(self, dimensions, width):
        super().__init__()
        self.down = nn.Linear(dimensions + 1, 32, bias=False)
        self.up = nn.Linear(32, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, w, r):
        return self.up(torch.nn.functional.silu(self.down(torch.cat((w, 1 - r), -1))))


class BridgeBank(Bank):
    def __init__(self, reg, band, rows, centers, radial):
        super().__init__(reg, band, rows, centers, radial)
        self.bridges = nn.ModuleDict(
            {
                f"{layer}_{name}": ManifoldReadoutGate(
                    sl.stop - sl.start, rows.shape[-1]
                )
                for layer in band
                for name, sl in SLICES.items()
            }
        )

    def bridge(self, layer, h, q):
        from neural_mri.models.unit_ball import ball

        z = h.float() @ q.T
        contributions = []
        for j, (name, sl) in enumerate(SLICES.items()):
            tau, slope = self.log_radial[layer, j].clamp(-8, 9).exp()
            r, _, w = ball(z[..., sl], self.centers[layer, sl], tau, slope)
            contributions.append(self.bridges[f"{layer}_{name}"](w, r))
        return (h.float() + sum(contributions) / len(self.band)).to(h.dtype)

    def gate(self, layer, h, q):
        return self.bridge(layer, super().gate(layer, h, q), q)
