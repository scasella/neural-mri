"""Semi-orthogonal place frames and an independent ownership row."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neural_mri.models.loader import Backbone
import torch
from peft import LoraConfig, get_peft_model
from torch import nn


class Frames(nn.Module):
    """A learned place frame and one orthogonal ownership row per selected block."""

    def __init__(self, layers: list[int], width: int, m: int = 8):
        super().__init__()
        if not 1 <= m <= min(16, width - 1):
            raise ValueError("Invalid subspace width")
        self.weight = nn.ParameterDict(
            {str(i): nn.Parameter(torch.randn(m + 1, width) * 0.02) for i in layers}
        )

    def forward(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weight[str(layer)].float()
        # Thin QR is small on CPU and has a full autograd path through both copies.
        q, r = torch.linalg.qr(w.T.cpu(), mode="reduced")
        signs = torch.where(r.diag() < 0, -1.0, 1.0)
        rows = (q * signs).T.to(w.device)
        return rows[:-1], rows[-1]


def attach(backbone: Backbone) -> None:
    """Install trainable adapters through the final causal-band layer."""
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(max(backbone.band) + 1)),
        layers_pattern="layers",
    )
    backbone.model = get_peft_model(backbone.model, cfg)
