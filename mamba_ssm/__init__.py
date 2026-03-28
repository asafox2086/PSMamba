import torch
from torch import nn


class Mamba(nn.Module):
    """Fallback Mamba implementation for environments without mamba-ssm/triton.

    This keeps the same input/output shape but uses a lightweight projection.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, **kwargs):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        # x: (batch, length, d_model)
        return self.proj(x)
