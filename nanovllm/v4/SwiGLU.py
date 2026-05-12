from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SwiGLUMLPConfig:
    d_model: int
    hidden_dim: Optional[int] = None
    expansion_factor: float = 4.0
    multiple_of: int = 1
    dropout: float = 0.0
    use_bias: bool = False
    init_std: float = 0.02

    def resolved_hidden_dim(self) -> int:
        h = self.hidden_dim or int(self.expansion_factor * self.d_model)
        return ((h + self.multiple_of - 1) // self.multiple_of) * self.multiple_of
    
    
class SwiGLUMLP(nn.Module):
    """
    SwiGLU FFN.
    forward: silu(gate_proj(x)) * up_proj(x) → down_proj → dropout
    Input/Output: [B, T, d_model]
    """

    def __init__(self, config: SwiGLUMLPConfig):
        super().__init__()
        D, H, B = config.d_model, config.resolved_hidden_dim(), config.use_bias

        self.gate_proj = nn.Linear(D, H, bias=B)
        self.up_proj   = nn.Linear(D, H, bias=B)
        self.down_proj = nn.Linear(H, D, bias=B)
        self.dropout   = nn.Dropout(config.dropout)

        for m in [self.gate_proj, self.up_proj, self.down_proj]:
            nn.init.normal_(m.weight, std=config.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        gate   = F.silu(self.gate_proj(x))  # [B, T, H]
        up     = self.up_proj(x)            # [B, T, H]
        hidden = gate * up                  # [B, T, H]
        out    = self.down_proj(hidden)     # [B, T, D]
        return self.dropout(out)