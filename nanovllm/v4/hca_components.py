import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class HCAConfig:
    d_model: int
    n_heads: int
    head_dim: Optional[int] = None

    compression_factor: int = 16
    window_size: int = 32

    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    use_bias: bool = False

    use_rope: bool = True
    rope_theta: float = 10000.0
    rotary_dim: Optional[int] = None

    max_seq_len: int = 1024
    init_std: float = 0.02

    use_attention_sink: bool = True
    use_grouped_output_projection: bool = True
    output_projection_groups: Optional[int] = None



class HCATokenCompressor(nn.Module):
    def __init__(self, compression_factor: int, head_dim: int, init_std: float = 0.02):
        super().__init__()
        self.m = compression_factor
        self.compression_bias = nn.Parameter(torch.empty(compression_factor, head_dim))
        nn.init.normal_(self.compression_bias, std=init_std)


    def forward(self, C, Z, attention_mask=None, start_pos=0):
        # C, Z: [B, T, Dh]
        B, T, Dh = C.shape
        S = math.ceil(T / self.m)

        blocks, valids, positions = [], [], []

        for i in range(S):
            s, e = i * self.m, min((i + 1) * self.m, T)

            scores = Z[:, s:e] + self.compression_bias[:e-s].to(C.device, Z.dtype)
            mask = attention_mask[:, s:e] if attention_mask is not None else None

            weights, block_valid = self._softmax(scores, mask)

            comp = (weights * C[:, s:e]).sum(dim=1)                          # [B, Dh]
            comp = torch.where(block_valid[:, None], comp, torch.zeros_like(comp))

            blocks.append(comp)
            valids.append(block_valid)
            positions.append(start_pos + e - 1)

        return (
            torch.stack(blocks,  dim=1),                                     # [B, S, Dh]
            torch.stack(valids,  dim=1),                                     # [B, S]
            torch.tensor(positions, device=C.device, dtype=torch.long),      # [S]
        )
    
    def _softmax(self, scores, valid):
        # scores: [B, m, Dh]   valid: [B, m] or None
        if valid is None:
            block_valid = torch.ones(scores.shape[0], device=scores.device, dtype=torch.bool)
            return F.softmax(scores.float(), dim=1).to(scores.dtype), block_valid

        valid = valid.bool()
        block_valid = valid.any(dim=1)

        weights = F.softmax(
            scores.masked_fill(~valid[:, :, None], torch.finfo(scores.dtype).min).float(),
            dim=1
        ).to(scores.dtype) * valid[:, :, None]

        denom = weights.sum(dim=1, keepdim=True)
        weights = torch.where(denom > 0, weights / denom.clamp_min(torch.finfo(weights.dtype).tiny), torch.zeros_like(weights))

        return weights, block_valid


class GroupedOutputProjection(nn.Module):
    def __init__(self, n_heads, head_dim, num_groups, bias=False, init_std=0.02):
        super().__init__()
        assert n_heads % num_groups == 0
        self.n_heads        = n_heads
        self.head_dim       = head_dim
        self.heads_per_group = n_heads // num_groups
        self.group_dim      = self.heads_per_group * head_dim

        self.projs = nn.ModuleList([
            nn.Linear(self.group_dim, self.group_dim, bias=bias)
            for _ in range(num_groups)
        ])
        for p in self.projs:
            nn.init.normal_(p.weight, std=init_std)

    def forward(self, x):
        # x: [B, T, H, Dh]
        B, T, _, _ = x.shape

        outputs = []
        for g, proj in enumerate(self.projs):
            h_start = g * self.heads_per_group
            h_end   = (g + 1) * self.heads_per_group
            x_g = x[:, :, h_start:h_end, :]         # [B, T, heads_per_group, Dh]
            x_g = x_g.reshape(B, T, self.group_dim) # [B, T, group_dim]
            outputs.append(proj(x_g))               # [B, T, group_dim]
            
        return torch.cat(outputs, dim=-1)  # [B, T, H*Dh]
