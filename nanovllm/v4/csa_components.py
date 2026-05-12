
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CSAConfig:
    d_model: int
    n_heads: int
    head_dim: Optional[int] = None

    compression_factor: int = 8
    top_k: int = 8
    window_size: int = 32

    indexer_dim: int = 32
    n_indexer_heads: int = 2
    query_compression_dim: Optional[int] = None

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
    use_indexer_score_bias: bool = False   # 保留第 0 个 token（attention sink）
    use_separate_local_kv: bool = True    # 局部和全局的 KV 分开维护


def safe_masked_softmax(scores, allowed_mask, dim=-1):
    if allowed_mask.dtype != torch.bool:
        allowed_mask = allowed_mask.bool()
        
    masked_scores = scores.masked_fill(~allowed_mask, torch.finfo(scores.dtype).min)
    
    weights = F.softmax(masked_scores.float(), dim=dim).to(scores.dtype)
    weights = weights * allowed_mask.to(weights.dtype)

    denom = weights.sum(dim=dim, keepdim=True)
    weights = torch.where(denom > 0, weights / denom.clamp_min(torch.finfo(weights.dtype).tiny), torch.zeros_like(weights))
    return weights


class GroupedOutputProjection(nn.Module):
    def __init__(self, n_heads, head_dim, num_groups, bias=False, init_std=0.02):
        super().__init__()
        assert n_heads % num_groups == 0
        
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.num_groups = num_groups
        self.heads_per_group = n_heads // num_groups
        self.group_dim = self.heads_per_group * head_dim

        self.projs = nn.ModuleList([
            nn.Linear(self.group_dim, self.group_dim, bias=bias)
            for _ in range(num_groups)
        ])

        for proj in self.projs:
            nn.init.normal_(proj.weight, std=init_std)
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)

    def forward(self, x):
        # x: [B, T, H, Dh]
        B, T, H, Dh = x.shape

        outputs = []
        for g, proj in enumerate(self.projs):
            x_g = x[:, :, g * self.heads_per_group : (g+1) * self.heads_per_group, :]
            x_g = x_g.reshape(B, T, self.group_dim)
            outputs.append(proj(x_g))

        return torch.cat(outputs, dim=-1)  # [B, T, H*Dh]



class CSAOverlappedCompressor(nn.Module):
    def __init__(self, compression_factor: int, dim: int, init_std: float = 0.02):
        super().__init__()
        self.m = compression_factor
        self.dim = dim

        self.bias_a = nn.Parameter(torch.empty(compression_factor, dim))
        self.bias_b = nn.Parameter(torch.empty(compression_factor, dim))

        nn.init.normal_(self.bias_a, std=init_std)
        nn.init.normal_(self.bias_b, std=init_std)

    def forward(self, C_a, C_b, Z_a, Z_b, attention_mask=None, position_ids=None, start_pos=0):
        # C_a, C_b, Z_a, Z_b: [B, T, D]
        # attention_mask [B, T]
        
        B, T, D = C_a.shape
        m = self.m
        S = math.ceil(T / m)
        comp_blocks, valid_blocks = [], []
        
        for i in range(S):
            # A 分支：当前块
            a_s, a_e = i * m, min((i + 1) * m, T) # [B, m, D]
            A_tok = C_a[:, a_s:a_e]
            A_scr = Z_a[:, a_s:a_e] + self.bias_a[:a_e - a_s].to(C_a.device, Z_a.dtype)
            mask_a = attention_mask[:, a_s:a_e] if attention_mask is not None else None

            # B 分支：上一块（i=0 时为空）
            if i == 0:
                B_tok = C_b.new_zeros(B, 0, D)
                B_scr = Z_b.new_zeros(B, 0, D)
                mask_b = attention_mask.new_zeros(B, 0) if attention_mask is not None else None
            else:
                b_s, b_e = (i - 1) * m, i * m
                B_tok = C_b[:, b_s:b_e]
                B_scr = Z_b[:, b_s:b_e] + self.bias_b[:b_e - b_s].to(C_b.device, Z_b.dtype)
                mask_b = attention_mask[:, b_s:b_e] if attention_mask is not None else None

            tokens = torch.cat([A_tok, B_tok], dim=1)   # [B, 2m, D]
            scores = torch.cat([A_scr, B_scr], dim=1)   # [B, 2m, D]
            mask   = torch.cat([mask_a, mask_b], dim=1) if attention_mask is not None else None


            if mask is not None:
                valid = mask.bool()
                block_valid = valid.any(dim=1)                          # [B]
                weights = safe_masked_softmax(scores, valid[:, :, None], dim=1)
            else:
                block_valid = torch.ones(B, device=C_a.device, dtype=torch.bool)
                weights = F.softmax(scores.float(), dim=1).to(scores.dtype)

            # 用重要性加权平均，把 2m 个 token 压缩成 1 个向量
            comp_i = (weights * tokens).sum(dim=1)  # [B, 2m, D] -> [B, D]
            comp_i = torch.where(block_valid[:, None], comp_i, torch.zeros_like(comp_i))
            
        
        comp_blocks.append(comp_i)
        valid_blocks.append(block_valid)

        C_comp = torch.stack(comp_blocks,  dim=1)  # [B, S, D]
        comp_valid_mask = torch.stack(valid_blocks, dim=1)  # [B, S]
        
        # 压缩块位置 = A 分支最后一个 token 的位置
        if position_ids is None:
            pos = [start_pos + min((i + 1) * m, T) - 1 for i in range(S)]
            comp_position_ids = torch.tensor(pos, device=C_a.device, dtype=torch.long)
        elif position_ids.dim() == 1:
            comp_position_ids = torch.stack([position_ids[min((i+1)*m, T)-1] for i in range(S)])
        else:
            comp_position_ids = torch.stack([position_ids[:, min((i+1)*m, T)-1] for i in range(S)], dim=1)

        return C_comp, comp_valid_mask, comp_position_ids
        
        
        
        