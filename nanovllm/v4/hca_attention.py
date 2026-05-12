import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from nanovllm.layers.rotary_embedding import RotaryEmbedding
from .hca_components import HCAConfig, HCATokenCompressor, GroupedOutputProjection
from .csa_components import safe_masked_softmax

class HCAAttention(nn.Module):
    """
    Heavily Compressed Attention.

    Three-branch MQA-style attention:
        1. Attention sink     (1 token)
        2. Dense global       (all compressed blocks)
        3. Local sliding window (window_size tokens)

    Input:  x [B, T, D]
    Output: out [B, T, D]
    """
    def __init__(self, config: HCAConfig):
        super().__init__()
        self.config = config

        self.n_heads   = config.n_heads
        self.head_dim  = config.head_dim or config.d_model // config.n_heads
        self.inner_dim = self.n_heads * self.head_dim
        self.d_model   = config.d_model

        self.compression_factor = config.compression_factor
        self.window_size        = config.window_size
        self.max_seq_len        = config.max_seq_len

        self.use_rope                      = config.use_rope
        self.use_attention_sink            = config.use_attention_sink
        self.use_grouped_output_projection = config.use_grouped_output_projection

        D, Dh, B = config.d_model, self.head_dim, config.use_bias

        self.q_proj  = nn.Linear(D, self.inner_dim, bias=B) 
        self.kv_proj = nn.Linear(D, Dh,             bias=B) 
        self.z_proj  = nn.Linear(D, Dh,             bias=B)  

        self.compressor = HCATokenCompressor(
            compression_factor=config.compression_factor,
            head_dim=Dh,
            init_std=config.init_std,
        )
        
        if self.use_attention_sink:
            self.sink_k = nn.Parameter(torch.empty(1, 1, Dh))
            self.sink_v = nn.Parameter(torch.empty(1, 1, Dh))
    
        if self.use_grouped_output_projection:
            n_groups = config.output_projection_groups or self.n_heads
            self.out_proj = GroupedOutputProjection(
                n_heads=self.n_heads, head_dim=Dh,
                num_groups=n_groups, bias=B, init_std=config.init_std)
        else:
            self.out_proj = nn.Linear(self.inner_dim, D, bias=B)
            
        self.rope = RotaryEmbedding(
            dim=Dh, rotary_dim=config.rotary_dim, base=config.rope_theta
        ) if self.use_rope else None

        self.attn_drop  = nn.Dropout(config.attention_dropout)
        self.resid_drop = nn.Dropout(config.residual_dropout)

        self._init_weights()


    def _init_weights(self):
        for m in [self.q_proj, self.kv_proj, self.z_proj]:
            nn.init.normal_(m.weight, std=self.config.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        if not self.use_grouped_output_projection:
            nn.init.normal_(self.out_proj.weight, std=self.config.init_std)

        if self.use_attention_sink:
            nn.init.normal_(self.sink_k, std=self.config.init_std)
            nn.init.normal_(self.sink_v, std=self.config.init_std)

    def _global_mask(self, T, S, device):
        # allowed[t, s] = s < floor(t / m)：只允许看已完成的压缩块
        t = torch.arange(T, device=device)
        s = torch.arange(S, device=device)
        return s[None, :] < (t // self.compression_factor)[:, None]  # [T, S]
    
    def _local_mask(self, T, device):
        # 因果 + 滑动窗口
        q = torch.arange(T, device=device)[:, None]
        k = torch.arange(T, device=device)[None, :]
        return (k <= q) & ((q - k) < self.window_size)               # [T, T]

    def _comp_position_ids(self, position_ids, B, T, S, device, start_pos):
        # 压缩块位置 = A分支最后一个token的位置
        m = self.compression_factor
        ends = [min((i + 1) * m, T) for i in range(S)]

        if position_ids is None:
            return torch.tensor([start_pos + e - 1 for e in ends], device=device, dtype=torch.long)
        if position_ids.dim() == 1:
            return torch.stack([position_ids[e - 1] for e in ends])
        return torch.stack([position_ids[:, e - 1] for e in ends], dim=1)

    def _apply_rope(self, x, position_ids, start_pos=0):
        return self.rope(x, position_ids=position_ids, start_pos=start_pos)

    def _rope_1d(self, x, position_ids, start_pos=0):
        return self._apply_rope(x[:, :, None, :], position_ids, start_pos)[:, :, 0, :]

    def forward(self, x, attention_mask=None, position_ids=None, start_pos=0, need_weights=False):
        B, T, D = x.shape
        scale = math.sqrt(self.head_dim)
        
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)  # [B,T,H,Dh]
        C = self.kv_proj(x)
        Z = self.z_proj(x)
        
        
        if self.rope is not None:
            q = self._apply_rope(q, position_ids, start_pos)


        C_comp, comp_valid_mask, _ = self.compressor(C, Z, attention_mask, start_pos)
        S = C_comp.shape[1]
        comp_pos = self._comp_position_ids(position_ids, B, T, S, x.device, start_pos)

        K_global = self._rope_1d(C_comp, comp_pos, 0) if self.rope else C_comp  # [B,S,Dh]
        K_local = self._rope_1d(C, position_ids, start_pos) if self.rope else C  # [B,T,Dh]
        V_global, V_local = C_comp, C

        q = q.transpose(1, 2)  # [B,H,T,Dh]
        scores_list, mask_list = [], []


        if self.use_attention_sink:
            K_sink = self.sink_k.expand(B, -1, -1)
            scores_list.append(torch.einsum("bhtd,bsd->bhts", q, K_sink) / scale)   # [B,H,T,1]
            mask_list.append(torch.ones(B, self.n_heads, T, 1, device=x.device, dtype=torch.bool))

        global_mask = self._global_mask(T, S, x.device)[None, None]                 # [1,1,T,S]
        global_mask = global_mask & comp_valid_mask[:, None, None, :]               # [B,1,T,S]
        scores_list.append(torch.einsum("bhtd,bsd->bhts", q, K_global) / scale)     # [B,H,T,S]
        mask_list.append(global_mask.expand(B, self.n_heads, T, S))


        local_mask = self._local_mask(T, x.device)[None, None]                      # [1,1,T,T]
        if attention_mask is not None:
            local_mask = local_mask & attention_mask[:, None, None, :].bool()
        scores_list.append(torch.einsum("bhtd,bsd->bhts", q, K_local) / scale)      # [B,H,T,T]
        mask_list.append(local_mask.expand(B, self.n_heads, T, T))

        scores  = torch.cat(scores_list, dim=-1)   # [B,H,T, 1+S+T]
        allowed = torch.cat(mask_list,   dim=-1)
        weights = self.attn_drop(safe_masked_softmax(scores, allowed, dim=-1))


        offset  = 0
        context = torch.zeros(B, self.n_heads, T, self.head_dim, device=x.device, dtype=x.dtype)

        if self.use_attention_sink:
            context += torch.einsum("bhts,bsd->bhtd", weights[..., :1], self.sink_v.expand(B, -1, -1))
            offset  += 1

        context += torch.einsum("bhts,bsd->bhtd", weights[..., offset:offset + S], V_global)
        context += torch.einsum("bhts,bsd->bhtd", weights[..., offset + S:],       V_local)

        context = context.transpose(1, 2).contiguous()  # [B,T,H,Dh]
        out = self.out_proj(context) if self.use_grouped_output_projection \
              else self.out_proj(context.view(B, T, self.inner_dim))
        out = self.resid_drop(out)                       # [B,T,D]

        if need_weights:
            return out, {
                "global_attn_weights":     weights[..., offset:offset + S],
                "local_attn_weights":      weights[..., offset + S:],
                "sink_attn_weights":       weights[..., :1] if self.use_attention_sink else None,
                "compressed_valid_mask":   comp_valid_mask,
                "compressed_position_ids": comp_pos,
            }
        return out
