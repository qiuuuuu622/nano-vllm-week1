import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .csa_components import CSAConfig, CSAOverlappedCompressor, GroupedOutputProjection, safe_masked_softmax
from .csa_light_indexer import CSALightningIndexer
from nanovllm.layers.rotary_embedding import RotaryEmbedding


class CSAAttention(nn.Module):
    """
    Canonical CSA Attention.
 
    Three-branch attention:
        1. Attention sink     (1 token)
        2. Sparse global      (top-k compressed blocks)
        3. Local sliding window (window_size tokens)
 
    Input:  x [B, T, D]
    Output: out [B, T, D]
    """
    
    def __init__(self, config: CSAConfig):
        super().__init__()
        self.config = config
 
        self.n_heads   = config.n_heads
        self.head_dim  = config.head_dim or config.d_model // config.n_heads
        self.inner_dim = self.n_heads * self.head_dim
        self.d_model   = config.d_model
 
        self.compression_factor = config.compression_factor
        self.top_k              = config.top_k
        self.window_size        = config.window_size
        self.indexer_dim        = config.indexer_dim
        self.n_indexer_heads    = config.n_indexer_heads
        self.query_compression_dim = config.query_compression_dim or config.indexer_dim
 
        self.use_rope                     = config.use_rope
        self.use_attention_sink           = config.use_attention_sink
        self.use_grouped_output_projection = config.use_grouped_output_projection
        self.use_indexer_score_bias       = config.use_indexer_score_bias
        self.use_separate_local_kv        = config.use_separate_local_kv
 
        B = config.use_bias
        D, Dh = self.d_model, self.head_dim
        Qc = self.query_compression_dim
        I  = self.indexer_dim
        Hi = self.n_indexer_heads
        
        
        self.q_down_proj      = nn.Linear(D,  Qc,      bias=B)
        self.q_up_proj        = nn.Linear(Qc, self.inner_dim, bias=B)
        self.index_q_up_proj  = nn.Linear(Qc, Hi * I,  bias=B)
        self.index_weight_proj = nn.Linear(D, Hi,       bias=B)
        
        
        self.a_kv_proj = nn.Linear(D, Dh, bias=B)
        self.b_kv_proj = nn.Linear(D, Dh, bias=B)
        self.a_z_proj  = nn.Linear(D, Dh, bias=B)
        self.b_z_proj  = nn.Linear(D, Dh, bias=B)
        
        self.local_kv_proj = nn.Linear(D, Dh, bias=B) if self.use_separate_local_kv else None
 
        self.a_index_kv_proj = nn.Linear(D, I, bias=B)
        self.b_index_kv_proj = nn.Linear(D, I, bias=B)
        self.a_index_z_proj  = nn.Linear(D, I, bias=B)
        self.b_index_z_proj  = nn.Linear(D, I, bias=B)
        
        self.kv_compressor = CSAOverlappedCompressor(
            compression_factor=config.compression_factor, dim=Dh, init_std=config.init_std)
        
        self.index_compressor = CSAOverlappedCompressor(
            compression_factor=config.compression_factor, dim=I,  init_std=config.init_std)
        
        self.indexer = CSALightningIndexer(
            compression_factor=config.compression_factor, top_k=config.top_k)
        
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
 
        self.attn_drop = nn.Dropout(config.attention_dropout)
        self.resid_drop = nn.Dropout(config.residual_dropout)
 
        self._init_weights()
        
        
    def _init_weights(self):
        proj_modules = [
            self.q_down_proj, self.q_up_proj, self.index_q_up_proj,
            self.index_weight_proj, self.a_kv_proj, self.b_kv_proj,
            self.a_z_proj, self.b_z_proj, self.a_index_kv_proj,
            self.b_index_kv_proj, self.a_index_z_proj, self.b_index_z_proj,
        ]
        
        if self.local_kv_proj is not None:
            proj_modules.append(self.local_kv_proj)
            
        if not self.use_grouped_output_projection:
            proj_modules.append(self.out_proj)
 
        for m in proj_modules:
            nn.init.normal_(m.weight, std=self.config.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
 
        if self.use_attention_sink:
            nn.init.normal_(self.sink_k, std=self.config.init_std)
            nn.init.normal_(self.sink_v, std=self.config.init_std)
    
    
    def _apply_rope(self, x, position_ids, start_pos=0):
        # x: [B, T, H, Dh]  →  [B, T, H, Dh]
        return self.rope(x, position_ids=position_ids, start_pos=start_pos)
 
    def _local_mask(self, T, device):
        # Causal + sliding window: [T, T]
        q = torch.arange(T, device=device)[:, None]
        k = torch.arange(T, device=device)[None, :]
        return (k <= q) & ((q - k) < self.window_size)
 
    def _gather(self, values, indices):
        # values:  [B, S, D]
        # indices: [B, T, K]
        # return:  [B, T, K, D]
        B, S, D = values.shape
        _, T, K = indices.shape
        src = values[:, None, :, :].expand(B, T, S, D)
        idx = indices[..., None].expand(B, T, K, D)
        return torch.gather(src, dim=2, index=idx)
    
    def forward(self, x, attention_mask=None, position_ids=None, start_pos=0, need_weights=False):
        B, T, D = x.shape
        
        q_latent = self.q_down_proj(x) # [B,T,Qc]
        q = self.q_up_proj(q_latent).view(B, T, self.n_heads, self.head_dim)  # [B,T,Qc] → [B,T,H,Dh] 主注意力的 Query
        index_q = self.index_q_up_proj(q_latent).view(B, T, self.n_indexer_heads, self.indexer_dim)  # [B,T,Qc] → [B,T,Hi,I] 索引器的 Query
        index_weights = self.index_weight_proj(x) # [B,T,Hi]
        
        C_a, C_b = self.a_kv_proj(x), self.b_kv_proj(x)
        Z_a, Z_b = self.a_z_proj(x),  self.b_z_proj(x)
        C_local  = self.local_kv_proj(x) if self.local_kv_proj is not None else C_a

        I_a,  I_b  = self.a_index_kv_proj(x), self.b_index_kv_proj(x)  # [B,T,I]
        IZ_a, IZ_b = self.a_index_z_proj(x),  self.b_index_z_proj(x)   # [B,T,I]
        
        kv_kwargs = dict(attention_mask=attention_mask, position_ids=position_ids, start_pos=start_pos)
        C_comp, comp_valid_mask, comp_pos = self.kv_compressor(C_a, C_b, Z_a, Z_b, **kv_kwargs) # C_comp [B, S, Dh]
        I_comp, _, _ = self.index_compressor(I_a, I_b, IZ_a, IZ_b, **kv_kwargs)
        
        # RoPE 的作用是让点积 Q·K 能感知相对位置距离。V 只是被加权求和的内容，不参与点积，加位置编码没有意义。
        if self.rope is not None:
            q  = self._apply_rope(q, position_ids, start_pos)
            K_global = self._apply_rope(C_comp[:, :, None, :], comp_pos,  0)[:, :, 0, :]  # [B, S, Dh]
            K_local = self._apply_rope(C_local[:, :, None, :],  position_ids, start_pos)[:, :, 0, :] 
        else:
            K_global, K_local = C_comp, C_local
 
        V_global, V_local = C_comp, C_local
        
        
        index_out = self.indexer(index_q, index_weights, I_comp, comp_valid_mask,
                                 need_scores=need_weights)
        if need_weights:
            topk_indices, topk_scores, topk_mask, index_scores = index_out
        else:
            topk_indices, topk_scores, topk_mask = index_out
            index_scores = None
            
        K = topk_indices.shape[-1]
        K_sel = self._gather(K_global, topk_indices)   # [B,T,K,Dh]
        V_sel = self._gather(V_global, topk_indices)   # [B,T,K,Dh]
        
        scale = math.sqrt(self.head_dim)
        scores_list, mask_list = [], []
        if self.use_attention_sink:
            K_sink = self.sink_k.expand(B, -1, -1) # [B, 1, Dh]
            scores_list.append(torch.einsum("bthd,bsd->bhts", q, K_sink) / scale)        # [B,H,T,1]
            mask_list.append(torch.ones(B, self.n_heads, T, 1, device=x.device, dtype=torch.bool))
        
        # CSA core 
        scores_global = torch.einsum("bthd,btkd->bhtk", q, K_sel) / scale                # [B,H,T,K]
        if self.use_indexer_score_bias:
            scores_global = scores_global + topk_scores[:, None].to(scores_global.dtype)
        scores_list.append(scores_global)
        mask_list.append(topk_mask[:, None].expand(B, self.n_heads, T, K))
        
        # SWA
        scores_local = torch.einsum("bthd,bsd->bhts", q, K_local) / scale                # [B,H,T,T]
        local_mask = self._local_mask(T, x.device)[None, None]                         # [1,1,T,T]
        if attention_mask is not None:
            local_mask = local_mask & attention_mask[:, None, None, :].bool()
        scores_list.append(scores_local)
        mask_list.append(local_mask.expand(B, self.n_heads, T, T))
        
        scores = torch.cat(scores_list, dim=-1)   # [B,H,T, 1+K+T]
        allowed = torch.cat(mask_list,   dim=-1)   # [B,H,T, 1+K+T]
        weights = self.attn_drop(safe_masked_softmax(scores, allowed, dim=-1)) 
        
        offset = 0
        context = torch.zeros(B, self.n_heads, T, self.head_dim, device=x.device, dtype=x.dtype)
 
        if self.use_attention_sink:
            V_sink = self.sink_v.expand(B, -1, -1)
            context += torch.einsum("bhts,bsd->bhtd", weights[..., :1], V_sink)
            offset += 1
 
        context += torch.einsum("bhtk,btkd->bhtd", weights[..., offset:offset + K], V_sel)
        context += torch.einsum("bhts,bsd->bhtd", weights[..., offset + K:], V_local)
        
        context = context.transpose(1, 2).contiguous()   # [B,T,H,Dh]
        out = self.out_proj(context) if self.use_grouped_output_projection \
              else self.out_proj(context.view(B, T, self.inner_dim))
        out = self.resid_drop(out)                        # [B,T,D]
        
        if need_weights:
            return out, {
                "global_attn_weights":    weights[..., offset:offset + K],
                "local_attn_weights":     weights[..., offset + K:],
                "sink_attn_weights":      weights[..., :1] if self.use_attention_sink else None,
                "topk_indices":           topk_indices,
                "topk_scores":            topk_scores,
                "topk_mask":              topk_mask,
                "compressed_valid_mask":  comp_valid_mask,
                "compressed_position_ids": comp_pos,
                "index_scores":           index_scores,
            }
        return out
        