from dataclasses import dataclass
from typing import Optional, Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from .SwiGLU import SwiGLUMLP, SwiGLUMLPConfig



@dataclass
class DeepSeekMoEConfig:
    d_model: int

    num_experts: int = 8
    top_k: int = 2
    expert_hidden_dim: Optional[int] = None
    expert_expansion_factor: float = 4.0
    expert_multiple_of: int = 1

    shared_experts: int = 1
    shared_hidden_dim: Optional[int] = None
    shared_expansion_factor: float = 4.0

    router_type: str = "learned"          # "learned" | "hash"
    router_score_fn: str = "sqrt_softplus" # "softmax" | "sigmoid" | "sqrt_softplus"
    normalize_topk_weights: bool = True
    topk_weight_scale: float = 1.0
    router_jitter_noise: float = 0.0
    hash_routing_stride: int = 1

    routed_scale: float = 1.0
    shared_scale: float = 1.0

    dropout: float = 0.0
    use_bias: bool = False
    init_std: float = 0.02

    balance_loss_weight: float = 0.0
    sequence_balance_loss_weight: float = 0.0
    eps: float = 1e-9

    def _mlp_config(self, hidden_dim, expansion_factor) -> SwiGLUMLPConfig:
        return SwiGLUMLPConfig(
            d_model=self.d_model,
            hidden_dim=hidden_dim,
            expansion_factor=expansion_factor,
            multiple_of=self.expert_multiple_of,
            dropout=self.dropout,
            use_bias=self.use_bias,
            init_std=self.init_std,
        )
    
    def to_expert_config(self):
        return self._mlp_config(self.expert_hidden_dim, self.expert_expansion_factor)

    def to_shared_expert_config(self):
        return self._mlp_config(self.shared_hidden_dim, self.shared_expansion_factor)


class DeepSeekMoE(nn.Module):
    """
    DeepSeekMoE-style FFN.

    Two branches:
        routed:  top-k 专家，learned 或 hash 路由
        shared:  固定共享专家，所有 token 都过

    output = routed_scale * routed_out + shared_scale * shared_out
    """

    def __init__(self, config: DeepSeekMoEConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.top_k       = config.top_k
        self.eps         = config.eps

        self.router = nn.Linear(config.d_model, config.num_experts, bias=config.use_bias)
        nn.init.normal_(self.router.weight, std=config.init_std)

        self.experts = nn.ModuleList([
            SwiGLUMLP(config.to_expert_config()) for _ in range(config.num_experts)
        ])
        
        self.shared_experts = nn.ModuleList([
            SwiGLUMLP(config.to_shared_expert_config()) for _ in range(config.shared_experts)
        ])

    def _router_scores(self, logits):
        fn = self.config.router_score_fn
        if fn == "softmax": return F.softmax(logits, dim=-1)
        if fn == "sigmoid": return torch.sigmoid(logits)
        if fn == "sqrt_softplus": return torch.sqrt(F.softplus(logits) + self.eps)


    def _shared_forward(self, x):
        out = torch.zeros_like(x)
        for expert in self.shared_experts:
            out = out + expert(x)
        return out

    def _topk(self, scores):
        topk_scores, topk_indices = torch.topk(scores, k=self.top_k, dim=-1)
        if self.config.normalize_topk_weights:
            topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        return topk_scores * self.config.topk_weight_scale, topk_indices
    
    def _learned_routing(self, x):
        logits = self.router(x)
        if self.training and self.config.router_jitter_noise > 0:
            # 训练时加随机噪声，防止路由过早收敛到固定模式，鼓励探索不同专家。推理时关闭。
            logits = logits + self.config.router_jitter_noise * torch.randn_like(logits)
        scores = self._router_scores(logits)
        topk_weights, topk_indices = self._topk(scores)
        return logits, scores, topk_weights, topk_indices

    def _hash_routing(self, input_ids, B, T, device, dtype):
        # Hash routing 设计意图是利用取模的均匀性来分散负载，但实际上受词频分布影响，不保证均匀
        offsets = torch.arange(self.top_k, device=device) * self.config.hash_routing_stride
        topk_indices = (input_ids[..., None] + offsets[None, None, :]) % self.num_experts  # [B,T,K]

        topk_weights = torch.ones(B, T, self.top_k, device=device, dtype=dtype)
        if self.config.normalize_topk_weights:
            topk_weights = topk_weights / self.top_k
        topk_weights = topk_weights * self.config.topk_weight_scale

        # 诊断用的稠密张量
        logits = torch.zeros(B, T, self.num_experts, device=device, dtype=dtype)
        scores = torch.zeros(B, T, self.num_experts, device=device, dtype=dtype)
        scores.scatter_add_(-1, topk_indices, topk_weights)

        return logits, scores, topk_weights, topk_indices.long()

    def _dispatch(self, x, topk_indices, topk_weights):
        # x: [B,T,D]  topk_indices/weights: [B,T,K]
        B, T, D = x.shape
        x_flat  = x.reshape(B * T, D)                          # [N, D]
        idx_flat = topk_indices.reshape(B * T, self.top_k)     # [N, K]
        w_flat   = topk_weights.reshape(B * T, self.top_k)     # [N, K]

        out = torch.zeros_like(x_flat)

        for eid, expert in enumerate(self.experts):
            token_idx, route_idx = (idx_flat == eid).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            y = expert(x_flat[token_idx, None, :])[:, 0, :]    # [M, D]
            w = w_flat[token_idx, route_idx, None].to(y.dtype)  # [M, 1]
            out.index_add_(0, token_idx, (y * w).to(out.dtype))

        return out.view(B, T, D)
    
    def forward(self, x, input_ids=None, return_aux=False):
        B, T, D = x.shape
        
        if self.config.router_type == "learned":
            logits, scores, topk_weights, topk_indices = self._learned_routing(x)
        else:
            if input_ids is None:
                raise ValueError("input_ids required for hash routing")
            logits, scores, topk_weights, topk_indices = self._hash_routing(
                input_ids.long().to(x.device), B, T, x.device, x.dtype
            )
            
        routed_out = self._dispatch(x, topk_indices, topk_weights)
        shared_out = self._shared_forward(x)
        out = self.config.routed_scale * routed_out + self.config.shared_scale * shared_out

        if return_aux:
            aux = self._aux_stats(logits, scores, topk_indices, topk_weights)
            aux.update({"routed_out": routed_out, "shared_out": shared_out})
            return out, aux
        return out
