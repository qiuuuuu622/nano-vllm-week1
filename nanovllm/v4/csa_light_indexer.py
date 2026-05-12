import torch
import torch.nn as nn
import torch.nn.functional as F


class CSALightningIndexer(nn.Module):
    def __init__(self, compression_factor: int, top_k: int):
        super().__init__()
        self.compression_factor = compression_factor
        self.top_k = top_k

    def _causal_mask(self, T, S, device):
        # allowed[t, s] = 压缩块 s 已完成（s < t所在块）
        t = torch.arange(T, device=device)
        s = torch.arange(S, device=device)
        return s[None, :] < (t // self.compression_factor)[:, None]  # [T, S]

    def forward(self, index_q, index_weights, I_comp, comp_valid_mask, need_scores=False):
        # index_q:        [B, T, H_i, I]
        # index_weights:  [B, T, H_i]
        # I_comp:         [B, S, I]
        # comp_valid_mask:[B, S]

        B, T, H_i, I = index_q.shape
        _, S, _ = I_comp.shape

        # 每个 query 头对每个压缩块打分
        raw = torch.einsum("bthi,bsi->bths", index_q, I_comp)  # [B, T, H_i, S]
        raw = F.relu(raw)

        # 多头分数加权合并
        index_scores = (index_weights[..., None] * raw).sum(dim=2)  # [B, T, S]

        # 因果 mask + padding mask
        allowed = self._causal_mask(T, S, index_q.device)[None]  # [1, T, S]
        allowed = allowed & comp_valid_mask[:, None, :].bool()    # [B, T, S]

        # 屏蔽非法位置，取 top-k
        masked_scores = index_scores.masked_fill(~allowed, torch.finfo(index_scores.dtype).min)
        topk_scores, topk_indices = torch.topk(masked_scores, k=min(self.top_k, S), dim=-1)

        # top-k 位置的有效性 mask
        topk_mask = torch.gather(allowed, dim=-1, index=topk_indices)  # [B, T, K]
        topk_scores = topk_scores * topk_mask                          # 非法位置清零

        if need_scores:
            return topk_indices, topk_scores, topk_mask, index_scores
        return topk_indices, topk_scores, topk_mask