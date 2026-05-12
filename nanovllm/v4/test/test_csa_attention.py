import torch
import math
import pytest
from dataclasses import dataclass
from typing import Optional

from ..csa_attention import CSAAttention, CSAConfig

@dataclass 
class CSAConfig:
    d_model: int = 64
    n_heads: int = 4
    head_dim: Optional[int] = None
    compression_factor: int = 4
    top_k: int = 3
    window_size: int = 8
    indexer_dim: int = 16
    n_indexer_heads: int = 2
    query_compression_dim: Optional[int] = None
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    use_bias: bool = False
    use_rope: bool = False         
    rope_theta: float = 10000.0
    rotary_dim: Optional[int] = None
    max_seq_len: int = 128
    init_std: float = 0.02
    use_attention_sink: bool = True
    use_grouped_output_projection: bool = True
    output_projection_groups: Optional[int] = None
    use_indexer_score_bias: bool = False
    use_separate_local_kv: bool = True

    def validate(self):
        pass



def make_config(**kwargs) -> CSAConfig:
    return CSAConfig(**kwargs)


def make_input(B=2, T=16, D=64, device="cpu"):
    return torch.randn(B, T, D, device=device)


def make_mask(B=2, T=16, pad_last=4, device="cpu"):
    mask = torch.ones(B, T, dtype=torch.long, device=device)
    mask[:, T - pad_last:] = 0
    return mask


class TestOutputShape:

    def test_basic_shape(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x = make_input()
        out = model(x)
        assert out.shape == (2, 16, 64), f"expected (2,16,64), got {out.shape}"

    def test_batch_1(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x = make_input(B=1)
        out = model(x)
        assert out.shape == (1, 16, 64)

    def test_seq_len_1(self):
        """T=1 极端情况"""
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x = make_input(T=1)
        out = model(x)
        assert out.shape == (2, 1, 64)

    def test_seq_equals_window(self):
        """T == window_size"""
        cfg = make_config(window_size=16)
        model = CSAAttention(cfg).eval()
        x = make_input(T=16)
        out = model(x)
        assert out.shape == (2, 16, 64)

    def test_seq_shorter_than_compression_factor(self):
        """T < compression_factor → S=1 个压缩块"""
        cfg = make_config(compression_factor=8)
        model = CSAAttention(cfg).eval()
        x = make_input(T=4)
        out = model(x)
        assert out.shape == (2, 4, 64)

    def test_with_attention_mask(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x    = make_input()
        mask = make_mask()
        out  = model(x, attention_mask=mask)
        assert out.shape == (2, 16, 64)

    def test_need_weights_shape(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x = make_input()
        out, aux = model(x, need_weights=True)
        assert out.shape == (2, 16, 64)

        B, T, K = 2, 16, aux["topk_indices"].shape[-1]
        H = cfg.n_heads

        assert aux["global_attn_weights"].shape == (B, H, T, K)
        assert aux["local_attn_weights"].shape  == (B, H, T, T)
        assert aux["topk_indices"].shape        == (B, T, K)
        assert aux["topk_mask"].shape           == (B, T, K)
        assert aux["sink_attn_weights"].shape   == (B, H, T, 1)


class TestNumerics:

    def test_output_finite(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x = make_input()
        out = model(x)
        assert torch.isfinite(out).all(), "output contains NaN or Inf"

    def test_output_finite_with_mask(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x    = make_input()
        mask = make_mask(pad_last=8)   # 절반 패딩
        out  = model(x, attention_mask=mask)
        assert torch.isfinite(out).all()

    def test_attention_weights_sum_to_one(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x = make_input(B=1, T=16)
        _, aux = model(x, need_weights=True)

        w_global = aux["global_attn_weights"]   # [B,H,T,K]
        w_local  = aux["local_attn_weights"]    # [B,H,T,T]
        w_sink   = aux["sink_attn_weights"]     # [B,H,T,1]

        total = w_global.sum(-1) + w_local.sum(-1) + w_sink.sum(-1)  # [B,H,T]
        assert torch.allclose(total, torch.ones_like(total), atol=1e-4), \
            f"weights don't sum to 1, max_err={( total - 1).abs().max():.6f}"

    def test_attention_weights_non_negative(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x = make_input()
        _, aux = model(x, need_weights=True)
        assert (aux["global_attn_weights"] >= 0).all()
        assert (aux["local_attn_weights"]  >= 0).all()
        assert (aux["sink_attn_weights"]   >= 0).all()

    def test_zero_input(self):
        cfg = make_config(use_bias=False)
        model = CSAAttention(cfg).eval()
        x = torch.zeros(2, 16, 64)
        out = model(x)
        assert torch.isfinite(out).all()

    def test_deterministic_eval(self):
        cfg = make_config()
        model = CSAAttention(cfg).eval()
        x = make_input()
        out1 = model(x)
        out2 = model(x)
        assert torch.allclose(out1, out2), "non-deterministic in eval mode"

    def test_full_padding_block(self):
        cfg = make_config(compression_factor=4)
        model = CSAAttention(cfg).eval()
        x    = make_input(T=16)
        mask = make_mask(T=16, pad_last=4)   # 마지막 블록 전부 패딩
        out  = model(x, attention_mask=mask)
        assert torch.isfinite(out).all()



class TestConfigVariants:

    def test_no_attention_sink(self):
        cfg = make_config(use_attention_sink=False)
        model = CSAAttention(cfg).eval()
        out = model(make_input())
        assert out.shape == (2, 16, 64)
        assert torch.isfinite(out).all()

    def test_no_grouped_output_projection(self):
        cfg = make_config(use_grouped_output_projection=False)
        model = CSAAttention(cfg).eval()
        out = model(make_input())
        assert out.shape == (2, 16, 64)
        assert torch.isfinite(out).all()

    def test_no_separate_local_kv(self):
        cfg = make_config(use_separate_local_kv=False)
        model = CSAAttention(cfg).eval()
        out = model(make_input())
        assert out.shape == (2, 16, 64)
        assert torch.isfinite(out).all()

    def test_indexer_score_bias(self):
        cfg = make_config(use_indexer_score_bias=True)
        model = CSAAttention(cfg).eval()
        out = model(make_input())
        assert out.shape == (2, 16, 64)
        assert torch.isfinite(out).all()

    def test_top_k_larger_than_blocks(self):
        cfg = make_config(compression_factor=4, top_k=100)
        model = CSAAttention(cfg).eval()
        out = model(make_input(T=16))   # S = 16/4 = 4, top_k clamped to 4
        assert out.shape == (2, 16, 64)
        assert torch.isfinite(out).all()

    def test_output_projection_groups(self):
        cfg = make_config(output_projection_groups=2)
        model = CSAAttention(cfg).eval()
        out = model(make_input())
        assert out.shape == (2, 16, 64)


class TestGradients:

    def test_backward_runs(self):
        cfg = make_config()
        model = CSAAttention(cfg).train()
        x   = make_input()
        out = model(x)
        loss = out.sum()
        loss.backward()   

    def test_input_gradient(self):
        cfg = make_config()
        model = CSAAttention(cfg).train()
        x = make_input()
        x.requires_grad_(True)
        out = model(x)
        out.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_no_dead_parameters(self):
        """除离散索引路径外，所有参数都应有梯度"""
        # topk 是离散操作，索引路径参数预期没有梯度
        expected_no_grad = {
            "index_q_up_proj.weight",
            "index_weight_proj.weight",
            "a_index_kv_proj.weight",
            "b_index_kv_proj.weight",
            "a_index_z_proj.weight",
            "b_index_z_proj.weight",
            "index_compressor.bias_a",
            "index_compressor.bias_b",
        }

        cfg = make_config()
        model = CSAAttention(cfg).train()
        x = make_input()
        model(x).sum().backward()

        dead = [
            n for n, p in model.named_parameters()
            if p.grad is None and n not in expected_no_grad
        ]
        assert len(dead) == 0, f"unexpected params with no grad: {dead}"


# ── runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    classes = [
        TestOutputShape,
        TestNumerics,
        TestConfigVariants,
        TestGradients,
    ]

    passed = failed = 0
    for cls in classes:
        obj = cls()
        print(f"\n{'─'*50}")
        print(f"  {cls.__name__}")
        print(f"{'─'*50}")
        for name in [m for m in dir(cls) if m.startswith("test_")]:
            try:
                getattr(obj, name)()
                print(f"  ✓  {name}")
                passed += 1
            except Exception as e:
                print(f"  ✗  {name}")
                print(f"       {e}")
                failed += 1

    print(f"\n{'═'*50}")
    print(f"  {passed} passed  |  {failed} failed")
    print(f"{'═'*50}")
    sys.exit(1 if failed else 0)