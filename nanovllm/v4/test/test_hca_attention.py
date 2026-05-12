import torch
import math
import pytest
from dataclasses import dataclass
from typing import Optional

from ..hca_attention import HCAAttention, HCAConfig

def make_config(**kwargs) -> HCAConfig:
    defaults = dict(d_model=64, n_heads=4, compression_factor=4,
                    window_size=8, use_rope=False)
    defaults.update(kwargs)
    return HCAConfig(**defaults)

def make_input(B=2, T=16, D=64, device="cpu"):
    return torch.randn(B, T, D, device=device)

def make_mask(B=2, T=16, pad_last=4, device="cpu"):
    mask = torch.ones(B, T, dtype=torch.long, device=device)
    mask[:, T - pad_last:] = 0
    return mask


class TestOutputShape:

    def test_basic(self):
        out = HCAAttention(make_config()).eval()(make_input())
        assert out.shape == (2, 16, 64)

    def test_batch_1(self):
        out = HCAAttention(make_config()).eval()(make_input(B=1))
        assert out.shape == (1, 16, 64)

    def test_seq_len_1(self):
        out = HCAAttention(make_config()).eval()(make_input(T=1))
        assert out.shape == (2, 1, 64)

    def test_seq_shorter_than_compression(self):
        # T=3 < compression_factor=4 → S=1
        out = HCAAttention(make_config(compression_factor=4)).eval()(make_input(T=3))
        assert out.shape == (2, 3, 64)

    def test_seq_equals_window(self):
        out = HCAAttention(make_config(window_size=16)).eval()(make_input(T=16))
        assert out.shape == (2, 16, 64)

    def test_with_attention_mask(self):
        out = HCAAttention(make_config()).eval()(make_input(), attention_mask=make_mask())
        assert out.shape == (2, 16, 64)

    def test_need_weights_shapes(self):
        cfg   = make_config()
        model = HCAAttention(cfg).eval()
        x     = make_input(B=2, T=16)
        out, aux = model(x, need_weights=True)

        B, T, H = 2, 16, cfg.n_heads
        S = math.ceil(T / cfg.compression_factor)

        assert out.shape                             == (B, T, 64)
        assert aux["global_attn_weights"].shape      == (B, H, T, S)
        assert aux["local_attn_weights"].shape       == (B, H, T, T)
        assert aux["sink_attn_weights"].shape        == (B, H, T, 1)
        assert aux["compressed_valid_mask"].shape    == (B, S)
        assert aux["compressed_position_ids"].shape  == (S,)


# ── 2. 数值正确性 ─────────────────────────────────────────────────────────────

class TestNumerics:

    def test_output_finite(self):
        out = HCAAttention(make_config()).eval()(make_input())
        assert torch.isfinite(out).all()

    def test_output_finite_with_mask(self):
        out = HCAAttention(make_config()).eval()(
            make_input(), attention_mask=make_mask(pad_last=8))
        assert torch.isfinite(out).all()

    def test_full_padding_block(self):
        # 最后一个压缩块全是 padding
        cfg  = make_config(compression_factor=4)
        out  = HCAAttention(cfg).eval()(
            make_input(T=16), attention_mask=make_mask(T=16, pad_last=4))
        assert torch.isfinite(out).all()

    def test_weights_sum_to_one(self):
        model    = HCAAttention(make_config()).eval()
        _, aux   = model(make_input(B=1, T=16), need_weights=True)

        w_sink   = aux["sink_attn_weights"]
        w_global = aux["global_attn_weights"]
        w_local  = aux["local_attn_weights"]

        total = w_sink.sum(-1) + w_global.sum(-1) + w_local.sum(-1)
        assert torch.allclose(total, torch.ones_like(total), atol=1e-4), \
            f"weights don't sum to 1, max_err={(total-1).abs().max():.6f}"

    def test_weights_non_negative(self):
        _, aux = HCAAttention(make_config()).eval()(make_input(), need_weights=True)
        assert (aux["global_attn_weights"] >= 0).all()
        assert (aux["local_attn_weights"]  >= 0).all()
        assert (aux["sink_attn_weights"]   >= 0).all()

    def test_deterministic_eval(self):
        model = HCAAttention(make_config()).eval()
        x     = make_input()
        assert torch.allclose(model(x), model(x))

    def test_zero_input(self):
        out = HCAAttention(make_config(use_bias=False)).eval()(torch.zeros(2, 16, 64))
        assert torch.isfinite(out).all()


# ── 3. 配置变体 ───────────────────────────────────────────────────────────────

class TestConfigVariants:

    def test_no_sink(self):
        cfg = make_config(use_attention_sink=False)
        out = HCAAttention(cfg).eval()(make_input())
        assert out.shape == (2, 16, 64)
        assert torch.isfinite(out).all()

    def test_no_sink_need_weights(self):
        cfg      = make_config(use_attention_sink=False)
        _, aux   = HCAAttention(cfg).eval()(make_input(), need_weights=True)
        assert aux["sink_attn_weights"] is None

    def test_no_grouped_proj(self):
        cfg = make_config(use_grouped_output_projection=False)
        out = HCAAttention(cfg).eval()(make_input())
        assert out.shape == (2, 16, 64)
        assert torch.isfinite(out).all()

    def test_output_projection_groups(self):
        cfg = make_config(output_projection_groups=2)
        out = HCAAttention(cfg).eval()(make_input())
        assert out.shape == (2, 16, 64)

    def test_large_compression_factor(self):
        # compression_factor > T → S=1
        cfg = make_config(compression_factor=32)
        out = HCAAttention(cfg).eval()(make_input(T=16))
        assert out.shape == (2, 16, 64)
        assert torch.isfinite(out).all()

    def test_window_larger_than_seq(self):
        cfg = make_config(window_size=64)
        out = HCAAttention(cfg).eval()(make_input(T=16))
        assert out.shape == (2, 16, 64)

    def test_with_bias(self):
        cfg = make_config(use_bias=True)
        out = HCAAttention(cfg).eval()(make_input())
        assert out.shape == (2, 16, 64)


# ── 4. 压缩块因果性 ───────────────────────────────────────────────────────────

class TestCausality:

    def test_global_mask_causality(self):
        # token t 不能看到包含自己的压缩块
        cfg   = make_config(compression_factor=4)
        model = HCAAttention(cfg).eval()
        T, S  = 16, 4

        mask = model._global_mask(T, S, device="cpu")  # [T, S]

        # token 0-3 在块0里，不能看任何压缩块
        assert not mask[:4, :].any()

        # token 4-7 在块1里，只能看块0
        assert mask[4:8, 0].all()
        assert not mask[4:8, 1:].any()

        # token 8-11 在块2里，能看块0和块1
        assert mask[8:12, :2].all()
        assert not mask[8:12, 2:].any()

    def test_local_mask_causality(self):
        cfg  = make_config(window_size=4)
        model = HCAAttention(cfg).eval()
        mask = model._local_mask(8, device="cpu")  # [T, T]

        # 不能看未来
        assert not mask[0, 1:].any()
        assert not mask[3, 4:].any()

        # 窗口外不能看
        assert not mask[5, 0]   # t=5 看不到 t=0（距离5 >= window_size=4）
        assert mask[5, 2]       # t=5 能看到 t=2（距离3 < 4）


# ── 5. 梯度 ───────────────────────────────────────────────────────────────────

class TestGradients:

    def test_backward_runs(self):
        model = HCAAttention(make_config()).train()
        model(make_input()).sum().backward()

    def test_input_gradient(self):
        model = HCAAttention(make_config()).train()
        x = make_input().requires_grad_(True)
        model(x).sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_no_dead_parameters(self):
        model = HCAAttention(make_config()).train()
        make_input().requires_grad_(True)
        model(make_input()).sum().backward()

        dead = [n for n, p in model.named_parameters() if p.grad is None]
        assert len(dead) == 0, f"params with no grad: {dead}"


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    suites = [TestOutputShape, TestNumerics, TestConfigVariants,
              TestCausality, TestGradients]

    passed = failed = 0
    for cls in suites:
        obj = cls()
        print(f"\n{'─'*50}\n  {cls.__name__}\n{'─'*50}")
        for name in [m for m in dir(cls) if m.startswith("test_")]:
            try:
                getattr(obj, name)()
                print(f"  ✓  {name}")
                passed += 1
            except Exception as e:
                print(f"  ✗  {name}\n       {e}")
                failed += 1

    print(f"\n{'═'*50}")
    print(f"  {passed} passed  |  {failed} failed")
    print(f"{'═'*50}")
    sys.exit(1 if failed else 0)