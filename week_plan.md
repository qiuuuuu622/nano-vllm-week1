# nano-vllm 支持 Gemma 2 Hybrid Attention 技术方案

## 目标

在 nano-vllm 中支持 Gemma 2 2B 模型的 Full + SWA 交替注意力，实现：
- `FullAttentionManager` + `SlidingWindowManager` 两个独立 cache manager
- `KVCacheCoordinator` 做 prefix hit 交集
- 端到端可验证：加载真实 Gemma 2 2B 权重，生成文本与 HF transformers 一致

---

## Gemma 2 2B 架构规格速查

| 参数 | 值 |
|------|-----|
| hidden_size | 2304 |
| num_hidden_layers | 26 |
| num_attention_heads | 8 |
| num_kv_heads (GQA) | 4 |
| head_dim | 256 |
| intermediate_size | 18432 |
| sliding_window | 4096 |
| attention_pattern | 1:1 交替 (偶数层 SWA, 奇数层 Full) |
| attn_logit_softcapping | 50.0 |
| final_logit_softcapping | 30.0 |
| vocab_size | 256128 |
| activation | GeGLU |
| norm | pre-norm + post-norm (RMSNorm) |
| 显存 (BF16) | ~5 GB |

关键特性：
- **每层注意力类型确定**：`layer_id % 2 == 0` → SWA，`layer_id % 2 == 1` → Full
- **GQA**：8 个 query heads 共享 4 个 KV heads（和 Qwen3 的 GQA 类似）
- **logit soft-capping**：`logits ← cap * tanh(logits / cap)`，防止 logits 爆炸
- **post-norm**：每个 sub-layer 输出做额外一次 RMSNorm（Qwen3 只有 pre-norm）

---

## 改造总览

整个改造分为 **模型层** 和 **引擎层** 两个独立方向，可以并行推进。

```
模型层（能正确 forward）          引擎层（能高效 serve）
─────────────────────          ──────────────────────
1. Gemma2 模型文件                5. KVCacheSpec 体系
2. SWA attention 分支             6. SingleTypeKVCacheManager 拆分
3. logit soft-capping            7. KVCacheCoordinator
4. post-norm                     8. model_runner per-layer cache
```

**先模型后引擎**——模型先用统一 cache 跑通，验证数值正确后再拆 manager。

---

## 第一步：新增 Gemma 2 模型文件

### 1.1 新文件 `nanovllm/models/gemma2.py`

从现有 `qwen3.py` 出发改造。Gemma 2 和 Qwen3 的差异点：

**Attention 层改动：**

```python
class Gemma2Attention(nn.Module):
    def __init__(self, layer_id, config):
        ...
        # 新增：每层知道自己是 SWA 还是 Full
        self.is_sliding = (layer_id % 2 == 0)
        self.sliding_window = config.sliding_window  # 4096
        
        # 新增：logit soft-capping
        self.attn_logit_softcapping = 50.0
```

关键：**第一步实现中，SWA 层和 Full 层共用同一个 KV cache**。SWA 的 sliding window 语义仅通过 attention mask 实现——SWA 层的 query 只能看最近 4096 个 token，但 KV 仍然全量存储。这样做浪费显存，但能先验证模型 forward 的数值正确性。

**forward 中的 attention mask 差异：**

```python
def forward(self, q, k, v):
    context = get_context()
    if context.is_prefill:
        if self.is_sliding:
            # SWA: 用 flash_attn 的 window_size 参数限制注意力范围
            o = flash_attn_varlen_func(
                q, k, v, ...,
                window_size=(self.sliding_window - 1, 0),  # 左窗口, 右窗口
                causal=True,
            )
        else:
            # Full: 标准因果注意力
            o = flash_attn_varlen_func(q, k, v, ..., causal=True)
    else:
        # Decode: flash_attn_with_kvcache 不直接支持 SWA
        # 第一步实现：SWA 和 Full 都走相同的 decode 路径
        # context_lens 参数自然限制了可见范围
        o = flash_attn_with_kvcache(q, k_cache, v_cache, ...)
```

**logit soft-capping：**

```python
# 在 attention score 计算后、softmax 之前应用
# flash_attn 3.x 原生支持 softcap 参数
o = flash_attn_varlen_func(
    q, k, v, ...,
    softcap=self.attn_logit_softcapping,  # 50.0
)
```

> 注意：flash_attn 2.x 不支持 softcap，需要 3.x 或降级到 eager attention。
> 检查当前 nano-vllm 使用的 flash_attn 版本，如果是 2.x 需要升级或用 eager fallback。

**post-norm：**

```python
class Gemma2Block(nn.Module):
    def __init__(self, layer_id, config):
        ...
        # Qwen3 只有 pre-norm；Gemma 2 加了 post-norm
        self.pre_attn_norm = RMSNorm(config.hidden_size)
        self.post_attn_norm = RMSNorm(config.hidden_size)  # 新增
        self.pre_ffn_norm = RMSNorm(config.hidden_size)
        self.post_ffn_norm = RMSNorm(config.hidden_size)    # 新增

    def forward(self, x, residual):
        # Attention sub-layer
        h, residual = self.pre_attn_norm(x, residual)
        h = self.attn(h)
        h = self.post_attn_norm(h)  # 新增
        
        # FFN sub-layer
        h, residual = self.pre_ffn_norm(h, residual)
        h = self.ffn(h)
        h = self.post_ffn_norm(h)    # 新增
        
        return h, residual
```

**FFN 差异：**

Gemma 2 用 GeGLU（和 Qwen3 的 SwiGLU 类似，把 SiLU 换成 GELU）：

```python
class Gemma2MLP(nn.Module):
    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        # GeGLU: GELU(gate) * up，而不是 SiLU(gate) * up
        return self.down_proj(F.gelu(gate, approximate="tanh") * up)
```

**final logit softcapping：**

```python
class Gemma2ForCausalLM(nn.Module):
    def compute_logits(self, hidden_states):
        logits = self.lm_head(hidden_states)
        # final logit soft-capping
        logits = 30.0 * torch.tanh(logits / 30.0)
        return logits
```

### 1.2 model_runner 模型路由

修改 `model_runner.py` 让它根据 config 选择模型类：

```python
# model_runner.py __init__
if hf_config.model_type == "gemma2":
    from nanovllm.models.gemma2 import Gemma2ForCausalLM
    self.model = Gemma2ForCausalLM(hf_config)
elif hf_config.model_type == "qwen3":
    self.model = Qwen3ForCausalLM(hf_config)
```

### 1.3 验证标准

- 加载 `google/gemma-2-2b` 权重
- 喂相同 prompt，对比 nano-vllm vs HF transformers 的 logits（前 10 token）
- FP32 下误差 < 1e-4，BF16 下误差 < 1e-2

---

## 第二步：引入 KVCacheSpec 体系

### 2.1 新文件 `nanovllm/engine/kv_cache_spec.py`

```python
class KVCacheSpec:
    """每层声明自己需要什么类型的 KV cache。"""
    def __init__(self, num_kv_heads, head_dim, dtype, block_size):
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.block_size = block_size

class FullAttentionSpec(KVCacheSpec):
    """标准全历史注意力。cache 永远增长，永不主动释放。"""
    pass

class SlidingWindowSpec(KVCacheSpec):
    """滑动窗口注意力。超出 window 的 KV 可以释放。"""
    def __init__(self, sliding_window: int, **kwargs):
        super().__init__(**kwargs)
        self.sliding_window = sliding_window
```

### 2.2 模型层声明 spec

让 Gemma2 的每一层在初始化后返回自己的 spec：

```python
class Gemma2Attention:
    def get_kv_cache_spec(self) -> KVCacheSpec:
        base = dict(
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            block_size=Sequence.block_size,
        )
        if self.is_sliding:
            return SlidingWindowSpec(sliding_window=self.sliding_window, **base)
        else:
            return FullAttentionSpec(**base)
```

### 2.3 分组逻辑

```python
def get_kv_cache_groups(model) -> list[KVCacheGroup]:
    """扫描模型所有层的 spec，按类型分组。"""
    specs = []
    for module in model.modules():
        if hasattr(module, 'get_kv_cache_spec'):
            specs.append(module.get_kv_cache_spec())
    
    # Gemma 2: 两组
    # group_0: FullAttentionSpec → layers [1, 3, 5, 7, ...]
    # group_1: SlidingWindowSpec → layers [0, 2, 4, 6, ...]
    groups = {}
    for i, spec in enumerate(specs):
        key = type(spec).__name__
        if key not in groups:
            groups[key] = KVCacheGroup(spec=spec, layer_indices=[])
        groups[key].layer_indices.append(i)
    return list(groups.values())
```

这一步只做数据结构声明，不改运行时行为。验证标准：打印分组结果，确认和 Gemma 2 的 1:1 交替模式一致。

---

## 第三步：拆 BlockManager → SingleTypeManager + Coordinator

这是核心工程改造。

### 3.1 `SingleTypeKVCacheManager` 基类

从现有 `BlockManager` 中提取：

```python
class SingleTypeKVCacheManager:
    """管理一种 attention type 的 cache blocks。
    
    所有 group 共享同一个物理 BlockPool（GPU slot / CPU slot），
    但每个 group 有自己的 hash 空间（hash 带 group_id 后缀）。
    """
    def __init__(self, group_id, spec, block_pool):
        self.group_id = group_id
        self.spec = spec
        self.pool = block_pool  # 共享的物理 pool
    
    def compute_hash(self, token_ids, prefix=-1):
        """hash 中编入 group_id，避免不同 group 的 hash 冲突。"""
        h = xxhash.xxh64()
        h.update(self.group_id.to_bytes(4, "little"))  # 关键差异
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()
    
    def find_longest_hit(self, token_ids, max_length) -> int:
        """返回本 group 能命中的最大 prefix 长度。"""
        raise NotImplementedError
```

### 3.2 `FullAttentionManager(SingleTypeKVCacheManager)`

几乎就是现有 `BlockManager` 的逻辑照搬。prefix match 从左到右，LRU eviction，block 永不主动释放。

`find_longest_hit` 实现：
```python
def find_longest_hit(self, token_ids, max_length):
    """从左到右扫描，找到最长连续命中前缀。"""
    h = -1
    hit_len = 0
    for i in range(max_length // self.block_size):
        block_ids = token_ids[i * bs : (i+1) * bs]
        h = self.compute_hash(block_ids, h)
        if h not in self._hash_to_block:
            break
        hit_len += len(block_ids)
    return hit_len
```

### 3.3 `SlidingWindowManager(SingleTypeKVCacheManager)`

关键差异点：

**1. Admission cap：**
```python
def max_blocks_for_seq(self, seq_len):
    """SWA 层最多只需要 ceil(sliding_window / block_size) 个 block。"""
    effective_len = min(seq_len, self.spec.sliding_window)
    return (effective_len + self.block_size - 1) // self.block_size
```

这解决了调度器预留量虚高的问题——SWA 声明了 8192 的 max context，但实际只需要 4096 / block_size 个 block。

**2. Eviction：**
```python
def maybe_evict_window(self, seq, current_pos):
    """当 seq 超出窗口时，释放最老的 block。"""
    window_blocks = self.max_blocks_for_seq(self.spec.sliding_window)
    while len(seq.swa_block_table) > window_blocks:
        old_slot = seq.swa_block_table.pop(0)
        self.pool.release(old_slot)
```

**3. Prefix match：SWA 不参与跨请求 prefix cache。**

这是 SGLang 的做法——SWA 的 block 不进入共享前缀树。原因：SWA 窗口是 per-request 的滚动状态，两个请求即使共享前缀，窗口位置也可能不同。

```python
def find_longest_hit(self, token_ids, max_length):
    """SWA 不参与跨请求 prefix 复用。
    返回 max_length 表示 "我不约束 prefix 长度"。
    
    解释：SWA 层的 cache 是请求独立的，不需要前缀对齐。
    coordinator 取所有 group 的 min 时，SWA 不会拖低整体。
    """
    return max_length
```

> 注意：这个设计意味着 SWA 层在 prefix cache hit 时，不提供任何 KV 复用——需要重新计算 SWA 层的 KV。这在 Gemma 2 的 1:1 交替下意味着只有一半的层能复用 prefix cache。这是正确的行为。

### 3.4 `KVCacheCoordinator`

```python
class KVCacheCoordinator:
    """协调多个 SingleTypeKVCacheManager 的 prefix hit 交集。"""
    
    def __init__(self, managers: list[SingleTypeKVCacheManager]):
        self.managers = managers
        from math import lcm
        self.lcm_block_size = lcm(*[m.block_size for m in managers])
    
    def find_longest_cache_hit(self, token_ids) -> int:
        """不动点迭代：每个 manager 报告能命中多长，取交集。
        
        Gemma 2 的 case 其实很简单：
        - FullAttentionManager 报告实际命中长度 L
        - SlidingWindowManager 报告 max_length（不约束）
        - 结果就是 L，对齐到 lcm_block_size
        
        不动点迭代在 Gemma 2 上一轮就收敛，因为只有两个 group
        且 SWA 不约束长度。但写成迭代形式是为了将来扩展到
        三个及以上 group（V4 的 CSA + HCA + SWA）。
        """
        candidate = len(token_ids)
        candidate = (candidate // self.lcm_block_size) * self.lcm_block_size
        
        converged = False
        while not converged:
            converged = True
            for manager in self.managers:
                hit = manager.find_longest_hit(token_ids, candidate)
                if hit < candidate:
                    candidate = hit
                    candidate = (candidate // self.lcm_block_size) * self.lcm_block_size
                    converged = False
        
        return candidate
```

### 3.5 改造 `Scheduler` 使用 `KVCacheCoordinator`

```python
class Scheduler:
    def __init__(self, config):
        ...
        # 旧：self.block_manager = BlockManager(...)
        # 新：
        full_mgr = FullAttentionManager(group_id=0, ...)
        swa_mgr = SlidingWindowManager(group_id=1, ...)
        self.coordinator = KVCacheCoordinator([full_mgr, swa_mgr])
        
        # 对外暴露 coordinator，接口和原来 block_manager 兼容
        self.block_manager = self.coordinator
```

---

## 第四步：model_runner 支持 per-layer KV cache

### 4.1 异构 KV cache 分配

现有 `allocate_kv_cache()` 给所有层分配相同大小的 KV tensor。Gemma 2 中：
- Full 层：需要完整的 `num_blocks × block_size` cache
- SWA 层：理论上只需要 `ceil(sliding_window / block_size)` 个 block

**第一步简化：仍然给所有层分配相同大小。**

原因：cache manager 层面的节省已经通过 SWA manager 的 eviction 实现了——SWA 层的 block 超出窗口后会被释放回 pool，供其他 request 使用。物理 tensor 还是统一大小，但逻辑上 SWA 层的 block 占用量更低。

### 4.2 per-layer block_tables

这是最关键的 model_runner 改动。目前：

```python
# 现有：一份 block_table 给所有层
block_tables = prepare_block_tables(seqs)  # shape: (batch, max_blocks)
set_context(..., block_tables=block_tables)
```

Gemma 2 的 hybrid cache 下，SWA 层和 Full 层看到的 block_table 不同：

```python
# 改造后：每层拿到自己 group 的 block_table
for layer_id, attn_module in enumerate(model.attention_layers):
    if attn_module.is_sliding:
        block_tables = swa_manager.get_block_tables(seqs)
    else:
        block_tables = full_manager.get_block_tables(seqs)
    attn_module.set_block_table(block_tables)
```

**实现方式：扩展 `Context` 支持 per-group block_tables。**

```python
@dataclass
class Context:
    is_prefill: bool = False
    ...
    block_tables: torch.Tensor | None = None         # 保留兼容
    group_block_tables: dict[int, torch.Tensor] | None = None  # 新增
```

每个 attention 层在 forward 时根据自己的 `group_id` 从 `group_block_tables` 取对应的 block_table。

### 4.3 CUDA Graph 约束

CUDA Graph capture 时，block_tables 的 shape 已经固化。per-group block_tables 意味着需要为每个 group 各 capture 一份 static tensor。

对于 Gemma 2 的两个 group：
```python
self.graph_vars = dict(
    ...
    block_tables_full=torch.zeros(max_bs, max_num_blocks, dtype=torch.int32),
    block_tables_swa=torch.zeros(max_bs, max_swa_blocks, dtype=torch.int32),
)
```

其中 `max_swa_blocks = ceil(sliding_window / block_size)`。

---

## 第五步：端到端验证

### 5.1 数值正确性

```python
# 加载 Gemma 2 2B
model_name = "google/gemma-2-2b"

# HF baseline
from transformers import AutoModelForCausalLM, AutoTokenizer
hf_model = AutoModelForCausalLM.from_pretrained(model_name)
hf_tokenizer = AutoTokenizer.from_pretrained(model_name)

prompt = "The capital of France is"
inputs = hf_tokenizer(prompt, return_tensors="pt")
hf_logits = hf_model(**inputs).logits

# nano-vllm
# ... 加载相同权重，forward 相同 input_ids
# 比较 logits 差异
```

### 5.2 cache 行为验证

```python
# 验证 SWA 层的 cache 确实被 eviction
# 发送一个 > 4096 token 的请求
# 检查 SWA manager 的 block 使用量不超过 ceil(4096/block_size)
# 检查 Full manager 的 block 使用量正常增长
```

### 5.3 prefix cache 交集验证

```python
# 发送两个共享前缀的请求
# 验证 coordinator.find_longest_cache_hit 返回的长度
# 只对齐到 Full 层能命中的部分（SWA 不参与）
# 验证 prefix hit 后 Full 层复用 KV、SWA 层重新计算
```

---

## 文件修改清单

| 文件 | 操作 | 内容 |
|------|------|------|
| `models/gemma2.py` | **新增** | Gemma2Attention + Gemma2Block + Gemma2ForCausalLM |
| `engine/kv_cache_spec.py` | **新增** | KVCacheSpec / FullAttentionSpec / SlidingWindowSpec |
| `engine/kv_cache_manager.py` | **新增** | SingleTypeKVCacheManager / FullAttentionManager / SlidingWindowManager |
| `engine/kv_cache_coordinator.py` | **新增** | KVCacheCoordinator (不动点迭代) |
| `engine/block_manager.py` | **保留** | 不删除，FullAttentionManager 从中提取代码 |
| `engine/model_runner.py` | **修改** | 模型路由 + per-group block_tables + CUDA graph 扩展 |
| `engine/scheduler.py` | **修改** | 使用 coordinator 替代单体 block_manager |
| `utils/context.py` | **修改** | 新增 group_block_tables 字段 |
| `layers/attention.py` | **修改** | Attention.forward 支持读取 per-group block_table |
| `config.py` | **修改** | 新增 sliding_window 配置项 |

---

## 实施顺序和验证节点

```
Week 1: 模型层
├─ Day 1-2: gemma2.py 模型文件（从 qwen3.py 改造）
├─ Day 3:   权重加载 + logit 对齐验证
└─ 验证点：HF vs nano-vllm logits 误差 < 1e-2 (BF16)

Week 2: Spec 体系 + Manager 拆分
├─ Day 1:   kv_cache_spec.py（纯数据结构）
├─ Day 2-3: 从 BlockManager 中提取 FullAttentionManager
├─ Day 4:   SlidingWindowManager
├─ Day 5:   KVCacheCoordinator
└─ 验证点：只用 FullAttentionManager 跑 Qwen3，结果与拆分前完全一致

Week 3: 接入 + 端到端
├─ Day 1-2: scheduler 改用 coordinator
├─ Day 3:   model_runner per-group block_tables
├─ Day 4:   CUDA graph 适配
├─ Day 5:   端到端 benchmark（throughput + prefix cache hit rate）
└─ 验证点：Gemma 2 2B 正确生成 + SWA 层 cache 使用量符合预期

Week 4: 扩展（可选）
├─ Gemma 3 1B（5:1 交替，验证非 1:1 模式）
├─ Ministral 8B（1:3 交替 + attn bias）
└─ 性能优化（SWA 层减少物理分配量）
```

---

## 风险和降级方案

| 风险 | 降级方案 |
|------|--------|
| flash_attn 不支持 softcap | 降级到 `attn_implementation="eager"` 或升级到 flash_attn 3.x |
| per-group block_tables 破坏 CUDA graph | 第一步不用 CUDA graph（enforce_eager=True） |
| weight loader 不兼容 Gemma 2 命名 | 写一个 name mapping dict，从 HF state_dict key 映射到 nano-vllm key |
| SWA eviction 时序错误导致 cache corruption | 先不做 SWA eviction，SWA 层也存全历史（回到统一 cache），只做 mask 级别的 SWA |

最后一条降级方案尤其重要——它意味着即使 cache manager 拆分遇到困难，模型层面的 Gemma 2 支持仍然可以独立交付。**mask-level SWA + 统一 cache** 是一个完全可用的中间状态，只是不节省 SWA 层的显存。