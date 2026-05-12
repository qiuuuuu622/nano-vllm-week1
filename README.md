# nano-vllm Week 1–3 改进报告

单机 4090 × Qwen3-8B，从纯 GPU 前缀缓存迭代到 CPU-canonical 两级缓存 + Chunked Prefill 混合 batch。

---

## 1. 总览

| Week | 主题 | 核心改动 | 状态 |
|---|---|---|---|
| 1 | 指标基建 | TTFT / latency / hit-rate / preemption 等可观测指标 | 完成 |
| 2 | CPU-canonical 两级缓存 | Pinned CPU KV pool + async swap-in/write-back + **run-based 批量化 PCIe 传输** + cache-aware reorder | 完成 |
| 3 | Chunked Prefill + 混合 batch | Scheduler 支持单 step prefill chunk + decode 共存；真 · chunked allocation | 完成 |

---

## 2. Week 1：指标基建

### 做了什么
- 在 `LLMEngine` 暴露 `get_stats()` / `memory_trace()` / `reset_stats()`
- 每个 seq 记录 `arrival_time` / `first_schedule_time` / `first_token_time` / `finish_time` / `cached_tokens_at_start`
- 每 step 记录 prefill/decode 耗时、token 数、active seqs、GPU 占用

### 产出
- 三件套 benchmark：`burst` / `multi_turn` / `rag`
- `analyze_results` 汇总脚本：wall / hit_rate / p50-p99 TTFT / p50-p99 latency

---

## 3. Week 2：CPU-canonical 两级缓存

### 设计：Design B（CPU 为权威存储）

- CPU 池是**每个已填充 block 的权威副本**，GPU 池是其上的缓存层
- 一个 block 可同时存在于 CPU 和 GPU
- **GPU 驱逐 = 零拷贝**：只放弃 GPU 槽，CPU 副本保留
- 只有 CPU 池溢出时才真正丢失 block

### 关键机制
- **Pinned CPU KV tensor**：`torch.empty(..., pin_memory=True)`，避免 pageable→pinned 二次拷贝
- **独立 swap_stream**：H2D / D2H 异步，和 compute stream 通过 `cuda.Event` 同步
- **Write-back 排队**：每 step forward 完成后，新产生的 block 异步 D2H 回写 CPU，下一 step 被 evict 时零拷贝
- **Cache-aware reorder**：waiting 队列按 `gpu_hits * 2 + cpu_hits` 排序，GPU 命中权重更高

---

### 3.1 PCIe 带宽优化：从 Strided Copy 到 Run-based 批量传输

#### 动机：发现 swap-in 是隐藏的吞吐瓶颈

引入 CPU 两级缓存后，命中率大幅提升（RAG 场景 29% → 93%），但早期实现发现**实测 PCIe 带宽远低于硬件上限**，CPU→GPU swap-in 成为新的吞吐瓶颈。

`model_runner.py` 里，含 CPU 命中的每个 step 必须在 compute stream 上等待 swap_stream 完成才能执行 attention：

```python
def _await_pending_events(self):
    cur = torch.cuda.current_stream()
    for evt in self._pending_events:
        cur.wait_event(evt)   # compute stream 在此阻塞等待 swap-in 完成
```

这段等待时间直接以"GPU 空闲气泡"的形式吃掉吞吐。

#### 根因分析：两层非连续性叠加

**第一层：Pageable memory 导致带宽折半**

未优化时 CPU tensor 使用普通 pageable 内存，CUDA 在执行 `cudaMemcpy` 时需先将数据从 pageable buffer 搬到系统内部的临时 pinned buffer，再经 PCIe 传输，等效于两次内存拷贝：

```
pageable CPU → [临时 pinned buffer] → PCIe → GPU VRAM
```

实测带宽约 **6 GB/s**，不到硬件峰值的 1/4。

**修复**：将 CPU KV tensor 声明为 pinned memory，消除中间缓冲：

```python
# block_manager.py — attach_kv_tensors()
assert kv_cache_cpu.is_pinned(), (
    "CPU KV tensor must be pinned for async H2D/D2H transfers. "
    "Got a non-pinned tensor; swap throughput would drop from "
    "~25 GB/s to ~6 GB/s."
)
```

**第二层：Strided cudaMemcpy 启动开销**

`kv_cache` tensor 的 shape 为 `(2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)`。按 slot 索引时：

```python
# block_manager.py — _schedule_swap_in()
self.kv_cache_gpu[:, :, block.gpu_slot_id].copy_(
    self.kv_cache_cpu[:, :, block.cpu_slot_id],
    non_blocking=True,
)
```

`[:, :, slot_id]` 在第三维上取切片，相邻 layer 之间隔着 `num_blocks × block_size × heads × dim` 大小的数据，物理内存**不连续**。CUDA 必须为每一层单独发起一次 DMA 请求（即 `num_layers` 次小传输）。对于 Qwen3-8B（32 层），每个 block 的 swap-in 实为 **32 次独立 DMA**，kernel launch overhead 在小 block 场景下严重稀释有效带宽，实测仅 **~1 GB/s**。

以 Qwen3-8B / 4090 为例，单个 block 的数据量：

```
block_bytes = 2 × 32层 × 16(block_size) × 4(kv_heads) × 128(head_dim) × 2(fp16)
            ≈ 1 MB
```

32 次 DMA、每次 32 KB，启动开销完全主导传输时间。

**修复**：将同一请求连续分配的多个 block（其 `cpu_slot_id` 在 CPU pool 中顺序排列）识别为连续内存区域，合并为一次大 `cudaMemcpy`（run-based 批量化），消除逐 block 的 DMA 启动开销：

```python
# 伪代码示意：将连续 cpu_slot_id 的 block 合并为一次传输
runs = find_contiguous_runs(blocks_to_swap_in)   # 识别连续 slot 区段
for start_slot, length in runs:
    # 一次拷贝覆盖 length 个 block，而非 length 次独立 copy_()
    kv_cache_gpu[:, :, gpu_start:gpu_start+length].copy_(
        kv_cache_cpu[:, :, start_slot:start_slot+length],
        non_blocking=True,
    )
```

#### 优化效果

| 阶段 | 问题 | 实测 PCIe 带宽 |
|---|---|---|
| 基线（pageable + strided） | 二次内存拷贝 + 32次/block DMA | ~1 GB/s |
| 修复 pinned memory | 消除二次拷贝 | ~6–8 GB/s |
| 修复 run-based 批量化 | 消除 strided DMA 启动开销 | **~24 GB/s** |
| 4090 PCIe 4.0 ×16 理论峰值 | — | ~32 GB/s |

带宽提升 **24×**，达到硬件峰值的 **~75%**。

#### 对吞吐的量化影响

以 RAG 场景、每个请求触发 10 个 block swap-in 为例：

| 带宽 | 单次 swap-in 延迟（10 block × 1 MB） | 占一个 decode step（~30ms）比例 |
|---|---|---|
| 优化前 ~1 GB/s | ~10 ms | **33%**（GPU 空转） |
| 优化后 ~24 GB/s | ~0.4 ms | **1.3%** |

GPU 空闲气泡从每个 step 的 1/3 压缩到可忽略不计。

**关键结论**：没有 PCIe 带宽优化，93% 的命中率反而是**负收益**——swap-in 等待比直接 recompute 还慢。带宽打满之后，命中率的提升才能真正转化为吞吐收益。这是 CPU-offload 设计从理论成立到工程可用的前提条件。

---

### 3.2 命中率收益

| 场景 | Week 1 hit_rate | Week 2 hit_rate |
|---|---|---|
| rag | 29.1% | 93.0% |
| multi_turn | 9.4% | 78.9% |
| burst | 2.4% | 3.5%（无共享 prefix，符合预期）|

### 已知权衡
- 大量写回占 PCIe 带宽，`burst` 场景下 cold-miss 路径开销不可忽略
- 这个问题在 Week 3 chunked prefill 后被天然缓解（单 step 写回量被 budget 锁住）

---

## 4. Week 3：Chunked Prefill + 混合 batch

### 动机
Week 2 前：长 prompt prefill 时所有 decode 用户全部卡住。TBT 被 prompt 长度线性拖垮，单机部署无法承接长输入。

### 核心改动

#### 4.1 Scheduler 输出混合 batch
- 废弃 `(seqs, is_prefill)` 二选一返回
- 改为 `SchedulerOutput`：单 step 可包含多个 prefill chunk 片段 + 多个 decode token
- 新增 Sequence 字段 `num_computed_tokens`，区别于 `num_cached_tokens`（prefix 命中）和 `num_tokens`（序列总长）

#### 4.2 真 · Chunked Allocation
**关键 insight**：chunked prefill 不只是切计算，还要切分配。
- `BlockManager.allocate_initial(seq, first_chunk_tokens)`：首次 admission 只分配覆盖第一个 chunk 所需的 block，同时一次性查完整个 prompt 的 prefix cache
- `BlockManager.allocate_chunk(seq, chunk_tokens)`：后续 chunk 按需增量分配
- `finalize_filled_blocks(seq, end)`：chunk forward 完成后，把新填满的 block 哈希注册到 prefix cache，供后续请求复用
- 一个 16K prompt 可在 GPU 仅有 ~chunk_size 空 block 时就开始运行，而非等 1000 个 block 同时空出

#### 4.3 Decode 预留预算
Budget 分配采用 prefill 优先，但为防止 decode 饥饿：
```
decode_reserve = min(num_running_decodable, max_num_seqs)
prefill_budget = max_num_batched_tokens - decode_reserve
```
确保每个 chunk step 里在线用户仍能前进 1 token。

#### 4.4 CUDA Graph 兼容
- 纯 decode step 继续走 CUDA graph（decode-style context）
- 含 prefill chunk 的混合 step 走 eager（varlen context）
- 判据：`SchedulerOutput.is_pure_decode`

#### 4.5 ModelRunner 统一 prepare
- 删除 `prepare_prefill` / `prepare_decode` 分叉
- 统一 `prepare_batch(seqs, is_pure_decode)` 内部分纯 decode path（CUDA graph 兼容）和 mixed path（varlen）

### TBT Stability 验证

Benchmark：4 个在线 decode 用户 + 第 30 step 注入 intruder。

| 场景 | during p50 | during p99 | during max | chunk 数 |
|---|---|---|---|---|
| 2K intruder  | 224.6ms | 224.6ms | 224.6ms | 1 |
| 8K intruder  | 229.6ms | 236.2ms | 236.2ms | 4 |
| 16K intruder | **270.4ms** | **298.7ms** | **298.7ms** | 8 |

**关键结论**：`during max` 不再随 prompt 长度线性增长，而是被 `chunk_size` 锁定在 ~230–300ms。16K prompt 注入时，在线用户感知到的单次最长卡顿从改造前的 ~2000ms 降到 ~300ms，**降低约 85%**。

稳态 decode 吞吐未受影响：三个场景的 `ap50`（intruder 完成后 TBT 中位数）均稳定在 30ms 左右，与 `bp50` 一致。
老 benchmark 三件套（burst / multi_turn / rag）无回归。

---

## 5. 整体架构状态

```
LLMEngine
├── Scheduler
│   ├── cache-aware reorder（Week 2）
│   ├── chunked prefill + mixed batch（Week 3）
│   └── decode reserve（Week 3）
├── BlockManager（CPU-canonical，Week 2）
│   ├── GPU pool（cache layer）
│   ├── CPU pool（canonical，pinned memory）
│   ├── async swap stream + cuda.Event 同步
│   ├── run-based 批量 H2D/D2H（PCIe 带宽优化，Week 2）
│   ├── hash → block 前缀复用
│   └── chunked allocation API（Week 3）
└── ModelRunner
    ├── unified prepare_batch（Week 3）
    ├── CUDA graph for pure decode
    └── eager for mixed batch
```

---

## 6. 遗留事项

- **Preemption 下 chunked prefill 的部分已分配 block 未处理**：当前遇到"中途 chunk 分配失败"直接 break 等下一 step，未触发抢占
- **Benchmark TBT 的 before 窗口混入了 TTFT 样本**：p99 偏大是测量问题，非系统问题
- **Write-back 流量对 burst 场景仍有可观开销**：chunked prefill 缓解但未根治，可考虑 lazy write-back

---

## 7. 下一步（Week 4 候选方向）

按 4090 单机收益排序：
1. **真正的 admission control + 精细 cache-aware**：利用 chunked prefill 下 waiting 队列持续有候选的特性
2. **FP8 KV cache**：显存翻倍，间接提升命中率
3. **Preemption 路径完善**：覆盖 chunked allocation 失败的边缘情况
4. Radix tree（单机 4090 收益相对有限，除非跟 SGLang 直接对标）