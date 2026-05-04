"""Global metrics container for observability.

Week 1 purpose: expose internal cache / timing / memory stats so that
benchmarks can diagnose the difference between baseline and future
optimizations (CPU offload, prefetch, etc.).

Week 2 additions: break down cache_hits into GPU-hit vs CPU-hit, and
add counters for the new async-copy plumbing (swap-ins, write-backs).

Design principle: keep this as a plain data container. The real counters
are updated from BlockManager / Scheduler / ModelRunner at the right
hooks.
"""

import time
from dataclasses import dataclass, field

import torch


@dataclass
class BlockStats:
    # every allocate() or may_append() call counts as one "block request"
    total_block_requests: int = 0
    # block request that reused an existing block (hash matched)
    cache_hits: int = 0
    # block request that needed a fresh block (cold miss)
    cache_misses: int = 0
    # how many times a block was lost forever (hash dropped from table).
    # Week 1: this counts every GPU overwrite. Week 2: the CPU pool
    # is canonical, so true "lost forever" only happens when a CPU
    # block is evicted. GPU evictions (which in Week 1 were always
    # losses) are now zero-copy demotions and counted separately.
    blocks_evicted: int = 0
    # how many preemptions happened (running seq kicked back to waiting)
    preemptions: int = 0

    # --- Week 2: tiered cache breakdown ------------------------------
    # Of cache_hits, how many found the block resident on GPU already.
    gpu_cache_hits: int = 0
    # Of cache_hits, how many had to swap the block in from CPU.
    cpu_cache_hits: int = 0
    # Number of GPU slots demoted back to CPU-canonical (may or may
    # not be a "true" eviction; under Design B these are ~0-cost).
    gpu_evictions: int = 0
    # True CPU evictions: a hash was dropped from the table.
    cpu_evictions: int = 0
    # Number of H2D swap-in copies scheduled. == number of events the
    # compute stream had to wait on.
    swap_in_events: int = 0
    # Number of D2H write-back copies scheduled.
    writebacks_scheduled: int = 0

    # --- Week 2 transfer observability --------------------------------
    # Logical KV blocks transferred CPU -> GPU. This should be compared
    # with cpu_cache_hits to see how much CPU-tier cache was materialized.
    h2d_blocks: int = 0
    # Bytes transferred CPU -> GPU, counted by logical KV payload bytes.
    h2d_bytes: int = 0
    # Logical H2D transfer operations. For the current slot-wise path this
    # is usually equal to h2d_blocks; for future run-based copy this should
    # count runs.
    h2d_ops: int = 0
    # Lower-level copy segments submitted. For the current path this is one
    # copy_ per block; for layer-wise run copy this can be 2*num_layers per run.
    h2d_segments: int = 0
    # CUDA-event measured H2D copy time, accumulated after copies complete.
    h2d_copy_time_s: float = 0.0

    # Logical KV blocks transferred GPU -> CPU.
    d2h_blocks: int = 0
    # Bytes transferred GPU -> CPU.
    d2h_bytes: int = 0
    # Logical D2H transfer operations.
    d2h_ops: int = 0
    # Lower-level D2H copy segments submitted.
    d2h_segments: int = 0
    # CUDA-event measured D2H copy time, accumulated after copies complete.
    d2h_copy_time_s: float = 0.0

    # Copy records still in-flight when snapshot() was called. A non-zero value
    # means transfer time counters are slightly behind the submitted work.
    pending_copy_records: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total else 0.0

    @property
    def gpu_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.gpu_cache_hits / total if total else 0.0

    @property
    def cpu_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cpu_cache_hits / total if total else 0.0


@dataclass
class PhaseStats:
    # cumulative time spent in prefill forward passes (seconds)
    prefill_time_s: float = 0.0
    # cumulative time in decode forward passes
    decode_time_s: float = 0.0
    # number of prefill steps
    num_prefill_steps: int = 0
    # number of decode steps
    num_decode_steps: int = 0
    # total tokens processed during prefill (including cached ones skipped)
    prefill_tokens_scheduled: int = 0
    # tokens actually computed during prefill (= scheduled - cached)
    prefill_tokens_computed: int = 0
    # decode tokens generated
    decode_tokens_generated: int = 0
    # --- Week 2: swap wait time --------------------------------------
    # cumulative wall time spent synchronising the compute stream on
    # swap-in events (i.e. attention stalled waiting for H2D copy).
    # Populated from model_runner.
    swap_wait_time_s: float = 0.0
    # Number of H2D events enqueued as compute-stream dependencies.
    # Note: swap_wait_time_s currently measures CPU-side wait_event enqueue
    # overhead, not a full device synchronization. The actual device-side stall
    # is included in subsequent forward timing.
    swap_wait_events: int = 0


@dataclass
class MemorySample:
    t: float
    allocated_bytes: int
    reserved_bytes: int
    gpu_blocks_used: int
    active_seqs: int
    phase: str  # 'prefill' | 'decode'


@dataclass
class EngineMetrics:
    block_stats: BlockStats = field(default_factory=BlockStats)
    phase_stats: PhaseStats = field(default_factory=PhaseStats)
    memory_trace: list[MemorySample] = field(default_factory=list)
    # timestamp when metrics was last reset (wall-clock)
    t_reset: float = field(default_factory=time.time)

    def reset(self):
        self.block_stats = BlockStats()
        self.phase_stats = PhaseStats()
        self.memory_trace = []
        self.t_reset = time.time()

    def snapshot(self) -> dict:
        """Return a plain-dict snapshot suitable for JSON serialization."""
        bs, ps = self.block_stats, self.phase_stats
        return {
            "elapsed_s": time.time() - self.t_reset,
            # block
            "total_block_requests": bs.total_block_requests,
            "cache_hits": bs.cache_hits,
            "cache_misses": bs.cache_misses,
            "cache_hit_rate": bs.hit_rate,
            "blocks_evicted": bs.blocks_evicted,
            "preemptions": bs.preemptions,
            # week 2 tiered breakdown
            "gpu_cache_hits": bs.gpu_cache_hits,
            "cpu_cache_hits": bs.cpu_cache_hits,
            "gpu_hit_rate": bs.gpu_hit_rate,
            "cpu_hit_rate": bs.cpu_hit_rate,
            "gpu_evictions": bs.gpu_evictions,
            "cpu_evictions": bs.cpu_evictions,
            "swap_in_events": bs.swap_in_events,
            "writebacks_scheduled": bs.writebacks_scheduled,
            # transfer observability
            "h2d_blocks": bs.h2d_blocks,
            "h2d_bytes": bs.h2d_bytes,
            "h2d_gb": bs.h2d_bytes / (1024 ** 3),
            "h2d_ops": bs.h2d_ops,
            "h2d_segments": bs.h2d_segments,
            "h2d_copy_time_s": bs.h2d_copy_time_s,
            "h2d_effective_gbps": (
                bs.h2d_bytes / bs.h2d_copy_time_s / (1024 ** 3)
                if bs.h2d_copy_time_s > 0 else 0.0
            ),
            "d2h_blocks": bs.d2h_blocks,
            "d2h_bytes": bs.d2h_bytes,
            "d2h_gb": bs.d2h_bytes / (1024 ** 3),
            "d2h_ops": bs.d2h_ops,
            "d2h_segments": bs.d2h_segments,
            "d2h_copy_time_s": bs.d2h_copy_time_s,
            "d2h_effective_gbps": (
                bs.d2h_bytes / bs.d2h_copy_time_s / (1024 ** 3)
                if bs.d2h_copy_time_s > 0 else 0.0
            ),
            "pending_copy_records": bs.pending_copy_records,
            # phase
            "prefill_time_s": ps.prefill_time_s,
            "decode_time_s": ps.decode_time_s,
            "num_prefill_steps": ps.num_prefill_steps,
            "num_decode_steps": ps.num_decode_steps,
            "prefill_tokens_scheduled": ps.prefill_tokens_scheduled,
            "prefill_tokens_computed": ps.prefill_tokens_computed,
            "decode_tokens_generated": ps.decode_tokens_generated,
            "swap_wait_time_s": ps.swap_wait_time_s,
            "swap_wait_events": ps.swap_wait_events,
            "swap_wait_per_event_ms": (
                ps.swap_wait_time_s * 1000 / ps.swap_wait_events
                if ps.swap_wait_events > 0 else 0.0
            ),
            # memory
            "memory_trace_len": len(self.memory_trace),
            "memory_peak_bytes": (
                max((s.allocated_bytes for s in self.memory_trace), default=0)
            ),
        }

    def record_memory(self, active_seqs: int, gpu_blocks_used: int, phase: str):
        """Called from ModelRunner after each forward pass."""
        if not torch.cuda.is_available():
            return
        self.memory_trace.append(
            MemorySample(
                t=time.time(),
                allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
                gpu_blocks_used=gpu_blocks_used,
                active_seqs=active_seqs,
                phase=phase,
            )
        )


# --- module-level singleton ---------------------------------------------
# Keeping a singleton avoids threading one more object through every call
# site. Simpler for Week 1. When we introduce CPU offload in Week 2 this
# can remain the same object; we'll just add more fields.
_METRICS = EngineMetrics()


def get_metrics() -> EngineMetrics:
    return _METRICS


def reset_metrics():
    _METRICS.reset()