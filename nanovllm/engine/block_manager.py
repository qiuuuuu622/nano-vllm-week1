"""Week 2: CPU-canonical prefix-cache BlockManager.

Design summary (Design B):

    The CPU pool is *canonical* storage for every block that has ever
    been filled. The GPU pool is a cache layered on top. A block may
    live in both the CPU and GPU pools simultaneously. Eviction from
    the GPU is a zero-copy operation: we just drop the GPU slot and
    leave the CPU copy in place. Only when the CPU pool itself
    overflows do we truly lose a block.

Invariants (all enforced by asserts on the hot path):

    (I1) Every Block with hash != -1 occupies exactly one CPU slot.
    (I2) A Block may *additionally* occupy one GPU slot. When it does,
         gpu_slot_id is not None and gpu_to_block[gpu_slot_id] is this
         block.
    (I3) hash_to_block[h] is the Block for hash h if and only if that
         block is live (ref_count > 0 or still in the hash map as a
         cache-ready copy). Dropping a hash from this map is the
         moment a block is "truly evicted".
    (I4) A block's KV data on CPU is consistent with the KV data that
         was most recently on GPU -- except during a narrow window
         between gpu-write and write-back completion. That window is
         tracked by wb_event.

Terminology:

    "gpu slot" / "cpu slot"  - physical storage location (an int index
                               into the corresponding torch tensor).
    "block"                  - a logical cache entry, identified by its
                               hash. A block always has one cpu slot,
                               sometimes additionally a gpu slot.

What Week 2 adds compared to the Week 1 baseline:

    - Two physical tensors: kv_cache_gpu (as before) and kv_cache_cpu
      (new, pinned memory, many times larger).
    - allocate() returns a list of cuda Events that downstream code
      (model_runner) must wait on before running attention.
    - Blocks that the engine just computed enqueue a write-back (D2H
      async copy) that happens on swap_stream during subsequent compute.
    - Eviction picks a victim whose write-back has completed and drops
      its GPU slot with no extra copy.

Run-based batched copy optimization:

    The original implementation issued one cudaMemcpy per block via
    kv[:, :, slot].copy_(...), which is a strided view that PyTorch
    internally splits into 2*L tiny copies. Empirically this caps
    H2D throughput at ~4-5 GB/s and D2H at ~1 GB/s on PCIe 4.0 x16,
    far below the ~25 GB/s link rate.

    The optimization batches all queued swap-ins (and writebacks)
    into runs where (cpu_slot, gpu_slot) pairs are simultaneously
    consecutive, then issues one contiguous slice copy per (kv, layer)
    per run. Per the bench_kv_runbased_copy benchmark this hits
    ~23-25 GB/s in all slot-distribution patterns.

    Public API contract is unchanged: _schedule_swap_in(block) still
    accepts a single block. Internally it now queues into
    self._pending_swap_ins and the actual copy is issued when
    pending_events() is called by engine.step() right before forward.
"""

from collections import deque
from dataclasses import dataclass
from time import monotonic as _now
from typing import Optional

import numpy as np
import torch
import xxhash

from nanovllm.engine.sequence import Sequence
from nanovllm.engine.metrics import get_metrics


# ---------------------------------------------------------------------------
# Run detection helper for batched contiguous copies.
#
# Given a list of (cpu_slot, gpu_slot) pairs, group them into maximal
# runs where BOTH the cpu side and the gpu side advance by exactly 1.
# Each such run can be turned into a single kv[kv, layer, gs:gs+L] copy
# per (kv, layer), which PyTorch dispatches as one contiguous cudaMemcpy.
#
# The caller is responsible for ordering the input list to maximise run
# length (we sort by (cpu_slot, gpu_slot) before calling).
# ---------------------------------------------------------------------------


def _detect_runs(pairs):
    """Group (cpu_slot, gpu_slot) pairs into runs where BOTH sides
    advance by exactly 1. Returns list of (cpu_start, gpu_start, length).
    """
    if not pairs:
        return []
    runs = []
    cs, gs = pairs[0]
    length = 1
    for i in range(1, len(pairs)):
        c, g = pairs[i]
        if c == cs + length and g == gs + length:
            length += 1
        else:
            runs.append((cs, gs, length))
            cs, gs = c, g
            length = 1
    runs.append((cs, gs, length))
    return runs


@dataclass
class CopyRecord:
    """A non-blocking CUDA copy measurement record.

    start_event/end_event are recorded on the swap stream around the copy
    work. We do not call elapsed_time() until end_event.query() is true, so
    metrics collection does not synchronize or perturb the hot path.
    """

    direction: str  # "h2d" or "d2h"
    blocks: int
    bytes: int
    ops: int
    segments: int
    start_event: torch.cuda.Event
    end_event: torch.cuda.Event


class Block:
    """A logical cache entry, always resident on CPU, optionally on GPU.

    See module docstring for invariants. Once a Block's cpu_slot_id is
    assigned at construction, it does NOT change for the lifetime of the
    block. gpu_slot_id, however, can come and go as the block is
    promoted to GPU or evicted back down to CPU-only.
    """

    __slots__ = (
        "cpu_slot_id",
        "gpu_slot_id",
        "ref_count",
        "hash",
        "token_ids",
        "last_access_time",
        "access_count",
        "wb_event",
        "wb_pending",
    )

    def __init__(self, cpu_slot_id: int):
        self.cpu_slot_id: int = cpu_slot_id
        self.gpu_slot_id: Optional[int] = None
        self.ref_count: int = 0
        self.hash: int = -1
        self.token_ids: list[int] = []
        self.last_access_time: float = 0.0
        self.access_count: int = 0
        # wb_event: a cuda Event recorded on swap_stream at the end of
        # a D2H copy. None means either "no write-back needed" or
        # "write-back completed (cleared by finalize)".
        self.wb_event: Optional[torch.cuda.Event] = None
        # wb_pending: True between the moment this block received fresh
        # GPU-side KV data and the moment write-back has been scheduled
        # (or completed). This allows us to distinguish "block that we
        # have not written back yet" from "block already synced".
        self.wb_pending: bool = False

    def touch(self):
        """Mark as recently used (for LRU)."""
        self.last_access_time = _now()
        self.access_count += 1

    def reset(self):
        """Reset for reuse by a brand-new hash. Leaves cpu_slot_id."""
        self.gpu_slot_id = None
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []
        self.last_access_time = _now()
        self.access_count = 0
        self.wb_event = None
        self.wb_pending = False


class BlockManager:
    """CPU-canonical prefix-cache manager.

    The external interface is kept as close to the Week 1 BlockManager
    as possible so that scheduler / model_runner changes stay minimal:

    - can_allocate(seq) -> bool        (unchanged name; different math)
    - allocate(seq)                    (now may return events to wait on
                                         via pending_events())
    - deallocate(seq)                  (unchanged contract)
    - can_append(seq) -> bool          (unchanged)
    - may_append(seq)                  (unchanged contract; may register
                                         a new write-back)

    New surface:

    - pending_events()   -> list[torch.cuda.Event]   drain-and-return
    - pending_writebacks() -> list[Block]            write-back queue
    - finalize_writebacks()                          run at end of step

    The scheduler never calls the last two; the engine does.
    """

    def __init__(
        self,
        num_gpu_blocks: int,
        num_cpu_blocks: int,
        block_size: int,
    ):
        assert num_gpu_blocks > 0
        assert num_cpu_blocks >= num_gpu_blocks, (
            f"CPU pool ({num_cpu_blocks} blocks) must be at least as "
            f"large as GPU pool ({num_gpu_blocks} blocks) because CPU "
            f"is canonical storage."
        )
        self.block_size = block_size
        self.num_gpu_blocks = num_gpu_blocks
        self.num_cpu_blocks = num_cpu_blocks

        # Physical slot -> logical Block. None means the slot is free.
        # CPU slots: backed by kv_cache_cpu; index into pool.
        # GPU slots: backed by kv_cache_gpu; index into pool.
        self._cpu_blocks: list[Optional[Block]] = [None] * num_cpu_blocks
        self._gpu_to_block: list[Optional[Block]] = [None] * num_gpu_blocks

        self._cpu_free: deque[int] = deque(range(num_cpu_blocks))
        self._gpu_free: deque[int] = deque(range(num_gpu_blocks))

        # hash -> Block. Source of truth for "is this hash cached
        # anywhere". A Block in this map is guaranteed to own a CPU
        # slot (invariant I1).
        self._hash_to_block: dict[int, Block] = {}

        # Set of gpu_slot_ids currently in use. Kept in sync with
        # _gpu_to_block: (slot in self._gpu_slots_in_use) <=>
        # (self._gpu_to_block[slot] is not None).
        # Duplicated as a set for O(1) "is this slot used" queries
        # and to keep the Week-1 llm_engine.get_stats() interface
        # working (it reports len(used_block_ids) from scheduler's
        # block_manager). We expose this as used_block_ids.
        self._gpu_slots_in_use: set[int] = set()

        # Async copy plumbing. Lazily created: tests can instantiate
        # BlockManager without a CUDA context.
        self._swap_stream: Optional[torch.cuda.Stream] = None

        # Events that the next forward must wait on (from swap-ins
        # queued during allocate).
        self._pending_events: list[torch.cuda.Event] = []

        # Blocks queued for H2D swap-in. Flushed as a single run-based
        # batched copy by _flush_pending_swap_ins(), which is called
        # from pending_events() before forward.
        self._pending_swap_ins: list[Block] = []

        # Blocks that got new GPU-side KV this step and need a D2H
        # write-back to happen on swap_stream.
        self._pending_writebacks: list[Block] = []

        # CUDA copy records whose end events have not completed yet. These
        # let us accumulate true device-side H2D/D2H copy times without
        # synchronizing the hot path.
        self._pending_copy_records: list[CopyRecord] = []

        # KV tensors. allocate_kv_cache() in model_runner sets these.
        # Shape: (2, num_layers, num_blocks, block_size, num_kv_heads,
        #         head_dim). Index by [:, :, slot_id].
        self.kv_cache_gpu: Optional[torch.Tensor] = None
        self.kv_cache_cpu: Optional[torch.Tensor] = None
        # When False, GPU evictions are "true" evictions that drop the
        # hash from the table (Week-1 behaviour). Set True by
        # attach_kv_tensors() when a real pinned CPU tensor exists.
        self._cpu_tier_enabled: bool = False

    # ------------------------------------------------------------------
    # wiring from model_runner
    # ------------------------------------------------------------------

    def attach_kv_tensors(
        self,
        kv_cache_gpu: torch.Tensor,
        kv_cache_cpu: torch.Tensor,
    ):
        """Called once by ModelRunner after it has allocated the two
        physical KV tensors. We cannot create swap_stream until the
        CUDA context is ready, so it's created here as well."""
        assert kv_cache_gpu.shape[2] == self.num_gpu_blocks
        assert kv_cache_cpu.shape[2] == self.num_cpu_blocks
        assert kv_cache_cpu.is_pinned(), (
            "CPU KV tensor must be pinned for async H2D/D2H transfers. "
            "Got a non-pinned tensor; swap throughput would drop from "
            "~25 GB/s to ~6 GB/s."
        )
        self.kv_cache_gpu = kv_cache_gpu
        self.kv_cache_cpu = kv_cache_cpu
        self._swap_stream = torch.cuda.Stream()
        self._cpu_tier_enabled = True

    # ------------------------------------------------------------------
    # Week-1 compatibility surface used by llm_engine / scheduler
    # ------------------------------------------------------------------

    @property
    def used_block_ids(self) -> set[int]:
        """For llm_engine.get_stats() which reports len(used_block_ids).
        We interpret 'used' as 'currently occupying a GPU slot' -- that
        is what the Week-1 code really wanted to measure."""
        return self._gpu_slots_in_use

    @property
    def free_block_ids(self):
        """Compat shim. Week-1 code occasionally peeks at this; we
        return the GPU-side free deque because 'free' to the Week-1
        scheduler meant 'available to allocate a GPU slot'."""
        return self._gpu_free

    # ------------------------------------------------------------------
    # Hashing (unchanged from Week 1)
    # ------------------------------------------------------------------

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1) -> int:
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    # ------------------------------------------------------------------
    # Low-level slot management
    # ------------------------------------------------------------------

    def _acquire_cpu_slot(self) -> int:
        """Take a free CPU slot. If none are free, evict a CPU-only
        block (one whose gpu_slot_id is None and ref_count == 0),
        which truly loses that hash. This is the only path that
        decrements the global hash table."""
        if not self._cpu_free:
            self._evict_cpu_block()
        slot = self._cpu_free.popleft()
        return slot

    def _acquire_gpu_slot(self) -> tuple[int, Optional[torch.cuda.Event]]:
        """Take a free GPU slot. If none free, evict a GPU block back
        to CPU-only (zero-copy if write-back is done; otherwise we
        record an event we must wait on before reusing this slot)."""
        if not self._gpu_free:
            self._evict_gpu_block()
        slot = self._gpu_free.popleft()
        self._gpu_slots_in_use.add(slot)
        return slot, None

    def _release_gpu_slot(self, slot: int):
        assert slot in self._gpu_slots_in_use, f"gpu slot {slot} not in use"
        self._gpu_slots_in_use.discard(slot)
        self._gpu_to_block[slot] = None
        self._gpu_free.append(slot)

    def _release_cpu_slot(self, slot: int):
        self._cpu_blocks[slot] = None
        self._cpu_free.append(slot)

    def _evict_gpu_block(self):
        """Find a GPU block eligible for eviction and drop its GPU slot.
        The block stays alive in CPU-canonical form; its entry in
        hash_to_block is preserved.

        Policy: LRU over blocks with ref_count == 0 AND gpu_slot_id
        assigned. If write-back for the victim is still in flight, we
        block on its event here -- this is the only point in the
        normal path that can stall on PCIe.

        When cpu_tier_enabled is False (Week-1 fallback), we cannot
        demote to CPU, so the eviction is a true loss: drop the hash
        AND release the CPU slot.
        """
        candidates = [
            self._gpu_to_block[s]
            for s in self._gpu_slots_in_use
            if self._gpu_to_block[s] is not None
            and self._gpu_to_block[s].ref_count == 0
        ]
        if not candidates:
            # All GPU slots are in use by running sequences. This is the
            # legitimate out-of-GPU-memory case; scheduler's
            # can_allocate() should prevent us from reaching here.
            raise RuntimeError(
                "no evictable GPU block: all GPU slots have ref_count > 0; "
                "the scheduler should have back-pressured before now"
            )
        victim = min(candidates, key=lambda b: b.last_access_time)

        if not self._cpu_tier_enabled:
            # Week-1 fallback: no CPU tier. Losing the GPU slot means
            # losing the hash. Drop from hash table, release both slots.
            if victim.hash != -1:
                self._hash_to_block.pop(victim.hash, None)
                get_metrics().block_stats.blocks_evicted += 1
            slot = victim.gpu_slot_id
            assert slot is not None
            victim.gpu_slot_id = None
            self._release_gpu_slot(slot)
            self._release_cpu_slot(victim.cpu_slot_id)
            get_metrics().block_stats.gpu_evictions += 1
            return

        # If write-back was never queued, queue it now. If already
        # queued/in-flight, we rely on swap_stream's in-order semantics:
        # any subsequent copy scheduled on swap_stream (e.g. a swap-in
        # into this newly-freed GPU slot) will run after the write-back
        # completes. So we do NOT block the CPU here. The only cost is
        # that the GPU slot is "dirty with pending write-back" until
        # the stream drains, which is fine because nobody is allowed
        # to issue a compute-stream attention read until we wait on
        # swap_stream via pending_events().
        if victim.wb_pending and victim.wb_event is None:
            # Make sure we don't also flush this block in the
            # post-forward batch -- remove it from the queue first.
            try:
                self._pending_writebacks.remove(victim)
            except ValueError:
                pass
            self._schedule_writeback(victim)
        # Defensive: if a block was queued for swap-in and is now being
        # evicted before the flush, cancel the queue entry. In normal
        # flow this is impossible (queued swap-ins always have ref_count
        # > 0, so they can't be picked as evict victim), but the guard
        # is cheap and protects against future code-path additions.
        try:
            self._pending_swap_ins.remove(victim)
        except ValueError:
            pass
        # Clear event metadata; the slot is released below and the
        # next swap_in scheduled on swap_stream is automatically
        # ordered after any pending write-back.
        victim.wb_event = None
        victim.wb_pending = False

        slot = victim.gpu_slot_id
        assert slot is not None
        victim.gpu_slot_id = None
        self._release_gpu_slot(slot)
        m = get_metrics().block_stats
        m.gpu_evictions += 1

    def _evict_cpu_block(self):
        """CPU-pool is full. Find a block that can be truly lost.
        
        Preferred: a block that lives ONLY on CPU (no GPU copy, ref==0).
        Falls back to: a block whose GPU mirror is also idle (ref==0), in
        which case we drop both the CPU slot AND the GPU slot.
        
        Both paths "truly evict" -- the hash disappears from the table.
        """
        # First try: CPU-only, ref==0, unreferenced
        candidates = [
            self._cpu_blocks[s]
            for s in range(self.num_cpu_blocks)
            if self._cpu_blocks[s] is not None
            and self._cpu_blocks[s].ref_count == 0
            and self._cpu_blocks[s].gpu_slot_id is None
        ]
        # Fallback: any idle block (GPU mirror also unreferenced).
        # Dropping this kind of block drops BOTH slots.
        if not candidates:
            candidates = [
                self._cpu_blocks[s]
                for s in range(self.num_cpu_blocks)
                if self._cpu_blocks[s] is not None
                and self._cpu_blocks[s].ref_count == 0
            ]
        if not candidates:
            raise RuntimeError(
                "no evictable CPU block: all CPU-resident blocks are "
                "currently referenced (ref_count > 0). This means every "
                "single CPU slot is held by a running sequence. Either "
                "the CPU pool is too small (increase --cpu-cache-gb) or "
                "max_num_seqs * max_prompt_blocks is larger than CPU pool."
            )
        victim = min(candidates, key=lambda b: b.last_access_time)

        # Only drop hash if there is one to drop. Partial-fill blocks have
        # hash == -1 and must NEVER be selected above (ref_count == 0
        # implies the block is no longer held by anyone, so a partial-fill
        # block in this state is already orphaned and should have been
        # cleaned up). But defensive check:
        if victim.hash != -1:
            self._hash_to_block.pop(victim.hash, None)

        # Drop GPU slot too if the victim had one.
        if victim.gpu_slot_id is not None:
            gslot = victim.gpu_slot_id
            victim.gpu_slot_id = None
            self._release_gpu_slot(gslot)

        self._release_cpu_slot(victim.cpu_slot_id)
        m = get_metrics().block_stats
        m.cpu_evictions += 1
        m.blocks_evicted += 1  # "true" eviction in Week-1 sense
    
    
    # ------------------------------------------------------------------
    # Async copies and transfer metrics
    # ------------------------------------------------------------------

    def _kv_block_nbytes(self) -> int:
        """Logical bytes in one KV block across K/V and all layers.

        Shape convention: (2, num_layers, num_blocks, block_size, heads, dim).
        The view kv[:, :, 0] may be non-contiguous, but numel still gives the
        logical payload size copied by the current slot-wise implementation.
        """
        assert self.kv_cache_gpu is not None
        return self.kv_cache_gpu[:, :, 0].numel() * self.kv_cache_gpu.element_size()

    def _record_copy_submission(
        self,
        *,
        direction: str,
        blocks: int,
        ops: int,
        segments: int,
        start_event: torch.cuda.Event,
        end_event: torch.cuda.Event,
    ):
        bytes_ = blocks * self._kv_block_nbytes()
        self._pending_copy_records.append(
            CopyRecord(
                direction=direction,
                blocks=blocks,
                bytes=bytes_,
                ops=ops,
                segments=segments,
                start_event=start_event,
                end_event=end_event,
            )
        )

        # Submission counters are updated immediately so snapshots can show
        # how much transfer work has been launched even if timing records are
        # still in-flight.
        m = get_metrics().block_stats
        if direction == "h2d":
            m.h2d_blocks += blocks
            m.h2d_bytes += bytes_
            m.h2d_ops += ops
            m.h2d_segments += segments
        elif direction == "d2h":
            m.d2h_blocks += blocks
            m.d2h_bytes += bytes_
            m.d2h_ops += ops
            m.d2h_segments += segments
        else:
            raise ValueError(f"unknown copy direction: {direction}")
        m.pending_copy_records = len(self._pending_copy_records)

    def finalize_copy_records(self):
        """Poll completed copy records and accumulate CUDA-event copy time.

        This is intentionally non-blocking. Records whose end event is not
        complete remain pending and will be picked up by a later call.
        """
        if not self._pending_copy_records:
            get_metrics().block_stats.pending_copy_records = 0
            return

        remaining: list[CopyRecord] = []
        m = get_metrics().block_stats
        for rec in self._pending_copy_records:
            if rec.end_event.query():
                ms = rec.start_event.elapsed_time(rec.end_event)
                if rec.direction == "h2d":
                    m.h2d_copy_time_s += ms / 1000.0
                elif rec.direction == "d2h":
                    m.d2h_copy_time_s += ms / 1000.0
            else:
                remaining.append(rec)
        self._pending_copy_records = remaining
        m.pending_copy_records = len(self._pending_copy_records)

    # ------------------------------------------------------------------
    # Async copies (run-based batched implementation)
    # ------------------------------------------------------------------

    def _schedule_swap_in(self, block: Block):
        """Queue this block for an H2D swap-in.

        The actual contiguous copy is issued by _flush_pending_swap_ins()
        when the engine calls pending_events() right before forward.
        Returns nothing -- the per-batch event is appended to
        self._pending_events at flush time, and forward waits on that
        single event (which by stream ordering covers every queued copy).
        """
        assert block.gpu_slot_id is not None
        assert block.cpu_slot_id is not None
        assert self._swap_stream is not None
        self._pending_swap_ins.append(block)

    def _schedule_writeback(self, block: Block):
        """Synchronous-ish writeback for a single block.

        Used by _evict_gpu_block when it needs to ensure a block's
        writeback is scheduled before its GPU slot is recycled.
        Calls _flush_writebacks([block]) internally, which becomes a
        single run-based copy of length 1 -- still slightly better than
        the legacy strided slot-wise copy because the slice form is
        contiguous.

        Postcondition: block.wb_event is set.
        """
        assert block.gpu_slot_id is not None
        assert block.wb_pending, "writeback scheduled for block that doesn't need one"
        self._flush_writebacks([block])

    def _flush_pending_swap_ins(self):
        """Issue all queued H2D swap-ins as run-based contiguous copies
        on swap_stream, recording ONE event for the whole batch.

        The event is appended to self._pending_events; forward will
        wait on it before attention. By swap_stream's in-order
        semantics, that single event covers every copy in this batch.

        No-op if the queue is empty.
        """
        if not self._pending_swap_ins:
            return
        assert self.kv_cache_gpu is not None
        assert self.kv_cache_cpu is not None
        assert self._swap_stream is not None

        blocks = self._pending_swap_ins
        self._pending_swap_ins = []

        # Sort by (cpu_slot, gpu_slot) to maximise run length.
        # detect_runs requires both sides to advance by 1; sorting on
        # cpu_slot makes runs cpu-side dense, then gpu-side local
        # clustering (from _gpu_free deque order) does the rest.
        pairs = sorted((b.cpu_slot_id, b.gpu_slot_id) for b in blocks)
        runs = _detect_runs(pairs)
        L = self.kv_cache_gpu.shape[1]

        with torch.cuda.stream(self._swap_stream):
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record(self._swap_stream)

            for cs, gs, length in runs:
                for kv_idx in range(2):
                    for layer_idx in range(L):
                        self.kv_cache_gpu[kv_idx, layer_idx, gs:gs + length].copy_(
                            self.kv_cache_cpu[kv_idx, layer_idx, cs:cs + length],
                            non_blocking=True,
                        )

            end_evt.record(self._swap_stream)

        self._pending_events.append(end_evt)
        self._record_copy_submission(
            direction="h2d",
            blocks=len(pairs),
            ops=len(runs),
            segments=len(runs) * 2 * L,
            start_event=start_evt,
            end_event=end_evt,
        )
        m = get_metrics().block_stats
        # One "swap_in_event" per *event*, not per block. To track block
        # volume use h2d_blocks instead.
        m.swap_in_events += 1

    def _flush_writebacks(self, blocks: list[Block]):
        """Issue D2H writebacks for `blocks` as run-based contiguous
        copies on swap_stream. Records ONE event per block (attached
        to that block's wb_event) so eviction can still query
        per-block writeback completion.

        Why per-block events here but per-batch for swap-in?
            Eviction policy needs "is this specific block's writeback
            done?" via b.wb_event.query(). A single batch event would
            conservatively block all blocks' eviction on the slowest
            in the batch. The marginal cost of an extra cuda.Event per
            block on swap_stream is negligible (~us per record) and
            doesn't add cudaMemcpy launches. We DO still batch the
            actual copies into runs.
        """
        if not blocks:
            return
        assert self.kv_cache_gpu is not None
        assert self.kv_cache_cpu is not None
        assert self._swap_stream is not None

        # Sort by (cpu_slot, gpu_slot) to maximise run length.
        # We keep a parallel block list aligned with sorted pairs so we
        # can attach per-block events after recording them.
        block_pairs = sorted(blocks, key=lambda b: (b.cpu_slot_id, b.gpu_slot_id))
        pairs = [(b.cpu_slot_id, b.gpu_slot_id) for b in block_pairs]
        runs = _detect_runs(pairs)
        L = self.kv_cache_gpu.shape[1]

        with torch.cuda.stream(self._swap_stream):
            batch_start = torch.cuda.Event(enable_timing=True)
            batch_end = torch.cuda.Event(enable_timing=True)
            batch_start.record(self._swap_stream)

            # Issue all run-based copies first.
            for cs, gs, length in runs:
                for kv_idx in range(2):
                    for layer_idx in range(L):
                        self.kv_cache_cpu[kv_idx, layer_idx, cs:cs + length].copy_(
                            self.kv_cache_gpu[kv_idx, layer_idx, gs:gs + length],
                            non_blocking=True,
                        )

            # Now record per-block events. Because everything is on the
            # same stream and FIFO-ordered, an event recorded after all
            # copies completes only after every copy in the batch -- so
            # every block's wb_event signals "all writebacks in this
            # batch done", which is conservative but cheap.
            for b in block_pairs:
                evt = torch.cuda.Event()
                evt.record(self._swap_stream)
                b.wb_event = evt

            batch_end.record(self._swap_stream)

        self._record_copy_submission(
            direction="d2h",
            blocks=len(pairs),
            ops=len(runs),
            segments=len(runs) * 2 * L,
            start_event=batch_start,
            end_event=batch_end,
        )
        m = get_metrics().block_stats
        m.writebacks_scheduled += len(pairs)

    # ------------------------------------------------------------------
    # Public API: allocate / deallocate / may_append
    # ------------------------------------------------------------------

    def num_gpu_slots_available(self) -> int:
        """How many GPU slots we could hand out right now without
        running out, counting evictable blocks. Used by can_allocate."""
        evictable = sum(
            1
            for s in self._gpu_slots_in_use
            if self._gpu_to_block[s] is not None
            and self._gpu_to_block[s].ref_count == 0
        )
        return len(self._gpu_free) + evictable

    def can_allocate(self, seq: Sequence) -> bool:
        """Can we satisfy this sequence's prefill block requirement?

        With CPU-canonical storage, many of the blocks a seq needs
        may already be cached on CPU. Those still need a GPU slot
        (which may involve eviction), so the budget is the same as
        before: we need enough GPU slots (free + evictable) for the
        whole sequence. The CPU side is almost never the bottleneck
        because CPU pool is ~10x larger than GPU.

        (We do a rough CPU-side check too to avoid extreme edge cases.)
        """
        need = seq.num_blocks
        if self.num_gpu_slots_available() < need:
            return False
        # CPU free + evictable CPU-only blocks; since CPU is many times
        # bigger than GPU, this is almost always true. Cheap check:
        # we only need CPU slots for hashes that are NOT already in
        # the map; exact count requires hashing the prompt, which the
        # scheduler does in allocate(). So just confirm we have at
        # least `need` cpu slots reachable.
        if len(self._cpu_free) + self._cpu_evictable_count() < need:
            return False
        return True
    

    def _cpu_evictable_count(self) -> int:
        """Number of CPU slots we can actually reclaim right now.
        
        A slot is evictable if its block's ref_count == 0. That includes
        blocks whose GPU mirror is also idle (eviction drops both slots).
        """
        return sum(
            1
            for b in self._cpu_blocks
            if b is not None and b.ref_count == 0
        )

    def allocate(self, seq: Sequence):
        """Populate seq.block_table with GPU slot ids for each of the
        sequence's blocks. For each block:

            - If the block's hash is cached and on GPU  -> bump ref.
            - If cached on CPU only                     -> acquire a
              GPU slot, queue swap_in, record event.
            - Not cached                                -> acquire
              CPU slot + GPU slot, make a fresh Block,
              register it for write-back later.

        Behaviour mirrors Week 1 in terms of what seq.num_cached_tokens
        ends up being: only *contiguous* prefix hits count, so the
        scheduler's uncached_tokens accounting still works unchanged.
        """
        assert not seq.block_table
        assert self.kv_cache_gpu is not None, "KV tensors not attached"
        metrics = get_metrics().block_stats

        seq.num_cached_tokens = 0
        prefix_still_cached = True
        h: int = -1  # running hash

        for i in range(seq.num_blocks):
            token_ids = seq.block(i)

            if len(token_ids) == self.block_size:
                h = self.compute_hash(token_ids, h)
            else:
                h = -1  # partial tail block never participates in prefix cache

            cached_block = self._hash_to_block.get(h) if h != -1 else None
            hit = cached_block is not None and cached_block.token_ids == token_ids

            metrics.total_block_requests += 1

            if hit:
                metrics.cache_hits += 1
                cached_block.touch()
                if prefix_still_cached:
                    seq.num_cached_tokens += len(token_ids)

                if cached_block.gpu_slot_id is not None:
                    # GPU-resident hit: classic fast path.
                    metrics.gpu_cache_hits += 1
                    cached_block.ref_count += 1
                else:
                    # CPU-resident hit: need to swap in.
                    metrics.cpu_cache_hits += 1
                    gpu_slot, _ = self._acquire_gpu_slot()
                    cached_block.gpu_slot_id = gpu_slot
                    self._gpu_to_block[gpu_slot] = cached_block
                    cached_block.ref_count += 1
                    self._schedule_swap_in(cached_block)

                block = cached_block
            else:
                # Cold miss. Need both a CPU and a GPU slot.
                metrics.cache_misses += 1
                prefix_still_cached = False

                cpu_slot = self._acquire_cpu_slot()
                gpu_slot, _ = self._acquire_gpu_slot()
                block = Block(cpu_slot_id=cpu_slot)
                block.gpu_slot_id = gpu_slot
                block.ref_count = 1
                block.last_access_time = _now()
                self._cpu_blocks[cpu_slot] = block
                self._gpu_to_block[gpu_slot] = block

            if h != -1:
                block.hash = h
                block.token_ids = token_ids
                self._hash_to_block[h] = block
                # New / refreshed block will need its KV synced to CPU
                # after this step's forward completes. For a pure GPU
                # hit we don't need write-back (CPU is already correct
                # for that hash). We only write back when we just
                # wrote GPU-side data -- miss or swap-in after stale
                # data? Only miss can produce new KV. Swap-in just
                # restores existing data, no need to write back.
                if not hit:
                    block.wb_pending = True
                    self._pending_writebacks.append(block)

            # block_table stores GPU slot ids (what model_runner uses
            # to index kv_cache_gpu).
            assert block.gpu_slot_id is not None
            seq.block_table.append(block.gpu_slot_id)

        seq.cached_tokens_at_start = seq.num_cached_tokens

    def deallocate(self, seq: Sequence):
        """Drop this seq's references. Blocks stay alive in the hash
        map (their KV is still valid and reusable by a future request)
        -- that is the whole point of prefix cache. Slot return only
        happens when a later allocate() needs to evict."""
        for gpu_slot in reversed(seq.block_table):
            block = self._gpu_to_block[gpu_slot]
            if block is None:
                # may_append can append a new slot; if that block
                # was later evicted the gpu_to_block entry might have
                # been reassigned. But while the seq holds it,
                # ref_count > 0 prevents eviction. So this should
                # not happen in normal flow.
                continue
            block.ref_count -= 1
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        """Can we extend seq by one decode token? Matches Week-1
        semantics: we only need a new block if the current last token
        is about to overflow its block."""
        need_new_block = (len(seq) % self.block_size == 1)
        if not need_new_block:
            return True
        return self.num_gpu_slots_available() >= 1

    def may_append(self, seq: Sequence):
        """Called during decode. Two cases:
          (a) len(seq) % block_size == 1: we just moved into a new
              block. Allocate a fresh Block (cpu + gpu slot).
          (b) len(seq) % block_size == 0: we just filled the last
              block. Compute its hash and register it.
          (c) otherwise: nothing to do.
        """
        block_table = seq.block_table
        last_gpu_slot = block_table[-1]
        last_block = self._gpu_to_block[last_gpu_slot]

        if len(seq) % self.block_size == 1:
            assert last_block is not None
            assert last_block.hash != -1
            # grow
            cpu_slot = self._acquire_cpu_slot()
            gpu_slot, _ = self._acquire_gpu_slot()
            new_block = Block(cpu_slot_id=cpu_slot)
            new_block.gpu_slot_id = gpu_slot
            new_block.ref_count = 1
            new_block.last_access_time = _now()
            self._cpu_blocks[cpu_slot] = new_block
            self._gpu_to_block[gpu_slot] = new_block
            block_table.append(gpu_slot)
            m = get_metrics().block_stats
            m.total_block_requests += 1
            m.cache_misses += 1
        elif len(seq) % self.block_size == 0:
            assert last_block is not None
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks - 1)
            prev_slot = block_table[-2] if len(block_table) > 1 else None
            prev_hash = (
                self._gpu_to_block[prev_slot].hash
                if prev_slot is not None and self._gpu_to_block[prev_slot] is not None
                else -1
            )
            h = self.compute_hash(token_ids, prev_hash)
            last_block.hash = h
            last_block.token_ids = token_ids
            self._hash_to_block[h] = last_block
            last_block.wb_pending = True
            self._pending_writebacks.append(last_block)
        # else: partial fill; nothing to do.

    # ------------------------------------------------------------------
    # Step lifecycle: called by engine once per step
    # ------------------------------------------------------------------

    def pending_events(self) -> list[torch.cuda.Event]:
        """Drain pending H2D swap-in events.

        Flushes any queued swap-ins as a single run-based contiguous
        copy here -- this is the only place the H2D batch is materialised
        in the normal path. Callers (engine.step) call this exactly once
        per step, right before forward.
        """
        self._flush_pending_swap_ins()
        out = self._pending_events
        self._pending_events = []
        return out

    def schedule_writebacks(self):
        """Run after forward completes. Queue D2H copies for every
        block whose GPU-side KV was just produced as a single run-based
        contiguous batch. Cheap; does not block."""
        if self.kv_cache_gpu is None or not self._pending_writebacks:
            self._pending_writebacks = []
            return

        # Filter eligible blocks. Some may have been evicted mid-step
        # (in which case _evict_gpu_block already issued their writeback
        # synchronously and removed them from the queue, but we double-
        # check here for safety).
        eligible = [
            b for b in self._pending_writebacks
            if b.gpu_slot_id is not None and b.wb_pending
        ]
        self._pending_writebacks = []
        self._flush_writebacks(eligible)

    def finalize_completed_writebacks(self):
        """Optional housekeeping: clear wb_event on blocks whose
        write-back has completed, so the eviction path can recognise
        them as zero-copy victims. Polls, never blocks."""
        # First collect completed transfer timing records. This is non-blocking.
        self.finalize_copy_records()

        # Walk only the GPU-resident blocks; the rest don't matter.
        for slot in list(self._gpu_slots_in_use):
            b = self._gpu_to_block[slot]
            if b is None or b.wb_event is None:
                continue
            if b.wb_event.query():
                b.wb_event = None
                b.wb_pending = False

    # ------------------------------------------------------------------
    # Introspection for metrics / tests
    # ------------------------------------------------------------------

    def stats_snapshot(self) -> dict:
        return {
            "num_gpu_blocks": self.num_gpu_blocks,
            "num_cpu_blocks": self.num_cpu_blocks,
            "gpu_free": len(self._gpu_free),
            "cpu_free": len(self._cpu_free),
            "gpu_in_use": len(self._gpu_slots_in_use),
            "hash_table_size": len(self._hash_to_block),
            "pending_swap_ins": len(self._pending_swap_ins),
            "pending_writebacks": len(self._pending_writebacks),
            "pending_copy_records": len(self._pending_copy_records),
        }

    def cache_score_for_prefix(self, token_ids: list[int]) -> tuple[int, int]:
        """Return (gpu_hit_blocks, cpu_hit_blocks) for the longest
        contiguous prefix of `token_ids`. Used by the cache-aware
        scheduler to rank waiting sequences cheaply.

        This is a read-only probe; it neither touches LRU metadata nor
        ref counts. Runs O(num_blocks) hash + dict-lookups per call.
        """
        gpu_hits = 0
        cpu_hits = 0
        h: int = -1
        n_full_blocks = len(token_ids) // self.block_size
        for i in range(n_full_blocks):
            block_ids = token_ids[i * self.block_size : (i + 1) * self.block_size]
            h = self.compute_hash(block_ids, h)
            b = self._hash_to_block.get(h)
            if b is None or b.token_ids != block_ids:
                break
            if b.gpu_slot_id is not None:
                gpu_hits += 1
            else:
                cpu_hits += 1
        return gpu_hits, cpu_hits
    
    # ------------------------------------------------------------------
    # Week 3: chunked allocation API
    # ------------------------------------------------------------------

    def num_blocks_needed_for(self, num_tokens: int) -> int:
        """How many blocks are needed to store `num_tokens` tokens."""
        if num_tokens <= 0:
            return 0
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_allocate_initial(self, seq: Sequence, first_chunk_tokens: int) -> bool:
        """Check if we can admit `seq` for its FIRST chunk.

        Unlike the old can_allocate (which demanded the full seq's blocks),
        this only requires enough blocks to cover:
        (a) all prefix-cache hits (they need GPU slots via swap-in)
        (b) the first chunk's new tokens

        The exact hit count is unknown without actually hashing the prompt;
        we over-approximate by assuming "all blocks might be cold" then
        subtract: worst case we need `ceil(first_chunk_tokens / block_size)`
        new GPU slots. Prefix-cache hits come on top, but each hit also
        needs a GPU slot (swap-in). So:

            worst_case_blocks_this_chunk =
                ceil(first_chunk_tokens / block_size)    (new cold blocks)
            + (prefix blocks we'd actually hit — but we can't know yet
                without hashing, so we approximate as 0 on the conservative
                side and let allocate_initial handle the real check)

        In practice the first-chunk admission test is just "do we have
        `ceil(first_chunk_tokens / block_size)` GPU slots available." If
        prefix cache later hits, we'll need slightly more — that's handled
        by allocate_initial triggering eviction internally.
        """
        need = self.num_blocks_needed_for(first_chunk_tokens)
        if self.num_gpu_slots_available() < need:
            return False
        # CPU-side: plenty of room in the common case, check cheaply
        if len(self._cpu_free) + self._cpu_evictable_count() < need:
            return False
        return True

    def allocate_initial(self, seq: Sequence, first_chunk_tokens: int):
        """Admit `seq` for its first chunk.

        This does:
        1. Walk the ENTIRE prompt prefix, looking up hashes. Every cached
            prefix block gets a GPU slot (swapping in if CPU-only).
            Sets seq.num_cached_tokens accordingly.
        2. For the first chunk's new (non-cached) tokens, allocate fresh
            block(s) to cover up to `num_cached_tokens + first_chunk_tokens`.
        3. Sets seq.num_allocated_blocks = len(seq.block_table).

        After this, seq is ready for the first forward pass. Subsequent
        chunks call allocate_chunk() to extend.
        """
        assert not seq.block_table
        assert self.kv_cache_gpu is not None, "KV tensors not attached"
        metrics = get_metrics().block_stats

        seq.num_cached_tokens = 0
        prefix_still_cached = True
        h: int = -1

        # Step 1: walk the prefix, detect hits, secure GPU slots for them.
        # We walk ALL full blocks of the prompt so we can correctly set
        # num_cached_tokens (the contiguous hit prefix).
        num_full_blocks = seq.num_tokens // self.block_size
        for i in range(num_full_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)

            cached_block = self._hash_to_block.get(h)
            hit = (cached_block is not None
                and cached_block.token_ids == token_ids
                and prefix_still_cached)

            metrics.total_block_requests += 1

            if not hit:
                # First miss: stop counting cached tokens. Cold blocks will
                # be allocated by step 2 below, per-chunk.
                prefix_still_cached = False
                break

            metrics.cache_hits += 1
            cached_block.touch()
            seq.num_cached_tokens += len(token_ids)

            # Secure GPU slot for this cached block
            if cached_block.gpu_slot_id is not None:
                metrics.gpu_cache_hits += 1
                cached_block.ref_count += 1
            else:
                metrics.cpu_cache_hits += 1
                gpu_slot, _ = self._acquire_gpu_slot()
                cached_block.gpu_slot_id = gpu_slot
                self._gpu_to_block[gpu_slot] = cached_block
                cached_block.ref_count += 1
                self._schedule_swap_in(cached_block)

            seq.block_table.append(cached_block.gpu_slot_id)

        # Step 2: figure out how far this first chunk needs to reach.
        # Chunk computes tokens [num_cached_tokens, num_cached_tokens + first_chunk_tokens).
        # We need block_table to cover up to position (num_cached_tokens + first_chunk_tokens - 1).
        target_end = seq.num_cached_tokens + first_chunk_tokens
        target_end = min(target_end, seq.num_tokens)
        target_blocks = self.num_blocks_needed_for(target_end)

        # Step 3: allocate cold blocks to extend block_table up to target_blocks.
        while len(seq.block_table) < target_blocks:
            metrics.total_block_requests += 1
            metrics.cache_misses += 1
            cpu_slot = self._acquire_cpu_slot()
            gpu_slot, _ = self._acquire_gpu_slot()
            new_block = Block(cpu_slot_id=cpu_slot)
            new_block.gpu_slot_id = gpu_slot
            new_block.ref_count = 1
            new_block.last_access_time = _now()
            self._cpu_blocks[cpu_slot] = new_block
            self._gpu_to_block[gpu_slot] = new_block
            seq.block_table.append(gpu_slot)
            # Note: new_block.hash is still -1 — we'll set it and register
            # in hash_to_block once its KV has been computed (inside may_append-
            # style postprocess or when the chunk that fills it completes).
            # For chunked prefill we do this in allocate_chunk's finalization.

        seq.num_allocated_blocks = len(seq.block_table)
        seq.cached_tokens_at_start = seq.num_cached_tokens

    def allocate_chunk(self, seq: Sequence, chunk_tokens: int) -> bool:
        """Extend `seq`'s block_table to cover the next chunk's needs.

        Precondition: seq has been through allocate_initial; block_table
        is non-empty. seq.num_computed_tokens reflects how far forward
        has progressed.

        This step: we want to compute tokens
        [num_computed_tokens, num_computed_tokens + chunk_tokens).
        So block_table must reach position
        num_computed_tokens + chunk_tokens - 1.

        Returns True if we could secure the needed blocks, False otherwise.
        On False, caller should skip this seq this step (don't advance it).
        """
        assert seq.block_table, "allocate_chunk called before allocate_initial"

        target_end = seq.num_computed_tokens + chunk_tokens
        target_end = min(target_end, seq.num_tokens)
        target_blocks = self.num_blocks_needed_for(target_end)
        new_needed = target_blocks - len(seq.block_table)

        if new_needed <= 0:
            return True  # already covered

        # Check availability first — do NOT partially allocate and then fail.
        if self.num_gpu_slots_available() < new_needed:
            return False
        if len(self._cpu_free) + self._cpu_evictable_count() < new_needed:
            return False

        metrics = get_metrics().block_stats
        for _ in range(new_needed):
            metrics.total_block_requests += 1
            metrics.cache_misses += 1
            cpu_slot = self._acquire_cpu_slot()
            gpu_slot, _ = self._acquire_gpu_slot()
            new_block = Block(cpu_slot_id=cpu_slot)
            new_block.gpu_slot_id = gpu_slot
            new_block.ref_count = 1
            new_block.last_access_time = _now()
            self._cpu_blocks[cpu_slot] = new_block
            self._gpu_to_block[gpu_slot] = new_block
            seq.block_table.append(gpu_slot)

        seq.num_allocated_blocks = len(seq.block_table)
        return True

    def finalize_filled_blocks(self, seq: Sequence, just_computed_end: int):
        """Called after a chunk's forward completes. For every block that
        this chunk just fully filled (i.e. its last token's position is
        inside the block AND the block is now complete), compute its hash
        and register it in hash_to_block for future prefix-cache reuse.

        just_computed_end = seq.num_computed_tokens AFTER the chunk (i.e.
        the position just past the last token this chunk wrote).
        """
        # Blocks that were filled by this chunk: those ending at positions
        # <= just_computed_end. Block i "ends" at position (i+1)*block_size.
        # We only hash fully-filled blocks (tail partial blocks stay unhashed
        # until decode fills them, handled in may_append).
        num_full_blocks = just_computed_end // self.block_size
        # Already-hashed blocks have block.hash != -1; skip them.
        prev_hash = -1
        for i in range(num_full_blocks):
            gpu_slot = seq.block_table[i]
            block = self._gpu_to_block[gpu_slot]
            if block is None:
                continue
            if block.hash != -1:
                # Already registered (from a prior chunk or prefix hit)
                prev_hash = block.hash
                continue
            # Freshly filled this chunk -- hash it now.
            token_ids = seq.block(i)
            if len(token_ids) != self.block_size:
                continue  # partial; skip
            h = self.compute_hash(token_ids, prev_hash)
            block.hash = h
            block.token_ids = token_ids
            self._hash_to_block[h] = block
            block.wb_pending = True
            self._pending_writebacks.append(block)
            prev_hash = h