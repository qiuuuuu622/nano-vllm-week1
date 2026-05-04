from collections import deque
from time import time as _now

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.metrics import get_metrics
from dataclasses import dataclass, field

@dataclass
class SchedulerOutput:
    seqs: list[Sequence] = field(default_factory=list)
    is_pure_decode: bool = True   # used by model_runner to decide CUDA graph eligibility
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0

class Scheduler:

    def __init__(self, config: Config):
        self.config = config
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        # Week 2: BlockManager now takes two pool sizes. num_cpu_blocks
        # may be 0 (= Week-1 behaviour: no CPU tier).
        num_cpu_blocks = max(
            config.num_cpu_blocks, config.num_kvcache_blocks
        ) if config.num_cpu_blocks > 0 else config.num_kvcache_blocks
        self.block_manager = BlockManager(
            num_gpu_blocks=config.num_kvcache_blocks,
            num_cpu_blocks=num_cpu_blocks,
            block_size=config.kvcache_block_size,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self._cache_aware = config.cache_aware_scheduling
        self._chunk_size = getattr(config, "long_prefill_token_threshold", None) \
            or config.max_num_batched_tokens

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    # ------------------------------------------------------------------
    # Week 2: cache-aware ordering
    # ------------------------------------------------------------------

    def _cache_aware_reorder(self):
        """Reorder self.waiting so that sequences with the most
        GPU-resident prefix hits come first, followed by sequences
        with CPU-resident hits, followed by cold requests.

        We compute the score once per call. A sequence that has
        already been partially admitted (i.e. seq.block_table is
        non-empty) stays at the front, to preserve chunked-prefill
        progress.

        Scoring rule:
          score = gpu_blocks_hit * 2 + cpu_blocks_hit

        The 2x weight reflects that a GPU hit is ~free while a CPU hit
        requires a swap-in (~1-3ms per block on 4090 PCIe). A more
        refined weight would come from measured swap cost vs forward
        cost, but this is Week 2's rough cut.

        Complexity: O(N_waiting * blocks_per_seq) dict lookups per
        call. For 20 waiting seqs x 80 blocks this is ~1600 lookups,
        on the order of 100us. Cheap compared to a single forward.
        """
        if not self._cache_aware or len(self.waiting) <= 1:
            return
        in_progress = [s for s in self.waiting if s.block_table]
        fresh = [s for s in self.waiting if not s.block_table]
        if not fresh:
            return

        def score(seq: Sequence) -> tuple[int, int]:
            g, c = self.block_manager.cache_score_for_prefix(seq.token_ids)
            return (g * 2 + c, seq.arrival_time * -1)  # FIFO tie-break

        fresh.sort(key=score, reverse=True)
        self.waiting = deque(in_progress + fresh)

    # ------------------------------------------------------------------

    def schedule(self) -> SchedulerOutput:
        """Mixed batch with true chunked-prefill allocation.

        Key difference from Week-3 phase A:
        - Admission no longer requires full-seq block allocation.
        - Each step only allocates blocks for THIS step's chunk.
        - A 16K prompt can start running when the GPU has ~chunk_size
            worth of free blocks, not the full 1000.
        """
        self._cache_aware_reorder()

        out = SchedulerOutput()
        total_budget = self.max_num_batched_tokens
        # Reserve budget for decode so chunked prefill doesn't starve online users.
        # With N running seqs, each wants 1 token/step. Reserve min(num_running, max_num_seqs).
        num_running_decodable = sum(
            1 for s in self.running if s.num_computed_tokens >= s.num_tokens
        )
        decode_reserve = min(num_running_decodable, self.max_num_seqs)
        budget = total_budget - decode_reserve
        chunk_size = getattr(self, "_chunk_size", None) or budget
        
        scheduled_set: set[int] = set()

        # ---- Phase 1: prefill chunks ----
        while (self.waiting
            and len(out.seqs) < self.max_num_seqs
            and budget > 0):
            seq = self.waiting[0]

            # First-time admission: try to start this seq.
            if not seq.block_table:
                # How many tokens will the first chunk cover?
                first_chunk = min(seq.num_tokens, chunk_size, budget)
                if not self.block_manager.can_allocate_initial(seq, first_chunk):
                    # Not enough GPU blocks even for the first chunk.
                    # Don't stall the whole scheduler — let decode run.
                    break
                self.block_manager.allocate_initial(seq, first_chunk)
                if seq.first_schedule_time is None:
                    seq.first_schedule_time = _now()
                seq.num_computed_tokens = seq.num_cached_tokens
                # Note: allocate_initial may have consumed swap-in budget
                # via prefix cache hits — that's fine, they're queued async.

            # Determine this chunk's size
            uncomputed = seq.num_tokens - seq.num_computed_tokens
            assert uncomputed > 0, (
                f"seq {seq.seq_id}: in waiting but already fully prefilled "
                f"(num_computed_tokens={seq.num_computed_tokens}, "
                f"num_tokens={seq.num_tokens})"
            )
            n = min(uncomputed, chunk_size, budget)
            if n == 0:
                break
            # if seq.num_tokens > 5000:
                # print(f"[sched] seq={seq.seq_id} step chunk: "
                #     f"computed={seq.num_computed_tokens} + n={n} "
                #     f"of total {seq.num_tokens} | "
                #     f"chunk_size={chunk_size} budget={budget} "
                #     f"max_num_batched_tokens={self.max_num_batched_tokens}")

            # Ensure block_table covers this chunk's writes.
            # allocate_initial already covered the first chunk; for
            # subsequent chunks we extend incrementally.
            # Not the first chunk — need to extend.
            ok = self.block_manager.allocate_chunk(seq, n)
            if not ok:
                # Can't extend this step; leave seq in waiting and break.
                # (Its KV from prior chunks still sits in GPU slots —
                # those count against availability. Preemption could
                # free things up but we defer that.)
                break

            seq.num_scheduled_tokens = n
            scheduled_set.add(seq.seq_id)
            out.seqs.append(seq)
            out.num_prefill_tokens += n
            budget -= n

            if seq.num_computed_tokens + n >= seq.num_tokens:
                # Last chunk. After forward the seq transitions to RUNNING.
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
                # Continue to try next waiting seq
            else:
                # More chunks to come. Seq stays at waiting[0]. Stop the
                # prefill loop (don't schedule the SAME seq twice).
                break

        # ---- Phase 2: decode ----
        budget += decode_reserve
        for seq in list(self.running):
            if len(out.seqs) >= self.max_num_seqs or budget <= 0:
                break
            if seq.seq_id in scheduled_set:
                continue
            if seq.num_computed_tokens < seq.num_tokens:
                continue  # still prefilling, not yet decoding

            attempts = 0
            while not self.block_manager.can_append(seq):
                victim = self._pick_preempt_victim(scheduled_set, seq)
                if victim is None:
                    break
                self.preempt(victim)
                attempts += 1
                if attempts > self.max_num_seqs:
                    break
            else:
                seq.num_scheduled_tokens = 1
                self.block_manager.may_append(seq)
                out.seqs.append(seq)
                out.num_decode_tokens += 1
                budget -= 1
                continue
            break

        out.is_pure_decode = (out.num_prefill_tokens == 0)

        # Allow empty batch (no assert): this happens when waiting has a
        # too-large seq and running is empty. Engine should treat this as
        # a spin-wait — callers typically don't hit this in practice.
        return out
    
    def _pick_preempt_victim(self, scheduled_set: set[int], requester: Sequence) -> Sequence | None:
        """Pick a seq to preempt to make room for `requester`. 
        Skip seqs already scheduled this step (preempting them mid-batch is illegal)."""
        for cand in reversed(self.running):
            if cand.seq_id in scheduled_set:
                continue
            if cand.seq_id == requester.seq_id:
                continue
            return cand
        return None

    def preempt(self, seq: Sequence):
        get_metrics().block_stats.preemptions += 1
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        seq.num_scheduled_tokens = 0
        self.waiting.appendleft(seq)

    def postprocess(self, out: SchedulerOutput, token_ids: list[int]):
        now = _now()
        for seq, token_id in zip(out.seqs, token_ids):
            is_prefill_chunk = seq.num_computed_tokens < seq.num_tokens

            if is_prefill_chunk:
                # Advance the computed counter
                seq.num_computed_tokens += seq.num_scheduled_tokens
                seq.num_cached_tokens = seq.num_computed_tokens

                # Register any newly-filled blocks for prefix cache reuse
                self.block_manager.finalize_filled_blocks(
                    seq, seq.num_computed_tokens
                )

                seq.num_scheduled_tokens = 0

                if seq.num_computed_tokens < seq.num_tokens:
                    continue  # more chunks coming
                # else: last chunk — fall through to append sampled token

            # Decode or last-chunk-of-prefill
            seq.append_token(token_id)
            if seq.num_completion_tokens == 1 and seq.first_token_time is None:
                seq.first_token_time = now
            seq.num_cached_tokens = seq.num_computed_tokens
            seq.num_scheduled_tokens = 0

            if (not seq.ignore_eos and token_id == self.eos) \
                    or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                seq.finish_time = now
                self.block_manager.deallocate(seq)
                self.running.remove(seq)