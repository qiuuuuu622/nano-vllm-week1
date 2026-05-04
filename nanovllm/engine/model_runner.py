import pickle
from time import perf_counter as _pc
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.engine.metrics import get_metrics


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group(
                "nccl",
                f"tcp://localhost:{config.dist_port}",
                world_size=self.world_size,
                rank=rank
            )
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self._pending_events: list[torch.cuda.Event] = []
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        """Warmup uses a single batch of max-size prefill seqs.
        This is a mixed-style (actually all-prefill) batch, so it is
        NOT a pure-decode batch -- pass is_pure_decode=False so we
        skip the CUDA graph path (which isn't captured yet anyway)."""
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
            # Week 3: warmup seqs have no cached prefix; num_computed_tokens
            # starts at 0 and this whole chunk is being "computed" now.
            seq.num_computed_tokens = 0
        # is_pure_decode=False because every seq has num_scheduled_tokens > 1
        self.run(seqs, is_pure_decode=False)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        """Unchanged from Week 2. See docstring there."""
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

        # Week 2: CPU KV pool
        if config.num_cpu_blocks <= 0 and config.cpu_cache_gb > 0:
            gb_bytes = int(config.cpu_cache_gb * (1024 ** 3))
            config.num_cpu_blocks = gb_bytes // block_bytes
        if config.num_cpu_blocks > 0:
            prev_dev = torch.get_default_device() if hasattr(torch, "get_default_device") else None
            torch.set_default_device("cpu")
            try:
                self.kv_cache_cpu = torch.empty(
                    2, hf_config.num_hidden_layers, config.num_cpu_blocks,
                    self.block_size, num_kv_heads, head_dim,
                    dtype=hf_config.dtype, pin_memory=True,
                )
            finally:
                if prev_dev is not None:
                    torch.set_default_device(prev_dev)
                else:
                    torch.set_default_device("cuda")
            if self.rank == 0:
                gb = self.kv_cache_cpu.element_size() * self.kv_cache_cpu.numel() / (1024 ** 3)
                print(f"[model_runner] CPU KV pool: "
                      f"{config.num_cpu_blocks} blocks = {gb:.2f} GB (pinned)")
        else:
            self.kv_cache_cpu = None
            if self.rank == 0:
                print(f"[model_runner] CPU KV pool: disabled (Week-1 mode)")

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def set_pending_events(self, events: list[torch.cuda.Event]):
        self._pending_events = events

    def _await_pending_events(self):
        if not self._pending_events:
            return
        t0 = _pc()
        num_events = len(self._pending_events)
        cur = torch.cuda.current_stream()
        for evt in self._pending_events:
            cur.wait_event(evt)
        self._pending_events = []
        dt = _pc() - t0
        ps = get_metrics().phase_stats
        ps.swap_wait_time_s += dt
        ps.swap_wait_events += num_events

    # ------------------------------------------------------------------
    # Week 3: unified prep for mixed batches
    # ------------------------------------------------------------------

    def prepare_batch(self, seqs: list[Sequence], is_pure_decode: bool):
        """Unified input preparation for a mixed batch.

        Each seq contributes seq.num_scheduled_tokens query tokens:
          - decode seq:    num_scheduled_tokens == 1
          - prefill chunk: num_scheduled_tokens >= 1 (last chunk can be 1 too)

        Two output paths:
          * is_pure_decode=True  -> decode-style context (slot_mapping +
            context_lens + block_tables). CUDA graph compatible.
          * is_pure_decode=False -> varlen context (cu_seqlens_q/k +
            max_seqlens + slot_mapping + block_tables). Eager execution.

        Token layout within the batch:
          For each seq in order, we emit tokens [start, end) where
            start = seq.num_computed_tokens
            end   = start + seq.num_scheduled_tokens
          Their K-side context length is `end` (attend to all prior
          positions in the seq plus this step's new q tokens).
        """
        if is_pure_decode:
            return self._prepare_decode_batch(seqs)
        else:
            return self._prepare_mixed_batch(seqs)

    def _prepare_decode_batch(self, seqs: list[Sequence]):
        """Fast path for pure-decode batches (CUDA graph compatible).

        Assumes every seq has num_scheduled_tokens == 1.
        """
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            assert seq.num_scheduled_tokens == 1, (
                f"pure-decode batch contains seq with "
                f"num_scheduled_tokens={seq.num_scheduled_tokens}"
            )
            input_ids.append(seq.last_token)
            # position = index of the NEW token, i.e. len(seq) - 1
            # which equals num_computed_tokens (if num_computed_tokens
            # tracks "already-processed tokens"; see invariant below)
            positions.append(len(seq) - 1)
            # context includes the token we're about to write
            context_lens.append(len(seq))
            # slot where the new K/V will be written: the last position
            # in the last block (offset = last_block_num_tokens - 1)
            slot_mapping.append(
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )

        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)

        set_context(False, slot_mapping=slot_mapping,
                    context_lens=context_lens, block_tables=block_tables)
        self._await_pending_events()
        return input_ids, positions

    def _prepare_mixed_batch(self, seqs: list[Sequence]):
        """Varlen path for batches containing at least one prefill chunk.

        Two kinds of seq live in this batch:
        - Prefill chunk: num_computed_tokens < num_tokens. Feeds the next
            `num_scheduled_tokens` tokens of the prompt.
        - Decode seq:    num_computed_tokens == num_tokens, num_scheduled=1.
            Feeds `last_token` and produces position `num_tokens - 1` (i.e.
            predicts the NEXT token, which doesn't exist in seq yet).
        """
        input_ids: list[int] = []
        positions: list[int] = []
        cu_seqlens_q: list[int] = [0]
        cu_seqlens_k: list[int] = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping: list[int] = []

        for seq in seqs:
            seqlen_q = seq.num_scheduled_tokens
            is_decode = (seq.num_computed_tokens >= seq.num_tokens)

            if is_decode:
                # Decode seq: produce 1 new token at position len(seq) - 1.
                # Its query token = last_token (the token that was appended
                # at the previous decode step). K attends to all tokens
                # including this last one, so seqlen_k = len(seq).
                assert seqlen_q == 1, (
                    f"decode seq {seq.seq_id} has num_scheduled_tokens={seqlen_q}; "
                    f"expected 1"
                )
                start = len(seq) - 1         # position of the query token
                end = start + 1              # exclusive
                seqlen_k = len(seq)
                input_ids.append(seq.last_token)
                positions.append(start)
            else:
                # Prefill chunk: process tokens [num_computed, num_computed + n).
                start = seq.num_computed_tokens
                end = start + seqlen_q
                seqlen_k = end
                assert end <= len(seq), (
                    f"prefill chunk for seq {seq.seq_id} asks [{start},{end}) "
                    f"but len(seq)={len(seq)}"
                )
                input_ids.extend(seq[start:end])
                positions.extend(range(start, end))

            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(max_seqlen_q, seqlen_q)
            max_seqlen_k = max(max_seqlen_k, seqlen_k)

            if not seq.block_table:
                # warmup seqs: no block_table, skip slot_mapping
                continue

            # Per-token slot mapping. Each query token gets written to exactly
            # one KV slot (block_table[pos // block_size] * block_size + pos % block_size).
            # For decode seq: the one slot at position len(seq) - 1.
            # For prefill chunk: slots for positions [start, end).
            for pos in range(start, end):
                block_idx = pos // self.block_size
                offset = pos % self.block_size
                assert block_idx < len(seq.block_table), (
                    f"seq {seq.seq_id}: pos {pos} -> block_idx {block_idx} "
                    f"but block_table len is {len(seq.block_table)}"
                )
                slot = seq.block_table[block_idx] * self.block_size + offset
                slot_mapping.append(slot)

        block_tables = None
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            block_tables = self.prepare_block_tables(seqs)

        input_ids_t = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions_t = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_map_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        set_context(True, cu_q, cu_k, max_seqlen_q, max_seqlen_k,
                    slot_map_t, None, block_tables)
        self._await_pending_events()
        return input_ids_t, positions_t

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_pure_decode: bool):
        """CUDA graph eligibility:
          - must be pure decode (no prefill chunks, no varlen context)
          - must not be in enforce_eager mode
          - batch size must fit captured graph range
        """
        bs = input_ids.size(0)
        if not is_pure_decode or self.enforce_eager or bs > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        # Pure decode: replay graph
        context = get_context()
        graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
        graph_vars = self.graph_vars
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"].fill_(-1)
        graph_vars["slot_mapping"][:bs] = context.slot_mapping
        graph_vars["context_lens"].zero_()
        graph_vars["context_lens"][:bs] = context.context_lens
        graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
        graph.replay()
        return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_pure_decode: bool) -> list[int]:
        """Run one step on a (possibly mixed) batch.

        Week 3: second arg is `is_pure_decode` (was `is_prefill`).
        Semantics flipped: pure decode is the fast, CUDA-graph-able path;
        everything else (including old-style full prefill) goes eager.
        """
        input_ids, positions = self.prepare_batch(seqs, is_pure_decode)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_pure_decode)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        """Unchanged from Week 2. Captures only pure-decode shapes.
        Mixed batches fall back to eager execution."""
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs],
                        context_lens=context_lens[:bs],
                        block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )