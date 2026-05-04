import atexit
from dataclasses import fields
from time import perf_counter, time as _now
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.metrics import get_metrics, reset_metrics


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)

        # --- Week 2: attach rank-0's KV tensors to the BlockManager so
        # it can schedule async copies. TP workers don't need this
        # because they don't run the scheduler or BlockManager.
        bm = self.scheduler.block_manager
        kv_cache_cpu = getattr(self.model_runner, "kv_cache_cpu", None)
        if kv_cache_cpu is not None:
            bm.attach_kv_tensors(
                kv_cache_gpu=self.model_runner.kv_cache,
                kv_cache_cpu=kv_cache_cpu,
            )
            self._cpu_tier_enabled = True
        else:
            # Week-1 fallback: no CPU tier. BlockManager still works;
            # it just never hits the swap paths because num_cpu_blocks
            # == num_gpu_blocks and blocks stay in the GPU-only regime
            # whenever possible. To avoid spurious "no CPU tensor"
            # assertions, we attach the GPU tensor as BOTH. Since no
            # block ever becomes CPU-only when cpu==gpu capacity, no
            # swap path is triggered in practice.
            bm.kv_cache_gpu = self.model_runner.kv_cache
            # Leave kv_cache_cpu as None; BlockManager will only assert
            # on it when an actual swap is attempted. In the degenerate
            # mode we never reach that path.
            self._cpu_tier_enabled = False

        self._num_gpu_blocks = config.num_kvcache_blocks
        self._num_cpu_blocks = config.num_cpu_blocks if config.num_cpu_blocks > 0 else 0
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    # ---------- Week 1: public metrics API -------------------------------

    def get_stats(self) -> dict:
        """Return a plain-dict snapshot of internal metrics.

        Benchmarks should call this between phases and dump to JSON.
        """
        # Non-blocking poll of completed transfer timing records before taking
        # the snapshot. This does not synchronize CUDA; in-flight copies remain
        # visible through pending_copy_records.
        if self._cpu_tier_enabled:
            self.scheduler.block_manager.finalize_copy_records()
        snap = get_metrics().snapshot()
        snap["gpu_blocks_total"] = self._num_gpu_blocks
        snap["cpu_blocks_total"] = self._num_cpu_blocks
        snap["cpu_tier_enabled"] = self._cpu_tier_enabled
        snap["gpu_blocks_in_use"] = len(self.scheduler.block_manager.used_block_ids)
        # Also expose a compact view of BlockManager state for debugging.
        snap["bm_state"] = self.scheduler.block_manager.stats_snapshot()
        return snap

    def reset_stats(self):
        reset_metrics()

    def memory_trace(self) -> list[dict]:
        """Return the raw memory samples as a list of dicts for plotting."""
        return [
            {
                "t": s.t,
                "allocated_bytes": s.allocated_bytes,
                "reserved_bytes": s.reserved_bytes,
                "gpu_blocks_used": s.gpu_blocks_used,
                "active_seqs": s.active_seqs,
                "phase": s.phase,
            }
            for s in get_metrics().memory_trace
        ]

    # ---------------------------------------------------------------------

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def step(self):
        out = self.scheduler.schedule()  # SchedulerOutput now
        
        # Week 3 真·chunked allocation: scheduler may return an empty
        # batch if no progress can be made this moment (e.g. waiting
        # head needs more blocks than available, and nothing is decoding).
        # In practice this is rare because decode usually has things to do.
        if not out.seqs:
            # Skip forward; just return an empty tick. Callers should
            # keep looping.
            return [], 0
        
        seqs = out.seqs
        num_tokens = out.num_prefill_tokens if not out.is_pure_decode else -out.num_decode_tokens
        
        
        # Week 2 swap-event handling unchanged
        bm = self.scheduler.block_manager
        if self._cpu_tier_enabled:
            events = bm.pending_events()
            bm.finalize_completed_writebacks()
        else:
            events = []
        self.model_runner.set_pending_events(events)
        
        phase = "decode" if out.is_pure_decode else "mixed"
        t0 = perf_counter()
        # signature changed: pass is_pure_decode instead of is_prefill
        token_ids = self.model_runner.call("run", seqs, out.is_pure_decode)
        t1 = perf_counter()
        dt = t1 - t0
        
        if self._cpu_tier_enabled:
            bm.schedule_writebacks()
        
        ps = get_metrics().phase_stats
        if out.is_pure_decode:
            ps.decode_time_s += dt
            ps.num_decode_steps += 1
            ps.decode_tokens_generated += out.num_decode_tokens
        else:
            ps.prefill_time_s += dt
            ps.num_prefill_steps += 1
            ps.prefill_tokens_computed += out.num_prefill_tokens
            # mixed batch: also count the decode tokens that piggybacked
            ps.decode_tokens_generated += out.num_decode_tokens
        
        get_metrics().record_memory(
            active_seqs=len(seqs),
            gpu_blocks_used=len(self.scheduler.block_manager.used_block_ids),
            phase=phase,
        )
        
        # postprocess signature changed
        self.scheduler.postprocess(out, token_ids)
        
        outputs = [
            (seq.seq_id, seq.completion_token_ids,
            seq.arrival_time, seq.first_schedule_time,
            seq.first_token_time, seq.finish_time,
            seq.num_prompt_tokens, seq.cached_tokens_at_start)
            for seq in seqs if seq.is_finished
        ]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        """Run a batch of prompts to completion.

        Week 1 change: return value now includes timing/cache fields per seq,
        so that benchmarks can compute TTFT / latency / hit-rate distributions.
        """
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True,
                    disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        seq_ids = []
        for prompt, sp in zip(prompts, sampling_params):
            seq_ids.append(self.add_request(prompt, sp))
        outputs: dict[int, dict] = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            elif num_tokens < 0:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for (seq_id, token_ids,
                 arrival, first_sched, first_tok, finish,
                 n_prompt, cached_at_start) in output:
                outputs[seq_id] = {
                    "token_ids": token_ids,
                    "arrival_time": arrival,
                    "first_schedule_time": first_sched,
                    "first_token_time": first_tok,
                    "finish_time": finish,
                    "num_prompt_tokens": n_prompt,
                    "cached_tokens_at_start": cached_at_start,
                }
                pbar.update(1)
        pbar.close()
        # preserve the input order
        result = []
        for seq_id in seq_ids:
            o = outputs[seq_id]
            result.append({
                "text": self.tokenizer.decode(o["token_ids"]),
                "token_ids": o["token_ids"],
                "arrival_time": o["arrival_time"],
                "first_schedule_time": o["first_schedule_time"],
                "first_token_time": o["first_token_time"],
                "finish_time": o["finish_time"],
                "num_prompt_tokens": o["num_prompt_tokens"],
                "cached_tokens_at_start": o["cached_tokens_at_start"],
                # convenience derived fields
                "ttft_s": (
                    o["first_token_time"] - o["arrival_time"]
                    if o["first_token_time"] is not None else None
                ),
                "latency_s": (
                    o["finish_time"] - o["arrival_time"]
                    if o["finish_time"] is not None else None
                ),
                "num_completion_tokens": len(o["token_ids"]),
            })
        return result