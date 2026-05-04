import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    long_prefill_token_threshold: int = 2048
    dist_port = 2333
    # --- Week 2 ---
    cpu_cache_gb: float = 0.0
    num_cpu_blocks: int = -1
    cache_aware_scheduling: bool = True

    # --- Week 4: Serving ---
    engine_core_port: int = 5567       # frontend → core（发请求）
    engine_output_port: int = 5588     # core → frontend（发 token）
    engine_ready_port: int = 5589      # core → frontend（握手专用，只用一次）
    max_waiting_requests: int = 1000
    request_timeout_s: float = 300.0
    engine_startup_timeout_s: float = 60.0

    def __post_init__(self):
        assert os.path.isdir(self.model), f"model dir not found: {self.model}"
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.cpu_cache_gb >= 0
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(
            self.max_model_len, self.hf_config.max_position_embeddings
        )