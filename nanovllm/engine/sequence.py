from copy import copy
from enum import Enum, auto
from itertools import count
from time import time as _now

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(
        self,
        token_ids: list[int],
        sampling_params: SamplingParams = SamplingParams(),
        request_id: str | None = None,
    ):
        self.seq_id = next(Sequence.counter)
        # serving 层把外部请求 id 挂在 seq 上，避免 EngineCore 维护双向映射。
        # 纯 offline LLMEngine 场景传 None 即可。
        self.request_id = request_id
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0    # tokens that don't need prefill
        self.num_scheduled_tokens = 0
        self.num_computed_tokens: int = 0  # tokens already processed by forward
                                    # invariant: num_cached_tokens <= num_computed_tokens <= num_tokens
                                    # in decode phase: num_computed_tokens == num_tokens (and grows by 1 per step)
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

        # --- Week 1 additions: observability --------------------------------
        # Wall-clock timestamps. None means "not yet reached this stage".
        self.arrival_time = _now()           # when add_request() was called
        self.first_schedule_time = None      # when scheduler first picked it up
        self.first_token_time = None         # when first completion token produced
        self.finish_time = None              # when marked FINISHED
        # How many prompt tokens were hit in prefix cache at schedule time.
        # Populated by scheduler when allocate() runs.
        self.cached_tokens_at_start = 0
        # --------------------------------------------------------------------

        self.num_allocated_blocks: int = 0
        # Invariant: num_allocated_blocks == len(block_table)
        # Invariant: num_allocated_blocks * block_size >= num_computed_tokens
        # (i.e. we never advance computation past the allocated block range)

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size: (i + 1) * self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
        self.num_computed_tokens += 1

    # -- pickling: unchanged for tp, but we deliberately DO NOT ship timing
    # fields or request_id across processes. TP workers don't need them;
    # metrics and request tracking live on rank 0 only.
    def __getstate__(self):
        last_state = (
            self.token_ids
            if self.num_completion_tokens == 0 or self.num_cached_tokens < self.num_tokens
            else self.last_token
        )
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
                self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
         self.num_scheduled_tokens, self.block_table, last_state) = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state