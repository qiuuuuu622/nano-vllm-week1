"""Serving 层的数据结构。

三种类型：
  ServingRequest  — FrontendEngine 内部追踪一个请求的完整状态（替代 dict + 裸计数器）
  TokenOutput     — EngineCore → FrontendEngine 的 IPC payload
  GenerateResponse — FrontendEngine → API 层的流式输出单元

设计原则：
  - 没有魔数。取消用 is_cancelled/finish_reason 显式表达，不再用 token_id=-1
  - ServingRequest 自己持有输出队列，避免"状态散落在 3 个 dict 里"
"""

from dataclasses import dataclass, field
from enum import Enum, auto
import asyncio
import time

from nanovllm.sampling_params import SamplingParams


class RequestStatus(Enum):
    WAITING   = auto()   # 已提交到 EngineCore，还没收到任何 token
    STREAMING = auto()   # 已产出至少一个 token，仍在生成
    FINISHED  = auto()   # 正常完成（eos / length）
    CANCELLED = auto()   # 主动取消或超时
    ERROR     = auto()   # 后端错误（例如 EngineCore 死亡）


@dataclass
class ServingRequest:
    """FrontendEngine 管理的请求单元。

    取代原来散在 FrontendEngine 里的三样东西：
      _output_queues[rid]  → ServingRequest.output_queue
      _inflight 计数器      → len(self._requests)
      (没有的状态追踪)      → ServingRequest.status / first_token_time
    """
    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    output_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.time)
    first_token_time: float | None = None

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def is_streaming(self) -> bool:
        return self.status == RequestStatus.STREAMING


@dataclass
class TokenOutput:
    """EngineCore 每步产出，通过 IPC 发给 FrontendEngine。

    字段语义：
      token_id        — 新产出的 token。取消/错误时为 0（frontend 忽略）
      is_finished     — True 表示这个请求到此结束（无论成功/取消/错误）
      finish_reason   — "eos" | "length" | "cancelled" | "engine_died" | None
      is_cancelled    — 取消专用标志，避免 frontend 解析 finish_reason 字符串
      ttft_s / seq_id — 观测字段
    """
    request_id: str
    token_id: int
    is_finished: bool
    finish_reason: str | None = None
    is_cancelled: bool = False
    ttft_s: float | None = None
    seq_id: int = -1


@dataclass
class GenerateResponse:
    """FrontendEngine 暴露给 API server 的流式输出单元。"""
    request_id: str
    text_delta: str              # detokenize 后的增量文本（可能为空字符串）
    token_id: int
    is_finished: bool
    finish_reason: str | None
    prompt_tokens: int = 0       # prompt 的 token 数，用于 usage 统计