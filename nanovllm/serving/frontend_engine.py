"""
FrontendEngine — 主进程，asyncio 驱动。

职责:
  1. tokenize 新请求（与 EngineCore 的 GPU forward 并行）
  2. 通过 ZeroMQ IPC 把请求发给 EngineCore 子进程
  3. 持续接收 EngineCore 产出的 token，detokenize，推送给等待的 caller
  4. 管理请求生命周期（超时、取消）

端口分工:
  engine_core_port  : frontend bind PUSH  → core connect PULL   发请求
  engine_output_port: core bind PUSH      → frontend connect PULL 收 token
  engine_ready_port : frontend bind PULL  ← core connect PUSH   一次性握手

关键修复：_wait_for_core_ready() 使用 engine_ready_port（专用握手端口），
不再占用 engine_output_port，彻底消除子进程 bind 冲突。
"""

import asyncio
import logging
import pickle
import uuid
from typing import AsyncIterator

import zmq
import zmq.asyncio
from transformers import AutoTokenizer

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.serving.request import GenerateResponse, TokenOutput
import torch.multiprocessing as mp
from nanovllm.serving.engine_core import run_engine_core

logger = logging.getLogger(__name__)


class FrontendEngine:

    def __init__(self, config: Config):
        self.config = config

        # tokenizer 只在主进程用
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model, use_fast=True
        )

        # request_id → asyncio.Queue[TokenOutput]
        self._output_queues: dict[str, asyncio.Queue] = {}

        # 当前在途请求数
        self._inflight: int = 0

        # ── ZeroMQ (asyncio 模式) ──────────────────────────────
        self._zmq_ctx = zmq.asyncio.Context()

        # frontend bind PUSH → core connect PULL
        self._input_sock: zmq.asyncio.Socket = self._zmq_ctx.socket(zmq.PUSH)
        self._input_sock.bind(
            f"tcp://127.0.0.1:{config.engine_core_port}"
        )

        # core bind PUSH → frontend connect PULL
        self._output_sock: zmq.asyncio.Socket = self._zmq_ctx.socket(zmq.PULL)
        self._output_sock.connect(
            f"tcp://127.0.0.1:{config.engine_output_port}"
        )

        # ── 启动 EngineCore 子进程 ─────────────────────────────
        ctx = mp.get_context("spawn")
        self._core_process = ctx.Process(
            target=run_engine_core,
            args=(config,),
            daemon=True,
        )
        self._core_process.start()
        logger.info(f"EngineCore spawned (pid={self._core_process.pid})")

        # 握手：等 EngineCore 初始化完成
        # 必须在 _output_sock.connect() 之后、uvicorn 启动之前完成
        self._wait_for_core_ready()
        self._closed = False
        self._recv_task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # 握手（同步，使用专用 ready port）
    # ------------------------------------------------------------------

    def _wait_for_core_ready(self):
        """阻塞等待 EngineCore 发来 b"READY"。

        使用 engine_ready_port（默认 5589），与数据通道完全隔离：
          - frontend 这侧 bind PULL
          - engine_core 那侧 connect PUSH，发完 READY 立刻关闭

        不再使用 engine_output_port，彻底消除端口冲突。
        """
        sync_ctx = zmq.Context()
        ready_sock = sync_ctx.socket(zmq.PULL)
        ready_sock.bind(
            f"tcp://127.0.0.1:{self.config.engine_ready_port}"
        )
        timeout_ms = int(self.config.engine_startup_timeout_s * 1000)
        ready_sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        try:
            msg = ready_sock.recv()
            if msg != b"READY":
                raise RuntimeError(
                    f"unexpected handshake from EngineCore: {msg}"
                )
            logger.info("EngineCore handshake OK")
        except zmq.error.Again:
            self._core_process.kill()
            raise TimeoutError(
                f"EngineCore did not send READY within "
                f"{self.config.engine_startup_timeout_s}s"
            )
        finally:
            ready_sock.close()
            sync_ctx.term()

    # ------------------------------------------------------------------
    # asyncio 生命周期
    # ------------------------------------------------------------------

    async def start(self):
        """在 asyncio event loop 启动后调用（FastAPI lifespan 里）。"""
        self._recv_task = asyncio.create_task(
            self._recv_loop(), name="frontend_recv_loop"
        )
        logger.info("FrontendEngine recv loop started")

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    async def _send(self, obj):
        await self._input_sock.send(pickle.dumps(obj))

    async def _recv_loop(self):
        """持续接收 EngineCore 的 TokenOutput，分发到对应队列。"""
        while True:
            try:
                raw = await self._output_sock.recv()
                output: TokenOutput = pickle.loads(raw)
                queue = self._output_queues.get(output.request_id)
                if queue is not None:
                    await queue.put(output)
                else:
                    logger.debug(
                        f"no queue for {output.request_id}, discarding"
                    )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"recv_loop error: {e}")

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def waiting_count(self) -> int:
        return self._inflight

    def get_stats(self) -> dict:
        return {
            "inflight_requests": self._inflight,
            "output_queues":     len(self._output_queues),
            "core_alive":        self._core_process.is_alive(),
        }

    async def generate(
        self,
        sampling_params: SamplingParams,
        prompt: str | None = None,
        prompt_token_ids: list[int] | None = None,
        request_id: str | None = None,
    ) -> AsyncIterator[GenerateResponse]:
        """异步生成器，每产出一个 token yield 一次。

        prompt 和 prompt_token_ids 二选一：
          prompt           — 字符串，服务端 tokenize
          prompt_token_ids — 直接传 token ids，跳过 tokenize（benchmark 用）
        """
        if prompt is None and prompt_token_ids is None:
            raise ValueError("prompt 或 prompt_token_ids 必须提供一个")

        if request_id is None:
            request_id = str(uuid.uuid4())

        # tokenize（在 executor 里跑，不阻塞 event loop）
        if prompt_token_ids is None:
            loop = asyncio.get_event_loop()
            prompt_token_ids = await loop.run_in_executor(
                None, self.tokenizer.encode, prompt
            )

        n_prompt_tokens = len(prompt_token_ids)

        # 注册输出队列
        queue: asyncio.Queue = asyncio.Queue()
        self._output_queues[request_id] = queue
        self._inflight += 1

        # 发给 EngineCore
        await self._send(("add", {
            "request_id":      request_id,
            "token_ids":       prompt_token_ids,
            "sampling_params": sampling_params,
        }))

        # 逐 token 接收并 yield
        try:
            while True:
                try:
                    output: TokenOutput = await asyncio.wait_for(
                        queue.get(),
                        timeout=self.config.request_timeout_s,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        f"request {request_id} timed out after "
                        f"{self.config.request_timeout_s}s"
                    )
                    await self.abort(request_id)
                    return

                # detokenize 增量文本，token_id == -1 表示取消
                text_delta = (
                    self.tokenizer.decode(
                        [output.token_id], skip_special_tokens=True
                    )
                    if output.token_id >= 0
                    else ""
                )

                yield GenerateResponse(
                    request_id=request_id,
                    text_delta=text_delta,
                    token_id=output.token_id,
                    is_finished=output.is_finished,
                    finish_reason=output.finish_reason,
                    prompt_tokens=n_prompt_tokens,
                )

                if output.is_finished:
                    break

        finally:
            self._output_queues.pop(request_id, None)
            self._inflight = max(0, self._inflight - 1)

    async def abort(self, request_id: str):
        """取消一个进行中的请求。"""
        await self._send(("cancel", {"request_id": request_id}))
        self._output_queues.pop(request_id, None)
    
    async def shutdown(self):
        """优雅关闭。可重复调用。"""
        if self._closed:
            return
        self._closed = True

        try:
            await self._send(("exit", {}))
        except Exception:
            pass

        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        try:
            self._input_sock.close(0)
        except Exception:
            pass
        try:
            self._output_sock.close(0)
        except Exception:
            pass
        try:
            self._zmq_ctx.term()
        except Exception:
            pass

        if self._core_process.is_alive():
            self._core_process.join(timeout=10)
            if self._core_process.is_alive():
                self._core_process.kill()
                self._core_process.join(timeout=5)

        logger.info("FrontendEngine shutdown complete")
        