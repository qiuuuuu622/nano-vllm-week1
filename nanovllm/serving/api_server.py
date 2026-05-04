"""nanovllm API Server

启动方式:
    python -m nanovllm.serving.api_server \
        --model /home/ubuntu/huggingface/Qwen3-8B \
        --port 8000

接口:
    POST /v1/generate   生成接口，支持流式和非流式
    GET  /health        健康检查
    GET  /v1/stats      引擎统计（块使用率、缓存命中率等）

端口设计（三个端口职责分离，避免冲突）:
    engine_core_port  (默认 5567): frontend PUSH → core PULL  发请求
    engine_output_port(默认 5588): core PUSH → frontend PULL  发 token
    engine_ready_port (默认 5589): core PUSH → frontend PULL  一次性握手
"""

import argparse
import json
import logging
import sys
import time
import os
from contextlib import asynccontextmanager
import asyncio
import signal
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.serving.frontend_engine import FrontendEngine

logging.basicConfig(
    level=logging.INFO,
    format="[api_server] %(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── 全局引擎实例（在 __main__ 里赋值，lifespan 里启动）────────
engine: FrontendEngine | None = None


# ── 生命周期 ──────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    if engine is None:
        logger.error("engine not initialized before uvicorn started")
        sys.exit(1)
    logger.info("starting engine background tasks")
    await engine.start()
    logger.info("engine ready, server accepting requests")
    yield
    logger.info("shutting down engine")
    await engine.shutdown()
    logger.info("engine shutdown complete")


app = FastAPI(
    title="nanovllm API Server",
    version="0.4.0",
    lifespan=lifespan,
)


# ── 请求 / 响应 schema ────────────────────────────────────────

class GenerateRequest(BaseModel):
    # 两种输入方式二选一：
    #   prompt           — 字符串，服务端 tokenize
    #   prompt_token_ids — token id 列表，跳过服务端 tokenize（benchmark 推荐）
    prompt: str | None = Field(default=None)
    prompt_token_ids: list[int] | None = Field(default=None)
    max_tokens: int = Field(default=256, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = Field(default=False)

    def validate_input(self):
        if self.prompt is None and self.prompt_token_ids is None:
            raise ValueError("prompt 或 prompt_token_ids 必须提供一个")
        if self.prompt is not None and self.prompt_token_ids is not None:
            raise ValueError("prompt 和 prompt_token_ids 不能同时提供")


class GenerateResponse(BaseModel):
    text: str
    finish_reason: str | None
    usage: dict | None = None


# ── 中间件：请求耗时日志 ───────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    dt = time.perf_counter() - t0
    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} ({dt*1000:.1f}ms)"
    )
    return response


# ── 接口 ──────────────────────────────────────────────────────

@app.post("/v1/generate")
async def generate(request: GenerateRequest):
    # 输入校验
    try:
        request.validate_input()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 队列满时拒绝新请求
    waiting = engine.waiting_count()
    if waiting >= engine.config.max_waiting_requests:
        raise HTTPException(
            status_code=503,
            detail=f"server busy: {waiting} requests waiting, "
                   f"max={engine.config.max_waiting_requests}",
        )

    params = SamplingParams(
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )

    if request.stream:
        # ── 流式：Server-Sent Events ──────────────────────────
        async def event_stream():
            try:
                async for resp in engine.generate(
                    prompt=request.prompt,
                    prompt_token_ids=request.prompt_token_ids,
                    sampling_params=params,
                ):
                    data = json.dumps(
                        {
                            "token_id":      resp.token_id,
                            "text_delta":    resp.text_delta,
                            "is_finished":   resp.is_finished,
                            "finish_reason": resp.finish_reason,
                        },
                        ensure_ascii=False,
                    )
                    yield f"data: {data}\n\n"
            except Exception as e:
                logger.error(f"stream error: {e}")
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
            finally:
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control":    "no-cache",
                "X-Accel-Buffering": "no",  # 关闭 nginx 缓冲保证实时性
            },
        )

    else:
        # ── 非流式：等全部完成再返回 ──────────────────────────
        full_text = ""
        finish_reason = None
        completion_tokens = 0

        try:
            async for resp in engine.generate(
                prompt=request.prompt,
                prompt_token_ids=request.prompt_token_ids,
                sampling_params=params,
            ):
                full_text += resp.text_delta
                finish_reason = resp.finish_reason
                completion_tokens += 1
        except Exception as e:
            logger.error(f"generation error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

        return GenerateResponse(
            text=full_text,
            finish_reason=finish_reason,
            usage={"completion_tokens": completion_tokens},
        )


@app.get("/health")
async def health():
    """健康检查，供负载均衡器探活。"""
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not initialized")
    return {"status": "ok", "timestamp": time.time()}


@app.get("/v1/stats")
async def stats():
    """引擎内部统计，供 benchmark 和监控使用。"""
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not initialized")
    return engine.get_stats()


# ── CLI 参数解析 ───────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="nanovllm serving API server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 服务器
    ap.add_argument("--model", type=str, required=True,
                    help="模型目录路径（HuggingFace 格式）")
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-level", type=str, default="info",
                    choices=["debug", "info", "warning", "error"])

    # 推理（透传给 Config）
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--enforce-eager", action="store_true", default=False)
    ap.add_argument("--cpu-cache-gb", type=float, default=0.0)
    ap.add_argument("--no-cache-aware", dest="cache_aware_scheduling",
                    action="store_false", default=True)
    ap.add_argument("--kvcache-block-size", type=int, default=256)

    # serving
    ap.add_argument("--max-waiting-requests", type=int, default=1000)
    ap.add_argument("--request-timeout", type=float, default=300.0)
    ap.add_argument("--engine-core-port", type=int, default=5567)
    ap.add_argument("--engine-output-port", type=int, default=5588)
    ap.add_argument("--engine-ready-port", type=int, default=5589)

    return ap.parse_args()


# ── 主入口 ────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    config_kwargs = {
        "max_model_len":          args.max_model_len,
        "max_num_seqs":           args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "tensor_parallel_size":   args.tensor_parallel_size,
        "enforce_eager":          args.enforce_eager,
        "cpu_cache_gb":           args.cpu_cache_gb,
        "cache_aware_scheduling": args.cache_aware_scheduling,
        "kvcache_block_size":     args.kvcache_block_size,
        "max_waiting_requests":   args.max_waiting_requests,
        "request_timeout_s":      args.request_timeout,
        "engine_core_port":       args.engine_core_port,
        "engine_output_port":     args.engine_output_port,
        "engine_ready_port":      args.engine_ready_port,
    }

    logger.info(f"model             = {args.model}")
    logger.info(f"host:port         = {args.host}:{args.port}")
    logger.info(f"engine_core_port  = {args.engine_core_port}")
    logger.info(f"engine_out_port   = {args.engine_output_port}")
    logger.info(f"engine_ready_port = {args.engine_ready_port}")
    logger.info(f"config            = {config_kwargs}")

    # 在 uvicorn 启动前完成引擎初始化（子进程在这里 spawn）
    config = Config(args.model, **config_kwargs)
    engine = FrontendEngine(config)
    

    def _force_exit(signum, frame):
        logger.info(f"received signal {signum}, force exiting")
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass
        os._exit(0)

    signal.signal(signal.SIGINT, _force_exit)
    signal.signal(signal.SIGTERM, _force_exit)
    
    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
            reload=False,
            workers=1,
        )
    finally:
        if engine is not None:
            try:
                asyncio.run(engine.shutdown())
            except Exception:
                pass