"""Online burst benchmark: B concurrent requests arriving at the same instant.

与离线版 burst.py 的核心区别
-----------------------------
离线版:  llm.generate(all_prompts)  — 批量提交，等全部完成才返回
在线版:  asyncio.gather(20 × HTTP)  — 真并发，每个请求独立计时，先完成先返回

在线版测量的指标才是真实用户感知的指标:
  * TTFT (Time To First Token): 用户点击提交到看到第一个字的时间
  * E2E latency: 用户等待完整回答的时间
  * P50 / P99 分布: 大多数用户的体验 vs 最差用户的体验
  * Throughput: 服务端视角的 token/s

使用前提
--------
需要先启动 serving server:
  python -m nanovllm.serving.api_server \\
    --model /root/huggingface/Qwen3-8B \\
    --port 8000

运行示例
--------
  # 基线（无 prefix cache 共享）
python -m benchmarks.benchmark_burst_online \
--model /home/ubuntu/huggingface/Qwen3-8B \
--base-url http://localhost:8000 \
--num-requests 20 \
--prompt-tokens 1000 \
--tag online_baseline
  # 共享前缀（所有请求用同一篇文档）
  python -m benchmarks.benchmark_burst_online --model /home/ubuntu/huggingface/Qwen3-8B --base-url http://localhost:8000 --num-requests 20 --prompt-tokens 1000 --tag online_baseline-prefix --shared-prefix

  # 对比离线版结果
  python -m benchmarks.analyze_results results/burst_*.json

Outputs:
  results/burst_online_<tag>.json
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import dataclass, field

import aiohttp

from nanovllm import SamplingParams
# 复用离线版的 prompt 构建工具，保持 prompt 完全一致，结果才可比
from benchmarks.workload_utils import (
    build_documents,
    build_system_prompt_ids,
    compose_prompt_ids,
)
from random import seed


# ---------------------------------------------------------------------------
# 单请求结果
# ---------------------------------------------------------------------------

@dataclass
class RequestResult:
    request_index: int
    prompt_tokens: int
    # 时间戳（wall clock，perf_counter）
    t_send: float = 0.0
    t_first_token: float | None = None
    t_finish: float | None = None
    # 产出
    completion_tokens: int = 0
    finish_reason: str | None = None
    # 错误
    error: str | None = None

    # ---- 派生指标 ----
    @property
    def ttft_s(self) -> float | None:
        if self.t_first_token is None:
            return None
        return self.t_first_token - self.t_send

    @property
    def latency_s(self) -> float | None:
        if self.t_finish is None:
            return None
        return self.t_finish - self.t_send

    def to_dict(self) -> dict:
        return {
            "request_index": self.request_index,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "ttft_s": self.ttft_s,
            "latency_s": self.latency_s,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# 单请求协程
# ---------------------------------------------------------------------------

async def single_request(
    session: aiohttp.ClientSession,
    url: str,
    prompt_token_ids: list[int],
    sampling_params: SamplingParams,
    request_index: int,
    timeout_s: float = 300.0,
) -> RequestResult:
    """
    发送一个流式请求，逐 token 接收，记录 TTFT 和总延迟。

    协议约定（与 api_server.py 对应）:
      POST /v1/generate
      body: {
        "prompt_token_ids": [...],   # 直接传 token ids，跳过服务端 tokenize
        "max_tokens": int,
        "temperature": float,
        "stream": true,
      }
      response: text/event-stream
        data: {"token_id": int, "text_delta": str,
               "is_finished": bool, "finish_reason": str|null}
    """
    result = RequestResult(
        request_index=request_index,
        prompt_tokens=len(prompt_token_ids),
    )
    result.t_send = time.perf_counter()

    payload = {
        "prompt_token_ids": prompt_token_ids,
        "max_tokens": sampling_params.max_tokens,
        "temperature": sampling_params.temperature,
        "stream": True,
    }

    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with session.post(url, json=payload, timeout=timeout) as resp:
            if resp.status != 200:
                body = await resp.text()
                result.error = f"HTTP {resp.status}: {body[:200]}"
                result.t_finish = time.perf_counter()
                return result

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                # SSE 格式: "data: {...}"
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break

                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError as e:
                    result.error = f"JSON decode error: {e}, raw={data_str[:100]}"
                    break

                # 第一个 token：记录 TTFT
                if result.t_first_token is None:
                    result.t_first_token = time.perf_counter()

                result.completion_tokens += 1

                if data.get("is_finished"):
                    result.finish_reason = data.get("finish_reason")
                    break

    except asyncio.TimeoutError:
        result.error = f"timeout after {timeout_s}s"
    except aiohttp.ClientError as e:
        result.error = f"aiohttp error: {e}"
    except Exception as e:
        result.error = f"unexpected error: {e}"

    result.t_finish = time.perf_counter()
    return result


# ---------------------------------------------------------------------------
# Burst 主逻辑
# ---------------------------------------------------------------------------

async def run_burst(
    base_url: str,
    prompt_token_ids_list: list[list[int]],
    sampling_params: SamplingParams,
    timeout_s: float = 300.0,
    max_connections: int = 100,
) -> tuple[float, float, list[RequestResult]]:
    """
    所有请求同时发出（真正的 burst），asyncio.gather 并发等待。

    返回: (t_wall_start, t_wall_end, results)
    """
    url = f"{base_url}/v1/generate"
    connector = aiohttp.TCPConnector(limit=max_connections)

    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            single_request(
                session=session,
                url=url,
                prompt_token_ids=ids,
                sampling_params=sampling_params,
                request_index=i,
                timeout_s=timeout_s,
            )
            for i, ids in enumerate(prompt_token_ids_list)
        ]

        t_wall_start = time.time()
        # gather 会真正并发地发出所有请求
        # return_exceptions=True 保证一个请求失败不影响其他请求
        results_raw = await asyncio.gather(*tasks, return_exceptions=True)
        t_wall_end = time.time()

    # 把异常转成错误结果，方便统一处理
    results: list[RequestResult] = []
    for i, r in enumerate(results_raw):
        if isinstance(r, Exception):
            err = RequestResult(
                request_index=i,
                prompt_tokens=len(prompt_token_ids_list[i]),
            )
            err.error = str(r)
            err.t_finish = time.perf_counter()
            results.append(err)
        else:
            results.append(r)

    return t_wall_start, t_wall_end, results


# ---------------------------------------------------------------------------
# 统计摘要
# ---------------------------------------------------------------------------

def compute_stats(results: list[RequestResult]) -> dict:
    """计算 TTFT / latency / throughput 的分布统计。"""
    successful = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]

    ttfts = sorted(r.ttft_s for r in successful if r.ttft_s is not None)
    latencies = sorted(r.latency_s for r in successful if r.latency_s is not None)
    total_completion_tokens = sum(r.completion_tokens for r in successful)

    def percentile(data: list[float], p: float) -> float | None:
        if not data:
            return None
        idx = max(0, int(len(data) * p / 100) - 1)
        return data[idx]

    def safe_mean(data: list[float]) -> float | None:
        return statistics.mean(data) if data else None

    # 吞吐：所有请求的完成 token 总量 / 最后一个请求完成的时刻
    # 用 latency 的最大值近似（实际上等于 wall_time）
    wall_time = max((r.latency_s for r in successful if r.latency_s), default=None)
    throughput_tok_s = (
        total_completion_tokens / wall_time if wall_time and wall_time > 0 else None
    )

    return {
        "num_requests": len(results),
        "num_successful": len(successful),
        "num_failed": len(failed),
        "failed_errors": [r.error for r in failed],

        # TTFT 分布（秒）
        "ttft_mean_s": safe_mean(ttfts),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p90_s": percentile(ttfts, 90),
        "ttft_p99_s": percentile(ttfts, 99),
        "ttft_max_s": ttfts[-1] if ttfts else None,

        # E2E latency 分布（秒）
        "latency_mean_s": safe_mean(latencies),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p90_s": percentile(latencies, 90),
        "latency_p99_s": percentile(latencies, 99),
        "latency_max_s": latencies[-1] if latencies else None,

        # 吞吐
        "total_completion_tokens": total_completion_tokens,
        "throughput_tok_s": throughput_tok_s,
    }


# ---------------------------------------------------------------------------
# 打印摘要到终端
# ---------------------------------------------------------------------------

def print_summary(stats: dict, wall_time_s: float) -> None:
    print(f"\n{'='*55}")
    print(f"  burst_online summary")
    print(f"{'='*55}")
    print(f"  requests : {stats['num_successful']}/{stats['num_requests']} succeeded")
    print(f"  wall time: {wall_time_s:.1f}s")
    print(f"")
    print(f"  TTFT (time to first token):")
    print(f"    mean={stats['ttft_mean_s']:.3f}s  "
          f"p50={stats['ttft_p50_s']:.3f}s  "
          f"p90={stats['ttft_p90_s']:.3f}s  "
          f"p99={stats['ttft_p99_s']:.3f}s  "
          f"max={stats['ttft_max_s']:.3f}s")
    print(f"")
    print(f"  E2E latency:")
    print(f"    mean={stats['latency_mean_s']:.3f}s  "
          f"p50={stats['latency_p50_s']:.3f}s  "
          f"p90={stats['latency_p90_s']:.3f}s  "
          f"p99={stats['latency_p99_s']:.3f}s  "
          f"max={stats['latency_max_s']:.3f}s")
    print(f"")
    print(f"  throughput: {stats['throughput_tok_s']:.1f} tok/s  "
          f"({stats['total_completion_tokens']} completion tokens)")
    if stats['num_failed'] > 0:
        print(f"\n  !! {stats['num_failed']} requests failed:")
        for err in stats['failed_errors'][:5]:
            print(f"     {err}")
    print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    seed(0)
    ap = argparse.ArgumentParser(
        description="Online burst benchmark — requires a running api_server"
    )
    path = "/home/ubuntu/huggingface/Qwen3-8B "

    # server
    ap.add_argument("--base-url", default="http://localhost:8000",
                    help="base URL of the running api_server")

    # 和离线版保持完全一致的 prompt 参数，保证 prompt 内容相同
    ap.add_argument("--model", type=str, default=path,
                    help="model path，仅用于 tokenizer，不启动引擎")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--num-requests", type=int, default=20)
    ap.add_argument("--prompt-tokens", type=int, default=10_000)
    ap.add_argument("--system-tokens", type=int, default=500)
    ap.add_argument("--max-completion-tokens", type=int, default=128)
    ap.add_argument("--shared-prefix", action="store_true")
    ap.add_argument("--seed", type=int, default=0)

    # 在线版特有参数
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="单请求超时时间（秒）")
    ap.add_argument("--max-connections", type=int, default=100,
                    help="HTTP 连接池大小，应 >= num-requests")
    ap.add_argument("--temperature", type=float, default=0.1)

    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 构建 prompts（和离线版完全一样，保证可比性）----------------
    print(f"[burst_online] loading tokenizer from {args.model}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    sys_ids = build_system_prompt_ids(tokenizer, target_tokens=args.system_tokens)
    doc_tokens = args.prompt_tokens - args.system_tokens - 40

    if args.shared_prefix:
        docs = build_documents(
            tokenizer, num_docs=1, tokens_per_doc=doc_tokens, seed=args.seed,
        )
        doc_picker = lambda i: docs[0]  # noqa: E731
    else:
        docs = build_documents(
            tokenizer, num_docs=args.num_requests,
            tokens_per_doc=doc_tokens, seed=args.seed,
        )
        doc_picker = lambda i: docs[i]  # noqa: E731

    prompt_ids_list = []
    for i in range(args.num_requests):
        q_ids = tokenizer.encode(f"Please answer briefly. (req {i})")
        prompt_ids_list.append(
            compose_prompt_ids(sys_ids, doc_picker(i).token_ids, q_ids)
        )

    params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_completion_tokens,
    )

    print(f"[burst_online] firing {args.num_requests} requests "
          f"at {args.base_url}, "
          f"each ~{args.prompt_tokens} tokens, "
          f"shared_prefix={args.shared_prefix}")

    # ---- 发请求 -------------------------------------------------------
    t_wall_start, t_wall_end, results = asyncio.run(
        run_burst(
            base_url=args.base_url,
            prompt_token_ids_list=prompt_ids_list,
            sampling_params=params,
            timeout_s=args.timeout,
            max_connections=args.max_connections,
        )
    )
    wall_time_s = t_wall_end - t_wall_start

    # ---- 统计 ---------------------------------------------------------
    stats = compute_stats(results)
    print_summary(stats, wall_time_s)

    # ---- 写结果 -------------------------------------------------------
    result = {
        "config": vars(args),
        "wall_time_s": wall_time_s,
        "stats": stats,
        "per_request": [r.to_dict() for r in results],
    }
    out_path = os.path.join(args.output_dir, f"burst_online_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[burst_online] wrote {out_path}")


if __name__ == "__main__":
    main()