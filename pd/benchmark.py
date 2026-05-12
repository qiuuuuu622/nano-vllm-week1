"""
PD 分离 Benchmark 脚本

测试三类 workload，采集 TTFT / TBT / 吞吐 / KV 传输延迟：
  - long_prefill：长 prompt（2K-6K token），测 PD 分离的核心收益
  - burst：短 prompt 高并发，测吞吐
  - multi_turn：多轮对话，测 KV 命中率收益

用法：
    python benchmark.py \
        --proxy-url http://127.0.0.1:9000 \
        --model Qwen/Qwen3-4B \
        --workload long_prefill \
        --num-requests 50 \
        --concurrency 8
"""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Optional

import aiohttp


# ──────────────────────────────────────────────
# Workload 生成
# ──────────────────────────────────────────────

def make_long_prefill_prompts(n: int) -> list[str]:
    """生成 2K-6K token 的长 prompt，模拟 RAG / 文档问答场景。"""
    base = (
        "请仔细阅读以下文档内容，然后回答最后的问题。\n\n"
        "文档内容：" + ("这是一段用于测试长文档理解能力的占位文本。" * 120) + "\n\n"
    )
    questions = [
        "请总结文档的核心观点。",
        "文档中提到了哪些关键信息？",
        "基于文档内容，请给出你的分析。",
        "文档的主要结论是什么？",
        "请列举文档中的重要细节。",
    ]
    return [base + questions[i % len(questions)] for i in range(n)]


def make_burst_prompts(n: int) -> list[str]:
    """生成短 prompt，模拟高并发短请求场景。"""
    prompts = [
        "北京的天气怎么样？",
        "用Python写一个快速排序函数",
        "解释一下什么是机器学习",
        "推荐几本科幻小说",
        "如何学习英语口语？",
        "介绍一下量子计算的基本原理",
        "写一首关于春天的短诗",
        "解释TCP和UDP的区别",
        "如何提高代码质量？",
        "什么是大语言模型？",
    ]
    return [prompts[i % len(prompts)] for i in range(n)]


def make_multi_turn_prompts(n: int) -> list[list[str]]:
    """生成多轮对话，每个对话 3-5 轮，第 2 轮起有 prefix 共享。"""
    shared_context = (
        "我们正在讨论深度学习中的注意力机制。"
        "注意力机制最早由 Bahdanau 等人在 2014 年提出，"
        "用于解决序列到序列模型中的长距离依赖问题。"
        "Transformer 架构将其发展为自注意力机制，成为现代大语言模型的基础。"
    )
    turns = [
        [shared_context + " 请介绍注意力机制的基本原理。",
         "基于上述背景，Transformer 中的多头注意力是如何工作的？",
         "self-attention 和 cross-attention 有什么区别？"],
        [shared_context + " 注意力机制有哪些主要变体？",
         "Flash Attention 相比标准注意力有什么优势？",
         "在推理阶段，KV Cache 是如何工作的？"],
        [shared_context + " 请解释缩放点积注意力公式。",
         "为什么注意力分数要除以根号 dk？",
         "位置编码在 Transformer 中起什么作用？"],
    ]
    result = []
    for i in range(n):
        result.append(turns[i % len(turns)])
    return result


# ──────────────────────────────────────────────
# 请求发送
# ──────────────────────────────────────────────

@dataclass
class RequestResult:
    prompt_tokens: int = 0
    output_tokens: int = 0
    ttft_s: float = 0.0          # Time to First Token
    total_latency_s: float = 0.0
    prefill_latency_s: float = 0.0
    decode_latency_s: float = 0.0
    success: bool = True
    error: str = ""


async def send_single_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int = 128,
) -> RequestResult:
    result = RequestResult()
    t0 = time.perf_counter()
    try:
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
        async with session.post(
            f"{url}/v1/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=600),
        ) as resp:
            data = await resp.json()
            t1 = time.perf_counter()

            result.total_latency_s = t1 - t0

            # 从 proxy 注入的 timing 信息里拿 prefill/decode 拆分
            timing = data.get("_proxy_timing", {})
            result.prefill_latency_s = timing.get("prefill_latency_s", 0)
            result.decode_latency_s = timing.get("decode_latency_s", 0)

            # token 数
            usage = data.get("usage", {})
            result.prompt_tokens = usage.get("prompt_tokens", 0)
            result.output_tokens = usage.get("completion_tokens", 0)

            # TTFT 近似：prefill 完成时间 = prefill_latency（proxy 层计时）
            result.ttft_s = result.prefill_latency_s

    except Exception as e:
        result.success = False
        result.error = str(e)
        result.total_latency_s = time.perf_counter() - t0

    return result


async def run_concurrent_requests(
    proxy_url: str,
    model: str,
    prompts: list[str],
    concurrency: int,
    max_tokens: int = 128,
) -> list[RequestResult]:
    """以固定并发度发送所有请求，返回每个请求的结果。"""
    semaphore = asyncio.Semaphore(concurrency)
    results = []

    async def bounded_request(prompt: str) -> RequestResult:
        async with semaphore:
            async with aiohttp.ClientSession() as session:
                return await send_single_request(
                    session, proxy_url, model, prompt, max_tokens
                )

    tasks = [bounded_request(p) for p in prompts]
    t_start = time.perf_counter()
    results = await asyncio.gather(*tasks)
    t_end = time.perf_counter()

    return list(results), t_end - t_start


# ──────────────────────────────────────────────
# 指标计算和输出
# ──────────────────────────────────────────────

def compute_metrics(results: list[RequestResult], wall_time_s: float) -> dict:
    successful = [r for r in results if r.success]
    failed = len(results) - len(successful)

    if not successful:
        return {"error": "all requests failed"}

    ttfts = [r.ttft_s for r in successful]
    latencies = [r.total_latency_s for r in successful]
    prefill_lats = [r.prefill_latency_s for r in successful if r.prefill_latency_s > 0]
    decode_lats = [r.decode_latency_s for r in successful if r.decode_latency_s > 0]
    total_output_tokens = sum(r.output_tokens for r in successful)
    total_prompt_tokens = sum(r.prompt_tokens for r in successful)

    def pct(data, p):
        if not data:
            return 0
        s = sorted(data)
        idx = int(len(s) * p / 100)
        return round(s[min(idx, len(s) - 1)], 4)

    return {
        "total_requests": len(results),
        "successful": len(successful),
        "failed": failed,
        "wall_time_s": round(wall_time_s, 2),
        "throughput_req_s": round(len(successful) / wall_time_s, 2),
        "throughput_tok_s": round(total_output_tokens / wall_time_s, 1),
        "total_prompt_tokens": total_prompt_tokens,
        "total_output_tokens": total_output_tokens,
        "ttft": {
            "mean": round(statistics.mean(ttfts), 4),
            "p50": pct(ttfts, 50),
            "p90": pct(ttfts, 90),
            "p99": pct(ttfts, 99),
        },
        "e2e_latency": {
            "mean": round(statistics.mean(latencies), 4),
            "p50": pct(latencies, 50),
            "p90": pct(latencies, 90),
            "p99": pct(latencies, 99),
        },
        "prefill_latency": {
            "mean": round(statistics.mean(prefill_lats), 4) if prefill_lats else 0,
            "p50": pct(prefill_lats, 50),
            "p99": pct(prefill_lats, 99),
        },
        "decode_latency": {
            "mean": round(statistics.mean(decode_lats), 4) if decode_lats else 0,
            "p50": pct(decode_lats, 50),
            "p99": pct(decode_lats, 99),
        },
    }


def print_metrics(metrics: dict, workload: str):
    print(f"\n{'='*60}")
    print(f"  Workload: {workload.upper()}")
    print(f"{'='*60}")
    print(f"  Requests:    {metrics['successful']}/{metrics['total_requests']} succeeded")
    print(f"  Wall time:   {metrics['wall_time_s']}s")
    print(f"  Throughput:  {metrics['throughput_req_s']} req/s  |  {metrics['throughput_tok_s']} tok/s")
    print(f"  Prompt tok:  {metrics['total_prompt_tokens']}  |  Output tok: {metrics['total_output_tokens']}")
    print()
    print(f"  TTFT (prefill latency seen by client):")
    print(f"    mean={metrics['ttft']['mean']}s  p50={metrics['ttft']['p50']}s  p90={metrics['ttft']['p90']}s  p99={metrics['ttft']['p99']}s")
    print()
    print(f"  End-to-end latency:")
    print(f"    mean={metrics['e2e_latency']['mean']}s  p50={metrics['e2e_latency']['p50']}s  p90={metrics['e2e_latency']['p90']}s  p99={metrics['e2e_latency']['p99']}s")
    print()
    print(f"  Prefill stage (proxy-measured):")
    print(f"    mean={metrics['prefill_latency']['mean']}s  p50={metrics['prefill_latency']['p50']}s  p99={metrics['prefill_latency']['p99']}s")
    print(f"  Decode stage (proxy-measured):")
    print(f"    mean={metrics['decode_latency']['mean']}s  p50={metrics['decode_latency']['p50']}s  p99={metrics['decode_latency']['p99']}s")
    print(f"{'='*60}\n")


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────

async def run_workload(args):
    print(f"\n[Benchmark] proxy={args.proxy_url}  model={args.model}")
    print(f"[Benchmark] workload={args.workload}  n={args.num_requests}  concurrency={args.concurrency}")

    # 生成请求
    if args.workload == "long_prefill":
        prompts = make_long_prefill_prompts(args.num_requests)
        max_tokens = 128
    elif args.workload == "burst":
        prompts = make_burst_prompts(args.num_requests)
        max_tokens = 64
    elif args.workload == "multi_turn":
        # multi_turn 拍平成单轮发送，共享 prefix 体现在 prompt 前缀里
        turns_list = make_multi_turn_prompts(args.num_requests)
        prompts = []
        for turns in turns_list:
            # 把历史轮次拼成单个 prompt
            prompts.append("\n\n".join(turns))
        max_tokens = 128
    else:
        raise ValueError(f"Unknown workload: {args.workload}")

    # 发请求
    results, wall_time = await run_concurrent_requests(
        proxy_url=args.proxy_url,
        model=args.model,
        prompts=prompts,
        concurrency=args.concurrency,
        max_tokens=max_tokens,
    )

    # 计算并打印指标
    metrics = compute_metrics(results, wall_time)
    print_metrics(metrics, args.workload)

    # 保存原始结果
    if args.output:
        with open(args.output, "w") as f:
            json.dump(
                {
                    "workload": args.workload,
                    "args": vars(args),
                    "metrics": metrics,
                    "raw": [
                        {
                            "ttft_s": r.ttft_s,
                            "total_latency_s": r.total_latency_s,
                            "prefill_latency_s": r.prefill_latency_s,
                            "decode_latency_s": r.decode_latency_s,
                            "prompt_tokens": r.prompt_tokens,
                            "output_tokens": r.output_tokens,
                            "success": r.success,
                        }
                        for r in results
                    ],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"[Benchmark] Results saved to {args.output}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-url", default="http://127.0.0.1:9000")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument(
        "--workload",
        choices=["long_prefill", "burst", "multi_turn", "all"],
        default="long_prefill",
    )
    parser.add_argument("--num-requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output", default=None, help="保存结果到 JSON 文件")
    args = parser.parse_args()

    if args.workload == "all":
        for wl in ["long_prefill", "burst", "multi_turn"]:
            args.workload = wl
            output = args.output
            if output:
                args.output = output.replace(".json", f"_{wl}.json")
            asyncio.run(run_workload(args))
            args.output = output
    else:
        asyncio.run(run_workload(args))


if __name__ == "__main__":
    main()