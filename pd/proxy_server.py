"""
轻量 HTTP Proxy，负责 PD 分离的请求路由：
1. 收到请求 → 发给 Prefill 实例（max_tokens=1，只做 prefill）
2. Prefill 完成 → 把原始请求发给 Decode 实例（带 kv_transfer_params）
3. 返回 Decode 实例的响应给客户端

用法：
    python proxy_server.py --port 9000 \
        --prefiller-host 127.0.0.1 --prefiller-port 8100 \
        --decoder-host 127.0.0.1 --decoder-port 8200
"""

import argparse
import asyncio
import json
import time

import aiohttp
from aiohttp import web


async def forward_to_prefiller(
    session: aiohttp.ClientSession,
    prefiller_url: str,
    request_data: dict,
) -> dict:
    """把请求发给 Prefill 实例，max_tokens 强制为 1，只触发 prefill 计算。"""
    prefill_data = {**request_data, "max_tokens": 1}
    async with session.post(
        f"{prefiller_url}/v1/completions",
        json=prefill_data,
        timeout=aiohttp.ClientTimeout(total=300),
    ) as resp:
        return await resp.json()


async def forward_to_decoder(
    session: aiohttp.ClientSession,
    decoder_url: str,
    request_data: dict,
    prefill_response: dict,
) -> dict:
    """把请求发给 Decode 实例，携带 prefill 产出的 kv_transfer_params。"""
    decode_data = {**request_data}

    # 从 prefill 响应里取出 kv_transfer_params，注入到 decode 请求
    if prefill_response.get("choices"):
        kv_params = prefill_response["choices"][0].get("kv_transfer_params")
        if kv_params:
            decode_data["kv_transfer_params"] = kv_params

    async with session.post(
        f"{decoder_url}/v1/completions",
        json=decode_data,
        timeout=aiohttp.ClientTimeout(total=600),
    ) as resp:
        return await resp.json()


def make_handler(prefiller_url: str, decoder_url: str):
    async def handle_completions(request: web.Request) -> web.Response:
        t0 = time.perf_counter()
        request_data = await request.json()

        async with aiohttp.ClientSession() as session:
            # Step 1: prefill
            t_prefill_start = time.perf_counter()
            prefill_resp = await forward_to_prefiller(
                session, prefiller_url, request_data
            )
            t_prefill_end = time.perf_counter()

            # Step 2: decode
            t_decode_start = time.perf_counter()
            decode_resp = await forward_to_decoder(
                session, decoder_url, request_data, prefill_resp
            )
            t_decode_end = time.perf_counter()

        # 注入代理层时延信息，方便 benchmark 脚本解析
        decode_resp["_proxy_timing"] = {
            "prefill_latency_s": round(t_prefill_end - t_prefill_start, 4),
            "decode_latency_s": round(t_decode_end - t_decode_start, 4),
            "total_latency_s": round(t_decode_end - t0, 4),
        }

        return web.Response(
            text=json.dumps(decode_resp),
            content_type="application/json",
        )

    async def handle_health(request: web.Request) -> web.Response:
        return web.Response(text="ok")

    async def handle_models(request: web.Request) -> web.Response:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{decoder_url}/v1/models") as resp:
                data = await resp.json()
        return web.Response(
            text=json.dumps(data),
            content_type="application/json",
        )

    return handle_completions, handle_health, handle_models


def main():
    parser = argparse.ArgumentParser(description="PD Disaggregation Proxy Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--prefiller-host", default="127.0.0.1")
    parser.add_argument("--prefiller-port", type=int, default=8100)
    parser.add_argument("--decoder-host", default="127.0.0.1")
    parser.add_argument("--decoder-port", type=int, default=8200)
    args = parser.parse_args()

    prefiller_url = f"http://{args.prefiller_host}:{args.prefiller_port}"
    decoder_url = f"http://{args.decoder_host}:{args.decoder_port}"

    print(f"[Proxy] Prefiller: {prefiller_url}")
    print(f"[Proxy] Decoder:   {decoder_url}")
    print(f"[Proxy] Listening: http://{args.host}:{args.port}")

    handle_completions, handle_health, handle_models = make_handler(
        prefiller_url, decoder_url
    )

    app = web.Application()
    app.router.add_post("/v1/completions", handle_completions)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)

    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()