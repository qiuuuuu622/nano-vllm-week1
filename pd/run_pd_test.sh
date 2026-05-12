#!/bin/bash
# =============================================================================
# PD 分离测试脚本 —— 单机双卡 4090 + NixlConnector
#
# 依赖：
#   pip install vllm nixl aiohttp quart
#
# 用法：
#   # 完整跑三个 workload
#   bash run_pd_test.sh
#
#   # 只跑指定 workload
#   WORKLOAD=long_prefill bash run_pd_test.sh
#
#   # 切换 connector（nixl 或 p2p_nccl）
#   CONNECTOR=p2p_nccl bash run_pd_test.sh
# =============================================================================

set -e

# ── 可配置参数 ─────────────────────────────────────────────────────────────
MODEL=${MODEL:-"Qwen/Qwen3-4B"}
PREFILL_GPU=${PREFILL_GPU:-0}
DECODE_GPU=${DECODE_GPU:-1}
PREFILL_PORT=${PREFILL_PORT:-8100}
DECODE_PORT=${DECODE_PORT:-8200}
PROXY_PORT=${PROXY_PORT:-9000}
CONNECTOR=${CONNECTOR:-"nixl"}          # nixl 或 p2p_nccl
WORKLOAD=${WORKLOAD:-"all"}             # long_prefill / burst / multi_turn / all
NUM_REQUESTS=${NUM_REQUESTS:-50}
CONCURRENCY=${CONCURRENCY:-8}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
OUTPUT_DIR=${OUTPUT_DIR:-"./results"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUTPUT_DIR"
PIDS=()

# ── 工具函数 ───────────────────────────────────────────────────────────────
log() { echo "[$(date '+%H:%M:%S')] $*"; }

cleanup() {
    log "Cleaning up..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    # 防止 vllm 子进程残留
    pkill -f "vllm serve" 2>/dev/null || true
    pkill -f "proxy_server.py" 2>/dev/null || true
    log "Done."
}
trap cleanup EXIT INT TERM

wait_for_server() {
    local port=$1
    local name=$2
    local timeout=300
    local elapsed=0
    log "Waiting for $name (port $port)..."
    while ! curl -s "http://localhost:${port}/v1/models" > /dev/null 2>&1; do
        sleep 2
        elapsed=$((elapsed + 2))
        if [ "$elapsed" -ge "$timeout" ]; then
            log "ERROR: $name failed to start within ${timeout}s"
            exit 1
        fi
    done
    log "$name is ready."
}

check_deps() {
    log "Checking dependencies..."
    python3 -c "import vllm" || { log "ERROR: vllm not installed"; exit 1; }
    python3 -c "import aiohttp" || { log "ERROR: aiohttp not installed. pip install aiohttp"; exit 1; }

    if [ "$CONNECTOR" = "nixl" ]; then
        python3 -c "import nixl" || {
            log "ERROR: nixl not installed. pip install nixl"
            log "  Or build from source: https://github.com/ai-dynamo/nixl"
            exit 1
        }
        log "nixl version: $(python3 -c 'import nixl; print(getattr(nixl, "__version__", "unknown"))')"
    fi

    local num_gpus
    num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    if [ "$num_gpus" -lt 2 ]; then
        log "ERROR: need at least 2 GPUs, found $num_gpus"
        exit 1
    fi
    log "Found $num_gpus GPUs. Using GPU $PREFILL_GPU (prefill) and GPU $DECODE_GPU (decode)."
}

# ── KV Transfer 配置 ────────────────────────────────────────────────────────
make_nixl_config() {
    # NixlConnector 单机走 UCX cuda_ipc（GPU 共享显存直传，不过 PCIe）
    # kv_role 对 NixlConnector 无实际效果，两端都写 kv_both
    cat <<EOF
{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute"}
EOF
}

make_p2p_nccl_config() {
    local role=$1
    local rank=$2
    local kv_port=$3
    cat <<EOF
{"kv_connector":"P2pNcclConnector","kv_role":"${role}","kv_rank":${rank},"kv_parallel_size":2,"kv_port":"${kv_port}","kv_connector_extra_config":{"proxy_ip":"127.0.0.1","proxy_port":"${PROXY_PORT}","http_port":"${PREFILL_PORT}"}}
EOF
}

# ── 启动 vllm 实例 ──────────────────────────────────────────────────────────
start_prefiller() {
    log "Starting Prefill instance on GPU $PREFILL_GPU port $PREFILL_PORT..."

    if [ "$CONNECTOR" = "nixl" ]; then
        KV_CFG=$(make_nixl_config)
        # VLLM_USE_V1=1 强制走 V1 engine（NixlConnector 只在 V1 里支持）
        # --enforce-eager 不能加，加了会触发 V0 回退
        # UCX_TLS=cuda_ipc 单机走进程间 GPU 共享显存，不过 CPU
        VLLM_USE_V1=1 \
        VLLM_WORKER_MULTIPROC_METHOD=spawn \
        VLLM_ENABLE_V1_MULTIPROCESSING=1 \
        UCX_TLS=cuda_ipc,cuda_copy,tcp \
        UCX_NET_DEVICES=all \
        VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 \
        VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
        CUDA_VISIBLE_DEVICES=$PREFILL_GPU \
        vllm serve "$MODEL" \
            --host 0.0.0.0 \
            --port "$PREFILL_PORT" \
            --gpu-memory-utilization "$GPU_MEM_UTIL" \
            --max-model-len "$MAX_MODEL_LEN" \
            --trust-remote-code \
            --disable-log-requests \
            --kv-transfer-config "$KV_CFG" \
        > "$OUTPUT_DIR/prefiller.log" 2>&1 &
    else
        KV_CFG=$(make_p2p_nccl_config "kv_producer" 0 14579)
        VLLM_USE_V1=1 \
        VLLM_WORKER_MULTIPROC_METHOD=spawn \
        CUDA_VISIBLE_DEVICES=$PREFILL_GPU \
        vllm serve "$MODEL" \
            --host 0.0.0.0 \
            --port "$PREFILL_PORT" \
            --enforce-eager \
            --gpu-memory-utilization "$GPU_MEM_UTIL" \
            --max-model-len "$MAX_MODEL_LEN" \
            --trust-remote-code \
            --disable-log-requests \
            --kv-transfer-config "$KV_CFG" \
        > "$OUTPUT_DIR/prefiller.log" 2>&1 &
    fi
    PIDS+=($!)
}

start_decoder() {
    log "Starting Decode instance on GPU $DECODE_GPU port $DECODE_PORT..."

    if [ "$CONNECTOR" = "nixl" ]; then
        KV_CFG=$(make_nixl_config)
        VLLM_USE_V1=1 \
        VLLM_WORKER_MULTIPROC_METHOD=spawn \
        VLLM_ENABLE_V1_MULTIPROCESSING=1 \
        UCX_TLS=cuda_ipc,cuda_copy,tcp \
        UCX_NET_DEVICES=all \
        VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 \
        VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
        CUDA_VISIBLE_DEVICES=$DECODE_GPU \
        vllm serve "$MODEL" \
            --host 0.0.0.0 \
            --port "$DECODE_PORT" \
            --gpu-memory-utilization "$GPU_MEM_UTIL" \
            --max-model-len "$MAX_MODEL_LEN" \
            --trust-remote-code \
            --disable-log-requests \
            --kv-transfer-config "$KV_CFG" \
        > "$OUTPUT_DIR/decoder.log" 2>&1 &
    else
        KV_CFG=$(make_p2p_nccl_config "kv_consumer" 1 14580)
        VLLM_USE_V1=1 \
        VLLM_WORKER_MULTIPROC_METHOD=spawn \
        CUDA_VISIBLE_DEVICES=$DECODE_GPU \
        vllm serve "$MODEL" \
            --host 0.0.0.0 \
            --port "$DECODE_PORT" \
            --enforce-eager \
            --gpu-memory-utilization "$GPU_MEM_UTIL" \
            --max-model-len "$MAX_MODEL_LEN" \
            --trust-remote-code \
            --disable-log-requests \
            --kv-transfer-config "$KV_CFG" \
        > "$OUTPUT_DIR/decoder.log" 2>&1 &
    fi
    PIDS+=($!)
}

start_proxy() {
    log "Starting Proxy on port $PROXY_PORT..."
    python3 "$SCRIPT_DIR/proxy_server.py" \
        --host 0.0.0.0 \
        --port "$PROXY_PORT" \
        --prefiller-host 127.0.0.1 \
        --prefiller-port "$PREFILL_PORT" \
        --decoder-host 127.0.0.1 \
        --decoder-port "$DECODE_PORT" \
    > "$OUTPUT_DIR/proxy.log" 2>&1 &
    PIDS+=($!)
}

# ── 正确性验证 ──────────────────────────────────────────────────────────────
run_correctness_check() {
    log "Running correctness check..."
    python3 - <<'PYEOF'
import urllib.request, json, sys

url = "http://127.0.0.1:9000/v1/completions"
payload = json.dumps({
    "model": "Qwen/Qwen3-4B",
    "prompt": "The capital of France is",
    "max_tokens": 5,
    "temperature": 0,
}).encode()

req = urllib.request.Request(
    url,
    data=payload,
    headers={"Content-Type": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    text = data["choices"][0]["text"]
    timing = data.get("_proxy_timing", {})
    print(f"  Prompt: 'The capital of France is'")
    print(f"  Output: '{text.strip()}'")
    print(f"  Prefill latency: {timing.get('prefill_latency_s', 'N/A')}s")
    print(f"  Decode latency:  {timing.get('decode_latency_s', 'N/A')}s")
    print("  [PASS] Correctness check passed.")
except Exception as e:
    print(f"  [FAIL] {e}", file=sys.stderr)
    sys.exit(1)
PYEOF
}

# ── 主流程 ──────────────────────────────────────────────────────────────────
main() {
    log "============================================"
    log "  PD Disaggregation Test"
    log "  Model:     $MODEL"
    log "  Connector: $CONNECTOR"
    log "  Workload:  $WORKLOAD"
    log "  Results:   $OUTPUT_DIR/"
    log "============================================"

    check_deps

    # 启动三个进程
    start_prefiller
    start_decoder

    # 等 P 和 D 都就绪
    wait_for_server "$PREFILL_PORT" "Prefiller"
    wait_for_server "$DECODE_PORT"  "Decoder"

    start_proxy
    sleep 3  # proxy 启动时间

    # 正确性验证
    run_correctness_check

    # benchmark
    log "Starting benchmark: workload=$WORKLOAD  n=$NUM_REQUESTS  concurrency=$CONCURRENCY"
    python3 "$SCRIPT_DIR/benchmark.py" \
        --proxy-url "http://127.0.0.1:${PROXY_PORT}" \
        --model "$MODEL" \
        --workload "$WORKLOAD" \
        --num-requests "$NUM_REQUESTS" \
        --concurrency "$CONCURRENCY" \
        --output "$OUTPUT_DIR/results_${CONNECTOR}_${WORKLOAD}.json"

    log "============================================"
    log "  All done. Results in $OUTPUT_DIR/"
    log "  Logs: prefiller.log / decoder.log / proxy.log"
    log "============================================"
}

main