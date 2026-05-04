"""
EngineCore — 独立子进程，职责单一：
  1. 从 input_socket 收新请求 / 取消请求 / 退出命令
  2. 跑 scheduler → model_runner → postprocess
  3. 把每步产出的 token 发到 output_socket

完全没有 tokenize / detokenize / HTTP，纯推理循环。

进程生命周期
------------
FrontendEngine 用 spawn 启动本进程，传入序列化后的 Config。
本进程初始化完成后向 output_socket 发送 b"READY"，
FrontendEngine 收到后才开始向本进程发送请求。

ZeroMQ 拓扑
-----------
  FrontendEngine  --PUSH-->  input_socket (PULL, connect)
  output_socket (PUSH, bind) --PULL-->  FrontendEngine

注意方向：engine_core bind output，connect input；
FrontendEngine 相反，bind input port，connect output port。
（bind 端必须先存在，所以各自 bind 自己"主动发送"的那侧。）

TP 支持
-------
tensor_parallel_size > 1 时，rank-0 的 ModelRunner 会在内部
spawn TP worker 子进程（和原 LLMEngine 逻辑完全一致）。
engine_core 本身是这些 TP worker 的父进程。
"""

import os
import pickle
import time
import logging
from typing import Optional

import zmq
import torch.multiprocessing as mp
import signal
from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.metrics import get_metrics, reset_metrics
from nanovllm.serving.request import TokenOutput
from multiprocessing.synchronize import Event as MpEvent

events: list[MpEvent] = []
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 辅助：检查 socket 是否有待读数据（非阻塞 peek）
# ---------------------------------------------------------------------------

def _has_pending_input(sock: zmq.Socket) -> bool:
    """返回 True 表示 sock 上有至少一条消息待读，不消费消息。"""
    return bool(sock.poll(timeout=0, flags=zmq.POLLIN))


# ---------------------------------------------------------------------------
# TP worker 启动（和原 LLMEngine.__init__ 完全一致，抽成函数方便复用）
# ---------------------------------------------------------------------------

def _start_tp_workers(
    config: Config,
) -> tuple[list[mp.Process], list[MpEvent]]:
    """启动 rank 1..N-1 的 TP worker 子进程。

    返回 (processes, events)，events 传给 rank-0 的 ModelRunner。
    rank-0 ModelRunner 通过 events[i].set() 通知 worker[i] 开始工作。
    """
    ctx = mp.get_context("spawn")
    processes: list[mp.Process] = []
    events: list[MpEvent] = []

    for rank in range(1, config.tensor_parallel_size):
        event = ctx.Event()
        process = ctx.Process(
            target=ModelRunner,
            args=(config, rank, event),
            daemon=True,
        )
        process.start()
        processes.append(process)
        events.append(event)

    return processes, events


# ---------------------------------------------------------------------------
# 取消请求的辅助：遍历 scheduler 的 waiting/running 队列找 seq
# ---------------------------------------------------------------------------

def _cancel_request(
    scheduler: Scheduler,
    request_id: str,
    rid_to_seqid: dict[str, int],
    seqid_to_rid: dict[int, str],
) -> bool:
    """把 request_id 对应的 seq 标记为 FINISHED 并从队列中移除。

    返回 True 表示找到并取消，False 表示未找到（可能已完成）。
    """
    seq_id = rid_to_seqid.pop(request_id, None)
    if seq_id is None:
        return False
    seqid_to_rid.pop(seq_id, None)

    # 在 waiting 队列里
    for seq in list(scheduler.waiting):
        if seq.seq_id == seq_id:
            seq.status = SequenceStatus.FINISHED
            scheduler.waiting.remove(seq)
            scheduler.block_manager.deallocate(seq)
            logger.debug(f"[engine_core] cancelled waiting seq {seq_id}")
            return True

    # 在 running 队列里
    for seq in list(scheduler.running):
        if seq.seq_id == seq_id:
            seq.status = SequenceStatus.FINISHED
            scheduler.running.remove(seq)
            scheduler.block_manager.deallocate(seq)
            logger.debug(f"[engine_core] cancelled running seq {seq_id}")
            return True

    return False


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def run_engine_core(config: Config) -> None:
    """子进程入口。由 FrontendEngine 通过 mp.Process(target=...) 调用。

    该函数永不正常返回，只在收到 "exit" 命令或发生不可恢复错误时退出。
    """
    # 让子进程有独立的日志前缀，方便调试
    logging.basicConfig(
        level=logging.INFO,
        format="[engine_core] %(asctime)s %(levelname)s %(message)s",
    )

    # ------------------------------------------------------------------
    # 1. ZeroMQ 初始化（同步模式，子进程不用 asyncio）
    # ------------------------------------------------------------------
    ctx = zmq.Context()

    # 接收来自 FrontendEngine 的命令（add / cancel / exit）
    # connect 而不是 bind：FrontendEngine 那侧 bind
    input_sock: zmq.Socket = ctx.socket(zmq.PULL)
    input_sock.connect(f"tcp://127.0.0.1:{config.engine_core_port}")
    # setsockopt RCVTIMEO = 0 表示 recv 立刻返回（NOBLOCK 等价，
    # 但用 setsockopt 方式可以在 poll 之后直接 recv 而无需传 flag）
    input_sock.setsockopt(zmq.RCVTIMEO, 0)

    # 向 FrontendEngine 发送 token 输出 + READY 握手
    # bind 端：engine_core 是"生产者"
    output_sock: zmq.Socket = ctx.socket(zmq.PUSH)
    output_sock.bind(f"tcp://127.0.0.1:{config.engine_output_port}")
    # 发送队列高水位：防止 FrontendEngine 处理慢时把内存撑爆
    output_sock.setsockopt(zmq.SNDHWM, 10000)

    # ------------------------------------------------------------------
    # 2. 推理组件初始化
    # ------------------------------------------------------------------
    logger.info(f"initializing TP workers (tp={config.tensor_parallel_size})")
    tp_processes, tp_events = _start_tp_workers(config)

    logger.info("initializing ModelRunner (rank 0)")
    model_runner = ModelRunner(config, rank=0, event=tp_events)

    # tokenizer 只用来获取 eos_token_id，不做 encode/decode
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
    config.eos = tokenizer.eos_token_id

    logger.info("initializing Scheduler")
    # BlockManager 在 Scheduler.__init__ 内部创建
    scheduler = Scheduler(config)

    # 把 rank-0 的 KV tensors 挂到 BlockManager（和原 LLMEngine 逻辑一致）
    bm = scheduler.block_manager
    kv_cache_cpu = getattr(model_runner, "kv_cache_cpu", None)
    if kv_cache_cpu is not None:
        bm.attach_kv_tensors(
            kv_cache_gpu=model_runner.kv_cache,
            kv_cache_cpu=kv_cache_cpu,
        )
        cpu_tier_enabled = True
    else:
        bm.kv_cache_gpu = model_runner.kv_cache
        cpu_tier_enabled = False

    reset_metrics()
    logger.info("engine_core ready")

    # ------------------------------------------------------------------
    # 3. 握手：通知 FrontendEngine 可以开始发请求
    # 使用专用的 engine_ready_port，不占用 engine_output_port
    # frontend bind PULL，engine_core connect PUSH，发完即关
    # ------------------------------------------------------------------
    ready_sock: zmq.Socket = ctx.socket(zmq.PUSH)
    ready_sock.connect(f"tcp://127.0.0.1:{config.engine_ready_port}")
    ready_sock.send(b"READY")
    ready_sock.close()

    # ------------------------------------------------------------------
    # 4. 双向映射：request_id <-> seq_id
    #    postprocess 之后用 seq_id 找 request_id，
    #    cancel 命令用 request_id 找 seq_id
    # ------------------------------------------------------------------
    rid_to_seqid: dict[str, int] = {}   # request_id  → seq.seq_id
    seqid_to_rid: dict[int, str] = {}   # seq.seq_id  → request_id

    # ------------------------------------------------------------------
    # 5. 主循环
    # ------------------------------------------------------------------
    should_exit = False

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

    while not should_exit:

        # ---- 5a. 非阻塞地排空 input_socket -------------------------
        # 每次推理步之前先把所有待处理命令都读进来，
        # 保证新请求能在本步或下步被调度到。
        while _has_pending_input(input_sock):
            try:
                raw = input_sock.recv(zmq.NOBLOCK)
            except zmq.Again:
                break

            cmd, payload = pickle.loads(raw)

            if cmd == "add":
                # payload: {request_id, token_ids, sampling_params}
                sp: SamplingParams = payload["sampling_params"]
                token_ids: list[int] = payload["token_ids"]
                request_id: str = payload["request_id"]

                seq = Sequence(token_ids, sp)
                rid_to_seqid[request_id] = seq.seq_id
                seqid_to_rid[seq.seq_id] = request_id
                scheduler.add(seq)
                logger.debug(
                    f"add request={request_id} seq={seq.seq_id} "
                    f"tokens={len(token_ids)}"
                )

            elif cmd == "cancel":
                # payload: {request_id}
                rid: str = payload["request_id"]
                found = _cancel_request(scheduler, rid, rid_to_seqid, seqid_to_rid)
                if found:
                    # 通知 FrontendEngine 该请求已取消，让它清理队列
                    cancelled_out = TokenOutput(
                        request_id=rid,
                        token_id=-1,
                        is_finished=True,
                        finish_reason="cancelled",
                    )
                    output_sock.send(pickle.dumps(cancelled_out))
                else:
                    logger.warning(f"cancel: request {rid} not found (already done?)")

            elif cmd == "exit":
                logger.info("received exit command, shutting down")
                should_exit = True
                break

            else:
                logger.warning(f"unknown command: {cmd}")

        if should_exit:
            break

        # ---- 5b. 空闲时短暂休眠，避免 CPU 空转 ---------------------
        # scheduler.is_finished() 表示 waiting 和 running 都空，
        # 同时 input_sock 也没有待处理消息，才真正休眠。
        if scheduler.is_finished():
            if not _has_pending_input(input_sock):
                time.sleep(0.001)   # 1ms，避免 busy-wait 烧 CPU
            continue

        # ---- 5c. 调度 -------------------------------------------
        out = scheduler.schedule()
        if not out.seqs:
            # schedule() 返回空 batch（例如等待 KV block 释放）
            # 不推进，下一轮再试
            continue

        # ---- 5d. swap-in 事件传给 model_runner ------------------
        if cpu_tier_enabled:
            pending_events = bm.pending_events()
            bm.finalize_completed_writebacks()
        else:
            pending_events = []
        model_runner.set_pending_events(pending_events)

        # ---- 5e. 前向计算 ---------------------------------------
        from time import perf_counter
        t0 = perf_counter()
        token_ids_out: list[int] = model_runner.call(
            "run", out.seqs, out.is_pure_decode
        )
        dt = perf_counter() - t0

        # ---- 5f. write-back 调度 --------------------------------
        if cpu_tier_enabled:
            bm.schedule_writebacks()

        # ---- 5g. metrics 更新 -----------------------------------
        ps = get_metrics().phase_stats
        if out.is_pure_decode:
            ps.decode_time_s += dt
            ps.num_decode_steps += 1
            ps.decode_tokens_generated += out.num_decode_tokens
        else:
            ps.prefill_time_s += dt
            ps.num_prefill_steps += 1
            ps.prefill_tokens_computed += out.num_prefill_tokens
            ps.decode_tokens_generated += out.num_decode_tokens

        get_metrics().record_memory(
            active_seqs=len(out.seqs),
            gpu_blocks_used=len(bm.used_block_ids),
            phase="decode" if out.is_pure_decode else "mixed",
        )

        # ---- 5h. postprocess ------------------------------------
        scheduler.postprocess(out, token_ids_out)

        # ---- 5i. 把本步产出的 token 发给 FrontendEngine ----------
        # zip(out.seqs, token_ids_out)：
        #   - prefill 中间 chunk 的 seq：scheduler.postprocess 里 continue 了，
        #     append_token 没有被调用，token_ids_out 里对应位置是占位值。
        #     我们只发"真正产出了一个新 token"的 seq。
        #   - 判断依据：seq.num_completion_tokens 比上一步多 1，
        #     或者 seq.is_finished（最后一步）。
        #
        # 注意：postprocess 已经把 finished seq 从 scheduler.running 里移除，
        # 所以这里要在 postprocess 之后遍历 out.seqs（原始列表仍在）。
        for seq, token_id in zip(out.seqs, token_ids_out):
            # 判断这个 seq 本步是否真正产出了一个 completion token
            # prefill 中间 chunk：num_completion_tokens == 0
            # prefill 最后 chunk / decode：num_completion_tokens >= 1
            if seq.num_completion_tokens == 0:
                # 纯 prefill chunk，没有新 token 产出，不发
                continue

            rid = seqid_to_rid.get(seq.seq_id, "")
            if not rid:
                # 已被取消或映射丢失，跳过
                continue

            tok_out = TokenOutput(
                request_id=rid,
                token_id=token_id,
                is_finished=seq.is_finished,
                finish_reason=(
                    "eos" if (seq.is_finished and not seq.ignore_eos)
                    else ("length" if seq.is_finished else None)
                ),
                ttft_s=(
                    seq.first_token_time - seq.arrival_time
                    if seq.first_token_time is not None else None
                ),
                seq_id=seq.seq_id,
            )
            output_sock.send(pickle.dumps(tok_out))

            # 清理映射
            if seq.is_finished:
                seqid_to_rid.pop(seq.seq_id, None)
                rid_to_seqid.pop(rid, None)

    # ------------------------------------------------------------------
    # 6. 退出清理
    # ------------------------------------------------------------------
    logger.info("engine_core shutting down TP workers")
    model_runner.call("exit")
    for p in tp_processes:
        p.join(timeout=10)

    input_sock.close()
    output_sock.close()
    ctx.term()
    logger.info("engine_core exited cleanly")