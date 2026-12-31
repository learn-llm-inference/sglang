# ============================================================
# 【这个文件管什么】调度器每一步的第一件事：收新请求，并让所有卡拿到同样的请求。
# 【在全局的位置】Scheduler.ingest_requests → SchedulerRequestReceiver.recv_requests
# 【对照 nano-vllm】nano-vllm 的 add_request() 直接往 waiting 队列里放。
#   这里多了两步：从 ZMQ 取出来，再广播给其他卡。
# 【建议阅读顺序】recv_requests → _recv_and_broadcast → _pull_raw_reqs
#   → _broadcast_reqs_across_ranks
# 【第一遍可跳过】带 shm / mm 字样的函数（多模态数据的共享内存传输）
# ============================================================

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Union,
)

import torch
import zmq
from torch.distributed import ReduceOp, all_reduce, barrier

from sglang.srt.disaggregation.utils import prepare_abort
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    MMInputsProcessError,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    sock_recv,
)
from sglang.srt.managers.mm_utils import (
    discard_shm_features,
    has_shm_features,
    unwrap_shm_features,
)
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    ShmTagExchange,
    get_shm_exchange,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_RECV_REQUESTS,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel
from sglang.srt.utils import (
    broadcast_pyobj,
    point_to_point_pyobj,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.rust_server.server import RustServer
    from sglang.srt.server_args import ServerArgs
    from sglang.test.scripted_runtime.scheduler_hook import ScriptedSchedulerHook
    from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
        ScriptedTokenizerRecvProxy,
    )

logger = logging.getLogger(__name__)


# 【一句话】"收请求"这件事的全部逻辑。
# 【谁创建，活多久】Scheduler 初始化时创建，每个进程一份。
# 【不变式】调用结束后，共用一个等待队列的所有卡，手里的请求和顺序完全相同。
#   为什么重要：每张卡都独立调度，输入一样，结果才会一样。
#   一旦不同，各卡组出的批次对不上，多卡通信就会卡死。
@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerRequestReceiver:
    recv_from_tokenizer: Union[zmq.Socket, ScriptedTokenizerRecvProxy, RustServer]
    recv_from_rpc: Optional[zmq.Socket]
    recv_skipper: Any
    input_blocker: Any
    mm_receiver: Any
    server_args: ServerArgs
    model_config: ModelConfig
    max_recv_per_poll: int
    request_retirer: RequestRetirer
    get_last_batch: Callable[[], Any]
    # SGLANG_RUST_SERVER: requests are drained from the embedded Rust
    # listener's ring rather than received over zmq.
    rust_server_mode: bool
    scripted_scheduler_hook: Optional[ScriptedSchedulerHook] = None
    scheduler_stage_metrics: Optional[SchedulerStageMetricsRecorder] = None

    # 一次最多收多少条，避免请求太多时一直收、不去跑模型。负数表示不限。
    def recv_limit_reached(self, num_recv_reqs: int) -> bool:
        return self.max_recv_per_poll >= 0 and num_recv_reqs >= self.max_recv_per_poll

    def has_pending(self) -> bool:
        return False

    def wait_for_progress(self) -> None:
        pass

    def close(self) -> None:
        pass

    # 【干什么】收下当前所有新消息，返回列表。没有新消息就返回空列表，
    #   不会停下来等用户发请求。
    # 【何时被调用】主循环每转一圈调用一次（ingest_requests）。
    # 【输入 / 输出】local_reqs 是本 rank 自己决定要取消的请求，搭同一趟广播发给其他卡。
    # 【副作用】取走 ZMQ 队列里的消息；多卡时有一次通信。
    #
    # [图] tp_size=2，不开 DP 和 PP：
    #
    #   TokenizerManager
    #        | ZMQ
    #        v
    #   rank 0: _pull_raw_reqs -> [A, B] --broadcast--> [A, B]
    #                                        |
    #   rank 1: _pull_raw_reqs -> None ------+--------> [A, B]
    @scheduler_stage_method(SCHEDULER_STAGE_RECV_REQUESTS)
    def recv_requests(
        self, local_reqs: Optional[List[AbortReq]] = None
    ) -> List[Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput, Any]]:
        """Receive results at tp_rank = 0 and broadcast it to all other TP ranks.

        local_reqs are aborts the caller decided on this rank; they ride the
        same broadcast as the pulled requests.
        """
        return self._recv_requests(local_reqs)

    # 【干什么】recv_requests 的主体，三步：要不要收 → 收并广播 → 整理多模态数据。
    def _recv_requests(self, local_reqs: Optional[List[AbortReq]]) -> List:
        # [略过] 测试用的钩子。
        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.step()

        # [略过] 可选优化：不必每一步都收。广播也有开销，隔几步收一次可以省一点。
        if self.recv_skipper is not None:
            if not self.recv_skipper.handle(self.get_last_batch()):
                return []

        recv_reqs = self._recv_and_broadcast(local_reqs)

        # [略过] 纯文本模型在函数开头就返回了。
        self._finalize_shm_features(recv_reqs)

        return recv_reqs

    # 【干什么】rank 0 从 socket 取消息，再广播给其他卡。
    def _recv_and_broadcast(self, local_reqs: Optional[List[AbortReq]]) -> List:
        recv_reqs = self._pull_raw_reqs()

        # [略过] 测试和特殊场景用：先攒住请求，再一起放行。
        if self.input_blocker is not None:
            recv_reqs = self.input_blocker.handle(recv_reqs)

        recv_reqs = self._broadcast_reqs_across_ranks(recv_reqs, local_reqs)

        # 有些字段不能直接序列化，发送前用 pickle 包了一层，这里拆开。
        # 与 TokenizerManager._send_one_request 里的 wrap_pickle_fields 对应。
        if get_parallel().pp_rank == 0:
            self.unwrap_pickle_wrapper(recv_reqs)

        return self._apply_mm_receiver(recv_reqs)

    # 【干什么】只有"带头"的 rank 真正去取消息，其他 rank 返回 None，等着接广播。
    #
    # [图] 三种情况：
    #   pp_rank == 0, leader       取 ZMQ 里的消息
    #   pp_rank  > 0, leader       从上一段流水线接收（点对点）
    #   others                     返回 None
    #
    # [坑] 返回 [] 和 None 含义不同：[] = 我去取了，没有新消息；None = 不归我取。
    def _pull_raw_reqs(self) -> Optional[List]:
        if get_parallel().pp_rank == 0:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                recv_reqs = []

                # [略过] Rust 服务模式。
                # Rust ringbuffer backend: drain the in-process ring fed by the
                # embedded Rust TokenizerManager instead of a zmq socket. Same
                # non-blocking, msgpack-decoded contract as the zmq path below.
                if self.rust_server_mode:
                    recv_reqs.extend(
                        self.recv_from_tokenizer.drain(self.max_recv_per_poll)
                    )
                    return recv_reqs

                # 一直取到空为止。NOBLOCK 表示没有消息就立刻抛 ZMQError，于是跳出循环。
                # [并发] 这里绝不能阻塞等待：老请求还在等着 decode，
                #        停下来等新请求，GPU 就闲了。
                while True:
                    try:
                        if self.recv_limit_reached(len(recv_reqs)):
                            break
                        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)
                    except zmq.ZMQError:
                        break
                    recv_reqs.append(recv_req)

                # 同样的方式，再取 Engine 直接发来的控制命令。
                while True:
                    try:
                        if self.recv_limit_reached(len(recv_reqs)):
                            break
                        recv_rpc = sock_recv(self.recv_from_rpc, zmq.NOBLOCK)
                    except zmq.ZMQError:
                        break
                    recv_reqs.append(recv_rpc)
            else:
                recv_reqs = None
        else:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                # [略过] 流水线并行：后面的段没有 socket，从前一段的对应 rank 接过来。
                dp_offset = (
                    get_parallel().attn_dp_rank
                    * get_parallel().attn_cp_size
                    * get_parallel().attn_tp_size
                )
                recv_reqs = point_to_point_pyobj(
                    [],
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                    get_parallel().world_group.cpu_group,
                    (get_parallel().pp_rank - 1) * get_parallel().tp_size + dp_offset,
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                )
            else:
                recv_reqs = None
        return recv_reqs

    # 【干什么】把带头 rank 手里的消息发给其他 rank，返回后大家手里的列表相同。
    # 【副作用】多卡通信。所有 rank 必须都走到这里，少一个就会一起卡住。
    # [坑] 没有新请求时也照样广播（发一个空列表）。
    #      因为其他 rank 自己无从知道"这次没有"，不能擅自跳过。
    def _broadcast_reqs_across_ranks(
        self, recv_reqs: Optional[List], local_reqs: Optional[List] = None
    ) -> List:
        """local_reqs ride the work channel, which is scoped to the ranks
        sharing one waiting queue; the control channel fans out from global
        rank 0 and would overwrite every DP group's aborts but the first.
        """
        local_reqs = local_reqs or []
        # [略过] DP attention。各 DP 组处理不同的请求，所以分两类发：
        #        work    = 生成请求、取消请求，只发给本组
        #        control = 清缓存、换权重等命令，所有组都要执行
        if get_parallel().attn_dp_enabled:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                work_reqs, control_reqs = self._split_work_and_control_reqs(recv_reqs)
                work_reqs.extend(local_reqs)
            else:
                work_reqs = None
                control_reqs = None

            work_reqs = attn_cp_tp_broadcast_pyobj(work_reqs)

            # When dp_attention_local_control_broadcast is enabled, each DP
            # group leader already receives control messages from the DP
            # controller, so we broadcast within attn_tp_group + attn_cp_group
            # instead of the full tp_group.  This avoids an expensive
            # all-ranks gloo sync.
            _local_ctrl = (
                get_parallel().enable_dp_attention_local_control_broadcast
                or get_exec().moe.is_ep_scale_joiner
            )
            if _local_ctrl:
                control_reqs = attn_cp_tp_broadcast_pyobj(control_reqs)
            elif get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
                control_reqs = broadcast_pyobj(
                    control_reqs,
                    tp_group.rank,
                    tp_group.cpu_group,
                    src=tp_group.ranks[0],
                )
            recv_reqs = work_reqs + control_reqs
        else:
            # 普通情况看这里。先把本地决定取消的请求接在后面。
            if recv_reqs is not None:
                recv_reqs = [*recv_reqs, *local_reqs]
            # 单卡不用广播。多卡则从 rank 0 发给整个 TP 组。
            # [并发] 走 CPU 通信组，不占用 GPU。
            if get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
                # [略过] 共享内存版的快速通道，结果与 broadcast_pyobj 相同，只是更快。
                exchange = get_shm_exchange(
                    group=tp_group.cpu_group,
                    kind="recv",
                    multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
                )
                if exchange is not None:
                    recv_reqs = _broadcast_via_exchange(
                        recv_reqs, exchange=exchange, tp_group=tp_group
                    )
                else:
                    recv_reqs = broadcast_pyobj(
                        recv_reqs,
                        tp_group.rank,
                        tp_group.cpu_group,
                        src=tp_group.ranks[0],
                    )
        return recv_reqs

    # 【干什么】拆开发送端用 pickle 包起来的字段。直接改请求对象，不返回新列表。
    def unwrap_pickle_wrapper(self, recv_reqs: Optional[List]) -> None:
        if not recv_reqs:
            return

        for req in recv_reqs:
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                req.unwrap_pickle_fields()
            elif isinstance(
                req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
            ):
                for sub_req in req:
                    sub_req.unwrap_pickle_fields()

    # [略过] 多模态编码器单独部署（EPD 分离）时才生效，否则原样返回。
    def _apply_mm_receiver(self, recv_reqs: List) -> List:
        # Process MM requests under EPD-disaggregation mode
        if (
            get_parallel().pp_rank == 0
            and get_disagg().language_only
            and get_disagg().encoder_transfer_backend
            in ["zmq_to_scheduler", "mooncake"]
        ):
            recv_reqs, abort_reqs = self.mm_receiver.process_waiting_requests(recv_reqs)
            for req, error_msg, error_code in abort_reqs:
                if error_code is None:
                    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                elif isinstance(error_code, HTTPStatus):
                    status_code = error_code
                else:
                    status_code = HTTPStatus(int(error_code))
                prepare_abort(req, error_msg, status_code=status_code)
                self.request_retirer.retire_unadmitted(req)
        return recv_reqs

    # [略过] 多模态专用。值得一看的是它的思路：先让每张卡各自尝试，再汇总，
    #        只要有一张卡失败，所有卡都判定该请求失败，保证各卡结论一致。
    def _finalize_shm_features(self, recv_reqs: Optional[List]) -> None:
        """Materialize SHM features or mark the request failed on every rank."""
        if not recv_reqs or not self.model_config.is_multimodal:
            return

        tokenized_reqs = []
        for req in recv_reqs:
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                tokenized_reqs.append(req)
            elif isinstance(
                req,
                (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
            ):
                tokenized_reqs.extend(req.batch)
        if not tokenized_reqs or not has_shm_features(tokenized_reqs):
            return

        # 1. wait until every rank has opened the shared feature segments
        parallel = get_parallel()
        if parallel.attn_dp_enabled:
            if parallel.attn_tp_size > 1:
                barrier(group=parallel.attn_tp_group.cpu_group)
            if parallel.attn_cp_size > 1:
                barrier(group=parallel.attn_cp_group.cpu_group)
        elif parallel.tp_size > 1:
            barrier(group=parallel.tp_group.cpu_group)

        # 2. materialize independently so one bad VLM request does not stop the loop
        failed = torch.zeros(len(tokenized_reqs), dtype=torch.int32)
        for index, req in enumerate(tokenized_reqs):
            if not has_shm_features([req]):
                continue
            try:
                unwrap_shm_features(req)
            except Exception:
                logger.exception(
                    "Failed to materialize shared-memory multimodal features for rid=%s",
                    req.rid,
                )
                discard_shm_features(req)
                failed[index] = 1

        # 3. all ranks reject the same requests before entering model collectives
        if parallel.attn_dp_enabled:
            if parallel.attn_tp_size > 1:
                all_reduce(
                    failed, op=ReduceOp.MAX, group=parallel.attn_tp_group.cpu_group
                )
            if parallel.attn_cp_size > 1:
                all_reduce(
                    failed, op=ReduceOp.MAX, group=parallel.attn_cp_group.cpu_group
                )
        elif parallel.tp_size > 1:
            all_reduce(failed, op=ReduceOp.MAX, group=parallel.tp_group.cpu_group)

        error = MMInputsProcessError(
            "Failed to materialize shared-memory multimodal features on a scheduler rank."
        )
        for index, req in enumerate(tokenized_reqs):
            if failed[index].item():
                discard_shm_features(req)
                req.mm_inputs = error

    # [略过] 仅 DP attention 使用：把消息分成"生成类"和"控制类"。
    # [坑] 取消请求（AbortReq）归在生成类，必须和它要取消的请求走同一条路，
    #      否则"取消"可能比"请求"先到，就取消不掉了。
    def _split_work_and_control_reqs(self, recv_reqs: List):
        # An AbortReq arrives behind its request on this DP group's own socket;
        # the work channel keeps that order, the broadcast from global rank 0 does not.
        work_reqs = [
            req
            for req in recv_reqs
            if isinstance(
                req,
                (
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                    AbortReq,
                ),
            )
        ]
        control_reqs = [
            req
            for req in recv_reqs
            if not isinstance(
                req,
                (
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                    AbortReq,
                ),
            )
        ]
        return work_reqs, control_reqs


# [略过] broadcast_pyobj 的快速版：先用共享内存告诉大家数据多大，是空的就不再通信。
def _broadcast_via_exchange(
    recv_reqs: Optional[List], *, exchange: ShmTagExchange, tp_group
) -> List:
    """Same result as broadcast_pyobj; the size travels through shared memory and
    only a non-empty payload goes over the cpu group."""
    is_src = tp_group.rank == tp_group.ranks[0]
    payload = pickle.dumps(recv_reqs) if is_src and recv_reqs else b""
    size = exchange.allgather([len(payload)])[0][0]
    if size == 0:
        return recv_reqs if is_src else []
    if is_src:
        data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        torch.distributed.broadcast(
            data, src=tp_group.ranks[0], group=tp_group.cpu_group
        )
        return recv_reqs
    data = torch.empty(size, dtype=torch.uint8)
    torch.distributed.broadcast(data, src=tp_group.ranks[0], group=tp_group.cpu_group)
    return pickle.loads(data.numpy().tobytes())
