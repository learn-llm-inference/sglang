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
    # 收请求的 socket；不带头的 rank 是 None。
    recv_from_tokenizer: Union[zmq.Socket, ScriptedTokenizerRecvProxy, RustServer]
    # 收控制命令的 socket。
    recv_from_rpc: Optional[zmq.Socket]
    # [略过] 决定这一步要不要收请求；没开启时是 None。
    recv_skipper: Any
    # [略过] 暂时攒住请求用的；没开启时是 None。
    input_blocker: Any
    # [略过] 多模态编码器分离部署时，接收图像特征用。
    mm_receiver: Any
    # 启动参数。
    server_args: ServerArgs
    # 模型配置，这里只用来判断是不是多模态模型。
    model_config: ModelConfig
    # 一次最多收几条，默认 -1，表示不限。
    max_recv_per_poll: int
    # 给"还没排队就出错"的请求收尾。
    request_retirer: RequestRetirer
    # 一个函数，返回上一步跑的批次，供 recv_skipper 判断。
    get_last_batch: Callable[[], Any]
    # 是否为 Rust 服务模式。
    # SGLANG_RUST_SERVER: requests are drained from the embedded Rust
    # listener's ring rather than received over zmq.
    rust_server_mode: bool
    # [略过] 测试用的钩子。
    scripted_scheduler_hook: Optional[ScriptedSchedulerHook] = None
    # [略过] 统计各阶段耗时。
    scheduler_stage_metrics: Optional[SchedulerStageMetricsRecorder] = None

    # 一次最多收多少条，避免请求太多时一直收、不去跑模型。负数表示不限。
    def recv_limit_reached(self, num_recv_reqs: int) -> bool:
        # 两个条件：设了上限（>= 0），并且已经收够。
        # [例] 上限 -1 → 永远返回 False；上限 8，已收 8 条 → True。
        return self.max_recv_per_poll >= 0 and num_recv_reqs >= self.max_recv_per_poll

    # 是否还有没处理完的消息。这个基类没有缓存，永远回答"没有"。子类可以改写。
    def has_pending(self) -> bool:
        # 没有。
        return False

    # 等待新进展。基类不需要等，什么也不做。
    def wait_for_progress(self) -> None:
        # 空操作。
        pass

    # 释放资源。基类没有需要释放的。
    def close(self) -> None:
        # 空操作。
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
        # 真正的逻辑在下一个函数。外面这一层只多了一个统计耗时的装饰器。
        return self._recv_requests(local_reqs)

    # 【干什么】recv_requests 的主体，三步：要不要收 → 收并广播 → 整理多模态数据。
    def _recv_requests(self, local_reqs: Optional[List[AbortReq]]) -> List:
        # [略过] 测试用的钩子。
        # 默认是 None。
        if self.scripted_scheduler_hook is not None:
            # 让测试脚本执行一步。
            self.scripted_scheduler_hook.step()

        # [略过] 可选优化：不必每一步都收。广播也有开销，隔几步收一次可以省一点。
        # 默认是 None。
        if self.recv_skipper is not None:
            # 把上一步的批次告诉它，由它决定这次收不收。
            if not self.recv_skipper.handle(self.get_last_batch()):
                # 这次不收，当作没有新请求。所有 rank 判断结果一致，
                # 所以不会有人漏掉广播。
                return []

        # 收消息，并让所有卡都拿到。
        recv_reqs = self._recv_and_broadcast(local_reqs)

        # [略过] 纯文本模型在函数开头就返回了。
        # 直接修改列表里的请求，没有返回值。
        self._finalize_shm_features(recv_reqs)

        # 返回这一步的新请求和命令，交给调度器分发处理。
        return recv_reqs

    # 【干什么】rank 0 从 socket 取消息，再广播给其他卡。
    def _recv_and_broadcast(self, local_reqs: Optional[List[AbortReq]]) -> List:
        # 带头的 rank 得到列表，其他 rank 得到 None。
        recv_reqs = self._pull_raw_reqs()

        # [略过] 测试和特殊场景用：先攒住请求，再一起放行。
        # 默认是 None。
        if self.input_blocker is not None:
            # 由它决定现在放行哪些。
            recv_reqs = self.input_blocker.handle(recv_reqs)

        # 广播之后，所有 rank 的 recv_reqs 都变成同样的列表。
        recv_reqs = self._broadcast_reqs_across_ranks(recv_reqs, local_reqs)

        # 有些字段不能直接序列化，发送前用 pickle 包了一层，这里拆开。
        # 与 TokenizerManager._send_one_request 里的 wrap_pickle_fields 对应。
        # 只有第一段流水线需要拆，后面的段收到的已经是拆好的。
        if get_parallel().pp_rank == 0:
            # 逐个请求拆开，直接改在原对象上。
            self.unwrap_pickle_wrapper(recv_reqs)

        # 普通情况下原样返回。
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
        # 第一段流水线。不开 PP 时所有卡都是这种情况。
        if get_parallel().pp_rank == 0:
            # 而且是组里带头的那张卡。
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                # 准备装消息的列表。
                recv_reqs = []

                # [略过] Rust 服务模式。
                # 默认是 False。
                # Rust ringbuffer backend: drain the in-process ring fed by the
                # embedded Rust TokenizerManager instead of a zmq socket. Same
                # non-blocking, msgpack-decoded contract as the zmq path below.
                if self.rust_server_mode:
                    # 从 Rust 的内存队列里一次取完。
                    recv_reqs.extend(
                        # 最多取这么多条。
                        self.recv_from_tokenizer.drain(self.max_recv_per_poll)
                    )
                    # 直接返回，不走 ZMQ。
                    return recv_reqs

                # 一直取到空为止。NOBLOCK 表示没有消息就立刻抛 ZMQError，于是跳出循环。
                # [并发] 这里绝不能阻塞等待：老请求还在等着 decode，
                #        停下来等新请求，GPU 就闲了。
                while True:
                    try:
                        # 收够上限，
                        if self.recv_limit_reached(len(recv_reqs)):
                            # 就先不收了，剩下的留到下一步。
                            break
                        # 取一条消息。没有消息时不等待，立刻抛出 ZMQError。
                        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)
                    # 队列空了，这是正常情况，不是错误。
                    except zmq.ZMQError:
                        # 结束收取。
                        break
                    # 放进列表，继续取下一条。
                    recv_reqs.append(recv_req)

                # 同样的方式，再取 Engine 直接发来的控制命令。
                while True:
                    try:
                        # 与上面共用同一个上限。
                        if self.recv_limit_reached(len(recv_reqs)):
                            # 收够就停。
                            break
                        # 取一条控制命令。
                        recv_rpc = sock_recv(self.recv_from_rpc, zmq.NOBLOCK)
                    # 没有命令，
                    except zmq.ZMQError:
                        # 结束收取。
                        break
                    # 排在普通请求后面。
                    recv_reqs.append(recv_rpc)
            else:
                # 不带头的 rank 不取，返回 None 等广播。
                recv_reqs = None
        else:
            # 后面的流水线段，也只有带头的 rank 接收。
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                # [略过] 流水线并行：后面的段没有 socket，从前一段的对应 rank 接过来。
                # 算出本 DP 组在这一段里的起始位置。
                dp_offset = (
                    # 自己是第几个 DP 组，
                    get_parallel().attn_dp_rank
                    # 乘上每组的上下文并行数，
                    * get_parallel().attn_cp_size
                    # 再乘上每组的张量并行数，就是前面的组占了多少张卡。
                    # 不开 DP 时结果是 0。
                    * get_parallel().attn_tp_size
                )
                # 一对一传送：上一段的带头 rank 发，自己收。
                recv_reqs = point_to_point_pyobj(
                    # 要发送的数据。自己是接收方，所以给空列表。
                    [],
                    # 自己的全局编号。
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                    # 走 CPU 通信组。
                    get_parallel().world_group.cpu_group,
                    # 发送方：上一段里相同位置的 rank。
                    (get_parallel().pp_rank - 1) * get_parallel().tp_size + dp_offset,
                    # 接收方：自己。
                    # [例] tp_size=2，自己是 pp_rank=1 → 从全局 0 号发到 2 号。
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                )
            else:
                # 不带头，等广播。
                recv_reqs = None
        # 列表或 None。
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
        # 没有传就当作空列表。
        local_reqs = local_reqs or []
        # [略过] DP attention。各 DP 组处理不同的请求，所以分两类发：
        #        work    = 生成请求、取消请求，只发给本组
        #        control = 清缓存、换权重等命令，所有组都要执行
        # 默认不开，直接看下面的 else。
        if get_parallel().attn_dp_enabled:
            # 本 DP 组带头的 rank，手里有消息。
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                # 拆成两类。
                work_reqs, control_reqs = self._split_work_and_control_reqs(recv_reqs)
                # 本地决定取消的请求属于生成类。
                work_reqs.extend(local_reqs)
            else:
                # 其他 rank 手里什么也没有，
                work_reqs = None
                # 两类都等着接收。
                control_reqs = None

            # 生成类：只在本 DP 组内广播。
            work_reqs = attn_cp_tp_broadcast_pyobj(work_reqs)

            # 控制类要不要也只在组内广播？满足一条即可：
            # When dp_attention_local_control_broadcast is enabled, each DP
            # group leader already receives control messages from the DP
            # controller, so we broadcast within attn_tp_group + attn_cp_group
            # instead of the full tp_group.  This avoids an expensive
            # all-ranks gloo sync.
            _local_ctrl = (
                # 开启了相应选项，此时每个组的带头 rank 都已经收到了命令，
                get_parallel().enable_dp_attention_local_control_broadcast
                # 或者本实例是中途加入集群的。
                or get_exec().moe.is_ep_scale_joiner
            )
            # 组内广播就够了。
            if _local_ctrl:
                # 只在本组内发，省去全体同步的开销。
                control_reqs = attn_cp_tp_broadcast_pyobj(control_reqs)
            # 否则要发给所有卡。
            elif get_parallel().tp_size != 1:
                # 整个 TP 组。
                tp_group = get_parallel().tp_group
                # 由全局的 0 号卡广播。
                control_reqs = broadcast_pyobj(
                    # 要发的命令；其他卡这里是 None。
                    control_reqs,
                    # 自己的编号，用来判断是发还是收。
                    tp_group.rank,
                    # 走 CPU 通信组。
                    tp_group.cpu_group,
                    # 发送方：组里的第一张卡。
                    src=tp_group.ranks[0],
                )
            # 两类重新合成一个列表。
            recv_reqs = work_reqs + control_reqs
        else:
            # 普通情况看这里。先把本地决定取消的请求接在后面。
            # 带头的 rank 手里有列表；其他 rank 是 None，跳过。
            if recv_reqs is not None:
                # 新请求在前，取消请求在后，保证先认识请求、再取消它。
                recv_reqs = [*recv_reqs, *local_reqs]
            # 单卡不用广播。多卡则从 rank 0 发给整个 TP 组。
            # [并发] 走 CPU 通信组，不占用 GPU。
            if get_parallel().tp_size != 1:
                # 本组所有的卡。
                tp_group = get_parallel().tp_group
                # [略过] 共享内存版的快速通道，结果与 broadcast_pyobj 相同，只是更快。
                # 第一次调用会建好通道，之后复用。不可用时返回 None。
                exchange = get_shm_exchange(
                    # 哪些卡参与。
                    group=tp_group.cpu_group,
                    # 用途名，不同用途各用一条通道。
                    kind="recv",
                    # 跨机器时要不要用，由环境变量决定。
                    multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
                )
                # 快速通道可用。
                if exchange is not None:
                    # 用快速通道广播。
                    recv_reqs = _broadcast_via_exchange(
                        # 数据、通道、参与的卡。
                        recv_reqs, exchange=exchange, tp_group=tp_group
                    )
                else:
                    # 标准做法：把列表序列化成字节，再广播给所有卡。
                    recv_reqs = broadcast_pyobj(
                        # 要发的请求；其他卡这里是 None。
                        recv_reqs,
                        # 自己的编号，用来判断是发还是收。
                        tp_group.rank,
                        # 走 CPU 通信组。
                        tp_group.cpu_group,
                        # 发送方：组里的第一张卡。
                        src=tp_group.ranks[0],
                    )
        # 至此，所有卡手里的列表完全相同。
        return recv_reqs

    # 【干什么】拆开发送端用 pickle 包起来的字段。直接改请求对象，不返回新列表。
    def unwrap_pickle_wrapper(self, recv_reqs: Optional[List]) -> None:
        # 没有新请求，
        if not recv_reqs:
            # 就不用拆。
            return

        # 逐个处理。
        for req in recv_reqs:
            # 单条请求。
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                # 把打包的字段还原成对象。
                req.unwrap_pickle_fields()
            # 一批请求打成一包的情况。
            elif isinstance(
                # 生成类或向量类的批量包。
                req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
            ):
                # 遍历包里的每一条，
                for sub_req in req:
                    # 逐条还原。控制命令没有打包字段，不需要处理。
                    sub_req.unwrap_pickle_fields()

    # [略过] 多模态编码器单独部署（EPD 分离）时才生效，否则原样返回。
    def _apply_mm_receiver(self, recv_reqs: List) -> List:
        # 三个条件都满足才需要处理：
        # Process MM requests under EPD-disaggregation mode
        if (
            # 第一段流水线，
            get_parallel().pp_rank == 0
            # 本实例只跑语言模型，图像由别处编码，
            and get_disagg().language_only
            # 并且编码结果是直接发给调度器的。
            and get_disagg().encoder_transfer_backend
            # 这两种传输方式属于直接发给调度器。
            in ["zmq_to_scheduler", "mooncake"]
        ):
            # 图像特征已到齐的请求放行，没到齐的继续等，失败的单独列出。
            recv_reqs, abort_reqs = self.mm_receiver.process_waiting_requests(recv_reqs)
            # 逐个处理失败的请求。
            for req, error_msg, error_code in abort_reqs:
                # 没有给出错误码，
                if error_code is None:
                    # 就当作服务器内部错误（500）。
                    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                # 已经是标准的错误码，
                elif isinstance(error_code, HTTPStatus):
                    # 直接用。
                    status_code = error_code
                else:
                    # 是数字就转换成标准错误码。
                    status_code = HTTPStatus(int(error_code))
                # 给请求标上失败原因。
                prepare_abort(req, error_msg, status_code=status_code)
                # 释放它占用的资源，并把失败结果发给用户。
                self.request_retirer.retire_unadmitted(req)
        # 剩下的就是可以排队的请求。
        return recv_reqs

    # [略过] 多模态专用。值得一看的是它的思路：先让每张卡各自尝试，再汇总，
    #        只要有一张卡失败，所有卡都判定该请求失败，保证各卡结论一致。
    def _finalize_shm_features(self, recv_reqs: Optional[List]) -> None:
        """Materialize SHM features or mark the request failed on every rank."""
        # 没有请求，或者不是多模态模型，
        if not recv_reqs or not self.model_config.is_multimodal:
            # 直接返回。纯文本模型每次都走这里。
            return

        # 收集所有要检查的请求。
        tokenized_reqs = []
        # 逐个查看收到的消息。
        for req in recv_reqs:
            # 单条请求，
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                # 直接加入。
                tokenized_reqs.append(req)
            # 一批请求打成一包，
            elif isinstance(
                req,
                # 两种批量包之一，
                (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
            ):
                # 把里面的每一条都加入。
                tokenized_reqs.extend(req.batch)
        # 没有要检查的，或者都没有用共享内存，
        if not tokenized_reqs or not has_shm_features(tokenized_reqs):
            # 就不用往下走。
            return

        # 读取并行配置。
        # 1. wait until every rank has opened the shared feature segments
        parallel = get_parallel()
        # 有多个 DP 组时，只需组内同步。
        if parallel.attn_dp_enabled:
            # 组内有多张卡，
            if parallel.attn_tp_size > 1:
                # 就互相等一等，确保大家都已打开那块共享内存。
                barrier(group=parallel.attn_tp_group.cpu_group)
            # [略过] 上下文并行，
            if parallel.attn_cp_size > 1:
                # 同样互相等一等。
                barrier(group=parallel.attn_cp_group.cpu_group)
        # 没有 DP 组，但是有多张卡，
        elif parallel.tp_size > 1:
            # 整个 TP 组互相等一等。
            # 必须等齐：先读完的卡可能把共享内存删掉，没来得及打开的卡就读不到了。
            barrier(group=parallel.tp_group.cpu_group)

        # 每个请求一个标记：0 = 成功，1 = 失败。
        # 2. materialize independently so one bad VLM request does not stop the loop
        failed = torch.zeros(len(tokenized_reqs), dtype=torch.int32)
        # 逐个请求处理。
        for index, req in enumerate(tokenized_reqs):
            # 这个请求没有用共享内存，
            if not has_shm_features([req]):
                # 跳过。
                continue
            try:
                # 把图像特征从共享内存复制成普通张量。
                unwrap_shm_features(req)
            # 失败了，例如共享内存已经不见了。
            except Exception:
                logger.exception(
                    "Failed to materialize shared-memory multimodal features for rid=%s",
                    req.rid,
                )
                # 释放剩余的资源。
                discard_shm_features(req)
                # 标记为失败，继续处理下一个，不影响其他请求。
                failed[index] = 1

        # 有多个 DP 组时，在组内汇总。
        # 3. all ranks reject the same requests before entering model collectives
        if parallel.attn_dp_enabled:
            # 组内有多张卡，
            if parallel.attn_tp_size > 1:
                # 对标记取最大值：只要有一张卡是 1，所有卡都变成 1。
                all_reduce(
                    # 就地修改 failed，走 CPU 通信。
                    failed, op=ReduceOp.MAX, group=parallel.attn_tp_group.cpu_group
                )
            # [略过] 上下文并行，
            if parallel.attn_cp_size > 1:
                # 再汇总一次。
                all_reduce(
                    # 同样取最大值。
                    failed, op=ReduceOp.MAX, group=parallel.attn_cp_group.cpu_group
                )
        # 没有 DP 组，
        elif parallel.tp_size > 1:
            # 在整个 TP 组里汇总。
            all_reduce(failed, op=ReduceOp.MAX, group=parallel.tp_group.cpu_group)

        # 准备一个错误对象，放在失败的请求上。
        error = MMInputsProcessError(
            "Failed to materialize shared-memory multimodal features on a scheduler rank."
        )
        # 再检查一遍所有请求。
        for index, req in enumerate(tokenized_reqs):
            # 至少有一张卡失败了。
            if failed[index].item():
                # 即使本卡成功了，也要放弃，与其他卡保持一致。
                discard_shm_features(req)
                # 用错误对象代替特征，后面会据此给用户返回错误。
                req.mm_inputs = error

    # [略过] 仅 DP attention 使用：把消息分成"生成类"和"控制类"。
    # [坑] 取消请求（AbortReq）归在生成类，必须和它要取消的请求走同一条路，
    #      否则"取消"可能比"请求"先到，就取消不掉了。
    def _split_work_and_control_reqs(self, recv_reqs: List):
        # 生成类：把符合类型的消息挑出来，保持原来的顺序。
        # An AbortReq arrives behind its request on this DP group's own socket;
        # the work channel keeps that order, the broadcast from global rank 0 does not.
        work_reqs = [
            # 留下这条消息，
            req
            # 遍历所有消息，
            for req in recv_reqs
            # 条件是属于下面几种类型之一：
            if isinstance(
                req,
                (
                    # 生成请求，
                    TokenizedGenerateReqInput,
                    # 向量请求，
                    TokenizedEmbeddingReqInput,
                    # 一批生成请求，
                    BatchTokenizedGenerateReqInput,
                    # 一批向量请求，
                    BatchTokenizedEmbeddingReqInput,
                    # 以及取消请求。
                    AbortReq,
                ),
            )
        ]
        # 控制类：不属于上面几种的，全部算进来。
        control_reqs = [
            # 留下这条消息，
            req
            # 遍历所有消息，
            for req in recv_reqs
            # 条件与上面正好相反。
            if not isinstance(
                req,
                (
                    # 类型列表与上面相同。
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                    AbortReq,
                ),
            )
        ]
        # 两类分别返回。
        return work_reqs, control_reqs


# [略过] broadcast_pyobj 的快速版：先用共享内存告诉大家数据多大，是空的就不再通信。
# 【干什么】先用共享内存告诉大家数据有多大，不是空的才真正广播。
def _broadcast_via_exchange(
    recv_reqs: Optional[List], *, exchange: ShmTagExchange, tp_group
) -> List:
    """Same result as broadcast_pyobj; the size travels through shared memory and
    only a non-empty payload goes over the cpu group."""
    # 自己是不是发送方。
    is_src = tp_group.rank == tp_group.ranks[0]
    # 发送方把请求序列化成字节。没有请求，或者自己不是发送方，就用空字节。
    payload = pickle.dumps(recv_reqs) if is_src and recv_reqs else b""
    # 通过共享内存交换长度。[0][0] 取的是发送方报出的长度。
    size = exchange.allgather([len(payload)])[0][0]
    # 长度为 0，说明这一步没有新请求。大多数步都是这样，省下一次广播。
    if size == 0:
        # 发送方返回自己原来的空列表，其他卡返回新的空列表。
        return recv_reqs if is_src else []
    # 有数据，自己是发送方。
    if is_src:
        # 把字节包成张量，因为广播接口只收张量。
        data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        # 发出去。
        torch.distributed.broadcast(
            # 由组里的第一张卡发，走 CPU 通信。
            data, src=tp_group.ranks[0], group=tp_group.cpu_group
        )
        # 自己手里本来就有原对象，直接返回。
        return recv_reqs
    # 接收方：按刚才得知的长度准备好空间。
    data = torch.empty(size, dtype=torch.uint8)
    # 接收数据，填进 data。
    torch.distributed.broadcast(data, src=tp_group.ranks[0], group=tp_group.cpu_group)
    # 还原成请求列表。
    return pickle.loads(data.numpy().tobytes())
