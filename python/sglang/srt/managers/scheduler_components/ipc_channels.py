# ============================================================
# 【这个文件管什么】调度器和外界通信用的 ZMQ socket，都在这里创建。
# 【在全局的位置】Scheduler.init_ipc_channels → SchedulerIpcChannels.create
# 【对照 nano-vllm】没有对应物。nano-vllm 的调度器就在主进程里，直接函数调用。
# ============================================================

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

import zmq

from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper
from sglang.srt.server_args import PortArgs
from sglang.srt.utils.network import get_zmq_socket

if TYPE_CHECKING:
    from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
        ScriptedTokenizerRecvProxy,
    )


# 【一句话】调度器的全部收发通道。
# 【谁创建，活多久】Scheduler 初始化时创建，每个进程一份。
# [图] 各进程间的连线（PUSH 只能发，PULL 只能收）：
#
#   TokenizerManager --PUSH--> scheduler_input_ipc --PULL--> Scheduler (rank 0)
#          ^                                                      |
#          |                                                      | PUSH
#         PULL                                                    v
#   tokenizer_ipc <--PUSH-- DetokenizerManager <--PULL-- detokenizer_ipc
#
# [坑] 只有带头的 rank 有收发请求的 socket（不开 DP 时就是 rank 0），其他都是 None。
#      其他 rank 的请求靠带头的 rank 广播得来，见 request_receiver.py。
@dataclass(frozen=True, slots=True, kw_only=True)
class SchedulerIpcChannels:
    # 收请求：TokenizerManager 发来的。
    recv_from_tokenizer: Union[zmq.Socket, "ScriptedTokenizerRecvProxy"]
    # 收控制命令：Engine 直接发来的。
    recv_from_rpc: Optional[zmq.Socket]
    # 发控制命令的回复，直接回主进程。
    send_to_tokenizer: SenderWrapper
    # 发生成的 token，去往反分词进程。
    send_to_detokenizer: SenderWrapper
    # 发指标。没开启指标时是 None。
    send_metrics_from_scheduler: Optional[zmq.Socket]

    # 【干什么】创建所有通道。【何时被调用】Scheduler.init_ipc_channels。
    @classmethod
    def create(
        cls,
        *,
        # 各条链路的地址。
        port_args: PortArgs,
        # 自己是不是带头的 rank。
        is_rank_zero: bool,
        # True 表示不需要反分词。
        skip_tokenizer_init: bool,
        # 是否发送指标。
        metrics_enabled: bool,
        # [略过] 测试用。
        enable_scripted_runtime: bool,
    ) -> "SchedulerIpcChannels":
        # 创建 ZMQ 上下文，参数 2 是后台 IO 线程数。
        context = zmq.Context(2)

        # 只有负责收发的 rank 才建 socket。
        if is_rank_zero:
            # PULL = 只收不发。最后的 False 表示连接到对方已绑定的地址。
            recv_from_tokenizer = get_zmq_socket(
                # 对端是 TokenizerManager.send_to_scheduler。
                context, zmq.PULL, port_args.scheduler_input_ipc_name, False
            )
            # [略过] 测试时用。
            if enable_scripted_runtime:
                from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
                    ScriptedTokenizerRecvProxy,
                )

                # 套一层代理，让测试脚本能控制每一步收到什么。
                recv_from_tokenizer = ScriptedTokenizerRecvProxy(
                    # 真正的 socket 还在里面。
                    underlying=recv_from_tokenizer
                )
            # Engine 直接调用调度器方法（例如保存权重）时走这条线，与普通请求分开。
            # DEALER = 能收也能发，因为命令执行完要给回复。
            recv_from_rpc = get_zmq_socket(
                # 对端是 Engine.send_to_rpc。
                context, zmq.DEALER, port_args.rpc_ipc_name, False
            )

            # 控制类请求的回复不需要反分词，直接发回 TokenizerManager。
            # PUSH = 只发不收。
            send_to_tokenizer_raw = get_zmq_socket(
                # 对端是 TokenizerManager.recv_from_detokenizer。
                # 反分词进程也往这个地址发，PULL 端可以同时接收多个发送者。
                context, zmq.PUSH, port_args.tokenizer_ipc_name, False
            )
            # 生成的 token 从这里发出。用户只要 token id 时，跳过反分词进程直接发回去。
            if skip_tokenizer_init:
                # 对端是主进程，与上面的地址相同。
                # No decode work: send outputs straight to the tokenizer side
                # (MultiTokenizerRouter fans out when tokenizer_worker_num > 1).
                send_to_detokenizer_raw = get_zmq_socket(
                    # 注意这里用的是 tokenizer_ipc_name。
                    context, zmq.PUSH, port_args.tokenizer_ipc_name, False
                )
            else:
                # 默认情况：发给反分词进程。
                # Send to the DetokenizerManager
                send_to_detokenizer_raw = get_zmq_socket(
                    # 对端是 DetokenizerManager.recv_from_scheduler。
                    context, zmq.PUSH, port_args.detokenizer_ipc_name, False
                )

            # 包一层，发送时会顺便带上"结果该送回哪个分词进程"的信息。
            send_to_tokenizer = SenderWrapper(send_to_tokenizer_raw)
            # 同样包一层。
            send_to_detokenizer = SenderWrapper(send_to_detokenizer_raw)
        else:
            # 不收请求，设为 None。
            recv_from_tokenizer = None
            # 不收命令，设为 None。
            recv_from_rpc = None
            # 其他 rank 放一个空壳：调用发送什么也不做。
            # 这样各 rank 能执行同一份代码，不必到处写 if rank == 0。
            send_to_tokenizer = SenderWrapper(None)
            # 发送 token 的通道同样是空壳。
            send_to_detokenizer = SenderWrapper(None)

        # 指标通道单独判断，因为不带头的 rank 也可能要上报。
        if metrics_enabled:
            # 只发不收。
            send_metrics_from_scheduler = get_zmq_socket(
                # 指标的专用地址。
                context, zmq.PUSH, port_args.metrics_ipc_name, False
            )
        else:
            # 没开启指标，不建连接。
            send_metrics_from_scheduler = None

        # 把所有通道打包成一个对象返回。
        return cls(
            # 收请求。
            recv_from_tokenizer=recv_from_tokenizer,
            # 收命令。
            recv_from_rpc=recv_from_rpc,
            # 回复命令。
            send_to_tokenizer=send_to_tokenizer,
            # 发 token。
            send_to_detokenizer=send_to_detokenizer,
            # 发指标。
            send_metrics_from_scheduler=send_metrics_from_scheduler,
        )
