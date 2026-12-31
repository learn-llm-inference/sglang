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
    recv_from_tokenizer: Union[zmq.Socket, "ScriptedTokenizerRecvProxy"]
    recv_from_rpc: Optional[zmq.Socket]
    send_to_tokenizer: SenderWrapper
    send_to_detokenizer: SenderWrapper
    send_metrics_from_scheduler: Optional[zmq.Socket]

    @classmethod
    def create(
        cls,
        *,
        port_args: PortArgs,
        is_rank_zero: bool,
        skip_tokenizer_init: bool,
        metrics_enabled: bool,
        enable_scripted_runtime: bool,
    ) -> "SchedulerIpcChannels":
        context = zmq.Context(2)

        # 只有负责收发的 rank 才建 socket。
        if is_rank_zero:
            recv_from_tokenizer = get_zmq_socket(
                context, zmq.PULL, port_args.scheduler_input_ipc_name, False
            )
            if enable_scripted_runtime:
                from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
                    ScriptedTokenizerRecvProxy,
                )

                recv_from_tokenizer = ScriptedTokenizerRecvProxy(
                    underlying=recv_from_tokenizer
                )
            # Engine 直接调用调度器方法（例如保存权重）时走这条线，与普通请求分开。
            recv_from_rpc = get_zmq_socket(
                context, zmq.DEALER, port_args.rpc_ipc_name, False
            )

            # 控制类请求的回复不需要反分词，直接发回 TokenizerManager。
            send_to_tokenizer_raw = get_zmq_socket(
                context, zmq.PUSH, port_args.tokenizer_ipc_name, False
            )
            # 生成的 token 从这里发出。用户只要 token id 时，跳过反分词进程直接发回去。
            if skip_tokenizer_init:
                # No decode work: send outputs straight to the tokenizer side
                # (MultiTokenizerRouter fans out when tokenizer_worker_num > 1).
                send_to_detokenizer_raw = get_zmq_socket(
                    context, zmq.PUSH, port_args.tokenizer_ipc_name, False
                )
            else:
                # Send to the DetokenizerManager
                send_to_detokenizer_raw = get_zmq_socket(
                    context, zmq.PUSH, port_args.detokenizer_ipc_name, False
                )

            send_to_tokenizer = SenderWrapper(send_to_tokenizer_raw)
            send_to_detokenizer = SenderWrapper(send_to_detokenizer_raw)
        else:
            recv_from_tokenizer = None
            recv_from_rpc = None
            # 其他 rank 放一个空壳：调用发送什么也不做。
            # 这样各 rank 能执行同一份代码，不必到处写 if rank == 0。
            send_to_tokenizer = SenderWrapper(None)
            send_to_detokenizer = SenderWrapper(None)

        if metrics_enabled:
            send_metrics_from_scheduler = get_zmq_socket(
                context, zmq.PUSH, port_args.metrics_ipc_name, False
            )
        else:
            send_metrics_from_scheduler = None

        return cls(
            recv_from_tokenizer=recv_from_tokenizer,
            recv_from_rpc=recv_from_rpc,
            send_to_tokenizer=send_to_tokenizer,
            send_to_detokenizer=send_to_detokenizer,
            send_metrics_from_scheduler=send_metrics_from_scheduler,
        )
