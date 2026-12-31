# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# ============================================================
# 【这个文件管什么】引擎的入口。负责把各个进程启动起来，并对外提供 generate() 等接口。
# 【在全局的位置】用户代码或 HTTP 服务 → Engine → TokenizerManager → Scheduler 进程
# 【对照 nano-vllm】对应 LLM / LLMEngine。最大的不同：nano-vllm 的主进程自己跑调度循环；
#   这里的主进程只管分词和收发消息，调度循环在子进程里。
# 【建议阅读顺序】Engine._launch_subprocesses → Engine._launch_scheduler_processes
#   → _wait_for_scheduler_ready
# 【第一遍可跳过】Rust 服务、gRPC、权重缓存守护进程（weight cache daemon）、Ray 相关代码
# ============================================================
"""
The entry point of inference server. (SRT = SGLang Runtime)

This file implements python APIs for the inference engine.
"""

from __future__ import annotations

import asyncio
import atexit
import copy
import dataclasses
import gc
import logging
import multiprocessing as mp
import os
import random
import signal
import tempfile
import threading
import time
import types
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
    cast,
)

import msgspec
import torch
import uvloop
import zmq

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.elastic_ep.expert_backup_manager import run_expert_backup_manager
from sglang.srt.entrypoints.engine_info_bootstrap_server import (
    EngineInfoBootstrapServer,
)
from sglang.srt.entrypoints.engine_score_mixin import EngineScoreMixin
from sglang.srt.entrypoints.EngineBase import EngineBase
from sglang.srt.entrypoints.server_utils import (
    launch_dummy_health_check_server,
    set_prometheus_multiproc_dir,
    start_follower_grpc_server,
)
from sglang.srt.entrypoints.sidecar import rust_server_sidecar
from sglang.srt.environ import envs
from sglang.srt.managers.data_parallel_controller import (
    SCHEDULER_PIDS_ARG,
    run_data_parallel_controller_process,
    run_scheduler_process_with_init_pipe,
)
from sglang.srt.managers.detokenizer_manager import run_detokenizer_process
from sglang.srt.managers.disagg_service import start_disagg_service_for_rust_server
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    CloseSessionReqInput,
    DestroyWeightsUpdateGroupReqInput,
    EmbeddingReqInput,
    EndWeightUpdateReqInput,
    GenerateReqInput,
    GetWeightsByNameReqInput,
    InitWeightsUpdateGroupReqInput,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterReqInput,
    MultimodalDataInputFormat,
    OpenSessionReqInput,
    ProfileReq,
    ProfileReqType,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    RpcReqInput,
    RpcReqOutput,
    UnloadLoRAAdapterReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromTensorReqInput,
    sock_recv,
    sock_send,
)
from sglang.srt.managers.multi_tokenizer_mixin import (
    MultiTokenizerRouter,
    get_main_process_id,
    read_from_shared_memory,
    run_multi_detokenizer_router_process,
    write_data_for_multi_tokenizer,
)
from sglang.srt.managers.req_types import ReturnHiddenStatesMode
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.managers.tokenizer_manager import (
    TokenizerManager,
    get_tokenizer_worker_class,
)
from sglang.srt.mem_cache.hicache_storage import merge_scheduler_info_layouts
from sglang.srt.observability import metrics_collector
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_TOKENIZER,
    resolve_collector_class,
    tokenizer_metric_labels,
)
from sglang.srt.observability.request_dump import CrashDumpGrace
from sglang.srt.observability.startup_time import build_engine_startup_time
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.parser.template_detection import resolve_auto_parsers
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.platforms import current_platform
from sglang.srt.plugins import load_plugins
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_model,
    get_observability,
    get_parallel,
    get_serving,
    publish,
    restore_context,
    snapshot_context,
)
from sglang.srt.sampling.watermarking.core import redact_watermark_secrets
from sglang.srt.server_args import (
    PortArgs,
    ServerArgs,
    redact_server_args_secrets,
    reject_removed_kwargs,
)
from sglang.srt.utils import (
    MultiprocessingSerializer,
    SerializedTensorPayload,
    assert_pkg_version,
    configure_logger,
    get_bool_env_var,
    is_cuda,
    is_mnnvl_fabric_device,
    kill_process_tree,
    maybe_reindex_device_id,
    normalize_serialized_named_tensor_payloads,
    numa_utils,
    set_ulimit,
)
from sglang.srt.utils.device import is_maca
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins
from sglang.srt.utils.network import (
    NetworkAddress,
    get_free_port,
    get_zmq_socket,
    is_port_available,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.watchdog import SubprocessWatchdog
from sglang.srt.weight_cache.daemon import spawn_weight_cache_daemon
from sglang.srt.weight_cache.protocol import (
    cleanup_stale_daemon_files,
    compute_local_gpu_id,
    get_ready_path,
)
from sglang.version import __version__

logger = logging.getLogger(__name__)
asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

_is_cuda = is_cuda()


# 【干什么】准备一份可以写进日志的参数表。
def _server_args_for_logging(server_args: ServerArgs) -> Dict[str, Any]:
    # resolved_dict() 是最终生效的参数；密钥之类的敏感值会先被遮住。
    return redact_server_args_secrets(server_args.resolved_dict())


# 【一句话】"调度器进程已经启动"的凭据：里面是等待它们就绪、等待它们退出的函数。
# 【谁创建，活多久】_launch_scheduler_processes 创建，Engine 一直持有到关闭。
# 【关键字段】
#   wait_for_ready              调用它才会真正等模型加载完
#   scheduler_infos             就绪后，子进程汇报的信息（例如最大输入长度）
#   all_child_pids              所有子进程号，关闭时用来清理
@dataclasses.dataclass
class SchedulerInitResult:
    """Result from launching schedulers."""

    # 各调度器就绪后汇报的信息，每个调度器一个字典。
    scheduler_infos: List[Dict[str, Any]]
    # 所有子进程的进程号。
    all_child_pids: List[int] = dataclasses.field(default_factory=list)
    # 调用它才会真正等待模型加载完。默认是什么也不做的空函数。
    wait_for_ready: Callable[[], None] = lambda: None
    # 调用它会一直等到调度器进程退出。
    block_until_scheduler_exits: Callable[[], None] = lambda: None
    # [略过] 给"从别的实例拉权重"功能用的小服务。
    engine_info_bootstrap_server: Optional[Any] = None
    # [略过] 仅 Rust 服务模式：PD 分离用的 KV 引导服务。
    # Rust-server mode only: a KV bootstrap server the Rust server cannot serve.
    kv_bootstrap_server: Optional[Any] = None
    # [略过] 可选的 gRPC 服务。
    grpc_server: Optional[Any] = None
    # 本进程直接启动的调度器进程（不含 DP 控制器）。
    # Rust-server mode only, for the SIGTERM drain (see
    # `sglang.srt.rust_server.shutdown`): the scheduler processes this process
    # started (not a data parallel controller), and those hosting a Rust
    # listener.
    scheduler_procs: List[Any] = dataclasses.field(default_factory=list)
    # [略过] 其中带有 Rust 监听端口的那些进程。
    rust_listener_procs: List[Any] = dataclasses.field(default_factory=list)

    # 关闭 gRPC 服务。
    def stop_grpc_server(self) -> None:
        # 没启动过就不用关。
        if self.grpc_server is not None:
            # 通知它停止。
            self.grpc_server.shutdown()
            # 清空引用，这样重复调用也不会出错。
            self.grpc_server = None


# 【干什么】在当前进程里创建 TokenizerManager 和聊天模板管理器。
# [坑] 英文注释写的是 "Launch tokenizer process"，其实没有新进程，只是创建对象。
def init_tokenizer_manager(
    server_args: ServerArgs,
    port_args: PortArgs,
    TokenizerManagerClass: Optional[TokenizerManager] = None,
) -> Tuple[TokenizerManager, TemplateManager]:
    # 允许传入自定义的类；没传就用默认的 TokenizerManager。
    # Launch tokenizer process
    TokenizerManagerClass = TokenizerManagerClass or TokenizerManager
    # 创建对象：加载分词器、建立 ZMQ 连接，都在它的 __init__ 里完成。
    tokenizer_manager = TokenizerManagerClass(server_args, port_args)

    # 模板管理器：负责把聊天消息拼成模型要求的 prompt 格式。
    # Initialize templates
    template_manager = TemplateManager()
    # 加载模板。用户指定了就用用户的，否则从模型目录里找。
    template_manager.initialize_templates(
        # 模板通常存在分词器的配置里，所以要把它传进去。
        tokenizer_manager=tokenizer_manager,
        # 模型路径，有些模板要按模型名来识别。
        model_path=get_model().model_path,
        # 用户用 --chat-template 指定的聊天模板。
        chat_template=get_serving().chat_template,
        # 用户指定的补全模板（例如代码补全）。
        completion_template=get_serving().completion_template,
    )

    # 依次处理两个解析器：思考内容解析器、工具调用解析器。
    # 每一项是：（配置名，从模板猜出来的解析器，日志里显示的名字）。
    # Resolve any remaining auto parsers using template manager's detection results
    for attr, suggested, label in (
        # 思考内容解析器：把模型的思考过程和正式回答分开。
        (
            "reasoning_parser",
            template_manager.suggested_reasoning_parser,
            "reasoning parser",
        ),
        # 工具调用解析器：从输出中提取函数调用。
        (
            "tool_call_parser",
            template_manager.suggested_tool_call_parser,
            "tool-call parser",
        ),
    ):
        # 用户没写 auto，说明已经明确指定（或不用），不需要猜。
        if tokenizer_manager.config_value(attr) != "auto":
            # 已经是明确的值，跳过这一项。
            continue
        # 猜出来了：把配置从 auto 改成猜到的值。
        if suggested is not None:
            # 第一个参数是修改来源，记录下来方便以后排查。
            tokenizer_manager.record_config_updates(
                "template-detection", **{attr: suggested}
            )
            logger.info(
                f"Auto-detected --{attr.replace('_', '-')} as '{suggested}' from chat template"
            )
        else:
            logger.warning(
                f"--{attr.replace('_', '-')}=auto specified but could not detect "
                f"{label} from chat template. Disabling {label}."
            )
            # 没猜出来：改成 None，也就是关闭这个功能。
            tokenizer_manager.record_config_updates(
                "template-detection", **{attr: None}
            )

    # 两个对象一起返回给启动流程。
    return tokenizer_manager, template_manager


# 【一句话】整个推理引擎的门面。用户拿到的就是它。
# 【谁创建，活多久】用户或 HTTP 服务创建，一个引擎一份，活到服务关闭。
# [图] 默认情况（单机、不开 DP）下的进程：
#
#   main process            Engine + TokenizerManager (+ HTTP server)
#     |-- scheduler         one per GPU (tp_rank x pp_rank)
#     `-- detokenizer       one
#
# [对照 nano-vllm] nano-vllm 多卡时，rank 0 就在主进程里；这里主进程不占 GPU，
#   每张卡都由一个子进程负责。
class Engine(EngineScoreMixin, EngineBase):
    """
    The entry point to the inference engine.

    - The engine consists of three components:
        1. TokenizerManager: Tokenizes the requests and sends them to the scheduler.
        2. Scheduler (subprocess): Receives requests from the Tokenizer Manager, schedules batches, forwards them, and sends the output tokens to the Detokenizer Manager.
        3. DetokenizerManager (subprocess): Detokenizes the output tokens and sends the result back to the Tokenizer Manager.

    Note:
    1. The HTTP server, Engine, and TokenizerManager all run in the main process.
    2. Inter-process communication is done through IPC (each process uses a different port) via the ZMQ library.
    """

    # 下面几个是"可替换的零件"：子类改掉它们，就能换成自己的实现，不用重写启动流程。
    # 参数类。
    # Some fields to allow people to override the server args
    # and launch processes for their private forks.
    server_args_class: ServerArgs = ServerArgs
    # 创建 TokenizerManager 的函数。staticmethod 防止 Python 把 self 自动传进去。
    init_tokenizer_manager_func: Callable = staticmethod(init_tokenizer_manager)
    # 调度器进程的入口函数。
    run_scheduler_process_func: Callable = staticmethod(run_scheduler_process)
    # detokenizer 进程的入口函数。
    run_detokenizer_process_func: Callable = staticmethod(run_detokenizer_process)

    # [略过] 仅用 Ray 启动时有值。
    # Backend-specific launch handle: the Ray engine schedules its actors onto a
    # placement group. Not config — a live cluster object.
    _placement_group = None
    # 是否是"加入别人引擎"的对象，见 attach_tokenizer_worker。
    # Set by attach_tokenizer_worker(): this instance only owns a tokenizer worker,
    # the engine subprocesses belong to the parent Engine.
    _attached = False
    # 多个 tokenizer 进程时，负责把结果分给各进程的转发器。
    tokenizer_router: Optional[MultiTokenizerRouter] = None
    # 多个 tokenizer 进程时，用来传启动参数的共享内存。
    _multi_tokenizer_shm = None

    # 【干什么】创建引擎：整理参数 → 启动各进程 → 建立控制命令的连接。
    # 【何时被调用】用户写 sgl.Engine(model_path=...) 时。
    def __init__(self, **kwargs):
        """
        The arguments of this function is the same as `sglang/srt/server_args.py::ServerArgs`.
        Please refer to `ServerArgs` for the documentation.
        """

        # 加载插件。必须最先做，因为插件可能要修改参数的处理方式。
        # Ensure plugins are loaded before ServerArgs construction,
        # so hooks on ServerArgs.__post_init__ fire correctly.
        load_plugins()

        # 两种用法：直接传一个现成的 server_args，或者传一堆关键字参数。
        # Parse server_args
        if "server_args" in kwargs:
            # 用法一：直接拿来用。
            # Directly load server_args
            server_args = kwargs["server_args"]
        else:
            # 用法二：先处理日志级别。用户没设就只打印错误，避免干扰自己的程序。
            # Construct server_args from kwargs
            if "log_level" not in kwargs:
                # 补上默认的日志级别。
                # Do not print logs by default
                kwargs["log_level"] = "error"
            # 检查有没有已经废弃的参数，有就报错并告诉用户该换成什么。
            reject_removed_kwargs(self.server_args_class, kwargs)
            # 用关键字参数构造 ServerArgs。
            server_args = self.server_args_class(**kwargs)
            # 记下"用户是怎么启动的"，出问题时方便复现。
            # 用 msgspec 的底层方法写入，是为了绕过 ServerArgs 自己的赋值检查。
            # There was no command line, so the call is what the operator
            # asked for. `log_level` is filled in above when absent, so it
            # shows here even when the caller did not pass it.
            msgspec.Struct.__setattr__(
                server_args,
                # 要写入的属性名。
                "_launch_command",
                # 拼成 "Engine(model_path=..., ...)" 这样的字符串。
                "Engine("
                + ", ".join(
                    # 逐个参数拼接，密钥之类的敏感内容会先被抹掉。
                    f"{k}={v!r}" for k, v in redact_server_args_secrets(kwargs).items()
                )
                + ")",
            )
        # 保存参数，之后启动进程时要用。
        self.server_args = server_args
        logger.info(f"server_args={_server_args_for_logging(server_args)}")

        # [略过] Rust 服务只能配合 HTTP 服务使用，离线 Engine 不支持，直接报错。
        # Rust Server is not supported with the offline Engine API
        if envs.SGLANG_RUST_SERVER.get():
            # 提示用户取消这个环境变量。
            raise ValueError(
                "SGLANG_RUST_SERVER is not supported with the offline Engine "
                "API; it only replaces the HTTP server path (`sglang serve`). "
                "Unset SGLANG_RUST_SERVER to use sgl.Engine."
            )

        # 先放一个空值。万一启动中途失败，退出时的清理函数访问它也不会报错。
        # Pre-initialize tokenizer_manager so the atexit handler in
        # shutdown() won't hit AttributeError.
        self.tokenizer_manager = None

        # 登记退出时的清理函数：用户的程序结束时，自动关掉所有子进程。
        # Shutdown the subprocesses automatically when the program exits
        atexit.register(self.shutdown)

        # 启动所有进程，这是最核心的一步。返回值依次是：
        # 分词管理器、模板管理器、通信地址、调度器启动结果、看门狗、权重缓存进程。
        # Launch subprocesses
        (
            tokenizer_manager,
            template_manager,
            port_args,
            scheduler_init_result,
            subprocess_watchdog,
            weight_cache_daemon_procs,
        ) = self._launch_subprocesses(
            # 整理好的参数。
            server_args=server_args,
            # 下面几个函数都可以被子类替换，方便扩展：怎样创建分词管理器。
            init_tokenizer_manager_func=self.init_tokenizer_manager_func,
            # 调度器子进程要执行的函数。
            run_scheduler_process_func=self.run_scheduler_process_func,
            # 反分词子进程要执行的函数。
            run_detokenizer_process_func=self.run_detokenizer_process_func,
            # [略过] 只有 Ray 部署才用。
            placement_group=self._placement_group,
        )
        # 保存启动结果，以后 generate() 时使用。
        self.tokenizer_manager = tokenizer_manager
        # 保存模板管理器。
        self.template_manager = template_manager
        # 保存调度器的启动结果，关闭引擎时要用里面的进程号。
        self._scheduler_init_result = scheduler_init_result
        # [略过] 权重缓存进程，默认是空列表。
        # Engine-spawned weight cache daemons owned by *this* instance (empty
        # unless --weight-cache-mode daemon), so shutdown() reaps exactly what
        # this Engine spawned.
        self._weight_cache_daemon_procs = weight_cache_daemon_procs
        # 多机部署时，非 0 号机器没有分词管理器，这里就是 None。
        if tokenizer_manager is not None:
            # 把看门狗交给它，收到退出信号时由它负责停掉看门狗。
            tokenizer_manager._subprocess_watchdog = subprocess_watchdog
        # 保存通信地址。
        self.port_args = port_args

        # [略过] 多个分词进程的情况，默认不走这里。
        if isinstance(tokenizer_manager, MultiTokenizerRouter):
            # 此时拿到的只是一个转发器，自己不能处理请求。
            # --tokenizer-worker-num > 1: the router only bridges tokenizer workers to
            # the scheduler and has no generate_request. Publish the launch data the
            # workers need (same shared-memory contract as `sglang serve`) and give
            # this process its own worker so Engine.generate() keeps working here;
            # more processes join with Engine.attach_tokenizer_worker().
            self.tokenizer_router = tokenizer_manager
            # 准备其他分词进程需要的信息。
            scheduler_info = {
                # 取第一个调度器汇报的信息作为基础。
                **scheduler_init_result.scheduler_infos[0],
                # 再加上启动耗时。
                "startup_time": tokenizer_manager.startup_time,
            }
            # 写进共享内存，其他分词进程启动后从那里读。
            self._multi_tokenizer_shm = write_data_for_multi_tokenizer(
                # 要共享的三样东西：地址、参数、调度器信息。
                port_args, server_args, scheduler_info
            )
            # 在本进程里再创建一个真正能干活的分词管理器。
            self.tokenizer_manager, self.template_manager = self._init_tokenizer_worker(
                server_args, port_args, scheduler_info
            )
            # 同样把看门狗交给它。
            self.tokenizer_manager._subprocess_watchdog = subprocess_watchdog

        # 创建 ZMQ 上下文，参数 2 是后台 IO 线程数。
        # Initialize ZMQ sockets
        context = zmq.Context(2)
        # 只有 0 号机器需要发控制命令。
        if get_parallel().node_rank == 0:
            # 建立控制命令的连接，对端是调度器的 recv_from_rpc。
            # 与普通请求分开走。True 表示由这一端绑定地址。
            self.send_to_rpc = get_zmq_socket(
                context, zmq.DEALER, self.port_args.rpc_ipc_name, True
            )
        else:
            # 其他机器不发命令。
            self.send_to_rpc = None

        # [略过] 链路追踪，默认不开。
        # Enable tracing
        if get_observability().enable_trace:
            # 初始化追踪组件。
            process_tracing_init(
                # 追踪数据发到哪里。
                get_observability().otlp_traces_endpoint,
                # 服务名，用来在追踪系统里区分。
                get_observability().otlp_service_name,
                # 要追踪哪些模块。
                trace_modules=get_observability().trace_modules,
            )
            # 给当前线程起个名字，显示在追踪图里。
            thread_label = "Tokenizer"
            # PD 分离的 prefill 端，换个名字便于区分。
            if get_disagg().disaggregation_mode == "prefill":
                # 标明是 prefill 端。
                thread_label = "Prefill Tokenizer"
            # PD 分离的 decode 端。
            elif get_disagg().disaggregation_mode == "decode":
                # 标明是 decode 端。
                thread_label = "Decode Tokenizer"
            # 登记这个名字。
            trace_set_thread_info(thread_label)

        # 准备好事件循环。generate() 是普通函数，要靠它去运行异步的请求处理。
        self.loop = self._ensure_event_loop()

    # 【干什么】返回所有子进程的进程号。
    def get_all_child_pids(self) -> List[int]:
        """Returns a list of all child process PIDs."""
        # 启动子进程时已经记录在 _scheduler_init_result 里，直接取。
        return self._scheduler_init_result.all_child_pids

    # 【干什么】检查用户指定的 DP 编号是否合法。
    # DP = 数据并行：同样的模型放多份，一个请求只交给其中一份处理。
    def _resolve_routed_dp_rank(
        self,
        routed_dp_rank: Optional[int],
    ) -> Optional[int]:
        # 用户指定了编号才需要检查。
        if routed_dp_rank is not None:
            # 一共有几份。
            num_dp_ranks = get_parallel().num_dp_ranks
            # 只有一份、又指定第 0 份：等于没指定。
            if num_dp_ranks <= 1 and routed_dp_rank == 0:
                logger.debug(
                    f"routed_dp_rank={routed_dp_rank} is ignored because num_dp_ranks={num_dp_ranks}"
                )
                # 当作没指定。
                return None
            # 编号超出范围：直接报错，不要等到子进程里才出问题。
            if routed_dp_rank < 0 or routed_dp_rank >= num_dp_ranks:
                # 告诉用户合法范围是多少。
                raise ValueError(
                    f"routed_dp_rank={routed_dp_rank} out of range [0, {num_dp_ranks})"
                )

        logger.debug(f"routed_dp_rank: {routed_dp_rank}")
        # 返回检查过的编号（可能是 None，表示由系统自己选）。
        return routed_dp_rank

    # 【干什么】同步生成：传入 prompt，返回结果。用户最常用的入口。
    # [对照 nano-vllm] 相当于 LLM.generate()。
    # 不同的是，这里没有 while 循环去调用 step()：循环在调度器进程里，
    # 本函数只负责"发出请求，等结果"。
    # [图] generate → GenerateReqInput → TokenizerManager.generate_request
    #                                         ↓（ZMQ）
    #                                      调度器进程
    # 怎么读：参数很多，但都是原样装进 GenerateReqInput。
    #         真正的逻辑只有最后十几行。
    def generate(
        self,
        # prompt 文本：一条，或一个列表（一批）
        # The input prompt. It can be a single prompt or a batch of prompts.
        prompt: Optional[Union[List[str], str]] = None,
        # 采样参数
        sampling_params: Optional[Union[List[Dict], Dict]] = None,
        # prompt 的 token id
        # The token ids for text; one can either specify text or input_ids.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
        # 图片
        # The image input. It can be an image instance, file name, URL, or base64 encoded string.
        # Can be formatted as:
        # - Single image for a single request
        # - List of images (one per request in a batch)
        # - List of lists of images (multiple images per request)
        # - List of preprocessed outputs from a Huggingface processor, each as a dict containing `format`: 'processor_output' and other data
        # - List of precomputed image embeddings, each as a dict containing field `format`: 'precomputed_embedding' and `feature`: the precomputed embedding
        # See also python/sglang/srt/utils.py:load_image for more details.
        image_data: Optional[MultimodalDataInputFormat] = None,
        # 音频
        audio_data: Optional[MultimodalDataInputFormat] = None,
        # 视频
        video_data: Optional[MultimodalDataInputFormat] = None,
        # 图片哈希
        # See GenerateReqInput.mm_hashes / async_generate for the contract.
        mm_hashes: Optional[Union[List[str], List[List[str]]]] = None,
        # 路由标签
        # See GenerateReqInput.mm_routing_labels.
        mm_routing_labels: Optional[Union[List[str], List[List[str]]]] = None,
        # 内容校验值
        # SHA-256 identities for the original media contents. See
        # GenerateReqInput.mm_content_hashes.
        mm_content_hashes: Optional[
            Union[List[Optional[str]], List[List[Optional[str]]]]
        ] = None,
        # 是否返回 logprob
        return_logprob: Optional[Union[List[bool], bool]] = False,
        # 从哪个位置开始返回 logprob
        logprob_start_len: Optional[Union[List[int], int]] = None,
        # 每个位置返回前几名
        top_logprobs_num: Optional[Union[List[int], int]] = None,
        # 指定要看哪些 token 的概率
        token_ids_logprob: Optional[Union[List[List[int]], List[int]]] = None,
        # LoRA 路径
        lora_path: Optional[List[Optional[str]]] = None,
        # 自定义的 logits 处理函数
        custom_logit_processor: Optional[Union[List[str], str]] = None,
        # 是否需要思考
        require_reasoning: bool = False,
        # 是否返回隐藏状态
        return_hidden_states: Union[
            ReturnHiddenStatesMode, List[ReturnHiddenStatesMode]
        ] = False,
        # 是否返回 MoE 专家选择
        return_routed_experts: bool = False,
        # 专家选择从哪个位置开始返回
        routed_experts_start_len: int = 0,
        # 是否流式返回
        stream: bool = False,
        # PD 分离：prefill 端地址
        bootstrap_host: Optional[Union[List[str], str]] = None,
        # PD 分离：prefill 端端口
        bootstrap_port: Optional[Union[List[int], int]] = None,
        # PD 分离：配对编号
        bootstrap_room: Optional[Union[List[int], int]] = None,
        # 指定由哪份 DP 副本处理
        routed_dp_rank: Optional[int] = None,
        # PD 分离：由哪份 prefill 副本处理过
        disagg_prefill_dp_rank: Optional[int] = None,
        # KV 缓存提示
        kv_hints: Optional[Dict] = None,
        # 外部追踪信息
        external_trace_header: Optional[Dict] = None,
        # 请求编号
        rid: Optional[Union[List[str], str]] = None,
        # 会话参数
        session_params: Optional[Dict] = None,
        # 优先级
        priority: Optional[int] = None,
        # 会话编号
        session_id: Optional[str] = None,
        *,
        # 缓存隔离标记
        cache_salt: Optional[Union[List[str], str]] = None,
    ) -> Union[Dict, Iterator[Dict]]:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::GenerateReqInput`.
        Please refer to `GenerateReqInput` for the documentation.
        """
        # 先检查 DP 编号。
        routed_dp_rank = self._resolve_routed_dp_rank(routed_dp_rank)

        # 把所有参数打包成一个请求对象。下面每个参数都是原样转交，含义见上面的签名。
        obj = GenerateReqInput(
            text=prompt,
            input_ids=input_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            mm_hashes=mm_hashes,
            mm_routing_labels=mm_routing_labels,
            mm_content_hashes=mm_content_hashes,
            cache_salt=cache_salt,
            return_logprob=return_logprob,
            logprob_start_len=logprob_start_len,
            top_logprobs_num=top_logprobs_num,
            token_ids_logprob=token_ids_logprob,
            lora_path=lora_path,
            custom_logit_processor=custom_logit_processor,
            require_reasoning=require_reasoning,
            return_hidden_states=return_hidden_states,
            return_routed_experts=return_routed_experts,
            routed_experts_start_len=routed_experts_start_len,
            stream=stream,
            bootstrap_host=bootstrap_host,
            bootstrap_port=bootstrap_port,
            bootstrap_room=bootstrap_room,
            routed_dp_rank=routed_dp_rank,
            disagg_prefill_dp_rank=disagg_prefill_dp_rank,
            kv_hints=kv_hints,
            external_trace_header=external_trace_header,
            rid=rid,
            session_id=session_id,
            session_params=session_params,
            priority=priority,
        )
        # 调用后得到一个异步生成器，此时还没有真正开始执行。
        # 第二个参数是 HTTP 请求对象，这里不是 HTTP 调用，所以传 None。
        generator = self.tokenizer_manager.generate_request(obj, None)

        # 流式：边生成边返回。
        if stream:

            # 用户写的是普通的 for 循环，不能直接遍历异步生成器，
            # 所以包一层普通生成器来转换。
            def generator_wrapper():
                # 一直取，直到没有新内容。
                while True:
                    try:
                        # 向异步生成器要下一段。拿到之前，当前线程会停在这里等。
                        chunk = self.loop.run_until_complete(generator.__anext__())
                        # 交给用户。
                        yield chunk
                    # 异步生成器用这个异常表示"没有更多内容了"。
                    except StopAsyncIteration:
                        # 结束循环。
                        break

            # 返回生成器。注意：用户开始遍历时，请求才会真正发出。
            return generator_wrapper()
        # 非流式：只等一个最终结果。
        else:
            # 非流式时生成器只产出一次，就是完整结果。
            ret = self.loop.run_until_complete(generator.__anext__())
            # 返回完整结果。传入一批 prompt 时是一个列表。
            return ret

    # 【干什么】generate 的异步版本。
    # 【何时被调用】用户自己的程序已经在用 asyncio 时。
    # [并发] 多个协程可以同时调用它，调度器会把这些请求合成一批来算。
    async def async_generate(
        self,
        # prompt 文本：一条，或一个列表（一批）
        # The input prompt. It can be a single prompt or a batch of prompts.
        prompt: Optional[Union[List[str], str]] = None,
        # 采样参数
        sampling_params: Optional[Union[List[Dict], Dict]] = None,
        # prompt 的 token id
        # The token ids for text; one can either specify text or input_ids.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
        # 图片
        # The image input. It can be an image instance, file name, URL, or base64 encoded string.
        # Can be formatted as:
        # - Single image for a single request
        # - List of images (one per request in a batch)
        # - List of lists of images (multiple images per request)
        # - List of preprocessed outputs from a Huggingface processor, each as a dict containing `format`: 'processor_output' and other data
        # - List of precomputed image embeddings, each as a dict containing field `format`: 'precomputed_embedding' and `feature`: the precomputed embedding
        # See also python/sglang/srt/utils.py:load_image for more details.
        image_data: Optional[MultimodalDataInputFormat] = None,
        # 音频
        audio_data: Optional[MultimodalDataInputFormat] = None,
        # 视频
        video_data: Optional[MultimodalDataInputFormat] = None,
        # 图片哈希
        # Optional per-image routing hints (hex strings). These never replace
        # the server-computed full content/configuration identity and cannot
        # force cache sharing. See GenerateReqInput.mm_hashes.
        mm_hashes: Optional[Union[List[str], List[List[str]]]] = None,
        # 路由标签
        # See GenerateReqInput.mm_routing_labels.
        mm_routing_labels: Optional[Union[List[str], List[List[str]]]] = None,
        # 内容校验值
        mm_content_hashes: Optional[
            Union[List[Optional[str]], List[List[Optional[str]]]]
        ] = None,
        # 是否返回 logprob
        return_logprob: Optional[Union[List[bool], bool]] = False,
        # 从哪个位置开始返回 logprob
        logprob_start_len: Optional[Union[List[int], int]] = None,
        # 每个位置返回前几名
        top_logprobs_num: Optional[Union[List[int], int]] = None,
        # 指定要看哪些 token 的概率
        token_ids_logprob: Optional[Union[List[List[int]], List[int]]] = None,
        # LoRA 路径
        lora_path: Optional[List[Optional[str]]] = None,
        # 自定义的 logits 处理函数
        custom_logit_processor: Optional[Union[List[str], str]] = None,
        # 是否需要思考
        require_reasoning: bool = False,
        # 是否返回隐藏状态
        return_hidden_states: Union[
            ReturnHiddenStatesMode, List[ReturnHiddenStatesMode]
        ] = False,
        # 是否返回 MoE 专家选择
        return_routed_experts: bool = False,
        # 专家选择从哪个位置开始返回
        routed_experts_start_len: int = 0,
        # 是否流式返回
        stream: bool = False,
        # PD 分离：prefill 端地址
        bootstrap_host: Optional[Union[List[str], str]] = None,
        # PD 分离：prefill 端端口
        bootstrap_port: Optional[Union[List[int], int]] = None,
        # PD 分离：配对编号
        bootstrap_room: Optional[Union[List[int], int]] = None,
        # 指定由哪份 DP 副本处理
        routed_dp_rank: Optional[int] = None,
        # PD 分离：由哪份 prefill 副本处理过
        disagg_prefill_dp_rank: Optional[int] = None,
        # KV 缓存提示
        kv_hints: Optional[Dict] = None,
        # 外部追踪信息
        external_trace_header: Optional[Dict] = None,
        # 请求编号
        rid: Optional[Union[List[str], str]] = None,
        # 会话参数
        session_params: Optional[Dict] = None,
        # 优先级
        priority: Optional[int] = None,
        # 会话编号
        session_id: Optional[str] = None,
        *,
        # 缓存隔离标记
        cache_salt: Optional[Union[List[str], str]] = None,
    ) -> Union[Dict, AsyncIterator[Dict]]:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::GenerateReqInput`.
        Please refer to `GenerateReqInput` for the documentation.
        """
        # 先检查 DP 编号。
        routed_dp_rank = self._resolve_routed_dp_rank(routed_dp_rank)

        # 打包成请求对象。和 generate 一样，每个参数都原样转交。
        obj = GenerateReqInput(
            text=prompt,
            input_ids=input_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            mm_hashes=mm_hashes,
            mm_routing_labels=mm_routing_labels,
            mm_content_hashes=mm_content_hashes,
            cache_salt=cache_salt,
            return_logprob=return_logprob,
            logprob_start_len=logprob_start_len,
            top_logprobs_num=top_logprobs_num,
            token_ids_logprob=token_ids_logprob,
            lora_path=lora_path,
            require_reasoning=require_reasoning,
            return_hidden_states=return_hidden_states,
            return_routed_experts=return_routed_experts,
            routed_experts_start_len=routed_experts_start_len,
            stream=stream,
            custom_logit_processor=custom_logit_processor,
            bootstrap_host=bootstrap_host,
            bootstrap_port=bootstrap_port,
            bootstrap_room=bootstrap_room,
            routed_dp_rank=routed_dp_rank,
            disagg_prefill_dp_rank=disagg_prefill_dp_rank,
            kv_hints=kv_hints,
            external_trace_header=external_trace_header,
            rid=rid,
            session_id=session_id,
            session_params=session_params,
            priority=priority,
        )
        # 得到异步生成器。
        generator = self.tokenizer_manager.generate_request(obj, None)

        # 流式：把生成器直接交给用户，用户用 async for 遍历。
        if stream is True:
            # 不需要像 generate 那样再包一层。
            return generator
        # 非流式。
        else:
            # 等待唯一的一个结果并返回。
            return await generator.__anext__()

    # 【干什么】计算文本的向量表示（embedding）。
    # 和 generate 的区别：只做一次前向，不生成 token。
    def encode(
        self,
        # 要编码的文本。
        prompt: Optional[Union[str, List[str], List[Dict], List[List[Dict]]]] = None,
        # 图片
        image_data: Optional[MultimodalDataInputFormat] = None,
        # 音频
        audio_data: Optional[MultimodalDataInputFormat] = None,
        # 视频
        video_data: Optional[MultimodalDataInputFormat] = None,
        # 只保留向量的前多少维（要模型支持）。
        dimensions: Optional[int] = None,
        # 向量的返回格式：浮点数列表还是张量。
        encoding_format: Optional[str] = None,
        # LoRA 路径
        lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None,
        # [略过] 占位 token 的 id：用来找到要替换向量的位置。
        embed_override_token_id: Optional[int] = None,
        # [略过] 替换上去的向量。
        embed_overrides: Optional[List[List[torch.Tensor]]] = None,
        # 外部追踪信息
        external_trace_header: Optional[Dict] = None,
        # 请求编号
        rid: Optional[Union[List[str], str]] = None,
        # prompt 的 token id
        # The token ids for the prompt; one can either specify prompt or input_ids.
        # Required when the engine runs with skip_tokenizer_init=True.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
    ) -> Dict:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::EmbeddingReqInput`.
        Please refer to `EmbeddingReqInput` for the documentation.
        """
        # 打包成向量请求。参数原样转交。
        obj = EmbeddingReqInput(
            text=prompt,
            input_ids=input_ids,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            dimensions=dimensions,
            encoding_format=encoding_format,
            lora_path=lora_path,
            embed_override_token_id=embed_override_token_id,
            embed_overrides=embed_overrides,
            external_trace_header=external_trace_header,
            rid=rid,
        )
        # 和生成请求走同一个入口，内部会按对象类型区分。
        generator = self.tokenizer_manager.generate_request(obj, None)
        # 等待结果。
        ret = self.loop.run_until_complete(generator.__anext__())
        # 返回向量。
        return ret

    # 【干什么】encode 的异步版本，参数含义相同。
    async def async_encode(
        self,
        prompt: Optional[Union[str, List[str], List[Dict], List[List[Dict]]]] = None,
        image_data: Optional[MultimodalDataInputFormat] = None,
        audio_data: Optional[MultimodalDataInputFormat] = None,
        video_data: Optional[MultimodalDataInputFormat] = None,
        dimensions: Optional[int] = None,
        encoding_format: Optional[str] = None,
        lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None,
        embed_override_token_id: Optional[int] = None,
        embed_overrides: Optional[List[List[torch.Tensor]]] = None,
        external_trace_header: Optional[Dict] = None,
        rid: Optional[Union[List[str], str]] = None,
        # The token ids for the prompt; one can either specify prompt or input_ids.
        # Required when the engine runs with skip_tokenizer_init=True.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
    ) -> Dict:
        """
        Asynchronous version of encode method.

        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::EmbeddingReqInput`.
        Please refer to `EmbeddingReqInput` for the documentation.
        """
        # 打包成向量请求。
        obj = EmbeddingReqInput(
            text=prompt,
            input_ids=input_ids,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            dimensions=dimensions,
            encoding_format=encoding_format,
            lora_path=lora_path,
            embed_override_token_id=embed_override_token_id,
            embed_overrides=embed_overrides,
            external_trace_header=external_trace_header,
            rid=rid,
        )
        # 得到异步生成器。
        generator = self.tokenizer_manager.generate_request(obj, None)
        # 等待唯一的结果并返回。
        return await generator.__anext__()

    # 【干什么】重排序：给每一对（问题，文档）打一个相关性分数。
    def rerank(
        self,
        # [形状] [[问题, 文档], [问题, 文档], ...]
        prompt: Union[List[List[str]]],
    ) -> Dict:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::EmbeddingReqInput`.
        Please refer to `EmbeddingReqInput` for the documentation.
        """
        # 标记为 cross-encoder 请求：问题和文档会拼在一起送进模型。
        obj = EmbeddingReqInput(text=prompt, is_cross_encoder_request=True)
        # 得到异步生成器。
        generator = self.tokenizer_manager.generate_request(obj, None)
        # 等待结果。
        ret = self.loop.run_until_complete(generator.__anext__())
        # 返回分数。
        return ret

    # [略过] 【干什么】启动权重缓存进程，每张卡一个。
    # 这种进程把权重放在显存里，再共享给调度器进程，省掉从磁盘重复加载。
    # 只有用了 --weight-cache-mode daemon 才会走到。
    # 流程：算出本机有哪些卡 → 清理旧文件 → 逐个启动 → 等全部就绪
    @classmethod
    def _launch_weight_cache_daemons(cls, server_args: ServerArgs):
        """Launch weight cache daemon processes for this node's PP×TP ranks.

        All daemon processes join the same NCCL distributed group so that
        TP-sharded model loading works correctly. Each daemon holds its
        rank's weight shard in GPU memory and serves IPC handles.

        Lifecycle: these daemons are *co-terminal* with the engine. They are
        children of this process (kill_itself_when_parent_died installs
        PR_SET_PDEATHSIG) and are gracefully reaped in ``shutdown()``. They do
        NOT persist across engine restarts, so ``--weight-cache-mode daemon``
        on its own does not deliver a faster restart -- the first start is in
        fact slower (disk-load into the daemon plus the IPC handshake). The
        fast-recovery story is the standalone launcher
        (``python -m sglang.srt.weight_cache.daemon``) plus
        ``--weight-cache-mode client``, where the daemon outlives the engine.
        """
        # 多台机器时，必须有一个大家都知道的地址，否则各机器无法互相找到。
        # Multi-node needs an explicit rendezvous address; otherwise each node
        # picks its own local 127.0.0.1 port (below) and the per-node daemons
        # can never form the joint process group.
        if get_parallel().nnodes > 1 and not get_parallel().dist_init_addr:
            # 没给地址就报错。
            raise ValueError(
                "Multi-node weight cache daemons (nnodes > 1) require "
                "--dist-init-addr so all nodes rendezvous at the same endpoint."
            )

        # 本机负责哪几个 PP 阶段、哪几个 TP 编号。
        pp_rank_range, tp_rank_range, pp_size_per_node, tp_size_per_node = (
            # 按本机的编号来算。
            _calculate_rank_ranges(get_parallel().node_rank)
        )

        # 用户给了集合地址。
        # Build the distributed init method (multi-node uses the user-provided
        # dist_init_addr so all nodes reach the same endpoint).
        if get_parallel().dist_init_addr:
            # 从右边按冒号切开，得到主机名和端口。
            host, port = get_parallel().dist_init_addr.rsplit(":", 1)
            # 拼成 PyTorch 分布式要求的格式。
            dist_init_method = f"tcp://{host}:{port}"
        # 单机，没给地址。
        else:
            # 在本机随便找一个空闲端口。
            # Fresh free port for the daemons' own rendezvous, not the engine's
            # nccl_port: a pinned --nccl-port would otherwise collide with the
            # engine's own NCCL TCPStore.
            dist_init_method = NetworkAddress("127.0.0.1", get_free_port()).to_tcp()

        # 要启动的进程数 = 本机的 PP 阶段数 × 本机的 TP 编号数。
        num_daemons = len(pp_rank_range) * len(tp_rank_range)
        # 存放启动好的进程。
        daemon_procs = []
        logger.info(
            f"Launching {num_daemons} weight cache daemon(s) on node "
            f"{get_parallel().node_rank} for model={get_model().model_path}, "
            f"pp_ranks={pp_rank_range.start}..{pp_rank_range.stop - 1}, "
            f"tp_ranks={tp_rank_range.start}..{tp_rank_range.stop - 1}, "
            f"dist_init_method={dist_init_method}"
        )

        # 第一轮循环：清理上次运行留下的文件。
        # Validate and clean up stale .ready/.sock files from prior runs.
        # If a daemon is still alive at this GPU, raise instead of clobbering.
        for pp_rank in pp_rank_range:
            # 遍历本机每张卡。
            for tp_rank in tp_rank_range:
                # 算出这个编号对应本机的第几张卡。
                gpu_id = compute_local_gpu_id(
                    pp_rank,
                    tp_rank,
                    pp_size_per_node,
                    tp_size_per_node,
                    base_gpu_id=get_device().base_gpu_id,
                    gpu_id_step=get_device().gpu_id_step,
                )
                # 删掉旧的 .ready 和 .sock 文件。如果旧进程还活着，会报错而不是硬删。
                cleanup_stale_daemon_files(current_platform.get_device_uuid(gpu_id))

        # 第二轮循环：启动进程。
        for pp_rank in pp_rank_range:
            # 遍历本机每张卡。
            for tp_rank in tp_rank_range:
                # 同样先算出卡号。
                gpu_id = compute_local_gpu_id(
                    pp_rank,
                    tp_rank,
                    pp_size_per_node,
                    tp_size_per_node,
                    base_gpu_id=get_device().base_gpu_id,
                    gpu_id_step=get_device().gpu_id_step,
                )
                # 启动一个权重缓存进程。
                proc = spawn_weight_cache_daemon(
                    server_args,
                    gpu_id=gpu_id,
                    tp_rank=tp_rank,
                    pp_rank=pp_rank,
                    dist_init_method=dist_init_method,
                )

                # 记下来，后面要检查它是否还活着。
                daemon_procs.append(proc)

        # 最多等多少秒。
        # Wait for all daemons to be ready (ready file exists). On any failure
        # (readiness timeout or a daemon exiting early) terminate the siblings
        # we already spawned before propagating, so a partial launch does not
        # leak GPU-resident daemons.
        timeout = get_model().weight_cache_timeout
        # 每隔 2 秒看一次。
        check_interval = 2
        # 开始等待的时间。
        start_time = time.time()
        try:
            # 第三轮循环：等每个进程就绪。
            for pp_rank in pp_rank_range:
                # 遍历本机每张卡。
                for tp_rank in tp_rank_range:
                    # 算出卡号。
                    gpu_id = compute_local_gpu_id(
                        pp_rank,
                        tp_rank,
                        pp_size_per_node,
                        tp_size_per_node,
                        base_gpu_id=get_device().base_gpu_id,
                        gpu_id_step=get_device().gpu_id_step,
                    )
                    # 进程加载完权重后，会创建这个文件，表示"我好了"。
                    ready_path = get_ready_path(
                        current_platform.get_device_uuid(gpu_id)
                    )
                    # 文件还没出现，就继续等。
                    while not os.path.exists(ready_path):
                        # 睡一会儿再看，避免空转占满 CPU。
                        time.sleep(check_interval)
                        # 等太久了。
                        if time.time() - start_time > timeout:
                            # 报超时错误。
                            raise TimeoutError(
                                f"Weight cache daemon for pp_rank={pp_rank} "
                                f"tp_rank={tp_rank} did not become ready "
                                f"within {timeout}s"
                            )
                        # 顺便检查：有没有哪个进程已经退出。
                        # Check if daemon process is still alive
                        for p in daemon_procs:
                            # 有进程退出了，再等也没有意义。
                            if not p.is_alive():
                                # 立刻报错，并带上退出码方便排查。
                                raise RuntimeError(
                                    f"Weight cache daemon (pid={p.pid}) exited prematurely "
                                    f"with code {p.exitcode}"
                                )
                    logger.info(
                        f"Weight cache daemon for pp_rank={pp_rank} "
                        f"tp_rank={tp_rank} is ready"
                    )
        # 任何异常（包括用户按 Ctrl+C）都要先收拾干净。
        except BaseException:
            # 把已经启动的进程都停掉，否则它们会一直占着显存。
            cls._terminate_weight_cache_daemons(daemon_procs)
            # 再把原来的异常继续抛出去。
            raise

        logger.info(
            f"All {num_daemons} weight cache daemons on node "
            f"{get_parallel().node_rank} are ready"
        )
        # 返回进程列表，关闭引擎时要用。
        return daemon_procs

    # [略过] 【干什么】停止权重缓存进程：先礼貌地请它退出，超时再强制结束。
    @staticmethod
    def _terminate_weight_cache_daemons(procs, timeout: float = 10.0):
        """Gracefully stop engine-spawned weight cache daemons.

        Send SIGTERM first so each daemon's signal handler can unlink its
        ``.sock``/``.ready`` files, then SIGKILL any straggler. This matters
        because ``shutdown()`` otherwise reaps children via
        ``kill_process_tree`` (SIGKILL), which would skip that cleanup and
        leave stale files that make the next client-mode boot fail with a
        confusing "socket exists but connection refused" instead of a clean
        "no daemon" path.
        """
        # 没有进程，不用做。
        if not procs:
            # 直接返回。
            return
        # 先给所有进程发退出信号。
        for p in procs:
            # 还活着的才需要发。
            if p.is_alive():
                # 发 SIGTERM：进程收到后可以先删掉自己的文件再退出。
                p.terminate()  # SIGTERM -> daemon cleanup handler runs
        # 再逐个等待。先全部发信号再等，总时间更短。
        for p in procs:
            # 最多等 timeout 秒。
            p.join(timeout=timeout)
            # 到时间还没退出。
            if p.is_alive():
                logger.warning(
                    f"Weight cache daemon (pid={p.pid}) did not exit within "
                    f"{timeout}s of SIGTERM; sending SIGKILL."
                )
                # 发 SIGKILL 强制结束。
                p.kill()
                # 再等一次，让系统回收这个进程。
                p.join()

    # 【干什么】给每张 GPU 启动一个 Scheduler 进程。只启动，不等模型加载完。
    # 【何时被调用】_launch_subprocesses 里，端口分配好之后。
    # 【输入 / 输出】返回 SchedulerInitResult（内含 wait_for_ready）和进程列表。
    # 【副作用】创建子进程；子进程随即开始加载模型、占用显存。
    #
    # [图]
    #   dp == 1 (default)                     dp > 1
    #   main                                  main
    #     |-- scheduler tp0 pp0                 `-- DataParallelController
    #     |-- scheduler tp1 pp0                       |-- dp0: schedulers
    #     `-- ...                                     `-- dp1: schedulers
    #
    # [例] 单机 pp_size=2, tp_size=2：一共 4 个进程
    #        pp0 tp0 → GPU 0    pp0 tp1 → GPU 1
    #        pp1 tp0 → GPU 2    pp1 tp1 → GPU 3
    #
    # [对照 nano-vllm] 相当于 LLMEngine.__init__ 里为 rank 1、2…… 启动 ModelRunner 进程
    #   （nano-vllm 的 rank 0 留在主进程）。
    #   区别：nano-vllm 的子进程只会跑模型，等 rank 0 发指令；
    #   这里的每个子进程都是完整的调度器，自己决定这一步跑什么。
    @classmethod
    def _launch_scheduler_processes(
        cls,
        # 启动参数，要原样传给每个子进程。
        server_args: ServerArgs,
        # 各条通信链路的地址，也要传给每个子进程。
        port_args: PortArgs,
        # 子进程要执行的函数，默认是 run_scheduler_process。
        run_scheduler_process_func: Callable,
        *,
        # [略过] 只有 Ray 部署才用。
        placement_group=None,
    ) -> Tuple[SchedulerInitResult, Optional[List]]:
        """Launch scheduler processes using multiprocessing.
        Override in subclasses for different backends (e.g. Ray).

        Returns:
            Tuple of (SchedulerInitResult, scheduler_procs).
            scheduler_procs is None for RayEngine (uses Ray actors instead).
        """
        # 收集所有启动的进程。
        scheduler_procs = []
        # 第 1 段：判断由谁来启动调度器。
        # 数据并行（DP）时有多份模型，要多一个控制器进程来分发请求。
        use_dp_controller = (
            # 多份 DP 副本，或正在做弹性扩容，就需要控制器。
            get_parallel().num_dp_ranks > 1 or get_exec().moe.ep_join_mode == "scale"
        )
        # [略过] 只有开启 DP attention 时才可能为 True：先把调度器进程启动起来，
        #        再把它们交给 DP 控制器，省一些启动时间。
        prelaunch_dp_schedulers = (
            # 四个条件要同时满足：首先得用控制器，
            use_dp_controller
            # 开启了 DP attention，
            and get_parallel().attn_dp_enabled
            # 没有开启弹性专家并行，
            and get_exec().moe.elastic_ep_backend is None
            # 本实例也不是中途加入集群的。
            and not get_exec().moe.is_ep_joiner
        )
        # 提前启动的调度器：(pp_rank, tp_rank) → (进程号, 管道)。
        prelaunched_schedulers = {}
        # [略过] 带 Rust 监听端口的进程。
        rust_listener_procs = []

        # 第 2 段：普通情况走这里，由主进程直接启动所有调度器。
        if not use_dp_controller or prelaunch_dp_schedulers:
            # [略过] 显存节省适配器：允许运行中临时释放显存。没开启时它什么也不做。
            # Launch tensor parallel scheduler processes
            memory_saver_adapter = TorchMemorySaverAdapter.create(
                # 由配置决定是否启用。
                enable=get_exec().features.enable_memory_saver
            )
            # 收集每根管道的读端，之后逐根等"就绪"消息。
            scheduler_pipe_readers = []

            # 多机时，本机只负责一部分 rank，所以先算出本机要启动哪些。
            pp_rank_range, tp_rank_range, pp_size_per_node, tp_size_per_node = (
                # 参数是本机编号，单机时是 0。
                _calculate_rank_ranges(get_parallel().node_rank)
            )

            # 外层：本机负责的每一段流水线。不开 PP 时只循环一次。
            for pp_rank in pp_rank_range:
                # 内层：这一段里的每张卡。
                for tp_rank in tp_rank_range:
                    # 每个子进程配一根管道：子进程加载完模型后，从 writer 端汇报"我好了"，
                    # 主进程在 reader 端等。它只用于启动，之后收发请求走的是 ZMQ。
                    reader, writer = mp.Pipe(duplex=prelaunch_dp_schedulers)
                    # [例] base_gpu_id=0, gpu_id_step=1, tp_size_per_node=2：
                    #      pp_rank=1, tp_rank=0 → 0 + 1*2 + 0*1 = GPU 2
                    gpu_id = (
                        # 起始编号，用户可用 --base-gpu-id 指定。
                        get_device().base_gpu_id
                        # 跳过前面各段流水线占用的卡。
                        + ((pp_rank % pp_size_per_node) * tp_size_per_node)
                        # 再加上在本段里的位置。gpu_id_step 允许隔几张卡用一张。
                        + (tp_rank % tp_size_per_node) * get_device().gpu_id_step
                    )

                    # 只有开启 SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS（每个子进程只能看见
                    # 一张卡）时，
                    # 才会重新计算编号；默认情况下 gpu_id 不变。
                    with maybe_reindex_device_id(gpu_id) as gpu_id:
                        # [略过] 提前启动：先只给一根管道，
                        #        真正的参数稍后由控制器通过管道送来。
                        if prelaunch_dp_schedulers:
                            # 子进程的入口，它会先等着收参数。
                            target = run_scheduler_process_with_init_pipe
                            # 只传要执行的函数和管道。
                            args = (run_scheduler_process_func, writer)
                        else:
                            # 普通情况：子进程直接执行调度器入口函数。
                            target = run_scheduler_process_func
                            # 按 run_scheduler_process 的参数顺序排好。
                            args = (
                                # 启动参数。
                                server_args,
                                # 通信地址。
                                port_args,
                                # 用哪张 GPU。
                                gpu_id,
                                # 张量并行里的编号。
                                tp_rank,
                                # 流水线并行里的编号。
                                pp_rank,
                                # dp_rank：没有 DP 控制器，所以是 None。
                                None,
                                # 管道写端，子进程用它汇报"我好了"。
                                writer,
                            )
                        # 普通情况下 target 就是 scheduler.py 里的 run_scheduler_process。
                        # 创建进程对象，此时还没有启动。
                        proc = mp.Process(target=target, args=args)
                        # 启动前临时设置好环境，子进程会继承；
                        # 离开 with 后主进程恢复原样。
                        with (
                            # [略过] 显存节省功能需要的环境变量。
                            memory_saver_adapter.configure_subprocess(),
                            # 把子进程绑到离这张 GPU 最近的 CPU 和内存上，
                            # 减少数据搬运耗时。
                            numa_utils.configure_subprocess(server_args, gpu_id),
                        ):
                            # 真正启动子进程。立刻返回，不等它加载模型。
                            proc.start()

                    # 记下这个进程，看门狗和清理时要用。
                    scheduler_procs.append(proc)
                    # [略过] 判断该进程是否带 Rust 监听端口。
                    if envs.SGLANG_RUST_SERVER.get() and _rank_hosts_rust_listener(
                        pp_rank, tp_rank
                    ):
                        # [略过] 是就记下来。
                        rust_listener_procs.append(proc)
                    # 提前启动的情况：管道要交给控制器，由控制器去等。
                    if prelaunch_dp_schedulers:
                        # 记下进程号和管道。
                        prelaunched_schedulers[pp_rank, tp_rank] = (proc.pid, reader)
                        # 主进程用不到写端，关掉自己手里的这一份。
                        writer.close()
                    else:
                        # 普通情况：留着读端，稍后自己等。
                        scheduler_pipe_readers.append(reader)

        # 先复制一份，因为下面可能把控制器也插进 scheduler_procs。
        local_scheduler_procs = list(scheduler_procs)
        # 第 3 段：[略过] DP > 1 时启动控制器，阶段 11 再看。
        # 此时主进程只等控制器这一根管道，由控制器去等它手下的调度器。
        if use_dp_controller:
            # 给控制器单独配一根单向管道。
            # Launch the data parallel controller
            reader, writer = mp.Pipe(duplex=False)
            # 从此只等控制器，它会等齐所有调度器后再汇报。
            scheduler_pipe_readers = [reader]
            # 创建控制器进程。
            proc = mp.Process(
                # 控制器的入口函数。
                target=run_data_parallel_controller_process,
                # 用关键字参数传递，避免顺序弄错。
                kwargs=dict(
                    # 启动参数。
                    server_args=server_args,
                    # 通信地址。
                    port_args=port_args,
                    # 控制器用它汇报就绪。
                    pipe_writer=writer,
                    # 控制器要用它去启动各调度器。
                    run_scheduler_process_func=run_scheduler_process_func,
                    # 已经提前启动好的调度器；空字典时传 None。
                    prelaunched_schedulers=prelaunched_schedulers or None,
                ),
            )
            try:
                # 启动控制器。
                proc.start()
            finally:
                # 不管成功与否，主进程都不再需要这些管道，逐个关掉。
                for _, init_pipe in prelaunched_schedulers.values():
                    # 控制器进程手里还有自己的一份，不受影响。
                    init_pipe.close()
            # 把控制器放到最前面。
            scheduler_procs.insert(0, proc)

        # 收集进程号，关闭引擎时按它来清理。
        all_child_pids = [proc.pid for proc in scheduler_procs]
        # 先放空列表，等 wait_for_ready 执行后才会填上内容。
        # [坑] 外面拿到的是同一个列表对象，所以填充后外面也能看到。
        scheduler_infos = []

        # 第 4 段：准备好"等待"用的函数，交给调用者择机执行。
        # [坑] 这里只是定义，没有执行。调用者会先去启动 detokenizer、初始化分词器，
        #      最后才来等。加载模型最慢，这样其他准备工作就和它同时进行了。
        def wait_for_ready():
            # 逐根管道等待，全部就绪才返回。
            infos = _wait_for_scheduler_ready(scheduler_pipe_readers, scheduler_procs)
            # [略过] KV 事件的来源信息，要把各调度器的合并到第一份里。
            if any("kv_event_sources" in info for info in infos):
                # 按 dp_rank 排好序，放进第一份。
                # Both gRPC entrypoints consume the first scheduler info. Keep
                # the sources from every local scheduler, not just the first.
                infos[0]["kv_event_sources"] = sorted(
                    (
                        # 取出每一条来源，
                        source
                        # 遍历每个调度器的信息，
                        for info in infos
                        # 没有这一项就当作空列表。
                        for source in info.get("kv_event_sources", [])
                    ),
                    # 按副本编号排序。
                    key=lambda source: source["dp_rank"],
                )
            # [略过] PP 时每段只知道自己的 L3 缓存布局，这里合并成完整的一份。
            # Each PP stage reports only its own L3 pools; give every info the merged layout.
            merge_scheduler_info_layouts(infos)
            # 填充外面那个列表。用 extend 而不是重新赋值，才能让外面看到。
            scheduler_infos.extend(infos)
            # 控制器自己启动的调度器，主进程还不知道它们的进程号。
            if use_dp_controller and not prelaunch_dp_schedulers:
                # 遍历汇报的信息，
                for info in infos:
                    # 里面带有进程号的话，
                    if SCHEDULER_PIDS_ARG in info:
                        # 就补进清理名单。
                        all_child_pids.extend(info[SCHEDULER_PIDS_ARG])

        # 等所有调度器退出。例如多机部署时，非 0 号机器没有 HTTP 服务，就靠它守着子进程。
        def block_until_scheduler_exits():
            # 默认不需要额外的看门狗。
            watchdog = None
            # [略过] 提前启动模式下的非 0 号机器：主流程不会建看门狗，这里自己建一个。
            if prelaunch_dp_schedulers and get_parallel().node_rank > 0:
                # 盯住所有调度器。
                watchdog = SubprocessWatchdog(scheduler_procs)
                # 开始监视。
                watchdog.start()
            try:
                # 逐个等待进程结束。正常服务期间会一直停在第一个。
                for proc in scheduler_procs:
                    # 阻塞，直到这个进程退出。
                    proc.join()
                    logger.error(
                        f"Scheduler or DataParallelController {proc.pid} "
                        f"terminated with {proc.exitcode}"
                    )
            finally:
                # 如果建过看门狗，
                if watchdog is not None:
                    # 就把它停掉。
                    watchdog.stop()

        # 返回两样东西：启动结果，以及进程列表。
        return (
            SchedulerInitResult(
                # 此刻还是空的，就绪后才有内容。
                scheduler_infos=scheduler_infos,
                # 所有子进程号。
                all_child_pids=all_child_pids,
                # 上面定义的等待函数，由调用者择机执行。
                wait_for_ready=wait_for_ready,
                # 上面定义的"等到退出"函数。
                block_until_scheduler_exits=block_until_scheduler_exits,
                # 本进程直接启动的调度器。
                scheduler_procs=local_scheduler_procs,
                # [略过] 带 Rust 监听端口的进程。
                rust_listener_procs=rust_listener_procs,
            ),
            # 完整的进程列表（可能含控制器），给看门狗用。
            scheduler_procs,
        )

    # [略过] 【干什么】Rust 服务模式下，子进程崩溃时先等它把现场保存完，再结束所有进程。
    @staticmethod
    def _wait_for_rust_crash_dumps_on_sigquit(
        server_args: ServerArgs,
        scheduler_init_result: SchedulerInitResult,
        subprocess_watchdog: SubprocessWatchdog,
    ) -> None:
        """With ``--crash-dump-folder`` set, give the schedulers that embed the
        Rust server time to write their crash dumps before a child's
        ``SIGQUIT`` kills the process tree (see ``CrashDumpGrace``), which
        the launch-phase handler then does as before."""
        # 保存现场的目录。
        folder = get_observability().crash_dump_folder
        # 三种情况不用做：没设目录、用户自己处理信号、当前不是主线程。
        if (
            not folder
            or resolving_view(server_args).custom_sigquit_handler is not None
            or threading.current_thread() is not threading.main_thread()
        ):
            # 直接返回。
            return
        # 记下原来的信号处理函数，保存完现场后还要调用它。
        previous = signal.getsignal(signal.SIGQUIT)
        # 原来的处理方式不是函数（例如是系统默认）。
        if not callable(previous):
            # 就用"结束整棵进程树"代替。
            previous = lambda signum, frame: kill_process_tree(os.getpid())  # noqa: E731
        # 创建一个负责"等一等"的对象。
        grace = CrashDumpGrace(
            folder,
            # Absent in DP-controller layouts, which then are not waited for.
            writer_pids=[
                info["rust_server_pid"]
                for info in scheduler_init_result.scheduler_infos
                if "rust_server_pid" in info
            ],
            previous=previous,
            before_wait=subprocess_watchdog.stop,
        )
        # 换成新的处理函数。只有主线程能注册信号，所以前面要检查线程。
        signal.signal(signal.SIGQUIT, grace.handle_sigquit)

    # 【干什么】启动反分词进程。默认只有 1 个，直接监听 detokenizer_ipc_name。
    # [略过] detokenizer_worker_num > 1 时启动多个，前面再放一个路由进程转发。
    @classmethod
    def _launch_detokenizer_subprocesses(
        cls,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_detokenizer_process_func: Callable,
    ) -> Tuple[List[mp.Process], List[str]]:
        """Launch detokenizer worker(s).

        - When ``detokenizer_worker_num == 1``: a single detokenizer process listens on
          ``port_args.detokenizer_ipc_name`` (the original behavior).
        - When ``detokenizer_worker_num > 1``: each detokenizer worker gets its own
          private IPC socket, and a ``MultiDetokenizerRouter`` process owns the
          original ``port_args.detokenizer_ipc_name`` and fans out to them.

        Returns (processes, names) for SubprocessWatchdog.
        """
        # 收集启动的进程。
        processes: List[mp.Process] = []
        # 每个进程的名字，看门狗报错时显示。
        names: List[str] = []

        # 默认情况：只启动一个。
        if get_serving().detokenizer_worker_num <= 1:
            # 创建进程对象。
            proc = mp.Process(
                # 入口函数，默认是 run_detokenizer_process。
                target=run_detokenizer_process_func,
                # 传入启动参数和通信地址。
                args=(server_args, port_args),
            )
            # 启动。
            proc.start()
            # 记下进程。
            processes.append(proc)
            # 记下名字。
            names.append("detokenizer")
            # 默认情况到此结束。
            return processes, names

        # [略过] 以下是多个反分词进程。先记住原来的地址，之后留给路由进程用。
        router_ipc_name = port_args.detokenizer_ipc_name
        # 每个反分词进程自己的地址。
        worker_ipc_names: List[str] = []
        try:
            # 逐个启动。
            for i in range(get_serving().detokenizer_worker_num):
                # 生成一个临时文件名，当作它专用的地址。
                worker_ipc = f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}"
                # 临时改掉地址，让即将启动的子进程监听自己的地址。
                port_args.detokenizer_ipc_name = worker_ipc
                # 创建进程对象。
                proc = mp.Process(
                    # 入口函数与单进程时相同。
                    target=run_detokenizer_process_func,
                    # 此时 port_args 里已经是它专用的地址。
                    args=(server_args, port_args),
                )
                # 启动。参数在这一刻就传给了子进程，之后再改地址不影响它。
                proc.start()
                # 记下进程。
                processes.append(proc)
                # 名字里带上编号。
                names.append(f"detokenizer_{i}")
                # 记下地址，路由进程要用。
                worker_ipc_names.append(worker_ipc)
        finally:
            # 不管成功与否，都把地址改回原样。
            port_args.detokenizer_ipc_name = router_ipc_name

        # 最后启动路由进程：收下调度器的输出，再分给各个反分词进程。
        router_proc = mp.Process(
            # 路由进程的入口。
            target=run_multi_detokenizer_router_process,
            # 告诉它有哪些反分词进程。
            args=(worker_ipc_names, server_args, port_args),
            # 是否统计指标。
            kwargs={"enable_metrics": get_observability().enable_metrics},
        )
        # 启动。
        router_proc.start()
        # 一起交给看门狗。
        processes.append(router_proc)
        # 它的名字。
        names.append("detokenizer_router")

        # 返回进程和名字。
        return processes, names

    # 【干什么】汇总启动各步骤花了多少时间，保存并打印。
    @staticmethod
    def _set_startup_time(
        set_startup_time: Callable[[Dict[str, Any]], None],
        scheduler_init_result: SchedulerInitResult,
        startup_tic: float,
    ) -> None:
        # 合并所有调度器汇报的时间。
        startup_time = build_engine_startup_time(
            (
                info.get("startup_time")
                for info in scheduler_init_result.scheduler_infos
            ),
            tokenizer_e2e=time.perf_counter() - startup_tic,
        )
        # 交给调用者传入的函数保存（通常是存到 TokenizerManager）。
        set_startup_time(startup_time)
        # CUDA graph 有多个阶段，拼成一行文字，方便打印。
        cuda_graph_timings = ", ".join(
            f"{phase}={duration:.2f}"
            for phase, duration in startup_time["cuda_graph"].items()
        )
        logger.info(
            "Engine startup timings (s): load_weight=%.2f, "
            "kv_cache_allocation=%.2f, scheduler_e2e=%.2f, "
            "cuda_graph={%s}, tokenizer_e2e=%.2f",
            startup_time["load_weight"],
            startup_time["kv_cache_allocation"],
            startup_time["scheduler_e2e"],
            cuda_graph_timings,
            startup_time["tokenizer_e2e"],
        )

    # 【干什么】第二台及以后的机器收到退出信号时怎么办：只打印提示，不退出。
    # [坑] 不能自己先退出：多卡要一起做通信，一张卡先走，其他卡会卡住。
    #      要等 rank 0 广播 ShutdownReq，大家在同一步退出。
    @classmethod
    def _handle_follower_sigterm(cls, signum, frame) -> None:
        # Non-zero ranks cannot drain on their own: rank 0 stops every TP rank
        # via the ShutdownReq broadcast, and the orchestrator's kill timeout is
        # the backstop. Subclasses may override this to ask rank 0 to drain.
        logger.warning(
            f"SIGTERM received on node_rank {get_parallel().node_rank}; "
            "waiting for the rank-0 ShutdownReq broadcast to stop "
            "the schedulers."
        )

    # 【干什么】整个引擎的启动总流程：定配置 → 分端口 → 启动各进程 → 等它们就绪。
    # 【何时被调用】Engine.__init__，或 HTTP 服务启动时。
    # 【副作用】发布本进程的全局配置；创建所有子进程。
    #
    # [图] 默认情况（单机、Python 服务）：
    #
    #   resolve config --> publish --> PortArgs.init_new
    #                                        |
    #                  +---------------------+
    #                  v
    #        start schedulers  ......... loading model .........+
    #                  |                                        |
    #        start detokenizer                                  |
    #                  |                                        |
    #        create TokenizerManager (in this process)          |
    #                  |                                        |
    #        wait_for_ready()  <------------- "ready" ----------+
    #                  |
    #        start watchdog --> return
    #
    # [对照 nano-vllm] 相当于 LLMEngine.__init__。
    #   区别：多了分词、反分词两个角色，各角色之间靠 ZMQ 通信，所以要先分好地址。
    @classmethod
    def _launch_subprocesses(
        cls,
        # 启动参数。
        server_args: ServerArgs,
        # 怎样创建分词管理器，可替换。
        init_tokenizer_manager_func: Callable,
        # 调度器子进程执行什么，可替换。
        run_scheduler_process_func: Callable,
        # 反分词子进程执行什么，可替换。
        run_detokenizer_process_func: Callable,
        # 通信地址，一般不传，由这里自动分配。
        port_args: Optional[PortArgs] = None,
        # [略过] 只有 Ray 部署才用。
        placement_group=None,
    ) -> Tuple[
        TokenizerManager,
        TemplateManager,
        PortArgs,
        SchedulerInitResult,
        Optional[SubprocessWatchdog],
    ]:
        """Launch the TokenizerManager in the main process, the Scheduler in a subprocess, and the DetokenizerManager in another subprocess.

        Returns:
            Tuple of (tokenizer_manager, template_manager, port_args, scheduler_init_result, subprocess_watchdog, weight_cache_daemon_procs).
        """
        # 记下开始时间，最后用来算启动总耗时。
        startup_tic = time.perf_counter()

        # 第 1 段：把配置定下来。
        # server_args 里是用户的原始输入，很多项是 None；resolve_once 会按显卡、模型等
        # 情况补上默认值。
        # 设置日志格式和级别。
        # Configure global environment
        configure_logger(server_args)
        # 补全参数。例如没指定显存比例时，按显卡大小算一个。只会执行一次。
        server_args.resolve_once()

        # 设置环境变量等全局选项，要在子进程启动前设好，子进程才能继承。
        _set_envs_and_config(server_args)

        # 确保插件已经加载，加载过就直接返回。
        # Defensive: ensure plugins loaded (may already be loaded by
        # Engine.__init__ or CLI entry).
        load_plugins()

        # 检查参数是否合理、有没有冲突。
        # [坑] 必须在 publish 之前，因为它还可能修改参数，发布后就不许改了。
        # Not read-only: the LoRA checks normalize adapter paths through late
        # resolution, which a published config refuses. Hence before publish --
        # and before the parser detection below, which consumes the "auto"
        # sentinel: a record rejected here has to stay retryable.
        server_args.check_server_args()

        # 把值为 auto 的解析器配置，换成从模型模板猜出的具体名字。
        # Architecture defaults and template auto-detection must run before
        # publication; plugins may register parsers used by either path.
        resolve_auto_parsers(server_args)

        # [状态] publish 之后，本进程里都能用 get_schedule()、get_parallel() 等读配置。
        #        子进程有自己的内存，看不到这里的结果，所以启动后要各自再 publish 一次。
        # 先备份当前的全局配置，下面启动失败时可以还原。
        # This publish replaces whatever was published before it, so the
        # rollback below restores that rather than clearing the process: a
        # caller that catches the launch error still has the context it had.
        context_before_publish = snapshot_context()
        # 发布配置。本进程的角色是 tokenizer。
        publish(server_args, role="tokenizer")

        # 第 2 段：分配通信地址。
        # Nothing below has spawned yet, so a failure here leaves a record the
        # caller can hand back -- but only once the publication goes with it:
        # the validation stage writes through late resolution, which refuses a
        # record that is already published.
        try:
            # [略过] 只在 Rust 服务模式下检查预热选项。
            _check_rust_server_warmups()
            # 调用者没给地址，就自己分配。
            # Allocate ports for inter-process communications
            if port_args is None:
                # 给每条通信链路起一个地址。默认是本机的 ipc:// 文件，不占网络端口；
                # 开启 DP attention 时才用 TCP。
                # 这些地址随参数传给子进程，大家才知道该往哪里连。
                port_args = PortArgs.init_new(server_args)
            logger.info(f"server_args={_server_args_for_logging(server_args)}")

            # [略过] 从别的实例直接拉取权重时才用。
            # 默认不启动这个服务。
            # Start the engine info bootstrap server if per-rank info is needed.
            engine_info_bootstrap_server = None
            # 两个条件都满足才启动：
            if (
                # 开启了"让别的实例从我这里拉权重"，
                get_model().remote_instance_weight_loader_start_seed_via_transfer_engine
                # 并且是 0 号机器。
                and get_parallel().node_rank == 0
            ):
                # 用户指定的端口。
                bootstrap_port = get_model().engine_info_bootstrap_port
                # 端口被占用就直接报错，不要等到后面才失败。
                if not is_port_available(bootstrap_port):
                    # 提示每个实例要用不同的端口。
                    raise RuntimeError(
                        f"engine_info_bootstrap_port {bootstrap_port} is already in use. "
                        f"When running multiple instances on the same node, each instance must use a "
                        f"different --engine-info-bootstrap-port."
                    )
                # 启动服务。
                engine_info_bootstrap_server = EngineInfoBootstrapServer(
                    # 监听的地址和端口。
                    host=get_serving().host, port=bootstrap_port
                )

            # [略过] 权重缓存守护进程，默认不开。
            # 默认为空。
            # Launch daemons (daemon mode only). The handles travel back to the
            # Engine that spawned them; shutdown() reaps from there.
            weight_cache_daemon_procs: List = []
            # 用户选择了 daemon 模式才启动。
            if get_model().weight_cache_mode == "daemon":
                # 启动守护进程，返回它们的句柄。
                weight_cache_daemon_procs = cls._launch_weight_cache_daemons(
                    server_args
                )
        # 上面任何一步失败，包括用户按 Ctrl+C。
        except BaseException:
            # 还原之前的配置。
            restore_context(context_before_publish)
            # 再把异常抛出去，让调用者知道失败了。
            raise

        # 第 3 段：启动调度器。这一步很快返回，模型在子进程里慢慢加载。
        # 只有真的传了 placement_group 才加上它，兼容旧的子类写法。
        # Launch scheduler processes
        # Passed only when there is one: this hook is an override point, and a
        # subclass written against the three-argument signature must keep working.
        launch_kwargs = (
            {"placement_group": placement_group} if placement_group is not None else {}
        )
        # 启动所有调度器进程，立刻返回。
        scheduler_init_result, scheduler_procs = cls._launch_scheduler_processes(
            # 传入参数、地址和入口函数。
            server_args, port_args, run_scheduler_process_func, **launch_kwargs
        )
        # 把这个服务挂到结果上，关闭引擎时一起关。
        scheduler_init_result.engine_info_bootstrap_server = (
            engine_info_bootstrap_server
        )

        # [略过] 弹性专家并行的备份功能。
        # 两个条件都满足才需要：
        if (
            # 开启了专家备份，
            get_exec().moe.enable_elastic_expert_backup
            # 并且开启了弹性专家并行。
            and get_exec().moe.elastic_ep_backend is not None
        ):
            # 启动备份管理器。
            run_expert_backup_manager(server_args, port_args)

        # [略过] 多机部署时，非 0 号机器走这里：只跑调度器，不跑分词和 HTTP 服务。
        # node_rank 是机器编号，单机时为 0，不会进来。
        if get_parallel().node_rank >= 1:
            # 这里就等模型加载完，因为没有别的事可做。
            # Non-zero-rank nodes do not run tokenizer processes.
            scheduler_init_result.wait_for_ready()

            try:
                # 可选：启动一个只提供服务信息的 gRPC 端口。
                scheduler_init_result.grpc_server = start_follower_grpc_server(
                    # 内容来自第一个调度器汇报的信息。
                    server_args, scheduler_init_result.scheduler_infos[0]
                )
            # 启动失败就要清理，否则 GPU 会被一直占着。
            except BaseException:
                # 逐个处理调度器进程。
                # Engine.__init__ has not received these handles yet. Do not
                # leave GPU workers behind if binding the metadata port fails.
                for proc in scheduler_procs or []:
                    # 连同它的子进程一起杀掉。
                    kill_process_tree(proc.pid, wait_timeout=60)
                # 权重缓存进程也关掉。
                cls._terminate_weight_cache_daemons(weight_cache_daemon_procs)
                # 继续抛出异常。
                raise

            # 环境变量设成不阻塞时，马上返回，让用户自己的程序继续运行。
            if not envs.SGLANG_BLOCK_NONZERO_RANK_CHILDREN.get():
                # 没有分词管理器、模板管理器和看门狗，对应位置都是 None。
                # When using `Engine` as a Python API, we don't want to block here.
                return (
                    # 分词管理器：无。
                    None,
                    # 模板管理器：无。
                    None,
                    # 通信地址。
                    port_args,
                    # 调度器启动结果。
                    scheduler_init_result,
                    # 看门狗：无。
                    None,
                    # 权重缓存进程。
                    weight_cache_daemon_procs,
                )

            # 接管 SIGTERM 信号，需要两个条件：
            # With a local Rust listener, `_block_until_follower_schedulers_exit`
            # relays SIGTERM to it instead. Install before the health server
            # starts, so a ready follower always handles SIGTERM.
            if (
                # 当前是主线程（Python 只允许主线程设置信号处理），
                threading.current_thread() is threading.main_thread()
                # 并且没有 Rust 监听进程（有的话由它处理）。
                and not scheduler_init_result.rust_listener_procs
            ):
                # 收到 SIGTERM 时先不退出，等 0 号机器通知再一起停。
                signal.signal(signal.SIGTERM, cls._handle_follower_sigterm)

            # 判断健康检查端口是否已被 Rust 服务占用。
            # A node-local Rust listener owns the health endpoints when present.
            rust_server_owns_base_port = (
                # 开启了 Rust 服务，并且本机确实有它的监听进程。
                envs.SGLANG_RUST_SERVER.get() and node_hosts_rust_server()
            )
            try:
                # 没被占用，就自己开一个简单的健康检查服务。
                if not rust_server_owns_base_port:
                    # 它只回答"我还活着"，不处理生成请求。
                    launch_dummy_health_check_server(
                        # 监听地址。
                        get_serving().host,
                        # 监听端口。
                        get_serving().port,
                        # 是否附带指标。
                        get_observability().enable_metrics,
                    )
                # 停在这里，直到调度器退出。
                _block_until_follower_schedulers_exit(
                    # 启动结果，里面有等待函数。
                    scheduler_init_result,
                    # 要等待的进程。
                    scheduler_procs,
                    # 实例编号，用来区分同一台机器上的多个引擎。
                    port_args.instance_id,
                    # 由谁提供健康检查。
                    rust_server_owns_base_port,
                )
            finally:
                # 退出前关掉 gRPC 服务。
                scheduler_init_result.stop_grpc_server()
            # 返回值的含义与上面相同。
            return (
                # 分词管理器：无。
                None,
                # 模板管理器：无。
                None,
                # 通信地址。
                port_args,
                # 调度器启动结果。
                scheduler_init_result,
                # 看门狗：无。
                None,
                # 权重缓存进程。
                weight_cache_daemon_procs,
            )

        # [略过] 用 Rust 实现的服务入口，默认不开，直接往下看。
        # 默认为 False，不会进来。
        # The embedded Rust server (started inside the rank-0 scheduler) owns
        # the API server, tokenization, and detokenization. In that mode we do
        # not start the Python detokenizer subprocess(es) or tokenizer manager.
        # Do not use RayEngine with the Rust server, as it is not supported.
        if envs.SGLANG_RUST_SERVER.get():
            # 启动 PD 分离用的 KV 引导服务。
            # In place of the tokenizer manager, which starts the KV bootstrap
            # server in Python mode.
            scheduler_init_result.kv_bootstrap_server = (
                # 不是 PD 分离就什么也不启动。
                start_disagg_service_for_rust_server()
            )
            # 等模型加载完。
            scheduler_init_result.wait_for_ready()
            # 记录启动耗时。
            cls._set_startup_time(
                # 写到哪里、从哪里取、从什么时候开始算。
                _rust_server_startup_time_sink(), scheduler_init_result, startup_tic
            )
            # 要监视的进程。
            # Set up subprocess liveness watchdog to detect crashes
            processes = list(scheduler_procs or [])
            # 对应的名字。
            names = [f"scheduler_{i}" for i in range(len(processes))]
            # 创建看门狗。
            subprocess_watchdog = SubprocessWatchdog(
                # 进程和名字一一对应。
                processes=processes, process_names=names
            )
            # 开始监视。
            subprocess_watchdog.start()
            # 收到崩溃信号时，先等 Rust 服务把现场数据写完再退出。
            cls._wait_for_rust_crash_dumps_on_sigquit(
                # 需要用到的三个对象。
                server_args, scheduler_init_result, subprocess_watchdog
            )

            # 这种模式没有 Python 的分词和模板管理器。
            return (
                # 分词管理器：无。
                None,
                # 模板管理器：无。
                None,
                # 通信地址。
                port_args,
                # 调度器启动结果。
                scheduler_init_result,
                # 看门狗。
                subprocess_watchdog,
                # 权重缓存进程：无。
                None,
            )

        # 第 4 段：趁模型还在加载，启动反分词进程。
        # 启动后立刻返回，得到进程和名字。
        # Launch detokenizer process(es) — optionally fronted by a router when
        # detokenizer_worker_num > 1.
        detoken_procs, detoken_names = cls._launch_detokenizer_subprocesses(
            # 启动参数。
            server_args=server_args,
            # 通信地址。
            port_args=port_args,
            # 子进程执行的函数。
            run_detokenizer_process_func=run_detokenizer_process_func,
        )
        # 把它们的进程号也加进清理名单。
        for p in detoken_procs:
            # 关闭引擎时会按这个名单逐个清理。
            scheduler_init_result.all_child_pids.append(p.pid)

        # 第 5 段：TokenizerManager 不是新进程，它就在当前进程里。
        # [略过] tokenizer_worker_num > 1 时有多个分词进程，这里只放一个路由器。
        # 默认只有一个分词进程。
        # Init tokenizer manager first, as the bootstrap server is initialized here
        if get_serving().tokenizer_worker_num == 1:
            # 直接在本进程里创建，默认调用 init_tokenizer_manager。
            tokenizer_manager, template_manager = init_tokenizer_manager_func(
                # 传入参数和地址。
                server_args, port_args
            )
        else:
            # 多个分词进程时，本进程只当转发器。
            # Launch multi-tokenizer router
            tokenizer_manager = MultiTokenizerRouter(server_args, port_args)
            # 模板由各个分词进程自己加载。
            template_manager = None

        # 第 6 段：真正等模型加载完。任何一个调度器启动失败，这里都会抛异常。
        # 标记是否全部成功，finally 里要用。
        startup_complete = False
        try:
            # 在这里等到所有调度器都就绪。
            # Wait for the model to finish loading
            scheduler_init_result.wait_for_ready()

            # 记录启动耗时。
            cls._set_startup_time(
                # 从函数开头的 startup_tic 算起。
                tokenizer_manager.set_startup_time, scheduler_init_result, startup_tic
            )

            # 最大输入长度要等 KV 池建好才知道，所以由调度器汇报回来。
            # 主进程只在多模态等少数路径用它；普通文本请求是否过长，由调度器用它来检查。
            # 从第一个调度器的信息里取出最大输入长度。
            # Get back some info from scheduler to tokenizer_manager
            tokenizer_manager.max_req_input_len = scheduler_init_result.scheduler_infos[
                0
            ]["max_req_input_len"]

            # 第 7 段：启动看门狗，盯着各个子进程。
            # 没有它，子进程崩溃后主进程会一直傻等结果。
            # 调度器进程列表。Ray 部署时是 None，用 or [] 避免报错。
            # Set up subprocess liveness watchdog to detect crashes
            # Note: RayEngine returns scheduler_procs=None as it uses Ray actors instead of mp.Process
            processes = list(scheduler_procs or [])
            # 起名：scheduler_0、scheduler_1……
            names = [f"scheduler_{i}" for i in range(len(processes))]
            # 再加上反分词进程。
            processes.extend(detoken_procs)
            # 以及它们的名字。
            names.extend(detoken_names)
            # 创建看门狗。
            subprocess_watchdog = SubprocessWatchdog(
                # 进程和名字一一对应。
                processes=processes, process_names=names
            )
            # 开始监视。
            subprocess_watchdog.start()
            # 走到这里才算真正启动成功。
            startup_complete = True
        finally:
            # 没成功，并且分词管理器已经建好了，
            if not startup_complete and isinstance(tokenizer_manager, TokenizerManager):
                # 就释放它占用的显存传输资源（多模态用）。
                tokenizer_manager.cuda_vmm_feature_transport.shutdown()

        # 启动完成，把所有对象交给 Engine.__init__。
        return (
            # 分词管理器。
            tokenizer_manager,
            # 模板管理器。
            template_manager,
            # 通信地址。
            port_args,
            # 调度器启动结果。
            scheduler_init_result,
            # 看门狗。
            subprocess_watchdog,
            # 权重缓存进程，默认是空列表。
            weight_cache_daemon_procs,
        )

    # 【干什么】在当前进程里建一个 TokenizerManager，连到已有的引擎上。
    # 【何时被调用】开了多个 tokenizer 进程（tokenizer_worker_num > 1）时。
    @staticmethod
    def _init_tokenizer_worker(
        server_args: ServerArgs, port_args: PortArgs, scheduler_info: Dict[str, Any]
    ) -> Tuple[TokenizerManager, TemplateManager]:
        # 先保证有事件循环，下面建立异步 socket 时要用。
        # TokenizerManager.__init__ registers with the router over a zmq.asyncio
        # socket, which needs the loop the Engine will later run to be current.
        Engine._ensure_event_loop()
        # 复制一份地址配置，下面要改它，不能影响别人。
        port_args = copy.copy(port_args)
        # 每个 worker 要有自己的接收地址，不然会收到别人的结果。
        # 用临时文件名做地址，保证不重复。
        port_args.tokenizer_ipc_name = (
            f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}"
        )
        # 创建 TokenizerManager 和模板管理器。
        tokenizer_manager, template_manager = init_tokenizer_manager(
            server_args,
            port_args,
            TokenizerManagerClass=get_tokenizer_worker_class(server_args),
        )
        # 调度器告诉我们的输入长度上限。
        tokenizer_manager.max_req_input_len = scheduler_info["max_req_input_len"]
        # 启动耗时也记下来。
        tokenizer_manager.set_startup_time(scheduler_info["startup_time"])
        # 两个对象一起返回。
        return tokenizer_manager, template_manager

    # 【干什么】拿到一个可用的事件循环，没有就新建。
    @staticmethod
    def _ensure_event_loop() -> asyncio.AbstractEventLoop:
        try:
            # 情况 1：当前正在事件循环里运行，直接用它。
            return asyncio.get_running_loop()
        # 当前没有正在运行的循环。
        except RuntimeError:
            # 继续往下试。
            pass
        try:
            # 情况 2：这个线程已经有一个循环，只是没在运行。
            return asyncio.get_event_loop_policy().get_event_loop()
        # 一个都没有（例如在子线程里）。
        except RuntimeError:
            # 情况 3：新建一个。
            loop = asyncio.new_event_loop()
            # 设为当前线程的默认循环，这样以后的代码也能拿到它。
            asyncio.set_event_loop(loop)
            # 返回新建的循环。
            return loop

    # 【干什么】从另一个进程"加入"一个已经启动的引擎。
    # 【何时被调用】想用多个进程分担分词、收发等 CPU 工作时。
    # [图] 父进程 Engine ──启动──▶ 调度器（占 GPU）
    #                                  ▲
    #      子进程 attach ───ZMQ────────┘   只有 TokenizerManager，不占 GPU
    @classmethod
    def attach_tokenizer_worker(cls, parent_pid: Optional[int] = None) -> Engine:
        """Join an Engine launched with ``tokenizer_worker_num > 1`` from another
        process on the same host.

        The returned Engine has no subprocesses of its own: it holds a
        tokenizer worker registered with the parent's ``MultiTokenizerRouter``, so
        ``generate``/``async_generate`` run on this process while prefill and decode
        stay on the parent's schedulers. Use it to spread the per-request Python
        work of one engine over several processes (what ``sglang serve`` does with
        uvicorn workers). ``parent_pid`` defaults to the multiprocessing parent, so
        children spawned by the parent can omit it. Weight updates and other RPCs
        must go through the parent Engine.
        """
        # 父进程的进程号：没传就自动取。
        parent_pid = get_main_process_id() if parent_pid is None else parent_pid
        # 父进程把启动参数放在共享内存里，按约定的名字去读。
        port_args, server_args, scheduler_info = read_from_shared_memory(
            f"multi_tokenizer_args_{parent_pid}"
        )
        # 在本进程发布配置，之后 get_xxx() 才能用。
        publish(server_args, role="tokenizer")
        # 创建对象，但跳过 __init__。因为 __init__ 会去启动调度器进程。
        self = cls.__new__(cls)
        # 标记：我是加入的，不是启动者。关闭时要靠它区分。
        self._attached = True
        # 下面手动补上 __init__ 本来会设置的字段。
        self.server_args = server_args
        # 各进程的通信地址。
        self.port_args = port_args
        # 用一个简单对象代替启动结果：有调度器信息，但没有子进程。
        self._scheduler_init_result = types.SimpleNamespace(
            scheduler_infos=[scheduler_info], all_child_pids=[]
        )
        # 没有权重缓存进程。
        self._weight_cache_daemon_procs = []
        # 没有 RPC 连接，所以保存模型这类命令要在父进程里做。
        self.send_to_rpc = None
        # 创建本进程自己的 TokenizerManager。
        self.tokenizer_manager, self.template_manager = self._init_tokenizer_worker(
            server_args, port_args, scheduler_info
        )
        # 本进程的事件循环。
        self.loop = self._ensure_event_loop()
        # 返回可以直接使用的引擎。
        return self

    # 【干什么】关闭引擎，释放显存。会一直等到子进程真正退出。
    # 【何时被调用】用户主动调用、with 语句结束，或程序退出时。
    # 顺序：共享内存 → 监视线程 → RPC 连接 → 权重缓存进程 → 所有子进程
    def shutdown(self):
        """Shutdown the engine; block until the scheduler subprocess releases
        its GPU context so the caller can immediately reallocate on the same
        device."""
        # 我是加入别人引擎的：不能关别人的进程，只清理自己的东西。
        if self._attached:
            # 确认是普通的 TokenizerManager（多进程模式下可能是别的类型）。
            if isinstance(self.tokenizer_manager, TokenizerManager):
                # 多模态处理器，不一定有。
                mm_processor = getattr(self.tokenizer_manager, "mm_processor", None)
                # 有才需要关。
                if mm_processor is not None:
                    # 关闭它的工作进程或线程。
                    mm_processor.shutdown()
                # 关闭跨进程传图片特征的通道。
                self.tokenizer_manager.cuda_vmm_feature_transport.shutdown()
            # 其余的归父进程管，到此为止。
            return
        # 给其他 tokenizer 进程看的共享内存。
        # 用 getattr 是因为启动中途失败时可能还没有这个字段。
        shm = getattr(self, "_multi_tokenizer_shm", None)
        # 有才需要删。
        if shm is not None:
            try:
                # 删除共享内存，否则程序退出后它还会留在系统里。
                shm.unlink()
            # 已经被删过了。
            except FileNotFoundError:
                # 不算错误，忽略。
                pass
            # 清空引用，重复关闭也不会出错。
            self._multi_tokenizer_shm = None
        try:
            # 启动结果，同样可能不存在。
            scheduler_init_result = getattr(self, "_scheduler_init_result", None)
            # 有才处理。
            if scheduler_init_result is not None:
                # 关闭 gRPC 服务。
                scheduler_init_result.stop_grpc_server()
            # 有监视子进程的线程。
            if (
                self.tokenizer_manager is not None
                and self.tokenizer_manager._subprocess_watchdog is not None
            ):
                # 先停掉它。否则下面结束子进程时，它会误以为子进程崩溃。
                self.tokenizer_manager._subprocess_watchdog.stop()

            # 发送 RPC 命令的 socket。
            send_to_rpc = getattr(self, "send_to_rpc", None)
            # 有才需要关。
            if send_to_rpc is not None:
                # linger=0：没发完的消息直接丢掉，不等。
                send_to_rpc.close(linger=0)
                # 清空引用。
                self.send_to_rpc = None

            # 权重缓存进程。
            # Gracefully stop weight cache daemons *before* the blanket
            # kill_process_tree below, so their SIGTERM handlers can unlink the
            # .sock/.ready files instead of being SIGKILLed and leaving stale state.
            daemon_procs = getattr(self, "_weight_cache_daemon_procs", None)
            # 有才需要停。
            if daemon_procs:
                # 单独先停它们，给它们时间删掉自己的文件。
                self._terminate_weight_cache_daemons(daemon_procs)
                # 清空列表。
                self._weight_cache_daemon_procs = []

            # 结束所有子进程，但不结束自己；最多等 60 秒。
            # 等它们退出后，显存才真正释放，调用者可以马上再用这些卡。
            kill_process_tree(os.getpid(), include_parent=False, wait_timeout=60)
        finally:
            # 不管上面有没有出错，都要清理本进程里的东西。
            if isinstance(self.tokenizer_manager, TokenizerManager):
                # 取出多模态处理器。
                mm_processor = getattr(self.tokenizer_manager, "mm_processor", None)
                # 有才需要关。
                if mm_processor is not None:
                    # 关闭它。
                    mm_processor.shutdown()
                # 关闭传图片特征的通道。
                self.tokenizer_manager.cuda_vmm_feature_transport.shutdown()

    # 【干什么】支持 with sgl.Engine(...) as llm: 的写法。
    def __enter__(self):
        # as 后面的变量就是引擎自己。
        return self

    # 【干什么】with 语句结束时自动关闭引擎。
    def __exit__(self, exc_type, exc_value, traceback):
        # 关闭。
        self.shutdown()
        # 返回 False：with 里面发生的异常照常抛出，不隐藏。
        return False

    # 【干什么】清空前缀缓存。
    # 下面这些控制方法都是同一个套路：打包请求 → 发给调度器 → 等回复。
    # self.loop.run_until_complete(...) 的作用是：在同步函数里运行一个协程，
    # 一直等到它结束。
    def flush_cache(self):
        # 交给 TokenizerManager 去发。
        return self.loop.run_until_complete(self.tokenizer_manager.flush_cache())

    # 【干什么】打开一个多轮对话的会话，返回会话编号。
    # 同一个会话的后续请求可以接着前面的内容，不用重发历史。
    def open_session(
        self,
        # 会话最多能存多长的文本。
        capacity_of_str_len: int,
        # 会话编号，不给就自动生成。
        session_id: Optional[str] = None,
        # 是否只允许在末尾追加，这样开销更小。
        streaming: bool = False,
        # 多少秒没有新请求就自动关闭。
        timeout: Optional[float] = None,
    ) -> str:
        """Open a session for multi-turn conversation with shared context.

        Args:
            capacity_of_str_len: Maximum string length capacity for the session.
            session_id: Optional session ID. If not provided, a UUID will be generated.
            streaming: Use low-overhead path for realtime streaming (append-only mode).
            timeout: If set, the session is automatically closed after being inactive
                for this many seconds. Inactivity is measured from session open or the
                most recent request submission.

        Returns:
            The session ID (either the provided one or a newly generated UUID).
        """
        # 打包成请求。
        obj = OpenSessionReqInput(
            capacity_of_str_len=capacity_of_str_len,
            session_id=session_id,
            streaming=streaming,
            timeout=timeout,
        )
        # 发送并等待，返回会话编号。
        return self.loop.run_until_complete(
            self.tokenizer_manager.open_session(obj, None)
        )

    # 【干什么】关闭会话，释放它占用的资源。
    def close_session(self, session_id: str) -> None:
        """Close a session and release its resources.

        Args:
            session_id: The session ID to close.
        """
        # 打包成请求。
        obj = CloseSessionReqInput(session_id=session_id)
        # 发送。
        self.loop.run_until_complete(self.tokenizer_manager.close_session(obj, None))

    # 【干什么】开始性能分析（记录每个算子花了多少时间）。
    def start_profile(self, **kwargs):
        # 开始和停止共用一种请求，用 req_type 区分。
        req = ProfileReq(req_type=ProfileReqType.START_PROFILE, **kwargs)
        # 发送并等待。
        self.loop.run_until_complete(self.tokenizer_manager.start_profile(req))

    # 【干什么】停止性能分析，把结果写到文件。
    def stop_profile(self):
        # 发送并等待。
        self.loop.run_until_complete(self.tokenizer_manager.stop_profile())

    # [略过] 【干什么】开始记录 MoE 模型里每个专家被选中的次数。
    def start_expert_distribution_record(self):
        # 发送并等待。
        self.loop.run_until_complete(
            self.tokenizer_manager.start_expert_distribution_record()
        )

    # [略过] 【干什么】停止记录。
    def stop_expert_distribution_record(self):
        # 发送并等待。
        self.loop.run_until_complete(
            self.tokenizer_manager.stop_expert_distribution_record()
        )

    # [略过] 【干什么】把记录写到文件。
    def dump_expert_distribution_record(self):
        # 发送并等待。
        self.loop.run_until_complete(
            self.tokenizer_manager.dump_expert_distribution_record()
        )

    # 【干什么】返回引擎的完整状态：启动参数 + 调度器信息 + 运行状态。
    def get_server_info(self):
        # 先向调度器询问当前的内部状态。
        internal_states = self.loop.run_until_complete(
            self.tokenizer_manager.get_internal_state()
        )
        # 转换成普通的字典和列表，方便变成 JSON。
        return msgspec_to_builtins(
            redact_watermark_secrets(
                # 把几个来源的信息合成一个字典。** 表示把里面的内容摊开放进来。
                {
                    **redact_server_args_secrets(
                        self.tokenizer_manager.server_args.resolved_dict()
                    ),
                    "launch_command": self.tokenizer_manager.server_args.launch_command,
                    **self._scheduler_init_result.scheduler_infos[0],
                    "startup_time": self.tokenizer_manager.startup_time,
                    "internal_states": internal_states,
                    "version": __version__,
                }
            )
        )

    # 【干什么】返回正在服务的模型信息。和 get_server_info 不同，它反映启动之后的改动。
    def get_model_info(self):
        """What this engine is serving right now.

        `get_server_info` answers with the record: the launch configuration,
        parsers included -- `auto` resolves into the record before the config
        is published. This surface adds what the control plane changed after
        publication: the model a weight update swapped in, its load format, an
        operator-set weight version. The HTTP and gRPC model-info endpoints
        answer with the same fields.
        """
        # 起个短名字。
        tm = self.tokenizer_manager
        # config_value 读的是"现在生效的值"，包括启动后更新过的。
        return {
            "model_path": tm.model_path,
            "served_model_name": tm.served_model_name,
            "is_generation": tm.is_generation,
            "weight_version": tm.config_value("weight_version"),
            "load_format": tm.config_value("load_format"),
            "reasoning_parser": tm.config_value("reasoning_parser"),
            "tool_call_parser": tm.config_value("tool_call_parser"),
            "disaggregation_mode": tm.config_value("disaggregation_mode"),
        }

    # 【干什么】建立一个通信组，用来从训练进程接收新权重。
    # 下面一组方法都用于强化学习：训练更新了权重，推理引擎不重启就换上新的。
    # [例] 典型顺序：init_weights_update_group → update_weights_from_distributed
    #      （每次训练后调用）→ destroy_weights_update_group
    def init_weights_update_group(
        self,
        # 训练侧主节点的地址。
        master_address: str,
        # 训练侧主节点的端口。
        master_port: int,
        # 推理侧的卡在通信组里从第几号开始排。
        rank_offset: int,
        # 通信组里总共有多少张卡（训练 + 推理）。
        world_size: int,
        # 通信组的名字，以后靠它找到这个组。
        group_name: str,
        # 通信方式，NVIDIA 卡用 nccl。
        backend: str = "nccl",
    ):
        """Initialize parameter update group."""
        # 打包成请求。
        obj = InitWeightsUpdateGroupReqInput(
            master_address=master_address,
            master_port=master_port,
            rank_offset=rank_offset,
            world_size=world_size,
            group_name=group_name,
            backend=backend,
        )
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.init_weights_update_group(obj, None)
        )

    # 【干什么】销毁上面建立的通信组。
    def destroy_weights_update_group(
        self,
        # 要销毁哪个组。
        group_name: str,
    ):
        """Destroy parameter update group."""
        # 打包成请求。
        obj = DestroyWeightsUpdateGroupReqInput(
            group_name=group_name,
        )
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.destroy_weights_update_group(obj, None)
        )

    # 【干什么】开始一次权重更新。有些量化权重加载后会改变存放格式，
    # 要先还原才能写入新的。
    def begin_weight_update(self, selector: str = "all"):
        """Open a weight-update session; close it with end_weight_update()."""
        # selector 选择更新主模型、草稿模型还是都更新。
        obj = BeginWeightUpdateReqInput(selector=selector)
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.begin_weight_update(obj, None)
        )

    # 【干什么】结束这次权重更新，把权重重新整理成计算需要的格式。
    def end_weight_update(self):
        """Close the session and finalize quantized weights into kernel layout."""
        # 不需要参数。
        obj = EndWeightUpdateReqInput()
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.end_weight_update(obj, None)
        )

    # 【干什么】通过通信组接收新权重（训练和推理在不同的卡上时用）。
    def update_weights_from_distributed(
        self,
        # 要更新的参数名。
        names: list[str],
        # 每个参数的数据类型。
        dtypes: list[Union[str, torch.dtype]],
        # 每个参数的形状。接收前要先按形状准备好空间。
        shapes: list[list[int]],
        # 用哪个通信组。
        group_name: str = "weight_update_group",
        # 更新后是否清空前缀缓存。旧缓存是用旧权重算的，通常必须清。
        flush_cache: bool = True,
        # 权重的打包格式。
        load_format: Optional[str] = None,
    ):
        """Update weights from distributed source."""
        # 打包成请求。
        obj = UpdateWeightsFromDistributedReqInput(
            names=names,
            # 把类型转成名字。[例] torch.bfloat16 → "bfloat16"
            # msgpack IPC carries dtype names only.
            dtypes=[str(dtype).removeprefix("torch.") for dtype in dtypes],
            shapes=shapes,
            group_name=group_name,
            flush_cache=flush_cache,
            load_format=load_format,
        )
        # 发送并等待。真正的权重不走这里，而是在显卡之间直接传。
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_distributed(obj, None)
        )

    # 【干什么】直接传入张量来更新权重（训练和推理在同一台机器上时用）。
    def update_weights_from_tensor(
        self,
        # （参数名，张量）的列表，或者已经打包好的字节。
        named_tensors: Union[
            List[Tuple[str, torch.Tensor]],
            List[SerializedTensorPayload],
        ],
        # 权重的打包格式。
        load_format: Optional[str] = None,
        # 是否清空前缀缓存。分多次更新时，前几次可以传 False。
        flush_cache: bool = True,
    ):
        """Update weights from distributed source. If there are going to be more updates, set `flush_cache` to be false
        to avoid duplicated cache cleaning operation."""
        # 先为每张卡准备一份。
        serialized_named_tensors = self._serialize_tensors_per_rank(
            named_tensors, load_format
        )
        # 打包成请求。
        obj = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=serialized_named_tensors,
            load_format=load_format,
            flush_cache=flush_cache,
        )
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_tensor(obj, None)
        )

    # 【干什么】从磁盘加载新权重，不用重启引擎。
    def update_weights_from_disk(
        self,
        # 新权重所在的目录。
        model_path: str,
        # 文件格式。
        load_format: Optional[str] = None,
    ):
        """Update the weights from disk inplace without re-launching the engine.

        This method allows updating the model weights from disk without restarting
        the engine. It can be used to load a different model or update weights with
        new training.
        """
        # 打包成请求。
        obj = UpdateWeightFromDiskReqInput(
            model_path=model_path,
            load_format=load_format,
        )

        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_disk(obj, None)
        )

    # [略过] 【干什么】从 checkpoint-engine 接收新权重。
    def update_weights_from_ipc(
        self,
        # 每张卡对应的连接地址。
        zmq_handles: Dict[str, str],
        # 更新后是否清空前缀缓存。
        flush_cache: bool = True,
    ):
        """Update weights from IPC for checkpoint-engine integration."""
        # 打包成请求。
        obj = UpdateWeightsFromIPCReqInput(
            zmq_handles=zmq_handles,
            flush_cache=flush_cache,
        )
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_ipc(obj, None)
        )

    # 【干什么】按名字读取一个权重，常用来检查更新是否生效。
    # 只返回前 truncate_size 个数。
    def get_weights_by_name(self, name: str, truncate_size: int = 100):
        """Get weights by parameter name."""
        # 打包成请求。
        obj = GetWeightsByNameReqInput(name=name, truncate_size=truncate_size)
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.get_weights_by_name(obj, None)
        )

    # 【干什么】把张量转成字节，每张卡各一份。
    def _serialize_tensors_per_rank(
        self,
        # 要发送的张量。
        tensors,
        # 打包格式。
        load_format: Optional[str],
    ) -> List[bytes]:
        """One serialized payload per TP rank: each rank deserializes only its
        own copy, so producer-side CUDA-IPC refcounts drop cleanly after every
        load. flattened_bucket callers pass pre-serialized per-rank payloads."""
        # 调用者已经自己打包好了。
        if load_format == "flattened_bucket":
            # 只统一一下格式，不再打包。
            return normalize_serialized_named_tensor_payloads(
                cast(List[SerializedTensorPayload], tensors)
            )
        # 普通情况。
        else:
            # [坑] 看起来是把同样的内容重复打包，但不能只打包一次再复制：
            # 显存共享靠引用计数，每份只能被取用一次，取完才会正确释放。
            return [
                MultiprocessingSerializer.serialize(tensors)
                for _ in range(get_parallel().tp_size)
            ]

    # 【干什么】直接用张量加载一个 LoRA 适配器（不经过磁盘）。
    # LoRA：在原模型上加一小组权重，就能得到一个微调过的模型。
    def load_lora_adapter_from_tensors(
        self,
        # 给它起的名字，请求里用这个名字来选它。
        lora_name: str,
        # LoRA 的权重。
        tensors: Union[Dict[str, torch.Tensor], List[SerializedTensorPayload]],
        # LoRA 的配置（adapter_config.json 的内容）。
        config_dict: Dict,
        # 打包格式。
        load_format: Optional[str] = None,
    ):
        # 为每张卡准备一份。
        serialized_named_tensors = self._serialize_tensors_per_rank(
            tensors, load_format
        )
        # 打包成请求。
        lora_req = LoadLoRAAdapterFromTensorsReqInput(
            lora_name=lora_name,
            config_dict=config_dict,
            serialized_named_tensors=serialized_named_tensors,
            load_format=load_format,
        )
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.load_lora_adapter_from_tensors(lora_req, None)
        )

    # 【干什么】从磁盘加载 LoRA 适配器。pinned=True 表示不要被换出显存。
    def load_lora_adapter(self, lora_name: str, lora_path: str, pinned: bool = False):
        """Load a new LoRA adapter without re-launching the engine."""

        # 打包成请求。
        obj = LoadLoRAAdapterReqInput(
            lora_name=lora_name,
            lora_path=lora_path,
            pinned=pinned,
        )

        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.load_lora_adapter(obj, None)
        )

    # 【干什么】卸载一个 LoRA 适配器。
    def unload_lora_adapter(self, lora_name: str):
        """Unload a LoRA adapter without re-launching the engine."""

        # 打包成请求。
        obj = UnloadLoRAAdapterReqInput(lora_name=lora_name)

        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.unload_lora_adapter(obj, None)
        )

    # 【干什么】load_lora_adapter 的异步版本。
    async def async_load_lora_adapter(
        self, lora_name: str, lora_path: str, pinned: bool = False
    ):
        """
        Asynchronous version of load_lora_adapter.

        See load_lora_adapter() for detailed documentation.
        """

        # 打包成请求。
        obj = LoadLoRAAdapterReqInput(
            lora_name=lora_name,
            lora_path=lora_path,
            pinned=pinned,
        )

        # 直接 await，不需要 run_until_complete。
        return await self.tokenizer_manager.load_lora_adapter(obj, None)

    # 【干什么】unload_lora_adapter 的异步版本。
    async def async_unload_lora_adapter(self, lora_name: str):
        """
        Asynchronous version of unload_lora_adapter.

        See unload_lora_adapter() for detailed documentation.
        """

        # 打包成请求。
        obj = UnloadLoRAAdapterReqInput(lora_name=lora_name)

        # 直接 await。
        return await self.tokenizer_manager.unload_lora_adapter(obj, None)

    # 【干什么】临时让出显存（例如让给训练用），进程不退出。
    # tags 可以只选一部分："weights"（权重）或 "kv_cache"。
    def release_memory_occupation(self, tags: Optional[List[str]] = None):
        # 打包成请求。
        obj = ReleaseMemoryOccupationReqInput(tags=tags)
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.release_memory_occupation(obj, None)
        )

    # 【干什么】把让出的显存要回来。
    def resume_memory_occupation(self, tags: Optional[List[str]] = None):
        # 打包成请求。
        obj = ResumeMemoryOccupationReqInput(tags=tags)
        # 发送并等待。
        return self.loop.run_until_complete(
            self.tokenizer_manager.resume_memory_occupation(obj, None)
        )

    # 【干什么】让 Python 的垃圾回收不再检查现有的对象。
    # 对象很多时，一次检查可能停顿几十毫秒，请求会突然变慢。
    def freeze_gc(self):
        """
        To maintain a high performance server with low latency, we want to reduce the
        stalls caused by the garbage collector scanning through a large number of objects.

        It is usually helpful to start the server and warm it up with real requests to
        initialize many of the long-lived objects that do not need to be garbage collected.

        After sufficient warmup, we can call this function to freeze the garbage collector
        so that all objects created before this point are considered out of scope for garbage
        collection.
        """

        # TokenizerManager 会通知各个进程一起做。
        self.loop.run_until_complete(self.tokenizer_manager.freeze_gc())

    # [坑] 这段文字是下面 collective_rpc 的说明，但它写在函数外面，
    #      Python 只把它当成一个没用到的字符串。
    """
    Execute an RPC call on all scheduler processes.
    """

    # 【干什么】让所有调度器执行同名的方法，并等待结果。
    # 和上面的控制方法不同：它不经过 TokenizerManager，走单独的 RPC 连接。
    def collective_rpc(self, method: str, **kwargs):
        # 方法名和参数。
        obj = RpcReqInput(method=method, parameters=kwargs)
        # 发出去。
        sock_send(self.send_to_rpc, obj)
        # 一直等到收到回复。
        recv_req = sock_recv(self.send_to_rpc, flags=zmq.BLOCKY)
        # 确认收到的类型正确。
        assert isinstance(recv_req, RpcReqOutput)
        # 失败就报错，并带上原因。
        assert recv_req.success, recv_req.message

    # 【干什么】把当前权重保存到远端存储。
    def save_remote_model(self, **kwargs):
        # 让每个调度器执行 save_remote_model。
        self.collective_rpc("save_remote_model", **kwargs)

    # 【干什么】把当前权重按卡切分后保存，下次加载更快。
    def save_sharded_model(self, **kwargs):
        # 让每个调度器执行 save_sharded_model。
        self.collective_rpc("save_sharded_model", **kwargs)

    # score() and async_score() are provided by EngineScoreMixin


# 【干什么】启动子进程之前，设置好全局的环境。
# 【何时被调用】_launch_subprocesses 的开头。
# [坑] 必须在启动子进程之前做：子进程会继承这里设置的环境变量。
# 流程：显卡通信变量 → 日志变量 → 检查依赖版本 → 注册信号 → 设置进程启动方式
def _set_envs_and_config(server_args: ServerArgs):
    # 只读地看配置。此时配置可能还没发布，不能用 get_xxx()。
    cfg = resolving_view(server_args)
    # [略过] 多台机器、并且机器之间有高速 NVLink（GB200 这类硬件）。
    # Set global environments
    # MNNVL fabric (GB200/GB300) multi-node: cross-node NVLink needs NCCL's
    # cuMem-based buffers and MNNVL transport. Default them on (user-set
    # values win; the symm-mem override below only fires when unset).
    if cfg.nnodes > 1 and is_mnnvl_fabric_device():
        # 打开对应的功能。setdefault：用户已经设过就不改。
        os.environ.setdefault("NCCL_CUMEM_ENABLE", "1")
        # 同上。
        os.environ.setdefault("NCCL_MNNVL_ENABLE", "1")
    # 用户没设过，或者开了对称内存功能。
    if "NCCL_CUMEM_ENABLE" not in os.environ or cfg.enable_symm_mem:
        # int(True) 是 1，再转成字符串，因为环境变量只能是字符串。
        os.environ["NCCL_CUMEM_ENABLE"] = str(int(cfg.enable_symm_mem))
    # NVLink 交换机加速：没设过，或者开了相关功能。
    if (
        "NCCL_NVLS_ENABLE" not in os.environ
        or cfg.enable_nccl_nvls
        or cfg.enable_symm_mem
    ):
        # 任何一个功能开了，就设成 1。
        os.environ["NCCL_NVLS_ENABLE"] = str(
            int(cfg.enable_nccl_nvls or cfg.enable_symm_mem)
        )
    # NCCL 的另一个优化选项。
    if "NCCL_GRAPH_MIXING_SUPPORT" not in os.environ or cfg.enable_symm_mem:
        # 只有解码阶段用了上下文并行才需要关掉它。
        # Note(wh): NCCL_GRAPH_MIXING_SUPPORT=0 can help improve performance for symmetric kernels.
        # details in https://github.com/NVIDIA/nccl-tests/issues/333#issuecomment-3103636985
        if cfg.dcp_size > 1:
            # 关掉，性能更好（见上面英文注释里的链接）。
            os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = "0"
    # 每张卡最多 8 条并行的命令通道，减少不同 stream 互相等待。
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"

    # 没有明确关闭 PDL（让下一个算子提前启动的 CUDA 功能）。
    if os.environ.get("TRTLLM_ENABLE_PDL", "1") != "0":
        # 就打开它。
        # flashinfer uses this environment variable for various kernels from MoE to quant kernels
        os.environ["TRTLLM_ENABLE_PDL"] = "1"

    # 用户没设过这个库的日志级别。
    if os.environ.get("CUTE_DSL_LOG_LEVEL") is None:
        # 30 是警告级别，避免日志太多。
        # Default to warning level, to avoid too many logs
        os.environ["CUTE_DSL_LOG_LEVEL"] = "30"

    # 用户没设过是否输出到屏幕。
    if os.environ.get("CUTE_DSL_LOG_TO_CONSOLE") is None:
        # 输出到屏幕，否则上面的级别不起作用。
        # Need to set log to console, otherwise the log level won't take effect
        os.environ["CUTE_DSL_LOG_TO_CONSOLE"] = "1"

    # 本次运行的编号：时间 + 随机数，基本不会重复。
    # Can also be passed as argument
    os.environ["SGLANG_RUN_ID"] = (
        f"sglang-run-{time.time()}-{random.randint(0, 100000000)}"
    )

    # 开了指标统计。
    # Set prometheus env vars
    if cfg.enable_metrics:
        # 设置一个目录，让多个进程的指标能汇总到一起。
        set_prometheus_multiproc_dir()

    # 提高系统允许的打开文件数。每个连接都占一个，高并发时默认值不够。
    # Set ulimit
    set_ulimit()

    # 没有要求跳过版本检查。
    # Check flashinfer version
    if not get_bool_env_var("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"):
        # 用到了 flashinfer 这个加速库。
        if not is_maca() and (
            "flashinfer" in attention_backends_of(resolved_view(cfg))
            or cfg.dsa_topk_backend == "flashinfer"
            or cfg.speculative_dsa_topk_backend == "flashinfer"
        ):
            # 版本不对就报错，并告诉用户怎么装。
            assert_pkg_version(
                "flashinfer_python",
                "0.7.4",
                "Please uninstall the old version and "
                "reinstall the latest version by following the instructions "
                "at https://docs.flashinfer.ai/installation.html.",
            )
        # 在 NVIDIA 显卡上。
        if _is_cuda:
            # 检查 sglang-kernel 的版本。
            assert_pkg_version(
                "sglang-kernel",
                "0.4.11",
                "Please reinstall the latest version with `pip install sglang-kernel --force-reinstall`",
            )

    # Python 规定只有主线程能注册信号处理函数。
    # Signal handlers can only be registered from the main thread.
    if threading.current_thread() is threading.main_thread():
        # 用户没有提供自己的处理函数。
        if cfg.custom_sigquit_handler is None:
            # 子进程出错时会给主进程发 SIGQUIT，由这个函数处理。
            # Register the signal handler.
            # The child processes will send SIGQUIT to this process when any error happens
            # This process then clean up the whole process tree
            # Note: This sigquit handler is used in the launch phase, and may be replaced by
            # the running_phase_sigquit_handler in the tokenizer manager after the grpc server is launched.
            def launch_phase_sigquit_handler(signum, frame):
                logger.error(
                    "Received sigquit from a child process. It usually means the child failed."
                )
                # 结束所有进程。少了一张卡，剩下的也没法工作，不如全部退出。
                kill_process_tree(os.getpid())

            # 注册上面的函数。
            signal.signal(signal.SIGQUIT, launch_phase_sigquit_handler)
        # 用户提供了自己的。
        else:
            # Allow users to register a custom SIGQUIT handler for things like crash dump
            logger.error(f"Using custom SIGQUIT handler: {cfg.custom_sigquit_handler}")
            # 用用户的。
            signal.signal(signal.SIGQUIT, cfg.custom_sigquit_handler)
    # 不在主线程，无法注册，只能打印警告。
    else:
        logger.warning(
            "Signal handler is not added because the engine is not in the "
            "main thread. This disables the SIGQUIT handler for cleaning up "
            "the process tree when a child process fails."
        )

    # 子进程用 spawn 方式启动：从头开始一个干净的 Python。
    # [坑] 不能用 Linux 默认的 fork：CUDA 初始化后再 fork，子进程会用不了显卡。
    # Set mp start method
    mp.set_start_method("spawn", force=True)

    # 用户设置了垃圾回收的触发频率。:= 是一边赋值一边判断。
    # Set gc threshold
    if gc_threshold := cfg.gc_threshold:
        # 应用设置。
        gc.set_threshold(*gc_threshold)


# 【干什么】为启动时死掉的调度器生成一条说得清楚的错误信息。
def _scheduler_died_error(rank: int, proc) -> RuntimeError:
    """Build a descriptive error for a scheduler process that died during init."""
    # 等进程彻底结束，这样才能拿到退出码。最多等 10 秒。
    proc.join(timeout=10)
    # 注意这里是返回异常对象，由调用者负责抛出。
    # 退出码 -9 通常是内存不足，被系统强行杀掉。
    return RuntimeError(
        f"Rank {rank} scheduler died during initialization "
        f"(exit code: {proc.exitcode}). "
        f"If exit code is -9 (SIGKILL), a common cause is the OS OOM killer. "
        f"Run `dmesg -T | grep -i oom` to check."
    )


# 【干什么】逐根管道等待子进程汇报 "ready"，返回各进程的初始化信息。
# 【何时被调用】wait_for_ready() 里。
# [坑] 不能直接 recv() 死等。子进程若被系统杀掉（例如内存不足），它来不及发消息。
#      所以每 5 秒醒一次，看看进程是否还活着。
def _wait_for_scheduler_ready(
    scheduler_pipe_readers: List,
    scheduler_procs: List,
) -> List[Dict]:
    """Wait for the model to finish loading and return scheduler infos.

    Uses poll() with timeout instead of blocking recv(), so that child process
    death (e.g. OOM SIGKILL) is detected promptly instead of hanging forever.
    """
    # 收集每个进程汇报的信息。
    scheduler_infos = []
    # 逐根管道等。先等谁都一样，因为反正要全部等齐。
    for i in range(len(scheduler_pipe_readers)):
        # 反复查看，直到这一根有消息。
        while True:
            # 最多等 5 秒。有消息返回 True，超时返回 False。
            if scheduler_pipe_readers[i].poll(timeout=5.0):
                try:
                    # 读出子进程发来的字典。
                    data = scheduler_pipe_readers[i].recv()
                # 管道被关闭却没有消息，说明子进程已经死了。
                except EOFError:
                    # 抛出带退出码的错误。
                    raise _scheduler_died_error(i, scheduler_procs[i])
                # 收到了消息，但内容不是"就绪"。
                if data["status"] != "ready":
                    # 具体原因在子进程自己的日志里。
                    raise RuntimeError(
                        "Initialization failed. Please see the error messages above."
                    )
                # 成功，保存信息。
                scheduler_infos.append(data)
                # 跳出 while，去等下一根管道。
                break

            # 走到这里说明等了 5 秒还没消息，检查所有进程，不只是当前这个。
            # Poll timed out — check all processes for early death
            for j in range(len(scheduler_procs)):
                # 发现有进程已经死了，
                if not scheduler_procs[j].is_alive():
                    # 立刻报错，不再傻等。
                    raise _scheduler_died_error(j, scheduler_procs[j])

    # 全部就绪。
    return scheduler_infos


# 【干什么】算出这台机器该启动哪些 pp_rank 和 tp_rank。
# [例] tp_size=8, pp_size=1，两台机器：
#        node_rank=0 → tp_rank 0..3    node_rank=1 → tp_rank 4..7
#      tp_size=4, pp_size=2，两台机器：
#        node_rank=0 → pp_rank 0       node_rank=1 → pp_rank 1（各自 tp_rank 0..3）
def _calculate_rank_ranges(node_rank: int) -> Tuple[range, range, int, int]:
    """Calculate pp_rank_range and tp_rank_range for a given node.

    `node_rank` stays an argument because the Ray launchers size every node
    from the driver, not just their own.

    Args:
        node_rank: The rank of the node to compute ranges for.

    Returns:
        A tuple of (pp_rank_range, tp_rank_range, pp_size_per_node, tp_size_per_node):
        - pp_rank_range: range of pipeline-parallel ranks assigned to this node.
        - tp_rank_range: range of tensor-parallel ranks assigned to this node.
        - pp_size_per_node: number of PP ranks per node.
        - tp_size_per_node: number of TP ranks per node.
    """
    # 读取并行相关的配置。
    parallel = get_parallel()
    # 总共有几台机器。
    nnodes = parallel.nnodes
    # 每台机器负责几段流水线，至少 1 段。
    # [例] pp_size=4，2 台机器 → 每台 2 段。
    pp_size_per_node = max(parallel.pp_size // nnodes, 1)
    # 反过来，一段流水线要用几台机器，至少 1 台。
    # [例] pp_size=1，2 台机器 → 一段跨 2 台。
    nnodes_per_pp_rank = max(nnodes // parallel.pp_size, 1)
    # 本机负责的流水线段编号范围。
    pp_rank_range = range(
        # 起点：前面的机器已经占了多少段。
        pp_size_per_node * (node_rank // nnodes_per_pp_rank),
        # 终点：再加上本机的段数。
        pp_size_per_node * (node_rank // nnodes_per_pp_rank + 1),
    )

    # 一个 TP 组跨几台机器，与上面的数相同。
    nnodes_per_tp_group = nnodes_per_pp_rank
    # 每台机器分到几张卡。
    # [例] tp_size=8，跨 2 台 → 每台 4 张。
    tp_size_per_node = parallel.tp_size // nnodes_per_tp_group
    # 本机负责的 tp_rank 范围。
    tp_rank_range = range(
        # 起点：本机是组里的第几台，前面的机器占了多少。
        tp_size_per_node * (node_rank % nnodes_per_tp_group),
        # 终点：再加上本机的卡数。
        tp_size_per_node * (node_rank % nnodes_per_tp_group + 1),
    )

    # 返回两个范围，以及每台机器的段数和卡数。
    return pp_rank_range, tp_rank_range, pp_size_per_node, tp_size_per_node


# [略过] 【干什么】Rust 服务模式下，提前检查预热任务能不能执行，
#        避免加载完权重才发现不行。
def _check_rust_server_warmups() -> None:
    """In Rust mode, refuse a ``--warmups`` it cannot run before any scheduler
    loads weights. The listener-hosting schedulers run the warmups, but this
    process has the registry Python mode reads: an entry point may register a
    warmup only in this launcher process, which a spawned scheduler would not
    know and would skip as unknown."""
    # 只有 Rust 服务模式才检查。
    if envs.SGLANG_RUST_SERVER.get():
        from sglang.srt.rust_server.warmups import (
            check_rust_server_warmups,
            rust_server_warmup_names,
        )

        # 不支持的预热任务会在这里报错。
        check_rust_server_warmups(rust_server_warmup_names(get_serving().warmups))


# [略过] 【干什么】判断某张卡的调度器里有没有 Rust 监听端口。
def _rank_hosts_rust_listener(pp_rank: int, tp_rank: int) -> bool:
    """Whether the scheduler at (pp_rank, tp_rank) embeds a Rust listener,
    assuming Rust mode: each attention DP group hosts one on its first rank
    (CP=TP=0) of the first pipeline stage (`Scheduler._hosts_rust_server`)."""
    # 取出并行配置。
    parallel = get_parallel()
    # 条件：第一个 PP 阶段，并且是所在 DP 组的第一张卡。
    # [例] 8 张卡分 2 个 DP 组，每组 4 张 → 编号 0 和 4 的卡上有。
    return (
        pp_rank == 0 and tp_rank % (parallel.attn_tp_size * parallel.attn_cp_size) == 0
    )


# 【干什么】第二台及以后的机器：主进程停在这里，直到本机的调度器全部退出。
# 这些机器只跑调度器，没有 TokenizerManager，主进程没有别的事可做。
def _block_until_follower_schedulers_exit(
    # 启动结果。
    scheduler_init_result: SchedulerInitResult,
    # 本机的调度器进程。
    scheduler_procs: List[mp.Process],
    # 本次运行的编号。
    instance_id: str,
    # 本机有没有 Rust 监听端口。
    node_hosts_listener: bool,
) -> None:
    """Block a node >= 1 launcher until its schedulers exit, running the
    ``--sidecar`` module meanwhile (``rust_server_sidecar``).

    Non-zero nodes cannot stop on their own: rank 0 stops every TP rank via
    the ShutdownReq broadcast, and the orchestrator's kill timeout is the
    backstop. Rust listeners on this node (one per attention DP group whose
    first rank is here) still drain as node 0's do: SIGTERM is relayed to them
    (``RustServerSigtermDrain``), so their health answers 503 and their
    in-flight requests finish before they close; rank 0's drain waits for them
    (the MLP-sync gather carries every DP listener's drain state, and a drain
    on any listener begins on all of them), and their schedulers then exit on
    rank 0's ShutdownReq. Without a SIGTERM here, the first scheduler exiting
    0 bounds the others. Without a local listener, the caller has already
    routed SIGTERM to ``Engine._handle_follower_sigterm``.
    """
    # 只有主线程能处理信号。
    on_main_thread = threading.current_thread() is threading.main_thread()
    # [略过] Rust 服务模式：收到退出信号后，要先处理完手上的请求。
    if scheduler_init_result.rust_listener_procs and on_main_thread:
        from sglang.srt.rust_server.server import drain_notify_name
        from sglang.srt.rust_server.shutdown import RustServerSigtermDrain

        # 监视线程：发现调度器崩溃就处理。
        # The watchdog `block_until_scheduler_exits` runs for prelaunched DP
        # schedulers, which every listener-hosting node >= 1 has; the drain
        # stops it on SIGTERM, from when scheduler exits are expected.
        watchdog = SubprocessWatchdog(scheduler_procs)
        # 开始监视。
        watchdog.start()
        # 负责"收到信号 → 处理完请求 → 退出"的对象。
        drain = RustServerSigtermDrain(
            scheduler_init_result.scheduler_procs,
            scheduler_init_result.rust_listener_procs,
            watchdog,
            drain_notify_name(instance_id),
        )
        # 注册信号处理。
        drain.install()
        try:
            # 同时运行用户指定的附属程序。
            # Entered after the drain's handler is installed, so SIGTERM stops
            # the sidecar first and then reaches the drain.
            with rust_server_sidecar(node_hosts_listener):
                # 等到全部处理完。
                drain.wait()
        finally:
            # 不管有没有出错，都停掉监视线程。
            watchdog.stop()
        # Rust 模式到此结束。
        return

    # 普通情况：同时运行附属程序（没指定就什么也不做）。
    with rust_server_sidecar(node_hosts_listener):
        # 一直等到调度器退出。
        scheduler_init_result.block_until_scheduler_exits()


# [略过] 【干什么】Rust 模式没有 TokenizerManager，由主进程自己记录启动耗时的指标。
def _rust_server_startup_time_sink() -> Callable[[Dict[str, Any]], None]:
    """Where the startup phases go when the Rust server replaces the
    TokenizerManager: this process records the startup-time metrics the
    TokenizerManager would."""
    # 没开指标统计。
    if not get_observability().enable_metrics:
        # 返回一个什么也不做的函数，调用者就不用再判断。
        return lambda startup_time: None
    # 找到要用的指标收集类（插件可能换成自己的）。
    # Read at call time: a plugin or model package may replace the module's
    # collector class with its own subclass after this module is imported.
    collector_cls = resolve_collector_class(
        STAT_LOGGER_ROLE_TOKENIZER, metrics_collector.TokenizerMetricsCollector
    )
    # 创建它，并返回它的"记录启动耗时"方法。
    return collector_cls(labels=tokenizer_metric_labels()).emit_startup_time


# [略过] 【干什么】判断本机有没有 Rust 监听端口。
def node_hosts_rust_server() -> bool:
    """Whether this node contains a Rust listener rank, assuming Rust mode."""
    from sglang.srt.rust_server.server import node_listener_ports

    # 端口列表不为空就是有。
    return bool(node_listener_ports())
