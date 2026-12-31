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


def _server_args_for_logging(server_args: ServerArgs) -> Dict[str, Any]:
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

    # Some fields to allow people to override the server args
    # and launch processes for their private forks.
    server_args_class: ServerArgs = ServerArgs
    init_tokenizer_manager_func: Callable = staticmethod(init_tokenizer_manager)
    run_scheduler_process_func: Callable = staticmethod(run_scheduler_process)
    run_detokenizer_process_func: Callable = staticmethod(run_detokenizer_process)

    # Backend-specific launch handle: the Ray engine schedules its actors onto a
    # placement group. Not config — a live cluster object.
    _placement_group = None
    # Set by attach_tokenizer_worker(): this instance only owns a tokenizer worker,
    # the engine subprocesses belong to the parent Engine.
    _attached = False
    tokenizer_router: Optional[MultiTokenizerRouter] = None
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

    def get_all_child_pids(self) -> List[int]:
        """Returns a list of all child process PIDs."""
        return self._scheduler_init_result.all_child_pids

    def _resolve_routed_dp_rank(
        self,
        routed_dp_rank: Optional[int],
    ) -> Optional[int]:
        if routed_dp_rank is not None:
            num_dp_ranks = get_parallel().num_dp_ranks
            if num_dp_ranks <= 1 and routed_dp_rank == 0:
                logger.debug(
                    f"routed_dp_rank={routed_dp_rank} is ignored because num_dp_ranks={num_dp_ranks}"
                )
                return None
            if routed_dp_rank < 0 or routed_dp_rank >= num_dp_ranks:
                raise ValueError(
                    f"routed_dp_rank={routed_dp_rank} out of range [0, {num_dp_ranks})"
                )

        logger.debug(f"routed_dp_rank: {routed_dp_rank}")
        return routed_dp_rank

    def generate(
        self,
        # The input prompt. It can be a single prompt or a batch of prompts.
        prompt: Optional[Union[List[str], str]] = None,
        sampling_params: Optional[Union[List[Dict], Dict]] = None,
        # The token ids for text; one can either specify text or input_ids.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
        # The image input. It can be an image instance, file name, URL, or base64 encoded string.
        # Can be formatted as:
        # - Single image for a single request
        # - List of images (one per request in a batch)
        # - List of lists of images (multiple images per request)
        # - List of preprocessed outputs from a Huggingface processor, each as a dict containing `format`: 'processor_output' and other data
        # - List of precomputed image embeddings, each as a dict containing field `format`: 'precomputed_embedding' and `feature`: the precomputed embedding
        # See also python/sglang/srt/utils.py:load_image for more details.
        image_data: Optional[MultimodalDataInputFormat] = None,
        audio_data: Optional[MultimodalDataInputFormat] = None,
        video_data: Optional[MultimodalDataInputFormat] = None,
        # See GenerateReqInput.mm_hashes / async_generate for the contract.
        mm_hashes: Optional[Union[List[str], List[List[str]]]] = None,
        # See GenerateReqInput.mm_routing_labels.
        mm_routing_labels: Optional[Union[List[str], List[List[str]]]] = None,
        # SHA-256 identities for the original media contents. See
        # GenerateReqInput.mm_content_hashes.
        mm_content_hashes: Optional[
            Union[List[Optional[str]], List[List[Optional[str]]]]
        ] = None,
        return_logprob: Optional[Union[List[bool], bool]] = False,
        logprob_start_len: Optional[Union[List[int], int]] = None,
        top_logprobs_num: Optional[Union[List[int], int]] = None,
        token_ids_logprob: Optional[Union[List[List[int]], List[int]]] = None,
        lora_path: Optional[List[Optional[str]]] = None,
        custom_logit_processor: Optional[Union[List[str], str]] = None,
        require_reasoning: bool = False,
        return_hidden_states: Union[
            ReturnHiddenStatesMode, List[ReturnHiddenStatesMode]
        ] = False,
        return_routed_experts: bool = False,
        routed_experts_start_len: int = 0,
        stream: bool = False,
        bootstrap_host: Optional[Union[List[str], str]] = None,
        bootstrap_port: Optional[Union[List[int], int]] = None,
        bootstrap_room: Optional[Union[List[int], int]] = None,
        routed_dp_rank: Optional[int] = None,
        disagg_prefill_dp_rank: Optional[int] = None,
        kv_hints: Optional[Dict] = None,
        external_trace_header: Optional[Dict] = None,
        rid: Optional[Union[List[str], str]] = None,
        session_params: Optional[Dict] = None,
        priority: Optional[int] = None,
        session_id: Optional[str] = None,
        *,
        cache_salt: Optional[Union[List[str], str]] = None,
    ) -> Union[Dict, Iterator[Dict]]:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::GenerateReqInput`.
        Please refer to `GenerateReqInput` for the documentation.
        """
        routed_dp_rank = self._resolve_routed_dp_rank(routed_dp_rank)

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
        generator = self.tokenizer_manager.generate_request(obj, None)

        if stream:

            def generator_wrapper():
                while True:
                    try:
                        chunk = self.loop.run_until_complete(generator.__anext__())
                        yield chunk
                    except StopAsyncIteration:
                        break

            return generator_wrapper()
        else:
            ret = self.loop.run_until_complete(generator.__anext__())
            return ret

    async def async_generate(
        self,
        # The input prompt. It can be a single prompt or a batch of prompts.
        prompt: Optional[Union[List[str], str]] = None,
        sampling_params: Optional[Union[List[Dict], Dict]] = None,
        # The token ids for text; one can either specify text or input_ids.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
        # The image input. It can be an image instance, file name, URL, or base64 encoded string.
        # Can be formatted as:
        # - Single image for a single request
        # - List of images (one per request in a batch)
        # - List of lists of images (multiple images per request)
        # - List of preprocessed outputs from a Huggingface processor, each as a dict containing `format`: 'processor_output' and other data
        # - List of precomputed image embeddings, each as a dict containing field `format`: 'precomputed_embedding' and `feature`: the precomputed embedding
        # See also python/sglang/srt/utils.py:load_image for more details.
        image_data: Optional[MultimodalDataInputFormat] = None,
        audio_data: Optional[MultimodalDataInputFormat] = None,
        video_data: Optional[MultimodalDataInputFormat] = None,
        # Optional per-image routing hints (hex strings). These never replace
        # the server-computed full content/configuration identity and cannot
        # force cache sharing. See GenerateReqInput.mm_hashes.
        mm_hashes: Optional[Union[List[str], List[List[str]]]] = None,
        # See GenerateReqInput.mm_routing_labels.
        mm_routing_labels: Optional[Union[List[str], List[List[str]]]] = None,
        mm_content_hashes: Optional[
            Union[List[Optional[str]], List[List[Optional[str]]]]
        ] = None,
        return_logprob: Optional[Union[List[bool], bool]] = False,
        logprob_start_len: Optional[Union[List[int], int]] = None,
        top_logprobs_num: Optional[Union[List[int], int]] = None,
        token_ids_logprob: Optional[Union[List[List[int]], List[int]]] = None,
        lora_path: Optional[List[Optional[str]]] = None,
        custom_logit_processor: Optional[Union[List[str], str]] = None,
        require_reasoning: bool = False,
        return_hidden_states: Union[
            ReturnHiddenStatesMode, List[ReturnHiddenStatesMode]
        ] = False,
        return_routed_experts: bool = False,
        routed_experts_start_len: int = 0,
        stream: bool = False,
        bootstrap_host: Optional[Union[List[str], str]] = None,
        bootstrap_port: Optional[Union[List[int], int]] = None,
        bootstrap_room: Optional[Union[List[int], int]] = None,
        routed_dp_rank: Optional[int] = None,
        disagg_prefill_dp_rank: Optional[int] = None,
        kv_hints: Optional[Dict] = None,
        external_trace_header: Optional[Dict] = None,
        rid: Optional[Union[List[str], str]] = None,
        session_params: Optional[Dict] = None,
        priority: Optional[int] = None,
        session_id: Optional[str] = None,
        *,
        cache_salt: Optional[Union[List[str], str]] = None,
    ) -> Union[Dict, AsyncIterator[Dict]]:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::GenerateReqInput`.
        Please refer to `GenerateReqInput` for the documentation.
        """
        routed_dp_rank = self._resolve_routed_dp_rank(routed_dp_rank)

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
        generator = self.tokenizer_manager.generate_request(obj, None)

        if stream is True:
            return generator
        else:
            return await generator.__anext__()

    def encode(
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
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::EmbeddingReqInput`.
        Please refer to `EmbeddingReqInput` for the documentation.
        """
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
        generator = self.tokenizer_manager.generate_request(obj, None)
        ret = self.loop.run_until_complete(generator.__anext__())
        return ret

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
        generator = self.tokenizer_manager.generate_request(obj, None)
        return await generator.__anext__()

    def rerank(
        self,
        prompt: Union[List[List[str]]],
    ) -> Dict:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::EmbeddingReqInput`.
        Please refer to `EmbeddingReqInput` for the documentation.
        """
        obj = EmbeddingReqInput(text=prompt, is_cross_encoder_request=True)
        generator = self.tokenizer_manager.generate_request(obj, None)
        ret = self.loop.run_until_complete(generator.__anext__())
        return ret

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
        # Multi-node needs an explicit rendezvous address; otherwise each node
        # picks its own local 127.0.0.1 port (below) and the per-node daemons
        # can never form the joint process group.
        if get_parallel().nnodes > 1 and not get_parallel().dist_init_addr:
            raise ValueError(
                "Multi-node weight cache daemons (nnodes > 1) require "
                "--dist-init-addr so all nodes rendezvous at the same endpoint."
            )

        pp_rank_range, tp_rank_range, pp_size_per_node, tp_size_per_node = (
            _calculate_rank_ranges(get_parallel().node_rank)
        )

        # Build the distributed init method (multi-node uses the user-provided
        # dist_init_addr so all nodes reach the same endpoint).
        if get_parallel().dist_init_addr:
            host, port = get_parallel().dist_init_addr.rsplit(":", 1)
            dist_init_method = f"tcp://{host}:{port}"
        else:
            # Fresh free port for the daemons' own rendezvous, not the engine's
            # nccl_port: a pinned --nccl-port would otherwise collide with the
            # engine's own NCCL TCPStore.
            dist_init_method = NetworkAddress("127.0.0.1", get_free_port()).to_tcp()

        num_daemons = len(pp_rank_range) * len(tp_rank_range)
        daemon_procs = []
        logger.info(
            f"Launching {num_daemons} weight cache daemon(s) on node "
            f"{get_parallel().node_rank} for model={get_model().model_path}, "
            f"pp_ranks={pp_rank_range.start}..{pp_rank_range.stop - 1}, "
            f"tp_ranks={tp_rank_range.start}..{tp_rank_range.stop - 1}, "
            f"dist_init_method={dist_init_method}"
        )

        # Validate and clean up stale .ready/.sock files from prior runs.
        # If a daemon is still alive at this GPU, raise instead of clobbering.
        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                gpu_id = compute_local_gpu_id(
                    pp_rank,
                    tp_rank,
                    pp_size_per_node,
                    tp_size_per_node,
                    base_gpu_id=get_device().base_gpu_id,
                    gpu_id_step=get_device().gpu_id_step,
                )
                cleanup_stale_daemon_files(current_platform.get_device_uuid(gpu_id))

        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                gpu_id = compute_local_gpu_id(
                    pp_rank,
                    tp_rank,
                    pp_size_per_node,
                    tp_size_per_node,
                    base_gpu_id=get_device().base_gpu_id,
                    gpu_id_step=get_device().gpu_id_step,
                )
                proc = spawn_weight_cache_daemon(
                    server_args,
                    gpu_id=gpu_id,
                    tp_rank=tp_rank,
                    pp_rank=pp_rank,
                    dist_init_method=dist_init_method,
                )

                daemon_procs.append(proc)

        # Wait for all daemons to be ready (ready file exists). On any failure
        # (readiness timeout or a daemon exiting early) terminate the siblings
        # we already spawned before propagating, so a partial launch does not
        # leak GPU-resident daemons.
        timeout = get_model().weight_cache_timeout
        check_interval = 2
        start_time = time.time()
        try:
            for pp_rank in pp_rank_range:
                for tp_rank in tp_rank_range:
                    gpu_id = compute_local_gpu_id(
                        pp_rank,
                        tp_rank,
                        pp_size_per_node,
                        tp_size_per_node,
                        base_gpu_id=get_device().base_gpu_id,
                        gpu_id_step=get_device().gpu_id_step,
                    )
                    ready_path = get_ready_path(
                        current_platform.get_device_uuid(gpu_id)
                    )
                    while not os.path.exists(ready_path):
                        time.sleep(check_interval)
                        if time.time() - start_time > timeout:
                            raise TimeoutError(
                                f"Weight cache daemon for pp_rank={pp_rank} "
                                f"tp_rank={tp_rank} did not become ready "
                                f"within {timeout}s"
                            )
                        # Check if daemon process is still alive
                        for p in daemon_procs:
                            if not p.is_alive():
                                raise RuntimeError(
                                    f"Weight cache daemon (pid={p.pid}) exited prematurely "
                                    f"with code {p.exitcode}"
                                )
                    logger.info(
                        f"Weight cache daemon for pp_rank={pp_rank} "
                        f"tp_rank={tp_rank} is ready"
                    )
        except BaseException:
            cls._terminate_weight_cache_daemons(daemon_procs)
            raise

        logger.info(
            f"All {num_daemons} weight cache daemons on node "
            f"{get_parallel().node_rank} are ready"
        )
        return daemon_procs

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
        if not procs:
            return
        for p in procs:
            if p.is_alive():
                p.terminate()  # SIGTERM -> daemon cleanup handler runs
        for p in procs:
            p.join(timeout=timeout)
            if p.is_alive():
                logger.warning(
                    f"Weight cache daemon (pid={p.pid}) did not exit within "
                    f"{timeout}s of SIGTERM; sending SIGKILL."
                )
                p.kill()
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
        folder = get_observability().crash_dump_folder
        if (
            not folder
            or resolving_view(server_args).custom_sigquit_handler is not None
            or threading.current_thread() is not threading.main_thread()
        ):
            return
        previous = signal.getsignal(signal.SIGQUIT)
        if not callable(previous):
            previous = lambda signum, frame: kill_process_tree(os.getpid())  # noqa: E731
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

    @staticmethod
    def _set_startup_time(
        set_startup_time: Callable[[Dict[str, Any]], None],
        scheduler_init_result: SchedulerInitResult,
        startup_tic: float,
    ) -> None:
        startup_time = build_engine_startup_time(
            (
                info.get("startup_time")
                for info in scheduler_init_result.scheduler_infos
            ),
            tokenizer_e2e=time.perf_counter() - startup_tic,
        )
        set_startup_time(startup_time)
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

    @staticmethod
    def _init_tokenizer_worker(
        server_args: ServerArgs, port_args: PortArgs, scheduler_info: Dict[str, Any]
    ) -> Tuple[TokenizerManager, TemplateManager]:
        # TokenizerManager.__init__ registers with the router over a zmq.asyncio
        # socket, which needs the loop the Engine will later run to be current.
        Engine._ensure_event_loop()
        port_args = copy.copy(port_args)
        port_args.tokenizer_ipc_name = (
            f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}"
        )
        tokenizer_manager, template_manager = init_tokenizer_manager(
            server_args,
            port_args,
            TokenizerManagerClass=get_tokenizer_worker_class(server_args),
        )
        tokenizer_manager.max_req_input_len = scheduler_info["max_req_input_len"]
        tokenizer_manager.set_startup_time(scheduler_info["startup_time"])
        return tokenizer_manager, template_manager

    @staticmethod
    def _ensure_event_loop() -> asyncio.AbstractEventLoop:
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            pass
        try:
            return asyncio.get_event_loop_policy().get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop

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
        parent_pid = get_main_process_id() if parent_pid is None else parent_pid
        port_args, server_args, scheduler_info = read_from_shared_memory(
            f"multi_tokenizer_args_{parent_pid}"
        )
        publish(server_args, role="tokenizer")
        self = cls.__new__(cls)
        self._attached = True
        self.server_args = server_args
        self.port_args = port_args
        self._scheduler_init_result = types.SimpleNamespace(
            scheduler_infos=[scheduler_info], all_child_pids=[]
        )
        self._weight_cache_daemon_procs = []
        self.send_to_rpc = None
        self.tokenizer_manager, self.template_manager = self._init_tokenizer_worker(
            server_args, port_args, scheduler_info
        )
        self.loop = self._ensure_event_loop()
        return self

    def shutdown(self):
        """Shutdown the engine; block until the scheduler subprocess releases
        its GPU context so the caller can immediately reallocate on the same
        device."""
        if self._attached:
            if isinstance(self.tokenizer_manager, TokenizerManager):
                mm_processor = getattr(self.tokenizer_manager, "mm_processor", None)
                if mm_processor is not None:
                    mm_processor.shutdown()
                self.tokenizer_manager.cuda_vmm_feature_transport.shutdown()
            return
        shm = getattr(self, "_multi_tokenizer_shm", None)
        if shm is not None:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            self._multi_tokenizer_shm = None
        try:
            scheduler_init_result = getattr(self, "_scheduler_init_result", None)
            if scheduler_init_result is not None:
                scheduler_init_result.stop_grpc_server()
            if (
                self.tokenizer_manager is not None
                and self.tokenizer_manager._subprocess_watchdog is not None
            ):
                self.tokenizer_manager._subprocess_watchdog.stop()

            send_to_rpc = getattr(self, "send_to_rpc", None)
            if send_to_rpc is not None:
                send_to_rpc.close(linger=0)
                self.send_to_rpc = None

            # Gracefully stop weight cache daemons *before* the blanket
            # kill_process_tree below, so their SIGTERM handlers can unlink the
            # .sock/.ready files instead of being SIGKILLed and leaving stale state.
            daemon_procs = getattr(self, "_weight_cache_daemon_procs", None)
            if daemon_procs:
                self._terminate_weight_cache_daemons(daemon_procs)
                self._weight_cache_daemon_procs = []

            kill_process_tree(os.getpid(), include_parent=False, wait_timeout=60)
        finally:
            if isinstance(self.tokenizer_manager, TokenizerManager):
                mm_processor = getattr(self.tokenizer_manager, "mm_processor", None)
                if mm_processor is not None:
                    mm_processor.shutdown()
                self.tokenizer_manager.cuda_vmm_feature_transport.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown()
        return False

    def flush_cache(self):
        return self.loop.run_until_complete(self.tokenizer_manager.flush_cache())

    def open_session(
        self,
        capacity_of_str_len: int,
        session_id: Optional[str] = None,
        streaming: bool = False,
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
        obj = OpenSessionReqInput(
            capacity_of_str_len=capacity_of_str_len,
            session_id=session_id,
            streaming=streaming,
            timeout=timeout,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.open_session(obj, None)
        )

    def close_session(self, session_id: str) -> None:
        """Close a session and release its resources.

        Args:
            session_id: The session ID to close.
        """
        obj = CloseSessionReqInput(session_id=session_id)
        self.loop.run_until_complete(self.tokenizer_manager.close_session(obj, None))

    def start_profile(self, **kwargs):
        req = ProfileReq(req_type=ProfileReqType.START_PROFILE, **kwargs)
        self.loop.run_until_complete(self.tokenizer_manager.start_profile(req))

    def stop_profile(self):
        self.loop.run_until_complete(self.tokenizer_manager.stop_profile())

    def start_expert_distribution_record(self):
        self.loop.run_until_complete(
            self.tokenizer_manager.start_expert_distribution_record()
        )

    def stop_expert_distribution_record(self):
        self.loop.run_until_complete(
            self.tokenizer_manager.stop_expert_distribution_record()
        )

    def dump_expert_distribution_record(self):
        self.loop.run_until_complete(
            self.tokenizer_manager.dump_expert_distribution_record()
        )

    def get_server_info(self):
        internal_states = self.loop.run_until_complete(
            self.tokenizer_manager.get_internal_state()
        )
        return msgspec_to_builtins(
            redact_watermark_secrets(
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

    def get_model_info(self):
        """What this engine is serving right now.

        `get_server_info` answers with the record: the launch configuration,
        parsers included -- `auto` resolves into the record before the config
        is published. This surface adds what the control plane changed after
        publication: the model a weight update swapped in, its load format, an
        operator-set weight version. The HTTP and gRPC model-info endpoints
        answer with the same fields.
        """
        tm = self.tokenizer_manager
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

    def init_weights_update_group(
        self,
        master_address: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        group_name: str,
        backend: str = "nccl",
    ):
        """Initialize parameter update group."""
        obj = InitWeightsUpdateGroupReqInput(
            master_address=master_address,
            master_port=master_port,
            rank_offset=rank_offset,
            world_size=world_size,
            group_name=group_name,
            backend=backend,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.init_weights_update_group(obj, None)
        )

    def destroy_weights_update_group(
        self,
        group_name: str,
    ):
        """Destroy parameter update group."""
        obj = DestroyWeightsUpdateGroupReqInput(
            group_name=group_name,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.destroy_weights_update_group(obj, None)
        )

    def begin_weight_update(self, selector: str = "all"):
        """Open a weight-update session; close it with end_weight_update()."""
        obj = BeginWeightUpdateReqInput(selector=selector)
        return self.loop.run_until_complete(
            self.tokenizer_manager.begin_weight_update(obj, None)
        )

    def end_weight_update(self):
        """Close the session and finalize quantized weights into kernel layout."""
        obj = EndWeightUpdateReqInput()
        return self.loop.run_until_complete(
            self.tokenizer_manager.end_weight_update(obj, None)
        )

    def update_weights_from_distributed(
        self,
        names: list[str],
        dtypes: list[Union[str, torch.dtype]],
        shapes: list[list[int]],
        group_name: str = "weight_update_group",
        flush_cache: bool = True,
        load_format: Optional[str] = None,
    ):
        """Update weights from distributed source."""
        obj = UpdateWeightsFromDistributedReqInput(
            names=names,
            # msgpack IPC carries dtype names only.
            dtypes=[str(dtype).removeprefix("torch.") for dtype in dtypes],
            shapes=shapes,
            group_name=group_name,
            flush_cache=flush_cache,
            load_format=load_format,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_distributed(obj, None)
        )

    def update_weights_from_tensor(
        self,
        named_tensors: Union[
            List[Tuple[str, torch.Tensor]],
            List[SerializedTensorPayload],
        ],
        load_format: Optional[str] = None,
        flush_cache: bool = True,
    ):
        """Update weights from distributed source. If there are going to be more updates, set `flush_cache` to be false
        to avoid duplicated cache cleaning operation."""
        serialized_named_tensors = self._serialize_tensors_per_rank(
            named_tensors, load_format
        )
        obj = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=serialized_named_tensors,
            load_format=load_format,
            flush_cache=flush_cache,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_tensor(obj, None)
        )

    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: Optional[str] = None,
    ):
        """Update the weights from disk inplace without re-launching the engine.

        This method allows updating the model weights from disk without restarting
        the engine. It can be used to load a different model or update weights with
        new training.
        """
        obj = UpdateWeightFromDiskReqInput(
            model_path=model_path,
            load_format=load_format,
        )

        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_disk(obj, None)
        )

    def update_weights_from_ipc(
        self,
        zmq_handles: Dict[str, str],
        flush_cache: bool = True,
    ):
        """Update weights from IPC for checkpoint-engine integration."""
        obj = UpdateWeightsFromIPCReqInput(
            zmq_handles=zmq_handles,
            flush_cache=flush_cache,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_ipc(obj, None)
        )

    def get_weights_by_name(self, name: str, truncate_size: int = 100):
        """Get weights by parameter name."""
        obj = GetWeightsByNameReqInput(name=name, truncate_size=truncate_size)
        return self.loop.run_until_complete(
            self.tokenizer_manager.get_weights_by_name(obj, None)
        )

    def _serialize_tensors_per_rank(
        self,
        tensors,
        load_format: Optional[str],
    ) -> List[bytes]:
        """One serialized payload per TP rank: each rank deserializes only its
        own copy, so producer-side CUDA-IPC refcounts drop cleanly after every
        load. flattened_bucket callers pass pre-serialized per-rank payloads."""
        if load_format == "flattened_bucket":
            return normalize_serialized_named_tensor_payloads(
                cast(List[SerializedTensorPayload], tensors)
            )
        else:
            return [
                MultiprocessingSerializer.serialize(tensors)
                for _ in range(get_parallel().tp_size)
            ]

    def load_lora_adapter_from_tensors(
        self,
        lora_name: str,
        tensors: Union[Dict[str, torch.Tensor], List[SerializedTensorPayload]],
        config_dict: Dict,
        load_format: Optional[str] = None,
    ):
        serialized_named_tensors = self._serialize_tensors_per_rank(
            tensors, load_format
        )
        lora_req = LoadLoRAAdapterFromTensorsReqInput(
            lora_name=lora_name,
            config_dict=config_dict,
            serialized_named_tensors=serialized_named_tensors,
            load_format=load_format,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.load_lora_adapter_from_tensors(lora_req, None)
        )

    def load_lora_adapter(self, lora_name: str, lora_path: str, pinned: bool = False):
        """Load a new LoRA adapter without re-launching the engine."""

        obj = LoadLoRAAdapterReqInput(
            lora_name=lora_name,
            lora_path=lora_path,
            pinned=pinned,
        )

        return self.loop.run_until_complete(
            self.tokenizer_manager.load_lora_adapter(obj, None)
        )

    def unload_lora_adapter(self, lora_name: str):
        """Unload a LoRA adapter without re-launching the engine."""

        obj = UnloadLoRAAdapterReqInput(lora_name=lora_name)

        return self.loop.run_until_complete(
            self.tokenizer_manager.unload_lora_adapter(obj, None)
        )

    async def async_load_lora_adapter(
        self, lora_name: str, lora_path: str, pinned: bool = False
    ):
        """
        Asynchronous version of load_lora_adapter.

        See load_lora_adapter() for detailed documentation.
        """

        obj = LoadLoRAAdapterReqInput(
            lora_name=lora_name,
            lora_path=lora_path,
            pinned=pinned,
        )

        return await self.tokenizer_manager.load_lora_adapter(obj, None)

    async def async_unload_lora_adapter(self, lora_name: str):
        """
        Asynchronous version of unload_lora_adapter.

        See unload_lora_adapter() for detailed documentation.
        """

        obj = UnloadLoRAAdapterReqInput(lora_name=lora_name)

        return await self.tokenizer_manager.unload_lora_adapter(obj, None)

    def release_memory_occupation(self, tags: Optional[List[str]] = None):
        obj = ReleaseMemoryOccupationReqInput(tags=tags)
        return self.loop.run_until_complete(
            self.tokenizer_manager.release_memory_occupation(obj, None)
        )

    def resume_memory_occupation(self, tags: Optional[List[str]] = None):
        obj = ResumeMemoryOccupationReqInput(tags=tags)
        return self.loop.run_until_complete(
            self.tokenizer_manager.resume_memory_occupation(obj, None)
        )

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

        self.loop.run_until_complete(self.tokenizer_manager.freeze_gc())

    """
    Execute an RPC call on all scheduler processes.
    """

    def collective_rpc(self, method: str, **kwargs):
        obj = RpcReqInput(method=method, parameters=kwargs)
        sock_send(self.send_to_rpc, obj)
        recv_req = sock_recv(self.send_to_rpc, flags=zmq.BLOCKY)
        assert isinstance(recv_req, RpcReqOutput)
        assert recv_req.success, recv_req.message

    def save_remote_model(self, **kwargs):
        self.collective_rpc("save_remote_model", **kwargs)

    def save_sharded_model(self, **kwargs):
        self.collective_rpc("save_sharded_model", **kwargs)

    # score() and async_score() are provided by EngineScoreMixin


def _set_envs_and_config(server_args: ServerArgs):
    cfg = resolving_view(server_args)
    # Set global environments
    # MNNVL fabric (GB200/GB300) multi-node: cross-node NVLink needs NCCL's
    # cuMem-based buffers and MNNVL transport. Default them on (user-set
    # values win; the symm-mem override below only fires when unset).
    if cfg.nnodes > 1 and is_mnnvl_fabric_device():
        os.environ.setdefault("NCCL_CUMEM_ENABLE", "1")
        os.environ.setdefault("NCCL_MNNVL_ENABLE", "1")
    if "NCCL_CUMEM_ENABLE" not in os.environ or cfg.enable_symm_mem:
        os.environ["NCCL_CUMEM_ENABLE"] = str(int(cfg.enable_symm_mem))
    if (
        "NCCL_NVLS_ENABLE" not in os.environ
        or cfg.enable_nccl_nvls
        or cfg.enable_symm_mem
    ):
        os.environ["NCCL_NVLS_ENABLE"] = str(
            int(cfg.enable_nccl_nvls or cfg.enable_symm_mem)
        )
    if "NCCL_GRAPH_MIXING_SUPPORT" not in os.environ or cfg.enable_symm_mem:
        # Note(wh): NCCL_GRAPH_MIXING_SUPPORT=0 can help improve performance for symmetric kernels.
        # details in https://github.com/NVIDIA/nccl-tests/issues/333#issuecomment-3103636985
        if cfg.dcp_size > 1:
            os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = "0"
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"

    if os.environ.get("TRTLLM_ENABLE_PDL", "1") != "0":
        # flashinfer uses this environment variable for various kernels from MoE to quant kernels
        os.environ["TRTLLM_ENABLE_PDL"] = "1"

    if os.environ.get("CUTE_DSL_LOG_LEVEL") is None:
        # Default to warning level, to avoid too many logs
        os.environ["CUTE_DSL_LOG_LEVEL"] = "30"

    if os.environ.get("CUTE_DSL_LOG_TO_CONSOLE") is None:
        # Need to set log to console, otherwise the log level won't take effect
        os.environ["CUTE_DSL_LOG_TO_CONSOLE"] = "1"

    # Can also be passed as argument
    os.environ["SGLANG_RUN_ID"] = (
        f"sglang-run-{time.time()}-{random.randint(0, 100000000)}"
    )

    # Set prometheus env vars
    if cfg.enable_metrics:
        set_prometheus_multiproc_dir()

    # Set ulimit
    set_ulimit()

    # Check flashinfer version
    if not get_bool_env_var("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"):
        if not is_maca() and (
            "flashinfer" in attention_backends_of(resolved_view(cfg))
            or cfg.dsa_topk_backend == "flashinfer"
            or cfg.speculative_dsa_topk_backend == "flashinfer"
        ):
            assert_pkg_version(
                "flashinfer_python",
                "0.7.4",
                "Please uninstall the old version and "
                "reinstall the latest version by following the instructions "
                "at https://docs.flashinfer.ai/installation.html.",
            )
        if _is_cuda:
            assert_pkg_version(
                "sglang-kernel",
                "0.4.11",
                "Please reinstall the latest version with `pip install sglang-kernel --force-reinstall`",
            )

    # Signal handlers can only be registered from the main thread.
    if threading.current_thread() is threading.main_thread():
        if cfg.custom_sigquit_handler is None:
            # Register the signal handler.
            # The child processes will send SIGQUIT to this process when any error happens
            # This process then clean up the whole process tree
            # Note: This sigquit handler is used in the launch phase, and may be replaced by
            # the running_phase_sigquit_handler in the tokenizer manager after the grpc server is launched.
            def launch_phase_sigquit_handler(signum, frame):
                logger.error(
                    "Received sigquit from a child process. It usually means the child failed."
                )
                kill_process_tree(os.getpid())

            signal.signal(signal.SIGQUIT, launch_phase_sigquit_handler)
        else:
            # Allow users to register a custom SIGQUIT handler for things like crash dump
            logger.error(f"Using custom SIGQUIT handler: {cfg.custom_sigquit_handler}")
            signal.signal(signal.SIGQUIT, cfg.custom_sigquit_handler)
    else:
        logger.warning(
            "Signal handler is not added because the engine is not in the "
            "main thread. This disables the SIGQUIT handler for cleaning up "
            "the process tree when a child process fails."
        )

    # Set mp start method
    mp.set_start_method("spawn", force=True)

    # Set gc threshold
    if gc_threshold := cfg.gc_threshold:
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


def _check_rust_server_warmups() -> None:
    """In Rust mode, refuse a ``--warmups`` it cannot run before any scheduler
    loads weights. The listener-hosting schedulers run the warmups, but this
    process has the registry Python mode reads: an entry point may register a
    warmup only in this launcher process, which a spawned scheduler would not
    know and would skip as unknown."""
    if envs.SGLANG_RUST_SERVER.get():
        from sglang.srt.rust_server.warmups import (
            check_rust_server_warmups,
            rust_server_warmup_names,
        )

        check_rust_server_warmups(rust_server_warmup_names(get_serving().warmups))


def _rank_hosts_rust_listener(pp_rank: int, tp_rank: int) -> bool:
    """Whether the scheduler at (pp_rank, tp_rank) embeds a Rust listener,
    assuming Rust mode: each attention DP group hosts one on its first rank
    (CP=TP=0) of the first pipeline stage (`Scheduler._hosts_rust_server`)."""
    parallel = get_parallel()
    return (
        pp_rank == 0 and tp_rank % (parallel.attn_tp_size * parallel.attn_cp_size) == 0
    )


def _block_until_follower_schedulers_exit(
    scheduler_init_result: SchedulerInitResult,
    scheduler_procs: List[mp.Process],
    instance_id: str,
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
    on_main_thread = threading.current_thread() is threading.main_thread()
    if scheduler_init_result.rust_listener_procs and on_main_thread:
        from sglang.srt.rust_server.server import drain_notify_name
        from sglang.srt.rust_server.shutdown import RustServerSigtermDrain

        # The watchdog `block_until_scheduler_exits` runs for prelaunched DP
        # schedulers, which every listener-hosting node >= 1 has; the drain
        # stops it on SIGTERM, from when scheduler exits are expected.
        watchdog = SubprocessWatchdog(scheduler_procs)
        watchdog.start()
        drain = RustServerSigtermDrain(
            scheduler_init_result.scheduler_procs,
            scheduler_init_result.rust_listener_procs,
            watchdog,
            drain_notify_name(instance_id),
        )
        drain.install()
        try:
            # Entered after the drain's handler is installed, so SIGTERM stops
            # the sidecar first and then reaches the drain.
            with rust_server_sidecar(node_hosts_listener):
                drain.wait()
        finally:
            watchdog.stop()
        return

    with rust_server_sidecar(node_hosts_listener):
        scheduler_init_result.block_until_scheduler_exits()


def _rust_server_startup_time_sink() -> Callable[[Dict[str, Any]], None]:
    """Where the startup phases go when the Rust server replaces the
    TokenizerManager: this process records the startup-time metrics the
    TokenizerManager would."""
    if not get_observability().enable_metrics:
        return lambda startup_time: None
    # Read at call time: a plugin or model package may replace the module's
    # collector class with its own subclass after this module is imported.
    collector_cls = resolve_collector_class(
        STAT_LOGGER_ROLE_TOKENIZER, metrics_collector.TokenizerMetricsCollector
    )
    return collector_cls(labels=tokenizer_metric_labels()).emit_startup_time


def node_hosts_rust_server() -> bool:
    """Whether this node contains a Rust listener rank, assuming Rust mode."""
    from sglang.srt.rust_server.server import node_listener_ports

    return bool(node_listener_ports())
